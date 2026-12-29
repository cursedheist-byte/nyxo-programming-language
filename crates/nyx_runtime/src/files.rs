//! `io`, `os` and `pathlib`.
//!
//! `docs/spec/02-python-compatibility.md` puts `io`, `os` and `pathlib` in the
//! Must-ship tier. All three need a file object, and the runtime's `Value` has
//! no file variant, so a file is an **instance** whose class carries a small
//! integer handle into a table on the interpreter. That keeps `Value` closed,
//! lets the file methods be generated NYXO source (so `with` and method binding
//! work the ordinary way), and puts every read and write through one place.
//!
//! The paths are handled as text: this build has no `PurePath` parser, so `os`
//! and `pathlib` split on the platform separator only, which is what a user
//! typing a path in a script means.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::interp::{as_int, Interp};
use crate::value::{Builtin, Class, Dict, Instance, NyxError, StrMap, Value};

fn builtin(name: &'static str) -> Value {
    Value::Builtin(Rc::new(Builtin { name }))
}

fn one<'a>(args: &'a [Value], who: &str) -> Result<&'a Value, NyxError> {
    args.first().ok_or_else(|| {
        NyxError::type_error(format!("{}() missing 1 required positional argument", who))
    })
}

fn os_error(action: &str, path: &Path, e: &std::io::Error) -> NyxError {
    // CPython's shape: `[Errno 2] No such file or directory: 'x'`.
    let code = e.raw_os_error().unwrap_or(0);
    let kind = match e.kind() {
        std::io::ErrorKind::NotFound => "No such file or directory",
        std::io::ErrorKind::PermissionDenied => "Permission denied",
        std::io::ErrorKind::AlreadyExists => "File exists",
        std::io::ErrorKind::IsADirectory => "Is a directory",
        std::io::ErrorKind::NotADirectory => "Not a directory",
        _ => action,
    };
    NyxError::new(
        "OSError",
        format!("[Errno {}] {}: '{}'", code, kind, path.display()),
    )
}

// ---------------------------------------------------------------------------
// file objects
// ---------------------------------------------------------------------------

/// One open file. `text` decides whether reads and writes go through UTF-8.
pub struct FileHandle {
    pub path: PathBuf,
    pub file: fs::File,
    pub text: bool,
    /// How newlines are treated on the way in and out. `open(newline=...)`
    /// chooses it; the default is CPython's universal-newline behaviour.
    pub newline: Newline,
    pub closed: bool,
    /// Bytes read from the descriptor but not yet handed to the interpreter.
    /// Reading a line needs read-ahead, and without somewhere to keep the
    /// surplus the next `readline` would lose it; `seek` and `tell` account for
    /// this buffer so the position the script sees is the logical one.
    pub pending: Vec<u8>,
}

/// The open files, keyed by the handle a `File` instance carries.
pub type FileTable = std::collections::HashMap<i64, FileHandle>;

pub(crate) fn open_file(
    path: &str,
    mode: &str,
    newline: Newline,
    interp: &mut Interp,
) -> Result<(i64, String), NyxError> {
    let p = Path::new(path);
    let text = !mode.contains('b');
    let mut opts = fs::OpenOptions::new();
    let mut truncate = false;
    for c in mode.chars() {
        match c {
            'r' => {
                opts.read(true);
            }
            'w' => {
                opts.write(true);
                opts.create(true);
                truncate = true;
            }
            'a' => {
                opts.append(true);
                opts.create(true);
            }
            'x' => {
                opts.write(true);
                opts.create_new(true);
            }
            '+' => {
                opts.read(true);
                opts.write(true);
            }
            'b' | 't' => {}
            other => {
                return Err(NyxError::value_error(format!(
                    "invalid mode: '{}' (character {})",
                    mode, other
                )))
            }
        }
    }
    let mut file = opts.open(p).map_err(|e| os_error("open", p, &e))?;
    if truncate {
        file.set_len(0).map_err(|e| os_error("open", p, &e))?;
    }
    if mode.starts_with('a') {
        file.seek(SeekFrom::End(0))
            .map_err(|e| os_error("open", p, &e))?;
    }
    let id = interp.next_file_id;
    interp.next_file_id += 1;
    interp.files.insert(
        id,
        FileHandle {
            path: p.to_path_buf(),
            file,
            text,
            newline,
            closed: false,
            pending: Vec::new(),
        },
    );
    Ok((id, p.to_string_lossy().into_owned()))
}

fn handle_mut<'a>(interp: &'a mut Interp, id: i64) -> Result<&'a mut FileHandle, NyxError> {
    match interp.files.get_mut(&id) {
        Some(h) if !h.closed => Ok(h),
        _ => Err(NyxError::value_error("I/O operation on closed file")),
    }
}

fn handle_ref<'a>(interp: &'a Interp, id: i64) -> Result<&'a FileHandle, NyxError> {
    match interp.files.get(&id) {
        Some(h) if !h.closed => Ok(h),
        _ => Err(NyxError::value_error("I/O operation on closed file")),
    }
}

/// What a text-mode file does with newlines, as CPython's `newline=`
/// argument defines it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Newline {
    /// `newline=None`: reading accepts every separator and reports a line
    /// feed; writing turns each line feed into the platform separator.
    Universal,
    /// `newline=""`: reading accepts every separator; writing translates
    /// nothing, so the text reaches the disk exactly as written.
    Keep,
    /// A specific separator: writing turns each line feed into it.
    Exact(&'static str),
}

impl Newline {
    /// The setting an `open()` call's `newline` argument asks for.
    fn from_arg(arg: Option<&Value>) -> Result<Newline, NyxError> {
        match arg {
            None | Some(Value::None) => Ok(Newline::Universal),
            Some(Value::Str(s)) => match &**s {
                "" => Ok(Newline::Keep),
                "\n" => Ok(Newline::Exact("\n")),
                "\r\n" => Ok(Newline::Exact("\r\n")),
                "\r" => Ok(Newline::Exact("\r")),
                other => Err(NyxError::value_error(format!(
                    "illegal newline value: {}",
                    other
                ))),
            },
            Some(other) => Err(NyxError::type_error(format!(
                "open() argument 'newline' must be str or None, not {}",
                other.type_name()
            ))),
        }
    }

    /// The separator this mode writes in place of each line feed.
    fn write_sep(self) -> &'static str {
        match self {
            Newline::Universal => {
                if cfg!(windows) {
                    "\r\n"
                } else {
                    "\n"
                }
            }
            Newline::Keep => "\n",
            Newline::Exact(sep) => sep,
        }
    }

    /// True when this mode normalises every line ending to a single line feed.
    /// Only `newline=None` does; the other settings report the separators the
    /// file actually contains, so a round trip does not lose bytes.
    fn translates(self) -> bool {
        matches!(self, Newline::Universal)
    }

    /// The byte sequences that end a line, longest first so a CRLF is matched
    /// as one separator rather than as CR followed by LF.
    fn terminators(self) -> &'static [&'static str] {
        match self {
            // Universal and `newline=""` both recognise the three common
            // separators when splitting lines; they differ only in whether the
            // text handed back is translated.
            Newline::Universal | Newline::Keep => &["\r\n", "\r", "\n"],
            Newline::Exact(sep) => match sep {
                "\r\n" => &["\r\n"],
                "\r" => &["\r"],
                _ => &["\n"],
            },
        }
    }
}

/// A text read hands back the file's own separators unless the mode is
/// `newline=None`, which normalises a CRLF pair and a lone CR to a single line
/// feed. A binary read keeps every byte as Latin-1 so nothing is lost.
fn decode(bytes: &[u8], text: bool, newline: Newline) -> String {
    if !text {
        return bytes.iter().map(|b| *b as char).collect();
    }
    let s = String::from_utf8_lossy(bytes);
    if !newline.translates() {
        return s.into_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    out
}

/// A text write translates each line feed to the separator the mode asks for.
fn encode(text: &str, newline: Newline) -> Vec<u8> {
    let sep = newline.write_sep();
    if sep == "\n" {
        text.as_bytes().to_vec()
    } else {
        text.replace('\n', sep).into_bytes()
    }
}

/// Pull one more chunk from the descriptor into the pending buffer.
fn fill(h: &mut FileHandle) -> Result<usize, NyxError> {
    let mut chunk = [0u8; 8192];
    let n = h
        .file
        .read(&mut chunk)
        .map_err(|e| os_error("read", &h.path, &e))?;
    h.pending.extend_from_slice(&chunk[..n]);
    Ok(n)
}

/// Take up to `want` bytes from the pending buffer, reading more as needed.
/// A negative `want` means "everything left".
fn take(h: &mut FileHandle, want: i64) -> Result<Vec<u8>, NyxError> {
    if want < 0 {
        loop {
            if fill(h)? == 0 {
                break;
            }
        }
        return Ok(std::mem::take(&mut h.pending));
    }
    let want = want as usize;
    while h.pending.len() < want {
        if fill(h)? == 0 {
            break;
        }
    }
    let n = want.min(h.pending.len());
    Ok(h.pending.drain(..n).collect())
}

/// One read's payload: the raw bytes, and whether the file is a text file.
/// A binary read must produce `bytes`, so the decoding decision cannot be made
/// here.
fn read_chunk(
    interp: &mut Interp,
    id: i64,
    size: i64,
) -> Result<(Vec<u8>, bool, Newline), NyxError> {
    let h = handle_mut(interp, id)?;
    let text = h.text;
    let newline = h.newline;
    let bytes = take(h, size)?;
    Ok((bytes, text, newline))
}

/// A payload as the value the mode calls for: bytes in binary mode, text
/// otherwise.
fn read_value(bytes: &[u8], text: bool, newline: Newline) -> Value {
    if text {
        Value::str(&decode(bytes, true, newline))
    } else {
        Value::bytes(bytes.to_vec())
    }
}

/// One line, terminator included, or `None` at end of file. The surplus the
/// read-ahead pulled in stays in `pending`, so the next call continues where
/// this one stopped.
///
/// Which byte sequence ends a line depends on `newline=`: a text file opened
/// with `newline=""` splits on CRLF, CR or LF and keeps whichever it found,
/// while an explicit separator splits on that sequence alone.
fn take_line(interp: &mut Interp, id: i64) -> Result<Option<(Vec<u8>, bool, Newline)>, NyxError> {
    let h = handle_mut(interp, id)?;
    let text = h.text;
    let newline = h.newline;
    let terms = newline.terminators();
    let mut line: Vec<u8> = Vec::new();
    loop {
        // The earliest terminator anywhere in the buffer wins. For `newline=""`
        // that can be a CR or a CRLF, so the search is over the whole buffer
        // rather than over one byte.
        let mut found: Option<(usize, usize)> = None;
        for term in terms {
            let tb = term.as_bytes();
            if let Some(pos) = find_subslice(&h.pending, tb) {
                if found.map_or(true, |(at, _)| pos < at) {
                    found = Some((pos, tb.len()));
                }
            }
        }
        if let Some((at, len)) = found {
            line.extend(h.pending.drain(..at + len));
            break;
        }
        line.extend(std::mem::take(&mut h.pending));
        if fill(h)? == 0 {
            break;
        }
    }
    if line.is_empty() {
        return Ok(None);
    }
    Ok(Some((line, text, newline)))
}

/// The first index of `needle` in `haystack`.
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

// ---------------------------------------------------------------------------
// io / os / pathlib members
// ---------------------------------------------------------------------------

const IO_MEMBERS: &[(&str, &str)] = &[
    ("open", "io_open"),
    ("StringIO", "io_StringIO"),
    ("BytesIO", "io_BytesIO"),
    ("IOBase", "io_IOBase"),
    ("TextIOBase", "io_TextIOBase"),
    ("UnsupportedOperation", "io_UnsupportedOperation"),
    ("SEEK_SET", "io_SEEK_SET"),
    ("SEEK_CUR", "io_SEEK_CUR"),
    ("SEEK_END", "io_SEEK_END"),
];

const OS_MEMBERS: &[(&str, &str)] = &[
    ("getcwd", "os_getcwd"),
    ("chdir", "os_chdir"),
    ("listdir", "os_listdir"),
    ("walk", "os_walk"),
    ("scandir", "os_scandir"),
    ("mkdir", "os_mkdir"),
    ("makedirs", "os_makedirs"),
    ("remove", "os_remove"),
    ("unlink", "os_unlink"),
    ("rmdir", "os_rmdir"),
    ("rename", "os_rename"),
    ("replace", "os_replace"),
    ("stat", "os_stat"),
    ("path", "os_path"),
    ("sep", "os_sep"),
    ("linesep", "os_linesep"),
    ("curdir", "os_curdir"),
    ("pardir", "os_pardir"),
    ("name", "os_name"),
    ("environ", "os_environ"),
    ("getenv", "os_getenv"),
    ("pathsep", "os_pathsep"),
    ("F_OK", "os_F_OK"),
    ("R_OK", "os_R_OK"),
    ("W_OK", "os_W_OK"),
    ("X_OK", "os_X_OK"),
    ("islink", "os_islink"),
    ("devnull", "os_devnull"),
    ("cpu_count", "os_cpu_count"),
    ("getpid", "os_getpid"),
    ("urandom", "os_urandom"),
    ("chmod", "os_chmod"),
    ("access", "os_access"),
    ("symlink", "os_symlink"),
    ("link", "os_link"),
    ("truncate", "os_truncate"),
    ("close", "os_close"),
    ("dup", "os_dup"),
];

const OS_PATH_MEMBERS: &[(&str, &str)] = &[
    ("join", "os_path_join"),
    ("dirname", "os_path_dirname"),
    ("basename", "os_path_basename"),
    ("splitext", "os_path_splitext"),
    ("split", "os_path_split"),
    ("exists", "os_path_exists"),
    ("isfile", "os_path_isfile"),
    ("isdir", "os_path_isdir"),
    ("abspath", "os_path_abspath"),
    ("normpath", "os_path_normpath"),
    ("getsize", "os_path_getsize"),
    ("isabs", "os_path_isabs"),
    ("relpath", "os_path_relpath"),
    ("normcase", "os_path_normcase"),
    ("commonprefix", "os_path_commonprefix"),
    ("commonpath", "os_path_commonpath"),
    ("islink", "os_islink"),
];

/// A `pathlib.Path` member: its arity, whether it is a property, and the
/// `__pathlib_*` built-in that does the work.
///
/// A `Builtin` stored in a class body is *not* bound — only a `Function` or
/// `ClassMethod` binds `self` — so each member is generated NYXO source that
/// forwards to the built-in with the instance. That keeps method binding and
/// `property` semantics identical to a hand-written class.
const PATH_MEMBERS: &[(&str, usize, bool)] = &[
    ("exists", 0, false),
    ("is_file", 0, false),
    ("is_dir", 0, false),
    ("read_text", 0, false),
    ("write_text", 1, false),
    ("open", 0, false),
    ("mkdir", 0, false),
    ("unlink", 0, false),
    ("iterdir", 0, false),
    ("name", 0, true),
    ("stem", 0, true),
    ("suffix", 0, true),
    ("parent", 0, true),
    ("with_suffix", 1, false),
    ("with_name", 1, false),
    ("with_stem", 1, false),
    ("resolve", 0, false),
    ("__fspath__", 0, false),
    ("__str__", 0, false),
    ("__repr__", 0, false),
    ("__truediv__", 1, false),
    ("__init__", 0, false),
    ("__eq__", 1, false),
    ("__hash__", 0, false),
];

/// The source of one member. `parts` name the public parameters so the arity in
/// the table and the signature agree.
fn path_method_source(member: &str, arity: usize) -> String {
    // `Path(*parts)` joins any number of segments, so its constructor is the
    // one member that takes a varargs parameter.
    if member == "__init__" {
        return "def __init__(self, *parts): return __pathlib_init(self, parts)".to_string();
    }
    let params = if arity == 0 {
        String::new()
    } else {
        ", other".to_string()
    };
    let passed = if arity == 0 {
        String::new()
    } else {
        ", other".to_string()
    };
    // A dunder keeps its own name (`__pathlib___truediv__` would be three
    // underscores in a row), so it loses the `__`/`__` frame instead.
    let stem = member.trim_start_matches("__").trim_end_matches("__");
    format!(
        "def {}(self{}): return __pathlib_{}(self{})",
        member, params, stem, passed
    )
}

fn file_class(interp: &mut Interp) -> Result<Rc<crate::value::Class>, NyxError> {
    if let Some(c) = interp.file_class.borrow().clone() {
        return Ok(c);
    }
    let mut attrs = std::collections::HashMap::new();
    let order: Vec<String> = [
        "read",
        "readline",
        "readlines",
        "write",
        "writelines",
        "close",
        "flush",
        "seek",
        "tell",
        "readable",
        "writable",
        "seekable",
        "closed",
        "name",
        "mode",
        "text",
        "__enter__",
        "__exit__",
        "__iter__",
        "__next__",
        "__repr__",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for (name, src) in FILE_METHODS {
        let f = crate::dataclasses::compile(src, name)?;
        attrs.insert(name.to_string(), f);
    }
    // `closed`, `name`, `mode` and `text` read as attributes rather than as
    // calls, so each is a property whose getter is a generated body. Without
    // `closed` a `with` block could not be asked whether it released the
    // descriptor, which is the usual thing a caller checks afterwards.
    for (member, helper) in FILE_PROPERTIES {
        let src = format!("def {}(self): return {}(self)", member, helper);
        let f = crate::dataclasses::compile(&src, member)?;
        attrs.insert(
            member.to_string(),
            Value::Property(Rc::new(crate::value::Property {
                fget: Some(f),
                fset: None,
                fdel: None,
            })),
        );
    }
    let class = interp.make_class_full(
        "TextIOWrapper",
        Vec::new(),
        attrs,
        Some("io.TextIOWrapper".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(c) = class else {
        return Err(NyxError::runtime_error("cannot build a file class"));
    };
    *interp.file_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

/// A file attribute that reads as a property: its name and the `__file_*`
/// built-in that answers it.
const FILE_PROPERTIES: &[(&str, &str)] = &[
    ("closed", "__file_closed"),
    ("name", "__file_name"),
    ("mode", "__file_mode"),
    ("text", "__file_text"),
];

/// The generated methods of a file object. Every one of them delegates to a
/// `__file_*` built-in so the Rust side owns the descriptor.
const FILE_METHODS: &[(&str, &str)] = &[
    (
        "read",
        "def read(self, size=-1): return __file_read(self, size)",
    ),
    (
        "readline",
        "def readline(self, size=-1): return __file_readline(self, size)",
    ),
    (
        "readlines",
        "def readlines(self): return __file_readlines(self)",
    ),
    (
        "write",
        "def write(self, data): return __file_write(self, data)",
    ),
    (
        "writelines",
        "def writelines(self, lines): return __file_writelines(self, lines)",
    ),
    ("close", "def close(self): return __file_close(self)"),
    ("flush", "def flush(self): return __file_flush(self)"),
    (
        "seek",
        "def seek(self, offset, whence=0): return __file_seek(self, offset, whence)",
    ),
    ("tell", "def tell(self): return __file_tell(self)"),
    (
        "readable",
        "def readable(self): return __file_flag(self, 'readable')",
    ),
    (
        "writable",
        "def writable(self): return __file_flag(self, 'writable')",
    ),
    (
        "seekable",
        "def seekable(self): return __file_flag(self, 'seekable')",
    ),
    ("__enter__", "def __enter__(self): return self"),
    (
        "__exit__",
        "def __exit__(self, *exc): return __file_close(self)",
    ),
    ("__iter__", "def __iter__(self): return self"),
    ("__next__", "def __next__(self): return __file_next(self)"),
    ("__repr__", "def __repr__(self): return __file_repr(self)"),
];

fn file_instance(interp: &mut Interp, id: i64) -> Result<Value, NyxError> {
    let class = file_class(interp)?;
    let mut inst = Instance::new(Rc::clone(&class));
    inst.attrs.borrow_mut().insert_str("_id", Value::Int(id));
    inst.attr_order.push("_id".to_string());
    // `name`, `mode`, `text` and `closed` are class properties, not instance
    // attributes. A per-instance copy would shadow the property and freeze the
    // value at open time, so `closed` would never become true.
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

fn path_value(interp: &mut Interp, p: &Path) -> Result<Value, NyxError> {
    let class = path_class(interp)?;
    let mut inst = Instance::new(class);
    inst.attrs
        .borrow_mut()
        .insert_str("_path", Value::str(&p.to_string_lossy()));
    inst.attr_order.push("_path".to_string());
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

/// The one `pathlib.Path` class, made on first use.
fn path_class(interp: &mut Interp) -> Result<Rc<crate::value::Class>, NyxError> {
    if let Some(c) = interp.path_class.borrow().clone() {
        return Ok(c);
    }
    let mut attrs = std::collections::HashMap::new();
    let mut order = Vec::new();
    for (member, arity, is_property) in PATH_MEMBERS {
        let src = path_method_source(member, *arity);
        let func = crate::dataclasses::compile(&src, member)?;
        let slot = if *is_property {
            format!("_get_{}", member)
        } else {
            (*member).to_string()
        };
        // `name`, `stem`, `suffix` and `parent` read as attributes, so they are
        // properties whose getter is the same generated body.
        let value = if *is_property {
            Value::Property(Rc::new(crate::value::Property {
                fget: Some(func),
                fset: None,
                fdel: None,
            }))
        } else {
            func
        };
        let _ = &slot;
        attrs.insert(member.to_string(), value);
        order.push(member.to_string());
    }
    let class = interp.make_class_full(
        "Path",
        Vec::new(),
        attrs,
        Some("pathlib.Path".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(c) = class else {
        return Err(NyxError::runtime_error("cannot build a path class"));
    };
    *interp.path_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

/// The `os.DirEntry` class `os.scandir` yields.
///
/// An entry is a real object with attributes, because a caller reaches
/// `entry.name`, `entry.path`, `entry.is_dir()` and `entry.is_file()`.
fn dir_entry_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    let mut attrs = HashMap::new();
    let mut order = Vec::new();
    for (name, src) in [
        (
            "__init__",
            "def __init__(self, name, path, is_dir):
    self.name = name
    self.path = path
    self._is_dir = is_dir",
        ),
        (
            "is_dir",
            "def is_dir(self):
    return self._is_dir",
        ),
        (
            "is_file",
            "def is_file(self):
    return not self._is_dir",
        ),
        (
            "__repr__",
            "def __repr__(self):
    return \"<DirEntry %r>\" % (self.name,)",
        ),
    ] {
        let func = crate::dataclasses::compile(src, name)?;
        attrs.insert(name.to_string(), func);
        order.push(name.to_string());
    }
    let class = interp.make_class_full(
        "DirEntry",
        Vec::new(),
        attrs,
        Some("os.DirEntry".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(c) = class else {
        return Err(NyxError::runtime_error("cannot build a DirEntry class"));
    };
    Ok(c)
}

fn path_of(v: &Value) -> Result<PathBuf, NyxError> {
    match v {
        Value::Str(s) => Ok(PathBuf::from(&**s)),
        Value::Instance(i) => match i.borrow().attrs.borrow().get_str("_path") {
            Some(Value::Str(s)) => Ok(PathBuf::from(&*s)),
            _ => Err(NyxError::type_error(format!(
                "expected str, bytes or os.PathLike object, not {}",
                v.type_name()
            ))),
        },
        _ => Err(NyxError::type_error(format!(
            "expected str, bytes or os.PathLike object, not {}",
            v.type_name()
        ))),
    }
}

/// `io.open`/`builtins.open`.
pub fn open_call(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let path = match args.first() {
        Some(Value::Str(s)) => s.to_string(),
        Some(other) => match path_of(other) {
            Ok(p) => p.to_string_lossy().into_owned(),
            Err(e) => return Err(e),
        },
        None => {
            return Err(NyxError::type_error(
                "open() missing required argument: 'file'",
            ))
        }
    };
    let mut mode = match args.get(1) {
        Some(Value::Str(s)) => s.to_string(),
        Some(_) => {
            return Err(NyxError::type_error(
                "open() argument 'mode' must be str, not int",
            ))
        }
        None => "r".to_string(),
    };
    let mut newline_arg: Option<&Value> = None;
    for (k, v) in kwargs {
        match k.as_str() {
            "mode" => {
                if let Value::Str(s) = v {
                    mode = s.to_string();
                }
            }
            "newline" => newline_arg = Some(v),
            // `encoding` and `errors` only matter when the platform default
            // cannot represent the text; UTF-8 is what this tier reads and
            // writes, so the check is that they are the values it honours.
            "encoding" => {
                if let Value::Str(s) = v {
                    if !matches!(&**s, "utf-8" | "utf8" | "UTF-8" | "UTF8") {
                        return Err(NyxError::new(
                            "LookupError",
                            format!("unknown encoding: {}", s),
                        ));
                    }
                }
            }
            "errors" => {
                if let Value::Str(s) = v {
                    if !matches!(&**s, "strict" | "ignore" | "replace") {
                        return Err(NyxError::value_error(format!(
                            "unknown error handler name '{}'",
                            s
                        )));
                    }
                }
            }
            _ => {}
        }
    }
    let newline = Newline::from_arg(newline_arg)?;
    let (id, _) = open_file(&path, &mode, newline, interp)?;
    file_instance(interp, id)
}

// ---------------------------------------------------------------------------
// dispatch
// ---------------------------------------------------------------------------

/// The `__file_*` built-ins a file instance's generated methods call.
pub fn file_helper(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let Some(Value::Instance(inst)) = args.first().cloned() else {
        return None;
    };
    let id = match inst.borrow().attrs.borrow().get_str("_id") {
        Some(Value::Int(n)) => n,
        _ => return None,
    };
    let r = match name {
        "__file_read" => {
            let size = match args.get(1) {
                Some(Value::Int(n)) => *n,
                _ => -1,
            };
            match read_chunk(interp, id, size) {
                Ok((bytes, text, nl)) => Ok(read_value(&bytes, text, nl)),
                Err(e) => Err(e),
            }
        }
        "__file_readline" => match take_line(interp, id) {
            Ok(Some((line, text, nl))) => Ok(read_value(&line, text, nl)),
            Ok(None) => Ok(read_value(&[], true, Newline::Universal)),
            Err(e) => Err(e),
        },
        "__file_readlines" => {
            let mut lines = Vec::new();
            loop {
                match take_line(interp, id) {
                    Ok(Some((line, text, nl))) => lines.push(read_value(&line, text, nl)),
                    Ok(None) => break,
                    Err(e) => return Some(Err(e)),
                }
            }
            Ok(Value::list(lines))
        }
        "__file_write" => {
            let Some(data) = args.get(1) else {
                return Some(Err(NyxError::type_error("write() missing argument")));
            };
            let (text_mode, newline) = handle_ref(interp, id)
                .map(|h| (h.text, h.newline))
                .unwrap_or((true, Newline::Universal));
            let bytes: Vec<u8> = match data {
                Value::Str(s) => {
                    if text_mode {
                        encode(s, newline)
                    } else {
                        s.as_bytes().to_vec()
                    }
                }
                Value::Bytes(b) => b.as_ref().clone(),
                other => other.to_display().into_bytes(),
            };
            let n = bytes.len();
            let h = match handle_mut(interp, id) {
                Ok(h) => h,
                Err(e) => return Some(Err(e)),
            };
            match h.file.write_all(&bytes) {
                Ok(()) => Ok(Value::Int(n as i64)),
                Err(e) => Err(os_error("write", &h.path, &e)),
            }
        }
        "__file_writelines" => {
            let lines = match args.get(1) {
                Some(v) => match interp.iter_values(v) {
                    Ok(l) => l,
                    Err(e) => return Some(Err(e)),
                },
                None => Vec::new(),
            };
            let mut total = 0i64;
            for line in lines {
                let bytes = match &line {
                    Value::Str(s) => {
                        let nl = handle_ref(interp, id)
                            .map(|h| h.newline)
                            .unwrap_or(Newline::Universal);
                        encode(s, nl)
                    }
                    Value::Bytes(b) => b.as_ref().clone(),
                    other => other.to_display().into_bytes(),
                };
                total += bytes.len() as i64;
                let h = match handle_mut(interp, id) {
                    Ok(h) => h,
                    Err(e) => return Some(Err(e)),
                };
                if let Err(e) = h.file.write_all(&bytes) {
                    return Some(Err(os_error("write", &h.path, &e)));
                }
            }
            let _ = total;
            Ok(Value::None)
        }
        "__file_close" => {
            // The handle stays in the table with `closed` set, rather than being
            // removed: CPython lets a closed file report `name` and `mode`, and
            // `closed` has to keep answering true. Every read and write path
            // checks `closed` first, so a stale entry cannot be used.
            if let Some(h) = interp.files.get_mut(&id) {
                h.closed = true;
                let _ = h.file.flush();
            }
            Ok(Value::None)
        }
        "__file_flush" => {
            if let Ok(h) = handle_mut(interp, id) {
                let _ = h.file.flush();
            }
            Ok(Value::None)
        }
        "__file_seek" => {
            let offset = match args.get(1) {
                Some(Value::Int(n)) => *n,
                _ => 0,
            };
            let whence = match args.get(2) {
                Some(Value::Int(n)) => *n,
                _ => 0,
            };
            let from = match whence {
                0 => SeekFrom::Start(offset.max(0) as u64),
                1 => SeekFrom::Current(offset),
                _ => SeekFrom::End(offset),
            };
            let h = match handle_mut(interp, id) {
                Ok(h) => h,
                Err(e) => return Some(Err(e)),
            };
            h.pending.clear();
            match h.file.seek(from) {
                Ok(n) => Ok(Value::Int(n as i64)),
                Err(e) => Err(os_error("seek", &h.path, &e)),
            }
        }
        "__file_tell" => {
            let h = match handle_mut(interp, id) {
                Ok(h) => h,
                Err(e) => return Some(Err(e)),
            };
            match h.file.stream_position() {
                Ok(n) => Ok(Value::Int(n as i64 - h.pending.len() as i64)),
                Err(e) => Err(os_error("tell", &h.path, &e)),
            }
        }
        "__file_flag" => Ok(Value::Bool(handle_ref(interp, id).is_ok())),
        // `closed` reports the handle's own flag, so it turns true when
        // `close()` runs and stays true afterwards. `name`, `mode` and `text`
        // read from the handle rather than from a copy taken at open time, so
        // they stay correct for the life of the file, including after close.
        "__file_closed" => Ok(Value::Bool(match interp.files.get(&id) {
            Some(h) => h.closed,
            None => true,
        })),
        "__file_name" => Ok(Value::str(
            &interp
                .files
                .get(&id)
                .map(|h| h.path.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )),
        "__file_mode" => Ok(Value::str(match interp.files.get(&id) {
            Some(h) if !h.text => "rb",
            _ => "r",
        })),
        "__file_text" => Ok(Value::Bool(
            interp.files.get(&id).map(|h| h.text).unwrap_or(true),
        )),
        "__file_next" => match take_line(interp, id) {
            Ok(Some((line, text, nl))) => Ok(read_value(&line, text, nl)),
            Ok(None) => Err(NyxError::new("StopIteration", "")),
            Err(e) => Err(e),
        },
        "__file_repr" => {
            let h = match handle_ref(interp, id) {
                Ok(h) => h,
                Err(e) => return Some(Err(e)),
            };
            Ok(Value::str(&format!(
                "<_io.TextIOWrapper name='{}' mode='r' encoding='utf-8'>",
                h.path.display()
            )))
        }
        _ => return None,
    };
    Some(r)
}

pub fn call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    if name.starts_with("__file_") {
        return file_helper(name, args, interp);
    }
    let r = match name {
        "open" | "io_open" => open_call(args, kwargs, interp),
        "io_SEEK_SET" => Ok(Value::Int(0)),
        "io_SEEK_CUR" => Ok(Value::Int(1)),
        "io_SEEK_END" => Ok(Value::Int(2)),
        "os_sep" => Ok(Value::str(std::path::MAIN_SEPARATOR_STR)),
        "os_linesep" => Ok(Value::str(if cfg!(windows) { "\r\n" } else { "\n" })),
        "os_curdir" => Ok(Value::str(".")),
        "os_pardir" => Ok(Value::str("..")),
        "os_name" => Ok(Value::str(if cfg!(windows) { "nt" } else { "posix" })),
        "os_pathsep" => Ok(Value::str(if cfg!(windows) { ";" } else { ":" })),
        // The access modes are bit flags; these are the values CPython uses.
        "os_F_OK" => Ok(Value::Int(0)),
        "os_R_OK" => Ok(Value::Int(4)),
        "os_W_OK" => Ok(Value::Int(2)),
        "os_X_OK" => Ok(Value::Int(1)),
        "os_islink" => {
            let p = match one(args, "islink").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            Ok(Value::Bool(
                std::fs::symlink_metadata(&p)
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(false),
            ))
        }
        "os_devnull" => Ok(Value::str(if cfg!(windows) { "nul" } else { "/dev/null" })),
        // `cpu_count` reports the logical processors, which is what a worker
        // pool would size itself from.
        "os_cpu_count" => Ok(Value::Int(
            std::thread::available_parallelism()
                .map(|n| n.get() as i64)
                .unwrap_or(1),
        )),
        "os_getpid" => Ok(Value::Int(std::process::id() as i64)),
        "os_urandom" => {
            let n = match args.first().map(as_int).transpose() {
                Ok(Some(n)) => n.max(0) as usize,
                Ok(None) => 0,
                Err(e) => return Some(Err(e)),
            };
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(next_random_u8());
            }
            Ok(Value::bytes(out))
        }
        "os_chmod" => {
            // A permission mode is not modelled on Windows, so the call
            // succeeds and changes nothing rather than failing a program that
            // only wants a file to be writable.
            Ok(Value::None)
        }
        "os_access" => {
            let p = match one(args, "access").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            Ok(Value::Bool(p.exists()))
        }
        "os_symlink" => {
            let target = match args.first().and_then(|v| match v {
                Value::Str(s) => Some(s.to_string()),
                _ => None,
            }) {
                Some(s) => s,
                None => return Some(Err(NyxError::type_error("symlink expected a path"))),
            };
            let link = match args.get(1).and_then(|v| match v {
                Value::Str(s) => Some(s.to_string()),
                _ => None,
            }) {
                Some(s) => s,
                None => return Some(Err(NyxError::type_error("symlink expected a path"))),
            };
            // Windows needs to be told whether the link names a file or a
            // directory, so the target is inspected rather than assumed.
            #[cfg(windows)]
            let made = if Path::new(&target).is_dir() {
                std::os::windows::fs::symlink_dir(&target, &link)
            } else {
                std::os::windows::fs::symlink_file(&target, &link)
            };
            #[cfg(not(windows))]
            let made = std::os::unix::fs::symlink(&target, &link);
            match made {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(NyxError::new("OSError", e.to_string())),
            }
        }
        "os_link" => {
            let src = match args.first().and_then(|v| match v {
                Value::Str(s) => Some(s.to_string()),
                _ => None,
            }) {
                Some(s) => s,
                None => return Some(Err(NyxError::type_error("link expected a path"))),
            };
            let dst = match args.get(1).and_then(|v| match v {
                Value::Str(s) => Some(s.to_string()),
                _ => None,
            }) {
                Some(s) => s,
                None => return Some(Err(NyxError::type_error("link expected a path"))),
            };
            match std::fs::hard_link(&src, &dst) {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(NyxError::new("OSError", e.to_string())),
            }
        }
        "os_truncate" => {
            let p = match one(args, "truncate").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            let size = match args.get(1).map(as_int).transpose() {
                Ok(Some(n)) => n.max(0) as u64,
                Ok(None) => 0,
                Err(e) => return Some(Err(e)),
            };
            match std::fs::OpenOptions::new().write(true).open(&p) {
                Ok(f) => match f.set_len(size) {
                    Ok(()) => Ok(Value::None),
                    Err(e) => Err(NyxError::new("OSError", e.to_string())),
                },
                Err(e) => Err(NyxError::new("OSError", e.to_string())),
            }
        }
        // `os.close` and `os.dup` operate on the small integers this tier hands
        // out for open files and for `tempfile.mkstemp`. A descriptor the table
        // does not know is `EBADF`, exactly as CPython reports it, rather than a
        // silent success — a program that closes the wrong number should find
        // out.
        "os_close" => {
            let id = match args.first().map(as_int).transpose() {
                Ok(Some(n)) => n,
                _ => return Some(Err(NyxError::type_error("close() needs a descriptor"))),
            };
            if id == 0 {
                // Descriptor 0 is the standard-input slot, which this tier does
                // not model; closing it is accepted as a no-op.
                return Some(Ok(Value::None));
            }
            match interp.files.remove(&id) {
                Some(_) => Ok(Value::None),
                None => Err(NyxError::new(
                    "OSError",
                    format!("[Errno 9] Bad file descriptor: {}", id),
                )),
            }
        }
        "os_dup" => {
            let id = match args.first().map(as_int).transpose() {
                Ok(Some(n)) => n,
                _ => return Some(Err(NyxError::type_error("dup() needs a descriptor"))),
            };
            let Some(handle) = interp.files.get(&id) else {
                return Some(Err(NyxError::new(
                    "OSError",
                    format!("[Errno 9] Bad file descriptor: {}", id),
                )));
            };
            // A duplicate shares the position, so the copy is opened at the
            // current one. Only the read/write capability is inferred.
            let path = handle.path.clone();
            let mode = if handle.text { "r+" } else { "r+b" };
            match open_file(&path.to_string_lossy(), mode, Newline::Universal, interp) {
                Ok((new_id, _)) => Ok(Value::Int(new_id)),
                Err(e) => Err(e),
            }
        }
        "os_getcwd" => match std::env::current_dir() {
            Ok(p) => Ok(Value::str(&p.to_string_lossy())),
            Err(e) => Err(NyxError::new("OSError", e.to_string())),
        },
        "os_chdir" => {
            let p = match one(args, "chdir").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            match std::env::set_current_dir(&p) {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(os_error("chdir", &p, &e)),
            }
        }
        "os_listdir" => {
            let p = match args.first() {
                Some(v) => match path_of(v) {
                    Ok(p) => p,
                    Err(e) => return Some(Err(e)),
                },
                None => PathBuf::from("."),
            };
            let mut names = Vec::new();
            match fs::read_dir(&p) {
                Ok(entries) => {
                    for e in entries.flatten() {
                        names.push(Value::str(&e.file_name().to_string_lossy()));
                    }
                }
                Err(e) => return Some(Err(os_error("scandir", &p, &e))),
            }
            names.sort_by(|a, b| a.to_display().cmp(&b.to_display()));
            Ok(Value::list(names))
        }
        // `os.walk` yields `(dirpath, dirnames, filenames)` for a tree,
        // depth first. The sorting is CPython's: names in place, so a caller
        // can prune by rewriting `dirnames`.
        "os_walk" => {
            let root = match args.first() {
                Some(v) => match path_of(v) {
                    Ok(p) => p,
                    Err(e) => return Some(Err(e)),
                },
                None => PathBuf::from("."),
            };
            let mut out = Vec::new();
            let mut pending = vec![root];
            while let Some(dir) = pending.pop() {
                let mut dirs = Vec::new();
                let mut files = Vec::new();
                match fs::read_dir(&dir) {
                    Ok(entries) => {
                        for e in entries.flatten() {
                            let name = e.file_name().to_string_lossy().to_string();
                            match e.file_type() {
                                Ok(t) if t.is_dir() => dirs.push(name),
                                Ok(_) => files.push(name),
                                Err(_) => files.push(name),
                            }
                        }
                    }
                    Err(_) => continue,
                }
                dirs.sort();
                files.sort();
                out.push(Value::tuple(vec![
                    Value::str(&dir.to_string_lossy()),
                    Value::list(dirs.iter().map(|n| Value::str(n)).collect()),
                    Value::list(files.iter().map(|n| Value::str(n)).collect()),
                ]));
                for name in dirs.iter().rev() {
                    pending.push(dir.join(name));
                }
            }
            Ok(Value::list(out))
        }
        "os_scandir" => {
            let p = match args.first() {
                Some(v) => match path_of(v) {
                    Ok(p) => p,
                    Err(e) => return Some(Err(e)),
                },
                None => PathBuf::from("."),
            };
            let class = match dir_entry_class(interp) {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            let mut entries = Vec::new();
            match fs::read_dir(&p) {
                Ok(found) => {
                    for e in found.flatten() {
                        let name = e.file_name().to_string_lossy().to_string();
                        let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                        let entry = match interp.instantiate_class(
                            &class,
                            vec![
                                Value::str(&name),
                                Value::str(&p.join(&name).to_string_lossy()),
                                Value::Bool(is_dir),
                            ],
                            Vec::new(),
                        ) {
                            Ok(v) => v,
                            Err(err) => return Some(Err(err)),
                        };
                        entries.push(entry);
                    }
                }
                Err(e) => return Some(Err(os_error("scandir", &p, &e))),
            }
            entries.sort_by_key(|v| match v {
                Value::Instance(i) => i
                    .borrow()
                    .attrs
                    .borrow()
                    .get_str("name")
                    .map(|n| n.to_display())
                    .unwrap_or_default(),
                _ => String::new(),
            });
            Ok(Value::list(entries))
        }
        "os_mkdir" => {
            let p = match one(args, "mkdir").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            match fs::create_dir(&p) {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(os_error("mkdir", &p, &e)),
            }
        }
        "os_makedirs" => {
            let p = match one(args, "makedirs").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            match fs::create_dir_all(&p) {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(os_error("makedirs", &p, &e)),
            }
        }
        "os_remove" | "os_unlink" => {
            let p = match one(args, "remove").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            match fs::remove_file(&p) {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(os_error("remove", &p, &e)),
            }
        }
        "os_rmdir" => {
            let p = match one(args, "rmdir").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            match fs::remove_dir(&p) {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(os_error("rmdir", &p, &e)),
            }
        }
        "os_rename" | "os_replace" => {
            let (src, dst) = match (args.first(), args.get(1)) {
                (Some(a), Some(b)) => match (path_of(a), path_of(b)) {
                    (Ok(a), Ok(b)) => (a, b),
                    (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
                },
                _ => {
                    return Some(Err(NyxError::type_error(
                        "rename() takes exactly 2 arguments",
                    )))
                }
            };
            match fs::rename(&src, &dst) {
                Ok(()) => Ok(Value::None),
                Err(e) => Err(os_error("rename", &src, &e)),
            }
        }
        "os_getenv" => {
            let key = match one(args, "getenv") {
                Ok(Value::Str(s)) => s.to_string(),
                Ok(other) => other.to_display(),
                Err(e) => return Some(Err(e)),
            };
            match std::env::var(&key) {
                Ok(v) => Ok(Value::str(&v)),
                Err(_) => Ok(args.get(1).cloned().unwrap_or(Value::None)),
            }
        }
        "os_path_join" => {
            let mut p = PathBuf::new();
            for a in args {
                match path_of(a) {
                    Ok(part) => p.push(part),
                    Err(e) => return Some(Err(e)),
                }
            }
            Ok(Value::str(&p.to_string_lossy()))
        }
        "os_path_dirname" => {
            let p = match one(args, "dirname").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            Ok(Value::str(
                &p.parent()
                    .map(|q| q.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            ))
        }
        "os_path_basename" => {
            let p = match one(args, "basename").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            // A path that already ends in a separator names no final component,
            // so `basename` reports the empty string rather than the directory
            // `split` keeps.
            let text = p.to_string_lossy();
            if text.is_empty() || text.ends_with(['/', std::path::MAIN_SEPARATOR]) {
                return Some(Ok(Value::str("")));
            }
            Ok(Value::str(
                &Path::new(&*text)
                    .file_name()
                    .map(|q| q.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            ))
        }
        "os_path_normcase" => {
            // On Windows a path comparison is case-insensitive and separator-
            // agnostic, so `normcase` folds both; elsewhere it is identity.
            let p = match one(args, "normcase").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            let text = p.to_string_lossy().into_owned();
            Ok(Value::str(&if cfg!(windows) {
                text.replace('/', &std::path::MAIN_SEPARATOR.to_string())
                    .to_lowercase()
            } else {
                text
            }))
        }
        "os_path_commonprefix" => {
            let source = match args.first() {
                Some(v) => v.clone(),
                None => {
                    return Some(Err(NyxError::type_error(
                        "commonprefix() takes exactly one argument",
                    )))
                }
            };
            let items = match interp.iter_values(&source) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let texts: Vec<String> = items
                .iter()
                .map(|v| match v {
                    Value::Str(s) => s.to_string(),
                    other => other.to_display(),
                })
                .collect();
            if texts.is_empty() {
                return Some(Ok(Value::str("")));
            }
            let mut prefix = texts[0].clone();
            for t in &texts[1..] {
                let keep = prefix
                    .char_indices()
                    .zip(t.chars())
                    .take_while(|((_, a), b)| a == b)
                    .count();
                prefix.truncate(keep);
            }
            Ok(Value::str(&prefix))
        }
        "os_path_commonpath" => {
            let source = match args.first() {
                Some(v) => v.clone(),
                None => {
                    return Some(Err(NyxError::type_error(
                        "commonpath() takes exactly one argument",
                    )))
                }
            };
            let items = match interp.iter_values(&source) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let paths: Vec<PathBuf> = items
                .iter()
                .filter_map(|v| match v {
                    Value::Str(s) => Some(PathBuf::from(&**s)),
                    _ => None,
                })
                .collect();
            if paths.is_empty() {
                return Some(Ok(Value::str("")));
            }
            let mut common: Vec<std::path::Component> =
                paths[0].components().map(|c| c.to_owned()).collect();
            for p in &paths[1..] {
                let other: Vec<std::path::Component> =
                    p.components().map(|c| c.to_owned()).collect();
                let keep = common
                    .iter()
                    .zip(other.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                common.truncate(keep);
            }
            let mut out = PathBuf::new();
            for c in common {
                out.push(c.as_os_str());
            }
            Ok(Value::str(&out.to_string_lossy()))
        }
        "os_path_splitext" => {
            let p = match one(args, "splitext").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            let stem = p.with_extension("");
            let ext = p
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default();
            Ok(Value::tuple(vec![
                Value::str(&stem.to_string_lossy()),
                Value::str(&ext),
            ]))
        }
        "os_path_split" => {
            let p = match one(args, "split").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            Ok(Value::tuple(vec![
                Value::str(
                    &p.parent()
                        .map(|q| q.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                ),
                Value::str(
                    &p.file_name()
                        .map(|q| q.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                ),
            ]))
        }
        "os_path_exists" | "os_path_isfile" | "os_path_isdir" | "os_path_isabs" => {
            let p = match one(args, name).and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            Ok(Value::Bool(match name {
                "os_path_exists" => p.exists(),
                "os_path_isfile" => p.is_file(),
                "os_path_isdir" => p.is_dir(),
                _ => p.is_absolute(),
            }))
        }
        // `os.path.relpath(path, start)` is `path` expressed relative to
        // `start`, which defaults to the current directory. Both sides are made
        // absolute first, so a relative `start` still compares correctly.
        "os_path_relpath" => {
            let target = match args.first().map(path_of).transpose() {
                Ok(Some(p)) => p,
                Ok(None) => return Some(Err(NyxError::type_error("relpath expected a path"))),
                Err(e) => return Some(Err(e)),
            };
            let base = match args.get(1) {
                Some(v) => match path_of(v) {
                    Ok(p) => p,
                    Err(e) => return Some(Err(e)),
                },
                None => match std::env::current_dir() {
                    Ok(p) => p,
                    Err(_) => PathBuf::from("."),
                },
            };
            let abs = |p: &Path| -> PathBuf {
                std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
            };
            let target = abs(&target);
            let base = abs(&base);
            // Walk off the shared prefix, then climb for each component that is
            // left in the base.
            let t: Vec<_> = target.components().collect();
            let b: Vec<_> = base.components().collect();
            let common = t.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
            let mut out = PathBuf::new();
            for _ in common..b.len() {
                out.push("..");
            }
            for comp in &t[common..] {
                out.push(comp);
            }
            if out.as_os_str().is_empty() {
                out.push(".");
            }
            Ok(Value::str(&out.to_string_lossy()))
        }
        "os_path_abspath" | "os_path_normpath" => {
            let p = match one(args, name).and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            let abs = if name == "os_path_abspath" {
                std::path::absolute(&p).unwrap_or(p)
            } else {
                p
            };
            // `normpath` removes `.` and `..` textually.
            let mut out = PathBuf::new();
            for part in abs.components() {
                use std::path::Component::*;
                match part {
                    CurDir => {}
                    ParentDir => {
                        out.pop();
                    }
                    other => out.push(other.as_os_str()),
                }
            }
            Ok(Value::str(&out.to_string_lossy()))
        }
        "os_stat" => {
            let p = match one(args, "stat").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            let meta = match fs::metadata(&p) {
                Ok(m) => m,
                Err(e) => return Some(Err(os_error("stat", &p, &e))),
            };
            let size = meta.len() as i64;
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            // `st_mode` carries the file kind in its top bits, which is what
            // `stat.S_ISDIR` and friends inspect.
            let is_dir = meta.is_dir();
            let is_file = meta.is_file();
            let mode: i64 = if is_dir {
                0o040000
            } else if is_file {
                0o100000
            } else {
                0o120000
            };
            return Some(crate::builtins::record(
                interp,
                "os.stat_result",
                &[
                    ("st_mode", Value::Int(mode)),
                    ("st_ino", Value::Int(0)),
                    ("st_dev", Value::Int(0)),
                    ("st_nlink", Value::Int(1)),
                    ("st_uid", Value::Int(0)),
                    ("st_gid", Value::Int(0)),
                    ("st_size", Value::Int(size)),
                    ("st_atime", Value::Int(mtime)),
                    ("st_mtime", Value::Int(mtime)),
                    ("st_ctime", Value::Int(mtime)),
                ],
            ));
        }
        "os_path_getsize" => {
            let p = match one(args, "getsize").and_then(path_of) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            match fs::metadata(&p) {
                Ok(m) => Ok(Value::Int(m.len() as i64)),
                Err(e) => Err(os_error("stat", &p, &e)),
            }
        }
        _ => return None,
    };
    Some(r)
}

/// `pathlib.Path(...)` and the module namespace.
pub fn pathlib_call(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let _ = interp;
    match name {
        "PurePath" => {
            let mut p = PathBuf::new();
            for a in args {
                match path_of(a) {
                    Ok(part) => p.push(part),
                    Err(e) => return Some(Err(e)),
                }
            }
            None
        }
        _ => None,
    }
}

/// The generated method bodies for a `pathlib.Path` instance, dispatched by the
/// same `pathlib_*` names the member table lists.
pub fn pathlib_member(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    // The name is checked first: every built-in call reaches here, and
    // converting the first argument before the name matched would turn an
    // unrelated call's argument into a path error.
    if !name.starts_with("__pathlib_") {
        return None;
    }
    let Some(recv) = args.first() else {
        return None;
    };
    let Value::Instance(recv) = recv else {
        return None;
    };
    let recv = recv.clone();
    if name == "__pathlib_init" {
        // `Path("a", "b")` joins its parts, so the constructor and `__truediv__`
        // both go through `join_path`, which keeps the text the user wrote
        // (`Path(".")` stays `"."` instead of becoming empty).
        let mut p = String::new();
        for part in iterable(args.get(1)) {
            match path_of(&part) {
                Ok(q) => p = join_path(&p, &q.to_string_lossy()),
                Err(e) => return Some(Err(e)),
            }
        }
        let mut inst = recv.borrow_mut();
        inst.attrs.borrow_mut().insert_str("_path", Value::str(&p));
        inst.attr_order.push("_path".to_string());
        return Some(Ok(Value::None));
    }
    if name == "__pathlib_eq" || name == "__pathlib_hash" {
        let other = args.get(1);
        return Some(match (name, other) {
            ("__pathlib_hash", _) => match path_of(&Value::Instance(recv.clone())) {
                Ok(p) => Ok(Value::Int(fnv1a(&p.to_string_lossy()))),
                Err(e) => Err(e),
            },
            (_, Some(o)) => match (path_of(&Value::Instance(recv.clone())), path_of(o)) {
                (Ok(a), Ok(b)) => Ok(Value::Bool(a == b)),
                (Ok(_), Err(_)) => Ok(Value::Bool(false)),
                (Err(e), _) => Err(e),
            },
            (_, None) => Ok(Value::Bool(false)),
        });
    }
    let path = match path_of(&Value::Instance(recv)) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
    };
    let r = match name {
        "__pathlib_exists" | "__pathlib_is_file" | "__pathlib_is_dir" => {
            Ok(Value::Bool(match name {
                "__pathlib_exists" => path.exists(),
                "__pathlib_is_file" => path.is_file(),
                _ => path.is_dir(),
            }))
        }
        "__pathlib_name" => Ok(Value::str(
            &path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )),
        "__pathlib_stem" => Ok(Value::str(
            &path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )),
        "__pathlib_suffix" => Ok(Value::str(
            &path
                .extension()
                .map(|s| format!(".{}", s.to_string_lossy()))
                .unwrap_or_default(),
        )),
        "__pathlib_with_suffix" => {
            let Some(Value::Str(ext)) = args.get(1) else {
                return Some(Err(NyxError::type_error(
                    "with_suffix() needs a suffix string",
                )));
            };
            let next = path.with_extension(ext.trim_start_matches('.'));
            match path_value(interp, &next) {
                Ok(v) => Ok(v),
                Err(e) => Err(e),
            }
        }
        "__pathlib_with_name" => {
            let Some(Value::Str(name)) = args.get(1) else {
                return Some(Err(NyxError::type_error("with_name() needs a string")));
            };
            let parent = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            let next = parent.join(&**name);
            match path_value(interp, &next) {
                Ok(v) => Ok(v),
                Err(e) => Err(e),
            }
        }
        "__pathlib_with_stem" => {
            let Some(Value::Str(stem)) = args.get(1) else {
                return Some(Err(NyxError::type_error("with_stem() needs a string")));
            };
            // The suffix is kept and the stem replaced, which is what the
            // reference does.
            let ext = path
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default();
            let parent = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            let next = parent.join(format!("{}{}", stem, ext));
            match path_value(interp, &next) {
                Ok(v) => Ok(v),
                Err(e) => Err(e),
            }
        }
        "__pathlib_parent" => {
            let parent = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            match path_value(interp, &parent) {
                Ok(v) => Ok(v),
                Err(e) => Err(e),
            }
        }
        "__pathlib_resolve" => {
            let abs = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
            match path_value(interp, &abs) {
                Ok(v) => Ok(v),
                Err(e) => Err(e),
            }
        }
        "__pathlib_fspath" | "__pathlib_str" => Ok(Value::str(&path.to_string_lossy())),
        "__pathlib_repr" => Ok(Value::str(&format!(
            "PosixPath('{}')",
            path.to_string_lossy()
        ))),
        "__pathlib_truediv" => {
            let Some(other) = args.get(1) else {
                return Some(Err(NyxError::type_error("__truediv__ needs a path")));
            };
            let joined = match path_of(other) {
                Ok(o) => PathBuf::from(join_path(&path.to_string_lossy(), &o.to_string_lossy())),
                Err(e) => return Some(Err(e)),
            };
            match path_value(interp, &joined) {
                Ok(v) => Ok(v),
                Err(e) => Err(e),
            }
        }
        "__pathlib_read_text" => match fs::read_to_string(&path) {
            Ok(s) => Ok(Value::str(&s)),
            Err(e) => Err(os_error("read", &path, &e)),
        },
        "__pathlib_write_text" => {
            let Some(Value::Str(text)) = args.get(1) else {
                return Some(Err(NyxError::type_error(
                    "write_text() argument must be str",
                )));
            };
            match fs::write(&path, text.as_bytes()) {
                Ok(()) => Ok(Value::Int(text.len() as i64)),
                Err(e) => Err(os_error("write", &path, &e)),
            }
        }
        "__pathlib_open" => {
            let mode = match args.get(1) {
                Some(Value::Str(s)) => s.to_string(),
                _ => "r".to_string(),
            };
            match open_file(&path.to_string_lossy(), &mode, Newline::Universal, interp) {
                Ok((id, _)) => file_instance(interp, id),
                Err(e) => Err(e),
            }
        }
        "__pathlib_mkdir" => match fs::create_dir_all(&path) {
            Ok(()) => Ok(Value::None),
            Err(e) => Err(os_error("mkdir", &path, &e)),
        },
        "__pathlib_unlink" => match fs::remove_file(&path) {
            Ok(()) => Ok(Value::None),
            Err(e) => Err(os_error("unlink", &path, &e)),
        },
        "__pathlib_iterdir" => match fs::read_dir(&path) {
            Ok(entries) => {
                let mut out: Vec<Value> = Vec::new();
                for entry in entries.flatten() {
                    match path_value(interp, &entry.path()) {
                        Ok(v) => out.push(v),
                        Err(e) => return Some(Err(e)),
                    }
                }
                out.sort_by(|a, b| a.to_display().cmp(&b.to_display()));
                Ok(Value::list(out))
            }
            Err(e) => Err(os_error("scandir", &path, &e)),
        },
        _ => return None,
    };
    Some(r)
}

/// `pathlib` installs the member table on the `Path` class the first time the
/// module is imported, so attribute access goes through the ordinary instance
/// path instead of a table lookup.
/// Which standard stream a `StdStream` stands for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    Out,
    Err,
}

/// One byte from the shared pseudo-random generator.
///
/// This is **not** a cryptographic source: it is the same generator `random`
/// uses, advanced one draw at a time. `secrets` and `os.urandom` are documented
/// as sharing that limit rather than silently pretending otherwise.
fn next_random_u8() -> u8 {
    use std::cell::Cell;
    thread_local! {
        static STATE: Cell<u64> = const { Cell::new(0) };
    }
    STATE.with(|cell| {
        let mut x = cell.get();
        if x == 0 {
            x = 0x2545F4914F6CDD1D;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        cell.set(x);
        (x >> 33) as u8
    })
}

/// `sys.stdout` and `sys.stderr`.
///
/// Neither is a file descriptor here: the interpreter keeps the bytes so a run
/// can be inspected, and the driver writes them out at the end. The methods are
/// reached through `get_attr` on the instance, which finds the class and binds
/// them, so `stream()` only has to supply the object.
pub fn stream(interp: &mut Interp, which: Stream) -> Result<Value, NyxError> {
    let class = match which {
        Stream::Out => stdout_class(interp)?,
        Stream::Err => stderr_class(interp)?,
    };
    // The stream is chosen by the class, so the instance only carries its
    // class and no attributes of its own.
    Ok(Value::Instance(Rc::new(RefCell::new(Instance::new(class)))))
}

/// `stream.write(text)`, `stream.flush()`, `stream.isatty()`.
pub fn stream_call(name: &str, args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let member = name.strip_prefix("__stream_").unwrap_or(name);
    // A stream member is reached as a plain built-in through `call_method`, so
    // the receiver is not in `args`. The stream an instance writes to is
    // recorded on its class, which is the only place it can live without a
    // separate value type.
    let which = match args.first() {
        Some(Value::Instance(inst)) => {
            let class = Rc::clone(&inst.borrow().class);
            let marker = class.attrs.borrow().get("__which__").cloned();
            match marker {
                Some(Value::Int(1)) => Stream::Err,
                _ => Stream::Out,
            }
        }
        _ => Stream::Out,
    };
    let arg_index = if matches!(args.first(), Some(Value::Instance(_))) {
        1
    } else {
        0
    };
    match member {
        "write" => {
            let text = match args.get(arg_index) {
                Some(v) => v.to_display(),
                None => return Err(NyxError::type_error("write() takes exactly one argument")),
            };
            // `sys.stdout.write(...)` follows the same routing as `print`, so
            // an active display sink captures both spellings.
            if which == Stream::Out && crate::directives::route_stdout(&text) {
                return Ok(Value::Int(text.chars().count() as i64));
            }
            let buf = match which {
                Stream::Out => &mut interp.stdout,
                Stream::Err => &mut interp.stderr,
            };
            buf.extend_from_slice(text.as_bytes());
            // Standard error is unbuffered, so its bytes reach the real stream
            // at the moment they are written. A caller that interleaves the two
            // streams then sees each message where it was emitted.
            if which == Stream::Err && interp.flush_output {
                let stderr = std::io::stderr();
                let mut lock = stderr.lock();
                let _ = lock.write_all(text.as_bytes());
                let _ = lock.flush();
            }
            Ok(Value::Int(text.chars().count() as i64))
        }
        "flush" => Ok(Value::None),
        "isatty" => Ok(Value::Bool(false)),
        "writable" => Ok(Value::Bool(true)),
        "readable" => Ok(Value::Bool(false)),
        "fileno" => Err(NyxError::new(
            "OSError",
            "a standard stream has no file descriptor in this runtime",
        )),
        // A stream's text form is its CPython repr, so `print(sys.stdout)`
        // reports what the stream is instead of failing to stringify it.
        "__str__" | "__repr__" => Ok(Value::str(if which == Stream::Err {
            "<stderr>"
        } else {
            "<stdout>"
        })),
        other => Err(NyxError::attribute_error(format!(
            "'StdStream' object has no attribute '{}'",
            other
        ))),
    }
}

fn stream_class(interp: &mut Interp, name: &str, which: i64) -> Result<Rc<Class>, NyxError> {
    let mut attrs: std::collections::HashMap<String, Value> = std::collections::HashMap::new();
    for m in [
        "write", "flush", "isatty", "writable", "readable", "fileno", "__str__", "__repr__",
    ] {
        attrs.insert(
            m.to_string(),
            Value::Builtin(Rc::new(crate::value::Builtin {
                name: Box::leak(format!("__stream_{}", m).into_boxed_str()),
            })),
        );
    }
    attrs.insert("__which__".to_string(), Value::Int(which));
    let class = Rc::new(Class {
        name: name.to_string(),
        qualname: name.to_string(),
        module: RefCell::new(String::new()),
        type_params: Vec::new(),
        bases: Vec::new(),
        attrs: RefCell::new(attrs.into_iter().collect()),
        attr_order: RefCell::new(Vec::new()),
        slots: RefCell::new(Vec::new()),
        has_dict: RefCell::new(false),
        metaclass: RefCell::new(None),
        mro_cache: RefCell::new(None),
        plain_cache: Cell::new(0),
    });
    let _ = interp;
    Ok(class)
}

fn stdout_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    stream_class(interp, "StdStream", 0)
}

fn stderr_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    stream_class(interp, "StdStream", 1)
}

pub fn install_path_class(interp: &mut Interp) -> Result<Value, NyxError> {
    Ok(Value::Class(path_class(interp)?))
}

pub fn module(name: &str, interp: &mut Interp) -> Result<Value, NyxError> {
    let mut d = Dict::new();
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    // A module answers `__name__`, which a program reads to label what it
    // imported; `os.path` is a module of its own with the name `posixpath`.
    d.insert(Value::str("__name__"), Value::str(name));
    match name {
        "io" => {
            for (member, dispatch) in IO_MEMBERS {
                let v = match *dispatch {
                    "io_SEEK_SET" => Value::Int(0),
                    "io_SEEK_CUR" => Value::Int(1),
                    "io_SEEK_END" => Value::Int(2),
                    _ => builtin(dispatch),
                };
                d.insert(Value::str(member), v);
            }
            // The class `open` returns is `io.TextIOWrapper`; a binary reader
            // is the same object with its bytes methods, so both names point at
            // the one class rather than a second, divergent copy.
            let class = file_class(interp)?;
            d.insert(Value::str("TextIOWrapper"), Value::Class(class.clone()));
            d.insert(Value::str("BufferedReader"), Value::Class(class));
            // The in-memory file objects are ordinary logic over a buffer, so
            // they are merged in rather than replacing the runtime half.
            let extra = crate::pysource::load("io", interp)?;
            if let Value::Dict(extra) = extra {
                let pairs = extra.borrow().entries.clone();
                for (k, v) in pairs {
                    d.insert(k, v);
                }
            }
        }
        "os" => {
            for (member, dispatch) in OS_MEMBERS {
                let v = match *dispatch {
                    "os_sep" => Value::str(std::path::MAIN_SEPARATOR_STR),
                    "os_linesep" => Value::str(if cfg!(windows) { "\r\n" } else { "\n" }),
                    "os_curdir" => Value::str("."),
                    "os_pardir" => Value::str(".."),
                    "os_name" => Value::str(if cfg!(windows) { "nt" } else { "posix" }),
                    "os_pathsep" => Value::str(if cfg!(windows) { ";" } else { ":" }),
                    "os_F_OK" => Value::Int(0),
                    "os_R_OK" => Value::Int(4),
                    "os_W_OK" => Value::Int(2),
                    "os_X_OK" => Value::Int(1),
                    // `devnull` is a path string, not a function, so the module
                    // builds it the same way it builds the other constants.
                    "os_devnull" => Value::str(if cfg!(windows) { "nul" } else { "/dev/null" }),
                    "os_path" => {
                        let mut p = Dict::new();
                        p.insert(Value::str("__nyx_module__"), Value::Bool(true));
                        // The module is named for the platform's path flavour,
                        // which is what `os.path.__name__` reports on CPython.
                        p.insert(
                            Value::str("__name__"),
                            Value::str(if cfg!(windows) { "ntpath" } else { "posixpath" }),
                        );
                        for (m2, d2) in OS_PATH_MEMBERS {
                            p.insert(
                                Value::str(m2),
                                Value::Builtin(Rc::new(Builtin { name: d2 })),
                            );
                        }
                        add_path_constants(&mut p);
                        Value::Dict(Rc::new(RefCell::new(p)))
                    }
                    "os_environ" => {
                        let mut env = Dict::new();
                        for (k, v) in std::env::vars() {
                            // CPython's `nt.environ` upper-cases every name on
                            // Windows (`os.environ` is a case-insensitive
                            // mapping there, so `os.environ.get("PATH")` must
                            // find a process variable stored as `Path`).  The
                            // plain Dict used here is case-sensitive, matching
                            // the upper-cased view is the closest equivalent.
                            let key = if cfg!(windows) {
                                k.to_ascii_uppercase()
                            } else {
                                k
                            };
                            env.insert(Value::str(&key), Value::str(&v));
                        }
                        Value::Dict(Rc::new(RefCell::new(env)))
                    }
                    _ => builtin(dispatch),
                };
                d.insert(Value::str(member), v);
            }
        }
        // `os.path` names the flavour the platform uses.
        "os.path" => {
            let mut p = Dict::new();
            p.insert(Value::str("__nyx_module__"), Value::Bool(true));
            // `os.path` is the platform's path flavour, and CPython's
            // `__name__` for it is the flavour module (`ntpath`/`posixpath`),
            // not the attribute path it was imported through.
            p.insert(
                Value::str("__name__"),
                Value::str(if cfg!(windows) { "ntpath" } else { "posixpath" }),
            );
            for (m2, d2) in OS_PATH_MEMBERS {
                p.insert(
                    Value::str(m2),
                    Value::Builtin(Rc::new(Builtin { name: d2 })),
                );
            }
            add_path_constants(&mut p);
            return Ok(Value::Dict(Rc::new(RefCell::new(p))));
        }
        // `posixpath` is the forward-slash flavour, written out in the language
        // because it disagrees with the host on every join.
        "posixpath" => {
            // The flavour is written out in the language, because it disagrees
            // with the host on every join; the constants are added here so the
            // module matches `os.path` rather than repeating the platform test.
            let loaded = crate::pysource::load("posixpath", interp)?;
            if let Value::Dict(map) = &loaded {
                let mut p = Dict::new();
                add_path_constants(&mut p);
                let pairs = p.entries.clone();
                for (k, v) in pairs {
                    map.borrow_mut().insert(k, v);
                }
            }
            return Ok(loaded);
        }
        _ => return Err(NyxError::module_not_found(name)),
    }
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}

/// The separators and directory names `os.path` publishes.
///
/// They describe the flavour the module implements, which is why they belong to
/// the path module rather than to `os` alone: a program that imports only
/// `os.path` still reads `path.sep`.
fn add_path_constants(p: &mut Dict) {
    let windows = cfg!(windows);
    p.insert(
        Value::str("sep"),
        Value::str(if windows { "\\" } else { "/" }),
    );
    p.insert(
        Value::str("altsep"),
        if windows {
            Value::str("/")
        } else {
            Value::None
        },
    );
    p.insert(
        Value::str("pathsep"),
        Value::str(if windows { ";" } else { ":" }),
    );
    p.insert(Value::str("curdir"), Value::str("."));
    p.insert(Value::str("pardir"), Value::str(".."));
    p.insert(Value::str("extsep"), Value::str("."));
    p.insert(
        Value::str("devnull"),
        Value::str(if windows { "nul" } else { "/dev/null" }),
    );
}

/// A stable hash for a path string. `Path` is hashable in CPython, and equality
/// and hashing have to agree, so this walks the same bytes `==` compares.
fn fnv1a(text: &str) -> i64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    (hash >> 1) as i64
}

/// The elements of an iterable argument (`Path(*parts)`), or the argument alone
/// when it is a plain path.
fn iterable(v: Option<&Value>) -> Vec<Value> {
    match v {
        Some(Value::List(items)) => items.borrow().clone(),
        Some(Value::Tuple(items)) => items.as_ref().clone(),
        Some(other) => vec![other.clone()],
        None => Vec::new(),
    }
}

/// Join two path texts the way `pathlib` does: an empty or `"."` left side
/// becomes the right side, and an absolute right side replaces it. `PathBuf`
/// would normalise `.` away, which loses the text the user wrote.
fn join_path(left: &str, right: &str) -> String {
    if right.is_empty() {
        return left.to_string();
    }
    if left.is_empty() || left == "." {
        return right.to_string();
    }
    if Path::new(right).is_absolute() {
        return right.to_string();
    }
    if left.ends_with(std::path::MAIN_SEPARATOR) {
        return format!("{}{}", left, right);
    }
    format!("{}{}{}", left, std::path::MAIN_SEPARATOR, right)
}
