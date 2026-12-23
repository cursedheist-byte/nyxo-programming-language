//! Modules written in NYXO source and executed on import.
//!
//! `docs/spec/02-python-compatibility.md:205` splits the standard library by
//! kind, and the "pure logic" tier is meant to be NYXO rather than Rust. Running
//! real source also dogfoods the language: a bug in `with`, a generator or a
//! decorator shows up here instead of hiding until a user finds it.
//!
//! Each module is a `&'static str` that is executed once per import into a
//! fresh scope. The scope becomes the module dict, so `import textwrap` and
//! `from textwrap import dedent` both work without any member table.

use crate::interp::Interp;
use crate::value::{Dict, NyxError, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// The NYXO source for a pure-logic module, or `None` when the module is not
/// one of them.
const PICKLE: &str = include_str!("pylib/pickle.py");

/// In-memory file objects.
///
/// `StringIO` and `BytesIO` are the two file objects a program builds rather
/// than opens, so they are ordinary logic over a buffer: the text one holds a
/// string, the bytes one a `bytes` value, and both answer the read and write
/// methods the file protocol names.
const IO_EXTRA: &str = include_str!("pylib/io.py");

const QUEUE: &str = include_str!("pylib/queue.py");

const CONCURRENT_FUTURES: &str = include_str!("pylib/concurrent/futures.py");

const COLLECTIONS_EXTRA: &str = include_str!("pylib/collections/__init__.py");

/// The half of `struct` that is ordinary logic: a compiled format is a small
/// object that remembers its spec and forwards to the module functions.
const STRUCT_EXTRA: &str = include_str!("pylib/struct.py");

/// The base encodings `base64` documents beyond the runtime's own.
///
/// Each is a table-driven transform over the bytes, so it is ordinary logic.
const BASE64_EXTRA: &str = include_str!("pylib/base64.py");

/// The half of `json` that is ordinary logic. `dumps`/`loads` are the runtime
/// engine; the encoder and decoder are the classes a program subclasses to
/// override one hook, so they delegate to it.
const JSON_EXTRA: &str = include_str!("pylib/json.py");

/// `collections.abc`, the abstract base classes.
///
/// Nothing here is consulted by the interpreter: `isinstance` against these
/// classes answers through the class hierarchy, so a class that subclasses
/// `Sequence` is one, and a built-in list is not, exactly as CPython behaves
/// when the ABC is not registered. What the module supplies is the names a
/// program imports.
const COLLECTIONS_ABC: &str = include_str!("pylib/collections/abc.py");

/// The part of `itertools` that is ordinary logic rather than a runtime
/// iterator. `zip_longest` fills the short iterables with `fillvalue`, which is
/// a loop over the inputs rather than anything the runtime has to provide.
const ITERTOOLS_EXTRA: &str = include_str!("pylib/itertools.py");

const FUNCTOOLS_EXTRA: &str = include_str!("pylib/functools.py");

const EMAIL_ITERATORS: &str = include_str!("pylib/email/iterators.py");

const EMAIL_POLICYBASE: &str = include_str!("pylib/email/_policybase.py");

const EMAIL_ENCODED_WORDS: &str = include_str!("pylib/email/_encoded_words.py");

const EMAIL_MESSAGE: &str = include_str!("pylib/email/message.py");

const EMAIL_FEEDPARSER: &str = include_str!("pylib/email/feedparser.py");

const EMAIL_PARSER: &str = include_str!("pylib/email/parser.py");

const EMAIL_GENERATOR: &str = include_str!("pylib/email/generator.py");

const EMAIL_MIME_BASE: &str = include_str!("pylib/email/mime/base.py");
const EMAIL_MIME_NONMULTIPART: &str = include_str!("pylib/email/mime/nonmultipart.py");
const EMAIL_MIME_MULTIPART: &str = include_str!("pylib/email/mime/multipart.py");
const EMAIL_MIME_TEXT: &str = include_str!("pylib/email/mime/text.py");
const EMAIL_MIME_APPLICATION: &str = include_str!("pylib/email/mime/application.py");
const EMAIL_MIME_MESSAGE: &str = include_str!("pylib/email/mime/message.py");
const EMAIL_MIME_AUDIO: &str = include_str!("pylib/email/mime/audio.py");
const EMAIL_MIME_IMAGE: &str = include_str!("pylib/email/mime/image.py");
const EMAIL_MIME: &str = include_str!("pylib/email/mime/__init__.py");

const EMAIL_HEADER_VALUE_PARSER: &str = include_str!("pylib/email/_header_value_parser.py");

const EMAIL_POLICY: &str = include_str!("pylib/email/policy.py");

const EMAIL_HEADERRECISTRY: &str = include_str!("pylib/email/headerregistry.py");

const EMAIL_CONTENTMANAGER: &str = include_str!("pylib/email/contentmanager.py");

const TOKEN: &str = include_str!("pylib/token.py");

const KEYWORD: &str = include_str!("pylib/keyword.py");

const HTML: &str = include_str!("pylib/html/__init__.py");

const HTML_ENTITIES: &str = include_str!("pylib/html/entities.py");

pub fn source(name: &str) -> Option<&'static str> {
    match name {
        "textwrap" => Some(TEXTWRAP),
        "contextlib" => Some(CONTEXTLIB),
        "copy" => Some(COPY),
        "copyreg" => Some(COPYREG),
        "abc" => Some(ABC),
        "enum" => Some(ENUM),
        "typing" => Some(TYPING),
        "urllib.parse" => Some(URLLIB_PARSE),
        // The `urllib` package itself, so `import urllib.parse` and
        // `from urllib import parse` both resolve.
        "urllib" => Some(""),
        "traceback" => Some(TRACEBACK),
        "warnings" => Some(WARNINGS),
        "logging" => Some(LOGGING),
        "pickle" => Some(PICKLE),
        "queue" => Some(QUEUE),
        "concurrent.futures" => Some(CONCURRENT_FUTURES),
        "collections" => Some(COLLECTIONS_EXTRA),
        "functools" => Some(FUNCTOOLS_EXTRA),
        "itertools" => Some(ITERTOOLS_EXTRA),
        "collections.abc" => Some(COLLECTIONS_ABC),
        "json" => Some(JSON_EXTRA),
        "struct" => Some(STRUCT_EXTRA),
        "io" => Some(IO_EXTRA),
        "base64" => Some(BASE64_EXTRA),
        "posixpath" => Some(POSIXPATH),
        "heapq" => Some(HEAPQ),
        "bisect" => Some(BISECT),
        "glob" => Some(GLOB),
        "shutil" => Some(SHUTIL),
        "fnmatch" => Some(FNMATCH),
        "shlex" => Some(SHLEX),
        "platform" => Some(PLATFORM),
        "csv" => Some(CSV),
        "configparser" => Some(CONFIGPARSER),
        "argparse" => Some(ARGPARSE),
        "pprint" => Some(PPRINT),
        "numbers" => Some(NUMBERS),
        "weakref" => Some(WEAKREF),
        "filecmp" => Some(FILECMP),
        "codecs" => Some(CODECS),
        "mimetypes" => Some(MIMETYPES),
        "locale" => Some(LOCALE),
        "getpass" => Some(GETPASS),
        "inspect" => Some(INSPECT),
        "ipaddress" => Some(IPADDRESS),
        "gettext" => Some(GETTEXT),
        "importlib" => Some(IMPORTLIB),
        "importlib.util" => Some(IMPORTLIB_UTIL),
        "importlib.machinery" => Some(IMPORTLIB_MACHINERY),
        "unittest" => Some(UNITTEST),
        "ast" => Some(AST),
        "email" => Some(EMAIL),
        "email.header" => Some(EMAIL_HEADER),
        "quopri" => Some(QUOPRI),
        "email.errors" => Some(EMAIL_ERRORS),
        "email.quoprimime" => Some(EMAIL_QUOPRIMIME),
        "email.utils" => Some(EMAIL_UTILS),
        "email.base64mime" => Some(EMAIL_BASE64MIME),
        "email.encoders" => Some(EMAIL_ENCODERS),
        "email.charset" => Some(EMAIL_CHARSET),
        "email.iterators" => Some(EMAIL_ITERATORS),
        "email._policybase" => Some(EMAIL_POLICYBASE),
        "email._encoded_words" => Some(EMAIL_ENCODED_WORDS),
        "email.message" => Some(EMAIL_MESSAGE),
        "email.feedparser" => Some(EMAIL_FEEDPARSER),
        "email.parser" => Some(EMAIL_PARSER),
        "email.generator" => Some(EMAIL_GENERATOR),
        "email._header_value_parser" => Some(EMAIL_HEADER_VALUE_PARSER),
        "email.policy" => Some(EMAIL_POLICY),
        "email.headerregistry" => Some(EMAIL_HEADERRECISTRY),
        "email.contentmanager" => Some(EMAIL_CONTENTMANAGER),
        "email.mime.base" => Some(EMAIL_MIME_BASE),
        "email.mime.nonmultipart" => Some(EMAIL_MIME_NONMULTIPART),
        "email.mime.multipart" => Some(EMAIL_MIME_MULTIPART),
        "email.mime.text" => Some(EMAIL_MIME_TEXT),
        "email.mime.application" => Some(EMAIL_MIME_APPLICATION),
        "email.mime.message" => Some(EMAIL_MIME_MESSAGE),
        "email.mime.audio" => Some(EMAIL_MIME_AUDIO),
        "email.mime.image" => Some(EMAIL_MIME_IMAGE),
        "email.mime" => Some(EMAIL_MIME),
        "calendar" => Some(CALENDAR),
        "difflib" => Some(DIFFLIB),
        "decimal" => Some(DECIMAL),
        "fractions" => Some(FRACTIONS),
        "statistics" => Some(STATISTICS),
        "token" => Some(TOKEN),
        "keyword" => Some(KEYWORD),
        "html" => Some(HTML),
        "html.entities" => Some(HTML_ENTITIES),
        _ => None,
    }
}

/// The module dict of a body that has run in `env`.
pub fn module_dict(interp: &mut Interp, name: &str, env: &crate::value::Env) -> Value {
    module_value(interp, name, env)
}

/// Executes a module's source and returns its namespace as a module dict.
pub fn load(name: &str, interp: &mut Interp) -> Result<Value, NyxError> {
    let src = source(name).expect("load is only called for a known module");
    load_source(name, src.to_string(), interp)
}

/// Executes a module whose source is assembled at import time.
///
/// A module whose tables are generated from a database (`unicodedata`) hands
/// its source over from another module instead of keeping one literal here.
pub fn load_assembled(name: &str, src: String, interp: &mut Interp) -> Result<Value, NyxError> {
    load_source(name, src, interp)
}

fn load_source(name: &str, src: String, interp: &mut Interp) -> Result<Value, NyxError> {
    let file = nyx_frontend::source::SourceFile::new(
        format!("<{}>", name),
        src,
        nyx_frontend::Dialect::Nyxo,
    );
    let file_for_body = file.clone();
    let output = nyx_frontend::parse(&file);
    if let Some(first) = output.diagnostics.first() {
        // A parse failure here is a runtime defect, not a user error, so the
        // message names the module instead of the generated file.
        return Err(NyxError::runtime_error(format!(
            "the {} module failed to compile: {}",
            name, first.message
        )));
    }
    let env = module_scope();
    // Module bodies commonly guard with `if __name__ == "__main__":`.
    env.define("__name__", Value::str(name));
    interp.run_module_body_in(file_for_body, &output.module.body, &env)?;
    Ok(module_value(interp, name, &env))
}

/// The scope a module body runs in, seeded with the names it can reach.
pub fn module_scope() -> crate::value::Env {
    // A module body resolves names through its own scope, so the built-ins it
    // uses have to be present the way `self.globals` provides them to a script.
    let env = crate::value::Env::root();
    for name in crate::interp::BUILTIN_NAMES {
        env.define(name, crate::builtins::builtin(name));
    }
    // The two singletons are bound as ordinary names in the script globals, so
    // a module body needs them too; a comparison returning `NotImplemented`
    // would otherwise be a `NameError` inside any pure-logic module.
    env.define("Ellipsis", Value::Ellipsis);
    env.define("NotImplemented", Value::NotImplemented);
    env
}

/// The module dict for a body that has run in `env`.
fn module_value(interp: &mut Interp, name: &str, env: &crate::value::Env) -> Value {
    // The body ran in one root scope, so its bindings are the module's names.
    let mut dict: Dict = Dict::new();
    // A module's own names are the ones its body bound. The scope also holds
    // the built-ins it was seeded with, and those are not module attributes:
    // CPython's `warnings` has `warn` but no `UserWarning`, because the
    // categories are builtins.
    let builtins: Vec<&str> = crate::interp::BUILTIN_NAMES.to_vec();
    for (name, value) in env.0.borrow().vars.iter() {
        if name.starts_with("__") && name.ends_with("__") {
            continue;
        }
        if builtins.contains(&name.as_str()) {
            continue;
        }
        // The singletons seeded alongside them are builtins too, so they are
        // reachable but are not attributes of the module.
        if name == "Ellipsis" || name == "NotImplemented" {
            continue;
        }
        dict.insert(Value::str(name), value.clone());
    }
    dict.insert(Value::str("__nyx_module__"), Value::Bool(true));
    dict.insert(Value::str("__name__"), Value::str(name));
    let dict = Rc::new(RefCell::new(dict));
    // Remember which scope this dict stands for, so `module.attr = value`
    // rebinds the name the module's own functions read.
    interp.module_scopes.insert(
        Rc::as_ptr(&dict) as usize,
        (Rc::clone(&dict), env.clone()),
    );
    Value::Dict(dict)
}

/// `posixpath`: the forward-slash path flavour. The runtime's own path helpers
/// follow the host separator, so the POSIX flavour is written out rather than
/// borrowed, because the two disagree on every join.
const HEAPQ: &str = include_str!("pylib/heapq.py");

const BISECT: &str = include_str!("pylib/bisect.py");

const GLOB: &str = include_str!("pylib/glob.py");

const SHUTIL: &str = include_str!("pylib/shutil.py");

const CALENDAR: &str = include_str!("pylib/calendar.py");
const DIFFLIB: &str = include_str!("pylib/difflib.py");
const DECIMAL: &str = include_str!("pylib/decimal.py");

const FRACTIONS: &str = include_str!("pylib/fractions.py");

const STATISTICS: &str = include_str!("pylib/statistics.py");

const FNMATCH: &str = include_str!("pylib/fnmatch.py");

const SHLEX: &str = include_str!("pylib/shlex.py");

const PLATFORM: &str = include_str!("pylib/platform.py");

const CSV: &str = include_str!("pylib/csv.py");

const CONFIGPARSER: &str = include_str!("pylib/configparser.py");

const ARGPARSE: &str = include_str!("pylib/argparse.py");

const PPRINT: &str = include_str!("pylib/pprint.py");

const NUMBERS: &str = include_str!("pylib/numbers.py");

const WEAKREF: &str = include_str!("pylib/weakref.py");

const FILECMP: &str = include_str!("pylib/filecmp.py");

const CODECS: &str = include_str!("pylib/codecs.py");

const MIMETYPES: &str = include_str!("pylib/mimetypes.py");

const LOCALE: &str = include_str!("pylib/locale.py");

const GETPASS: &str = include_str!("pylib/getpass.py");

const INSPECT: &str = include_str!("pylib/inspect.py");

const IPADDRESS: &str = include_str!("pylib/ipaddress.py");

const GETTEXT: &str = include_str!("pylib/gettext.py");

const IMPORTLIB: &str = include_str!("pylib/importlib/__init__.py");

const IMPORTLIB_UTIL: &str = include_str!("pylib/importlib/util.py");

const IMPORTLIB_MACHINERY: &str = include_str!("pylib/importlib/machinery.py");

const UNITTEST: &str = include_str!("pylib/unittest.py");

const AST: &str = include_str!("pylib/ast.py");

const EMAIL_ERRORS: &str = include_str!("pylib/email/errors.py");

const EMAIL_BASE64MIME: &str = include_str!("pylib/email/base64mime.py");

const QUOPRI: &str = include_str!("pylib/quopri.py");

const EMAIL_HEADER: &str = include_str!("pylib/email/header.py");

const EMAIL: &str = include_str!("pylib/email/__init__.py");

const EMAIL_CHARSET: &str = include_str!("pylib/email/charset.py");

const EMAIL_ENCODERS: &str = include_str!("pylib/email/encoders.py");

const EMAIL_UTILS: &str = include_str!("pylib/email/utils.py");

const EMAIL_QUOPRIMIME: &str = include_str!("pylib/email/quoprimime.py");

const POSIXPATH: &str = include_str!("pylib/posixpath.py");

/// `textwrap`, transcribed from the documented behaviour.
///
/// The module is a natural fit for source: every function is string arithmetic
/// with no runtime support behind it, and writing it out is what proves the
/// language can express it.
const TEXTWRAP: &str = include_str!("pylib/textwrap.py");

/// `contextlib`, written against the runtime's own `with` protocol.
const CONTEXTLIB: &str = include_str!("pylib/contextlib.py");

/// `copy`, following the shallow/deep distinction CPython documents.
const COPY: &str = include_str!("pylib/copy.py");

/// `copyreg`, the reduction registry `pickle` and `copy` share.
const COPYREG: &str = include_str!("pylib/copyreg.py");

/// `abc`, enough for `abstractmethod`, `ABCMeta` and `ABC`.
const ABC: &str = include_str!("pylib/abc.py");

/// `enum`, built from a metaclass so `Color.RED` is a class attribute that is
/// also a real instance.
const ENUM: &str = include_str!("pylib/enum.py");

/// `typing`, restricted to what has a run-time meaning.
///
/// Nothing here is consulted by the interpreter: annotations are not enforced
/// and a generic class is an ordinary class. What the module provides is the
/// names, the identity semantics (`Any is Any`) and a `TypeVar` whose `repr`
/// and attributes match CPython's, so code that imports them at run time keeps
/// working.
const TYPING: &str = include_str!("pylib/typing.py");

/// `urllib.parse`, the URL splitting, joining and escaping functions.
const URLLIB_PARSE: &str = include_str!("pylib/urllib/parse.py");

/// `traceback`, rendering exceptions and their chains.
const TRACEBACK: &str = include_str!("pylib/traceback.py");

/// `warnings`, the filter list and the reporting functions.
const WARNINGS: &str = include_str!("pylib/warnings.py");

/// `logging`, the level filter and record formatting.
const LOGGING: &str = include_str!("pylib/logging.py");
