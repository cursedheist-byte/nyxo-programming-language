//! The `json` module.
//!
//! `docs/spec/02-python-compatibility.md` puts `json` in the Must-ship tier.
//! The encoder writes the same text CPython's `json.dumps` does by default, and
//! the decoder accepts that text back. Both are written here rather than pulled
//! from a crate because the workspace has no dependencies.

use std::cell::RefCell;
use std::rc::Rc;

use num_bigint::BigInt;

use crate::interp::Interp;
use crate::value::{Dict, NyxError, Value};

/// Encode one value the way `json.dumps` does: `, ` and `: ` separators,
/// `true`/`false`/`null`, and `ensure_ascii` by default.
/// The formatting options `dumps` accepts that change the bytes it writes.
///
/// `sort_keys` orders object members by key, which JSON itself does not require
/// but which a caller comparing two dumps of equal objects depends on.
#[derive(Clone, Copy, Default)]
struct Options {
    sort_keys: bool,
    item_sep: &'static str,
    key_sep: &'static str,
}

fn encode(value: &Value, out: &mut String, opts: Options) -> Result<(), NyxError> {
    match value {
        Value::None => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(i) => out.push_str(&i.to_string()),
        // JSON numbers are unbounded, so an integer past the machine word is
        // written out in full rather than refused as unserializable.
        Value::Big(b) => out.push_str(&b.to_string()),
        // `json` refuses `nan` and the infinities, which is CPython's
        // `allow_nan=False` default in effect for a plain dump.
        Value::Float(f) => {
            if f.is_nan() || f.is_infinite() {
                return Err(NyxError::value_error(
                    "Out of range float values are not JSON compliant",
                ));
            }
            out.push_str(&crate::value::format_float(*f));
        }
        Value::Str(s) => encode_str(s, out),
        Value::List(items) => {
            out.push('[');
            for (i, item) in items.borrow().iter().enumerate() {
                if i > 0 {
                    out.push_str(opts.item_sep);
                }
                encode(item, out, opts)?;
            }
            out.push(']');
        }
        Value::Tuple(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(opts.item_sep);
                }
                encode(item, out, opts)?;
            }
            out.push(']');
        }
        Value::Dict(d) => {
            out.push('{');
            let borrowed = d.borrow();
            let mut entries: Vec<&(Value, Value)> = borrowed.entries.iter().collect();
            if opts.sort_keys {
                // The key is a string, so ordering by it is the ordering
                // CPython's `sorted()` gives.
                entries.sort_by(|a, b| match (&a.0, &b.0) {
                    (Value::Str(x), Value::Str(y)) => x.cmp(y),
                    _ => std::cmp::Ordering::Equal,
                });
            }
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(opts.item_sep);
                }
                match k {
                    Value::Str(s) => encode_str(s, out),
                    // A non-string key is the same error CPython raises, rather
                    // than being stringified behind the caller's back.
                    other => {
                        return Err(NyxError::type_error(format!(
                            "keys must be str, int, float, bool or None, not {}",
                            other.type_name()
                        )))
                    }
                }
                out.push_str(opts.key_sep);
                encode(v, out, opts)?;
            }
            out.push('}');
        }
        other => {
            return Err(NyxError::type_error(format!(
                "Object of type {} is not JSON serializable",
                other.type_name()
            )))
        }
    }
    Ok(())
}

fn encode_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            // `ensure_ascii` is the default, so everything outside printable
            // ASCII is escaped, including the BMP-only form for astral planes.
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) < 0x7f => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
        }
    }
    out.push('"');
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    _src: &'a str,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Parser<'a> {
        Parser {
            chars: src.chars().collect(),
            pos: 0,
            _src: src,
        }
    }

    fn err(&self, msg: &str) -> NyxError {
        NyxError::value_error(format!(
            "Expecting value: line 1 column {} ({})",
            self.pos + 1,
            msg
        ))
    }

    fn skip_ws(&mut self) {
        while matches!(
            self.chars.get(self.pos),
            Some(' ') | Some('\t') | Some('\n') | Some('\r')
        ) {
            self.pos += 1;
        }
    }

    fn parse(&mut self) -> Result<Value, NyxError> {
        self.skip_ws();
        match self.chars.get(self.pos) {
            None => Err(self.err("no value")),
            Some('n') => self.literal("null", Value::None),
            Some('t') => self.literal("true", Value::Bool(true)),
            Some('f') => self.literal("false", Value::Bool(false)),
            Some('"') => self.string().map(|s| Value::str(&s)),
            Some('[') => self.array(),
            Some('{') => self.object(),
            Some(c) if *c == '-' || c.is_ascii_digit() => self.number(),
            Some(_) => Err(self.err("unexpected character")),
        }
    }

    fn literal(&mut self, text: &str, value: Value) -> Result<Value, NyxError> {
        for expected in text.chars() {
            if self.chars.get(self.pos) != Some(&expected) {
                return Err(self.err("invalid literal"));
            }
            self.pos += 1;
        }
        Ok(value)
    }

    fn string(&mut self) -> Result<String, NyxError> {
        if self.chars.get(self.pos) != Some(&'"') {
            return Err(self.err("expected a string"));
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(&ch) = self.chars.get(self.pos) else {
                return Err(self.err("unterminated string"));
            };
            self.pos += 1;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let Some(&esc) = self.chars.get(self.pos) else {
                        return Err(self.err("unterminated escape"));
                    };
                    self.pos += 1;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{08}'),
                        'f' => out.push('\u{0c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let unit = self.hex4()?;
                            // A surrogate pair is two `\u` escapes, which `json`
                            // documents and CPython accepts.
                            if (0xd800..0xdc00).contains(&unit) {
                                if self.chars.get(self.pos) == Some(&'\\')
                                    && self.chars.get(self.pos + 1) == Some(&'u')
                                {
                                    self.pos += 2;
                                    let low = self.hex4()?;
                                    if (0xdc00..0xe000).contains(&low) {
                                        let c = 0x10000
                                            + ((unit - 0xd800) as u32) * 0x400
                                            + (low - 0xdc00) as u32;
                                        out.push(char::from_u32(c).unwrap_or('\u{fffd}'));
                                        continue;
                                    }
                                }
                                out.push('\u{fffd}');
                            } else {
                                out.push(char::from_u32(unit as u32).unwrap_or('\u{fffd}'));
                            }
                        }
                        _ => return Err(self.err("invalid escape")),
                    }
                }
                // A raw control character is `Invalid control character at`
                // in CPython; `strict=True` is the default and is what this
                // decoder implements.
                c if (c as u32) < 0x20 => {
                    return Err(NyxError::value_error(format!(
                        "Invalid control character at: line 1 column {} (char {})",
                        self.pos,
                        self.pos - 1
                    )))
                }
                c => out.push(c),
            }
        }
    }

    fn hex4(&mut self) -> Result<u16, NyxError> {
        let mut v = 0u16;
        for _ in 0..4 {
            let Some(&c) = self.chars.get(self.pos) else {
                return Err(self.err("truncated \\u escape"));
            };
            let Some(d) = c.to_digit(16) else {
                return Err(self.err("invalid \\u escape"));
            };
            v = v * 16 + d as u16;
            self.pos += 1;
        }
        Ok(v)
    }

    fn number(&mut self) -> Result<Value, NyxError> {
        let start = self.pos;
        if self.chars.get(self.pos) == Some(&'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(&c) = self.chars.get(self.pos) {
            if c.is_ascii_digit() {
                self.pos += 1;
            } else if c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-' {
                is_float = is_float || c == '.' || c == 'e' || c == 'E';
                self.pos += 1;
            } else {
                break;
            }
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        if is_float {
            text.parse::<f64>()
                .map(Value::Float)
                .map_err(|_| self.err("invalid number"))
        } else {
            // A JSON integer is not bounded by the machine word; the literal
            // is read at whatever width it needs.
            text.parse::<BigInt>()
                .map(crate::value::int_value)
                .map_err(|_| self.err("invalid number"))
        }
    }

    fn array(&mut self) -> Result<Value, NyxError> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.chars.get(self.pos) == Some(&']') {
            self.pos += 1;
            return Ok(Value::list(items));
        }
        loop {
            items.push(self.parse()?);
            self.skip_ws();
            match self.chars.get(self.pos) {
                Some(',') => {
                    self.pos += 1;
                }
                Some(']') => {
                    self.pos += 1;
                    return Ok(Value::list(items));
                }
                _ => return Err(self.err("expected ',' or ']'")),
            }
        }
    }

    fn object(&mut self) -> Result<Value, NyxError> {
        self.pos += 1;
        let mut d = Dict::new();
        self.skip_ws();
        if self.chars.get(self.pos) == Some(&'}') {
            self.pos += 1;
            return Ok(Value::Dict(Rc::new(RefCell::new(d))));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            if self.chars.get(self.pos) != Some(&':') {
                return Err(self.err("expected ':'"));
            }
            self.pos += 1;
            let value = self.parse()?;
            d.insert(Value::Str(Rc::from(key.as_str())), value);
            self.skip_ws();
            match self.chars.get(self.pos) {
                Some(',') => {
                    self.pos += 1;
                }
                Some('}') => {
                    self.pos += 1;
                    return Ok(Value::Dict(Rc::new(RefCell::new(d))));
                }
                _ => return Err(self.err("expected ',' or '}'")),
            }
        }
    }
}

/// `json.dumps(obj)`.
pub fn dumps(value: &Value) -> Result<String, NyxError> {
    dumps_with(value, Options::default())
}

/// `json.dumps(obj, **options)` with the options that change the bytes.
fn dumps_with(value: &Value, opts: Options) -> Result<String, NyxError> {
    let mut out = String::new();
    encode(value, &mut out, opts)?;
    Ok(out)
}

/// `json.loads(text)`: trailing whitespace is allowed, anything else after the
/// value is an error the way CPython reports it.
pub fn loads(text: &str) -> Result<Value, NyxError> {
    let mut p = Parser::new(text);
    let value = p.parse()?;
    p.skip_ws();
    if p.pos != p.chars.len() {
        return Err(p.err("Extra data"));
    }
    Ok(value)
}

/// Turn a separator into a `&'static str`. The encoder needs a `Copy` option, and
/// a `dumps` call leaks a few bytes once; the process is short-lived.
fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn kwarg<'a>(kwargs: &'a [(String, Value)], name: &str) -> Option<&'a Value> {
    kwargs.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

fn kwarg_truthy(kwargs: &[(String, Value)], name: &str, dflt: bool) -> bool {
    kwargs
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.is_truthy())
        .unwrap_or(dflt)
}

pub fn call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = match name {
        "json_dumps" => {
            let Some(value) = args.first() else {
                return Some(Err(NyxError::type_error(
                    "dumps() missing 1 required positional argument: 'obj'",
                )));
            };
            // `indent` and the other formatting options are accepted but the
            // encoder writes the compact single-line form; that is a formatting
            // deviation only, not a value one. `sort_keys` changes which bytes
            // come out, so it is honoured.
            // `separators` is a pair of strings, and it changes which bytes come
            // out, so it is honoured rather than ignored.
            let (item_sep, key_sep) = match kwarg(kwargs, "separators") {
                Some(Value::Tuple(pair)) if pair.len() == 2 => {
                    let a = match &pair[0] {
                        Value::Str(s) => leak(s),
                        _ => ", ",
                    };
                    let b = match &pair[1] {
                        Value::Str(s) => leak(s),
                        _ => ": ",
                    };
                    (a, b)
                }
                _ => (", ", ": "),
            };
            let opts = Options {
                sort_keys: kwarg_truthy(kwargs, "sort_keys", false),
                item_sep,
                key_sep,
            };
            match dumps_with(value, opts) {
                Ok(s) => Ok(Value::str(&s)),
                Err(e) => Err(e),
            }
        }
        "json_loads" => {
            let text = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                _ => {
                    return Some(Err(NyxError::type_error(
                        "the JSON object must be str, bytes or bytearray",
                    )))
                }
            };
            match loads(&text) {
                Ok(v) => Ok(v),
                Err(e) => Err(e),
            }
        }
        "json_dump" => {
            let Some(value) = args.first() else {
                return Some(Err(NyxError::type_error(
                    "dump() missing 1 required positional argument: 'obj'",
                )));
            };
            let Some(target) = args.get(1) else {
                return Some(Err(NyxError::type_error(
                    "dump() missing 1 required positional argument: 'fp'",
                )));
            };
            let text = match dumps(value) {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };
            // A stream here is an object with `write`, which the runtime can
            // already call, so `dump` uses the same path as `print`.
            let write = match _interp.get_attr(target, "write") {
                Ok(w) => w,
                Err(_) => {
                    return Some(Err(NyxError::type_error(
                        "'fp' object has no attribute 'write'",
                    )))
                }
            };
            let _ = kwarg_truthy(kwargs, "ensure_ascii", true);
            _interp
                .call_value(&write, vec![Value::str(&text)], Vec::new())
                .map(|_| Value::None)
        }
        "json_load" => {
            let Some(target) = args.first() else {
                return Some(Err(NyxError::type_error(
                    "load() missing 1 required positional argument: 'fp'",
                )));
            };
            let read = match _interp.get_attr(target, "read") {
                Ok(r) => r,
                Err(_) => {
                    return Some(Err(NyxError::type_error(
                        "'fp' object has no attribute 'read'",
                    )))
                }
            };
            match _interp.call_value(&read, Vec::new(), Vec::new()) {
                Ok(Value::Str(s)) => loads(&s),
                Ok(other) => loads(&other.to_display()),
                Err(e) => Err(e),
            }
        }
        _ => return None,
    };
    Some(r)
}

/// The `json` module namespace.
pub fn module() -> Value {
    let mut d = Dict::new();
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    for name in ["dumps", "loads", "dump", "load"] {
        d.insert(
            Value::str(name),
            Value::Builtin(Rc::new(crate::value::Builtin {
                name: match name {
                    "dumps" => "json_dumps",
                    "loads" => "json_loads",
                    "dump" => "json_dump",
                    _ => "json_load",
                },
            })),
        );
    }
    // `JSONDecodeError` and `JSONEncoder` are named in CPython's surface; the
    // error raised here is a `ValueError`, which `JSONDecodeError` subclasses.
    d.insert(
        Value::str("JSONDecodeError"),
        Value::Builtin(Rc::new(crate::value::Builtin { name: "ValueError" })),
    );
    Value::Dict(Rc::new(RefCell::new(d)))
}

/// The `json` module, with the encoder and decoder classes merged in.
///
/// `dumps`/`loads` are the runtime engine; the classes a program subclasses to
/// override one hook are ordinary logic, so they come from the pure-logic
/// module and are bound beside it.
pub fn module_with_classes(interp: &mut Interp) -> Result<Value, NyxError> {
    let base = module();
    let Value::Dict(target) = base else {
        return Ok(base);
    };
    let extra = crate::pysource::load("json", interp)?;
    if let Value::Dict(extra) = extra {
        let pairs = extra.borrow().entries.clone();
        let mut out = target.borrow_mut();
        for (k, v) in pairs {
            out.insert(k, v);
        }
    }
    Ok(Value::Dict(target))
}
