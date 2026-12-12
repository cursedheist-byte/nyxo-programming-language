//! Runtime values for the NYXO bootstrap interpreter.
//!
//! This is the Tier 0 reference implementation: a tree-walking evaluator over
//! the shared front-end AST. It defines observable language behaviour for the
//! bootstrap stage; the 16-byte `Value` layout of ADR-0011 is a later tier and
//! is deliberately not used here.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use nyx_frontend::ast::{Param, Stmt};
use nyx_frontend::source::Span;

pub type RcStr = Rc<str>;

pub fn rcstr(s: &str) -> RcStr {
    Rc::from(s)
}

/// Modular inverse of `base` modulo `m` (extended Euclid), or `None` when the
/// two are not coprime. Negative moduli are handled like CPython's `pow`.
pub fn modular_inverse(base: i64, m: i64) -> Option<i64> {
    let modulus = (m as i128).abs();
    if modulus <= 1 {
        return Some(0);
    }
    let (mut old_r, mut r) = ((base as i128).rem_euclid(modulus), modulus);
    let (mut old_s, mut s) = (1i128, 0i128);
    while r != 0 {
        let q = old_r / r;
        let (nr, ns) = (old_r - q * r, old_s - q * s);
        old_r = r;
        r = nr;
        old_s = s;
        s = ns;
    }
    if old_r != 1 {
        return None;
    }
    Some(old_s.rem_euclid(modulus) as i64)
}

/// Number of items `range(start, stop, step)` produces.
pub fn range_length(start: i64, stop: i64, step: i64) -> i64 {
    if step > 0 {
        if stop > start {
            (stop - start + step - 1) / step
        } else {
            0
        }
    } else if step < 0 {
        if start > stop {
            (start - stop + (-step) - 1) / (-step)
        } else {
            0
        }
    } else {
        0
    }
}

/// Last item of a range of `len` items, used by range equality.
fn range_last(start: i64, len: i64, step: i64) -> i64 {
    start + (len - 1) * step
}

/// Rejects the built-in types CPython calls unhashable.
///
/// Lists, dicts and sets cannot be dictionary keys or set members. User
/// instances are accepted (CPython hashes by identity unless `__hash__` is
/// defined), and this tier does not model `__hash__` yet.
pub fn check_hashable(v: &Value) -> Result<(), NyxError> {
    match v {
        Value::List(_) | Value::Dict(_) | Value::Set(_) => Err(NyxError::type_error(format!(
            "cannot use '{}' as a dict key (unhashable type: '{}')",
            v.type_name(),
            v.type_name()
        ))),
        _ => Ok(()),
    }
}

#[derive(Clone, Default)]
pub struct Dict {
    pub entries: Vec<(Value, Value)>,
}

impl Dict {
    pub fn new() -> Dict {
        Dict { entries: Vec::new() }
    }
    pub fn get(&self, key: &Value) -> Option<Value> {
        self.entries.iter().find(|(k, _)| k.eq_value(key)).map(|(_, v)| v.clone())
    }
    pub fn contains(&self, key: &Value) -> bool {
        self.entries.iter().any(|(k, _)| k.eq_value(key))
    }
    pub fn insert(&mut self, key: Value, value: Value) {
        for entry in self.entries.iter_mut() {
            if entry.0.eq_value(&key) {
                entry.1 = value;
                return;
            }
        }
        self.entries.push((key, value));
    }
    /// Returns an error for keys CPython refuses as unhashable, so
    /// `d[[1]] = 2` raises `TypeError` instead of storing the list.
    pub fn insert_checked(&mut self, key: Value, value: Value) -> Result<(), NyxError> {
        check_hashable(&key)?;
        self.insert(key, value);
        Ok(())
    }
    pub fn remove(&mut self, key: &Value) -> Option<Value> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k.eq_value(key)) {
            Some(self.entries.remove(pos).1)
        } else {
            None
        }
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub closure: Env,
    pub defaults: Vec<Option<Value>>,
    pub is_async: bool,
    pub doc: Option<String>,
}

pub struct Class {
    pub name: String,
    pub bases: Vec<Value>,
    pub attrs: RefCell<HashMap<String, Value>>,
}

pub struct Instance {
    pub class: Rc<Class>,
    pub attrs: HashMap<String, Value>,
}

/// The built-in exception names this tier ships. Kept here as well as in the
/// interpreter so `Value::repr` can format exceptions without a `Class` table.
pub const BUILTIN_EXCEPTIONS: &[&str] = &[
    "Exception",
    "BaseException",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "EOFError",
    "FloatingPointError",
    "ImportError",
    "IndexError",
    "KeyError",
    "LookupError",
    "NameError",
    "NotImplementedError",
    "OSError",
    "OverflowError",
    "RecursionError",
    "RuntimeError",
    "StopIteration",
    "SystemExit",
    "TypeError",
    "UnicodeError",
    "ValueError",
    "ZeroDivisionError",
];

impl Instance {
    /// True when the class descends from a built-in exception class.
    pub fn inherits_exception(&self) -> bool {
        fn walk(class: &Rc<Class>) -> bool {
            if BUILTIN_EXCEPTIONS.iter().any(|e| *e == class.name) {
                return true;
            }
            class.bases.iter().any(|base| match base {
                Value::Builtin(b) => BUILTIN_EXCEPTIONS.iter().any(|e| *e == b.name),
                Value::Class(c) => walk(c),
                _ => false,
            })
        }
        walk(&self.class)
    }

    /// `str(exception)`: the single argument, or the argument tuple.
    pub fn exception_message(&self) -> String {
        let args: Vec<Value> = match self.attrs.get("args") {
            Some(Value::Tuple(items)) => items.as_ref().clone(),
            Some(other) => vec![other.clone()],
            None => Vec::new(),
        };
        match args.len() {
            0 => String::new(),
            // `str(KeyError('k'))` is the *repr* of the key, unlike every other
            // single-argument exception.
            1 if self.class.name == "KeyError" => args[0].repr(),
            1 => args[0].to_display(),
            _ => {
                let parts: Vec<String> = args.iter().map(|v| v.repr()).collect();
                format!("({})", parts.join(", "))
            }
        }
    }
}

pub struct Builtin {
    pub name: &'static str,
}

/// A `property` descriptor: the accessor pair attached by `@property`.
pub struct Property {
    pub fget: Option<Value>,
    pub fset: Option<Value>,
    pub fdel: Option<Value>,
}

/// A `super()` proxy: start attribute lookup after `class` in the MRO of
/// `instance`. `instance` is an `Instance` for methods and a `Class` for
/// class methods.
pub struct SuperObj {
    pub class: Rc<Class>,
    pub instance: Value,
}

impl fmt::Debug for Builtin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<built-in function {}>", self.name)
    }
}

#[derive(Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(RcStr),
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Rc<Vec<Value>>),
    Dict(Rc<RefCell<Dict>>),
    Set(Rc<RefCell<Vec<Value>>>),
    Range(i64, i64, i64),
    Function(Rc<Function>),
    Builtin(Rc<Builtin>),
    BoundMethod(Box<Value>, String),
    /// A method bound through `super()`, so lookup restarts at a specific
    /// class instead of the receiver's own class.
    BoundMethodOf(Box<Value>, String, Rc<Class>),
    /// A built-in method bound to a receiver (e.g. the `__init__` inherited
    /// from a built-in exception class).
    BoundBuiltin(Box<Value>, String),
    Class(Rc<Class>),
    Instance(Rc<RefCell<Instance>>),
    StaticMethod(Rc<Function>),
    ClassMethod(Rc<Function>),
    Property(Rc<Property>),
    Super(Rc<SuperObj>),
    Ellipsis,
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.repr())
    }
}

#[derive(Clone, Debug)]
pub struct NyxError {
    pub class: String,
    pub message: String,
    /// Base classes of the raised exception, innermost first, so `except`
    /// clauses can match an ancestor the way `isinstance` does.
    pub chain: Vec<String>,
    /// The raised instance, when the error came from `raise SomeError(...)`.
    pub instance: Option<Value>,
    /// The original constructor arguments, when the runtime raised the error
    /// itself. `args` must keep the value CPython stores, so
    /// `repr(e)` and `str(e)` can render it the way CPython does.
    pub args: Option<Value>,
    pub trace: Vec<Frame>,
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub function: String,
    pub span: Span,
    pub line: u32,
    pub column: u32,
}

impl NyxError {
    pub fn new(class: &str, message: impl Into<String>) -> NyxError {
        NyxError {
            class: class.to_string(),
            message: message.into(),
            chain: Vec::new(),
            instance: None,
            args: None,
            trace: Vec::new(),
        }
    }
    pub fn type_error(message: impl Into<String>) -> NyxError {
        NyxError::new("TypeError", message)
    }
    pub fn value_error(message: impl Into<String>) -> NyxError {
        NyxError::new("ValueError", message)
    }
    pub fn name_error(message: impl Into<String>) -> NyxError {
        NyxError::new("NameError", message)
    }
    pub fn index_error(message: impl Into<String>) -> NyxError {
        NyxError::new("IndexError", message)
    }
    pub fn key_error(message: impl Into<String>) -> NyxError {
        NyxError::new("KeyError", message)
    }
    /// A missing-key error that also keeps the original key, so `repr(e)` is
    /// `KeyError('k')` while `str(e)` still shows the key's repr, as CPython
    /// does.
    pub fn key_error_with(key: Value, message: impl Into<String>) -> NyxError {
        let mut err = NyxError::new("KeyError", message);
        err.args = Some(Value::tuple(vec![key]));
        err
    }
    pub fn zero_division() -> NyxError {
        NyxError::new("ZeroDivisionError", "division by zero")
    }
    pub fn attribute_error(message: impl Into<String>) -> NyxError {
        NyxError::new("AttributeError", message)
    }
    pub fn runtime_error(message: impl Into<String>) -> NyxError {
        NyxError::new("RuntimeError", message)
    }
}

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(rcstr(s))
    }
    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }
    pub fn dict() -> Value {
        Value::Dict(Rc::new(RefCell::new(Dict::new())))
    }
    pub fn tuple(items: Vec<Value>) -> Value {
        Value::Tuple(Rc::new(items))
    }
    pub fn set(items: Vec<Value>) -> Value {
        Value::Set(Rc::new(RefCell::new(items)))
    }
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Dict(_) => "dict",
            Value::Set(_) => "set",
            Value::Range(_, _, _) => "range",
            Value::Function(_) => "function",
            Value::Builtin(_) => "builtin_function_or_method",
            Value::BoundMethod(_, _) | Value::BoundMethodOf(_, _, _) | Value::BoundBuiltin(_, _) => {
                "method"
            }
            Value::Class(_) => "type",
            Value::Instance(_) => "object",
            Value::StaticMethod(_) => "staticmethod",
            Value::ClassMethod(_) => "classmethod",
            Value::Property(_) => "property",
            Value::Super(_) => "super",
            Value::Ellipsis => "ellipsis",
        }
    }
    pub fn is_truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.borrow().is_empty(),
            Value::Tuple(t) => !t.is_empty(),
            Value::Dict(d) => d.borrow().len() > 0,
            Value::Set(s) => !s.borrow().is_empty(),
            Value::Range(a, b, step) => {
                if *step > 0 {
                    a < b
                } else if *step < 0 {
                    a > b
                } else {
                    false
                }
            }
            _ => true,
        }
    }
    pub fn eq_value(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::None, Value::None) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) => (*a as f64) == *b,
            (Value::Float(a), Value::Int(b)) => *a == (*b as f64),
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::List(a), Value::List(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.eq_value(y))
            }
            (Value::Tuple(a), Value::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.eq_value(y))
            }
            (Value::Dict(a), Value::Dict(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len()
                    && a.entries.iter().all(|(k, v)| match b.get(k) {
                        Some(other) => other.eq_value(v),
                        None => false,
                    })
            }
            (Value::Set(a), Value::Set(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len() && a.iter().all(|x| b.iter().any(|y| x.eq_value(y)))
            }
            (Value::Class(a), Value::Class(b)) => Rc::ptr_eq(a, b),
            (Value::Instance(a), Value::Instance(b)) => Rc::ptr_eq(a, b),
            (Value::BoundMethodOf(a, an, ac), Value::BoundMethodOf(b, bn, bc)) => {
                an == bn && Rc::ptr_eq(ac, bc) && a.eq_value(b)
            }
            (Value::Function(a), Value::Function(b)) => Rc::ptr_eq(a, b),
            (Value::Builtin(a), Value::Builtin(b)) => a.name == b.name,
            // CPython compares the sequences two non-empty ranges generate, so
            // `range(0) == range(2, 2)`. Empty ranges are all equal.
            (Value::Range(a1, b1, c1), Value::Range(a2, b2, c2)) => {
                let n1 = range_length(*a1, *b1, *c1);
                let n2 = range_length(*a2, *b2, *c2);
                if n1 == 0 || n2 == 0 {
                    return n1 == n2;
                }
                if n1 != n2 {
                    return false;
                }
                if n1 == 1 {
                    return a1 == a2;
                }
                // Same length, same first and last element, and equally sized
                // steps in the same direction.
                c1.abs() == c2.abs()
                    && c1.signum() == c2.signum()
                    && range_last(*a1, n1, *c1) == range_last(*a2, n2, *c2)
            }
            (Value::Ellipsis, Value::Ellipsis) => true,
            (Value::StaticMethod(a), Value::StaticMethod(b)) => Rc::ptr_eq(a, b),
            (Value::ClassMethod(a), Value::ClassMethod(b)) => Rc::ptr_eq(a, b),
            (Value::Property(a), Value::Property(b)) => Rc::ptr_eq(a, b),
            (Value::Super(a), Value::Super(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// `str()` conversion (no quotes around strings).
    pub fn to_display(&self) -> String {
        match self {
            Value::Str(s) => s.to_string(),
            // `str(exception)` is its message, not its repr.
            Value::Instance(i) if i.borrow().inherits_exception() => {
                i.borrow().exception_message()
            }
            _ => self.repr(),
        }
    }

    /// `repr()` conversion (strings quoted).
    pub fn repr(&self) -> String {
        match self {
            Value::None => "None".to_string(),
            Value::Bool(true) => "True".to_string(),
            Value::Bool(false) => "False".to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => format_float(*f),
            Value::Str(s) => quote_str(s),
            Value::List(items) => {
                let items = items.borrow();
                let parts: Vec<String> = items.iter().map(|v| v.repr()).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Tuple(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.repr()).collect();
                if parts.len() == 1 {
                    format!("({},)", parts[0])
                } else {
                    format!("({})", parts.join(", "))
                }
            }
            Value::Dict(d) => {
                let d = d.borrow();
                let parts: Vec<String> = d
                    .entries
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.repr(), v.repr()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Set(s) => {
                let s = s.borrow();
                if s.is_empty() {
                    return "set()".to_string();
                }
                let parts: Vec<String> = s.iter().map(|v| v.repr()).collect();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Range(a, b, step) => {
                if *step == 1 {
                    format!("range({}, {})", a, b)
                } else {
                    format!("range({}, {}, {})", a, b, step)
                }
            }
            Value::Function(f) => format!("<function {}>", f.name),
            Value::Builtin(b) => format!("<built-in function {}>", b.name),
            Value::BoundMethod(_, name) | Value::BoundMethodOf(_, name, _) => {
                format!("<bound method {}>", name)
            }
            Value::BoundBuiltin(_, name) => format!("<built-in method {}>", name),
            Value::Class(c) => format!("<class '{}'>", c.name),
            Value::Instance(i) => {
                let i = i.borrow();
                // A `__repr__` defined by the class is run by the interpreter
                // (or by `repr()` / `print`), which can call into Nyxo code.
                // Here the best a pure formatter can do is report the class.
                debug_assert!(i.attrs.get("__repr__").is_none());
                if i.inherits_exception() {
                    let args: Vec<String> = match i.attrs.get("args") {
                        Some(Value::Tuple(items)) => items.iter().map(|v| v.repr()).collect(),
                        Some(other) => vec![other.repr()],
                        None => Vec::new(),
                    };
                    return format!("{}({})", i.class.name, args.join(", "));
                }
                format!("<{} object>", i.class.name)
            }
            Value::StaticMethod(f) => format!("<staticmethod({})>", f.name),
            Value::ClassMethod(f) => format!("<classmethod({})>", f.name),
            Value::Property(_) => "<property object>".to_string(),
            Value::Super(s) => format!("<super: <class '{}'>, <{} object>>", s.class.name, s.class.name),
            Value::Ellipsis => "Ellipsis".to_string(),
        }
    }
}

pub fn quote_str(s: &str) -> String {
    let has_single = s.contains('\'');
    let has_double = s.contains('"');
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

pub fn format_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    // CPython's reachable repr: plain decimal for 1e-4 <= |x| < 1e16,
    // scientific notation outside that window, always two exponent digits.
    let a = f.abs();
    if a != 0.0 && (a < 1e-4 || a >= 1e16) {
        let sci = format!("{:e}", f);
        let (mantissa, exponent) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
        let value: i32 = exponent.parse().unwrap_or(0);
        return format!(
            "{}e{}{:02}",
            mantissa,
            if value < 0 { '-' } else { '+' },
            value.abs()
        );
    }
    let mut s = format!("{}", f);
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

pub struct Env(pub Rc<RefCell<Scope>>);

pub struct Scope {
    pub vars: HashMap<String, Value>,
    pub parent: Option<Env>,
    /// Names declared global in this scope.
    pub global_names: Vec<String>,
    /// Names declared nonlocal in this scope.
    pub nonlocal_names: Vec<String>,
}

impl Clone for Env {
    fn clone(&self) -> Env {
        Env(Rc::clone(&self.0))
    }
}

impl Env {
    pub fn root() -> Env {
        Env(Rc::new(RefCell::new(Scope {
            vars: HashMap::new(),
            parent: None,
            global_names: Vec::new(),
            nonlocal_names: Vec::new(),
        })))
    }
    pub fn child(parent: &Env) -> Env {
        Env(Rc::new(RefCell::new(Scope {
            vars: HashMap::new(),
            parent: Some(parent.clone()),
            global_names: Vec::new(),
            nonlocal_names: Vec::new(),
        })))
    }
    pub fn global_env(&self) -> Env {
        let mut cur = self.clone();
        loop {
            let next = {
                let scope = cur.0.borrow();
                scope.parent.clone()
            };
            match next {
                Some(p) => cur = p,
                None => return cur,
            }
        }
    }
    pub fn define(&self, name: &str, value: Value) {
        self.0.borrow_mut().vars.insert(name.to_string(), value);
    }
    pub fn get(&self, name: &str) -> Option<Value> {
        if let Some(v) = self.0.borrow().vars.get(name) {
            return Some(v.clone());
        }
        let parent = self.0.borrow().parent.clone();
        parent.and_then(|p| p.get(name))
    }
    /// Declare that assignments to this name write the module globals.
    pub fn declare_global(&self, name: &str) {
        self.0.borrow_mut().global_names.push(name.to_string());
    }

    /// Declare that assignments to this name write an enclosing scope.
    pub fn declare_nonlocal(&self, name: &str) {
        self.0.borrow_mut().nonlocal_names.push(name.to_string());
    }

    /// Bind a name, honouring global and nonlocal declarations.
    ///
    /// Plain assignment always targets the current scope, which is what makes
    /// class bodies and function locals behave like Python's.
    pub fn set(&self, name: &str, value: Value) -> bool {
        let (is_global, is_nonlocal) = {
            let s = self.0.borrow();
            (
                s.global_names.iter().any(|n| n == name),
                s.nonlocal_names.iter().any(|n| n == name),
            )
        };
        if is_global {
            self.global_env().set_local(name, value);
            return true;
        }
        if is_nonlocal {
            let mut cursor = self.0.borrow().parent.clone();
            while let Some(parent) = cursor {
                if parent.0.borrow().vars.contains_key(name) {
                    parent.set_local(name, value);
                    return true;
                }
                cursor = parent.0.borrow().parent.clone();
            }
        }
        self.set_local(name, value);
        true
    }
    /// Flatten the visible scope chain into a fresh root scope.
    ///
    /// Comprehension bodies are evaluated after the loops finish, so each
    /// iteration's bindings must be captured eagerly by value.
    pub fn snapshot(&self) -> Env {
        let mut chain = Vec::new();
        let mut cursor = Some(self.clone());
        while let Some(env) = cursor {
            chain.push(env.clone());
            cursor = env.0.borrow().parent.clone();
        }
        let flat = Env::root();
        for env in chain.iter().rev() {
            for (name, value) in env.0.borrow().vars.iter() {
                flat.0.borrow_mut().vars.insert(name.clone(), value.clone());
            }
        }
        flat
    }
    pub fn set_local(&self, name: &str, value: Value) {
        self.0.borrow_mut().vars.insert(name.to_string(), value);
    }
}

#[derive(Clone, Debug)]
pub struct RangeIter {
    pub next: i64,
    pub stop: i64,
    pub step: i64,
}

impl RangeIter {
    pub fn new(start: i64, stop: i64, step: i64) -> RangeIter {
        RangeIter { next: start, stop, step }
    }
}

impl Iterator for RangeIter {
    type Item = Value;
    fn next(&mut self) -> Option<Value> {
        if self.step > 0 {
            if self.next >= self.stop {
                return None;
            }
        } else if self.step < 0 {
            if self.next <= self.stop {
                return None;
            }
        } else {
            return None;
        }
        let v = self.next;
        self.next += self.step;
        Some(Value::Int(v))
    }
}