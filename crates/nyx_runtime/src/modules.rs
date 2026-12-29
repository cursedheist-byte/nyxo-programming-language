//! `types`, `operator`, `cmath` and `string`.
//!
//! These are "pure logic" modules by `docs/spec/02-python-compatibility.md`:
//! the spec wants them written in NYXO source, but source modules need an
//! import story the runtime does not have yet, so they are built-ins returning
//! the same values. `operator` in particular dispatches into the interpreter's
//! own operators, so `operator.add` cannot drift from `+`.

use crate::interp::Interp;
use crate::value::{Builtin, Class, Dict, NyxError, Value};
use num_bigint::BigInt;
use nyx_frontend::ast::{BinOp, CmpOp, UnaryOp};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

fn builtin(name: &'static str) -> Value {
    Value::Builtin(Rc::new(Builtin { name }))
}

fn one<'a>(args: &'a [Value], who: &str) -> Result<&'a Value, NyxError> {
    match args.first() {
        Some(v) => Ok(v),
        None => Err(NyxError::type_error(format!(
            "{}() takes exactly one argument (0 given)",
            who
        ))),
    }
}

fn two<'a>(args: &'a [Value], who: &str) -> Result<(&'a Value, &'a Value), NyxError> {
    match (args.first(), args.get(1)) {
        (Some(a), Some(b)) => Ok((a, b)),
        _ => Err(NyxError::type_error(format!(
            "{}() takes exactly two arguments ({} given)",
            who,
            args.len()
        ))),
    }
}

/// The length of a built-in sequence, or `None` for anything that would need a
/// user `__len__`. `operator.length_hint` falls back to its default in that
/// case rather than calling into the interpreter.
fn map_len(v: &Value) -> Option<usize> {
    match v {
        Value::Str(s) => Some(s.chars().count()),
        Value::Bytes(b) => Some(b.len()),
        Value::ByteArray(b) => Some(b.borrow().len()),
        Value::List(items) => Some(items.borrow().len()),
        Value::Tuple(items) => Some(items.len()),
        Value::Dict(d) => Some(d.borrow().len()),
        Value::Set(s) => Some(s.borrow().len()),
        Value::DictView(d, _) => Some(d.borrow().len()),
        _ => None,
    }
}

fn unary(op: UnaryOp, v: &Value) -> Result<Value, NyxError> {
    match op {
        // Integer negation and inversion are exact at any width, so they go
        // through the arbitrary-precision path rather than overflowing.
        UnaryOp::Neg => match crate::value::as_bigint(v) {
            Some(n) => Ok(crate::value::int_value(-n)),
            None => match v {
                Value::Float(f) => Ok(Value::Float(-f)),
                Value::Complex(re, im) => Ok(Value::Complex(-re, -im)),
                _ => Err(NyxError::type_error(format!(
                    "bad operand type for unary -: '{}'",
                    v.type_name()
                ))),
            },
        },
        UnaryOp::Pos => match v {
            Value::Int(_)
            | Value::Big(_)
            | Value::Float(_)
            | Value::Bool(_)
            | Value::Complex(_, _) => Ok(v.clone()),
            _ => Err(NyxError::type_error(format!(
                "bad operand type for unary +: '{}'",
                v.type_name()
            ))),
        },
        UnaryOp::Invert => match crate::value::as_bigint(v) {
            Some(n) => Ok(crate::value::int_value(-(n + BigInt::from(1)))),
            None => Err(NyxError::type_error(format!(
                "bad operand type for unary ~: '{}'",
                v.type_name()
            ))),
        },
        UnaryOp::Not => Ok(Value::Bool(!v.is_truthy())),
    }
}

// ---------------------------------------------------------------------------
// operator
// ---------------------------------------------------------------------------

/// The name of the operator module's member for each binary operator. The
/// `operator` functions call `Interp::binop`, so they cannot disagree with the
/// syntax they mirror.
const BIN_OPS: &[(&str, BinOp)] = &[
    ("add", BinOp::Add),
    ("sub", BinOp::Sub),
    ("mul", BinOp::Mul),
    ("truediv", BinOp::Div),
    ("floordiv", BinOp::FloorDiv),
    ("mod", BinOp::Mod),
    ("pow", BinOp::Pow),
    ("matmul", BinOp::MatMul),
    ("lshift", BinOp::LShift),
    ("rshift", BinOp::RShift),
    ("or_", BinOp::BitOr),
    ("xor", BinOp::BitXor),
    ("and_", BinOp::BitAnd),
];

const CMP_OPS: &[(&str, CmpOp)] = &[
    ("eq", CmpOp::Eq),
    ("ne", CmpOp::NotEq),
    ("lt", CmpOp::Lt),
    ("le", CmpOp::LtE),
    ("gt", CmpOp::Gt),
    ("ge", CmpOp::GtE),
    ("is_", CmpOp::Is),
    ("is_not", CmpOp::IsNot),
];

fn operator_call(name: &str, args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    if let Some((_, op)) = BIN_OPS.iter().find(|(n, _)| *n == name) {
        let (a, b) = two(args, name)?;
        return interp.binop(*op, a, b);
    }
    if let Some((_, op)) = CMP_OPS.iter().find(|(n, _)| *n == name) {
        let (a, b) = two(args, name)?;
        return Ok(Value::Bool(interp.compare(*op, a, b)?));
    }
    match name {
        "neg" => unary(UnaryOp::Neg, one(args, "neg")?),
        "pos" => unary(UnaryOp::Pos, one(args, "pos")?),
        "invert" => unary(UnaryOp::Invert, one(args, "invert")?),
        "not_" => Ok(Value::Bool(!one(args, "not_")?.is_truthy())),
        "truth" => Ok(Value::Bool(one(args, "truth")?.is_truthy())),
        "contains" => {
            let (seq, item) = two(args, "contains")?;
            Ok(Value::Bool(interp.compare(CmpOp::In, item, seq)?))
        }
        // `indexOf`-style helpers take a sequence first, unlike the operator
        // they mirror.
        "indexOf" => {
            let (seq, item) = two(args, "indexOf")?;
            let values = interp.iter_values(seq)?;
            for (i, v) in values.iter().enumerate() {
                if interp.keys_equal(v, item) {
                    return Ok(Value::Int(i as i64));
                }
            }
            Err(NyxError::value_error(
                "sequence.index(x): x not in sequence",
            ))
        }
        "countOf" => {
            let (seq, item) = two(args, "countOf")?;
            let values = interp.iter_values(seq)?;
            let mut n = 0i64;
            for v in &values {
                if interp.keys_equal(v, item) {
                    n += 1;
                }
            }
            Ok(Value::Int(n))
        }
        "concat" => {
            let (a, b) = two(args, "concat")?;
            interp.binop(BinOp::Add, a, b)
        }
        "getitem" => {
            let (seq, i) = two(args, "getitem")?;
            interp.index_get(seq, i)
        }
        "setitem" => match args {
            [seq, i, v] => {
                let (seq, i, v) = (seq.clone(), i.clone(), v.clone());
                interp.index_set(&seq, &i, v)?;
                Ok(Value::None)
            }
            _ => Err(NyxError::type_error("setitem() takes exactly 3 arguments")),
        },
        "delitem" => {
            let (seq, i) = two(args, "delitem")?;
            let (seq, i) = (seq.clone(), i.clone());
            interp.del_item(&seq, &i)?;
            Ok(Value::None)
        }
        "length_hint" => {
            let v = one(args, "length_hint")?;
            let dflt = match args.get(1) {
                Some(Value::Int(n)) => *n,
                _ => 0,
            };
            match map_len(v) {
                Some(n) => Ok(Value::Int(n as i64)),
                None => Ok(Value::Int(dflt)),
            }
        }
        "abs" => crate::builtins::call_builtin("abs", args.to_vec(), Vec::new(), interp),
        // `operator.index(x)` is the integer an object stands for, which is the
        // conversion a slice bound and a repeat count both perform.
        "index" => match args.first() {
            // `operator.index(True)` is the plain integer 1, not a bool.
            Some(v) if crate::value::is_int_value(v) => Ok(crate::value::int_value(
                crate::value::as_bigint(v).unwrap_or_default(),
            )),
            Some(other @ Value::Instance(_)) => {
                for dunder in ["__index__", "__int__"] {
                    if let Ok(f) = interp.get_attr(other, dunder) {
                        let v = interp.call_value(&f, Vec::new(), Vec::new())?;
                        if crate::value::is_int_value(&v) {
                            return Ok(v);
                        }
                    }
                }
                Err(NyxError::type_error(format!(
                    "'{}' object cannot be interpreted as an integer",
                    other.type_name()
                )))
            }
            Some(other) => Err(NyxError::type_error(format!(
                "'{}' object cannot be interpreted as an integer",
                other.type_name()
            ))),
            None => Err(NyxError::type_error("index expected 1 argument, got 0")),
        },
        "itemgetter" => item_getter(args),
        "attrgetter" => attr_getter(args),
        "methodcaller" => method_caller(args),
        _ => Err(NyxError::name_error(format!(
            "operator has no member {}",
            name
        ))),
    }
}

/// `operator.itemgetter(*items)` returns a callable object. It is generated
/// NYXO source so the callable is an ordinary `Function` with `*args`.
fn item_getter(args: &[Value]) -> Result<Value, NyxError> {
    let mut keys: Vec<String> = Vec::new();
    for v in args {
        match v {
            Value::Int(n) => keys.push(n.to_string()),
            Value::Big(n) => keys.push(n.to_string()),
            Value::Bool(b) => keys.push((*b as i64).to_string()),
            other => {
                return Err(NyxError::type_error(format!(
                    "itemgetter items must be integers, not '{}'",
                    other.type_name()
                )))
            }
        }
    }
    if keys.is_empty() {
        return Err(NyxError::type_error(
            "itemgetter expected 1 argument, got 0",
        ));
    }
    // The generated body reads `__og_keys`, a list bound into the closure, so
    // an arbitrary number of integer keys needs no literal quoting.
    let body = if keys.len() == 1 {
        "def __operator_itemgetter__(obj): return obj[__og_keys[0]]".to_string()
    } else {
        "def __operator_itemgetter__(obj): return tuple(obj[k] for k in __og_keys)".to_string()
    };
    let value = crate::dataclasses::compile(&body, "__operator_itemgetter__")?;
    if let Value::Function(f) = &value {
        let ints: Vec<Value> = args
            .iter()
            .map(|v| match v {
                Value::Bool(b) => Value::Int(*b as i64),
                other => other.clone(),
            })
            .collect();
        f.closure.define("__og_keys", Value::list(ints));
    }
    Ok(value)
}

/// `operator.attrgetter("a.b")` reads attributes by name. Names cannot be
/// quoted into generated source safely, so this returns a `Builtin`-backed
/// partial marker the call path resolves.
fn attr_getter(args: &[Value]) -> Result<Value, NyxError> {
    if args.is_empty() {
        return Err(NyxError::type_error(
            "attrgetter expected 1 argument, got 0",
        ));
    }
    let mut paths = Vec::new();
    for a in args {
        match a {
            Value::Str(s) => paths.push(Value::str(s)),
            _ => {
                return Err(NyxError::type_error(format!(
                    "attribute name must be a string, not '{}'",
                    a.type_name()
                )))
            }
        }
    }
    let mut d = Dict::new();
    d.insert(Value::str("__operator_getter__"), Value::str("attr"));
    d.insert(Value::str("paths"), Value::list(paths));
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}

fn method_caller(args: &[Value]) -> Result<Value, NyxError> {
    let Some(Value::Str(name)) = args.first() else {
        return Err(NyxError::type_error("methodcaller expected a method name"));
    };
    let mut d = Dict::new();
    d.insert(Value::str("__operator_getter__"), Value::str("method"));
    d.insert(Value::str("name"), Value::str(name));
    d.insert(
        Value::str("args"),
        Value::list(args.get(1..).unwrap_or(&[]).to_vec()),
    );
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}

/// Calling an `attrgetter`/`methodcaller` product. These are markers rather
/// than `Function`s because the name they read is a runtime string.
pub fn getter_call(
    callee: &Value,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    // Only a marker dict is a getter; any other dict is not callable, and the
    // caller reports that.
    let marker = match callee {
        Value::Dict(d) => matches!(
            d.borrow().get(&Value::str("__operator_getter__")),
            Some(Value::Str(_))
        ),
        _ => false,
    };
    if !marker {
        return None;
    }
    Some(getter_call_inner(callee, args, interp))
}

fn getter_call_inner(
    callee: &Value,
    args: &[Value],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let Value::Dict(d) = callee else {
        return Ok(callee.clone());
    };
    let kind = match d.borrow().get(&Value::str("__operator_getter__")) {
        Some(Value::Str(s)) => s.to_string(),
        _ => return Ok(callee.clone()),
    };
    let Some(obj) = args.first().cloned() else {
        return Err(NyxError::type_error("getter call needs an object"));
    };
    match kind.as_str() {
        "attr" => {
            let paths = match d.borrow().get(&Value::str("paths")) {
                Some(Value::List(l)) => l.borrow().clone(),
                _ => Vec::new(),
            };
            let mut out = Vec::new();
            for p in paths {
                let Value::Str(path) = p else { continue };
                out.push(walk_attr(interp, &obj, &path)?);
            }
            if out.len() == 1 {
                Ok(out.remove(0))
            } else {
                Ok(Value::tuple(out))
            }
        }
        "method" => {
            let name = match d.borrow().get(&Value::str("name")) {
                Some(Value::Str(s)) => s.to_string(),
                _ => String::new(),
            };
            let mut call_args = args[1..].to_vec();
            if let Some(Value::List(l)) = d.borrow().get(&Value::str("args")) {
                call_args.extend(l.borrow().iter().cloned());
            }
            let method = interp.get_attr(&obj, &name)?;
            interp.call_value(&method, call_args, Vec::new())
        }
        _ => Ok(callee.clone()),
    }
}

fn walk_attr(interp: &mut Interp, obj: &Value, path: &str) -> Result<Value, NyxError> {
    let mut cur = obj.clone();
    for part in path.split('.') {
        cur = interp.get_attr(&cur, part)?;
    }
    Ok(cur)
}

// ---------------------------------------------------------------------------
// cmath
// ---------------------------------------------------------------------------

type C = (f64, f64);

fn as_complex(v: &Value) -> Result<C, NyxError> {
    match v {
        Value::Complex(re, im) => Ok((*re, *im)),
        // A large integer converts to the double nearest its value, which is
        // what `complex(2**70)` holds.
        Value::Int(_) | Value::Big(_) | Value::Bool(_) => {
            Ok((crate::value::int_to_f64(v).unwrap_or(0.0), 0.0))
        }
        Value::Float(f) => Ok((*f, 0.0)),
        other => Err(NyxError::type_error(format!(
            "must be real number, not {}",
            other.type_name()
        ))),
    }
}

fn c_add(a: C, b: C) -> C {
    (a.0 + b.0, a.1 + b.1)
}
fn c_sub(a: C, b: C) -> C {
    (a.0 - b.0, a.1 - b.1)
}
fn c_mul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn c_div(a: C, b: C) -> C {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
fn c_abs(a: C) -> f64 {
    a.0.hypot(a.1)
}
fn c_arg(a: C) -> f64 {
    a.1.atan2(a.0)
}
fn c_exp(a: C) -> C {
    let m = a.0.exp();
    (m * a.1.cos(), m * a.1.sin())
}
fn c_log(a: C) -> C {
    (c_abs(a).ln(), c_arg(a))
}
fn c_sqrt(a: C) -> C {
    if a.1 == 0.0 && a.0 >= 0.0 {
        return (a.0.sqrt(), 0.0);
    }
    // A negative real has its root exactly on the imaginary axis, and going
    // through polar form leaves a `6.1e-17` real residue instead of `0.0`.
    if a.1 == 0.0 && a.0 < 0.0 {
        return (0.0, (-a.0).sqrt());
    }
    let m = c_abs(a).sqrt();
    let theta = c_arg(a) / 2.0;
    (m * theta.cos(), m * theta.sin())
}
fn c_sin(a: C) -> C {
    (a.0.sin() * a.1.cosh(), a.0.cos() * a.1.sinh())
}
fn c_cos(a: C) -> C {
    (a.0.cos() * a.1.cosh(), -a.0.sin() * a.1.sinh())
}
fn c_tan(a: C) -> C {
    c_div(c_sin(a), c_cos(a))
}
fn c_sinh(a: C) -> C {
    (a.0.sinh() * a.1.cos(), a.0.cosh() * a.1.sin())
}
fn c_cosh(a: C) -> C {
    (a.0.cosh() * a.1.cos(), a.0.sinh() * a.1.sin())
}
fn c_tanh(a: C) -> C {
    c_div(c_sinh(a), c_cosh(a))
}
fn c_asin(a: C) -> C {
    // asin(z) = -i * log(iz + sqrt(1 - z^2))
    let iz = (-a.1, a.0);
    let one_minus_zz = c_sub((1.0, 0.0), c_mul(a, a));
    let root = c_sqrt(one_minus_zz);
    let l = c_log(c_add(iz, root));
    (l.1, -l.0)
}
fn c_acos(a: C) -> C {
    // acos(z) = pi/2 - asin(z)
    let asin = c_asin(a);
    (std::f64::consts::FRAC_PI_2 - asin.0, -asin.1)
}
fn c_atan(a: C) -> C {
    // atan(z) = -i/2 * log((1 + iz) / (1 - iz))
    let iz = (-a.1, a.0);
    let num = c_add((1.0, 0.0), iz);
    let den = c_sub((1.0, 0.0), iz);
    let l = c_log(c_div(num, den));
    (l.1 / 2.0, -l.0 / 2.0)
}

fn cmath_call(name: &str, args: &[Value]) -> Result<Value, NyxError> {
    if name == "phase" {
        return Ok(Value::Float(c_arg(as_complex(one(args, "phase")?)?)));
    }
    if name == "polar" {
        let z = as_complex(one(args, "polar")?)?;
        return Ok(Value::tuple(vec![
            Value::Float(c_abs(z)),
            Value::Float(c_arg(z)),
        ]));
    }
    if name == "rect" {
        let (r, phi) = two(args, "rect")?;
        let r = as_complex(r)?.0;
        let phi = as_complex(phi)?.0;
        return Ok(Value::Complex(r * phi.cos(), r * phi.sin()));
    }
    if name == "isfinite" {
        let z = as_complex(one(args, "isfinite")?)?;
        return Ok(Value::Bool(z.0.is_finite() && z.1.is_finite()));
    }
    if name == "isnan" {
        let z = as_complex(one(args, "isnan")?)?;
        return Ok(Value::Bool(z.0.is_nan() || z.1.is_nan()));
    }
    if name == "isinf" {
        let z = as_complex(one(args, "isinf")?)?;
        return Ok(Value::Bool(z.0.is_infinite() || z.1.is_infinite()));
    }
    if name == "log" {
        let z = as_complex(one(args, "log")?)?;
        let l = c_log(z);
        if let Some(base) = args.get(1) {
            let b = c_log(as_complex(base)?);
            let q = c_div(l, b);
            return Ok(Value::Complex(q.0, q.1));
        }
        return Ok(Value::Complex(l.0, l.1));
    }
    if name == "log10" {
        let z = as_complex(one(args, "log10")?)?;
        let l = c_log(z);
        let q = c_div(l, (10f64.ln(), 0.0));
        return Ok(Value::Complex(q.0, q.1));
    }
    let z = as_complex(one(args, name)?)?;
    let r = match name {
        "exp" => c_exp(z),
        "sqrt" => c_sqrt(z),
        "sin" => c_sin(z),
        "cos" => c_cos(z),
        "tan" => c_tan(z),
        "sinh" => c_sinh(z),
        "cosh" => c_cosh(z),
        "tanh" => c_tanh(z),
        "asin" => c_asin(z),
        "acos" => c_acos(z),
        "atan" => c_atan(z),
        _ => {
            return Err(NyxError::name_error(format!(
                "cmath has no member {}",
                name
            )))
        }
    };
    Ok(Value::Complex(r.0, r.1))
}

// ---------------------------------------------------------------------------
// types
// ---------------------------------------------------------------------------

const SIMPLE_TYPES: &[(&str, &str)] = &[
    ("FunctionType", "function"),
    ("LambdaType", "function"),
    ("BuiltinFunctionType", "builtin_function_or_method"),
    ("MethodType", "method"),
    ("ModuleType", "module"),
    ("GeneratorType", "generator"),
    ("NoneType", "NoneType"),
    ("TracebackType", "traceback"),
    ("FrameType", "frame"),
    ("CodeType", "code"),
    ("CellType", "cell"),
    // The two singletons' types, which `types` publishes because a program
    // compares `type(Ellipsis)` against them.
    ("EllipsisType", "ellipsis"),
    ("NotImplementedType", "NotImplementedType"),
];

// ---------------------------------------------------------------------------
// string
// ---------------------------------------------------------------------------

const STRING_CONSTANTS: &[(&str, &str)] = &[
    (
        "ascii_letters",
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    ),
    ("ascii_lowercase", "abcdefghijklmnopqrstuvwxyz"),
    ("ascii_uppercase", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    ("digits", "0123456789"),
    ("hexdigits", "0123456789abcdefABCDEF"),
    ("octdigits", "01234567"),
    ("punctuation", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"),
    ("printable", ""),
    ("whitespace", " \t\n\r\x0b\x0c"),
];

fn string_module(interp: &mut Interp) -> Result<Value, NyxError> {
    let mut d = Dict::new();
    for (k, v) in STRING_CONSTANTS {
        if k == &"printable" {
            // `printable` is `digits + ascii_letters + punctuation +
            // whitespace`, in that order.
            let mut s = String::new();
            for (n, part) in STRING_CONSTANTS {
                if *n == "digits" || *n == "ascii_letters" || *n == "punctuation" {
                    s.push_str(part);
                }
            }
            s.push_str(" \t\n\r\x0b\x0c");
            d.insert(Value::str("printable"), Value::str(&s));
            continue;
        }
        d.insert(Value::str(k), Value::str(v));
    }
    for (member, dispatch) in STRING_MEMBERS {
        d.insert(Value::str(member), builtin(dispatch));
    }
    // `Template` is a class a program subclasses, so it carries real methods
    // rather than a dispatcher.
    let template = template_class(interp)?;
    d.insert(Value::str("Template"), Value::Class(template));
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    d.insert(Value::str("__name__"), Value::str("string"));
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}

/// The methods `string.Template` exposes. Each parses the `$name`/`${name}`
/// markers the reference does.
const TEMPLATE_MEMBERS: &[(&str, &str, bool)] = &[
    ("__init__", "def __init__(self, template): return __string_template(self, '__init__', template)", false),
    (
        "substitute",
        "def substitute(self, *args, **kwargs): return __string_template(self, 'substitute', args, kwargs)",
        false,
    ),
    (
        "safe_substitute",
        "def safe_substitute(self, *args, **kwargs): return __string_template(self, 'safe_substitute', args, kwargs)",
        false,
    ),
    ("get_identifiers", "def get_identifiers(self): return __string_template(self, 'get_identifiers', (), {})", false),
];

/// `string.Template`'s methods. A `$` introduces a name; `$$` is a literal
/// dollar, and `${name}` braces a name that would otherwise run into the text.
fn template_call(args: &[Value], _interp: &mut Interp) -> Result<Value, NyxError> {
    // `__string_template(self, method, a0, ...)`.
    let Some(Value::Instance(inst)) = args.first() else {
        return Err(NyxError::type_error(
            "Template method needs a Template instance",
        ));
    };
    let method = match args.get(1) {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    let template = match inst.borrow().attrs.borrow().get_str("template") {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    match method.as_str() {
        "__init__" => {
            let text = match args.get(2) {
                Some(Value::Str(s)) => s.to_string(),
                _ => String::new(),
            };
            inst.borrow_mut()
                .attrs
                .borrow_mut()
                .insert_str("template", Value::str(&text));
            Ok(Value::None)
        }
        "get_identifiers" | "substitute" | "safe_substitute" => {
            // The mapping is the first positional argument or the keyword
            // arguments, which the reference merges.
            let mut merged = Dict::new();
            if let Some(Value::Tuple(pos)) = args.get(2) {
                if let Some(Value::Dict(d)) = pos.first() {
                    for (k, v) in d.borrow().entries.iter() {
                        merged.insert(k.clone(), v.clone());
                    }
                }
            }
            if let Some(Value::Dict(kw)) = args.get(3) {
                for (k, v) in kw.borrow().entries.iter() {
                    merged.insert(k.clone(), v.clone());
                }
            }
            let mapping = Value::Dict(Rc::new(RefCell::new(merged)));
            let (rendered, missing) =
                render_template(&template, &mapping, method == "safe_substitute");
            if method == "get_identifiers" {
                return Ok(Value::list(
                    missing.iter().map(|s| Value::str(s)).collect::<Vec<_>>(),
                ));
            }
            if method == "safe_substitute" {
                return Ok(Value::str(&rendered));
            }
            match missing.first() {
                Some(name) => Err(NyxError::key_error(name)),
                None => Ok(Value::str(&rendered)),
            }
        }
        _ => Err(NyxError::attribute_error(format!(
            "'Template' object has no attribute '{}'",
            method
        ))),
    }
}

/// Substitute `$name` and `${name}` from `mapping`, reporting the names that had
/// no value. With `keep_missing` the original marker is left in place, which is
/// what `safe_substitute` does.
fn render_template(template: &str, mapping: &Value, keep_missing: bool) -> (String, Vec<String>) {
    let chars: Vec<char> = template.chars().collect();
    let mut out = String::new();
    let mut missing: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '$' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        // `$$` is one literal dollar.
        if i + 1 < chars.len() && chars[i + 1] == '$' {
            out.push('$');
            i += 2;
            continue;
        }
        let braced = i + 1 < chars.len() && chars[i + 1] == '{';
        let start = if braced { i + 2 } else { i + 1 };
        let mut end = start;
        while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_') {
            end += 1;
        }
        if end == start {
            // A `$` that does not start a name is literal.
            out.push('$');
            i += 1;
            continue;
        }
        let name: String = chars[start..end].iter().collect();
        let after = if braced { end + 1 } else { end };
        match lookup(mapping, &name) {
            Some(Value::Str(s)) => out.push_str(&s),
            Some(other) => out.push_str(&other.repr()),
            None => {
                if keep_missing {
                    // Re-emit the marker exactly as it was written.
                    out.push('$');
                    if braced {
                        out.push('{');
                        out.push_str(&name);
                        out.push('}');
                    } else {
                        out.push_str(&name);
                    }
                }
                missing.push(name);
            }
        }
        i = after;
    }
    (out, missing)
}

/// Read `name` out of a mapping, which may be a dict or any object with
/// `__getitem__`.
fn lookup(mapping: &Value, name: &str) -> Option<Value> {
    match mapping {
        Value::Dict(d) => d.borrow().get(&Value::str(name)),
        Value::Instance(inst) => inst.borrow().attrs.borrow().get_name(&name),
        _ => None,
    }
}

fn template_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    if let Some(c) = interp.template_class.borrow().clone() {
        return Ok(c);
    }
    let mut attrs = HashMap::new();
    let mut order = Vec::new();
    for (member, src, _) in TEMPLATE_MEMBERS {
        let func = crate::dataclasses::compile(src, member)?;
        attrs.insert(member.to_string(), func);
    }
    order.extend(TEMPLATE_MEMBERS.iter().map(|(n, _, _)| n.to_string()));
    let class = interp.make_class_full(
        "Template",
        Vec::new(),
        attrs,
        Some("string.Template".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(c) = class else {
        return Err(NyxError::runtime_error("cannot build string.Template"));
    };
    *interp.template_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

fn string_call(name: &str, args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    if name == "template" {
        return template_call(args, interp);
    }
    match name {
        "capwords" => {
            let s = match one(args, "capwords")? {
                Value::Str(s) => s.to_string(),
                other => {
                    return Err(NyxError::type_error(format!(
                        "capwords() argument must be str, not {}",
                        other.type_name()
                    )))
                }
            };
            let sep = match args.get(1) {
                Some(Value::Str(s)) => Some(s.to_string()),
                Some(Value::None) | None => None,
                Some(other) => {
                    return Err(NyxError::type_error(format!(
                        "sep must be None or a string, not {}",
                        other.type_name()
                    )))
                }
            };
            let words: Vec<String> = match &sep {
                None => s.split_whitespace().map(|w| w.to_string()).collect(),
                Some(sep) => {
                    if sep.is_empty() {
                        return Err(NyxError::value_error("empty separator"));
                    }
                    s.split(sep.as_str()).map(|w| w.to_string()).collect()
                }
            };
            let caps: Vec<String> = words
                .iter()
                .map(|w| {
                    let mut chars = w.chars();
                    match chars.next() {
                        Some(c) => {
                            c.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
                        }
                        None => String::new(),
                    }
                })
                .collect();
            let _ = interp;
            Ok(Value::str(&caps.join(match &sep {
                None => " ",
                Some(s) => s,
            })))
        }
        "Template" | "Formatter" => Err(NyxError::new(
            "TypeError",
            format!(
                "string.{} is not implemented by this runtime; use str.format or an \
                 f-string for the same result",
                name
            ),
        )),
        _ => Err(NyxError::name_error(format!(
            "string has no member {}",
            name
        ))),
    }
}

// ---------------------------------------------------------------------------
// module tables
// ---------------------------------------------------------------------------

// Every helper the four modules expose, with the name the call path dispatches
// on. `Builtin::name` is `&'static str`, so the dispatch names are enumerated
// here rather than formatted at run time.
const OPERATOR_MEMBERS: &[(&str, &str)] = &[
    ("add", "operator_add"),
    ("sub", "operator_sub"),
    ("mul", "operator_mul"),
    ("truediv", "operator_truediv"),
    ("floordiv", "operator_floordiv"),
    ("mod", "operator_mod"),
    ("pow", "operator_pow"),
    ("matmul", "operator_matmul"),
    ("lshift", "operator_lshift"),
    ("rshift", "operator_rshift"),
    ("or_", "operator_or_"),
    ("xor", "operator_xor"),
    ("and_", "operator_and_"),
    ("eq", "operator_eq"),
    ("ne", "operator_ne"),
    ("lt", "operator_lt"),
    ("le", "operator_le"),
    ("gt", "operator_gt"),
    ("ge", "operator_ge"),
    ("is_", "operator_is_"),
    ("is_not", "operator_is_not"),
    ("neg", "operator_neg"),
    ("pos", "operator_pos"),
    ("invert", "operator_invert"),
    ("not_", "operator_not_"),
    ("truth", "operator_truth"),
    ("contains", "operator_contains"),
    ("indexOf", "operator_indexOf"),
    ("countOf", "operator_countOf"),
    ("concat", "operator_concat"),
    ("getitem", "operator_getitem"),
    ("setitem", "operator_setitem"),
    ("delitem", "operator_delitem"),
    ("length_hint", "operator_length_hint"),
    ("abs", "operator_abs"),
    ("index", "operator_index"),
    ("itemgetter", "operator_itemgetter"),
    ("attrgetter", "operator_attrgetter"),
    ("methodcaller", "operator_methodcaller"),
];

const CMATH_MEMBERS: &[(&str, &str)] = &[
    ("exp", "cmath_exp"),
    ("log", "cmath_log"),
    ("log10", "cmath_log10"),
    ("sqrt", "cmath_sqrt"),
    ("sin", "cmath_sin"),
    ("cos", "cmath_cos"),
    ("tan", "cmath_tan"),
    ("sinh", "cmath_sinh"),
    ("cosh", "cmath_cosh"),
    ("tanh", "cmath_tanh"),
    ("asin", "cmath_asin"),
    ("acos", "cmath_acos"),
    ("atan", "cmath_atan"),
    ("phase", "cmath_phase"),
    ("polar", "cmath_polar"),
    ("rect", "cmath_rect"),
    ("isfinite", "cmath_isfinite"),
    ("isnan", "cmath_isnan"),
    ("isinf", "cmath_isinf"),
];

const TYPES_MEMBERS: &[(&str, &str)] = &[
    ("FunctionType", "types_FunctionType"),
    ("LambdaType", "types_LambdaType"),
    ("BuiltinFunctionType", "types_BuiltinFunctionType"),
    ("MethodType", "types_MethodType"),
    ("ModuleType", "types_ModuleType"),
    ("GeneratorType", "types_GeneratorType"),
    ("NoneType", "types_NoneType"),
    ("MappingProxyType", "types_MappingProxyType"),
    ("SimpleNamespace", "types_SimpleNamespace"),
    ("TracebackType", "types_TracebackType"),
    ("FrameType", "types_FrameType"),
    ("CodeType", "types_CodeType"),
    ("CellType", "types_CellType"),
    ("EllipsisType", "types_EllipsisType"),
    ("NotImplementedType", "types_NotImplementedType"),
    ("new_class", "types_new_class"),
    ("coroutine", "types_coroutine"),
    ("prepare_class", "types_prepare_class"),
];

const STRING_MEMBERS: &[(&str, &str)] = &[
    ("capwords", "string_capwords"),
    ("Template", "string_Template"),
    ("Formatter", "string_Formatter"),
];

/// The members of `types`, `operator`, `cmath` and `string`.
pub fn module(name: &str, interp: &mut Interp) -> Result<Value, NyxError> {
    // A module is a dict carrying `__nyx_module__`; attribute access reads it
    // that way, so every member table has to be wrapped here.
    let wrapped = |d: Dict| {
        let mut d = d;
        d.insert(Value::str("__nyx_module__"), Value::Bool(true));
        // A module answers `__name__`, which a program reads to label what it
        // imported.
        d.insert(Value::str("__name__"), Value::str(name));
        Value::Dict(Rc::new(RefCell::new(d)))
    };
    match name {
        "operator" => {
            let mut d = Dict::new();
            for (member, dispatch) in OPERATOR_MEMBERS {
                d.insert(Value::str(member), builtin(dispatch));
            }
            Ok(wrapped(d))
        }
        "cmath" => {
            let mut d = Dict::new();
            d.insert(Value::str("pi"), Value::Float(std::f64::consts::PI));
            d.insert(Value::str("e"), Value::Float(std::f64::consts::E));
            d.insert(Value::str("tau"), Value::Float(std::f64::consts::TAU));
            d.insert(Value::str("inf"), Value::Float(f64::INFINITY));
            d.insert(Value::str("nan"), Value::Float(f64::NAN));
            for (member, dispatch) in CMATH_MEMBERS {
                d.insert(Value::str(member), builtin(dispatch));
            }
            Ok(wrapped(d))
        }
        "types" => {
            let mut d = Dict::new();
            for (member, dispatch) in TYPES_MEMBERS {
                // The simple type members are class objects, not callables:
                // `types.NoneType` *is* `type(None)`.
                let v = match SIMPLE_TYPES.iter().find(|(n, _)| *n == *member) {
                    Some((_, target)) => Value::BuiltinType(Rc::from(*target)),
                    None => builtin(dispatch),
                };
                d.insert(Value::str(member), v);
            }
            Ok(wrapped(d))
        }
        "string" => string_module(interp),
        _ => Err(NyxError::module_not_found(name)),
    }
}

/// Dispatch for the built-ins the four modules expose.
pub fn call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = if let Some(rest) = name.strip_prefix("operator_") {
        operator_call(rest, args, interp)
    } else if let Some(rest) = name.strip_prefix("cmath_") {
        cmath_call(rest, args)
    } else if name == "__string_template" {
        template_call(args, interp)
    } else if let Some(rest) = name.strip_prefix("string_") {
        string_call(rest, args, interp)
    } else if let Some(rest) = name.strip_prefix("types_") {
        types_call(rest, args, kwargs, interp)
    } else {
        return None;
    };
    Some(r)
}

fn types_call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    if let Some((_, target)) = SIMPLE_TYPES.iter().find(|(n, _)| *n == name) {
        // `types.FunctionType is type(lambda: 0)`, so the member is the class
        // object for that built-in type name.
        return Ok(Value::BuiltinType(Rc::from(*target)));
    }
    match name {
        "MappingProxyType" => {
            let v = one(args, "MappingProxyType")?;
            Ok(v.clone())
        }
        "SimpleNamespace" => {
            let mut attrs = std::collections::HashMap::new();
            for (k, v) in kwargs {
                attrs.insert(k.clone(), v.clone());
            }
            let order: Vec<String> = kwargs.iter().map(|(k, _)| k.clone()).collect();
            interp.make_class_full(
                "SimpleNamespace",
                Vec::new(),
                attrs,
                Some("types.SimpleNamespace".to_string()),
                Vec::new(),
                Vec::new(),
                order,
            )
        }
        "new_class" => Err(NyxError::new(
            "TypeError",
            "types.new_class is not implemented by this runtime; use the three-argument \
             form of type() to build a class from a name, bases and namespace",
        )),
        "coroutine" => Err(NyxError::new(
            "TypeError",
            "types.coroutine is not implemented by this runtime; native coroutines \
             declared with async def are",
        )),
        "prepare_class" => Err(NyxError::new(
            "TypeError",
            "types.prepare_class is not implemented by this runtime; __prepare__ on a \
             metaclass is",
        )),
        _ => Err(NyxError::name_error(format!(
            "types has no member {}",
            name
        ))),
    }
}
