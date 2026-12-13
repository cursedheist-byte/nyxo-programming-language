//! Built-in functions and methods for the bootstrap interpreter.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::io::Write;
use std::rc::Rc;

use nyx_frontend::ast::BinOp;
use crate::interp::{as_float, as_int, cmp_values, range_len, Interp};
use crate::value::*;

pub fn builtin(name: &'static str) -> Value {
    Value::Builtin(Rc::new(Builtin { name }))
}

pub fn has_method(value: &Value, name: &str) -> bool {
    // The dunder aliases CPython exposes on every built-in container, so
    // `"abc".__len__()` and `[1].__len__()` work like their slots.
    if name.starts_with("__") && !matches!(value, Value::Instance(_) | Value::Class(_)) {
        return matches!(
            name,
            "__len__" | "__str__" | "__repr__" | "__contains__" | "__iter__"
        );
    }
    match value {
        Value::Str(_) => matches!(
            name,
            "upper"
                | "lower"
                | "strip"
                | "lstrip"
                | "rstrip"
                | "split"
                | "rsplit"
                | "join"
                | "replace"
                | "startswith"
                | "endswith"
                | "find"
                | "rfind"
                | "count"
                | "index"
                | "rindex"
                | "capitalize"
                | "title"
                | "isdigit"
                | "isalpha"
                | "isalnum"
                | "isspace"
                | "isupper"
                | "islower"
                | "istitle"
                | "zfill"
                | "format"
                | "center"
                | "ljust"
                | "rjust"
                | "expandtabs"
                | "partition"
                | "rpartition"
                | "removeprefix"
                | "removesuffix"
                | "splitlines"
                | "swapcase"
        ),
        Value::List(_) => matches!(
            name,
            "append"
                | "extend"
                | "insert"
                | "pop"
                | "remove"
                | "clear"
                | "index"
                | "count"
                | "sort"
                | "reverse"
                | "copy"
        ),
        Value::Dict(_) => matches!(
            name,
            "get"
                | "keys"
                | "values"
                | "items"
                | "update"
                | "pop"
                | "setdefault"
                | "clear"
                | "copy"
                | "popitem"
        ),
        Value::Set(_) => matches!(
            name,
            "add"
                | "remove"
                | "discard"
                | "union"
                | "intersection"
                | "difference"
                | "symmetric_difference"
                | "intersection_update"
                | "difference_update"
                | "symmetric_difference_update"
                | "issubset"
                | "issuperset"
                | "update"
                | "clear"
                | "copy"
        ),
        Value::Tuple(_) => matches!(name, "count" | "index"),
        Value::Property(_) => matches!(name, "getter" | "setter" | "deleter"),
        _ => false,
    }
}

/// Calls a dunder alias (`__len__`, `__str__`, `__repr__`, `__contains__`) on a
/// built-in value, so every container answers them consistently.
fn dunder_method(
    recv: &Value,
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let arity = |n: usize| -> Option<Result<Value, NyxError>> {
        if args.len() == n {
            None
        } else {
            Some(Err(arity_error(name, n, args.len())))
        }
    };
    match name {
        "__len__" => {
            if let Some(e) = arity(0) {
                return Some(e);
            }
            let len = match call_builtin("len", vec![recv.clone()], Vec::new(), interp) {
                Ok(Value::Int(n)) => n,
                Ok(_) => return None,
                Err(e) => return Some(Err(e)),
            };
            Some(Ok(Value::Int(len)))
        }
        "__str__" | "__repr__" => {
            if let Some(e) = arity(0) {
                return Some(e);
            }
            let text = if name == "__str__" {
                print_str(interp, recv)
            } else {
                repr_value(interp, recv)
            };
            Some(text.map(|t| Value::Str(t.into())))
        }
        "__contains__" => {
            if let Some(e) = arity(1) {
                return Some(e);
            }
            Some(interp.contains(recv, &args[0]).map(Value::Bool))
        }
        "__iter__" => {
            if let Some(e) = arity(0) {
                return Some(e);
            }
            match recv {
                // Iterators must answer `__iter__` with themselves.
                Value::List(_) | Value::Dict(_) | Value::Set(_) | Value::Tuple(_) | Value::Str(_) => {
                    Some(Ok(Value::List(Rc::new(RefCell::new(
                        match interp.iter_values(recv) {
                            Ok(items) => items,
                            Err(e) => return Some(Err(e)),
                        },
                    )))))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn kwarg(kw: &[(String, Value)], name: &str) -> Option<Value> {
    kw.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone())
}

fn bad_kw(name: &str, kwargs: &[(String, Value)]) -> NyxError {
    NyxError::type_error(format!(
        "{}() got an unexpected keyword argument '{}'",
        name,
        kwargs.first().map(|(n, _)| n.as_str()).unwrap_or("")
    ))
}

pub fn call_builtin(
    name: &str,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    if let Some(r) = special_builtin(name, &args, interp) {
        return r;
    }
    match name {
        "print" => {
            if let Some(v) = kwarg(&kwargs, "file") {
                let _ = v;
            }
            let sep = match kwarg(&kwargs, "sep") {
                Some(Value::None) | None => " ".to_string(),
                Some(v) => v.to_display(),
            };
            let end = match kwarg(&kwargs, "end") {
                Some(Value::None) | None => "\n".to_string(),
                Some(v) => v.to_display(),
            };
            let mut parts: Vec<String> = Vec::with_capacity(args.len());
            for value in args.iter() {
                parts.push(print_str(interp, value)?);
            }
            let text = format!("{}{}", parts.join(&sep), end);
            interp.stdout.extend_from_slice(text.as_bytes());
            Ok(Value::None)
        }
        // `pow(base, exp)` and the three-argument modular form
        // `pow(base, exp, mod)`, which needs integer arguments.
        "divmod" => {
            if args.len() != 2 {
                return Err(arity_error(name, 2, args.len()));
            }
            let quotient = interp.binop(BinOp::FloorDiv, &args[0], &args[1])?;
            let remainder = interp.binop(BinOp::Mod, &args[0], &args[1])?;
            Ok(Value::tuple(vec![quotient, remainder]))
        }
        "pow" => {
            if args.len() < 2 || args.len() > 3 {
                return Err(arity_error(name, 2, args.len()));
            }
            match (args.get(2), &args[0], &args[1]) {
                (None, _, _) => interp.binop(BinOp::Pow, &args[0], &args[1]),
                (Some(Value::None), _, _) => interp.binop(BinOp::Pow, &args[0], &args[1]),
                (Some(m), Value::Int(b), Value::Int(e)) => {
                    let m = as_int(m)?;
                    if m == 0 {
                        return Err(NyxError::value_error("pow() 3rd argument cannot be 0"));
                    }
                    // A negative exponent is the modular inverse of the base
                    // raised to `|e|`, so `pow(2, -1, 5)` is 3 and
                    // `pow(10, -2, 7)` is 4. `pow(4, -1, 8)` has no inverse.
                    let base_value = if *e < 0 {
                        match crate::value::modular_inverse(*b, m) {
                            Some(inv) => inv,
                            None => {
                                return Err(NyxError::value_error(
                                    "base is not invertible for the given modulus",
                                ))
                            }
                        }
                    } else {
                        *b
                    };
                    let mut result: i128 = 1;
                    let mut base = (base_value as i128).rem_euclid(m as i128);
                    let mut power = (*e).unsigned_abs();
                    while power > 0 {
                        if power & 1 == 1 {
                            result = result * base % (m as i128);
                        }
                        base = base * base % (m as i128);
                        power >>= 1;
                    }
                    // CPython returns a result with the sign of the modulus.
                    if result != 0 && m < 0 {
                        result += m as i128;
                    }
                    Ok(Value::Int(result as i64))
                }
                (Some(_), _, _) => Err(NyxError::type_error(
                    "pow() 3rd argument not allowed unless all arguments are integers",
                )),
            }
        }
        "len" => {
            if args.len() != 1 {
                return Err(arity_error(name, 1, args.len()));
            }
            let n = match &args[0] {
                Value::Str(s) => s.chars().count() as i64,
                Value::List(items) => items.borrow().len() as i64,
                Value::Tuple(items) => items.len() as i64,
                Value::Dict(d) => d.borrow().len() as i64,
                Value::Set(s) => s.borrow().len() as i64,
                Value::Range(a, b, step) => range_len(*a, *b, *step),
                Value::Instance(_) => {
                    let method = interp.get_attr(&args[0], "__len__")?;
                    let v = interp.call_value(&method, Vec::new(), Vec::new())?;
                    as_int(&v)?
                }
                other => {
                    return Err(NyxError::type_error(format!(
                        "object of type '{}' has no len()",
                        other.type_name()
                    )))
                }
            };
            Ok(Value::Int(n))
        }
        "str" => {
            let Some(value) = args.first() else {
                return Ok(Value::str(""));
            };
            // `print_str` already prefers a user `__str__`, renders exception
            // objects by their message, and keeps containers' repr spelling.
            Ok(Value::str(&print_str(interp, value)?))
        }
        "repr" => {
            let Some(value) = args.first() else {
                return Ok(Value::str(""));
            };
            if let (Value::Instance(_), Ok(method)) = (value, interp.get_attr(value, "__repr__")) {
                let out = interp.call_value(&method, Vec::new(), Vec::new())?;
                return Ok(Value::str(&out.to_display()));
            }
            Ok(Value::str(&repr_value(interp, value)?))
        }
        "int" => {
            let base = match args.get(1) {
                Some(v) => as_int(v)?,
                None => match kwarg(&kwargs, "base") {
                    Some(v) => as_int(&v)?,
                    None => 10,
                },
            };
            match args.first() {
                None => Ok(Value::Int(0)),
                Some(Value::Int(i)) => Ok(Value::Int(*i)),
                Some(Value::Bool(b)) => Ok(Value::Int(*b as i64)),
                Some(Value::Float(f)) => Ok(Value::Int(*f as i64)),
                Some(Value::Str(s)) => {
                    let parsed = parse_int_text(s, base);
                    match parsed {
                        Some(v) => Ok(Value::Int(v)),
                        None => Err(NyxError::value_error(format!(
                            "invalid literal for int() with base {}: {}",
                            base,
                            Value::str(s).repr()
                        ))),
                    }
                }
                Some(other) => Err(NyxError::type_error(format!(
                    "int() argument must be a string or a number, not '{}'",
                    other.type_name()
                ))),
            }
        }
        "float" => match args.first() {
            None => Ok(Value::Float(0.0)),
            Some(Value::Str(s)) => match s.trim().parse::<f64>() {
                Ok(v) => Ok(Value::Float(v)),
                Err(_) => Err(NyxError::value_error(format!(
                    "could not convert string to float: {}",
                    Value::str(s).repr()
                ))),
            },
            Some(v) => Ok(Value::Float(as_float(v)?)),
        },
        "bool" => Ok(Value::Bool(args.first().map(|v| v.is_truthy()).unwrap_or(false))),
        "abs" => match args.first() {
            Some(Value::Int(i)) => Ok(Value::Int(i.wrapping_abs())),
            Some(Value::Bool(b)) => Ok(Value::Int(*b as i64)),
            Some(Value::Float(f)) => Ok(Value::Float(f.abs())),
            Some(other) => Err(NyxError::type_error(format!(
                "bad operand type for abs(): '{}'",
                other.type_name()
            ))),
            None => Err(arity_error(name, 1, 0)),
        },
        "min" | "max" => {
            let want_min = name == "min";
            // `min()` with no arguments is a TypeError; `min([])` is a
            // ValueError because the sequence is empty.
            if args.is_empty() {
                return Err(NyxError::type_error(format!(
                    "{} expected at least 1 argument, got 0",
                    name
                )));
            }
            let mut items = args.clone();
            if items.len() == 1 {
                items = interp.iter_values(&items[0])?;
            }
            if items.is_empty() {
                return Err(NyxError::value_error(format!(
                    "{}() arg is an empty sequence",
                    name
                )));
            }
            let mut best = items[0].clone();
            for item in items.iter().skip(1) {
                let ord = cmp_values(item, &best).ok_or_else(|| {
                    NyxError::type_error(format!(
                        "'<' not supported between instances of '{}' and '{}'",
                        item.type_name(),
                        best.type_name()
                    ))
                })?;
                if (want_min && ord == Ordering::Less) || (!want_min && ord == Ordering::Greater) {
                    best = item.clone();
                }
            }
            Ok(best)
        }
        "sum" => {
            let items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => return Err(arity_error(name, 1, 0)),
            };
            let mut total = args.get(1).cloned().unwrap_or(Value::Int(0));
            for item in items {
                total = interp.binop(nyx_frontend::ast::BinOp::Add, &total, &item)?;
            }
            Ok(total)
        }
        "range" => {
            let (start, stop, step) = match args.len() {
                1 => (0, as_int(&args[0])?, 1),
                2 => (as_int(&args[0])?, as_int(&args[1])?, 1),
                3 => (
                    as_int(&args[0])?,
                    as_int(&args[1])?,
                    as_int(&args[2])?,
                ),
                _ => return Err(arity_error(name, 3, args.len())),
            };
            if step == 0 {
                return Err(NyxError::value_error("range() arg 3 must not be zero"));
            }
            Ok(Value::Range(start, stop, step))
        }
        "enumerate" => {
            let items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => return Err(arity_error(name, 1, 0)),
            };
            let start_arg = match args.get(1) {
                Some(v) => Some(v.clone()),
                None => kwarg(&kwargs, "start"),
            };
            let start = match start_arg {
                Some(ref v) => as_int(v)?,
                None => 0,
            };
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.into_iter().enumerate() {
                out.push(Value::tuple(vec![Value::Int(start + i as i64), item]));
            }
            Ok(Value::list(out))
        }
        "zip" => {
            let mut seqs = Vec::new();
            for a in &args {
                seqs.push(interp.iter_values(a)?);
            }
            let n = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(Value::tuple(seqs.iter().map(|s| s[i].clone()).collect()));
            }
            Ok(Value::list(out))
        }
        "staticmethod" => {
            let target = arg(&args, 0, name)?;
            match target {
                Value::Function(f) => Ok(Value::StaticMethod(f)),
                // A built-in function needs no binding either, so wrapping it
                // would change nothing observable.
                Value::Builtin(_) => Ok(target),
                other => Err(NyxError::type_error(format!(
                    "staticmethod() argument must be callable, not '{}'",
                    other.type_name()
                ))),
            }
        }
        "classmethod" => {
            let target = arg(&args, 0, name)?;
            match target {
                Value::Function(f) => Ok(Value::ClassMethod(f)),
                Value::Builtin(_) => Ok(target),
                other => Err(NyxError::type_error(format!(
                    "classmethod() argument must be callable, not '{}'",
                    other.type_name()
                ))),
            }
        }
        "property" => {
            let fget = args.first().cloned();
            let fset = args.get(1).cloned().or_else(|| kwarg(&kwargs, "fset"));
            let fdel = args.get(2).cloned().or_else(|| kwarg(&kwargs, "fdel"));
            Ok(Value::Property(Rc::new(Property { fget, fset, fdel })))
        }
        "super" => {
            match args.len() {
                0 => match interp.active_method.last().cloned() {
                    Some((class, instance)) => Ok(Value::Super(Rc::new(SuperObj { class, instance }))),
                    None => Err(NyxError::runtime_error(
                        "super(): no current method to bind to; use super(Class, self)",
                    )),
                },
                1 => Err(NyxError::type_error(
                    "super() takes at least 1 argument (1 given)",
                )),
                2 => {
                    let class = match &args[0] {
                        Value::Class(c) => Rc::clone(c),
                        other => {
                            return Err(NyxError::type_error(format!(
                                "super() argument 1 must be a type, not '{}'",
                                other.type_name()
                            )))
                        }
                    };
                    let instance = args[1].clone();
                    Ok(Value::Super(Rc::new(SuperObj { class, instance })))
                }
                _ => Err(arity_error(name, 2, args.len())),
            }
        }
        "sorted" => {
            let items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => return Err(arity_error(name, 1, 0)),
            };
            let reverse = matches!(kwarg(&kwargs, "reverse"), Some(v) if v.is_truthy());
            let key = kwarg(&kwargs, "key");
            let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(items.len());
            for item in items {
                let k = match &key {
                    Some(f) if !matches!(f, Value::None) => interp.call_value(f, vec![item.clone()], Vec::new())?,
                    _ => item.clone(),
                };
                keyed.push((k, item));
            }
            keyed.sort_by(|a, b| cmp_values(&a.0, &b.0).unwrap_or(Ordering::Equal));
            if reverse {
                keyed.reverse();
            }
            Ok(Value::list(keyed.into_iter().map(|(_, v)| v).collect()))
        }
        "reversed" => {
            let mut items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => return Err(arity_error(name, 1, 0)),
            };
            items.reverse();
            Ok(Value::list(items))
        }
        "list" => {
            let items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => Vec::new(),
            };
            Ok(Value::list(items))
        }
        "tuple" => {
            let items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => Vec::new(),
            };
            Ok(Value::tuple(items))
        }
        "dict" => {
            let mut d = Dict::new();
            if let Some(v) = args.first() {
                match v {
                    Value::Dict(src) => {
                        for (k, val) in src.borrow().entries.iter() {
                            d.insert(k.clone(), val.clone());
                        }
                    }
                    other => {
                        let items = interp.iter_values(other)?;
                        for item in items {
                            let pair = interp.iter_values(&item)?;
                            if pair.len() != 2 {
                                return Err(NyxError::value_error(
                                    "dictionary update sequence element has length != 2",
                                ));
                            }
                            d.insert(pair[0].clone(), pair[1].clone());
                        }
                    }
                }
            }
            for (k, v) in kwargs {
                d.insert(Value::str(&k), v);
            }
            Ok(Value::Dict(Rc::new(RefCell::new(d))))
        }
        "set" => {
            let items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => Vec::new(),
            };
            let mut out: Vec<Value> = Vec::new();
            for item in items {
                if !out.iter().any(|x| x.eq_value(&item)) {
                    out.push(item);
                }
            }
            Ok(Value::set(out))
        }
        "hex" | "oct" | "bin" => {
            let n = as_int(&arg(&args, 0, name)?)?;
            let (prefix, digits) = match name {
                "hex" => ("0x", format!("{:x}", n.unsigned_abs())),
                "oct" => ("0o", format!("{:o}", n.unsigned_abs())),
                _ => ("0b", format!("{:b}", n.unsigned_abs())),
            };
            let sign = if n < 0 { "-" } else { "" };
            Ok(Value::str(&format!("{}{}{}", sign, prefix, digits)))
        }
        "__exception_init__" => {
            let instance = arg(&args, 0, name)?;
            if let Value::Instance(inst) = &instance {
                let rest: Vec<Value> = args.iter().skip(1).cloned().collect();
                inst.borrow_mut().attrs.insert("args".to_string(), Value::tuple(rest));
            }
            Ok(Value::None)
        }
        "format" => {
            let value = arg(&args, 0, name)?;
            let spec = match args.get(1) {
                Some(Value::Str(s)) => s.to_string(),
                Some(other) => other.to_display(),
                None => String::new(),
            };
            Ok(Value::str(&format_with_spec(&value, &spec)?))
        }
        "type" => {
            match args.first() {
                // A user instance knows its class, so `type(x)` returns it and
                // `type(x).__name__` works as in CPython.
                Some(Value::Instance(inst)) => Ok(Value::Class(Rc::clone(&inst.borrow().class))),
                Some(Value::Class(c)) => Ok(Value::Class(Rc::clone(c))),
                // Built-in values have no type objects in this tier, so their
                // type is reported as its name; this is a recorded deviation.
                other => Ok(Value::str(other.map(|v| v.type_name()).unwrap_or("NoneType"))),
            }
        }
        "isinstance" => {
            let value = arg(&args, 0, name)?;
            let spec = arg(&args, 1, name)?;
            Ok(Value::Bool(is_instance_of(&value, &spec)?))
        }
        // `issubclass(E, Exception)` for user classes and built-in names.
        "issubclass" => {
            let sub = arg(&args, 0, name)?;
            let spec = arg(&args, 1, name)?;
            let target = match &spec {
                Value::Class(c) => c.name.clone(),
                Value::Builtin(b) => b.name.to_string(),
                Value::Str(s) => s.to_string(),
                other => {
                    return Err(NyxError::type_error(format!(
                        "issubclass() arg 2 must be a class, not '{}'",
                        other.type_name()
                    )))
                }
            };
            let matched = match &sub {
                Value::Class(c) => {
                    c.name == target || crate::interp::class_is_subclass(
                        c,
                        &crate::interp::builtin_exception_class(&target),
                    )
                }
                Value::Builtin(b) => crate::interp::builtin_name_is_subclass(b.name, &target),
                other => {
                    return Err(NyxError::type_error(format!(
                        "issubclass() arg 1 must be a class, not '{}'",
                        other.type_name()
                    )))
                }
            };
            Ok(Value::Bool(matched))
        }
        // Reflection helpers. `hasattr` is `getattr` with the exception
        // swallowed, exactly as CPython defines it.
        "hasattr" => {
            let obj = arg(&args, 0, name)?;
            let attr = want_str(&arg(&args, 1, name)?, "attribute name")?;
            Ok(Value::Bool(
                interp.get_attr(&obj, &attr).is_ok(),
            ))
        }
        "getattr" => {
            let obj = arg(&args, 0, name)?;
            let attr = want_str(&arg(&args, 1, name)?, "attribute name")?;
            match interp.get_attr(&obj, &attr) {
                Ok(v) => Ok(v),
                Err(e) => match args.get(2) {
                    Some(default) => Ok(default.clone()),
                    None => Err(e),
                },
            }
        }
        "setattr" => {
            let obj = arg(&args, 0, name)?;
            let attr = want_str(&arg(&args, 1, name)?, "attribute name")?;
            let value = arg(&args, 2, name)?;
            interp.set_attr(&obj, &attr, value)?;
            Ok(Value::None)
        }
        "delattr" => {
            let obj = arg(&args, 0, name)?;
            let attr = want_str(&arg(&args, 1, name)?, "attribute name")?;
            interp.del_attr(&obj, &attr)?;
            Ok(Value::None)
        }
        "callable" => {
            let obj = arg(&args, 0, name)?;
            Ok(Value::Bool(matches!(
                obj,
                Value::Function(_)
                    | Value::Builtin(_)
                    | Value::BoundMethod(_, _)
                    | Value::BoundMethodOf(_, _, _)
                    | Value::BoundBuiltin(_, _)
                    | Value::Class(_)
            )))
        }
        // Values are reference counted and immovable in this tier, so the
        // pointer is a stable, unique identity while the value is alive.
        "id" => {
            let obj = arg(&args, 0, name)?;
            let identity = match &obj {
                Value::List(rc) => Rc::as_ptr(rc) as usize,
                Value::Dict(rc) => Rc::as_ptr(rc) as usize,
                Value::Set(rc) => Rc::as_ptr(rc) as usize,
                Value::Instance(rc) => Rc::as_ptr(rc) as usize,
                Value::Class(rc) => Rc::as_ptr(rc) as usize,
                Value::Function(rc) => Rc::as_ptr(rc) as usize,
                Value::Str(rc) => Rc::as_ptr(rc) as *const u8 as usize,
                other => other as *const Value as usize,
            };
            Ok(Value::Int(identity as i64))
        }
        // A real hash needs `__hash__` to agree with `__eq__`; this build only
        // promises Python's contract for the immutable built-in scalars.
        "hash" => {
            let obj = arg(&args, 0, name)?;
            let h = match &obj {
                Value::Int(i) => *i,
                Value::Bool(b) => *b as i64,
                Value::Float(f) => {
                    if f.fract() == 0.0 && f.is_finite() {
                        *f as i64
                    } else {
                        f.to_bits() as i64
                    }
                }
                Value::Str(s) => {
                    // CPython randomises string hashes per run; this build uses
                    // a stable FNV-1a so results are reproducible.
                    let mut h: u64 = 0xcbf29ce484222325;
                    for b in s.bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                    h as i64
                }
                Value::None => 0,
                Value::Tuple(items) => {
                    let mut h: i64 = 0x345678;
                    for item in items.iter() {
                        let part = call_builtin("hash", vec![item.clone()], Vec::new(), interp)?;
                        h = h.wrapping_mul(1000003) ^ as_int(&part)?;
                    }
                    h
                }
                other => {
                    return Err(NyxError::type_error(format!(
                        "unhashable type: '{}'",
                        other.type_name()
                    )))
                }
            };
            Ok(Value::Int(h))
        }
        "ord" => match args.first() {
            Some(Value::Str(s)) => match s.chars().next() {
                Some(c) => Ok(Value::Int(c as i64)),
                None => Err(NyxError::type_error("ord() expected a character")),
            },
            _ => Err(NyxError::type_error("ord() expected a character")),
        },
        "chr" => {
            let i = as_int(args.first().ok_or_else(|| arity_error(name, 1, 0))?)?;
            match char::from_u32(i as u32) {
                Some(c) => Ok(Value::str(&c.to_string())),
                None => Err(NyxError::value_error("chr() arg not in range")),
            }
        }
        "round" => {
            let first = args.first().ok_or_else(|| arity_error(name, 1, 0))?;
            let v = as_float(first)?;
            match args.get(1) {
                None | Some(Value::None) => Ok(Value::Int(round_half_even(v))),
                Some(d) => {
                    let places = as_int(d)?;
                    let rounded = round_digits(v, places)?;
                    // An integer argument rounds back to an integer, as in
                    // CPython where round(1234, -2) is the int 1200.
                    if matches!(first, Value::Int(_) | Value::Bool(_)) {
                        Ok(Value::Int(rounded as i64))
                    } else {
                        Ok(Value::Float(rounded))
                    }
                }
            }
        }
        "any" => {
            let items = interp.iter_values(args.first().ok_or_else(|| arity_error(name, 1, 0))?)?;
            Ok(Value::Bool(items.iter().any(|v| v.is_truthy())))
        }
        "all" => {
            let items = interp.iter_values(args.first().ok_or_else(|| arity_error(name, 1, 0))?)?;
            Ok(Value::Bool(items.iter().all(|v| v.is_truthy())))
        }
        "map" => {
            let f = args.first().ok_or_else(|| arity_error(name, 2, 0))?.clone();
            let items = interp.iter_values(args.get(1).ok_or_else(|| arity_error(name, 2, 1))?)?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(interp.call_value(&f, vec![item], Vec::new())?);
            }
            Ok(Value::list(out))
        }
        "filter" => {
            let f = args.first().ok_or_else(|| arity_error(name, 2, 0))?.clone();
            let items = interp.iter_values(args.get(1).ok_or_else(|| arity_error(name, 2, 1))?)?;
            let mut out = Vec::new();
            for item in items {
                let keep = match &f {
                    Value::None => item.is_truthy(),
                    _ => interp.call_value(&f, vec![item.clone()], Vec::new())?.is_truthy(),
                };
                if keep {
                    out.push(item);
                }
            }
            Ok(Value::list(out))
        }
        "input" => {
            if let Some(p) = args.first() {
                print!("{}", p.to_display());
                let _ = std::io::stdout().flush();
            }
            let mut line = String::new();
            match std::io::stdin().read_line(&mut line) {
                Ok(_) => {
                    while line.ends_with('\n') || line.ends_with('\r') {
                        line.pop();
                    }
                    Ok(Value::str(&line))
                }
                Err(_) => Err(NyxError::new("EOFError", "EOF when reading a line")),
            }
        }
        "not_implemented" => Err(NyxError::new(
            "NotImplementedError",
            "this built-in is not implemented yet",
        )),
        _ => {
            if is_exception_class(name) {
                let class = crate::interp::builtin_exception_class(name);
                let mut attrs = std::collections::HashMap::new();
                attrs.insert("args".to_string(), Value::tuple(args));
                attrs.insert("__cause__".to_string(), Value::None);
                attrs.insert("__context__".to_string(), Value::None);
                attrs.insert("__traceback__".to_string(), Value::None);
                attrs.insert("__suppress_context__".to_string(), Value::Bool(false));
                let inst = Rc::new(RefCell::new(Instance { class, attrs }));
                return Ok(Value::Instance(inst));
            }
            if !kwargs.is_empty() {
                return Err(bad_kw(name, &kwargs));
            }
            Err(NyxError::name_error(format!(
                "name '{}' is not defined",
                name
            )))
        }
    }
}

pub fn arity_error(name: &str, expected: usize, got: usize) -> NyxError {
    NyxError::type_error(format!(
        "{}() takes {} arguments ({} given)",
        name, expected, got
    ))
}
pub fn call_method(
    recv: &Value,
    name: &str,
    args: Vec<Value>,
    _kwargs: Vec<(String, Value)>,
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    if name.starts_with("__") {
        if let Some(result) = dunder_method(recv, name, &args, interp) {
            return result;
        }
    }
    match recv {
        Value::Str(s) => str_method(s, name, &args, &_kwargs, interp),
        Value::List(items) => list_method(items, name, &args, &_kwargs, interp),
        Value::Dict(d) => dict_method(d, name, &args, &_kwargs, interp),
        Value::Set(items) => set_method(items, name, &args, &_kwargs, interp),
        Value::Tuple(items) => tuple_method(items, name, &args, &_kwargs, interp),
        // `range` exposes its bounds as read-only attributes, not methods;
        // `get_attr` routes them here so `range(10)[1:8:3].stop` is 8.
        Value::Range(start, stop, step) => match name {
            "start" => Ok(Value::Int(*start)),
            "stop" => Ok(Value::Int(*stop)),
            "step" => Ok(Value::Int(*step)),
            _ => Err(NyxError::attribute_error(format!(
                "'range' object has no attribute '{}'",
                name
            ))),
        },
        Value::Property(p) => {
            let f = arg(&args, 0, name)?;
            let mut fget = p.fget.clone();
            let mut fset = p.fset.clone();
            let mut fdel = p.fdel.clone();
            match name {
                "getter" => fget = Some(f),
                "setter" => fset = Some(f),
                "deleter" => fdel = Some(f),
                _ => {}
            }
            Ok(Value::Property(Rc::new(Property { fget, fset, fdel })))
        }
        _ => Err(NyxError::attribute_error(format!(
            "'{}' object has no attribute '{}'",
            recv.type_name(),
            name
        ))),
    }
}

fn arg(args: &[Value], i: usize, name: &str) -> Result<Value, NyxError> {
    args.get(i)
        .cloned()
        .ok_or_else(|| arity_error(name, i + 1, args.len()))
}

fn want_str(v: &Value, what: &str) -> Result<Rc<str>, NyxError> {
    match v {
        Value::Str(s) => Ok(Rc::clone(s)),
        _ => Err(NyxError::type_error(format!(
            "{} must be str, not {}",
            what,
            v.type_name()
        ))),
    }
}

/// Character bounds of `s[start:end]` for the methods that take optional
/// indices, with CPython's negative-index and clamping rules.
fn char_bounds(
    s: &str,
    start: Option<&Value>,
    end: Option<&Value>,
) -> Result<(usize, usize), NyxError> {
    let n = s.chars().count() as i64;
    let adjust = |v: Option<&Value>, default: i64| -> Result<i64, NyxError> {
        match v {
            None | Some(Value::None) => Ok(default),
            Some(Value::Int(i)) => Ok(*i),
            Some(Value::Bool(b)) => Ok(*b as i64),
            Some(other) => Err(NyxError::type_error(format!(
                "slice indices must be integers or None, not {}",
                other.type_name()
            ))),
        }
    };
    let raw_lo = adjust(start, 0)?;
    let raw_hi = adjust(end, n)?;
    let lo = (if raw_lo < 0 { raw_lo + n } else { raw_lo }).clamp(0, n);
    let hi = (if raw_hi < 0 { raw_hi + n } else { raw_hi }).clamp(0, n);
    // A start past the end yields an empty window, as in a slice.
    Ok((lo as usize, hi.max(lo) as usize))
}

/// `str.split(None, n)` and `str.rsplit(None, n)` with CPython's exact
/// whitespace handling: the untouched prefix (rsplit) or suffix (split) keeps
/// its spacing, and only the outermost run of whitespace is dropped.
fn ws_split(s: &str, limit: Option<usize>, right: bool) -> Vec<String> {
    // Byte ranges of every word, in order.
    let mut words: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in s.char_indices() {
        if c.is_whitespace() {
            if let Some(a) = start.take() {
                words.push((a, i));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(a) = start {
        words.push((a, s.len()));
    }
    if words.is_empty() {
        return Vec::new();
    }
    let stripped = |out: &mut Vec<String>, (a, b): (usize, usize)| {
        out.push(s[a..b].to_string());
    };
    let n = match limit {
        None => usize::MAX,
        Some(n) => n,
    };
    let k = words.len();
    if n >= k {
        let mut out = Vec::with_capacity(k);
        for w in &words {
            stripped(&mut out, *w);
        }
        return out;
    }
    if !right {
        // First `n` words, then the raw remainder from the next word's start.
        let mut out: Vec<String> = words[..n].iter().map(|(a, b)| s[*a..*b].to_string()).collect();
        out.push(s[words[n].0..].to_string());
        out
    } else {
        // Raw prefix up to the separator run before the first kept word, then
        // the last `n` words.
        let first_kept = k - n;
        let cut = if first_kept == 0 {
            words[k - 1].1
        } else {
            words[first_kept - 1].1
        };
        let mut out = vec![s[..cut].to_string()];
        for w in &words[first_kept..] {
            stripped(&mut out, *w);
        }
        out
    }
}

fn str_method(
    s: &Rc<str>,
    name: &str,
    args: &[Value],
    kw: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    match name {
        "upper" => Ok(Value::str(&s.to_uppercase())),
        "lower" => Ok(Value::str(&s.to_lowercase())),
        "strip" | "lstrip" | "rstrip" => {
            let filtered = match args.first() {
                None | Some(Value::None) => match name {
                    "strip" => s.trim().to_string(),
                    "lstrip" => s.trim_start().to_string(),
                    _ => s.trim_end().to_string(),
                },
                Some(v) => {
                    let cut = want_str(v, "strip argument")?;
                    let set: Vec<char> = cut.chars().collect();
                    let is_cut = |c: char| set.contains(&c);
                    match name {
                        "strip" => s.trim_matches(is_cut).to_string(),
                        "lstrip" => s.trim_start_matches(is_cut).to_string(),
                        _ => s.trim_end_matches(is_cut).to_string(),
                    }
                }
            };
            Ok(Value::str(&filtered))
        }
        "split" | "rsplit" => {
            // `maxsplit` may be positional or `maxsplit=`; a negative value (or
            // `None`) means "no limit", as in CPython.
            let limit = match args.get(1) {
                Some(Value::None) => None,
                Some(v) => Some(as_int(v)?),
                None => match kwarg(kw, "maxsplit") {
                    Some(Value::None) => None,
                    Some(v) => Some(as_int(&v)?),
                    None => None,
                },
            }
            .filter(|n| *n >= 0);
            let parts: Vec<String> = match args.first() {
                None | Some(Value::None) => {
                    let limit = limit.map(|n| n as usize);
                    return Ok(Value::list(
                        ws_split(s, limit, name == "rsplit")
                            .into_iter()
                            .map(|p| Value::str(&p))
                            .collect(),
                    ));
                }
                Some(v) => {
                    let sep = want_str(v, "split separator")?;
                    if sep.is_empty() {
                        return Err(NyxError::value_error("empty separator"));
                    }
                    let Some(maxsplit) = limit else {
                        return Ok(Value::list(s.split(&*sep).map(Value::str).collect()));
                    };
                    let maxsplit = maxsplit as usize;
                    if name == "rsplit" {
                        // `rsplit` splits from the right, so the head keeps the
                        // remaining separators: "a-b-c".rsplit("-", 1) is
                        // ["a-b", "c"].
                        let mut pieces: Vec<&str> = s.rsplitn(maxsplit + 1, &*sep).collect();
                        pieces.reverse();
                        pieces.into_iter().map(|p| p.to_string()).collect()
                    } else {
                        s.splitn(maxsplit + 1, &*sep)
                            .map(|p| p.to_string())
                            .collect()
                    }
                }
            };
            Ok(Value::list(parts.into_iter().map(|p| Value::str(&p)).collect()))
        }
        "join" => {
            let items = interp.iter_values(&arg(args, 0, name)?)?;
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                parts.push(want_str(&item, "sequence item")?.to_string());
            }
            Ok(Value::str(&parts.join(s)))
        }
        "replace" => {
            let old = want_str(&arg(args, 0, name)?, "replace argument")?;
            let new = want_str(&arg(args, 1, name)?, "replace argument")?;
            let count = match args.get(2) {
                Some(v) => as_int(v)?,
                None => -1,
            };
            let out = if count < 0 {
                s.replace(&*old, &new)
            } else {
                s.replacen(&*old, &new, count as usize)
            };
            Ok(Value::str(&out))
        }
        "startswith" | "endswith" => {
            // A tuple of prefixes/suffixes matches when any member does.
            let target = arg(args, 0, name)?;
            let candidates: Vec<Value> = match &target {
                Value::Tuple(items) => items.as_ref().clone(),
                Value::List(items) => items.borrow().clone(),
                other => vec![other.clone()],
            };
            // The optional start/end bounds restrict the compared slice, so
            // `"abc".endswith("b", 0, 2)` is true.
            let (lo, hi) = char_bounds(s, args.get(1), args.get(2))?;
            let window: String = s.chars().skip(lo).take(hi - lo).collect();
            for candidate in candidates {
                let needle = want_str(&candidate, "prefix/suffix")?;
                let ok = if name == "startswith" {
                    window.starts_with(&*needle)
                } else {
                    window.ends_with(&*needle)
                };
                if ok {
                    return Ok(Value::Bool(true));
                }
            }
            Ok(Value::Bool(false))
        }
        "find" | "rfind" | "index" | "rindex" => {
            let needle = want_str(&arg(args, 0, name)?, "substring")?;
            // CPython's optional start/end bounds count characters, not bytes,
            // and are clamped like a slice. They only bound the search window;
            // the reported index stays relative to the whole string.
            let (lo, hi) = char_bounds(s, args.get(1), args.get(2))?;
            let window: String = s.chars().skip(lo).take(hi - lo).collect();
            let found = if name.starts_with('r') {
                window.rfind(&*needle)
            } else {
                window.find(&*needle)
            };
            match found {
                Some(offset) => Ok(Value::Int((lo + offset) as i64)),
                None => {
                    // `index` and `rindex` raise, `find` and `rfind` return -1.
                    if name.ends_with("index") {
                        Err(NyxError::value_error("substring not found"))
                    } else {
                        Ok(Value::Int(-1))
                    }
                }
            }
        }
        "count" => {
            let needle = want_str(&arg(args, 0, name)?, "substring")?;
            let (lo, hi) = char_bounds(s, args.get(1), args.get(2))?;
            let window: String = s.chars().skip(lo).take(hi - lo).collect();
            let n = if needle.is_empty() {
                window.chars().count() + 1
            } else {
                window.matches(&*needle).count()
            };
            Ok(Value::Int(n as i64))
        }
        "capitalize" => {
            let mut out = String::new();
            for (i, c) in s.chars().enumerate() {
                if i == 0 {
                    out.extend(c.to_uppercase());
                } else {
                    out.extend(c.to_lowercase());
                }
            }
            Ok(Value::str(&out))
        }
        "title" => {
            let mut out = String::new();
            let mut start = true;
            for c in s.chars() {
                if c.is_alphanumeric() {
                    if start {
                        out.extend(c.to_uppercase());
                    } else {
                        out.extend(c.to_lowercase());
                    }
                    start = false;
                } else {
                    out.push(c);
                    start = true;
                }
            }
            Ok(Value::str(&out))
        }
        "isdigit" => Ok(Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))),
        "isalpha" => Ok(Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_alphabetic()))),
        "isalnum" => Ok(Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_alphanumeric()))),
        "isspace" => Ok(Value::Bool(!s.is_empty() && s.chars().all(|c| c.is_whitespace()))),
        "zfill" => {
            let width = as_int(&arg(args, 0, name)?)?;
            let len = s.chars().count() as i64;
            if len >= width {
                return Ok(Value::str(s));
            }
            let pad = (width - len) as usize;
            let (sign, body) = match s.chars().next() {
                Some(c) if c == '+' || c == '-' => {
                    (c.to_string(), s[1..].to_string())
                }
                _ => (String::new(), s.to_string()),
            };
            Ok(Value::str(&format!(
                "{}{}{}",
                sign,
                "0".repeat(pad),
                body
            )))
        }
        "center" | "ljust" | "rjust" => {
            let width = as_int(&arg(args, 0, name)?)?;
            let fill = match args.get(1) {
                None => ' ',
                Some(v) => {
                    let f = want_str(v, "fill character")?;
                    let mut chars = f.chars();
                    match (chars.next(), chars.next()) {
                        (Some(c), None) => c,
                        _ => {
                            return Err(NyxError::type_error(
                                "The fill character must be exactly one character long",
                            ))
                        }
                    }
                }
            };
            let len = s.chars().count() as i64;
            if len >= width {
                return Ok(Value::str(s));
            }
            let pad = (width - len) as usize;
            let (left, right) = match name {
                "ljust" => (0, pad),
                "rjust" => (pad, 0),
                _ => (pad / 2, pad - pad / 2),
            };
            let out = format!(
                "{}{}{}",
                fill.to_string().repeat(left),
                s,
                fill.to_string().repeat(right)
            );
            Ok(Value::str(&out))
        }
        "expandtabs" => {
            let size = match args.first() {
                None => 8usize,
                Some(v) => as_int(v)?.max(0) as usize,
            };
            let mut out = String::new();
            let mut col = 0usize;
            for c in s.chars() {
                match c {
                    '\t' => {
                        if size > 0 {
                            let next = (col / size + 1) * size;
                            out.push_str(&" ".repeat(next - col));
                            col = next;
                        }
                    }
                    '\n' | '\r' => {
                        out.push(c);
                        col = 0;
                    }
                    c => {
                        out.push(c);
                        col += 1;
                    }
                }
            }
            Ok(Value::str(&out))
        }
        "partition" | "rpartition" => {
            let sep = want_str(&arg(args, 0, name)?, "separator")?;
            if sep.is_empty() {
                return Err(NyxError::value_error("empty separator"));
            }
            let found = if name == "rpartition" {
                s.rfind(&*sep)
            } else {
                s.find(&*sep)
            };
            let parts = match found {
                Some(at) => vec![
                    Value::str(&s[..at]),
                    Value::str(&*sep),
                    Value::str(&s[at + sep.len()..]),
                ],
                None if name == "rpartition" => {
                    vec![Value::str(""), Value::str(""), Value::str(s)]
                }
                None => vec![Value::str(s), Value::str(""), Value::str("")],
            };
            Ok(Value::tuple(parts))
        }
        "removeprefix" | "removesuffix" => {
            let affix = want_str(&arg(args, 0, name)?, "prefix/suffix")?;
            let stripped = if name == "removeprefix" {
                s.strip_prefix(&*affix).unwrap_or(s)
            } else {
                s.strip_suffix(&*affix).unwrap_or(s)
            };
            Ok(Value::str(stripped))
        }
        "splitlines" => {
            let keepends = args.first().map(|v| v.is_truthy()).unwrap_or(false);
            let mut lines = Vec::new();
            let mut current = String::new();
            let mut chars = s.chars().peekable();
            while let Some(c) = chars.next() {
                match c {
                    '\n' | '\r' => {
                        if c == '\r' && chars.peek() == Some(&'\n') {
                            chars.next();
                            if keepends {
                                current.push('\r');
                                current.push('\n');
                            }
                        } else if keepends {
                            current.push(c);
                        }
                        lines.push(Value::str(&current));
                        current.clear();
                    }
                    c => current.push(c),
                }
            }
            if !current.is_empty() {
                lines.push(Value::str(&current));
            }
            Ok(Value::list(lines))
        }
        "swapcase" => {
            let mut out = String::new();
            for c in s.chars() {
                if c.is_lowercase() {
                    out.extend(c.to_uppercase());
                } else if c.is_uppercase() {
                    out.extend(c.to_lowercase());
                } else {
                    out.push(c);
                }
            }
            Ok(Value::str(&out))
        }
        "isupper" | "islower" => {
            let has_case = s.chars().any(|c| c.is_lowercase() || c.is_uppercase());
            let ok = match name {
                "isupper" => s.chars().any(|c| c.is_uppercase()) && !s.chars().any(|c| c.is_lowercase()),
                _ => s.chars().any(|c| c.is_lowercase()) && !s.chars().any(|c| c.is_uppercase()),
            };
            Ok(Value::Bool(has_case && ok))
        }
        "istitle" => {
            let mut saw_cased = false;
            let mut after_cased = false;
            let mut ok = true;
            for c in s.chars() {
                if c.is_uppercase() {
                    if after_cased {
                        ok = false;
                    }
                    saw_cased = true;
                    after_cased = true;
                } else if c.is_lowercase() {
                    if !after_cased {
                        ok = false;
                    }
                    saw_cased = true;
                    after_cased = true;
                } else {
                    after_cased = false;
                }
            }
            Ok(Value::Bool(ok && saw_cased))
        }
        "format" => {
            // Replacement fields: `{}`, `{0}`, with an optional conversion
            // (`!r`/`!s`) and format spec (`{:.2f}`, `{:>5}`). `{{` and `}}`
            // stand for literal braces.
            let chars: Vec<char> = s.chars().collect();
            let mut out = String::new();
            let mut i = 0usize;
            let mut next_auto = 0usize;
            while i < chars.len() {
                match chars[i] {
                    '{' if chars.get(i + 1) == Some(&'{') => {
                        out.push('{');
                        i += 2;
                    }
                    '}' if chars.get(i + 1) == Some(&'}') => {
                        out.push('}');
                        i += 2;
                    }
                    '{' => {
                        let Some(rel) = chars[i..].iter().position(|c| *c == '}') else {
                            return Err(NyxError::value_error(
                                "expected '}' before end of string",
                            ));
                        };
                        let close = i + rel;
                        let field: String = chars[i + 1..close].iter().collect();
                        let (head, spec) = match field.split_once(':') {
                            Some((h, sp)) => (h, Some(sp.to_string())),
                            None => (field.as_str(), None),
                        };
                        let (head, conversion) = match head.split_once('!') {
                            Some((h, c)) => (h, Some(c.to_string())),
                            None => (head, None),
                        };
                        let value = if head.is_empty() {
                            let v = arg(args, next_auto, name)?.clone();
                            next_auto += 1;
                            v
                        } else if let Ok(idx) = head.trim().parse::<usize>() {
                            arg(args, idx, name)?.clone()
                        } else {
                            return Err(NyxError::value_error(format!(
                                "unsupported replacement field '{}'",
                                field
                            )));
                        };
                        let value = match conversion.as_deref() {
                            Some("r") => Value::str(&repr_value(interp, &value)?),
                            Some("s") => Value::str(&value.to_display()),
                            None => value,
                            Some(other) => {
                                return Err(NyxError::value_error(format!(
                                    "unknown conversion specifier '{}'",
                                    other
                                )))
                            }
                        };
                        match spec {
                            Some(sp) if !sp.is_empty() => {
                                out.push_str(&format_with_spec(&value, &sp)?)
                            }
                            _ => out.push_str(&value.to_display()),
                        }
                        i = close + 1;
                    }
                    other => {
                        out.push(other);
                        i += 1;
                    }
                }
            }
            Ok(Value::str(&out))
        }
        _ => Err(NyxError::attribute_error(format!(
            "'str' object has no attribute '{}'",
            name
        ))),
    }
}
fn list_method(
    items: &Rc<RefCell<Vec<Value>>>,
    name: &str,
    args: &[Value],
    kw: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    match name {
        "append" => {
            let v = arg(args, 0, name)?;
            items.borrow_mut().push(v);
            Ok(Value::None)
        }
        "extend" => {
            let more = interp.iter_values(&arg(args, 0, name)?)?;
            items.borrow_mut().extend(more);
            Ok(Value::None)
        }
        "insert" => {
            let idx = as_int(&arg(args, 0, name)?)?;
            let v = arg(args, 1, name)?;
            let mut list = items.borrow_mut();
            let len = list.len() as i64;
            let at = if idx < 0 { (len + idx).max(0) } else { idx.min(len) };
            list.insert(at as usize, v);
            Ok(Value::None)
        }
        "pop" => {
            let mut list = items.borrow_mut();
            if list.is_empty() {
                return Err(NyxError::index_error("pop from empty list"));
            }
            let idx = match args.first() {
                None => list.len() as i64 - 1,
                Some(v) => as_int(v)?,
            };
            let len = list.len() as i64;
            let at = if idx < 0 { idx + len } else { idx };
            if at < 0 || at >= len {
                return Err(NyxError::index_error("pop index out of range"));
            }
            Ok(list.remove(at as usize))
        }
        "remove" => {
            let v = arg(args, 0, name)?;
            let mut list = items.borrow_mut();
            match list.iter().position(|x| x.eq_value(&v)) {
                Some(i) => {
                    list.remove(i);
                    Ok(Value::None)
                }
                None => Err(NyxError::value_error("list.remove(x): x not in list")),
            }
        }
        "clear" => {
            items.borrow_mut().clear();
            Ok(Value::None)
        }
        "index" => {
            let v = arg(args, 0, name)?;
            match items.borrow().iter().position(|x| x.eq_value(&v)) {
                Some(i) => Ok(Value::Int(i as i64)),
                None => Err(NyxError::value_error(format!(
                    "{} is not in list",
                    repr_value(interp, &v)?
                ))),
            }
        }
        "count" => {
            let v = arg(args, 0, name)?;
            Ok(Value::Int(
                items.borrow().iter().filter(|x| x.eq_value(&v)).count() as i64,
            ))
        }
        "reverse" => {
            items.borrow_mut().reverse();
            Ok(Value::None)
        }
        "copy" => Ok(Value::list(items.borrow().clone())),
        "sort" => {
            let reverse = matches!(kw.iter().find(|(n, _)| n == "reverse"), Some((_, v)) if v.is_truthy());
            let key = kw.iter().find(|(n, _)| n == "key").map(|(_, v)| v.clone());
            let snapshot = items.borrow().clone();
            let sorted = sort_with(&snapshot, &key, reverse, interp)?;
            *items.borrow_mut() = sorted;
            Ok(Value::None)
        }
        _ => Err(NyxError::attribute_error(format!(
            "'list' object has no attribute '{}'",
            name
        ))),
    }
}

/// Sort a slice of values, resolving a `key` callable for each element.
fn sort_with(
    snapshot: &[Value],
    key: &Option<Value>,
    reverse: bool,
    interp: &mut Interp,
) -> Result<Vec<Value>, NyxError> {
    let mut keyed: Vec<(Value, usize, Value)> = Vec::with_capacity(snapshot.len());
    for (i, item) in snapshot.iter().enumerate() {
        let k = match key {
            Some(f) if !matches!(f, Value::None) => {
                interp.call_value(f, vec![item.clone()], Vec::new())?
            }
            _ => item.clone(),
        };
        keyed.push((k, i, item.clone()));
    }
    keyed.sort_by(|a, b| {
        let ord = cmp_values(&a.0, &b.0).unwrap_or(Ordering::Equal);
        let ord = if reverse { ord.reverse() } else { ord };
        ord.then(a.1.cmp(&b.1))
    });
    Ok(keyed.into_iter().map(|(_, _, v)| v).collect())
}

/// Sets are printed in insertion order; binary operators sort first so that
/// results do not depend on the order their operands happened to be built in.
fn stable_order(values: Vec<Value>) -> Vec<Value> {
    let mut out = values;
    out.sort_by(|a, b| cmp_values(a, b).unwrap_or(Ordering::Equal));
    out
}

fn dict_method(
    d: &Rc<RefCell<Dict>>,
    name: &str,
    args: &[Value],
    _kw: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    match name {
        "get" => {
            let k = arg(args, 0, name)?;
            match d.borrow().get(&k) {
                Some(v) => Ok(v),
                None => Ok(args.get(1).cloned().unwrap_or(Value::None)),
            }
        }
        "keys" => Ok(Value::list(
            d.borrow().entries.iter().map(|(k, _)| k.clone()).collect(),
        )),
        "values" => Ok(Value::list(
            d.borrow().entries.iter().map(|(_, v)| v.clone()).collect(),
        )),
        "items" => Ok(Value::list(
            d.borrow()
                .entries
                .iter()
                .map(|(k, v)| Value::tuple(vec![k.clone(), v.clone()]))
                .collect(),
        )),
        "popitem" => {
            // CPython 3.7+ pops the most recently inserted pair.
            let last = d.borrow_mut().entries.pop();
            match last {
                Some((k, v)) => Ok(Value::tuple(vec![k, v])),
                None => Err(NyxError::key_error_with(
                    Value::str("popitem(): dictionary is empty"),
                    "'popitem(): dictionary is empty'",
                )),
            }
        }
        "clear" => {
            d.borrow_mut().entries.clear();
            Ok(Value::None)
        }
        "copy" => {
            let mut out = Dict::new();
            for (k, v) in d.borrow().entries.iter() {
                out.insert(k.clone(), v.clone());
            }
            Ok(Value::Dict(Rc::new(RefCell::new(out))))
        }
        "update" => {
            let other = arg(args, 0, name)?;
            match other {
                Value::Dict(src) => {
                    let pairs: Vec<(Value, Value)> = src.borrow().entries.clone();
                    for (k, v) in pairs {
                        d.borrow_mut().insert_checked(k, v)?;
                    }
                }
                _ => {
                    let items = interp.iter_values(&other)?;
                    for item in items {
                        let pair = interp.iter_values(&item)?;
                        if pair.len() != 2 {
                            return Err(NyxError::value_error(
                                "dictionary update sequence element has length != 2",
                            ));
                        }
                        d.borrow_mut().insert(pair[0].clone(), pair[1].clone());
                    }
                }
            }
            Ok(Value::None)
        }
        "pop" => {
            let k = arg(args, 0, name)?;
            match d.borrow_mut().remove(&k) {
                Some(v) => Ok(v),
                None => match args.get(1) {
                    Some(default) => Ok(default.clone()),
                    None => Err(NyxError::key_error_with(
                        k.clone(),
                        repr_value(interp, &k)?,
                    )),
                },
            }
        }
        "setdefault" => {
            let k = arg(args, 0, name)?;
            let default = args.get(1).cloned().unwrap_or(Value::None);
            if let Some(v) = d.borrow().get(&k) {
                return Ok(v);
            }
            d.borrow_mut().insert_checked(k, default.clone())?;
            Ok(default)
        }
        _ => Err(NyxError::attribute_error(format!(
            "'dict' object has no attribute '{}'",
            name
        ))),
    }
}

fn set_method(
    items: &Rc<RefCell<Vec<Value>>>,
    name: &str,
    args: &[Value],
    _kw: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    match name {
        "add" => {
            let v = arg(args, 0, name)?;
            let mut set = items.borrow_mut();
            if !set.iter().any(|x| x.eq_value(&v)) {
                set.push(v);
            }
            Ok(Value::None)
        }
        "discard" | "remove" => {
            let v = arg(args, 0, name)?;
            let mut set = items.borrow_mut();
            match set.iter().position(|x| x.eq_value(&v)) {
                Some(i) => {
                    set.remove(i);
                    Ok(Value::None)
                }
                None => {
                    if name == "remove" {
                        Err(NyxError::key_error_with(
                            v.clone(),
                            repr_value(interp, &v)?,
                        ))
                    } else {
                        Ok(Value::None)
                    }
                }
            }
        }
        "clear" => {
            items.borrow_mut().clear();
            Ok(Value::None)
        }
        "copy" => Ok(Value::set(items.borrow().clone())),
        "union" | "intersection" | "difference" | "symmetric_difference" | "intersection_update" | "difference_update" | "symmetric_difference_update" => {
            let mut out = items.borrow().clone();
            for a in args {
                let other = interp.iter_values(a)?;
                match name {
                    "union" => {
                        for v in other {
                            if !out.iter().any(|x| x.eq_value(&v)) {
                                out.push(v);
                            }
                        }
                    }
                    "intersection" | "intersection_update" => {
                        out.retain(|x| other.iter().any(|y| y.eq_value(x)));
                    }
                    "symmetric_difference" | "symmetric_difference_update" => {
                        let keep = out.iter().filter(|x| !other.iter().any(|y| y.eq_value(x))).cloned();
                        let mut merged: Vec<Value> = keep.collect();
                        for v in other.iter() {
                            if !out.iter().any(|x| x.eq_value(v)) {
                                merged.push(v.clone());
                            }
                        }
                        out = merged;
                    }
                    _ => {
                        out.retain(|x| !other.iter().any(|y| y.eq_value(x)));
                    }
                }
            }
            if name.ends_with("_update") {
                *items.borrow_mut() = out;
                return Ok(Value::None);
            }
            Ok(Value::set(stable_order(out)))
        }
        "issubset" | "issuperset" => {
            let other = interp.iter_values(&arg(args, 0, name)?)?;
            let mine = items.borrow();
            let ok = if name == "issubset" {
                mine.iter().all(|x| other.iter().any(|y| y.eq_value(x)))
            } else {
                other.iter().all(|x| mine.iter().any(|y| y.eq_value(x)))
            };
            Ok(Value::Bool(ok))
        }
        "update" => {
            let other = interp.iter_values(&arg(args, 0, name)?)?;
            let mut set = items.borrow_mut();
            for v in other {
                if !set.iter().any(|x| x.eq_value(&v)) {
                    set.push(v);
                }
            }
            Ok(Value::None)
        }
        _ => Err(NyxError::attribute_error(format!(
            "'set' object has no attribute '{}'",
            name
        ))),
    }
}

fn tuple_method(
    items: &Rc<Vec<Value>>,
    name: &str,
    args: &[Value],
    _kw: &[(String, Value)],
    _interp: &mut Interp,
) -> Result<Value, NyxError> {
    match name {
        "count" => {
            let v = arg(args, 0, name)?;
            Ok(Value::Int(items.iter().filter(|x| x.eq_value(&v)).count() as i64))
        }
        "index" => {
            let v = arg(args, 0, name)?;
            match items.iter().position(|x| x.eq_value(&v)) {
                Some(i) => Ok(Value::Int(i as i64)),
                None => Err(NyxError::value_error("tuple.index(x): x not in tuple")),
            }
        }
        _ => Err(NyxError::attribute_error(format!(
            "'tuple' object has no attribute '{}'",
            name
        ))),
    }
}
/// Renders a value the way `repr()` would, calling a class's `__repr__` when it
/// has one.
///
/// `Value::repr` is a pure formatter and cannot run Nyxo code, so containers
/// would print `<Point object>` for their elements. Any user-visible rendering
/// (top-level `print`, `repr()`, `!r`, `str.join`, error messages) goes through
/// this function instead.
pub fn repr_value(interp: &mut Interp, v: &Value) -> Result<String, NyxError> {
    match v {
        Value::Instance(inst) => {
            let inst_ref = inst.borrow();
            // An exception instance built straight from a built-in class has
            // `repr` `Name(args)` and `str` equal to the message.
            let builtin_exception = inst_ref.class.name != "object"
                && crate::value::BUILTIN_EXCEPTIONS.contains(&inst_ref.class.name.as_str());
            if builtin_exception {
                let args: Vec<String> = match inst_ref.attrs.get("args") {
                    Some(Value::Tuple(items)) => {
                        let items = items.as_ref().clone();
                        let mut out = Vec::with_capacity(items.len());
                        for item in &items {
                            out.push(repr_value(interp, item)?);
                        }
                        out
                    }
                    Some(other) => vec![repr_value(interp, other)?],
                    None => Vec::new(),
                };
                return Ok(format!("{}({})", inst_ref.class.name, args.join(", ")));
            }
            if inst_ref.inherits_exception() {
                return Ok(inst_ref.exception_message());
            }
            drop(inst_ref);
            if let Ok(method) = interp.get_attr(v, "__repr__") {
                let out = interp.call_value(&method, Vec::new(), Vec::new())?;
                return Ok(out.to_display());
            }
            Ok(v.repr())
        }
        Value::List(items) => {
            let snapshot = items.borrow().clone();
            let mut parts = Vec::with_capacity(snapshot.len());
            for item in &snapshot {
                parts.push(repr_value(interp, item)?);
            }
            Ok(format!("[{}]", parts.join(", ")))
        }
        Value::Tuple(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items.iter() {
                parts.push(repr_value(interp, item)?);
            }
            if items.len() == 1 {
                Ok(format!("({},)", parts[0]))
            } else {
                Ok(format!("({})", parts.join(", ")))
            }
        }
        Value::Dict(d) => {
            let snapshot: Vec<(Value, Value)> = d.borrow().entries.clone();
            let mut parts = Vec::with_capacity(snapshot.len());
            for (k, val) in &snapshot {
                parts.push(format!("{}: {}", repr_value(interp, k)?, repr_value(interp, val)?));
            }
            Ok(format!("{{{}}}", parts.join(", ")))
        }
        Value::Set(s) => {
            let snapshot = s.borrow().clone();
            if snapshot.is_empty() {
                return Ok("set()".to_string());
            }
            let mut parts = Vec::with_capacity(snapshot.len());
            for item in &snapshot {
                parts.push(repr_value(interp, item)?);
            }
            Ok(format!("{{{}}}", parts.join(", ")))
        }
        _ => Ok(v.repr()),
    }
}

/// Renders a value the way `print` and `str()` do.
///
/// `print(x)` calls `str(x)`: a user `__str__` wins for instances, and
/// containers are rendered through `repr_value` so their elements use their
/// own `__repr__`. Built-in exceptions print their message.
pub fn print_str(interp: &mut Interp, v: &Value) -> Result<String, NyxError> {
    match v {
        Value::Instance(_) => {
            if let Ok(method) = interp.get_attr(v, "__str__") {
                let out = interp.call_value(&method, Vec::new(), Vec::new())?;
                return Ok(out.to_display());
            }
            if let Value::Instance(inst) = v {
                let inst_ref = inst.borrow();
                if inst_ref.inherits_exception() {
                    return Ok(inst_ref.exception_message());
                }
            }
            repr_value(interp, v)
        }
        Value::List(_) | Value::Tuple(_) | Value::Dict(_) | Value::Set(_) => repr_value(interp, v),
        other => Ok(other.to_display()),
    }
}

/// CPython's exponent spelling and other pure formatting helpers follow.
/// (`1.234500e+03`), while Rust's formatter writes `1.234500e3`.
fn normalize_exponent(text: String) -> String {
    let Some(pos) = text.find(['e', 'E']) else {
        return text;
    };
    let (mantissa, exp) = text.split_at(pos);
    let marker = &exp[..1];
    let digits = &exp[1..];
    let (sign, digits) = match digits.strip_prefix('-') {
        Some(d) => ("-", d),
        None => ("+", digits.strip_prefix('+').unwrap_or(digits)),
    };
    format!("{}{}{}{:0>2}", mantissa, marker, sign, digits)
}

pub fn format_with_spec(v: &Value, spec: &str) -> Result<String, NyxError> {
    if spec.is_empty() {
        return Ok(v.to_display());
    }
    let chars: Vec<char> = spec.chars().collect();
    let mut i = 0usize;
    let mut fill = ' ';
    let mut align = '\0';
    let is_align = |c: char| c == '<' || c == '>' || c == '^' || c == '=';
    if chars.len() >= 2 && is_align(chars[1]) {
        fill = chars[0];
        align = chars[1];
        i = 2;
    } else if !chars.is_empty() && is_align(chars[0]) {
        align = chars[0];
        i = 1;
    }
    let mut sign = '\0';
    if i < chars.len() && (chars[i] == '+' || chars[i] == '-' || chars[i] == ' ') {
        sign = chars[i];
        i += 1;
    }
    let mut alternate = false;
    if i < chars.len() && chars[i] == '#' {
        alternate = true;
        i += 1;
    }
    let mut zero_pad = false;
    if i < chars.len() && chars[i] == '0' {
        zero_pad = true;
        i += 1;
    }
    let mut width = 0usize;
    while i < chars.len() && chars[i].is_ascii_digit() {
        width = width * 10 + (chars[i] as u8 - b'0') as usize;
        i += 1;
    }
    let mut grouping: Option<char> = None;
    if i < chars.len() && (chars[i] == ',' || chars[i] == '_') {
        grouping = Some(chars[i]);
        i += 1;
    }
    let mut precision: Option<usize> = None;
    if i < chars.len() && chars[i] == '.' {
        i += 1;
        let mut p = 0usize;
        while i < chars.len() && chars[i].is_ascii_digit() {
            p = p * 10 + (chars[i] as u8 - b'0') as usize;
            i += 1;
        }
        precision = Some(p);
    }
    let ty = if i < chars.len() { chars[i] } else { '\0' };
    if i + 1 < chars.len() {
        return Err(NyxError::value_error(format!(
            "invalid format specifier '{}'",
            spec
        )));
    }
    let numeric = matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_));
    let mut body = String::new();
    match ty {
        'd' | '\0' if numeric && (ty == 'd' || !matches!(v, Value::Float(_))) => {
            let n = as_int(v)?;
            let mut digits = n.unsigned_abs().to_string();
            if let Some(separator) = grouping {
                digits = group_digits(&digits, separator);
            }
            body.push_str(&format_int(n, &digits, sign, alternate, ty));
        }
        'b' | 'o' | 'x' | 'X' => {
            let n = as_int(v)?;
            let digits = match ty {
                'b' => format!("{:b}", n.unsigned_abs()),
                'o' => format!("{:o}", n.unsigned_abs()),
                'x' => format!("{:x}", n.unsigned_abs()),
                _ => format!("{:X}", n.unsigned_abs()),
            };
            let prefix = if alternate {
                match ty {
                    'b' => "0b",
                    'o' => "0o",
                    _ => "0x",
                }
            } else {
                ""
            };
            let neg = n < 0;
            body.push_str(if neg { "-" } else { "" });
            body.push_str(prefix);
            body.push_str(&digits);
        }
        'f' | 'F' | 'e' | 'E' | 'g' | 'G' | '%' => {
            let mut x = as_float(v)?;
            let p = precision.unwrap_or(6);
            if ty == '%' {
                x *= 100.0;
            }
            let raw = match ty {
                'e' => normalize_exponent(format!("{:.*e}", p, x)),
                'E' => normalize_exponent(format!("{:.*E}", p, x)),
                'g' | 'G' => format!("{:.*}", p.max(1), x),
                _ => format!("{:.*}", p, x),
            };
            let mut text = raw;
            if ty == '%' {
                text.push('%');
            }
            if sign == '+' && !text.starts_with('-') {
                text.insert(0, '+');
            } else if sign == ' ' && !text.starts_with('-') {
                text.insert(0, ' ');
            }
            body = text;
        }
        's' | '\0' => {
            let mut text = v.to_display();
            if let Some(p) = precision {
                text = text.chars().take(p).collect();
            }
            body = text;
        }
        other => {
            return Err(NyxError::value_error(format!(
                "unknown format code '{}' for object of type '{}'",
                other,
                v.type_name()
            )))
        }
    }
    if width <= body.chars().count() {
        return Ok(body);
    }
    let pad = width - body.chars().count();
    let effective_align = if align == '\0' {
        if numeric {
            '>'
        } else {
            '<'
        }
    } else {
        align
    };
    let pad_char = if zero_pad && align == '\0' { '0' } else { fill };
    let out = match effective_align {
        '<' => format!("{}{}", body, pad_char.to_string().repeat(pad)),
        '^' => {
            let left = pad / 2;
            let right = pad - left;
            format!(
                "{}{}{}",
                pad_char.to_string().repeat(left),
                body,
                pad_char.to_string().repeat(right)
            )
        }
        '=' => {
            let (sign_part, rest) = match body.chars().next() {
                Some(c) if c == '-' || c == '+' || c == ' ' => {
                    (c.to_string(), body[1..].to_string())
                }
                _ => (String::new(), body.clone()),
            };
            format!(
                "{}{}{}",
                sign_part,
                pad_char.to_string().repeat(pad),
                rest
            )
        }
        _ => {
            if zero_pad && numeric {
                let (sign_part, rest) = match body.chars().next() {
                    Some(c) if c == '-' || c == '+' || c == ' ' => {
                        (c.to_string(), body[1..].to_string())
                    }
                    _ => (String::new(), body.clone()),
                };
                format!(
                    "{}{}{}",
                    sign_part,
                    pad_char.to_string().repeat(pad),
                    rest
                )
            } else {
                format!("{}{}", pad_char.to_string().repeat(pad), body)
            }
        }
    };
    Ok(out)
}

fn format_int(n: i64, digits: &str, sign: char, alternate: bool, ty: char) -> String {
    let mut out = String::new();
    if n < 0 {
        out.push('-');
    } else if sign == '+' {
        out.push('+');
    } else if sign == ' ' {
        out.push(' ');
    }
    if alternate && ty == 'd' {
        out.push_str("");
    }
    out.push_str(digits);
    out
}

/// `isinstance()` accepts a type, a type name (this build binds built-in types
/// to names), or a tuple/list of either.
fn is_instance_of(value: &Value, spec: &Value) -> Result<bool, NyxError> {
    // Built-in type names are bound to built-in functions in this build, so a
    // `Value::Builtin` second argument is read as the name it carries.
    let builtin_name = match spec {
        Value::Str(name) => Some(name.to_string()),
        Value::Builtin(b) => Some(b.name.to_string()),
        _ => None,
    };
    if let Some(typename) = builtin_name {
        if typename == "object" {
            return Ok(true);
        }
        let matched = match typename.as_str() {
            // Exception classes are bound to built-in names, so a user
            // exception instance must be checked against its own hierarchy.
            name if crate::value::BUILTIN_EXCEPTIONS.contains(&name) => match value {
                Value::Instance(inst) => {
                    let class = Rc::clone(&inst.borrow().class);
                    name == "Exception" || name == "BaseException"
                        || class.name == name
                        || crate::interp::class_is_subclass(&class, &crate::interp::builtin_exception_class(name))
                }
                _ => false,
            },
            // `bool` is a subclass of `int` in Python, so True counts as 1.
            "int" => matches!(value, Value::Int(_) | Value::Bool(_)),
            "str" => matches!(value, Value::Str(_)),
            "float" => matches!(value, Value::Float(_)),
            "bool" => matches!(value, Value::Bool(_)),
            "list" => matches!(value, Value::List(_)),
            "tuple" => matches!(value, Value::Tuple(_)),
            "dict" => matches!(value, Value::Dict(_)),
            "set" => matches!(value, Value::Set(_)),
            other => value.type_name() == other,
        };
        return Ok(matched);
    }
    match spec {
        Value::Class(class) => match value {
            Value::Instance(inst) => {
                let own = Rc::clone(&inst.borrow().class);
                Ok(crate::interp::class_is_subclass(&own, class))
            }
            _ => Ok(false),
        },
        Value::Tuple(items) => {
            for item in items.iter() {
                if is_instance_of(value, item)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Value::List(items) => {
            for item in items.borrow().iter() {
                if is_instance_of(value, item)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        other => Err(NyxError::type_error(format!(
            "isinstance() arg 2 must be a type, a tuple of types, or a type name, not '{}'",
            other.type_name()
        ))),
    }
}

fn group_digits(digits: &str, separator: char) -> String {
    let mut out = String::new();
    let len = digits.len();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(separator);
        }
        out.push(c);
    }
    out
}

pub fn import_module(name: &str, interp: &mut Interp) -> Result<Value, NyxError> {
    let mut d = Dict::new();
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    match name {
        "math" => {
            d.insert(Value::str("pi"), Value::Float(std::f64::consts::PI));
            d.insert(Value::str("e"), Value::Float(std::f64::consts::E));
            d.insert(Value::str("tau"), Value::Float(std::f64::consts::TAU));
            d.insert(Value::str("inf"), Value::Float(f64::INFINITY));
            d.insert(Value::str("nan"), Value::Float(f64::NAN));
            for f in [
                "sqrt", "floor", "ceil", "fabs", "log", "log2", "log10", "sin",
                "cos", "tan", "trunc", "exp", "degrees", "radians", "isnan", "isinf",
                "isfinite", "pow", "gcd", "factorial", "hypot",
            ] {
                d.insert(
                    Value::str(f),
                    Value::Builtin(Rc::new(Builtin {
                        name: Box::leak(format!("math.{}", f).into_boxed_str()),
                    })),
                );
            }
        }
        "sys" => {
            d.insert(Value::str("version"), Value::str("0.1.0 (nyxo bootstrap)"));
            d.insert(
                Value::str("platform"),
                Value::str(if cfg!(windows) { "windows" } else { "linux" }),
            );
            d.insert(Value::str("maxsize"), Value::Int(i64::MAX));
            d.insert(Value::str("exit"), builtin("sys_exit"));
            d.insert(Value::str("argv"), Value::list(Vec::new()));
        }
        "time" => {
            d.insert(Value::str("time"), builtin("time_time"));
            d.insert(Value::str("perf_counter"), builtin("time_counter"));
            d.insert(Value::str("sleep"), builtin("time_sleep"));
        }
        "random" => {
            d.insert(Value::str("random"), builtin("random_random"));
            d.insert(Value::str("randint"), builtin("random_randint"));
            d.insert(Value::str("choice"), builtin("random_choice"));
            d.insert(Value::str("shuffle"), builtin("random_shuffle"));
        }
        other => {
            return Err(NyxError::new(
                "ImportError",
                format!("no module named '{}'", other),
            ))
        }
    }
    let _ = interp;
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}
fn special_builtin(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    if let Some(f) = name.strip_prefix("math.") {
        return Some(math_builtin(f, args));
    }
    match name {
        "sys_exit" => Some(Err(NyxError::new(
            "SystemExit",
            match args.first() {
                Some(v) => v.to_display(),
                None => "0".to_string(),
            },
        ))),
        "time_time" => Some(Ok(Value::Float(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0),
        ))),
        "time_counter" => Some(Ok(Value::Float(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0),
        ))),
        "time_sleep" => {
            let secs = match args.first() {
                Some(v) => as_float(v).ok()?,
                None => 0.0,
            };
            if secs > 0.0 {
                std::thread::sleep(std::time::Duration::from_secs_f64(secs));
            }
            Some(Ok(Value::None))
        }
        "random_random" => Some(Ok(Value::Float(next_random() as f64 / (u64::MAX as f64)))),
        "random_randint" => {
            let a = as_int(args.first()?).ok()?;
            let b = as_int(args.get(1)?).ok()?;
            if b < a {
                return Some(Err(NyxError::value_error("empty range for randint()")));
            }
            let span = (b - a) as u64 + 1;
            Some(Ok(Value::Int(a + (next_random() % span) as i64)))
        }
        "random_choice" => {
            let items = interp.iter_values(args.first()?).ok()?;
            if items.is_empty() {
                return Some(Err(NyxError::new(
                    "IndexError",
                    "cannot choose from an empty sequence",
                )));
            }
            let i = (next_random() % items.len() as u64) as usize;
            Some(Ok(items[i].clone()))
        }
        "random_shuffle" => {
            let items = match args.first()? {
                Value::List(items) => Rc::clone(items),
                _ => return Some(Err(NyxError::type_error("shuffle() expects a list"))),
            };
            let mut v = items.borrow_mut();
            for i in (1..v.len()).rev() {
                let j = (next_random() % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
            Some(Ok(Value::None))
        }
        _ => None,
    }
}

fn next_random() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    static STATE: AtomicU64 = AtomicU64::new(0);
    let mut x = STATE.load(AtomicOrdering::Relaxed);
    if x == 0 {
        x = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E3779B97F4A7C15)
            | 1;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    STATE.store(x, AtomicOrdering::Relaxed);
    x
}

/// `int(text, base)`, including base 0 prefix detection and underscore grouping.
fn parse_int_text(s: &str, requested_base: i64) -> Option<i64> {
    let mut t = s.trim();
    let mut negative = false;
    if let Some(rest) = t.strip_prefix('-') {
        negative = true;
        t = rest;
    } else if let Some(rest) = t.strip_prefix('+') {
        t = rest;
    }
    let mut base = requested_base;
    let lower = t.to_ascii_lowercase();
    if requested_base == 0 {
        if lower.starts_with("0x") {
            base = 16;
            t = &t[2..];
        } else if lower.starts_with("0o") {
            base = 8;
            t = &t[2..];
        } else if lower.starts_with("0b") {
            base = 2;
            t = &t[2..];
        } else {
            base = 10;
        }
    } else if requested_base == 16 && lower.starts_with("0x") {
        t = &t[2..];
    } else if requested_base == 8 && lower.starts_with("0o") {
        t = &t[2..];
    } else if requested_base == 2 && lower.starts_with("0b") {
        t = &t[2..];
    }
    if base < 2 || base > 36 {
        return None;
    }
    let digits: String = t.chars().filter(|c| *c != '_').collect();
    if digits.is_empty() {
        return None;
    }
    let magnitude = i64::from_str_radix(&digits, base as u32).ok()?;
    Some(if negative { -magnitude } else { magnitude })
}
/// Round to the nearest integer, ties to even (CPython's `round`).
fn round_half_even(v: f64) -> i64 {
    if !v.is_finite() {
        return 0;
    }
    let floor = v.floor();
    let diff = v - floor;
    let rounded = if diff < 0.5 {
        floor
    } else if diff > 0.5 {
        floor + 1.0
    } else if (floor / 2.0).fract() == 0.0 {
        floor
    } else {
        floor + 1.0
    };
    rounded as i64
}

/// `round(x, ndigits)`: the correctly rounded double nearest to x
/// rounded to `ndigits` decimal places (ties to even), which is what
/// CPython's `_Py_dg_dtoa`-based `round` produces. Each candidate is
/// generated as exact decimal text, so 2.675 must move up to 2.68.
fn round_digits(v: f64, ndigits: i64) -> Result<f64, NyxError> {
    if !v.is_finite() || !(-320..=320).contains(&ndigits) {
        return Ok(v);
    }
    let negative = v.is_sign_negative() && v != 0.0;
    // Rust prints the exact binary value padded to the requested precision,
    // which is what David Gay's dtoa gives CPython: round(2.675, 2) is 2.67
    // because the double is 2.6749999999999998..., while round(0.125, 2) is
    // a genuine tie and keeps the even neighbour 0.12.
    let text = format!("{:.400}", v.abs());
    let int_len = text.find('.').map(|i| i as i64).unwrap_or(text.len() as i64);
    let digits: Vec<u8> = text.bytes().filter(|c| c.is_ascii_digit()).collect();
    // Keep `int_len + ndigits` digits counting from the decimal point.
    let places = int_len + ndigits;
    let mut kept: Vec<u8> = Vec::new();
    for (i, digit) in digits.iter().enumerate() {
        if (i as i64) < places {
            kept.push(*digit);
        }
    }
    while (kept.len() as i64) < places {
        kept.push(b'0');
    }
    let cut = if places <= 0 { 0 } else { (places as usize).min(digits.len()) };
    let rest = &digits[cut..];
    let first = rest.first().copied();
    let remainder_greater_half = match first {
        None => false,
        Some(d) if d > b'5' => true,
        Some(d) if d < b'5' => false,
        Some(_) => rest[1..].iter().any(|d| *d != b'0'),
    };
    let tie_even = first == Some(b'5')
        && rest[1..].iter().all(|d| *d == b'0')
        && kept.last().map(|d| (d - b'0') % 2 == 0).unwrap_or(true);
    let round_up = remainder_greater_half || (first == Some(b'5') && !tie_even);
    if round_up {
        increment(&mut kept);
    }
    // A carry can lengthen the digit string; track where the point now sits.
    let point = int_len + (kept.len() as i64 - places);
    let digit_text = |s: &[u8]| -> String { s.iter().map(|d| *d as char).collect() };
    let mut out = String::new();
    if negative && kept.iter().any(|d| *d != b'0') {
        out.push('-');
    }
    if point > 0 {
        let split = (point as usize).min(kept.len());
        out.push_str(&digit_text(&kept[..split]));
        out.push_str(&"0".repeat((point as usize).saturating_sub(kept.len())));
        let frac = &kept[split.min(kept.len())..];
        if !frac.is_empty() {
            out.push('.');
            out.push_str(&digit_text(frac));
        }
    } else {
        out.push_str("0.");
        out.push_str(&"0".repeat((-point) as usize));
        out.push_str(&digit_text(&kept));
    }
    out.parse::<f64>()
        .map_err(|_| NyxError::value_error("round() produced an unrepresentable value"))
}
fn increment(digits: &mut Vec<u8>) {
    let mut i = digits.len();
    loop {
        if i == 0 {
            digits.insert(0, b'1');
            return;
        }
        i -= 1;
        if digits[i] == b'9' {
            digits[i] = b'0';
        } else {
            digits[i] += 1;
            return;
        }
    }
}

fn math_builtin(name: &str, args: &[Value]) -> Result<Value, NyxError> {
    let f = |i: usize| -> Result<f64, NyxError> {
        match args.get(i) {
            Some(v) => as_float(v),
            None => Err(arity_error(&format!("math.{}", name), i + 1, args.len())),
        }
    };
    match name {
        "sqrt" => Ok(Value::Float(f(0)?.sqrt())),
        "fabs" => Ok(Value::Float(f(0)?.abs())),
        "floor" => Ok(Value::Int(f(0)?.floor() as i64)),
        "ceil" => Ok(Value::Int(f(0)?.ceil() as i64)),
        "trunc" => Ok(Value::Int(f(0)?.trunc() as i64)),
        "log" => {
            let x = f(0)?;
            match args.get(1) {
                Some(base) => Ok(Value::Float(x.log(as_float(base)?))),
                None => Ok(Value::Float(x.ln())),
            }
        }
        "log2" => Ok(Value::Float(f(0)?.log2())),
        "log10" => Ok(Value::Float(f(0)?.log10())),
        "exp" => Ok(Value::Float(f(0)?.exp())),
        "sin" => Ok(Value::Float(f(0)?.sin())),
        "cos" => Ok(Value::Float(f(0)?.cos())),
        "tan" => Ok(Value::Float(f(0)?.tan())),
        "degrees" => Ok(Value::Float(f(0)?.to_degrees())),
        "radians" => Ok(Value::Float(f(0)?.to_radians())),
        "isnan" => Ok(Value::Bool(f(0)?.is_nan())),
        "isinf" => Ok(Value::Bool(f(0)?.is_infinite())),
        "isfinite" => Ok(Value::Bool(f(0)?.is_finite())),
        "pow" => Ok(Value::Float(f(0)?.powf(f(1)?))),
        "hypot" => Ok(Value::Float(f(0)?.hypot(f(1)?))),
        "gcd" => {
            let a = as_int(&args[0])?;
            let b = as_int(&args[1])?;
            Ok(Value::Int(gcd_i64(a, b)))
        }
        "factorial" => {
            let n = as_int(&args[0])?;
            if n < 0 {
                return Err(NyxError::value_error("factorial() not defined for negative values"));
            }
            let mut acc: i64 = 1;
            for i in 2..=n {
                acc = acc.checked_mul(i).ok_or_else(|| {
                    NyxError::new("OverflowError", "factorial() result too large")
                })?;
            }
            Ok(Value::Int(acc))
        }
        _ => Err(NyxError::attribute_error(format!(
            "module 'math' has no attribute '{}'",
            name
        ))),
    }
}

fn gcd_i64(a: i64, b: i64) -> i64 {
    let mut a = a.wrapping_abs();
    let mut b = b.wrapping_abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}
/// Exception classes are modelled as instances carrying their constructor args.
pub fn is_exception_class(name: &str) -> bool {
    crate::value::BUILTIN_EXCEPTIONS.contains(&name)
}
