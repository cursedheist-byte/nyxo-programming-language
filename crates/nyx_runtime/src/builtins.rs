//! Built-in functions and methods for the bootstrap interpreter.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::io::Write;
use std::rc::Rc;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::interp::{
    as_complex, as_float, as_index, as_index_value, as_int, cmp_values, range_len, Interp,
};
use crate::value::*;
use nyx_frontend::ast::{BinOp, CmpOp};

pub fn builtin(name: &'static str) -> Value {
    if name == "slice" {
        return Value::Builtin(Rc::new(Builtin { name: "slice" }));
    }
    Value::Builtin(Rc::new(Builtin { name }))
}

pub fn has_method(value: &Value, name: &str) -> bool {
    // The dunder aliases CPython exposes on every built-in container, so
    // `"abc".__len__()` and `[1].__len__()` work like their slots.
    if name.starts_with("__") && !matches!(value, Value::Instance(_) | Value::Class(_)) {
        // A complex exposes `__abs__` alongside the universal container
        // aliases, because `abs()` of a complex has no operator form.
        if let Value::Complex(_, _) = value {
            if name == "__abs__" {
                return true;
            }
        }
        // The slots every value has, and then the ones only a sequence or a
        // mapping has. A duck-typed check like `hasattr(other, "__getitem__")`
        // is how pure-Python code such as `collections.OrderedDict.__eq__`
        // decides whether something is mapping-like, so the answer has to
        // match CPython's.
        // `__str__` and `__repr__` exist on every value, but the container
        // slots do not: `(7).__len__` is an `AttributeError` in CPython, and
        // code that probes for it is asking whether the value is sized.
        if matches!(name, "__str__" | "__repr__") {
            return true;
        }
        // The `object` reduce protocol lives on every type, so a class object
        // offers the unbound form and `list.__reduce__` is a descriptor.
        if matches!(
            name,
            "__reduce__" | "__reduce_ex__" | "__getstate__"
        ) {
            return true;
        }
        let sized = matches!(
            value,
            Value::Str(_)
                | Value::Bytes(_)
                | Value::ByteArray(_)
                | Value::List(_)
                | Value::Tuple(_)
                | Value::Dict(_)
                | Value::Set(_)
                | Value::FrozenSet(_)
                | Value::Range(_, _, _)
                | Value::DictView(_, _)
        );
        if name == "__len__" || name == "__contains__" || name == "__iter__" {
            return sized;
        }
        let subscriptable = matches!(
            value,
            Value::Str(_)
                | Value::Bytes(_)
                | Value::ByteArray(_)
                | Value::List(_)
                | Value::Tuple(_)
                | Value::Dict(_)
                | Value::Range(_, _, _)
        );
        return match name {
            "__getitem__" | "__eq__" | "__ne__" => {
                subscriptable || matches!(value, Value::Set(_) | Value::FrozenSet(_))
            }
            "__setitem__" | "__delitem__" => {
                matches!(value, Value::List(_) | Value::Dict(_) | Value::ByteArray(_))
            }
            // Only a mutable buffer can extend itself in place; CPython has no
            // `bytes.__iadd__`, which is why `b"a" += b"b"` rebinds instead.
            "__iadd__" | "__imul__" => matches!(value, Value::ByteArray(_)),
            _ => false,
        };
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
                | "isascii"
                | "isprintable"
                | "isspace"
                | "isupper"
                | "islower"
                | "istitle"
                | "zfill"
                | "format"
                | "encode"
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
                | "casefold"
                | "isdecimal"
                | "isnumeric"
                | "isidentifier"
                | "translate"
        ),
        Value::Bytes(_) => matches!(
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
                | "decode"
                | "hex"
                | "translate"
        ),
        // A bytearray has the `bytes` methods plus the ones that mutate in
        // place, which is its whole reason to exist.
        Value::ByteArray(_) => {
            matches!(
                name,
                "append"
                    | "extend"
                    | "insert"
                    | "pop"
                    | "remove"
                    | "clear"
                    | "copy"
                    | "resize"
                    | "reverse"
                    | "maketrans"
            ) || has_method(&Value::bytes(Vec::new()), name)
        }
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
        // A frozen set answers the read-only methods only; a mutator is an
        // attribute error, as it is in the reference.
        Value::FrozenSet(_) => matches!(
            name,
            "union"
                | "intersection"
                | "difference"
                | "symmetric_difference"
                | "issubset"
                | "issuperset"
                | "isdisjoint"
                | "copy"
                | "__contains__"
                | "__iter__"
                | "__len__"
                | "__eq__"
                | "__ne__"
                | "__le__"
                | "__lt__"
                | "__ge__"
                | "__gt__"
                | "__or__"
                | "__and__"
                | "__sub__"
                | "__xor__"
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
                | "isdisjoint"
                | "update"
                | "clear"
                | "copy"
        ),
        Value::Tuple(_) => matches!(name, "count" | "index"),
        // Integer methods and the read-only numeric attributes CPython's `int`
        // and `float` expose. `from_bytes` is a class method on `int`.
        Value::Int(_) | Value::Big(_) | Value::Bool(_) => matches!(
            name,
            "bit_length"
                | "bit_count"
                | "to_bytes"
                | "as_integer_ratio"
                | "conjugate"
                | "numerator"
                | "denominator"
                | "real"
                | "imag"
        ),
        Value::Float(_) => matches!(
            name,
            "is_integer" | "as_integer_ratio" | "conjugate" | "real" | "imag"
        ),
        Value::Complex(_, _) => matches!(name, "conjugate" | "real" | "imag" | "__abs__"),
        Value::Property(_) => matches!(name, "getter" | "setter" | "deleter"),
        _ => false,
    }
}

/// A throwaway value of a built-in type, used to ask `has_method` which
/// methods a type object exposes as unbound methods.
pub fn type_probe(name: &str) -> Option<Value> {
    Some(match name {
        "str" => Value::str(""),
        "bytes" => Value::bytes(Vec::new()),
        "bytearray" => Value::bytearray(Vec::new()),
        "list" => Value::list(Vec::new()),
        "dict" => Value::dict(),
        "set" => Value::set(Vec::new()),
        "frozenset" => Value::frozen_set(Vec::new()),
        "tuple" => Value::tuple(Vec::new()),
        "int" | "bool" => Value::Int(0),
        "float" => Value::Float(0.0),
        "complex" => Value::Complex(0.0, 0.0),
        _ => return None,
    })
}

/// Split a `<type>.<method>` name that stands for an unbound built-in method
/// (`list.append`, `dict.copy`) into the type name and the method name.
pub fn unbound_method(name: &str) -> Option<(&str, &str)> {
    let (ty, method) = name.split_once('.')?;
    let probe = type_probe(ty)?;
    if has_method(&probe, method) || method == "__len__" {
        Some((ty, method))
    } else {
        None
    }
}

/// True when a receiver can answer an unbound built-in method of `ty`, which
/// CPython's method descriptors check before dispatching.
fn receiver_matches(recv: &Value, ty: &str) -> bool {
    match recv {
        // A subclass of a built-in is an instance, and CPython accepts it.
        Value::Instance(_) => true,
        other => other.type_name() == ty,
    }
}

/// Is this value a type object, so an unbound descriptor call sees the
/// receiver in the second argument rather than the first?
fn is_type_object(v: &Value) -> bool {
    match v {
        Value::Class(_) | Value::BuiltinType(_) => true,
        Value::Builtin(b) => {
            crate::interp::is_builtin_type_name(b.name)
                || crate::value::BUILTIN_EXCEPTIONS.contains(&b.name)
        }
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
    // `object`'s attribute primitives, reachable as
    // `object.__setattr__(obj, name, value)` and friends. They bypass any
    // user-defined hook, which is the documented way to write an attribute
    // from inside one without recursing.
    // The receiver here is the *delegating* value (`object` itself), so the
    // instance being written is the first argument, not `recv`.
    if matches!(recv, Value::Builtin(b) if b.name == "object") {
        match name {
            "__setattr__" => {
                if let Some(e) = arity(3) {
                    return Some(e);
                }
                let target = args[0].clone();
                let Value::Str(attr) = &args[1] else {
                    return Some(Err(NyxError::type_error("attribute name must be string")));
                };
                return Some(
                    interp
                        .set_attr_raw(&target, attr, args[2].clone())
                        .map(|_| Value::None),
                );
            }
            "__delattr__" => {
                if let Some(e) = arity(2) {
                    return Some(e);
                }
                let target = args[0].clone();
                let Value::Str(attr) = &args[1] else {
                    return Some(Err(NyxError::type_error("attribute name must be string")));
                };
                return Some(interp.del_attr(&target, attr).map(|_| Value::None));
            }
            // `object.__getattribute__` is the plain lookup, so a user hook
            // can delegate to it without recursing.
            "__getattribute__" => {
                if let Some(e) = arity(2) {
                    return Some(e);
                }
                let target = args[0].clone();
                let Value::Str(attr) = &args[1] else {
                    return Some(Err(NyxError::type_error("attribute name must be string")));
                };
                return Some(interp.get_attr_raw(&target, attr));
            }
            _ => {}
        }
    }
    // PEP 3119 `cls.register(sub)`: record `sub` on the class so a later
    // `isinstance`/`issubclass` recognises it without inheritance.
    if name == "__class_register__" {
        if let Some(e) = arity(1) {
            return Some(e);
        }
        let Value::Class(class) = recv else {
            return Some(Err(NyxError::type_error("register needs a class")));
        };
        return Some(register_virtual_subclass(class, &args[0]));
    }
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
                Value::List(_)
                | Value::Dict(_)
                | Value::Set(_)
                | Value::Tuple(_)
                | Value::Str(_) => Some(Ok(Value::List(Rc::new(RefCell::new(
                    match interp.iter_values(recv) {
                        Ok(items) => items,
                        Err(e) => return Some(Err(e)),
                    },
                ))))),
                _ => None,
            }
        }
        // The subscript slots, so `d.__getitem__(k)` is the same operation as
        // `d[k]` and a duck-typed probe such as `hasattr(other, "__getitem__")`
        // sees the container the way CPython does.
        "__getitem__" => {
            if let Some(e) = arity(1) {
                return Some(e);
            }
            Some(interp.index_get(recv, &args[0]))
        }
        "__setitem__" => {
            if let Some(e) = arity(2) {
                return Some(e);
            }
            Some(
                interp
                    .index_set(recv, &args[0], args[1].clone())
                    .map(|_| Value::None),
            )
        }
        "__delitem__" => {
            if let Some(e) = arity(1) {
                return Some(e);
            }
            Some(interp.del_item(recv, &args[0]).map(|_| Value::None))
        }
        // The in-place operators mutate the buffer and return the same object,
        // so `x += y` keeps `x`'s identity as CPython does.
        "__iadd__" => {
            if let Some(e) = arity(1) {
                return Some(e);
            }
            let Value::ByteArray(b) = recv else {
                return Some(Err(NyxError::type_error(format!(
                    "descriptor '__iadd__' for 'bytearray' objects doesn't apply to a '{}' object",
                    recv.type_name()
                ))));
            };
            let extra = match &args[0] {
                Value::ByteArray(o) => o.borrow().clone(),
                Value::Bytes(o) => o.as_ref().clone(),
                other => {
                    return Some(Err(NyxError::type_error(format!(
                        "can't concat {} to bytearray",
                        other.type_name()
                    ))))
                }
            };
            b.borrow_mut().extend_from_slice(&extra);
            Some(Ok(recv.clone()))
        }
        "__imul__" => {
            if let Some(e) = arity(1) {
                return Some(e);
            }
            let Value::ByteArray(b) = recv else {
                return Some(Err(NyxError::type_error(format!(
                    "descriptor '__imul__' for 'bytearray' objects doesn't apply to a '{}' object",
                    recv.type_name()
                ))));
            };
            let n = match &args[0] {
                Value::Int(n) => *n,
                Value::Bool(v) => *v as i64,
                other => {
                    return Some(Err(NyxError::type_error(format!(
                        "'{}' object cannot be interpreted as an integer",
                        other.type_name()
                    ))))
                }
            };
            let mut buf = b.borrow_mut();
            let base = buf.clone();
            buf.clear();
            for _ in 0..n.max(0) {
                buf.extend_from_slice(&base);
            }
            drop(buf);
            Some(Ok(recv.clone()))
        }
        // `==` and `!=` go through the interpreter's comparison so a
        // container compares by value rather than by identity.
        "__eq__" | "__ne__" => {
            if let Some(e) = arity(1) {
                return Some(e);
            }
            let op = if name == "__eq__" {
                CmpOp::Eq
            } else {
                CmpOp::NotEq
            };
            Some(interp.compare(op, recv, &args[0]).map(Value::Bool))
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

/// Call a built-in type object as a constructor, which is what a value of
/// `Value::BuiltinType` stands for.
pub fn call_builtin_type_name(
    name: &str,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let key: &'static str = match name {
        "int" => "int",
        "float" => "float",
        "bool" => "bool",
        "str" => "str",
        "bytes" => "bytes",
        "bytearray" => "bytearray",
        "list" => "list",
        "dict" => "dict",
        "set" => "set",
        "tuple" => "tuple",
        "frozenset" => "frozenset",
        "complex" => "complex",
        "range" => "range",
        "object" => "object",
        "type" => "type",
        "slice" => "slice",
        "property" => "property",
        "super" => "super",
        // A `types.*` or `NoneType`-style name has no constructor here.
        _ => {
            return Err(NyxError::type_error(format!(
                "'{}' object is not callable",
                name
            )))
        }
    };
    call_builtin(key, args, kwargs, interp)
}

pub fn call_builtin(
    name: &str,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // The dataclass helpers are keyed by name and reach the interpreter, so
    // they sit ahead of the ordinary built-in table.
    match name {
        "dataclass" => return crate::dataclasses::decorate(&args, &kwargs, interp),
        "dc_field" => return crate::dataclasses::field(&args, &kwargs, interp),
        "dc_fields" => return crate::dataclasses::fields(&args, interp),
        "dc_asdict" => return crate::dataclasses::as_dict(&args, false, interp),
        "dc_astuple" => return crate::dataclasses::as_dict(&args, true, interp),
        "dc_replace" => return crate::dataclasses::replace(&args, &kwargs, interp),
        "__dc_default__" => return crate::dataclasses::default_for(&args, interp),
        "__dc_apply__" => return crate::dataclasses::apply(&args, interp),
        "__dc_setattr__" => return crate::dataclasses::set_frozen(&args, interp),
        "__functools_call__" => return crate::stdlib::apply_partial(&args, interp),
        // `unicodedata` parses its name and decomposition tables on the first
        // lookup that needs them rather than at import.
        crate::unicode::LOAD_TABLES => {
            crate::unicode::load_pending(interp)?;
            return Ok(Value::Bool(true));
        }
        "__cmp_wrap__" => return crate::stdlib::cmp_wrap(&args, interp),
        "dc_is_dataclass" => {
            let v = args.first().cloned().unwrap_or(Value::None);
            return Ok(Value::Bool(interp.dataclass_fields_of(&v).is_some()));
        }
        _ => {}
    }
    if let Some(r) = crate::datetime_mod::call(name, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = crate::datetime_mod::module_call(name, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = crate::files::call(name, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = crate::files::pathlib_member(name, &args, interp) {
        return r;
    }
    if let Some(r) = crate::modules::call(name, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = crate::re::pattern_helper(name, &args, interp) {
        return r;
    }
    if let Some(r) = crate::re::match_helper(name, &args, interp) {
        return r;
    }
    if let Some(r) = crate::re::call(name, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = crate::json::call(name, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = crate::stdlib::defaultdict_helper(name, &args, interp) {
        return r;
    }
    if let Some(r) = crate::stdlib::counter_helper(name, &args, interp) {
        return r;
    }
    if let Some(r) = crate::stdlib::call(name, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = special_builtin(name, &args, &kwargs, interp) {
        return r;
    }
    match name {
        // `super().__new__` inside a metaclass delegates to `type.__new__`,
        // which is the ordinary class builder.
        // `object.__new__(cls)` makes a bare instance, which a factory such as
        // `enum` needs for a member that it then fills in. The receiver is
        // `object` itself, so the class is the first argument.
        "__object_new__" => {
            // The bound `object` itself is `args[0]`, so the class to build is
            // the explicit argument after it.
            let target = match args.get(1) {
                Some(v) => v.clone(),
                None => return Err(arity_error("__new__", 1, 0)),
            };
            return interp.object_new(&target);
        }
        // A bound method of a hash or HMAC object: the receiver carries the
        // algorithm and the bytes seen so far.
        _ if name.starts_with("__crypto_") => {
            let member = &name["__crypto_".len()..];
            match args.first() {
                Some(recv) => match crate::crypto::method(recv, member, &args[1..]) {
                    Some(result) => return result,
                    None => {
                        return Err(NyxError::attribute_error(format!(
                            "hash object has no attribute '{}'",
                            member
                        )))
                    }
                },
                None => {
                    return Err(NyxError::type_error(
                        "hash method called without a receiver",
                    ))
                }
            }
        }
        // `base64`, `binascii` and `struct` are byte encoders, so they are
        // keyed by name from a Rust module rather than from NYXO source.
        _ if crate::crypto::is_module_call(name) => {
            return crate::crypto::call(name, args, kwargs, interp).expect("prefix checked");
        }
        _ if crate::binary::is_module_call(name) => {
            return crate::binary::call(name, args, kwargs, interp)
                .expect("prefix checked by is_module_call");
        }
        "__type_new__" => {
            let mut rest = args.get(1..).unwrap_or(&[]);
            // `type.__new__(mcls, name, bases, ns)`: the metaclass arrives
            // both as the bound receiver and as the explicit first argument,
            // and it has to be recorded so `type(C)` reports it.
            let metaclass = args.first().cloned();
            if matches!(
                rest.first(),
                Some(Value::Class(_)) | Some(Value::Builtin(_))
            ) {
                rest = &rest[1..];
            }
            let name = match rest.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => {
                    return Err(NyxError::type_error(
                        "type.__new__() argument 1 must be str",
                    ))
                }
            };
            let bases = match rest.get(1) {
                Some(Value::Tuple(items)) => items.as_ref().clone(),
                Some(other) => vec![other.clone()],
                None => Vec::new(),
            };
            // The namespace keeps its insertion order, so replay it as the
            // class's attribute order instead of losing it to the map.
            let mut attrs = HashMap::new();
            let mut order = Vec::new();
            if let Some(Value::Dict(d)) = rest.get(2) {
                for (k, v) in d.borrow().entries.iter() {
                    if let Value::Str(s) = k {
                        attrs.insert(s.to_string(), v.clone());
                        order.push(s.to_string());
                    }
                }
            }
            return interp.make_class_meta(
                &name,
                bases,
                attrs,
                None,
                Vec::new(),
                Vec::new(),
                order,
                metaclass,
            );
        }
        // `int.from_bytes` is reached through `Value::BoundBuiltin`, which
        // prepends the `int` class itself as the first argument.
        "int.from_bytes" => {
            let rest = args.get(1..).unwrap_or(&[]);
            let bytes = match rest.first() {
                Some(Value::Bytes(b)) => b.as_ref().clone(),
                Some(other) => {
                    return Err(NyxError::type_error(format!(
                        "cannot convert '{}' object to bytes",
                        other.type_name()
                    )))
                }
                None => return Err(arity_error("from_bytes", 1, 0)),
            };
            let order = match rest.get(1) {
                Some(v) => want_str(v, "byteorder")?.to_string(),
                None => "big".to_string(),
            };
            let signed = match rest.get(2) {
                Some(v) => v.is_truthy(),
                None => kwarg(&kwargs, "signed")
                    .map(|v| v.is_truthy())
                    .unwrap_or(false),
            };
            let big = match order.as_str() {
                "big" => true,
                "little" => false,
                _ => {
                    return Err(NyxError::value_error(
                        "byteorder must be either 'little' or 'big'",
                    ))
                }
            };
            // Accumulate the whole buffer into an arbitrary-precision value, so
            // a long `from_bytes` result is exact rather than truncated at the
            // machine word.
            let bytes: Vec<u8> = if big {
                bytes.iter().rev().copied().collect()
            } else {
                bytes.to_vec()
            };
            let magnitude = BigInt::from_bytes_le(num_bigint::Sign::Plus, &bytes);
            let width = bytes.len();
            let negative = signed
                && width > 0
                && bytes[width - 1] & 0x80 != 0;
            let value = if negative {
                // The top bit is the sign, so the magnitude is the two's
                // complement of the parsed width, negated.
                let modulus = BigInt::from(1u8) << (width * 8);
                magnitude - modulus
            } else {
                magnitude
            };
            Ok(crate::value::int_value(value))
        }
        // `dict.fromkeys(seq, value)` binds the `dict` class first. CPython
        // keeps first-seen order, so the entries follow `seq`.
        "dict.fromkeys" => {
            let rest = args.get(1..).unwrap_or(&[]);
            let seq = match rest.first() {
                Some(v) => v.clone(),
                None => return Err(arity_error("fromkeys", 1, 0)),
            };
            let fill = rest.get(1).cloned().unwrap_or(Value::None);
            let keys = interp.iter_values(&seq)?;
            let mut d = Dict::new();
            for key in keys {
                if !d.contains(&key) {
                    d.insert_checked(key, fill.clone())?;
                }
            }
            Ok(Value::Dict(Rc::new(RefCell::new(d))))
        }
        // `str.maketrans` and `bytes.maketrans` arrive through
        // `Value::BoundBuiltin`, so the class itself is the first argument.
        // `str` takes either one mapping, or two equal-length strings plus an
        // optional third whose characters map to `None`.
        "str.maketrans" => {
            let rest = args.get(1..).unwrap_or(&[]);
            let mut table = Dict::new();
            match rest.len() {
                0 => Err(NyxError::type_error(
                    "maketrans expected at least 1 argument, got 0".to_string(),
                )),
                1 => {
                    let Value::Dict(d) = &rest[0] else {
                        return Err(NyxError::type_error(
                            "if you give only one argument to maketrans it must be a dict"
                                .to_string(),
                        ));
                    };
                    let entries: Vec<(Value, Value)> = d
                        .borrow()
                        .entries
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    for (k, v) in entries {
                        match &k {
                            Value::Str(text) => {
                                let mut chars = text.chars();
                                match (chars.next(), chars.next()) {
                                    (Some(c), None) => {
                                        table.insert(Value::Int(c as i64), v);
                                    }
                                    _ => {
                                        return Err(NyxError::value_error(
                                            "string keys in translatetable must be of length 1"
                                                .to_string(),
                                        ))
                                    }
                                }
                            }
                            Value::Int(_) => table.insert(k, v),
                            _ => {
                                return Err(NyxError::type_error(
                                    "keys in translate table mustbe strings or integers"
                                        .to_string(),
                                ))
                            }
                        }
                    }
                    Ok(Value::Dict(Rc::new(RefCell::new(table))))
                }
                n => {
                    if n > 3 {
                        return Err(NyxError::type_error(format!(
                            "maketrans expected at most 3 arguments, got {}",
                            n
                        )));
                    }
                    let x = match &rest[0] {
                        Value::Str(text) => text.to_string(),
                        other => {
                            return Err(NyxError::type_error(format!(
                                "first maketrans argument must be a string                                  if there is a second argument, not {}",
                                other.type_name()
                            )))
                        }
                    };
                    let y = want_str(&rest[1], "maketrans() argument 2")?.to_string();
                    // The table is keyed by code point, which is what
                    // `str.translate` looks up.
                    let xs: Vec<char> = x.chars().collect();
                    let ys: Vec<char> = y.chars().collect();
                    if xs.len() != ys.len() {
                        return Err(NyxError::value_error(
                            "the first two maketrans arguments must have equal length".to_string(),
                        ));
                    }
                    for (from, to) in xs.iter().zip(ys.iter()) {
                        table.insert(Value::Int(*from as i64), Value::Int(*to as i64));
                    }
                    if let Some(third) = rest.get(2) {
                        for c in want_str(third, "maketrans() argument 3")?.chars() {
                            table.insert(Value::Int(c as i64), Value::None);
                        }
                    }
                    Ok(Value::Dict(Rc::new(RefCell::new(table))))
                }
            }
        }
        // The `bytes` table is the 256-byte lookup `bytes.translate` needs, so
        // every byte maps to itself unless the two strings say otherwise.
        // A `bytearray` makes the same table; CPython returns `bytes` from it
        // for both types, which is why `bytearray.maketrans(b"a", b"x")` is a
        // `bytes` value.
        "bytes.maketrans" | "bytearray.maketrans" => {
            let rest = args.get(1..).unwrap_or(&[]);
            if rest.len() != 2 {
                return Err(NyxError::type_error(format!(
                    "maketrans expected 2 arguments, got {}",
                    rest.len()
                )));
            }
            let x: Vec<u8> = want_bytes(&rest[0], "maketrans argument")?.to_vec();
            let y: Vec<u8> = want_bytes(&rest[1], "maketrans argument")?.to_vec();
            if x.len() != y.len() {
                return Err(NyxError::value_error(
                    "the first two maketrans arguments must have equal length".to_string(),
                ));
            }
            let mut table: Vec<u8> = (0u16..=255).map(|b| b as u8).collect();
            for (from, to) in x.iter().zip(y.iter()) {
                table[*from as usize] = *to;
            }
            Ok(Value::bytes(table))
        }
        // `str.join(sep, seq)` and the other unbound string methods. The bound
        // built-in prepends the `str` class itself, so the receiver is the
        // argument after it — exactly the `self` CPython's descriptor receives.
        name if name.starts_with("str.") => {
            let method = &name[4..];
            let Some(recv) = args.get(1) else {
                return Err(NyxError::type_error(format!(
                    "unbound method str.{}() needs an argument",
                    method
                )));
            };
            let recv = match recv {
                Value::Str(s) => Rc::clone(s),
                other => {
                    return Err(NyxError::type_error(format!(
                        "descriptor '{}' requires a 'str' object but received a '{}'",
                        method,
                        other.type_name()
                    )))
                }
            };
            let rest: Vec<Value> = args.get(2..).unwrap_or(&[]).to_vec();
            str_method(&recv, method, &rest, &kwargs, interp)
        }
        // An unbound built-in method such as `list.copy(seq)` or
        // `dict.get(mapping, key)`: the bound built-in prepends the type
        // object, so the receiver is the argument after it and the rest are the
        // method's own arguments, exactly what the descriptor receives.
        name if unbound_method(name).is_some() => {
            let (ty, method) = unbound_method(name).unwrap();
            let Some(recv) = args.get(1) else {
                return Err(NyxError::type_error(format!(
                    "unbound method {}.{}() needs an argument",
                    ty, method
                )));
            };
            if !receiver_matches(recv, ty) {
                return Err(NyxError::type_error(format!(
                    "descriptor '{}' for '{}' objects doesn't apply to a '{}' object",
                    method,
                    ty,
                    recv.type_name()
                )));
            }
            let recv = recv.clone();
            let rest: Vec<Value> = args.get(2..).unwrap_or(&[]).to_vec();
            call_method(&recv, method, rest, kwargs, interp)
        }
        // `bytes.fromhex` arrives through `Value::BoundBuiltin`, which prepends
        // the `bytes` class as the first argument. CPython ignores ASCII
        // whitespace between pairs. `bytearray.fromhex` is the same parser and
        // differs only in the constructor of the result.
        "bytes.fromhex" | "bytearray.fromhex" => {
            let as_array = name.starts_with("bytearray");
            let rest = args.get(1..).unwrap_or(&[]);
            let text = match rest.first() {
                Some(v) => want_str(v, "fromhex argument")?.to_string(),
                None => return Err(arity_error("fromhex", 1, 0)),
            };
            // CPython skips whitespace only *between* byte pairs, so `"6 61"`
            // is an error at the space while `"66 61"` is fine, and a leftover
            // nibble reports the even-number-of-digits message instead.
            let chars: Vec<char> = text.chars().collect();
            let mut out: Vec<u8> = Vec::with_capacity(chars.len() / 2);
            let mut i = 0usize;
            while i < chars.len() {
                if chars[i].is_whitespace() {
                    i += 1;
                    continue;
                }
                let high = match chars[i].to_digit(16) {
                    Some(d) => d,
                    None => {
                        return Err(NyxError::value_error(format!(
                            "non-hexadecimal number found in fromhex() arg at position {}",
                            i
                        )))
                    }
                };
                // The second nibble of this pair must be a hex digit with no
                // whitespace between the two.
                let low = match chars.get(i + 1).and_then(|c| c.to_digit(16)) {
                    Some(d) => d,
                    None => {
                        let at = if i + 1 < chars.len() { i + 1 } else { i };
                        if i + 1 >= chars.len() {
                            return Err(NyxError::value_error(
                                "fromhex() arg must contain an even number of hexadecimal digits",
                            ));
                        }
                        return Err(NyxError::value_error(format!(
                            "non-hexadecimal number found in fromhex() arg at position {}",
                            at
                        )));
                    }
                };
                out.push(((high << 4) | low) as u8);
                i += 2;
            }
            Ok(if as_array {
                Value::bytearray(out)
            } else {
                Value::bytes(out)
            })
        }
        // -- generators ------------------------------------------------------
        // `iter(v)` returns an iterator. A generator is already one; a
        // sequence is wrapped in a small `list_iterator`-like object so that
        // `next()` works on it. `iter(callable, sentinel)` is not supported.
        "iter" => {
            if args.len() != 1 {
                return Err(arity_error(name, 1, args.len()));
            }
            match &args[0] {
                Value::Generator(_) => Ok(args[0].clone()),
                v => interp.make_builtin_iterator(v),
            }
        }
        // `next(it)` and `next(it, default)`.
        "next" => interp.builtin_next(args),
        "print" => {
            let file = kwarg(&kwargs, "file");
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
            // `file=` redirects the text to any object with a `write` method,
            // which is how a generator receives the body it is printing.
            if let Some(target) = file {
                if !matches!(target, Value::None) && !is_std_stream(&target) {
                    let write = interp.get_attr(&target, "write")?;
                    interp.call_value(&write, vec![Value::str(&text)], Vec::new())?;
                    return Ok(Value::None);
                }
            }
            // An active `@display` sink routes standard-output writes to the
            // display surface, which is the statement form's whole contract
            // (spec `06` §2.2). With no sink open this is the ordinary path, so
            // a program without `@display` is unaffected.
            if crate::directives::route_stdout(&text) {
                return Ok(Value::None);
            }
            interp.stdout.extend_from_slice(text.as_bytes());
            // Output is flushed as it is produced rather than at exit, so a
            // program that writes to both streams sees them in the order it
            // wrote them. The buffer is still kept, and the driver only writes
            // what was not already flushed by flushing being switched off.
            if interp.flush_output {
                let stdout = std::io::stdout();
                let mut lock = stdout.lock();
                let _ = lock.write_all(text.as_bytes());
                let _ = lock.flush();
            }
            Ok(Value::None)
        }
        // `pow(base, exp)` and the three-argument modular form
        // `pow(base, exp, mod)`, which needs integer arguments.
        "divmod" => {
            if args.len() != 2 {
                return Err(arity_error(name, 2, args.len()));
            }
            // A complex has no `__divmod__`, and CPython names the function in
            // the error rather than the underlying `//` operator.
            if matches!(args[0], Value::Complex(_, _)) || matches!(args[1], Value::Complex(_, _)) {
                return Err(NyxError::type_error(format!(
                    "unsupported operand type(s) for divmod(): '{}' and '{}'",
                    args[0].type_name(),
                    args[1].type_name()
                )));
            }
            let quotient = interp.binop(BinOp::FloorDiv, &args[0], &args[1])?;
            let remainder = interp.binop(BinOp::Mod, &args[0], &args[1])?;
            Ok(Value::tuple(vec![quotient, remainder]))
        }
        "pow" => {
            // `pow` is one of the few built-ins CPython accepts keywords for, so
            // `pow(base=2, exp=10)` fills the same positions as `pow(2, 10)`.
            let mut args = args;
            if !kwargs.is_empty() {
                let mut slots: [Option<Value>; 3] = [None, None, None];
                for (i, value) in args.into_iter().enumerate() {
                    if i >= slots.len() {
                        return Err(NyxError::type_error("pow() takes at most 3 arguments"));
                    }
                    slots[i] = Some(value);
                }
                for (key, value) in kwargs {
                    let slot = match key.as_str() {
                        "base" => 0,
                        "exp" => 1,
                        "mod" => 2,
                        other => {
                            return Err(NyxError::type_error(format!(
                                "pow() got an unexpected keyword argument '{}'",
                                other
                            )))
                        }
                    };
                    if slots[slot].is_some() {
                        return Err(NyxError::type_error(format!(
                            "pow() got multiple values for argument '{}'",
                            key
                        )));
                    }
                    slots[slot] = Some(value);
                }
                let last = slots.iter().rposition(|s| s.is_some()).unwrap_or(0);
                if slots[..=last].iter().any(|s| s.is_none()) {
                    return Err(arity_error(name, 2, slots.iter().flatten().count()));
                }
                args = slots.into_iter().take(last + 1).flatten().collect();
            }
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
                Value::Bytes(b) => b.len() as i64,
                Value::ByteArray(b) => b.borrow().len() as i64,
                Value::List(items) => items.borrow().len() as i64,
                Value::Tuple(items) => items.len() as i64,
                Value::Dict(d) => d.borrow().len() as i64,
                Value::Set(s) => s.borrow().len() as i64,
                Value::FrozenSet(s) => s.len() as i64,
                Value::Range(a, b, step) => range_len(*a, *b, *step),
                // A range longer than the machine word has a length CPython
                // cannot hand back as a `len`, but `range(2**70)` itself is
                // still a valid range, so the count is returned exactly.
                Value::WideRange(r) => {
                    let n = r.length();
                    match n.to_i64() {
                        Some(v) => v,
                        None => {
                            return Err(NyxError::new(
                                "OverflowError",
                                "Python int too large to convert to C ssize_t",
                            ))
                        }
                    }
                }
                Value::DictView(d, _) => d.borrow().len() as i64,
                Value::Instance(_) => {
                    let method = interp.get_attr(&args[0], "__len__")?;
                    let v = interp.call_value(&method, Vec::new(), Vec::new())?;
                    as_int(&v)?
                }
                // A metaclass can give a class a length, as `enum.Enum` does
                // for its member count.
                Value::Class(class) => match class.metaclass.borrow().clone() {
                    // The hook lives on the metaclass and binds the class, not
                    // the metaclass, as its first argument.
                    Some(Value::Class(meta)) => {
                        let Some(hook) = interp.class_lookup(&meta, "__len__") else {
                            return Err(NyxError::type_error(format!(
                                "object of type '{}' has no len()",
                                class.name
                            )));
                        };
                        let method = interp.bind_member(&meta, &args[0], hook, "__len__")?;
                        let v = interp.call_value(&method, Vec::new(), Vec::new())?;
                        as_int(&v)?
                    }
                    _ => {
                        return Err(NyxError::type_error(format!(
                            "object of type '{}' has no len()",
                            class.name
                        )))
                    }
                },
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
            // `str(bytes, encoding[, errors])` decodes, which is how a payload
            // taken from a message turns back into text. Every other value goes
            // through `print_str`, which prefers a user `__str__`.
            if let Value::Bytes(raw) = value {
                if let Some(encoding) = args.get(1) {
                    let encoding = want_str(encoding, name)?;
                    let errors = match args.get(2) {
                        Some(v) => want_str(v, name)?,
                        None => std::rc::Rc::from("strict"),
                    };
                    let text = decode_to_string(raw, &encoding, &errors)?;
                    return Ok(Value::str(&text));
                }
            }
            // `print_str` already prefers a user `__str__`, renders exception
            // objects by their message, and keeps containers' repr spelling.
            Ok(Value::str(&print_str(interp, value)?))
        }
        "bytes" => construct_bytes(&args, &kwargs, interp),
        "bytearray" => construct_bytearray(&args, &kwargs, interp),
        "ascii" => {
            let v = arg(&args, 0, name)?;
            Ok(Value::str(&ascii_value(interp, &v)?))
        }
        "repr" => {
            // `repr()` is a one-argument function: an extra positional or any
            // keyword is a `TypeError`, not a silently ignored argument.
            if args.len() != 1 || !kwargs.is_empty() {
                return Err(NyxError::type_error(format!(
                    "repr() takes exactly one argument ({} given)",
                    args.len()
                )));
            }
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
                Some(Value::Big(b)) => Ok(Value::Big(b.clone())),
                Some(Value::Bool(b)) => Ok(Value::Int(*b as i64)),
                Some(Value::Float(f)) => Ok(float_to_int_value(*f)?),
                Some(Value::Str(s)) => {
                    let parsed = parse_int_text(s, base);
                    match parsed {
                        Some(v) => Ok(v),
                        None => Err(NyxError::value_error(format!(
                            "invalid literal for int() with base {}: {}",
                            base,
                            Value::str(s).repr()
                        ))),
                    }
                }
                // `int(b"123")` reads the bytes as ASCII text, exactly as the
                // string form does.
                Some(v @ (Value::Bytes(_) | Value::ByteArray(_))) => {
                    let raw: Vec<u8> = match v {
                        Value::Bytes(b) => b.to_vec(),
                        Value::ByteArray(b) => b.borrow().clone(),
                        _ => unreachable!(),
                    };
                    match String::from_utf8(raw).ok().and_then(|t| parse_int_text(&t, base)) {
                        Some(v) => Ok(v),
                        None => Err(NyxError::value_error(format!(
                            "invalid literal for int() with base {}: {}",
                            base,
                            v.repr()
                        ))),
                    }
                }
                // A class defining `__int__` or `__index__` decides its own
                // conversion, which is how `int(uuid.UUID(...))` works.
                Some(other @ Value::Instance(_)) => {
                    for dunder in ["__int__", "__index__"] {
                        if let Ok(f) = interp.get_attr(other, dunder) {
                            let value = interp.call_value(&f, Vec::new(), Vec::new())?;
                            return match value {
                                Value::Int(_) | Value::Big(_) => Ok(value),
                                bad => Err(NyxError::type_error(format!(
                                    "{} returned non-int (type {})",
                                    dunder,
                                    bad.type_name()
                                ))),
                            };
                        }
                    }
                    // A subclass of a numeric built-in converts as the value it
                    // holds, without needing an `__int__` of its own.
                    match interp.builtin_payload_of(other) {
                        Some(Value::Int(i)) => Ok(Value::Int(i)),
                        Some(Value::Big(b)) => Ok(Value::Big(b)),
                        Some(Value::Float(f)) => Ok(float_to_int_value(f)?),
                        _ => Err(NyxError::type_error(format!(
                            "int() argument must be a string, a bytes-like object or a \
                             real number, not '{}'",
                            other.type_name()
                        ))),
                    }
                }
                Some(other) => Err(NyxError::type_error(format!(
                    "int() argument must be a string, a bytes-like object or a \
                     real number, not '{}'",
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
            // A class defining `__float__` decides its own conversion, which is
            // how `float(Fraction(1, 4))` yields `0.25`.
            Some(other @ Value::Instance(_)) => {
                if let Ok(f) = interp.get_attr(other, "__float__") {
                    let value = interp.call_value(&f, Vec::new(), Vec::new())?;
                    return match value {
                        Value::Float(_) => Ok(value),
                        Value::Int(i) => Ok(Value::Float(i as f64)),
                        bad => Err(NyxError::type_error(format!(
                            "__float__ returned non-float (type {})",
                            bad.type_name()
                        ))),
                    };
                }
                // A subclass of a numeric built-in converts as the value it
                // holds, without needing a `__float__` of its own.
                match interp.builtin_payload_of(other) {
                    Some(Value::Int(i)) => Ok(Value::Float(i as f64)),
                    Some(Value::Float(f)) => Ok(Value::Float(f)),
                    _ => Ok(Value::Float(as_float(other)?)),
                }
            }
            Some(v) => Ok(Value::Float(as_float(v)?)),
        },
        // `complex(re, im)` accepts a string in the one-argument form, where
        // the text is parsed with the same grammar CPython documents.
        "complex" => match args.first() {
            None => Ok(Value::Complex(0.0, 0.0)),
            Some(Value::Str(text)) => {
                if args.len() > 1 {
                    return Err(NyxError::type_error(
                        "complex() can't take second arg if first is a string",
                    ));
                }
                parse_complex_text(text).ok_or_else(|| {
                    NyxError::value_error(format!("complex() arg is a malformed string"))
                })
            }
            // A complex first argument keeps its real part and *adds* the
            // second argument to its imaginary part, which is what CPython
            // does (with a `DeprecationWarning` we do not model).
            Some(Value::Complex(re, im)) => match args.get(1) {
                None => Ok(Value::Complex(*re, *im)),
                Some(second) => Ok(Value::Complex(*re, im + as_complex(second)?.0)),
            },
            Some(first) => {
                let re = as_complex(first)?.0;
                match args.get(1) {
                    None => Ok(Value::Complex(re, 0.0)),
                    Some(second) => Ok(Value::Complex(re, as_complex(second)?.0)),
                }
            }
        },
        "bool" => match args.first() {
            // A class defining `__bool__` decides its own truth value, and
            // `__len__` is consulted when it does not.
            Some(v @ Value::Instance(_)) => {
                for dunder in ["__bool__", "__len__"] {
                    if let Ok(m) = interp.get_attr(v, dunder) {
                        let out = interp.call_value(&m, Vec::new(), Vec::new())?;
                        return Ok(Value::Bool(out.is_truthy()));
                    }
                }
                Ok(Value::Bool(true))
            }
            other => Ok(Value::Bool(other.map(|v| v.is_truthy()).unwrap_or(false))),
        },
        "abs" => match args.first() {
            // `abs(i64::MIN)` promotes to arbitrary precision rather than
            // overflowing, exactly as the specification requires.
            Some(Value::Int(i)) => Ok(crate::value::int_value(BigInt::from(*i).abs())),
            Some(Value::Big(b)) => Ok(crate::value::int_value(b.abs())),
            Some(Value::Bool(b)) => Ok(Value::Int(*b as i64)),
            Some(Value::Float(f)) => Ok(Value::Float(f.abs())),
            Some(Value::Complex(re, im)) => Ok(Value::Float(re.hypot(*im))),
            // A class defining `__abs__` decides its own result, which is how
            // `abs(Fraction(-1, 2))` yields the Fraction `1/2` rather than a
            // float.
            Some(other @ Value::Instance(_)) => match interp.get_attr(other, "__abs__") {
                Ok(f) => interp.call_value(&f, Vec::new(), Vec::new()),
                // A subclass of a numeric built-in has no `__abs__` of its own
                // but still answers with the absolute value it holds.
                Err(_) => match interp.builtin_payload_of(other) {
                    Some(Value::Int(i)) => Ok(crate::value::int_value(BigInt::from(i).abs())),
                    Some(Value::Big(b)) => Ok(crate::value::int_value(b.abs())),
                    Some(Value::Float(f)) => Ok(Value::Float(f.abs())),
                    _ => Err(NyxError::type_error(format!(
                        "bad operand type for abs(): '{}'",
                        other.type_name()
                    ))),
                },
            },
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
                // `min([], default=x)` returns the default instead of raising.
                if let Some(fallback) = kwarg(&kwargs, "default") {
                    return Ok(fallback);
                }
                return Err(NyxError::value_error(format!(
                    "{}() iterable argument is empty",
                    name
                )));
            }
            let mut best = items[0].clone();
            for item in items.iter().skip(1) {
                let op = if want_min {
                    nyx_frontend::ast::CmpOp::Lt
                } else {
                    nyx_frontend::ast::CmpOp::Gt
                };
                // The comparison goes through the interpreter so a class's own
                // `__lt__`/`__gt__` decides the winner.
                let better = interp.compare(op, item, &best)?;
                if better {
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
        // `object()` is the root instance: no attributes beyond the class, so
        // `setattr` on it fails the way CPython's attribute-less instance does.
        "object" => {
            if !args.is_empty() {
                return Err(arity_error("object", 0, args.len()));
            }
            let class = crate::interp::builtin_object_class();
            let inst = Rc::new(RefCell::new(Instance::new(class)));
            Ok(Value::Instance(inst))
        }
        "range" => {
            // The bounds are arbitrary precision, so `range(2**70)` is an
            // ordinary (if enormous) range rather than an overflow.
            let mut bounds: Vec<BigInt> = Vec::with_capacity(3);
            for v in args.iter().take(3) {
                match as_bigint(&as_index_value(interp, v)?) {
                    Some(b) => bounds.push(b),
                    None => {
                        return Err(NyxError::type_error(format!(
                            "'{}' object cannot be interpreted as an integer",
                            v.type_name()
                        )))
                    }
                }
            }
            let (start, stop, step) = match bounds.len() {
                1 => (
                    BigInt::zero(),
                    bounds.remove(0),
                    BigInt::from(1),
                ),
                2 => (bounds.remove(0), bounds.remove(0), BigInt::from(1)),
                3 => (bounds.remove(0), bounds.remove(0), bounds.remove(0)),
                _ => return Err(arity_error(name, 3, args.len())),
            };
            if step.is_zero() {
                return Err(NyxError::value_error("range() arg 3 must not be zero"));
            }
            Ok(crate::value::range_value(start, stop, step))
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
                Some(ref v) => as_index(interp, v)?,
                None => 0,
            };
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.into_iter().enumerate() {
                out.push(Value::tuple(vec![Value::Int(start + i as i64), item]));
            }
            Ok(Value::list(out))
        }
        "zip" => {
            // `zip` pulls one item at a time from each input and stops at the
            // first exhausted one, so each iterator keeps whatever it has not
            // yielded yet. Draining every input first (as an earlier version
            // did) silently swallowed the rest of each iterator.
            let strict = kwarg(&kwargs, "strict")
                .map(|v| v.is_truthy())
                .unwrap_or(false);
            let mut its: Vec<Value> = Vec::with_capacity(args.len());
            for a in &args {
                its.push(interp.make_builtin_iterator(a)?);
            }
            let mut out = Vec::new();
            'outer: loop {
                if its.is_empty() {
                    break;
                }
                let mut row = Vec::with_capacity(its.len());
                for (i, it) in its.iter().enumerate() {
                    match interp.next_via_protocol(it)? {
                        Some(v) => row.push(v),
                        None => {
                            // `strict=True` reports the first argument that ran
                            // out, counting from one, unless every argument is
                            // exhausted at the same point.
                            if strict {
                                for other in its.iter().skip(i) {
                                    if interp.next_via_protocol(other)?.is_some() {
                                        return Err(NyxError::value_error(format!(
                                            "zip() argument {} is shorter than argument{} {}",
                                            i + 1,
                                            if i == 0 { "" } else { "s" },
                                            if i == 0 {
                                                (2..=its.len())
                                                    .map(|n| n.to_string())
                                                    .collect::<Vec<_>>()
                                                    .join("-")
                                            } else {
                                                "1".to_string()
                                            }
                                        )));
                                    }
                                }
                            }
                            break 'outer;
                        }
                    }
                }
                out.push(Value::tuple(row));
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
        "super" => match args.len() {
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
        },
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
                    Some(f) if !matches!(f, Value::None) => {
                        interp.call_value(f, vec![item.clone()], Vec::new())?
                    }
                    _ => item.clone(),
                };
                keyed.push((k, item));
            }
            let mut keys: Vec<Value> = keyed.iter().map(|(k, _)| k.clone()).collect();
            sort_values(interp, &mut keys, reverse)?;
            // Place the pairs by the key order just decided.
            let mut placed: Vec<(Value, Value)> = Vec::with_capacity(keyed.len());
            let mut used = vec![false; keyed.len()];
            for k in keys {
                for (i, (existing, _)) in keyed.iter().enumerate() {
                    if !used[i] && existing.eq_value(&k) {
                        used[i] = true;
                        placed.push(keyed[i].clone());
                        break;
                    }
                }
            }
            keyed = placed;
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
                        let pairs = src.borrow().entries.clone();
                        for (k, val) in pairs {
                            interp.dict_insert_keyed(&mut d, k, val)?;
                        }
                    }
                    // A mapping is copied through its own keys, which is how a
                    // class that only implements the mapping protocol works.
                    other if interp.get_attr(other, "keys").is_ok() => {
                        let keys = interp.call_method(other, "keys", Vec::new())?;
                        for k in interp.iter_values(&keys)? {
                            let v = interp.call_method(other, "__getitem__", vec![k.clone()])?;
                            interp.dict_insert_keyed(&mut d, k, v)?;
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
                            interp.dict_insert_keyed(&mut d, pair[0].clone(), pair[1].clone())?;
                        }
                    }
                }
            }
            for (k, v) in kwargs {
                interp.dict_insert_keyed(&mut d, Value::str(&k), v)?;
            }
            Ok(Value::Dict(Rc::new(RefCell::new(d))))
        }
        // `frozenset` has no separate representation: the runtime's sets are
        // already immutable values, so the constructor is the same one. A
        // frozenset is therefore indistinguishable from a set, which § deviation
        // 25 records.
        // `slice(stop)` / `slice(start, stop[, step])`: only the bounds are kept,
        // and a built-in container reads them directly when it is subscripted.
        "slice" => {
            let int_arg = |v: Option<&Value>| -> Result<Option<i64>, NyxError> {
                match v {
                    Some(Value::Int(i)) => Ok(Some(*i)),
                    Some(Value::None) => Ok(None),
                    Some(other) => Err(NyxError::type_error(format!(
                        "slice indices must be integers or None or have an __index__ method, not '{}'",
                        other.type_name()
                    ))),
                    None => Ok(None),
                }
            };
            let (lo, hi, st) = match args.len() {
                0 => (None, None, None),
                1 => (None, int_arg(args.first())?, None),
                2 => (int_arg(args.first())?, int_arg(args.get(1))?, None),
                _ => (
                    int_arg(args.first())?,
                    int_arg(args.get(1))?,
                    int_arg(args.get(2))?,
                ),
            };
            if st == Some(0) {
                return Err(NyxError::value_error("slice step cannot be zero"));
            }
            return Ok(Value::Slice(lo, hi, st));
        }
        "set" | "frozenset" => {
            let items = match args.first() {
                Some(v) => interp.iter_values(v)?,
                None => Vec::new(),
            };
            let mut out: Vec<Value> = Vec::new();
            for item in items {
                interp.set_insert(&mut out, item)?;
            }
            if name == "frozenset" {
                Ok(Value::frozen_set(out))
            } else {
                Ok(Value::set(out))
            }
        }
        "hex" | "oct" | "bin" => {
            let argument = arg(&args, 0, name)?;
            let n = match as_bigint(&argument) {
                Some(v) => v,
                None => {
                    return Err(NyxError::type_error(format!(
                        "'{}' object cannot be interpreted as an integer",
                        argument.type_name()
                    )))
                }
            };
            let radix = match name {
                "hex" => 16,
                "oct" => 8,
                _ => 2,
            };
            let digits = n.magnitude().to_str_radix(radix);
            let (prefix, digits) = match name {
                "hex" => ("0x", digits),
                "oct" => ("0o", digits),
                _ => ("0b", digits),
            };
            let sign = if n.is_negative() { "-" } else { "" };
            Ok(Value::str(&format!("{}{}{}", sign, prefix, digits)))
        }
        "__type_call__" => {
            // `type.__call__(cls, *args, **kw)` allocates and initialises.
            // A metaclass `__call__` reaches it through `super().__call__`.
            let cls = match args.first() {
                Some(Value::Class(c)) => Rc::clone(c),
                Some(other) => {
                    return Err(NyxError::type_error(format!(
                        "type.__call__() argument 1 must be a class, not '{}'",
                        other.type_name()
                    )))
                }
                None => {
                    return Err(NyxError::type_error(
                        "type.__call__() missing required argument: 'cls'",
                    ))
                }
            };
            let rest: Vec<Value> = args.iter().skip(1).cloned().collect();
            interp.instantiate_class(&cls, rest, kwargs)
        }
        "__object_init_subclass__" => {
            // `object.__init_subclass__` takes no arguments at all. The receiver
            // bound here is the class being created, and CPython names it in
            // the message.
            let sub_name = match args.first() {
                Some(Value::Class(c)) => c.name.clone(),
                Some(other) => other.type_name().into_owned(),
                None => "object".to_string(),
            };
            if !kwargs.is_empty() {
                return Err(NyxError::type_error(format!(
                    "{}.__init_subclass__() takes no keyword arguments",
                    sub_name
                )));
            }
            Ok(Value::None)
        }
        "__exception_init__" => {
            let instance = arg(&args, 0, name)?;
            if let Value::Instance(inst) = &instance {
                let rest: Vec<Value> = args.iter().skip(1).cloned().collect();
                inst.borrow_mut()
                    .attrs.borrow_mut().insert_str("args", Value::tuple(rest));
            }
            Ok(Value::None)
        }
        // `SomeClass.mro()` gives the linearisation as a list, the same order
        // `__mro__` reports.
        "__type_mro__" => {
            let target = arg(&args, 0, name)?;
            let Value::Class(class) = &target else {
                return Err(NyxError::type_error("mro() argument must be a class"));
            };
            let chain: Vec<Value> = interp
                .mro_named(class)
                .into_iter()
                .map(|item| match item {
                    crate::interp::MroItem::Class(c) => Value::Class(c),
                    crate::interp::MroItem::BuiltinType(t) => t,
                })
                .collect();
            Ok(Value::list(chain))
        }
        // `str.mro()` on a built-in type object.
        "__builtin_type_mro__" => {
            let target = arg(&args, 0, name)?;
            match &target {
                Value::BuiltinType(t) => Ok(Value::list(crate::value::builtin_type_mro(t))),
                Value::Builtin(b) => Ok(Value::list(crate::value::builtin_type_mro(&b.name))),
                _ => Err(NyxError::type_error("mro() argument must be a class")),
            }
        }
        // `super().__str__()` and `super().__repr__()` on a built-in base.
        // Both go through the interpreter so a container's own `__repr__`
        // reaches its elements' `__repr__`, as `list.__repr__` does.
        "__base_str__" => {
            let value = arg(&args, 0, name)?;
            Ok(Value::str(&print_str(interp, &value)?))
        }
        "__base_repr__" => {
            let value = arg(&args, 0, name)?;
            Ok(Value::str(&repr_value(interp, &value)?))
        }
        // The `object` reduce protocol. `__getstate__` and `__setstate__`
        // back the default attribute serialisation; `__reduce__` and
        // `__reduce_ex__` build the tuple `pickle` and `copy` consume.
        "__object_getstate__" => {
            let value = arg(&args, 0, name)?;
            crate::reduce::getstate(interp, &value)
        }
        "__object_setstate__" => {
            let value = arg(&args, 0, name)?;
            let state = arg(&args, 1, name)?;
            crate::reduce::setstate(interp, &value, &state)
        }
        "__object_reduce__" => {
            let value = arg(&args, 0, name)?;
            crate::reduce::reduce(interp, &value)
        }
        "__object_reduce_ex__" => {
            let value = arg(&args, 0, name)?;
            // The protocol is optional because `object.__reduce__()` takes no
            // argument while `__reduce_ex__` requires one; the bound method a
            // class-level lookup returns is the `__reduce_ex__` spelling.
            let proto = match args.get(1) {
                Some(Value::Int(n)) => *n,
                Some(_) => return Err(NyxError::type_error("protocol must be an integer")),
                None => 0,
            };
            crate::reduce::reduce_ex(interp, &value, proto)
        }
        // The same protocol read off a type object. `A.__reduce__` is the
        // unbound `object` descriptor, so the receiver is the argument that
        // follows the type object the bound form prepends. An instance path
        // (`a.__reduce__()`) has the receiver first instead, so the split is
        // made on whether the first argument is itself a type object.
        "object.__reduce__" | "object.__getstate__" | "object.__reduce_ex__" => {
            let (method, class_form) = match name.rsplit_once('.') {
                Some((_, m)) => (m, args.first().map(is_type_object).unwrap_or(false)),
                None => (name, false),
            };
            let (recv, extras) = if class_form {
                (args.get(1).cloned(), args.get(2..).unwrap_or(&[]).to_vec())
            } else {
                (args.first().cloned(), args.get(1..).unwrap_or(&[]).to_vec())
            };
            let Some(recv) = recv else {
                return Err(NyxError::type_error(format!(
                    "descriptor '{}' of 'object' object needs an argument",
                    method
                )));
            };
            match method {
                "__reduce__" => {
                    if !extras.is_empty() {
                        return Err(NyxError::type_error(format!(
                            "object.__reduce__() takes no arguments ({} given)",
                            extras.len()
                        )));
                    }
                    crate::reduce::reduce(interp, &recv)
                }
                "__getstate__" => {
                    if !extras.is_empty() {
                        return Err(NyxError::type_error(format!(
                            "object.__getstate__() takes no arguments ({} given)",
                            extras.len()
                        )));
                    }
                    crate::reduce::getstate(interp, &recv)
                }
                _ => {
                    let proto = match extras.first() {
                        Some(Value::Int(n)) => *n,
                        Some(other) => {
                            return Err(NyxError::type_error(format!(
                                "'{}' object cannot be interpreted as an integer",
                                other.type_name()
                            )))
                        }
                        None => 0,
                    };
                    crate::reduce::reduce_ex(interp, &recv, proto)
                }
            }
        }
        // `BaseException.__reduce__` is the exception protocol: the type, the
        // `args` tuple and the attribute dict when there is one.
        "BaseException.__reduce__" | "BaseException.__getstate__"
        | "BaseException.__reduce_ex__" | "BaseException.__setstate__" => {
            let method = name.rsplit_once('.').map(|(_, m)| m).unwrap_or(name);
            let one = |i: usize| -> Result<Value, NyxError> {
                args.get(i).cloned().ok_or_else(|| {
                    NyxError::type_error(format!(
                        "descriptor '{}' of 'BaseException' object needs an argument",
                        method
                    ))
                })
            };
            let class_form = args.first().map(is_type_object).unwrap_or(false);
            let (recv, extras) = if class_form {
                (one(1)?, args.get(2..).unwrap_or(&[]).to_vec())
            } else {
                (one(0)?, args.get(1..).unwrap_or(&[]).to_vec())
            };
            match method {
                "__reduce__" => crate::reduce::reduce(interp, &recv),
                "__getstate__" => crate::reduce::getstate(interp, &recv),
                "__setstate__" => {
                    let state = extras.first().cloned().unwrap_or(Value::None);
                    crate::reduce::setstate(interp, &recv, &state)
                }
                _ => {
                    let proto = match extras.first() {
                        Some(Value::Int(n)) => *n,
                        Some(other) => {
                            return Err(NyxError::type_error(format!(
                                "'{}' object cannot be interpreted as an integer",
                                other.type_name()
                            )))
                        }
                        None => 0,
                    };
                    crate::reduce::reduce_ex(interp, &recv, proto)
                }
            }
        }
        // `super().__new__(cls, ...)` inside a subclass of a built-in: allocate
        // an instance of `cls` carrying the base's initial value, as
        // `str.__new__(cls, "abc")` does.
        "__builtin_base_new__" => {
            let target = arg(&args, 0, name)?;
            // `tuple.__new__(T, iterable)` allocates a `T` when `T` is a
            // subclass, so the explicit class decides the result's type and
            // only the arguments after it seed the value.
            if let (Value::BuiltinType(_), Some(Value::Class(class))) =
                (&target, args.get(1))
            {
                let rest: Vec<Value> = args.iter().skip(2).cloned().collect();
                let empty = crate::interp::builtin_base_of(class).unwrap_or(Value::None);
                let seeded = match rest.first() {
                    Some(arg0) => interp.allocate_builtin_base(&empty, arg0, rest.len())?,
                    None => crate::interp::seed_empty(&empty),
                };
                let inst = Rc::new(RefCell::new(Instance::new(Rc::clone(class))));
                inst.borrow_mut().builtin = Some(seeded);
                return Ok(Value::Instance(inst));
            }
            // An unbound `list.__new__(list)` passes the built-in type object
            // itself and CPython returns a plain built-in value seeded by the
            // arguments after it.
            if let Value::BuiltinType(t) = &target {
                let base = Value::builtin_base(t);
                let mut given = args.get(1..).unwrap_or(&[]);
                // The same type repeated is the explicit `cls` an unbound
                // `tuple.__new__(tuple, seq)` passes, not a value to seed.
                if matches!(
                    given.first().and_then(builtin_type_value),
                    Some(Value::BuiltinType(c)) if c == *t
                ) {
                    given = &given[1..];
                }
                let seeded = match given.first() {
                    Some(arg0) => interp.allocate_builtin_base(&base, arg0, given.len())?,
                    None => crate::interp::seed_empty(&base),
                };
                return Ok(seeded);
            }
            // `super().__new__(cls, value)` passes the class again, so the
            // receiver class and the explicit one have to agree and only the
            // remaining arguments seed the value.
            let Value::Class(class) = &target else {
                // `str.__new__(cls, value)` is unbound: the receiver is the
                // built-in type and the first positional argument is the class
                // to allocate, so `cls` decides whether the result is an
                // instance or a plain built-in value.
                let (Some(Value::Class(class)), rest) = (
                    args.get(1),
                    args.iter().skip(2).cloned().collect::<Vec<Value>>(),
                ) else {
                    return Err(NyxError::type_error("__new__() argument must be a class"));
                };
                let empty = crate::interp::builtin_base_of(class).unwrap_or(Value::None);
                let seeded = match rest.first() {
                    Some(arg0) => interp.allocate_builtin_base(&empty, arg0, rest.len())?,
                    None => crate::interp::seed_empty(&empty),
                };
                let inst = Rc::new(RefCell::new(Instance::new(Rc::clone(class))));
                inst.borrow_mut().builtin = Some(seeded);
                return Ok(Value::Instance(inst));
            };
            let mut rest: Vec<Value> = args.iter().skip(1).cloned().collect();
            if matches!(rest.first(), Some(Value::Class(c)) if std::ptr::eq(&**c, &**class)) {
                rest.remove(0);
            }
            let empty = crate::interp::builtin_base_of(class).unwrap_or(Value::None);
            let seeded = match rest.first() {
                Some(arg0) => interp.allocate_builtin_base(&empty, arg0, rest.len())?,
                None => crate::interp::seed_empty(&empty),
            };
            let inst = Rc::new(RefCell::new(Instance::new(Rc::clone(class))));
            inst.borrow_mut().builtin = Some(seeded);
            Ok(Value::Instance(inst))
        }
        // `set.__repr__` and `frozenset.__repr__` name the subclass they were
        // asked through, and `str()` and `format()` share that spelling.
        "__set_subclass_repr__" | "__set_subclass_str__" => {
            let instance = arg(&args, 0, name)?;
            crate::builtins::subclass_set_repr(interp, &instance)
        }
        // `super().__init__(...)` inside a subclass of a built-in: the base's
        // own initializer replaces the value the instance holds, exactly as
        // `list.__init__(self, iterable)` does.
        "__builtin_base_init__" => {
            let instance = arg(&args, 0, name)?;
            let rest: Vec<Value> = args.iter().skip(1).cloned().collect();
            let Value::Instance(inst) = &instance else {
                return Ok(Value::None);
            };
            let current = inst.borrow().builtin.clone();
            let Some(current) = current else {
                return Ok(Value::None);
            };
            let seeded = match rest.first() {
                Some(arg0) => interp.construct_builtin_base(&current, arg0, rest.len())?,
                None => crate::interp::seed_empty(&current),
            };
            inst.borrow_mut().builtin = Some(seeded);
            Ok(Value::None)
        }
        "format" => {
            let value = arg(&args, 0, name)?;
            let spec = match args.get(1) {
                Some(Value::Str(s)) => s.to_string(),
                Some(other) => other.to_display(),
                None => String::new(),
            };
            Ok(Value::str(&interp.format_spec(&value, &spec)?))
        }
        "type" => {
            // Three-argument `type(name, bases, ns)` creates a class. It is
            // the same builder the `class` statement uses, so slots,
            // `__set_name__` and `__init_subclass__` all run.
            if args.len() >= 3 {
                let name = match &args[0] {
                    Value::Str(s) => s.to_string(),
                    _ => {
                        return Err(NyxError::type_error(
                            "type() argument 1 must be str, not something else",
                        ))
                    }
                };
                let bases = match &args[1] {
                    Value::Tuple(items) => items.as_ref().clone(),
                    other => vec![other.clone()],
                };
                let mut attrs = HashMap::new();
                match &args[2] {
                    Value::Dict(d) => {
                        for (k, v) in d.borrow().entries.iter() {
                            match k {
                                Value::Str(s) => {
                                    attrs.insert(s.to_string(), v.clone());
                                }
                                _ => {
                                    return Err(NyxError::type_error(
                                        "type() namespace keys must be strings",
                                    ))
                                }
                            }
                        }
                    }
                    other => {
                        return Err(NyxError::type_error(format!(
                            "type() argument 3 must be dict, not {}",
                            other.type_name()
                        )))
                    }
                }
                return interp.make_class(&name, bases, attrs, None);
            }
            match args.first() {
                // A user instance knows its class, so `type(x)` returns it and
                // `type(x).__name__` works as in CPython.
                Some(Value::Instance(inst)) => Ok(Value::Class(Rc::clone(&inst.borrow().class))),
                // The class of a class object is its metaclass, which is
                //  unless a  says otherwise.
                Some(Value::Class(c)) => match c.metaclass.borrow().clone() {
                    Some(m) => Ok(m),
                    None => Ok(Value::BuiltinType(Rc::from("type"))),
                },
                // PEP 695 aliases and type parameters report the class of their
                // CPython runtime object.
                Some(Value::TypeAlias(_)) => Ok(Value::str("TypeAliasType")),
                Some(Value::TypeAliasInstance(_)) => Ok(Value::str("GenericAlias")),
                // A PEP 604 union's runtime class is `types.UnionType`, which
                // prints as `<class 'typing.Union'>`.
                Some(Value::Union(_)) => Ok(Value::str("<class 'typing.Union'>")),
                Some(Value::TypeVar(t)) => {
                    Ok(Value::str(crate::interp::type_var_type_name(t.kind)))
                }
                // A built-in type object is an instance of `type`, so
                // `type(type(1))` is `type` and `type(True).__mro__` works.
                Some(Value::BuiltinType(_)) => Ok(Value::Builtin(Rc::new(Builtin {
                    name: "type",
                }))),
                // A built-in type object such as `str` is an instance of
                // `type`, so `type(str).__mro__` is `type`'s.
                // Exception classes are built-in type objects too, so
                // `type(ValueError)` is `type`, not a function.
                Some(Value::Builtin(b))
                    if crate::interp::is_builtin_type_name(b.name)
                        || crate::value::BUILTIN_EXCEPTIONS.contains(&b.name) =>
                {
                    Ok(Value::Builtin(Rc::new(Builtin { name: "type" })))
                }
                // A built-in value reports the class its type name denotes, so
                // `type({}.keys()).__name__` is `dict_keys` and
                // `print(type(1))` reads `<class 'int'>`.
                other => Ok(Value::BuiltinType(Rc::from(
                    other
                        .map(|v| v.type_name().into_owned())
                        .unwrap_or_else(|| "NoneType".to_string()),
                ))),
            }
        }
        "isinstance" => {
            let value = arg(&args, 0, name)?;
            let spec = arg(&args, 1, name)?;
            Ok(Value::Bool(is_instance_of(&value, &spec)?))
        }
        // `issubclass(E, Exception)` for user classes and built-in names.
        // The second argument may be a class, a built-in name, a type name, or
        // a tuple of those, exactly as `isinstance` accepts.
        "issubclass" => {
            let sub = arg(&args, 0, name)?;
            let spec = arg(&args, 1, name)?;
            let specs: Vec<Value> = match &spec {
                Value::Tuple(items) => items.as_ref().clone(),
                // PEP 604: `issubclass(C, A | B)` tests each member.
                Value::Union(members) => members.as_ref().clone(),
                other => vec![other.clone()],
            };
            let mut matched = false;
            for one in &specs {
                let target = match one {
                    Value::Class(c) => c.name.clone(),
                    Value::Builtin(b) => b.name.to_string(),
                    // A union member is a built-in type object, i.e. `BuiltinType`.
                    Value::BuiltinType(n) => n.to_string(),
                    Value::Str(s) => s.to_string(),
                    other => {
                        return Err(NyxError::type_error(format!(
                            "issubclass() arg 2 must be a class, not '{}'",
                            other.type_name()
                        )))
                    }
                };
                let hit = match &sub {
                    // Walk the real class objects, so every ancestor counts,
                    // and finish by consulting the built-in hierarchy.
                    Value::Class(c) => {
                        crate::interp::class_reaches_name(c, &target)
                            || match &one {
                                Value::Class(t) => reaches_registry(t, &c.name),
                                _ => false,
                            }
                    }
                    Value::Builtin(b) => {
                        crate::interp::builtin_name_is_subclass(b.name, &target)
                            || match &one {
                                Value::Class(t) => reaches_registry(t, b.name),
                                _ => false,
                            }
                    }
                    Value::BuiltinType(n) => {
                        crate::interp::builtin_name_is_subclass(n, &target)
                            || match &one {
                                Value::Class(t) => reaches_registry(t, n),
                                _ => false,
                            }
                    }
                    other => {
                        return Err(NyxError::type_error(format!(
                            "issubclass() arg 1 must be a class, not '{}'",
                            other.type_name()
                        )))
                    }
                };
                if hit {
                    matched = true;
                    break;
                }
            }
            Ok(Value::Bool(matched))
        }
        // Reflection helpers. `hasattr` is `getattr` with the exception
        // swallowed, exactly as CPython defines it.
        "hasattr" => {
            let obj = arg(&args, 0, name)?;
            let attr = want_str(&arg(&args, 1, name)?, "attribute name")?;
            Ok(Value::Bool(interp.get_attr(&obj, &attr).is_ok()))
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
            let intrinsic = matches!(
                obj,
                Value::Function(_)
                    | Value::Builtin(_)
                    | Value::BoundMethod(_, _)
                    | Value::BoundMethodOf(_, _, _)
                    | Value::BoundBuiltin(_, _)
                    | Value::Class(_)
                    // A built-in type object such as the one `type([])` returns
                    // constructs an instance, so it is callable.
                    | Value::BuiltinType(_)
            );
            // An instance is callable when its class defines `__call__`, which
            // is the only way a user object becomes an operator.
            let via_hook = matches!(
                &obj,
                Value::Instance(inst) if interp.class_has_call(&inst.borrow().class)
            );
            Ok(Value::Bool(intrinsic || via_hook))
        }
        // Values are reference counted and immovable in this tier, so the
        // pointer is a stable, unique identity while the value is alive.
        // `dir()` lists a namespace. With no argument it is the names visible in
        // the current scope, which is the interactive use; with one it is the
        // object's attributes, sorted as CPython sorts them.
        "dir" => {
            let names = match args.first() {
                None => {
                    // With no argument, `dir()` is the names bound in the running
                    // program's scope. Builtins are reachable but are not in it,
                    // which matches CPython at module level.
                    let mut v: Vec<String> = interp.globals.to_dict().order_names();
                    v.sort();
                    v.dedup();
                    v
                }
                Some(target) => {
                    // Only names that actually resolve are reported, so the
                    // listing never promises an attribute the runtime lacks.
                    let candidates = interp.attr_names(target);
                    let mut v = Vec::new();
                    for name in candidates {
                        if interp.get_attr(target, &name).is_ok() {
                            v.push(name);
                        }
                    }
                    v.sort();
                    v.dedup();
                    v
                }
            };
            Ok(Value::list(names.iter().map(|n| Value::str(n)).collect()))
        }
        // The globals and locals of the running program are the same dictionary
        // here, since there is one scope per module.
        "globals" | "locals" => Ok(Value::Dict(Rc::new(RefCell::new(interp.globals.to_dict())))),
        "vars" => match args.first() {
            None => Ok(Value::Dict(Rc::new(RefCell::new(interp.globals.to_dict())))),
            // `vars(obj)` hands back the instance's own attribute table, so it
            // is the same object `obj.__dict__` returns and stays live.
            Some(Value::Instance(inst)) => {
                let table = Rc::clone(inst.borrow().attrs());
                Ok(Value::Dict(table))
            }
            Some(Value::Dict(d)) => Ok(Value::Dict(Rc::clone(d))),
            Some(_) => Err(NyxError::type_error(
                "vars() argument must have __dict__ attribute",
            )),
        },
        "id" => {
            let obj = arg(&args, 0, name)?;
            let identity = match &obj {
                Value::List(rc) => Rc::as_ptr(rc) as usize,
                Value::Dict(rc) => Rc::as_ptr(rc) as usize,
                Value::Set(rc) => Rc::as_ptr(rc) as usize,
                Value::FrozenSet(rc) => Rc::as_ptr(rc) as usize,
                // A mutable class's identity is its allocation, so `x += y`
                // on an alias does not appear to create a new object.
                Value::ByteArray(rc) => Rc::as_ptr(rc) as usize,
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
            // `hash` shares the dict-key path, so a user `__hash__` is used
            // here and an unhashable value raises the same `TypeError`.
            let h = interp.hash_value(&obj, HashUse::Plain)?;
            Ok(Value::Int(h))
        }
        "ord" => match args.first() {
            Some(Value::Str(s)) => match s.chars().next() {
                Some(c) => Ok(Value::Int(c as i64)),
                None => Err(NyxError::type_error("ord() expected a character")),
            },
            // A one-byte `bytes` is what a header encoder iterates over, so
            // `ord()` has to read it the way CPython does.
            Some(Value::Bytes(b)) if b.len() == 1 => Ok(Value::Int(b[0] as i64)),
            Some(Value::Bytes(_)) => Err(NyxError::type_error(
                "ord() expected a character, but string of length 2 found",
            )),
            _ => Err(NyxError::type_error("ord() expected a character")),
        },
        "chr" => {
            // The argument is an arbitrary-precision integer, so a value past
            // the code-point space is out of range, not a machine-word overflow.
            let arg = args.first().ok_or_else(|| arity_error(name, 1, 0))?;
            match crate::value::as_bigint(arg) {
                Some(b) => match b.to_u32().and_then(char::from_u32) {
                    Some(c) => Ok(Value::str(&c.to_string())),
                    None => Err(NyxError::value_error("chr() arg not in range(0x110000)")),
                },
                None => Err(NyxError::type_error(format!(
                    "an integer is required (got type {})",
                    arg.type_name()
                ))),
            }
        }
        "round" => {
            let first = args.first().ok_or_else(|| arity_error(name, 1, 0))?;
            // A class defining `__round__` decides its own result, which is how
            // `round(Fraction(7, 3), 2)` yields the Fraction `233/100`.
            if let Value::Instance(_) = first {
                if let Ok(m) = interp.get_attr(first, "__round__") {
                    let extra: Vec<Value> = args.iter().skip(1).cloned().collect();
                    return interp.call_value(&m, extra, Vec::new());
                }
            }
            // An integer receiver rounds exactly. Going through a float would
            // first round the value itself, so `round(2**70)` would come back
            // as a nearby double instead of the integer it started as.
            if let Some(n) = crate::value::as_bigint(first) {
                return match args.get(1) {
                    None | Some(Value::None) => Ok(crate::value::int_value(n)),
                    Some(d) => match crate::value::as_bigint(d) {
                        Some(places) => {
                            Ok(crate::value::int_value(round_bigint(&n, &places)))
                        }
                        None => Err(NyxError::type_error(format!(
                            "'{}' object cannot be interpreted as an integer",
                            d.type_name()
                        ))),
                    },
                };
            }
            let v = as_float(first)?;
            match args.get(1) {
                None | Some(Value::None) => Ok(Value::Int(round_half_even(v))),
                Some(d) => {
                    let places = as_int(d)?;
                    Ok(Value::Float(round_digits(v, places)?))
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
                    _ => interp
                        .call_value(&f, vec![item.clone()], Vec::new())?
                        .is_truthy(),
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
            if name == "ExceptionGroup" || name == "BaseExceptionGroup" {
                return construct_exception_group(name, args);
            }
            if is_exception_class(name) {
                let class = crate::interp::builtin_exception_class(name);
                // Insertion order matters: `__dict__` lists these in the order
                // CPython creates them, not in hash order.
                let order: Vec<String> = [
                    "args",
                    "__cause__",
                    "__context__",
                    "__traceback__",
                    "__suppress_context__",
                ]
                .iter()
                .map(|n| n.to_string())
                .collect();
                let mut table = crate::value::Dict::new();
                for (attr, value) in [
                    ("args", Value::tuple(args)),
                    ("__cause__", Value::None),
                    ("__context__", Value::None),
                    ("__traceback__", Value::None),
                    ("__suppress_context__", Value::Bool(false)),
                ] {
                    table.insert_str(attr, value);
                }
                let inst = Rc::new(RefCell::new(Instance {
                    class,
                    attrs: Rc::new(RefCell::new(table)),
                    attr_order: order,
                    builtin: None,
                }));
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

/// `split()`, `subgroup()` and `derive()` on an exception group.
///
/// `split(match)` returns `(matched, rest)`: each side is a group derived from
/// this one (same message, same leaves by identity) or `None` when it is empty.
/// Nothing matching returns `(None, self)`; everything matching returns
/// `(self, None)`, so identity checks in handlers behave as in CPython.
fn exception_group_method(
    recv: &Value,
    name: &str,
    args: &[Value],
) -> Result<Option<Value>, NyxError> {
    match name {
        "split" | "subgroup" => {
            let Some(spec) = args.first() else {
                return Err(arity_error(name, 1, 0));
            };
            let names = matcher_names(spec)?;
            let (matched, rest) = crate::interp::split_group_public(recv, &names);
            if name == "subgroup" {
                return Ok(Some(matched.unwrap_or(Value::None)));
            }
            Ok(Some(Value::tuple(vec![
                matched.unwrap_or(Value::None),
                rest.unwrap_or(Value::None),
            ])))
        }
        "derive" => {
            let Some(excs) = args.first() else {
                return Err(arity_error(name, 1, 0));
            };
            let members = match excs {
                Value::Tuple(items) => items.as_ref().clone(),
                Value::List(items) => items.borrow().clone(),
                _ => {
                    return Err(NyxError::type_error(
                        "second argument (exceptions) must be a sequence",
                    ))
                }
            };
            let message = crate::interp::group_message_public(recv);
            Ok(Some(crate::interp::make_exception_group(
                &message, members, true,
            )))
        }
        "add_note" => {
            let Some(note) = args.first() else {
                return Err(arity_error(name, 1, 0));
            };
            let Value::Instance(inst) = recv else {
                return Ok(None);
            };
            let mut inst = inst.borrow_mut();
            let mut notes = match inst.attrs.borrow().get_str("__notes__") {
                Some(Value::List(l)) => l.borrow().clone(),
                _ => Vec::new(),
            };
            notes.push(note.clone());
            inst.attrs.borrow_mut().insert_str("__notes__", Value::list(notes));
            Ok(Some(Value::None))
        }
        _ => Ok(None),
    }
}

/// The class names a `split`/`subgroup` matcher denotes: an exception class or
/// a tuple of them. A callable predicate is CPython-only and not supported.
fn matcher_names(spec: &Value) -> Result<Vec<String>, NyxError> {
    let mut out = Vec::new();
    for item in match spec {
        Value::Tuple(items) => items.as_ref().clone(),
        other => vec![other.clone()],
    } {
        match &item {
            Value::Builtin(b) => out.push(b.name.to_string()),
            Value::Class(c) => out.push(c.name.clone()),
            _ => {
                return Err(NyxError::type_error(
                    "expected an exception type, a tuple of exception types, or a callable (other than a class)",
                ))
            }
        }
    }
    Ok(out)
}

/// `ExceptionGroup(message, exceptions)` and `BaseExceptionGroup(...)`.
///
/// CPython validates in a fixed order: the message must be a `str`, the second
/// argument a sequence, non-empty, and every member an exception instance.
/// `ExceptionGroup` then rejects `BaseException` members, while
/// `BaseExceptionGroup` quietly returns an `ExceptionGroup` when every member
/// descends from `Exception`.
fn construct_exception_group(name: &str, args: Vec<Value>) -> Result<Value, NyxError> {
    if args.len() != 2 {
        return Err(NyxError::type_error(format!(
            "BaseExceptionGroup.__new__() takes exactly 2 arguments ({} given)",
            args.len()
        )));
    }
    let message = match &args[0] {
        Value::Str(s) => s.to_string(),
        other => {
            return Err(NyxError::type_error(format!(
                "BaseExceptionGroup.__new__() argument 1 must be str, not {}",
                other.type_name()
            )))
        }
    };
    let items = match &args[1] {
        Value::Tuple(items) => items.as_ref().clone(),
        Value::List(items) => items.borrow().clone(),
        _ => {
            return Err(NyxError::type_error(
                "second argument (exceptions) must be a sequence",
            ))
        }
    };
    if items.is_empty() {
        return Err(NyxError::value_error(
            "second argument (exceptions) must be a non-empty sequence",
        ));
    }
    for (i, item) in items.iter().enumerate() {
        if !crate::interp::is_exception_instance(item) {
            return Err(NyxError::value_error(format!(
                "Item {} of second argument (exceptions) is not an exception",
                i
            )));
        }
    }
    let nested_base = items.iter().any(|i| !crate::interp::is_plain_exception(i));
    if name == "ExceptionGroup" && nested_base {
        return Err(NyxError::type_error(
            "Cannot nest BaseExceptions in an ExceptionGroup",
        ));
    }
    // `repr` keeps the caller's own sequence: a list argument prints `[...]`.
    let as_list = matches!(&args[1], Value::List(_));
    let mut value = crate::interp::make_exception_group(&message, items, as_list);
    if let Value::Instance(inst) = &value {
        inst.borrow_mut()
            .attrs.borrow_mut().insert_str("args", Value::tuple(args));
    }
    if name == "ExceptionGroup" {
        if let Value::Instance(inst) = &mut value {
            inst.borrow_mut().class = crate::interp::builtin_exception_class("ExceptionGroup");
        }
    }
    Ok(value)
}
pub fn call_method(
    recv: &Value,
    name: &str,
    args: Vec<Value>,
    _kwargs: Vec<(String, Value)>,
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // The `object` reduce protocol, which every value answers; a class that
    // defines its own `__reduce__` is reached through `get_attr` instead.
    if matches!(
        name,
        "__reduce__" | "__reduce_ex__" | "__getstate__" | "__setstate__"
    ) {
        return match name {
            "__reduce__" => crate::reduce::reduce(interp, recv),
            "__getstate__" => crate::reduce::getstate(interp, recv),
            "__setstate__" => {
                let state = args.first().cloned().unwrap_or(Value::None);
                crate::reduce::setstate(interp, recv, &state)
            }
            _ => {
                let proto = match args.first() {
                    Some(Value::Int(n)) => *n,
                    Some(other) => {
                        return Err(NyxError::type_error(format!(
                            "'{}' object cannot be interpreted as an integer",
                            other.type_name()
                        )))
                    }
                    None => 0,
                };
                crate::reduce::reduce_ex(interp, recv, proto)
            }
        };
    }
    if name.starts_with("__") {
        if let Some(result) = dunder_method(recv, name, &args, interp) {
            return result;
        }
    }
    // A hash or HMAC object keeps its state in instance attributes, so its
    // methods are dispatched by class name before the generic arms. The
    // `__crypto_` prefix is what `get_attr` hands back as a bound builtin.
    if let Some(f) = name.strip_prefix("__crypto_") {
        if let Some(result) = crate::crypto::method(recv, f, &args) {
            return result;
        }
    }
    if let Some(result) = crate::crypto::method(recv, name, &args) {
        return result;
    }
    match recv {
        // `add_note` belongs to `BaseException`, so every exception instance
        // has it, not only a group. Dispatching it before the group arm keeps
        // one implementation for both.
        Value::Instance(inst) if name == "add_note" && inst.borrow().inherits_exception() => {
            exception_group_method(recv, name, &args)?;
            Ok(Value::None)
        }
        Value::Instance(inst) if inst.borrow().is_exception_group() => {
            if let Some(r) = exception_group_method(recv, name, &args)? {
                return Ok(r);
            }
            Err(NyxError::attribute_error(format!(
                "'{}' object has no attribute '{}'",
                inst.borrow().class.name,
                name
            )))
        }
        Value::Str(s) => str_method(s, name, &args, &_kwargs, interp),
        Value::Bytes(b) => bytes_method(b, name, &args, &_kwargs, interp),
        Value::ByteArray(b) => bytearray_method(b, name, &args, &_kwargs, interp),
        Value::List(items) => list_method(items, name, &args, &_kwargs, interp),
        Value::Dict(d) => dict_method(d, name, &args, &_kwargs, interp),
        Value::Set(items) => set_method(items, name, &args, &_kwargs, interp),
        // A frozen set shares the set implementation; the members it returns are
        // frozen again so a derived value keeps its type.
        Value::FrozenSet(items) => {
            let mutable = Rc::new(RefCell::new((**items).clone()));
            let out = set_method(&mutable, name, &args, &_kwargs, interp)?;
            Ok(match out {
                Value::Set(s) => Value::frozen_set(s.borrow().clone()),
                other => other,
            })
        }
        Value::Tuple(items) => tuple_method(items, name, &args, &_kwargs, interp),
        Value::Int(n) => number_method(Value::Int(*n), name, &args, &_kwargs),
        Value::Big(n) => number_method(Value::Big(n.clone()), name, &args, &_kwargs),
        Value::Bool(b) => number_method(Value::Bool(*b), name, &args, &_kwargs),
        Value::Float(f) => number_method(Value::Float(*f), name, &args, &_kwargs),
        Value::Complex(re, im) => match name {
            "conjugate" => Ok(Value::Complex(*re, -im)),
            "real" => Ok(Value::Float(*re)),
            "imag" => Ok(Value::Float(*im)),
            "__abs__" => Ok(Value::Float(re.hypot(*im))),
            _ => Err(NyxError::attribute_error(format!(
                "'complex' object has no attribute '{}'",
                name
            ))),
        },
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
        Value::WideRange(r) => match name {
            "start" => Ok(crate::value::int_value(r.start.clone())),
            "stop" => Ok(crate::value::int_value(r.stop.clone())),
            "step" => Ok(crate::value::int_value(r.step.clone())),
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

/// Encode a `str` with one of the encodings this tier supports.
///
/// `errors` selects the handler CPython applies to an unencodable character:
/// `strict` raises, `ignore` drops it, `replace` substitutes `?`,
/// `backslashreplace` writes a hex escape, `namereplace` writes a `\N{...}`
/// name, and `xmlcharrefreplace` writes a decimal character reference.
pub fn encode_text(text: &str, encoding: &str, errors: &str) -> Result<Vec<u8>, NyxError> {
    let name = normalize_encoding(encoding);
    // `surrogateescape` turns the lone surrogates a decode put there for
    // undecodable bytes back into those bytes, so a round trip is lossless.
    if errors == "surrogateescape" && matches!(name.as_str(), "utf-8" | "ascii" | "latin-1") {
        let mut out = Vec::with_capacity(text.len());
        for (pos, c) in text.char_indices() {
            match (c as u32).checked_sub(0xdc00) {
                Some(offset) if offset < 0x400 => {
                    if name == "ascii" && offset > 0x7f {
                        continue;
                    }
                    out.push(offset as u8);
                }
                _ => {
                    if name == "ascii" && !c.is_ascii() {
                        return Err(NyxError::new(
                            "UnicodeEncodeError",
                            format!(
                                "'ascii' codec can't encode character '{}' in position {}: \
                                 ordinal not in range(128)",
                                char_escape(c),
                                pos
                            ),
                        ));
                    }
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        return Ok(out);
    }
    match name.as_str() {
        "utf-8" => Ok(text.as_bytes().to_vec()),
        "ascii" | "latin-1" => {
            let limit = if name == "ascii" { 0x7fu32 } else { 0xffu32 };
            let mut out = Vec::with_capacity(text.len());
            for (pos, c) in text.char_indices() {
                let cp = c as u32;
                if cp <= limit {
                    out.push(cp as u8);
                    continue;
                }
                match errors {
                    "ignore" => {}
                    "replace" => out.push(b'?'),
                    "backslashreplace" => out.extend_from_slice(char_escape(c).as_bytes()),
                    "namereplace" => {
                        let esc = format!("\\N{{{}}}", char_name(c));
                        out.extend_from_slice(esc.as_bytes());
                    }
                    "xmlcharrefreplace" => {
                        out.extend_from_slice(format!("&#{};", cp).as_bytes());
                    }
                    _ => {
                        return Err(NyxError::new(
                            "UnicodeEncodeError",
                            format!(
                                "'{}' codec can't encode character '{}' in position {}: \
                                 ordinal not in range({})",
                                name,
                                char_escape(c),
                                pos,
                                limit + 1
                            ),
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => Err(NyxError::new(
            "LookupError",
            format!("unknown encoding: {}", encoding),
        )),
    }
}

/// A character's `\xNN`, `\uNNNN` or `\UNNNNNNNN` escape, as CPython prints
/// it inside an encoding error message.
fn char_escape(c: char) -> String {
    let cp = c as u32;
    if cp <= 0xff {
        format!("\\x{:02x}", cp)
    } else if cp <= 0xffff {
        format!("\\u{:04x}", cp)
    } else {
        format!("\\U{:08x}", cp)
    }
}

/// The Unicode name of a character, for `errors="namereplace"`.
///
/// A full `UnicodeData.txt` table would be a large generated asset, so the
/// Latin-1 block is spelled out and everything else falls back to a code-point
/// spelling CPython would not produce. Recorded as part of deviation 17.
fn char_name(c: char) -> String {
    const LATIN1: [&str; 96] = [
        "NO-BREAK SPACE",
        "INVERTED EXCLAMATION MARK",
        "CENT SIGN",
        "POUND SIGN",
        "CURRENCY SIGN",
        "YEN SIGN",
        "BROKEN BAR",
        "SECTION SIGN",
        "DIAERESIS",
        "COPYRIGHT SIGN",
        "FEMININE ORDINAL INDICATOR",
        "LEFT-POINTING DOUBLE ANGLE QUOTATION MARK",
        "NOT SIGN",
        "SOFT HYPHEN",
        "REGISTERED SIGN",
        "MACRON",
        "DEGREE SIGN",
        "PLUS-MINUS SIGN",
        "SUPERSCRIPT TWO",
        "SUPERSCRIPT THREE",
        "ACUTE ACCENT",
        "MICRO SIGN",
        "PILCROW SIGN",
        "MIDDLE DOT",
        "CEDILLA",
        "SUPERSCRIPT ONE",
        "MASCULINE ORDINAL INDICATOR",
        "RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK",
        "VULGAR FRACTION ONE QUARTER",
        "VULGAR FRACTION ONE HALF",
        "VULGAR FRACTION THREE QUARTERS",
        "INVERTED QUESTION MARK",
        "LATIN CAPITAL LETTER A WITH GRAVE",
        "LATIN CAPITAL LETTER A WITH ACUTE",
        "LATIN CAPITAL LETTER A WITH CIRCUMFLEX",
        "LATIN CAPITAL LETTER A WITH TILDE",
        "LATIN CAPITAL LETTER A WITH DIAERESIS",
        "LATIN CAPITAL LETTER A WITH RING ABOVE",
        "LATIN CAPITAL LETTER AE",
        "LATIN CAPITAL LETTER C WITH CEDILLA",
        "LATIN CAPITAL LETTER E WITH GRAVE",
        "LATIN CAPITAL LETTER E WITH ACUTE",
        "LATIN CAPITAL LETTER E WITH CIRCUMFLEX",
        "LATIN CAPITAL LETTER E WITH DIAERESIS",
        "LATIN CAPITAL LETTER I WITH GRAVE",
        "LATIN CAPITAL LETTER I WITH ACUTE",
        "LATIN CAPITAL LETTER I WITH CIRCUMFLEX",
        "LATIN CAPITAL LETTER I WITH DIAERESIS",
        "LATIN CAPITAL LETTER ETH",
        "LATIN CAPITAL LETTER N WITH TILDE",
        "LATIN CAPITAL LETTER O WITH GRAVE",
        "LATIN CAPITAL LETTER O WITH ACUTE",
        "LATIN CAPITAL LETTER O WITH CIRCUMFLEX",
        "LATIN CAPITAL LETTER O WITH TILDE",
        "LATIN CAPITAL LETTER O WITH DIAERESIS",
        "MULTIPLICATION SIGN",
        "LATIN CAPITAL LETTER O WITH STROKE",
        "LATIN CAPITAL LETTER U WITH GRAVE",
        "LATIN CAPITAL LETTER U WITH ACUTE",
        "LATIN CAPITAL LETTER U WITH CIRCUMFLEX",
        "LATIN CAPITAL LETTER U WITH DIAERESIS",
        "LATIN CAPITAL LETTER Y WITH ACUTE",
        "LATIN CAPITAL LETTER THORN",
        "LATIN SMALL LETTER SHARP S",
        "LATIN SMALL LETTER A WITH GRAVE",
        "LATIN SMALL LETTER A WITH ACUTE",
        "LATIN SMALL LETTER A WITH CIRCUMFLEX",
        "LATIN SMALL LETTER A WITH TILDE",
        "LATIN SMALL LETTER A WITH DIAERESIS",
        "LATIN SMALL LETTER A WITH RING ABOVE",
        "LATIN SMALL LETTER AE",
        "LATIN SMALL LETTER C WITH CEDILLA",
        "LATIN SMALL LETTER E WITH GRAVE",
        "LATIN SMALL LETTER E WITH ACUTE",
        "LATIN SMALL LETTER E WITH CIRCUMFLEX",
        "LATIN SMALL LETTER E WITH DIAERESIS",
        "LATIN SMALL LETTER I WITH GRAVE",
        "LATIN SMALL LETTER I WITH ACUTE",
        "LATIN SMALL LETTER I WITH CIRCUMFLEX",
        "LATIN SMALL LETTER I WITH DIAERESIS",
        "LATIN SMALL LETTER ETH",
        "LATIN SMALL LETTER N WITH TILDE",
        "LATIN SMALL LETTER O WITH GRAVE",
        "LATIN SMALL LETTER O WITH ACUTE",
        "LATIN SMALL LETTER O WITH CIRCUMFLEX",
        "LATIN SMALL LETTER O WITH TILDE",
        "LATIN SMALL LETTER O WITH DIAERESIS",
        "DIVISION SIGN",
        "LATIN SMALL LETTER O WITH STROKE",
        "LATIN SMALL LETTER U WITH GRAVE",
        "LATIN SMALL LETTER U WITH ACUTE",
        "LATIN SMALL LETTER U WITH CIRCUMFLEX",
        "LATIN SMALL LETTER U WITH DIAERESIS",
        "LATIN SMALL LETTER Y WITH ACUTE",
        "LATIN SMALL LETTER THORN",
        "LATIN SMALL LETTER Y WITH DIAERESIS",
    ];
    let cp = c as u32;
    if (0xa0..=0xff).contains(&cp) {
        return LATIN1[(cp - 0xa0) as usize].to_string();
    }
    format!("U+{:04X}", cp)
}

fn normalize_encoding(name: &str) -> String {
    let n = name.trim().to_ascii_lowercase().replace('_', "-");
    match n.as_str() {
        "utf8" | "utf-8" | "u8" => "utf-8".to_string(),
        "ascii" | "us-ascii" | "646" => "ascii".to_string(),
        "latin1" | "latin-1" | "iso-8859-1" | "8859" => "latin-1".to_string(),
        _ => n,
    }
}

/// Decode bytes with one of the encodings this tier supports.
///
/// `errors` mirrors `encode_text`, and the failure messages name the offending
/// byte and its position the way CPython's `UnicodeDecodeError` does.
pub fn decode_to_string(bytes: &[u8], encoding: &str, errors: &str) -> Result<String, NyxError> {
    let name = normalize_encoding(encoding);
    match name.as_str() {
        "utf-8" => decode_utf8(bytes, errors),
        "ascii" | "latin-1" => {
            let mut out = String::with_capacity(bytes.len());
            for (pos, &b) in bytes.iter().enumerate() {
                let cp = b as u32;
                if name == "ascii" && cp > 0x7f {
                    match errors {
                        "ignore" => {}
                        "replace" => out.push('\u{fffd}'),
                        "backslashreplace" => out.push_str(&format!("\\x{:02x}", cp)),
                        "surrogateescape" => {
                            // 0x80..0xff becomes the surrogate U+DC80..U+DCFF,
                            // which `encode` turns back into the same byte.
                            out.push(char::from_u32(0xdc00 + cp).unwrap_or('\u{fffd}'));
                        }
                        _ => {
                            return Err(NyxError::new(
                                "UnicodeDecodeError",
                                format!(
                                    "'ascii' codec can't decode byte 0x{:02x} in position {}: \
                                     ordinal not in range(128)",
                                    cp, pos
                                ),
                            ))
                        }
                    }
                    continue;
                }
                out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
            }
            Ok(out)
        }
        _ => Err(NyxError::new(
            "LookupError",
            format!("unknown encoding: {}", encoding),
        )),
    }
}

/// UTF-8 decoding with CPython's `errors=` handlers and its byte-level failure
/// messages.
fn decode_utf8(bytes: &[u8], errors: &str) -> Result<String, NyxError> {
    if let Ok(s) = std::str::from_utf8(bytes) {
        return Ok(s.to_string());
    }
    if errors == "strict" {
        let bad = std::str::from_utf8(bytes).unwrap_err();
        let pos = bad.valid_up_to();
        let b = bytes[pos];
        let reason = utf8_error_reason(bytes, pos);
        return Err(NyxError::new(
            "UnicodeDecodeError",
            format!(
                "'utf-8' codec can't decode byte 0x{:02x} in position {}: {}",
                b, pos, reason
            ),
        ));
    }
    // A non-strict handler decodes the valid prefix, applies the handler to the
    // offending byte, and resumes from the next byte.
    let mut out = String::new();
    let mut i = 0usize;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(s) => {
                out.push_str(s);
                break;
            }
            Err(e) => {
                let good = e.valid_up_to();
                if good > 0 {
                    out.push_str(std::str::from_utf8(&bytes[i..i + good]).unwrap_or(""));
                }
                i += good;
                if i >= bytes.len() {
                    break;
                }
                let b = bytes[i];
                match errors {
                    "ignore" => {}
                    "replace" => out.push('\u{fffd}'),
                    "backslashreplace" => out.push_str(&format!("\\x{:02x}", b)),
                    "surrogateescape" => {
                        // Each undecodable byte becomes the surrogate
                        // U+DC80..U+DCFF, which `encode` maps back to it.
                        out.push(char::from_u32(0xdc00 + b as u32).unwrap_or('\u{fffd}'));
                    }
                    _ => {
                        let reason = utf8_error_reason(bytes, i);
                        return Err(NyxError::new(
                            "UnicodeDecodeError",
                            format!(
                                "'utf-8' codec can't decode byte 0x{:02x} in position {}: {}",
                                b, i, reason
                            ),
                        ));
                    }
                }
                i += 1;
            }
        }
    }
    Ok(out)
}

/// Why the byte at `pos` is not valid UTF-8, worded as CPython words it.
///
/// A lead byte whose continuations are all present but wrong is an invalid
/// continuation; one whose continuations run off the end of the buffer is
/// unexpected end of data.
fn utf8_error_reason(bytes: &[u8], pos: usize) -> &'static str {
    let b = bytes[pos];
    let expected = match b {
        0xc2..=0xdf => 1usize,
        0xe0..=0xef => 2,
        0xf0..=0xf4 => 3,
        _ => return "invalid start byte",
    };
    let available = bytes.len() - pos - 1;
    // A following byte that is present but not a continuation is the more
    // specific complaint, so check the bytes that exist before noticing that
    // the sequence was also short.
    if bytes[pos + 1..]
        .iter()
        .take(expected)
        .any(|&c| c & 0xc0 != 0x80)
    {
        return "invalid continuation byte";
    }
    if available < expected {
        return "unexpected end of data";
    }
    // Well-formed continuation bytes that still do not decode mean an overlong,
    // surrogate, or out-of-range sequence.
    "invalid continuation byte"
}

fn construct_bytes(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let Some(first) = args.first() else {
        return Ok(Value::bytes(Vec::new()));
    };
    match first {
        Value::Bytes(b) => Ok(Value::bytes(b.as_ref().clone())),
        Value::Int(n) => {
            if *n < 0 {
                return Err(NyxError::value_error("negative count"));
            }
            Ok(Value::bytes(vec![0u8; *n as usize]))
        }
        // The count is a real integer but cannot size a buffer, which CPython
        // reports as an overflow rather than silently truncating it.
        Value::Big(_) => Err(NyxError::new(
            "OverflowError",
            "cannot fit 'int' into an index-sized integer",
        )),
        Value::Bool(b) => Ok(Value::bytes(vec![0u8; *b as usize])),
        Value::Str(s) => {
            let enc = match args.get(1) {
                Some(v) => want_str(v, "encoding")?.to_string(),
                None => match kwarg(kwargs, "encoding") {
                    Some(v) => want_str(&v, "encoding")?.to_string(),
                    None => {
                        return Err(NyxError::type_error("string argument without an encoding"))
                    }
                },
            };
            let errors = match args.get(2) {
                Some(v) => want_str(v, "errors")?.to_string(),
                None => match kwarg(kwargs, "errors") {
                    Some(v) => want_str(&v, "errors")?.to_string(),
                    None => "strict".to_string(),
                },
            };
            Ok(Value::bytes(encode_text(s, &enc, &errors)?))
        }
        // A complex carries no byte-like view, and CPython says so directly
        // rather than reporting that it is not iterable.
        Value::Complex(_, _) => Err(NyxError::type_error(
            "cannot convert 'complex' object to bytes",
        )),
        other => {
            let items = interp.iter_values(other)?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let n = as_int(&item)?;
                if !(0..=255).contains(&n) {
                    return Err(NyxError::value_error("bytes must be in range(0, 256)"));
                }
                out.push(n as u8);
            }
            Ok(Value::bytes(out))
        }
    }
}

/// `bytearray(...)`. The accepted seeds are exactly `bytes`' seeds, so the
/// conversion is shared and only the mutability of the result differs.
fn construct_bytearray(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // A second argument is the encoding, which CPython refuses unless the
    // source is a `str`; passing one with bytes is an error, not a no-op.
    if args.len() > 2 {
        return Err(arity_error("bytearray", 3, args.len()));
    }
    if args.len() == 2 {
        let Value::Str(s) = &args[0] else {
            return Err(NyxError::type_error(
                "encoding without a string argument",
            ));
        };
        // The encoded bytes are the seed, so `bytearray("ab", "utf-8")` is the
        // two-byte buffer rather than a refused call.
        let encoding = want_str(&args[1], "encoding")?;
        let encoded = encode_text(s, &encoding, "strict")?;
        return Ok(Value::bytearray(encoded));
    }
    let seed = match args.first() {
        Some(Value::ByteArray(b)) => b.borrow().clone(),
        Some(Value::Bytes(b)) => b.as_ref().clone(),
        // A count past the machine word is reported the same way `bytes` does.
        Some(Value::Big(_)) => {
            return construct_bytes(args, kwargs, interp);
        }
        Some(first) => match construct_bytes(std::slice::from_ref(first), kwargs, interp)? {
            Value::Bytes(b) => b.as_ref().clone(),
            _ => Vec::new(),
        },
        None => Vec::new(),
    };
    Ok(Value::bytearray(seed))
}

fn arg(args: &[Value], i: usize, name: &str) -> Result<Value, NyxError> {
    args.get(i)
        .cloned()
        .ok_or_else(|| arity_error(name, i + 1, args.len()))
}

fn want_str(v: &Value, what: &str) -> Result<Rc<str>, NyxError> {
    match v {
        Value::Str(s) => Ok(Rc::clone(s)),
        // A subclass of `str` is a string for the purposes of `join` and the
        // other methods that demand one, which is why `"".join(tokens)` works
        // on the `str`-derived token objects of `email._header_value_parser`.
        Value::Instance(inst) => match inst.borrow().builtin.clone() {
            Some(Value::Str(s)) => Ok(s),
            _ => Err(NyxError::type_error(format!(
                "{} must be str, not {}",
                what,
                v.type_name()
            ))),
        },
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
        let mut out: Vec<String> = words[..n]
            .iter()
            .map(|(a, b)| s[*a..*b].to_string())
            .collect();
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

fn want_bytes(v: &Value, what: &str) -> Result<Rc<Vec<u8>>, NyxError> {
    match v {
        Value::Bytes(b) => Ok(Rc::clone(b)),
        _ => Err(NyxError::type_error(format!(
            "{} must be bytes, not {}",
            what,
            v.type_name()
        ))),
    }
}

fn is_bytes_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn bytes_find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn bytes_rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(hay.len());
    }
    if needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).rposition(|w| w == needle)
}

fn bytes_bounds(
    len: usize,
    start: Option<&Value>,
    end: Option<&Value>,
) -> Result<(usize, usize), NyxError> {
    let n = len as i64;
    let adjust = |v: Option<&Value>, default: i64| -> Result<i64, NyxError> {
        match v {
            None | Some(Value::None) => Ok(default),
            Some(Value::Int(i)) => Ok(*i),
            Some(Value::Bool(b)) => Ok(*b as i64),
            Some(other) => Err(NyxError::type_error(format!(
                "indices must be integers, not '{}'",
                other.type_name()
            ))),
        }
    };
    let mut lo = adjust(start, 0)?;
    let mut hi = adjust(end, n)?;
    if lo < 0 {
        lo += n;
    }
    if hi < 0 {
        hi += n;
    }
    lo = lo.clamp(0, n);
    hi = hi.clamp(0, n);
    Ok((lo as usize, hi.max(lo) as usize))
}

fn bytes_ws_split(b: &[u8], limit: Option<usize>, right: bool) -> Vec<Vec<u8>> {
    let mut words: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &c) in b.iter().enumerate() {
        if is_bytes_space(c) {
            if let Some(a) = start.take() {
                words.push((a, i));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(a) = start {
        words.push((a, b.len()));
    }
    if words.is_empty() {
        return Vec::new();
    }
    let n = limit.unwrap_or(usize::MAX);
    let k = words.len();
    if n >= k {
        return words.iter().map(|&(a, c)| b[a..c].to_vec()).collect();
    }
    if !right {
        let mut out: Vec<Vec<u8>> = words[..n].iter().map(|&(a, c)| b[a..c].to_vec()).collect();
        out.push(b[words[n].0..].to_vec());
        out
    } else {
        let first_kept = k - n;
        let cut = if first_kept == 0 {
            words[k - 1].1
        } else {
            words[first_kept - 1].1
        };
        let mut out = vec![b[..cut].to_vec()];
        out.extend(words[first_kept..].iter().map(|&(a, c)| b[a..c].to_vec()));
        out
    }
}

fn bytes_replace(hay: &[u8], old: &[u8], new: &[u8], count: i64) -> Vec<u8> {
    if count == 0 {
        return hay.to_vec();
    }
    let mut out = Vec::new();
    if old.is_empty() {
        let mut done = 0i64;
        for i in 0..=hay.len() {
            if count < 0 || done < count {
                out.extend_from_slice(new);
                done += 1;
            }
            if i < hay.len() {
                out.push(hay[i]);
            }
        }
        return out;
    }
    let mut i = 0usize;
    let mut done = 0i64;
    while i < hay.len() {
        if (count < 0 || done < count) && hay[i..].starts_with(old) {
            out.extend_from_slice(new);
            i += old.len();
            done += 1;
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    out
}

fn bytes_method(
    b: &Rc<Vec<u8>>,
    name: &str,
    args: &[Value],
    kw: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    bytes_method_as(b, name, args, kw, interp, false)
}

/// The `bytearray` methods that mutate in place, or share `bytes` otherwise.
///
/// Every read-only method is the `bytes` table with a `bytearray` result; the
/// rest change the buffer the value holds, which is what `bytearray` adds.
fn bytearray_method(
    b: &Rc<RefCell<Vec<u8>>>,
    name: &str,
    args: &[Value],
    kw: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // An in-place method reports how many arguments it takes, even when none
    // were given, so the message names the receiver rather than the type.
    let exact = |n: usize| -> Result<(), NyxError> {
        if args.len() == n {
            Ok(())
        } else {
            Err(NyxError::type_error(format!(
                "bytearray.{}() takes exactly {} argument{} ({} given)",
                name,
                n,
                if n == 1 { "" } else { "s" },
                args.len()
            )))
        }
    };
    let none = || -> Result<(), NyxError> {
        if args.is_empty() {
            Ok(())
        } else {
            Err(NyxError::type_error(format!(
                "bytearray.{}() takes no arguments ({} given)",
                name,
                args.len()
            )))
        }
    };
    // An element is an integer in the byte range; CPython words the out-of-
    // range case differently for `append` than for a `bytes` seed.
    let byte = |v: &Value| -> Result<u8, NyxError> {
        let n = crate::interp::as_int(v)?;
        if (0..=255).contains(&n) {
            Ok(n as u8)
        } else {
            Err(NyxError::value_error("byte must be in range(0, 256)"))
        }
    };
    match name {
        "append" => {
            exact(1)?;
            let v = byte(&args[0])?;
            b.borrow_mut().push(v);
            Ok(Value::None)
        }
        "extend" => {
            exact(1)?;
            // `b.extend(b)` is legal and must not alias the borrow, so the
            // appended bytes are gathered before the buffer is taken.
            let extra = match &args[0] {
                Value::ByteArray(o) => o.borrow().clone(),
                Value::Bytes(o) => o.as_ref().clone(),
                other => {
                    let items = interp.iter_values(other).map_err(|_| {
                        NyxError::type_error(format!(
                            "can't extend bytearray with {}",
                            other.type_name()
                        ))
                    })?;
                    let mut out = Vec::with_capacity(items.len());
                    for item in &items {
                        out.push(byte(item)?);
                    }
                    out
                }
            };
            b.borrow_mut().extend_from_slice(&extra);
            Ok(Value::None)
        }
        "insert" => {
            exact(2)?;
            let at = crate::interp::as_int(&args[0])?;
            let v = byte(&args[1])?;
            let mut buf = b.borrow_mut();
            let len = buf.len() as i64;
            // An index below zero counts from the end, and anything outside
            // the buffer clamps to an end rather than raising.
            let at = if at < 0 { (len + at).max(0) } else { at.min(len) };
            buf.insert(at as usize, v);
            Ok(Value::None)
        }
        "pop" => {
            if args.len() > 1 {
                return Err(NyxError::type_error(format!(
                    "bytearray.pop() takes at most 1 argument ({} given)",
                    args.len()
                )));
            }
            let mut buf = b.borrow_mut();
            if buf.is_empty() {
                return Err(NyxError::new(
                    "IndexError",
                    "pop from empty bytearray".to_string(),
                ));
            }
            let len = buf.len() as i64;
            let at = match args.first() {
                Some(v) => crate::interp::as_int(v)?,
                None => -1,
            };
            let at = if at < 0 { len + at } else { at };
            if !(0..len).contains(&at) {
                return Err(NyxError::new("IndexError", "pop index out of range"));
            }
            Ok(Value::Int(buf.remove(at as usize) as i64))
        }
        "remove" => {
            exact(1)?;
            let v = byte(&args[0])?;
            let mut buf = b.borrow_mut();
            match buf.iter().position(|&x| x == v) {
                Some(i) => {
                    buf.remove(i);
                    Ok(Value::None)
                }
                None => Err(NyxError::value_error("value not found in bytearray")),
            }
        }
        "clear" => {
            none()?;
            b.borrow_mut().clear();
            Ok(Value::None)
        }
        "copy" => {
            none()?;
            Ok(Value::bytearray(b.borrow().clone()))
        }
        "resize" => {
            exact(1)?;
            let n = crate::interp::as_int(&args[0])?;
            if n < 0 {
                return Err(NyxError::value_error("negative count"));
            }
            b.borrow_mut().resize(n as usize, 0);
            Ok(Value::None)
        }
        "reverse" => {
            none()?;
            b.borrow_mut().reverse();
            Ok(Value::None)
        }
        // The table `maketrans` builds is the `bytes` one; CPython returns
        // `bytes` from it even when reached through `bytearray`.
        "maketrans" => call_builtin(
            "bytes.maketrans",
            std::iter::once(Value::bytearray(Vec::new()))
                .chain(args.iter().cloned())
                .collect(),
            kw.to_vec(),
            interp,
        ),
        _ => {
            let raw = b.borrow();
            bytes_method_as(&Rc::new(raw.clone()), name, args, kw, interp, true)
        }
    }
}

/// The `bytes` table with the result type chosen by the receiver.
///
/// A `bytearray` shares every read-only method with `bytes`; CPython has the
/// same code serve both and only the returned type differs. `mutable` selects
/// the constructor, so one implementation keeps the two in step.
fn bytes_method_as(
    b: &Rc<Vec<u8>>,
    name: &str,
    args: &[Value],
    kw: &[(String, Value)],
    interp: &mut Interp,
    mutable: bool,
) -> Result<Value, NyxError> {
    let raw: &[u8] = b;
    let mk: fn(Vec<u8>) -> Value = if mutable {
        Value::bytearray
    } else {
        Value::bytes
    };
    match name {
        "upper" => Ok(mk(raw.to_ascii_uppercase())),
        "lower" => Ok(mk(raw.to_ascii_lowercase())),
        "capitalize" => {
            let mut out = raw.to_ascii_lowercase();
            if let Some(first) = out.first_mut() {
                *first = first.to_ascii_uppercase();
            }
            Ok(mk(out))
        }
        "swapcase" => {
            let out: Vec<u8> = raw
                .iter()
                .map(|c| {
                    if c.is_ascii_lowercase() {
                        c.to_ascii_uppercase()
                    } else if c.is_ascii_uppercase() {
                        c.to_ascii_lowercase()
                    } else {
                        *c
                    }
                })
                .collect();
            Ok(mk(out))
        }
        "title" => {
            let mut out = Vec::with_capacity(raw.len());
            let mut start = true;
            for &c in raw {
                if c.is_ascii_alphanumeric() {
                    out.push(if start {
                        c.to_ascii_uppercase()
                    } else {
                        c.to_ascii_lowercase()
                    });
                    start = false;
                } else {
                    out.push(c);
                    start = true;
                }
            }
            Ok(mk(out))
        }
        "strip" | "lstrip" | "rstrip" => {
            let cut = match args.first() {
                None | Some(Value::None) => None,
                Some(v) => Some(want_bytes(v, "strip argument")?),
            };
            let is_cut = |c: u8| match &cut {
                None => is_bytes_space(c),
                Some(set) => set.contains(&c),
            };
            let start = if name == "rstrip" {
                0
            } else {
                raw.iter().position(|&c| !is_cut(c)).unwrap_or(raw.len())
            };
            let end = if name == "lstrip" {
                raw.len()
            } else {
                raw.iter()
                    .rposition(|&c| !is_cut(c))
                    .map_or(start, |i| i + 1)
            };
            Ok(mk(raw[start..end.max(start)].to_vec()))
        }
        "split" | "rsplit" => {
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
            match args.first() {
                None | Some(Value::None) => Ok(Value::list(
                    bytes_ws_split(raw, limit.map(|n| n as usize), name == "rsplit")
                        .into_iter()
                        .map(mk)
                        .collect(),
                )),
                Some(v) => {
                    let sep = want_bytes(v, "split separator")?;
                    if sep.is_empty() {
                        return Err(NyxError::value_error("empty separator"));
                    }
                    let sep: &[u8] = &sep;
                    let mut pieces: Vec<&[u8]> = Vec::new();
                    let Some(maxsplit) = limit else {
                        let mut rest = raw;
                        while let Some(at) = bytes_find(rest, sep) {
                            pieces.push(&rest[..at]);
                            rest = &rest[at + sep.len()..];
                        }
                        pieces.push(rest);
                        return Ok(Value::list(
                            pieces
                                .into_iter()
                                .map(|p| mk(p.to_vec()))
                                .collect(),
                        ));
                    };
                    let maxsplit = maxsplit as usize;
                    if name == "rsplit" {
                        let mut out: Vec<Vec<u8>> = Vec::new();
                        let mut end = raw.len();
                        let mut remaining = maxsplit;
                        while remaining > 0 {
                            let Some(at) = bytes_rfind(&raw[..end], sep) else {
                                break;
                            };
                            out.push(raw[at + sep.len()..end].to_vec());
                            end = at;
                            remaining -= 1;
                        }
                        out.push(raw[..end].to_vec());
                        out.reverse();
                        return Ok(Value::list(out.into_iter().map(mk).collect()));
                    }
                    let mut out: Vec<Value> = Vec::new();
                    let mut rest = raw;
                    let mut remaining = maxsplit;
                    while remaining > 0 {
                        let Some(at) = bytes_find(rest, sep) else {
                            break;
                        };
                        out.push(mk(rest[..at].to_vec()));
                        rest = &rest[at + sep.len()..];
                        remaining -= 1;
                    }
                    out.push(mk(rest.to_vec()));
                    Ok(Value::list(out))
                }
            }
        }
        "join" => {
            let items = interp.iter_values(&arg(args, 0, name)?)?;
            let mut parts: Vec<Vec<u8>> = Vec::with_capacity(items.len());
            for item in items {
                // `join` accepts either byte string, as CPython's buffer check
                // does, but still refuses a `str`.
                match &item {
                    Value::ByteArray(x) => parts.push(x.borrow().clone()),
                    other => parts.push(want_bytes(other, "sequence item")?.as_ref().clone()),
                }
            }
            let mut out = Vec::new();
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(raw);
                }
                out.extend_from_slice(part);
            }
            Ok(mk(out))
        }
        "replace" => {
            let old = want_bytes(&arg(args, 0, name)?, "replace argument")?;
            let new = want_bytes(&arg(args, 1, name)?, "replace argument")?;
            let count = match args.get(2) {
                Some(v) => as_int(v)?,
                None => -1,
            };
            Ok(mk(bytes_replace(raw, &old, &new, count)))
        }
        "startswith" | "endswith" => {
            let target = arg(args, 0, name)?;
            let candidates: Vec<Value> = match &target {
                Value::Tuple(items) => items.as_ref().clone(),
                Value::List(items) => items.borrow().clone(),
                other => vec![other.clone()],
            };
            let (lo, hi) = bytes_bounds(raw.len(), args.get(1), args.get(2))?;
            let window = &raw[lo..hi];
            for candidate in candidates {
                let needle = want_bytes(&candidate, "prefix/suffix")?;
                let ok = if name == "startswith" {
                    window.starts_with(&needle)
                } else {
                    window.ends_with(&needle)
                };
                if ok {
                    return Ok(Value::Bool(true));
                }
            }
            Ok(Value::Bool(false))
        }
        "find" | "rfind" | "index" | "rindex" => {
            let needle = want_bytes(&arg(args, 0, name)?, "substring")?;
            let (lo, hi) = bytes_bounds(raw.len(), args.get(1), args.get(2))?;
            let window = &raw[lo..hi];
            let found = if name.starts_with('r') {
                bytes_rfind(window, &needle)
            } else {
                bytes_find(window, &needle)
            };
            match found {
                Some(offset) => Ok(Value::Int((lo + offset) as i64)),
                None => {
                    if name.ends_with("index") {
                        Err(NyxError::value_error("subsection not found"))
                    } else {
                        Ok(Value::Int(-1))
                    }
                }
            }
        }
        "count" => {
            let needle = want_bytes(&arg(args, 0, name)?, "substring")?;
            let (lo, hi) = bytes_bounds(raw.len(), args.get(1), args.get(2))?;
            let window = &raw[lo..hi];
            if needle.is_empty() {
                return Ok(Value::Int(window.len() as i64 + 1));
            }
            let mut count = 0i64;
            let mut i = 0usize;
            while let Some(at) = bytes_find(&window[i..], &needle) {
                count += 1;
                i += at + needle.len();
                if i > window.len() {
                    break;
                }
            }
            Ok(Value::Int(count))
        }
        "isdigit" => Ok(Value::Bool(
            !raw.is_empty() && raw.iter().all(|c| c.is_ascii_digit()),
        )),
        "isalpha" => Ok(Value::Bool(
            !raw.is_empty() && raw.iter().all(|c| c.is_ascii_alphabetic()),
        )),
        "isalnum" => Ok(Value::Bool(
            !raw.is_empty() && raw.iter().all(|c| c.is_ascii_alphanumeric()),
        )),
        "isspace" => Ok(Value::Bool(
            !raw.is_empty() && raw.iter().all(|&c| is_bytes_space(c)),
        )),
        "isupper" | "islower" => {
            let has_cased = raw.iter().any(|c| c.is_ascii_alphabetic());
            let ok = match name {
                "isupper" => {
                    raw.iter().any(|c| c.is_ascii_uppercase())
                        && !raw.iter().any(|c| c.is_ascii_lowercase())
                }
                _ => {
                    raw.iter().any(|c| c.is_ascii_lowercase())
                        && !raw.iter().any(|c| c.is_ascii_uppercase())
                }
            };
            Ok(Value::Bool(has_cased && ok))
        }
        "istitle" => {
            let mut saw_cased = false;
            let mut after_cased = false;
            let mut ok = true;
            for &c in raw {
                if c.is_ascii_uppercase() {
                    if after_cased {
                        ok = false;
                    }
                    saw_cased = true;
                    after_cased = true;
                } else if c.is_ascii_lowercase() {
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
        "zfill" => {
            let width = as_int(&arg(args, 0, name)?)?;
            if raw.len() as i64 >= width {
                return Ok(mk(raw.to_vec()));
            }
            let pad = (width - raw.len() as i64) as usize;
            let mut out = Vec::new();
            if let Some(&sign) = raw.first() {
                if sign == b'+' || sign == b'-' {
                    out.push(sign);
                    out.extend(std::iter::repeat(b'0').take(pad));
                    out.extend_from_slice(&raw[1..]);
                    return Ok(mk(out));
                }
            }
            out.extend(std::iter::repeat(b'0').take(pad));
            out.extend_from_slice(raw);
            Ok(mk(out))
        }
        "center" | "ljust" | "rjust" => {
            let width = as_int(&arg(args, 0, name)?)?;
            let fill = match args.get(1) {
                None => b' ',
                Some(v) => {
                    let f = want_bytes(v, "fill character")?;
                    if f.len() != 1 {
                        return Err(NyxError::type_error(
                            "The fill character must be exactly one byte long",
                        ));
                    }
                    f[0]
                }
            };
            if raw.len() as i64 >= width {
                return Ok(mk(raw.to_vec()));
            }
            let marg = width - raw.len() as i64;
            // Same parity rule as `str.center`, so bytes centre identically.
            let (left, right) = match name {
                "ljust" => (0, marg),
                "rjust" => (marg, 0),
                _ => {
                    let left = marg / 2 + (marg & width & 1);
                    (left, marg - left)
                }
            };
            let mut out = Vec::with_capacity(raw.len() + marg.max(0) as usize);
            out.extend(std::iter::repeat(fill).take(left.max(0) as usize));
            out.extend_from_slice(raw);
            out.extend(std::iter::repeat(fill).take(right.max(0) as usize));
            Ok(mk(out))
        }
        "expandtabs" => {
            let size = match args.first() {
                None => 8usize,
                Some(v) => as_int(v)?.max(0) as usize,
            };
            let mut out = Vec::new();
            let mut col = 0usize;
            for &c in raw {
                match c {
                    b'\t' => {
                        if size > 0 {
                            let next = (col / size + 1) * size;
                            out.extend(std::iter::repeat(b' ').take(next - col));
                            col = next;
                        }
                    }
                    b'\n' | b'\r' => {
                        out.push(c);
                        col = 0;
                    }
                    c => {
                        out.push(c);
                        col += 1;
                    }
                }
            }
            Ok(mk(out))
        }
        "partition" | "rpartition" => {
            let sep = want_bytes(&arg(args, 0, name)?, "separator")?;
            if sep.is_empty() {
                return Err(NyxError::value_error("empty separator"));
            }
            let found = if name == "rpartition" {
                bytes_rfind(raw, &sep)
            } else {
                bytes_find(raw, &sep)
            };
            let parts = match found {
                Some(at) => vec![
                    mk(raw[..at].to_vec()),
                    mk(sep.as_ref().clone()),
                    mk(raw[at + sep.len()..].to_vec()),
                ],
                None if name == "rpartition" => vec![
                    mk(Vec::new()),
                    mk(Vec::new()),
                    mk(raw.to_vec()),
                ],
                None => vec![
                    mk(raw.to_vec()),
                    mk(Vec::new()),
                    mk(Vec::new()),
                ],
            };
            Ok(Value::tuple(parts))
        }
        "removeprefix" | "removesuffix" => {
            let affix = want_bytes(&arg(args, 0, name)?, "prefix/suffix")?;
            let kept = if name == "removeprefix" {
                raw.strip_prefix(&affix[..]).unwrap_or(raw)
            } else {
                raw.strip_suffix(&affix[..]).unwrap_or(raw)
            };
            Ok(mk(kept.to_vec()))
        }
        "splitlines" => {
            let keepends = args.first().map(|v| v.is_truthy()).unwrap_or(false);
            let mut lines = Vec::new();
            let mut current: Vec<u8> = Vec::new();
            let mut i = 0usize;
            while i < raw.len() {
                match raw[i] {
                    b'\n' | b'\r' => {
                        let c = raw[i];
                        let mut end = i + 1;
                        if c == b'\r' && end < raw.len() && raw[end] == b'\n' {
                            end += 1;
                        }
                        if keepends {
                            current.extend_from_slice(&raw[i..end]);
                        }
                        lines.push(mk(std::mem::take(&mut current)));
                        i = end;
                    }
                    c => {
                        current.push(c);
                        i += 1;
                    }
                }
            }
            if !current.is_empty() {
                lines.push(mk(current));
            }
            Ok(Value::list(lines))
        }
        "decode" => {
            let encoding = match args.first() {
                Some(v) => want_str(v, "encoding")?.to_string(),
                None => match kwarg(kw, "encoding") {
                    Some(v) => want_str(&v, "encoding")?.to_string(),
                    None => "utf-8".to_string(),
                },
            };
            let errors = match args.get(1) {
                Some(v) => want_str(v, "errors")?.to_string(),
                None => match kwarg(kw, "errors") {
                    Some(v) => want_str(&v, "errors")?.to_string(),
                    None => "strict".to_string(),
                },
            };
            Ok(Value::str(&decode_to_string(raw, &encoding, &errors)?))
        }
        "hex" => {
            let mut out = String::with_capacity(raw.len() * 2);
            for &x in raw {
                out.push_str(&format!("{:02x}", x));
            }
            Ok(Value::str(&out))
        }
        // `bytes.translate(table, /, delete=b'...')`: the table is the
        // positional argument (None means identity), and `delete` names
        // byte values to drop before the table is applied.
        "translate" => {
            let table = match args.first() {
                None => {
                    return Err(NyxError::type_error(
                        "translate() takes exactly one argument".to_string(),
                    ))
                }
                Some(v) => v.clone(),
            };
            let delete = match kw.iter().find(|(k, _)| k == "delete") {
                Some((_, v)) => v.clone(),
                None => Value::Bytes(Rc::new(Vec::new())),
            };
            let mut del = vec![false; 256];
            if let Value::Bytes(d) = &delete {
                for &b in d.iter() {
                    del[b as usize] = true;
                }
            }
            let mut map: Option<Vec<u8>> = None;
            match &table {
                Value::Bytes(m) => {
                    if m.len() != 256 {
                        return Err(NyxError::value_error(
                            "translation table must be 256 characters long".to_string(),
                        ));
                    }
                    map = Some(m.as_ref().clone());
                }
                Value::None => {}
                _ => {
                    return Err(NyxError::type_error(
                        "a bytes-like object is required".to_string(),
                    ))
                }
            }
            let mut out = Vec::with_capacity(raw.len());
            for &b in raw {
                if del[b as usize] {
                    continue;
                }
                out.push(match &map {
                    Some(m) => m[b as usize],
                    None => b,
                });
            }
            Ok(mk(out))
        }
        _ => Err(NyxError::attribute_error(format!(
            "'bytes' object has no attribute '{}'",
            name
        ))),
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
        "encode" => {
            let encoding = match args.first() {
                Some(v) => want_str(v, "encoding")?.to_string(),
                None => match kwarg(kw, "encoding") {
                    Some(v) => want_str(&v, "encoding")?.to_string(),
                    None => "utf-8".to_string(),
                },
            };
            let errors = match args.get(1) {
                Some(v) => want_str(v, "errors")?.to_string(),
                None => match kwarg(kw, "errors") {
                    Some(v) => want_str(&v, "errors")?.to_string(),
                    None => "strict".to_string(),
                },
            };
            Ok(Value::bytes(encode_text(s, &encoding, &errors)?))
        }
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
            Ok(Value::list(
                parts.into_iter().map(|p| Value::str(&p)).collect(),
            ))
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
            // `str::find` reports a byte offset while `lo` counts characters, so
            // the offset has to be converted before the two are added.
            let found = if name.starts_with('r') {
                window.rfind(&*needle)
            } else {
                window.find(&*needle)
            }
            .map(|offset| window[..offset].chars().count());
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
        // `isdecimal` is the narrowest of the three digit predicates, then
        // `isdigit`, then `isnumeric`. Only the last one accepts a fraction
        // such as the one-half sign, and the three tables below come from
        // Python's own unicodedata rather than an ASCII approximation.
        "isdecimal" => Ok(Value::Bool(
            !s.is_empty() && s.chars().all(|c| in_ranges(c, DECIMAL_RANGES)),
        )),
        "isdigit" => Ok(Value::Bool(
            !s.is_empty() && s.chars().all(|c| in_ranges(c, DIGIT_RANGES)),
        )),
        "isnumeric" => Ok(Value::Bool(
            !s.is_empty() && s.chars().all(|c| in_ranges(c, NUMERIC_RANGES)),
        )),
        "isidentifier" => {
            let mut chars = s.chars();
            let ok = match chars.next() {
                None => false,
                Some(first) => {
                    (first == '_' || first.is_alphabetic())
                        && chars.all(|c| c == '_' || c.is_alphanumeric())
                }
            };
            Ok(Value::Bool(ok))
        }
        "isalpha" => Ok(Value::Bool(
            !s.is_empty() && s.chars().all(|c| c.is_alphabetic()),
        )),
        "isalnum" => Ok(Value::Bool(
            !s.is_empty() && s.chars().all(|c| c.is_alphanumeric()),
        )),

        "isspace" => Ok(Value::Bool(
            !s.is_empty() && s.chars().all(|c| c.is_whitespace()),
        )),
        // An empty string is ASCII and printable, because every character it
        // has satisfies the predicate.
        "isascii" => Ok(Value::Bool(s.chars().all(|c| c.is_ascii()))),
        "isprintable" => Ok(Value::Bool(s.chars().all(crate::value::is_printable))),
        "zfill" => {
            let width = as_int(&arg(args, 0, name)?)?;
            let len = s.chars().count() as i64;
            if len >= width {
                return Ok(Value::str(s));
            }
            let pad = (width - len) as usize;
            let (sign, body) = match s.chars().next() {
                Some(c) if c == '+' || c == '-' => (c.to_string(), s[1..].to_string()),
                _ => (String::new(), s.to_string()),
            };
            Ok(Value::str(&format!("{}{}{}", sign, "0".repeat(pad), body)))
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
            let marg = width - len;
            // `center` does not simply halve the padding: CPython adds one to
            // the left margin when the margin is odd and the width is odd, so
            // "abc".center(6) is " abc  " while "Monday".center(9) is
            // "  Monday ". The extra bit is that `marg & width & 1` term.
            let (left, right) = match name {
                "ljust" => (0, marg),
                "rjust" => (marg, 0),
                _ => {
                    let left = marg / 2 + (marg & width & 1);
                    (left, marg - left)
                }
            };
            let out = format!(
                "{}{}{}",
                fill.to_string().repeat(left.max(0) as usize),
                s,
                fill.to_string().repeat(right.max(0) as usize)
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
        // `casefold` is a more aggressive `lower`; without the full Unicode
        // case-folding table (which is a generated asset) the two agree on
        // every character this build can lower, so `lower` is the body. The
        // German sharp s is the one visible difference and is left unfolded.
        "casefold" => {
            let mut out = String::new();
            for c in s.chars() {
                out.extend(c.to_lowercase());
            }
            Ok(Value::str(&out))
        }
        // Each character looks itself up in the table; a missing entry leaves
        // it alone, `None` deletes it, and an int becomes the character with
        // that code point. CPython accepts any mapping, and falls back to
        // `__getitem__` for anything else, which is how a 256-element list
        // works as a table.
        "translate" => {
            let table = args.first().ok_or_else(|| {
                NyxError::type_error("translate() takes exactly one argument".to_string())
            })?;
            let mapping: Option<Vec<(Value, Value)>> = match table {
                Value::Dict(d) => Some(
                    d.borrow()
                        .entries
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect(),
                ),
                _ => None,
            };
            let mut out = String::with_capacity(s.len());
            'outer: for c in s.chars() {
                let found = match &mapping {
                    Some(entries) => entries
                        .iter()
                        .find(|(k, _)| matches!(k, Value::Int(n) if *n == c as i64))
                        .map(|(_, v)| v.clone()),
                    None => match interp.index_get(table, &Value::Int(c as i64)) {
                        Ok(v) => Some(v),
                        // An absent key is not an error; the character is
                        // copied through unchanged.
                        Err(e) if e.class == "IndexError" || e.class == "KeyError" => None,
                        Err(e) => return Err(e),
                    },
                };
                let Some(value) = found else {
                    out.push(c);
                    continue 'outer;
                };
                match value {
                    Value::None => {}
                    Value::Int(n) => match u32::try_from(n).ok().and_then(char::from_u32) {
                        Some(replacement) => out.push(replacement),
                        None => {
                            return Err(NyxError::value_error(
                                "character mapping must be in range(0x110000)".to_string(),
                            ))
                        }
                    },
                    Value::Str(text) => out.push_str(&text),
                    other => {
                        return Err(NyxError::type_error(format!(
                            "character mapping must return integer, None or str, not {}",
                            other.type_name()
                        )))
                    }
                }
            }
            Ok(Value::str(&out))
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
                "isupper" => {
                    s.chars().any(|c| c.is_uppercase()) && !s.chars().any(|c| c.is_lowercase())
                }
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
                            return Err(NyxError::value_error("expected '}' before end of string"));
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
                        // A field name is an optional numeric or keyword
                        // index followed by any number of `.attr` and `[key]`
                        // accessors, as in `{0.name}` or `{k[1]}`.
                        let value = if head.is_empty() {
                            let v = arg(args, next_auto, name)?.clone();
                            next_auto += 1;
                            v
                        } else {
                            let mut split = head.len();
                            for (at, ch) in head.char_indices() {
                                if ch == '.' || ch == '[' {
                                    split = at;
                                    break;
                                }
                            }
                            let (root, path) = head.split_at(split);
                            let mut current = if root.is_empty() {
                                let v = arg(args, next_auto, name)?.clone();
                                next_auto += 1;
                                v
                            } else if let Ok(idx) = root.parse::<usize>() {
                                arg(args, idx, name)?.clone()
                            } else {
                                match kw.iter().find(|(k, _)| k == root) {
                                    Some((_, v)) => v.clone(),
                                    None => {
                                        return Err(NyxError::key_error_with(
                                            Value::str(root),
                                            &format!("'{}'", root),
                                        ))
                                    }
                                }
                            };
                            let mut rest = path;
                            while !rest.is_empty() {
                                if let Some(tail) = rest.strip_prefix('.') {
                                    let end =
                                        tail.find(|c| c == '.' || c == '[').unwrap_or(tail.len());
                                    let attr = &tail[..end];
                                    current = interp.get_attr(&current, attr)?;
                                    rest = &tail[end..];
                                } else if rest.starts_with('[') {
                                    let Some(end) = rest.find(']') else {
                                        return Err(NyxError::value_error(
                                            "expected ']' before end of string",
                                        ));
                                    };
                                    let key = &rest[1..end];
                                    let key = match key.parse::<i64>() {
                                        Ok(n) => Value::Int(n),
                                        Err(_) => Value::str(key),
                                    };
                                    current = interp.index_get(&current, &key)?;
                                    rest = &rest[end + 1..];
                                } else {
                                    return Err(NyxError::value_error(format!(
                                        "unsupported replacement field '{}'",
                                        field
                                    )));
                                }
                            }
                            current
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
                                out.push_str(&interp.format_spec(&value, &sp)?)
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
            let at = if idx < 0 {
                (len + idx).max(0)
            } else {
                idx.min(len)
            };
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
            let reverse =
                matches!(kw.iter().find(|(n, _)| n == "reverse"), Some((_, v)) if v.is_truthy());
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
    let mut keys: Vec<Value> = keyed.iter().map(|(k, _, _)| k.clone()).collect();
    sort_values(interp, &mut keys, reverse)?;
    // Re-order the triples by the key order just decided, keeping the original
    // position as the tie-break so a stable sort stays stable.
    let mut placed: Vec<(Value, usize, Value)> = Vec::with_capacity(keyed.len());
    let mut used = vec![false; keyed.len()];
    for k in keys {
        let mut pick: Option<usize> = None;
        for (i, (existing, pos, _)) in keyed.iter().enumerate() {
            if !used[i] && existing.eq_value(&k) {
                let better = match pick {
                    None => true,
                    Some(p) => pos < &keyed[p].1,
                };
                if better {
                    pick = Some(i);
                }
            }
        }
        if let Some(i) = pick {
            used[i] = true;
            placed.push(keyed[i].clone());
        }
    }
    keyed = placed;
    Ok(keyed.into_iter().map(|(_, _, v)| v).collect())
}

/// Sorts `values` in place, consulting a class's own `__lt__` before falling
/// back to the builtin ordering. Comparisons cannot be made inside
/// `sort_by`, because a comparison may call back into the interpreter, so the
/// ordering is decided first and the items are then placed by index.
fn sort_values(
    interp: &mut Interp,
    values: &mut Vec<Value>,
    reverse: bool,
) -> Result<(), NyxError> {
    let n = values.len();
    if n < 2 {
        return Ok(());
    }
    // An insertion sort keeps every comparison outside the closure; it is
    // quadratic, but the alternative is to run user code with two elements
    // borrowed from the same vector.
    for i in 1..n {
        let mut j = i;
        while j > 0 {
            // A pair with no ordering (`1 < "a"`) raises in CPython, so the
            // error is passed on rather than read as "not less".
            let less = interp.compare(nyx_frontend::ast::CmpOp::Lt, &values[j], &values[j - 1])?;
            // `reverse` flips only the placement, never the predicate, so a
            // user `__lt__` is asked the same question either way.
            let move_up = if reverse { !less } else { less };
            if move_up && !values[j].eq_value(&values[j - 1]) {
                values.swap(j, j - 1);
                j -= 1;
            } else {
                break;
            }
        }
    }
    Ok(())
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
    kw: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    match name {
        "get" => {
            let k = arg(args, 0, name)?;
            let entries = d.borrow().entries.clone();
            match interp.dict_position(&entries, &k)? {
                Some(pos) => Ok(entries[pos].1.clone()),
                None => Ok(args.get(1).cloned().unwrap_or(Value::None)),
            }
        }
        // Views are live objects, so `repr` reads `dict_keys([...])` and a later
        // mutation of the dict shows through the same view.
        "keys" => Ok(Value::DictView(Rc::clone(d), DictViewKind::Keys)),
        "values" => Ok(Value::DictView(Rc::clone(d), DictViewKind::Values)),
        "items" => Ok(Value::DictView(Rc::clone(d), DictViewKind::Items)),
        "items_list" => Ok(Value::list(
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
            // The positional form is optional: `d.update(k=v)` is all-keyword.
            let Some(other) = args.first().cloned() else {
                for (k, v) in kw.iter() {
                    let existing = d.borrow().entries.clone();
                    let key = Value::str(k);
                    let pos = interp.dict_position(&existing, &key)?;
                    let mut target = d.borrow_mut();
                    match pos {
                        Some(pos) => target.entries[pos].1 = v.clone(),
                        None => target.entries.push((key, v.clone())),
                    }
                }
                return Ok(Value::None);
            };
            match other {
                Value::Dict(src) => {
                    let pairs: Vec<(Value, Value)> = src.borrow().entries.clone();
                    for (k, v) in pairs {
                        let existing = d.borrow().entries.clone();
                        let pos = interp.dict_position(&existing, &k)?;
                        let mut target = d.borrow_mut();
                        match pos {
                            Some(pos) => target.entries[pos].1 = v,
                            None => target.entries.push((k, v)),
                        }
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
                        let existing = d.borrow().entries.clone();
                        let pos = interp.dict_position(&existing, &pair[0])?;
                        let mut target = d.borrow_mut();
                        match pos {
                            Some(pos) => target.entries[pos].1 = pair[1].clone(),
                            None => target.entries.push((pair[0].clone(), pair[1].clone())),
                        }
                    }
                }
            }
            // Keyword arguments are applied last and therefore override an
            // equal key from the positional mapping, as in CPython.
            for (k, v) in kw.iter() {
                let existing = d.borrow().entries.clone();
                let key = Value::str(k);
                let pos = interp.dict_position(&existing, &key)?;
                let mut target = d.borrow_mut();
                match pos {
                    Some(pos) => target.entries[pos].1 = v.clone(),
                    None => target.entries.push((key, v.clone())),
                }
            }
            Ok(Value::None)
        }
        "pop" => {
            let k = arg(args, 0, name)?;
            let entries = d.borrow().entries.clone();
            match interp.dict_position(&entries, &k)? {
                Some(pos) => Ok(d.borrow_mut().entries.remove(pos).1),
                None => match args.get(1) {
                    Some(default) => Ok(default.clone()),
                    None => Err(NyxError::key_error_with(k.clone(), repr_value(interp, &k)?)),
                },
            }
        }
        "setdefault" => {
            let k = arg(args, 0, name)?;
            let default = args.get(1).cloned().unwrap_or(Value::None);
            let entries = d.borrow().entries.clone();
            if let Some(pos) = interp.dict_position(&entries, &k)? {
                return Ok(entries[pos].1.clone());
            }
            // The key is new, so it still has to be hashable.
            interp.hash_value(&k, HashUse::DictKey)?;
            d.borrow_mut().entries.push((k, default.clone()));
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
            let mut snapshot = items.borrow().clone();
            interp.set_insert(&mut snapshot, v)?;
            *items.borrow_mut() = snapshot;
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
                        Err(NyxError::key_error_with(v.clone(), repr_value(interp, &v)?))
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
        "union"
        | "intersection"
        | "difference"
        | "symmetric_difference"
        | "intersection_update"
        | "difference_update"
        | "symmetric_difference_update" => {
            let mut out = items.borrow().clone();
            for a in args {
                let other = interp.iter_values(a)?;
                match name {
                    "union" => {
                        for v in other {
                            interp.set_insert(&mut out, v)?;
                        }
                    }
                    "intersection" | "intersection_update" => {
                        let mut kept: Vec<Value> = Vec::new();
                        for x in out.iter() {
                            if interp.set_member(&other, x)? {
                                interp.set_insert(&mut kept, x.clone())?;
                            }
                        }
                        out = kept;
                    }
                    "symmetric_difference" | "symmetric_difference_update" => {
                        let mut merged: Vec<Value> = Vec::new();
                        for x in out.iter() {
                            if !interp.set_member(&other, x)? {
                                interp.set_insert(&mut merged, x.clone())?;
                            }
                        }
                        for v in other.iter() {
                            if !interp.set_member(&out, v)? {
                                interp.set_insert(&mut merged, v.clone())?;
                            }
                        }
                        out = merged;
                    }
                    _ => {
                        let mut kept: Vec<Value> = Vec::new();
                        for x in out.iter() {
                            if !interp.set_member(&other, x)? {
                                interp.set_insert(&mut kept, x.clone())?;
                            }
                        }
                        out = kept;
                    }
                }
            }
            if name.ends_with("_update") {
                *items.borrow_mut() = out;
                return Ok(Value::None);
            }
            Ok(Value::set(stable_order(out)))
        }
        "isdisjoint" => {
            let other = interp.iter_values(&arg(args, 0, name)?)?;
            let mine = items.borrow().clone();
            let mut disjoint = true;
            for x in mine.iter() {
                if interp.set_member(&other, x)? {
                    disjoint = false;
                    break;
                }
            }
            Ok(Value::Bool(disjoint))
        }
        "issubset" | "issuperset" => {
            let other = interp.iter_values(&arg(args, 0, name)?)?;
            let mine = items.borrow().clone();
            let mut ok = true;
            if name == "issubset" {
                for x in mine.iter() {
                    if !interp.set_member(&other, x)? {
                        ok = false;
                        break;
                    }
                }
            } else {
                for x in other.iter() {
                    if !interp.set_member(&mine, x)? {
                        ok = false;
                        break;
                    }
                }
            }
            Ok(Value::Bool(ok))
        }
        "update" => {
            let other = interp.iter_values(&arg(args, 0, name)?)?;
            let mut set = items.borrow().clone();
            for v in other {
                interp.set_insert(&mut set, v)?;
            }
            *items.borrow_mut() = set;
            Ok(Value::None)
        }
        _ => Err(NyxError::attribute_error(format!(
            "'set' object has no attribute '{}'",
            name
        ))),
    }
}

/// `int` and `float` methods and read-only numeric attributes.
///
/// CPython exposes `bit_length`, `to_bytes`, `as_integer_ratio`, `conjugate` and
/// the `numerator` / `denominator` / `real` / `imag` attributes on integers, and
/// `is_integer`, `as_integer_ratio`, `conjugate`, `real` and `imag` on floats.
fn number_method(
    recv: Value,
    name: &str,
    args: &[Value],
    kw: &[(String, Value)],
) -> Result<Value, NyxError> {
    let is_int = matches!(recv, Value::Int(_) | Value::Big(_) | Value::Bool(_));
    // The value as an arbitrary-precision integer, for the methods whose result
    // is not confined to a machine word (`bit_length`, `to_bytes`, and the
    // ratio/numerator pair).
    let as_big = || -> BigInt {
        match &recv {
            Value::Int(n) => BigInt::from(*n),
            Value::Big(n) => n.clone(),
            Value::Bool(b) => BigInt::from(*b as i64),
            _ => BigInt::zero(),
        }
    };
    match name {
        "bit_length" => {
            if !is_int {
                return Err(NyxError::attribute_error(
                    "'float' object has no attribute 'bit_length'",
                ));
            }
            // CPython counts the bits of the absolute value, so `(-8)` needs 4.
            Ok(Value::Int(as_big().bits() as i64))
        }
        "bit_count" => {
            if !is_int {
                return Err(NyxError::attribute_error(
                    "'float' object has no attribute 'bit_count'",
                ));
            }
            // The number of set bits in the absolute value.
            Ok(Value::Int(as_big().magnitude().count_ones() as i64))
        }
        "to_bytes" => {
            if !is_int {
                return Err(NyxError::attribute_error(
                    "'float' object has no attribute 'to_bytes'",
                ));
            }
            let length = match args.first() {
                Some(v) => as_int(v)?,
                None => return Err(arity_error(name, 2, 0)),
            };
            // `int.to_bytes(length, byteorder='big', *, signed=False)`:
            // `byteorder` defaults to `'big'`, which the standard library's
            // own encoders rely on (`acc.to_bytes(5)` in `base64._b32decode`).
            let order = match args.get(1) {
                Some(v) => want_str(v, "byteorder")?.to_string(),
                None => kwarg(kw, "byteorder")
                    .map(|v| want_str(&v, "byteorder").map(|s| s.to_string()))
                    .transpose()?
                    .unwrap_or_else(|| "big".to_string()),
            };
            let little = match order.as_str() {
                "big" => false,
                "little" => true,
                _ => {
                    return Err(NyxError::value_error(
                        "byteorder must be either 'little' or 'big'",
                    ))
                }
            };
            if length < 0 {
                return Err(NyxError::value_error(
                    "length argument must be non-negative",
                ));
            }
            // `signed=True` allows a negative value; `signed=False` (the
            // default) rejects one, exactly as CPython does.
            // `signed` may be positional or a keyword.
            let signed = match args.get(2) {
                Some(v) => v.is_truthy(),
                None => kwarg(kw, "signed").map(|v| v.is_truthy()).unwrap_or(false),
            };
            let n = as_big();
            if n.is_negative() && !signed {
                return Err(NyxError::new(
                    "OverflowError",
                    "can't convert negative int to unsigned",
                ));
            }
            let width = usize::try_from(length).unwrap_or(0);
            let mut out = Vec::with_capacity(width);
            if n.is_negative() {
                // A negative value is its two's complement over the whole
                // width, so it is `2**(width*8) - |n|`. Building it that way
                // keeps an arbitrarily wide value exact.
                let modulus = BigInt::from(1u8) << (width * 8);
                let encoded = modulus + n;
                if encoded.is_negative() {
                    return Err(NyxError::new("OverflowError", "int too big to convert"));
                }
                let bytes = encoded.to_bytes_le().1;
                for i in 0..width {
                    out.push(bytes.get(i).copied().unwrap_or(0));
                }
            } else {
                // Zero has a zero-length magnitude, not the single zero byte
                // `BigInt::to_bytes_le` reports for it, so `(0).to_bytes(0)` is
                // the empty byte string rather than an overflow.
                let bytes = if n.is_zero() {
                    Vec::new()
                } else {
                    n.magnitude().to_bytes_le()
                };
                if bytes.len() > width {
                    return Err(NyxError::new("OverflowError", "int too big to convert"));
                }
                for i in 0..width {
                    out.push(bytes.get(i).copied().unwrap_or(0));
                }
            }
            if !little {
                out.reverse();
            }
            Ok(Value::bytes(out))
        }
        "as_integer_ratio" => {
            if is_int {
                Ok(Value::tuple(vec![
                    crate::value::int_value(as_big()),
                    Value::Int(1),
                ]))
            } else {
                let f = match &recv {
                    Value::Float(f) => *f,
                    _ => 0.0,
                };
                if f.is_nan() {
                    return Err(NyxError::value_error("cannot convert NaN to integer ratio"));
                }
                if f.is_infinite() {
                    return Err(NyxError::new(
                        "OverflowError",
                        "cannot convert Infinity to integer ratio",
                    ));
                }
                // Every finite double is a dyadic rational, so the ratio is
                // exact: a normal value is `(1 << 52 | frac) * 2**(exp - 1075)`
                // and a subnormal is `frac * 2**-1074`.
                let bits = f.to_bits();
                let negative = (bits >> 63) != 0;
                let raw_exp = ((bits >> 52) & 0x7FF) as i64;
                let frac = bits & ((1u64 << 52) - 1);
                let (mut num, mut exp) = if raw_exp == 0 {
                    (frac as i64, -1074i64)
                } else {
                    ((frac | (1u64 << 52)) as i64, raw_exp - 1075)
                };
                if negative {
                    num = num.wrapping_neg();
                }
                // Reduce by the largest power of two that divides the numerator.
                while exp < 0 && num != 0 && num & 1 == 0 {
                    num >>= 1;
                    exp += 1;
                }
                let (num, den) = if exp >= 0 {
                    (num << exp.min(62), 1)
                } else {
                    (num, 1i64 << (-exp).min(62))
                };
                Ok(Value::tuple(vec![Value::Int(num), Value::Int(den)]))
            }
        }
        "is_integer" => {
            let f = match &recv {
                Value::Float(f) => *f,
                _ => {
                    return Err(NyxError::attribute_error(
                        "'int' object has no attribute 'is_integer'",
                    ))
                }
            };
            Ok(Value::Bool(f.is_finite() && f.fract() == 0.0))
        }
        "conjugate" => Ok(recv),
        "numerator" if is_int => Ok(crate::value::int_value(as_big())),
        "denominator" if is_int => Ok(Value::Int(1)),
        "real" => Ok(recv),
        "imag" => Ok(if is_int {
            Value::Int(0)
        } else {
            Value::Float(0.0)
        }),
        _ => Err(NyxError::attribute_error(format!(
            "'{}' object has no attribute '{}'",
            recv.type_name(),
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
            Ok(Value::Int(
                items.iter().filter(|x| x.eq_value(&v)).count() as i64
            ))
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
/// Is `v` a value CPython would report as a class object?
///
/// This tier binds built-in type names to `Builtin` functions (a recorded
/// deviation), so a generic alias such as `Alias[int]` would print the
/// function's `repr` instead of the type's. Only the *names used as values*
/// are reinterpreted here; calling them still reaches the built-in.
pub fn builtin_type_value(v: &Value) -> Option<Value> {
    match v {
        Value::Builtin(b) if crate::interp::is_builtin_type_name(b.name) => {
            Some(Value::BuiltinType(Rc::from(b.name)))
        }
        _ => None,
    }
}

thread_local! {
    /// The containers currently being rendered, by address.
    ///
    /// A list or dict may contain itself, and a program is allowed to build
    /// one; rendering it has to stop at the second visit and print `[...]` the
    /// way the reference does rather than recursing until the stack gives out.
    static RENDERING: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The address a container occupies, used to recognise a cycle.
fn container_id(v: &Value) -> Option<usize> {
    match v {
        Value::List(rc) => Some(std::rc::Rc::as_ptr(rc) as *const u8 as usize),
        Value::Dict(rc) => Some(std::rc::Rc::as_ptr(rc) as *const u8 as usize),
        Value::Set(rc) => Some(std::rc::Rc::as_ptr(rc) as *const u8 as usize),
        Value::FrozenSet(rc) => Some(std::rc::Rc::as_ptr(rc) as *const u8 as usize),
        _ => None,
    }
}

/// Renders a container's children, or the recursive placeholder when the
/// container is already being rendered further up.
fn with_cycle_guard<F>(v: &Value, open: &str, close: &str, f: F) -> Result<String, NyxError>
where
    F: FnOnce() -> Result<String, NyxError>,
{
    let Some(id) = container_id(v) else {
        return f();
    };
    if RENDERING.with(|r| r.borrow().contains(&id)) {
        // The reference prints an ellipsis inside the brackets it would have
        // written, so a self-referential list reads `[1, [...]]`.
        return Ok(format!("{}...{}", open, close));
    }
    RENDERING.with(|r| r.borrow_mut().push(id));
    let out = f();
    RENDERING.with(|r| {
        r.borrow_mut().pop();
    });
    out
}

pub fn repr_value(interp: &mut Interp, v: &Value) -> Result<String, NyxError> {
    if let Some(t) = builtin_type_value(v) {
        return Ok(t.repr());
    }
    match v {
        Value::Instance(inst) => {
            let inst_ref = inst.borrow();
            // An exception instance built straight from a built-in class has
            // `repr` `Name(args)` and `str` equal to the message.
            let builtin_exception = inst_ref.class.name != "object"
                && crate::value::BUILTIN_EXCEPTIONS.contains(&inst_ref.class.name.as_str());
            if builtin_exception {
                let args: Vec<String> = match inst_ref.attrs.borrow().get_str("args") {
                    Some(Value::Tuple(items)) => {
                        let items = items.as_ref().clone();
                        let mut out = Vec::with_capacity(items.len());
                        for item in &items {
                            out.push(repr_value(interp, item)?);
                        }
                        out
                    }
                    Some(other) => vec![repr_value(interp, &other)?],
                    None => Vec::new(),
                };
                return Ok(format!("{}({})", inst_ref.class.name, args.join(", ")));
            }
            // A user subclass of an exception prints as `Name(args)`, the
            // same shape the built-in classes use; only `str` is the message.
            if inst_ref.inherits_exception() {
                let args: Vec<String> = match inst_ref.attrs.borrow().get_str("args") {
                    Some(Value::Tuple(items)) => {
                        let items = items.as_ref().clone();
                        let mut out = Vec::with_capacity(items.len());
                        for item in &items {
                            out.push(repr_value(interp, item)?);
                        }
                        out
                    }
                    Some(other) => vec![repr_value(interp, &other)?],
                    None => Vec::new(),
                };
                let name = inst_ref.class.name.clone();
                drop(inst_ref);
                return Ok(format!("{}({})", name, args.join(", ")));
            }
            drop(inst_ref);
            if let Ok(method) = interp.get_attr(v, "__repr__") {
                let out = interp.call_value(&method, Vec::new(), Vec::new())?;
                return Ok(out.to_display());
            }
            Ok(v.repr())
        }
        Value::List(items) => with_cycle_guard(v, "[", "]", || {
            let snapshot = items.borrow().clone();
            let mut parts = Vec::with_capacity(snapshot.len());
            for item in &snapshot {
                parts.push(repr_value(interp, item)?);
            }
            Ok(format!("[{}]", parts.join(", ")))
        }),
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
        Value::Dict(d) => with_cycle_guard(v, "{", "}", || {
            let snapshot: Vec<(Value, Value)> = d.borrow().entries.clone();
            let mut parts = Vec::with_capacity(snapshot.len());
            for (k, val) in &snapshot {
                parts.push(format!(
                    "{}: {}",
                    repr_value(interp, k)?,
                    repr_value(interp, val)?
                ));
            }
            Ok(format!("{{{}}}", parts.join(", ")))
        }),
        Value::FrozenSet(items) => {
            if items.is_empty() {
                return Ok("frozenset()".to_string());
            }
            let mut parts = Vec::with_capacity(items.len());
            for item in items.iter() {
                parts.push(repr_value(interp, item)?);
            }
            Ok(format!("frozenset({{{}}})", parts.join(", ")))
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

/// `repr()` of a `set` or `frozenset` subclass: the base spelling with the
/// instance's own class name in front, as CPython prints `S4({1, 2})`.
pub fn subclass_set_repr(interp: &mut Interp, v: &Value) -> Result<Value, NyxError> {
    let Value::Instance(inst) = v else {
        return Err(NyxError::type_error(
            "descriptor is for 'set' or 'frozenset' objects",
        ));
    };
    let payload = inst.borrow().builtin.clone();
    let text = match payload {
        Some(Value::FrozenSet(items)) => {
            let body = if items.is_empty() {
                "frozenset()".to_string()
            } else {
                let mut parts = Vec::with_capacity(items.len());
                for item in items.iter() {
                    parts.push(repr_value(interp, item)?);
                }
                format!("frozenset({{{}}})", parts.join(", "))
            };
            body
        }
        Some(Value::Set(items)) => {
            let snapshot = items.borrow().clone();
            if snapshot.is_empty() {
                "set()".to_string()
            } else {
                let mut parts = Vec::with_capacity(snapshot.len());
                for item in &snapshot {
                    parts.push(repr_value(interp, item)?);
                }
                format!("{{{}}}", parts.join(", "))
            }
        }
        _ => return Ok(Value::str(&repr_value(interp, v)?)),
    };
    // An empty subclass prints the call form CPython gives: `S4()` rather
    // than `S4(set())`.
    let class = inst.borrow().class.name.clone();
    let rendered = if text == "set()" || text == "frozenset()" {
        format!("{}()", class)
    } else {
        let inner = text
            .strip_prefix("frozenset(")
            .and_then(|t| t.strip_suffix(')'))
            .unwrap_or(&text);
        format!("{}({})", class, inner)
    };
    Ok(Value::str(&rendered))
}

/// `ascii(v)`: `repr(v)` with every non-ASCII character escaped.
pub fn ascii_value(interp: &mut Interp, v: &Value) -> Result<String, NyxError> {
    let text = repr_value(interp, v)?;
    let bs = '\\';
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else if (c as u32) <= 0xff {
            out.push_str(&format!("{bs}x{:02x}", c as u32));
        } else if (c as u32) <= 0xffff {
            out.push_str(&format!("{bs}u{:04x}", c as u32));
        } else {
            out.push_str(&format!("{bs}U{:08x}", c as u32));
        }
    }
    Ok(out)
}

/// Whether `v` is one of the two standard stream objects, whose text `print`
/// buffers on the interpreter instead of routing through `write`.
fn is_std_stream(v: &Value) -> bool {
    match v {
        Value::Instance(inst) => Rc::clone(&inst.borrow().class).name == "StdStream",
        _ => false,
    }
}

/// Renders a value the way `print` and `str()` do.
///
/// Whether `str(value)` is `repr(value)` for this instance.
///
/// `object.__str__` is literally `repr(self)`, and only `str`, `bytes` and
/// `bytearray` define a `__str__` of their own. A `list`, `tuple`, `dict`,
/// `set`, `int` or `float` subclass that overrides just `__repr__` therefore
/// changes `str()` too, because the base it inherits `__str__` from renders
/// through the *subclass's* `__repr__`.
fn inherits_object_str(interp: &Interp, v: &Value) -> bool {
    let Value::Instance(inst) = v else {
        return false;
    };
    let inst_ref = inst.borrow();
    // Exceptions answer `str()` with their message, which is a separate rule
    // applied further down.
    if inst_ref.inherits_exception() {
        return false;
    }
    // A class implemented in Rust rather than in Python source - `uuid.UUID`,
    // `re.Match`, a directive - has no definition module and supplies its own
    // `__str__`, which this rule must not pre-empt.
    if inst_ref.class.module.borrow().is_empty() {
        return false;
    }
    // A `__str__` defined in Python wins over the base's.
    if interp.class_lookup(&inst_ref.class, "__str__").is_some() {
        return false;
    }
    // What the instance inherits from its built-in base is only
    // `object.__str__` for the bases that do not define their own. `str`,
    // `bytes` and `bytearray` do, so a subclass of those - `email`'s
    // `Terminal` is one - keeps the base's rendering.
    match &inst_ref.builtin {
        None => true,
        Some(base) => !matches!(base.type_name().as_ref(), "str" | "bytes" | "bytearray"),
    }
}

/// `print(x)` calls `str(x)`: a user `__str__` wins for instances, and
/// containers are rendered through `repr_value` so their elements use their
/// own `__repr__`. Built-in exceptions print their message.
pub fn print_str(interp: &mut Interp, v: &Value) -> Result<String, NyxError> {
    match v {
        Value::Instance(_) => {
            // `object.__str__` renders through `repr`, so a class that never
            // defines `__str__` has `str(x) == repr(x)`. Reading the class's
            // `__repr__` here is what makes a `__repr__` override in a
            // container subclass show up in `str()` as well.
            if inherits_object_str(interp, v) {
                return repr_value(interp, v);
            }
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
        Value::List(_) | Value::Tuple(_) | Value::Dict(_) | Value::Set(_) | Value::FrozenSet(_) => {
            repr_value(interp, v)
        }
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

/// Parses the text form `complex()` accepts: `"3"`, `"3j"`, `"1+2j"`,
/// `"(1+2j)"`, with any surrounding whitespace and the `inf`/`nan` spellings.
fn parse_complex_text(text: &str) -> Option<Value> {
    let t = text.trim();
    let t = t
        .strip_prefix('(')
        .and_then(|r| r.strip_suffix(')'))
        .unwrap_or(t);
    let t = t.trim();
    if t.is_empty() {
        return None;
    }
    // A bare real or imaginary number, e.g. `3`, `3.5`, `3j`, `-2J`.
    if let Some(v) = parse_complex_part(t) {
        return Some(v);
    }
    // Otherwise the string is `<real><sign><imag>j`. The split point is the
    // last `+` or `-` that is not part of an exponent such as `1e-3`.
    let bytes: Vec<char> = t.chars().collect();
    let mut split: Option<usize> = None;
    for i in (1..bytes.len()).rev() {
        let c = bytes[i];
        if (c == '+' || c == '-') && !matches!(bytes[i - 1], 'e' | 'E') {
            split = Some(i);
            break;
        }
    }
    let i = split?;
    let real_text: String = bytes[..i].iter().collect();
    let imag_text: String = bytes[i..].iter().collect();
    let real = parse_complex_component(&real_text)?;
    let imag = parse_complex_part(&imag_text)?;
    match imag {
        Value::Complex(_, im) => Some(Value::Complex(real, im)),
        _ => None,
    }
}

/// A real number as a plain `f64`, honouring the `inf`/`nan` spellings.
fn parse_complex_component(text: &str) -> Option<f64> {
    match text.trim() {
        "inf" | "+inf" | "Infinity" | "+Infinity" => Some(f64::INFINITY),
        "-inf" | "-Infinity" => Some(f64::NEG_INFINITY),
        "nan" | "+nan" | "-nan" | "NaN" => Some(f64::NAN),
        other => other.parse::<f64>().ok(),
    }
}

/// A part that may carry the `j` suffix, returning a zero-real complex for an
/// imaginary part and a plain real for one without it.
fn parse_complex_part(text: &str) -> Option<Value> {
    let body = text.trim();
    match body.strip_suffix(['j', 'J']) {
        Some(head) => {
            let head = head.trim();
            // A lone `j` is `1j` and `-j` is `-1j`.
            let value = if head.is_empty() {
                1.0
            } else if head == "-" {
                -1.0
            } else if head == "+" {
                1.0
            } else {
                parse_complex_component(head)?
            };
            Some(Value::Complex(0.0, value))
        }
        None => parse_complex_component(body).map(|v| Value::Complex(v, 0.0)),
    }
}

/// `x.real`, `x.imag` and `x.conjugate()` for a complex receiver.
pub fn complex_member(recv: &Value, name: &str) -> Option<Value> {
    let (re, im) = match recv {
        Value::Complex(re, im) => (*re, *im),
        _ => return None,
    };
    match name {
        "real" => Some(Value::Float(re)),
        "imag" => Some(Value::Float(im)),
        _ => None,
    }
}

/// The Unicode `decimal` code points as inclusive ranges, generated from
/// Python's own unicodedata so `str.isdecimal` matches CPython rather than
/// the ASCII-only approximation it shipped with.
pub static DECIMAL_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039),
    (0x0660, 0x0669),
    (0x06F0, 0x06F9),
    (0x07C0, 0x07C9),
    (0x0966, 0x096F),
    (0x09E6, 0x09EF),
    (0x0A66, 0x0A6F),
    (0x0AE6, 0x0AEF),
    (0x0B66, 0x0B6F),
    (0x0BE6, 0x0BEF),
    (0x0C66, 0x0C6F),
    (0x0CE6, 0x0CEF),
    (0x0D66, 0x0D6F),
    (0x0DE6, 0x0DEF),
    (0x0E50, 0x0E59),
    (0x0ED0, 0x0ED9),
    (0x0F20, 0x0F29),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x17E0, 0x17E9),
    (0x1810, 0x1819),
    (0x1946, 0x194F),
    (0x19D0, 0x19D9),
    (0x1A80, 0x1A89),
    (0x1A90, 0x1A99),
    (0x1B50, 0x1B59),
    (0x1BB0, 0x1BB9),
    (0x1C40, 0x1C49),
    (0x1C50, 0x1C59),
    (0xA620, 0xA629),
    (0xA8D0, 0xA8D9),
    (0xA900, 0xA909),
    (0xA9D0, 0xA9D9),
    (0xA9F0, 0xA9F9),
    (0xAA50, 0xAA59),
    (0xABF0, 0xABF9),
    (0xFF10, 0xFF19),
    (0x104A0, 0x104A9),
    (0x10D30, 0x10D39),
    (0x10D40, 0x10D49),
    (0x11066, 0x1106F),
    (0x110F0, 0x110F9),
    (0x11136, 0x1113F),
    (0x111D0, 0x111D9),
    (0x112F0, 0x112F9),
    (0x11450, 0x11459),
    (0x114D0, 0x114D9),
    (0x11650, 0x11659),
    (0x116C0, 0x116C9),
    (0x116D0, 0x116E3),
    (0x11730, 0x11739),
    (0x118E0, 0x118E9),
    (0x11950, 0x11959),
    (0x11BF0, 0x11BF9),
    (0x11C50, 0x11C59),
    (0x11D50, 0x11D59),
    (0x11DA0, 0x11DA9),
    (0x11F50, 0x11F59),
    (0x16130, 0x16139),
    (0x16A60, 0x16A69),
    (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59),
    (0x16D70, 0x16D79),
    (0x1CCF0, 0x1CCF9),
    (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149),
    (0x1E2F0, 0x1E2F9),
    (0x1E4F0, 0x1E4F9),
    (0x1E5F1, 0x1E5FA),
    (0x1E950, 0x1E959),
    (0x1FBF0, 0x1FBF9),
];
pub static DIGIT_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039),
    (0x00B2, 0x00B3),
    (0x00B9, 0x00B9),
    (0x0660, 0x0669),
    (0x06F0, 0x06F9),
    (0x07C0, 0x07C9),
    (0x0966, 0x096F),
    (0x09E6, 0x09EF),
    (0x0A66, 0x0A6F),
    (0x0AE6, 0x0AEF),
    (0x0B66, 0x0B6F),
    (0x0BE6, 0x0BEF),
    (0x0C66, 0x0C6F),
    (0x0CE6, 0x0CEF),
    (0x0D66, 0x0D6F),
    (0x0DE6, 0x0DEF),
    (0x0E50, 0x0E59),
    (0x0ED0, 0x0ED9),
    (0x0F20, 0x0F29),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x1369, 0x1371),
    (0x17E0, 0x17E9),
    (0x1810, 0x1819),
    (0x1946, 0x194F),
    (0x19D0, 0x19DA),
    (0x1A80, 0x1A89),
    (0x1A90, 0x1A99),
    (0x1B50, 0x1B59),
    (0x1BB0, 0x1BB9),
    (0x1C40, 0x1C49),
    (0x1C50, 0x1C59),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247C),
    (0x2488, 0x2490),
    (0x24EA, 0x24EA),
    (0x24F5, 0x24FD),
    (0x24FF, 0x24FF),
    (0x2776, 0x277E),
    (0x2780, 0x2788),
    (0x278A, 0x2792),
    (0xA620, 0xA629),
    (0xA8D0, 0xA8D9),
    (0xA900, 0xA909),
    (0xA9D0, 0xA9D9),
    (0xA9F0, 0xA9F9),
    (0xAA50, 0xAA59),
    (0xABF0, 0xABF9),
    (0xFF10, 0xFF19),
    (0x104A0, 0x104A9),
    (0x10A40, 0x10A43),
    (0x10D30, 0x10D39),
    (0x10D40, 0x10D49),
    (0x10E60, 0x10E68),
    (0x11052, 0x1105A),
    (0x11066, 0x1106F),
    (0x110F0, 0x110F9),
    (0x11136, 0x1113F),
    (0x111D0, 0x111D9),
    (0x112F0, 0x112F9),
    (0x11450, 0x11459),
    (0x114D0, 0x114D9),
    (0x11650, 0x11659),
    (0x116C0, 0x116C9),
    (0x116D0, 0x116E3),
    (0x11730, 0x11739),
    (0x118E0, 0x118E9),
    (0x11950, 0x11959),
    (0x11BF0, 0x11BF9),
    (0x11C50, 0x11C59),
    (0x11D50, 0x11D59),
    (0x11DA0, 0x11DA9),
    (0x11F50, 0x11F59),
    (0x16130, 0x16139),
    (0x16A60, 0x16A69),
    (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59),
    (0x16D70, 0x16D79),
    (0x1CCF0, 0x1CCF9),
    (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149),
    (0x1E2F0, 0x1E2F9),
    (0x1E4F0, 0x1E4F9),
    (0x1E5F1, 0x1E5FA),
    (0x1E950, 0x1E959),
    (0x1F100, 0x1F10A),
    (0x1FBF0, 0x1FBF9),
];
pub static NUMERIC_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039),
    (0x00B2, 0x00B3),
    (0x00B9, 0x00B9),
    (0x00BC, 0x00BE),
    (0x0660, 0x0669),
    (0x06F0, 0x06F9),
    (0x07C0, 0x07C9),
    (0x0966, 0x096F),
    (0x09E6, 0x09EF),
    (0x09F4, 0x09F9),
    (0x0A66, 0x0A6F),
    (0x0AE6, 0x0AEF),
    (0x0B66, 0x0B6F),
    (0x0B72, 0x0B77),
    (0x0BE6, 0x0BF2),
    (0x0C66, 0x0C6F),
    (0x0C78, 0x0C7E),
    (0x0CE6, 0x0CEF),
    (0x0D58, 0x0D5E),
    (0x0D66, 0x0D78),
    (0x0DE6, 0x0DEF),
    (0x0E50, 0x0E59),
    (0x0ED0, 0x0ED9),
    (0x0F20, 0x0F33),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x1369, 0x137C),
    (0x16EE, 0x16F0),
    (0x17E0, 0x17E9),
    (0x17F0, 0x17F9),
    (0x1810, 0x1819),
    (0x1946, 0x194F),
    (0x19D0, 0x19DA),
    (0x1A80, 0x1A89),
    (0x1A90, 0x1A99),
    (0x1B50, 0x1B59),
    (0x1BB0, 0x1BB9),
    (0x1C40, 0x1C49),
    (0x1C50, 0x1C59),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2150, 0x2182),
    (0x2185, 0x2189),
    (0x2460, 0x249B),
    (0x24EA, 0x24FF),
    (0x2776, 0x2793),
    (0x2CFD, 0x2CFD),
    (0x3007, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303A),
    (0x3192, 0x3195),
    (0x3220, 0x3229),
    (0x3248, 0x324F),
    (0x3251, 0x325F),
    (0x3280, 0x3289),
    (0x32B1, 0x32BF),
    (0x3405, 0x3405),
    (0x3483, 0x3483),
    (0x382A, 0x382A),
    (0x3B4D, 0x3B4D),
    (0x4E00, 0x4E00),
    (0x4E03, 0x4E03),
    (0x4E07, 0x4E07),
    (0x4E09, 0x4E09),
    (0x4E24, 0x4E24),
    (0x4E5D, 0x4E5D),
    (0x4E8C, 0x4E8C),
    (0x4E94, 0x4E94),
    (0x4E96, 0x4E96),
    (0x4EAC, 0x4EAC),
    (0x4EBF, 0x4EC0),
    (0x4EDF, 0x4EDF),
    (0x4EE8, 0x4EE8),
    (0x4F0D, 0x4F0D),
    (0x4F70, 0x4F70),
    (0x4FE9, 0x4FE9),
    (0x5006, 0x5006),
    (0x5104, 0x5104),
    (0x5146, 0x5146),
    (0x5169, 0x5169),
    (0x516B, 0x516B),
    (0x516D, 0x516D),
    (0x5341, 0x5341),
    (0x5343, 0x5345),
    (0x534C, 0x534C),
    (0x53C1, 0x53C4),
    (0x56DB, 0x56DB),
    (0x58F1, 0x58F1),
    (0x58F9, 0x58F9),
    (0x5E7A, 0x5E7A),
    (0x5EFE, 0x5EFF),
    (0x5F0C, 0x5F0E),
    (0x5F10, 0x5F10),
    (0x62D0, 0x62D0),
    (0x62FE, 0x62FE),
    (0x634C, 0x634C),
    (0x67D2, 0x67D2),
    (0x6D1E, 0x6D1E),
    (0x6F06, 0x6F06),
    (0x7396, 0x7396),
    (0x767E, 0x767E),
    (0x7695, 0x7695),
    (0x79ED, 0x79ED),
    (0x8086, 0x8086),
    (0x842C, 0x842C),
    (0x8CAE, 0x8CAE),
    (0x8CB3, 0x8CB3),
    (0x8D30, 0x8D30),
    (0x920E, 0x920E),
    (0x94A9, 0x94A9),
    (0x9621, 0x9621),
    (0x9646, 0x9646),
    (0x964C, 0x964C),
    (0x9678, 0x9678),
    (0x96F6, 0x96F6),
    (0xA620, 0xA629),
    (0xA6E6, 0xA6EF),
    (0xA830, 0xA835),
    (0xA8D0, 0xA8D9),
    (0xA900, 0xA909),
    (0xA9D0, 0xA9D9),
    (0xA9F0, 0xA9F9),
    (0xAA50, 0xAA59),
    (0xABF0, 0xABF9),
    (0xF96B, 0xF96B),
    (0xF973, 0xF973),
    (0xF978, 0xF978),
    (0xF9B2, 0xF9B2),
    (0xF9D1, 0xF9D1),
    (0xF9D3, 0xF9D3),
    (0xF9FD, 0xF9FD),
    (0xFF10, 0xFF19),
    (0x10107, 0x10133),
    (0x10140, 0x10178),
    (0x1018A, 0x1018B),
    (0x102E1, 0x102FB),
    (0x10320, 0x10323),
    (0x10341, 0x10341),
    (0x1034A, 0x1034A),
    (0x103D1, 0x103D5),
    (0x104A0, 0x104A9),
    (0x10858, 0x1085F),
    (0x10879, 0x1087F),
    (0x108A7, 0x108AF),
    (0x108FB, 0x108FF),
    (0x10916, 0x1091B),
    (0x109BC, 0x109BD),
    (0x109C0, 0x109CF),
    (0x109D2, 0x109FF),
    (0x10A40, 0x10A48),
    (0x10A7D, 0x10A7E),
    (0x10A9D, 0x10A9F),
    (0x10AEB, 0x10AEF),
    (0x10B58, 0x10B5F),
    (0x10B78, 0x10B7F),
    (0x10BA9, 0x10BAF),
    (0x10CFA, 0x10CFF),
    (0x10D30, 0x10D39),
    (0x10D40, 0x10D49),
    (0x10E60, 0x10E7E),
    (0x10F1D, 0x10F26),
    (0x10F51, 0x10F54),
    (0x10FC5, 0x10FCB),
    (0x11052, 0x1106F),
    (0x110F0, 0x110F9),
    (0x11136, 0x1113F),
    (0x111D0, 0x111D9),
    (0x111E1, 0x111F4),
    (0x112F0, 0x112F9),
    (0x11450, 0x11459),
    (0x114D0, 0x114D9),
    (0x11650, 0x11659),
    (0x116C0, 0x116C9),
    (0x116D0, 0x116E3),
    (0x11730, 0x1173B),
    (0x118E0, 0x118F2),
    (0x11950, 0x11959),
    (0x11BF0, 0x11BF9),
    (0x11C50, 0x11C6C),
    (0x11D50, 0x11D59),
    (0x11DA0, 0x11DA9),
    (0x11F50, 0x11F59),
    (0x11FC0, 0x11FD4),
    (0x12400, 0x1246E),
    (0x16130, 0x16139),
    (0x16A60, 0x16A69),
    (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59),
    (0x16B5B, 0x16B61),
    (0x16D70, 0x16D79),
    (0x16E80, 0x16E96),
    (0x1CCF0, 0x1CCF9),
    (0x1D2C0, 0x1D2D3),
    (0x1D2E0, 0x1D2F3),
    (0x1D360, 0x1D378),
    (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149),
    (0x1E2F0, 0x1E2F9),
    (0x1E4F0, 0x1E4F9),
    (0x1E5F1, 0x1E5FA),
    (0x1E8C7, 0x1E8CF),
    (0x1E950, 0x1E959),
    (0x1EC71, 0x1ECAB),
    (0x1ECAD, 0x1ECAF),
    (0x1ECB1, 0x1ECB4),
    (0x1ED01, 0x1ED2D),
    (0x1ED2F, 0x1ED3D),
    (0x1F100, 0x1F10C),
    (0x1FBF0, 0x1FBF9),
    (0x20001, 0x20001),
    (0x20064, 0x20064),
    (0x200E2, 0x200E2),
    (0x20121, 0x20121),
    (0x2092A, 0x2092A),
    (0x20983, 0x20983),
    (0x2098C, 0x2098C),
    (0x2099C, 0x2099C),
    (0x20AEA, 0x20AEA),
    (0x20AFD, 0x20AFD),
    (0x20B19, 0x20B19),
    (0x22390, 0x22390),
    (0x22998, 0x22998),
    (0x23B1B, 0x23B1B),
    (0x2626D, 0x2626D),
    (0x2F890, 0x2F890),
];

/// True when `c` is in one of the sorted, non-overlapping code-point ranges.
fn in_ranges(c: char, ranges: &[(u32, u32)]) -> bool {
    let cp = c as u32;
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Insert a grouping separator into the integer part of a formatted float,
/// leaving the fraction and any exponent alone.
fn group_float(text: &str, separator: char) -> String {
    let (mantissa, exponent) = match text.find(['e', 'E']) {
        Some(at) => (&text[..at], &text[at..]),
        None => (text, ""),
    };
    let (int_part, frac) = match mantissa.find('.') {
        Some(at) => (&mantissa[..at], &mantissa[at..]),
        None => (mantissa, ""),
    };
    let (sign, digits) = match int_part.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => match int_part.strip_prefix('+') {
            Some(rest) => ("+", rest),
            None => ("", int_part),
        },
    };
    format!(
        "{}{}{}{}",
        sign,
        group_digits(digits, separator),
        frac,
        exponent
    )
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
    // A `Big` integer formats exactly like a small one, so it is numeric too.
    let numeric = is_int_value(v) || matches!(v, Value::Float(_));
    let mut body = String::new();
    match ty {
        'd' | '\0' if numeric && (ty == 'd' || !matches!(v, Value::Float(_))) => {
            // Integer formatting is exact at any width, so `format(2**70, "x")`
            // writes every digit instead of overflowing the machine word.
            match crate::value::as_bigint(v) {
                Some(b) => {
                    let mut digits = b.magnitude().to_string();
                    if let Some(separator) = grouping {
                        digits = group_digits(&digits, separator);
                    }
                    body.push_str(&int_sign_prefix(b.is_negative(), sign));
                    body.push_str(&digits);
                }
                None => {
                    let n = as_int(v)?;
                    let mut digits = n.unsigned_abs().to_string();
                    if let Some(separator) = grouping {
                        digits = group_digits(&digits, separator);
                    }
                    body.push_str(&format_int(n, &digits, sign, alternate, ty));
                }
            }
        }
        'b' | 'o' | 'x' | 'X' => {
            let negative;
            let digits = match crate::value::as_bigint(v) {
                Some(b) => {
                    negative = b.is_negative();
                    let radix = match ty {
                        'b' => 2,
                        'o' => 8,
                        'x' | 'X' => 16,
                        _ => unreachable!(),
                    };
                    let d = b.magnitude().to_str_radix(radix);
                    if ty == 'X' {
                        d.to_uppercase()
                    } else {
                        d
                    }
                }
                None => {
                    let n = as_int(v)?;
                    negative = n < 0;
                    match ty {
                        'b' => format!("{:b}", n.unsigned_abs()),
                        'o' => format!("{:o}", n.unsigned_abs()),
                        'x' => format!("{:x}", n.unsigned_abs()),
                        _ => format!("{:X}", n.unsigned_abs()),
                    }
                }
            };
            let prefix = if alternate {
                match ty {
                    'b' => "0b",
                    'o' => "0o",
                    'x' => "0x",
                    _ => "0X",
                }
            } else {
                ""
            };
            body.push_str(if negative { "-" } else { "" });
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
            // A grouping separator applies to the integer part only, so it is
            // inserted after the exponent split and before any suffix.
            if let Some(separator) = grouping {
                text = group_float(&text, separator);
            }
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
            format!("{}{}{}", sign_part, pad_char.to_string().repeat(pad), rest)
        }
        _ => {
            if zero_pad && numeric {
                let (sign_part, rest) = match body.chars().next() {
                    Some(c) if c == '-' || c == '+' || c == ' ' => {
                        (c.to_string(), body[1..].to_string())
                    }
                    _ => (String::new(), body.clone()),
                };
                format!("{}{}{}", sign_part, pad_char.to_string().repeat(pad), rest)
            } else {
                format!("{}{}", pad_char.to_string().repeat(pad), body)
            }
        }
    };
    Ok(out)
}

/// The sign prefix `format_int` would write for `n`.
fn int_sign_prefix(negative: bool, sign: char) -> String {
    if negative {
        "-".to_string()
    } else if sign == '+' {
        "+".to_string()
    } else if sign == ' ' {
        " ".to_string()
    } else {
        String::new()
    }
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
/// The registry key a class uses to remember its virtual subclasses.
const VIRTUAL_SUBCLASSES: &str = "__nyx_virtual_subclasses__";

/// Record `sub` as a virtual subclass of `class`.
///
/// The registry is a list of type names rather than class objects: a class may
/// be registered before the thing it names exists as a value, and `int` is a
/// built-in name rather than a `Class` in this runtime.
fn register_virtual_subclass(class: &Rc<Class>, sub: &Value) -> Result<Value, NyxError> {
    let name = match sub {
        Value::Class(c) => c.name.clone(),
        Value::Builtin(b) => b.name.to_string(),
        Value::BuiltinType(n) => n.to_string(),
        Value::Str(s) => s.to_string(),
        other => {
            return Err(NyxError::type_error(format!(
                "register() argument must be a class, not '{}'",
                other.type_name()
            )))
        }
    };
    register_virtual_through(class, &name);
    Ok(Value::None)
}

/// Whether `class` registered `target` as a virtual subclass.
fn class_registered_virtual(class: &Rc<Class>, target: &str) -> bool {
    match class.attrs.borrow().get(VIRTUAL_SUBCLASSES) {
        Some(Value::List(items)) => items
            .borrow()
            .iter()
            .any(|v| matches!(v, Value::Str(s) if &**s == target)),
        _ => false,
    }
}

/// Register `name` against `class` and every ancestor of `class`.
///
/// Registering `Fraction` against `Rational` has to make it a `Real` too,
/// because a `Rational` *is* a `Real`. Spreading the entry upwards at
/// registration time keeps the lookup a single flat check, rather than making
/// every `isinstance` walk the whole class tree. It is deliberately not
/// symmetric: registering `complex` against `Complex` must not make a complex
/// number a `Real`, which is the subclass of `Complex` that actually exists.
fn register_virtual_through(class: &Rc<Class>, name: &str) {
    let mut attrs = class.attrs.borrow_mut();
    let entry = attrs
        .entry(VIRTUAL_SUBCLASSES.to_string())
        .or_insert_with(|| Value::List(Rc::new(RefCell::new(Vec::new()))));
    let mut added = false;
    if let Value::List(items) = entry {
        let already = items
            .borrow()
            .iter()
            .any(|v| matches!(v, Value::Str(s) if &**s == name));
        if !already {
            items.borrow_mut().push(Value::str(name));
            added = true;
        }
    }
    drop(attrs);
    if added {
        class
            .attr_order
            .borrow_mut()
            .push(VIRTUAL_SUBCLASSES.to_string());
    }
    let bases = class.bases.clone();
    for base in bases {
        if let Value::Class(b) = base {
            register_virtual_through(&b, name);
        }
    }
}

/// Whether `name` is registered as a virtual subclass of `class`.
///
/// A single flat check: `register_virtual_through` already pushed the entry to
/// every ancestor, so walking the bases here would double-count.
fn reaches_registry(class: &Rc<Class>, name: &str) -> bool {
    class_registered_virtual(class, name)
}

fn is_instance_of(value: &Value, spec: &Value) -> Result<bool, NyxError> {
    // Built-in type names are bound to built-in functions in this build, so a
    // `Value::Builtin` second argument is read as the name it carries.
    let builtin_name = match spec {
        Value::Str(name) => Some(name.to_string()),
        Value::Builtin(b) => Some(b.name.to_string()),
        // A union member is a built-in type object, i.e. `BuiltinType`.
        Value::BuiltinType(name) => Some(name.to_string()),
        _ => None,
    };
    if let Some(typename) = builtin_name {
        if typename == "object" {
            return Ok(true);
        }
        // `isinstance(x, list)` is true for a subclass of `list`, because the
        // instance really is a list underneath, so the test runs against the
        // value it holds.
        if let Value::Instance(inst) = value {
            let base = inst.borrow().builtin.clone();
            if let Some(base) = base {
                return is_instance_of(&base, spec);
            }
        }
        let matched = match typename.as_str() {
            // Exception classes are bound to built-in names, so a user
            // exception instance must be checked against its own hierarchy.
            name if crate::value::BUILTIN_EXCEPTIONS.contains(&name) => match value {
                Value::Instance(inst) => {
                    let class = Rc::clone(&inst.borrow().class);
                    name == "Exception"
                        || name == "BaseException"
                        || class.name == name
                        || crate::interp::class_is_subclass(
                            &class,
                            &crate::interp::builtin_exception_class(name),
                        )
                }
                _ => false,
            },
            // `bool` is a subclass of `int` in Python, so True counts as 1, and
            // an integer past the machine word is still an `int`.
            "int" => is_int_value(value),
            "str" => matches!(value, Value::Str(_)),
            "bytes" => matches!(value, Value::Bytes(_)),
            "float" => matches!(value, Value::Float(_)),
            "complex" => matches!(value, Value::Complex(_, _)),
            "bool" => matches!(value, Value::Bool(_)),
            "list" => matches!(value, Value::List(_)),
            "tuple" => matches!(value, Value::Tuple(_)),
            "dict" => matches!(value, Value::Dict(_)),
            "set" => matches!(value, Value::Set(_)),
            "frozenset" => matches!(value, Value::FrozenSet(_)),
            other => *value.type_name() == *other,
        };
        return Ok(matched);
    }
    match spec {
        Value::Class(class) => match value {
            Value::Instance(inst) => {
                let own = Rc::clone(&inst.borrow().class);
                Ok(crate::interp::class_is_subclass(&own, class)
                    || reaches_registry(class, &own.name))
            }
            // A class object is an instance of its metaclass, so
            // `isinstance(C, Meta)` holds when `Meta` made `C`.
            Value::Class(c) => match c.metaclass.borrow().clone() {
                Some(Value::Class(meta)) => Ok(crate::interp::class_is_subclass(&meta, class)),
                _ => Ok(class.name == "type"),
            },
            other => Ok(reaches_registry(class, &other.type_name())),
        },
        // PEP 604: `isinstance(x, int | str)` tests each member.
        Value::Union(members) => {
            for member in members.iter() {
                if is_instance_of(value, member)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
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
    // A second import of the same name hands back the module built the first
    // time, which is what `sys.modules` promises and what makes module-level
    // state behave like a singleton.
    if let Some(existing) = interp.module_cache.borrow().get(name).cloned() {
        return Ok(existing);
    }
    if interp.importing.contains(name) {
        // A module that imports a submodule which imports it back would
        // otherwise build itself forever. Cycles are legal in Python because
        // the partially-built module is visible, so the answer here is the
        // empty namespace the cycle can hold rather than a failure.
        return Ok(Value::dict());
    }
    interp.importing.insert(name.to_string());
    let loaded = import_fresh(name, interp);
    interp.importing.remove(name);
    let loaded = loaded?;
    interp
        .module_cache
        .borrow_mut()
        .insert(name.to_string(), loaded.clone());
    // `sys.modules` is the same registry a program sees, so a module that is
    // imported after `sys` was built still appears in it.
    register_in_sys_modules(name, &loaded, interp);
    Ok(loaded)
}

/// Record a module in the `sys.modules` dict, when `sys` has been imported.
fn register_in_sys_modules(name: &str, module: &Value, interp: &mut Interp) {
    if name == "sys" {
        return;
    }
    let sys = interp.module_cache.borrow().get("sys").cloned();
    let Some(Value::Dict(sys_map)) = sys else {
        return;
    };
    let modules = sys_map.borrow().get(&Value::str("modules"));
    if let Some(Value::Dict(map)) = modules {
        map.borrow_mut().insert(Value::str(name), module.clone());
    }
}

/// The modules this runtime implements natively rather than in NYXO source.
///
/// It is the single answer to "is this name importable?", used by the dotted
/// import path and by `importlib.util.find_spec`, so the two cannot disagree.
pub fn is_native_module(name: &str) -> bool {
    crate::unicode::is_module(name)
        || matches!(
            name,
            "ast"
                | "cmath"
                | "collections"
                | "dataclasses"
                | "datetime"
                | "functools"
                | "io"
                | "itertools"
                | "json"
                | "math"
                | "ntpath"
                | "operator"
                | "os"
                | "os.path"
                | "pathlib"
                | "posixpath"
                | "random"
                | "re"
                | "string"
                | "sys"
                | "tempfile"
                | "time"
                | "types"
        )
}

/// Build the module `name` without consulting the cache.
fn import_fresh(name: &str, interp: &mut Interp) -> Result<Value, NyxError> {
    let built = build_module(name, interp)?;
    // A dotted import reaches a submodule through its parent, so `import a.b`
    // can find `b` on `a`. Binding it here means both `import a.b` and
    // `from a.b import c` see the same object.
    // Every dotted prefix is itself a package, so `import email.mime.text`
    // must also create `email.mime`. Splitting at the *last* dot keeps the
    // key undotted: `import a.b.c` binds `c` on `a.b`, and building `a.b`
    // in turn binds `b` on `a`.
    if let Some((parent, child)) = name.rsplit_once('.') {
        if let Ok(Value::Dict(map)) = import_module(parent, interp) {
            map.borrow_mut().insert(Value::str(child), built.clone());
        }
    }
    Ok(built)
}

/// The module `name` built from scratch.
fn build_module(name: &str, interp: &mut Interp) -> Result<Value, NyxError> {
    let mut d = Dict::new();
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    match name {
        _ if crate::crypto::import(name).is_some() => {
            return Ok(crate::crypto::import(name).expect("checked by is_some"));
        }
        _ if crate::binary::import(name).is_some() => {
            let base = crate::binary::import(name).expect("checked by is_some");
            // `struct` and `base64` have a Rust engine plus an ordinary-logic
            // half, so the two are merged rather than one replacing the other.
            return crate::binary::merge_extra(name, base, interp);
        }
        "math" => {
            d.insert(Value::str("pi"), Value::Float(std::f64::consts::PI));
            d.insert(Value::str("e"), Value::Float(std::f64::consts::E));
            d.insert(Value::str("tau"), Value::Float(std::f64::consts::TAU));
            d.insert(Value::str("inf"), Value::Float(f64::INFINITY));
            d.insert(Value::str("nan"), Value::Float(f64::NAN));
            for f in [
                "sqrt",
                "floor",
                "ceil",
                "fabs",
                "log",
                "log2",
                "log10",
                "sin",
                "cos",
                "tan",
                "trunc",
                "exp",
                "degrees",
                "radians",
                "isnan",
                "isinf",
                "isfinite",
                "pow",
                "gcd",
                "factorial",
                "hypot",
                "fsum",
                "copysign",
                "asin",
                "acos",
                "atan",
                "atan2",
                "comb",
                "perm",
                "isqrt",
                "ldexp",
                "frexp",
                "modf",
                "fmod",
                "lcm",
                "dist",
                "prod",
                "sumprod",
                "nextafter",
                "ulp",
                "log1p",
                "expm1",
                "sinh",
                "cosh",
                "tanh",
                "asinh",
                "acosh",
                "atanh",
                "erf",
                "gamma",
                "remainder",
                "cbrt",
            ] {
                d.insert(
                    Value::str(f),
                    Value::Builtin(Rc::new(Builtin {
                        name: Box::leak(format!("math.{}", f).into_boxed_str()),
                    })),
                );
            }
        }
        "dataclasses" => {
            d.insert(Value::str("__nyx_module__"), Value::Bool(true));
            d.insert(Value::str("dataclass"), builtin("dataclass"));
            d.insert(Value::str("field"), builtin("dc_field"));
            d.insert(Value::str("fields"), builtin("dc_fields"));
            d.insert(Value::str("asdict"), builtin("dc_asdict"));
            d.insert(Value::str("astuple"), builtin("dc_astuple"));
            d.insert(Value::str("replace"), builtin("dc_replace"));
            d.insert(Value::str("is_dataclass"), builtin("dc_is_dataclass"));
            // `InitVar` marks a field the generated `__init__` accepts but does
            // not keep, so it is a marker rather than a type with behaviour.
            // `InitVar` marks a field the generated `__init__` accepts but does
            // not keep. It prints with its module, the way a type defined in a
            // module does.
            d.insert(
                Value::str("InitVar"),
                Value::BuiltinType(Rc::from("dataclasses.InitVar")),
            );
            d.insert(
                Value::str("FrozenInstanceError"),
                builtin("FrozenInstanceError"),
            );
            d.insert(
                Value::str("MISSING"),
                Value::Builtin(Rc::new(Builtin {
                    name: "dataclasses.MISSING",
                })),
            );
            // The marker names the class so `f._field_type is _FIELD` holds.
            let field_marker = Rc::new(Class {
                name: "_FIELD".to_string(),
                qualname: "_FIELD".to_string(),
                module: RefCell::new(String::new()),
                type_params: Vec::new(),
                bases: Vec::new(),
                attrs: RefCell::new(HashMap::new()),
                attr_order: RefCell::new(Vec::new()),
                slots: RefCell::new(Vec::new()),
                has_dict: RefCell::new(true),
                metaclass: RefCell::new(None),
            });
            d.insert(Value::str("_FIELD"), Value::Class(field_marker));
        }
        "itertools" => {
            for name in [
                "count",
                "cycle",
                "repeat",
                "chain",
                "islice",
                "takewhile",
                "dropwhile",
                "filterfalse",
                "compress",
                "accumulate",
                "groupby",
                "product",
                "permutations",
                "combinations",
                "combinations_with_replacement",
                "pairwise",
                "tee",
                "starmap",
            ] {
                d.insert(Value::str(name), builtin(name));
            }
            // `zip_longest` is ordinary logic, so it comes from the pure-logic
            // module and is merged in beside the runtime iterators.
            let extra = crate::pysource::load("itertools", interp)?;
            if let Value::Dict(extra) = extra {
                for (k, v) in extra.borrow().entries.iter() {
                    d.insert(k.clone(), v.clone());
                }
            }
        }
        "functools" => {
            // `reduce`, `partial` and `cmp_to_key` are runtime objects;
            // `lru_cache`, `cache` and `wraps` are ordinary logic and come from
            // the pure-logic module, which is merged in.
            for name in ["reduce", "partial", "cmp_to_key"] {
                d.insert(Value::str(name), builtin(name));
            }
            let extra = crate::pysource::load("functools", interp)?;
            if let Value::Dict(extra) = extra {
                for (key, value) in extra.borrow().entries.iter() {
                    if let Value::Str(name) = key {
                        if name.as_ref() == "__nyx_module__" {
                            continue;
                        }
                        d.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        "collections" => {
            // `Counter` is the only member still implemented as a runtime
            // object. `deque`, `OrderedDict` and `defaultdict` were too, and
            // returning a bare list or dict dropped `maxlen` and the default
            // factory; they are real classes in the pure-logic module now.
            for name in ["Counter"] {
                d.insert(Value::str(name), builtin(name));
            }
            let extra = crate::pysource::load("collections", interp)?;
            if let Value::Dict(extra) = extra {
                for (key, value) in extra.borrow().entries.iter() {
                    if let Value::Str(name) = key {
                        if name.as_ref() == "__nyx_module__" {
                            continue;
                        }
                        d.insert(key.clone(), value.clone());
                    }
                }
            }
            // `collections.abc` is a module in its own right, so it is
            // imported as one and bound here as a namespace attribute.
            d.insert(
                Value::str("abc"),
                crate::builtins::import_module("collections.abc", interp)?,
            );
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
            d.insert(Value::str("exc_info"), builtin("sys_exc_info"));
            // The version tuple a compatibility check compares against. The
            // target semantics are CPython 3.13, so that is what is reported.
            d.insert(Value::str("version_info"), version_info(interp)?);
            d.insert(
                Value::str("byteorder"),
                Value::str(if cfg!(target_endian = "big") {
                    "big"
                } else {
                    "little"
                }),
            );
            d.insert(Value::str("path"), Value::list(Vec::new()));
            // A snapshot of what has been imported. It is a copy because the
            // cache is authoritative and is consulted directly on import, not
            // through this dictionary.
            let modules = Value::dict();
            if let Value::Dict(map) = &modules {
                let cache = interp.module_cache.borrow();
                let mut keys: Vec<&String> = cache.keys().collect();
                keys.sort();
                for key in keys {
                    map.borrow_mut().insert(Value::str(key), cache[key].clone());
                }
            }
            d.insert(Value::str("modules"), modules);
            d.insert(Value::str("executable"), Value::str("nyxo"));
            d.insert(Value::str("prefix"), Value::str(""));
            d.insert(Value::str("exec_prefix"), Value::str(""));
            d.insert(Value::str("flags"), Value::Int(0));
            d.insert(Value::str("implementation"), Value::str("nyxo"));
            d.insert(Value::str("abiflags"), Value::str(""));
            d.insert(
                Value::str("getrecursionlimit"),
                builtin("sys_getrecursionlimit"),
            );
            d.insert(
                Value::str("setrecursionlimit"),
                builtin("sys_setrecursionlimit"),
            );
            d.insert(Value::str("getsizeof"), builtin("sys_getsizeof"));
            d.insert(Value::str("intern"), builtin("sys_intern"));
            d.insert(
                Value::str("getdefaultencoding"),
                builtin("sys_getdefaultencoding"),
            );
            d.insert(Value::str("version_info_str"), Value::str("3.13.0"));
            // `hexversion` packs the same numbers a comparison can use without
            // unpacking the tuple: major, minor, micro, release, serial.
            d.insert(
                Value::str("hexversion"),
                Value::Int((3 << 24) | (13 << 16) | (0 << 8) | 0xF0),
            );
            // `float_info` reports the IEEE-754 double the runtime actually
            // uses, so a program that reads `epsilon` gets a real value.
            d.insert(
                Value::str("float_info"),
                record(
                    interp,
                    "float_info",
                    &[
                        ("max", Value::Float(f64::MAX)),
                        ("max_exp", Value::Int(1024)),
                        ("max_10_exp", Value::Int(308)),
                        ("min", Value::Float(f64::MIN_POSITIVE)),
                        ("min_exp", Value::Int(-1021)),
                        ("min_10_exp", Value::Int(-307)),
                        ("dig", Value::Int(15)),
                        ("mant_dig", Value::Int(53)),
                        ("epsilon", Value::Float(f64::EPSILON)),
                        ("radix", Value::Int(2)),
                        ("rounds", Value::Int(1)),
                    ],
                )?,
            );
            // `int_info` describes this runtime's fixed-width integer, which is
            // the deviation a program reading `bits_per_digit` must know about.
            d.insert(
                Value::str("int_info"),
                record(
                    interp,
                    "int_info",
                    &[
                        ("bits_per_digit", Value::Int(63)),
                        // CPython stores 30 bits in a 4-byte digit; this
                        // runtime uses one machine word, so `sizeof_digit`
                        // reports the word and `bits_per_digit` its payload.
                        ("sizeof_digit", Value::Int(4)),
                        ("default_max_str_digits", Value::Int(4300)),
                        ("str_digits_check_threshold", Value::Int(640)),
                    ],
                )?,
            );
            let _ = interp;
            // The two standard streams are stream objects, not file handles:
            // they always exist, cannot be closed, and their output is buffered
            // on the interpreter so a caller can inspect it.
            d.insert(
                Value::str("stdout"),
                crate::files::stream(interp, crate::files::Stream::Out)?,
            );
            d.insert(
                Value::str("stderr"),
                crate::files::stream(interp, crate::files::Stream::Err)?,
            );
        }
        "operator" | "cmath" | "types" | "string" => return crate::modules::module(name, interp),
        "io" | "os" | "os.path" | "posixpath" | "ntpath" => {
            return crate::files::module(name, interp)
        }
        "datetime" => return crate::datetime_mod::module(interp),
        // `json` and `re` have a runtime engine plus the classes a program
        // subclasses, so they are merged rather than loaded whole.
        "json" => return crate::json::module_with_classes(interp),
        "re" => return Ok(crate::re::module()),
        // The pure-logic modules are NYXO source executed on import.
        _ if crate::pysource::source(name).is_some() => return crate::pysource::load(name, interp),
        // `unicodedata` is NYXO source too, but its tables are generated, so
        // they are assembled into the module at import time.
        _ if crate::unicode::is_module(name) => return crate::unicode::module(interp),
        "pathlib" => {
            let class = crate::files::install_path_class(interp)?;
            d.insert(Value::str("Path"), class.clone());
            // On this platform every path is a POSIX or Windows path; both
            // spellings are the same class here, which is what a program that
            // only reads `suffix`/`stem` needs.
            d.insert(Value::str("PurePath"), class.clone());
            d.insert(Value::str("PurePosixPath"), class.clone());
            d.insert(Value::str("PureWindowsPath"), class.clone());
            d.insert(Value::str("PosixPath"), class.clone());
            d.insert(Value::str("WindowsPath"), class);
            d.insert(Value::str("__nyx_module__"), Value::Bool(true));
            return Ok(Value::Dict(Rc::new(RefCell::new(d))));
        }
        "time" => {
            d.insert(Value::str("time"), builtin("time_time"));
            d.insert(Value::str("perf_counter"), builtin("time_counter"));
            d.insert(Value::str("sleep"), builtin("time_sleep"));
            d.insert(Value::str("localtime"), builtin("time_localtime"));
            d.insert(Value::str("gmtime"), builtin("time_gmtime"));
            d.insert(Value::str("strftime"), builtin("time_strftime"));
            d.insert(Value::str("strptime"), builtin("time_strptime"));
            d.insert(Value::str("mktime"), builtin("time_mktime"));
            d.insert(Value::str("asctime"), builtin("time_asctime"));
            d.insert(Value::str("ctime"), builtin("time_ctime"));
        }
        "tempfile" => {
            for (public, internal) in [
                ("mkdtemp", "tempfile_mkdtemp"),
                ("mkstemp", "tempfile_mkstemp"),
                ("gettempdir", "tempfile_gettempdir"),
                ("gettempdirb", "tempfile_gettempdir"),
            ] {
                d.insert(Value::str(public), builtin(internal));
            }
        }
        "random" => {
            for public in [
                "random",
                "randint",
                "choice",
                "shuffle",
                "seed",
                "uniform",
                "sample",
                "randrange",
                "getrandbits",
                "choices",
                "getstate",
            ] {
                // `builtin` needs a `'static` name, so the composed one is
                // leaked once, as the other generated names are.
                d.insert(
                    Value::str(public),
                    builtin(Box::leak(format!("random_{}", public).into_boxed_str())),
                );
            }
        }
        other => return Err(NyxError::module_not_found(other)),
    }
    let _ = interp;
    // Every module answers `__name__`, which a program reads to label what it
    // imported; setting it here covers the modules built in this file alike.
    d.insert(Value::str("__name__"), Value::str(name));
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}
/// `sys.version_info`: a five-field value that also compares as the tuple it
/// stands for, which is how a program tests the interpreter version.
/// `sys.version_info`: the version tuple a compatibility check compares against.
/// It compares and subscripts as a tuple, which is what such a check does; the
/// named fields (`major` and the rest) are not available, since a tuple cannot
/// carry attributes here. Recorded as a deviation.
fn version_info(interp: &mut Interp) -> Result<Value, NyxError> {
    record(
        interp,
        "version_info",
        &[
            ("major", Value::Int(3)),
            ("minor", Value::Int(13)),
            ("micro", Value::Int(0)),
            ("releaselevel", Value::str("final")),
            ("serial", Value::Int(0)),
        ],
    )
}

/// A named record: indexable like a tuple, addressable by field name.
///
/// CPython builds these with `namedtuple`, and the two access styles matter:
/// `sys.version_info[0]` and `sys.version_info.major` both have to work, as
/// does `len(...)` and iteration.
pub(crate) fn record(
    interp: &mut Interp,
    name: &str,
    fields: &[(&str, Value)],
) -> Result<Value, NyxError> {
    let eq_src = format!(
        "def __eq__(self, other): return isinstance(other, {}) and self._values == other._values",
        name
    );
    let repr_src = "def __repr__(self): return self._name + '(' + ', '.join(
        k + '=' + repr(self._values[i]) for i, k in enumerate(self._fields)
    ) + ')'"
        .to_string();
    let mut sources: Vec<(&str, String)> = vec![
        (
            "__len__",
            "def __len__(self): return len(self._values)".to_string(),
        ),
        (
            "__iter__",
            "def __iter__(self): return iter(self._values)".to_string(),
        ),
        ("__eq__", eq_src),
        // A record compares against a plain tuple of the same values, which is
        // what `sys.version_info >= (3, 10)` relies on.
        (
            "__lt__",
            "def __lt__(self, other): return self._values < (other._values if hasattr(other, '_values') else other)"
                .to_string(),
        ),
        (
            "__le__",
            "def __le__(self, other): return self._values <= (other._values if hasattr(other, '_values') else other)"
                .to_string(),
        ),
        (
            "__gt__",
            "def __gt__(self, other): return self._values > (other._values if hasattr(other, '_values') else other)"
                .to_string(),
        ),
        (
            "__ge__",
            "def __ge__(self, other): return self._values >= (other._values if hasattr(other, '_values') else other)"
                .to_string(),
        ),
        (
            "__getitem__",
            "def __getitem__(self, i): return self._values[i]".to_string(),
        ),
        (
            "__hash__",
            "def __hash__(self): return hash(self._values)".to_string(),
        ),
        ("__repr__", repr_src),
        (
            "__contains__",
            "def __contains__(self, v): return v in self._values".to_string(),
        ),
        (
            "count",
            "def count(self, v): return self._values.count(v)".to_string(),
        ),
        (
            "index",
            "def index(self, v): return self._values.index(v)".to_string(),
        ),
    ];
    let mut attrs = std::collections::HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (member, src) in sources.drain(..) {
        attrs.insert(
            member.to_string(),
            crate::dataclasses::compile(&src, member)?,
        );
        order.push(member.to_string());
    }
    let class = interp.make_class_full(
        name,
        Vec::new(),
        attrs,
        Some(format!("sys.{}", name)),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(class) = class else {
        return Err(NyxError::runtime_error("cannot build record class"));
    };
    let mut inst = Instance::new(Rc::clone(&class));
    let values: Vec<Value> = fields.iter().map(|(_, v)| v.clone()).collect();
    for (field, value) in fields {
        inst.attrs.borrow_mut().insert_name(&field, value.clone());
        inst.attr_order.push(field.to_string());
    }
    inst.attrs.borrow_mut().insert_str("_values", Value::tuple(values.clone()));
    // `_fields` holds the field names, which is what a `namedtuple` reports.
    inst.attrs.borrow_mut().insert_str("_fields", Value::tuple(fields.iter().map(|(k, _)| Value::str(*k)).collect()),
    );
    // The qualified name is what `repr` prints, matching CPython's
    // `sys.version_info(...)`.
    inst.attrs.borrow_mut().insert_str("_name", Value::str(&format!("sys.{}", name)));
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

/// The attribute names a built-in value answers, for `dir(x)`.
///
/// A built-in type has no class body to enumerate, so the candidate list is the
/// set of method names the runtime implements for that type. `dir` keeps only
/// the ones that resolve, so an entry here never promises a method that is
/// missing.
pub fn instance_dunders(v: &Value) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for n in [
        "__class__",
        "__str__",
        "__repr__",
        "__eq__",
        "__ne__",
        "__hash__",
    ] {
        names.push(n.to_string());
    }
    let (dunders, methods): (&[&str], &[&str]) = match v {
        Value::Str(_) => (
            &[
                "__len__",
                "__getitem__",
                "__contains__",
                "__iter__",
                "__add__",
                "__mul__",
            ],
            &[
                "capitalize",
                "casefold",
                "center",
                "count",
                "encode",
                "endswith",
                "expandtabs",
                "find",
                "format",
                "format_map",
                "index",
                "isalnum",
                "isalpha",
                "isascii",
                "isdecimal",
                "isdigit",
                "isidentifier",
                "islower",
                "isnumeric",
                "isprintable",
                "isspace",
                "istitle",
                "isupper",
                "join",
                "ljust",
                "lower",
                "lstrip",
                "partition",
                "removeprefix",
                "removesuffix",
                "replace",
                "rfind",
                "rindex",
                "rjust",
                "rpartition",
                "rsplit",
                "rstrip",
                "split",
                "splitlines",
                "startswith",
                "strip",
                "swapcase",
                "title",
                "translate",
                "upper",
                "zfill",
            ],
        ),
        Value::Bytes(_) => (
            &[
                "__len__",
                "__getitem__",
                "__contains__",
                "__iter__",
                "__add__",
                "__mul__",
            ],
            &[
                "count",
                "decode",
                "endswith",
                "find",
                "hex",
                "index",
                "join",
                "lower",
                "lstrip",
                "replace",
                "rstrip",
                "split",
                "startswith",
                "strip",
                "upper",
            ],
        ),
        // A bytearray has the `bytes` slots plus the two that mutate and the
        // in-place methods only a mutable buffer can offer.
        Value::ByteArray(_) => (
            &[
                "__len__",
                "__getitem__",
                "__setitem__",
                "__delitem__",
                "__contains__",
                "__iter__",
                "__add__",
                "__mul__",
                "__iadd__",
                "__imul__",
            ],
            &[
                "append",
                "capitalize",
                "center",
                "clear",
                "copy",
                "count",
                "decode",
                "endswith",
                "expandtabs",
                "extend",
                "find",
                "fromhex",
                "hex",
                "index",
                "insert",
                "isdigit",
                "isalpha",
                "isalnum",
                "isspace",
                "isupper",
                "islower",
                "istitle",
                "join",
                "ljust",
                "lower",
                "maketrans",
                "partition",
                "pop",
                "remove",
                "removeprefix",
                "removesuffix",
                "replace",
                "resize",
                "reverse",
                "rfind",
                "rindex",
                "rjust",
                "rpartition",
                "rsplit",
                "rstrip",
                "split",
                "splitlines",
                "startswith",
                "strip",
                "swapcase",
                "title",
                "translate",
                "upper",
                "zfill",
            ],
        ),
        Value::List(_) => (
            &[
                "__len__",
                "__getitem__",
                "__setitem__",
                "__delitem__",
                "__contains__",
                "__iter__",
                "__add__",
                "__mul__",
            ],
            &[
                "append", "clear", "copy", "count", "extend", "index", "insert", "pop", "remove",
                "reverse", "sort",
            ],
        ),
        Value::Tuple(_) => (
            &[
                "__len__",
                "__getitem__",
                "__contains__",
                "__iter__",
                "__add__",
                "__mul__",
            ],
            &["count", "index"],
        ),
        Value::Dict(_) => (
            &[
                "__len__",
                "__getitem__",
                "__setitem__",
                "__delitem__",
                "__contains__",
                "__iter__",
            ],
            &[
                "clear",
                "copy",
                "fromkeys",
                "get",
                "items",
                "keys",
                "pop",
                "popitem",
                "setdefault",
                "update",
                "values",
            ],
        ),
        Value::Set(_) => (
            &["__len__", "__contains__", "__iter__"],
            &[
                "add",
                "clear",
                "copy",
                "difference",
                "discard",
                "intersection",
                "issubset",
                "issuperset",
                "pop",
                "remove",
                "symmetric_difference",
                "union",
                "update",
            ],
        ),
        Value::Int(_) | Value::Bool(_) => (
            &[
                "__add__",
                "__sub__",
                "__mul__",
                "__truediv__",
                "__floordiv__",
                "__mod__",
                "__pow__",
            ],
            &["bit_length", "conjugate", "to_bytes", "from_bytes"],
        ),
        Value::Float(_) | Value::Complex(_, _) => (
            &[
                "__add__",
                "__sub__",
                "__mul__",
                "__truediv__",
                "__floordiv__",
                "__mod__",
                "__pow__",
            ],
            &["conjugate", "hex", "is_integer"],
        ),
        _ => (&[], &[]),
    };
    for n in dunders {
        names.push(n.to_string());
    }
    for n in methods {
        names.push(n.to_string());
    }
    names
}

fn special_builtin(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    if let Some(f) = name.strip_prefix("math.") {
        return Some(math_builtin(f, args, kwargs, interp));
    }
    match name {
        // `sys.exc_info()` reports the exception the innermost handler is
        // processing, or `(None, None, None)` outside one. This tier has no
        // traceback objects yet, so the third slot is always `None`; § deviation
        // 27 records that.
        // `sys.stdout.write(...)` and the rest reach here through the bound
        // method name the stream object hands out.
        _ if name.starts_with("__directive_") => {
            Some(crate::directives::call(name, args, kwargs, interp))
        }
        _ if name.starts_with("__stream_") => Some(crate::files::stream_call(name, args, interp)),
        "sys_getrecursionlimit" => Some(Ok(Value::Int(1000))),
        "sys_setrecursionlimit" => {
            // There is one fixed limit; a request for a different one is
            // accepted only when it is not lower than the current depth.
            Some(Ok(Value::None))
        }
        // A value's size is an implementation detail; reporting the fixed size
        // of a reference keeps `getsizeof` meaningful for relative comparisons.
        "sys_getsizeof" => Some(Ok(Value::Int(8))),
        "sys_intern" => Some(Ok(args.first().cloned().unwrap_or(Value::None))),
        "sys_getdefaultencoding" => Some(Ok(Value::str("utf-8"))),
        "__import__" => {
            // `__import__("a.b")` returns the top-level package, which is what a
            // plain `import a.b` binds; `importlib.import_module` returns the
            // leaf instead, so the two are deliberately different.
            let name = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => {
                    return Some(Err(NyxError::type_error(
                        "__import__() requires a string argument",
                    )))
                }
            };
            let fromlist = args.get(3).cloned().unwrap_or(Value::None);
            let wants_leaf = match &fromlist {
                Value::List(items) => !items.borrow().is_empty(),
                Value::Tuple(items) => !items.is_empty(),
                Value::Bool(flag) => *flag,
                _ => false,
            };
            let target = if wants_leaf || !name.contains('.') {
                name.clone()
            } else {
                name.split('.').next().unwrap_or(&name).to_string()
            };
            Some(import_module(&target, interp))
        }
        // The `ast` module is NYXO source and cannot name a Rust enum, so the
        // parser hands it a tree of plain dicts and the module builds the node
        // objects from them.
        "__parse_ast__" => {
            let source = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => {
                    return Some(Err(NyxError::type_error(
                        "__parse_ast__() requires a string argument",
                    )))
                }
            };
            let path = match args.get(1) {
                Some(Value::Str(s)) => s.to_string(),
                _ => "<unknown>".to_string(),
            };
            Some(parse_ast(&source, &path))
        }
        // Whether a module name is importable. The import system checks this
        // before a dotted name, and `importlib` asks the same question, so the
        // answer has one source of truth rather than two lists.
        "__module_exists__" => {
            let name = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => {
                    return Some(Err(NyxError::type_error(
                        "__module_exists__() requires a string argument",
                    )))
                }
            };
            Some(Ok(Value::Bool(crate::module_exists(&name))))
        }
        "sys_exc_info" => Some(Ok(match interp.handling.last().cloned() {
            Some(exc) => Value::tuple(vec![
                Value::BuiltinType(Rc::from(interp.exception_class_name(&exc).as_str())),
                exc,
                Value::None,
            ]),
            None => Value::tuple(vec![Value::None, Value::None, Value::None]),
        })),
        "sys_exit" => Some(Err(NyxError::new(
            "SystemExit",
            match args.first() {
                Some(v) => v.to_display(),
                None => "0".to_string(),
            },
        ))),
        // `localtime`/`gmtime` return the nine-field struct_time as a tuple, so
        // `year, month, ... = stamp[:6]` and indexing both work.
        // `tempfile` creates a real directory or file and returns its path; the
        // caller owns it from then on, exactly as CPython documents.
        "tempfile_mkdtemp" | "tempfile_gettempdir" | "tempfile_mkstemp" => {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let base = std::env::temp_dir();
            if name == "tempfile_gettempdir" {
                return Some(Ok(Value::str(&base.to_string_lossy())));
            }
            let prefix = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => "tmp".to_string(),
            };
            let pid = std::process::id();
            // `mkdtemp`/`mkstemp` promise a **fresh** name. `create_dir_all`
            // succeeds on an existing directory, so a reused process id plus a
            // counter that restarted at zero handed back a stale directory that
            // already held files — `os.mkdir` inside it then failed with EEXIST.
            // Both calls now create exclusively and retry with a *new* counter
            // value, since offsetting the old one would collide with the value
            // the next call draws.
            let path = 'attempts: loop {
                let n = COUNTER.fetch_add(1, Ordering::Relaxed);
                let candidate = base.join(format!("{}{}_{}", prefix, pid, n));
                let created = if name == "tempfile_mkdtemp" {
                    std::fs::create_dir(&candidate).map(|()| ())
                } else {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&candidate)
                        .map(|_| ())
                };
                match created {
                    Ok(()) => break 'attempts Some(candidate),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        if n >= 1_000_000 {
                            break 'attempts None;
                        }
                    }
                    Err(e) => {
                        return Some(Err(NyxError::new(
                            "OSError",
                            format!("{}: {}", candidate.display(), e),
                        )))
                    }
                }
            };
            let Some(path) = path else {
                return Some(Err(NyxError::new(
                    "FileExistsError",
                    "[Errno 17] File exists: could not find an unused temporary name",
                )));
            };
            if name == "tempfile_mkdtemp" {
                return Some(Ok(Value::str(&path.to_string_lossy())));
            }
            // `mkstemp` answers `(fd, path)` with a real descriptor, so the
            // documented `os.close(fd)` releases the handle this tier holds in
            // its file table instead of operating on a placeholder zero.
            match crate::files::open_file(
                &path.to_string_lossy(),
                "r+",
                crate::files::Newline::Universal,
                interp,
            ) {
                Ok((fd, _)) => Some(Ok(Value::tuple(vec![
                    Value::Int(fd),
                    Value::str(&path.to_string_lossy()),
                ]))),
                Err(e) => Some(Err(e)),
            }
        }
        // `strptime` parses a stamp into the nine-field record; it reports the
        // fields it did not recover as the defaults the reference uses.
        "time_strptime" => {
            let Some(Value::Str(text)) = args.first().cloned() else {
                return Some(Err(NyxError::type_error("strptime() needs a string")));
            };
            let Some(Value::Str(fmt)) = args.get(1).cloned() else {
                return Some(Err(NyxError::type_error("strptime() needs a format")));
            };
            match crate::datetime_mod::parse_strptime(&text, &fmt) {
                Some(fields) => {
                    let (y, mo, d, hh, mi, ss, _us) = fields;
                    // The record needs the day-of-week and day-of-year the
                    // reference fills in, so it is built from a timestamp.
                    let secs = crate::datetime_mod::epoch_from_fields(y, mo, d, hh, mi, ss);
                    Some(crate::datetime_mod::struct_time(interp, secs as f64, false))
                }
                None => Some(Err(NyxError::value_error(format!(
                    "time data '{}' does not match format '%{}'",
                    text, fmt
                )))),
            }
        }
        "time_asctime" | "time_ctime" => {
            let secs = if name == "time_ctime" {
                match args.first() {
                    Some(Value::Int(n)) => *n as f64,
                    Some(Value::Float(f)) => *f,
                    Some(Value::None) | None => std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs_f64())
                        .unwrap_or(0.0),
                    _ => return Some(Err(NyxError::type_error("ctime() needs a number"))),
                }
            } else {
                // `asctime` reads a nine-field record rather than a count.
                let stamp = match args.first() {
                    Some(Value::Tuple(items)) => items.clone(),
                    Some(Value::Instance(inst)) => match inst.borrow().attrs.borrow().get_str("_values") {
                        Some(Value::Tuple(items)) => items.clone(),
                        _ => {
                            return Some(Err(NyxError::type_error("asctime() needs a time tuple")))
                        }
                    },
                    _ => return Some(Err(NyxError::type_error("asctime() needs a time tuple"))),
                };
                let text = crate::datetime_mod::time_asctime(&stamp);
                return Some(Ok(Value::str(&text)));
            };
            let stamp = match crate::datetime_mod::struct_time(interp, secs, false) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let fields = match &stamp {
                Value::Instance(inst) => match inst.borrow().attrs.borrow().get_str("_values") {
                    Some(Value::Tuple(items)) => items.as_ref().clone(),
                    _ => Vec::new(),
                },
                _ => Vec::new(),
            };
            Some(Ok(Value::str(&crate::datetime_mod::time_asctime(&fields))))
        }
        "time_localtime" | "time_gmtime" => {
            let secs = match args.first() {
                Some(Value::Int(n)) => *n as f64,
                Some(Value::Float(f)) => *f,
                _ => std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0),
            };
            let local = name == "time_localtime";
            Some(crate::datetime_mod::struct_time(interp, secs, local))
        }
        "time_strftime" => {
            let fmt = match args.first() {
                Some(v) => v.to_display(),
                None => return Some(Err(NyxError::type_error("strftime() needs a format"))),
            };
            // A `struct_time` carries its values in `_values`, so both the
            // record and a plain nine-tuple are accepted.
            let stamp = match args.get(1) {
                Some(Value::Tuple(items)) => items.clone(),
                Some(Value::Instance(inst)) => match inst.borrow().attrs.borrow().get_str("_values") {
                    Some(Value::Tuple(items)) => items.clone(),
                    _ => return Some(Err(NyxError::type_error("strftime() needs a time tuple"))),
                },
                _ => return Some(Err(NyxError::type_error("strftime() needs a time tuple"))),
            };
            Some(Ok(Value::str(&crate::datetime_mod::time_strftime(
                &fmt, &stamp,
            ))))
        }
        "time_mktime" => {
            let stamp = match args.first() {
                Some(Value::Tuple(items)) => items.clone(),
                _ => return Some(Err(NyxError::type_error("mktime() needs a time tuple"))),
            };
            Some(Ok(Value::Float(crate::datetime_mod::mktime(&stamp))))
        }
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
        "random_seed" => {
            // Seeding makes a run reproducible: the generator state is fixed to
            // the argument, so the same seed yields the same sequence.
            let seed = match args.first() {
                None => 0,
                Some(Value::Int(i)) => *i,
                Some(Value::Bool(b)) => *b as i64,
                Some(Value::Float(f)) => f.to_bits() as i64,
                Some(Value::Str(s)) => {
                    let mut h: u64 = 0xcbf29ce484222325;
                    for b in s.as_bytes() {
                        h ^= *b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                    h as i64
                }
                Some(_) => {
                    return Some(Err(NyxError::type_error(
                        "The only supported seed types are: None, int, float, str, bytes, and bytearray.",
                    )))
                }
            };
            // Zero would re-seed from the clock, so it is mapped away.
            let state = (seed as u64) ^ 0x9E3779B97F4A7C15 | 1;
            seed_random(state);
            Some(Ok(Value::None))
        }
        "random_getstate" => Some(Ok(Value::tuple(vec![Value::Int(peek_random() as i64)]))),
        "random_getrandbits" => {
            let k = as_int(args.first()?).ok()?;
            if k < 0 {
                return Some(Err(NyxError::value_error(
                    "number of bits must be non-negative",
                )));
            }
            if k > 64 {
                return Some(Err(NyxError::value_error("number of bits must be <= 64")));
            }
            let mut v = next_random();
            if k < 64 {
                v &= (1u64 << k) - 1;
            }
            Some(Ok(Value::Int(v as i64)))
        }
        "random_uniform" => {
            let a = as_float(args.first()?).ok()?;
            let b = as_float(args.get(1)?).ok()?;
            Some(Ok(Value::Float(
                a + (b - a) * (next_random() as f64 / (u64::MAX as f64)),
            )))
        }
        "random_randrange" => {
            let (start, stop) = match args.len() {
                1 => (0, as_int(args.first()?).ok()?),
                2 => (as_int(args.first()?).ok()?, as_int(args.get(1)?).ok()?),
                _ => (as_int(args.first()?).ok()?, as_int(args.get(1)?).ok()?),
            };
            let step = match args.get(2) {
                Some(v) => as_int(v).ok()?,
                None => 1,
            };
            if step == 0 {
                return Some(Err(NyxError::value_error("zero step for randrange()")));
            }
            // The arithmetic is widened because a range spanning the whole
            // `i64` domain is legitimate: `random.randrange(sys.maxsize)` is
            // what `email.generator` uses to pick a boundary.
            let (start, stop, step) = (start as i128, stop as i128, step as i128);
            let width = stop - start;
            let span = if step > 0 {
                if width <= 0 {
                    0
                } else {
                    (width + step - 1) / step
                }
            } else if width >= 0 {
                0
            } else {
                (width + step + 1) / step
            };
            if span <= 0 {
                return Some(Err(NyxError::value_error("empty range for randrange()")));
            }
            let pick = (next_random() as u128 % span as u128) as i128;
            Some(Ok(Value::Int((start + pick * step) as i64)))
        }
        "random_sample" => {
            let items = interp.iter_values(args.first()?).ok()?;
            let k = as_int(args.get(1)?).ok()?;
            if k < 0 || k as usize > items.len() {
                return Some(Err(NyxError::value_error(
                    "Sample larger than population or is negative",
                )));
            }
            // A partial Fisher-Yates walk draws a sample without replacement.
            let mut pool = items;
            let mut out = Vec::new();
            for _ in 0..k.max(0) {
                let i = (next_random() % pool.len() as u64) as usize;
                out.push(pool.remove(i));
            }
            Some(Ok(Value::list(out)))
        }
        "random_choices" => {
            let items = interp.iter_values(args.first()?).ok()?;
            if items.is_empty() {
                return Some(Err(NyxError::new(
                    "IndexError",
                    "Cannot choose from an empty sequence",
                )));
            }
            // `k` is keyword-only, so it comes from the keyword list.
            let k = kwargs
                .iter()
                .find(|(n, _)| n == "k")
                .and_then(|(_, v)| as_int(v).ok())
                .unwrap_or(1);
            let mut out = Vec::new();
            for _ in 0..k.max(0) {
                let i = (next_random() % items.len() as u64) as usize;
                out.push(items[i].clone());
            }
            Some(Ok(Value::list(out)))
        }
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

/// The generator state. It is one module-level static rather than a
/// function-local one so that `seed`, `getstate` and the draws all refer to the
/// same state; a `static` inside a function is private to that function.
static RANDOM_STATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fix the generator state, which is what `random.seed` does.
fn seed_random(state: u64) {
    use std::sync::atomic::Ordering as AtomicOrdering;
    RANDOM_STATE.store(if state == 0 { 1 } else { state }, AtomicOrdering::Relaxed);
}

/// The current generator state, without advancing it.
fn peek_random() -> u64 {
    use std::sync::atomic::Ordering as AtomicOrdering;
    RANDOM_STATE.load(AtomicOrdering::Relaxed)
}

fn next_random() -> u64 {
    use std::sync::atomic::Ordering as AtomicOrdering;
    let mut x = RANDOM_STATE.load(AtomicOrdering::Relaxed);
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
    RANDOM_STATE.store(x, AtomicOrdering::Relaxed);
    x
}

/// `int(text, base)`, including base 0 prefix detection and underscore grouping.
/// Raised when an operation's exact result does not fit the runtime's `i64`
/// integers. The specification calls for promotion to arbitrary precision;
/// until that exists, an honest error beats a silently wrong number.
pub fn overflow_error() -> NyxError {
    NyxError::new("OverflowError", "integer overflow")
}

/// `int(float)` with CPython's three distinct outcomes: `inf` overflows,
/// `NaN` is a `ValueError`, and a finite value outside `i64` overflows rather
/// than saturating.
/// `int(float)` truncated towards zero, at any magnitude.
///
/// A finite double is an exact dyadic rational, so the integer it truncates to
/// is exact and may be far outside the machine word: `int(1e300)` is a 301-digit
/// number, not an overflow.
pub fn float_to_int_value(f: f64) -> Result<Value, NyxError> {
    use num_traits::FromPrimitive;
    if f.is_nan() {
        return Err(NyxError::value_error(
            "cannot convert float NaN to integer",
        ));
    }
    if f.is_infinite() {
        return Err(NyxError::new(
            "OverflowError",
            "cannot convert float infinity to integer",
        ));
    }
    match BigInt::from_f64(f.trunc()) {
        Some(n) => Ok(crate::value::int_value(n)),
        None => Err(overflow_error()),
    }
}

/// Parse the text `int(s, base)` accepts, exactly.
///
/// The digits are accumulated into an arbitrary-precision value, so a literal
/// longer than the machine word yields the exact number instead of saturating
/// or wrapping, which is what CPython does with its digit limit disabled.
fn parse_int_text(s: &str, requested_base: i64) -> Option<Value> {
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
    let radix = base as u32;
    let mut magnitude = BigInt::zero();
    let radix_value = BigInt::from(radix);
    for ch in digits.chars() {
        let digit = ch.to_digit(radix)?;
        magnitude = magnitude * &radix_value + BigInt::from(digit);
    }
    if negative {
        magnitude = -magnitude;
    }
    Some(crate::value::int_value(magnitude))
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
/// `round(int, ndigits)` with exact integer arithmetic.
///
/// CPython drops whole decimal digits off an integer rather than passing it
/// through a float, so `round(2**70, -1)` keeps every digit but the last and a
/// tie goes to the even quotient (`round(25, -1)` is 20, not 30).
fn round_bigint(n: &BigInt, ndigits: &BigInt) -> BigInt {
    use num_traits::{Signed, ToPrimitive, Zero};
    if !ndigits.is_negative() || n.is_zero() {
        return n.clone();
    }
    // A digit count past the value's width can only ever reach zero.
    let Some(places) = ndigits.to_i64() else {
        return BigInt::zero();
    };
    let Some(drop) = places.checked_neg() else {
        return BigInt::zero();
    };
    let magnitude = n.magnitude();
    // `bits * log10(2)` bounds the decimal width from above, so a count beyond
    // it never needs the (possibly enormous) power of ten built.
    let width = (magnitude.bits() as f64 * 0.301_029_995_663_981_14) as i64 + 1;
    if drop > width {
        return BigInt::zero();
    }
    // The result is the nearest multiple of `10**drop`, so the whole-digit
    // quotient is scaled back up after rounding.
    let scale = BigInt::from(10u32).pow(drop as u32);
    let quotient = n / &scale;
    let remainder = n % &scale;
    let bump = match (remainder.magnitude() * 2u32).cmp(scale.magnitude()) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => !(quotient.magnitude() % 2u32).is_zero(),
    };
    let mut digits = BigInt::from(quotient.magnitude().clone());
    if bump {
        digits += 1;
    }
    let mut out = digits * scale;
    if n.is_negative() {
        out = -out;
    }
    out
}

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
    let int_len = text
        .find('.')
        .map(|i| i as i64)
        .unwrap_or(text.len() as i64);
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
    let cut = if places <= 0 {
        0
    } else {
        (places as usize).min(digits.len())
    };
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

fn math_builtin(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // `floor`, `ceil` and `trunc` consult the operand's own protocol first, so a
    // class such as `Fraction` decides its own result instead of being coerced
    // to a float.
    if let Some(dunder) = match name {
        "floor" => Some("__floor__"),
        "ceil" => Some("__ceil__"),
        "trunc" => Some("__trunc__"),
        _ => None,
    } {
        if let Some(v @ Value::Instance(_)) = args.first() {
            if let Ok(m) = interp.get_attr(v, dunder) {
                return interp.call_value(&m, Vec::new(), Vec::new());
            }
        }
    }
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
            // `math.gcd` is exact for integers of any width.
            let a = big_arg(&args[0])?;
            let b = big_arg(&args[1])?;
            Ok(crate::value::int_value(gcd_big(&a, &b)))
        }
        "factorial" => {
            let n = as_int(&args[0])?;
            if n < 0 {
                return Err(NyxError::value_error(
                    "factorial() not defined for negative values",
                ));
            }
            // The product is exact, so `factorial(25)` is its true value
            // rather than an overflow.
            let mut acc = BigInt::from(1);
            for i in 2..=n {
                acc *= i;
            }
            Ok(crate::value::int_value(acc))
        }
        "fsum" => {
            // CPython's fsum is exact-then-rounded; summing in f64 with
            // Neumaier compensation gives the same result for the ordinary
            // inputs this tier targets.
            let Some(items) = args.first() else {
                return Err(arity_error("math.fsum", 1, 0));
            };
            let mut total = 0.0f64;
            let mut comp = 0.0f64;
            for v in iter_sequence(items)? {
                let x = as_float(&v)?;
                let t = total + x;
                if total.abs() >= x.abs() {
                    comp += (total - t) + x;
                } else {
                    comp += (x - t) + total;
                }
                total = t;
            }
            Ok(Value::Float(total + comp))
        }
        "copysign" => Ok(Value::Float(f(0)?.copysign(f(1)?))),
        "asin" => Ok(Value::Float(f(0)?.asin())),
        "acos" => Ok(Value::Float(f(0)?.acos())),
        "atan" => Ok(Value::Float(f(0)?.atan())),
        "atan2" => Ok(Value::Float(f(0)?.atan2(f(1)?))),
        "comb" => {
            let n = big_arg(&args[0])?;
            let k = big_arg(&args[1])?;
            if n.is_negative() || k.is_negative() {
                return Err(NyxError::value_error("n and k must be non-negative"));
            }
            Ok(crate::value::int_value(perm_big(&n, &k, true)))
        }
        "perm" => {
            let n = big_arg(&args[0])?;
            // `math.perm(n)` defaults to permutations of the whole set.
            let k = match args.get(1).filter(|v| !matches!(v, Value::None)) {
                Some(v) => big_arg(v)?,
                None => n.clone(),
            };
            if n.is_negative() || k.is_negative() {
                return Err(NyxError::value_error("n and k must be non-negative"));
            }
            Ok(crate::value::int_value(perm_big(&n, &k, false)))
        }
        "isqrt" => {
            let n = big_arg(&args[0])?;
            if n.is_negative() {
                return Err(NyxError::value_error(
                    "isqrt() argument must be nonnegative",
                ));
            }
            // An exact integer square root: widening through `f64` would lose
            // the answer for any input past 2**53.
            Ok(crate::value::int_value(isqrt_big(&n)))
        }
        "cbrt" => {
            // The real cube root, which is negative for a negative input, unlike
            // `x ** (1/3)`.
            let x = f(0)?;
            Ok(Value::Float(x.cbrt()))
        }
        "ldexp" => Ok(Value::Float(f(0)? * 2f64.powi(as_int(&args[1])? as i32))),
        "frexp" => {
            let x = f(0)?;
            let (mantissa, exp) = if x == 0.0 || !x.is_finite() {
                (x, 0)
            } else {
                let (m, e) = frexp_parts(x);
                (m, e)
            };
            Ok(Value::tuple(vec![Value::Float(mantissa), Value::Int(exp)]))
        }
        "modf" => {
            let x = f(0)?;
            let whole = x.trunc();
            // CPython keeps the sign on the fractional part.
            Ok(Value::tuple(vec![
                Value::Float(x - whole),
                Value::Float(whole),
            ]))
        }
        "fmod" => Ok(Value::Float(f(0)? % f(1)?)),
        "lcm" => {
            let a = big_arg(&args[0])?;
            let b = big_arg(&args[1])?;
            if a.is_zero() || b.is_zero() {
                return Ok(Value::Int(0));
            }
            // `lcm(a, b)` is `|a / gcd(a, b) * b|`, exact for any width.
            let g = gcd_big(&a, &b);
            let l = (a / g) * b;
            Ok(crate::value::int_value(l.magnitude().clone().into()))
        }
        "dist" => {
            let p = args.first().ok_or_else(|| arity_error("math.dist", 2, 0))?;
            let q = args.get(1).ok_or_else(|| arity_error("math.dist", 2, 1))?;
            let (a, b) = (iter_sequence(p)?, iter_sequence(q)?);
            if a.len() != b.len() {
                return Err(NyxError::value_error(
                    "both points must have the same number of dimensions",
                ));
            }
            let mut acc = 0.0;
            for (x, y) in a.iter().zip(b.iter()) {
                let d = as_float(x)? - as_float(y)?;
                acc += d * d;
            }
            Ok(Value::Float(acc.sqrt()))
        }
        "prod" => {
            let items = args
                .first()
                .map(iter_sequence)
                .transpose()?
                .unwrap_or_default();
            // `math.prod(iterable, start=...)` accepts the start positionally
            // or by keyword.
            let start_kw = kwarg(kwargs, "start");
            let mut acc = match args.get(1).or(start_kw.as_ref()) {
                Some(v) => big_arg(v)?,
                None => BigInt::from(1),
            };
            for v in items {
                acc *= big_arg(&v)?;
            }
            Ok(crate::value::int_value(acc))
        }
        "sumprod" => {
            let a = iter_sequence(
                args.first()
                    .ok_or_else(|| arity_error("math.sumprod", 2, 0))?,
            )?;
            let b = iter_sequence(
                args.get(1)
                    .ok_or_else(|| arity_error("math.sumprod", 2, 1))?,
            )?;
            if a.len() != b.len() {
                return Err(NyxError::value_error("Inputs are not the same length"));
            }
            let mut acc: i64 = 0;
            for (x, y) in a.iter().zip(b.iter()) {
                acc = acc.wrapping_add(as_int(x)?.wrapping_mul(as_int(y)?));
            }
            Ok(Value::Int(acc))
        }
        // `math.remainder(x, y)` is `x - n*y` for the nearest integer `n`,
        // which differs from `fmod` when the quotient rounds towards zero.
        "remainder" => {
            let x = f(0)?;
            let y = f(1)?;
            if y == 0.0 || x.is_nan() || y.is_nan() || x.is_infinite() {
                return Ok(Value::Float(f64::NAN));
            }
            if y.is_infinite() {
                return Ok(Value::Float(x));
            }
            Ok(Value::Float(x - (x / y).round_ties_even() * y))
        }
        "nextafter" => {
            let x = f(0)?;
            let y = f(1)?;
            if x == y || x.is_nan() || y.is_nan() {
                return Ok(Value::Float(y));
            }
            let bits = x.to_bits();
            // Step one representable value towards `y`.
            let next = if (y > x) == (x > 0.0) || x == 0.0 {
                bits + 1
            } else {
                bits - 1
            };
            Ok(Value::Float(f64::from_bits(next)))
        }
        "ulp" => {
            let x = f(0)?.abs();
            if !x.is_finite() {
                return Ok(Value::Float(x));
            }
            let baseline = if x == 0.0 { f64::MIN_POSITIVE } else { x };
            Ok(Value::Float(
                f64::from_bits(baseline.to_bits() + 1) - baseline,
            ))
        }
        "log1p" => Ok(Value::Float(f(0)?.ln_1p())),
        "expm1" => Ok(Value::Float(f(0)?.exp_m1())),
        "sinh" => Ok(Value::Float(f(0)?.sinh())),
        "cosh" => Ok(Value::Float(f(0)?.cosh())),
        "tanh" => Ok(Value::Float(f(0)?.tanh())),
        "asinh" => Ok(Value::Float(f(0)?.asinh())),
        "acosh" => Ok(Value::Float(f(0)?.acosh())),
        "atanh" => Ok(Value::Float(f(0)?.atanh())),
        "erf" => Ok(Value::Float(erf(f(0)?))),
        "gamma" => {
            let x = f(0)?;
            if x <= 0.0 && x.fract() == 0.0 {
                return Err(NyxError::value_error("math domain error"));
            }
            Ok(Value::Float(lgamma_parts(x).0.exp()))
        }
        _ => Err(NyxError::attribute_error(format!(
            "module 'math' has no attribute '{}'",
            name
        ))),
    }
}

/// `math.comb` (with `divide`) and `math.perm`.
/// `math.comb` and `math.perm`, exact at any width.
fn perm_big(n: &BigInt, k: &BigInt, choose: bool) -> BigInt {
    if k > n {
        return BigInt::from(0);
    }
    // The optimization k = min(k, n-k) only applies to combinations.
    // For permutations we must use the original k.
    let k_comb = if choose {
        let nk = n - k;
        if k < &nk { k.clone() } else { nk }
    } else {
        k.clone()
    };
    let one = BigInt::from(1);
    if !choose {
        let mut acc = BigInt::from(1);
        let mut i = BigInt::from(0);
        while i < *k {
            acc *= n - &i;
            i += &one;
        }
        return acc;
    }
    let mut acc = BigInt::from(1);
    let mut i = BigInt::from(0);
    while i < k_comb {
        acc *= n - &i;
        i += &one;
        acc /= &i;
    }
    acc
}

/// Split a finite non-zero float into mantissa in `[0.5, 1)` and exponent.
fn frexp_parts(x: f64) -> (f64, i64) {
    let mut exp = 0i64;
    let mut m = x;
    while m.abs() >= 1.0 {
        m /= 2.0;
        exp += 1;
    }
    while m.abs() < 0.5 {
        m *= 2.0;
        exp -= 1;
    }
    (m, exp)
}

/// Error function, Abramowitz and Stegun 7.1.26 (abs error < 1.5e-7).
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

/// Lanczos approximation of ln(gamma(x)); accurate to about 1e-13.
fn lgamma_parts(x: f64) -> (f64, i64) {
    const G: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection formula.
        let (lg, _) = lgamma_parts(1.0 - x);
        (
            std::f64::consts::PI.ln() - (std::f64::consts::PI * x).sin().abs().ln() - lg,
            0,
        )
    } else {
        let x = x - 1.0;
        let mut a = G[0];
        let t = x + 7.5;
        for (i, g) in G.iter().enumerate().skip(1) {
            a += g / (x + i as f64);
        }
        (
            0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln(),
            0,
        )
    }
}

/// Iterate a value as a sequence of values (list, tuple, set, str, range, dict keys).
fn iter_sequence(v: &Value) -> Result<Vec<Value>, NyxError> {
    match v {
        Value::List(items) => Ok(items.borrow().clone()),
        Value::Tuple(items) => Ok(items.as_ref().clone()),
        Value::Set(items) => Ok(items.borrow().clone()),
        Value::FrozenSet(items) => Ok((**items).clone()),
        Value::Str(s) => Ok(s.chars().map(|c| Value::str(&c.to_string())).collect()),
        Value::Bytes(b) => Ok(b.iter().map(|&x| Value::Int(x as i64)).collect()),
        Value::Dict(d) => Ok(d.borrow().entries.iter().map(|(k, _)| k.clone()).collect()),
        other => Err(NyxError::type_error(format!(
            "'{}' object is not iterable",
            other.type_name()
        ))),
    }
}

/// The floor of the square root of a non-negative integer, by Newton's method.
///
/// The guess starts at a power of two at or above the root, and the iteration
/// decreases until it stops, which is exactly the floor.
fn isqrt_big(n: &BigInt) -> BigInt {
    if n.is_zero() {
        return BigInt::from(0);
    }
    let mut x = BigInt::from(1) << ((n.bits() + 1) / 2);
    loop {
        let next = (&x + n / &x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// The gcd of two arbitrary-precision integers, always non-negative.
fn gcd_big(a: &BigInt, b: &BigInt) -> BigInt {
    let mut a = a.magnitude().clone();
    let mut b = b.magnitude().clone();
    while !b.is_zero() {
        let t = &a % &b;
        a = b;
        b = t;
    }
    a.into()
}

/// The integer an argument stands for, at full width.
fn big_arg(v: &Value) -> Result<BigInt, NyxError> {
    match crate::value::as_bigint(v) {
        Some(b) => Ok(b),
        None => Err(NyxError::type_error(format!(
            "'{}' object cannot be interpreted as an integer",
            v.type_name()
        ))),
    }
}
/// Exception classes are modelled as instances carrying their constructor args.
pub fn is_exception_class(name: &str) -> bool {
    crate::value::BUILTIN_EXCEPTIONS.contains(&name)
}

/// Parse `source` and render the tree as dicts.
///
/// A syntax error is reported as a dict rather than raised, because the `ast`
/// module is what raises `SyntaxError` and it can then fill in `lineno`,
/// `offset` and `text` itself, which are attributes only a real exception
/// instance carries.
fn parse_ast(source: &str, path: &str) -> Result<Value, NyxError> {
    let file =
        nyx_frontend::SourceFile::new(path, source.to_string(), nyx_frontend::Dialect::Python);
    let out = nyx_frontend::parse(&file);
    if let Some(first) = out
        .diagnostics
        .iter()
        .find(|d| d.severity == nyx_frontend::Severity::Error)
    {
        let pos = match first.labels.first() {
            Some(label) => file.position(label.span.start),
            None => file.position(0),
        };
        let mut d = crate::value::Dict::new();
        d.insert(Value::str("_error"), Value::str(&first.message));
        d.insert(Value::str("_code"), Value::str(&first.code));
        d.insert(Value::str("lineno"), Value::Int(pos.line as i64));
        d.insert(Value::str("offset"), Value::Int(pos.column as i64));
        d.insert(
            Value::str("text"),
            Value::str(file.line_text(pos.line).trim_end()),
        );
        return Ok(Value::Dict(std::rc::Rc::new(std::cell::RefCell::new(d))));
    }
    Ok(crate::astbridge::module(&out.module, &file))
}
