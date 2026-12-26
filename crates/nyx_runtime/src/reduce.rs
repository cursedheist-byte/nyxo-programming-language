//! The `object` reduce protocol: `__getstate__`, `__setstate__`, `__reduce__`
//! and `__reduce_ex__`.
//!
//! CPython implements these in `Objects/typeobject.c` — `object_getstate_default`,
//! `reduce_newobj`, `_common_reduce` and `object__reduce_ex___impl` — on top of
//! `copyreg`. Their results are ordinary tuples that a pickler or `copy`
//! consumes, so this module builds exactly the shape CPython builds:
//!
//! * protocol 0 and 1 report `(_reconstructor, (cls, base, state))` with the
//!   state appended only when there is one;
//! * protocol 2 and above report
//!   `(__newobj__, (cls, *newargs), state, listiter, dictiter)`.
//!
//! A type that defines its own `__reduce__` (`set`, `frozenset`, `range`,
//! `slice`, `Ellipsis`, `NotImplemented` and every `BaseException`) bypasses
//! both shapes, because `object.__reduce_ex__` calls the override first.

use crate::builtins;
use crate::interp::Interp;
use crate::value::{Class, DictViewKind, NyxError, Value};
use std::rc::Rc;

/// The type a value reduces as: a user class, or a built-in type name.
enum TypeRef {
    Class(Rc<Class>),
    Builtin(Rc<str>),
}

impl TypeRef {
    fn to_value(&self) -> Value {
        match self {
            TypeRef::Class(c) => Value::Class(Rc::clone(c)),
            TypeRef::Builtin(n) => Value::BuiltinType(Rc::clone(n)),
        }
    }

    fn name(&self) -> String {
        match self {
            TypeRef::Class(c) => c.name.clone(),
            TypeRef::Builtin(n) => n.to_string(),
        }
    }
}

fn type_ref(interp: &mut Interp, obj: &Value) -> TypeRef {
    if let Value::Instance(inst) = obj {
        return TypeRef::Class(Rc::clone(&inst.borrow().class));
    }
    match obj {
        Value::None => TypeRef::Builtin(Rc::from("NoneType")),
        Value::Ellipsis => TypeRef::Builtin(Rc::from("ellipsis")),
        Value::NotImplemented => TypeRef::Builtin(Rc::from("NotImplementedType")),
        Value::Property(_) => TypeRef::Builtin(Rc::from("property")),
        Value::Super(_) => TypeRef::Builtin(Rc::from("super")),
        other => TypeRef::Builtin(Rc::from(other.type_name().as_ref())),
    }
    .tap_builtin(interp, obj)
}

impl TypeRef {
    /// A value whose `type()` the runtime answers through `builtins::builtin_type_value`
    /// keeps that answer; nothing else to do here.
    fn tap_builtin(self, _interp: &mut Interp, _obj: &Value) -> TypeRef {
        self
    }
}

/// The first built-in step in `class`'s linearisation, which is the base
/// `copyreg._reduce_ex` stops at: a built-in type is not a heap type.
fn first_builtin_step(interp: &Interp, class: &Rc<Class>) -> Option<String> {
    for item in interp.mro_named(class) {
        match item {
            crate::interp::MroItem::BuiltinType(t) => {
                if let Value::BuiltinType(name) = t {
                    return Some(name.to_string());
                }
            }
            crate::interp::MroItem::Class(c) => {
                if crate::interp::is_builtin_type_name(&c.name) {
                    return Some(c.name.clone());
                }
            }
        }
    }
    None
}

/// The built-in container a type descends from, when the reduce protocol has
/// to transport its items rather than its attributes.
fn container_kind(ty: &TypeRef, interp: &Interp) -> Option<&'static str> {
    let name = match ty {
        TypeRef::Builtin(n) => n.to_string(),
        TypeRef::Class(c) => first_builtin_step(interp, c)?,
    };
    match name.as_str() {
        "list" => Some("list"),
        "dict" => Some("dict"),
        _ => None,
    }
}

/// The built-in payload a value carries: an instance's seeded base value, or
/// the value itself.
fn payload(obj: &Value) -> Option<Value> {
    match obj {
        Value::Instance(inst) => inst.borrow().builtin.clone(),
        other => Some(other.clone()),
    }
}

/// The module function a reduce tuple names, resolved through the real module
/// so it is the same function object `copyreg` exports.
fn copyreg_fn(interp: &mut Interp, name: &str) -> Result<Value, NyxError> {
    let module = builtins::import_module("copyreg", interp)?;
    interp.get_attr(&module, name)
}

/// `object_getstate_default(obj, required=0)`.
///
/// `None` when there is no state, the `__dict__` when the object has one and no
/// slots, and `(dict_or_None, slots)` when it has slots.
pub fn getstate(interp: &mut Interp, obj: &Value) -> Result<Value, NyxError> {
    let Value::Instance(inst_rc) = obj else {
        // A plain value keeps all of its state in the reduce tuple itself.
        return Ok(Value::None);
    };
    let (class, table) = {
        let inst = inst_rc.borrow();
        (Rc::clone(&inst.class), Rc::clone(&inst.attrs))
    };
    let has_dict = interp.class_has_dict(&class);
    let slots = interp.class_slots(&class);
    // Only a slot that currently holds something is part of the state; CPython
    // reads each name and skips a slot whose attribute is absent.
    let mut slot_state = crate::value::Dict::new();
    for name in &slots {
        if let Ok(value) = interp.get_attr(obj, name) {
            slot_state.insert_str(name, value);
        }
    }
    let dict_state = if has_dict && table.borrow().len() > 0 {
        Value::Dict(Rc::clone(&table))
    } else {
        Value::None
    };
    if slot_state.len() == 0 {
        return Ok(dict_state);
    }
    Ok(Value::tuple(vec![
        dict_state,
        Value::Dict(Rc::new(std::cell::RefCell::new(slot_state))),
    ]))
}

/// `object.__setstate__(self, state)`.
pub fn setstate(interp: &mut Interp, obj: &Value, state: &Value) -> Result<Value, NyxError> {
    let Value::Instance(inst_rc) = obj else {
        return Err(NyxError::attribute_error(format!(
            "'{}' object has no attribute '__setstate__'",
            obj.type_name()
        )));
    };
    let (dict_state, slot_state) = match state {
        Value::Tuple(items) if items.len() == 2 => (items[0].clone(), items[1].clone()),
        other => (other.clone(), Value::None),
    };
    if let Value::Dict(map) = &dict_state {
        let pairs = map.borrow().entries.clone();
        for (k, v) in pairs {
            let Value::Str(name) = &k else { continue };
            inst_rc
                .borrow_mut()
                .attrs
                .borrow_mut()
                .insert_name(name, v);
        }
    }
    if let Value::Dict(map) = &slot_state {
        let pairs = map.borrow().entries.clone();
        for (k, v) in pairs {
            let Value::Str(name) = &k else { continue };
            let name = name.to_string();
            interp.set_attr(obj, &name, v)?;
        }
    }
    Ok(Value::None)
}

/// `BaseException.__reduce__`: `(type, args)` or `(type, args, dict)`.
fn exception_reduce(obj: &Value) -> Value {
    let Value::Instance(inst_rc) = obj else {
        return Value::None;
    };
    let (class, args, extra) = {
        let inst = inst_rc.borrow();
        let args = inst
            .attrs
            .borrow()
            .get_str("args")
            .unwrap_or_else(|| Value::tuple(Vec::new()));
        let mut extra = Vec::new();
        for name in inst.attr_order.iter() {
            let table = inst.attrs.borrow();
            // `args` and the exception-state fields are C slots in CPython,
            // not `__dict__` entries, so they never appear in the reduce
            // dict. The runtime keeps them in the same table for want of a
            // separate struct, so they are filtered here.
            if matches!(
                name.as_str(),
                "args"
                    | "__traceback__"
                    | "__cause__"
                    | "__context__"
                    | "__suppress_context__"
                    | "message"
                    | "exceptions"
            ) {
                continue;
            }
            if let Some(v) = table.get_name(name) {
                extra.push((Value::str(name), v));
            }
        }
        (Rc::clone(&inst.class), args, extra)
    };
    let mut out = vec![Value::Class(class), args];
    if !extra.is_empty() {
        let mut table = crate::value::Dict::new();
        for (k, v) in extra {
            table.insert(k, v);
        }
        out.push(Value::Dict(Rc::new(std::cell::RefCell::new(table))));
    }
    Value::tuple(out)
}

/// The `__reduce__` a built-in container type defines itself, which
/// `object.__reduce_ex__` calls before the generic shapes.
fn container_reduce(
    interp: &mut Interp,
    obj: &Value,
    ty: &TypeRef,
    proto: i64,
) -> Option<Value> {
    let name = ty.name();
    let base = match &name[..] {
        "set" | "frozenset" => "set",
        "range" => "range",
        "slice" => "slice",
        "bytearray" => "bytearray",
        _ => return None,
    };
    let _ = interp;
    let items = payload(obj)?;
    let out = match base {
        "set" => Value::tuple(vec![
            ty.to_value(),
            Value::tuple(vec![Value::list(match &items {
                Value::Set(s) => s.borrow().to_vec(),
                Value::FrozenSet(s) => s.as_ref().clone(),
                Value::List(l) => l.borrow().clone(),
                other => vec![other.clone()],
            })]),
            match state_for_reduce(interp, obj) {
                Ok(v) => v,
                Err(_) => Value::None,
            },
        ]),
        "range" => {
            // Every bound travels at its exact width, so pickling a range
            // beyond the machine word reproduces it unchanged.
            let parts = match &items {
                Value::Range(..) | Value::WideRange(_) => {
                    let r = crate::value::range_parts(&items).expect("matched a range");
                    vec![
                        crate::value::int_value(r.start),
                        crate::value::int_value(r.stop),
                        crate::value::int_value(r.step),
                    ]
                }
                _ => vec![Value::Int(0), Value::Int(0), Value::Int(1)],
            };
            Value::tuple(vec![ty.to_value(), Value::tuple(parts)])
        }
        "bytearray" => {
            let bytes = match &items {
                Value::ByteArray(b) => b.borrow().clone(),
                _ => Vec::new(),
            };
            let args = if bytes.is_empty() {
                Value::tuple(Vec::new())
            } else if proto < 3 {
                // Protocol 0-2 cannot carry raw bytes, so the buffer travels
                // as the latin-1 decoding CPython uses for the same reason.
                let text: String = bytes.iter().map(|&b| b as char).collect();
                Value::tuple(vec![Value::str(&text), Value::str("latin-1")])
            } else {
                Value::tuple(vec![Value::bytes(bytes)])
            };
            return Some(Value::tuple(vec![ty.to_value(), args, Value::None]));
        }
        _ => {
            let (start, stop, step) = match &items {
                Value::Slice(a, b, c) => (*a, *b, *c),
                _ => (None, None, None),
            };
            Value::tuple(vec![
                ty.to_value(),
                Value::tuple(vec![
                    start.map(Value::Int).unwrap_or(Value::None),
                    stop.map(Value::Int).unwrap_or(Value::None),
                    step.map(Value::Int).unwrap_or(Value::None),
                ]),
            ])
        }
    };
    Some(out)
}

/// The singletons that reduce to their own source form.
fn singleton_reduce(ty: &TypeRef) -> Option<Value> {
    match ty.name().as_str() {
        "ellipsis" | "Ellipsis" => Some(Value::str("Ellipsis")),
        "NotImplementedType" => Some(Value::str("NotImplemented")),
        _ => None,
    }
}

pub fn reduce(interp: &mut Interp, obj: &Value) -> Result<Value, NyxError> {
    reduce_ex(interp, obj, 0)
}

/// `object.__reduce_ex__(self, protocol)`.
pub fn reduce_ex(interp: &mut Interp, obj: &Value, proto: i64) -> Result<Value, NyxError> {
    let ty = type_ref(interp, obj);
    // `object__reduce_ex___impl` asks the object for `__reduce__` first, and
    // an override runs instead of every generic shape below. A built-in
    // container's `__reduce__` is not in a class's `attrs`, so only a body the
    // program wrote (an exception included) is reached here.
    if let Value::Instance(inst_rc) = obj {
        let class = Rc::clone(&inst_rc.borrow().class);
        if let Some(Value::Function(_))
        | Some(Value::StaticMethod(_))
        | Some(Value::BoundBuiltin(_, _)) = interp.class_lookup(&class, "__reduce__")
        {
            let method = interp.get_attr(obj, "__reduce__")?;
            return interp.call_value(&method, Vec::new(), Vec::new());
        }
    }
    // Every other exception reduces as `(type, args[, dict])`.
    if let Value::Instance(inst) = obj {
        if inst.borrow().inherits_exception() {
            return Ok(exception_reduce(obj));
        }
    }
    if let Some(v) = singleton_reduce(&ty) {
        return Ok(v);
    }
    if container_reduce(interp, obj, &ty, proto).is_some() {
        return Ok(container_reduce(interp, obj, &ty, proto).unwrap());
    }
    if proto >= 2 {
        reduce_newobj(interp, obj, &ty)
    } else {
        reduce_protocol0(interp, obj, &ty)
    }
}

/// Protocol 0 and 1: `(_reconstructor, (cls, base, state))`.
fn reduce_protocol0(interp: &mut Interp, obj: &Value, ty: &TypeRef) -> Result<Value, NyxError> {
    let base_name = match ty {
        TypeRef::Builtin(n) => n.to_string(),
        TypeRef::Class(c) => first_builtin_step(interp, c).unwrap_or_else(|| "object".into()),
    };
    // `copyreg._reduce_ex` refuses an exact built-in type with protocol 0,
    // because its `cls` and the base the walk stops at are the same object.
    if base_name == ty.name() {
        return Err(NyxError::type_error(format!(
            "cannot pickle '{}' object",
            ty.name()
        )));
    }
    let base = if base_name == "object" {
        Value::BuiltinType(Rc::from("object"))
    } else {
        Value::BuiltinType(Rc::from(base_name.as_str()))
    };
    let args = Value::tuple(vec![ty.to_value(), base, protocol0_state(interp, obj, ty)?]);
    let recon = copyreg_fn(interp, "_reconstructor")?;
    Ok(match state_for_reduce(interp, obj)? {
        Value::None => Value::tuple(vec![recon, args]),
        state => Value::tuple(vec![recon, args, state]),
    })
}

/// The `base(self)` value a protocol-0 tuple carries.
fn protocol0_state(interp: &mut Interp, obj: &Value, ty: &TypeRef) -> Result<Value, NyxError> {
    let Some(payload) = payload(obj) else {
        return Ok(Value::None);
    };
    let base_name = match ty {
        TypeRef::Builtin(n) => n.to_string(),
        TypeRef::Class(c) => first_builtin_step(interp, c).unwrap_or_else(|| "object".into()),
    };
    Ok(match base_name.as_str() {
        "object" => Value::None,
        "list" => match &payload {
            Value::List(items) => Value::list(items.borrow().clone()),
            other => other.clone(),
        },
        "dict" => match &payload {
            Value::Dict(d) => Value::Dict(Rc::clone(d)),
            other => other.clone(),
        },
        "tuple" => match &payload {
            Value::Tuple(t) => Value::tuple(t.as_ref().clone()),
            other => other.clone(),
        },
        _ => payload,
    })
}

/// Protocol 2 and above: `(__newobj__, (cls, *newargs), state, listiter,
/// dictiter)`.
fn reduce_newobj(interp: &mut Interp, obj: &Value, ty: &TypeRef) -> Result<Value, NyxError> {
    let kind = container_kind(ty, interp);
    let (newargs, newkwargs) = new_arguments(interp, obj)?;
    let mut args = vec![ty.to_value()];
    args.extend(newargs);
    let mut newargs_tuple = Value::tuple(args);
    let state = state_for_reduce(interp, obj)?;
    let (listiter, dictiter) = match kind {
        Some("list") => {
            let items = match payload(obj) {
                Some(Value::List(items)) => items.borrow().clone(),
                _ => Vec::new(),
            };
            (interp.make_list_iterator(items, "list_iterator"), Value::None)
        }
        Some("dict") => {
            let pairs = match payload(obj) {
                Some(Value::Dict(d)) => d
                    .borrow()
                    .entries
                    .iter()
                    .map(|(k, v)| Value::tuple(vec![k.clone(), v.clone()]))
                    .collect(),
                _ => Vec::new(),
            };
            (
                Value::None,
                interp.make_list_iterator(pairs, "dict_itemiterator"),
            )
        }
        _ => (Value::None, Value::None),
    };
    let func = if newkwargs.is_empty() {
        copyreg_fn(interp, "__newobj__")?
    } else {
        let mut table = crate::value::Dict::new();
        for (k, v) in newkwargs {
            table.insert_str(&k, v);
        }
        newargs_tuple = Value::tuple(vec![
            ty.to_value(),
            newargs_tuple,
            Value::Dict(Rc::new(std::cell::RefCell::new(table))),
        ]);
        copyreg_fn(interp, "__newobj_ex__")?
    };
    Ok(Value::tuple(vec![
        func,
        newargs_tuple,
        state,
        listiter,
        dictiter,
    ]))
}

/// `_PyObject_GetNewArguments`: `__getnewargs_ex__`, then `__getnewargs__`,
/// then the built-in constructors whose argument is the value itself.
fn new_arguments(interp: &mut Interp, obj: &Value) -> Result<(Vec<Value>, Vec<(String, Value)>), NyxError> {
    let Value::Instance(inst_rc) = obj else {
        return Ok((scalar_newargs(obj), Vec::new()));
    };
    let class = Rc::clone(&inst_rc.borrow().class);
    if let Some(hook) = interp.class_lookup(&class, "__getnewargs_ex__") {
        let callable = interp.bind_member(&class, obj, hook, "__getnewargs_ex__")?;
        let result = interp.call_value(&callable, Vec::new(), Vec::new())?;
        let Value::Tuple(pair) = result else {
            return Err(NyxError::type_error(format!(
                "__getnewargs_ex__ should return a tuple, not '{}'",
                result.type_name()
            )));
        };
        if pair.len() != 2 {
            return Err(NyxError::value_error(format!(
                "__getnewargs_ex__ should return a tuple of length 2, not {}",
                pair.len()
            )));
        }
        let args = match &pair[0] {
            Value::Tuple(items) => items.as_ref().clone(),
            other => {
                return Err(NyxError::type_error(format!(
                    "first item of the tuple returned by __getnewargs_ex__ must be a tuple, not '{}'",
                    other.type_name()
                )))
            }
        };
        let kwargs = match &pair[1] {
            Value::Dict(d) => d
                .borrow()
                .entries
                .iter()
                .filter_map(|(k, v)| match k {
                    Value::Str(s) => Some((s.to_string(), v.clone())),
                    _ => None,
                })
                .collect(),
            other => {
                return Err(NyxError::type_error(format!(
                    "second item of the tuple returned by __getnewargs_ex__ must be a dict, not '{}'",
                    other.type_name()
                )))
            }
        };
        return Ok((args, kwargs));
    }
    if let Some(hook) = interp.class_lookup(&class, "__getnewargs__") {
        let callable = interp.bind_member(&class, obj, hook, "__getnewargs__")?;
        let result = interp.call_value(&callable, Vec::new(), Vec::new())?;
        if let Value::Tuple(items) = result {
            return Ok((items.as_ref().clone(), Vec::new()));
        }
        return Err(NyxError::type_error(format!(
            "__getnewargs__ should return a tuple, not '{}'",
            result.type_name()
        )));
    }
    Ok((scalar_newargs(obj), Vec::new()))
}

/// The constructor arguments the built-in scalar types get from their
/// `__getnewargs__` slot.
fn scalar_newargs(obj: &Value) -> Vec<Value> {
    match obj {
        Value::Int(_) | Value::Float(_) | Value::Str(_) | Value::Bytes(_) | Value::Tuple(_) => {
            vec![obj.clone()]
        }
        // `bool.__getnewargs__` is `int.__getnewargs__`, so `True` reduces with
        // the integer `1`.
        Value::Bool(b) => vec![Value::Int(*b as i64)],
        Value::Complex(re, im) => vec![Value::Float(*re), Value::Float(*im)],
        _ => Vec::new(),
    }
}

/// `object_getstate(obj, required)` for the reduce tuple's state slot.
fn state_for_reduce(interp: &mut Interp, obj: &Value) -> Result<Value, NyxError> {
    if matches!(obj, Value::Instance(_)) {
        getstate(interp, obj)
    } else {
        Ok(Value::None)
    }
}

/// A dict view is not picklable at protocol 0; the type name is what the
/// reference error names.
pub fn dict_view_type_name(kind: DictViewKind) -> &'static str {
    match kind {
        DictViewKind::Keys => "dict_keys",
        DictViewKind::Values => "dict_values",
        DictViewKind::Items => "dict_items",
    }
}
