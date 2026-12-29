//! The `dataclasses` module.
//!
//! A decorated class gets a generated `__init__`, `__repr__` and `__eq__`, and
//! records its field list so `fields()`, `asdict()` and `replace()` can work
//! from it. The generated methods are built-in functions rather than parsed
//! source: the runtime's `Function` value carries a parsed body, and building
//! statements for it here would duplicate what the interpreter already knows
//! how to do to an instance.

use std::cell::RefCell;
use std::rc::Rc;

use crate::builtins::import_module;
use crate::interp::Interp;
use crate::value::{
    value_dataclass_fields, Class, DcField, Dict, Env, Function, Instance, NyxError, Value,
};

/// The marker class standing for `dataclasses._FIELD`, which the `field()`
/// helper instantiates and `is_field` compares against.
fn marker_class(interp: &mut Interp) -> Result<Rc<Class>, NyxError> {
    match import_module("dataclasses", interp)? {
        Value::Dict(d) => match d.borrow().get(&Value::str("_FIELD")) {
            Some(Value::Class(c)) => Ok(c),
            _ => Err(NyxError::runtime_error("dataclasses._FIELD is unavailable")),
        },
        _ => Err(NyxError::runtime_error("dataclasses did not load")),
    }
}

fn missing_value(interp: &mut Interp) -> Result<Value, NyxError> {
    match import_module("dataclasses", interp)? {
        Value::Dict(d) => Ok(d
            .borrow()
            .get(&Value::str("MISSING"))
            .unwrap_or(Value::None)),
        _ => Ok(Value::None),
    }
}

fn is_missing(v: &Value) -> bool {
    matches!(v, Value::Builtin(b) if b.name == "dataclasses.MISSING")
}

/// `dataclasses.field(...)`: a marker that carries a field's options.
pub fn field(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let class = marker_class(interp)?;
    let inst = Rc::new(RefCell::new(Instance::new(class)));
    let pick = |position: usize, key: &str, dflt: Value| -> Value {
        kwargs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
            .or_else(|| args.get(position).cloned())
            .unwrap_or(dflt)
    };
    let missing = missing_value(interp)?;
    {
        let mut b = inst.borrow_mut();
        b.attrs
            .borrow_mut()
            .insert_str("default", pick(0, "default", missing.clone()));
        b.attrs
            .borrow_mut()
            .insert_str("default_factory", pick(1, "default_factory", missing));
        b.attrs
            .borrow_mut()
            .insert_str("init", pick(2, "init", Value::Bool(true)));
        b.attrs
            .borrow_mut()
            .insert_str("repr", pick(3, "repr", Value::Bool(true)));
        b.attrs
            .borrow_mut()
            .insert_str("compare", pick(4, "compare", Value::Bool(true)));
        b.attrs
            .borrow_mut()
            .insert_str("kw_only", pick(5, "kw_only", Value::Bool(false)));
    }
    Ok(Value::Instance(inst))
}

/// `dataclasses.fields(instance_or_class)`.
pub fn fields(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let subject = args
        .first()
        .ok_or_else(|| NyxError::type_error("fields() missing required argument"))?;
    let Some(list) = interp.dataclass_fields_of(subject) else {
        return Err(NyxError::type_error(format!(
            "fields() should be called with a dataclass type or instance"
        )));
    };
    let _ = &list;
    let class = match subject {
        Value::Class(c) => Rc::clone(c),
        Value::Instance(i) => Rc::clone(&i.borrow().class),
        _ => unreachable!(),
    };
    let found = class
        .attrs
        .borrow()
        .get("__nyx_dataclass_field_objs__")
        .cloned();
    match found {
        Some(Value::List(items)) => Ok(Value::list(items.borrow().clone())),
        _ => Ok(Value::list(Vec::new())),
    }
}

/// `dataclasses.asdict()` and `astuple()`, which differ only in the container.
pub fn as_dict(args: &[Value], as_tuple: bool, interp: &mut Interp) -> Result<Value, NyxError> {
    let subject = args
        .first()
        .ok_or_else(|| NyxError::type_error("asdict() missing required argument"))?;
    let Value::Instance(inst) = subject else {
        return Err(NyxError::type_error(format!(
            "asdict() should be called on dataclass instances, not '{}'",
            subject.type_name()
        )));
    };
    let class = Rc::clone(&inst.borrow().class);
    let Some(list) = value_dataclass_fields(&class) else {
        return Err(NyxError::type_error(
            "asdict() should be called on dataclass instances",
        ));
    };
    let mut items = Vec::new();
    for f in list {
        let v = interp.get_attr(subject, &f.name)?;
        if as_tuple {
            items.push(v);
        } else {
            items.push(v);
        }
    }
    if as_tuple {
        return Ok(Value::tuple(items));
    }
    let mut d = Dict::new();
    for (f, v) in value_dataclass_fields(&class)
        .unwrap()
        .into_iter()
        .zip(items)
    {
        d.insert(Value::str(&f.name), v);
    }
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}

/// `dataclasses.replace(instance, **changes)`.
pub fn replace(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let subject = args
        .first()
        .ok_or_else(|| NyxError::type_error("replace() missing required argument"))?;
    let Value::Instance(inst) = subject else {
        return Err(NyxError::type_error(format!(
            "replace() should be called on dataclass instances, not '{}'",
            subject.type_name()
        )));
    };
    let class = Rc::clone(&inst.borrow().class);
    let Some(list) = value_dataclass_fields(&class) else {
        return Err(NyxError::type_error(
            "replace() should be called on dataclass instances",
        ));
    };
    // CPython rejects a change to a field that is not part of `__init__` and
    // an unknown keyword, naming the class and the offending name.
    for (k, _) in kwargs {
        match list.iter().find(|f| &f.name == k) {
            None => {
                return Err(NyxError::type_error(format!(
                    "{}.__init__() got an unexpected keyword argument {:?}",
                    class.name, k
                )))
            }
            // CPython raises `TypeError` here, not `ValueError`.
            Some(f) if !f.init => {
                return Err(NyxError::type_error(format!(
                    "field {} is declared with init=False, it cannot be specified with replace()",
                    f.name
                )))
            }
            Some(_) => {}
        }
    }
    let mut positional = Vec::new();
    let mut keyword = Vec::new();
    for f in list {
        if !f.init {
            continue;
        }
        let given = kwargs
            .iter()
            .find(|(k, _)| *k == f.name)
            .map(|(_, v)| v.clone());
        let value = match given {
            Some(v) => v,
            None => interp.get_attr(subject, &f.name)?,
        };
        if f.kw_only {
            keyword.push((f.name.clone(), value));
        } else {
            positional.push(value);
        }
    }
    interp.instantiate_class(&class, positional, keyword)
}

/// `@dataclass` / `@dataclass(...)`.
pub fn decorate(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let Some(Value::Class(class)) = args.first().cloned() else {
        return match args.first() {
            // `@dataclass(frozen=True)` calls the decorator factory first: the
            // result is a decorator waiting for the class.
            Some(other) => Err(NyxError::type_error(format!(
                "dataclass() argument must be a class, not '{}'",
                other.type_name()
            ))),
            // No class yet means the decorator was applied with options only,
            // so hand back a decorator carrying them.
            None => return decorator_factory(kwargs),
        };
    };
    let opt = |key: &str, dflt: bool| -> bool {
        kwargs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.is_truthy())
            .unwrap_or(dflt)
    };
    let frozen = opt("frozen", false);

    // Field order follows `__annotations__`, which the class body records in
    // declaration order.
    // The annotation value travels with the name, so `fields()` can report the
    // type the class body wrote.
    let annotations: Vec<(String, Value)> = match class.attrs.borrow().get("__annotations__") {
        Some(Value::Dict(d)) => d
            .borrow()
            .entries
            .iter()
            .filter_map(|(k, v)| match k {
                Value::Str(s) => Some((s.to_string(), v.clone())),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };

    // Inherited fields come first, so a subclass extends its base's `__init__`.
    let mut field_list: Vec<DcField> = Vec::new();
    for base in interp.mro(&class).into_iter().skip(1) {
        if let Some(inherited) = value_dataclass_fields(&base) {
            for f in inherited {
                if !field_list.iter().any(|e| e.name == f.name) {
                    field_list.push(f);
                }
            }
        }
    }

    let marker = marker_class(interp)?;
    let mut field_objs: Vec<Value> = Vec::new();
    for (name, annotation) in annotations {
        let class_value = class.attrs.borrow().get(&name).cloned();
        // `import_module` builds a fresh namespace each call, so the marker is
        // recognised by name rather than by identity.
        let from_field = matches!(
            &class_value,
            Some(Value::Instance(i)) if i.borrow().class.name == "_FIELD"
        );
        let field = if let Some(Value::Instance(inst)) = class_value.clone().filter(|_| from_field)
        {
            let inst = inst.borrow();
            let table = inst.attrs.borrow();
            let default = table.get_str("default").filter(|v| !is_missing(v));
            let factory = table.get_str("default_factory").filter(|v| !is_missing(v));
            DcField {
                name: name.clone(),
                default,
                factory,
                init: !matches!(table.get_str("init"), Some(Value::Bool(false))),
                repr: !matches!(table.get_str("repr"), Some(Value::Bool(false))),
                compare: !matches!(table.get_str("compare"), Some(Value::Bool(false))),
                kw_only: matches!(table.get_str("kw_only"), Some(Value::Bool(true))),
            }
        } else {
            // A plain annotation: a class-body value is the default, otherwise
            // the field is required.
            DcField {
                name: name.clone(),
                default: class_value,
                factory: None,
                init: true,
                repr: true,
                compare: true,
                kw_only: false,
            }
        };
        // The `fields()` result needs the original marker objects, so one is
        // built for every field whatever the annotation looked like.
        let obj = Rc::new(RefCell::new(Instance::new(Rc::clone(&marker))));
        {
            let mut b = obj.borrow_mut();
            b.attrs
                .borrow_mut()
                .insert_str("name", Value::str(&field.name));
            b.attrs.borrow_mut().insert_str("type", annotation.clone());
            b.attrs
                .borrow_mut()
                .insert_str("repr", Value::Bool(field.repr));
            b.attrs
                .borrow_mut()
                .insert_str("compare", Value::Bool(field.compare));
            b.attrs
                .borrow_mut()
                .insert_str("init", Value::Bool(field.init));
            b.attrs
                .borrow_mut()
                .insert_str("kw_only", Value::Bool(field.kw_only));
            let dflt = match &field.default {
                Some(d) => d.clone(),
                None => missing_value(interp)?,
            };
            b.attrs.borrow_mut().insert_str("default", dflt);
            let fact = match &field.factory {
                Some(f) => f.clone(),
                None => missing_value(interp)?,
            };
            b.attrs.borrow_mut().insert_str("default_factory", fact);
        }
        field_objs.push(Value::Instance(obj));
        field_list.push(field);
    }

    {
        let mut attrs = class.attrs.borrow_mut();
        attrs.insert(
            "__nyx_dataclass_fields__".to_string(),
            Value::list(field_objs.clone()),
        );
        attrs.insert(
            "__nyx_dataclass_field_objs__".to_string(),
            Value::list(field_objs),
        );
        attrs.insert("__nyx_dataclass_frozen__".to_string(), Value::Bool(frozen));
    }

    // The generated methods are built-ins; the class attributes hold them and
    // the interpreter binds the instance on call.
    let positional: Vec<DcField> = field_list
        .iter()
        .filter(|f| f.init && !f.kw_only)
        .cloned()
        .collect();
    let keyword: Vec<DcField> = field_list
        .iter()
        .filter(|f| f.init && f.kw_only)
        .cloned()
        .collect();

    // Stash the defaults so the generated `__init__` can reach them by name.
    let mut defaults = Dict::new();
    for f in positional.iter().chain(keyword.iter()) {
        let entry = match (&f.default, &f.factory) {
            (Some(d), _) => d.clone(),
            (None, Some(fac)) => Value::tuple(vec![Value::str("factory"), fac.clone()]),
            (None, None) => Value::Builtin(Rc::new(crate::value::Builtin {
                name: "dataclasses.MISSING",
            })),
        };
        defaults.insert(Value::str(&f.name), entry);
    }
    class.attrs.borrow_mut().insert(
        "__nyx_init_defaults__".to_string(),
        Value::Dict(Rc::new(RefCell::new(defaults))),
    );

    // `copy.replace(obj, **changes)` and `dataclasses.replace` both delegate
    // to the class's `__replace__`, which CPython installs on every dataclass.
    if opt("init", true) {
        let src = "def __replace__(self, **changes):
    return _DC_REPLACE(self, **changes)
";
        if let Ok(f) = compile(src, "__replace__") {
            class
                .attrs
                .borrow_mut()
                .insert("__replace__".to_string(), f);
        }
    }

    let init = compile(&init_source(&positional, &keyword, frozen), "__init__")?;
    class
        .attrs
        .borrow_mut()
        .insert("__init__".to_string(), init);
    if opt("repr", true) {
        let src = repr_source(&class.name, &field_list);
        if let Ok(f) = compile(&src, "__repr__") {
            class.attrs.borrow_mut().insert("__repr__".to_string(), f);
        }
    }
    if opt("eq", true) {
        let src = eq_source(&field_list);
        if let Ok(f) = compile(&src, "__eq__") {
            class.attrs.borrow_mut().insert("__eq__".to_string(), f);
        }
    }
    // `order=True` compares the compared fields left to right, so the first
    // differing field decides, which is what a tuple comparison does.
    if opt("order", false) {
        for (dunder, op) in [
            ("__lt__", "<"),
            ("__le__", "<="),
            ("__gt__", ">"),
            ("__ge__", ">="),
        ] {
            let src = order_source(&field_list, op);
            if let Ok(f) = compile(&src, dunder) {
                class.attrs.borrow_mut().insert(dunder.to_string(), f);
            }
        }
    }
    // A frozen dataclass is hashable, because its fields cannot change under the
    // hash. A mutable one is not, which is what the reference reports.
    if frozen && opt("eq", true) {
        let src = hash_source(&field_list);
        if let Ok(f) = compile(&src, "__hash__") {
            class.attrs.borrow_mut().insert("__hash__".to_string(), f);
        }
    }
    Ok(Value::Class(class))
}
/// The helper built-ins a generated body may call, bound into its closure
/// because the name is not one of the ordinary built-ins.
const GENERATED_PREFIXES: &[&str] = &["__dt_"];

/// Every helper name under `prefix`. A generated body only ever names a
/// closed set of members, so the cartesian product of the modules' kinds and
/// members is the whole list.
fn helper_names_with_prefix(prefix: &str) -> Vec<&'static str> {
    match prefix {
        "__dt_" => crate::datetime_mod::HELPER_NAMES.to_vec(),
        _ => Vec::new(),
    }
}

const GENERATED_HELPERS: &[&str] = &[
    "__dc_default__",
    "__dc_setattr__",
    "__dc_apply__",
    "__functools_call__",
    "__cmp_wrap__",
    "__counter_repr",
    "__counter_eq",
    "__counter_get",
    "__counter_len",
    "__counter_iter",
    "__counter_has",
    "__counter_most",
    "__counter_total",
    "__counter_items",
    "__counter_update",
    "__counter_subtract",
    "__counter_elements",
    "__counter_arith",
    "__dd_getitem",
    "__dd_setitem",
    "__dd_contains",
    "__dd_len",
    "__dd_iter",
    "__dd_keys",
    "__dd_values",
    "__dd_items",
    "__counter_keys",
    "__counter_values",
    "__re_group",
    "__re_groups",
    "__re_start",
    "__re_end",
    "__re_span",
    "__re_groupdict",
    "__re_expand",
    "__string_template",
    "__re_match_repr",
    "__re_pattern_op",
    "__re_pattern_list",
    "__re_pattern_sub",
    "__re_pattern_split",
    "__re_pattern_repr",
    "__file_read",
    "__file_readline",
    "__file_readlines",
    "__file_write",
    "__file_writelines",
    "__file_close",
    "__file_flush",
    "__file_seek",
    "__file_tell",
    "__file_flag",
    "__file_closed",
    "__file_name",
    "__file_mode",
    "__file_text",
    "__file_next",
    "__file_repr",
    "__pathlib_init",
    "__dt_today",
    "__dt_date_init",
    "__dt_datetime_init",
    "__dt_time_init",
    "__dt_timedelta_init",
    "__dt_now",
    "__dt_fromordinal",
    "__dt_date_fromisoformat",
    "__dt_datetime_fromisoformat",
    "__dt_strptime",
    "__pathlib_exists",
    "__pathlib_is_file",
    "__pathlib_is_dir",
    "__pathlib_read_text",
    "__pathlib_write_text",
    "__pathlib_open",
    "__pathlib_mkdir",
    "__pathlib_unlink",
    "__pathlib_iterdir",
    "__pathlib_name",
    "__pathlib_stem",
    "__pathlib_suffix",
    "__pathlib_parent",
    "__pathlib_resolve",
    "__pathlib_with_suffix",
    "__pathlib_with_name",
    "__pathlib_with_stem",
    "__pathlib_fspath",
    "__pathlib_str",
    "__pathlib_repr",
    "__pathlib_truediv",
    "__pathlib_eq",
    "__pathlib_hash",
];

/// Parse generated source into a function value, so the generated `__init__`
/// runs through the interpreter's ordinary `def` path: the instance binds to
/// `self`, defaults are evaluated per call, and arity errors name the real
/// parameters.
pub fn compile(source: &str, name: &str) -> Result<Value, NyxError> {
    let file = nyx_frontend::source::SourceFile::new(
        "<dataclasses>".to_string(),
        source.to_string(),
        nyx_frontend::Dialect::Nyxo,
    );
    let output = nyx_frontend::parse(&file);
    if let Some(first) = output.diagnostics.first() {
        return Err(NyxError::runtime_error(format!(
            "cannot generate {}: {}",
            name, first.message
        )));
    }
    for stmt in output.module.body {
        let nyx_frontend::ast::StmtKind::FunctionDef {
            name: got,
            type_params: _,
            params,
            body,
            decorators: _,
            returns: _,
            is_async,
        } = stmt.kind
        else {
            continue;
        };
        if got == name {
            // The generated body names the sentinel and the default resolver,
            // so both live in the function's own root scope.
            let sentinel = dc_missing();
            let closure = Env::root();
            closure.define("_DC_MISSING", sentinel.clone());
            closure.define("_dc_default", crate::builtins::builtin("__dc_default__"));
            closure.define("_DC_SETATTR", crate::builtins::builtin("__dc_setattr__"));
            // `copy.replace` (and `dataclasses.replace`) reach the class's own
            // `__replace__` hook, so the generated body forwards to it.
            closure.define("_DC_REPLACE", crate::builtins::builtin("dc_replace"));
            // The generated bodies also use the ordinary built-ins, and a
            // synthesized closure has no globals to fall back on.
            for name in crate::interp::BUILTIN_NAMES {
                if closure.get(name).is_none() {
                    closure.define(name, crate::builtins::builtin(name));
                }
            }
            // A generated body may also name one of the runtime helper
            // built-ins that are not in `BUILTIN_NAMES`.
            for name in GENERATED_HELPERS {
                closure.define(name, crate::builtins::builtin(name));
            }
            // Some families are open-ended: a generated body may name any
            // `__dt_<klass>_<member>` helper, so matching the prefix keeps the
            // registry from having to list every combination.
            for prefix in GENERATED_PREFIXES {
                for name in helper_names_with_prefix(prefix) {
                    closure.define(name, crate::builtins::builtin(name));
                }
            }
            // A generated body writes `_DC_MISSING` for the sentinel case and
            // a real expression for a plain default, so only the sentinel
            // spelling is replaced here. Substituting the sentinel
            // unconditionally would turn `a=None` into an object that is not
            // `None`.
            let defaults = params
                .iter()
                .map(|p| match &p.default {
                    Some(nyx_frontend::ast::Expr {
                        kind: nyx_frontend::ast::ExprKind::Name(n),
                        ..
                    }) if n == "_DC_MISSING" => Some(sentinel.clone()),
                    Some(e) => Some(literal_or_none(e)),
                    None => None,
                })
                .collect();
            let func = Function {
                name: got,
                qualname: name.to_string(),
                type_params: Vec::new(),
                params,
                body,
                closure,
                defaults,
                is_async,
                doc: None,
                attrs: RefCell::new(std::collections::HashMap::new()),
                has_yield: std::cell::Cell::new(None),
                vm_chunk: RefCell::new(None),
                jit_code: RefCell::new(None),
                jit_dead: std::cell::Cell::new(false),
                call_count: std::cell::Cell::new(0),
            };
            return Ok(Value::Function(Rc::new(func)));
        }
    }
    Err(NyxError::runtime_error(format!("cannot generate {}", name)))
}

/// The `__init__` body: one assignment per field. A default is a module-level
/// global looked up when the parameter is missing, so it is evaluated once,
/// while a `default_factory` is called on every instantiation.
fn init_source(positional: &[DcField], keyword: &[DcField], frozen: bool) -> String {
    if positional.is_empty() && keyword.is_empty() {
        return "def __init__(self):
    pass
"
        .to_string();
    }
    let mut src = String::from("def __init__(self");
    for f in positional {
        src.push_str(&format!(", {}=_DC_MISSING", f.name));
    }
    if !keyword.is_empty() {
        src.push_str(", *");
        for f in keyword {
            src.push_str(&format!(", {}=_DC_MISSING", f.name));
        }
    }
    src.push_str(
        "):
",
    );
    for f in positional.iter().chain(keyword.iter()) {
        // A frozen dataclass assigns through `_dc_setattr`, which reaches the
        // instance dict without passing the frozen check ordinary assignment
        // hits.
        let call = if frozen {
            format!("_DC_SETATTR(self, \"{}\", {})", f.name, f.name)
        } else {
            format!("self.{} = {}", f.name, f.name)
        };
        src.push_str(&format!(
            "    if {0} is _DC_MISSING:
        {0} = _dc_default(self, \"{0}\")
    {1}
",
            f.name, call
        ));
    }
    src
}

/// The `__repr__` body: the class name and the `repr` of every `repr=True`
/// field, which is what CPython's generated method prints.
fn repr_source(name: &str, fields: &[DcField]) -> String {
    let parts: Vec<String> = fields
        .iter()
        .filter(|f| f.repr)
        .map(|f| format!("\"{}=\" + repr(self.{})", f.name, f.name))
        .collect();
    if parts.is_empty() {
        return format!("def __repr__(self):\n    return \"{}()\"\n", name);
    }
    let mut src = format!("def __repr__(self):\n    return \"{}(\" + ", name);
    src.push_str(&parts.join(" + \", \" + "));
    src.push_str(" + \")\"\n");
    src
}

/// The `__eq__` body: same class and every `compare=True` field equal. The
/// other operand's class is compared by identity before any field is read.
fn eq_source(fields: &[DcField]) -> String {
    let compared: Vec<&DcField> = fields.iter().filter(|f| f.compare).collect();
    // The class check compares `self` and `other` rather than naming the class,
    // because a synthesized body has no module globals to resolve a name in.
    let mut src = String::from(
        "def __eq__(self, other):
    if other.__class__ is not self.__class__:
        return NotImplemented
",
    );
    if compared.is_empty() {
        src.push_str(
            "    return True
",
        );
        return src;
    }
    let checks: Vec<String> = compared
        .iter()
        .map(|f| format!("self.{} == other.{}", f.name, f.name))
        .collect();
    src.push_str("    return (");
    src.push_str(&checks.join(" and "));
    src.push_str(
        ")
",
    );
    src
}

/// A comparison method for `order=True`: the tuple of compared fields decides.
fn order_source(fields: &[DcField], op: &str) -> String {
    let names: Vec<String> = fields
        .iter()
        .filter(|f| f.compare)
        .map(|f| format!("self.{}", f.name))
        .collect();
    if names.is_empty() {
        // No compared field means every instance is equal, so only the
        // non-strict operators hold.
        return format!(
            "def __{0}__(self, other):
    return {1}
",
            match op {
                "<" => "lt",
                "<=" => "le",
                ">" => "gt",
                _ => "ge",
            },
            if op.starts_with('<') || op.ends_with('=') {
                "True"
            } else {
                "False"
            }
        );
    }
    let left = names.join(", ");
    let right: Vec<String> = names
        .iter()
        .map(|n| format!("other.{}", n.trim_start_matches("self.")))
        .collect();
    format!(
        "def __{0}__(self, other):
    if other.__class__ is not self.__class__:
        return NotImplemented
    return ({1},) {2} ({3},)
",
        match op {
            "<" => "lt",
            "<=" => "le",
            ">" => "gt",
            _ => "ge",
        },
        left,
        op,
        right.join(", "),
    )
}

/// `__hash__` for a frozen dataclass: the tuple of its compared fields, which is
/// what the reference hashes.
fn hash_source(fields: &[DcField]) -> String {
    let names: Vec<String> = fields
        .iter()
        .filter(|f| f.compare)
        .map(|f| format!("self.{}", f.name))
        .collect();
    if names.is_empty() {
        return "def __hash__(self):
    return hash(())
"
        .to_string();
    }
    format!(
        "def __hash__(self):
    return hash(({},))
",
        names.join(", ")
    )
}

/// The `dataclasses.MISSING` sentinel, as a value the generated code can
/// compare against by identity.
/// The value of a generated default, which is always a literal.
///
/// A generated signature writes `0`, `'T'` or `None`; evaluating it here keeps
/// parameter binding from treating a real default as a missing argument. A
/// shape this function does not recognise becomes `None`, which is what an
/// optional zone argument means.
fn literal_or_none(e: &nyx_frontend::ast::Expr) -> Value {
    match &e.kind {
        nyx_frontend::ast::ExprKind::None => Value::None,
        nyx_frontend::ast::ExprKind::Bool(b) => Value::Bool(*b),
        nyx_frontend::ast::ExprKind::Int(n) => crate::value::int_lit_value(n),
        nyx_frontend::ast::ExprKind::Float(f) => Value::Float(*f),
        nyx_frontend::ast::ExprKind::Str(s) => Value::str(s),
        _ => Value::None,
    }
}

pub fn dc_missing() -> Value {
    Value::Builtin(Rc::new(crate::value::Builtin {
        name: "dataclasses.MISSING",
    }))
}

/// `_dc_default(self, name)`: the value a missing argument takes. A plain
/// default is returned as stored; a `default_factory` is called on every
/// instantiation, which is why it cannot be resolved once at decoration time.
pub fn default_for(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let subject = args
        .first()
        .cloned()
        .ok_or_else(|| NyxError::type_error("_dc_default() missing argument: 'self'"))?;
    let name = match args.get(1) {
        Some(Value::Str(s)) => s.to_string(),
        _ => return Err(NyxError::type_error("_dc_default() expects a field name")),
    };
    let class = match &subject {
        Value::Instance(i) => Rc::clone(&i.borrow().class),
        _ => return Err(NyxError::type_error("_dc_default() expects an instance")),
    };
    let Some(list) = value_dataclass_fields(&class) else {
        return Err(NyxError::type_error("not a dataclass instance"));
    };
    let field = list
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| NyxError::type_error(format!("unknown field '{}'", name)))?;
    if let Some(factory) = &field.factory {
        return interp.call_value(factory, Vec::new(), Vec::new());
    }
    match &field.default {
        Some(d) => Ok(d.clone()),
        None => Err(NyxError::type_error(format!(
            "{}() missing 1 required argument: '{}'",
            class.name, name
        ))),
    }
}

/// A decorator that applies `dataclass` with the options it was built from.
/// The options travel in a dict bound into the generated function's closure,
/// so the function itself stays an ordinary `def` the interpreter can call.
fn decorator_factory(kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let src = "def __dc_decorator__(cls):
    return __dc_apply(cls, __dc_opts)
";
    let value = compile(src, "__dc_decorator__")?;
    let Value::Function(func) = &value else {
        return Err(NyxError::runtime_error(
            "cannot build a dataclass decorator",
        ));
    };
    let mut opts = Dict::new();
    for (k, v) in kwargs {
        opts.insert(Value::str(k), v.clone());
    }
    func.closure
        .define("__dc_opts", Value::Dict(Rc::new(RefCell::new(opts))));
    func.closure
        .define("__dc_apply", crate::builtins::builtin("__dc_apply__"));
    Ok(value)
}

/// `__dc_apply(cls, opts)`: the decorator body, which re-enters `decorate`
/// with the recorded options as keywords.
pub fn apply(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let class = args
        .first()
        .cloned()
        .ok_or_else(|| NyxError::type_error("dataclass() missing required argument: 'cls'"))?;
    let mut kwargs = Vec::new();
    if let Some(Value::Dict(d)) = args.get(1) {
        for (k, v) in d.borrow().entries.iter() {
            if let Value::Str(k) = k {
                kwargs.push((k.to_string(), v.clone()));
            }
        }
    }
    decorate(&[class], &kwargs, interp)
}

/// `_dc_setattr(self, name, value)`: the store a frozen dataclass's generated
/// `__init__` uses. It writes straight to the instance dict, so the frozen
/// check that guards ordinary assignment does not reject initialisation.
pub fn set_frozen(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let subject = args
        .first()
        .cloned()
        .ok_or_else(|| NyxError::type_error("_dc_setattr() missing argument: 'self'"))?;
    let name = match args.get(1) {
        Some(Value::Str(s)) => s.to_string(),
        _ => return Err(NyxError::type_error("_dc_setattr() expects a field name")),
    };
    let value = args.get(2).cloned().unwrap_or(Value::None);
    interp.set_attr_raw(&subject, &name, value)?;
    Ok(Value::None)
}

/// `FrozenInstanceError`, raised when a field of a frozen dataclass is
/// assigned after initialisation.
pub fn frozen_error(name: &str) -> NyxError {
    NyxError::new(
        "FrozenInstanceError",
        format!("cannot assign to field '{}'", name),
    )
}
