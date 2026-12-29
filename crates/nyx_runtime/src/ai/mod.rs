//! Native AI runtime exposed to NYXO programs as the `nyx_ai` package.
//!
//! Every object (tensor, variable, layer, optimizer, model, agent, retriever,
//! graph) is an ordinary [`Instance`] whose class carries a native constructor
//! marker and whose `native` field holds the Rust payload.  Attribute lookup,
//! method calls, operators and construction are routed here by the
//! interpreter; ordinary classes never enter this module.

pub mod agents;
pub mod graph;
pub mod nn;
pub mod nyxo;
pub mod tensor;

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use nyx_json::Json;
use nyx_tensor::DType;

use crate::interp::Interp;
use crate::value::{Builtin, Class, Dict, Instance, NyxError, StrMap, Value};

// ---------------------------------------------------------------------------
// Seeds
// ---------------------------------------------------------------------------

thread_local! {
    static DEFAULT_SEED: Cell<u64> = const { Cell::new(0) };
}

/// The seed used for layer constructors that do not take one explicitly.
pub fn default_seed() -> u64 {
    DEFAULT_SEED.with(|c| c.get())
}

/// Advance the default seed so successive layers get distinct initial weights.
pub fn next_seed() -> u64 {
    DEFAULT_SEED.with(|c| {
        let s = c.get();
        c.set(s.wrapping_add(0x9E37_79B9_7F4A_7C15));
        s
    })
}

pub fn set_default_seed(seed: u64) {
    DEFAULT_SEED.with(|c| c.set(seed));
}

// ---------------------------------------------------------------------------
// Error conversion
// ---------------------------------------------------------------------------

pub fn terr(e: nyx_tensor::TensorError) -> NyxError {
    use nyx_tensor::TensorError::*;
    match e {
        ShapeMismatch(m) => NyxError::value_error(format!("shape error: {}", m)),
        InvalidArgument(m) => NyxError::value_error(format!("invalid argument: {}", m)),
        UnsupportedDType(d) => NyxError::type_error(format!("unsupported dtype: {}", d)),
        UnsupportedDevice(m) => NyxError::new("RuntimeError", format!("unsupported device: {}", m)),
        IndexOutOfBounds(m) => NyxError::new("IndexError", format!("index out of bounds: {}", m)),
        Io(m) => NyxError::new("OSError", format!("io error: {}", m)),
    }
}

pub fn aerr(e: nyx_autograd::AutogradError) -> NyxError {
    use nyx_autograd::AutogradError::*;
    match e {
        Tensor(t) => terr(t),
        Shape(m) => NyxError::value_error(format!("autograd shape error: {}", m)),
        IndexOutOfBounds(m) => {
            NyxError::new("IndexError", format!("autograd index out of bounds: {}", m))
        }
        other => NyxError::new("RuntimeError", other.to_string()),
    }
}

pub fn nerr(e: nyx_nn::NnError) -> NyxError {
    use nyx_nn::NnError::*;
    match e {
        Tensor(m) => NyxError::value_error(format!("tensor error: {}", m)),
        Autograd(m) => NyxError::new("RuntimeError", format!("autograd error: {}", m)),
        Json(m) => NyxError::value_error(format!("json error: {}", m)),
        Io(m) => NyxError::new("OSError", format!("io error: {}", m)),
        Invalid(m) => NyxError::value_error(m),
        Shape(m) => NyxError::value_error(format!("shape mismatch: {}", m)),
        Format(m) => NyxError::value_error(format!("format error: {}", m)),
        Tokenizer(m) => NyxError::value_error(format!("tokenizer error: {}", m)),
        NotFound(m) => NyxError::new("KeyError", m),
    }
}

pub fn agerr(e: nyx_agents::AgentError) -> NyxError {
    use nyx_agents::AgentError::*;
    match e {
        Json(m) => NyxError::value_error(format!("json error: {}", m)),
        Io(m) => NyxError::new("OSError", format!("io error: {}", m)),
        Invalid(m) => NyxError::value_error(m),
        ToolNotFound(m) => NyxError::new("KeyError", format!("tool not found: {}", m)),
        PermissionDenied(m) => NyxError::new("OSError", format!("permission denied: {}", m)),
        ApprovalDenied(m) => NyxError::new("OSError", format!("approval denied: {}", m)),
        Validation(m) | Schema(m) => NyxError::value_error(m),
        NotFound(m) => NyxError::new("KeyError", m),
        Vector(m) => NyxError::value_error(format!("vector error: {}", m)),
        other => NyxError::new("RuntimeError", other.to_string()),
    }
}

pub fn gerr(e: nyx_aig::AigError) -> NyxError {
    use nyx_aig::AigError::*;
    match e {
        Shape(m) => NyxError::value_error(format!("graph shape error: {}", m)),
        Type(m) => NyxError::type_error(format!("graph type error: {}", m)),
        Invalid(m) => NyxError::value_error(format!("invalid graph: {}", m)),
        Tensor(m) => NyxError::value_error(format!("tensor error: {}", m)),
        Json(m) => NyxError::value_error(format!("json error: {}", m)),
        DeviceUnavailable(m) => NyxError::new("RuntimeError", format!("device unavailable: {}", m)),
        MissingInput(m) => NyxError::new("KeyError", format!("missing input: {}", m)),
        InputMismatch(m) => NyxError::value_error(format!("input mismatch: {}", m)),
        UnsupportedOp(m) => {
            NyxError::new("NotImplementedError", format!("unsupported GPU op: {}", m))
        }
        Gpu(m) => NyxError::new("RuntimeError", format!("GPU error: {}", m)),
    }
}

pub fn jerr(e: nyx_json::JsonError) -> NyxError {
    NyxError::value_error(format!("json error: {}", e))
}

// ---------------------------------------------------------------------------
// Native classes and objects
// ---------------------------------------------------------------------------

thread_local! {
    static CLASSES: RefCell<HashMap<&'static str, Rc<Class>>> = RefCell::new(HashMap::new());
}

/// The cached [`Class`] object for the native type `key` (the fully qualified
/// constructor key, e.g. `"nn.Linear"`).
pub fn native_class(key: &'static str, name: &'static str, module: &'static str) -> Rc<Class> {
    CLASSES.with(|cache| {
        if let Some(c) = cache.borrow().get(key) {
            return Rc::clone(c);
        }
        let mut attrs: StrMap<Value> = StrMap::default();
        attrs.insert("__nyx_native_ctor__".to_string(), Value::str(key));
        // Presence of `__call__` makes native callable objects (modules)
        // answer `callable(obj) == True`; invocation is still intercepted by
        // `crate::ai::get_attr`.
        attrs.insert(
            "__call__".to_string(),
            Value::Builtin(Rc::new(Builtin {
                name: "__ai_marker",
            })),
        );
        let order = vec!["__nyx_native_ctor__".to_string(), "__call__".to_string()];
        let class = Rc::new(Class {
            name: name.to_string(),
            qualname: name.to_string(),
            module: RefCell::new(module.to_string()),
            type_params: Vec::new(),
            bases: Vec::new(),
            attrs: RefCell::new(attrs),
            attr_order: RefCell::new(order),
            slots: RefCell::new(Vec::new()),
            has_dict: RefCell::new(false),
            metaclass: RefCell::new(None),
            mro_cache: RefCell::new(None),
            plain_cache: Cell::new(2),
        });
        cache.borrow_mut().insert(key, Rc::clone(&class));
        class
    })
}

/// The class value `nyx_ai.nn.Linear` (etc.).
pub fn class_value(key: &'static str, name: &'static str, module: &'static str) -> Value {
    Value::Class(native_class(key, name, module))
}

/// Wrap a native payload in an instance of the native class `key`.
pub fn new_native(
    key: &'static str,
    name: &'static str,
    module: &'static str,
    payload: Rc<dyn Any>,
) -> Value {
    let class = native_class(key, name, module);
    let mut inst = Instance::new(class);
    inst.native = Some(payload);
    Value::Instance(Rc::new(RefCell::new(inst)))
}

/// Clone the typed native payload out of `value`, if it carries one.
pub fn native_rc<T: Any>(value: &Value) -> Option<Rc<T>> {
    if let Value::Instance(inst) = value {
        let rc = inst.borrow().native.clone()?;
        rc.downcast::<T>().ok()
    } else {
        None
    }
}

/// The constructor key of a native class, if it is one.
pub fn class_ctor_key(class: &Rc<Class>) -> Option<String> {
    match class.attrs.borrow().get("__nyx_native_ctor__") {
        Some(Value::Str(s)) => Some(s.to_string()),
        _ => None,
    }
}

/// A bound native method value.
pub fn method_value(receiver: &Value, name: &str) -> Value {
    Value::BoundBuiltin(Box::new(receiver.clone()), format!("__ai_m_{}", name))
}

/// A module-level native function value.
pub fn func_value(dispatch: &str) -> Value {
    let leaked: &'static str = Box::leak(format!("__ai_fn_{}", dispatch).into_boxed_str());
    Value::Builtin(Rc::new(Builtin { name: leaked }))
}

pub fn dict_value(pairs: Vec<(String, Value)>) -> Value {
    let mut d = Dict::new();
    for (k, v) in pairs {
        d.insert(Value::str(&k), v);
    }
    Value::Dict(Rc::new(RefCell::new(d)))
}

/// Write native text to the interpreter's standard output, honouring the
/// active `@display` sink and live-flush mode exactly like `print` does.
pub fn write_stdout(interp: &mut Interp, text: &str) {
    if crate::directives::route_stdout(text) {
        return;
    }
    interp.stdout.extend_from_slice(text.as_bytes());
    if interp.flush_output {
        use std::io::Write;
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        let _ = lock.write_all(text.as_bytes());
        let _ = lock.flush();
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Attribute lookup on a native instance.  Called by `Interp::get_attr` for
/// every instance carrying a native payload; never invoked for ordinary
/// instances.
pub fn get_attr(value: &Value, name: &str) -> Result<Value, NyxError> {
    if let Value::Instance(inst) = value {
        if name == "__class__" {
            return Ok(Value::Class(Rc::clone(&inst.borrow().class)));
        }
        // Program-assigned instance attributes shadow native members.
        if let Some(v) = inst.borrow().attrs.borrow().get_name(name) {
            return Ok(v);
        }
    }
    if let Some(r) = tensor::get_attr(value, name) {
        return r;
    }
    if let Some(r) = nn::get_attr(value, name) {
        return r;
    }
    if let Some(r) = agents::get_attr(value, name) {
        return r;
    }
    if let Some(r) = graph::get_attr(value, name) {
        return r;
    }
    if let Some(r) = nyxo::get_attr(value, name) {
        return r;
    }
    if name == "__repr__" || name == "__str__" {
        return Ok(method_value(value, name));
    }
    Err(NyxError::attribute_error(format!(
        "'{}' object has no attribute '{}'",
        value.type_name(),
        name
    )))
}

/// Static member access on a native class (e.g. `Tensor.zeros`,
/// `Tokenizer.byte_level`).  Returns a bound method value whose receiver is
/// the class itself.
pub fn class_member(value: &Value, name: &str) -> Option<Value> {
    if let Value::Class(c) = value {
        if name.starts_with("__") && name.ends_with("__") {
            // Dunder members (`__name__`, `__qualname__`, `__mro__`, ...) come
            // from the ordinary class attribute lookup, not the native static
            // constructor hook.
            return None;
        }
        if class_ctor_key(c).is_some() {
            return Some(method_value(value, name));
        }
    }
    None
}

/// Human-readable `module.Name` for a native object's class.
pub fn class_display(inst: &Instance) -> String {
    let class = &inst.class;
    let module = class.module.borrow();
    if module.is_empty() {
        class.name.clone()
    } else {
        format!("{}.{}", module, class.name)
    }
}

/// Module-level function call (`__ai_fn_<dispatch>`).
pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    if let Some(r) = tensor::call_fn(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = nn::call_fn(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = agents::call_fn(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = graph::call_fn(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = nyxo::call_fn(name, args, kwargs, interp) {
        return r;
    }
    Err(NyxError::name_error(format!(
        "unknown nyx_ai function '{}'",
        name
    )))
}

/// Native method call (`__ai_m_<name>`); `args[0]` is the receiver.
pub fn call_method(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    if args.is_empty() {
        return Err(NyxError::type_error(format!(
            "native method '{}' called without a receiver",
            name
        )));
    }
    // Class-level static methods: the receiver is the native class object.
    if let Value::Class(class) = &args[0] {
        if let Some(key) = class_ctor_key(class) {
            let rest = &args[1..];
            if let Some(r) = tensor::static_call(&key, name, rest, kwargs, interp) {
                return r;
            }
            if let Some(r) = nn::static_call(&key, name, rest, kwargs) {
                return r;
            }
            if let Some(r) = agents::static_call(&key, name, rest, kwargs) {
                return r;
            }
            if let Some(r) = graph::static_call(&key, name, rest, kwargs) {
                return r;
            }
            if let Some(r) = nyxo::static_call(&key, name, rest, kwargs) {
                return r;
            }
            return Err(NyxError::attribute_error(format!(
                "type '{}' has no static method '{}'",
                key, name
            )));
        }
    }
    if let Some(r) = tensor::call_method(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = nn::call_method(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = agents::call_method(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = graph::call_method(name, args, kwargs, interp) {
        return r;
    }
    if let Some(r) = nyxo::call_method(name, args, kwargs, interp) {
        return r;
    }
    if name == "__repr__" || name == "__str__" {
        if let Value::Instance(inst) = &args[0] {
            return Ok(Value::str(&format!(
                "<{} object>",
                class_display(&inst.borrow())
            )));
        }
    }
    Err(NyxError::attribute_error(format!(
        "'{}' object has no attribute '{}'",
        args[0].type_name(),
        name
    )))
}

/// Construct a native object from its class (`nn.Linear(...)` etc.).
pub fn construct(
    key: &str,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    if let Some(r) = tensor::construct(key, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = nn::construct(key, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = agents::construct(key, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = graph::construct(key, &args, &kwargs, interp) {
        return r;
    }
    if let Some(r) = nyxo::construct(key, &args, &kwargs) {
        return r;
    }
    Err(NyxError::type_error(format!(
        "cannot construct native type '{}'",
        key
    )))
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

const SUBMODULES: &[&str] = &[
    "nn", "optim", "losses", "formats", "agents", "data", "graph",
];

pub fn is_module(name: &str) -> bool {
    if name == "nyx_ai" {
        return true;
    }
    if let Some(rest) = name.strip_prefix("nyx_ai.") {
        return SUBMODULES.contains(&rest);
    }
    nyxo::is_module(name)
}

thread_local! {
    static MODULES: RefCell<HashMap<&'static str, Value>> = RefCell::new(HashMap::new());
}

fn module_for_key(key: &str) -> &'static str {
    match key.split('.').next() {
        Some("nn") => "nyx_ai.nn",
        Some("optim") => "nyx_ai.optim",
        Some("losses") => "nyx_ai.losses",
        Some("formats") => "nyx_ai.formats",
        Some("agents") => "nyx_ai.agents",
        Some("data") => "nyx_ai.data",
        Some("graph") => "nyx_ai.graph",
        Some("nyxo") => "nyxo.ai",
        _ => "nyx_ai",
    }
}

/// One module entry: `@`-prefixed dispatch entries are native classes, all
/// other entries are module-level functions dispatched by name.
pub fn entry_value(public: &'static str, dispatch: &'static str) -> Value {
    if let Some(key) = dispatch.strip_prefix('@') {
        class_value(key, public, module_for_key(key))
    } else {
        func_value(dispatch)
    }
}

fn build_module_dict(items: &[(&'static str, &'static str)]) -> Value {
    let mut entries: Vec<(String, Value)> = items
        .iter()
        .map(|(public, dispatch)| (public.to_string(), entry_value(public, dispatch)))
        .collect();
    entries.push(("__nyx_module__".to_string(), Value::Bool(true)));
    dict_value(entries)
}

/// The module namespace for `nyx_ai` or one of its submodules.
pub fn module_for(name: &str) -> Value {
    if let Some(v) = nyxo::module_for(name) {
        return v;
    }
    // Submodule lookups are keyed individually so the cached dict is replaced
    // below with the right namespace.
    let cache_key: &'static str = match name {
        "nyx_ai" => "root",
        "nyx_ai.nn" => "nn",
        "nyx_ai.optim" => "optim",
        "nyx_ai.losses" => "losses",
        "nyx_ai.formats" => "formats",
        "nyx_ai.agents" => "agents",
        "nyx_ai.data" => "data",
        "nyx_ai.graph" => "graph",
        _ => return dict_value(vec![("__nyx_module__".to_string(), Value::Bool(true))]),
    };
    MODULES.with(|m| {
        if let Some(v) = m.borrow().get(cache_key) {
            return v.clone();
        }
        let built = match cache_key {
            "root" => {
                let mut entries: Vec<(String, Value)> = Vec::new();
                for items in [
                    tensor::api_items(),
                    tensor::autograd_items(),
                    nn::api_items(),
                    nn::nn_items(),
                    nn::optim_items(),
                    nn::losses_items(),
                    nn::formats_items(),
                    agents::api_items(),
                    agents::data_items(),
                    graph::api_items(),
                ] {
                    for (public, dispatch) in items {
                        entries.push((public.to_string(), entry_value(public, dispatch)));
                    }
                }
                entries.push(("__nyx_module__".to_string(), Value::Bool(true)));
                for sub in SUBMODULES {
                    entries.push((sub.to_string(), module_for(&format!("nyx_ai.{}", sub))));
                }
                dict_value(entries)
            }
            "nn" => {
                let mut v = nn::nn_items();
                v.extend(nn::api_items());
                build_module_dict(&v)
            }
            "optim" => build_module_dict(&nn::optim_items()),
            "losses" => build_module_dict(&nn::losses_items()),
            "formats" => build_module_dict(&nn::formats_items()),
            "agents" => build_module_dict(&agents::api_items()),
            "data" => build_module_dict(&agents::data_items()),
            _ => build_module_dict(&graph::api_items()),
        };
        m.borrow_mut().insert(cache_key, built.clone());
        built
    })
}

// ---------------------------------------------------------------------------
// Argument and conversion helpers
// ---------------------------------------------------------------------------

pub fn kwarg<'a>(kwargs: &'a [(String, Value)], name: &str) -> Option<&'a Value> {
    kwargs.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

/// Positional argument `i`, or the keyword argument `name`.
pub fn opt_arg<'a>(
    args: &'a [Value],
    kwargs: &'a [(String, Value)],
    i: usize,
    name: &str,
) -> Option<&'a Value> {
    args.get(i).or_else(|| kwarg(kwargs, name))
}

/// Required argument `i`, or keyword argument `name`, or a TypeError.
pub fn req_arg<'a>(
    args: &'a [Value],
    kwargs: &'a [(String, Value)],
    i: usize,
    name: &str,
    fname: &str,
) -> Result<&'a Value, NyxError> {
    opt_arg(args, kwargs, i, name).ok_or_else(|| {
        NyxError::type_error(format!("{}() missing required argument: '{}'", fname, name))
    })
}

pub fn as_f64(v: &Value, what: &str) -> Result<f64, NyxError> {
    match v {
        Value::Int(n) => Ok(*n as f64),
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::Float(f) => Ok(*f),
        Value::Big(n) => crate::value::int_to_f64(&Value::Big(n.clone()))
            .ok_or_else(|| NyxError::type_error(format!("{} must be a number", what))),
        other => Err(NyxError::type_error(format!(
            "{} must be a number, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

pub fn as_i64(v: &Value, what: &str) -> Result<i64, NyxError> {
    match v {
        Value::Int(n) => Ok(*n),
        Value::Bool(b) => Ok(*b as i64),
        Value::Float(f) if f.fract() == 0.0 && f.is_finite() => Ok(*f as i64),
        other => Err(NyxError::type_error(format!(
            "{} must be an integer, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

pub fn as_usize(v: &Value, what: &str) -> Result<usize, NyxError> {
    let n = as_i64(v, what)?;
    if n < 0 {
        return Err(NyxError::value_error(format!(
            "{} must be non-negative, got {}",
            what, n
        )));
    }
    Ok(n as usize)
}

pub fn as_isize(v: &Value, what: &str) -> Result<isize, NyxError> {
    Ok(as_i64(v, what)? as isize)
}

pub fn as_bool(v: &Value, what: &str) -> Result<bool, NyxError> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(NyxError::type_error(format!(
            "{} must be a bool, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

pub fn as_string(v: &Value, what: &str) -> Result<String, NyxError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        Value::Bytes(b) => String::from_utf8(b.as_ref().clone())
            .map_err(|_| NyxError::value_error(format!("{} must be valid UTF-8", what))),
        other => Err(NyxError::type_error(format!(
            "{} must be a string, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

/// A shape given as a list or tuple of non-negative integers.
pub fn as_shape(v: &Value, what: &str) -> Result<Vec<usize>, NyxError> {
    match v {
        Value::List(items) => items.borrow().iter().map(|x| as_usize(x, what)).collect(),
        Value::Tuple(items) => items.iter().map(|x| as_usize(x, what)).collect(),
        Value::Int(n) if *n >= 0 => Ok(vec![*n as usize]),
        other => Err(NyxError::type_error(format!(
            "{} must be a list or tuple of integers, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

/// Parse an optional shape argument; an empty list yields `None`.
pub fn opt_shape(v: Option<&Value>, what: &str) -> Result<Option<Vec<usize>>, NyxError> {
    match v {
        None | Some(Value::None) => Ok(None),
        Some(val) => Ok(Some(as_shape(val, what)?)),
    }
}

/// Flatten "either a list/tuple of ints or variadic ints" into a shape.
pub fn shape_from_args(args: &[Value], what: &str) -> Result<Vec<usize>, NyxError> {
    if args.len() == 1 {
        if let Value::List(_) | Value::Tuple(_) = &args[0] {
            return as_shape(&args[0], what);
        }
    }
    args.iter().map(|x| as_usize(x, what)).collect()
}

pub fn as_dtype(v: &Value) -> Result<DType, NyxError> {
    match v {
        Value::Str(s) => DType::from_name(s)
            .ok_or_else(|| NyxError::value_error(format!("unknown dtype '{}'", s))),
        Value::Builtin(b) => DType::from_name(b.name)
            .ok_or_else(|| NyxError::value_error(format!("unknown dtype '{}'", b.name))),
        other => Err(NyxError::type_error(format!(
            "dtype must be a string, got '{}'",
            other.type_name()
        ))),
    }
}

pub fn opt_dtype(v: Option<&Value>, default: DType) -> Result<DType, NyxError> {
    match v {
        None | Some(Value::None) => Ok(default),
        Some(val) => as_dtype(val),
    }
}

pub fn as_device(v: &Value) -> Result<nyx_tensor::Device, NyxError> {
    match v {
        Value::Str(s) => nyx_tensor::Device::parse(s).map_err(terr),
        other => Err(NyxError::type_error(format!(
            "device must be a string, got '{}'",
            other.type_name()
        ))),
    }
}

pub fn value_to_usize_list(v: &Value, what: &str) -> Result<Vec<usize>, NyxError> {
    match v {
        Value::List(items) => items.borrow().iter().map(|x| as_usize(x, what)).collect(),
        Value::Tuple(items) => items.iter().map(|x| as_usize(x, what)).collect(),
        other => Err(NyxError::type_error(format!(
            "{} must be a list of integers, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

pub fn value_to_f64_list(v: &Value, what: &str) -> Result<Vec<f64>, NyxError> {
    match v {
        Value::List(items) => items.borrow().iter().map(|x| as_f64(x, what)).collect(),
        Value::Tuple(items) => items.iter().map(|x| as_f64(x, what)).collect(),
        Value::Float(f) => Ok(vec![*f]),
        Value::Int(n) => Ok(vec![*n as f64]),
        other => Err(NyxError::type_error(format!(
            "{} must be a list of numbers, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

pub fn value_to_string_list(v: &Value, what: &str) -> Result<Vec<String>, NyxError> {
    match v {
        Value::List(items) => items.borrow().iter().map(|x| as_string(x, what)).collect(),
        Value::Tuple(items) => items.iter().map(|x| as_string(x, what)).collect(),
        other => Err(NyxError::type_error(format!(
            "{} must be a list of strings, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

/// Convert a NYXO value to `nyx_json::Json`.
pub fn value_to_json(v: &Value) -> Result<Json, NyxError> {
    match v {
        Value::None => Ok(Json::Null),
        Value::Bool(b) => Ok(Json::Bool(*b)),
        Value::Int(n) => Ok(Json::Int(*n)),
        Value::Float(f) => {
            if f.is_finite() {
                Ok(Json::Float(*f))
            } else {
                Ok(Json::Null)
            }
        }
        Value::Str(s) => Ok(Json::Str(s.to_string())),
        Value::Bytes(b) => String::from_utf8(b.as_ref().clone())
            .map(Json::Str)
            .map_err(|_| NyxError::value_error("bytes are not valid UTF-8")),
        Value::List(items) => {
            let items = items.borrow();
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(value_to_json(item)?);
            }
            Ok(Json::Array(out))
        }
        Value::Tuple(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(value_to_json(item)?);
            }
            Ok(Json::Array(out))
        }
        Value::Dict(d) => {
            let d = d.borrow();
            let mut out = Vec::with_capacity(d.entries.len());
            for (k, val) in d.entries.iter() {
                let key = match k {
                    Value::Str(s) => s.to_string(),
                    other => other.to_display(),
                };
                out.push((key, value_to_json(val)?));
            }
            Ok(Json::Object(out))
        }
        other => Err(NyxError::type_error(format!(
            "'{}' object is not JSON serializable",
            other.type_name()
        ))),
    }
}

/// Convert `nyx_json::Json` into a NYXO value.
pub fn json_to_value(j: &Json) -> Value {
    match j {
        Json::Null => Value::None,
        Json::Bool(b) => Value::Bool(*b),
        Json::Int(n) => Value::Int(*n),
        Json::Float(f) => Value::Float(*f),
        Json::Str(s) => Value::str(s),
        Json::Array(items) => Value::list(items.iter().map(json_to_value).collect()),
        Json::Object(pairs) => Value::Dict(Rc::new(RefCell::new({
            let mut d = Dict::new();
            for (k, v) in pairs {
                d.insert(Value::str(k), json_to_value(v));
            }
            d
        }))),
    }
}

/// Convert a JSON value that a module function accepts either as a NYXO value
/// or as a raw JSON string into `Json`.
pub fn json_arg(v: &Value, what: &str) -> Result<Json, NyxError> {
    match v {
        Value::Str(s) => Json::parse(s).map_err(jerr),
        other => {
            let _ = what;
            value_to_json(other)
        }
    }
}

/// A `dict` of string keys from keyword arguments (or a dict argument).
pub fn kwargs_as_json(
    args: &[Value],
    kwargs: &[(String, Value)],
    index: usize,
) -> Result<Json, NyxError> {
    if let Some(v) = args.get(index) {
        if !matches!(v, Value::None) {
            return value_to_json(v);
        }
    }
    let mut out: Vec<(String, Json)> = Vec::new();
    for (k, v) in kwargs {
        out.push((k.clone(), value_to_json(v)?));
    }
    Ok(Json::Object(out))
}

/// Build a `dict` from a list of `(key, Value)` pairs.
pub fn dict_of(pairs: Vec<(&str, Value)>) -> Value {
    let mut d = Dict::new();
    for (k, v) in pairs {
        d.insert(Value::str(k), v);
    }
    Value::Dict(Rc::new(RefCell::new(d)))
}
