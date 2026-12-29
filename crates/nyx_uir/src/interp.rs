//! Reference interpreter for unified SSA IR.
//!
//! Executes the whole supported value domain (scalars, BigInt, complex,
//! strings, bytes, lists, tuples, dicts, sets, objects, closures, exceptions,
//! modules/imports via host calls, and tensors) directly from UIR.  Tensor
//! kernels delegate to `nyx_tensor` so behaviour matches the AI graph runtime.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};
use nyx_tensor::{DType, Tensor};

use crate::eval::{
    dequantize_with_spec, eval_cast, execute_tensor_inst, floor_div_i64, floor_mod_i64,
    parse_bigint, quantize_tensor,
};
use crate::ir::*;
use crate::{terr, Result, UirError};

#[derive(Clone, Debug)]
pub struct Object {
    pub class: String,
    pub fields: HashMap<String, Value>,
}

/// Runtime value of the UIR interpreter.
#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    BigInt(BigInt),
    Float32(f32),
    Float64(f64),
    Complex(f64, f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Vec<Value>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    Set(Rc<RefCell<Vec<Value>>>),
    Object(Rc<RefCell<Object>>),
    Closure { func: String, captures: Vec<Value> },
    Exception(String),
    Tensor(Tensor),
}

impl Value {
    pub fn from_const(c: &Const) -> Result<Value> {
        Ok(match c {
            Const::None => Value::None,
            Const::Bool(b) => Value::Bool(*b),
            Const::Int(i) => Value::Int(*i),
            Const::BigInt(s) => Value::BigInt(parse_bigint(s)?),
            Const::Float32(x) => Value::Float32(*x),
            Const::Float64(x) => Value::Float64(*x),
            Const::Complex(r, i) => Value::Complex(*r, *i),
            Const::Str(s) => Value::Str(s.clone()),
            Const::Bytes(b) => Value::Bytes(b.clone()),
        })
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "None",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::BigInt(_) => "bigint",
            Value::Float32(_) => "float32",
            Value::Float64(_) => "float64",
            Value::Complex(_, _) => "complex",
            Value::Str(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Dict(_) => "dict",
            Value::Set(_) => "set",
            Value::Object(_) => "object",
            Value::Closure { .. } => "closure",
            Value::Exception(_) => "exception",
            Value::Tensor(_) => "tensor",
        }
    }

    pub fn as_f64(&self) -> Result<f64> {
        match self {
            Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            Value::Int(i) => Ok(*i as f64),
            Value::BigInt(b) => Ok(b.to_f64().unwrap_or(f64::NAN)),
            Value::Float32(x) => Ok(*x as f64),
            Value::Float64(x) => Ok(*x),
            other => Err(UirError::runtime(format!(
                "expected numeric value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_i64(&self) -> Result<i64> {
        match self {
            Value::Bool(b) => Ok(*b as i64),
            Value::Int(i) => Ok(*i),
            Value::BigInt(b) => Ok(bigint_to_i64(b)),
            Value::Float32(x) => Ok(*x as i64),
            Value::Float64(x) => Ok(*x as i64),
            other => Err(UirError::runtime(format!(
                "expected integer value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_bool(&self) -> Result<bool> {
        match self {
            Value::Bool(b) => Ok(*b),
            other => Err(UirError::runtime(format!(
                "expected bool value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_str(&self) -> Result<&str> {
        match self {
            Value::Str(s) => Ok(s),
            other => Err(UirError::runtime(format!(
                "expected str value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_tensor(&self) -> Result<&Tensor> {
        match self {
            Value::Tensor(t) => Ok(t),
            other => Err(UirError::runtime(format!(
                "expected tensor value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn display_str(&self) -> String {
        match self {
            Value::None => "None".to_string(),
            Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Value::Int(i) => i.to_string(),
            Value::BigInt(b) => b.to_string(),
            Value::Float32(x) => format!("{}", x),
            Value::Float64(x) => format!("{}", x),
            Value::Complex(r, i) => format!("({}+{}j)", r, i),
            Value::Str(s) => s.clone(),
            Value::Bytes(b) => format!("b{:?}", b),
            Value::List(l) => {
                let items: Vec<String> = l.borrow().iter().map(|v| v.repr_str()).collect();
                format!("[{}]", items.join(", "))
            }
            Value::Tuple(t) => {
                let items: Vec<String> = t.iter().map(|v| v.repr_str()).collect();
                if items.len() == 1 {
                    format!("({},)", items[0])
                } else {
                    format!("({})", items.join(", "))
                }
            }
            Value::Dict(d) => {
                let items: Vec<String> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.repr_str(), v.repr_str()))
                    .collect();
                format!("{{{}}}", items.join(", "))
            }
            Value::Set(s) => {
                let items: Vec<String> = s.borrow().iter().map(|v| v.repr_str()).collect();
                if items.is_empty() {
                    "set()".to_string()
                } else {
                    format!("{{{}}}", items.join(", "))
                }
            }
            Value::Object(o) => {
                let o = o.borrow();
                let mut keys: Vec<&String> = o.fields.keys().collect();
                keys.sort();
                let items: Vec<String> = keys
                    .iter()
                    .map(|k| format!("{}={}", k, o.fields[*k].repr_str()))
                    .collect();
                format!("{}({})", o.class, items.join(", "))
            }
            Value::Closure { func, .. } => format!("<closure {}>", func),
            Value::Exception(m) => format!("Exception({})", m),
            Value::Tensor(t) => format!("Tensor{:?}:{}", t.shape(), t.dtype().name()),
        }
    }

    fn repr_str(&self) -> String {
        match self {
            Value::Str(s) => format!("{:?}", s),
            other => other.display_str(),
        }
    }
}

/// Compare two runtime values for equality (used by `==`, dict keys, sets).
pub fn val_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::None, Value::None) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::BigInt(x), Value::BigInt(y)) => x == y,
        (Value::Float32(x), Value::Float64(y)) => (*x as f64) == *y,
        (Value::Float64(x), Value::Float32(y)) => *x == (*y as f64),
        (Value::Float32(x), Value::Float32(y)) => x == y,
        (Value::Float64(x), Value::Float64(y)) => x == y,
        (Value::Complex(a, b), Value::Complex(c, d)) => a == c && b == d,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Bytes(x), Value::Bytes(y)) => x == y,
        (Value::List(x), Value::List(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| val_eq(a, b))
        }
        (Value::Tuple(x), Value::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| val_eq(a, b))
        }
        (Value::Dict(x), Value::Dict(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            x.len() == y.len()
                && x.iter().all(|(k, v)| {
                    y.iter()
                        .find(|(k2, _)| val_eq(k, k2))
                        .map(|(_, v2)| val_eq(v, v2))
                        .unwrap_or(false)
                })
        }
        (Value::Set(x), Value::Set(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            x.len() == y.len() && x.iter().all(|v| y.iter().any(|w| val_eq(v, w)))
        }
        (Value::Exception(x), Value::Exception(y)) => x == y,
        _ => false,
    }
}

fn bigint_to_i64(b: &BigInt) -> i64 {
    if let Some(v) = b.to_i64() {
        return v;
    }
    let modulus = BigInt::from(1u128) << 64;
    let mut m: BigInt = b % &modulus;
    if m.is_negative() {
        m += &modulus;
    }
    m.to_u64().unwrap_or(0) as i64
}

/// Reference UIR interpreter.
pub struct Interpreter<'a> {
    pub module: &'a Module,
    pub max_depth: usize,
    pub steps: u64,
    pub output: String,
    pub echo: bool,
    pub tensors_allocated: u64,
    pub tensors_freed: u64,
    /// Optional host callback used by `Call` when the callee is not a UIR
    /// function (external/module helper imports).
    pub host_calls: HashMap<String, fn(&[Value]) -> Result<Value>>,
}

impl<'a> Interpreter<'a> {
    pub fn new(module: &'a Module) -> Interpreter<'a> {
        Interpreter {
            module,
            max_depth: 10_000,
            steps: 0,
            output: String::new(),
            echo: false,
            tensors_allocated: 0,
            tensors_freed: 0,
            host_calls: HashMap::new(),
        }
    }

    pub fn run_entry(&mut self, args: &[Value]) -> Result<Value> {
        let idx = self
            .module
            .entry_func()
            .ok_or_else(|| UirError::runtime("module has no entry function"))?;
        self.call_index(idx, args)
    }

    pub fn call(&mut self, name: &str, args: &[Value]) -> Result<Value> {
        match self.module.func_index(name) {
            Some(idx) => self.call_index(idx, args),
            None => {
                if let Some(f) = self.host_calls.get(name).copied() {
                    f(args)
                } else {
                    Err(UirError::runtime(format!(
                        "call to undefined function '{}'",
                        name
                    )))
                }
            }
        }
    }

    pub fn call_index(&mut self, idx: usize, args: &[Value]) -> Result<Value> {
        self.call_depth(idx, args, 0)
    }

    fn call_depth(&mut self, idx: usize, args: &[Value], depth: usize) -> Result<Value> {
        if depth > self.max_depth {
            return Err(UirError::runtime("recursion depth limit exceeded"));
        }
        let module = self.module;
        let func = &module.funcs[idx];
        if args.len() != func.params.len() {
            return Err(UirError::runtime(format!(
                "function '{}' expects {} argument(s), got {}",
                func.name,
                func.params.len(),
                args.len()
            )));
        }
        let mut env: Vec<Option<Value>> = vec![None; func.values.len()];
        for (p, a) in func.params.iter().zip(args.iter()) {
            env[*p as usize] = Some(a.clone());
        }
        let mut block: BlockId = 0;
        // Phi values for the block about to execute.  A reusable Vec replaces
        // the old per-iteration HashMap allocation (the scalar hot loop paid a
        // fresh heap allocation on every back-edge).
        let mut phi_values: Vec<Value> = Vec::new();
        loop {
            self.steps += 1;
            let b = &func.blocks[block as usize];
            // Install phi results for this block.
            let mut phi_idx = 0usize;
            for &v in &b.insts {
                if matches!(func.values[v as usize].inst, Inst::Phi(_)) {
                    if phi_idx >= phi_values.len() {
                        return Err(UirError::runtime("missing phi incoming value"));
                    }
                    env[v as usize] =
                        Some(std::mem::replace(&mut phi_values[phi_idx], Value::None));
                    phi_idx += 1;
                } else {
                    break;
                }
            }
            for &v in &b.insts {
                let val = &func.values[v as usize];
                match &val.inst {
                    Inst::Phi(_) => continue,
                    Inst::Param(_, _) => {
                        return Err(UirError::runtime("Param instruction executed in block"))
                    }
                    Inst::Free(u) => {
                        if let Some(Value::Tensor(_)) =
                            env.get(*u as usize).and_then(|x| x.as_ref())
                        {
                            self.tensors_freed += 1;
                        }
                        env[*u as usize] = None;
                        env[v as usize] = Some(Value::None);
                    }
                    inst => {
                        let out = self.exec_inst(func, &mut env, inst, depth, v)?;
                        env[v as usize] = Some(out);
                    }
                }
            }
            match &b.term {
                Term::Br(target) => {
                    let next = *target;
                    self.prepare_phis(func, next, block, &env, &mut phi_values)?;
                    block = next;
                }
                Term::CondBr {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let c = get_env(&env, *cond)?.as_bool()?;
                    let next = if c { *then_block } else { *else_block };
                    self.prepare_phis(func, next, block, &env, &mut phi_values)?;
                    block = next;
                }
                Term::Return(opt) => {
                    return match opt {
                        Some(v) => Ok(get_env(&env, *v)?.clone()),
                        None => Ok(Value::None),
                    };
                }
                Term::Throw(v) => {
                    let val = get_env(&env, *v)?;
                    return Err(UirError::runtime(format!(
                        "uncaught exception: {}",
                        val.display_str()
                    )));
                }
                Term::Unreachable => {
                    return Err(UirError::runtime(format!(
                        "reached unreachable terminator in bb{}",
                        block
                    )))
                }
            }
        }
    }

    fn prepare_phis(
        &self,
        func: &Function,
        target: BlockId,
        from: BlockId,
        env: &[Option<Value>],
        out: &mut Vec<Value>,
    ) -> Result<()> {
        out.clear();
        for &v in &func.blocks[target as usize].insts {
            match &func.values[v as usize].inst {
                Inst::Phi(incoming) => {
                    let (_, u) = incoming
                        .iter()
                        .find(|(p, _)| *p == from)
                        .ok_or_else(|| UirError::runtime("phi missing predecessor entry"))?;
                    out.push(get_env(env, *u)?.clone());
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn alloc_tensor(&mut self, t: Tensor) -> Value {
        self.tensors_allocated += 1;
        Value::Tensor(t)
    }

    fn exec_inst(
        &mut self,
        func: &Function,
        env: &mut [Option<Value>],
        inst: &Inst,
        depth: usize,
        cur: ValueId,
    ) -> Result<Value> {
        let get = |v: ValueId| -> Result<Value> { Ok(get_env(env, v)?.clone()) };
        match inst {
            Inst::Param(_, _) | Inst::Phi(_) | Inst::Free(_) => {
                Err(UirError::runtime("instruction handled by frame loop"))
            }
            Inst::Const(c) => Value::from_const(c),
            Inst::Copy(v) => get(*v),
            Inst::Cast { value, to } => cast_value(get(*value)?, to),
            Inst::Bin { op, lhs, rhs } => {
                let a = get(*lhs)?;
                let b = get(*rhs)?;
                eval_value_bin(*op, a, b)
            }
            Inst::Un { op, value } => {
                let a = get(*value)?;
                eval_value_un(*op, a)
            }
            Inst::Cmp { op, lhs, rhs } => {
                let a = get(*lhs)?;
                let b = get(*rhs)?;
                eval_value_cmp(*op, &a, &b).map(Value::Bool)
            }
            Inst::Call { callee, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                if let Some(cb) = self.host_calls.get(callee).copied() {
                    if self.module.func_index(callee).is_none() {
                        return cb(&vals);
                    }
                }
                match self.module.func_index(callee) {
                    Some(idx) => self.call_depth(idx, &vals, depth + 1),
                    None => Err(UirError::runtime(format!(
                        "call to undefined function '{}'",
                        callee
                    ))),
                }
            }
            Inst::CallValue { callee, args } => {
                let c = get(*callee)?;
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                match c {
                    Value::Closure { func, .. } => match self.module.func_index(&func) {
                        Some(idx) => self.call_depth(idx, &vals, depth + 1),
                        None => Err(UirError::runtime(format!(
                            "closure references undefined function '{}'",
                            func
                        ))),
                    },
                    other => Err(UirError::runtime(format!(
                        "value of type {} is not callable",
                        other.type_name()
                    ))),
                }
            }
            Inst::Builtin { op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                self.eval_builtin(*op, &vals)
            }
            Inst::MakeList(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(get(*e)?);
                }
                Ok(Value::List(Rc::new(RefCell::new(out))))
            }
            Inst::MakeTuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(get(*e)?);
                }
                Ok(Value::Tuple(out))
            }
            Inst::MakeDict(pairs) => {
                let mut out: Vec<(Value, Value)> = Vec::with_capacity(pairs.len());
                for (k, v) in pairs {
                    let kv = get(*k)?;
                    let vv = get(*v)?;
                    if let Some(slot) = out.iter_mut().find(|(ek, _)| val_eq(ek, &kv)) {
                        slot.1 = vv;
                    } else {
                        out.push((kv, vv));
                    }
                }
                Ok(Value::Dict(Rc::new(RefCell::new(out))))
            }
            Inst::MakeSet(elems) => {
                let mut out: Vec<Value> = Vec::new();
                for e in elems {
                    let v = get(*e)?;
                    if !out.iter().any(|w| val_eq(w, &v)) {
                        out.push(v);
                    }
                }
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            Inst::MakeClosure {
                func: name,
                captures,
            } => {
                let mut caps = Vec::with_capacity(captures.len());
                for c in captures {
                    caps.push(get(*c)?);
                }
                Ok(Value::Closure {
                    func: name.clone(),
                    captures: caps,
                })
            }
            Inst::MakeObject { class, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                let mut fields = HashMap::new();
                fields.insert("__args__".to_string(), Value::Tuple(vals));
                Ok(Value::Object(Rc::new(RefCell::new(Object {
                    class: class.clone(),
                    fields,
                }))))
            }
            Inst::GetAttr { obj, name } => {
                let o = get(*obj)?;
                match o {
                    Value::Object(o) => {
                        let ob = o.borrow();
                        ob.fields.get(name).cloned().ok_or_else(|| {
                            UirError::runtime(format!(
                                "object of class '{}' has no attribute '{}'",
                                ob.class, name
                            ))
                        })
                    }
                    Value::Tensor(t) => match name.as_str() {
                        "shape" => Ok(Value::Tensor(
                            Tensor::from_slice_i64(
                                &[t.ndim()],
                                &t.shape().iter().map(|x| *x as i64).collect::<Vec<_>>(),
                            )
                            .map_err(terr)?,
                        )),
                        _ => Err(UirError::runtime(format!(
                            "tensor has no attribute '{}'",
                            name
                        ))),
                    },
                    other => Err(UirError::runtime(format!(
                        "cannot read attribute '{}' of {}",
                        name,
                        other.type_name()
                    ))),
                }
            }
            Inst::SetAttr { obj, name, value } => {
                let o = get(*obj)?;
                let v = get(*value)?;
                match o {
                    Value::Object(o) => {
                        o.borrow_mut().fields.insert(name.clone(), v);
                        Ok(Value::None)
                    }
                    other => Err(UirError::runtime(format!(
                        "cannot set attribute '{}' on {}",
                        name,
                        other.type_name()
                    ))),
                }
            }
            Inst::GetItem { obj, key } => {
                let o = get(*obj)?;
                let k = get(*key)?;
                get_item(&o, &k)
            }
            Inst::SetItem { obj, key, value } => {
                let o = get(*obj)?;
                let k = get(*key)?;
                let v = get(*value)?;
                set_item(&o, &k, v)
            }
            Inst::TensorConst(t) => Ok(self.alloc_tensor(t.clone())),
            Inst::Splat {
                value,
                dtype,
                shape,
            } => {
                let x = get(*value)?.as_f64()?;
                Ok(self.alloc_tensor(Tensor::full(shape, x, *dtype)))
            }
            Inst::MakeTensor {
                dtype,
                shape,
                elems,
            } => {
                let mut vals = Vec::with_capacity(elems.len());
                for e in elems {
                    vals.push(get(*e)?.as_f64()?);
                }
                let t = Tensor::from_slice_with_dtype(shape, &vals, *dtype).map_err(terr)?;
                Ok(self.alloc_tensor(t))
            }
            Inst::TensorToScalar { value } => {
                let t = get(*value)?;
                let t = t.as_tensor()?;
                let x = t.to_vec_f64().first().copied().unwrap_or(0.0);
                Ok(match &func.values[cur as usize].ty {
                    Ty::Float32 => Value::Float32(x as f32),
                    Ty::Float64 => Value::Float64(x),
                    Ty::Bool => Value::Bool(x != 0.0),
                    Ty::Int => Value::Int(x as i64),
                    _ => scalar_from_float(x, t.dtype()),
                })
            }
            Inst::DeviceTransfer { value, to } => {
                let t = get(*value)?;
                let t = t.as_tensor()?;
                match to {
                    UDevice::Cpu => Ok(Value::Tensor(
                        t.to_device(nyx_tensor::Device::Cpu).map_err(terr)?,
                    )),
                    other => Err(UirError::unsupported(format!(
                        "UIR interpreter cannot transfer tensors to {} (CPU only)",
                        other
                    ))),
                }
            }
            // Remaining tensor instructions share the kernel dispatcher.
            other if is_tensor_inst(other) => {
                // Borrow tensor operands directly from the frame environment:
                // no Value clones and no Tensor struct (shape/strides Vec)
                // clones per instruction.
                let mut tensors: Vec<&Tensor> = Vec::new();
                match other {
                    Inst::TensorBin { lhs, rhs, .. } | Inst::MatMul { lhs, rhs } => {
                        tensors.push(get_env(env, *lhs)?.as_tensor()?);
                        tensors.push(get_env(env, *rhs)?.as_tensor()?);
                    }
                    Inst::Embedding { weight, indices } => {
                        tensors.push(get_env(env, *weight)?.as_tensor()?);
                        tensors.push(get_env(env, *indices)?.as_tensor()?);
                    }
                    Inst::LayerNorm {
                        value,
                        weight,
                        bias,
                        ..
                    } => {
                        tensors.push(get_env(env, *value)?.as_tensor()?);
                        if let Some(w) = weight {
                            tensors.push(get_env(env, *w)?.as_tensor()?);
                        }
                        if let Some(b) = bias {
                            tensors.push(get_env(env, *b)?.as_tensor()?);
                        }
                    }
                    Inst::RmsNorm { value, weight, .. } => {
                        tensors.push(get_env(env, *value)?.as_tensor()?);
                        if let Some(w) = weight {
                            tensors.push(get_env(env, *w)?.as_tensor()?);
                        }
                    }
                    Inst::FusedElementwise { inputs, .. } => {
                        for i in inputs {
                            tensors.push(get_env(env, *i)?.as_tensor()?);
                        }
                    }
                    Inst::Concat { inputs, .. } => {
                        for i in inputs {
                            tensors.push(get_env(env, *i)?.as_tensor()?);
                        }
                    }
                    _ => {
                        let uses = other.uses();
                        for u in uses {
                            tensors.push(get_env(env, u)?.as_tensor()?);
                        }
                    }
                }
                let (out_shape, out_dtype) = match &func.values[cur as usize].ty {
                    Ty::Tensor(tt) => (tt.shape.clone(), tt.dtype),
                    other => {
                        return Err(UirError::runtime(format!(
                            "tensor instruction declared non-tensor type {}",
                            other
                        )))
                    }
                };
                let t = execute_tensor_inst(other, &tensors, &out_shape, out_dtype)?;
                Ok(self.alloc_tensor(t))
            }
            Inst::Quantize {
                value,
                dtype,
                quant,
            } => {
                let t = get(*value)?;
                let t = t.as_tensor()?;
                let q = quantize_tensor(t, *dtype, quant)?;
                Ok(self.alloc_tensor(q))
            }
            Inst::Dequantize { value, dtype } => {
                let spec = match &func.values[*value as usize].ty {
                    Ty::Tensor(tt) => tt.quant.clone().ok_or_else(|| {
                        UirError::runtime("Dequantize operand type lacks quantisation spec")
                    })?,
                    other => {
                        return Err(UirError::runtime(format!(
                            "Dequantize operand has non-tensor type {}",
                            other
                        )))
                    }
                };
                let t = get(*value)?;
                let t = t.as_tensor()?;
                let q = dequantize_with_spec(t, &spec, *dtype)?;
                Ok(self.alloc_tensor(q))
            }
            Inst::TensorCast { value, dtype } => {
                let t = get(*value)?;
                let t = t.as_tensor()?;
                Ok(self.alloc_tensor(t.cast(*dtype)))
            }
            _ => Err(UirError::runtime("unimplemented instruction")),
        }
    }

    fn eval_builtin(&mut self, op: Builtin, vals: &[Value]) -> Result<Value> {
        match op {
            Builtin::Print => {
                let mut parts = Vec::with_capacity(vals.len());
                for v in vals {
                    parts.push(v.display_str());
                }
                let line = parts.join(" ");
                if self.echo {
                    println!("{}", line);
                }
                if !self.output.is_empty() {
                    self.output.push('\n');
                }
                self.output.push_str(&line);
                Ok(Value::None)
            }
            Builtin::Len => match vals.first() {
                Some(Value::Str(s)) => Ok(Value::Int(s.chars().count() as i64)),
                Some(Value::Bytes(b)) => Ok(Value::Int(b.len() as i64)),
                Some(Value::List(l)) => Ok(Value::Int(l.borrow().len() as i64)),
                Some(Value::Tuple(t)) => Ok(Value::Int(t.len() as i64)),
                Some(Value::Dict(d)) => Ok(Value::Int(d.borrow().len() as i64)),
                Some(Value::Set(s)) => Ok(Value::Int(s.borrow().len() as i64)),
                Some(other) => Err(UirError::runtime(format!(
                    "len() not defined for {}",
                    other.type_name()
                ))),
                None => Err(UirError::runtime("len() expects one argument")),
            },
            Builtin::ToStr => {
                let v = vals
                    .first()
                    .ok_or_else(|| UirError::runtime("str() expects one argument"))?;
                Ok(Value::Str(v.display_str()))
            }
            Builtin::Abs => {
                let v = vals
                    .first()
                    .ok_or_else(|| UirError::runtime("abs() expects one argument"))?;
                match v {
                    Value::Int(i) => Ok(Value::Int(i.wrapping_abs())),
                    Value::BigInt(b) => Ok(Value::BigInt(b.abs())),
                    Value::Float32(x) => Ok(Value::Float32(x.abs())),
                    Value::Float64(x) => Ok(Value::Float64(x.abs())),
                    other => Err(UirError::runtime(format!(
                        "abs() not defined for {}",
                        other.type_name()
                    ))),
                }
            }
            Builtin::Min | Builtin::Max => {
                if vals.len() != 2 {
                    return Err(UirError::runtime(format!(
                        "{}() expects two arguments",
                        op.name()
                    )));
                }
                let want_min = matches!(op, Builtin::Min);
                match (&vals[0], &vals[1]) {
                    (Value::Int(a), Value::Int(b)) => Ok(Value::Int(if want_min {
                        (*a).min(*b)
                    } else {
                        (*a).max(*b)
                    })),
                    (Value::Float32(a), Value::Float32(b)) => {
                        Ok(Value::Float32(if want_min { a.min(*b) } else { a.max(*b) }))
                    }
                    (Value::Float64(a), Value::Float64(b)) => {
                        Ok(Value::Float64(if want_min { a.min(*b) } else { a.max(*b) }))
                    }
                    (Value::BigInt(a), Value::BigInt(b)) => Ok(Value::BigInt(if want_min {
                        if a <= b {
                            a.clone()
                        } else {
                            b.clone()
                        }
                    } else if a >= b {
                        a.clone()
                    } else {
                        b.clone()
                    })),
                    _ => Err(UirError::runtime(format!(
                        "{}() requires two equal numeric types",
                        op.name()
                    ))),
                }
            }
            Builtin::Sqrt => match vals.first() {
                Some(Value::Float32(x)) => Ok(Value::Float32(x.sqrt())),
                Some(Value::Float64(x)) => Ok(Value::Float64(x.sqrt())),
                _ => Err(UirError::runtime("sqrt() requires a float")),
            },
            Builtin::RangeCond => {
                if vals.len() != 3 {
                    return Err(UirError::runtime("range_cond expects 3 arguments"));
                }
                let iv = vals[0].as_i64()?;
                let end = vals[1].as_i64()?;
                let step = vals[2].as_i64()?;
                Ok(Value::Bool(if step > 0 {
                    iv < end
                } else if step < 0 {
                    iv > end
                } else {
                    false
                }))
            }
            Builtin::Assert => {
                let cond = vals
                    .first()
                    .ok_or_else(|| UirError::runtime("assert expects a condition"))?
                    .as_bool()?;
                if cond {
                    Ok(Value::None)
                } else {
                    let msg = vals
                        .get(1)
                        .map(|v| v.display_str())
                        .unwrap_or_else(|| "assertion failed".to_string());
                    Err(UirError::runtime(format!("assertion failed: {}", msg)))
                }
            }
        }
    }
}

fn scalar_from_float(x: f64, d: DType) -> Value {
    match d {
        DType::F16 | DType::BF16 | DType::F32 => Value::Float32(x as f32),
        DType::F64 => Value::Float64(x),
        DType::Bool => Value::Bool(x != 0.0),
        _ => Value::Int(x as i64),
    }
}

pub fn is_tensor_inst(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::TensorBin { .. }
            | Inst::TensorUnary { .. }
            | Inst::TensorScalar { .. }
            | Inst::Clamp { .. }
            | Inst::FusedElementwise { .. }
            | Inst::MatMul { .. }
            | Inst::Reshape { .. }
            | Inst::Transpose { .. }
            | Inst::Permute { .. }
            | Inst::Flatten { .. }
            | Inst::Broadcast { .. }
            | Inst::Concat { .. }
            | Inst::Reduce { .. }
            | Inst::Softmax { .. }
            | Inst::LogSoftmax { .. }
            | Inst::LayerNorm { .. }
            | Inst::RmsNorm { .. }
            | Inst::Embedding { .. }
    )
}

pub fn get_env(env: &[Option<Value>], v: ValueId) -> Result<&Value> {
    env.get(v as usize)
        .and_then(|x| x.as_ref())
        .ok_or_else(|| UirError::runtime(format!("read of undefined value v{}", v)))
}

fn get_item(obj: &Value, key: &Value) -> Result<Value> {
    match obj {
        Value::List(l) => {
            let l = l.borrow();
            let i = key.as_i64()?;
            let idx = normalize_index(i, l.len())?;
            Ok(l[idx].clone())
        }
        Value::Tuple(t) => {
            let i = key.as_i64()?;
            let idx = normalize_index(i, t.len())?;
            Ok(t[idx].clone())
        }
        Value::Str(s) => {
            let i = key.as_i64()?;
            let chars: Vec<char> = s.chars().collect();
            let idx = normalize_index(i, chars.len())?;
            Ok(Value::Str(chars[idx].to_string()))
        }
        Value::Bytes(b) => {
            let i = key.as_i64()?;
            let idx = normalize_index(i, b.len())?;
            Ok(Value::Int(b[idx] as i64))
        }
        Value::Dict(d) => {
            let d = d.borrow();
            d.iter()
                .find(|(k, _)| val_eq(k, key))
                .map(|(_, v)| v.clone())
                .ok_or_else(|| UirError::runtime("dict key not found"))
        }
        other => Err(UirError::runtime(format!(
            "cannot index value of type {}",
            other.type_name()
        ))),
    }
}

fn normalize_index(i: i64, len: usize) -> Result<usize> {
    let idx = if i < 0 { i + len as i64 } else { i };
    if idx < 0 || (idx as usize) >= len {
        Err(UirError::runtime(format!(
            "index {} out of range for length {}",
            i, len
        )))
    } else {
        Ok(idx as usize)
    }
}

fn set_item(obj: &Value, key: &Value, v: Value) -> Result<Value> {
    match obj {
        Value::List(l) => {
            let i = key.as_i64()?;
            let mut l = l.borrow_mut();
            let len = l.len();
            let idx = normalize_index(i, len)?;
            l[idx] = v;
            Ok(Value::None)
        }
        Value::Dict(d) => {
            let mut d = d.borrow_mut();
            if let Some(slot) = d.iter_mut().find(|(k, _)| val_eq(k, key)) {
                slot.1 = v;
            } else {
                d.push((key.clone(), v));
            }
            Ok(Value::None)
        }
        other => Err(UirError::runtime(format!(
            "item assignment not supported for {}",
            other.type_name()
        ))),
    }
}

pub fn cast_value(v: Value, to: &Ty) -> Result<Value> {
    let is_big = matches!(v, Value::BigInt(_));
    if is_big || matches!(to, Ty::BigInt) {
        return cast_bigint(v, to);
    }
    let c = match &v {
        Value::None => Const::None,
        Value::Bool(b) => Const::Bool(*b),
        Value::Int(i) => Const::Int(*i),
        Value::Float32(x) => Const::Float32(*x),
        Value::Float64(x) => Const::Float64(*x),
        other => {
            return Err(UirError::runtime(format!(
                "cannot cast {} value",
                other.type_name()
            )))
        }
    };
    let from = match &v {
        Value::None => Ty::None,
        Value::Bool(_) => Ty::Bool,
        Value::Int(_) => Ty::Int,
        Value::Float32(_) => Ty::Float32,
        Value::Float64(_) => Ty::Float64,
        _ => Ty::Any,
    };
    let out = eval_cast(&from, to, &c)?;
    Value::from_const(&out)
}

fn cast_bigint(v: Value, to: &Ty) -> Result<Value> {
    match to {
        Ty::BigInt => {
            let b = match v {
                Value::BigInt(b) => b,
                Value::Bool(b) => BigInt::from(b as i64),
                Value::Int(i) => BigInt::from(i),
                Value::Float32(x) => BigInt::from(x as i64),
                Value::Float64(x) => BigInt::from(x as i64),
                other => {
                    return Err(UirError::runtime(format!(
                        "cannot cast {} to bigint",
                        other.type_name()
                    )))
                }
            };
            Ok(Value::BigInt(b))
        }
        Ty::Int => Ok(Value::Int(match v {
            Value::BigInt(b) => bigint_to_i64(&b),
            Value::Int(i) => i,
            Value::Bool(b) => b as i64,
            Value::Float32(x) => x as i64,
            Value::Float64(x) => x as i64,
            other => {
                return Err(UirError::runtime(format!(
                    "cannot cast {} to int",
                    other.type_name()
                )))
            }
        })),
        Ty::Float64 => Ok(Value::Float64(match v {
            Value::BigInt(b) => b.to_f64().unwrap_or(f64::NAN),
            other => other.as_f64()?,
        })),
        Ty::Float32 => Ok(Value::Float32(match v {
            Value::BigInt(b) => b.to_f64().unwrap_or(f64::NAN) as f32,
            other => other.as_f64()? as f32,
        })),
        Ty::Bool => Ok(Value::Bool(match v {
            Value::BigInt(b) => !b.is_zero(),
            other => other.as_i64()? != 0,
        })),
        other => Err(UirError::unsupported(format!(
            "cast to {} is not implemented",
            other
        ))),
    }
}

pub fn eval_value_bin(op: BinOp, a: Value, b: Value) -> Result<Value> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => {
            let r = match op {
                BinOp::Add => x.wrapping_add(y),
                BinOp::Sub => x.wrapping_sub(y),
                BinOp::Mul => x.wrapping_mul(y),
                BinOp::Div => {
                    if y == 0 {
                        return Err(UirError::runtime("integer division by zero"));
                    }
                    x.wrapping_div(y)
                }
                BinOp::FloorDiv => {
                    if y == 0 {
                        return Err(UirError::runtime("integer floor division by zero"));
                    }
                    floor_div_i64(x, y)
                }
                BinOp::Mod => {
                    if y == 0 {
                        return Err(UirError::runtime("integer modulo by zero"));
                    }
                    floor_mod_i64(x, y)
                }
                BinOp::Pow => {
                    if y < 0 {
                        return Err(UirError::runtime("negative exponent for integer power"));
                    }
                    let mut base = x;
                    let mut exp = y as u64;
                    let mut acc: i64 = 1;
                    while exp > 0 {
                        if exp & 1 == 1 {
                            acc = acc.wrapping_mul(base);
                        }
                        base = base.wrapping_mul(base);
                        exp >>= 1;
                    }
                    acc
                }
                BinOp::Shl => {
                    if !(0..64).contains(&y) {
                        return Err(UirError::runtime("shift count out of range 0..64"));
                    }
                    x.wrapping_shl(y as u32)
                }
                BinOp::Shr => {
                    if !(0..64).contains(&y) {
                        return Err(UirError::runtime("shift count out of range 0..64"));
                    }
                    x >> (y as u32)
                }
                BinOp::BitAnd => x & y,
                BinOp::BitOr => x | y,
                BinOp::BitXor => x ^ y,
            };
            Ok(Value::Int(r))
        }
        (Value::Float64(x), Value::Float64(y)) => Ok(Value::Float64(eval_float_pair(op, x, y)?)),
        (Value::Float32(x), Value::Float32(y)) => {
            let r = match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => {
                    if y == 0.0 {
                        return Err(UirError::runtime("float division by zero"));
                    }
                    x / y
                }
                _ => eval_float_pair(op, x as f64, y as f64)? as f32,
            };
            Ok(Value::Float32(r))
        }
        (Value::Str(x), Value::Str(y)) if op == BinOp::Add => Ok(Value::Str(x + &y)),
        (Value::List(x), Value::List(y)) if op == BinOp::Add => {
            let mut out = x.borrow().clone();
            out.extend(y.borrow().iter().cloned());
            Ok(Value::List(Rc::new(RefCell::new(out))))
        }
        (Value::Tuple(x), Value::Tuple(y)) if op == BinOp::Add => {
            let mut out = x;
            out.extend(y);
            Ok(Value::Tuple(out))
        }
        (Value::BigInt(x), Value::BigInt(y)) => eval_bigint_bin(op, x, y).map(Value::BigInt),
        (a, b) => Err(UirError::runtime(format!(
            "binary '{}' is not defined for {} and {}",
            op.name(),
            a.type_name(),
            b.type_name()
        ))),
    }
}

fn eval_float_pair(op: BinOp, x: f64, y: f64) -> Result<f64> {
    Ok(match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => {
            if y == 0.0 {
                return Err(UirError::runtime("float division by zero"));
            }
            x / y
        }
        BinOp::FloorDiv => {
            if y == 0.0 {
                return Err(UirError::runtime("float floor division by zero"));
            }
            (x / y).floor()
        }
        BinOp::Mod => {
            if y == 0.0 {
                return Err(UirError::runtime("float modulo by zero"));
            }
            let r = x - (x / y).floor() * y;
            if r == 0.0 {
                0.0
            } else {
                r
            }
        }
        BinOp::Pow => x.powf(y),
        _ => return Err(UirError::runtime("bitwise operation on float")),
    })
}

pub fn eval_bigint_bin(op: BinOp, x: BigInt, y: BigInt) -> Result<BigInt> {
    Ok(match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => {
            if y.is_zero() {
                return Err(UirError::runtime("bigint division by zero"));
            }
            x / y
        }
        BinOp::FloorDiv => {
            if y.is_zero() {
                return Err(UirError::runtime("bigint floor division by zero"));
            }
            floor_div_big(x, &y)
        }
        BinOp::Mod => {
            if y.is_zero() {
                return Err(UirError::runtime("bigint modulo by zero"));
            }
            let q = floor_div_big(x.clone(), &y);
            q * y
        }
        BinOp::Pow => {
            if y.is_negative() {
                return Err(UirError::runtime("negative exponent for bigint power"));
            }
            let exp = y
                .to_u32()
                .ok_or_else(|| UirError::runtime("bigint exponent too large"))?;
            x.pow(exp)
        }
        BinOp::Shl => {
            if y.is_negative() {
                return Err(UirError::runtime("negative shift count"));
            }
            let s = y
                .to_usize()
                .ok_or_else(|| UirError::runtime("shift count too large"))?;
            x << s
        }
        BinOp::Shr => {
            if y.is_negative() {
                return Err(UirError::runtime("negative shift count"));
            }
            let s = y
                .to_usize()
                .ok_or_else(|| UirError::runtime("shift count too large"))?;
            x >> s
        }
        BinOp::BitAnd => x & y,
        BinOp::BitOr => x | y,
        BinOp::BitXor => x ^ y,
    })
}

fn floor_div_big(x: BigInt, y: &BigInt) -> BigInt {
    let q = &x / y;
    let r = &x % y;
    if !r.is_zero() && (r.is_negative() != y.is_negative()) {
        q - 1
    } else {
        q
    }
}

fn eval_value_un(op: UnOp, a: Value) -> Result<Value> {
    match (op, a) {
        (UnOp::Neg, Value::Int(x)) => Ok(Value::Int(x.wrapping_neg())),
        (UnOp::Pos, Value::Int(x)) => Ok(Value::Int(x)),
        (UnOp::Neg, Value::Float32(x)) => Ok(Value::Float32(-x)),
        (UnOp::Pos, Value::Float32(x)) => Ok(Value::Float32(x)),
        (UnOp::Neg, Value::Float64(x)) => Ok(Value::Float64(-x)),
        (UnOp::Pos, Value::Float64(x)) => Ok(Value::Float64(x)),
        (UnOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
        (UnOp::Invert, Value::Int(x)) => Ok(Value::Int(!x)),
        (UnOp::Neg, Value::BigInt(b)) => Ok(Value::BigInt(-b)),
        (UnOp::Pos, Value::BigInt(b)) => Ok(Value::BigInt(b)),
        (UnOp::Invert, Value::BigInt(b)) => Ok(Value::BigInt(-b - 1)),
        (op, v) => Err(UirError::runtime(format!(
            "unary '{}' not defined for {}",
            op.name(),
            v.type_name()
        ))),
    }
}

fn eval_value_cmp(op: CmpOp, a: &Value, b: &Value) -> Result<bool> {
    if matches!(op, CmpOp::Eq | CmpOp::NotEq) {
        let eq = val_eq(a, b);
        return Ok(if op == CmpOp::Eq { eq } else { !eq });
    }
    let ord = match (a, b) {
        (Value::Int(x), Value::Int(y)) => x.partial_cmp(y),
        (Value::BigInt(x), Value::BigInt(y)) => x.partial_cmp(y),
        (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y),
        (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y),
        (Value::Str(x), Value::Str(y)) => x.partial_cmp(y),
        (Value::Bytes(x), Value::Bytes(y)) => x.partial_cmp(y),
        (Value::Bool(x), Value::Bool(y)) => x.partial_cmp(y),
        _ => {
            return Err(UirError::runtime(format!(
                "ordered comparison not defined for {} and {}",
                a.type_name(),
                b.type_name()
            )))
        }
    };
    Ok(match op {
        CmpOp::Lt => matches!(ord, Some(std::cmp::Ordering::Less)),
        CmpOp::LtE => matches!(
            ord,
            Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
        ),
        CmpOp::Gt => matches!(ord, Some(std::cmp::Ordering::Greater)),
        CmpOp::GtE => matches!(
            ord,
            Some(std::cmp::Ordering::Greater) | Some(std::cmp::Ordering::Equal)
        ),
        _ => false,
    })
}

/// Convenience: constant-fold helper for tests.
pub fn const_value(c: &Const) -> Result<Value> {
    Value::from_const(c)
}
