//! Reference interpreter for unified SSA IR.
//!
//! Executes the whole supported value domain (scalars, BigInt, complex,
//! strings, bytes, lists, tuples, dicts, sets, objects, closures, exceptions,
//! modules/imports via host calls, and tensors) directly from UIR.  Tensor
//! kernels delegate to `nyx_tensor` so behaviour matches the AI graph runtime.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};
use nyx_tensor::{DType, Tensor};

use crate::eval::{
    dequantize_with_spec, eval_cast, eval_fused_compiled_refs, execute_tensor_inst, floor_div_i64,
    floor_mod_i64, parse_bigint, quantize_tensor, CompiledFusedExpr,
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

/// Pre-parsed constant stored in a compiled plan.
#[derive(Clone, Debug)]
enum PreConst {
    Value(Value),
    BadBigInt(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CastKind {
    Bool,
    Int,
    BigInt,
    Float32,
    Float64,
}

/// One pre-decoded instruction of the fast scalar interpreter.  Anything
/// outside the scalar/aggregate fast path (calls, builtins, tensors, objects)
/// is kept as `Slow` and delegated to the reference instruction executor.
#[derive(Clone, Copy, Debug)]
enum FastOp {
    Const {
        dst: u32,
        k: u32,
    },
    ConstInt {
        dst: u32,
        value: i64,
    },
    ConstBool {
        dst: u32,
        value: bool,
    },
    ConstFloat64 {
        dst: u32,
        value: f64,
    },
    ConstFloat32 {
        dst: u32,
        value: f32,
    },
    Copy {
        dst: u32,
        src: u32,
    },
    Cast {
        dst: u32,
        src: u32,
        to: CastKind,
    },
    CastIntBig {
        dst: u32,
        src: u32,
    },
    Bin {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    /// Statically `Int` operands: inline unboxed integer fast path with the
    /// generic evaluator as a fallback for unverified/mismatched modules.
    BinInt {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    BinFloat64 {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    BinFloat32 {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    BinBig {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    /// Fused `BigInt * (Int as BigInt)` from an adjacent `Cast Int -> BigInt`
    /// whose only use is this multiply.  The intermediate BigInt allocation is
    /// eliminated and, when the BigInt operand is dead after the multiply, its
    /// already-allocated digit buffer is reused by the scalar multiply.
    BigMulInt {
        dst: u32,
        big: u32,
        int: u32,
        big_first: bool,
        take_big: bool,
    },
    Un {
        dst: u32,
        op: UnOp,
        src: u32,
    },
    Cmp {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpInt {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpFloat64 {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpFloat32 {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpBig {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    Free {
        dst: u32,
        src: u32,
    },
    Slow {
        dst: u32,
        vid: u32,
    },
}

#[derive(Clone, Copy, Debug)]
enum FastTerm {
    Br {
        target: u32,
        edge: u32,
    },
    CondBr {
        cond: u32,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    Return(Option<u32>),
    Throw(u32),
    Unreachable,
}

/// One phi assignment performed on a control-flow edge.
#[derive(Clone, Copy, Debug)]
struct PhiCopy {
    dst: u32,
    /// `u32::MAX` marks a missing incoming entry, which is reported at run
    /// time exactly like the reference interpreter.
    src: u32,
    /// The source slot's value is dead after this copy, so the edge can move
    /// the value instead of cloning it (avoids BigInt/Tensor refcount churn
    /// on loop-carried values).
    move_src: bool,
}

/// Phi assignments performed on one control-flow edge.
#[derive(Clone, Debug, Default)]
struct PhiEdge {
    copies: Vec<PhiCopy>,
    simultaneous: bool,
    from: u32,
    to: u32,
}

/// Compact fixed-size bitset over SSA value slots, used by the compile-time
/// liveness pass that decides which phi copies may move instead of clone.
#[derive(Clone, PartialEq, Eq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(nbits: usize) -> BitSet {
        BitSet {
            words: vec![0; (nbits + 63) / 64],
        }
    }

    #[inline]
    fn insert(&mut self, bit: u32) {
        let b = bit as usize;
        self.words[b >> 6] |= 1u64 << (b & 63);
    }

    #[inline]
    fn contains(&self, bit: u32) -> bool {
        let b = bit as usize;
        (self.words[b >> 6] >> (b & 63)) & 1 != 0
    }

    #[inline]
    fn union_with(&mut self, other: &BitSet) {
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            *a |= *b;
        }
    }

    #[inline]
    fn union_into(&mut self, src: &BitSet, minus: &BitSet) {
        for ((a, s), m) in self
            .words
            .iter_mut()
            .zip(src.words.iter())
            .zip(minus.words.iter())
        {
            *a |= *s & !*m;
        }
    }
}

#[derive(Clone, Debug)]
struct CompiledBlock {
    entry_has_phis: bool,
    ops: Vec<FastOp>,
    term: FastTerm,
}

#[derive(Clone, Debug)]
struct CompiledFunction {
    consts: Vec<PreConst>,
    blocks: Vec<CompiledBlock>,
    edges: Vec<PhiEdge>,
    /// Precompiled fused-elementwise plans indexed by value id.  Reusing the
    /// plan across calls avoids rebuilding the vector-slot program and tape on
    /// every execution of a fused node.
    fused: Vec<Option<CompiledFusedExpr>>,
    /// True when every operation and terminator in this function is a pure
    /// scalar plan op that the compact typed-slot executor supports.  Such
    /// functions never re-enter the interpreter or touch tensors/host calls,
    /// so they run on a smaller register file with direct Int/Bool/Float/BigInt
    /// slots instead of the 80-byte public `Value` enum.
    typed: bool,
    /// Pre-decoded single-block tensor pipeline used by
    /// [`Interpreter::run_entry_tensors`].  It executes AIG-lowered graphs
    /// directly on borrowed input tensors: no `Value` argument vector, no
    /// input `Tensor` header clones, no 80-byte per-value slot array and no
    /// tuple of cloned output headers.
    tensor_entry: Option<TensorPlan>,
    nslots: usize,
}

/// Output contract of a compiled tensor-only entry function.
#[derive(Clone, Debug)]
enum TensorOutputPlan {
    None,
    Single(u32),
    /// Elements of the final `MakeTuple`, in return order.  Incoming values
    /// may repeat; extraction clones every occurrence except the last.
    Tuple(Vec<u32>),
}

/// Pre-decoded operand list of one tensor kernel step.
#[derive(Clone, Debug)]
enum TensorPlanOperands {
    Unary(u32),
    Binary(u32, u32),
    Ternary(u32, u32, u32),
    LayerNorm {
        value: u32,
        weight: Option<u32>,
        bias: Option<u32>,
    },
    RmsNorm {
        value: u32,
        weight: Option<u32>,
    },
    /// `FusedElementwise` / `Concat` keep their declared input order; other
    /// tensor kernels use `Inst::uses()` order (the same order as `exec_inst`).
    Many(Vec<u32>),
}

/// One executable step of a compiled tensor-only entry function.
#[derive(Clone, Debug)]
enum TensorPlanOp {
    /// `TensorConst` clones the stored module tensor and counts one allocated
    /// tensor, matching `exec_inst`.
    Const { dst: u32, value: Tensor },
    Kernel {
        dst: u32,
        /// Value id of this instruction; indexes `CompiledFunction::fused`
        /// so fused-elementwise steps reuse the precompiled F32/F64 plan.
        vid: u32,
        inst: Inst,
        out_shape: Vec<usize>,
        out_dtype: DType,
        operands: TensorPlanOperands,
    },
}

/// A single-block, straight-line tensor plan with only tensor parameters and a
/// tensor / tensor-tuple / none return.  Anything outside that shape falls
/// back to the fully general interpreter path.
#[derive(Clone, Debug)]
struct TensorPlan {
    ops: Vec<TensorPlanOp>,
    output: TensorOutputPlan,
    nslots: usize,
}

/// Slot storage for the tensor fast path.  Input tensors are represented as
/// borrowed indices instead of cloned `Value::Tensor` headers; produced
/// tensors are owned and moved into the output at return.
#[derive(Debug)]
enum TensorSlot {
    Empty,
    Borrowed(usize),
    Owned(Tensor),
}

impl TensorSlot {
    #[inline]
    fn tensor<'a>(&'a self, inputs: &'a [Tensor], v: u32) -> Result<&'a Tensor> {
        match self {
            TensorSlot::Owned(t) => Ok(t),
            TensorSlot::Borrowed(i) => inputs.get(*i).ok_or_else(|| undefined_value(v)),
            TensorSlot::Empty => Err(undefined_value(v)),
        }
    }
}

#[inline]
fn tensor_slot_ref<'a>(
    slots: &'a [TensorSlot],
    inputs: &'a [Tensor],
    v: u32,
) -> Result<&'a Tensor> {
    match slots.get(v as usize) {
        Some(slot) => slot.tensor(inputs, v),
        None => Err(undefined_value(v)),
    }
}

#[derive(Default)]
struct TensorPlanCounters {
    steps: u64,
    allocated: u64,
}

thread_local! {
    /// Reusable slot vector for tensor-entry runs.  Entries are cleared and
    /// dropped before the vector is returned, so no tensor data or references
    /// outlive a call.
    static TENSOR_ENTRY_SLOTS: RefCell<Vec<TensorSlot>> = RefCell::new(Vec::new());
}

/// Compile the fast tensor-entry plan when `func` has exactly the shape emitted
/// by the AIG -> UIR bridge after optimization: one block, tensor parameters,
/// only tensor-const/kernel instructions, and one tensor (or tuple-of-tensors)
/// result (or none).
fn compile_tensor_entry(func: &Function) -> Option<TensorPlan> {
    if func.blocks.len() != 1 {
        return None;
    }
    let block = &func.blocks[0];
    if !leading_phis(func, 0).is_empty() {
        return None;
    }
    if !func.params.iter().all(|p| {
        matches!(
            func.values.get(*p as usize).map(|v| &v.ty),
            Some(Ty::Tensor(_))
        )
    }) {
        return None;
    }
    let tuple_vid = match &block.term {
        Term::Return(None) => {
            if !matches!(func.ret_ty, Ty::None) {
                return None;
            }
            None
        }
        Term::Return(Some(v)) => match func.values.get(*v as usize).map(|val| &val.ty) {
            Some(Ty::Tensor(_)) => None,
            Some(Ty::Tuple(tys))
                if !tys.is_empty() && tys.iter().all(|t| matches!(t, Ty::Tensor(_))) =>
            {
                // Multi-output AIG graphs return `MakeTuple(outputs)` as the
                // final instruction of the block.
                if block.insts.last().copied() != Some(*v) {
                    return None;
                }
                match &func.values[*v as usize].inst {
                    Inst::MakeTuple(elems) if elems.len() == tys.len() => Some(*v),
                    _ => return None,
                }
            }
            _ => return None,
        },
        _ => return None,
    };
    let output = match &block.term {
        Term::Return(None) => TensorOutputPlan::None,
        Term::Return(Some(v)) => {
            if tuple_vid.is_some() {
                match &func.values[*v as usize].inst {
                    Inst::MakeTuple(elems) => TensorOutputPlan::Tuple(elems.clone()),
                    _ => return None,
                }
            } else {
                TensorOutputPlan::Single(*v)
            }
        }
        _ => return None,
    };
    let mut ops = Vec::with_capacity(block.insts.len());
    for &v in &block.insts {
        if Some(v) == tuple_vid {
            continue;
        }
        let val = func.values.get(v as usize)?;
        let (out_shape, out_dtype) = match &val.ty {
            Ty::Tensor(tt) => (tt.shape.clone(), tt.dtype),
            _ => return None,
        };
        match &val.inst {
            Inst::TensorConst(t) => ops.push(TensorPlanOp::Const {
                dst: v,
                value: t.clone(),
            }),
            other if is_tensor_inst(other) => {
                let operands = match other {
                    Inst::TensorUnary { value, .. }
                    | Inst::TensorScalar { value, .. }
                    | Inst::Clamp { value, .. }
                    | Inst::Reshape { value, .. }
                    | Inst::Transpose { value, .. }
                    | Inst::Permute { value, .. }
                    | Inst::Flatten { value, .. }
                    | Inst::Broadcast { value, .. }
                    | Inst::Reduce { value, .. }
                    | Inst::Softmax { value, .. }
                    | Inst::LogSoftmax { value, .. } => TensorPlanOperands::Unary(*value),
                    Inst::TensorBin { lhs, rhs, .. } | Inst::MatMul { lhs, rhs } => {
                        TensorPlanOperands::Binary(*lhs, *rhs)
                    }
                    Inst::MatMulBias { lhs, rhs, bias } => {
                        TensorPlanOperands::Ternary(*lhs, *rhs, *bias)
                    }
                    Inst::Embedding { weight, indices } => {
                        TensorPlanOperands::Binary(*weight, *indices)
                    }
                    Inst::LayerNorm {
                        value,
                        weight,
                        bias,
                        ..
                    } => TensorPlanOperands::LayerNorm {
                        value: *value,
                        weight: *weight,
                        bias: *bias,
                    },
                    Inst::RmsNorm { value, weight, .. } => TensorPlanOperands::RmsNorm {
                        value: *value,
                        weight: *weight,
                    },
                    Inst::FusedElementwise { inputs, .. } | Inst::Concat { inputs, .. } => {
                        TensorPlanOperands::Many(inputs.clone())
                    }
                    _ => return None,
                };
                ops.push(TensorPlanOp::Kernel {
                    dst: v,
                    vid: v,
                    inst: other.clone(),
                    out_shape,
                    out_dtype,
                    operands,
                });
            }
            _ => return None,
        }
    }
    Some(TensorPlan {
        ops,
        output,
        nslots: func.values.len(),
    })
}

#[inline]
fn take_tensor_output(slots: &mut [TensorSlot], inputs: &[Tensor], v: u32) -> Result<Tensor> {
    match slots.get_mut(v as usize) {
        Some(slot) => match std::mem::replace(slot, TensorSlot::Empty) {
            TensorSlot::Owned(t) => Ok(t),
            TensorSlot::Borrowed(i) => inputs.get(i).cloned().ok_or_else(|| undefined_value(v)),
            TensorSlot::Empty => Err(undefined_value(v)),
        },
        None => Err(undefined_value(v)),
    }
}

/// Execute one compiled tensor plan into a `Value` (`Tensor`, tuple of
/// tensors, or `None`).  `slots` is reused scratch storage; counters are
/// updated exactly where the general interpreter updates them so an error
/// leaves the same observable statistics.
#[inline]
fn eval_plan_kernel(
    inst: &Inst,
    vid: u32,
    fused: &[Option<CompiledFusedExpr>],
    tensors: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    if matches!(inst, Inst::FusedElementwise { .. }) {
        if let Some(compiled) = fused.get(vid as usize).and_then(|f| f.as_ref()) {
            return eval_fused_compiled_refs(compiled, tensors, out_shape, out_dtype);
        }
    }
    execute_tensor_inst(inst, tensors, out_shape, out_dtype)
}

fn run_tensor_plan(
    plan: &TensorPlan,
    func: &Function,
    fused: &[Option<CompiledFusedExpr>],
    inputs: &[Tensor],
    slots: &mut Vec<TensorSlot>,
    counters: &mut TensorPlanCounters,
) -> Result<Value> {
    slots.clear();
    slots.resize_with(plan.nslots, || TensorSlot::Empty);
    for (i, &p) in func.params.iter().enumerate() {
        let Some(slot) = slots.get_mut(p as usize) else {
            return Err(UirError::runtime("tensor plan parameter slot out of range"));
        };
        *slot = TensorSlot::Borrowed(i);
    }
    // The entry block is the only block executed, exactly as in `call_depth`.
    counters.steps += 1;
    for op in &plan.ops {
        match op {
            TensorPlanOp::Const { dst, value } => {
                let Some(slot) = slots.get_mut(*dst as usize) else {
                    return Err(UirError::runtime("tensor plan destination out of range"));
                };
                *slot = TensorSlot::Owned(value.clone());
                counters.allocated += 1;
            }
            TensorPlanOp::Kernel {
                dst,
                vid,
                inst,
                out_shape,
                out_dtype,
                operands,
            } => {
                let out = match operands {
                    TensorPlanOperands::Unary(a) => {
                        let a = tensor_slot_ref(slots, inputs, *a)?;
                        eval_plan_kernel(inst, *vid, fused, &[a], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::Binary(a, b) => {
                        let a = tensor_slot_ref(slots, inputs, *a)?;
                        let b = tensor_slot_ref(slots, inputs, *b)?;
                        eval_plan_kernel(inst, *vid, fused, &[a, b], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::Ternary(a, b, c) => {
                        let a = tensor_slot_ref(slots, inputs, *a)?;
                        let b = tensor_slot_ref(slots, inputs, *b)?;
                        let c = tensor_slot_ref(slots, inputs, *c)?;
                        eval_plan_kernel(inst, *vid, fused, &[a, b, c], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::LayerNorm {
                        value,
                        weight,
                        bias,
                    } => {
                        let a = tensor_slot_ref(slots, inputs, *value)?;
                        let mut args: [&Tensor; 3] = [a; 3];
                        let mut n = 1usize;
                        if let Some(w) = weight {
                            args[n] = tensor_slot_ref(slots, inputs, *w)?;
                            n += 1;
                        }
                        if let Some(b) = bias {
                            args[n] = tensor_slot_ref(slots, inputs, *b)?;
                            n += 1;
                        }
                        eval_plan_kernel(inst, *vid, fused, &args[..n], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::RmsNorm { value, weight } => {
                        let a = tensor_slot_ref(slots, inputs, *value)?;
                        if let Some(w) = weight {
                            let wt = tensor_slot_ref(slots, inputs, *w)?;
                            eval_plan_kernel(inst, *vid, fused, &[a, wt], out_shape, *out_dtype)?
                        } else {
                            eval_plan_kernel(inst, *vid, fused, &[a], out_shape, *out_dtype)?
                        }
                    }
                    TensorPlanOperands::Many(ids) => {
                        if ids.is_empty() {
                            eval_plan_kernel(inst, *vid, fused, &[], out_shape, *out_dtype)?
                        } else if ids.len() <= 4 {
                            let first = tensor_slot_ref(slots, inputs, ids[0])?;
                            let mut args: [&Tensor; 4] = [first; 4];
                            for (k, &id) in ids.iter().enumerate().skip(1) {
                                args[k] = tensor_slot_ref(slots, inputs, id)?;
                            }
                            eval_plan_kernel(
                                inst,
                                *vid,
                                fused,
                                &args[..ids.len()],
                                out_shape,
                                *out_dtype,
                            )?
                        } else {
                            let mut args: Vec<&Tensor> = Vec::with_capacity(ids.len());
                            for &id in ids {
                                args.push(tensor_slot_ref(slots, inputs, id)?);
                            }
                            eval_plan_kernel(inst, *vid, fused, &args, out_shape, *out_dtype)?
                        }
                    }
                };
                let Some(slot) = slots.get_mut(*dst as usize) else {
                    return Err(UirError::runtime("tensor plan destination out of range"));
                };
                *slot = TensorSlot::Owned(out);
                counters.allocated += 1;
            }
        }
    }
    match &plan.output {
        TensorOutputPlan::None => Ok(Value::None),
        TensorOutputPlan::Single(v) => Ok(Value::Tensor(take_tensor_output(slots, inputs, *v)?)),
        TensorOutputPlan::Tuple(elems) => {
            let mut items = Vec::with_capacity(elems.len());
            for (i, &v) in elems.iter().enumerate() {
                let is_last = !elems[i + 1..].contains(&v);
                let t = if is_last {
                    take_tensor_output(slots, inputs, v)?
                } else {
                    tensor_slot_ref(slots, inputs, v)?.clone()
                };
                items.push(Value::Tensor(t));
            }
            Ok(Value::Tuple(items))
        }
    }
}

#[inline]
fn is_scalar_ty(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::Bool | Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64
    )
}

fn op_supports_typed(op: &FastOp) -> bool {
    matches!(
        op,
        FastOp::Const { .. }
            | FastOp::ConstInt { .. }
            | FastOp::ConstBool { .. }
            | FastOp::ConstFloat64 { .. }
            | FastOp::ConstFloat32 { .. }
            | FastOp::Copy { .. }
            | FastOp::Cast { .. }
            | FastOp::CastIntBig { .. }
            | FastOp::BinInt { .. }
            | FastOp::BinFloat64 { .. }
            | FastOp::BinFloat32 { .. }
            | FastOp::BinBig { .. }
            | FastOp::BigMulInt { .. }
            | FastOp::Un { .. }
            | FastOp::CmpInt { .. }
            | FastOp::CmpFloat64 { .. }
            | FastOp::CmpFloat32 { .. }
            | FastOp::CmpBig { .. }
    )
}

/// A pre-decoded execution plan for every function in a module.  Building the
/// plan once removes per-instruction IR matching, repeated constant parsing
/// (BigInt literals), per-block phi scans and per-edge incoming-list searches
/// from the interpreter hot loop.
#[derive(Clone, Debug)]
pub struct CompiledModule {
    functions: Vec<CompiledFunction>,
    /// Index of the module entry function, resolved once at compile time.
    entry: Option<usize>,
}

fn leading_phis(func: &Function, block: BlockId) -> Vec<ValueId> {
    let mut out = Vec::new();
    for &v in &func.blocks[block as usize].insts {
        if matches!(func.values[v as usize].inst, Inst::Phi(_)) {
            out.push(v);
        } else {
            break;
        }
    }
    out
}

fn build_edge(func: &Function, from: BlockId, target: BlockId) -> PhiEdge {
    let phis = leading_phis(func, target);
    let mut copies = Vec::with_capacity(phis.len());
    for v in phis {
        match &func.values[v as usize].inst {
            Inst::Phi(incoming) => {
                let src = incoming
                    .iter()
                    .find(|(p, _)| *p == from)
                    .map(|(_, u)| *u)
                    .unwrap_or(u32::MAX);
                copies.push(PhiCopy {
                    dst: v,
                    src,
                    move_src: false,
                });
            }
            _ => unreachable!("leading_phis only returns phi values"),
        }
    }
    // In-place phi installation is equivalent to simultaneous installation
    // unless one phi destination is another phi's source on the same edge.
    let mut simultaneous = false;
    'outer: for i in 0..copies.len() {
        for j in 0..copies.len() {
            if i != j && copies[i].dst == copies[j].src {
                simultaneous = true;
                break 'outer;
            }
        }
    }
    PhiEdge {
        copies,
        simultaneous,
        from,
        to: target,
    }
}

/// Mark phi copies whose source value is dead after the edge, allowing the
/// interpreter to move instead of clone it.  The liveness analysis models
/// leading phis as edge uses (at the predecessor terminator) and edge writes
/// (defined at the successor entry); non-leading phis are ignored because the
/// fast interpreter never executes them.
fn mark_phi_moves(func: &Function, edges: &mut [PhiEdge]) {
    let nb = func.blocks.len();
    let nvals = func.values.len();
    let mut uses: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    let mut defs: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    let mut succs: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (bi, block) in func.blocks.iter().enumerate() {
        let mut defined = BitSet::new(nvals);
        if bi == 0 {
            for &p in &func.params {
                defined.insert(p);
                defs[bi].insert(p);
            }
        }
        for &v in &leading_phis(func, bi as BlockId) {
            defined.insert(v);
            defs[bi].insert(v);
        }
        for &v in &block.insts {
            let inst = &func.values[v as usize].inst;
            if matches!(inst, Inst::Phi(_)) {
                continue;
            }
            inst.for_each_use(&mut |u| {
                if !defined.contains(u) {
                    uses[bi].insert(u);
                }
            });
            if let Inst::Free(u) = inst {
                // `Free` reads `u`, then kills the slot.
                defined.insert(*u);
                defs[bi].insert(*u);
            }
            defined.insert(v);
            defs[bi].insert(v);
        }
        match &block.term {
            Term::CondBr {
                cond,
                then_block,
                else_block,
            } => {
                if !defined.contains(*cond) {
                    uses[bi].insert(*cond);
                }
                succs[bi].push(*then_block);
                succs[bi].push(*else_block);
            }
            Term::Return(Some(v)) | Term::Throw(v) => {
                if !defined.contains(*v) {
                    uses[bi].insert(*v);
                }
            }
            Term::Br(target) => succs[bi].push(*target),
            _ => {}
        }
        for e in edges.iter() {
            if e.from == bi as u32 {
                if !succs[bi].contains(&e.to) {
                    succs[bi].push(e.to);
                }
                for c in &e.copies {
                    if c.src != u32::MAX && !defined.contains(c.src) {
                        uses[bi].insert(c.src);
                    }
                }
            }
        }
    }
    let mut live_in: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    let mut live_out: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    loop {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let mut out = BitSet::new(nvals);
            for &s in &succs[bi] {
                out.union_with(&live_in[s as usize]);
            }
            let mut inp = uses[bi].clone();
            inp.union_into(&out, &defs[bi]);
            if out != live_out[bi] || inp != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = inp;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for edge in edges.iter_mut() {
        let target_live = &live_in[edge.to as usize];
        for i in 0..edge.copies.len() {
            let src = edge.copies[i].src;
            if src == u32::MAX || target_live.contains(src) {
                continue;
            }
            // If several copies read the same source slot, only the last copy
            // may move it; the earlier ones still need to clone it.
            let is_last_reader = !edge.copies[i + 1..].iter().any(|c| c.src == src);
            if is_last_reader {
                edge.copies[i].move_src = true;
            }
        }
    }
}

fn compile_cast_kind(to: &Ty) -> Option<CastKind> {
    match to {
        Ty::Bool => Some(CastKind::Bool),
        Ty::Int => Some(CastKind::Int),
        Ty::BigInt => Some(CastKind::BigInt),
        Ty::Float32 => Some(CastKind::Float32),
        Ty::Float64 => Some(CastKind::Float64),
        _ => None,
    }
}

fn compile_bin(func: &Function, dst: u32, op: BinOp, lhs: u32, rhs: u32) -> FastOp {
    match (&func.values[lhs as usize].ty, &func.values[rhs as usize].ty) {
        (Ty::Int, Ty::Int) => FastOp::BinInt { dst, op, lhs, rhs },
        (Ty::Float64, Ty::Float64) => FastOp::BinFloat64 { dst, op, lhs, rhs },
        (Ty::Float32, Ty::Float32) => FastOp::BinFloat32 { dst, op, lhs, rhs },
        (Ty::BigInt, Ty::BigInt) => FastOp::BinBig { dst, op, lhs, rhs },
        _ => FastOp::Bin { dst, op, lhs, rhs },
    }
}

fn compile_cmp(func: &Function, dst: u32, op: CmpOp, lhs: u32, rhs: u32) -> FastOp {
    match (&func.values[lhs as usize].ty, &func.values[rhs as usize].ty) {
        (Ty::Int, Ty::Int) => FastOp::CmpInt { dst, op, lhs, rhs },
        (Ty::Float64, Ty::Float64) => FastOp::CmpFloat64 { dst, op, lhs, rhs },
        (Ty::Float32, Ty::Float32) => FastOp::CmpFloat32 { dst, op, lhs, rhs },
        (Ty::BigInt, Ty::BigInt) => FastOp::CmpBig { dst, op, lhs, rhs },
        _ => FastOp::Cmp { dst, op, lhs, rhs },
    }
}

#[derive(Clone, Copy)]
struct BigMulFuse {
    int: u32,
    big: u32,
    big_first: bool,
    take_big: bool,
}

fn value_use_counts(func: &Function) -> Vec<u32> {
    let mut uses = vec![0u32; func.values.len()];
    let mut bump = |u: ValueId| {
        if let Some(slot) = uses.get_mut(u as usize) {
            *slot += 1;
        }
    };
    for block in &func.blocks {
        for &v in &block.insts {
            func.values[v as usize].inst.for_each_use(&mut |u| bump(u));
        }
        block.term.for_each_use(&mut bump);
    }
    uses
}

/// Find `Cast Int -> BigInt` instructions immediately followed by a
/// `BigInt * BigInt` multiply where the cast result has no other use.  The
/// pair lowers to one plan operation that multiplies by the integer scalar
/// directly, removing an intermediate heap-allocated BigInt per iteration.
fn find_bigmul_int_fusions(func: &Function, uses: &[u32]) -> (Vec<Option<BigMulFuse>>, Vec<bool>) {
    let n = func.values.len();
    let mut fused_into: Vec<Option<BigMulFuse>> = vec![None; n];
    let mut skip: Vec<bool> = vec![false; n];
    for (bi, block) in func.blocks.iter().enumerate() {
        let block_id = bi as BlockId;
        let entry_phis = leading_phis(func, block_id);
        let mut non_phi = Vec::with_capacity(block.insts.len());
        for &v in &block.insts {
            if !matches!(func.values[v as usize].inst, Inst::Phi(_)) {
                non_phi.push(v);
            }
        }
        for pair in non_phi.windows(2) {
            let c = pair[0];
            let b = pair[1];
            let int_src = match &func.values[c as usize].inst {
                Inst::Cast { value, to }
                    if matches!(to, Ty::BigInt)
                        && matches!(func.values[*value as usize].ty, Ty::Int) =>
                {
                    *value
                }
                _ => continue,
            };
            if uses.get(c as usize).copied().unwrap_or(0) != 1 {
                continue;
            }
            let (big, big_first) = match &func.values[b as usize].inst {
                Inst::Bin {
                    op: BinOp::Mul,
                    lhs,
                    rhs,
                } if *lhs == c || *rhs == c => {
                    if *lhs == c {
                        (*rhs, true)
                    } else {
                        (*lhs, false)
                    }
                }
                _ => continue,
            };
            if !matches!(func.values[big as usize].ty, Ty::BigInt)
                || !matches!(func.values[b as usize].ty, Ty::BigInt)
            {
                continue;
            }
            let defined_in_block_before = if entry_phis.contains(&big) {
                true
            } else {
                !matches!(func.values[big as usize].inst, Inst::Phi(_))
                    && func.values[big as usize].block == Some(block_id)
                    && block
                        .insts
                        .iter()
                        .position(|x| *x == b)
                        .is_some_and(|pos| block.insts[..pos].contains(&big))
            };
            let take_big =
                uses.get(big as usize).copied().unwrap_or(0) == 1 && defined_in_block_before;
            skip[c as usize] = true;
            fused_into[b as usize] = Some(BigMulFuse {
                int: int_src,
                big,
                big_first,
                take_big,
            });
        }
    }
    (fused_into, skip)
}

fn compile_function(func: &Function) -> CompiledFunction {
    let mut consts: Vec<PreConst> = Vec::new();
    let mut blocks: Vec<CompiledBlock> = Vec::with_capacity(func.blocks.len());
    let mut edges: Vec<PhiEdge> = Vec::new();
    let uses = value_use_counts(func);
    let (fused_bigmul, skip_op) = find_bigmul_int_fusions(func, &uses);
    for (bi, block) in func.blocks.iter().enumerate() {
        let mut ops = Vec::with_capacity(block.insts.len());
        for &v in &block.insts {
            let val = &func.values[v as usize];
            let dst = v;
            if matches!(val.inst, Inst::Phi(_)) {
                continue;
            }
            if skip_op.get(v as usize).copied().unwrap_or(false) {
                continue;
            }
            let op = match &val.inst {
                Inst::Const(c) => match c {
                    Const::Int(i) => FastOp::ConstInt { dst, value: *i },
                    Const::Bool(b) => FastOp::ConstBool { dst, value: *b },
                    Const::Float64(x) => FastOp::ConstFloat64 { dst, value: *x },
                    Const::Float32(x) => FastOp::ConstFloat32 { dst, value: *x },
                    other => {
                        let k = consts.len() as u32;
                        consts.push(match other {
                            Const::BigInt(s) => match parse_bigint(s) {
                                Ok(b) => PreConst::Value(Value::BigInt(b)),
                                Err(_) => PreConst::BadBigInt(s.clone()),
                            },
                            other => PreConst::Value(
                                Value::from_const(other)
                                    .expect("non-bigint constants are infallible"),
                            ),
                        });
                        FastOp::Const { dst, k }
                    }
                },
                Inst::Copy(src) => FastOp::Copy { dst, src: *src },
                Inst::Cast { value, to } => {
                    if matches!(to, Ty::BigInt)
                        && matches!(func.values[*value as usize].ty, Ty::Int)
                    {
                        FastOp::CastIntBig { dst, src: *value }
                    } else {
                        match compile_cast_kind(to) {
                            Some(kind) => FastOp::Cast {
                                dst,
                                src: *value,
                                to: kind,
                            },
                            None => FastOp::Slow { dst, vid: v },
                        }
                    }
                }
                Inst::Bin { op, lhs, rhs } => match fused_bigmul.get(v as usize).and_then(|f| *f) {
                    Some(f) => FastOp::BigMulInt {
                        dst,
                        big: f.big,
                        int: f.int,
                        big_first: f.big_first,
                        take_big: f.take_big,
                    },
                    None => compile_bin(func, dst, *op, *lhs, *rhs),
                },
                Inst::Un { op, value } => FastOp::Un {
                    dst,
                    op: *op,
                    src: *value,
                },
                Inst::Cmp { op, lhs, rhs } => compile_cmp(func, dst, *op, *lhs, *rhs),
                Inst::Free(u) => FastOp::Free { dst, src: *u },
                _ => FastOp::Slow { dst, vid: v },
            };
            ops.push(op);
        }
        let from = bi as BlockId;
        let term = match &block.term {
            Term::Br(target) => {
                let edge = edges.len() as u32;
                edges.push(build_edge(func, from, *target));
                FastTerm::Br {
                    target: *target,
                    edge,
                }
            }
            Term::CondBr {
                cond,
                then_block,
                else_block,
            } => {
                let then_edge = edges.len() as u32;
                edges.push(build_edge(func, from, *then_block));
                let else_edge = edges.len() as u32;
                edges.push(build_edge(func, from, *else_block));
                FastTerm::CondBr {
                    cond: *cond,
                    then_block: *then_block,
                    then_edge,
                    else_block: *else_block,
                    else_edge,
                }
            }
            Term::Return(v) => FastTerm::Return(*v),
            Term::Throw(v) => FastTerm::Throw(*v),
            Term::Unreachable => FastTerm::Unreachable,
        };
        blocks.push(CompiledBlock {
            entry_has_phis: !leading_phis(func, from).is_empty(),
            ops,
            term,
        });
    }
    mark_phi_moves(func, &mut edges);
    // The compact typed-slot executor is used only for verified functions
    // whose every value, parameter and return has a scalar machine type and
    // whose operations are all handled directly by that executor.  The module
    // verification result is applied in `CompiledModule::compile`.
    let mut typed = is_scalar_ty(&func.ret_ty)
        && func
            .params
            .iter()
            .all(|p| is_scalar_ty(&func.values[*p as usize].ty))
        && func.values.iter().all(|v| is_scalar_ty(&v.ty));
    if typed {
        'eligibility: for b in &blocks {
            if !matches!(
                b.term,
                FastTerm::Br { .. } | FastTerm::CondBr { .. } | FastTerm::Return(Some(_))
            ) {
                typed = false;
                break;
            }
            for op in &b.ops {
                if !op_supports_typed(op) {
                    typed = false;
                    break 'eligibility;
                }
                if let FastOp::Const { k, .. } = op {
                    if !matches!(consts[*k as usize], PreConst::Value(Value::BigInt(_))) {
                        typed = false;
                        break 'eligibility;
                    }
                }
            }
        }
    }
    let fused: Vec<Option<CompiledFusedExpr>> = func
        .values
        .iter()
        .map(|v| match &v.inst {
            Inst::FusedElementwise { expr, .. } => Some(CompiledFusedExpr::compile(expr)),
            _ => None,
        })
        .collect();
    CompiledFunction {
        consts,
        blocks,
        edges,
        fused,
        typed,
        tensor_entry: compile_tensor_entry(func),
        nslots: func.values.len(),
    }
}

impl CompiledModule {
    /// Pre-decode every function in `module` into a reusable execution plan.
    /// Compilation is pure: callers may keep the returned plan in an `Arc` and
    /// share it across repeated interpreter runs of the same module.
    pub fn compile(module: &Module) -> CompiledModule {
        // Typed eligibility is structural.  The typed executor dynamically
        // verifies value kinds at every statically-typed operation and restarts
        // on the reference executor before committing any observable state if
        // an unverified module violates its declared scalar types, so no
        // whole-module verification pass is needed at plan build time.
        CompiledModule {
            functions: module.funcs.iter().map(compile_function).collect(),
            entry: module.entry_func(),
        }
    }

    /// Index of the entry function selected when this module was compiled.
    pub fn entry_index(&self) -> Option<usize> {
        self.entry
    }
}

#[inline]
fn slot_ref(slots: &[Option<Value>], v: u32) -> Result<&Value> {
    if let Some(Some(x)) = slots.get(v as usize) {
        Ok(x)
    } else {
        Err(undefined_value(v))
    }
}

#[cold]
fn undefined_value(v: u32) -> UirError {
    UirError::runtime(format!("read of undefined value v{}", v))
}

fn apply_edge(edge: &PhiEdge, slots: &mut [Option<Value>], buf: &mut Vec<Value>) -> Result<()> {
    if edge.copies.is_empty() {
        return Ok(());
    }
    if edge.simultaneous {
        buf.clear();
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                match std::mem::replace(&mut slots[c.src as usize], None) {
                    Some(v) => buf.push(v),
                    None => return Err(undefined_value(c.src)),
                }
            } else {
                buf.push(slot_ref(slots, c.src)?.clone());
            }
        }
        for (i, c) in edge.copies.iter().enumerate() {
            slots[c.dst as usize] = Some(std::mem::replace(&mut buf[i], Value::None));
        }
        buf.clear();
    } else {
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                match std::mem::replace(&mut slots[c.src as usize], None) {
                    Some(v) => slots[c.dst as usize] = Some(v),
                    None => return Err(undefined_value(c.src)),
                }
            } else {
                let v = slot_ref(slots, c.src)?.clone();
                slots[c.dst as usize] = Some(v);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Compact typed-slot executor for verified scalar functions.
// ---------------------------------------------------------------------------

/// Scalar runtime value used by the typed-slot executor.  `BigInt` is the
/// largest variant (32 bytes), so a slot is roughly half the size of the
/// public 80-byte `Value` enum and carries no heap payload for machine scalars.
#[derive(Clone, Debug)]
enum TVal {
    Unset,
    Int(i64),
    Bool(bool),
    BigInt(BigInt),
    F64(f64),
    F32(f32),
}

#[inline]
fn tval_type_name(v: &TVal) -> &'static str {
    match v {
        TVal::Unset => "unset",
        TVal::Int(_) => "int",
        TVal::Bool(_) => "bool",
        TVal::BigInt(_) => "bigint",
        TVal::F64(_) => "float64",
        TVal::F32(_) => "float32",
    }
}

#[inline]
fn tslot_ref(slots: &[TVal], v: u32) -> Result<&TVal> {
    match slots.get(v as usize) {
        Some(TVal::Unset) | None => Err(undefined_value(v)),
        Some(x) => Ok(x),
    }
}

#[inline]
fn tslot_clone(slots: &[TVal], v: u32) -> Result<TVal> {
    Ok(tslot_ref(slots, v)?.clone())
}

#[inline]
fn tslot_take(slots: &mut [TVal], v: u32) -> Result<TVal> {
    match slots.get_mut(v as usize) {
        Some(s) if !matches!(s, TVal::Unset) => Ok(std::mem::replace(s, TVal::Unset)),
        _ => Err(undefined_value(v)),
    }
}

fn apply_edge_typed(edge: &PhiEdge, slots: &mut [TVal], buf: &mut Vec<TVal>) -> Result<()> {
    if edge.copies.is_empty() {
        return Ok(());
    }
    if edge.simultaneous {
        buf.clear();
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                buf.push(tslot_take(slots, c.src)?);
            } else {
                buf.push(tslot_ref(slots, c.src)?.clone());
            }
        }
        for (i, c) in edge.copies.iter().enumerate() {
            slots[c.dst as usize] = std::mem::replace(&mut buf[i], TVal::Unset);
        }
        buf.clear();
    } else {
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                let v = tslot_take(slots, c.src)?;
                slots[c.dst as usize] = v;
            } else {
                let v = tslot_ref(slots, c.src)?.clone();
                slots[c.dst as usize] = v;
            }
        }
    }
    Ok(())
}

fn tval_cast(v: &TVal, to: CastKind) -> Result<TVal> {
    Ok(match to {
        CastKind::Bool => TVal::Bool(match v {
            TVal::Bool(b) => *b,
            TVal::Int(i) => *i != 0,
            TVal::BigInt(b) => !b.is_zero(),
            TVal::F32(x) => *x != 0.0,
            TVal::F64(x) => *x != 0.0,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::Int => TVal::Int(match v {
            TVal::Bool(b) => *b as i64,
            TVal::Int(i) => *i,
            TVal::BigInt(b) => bigint_to_i64(b),
            TVal::F32(x) => *x as i64,
            TVal::F64(x) => *x as i64,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::BigInt => TVal::BigInt(match v {
            TVal::Bool(b) => BigInt::from(*b as i64),
            TVal::Int(i) => BigInt::from(*i),
            TVal::BigInt(b) => b.clone(),
            TVal::F32(x) => BigInt::from(*x as i64),
            TVal::F64(x) => BigInt::from(*x as i64),
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::Float64 => TVal::F64(match v {
            TVal::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            TVal::Int(i) => *i as f64,
            TVal::BigInt(b) => b.to_f64().unwrap_or(f64::NAN),
            TVal::F32(x) => *x as f64,
            TVal::F64(x) => *x,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::Float32 => TVal::F32(match v {
            TVal::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            TVal::Int(i) => *i as f32,
            TVal::BigInt(b) => b.to_f64().unwrap_or(f64::NAN) as f32,
            TVal::F32(x) => *x,
            TVal::F64(x) => *x as f32,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
    })
}

fn tval_un(op: UnOp, a: &TVal) -> Result<TVal> {
    match (op, a) {
        (UnOp::Neg, TVal::Int(x)) => Ok(TVal::Int(x.wrapping_neg())),
        (UnOp::Pos, TVal::Int(x)) => Ok(TVal::Int(*x)),
        (UnOp::Neg, TVal::F32(x)) => Ok(TVal::F32(-*x)),
        (UnOp::Pos, TVal::F32(x)) => Ok(TVal::F32(*x)),
        (UnOp::Neg, TVal::F64(x)) => Ok(TVal::F64(-*x)),
        (UnOp::Pos, TVal::F64(x)) => Ok(TVal::F64(*x)),
        (UnOp::Not, TVal::Bool(b)) => Ok(TVal::Bool(!*b)),
        (UnOp::Invert, TVal::Int(x)) => Ok(TVal::Int(!*x)),
        (UnOp::Neg, TVal::BigInt(b)) => Ok(TVal::BigInt(-b)),
        (UnOp::Pos, TVal::BigInt(b)) => Ok(TVal::BigInt(b.clone())),
        (UnOp::Invert, TVal::BigInt(b)) => {
            let neg = -b;
            Ok(TVal::BigInt(neg - 1))
        }
        (op, v) => Err(UirError::runtime(format!(
            "unary '{}' not defined for {}",
            op.name(),
            tval_type_name(v)
        ))),
    }
}

#[inline]
fn tval_eq(a: &TVal, b: &TVal) -> bool {
    match (a, b) {
        (TVal::Bool(x), TVal::Bool(y)) => x == y,
        (TVal::Int(x), TVal::Int(y)) => x == y,
        (TVal::BigInt(x), TVal::BigInt(y)) => x == y,
        (TVal::F32(x), TVal::F32(y)) => x == y,
        (TVal::F64(x), TVal::F64(y)) => x == y,
        (TVal::F32(x), TVal::F64(y)) => (*x as f64) == *y,
        (TVal::F64(x), TVal::F32(y)) => *x == (*y as f64),
        _ => false,
    }
}

fn tval_cmp(op: CmpOp, a: &TVal, b: &TVal) -> Result<bool> {
    if matches!(op, CmpOp::Eq | CmpOp::NotEq) {
        let eq = tval_eq(a, b);
        return Ok(if op == CmpOp::Eq { eq } else { !eq });
    }
    let ord = match (a, b) {
        (TVal::Int(x), TVal::Int(y)) => x.partial_cmp(y),
        (TVal::BigInt(x), TVal::BigInt(y)) => x.partial_cmp(y),
        (TVal::F32(x), TVal::F32(y)) => x.partial_cmp(y),
        (TVal::F64(x), TVal::F64(y)) => x.partial_cmp(y),
        (TVal::Bool(x), TVal::Bool(y)) => x.partial_cmp(y),
        (x, y) => {
            return Err(UirError::runtime(format!(
                "ordered comparison not defined for {} and {}",
                tval_type_name(x),
                tval_type_name(y)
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

#[inline]
fn tval_to_value(v: TVal) -> Result<Value> {
    Ok(match v {
        TVal::Int(i) => Value::Int(i),
        TVal::Bool(b) => Value::Bool(b),
        TVal::BigInt(b) => Value::BigInt(b),
        TVal::F64(x) => Value::Float64(x),
        TVal::F32(x) => Value::Float32(x),
        TVal::Unset => return Err(UirError::runtime("typed return value is uninitialized")),
    })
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
    compiled: Arc<CompiledModule>,
}

impl<'a> Interpreter<'a> {
    pub fn new(module: &'a Module) -> Interpreter<'a> {
        let compiled = Arc::new(CompiledModule::compile(module));
        Interpreter::with_compiled(module, compiled)
    }

    /// Build an interpreter that reuses a previously compiled plan.
    pub fn with_compiled(module: &'a Module, compiled: Arc<CompiledModule>) -> Interpreter<'a> {
        Interpreter {
            module,
            max_depth: 10_000,
            steps: 0,
            output: String::new(),
            echo: false,
            tensors_allocated: 0,
            tensors_freed: 0,
            host_calls: HashMap::new(),
            compiled,
        }
    }

    pub fn run_entry(&mut self, args: &[Value]) -> Result<Value> {
        let idx = self.entry_index()?;
        self.call_index(idx, args)
    }

    /// Entry-point execution that takes ownership of `args`, moving them into
    /// parameter slots instead of cloning (saves a Tensor struct clone and
    /// shape/strides `Vec` allocations per tensor argument on the AIG path).
    pub fn run_entry_owned(&mut self, args: Vec<Value>) -> Result<Value> {
        let idx = self.entry_index()?;
        self.call_depth(idx, args, 0)
    }

    /// Entry-point execution for tensor arguments.
    ///
    /// When the module's entry function is a single-block tensor pipeline
    /// (the shape produced by lowering an AIG graph), inputs are borrowed
    /// directly from `args` for the whole call, produced tensors move into
    /// the result, and slot storage is reused from a thread-local scratch
    /// vector.  Step and tensor-allocation counters match
    /// [`Interpreter::run_entry_owned`] exactly.  Other entry functions fall
    /// back to the general interpreter after cloning the inputs into values,
    /// so this is a drop-in optimization for callers that already have
    /// `Tensor`s.
    pub fn run_entry_tensors(&mut self, args: &[Tensor]) -> Result<Value> {
        let idx = self.entry_index()?;
        let func = &self.module.funcs[idx];
        if args.len() != func.params.len() {
            return Err(UirError::runtime(format!(
                "function '{}' expects {} argument(s), got {}",
                func.name,
                func.params.len(),
                args.len()
            )));
        }
        let Some(compiled_func) = self.compiled.functions.get(idx) else {
            let vals: Vec<Value> = args.iter().cloned().map(Value::Tensor).collect();
            return self.call_depth(idx, vals, 0);
        };
        let Some(plan) = compiled_func.tensor_entry.as_ref() else {
            let vals: Vec<Value> = args.iter().cloned().map(Value::Tensor).collect();
            return self.call_depth(idx, vals, 0);
        };
        let mut slots = TENSOR_ENTRY_SLOTS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        let mut counters = TensorPlanCounters::default();
        let result = run_tensor_plan(
            plan,
            func,
            &compiled_func.fused,
            args,
            &mut slots,
            &mut counters,
        );
        self.steps += counters.steps;
        self.tensors_allocated += counters.allocated;
        // Drop all scratch entries (including intermediate owned tensors)
        // before returning the empty-capacity vector to the thread-local slot.
        slots.clear();
        TENSOR_ENTRY_SLOTS.with(|cell| *cell.borrow_mut() = slots);
        result
    }

    #[inline]
    fn entry_index(&self) -> Result<usize> {
        self.compiled
            .entry
            .or_else(|| self.module.entry_func())
            .ok_or_else(|| UirError::runtime("module has no entry function"))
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
        self.call_depth(idx, args.to_vec(), 0)
    }

    fn call_depth(&mut self, idx: usize, args: Vec<Value>, depth: usize) -> Result<Value> {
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
        let compiled = Arc::clone(&self.compiled);
        let plan = &compiled.functions[idx];
        if plan
            .blocks
            .first()
            .map(|b| b.entry_has_phis)
            .unwrap_or(false)
        {
            return Err(UirError::runtime("missing phi incoming value"));
        }
        if plan.typed {
            if let Some(outcome) = self.run_typed(func, plan, &args) {
                return outcome;
            }
            // Argument types did not match the verified scalar signature; fall
            // through to the fully dynamic executor for reference semantics.
        }
        let mut slots: Vec<Option<Value>> = vec![None; func.values.len()];
        for (p, a) in func.params.iter().zip(args.into_iter()) {
            slots[*p as usize] = Some(a);
        }
        let mut block: usize = 0;
        let mut phi_buf: Vec<Value> = Vec::new();
        loop {
            self.steps += 1;
            let pb = &plan.blocks[block];
            for op in &pb.ops {
                match *op {
                    FastOp::Const { dst, k } => {
                        let v = match &plan.consts[k as usize] {
                            PreConst::Value(v) => v.clone(),
                            PreConst::BadBigInt(s) => Value::BigInt(parse_bigint(s)?),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::ConstInt { dst, value } => {
                        slots[dst as usize] = Some(Value::Int(value));
                    }
                    FastOp::ConstBool { dst, value } => {
                        slots[dst as usize] = Some(Value::Bool(value));
                    }
                    FastOp::ConstFloat64 { dst, value } => {
                        slots[dst as usize] = Some(Value::Float64(value));
                    }
                    FastOp::ConstFloat32 { dst, value } => {
                        slots[dst as usize] = Some(Value::Float32(value));
                    }
                    FastOp::Copy { dst, src } => {
                        let v = slot_ref(&slots, src)?.clone();
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Cast { dst, src, to } => {
                        let v = {
                            let s = slot_ref(&slots, src)?;
                            cast_ref(s, to)?
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::CastIntBig { dst, src } => {
                        let v = match slots.get(src as usize).and_then(|s| s.as_ref()) {
                            Some(Value::Int(i)) => Value::BigInt(BigInt::from(*i)),
                            Some(other) => cast_ref(other, CastKind::BigInt)?,
                            None => return Err(undefined_value(src)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Bin { dst, op, lhs, rhs } => {
                        let v = {
                            let a = slot_ref(&slots, lhs)?;
                            let b = slot_ref(&slots, rhs)?;
                            eval_bin_ref(op, a, b)?
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinInt { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Int(x)), Some(Value::Int(y))) => {
                                Value::Int(eval_int_bin(op, *x, *y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinFloat64 { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float64(x)), Some(Value::Float64(y))) => {
                                Value::Float64(eval_float_pair(op, *x, *y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinFloat32 { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float32(x)), Some(Value::Float32(y))) => {
                                Value::Float32(eval_float32_bin(op, *x, *y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinBig { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::BigInt(x)), Some(Value::BigInt(y))) => {
                                Value::BigInt(eval_bigint_bin_ref(op, x, y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BigMulInt {
                        dst,
                        big,
                        int,
                        big_first,
                        take_big,
                    } => {
                        let small = match slots.get(int as usize).and_then(|s| s.as_ref()) {
                            Some(Value::Int(i)) => *i,
                            Some(other) => {
                                // Preserve the reference error/fallback semantics for
                                // unverified modules where the source is not an Int.
                                let casted = cast_ref(other, CastKind::BigInt)?;
                                let big_val = slot_ref(&slots, big)?;
                                let v = if big_first {
                                    eval_bin_ref(BinOp::Mul, big_val, &casted)?
                                } else {
                                    eval_bin_ref(BinOp::Mul, &casted, big_val)?
                                };
                                slots[dst as usize] = Some(v);
                                continue;
                            }
                            None => return Err(undefined_value(int)),
                        };
                        let v = if take_big {
                            match slots.get_mut(big as usize).and_then(|s| s.take()) {
                                Some(Value::BigInt(mut b)) => {
                                    // In-place scalar multiply reuses the
                                    // accumulator's digit allocation instead of
                                    // allocating a fresh BigInt every step.
                                    b *= small;
                                    Value::BigInt(b)
                                }
                                Some(other) => {
                                    slots[big as usize] = Some(other);
                                    let casted = Value::BigInt(BigInt::from(small));
                                    let big_val = slot_ref(&slots, big)?;
                                    let v = if big_first {
                                        eval_bin_ref(BinOp::Mul, big_val, &casted)?
                                    } else {
                                        eval_bin_ref(BinOp::Mul, &casted, big_val)?
                                    };
                                    slots[dst as usize] = Some(v);
                                    continue;
                                }
                                None => return Err(undefined_value(big)),
                            }
                        } else {
                            match slots.get(big as usize).and_then(|s| s.as_ref()) {
                                Some(Value::BigInt(b)) => {
                                    let mut owned = b.clone();
                                    owned *= small;
                                    Value::BigInt(owned)
                                }
                                Some(other) => {
                                    let casted = Value::BigInt(BigInt::from(small));
                                    let v = if big_first {
                                        eval_bin_ref(BinOp::Mul, other, &casted)?
                                    } else {
                                        eval_bin_ref(BinOp::Mul, &casted, other)?
                                    };
                                    slots[dst as usize] = Some(v);
                                    continue;
                                }
                                None => return Err(undefined_value(big)),
                            }
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Un { dst, op, src } => {
                        let v = {
                            let a = slot_ref(&slots, src)?;
                            eval_un_ref(op, a)?
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Cmp { dst, op, lhs, rhs } => {
                        let r = {
                            let a = slot_ref(&slots, lhs)?;
                            let b = slot_ref(&slots, rhs)?;
                            eval_value_cmp(op, a, b)?
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpInt { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Int(x)), Some(Value::Int(y))) => eval_int_cmp(op, *x, *y),
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpFloat64 { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float64(x)), Some(Value::Float64(y))) => {
                                eval_float64_cmp(op, *x, *y)
                            }
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpFloat32 { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float32(x)), Some(Value::Float32(y))) => {
                                eval_float32_cmp(op, *x, *y)
                            }
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpBig { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::BigInt(x)), Some(Value::BigInt(y))) => {
                                eval_bigint_cmp(op, x, y)
                            }
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::Free { dst, src } => {
                        if let Some(Value::Tensor(_)) =
                            slots.get(src as usize).and_then(|x| x.as_ref())
                        {
                            self.tensors_freed += 1;
                        }
                        slots[src as usize] = None;
                        slots[dst as usize] = Some(Value::None);
                    }
                    FastOp::Slow { dst, vid } => {
                        let inst = &func.values[vid as usize].inst;
                        let compiled_fused =
                            plan.fused.get(vid as usize).and_then(|plan| plan.as_ref());
                        let out =
                            self.exec_inst(func, &mut slots, inst, depth, vid, compiled_fused)?;
                        slots[dst as usize] = Some(out);
                    }
                }
            }
            match pb.term {
                FastTerm::Br { target, edge } => {
                    apply_edge(&plan.edges[edge as usize], &mut slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::CondBr {
                    cond,
                    then_block,
                    then_edge,
                    else_block,
                    else_edge,
                } => {
                    let c = slot_ref(&slots, cond)?.as_bool()?;
                    let (target, edge) = if c {
                        (then_block, then_edge)
                    } else {
                        (else_block, else_edge)
                    };
                    apply_edge(&plan.edges[edge as usize], &mut slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::Return(opt) => {
                    return match opt {
                        Some(v) => match slots.get_mut(v as usize).and_then(|s| s.take()) {
                            Some(val) => Ok(val),
                            None => Err(undefined_value(v)),
                        },
                        None => Ok(Value::None),
                    };
                }
                FastTerm::Throw(v) => {
                    let val = slot_ref(&slots, v)?;
                    return Err(UirError::runtime(format!(
                        "uncaught exception: {}",
                        val.display_str()
                    )));
                }
                FastTerm::Unreachable => {
                    return Err(UirError::runtime(format!(
                        "reached unreachable terminator in bb{}",
                        block
                    )))
                }
            }
        }
    }

    /// Execute a verified scalar function on compact typed slots.  Returns
    /// `None` only when the supplied runtime argument types do not match the
    /// verified signature, in which case the caller falls back to the dynamic
    /// executor before touching `steps` or any observable state.
    fn run_typed(
        &mut self,
        func: &Function,
        plan: &CompiledFunction,
        args: &[Value],
    ) -> Option<Result<Value>> {
        let mut slots = vec![TVal::Unset; plan.nslots];
        for (p, a) in func.params.iter().zip(args.iter()) {
            let tv = match (&func.values[*p as usize].ty, a) {
                (Ty::Int, Value::Int(i)) => TVal::Int(*i),
                (Ty::Bool, Value::Bool(b)) => TVal::Bool(*b),
                (Ty::BigInt, Value::BigInt(b)) => TVal::BigInt(b.clone()),
                (Ty::Float64, Value::Float64(x)) => TVal::F64(*x),
                (Ty::Float32, Value::Float32(x)) => TVal::F32(*x),
                _ => return None,
            };
            slots[*p as usize] = tv;
        }
        let saved_steps = self.steps;
        match self.run_typed_core(plan, &mut slots) {
            Ok(Some(v)) => Some(Ok(v)),
            Ok(None) => {
                // Typed functions are side-effect-free scalar code, so a
                // kind-mismatch fallback replays cleanly on the reference
                // executor with the original step count.
                self.steps = saved_steps;
                None
            }
            Err(e) => Some(Err(e)),
        }
    }

    /// Returns `Ok(None)` when a runtime value kind does not match the
    /// statically-specialized operation, signalling a clean replay on the
    /// fully dynamic reference executor.
    fn run_typed_core(
        &mut self,
        plan: &CompiledFunction,
        slots: &mut [TVal],
    ) -> Result<Option<Value>> {
        let mut block: usize = 0;
        let mut phi_buf: Vec<TVal> = Vec::new();
        loop {
            self.steps += 1;
            let pb = &plan.blocks[block];
            for op in &pb.ops {
                match *op {
                    FastOp::Const { dst, k } => {
                        let v = match &plan.consts[k as usize] {
                            PreConst::Value(Value::BigInt(b)) => TVal::BigInt(b.clone()),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::ConstInt { dst, value } => slots[dst as usize] = TVal::Int(value),
                    FastOp::ConstBool { dst, value } => slots[dst as usize] = TVal::Bool(value),
                    FastOp::ConstFloat64 { dst, value } => slots[dst as usize] = TVal::F64(value),
                    FastOp::ConstFloat32 { dst, value } => slots[dst as usize] = TVal::F32(value),
                    FastOp::Copy { dst, src } => {
                        slots[dst as usize] = tslot_clone(slots, src)?;
                    }
                    FastOp::Cast { dst, src, to } => {
                        let v = {
                            let s = tslot_ref(slots, src)?;
                            tval_cast(s, to)?
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::CastIntBig { dst, src } => {
                        let v = match tslot_ref(slots, src)? {
                            TVal::Int(i) => TVal::BigInt(BigInt::from(*i)),
                            other => tval_cast(other, CastKind::BigInt)?,
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinInt { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::Int(x), TVal::Int(y)) => TVal::Int(eval_int_bin(op, *x, *y)?),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinFloat64 { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F64(x), TVal::F64(y)) => TVal::F64(eval_float_pair(op, *x, *y)?),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinFloat32 { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F32(x), TVal::F32(y)) => {
                                TVal::F32(eval_float32_bin(op, *x, *y)?)
                            }
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinBig { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::BigInt(x), TVal::BigInt(y)) => {
                                TVal::BigInt(eval_bigint_bin_ref(op, x, y)?)
                            }
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BigMulInt {
                        dst,
                        big,
                        int,
                        big_first: _,
                        take_big,
                    } => {
                        let small = match tslot_ref(slots, int)? {
                            TVal::Int(i) => *i,
                            _ => return Ok(None),
                        };
                        let mut b = if take_big {
                            match tslot_take(slots, big)? {
                                TVal::BigInt(b) => b,
                                _ => return Ok(None),
                            }
                        } else {
                            match tslot_ref(slots, big)? {
                                TVal::BigInt(b) => b.clone(),
                                _ => return Ok(None),
                            }
                        };
                        b *= small;
                        slots[dst as usize] = TVal::BigInt(b);
                    }
                    FastOp::Un { dst, op, src } => {
                        let v = {
                            let a = tslot_ref(slots, src)?;
                            tval_un(op, a)?
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::CmpInt { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::Int(x), TVal::Int(y)) => eval_int_cmp(op, *x, *y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::CmpFloat64 { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F64(x), TVal::F64(y)) => eval_float64_cmp(op, *x, *y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::CmpFloat32 { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F32(x), TVal::F32(y)) => eval_float32_cmp(op, *x, *y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::CmpBig { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::BigInt(x), TVal::BigInt(y)) => eval_bigint_cmp(op, x, y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::Cmp { dst, op, lhs, rhs } => {
                        let r = {
                            let a = tslot_ref(slots, lhs)?;
                            let b = tslot_ref(slots, rhs)?;
                            tval_cmp(op, a, b)?
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::Bin { .. } | FastOp::Free { .. } | FastOp::Slow { .. } => {
                        return Ok(None);
                    }
                }
            }
            match pb.term {
                FastTerm::Br { target, edge } => {
                    apply_edge_typed(&plan.edges[edge as usize], slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::CondBr {
                    cond,
                    then_block,
                    then_edge,
                    else_block,
                    else_edge,
                } => {
                    let c = match tslot_ref(slots, cond)? {
                        TVal::Bool(b) => *b,
                        other => {
                            return Err(UirError::runtime(format!(
                                "expected bool value, got {}",
                                tval_type_name(other)
                            )))
                        }
                    };
                    let (target, edge) = if c {
                        (then_block, then_edge)
                    } else {
                        (else_block, else_edge)
                    };
                    apply_edge_typed(&plan.edges[edge as usize], slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::Return(opt) => {
                    let out = match opt {
                        Some(v) => tval_to_value(tslot_take(slots, v)?)?,
                        None => Value::None,
                    };
                    return Ok(Some(out));
                }
                FastTerm::Throw(v) => {
                    let val = tslot_ref(slots, v)?;
                    return Err(UirError::runtime(format!(
                        "uncaught exception: {}",
                        tval_type_name(val)
                    )));
                }
                FastTerm::Unreachable => {
                    return Err(UirError::runtime(format!(
                        "reached unreachable terminator in bb{}",
                        block
                    )))
                }
            }
        }
    }

    fn alloc_tensor(&mut self, t: Tensor) -> Value {
        self.tensors_allocated += 1;
        Value::Tensor(t)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_inst(
        &mut self,
        func: &Function,
        env: &mut [Option<Value>],
        inst: &Inst,
        depth: usize,
        cur: ValueId,
        compiled_fused: Option<&CompiledFusedExpr>,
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
                    Some(idx) => self.call_depth(idx, vals, depth + 1),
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
                        Some(idx) => self.call_depth(idx, vals, depth + 1),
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
                // no Value clones, no Tensor struct (shape/strides Vec) clones
                // and no per-instruction operand-vector allocation for the
                // common one/two/three-operand shapes.
                let (out_shape, out_dtype) = match &func.values[cur as usize].ty {
                    Ty::Tensor(tt) => (&tt.shape[..], tt.dtype),
                    other => {
                        return Err(UirError::runtime(format!(
                            "tensor instruction declared non-tensor type {}",
                            other
                        )))
                    }
                };
                let t = match other {
                    Inst::TensorUnary { value, .. }
                    | Inst::TensorScalar { value, .. }
                    | Inst::Clamp { value, .. }
                    | Inst::Reshape { value, .. }
                    | Inst::Transpose { value, .. }
                    | Inst::Permute { value, .. }
                    | Inst::Flatten { value, .. }
                    | Inst::Broadcast { value, .. }
                    | Inst::Reduce { value, .. }
                    | Inst::Softmax { value, .. }
                    | Inst::LogSoftmax { value, .. } => {
                        let a = get_env(env, *value)?.as_tensor()?;
                        execute_tensor_inst(other, &[a], out_shape, out_dtype)?
                    }
                    Inst::TensorBin { lhs, rhs, .. } | Inst::MatMul { lhs, rhs } => {
                        let a = get_env(env, *lhs)?.as_tensor()?;
                        let b = get_env(env, *rhs)?.as_tensor()?;
                        execute_tensor_inst(other, &[a, b], out_shape, out_dtype)?
                    }
                    Inst::MatMulBias { lhs, rhs, bias } => {
                        let a = get_env(env, *lhs)?.as_tensor()?;
                        let b = get_env(env, *rhs)?.as_tensor()?;
                        let c = get_env(env, *bias)?.as_tensor()?;
                        execute_tensor_inst(other, &[a, b, c], out_shape, out_dtype)?
                    }
                    Inst::Embedding { weight, indices } => {
                        let a = get_env(env, *weight)?.as_tensor()?;
                        let b = get_env(env, *indices)?.as_tensor()?;
                        execute_tensor_inst(other, &[a, b], out_shape, out_dtype)?
                    }
                    Inst::LayerNorm {
                        value,
                        weight,
                        bias,
                        ..
                    } => {
                        let a = get_env(env, *value)?.as_tensor()?;
                        match (weight, bias) {
                            (Some(w), Some(b)) => {
                                let wt = get_env(env, *w)?.as_tensor()?;
                                let bt = get_env(env, *b)?.as_tensor()?;
                                execute_tensor_inst(other, &[a, wt, bt], out_shape, out_dtype)?
                            }
                            (Some(w), None) => {
                                let wt = get_env(env, *w)?.as_tensor()?;
                                execute_tensor_inst(other, &[a, wt], out_shape, out_dtype)?
                            }
                            (None, Some(b)) => {
                                let bt = get_env(env, *b)?.as_tensor()?;
                                execute_tensor_inst(other, &[a, bt], out_shape, out_dtype)?
                            }
                            (None, None) => execute_tensor_inst(other, &[a], out_shape, out_dtype)?,
                        }
                    }
                    Inst::RmsNorm { value, weight, .. } => {
                        let a = get_env(env, *value)?.as_tensor()?;
                        if let Some(w) = weight {
                            let wt = get_env(env, *w)?.as_tensor()?;
                            execute_tensor_inst(other, &[a, wt], out_shape, out_dtype)?
                        } else {
                            execute_tensor_inst(other, &[a], out_shape, out_dtype)?
                        }
                    }
                    Inst::FusedElementwise { inputs, .. } => {
                        // The common arities fit a stack array, avoiding a heap
                        // allocation for the operand slice on every fused op.
                        macro_rules! eval_fused_slice {
                            ($tensors:expr) => {{
                                let tensors: &[&Tensor] = $tensors;
                                match compiled_fused {
                                    Some(compiled) => eval_fused_compiled_refs(
                                        compiled, tensors, out_shape, out_dtype,
                                    )?,
                                    None => {
                                        execute_tensor_inst(other, tensors, out_shape, out_dtype)?
                                    }
                                }
                            }};
                        }
                        if inputs.is_empty() {
                            eval_fused_slice!(&[])
                        } else if inputs.len() <= 4 {
                            let first = get_env(env, inputs[0])?.as_tensor()?;
                            let mut arr: [&Tensor; 4] = [first; 4];
                            for (k, i) in inputs.iter().enumerate().skip(1) {
                                arr[k] = get_env(env, *i)?.as_tensor()?;
                            }
                            eval_fused_slice!(&arr[..inputs.len()])
                        } else {
                            let mut tensors: Vec<&Tensor> = Vec::with_capacity(inputs.len());
                            for i in inputs {
                                tensors.push(get_env(env, *i)?.as_tensor()?);
                            }
                            eval_fused_slice!(&tensors)
                        }
                    }
                    Inst::Concat { inputs, .. } => {
                        let mut tensors: Vec<&Tensor> = Vec::with_capacity(inputs.len());
                        for i in inputs {
                            tensors.push(get_env(env, *i)?.as_tensor()?);
                        }
                        execute_tensor_inst(other, &tensors, out_shape, out_dtype)?
                    }
                    _ => {
                        let uses = other.uses();
                        let mut tensors: Vec<&Tensor> = Vec::with_capacity(uses.len());
                        for u in uses {
                            tensors.push(get_env(env, u)?.as_tensor()?);
                        }
                        execute_tensor_inst(other, &tensors, out_shape, out_dtype)?
                    }
                };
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
            | Inst::MatMulBias { .. }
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
    cast_ref_ty(&v, to)
}

fn cast_ref(v: &Value, to: CastKind) -> Result<Value> {
    let ty = match to {
        CastKind::Bool => Ty::Bool,
        CastKind::Int => Ty::Int,
        CastKind::BigInt => Ty::BigInt,
        CastKind::Float32 => Ty::Float32,
        CastKind::Float64 => Ty::Float64,
    };
    cast_ref_ty(v, &ty)
}

fn cast_ref_ty(v: &Value, to: &Ty) -> Result<Value> {
    if matches!(v, Value::BigInt(_)) || matches!(to, Ty::BigInt) {
        return cast_bigint_ref(v, to);
    }
    let c = match v {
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
    let from = match v {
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

fn cast_bigint_ref(v: &Value, to: &Ty) -> Result<Value> {
    match to {
        Ty::BigInt => {
            let b = match v {
                Value::BigInt(b) => b.clone(),
                Value::Bool(b) => BigInt::from(*b as i64),
                Value::Int(i) => BigInt::from(*i),
                Value::Float32(x) => BigInt::from(*x as i64),
                Value::Float64(x) => BigInt::from(*x as i64),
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
            Value::BigInt(b) => bigint_to_i64(b),
            Value::Int(i) => *i,
            Value::Bool(b) => *b as i64,
            Value::Float32(x) => *x as i64,
            Value::Float64(x) => *x as i64,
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
    eval_bin_ref(op, &a, &b)
}

/// Binary operation on borrowed operands: the hot path of the interpreter
/// never clones operands just to feed an arithmetic operator.
fn eval_int_bin(op: BinOp, x: i64, y: i64) -> Result<i64> {
    Ok(match op {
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
    })
}

fn eval_float32_bin(op: BinOp, x: f32, y: f32) -> Result<f32> {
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
        _ => eval_float_pair(op, x as f64, y as f64)? as f32,
    })
}

fn eval_bin_ref(op: BinOp, a: &Value, b: &Value) -> Result<Value> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(Value::Int(eval_int_bin(op, *x, *y)?)),
        (Value::Float64(x), Value::Float64(y)) => Ok(Value::Float64(eval_float_pair(op, *x, *y)?)),
        (Value::Float32(x), Value::Float32(y)) => Ok(Value::Float32(eval_float32_bin(op, *x, *y)?)),
        (Value::Str(x), Value::Str(y)) if op == BinOp::Add => {
            let mut s = String::with_capacity(x.len() + y.len());
            s.push_str(x);
            s.push_str(y);
            Ok(Value::Str(s))
        }
        (Value::List(x), Value::List(y)) if op == BinOp::Add => {
            let mut out = x.borrow().clone();
            out.extend(y.borrow().iter().cloned());
            Ok(Value::List(Rc::new(RefCell::new(out))))
        }
        (Value::Tuple(x), Value::Tuple(y)) if op == BinOp::Add => {
            let mut out = x.clone();
            out.extend(y.iter().cloned());
            Ok(Value::Tuple(out))
        }
        (Value::BigInt(x), Value::BigInt(y)) => eval_bigint_bin_ref(op, x, y).map(Value::BigInt),
        _ => Err(UirError::runtime(format!(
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
    eval_bigint_bin_ref(op, &x, &y)
}

fn eval_bigint_bin_ref(op: BinOp, x: &BigInt, y: &BigInt) -> Result<BigInt> {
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
            floor_div_big_ref(x, y)
        }
        BinOp::Mod => {
            if y.is_zero() {
                return Err(UirError::runtime("bigint modulo by zero"));
            }
            let q = floor_div_big_ref(x, y);
            let rem = x - &q * y;
            rem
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

fn floor_div_big_ref(x: &BigInt, y: &BigInt) -> BigInt {
    let q = x / y;
    let r = x % y;
    if !r.is_zero() && (r.is_negative() != y.is_negative()) {
        q - 1
    } else {
        q
    }
}

fn eval_value_un(op: UnOp, a: Value) -> Result<Value> {
    eval_un_ref(op, &a)
}

fn eval_un_ref(op: UnOp, a: &Value) -> Result<Value> {
    match (op, a) {
        (UnOp::Neg, Value::Int(x)) => Ok(Value::Int(x.wrapping_neg())),
        (UnOp::Pos, Value::Int(x)) => Ok(Value::Int(*x)),
        (UnOp::Neg, Value::Float32(x)) => Ok(Value::Float32(-*x)),
        (UnOp::Pos, Value::Float32(x)) => Ok(Value::Float32(*x)),
        (UnOp::Neg, Value::Float64(x)) => Ok(Value::Float64(-*x)),
        (UnOp::Pos, Value::Float64(x)) => Ok(Value::Float64(*x)),
        (UnOp::Not, Value::Bool(b)) => Ok(Value::Bool(!*b)),
        (UnOp::Invert, Value::Int(x)) => Ok(Value::Int(!*x)),
        (UnOp::Neg, Value::BigInt(b)) => Ok(Value::BigInt(-b)),
        (UnOp::Pos, Value::BigInt(b)) => Ok(Value::BigInt(b.clone())),
        (UnOp::Invert, Value::BigInt(b)) => {
            let neg = -b;
            Ok(Value::BigInt(neg - 1))
        }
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

fn eval_int_cmp(op: CmpOp, x: i64, y: i64) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

fn eval_float64_cmp(op: CmpOp, x: f64, y: f64) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

fn eval_float32_cmp(op: CmpOp, x: f32, y: f32) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

fn eval_bigint_cmp(op: CmpOp, x: &BigInt, y: &BigInt) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

/// Convenience: constant-fold helper for tests.
pub fn const_value(c: &Const) -> Result<Value> {
    Value::from_const(c)
}

#[cfg(test)]
mod plan_move_tests {
    use super::*;

    fn factorial_like() -> Module {
        let mut m = Module::new("move_factorial");
        let mut f = Function::new("main", &[], Ty::BigInt);
        let n = f.emit(0, Inst::Const(Const::Int(6)), Ty::Int);
        let one_i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let one_b = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: one_i,
                rhs: n,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let acc_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
        let i_big = f.emit(
            loop_b,
            Inst::Cast {
                value: i_phi,
                to: Ty::BigInt,
            },
            Ty::BigInt,
        );
        let next_acc = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Mul,
                lhs: acc_phi,
                rhs: i_big,
            },
            Ty::BigInt,
        );
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one_i,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: n,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
        f.values[acc_phi as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::BigInt);
        f.values[res as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        m
    }

    #[test]
    fn loop_carried_bigint_phi_copies_move_dead_sources() {
        let m = factorial_like();
        let plan = CompiledModule::compile(&m);
        let cf = &plan.functions[0];
        assert!(cf.typed, "pure scalar factorial plan uses typed executor");
        // Cast+multiply fusion removes the per-iteration temporary BigInt and
        // reuses the dead accumulator buffer in place.
        assert_eq!(cf.blocks[1].ops.len(), 3);
        assert!(cf.blocks[1]
            .ops
            .iter()
            .any(|op| matches!(op, FastOp::BigMulInt { take_big: true, .. })));
        assert!(!cf.blocks[1]
            .ops
            .iter()
            .any(|op| matches!(op, FastOp::CastIntBig { .. })));
        // Loop block has back-edge and exit-edge; find edges from block 1.
        let back = cf
            .edges
            .iter()
            .find(|e| e.from == 1 && e.to == 1)
            .expect("back edge");
        assert_eq!(back.copies.len(), 2);
        // next_i and next_acc are dead after the back edge => moved.
        assert!(back.copies.iter().all(|c| c.move_src));
        let exit = cf
            .edges
            .iter()
            .find(|e| e.from == 1 && e.to == 2)
            .expect("exit edge");
        assert_eq!(exit.copies.len(), 1);
        assert!(exit.copies[0].move_src);
        // Entry -> loop copies i from `one_i`, which is still read inside the
        // loop body, so that copy must clone; `one_b` is only needed on the
        // entry->exit edge taken on the other control path, so it moves.
        let entry = cf
            .edges
            .iter()
            .find(|e| e.from == 0 && e.to == 1)
            .expect("entry edge");
        assert_eq!(entry.copies.len(), 2);
        let i_copy = entry.copies.iter().find(|c| c.dst == 4).unwrap();
        assert!(!i_copy.move_src, "one_i is live in loop => clone");
        let acc_copy = entry.copies.iter().find(|c| c.dst == 5).unwrap();
        assert!(acc_copy.move_src, "one_b is dead after edge => move");
    }

    #[test]
    fn bigmul_fusion_keeps_live_accumulator_and_is_correct() {
        // Same loop as factorial_like, plus an extra read of the accumulator
        // after the multiply: fusion must still happen but must clone the
        // accumulator rather than take it.
        let mut m = Module::new("move_factorial_live_acc");
        let mut f = Function::new("main", &[], Ty::BigInt);
        let n = f.emit(0, Inst::Const(Const::Int(6)), Ty::Int);
        let one_i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let one_b = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: one_i,
                rhs: n,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let acc_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
        let i_big = f.emit(
            loop_b,
            Inst::Cast {
                value: i_phi,
                to: Ty::BigInt,
            },
            Ty::BigInt,
        );
        let next_acc = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Mul,
                lhs: acc_phi,
                rhs: i_big,
            },
            Ty::BigInt,
        );
        let _live = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: acc_phi,
                rhs: acc_phi,
            },
            Ty::BigInt,
        );
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one_i,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: n,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
        f.values[acc_phi as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::BigInt);
        f.values[res as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        let cf = &plan.functions[0];
        assert!(cf.blocks[1].ops.iter().any(|op| matches!(
            op,
            FastOp::BigMulInt {
                take_big: false,
                ..
            }
        )));
        let mut interp = Interpreter::new(&m);
        let out = interp.run_entry(&[]).unwrap();
        let Value::BigInt(v) = out else {
            panic!("expected BigInt, got {out:?}");
        };
        assert_eq!(v.to_string(), "720");
    }

    #[test]
    fn typed_executor_replays_on_dynamic_type_mismatch() {
        // Unverified module whose declared scalar types lie about a cast
        // result.  The typed executor must detect the runtime kind mismatch
        // and replay on the dynamic executor without double-counting steps or
        // changing reference semantics.
        let mut m = Module::new("typed_fallback");
        let mut f = Function::new("f", &[("x", Ty::Int)], Ty::Int);
        let x = f.params[0];
        let casted = f.emit(
            0,
            Inst::Cast {
                value: x,
                to: Ty::Float64,
            },
            Ty::Int,
        );
        let doubled = f.emit(
            0,
            Inst::Bin {
                op: BinOp::Add,
                lhs: casted,
                rhs: casted,
            },
            Ty::Int,
        );
        f.set_term(0, Term::Return(Some(doubled)));
        m.add_function(f);
        m.entry = Some("f".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        assert!(plan.functions[0].typed, "structurally scalar plan is typed");

        let mut interp = Interpreter::new(&m);
        let out = interp.call("f", &[Value::Int(2)]).unwrap();
        match out {
            Value::Float64(v) => assert_eq!(v, 4.0),
            other => panic!("expected dynamic Float64 result, got {other:?}"),
        }
        assert_eq!(interp.steps, 1, "fallback must not double-count blocks");

        // Argument kind mismatch is rejected by typed entry and replayed on
        // the dynamic executor as well (Float64 cast is identity -> 3.0).
        let mut interp = Interpreter::new(&m);
        let out = interp.call("f", &[Value::Float64(1.5)]).unwrap();
        match out {
            Value::Float64(v) => assert_eq!(v, 3.0),
            other => panic!("expected dynamic Float64 result, got {other:?}"),
        }
        assert_eq!(interp.steps, 1);
    }
}

#[cfg(test)]
mod tensor_entry_tests {
    use super::*;
    use nyx_tensor::{DType, Tensor};
    use std::sync::Arc;

    fn tty(shape: &[usize]) -> Ty {
        Ty::Tensor(TensorTy::owned(DType::F32, shape.to_vec(), UDevice::Cpu))
    }

    fn value_bits(v: &Value) -> Vec<u32> {
        match v {
            Value::Tensor(t) => t.to_vec_f32().iter().map(|x| x.to_bits()).collect(),
            Value::Tuple(items) => items
                .iter()
                .flat_map(|item| match item {
                    Value::Tensor(t) => t
                        .to_vec_f32()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    other => panic!("tuple output is {other:?}"),
                })
                .collect(),
            Value::None => Vec::new(),
            other => panic!("unexpected output {other:?}"),
        }
    }

    fn run_both(m: &Module, tensors: &[Tensor]) -> (Value, Value, u64, u64, u64, u64) {
        let plan = Arc::new(CompiledModule::compile(m));
        let mut fast = Interpreter::with_compiled(m, Arc::clone(&plan));
        let got = fast.run_entry_tensors(tensors).unwrap();
        let mut general = Interpreter::with_compiled(m, plan);
        let args: Vec<Value> = tensors.iter().cloned().map(Value::Tensor).collect();
        let want = general.run_entry_owned(args).unwrap();
        (
            got,
            want,
            fast.steps,
            general.steps,
            fast.tensors_allocated,
            general.tensors_allocated,
        )
    }

    #[test]
    fn tensor_plan_borrows_inputs_and_matches_generic_execution() {
        let mut m = Module::new("tensor_plan_add_relu");
        let mut f = Function::new(
            "main",
            &[("a", tty(&[2, 2])), ("b", tty(&[2, 2]))],
            tty(&[2, 2]),
        );
        let a = f.params[0];
        let b = f.params[1];
        let sum = f.emit(
            0,
            Inst::TensorBin {
                op: TensorBinOp::Add,
                lhs: a,
                rhs: b,
            },
            tty(&[2, 2]),
        );
        let out = f.emit(
            0,
            Inst::TensorUnary {
                op: TensorUnaryOp::Relu,
                value: sum,
            },
            tty(&[2, 2]),
        );
        f.set_term(0, Term::Return(Some(out)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        let tp = plan.functions[0]
            .tensor_entry
            .as_ref()
            .expect("single-block tensor graph must use the tensor plan");
        assert_eq!(tp.ops.len(), 2);
        assert!(matches!(tp.output, TensorOutputPlan::Single(v) if v == out));

        let a = Tensor::from_slice_f32(&[2, 2], &[1.0, -2.0, 3.0, -4.0]).unwrap();
        let b = Tensor::from_slice_f32(&[2, 2], &[0.5, 1.0, -1.5, 2.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[a.clone(), b.clone()]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!(fs, gs);
        assert_eq!(fa, ga);
        assert_eq!(fs, 1);
        assert_eq!(fa, 2);

        // Repeated calls reuse the thread-local slot vector and accumulate
        // counters exactly like the general interpreter.
        let plan = Arc::new(CompiledModule::compile(&m));
        let mut fast = Interpreter::with_compiled(&m, Arc::clone(&plan));
        let mut general = Interpreter::with_compiled(&m, plan);
        for _ in 0..3 {
            let one = fast.run_entry_tensors(&[a.clone(), b.clone()]).unwrap();
            let two = general
                .run_entry_owned(vec![Value::Tensor(a.clone()), Value::Tensor(b.clone())])
                .unwrap();
            assert_eq!(value_bits(&one), value_bits(&two));
            assert_eq!(fast.steps, general.steps);
            assert_eq!(fast.tensors_allocated, general.tensors_allocated);
        }
        assert_eq!(fast.steps, 3);
        assert_eq!(fast.tensors_allocated, 6);
        let err = fast.run_entry_tensors(&[a.clone()]).unwrap_err();
        assert!(
            err.message.contains("expects 2 argument(s), got 1"),
            "{}",
            err.message
        );
        assert_eq!(fast.steps, 3, "argument mismatch must not count a block");
    }

    #[test]
    fn tensor_plan_tuple_outputs_handle_duplicates_and_constants() {
        let mut m = Module::new("tensor_plan_tuple");
        let mut f = Function::new(
            "main",
            &[("a", tty(&[2])), ("b", tty(&[2]))],
            Ty::Tuple(vec![tty(&[2]), tty(&[2]), tty(&[2])]),
        );
        let a = f.params[0];
        let b = f.params[1];
        let c = f.emit(
            0,
            Inst::TensorConst(Tensor::from_slice_f32(&[2], &[10.0, -20.0]).unwrap()),
            tty(&[2]),
        );
        let sum = f.emit(
            0,
            Inst::TensorBin {
                op: TensorBinOp::Add,
                lhs: a,
                rhs: c,
            },
            tty(&[2]),
        );
        let _ = b;
        let tuple = f.emit(
            0,
            Inst::MakeTuple(vec![a, sum, a]),
            Ty::Tuple(vec![tty(&[2]), tty(&[2]), tty(&[2])]),
        );
        f.set_term(0, Term::Return(Some(tuple)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        let tp = plan.functions[0].tensor_entry.as_ref().unwrap();
        assert!(matches!(&tp.output, TensorOutputPlan::Tuple(elems) if elems.len() == 3));

        let a = Tensor::from_slice_f32(&[2], &[1.5, 2.5]).unwrap();
        let b = Tensor::from_slice_f32(&[2], &[-1.0, 4.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[a, b]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!(fs, gs);
        assert_eq!(fa, ga);
        assert_eq!(fa, 2, "TensorConst plus Add each allocate one tensor");
        let Value::Tuple(items) = got else {
            panic!("expected tuple output");
        };
        assert_eq!(items.len(), 3);
        assert_eq!(value_bits(&items[0]), value_bits(&items[2]));
    }

    #[test]
    fn tensor_plan_passes_through_borrowed_input_and_rejects_other_functions() {
        let mut m = Module::new("tensor_plan_passthrough");
        let mut f = Function::new("main", &[("x", tty(&[3]))], tty(&[3]));
        let x = f.params[0];
        f.set_term(0, Term::Return(Some(x)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        assert!(plan.functions[0].tensor_entry.is_some());
        let x = Tensor::from_slice_f32(&[3], &[4.0, 5.0, 6.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[x]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!((fs, gs, fa, ga), (1, 1, 0, 0));

        // A tensor function containing a non-tensor-kernel instruction (Copy)
        // falls back cleanly; its statistics still match the generic path.
        let mut m = Module::new("tensor_plan_fallback_copy");
        let mut f = Function::new("main", &[("x", tty(&[2]))], tty(&[2]));
        let x = f.params[0];
        let c = f.emit(0, Inst::Copy(x), tty(&[2]));
        f.set_term(0, Term::Return(Some(c)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        assert!(plan.functions[0].tensor_entry.is_none());
        let x = Tensor::from_slice_f32(&[2], &[7.0, 8.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[x]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!((fs, gs, fa, ga), (1, 1, 0, 0));
    }
}
