//! UIR data model: typed SSA values, basic blocks, functions and modules.

use std::fmt::Write as _;

use nyx_tensor::{DType, Tensor};

pub use crate::types::*;
use crate::{Result, UirError};

pub type ValueId = u32;
pub type BlockId = u32;

/// A single SSA instruction.  Every instruction produces exactly one typed
/// value (side-effecting instructions produce `Ty::None`).
#[derive(Clone, Debug)]
pub enum Inst {
    Param(u32, String),
    Const(Const),
    Copy(ValueId),
    Cast {
        value: ValueId,
        to: Ty,
    },
    Bin {
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    Un {
        op: UnOp,
        value: ValueId,
    },
    Cmp {
        op: CmpOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    Phi(Vec<(BlockId, ValueId)>),
    Call {
        callee: String,
        args: Vec<ValueId>,
    },
    CallValue {
        callee: ValueId,
        args: Vec<ValueId>,
    },
    Builtin {
        op: Builtin,
        args: Vec<ValueId>,
    },
    MakeList(Vec<ValueId>),
    MakeTuple(Vec<ValueId>),
    MakeDict(Vec<(ValueId, ValueId)>),
    MakeSet(Vec<ValueId>),
    MakeClosure {
        func: String,
        captures: Vec<ValueId>,
    },
    MakeObject {
        class: String,
        args: Vec<ValueId>,
    },
    GetAttr {
        obj: ValueId,
        name: String,
    },
    SetAttr {
        obj: ValueId,
        name: String,
        value: ValueId,
    },
    GetItem {
        obj: ValueId,
        key: ValueId,
    },
    SetItem {
        obj: ValueId,
        key: ValueId,
        value: ValueId,
    },
    /// Release an owned tensor handle.  Consuming: no later use is permitted.
    Free(ValueId),

    // ---- tensor domain ----
    TensorConst(Tensor),
    Splat {
        value: ValueId,
        dtype: DType,
        shape: Vec<usize>,
    },
    MakeTensor {
        dtype: DType,
        shape: Vec<usize>,
        elems: Vec<ValueId>,
    },
    TensorToScalar {
        value: ValueId,
    },
    TensorBin {
        op: TensorBinOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    TensorUnary {
        op: TensorUnaryOp,
        value: ValueId,
    },
    TensorScalar {
        op: TensorScalarOp,
        value: ValueId,
        scalar: f64,
    },
    Clamp {
        value: ValueId,
        min: f64,
        max: f64,
    },
    /// Broadcast elementwise expression evaluated in one call.  All-F32
    /// expressions (F32 operands/result, no embedded `Const`) round after
    /// every operation like the unfused F32 chain and are bit-identical to
    /// it; all other expressions evaluate in F64 and round once to the output
    /// dtype.  See [`ElemExpr`] for the exact rule.
    FusedElementwise {
        inputs: Vec<ValueId>,
        expr: ElemExpr,
        out_shape: Vec<usize>,
        out_dtype: DType,
    },
    MatMul {
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Fused `matmul(lhs, rhs)` followed by a broadcast add of `bias`;
    /// bit-identical to executing `TensorBin Add(MatMul, bias)`.
    MatMulBias {
        lhs: ValueId,
        rhs: ValueId,
        bias: ValueId,
    },
    /// Fused `act(matmul_bias(lhs, rhs, bias))`; bit-identical to applying
    /// `TensorUnary` `act` to the result of `MatMulBias`, and lets the CPU
    /// GEMM apply bias and activation in one epilogue.
    MatMulBiasAct {
        lhs: ValueId,
        rhs: ValueId,
        bias: ValueId,
        act: TensorUnaryOp,
    },
    Reshape {
        value: ValueId,
        shape: Vec<usize>,
    },
    Transpose {
        value: ValueId,
        dim0: usize,
        dim1: usize,
    },
    Permute {
        value: ValueId,
        axes: Vec<usize>,
    },
    Flatten {
        value: ValueId,
    },
    Broadcast {
        value: ValueId,
        shape: Vec<usize>,
    },
    Concat {
        inputs: Vec<ValueId>,
        axis: usize,
    },
    Reduce {
        op: ReduceOp,
        value: ValueId,
        axis: Option<usize>,
        keepdim: bool,
    },
    Softmax {
        value: ValueId,
        axis: usize,
    },
    /// Softmax of `value * scale` along `axis`; bit-identical to
    /// `TensorScalar Mul(scale)` followed by `Softmax`, without materialising
    /// the scaled intermediate on the contiguous f32 last-axis fast path.
    SoftmaxScaled {
        value: ValueId,
        axis: usize,
        scale: f64,
    },
    LogSoftmax {
        value: ValueId,
        axis: usize,
    },
    LayerNorm {
        value: ValueId,
        weight: Option<ValueId>,
        bias: Option<ValueId>,
        normalized_shape: Vec<usize>,
        eps: f64,
    },
    RmsNorm {
        value: ValueId,
        weight: Option<ValueId>,
        normalized_shape: Vec<usize>,
        eps: f64,
    },
    Embedding {
        weight: ValueId,
        indices: ValueId,
    },
    TensorCast {
        value: ValueId,
        dtype: DType,
    },
    Quantize {
        value: ValueId,
        dtype: DType,
        quant: QuantSpec,
    },
    Dequantize {
        value: ValueId,
        dtype: DType,
    },
    DeviceTransfer {
        value: ValueId,
        to: UDevice,
    },
}

impl Inst {
    /// Visit every SSA operand of this instruction (in deterministic order,
    /// including duplicates).
    pub fn for_each_use(&self, f: &mut dyn FnMut(ValueId)) {
        let mut visit = |v: ValueId| f(v);
        match self {
            Inst::Param(_, _) | Inst::Const(_) | Inst::TensorConst(_) => {}
            Inst::Copy(v)
            | Inst::Un { value: v, .. }
            | Inst::TensorUnary { value: v, .. }
            | Inst::TensorToScalar { value: v }
            | Inst::Clamp { value: v, .. }
            | Inst::Reshape { value: v, .. }
            | Inst::Transpose { value: v, .. }
            | Inst::Permute { value: v, .. }
            | Inst::Flatten { value: v }
            | Inst::Broadcast { value: v, .. }
            | Inst::Softmax { value: v, .. }
            | Inst::SoftmaxScaled { value: v, .. }
            | Inst::LogSoftmax { value: v, .. }
            | Inst::TensorCast { value: v, .. }
            | Inst::Quantize { value: v, .. }
            | Inst::Dequantize { value: v, .. }
            | Inst::DeviceTransfer { value: v, .. }
            | Inst::Splat { value: v, .. }
            | Inst::GetAttr { obj: v, .. }
            | Inst::Free(v) => visit(*v),
            Inst::Cast { value, .. }
            | Inst::TensorScalar { value, .. }
            | Inst::Reduce { value, .. } => visit(*value),
            Inst::Bin { lhs, rhs, .. } | Inst::Cmp { lhs, rhs, .. } => {
                visit(*lhs);
                visit(*rhs);
            }
            Inst::Phi(incoming) => {
                for (_, v) in incoming {
                    visit(*v);
                }
            }
            Inst::Call { args, .. } => {
                for v in args {
                    visit(*v);
                }
            }
            Inst::CallValue { callee, args } => {
                visit(*callee);
                for v in args {
                    visit(*v);
                }
            }
            Inst::Builtin { args, .. } => {
                for v in args {
                    visit(*v);
                }
            }
            Inst::MakeList(elems) | Inst::MakeTuple(elems) | Inst::MakeSet(elems) => {
                for v in elems {
                    visit(*v);
                }
            }
            Inst::MakeDict(pairs) => {
                for (k, v) in pairs {
                    visit(*k);
                    visit(*v);
                }
            }
            Inst::MakeClosure { captures, .. } => {
                for v in captures {
                    visit(*v);
                }
            }
            Inst::MakeObject { args, .. } => {
                for v in args {
                    visit(*v);
                }
            }
            Inst::SetAttr { obj, value, .. } => {
                visit(*obj);
                visit(*value);
            }
            Inst::GetItem { obj, key } => {
                visit(*obj);
                visit(*key);
            }
            Inst::SetItem { obj, key, value } => {
                visit(*obj);
                visit(*key);
                visit(*value);
            }
            Inst::MakeTensor { elems, .. } | Inst::Concat { inputs: elems, .. } => {
                for v in elems {
                    visit(*v);
                }
            }
            Inst::TensorBin { lhs, rhs, .. } | Inst::MatMul { lhs, rhs } => {
                visit(*lhs);
                visit(*rhs);
            }
            Inst::MatMulBias { lhs, rhs, bias } | Inst::MatMulBiasAct { lhs, rhs, bias, .. } => {
                visit(*lhs);
                visit(*rhs);
                visit(*bias);
            }
            Inst::FusedElementwise { inputs, .. } => {
                for v in inputs {
                    visit(*v);
                }
            }
            Inst::LayerNorm {
                value,
                weight,
                bias,
                ..
            } => {
                visit(*value);
                if let Some(w) = weight {
                    visit(*w);
                }
                if let Some(b) = bias {
                    visit(*b);
                }
            }
            Inst::RmsNorm { value, weight, .. } => {
                visit(*value);
                if let Some(w) = weight {
                    visit(*w);
                }
            }
            Inst::Embedding { weight, indices } => {
                visit(*weight);
                visit(*indices);
            }
        }
    }

    pub fn uses(&self) -> Vec<ValueId> {
        let mut out = Vec::new();
        self.for_each_use(&mut |v| out.push(v));
        out
    }

    /// Mutably visit every SSA operand so the optimizer can rewrite uses in
    /// place (copy propagation, CSE, compaction).
    pub fn map_uses(&mut self, f: &mut dyn FnMut(&mut ValueId)) {
        match self {
            Inst::Param(_, _) | Inst::Const(_) | Inst::TensorConst(_) => {}
            Inst::Copy(v)
            | Inst::Un { value: v, .. }
            | Inst::Cast { value: v, .. }
            | Inst::TensorUnary { value: v, .. }
            | Inst::TensorToScalar { value: v }
            | Inst::Clamp { value: v, .. }
            | Inst::Reshape { value: v, .. }
            | Inst::Transpose { value: v, .. }
            | Inst::Permute { value: v, .. }
            | Inst::Flatten { value: v }
            | Inst::Broadcast { value: v, .. }
            | Inst::Softmax { value: v, .. }
            | Inst::SoftmaxScaled { value: v, .. }
            | Inst::LogSoftmax { value: v, .. }
            | Inst::TensorCast { value: v, .. }
            | Inst::Quantize { value: v, .. }
            | Inst::Dequantize { value: v, .. }
            | Inst::DeviceTransfer { value: v, .. }
            | Inst::Splat { value: v, .. }
            | Inst::GetAttr { obj: v, .. }
            | Inst::Free(v)
            | Inst::TensorScalar { value: v, .. }
            | Inst::Reduce { value: v, .. } => f(v),
            Inst::Bin { lhs, rhs, .. }
            | Inst::Cmp { lhs, rhs, .. }
            | Inst::TensorBin { lhs, rhs, .. }
            | Inst::MatMul { lhs, rhs } => {
                f(lhs);
                f(rhs);
            }
            Inst::MatMulBias { lhs, rhs, bias } | Inst::MatMulBiasAct { lhs, rhs, bias, .. } => {
                f(lhs);
                f(rhs);
                f(bias);
            }
            Inst::Phi(incoming) => {
                for (_, v) in incoming {
                    f(v);
                }
            }
            Inst::Call { args, .. }
            | Inst::MakeList(args)
            | Inst::MakeTuple(args)
            | Inst::MakeSet(args)
            | Inst::MakeObject { args, .. }
            | Inst::MakeTensor { elems: args, .. }
            | Inst::Concat { inputs: args, .. }
            | Inst::FusedElementwise { inputs: args, .. } => {
                for v in args {
                    f(v);
                }
            }
            Inst::CallValue { callee, args } => {
                f(callee);
                for v in args {
                    f(v);
                }
            }
            Inst::Builtin { args, .. } => {
                for v in args {
                    f(v);
                }
            }
            Inst::MakeDict(pairs) => {
                for (k, v) in pairs {
                    f(k);
                    f(v);
                }
            }
            Inst::MakeClosure { captures, .. } => {
                for v in captures {
                    f(v);
                }
            }
            Inst::SetAttr { obj, value, .. } => {
                f(obj);
                f(value);
            }
            Inst::GetItem { obj, key } => {
                f(obj);
                f(key);
            }
            Inst::SetItem { obj, key, value } => {
                f(obj);
                f(key);
                f(value);
            }
            Inst::LayerNorm {
                value,
                weight,
                bias,
                ..
            } => {
                f(value);
                if let Some(w) = weight {
                    f(w);
                }
                if let Some(b) = bias {
                    f(b);
                }
            }
            Inst::RmsNorm { value, weight, .. } => {
                f(value);
                if let Some(w) = weight {
                    f(w);
                }
            }
            Inst::Embedding { weight, indices } => {
                f(weight);
                f(indices);
            }
        }
    }

    pub fn op_name(&self) -> &'static str {
        match self {
            Inst::Param(_, _) => "param",
            Inst::Const(_) => "const",
            Inst::Copy(_) => "copy",
            Inst::Cast { .. } => "cast",
            Inst::Bin { .. } => "bin",
            Inst::Un { .. } => "un",
            Inst::Cmp { .. } => "cmp",
            Inst::Phi(_) => "phi",
            Inst::Call { .. } => "call",
            Inst::CallValue { .. } => "call_value",
            Inst::Builtin { .. } => "builtin",
            Inst::MakeList(_) => "make_list",
            Inst::MakeTuple(_) => "make_tuple",
            Inst::MakeDict(_) => "make_dict",
            Inst::MakeSet(_) => "make_set",
            Inst::MakeClosure { .. } => "make_closure",
            Inst::MakeObject { .. } => "make_object",
            Inst::GetAttr { .. } => "get_attr",
            Inst::SetAttr { .. } => "set_attr",
            Inst::GetItem { .. } => "get_item",
            Inst::SetItem { .. } => "set_item",
            Inst::Free(_) => "free",
            Inst::TensorConst(_) => "tensor_const",
            Inst::Splat { .. } => "splat",
            Inst::MakeTensor { .. } => "make_tensor",
            Inst::TensorToScalar { .. } => "tensor_to_scalar",
            Inst::TensorBin { .. } => "tensor_bin",
            Inst::TensorUnary { .. } => "tensor_unary",
            Inst::TensorScalar { .. } => "tensor_scalar",
            Inst::Clamp { .. } => "clamp",
            Inst::FusedElementwise { .. } => "fused_elementwise",
            Inst::MatMul { .. } => "matmul",
            Inst::MatMulBias { .. } => "matmul_bias",
            Inst::MatMulBiasAct { .. } => "matmul_bias_act",
            Inst::Reshape { .. } => "reshape",
            Inst::Transpose { .. } => "transpose",
            Inst::Permute { .. } => "permute",
            Inst::Flatten { .. } => "flatten",
            Inst::Broadcast { .. } => "broadcast",
            Inst::Concat { .. } => "concat",
            Inst::Reduce { .. } => "reduce",
            Inst::Softmax { .. } => "softmax",
            Inst::SoftmaxScaled { .. } => "softmax_scaled",
            Inst::LogSoftmax { .. } => "log_softmax",
            Inst::LayerNorm { .. } => "layer_norm",
            Inst::RmsNorm { .. } => "rms_norm",
            Inst::Embedding { .. } => "embedding",
            Inst::TensorCast { .. } => "tensor_cast",
            Inst::Quantize { .. } => "quantize",
            Inst::Dequantize { .. } => "dequantize",
            Inst::DeviceTransfer { .. } => "device_transfer",
        }
    }

    /// True when the instruction has no effect other than producing its value
    /// (it may still trap, e.g. division by zero, so it is not necessarily
    /// removable by DCE).
    pub fn is_pure(&self) -> bool {
        !matches!(
            self,
            Inst::Call { .. }
                | Inst::CallValue { .. }
                | Inst::Builtin {
                    op: Builtin::Print | Builtin::Assert,
                    ..
                }
                | Inst::SetAttr { .. }
                | Inst::SetItem { .. }
                | Inst::Free(_)
                | Inst::GetAttr { .. }
                | Inst::GetItem { .. }
        )
    }

    /// True when an unused instance can be deleted without changing the
    /// observable behaviour (including traps) of the program.
    pub fn is_removable(&self) -> bool {
        match self {
            Inst::Bin { op, .. } => !op.may_trap(),
            Inst::Param(_, _) | Inst::Phi(_) => false,
            Inst::Builtin { op, .. } => !matches!(op, Builtin::Print | Builtin::Assert),
            Inst::Call { .. }
            | Inst::CallValue { .. }
            | Inst::SetAttr { .. }
            | Inst::SetItem { .. }
            | Inst::Free(_)
            | Inst::GetAttr { .. }
            | Inst::GetItem { .. } => false,
            _ => true,
        }
    }

    pub fn effects(&self) -> Effects {
        let mut e = Effects::default();
        match self {
            Inst::Const(_)
            | Inst::Copy(_)
            | Inst::Cast { .. }
            | Inst::Un { .. }
            | Inst::Cmp { .. }
            | Inst::Phi(_)
            | Inst::Param(_, _) => {}
            Inst::Bin { op, .. } => e.may_throw = op.may_trap(),
            Inst::Call { .. } | Inst::CallValue { .. } => {
                e.calls = true;
                e.may_throw = true;
                e.reads_memory = true;
                e.writes_memory = true;
                e.allocates = true;
            }
            Inst::Builtin { op, .. } => match op {
                Builtin::Print => {
                    e.io = true;
                    e.may_throw = true;
                }
                Builtin::Assert => e.may_throw = true,
                Builtin::Len
                | Builtin::ToStr
                | Builtin::Abs
                | Builtin::Min
                | Builtin::Max
                | Builtin::Sqrt
                | Builtin::RangeCond => {}
            },
            Inst::MakeList(_)
            | Inst::MakeTuple(_)
            | Inst::MakeDict(_)
            | Inst::MakeSet(_)
            | Inst::MakeClosure { .. }
            | Inst::MakeObject { .. } => e.allocates = true,
            Inst::GetAttr { .. } | Inst::GetItem { .. } => {
                e.reads_memory = true;
                e.may_throw = true;
            }
            Inst::SetAttr { .. } | Inst::SetItem { .. } => {
                e.reads_memory = true;
                e.writes_memory = true;
                e.may_throw = true;
            }
            Inst::Free(_) => {
                e.writes_memory = true;
                e.frees = true;
            }
            Inst::TensorConst(_) => {
                e.allocates = true;
            }
            Inst::Splat { .. }
            | Inst::MakeTensor { .. }
            | Inst::TensorBin { .. }
            | Inst::TensorUnary { .. }
            | Inst::TensorScalar { .. }
            | Inst::Clamp { .. }
            | Inst::FusedElementwise { .. }
            | Inst::MatMul { .. }
            | Inst::MatMulBias { .. }
            | Inst::MatMulBiasAct { .. }
            | Inst::Concat { .. }
            | Inst::Reduce { .. }
            | Inst::Softmax { .. }
            | Inst::SoftmaxScaled { .. }
            | Inst::LogSoftmax { .. }
            | Inst::LayerNorm { .. }
            | Inst::RmsNorm { .. }
            | Inst::Embedding { .. }
            | Inst::TensorCast { .. }
            | Inst::Quantize { .. }
            | Inst::Dequantize { .. }
            | Inst::DeviceTransfer { .. }
            | Inst::TensorToScalar { .. } => {
                e.reads_memory = true;
                e.writes_memory = true;
                e.allocates = !matches!(
                    self,
                    Inst::TensorToScalar { .. } | Inst::DeviceTransfer { .. }
                );
            }
            Inst::Reshape { .. }
            | Inst::Transpose { .. }
            | Inst::Permute { .. }
            | Inst::Flatten { .. }
            | Inst::Broadcast { .. } => {
                e.reads_memory = true;
            }
        }
        e
    }
}

/// Aggregated effect metadata for a function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Effects {
    pub reads_memory: bool,
    pub writes_memory: bool,
    pub allocates: bool,
    pub frees: bool,
    pub may_throw: bool,
    pub io: bool,
    pub calls: bool,
}

impl Effects {
    pub fn merge(&mut self, other: Effects) {
        self.reads_memory |= other.reads_memory;
        self.writes_memory |= other.writes_memory;
        self.allocates |= other.allocates;
        self.frees |= other.frees;
        self.may_throw |= other.may_throw;
        self.io |= other.io;
        self.calls |= other.calls;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    Br(BlockId),
    CondBr {
        cond: ValueId,
        then_block: BlockId,
        else_block: BlockId,
    },
    Return(Option<ValueId>),
    Throw(ValueId),
    Unreachable,
}

impl Term {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Term::Br(b) => vec![*b],
            Term::CondBr {
                then_block,
                else_block,
                ..
            } => vec![*then_block, *else_block],
            _ => Vec::new(),
        }
    }
    pub fn for_each_use(&self, f: &mut dyn FnMut(ValueId)) {
        match self {
            Term::CondBr { cond, .. } => f(*cond),
            Term::Return(Some(v)) | Term::Throw(v) => f(*v),
            _ => {}
        }
    }
    pub fn map_uses(&mut self, f: &mut dyn FnMut(&mut ValueId)) {
        match self {
            Term::CondBr { cond, .. } => f(cond),
            Term::Return(Some(v)) | Term::Throw(v) => f(v),
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub label: String,
    pub insts: Vec<ValueId>,
    pub term: Term,
}

#[derive(Clone, Debug)]
pub struct Value {
    pub ty: Ty,
    pub inst: Inst,
    /// Defining block; `None` for function parameters.
    pub block: Option<BlockId>,
    pub name: Option<String>,
}

/// Metadata assumptions attached to a function.  The verifier checks that
/// every referenced value exists and has the right type; optimizers may
/// exploit them for further folding.
#[derive(Clone, Debug, PartialEq)]
pub enum Assumption {
    IntRange { value: ValueId, min: i64, max: i64 },
    Device { value: ValueId, device: UDevice },
    Aligned { value: ValueId, bytes: usize },
    PureFunction { name: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferSlot {
    pub id: usize,
    pub bytes: usize,
    pub constant: bool,
    pub values: Vec<ValueId>,
}

/// Static liveness plan for owned tensor values.  Non-interfering values may
/// share a slot; parameters and constants are not placed in dynamic slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub slots: Vec<BufferSlot>,
    pub value_slot: Vec<Option<usize>>,
    pub peak_bytes: usize,
    pub naive_bytes: usize,
    pub reused_values: usize,
    pub allocatable_values: usize,
}

impl MemoryPlan {
    pub fn empty(nvalues: usize) -> MemoryPlan {
        MemoryPlan {
            slots: Vec::new(),
            value_slot: vec![None; nvalues],
            peak_bytes: 0,
            naive_bytes: 0,
            reused_values: 0,
            allocatable_values: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub params: Vec<ValueId>,
    pub ret_ty: Ty,
    pub blocks: Vec<Block>,
    pub values: Vec<Value>,
    pub assumptions: Vec<Assumption>,
    /// Cached effect summary; `refresh_effects` recomputes it and the verifier
    /// rejects stale metadata.
    pub effects: Effects,
    pub memory: Option<MemoryPlan>,
}

impl Function {
    /// Create a function with one entry block and typed parameters.  Parameter
    /// values are `ValueId`s `0..params.len()` and are not listed in any block.
    pub fn new(name: &str, params: &[(&str, Ty)], ret_ty: Ty) -> Function {
        let mut values = Vec::new();
        let mut param_ids = Vec::new();
        for (i, (pname, pty)) in params.iter().enumerate() {
            let id = values.len() as ValueId;
            values.push(Value {
                ty: pty.clone(),
                inst: Inst::Param(i as u32, pname.to_string()),
                block: None,
                name: Some(pname.to_string()),
            });
            param_ids.push(id);
        }
        Function {
            name: name.to_string(),
            params: param_ids,
            ret_ty,
            blocks: vec![Block {
                label: "entry".to_string(),
                insts: Vec::new(),
                term: Term::Unreachable,
            }],
            values,
            assumptions: Vec::new(),
            effects: Effects::default(),
            memory: None,
        }
    }

    pub fn add_block(&mut self, label: &str) -> BlockId {
        let id = self.blocks.len() as BlockId;
        self.blocks.push(Block {
            label: format!("{}_{}", label, id),
            insts: Vec::new(),
            term: Term::Unreachable,
        });
        id
    }

    /// Append an instruction with an explicitly declared result type.
    pub fn emit(&mut self, block: BlockId, inst: Inst, ty: Ty) -> ValueId {
        let id = self.values.len() as ValueId;
        self.values.push(Value {
            ty,
            inst,
            block: Some(block),
            name: None,
        });
        self.blocks[block as usize].insts.push(id);
        id
    }

    pub fn emit_named(&mut self, block: BlockId, name: &str, inst: Inst, ty: Ty) -> ValueId {
        let v = self.emit(block, inst, ty);
        self.values[v as usize].name = Some(name.to_string());
        v
    }

    pub fn set_term(&mut self, block: BlockId, term: Term) {
        self.blocks[block as usize].term = term;
    }

    pub fn ty(&self, v: ValueId) -> &Ty {
        &self.values[v as usize].ty
    }

    pub fn inst(&self, v: ValueId) -> &Inst {
        &self.values[v as usize].inst
    }

    pub fn compute_effects(&self) -> Effects {
        let mut e = Effects::default();
        for v in &self.values {
            e.merge(v.inst.effects());
        }
        for b in &self.blocks {
            match &b.term {
                Term::Throw(_) => e.may_throw = true,
                Term::CondBr { .. } => {}
                _ => {}
            }
        }
        e
    }

    pub fn refresh_effects(&mut self) {
        self.effects = self.compute_effects();
    }

    pub fn nparams(&self) -> usize {
        self.params.len()
    }

    /// Short textual SSA dump used in tests, error messages and `NYXO_DUMP_UIR`.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "fn {}(", self.name);
        for (i, p) in self.params.iter().enumerate() {
            let _ = writeln!(
                s,
                "  v{} = param {} : {}",
                p,
                self.values[*p as usize]
                    .name
                    .clone()
                    .unwrap_or_else(|| i.to_string()),
                self.values[*p as usize].ty
            );
        }
        let _ = writeln!(s, ") -> {} {{", self.ret_ty);
        for (bi, b) in self.blocks.iter().enumerate() {
            let _ = writeln!(s, "  bb{} ({}):", bi, b.label);
            for v in &b.insts {
                let val = &self.values[*v as usize];
                let _ = writeln!(s, "    v{}: {} = {:?}", v, val.ty, val.inst);
            }
            let _ = writeln!(s, "    term {:?}", b.term);
        }
        s.push_str("}\n");
        s
    }
}

#[derive(Clone, Debug)]
pub struct Module {
    pub name: String,
    pub funcs: Vec<Function>,
    pub entry: Option<String>,
}

impl Module {
    pub fn new(name: &str) -> Module {
        Module {
            name: name.to_string(),
            funcs: Vec::new(),
            entry: None,
        }
    }
    pub fn add_function(&mut self, f: Function) -> usize {
        let id = self.funcs.len();
        self.funcs.push(f);
        id
    }
    pub fn func_index(&self, name: &str) -> Option<usize> {
        self.funcs.iter().position(|f| f.name == name)
    }
    pub fn func(&self, name: &str) -> Option<&Function> {
        self.func_index(name).map(|i| &self.funcs[i])
    }
    pub fn func_mut(&mut self, name: &str) -> Option<&mut Function> {
        self.func_index(name).map(|i| &mut self.funcs[i])
    }
    pub fn entry_func(&self) -> Option<usize> {
        if let Some(e) = &self.entry {
            if let Some(i) = self.func_index(e) {
                return Some(i);
            }
        }
        self.func_index("main")
            .or_else(|| if self.funcs.is_empty() { None } else { Some(0) })
    }
    pub fn signature(&self, idx: usize) -> Result<FuncSig> {
        let f = self
            .funcs
            .get(idx)
            .ok_or_else(|| UirError::ty(format!("function index {} out of range", idx)))?;
        let mut params = Vec::with_capacity(f.params.len());
        for p in &f.params {
            params.push(
                f.values
                    .get(*p as usize)
                    .ok_or_else(|| UirError::ty(format!("parameter v{} missing", p)))?
                    .ty
                    .clone(),
            );
        }
        Ok(FuncSig {
            params,
            ret: Box::new(f.ret_ty.clone()),
        })
    }
    pub fn refresh_metadata(&mut self) {
        for f in &mut self.funcs {
            f.refresh_effects();
        }
    }
    pub fn dump(&self) -> String {
        let mut s = format!("module {} entry={:?}\n", self.name, self.entry);
        for f in &self.funcs {
            s.push_str(&f.dump());
        }
        s
    }
}

impl std::fmt::Display for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.dump())
    }
}
