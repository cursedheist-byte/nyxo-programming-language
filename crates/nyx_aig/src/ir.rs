//! Static-shape tensor graph IR with shape and dtype inference.
//!
//! Nodes are stored in creation order in a dense vector and every edge points
//! to a node with a smaller id, so node-id order is always a valid topological
//! order.  Removed nodes leave a `None` hole so ids stay stable.

use std::fmt;
use std::hash::{Hash, Hasher};

use nyx_tensor::{broadcast_shape, promote_dtype, DType, Device, Tensor};

use crate::{AigError, Result};

pub type NodeId = usize;

/// Elementwise binary operators (NumPy broadcasting rules).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemBinary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
}

impl ElemBinary {
    pub fn name(self) -> &'static str {
        match self {
            ElemBinary::Add => "add",
            ElemBinary::Sub => "sub",
            ElemBinary::Mul => "mul",
            ElemBinary::Div => "div",
            ElemBinary::Pow => "pow",
            ElemBinary::Max => "max",
            ElemBinary::Min => "min",
        }
    }

    pub fn from_name(s: &str) -> Option<ElemBinary> {
        Some(match s {
            "add" => ElemBinary::Add,
            "sub" => ElemBinary::Sub,
            "mul" => ElemBinary::Mul,
            "div" => ElemBinary::Div,
            "pow" => ElemBinary::Pow,
            "max" => ElemBinary::Max,
            "min" => ElemBinary::Min,
            _ => return None,
        })
    }

    pub fn to_tensor_op(self) -> nyx_tensor::BinaryOp {
        match self {
            ElemBinary::Add => nyx_tensor::BinaryOp::Add,
            ElemBinary::Sub => nyx_tensor::BinaryOp::Sub,
            ElemBinary::Mul => nyx_tensor::BinaryOp::Mul,
            ElemBinary::Div => nyx_tensor::BinaryOp::Div,
            ElemBinary::Pow => nyx_tensor::BinaryOp::Pow,
            ElemBinary::Max => nyx_tensor::BinaryOp::Max,
            ElemBinary::Min => nyx_tensor::BinaryOp::Min,
        }
    }
}

/// Elementwise unary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemUnary {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Tanh,
    Sigmoid,
    Relu,
    /// Exact (erf-based) GELU, matching `nyx_tensor::gelu(x, false)`.
    Gelu,
    Silu,
}

impl ElemUnary {
    pub fn name(self) -> &'static str {
        match self {
            ElemUnary::Neg => "neg",
            ElemUnary::Abs => "abs",
            ElemUnary::Sqrt => "sqrt",
            ElemUnary::Exp => "exp",
            ElemUnary::Log => "log",
            ElemUnary::Tanh => "tanh",
            ElemUnary::Sigmoid => "sigmoid",
            ElemUnary::Relu => "relu",
            ElemUnary::Gelu => "gelu",
            ElemUnary::Silu => "silu",
        }
    }

    pub fn from_name(s: &str) -> Option<ElemUnary> {
        Some(match s {
            "neg" => ElemUnary::Neg,
            "abs" => ElemUnary::Abs,
            "sqrt" => ElemUnary::Sqrt,
            "exp" => ElemUnary::Exp,
            "log" => ElemUnary::Log,
            "tanh" => ElemUnary::Tanh,
            "sigmoid" => ElemUnary::Sigmoid,
            "relu" => ElemUnary::Relu,
            "gelu" => ElemUnary::Gelu,
            "silu" => ElemUnary::Silu,
            _ => return None,
        })
    }
}

/// Tensor-scalar operators (`x op scalar`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

impl ScalarOp {
    pub fn name(self) -> &'static str {
        match self {
            ScalarOp::Add => "add",
            ScalarOp::Sub => "sub",
            ScalarOp::Mul => "mul",
            ScalarOp::Div => "div",
            ScalarOp::Pow => "pow",
        }
    }

    pub fn from_name(s: &str) -> Option<ScalarOp> {
        Some(match s {
            "add" => ScalarOp::Add,
            "sub" => ScalarOp::Sub,
            "mul" => ScalarOp::Mul,
            "div" => ScalarOp::Div,
            "pow" => ScalarOp::Pow,
            _ => return None,
        })
    }

    pub fn to_tensor_op(self) -> nyx_tensor::BinaryOp {
        match self {
            ScalarOp::Add => nyx_tensor::BinaryOp::Add,
            ScalarOp::Sub => nyx_tensor::BinaryOp::Sub,
            ScalarOp::Mul => nyx_tensor::BinaryOp::Mul,
            ScalarOp::Div => nyx_tensor::BinaryOp::Div,
            ScalarOp::Pow => nyx_tensor::BinaryOp::Pow,
        }
    }
}

/// Reductions over one axis or over all elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

impl ReduceOp {
    pub fn name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "sum",
            ReduceOp::Mean => "mean",
            ReduceOp::Max => "max",
            ReduceOp::Min => "min",
        }
    }

    pub fn from_name(s: &str) -> Option<ReduceOp> {
        Some(match s {
            "sum" => ReduceOp::Sum,
            "mean" => ReduceOp::Mean,
            "max" => ReduceOp::Max,
            "min" => ReduceOp::Min,
            _ => return None,
        })
    }
}

/// An inline elementwise expression evaluated over broadcast leaf inputs.
///
/// `Input(i)` reads the `i`-th input of the enclosing [`Op::FusedElem`] node.
/// Expressions whose operands and result are all F32 and that contain no
/// embedded `Const` are evaluated operation-by-operation in F32 with the same
/// kernels as the unfused F32 chain (bit-identical, no materialised
/// intermediates); all other expressions evaluate in `f64` and round once to
/// the output dtype.
#[derive(Clone, Debug)]
pub enum ElemExpr {
    Input(usize),
    Const(f64),
    Binary(ElemBinary, Box<ElemExpr>, Box<ElemExpr>),
    Unary(ElemUnary, Box<ElemExpr>),
    Scalar(ScalarOp, f64, Box<ElemExpr>),
    Clip(Box<ElemExpr>, f64, f64),
}

impl PartialEq for ElemExpr {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (ElemExpr::Input(a), ElemExpr::Input(b)) => a == b,
            (ElemExpr::Const(a), ElemExpr::Const(b)) => a.to_bits() == b.to_bits(),
            (ElemExpr::Binary(oa, a1, a2), ElemExpr::Binary(ob, b1, b2)) => {
                oa == ob && a1 == b1 && a2 == b2
            }
            (ElemExpr::Unary(oa, a), ElemExpr::Unary(ob, b)) => oa == ob && a == b,
            (ElemExpr::Scalar(oa, sa, a), ElemExpr::Scalar(ob, sb, b)) => {
                oa == ob && sa.to_bits() == sb.to_bits() && a == b
            }
            (ElemExpr::Clip(a, lo1, hi1), ElemExpr::Clip(b, lo2, hi2)) => {
                a == b && lo1.to_bits() == lo2.to_bits() && hi1.to_bits() == hi2.to_bits()
            }
            _ => false,
        }
    }
}

impl Eq for ElemExpr {}

impl Hash for ElemExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            ElemExpr::Input(i) => i.hash(state),
            ElemExpr::Const(v) => v.to_bits().hash(state),
            ElemExpr::Binary(op, a, b) => {
                op.hash(state);
                a.hash(state);
                b.hash(state);
            }
            ElemExpr::Unary(op, a) => {
                op.hash(state);
                a.hash(state);
            }
            ElemExpr::Scalar(op, s, a) => {
                op.hash(state);
                s.to_bits().hash(state);
                a.hash(state);
            }
            ElemExpr::Clip(a, lo, hi) => {
                a.hash(state);
                lo.to_bits().hash(state);
                hi.to_bits().hash(state);
            }
        }
    }
}

impl ElemExpr {
    /// Number of operation nodes in the expression (leaves excluded).
    pub fn op_count(&self) -> usize {
        match self {
            ElemExpr::Input(_) | ElemExpr::Const(_) => 0,
            ElemExpr::Binary(_, a, b) => 1 + a.op_count() + b.op_count(),
            ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clip(a, _, _) => {
                1 + a.op_count()
            }
        }
    }

    /// Maximum nesting depth (a leaf has depth 1).
    pub fn depth(&self) -> usize {
        match self {
            ElemExpr::Input(_) | ElemExpr::Const(_) => 1,
            ElemExpr::Binary(_, a, b) => 1 + a.depth().max(b.depth()),
            ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clip(a, _, _) => {
                1 + a.depth()
            }
        }
    }

    /// Check that every `Input(i)` refers to an existing leaf input.
    pub fn validate(&self, n_inputs: usize) -> Result<()> {
        match self {
            ElemExpr::Input(i) => {
                if *i >= n_inputs {
                    Err(AigError::Invalid(format!(
                        "fused expression references input {} but the node has {} input(s)",
                        i, n_inputs
                    )))
                } else {
                    Ok(())
                }
            }
            ElemExpr::Const(_) => Ok(()),
            ElemExpr::Binary(_, a, b) => {
                a.validate(n_inputs)?;
                b.validate(n_inputs)
            }
            ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clip(a, _, _) => {
                a.validate(n_inputs)
            }
        }
    }

    /// Collect referenced leaf indices in first-occurrence order.
    pub fn leaf_indices(&self, out: &mut Vec<usize>) {
        match self {
            ElemExpr::Input(i) => {
                if !out.contains(i) {
                    out.push(*i);
                }
            }
            ElemExpr::Const(_) => {}
            ElemExpr::Binary(_, a, b) => {
                a.leaf_indices(out);
                b.leaf_indices(out);
            }
            ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clip(a, _, _) => {
                a.leaf_indices(out)
            }
        }
    }

    /// True when the expression contains no operation (a bare leaf).
    pub fn is_leaf(&self) -> bool {
        matches!(self, ElemExpr::Input(_) | ElemExpr::Const(_))
    }

    /// Dtype produced by the expression given the dtypes of its leaf inputs.
    pub fn dtype(&self, dtypes: &[DType]) -> DType {
        match self {
            ElemExpr::Input(i) => dtypes.get(*i).copied().unwrap_or(DType::F64),
            ElemExpr::Const(_) => DType::F64,
            ElemExpr::Binary(op, a, b) => {
                let da = a.dtype(dtypes);
                let db = b.dtype(dtypes);
                match op {
                    ElemBinary::Div | ElemBinary::Pow if !da.is_float() && !db.is_float() => {
                        DType::F64
                    }
                    _ => promote_dtype(da, db),
                }
            }
            ElemExpr::Unary(op, a) => unary_dtype(*op, a.dtype(dtypes)),
            ElemExpr::Scalar(op, _, a) => scalar_dtype(*op, a.dtype(dtypes)),
            ElemExpr::Clip(a, _, _) => a.dtype(dtypes),
        }
    }
}

fn unary_dtype(op: ElemUnary, d: DType) -> DType {
    match op {
        ElemUnary::Neg | ElemUnary::Abs | ElemUnary::Relu | ElemUnary::Exp | ElemUnary::Log => d,
        ElemUnary::Sqrt => {
            if d.is_float() {
                d
            } else {
                DType::F64
            }
        }
        ElemUnary::Tanh | ElemUnary::Sigmoid | ElemUnary::Gelu | ElemUnary::Silu => {
            if d.is_float() {
                d
            } else {
                DType::F32
            }
        }
    }
}

fn scalar_dtype(op: ScalarOp, d: DType) -> DType {
    if d.is_float() {
        d
    } else if op == ScalarOp::Div {
        DType::F64
    } else {
        d
    }
}

/// A graph operation.  Tensor-valued attributes (constants) live here; the
/// computed result shape and dtype are stored on the owning [`Node`].
#[derive(Clone, Debug)]
pub enum Op {
    Input {
        name: String,
    },
    Const(Tensor),
    Binary(ElemBinary),
    Unary(ElemUnary),
    Scalar(ScalarOp, f64),
    Clip {
        min: f64,
        max: f64,
    },
    FusedElem(ElemExpr),
    MatMul,
    /// Fused `matmul(inputs[0], inputs[1])` followed by a broadcast add of
    /// `inputs[2]`; numerically identical to the unfused composition.
    MatMulBias,
    /// Fused `matmul(inputs[0], inputs[1])`, broadcast add of `inputs[2]`, and
    /// elementwise unary activation `act`; bit-identical to applying `act` to
    /// the result of `MatMulBias`.
    MatMulBiasAct {
        act: ElemUnary,
    },
    Reshape(Vec<usize>),
    Transpose(usize, usize),
    Permute(Vec<usize>),
    Flatten,
    BroadcastTo(Vec<usize>),
    Concat {
        axis: usize,
    },
    Reduce {
        op: ReduceOp,
        axis: usize,
        keepdim: bool,
    },
    ReduceAll(ReduceOp),
    Softmax {
        axis: usize,
    },
    /// Softmax of `inputs[0] * scale` along `axis`; bit-identical to the
    /// unfused `softmax(scalar_op(Mul, scale), axis)` chain.  Contiguous F32
    /// inputs normalized along the last axis fuse the multiply into the row
    /// maximum and exp/sum passes without materialising the scaled tensor.
    SoftmaxScaled {
        axis: usize,
        scale: f64,
    },
    LogSoftmax {
        axis: usize,
    },
    LayerNorm {
        normalized_shape: Vec<usize>,
        eps: f64,
    },
    RmsNorm {
        normalized_shape: Vec<usize>,
        eps: f64,
    },
    Embedding,
}

impl PartialEq for Op {
    fn eq(&self, other: &Op) -> bool {
        use Op::*;
        match (self, other) {
            (Input { name: a }, Input { name: b }) => a == b,
            // Constant tensors are never merged by structural equality.
            (Const(_), _) | (_, Const(_)) => false,
            (Binary(a), Binary(b)) => a == b,
            (Unary(a), Unary(b)) => a == b,
            (Scalar(oa, sa), Scalar(ob, sb)) => oa == ob && sa.to_bits() == sb.to_bits(),
            (Clip { min: a0, max: a1 }, Clip { min: b0, max: b1 }) => {
                a0.to_bits() == b0.to_bits() && a1.to_bits() == b1.to_bits()
            }
            (FusedElem(a), FusedElem(b)) => a == b,
            (MatMul, MatMul) => true,
            (MatMulBias, MatMulBias) => true,
            (MatMulBiasAct { act: a }, MatMulBiasAct { act: b }) => a == b,
            (Reshape(a), Reshape(b)) => a == b,
            (Transpose(a0, a1), Transpose(b0, b1)) => a0 == b0 && a1 == b1,
            (Permute(a), Permute(b)) => a == b,
            (Flatten, Flatten) => true,
            (BroadcastTo(a), BroadcastTo(b)) => a == b,
            (Concat { axis: a }, Concat { axis: b }) => a == b,
            (
                Reduce {
                    op: oa,
                    axis: aa,
                    keepdim: ka,
                },
                Reduce {
                    op: ob,
                    axis: ab,
                    keepdim: kb,
                },
            ) => oa == ob && aa == ab && ka == kb,
            (ReduceAll(a), ReduceAll(b)) => a == b,
            (Softmax { axis: a }, Softmax { axis: b }) => a == b,
            (SoftmaxScaled { axis: a, scale: sa }, SoftmaxScaled { axis: b, scale: sb }) => {
                a == b && sa.to_bits() == sb.to_bits()
            }
            (LogSoftmax { axis: a }, LogSoftmax { axis: b }) => a == b,
            (
                LayerNorm {
                    normalized_shape: sa,
                    eps: ea,
                },
                LayerNorm {
                    normalized_shape: sb,
                    eps: eb,
                },
            ) => sa == sb && ea.to_bits() == eb.to_bits(),
            (
                RmsNorm {
                    normalized_shape: sa,
                    eps: ea,
                },
                RmsNorm {
                    normalized_shape: sb,
                    eps: eb,
                },
            ) => sa == sb && ea.to_bits() == eb.to_bits(),
            (Embedding, Embedding) => true,
            _ => false,
        }
    }
}

impl Eq for Op {}

impl Hash for Op {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Op::Input { name } => name.hash(state),
            Op::Const(_) => {}
            Op::Binary(b) => b.hash(state),
            Op::Unary(u) => u.hash(state),
            Op::Scalar(op, s) => {
                op.hash(state);
                s.to_bits().hash(state);
            }
            Op::Clip { min, max } => {
                min.to_bits().hash(state);
                max.to_bits().hash(state);
            }
            Op::FusedElem(e) => e.hash(state),
            Op::MatMul | Op::MatMulBias => {}
            Op::MatMulBiasAct { act } => act.hash(state),
            Op::Reshape(s) | Op::BroadcastTo(s) => s.hash(state),
            Op::Transpose(a, b) => {
                a.hash(state);
                b.hash(state);
            }
            Op::Permute(axes) => axes.hash(state),
            Op::Flatten => {}
            Op::Concat { axis } => axis.hash(state),
            Op::Reduce { op, axis, keepdim } => {
                op.hash(state);
                axis.hash(state);
                keepdim.hash(state);
            }
            Op::ReduceAll(op) => op.hash(state),
            Op::Softmax { axis } | Op::LogSoftmax { axis } => axis.hash(state),
            Op::SoftmaxScaled { axis, scale } => {
                axis.hash(state);
                scale.to_bits().hash(state);
            }
            Op::LayerNorm {
                normalized_shape,
                eps,
            }
            | Op::RmsNorm {
                normalized_shape,
                eps,
            } => {
                normalized_shape.hash(state);
                eps.to_bits().hash(state);
            }
            Op::Embedding => {}
        }
    }
}

/// Coarse classification used for statistics and kernel selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpCategory {
    Input,
    Const,
    Elementwise,
    FusedElementwise,
    MatMul,
    MatMulBias,
    Shape,
    Concat,
    Reduce,
    Softmax,
    Normalization,
    Embedding,
}

impl Op {
    pub fn category(&self) -> OpCategory {
        match self {
            Op::Input { .. } => OpCategory::Input,
            Op::Const(_) => OpCategory::Const,
            Op::Binary(_) | Op::Unary(_) | Op::Scalar(_, _) | Op::Clip { .. } => {
                OpCategory::Elementwise
            }
            Op::FusedElem(_) => OpCategory::FusedElementwise,
            Op::MatMul => OpCategory::MatMul,
            Op::MatMulBias | Op::MatMulBiasAct { .. } => OpCategory::MatMulBias,
            Op::Reshape(_)
            | Op::Transpose(_, _)
            | Op::Permute(_)
            | Op::Flatten
            | Op::BroadcastTo(_) => OpCategory::Shape,
            Op::Concat { .. } => OpCategory::Concat,
            Op::Reduce { .. } | Op::ReduceAll(_) => OpCategory::Reduce,
            Op::Softmax { .. } | Op::SoftmaxScaled { .. } | Op::LogSoftmax { .. } => {
                OpCategory::Softmax
            }
            Op::LayerNorm { .. } | Op::RmsNorm { .. } => OpCategory::Normalization,
            Op::Embedding => OpCategory::Embedding,
        }
    }

    /// Stable operation name (without parameters), used in diagnostics.
    pub fn op_name(&self) -> &'static str {
        match self {
            Op::Input { .. } => "input",
            Op::Const(_) => "const",
            Op::Binary(b) => b.name(),
            Op::Unary(u) => u.name(),
            Op::Scalar(op, _) => match op {
                ScalarOp::Add => "scalar_add",
                ScalarOp::Sub => "scalar_sub",
                ScalarOp::Mul => "scalar_mul",
                ScalarOp::Div => "scalar_div",
                ScalarOp::Pow => "scalar_pow",
            },
            Op::Clip { .. } => "clip",
            Op::FusedElem(_) => "fused",
            Op::MatMul => "matmul",
            Op::MatMulBias => "matmul_bias",
            Op::MatMulBiasAct { .. } => "matmul_bias_act",
            Op::Reshape(_) => "reshape",
            Op::Transpose(_, _) => "transpose",
            Op::Permute(_) => "permute",
            Op::Flatten => "flatten",
            Op::BroadcastTo(_) => "broadcast_to",
            Op::Concat { .. } => "concat",
            Op::Reduce { op, .. } => match op {
                ReduceOp::Sum => "reduce_sum",
                ReduceOp::Mean => "reduce_mean",
                ReduceOp::Max => "reduce_max",
                ReduceOp::Min => "reduce_min",
            },
            Op::ReduceAll(op) => match op {
                ReduceOp::Sum => "reduce_all_sum",
                ReduceOp::Mean => "reduce_all_mean",
                ReduceOp::Max => "reduce_all_max",
                ReduceOp::Min => "reduce_all_min",
            },
            Op::Softmax { .. } => "softmax",
            Op::SoftmaxScaled { .. } => "softmax_scaled",
            Op::LogSoftmax { .. } => "log_softmax",
            Op::LayerNorm { .. } => "layer_norm",
            Op::RmsNorm { .. } => "rms_norm",
            Op::Embedding => "embedding",
        }
    }

    /// True for pure arithmetic ops that can participate in elementwise fusion.
    pub fn is_fusible_elementwise(&self) -> bool {
        matches!(
            self,
            Op::Binary(_) | Op::Unary(_) | Op::Scalar(_, _) | Op::Clip { .. } | Op::FusedElem(_)
        )
    }
}

/// One node of a [`Graph`].
#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<NodeId>,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub device: Device,
    pub name: Option<String>,
}

fn infer_matmul_node(a: &Node, b: &Node) -> Result<(Vec<usize>, DType)> {
    if a.shape.is_empty() || b.shape.is_empty() {
        return Err(AigError::Shape(
            "matmul requires at least 1-D operands".to_string(),
        ));
    }
    let a_nd = a.shape.len();
    let b_nd = b.shape.len();
    let k = a.shape[a_nd - 1];
    let kb = if b_nd == 1 {
        b.shape[0]
    } else {
        b.shape[b_nd - 2]
    };
    if k != kb {
        return Err(AigError::Shape(format!(
            "matmul dimension mismatch: {:?} and {:?} (inner dimensions {} and {})",
            a.shape, b.shape, k, kb
        )));
    }
    let a_batch: &[usize] = if a_nd <= 2 { &[] } else { &a.shape[..a_nd - 2] };
    let b_batch: &[usize] = if b_nd <= 2 { &[] } else { &b.shape[..b_nd - 2] };
    let mut out = broadcast_shape(a_batch, b_batch)?;
    if a_nd != 1 {
        out.push(a.shape[a_nd - 2]);
    }
    if b_nd != 1 {
        out.push(b.shape[b_nd - 1]);
    }
    let p = promote_dtype(a.dtype, b.dtype);
    let dtype = if p == DType::Bool { DType::I64 } else { p };
    Ok((out, dtype))
}

/// Infer the output shape and dtype of `op` from its input nodes.
pub fn infer_node(op: &Op, inputs: &[&Node]) -> Result<(Vec<usize>, DType)> {
    let need = |n: usize| -> Result<()> {
        if inputs.len() != n {
            return Err(AigError::Invalid(format!(
                "op {} expects {} input(s), got {}",
                op.op_name(),
                n,
                inputs.len()
            )));
        }
        Ok(())
    };
    match op {
        Op::Input { .. } | Op::Const(_) => Err(AigError::Invalid(
            "input and const nodes carry their own shape and dtype".to_string(),
        )),
        Op::Binary(b) => {
            need(2)?;
            let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape)?;
            let (da, db) = (inputs[0].dtype, inputs[1].dtype);
            let dtype = match b {
                ElemBinary::Div | ElemBinary::Pow if !da.is_float() && !db.is_float() => DType::F64,
                _ => promote_dtype(da, db),
            };
            Ok((shape, dtype))
        }
        Op::Unary(u) => {
            need(1)?;
            Ok((inputs[0].shape.clone(), unary_dtype(*u, inputs[0].dtype)))
        }
        Op::Scalar(op, _) => {
            need(1)?;
            Ok((inputs[0].shape.clone(), scalar_dtype(*op, inputs[0].dtype)))
        }
        Op::Clip { .. } => {
            need(1)?;
            Ok((inputs[0].shape.clone(), inputs[0].dtype))
        }
        Op::FusedElem(expr) => {
            if inputs.is_empty() {
                return Err(AigError::Invalid(
                    "fused elementwise node requires at least one input".to_string(),
                ));
            }
            let mut shape = inputs[0].shape.clone();
            for inp in &inputs[1..] {
                shape = broadcast_shape(&shape, &inp.shape)?;
            }
            expr.validate(inputs.len())?;
            let dtypes: Vec<DType> = inputs.iter().map(|n| n.dtype).collect();
            Ok((shape, expr.dtype(&dtypes)))
        }
        Op::MatMul => {
            need(2)?;
            infer_matmul_node(inputs[0], inputs[1])
        }
        Op::MatMulBias => {
            need(3)?;
            let (mshape, mdtype) = infer_matmul_node(inputs[0], inputs[1])?;
            let shape = broadcast_shape(&mshape, &inputs[2].shape)?;
            let dtype = promote_dtype(mdtype, inputs[2].dtype);
            Ok((shape, dtype))
        }
        Op::MatMulBiasAct { act } => {
            need(3)?;
            let (mshape, mdtype) = infer_matmul_node(inputs[0], inputs[1])?;
            let shape = broadcast_shape(&mshape, &inputs[2].shape)?;
            let bias_dtype = promote_dtype(mdtype, inputs[2].dtype);
            Ok((shape, unary_dtype(*act, bias_dtype)))
        }
        Op::Reshape(shape) => {
            need(1)?;
            let numel: usize = inputs[0].shape.iter().product();
            let want: usize = shape.iter().product();
            if numel != want {
                return Err(AigError::Shape(format!(
                    "cannot reshape {:?} ({} elements) to {:?} ({} elements)",
                    inputs[0].shape, numel, shape, want
                )));
            }
            Ok((shape.clone(), inputs[0].dtype))
        }
        Op::Transpose(d0, d1) => {
            need(1)?;
            let ndim = inputs[0].shape.len();
            if *d0 >= ndim || *d1 >= ndim {
                return Err(AigError::Invalid(format!(
                    "transpose dimensions ({}, {}) out of range for rank {}",
                    d0, d1, ndim
                )));
            }
            let mut shape = inputs[0].shape.clone();
            shape.swap(*d0, *d1);
            Ok((shape, inputs[0].dtype))
        }
        Op::Permute(axes) => {
            need(1)?;
            let ndim = inputs[0].shape.len();
            if axes.len() != ndim {
                return Err(AigError::Invalid(format!(
                    "permute expects {} axes, got {}",
                    ndim,
                    axes.len()
                )));
            }
            let mut seen = vec![false; ndim];
            let mut shape = Vec::with_capacity(ndim);
            for &a in axes {
                if a >= ndim || seen[a] {
                    return Err(AigError::Invalid(format!(
                        "invalid permutation {:?} for rank {}",
                        axes, ndim
                    )));
                }
                seen[a] = true;
                shape.push(inputs[0].shape[a]);
            }
            Ok((shape, inputs[0].dtype))
        }
        Op::Flatten => {
            need(1)?;
            let numel: usize = inputs[0].shape.iter().product();
            Ok((vec![numel], inputs[0].dtype))
        }
        Op::BroadcastTo(target) => {
            need(1)?;
            let got = broadcast_shape(&inputs[0].shape, target)?;
            if &got != target {
                return Err(AigError::Shape(format!(
                    "cannot broadcast {:?} to {:?}",
                    inputs[0].shape, target
                )));
            }
            Ok((target.clone(), inputs[0].dtype))
        }
        Op::Concat { axis } => {
            if inputs.is_empty() {
                return Err(AigError::Invalid(
                    "concat requires at least one input".to_string(),
                ));
            }
            let ndim = inputs[0].shape.len();
            if ndim == 0 {
                return Err(AigError::Invalid("concat cannot join scalars".to_string()));
            }
            if *axis >= ndim {
                return Err(AigError::Invalid(format!(
                    "concat axis {} out of range for rank {}",
                    axis, ndim
                )));
            }
            let mut shape = inputs[0].shape.clone();
            shape[*axis] = 0;
            let mut dtype = inputs[0].dtype;
            for inp in inputs {
                if inp.shape.len() != ndim {
                    return Err(AigError::Shape(format!(
                        "concat rank mismatch: {:?} vs {:?}",
                        inputs[0].shape, inp.shape
                    )));
                }
                for d in 0..ndim {
                    if d != *axis && inp.shape[d] != inputs[0].shape[d] {
                        return Err(AigError::Shape(format!(
                            "concat shapes {:?} and {:?} differ outside axis {}",
                            inputs[0].shape, inp.shape, axis
                        )));
                    }
                }
                shape[*axis] += inp.shape[*axis];
                dtype = promote_dtype(dtype, inp.dtype);
            }
            Ok((shape, dtype))
        }
        Op::Reduce { op, axis, keepdim } => {
            need(1)?;
            let shape_in = &inputs[0].shape;
            if *axis >= shape_in.len() {
                return Err(AigError::Invalid(format!(
                    "reduce axis {} out of range for rank {}",
                    axis,
                    shape_in.len()
                )));
            }
            let mut shape = Vec::with_capacity(shape_in.len());
            for (d, &s) in shape_in.iter().enumerate() {
                if d == *axis {
                    if *keepdim {
                        shape.push(1);
                    }
                } else {
                    shape.push(s);
                }
            }
            let dt = inputs[0].dtype;
            let dtype = match op {
                ReduceOp::Sum => {
                    if dt.is_float() {
                        dt
                    } else {
                        DType::I64
                    }
                }
                ReduceOp::Mean => {
                    if dt.is_float() {
                        dt
                    } else {
                        DType::F64
                    }
                }
                ReduceOp::Max | ReduceOp::Min => dt,
            };
            Ok((shape, dtype))
        }
        Op::ReduceAll(op) => {
            need(1)?;
            let dt = inputs[0].dtype;
            let dtype = match op {
                ReduceOp::Sum => {
                    if dt.is_float() {
                        dt
                    } else {
                        DType::I64
                    }
                }
                ReduceOp::Mean => {
                    if dt.is_float() {
                        dt
                    } else {
                        DType::F64
                    }
                }
                ReduceOp::Max | ReduceOp::Min => {
                    if dt.is_float() {
                        dt
                    } else {
                        DType::F64
                    }
                }
            };
            Ok((Vec::new(), dtype))
        }
        Op::Softmax { axis } | Op::SoftmaxScaled { axis, .. } | Op::LogSoftmax { axis } => {
            need(1)?;
            let ndim = inputs[0].shape.len();
            if ndim == 0 || *axis >= ndim {
                return Err(AigError::Invalid(format!(
                    "softmax axis {} out of range for rank {}",
                    axis, ndim
                )));
            }
            let dt = inputs[0].dtype;
            Ok((
                inputs[0].shape.clone(),
                if dt.is_float() { dt } else { DType::F32 },
            ))
        }
        Op::LayerNorm {
            normalized_shape,
            eps,
        } => {
            if inputs.is_empty() || inputs.len() > 3 {
                return Err(AigError::Invalid(format!(
                    "layer_norm expects 1 to 3 inputs (x[, weight[, bias]]), got {}",
                    inputs.len()
                )));
            }
            if !eps.is_finite() || *eps < 0.0 {
                return Err(AigError::Invalid(format!(
                    "layer_norm eps must be finite and non-negative, got {}",
                    eps
                )));
            }
            let group = check_norm_tail(&inputs[0].shape, normalized_shape)?;
            for extra in &inputs[1..] {
                let n: usize = extra.shape.iter().product();
                if n != group {
                    return Err(AigError::Shape(format!(
                        "layer_norm parameter has {} elements, expected {}",
                        n, group
                    )));
                }
            }
            let dt = inputs[0].dtype;
            Ok((
                inputs[0].shape.clone(),
                if dt.is_float() { dt } else { DType::F32 },
            ))
        }
        Op::RmsNorm {
            normalized_shape,
            eps,
        } => {
            if inputs.is_empty() || inputs.len() > 2 {
                return Err(AigError::Invalid(format!(
                    "rms_norm expects 1 or 2 inputs (x[, weight]), got {}",
                    inputs.len()
                )));
            }
            if !eps.is_finite() || *eps < 0.0 {
                return Err(AigError::Invalid(format!(
                    "rms_norm eps must be finite and non-negative, got {}",
                    eps
                )));
            }
            let group = check_norm_tail(&inputs[0].shape, normalized_shape)?;
            if inputs.len() == 2 {
                let n: usize = inputs[1].shape.iter().product();
                if n != group {
                    return Err(AigError::Shape(format!(
                        "rms_norm weight has {} elements, expected {}",
                        n, group
                    )));
                }
            }
            let dt = inputs[0].dtype;
            Ok((
                inputs[0].shape.clone(),
                if dt.is_float() { dt } else { DType::F32 },
            ))
        }
        Op::Embedding => {
            need(2)?;
            let weight = &inputs[0];
            let indices = &inputs[1];
            if weight.shape.len() < 2 {
                return Err(AigError::Shape(format!(
                    "embedding weight must be at least 2-D, got {:?}",
                    weight.shape
                )));
            }
            let mut shape = indices.shape.clone();
            shape.extend_from_slice(&weight.shape[1..]);
            Ok((shape, weight.dtype))
        }
    }
}

fn check_norm_tail(shape: &[usize], normalized_shape: &[usize]) -> Result<usize> {
    if normalized_shape.is_empty() || normalized_shape.len() > shape.len() {
        return Err(AigError::Shape(format!(
            "normalized_shape {:?} is incompatible with input shape {:?}",
            normalized_shape, shape
        )));
    }
    let lead = shape.len() - normalized_shape.len();
    if &shape[lead..] != normalized_shape {
        return Err(AigError::Shape(format!(
            "input tail {:?} does not match normalized_shape {:?}",
            &shape[lead..],
            normalized_shape
        )));
    }
    Ok(normalized_shape.iter().product())
}

/// Summary of a graph's contents.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    pub nodes: usize,
    pub inputs: usize,
    pub constants: usize,
    pub elementwise: usize,
    pub fused: usize,
    pub matmuls: usize,
    pub matmul_biases: usize,
    pub shape_ops: usize,
    pub concat: usize,
    pub reductions: usize,
    pub softmax: usize,
    pub normalizations: usize,
    pub embeddings: usize,
    pub const_bytes: usize,
}

/// A static-shape tensor dataflow graph.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Option<Node>>,
    pub outputs: Vec<NodeId>,
}

impl Graph {
    pub fn new() -> Graph {
        Graph {
            nodes: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// Declare a named graph input.
    pub fn input(&mut self, name: &str, shape: &[usize], dtype: DType) -> Result<NodeId> {
        if self
            .nodes
            .iter()
            .flatten()
            .any(|n| matches!(&n.op, Op::Input { name: nm } if nm == name))
        {
            return Err(AigError::Invalid(format!(
                "duplicate input name '{}'",
                name
            )));
        }
        let id = self.nodes.len();
        self.nodes.push(Some(Node {
            op: Op::Input {
                name: name.to_string(),
            },
            inputs: Vec::new(),
            shape: shape.to_vec(),
            dtype,
            device: Device::Cpu,
            name: Some(name.to_string()),
        }));
        Ok(id)
    }

    /// Add a constant tensor node.
    pub fn constant(&mut self, tensor: Tensor) -> NodeId {
        let id = self.nodes.len();
        let shape = tensor.shape().to_vec();
        let dtype = tensor.dtype();
        let device = tensor.device();
        self.nodes.push(Some(Node {
            op: Op::Const(tensor),
            inputs: Vec::new(),
            shape,
            dtype,
            device,
            name: None,
        }));
        id
    }

    fn node_ref(&self, id: NodeId) -> Result<&Node> {
        self.nodes
            .get(id)
            .and_then(|n| n.as_ref())
            .ok_or_else(|| AigError::Invalid(format!("node {} does not exist", id)))
    }

    /// Add a generic node, inferring its shape, dtype and device.
    pub fn add(&mut self, op: Op, inputs: &[NodeId]) -> Result<NodeId> {
        let mut refs = Vec::with_capacity(inputs.len());
        for &i in inputs {
            refs.push(self.node_ref(i)?);
        }
        let (shape, dtype) = infer_node(&op, &refs)?;
        let device = refs
            .iter()
            .map(|n| n.device)
            .find(|d| *d != Device::Cpu)
            .unwrap_or(Device::Cpu);
        let id = self.nodes.len();
        self.nodes.push(Some(Node {
            op,
            inputs: inputs.to_vec(),
            shape,
            dtype,
            device,
            name: None,
        }));
        Ok(id)
    }

    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id).and_then(|n| n.as_ref())
    }

    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(id).and_then(|n| n.as_mut())
    }

    pub fn set_name(&mut self, id: NodeId, name: &str) -> Result<()> {
        self.node_mut(id)
            .ok_or_else(|| AigError::Invalid(format!("node {} does not exist", id)))?
            .name = Some(name.to_string());
        Ok(())
    }

    /// Live node ids in topological (creation) order.
    pub fn live_ids(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.as_ref().map(|_| i))
            .collect()
    }

    /// Input nodes in declaration order.
    pub fn input_ids(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| match n {
                Some(Node {
                    op: Op::Input { .. },
                    ..
                }) => Some(i),
                _ => None,
            })
            .collect()
    }

    /// Set the graph outputs, validating that all ids are live.
    pub fn set_outputs(&mut self, outputs: &[NodeId]) -> Result<()> {
        if outputs.is_empty() {
            return Err(AigError::Invalid(
                "a graph must have at least one output".to_string(),
            ));
        }
        for &id in outputs {
            self.node_ref(id)?;
        }
        self.outputs = outputs.to_vec();
        Ok(())
    }

    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    // ---- convenience builders -------------------------------------------------

    pub fn binary(&mut self, op: ElemBinary, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.add(Op::Binary(op), &[a, b])
    }
    pub fn add_op(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.binary(ElemBinary::Add, a, b)
    }
    pub fn sub_op(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.binary(ElemBinary::Sub, a, b)
    }
    pub fn mul_op(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.binary(ElemBinary::Mul, a, b)
    }
    pub fn div_op(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.binary(ElemBinary::Div, a, b)
    }
    pub fn unary(&mut self, op: ElemUnary, a: NodeId) -> Result<NodeId> {
        self.add(Op::Unary(op), &[a])
    }
    pub fn scalar(&mut self, op: ScalarOp, a: NodeId, s: f64) -> Result<NodeId> {
        self.add(Op::Scalar(op, s), &[a])
    }
    pub fn clip(&mut self, a: NodeId, min: f64, max: f64) -> Result<NodeId> {
        self.add(Op::Clip { min, max }, &[a])
    }
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.add(Op::MatMul, &[a, b])
    }
    /// Fused `matmul(a, b)` followed by a broadcast add of `bias`.
    pub fn matmul_bias(&mut self, a: NodeId, b: NodeId, bias: NodeId) -> Result<NodeId> {
        self.add(Op::MatMulBias, &[a, b, bias])
    }
    /// Fused `act(matmul_bias(a, b, bias))`, bit-identical to the unfused
    /// `matmul_bias` followed by `unary(act)`.
    pub fn matmul_bias_act(
        &mut self,
        a: NodeId,
        b: NodeId,
        bias: NodeId,
        act: ElemUnary,
    ) -> Result<NodeId> {
        self.add(Op::MatMulBiasAct { act }, &[a, b, bias])
    }
    pub fn reshape(&mut self, a: NodeId, shape: &[usize]) -> Result<NodeId> {
        self.add(Op::Reshape(shape.to_vec()), &[a])
    }
    pub fn transpose(&mut self, a: NodeId, d0: usize, d1: usize) -> Result<NodeId> {
        self.add(Op::Transpose(d0, d1), &[a])
    }
    pub fn permute(&mut self, a: NodeId, axes: &[usize]) -> Result<NodeId> {
        self.add(Op::Permute(axes.to_vec()), &[a])
    }
    pub fn flatten(&mut self, a: NodeId) -> Result<NodeId> {
        self.add(Op::Flatten, &[a])
    }
    pub fn broadcast_to(&mut self, a: NodeId, shape: &[usize]) -> Result<NodeId> {
        self.add(Op::BroadcastTo(shape.to_vec()), &[a])
    }
    pub fn concat(&mut self, inputs: &[NodeId], axis: usize) -> Result<NodeId> {
        self.add(Op::Concat { axis }, inputs)
    }
    pub fn reduce(
        &mut self,
        op: ReduceOp,
        a: NodeId,
        axis: usize,
        keepdim: bool,
    ) -> Result<NodeId> {
        self.add(Op::Reduce { op, axis, keepdim }, &[a])
    }
    pub fn reduce_all(&mut self, op: ReduceOp, a: NodeId) -> Result<NodeId> {
        self.add(Op::ReduceAll(op), &[a])
    }
    pub fn softmax(&mut self, a: NodeId, axis: usize) -> Result<NodeId> {
        self.add(Op::Softmax { axis }, &[a])
    }
    /// Softmax of `a * scale` along `axis`, fused into one op.
    pub fn softmax_scaled(&mut self, a: NodeId, axis: usize, scale: f64) -> Result<NodeId> {
        self.add(Op::SoftmaxScaled { axis, scale }, &[a])
    }
    pub fn log_softmax(&mut self, a: NodeId, axis: usize) -> Result<NodeId> {
        self.add(Op::LogSoftmax { axis }, &[a])
    }
    pub fn layer_norm(
        &mut self,
        x: NodeId,
        weight: Option<NodeId>,
        bias: Option<NodeId>,
        normalized_shape: &[usize],
        eps: f64,
    ) -> Result<NodeId> {
        let mut inputs = vec![x];
        if let Some(w) = weight {
            inputs.push(w);
        } else if bias.is_some() {
            return Err(AigError::Invalid(
                "layer_norm bias requires a weight input".to_string(),
            ));
        }
        if let Some(b) = bias {
            inputs.push(b);
        }
        self.add(
            Op::LayerNorm {
                normalized_shape: normalized_shape.to_vec(),
                eps,
            },
            &inputs,
        )
    }
    pub fn rms_norm(
        &mut self,
        x: NodeId,
        weight: Option<NodeId>,
        normalized_shape: &[usize],
        eps: f64,
    ) -> Result<NodeId> {
        let mut inputs = vec![x];
        if let Some(w) = weight {
            inputs.push(w);
        }
        self.add(
            Op::RmsNorm {
                normalized_shape: normalized_shape.to_vec(),
                eps,
            },
            &inputs,
        )
    }
    pub fn embedding(&mut self, weight: NodeId, indices: NodeId) -> Result<NodeId> {
        self.add(Op::Embedding, &[weight, indices])
    }

    // ---- device handling -------------------------------------------------------

    /// Assign a target device to every live node.  Execution validates the
    /// device against the compiled-in backends; a CUDA graph fails explicitly
    /// instead of running on the CPU.
    pub fn set_device(&mut self, device: Device) {
        for node in self.nodes.iter_mut().flatten() {
            node.device = device;
        }
    }

    /// Verify that every live node's device can actually execute.  CPU is
    /// always available; CUDA is reported unavailable with the probe reason.
    pub fn validate_device(&self) -> Result<()> {
        // Walk the node slots directly: hot path of every execution, so avoid
        // materialising `live_ids()` just to iterate.
        for (id, node) in self.nodes.iter().enumerate() {
            let Some(node) = node.as_ref() else {
                continue;
            };
            match node.device {
                Device::Cpu => {}
                Device::Cuda(i) => {
                    let probe = nyx_tensor::probe_cuda();
                    if !probe.available {
                        return Err(AigError::DeviceUnavailable(format!(
                            "node {} ({}) requests cuda:{}: {}",
                            id,
                            node.op.op_name(),
                            i,
                            probe.reason
                        )));
                    }
                    return Err(AigError::DeviceUnavailable(format!(
                        "node {} ({}) requests cuda:{}: this nyx_aig build has no CUDA kernel backend",
                        id,
                        node.op.op_name(),
                        i
                    )));
                }
            }
        }
        Ok(())
    }

    // ---- validation and stats ---------------------------------------------------

    /// Validate topology, shapes and dtypes of every live node.
    pub fn validate(&self) -> Result<()> {
        if self.outputs.is_empty() {
            return Err(AigError::Invalid(
                "graph has no outputs; call set_outputs before validating".to_string(),
            ));
        }
        for id in self.live_ids() {
            let node = self.nodes[id].as_ref().unwrap();
            for &src in &node.inputs {
                if src >= id {
                    return Err(AigError::Invalid(format!(
                        "node {} ({}) consumes node {} which is not earlier in topological order",
                        id,
                        node.op.op_name(),
                        src
                    )));
                }
                if self.node(src).is_none() {
                    return Err(AigError::Invalid(format!(
                        "node {} ({}) consumes missing node {}",
                        id,
                        node.op.op_name(),
                        src
                    )));
                }
            }
            match &node.op {
                Op::Input { name } => {
                    if name.is_empty() {
                        return Err(AigError::Invalid(format!("input node {} has no name", id)));
                    }
                }
                Op::Const(t) => {
                    if t.shape() != node.shape.as_slice() || t.dtype() != node.dtype {
                        return Err(AigError::Invalid(format!(
                            "constant node {} shape/dtype does not match its tensor",
                            id
                        )));
                    }
                }
                op => {
                    let mut refs = Vec::with_capacity(node.inputs.len());
                    for &src in &node.inputs {
                        refs.push(self.node(src).unwrap());
                    }
                    let (shape, dtype) = infer_node(op, &refs)?;
                    if shape != node.shape || dtype != node.dtype {
                        return Err(AigError::Invalid(format!(
                            "node {} ({}) has stored shape {:?} dtype {} but inference gives {:?} {}",
                            id,
                            op.op_name(),
                            node.shape,
                            node.dtype,
                            shape,
                            dtype
                        )));
                    }
                }
            }
        }
        for &o in &self.outputs {
            if self.node(o).is_none() {
                return Err(AigError::Invalid(format!("output node {} is missing", o)));
            }
        }
        Ok(())
    }

    pub fn stats(&self) -> GraphStats {
        let mut s = GraphStats::default();
        for node in self.nodes.iter().flatten() {
            s.nodes += 1;
            match node.op.category() {
                OpCategory::Input => s.inputs += 1,
                OpCategory::Const => {
                    s.constants += 1;
                    s.const_bytes += node.shape.iter().product::<usize>() * node.dtype.itemsize();
                }
                OpCategory::Elementwise => s.elementwise += 1,
                OpCategory::FusedElementwise => s.fused += 1,
                OpCategory::MatMul => s.matmuls += 1,
                OpCategory::MatMulBias => s.matmul_biases += 1,
                OpCategory::Shape => s.shape_ops += 1,
                OpCategory::Concat => s.concat += 1,
                OpCategory::Reduce => s.reductions += 1,
                OpCategory::Softmax => s.softmax += 1,
                OpCategory::Normalization => s.normalizations += 1,
                OpCategory::Embedding => s.embeddings += 1,
            }
        }
        s
    }

    /// Number of live nodes.
    pub fn len(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Graph ({} live nodes, outputs {:?})",
            self.len(),
            self.outputs
        )?;
        for id in self.live_ids() {
            let n = self.nodes[id].as_ref().unwrap();
            write!(f, "  %{} = {}(", id, n.op.op_name())?;
            for (i, inp) in n.inputs.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "%{}", inp)?;
            }
            writeln!(f, ") : {:?} {}", n.shape, n.dtype)?;
        }
        Ok(())
    }
}
