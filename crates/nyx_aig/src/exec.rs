//! Reference interpreter for the AI graph IR.
//!
//! Every non-fused node calls the corresponding `nyx_tensor` kernel, so the
//! interpreter has exactly the same numerical semantics as hand-written tensor
//! code.  Fused elementwise nodes evaluate their inline expression in `f64`
//! over broadcast inputs in a single pass and round once to the output dtype,
//! so they can differ from the unfused chain only by intermediate rounding.

use nyx_tensor::{
    clamp, concat, embedding, erf_approx, gelu, layer_norm, log_softmax, matmul, rms_norm,
    scalar_op, sigmoid, silu, softmax, tanh, DType, Device, Tensor,
};

use crate::ir::{ElemBinary, ElemExpr, ElemUnary, Graph, Op, ReduceOp, ScalarOp};
use crate::{AigError, Result};

/// Counters collected while executing a graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExecutionStats {
    /// Nodes whose kernel ran (inputs and constants excluded).
    pub nodes_executed: usize,
    /// Intermediate buffers released after their last consumer (when
    /// liveness-based release is enabled).
    pub values_released: usize,
    /// Bytes produced by executed non-input, non-constant nodes.
    pub intermediate_bytes: usize,
    /// Peak bytes of simultaneously live intermediate buffers.
    pub peak_live_bytes: usize,
    /// Number of fused elementwise nodes executed.
    pub fused_nodes: usize,
}

/// Interpreter with liveness-based release of dead intermediates.
#[derive(Clone, Debug)]
pub struct Executor {
    /// When true, an intermediate value is dropped as soon as its last
    /// consumer has run, which lowers peak memory for graphs with long
    /// elementwise chains.
    pub release_dead: bool,
    pub stats: ExecutionStats,
}

impl Default for Executor {
    fn default() -> Self {
        Executor::new()
    }
}

impl Executor {
    pub fn new() -> Executor {
        Executor {
            release_dead: true,
            stats: ExecutionStats::default(),
        }
    }

    /// Execute `graph` on `inputs` (one tensor per input node, in declaration
    /// order).  The graph must already be validated.
    pub fn run(&mut self, graph: &Graph, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        graph.validate_device()?;
        let input_ids = graph.input_ids();
        if input_ids.len() != inputs.len() {
            return Err(AigError::InputMismatch(format!(
                "graph expects {} input(s) {:?}, got {}",
                input_ids.len(),
                input_names(graph, &input_ids),
                inputs.len()
            )));
        }
        let nnodes = graph.nodes.len();
        let mut values: Vec<Option<Tensor>> = vec![None; nnodes];
        // Position the input tensor for each input node.
        let mut input_pos = 0usize;
        for &id in &input_ids {
            let node = graph.node(id).unwrap();
            let t = &inputs[input_pos];
            input_pos += 1;
            let name = match &node.op {
                Op::Input { name } => name.as_str(),
                _ => "",
            };
            if t.shape() != node.shape.as_slice() || t.dtype() != node.dtype {
                return Err(AigError::InputMismatch(format!(
                    "input '{}' expects shape {:?} dtype {}, got shape {:?} dtype {}",
                    name,
                    node.shape,
                    node.dtype,
                    t.shape(),
                    t.dtype()
                )));
            }
            if t.device() != Device::Cpu {
                return Err(AigError::DeviceUnavailable(format!(
                    "input '{}' lives on {} but this build executes on CPU only",
                    name,
                    t.device().name()
                )));
            }
            values[id] = Some(t.clone());
        }

        // Last use of every node, in node-id (topological) order.  Graph
        // outputs are never released.
        let mut last_use = vec![0usize; nnodes];
        for id in graph.live_ids() {
            let node = graph.node(id).unwrap();
            for &src in &node.inputs {
                if id > last_use[src] {
                    last_use[src] = id;
                }
            }
        }
        for &o in graph.outputs() {
            last_use[o] = usize::MAX;
        }
        let is_output = {
            let mut v = vec![false; nnodes];
            for &o in graph.outputs() {
                v[o] = true;
            }
            v
        };

        self.stats = ExecutionStats::default();
        let mut live_bytes: usize = 0;

        for id in graph.live_ids() {
            let node = graph.node(id).unwrap();
            match &node.op {
                Op::Input { .. } => {}
                Op::Const(t) => {
                    values[id] = Some(t.clone());
                }
                op => {
                    let mut args: Vec<Tensor> = Vec::with_capacity(node.inputs.len());
                    for &src in &node.inputs {
                        match &values[src] {
                            Some(t) => args.push(t.clone()),
                            None => {
                                return Err(AigError::Invalid(format!(
                                    "internal error: value of node {} was released before use by node {}",
                                    src, id
                                )))
                            }
                        }
                    }
                    let out = execute_checked(op, &args, &node.shape, node.dtype)?;
                    let bytes = node.shape.iter().product::<usize>() * node.dtype.itemsize();
                    self.stats.nodes_executed += 1;
                    self.stats.intermediate_bytes += bytes;
                    if matches!(op, Op::FusedElem(_)) {
                        self.stats.fused_nodes += 1;
                    }
                    live_bytes += bytes;
                    if live_bytes > self.stats.peak_live_bytes {
                        self.stats.peak_live_bytes = live_bytes;
                    }
                    values[id] = Some(out);
                    // Release inputs whose last consumer just ran.
                    for &src in &node.inputs {
                        if last_use[src] == id
                            && !is_output[src]
                            && values[src].is_some()
                            && !matches!(graph.node(src).unwrap().op, Op::Const(_))
                        {
                            if self.release_dead {
                                values[src] = None;
                                self.stats.values_released += 1;
                                let sb = graph.node(src).unwrap().shape.iter().product::<usize>()
                                    * graph.node(src).unwrap().dtype.itemsize();
                                if !matches!(graph.node(src).unwrap().op, Op::Input { .. }) {
                                    live_bytes = live_bytes.saturating_sub(sb);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut outs = Vec::with_capacity(graph.outputs().len());
        for &o in graph.outputs() {
            match &values[o] {
                Some(t) => outs.push(t.clone()),
                None => {
                    return Err(AigError::Invalid(format!(
                        "output node {} was released before returning",
                        o
                    )))
                }
            }
        }
        Ok(outs)
    }
}

fn input_names(graph: &Graph, ids: &[usize]) -> Vec<String> {
    ids.iter()
        .map(|&id| match &graph.node(id).unwrap().op {
            Op::Input { name } => name.clone(),
            _ => String::new(),
        })
        .collect()
}

/// Validate and execute a graph with a fresh [`Executor`].
///
/// When `NYXO_AIG_BACKEND=uir` is set the graph is lowered to the unified
/// typed SSA IR, verified, optimized by the shared UIR optimizer and executed
/// by the UIR interpreter; otherwise the legacy AIG executor runs it.  Both
/// paths share the same input validation errors and tensor kernels.
pub fn run_graph(graph: &Graph, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    if crate::uir_bridge::uir_backend_requested() {
        return crate::uir_bridge::run_graph_via_uir(graph, inputs);
    }
    graph.validate()?;
    let mut ex = Executor::new();
    ex.run(graph, inputs)
}

/// Execute one operation on materialised inputs and validate the result's
/// shape and dtype against the inferred ones.
pub fn run_node(
    op: &Op,
    inputs: &[Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    if let Op::Input { name } = op {
        return Err(AigError::MissingInput(name.clone()));
    }
    execute_checked(op, inputs, out_shape, out_dtype)
}

fn execute_checked(
    op: &Op,
    args: &[Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let out = execute(op, args, out_shape, out_dtype)?;
    if out.shape() != out_shape || out.dtype() != out_dtype {
        return Err(AigError::Invalid(format!(
            "kernel for {} produced shape {:?} dtype {} but the graph inferred shape {:?} dtype {}",
            op.op_name(),
            out.shape(),
            out.dtype(),
            out_shape,
            out_dtype
        )));
    }
    Ok(out)
}

/// Execute a single op without the post-condition check (used by constant
/// folding where the expected shape/dtype come from the node itself).
pub(crate) fn execute(
    op: &Op,
    args: &[Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    if let Some(bad) = args.iter().find(|t| t.device() != Device::Cpu) {
        return Err(AigError::DeviceUnavailable(format!(
            "operand lives on {}; this nyx_aig build executes on CPU only",
            bad.device().name()
        )));
    }
    let t = match op {
        Op::Input { name } => return Err(AigError::MissingInput(name.clone())),
        Op::Const(t) => t.clone(),
        Op::Binary(b) => nyx_tensor::ops::binary_op(&args[0], &args[1], b.to_tensor_op())?,
        Op::Unary(u) => match u {
            ElemUnary::Neg => nyx_tensor::neg(&args[0])?,
            ElemUnary::Abs => nyx_tensor::abs(&args[0])?,
            ElemUnary::Sqrt => nyx_tensor::sqrt(&args[0])?,
            ElemUnary::Exp => nyx_tensor::exp(&args[0])?,
            ElemUnary::Log => nyx_tensor::log(&args[0])?,
            ElemUnary::Tanh => tanh(&args[0])?,
            ElemUnary::Sigmoid => sigmoid(&args[0])?,
            ElemUnary::Relu => nyx_tensor::relu(&args[0])?,
            ElemUnary::Gelu => gelu(&args[0], false)?,
            ElemUnary::Silu => silu(&args[0])?,
        },
        Op::Scalar(sop, s) => scalar_op(&args[0], *s, sop.to_tensor_op())?,
        Op::Clip { min, max } => clamp(&args[0], *min, *max)?,
        Op::FusedElem(expr) => eval_fused(expr, args, out_shape, out_dtype)?,
        Op::MatMul => matmul(&args[0], &args[1])?,
        Op::Reshape(shape) => args[0].reshape(shape)?,
        Op::Transpose(d0, d1) => args[0].transpose(*d0, *d1)?,
        Op::Permute(axes) => args[0].permute(axes)?,
        Op::Flatten => {
            let n: usize = args[0].shape().iter().product();
            args[0].reshape(&[n])?
        }
        Op::BroadcastTo(shape) => args[0].broadcast_to(shape)?,
        Op::Concat { axis } => concat(args, *axis as isize)?,
        Op::Reduce { op, axis, keepdim } => match op {
            ReduceOp::Sum => nyx_tensor::sum_axis(&args[0], *axis, *keepdim)?,
            ReduceOp::Mean => nyx_tensor::mean_axis(&args[0], *axis, *keepdim)?,
            ReduceOp::Max => nyx_tensor::max_axis(&args[0], *axis, *keepdim)?,
            ReduceOp::Min => nyx_tensor::min_axis(&args[0], *axis, *keepdim)?,
        },
        Op::ReduceAll(op) => match op {
            ReduceOp::Sum => nyx_tensor::sum_all(&args[0])?,
            ReduceOp::Mean => nyx_tensor::mean_all(&args[0])?,
            ReduceOp::Max => Tensor::scalar(nyx_tensor::max_all(&args[0])?, out_dtype),
            ReduceOp::Min => Tensor::scalar(nyx_tensor::min_all(&args[0])?, out_dtype),
        },
        Op::Softmax { axis } => softmax(&args[0], *axis as isize)?,
        Op::LogSoftmax { axis } => log_softmax(&args[0], *axis as isize)?,
        Op::LayerNorm {
            normalized_shape,
            eps,
        } => {
            let w = args.get(1);
            let b = args.get(2);
            layer_norm(&args[0], normalized_shape, w, b, *eps)?
        }
        Op::RmsNorm {
            normalized_shape,
            eps,
        } => rms_norm(&args[0], normalized_shape, args.get(1), *eps)?,
        Op::Embedding => embedding(&args[0], &args[1])?,
    };
    Ok(t)
}

fn stable_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(crate) fn apply_unary(op: ElemUnary, x: f64) -> f64 {
    match op {
        ElemUnary::Neg => -x,
        ElemUnary::Abs => x.abs(),
        ElemUnary::Sqrt => x.sqrt(),
        ElemUnary::Exp => x.exp(),
        ElemUnary::Log => x.ln(),
        ElemUnary::Tanh => x.tanh(),
        ElemUnary::Sigmoid => stable_sigmoid(x),
        ElemUnary::Relu => {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        ElemUnary::Gelu => {
            // Matches `nyx_tensor::gelu(x, false)`: exact erf form.
            0.5 * x * (1.0 + erf_approx(x / std::f64::consts::SQRT_2))
        }
        ElemUnary::Silu => x * stable_sigmoid(x),
    }
}

#[inline]
pub(crate) fn apply_binary(op: ElemBinary, x: f64, y: f64) -> f64 {
    match op {
        ElemBinary::Add => x + y,
        ElemBinary::Sub => x - y,
        ElemBinary::Mul => x * y,
        ElemBinary::Div => x / y,
        ElemBinary::Pow => x.powf(y),
        ElemBinary::Max => x.max(y),
        ElemBinary::Min => x.min(y),
    }
}

#[inline]
pub(crate) fn apply_scalar(op: ScalarOp, x: f64, s: f64) -> f64 {
    match op {
        ScalarOp::Add => x + s,
        ScalarOp::Sub => x - s,
        ScalarOp::Mul => x * s,
        ScalarOp::Div => x / s,
        ScalarOp::Pow => x.powf(s),
    }
}

#[inline]
fn eval_expr(e: &ElemExpr, bufs: &[Vec<f64>], offsets: &[usize]) -> f64 {
    match e {
        ElemExpr::Input(i) => bufs[*i][offsets[*i]],
        ElemExpr::Const(v) => *v,
        ElemExpr::Binary(op, a, b) => apply_binary(
            *op,
            eval_expr(a, bufs, offsets),
            eval_expr(b, bufs, offsets),
        ),
        ElemExpr::Unary(op, a) => apply_unary(*op, eval_expr(a, bufs, offsets)),
        ElemExpr::Scalar(op, s, a) => apply_scalar(*op, eval_expr(a, bufs, offsets), *s),
        ElemExpr::Clip(a, lo, hi) => eval_expr(a, bufs, offsets).max(*lo).min(*hi),
    }
}

/// Evaluate a fused elementwise expression in one pass over the broadcast
/// output shape, without allocating intermediate buffers.
fn eval_fused(
    expr: &ElemExpr,
    args: &[Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let n: usize = out_shape.iter().product();
    if n == 0 {
        return Ok(Tensor::zeros(out_shape, out_dtype));
    }
    let ndim = out_shape.len();
    let bufs: Vec<Vec<f64>> = args.iter().map(|t| t.to_vec_f64()).collect();

    enum Access {
        Direct,
        Scalar,
        Strided(Vec<usize>),
    }
    let mut access = Vec::with_capacity(args.len());
    for t in args {
        if t.shape() == out_shape {
            access.push(Access::Direct);
        } else if t.numel() == 1 {
            access.push(Access::Scalar);
        } else {
            let lead = ndim - t.ndim();
            let in_strides = nyx_tensor::contiguous_strides(t.shape());
            let mut st = vec![0usize; ndim];
            for d in 0..t.ndim() {
                let od = lead + d;
                st[od] = if t.shape()[d] == out_shape[od] {
                    in_strides[d]
                } else {
                    0
                };
            }
            access.push(Access::Strided(st));
        }
    }
    let all_direct = access.iter().all(|a| matches!(a, Access::Direct));

    let mut out = vec![0.0f64; n];
    let mut offsets = vec![0usize; args.len()];
    let mut idx = vec![0usize; ndim];
    for flat in 0..n {
        if all_direct {
            for o in offsets.iter_mut() {
                *o = flat;
            }
        } else {
            for (i, a) in access.iter().enumerate() {
                offsets[i] = match a {
                    Access::Direct => flat,
                    Access::Scalar => 0,
                    Access::Strided(st) => {
                        let mut off = 0usize;
                        for d in 0..ndim {
                            off += idx[d] * st[d];
                        }
                        off
                    }
                };
            }
        }
        out[flat] = eval_expr(expr, &bufs, &offsets);
        if !all_direct {
            for d in (0..ndim).rev() {
                idx[d] += 1;
                if idx[d] < out_shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    }
    Ok(Tensor::from_slice_with_dtype(out_shape, &out, out_dtype)?)
}
