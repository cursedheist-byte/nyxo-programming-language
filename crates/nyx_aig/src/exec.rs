//! Reference interpreter for the AI graph IR.
//!
//! Every non-fused node calls the corresponding `nyx_tensor` kernel, so the
//! interpreter has exactly the same numerical semantics as hand-written tensor
//! code.  Fused elementwise nodes share the UIR evaluator: all-F32 expressions
//! (F32 operands/result, no embedded `Const`) run every operation in F32 with
//! the unfused per-op kernels and are bit-identical to the unfused chain;
//! other expressions evaluate in `f64` over broadcast inputs and round once to
//! the output dtype.

use nyx_tensor::{
    clamp, concat, embedding, gelu, layer_norm, log_softmax, matmul, rms_norm, scalar_op, sigmoid,
    silu, softmax, softmax_scaled, tanh, DType, Device, F32UnaryOp, Tensor,
};

use crate::ir::{ElemExpr, ElemUnary, Graph, Op, ReduceOp};
use crate::plan::InputSpec;
use crate::{AigError, Result};

// ---------------------------------------------------------------------------
// Prepared legacy execution plan
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ReleaseInfo {
    src: usize,
    /// True when the released value was produced by a graph op (and was
    /// therefore part of the live intermediate-byte total); inputs are
    /// released without changing `live_bytes`.
    intermediate: bool,
    bytes: usize,
}

#[derive(Clone, Debug)]
struct NodeMeta {
    bytes: usize,
    fused: bool,
    /// Inputs whose last consumer is this node, deduplicated, excluding
    /// outputs and constants.  Built once from the immutable graph.
    releases: Vec<ReleaseInfo>,
}

/// Where an operand value comes from during prepared execution: a caller
/// input, a constant embedded in the graph, or a produced intermediate slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueSource {
    Input(usize),
    Const,
    Value,
}

/// Precomputed structural metadata for repeated legacy runs of a compiled
/// graph: live/input order, input contract, liveness-based release lists and
/// lowered fused elementwise expressions.  Constant tensor values are always
/// read from the graph at run time.  The plan records the graph fingerprint it
/// was built from so callers can detect mutation of the public `graph` field.
#[derive(Clone, Debug)]
pub(crate) struct PreparedLegacyPlan {
    pub(crate) fingerprint: u64,
    live_ids: Vec<usize>,
    input_ids: Vec<usize>,
    pub(crate) input_specs: Vec<InputSpec>,
    fused_exprs: Vec<Option<nyx_uir::eval::CompiledFusedExpr>>,
    node_meta: Vec<Option<NodeMeta>>,
    outputs: Vec<usize>,
    /// Fast per-node operand source classification.
    sources: Vec<ValueSource>,
}

impl PreparedLegacyPlan {
    /// Build a plan for a validated graph.  `fingerprint` must be the value
    /// returned by `graph_fingerprint(graph)`.
    pub(crate) fn build(graph: &Graph, fingerprint: u64) -> PreparedLegacyPlan {
        let nnodes = graph.nodes.len();
        let live_ids = graph.live_ids();
        let input_ids = graph.input_ids();
        let outputs = graph.outputs().to_vec();
        let input_specs = input_ids
            .iter()
            .map(|&id| {
                let n = graph.node(id).unwrap();
                InputSpec {
                    name: match &n.op {
                        Op::Input { name } => name.clone(),
                        _ => String::new(),
                    },
                    shape: n.shape.clone(),
                    dtype: n.dtype,
                }
            })
            .collect();
        let mut sources = vec![ValueSource::Value; nnodes];
        for (pos, &id) in input_ids.iter().enumerate() {
            sources[id] = ValueSource::Input(pos);
        }
        for &id in &live_ids {
            if matches!(graph.node(id).unwrap().op, Op::Const(_)) {
                sources[id] = ValueSource::Const;
            }
        }
        let mut last_use = vec![0usize; nnodes];
        for &id in &live_ids {
            let node = graph.node(id).unwrap();
            for &src in &node.inputs {
                if id > last_use[src] {
                    last_use[src] = id;
                }
            }
        }
        for &o in &outputs {
            last_use[o] = usize::MAX;
        }
        let mut is_output = vec![false; nnodes];
        for &o in &outputs {
            is_output[o] = true;
        }
        let mut fused_exprs: Vec<Option<nyx_uir::eval::CompiledFusedExpr>> = vec![None; nnodes];
        let mut node_meta: Vec<Option<NodeMeta>> = vec![None; nnodes];
        for &id in &live_ids {
            let node = graph.node(id).unwrap();
            match &node.op {
                Op::Input { .. } | Op::Const(_) => {}
                op => {
                    if let Op::FusedElem(expr) = op {
                        let lowered = crate::uir_bridge::map_expr(expr);
                        fused_exprs[id] = Some(nyx_uir::eval::CompiledFusedExpr::compile(&lowered));
                    }
                    let bytes = node.shape.iter().product::<usize>() * node.dtype.itemsize();
                    let mut releases: Vec<ReleaseInfo> = Vec::new();
                    for &src in &node.inputs {
                        if last_use[src] != id || is_output[src] {
                            continue;
                        }
                        if releases.iter().any(|r| r.src == src) {
                            continue;
                        }
                        let sn = graph.node(src).unwrap();
                        if matches!(sn.op, Op::Const(_)) {
                            continue;
                        }
                        let intermediate = !matches!(sn.op, Op::Input { .. });
                        let sbytes = if intermediate {
                            sn.shape.iter().product::<usize>() * sn.dtype.itemsize()
                        } else {
                            0
                        };
                        releases.push(ReleaseInfo {
                            src,
                            intermediate,
                            bytes: sbytes,
                        });
                    }
                    node_meta[id] = Some(NodeMeta {
                        bytes,
                        fused: matches!(op, Op::FusedElem(_)),
                        releases,
                    });
                }
            }
        }
        PreparedLegacyPlan {
            fingerprint,
            live_ids,
            input_ids,
            input_specs,
            fused_exprs,
            node_meta,
            outputs,
            sources,
        }
    }
}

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

    /// Execute `graph` using precomputed metadata from `plan` and caller
    /// supplied intermediate storage `slots`.  Inputs and constants are read
    /// directly from `inputs`/`graph` (no per-call borrow-slot table);
    /// intermediates live in `slots` and outputs move out.  `slots` is
    /// cleared on entry and may be reused across calls, keeping its capacity.
    ///
    /// Semantically identical to [`Executor::run`] (same validation errors,
    /// statistics and release semantics) but avoids re-deriving liveness,
    /// release lists, input metadata and lowered fused expressions on every
    /// call, skipping the per-op device walk after the caller's entry
    /// validation, and avoiding per-call slot allocation.
    ///
    /// The caller must have validated the graph's devices and guaranteed that
    /// `plan` was built for the current contents of `graph` (matching
    /// fingerprint).
    pub(crate) fn run_prepared_with_slots(
        &mut self,
        graph: &Graph,
        plan: &PreparedLegacyPlan,
        inputs: &[Tensor],
        slots: &mut Vec<Option<Tensor>>,
    ) -> Result<Vec<Tensor>> {
        if plan.input_specs.len() != inputs.len() {
            let names: Vec<&str> = plan.input_specs.iter().map(|s| s.name.as_str()).collect();
            return Err(AigError::InputMismatch(format!(
                "graph expects {} input(s) {:?}, got {}",
                plan.input_specs.len(),
                names,
                inputs.len()
            )));
        }
        let nnodes = graph.nodes.len();
        slots.clear();
        slots.resize(nnodes, None);
        for (&id, (spec, t)) in plan
            .input_ids
            .iter()
            .zip(plan.input_specs.iter().zip(inputs.iter()))
        {
            let _ = id;
            if t.shape() != spec.shape.as_slice() || t.dtype() != spec.dtype {
                return Err(AigError::InputMismatch(format!(
                    "input '{}' expects shape {:?} dtype {}, got shape {:?} dtype {}",
                    spec.name,
                    spec.shape,
                    spec.dtype,
                    t.shape(),
                    t.dtype()
                )));
            }
            if t.device() != Device::Cpu {
                return Err(AigError::DeviceUnavailable(format!(
                    "input '{}' lives on {} but this build executes on CPU only",
                    spec.name,
                    t.device().name()
                )));
            }
        }

        self.stats = ExecutionStats::default();
        let mut live_bytes: usize = 0;

        for &id in &plan.live_ids {
            let node = graph.node(id).unwrap();
            match &node.op {
                Op::Input { .. } | Op::Const(_) => {}
                op => {
                    let n_args = node.inputs.len();
                    let fused = plan.fused_exprs[id].as_ref();
                    let out = {
                        let slots_ref: &[Option<Tensor>] = slots;
                        if n_args <= 4 {
                            // Stack-allocate the operand slice for the common small
                            // arities; every non-input/non-constant op has >= 1
                            // input in a validated graph.
                            let first_src = node.inputs[0];
                            let first = source_ref(graph, plan, inputs, slots_ref, first_src, id)?;
                            let mut refs: [&Tensor; 4] = [first, first, first, first];
                            for (k, &src) in node.inputs.iter().enumerate().skip(1) {
                                refs[k] = source_ref(graph, plan, inputs, slots_ref, src, id)?;
                            }
                            execute_checked_refs_prepared(
                                op,
                                &refs[..n_args],
                                &node.shape,
                                node.dtype,
                                fused,
                            )?
                        } else {
                            let mut refs: Vec<&Tensor> = Vec::with_capacity(n_args);
                            for &src in &node.inputs {
                                refs.push(source_ref(graph, plan, inputs, slots_ref, src, id)?);
                            }
                            execute_checked_refs_prepared(
                                op,
                                &refs,
                                &node.shape,
                                node.dtype,
                                fused,
                            )?
                        }
                    };
                    let meta = plan.node_meta[id].as_ref().unwrap();
                    self.stats.nodes_executed += 1;
                    self.stats.intermediate_bytes += meta.bytes;
                    if meta.fused {
                        self.stats.fused_nodes += 1;
                    }
                    live_bytes += meta.bytes;
                    if live_bytes > self.stats.peak_live_bytes {
                        self.stats.peak_live_bytes = live_bytes;
                    }
                    slots[id] = Some(out);
                    if self.release_dead {
                        for rel in &meta.releases {
                            if rel.intermediate {
                                if slots[rel.src].is_some() {
                                    slots[rel.src] = None;
                                    self.stats.values_released += 1;
                                    live_bytes = live_bytes.saturating_sub(rel.bytes);
                                }
                            } else {
                                // Inputs are never stored in `slots`; the release
                                // list contains each released input exactly once.
                                self.stats.values_released += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut outs = Vec::with_capacity(plan.outputs.len());
        for &o in &plan.outputs {
            match plan.sources[o] {
                ValueSource::Input(i) => match inputs.get(i) {
                    Some(t) => outs.push(t.clone()),
                    None => return Err(released_before_use(o, o)),
                },
                ValueSource::Const => match graph.node(o).map(|n| &n.op) {
                    Some(Op::Const(t)) => outs.push(t.clone()),
                    _ => return Err(released_before_use(o, o)),
                },
                ValueSource::Value => match slots[o].take() {
                    Some(t) => outs.push(t),
                    None => {
                        return Err(AigError::Invalid(format!(
                            "output node {} was released before returning",
                            o
                        )))
                    }
                },
            }
        }
        Ok(outs)
    }
}

/// Resolve one operand of node `consumer` from its input/constant/slot source.
#[inline]
fn source_ref<'a>(
    graph: &'a Graph,
    plan: &PreparedLegacyPlan,
    inputs: &'a [Tensor],
    slots: &'a [Option<Tensor>],
    src: usize,
    consumer: usize,
) -> Result<&'a Tensor> {
    match plan.sources.get(src).copied().unwrap_or(ValueSource::Value) {
        ValueSource::Input(i) => inputs
            .get(i)
            .ok_or_else(|| released_before_use(src, consumer)),
        ValueSource::Const => match graph.nodes.get(src).and_then(|n| n.as_ref()) {
            Some(node) => match &node.op {
                Op::Const(t) => Ok(t),
                _ => Err(released_before_use(src, consumer)),
            },
            None => Err(released_before_use(src, consumer)),
        },
        ValueSource::Value => slots
            .get(src)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| released_before_use(src, consumer)),
    }
}

fn released_before_use(src: usize, id: usize) -> AigError {
    AigError::Invalid(format!(
        "internal error: value of node {} was released before use by node {}",
        src, id
    ))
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
    let refs: Vec<&Tensor> = args.iter().collect();
    execute_checked_refs(op, &refs, out_shape, out_dtype, None)
}

fn execute_checked_refs(
    op: &Op,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
    compiled_fused: Option<&nyx_uir::eval::CompiledFusedExpr>,
) -> Result<Tensor> {
    execute_checked_refs_impl(op, args, out_shape, out_dtype, compiled_fused, true)
}

/// Prepared-plan variant: the caller already validated that the graph, all
/// constants and all inputs live on the CPU, so per-op device walks are
/// redundant.
fn execute_checked_refs_prepared(
    op: &Op,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
    compiled_fused: Option<&nyx_uir::eval::CompiledFusedExpr>,
) -> Result<Tensor> {
    execute_checked_refs_impl(op, args, out_shape, out_dtype, compiled_fused, false)
}

fn execute_checked_refs_impl(
    op: &Op,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
    compiled_fused: Option<&nyx_uir::eval::CompiledFusedExpr>,
    check_devices: bool,
) -> Result<Tensor> {
    let out = execute_with_refs(
        op,
        args,
        out_shape,
        out_dtype,
        compiled_fused,
        check_devices,
    )?;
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
    let refs: Vec<&Tensor> = args.iter().collect();
    execute_with_refs(op, &refs, out_shape, out_dtype, None, true)
}

/// Map a graph unary op to the matching fused activation epilogue op.
fn f32_unary_op(act: ElemUnary) -> F32UnaryOp {
    match act {
        ElemUnary::Neg => F32UnaryOp::Neg,
        ElemUnary::Abs => F32UnaryOp::Abs,
        ElemUnary::Sqrt => F32UnaryOp::Sqrt,
        ElemUnary::Exp => F32UnaryOp::Exp,
        ElemUnary::Log => F32UnaryOp::Log,
        ElemUnary::Tanh => F32UnaryOp::Tanh,
        ElemUnary::Sigmoid => F32UnaryOp::Sigmoid,
        ElemUnary::Relu => F32UnaryOp::Relu,
        ElemUnary::Gelu => F32UnaryOp::Gelu,
        ElemUnary::Silu => F32UnaryOp::Silu,
    }
}

/// Shared op dispatcher over borrowed operands.  `compiled_fused` optionally
/// supplies a precompiled fused expression (compiled-plan fast path).
fn execute_with_refs(
    op: &Op,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
    compiled_fused: Option<&nyx_uir::eval::CompiledFusedExpr>,
    check_devices: bool,
) -> Result<Tensor> {
    if check_devices {
        if let Some(bad) = args.iter().find(|t| t.device() != Device::Cpu) {
            return Err(AigError::DeviceUnavailable(format!(
                "operand lives on {}; this nyx_aig build executes on CPU only",
                bad.device().name()
            )));
        }
    }
    let t = match op {
        Op::Input { name } => return Err(AigError::MissingInput(name.clone())),
        Op::Const(t) => t.clone(),
        Op::Binary(b) => nyx_tensor::ops::binary_op(args[0], args[1], b.to_tensor_op())?,
        Op::Unary(u) => match u {
            ElemUnary::Neg => nyx_tensor::neg(args[0])?,
            ElemUnary::Abs => nyx_tensor::abs(args[0])?,
            ElemUnary::Sqrt => nyx_tensor::sqrt(args[0])?,
            ElemUnary::Exp => nyx_tensor::exp(args[0])?,
            ElemUnary::Log => nyx_tensor::log(args[0])?,
            ElemUnary::Tanh => tanh(args[0])?,
            ElemUnary::Sigmoid => sigmoid(args[0])?,
            ElemUnary::Relu => nyx_tensor::relu(args[0])?,
            ElemUnary::Gelu => gelu(args[0], false)?,
            ElemUnary::Silu => silu(args[0])?,
        },
        Op::Scalar(sop, s) => scalar_op(args[0], *s, sop.to_tensor_op())?,
        Op::Clip { min, max } => clamp(args[0], *min, *max)?,
        Op::FusedElem(expr) => match compiled_fused {
            Some(compiled) => {
                nyx_uir::eval::eval_fused_compiled_refs(compiled, args, out_shape, out_dtype)
                    .map_err(|e| {
                        AigError::Invalid(format!("fused elementwise evaluation failed: {}", e))
                    })?
            }
            None => eval_fused(expr, args, out_shape, out_dtype)?,
        },
        Op::MatMul => matmul(args[0], args[1])?,
        Op::MatMulBias => nyx_tensor::matmul_bias(args[0], args[1], args[2])?,
        Op::MatMulBiasAct { act } => {
            nyx_tensor::matmul_bias_act(args[0], args[1], args[2], f32_unary_op(*act))?
        }
        Op::Reshape(shape) => args[0].reshape(shape)?,
        Op::Transpose(d0, d1) => args[0].transpose(*d0, *d1)?,
        Op::Permute(axes) => args[0].permute(axes)?,
        Op::Flatten => {
            let n: usize = args[0].shape().iter().product();
            args[0].reshape(&[n])?
        }
        Op::BroadcastTo(shape) => args[0].broadcast_to(shape)?,
        Op::Concat { axis } => {
            let owned: Vec<Tensor> = args.iter().map(|t| (*t).clone()).collect();
            concat(&owned, *axis as isize)?
        }
        Op::Reduce { op, axis, keepdim } => match op {
            ReduceOp::Sum => nyx_tensor::sum_axis(args[0], *axis, *keepdim)?,
            ReduceOp::Mean => nyx_tensor::mean_axis(args[0], *axis, *keepdim)?,
            ReduceOp::Max => nyx_tensor::max_axis(args[0], *axis, *keepdim)?,
            ReduceOp::Min => nyx_tensor::min_axis(args[0], *axis, *keepdim)?,
        },
        Op::ReduceAll(op) => match op {
            ReduceOp::Sum => nyx_tensor::sum_all(args[0])?,
            ReduceOp::Mean => nyx_tensor::mean_all(args[0])?,
            ReduceOp::Max => Tensor::scalar(nyx_tensor::max_all(args[0])?, out_dtype),
            ReduceOp::Min => Tensor::scalar(nyx_tensor::min_all(args[0])?, out_dtype),
        },
        Op::Softmax { axis } => softmax(args[0], *axis as isize)?,
        Op::SoftmaxScaled { axis, scale } => softmax_scaled(args[0], *scale, *axis as isize)?,
        Op::LogSoftmax { axis } => log_softmax(args[0], *axis as isize)?,
        Op::LayerNorm {
            normalized_shape,
            eps,
        } => {
            let w = args.get(1).copied();
            let b = args.get(2).copied();
            layer_norm(args[0], normalized_shape, w, b, *eps)?
        }
        Op::RmsNorm {
            normalized_shape,
            eps,
        } => rms_norm(args[0], normalized_shape, args.get(1).copied(), *eps)?,
        Op::Embedding => embedding(args[0], args[1])?,
    };
    Ok(t)
}

/// Evaluate a fused elementwise expression through the shared UIR fused
/// evaluator (`nyx_uir::eval::eval_fused_refs`).  The legacy AIG executor and
/// the AIG → UIR pipeline therefore share one implementation and produce
/// identical results.  All-F32 expressions (F32 operands/result, no embedded
/// `Const`) run op-by-op in F32 and are bit-identical to the unfused chain;
/// all other expressions evaluate in f64 and round once to the output dtype.
fn eval_fused(
    expr: &ElemExpr,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let lowered = crate::uir_bridge::map_expr(expr);
    nyx_uir::eval::eval_fused_refs(&lowered, args, out_shape, out_dtype)
        .map_err(|e| AigError::Invalid(format!("fused elementwise evaluation failed: {}", e)))
}
