//! OpenCL execution of static-shape `nyx_aig` graphs.
//!
//! [`GpuCompiledGraph`] is a separate execution path from the CPU
//! [`CompiledGraph`](crate::CompiledGraph): it validates a graph, applies the
//! shape-preserving optimisation passes (constant folding, algebraic
//! simplification, CSE and dead-code elimination, but *not* elementwise
//! fusion), checks that every live node has an OpenCL kernel, and then runs
//! the graph on a real [`GpuContext`] using host float32 inputs/outputs or
//! device-resident [`GpuTensor`] inputs/outputs.
//!
//! Only the subset of ops with matching OpenCL kernels in `nyx_tensor::gpu`
//! is accepted; every other op fails *at compile time* with
//! [`AigError::UnsupportedOp`] naming the node and op. There is no silent
//! CPU fallback. Supported subset:
//!
//! * `Input` / `Const` (float32 only);
//! * `Binary` add/sub/mul on equal shapes (no broadcasting);
//! * `Unary` relu/sigmoid/tanh/silu/gelu;
//! * `Scalar` add/sub/mul;
//! * `MatMul` for 2-D x 2-D;
//! * `ReduceAll` sum/mean/max;
//! * `Softmax` / `LogSoftmax` along the last axis;
//! * `LayerNorm` with affine weight + bias and a 1-D `normalized_shape`
//!   equal to the last dimension.
//!
//! As with the rest of `nyx_aig`, the OpenCL backend executes float32 only.

use nyx_tensor::gpu::{GpuContext, GpuError, GpuStream, GpuTensor};
use nyx_tensor::{DType, Device, Tensor};

use crate::ir::{ElemBinary, ElemUnary, Graph, Node, NodeId, Op, ReduceOp, ScalarOp};
use crate::plan::InputSpec;
use crate::{AigError, Result};

/// Counters collected while executing a graph on the GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuExecutionStats {
    /// Op nodes executed (inputs and constants excluded).
    pub nodes_executed: usize,
    /// Host tensors uploaded for graph inputs (only via [`GpuCompiledGraph::run`]).
    pub inputs_uploaded: usize,
    /// Constant tensors uploaded to the device.
    pub constants_uploaded: usize,
    /// Outputs downloaded to host memory (only via [`GpuCompiledGraph::run`]).
    pub outputs_downloaded: usize,
    /// Device buffers released early after their last consumer.
    pub values_released: usize,
}

/// A graph compiled for execution on the OpenCL GPU subset.
///
/// Compiling checks that every live node is supported and float32; running
/// never falls back to the CPU.
#[derive(Clone, Debug)]
pub struct GpuCompiledGraph {
    pub graph: Graph,
    pub inputs: Vec<InputSpec>,
    /// Pass counts from the GPU-safe optimisation pipeline.
    pub folded: usize,
    pub simplified: usize,
    pub cse_removed: usize,
    pub dead_removed: usize,
    last_stats: Option<GpuExecutionStats>,
}

impl GpuCompiledGraph {
    /// Validate, optimise (without elementwise fusion) and check GPU support.
    ///
    /// Fails with [`AigError::UnsupportedOp`] if any live node has no OpenCL
    /// kernel; fails with [`AigError::DeviceUnavailable`] if the graph asks
    /// for a non-CPU device such as CUDA.
    pub fn compile(graph: &Graph) -> Result<GpuCompiledGraph> {
        graph.validate()?;
        let mut g = graph.clone();
        let mut folded = 0usize;
        let mut simplified = 0usize;
        let mut cse_removed = 0usize;
        let mut dead_removed = 0usize;
        for _ in 0..8 {
            let f1 = crate::opt::fold_constants(&mut g);
            let s = crate::opt::simplify(&mut g);
            let f2 = if s > 0 {
                crate::opt::fold_constants(&mut g)
            } else {
                0
            };
            let c = crate::opt::cse(&mut g);
            let d = crate::opt::eliminate_dead(&mut g);
            folded += f1 + f2;
            simplified += s;
            cse_removed += c;
            dead_removed += d;
            if f1 + f2 + s + c + d == 0 {
                break;
            }
        }
        g.validate()?;
        check_gpu_supported(&g)?;
        let inputs = g
            .input_ids()
            .into_iter()
            .map(|id| {
                let n = g.node(id).unwrap();
                let name = match &n.op {
                    Op::Input { name } => name.clone(),
                    _ => String::new(),
                };
                InputSpec {
                    name,
                    shape: n.shape.clone(),
                    dtype: n.dtype,
                }
            })
            .collect();
        Ok(GpuCompiledGraph {
            graph: g,
            inputs,
            folded,
            simplified,
            cse_removed,
            dead_removed,
            last_stats: None,
        })
    }

    /// Execute with host float32 inputs and download host float32 outputs.
    /// Upload and download transfers are included in this call (the workload
    /// itself is not timed here; use the harness for timings).
    pub fn run(
        &mut self,
        ctx: &GpuContext,
        stream: &GpuStream,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>> {
        let input_ids = self.graph.input_ids();
        if input_ids.len() != inputs.len() {
            return Err(AigError::InputMismatch(format!(
                "GPU graph expects {} input(s), got {}",
                input_ids.len(),
                inputs.len()
            )));
        }
        let mut device_inputs = Vec::with_capacity(inputs.len());
        for (pos, &id) in input_ids.iter().enumerate() {
            let node = self.graph.node(id).unwrap();
            let t = &inputs[pos];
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
            device_inputs.push(ctx.upload_tensor(t, stream)?);
        }
        let outputs = self.run_device(ctx, stream, device_inputs)?;
        let mut host = Vec::with_capacity(outputs.len());
        for t in &outputs {
            host.push(ctx.download_tensor(t, stream)?);
        }
        if let Some(st) = self.last_stats.as_mut() {
            st.inputs_uploaded = inputs.len();
            st.outputs_downloaded = outputs.len();
        }
        Ok(host)
    }

    /// Execute with device-resident float32 inputs and return device-resident
    /// outputs. No host transfers happen inside this call.
    ///
    /// Inputs are matched to graph input nodes by declaration order; shapes
    /// must match exactly. Outputs are moved out of the executor, so each
    /// graph output id may appear only once.
    pub fn run_device(
        &mut self,
        ctx: &GpuContext,
        stream: &GpuStream,
        inputs: Vec<GpuTensor>,
    ) -> Result<Vec<GpuTensor>> {
        let _ = ctx; // stream/kernels carry the context; kept for API symmetry and checks
        let input_ids = self.graph.input_ids();
        if input_ids.len() != inputs.len() {
            return Err(AigError::InputMismatch(format!(
                "GPU graph expects {} input(s), got {}",
                input_ids.len(),
                inputs.len()
            )));
        }
        let nnodes = self.graph.nodes.len();
        let mut values: Vec<Option<GpuTensor>> = (0..nnodes).map(|_| None).collect();
        // Assign device inputs in declaration order.
        let mut it = inputs.into_iter();
        for &id in &input_ids {
            let node = self.graph.node(id).unwrap();
            let t = it.next().unwrap();
            if t.shape() != node.shape.as_slice() {
                let name = match &node.op {
                    Op::Input { name } => name.as_str(),
                    _ => "",
                };
                return Err(AigError::InputMismatch(format!(
                    "GPU input '{}' expects shape {:?}, got {:?}",
                    name,
                    node.shape,
                    t.shape()
                )));
            }
            values[id] = Some(t);
        }

        // Last use of every node for early release of device buffers.
        let mut last_use = vec![0usize; nnodes];
        for id in self.graph.live_ids() {
            let node = self.graph.node(id).unwrap();
            for &src in &node.inputs {
                if id > last_use[src] {
                    last_use[src] = id;
                }
            }
        }
        for &o in self.graph.outputs() {
            last_use[o] = usize::MAX;
        }
        let is_output = {
            let mut v = vec![false; nnodes];
            for &o in self.graph.outputs() {
                v[o] = true;
            }
            v
        };

        let mut stats = GpuExecutionStats::default();
        let live = self.graph.live_ids();
        for id in live {
            let node = self.graph.node(id).unwrap();
            match &node.op {
                Op::Input { .. } => {}
                Op::Const(t) => {
                    if t.dtype() != DType::F32 {
                        return Err(AigError::UnsupportedOp(format!(
                            "node {} (const): GPU execution supports float32 only, constant has dtype {}",
                            id,
                            t.dtype()
                        )));
                    }
                    values[id] = Some(ctx.upload_tensor(t, stream)?);
                    stats.constants_uploaded += 1;
                }
                op => {
                    let out = {
                        let mut args: Vec<&GpuTensor> = Vec::with_capacity(node.inputs.len());
                        for &src in &node.inputs {
                            match values.get(src).and_then(|v| v.as_ref()) {
                                Some(t) => args.push(t),
                                None => {
                                    return Err(AigError::Invalid(format!(
                                        "node {} ({}) consumes node {} before it is available",
                                        id,
                                        op.op_name(),
                                        src
                                    )))
                                }
                            }
                        }
                        eval_node(id, op, &node.inputs, &args, node, stream)?
                    };
                    for &src in &node.inputs {
                        if last_use[src] == id && !is_output[src] && values[src].is_some() {
                            values[src] = None;
                            stats.values_released += 1;
                        }
                    }
                    values[id] = Some(out);
                    stats.nodes_executed += 1;
                }
            }
        }
        let mut outputs = Vec::with_capacity(self.graph.outputs().len());
        for &o in self.graph.outputs() {
            match values[o].take() {
                Some(t) => outputs.push(t),
                None => {
                    return Err(AigError::Invalid(format!(
                        "graph output {} is missing or listed more than once",
                        o
                    )))
                }
            }
        }
        self.last_stats = Some(stats);
        Ok(outputs)
    }

    /// Stats of the most recent execution (including host transfer counts
    /// when [`GpuCompiledGraph::run`] was used).
    pub fn last_stats(&self) -> Option<&GpuExecutionStats> {
        self.last_stats.as_ref()
    }
}

/// Convenience wrapper: compile `graph` for the GPU subset and execute it
/// with host float32 inputs.
pub fn run_graph_gpu(
    graph: &Graph,
    ctx: &GpuContext,
    stream: &GpuStream,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>> {
    let mut compiled = GpuCompiledGraph::compile(graph)?;
    compiled.run(ctx, stream, inputs)
}

/// Check that every live node of `graph` is in the OpenCL-supported subset.
pub fn check_gpu_supported(graph: &Graph) -> Result<()> {
    for id in graph.live_ids() {
        let node = graph.node(id).unwrap();
        check_node(graph, id, node)?;
    }
    Ok(())
}

fn unsupported(id: NodeId, node: &Node, detail: impl AsRef<str>) -> AigError {
    AigError::UnsupportedOp(format!(
        "node {} ({}): {}",
        id,
        node.op.op_name(),
        detail.as_ref()
    ))
}

fn input_shape(graph: &Graph, id: NodeId, pos: usize) -> &[usize] {
    let node = graph.node(id).unwrap();
    let src = node.inputs[pos];
    &graph.node(src).unwrap().shape
}

fn check_node(graph: &Graph, id: NodeId, node: &Node) -> Result<()> {
    if node.device != Device::Cpu {
        return Err(AigError::DeviceUnavailable(format!(
            "node {} ({}) requests {:?}; GpuCompiledGraph runs CPU-device graphs on the OpenCL backend",
            id,
            node.op.op_name(),
            node.device
        )));
    }
    if node.dtype != DType::F32 {
        return Err(unsupported(
            id,
            node,
            format!(
                "GPU execution supports float32 only, but this node has dtype {}",
                node.dtype
            ),
        ));
    }
    match &node.op {
        Op::Input { .. } => Ok(()),
        Op::Const(t) => {
            if t.dtype() != DType::F32 {
                return Err(unsupported(
                    id,
                    node,
                    format!(
                        "GPU execution supports float32 only, constant has dtype {}",
                        t.dtype()
                    ),
                ));
            }
            if t.device() != Device::Cpu {
                return Err(AigError::DeviceUnavailable(format!(
                    "node {} (const) lives on {:?}; only host constants can be uploaded",
                    id,
                    t.device()
                )));
            }
            Ok(())
        }
        Op::Binary(b) => match b {
            ElemBinary::Add | ElemBinary::Sub | ElemBinary::Mul => {
                let a = input_shape(graph, id, 0);
                let c = input_shape(graph, id, 1);
                if a != c {
                    return Err(unsupported(
                        id,
                        node,
                        format!(
                            "OpenCL binary kernels need equal shapes (no broadcasting), got {:?} and {:?}",
                            a, c
                        ),
                    ));
                }
                Ok(())
            }
            other => Err(unsupported(
                id,
                node,
                format!(
                    "binary '{}' has no OpenCL kernel (supported: add, sub, mul)",
                    other.name()
                ),
            )),
        },
        Op::Unary(u) => match u {
            ElemUnary::Relu
            | ElemUnary::Sigmoid
            | ElemUnary::Tanh
            | ElemUnary::Silu
            | ElemUnary::Gelu => Ok(()),
            other => Err(unsupported(
                id,
                node,
                format!(
                    "unary '{}' has no OpenCL kernel (supported: relu, sigmoid, tanh, silu, gelu)",
                    other.name()
                ),
            )),
        },
        Op::Scalar(op, _) => match op {
            ScalarOp::Add | ScalarOp::Sub | ScalarOp::Mul => Ok(()),
            other => Err(unsupported(
                id,
                node,
                format!(
                    "scalar '{}' has no OpenCL kernel (supported: add, sub, mul)",
                    other.name()
                ),
            )),
        },
        Op::MatMul => {
            let a = input_shape(graph, id, 0);
            let b = input_shape(graph, id, 1);
            if a.len() != 2 || b.len() != 2 {
                return Err(unsupported(
                    id,
                    node,
                    format!(
                        "OpenCL matmul supports 2-D x 2-D only, got {:?} x {:?}",
                        a, b
                    ),
                ));
            }
            Ok(())
        }
        Op::MatMulBias => Err(unsupported(
            id,
            node,
            "matmul_bias has no OpenCL kernel yet; execute it on the CPU backend (fused bias epilogue) or unfuse to matmul + add",
        )),
        Op::MatMulBiasAct { .. } => Err(unsupported(
            id,
            node,
            "matmul_bias_act has no OpenCL kernel yet; execute it on the CPU backend (fused bias+activation epilogue) or unfuse to matmul + add + activation",
        )),
        Op::ReduceAll(r) => match r {
            ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Max => Ok(()),
            ReduceOp::Min => Err(unsupported(
                id,
                node,
                "reduce-all 'min' has no OpenCL kernel (supported: sum, mean, max)",
            )),
        },
        Op::SoftmaxScaled { .. } => Err(unsupported(
            id,
            node,
            "softmax_scaled has no OpenCL kernel (run the unfused scalar multiply + softmax on the GPU path, or execute on the CPU backend)",
        )),
        Op::Softmax { axis } | Op::LogSoftmax { axis } => {
            let rank = node.shape.len();
            if rank == 0 || *axis + 1 != rank {
                return Err(unsupported(
                    id,
                    node,
                    format!(
                        "OpenCL softmax kernels normalize the last axis only, got axis {} on rank {}",
                        axis, rank
                    ),
                ));
            }
            Ok(())
        }
        Op::LayerNorm {
            normalized_shape,
            eps,
        } => {
            if node.inputs.len() != 3 {
                return Err(unsupported(
                    id,
                    node,
                    "OpenCL layer_norm requires all three inputs (x, weight, bias)",
                ));
            }
            let x_shape = input_shape(graph, id, 0);
            let cols = match x_shape.last() {
                Some(c) if *c > 0 => *c,
                _ => {
                    return Err(unsupported(
                        id,
                        node,
                        "OpenCL layer_norm requires a non-empty last dimension",
                    ))
                }
            };
            if normalized_shape.as_slice() != [cols] {
                return Err(unsupported(
                    id,
                    node,
                    format!(
                        "OpenCL layer_norm supports a 1-D normalized_shape equal to the last dimension ({}), got {:?}",
                        cols, normalized_shape
                    ),
                ));
            }
            if !eps.is_finite() {
                return Err(unsupported(id, node, "eps must be finite"));
            }
            for pos in [1usize, 2usize] {
                let s = input_shape(graph, id, pos);
                let n: usize = s.iter().product();
                if n != cols {
                    return Err(unsupported(
                        id,
                        node,
                        format!(
                            "OpenCL layer_norm weight/bias must have {} elements, input {} has shape {:?}",
                            cols,
                            pos,
                            s
                        ),
                    ));
                }
            }
            Ok(())
        }
        Op::FusedElem(_) => Err(unsupported(
            id,
            node,
            "fused elementwise expressions are CPU-only; GpuCompiledGraph::compile does not fuse elementwise chains",
        )),
        Op::Clip { .. } => Err(unsupported(
            id,
            node,
            "clip has no OpenCL kernel (express as max/min or scalar ops without fusion)",
        )),
        Op::Reshape(_) => Err(unsupported(id, node, "reshape has no OpenCL kernel")),
        Op::Transpose(_, _) => Err(unsupported(id, node, "transpose has no OpenCL kernel")),
        Op::Permute(_) => Err(unsupported(id, node, "permute has no OpenCL kernel")),
        Op::Flatten => Err(unsupported(id, node, "flatten has no OpenCL kernel")),
        Op::BroadcastTo(_) => Err(unsupported(
            id,
            node,
            "broadcast_to has no OpenCL kernel (no implicit broadcasting on the GPU path)",
        )),
        Op::Concat { axis } => Err(unsupported(
            id,
            node,
            format!("concat along axis {} has no OpenCL kernel", axis),
        )),
        Op::Reduce { op, axis, .. } => Err(unsupported(
            id,
            node,
            format!(
                "axis reduction '{}' along axis {} has no OpenCL kernel (only reduce_all sum/mean/max)",
                op.name(),
                axis
            ),
        )),
        Op::RmsNorm { .. } => Err(unsupported(id, node, "rms_norm has no OpenCL kernel")),
        Op::Embedding => Err(unsupported(id, node, "embedding has no OpenCL kernel")),
    }
}

fn eval_node(
    id: NodeId,
    op: &Op,
    srcs: &[NodeId],
    args: &[&GpuTensor],
    node: &Node,
    stream: &GpuStream,
) -> Result<GpuTensor> {
    let need = |n: usize| -> Result<()> {
        if args.len() != n {
            Err(AigError::Invalid(format!(
                "node {} ({}) expects {} input(s), got {}",
                id,
                op.op_name(),
                n,
                args.len()
            )))
        } else {
            Ok(())
        }
    };
    match op {
        Op::Binary(b) => {
            need(2)?;
            match b {
                ElemBinary::Add => Ok(args[0].add(args[1], stream)?),
                ElemBinary::Sub => Ok(args[0].sub(args[1], stream)?),
                ElemBinary::Mul => Ok(args[0].mul(args[1], stream)?),
                other => Err(unsupported(
                    id,
                    node,
                    format!("binary '{}' has no OpenCL kernel", other.name()),
                )),
            }
        }
        Op::Unary(u) => {
            need(1)?;
            match u {
                ElemUnary::Relu => Ok(args[0].relu(stream)?),
                ElemUnary::Sigmoid => Ok(args[0].sigmoid(stream)?),
                ElemUnary::Tanh => Ok(args[0].tanh(stream)?),
                ElemUnary::Silu => Ok(args[0].silu(stream)?),
                // ElemUnary::Gelu is the exact erf-based GELU (matching CPU `gelu(x, false)`).
                ElemUnary::Gelu => Ok(args[0].gelu(false, stream)?),
                other => Err(unsupported(
                    id,
                    node,
                    format!("unary '{}' has no OpenCL kernel", other.name()),
                )),
            }
        }
        Op::Scalar(op_kind, s) => {
            need(1)?;
            match op_kind {
                ScalarOp::Add => Ok(args[0].add_scalar(*s as f32, stream)?),
                ScalarOp::Sub => Ok(args[0].add_scalar(-(*s as f32), stream)?),
                ScalarOp::Mul => Ok(args[0].mul_scalar(*s as f32, stream)?),
                other => Err(unsupported(
                    id,
                    node,
                    format!("scalar '{}' has no OpenCL kernel", other.name()),
                )),
            }
        }
        Op::MatMul => {
            need(2)?;
            Ok(args[0].matmul(args[1], stream)?)
        }
        Op::MatMulBias => Err(unsupported(
            id,
            node,
            "matmul_bias has no OpenCL kernel yet",
        )),
        Op::MatMulBiasAct { .. } => Err(unsupported(
            id,
            node,
            "matmul_bias_act has no OpenCL kernel yet",
        )),
        Op::ReduceAll(r) => {
            need(1)?;
            match r {
                ReduceOp::Sum => Ok(args[0].sum_all(stream)?),
                ReduceOp::Mean => Ok(args[0].mean_all(stream)?),
                ReduceOp::Max => Ok(args[0].max_all(stream)?),
                ReduceOp::Min => Err(unsupported(
                    id,
                    node,
                    "reduce-all 'min' has no OpenCL kernel",
                )),
            }
        }
        Op::Softmax { axis } => {
            need(1)?;
            let rank = args[0].shape().len();
            if rank == 0 || *axis + 1 != rank {
                return Err(unsupported(
                    id,
                    node,
                    format!(
                        "OpenCL softmax normalizes the last axis only (axis {})",
                        axis
                    ),
                ));
            }
            Ok(args[0].softmax(stream)?)
        }
        Op::LogSoftmax { axis } => {
            need(1)?;
            let rank = args[0].shape().len();
            if rank == 0 || *axis + 1 != rank {
                return Err(unsupported(
                    id,
                    node,
                    format!(
                        "OpenCL log_softmax normalizes the last axis only (axis {})",
                        axis
                    ),
                ));
            }
            Ok(args[0].log_softmax(stream)?)
        }
        Op::LayerNorm { eps, .. } => {
            need(3)?;
            Ok(args[0].layer_norm(args[1], args[2], *eps as f32, stream)?)
        }
        other => {
            let _ = srcs;
            Err(unsupported(
                id,
                node,
                format!("op '{}' has no OpenCL kernel", other.op_name()),
            ))
        }
    }
}

impl From<GpuError> for AigError {
    fn from(e: GpuError) -> Self {
        AigError::Gpu(e.to_string())
    }
}
