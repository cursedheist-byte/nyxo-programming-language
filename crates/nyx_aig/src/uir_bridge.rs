//! Bridge from the AI graph IR ([`Graph`]) into NYXO's unified typed SSA IR
//! (`nyx_uir`).
//!
//! Every AIG operation (including fused elementwise expressions, batched
//! matmul, reductions, softmax/log-softmax, layer/RMS normalisation and
//! embedding) is lowered to the corresponding `nyx_uir::Inst` tensor
//! instruction, verified by the UIR verifier, optimized by the shared UIR
//! optimizer (constant folding, algebraic simplification, CSE, fusion,
//! liveness-based memory planning) and executed by the UIR interpreter whose
//! kernels delegate to the same `nyx_tensor` primitives as the legacy AIG
//! executor.
//!
//! The legacy `nyx_aig` executor remains the default execution path so that
//! existing callers, statistics and error semantics are preserved;
//! [`run_graph_via_uir`] and [`CompiledGraph::run_uir`](crate::CompiledGraph)
//! execute the same graph through UIR explicitly, and setting
//! `NYXO_AIG_BACKEND=uir` switches the default [`run_graph`](crate::run_graph)
//! and [`CompiledGraph::run`](crate::CompiledGraph) paths to UIR without
//! changing their public signatures.

use std::collections::HashMap;
use std::sync::Arc;

use nyx_tensor::{Device, Tensor};
use nyx_uir::interp::{CompiledModule, Interpreter, Value};
use nyx_uir::{
    self, BlockId, ElemExpr, Function, Inst, Module, OptReport, Ownership, ReduceOp, TensorBinOp,
    TensorLayout, TensorScalarOp, TensorTy, TensorUnaryOp, Term, Ty, UDevice, ValueId,
};

use crate::ir::{
    ElemBinary, ElemExpr as AigElemExpr, ElemUnary, Graph, Node, NodeId, Op,
    ReduceOp as AigReduceOp, ScalarOp as AigScalarOp,
};
use crate::plan::InputSpec;
use crate::{AigError, Result};

/// Summary returned by [`run_graph_via_uir_with_report`].
#[derive(Clone, Debug)]
pub struct UirRunReport {
    /// Output tensors in the same order as `Graph::outputs()`.
    pub outputs: Vec<Tensor>,
    /// Report from the shared UIR optimizer.
    pub opt: OptReport,
    /// Verified, optimized UIR module that was executed.
    pub module: Module,
    /// Number of optimizer rounds / final value count for reporting.
    pub values_after: usize,
}

fn uir_error(context: &str, e: nyx_uir::UirError) -> AigError {
    AigError::Invalid(format!("UIR {} failed: {}", context, e))
}

fn udevice(device: Device) -> UDevice {
    match device {
        Device::Cpu => UDevice::Cpu,
        Device::Cuda(i) => UDevice::Cuda(i as u32),
    }
}

fn node_tensor_ty(node: &Node, ownership: Ownership) -> TensorTy {
    TensorTy {
        dtype: node.dtype,
        shape: node.shape.clone(),
        layout: TensorLayout::contiguous(&node.shape),
        device: udevice(node.device),
        ownership,
        quant: None,
    }
}

fn map_binary(op: ElemBinary) -> TensorBinOp {
    match op {
        ElemBinary::Add => TensorBinOp::Add,
        ElemBinary::Sub => TensorBinOp::Sub,
        ElemBinary::Mul => TensorBinOp::Mul,
        ElemBinary::Div => TensorBinOp::Div,
        ElemBinary::Pow => TensorBinOp::Pow,
        ElemBinary::Max => TensorBinOp::Max,
        ElemBinary::Min => TensorBinOp::Min,
    }
}

fn map_unary(op: ElemUnary) -> TensorUnaryOp {
    match op {
        ElemUnary::Neg => TensorUnaryOp::Neg,
        ElemUnary::Abs => TensorUnaryOp::Abs,
        ElemUnary::Sqrt => TensorUnaryOp::Sqrt,
        ElemUnary::Exp => TensorUnaryOp::Exp,
        ElemUnary::Log => TensorUnaryOp::Log,
        ElemUnary::Tanh => TensorUnaryOp::Tanh,
        ElemUnary::Sigmoid => TensorUnaryOp::Sigmoid,
        ElemUnary::Relu => TensorUnaryOp::Relu,
        ElemUnary::Gelu => TensorUnaryOp::Gelu,
        ElemUnary::Silu => TensorUnaryOp::Silu,
    }
}

fn map_scalar(op: AigScalarOp) -> TensorScalarOp {
    match op {
        AigScalarOp::Add => TensorScalarOp::Add,
        AigScalarOp::Sub => TensorScalarOp::Sub,
        AigScalarOp::Mul => TensorScalarOp::Mul,
        AigScalarOp::Div => TensorScalarOp::Div,
        AigScalarOp::Pow => TensorScalarOp::Pow,
    }
}

fn map_reduce(op: AigReduceOp) -> ReduceOp {
    match op {
        AigReduceOp::Sum => ReduceOp::Sum,
        AigReduceOp::Mean => ReduceOp::Mean,
        AigReduceOp::Max => ReduceOp::Max,
        AigReduceOp::Min => ReduceOp::Min,
    }
}

pub(crate) fn map_expr(expr: &AigElemExpr) -> ElemExpr {
    match expr {
        AigElemExpr::Input(i) => ElemExpr::Input(*i as u32),
        AigElemExpr::Const(v) => ElemExpr::Const(*v),
        AigElemExpr::Binary(op, a, b) => ElemExpr::Bin(
            map_binary(*op),
            Box::new(map_expr(a)),
            Box::new(map_expr(b)),
        ),
        AigElemExpr::Unary(op, a) => ElemExpr::Unary(map_unary(*op), Box::new(map_expr(a))),
        AigElemExpr::Scalar(op, s, a) => {
            ElemExpr::Scalar(map_scalar(*op), *s, Box::new(map_expr(a)))
        }
        AigElemExpr::Clip(a, lo, hi) => ElemExpr::Clamp(Box::new(map_expr(a)), *lo, *hi),
    }
}

/// Lower a validated AIG graph into a verified UIR module with a single
/// `main` function.
///
/// Graph inputs (in declaration order) become the function parameters; graph
/// outputs become the function return value: a single tensor for one output,
/// a tuple of tensors for several outputs, and `None` for zero outputs.
pub fn graph_to_uir(graph: &Graph) -> Result<Module> {
    graph.validate_device()?;
    graph.validate()?;

    let input_ids = graph.input_ids();
    let mut params: Vec<(String, Ty)> = Vec::with_capacity(input_ids.len());
    let mut input_pos: HashMap<NodeId, usize> = HashMap::with_capacity(input_ids.len());
    for (i, &id) in input_ids.iter().enumerate() {
        let node = graph.node(id).expect("validated graph input exists");
        let name = match &node.op {
            Op::Input { name } => name.clone(),
            _ => String::new(),
        };
        input_pos.insert(id, i);
        params.push((name, Ty::Tensor(node_tensor_ty(node, Ownership::Borrowed))));
    }
    let param_refs: Vec<(&str, Ty)> = params
        .iter()
        .map(|(n, t)| (n.as_str(), t.clone()))
        .collect();
    let mut func = Function::new("main", &param_refs, Ty::None);
    let entry: BlockId = 0;
    let module_stub = Module::new("aig");

    let mut values: Vec<Option<ValueId>> = vec![None; graph.nodes.len()];
    let mut value_types: Vec<Option<Ty>> = vec![None; graph.nodes.len()];

    for id in graph.live_ids() {
        let node = graph.node(id).expect("live id has a node");
        if matches!(node.op, Op::Input { .. }) {
            let pos = *input_pos.get(&id).ok_or_else(|| {
                AigError::Invalid(format!("input node {} is missing from input_ids()", id))
            })?;
            let v = func.params[pos];
            values[id] = Some(v);
            value_types[id] = Some(func.values[v as usize].ty.clone());
            continue;
        }
        let operand = |src: NodeId| -> Result<ValueId> {
            values.get(src).and_then(|v| *v).ok_or_else(|| {
                AigError::Invalid(format!(
                    "node {} ({}) uses node {} which has not been lowered",
                    id,
                    node.op.op_name(),
                    src
                ))
            })
        };
        let inst = match &node.op {
            Op::Input { .. } => unreachable!(),
            Op::Const(t) => Inst::TensorConst(t.clone()),
            Op::Binary(op) => Inst::TensorBin {
                op: map_binary(*op),
                lhs: operand(node.inputs[0])?,
                rhs: operand(node.inputs[1])?,
            },
            Op::Unary(op) => Inst::TensorUnary {
                op: map_unary(*op),
                value: operand(node.inputs[0])?,
            },
            Op::Scalar(op, scalar) => Inst::TensorScalar {
                op: map_scalar(*op),
                value: operand(node.inputs[0])?,
                scalar: *scalar,
            },
            Op::Clip { min, max } => Inst::Clamp {
                value: operand(node.inputs[0])?,
                min: *min,
                max: *max,
            },
            Op::FusedElem(expr) => {
                let mut inputs = Vec::with_capacity(node.inputs.len());
                for &src in &node.inputs {
                    inputs.push(operand(src)?);
                }
                Inst::FusedElementwise {
                    inputs,
                    expr: map_expr(expr),
                    out_shape: node.shape.clone(),
                    out_dtype: node.dtype,
                }
            }
            Op::MatMul => Inst::MatMul {
                lhs: operand(node.inputs[0])?,
                rhs: operand(node.inputs[1])?,
            },
            Op::MatMulBias => Inst::MatMulBias {
                lhs: operand(node.inputs[0])?,
                rhs: operand(node.inputs[1])?,
                bias: operand(node.inputs[2])?,
            },
            Op::MatMulBiasAct { act } => Inst::MatMulBiasAct {
                lhs: operand(node.inputs[0])?,
                rhs: operand(node.inputs[1])?,
                bias: operand(node.inputs[2])?,
                act: map_unary(*act),
            },
            Op::Reshape(shape) => Inst::Reshape {
                value: operand(node.inputs[0])?,
                shape: shape.clone(),
            },
            Op::Transpose(dim0, dim1) => Inst::Transpose {
                value: operand(node.inputs[0])?,
                dim0: *dim0,
                dim1: *dim1,
            },
            Op::Permute(axes) => Inst::Permute {
                value: operand(node.inputs[0])?,
                axes: axes.clone(),
            },
            Op::Flatten => Inst::Flatten {
                value: operand(node.inputs[0])?,
            },
            Op::BroadcastTo(shape) => Inst::Broadcast {
                value: operand(node.inputs[0])?,
                shape: shape.clone(),
            },
            Op::Concat { axis } => {
                let mut inputs = Vec::with_capacity(node.inputs.len());
                for &src in &node.inputs {
                    inputs.push(operand(src)?);
                }
                Inst::Concat {
                    inputs,
                    axis: *axis,
                }
            }
            Op::Reduce { op, axis, keepdim } => Inst::Reduce {
                op: map_reduce(*op),
                value: operand(node.inputs[0])?,
                axis: Some(*axis),
                keepdim: *keepdim,
            },
            Op::ReduceAll(op) => Inst::Reduce {
                op: map_reduce(*op),
                value: operand(node.inputs[0])?,
                axis: None,
                keepdim: false,
            },
            Op::Softmax { axis } => Inst::Softmax {
                value: operand(node.inputs[0])?,
                axis: *axis,
            },
            Op::SoftmaxScaled { axis, scale } => Inst::SoftmaxScaled {
                value: operand(node.inputs[0])?,
                axis: *axis,
                scale: *scale,
            },
            Op::LogSoftmax { axis } => Inst::LogSoftmax {
                value: operand(node.inputs[0])?,
                axis: *axis,
            },
            Op::LayerNorm {
                normalized_shape,
                eps,
            } => {
                let value = operand(node.inputs[0])?;
                let weight = match node.inputs.get(1) {
                    Some(&src) => Some(operand(src)?),
                    None => None,
                };
                let bias = match node.inputs.get(2) {
                    Some(&src) => Some(operand(src)?),
                    None => None,
                };
                Inst::LayerNorm {
                    value,
                    weight,
                    bias,
                    normalized_shape: normalized_shape.clone(),
                    eps: *eps,
                }
            }
            Op::RmsNorm {
                normalized_shape,
                eps,
            } => {
                let value = operand(node.inputs[0])?;
                let weight = match node.inputs.get(1) {
                    Some(&src) => Some(operand(src)?),
                    None => None,
                };
                Inst::RmsNorm {
                    value,
                    weight,
                    normalized_shape: normalized_shape.clone(),
                    eps: *eps,
                }
            }
            Op::Embedding => Inst::Embedding {
                weight: operand(node.inputs[0])?,
                indices: operand(node.inputs[1])?,
            },
        };
        let ty = nyx_uir::infer_inst_type(&module_stub, &func, &inst).map_err(|e| {
            AigError::Invalid(format!(
                "cannot lower node {} ({}): {}",
                id,
                node.op.op_name(),
                e
            ))
        })?;
        match &ty {
            Ty::Tensor(tt) => {
                if tt.shape != node.shape || tt.dtype != node.dtype {
                    return Err(AigError::Invalid(format!(
                        "node {} ({}) expects shape {:?} dtype {} but UIR inferred shape {:?} dtype {}",
                        id,
                        node.op.op_name(),
                        node.shape,
                        node.dtype,
                        tt.shape,
                        tt.dtype
                    )));
                }
            }
            other => {
                return Err(AigError::Invalid(format!(
                    "node {} ({}) lowered to non-tensor UIR type {}",
                    id,
                    node.op.op_name(),
                    other
                )));
            }
        }
        let v = func.emit(entry, inst, ty.clone());
        values[id] = Some(v);
        value_types[id] = Some(ty);
    }

    let outputs = graph.outputs().to_vec();
    match outputs.len() {
        0 => {
            func.ret_ty = Ty::None;
            func.set_term(entry, Term::Return(None));
        }
        1 => {
            let o = outputs[0];
            let v = values
                .get(o)
                .and_then(|v| *v)
                .ok_or_else(|| AigError::Invalid(format!("graph output node {} is not live", o)))?;
            let ty = value_types[o]
                .clone()
                .ok_or_else(|| AigError::Invalid(format!("graph output node {} has no type", o)))?;
            func.ret_ty = ty;
            func.set_term(entry, Term::Return(Some(v)));
        }
        _ => {
            let mut out_vals = Vec::with_capacity(outputs.len());
            let mut out_tys = Vec::with_capacity(outputs.len());
            for &o in &outputs {
                let v = values.get(o).and_then(|v| *v).ok_or_else(|| {
                    AigError::Invalid(format!("graph output node {} is not live", o))
                })?;
                let ty = value_types[o].clone().ok_or_else(|| {
                    AigError::Invalid(format!("graph output node {} has no type", o))
                })?;
                out_vals.push(v);
                out_tys.push(ty);
            }
            let tuple_ty = Ty::Tuple(out_tys);
            let tuple_v = func.emit(entry, Inst::MakeTuple(out_vals), tuple_ty.clone());
            func.ret_ty = tuple_ty;
            func.set_term(entry, Term::Return(Some(tuple_v)));
        }
    }

    let mut module = Module::new("aig_graph");
    module.add_function(func);
    module.entry = Some("main".to_string());
    module.refresh_metadata();
    nyx_uir::verify(&module).map_err(|e| uir_error("verification of lowered AIG graph", e))?;
    Ok(module)
}

/// Lower, verify, optimize and re-verify an AIG graph as UIR.
pub fn compile_graph_to_uir(graph: &Graph) -> Result<(Module, OptReport)> {
    let mut module = graph_to_uir(graph)?;
    let report = nyx_uir::optimize(&mut module)
        .map_err(|e| uir_error("optimization of lowered AIG graph", e))?;
    nyx_uir::verify(&module).map_err(|e| uir_error("post-optimization verification", e))?;
    Ok((module, report))
}

fn input_names(graph: &Graph, ids: &[NodeId]) -> Vec<String> {
    ids.iter()
        .map(|&id| match &graph.node(id).unwrap().op {
            Op::Input { name } => name.clone(),
            _ => String::new(),
        })
        .collect()
}

/// Validate graph inputs with the exact error taxonomy of the legacy
/// [`Executor`](crate::Executor).
fn check_inputs(graph: &Graph, inputs: &[Tensor]) -> Result<()> {
    let input_ids = graph.input_ids();
    if input_ids.len() != inputs.len() {
        return Err(AigError::InputMismatch(format!(
            "graph expects {} input(s) {:?}, got {}",
            input_ids.len(),
            input_names(graph, &input_ids),
            inputs.len()
        )));
    }
    for (pos, &id) in input_ids.iter().enumerate() {
        let node = graph.node(id).unwrap();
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
        if t.device() != Device::Cpu {
            return Err(AigError::DeviceUnavailable(format!(
                "input '{}' lives on {} but this build executes on CPU only",
                name,
                t.device().name()
            )));
        }
    }
    Ok(())
}

/// Execute `graph` through the unified pipeline: AIG → UIR → verifier →
/// shared optimizer → UIR interpreter.  Returns outputs plus the optimizer
/// report and the optimized module.
pub fn run_graph_via_uir_with_report(graph: &Graph, inputs: &[Tensor]) -> Result<UirRunReport> {
    let (module, opt) = compile_graph_to_uir(graph)?;
    // `compile_graph_to_uir` already validated device and graph topology; only
    // the runtime inputs and the output contract remain to be checked.
    check_inputs(graph, inputs)?;
    let outputs = execute_module_via_uir(&module, graph, inputs)?;
    let values_after = module.funcs.iter().map(|f| f.values.len()).sum();
    Ok(UirRunReport {
        outputs,
        opt,
        module,
        values_after,
    })
}

/// Validate `inputs` against precomputed input specs (same error taxonomy as
/// [`check_inputs`]) without walking the graph or allocating its input list.
fn check_inputs_specs(specs: &[InputSpec], inputs: &[Tensor]) -> Result<()> {
    if specs.len() != inputs.len() {
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        return Err(AigError::InputMismatch(format!(
            "graph expects {} input(s) {:?}, got {}",
            specs.len(),
            names,
            inputs.len()
        )));
    }
    for (spec, t) in specs.iter().zip(inputs) {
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
    Ok(())
}

/// Execute an already compiled/verified/optimized UIR module derived from
/// `graph` with `inputs`.  The compiled-graph caller has already validated the
/// graph at compile time and checked devices on entry; this path only checks
/// the runtime input contract against cached [`InputSpec`]s and the output
/// shapes/dtypes, avoiding per-call whole-graph validation and allocation.
pub(crate) fn run_module_via_uir_compiled(
    module: &Module,
    compiled: &Arc<CompiledModule>,
    graph: &Graph,
    input_specs: &[InputSpec],
    inputs: &[Tensor],
) -> Result<Vec<Tensor>> {
    check_inputs_specs(input_specs, inputs)?;
    execute_module_via_uir_plan(module, Some(compiled), graph, inputs)
}

/// Execute a verified/optimized UIR module whose graph and inputs have already
/// been validated.  Checks the returned values against the graph's output
/// shapes/dtypes.
fn execute_module_via_uir(
    module: &Module,
    graph: &Graph,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>> {
    execute_module_via_uir_plan(module, None, graph, inputs)
}

fn execute_module_via_uir_plan(
    module: &Module,
    compiled: Option<&Arc<CompiledModule>>,
    graph: &Graph,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>> {
    let mut interp = match compiled {
        Some(plan) => Interpreter::with_compiled(module, Arc::clone(plan)),
        None => Interpreter::new(module),
    };
    let value = interp
        .run_entry_tensors(inputs)
        .map_err(|e| uir_error("interpreter execution", e))?;

    let outputs = match graph.outputs().len() {
        0 => {
            if !matches!(value, Value::None) {
                return Err(AigError::Invalid(format!(
                    "UIR entry returned {} for a graph with no outputs",
                    value.type_name()
                )));
            }
            Vec::new()
        }
        1 => match value {
            Value::Tensor(t) => vec![t],
            other => {
                return Err(AigError::Invalid(format!(
                    "UIR entry returned {} for a single-output graph",
                    other.type_name()
                )))
            }
        },
        n => match value {
            Value::Tuple(items) => {
                if items.len() != n {
                    return Err(AigError::Invalid(format!(
                        "UIR entry returned {} tuple elements for {} graph outputs",
                        items.len(),
                        n
                    )));
                }
                let mut outs = Vec::with_capacity(n);
                for item in items {
                    match item {
                        Value::Tensor(t) => outs.push(t),
                        other => {
                            return Err(AigError::Invalid(format!(
                                "UIR tuple output is {} instead of a tensor",
                                other.type_name()
                            )))
                        }
                    }
                }
                outs
            }
            other => {
                return Err(AigError::Invalid(format!(
                    "UIR entry returned {} for a {}-output graph",
                    other.type_name(),
                    n
                )))
            }
        },
    };

    // Guarantee that output shapes/dtypes agree with the graph contract.
    for (pos, (&oid, out)) in graph.outputs().iter().zip(outputs.iter()).enumerate() {
        let node = graph.node(oid).unwrap();
        if out.shape() != node.shape.as_slice() || out.dtype() != node.dtype {
            return Err(AigError::Invalid(format!(
                "UIR output {} has shape {:?} dtype {} but graph output node {} expects shape {:?} dtype {}",
                pos,
                out.shape(),
                out.dtype(),
                oid,
                node.shape,
                node.dtype
            )));
        }
    }
    Ok(outputs)
}

/// Execute `graph` via the unified UIR pipeline and return only the outputs.
pub fn run_graph_via_uir(graph: &Graph, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(run_graph_via_uir_with_report(graph, inputs)?.outputs)
}

/// True when the environment requests the UIR backend for AIG execution
/// (`NYXO_AIG_BACKEND=uir`, case-insensitive).
pub fn uir_backend_requested() -> bool {
    matches!(
        std::env::var("NYXO_AIG_BACKEND")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "uir" | "unified"
    )
}
