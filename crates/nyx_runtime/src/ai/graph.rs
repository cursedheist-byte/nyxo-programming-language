//! Tensor dataflow graph IR, optimization passes, planning, compilation and
//! execution exposed as `nyx_ai.graph`.
//!
//! Every operation is a thin, checked wrapper over `nyx_aig`: the graph is
//! validated (shapes, dtypes, devices) on every mutation, optimizations are
//! semantics-preserving rewrites verified by `nyx_aig`'s own test-suite and
//! execution always goes through the reference `Executor` or a compiled graph.

#![allow(dead_code)]

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use nyx_aig::exec::{ExecutionStats, Executor};
use nyx_aig::gpu::{GpuCompiledGraph, GpuExecutionStats};
use nyx_aig::ir::{ElemBinary, ElemUnary, Graph, GraphStats, OpCategory, ReduceOp, ScalarOp};
use nyx_aig::opt::{self, OptReport, PassReport};
use nyx_aig::plan::{self, CompiledGraph, KernelPlan, MemoryPlan};
use nyx_aig::serialize::{graph_from_json, graph_to_json};
use nyx_json::Json;
use nyx_tensor::gpu::GpuContext;
use nyx_tensor::{cpu, DType, Device, Tensor};

use super::tensor::{as_tensor, wrap_tensor};
use super::{
    as_bool, as_dtype, dict_of, gerr, json_to_value, kwarg, native_rc, new_native, opt_arg,
    req_arg, value_to_json,
};
use crate::interp::Interp;
use crate::value::{NyxError, Value};

// ---------------------------------------------------------------------------
// Payloads
// ---------------------------------------------------------------------------

pub struct GraphObj {
    pub graph: RefCell<Graph>,
}

pub struct CompiledGraphObj {
    pub compiled: RefCell<CompiledGraph>,
}

/// A compiled graph for the OpenCL subset.  The OpenCL context is opened
/// lazily on the first `run` (or explicitly through `open`), and the compiled
/// graph is reused across calls.  No CPU fallback exists on this path.
pub struct GpuCompiledGraphObj {
    pub compiled: RefCell<GpuCompiledGraph>,
    pub context: RefCell<Option<GpuContext>>,
}

fn wrap_graph(graph: Graph) -> Value {
    new_native(
        "graph.Graph",
        "Graph",
        "nyx_ai.graph",
        Rc::new(GraphObj {
            graph: RefCell::new(graph),
        }),
    )
}

fn wrap_compiled(c: CompiledGraph) -> Value {
    new_native(
        "graph.CompiledGraph",
        "CompiledGraph",
        "nyx_ai.graph",
        Rc::new(CompiledGraphObj {
            compiled: RefCell::new(c),
        }),
    )
}

fn wrap_gpu_compiled(c: GpuCompiledGraph) -> Value {
    new_native(
        "graph.GpuCompiledGraph",
        "GpuCompiledGraph",
        "nyx_ai.graph",
        Rc::new(GpuCompiledGraphObj {
            compiled: RefCell::new(c),
            context: RefCell::new(None),
        }),
    )
}

fn graph_obj(v: &Value) -> Option<Rc<GraphObj>> {
    native_rc::<GraphObj>(v)
}

fn compiled_obj(v: &Value) -> Option<Rc<CompiledGraphObj>> {
    native_rc::<CompiledGraphObj>(v)
}

fn gpu_compiled_obj(v: &Value) -> Option<Rc<GpuCompiledGraphObj>> {
    native_rc::<GpuCompiledGraphObj>(v)
}

fn gpu_open() -> Result<GpuContext, NyxError> {
    GpuContext::open_default()
        .map_err(|e| NyxError::new("RuntimeError", format!("OpenCL GPU unavailable: {}", e)))
}

fn gpu_exec_stats_to_value(s: &GpuExecutionStats) -> Value {
    dict_of(vec![
        ("nodes_executed", Value::Int(s.nodes_executed as i64)),
        ("inputs_uploaded", Value::Int(s.inputs_uploaded as i64)),
        (
            "constants_uploaded",
            Value::Int(s.constants_uploaded as i64),
        ),
        (
            "outputs_downloaded",
            Value::Int(s.outputs_downloaded as i64),
        ),
        ("values_released", Value::Int(s.values_released as i64)),
    ])
}

// ---------------------------------------------------------------------------
// Argument helpers
// ---------------------------------------------------------------------------

fn seq_items(v: &Value) -> Option<Vec<Value>> {
    match v {
        Value::List(items) => Some(items.borrow().clone()),
        Value::Tuple(items) => Some(items.as_ref().clone()),
        _ => None,
    }
}

fn tensor_arg(v: &Value, what: &str) -> Result<Tensor, NyxError> {
    as_tensor(v).ok_or_else(|| {
        NyxError::type_error(format!(
            "{} must be a Tensor (or Var holding one), got '{}'",
            what,
            v.type_name()
        ))
    })
}

fn tensors_arg(v: &Value, what: &str) -> Result<Vec<Tensor>, NyxError> {
    if let Some(t) = as_tensor(v) {
        return Ok(vec![t]);
    }
    let items = seq_items(v).ok_or_else(|| {
        NyxError::type_error(format!(
            "{} must be a Tensor or a list of Tensors, got '{}'",
            what,
            v.type_name()
        ))
    })?;
    items.iter().map(|x| tensor_arg(x, what)).collect()
}

fn node_id_arg(args: &[Value], idx: usize, what: &str) -> Result<usize, NyxError> {
    let v = args
        .get(idx)
        .ok_or_else(|| NyxError::type_error(format!("{}() missing node id argument", what)))?;
    if let Value::Int(n) = v {
        if *n >= 0 {
            return Ok(*n as usize);
        }
    }
    Err(NyxError::type_error(format!(
        "{}() node id must be a non-negative integer",
        what
    )))
}

fn opt_i64_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
) -> Result<Option<i64>, NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        None | Some(Value::None) => Ok(None),
        Some(v) => Ok(Some(super::as_i64(v, name)?)),
    }
}

fn resolve_axis(graph: &Graph, node: usize, axis: isize) -> Result<usize, NyxError> {
    let n = graph
        .node(node)
        .ok_or_else(|| NyxError::value_error(format!("unknown node id {}", node)))?;
    let ndim = n.shape.len() as isize;
    let resolved = if axis < 0 { axis + ndim } else { axis };
    if resolved < 0 || resolved >= ndim {
        return Err(NyxError::value_error(format!(
            "axis {} out of range for tensor of rank {}",
            axis, ndim
        )));
    }
    Ok(resolved as usize)
}

fn parse_elem_binary(name: &str) -> Result<ElemBinary, NyxError> {
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "add" | "+" => Ok(ElemBinary::Add),
        "sub" | "-" => Ok(ElemBinary::Sub),
        "mul" | "*" => Ok(ElemBinary::Mul),
        "div" | "/" => Ok(ElemBinary::Div),
        "pow" | "**" => Ok(ElemBinary::Pow),
        "max" | "maximum" => Ok(ElemBinary::Max),
        "min" | "minimum" => Ok(ElemBinary::Min),
        _ => Err(NyxError::value_error(format!(
            "unknown binary op '{}' (expected add, sub, mul, div, pow, max or min)",
            name
        ))),
    }
}

fn parse_elem_unary(name: &str) -> Result<ElemUnary, NyxError> {
    ElemUnary::from_name(&name.to_ascii_lowercase()).ok_or_else(|| {
        NyxError::value_error(format!(
            "unknown unary op '{}' (expected neg, abs, sqrt, exp, log, tanh, sigmoid, relu, gelu or silu)",
            name
        ))
    })
}

fn parse_scalar_op(name: &str) -> Result<ScalarOp, NyxError> {
    ScalarOp::from_name(&name.to_ascii_lowercase()).ok_or_else(|| {
        NyxError::value_error(format!(
            "unknown scalar op '{}' (expected add, sub, mul, div or pow)",
            name
        ))
    })
}

fn parse_reduce_op(name: &str) -> Result<ReduceOp, NyxError> {
    ReduceOp::from_name(&name.to_ascii_lowercase()).ok_or_else(|| {
        NyxError::value_error(format!(
            "unknown reduce op '{}' (expected sum, mean, max or min)",
            name
        ))
    })
}

// ---------------------------------------------------------------------------
// Value conversions
// ---------------------------------------------------------------------------

fn stats_to_value(s: &GraphStats) -> Value {
    dict_of(vec![
        ("nodes", Value::Int(s.nodes as i64)),
        ("inputs", Value::Int(s.inputs as i64)),
        ("constants", Value::Int(s.constants as i64)),
        ("elementwise", Value::Int(s.elementwise as i64)),
        ("fused", Value::Int(s.fused as i64)),
        ("matmuls", Value::Int(s.matmuls as i64)),
        ("matmul_biases", Value::Int(s.matmul_biases as i64)),
        ("shape_ops", Value::Int(s.shape_ops as i64)),
        ("concat", Value::Int(s.concat as i64)),
        ("reductions", Value::Int(s.reductions as i64)),
        ("softmax", Value::Int(s.softmax as i64)),
        ("normalizations", Value::Int(s.normalizations as i64)),
        ("embeddings", Value::Int(s.embeddings as i64)),
        ("const_bytes", Value::Int(s.const_bytes as i64)),
    ])
}

fn pass_report_to_value(p: &PassReport) -> Value {
    dict_of(vec![
        ("folded", Value::Int(p.folded as i64)),
        ("simplified", Value::Int(p.simplified as i64)),
        ("cse", Value::Int(p.cse as i64)),
        ("matmul_bias_fused", Value::Int(p.matmul_bias_fused as i64)),
        (
            "matmul_bias_act_fused",
            Value::Int(p.matmul_bias_act_fused as i64),
        ),
        (
            "softmax_scaled_fused",
            Value::Int(p.softmax_scaled_fused as i64),
        ),
        ("fused", Value::Int(p.fused as i64)),
        ("dead", Value::Int(p.dead as i64)),
    ])
}

fn opt_report_to_value(r: &OptReport) -> Value {
    dict_of(vec![
        ("iterations", Value::Int(r.iterations as i64)),
        ("nodes_before", Value::Int(r.nodes_before as i64)),
        ("nodes_after", Value::Int(r.nodes_after as i64)),
        ("fused_groups", Value::Int(r.fused_groups as i64)),
        ("folded", Value::Int(r.passes.folded as i64)),
        ("simplified", Value::Int(r.passes.simplified as i64)),
        ("cse", Value::Int(r.passes.cse as i64)),
        (
            "matmul_bias_fused",
            Value::Int(r.passes.matmul_bias_fused as i64),
        ),
        (
            "matmul_bias_act_fused",
            Value::Int(r.passes.matmul_bias_act_fused as i64),
        ),
        (
            "softmax_scaled_fused",
            Value::Int(r.passes.softmax_scaled_fused as i64),
        ),
        ("fused", Value::Int(r.passes.fused as i64)),
        ("dead", Value::Int(r.passes.dead as i64)),
        ("total_changes", Value::Int(r.total_changes() as i64)),
    ])
}

fn exec_stats_to_value(s: &ExecutionStats) -> Value {
    dict_of(vec![
        ("nodes_executed", Value::Int(s.nodes_executed as i64)),
        ("values_released", Value::Int(s.values_released as i64)),
        (
            "intermediate_bytes",
            Value::Int(s.intermediate_bytes as i64),
        ),
        ("peak_live_bytes", Value::Int(s.peak_live_bytes as i64)),
        ("fused_nodes", Value::Int(s.fused_nodes as i64)),
    ])
}

fn memory_plan_to_value(m: &MemoryPlan) -> Value {
    let slots: Vec<Value> = m
        .slots
        .iter()
        .map(|s| {
            let assigned: Vec<Value> = s.assigned.iter().map(|&id| Value::Int(id as i64)).collect();
            dict_of(vec![
                ("id", Value::Int(s.id as i64)),
                ("bytes", Value::Int(s.bytes as i64)),
                ("constant", Value::Bool(s.constant)),
                ("assigned", Value::list(assigned)),
            ])
        })
        .collect();
    dict_of(vec![
        ("slots", Value::list(slots)),
        ("slot_count", Value::Int(m.slots.len() as i64)),
        ("peak_bytes", Value::Int(m.peak_bytes as i64)),
        ("naive_bytes", Value::Int(m.naive_bytes as i64)),
        (
            "intermediate_bytes",
            Value::Int(m.intermediate_bytes as i64),
        ),
        ("reused_buffers", Value::Int(m.reused_buffers as i64)),
        (
            "saved_bytes",
            Value::Int((m.naive_bytes.saturating_sub(m.peak_bytes)) as i64),
        ),
    ])
}

fn kernel_plan_to_value(p: &KernelPlan) -> Value {
    let sel: Vec<Value> = p
        .selected
        .iter()
        .map(|s| {
            dict_of(vec![
                ("node", Value::Int(s.node as i64)),
                ("class", Value::str(s.key.class.name())),
                ("label", Value::str(&s.key.label())),
                ("implementation", Value::str(s.implementation)),
                ("dtype", Value::str(s.key.dtype.name())),
                (
                    "shape",
                    Value::list(s.key.shape.iter().map(|&d| Value::Int(d as i64)).collect()),
                ),
            ])
        })
        .collect();
    let mut counts: Vec<(String, usize)> = Vec::new();
    for (class, n) in p.class_counts() {
        counts.push((class.name().to_string(), n));
    }
    counts.sort();
    let counts_v: Vec<Value> = counts
        .into_iter()
        .map(|(k, n)| {
            dict_of(vec![
                ("class", Value::str(&k)),
                ("count", Value::Int(n as i64)),
            ])
        })
        .collect();
    dict_of(vec![
        ("selected", Value::list(sel)),
        ("len", Value::Int(p.len() as i64)),
        ("class_counts", Value::list(counts_v)),
    ])
}

fn graph_to_value(graph: &Graph) -> Value {
    json_to_value(&graph_to_json(graph))
}

fn value_to_graph(v: &Value) -> Result<Graph, NyxError> {
    if let Some(g) = graph_obj(v) {
        return Ok(g.graph.borrow().clone());
    }
    match v {
        Value::Str(s) => {
            let j = Json::parse(&**s).map_err(super::jerr)?;
            graph_from_json(&j).map_err(gerr)
        }
        other => {
            let j = value_to_json(other)?;
            graph_from_json(&j).map_err(gerr)
        }
    }
}

fn run_to_values(outs: Vec<Tensor>) -> Value {
    Value::list(outs.into_iter().map(wrap_tensor).collect())
}

fn feed_tensors(v: &Value, name: &str) -> Result<Vec<(String, Tensor)>, NyxError> {
    if let Value::Dict(d) = v {
        let mut out = Vec::new();
        for (k, val) in d.borrow().entries.iter() {
            let n = match k {
                Value::Str(s) => s.to_string(),
                other => {
                    return Err(NyxError::type_error(format!(
                        "{} feed keys must be strings, got '{}'",
                        name,
                        other.type_name()
                    )))
                }
            };
            out.push((n, tensor_arg(val, name)?));
        }
        return Ok(out);
    }
    Err(NyxError::type_error(format!(
        "{} expects a dict of {{name: tensor}}, got '{}'",
        name,
        v.type_name()
    )))
}

fn add_binary_from_args(
    g: &mut Graph,
    op: ElemBinary,
    args: &[Value],
    name: &str,
) -> Result<Value, NyxError> {
    let a = node_id_arg(args, 1, name)?;
    let b = node_id_arg(args, 2, name)?;
    Ok(Value::Int(g.binary(op, a, b).map_err(gerr)? as i64))
}

// ---------------------------------------------------------------------------
// Graph methods
// ---------------------------------------------------------------------------

fn graph_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let obj = graph_obj(recv).ok_or_else(|| NyxError::type_error("expected a Graph"))?;
    if name == "__repr__" || name == "__str__" {
        let g = obj.graph.borrow();
        return Ok(Value::str(&format!(
            "Graph(nodes={}, outputs={})",
            g.len(),
            g.outputs().len()
        )));
    }
    let mut g = obj.graph.borrow_mut();
    let out = match name {
        "input" => {
            let nm = super::as_string(req_arg(args, kwargs, 1, "name", "input")?, "name")?;
            let shape_v = req_arg(args, kwargs, 2, "shape", "input")?;
            let shape = super::as_shape(shape_v, "shape")?;
            let dtype = match opt_arg(args, kwargs, 3, "dtype") {
                Some(v) if !matches!(v, Value::None) => as_dtype(v)?,
                _ => DType::F32,
            };
            Value::Int(g.input(&nm, &shape, dtype).map_err(gerr)? as i64)
        }
        "constant" | "const" => {
            let t = tensor_arg(req_arg(args, kwargs, 1, "tensor", "constant")?, "tensor")?;
            Value::Int(g.constant(t) as i64)
        }
        "set_outputs" => {
            let items = seq_items(req_arg(args, kwargs, 1, "outputs", "set_outputs")?)
                .ok_or_else(|| NyxError::type_error("set_outputs() expects a list of node ids"))?;
            let mut ids = Vec::with_capacity(items.len());
            for it in &items {
                match it {
                    Value::Int(n) if *n >= 0 => ids.push(*n as usize),
                    other => {
                        return Err(NyxError::type_error(format!(
                            "set_outputs() expects non-negative node ids, got '{}'",
                            other.type_name()
                        )))
                    }
                }
            }
            g.set_outputs(&ids).map_err(gerr)?;
            Value::None
        }
        "outputs" => Value::list(
            g.outputs()
                .iter()
                .map(|&id| Value::Int(id as i64))
                .collect(),
        ),
        "set_name" => {
            let id = node_id_arg(args, 1, "set_name")?;
            let nm = super::as_string(req_arg(args, kwargs, 2, "name", "set_name")?, "name")?;
            g.set_name(id, &nm).map_err(gerr)?;
            Value::None
        }
        "add" => add_binary_from_args(&mut g, ElemBinary::Add, args, "add")?,
        "sub" => add_binary_from_args(&mut g, ElemBinary::Sub, args, "sub")?,
        "mul" => add_binary_from_args(&mut g, ElemBinary::Mul, args, "mul")?,
        "div" => add_binary_from_args(&mut g, ElemBinary::Div, args, "div")?,
        "pow" => add_binary_from_args(&mut g, ElemBinary::Pow, args, "pow")?,
        "maximum" => add_binary_from_args(&mut g, ElemBinary::Max, args, "maximum")?,
        "minimum" => add_binary_from_args(&mut g, ElemBinary::Min, args, "minimum")?,
        "binary" => {
            let op_name = super::as_string(req_arg(args, kwargs, 1, "op", "binary")?, "op")?;
            let op = parse_elem_binary(&op_name)?;
            let a = node_id_arg(args, 2, "binary")?;
            let b = node_id_arg(args, 3, "binary")?;
            Value::Int(g.binary(op, a, b).map_err(gerr)? as i64)
        }
        "unary" => {
            let op_name = super::as_string(req_arg(args, kwargs, 1, "op", "unary")?, "op")?;
            let op = parse_elem_unary(&op_name)?;
            let a = node_id_arg(args, 2, "unary")?;
            Value::Int(g.unary(op, a).map_err(gerr)? as i64)
        }
        "neg" | "abs" | "sqrt" | "exp" | "log" | "tanh" | "sigmoid" | "relu" | "gelu" | "silu" => {
            let op = parse_elem_unary(name)?;
            let a = node_id_arg(args, 1, name)?;
            Value::Int(g.unary(op, a).map_err(gerr)? as i64)
        }
        "scalar" => {
            let op_name = super::as_string(req_arg(args, kwargs, 1, "op", "scalar")?, "op")?;
            let op = parse_scalar_op(&op_name)?;
            let a = node_id_arg(args, 2, "scalar")?;
            let s = super::as_f64(req_arg(args, kwargs, 3, "value", "scalar")?, "value")?;
            Value::Int(g.scalar(op, a, s).map_err(gerr)? as i64)
        }
        "scale" | "add_scalar" | "mul_scalar" => {
            let a = node_id_arg(args, 1, name)?;
            let s = super::as_f64(req_arg(args, kwargs, 2, "value", name)?, "value")?;
            let op = match name {
                "add_scalar" => ScalarOp::Add,
                "mul_scalar" => ScalarOp::Mul,
                _ => ScalarOp::Mul,
            };
            Value::Int(g.scalar(op, a, s).map_err(gerr)? as i64)
        }
        "clip" => {
            let a = node_id_arg(args, 1, "clip")?;
            let min = match opt_arg(args, kwargs, 2, "min") {
                Some(v) if !matches!(v, Value::None) => super::as_f64(v, "min")?,
                _ => f64::NEG_INFINITY,
            };
            let max = match opt_arg(args, kwargs, 3, "max") {
                Some(v) if !matches!(v, Value::None) => super::as_f64(v, "max")?,
                _ => f64::INFINITY,
            };
            Value::Int(g.clip(a, min, max).map_err(gerr)? as i64)
        }
        "matmul" => {
            let a = node_id_arg(args, 1, "matmul")?;
            let b = node_id_arg(args, 2, "matmul")?;
            Value::Int(g.matmul(a, b).map_err(gerr)? as i64)
        }
        "matmul_bias" => {
            let a = node_id_arg(args, 1, "matmul_bias")?;
            let b = node_id_arg(args, 2, "matmul_bias")?;
            let bias = node_id_arg(args, 3, "matmul_bias")?;
            Value::Int(g.matmul_bias(a, b, bias).map_err(gerr)? as i64)
        }
        "matmul_bias_act" => {
            let a = node_id_arg(args, 1, "matmul_bias_act")?;
            let b = node_id_arg(args, 2, "matmul_bias_act")?;
            let bias = node_id_arg(args, 3, "matmul_bias_act")?;
            let act_name =
                super::as_string(req_arg(args, kwargs, 4, "act", "matmul_bias_act")?, "act")?;
            let act = parse_elem_unary(&act_name)?;
            Value::Int(g.matmul_bias_act(a, b, bias, act).map_err(gerr)? as i64)
        }
        "reshape" => {
            let a = node_id_arg(args, 1, "reshape")?;
            let shape_v = req_arg(args, kwargs, 2, "shape", "reshape")?;
            let shape = super::as_shape(shape_v, "shape")?;
            Value::Int(g.reshape(a, &shape).map_err(gerr)? as i64)
        }
        "transpose" => {
            let a = node_id_arg(args, 1, "transpose")?;
            let d0 = super::as_isize(req_arg(args, kwargs, 2, "d0", "transpose")?, "d0")?;
            let d1 = super::as_isize(req_arg(args, kwargs, 3, "d1", "transpose")?, "d1")?;
            let d0 = resolve_axis(&g, a, d0)?;
            let d1 = resolve_axis(&g, a, d1)?;
            Value::Int(g.transpose(a, d0, d1).map_err(gerr)? as i64)
        }
        "t" => {
            let a = node_id_arg(args, 1, "t")?;
            let d0 = super::as_isize(req_arg(args, kwargs, 2, "d0", "t")?, "d0")?;
            let d1 = super::as_isize(req_arg(args, kwargs, 3, "d1", "t")?, "d1")?;
            let d0 = resolve_axis(&g, a, d0)?;
            let d1 = resolve_axis(&g, a, d1)?;
            Value::Int(g.transpose(a, d0, d1).map_err(gerr)? as i64)
        }
        "permute" => {
            let a = node_id_arg(args, 1, "permute")?;
            let axes_v = req_arg(args, kwargs, 2, "axes", "permute")?;
            let raw = super::value_to_usize_list(axes_v, "axes")?;
            let ndim = g.node(a).map(|n| n.shape.len()).unwrap_or(0) as isize;
            let mut axes = Vec::with_capacity(raw.len());
            for ax in raw {
                let s = ax as isize;
                let r = if s < 0 { s + ndim } else { s };
                if r < 0 || r >= ndim {
                    return Err(NyxError::value_error(format!(
                        "permute axis {} out of range for rank {}",
                        ax, ndim
                    )));
                }
                axes.push(r as usize);
            }
            Value::Int(g.permute(a, &axes).map_err(gerr)? as i64)
        }
        "flatten" => {
            let a = node_id_arg(args, 1, "flatten")?;
            Value::Int(g.flatten(a).map_err(gerr)? as i64)
        }
        "broadcast_to" => {
            let a = node_id_arg(args, 1, "broadcast_to")?;
            let shape =
                super::as_shape(req_arg(args, kwargs, 2, "shape", "broadcast_to")?, "shape")?;
            Value::Int(g.broadcast_to(a, &shape).map_err(gerr)? as i64)
        }
        "concat" => {
            let items = seq_items(req_arg(args, kwargs, 1, "inputs", "concat")?)
                .ok_or_else(|| NyxError::type_error("concat() expects a list of node ids"))?;
            let mut ids = Vec::with_capacity(items.len());
            for it in &items {
                match it {
                    Value::Int(n) if *n >= 0 => ids.push(*n as usize),
                    other => {
                        return Err(NyxError::type_error(format!(
                            "concat() expects node ids, got '{}'",
                            other.type_name()
                        )))
                    }
                }
            }
            let axis_i = opt_i64_arg(args, kwargs, 2, "axis")?.unwrap_or(0);
            let first = ids
                .first()
                .copied()
                .ok_or_else(|| NyxError::value_error("concat() requires at least one input"))?;
            let axis = resolve_axis(&g, first, axis_i as isize)?;
            Value::Int(g.concat(&ids, axis).map_err(gerr)? as i64)
        }
        "reduce" => {
            let op_name = super::as_string(req_arg(args, kwargs, 1, "op", "reduce")?, "op")?;
            let op = parse_reduce_op(&op_name)?;
            let a = node_id_arg(args, 2, "reduce")?;
            let axis_i = opt_i64_arg(args, kwargs, 3, "axis")?.unwrap_or(-1);
            let axis = resolve_axis(&g, a, axis_i as isize)?;
            let keepdim = match opt_arg(args, kwargs, 4, "keepdim") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "keepdim")?,
                _ => false,
            };
            Value::Int(g.reduce(op, a, axis, keepdim).map_err(gerr)? as i64)
        }
        "reduce_all" => {
            let op_name = super::as_string(req_arg(args, kwargs, 1, "op", "reduce_all")?, "op")?;
            let op = parse_reduce_op(&op_name)?;
            let a = node_id_arg(args, 2, "reduce_all")?;
            Value::Int(g.reduce_all(op, a).map_err(gerr)? as i64)
        }
        "sum" | "mean" | "max" | "min" => {
            let op = match name {
                "sum" => ReduceOp::Sum,
                "mean" => ReduceOp::Mean,
                "max" => ReduceOp::Max,
                _ => ReduceOp::Min,
            };
            let a = node_id_arg(args, 1, name)?;
            let axis_arg = opt_i64_arg(args, kwargs, 2, "axis")?;
            let keepdim = match opt_arg(args, kwargs, 3, "keepdim") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "keepdim")?,
                _ => false,
            };
            match axis_arg {
                None => Value::Int(g.reduce_all(op, a).map_err(gerr)? as i64),
                Some(ax) => {
                    let axis = resolve_axis(&g, a, ax as isize)?;
                    Value::Int(g.reduce(op, a, axis, keepdim).map_err(gerr)? as i64)
                }
            }
        }
        "softmax" | "log_softmax" => {
            let a = node_id_arg(args, 1, name)?;
            let axis_i = opt_i64_arg(args, kwargs, 2, "axis")?.unwrap_or(-1);
            let axis = resolve_axis(&g, a, axis_i as isize)?;
            let id = if name == "softmax" {
                g.softmax(a, axis)
            } else {
                g.log_softmax(a, axis)
            };
            Value::Int(id.map_err(gerr)? as i64)
        }
        "layer_norm" | "rms_norm" => {
            let x = node_id_arg(args, 1, name)?;
            let weight = match opt_arg(args, kwargs, 2, "weight") {
                Some(v) if !matches!(v, Value::None) => Some(node_id_value(v, "weight")?),
                _ => None,
            };
            let (bias, ns_idx) = if name == "layer_norm" {
                let b = match opt_arg(args, kwargs, 3, "bias") {
                    Some(v) if !matches!(v, Value::None) => Some(node_id_value(v, "bias")?),
                    _ => None,
                };
                (b, 4)
            } else {
                (None, 3)
            };
            let ns_v = req_arg(args, kwargs, ns_idx, "normalized_shape", name)?;
            let ns = super::as_shape(ns_v, "normalized_shape")?;
            let eps = match opt_arg(args, kwargs, ns_idx + 1, "eps") {
                Some(v) if !matches!(v, Value::None) => super::as_f64(v, "eps")?,
                _ => 1e-5,
            };
            let id = if name == "layer_norm" {
                g.layer_norm(x, weight, bias, &ns, eps)
            } else {
                g.rms_norm(x, weight, &ns, eps)
            };
            Value::Int(id.map_err(gerr)? as i64)
        }
        "embedding" => {
            let w = node_id_arg(args, 1, "embedding")?;
            let idx = node_id_arg(args, 2, "embedding")?;
            Value::Int(g.embedding(w, idx).map_err(gerr)? as i64)
        }
        "set_device" => {
            let dev_v = req_arg(args, kwargs, 1, "device", "set_device")?;
            let dev = if let Value::Str(s) = dev_v {
                Device::parse(&**s).map_err(super::terr)?
            } else {
                super::as_device(dev_v)?
            };
            g.set_device(dev);
            Value::None
        }
        "validate_device" => {
            g.validate_device().map_err(gerr)?;
            Value::None
        }
        "validate" => {
            g.validate().map_err(gerr)?;
            Value::None
        }
        "stats" => stats_to_value(&g.stats()),
        "len" | "__len__" => Value::Int(g.len() as i64),
        "is_empty" => Value::Bool(g.is_empty()),
        "node_info" => {
            let id = node_id_arg(args, 1, "node_info")?;
            let n = g
                .node(id)
                .ok_or_else(|| NyxError::value_error(format!("unknown node id {}", id)))?;
            let inputs: Vec<Value> = n.inputs.iter().map(|&i| Value::Int(i as i64)).collect();
            let shape: Vec<Value> = n.shape.iter().map(|&d| Value::Int(d as i64)).collect();
            let category = match n.op.category() {
                OpCategory::Input => "input",
                OpCategory::Const => "const",
                OpCategory::Elementwise => "elementwise",
                OpCategory::FusedElementwise => "fused_elementwise",
                OpCategory::MatMul => "matmul",
                OpCategory::MatMulBias => "matmul_bias",
                OpCategory::Shape => "shape",
                OpCategory::Concat => "concat",
                OpCategory::Reduce => "reduce",
                OpCategory::Softmax => "softmax",
                OpCategory::Normalization => "normalization",
                OpCategory::Embedding => "embedding",
            };
            dict_of(vec![
                ("id", Value::Int(id as i64)),
                ("op", Value::str(n.op.op_name())),
                ("category", Value::str(category)),
                ("inputs", Value::list(inputs)),
                ("shape", Value::list(shape)),
                ("dtype", Value::str(n.dtype.name())),
                ("device", Value::str(&n.device.name())),
            ])
        }
        "to_json" | "to_dict" => graph_to_value(&g),
        "optimize" => {
            let r = opt::optimize(&mut g);
            opt_report_to_value(&r)
        }
        "compile" => {
            let cg = CompiledGraph::compile(&g).map_err(gerr)?;
            drop(g);
            return Ok(wrap_compiled(cg));
        }
        "compile_gpu" => {
            let cg = GpuCompiledGraph::compile(&g).map_err(gerr)?;
            drop(g);
            return Ok(wrap_gpu_compiled(cg));
        }
        "run_gpu" => {
            let ins = tensors_arg(req_arg(args, kwargs, 1, "inputs", name)?, "inputs")?;
            let mut c = GpuCompiledGraph::compile(&g).map_err(gerr)?;
            drop(g);
            let ctx = gpu_open()?;
            let outs = c.run(&ctx, ctx.default_stream(), &ins).map_err(gerr)?;
            return Ok(run_to_values(outs));
        }
        "run" | "execute" => {
            let ins = tensors_arg(req_arg(args, kwargs, 1, "inputs", name)?, "inputs")?;
            let mut ex = Executor::new();
            let outs = ex.run(&g, &ins).map_err(gerr)?;
            let stats = exec_stats_to_value(&ex.stats);
            drop(g);
            return Ok(dict_of(vec![
                ("outputs", run_to_values(outs)),
                ("stats", stats),
            ]));
        }
        "save" => {
            let path = super::as_string(req_arg(args, kwargs, 1, "path", "save")?, "path")?;
            let j = graph_to_json(&g);
            if let Some(parent) = Path::new(&path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        NyxError::runtime_error(format!(
                            "cannot create '{}': {}",
                            parent.display(),
                            e
                        ))
                    })?;
                }
            }
            std::fs::write(&path, j.stringify())
                .map_err(|e| NyxError::runtime_error(format!("cannot write '{}': {}", path, e)))?;
            Value::str(&path)
        }
        other => {
            return Err(NyxError::attribute_error(format!(
                "Graph has no method '{}'",
                other
            )))
        }
    };
    Ok(out)
}

fn node_id_value(v: &Value, what: &str) -> Result<usize, NyxError> {
    if let Value::Int(n) = v {
        if *n >= 0 {
            return Ok(*n as usize);
        }
    }
    Err(NyxError::type_error(format!(
        "{} must be a non-negative node id, got '{}'",
        what,
        v.type_name()
    )))
}

// ---------------------------------------------------------------------------
// Compiled graph methods
// ---------------------------------------------------------------------------

fn compiled_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let obj = compiled_obj(recv).ok_or_else(|| NyxError::type_error("expected a CompiledGraph"))?;
    if name == "__repr__" || name == "__str__" {
        let c = obj.compiled.borrow();
        return Ok(Value::str(&format!(
            "CompiledGraph(inputs={}, kernels={}, peak_bytes={})",
            c.inputs.len(),
            c.kernel_plan.len(),
            c.memory.peak_bytes
        )));
    }
    match name {
        "run" | "execute" => {
            let ins = tensors_arg(req_arg(args, kwargs, 1, "inputs", name)?, "inputs")?;
            let mut c = obj.compiled.borrow_mut();
            let outs = c.run(&ins).map_err(gerr)?;
            Ok(run_to_values(outs))
        }
        "run_named" => {
            let feed = feed_tensors(req_arg(args, kwargs, 1, "feed", "run_named")?, "run_named")?;
            let refs: Vec<(&str, Tensor)> =
                feed.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
            let mut c = obj.compiled.borrow_mut();
            let outs = c.run_named(&refs).map_err(gerr)?;
            Ok(run_to_values(outs))
        }
        "last_stats" => {
            let c = obj.compiled.borrow();
            Ok(match c.last_stats() {
                Some(s) => exec_stats_to_value(s),
                None => Value::None,
            })
        }
        "validate" => {
            obj.compiled.borrow().validate().map_err(gerr)?;
            Ok(Value::None)
        }
        "is_cpu_only" => Ok(Value::Bool(obj.compiled.borrow().is_cpu_only())),
        "report" => Ok(opt_report_to_value(&obj.compiled.borrow().report)),
        "memory" | "memory_plan" => Ok(memory_plan_to_value(&obj.compiled.borrow().memory)),
        "kernel_plan" | "plan" => Ok(kernel_plan_to_value(&obj.compiled.borrow().kernel_plan)),
        "inputs" => {
            let c = obj.compiled.borrow();
            Ok(Value::list(
                c.inputs
                    .iter()
                    .map(|s| {
                        dict_of(vec![
                            ("name", Value::str(&s.name)),
                            (
                                "shape",
                                Value::list(
                                    s.shape.iter().map(|&d| Value::Int(d as i64)).collect(),
                                ),
                            ),
                            ("dtype", Value::str(s.dtype.name())),
                        ])
                    })
                    .collect(),
            ))
        }
        "stats" => Ok(stats_to_value(&obj.compiled.borrow().graph.stats())),
        "graph" => Ok(graph_to_value(&obj.compiled.borrow().graph)),
        "to_json" | "to_dict" => Ok(graph_to_value(&obj.compiled.borrow().graph)),
        other => Err(NyxError::attribute_error(format!(
            "CompiledGraph has no method '{}'",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// GPU-compiled graph methods
// ---------------------------------------------------------------------------

fn gpu_compiled_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let obj = gpu_compiled_obj(recv)
        .ok_or_else(|| NyxError::type_error("expected a GpuCompiledGraph"))?;
    if name == "__repr__" || name == "__str__" {
        let c = obj.compiled.borrow();
        return Ok(Value::str(&format!(
            "GpuCompiledGraph(inputs={}, nodes={}, open={})",
            c.inputs.len(),
            c.graph.len(),
            obj.context.borrow().is_some()
        )));
    }
    match name {
        "open" => {
            let mut ctx = obj.context.borrow_mut();
            if ctx.is_none() {
                *ctx = Some(gpu_open()?);
            }
            Ok(Value::Bool(true))
        }
        "is_open" => Ok(Value::Bool(obj.context.borrow().is_some())),
        "run" | "execute" => {
            let ins = tensors_arg(req_arg(args, kwargs, 1, "inputs", name)?, "inputs")?;
            let mut c = obj.compiled.borrow_mut();
            let mut ctx_slot = obj.context.borrow_mut();
            if ctx_slot.is_none() {
                *ctx_slot = Some(gpu_open()?);
            }
            let ctx = ctx_slot.as_ref().unwrap();
            let outs = c.run(ctx, ctx.default_stream(), &ins).map_err(gerr)?;
            Ok(run_to_values(outs))
        }
        "last_stats" => {
            let c = obj.compiled.borrow();
            Ok(match c.last_stats() {
                Some(s) => gpu_exec_stats_to_value(s),
                None => Value::None,
            })
        }
        "inputs" => {
            let c = obj.compiled.borrow();
            Ok(Value::list(
                c.inputs
                    .iter()
                    .map(|s| {
                        dict_of(vec![
                            ("name", Value::str(&s.name)),
                            (
                                "shape",
                                Value::list(
                                    s.shape.iter().map(|&d| Value::Int(d as i64)).collect(),
                                ),
                            ),
                            ("dtype", Value::str(s.dtype.name())),
                        ])
                    })
                    .collect(),
            ))
        }
        "report" => {
            let c = obj.compiled.borrow();
            Ok(dict_of(vec![
                ("folded", Value::Int(c.folded as i64)),
                ("simplified", Value::Int(c.simplified as i64)),
                ("cse", Value::Int(c.cse_removed as i64)),
                ("dead", Value::Int(c.dead_removed as i64)),
            ]))
        }
        "stats" => Ok(stats_to_value(&obj.compiled.borrow().graph.stats())),
        "graph" | "to_json" | "to_dict" => Ok(graph_to_value(&obj.compiled.borrow().graph)),
        other => Err(NyxError::attribute_error(format!(
            "GpuCompiledGraph has no method '{}'",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Attribute lookup and method dispatch
// ---------------------------------------------------------------------------

pub fn get_attr(value: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    if graph_obj(value).is_some()
        || compiled_obj(value).is_some()
        || gpu_compiled_obj(value).is_some()
    {
        return Some(Ok(super::method_value(value, name)));
    }
    None
}

pub fn call_method(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let recv = args.first()?;
    if graph_obj(recv).is_some() {
        return Some(graph_method(name, recv, args, kwargs));
    }
    if compiled_obj(recv).is_some() {
        return Some(compiled_method(name, recv, args, kwargs));
    }
    if gpu_compiled_obj(recv).is_some() {
        return Some(gpu_compiled_method(name, recv, args, kwargs));
    }
    None
}

// ---------------------------------------------------------------------------
// Constructors and static methods
// ---------------------------------------------------------------------------

pub fn construct(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let res = match key {
        "graph.Graph" => (|| {
            if let Some(first) = args.first() {
                match first {
                    Value::Dict(_) => return Ok(wrap_graph(value_to_graph(first)?)),
                    Value::Str(s) => {
                        if Path::new(&**s).exists() {
                            let text = std::fs::read_to_string(&**s).map_err(|e| {
                                NyxError::runtime_error(format!("cannot read '{}': {}", s, e))
                            })?;
                            let j = Json::parse(&text).map_err(super::jerr)?;
                            return Ok(wrap_graph(graph_from_json(&j).map_err(gerr)?));
                        }
                    }
                    _ => {}
                }
            }
            if let Some(v) = kwarg(kwargs, "json") {
                return Ok(wrap_graph(value_to_graph(v)?));
            }
            Ok(wrap_graph(Graph::new()))
        })(),
        "graph.CompiledGraph" => (|| {
            let gv = opt_arg(args, kwargs, 0, "graph")
                .ok_or_else(|| NyxError::type_error("CompiledGraph() missing 'graph'"))?;
            let g = value_to_graph(gv)?;
            Ok(wrap_compiled(CompiledGraph::compile(&g).map_err(gerr)?))
        })(),
        "graph.GpuCompiledGraph" => (|| {
            let gv = opt_arg(args, kwargs, 0, "graph")
                .ok_or_else(|| NyxError::type_error("GpuCompiledGraph() missing 'graph'"))?;
            let g = value_to_graph(gv)?;
            Ok(wrap_gpu_compiled(
                GpuCompiledGraph::compile(&g).map_err(gerr)?,
            ))
        })(),
        _ => return None,
    };
    Some(res)
}

pub fn static_call(
    key: &str,
    name: &str,
    args: &[Value],
    _kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    let res = match (key, name) {
        ("graph.Graph", "from_json" | "load") => (|| {
            let v = args
                .first()
                .ok_or_else(|| NyxError::type_error(format!("Graph.{}() missing input", name)))?;
            let g = match v {
                Value::Str(s) => {
                    if Path::new(&**s).exists() {
                        let text = std::fs::read_to_string(&**s).map_err(|e| {
                            NyxError::runtime_error(format!("cannot read '{}': {}", s, e))
                        })?;
                        let j = Json::parse(&text).map_err(super::jerr)?;
                        graph_from_json(&j).map_err(gerr)?
                    } else {
                        let j = Json::parse(&**s).map_err(super::jerr)?;
                        graph_from_json(&j).map_err(gerr)?
                    }
                }
                other => value_to_graph(other)?,
            };
            Ok(wrap_graph(g))
        })(),
        ("graph.Graph", "from_dict" | "parse") => (|| {
            let v = args
                .first()
                .ok_or_else(|| NyxError::type_error("Graph.from_dict() missing input"))?;
            Ok(wrap_graph(value_to_graph(v)?))
        })(),
        ("graph.CompiledGraph", "compile") => (|| {
            let v = args
                .first()
                .ok_or_else(|| NyxError::type_error("CompiledGraph.compile() missing 'graph'"))?;
            let g = value_to_graph(v)?;
            Ok(wrap_compiled(CompiledGraph::compile(&g).map_err(gerr)?))
        })(),
        ("graph.GpuCompiledGraph", "compile") => (|| {
            let v = args.first().ok_or_else(|| {
                NyxError::type_error("GpuCompiledGraph.compile() missing 'graph'")
            })?;
            let g = value_to_graph(v)?;
            Ok(wrap_gpu_compiled(
                GpuCompiledGraph::compile(&g).map_err(gerr)?,
            ))
        })(),
        _ => return None,
    };
    Some(res)
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

fn graph_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    name: &str,
) -> Result<Rc<GraphObj>, NyxError> {
    let v = req_arg(args, kwargs, 0, "graph", name)?;
    graph_obj(v).ok_or_else(|| {
        NyxError::type_error(format!(
            "{}() expects a Graph as first argument, got '{}'",
            name,
            v.type_name()
        ))
    })
}

pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let res = match name {
        "optimize" => (|| {
            let obj = graph_arg(args, kwargs, "optimize")?;
            let r = opt::optimize(&mut obj.graph.borrow_mut());
            Ok(opt_report_to_value(&r))
        })(),
        "fold_constants" | "simplify" | "cse" | "fuse_elementwise" | "eliminate_dead" => (|| {
            let obj = graph_arg(args, kwargs, name)?;
            let mut g = obj.graph.borrow_mut();
            let n = match name {
                "fold_constants" => opt::fold_constants(&mut g),
                "simplify" => opt::simplify(&mut g),
                "cse" => opt::cse(&mut g),
                "fuse_elementwise" => opt::fuse_elementwise(&mut g),
                _ => opt::eliminate_dead(&mut g),
            };
            Ok(Value::Int(n as i64))
        })(
        ),
        "specialize" => (|| {
            let obj = graph_arg(args, kwargs, "specialize")?;
            let feed_v = req_arg(args, kwargs, 1, "feed", "specialize")?;
            let feed = feed_tensors(feed_v, "specialize")?;
            let refs: Vec<(&str, Tensor)> =
                feed.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
            let g = obj.graph.borrow();
            let specialized = opt::specialize(&g, &refs).map_err(gerr)?;
            Ok(wrap_graph(specialized))
        })(),
        "kernel_plan" | "plan" => (|| {
            let obj = graph_arg(args, kwargs, name)?;
            let cpu = cpu::detect_cpu();
            let plan = KernelPlan::build(&obj.graph.borrow(), &cpu);
            Ok(kernel_plan_to_value(&plan))
        })(),
        "memory_plan" => (|| {
            let obj = graph_arg(args, kwargs, name)?;
            let plan = plan::plan_memory(&obj.graph.borrow()).map_err(gerr)?;
            Ok(memory_plan_to_value(&plan))
        })(),
        "compile" => (|| {
            let v = req_arg(args, kwargs, 0, "graph", "compile")?;
            let g = value_to_graph(v)?;
            Ok(wrap_compiled(CompiledGraph::compile(&g).map_err(gerr)?))
        })(),
        "run_graph" | "run" => (|| {
            let v = req_arg(args, kwargs, 0, "graph", name)?;
            let g = value_to_graph(v)?;
            let ins = tensors_arg(req_arg(args, kwargs, 1, "inputs", name)?, "inputs")?;
            let outs = nyx_aig::exec::run_graph(&g, &ins).map_err(gerr)?;
            Ok(run_to_values(outs))
        })(),
        "compile_gpu" => (|| {
            let v = req_arg(args, kwargs, 0, "graph", name)?;
            let g = value_to_graph(v)?;
            Ok(wrap_gpu_compiled(
                GpuCompiledGraph::compile(&g).map_err(gerr)?,
            ))
        })(),
        "run_graph_gpu" => (|| {
            let v = req_arg(args, kwargs, 0, "graph", name)?;
            let g = value_to_graph(v)?;
            let ins = tensors_arg(req_arg(args, kwargs, 1, "inputs", name)?, "inputs")?;
            let ctx = gpu_open()?;
            let outs =
                nyx_aig::gpu::run_graph_gpu(&g, &ctx, ctx.default_stream(), &ins).map_err(gerr)?;
            Ok(run_to_values(outs))
        })(),
        "check_gpu_supported" => (|| {
            let v = req_arg(args, kwargs, 0, "graph", name)?;
            let g = value_to_graph(v)?;
            nyx_aig::gpu::check_gpu_supported(&g).map_err(gerr)?;
            Ok(Value::Bool(true))
        })(),
        "to_json" | "graph_to_json" => (|| {
            let v = req_arg(args, kwargs, 0, "graph", name)?;
            let g = value_to_graph(v)?;
            Ok(graph_to_value(&g))
        })(),
        "from_json" | "graph_from_json" => (|| {
            let v = req_arg(args, kwargs, 0, "json", name)?;
            Ok(wrap_graph(value_to_graph(v)?))
        })(),
        _ => return None,
    };
    Some(res)
}

pub fn api_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Graph", "@graph.Graph"),
        ("CompiledGraph", "@graph.CompiledGraph"),
        ("GpuCompiledGraph", "@graph.GpuCompiledGraph"),
        ("optimize", "optimize"),
        ("fold_constants", "fold_constants"),
        ("simplify", "simplify"),
        ("cse", "cse"),
        ("fuse_elementwise", "fuse_elementwise"),
        ("eliminate_dead", "eliminate_dead"),
        ("specialize", "specialize"),
        ("kernel_plan", "kernel_plan"),
        ("memory_plan", "memory_plan"),
        ("compile", "compile"),
        ("compile_gpu", "compile_gpu"),
        ("run_graph", "run_graph"),
        ("run_graph_gpu", "run_graph_gpu"),
        ("check_gpu_supported", "check_gpu_supported"),
        ("graph_to_json", "graph_to_json"),
        ("graph_from_json", "graph_from_json"),
    ]
}
