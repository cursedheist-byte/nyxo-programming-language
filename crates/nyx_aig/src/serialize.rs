//! Exact JSON serialization of optimized graphs.
//!
//! Constant tensors are stored as raw little-endian bytes (one array element
//! per byte) so every dtype, including F16/BF16 bit patterns and Int64 values
//! above 2^53, round-trips without loss.  Node shapes and dtypes are stored
//! alongside the operations and re-verified on load.

use nyx_json::Json;
use nyx_tensor::{DType, Device, Storage, Tensor};

use crate::ir::{ElemBinary, ElemExpr, ElemUnary, Graph, Op, ReduceOp, ScalarOp};
use crate::{AigError, Result};

const FORMAT: &str = "nyx_aig";
const VERSION: i64 = 1;

fn jbool(b: bool) -> Json {
    Json::Bool(b)
}

fn json_f64(x: f64) -> Json {
    if x.is_finite() {
        Json::float(x)
    } else if x.is_nan() {
        Json::str("nan")
    } else if x > 0.0 {
        Json::str("inf")
    } else {
        Json::str("-inf")
    }
}

fn parse_f64(j: &Json) -> Result<f64> {
    if let Some(x) = j.as_f64() {
        return Ok(x);
    }
    match j.as_str() {
        Some("nan") => Ok(f64::NAN),
        Some("inf") | Some("infinity") => Ok(f64::INFINITY),
        Some("-inf") | Some("-infinity") => Ok(f64::NEG_INFINITY),
        _ => Err(AigError::Invalid(format!(
            "expected a number, got {}",
            j.stringify()
        ))),
    }
}

fn usize_of(j: &Json, what: &str) -> Result<usize> {
    let v = j
        .as_i64()
        .ok_or_else(|| AigError::Invalid(format!("{} must be an integer", what)))?;
    if v < 0 {
        return Err(AigError::Invalid(format!("{} must be non-negative", what)));
    }
    Ok(v as usize)
}

fn usize_vec(j: &Json, what: &str) -> Result<Vec<usize>> {
    let arr = j
        .as_array()
        .ok_or_else(|| AigError::Invalid(format!("{} must be an array", what)))?;
    arr.iter()
        .map(|x| usize_of(x, what))
        .collect::<Result<Vec<_>>>()
}

fn shape_json(shape: &[usize]) -> Json {
    Json::arr(shape.iter().map(|&d| Json::int(d as i64)).collect())
}

fn dtype_of(j: &Json) -> Result<DType> {
    let s = j
        .as_str()
        .ok_or_else(|| AigError::Invalid("dtype must be a string".to_string()))?;
    DType::from_name(s).ok_or_else(|| AigError::Invalid(format!("unknown dtype '{}'", s)))
}

fn device_of(j: &Json) -> Result<Device> {
    let s = j
        .as_str()
        .ok_or_else(|| AigError::Invalid("device must be a string".to_string()))?;
    Device::parse(s).map_err(|e| AigError::Invalid(format!("unknown device '{}': {}", s, e)))
}

fn req<'a>(j: &'a Json, key: &str, ctx: &str) -> Result<&'a Json> {
    j.get(key)
        .ok_or_else(|| AigError::Invalid(format!("{}: missing field '{}'", ctx, key)))
}

fn req_str<'a>(j: &'a Json, key: &str, ctx: &str) -> Result<&'a str> {
    req(j, key, ctx)?
        .as_str()
        .ok_or_else(|| AigError::Invalid(format!("{}: field '{}' must be a string", ctx, key)))
}

// ---------------------------------------------------------------------------
// Op <-> JSON
// ---------------------------------------------------------------------------

fn expr_to_json(e: &ElemExpr) -> Json {
    let mut o = Json::obj();
    match e {
        ElemExpr::Input(i) => {
            o.set("op", Json::str("input"));
            o.set("index", Json::int(*i as i64));
        }
        ElemExpr::Const(v) => {
            o.set("op", Json::str("const"));
            o.set("value", json_f64(*v));
        }
        ElemExpr::Binary(op, a, b) => {
            o.set("op", Json::str(op.name()));
            o.set("a", expr_to_json(a));
            o.set("b", expr_to_json(b));
        }
        ElemExpr::Unary(op, a) => {
            o.set("op", Json::str(op.name()));
            o.set("a", expr_to_json(a));
        }
        ElemExpr::Scalar(op, s, a) => {
            o.set("op", Json::str("scalar"));
            o.set("scalar_op", Json::str(op.name()));
            o.set("value", json_f64(*s));
            o.set("a", expr_to_json(a));
        }
        ElemExpr::Clip(a, lo, hi) => {
            o.set("op", Json::str("clip"));
            o.set("a", expr_to_json(a));
            o.set("min", json_f64(*lo));
            o.set("max", json_f64(*hi));
        }
    }
    o
}

fn expr_from_json(j: &Json) -> Result<ElemExpr> {
    let op = req_str(j, "op", "fused expression")?;
    if let Some(b) = ElemBinary::from_name(op) {
        let a = expr_from_json(req(j, "a", "fused expression")?)?;
        let b_expr = expr_from_json(req(j, "b", "fused expression")?)?;
        return Ok(ElemExpr::Binary(b, Box::new(a), Box::new(b_expr)));
    }
    if let Some(u) = ElemUnary::from_name(op) {
        let a = expr_from_json(req(j, "a", "fused expression")?)?;
        return Ok(ElemExpr::Unary(u, Box::new(a)));
    }
    match op {
        "input" => {
            let idx = usize_of(req(j, "index", "fused expression")?, "index")?;
            Ok(ElemExpr::Input(idx))
        }
        "const" => {
            let v = parse_f64(req(j, "value", "fused expression")?)?;
            Ok(ElemExpr::Const(v))
        }
        "scalar" => {
            let sop = req_str(j, "scalar_op", "fused scalar")?;
            let sop = ScalarOp::from_name(sop)
                .ok_or_else(|| AigError::Invalid(format!("unknown scalar op '{}'", sop)))?;
            let value = parse_f64(req(j, "value", "fused scalar")?)?;
            let a = expr_from_json(req(j, "a", "fused scalar")?)?;
            Ok(ElemExpr::Scalar(sop, value, Box::new(a)))
        }
        "clip" => {
            let a = expr_from_json(req(j, "a", "fused clip")?)?;
            let lo = parse_f64(req(j, "min", "fused clip")?)?;
            let hi = parse_f64(req(j, "max", "fused clip")?)?;
            Ok(ElemExpr::Clip(Box::new(a), lo, hi))
        }
        other => Err(AigError::Invalid(format!(
            "unknown fused expression op '{}'",
            other
        ))),
    }
}

/// Serialize an op into its name plus parameter fields.
fn op_to_json(op: &Op) -> (String, Json) {
    let mut p = Json::obj();
    let name = match op {
        Op::Input { .. } => "input",
        Op::Const(_) => "const",
        Op::Binary(b) => b.name(),
        Op::Unary(u) => u.name(),
        Op::Scalar(sop, s) => {
            p.set("scalar", json_f64(*s));
            match sop {
                ScalarOp::Add => "scalar_add",
                ScalarOp::Sub => "scalar_sub",
                ScalarOp::Mul => "scalar_mul",
                ScalarOp::Div => "scalar_div",
                ScalarOp::Pow => "scalar_pow",
            }
        }
        Op::Clip { min, max } => {
            p.set("min", json_f64(*min));
            p.set("max", json_f64(*max));
            "clip"
        }
        Op::FusedElem(e) => {
            p.set("expr", expr_to_json(e));
            "fused"
        }
        Op::MatMul => "matmul",
        Op::MatMulBias => "matmul_bias",
        Op::MatMulBiasAct { act } => {
            p.set("act", Json::str(act.name()));
            "matmul_bias_act"
        }
        Op::Reshape(shape) => {
            p.set("shape", shape_json(shape));
            "reshape"
        }
        Op::Transpose(d0, d1) => {
            p.set(
                "dims",
                Json::arr(vec![Json::int(*d0 as i64), Json::int(*d1 as i64)]),
            );
            "transpose"
        }
        Op::Permute(axes) => {
            p.set("axes", shape_json(axes));
            "permute"
        }
        Op::Flatten => "flatten",
        Op::BroadcastTo(shape) => {
            p.set("shape", shape_json(shape));
            "broadcast_to"
        }
        Op::Concat { axis } => {
            p.set("axis", Json::int(*axis as i64));
            "concat"
        }
        Op::Reduce { op, axis, keepdim } => {
            p.set("axis", Json::int(*axis as i64));
            p.set("keepdim", jbool(*keepdim));
            match op {
                ReduceOp::Sum => "reduce_sum",
                ReduceOp::Mean => "reduce_mean",
                ReduceOp::Max => "reduce_max",
                ReduceOp::Min => "reduce_min",
            }
        }
        Op::ReduceAll(op) => match op {
            ReduceOp::Sum => "reduce_all_sum",
            ReduceOp::Mean => "reduce_all_mean",
            ReduceOp::Max => "reduce_all_max",
            ReduceOp::Min => "reduce_all_min",
        },
        Op::Softmax { axis } => {
            p.set("axis", Json::int(*axis as i64));
            "softmax"
        }
        Op::SoftmaxScaled { axis, scale } => {
            p.set("axis", Json::int(*axis as i64));
            p.set("scale", json_f64(*scale));
            "softmax_scaled"
        }
        Op::LogSoftmax { axis } => {
            p.set("axis", Json::int(*axis as i64));
            "log_softmax"
        }
        Op::LayerNorm {
            normalized_shape,
            eps,
        } => {
            p.set("normalized_shape", shape_json(normalized_shape));
            p.set("eps", json_f64(*eps));
            "layer_norm"
        }
        Op::RmsNorm {
            normalized_shape,
            eps,
        } => {
            p.set("normalized_shape", shape_json(normalized_shape));
            p.set("eps", json_f64(*eps));
            "rms_norm"
        }
        Op::Embedding => "embedding",
    };
    (name.to_string(), p)
}

fn op_from_json(name: &str, p: &Json) -> Result<Op> {
    if let Some(b) = ElemBinary::from_name(name) {
        return Ok(Op::Binary(b));
    }
    if let Some(u) = ElemUnary::from_name(name) {
        return Ok(Op::Unary(u));
    }
    let op = match name {
        "scalar_add" => Op::Scalar(ScalarOp::Add, parse_f64(req(p, "scalar", name)?)?),
        "scalar_sub" => Op::Scalar(ScalarOp::Sub, parse_f64(req(p, "scalar", name)?)?),
        "scalar_mul" => Op::Scalar(ScalarOp::Mul, parse_f64(req(p, "scalar", name)?)?),
        "scalar_div" => Op::Scalar(ScalarOp::Div, parse_f64(req(p, "scalar", name)?)?),
        "scalar_pow" => Op::Scalar(ScalarOp::Pow, parse_f64(req(p, "scalar", name)?)?),
        "clip" => Op::Clip {
            min: parse_f64(req(p, "min", name)?)?,
            max: parse_f64(req(p, "max", name)?)?,
        },
        "fused" => Op::FusedElem(expr_from_json(req(p, "expr", name)?)?),
        "matmul" => Op::MatMul,
        "matmul_bias" => Op::MatMulBias,
        "matmul_bias_act" => {
            let act_name = req_str(p, "act", name)?;
            let act = ElemUnary::from_name(act_name).ok_or_else(|| {
                AigError::Invalid(format!("unknown matmul_bias_act activation '{}'", act_name))
            })?;
            Op::MatMulBiasAct { act }
        }
        "reshape" => Op::Reshape(usize_vec(req(p, "shape", name)?, "shape")?),
        "transpose" => {
            let dims = usize_vec(req(p, "dims", name)?, "dims")?;
            if dims.len() != 2 {
                return Err(AigError::Invalid(
                    "transpose expects exactly two dims".to_string(),
                ));
            }
            Op::Transpose(dims[0], dims[1])
        }
        "permute" => Op::Permute(usize_vec(req(p, "axes", name)?, "axes")?),
        "flatten" => Op::Flatten,
        "broadcast_to" => Op::BroadcastTo(usize_vec(req(p, "shape", name)?, "shape")?),
        "concat" => Op::Concat {
            axis: usize_of(req(p, "axis", name)?, "axis")?,
        },
        "reduce_sum" | "reduce_mean" | "reduce_max" | "reduce_min" => {
            let rop = ReduceOp::from_name(&name["reduce_".len()..]).unwrap();
            Op::Reduce {
                op: rop,
                axis: usize_of(req(p, "axis", name)?, "axis")?,
                keepdim: req(p, "keepdim", name)?
                    .as_bool()
                    .ok_or_else(|| AigError::Invalid("keepdim must be a boolean".to_string()))?,
            }
        }
        "reduce_all_sum" => Op::ReduceAll(ReduceOp::Sum),
        "reduce_all_mean" => Op::ReduceAll(ReduceOp::Mean),
        "reduce_all_max" => Op::ReduceAll(ReduceOp::Max),
        "reduce_all_min" => Op::ReduceAll(ReduceOp::Min),
        "softmax" => Op::Softmax {
            axis: usize_of(req(p, "axis", name)?, "axis")?,
        },
        "softmax_scaled" => Op::SoftmaxScaled {
            axis: usize_of(req(p, "axis", name)?, "axis")?,
            scale: parse_f64(req(p, "scale", name)?)?,
        },
        "log_softmax" => Op::LogSoftmax {
            axis: usize_of(req(p, "axis", name)?, "axis")?,
        },
        "layer_norm" => Op::LayerNorm {
            normalized_shape: usize_vec(req(p, "normalized_shape", name)?, "normalized_shape")?,
            eps: parse_f64(req(p, "eps", name)?)?,
        },
        "rms_norm" => Op::RmsNorm {
            normalized_shape: usize_vec(req(p, "normalized_shape", name)?, "normalized_shape")?,
            eps: parse_f64(req(p, "eps", name)?)?,
        },
        "embedding" => Op::Embedding,
        other => return Err(AigError::Invalid(format!("unknown graph op '{}'", other))),
    };
    Ok(op)
}

// ---------------------------------------------------------------------------
// Graph <-> JSON
// ---------------------------------------------------------------------------

/// Serialize a graph to JSON.  Dead nodes are dropped and ids are compacted.
pub fn graph_to_json(graph: &Graph) -> Json {
    let live = graph.live_ids();
    let mut remap = vec![usize::MAX; graph.nodes.len()];
    for (new_id, &old_id) in live.iter().enumerate() {
        remap[old_id] = new_id;
    }
    let mut nodes_json = Vec::with_capacity(live.len());
    for &old_id in &live {
        let node = graph.node(old_id).unwrap();
        let mut o = Json::obj();
        o.set("id", Json::int(remap[old_id] as i64));
        let (op_name, params) = op_to_json(&node.op);
        o.set("op", Json::str(op_name.clone()));
        match &node.op {
            Op::Input { name } => {
                o.set("name", Json::str(name.clone()));
            }
            Op::Const(t) => {
                let bytes = t.to_raw_bytes();
                o.set(
                    "raw",
                    Json::arr(bytes.iter().map(|&b| Json::int(b as i64)).collect()),
                );
            }
            _ => {}
        }
        if let Json::Object(entries) = params {
            for (k, v) in entries {
                o.set(k, v);
            }
        }
        if let Some(name) = &node.name {
            if !matches!(node.op, Op::Input { .. }) {
                o.set("name", Json::str(name.clone()));
            }
        }
        o.set(
            "inputs",
            shape_json(&node.inputs.iter().map(|&i| remap[i]).collect::<Vec<_>>()),
        );
        o.set("shape", shape_json(&node.shape));
        o.set("dtype", Json::str(node.dtype.name()));
        o.set("device", Json::str(node.device.name()));
        nodes_json.push(o);
    }
    let mut root = Json::obj();
    root.set("format", Json::str(FORMAT));
    root.set("version", Json::int(VERSION));
    root.set("nodes", Json::arr(nodes_json));
    root.set(
        "outputs",
        shape_json(&graph.outputs.iter().map(|&i| remap[i]).collect::<Vec<_>>()),
    );
    root
}

/// Parse a graph previously produced by [`graph_to_json`].
pub fn graph_from_json(json: &Json) -> Result<Graph> {
    let root = json
        .as_object()
        .ok_or_else(|| AigError::Invalid("graph JSON must be an object".to_string()))?;
    let _ = root;
    let format = req_str(json, "format", "graph")?;
    if format != FORMAT {
        return Err(AigError::Invalid(format!(
            "unexpected graph format '{}'",
            format
        )));
    }
    let version = req(json, "version", "graph")?
        .as_i64()
        .ok_or_else(|| AigError::Invalid("graph version must be an integer".to_string()))?;
    if version != VERSION {
        return Err(AigError::Invalid(format!(
            "unsupported graph version {}",
            version
        )));
    }
    let nodes_json = req(json, "nodes", "graph")?
        .as_array()
        .ok_or_else(|| AigError::Invalid("graph nodes must be an array".to_string()))?;
    let mut g = Graph::new();
    for (idx, nj) in nodes_json.iter().enumerate() {
        let ctx = format!("node {}", idx);
        let id = usize_of(req(nj, "id", &ctx)?, "id")?;
        if id != idx {
            return Err(AigError::Invalid(format!(
                "{}: node ids must be contiguous and ascending, found id {} at position {}",
                ctx, id, idx
            )));
        }
        let op_name = req_str(nj, "op", &ctx)?;
        let shape_stored = usize_vec(req(nj, "shape", &ctx)?, "shape")?;
        let dtype_stored = dtype_of(req(nj, "dtype", &ctx)?)?;
        let device_stored = device_of(req(nj, "device", &ctx)?)?;
        let actual = match op_name {
            "input" => {
                let name = req_str(nj, "name", &ctx)?;
                let id = g.input(name, &shape_stored, dtype_stored)?;
                g.node_mut(id).unwrap().device = device_stored;
                id
            }
            "const" => {
                let raw = req(nj, "raw", &ctx)?
                    .as_array()
                    .ok_or_else(|| AigError::Invalid(format!("{}: raw must be an array", ctx)))?;
                let mut bytes = Vec::with_capacity(raw.len());
                for b in raw {
                    let v = b.as_i64().ok_or_else(|| {
                        AigError::Invalid(format!("{}: raw byte must be an integer", ctx))
                    })?;
                    if !(0..=255).contains(&v) {
                        return Err(AigError::Invalid(format!(
                            "{}: raw byte {} out of range",
                            ctx, v
                        )));
                    }
                    bytes.push(v as u8);
                }
                let storage = Storage::from_raw_bytes(dtype_stored, &bytes)?;
                let tensor = Tensor::from_storage_checked(storage, &shape_stored)?;
                let id = g.constant(tensor);
                g.node_mut(id).unwrap().device = device_stored;
                id
            }
            _ => {
                let op = op_from_json(op_name, nj)?;
                let inputs = usize_vec(req(nj, "inputs", &ctx)?, "inputs")?;
                for &src in &inputs {
                    if src >= g.nodes.len() {
                        return Err(AigError::Invalid(format!(
                            "{}: input {} is not defined before this node",
                            ctx, src
                        )));
                    }
                }
                let id = g.add(op, &inputs)?;
                let node = g.node(id).unwrap();
                if node.shape != shape_stored {
                    return Err(AigError::Invalid(format!(
                        "{} ({}): stored shape {:?} does not match inferred shape {:?}",
                        ctx, op_name, shape_stored, node.shape
                    )));
                }
                if node.dtype != dtype_stored {
                    return Err(AigError::Invalid(format!(
                        "{} ({}): stored dtype {} does not match inferred dtype {}",
                        ctx, op_name, dtype_stored, node.dtype
                    )));
                }
                g.node_mut(id).unwrap().device = device_stored;
                id
            }
        };
        let _ = actual;
        if let Some(name) = nj.get("name").and_then(|n| n.as_str()) {
            if op_name != "input" {
                g.node_mut(idx).unwrap().name = Some(name.to_string());
            }
        }
    }
    let outputs = usize_vec(req(json, "outputs", "graph")?, "outputs")?;
    g.set_outputs(&outputs)?;
    g.validate()?;
    Ok(g)
}
