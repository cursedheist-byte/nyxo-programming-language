//! Compile / fit / evaluate / predict / summary / checkpointing for the
//! high-level `nyxo.ai` API.  Everything runs on the real autograd graph and
//! optimizers in `nyx_autograd` / `nyx_nn`; there is no parallel toy trainer.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use nyx_autograd::ops as A;
use nyx_autograd::{no_grad, Var};
use nyx_json::Json;
use nyx_nn::layers::{self as L, Module, NormLayer};
use nyx_nn::optim::{clip_grad_norm, LrSchedule};
use nyx_nn::transformer::{Activation, Mlp as TrMlp};
use nyx_tensor::ops as T;
use nyx_tensor::{DType, Tensor};

use super::super::nn::{self, Layer, SeqObj};
use super::super::tensor::{self, wrap_tensor, wrap_var};
use super::super::{
    aerr, as_bool, as_f64, as_string, as_usize, dict_value, kwarg, nerr, opt_arg, terr,
    write_stdout,
};
use super::dataset::{dataset_from_value, gather_rows, Dataset};
use super::spec::{
    compute_loss, compute_metric, default_metrics, loss_spec_from_value, metric_names_from_value,
    opt_spec_from_value, LossKind, LossSpecObj, OptSpecObj,
};
use crate::interp::Interp;
use crate::value::{NyxError, Value};

// ---------------------------------------------------------------------------
// Compile configuration
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct CompileConfig {
    pub optimizer: OptSpecObj,
    pub loss: LossSpecObj,
    /// `None` selects the default metric for the loss family.
    pub metrics: Option<Vec<String>>,
    pub lr_schedule: Option<String>,
}

impl CompileConfig {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("optimizer", self.optimizer.to_json());
        o.set("loss", self.loss.to_json());
        match &self.metrics {
            Some(ms) => o.set(
                "metrics",
                Json::Array(ms.iter().map(|m| Json::str(m)).collect()),
            ),
            None => o.set("metrics", Json::Null),
        }
        match &self.lr_schedule {
            Some(s) => o.set("lr_schedule", Json::str(s)),
            None => o.set("lr_schedule", Json::Null),
        }
        o
    }

    pub fn from_json(j: &Json) -> Result<Self, NyxError> {
        let opt = j
            .get("optimizer")
            .ok_or_else(|| NyxError::value_error("compile config is missing 'optimizer'"))?;
        let loss = j
            .get("loss")
            .ok_or_else(|| NyxError::value_error("compile config is missing 'loss'"))?;
        let optimizer = OptSpecObj::from_json(opt)?;
        let loss = LossSpecObj::from_json(loss)?;
        let metrics = match j.get("metrics") {
            Some(Json::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(
                        it.as_str()
                            .ok_or_else(|| NyxError::value_error("metric names must be strings"))?
                            .to_string(),
                    );
                }
                Some(out)
            }
            _ => None,
        };
        let lr_schedule = match j.get("lr_schedule").and_then(|v| v.as_str()) {
            Some(s) => Some(s.to_string()),
            None => None,
        };
        Ok(CompileConfig {
            optimizer,
            loss,
            metrics,
            lr_schedule,
        })
    }
}

fn reject_unknown(
    kwargs: &[(String, Value)],
    allowed: &[&str],
    fname: &str,
) -> Result<(), NyxError> {
    for (k, _) in kwargs {
        if !allowed.contains(&k.as_str()) {
            return Err(NyxError::type_error(format!(
                "{}() got an unexpected keyword argument '{}'",
                fname, k
            )));
        }
    }
    Ok(())
}

fn opt_bool_kw(kwargs: &[(String, Value)], name: &str, default: bool) -> Result<bool, NyxError> {
    match kwarg(kwargs, name) {
        Some(v) if !matches!(v, Value::None) => as_bool(v, name),
        _ => Ok(default),
    }
}

fn opt_usize_kw(kwargs: &[(String, Value)], name: &str, default: usize) -> Result<usize, NyxError> {
    match kwarg(kwargs, name) {
        Some(v) if !matches!(v, Value::None) => as_usize(v, name),
        _ => Ok(default),
    }
}

fn opt_f64_kw(kwargs: &[(String, Value)], name: &str, default: f64) -> Result<f64, NyxError> {
    match kwarg(kwargs, name) {
        Some(v) if !matches!(v, Value::None) => {
            let x = as_f64(v, name)?;
            if !x.is_finite() {
                return Err(NyxError::value_error(format!(
                    "{} must be a finite number",
                    name
                )));
            }
            Ok(x)
        }
        _ => Ok(default),
    }
}

fn opt_string_kw(kwargs: &[(String, Value)], name: &str) -> Result<Option<String>, NyxError> {
    match kwarg(kwargs, name) {
        None | Some(Value::None) => Ok(None),
        Some(v) => Ok(Some(as_string(v, name)?)),
    }
}

fn verbose_flag(v: Option<&Value>) -> Result<bool, NyxError> {
    match v {
        None | Some(Value::None) => Ok(true),
        Some(Value::Bool(b)) => Ok(*b),
        Some(Value::Int(n)) => Ok(*n != 0),
        Some(Value::Float(f)) => Ok(*f != 0.0),
        Some(Value::Str(s)) => match &**s {
            "auto" | "true" | "1" | "2" => Ok(true),
            "false" | "0" | "quiet" | "silent" => Ok(false),
            other => Err(NyxError::value_error(format!(
                "verbose must be a bool or 0/1/2, got '{}'",
                other
            ))),
        },
        Some(other) => Err(NyxError::type_error(format!(
            "verbose must be a bool or an int, got '{}'",
            other.type_name()
        ))),
    }
}

fn seq_of(layer: &Layer, what: &str) -> Result<Rc<RefCell<SeqObj>>, NyxError> {
    match layer {
        Layer::Sequential(s) => Ok(Rc::clone(s)),
        _ => Err(NyxError::type_error(format!(
            "{}() is only available on Sequential models (and custom modules built on them)",
            what
        ))),
    }
}

fn validate_metrics(metrics: &[String], loss: &LossSpecObj) -> Result<(), NyxError> {
    for m in metrics {
        match m.as_str() {
            "accuracy" | "acc" => {
                if !(loss.kind.uses_class_targets() || loss.kind.is_binary()) {
                    return Err(NyxError::value_error(format!(
                        "metric 'accuracy' is not compatible with loss {}; use 'mae' or 'mse' \
                         for regression",
                        loss.kind.name()
                    )));
                }
            }
            "mae" | "l1" | "mse" => {
                if loss.kind.uses_class_targets() || loss.kind.is_binary() {
                    return Err(NyxError::value_error(format!(
                        "metric '{}' is not compatible with loss {}; classification losses \
                         support the 'accuracy' metric (use a regression loss for mae/mse)",
                        m,
                        loss.kind.name()
                    )));
                }
            }
            other => {
                return Err(NyxError::value_error(format!(
                    "unknown metric '{}'; supported metrics: accuracy, mae, mse",
                    other
                )))
            }
        }
    }
    Ok(())
}

/// Reject loss / dataset mismatches before the first forward pass so users get
/// an actionable error instead of a cryptic shape failure on batch 1.
fn validate_loss_for_dataset(loss: &LossSpecObj, ds: &Dataset) -> Result<(), NyxError> {
    let kind = loss.kind;
    let is_reg_loss = matches!(kind, LossKind::MSE | LossKind::MAE | LossKind::Huber);
    if ds.regression {
        if kind.uses_class_targets() {
            return Err(NyxError::value_error(format!(
                "loss {} requires integer class labels, but the dataset has continuous \
                 regression targets; cast the labels to int or use MSE/MAE/Huber",
                kind.name()
            )));
        }
        return Ok(());
    }
    // Classification-style dataset (integer class indices).
    if is_reg_loss {
        return Err(NyxError::value_error(format!(
            "loss {} requires continuous regression targets, but the dataset has integer \
             class labels; use CrossEntropy for classification, or build the dataset with \
             task='regression' / float targets",
            kind.name()
        )));
    }
    if matches!(kind, LossKind::BCEWithLogits | LossKind::BinaryCrossEntropy) {
        if let Some(y) = &ds.y {
            let vals = y.to_vec_i64();
            if let Some((i, v)) = vals.iter().enumerate().find(|(_, v)| **v < 0 || **v > 1) {
                return Err(NyxError::value_error(format!(
                    "{} requires binary targets in {{0, 1}}, but sample {} has class {}; \
                     use CrossEntropy for multi-class datasets",
                    kind.name(),
                    i,
                    v
                )));
            }
        }
    }
    Ok(())
}

fn resolved_metrics(cfg: &CompileConfig) -> Vec<String> {
    cfg.metrics
        .clone()
        .unwrap_or_else(|| default_metrics(&cfg.loss))
}

// ---------------------------------------------------------------------------
// compile()
// ---------------------------------------------------------------------------

fn do_compile(
    seq: &Rc<RefCell<SeqObj>>,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    reject_unknown(
        kwargs,
        &["optimizer", "loss", "metrics", "lr_schedule"],
        "compile",
    )?;
    let opt_v = opt_arg(args, kwargs, 0, "optimizer").ok_or_else(|| {
        NyxError::type_error(
            "compile() missing required argument: 'optimizer' (e.g. optimizer=ai.AdamW(lr=0.001))",
        )
    })?;
    let loss_v = opt_arg(args, kwargs, 1, "loss").ok_or_else(|| {
        NyxError::type_error(
            "compile() missing required argument: 'loss' (e.g. loss=ai.CrossEntropy())",
        )
    })?;
    let optimizer = opt_spec_from_value(opt_v)?;
    let loss = loss_spec_from_value(loss_v)?;
    if loss.reduction == "none" {
        return Err(NyxError::value_error(
            "fit() and evaluate() need a scalar loss; use reduction='mean' or 'sum'",
        ));
    }
    let metrics = metric_names_from_value(kwarg(kwargs, "metrics"), &loss)?;
    let resolved = metrics.clone().unwrap_or_else(|| default_metrics(&loss));
    validate_metrics(&resolved, &loss)?;
    let lr_schedule = opt_string_kw(kwargs, "lr_schedule")?;
    if let Some(s) = &lr_schedule {
        validate_schedule_name(s)?;
    }
    if seq.borrow().layers.is_empty() {
        return Err(NyxError::value_error(
            "cannot compile a Sequential model with no layers",
        ));
    }
    {
        let mut s = seq.borrow_mut();
        s.compile = Some(CompileConfig {
            optimizer,
            loss,
            metrics,
            lr_schedule,
        });
        // Recompiling resets optimizer state; the next fit() builds fresh
        // optimizer buffers.
        s.optimizer = None;
    }
    Ok(Value::None)
}

fn validate_schedule_name(name: &str) -> Result<(), NyxError> {
    match name {
        "constant" | "none" | "cosine" | "linear" | "step" => Ok(()),
        other => Err(NyxError::value_error(format!(
            "unknown lr_schedule '{}'; expected 'constant', 'cosine', 'linear' or 'step'",
            other
        ))),
    }
}

fn build_schedule(
    name: &str,
    total_steps: u64,
    step_size: u64,
    gamma: f64,
) -> Result<Option<LrSchedule>, NyxError> {
    let total = total_steps.max(1);
    Ok(match name {
        "constant" | "none" => None,
        "cosine" => Some(LrSchedule::Cosine {
            warmup_steps: 0,
            total_steps: total,
            min_lr_ratio: 0.0,
        }),
        "linear" => Some(LrSchedule::Linear {
            warmup_steps: 0,
            total_steps: total,
        }),
        "step" => {
            if !(gamma.is_finite() && gamma > 0.0) {
                return Err(NyxError::value_error("lr_gamma must be finite and > 0"));
            }
            Some(LrSchedule::Step {
                step_size: step_size.max(1),
                gamma,
            })
        }
        other => {
            return Err(NyxError::value_error(format!(
                "unknown lr_schedule '{}'",
                other
            )))
        }
    })
}

// ---------------------------------------------------------------------------
// Device placement
// ---------------------------------------------------------------------------

fn do_to_device(
    seq: &Rc<RefCell<SeqObj>>,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    reject_unknown(kwargs, &[], "to")?;
    let dev_v = args
        .get(1)
        .ok_or_else(|| NyxError::type_error("to() missing required argument: 'device'"))?;
    let dev = as_string(dev_v, "device")?;
    let d = dev.trim();
    if d == "cpu" {
        seq.borrow_mut().device = "cpu".to_string();
        return Ok(args.first().cloned().unwrap_or(Value::None));
    }
    if d == "cuda" || d.starts_with("cuda:") {
        let probe = nyx_tensor::cpu::probe_cuda();
        if let Some(idx) = d.strip_prefix("cuda:") {
            if idx.parse::<usize>().is_err() {
                return Err(NyxError::value_error(format!(
                    "invalid CUDA device '{}' (expected 'cuda' or 'cuda:<index>')",
                    d
                )));
            }
        }
        if !probe.available {
            return Err(NyxError::new(
                "RuntimeError",
                format!(
                    "CUDA device '{}' is not available on this host: {}",
                    d, probe.reason
                ),
            ));
        }
        return Err(NyxError::new(
            "NotImplementedError",
            format!(
                "device '{}' is detected but this build has no compiled CUDA kernels; tensor \
                 training cannot run on it (use 'cpu', or nyx_ai.graph.compile_gpu for OpenCL \
                 inference)",
                d
            ),
        ));
    }
    if d == "opencl" || d.starts_with("opencl:") {
        return Err(NyxError::new(
            "NotImplementedError",
            "OpenCL execution in this build is a static-shape inference backend for \
             nyx_ai.graph.compile_gpu; Sequential training cannot be moved to 'opencl'",
        ));
    }
    Err(NyxError::value_error(format!(
        "unknown device '{}'; usable training device: 'cpu'",
        dev
    )))
}

// ---------------------------------------------------------------------------
// Model architecture (JSON) + checkpoints
// ---------------------------------------------------------------------------

fn dstr(x: &DType) -> Json {
    Json::str(x.name())
}

fn jstr<'a>(j: &'a Json, key: &str) -> Result<&'a str, NyxError> {
    j.get(key).and_then(|v| v.as_str()).ok_or_else(|| {
        NyxError::value_error(format!("checkpoint architecture is missing '{}'", key))
    })
}

fn jusize(j: &Json, key: &str) -> Result<usize, NyxError> {
    let n = j.get(key).and_then(|v| v.as_i64()).ok_or_else(|| {
        NyxError::value_error(format!("checkpoint architecture is missing '{}'", key))
    })?;
    if n < 0 {
        return Err(NyxError::value_error(format!(
            "checkpoint architecture field '{}' is negative",
            key
        )));
    }
    Ok(n as usize)
}

fn jpair(j: &Json, key: &str) -> Result<(usize, usize), NyxError> {
    let arr = j.get(key).and_then(|v| v.as_array()).ok_or_else(|| {
        NyxError::value_error(format!("checkpoint architecture is missing '{}'", key))
    })?;
    if arr.len() != 2 {
        return Err(NyxError::value_error(format!(
            "checkpoint architecture field '{}' must be a pair",
            key
        )));
    }
    let a = arr[0]
        .as_i64()
        .filter(|&x| x >= 0)
        .ok_or_else(|| NyxError::value_error(format!("bad '{}' in checkpoint", key)))?;
    let b = arr[1]
        .as_i64()
        .filter(|&x| x >= 0)
        .ok_or_else(|| NyxError::value_error(format!("bad '{}' in checkpoint", key)))?;
    Ok((a as usize, b as usize))
}

fn jbool(j: &Json, key: &str, default: bool) -> bool {
    j.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn jdtype(j: &Json, key: &str, default: DType) -> Result<DType, NyxError> {
    match j.get(key).and_then(|v| v.as_str()) {
        Some(s) => DType::from_name(s)
            .ok_or_else(|| NyxError::value_error(format!("unknown dtype '{}' in checkpoint", s))),
        None => Ok(default),
    }
}

fn layer_arch(layer: &Layer) -> Result<Json, NyxError> {
    let mut o = Json::obj();
    match layer {
        Layer::Linear(l) => {
            let l = l.borrow();
            o.set("type", Json::str("Linear"));
            o.set("in_features", Json::Int(l.in_features as i64));
            o.set("out_features", Json::Int(l.out_features as i64));
            o.set("bias", Json::Bool(l.bias.is_some()));
            o.set("dtype", dstr(&l.weight.dtype()));
            o.set("name", Json::str(&l.name));
            if l.lora.is_some() {
                return Err(NyxError::new(
                    "NotImplementedError",
                    "saving a Linear layer with LoRA adapters is not supported yet; call \
                     merge_lora() first or use state_dict()",
                ));
            }
        }
        Layer::Embedding(l) => {
            let l = l.borrow();
            o.set("type", Json::str("Embedding"));
            o.set("vocab_size", Json::Int(l.vocab_size as i64));
            o.set("dim", Json::Int(l.dim as i64));
            if let Some(p) = l.padding_idx {
                o.set("padding_idx", Json::Int(p as i64));
            }
            o.set("dtype", dstr(&l.weight.dtype()));
        }
        Layer::LayerNorm(l) => {
            let l = l.borrow();
            o.set("type", Json::str("LayerNorm"));
            o.set(
                "normalized_shape",
                Json::Array(
                    l.normalized_shape
                        .iter()
                        .map(|&d| Json::Int(d as i64))
                        .collect(),
                ),
            );
            o.set("eps", Json::float(l.eps));
            o.set("dtype", dstr(&l.weight.dtype()));
        }
        Layer::RmsNorm(l) => {
            let l = l.borrow();
            o.set("type", Json::str("RmsNorm"));
            o.set(
                "normalized_shape",
                Json::Array(
                    l.normalized_shape
                        .iter()
                        .map(|&d| Json::Int(d as i64))
                        .collect(),
                ),
            );
            o.set("eps", Json::float(l.eps));
            o.set("dtype", dstr(&l.weight.dtype()));
        }
        Layer::BatchNorm1d(l) => {
            let l = l.borrow();
            o.set("type", Json::str("BatchNorm1d"));
            o.set("num_features", Json::Int(l.num_features as i64));
            o.set("eps", Json::float(l.eps));
            o.set("momentum", Json::float(l.momentum));
            o.set("dtype", dstr(&l.weight.dtype()));
        }
        Layer::ReLU => o.set("type", Json::str("ReLU")),
        Layer::Sigmoid => o.set("type", Json::str("Sigmoid")),
        Layer::Tanh => o.set("type", Json::str("Tanh")),
        Layer::Silu => o.set("type", Json::str("SiLU")),
        Layer::Gelu(g) => {
            o.set("type", Json::str("GELU"));
            o.set("approximate_tanh", Json::Bool(g.approximate_tanh));
        }
        Layer::Softmax(s) => {
            o.set("type", Json::str("Softmax"));
            o.set("axis", Json::Int(s.axis as i64));
        }
        Layer::Dropout(d) => {
            let d = d.borrow();
            o.set("type", Json::str("Dropout"));
            o.set("p", Json::float(d.p));
        }
        Layer::Flatten => o.set("type", Json::str("Flatten")),
        Layer::Conv2d(c) => {
            let c = c.borrow();
            o.set("type", Json::str("Conv2d"));
            o.set("in_channels", Json::Int(c.in_channels as i64));
            o.set("out_channels", Json::Int(c.out_channels as i64));
            o.set(
                "kernel",
                Json::Array(vec![
                    Json::Int(c.kernel.0 as i64),
                    Json::Int(c.kernel.1 as i64),
                ]),
            );
            o.set(
                "stride",
                Json::Array(vec![
                    Json::Int(c.stride.0 as i64),
                    Json::Int(c.stride.1 as i64),
                ]),
            );
            o.set(
                "padding",
                Json::Array(vec![
                    Json::Int(c.padding.0 as i64),
                    Json::Int(c.padding.1 as i64),
                ]),
            );
            o.set(
                "dilation",
                Json::Array(vec![
                    Json::Int(c.dilation.0 as i64),
                    Json::Int(c.dilation.1 as i64),
                ]),
            );
            o.set("groups", Json::Int(c.groups as i64));
            o.set("bias", Json::Bool(c.bias.is_some()));
            o.set("dtype", dstr(&c.weight.dtype()));
        }
        Layer::Pool2d(p) => {
            o.set(
                "type",
                Json::str(if p.is_max { "MaxPool2d" } else { "AvgPool2d" }),
            );
            o.set(
                "kernel",
                Json::Array(vec![
                    Json::Int(p.kernel.0 as i64),
                    Json::Int(p.kernel.1 as i64),
                ]),
            );
            o.set(
                "stride",
                Json::Array(vec![
                    Json::Int(p.stride.0 as i64),
                    Json::Int(p.stride.1 as i64),
                ]),
            );
            o.set(
                "padding",
                Json::Array(vec![
                    Json::Int(p.padding.0 as i64),
                    Json::Int(p.padding.1 as i64),
                ]),
            );
        }
        Layer::Rnn(r) => {
            let r = r.borrow();
            o.set("type", Json::str("RNN"));
            o.set("input_size", Json::Int(r.input_size as i64));
            o.set("hidden_size", Json::Int(r.hidden_size as i64));
            o.set("dtype", dstr(&r.weight_ih.dtype()));
        }
        Layer::Lstm(l) => {
            let l = l.borrow();
            o.set("type", Json::str("LSTM"));
            o.set("input_size", Json::Int(l.input_size as i64));
            o.set("hidden_size", Json::Int(l.hidden_size as i64));
            o.set("dtype", dstr(&l.weight_ih.dtype()));
        }
        Layer::Mha(a) => {
            let a = a.borrow();
            o.set(
                "type",
                Json::str(if a.n_kv_heads == a.n_heads {
                    "MultiHeadAttention"
                } else {
                    "GQA"
                }),
            );
            o.set("hidden_size", Json::Int((a.n_heads * a.head_dim) as i64));
            o.set("n_heads", Json::Int(a.n_heads as i64));
            o.set("n_kv_heads", Json::Int(a.n_kv_heads as i64));
            o.set("causal", Json::Bool(a.causal));
            o.set("bias", Json::Bool(a.q_proj.bias.is_some()));
            o.set("dropout", Json::float(a.dropout_p));
            o.set("dtype", dstr(&a.q_proj.weight.dtype()));
        }
        Layer::TransformerBlock(b) => {
            let b = b.borrow();
            let (intermediate, activation) = match &b.mlp.mlp {
                TrMlp::Standard { fc1, act, .. } => (
                    fc1.out_features,
                    match act {
                        Activation::Relu => "relu",
                        Activation::Gelu => "gelu",
                        Activation::GeluTanh => "gelu_tanh",
                        Activation::Tanh => "tanh",
                        Activation::Silu => "silu",
                    },
                ),
                TrMlp::SwiGlu { up, .. } => (up.out_features, "silu"),
            };
            let (rms_norm, eps) = match &b.norm1 {
                NormLayer::Rms(n) => (true, n.eps),
                NormLayer::Layer(n) => (false, n.eps),
            };
            o.set("type", Json::str("TransformerBlock"));
            o.set(
                "hidden_size",
                Json::Int((b.attn.n_heads * b.attn.head_dim) as i64),
            );
            o.set("intermediate_size", Json::Int(intermediate as i64));
            o.set("n_heads", Json::Int(b.attn.n_heads as i64));
            o.set("n_kv_heads", Json::Int(b.attn.n_kv_heads as i64));
            o.set("causal", Json::Bool(b.attn.causal));
            o.set("bias", Json::Bool(b.attn.q_proj.bias.is_some()));
            o.set("dropout", Json::float(b.attn.dropout_p));
            o.set("activation", Json::str(activation));
            o.set("rms_norm", Json::Bool(rms_norm));
            o.set("eps", Json::float(eps));
            o.set("dtype", dstr(&b.attn.q_proj.weight.dtype()));
            o.set("training", Json::Bool(b.is_training()));
        }
        Layer::Sequential(s) => {
            let b = s.borrow();
            if b.forward_fn.is_some() {
                return Err(NyxError::new(
                    "NotImplementedError",
                    "saving a custom ai.Model is not supported yet: its forward function is \
                     not serialisable; save state_dict() of the layers instead or use a \
                     Sequential model",
                ));
            }
            let mut items = Vec::with_capacity(b.layers.len());
            for child in &b.layers {
                items.push(layer_arch(child)?);
            }
            o.set("type", Json::str("Sequential"));
            o.set("layers", Json::Array(items));
            o.set("training", Json::Bool(b.training));
        }
    }
    Ok(o)
}

fn int_kw(name: &str, v: usize) -> (String, Value) {
    (name.to_string(), Value::Int(v as i64))
}

fn layer_from_arch(j: &Json) -> Result<Layer, NyxError> {
    let ty = jstr(j, "type")?;
    let wrap = |key: &str, kwargs: Vec<(String, Value)>| -> Result<Layer, NyxError> {
        let v = nn::construct_layer(key, &[], &kwargs)?;
        nn::layer_of(&v)
            .ok_or_else(|| NyxError::value_error(format!("failed to rebuild layer {}", ty)))
    };
    match ty {
        "Linear" => wrap(
            "nn.Linear",
            vec![
                int_kw("in_features", jusize(j, "in_features")?),
                int_kw("out_features", jusize(j, "out_features")?),
                ("bias".to_string(), Value::Bool(jbool(j, "bias", true))),
                (
                    "dtype".to_string(),
                    Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                ),
                (
                    "name".to_string(),
                    Value::str(j.get("name").and_then(|v| v.as_str()).unwrap_or("")),
                ),
                ("seed".to_string(), Value::Int(0)),
            ],
        ),
        "Embedding" => {
            let mut kw = vec![
                int_kw("vocab_size", jusize(j, "vocab_size")?),
                int_kw("dim", jusize(j, "dim")?),
                (
                    "dtype".to_string(),
                    Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                ),
                ("seed".to_string(), Value::Int(0)),
            ];
            if let Some(p) = j.get("padding_idx").and_then(|v| v.as_i64()) {
                kw.push(("padding_idx".to_string(), Value::Int(p)));
            }
            wrap("nn.Embedding", kw)
        }
        "LayerNorm" | "RmsNorm" => {
            let shape = j
                .get("normalized_shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    NyxError::value_error("normalization layer missing normalized_shape")
                })?;
            let mut dims = Vec::with_capacity(shape.len());
            for d in shape {
                dims.push(Value::Int(d.as_i64().unwrap_or(0)));
            }
            let kw = vec![
                ("normalized_shape".to_string(), Value::list(dims)),
                (
                    "eps".to_string(),
                    Value::Float(j.get("eps").and_then(|v| v.as_f64()).unwrap_or(1e-5)),
                ),
                (
                    "dtype".to_string(),
                    Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                ),
            ];
            wrap(
                if ty == "LayerNorm" {
                    "nn.LayerNorm"
                } else {
                    "nn.RmsNorm"
                },
                kw,
            )
        }
        "BatchNorm1d" => {
            let kw = vec![
                (
                    "num_features".to_string(),
                    Value::Int(jusize(j, "num_features")? as i64),
                ),
                (
                    "eps".to_string(),
                    Value::Float(j.get("eps").and_then(|v| v.as_f64()).unwrap_or(1e-5)),
                ),
                (
                    "momentum".to_string(),
                    Value::Float(j.get("momentum").and_then(|v| v.as_f64()).unwrap_or(0.1)),
                ),
                (
                    "dtype".to_string(),
                    Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                ),
            ];
            wrap("nn.BatchNorm1d", kw)
        }
        "ReLU" => wrap("nn.ReLU", vec![]),
        "Sigmoid" => wrap("nn.Sigmoid", vec![]),
        "Tanh" => wrap("nn.Tanh", vec![]),
        "SiLU" => wrap("nn.SiLU", vec![]),
        "GELU" => wrap(
            "nn.GELU",
            vec![(
                "approximate".to_string(),
                Value::Bool(jbool(j, "approximate_tanh", false)),
            )],
        ),
        "Softmax" => wrap(
            "nn.Softmax",
            vec![(
                "dim".to_string(),
                Value::Int(j.get("axis").and_then(|v| v.as_i64()).unwrap_or(-1)),
            )],
        ),
        "Dropout" => {
            let mut kw = vec![
                (
                    "p".to_string(),
                    Value::Float(j.get("p").and_then(|v| v.as_f64()).unwrap_or(0.5)),
                ),
                ("seed".to_string(), Value::Int(0)),
            ];
            if j.get("training").and_then(|v| v.as_bool()) == Some(false) {
                kw.push(("training".to_string(), Value::Bool(false)));
            }
            wrap("nn.Dropout", kw)
        }
        "Flatten" => wrap("nn.Flatten", vec![]),
        "Conv2d" => {
            let (k0, k1) = jpair(j, "kernel")?;
            let (s0, s1) = if j.get("stride").is_some() {
                jpair(j, "stride")?
            } else {
                (1, 1)
            };
            let (p0, p1) = if j.get("padding").is_some() {
                jpair(j, "padding")?
            } else {
                (0, 0)
            };
            let (d0, d1) = if j.get("dilation").is_some() {
                jpair(j, "dilation")?
            } else {
                (1, 1)
            };
            wrap(
                "nn.Conv2d",
                vec![
                    int_kw("in_channels", jusize(j, "in_channels")?),
                    int_kw("out_channels", jusize(j, "out_channels")?),
                    (
                        "kernel_size".to_string(),
                        Value::tuple(vec![Value::Int(k0 as i64), Value::Int(k1 as i64)]),
                    ),
                    (
                        "stride".to_string(),
                        Value::tuple(vec![Value::Int(s0 as i64), Value::Int(s1 as i64)]),
                    ),
                    (
                        "padding".to_string(),
                        Value::tuple(vec![Value::Int(p0 as i64), Value::Int(p1 as i64)]),
                    ),
                    (
                        "dilation".to_string(),
                        Value::tuple(vec![Value::Int(d0 as i64), Value::Int(d1 as i64)]),
                    ),
                    int_kw("groups", jusize(j, "groups").unwrap_or(1)),
                    ("bias".to_string(), Value::Bool(jbool(j, "bias", true))),
                    (
                        "dtype".to_string(),
                        Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                    ),
                    ("seed".to_string(), Value::Int(0)),
                ],
            )
        }
        "MaxPool2d" | "AvgPool2d" | "Pool2d" => {
            let (k0, k1) = jpair(j, "kernel")?;
            let (s0, s1) = if j.get("stride").is_some() {
                jpair(j, "stride")?
            } else {
                (k0, k1)
            };
            let (p0, p1) = if j.get("padding").is_some() {
                jpair(j, "padding")?
            } else {
                (0, 0)
            };
            let key = if ty == "MaxPool2d" {
                "nn.MaxPool2d"
            } else if ty == "AvgPool2d" {
                "nn.AvgPool2d"
            } else {
                "nn.Pool2d"
            };
            let mut kw = vec![
                (
                    "kernel_size".to_string(),
                    Value::tuple(vec![Value::Int(k0 as i64), Value::Int(k1 as i64)]),
                ),
                (
                    "stride".to_string(),
                    Value::tuple(vec![Value::Int(s0 as i64), Value::Int(s1 as i64)]),
                ),
                (
                    "padding".to_string(),
                    Value::tuple(vec![Value::Int(p0 as i64), Value::Int(p1 as i64)]),
                ),
            ];
            if key == "nn.Pool2d" {
                kw.push((
                    "mode".to_string(),
                    Value::str(if jbool(j, "is_max", true) {
                        "max"
                    } else {
                        "avg"
                    }),
                ));
            }
            wrap(key, kw)
        }
        "RNN" | "LSTM" => wrap(
            if ty == "RNN" { "nn.RNN" } else { "nn.LSTM" },
            vec![
                int_kw("input_size", jusize(j, "input_size")?),
                int_kw("hidden_size", jusize(j, "hidden_size")?),
                (
                    "dtype".to_string(),
                    Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                ),
                ("seed".to_string(), Value::Int(0)),
            ],
        ),
        "MultiHeadAttention" | "GQA" => wrap(
            if ty == "GQA" {
                "nn.GQA"
            } else {
                "nn.MultiHeadAttention"
            },
            vec![
                int_kw("hidden_size", jusize(j, "hidden_size")?),
                int_kw("n_heads", jusize(j, "n_heads")?),
                int_kw("n_kv_heads", jusize(j, "n_kv_heads")?),
                ("causal".to_string(), Value::Bool(jbool(j, "causal", true))),
                ("bias".to_string(), Value::Bool(jbool(j, "bias", true))),
                (
                    "dropout".to_string(),
                    Value::Float(j.get("dropout").and_then(|v| v.as_f64()).unwrap_or(0.0)),
                ),
                (
                    "dtype".to_string(),
                    Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                ),
                ("seed".to_string(), Value::Int(0)),
            ],
        ),
        "TransformerBlock" => {
            let mut kw = vec![
                int_kw("hidden_size", jusize(j, "hidden_size")?),
                int_kw("n_heads", jusize(j, "n_heads")?),
                int_kw(
                    "n_kv_heads",
                    jusize(j, "n_kv_heads").unwrap_or(jusize(j, "n_heads")?),
                ),
                (
                    "intermediate_size".to_string(),
                    Value::Int(jusize(j, "intermediate_size")? as i64),
                ),
                (
                    "activation".to_string(),
                    Value::str(
                        j.get("activation")
                            .and_then(|v| v.as_str())
                            .unwrap_or("gelu"),
                    ),
                ),
                (
                    "rms_norm".to_string(),
                    Value::Bool(jbool(j, "rms_norm", false)),
                ),
                (
                    "eps".to_string(),
                    Value::Float(j.get("eps").and_then(|v| v.as_f64()).unwrap_or(1e-5)),
                ),
                (
                    "dropout".to_string(),
                    Value::Float(j.get("dropout").and_then(|v| v.as_f64()).unwrap_or(0.0)),
                ),
                ("bias".to_string(), Value::Bool(jbool(j, "bias", true))),
                (
                    "dtype".to_string(),
                    Value::str(jdtype(j, "dtype", DType::F32)?.name()),
                ),
                ("seed".to_string(), Value::Int(0)),
            ];
            if j.get("causal").and_then(|v| v.as_bool()) == Some(false) {
                // TransformerBlock is causal by design; reject a non-causal
                // checkpoint instead of silently changing its semantics.
                return Err(NyxError::value_error(
                    "TransformerBlock checkpoints must be causal (causal=true)",
                ));
            }
            let mut layer = wrap("nn.TransformerBlock", kw)?;
            layer.set_training(jbool(j, "training", true));
            Ok(layer)
        }
        "Sequential" | "Model" => {
            if ty == "Model" {
                return Err(NyxError::value_error(
                    "cannot load a custom ai.Model from a checkpoint: its forward function is \
                     not serialisable; rebuild the model and call load_state_dict()",
                ));
            }
            let children = j.get("layers").and_then(|v| v.as_array()).ok_or_else(|| {
                NyxError::value_error("Sequential checkpoint is missing 'layers'")
            })?;
            let mut layers = Vec::with_capacity(children.len());
            for child in children {
                layers.push(layer_from_arch(child)?);
            }
            Ok(Layer::Sequential(Rc::new(RefCell::new(SeqObj {
                layers,
                training: jbool(j, "training", true),
                compile: None,
                optimizer: None,
                device: "cpu".to_string(),
                forward_fn: None,
                model_name: None,
            }))))
        }
        other => Err(NyxError::value_error(format!(
            "cannot load layer type '{}' from checkpoint",
            other
        ))),
    }
}

const CKPT_MAGIC: &[u8; 8] = b"NYXOMOD1";

struct LoadedCheckpoint {
    arch: Option<Json>,
    compile: Option<Json>,
    weights: Vec<(String, Tensor)>,
    optimizer: Option<Vec<(String, Tensor)>>,
}

fn checkpoint_bytes(
    arch: Option<Json>,
    compile: Option<Json>,
    weights: &[(String, Tensor)],
    optimizer: Option<&[(String, Tensor)]>,
) -> Result<Vec<u8>, NyxError> {
    let wbytes = nyx_nn::formats::safetensors::to_bytes(weights).map_err(nerr)?;
    let obytes = match optimizer {
        Some(o) if !o.is_empty() => nyx_nn::formats::safetensors::to_bytes(o).map_err(nerr)?,
        _ => Vec::new(),
    };
    let mut header = Json::obj();
    header.set("format", Json::str("nyxo.model.v1"));
    header.set("arch", arch.unwrap_or(Json::Null));
    header.set("compile", compile.unwrap_or(Json::Null));
    header.set("has_optimizer", Json::Bool(!obytes.is_empty()));
    header.set(
        "weights_sha256",
        Json::str(crate::crypto::sha256_hex(&wbytes)),
    );
    header.set(
        "optimizer_sha256",
        Json::str(crate::crypto::sha256_hex(&obytes)),
    );
    let hbytes = header.stringify().into_bytes();
    let mut out = Vec::with_capacity(8 + 4 + hbytes.len() + 4 + wbytes.len() + 4 + obytes.len());
    out.extend_from_slice(CKPT_MAGIC);
    out.extend_from_slice(&(hbytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&hbytes);
    out.extend_from_slice(&(wbytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&wbytes);
    out.extend_from_slice(&(obytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&obytes);
    Ok(out)
}

fn read_u32(bytes: &[u8], pos: &mut usize, what: &str) -> Result<usize, NyxError> {
    if bytes.len() < *pos + 4 {
        return Err(NyxError::value_error(format!(
            "truncated checkpoint (while reading {})",
            what
        )));
    }
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[*pos..*pos + 4]);
    *pos += 4;
    Ok(u32::from_le_bytes(b) as usize)
}

fn read_blob<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    len: usize,
    what: &str,
) -> Result<&'a [u8], NyxError> {
    if bytes.len() < *pos + len {
        return Err(NyxError::value_error(format!(
            "truncated checkpoint (while reading {})",
            what
        )));
    }
    let b = &bytes[*pos..*pos + len];
    *pos += len;
    Ok(b)
}

fn parse_checkpoint(bytes: &[u8]) -> Result<LoadedCheckpoint, NyxError> {
    if bytes.len() < 8 || &bytes[..8] != CKPT_MAGIC {
        return Err(NyxError::value_error(
            "not a NYXO model checkpoint (bad magic header)",
        ));
    }
    let mut pos = 8usize;
    let hlen = read_u32(bytes, &mut pos, "header length")?;
    let hbytes = read_blob(bytes, &mut pos, hlen, "header")?;
    let header = Json::parse(
        std::str::from_utf8(hbytes)
            .map_err(|_| NyxError::value_error("checkpoint header is not valid UTF-8"))?,
    )
    .map_err(super::super::jerr)?;
    let format = header.get("format").and_then(|v| v.as_str()).unwrap_or("");
    if format != "nyxo.model.v1" {
        return Err(NyxError::value_error(format!(
            "unsupported checkpoint format '{}'",
            format
        )));
    }
    let wlen = read_u32(bytes, &mut pos, "weights length")?;
    let wbytes = read_blob(bytes, &mut pos, wlen, "weights")?;
    let olen = read_u32(bytes, &mut pos, "optimizer length")?;
    let obytes = read_blob(bytes, &mut pos, olen, "optimizer state")?;
    if pos != bytes.len() {
        return Err(NyxError::value_error(
            "checkpoint has trailing bytes after the declared sections",
        ));
    }
    if let Some(expected) = header.get("weights_sha256").and_then(|v| v.as_str()) {
        let actual = crate::crypto::sha256_hex(wbytes);
        if actual != expected {
            return Err(NyxError::new(
                "RuntimeError",
                format!(
                    "checkpoint integrity check failed: weights sha256 {} does not match header {}",
                    actual, expected
                ),
            ));
        }
    }
    if let Some(expected) = header.get("optimizer_sha256").and_then(|v| v.as_str()) {
        let actual = crate::crypto::sha256_hex(obytes);
        if actual != expected {
            return Err(NyxError::new(
                "RuntimeError",
                format!(
                    "checkpoint integrity check failed: optimizer sha256 {} does not match header {}",
                    actual, expected
                ),
            ));
        }
    }
    let weights = nyx_nn::formats::safetensors::from_bytes(wbytes).map_err(nerr)?;
    let optimizer = if obytes.is_empty() {
        None
    } else {
        Some(nyx_nn::formats::safetensors::from_bytes(obytes).map_err(nerr)?)
    };
    let arch = match header.get("arch") {
        Some(v) if !v.is_null() => Some(v.clone()),
        _ => None,
    };
    let compile = match header.get("compile") {
        Some(v) if !v.is_null() => Some(v.clone()),
        _ => None,
    };
    Ok(LoadedCheckpoint {
        arch,
        compile,
        weights,
        optimizer,
    })
}

fn write_file(path: &str, bytes: &[u8]) -> Result<(), NyxError> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent).map_err(|e| {
                NyxError::new(
                    "OSError",
                    format!("cannot create directory '{}': {}", parent.display(), e),
                )
            })?;
        }
    }
    std::fs::write(path, bytes)
        .map_err(|e| NyxError::new("OSError", format!("cannot write '{}': {}", path, e)))
}

fn read_file(path: &str) -> Result<Vec<u8>, NyxError> {
    std::fs::read(path)
        .map_err(|e| NyxError::new("OSError", format!("cannot read '{}': {}", path, e)))
}

fn save_checkpoint_file(seq: &Rc<RefCell<SeqObj>>, path: &str) -> Result<(), NyxError> {
    let layer = Layer::Sequential(Rc::clone(seq));
    let arch = layer_arch(&layer)?;
    let weights = layer.state_dict();
    let nparams = layer.parameters().len();
    let (compile_json, opt_state) = {
        let s = seq.borrow();
        let cj = s.compile.as_ref().map(|c| c.to_json());
        // An optimizer attached before LoRA adapters were merged (or attached)
        // may still index parameters that no longer exist.  Drop its state in
        // that case: the weights and compile config still round-trip and a
        // fresh optimizer is built on load.
        let os = s.optimizer.as_ref().and_then(|o| {
            let b = o.borrow();
            if b.param_count() == nparams {
                Some(b.state_dict())
            } else {
                None
            }
        });
        (cj, os)
    };
    let bytes = checkpoint_bytes(Some(arch), compile_json, &weights, opt_state.as_deref())?;
    write_file(path, &bytes)
}

fn attach_optimizer(
    seq: &Rc<RefCell<SeqObj>>,
    cfg: &CompileConfig,
    opt_state: Option<&[(String, Tensor)]>,
) -> Result<(), NyxError> {
    let layer = Layer::Sequential(Rc::clone(seq));
    let params = layer.parameters();
    let mut opt = cfg.optimizer.build(params)?;
    if let Some(state) = opt_state {
        if !state.is_empty() {
            opt.load_state_dict(state).map_err(nerr)?;
        }
    }
    seq.borrow_mut().optimizer = Some(Rc::new(RefCell::new(opt)));
    Ok(())
}

/// `ai.load_model(path)` / `nyxo.models.load_model(path)`.
pub fn load_model_value(path: &str) -> Result<Value, NyxError> {
    let bytes = read_file(path)?;
    let ckpt = parse_checkpoint(&bytes)?;
    let arch = ckpt.arch.ok_or_else(|| {
        NyxError::value_error(
            "checkpoint contains weights only (no architecture); use load_checkpoint() or \
             model.load_state_dict() instead",
        )
    })?;
    let mut layer = layer_from_arch(&arch)?;
    layer.load_state_dict(&ckpt.weights).map_err(nerr)?;
    if let Layer::Sequential(seq) = &layer {
        let cfg = match &ckpt.compile {
            Some(cj) => Some(CompileConfig::from_json(cj)?),
            None => None,
        };
        if let Some(cfg) = &cfg {
            let s = seq.borrow();
            validate_metrics(&resolved_metrics(cfg), &cfg.loss)?;
            drop(s);
            seq.borrow_mut().compile = Some(cfg.clone());
            attach_optimizer(seq, cfg, ckpt.optimizer.as_deref())?;
        }
    }
    Ok(nn::wrap_layer(layer))
}

fn do_load_model(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    reject_unknown(kwargs, &["path"], "load_model")?;
    let p = opt_arg(args, kwargs, 0, "path")
        .ok_or_else(|| NyxError::type_error("load_model() missing required argument: 'path'"))?;
    let path = as_string(p, "path")?;
    load_model_value(&path)
}

fn do_save_model(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    reject_unknown(kwargs, &["model", "path"], "save_model")?;
    let model = opt_arg(args, kwargs, 0, "model")
        .ok_or_else(|| NyxError::type_error("save_model() missing required argument: 'model'"))?;
    let path_v = opt_arg(args, kwargs, 1, "path")
        .ok_or_else(|| NyxError::type_error("save_model() missing required argument: 'path'"))?;
    let path = as_string(path_v, "path")?;
    let layer = nn::layer_of(model).ok_or_else(|| {
        NyxError::type_error("save_model() expects a model object (e.g. ai.Sequential)")
    })?;
    let seq = seq_of(&layer, "save_model")?;
    save_checkpoint_file(&seq, &path)?;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Evaluation helpers
// ---------------------------------------------------------------------------

fn forward_layers(layers: &[Layer], x: &Var) -> Result<Var, NyxError> {
    let mut cur = x.clone();
    for layer in layers {
        cur = layer.forward(&cur).map_err(nerr)?;
    }
    Ok(cur)
}

/// Convert the value returned by a custom `forward` function to a `Var`.
fn output_to_var(v: Value) -> Result<Var, NyxError> {
    tensor::as_var(&v).ok_or_else(|| {
        NyxError::type_error(format!(
            "custom model forward must return a Tensor or Var, got '{}'",
            v.type_name()
        ))
    })
}

/// Forward pass of a model: a custom `ai.Model(layers=..., forward=fn)` calls
/// its NYXO function through the interpreter; a plain `Sequential` runs its
/// layers in order.
fn forward_seq(interp: &mut Interp, seq: &Rc<RefCell<SeqObj>>, x: &Var) -> Result<Var, NyxError> {
    let fwd = seq.borrow().forward_fn.clone();
    match fwd {
        Some(f) => {
            let out = interp.call_value(&f, vec![wrap_var(x.clone())], Vec::new())?;
            output_to_var(out)
        }
        None => {
            let layers = seq.borrow().layers.clone();
            forward_layers(&layers, x)
        }
    }
}

fn layer_parameters(layers: &[Layer]) -> Vec<L::Parameter> {
    let mut out = Vec::new();
    for (i, layer) in layers.iter().enumerate() {
        for p in layer.parameters() {
            out.push(p.prefixed(&i.to_string()));
        }
    }
    out
}

fn eval_with_loss(
    interp: &mut Interp,
    seq: &Rc<RefCell<SeqObj>>,
    ds: &Dataset,
    loss: &LossSpecObj,
    metrics: &[String],
    batch_size: usize,
) -> Result<(f64, Vec<f64>), NyxError> {
    let y_all = ds.y.as_ref().ok_or_else(|| {
        NyxError::value_error("evaluation requires a labeled Dataset with targets")
    })?;
    let n = ds.n();
    let _guard = no_grad();
    let mut m = Layer::Sequential(Rc::clone(seq));
    m.set_training(false);
    let mut total_loss = 0.0f64;
    let mut total_n = 0usize;
    let mut metric_sums = vec![0.0f64; metrics.len()];
    let mut start = 0usize;
    while start < n {
        let end = (start + batch_size).min(n);
        let idx: Vec<usize> = (start..end).collect();
        let xb = ds.x_batch(&idx)?;
        let yb = ds.y_batch(&idx)?.unwrap_or_else(|| y_all.clone());
        let pred = forward_seq(interp, seq, &Var::leaf(xb))?;
        let l = compute_loss(loss, &pred, &yb)?;
        let lv = l.data().item_f64().map_err(terr)?;
        if !lv.is_finite() {
            return Err(NyxError::new(
                "RuntimeError",
                format!(
                    "evaluation produced a non-finite loss ({}) on samples {}..{}",
                    lv, start, end
                ),
            ));
        }
        let bn = end - start;
        total_loss += lv * bn as f64;
        total_n += bn;
        let pd = pred.data();
        for (mi, mname) in metrics.iter().enumerate() {
            if let Some(val) = compute_metric(mname, &pd, &yb, loss)? {
                metric_sums[mi] += val * bn as f64;
            }
        }
        start = end;
    }
    if total_n == 0 {
        return Err(NyxError::value_error("dataset is empty"));
    }
    Ok((
        total_loss / total_n as f64,
        metric_sums
            .into_iter()
            .map(|s| s / total_n as f64)
            .collect(),
    ))
}

fn do_evaluate(
    interp: &mut Interp,
    seq: &Rc<RefCell<SeqObj>>,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    reject_unknown(kwargs, &["data", "batch_size"], "evaluate")?;
    let cfg = seq.borrow().compile.clone().ok_or_else(|| {
        NyxError::new(
            "RuntimeError",
            "model is not compiled; call model.compile(optimizer=..., loss=...) first",
        )
    })?;
    let data_v = opt_arg(args, kwargs, 0, "data")
        .ok_or_else(|| NyxError::type_error("evaluate() missing required argument: 'data'"))?;
    let ds = dataset_from_value(data_v)?;
    let bs = match opt_arg(args, kwargs, 1, "batch_size") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "batch_size")?,
        _ => 32,
    };
    if bs == 0 {
        return Err(NyxError::value_error("batch_size must be > 0"));
    }
    if ds.y.is_none() {
        return Err(NyxError::value_error(
            "evaluate() requires a labeled Dataset with targets (x and y)",
        ));
    }
    let metrics = resolved_metrics(&cfg);
    validate_metrics(&metrics, &cfg.loss)?;
    validate_loss_for_dataset(&cfg.loss, &ds)?;
    let (loss, mvals) = eval_with_loss(interp, seq, &ds, &cfg.loss, &metrics, bs)?;
    let mut pairs = vec![("loss".to_string(), Value::Float(loss))];
    for (name, val) in metrics.iter().zip(mvals.iter()) {
        pairs.push((name.clone(), Value::Float(*val)));
    }
    Ok(dict_value(pairs))
}

fn predict_tensor(
    interp: &mut Interp,
    seq: &Rc<RefCell<SeqObj>>,
    x_all: &Tensor,
    batch_size: usize,
) -> Result<Tensor, NyxError> {
    let n = x_all.shape().first().copied().unwrap_or(0);
    if n == 0 {
        return Err(NyxError::value_error("cannot predict on 0 samples"));
    }
    let _guard = no_grad();
    let mut m = Layer::Sequential(Rc::clone(seq));
    m.set_training(false);
    let mut outs: Vec<Tensor> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let end = (start + batch_size).min(n);
        let idx: Vec<usize> = (start..end).collect();
        let xb = gather_rows(x_all, &idx)?;
        let pred = forward_seq(interp, seq, &Var::leaf(xb))?;
        outs.push(pred.data());
        start = end;
    }
    if outs.len() == 1 {
        Ok(outs.into_iter().next().unwrap())
    } else {
        nyx_tensor::concat(&outs, 0).map_err(terr)
    }
}

fn do_predict(
    interp: &mut Interp,
    seq: &Rc<RefCell<SeqObj>>,
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    reject_unknown(kwargs, &["data", "batch_size"], name)?;
    let data_v = opt_arg(args, kwargs, 0, "data").ok_or_else(|| {
        NyxError::type_error(format!("{}() missing required argument: 'data'", name))
    })?;
    let bs = match opt_arg(args, kwargs, 1, "batch_size") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "batch_size")?,
        _ => 64,
    };
    if bs == 0 {
        return Err(NyxError::value_error("batch_size must be > 0"));
    }
    let ds = if super::dataset::dataset_rc(data_v).is_some() {
        dataset_from_value(data_v)?
    } else {
        super::dataset::unsupervised_from_value(data_v)?
    };
    let raw = predict_tensor(interp, seq, &ds.x, bs)?;
    match name {
        "predict" => Ok(wrap_tensor(raw)),
        "predict_proba" => {
            let cfg = seq.borrow().compile.clone().ok_or_else(|| {
                NyxError::new(
                    "RuntimeError",
                    "model is not compiled; call compile() with a classification loss first",
                )
            })?;
            match cfg.loss.kind {
                super::spec::LossKind::CrossEntropy
                | super::spec::LossKind::SoftmaxCrossEntropy
                | super::spec::LossKind::NLL => Ok(wrap_tensor(
                    nyx_tensor::nn_ops::softmax(&raw, -1).map_err(terr)?,
                )),
                super::spec::LossKind::BCEWithLogits => Ok(wrap_tensor(
                    nyx_tensor::nn_ops::sigmoid(&raw).map_err(terr)?,
                )),
                super::spec::LossKind::BinaryCrossEntropy => Ok(wrap_tensor(raw)),
                _ => Err(NyxError::value_error(
                    "predict_proba() requires a compiled classification loss",
                )),
            }
        }
        _ => {
            let cfg = seq.borrow().compile.clone().ok_or_else(|| {
                NyxError::new(
                    "RuntimeError",
                    "model is not compiled; call compile() with a classification loss first",
                )
            })?;
            match cfg.loss.kind {
                super::spec::LossKind::CrossEntropy
                | super::spec::LossKind::SoftmaxCrossEntropy
                | super::spec::LossKind::NLL => {
                    let idx = T::argmax(&raw, Some(raw.ndim() - 1)).map_err(terr)?;
                    Ok(wrap_tensor(idx.cast(DType::I64)))
                }
                super::spec::LossKind::BCEWithLogits
                | super::spec::LossKind::BinaryCrossEntropy => {
                    let flat = if raw.ndim() == 2 && raw.shape()[1] == 1 {
                        raw.reshape(&[raw.shape()[0]]).map_err(terr)?
                    } else {
                        raw
                    };
                    let threshold = if cfg.loss.kind == super::spec::LossKind::BCEWithLogits {
                        0.0
                    } else {
                        0.5
                    };
                    let vals = flat.to_vec_f64();
                    let out: Vec<i64> = vals
                        .iter()
                        .map(|&v| if v >= threshold { 1 } else { 0 })
                        .collect();
                    Ok(wrap_tensor(
                        Tensor::from_slice_i64(&[out.len()], &out).map_err(terr)?,
                    ))
                }
                _ => Err(NyxError::value_error(
                    "predict_classes() requires a compiled classification loss",
                )),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------

fn comma_int(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn shape_str(last: Option<usize>, extra: Option<&str>) -> String {
    match (last, extra) {
        (_, Some(e)) => e.to_string(),
        (Some(d), None) => format!("(None, {})", d),
        (None, None) => "(None, ?)".to_string(),
    }
}

fn summary_string(layers: &[Layer]) -> Result<String, NyxError> {
    let mut rows: Vec<(String, String, usize)> = Vec::new();
    let mut last: Option<usize> = None;
    let mut total = 0usize;
    let mut trainable = 0usize;
    for (i, layer) in layers.iter().enumerate() {
        let (name, shape, _): (String, String, usize) = match layer {
            Layer::Linear(l) => {
                let l = l.borrow();
                if let Some(prev) = last {
                    if prev != l.in_features {
                        return Err(NyxError::value_error(format!(
                            "shape mismatch at layer {} (Linear): expects {} input features but \
                             the previous layer outputs {}",
                            i, l.in_features, prev
                        )));
                    }
                }
                last = Some(l.out_features);
                ("Linear".to_string(), shape_str(last, None), 0)
            }
            Layer::Embedding(l) => {
                let l = l.borrow();
                last = Some(l.dim);
                (
                    "Embedding".to_string(),
                    format!("(None, seq, {})", l.dim),
                    0,
                )
            }
            Layer::LayerNorm(l) => {
                let l = l.borrow();
                let prod: usize = l.normalized_shape.iter().product();
                if let Some(prev) = last {
                    if prev != prod {
                        return Err(NyxError::value_error(format!(
                            "shape mismatch at layer {} (LayerNorm): normalized_shape product {} \
                             does not match previous output width {}",
                            i, prod, prev
                        )));
                    }
                }
                last = Some(prod);
                ("LayerNorm".to_string(), shape_str(last, None), 0)
            }
            Layer::RmsNorm(l) => {
                let l = l.borrow();
                let prod: usize = l.normalized_shape.iter().product();
                if let Some(prev) = last {
                    if prev != prod {
                        return Err(NyxError::value_error(format!(
                            "shape mismatch at layer {} (RmsNorm): normalized_shape product {} \
                             does not match previous output width {}",
                            i, prod, prev
                        )));
                    }
                }
                last = Some(prod);
                ("RmsNorm".to_string(), shape_str(last, None), 0)
            }
            Layer::BatchNorm1d(l) => {
                let l = l.borrow();
                if let Some(prev) = last {
                    if prev != l.num_features {
                        return Err(NyxError::value_error(format!(
                            "shape mismatch at layer {} (BatchNorm1d): expects {} input features \
                             but the previous layer outputs {}",
                            i, l.num_features, prev
                        )));
                    }
                }
                last = Some(l.num_features);
                ("BatchNorm1d".to_string(), shape_str(last, None), 0)
            }
            Layer::ReLU => ("ReLU".to_string(), shape_str(last, None), 0),
            Layer::Sigmoid => ("Sigmoid".to_string(), shape_str(last, None), 0),
            Layer::Tanh => ("Tanh".to_string(), shape_str(last, None), 0),
            Layer::Silu => ("SiLU".to_string(), shape_str(last, None), 0),
            Layer::Gelu(_) => ("GELU".to_string(), shape_str(last, None), 0),
            Layer::Softmax(_) => ("Softmax".to_string(), shape_str(last, None), 0),
            Layer::Dropout(d) => (
                format!("Dropout(p={})", d.borrow().p),
                shape_str(last, None),
                0,
            ),
            Layer::Flatten => {
                // Flattening keeps the total width only when the per-sample
                // shape is already 1-D; spatial dimensions from Conv2d are
                // unknown without an input sample.
                ("Flatten".to_string(), shape_str(last, None), 0)
            }
            Layer::Conv2d(c) => {
                let c = c.borrow();
                if let Some(prev) = last {
                    if prev != c.in_channels {
                        return Err(NyxError::value_error(format!(
                            "shape mismatch at layer {} (Conv2d): expects {} input channels but \
                             the previous layer outputs width {}",
                            i, c.in_channels, prev
                        )));
                    }
                }
                last = None;
                (
                    "Conv2d".to_string(),
                    format!("(None, {}, ?, ?)", c.out_channels),
                    0,
                )
            }
            Layer::Pool2d(p) => {
                last = None;
                (
                    if p.is_max { "MaxPool2d" } else { "AvgPool2d" }.to_string(),
                    "(None, ?, ?, ?)".to_string(),
                    0,
                )
            }
            Layer::Rnn(r) => {
                last = Some(r.borrow().hidden_size);
                (
                    "RNN".to_string(),
                    format!("(None, seq, {})", last.unwrap()),
                    0,
                )
            }
            Layer::Lstm(l) => {
                last = Some(l.borrow().hidden_size);
                (
                    "LSTM".to_string(),
                    format!("(None, seq, {})", last.unwrap()),
                    0,
                )
            }
            Layer::Mha(a) => {
                let a = a.borrow();
                let hidden = a.n_heads * a.head_dim;
                let ok = last.map_or(true, |prev| {
                    if prev != hidden {
                        return false;
                    }
                    true
                });
                if !ok {
                    return Err(NyxError::value_error(format!(
                        "shape mismatch at layer {} ({}): expects hidden_size {} but the \
                         previous layer outputs {}",
                        i,
                        if a.n_kv_heads == a.n_heads {
                            "MultiHeadAttention"
                        } else {
                            "GQA"
                        },
                        hidden,
                        last.unwrap_or(0)
                    )));
                }
                last = Some(hidden);
                (
                    if a.n_kv_heads == a.n_heads {
                        "MultiHeadAttention".to_string()
                    } else {
                        "GQA".to_string()
                    },
                    format!("(None, seq, {})", hidden),
                    0,
                )
            }
            Layer::TransformerBlock(b) => {
                let b = b.borrow();
                let hidden = b.attn.n_heads * b.attn.head_dim;
                if let Some(prev) = last {
                    if prev != hidden {
                        return Err(NyxError::value_error(format!(
                            "shape mismatch at layer {} (TransformerBlock): expects hidden_size \
                             {} but the previous layer outputs {}",
                            i, hidden, prev
                        )));
                    }
                }
                last = Some(hidden);
                (
                    "TransformerBlock".to_string(),
                    format!("(None, seq, {})", hidden),
                    0,
                )
            }
            Layer::Sequential(s) => {
                let b = s.borrow();
                if let Some(prev) = last {
                    if let Some(Layer::Linear(l)) = b.layers.first() {
                        if l.borrow().in_features != prev {
                            return Err(NyxError::value_error(format!(
                                "shape mismatch at layer {} (nested Sequential): expects {} \
                                 inputs but the previous layer outputs {}",
                                i,
                                l.borrow().in_features,
                                prev
                            )));
                        }
                    }
                }
                // Approximate by the last known width of the final Linear.
                if let Some(Layer::Linear(l)) = b.layers.last() {
                    last = Some(l.borrow().out_features);
                } else {
                    last = None;
                }
                ("Sequential".to_string(), shape_str(last, None), 0)
            }
        };
        let params = layer.parameters();
        let pcount: usize = params.iter().map(|p| p.numel()).sum();
        let tcount: usize = params
            .iter()
            .filter(|p| p.var.requires_grad())
            .map(|p| p.numel())
            .sum();
        total += pcount;
        trainable += tcount;
        rows.push((name, shape, pcount));
    }
    let w_type = rows.iter().map(|r| r.0.len()).max().unwrap_or(5).max(5) + 2;
    let w_shape = rows.iter().map(|r| r.1.len()).max().unwrap_or(11).max(11) + 2;
    let mut out = String::new();
    out.push_str("Model: Sequential\n");
    let header = format!(
        "{:<w_type$}{:<w_shape$}{}",
        "Layer (type)", "Output Shape", "Param #"
    );
    out.push_str(&header);
    out.push('\n');
    let rule = "=".repeat(w_type + w_shape + 12);
    out.push_str(&rule);
    out.push('\n');
    for (name, shape, p) in &rows {
        out.push_str(&format!(
            "{:<w_type$}{:<w_shape$}{}\n",
            name,
            shape,
            comma_int(*p)
        ));
    }
    out.push_str(&rule);
    out.push('\n');
    out.push_str(&format!("Total params: {}\n", comma_int(total)));
    out.push_str(&format!("Trainable params: {}\n", comma_int(trainable)));
    out.push_str(&format!(
        "Non-trainable params: {}\n",
        comma_int(total.saturating_sub(trainable))
    ));
    Ok(out)
}

// ---------------------------------------------------------------------------
// fit()
// ---------------------------------------------------------------------------

const FIT_KWARGS: &[&str] = &[
    "data",
    "epochs",
    "batch_size",
    "validation_split",
    "validation_data",
    "shuffle",
    "seed",
    "verbose",
    "early_stopping",
    "patience",
    "min_delta",
    "restore_best_weights",
    "grad_clip",
    "grad_accum",
    "lr_schedule",
    "lr_step_size",
    "lr_gamma",
    "checkpoint",
    "resume",
];

fn shuffle_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut state = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x1234_5678_9ABC_DEF1);
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..n).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    idx
}

fn do_fit(
    interp: &mut Interp,
    seq: &Rc<RefCell<SeqObj>>,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    reject_unknown(kwargs, FIT_KWARGS, "fit")?;
    let data_v = opt_arg(args, kwargs, 0, "data")
        .ok_or_else(|| NyxError::type_error("fit() missing required argument: 'data'"))?;
    if seq.borrow().layers.is_empty() {
        return Err(NyxError::value_error(
            "cannot fit a Sequential model with no layers",
        ));
    }
    // --- options ---------------------------------------------------------
    let epochs = match opt_arg(args, kwargs, 1, "epochs") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "epochs")?,
        _ => 10,
    };
    if epochs == 0 {
        return Err(NyxError::value_error("epochs must be >= 1"));
    }
    let batch_size = opt_usize_kw(kwargs, "batch_size", 32)?;
    if batch_size == 0 {
        return Err(NyxError::value_error("batch_size must be >= 1"));
    }
    let shuffle = opt_bool_kw(kwargs, "shuffle", true)?;
    let seed = opt_usize_kw(kwargs, "seed", 42)? as u64;
    let verbose = verbose_flag(kwarg(kwargs, "verbose"))?;
    let validation_split = opt_f64_kw(kwargs, "validation_split", 0.0)?;
    if !(0.0..1.0).contains(&validation_split) {
        return Err(NyxError::value_error(format!(
            "validation_split must be in [0, 1), got {}",
            validation_split
        )));
    }
    let validation_data_v = kwarg(kwargs, "validation_data").filter(|v| !matches!(v, Value::None));
    if validation_data_v.is_some() && validation_split > 0.0 {
        return Err(NyxError::value_error(
            "pass either validation_data or validation_split, not both",
        ));
    }
    let grad_clip = match kwarg(kwargs, "grad_clip") {
        Some(v) if !matches!(v, Value::None) => {
            let g = as_f64(v, "grad_clip")?;
            if !(g.is_finite() && g > 0.0) {
                return Err(NyxError::value_error("grad_clip must be > 0"));
            }
            Some(g)
        }
        _ => None,
    };
    let grad_accum = opt_usize_kw(kwargs, "grad_accum", 1)?;
    if grad_accum == 0 {
        return Err(NyxError::value_error("grad_accum must be >= 1"));
    }
    let patience_default = 3usize;
    let patience = opt_usize_kw(kwargs, "patience", patience_default)?;
    let (early_enabled, patience_eff) = match kwarg(kwargs, "early_stopping") {
        None | Some(Value::None) | Some(Value::Bool(false)) => (false, patience),
        Some(Value::Bool(true)) => (true, patience.max(1)),
        Some(Value::Int(n)) => {
            if *n < 0 {
                return Err(NyxError::value_error(
                    "early_stopping patience must be >= 0",
                ));
            }
            (*n > 0, *n as usize)
        }
        Some(other) => {
            return Err(NyxError::type_error(format!(
                "early_stopping must be a bool or a patience integer, got '{}'",
                other.type_name()
            )))
        }
    };
    let min_delta = opt_f64_kw(kwargs, "min_delta", 0.0)?;
    if min_delta < 0.0 {
        return Err(NyxError::value_error("min_delta must be >= 0"));
    }
    let restore_best = opt_bool_kw(kwargs, "restore_best_weights", true)?;
    let lr_step_size = opt_usize_kw(kwargs, "lr_step_size", 10)? as u64;
    let lr_gamma = opt_f64_kw(kwargs, "lr_gamma", 0.1)?;
    let checkpoint_path = opt_string_kw(kwargs, "checkpoint")?;
    let resume_path = opt_string_kw(kwargs, "resume")?;
    let fit_schedule = opt_string_kw(kwargs, "lr_schedule")?;

    // --- data ------------------------------------------------------------
    let ds = dataset_from_value(data_v)?;
    if ds.y.is_none() {
        return Err(NyxError::value_error(
            "fit() requires a labeled Dataset with targets (x and y)",
        ));
    }
    let (train_ds, val_ds): (Dataset, Option<Dataset>) = if let Some(vd) = validation_data_v {
        let vds = dataset_from_value(vd)?;
        if vds.y.is_none() {
            return Err(NyxError::value_error(
                "validation_data must be a labeled Dataset with targets",
            ));
        }
        (ds, Some(vds))
    } else if validation_split > 0.0 {
        let (tr, va) = ds.split_with(validation_split, true, seed)?;
        (tr, Some(va))
    } else {
        (ds, None)
    };
    let n_train = train_ds.n();

    // --- compile state / resume -------------------------------------------
    if seq.borrow().compile.is_none() {
        if let Some(path) = &resume_path {
            let bytes = read_file(path)?;
            let ckpt = parse_checkpoint(&bytes)?;
            if let Some(cj) = &ckpt.compile {
                seq.borrow_mut().compile = Some(CompileConfig::from_json(cj)?);
            }
        }
    }
    let mut cfg = seq.borrow().compile.clone().ok_or_else(|| {
        NyxError::new(
            "RuntimeError",
            "model is not compiled; call model.compile(optimizer=..., loss=...) first",
        )
    })?;
    if cfg.loss.reduction == "none" {
        return Err(NyxError::value_error(
            "fit() needs a scalar loss; use reduction='mean' or 'sum'",
        ));
    }
    let metrics = resolved_metrics(&cfg);
    validate_metrics(&metrics, &cfg.loss)?;
    validate_loss_for_dataset(&cfg.loss, &train_ds)?;
    if let Some(vds) = &val_ds {
        validate_loss_for_dataset(&cfg.loss, vds)?;
    }
    let schedule_name = fit_schedule.or_else(|| cfg.lr_schedule.clone());
    if let Some(s) = &schedule_name {
        validate_schedule_name(s)?;
    }

    let mut resume_opt_state: Option<Vec<(String, Tensor)>> = None;
    if let Some(path) = &resume_path {
        let bytes = read_file(path)?;
        let ckpt = parse_checkpoint(&bytes)?;
        let layer = Layer::Sequential(Rc::clone(seq));
        layer.clone().load_state_dict(&ckpt.weights).map_err(|e| {
            NyxError::value_error(format!(
                "cannot resume from '{}': weights do not match this model: {}",
                path, e
            ))
        })?;
        resume_opt_state = ckpt.optimizer;
        if seq.borrow().compile.is_none() {
            if let Some(cj) = &ckpt.compile {
                seq.borrow_mut().compile = Some(CompileConfig::from_json(cj)?);
            }
        }
        cfg = seq.borrow().compile.clone().unwrap();
    }

    // --- optimizer ---------------------------------------------------------
    if seq.borrow().optimizer.is_none() {
        attach_optimizer(seq, &cfg, None)?;
    }
    if let Some(state) = &resume_opt_state {
        let opt_rc = seq.borrow().optimizer.clone().unwrap();
        opt_rc.borrow_mut().load_state_dict(state).map_err(nerr)?;
    }
    let opt_rc = seq.borrow().optimizer.clone().unwrap();
    let base_lr = cfg.optimizer.lr;
    let batches_per_epoch = (n_train + batch_size - 1) / batch_size;
    let steps_per_epoch = ((batches_per_epoch + grad_accum - 1) / grad_accum).max(1);
    let total_steps = (epochs as u64) * (steps_per_epoch as u64);
    let schedule = match &schedule_name {
        Some(s) => build_schedule(s, total_steps, lr_step_size, lr_gamma)?,
        None => None,
    };

    // --- training loop -----------------------------------------------------
    let layers = seq.borrow().layers.clone();
    let mut hist_loss: Vec<f64> = Vec::new();
    let mut hist_metrics: Vec<Vec<f64>> = vec![Vec::new(); metrics.len()];
    let mut hist_val_loss: Vec<f64> = Vec::new();
    let mut hist_val_metrics: Vec<Vec<f64>> = vec![Vec::new(); metrics.len()];
    let mut hist_lr: Vec<f64> = Vec::new();
    let mut best_monitor = f64::INFINITY;
    let mut best_epoch: Option<usize> = None;
    let mut best_state: Option<Vec<(String, Tensor)>> = None;
    let mut epochs_since_best = 0usize;
    let mut stopped_epoch: Option<usize> = None;
    let model = Layer::Sequential(Rc::clone(seq));

    for epoch in 1..=epochs {
        let mut m = model.clone();
        m.set_training(true);
        let order = if shuffle {
            shuffle_indices(n_train, seed.wrapping_add(epoch as u64 * 0x9E37_79B9))
        } else {
            (0..n_train).collect::<Vec<usize>>()
        };
        let batch_slices: Vec<&[usize]> = order.chunks(batch_size).collect();
        let mut total_loss = 0.0f64;
        let mut total_n = 0usize;
        let mut metric_sums = vec![0.0f64; metrics.len()];
        for window in batch_slices.chunks(grad_accum) {
            let wlen = window.len() as f64;
            opt_rc.borrow_mut().zero_grad();
            for idx in window {
                let xb = train_ds.x_batch(idx)?;
                let yb = train_ds.y_batch(idx)?.unwrap();
                let pred = forward_seq(interp, seq, &Var::leaf(xb))?;
                let loss = compute_loss(&cfg.loss, &pred, &yb)?;
                let lv = loss.data().item_f64().map_err(terr)?;
                if !lv.is_finite() {
                    return Err(NyxError::new(
                        "RuntimeError",
                        format!(
                            "non-finite training loss ({}) at epoch {} (batch starting at sample {})",
                            lv,
                            epoch,
                            idx.first().copied().unwrap_or(0)
                        ),
                    ));
                }
                let bn = idx.len();
                total_loss += lv * bn as f64;
                total_n += bn;
                let pd = pred.data();
                for (mi, mname) in metrics.iter().enumerate() {
                    if let Some(val) = compute_metric(mname, &pd, &yb, &cfg.loss)? {
                        metric_sums[mi] += val * bn as f64;
                    }
                }
                if window.len() > 1 {
                    let scaled = A::div_scalar(&loss, wlen).map_err(aerr)?;
                    scaled.backward().map_err(aerr)?;
                } else {
                    loss.backward().map_err(aerr)?;
                }
            }
            if let Some(max_norm) = grad_clip {
                let params = layer_parameters(&layers);
                clip_grad_norm(&params, max_norm).map_err(nerr)?;
            }
            {
                let mut opt = opt_rc.borrow_mut();
                if let Some(sch) = &schedule {
                    let lr = sch.lr_at(base_lr, opt.step_count());
                    opt.set_learning_rate(lr);
                }
                opt.step();
            }
        }
        let epoch_loss = total_loss / total_n as f64;
        let epoch_metrics: Vec<f64> = metric_sums.iter().map(|s| *s / total_n as f64).collect();
        let mut val_pair: Option<(f64, Vec<f64>)> = None;
        if let Some(vds) = &val_ds {
            let (vl, vm) = eval_with_loss(interp, seq, vds, &cfg.loss, &metrics, batch_size)?;
            val_pair = Some((vl, vm));
        }
        let cur_lr = opt_rc.borrow().learning_rate();
        hist_loss.push(epoch_loss);
        for (mi, v) in epoch_metrics.iter().enumerate() {
            hist_metrics[mi].push(*v);
        }
        hist_lr.push(cur_lr);
        if let Some((vl, vm)) = &val_pair {
            hist_val_loss.push(*vl);
            for (mi, v) in vm.iter().enumerate() {
                hist_val_metrics[mi].push(*v);
            }
        }
        // Early stopping monitor.
        let monitor = match &val_pair {
            Some((vl, _)) => *vl,
            None => epoch_loss,
        };
        if monitor < best_monitor - min_delta {
            best_monitor = monitor;
            best_epoch = Some(epoch);
            epochs_since_best = 0;
            if early_enabled || checkpoint_path.is_some() {
                best_state = Some(model.state_dict());
            }
        } else {
            epochs_since_best += 1;
        }
        if verbose {
            let mut line = format!("Epoch {}/{} - loss: {:.4}", epoch, epochs, epoch_loss);
            for (mi, mname) in metrics.iter().enumerate() {
                line.push_str(&format!(" - {}: {:.4}", mname, epoch_metrics[mi]));
            }
            if let Some((vl, vm)) = &val_pair {
                line.push_str(&format!(" - val_loss: {:.4}", vl));
                for (mi, mname) in metrics.iter().enumerate() {
                    line.push_str(&format!(" - val_{}: {:.4}", mname, vm[mi]));
                }
            }
            line.push('\n');
            write_stdout(interp, &line);
        }
        if let Some(path) = &checkpoint_path {
            save_checkpoint_file(seq, path)?;
        }
        if early_enabled && epochs_since_best >= patience_eff {
            stopped_epoch = Some(epoch);
            break;
        }
    }

    if let Some(st) = &best_state {
        if early_enabled && restore_best {
            let mut m = model.clone();
            m.load_state_dict(st).map_err(nerr)?;
        }
    }
    // Restore training mode on the model after validation/fit.
    {
        let mut m = model.clone();
        m.set_training(true);
    }

    let mut pairs: Vec<(String, Value)> = Vec::new();
    pairs.push((
        "loss".to_string(),
        Value::list(hist_loss.iter().map(|&v| Value::Float(v)).collect()),
    ));
    for (mi, mname) in metrics.iter().enumerate() {
        pairs.push((
            mname.clone(),
            Value::list(hist_metrics[mi].iter().map(|&v| Value::Float(v)).collect()),
        ));
    }
    if val_ds.is_some() {
        pairs.push((
            "val_loss".to_string(),
            Value::list(hist_val_loss.iter().map(|&v| Value::Float(v)).collect()),
        ));
        for (mi, mname) in metrics.iter().enumerate() {
            pairs.push((
                format!("val_{}", mname),
                Value::list(
                    hist_val_metrics[mi]
                        .iter()
                        .map(|&v| Value::Float(v))
                        .collect(),
                ),
            ));
        }
    }
    pairs.push((
        "lr".to_string(),
        Value::list(hist_lr.iter().map(|&v| Value::Float(v)).collect()),
    ));
    pairs.push(("epochs".to_string(), Value::Int(hist_loss.len() as i64)));
    pairs.push((
        "stopped_epoch".to_string(),
        match stopped_epoch {
            Some(e) => Value::Int(e as i64),
            None => Value::None,
        },
    ));
    pairs.push((
        "best_epoch".to_string(),
        match best_epoch {
            Some(e) => Value::Int(e as i64),
            None => Value::None,
        },
    ));
    Ok(dict_value(pairs))
}

// ---------------------------------------------------------------------------
// Method dispatch
// ---------------------------------------------------------------------------

fn layer_method_inner(
    interp: &mut Interp,
    name: &str,
    layer: &Layer,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let seq = seq_of(layer, name)?;
    match name {
        "compile" => do_compile(&seq, &args[1..], kwargs),
        "fit" => do_fit(interp, &seq, &args[1..], kwargs),
        "evaluate" => do_evaluate(interp, &seq, &args[1..], kwargs),
        "predict" | "predict_proba" | "predict_classes" => {
            do_predict(interp, &seq, name, &args[1..], kwargs)
        }
        "summary" => {
            reject_unknown(kwargs, &[], "summary")?;
            let layers = seq.borrow().layers.clone();
            let text = summary_string(&layers)?;
            write_stdout(interp, &text);
            Ok(Value::str(&text))
        }
        "save" => {
            reject_unknown(kwargs, &["path"], "save")?;
            let p = opt_arg(&args[1..], kwargs, 0, "path")
                .ok_or_else(|| NyxError::type_error("save() missing required argument: 'path'"))?;
            let path = as_string(p, "path")?;
            save_checkpoint_file(&seq, &path)?;
            Ok(Value::None)
        }
        "to" => do_to_device(&seq, args, kwargs),
        "count_params" => {
            let total: usize = seq
                .borrow()
                .layers
                .iter()
                .flat_map(|l| l.parameters())
                .map(|p| p.numel())
                .sum();
            Ok(Value::Int(total as i64))
        }
        "load_model" => {
            reject_unknown(kwargs, &["path"], "load_model")?;
            let p = opt_arg(&args[1..], kwargs, 0, "path").ok_or_else(|| {
                NyxError::type_error("load_model() missing required argument: 'path'")
            })?;
            load_model_value(&as_string(p, "path")?)
        }
        other => Err(NyxError::attribute_error(format!(
            "Sequential has no method '{}'",
            other
        ))),
    }
}

/// Entry point called from `nn::layer_method` for training/checkpoint methods.
pub fn layer_training_method(
    interp: &mut Interp,
    name: &str,
    layer: &Layer,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    layer_method_inner(interp, name, layer, args, kwargs)
}

/// `ai.load_model` (function dispatch `nyxo_load_model`).
pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    match name {
        "nyxo_load_model" => Some(do_load_model(args, kwargs)),
        "nyxo_save_model" => Some(do_save_model(args, kwargs)),
        _ => None,
    }
}
