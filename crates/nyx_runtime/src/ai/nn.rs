//! Neural-network layers, losses, optimizers, models, tokenizers, data,

#![allow(dead_code)]
//! training and model formats for `nyx_ai`.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use nyx_autograd::Var;
use nyx_json::Json;
use nyx_nn::attention::{fused_attention, reference_attention};
use nyx_nn::data::{CausalLmDataset, DataLoader};
use nyx_nn::formats::gguf::{GgufFile, GgufValue};
use nyx_nn::formats::onnx::{OnnxAttr, OnnxModel, OnnxNode};
use nyx_nn::formats::safetensors;
use nyx_nn::generate::{self, GenerationConfig};
use nyx_nn::hf;
use nyx_nn::infer::{CausalLMEngine, InferKvCache};
use nyx_nn::layers::{self as L, Module, Parameter};
use nyx_nn::losses;
use nyx_nn::optim::{self as O, AdamW, LrSchedule, Optimizer, Sgd};
use nyx_nn::quant::{self as Q, QuantBits, QuantConfig, QuantGranularity, QuantizedTensor};
use nyx_nn::tokenizer::Tokenizer;
use nyx_nn::train::{self as tr, EpochMetrics, EvalMetrics, TrainConfig, TrainSummary, Trainer};
use nyx_nn::transformer::{CausalLM, KvCache, ModelConfig, MultiHeadAttention, TransformerBlock};
use nyx_tensor::{DType, Tensor};

use super::tensor::{self, wrap_tensor, wrap_var};
use super::{
    aerr, as_bool, as_dtype, as_f64, as_i64, as_isize, as_shape, as_string, as_usize, dict_of,
    jerr, json_arg, json_to_value, kwarg, method_value, native_rc, nerr, new_native, next_seed,
    opt_arg, opt_dtype, req_arg, terr, value_to_f64_list, value_to_json,
};
use crate::interp::Interp;
use crate::value::{NyxError, Value};

// ---------------------------------------------------------------------------
// Layer wrapper
// ---------------------------------------------------------------------------

/// Every layer type the runtime exposes.  Variants that own mutable state
/// (dropout counters, `Sequential` children, LoRA weights) share it through an
/// `Rc<RefCell<..>>`, so cloning a `Layer` keeps referring to the same layer.
#[derive(Clone)]
pub enum Layer {
    Linear(Rc<RefCell<L::Linear>>),
    Embedding(Rc<RefCell<L::Embedding>>),
    LayerNorm(Rc<RefCell<L::LayerNorm>>),
    RmsNorm(Rc<RefCell<L::RmsNorm>>),
    BatchNorm1d(Rc<RefCell<L::BatchNorm1d>>),
    ReLU,
    Sigmoid,
    Tanh,
    Silu,
    Gelu(L::Gelu),
    Softmax(L::Softmax),
    Dropout(Rc<RefCell<L::Dropout>>),
    Flatten,
    Conv2d(Rc<RefCell<L::Conv2d>>),
    Pool2d(L::Pool2d),
    Rnn(Rc<RefCell<L::Rnn>>),
    Lstm(Rc<RefCell<L::Lstm>>),
    /// Multi-head attention (`n_kv_heads == n_heads`) or grouped-query
    /// attention (`n_kv_heads < n_heads`); both use the same native module.
    Mha(Rc<RefCell<MultiHeadAttention>>),
    /// Pre-norm transformer block: attention + feed-forward with residuals.
    TransformerBlock(Rc<RefCell<TransformerBlock>>),
    Sequential(Rc<RefCell<SeqObj>>),
}

/// A `Sequential` container over wrapped layers, or a custom `ai.Model`
/// (same container plus a user-supplied `forward` callable).
#[derive(Clone)]
pub struct SeqObj {
    pub layers: Vec<Layer>,
    pub training: bool,
    /// Compile configuration set by `model.compile(optimizer=..., loss=...)`.
    pub compile: Option<super::nyxo::train::CompileConfig>,
    /// Parameter-bound optimizer built lazily on the first `fit()`.
    pub optimizer: Option<Rc<RefCell<Box<dyn Optimizer>>>>,
    /// Device the model was placed on (`"cpu"` in this build).
    pub device: String,
    /// Set for `ai.Model(layers, forward=fn)`: a NYXO callable applied to the
    /// input tensor instead of running `layers` in order.
    pub forward_fn: Option<Value>,
    /// Optional display name for a custom model.
    pub model_name: Option<String>,
}

impl Layer {
    fn kind(&self) -> (&'static str, &'static str) {
        match self {
            Layer::Linear(_) => ("nn.Linear", "Linear"),
            Layer::Embedding(_) => ("nn.Embedding", "Embedding"),
            Layer::LayerNorm(_) => ("nn.LayerNorm", "LayerNorm"),
            Layer::RmsNorm(_) => ("nn.RmsNorm", "RmsNorm"),
            Layer::BatchNorm1d(_) => ("nn.BatchNorm1d", "BatchNorm1d"),
            Layer::ReLU => ("nn.ReLU", "ReLU"),
            Layer::Sigmoid => ("nn.Sigmoid", "Sigmoid"),
            Layer::Tanh => ("nn.Tanh", "Tanh"),
            Layer::Silu => ("nn.SiLU", "SiLU"),
            Layer::Gelu(_) => ("nn.GELU", "GELU"),
            Layer::Softmax(_) => ("nn.Softmax", "Softmax"),
            Layer::Dropout(_) => ("nn.Dropout", "Dropout"),
            Layer::Flatten => ("nn.Flatten", "Flatten"),
            Layer::Conv2d(_) => ("nn.Conv2d", "Conv2d"),
            Layer::Pool2d(_) => ("nn.Pool2d", "Pool2d"),
            Layer::Rnn(_) => ("nn.RNN", "RNN"),
            Layer::Lstm(_) => ("nn.LSTM", "LSTM"),
            Layer::Mha(a) => {
                let a = a.borrow();
                if a.n_kv_heads == a.n_heads {
                    ("nn.MultiHeadAttention", "MultiHeadAttention")
                } else {
                    ("nn.GQA", "GQA")
                }
            }
            Layer::TransformerBlock(_) => ("nn.TransformerBlock", "TransformerBlock"),
            Layer::Sequential(s) => {
                if s.borrow().forward_fn.is_some() {
                    ("nn.Model", "Model")
                } else {
                    ("nn.Sequential", "Sequential")
                }
            }
        }
    }
}

impl Module for Layer {
    fn forward(&self, x: &Var) -> nyx_nn::Result<Var> {
        match self {
            Layer::Linear(l) => l.borrow().forward(x),
            Layer::Embedding(l) => l.borrow().forward(x),
            Layer::LayerNorm(l) => l.borrow().forward(x),
            Layer::RmsNorm(l) => l.borrow().forward(x),
            Layer::BatchNorm1d(l) => l.borrow().forward(x),
            Layer::ReLU => L::ReLU.forward(x),
            Layer::Sigmoid => L::Sigmoid.forward(x),
            Layer::Tanh => L::Tanh.forward(x),
            Layer::Silu => L::Silu.forward(x),
            Layer::Gelu(g) => g.forward(x),
            Layer::Softmax(s) => s.forward(x),
            Layer::Dropout(d) => d.borrow().forward(x),
            Layer::Flatten => L::Flatten.forward(x),
            Layer::Conv2d(c) => c.borrow().forward(x),
            Layer::Pool2d(p) => p.forward(x),
            Layer::Rnn(r) => r.borrow().forward(x),
            Layer::Lstm(l) => l.borrow().forward(x),
            Layer::Mha(a) => a.borrow().forward_attn(x, None),
            Layer::TransformerBlock(b) => b.borrow().forward_block(x, None),
            Layer::Sequential(s) => {
                let b = s.borrow();
                if b.forward_fn.is_some() {
                    return Err(nyx_nn::NnError::Invalid(
                        "a custom ai.Model must be called through its forward function \
                         (model(x), fit, evaluate or predict); it cannot be nested inside \
                         another Sequential"
                            .to_string(),
                    ));
                }
                let mut cur = x.clone();
                for layer in &b.layers {
                    cur = layer.forward(&cur)?;
                }
                Ok(cur)
            }
        }
    }

    fn parameters(&self) -> Vec<Parameter> {
        match self {
            Layer::Linear(l) => l.borrow().parameters(),
            Layer::Embedding(l) => l.borrow().parameters(),
            Layer::LayerNorm(l) => l.borrow().parameters(),
            Layer::RmsNorm(l) => l.borrow().parameters(),
            Layer::BatchNorm1d(l) => l.borrow().parameters(),
            Layer::Conv2d(c) => c.borrow().parameters(),
            Layer::Rnn(r) => r.borrow().parameters(),
            Layer::Lstm(l) => l.borrow().parameters(),
            Layer::Mha(a) => a.borrow().parameters(),
            Layer::TransformerBlock(b) => b.borrow().parameters(),
            Layer::Sequential(s) => {
                let b = s.borrow();
                let mut out = Vec::new();
                for (i, layer) in b.layers.iter().enumerate() {
                    for p in layer.parameters() {
                        out.push(p.prefixed(&i.to_string()));
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    fn buffers(&self) -> Vec<(String, Tensor)> {
        match self {
            Layer::BatchNorm1d(l) => l.borrow().buffers(),
            Layer::Sequential(s) => {
                let b = s.borrow();
                let mut out = Vec::new();
                for (i, layer) in b.layers.iter().enumerate() {
                    for (k, t) in layer.buffers() {
                        out.push((format!("{}.{}", i, k), t));
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    fn load_buffers(&mut self, tensors: &[(String, Tensor)]) -> nyx_nn::Result<()> {
        match self {
            Layer::BatchNorm1d(l) => l.borrow_mut().load_buffers(tensors),
            Layer::Sequential(s) => {
                let mut b = s.borrow_mut();
                let mut used = vec![false; tensors.len()];
                for (i, layer) in b.layers.iter_mut().enumerate() {
                    let prefix = format!("{}.", i);
                    let mut sub: Vec<(String, Tensor)> = Vec::new();
                    for (j, (k, t)) in tensors.iter().enumerate() {
                        if let Some(rest) = k.strip_prefix(&prefix) {
                            sub.push((rest.to_string(), t.clone()));
                            used[j] = true;
                        }
                    }
                    layer.load_buffers(&sub)?;
                }
                if let Some((_, (k, _))) = tensors
                    .iter()
                    .enumerate()
                    .find(|(j, _)| !used[*j])
                {
                    return Err(nyx_nn::NnError::Invalid(format!(
                        "unexpected tensor '{}' in state dict",
                        k
                    )));
                }
                Ok(())
            }
            _ => {
                if let Some((k, _)) = tensors.first() {
                    return Err(nyx_nn::NnError::Invalid(format!(
                        "unexpected tensor '{}' in state dict",
                        k
                    )));
                }
                Ok(())
            }
        }
    }

    fn set_training(&mut self, training: bool) {
        match self {
            Layer::Dropout(d) => d.borrow_mut().set_training(training),
            Layer::BatchNorm1d(l) => l.borrow_mut().set_training(training),
            Layer::Mha(a) => a.borrow_mut().set_training(training),
            Layer::TransformerBlock(b) => b.borrow_mut().set_training(training),
            Layer::Sequential(s) => {
                let mut b = s.borrow_mut();
                b.training = training;
                for layer in &mut b.layers {
                    layer.set_training(training);
                }
            }
            _ => {}
        }
    }

    fn training(&self) -> bool {
        match self {
            Layer::Dropout(d) => d.borrow().training(),
            Layer::BatchNorm1d(l) => l.borrow().training(),
            Layer::Mha(a) => a.borrow().is_training(),
            Layer::TransformerBlock(b) => b.borrow().is_training(),
            Layer::Sequential(s) => s.borrow().training,
            _ => true,
        }
    }
}

pub(crate) fn wrap_layer(layer: Layer) -> Value {
    let (key, name) = layer.kind();
    new_native(key, name, "nyx_ai.nn", Rc::new(layer))
}

pub(crate) fn layer_of(v: &Value) -> Option<Layer> {
    native_rc::<Layer>(v).map(|rc| (*rc).clone())
}

pub(crate) fn fmt_layer(layer: &Layer) -> String {
    match layer {
        Layer::Linear(l) => {
            let l = l.borrow();
            format!(
                "Linear(in_features={}, out_features={}, bias={})",
                l.in_features,
                l.out_features,
                l.bias.is_some()
            )
        }
        Layer::Embedding(l) => {
            let l = l.borrow();
            format!("Embedding({}, {})", l.vocab_size, l.dim)
        }
        Layer::LayerNorm(l) => {
            let l = l.borrow();
            format!("LayerNorm({:?}, eps={})", l.normalized_shape, l.eps)
        }
        Layer::RmsNorm(l) => {
            let l = l.borrow();
            format!("RmsNorm({:?}, eps={})", l.normalized_shape, l.eps)
        }
        Layer::BatchNorm1d(l) => {
            let l = l.borrow();
            format!(
                "BatchNorm1d({}, eps={}, momentum={}, training={})",
                l.num_features,
                l.eps,
                l.momentum,
                l.training()
            )
        }
        Layer::ReLU => "ReLU()".to_string(),
        Layer::Sigmoid => "Sigmoid()".to_string(),
        Layer::Tanh => "Tanh()".to_string(),
        Layer::Silu => "SiLU()".to_string(),
        Layer::Gelu(g) => format!("GELU(approximate_tanh={})", g.approximate_tanh),
        Layer::Softmax(s) => format!("Softmax(axis={})", s.axis),
        Layer::Dropout(d) => {
            let d = d.borrow();
            format!("Dropout(p={}, training={})", d.p, d.training())
        }
        Layer::Flatten => "Flatten()".to_string(),
        Layer::Conv2d(c) => {
            let c = c.borrow();
            format!(
                "Conv2d({}, {}, kernel={:?}, stride={:?}, padding={:?}, dilation={:?}, groups={})",
                c.in_channels, c.out_channels, c.kernel, c.stride, c.padding, c.dilation, c.groups
            )
        }
        Layer::Pool2d(p) => format!(
            "{}(kernel={:?}, stride={:?}, padding={:?})",
            if p.is_max { "MaxPool2d" } else { "AvgPool2d" },
            p.kernel,
            p.stride,
            p.padding
        ),
        Layer::Rnn(r) => {
            let r = r.borrow();
            format!("RNN({}, {})", r.input_size, r.hidden_size)
        }
        Layer::Lstm(l) => {
            let l = l.borrow();
            format!("LSTM({}, {})", l.input_size, l.hidden_size)
        }
        Layer::Mha(a) => {
            let a = a.borrow();
            format!(
                "{}(hidden_size={}, n_heads={}, n_kv_heads={}, causal={}, dropout={})",
                if a.n_kv_heads == a.n_heads {
                    "MultiHeadAttention"
                } else {
                    "GQA"
                },
                a.n_heads * a.head_dim,
                a.n_heads,
                a.n_kv_heads,
                a.causal,
                a.dropout_p
            )
        }
        Layer::TransformerBlock(b) => {
            let b = b.borrow();
            format!(
                "TransformerBlock(hidden_size={}, n_heads={}, n_kv_heads={}, training={})",
                b.attn.n_heads * b.attn.head_dim,
                b.attn.n_heads,
                b.attn.n_kv_heads,
                b.is_training()
            )
        }
        Layer::Sequential(s) => {
            let b = s.borrow();
            let parts: Vec<String> = b.layers.iter().map(fmt_layer).collect();
            if b.forward_fn.is_some() {
                format!(
                    "Model(name={:?}, layers=[{}])",
                    b.model_name.as_deref().unwrap_or("model"),
                    parts.join(", ")
                )
            } else {
                format!("Sequential({})", parts.join(", "))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Parameter wrapper
// ---------------------------------------------------------------------------

pub struct ParamObj {
    pub param: RefCell<Parameter>,
}

fn wrap_param(p: Parameter) -> Value {
    new_native(
        "nn.Parameter",
        "Parameter",
        "nyx_ai.nn",
        Rc::new(ParamObj {
            param: RefCell::new(p),
        }),
    )
}

fn param_of(v: &Value) -> Option<Parameter> {
    native_rc::<ParamObj>(v).map(|rc| rc.param.borrow().clone())
}

fn param_repr(p: &Parameter) -> String {
    format!(
        "Parameter(name='{}', shape={:?}, dtype={}, requires_grad={})",
        p.name,
        p.var.shape(),
        p.var.dtype().name(),
        p.var.requires_grad()
    )
}

fn has_native<T: 'static>(v: &Value) -> bool {
    native_rc::<T>(v).is_some()
}

fn is_tensor_like(v: &Value) -> bool {
    native_rc::<Tensor>(v).is_some() || native_rc::<Var>(v).is_some()
}

fn seq_items(v: &Value) -> Option<Vec<Value>> {
    match v {
        Value::List(items) => Some(items.borrow().clone()),
        Value::Tuple(items) => Some(items.as_ref().clone()),
        _ => None,
    }
}

/// Convert any tensor-like value to a `Tensor` (plain lists become tensors).
fn tensor_arg(v: &Value, what: &str) -> Result<Tensor, NyxError> {
    tensor::as_tensor(v).map_or_else(
        || {
            tensor::value_to_tensor(v, None).map_err(|_| {
                NyxError::type_error(format!(
                    "{} must be a Tensor, Var or nested list, got '{}'",
                    what,
                    v.type_name()
                ))
            })
        },
        Ok,
    )
}

/// Convert any tensor-like value to a `Var` (plain tensors become leaves).
fn var_arg(v: &Value, what: &str) -> Result<Var, NyxError> {
    match tensor::as_var(v) {
        Some(x) => Ok(x),
        None => Ok(Var::leaf(tensor::value_to_tensor(v, None).map_err(
            |_| {
                NyxError::type_error(format!(
                    "{} must be a Tensor, Var or nested list, got '{}'",
                    what,
                    v.type_name()
                ))
            },
        )?)),
    }
}

/// Collect `Parameter`s from a list of `Parameter`/`Var`/module objects, or a
/// single module/model/parameter.
fn collect_params(v: &Value) -> Result<Vec<Parameter>, NyxError> {
    if let Some(p) = param_of(v) {
        return Ok(vec![p]);
    }
    if let Some(layer) = layer_of(v) {
        return Ok(layer.parameters());
    }
    if let Some(m) = native_rc::<ModelObj>(v) {
        return Ok(m.model.borrow().parameters());
    }
    if let Some(trainer) = native_rc::<TrainerObj>(v) {
        return Ok(trainer.trainer.borrow().optimizer.params.clone());
    }
    if let Some(items) = seq_items(v) {
        let mut out: Vec<Parameter> = Vec::new();
        for (i, item) in items.iter().enumerate() {
            if let Some(p) = param_of(item) {
                out.push(p);
            } else if let Some(layer) = layer_of(item) {
                out.extend(layer.parameters());
            } else if let Some(var) = tensor::as_var(item) {
                out.push(Parameter::new(format!("param_{}", i), var));
            } else if let Some(m) = native_rc::<ModelObj>(item) {
                out.extend(m.model.borrow().parameters());
            } else {
                return Err(NyxError::type_error(format!(
                    "parameters list item {} must be a Parameter, Var or layer, got '{}'",
                    i,
                    item.type_name()
                )));
            }
        }
        return Ok(out);
    }
    Err(NyxError::type_error(format!(
        "expected a Parameter, layer, model or list of them, got '{}'",
        v.type_name()
    )))
}

fn pair_arg(v: &Value, what: &str) -> Result<(usize, usize), NyxError> {
    match v {
        Value::Int(n) if *n >= 0 => Ok((*n as usize, *n as usize)),
        Value::List(_) | Value::Tuple(_) => {
            let items = seq_items(v).unwrap_or_default();
            if items.len() == 1 {
                let n = as_usize(&items[0], what)?;
                Ok((n, n))
            } else if items.len() == 2 {
                Ok((as_usize(&items[0], what)?, as_usize(&items[1], what)?))
            } else {
                Err(NyxError::value_error(format!(
                    "{} must be an int or a (h, w) pair",
                    what
                )))
            }
        }
        other => Err(NyxError::type_error(format!(
            "{} must be an int or a pair, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

fn opt_pair(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
    default: (usize, usize),
) -> Result<(usize, usize), NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        Some(v) if !matches!(v, Value::None) => pair_arg(v, name),
        _ => Ok(default),
    }
}

fn seed_arg(args: &[Value], kwargs: &[(String, Value)], idx: usize) -> Result<u64, NyxError> {
    match opt_arg(args, kwargs, idx, "seed") {
        Some(v) if !matches!(v, Value::None) => Ok(as_usize(v, "seed")? as u64),
        _ => Ok(next_seed()),
    }
}

fn shape_list(shape: &[usize]) -> Value {
    Value::list(shape.iter().map(|&d| Value::Int(d as i64)).collect())
}

// ---------------------------------------------------------------------------
// Layer construction
// ---------------------------------------------------------------------------

pub(crate) fn construct_layer(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let opt_train = |args: &[Value],
                     kwargs: &[(String, Value)],
                     idx: usize,
                     name: &str,
                     default: bool|
     -> Result<bool, NyxError> {
        match opt_arg(args, kwargs, idx, name) {
            Some(v) if !matches!(v, Value::None) => as_bool(v, name),
            _ => Ok(default),
        }
    };
    match key {
        "nn.Linear" => {
            let in_f = as_usize(
                req_arg(args, kwargs, 0, "in_features", "Linear")?,
                "in_features",
            )?;
            let out_f = as_usize(
                req_arg(args, kwargs, 1, "out_features", "Linear")?,
                "out_features",
            )?;
            let bias = opt_train(args, kwargs, 2, "bias", true)?;
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let seed = seed_arg(args, kwargs, 3)?;
            let mut l = L::Linear::new(in_f, out_f, bias, dtype, seed).map_err(nerr)?;
            if let Some(n) = kwarg(kwargs, "name") {
                if !matches!(n, Value::None) {
                    l = l.with_name(as_string(n, "name")?);
                }
            }
            Ok(wrap_layer(Layer::Linear(Rc::new(RefCell::new(l)))))
        }
        "nn.Embedding" => {
            let vocab = as_usize(
                req_arg(args, kwargs, 0, "vocab_size", "Embedding")?,
                "vocab_size",
            )?;
            let dim = as_usize(req_arg(args, kwargs, 1, "dim", "Embedding")?, "dim")?;
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let seed = seed_arg(args, kwargs, 2)?;
            let mut l = L::Embedding::new(vocab, dim, dtype, seed).map_err(nerr)?;
            if let Some(v) = kwarg(kwargs, "padding_idx") {
                if !matches!(v, Value::None) {
                    let pi = as_usize(v, "padding_idx")?;
                    if pi >= vocab {
                        return Err(NyxError::value_error(format!(
                            "padding_idx {} out of range for vocabulary size {}",
                            pi, vocab
                        )));
                    }
                    l.padding_idx = Some(pi);
                }
            }
            if let Some(n) = kwarg(kwargs, "name") {
                if !matches!(n, Value::None) {
                    l = l.with_name(as_string(n, "name")?);
                }
            }
            Ok(wrap_layer(Layer::Embedding(Rc::new(RefCell::new(l)))))
        }
        "nn.LayerNorm" | "nn.RmsNorm" => {
            let ns = as_shape(
                req_arg(
                    args,
                    kwargs,
                    0,
                    "normalized_shape",
                    if key == "nn.LayerNorm" {
                        "LayerNorm"
                    } else {
                        "RmsNorm"
                    },
                )?,
                "normalized_shape",
            )?;
            let eps = match opt_arg(args, kwargs, 1, "eps") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "eps")?,
                _ => 1e-5,
            };
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let name = match kwarg(kwargs, "name") {
                Some(v) if !matches!(v, Value::None) => Some(as_string(v, "name")?),
                _ => None,
            };
            if key == "nn.LayerNorm" {
                let mut l = L::LayerNorm::new(&ns, eps, dtype).map_err(nerr)?;
                if let Some(n) = name {
                    l = l.with_name(n);
                }
                Ok(wrap_layer(Layer::LayerNorm(Rc::new(RefCell::new(l)))))
            } else {
                let mut l = L::RmsNorm::new(&ns, eps, dtype).map_err(nerr)?;
                if let Some(n) = name {
                    l = l.with_name(n);
                }
                Ok(wrap_layer(Layer::RmsNorm(Rc::new(RefCell::new(l)))))
            }
        }
        "nn.BatchNorm1d" => {
            let num_features = as_usize(
                req_arg(args, kwargs, 0, "num_features", "BatchNorm1d")?,
                "num_features",
            )?;
            let eps = match opt_arg(args, kwargs, 1, "eps") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "eps")?,
                _ => 1e-5,
            };
            let momentum = match opt_arg(args, kwargs, 2, "momentum") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "momentum")?,
                _ => 0.1,
            };
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let name = match kwarg(kwargs, "name") {
                Some(v) if !matches!(v, Value::None) => Some(as_string(v, "name")?),
                _ => None,
            };
            let mut l = L::BatchNorm1d::new(num_features, eps, momentum, dtype).map_err(nerr)?;
            if let Some(n) = name {
                l = l.with_name(n);
            }
            Ok(wrap_layer(Layer::BatchNorm1d(Rc::new(RefCell::new(l)))))
        }
        "nn.ReLU" => Ok(wrap_layer(Layer::ReLU)),
        "nn.Sigmoid" => Ok(wrap_layer(Layer::Sigmoid)),
        "nn.Tanh" => Ok(wrap_layer(Layer::Tanh)),
        "nn.SiLU" => Ok(wrap_layer(Layer::Silu)),
        "nn.GELU" => {
            let approximate_tanh = match opt_arg(args, kwargs, 0, "approximate") {
                None | Some(Value::None) => false,
                Some(Value::Bool(b)) => *b,
                Some(Value::Str(s)) => match &**s {
                    "tanh" => true,
                    "none" => false,
                    other => {
                        return Err(NyxError::value_error(format!(
                            "GELU approximate must be 'none' or 'tanh', got '{}'",
                            other
                        )))
                    }
                },
                Some(v) => as_bool(v, "approximate")?,
            };
            Ok(wrap_layer(Layer::Gelu(L::Gelu { approximate_tanh })))
        }
        "nn.Softmax" => {
            let axis = match opt_arg(args, kwargs, 0, "dim") {
                Some(v) if !matches!(v, Value::None) => as_isize(v, "dim")?,
                _ => -1,
            };
            Ok(wrap_layer(Layer::Softmax(L::Softmax { axis })))
        }
        "nn.Dropout" => {
            let p = match opt_arg(args, kwargs, 0, "p") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "p")?,
                _ => 0.5,
            };
            let seed = match kwarg(kwargs, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => next_seed(),
            };
            let mut d = L::Dropout::new(p, seed).map_err(nerr)?;
            let training = match kwarg(kwargs, "training") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "training")?,
                _ => true,
            };
            d.set_training(training);
            Ok(wrap_layer(Layer::Dropout(Rc::new(RefCell::new(d)))))
        }
        "nn.Flatten" => Ok(wrap_layer(Layer::Flatten)),
        "nn.Conv2d" => {
            let in_ch = as_usize(
                req_arg(args, kwargs, 0, "in_channels", "Conv2d")?,
                "in_channels",
            )?;
            let out_ch = as_usize(
                req_arg(args, kwargs, 1, "out_channels", "Conv2d")?,
                "out_channels",
            )?;
            let kernel = pair_arg(
                req_arg(args, kwargs, 2, "kernel_size", "Conv2d")?,
                "kernel_size",
            )?;
            let stride = opt_pair(args, kwargs, 3, "stride", (1, 1))?;
            let padding = opt_pair(args, kwargs, 4, "padding", (0, 0))?;
            let dilation = opt_pair(args, kwargs, 5, "dilation", (1, 1))?;
            let groups = match opt_arg(args, kwargs, 6, "groups") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "groups")?,
                _ => 1,
            };
            let bias = opt_train(args, kwargs, 7, "bias", true)?;
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let seed = match kwarg(kwargs, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => next_seed(),
            };
            let mut c = L::Conv2d::new(
                in_ch, out_ch, kernel, stride, padding, dilation, groups, bias, dtype, seed,
            )
            .map_err(nerr)?;
            if let Some(n) = kwarg(kwargs, "name") {
                if !matches!(n, Value::None) {
                    c = c.with_name(as_string(n, "name")?);
                }
            }
            Ok(wrap_layer(Layer::Conv2d(Rc::new(RefCell::new(c)))))
        }
        "nn.MaxPool2d" | "nn.AvgPool2d" | "nn.Pool2d" => {
            let kernel = pair_arg(
                req_arg(args, kwargs, 0, "kernel_size", "Pool2d")?,
                "kernel_size",
            )?;
            let stride = opt_pair(args, kwargs, 1, "stride", kernel)?;
            let padding = opt_pair(args, kwargs, 2, "padding", (0, 0))?;
            let is_max = if key == "nn.MaxPool2d" {
                true
            } else if key == "nn.AvgPool2d" {
                false
            } else {
                match kwarg(kwargs, "mode") {
                    Some(Value::Str(s)) => match &**s {
                        "max" => true,
                        "avg" | "average" => false,
                        other => {
                            return Err(NyxError::value_error(format!(
                                "Pool2d mode must be 'max' or 'avg', got '{}'",
                                other
                            )))
                        }
                    },
                    Some(v) => as_bool(v, "mode")?,
                    None => true,
                }
            };
            let p = if is_max {
                L::Pool2d::max(kernel, stride, padding)
            } else {
                L::Pool2d::avg(kernel, stride, padding)
            };
            Ok(wrap_layer(Layer::Pool2d(p)))
        }
        "nn.RNN" | "nn.LSTM" => {
            let input_size =
                as_usize(req_arg(args, kwargs, 0, "input_size", "RNN")?, "input_size")?;
            let hidden_size = as_usize(
                req_arg(args, kwargs, 1, "hidden_size", "RNN")?,
                "hidden_size",
            )?;
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let seed = seed_arg(args, kwargs, 2)?;
            let name = match kwarg(kwargs, "name") {
                Some(v) if !matches!(v, Value::None) => Some(as_string(v, "name")?),
                _ => None,
            };
            if key == "nn.RNN" {
                let mut r = L::Rnn::new(input_size, hidden_size, dtype, seed).map_err(nerr)?;
                if let Some(n) = name {
                    r = r.with_name(n);
                }
                Ok(wrap_layer(Layer::Rnn(Rc::new(RefCell::new(r)))))
            } else {
                let mut l = L::Lstm::new(input_size, hidden_size, dtype, seed).map_err(nerr)?;
                if let Some(n) = name {
                    l = l.with_name(n);
                }
                Ok(wrap_layer(Layer::Lstm(Rc::new(RefCell::new(l)))))
            }
        }
        "nn.Sequential" => {
            let mut layers: Vec<Layer> = Vec::new();
            if args.len() == 1 {
                if let Some(items) = seq_items(&args[0]) {
                    for item in items {
                        layers.push(layer_of(&item).ok_or_else(|| {
                            NyxError::type_error(format!(
                                "Sequential expects layer objects, got '{}'",
                                item.type_name()
                            ))
                        })?);
                    }
                } else {
                    layers.push(layer_of(&args[0]).ok_or_else(|| {
                        NyxError::type_error(format!(
                            "Sequential expects layer objects, got '{}'",
                            args[0].type_name()
                        ))
                    })?);
                }
            } else {
                for item in args {
                    layers.push(layer_of(item).ok_or_else(|| {
                        NyxError::type_error(format!(
                            "Sequential expects layer objects, got '{}'",
                            item.type_name()
                        ))
                    })?);
                }
            }
            Ok(wrap_layer(Layer::Sequential(Rc::new(RefCell::new(
                SeqObj {
                    layers,
                    training: true,
                    compile: None,
                    optimizer: None,
                    device: "cpu".to_string(),
                    forward_fn: None,
                    model_name: None,
                },
            )))))
        }
        "nn.Model" => {
            let mut layers: Vec<Layer> = Vec::new();
            if let Some(v) = opt_arg(args, kwargs, 0, "layers") {
                if !matches!(v, Value::None) {
                    if let Some(items) = seq_items(v) {
                        for item in items {
                            layers.push(layer_of(&item).ok_or_else(|| {
                                NyxError::type_error(format!(
                                    "Model(layers=...) expects layer objects, got '{}'",
                                    item.type_name()
                                ))
                            })?);
                        }
                    } else {
                        layers.push(layer_of(v).ok_or_else(|| {
                            NyxError::type_error(format!(
                                "Model(layers=...) expects layer objects, got '{}'",
                                v.type_name()
                            ))
                        })?);
                    }
                }
            }
            let fwd = match kwarg(kwargs, "forward") {
                Some(v) if !matches!(v, Value::None) => v.clone(),
                _ => {
                    return Err(NyxError::type_error(
                        "Model() missing required argument: 'forward' (a function taking the \
                         input tensor and returning the output tensor, e.g. \
                         ai.Model(layers=[...], forward=my_forward))",
                    ))
                }
            };
            let name = match kwarg(kwargs, "name") {
                Some(v) if !matches!(v, Value::None) => Some(as_string(v, "name")?),
                _ => None,
            };
            Ok(wrap_layer(Layer::Sequential(Rc::new(RefCell::new(
                SeqObj {
                    layers,
                    training: true,
                    compile: None,
                    optimizer: None,
                    device: "cpu".to_string(),
                    forward_fn: Some(fwd),
                    model_name: name,
                },
            )))))
        }
        "nn.MultiHeadAttention" | "nn.GQA" => {
            let is_gqa = key == "nn.GQA";
            let lname = if is_gqa { "GQA" } else { "MultiHeadAttention" };
            let hidden_v = opt_arg(args, kwargs, 0, "hidden_size")
                .or_else(|| kwarg(kwargs, "embed_dim"))
                .or_else(|| kwarg(kwargs, "d_model"));
            let hidden = match hidden_v {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "hidden_size")?,
                _ => {
                    return Err(NyxError::type_error(format!(
                        "{}() missing required argument: 'hidden_size'",
                        lname
                    )))
                }
            };
            let heads_v = opt_arg(args, kwargs, 1, "n_heads").or_else(|| kwarg(kwargs, "num_heads"));
            let n_heads = match heads_v {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "n_heads")?,
                _ => {
                    return Err(NyxError::type_error(format!(
                        "{}() missing required argument: 'n_heads'",
                        lname
                    )))
                }
            };
            let kv_v = opt_arg(args, kwargs, 2, "n_kv_heads")
                .or_else(|| kwarg(kwargs, "num_kv_heads"));
            let n_kv_heads = match kv_v {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "n_kv_heads")?,
                _ => {
                    if is_gqa {
                        (n_heads / 2).max(1)
                    } else {
                        n_heads
                    }
                }
            };
            let causal = match kwarg(kwargs, "causal") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "causal")?,
                _ => true,
            };
            let bias = match kwarg(kwargs, "bias") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "bias")?,
                _ => true,
            };
            let dropout = match kwarg(kwargs, "dropout") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "dropout")?,
                _ => 0.0,
            };
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let seed = match kwarg(kwargs, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => next_seed(),
            };
            let attn = MultiHeadAttention::new(
                hidden, n_heads, n_kv_heads, causal, bias, dropout, dtype, seed,
            )
            .map_err(nerr)?;
            Ok(wrap_layer(Layer::Mha(Rc::new(RefCell::new(attn)))))
        }
        "nn.TransformerBlock" => {
            let hidden = match opt_arg(args, kwargs, 0, "hidden_size")
                .or_else(|| kwarg(kwargs, "embed_dim"))
                .or_else(|| kwarg(kwargs, "d_model"))
            {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "hidden_size")?,
                _ => {
                    return Err(NyxError::type_error(
                        "TransformerBlock() missing required argument: 'hidden_size'",
                    ))
                }
            };
            let n_heads = match opt_arg(args, kwargs, 1, "n_heads")
                .or_else(|| kwarg(kwargs, "num_heads"))
            {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "n_heads")?,
                _ => {
                    return Err(NyxError::type_error(
                        "TransformerBlock() missing required argument: 'n_heads'",
                    ))
                }
            };
            let n_kv_heads = match opt_arg(args, kwargs, 2, "n_kv_heads")
                .or_else(|| kwarg(kwargs, "num_kv_heads"))
            {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "n_kv_heads")?,
                _ => n_heads,
            };
            let intermediate = match kwarg(kwargs, "intermediate_size")
                .or_else(|| kwarg(kwargs, "d_ff"))
            {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "intermediate_size")?,
                _ => hidden * 4,
            };
            let activation = match kwarg(kwargs, "activation") {
                Some(v) if !matches!(v, Value::None) => as_string(v, "activation")?,
                _ => "gelu".to_string(),
            };
            let rms_norm = match kwarg(kwargs, "rms_norm") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "rms_norm")?,
                _ => false,
            };
            let eps = match kwarg(kwargs, "eps") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "eps")?,
                _ => 1e-5,
            };
            let dropout = match kwarg(kwargs, "dropout") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "dropout")?,
                _ => 0.0,
            };
            let bias = match kwarg(kwargs, "bias") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "bias")?,
                _ => true,
            };
            let dtype = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let seed = match kwarg(kwargs, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => next_seed(),
            };
            let mut cfg = ModelConfig::tiny(32);
            cfg.hidden_size = hidden;
            cfg.intermediate_size = intermediate;
            cfg.num_layers = 1;
            cfg.num_heads = n_heads;
            cfg.num_kv_heads = n_kv_heads;
            cfg.use_rope = false;
            cfg.tie_embeddings = false;
            cfg.rms_norm = rms_norm;
            cfg.eps = eps;
            cfg.dropout = dropout;
            cfg.bias = bias;
            cfg.activation = activation;
            cfg.dtype = dtype;
            cfg.validate().map_err(nerr)?;
            let block = TransformerBlock::new(&cfg, 0, seed).map_err(nerr)?;
            Ok(wrap_layer(Layer::TransformerBlock(Rc::new(RefCell::new(block)))))
        }
        "nn.Parameter" => {
            let data = req_arg(args, kwargs, 0, "data", "Parameter")?;
            let dt = opt_dtype(kwarg(kwargs, "dtype"), {
                tensor::as_tensor(data)
                    .map(|t| t.dtype())
                    .unwrap_or(DType::F32)
            })?;
            let t = tensor::value_to_tensor(data, Some(dt))?;
            let req = match kwarg(kwargs, "requires_grad") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "requires_grad")?,
                _ => true,
            };
            let name = match opt_arg(args, kwargs, 1, "name") {
                Some(v) if !matches!(v, Value::None) => as_string(v, "name")?,
                _ => String::new(),
            };
            Ok(wrap_param(Parameter::new(name, Var::new(t, req))))
        }
        _ => Err(NyxError::type_error(format!(
            "cannot construct layer '{}'",
            key
        ))),
    }
}

// ---------------------------------------------------------------------------
// Layer attributes and methods
// ---------------------------------------------------------------------------

fn layer_attr(layer: &Layer, name: &str) -> Option<Result<Value, NyxError>> {
    if name == "kind" {
        return Some(Ok(Value::str(layer.kind().1)));
    }
    match layer {
        Layer::Linear(l) => {
            let l = l.borrow();
            match name {
                "in_features" => Some(Ok(Value::Int(l.in_features as i64))),
                "out_features" => Some(Ok(Value::Int(l.out_features as i64))),
                "weight" => Some(Ok(wrap_var(l.weight.clone()))),
                "bias" => Some(Ok(l
                    .bias
                    .as_ref()
                    .map(|b| wrap_var(b.clone()))
                    .unwrap_or(Value::None))),
                "name" => Some(Ok(Value::str(&l.name))),
                "has_lora" => Some(Ok(Value::Bool(l.lora.is_some()))),
                _ => None,
            }
        }
        Layer::Embedding(l) => {
            let l = l.borrow();
            match name {
                "vocab_size" => Some(Ok(Value::Int(l.vocab_size as i64))),
                "dim" => Some(Ok(Value::Int(l.dim as i64))),
                "weight" => Some(Ok(wrap_var(l.weight.clone()))),
                "padding_idx" => Some(Ok(match l.padding_idx {
                    Some(i) => Value::Int(i as i64),
                    None => Value::None,
                })),
                _ => None,
            }
        }
        Layer::LayerNorm(l) => {
            let l = l.borrow();
            match name {
                "normalized_shape" => Some(Ok(shape_list(&l.normalized_shape))),
                "eps" => Some(Ok(Value::Float(l.eps))),
                "weight" => Some(Ok(wrap_var(l.weight.clone()))),
                "bias" => Some(Ok(wrap_var(l.bias.clone()))),
                _ => None,
            }
        }
        Layer::BatchNorm1d(l) => {
            let l = l.borrow();
            match name {
                "num_features" => Some(Ok(Value::Int(l.num_features as i64))),
                "eps" => Some(Ok(Value::Float(l.eps))),
                "momentum" => Some(Ok(Value::Float(l.momentum))),
                "weight" => Some(Ok(wrap_var(l.weight.clone()))),
                "bias" => Some(Ok(wrap_var(l.bias.clone()))),
                "running_mean" => Some(Ok(wrap_tensor(l.running_mean()))),
                "running_var" => Some(Ok(wrap_tensor(l.running_var()))),
                "training" => Some(Ok(Value::Bool(l.training()))),
                _ => None,
            }
        }
        Layer::RmsNorm(l) => {
            let l = l.borrow();
            match name {
                "normalized_shape" => Some(Ok(shape_list(&l.normalized_shape))),
                "eps" => Some(Ok(Value::Float(l.eps))),
                "weight" => Some(Ok(wrap_var(l.weight.clone()))),
                _ => None,
            }
        }
        Layer::Gelu(g) => match name {
            "approximate_tanh" => Some(Ok(Value::Bool(g.approximate_tanh))),
            _ => None,
        },
        Layer::Softmax(s) => match name {
            "axis" => Some(Ok(Value::Int(s.axis as i64))),
            _ => None,
        },
        Layer::Dropout(d) => {
            let d = d.borrow();
            match name {
                "p" => Some(Ok(Value::Float(d.p))),
                "training" => Some(Ok(Value::Bool(d.training()))),
                _ => None,
            }
        }
        Layer::Conv2d(c) => {
            let c = c.borrow();
            match name {
                "in_channels" => Some(Ok(Value::Int(c.in_channels as i64))),
                "out_channels" => Some(Ok(Value::Int(c.out_channels as i64))),
                "weight" => Some(Ok(wrap_var(c.weight.clone()))),
                "bias" => Some(Ok(c
                    .bias
                    .as_ref()
                    .map(|b| wrap_var(b.clone()))
                    .unwrap_or(Value::None))),
                "kernel" => Some(Ok(Value::tuple(vec![
                    Value::Int(c.kernel.0 as i64),
                    Value::Int(c.kernel.1 as i64),
                ]))),
                "stride" => Some(Ok(Value::tuple(vec![
                    Value::Int(c.stride.0 as i64),
                    Value::Int(c.stride.1 as i64),
                ]))),
                "padding" => Some(Ok(Value::tuple(vec![
                    Value::Int(c.padding.0 as i64),
                    Value::Int(c.padding.1 as i64),
                ]))),
                "dilation" => Some(Ok(Value::tuple(vec![
                    Value::Int(c.dilation.0 as i64),
                    Value::Int(c.dilation.1 as i64),
                ]))),
                "groups" => Some(Ok(Value::Int(c.groups as i64))),
                _ => None,
            }
        }
        Layer::Pool2d(p) => match name {
            "kernel" => Some(Ok(Value::tuple(vec![
                Value::Int(p.kernel.0 as i64),
                Value::Int(p.kernel.1 as i64),
            ]))),
            "stride" => Some(Ok(Value::tuple(vec![
                Value::Int(p.stride.0 as i64),
                Value::Int(p.stride.1 as i64),
            ]))),
            "padding" => Some(Ok(Value::tuple(vec![
                Value::Int(p.padding.0 as i64),
                Value::Int(p.padding.1 as i64),
            ]))),
            "is_max" => Some(Ok(Value::Bool(p.is_max))),
            _ => None,
        },
        Layer::Rnn(r) => {
            let r = r.borrow();
            match name {
                "input_size" => Some(Ok(Value::Int(r.input_size as i64))),
                "hidden_size" => Some(Ok(Value::Int(r.hidden_size as i64))),
                _ => None,
            }
        }
        Layer::Lstm(l) => {
            let l = l.borrow();
            match name {
                "input_size" => Some(Ok(Value::Int(l.input_size as i64))),
                "hidden_size" => Some(Ok(Value::Int(l.hidden_size as i64))),
                _ => None,
            }
        }
        Layer::Sequential(s) => {
            let b = s.borrow();
            match name {
                "training" => Some(Ok(Value::Bool(b.training))),
                "compiled" => Some(Ok(Value::Bool(b.compile.is_some()))),
                "device" => Some(Ok(Value::str(&b.device))),
                "layers" => Some(Ok(Value::list(
                    b.layers.iter().cloned().map(wrap_layer).collect(),
                ))),
                _ => None,
            }
        }
        _ => None,
    }
}

const LAYER_METHODS: &[&str] = &[
    "__repr__",
    "__str__",
    "__call__",
    "__len__",
    "__getitem__",
    "forward",
    "parameters",
    "named_parameters",
    "state_dict",
    "load_state_dict",
    "set_training",
    "train",
    "eval",
    "num_parameters",
    "add",
    "push",
    "append",
    "attach_lora",
    "merge_lora",
    "effective_weight",
    "set_requires_grad",
    "forward_ids",
    "norm",
    "conv",
    "pool",
    "run",
    "zero_grad",
    "compile",
    "fit",
    "evaluate",
    "predict",
    "predict_proba",
    "predict_classes",
    "summary",
    "save",
    "to",
    "count_params",
];

fn layer_method(
    interp: &mut Interp,
    name: &str,
    layer: &Layer,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let arg = |i: usize, what: &str| -> Result<&Value, NyxError> {
        args.get(i).ok_or_else(|| {
            NyxError::type_error(format!("{}() missing required argument: '{}'", what, what))
        })
    };
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&fmt_layer(layer))),
        "kind" => Ok(Value::str(layer.kind().1)),
        "__len__" => match layer {
            Layer::Sequential(s) => Ok(Value::Int(s.borrow().layers.len() as i64)),
            _ => Err(NyxError::type_error("object has no len()")),
        },
        "__getitem__" => match layer {
            Layer::Sequential(s) => {
                let items = &s.borrow().layers;
                let raw = as_i64(arg(1, "__getitem__")?, "index")?;
                let n = items.len() as i64;
                let ix = if raw < 0 { raw + n } else { raw };
                if ix < 0 || ix >= n {
                    return Err(NyxError::new("IndexError", "Sequential index out of range"));
                }
                Ok(wrap_layer(items[ix as usize].clone()))
            }
            _ => Err(NyxError::type_error("object is not subscriptable")),
        },
        "forward" | "__call__" | "run" => {
            let x = var_arg(arg(1, name)?, "input")?;
            if let Layer::Sequential(s) = layer {
                let fwd = s.borrow().forward_fn.clone();
                if let Some(f) = fwd {
                    let out = interp.call_value(&f, vec![wrap_var(x)], Vec::new())?;
                    return match tensor::as_var(&out) {
                        Some(v) => Ok(wrap_var(v)),
                        None => Err(NyxError::type_error(format!(
                            "custom model forward must return a Tensor or Var, got '{}'",
                            out.type_name()
                        ))),
                    };
                }
            }
            layer.forward(&x).map(wrap_var).map_err(nerr)
        }
        "norm" => {
            let x = var_arg(arg(1, "norm")?, "input")?;
            match layer {
                Layer::LayerNorm(l) => l.borrow().norm(&x).map(wrap_var).map_err(nerr),
                Layer::RmsNorm(l) => l.borrow().norm(&x).map(wrap_var).map_err(nerr),
                _ => Err(NyxError::type_error(
                    "norm() is only defined on normalization layers",
                )),
            }
        }
        "conv" => {
            let x = var_arg(arg(1, "conv")?, "input")?;
            match layer {
                Layer::Conv2d(c) => c.borrow().conv(&x).map(wrap_var).map_err(nerr),
                _ => Err(NyxError::type_error("conv() is only defined on Conv2d")),
            }
        }
        "pool" => {
            let x = var_arg(arg(1, "pool")?, "input")?;
            match layer {
                Layer::Pool2d(p) => p.pool(&x).map(wrap_var).map_err(nerr),
                _ => Err(NyxError::type_error(
                    "pool() is only defined on pooling layers",
                )),
            }
        }
        "forward_ids" => {
            let ids = tensor::value_to_ids(arg(1, "forward_ids")?)?;
            match layer {
                Layer::Embedding(e) => e.borrow().forward_ids(&ids).map(wrap_var).map_err(nerr),
                _ => Err(NyxError::type_error(
                    "forward_ids() is only defined on Embedding",
                )),
            }
        }
        "parameters" => Ok(Value::list(
            layer.parameters().into_iter().map(wrap_param).collect(),
        )),
        "named_parameters" => {
            let mut d = crate::value::Dict::new();
            for p in layer.parameters() {
                d.insert(Value::str(&p.name), wrap_var(p.var.clone()));
            }
            Ok(Value::Dict(Rc::new(RefCell::new(d))))
        }
        "state_dict" => Ok(tensors_to_dict(layer.state_dict())),
        "load_state_dict" => {
            let tensors = tensors_from_dict(arg(1, "load_state_dict")?)?;
            let mut l = layer.clone();
            l.load_state_dict(&tensors).map_err(nerr)?;
            Ok(Value::None)
        }
        "set_training" | "train" | "eval" => {
            let flag = if name == "eval" {
                false
            } else if name == "train" {
                match args.get(1) {
                    Some(v) if !matches!(v, Value::None) => as_bool(v, "mode")?,
                    _ => true,
                }
            } else {
                as_bool(arg(1, "set_training")?, "training")?
            };
            let mut l = layer.clone();
            l.set_training(flag);
            Ok(args.first().cloned().unwrap_or(Value::None))
        }
        "num_parameters" => {
            let total: usize = layer.parameters().iter().map(|p| p.numel()).sum();
            Ok(Value::Int(total as i64))
        }
        "zero_grad" => {
            for p in layer.parameters() {
                p.zero_grad();
            }
            Ok(Value::None)
        }
        "add" | "push" | "append" => match layer {
            Layer::Sequential(s) => {
                let child = layer_of(arg(1, name)?).ok_or_else(|| {
                    NyxError::type_error(format!("{}() expects a layer object", name))
                })?;
                s.borrow_mut().layers.push(child);
                Ok(args.first().cloned().unwrap_or(Value::None))
            }
            _ => Err(NyxError::type_error("add() is only defined on Sequential")),
        },
        "attach_lora" => match layer {
            Layer::Linear(l) => {
                let rank = as_usize(arg(1, "attach_lora")?, "rank")?;
                let alpha = match opt_arg(args, kwargs, 2, "alpha") {
                    Some(v) if !matches!(v, Value::None) => as_f64(v, "alpha")?,
                    _ => 1.0,
                };
                let seed = match opt_arg(args, kwargs, 3, "seed") {
                    Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                    _ => next_seed(),
                };
                l.borrow_mut()
                    .attach_lora(rank, alpha, seed)
                    .map_err(nerr)?;
                Ok(Value::None)
            }
            _ => Err(NyxError::type_error(
                "attach_lora() is only defined on Linear",
            )),
        },
        "merge_lora" => match layer {
            Layer::Linear(l) => {
                l.borrow_mut().merge_lora().map_err(nerr)?;
                Ok(Value::None)
            }
            _ => Err(NyxError::type_error(
                "merge_lora() is only defined on Linear",
            )),
        },
        "effective_weight" => match layer {
            Layer::Linear(l) => l.borrow().effective_weight().map(wrap_var).map_err(nerr),
            _ => Err(NyxError::type_error(
                "effective_weight() is only defined on Linear",
            )),
        },
        "set_requires_grad" => match layer {
            Layer::Linear(l) => {
                let flag = as_bool(arg(1, "set_requires_grad")?, "requires_grad")?;
                l.borrow().set_requires_grad(flag).map_err(nerr)?;
                Ok(Value::None)
            }
            _ => {
                let flag = as_bool(arg(1, "set_requires_grad")?, "requires_grad")?;
                for p in layer.parameters() {
                    p.var.set_requires_grad(flag).map_err(aerr)?;
                }
                Ok(Value::None)
            }
        },
        other
            if matches!(
                other,
                "compile"
                    | "fit"
                    | "evaluate"
                    | "predict"
                    | "predict_proba"
                    | "predict_classes"
                    | "summary"
                    | "save"
                    | "to"
                    | "count_params"
            ) =>
        {
            super::nyxo::train::layer_training_method(interp, other, layer, args, kwargs)
        }
        other => Err(NyxError::attribute_error(format!(
            "layer has no method '{}'",
            other
        ))),
    }
}

/// Convert a `dict` of name -> Tensor into the `(name, Tensor)` list used by
/// `state_dict` loaders.
fn tensors_from_dict(v: &Value) -> Result<Vec<(String, Tensor)>, NyxError> {
    match v {
        Value::Dict(d) => {
            let d = d.borrow();
            let mut out = Vec::with_capacity(d.entries.len());
            for (k, val) in d.entries.iter() {
                let key = match k {
                    Value::Str(s) => s.to_string(),
                    other => other.to_display(),
                };
                let t = tensor_arg(val, "state_dict value")?;
                out.push((key, t));
            }
            Ok(out)
        }
        other => Err(NyxError::type_error(format!(
            "expected a dict of tensors, got '{}'",
            other.type_name()
        ))),
    }
}

fn tensors_to_dict(pairs: Vec<(String, Tensor)>) -> Value {
    let mut d = crate::value::Dict::new();
    for (k, t) in pairs {
        d.insert(Value::str(&k), wrap_tensor(t));
    }
    Value::Dict(Rc::new(RefCell::new(d)))
}

// ---------------------------------------------------------------------------
// Model, optimizer, tokenizer, data, training and format payloads
// ---------------------------------------------------------------------------

pub struct ModelConfigObj {
    pub cfg: ModelConfig,
}

pub struct ModelObj {
    pub model: Rc<RefCell<CausalLM>>,
}

pub struct KvCacheObj {
    pub cache: RefCell<KvCache>,
}

pub struct OptimObj {
    pub inner: RefCell<Box<dyn Optimizer>>,
}

pub struct TokenizerObj {
    pub tok: RefCell<Tokenizer>,
}

pub struct DatasetObj {
    pub dataset: CausalLmDataset,
}

pub struct DataLoaderObj {
    pub loader: DataLoader,
}

pub struct GenConfigObj {
    pub cfg: GenerationConfig,
}

pub struct TrainConfigObj {
    pub cfg: TrainConfig,
}

pub struct TrainerObj {
    pub trainer: RefCell<Trainer>,
}

pub struct OnnxModelObj {
    pub model: RefCell<OnnxModel>,
}

pub struct OnnxNodeObj {
    pub node: RefCell<OnnxNode>,
}

pub struct GgufFileObj {
    pub gguf: RefCell<GgufFile>,
}

pub struct QuantConfigObj {
    pub cfg: QuantConfig,
}

pub struct QuantizedTensorObj {
    pub q: RefCell<QuantizedTensor>,
}

pub struct InferKvCacheObj {
    pub cache: RefCell<InferKvCache>,
}

pub struct InferenceEngineObj {
    pub engine: Rc<CausalLMEngine>,
}

fn wrap_quant_config(cfg: QuantConfig) -> Value {
    new_native(
        "nn.QuantConfig",
        "QuantConfig",
        "nyx_ai.nn",
        Rc::new(QuantConfigObj { cfg }),
    )
}

fn wrap_quantized(q: QuantizedTensor) -> Value {
    new_native(
        "nn.QuantizedTensor",
        "QuantizedTensor",
        "nyx_ai.nn",
        Rc::new(QuantizedTensorObj { q: RefCell::new(q) }),
    )
}

fn wrap_infer_cache(c: InferKvCache) -> Value {
    new_native(
        "nn.InferKvCache",
        "InferKvCache",
        "nyx_ai.nn",
        Rc::new(InferKvCacheObj {
            cache: RefCell::new(c),
        }),
    )
}

fn wrap_inference_engine(e: CausalLMEngine) -> Value {
    new_native(
        "nn.InferenceEngine",
        "InferenceEngine",
        "nyx_ai.nn",
        Rc::new(InferenceEngineObj { engine: Rc::new(e) }),
    )
}

fn wrap_model(model: CausalLM) -> Value {
    new_native(
        "nn.CausalLM",
        "CausalLM",
        "nyx_ai.nn",
        Rc::new(ModelObj {
            model: Rc::new(RefCell::new(model)),
        }),
    )
}

fn model_rc_of(v: &Value) -> Result<Rc<RefCell<CausalLM>>, NyxError> {
    native_rc::<ModelObj>(v)
        .map(|m| Rc::clone(&m.model))
        .ok_or_else(|| {
            NyxError::type_error(format!(
                "expected a CausalLM model, got '{}'",
                v.type_name()
            ))
        })
}

fn tokenizer_of(v: &Value) -> Result<Tokenizer, NyxError> {
    native_rc::<TokenizerObj>(v)
        .map(|t| t.tok.borrow().clone())
        .ok_or_else(|| {
            NyxError::type_error(format!("expected a Tokenizer, got '{}'", v.type_name()))
        })
}

fn dataset_of(v: &Value) -> Result<CausalLmDataset, NyxError> {
    native_rc::<DatasetObj>(v)
        .map(|d| d.dataset.clone())
        .ok_or_else(|| NyxError::type_error(format!("expected a Dataset, got '{}'", v.type_name())))
}

fn dataloader_of(v: &Value) -> Result<DataLoader, NyxError> {
    native_rc::<DataLoaderObj>(v)
        .map(|d| d.loader.clone())
        .ok_or_else(|| {
            NyxError::type_error(format!("expected a DataLoader, got '{}'", v.type_name()))
        })
}

fn wrap_tokenizer(t: Tokenizer) -> Value {
    new_native(
        "nn.Tokenizer",
        "Tokenizer",
        "nyx_ai.nn",
        Rc::new(TokenizerObj {
            tok: RefCell::new(t),
        }),
    )
}

fn wrap_dataset(d: CausalLmDataset) -> Value {
    new_native(
        "nn.Dataset",
        "Dataset",
        "nyx_ai.nn",
        Rc::new(DatasetObj { dataset: d }),
    )
}

fn wrap_dataloader(d: DataLoader) -> Value {
    new_native(
        "nn.DataLoader",
        "DataLoader",
        "nyx_ai.nn",
        Rc::new(DataLoaderObj { loader: d }),
    )
}

fn wrap_optim(inner: Box<dyn Optimizer>, key: &'static str, name: &'static str) -> Value {
    new_native(
        key,
        name,
        "nyx_ai.optim",
        Rc::new(OptimObj {
            inner: RefCell::new(inner),
        }),
    )
}

fn wrap_onxx_model(m: OnnxModel) -> Value {
    new_native(
        "formats.OnnxModel",
        "OnnxModel",
        "nyx_ai.formats",
        Rc::new(OnnxModelObj {
            model: RefCell::new(m),
        }),
    )
}

fn wrap_gguf(g: GgufFile) -> Value {
    new_native(
        "formats.GgufFile",
        "GgufFile",
        "nyx_ai.formats",
        Rc::new(GgufFileObj {
            gguf: RefCell::new(g),
        }),
    )
}

fn bytes_arg(v: &Value, what: &str) -> Result<Vec<u8>, NyxError> {
    match v {
        Value::Bytes(b) => Ok(b.as_ref().clone()),
        Value::ByteArray(b) => Ok(b.borrow().clone()),
        other => Err(NyxError::type_error(format!(
            "{} must be bytes, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

fn wrap_bytes(b: Vec<u8>) -> Value {
    Value::Bytes(Rc::new(b))
}

fn value_to_u32_vec(v: &Value, what: &str) -> Result<Vec<u32>, NyxError> {
    if let Some(t) = tensor::as_tensor(v) {
        return Ok(t
            .contiguous()
            .to_vec_i64()
            .into_iter()
            .map(|x| x as u32)
            .collect());
    }
    match v {
        Value::List(_) | Value::Tuple(_) => {
            let items = seq_items(v).unwrap_or_default();
            let mut out = Vec::with_capacity(items.len());
            for item in &items {
                let n = as_i64(item, what)?;
                if n < 0 || n > u32::MAX as i64 {
                    return Err(NyxError::value_error(format!(
                        "{} must contain non-negative 32-bit token ids, got {}",
                        what, n
                    )));
                }
                out.push(n as u32);
            }
            Ok(out)
        }
        other => Err(NyxError::type_error(format!(
            "{} must be a list of token ids or an integer tensor, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

// ---- P4: quantization / attention / inference engine helpers ----

fn quant_bits_from_value(v: &Value) -> Result<QuantBits, NyxError> {
    match v {
        Value::Int(8) => Ok(QuantBits::Int8),
        Value::Int(4) => Ok(QuantBits::Int4),
        Value::Str(s) => QuantBits::from_name(s).map_err(nerr),
        other => Err(NyxError::value_error(format!(
            "quantization bits must be 8, 4, 'int8' or 'int4', got '{}'",
            other.to_display()
        ))),
    }
}

fn quant_granularity_from_value(
    v: &Value,
    group_size: Option<usize>,
) -> Result<QuantGranularity, NyxError> {
    match v {
        Value::Str(s) => {
            let norm = s.trim().to_ascii_lowercase();
            match norm.as_str() {
                "per_tensor" | "tensor" => Ok(QuantGranularity::PerTensor),
                "per_channel" | "channel" => Ok(QuantGranularity::PerChannel),
                "group" => {
                    let g = group_size.unwrap_or(32);
                    if g == 0 {
                        return Err(NyxError::value_error("group_size must be positive"));
                    }
                    Ok(QuantGranularity::Group(g))
                }
                other => {
                    if let Some(rest) = other.strip_prefix("group") {
                        let g: usize = rest.parse().map_err(|_| {
                            NyxError::value_error(format!(
                                "invalid quantization granularity '{}'",
                                s
                            ))
                        })?;
                        if g == 0 {
                            return Err(NyxError::value_error("group_size must be positive"));
                        }
                        Ok(QuantGranularity::Group(g))
                    } else {
                        Err(NyxError::value_error(format!(
                            "unsupported quantization granularity '{}' (expected per_tensor, per_channel or groupN)",
                            s
                        )))
                    }
                }
            }
        }
        Value::Int(g) if *g > 0 => Ok(QuantGranularity::Group(*g as usize)),
        other => Err(NyxError::value_error(format!(
            "quantization granularity must be a string or a positive group size, got '{}'",
            other.to_display()
        ))),
    }
}

/// Parse a recipe label such as `int8_per_channel_sym` or `int4_group32_affine`.
fn parse_quant_label(label: &str) -> Result<QuantConfig, NyxError> {
    let mut parts = label.split('_');
    let bits = QuantBits::from_name(parts.next().unwrap_or("")).map_err(nerr)?;
    let rest: Vec<&str> = parts.filter(|p| !p.is_empty()).collect();
    if rest.len() < 2 {
        return Err(NyxError::value_error(format!(
            "invalid quantization recipe '{}'",
            label
        )));
    }
    let symmetric = match rest[rest.len() - 1] {
        "sym" | "symmetric" => true,
        "affine" | "asym" => false,
        _ => {
            return Err(NyxError::value_error(format!(
                "invalid quantization recipe '{}' (expected _sym or _affine suffix)",
                label
            )))
        }
    };
    let gran_name = rest[..rest.len() - 1].join("_");
    let granularity = quant_granularity_from_value(&Value::str(&gran_name), None)?;
    Ok(QuantConfig::new(bits, granularity, symmetric))
}

fn quant_config_from_value(v: &Value) -> Result<QuantConfig, NyxError> {
    if let Some(rc) = native_rc::<QuantConfigObj>(v) {
        return Ok(rc.cfg);
    }
    if let Value::Str(s) = v {
        return parse_quant_label(s);
    }
    Err(NyxError::type_error(
        "expected a QuantConfig or a recipe label string such as 'int8_per_channel_sym'",
    ))
}

fn resolve_quant_config(
    bits_v: Option<&Value>,
    gran_v: Option<&Value>,
    sym_v: Option<&Value>,
    group_v: Option<&Value>,
) -> Result<QuantConfig, NyxError> {
    let bits = match bits_v {
        Some(v) if !matches!(v, Value::None) => quant_bits_from_value(v)?,
        _ => QuantBits::Int8,
    };
    let group_size = match group_v {
        Some(v) if !matches!(v, Value::None) => Some(as_usize(v, "group_size")?),
        _ => None,
    };
    if let Some(g) = group_size {
        if g == 0 {
            return Err(NyxError::value_error("group_size must be positive"));
        }
    }
    let granularity = match gran_v {
        Some(v) if !matches!(v, Value::None) => quant_granularity_from_value(v, group_size)?,
        _ => {
            if bits == QuantBits::Int4 {
                QuantGranularity::Group(group_size.unwrap_or(32))
            } else if let Some(g) = group_size {
                QuantGranularity::Group(g)
            } else {
                QuantGranularity::PerChannel
            }
        }
    };
    let symmetric = match sym_v {
        Some(v) if !matches!(v, Value::None) => as_bool(v, "symmetric")?,
        _ => true,
    };
    Ok(QuantConfig::new(bits, granularity, symmetric))
}

/// Parse a quantization recipe from positional/keyword arguments starting at
/// `start`.  `args[start]` may be a `QuantConfig`, a recipe label string, or
/// the bit width (followed positionally by granularity, symmetric, group
/// size).  Keyword-only forms (`bits=...`, `granularity=...`) are accepted as
/// well.
fn config_from_slot_args(
    args: &[Value],
    kwargs: &[(String, Value)],
    start: usize,
) -> Result<QuantConfig, NyxError> {
    if let Some(v) = kwarg(kwargs, "config") {
        if !matches!(v, Value::None) {
            return quant_config_from_value(v);
        }
    }
    if let Some(v) = args.get(start) {
        if !matches!(v, Value::None) {
            let is_recipe = native_rc::<QuantConfigObj>(v).is_some()
                || matches!(v, Value::Str(s) if s.contains('_'));
            if is_recipe {
                return quant_config_from_value(v);
            }
            let bits_v = Some(v);
            let gran_v = args.get(start + 1).or_else(|| kwarg(kwargs, "granularity"));
            let sym_v = args.get(start + 2).or_else(|| kwarg(kwargs, "symmetric"));
            let group_v = args.get(start + 3).or_else(|| kwarg(kwargs, "group_size"));
            return resolve_quant_config(bits_v, gran_v, sym_v, group_v);
        }
    }
    resolve_quant_config(
        kwarg(kwargs, "bits"),
        kwarg(kwargs, "granularity"),
        kwarg(kwargs, "symmetric"),
        kwarg(kwargs, "group_size"),
    )
}

fn has_quant_spec(args: &[Value], kwargs: &[(String, Value)], start: usize) -> bool {
    let non_none = |v: &Value| !matches!(v, Value::None);
    if args.get(start).map_or(false, non_none) {
        return true;
    }
    ["config", "bits", "granularity", "symmetric", "group_size"]
        .iter()
        .any(|k| kwarg(kwargs, k).map_or(false, non_none))
}

/// Like [`config_from_slot_args`] but returns `None` when no quantization
/// recipe was supplied at all (used by `InferenceEngine.from_model` to build
/// an f32 engine by default).
fn optional_quant_config(
    args: &[Value],
    kwargs: &[(String, Value)],
    start: usize,
) -> Result<Option<QuantConfig>, NyxError> {
    if !has_quant_spec(args, kwargs, start) {
        return Ok(None);
    }
    config_from_slot_args(args, kwargs, start).map(Some)
}

fn quantized_tensor_of(v: &Value, what: &str) -> Result<Rc<QuantizedTensorObj>, NyxError> {
    native_rc::<QuantizedTensorObj>(v).ok_or_else(|| {
        NyxError::type_error(format!(
            "{} expects a QuantizedTensor, got '{}'",
            what,
            v.type_name()
        ))
    })
}

fn infer_cache_of(v: &Value, what: &str) -> Result<Rc<InferKvCacheObj>, NyxError> {
    native_rc::<InferKvCacheObj>(v).ok_or_else(|| {
        NyxError::type_error(format!(
            "{} expects an InferKvCache, got '{}'",
            what,
            v.type_name()
        ))
    })
}

fn engine_of(v: &Value) -> Result<Rc<InferenceEngineObj>, NyxError> {
    native_rc::<InferenceEngineObj>(v)
        .ok_or_else(|| NyxError::type_error("expected an InferenceEngine"))
}

fn token_ids_tensor_2d(v: &Value, what: &str) -> Result<Tensor, NyxError> {
    if let Some(t) = tensor::as_tensor(v) {
        return Ok(t);
    }
    match v {
        Value::List(_) | Value::Tuple(_) => {
            let ids = value_to_u32_vec(v, what)?;
            if ids.is_empty() {
                return Err(NyxError::value_error(format!("{} must not be empty", what)));
            }
            let ids64: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
            Tensor::from_slice_i64(&[1, ids.len()], &ids64).map_err(terr)
        }
        other => Err(NyxError::type_error(format!(
            "{} must be a [B, T] integer tensor or a list of token ids, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

fn opt_u32(v: Option<&Value>, what: &str) -> Result<Option<u32>, NyxError> {
    match v {
        None | Some(Value::None) => Ok(None),
        Some(x) => {
            let n = as_i64(x, what)?;
            if n < 0 || n > u32::MAX as i64 {
                return Err(NyxError::value_error(format!(
                    "{} must be a non-negative 32-bit token id, got {}",
                    what, n
                )));
            }
            Ok(Some(n as u32))
        }
    }
}

fn model_config_from_value(v: &Value) -> Result<ModelConfig, NyxError> {
    if let Some(rc) = native_rc::<ModelConfigObj>(v) {
        return Ok(rc.cfg.clone());
    }
    if let Some(rc) = native_rc::<ModelObj>(v) {
        return Ok(rc.model.borrow().config.clone());
    }
    let j = match v {
        Value::Dict(_) => value_to_json(v)?,
        Value::Str(s) => Json::parse(s).map_err(jerr)?,
        other => {
            return Err(NyxError::type_error(format!(
                "expected a ModelConfig, model, dict or JSON string, got '{}'",
                other.type_name()
            )))
        }
    };
    ModelConfig::from_json(&j).map_err(nerr)
}

fn apply_config_kwargs(cfg: &mut ModelConfig, kwargs: &[(String, Value)]) -> Result<(), NyxError> {
    for (k, v) in kwargs {
        if matches!(v, Value::None) {
            continue;
        }
        match k.as_str() {
            "vocab_size" => cfg.vocab_size = as_usize(v, k)?,
            "hidden_size" => cfg.hidden_size = as_usize(v, k)?,
            "intermediate_size" => cfg.intermediate_size = as_usize(v, k)?,
            "num_layers" => cfg.num_layers = as_usize(v, k)?,
            "num_heads" => cfg.num_heads = as_usize(v, k)?,
            "num_kv_heads" => cfg.num_kv_heads = as_usize(v, k)?,
            "max_seq_len" => cfg.max_seq_len = as_usize(v, k)?,
            "rope_theta" => cfg.rope_theta = as_f64(v, k)?,
            "rms_norm" => cfg.rms_norm = as_bool(v, k)?,
            "use_rope" => cfg.use_rope = as_bool(v, k)?,
            "tie_embeddings" => cfg.tie_embeddings = as_bool(v, k)?,
            "dropout" => cfg.dropout = as_f64(v, k)?,
            "eps" => cfg.eps = as_f64(v, k)?,
            "bias" => cfg.bias = as_bool(v, k)?,
            "activation" => cfg.activation = as_string(v, k)?,
            "dtype" => cfg.dtype = as_dtype(v)?,
            "seed" => {}
            other => {
                return Err(NyxError::type_error(format!(
                    "ModelConfig() got an unexpected keyword argument '{}'",
                    other
                )))
            }
        }
    }
    cfg.validate().map_err(nerr)?;
    Ok(())
}

fn model_config_from_kwargs(
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<ModelConfig, NyxError> {
    if let Some(first) = args.first() {
        if !matches!(first, Value::None) {
            let mut cfg = model_config_from_value(first)?;
            apply_config_kwargs(&mut cfg, kwargs)?;
            return Ok(cfg);
        }
    }
    let vocab = match opt_arg(&[], kwargs, 0, "vocab_size") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "vocab_size")?,
        _ => {
            return Err(NyxError::type_error(
                "ModelConfig() requires 'vocab_size' (or an existing config)",
            ))
        }
    };
    let mut cfg = ModelConfig::tiny(vocab);
    apply_config_kwargs(&mut cfg, kwargs)?;
    Ok(cfg)
}

fn config_to_dict(cfg: &ModelConfig) -> Value {
    json_to_value(&cfg.to_json())
}

// ---- generation config ----

fn apply_gen_kwarg(cfg: &mut GenerationConfig, k: &str, v: &Value) -> Result<bool, NyxError> {
    match k {
        "max_new_tokens" => cfg.max_new_tokens = as_usize(v, k)?,
        "temperature" => cfg.temperature = as_f64(v, k)?,
        "top_k" => cfg.top_k = as_usize(v, k)?,
        "top_p" => cfg.top_p = as_f64(v, k)?,
        "repetition_penalty" => cfg.repetition_penalty = as_f64(v, k)?,
        "seed" => cfg.seed = as_usize(v, k)? as u64,
        "min_new_tokens" => cfg.min_new_tokens = as_usize(v, k)?,
        "eos_token_id" => {
            cfg.eos_token_id = match v {
                Value::None => None,
                other => Some(as_usize(other, k)? as u32),
            }
        }
        "stop_sequences" => cfg.stop_sequences = super::value_to_string_list(v, k)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn gen_config_from_value(v: &Value) -> Result<GenerationConfig, NyxError> {
    if let Some(rc) = native_rc::<GenConfigObj>(v) {
        return Ok(rc.cfg.clone());
    }
    let j = match v {
        Value::Dict(_) => value_to_json(v)?,
        Value::Str(s) => Json::parse(s).map_err(jerr)?,
        other => {
            return Err(NyxError::type_error(format!(
                "GenerationConfig expects a GenerationConfig, dict or JSON string, got '{}'",
                other.type_name()
            )))
        }
    };
    let mut cfg = GenerationConfig::default();
    if let Json::Object(pairs) = &j {
        for (k, val) in pairs {
            let nv = json_to_value(val);
            if !apply_gen_kwarg(&mut cfg, k, &nv)? {
                return Err(NyxError::type_error(format!(
                    "GenerationConfig() got an unexpected keyword argument '{}'",
                    k
                )));
            }
        }
    } else {
        return Err(NyxError::value_error(
            "GenerationConfig expects a JSON object",
        ));
    }
    cfg.validate().map_err(nerr)?;
    Ok(cfg)
}

fn gen_config_from_args(
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<GenerationConfig, NyxError> {
    let mut cfg = match args.first() {
        None | Some(Value::None) => GenerationConfig::default(),
        Some(Value::Int(n)) if *n >= 0 => GenerationConfig::greedy(*n as usize),
        Some(v) => gen_config_from_value(v)?,
    };
    for (k, v) in kwargs {
        if !apply_gen_kwarg(&mut cfg, k, v)? {
            return Err(NyxError::type_error(format!(
                "GenerationConfig() got an unexpected keyword argument '{}'",
                k
            )));
        }
    }
    cfg.validate().map_err(nerr)?;
    Ok(cfg)
}

fn gen_output_to_value(out: &nyx_nn::generate::GenerationOutput) -> Value {
    dict_of(vec![
        (
            "prompt_tokens",
            Value::list(
                out.prompt_tokens
                    .iter()
                    .map(|&t| Value::Int(t as i64))
                    .collect(),
            ),
        ),
        (
            "tokens",
            Value::list(out.tokens.iter().map(|&t| Value::Int(t as i64)).collect()),
        ),
        ("text", Value::str(&out.text)),
        ("finish_reason", Value::str(out.finish_reason.as_str())),
        ("prefill_ms", Value::Float(out.prefill_ms)),
        ("decode_ms", Value::Float(out.decode_ms)),
        ("first_token_ms", Value::Float(out.first_token_ms)),
        ("kv_cache_bytes", Value::Int(out.kv_cache_bytes as i64)),
        (
            "decode_tokens_per_sec",
            Value::Float(out.decode_tokens_per_sec()),
        ),
        (
            "end_to_end_tokens_per_sec",
            Value::Float(out.end_to_end_tokens_per_sec()),
        ),
    ])
}

// ---- train config and metrics ----

fn train_config_from_value(v: &Value) -> Result<TrainConfig, NyxError> {
    if let Some(rc) = native_rc::<TrainConfigObj>(v) {
        return Ok(rc.cfg.clone());
    }
    let j = match v {
        Value::Dict(_) => value_to_json(v)?,
        Value::Str(s) => Json::parse(s).map_err(jerr)?,
        other => {
            return Err(NyxError::type_error(format!(
                "TrainConfig expects a TrainConfig, dict or JSON string, got '{}'",
                other.type_name()
            )))
        }
    };
    TrainConfig::from_json(&j).map_err(nerr)
}

fn train_config_from_kwargs(
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<TrainConfig, NyxError> {
    if let Some(first) = args.first() {
        if !matches!(first, Value::None) {
            return train_config_from_value(first);
        }
    }
    let mut j = Json::obj();
    let base_lr = match kwarg(kwargs, "base_lr").or_else(|| kwarg(kwargs, "lr")) {
        Some(v) if !matches!(v, Value::None) => as_f64(v, "base_lr")?,
        _ => {
            return Err(NyxError::type_error(
                "TrainConfig() missing required argument: 'base_lr'",
            ))
        }
    };
    j.set("base_lr", Json::float(base_lr));
    let wd = match kwarg(kwargs, "weight_decay") {
        Some(v) if !matches!(v, Value::None) => as_f64(v, "weight_decay")?,
        _ => 0.0,
    };
    j.set("weight_decay", Json::float(wd));
    match kwarg(kwargs, "max_grad_norm") {
        Some(v) if !matches!(v, Value::None) => {
            j.set("max_grad_norm", Json::float(as_f64(v, "max_grad_norm")?))
        }
        _ => j.set("max_grad_norm", Json::Null),
    }
    let ga = match kwarg(kwargs, "grad_accum_steps") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "grad_accum_steps")? as i64,
        _ => 1,
    };
    j.set("grad_accum_steps", Json::Int(ga));
    let sched = match kwarg(kwargs, "schedule") {
        Some(v) if !matches!(v, Value::None) => match v {
            Value::Str(s) => Json::parse(s).map_err(jerr)?,
            other => value_to_json(other)?,
        },
        _ => {
            let mut s = Json::obj();
            s.set("kind", Json::str("constant"));
            s
        }
    };
    j.set("schedule", sched);
    let total_steps = match kwarg(kwargs, "total_steps") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "total_steps")? as i64,
        _ => 0,
    };
    j.set("total_steps", Json::Int(total_steps));
    let log_every = match kwarg(kwargs, "log_every") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "log_every")? as i64,
        _ => 10,
    };
    j.set("log_every", Json::Int(log_every));
    let ck = match kwarg(kwargs, "checkpoint_every_steps") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "checkpoint_every_steps")? as i64,
        _ => 0,
    };
    j.set("checkpoint_every_steps", Json::Int(ck));
    TrainConfig::from_json(&j).map_err(nerr)
}

fn epoch_metrics_to_value(m: &EpochMetrics) -> Value {
    json_to_value(&m.to_json())
}

fn eval_metrics_to_value(m: &EvalMetrics) -> Value {
    let mut fields: Vec<(String, Json)> = Vec::new();
    fields.push(("mean_loss".to_string(), Json::float(m.mean_loss)));
    fields.push(("accuracy".to_string(), Json::float(m.accuracy)));
    fields.push(("tokens".to_string(), Json::Int(m.tokens as i64)));
    fields.push(("batches".to_string(), Json::Int(m.batches as i64)));
    fields.push(("perplexity".to_string(), Json::float(m.perplexity())));
    json_to_value(&Json::Object(fields))
}

fn summary_to_value(s: &TrainSummary) -> Value {
    let mut o = Json::obj();
    o.set("epochs_run", Json::Int(s.epochs_run as i64));
    o.set("optimizer_steps", Json::Int(s.optimizer_steps as i64));
    o.set("tokens_seen", Json::Int(s.tokens_seen as i64));
    o.set("samples_seen", Json::Int(s.samples_seen as i64));
    o.set(
        "best_val_loss",
        match s.best_val_loss {
            Some(v) => Json::float(v),
            None => Json::Null,
        },
    );
    o.set(
        "history",
        Json::Array(s.history.iter().map(|m| m.to_json()).collect()),
    );
    json_to_value(&o)
}

fn train_state_to_value(state: &tr::TrainState) -> Value {
    let mut o = Json::obj();
    o.set("epoch", Json::Int(state.epoch as i64));
    o.set(
        "batches_done_in_epoch",
        Json::Int(state.batches_done_in_epoch as i64),
    );
    o.set("tokens_seen", Json::Int(state.tokens_seen as i64));
    o.set("samples_seen", Json::Int(state.samples_seen as i64));
    o.set(
        "best_val_loss",
        match state.best_val_loss {
            Some(v) => Json::float(v),
            None => Json::Null,
        },
    );
    o.set(
        "history",
        Json::Array(state.history.iter().map(|m| m.to_json()).collect()),
    );
    json_to_value(&o)
}

fn batch_to_value(b: &nyx_nn::data::Batch) -> Value {
    dict_of(vec![
        ("input_ids", wrap_tensor(b.input_ids.clone())),
        ("targets", wrap_tensor(b.targets.clone())),
    ])
}

fn schedule_from_value(v: &Value) -> Result<LrSchedule, NyxError> {
    let j = match v {
        Value::Str(s) => Json::parse(s).map_err(jerr)?,
        other => value_to_json(other)?,
    };
    let kind = j
        .get("kind")
        .and_then(|x| x.as_str())
        .ok_or_else(|| NyxError::value_error("schedule requires a 'kind' string"))?;
    let u = |k: &str| -> Result<u64, NyxError> {
        j.get(k)
            .and_then(|x| x.as_i64())
            .filter(|x| *x >= 0)
            .map(|x| x as u64)
            .ok_or_else(|| {
                NyxError::value_error(format!("schedule '{}' requires integer '{}'", kind, k))
            })
    };
    let f = |k: &str, d: f64| -> f64 { j.get(k).and_then(|x| x.as_f64()).unwrap_or(d) };
    Ok(match kind {
        "constant" => LrSchedule::Constant,
        "warmup_constant" => LrSchedule::WarmupConstant {
            warmup_steps: u("warmup_steps")?,
        },
        "cosine" => LrSchedule::Cosine {
            warmup_steps: u("warmup_steps")?,
            total_steps: u("total_steps")?,
            min_lr_ratio: f("min_lr_ratio", 0.1),
        },
        "step" => LrSchedule::Step {
            step_size: u("step_size")?,
            gamma: f("gamma", 0.1),
        },
        "linear" => LrSchedule::Linear {
            warmup_steps: u("warmup_steps")?,
            total_steps: u("total_steps")?,
        },
        other => {
            return Err(NyxError::value_error(format!(
                "unknown learning-rate schedule '{}'",
                other
            )))
        }
    })
}

// ---- GGUF / ONNX value conversion ----

fn gguf_value_from(v: &Value) -> Result<GgufValue, NyxError> {
    Ok(match v {
        Value::Bool(b) => GgufValue::Bool(*b),
        Value::Int(n) => GgufValue::I64(*n),
        Value::Float(f) => GgufValue::F64(*f),
        Value::Str(s) => GgufValue::Str(s.to_string()),
        Value::List(_) | Value::Tuple(_) => {
            let items = seq_items(v).unwrap_or_default();
            let mut out = Vec::with_capacity(items.len());
            for item in &items {
                out.push(gguf_value_from(item)?);
            }
            GgufValue::Array(out)
        }
        other => {
            return Err(NyxError::type_error(format!(
                "GGUF metadata values must be bool, int, float, str or list, got '{}'",
                other.type_name()
            )))
        }
    })
}

fn gguf_value_to(v: &GgufValue) -> Value {
    match v {
        GgufValue::U8(x) => Value::Int(*x as i64),
        GgufValue::I8(x) => Value::Int(*x as i64),
        GgufValue::U16(x) => Value::Int(*x as i64),
        GgufValue::I16(x) => Value::Int(*x as i64),
        GgufValue::U32(x) => Value::Int(*x as i64),
        GgufValue::I32(x) => Value::Int(*x as i64),
        GgufValue::U64(x) => Value::Int(*x as i64),
        GgufValue::I64(x) => Value::Int(*x),
        GgufValue::F32(x) => Value::Float(*x as f64),
        GgufValue::F64(x) => Value::Float(*x),
        GgufValue::Bool(b) => Value::Bool(*b),
        GgufValue::Str(s) => Value::str(s),
        GgufValue::Array(items) => Value::list(items.iter().map(gguf_value_to).collect()),
    }
}

fn onnx_attr_from(v: &Value) -> Result<OnnxAttr, NyxError> {
    Ok(match v {
        Value::Int(n) => OnnxAttr::Int(*n),
        Value::Float(f) => OnnxAttr::Float(*f as f32),
        Value::Bool(b) => OnnxAttr::Int(*b as i64),
        Value::Str(s) => OnnxAttr::String(s.to_string()),
        Value::List(_) | Value::Tuple(_) => {
            if let Some(t) = tensor::as_tensor(v) {
                OnnxAttr::Tensor(t)
            } else {
                let items = seq_items(v).unwrap_or_default();
                if items.iter().all(|x| matches!(x, Value::Str(_))) {
                    OnnxAttr::Strings(
                        items
                            .iter()
                            .map(|x| as_string(x, "attr"))
                            .collect::<Result<Vec<_>, _>>()?,
                    )
                } else if items
                    .iter()
                    .all(|x| matches!(x, Value::Int(_) | Value::Bool(_)))
                {
                    OnnxAttr::Ints(
                        items
                            .iter()
                            .map(|x| as_i64(x, "attr"))
                            .collect::<Result<Vec<_>, _>>()?,
                    )
                } else {
                    OnnxAttr::Floats(
                        items
                            .iter()
                            .map(|x| as_f64(x, "attr").map(|f| f as f32))
                            .collect::<Result<Vec<_>, _>>()?,
                    )
                }
            }
        }
        other => {
            return Err(NyxError::type_error(format!(
                "unsupported ONNX attribute value '{}'",
                other.type_name()
            )))
        }
    })
}

fn value_to_string_vec(v: &Value, what: &str) -> Result<Vec<String>, NyxError> {
    super::value_to_string_list(v, what)
}

fn opt_str_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
) -> Result<Option<String>, NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        None | Some(Value::None) => Ok(None),
        Some(v) => Ok(Some(as_string(v, name)?)),
    }
}

// ---------------------------------------------------------------------------
// Attributes
// ---------------------------------------------------------------------------

fn model_config_field(cfg: &ModelConfig, name: &str) -> Option<Value> {
    Some(match name {
        "vocab_size" => Value::Int(cfg.vocab_size as i64),
        "hidden_size" => Value::Int(cfg.hidden_size as i64),
        "intermediate_size" => Value::Int(cfg.intermediate_size as i64),
        "num_layers" => Value::Int(cfg.num_layers as i64),
        "num_heads" => Value::Int(cfg.num_heads as i64),
        "num_kv_heads" => Value::Int(cfg.num_kv_heads as i64),
        "max_seq_len" => Value::Int(cfg.max_seq_len as i64),
        "rope_theta" => Value::Float(cfg.rope_theta),
        "rms_norm" => Value::Bool(cfg.rms_norm),
        "use_rope" => Value::Bool(cfg.use_rope),
        "tie_embeddings" => Value::Bool(cfg.tie_embeddings),
        "dropout" => Value::Float(cfg.dropout),
        "eps" => Value::Float(cfg.eps),
        "bias" => Value::Bool(cfg.bias),
        "activation" => Value::str(&cfg.activation),
        "dtype" => Value::str(cfg.dtype.name()),
        "head_dim" => Value::Int(cfg.head_dim() as i64),
        _ => return None,
    })
}

fn gen_config_field(cfg: &GenerationConfig, name: &str) -> Option<Value> {
    Some(match name {
        "max_new_tokens" => Value::Int(cfg.max_new_tokens as i64),
        "temperature" => Value::Float(cfg.temperature),
        "top_k" => Value::Int(cfg.top_k as i64),
        "top_p" => Value::Float(cfg.top_p),
        "repetition_penalty" => Value::Float(cfg.repetition_penalty),
        "seed" => Value::Int(cfg.seed as i64),
        "min_new_tokens" => Value::Int(cfg.min_new_tokens as i64),
        "eos_token_id" => match cfg.eos_token_id {
            Some(id) => Value::Int(id as i64),
            None => Value::None,
        },
        "stop_sequences" => Value::list(cfg.stop_sequences.iter().map(|s| Value::str(s)).collect()),
        _ => return None,
    })
}

fn train_config_field(cfg: &TrainConfig, name: &str) -> Option<Value> {
    Some(match name {
        "base_lr" => Value::Float(cfg.base_lr),
        "weight_decay" => Value::Float(cfg.weight_decay),
        "max_grad_norm" => match cfg.max_grad_norm {
            Some(v) => Value::Float(v),
            None => Value::None,
        },
        "grad_accum_steps" => Value::Int(cfg.grad_accum_steps as i64),
        "total_steps" => Value::Int(cfg.total_steps as i64),
        "log_every" => Value::Int(cfg.log_every as i64),
        "checkpoint_every_steps" => Value::Int(cfg.checkpoint_every_steps as i64),
        "schedule" => json_to_value(&cfg.to_json().get("schedule").cloned().unwrap_or(Json::Null)),
        _ => return None,
    })
}

fn is_method(name: &str, list: &[&str]) -> bool {
    list.contains(&name)
}

const PARAM_METHODS: &[&str] = &["__repr__", "__str__", "zero_grad", "numel", "prefixed"];
const OPTIM_METHODS: &[&str] = &[
    "__repr__",
    "__str__",
    "step",
    "zero_grad",
    "set_learning_rate",
    "learning_rate",
    "step_count",
    "state_dict",
    "load_state_dict",
    "param_count",
];
const MODEL_CONFIG_METHODS: &[&str] = &["__repr__", "__str__", "validate", "to_json", "to_hf_json"];
const MODEL_METHODS: &[&str] = &[
    "__repr__",
    "__str__",
    "forward_tokens",
    "forward_cached",
    "forward",
    "num_parameters",
    "parameters",
    "set_training_all",
    "train",
    "eval",
    "apply_lora",
    "merge_lora",
    "save",
    "save_hf",
    "hf_state_dict",
    "state_dict",
    "load_state_dict",
];
const QUANT_CONFIG_METHODS: &[&str] = &["__repr__", "__str__"];
const QUANTIZED_TENSOR_METHODS: &[&str] =
    &["__repr__", "__str__", "dequantize", "matmul", "forward"];
const INFER_CACHE_METHODS: &[&str] = &["__repr__", "__str__", "reset"];
const INFERENCE_ENGINE_METHODS: &[&str] = &[
    "__repr__",
    "__str__",
    "forward_tokens",
    "forward_cached",
    "prefill",
    "generate_greedy",
    "create_cache",
];
const KVCACHE_METHODS: &[&str] = &["__repr__", "__str__", "reset", "seq_len"];
const TOKENIZER_METHODS: &[&str] = &[
    "__repr__",
    "__str__",
    "__len__",
    "vocab_size",
    "token_id",
    "id_to_token",
    "encode",
    "encode_with_special",
    "decode",
    "pretokenize",
    "add_special_tokens",
    "to_json",
    "save",
];
const DATASET_METHODS: &[&str] = &["__repr__", "__str__", "__len__"];
const DATALOADER_METHODS: &[&str] = &[
    "__repr__", "__str__", "__len__", "batches", "batch_at", "order",
];
const GEN_CONFIG_METHODS: &[&str] = &["__repr__", "__str__", "to_dict", "validate"];
const TRAIN_CONFIG_METHODS: &[&str] = &["__repr__", "__str__", "validate", "to_json"];
const TRAINER_METHODS: &[&str] = &[
    "__repr__",
    "__str__",
    "evaluate",
    "save_checkpoint",
    "train",
    "train_summary",
];
const ONNX_MODEL_METHODS: &[&str] = &[
    "__repr__", "__str__", "validate", "execute", "save", "to_bytes", "summary",
];
const ONNX_NODE_METHODS: &[&str] = &["__repr__", "__str__", "attr"];
const GGUF_METHODS: &[&str] = &[
    "__repr__",
    "__str__",
    "set_meta",
    "get_meta",
    "get_tensor",
    "tensor_names",
    "to_bytes",
    "save",
    "add_tensor",
    "set_tensor",
    "add_quantized_q8_0",
    "metadata",
];

fn is_agent_native(v: &Value) -> bool {
    // Payloads owned by the agents/graph modules are handled there; this probe
    // only exists so nn::get_attr can bail out quickly.
    let _ = v;
    false
}

pub fn get_attr(value: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    if is_agent_native(value) {
        return None;
    }
    if let Some(layer) = layer_of(value) {
        if let Some(r) = layer_attr(&layer, name) {
            return Some(r);
        }
        if is_method(name, LAYER_METHODS) {
            return Some(Ok(method_value(value, name)));
        }
        return None;
    }
    if let Some(rc) = native_rc::<ParamObj>(value) {
        let p = rc.param.borrow().clone();
        let r = match name {
            "name" => Ok(Value::str(&p.name)),
            "data" => Ok(wrap_var(p.var.clone())),
            "grad" => Ok(match p.var.grad() {
                Some(g) => wrap_tensor(g),
                None => Value::None,
            }),
            "shape" => Ok(shape_list(&p.var.shape())),
            "dtype" => Ok(Value::str(p.var.dtype().name())),
            "numel" => Ok(Value::Int(p.numel() as i64)),
            "requires_grad" => Ok(Value::Bool(p.var.requires_grad())),
            n if is_method(n, PARAM_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<OptimObj>(value) {
        let inner = rc.inner.borrow();
        let r = match name {
            "lr" | "learning_rate" => Ok(Value::Float(inner.learning_rate())),
            "step_count" => Ok(Value::Int(inner.step_count() as i64)),
            "param_count" => Ok(Value::Int(inner.param_count() as i64)),
            n if is_method(n, OPTIM_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<ModelConfigObj>(value) {
        if let Some(v) = model_config_field(&rc.cfg, name) {
            return Some(Ok(v));
        }
        if is_method(name, MODEL_CONFIG_METHODS) {
            return Some(Ok(method_value(value, name)));
        }
        return None;
    }
    if let Some(rc) = native_rc::<ModelObj>(value) {
        let r = match name {
            "config" => Ok(new_native(
                "nn.ModelConfig",
                "ModelConfig",
                "nyx_ai.nn",
                Rc::new(ModelConfigObj {
                    cfg: rc.model.borrow().config.clone(),
                }),
            )),
            "vocab_size" => Ok(Value::Int(rc.model.borrow().config.vocab_size as i64)),
            "hidden_size" => Ok(Value::Int(rc.model.borrow().config.hidden_size as i64)),
            n if is_method(n, MODEL_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<KvCacheObj>(value) {
        let c = rc.cache.borrow();
        let r = match name {
            "seq_len" => Ok(Value::Int(c.seq_len as i64)),
            "layers" => Ok(Value::Int(c.layers.len() as i64)),
            "memory_bytes" => Ok(Value::Int(c.memory_bytes() as i64)),
            n if is_method(n, KVCACHE_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<TokenizerObj>(value) {
        let t = rc.tok.borrow();
        let idv = |x: Option<u32>| match x {
            Some(i) => Value::Int(i as i64),
            None => Value::None,
        };
        let r = match name {
            "bos_token_id" => Ok(idv(t.bos_token_id)),
            "eos_token_id" => Ok(idv(t.eos_token_id)),
            "pad_token_id" => Ok(idv(t.pad_token_id)),
            "unk_token_id" => Ok(idv(t.unk_token_id)),
            "model_type" => Ok(Value::str(&t.model_type)),
            n if is_method(n, TOKENIZER_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<DatasetObj>(value) {
        let r = match name {
            "seq_len" => Ok(Value::Int(rc.dataset.seq_len as i64)),
            "tokens" => Tensor::from_slice_i64(
                &[rc.dataset.tokens.len()],
                &rc.dataset
                    .tokens
                    .iter()
                    .map(|&t| t as i64)
                    .collect::<Vec<_>>(),
            )
            .map(wrap_tensor)
            .map_err(terr),
            n if is_method(n, DATASET_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<DataLoaderObj>(value) {
        let l = &rc.loader;
        let r = match name {
            "batch_size" => Ok(Value::Int(l.batch_size as i64)),
            "num_batches" => Ok(Value::Int(l.num_batches() as i64)),
            "shuffle" => Ok(Value::Bool(l.shuffle)),
            "seed" => Ok(Value::Int(l.seed as i64)),
            "drop_last" => Ok(Value::Bool(l.drop_last)),
            "dataset" => Ok(wrap_dataset(l.dataset.clone())),
            n if is_method(n, DATALOADER_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<GenConfigObj>(value) {
        if let Some(v) = gen_config_field(&rc.cfg, name) {
            return Some(Ok(v));
        }
        if is_method(name, GEN_CONFIG_METHODS) {
            return Some(Ok(method_value(value, name)));
        }
        return None;
    }
    if let Some(rc) = native_rc::<TrainConfigObj>(value) {
        if let Some(v) = train_config_field(&rc.cfg, name) {
            return Some(Ok(v));
        }
        if is_method(name, TRAIN_CONFIG_METHODS) {
            return Some(Ok(method_value(value, name)));
        }
        return None;
    }
    if let Some(rc) = native_rc::<TrainerObj>(value) {
        let r = match name {
            "model" => Ok(new_native(
                "nn.CausalLM",
                "CausalLM",
                "nyx_ai.nn",
                Rc::new(ModelObj {
                    model: Rc::new(RefCell::new(rc.trainer.borrow().model.clone())),
                }),
            )),
            "state" => Ok(train_state_to_value(&rc.trainer.borrow().state)),
            "config" => Ok(new_native(
                "nn.TrainConfig",
                "TrainConfig",
                "nyx_ai.nn",
                Rc::new(TrainConfigObj {
                    cfg: rc.trainer.borrow().config.clone(),
                }),
            )),
            "step_count" => Ok(Value::Int(rc.trainer.borrow().optimizer.step_count() as i64)),
            n if is_method(n, TRAINER_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<OnnxModelObj>(value) {
        let m = rc.model.borrow();
        let io = |v: &[(String, Option<Vec<i64>>)]| -> Value {
            Value::list(
                v.iter()
                    .map(|(n, s)| {
                        Value::list(vec![
                            Value::str(n),
                            match s {
                                Some(sh) => {
                                    Value::list(sh.iter().map(|&d| Value::Int(d)).collect())
                                }
                                None => Value::None,
                            },
                        ])
                    })
                    .collect(),
            )
        };
        let r = match name {
            "ir_version" => Ok(Value::Int(m.ir_version)),
            "opset_version" => Ok(Value::Int(m.opset_version)),
            "producer" => Ok(Value::str(&m.producer)),
            "graph_name" => Ok(Value::str(&m.graph_name)),
            "inputs" => Ok(io(&m.inputs)),
            "outputs" => Ok(io(&m.outputs)),
            "initializers" => Ok(Value::list(
                m.initializers.iter().map(|(n, _)| Value::str(n)).collect(),
            )),
            "nodes" => Ok(Value::list(
                m.nodes
                    .iter()
                    .map(|n| {
                        new_native(
                            "formats.OnnxNode",
                            "OnnxNode",
                            "nyx_ai.formats",
                            Rc::new(OnnxNodeObj {
                                node: RefCell::new(n.clone()),
                            }),
                        )
                    })
                    .collect(),
            )),
            n if is_method(n, ONNX_MODEL_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<OnnxNodeObj>(value) {
        let n = rc.node.borrow();
        let r = match name {
            "op_type" => Ok(Value::str(&n.op_type)),
            "name" => Ok(Value::str(&n.name)),
            "inputs" => Ok(Value::list(
                n.inputs.iter().map(|s| Value::str(s)).collect(),
            )),
            "outputs" => Ok(Value::list(
                n.outputs.iter().map(|s| Value::str(s)).collect(),
            )),
            n2 if is_method(n2, ONNX_NODE_METHODS) => Ok(method_value(value, n2)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<GgufFileObj>(value) {
        let g = rc.gguf.borrow();
        let r = match name {
            "tensors" => Ok(Value::list(
                g.tensors.iter().map(|(n, _)| Value::str(n)).collect(),
            )),
            "metadata" => Ok(gguf_meta_to_value(&g)),
            n if is_method(n, GGUF_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<QuantConfigObj>(value) {
        let c = rc.cfg;
        let r = match name {
            "bits" => Ok(Value::Int(c.bits.bits() as i64)),
            "granularity" => Ok(Value::str(&c.granularity.describe())),
            "group_size" => Ok(match c.granularity {
                QuantGranularity::Group(g) => Value::Int(g as i64),
                _ => Value::None,
            }),
            "symmetric" => Ok(Value::Bool(c.symmetric)),
            "label" => Ok(Value::str(&c.label())),
            n if is_method(n, QUANT_CONFIG_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<QuantizedTensorObj>(value) {
        let q = rc.q.borrow();
        let r = match name {
            "bits" => Ok(Value::Int(q.bits.bits() as i64)),
            "granularity" => Ok(Value::str(&q.granularity.describe())),
            "group_size" => Ok(Value::Int(q.group_size as i64)),
            "symmetric" => Ok(Value::Bool(q.symmetric)),
            "shape" => Ok(shape_list(&q.shape)),
            "numel" => Ok(Value::Int(q.numel() as i64)),
            "num_groups" => Ok(Value::Int(q.num_groups() as i64)),
            "ndim" => Ok(Value::Int(q.ndim() as i64)),
            "rows" => Ok(Value::Int(q.rows() as i64)),
            "memory_bytes" => Ok(Value::Int(q.memory_bytes() as i64)),
            "original_f32_bytes" => Ok(Value::Int(q.original_f32_bytes() as i64)),
            "compression_ratio" => Ok(Value::Float(q.compression_ratio())),
            "config" => Ok(wrap_quant_config(q.config())),
            n if is_method(n, QUANTIZED_TENSOR_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<InferKvCacheObj>(value) {
        let c = rc.cache.borrow();
        let r = match name {
            "seq_len" => Ok(Value::Int(c.seq_len as i64)),
            "layers" => Ok(Value::Int(c.layers.len() as i64)),
            "memory_bytes" => Ok(Value::Int(c.memory_bytes() as i64)),
            n if is_method(n, INFER_CACHE_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<InferenceEngineObj>(value) {
        let e = &rc.engine;
        let r = match name {
            "config" => Ok(wrap_model_config(e.config.clone())),
            "vocab_size" => Ok(Value::Int(e.config.vocab_size as i64)),
            "hidden_size" => Ok(Value::Int(e.config.hidden_size as i64)),
            "num_layers" => Ok(Value::Int(e.blocks.len() as i64)),
            "quantization" => Ok(match &e.quantization {
                Some(q) => Value::str(&q.label()),
                None => Value::None,
            }),
            "compression_ratio" => Ok(Value::Float(e.compression_ratio())),
            "weight_bytes" => Ok(Value::Int(e.weight_bytes as i64)),
            "f32_weight_bytes" => Ok(Value::Int(e.f32_weight_bytes as i64)),
            "linear_parameters" => Ok(Value::Int(e.linear_parameters as i64)),
            n if is_method(n, INFERENCE_ENGINE_METHODS) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    None
}

fn gguf_meta_to_value(g: &GgufFile) -> Value {
    let mut d = crate::value::Dict::new();
    for (k, v) in &g.metadata {
        d.insert(Value::str(k), gguf_value_to(v));
    }
    Value::Dict(Rc::new(RefCell::new(d)))
}

// ---------------------------------------------------------------------------
// Methods: parameters, optimizers, configs, tokenizers, data
// ---------------------------------------------------------------------------

fn arg_at<'a>(args: &'a [Value], i: usize, name: &str) -> Result<&'a Value, NyxError> {
    args.get(i).ok_or_else(|| {
        NyxError::type_error(format!("{}() missing required argument: '{}'", name, name))
    })
}

fn param_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc =
        native_rc::<ParamObj>(recv).ok_or_else(|| NyxError::type_error("expected a Parameter"))?;
    let p = rc.param.borrow().clone();
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&param_repr(&p))),
        "zero_grad" => {
            p.zero_grad();
            Ok(Value::None)
        }
        "numel" => Ok(Value::Int(p.numel() as i64)),
        "prefixed" => {
            let prefix = match args.get(1) {
                Some(v) => as_string(v, "prefix")?,
                None => String::new(),
            };
            Ok(wrap_param(p.prefixed(&prefix)))
        }
        _ => Err(NyxError::attribute_error(format!(
            "Parameter has no method '{}'",
            name
        ))),
    }
}

fn optim_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc =
        native_rc::<OptimObj>(recv).ok_or_else(|| NyxError::type_error("expected an optimizer"))?;
    let mut inner = rc.inner.borrow_mut();
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "<Optimizer lr={} step={} params={}>",
            inner.learning_rate(),
            inner.step_count(),
            inner.param_count()
        ))),
        "step" => {
            inner.step();
            Ok(Value::None)
        }
        "zero_grad" => {
            inner.zero_grad();
            Ok(Value::None)
        }
        "set_learning_rate" => {
            let lr = as_f64(arg_at(args, 1, "set_learning_rate")?, "lr")?;
            if !(lr.is_finite() && lr >= 0.0) {
                return Err(NyxError::value_error(format!(
                    "learning rate must be finite and non-negative, got {}",
                    lr
                )));
            }
            inner.set_learning_rate(lr);
            Ok(Value::None)
        }
        "learning_rate" => Ok(Value::Float(inner.learning_rate())),
        "step_count" => Ok(Value::Int(inner.step_count() as i64)),
        "param_count" => Ok(Value::Int(inner.param_count() as i64)),
        "state_dict" => Ok(tensors_to_dict(inner.state_dict())),
        "load_state_dict" => {
            let tensors = tensors_from_dict(arg_at(args, 1, "load_state_dict")?)?;
            inner.load_state_dict(&tensors).map_err(nerr)?;
            Ok(Value::None)
        }
        _ => Err(NyxError::attribute_error(format!(
            "optimizer has no method '{}'",
            name
        ))),
    }
}

fn model_config_method(name: &str, recv: &Value) -> Result<Value, NyxError> {
    let rc = native_rc::<ModelConfigObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a ModelConfig"))?;
    match name {
        "__repr__" | "__str__" => {
            let c = &rc.cfg;
            Ok(Value::str(&format!(
                "ModelConfig(vocab_size={}, hidden_size={}, intermediate_size={}, num_layers={}, num_heads={}, num_kv_heads={}, max_seq_len={}, rms_norm={}, use_rope={}, tie_embeddings={})",
                c.vocab_size, c.hidden_size, c.intermediate_size, c.num_layers, c.num_heads, c.num_kv_heads, c.max_seq_len, c.rms_norm, c.use_rope, c.tie_embeddings
            )))
        }
        "validate" => {
            rc.cfg.validate().map_err(nerr)?;
            Ok(Value::None)
        }
        "to_json" => Ok(json_to_value(&rc.cfg.to_json())),
        "to_hf_json" => {
            let j = rc.cfg.to_hf_json().map_err(nerr)?;
            Ok(json_to_value(&j))
        }
        _ => Err(NyxError::attribute_error(format!(
            "ModelConfig has no method '{}'",
            name
        ))),
    }
}

fn kv_cache_method(name: &str, recv: &Value, _args: &[Value]) -> Result<Value, NyxError> {
    let rc =
        native_rc::<KvCacheObj>(recv).ok_or_else(|| NyxError::type_error("expected a KvCache"))?;
    match name {
        "__repr__" | "__str__" => {
            let c = rc.cache.borrow();
            Ok(Value::str(&format!(
                "KvCache(layers={}, seq_len={}, bytes={})",
                c.layers.len(),
                c.seq_len,
                c.memory_bytes()
            )))
        }
        "reset" => {
            rc.cache.borrow_mut().reset();
            Ok(Value::None)
        }
        "memory_bytes" => Ok(Value::Int(rc.cache.borrow().memory_bytes() as i64)),
        "seq_len" => Ok(Value::Int(rc.cache.borrow().seq_len as i64)),
        _ => Err(NyxError::attribute_error(format!(
            "KvCache has no method '{}'",
            name
        ))),
    }
}

fn quant_config_method(name: &str, recv: &Value) -> Result<Value, NyxError> {
    let rc = native_rc::<QuantConfigObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a QuantConfig"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "QuantConfig(recipe={}, bits={}, granularity={}, symmetric={})",
            rc.cfg.label(),
            rc.cfg.bits.bits(),
            rc.cfg.granularity.describe(),
            rc.cfg.symmetric
        ))),
        "label" => Ok(Value::str(&rc.cfg.label())),
        _ => Err(NyxError::attribute_error(format!(
            "QuantConfig has no method '{}'",
            name
        ))),
    }
}

fn quantized_tensor_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = quantized_tensor_of(recv, name)?;
    match name {
        "__repr__" | "__str__" => {
            let q = rc.q.borrow();
            Ok(Value::str(&format!(
                "QuantizedTensor(recipe={}, shape={:?}, groups={}, bytes={}, ratio={:.3}x)",
                q.config().label(),
                q.shape,
                q.num_groups(),
                q.memory_bytes(),
                q.compression_ratio()
            )))
        }
        "dequantize" => {
            let dq = rc.q.borrow().dequantize().map_err(nerr)?;
            Ok(wrap_tensor(dq))
        }
        "matmul" | "forward" => {
            let x = tensor_arg(arg_at(args, 1, name)?, "x")?;
            let bias = match opt_arg(args, kwargs, 2, "bias") {
                Some(v) if !matches!(v, Value::None) => Some(tensor_arg(v, "bias")?),
                _ => None,
            };
            let y = Q::quantized_matmul(&x, &rc.q.borrow(), bias.as_ref()).map_err(nerr)?;
            Ok(wrap_tensor(y))
        }
        _ => Err(NyxError::attribute_error(format!(
            "QuantizedTensor has no method '{}'",
            name
        ))),
    }
}

fn infer_cache_method(name: &str, recv: &Value) -> Result<Value, NyxError> {
    let rc = infer_cache_of(recv, name)?;
    match name {
        "__repr__" | "__str__" => {
            let c = rc.cache.borrow();
            Ok(Value::str(&format!(
                "InferKvCache(layers={}, seq_len={}, bytes={})",
                c.layers.len(),
                c.seq_len,
                c.memory_bytes()
            )))
        }
        "reset" => {
            rc.cache.borrow_mut().reset();
            Ok(Value::None)
        }
        "seq_len" => Ok(Value::Int(rc.cache.borrow().seq_len as i64)),
        "memory_bytes" => Ok(Value::Int(rc.cache.borrow().memory_bytes() as i64)),
        _ => Err(NyxError::attribute_error(format!(
            "InferKvCache has no method '{}'",
            name
        ))),
    }
}

fn inference_engine_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = engine_of(recv)?;
    let engine = &rc.engine;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "InferenceEngine(recipe={}, vocab_size={}, hidden_size={}, layers={}, weight_bytes={}, ratio={:.3}x)",
            engine
                .quantization
                .as_ref()
                .map(|q| q.label())
                .unwrap_or_else(|| "f32".to_string()),
            engine.config.vocab_size,
            engine.config.hidden_size,
            engine.blocks.len(),
            engine.weight_bytes,
            engine.compression_ratio()
        ))),
        "forward_tokens" => {
            let ids = token_ids_tensor_2d(arg_at(args, 1, "forward_tokens")?, "input_ids")?;
            let logits = engine.forward_tokens(&ids).map_err(nerr)?;
            Ok(wrap_tensor(logits))
        }
        "prefill" => {
            let ids_v = arg_at(args, 1, "prefill")?;
            let ids = value_to_u32_vec(ids_v, "token_ids")?;
            let cache = infer_cache_of(arg_at(args, 2, "prefill")?, "prefill")?;
            let out = engine
                .prefill(&ids, &mut cache.cache.borrow_mut())
                .map_err(nerr)?;
            Ok(wrap_tensor(out))
        }
        "forward_cached" => {
            let ids_v = arg_at(args, 1, "forward_cached")?;
            let ids = value_to_u32_vec(ids_v, "token_ids")?;
            let cache = infer_cache_of(arg_at(args, 2, "forward_cached")?, "forward_cached")?;
            let out = engine
                .forward_cached(&ids, &mut cache.cache.borrow_mut())
                .map_err(nerr)?;
            Ok(wrap_tensor(out))
        }
        "generate_greedy" => {
            let prompt = value_to_u32_vec(arg_at(args, 1, "generate_greedy")?, "prompt_ids")?;
            let max_new = match opt_arg(args, kwargs, 2, "max_new_tokens") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "max_new_tokens")?,
                _ => 16,
            };
            let eos = opt_u32(
                opt_arg(args, kwargs, 3, "eos").or_else(|| kwarg(kwargs, "eos_token_id")),
                "eos",
            )?;
            let out = engine.generate_greedy(&prompt, max_new, eos).map_err(nerr)?;
            Ok(Value::list(
                out.into_iter().map(|t| Value::Int(t as i64)).collect(),
            ))
        }
        "create_cache" => Ok(wrap_infer_cache(InferKvCache::new(engine.blocks.len()))),
        "compression_ratio" => Ok(Value::Float(engine.compression_ratio())),
        _ => Err(NyxError::attribute_error(format!(
            "InferenceEngine has no method '{}'",
            name
        ))),
    }
}

fn tokenizer_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = native_rc::<TokenizerObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a Tokenizer"))?;
    match name {
        "__repr__" | "__str__" => {
            let t = rc.tok.borrow();
            Ok(Value::str(&format!(
                "Tokenizer(vocab_size={}, merges={}, specials={})",
                t.vocab_size(),
                t.merges.len(),
                t.added_tokens.len()
            )))
        }
        "__len__" | "vocab_size" => Ok(Value::Int(rc.tok.borrow().vocab_size() as i64)),
        "token_id" => {
            let s = as_string(arg_at(args, 1, "token_id")?, "token")?;
            Ok(match rc.tok.borrow().token_id(&s) {
                Some(id) => Value::Int(id as i64),
                None => Value::None,
            })
        }
        "id_to_token" => {
            let id = as_usize(arg_at(args, 1, "id_to_token")?, "id")? as u32;
            Ok(
                match rc.tok.borrow().id_to_token(id).map(|s| s.to_string()) {
                    Some(s) => Value::str(&s),
                    None => Value::None,
                },
            )
        }
        "encode" => {
            let text = as_string(arg_at(args, 1, "encode")?, "text")?;
            let ids = rc.tok.borrow().encode(&text).map_err(nerr)?;
            Ok(Value::list(
                ids.into_iter().map(|i| Value::Int(i as i64)).collect(),
            ))
        }
        "encode_with_special" => {
            let text = as_string(arg_at(args, 1, "encode_with_special")?, "text")?;
            let add_bos = match opt_arg(args, kwargs, 2, "add_bos") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "add_bos")?,
                _ => false,
            };
            let add_eos = match opt_arg(args, kwargs, 3, "add_eos") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "add_eos")?,
                _ => false,
            };
            let ids = rc
                .tok
                .borrow()
                .encode_with_special(&text, add_bos, add_eos)
                .map_err(nerr)?;
            Ok(Value::list(
                ids.into_iter().map(|i| Value::Int(i as i64)).collect(),
            ))
        }
        "decode" => {
            let ids = value_to_u32_vec(arg_at(args, 1, "decode")?, "ids")?;
            let s = rc.tok.borrow().decode(&ids).map_err(nerr)?;
            Ok(Value::str(&s))
        }
        "pretokenize" => {
            let text = as_string(arg_at(args, 1, "pretokenize")?, "text")?;
            Ok(Value::list(
                Tokenizer::pretokenize(&text)
                    .into_iter()
                    .map(|s| Value::str(&s))
                    .collect(),
            ))
        }
        "add_special_tokens" => {
            let items = match arg_at(args, 1, "add_special_tokens")? {
                Value::List(_) | Value::Tuple(_) => {
                    super::value_to_string_list(&args[1], "specials")?
                }
                Value::Str(s) => vec![s.to_string()],
                other => {
                    return Err(NyxError::type_error(format!(
                        "specials must be a list of strings, got '{}'",
                        other.type_name()
                    )))
                }
            };
            let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
            rc.tok
                .borrow_mut()
                .add_special_tokens(&refs)
                .map_err(nerr)?;
            Ok(Value::Int(rc.tok.borrow().vocab_size() as i64))
        }
        "to_json" => {
            let j = rc.tok.borrow().to_json();
            Ok(match &j {
                Json::Object(_) => json_to_value(&j),
                _ => json_to_value(&j),
            })
        }
        "save" => {
            let path = as_string(arg_at(args, 1, "save")?, "path")?;
            rc.tok.borrow().save(&path).map_err(nerr)?;
            Ok(Value::None)
        }
        _ => Err(NyxError::attribute_error(format!(
            "Tokenizer has no method '{}'",
            name
        ))),
    }
}

fn dataset_method(name: &str, recv: &Value) -> Result<Value, NyxError> {
    let rc =
        native_rc::<DatasetObj>(recv).ok_or_else(|| NyxError::type_error("expected a Dataset"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "Dataset(windows={}, seq_len={}, tokens={})",
            rc.dataset.len(),
            rc.dataset.seq_len,
            rc.dataset.tokens.len()
        ))),
        "__len__" => Ok(Value::Int(rc.dataset.len() as i64)),
        _ => Err(NyxError::attribute_error(format!(
            "Dataset has no method '{}'",
            name
        ))),
    }
}

fn dataloader_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<DataLoaderObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a DataLoader"))?;
    let l = &rc.loader;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "DataLoader(batch_size={}, batches={}, shuffle={}, seed={}, drop_last={})",
            l.batch_size,
            l.num_batches(),
            l.shuffle,
            l.seed,
            l.drop_last
        ))),
        "__len__" | "num_batches" => Ok(Value::Int(l.num_batches() as i64)),
        "order" => {
            let epoch = match args.get(1) {
                Some(v) => as_usize(v, "epoch")? as u64,
                None => 0,
            };
            Ok(Value::list(
                l.order(epoch)
                    .into_iter()
                    .map(|i| Value::Int(i as i64))
                    .collect(),
            ))
        }
        "batches" => {
            let epoch = match args.get(1) {
                Some(v) => as_usize(v, "epoch")? as u64,
                None => 0,
            };
            let bs = l.batches(epoch).map_err(nerr)?;
            Ok(Value::list(bs.iter().map(batch_to_value).collect()))
        }
        "batch_at" => {
            let epoch = as_usize(arg_at(args, 1, "batch_at")?, "epoch")? as u64;
            let idx = as_usize(arg_at(args, 2, "batch_at")?, "batch_idx")?;
            Ok(match l.batch_at(epoch, idx).map_err(nerr)? {
                Some(b) => batch_to_value(&b),
                None => Value::None,
            })
        }
        _ => Err(NyxError::attribute_error(format!(
            "DataLoader has no method '{}'",
            name
        ))),
    }
}

fn gen_config_method(name: &str, recv: &Value) -> Result<Value, NyxError> {
    let rc = native_rc::<GenConfigObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a GenerationConfig"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "GenerationConfig(max_new_tokens={}, temperature={}, top_k={}, top_p={}, repetition_penalty={}, seed={})",
            rc.cfg.max_new_tokens, rc.cfg.temperature, rc.cfg.top_k, rc.cfg.top_p, rc.cfg.repetition_penalty, rc.cfg.seed
        ))),
        "validate" => {
            rc.cfg.validate().map_err(nerr)?;
            Ok(Value::None)
        }
        "to_dict" => {
            let mut pairs: Vec<(String, Value)> = Vec::new();
            for k in [
                "max_new_tokens", "temperature", "top_k", "top_p", "repetition_penalty", "seed",
                "min_new_tokens", "eos_token_id", "stop_sequences",
            ] {
                if let Some(v) = gen_config_field(&rc.cfg, k) {
                    pairs.push((k.to_string(), v));
                }
            }
            Ok(dict_of_refs(pairs))
        }
        _ => Err(NyxError::attribute_error(format!(
            "GenerationConfig has no method '{}'",
            name
        ))),
    }
}

fn dict_of_refs(pairs: Vec<(String, Value)>) -> Value {
    let mut d = crate::value::Dict::new();
    for (k, v) in pairs {
        d.insert(Value::str(&k), v);
    }
    Value::Dict(Rc::new(RefCell::new(d)))
}

fn train_config_method(name: &str, recv: &Value) -> Result<Value, NyxError> {
    let rc = native_rc::<TrainConfigObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a TrainConfig"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "TrainConfig(base_lr={}, weight_decay={}, grad_accum_steps={}, total_steps={})",
            rc.cfg.base_lr, rc.cfg.weight_decay, rc.cfg.grad_accum_steps, rc.cfg.total_steps
        ))),
        "validate" => {
            rc.cfg.validate().map_err(nerr)?;
            Ok(Value::None)
        }
        "to_json" => Ok(json_to_value(&rc.cfg.to_json())),
        _ => Err(NyxError::attribute_error(format!(
            "TrainConfig has no method '{}'",
            name
        ))),
    }
}

// ---------------------------------------------------------------------------
// Methods: CausalLM, Trainer, ONNX, GGUF
// ---------------------------------------------------------------------------

fn model_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = model_rc_of(recv)?;
    match name {
        "__repr__" | "__str__" => {
            let m = rc.borrow();
            let n = m.num_parameters();
            let c = &m.config;
            Ok(Value::str(&format!(
                "CausalLM(params={}, vocab_size={}, hidden_size={}, layers={}, heads={})",
                n, c.vocab_size, c.hidden_size, c.num_layers, c.num_heads
            )))
        }
        "forward_tokens" | "forward" => {
            let ids = tensor_arg(arg_at(args, 1, name)?, "input_ids")?;
            let m = rc.borrow();
            m.forward_tokens(&ids).map(wrap_var).map_err(nerr)
        }
        "forward_cached" => {
            let ids = value_to_u32_vec(arg_at(args, 1, "forward_cached")?, "token_ids")?;
            let cache_v = arg_at(args, 2, "forward_cached")?;
            let cache = native_rc::<KvCacheObj>(cache_v).ok_or_else(|| {
                NyxError::type_error("forward_cached() expects a KvCache as second argument")
            })?;
            let m = rc.borrow();
            let mut c = cache.cache.borrow_mut();
            m.forward_cached(&ids, &mut c)
                .map(wrap_tensor)
                .map_err(nerr)
        }
        "num_parameters" => Ok(Value::Int(rc.borrow().num_parameters() as i64)),
        "parameters" => {
            let ps = Module::parameters(&*rc.borrow());
            Ok(Value::list(ps.into_iter().map(wrap_param).collect()))
        }
        "set_training_all" => {
            let flag = as_bool(arg_at(args, 1, "set_training_all")?, "training")?;
            rc.borrow_mut().set_training_all(flag);
            Ok(Value::None)
        }
        "train" => {
            let flag = match args.get(1) {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "mode")?,
                _ => true,
            };
            rc.borrow_mut().set_training_all(flag);
            Ok(Value::None)
        }
        "eval" => {
            rc.borrow_mut().set_training_all(false);
            Ok(Value::None)
        }
        "apply_lora" => {
            let rank = as_usize(arg_at(args, 1, "apply_lora")?, "rank")?;
            let alpha = match opt_arg(args, kwargs, 2, "alpha") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "alpha")?,
                _ => 1.0,
            };
            let seed = match opt_arg(args, kwargs, 3, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => next_seed(),
            };
            let n = rc
                .borrow_mut()
                .apply_lora(rank, alpha, seed)
                .map_err(nerr)?;
            Ok(Value::Int(n as i64))
        }
        "merge_lora" => {
            rc.borrow_mut().merge_lora().map_err(nerr)?;
            Ok(Value::None)
        }
        "save" => {
            let dir = as_string(arg_at(args, 1, "save")?, "dir")?;
            rc.borrow().save(&dir).map_err(nerr)?;
            Ok(Value::str(&dir))
        }
        "save_hf" => {
            let dir = as_string(arg_at(args, 1, "save_hf")?, "dir")?;
            rc.borrow().save_hf(&dir).map_err(nerr)?;
            Ok(Value::str(&dir))
        }
        "hf_state_dict" => {
            let m = rc.borrow();
            let pairs: Vec<(String, Tensor)> = Module::named_parameters(&*m)
                .into_iter()
                .map(|(k, p)| (k, p.data()))
                .collect();
            let mapped = hf::nyxo_to_hf_state_dict(&m.config, &pairs).map_err(nerr)?;
            Ok(tensors_to_dict(mapped))
        }
        "state_dict" => {
            let pairs = Module::named_parameters(&*rc.borrow())
                .into_iter()
                .map(|(k, p)| (k, p.data()))
                .collect();
            Ok(tensors_to_dict(pairs))
        }
        "load_state_dict" => {
            let pairs = tensors_from_dict(arg_at(args, 1, "load_state_dict")?)?;
            let mut map: std::collections::HashMap<String, Tensor> = pairs.into_iter().collect();
            let params = Module::parameters(&*rc.borrow());
            let mut loaded = 0usize;
            for p in &params {
                if let Some(t) = map.remove(&p.name) {
                    if t.shape() != p.var.shape() || t.dtype() != p.var.dtype() {
                        return Err(NyxError::value_error(format!(
                            "state_dict tensor '{}' has shape {:?} dtype {}, expected shape {:?} dtype {}",
                            p.name, t.shape(), t.dtype().name(), p.var.shape(), p.var.dtype().name()
                        )));
                    }
                    p.var.set_data(t).map_err(aerr)?;
                    loaded += 1;
                }
            }
            if !map.is_empty() {
                let extra: Vec<String> = map.into_keys().collect();
                return Err(NyxError::value_error(format!(
                    "state_dict has unexpected keys: {:?}",
                    extra
                )));
            }
            Ok(Value::Int(loaded as i64))
        }
        other => Err(NyxError::attribute_error(format!(
            "CausalLM has no method '{}'",
            other
        ))),
    }
}

fn trainer_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc =
        native_rc::<TrainerObj>(recv).ok_or_else(|| NyxError::type_error("expected a Trainer"))?;
    match name {
        "__repr__" | "__str__" => {
            let t = rc.trainer.borrow();
            Ok(Value::str(&format!(
                "Trainer(epoch={}, step={}, best_val_loss={:?})",
                t.state.epoch,
                t.optimizer.step_count(),
                t.state.best_val_loss
            )))
        }
        "evaluate" => {
            let loader = dataloader_of(arg_at(args, 1, "evaluate")?)?;
            let max_batches = match opt_arg(args, kwargs, 2, "max_batches") {
                Some(v) if !matches!(v, Value::None) => Some(as_usize(v, "max_batches")?),
                _ => None,
            };
            let epoch = match opt_arg(args, kwargs, 3, "epoch") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "epoch")? as u64,
                _ => rc.trainer.borrow().state.epoch,
            };
            let m = rc
                .trainer
                .borrow_mut()
                .evaluate(&loader, max_batches, epoch)
                .map_err(nerr)?;
            Ok(eval_metrics_to_value(&m))
        }
        "save_checkpoint" => {
            let dir = as_string(
                opt_arg(args, kwargs, 1, "dir")
                    .or_else(|| kwarg(kwargs, "path"))
                    .ok_or_else(|| NyxError::type_error("save_checkpoint() missing 'dir'"))?,
                "dir",
            )?;
            let tok = match kwarg(kwargs, "tokenizer") {
                Some(v) if !matches!(v, Value::None) => Some(tokenizer_of(v)?),
                _ => None,
            };
            rc.trainer
                .borrow()
                .save_checkpoint(&dir, tok.as_ref())
                .map_err(nerr)?;
            Ok(Value::str(&dir))
        }
        "train" => {
            let loader_v = opt_arg(args, kwargs, 1, "train_loader")
                .or_else(|| kwarg(kwargs, "loader"))
                .ok_or_else(|| {
                    NyxError::type_error("train() missing required argument: 'train_loader'")
                })?;
            let loader = dataloader_of(loader_v)?;
            let val = match opt_arg(args, kwargs, 2, "val_loader") {
                Some(v) if !matches!(v, Value::None) => Some(dataloader_of(v)?),
                _ => None,
            };
            let epochs = match opt_arg(args, kwargs, 3, "epochs") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "epochs")? as u64,
                _ => 1,
            };
            let ckpt_dir: Option<String> =
                match opt_arg(args, kwargs, 4, "checkpoint_dir").or_else(|| kwarg(kwargs, "dir")) {
                    Some(v) if !matches!(v, Value::None) => Some(as_string(v, "checkpoint_dir")?),
                    _ => None,
                };
            let tok = match opt_arg(args, kwargs, 5, "tokenizer") {
                Some(v) if !matches!(v, Value::None) => Some(tokenizer_of(v)?),
                _ => None,
            };
            let dir_path = ckpt_dir.as_deref().map(Path::new);
            let summary = rc
                .trainer
                .borrow_mut()
                .train(
                    &loader,
                    val.as_ref(),
                    epochs,
                    dir_path,
                    tok.as_ref(),
                    |_| {},
                )
                .map_err(nerr)?;
            Ok(summary_to_value(&summary))
        }
        "train_summary" => Ok(train_state_to_value(&rc.trainer.borrow().state)),
        other => Err(NyxError::attribute_error(format!(
            "Trainer has no method '{}'",
            other
        ))),
    }
}

fn feeds_arg(v: &Value, model: &OnnxModel) -> Result<Vec<(String, Tensor)>, NyxError> {
    match v {
        Value::Dict(d) => {
            let d = d.borrow();
            let mut out = Vec::with_capacity(d.entries.len());
            for (k, val) in d.entries.iter() {
                let key = match k {
                    Value::Str(s) => s.to_string(),
                    other => other.to_display(),
                };
                out.push((key, tensor_arg(val, "feed")?));
            }
            Ok(out)
        }
        Value::List(_) | Value::Tuple(_) => {
            let items = seq_items(v).unwrap_or_default();
            if items.len() == 2 && matches!(&items[0], Value::Str(_)) && is_tensor_like(&items[1]) {
                return Ok(vec![(
                    as_string(&items[0], "name")?,
                    tensor_arg(&items[1], "feed")?,
                )]);
            }
            if items
                .iter()
                .all(|it| matches!(it, Value::List(_) | Value::Tuple(_)))
            {
                let mut out = Vec::with_capacity(items.len());
                for it in &items {
                    let pair = seq_items(it).unwrap_or_default();
                    if pair.len() != 2 {
                        return Err(NyxError::value_error(
                            "execute() feed pairs must be [name, tensor]",
                        ));
                    }
                    out.push((as_string(&pair[0], "name")?, tensor_arg(&pair[1], "feed")?));
                }
                return Ok(out);
            }
            // Positional tensors, matched to graph inputs in order.
            let mut out = Vec::with_capacity(items.len());
            for (i, it) in items.iter().enumerate() {
                let nm = model.inputs.get(i).map(|(n, _)| n.clone()).ok_or_else(|| {
                    NyxError::value_error(format!(
                        "execute() got {} feeds but the model has {} inputs",
                        items.len(),
                        model.inputs.len()
                    ))
                })?;
                out.push((nm, tensor_arg(it, "feed")?));
            }
            Ok(out)
        }
        other if is_tensor_like(other) || matches!(other, Value::Int(_) | Value::Float(_)) => {
            let nm = model
                .inputs
                .first()
                .map(|(n, _)| n.clone())
                .ok_or_else(|| NyxError::value_error("ONNX model has no inputs"))?;
            Ok(vec![(nm, tensor_arg(other, "feed")?)])
        }
        other => Err(NyxError::type_error(format!(
            "execute() expects a dict, list of [name, tensor] pairs, or tensors, got '{}'",
            other.type_name()
        ))),
    }
}

fn onnx_model_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<OnnxModelObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected an OnnxModel"))?;
    match name {
        "__repr__" | "__str__" => {
            let m = rc.model.borrow();
            Ok(Value::str(&format!(
                "OnnxModel(graph='{}', opset={}, nodes={}, initializers={})",
                m.graph_name,
                m.opset_version,
                m.nodes.len(),
                m.initializers.len()
            )))
        }
        "validate" => {
            rc.model.borrow().validate().map_err(nerr)?;
            Ok(Value::None)
        }
        "execute" => {
            let m = rc.model.borrow();
            let feeds = feeds_arg(arg_at(args, 1, "execute")?, &m)?;
            let outs = m.execute(&feeds).map_err(nerr)?;
            let mut d = crate::value::Dict::new();
            for (k, t) in outs {
                d.insert(Value::str(&k), wrap_tensor(t));
            }
            Ok(Value::Dict(Rc::new(RefCell::new(d))))
        }
        "save" => {
            let path = as_string(arg_at(args, 1, "save")?, "path")?;
            rc.model.borrow().save(&path).map_err(nerr)?;
            Ok(Value::str(&path))
        }
        "to_bytes" => {
            let b = rc.model.borrow().to_bytes().map_err(nerr)?;
            Ok(wrap_bytes(b))
        }
        "summary" => {
            let m = rc.model.borrow();
            Ok(dict_of(vec![
                ("graph_name", Value::str(&m.graph_name)),
                ("opset_version", Value::Int(m.opset_version)),
                ("ir_version", Value::Int(m.ir_version)),
                ("nodes", Value::Int(m.nodes.len() as i64)),
                (
                    "initializers",
                    Value::list(m.initializers.iter().map(|(n, _)| Value::str(n)).collect()),
                ),
            ]))
        }
        other => Err(NyxError::attribute_error(format!(
            "OnnxModel has no method '{}'",
            other
        ))),
    }
}

fn onnx_node_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<OnnxNodeObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected an OnnxNode"))?;
    match name {
        "__repr__" | "__str__" => {
            let n = rc.node.borrow();
            Ok(Value::str(&format!(
                "OnnxNode(op_type='{}', name='{}', inputs={:?}, outputs={:?})",
                n.op_type, n.name, n.inputs, n.outputs
            )))
        }
        "attr" => {
            let k = as_string(arg_at(args, 1, "attr")?, "name")?;
            let v = arg_at(args, 2, "attr")?;
            let attr = onnx_attr_from(v)?;
            let mut n = rc.node.borrow().clone();
            n.attrs.push((k, attr));
            Ok(new_native(
                "formats.OnnxNode",
                "OnnxNode",
                "nyx_ai.formats",
                Rc::new(OnnxNodeObj {
                    node: RefCell::new(n),
                }),
            ))
        }
        other => Err(NyxError::attribute_error(format!(
            "OnnxNode has no method '{}'",
            other
        ))),
    }
}

fn gguf_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<GgufFileObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a GgufFile"))?;
    match name {
        "__repr__" | "__str__" => {
            let g = rc.gguf.borrow();
            Ok(Value::str(&format!(
                "GgufFile(metadata={}, tensors={})",
                g.metadata.len(),
                g.tensors.len()
            )))
        }
        "set_meta" => {
            let k = as_string(arg_at(args, 1, "set_meta")?, "key")?;
            let v = gguf_value_from(arg_at(args, 2, "set_meta")?)?;
            rc.gguf.borrow_mut().set_meta(k, v);
            Ok(Value::None)
        }
        "get_meta" => {
            let k = as_string(arg_at(args, 1, "get_meta")?, "key")?;
            Ok(match rc.gguf.borrow().get_meta(&k) {
                Some(v) => gguf_value_to(v),
                None => Value::None,
            })
        }
        "get_tensor" => {
            let k = as_string(arg_at(args, 1, "get_tensor")?, "name")?;
            Ok(match rc.gguf.borrow().get_tensor(&k) {
                Some(t) => wrap_tensor(t.clone()),
                None => Value::None,
            })
        }
        "tensor_names" => Ok(Value::list(
            rc.gguf
                .borrow()
                .tensors
                .iter()
                .map(|(n, _)| Value::str(n))
                .collect(),
        )),
        "metadata" => Ok(gguf_meta_to_value(&rc.gguf.borrow())),
        "to_bytes" => {
            let b = rc.gguf.borrow().to_bytes().map_err(nerr)?;
            Ok(wrap_bytes(b))
        }
        "save" => {
            let path = as_string(arg_at(args, 1, "save")?, "path")?;
            rc.gguf.borrow().save(&path).map_err(nerr)?;
            Ok(Value::str(&path))
        }
        "add_tensor" | "set_tensor" => {
            let nm = as_string(arg_at(args, 1, "add_tensor")?, "name")?;
            let t = tensor_arg(arg_at(args, 2, "add_tensor")?, "tensor")?;
            let mut g = rc.gguf.borrow_mut();
            if let Some(slot) = g.tensors.iter_mut().find(|(n, _)| *n == nm) {
                slot.1 = t;
            } else {
                g.tensors.push((nm, t));
            }
            Ok(Value::None)
        }
        "add_quantized_q8_0" => {
            let nm = as_string(arg_at(args, 1, "add_quantized_q8_0")?, "name")?;
            let t = tensor_arg(arg_at(args, 2, "add_quantized_q8_0")?, "tensor")?;
            rc.gguf
                .borrow_mut()
                .add_quantized_q8_0(nm, &t)
                .map_err(nerr)?;
            Ok(Value::None)
        }
        other => Err(NyxError::attribute_error(format!(
            "GgufFile has no method '{}'",
            other
        ))),
    }
}

pub fn call_method(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let recv = args.first()?;
    if let Some(layer) = layer_of(recv) {
        return Some(layer_method(interp, name, &layer, args, kwargs));
    }
    if native_rc::<ParamObj>(recv).is_some() {
        return Some(param_method(name, recv, args));
    }
    if native_rc::<OptimObj>(recv).is_some() {
        return Some(optim_method(name, recv, args));
    }
    if native_rc::<ModelConfigObj>(recv).is_some() {
        return Some(model_config_method(name, recv));
    }
    if native_rc::<ModelObj>(recv).is_some() {
        return Some(model_method(name, recv, args, kwargs));
    }
    if native_rc::<KvCacheObj>(recv).is_some() {
        return Some(kv_cache_method(name, recv, args));
    }
    if native_rc::<TokenizerObj>(recv).is_some() {
        return Some(tokenizer_method(name, recv, args, kwargs));
    }
    if native_rc::<DatasetObj>(recv).is_some() {
        return Some(dataset_method(name, recv));
    }
    if native_rc::<DataLoaderObj>(recv).is_some() {
        return Some(dataloader_method(name, recv, args));
    }
    if native_rc::<GenConfigObj>(recv).is_some() {
        return Some(gen_config_method(name, recv));
    }
    if native_rc::<TrainConfigObj>(recv).is_some() {
        return Some(train_config_method(name, recv));
    }
    if native_rc::<TrainerObj>(recv).is_some() {
        return Some(trainer_method(name, recv, args, kwargs));
    }
    if native_rc::<OnnxModelObj>(recv).is_some() {
        return Some(onnx_model_method(name, recv, args));
    }
    if native_rc::<OnnxNodeObj>(recv).is_some() {
        return Some(onnx_node_method(name, recv, args));
    }
    if native_rc::<GgufFileObj>(recv).is_some() {
        return Some(gguf_method(name, recv, args));
    }
    if native_rc::<QuantConfigObj>(recv).is_some() {
        return Some(quant_config_method(name, recv));
    }
    if native_rc::<QuantizedTensorObj>(recv).is_some() {
        return Some(quantized_tensor_method(name, recv, args, kwargs));
    }
    if native_rc::<InferKvCacheObj>(recv).is_some() {
        return Some(infer_cache_method(name, recv));
    }
    if native_rc::<InferenceEngineObj>(recv).is_some() {
        return Some(inference_engine_method(name, recv, args, kwargs));
    }
    None
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

fn wrap_model_config(cfg: ModelConfig) -> Value {
    new_native(
        "nn.ModelConfig",
        "ModelConfig",
        "nyx_ai.nn",
        Rc::new(ModelConfigObj { cfg }),
    )
}

fn wrap_gen_config(cfg: GenerationConfig) -> Value {
    new_native(
        "nn.GenerationConfig",
        "GenerationConfig",
        "nyx_ai.nn",
        Rc::new(GenConfigObj { cfg }),
    )
}

fn wrap_train_config(cfg: TrainConfig) -> Value {
    new_native(
        "nn.TrainConfig",
        "TrainConfig",
        "nyx_ai.nn",
        Rc::new(TrainConfigObj { cfg }),
    )
}

fn wrap_kvcache(c: KvCache) -> Value {
    new_native(
        "nn.KvCache",
        "KvCache",
        "nyx_ai.nn",
        Rc::new(KvCacheObj {
            cache: RefCell::new(c),
        }),
    )
}

fn wrap_trainer(t: Trainer) -> Value {
    new_native(
        "nn.Trainer",
        "Trainer",
        "nyx_ai.nn",
        Rc::new(TrainerObj {
            trainer: RefCell::new(t),
        }),
    )
}

fn wrap_onnx_node(n: OnnxNode) -> Value {
    new_native(
        "formats.OnnxNode",
        "OnnxNode",
        "nyx_ai.formats",
        Rc::new(OnnxNodeObj {
            node: RefCell::new(n),
        }),
    )
}

fn is_layer_key(key: &str) -> bool {
    matches!(
        key,
        "nn.Linear"
            | "nn.Embedding"
            | "nn.LayerNorm"
            | "nn.RmsNorm"
            | "nn.BatchNorm1d"
            | "nn.ReLU"
            | "nn.Sigmoid"
            | "nn.Tanh"
            | "nn.SiLU"
            | "nn.GELU"
            | "nn.Softmax"
            | "nn.Dropout"
            | "nn.Flatten"
            | "nn.Conv2d"
            | "nn.MaxPool2d"
            | "nn.AvgPool2d"
            | "nn.Pool2d"
            | "nn.RNN"
            | "nn.LSTM"
            | "nn.MultiHeadAttention"
            | "nn.GQA"
            | "nn.TransformerBlock"
            | "nn.Sequential"
            | "nn.Model"
            | "nn.Parameter"
    )
}

fn construct_optim(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let params_v = opt_arg(args, kwargs, 0, "params").ok_or_else(|| {
        NyxError::type_error(format!("{}() missing required argument: 'params'", key))
    })?;
    let params = collect_params(params_v)?;
    let lr_v = opt_arg(args, kwargs, 1, "lr").ok_or_else(|| {
        NyxError::type_error(format!("{}() missing required argument: 'lr'", key))
    })?;
    let lr = as_f64(lr_v, "lr")?;
    let name_str = key.rsplit('.').next().unwrap_or(key);
    match key {
        "optim.SGD" => {
            let f = |k: &str, idx: usize, default: f64| -> Result<f64, NyxError> {
                match opt_arg(args, kwargs, idx, k) {
                    Some(v) if !matches!(v, Value::None) => as_f64(v, k),
                    _ => Ok(default),
                }
            };
            let momentum = f("momentum", 2, 0.0)?;
            let dampening = f("dampening", 3, 0.0)?;
            let weight_decay = f("weight_decay", 4, 0.0)?;
            let nesterov = match kwarg(kwargs, "nesterov") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "nesterov")?,
                _ => false,
            };
            let opt = Sgd::with_options(params, lr, momentum, dampening, weight_decay, nesterov)
                .map_err(nerr)?;
            Ok(wrap_optim(Box::new(opt), "optim.SGD", "SGD"))
        }
        "optim.Adam" | "optim.AdamW" => {
            let is_adamw = key == "optim.AdamW";
            let (mut beta1, mut beta2) = (0.9, 0.999);
            if let Some(v) = kwarg(kwargs, "betas") {
                let xs = value_to_f64_list(v, "betas")?;
                if xs.len() != 2 {
                    return Err(NyxError::value_error("betas must be a pair (beta1, beta2)"));
                }
                beta1 = xs[0];
                beta2 = xs[1];
            } else {
                if let Some(v) = kwarg(kwargs, "beta1") {
                    beta1 = as_f64(v, "beta1")?;
                }
                if let Some(v) = kwarg(kwargs, "beta2") {
                    beta2 = as_f64(v, "beta2")?;
                }
            }
            let eps = match kwarg(kwargs, "eps") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "eps")?,
                _ => 1e-8,
            };
            let wd_default = if is_adamw { 0.01 } else { 0.0 };
            let wd = match kwarg(kwargs, "weight_decay") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "weight_decay")?,
                _ => wd_default,
            };
            let opt = AdamW::with_options(
                params,
                lr,
                beta1,
                beta2,
                eps,
                wd,
                is_adamw,
                if is_adamw { "adamw" } else { "adam" },
            )
            .map_err(nerr)?;
            let (k, n) = if is_adamw {
                ("optim.AdamW", "AdamW")
            } else {
                ("optim.Adam", "Adam")
            };
            Ok(wrap_optim(Box::new(opt), k, n))
        }
        _ => Err(NyxError::type_error(format!(
            "{} is not an optimizer class",
            name_str
        ))),
    }
}

fn construct_format(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    match key {
        "formats.GgufFile" => Ok(wrap_gguf(GgufFile::new())),
        "formats.OnnxNode" => {
            let op = as_string(
                arg_at(args, 0, "OnnxNode")
                    .map_err(|_| NyxError::type_error("OnnxNode() missing 'op_type'"))?,
                "op_type",
            )?;
            let name = match args.get(1) {
                Some(v) => as_string(v, "name")?,
                None => String::new(),
            };
            let ins = match args.get(2) {
                Some(v) => value_to_string_vec(v, "inputs")?,
                None => Vec::new(),
            };
            let outs = match args.get(3) {
                Some(v) => value_to_string_vec(v, "outputs")?,
                None => Vec::new(),
            };
            let in_refs: Vec<&str> = ins.iter().map(|s| s.as_str()).collect();
            let out_refs: Vec<&str> = outs.iter().map(|s| s.as_str()).collect();
            Ok(wrap_onnx_node(OnnxNode::new(
                &op, &name, &in_refs, &out_refs,
            )))
        }
        "formats.OnnxModel" => {
            if let Some(first) = args.first() {
                match first {
                    Value::Bytes(_) | Value::ByteArray(_) => {
                        let b = bytes_arg(first, "bytes")?;
                        return Ok(wrap_onxx_model(OnnxModel::from_bytes(&b).map_err(nerr)?));
                    }
                    Value::Str(s) => {
                        if Path::new(&**s).exists() {
                            return Ok(wrap_onxx_model(OnnxModel::load(&**s).map_err(nerr)?));
                        }
                    }
                    _ => {}
                }
            }
            let mut m = OnnxModel {
                ir_version: 7,
                opset_version: 13,
                producer: "nyxo".to_string(),
                graph_name: "graph".to_string(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                initializers: Vec::new(),
                nodes: Vec::new(),
            };
            for (k, v) in kwargs {
                match k.as_str() {
                    "ir_version" => m.ir_version = as_i64(v, k)?,
                    "opset_version" => m.opset_version = as_i64(v, k)?,
                    "producer" => m.producer = as_string(v, k)?,
                    "graph_name" | "name" => m.graph_name = as_string(v, k)?,
                    _ => {}
                }
            }
            Ok(wrap_onxx_model(m))
        }
        _ => Err(NyxError::type_error(format!("cannot construct '{}'", key))),
    }
}

pub fn construct(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    if is_layer_key(key) {
        return Some(construct_layer(key, args, kwargs));
    }
    let res = match key {
        "nn.ModelConfig" => model_config_from_kwargs(args, kwargs).map(wrap_model_config),
        "nn.CausalLM" => (|| {
            let cfg = if let Some(first) = args.first() {
                if matches!(first, Value::None) {
                    model_config_from_kwargs(&[], kwargs)?
                } else {
                    let mut c = model_config_from_value(first)?;
                    apply_config_kwargs(&mut c, kwargs)?;
                    c
                }
            } else {
                model_config_from_kwargs(&[], kwargs)?
            };
            cfg.validate().map_err(nerr)?;
            let seed = match opt_arg(args, kwargs, 1, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => next_seed(),
            };
            let model = CausalLM::new(cfg, seed).map_err(nerr)?;
            Ok(wrap_model(model))
        })(),
        "nn.KvCache" => (|| {
            let n = match opt_arg(args, kwargs, 0, "num_layers") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "num_layers")?,
                _ => 1,
            };
            Ok(wrap_kvcache(KvCache::new(n)))
        })(),
        "nn.QuantConfig" => (|| {
            if let Some(first) = args.first() {
                if let Some(rc) = native_rc::<QuantConfigObj>(first) {
                    return Ok(wrap_quant_config(rc.cfg));
                }
            }
            let cfg = config_from_slot_args(args, kwargs, 0)?;
            Ok(wrap_quant_config(cfg))
        })(),
        "nn.InferKvCache" => (|| {
            let n = match opt_arg(args, kwargs, 0, "num_layers") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "num_layers")?,
                _ => 0,
            };
            Ok(wrap_infer_cache(InferKvCache::new(n)))
        })(),
        "nn.Tokenizer" => (|| {
            if args.is_empty() && kwargs.is_empty() {
                return Ok(wrap_tokenizer(Tokenizer::byte_level()));
            }
            if let Some(first) = args.first() {
                match first {
                    Value::Str(s) => {
                        let tok = if Path::new(&**s).exists() {
                            Tokenizer::load(&**s).map_err(nerr)?
                        } else {
                            Tokenizer::from_json_str(s).map_err(nerr)?
                        };
                        return Ok(wrap_tokenizer(tok));
                    }
                    Value::Dict(_) => {
                        let j = value_to_json(first)?;
                        if j.get("vocab").is_some() && j.get("merges").is_none() {
                            return Ok(wrap_tokenizer(
                                Tokenizer::from_json_str(&j.stringify()).map_err(nerr)?,
                            ));
                        }
                        if j.get("vocab").is_some() && j.get("model_type").is_some() {
                            return Ok(wrap_tokenizer(
                                Tokenizer::from_json_str(&j.stringify()).map_err(nerr)?,
                            ));
                        }
                    }
                    _ => {}
                }
            }
            let specials = match kwarg(kwargs, "specials") {
                Some(v) if !matches!(v, Value::None) => super::value_to_string_list(v, "specials")?,
                _ => Vec::new(),
            };
            let eos = match kwarg(kwargs, "eos") {
                Some(v) if !matches!(v, Value::None) => Some(as_string(v, "eos")?),
                _ => None,
            };
            let refs: Vec<&str> = specials.iter().map(|s| s.as_str()).collect();
            let tok = if refs.is_empty() && eos.is_none() {
                Tokenizer::byte_level()
            } else {
                Tokenizer::byte_level_with_special(&refs, eos.as_deref()).map_err(nerr)?
            };
            Ok(wrap_tokenizer(tok))
        })(),
        "nn.Dataset" => (|| {
            let tokens = value_to_u32_vec(
                opt_arg(args, kwargs, 0, "tokens").ok_or_else(|| {
                    NyxError::type_error("Dataset() missing required argument: 'tokens'")
                })?,
                "tokens",
            )?;
            let seq_len = as_usize(
                opt_arg(args, kwargs, 1, "seq_len").ok_or_else(|| {
                    NyxError::type_error("Dataset() missing required argument: 'seq_len'")
                })?,
                "seq_len",
            )?;
            Ok(wrap_dataset(
                CausalLmDataset::new(tokens, seq_len).map_err(nerr)?,
            ))
        })(),
        "nn.DataLoader" => (|| {
            let ds_v = opt_arg(args, kwargs, 0, "dataset").ok_or_else(|| {
                NyxError::type_error("DataLoader() missing required argument: 'dataset'")
            })?;
            let dataset = dataset_of(ds_v)?;
            let bs = as_usize(
                opt_arg(args, kwargs, 1, "batch_size").ok_or_else(|| {
                    NyxError::type_error("DataLoader() missing required argument: 'batch_size'")
                })?,
                "batch_size",
            )?;
            let shuffle = match opt_arg(args, kwargs, 2, "shuffle") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "shuffle")?,
                _ => true,
            };
            let seed = match opt_arg(args, kwargs, 3, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => 0,
            };
            let mut l = DataLoader::new(dataset, bs, shuffle, seed).map_err(nerr)?;
            if let Some(v) = kwarg(kwargs, "drop_last") {
                if !matches!(v, Value::None) {
                    l.drop_last = as_bool(v, "drop_last")?;
                }
            }
            Ok(wrap_dataloader(l))
        })(),
        "nn.GenerationConfig" => gen_config_from_args(args, kwargs).map(wrap_gen_config),
        "nn.TrainConfig" => train_config_from_kwargs(args, kwargs).map(wrap_train_config),
        "nn.Trainer" => (|| {
            let model_v = opt_arg(args, kwargs, 0, "model").ok_or_else(|| {
                NyxError::type_error("Trainer() missing required argument: 'model'")
            })?;
            let model = (*model_rc_of(model_v)?.borrow()).clone();
            let cfg = match opt_arg(args, kwargs, 1, "config") {
                Some(v) if !matches!(v, Value::None) => train_config_from_value(v)?,
                _ => train_config_from_kwargs(&[], kwargs)?,
            };
            let t = Trainer::new(model, cfg).map_err(nerr)?;
            Ok(wrap_trainer(t))
        })(),
        "optim.SGD" | "optim.Adam" | "optim.AdamW" => construct_optim(key, args, kwargs),
        "formats.OnnxModel" | "formats.OnnxNode" | "formats.GgufFile" => {
            construct_format(key, args, kwargs)
        }
        _ => return None,
    };
    Some(res)
}

// ---------------------------------------------------------------------------
// Static methods
// ---------------------------------------------------------------------------

fn static_tokenizer(name: &str, args: &[Value]) -> Result<Option<Value>, NyxError> {
    let v = match name {
        "byte_level" => wrap_tokenizer(Tokenizer::byte_level()),
        "byte_level_with_special" => {
            let specials = match args.first() {
                Some(v) => value_to_string_vec(v, "specials")?,
                None => Vec::new(),
            };
            let eos = match args.get(1) {
                Some(v) if !matches!(v, Value::None) => Some(as_string(v, "eos")?),
                _ => None,
            };
            let refs: Vec<&str> = specials.iter().map(|s| s.as_str()).collect();
            wrap_tokenizer(Tokenizer::byte_level_with_special(&refs, eos.as_deref()).map_err(nerr)?)
        }
        "train_bpe" => {
            let texts = value_to_string_vec(
                arg_at(args, 0, "train_bpe")
                    .map_err(|_| NyxError::type_error("train_bpe() missing 'texts'"))?,
                "texts",
            )?;
            let vocab_size = as_usize(
                arg_at(args, 1, "train_bpe")
                    .map_err(|_| NyxError::type_error("train_bpe() missing 'vocab_size'"))?,
                "vocab_size",
            )?;
            let specials = match args.get(2) {
                Some(v) if !matches!(v, Value::None) => value_to_string_vec(v, "specials")?,
                _ => Vec::new(),
            };
            let refs: Vec<&str> = specials.iter().map(|s| s.as_str()).collect();
            wrap_tokenizer(Tokenizer::train_bpe(&texts, vocab_size, &refs).map_err(nerr)?)
        }
        "load" => {
            let path = as_string(
                arg_at(args, 0, "load")
                    .map_err(|_| NyxError::type_error("Tokenizer.load() missing 'path'"))?,
                "path",
            )?;
            wrap_tokenizer(Tokenizer::load(&path).map_err(nerr)?)
        }
        "from_json_str" => {
            let s = as_string(
                arg_at(args, 0, "from_json_str")
                    .map_err(|_| NyxError::type_error("from_json_str() missing 'text'"))?,
                "text",
            )?;
            wrap_tokenizer(Tokenizer::from_json_str(&s).map_err(nerr)?)
        }
        "from_vocab_merges" => {
            let vocab = value_to_string_vec(
                arg_at(args, 0, "from_vocab_merges")
                    .map_err(|_| NyxError::type_error("from_vocab_merges() missing 'vocab'"))?,
                "vocab",
            )?;
            let merges_v = arg_at(args, 1, "from_vocab_merges")
                .map_err(|_| NyxError::type_error("from_vocab_merges() missing 'merges'"))?;
            let items = seq_items(merges_v).unwrap_or_default();
            let mut merges = Vec::with_capacity(items.len());
            for it in &items {
                let pair = seq_items(it).unwrap_or_default();
                if pair.len() != 2 {
                    return Err(NyxError::value_error(
                        "each merge must be a [left, right] pair",
                    ));
                }
                merges.push((as_string(&pair[0], "merge")?, as_string(&pair[1], "merge")?));
            }
            wrap_tokenizer(Tokenizer::from_vocab_merges(vocab, merges).map_err(nerr)?)
        }
        _ => return Ok(None),
    };
    Ok(Some(v))
}

pub fn static_call(
    key: &str,
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    let res = match key {
        "nn.Tokenizer" => match static_tokenizer(name, args) {
            Ok(Some(v)) => Ok(v),
            Ok(None) => return None,
            Err(e) => Err(e),
        },
        "nn.ModelConfig" if name == "tiny" => (|| {
            let vocab = as_usize(
                arg_at(args, 0, "tiny")
                    .map_err(|_| NyxError::type_error("ModelConfig.tiny() missing 'vocab_size'"))?,
                "vocab_size",
            )?;
            Ok(wrap_model_config(ModelConfig::tiny(vocab)))
        })(),
        "nn.ModelConfig" if name == "from_json" => (|| {
            let v = arg_at(args, 0, "from_json")?;
            Ok(wrap_model_config(model_config_from_value(v)?))
        })(),
        "nn.ModelConfig" if name == "from_hf_json" => (|| {
            let v = arg_at(args, 0, "from_hf_json")
                .map_err(|_| NyxError::type_error("ModelConfig.from_hf_json() missing 'config'"))?;
            let j = json_arg(v, "config")?;
            Ok(wrap_model_config(
                ModelConfig::from_hf_json(&j).map_err(nerr)?,
            ))
        })(),
        "nn.CausalLM" if name == "load" || name == "load_model" => (|| {
            let dir = as_string(
                arg_at(args, 0, "load")
                    .map_err(|_| NyxError::type_error("CausalLM.load() missing 'dir'"))?,
                "dir",
            )?;
            Ok(wrap_model(CausalLM::load(&dir).map_err(nerr)?))
        })(),
        "nn.CausalLM" if name == "load_hf" => (|| {
            let dir = as_string(
                arg_at(args, 0, "load_hf")
                    .map_err(|_| NyxError::type_error("CausalLM.load_hf() missing 'dir'"))?,
                "dir",
            )?;
            Ok(wrap_model(CausalLM::load_hf(&dir).map_err(nerr)?))
        })(),
        "nn.QuantConfig" if name == "int8_per_channel" => {
            Ok(wrap_quant_config(QuantConfig::int8_per_channel()))
        }
        "nn.QuantConfig" if name == "int8_affine_per_channel" => {
            Ok(wrap_quant_config(QuantConfig::int8_affine_per_channel()))
        }
        "nn.QuantConfig" if name == "int8_per_tensor" => {
            Ok(wrap_quant_config(QuantConfig::int8_per_tensor()))
        }
        "nn.QuantConfig" if name == "int4_group" => (|| {
            let g = as_usize(arg_at(args, 0, "int4_group")?, "group_size")?;
            Ok(wrap_quant_config(QuantConfig::int4_group(g)))
        })(),
        "nn.QuantConfig" if name == "int4_affine_group" => (|| {
            let g = as_usize(arg_at(args, 0, "int4_affine_group")?, "group_size")?;
            Ok(wrap_quant_config(QuantConfig::int4_affine_group(g)))
        })(),
        "nn.QuantConfig" if name == "from_label" => (|| {
            let label = as_string(arg_at(args, 0, "from_label")?, "label")?;
            Ok(wrap_quant_config(parse_quant_label(&label)?))
        })(),
        "nn.QuantizedTensor" if name == "from_tensor" => (|| {
            let t = tensor_arg(arg_at(args, 0, "from_tensor")?, "tensor")?;
            let cfg = config_from_slot_args(args, kwargs, 1)?;
            Q::quantize(&t, cfg).map(wrap_quantized).map_err(nerr)
        })(),
        "nn.InferKvCache" if name == "new" => (|| {
            let n = match args.first() {
                Some(v) => as_usize(v, "num_layers")?,
                None => 0,
            };
            Ok(wrap_infer_cache(InferKvCache::new(n)))
        })(),
        "nn.InferenceEngine" | "nn.QuantizedCausalLM"
            if name == "from_model" || name == "from_causal_lm" =>
        {
            (|| {
                let model_v = arg_at(args, 0, name).map_err(|_| {
                    NyxError::type_error(format!("InferenceEngine.{}() missing 'model'", name))
                })?;
                let rc = model_rc_of(model_v)?;
                let qc = optional_quant_config(args, kwargs, 1)?;
                let engine = CausalLMEngine::from_causal_lm(&rc.borrow(), qc).map_err(nerr)?;
                Ok(wrap_inference_engine(engine))
            })()
        }
        "nn.InferenceEngine" | "nn.QuantizedCausalLM" if name == "from_pretrained" => (|| {
            let dir = as_string(
                arg_at(args, 0, "from_pretrained").map_err(|_| {
                    NyxError::type_error("InferenceEngine.from_pretrained() missing 'dir'")
                })?,
                "dir",
            )?;
            let qc = optional_quant_config(args, kwargs, 1)?;
            Ok(wrap_inference_engine(
                CausalLMEngine::from_pretrained(&dir, qc).map_err(nerr)?,
            ))
        })(),
        "nn.InferenceEngine" | "nn.QuantizedCausalLM" if name == "from_hf_pretrained" => (|| {
            let dir = as_string(
                arg_at(args, 0, "from_hf_pretrained").map_err(|_| {
                    NyxError::type_error("InferenceEngine.from_hf_pretrained() missing 'dir'")
                })?,
                "dir",
            )?;
            let qc = optional_quant_config(args, kwargs, 1)?;
            let model = CausalLM::load_hf(&dir).map_err(nerr)?;
            let engine = CausalLMEngine::from_causal_lm(&model, qc).map_err(nerr)?;
            Ok(wrap_inference_engine(engine))
        })(
        ),
        "nn.KvCache" if name == "new" => {
            let n = match args.first() {
                Some(v) => as_usize(v, "num_layers"),
                None => Ok(1),
            };
            n.map(|n| wrap_kvcache(KvCache::new(n)))
        }
        "nn.GenerationConfig" if name == "greedy" => (|| {
            let n = match args.first() {
                Some(v) => as_usize(v, "max_new_tokens")?,
                None => 32,
            };
            Ok(wrap_gen_config(GenerationConfig::greedy(n)))
        })(),
        "nn.TrainConfig" if name == "from_json" => (|| {
            let v = arg_at(args, 0, "from_json")?;
            Ok(wrap_train_config(train_config_from_value(v)?))
        })(),
        "nn.Trainer" if name == "load_checkpoint" => (|| {
            let dir = as_string(
                arg_at(args, 0, "load_checkpoint")
                    .map_err(|_| NyxError::type_error("Trainer.load_checkpoint() missing 'dir'"))?,
                "dir",
            )?;
            Ok(wrap_trainer(Trainer::load_checkpoint(&dir).map_err(nerr)?))
        })(),
        "nn.Dataset" if name == "from_text" => (|| {
            let tok_v = arg_at(args, 0, "from_text")
                .map_err(|_| NyxError::type_error("Dataset.from_text() missing 'tokenizer'"))?;
            let tok = tokenizer_of(tok_v)?;
            let text = as_string(
                arg_at(args, 1, "from_text")
                    .map_err(|_| NyxError::type_error("Dataset.from_text() missing 'text'"))?,
                "text",
            )?;
            let seq_len = as_usize(
                arg_at(args, 2, "from_text")
                    .map_err(|_| NyxError::type_error("Dataset.from_text() missing 'seq_len'"))?,
                "seq_len",
            )?;
            let add_eos = match args.get(3) {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "add_eos")?,
                _ => true,
            };
            Ok(wrap_dataset(
                CausalLmDataset::from_text(&tok, &text, seq_len, add_eos).map_err(nerr)?,
            ))
        })(),
        "nn.Dataset" if name == "from_file" => (|| {
            let tok_v = arg_at(args, 0, "from_file")
                .map_err(|_| NyxError::type_error("Dataset.from_file() missing 'tokenizer'"))?;
            let tok = tokenizer_of(tok_v)?;
            let path = as_string(
                arg_at(args, 1, "from_file")
                    .map_err(|_| NyxError::type_error("Dataset.from_file() missing 'path'"))?,
                "path",
            )?;
            let seq_len = as_usize(
                arg_at(args, 2, "from_file")
                    .map_err(|_| NyxError::type_error("Dataset.from_file() missing 'seq_len'"))?,
                "seq_len",
            )?;
            let add_eos = match args.get(3) {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "add_eos")?,
                _ => true,
            };
            Ok(wrap_dataset(
                CausalLmDataset::from_file(&tok, &path, seq_len, add_eos).map_err(nerr)?,
            ))
        })(),
        "formats.GgufFile" if name == "load" => (|| {
            let path = as_string(
                arg_at(args, 0, "load")
                    .map_err(|_| NyxError::type_error("GgufFile.load() missing 'path'"))?,
                "path",
            )?;
            Ok(wrap_gguf(GgufFile::load(&path).map_err(nerr)?))
        })(),
        "formats.GgufFile" if name == "from_bytes" => (|| {
            let b = bytes_arg(
                arg_at(args, 0, "from_bytes")
                    .map_err(|_| NyxError::type_error("GgufFile.from_bytes() missing 'bytes'"))?,
                "bytes",
            )?;
            Ok(wrap_gguf(GgufFile::from_bytes(&b).map_err(nerr)?))
        })(),
        "formats.GgufFile" if name == "new" => Ok(wrap_gguf(GgufFile::new())),
        "formats.OnnxModel" if name == "load" => (|| {
            let path = as_string(
                arg_at(args, 0, "load")
                    .map_err(|_| NyxError::type_error("OnnxModel.load() missing 'path'"))?,
                "path",
            )?;
            Ok(wrap_onxx_model(OnnxModel::load(&path).map_err(nerr)?))
        })(),
        "formats.OnnxModel" if name == "from_bytes" => (|| {
            let b = bytes_arg(
                arg_at(args, 0, "from_bytes")
                    .map_err(|_| NyxError::type_error("OnnxModel.from_bytes() missing 'bytes'"))?,
                "bytes",
            )?;
            Ok(wrap_onxx_model(OnnxModel::from_bytes(&b).map_err(nerr)?))
        })(),
        "formats.OnnxModel" if name == "mlp" => build_onnx_mlp(args),
        "optim.SGD" | "optim.Adam" | "optim.AdamW" if name == "new" => {
            construct_optim(key, args, kwargs)
        }
        _ => return None,
    };
    Some(res)
}

fn build_onnx_mlp(args: &[Value]) -> Result<Value, NyxError> {
    let input_name = match args.first() {
        Some(v) if !matches!(v, Value::None) => as_string(v, "input_name")?,
        _ => "input".to_string(),
    };
    let input_dim = as_usize(
        arg_at(args, 1, "mlp")
            .map_err(|_| NyxError::type_error("OnnxModel.mlp() missing 'input_dim'"))?,
        "input_dim",
    )?;
    let layers_v = arg_at(args, 2, "mlp")
        .map_err(|_| NyxError::type_error("OnnxModel.mlp() missing 'layers'"))?;
    let items =
        seq_items(layers_v).ok_or_else(|| NyxError::type_error("mlp layers must be a list"))?;
    let mut layers: Vec<(Tensor, Option<Tensor>)> = Vec::with_capacity(items.len());
    for it in &items {
        if let Some(pair) = seq_items(it) {
            if pair.is_empty() || pair.len() > 2 {
                return Err(NyxError::value_error(
                    "each MLP layer must be [weight] or [weight, bias]",
                ));
            }
            let w = tensor_arg(&pair[0], "weight")?;
            let b = match pair.get(1) {
                Some(v) if !matches!(v, Value::None) => Some(tensor_arg(v, "bias")?),
                _ => None,
            };
            layers.push((w, b));
        } else {
            layers.push((tensor_arg(it, "weight")?, None));
        }
    }
    let activations: Vec<String> = match args.get(3) {
        Some(v) if !matches!(v, Value::None) => value_to_string_vec(v, "activations")?,
        _ => Vec::new(),
    };
    let refs: Vec<&str> = activations.iter().map(|s| s.as_str()).collect();
    let m = OnnxModel::mlp(&input_name, input_dim, &layers, &refs).map_err(nerr)?;
    Ok(wrap_onxx_model(m))
}

// ---------------------------------------------------------------------------
// Module functions
// ---------------------------------------------------------------------------

fn opt_rest(args: &[Value], n: usize) -> &[Value] {
    if args.len() > n {
        &args[n..]
    } else {
        &[]
    }
}

fn ignore_index_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
) -> Result<Option<i64>, NyxError> {
    match opt_arg(args, kwargs, idx, "ignore_index") {
        None | Some(Value::None) => Ok(None),
        Some(v) => Ok(Some(as_i64(v, "ignore_index")?)),
    }
}

fn reduction_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
) -> Result<String, NyxError> {
    match opt_arg(args, kwargs, idx, "reduction") {
        None | Some(Value::None) => Ok("mean".to_string()),
        Some(v) => as_string(v, "reduction"),
    }
}

fn text_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
) -> Result<Vec<String>, NyxError> {
    let v = req_arg(args, kwargs, idx, name, name)?;
    super::value_to_string_list(v, name)
}

fn bool_opt(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
    default: bool,
) -> Result<bool, NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        Some(v) if !matches!(v, Value::None) => as_bool(v, name),
        _ => Ok(default),
    }
}

fn split_tensors_and_path(
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<(String, Vec<(String, Tensor)>), NyxError> {
    let (a, b) = if args.len() >= 2 {
        (args[0].clone(), args[1].clone())
    } else if let (Some(p), Some(t)) = (kwarg(kwargs, "path"), kwarg(kwargs, "tensors")) {
        (p.clone(), t.clone())
    } else {
        return Err(NyxError::type_error("expected (path, tensors) arguments"));
    };
    if matches!(a, Value::Dict(_) | Value::List(_) | Value::Tuple(_)) {
        let tensors = tensors_from_dict(&a)?;
        let path = as_string(&b, "path")?;
        Ok((path, tensors))
    } else {
        let path = as_string(&a, "path")?;
        let tensors = tensors_from_dict(&b)?;
        Ok((path, tensors))
    }
}

pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let res = match name {
        // ---- losses ----
        "mse_loss" | "l1_loss" => (|| {
            let p = var_arg(req_arg(args, kwargs, 0, "pred", name)?, "pred")?;
            let t = var_arg(req_arg(args, kwargs, 1, "target", name)?, "target")?;
            let red = reduction_arg(args, kwargs, 2)?;
            let r = if name == "mse_loss" {
                losses::mse_loss(&p, &t, &red)
            } else {
                losses::l1_loss(&p, &t, &red)
            };
            r.map(wrap_var).map_err(nerr)
        })(),
        "cross_entropy_loss" | "softmax_cross_entropy_loss" | "nll_loss" => (|| {
            let logits = var_arg(req_arg(args, kwargs, 0, "input", name)?, "input")?;
            let targets = tensor_arg(req_arg(args, kwargs, 1, "targets", name)?, "targets")?;
            let ignore = ignore_index_arg(args, kwargs, 2)?;
            let red = reduction_arg(args, kwargs, 3)?;
            let r = if name == "nll_loss" {
                losses::nll_loss(&logits, &targets, ignore, &red)
            } else {
                losses::cross_entropy_loss(&logits, &targets, ignore, &red)
            };
            r.map(wrap_var).map_err(nerr)
        })(),
        "bce_with_logits_loss" => (|| {
            let logits = var_arg(req_arg(args, kwargs, 0, "logits", name)?, "logits")?;
            let targets = var_arg(req_arg(args, kwargs, 1, "targets", name)?, "targets")?;
            let red = reduction_arg(args, kwargs, 2)?;
            losses::bce_with_logits_loss(&logits, &targets, &red)
                .map(wrap_var)
                .map_err(nerr)
        })(),
        "binary_cross_entropy_loss" => (|| {
            let probs = var_arg(req_arg(args, kwargs, 0, "probs", name)?, "probs")?;
            let targets = var_arg(req_arg(args, kwargs, 1, "targets", name)?, "targets")?;
            let red = reduction_arg(args, kwargs, 2)?;
            let eps = match opt_arg(args, kwargs, 3, "eps") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "eps")?,
                _ => 1e-12,
            };
            losses::binary_cross_entropy_loss(&probs, &targets, &red, eps)
                .map(wrap_var)
                .map_err(nerr)
        })(),
        "accuracy" => (|| {
            let logits = tensor_arg(req_arg(args, kwargs, 0, "logits", name)?, "logits")?;
            let targets = tensor_arg(req_arg(args, kwargs, 1, "targets", name)?, "targets")?;
            Ok(Value::Float(
                losses::accuracy(&logits, &targets).map_err(nerr)?,
            ))
        })(),
        "perplexity" => (|| {
            let loss = as_f64(req_arg(args, kwargs, 0, "loss", name)?, "loss")?;
            Ok(Value::Float(losses::perplexity(loss)))
        })(),

        // ---- optimizer helpers ----
        "clip_grad_norm" | "clip_grad_value" => (|| {
            let params = collect_params(req_arg(args, kwargs, 0, "params", name)?)?;
            if name == "clip_grad_norm" {
                let max_norm = as_f64(req_arg(args, kwargs, 1, "max_norm", name)?, "max_norm")?;
                let total = O::clip_grad_norm(&params, max_norm).map_err(nerr)?;
                Ok(Value::Float(total))
            } else {
                let max_abs = as_f64(req_arg(args, kwargs, 1, "max_abs", name)?, "max_abs")?;
                O::clip_grad_value(&params, max_abs).map_err(nerr)?;
                Ok(Value::None)
            }
        })(),

        // ---- generation ----
        "generate" | "generate_greedy" => (|| {
            let model_v = req_arg(args, kwargs, 0, "model", name)?;
            let rc = model_rc_of(model_v)?;
            let tok_v = req_arg(args, kwargs, 1, "tokenizer", name)?;
            let tok_rc = native_rc::<TokenizerObj>(tok_v).ok_or_else(|| {
                NyxError::type_error("generate() expects a Tokenizer as second argument")
            })?;
            let prompt = as_string(req_arg(args, kwargs, 2, "prompt", name)?, "prompt")?;
            let mut cfg = if name == "generate_greedy" {
                let n = match opt_arg(args, kwargs, 3, "max_new_tokens") {
                    Some(v) if !matches!(v, Value::None) => as_usize(v, "max_new_tokens")?,
                    _ => 32,
                };
                GenerationConfig::greedy(n)
            } else {
                match opt_arg(args, kwargs, 3, "config") {
                    None | Some(Value::None) => GenerationConfig::default(),
                    Some(Value::Int(n)) if *n >= 0 => GenerationConfig::greedy(*n as usize),
                    Some(v) => gen_config_from_value(v)?,
                }
            };
            for (k, v) in kwargs {
                if matches!(k.as_str(), "model" | "tokenizer" | "prompt" | "config") {
                    continue;
                }
                if !matches!(v, Value::None) {
                    apply_gen_kwarg(&mut cfg, k, v)?;
                }
            }
            cfg.validate().map_err(nerr)?;
            let m = rc.borrow();
            let t = tok_rc.tok.borrow();
            let out = generate::generate(&m, &t, &prompt, &cfg, |_, _| {}).map_err(nerr)?;
            Ok(gen_output_to_value(&out))
        })(),

        // ---- tokenizers & data ----
        "load_tokenizer" => (|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            Ok(wrap_tokenizer(Tokenizer::load(&path).map_err(nerr)?))
        })(),
        "train_bpe" => (|| {
            let texts = text_arg(args, kwargs, 0, "texts")?;
            let vocab_size = as_usize(req_arg(args, kwargs, 1, "vocab_size", name)?, "vocab_size")?;
            let specials = match opt_arg(args, kwargs, 2, "specials") {
                Some(v) if !matches!(v, Value::None) => super::value_to_string_list(v, "specials")?,
                _ => Vec::new(),
            };
            let refs: Vec<&str> = specials.iter().map(|s| s.as_str()).collect();
            Ok(wrap_tokenizer(
                Tokenizer::train_bpe(&texts, vocab_size, &refs).map_err(nerr)?,
            ))
        })(),
        "split_tokens" => (|| {
            let tokens = value_to_u32_vec(req_arg(args, kwargs, 0, "tokens", name)?, "tokens")?;
            let seq_len = as_usize(req_arg(args, kwargs, 1, "seq_len", name)?, "seq_len")?;
            let val_fraction = match opt_arg(args, kwargs, 2, "val_fraction") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "val_fraction")?,
                _ => 0.0,
            };
            let (train_ds, val_ds) =
                nyx_nn::data::split_tokens(&tokens, seq_len, val_fraction).map_err(nerr)?;
            Ok(dict_of(vec![
                ("train", wrap_dataset(train_ds)),
                (
                    "val",
                    match val_ds {
                        Some(d) => wrap_dataset(d),
                        None => Value::None,
                    },
                ),
            ]))
        })(),

        // ---- model save / load ----
        "load_model" => (|| {
            let dir = as_string(req_arg(args, kwargs, 0, "dir", name)?, "dir")?;
            Ok(wrap_model(CausalLM::load(&dir).map_err(nerr)?))
        })(),
        "save_model" => (|| {
            let m = model_rc_of(req_arg(args, kwargs, 0, "model", name)?)?;
            let dir = as_string(req_arg(args, kwargs, 1, "dir", name)?, "dir")?;
            m.borrow().save(&dir).map_err(nerr)?;
            Ok(Value::str(&dir))
        })(),
        "load_checkpoint" => (|| {
            let dir = as_string(req_arg(args, kwargs, 0, "dir", name)?, "dir")?;
            Ok(wrap_trainer(Trainer::load_checkpoint(&dir).map_err(nerr)?))
        })(),

        // ---- safetensors ----
        "safetensors_save" => (|| {
            let (path, tensors) = split_tensors_and_path(args, kwargs)?;
            safetensors::save_file(&path, &tensors).map_err(nerr)?;
            Ok(Value::str(&path))
        })(),
        "safetensors_load" => (|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            let tensors = safetensors::load_file(&path).map_err(nerr)?;
            Ok(tensors_to_dict(tensors))
        })(),
        "safetensors_to_bytes" => (|| {
            let tensors = tensors_from_dict(req_arg(args, kwargs, 0, "tensors", name)?)?;
            let b = safetensors::to_bytes(&tensors).map_err(nerr)?;
            Ok(wrap_bytes(b))
        })(),
        "safetensors_from_bytes" => (|| {
            let b = bytes_arg(req_arg(args, kwargs, 0, "bytes", name)?, "bytes")?;
            let tensors = safetensors::from_bytes(&b).map_err(nerr)?;
            Ok(tensors_to_dict(tensors))
        })(),

        // ---- GGUF ----
        "gguf_load" => (|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            Ok(wrap_gguf(GgufFile::load(&path).map_err(nerr)?))
        })(),
        "gguf_from_bytes" => (|| {
            let b = bytes_arg(req_arg(args, kwargs, 0, "bytes", name)?, "bytes")?;
            Ok(wrap_gguf(GgufFile::from_bytes(&b).map_err(nerr)?))
        })(),
        "gguf_quantize_q8_0" => (|| {
            let t = tensor_arg(req_arg(args, kwargs, 0, "tensor", name)?, "tensor")?;
            Ok(wrap_bytes(
                nyx_nn::formats::gguf::quantize_q8_0(&t).map_err(nerr)?,
            ))
        })(),
        "gguf_dequantize_q8_0" => (|| {
            let b = bytes_arg(req_arg(args, kwargs, 0, "bytes", name)?, "bytes")?;
            let shape = as_shape(req_arg(args, kwargs, 1, "shape", name)?, "shape")?;
            Ok(wrap_tensor(
                nyx_nn::formats::gguf::dequantize_q8_0(&b, &shape).map_err(nerr)?,
            ))
        })(),
        "gguf_to_f32" => (|| {
            let t = tensor_arg(req_arg(args, kwargs, 0, "tensor", name)?, "tensor")?;
            Ok(wrap_tensor(nyx_nn::formats::gguf::to_f32(&t)))
        })(),

        // ---- ONNX ----
        "onnx_load" => (|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            Ok(wrap_onxx_model(OnnxModel::load(&path).map_err(nerr)?))
        })(),
        "onnx_from_bytes" => (|| {
            let b = bytes_arg(req_arg(args, kwargs, 0, "bytes", name)?, "bytes")?;
            Ok(wrap_onxx_model(OnnxModel::from_bytes(&b).map_err(nerr)?))
        })(),
        "onnx_mlp" => build_onnx_mlp(args),

        // ---- P4: quantization, attention, HF interop, inference engine ----
        "quantize" => (|| {
            let t = tensor_arg(req_arg(args, kwargs, 0, "tensor", name)?, "tensor")?;
            let cfg = config_from_slot_args(args, kwargs, 1)?;
            Q::quantize(&t, cfg).map(wrap_quantized).map_err(nerr)
        })(),
        "dequantize" => (|| {
            let rc = quantized_tensor_of(req_arg(args, kwargs, 0, "quantized", name)?, name)?;
            let t = rc.q.borrow().dequantize().map_err(nerr)?;
            Ok(wrap_tensor(t))
        })(),
        "quantized_matmul" => (|| {
            let x = tensor_arg(req_arg(args, kwargs, 0, "x", name)?, "x")?;
            let rc = quantized_tensor_of(
                req_arg(args, kwargs, 1, "weight", name)?,
                "quantized_matmul",
            )?;
            let bias = match opt_arg(args, kwargs, 2, "bias") {
                Some(v) if !matches!(v, Value::None) => Some(tensor_arg(v, "bias")?),
                _ => None,
            };
            let y = Q::quantized_matmul(&x, &rc.q.borrow(), bias.as_ref()).map_err(nerr)?;
            Ok(wrap_tensor(y))
        })(),
        "reference_attention" | "fused_attention" => (|| {
            let q = tensor_arg(req_arg(args, kwargs, 0, "q", name)?, "q")?;
            let k = tensor_arg(req_arg(args, kwargs, 1, "k", name)?, "k")?;
            let v = tensor_arg(req_arg(args, kwargs, 2, "v", name)?, "v")?;
            let causal = bool_opt(args, kwargs, 3, "causal", false)?;
            let start_pos = match opt_arg(args, kwargs, 4, "start_pos") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "start_pos")?,
                _ => 0,
            };
            let out = if name == "reference_attention" {
                reference_attention(&q, &k, &v, causal, start_pos)
            } else {
                fused_attention(&q, &k, &v, causal, start_pos)
            }
            .map_err(nerr)?;
            Ok(wrap_tensor(out))
        })(),
        "hf_to_nyxo_state_dict" | "nyxo_to_hf_state_dict" => (|| {
            let cfg = model_config_from_value(req_arg(args, kwargs, 0, "config", name)?)?;
            let tensors = tensors_from_dict(req_arg(args, kwargs, 1, "state_dict", name)?)?;
            let mapped = if name == "hf_to_nyxo_state_dict" {
                hf::hf_to_nyxo_state_dict(&cfg, &tensors)
            } else {
                hf::nyxo_to_hf_state_dict(&cfg, &tensors)
            }
            .map_err(nerr)?;
            Ok(tensors_to_dict(mapped))
        })(),
        "load_model_hf" => (|| {
            let dir = as_string(req_arg(args, kwargs, 0, "dir", name)?, "dir")?;
            Ok(wrap_model(CausalLM::load_hf(&dir).map_err(nerr)?))
        })(),
        "save_model_hf" => (|| {
            let m = model_rc_of(req_arg(args, kwargs, 0, "model", name)?)?;
            let dir = as_string(req_arg(args, kwargs, 1, "dir", name)?, "dir")?;
            m.borrow().save_hf(&dir).map_err(nerr)?;
            Ok(Value::str(&dir))
        })(),

        _ => return None,
    };
    Some(res)
}

// ---------------------------------------------------------------------------
// Module registration tables
// ---------------------------------------------------------------------------

pub fn nn_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Linear", "@nn.Linear"),
        ("Embedding", "@nn.Embedding"),
        ("LayerNorm", "@nn.LayerNorm"),
        ("RmsNorm", "@nn.RmsNorm"),
        ("BatchNorm1d", "@nn.BatchNorm1d"),
        ("BatchNorm", "@nn.BatchNorm1d"),
        ("ReLU", "@nn.ReLU"),
        ("Sigmoid", "@nn.Sigmoid"),
        ("Tanh", "@nn.Tanh"),
        ("SiLU", "@nn.SiLU"),
        ("GELU", "@nn.GELU"),
        ("Softmax", "@nn.Softmax"),
        ("Dropout", "@nn.Dropout"),
        ("Flatten", "@nn.Flatten"),
        ("Conv2d", "@nn.Conv2d"),
        ("MaxPool2d", "@nn.MaxPool2d"),
        ("AvgPool2d", "@nn.AvgPool2d"),
        ("Pool2d", "@nn.Pool2d"),
        ("RNN", "@nn.RNN"),
        ("LSTM", "@nn.LSTM"),
        ("MultiHeadAttention", "@nn.MultiHeadAttention"),
        ("MHA", "@nn.MultiHeadAttention"),
        ("GQA", "@nn.GQA"),
        ("TransformerBlock", "@nn.TransformerBlock"),
        ("Sequential", "@nn.Sequential"),
        ("Model", "@nn.Model"),
        ("Parameter", "@nn.Parameter"),
        ("ModelConfig", "@nn.ModelConfig"),
        ("CausalLM", "@nn.CausalLM"),
        ("KvCache", "@nn.KvCache"),
        ("Tokenizer", "@nn.Tokenizer"),
        ("Dataset", "@nn.Dataset"),
        ("DataLoader", "@nn.DataLoader"),
        ("GenerationConfig", "@nn.GenerationConfig"),
        ("TrainConfig", "@nn.TrainConfig"),
        ("Trainer", "@nn.Trainer"),
        ("QuantConfig", "@nn.QuantConfig"),
        ("QuantizedTensor", "@nn.QuantizedTensor"),
        ("QuantizedCausalLM", "@nn.QuantizedCausalLM"),
        ("InferenceEngine", "@nn.InferenceEngine"),
        ("InferKvCache", "@nn.InferKvCache"),
    ]
}

pub fn optim_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("SGD", "@optim.SGD"),
        ("Adam", "@optim.Adam"),
        ("AdamW", "@optim.AdamW"),
        ("clip_grad_norm", "clip_grad_norm"),
        ("clip_grad_value", "clip_grad_value"),
    ]
}

pub fn losses_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("mse_loss", "mse_loss"),
        ("l1_loss", "l1_loss"),
        ("cross_entropy_loss", "cross_entropy_loss"),
        ("nll_loss", "nll_loss"),
        ("bce_with_logits_loss", "bce_with_logits_loss"),
        ("binary_cross_entropy_loss", "binary_cross_entropy_loss"),
        ("softmax_cross_entropy_loss", "softmax_cross_entropy_loss"),
        ("accuracy", "accuracy"),
        ("perplexity", "perplexity"),
    ]
}

pub fn formats_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("OnnxModel", "@formats.OnnxModel"),
        ("OnnxNode", "@formats.OnnxNode"),
        ("GgufFile", "@formats.GgufFile"),
        ("safetensors_save", "safetensors_save"),
        ("safetensors_load", "safetensors_load"),
        ("safetensors_to_bytes", "safetensors_to_bytes"),
        ("safetensors_from_bytes", "safetensors_from_bytes"),
        ("gguf_load", "gguf_load"),
        ("gguf_from_bytes", "gguf_from_bytes"),
        ("gguf_quantize_q8_0", "gguf_quantize_q8_0"),
        ("gguf_dequantize_q8_0", "gguf_dequantize_q8_0"),
        ("gguf_to_f32", "gguf_to_f32"),
        ("onnx_load", "onnx_load"),
        ("onnx_from_bytes", "onnx_from_bytes"),
        ("onnx_mlp", "onnx_mlp"),
    ]
}

pub fn api_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("mse_loss", "mse_loss"),
        ("l1_loss", "l1_loss"),
        ("cross_entropy_loss", "cross_entropy_loss"),
        ("nll_loss", "nll_loss"),
        ("bce_with_logits_loss", "bce_with_logits_loss"),
        ("binary_cross_entropy_loss", "binary_cross_entropy_loss"),
        ("softmax_cross_entropy_loss", "softmax_cross_entropy_loss"),
        ("accuracy", "accuracy"),
        ("perplexity", "perplexity"),
        ("clip_grad_norm", "clip_grad_norm"),
        ("clip_grad_value", "clip_grad_value"),
        ("generate", "generate"),
        ("generate_greedy", "generate_greedy"),
        ("load_tokenizer", "load_tokenizer"),
        ("train_bpe", "train_bpe"),
        ("split_tokens", "split_tokens"),
        ("load_model", "load_model"),
        ("save_model", "save_model"),
        ("load_checkpoint", "load_checkpoint"),
        ("safetensors_save", "safetensors_save"),
        ("safetensors_load", "safetensors_load"),
        ("safetensors_to_bytes", "safetensors_to_bytes"),
        ("safetensors_from_bytes", "safetensors_from_bytes"),
        ("gguf_load", "gguf_load"),
        ("gguf_from_bytes", "gguf_from_bytes"),
        ("gguf_quantize_q8_0", "gguf_quantize_q8_0"),
        ("gguf_dequantize_q8_0", "gguf_dequantize_q8_0"),
        ("gguf_to_f32", "gguf_to_f32"),
        ("onnx_load", "onnx_load"),
        ("onnx_from_bytes", "onnx_from_bytes"),
        ("onnx_mlp", "onnx_mlp"),
        ("quantize", "quantize"),
        ("dequantize", "dequantize"),
        ("quantized_matmul", "quantized_matmul"),
        ("reference_attention", "reference_attention"),
        ("fused_attention", "fused_attention"),
        ("hf_to_nyxo_state_dict", "hf_to_nyxo_state_dict"),
        ("nyxo_to_hf_state_dict", "nyxo_to_hf_state_dict"),
        ("load_model_hf", "load_model_hf"),
        ("save_model_hf", "save_model_hf"),
    ]
}
