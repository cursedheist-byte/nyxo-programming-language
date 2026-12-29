//! High-level `nyxo.ai` API: the four-line AI workflow built directly on the
//! native tensor engine, autograd, layers, optimizers and formats.
//!
//! ```text
//! import nyxo.ai as ai
//! model = ai.Sequential([ai.Dense(4, 32), ai.GELU(), ai.Dense(32, 3)])
//! model.compile(optimizer=ai.AdamW(lr=0.01), loss=ai.CrossEntropy())
//! data = ai.Dataset.from_csv("iris.csv", target="label")
//! history = model.fit(data, epochs=20, batch_size=16)
//! ```
//!
//! Every object created here is an ordinary native instance; the heavy lifting
//! happens in `spec.rs` (optimizer/loss specs), `dataset.rs` (data),
//! `train.rs` (compile/fit/evaluate/predict/checkpoints) and `device.rs`.

pub mod dataset;
pub mod device;
pub mod media;
pub mod spec;
pub mod train;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use super::{
    agents, graph, method_value, native_rc, nn, tensor,
};
use crate::interp::Interp;
use crate::value::{Dict, NyxError, Value};

use dataset::{dataset_method, dataset_rc, static_dataset, wrap_dataset};
use spec::{
    construct_loss_spec, construct_opt_spec, LossKind, LossSpecObj, OptKind, OptSpecObj,
};

/// Submodule namespaces exported by `nyxo.ai` (and aliased under `nyxo.*`).
pub const SUBMODULES: &[&str] = &[
    "tensor",
    "autograd",
    "nn",
    "optim",
    "losses",
    "data",
    "models",
    "inference",
    "agents",
    "vector",
    "train",
    "device",
    "graph",
    "formats",
    "vision",
    "audio",
    "video",
];

/// Names of the items directly on `nyxo.ai`.
pub fn ai_items() -> Vec<(&'static str, &'static str)> {
    vec![
        // Layers (high-level shortcuts for native layer constructors)
        ("Sequential", "@nn.Sequential"),
        ("Dense", "@nn.Linear"),
        ("Linear", "@nn.Linear"),
        ("Embedding", "@nn.Embedding"),
        ("LayerNorm", "@nn.LayerNorm"),
        ("BatchNorm1d", "@nn.BatchNorm1d"),
        ("BatchNorm", "@nn.BatchNorm1d"),
        ("RMSNorm", "@nn.RmsNorm"),
        ("RmsNorm", "@nn.RmsNorm"),
        ("ReLU", "@nn.ReLU"),
        ("Sigmoid", "@nn.Sigmoid"),
        ("Tanh", "@nn.Tanh"),
        ("SiLU", "@nn.SiLU"),
        ("GELU", "@nn.GELU"),
        ("Softmax", "@nn.Softmax"),
        ("Dropout", "@nn.Dropout"),
        ("Flatten", "@nn.Flatten"),
        ("Conv2D", "@nn.Conv2d"),
        ("Conv2d", "@nn.Conv2d"),
        ("MaxPool2D", "@nn.MaxPool2d"),
        ("MaxPool2d", "@nn.MaxPool2d"),
        ("AvgPool2D", "@nn.AvgPool2d"),
        ("AvgPool2d", "@nn.AvgPool2d"),
        ("RNN", "@nn.RNN"),
        ("LSTM", "@nn.LSTM"),
        ("MultiHeadAttention", "@nn.MultiHeadAttention"),
        ("MHA", "@nn.MultiHeadAttention"),
        ("GQA", "@nn.GQA"),
        ("TransformerBlock", "@nn.TransformerBlock"),
        ("Model", "@nn.Model"),
        ("Parameter", "@nn.Parameter"),
        // Models / inference objects
        ("ModelConfig", "@nn.ModelConfig"),
        ("CausalLM", "@nn.CausalLM"),
        ("KvCache", "@nn.KvCache"),
        ("Tokenizer", "@nn.Tokenizer"),
        ("GenerationConfig", "@nn.GenerationConfig"),
        ("TrainConfig", "@nn.TrainConfig"),
        ("Trainer", "@nn.Trainer"),
        ("QuantConfig", "@nn.QuantConfig"),
        ("QuantizedCausalLM", "@nn.QuantizedCausalLM"),
        ("InferenceEngine", "@nn.InferenceEngine"),
        ("InferKvCache", "@nn.InferKvCache"),
        // Optimizer specs (configuration for model.compile)
        ("SGD", "@nyxo.SGD"),
        ("Adam", "@nyxo.Adam"),
        ("AdamW", "@nyxo.AdamW"),
        // Loss specs (configuration for model.compile)
        ("CrossEntropy", "@nyxo.CrossEntropy"),
        ("CrossEntropyLoss", "@nyxo.CrossEntropy"),
        ("SoftmaxCrossEntropy", "@nyxo.SoftmaxCrossEntropy"),
        ("NLL", "@nyxo.NLL"),
        ("NLLLoss", "@nyxo.NLL"),
        ("MSE", "@nyxo.MSE"),
        ("MSELoss", "@nyxo.MSE"),
        ("MAE", "@nyxo.MAE"),
        ("L1Loss", "@nyxo.MAE"),
        ("MAELoss", "@nyxo.MAE"),
        ("BCEWithLogits", "@nyxo.BCEWithLogits"),
        ("BCEWithLogitsLoss", "@nyxo.BCEWithLogits"),
        ("BinaryCrossEntropy", "@nyxo.BinaryCrossEntropy"),
        ("BinaryCrossEntropyLoss", "@nyxo.BinaryCrossEntropy"),
        ("Huber", "@nyxo.Huber"),
        ("HuberLoss", "@nyxo.Huber"),
        // Data
        ("Dataset", "@nyxo.Dataset"),
        // Model persistence
        ("load_model", "nyxo_load_model"),
        ("save_model", "nyxo_save_model"),
    ]
}

/// Items of a named submodule of `nyxo.ai`.
pub fn sub_items(name: &str) -> Option<Vec<(&'static str, &'static str)>> {
    let items: Vec<(&'static str, &'static str)> = match name {
        "tensor" => tensor::api_items(),
        "autograd" => tensor::autograd_items(),
        "nn" => {
            let mut v = nn::nn_items();
            v.extend(nn::api_items());
            v
        }
        "optim" => nn::optim_items(),
        "losses" => nn::losses_items(),
        "data" => vec![
            ("Dataset", "@nyxo.Dataset"),
            ("TensorDataset", "@nyxo.Dataset"),
        ],
        "models" => vec![
            ("Sequential", "@nn.Sequential"),
            ("Dense", "@nn.Linear"),
            ("Linear", "@nn.Linear"),
            ("MultiHeadAttention", "@nn.MultiHeadAttention"),
            ("MHA", "@nn.MultiHeadAttention"),
            ("GQA", "@nn.GQA"),
            ("TransformerBlock", "@nn.TransformerBlock"),
            ("Model", "@nn.Model"),
            ("CausalLM", "@nn.CausalLM"),
            ("ModelConfig", "@nn.ModelConfig"),
            ("load_model", "nyxo_load_model"),
            ("save_model", "nyxo_save_model"),
        ],
        "inference" => vec![
            ("generate", "generate"),
            ("generate_greedy", "generate_greedy"),
            ("CausalLM", "@nn.CausalLM"),
            ("KvCache", "@nn.KvCache"),
            ("InferKvCache", "@nn.InferKvCache"),
            ("InferenceEngine", "@nn.InferenceEngine"),
            ("QuantConfig", "@nn.QuantConfig"),
            ("QuantizedCausalLM", "@nn.QuantizedCausalLM"),
        ],
        "agents" => agents::api_items(),
        "vector" => agents::api_items()
            .into_iter()
            .filter(|(public, _)| {
                matches!(
                    *public,
                    "HashingEmbedder"
                        | "VectorIndex"
                        | "Retriever"
                        | "MemoryStore"
                        | "Document"
                        | "DocumentStream"
                        | "documents_from_json"
                        | "chunk_text"
                        | "chunk_documents"
                        | "tokenize_words"
                        | "batch_documents"
                        | "load_json_file"
                        | "parse_jsonl"
                        | "load_jsonl_file"
                        | "parse_csv"
                        | "load_csv_file"
                        | "normalize_whitespace"
                        | "preprocess_text"
                )
            })
            .collect(),
        "train" => vec![
            ("clip_grad_norm", "clip_grad_norm"),
            ("clip_grad_value", "clip_grad_value"),
            ("Trainer", "@nn.Trainer"),
            ("TrainConfig", "@nn.TrainConfig"),
            ("DataLoader", "@nn.DataLoader"),
        ],
        "device" => device::items(),
        "graph" => graph::api_items(),
        "formats" => nn::formats_items(),
        "vision" | "audio" | "video" => media::items(name)?,
        _ => return None,
    };
    Some(items)
}

/// True for `nyxo`, `nyxo.ai`, `nyxo.<sub>` and `nyxo.ai.<sub>`.
pub fn is_module(name: &str) -> bool {
    if name == "nyxo" || name == "nyxo.ai" {
        return true;
    }
    if let Some(rest) = name.strip_prefix("nyxo.ai.") {
        return SUBMODULES.contains(&rest);
    }
    if let Some(rest) = name.strip_prefix("nyxo.") {
        return SUBMODULES.contains(&rest);
    }
    false
}

thread_local! {
    static NYXO_MODULES: RefCell<HashMap<String, Value>> = RefCell::new(HashMap::new());
}

fn submodule(name: &str) -> Option<Value> {
    let items = sub_items(name)?;
    let mut d = Dict::new();
    for (public, dispatch) in items {
        d.insert(Value::str(public), super::entry_value(public, dispatch));
    }
    d.insert(Value::str("__nyx_module__"), Value::Bool(true));
    Some(Value::Dict(Rc::new(RefCell::new(d))))
}

fn build_module(name: &str) -> Option<Value> {
    if name == "nyxo" {
        let mut d = Dict::new();
        d.insert(Value::str("__nyx_module__"), Value::Bool(true));
        d.insert(Value::str("__name__"), Value::str("nyxo"));
        if let Some(ai) = module_for("nyxo.ai") {
            d.insert(Value::str("ai"), ai);
        }
        for sub in SUBMODULES {
            if let Some(v) = submodule(sub) {
                d.insert(Value::str(sub), v);
            }
        }
        return Some(Value::Dict(Rc::new(RefCell::new(d))));
    }
    if name == "nyxo.ai" {
        let mut d = Dict::new();
        d.insert(Value::str("__nyx_module__"), Value::Bool(true));
        d.insert(Value::str("__name__"), Value::str("nyxo.ai"));
        for (public, dispatch) in ai_items() {
            d.insert(
                Value::str(public),
                super::entry_value(public, dispatch),
            );
        }
        for sub in SUBMODULES {
            if let Some(v) = submodule(sub) {
                d.insert(Value::str(sub), v);
            }
        }
        return Some(Value::Dict(Rc::new(RefCell::new(d))));
    }
    let rest = name
        .strip_prefix("nyxo.ai.")
        .or_else(|| name.strip_prefix("nyxo."))?;
    submodule(rest)
}

/// Cached namespace for `nyxo`, `nyxo.ai`, `nyxo.<sub>` or `nyxo.ai.<sub>`.
pub fn module_for(name: &str) -> Option<Value> {
    NYXO_MODULES.with(|m| {
        if let Some(v) = m.borrow().get(name) {
            return Some(v.clone());
        }
        let built = build_module(name)?;
        m.borrow_mut().insert(name.to_string(), built.clone());
        Some(built)
    })
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Attribute lookup on `nyxo.*` payloads (specs, datasets).
pub fn get_attr(value: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    if let Some(rc) = native_rc::<OptSpecObj>(value) {
        let s = rc.as_ref();
        return Some(Ok(match name {
            "kind" => Value::str(s.kind.name()),
            "lr" => Value::Float(s.lr),
            "weight_decay" => Value::Float(s.weight_decay),
            "momentum" => Value::Float(s.momentum),
            "dampening" => Value::Float(s.dampening),
            "nesterov" => Value::Bool(s.nesterov),
            "beta1" => Value::Float(s.beta1),
            "beta2" => Value::Float(s.beta2),
            "eps" => Value::Float(s.eps),
            "betas" => Value::tuple(vec![Value::Float(s.beta1), Value::Float(s.beta2)]),
            "__repr__" | "__str__" | "to_dict" | "summary" => {
                return Some(Ok(method_value(value, name)))
            }
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'{}' object has no attribute '{}'",
                    s.kind.name(),
                    name
                ))))
            }
        }));
    }
    if let Some(rc) = native_rc::<LossSpecObj>(value) {
        let s = rc.as_ref();
        return Some(Ok(match name {
            "kind" => Value::str(s.kind.name()),
            "reduction" => Value::str(&s.reduction),
            "ignore_index" => match s.ignore_index {
                Some(i) => Value::Int(i),
                None => Value::None,
            },
            "eps" => Value::Float(s.eps),
            "delta" => Value::Float(s.delta),
            "label_smoothing" => Value::Float(s.label_smoothing),
            "__repr__" | "__str__" | "to_dict" | "summary" => {
                return Some(Ok(method_value(value, name)))
            }
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'{}' object has no attribute '{}'",
                    s.kind.name(),
                    name
                ))))
            }
        }));
    }
    if dataset_rc(value).is_some() {
        return dataset::dataset_get_attr(value, name);
    }
    if let Some(r) = media::get_attr(value, name) {
        return Some(r);
    }
    None
}

/// Method call on `nyxo.*` payloads.  `args[0]` is the receiver.
pub fn call_method(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let recv = args.first()?;
    if let Some(rc) = native_rc::<OptSpecObj>(recv) {
        let s = rc.as_ref();
        let res = match name {
            "__repr__" | "__str__" | "summary" => Ok(Value::str(&format!("ai.{}", s.summary()))),
            "to_dict" => Ok(super::json_to_value(&s.to_json())),
            _ => Err(NyxError::attribute_error(format!(
                "{} has no method '{}'",
                s.kind.name(),
                name
            ))),
        };
        return Some(res);
    }
    if let Some(rc) = native_rc::<LossSpecObj>(recv) {
        let s = rc.as_ref();
        let res = match name {
            "__repr__" | "__str__" | "summary" => Ok(Value::str(&format!("ai.{}", s.summary()))),
            "to_dict" => Ok(super::json_to_value(&s.to_json())),
            _ => Err(NyxError::attribute_error(format!(
                "{} has no method '{}'",
                s.kind.name(),
                name
            ))),
        };
        return Some(res);
    }
    if let Some(rc) = dataset_rc(recv) {
        let ds = rc.ds.borrow().clone();
        return Some(dataset_method(name, &ds, &args[1..], kwargs));
    }
    if let Some(r) = media::call_method(name, args, kwargs) {
        return Some(r);
    }
    None
}

/// Static method call on a `nyxo.*` class (`Dataset.from_csv(...)`).
pub fn static_call(
    key: &str,
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    if key == "nyxo.Dataset" {
        return Some(static_dataset(name, args, kwargs).and_then(|v| {
            v.ok_or_else(|| {
                NyxError::attribute_error(format!("Dataset has no static method '{}'", name))
            })
        }));
    }
    if let Some(r) = media::static_call(key, name, args, kwargs) {
        return Some(r);
    }
    None
}

/// Construction of `nyxo.*` native types.
pub fn construct(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    if let Some(r) = media::construct(key, args, kwargs) {
        return Some(r);
    }
    match key {
        "nyxo.SGD" => Some(construct_opt_spec(OptKind::Sgd, args, kwargs)),
        "nyxo.Adam" => Some(construct_opt_spec(OptKind::Adam, args, kwargs)),
        "nyxo.AdamW" => Some(construct_opt_spec(OptKind::AdamW, args, kwargs)),
        "nyxo.CrossEntropy" => {
            Some(construct_loss_spec(LossKind::CrossEntropy, args, kwargs))
        }
        "nyxo.SoftmaxCrossEntropy" => Some(construct_loss_spec(
            LossKind::SoftmaxCrossEntropy,
            args,
            kwargs,
        )),
        "nyxo.NLL" => Some(construct_loss_spec(LossKind::NLL, args, kwargs)),
        "nyxo.MSE" => Some(construct_loss_spec(LossKind::MSE, args, kwargs)),
        "nyxo.MAE" => Some(construct_loss_spec(LossKind::MAE, args, kwargs)),
        "nyxo.BCEWithLogits" => Some(construct_loss_spec(LossKind::BCEWithLogits, args, kwargs)),
        "nyxo.BinaryCrossEntropy" => Some(construct_loss_spec(
            LossKind::BinaryCrossEntropy,
            args,
            kwargs,
        )),
        "nyxo.Huber" => Some(construct_loss_spec(LossKind::Huber, args, kwargs)),
        "nyxo.Dataset" => Some(dataset::construct_dataset(args, kwargs)),
        _ => None,
    }
}

/// Module-level function calls for `nyxo.*` (model persistence, device info).
pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    if let Some(r) = train::call_fn(name, args, kwargs, interp) {
        return Some(r);
    }
    if let Some(r) = device::call_fn(name, args, kwargs, interp) {
        return Some(r);
    }
    media::call_fn(name, args, kwargs)
}

/// Re-exported so `train.rs` can wrap datasets without importing dataset
/// internals.
#[allow(dead_code)]
pub(crate) fn wrap_dataset_value(ds: dataset::Dataset) -> Value {
    wrap_dataset(ds)
}
