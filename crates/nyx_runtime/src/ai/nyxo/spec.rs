//! Optimizer and loss specifications for the high-level `nyxo.ai` API.
//!
//! A spec is the *configuration* handed to `model.compile(...)`.  The real
//! optimizer is built against the model's parameters by the training loop, so
//! `ai.AdamW(lr=0.001)` carries no parameters of its own.

use nyx_autograd::ops as A;
use nyx_autograd::Var;
use nyx_json::Json;
use nyx_nn::layers::Parameter;
use nyx_nn::optim::{AdamW, Optimizer, Sgd};
use nyx_tensor::ops as T;
use nyx_tensor::{CompareKind, Tensor};

use super::super::{aerr, as_bool, as_f64, as_i64, as_string, kwarg, nerr, opt_arg};
use crate::value::{NyxError, Value};

fn finite(v: &Value, what: &str) -> Result<f64, NyxError> {
    let x = as_f64(v, what)?;
    if !x.is_finite() {
        return Err(NyxError::value_error(format!(
            "{} must be a finite number",
            what
        )));
    }
    Ok(x)
}

fn opt_finite(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
    default: f64,
) -> Result<f64, NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        Some(v) if !matches!(v, Value::None) => finite(v, name),
        _ => Ok(default),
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

// ---------------------------------------------------------------------------
// Optimizer specs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptKind {
    Sgd,
    Adam,
    AdamW,
}

impl OptKind {
    pub fn name(self) -> &'static str {
        match self {
            OptKind::Sgd => "SGD",
            OptKind::Adam => "Adam",
            OptKind::AdamW => "AdamW",
        }
    }
    pub fn key(self) -> &'static str {
        match self {
            OptKind::Sgd => "sgd",
            OptKind::Adam => "adam",
            OptKind::AdamW => "adamw",
        }
    }
    pub fn from_key(s: &str) -> Option<Self> {
        match s {
            "sgd" | "SGD" => Some(OptKind::Sgd),
            "adam" | "Adam" => Some(OptKind::Adam),
            "adamw" | "AdamW" => Some(OptKind::AdamW),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OptSpecObj {
    pub kind: OptKind,
    pub lr: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
}

impl OptSpecObj {
    pub fn new(kind: OptKind) -> Self {
        OptSpecObj {
            kind,
            lr: 0.001,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    /// Build the concrete optimizer over `params`.
    pub fn build(&self, params: Vec<Parameter>) -> Result<Box<dyn Optimizer>, NyxError> {
        if params.is_empty() {
            return Err(NyxError::value_error(
                "model has no trainable parameters; add layers with weights before fitting",
            ));
        }
        let opt: Box<dyn Optimizer> = match self.kind {
            OptKind::Sgd => Box::new(
                Sgd::with_options(
                    params,
                    self.lr,
                    self.momentum,
                    self.dampening,
                    self.weight_decay,
                    self.nesterov,
                )
                .map_err(nerr)?,
            ),
            OptKind::Adam => Box::new(
                AdamW::with_options(
                    params,
                    self.lr,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    self.weight_decay,
                    false,
                    "adam",
                )
                .map_err(nerr)?,
            ),
            OptKind::AdamW => Box::new(
                AdamW::with_options(
                    params,
                    self.lr,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    self.weight_decay,
                    true,
                    "adamw",
                )
                .map_err(nerr)?,
            ),
        };
        Ok(opt)
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("kind", Json::str(self.kind.key()));
        o.set("lr", Json::float(self.lr));
        o.set("weight_decay", Json::float(self.weight_decay));
        match self.kind {
            OptKind::Sgd => {
                o.set("momentum", Json::float(self.momentum));
                o.set("dampening", Json::float(self.dampening));
                o.set("nesterov", Json::Bool(self.nesterov));
            }
            OptKind::Adam | OptKind::AdamW => {
                o.set("beta1", Json::float(self.beta1));
                o.set("beta2", Json::float(self.beta2));
                o.set("eps", Json::float(self.eps));
            }
        }
        o
    }

    pub fn from_json(j: &Json) -> Result<Self, NyxError> {
        let kind_s = j
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| NyxError::value_error("optimizer config is missing 'kind'"))?;
        let kind = OptKind::from_key(kind_s)
            .ok_or_else(|| NyxError::value_error(format!("unknown optimizer '{}'", kind_s)))?;
        let mut s = OptSpecObj::new(kind);
        if let Some(v) = j.get("lr").and_then(|v| v.as_f64()) {
            s.lr = v;
        }
        if let Some(v) = j.get("weight_decay").and_then(|v| v.as_f64()) {
            s.weight_decay = v;
        }
        if let Some(v) = j.get("momentum").and_then(|v| v.as_f64()) {
            s.momentum = v;
        }
        if let Some(v) = j.get("dampening").and_then(|v| v.as_f64()) {
            s.dampening = v;
        }
        if let Some(v) = j.get("nesterov").and_then(|v| v.as_bool()) {
            s.nesterov = v;
        }
        if let Some(v) = j.get("beta1").and_then(|v| v.as_f64()) {
            s.beta1 = v;
        }
        if let Some(v) = j.get("beta2").and_then(|v| v.as_f64()) {
            s.beta2 = v;
        }
        if let Some(v) = j.get("eps").and_then(|v| v.as_f64()) {
            s.eps = v;
        }
        s.validate()?;
        Ok(s)
    }

    pub fn validate(&self) -> Result<(), NyxError> {
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(NyxError::value_error(format!(
                "lr must be a finite number > 0, got {}",
                self.lr
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(NyxError::value_error(format!(
                "weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        match self.kind {
            OptKind::Sgd => {
                if !(self.momentum.is_finite() && (0.0..1.0).contains(&self.momentum)) {
                    return Err(NyxError::value_error(format!(
                        "momentum must be in [0, 1), got {}",
                        self.momentum
                    )));
                }
                if !(self.dampening.is_finite() && (0.0..1.0).contains(&self.dampening)) {
                    return Err(NyxError::value_error(format!(
                        "dampening must be in [0, 1), got {}",
                        self.dampening
                    )));
                }
                if self.nesterov && (self.momentum <= 0.0 || self.dampening != 0.0) {
                    return Err(NyxError::value_error(
                        "Nesterov momentum requires momentum > 0 and dampening == 0",
                    ));
                }
            }
            OptKind::Adam | OptKind::AdamW => {
                if !(self.beta1.is_finite() && (0.0..1.0).contains(&self.beta1)) {
                    return Err(NyxError::value_error(format!(
                        "beta1 must be in [0, 1), got {}",
                        self.beta1
                    )));
                }
                if !(self.beta2.is_finite() && (0.0..1.0).contains(&self.beta2)) {
                    return Err(NyxError::value_error(format!(
                        "beta2 must be in [0, 1), got {}",
                        self.beta2
                    )));
                }
                if !(self.eps.is_finite() && self.eps > 0.0) {
                    return Err(NyxError::value_error(format!(
                        "eps must be finite and > 0, got {}",
                        self.eps
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn summary(&self) -> String {
        match self.kind {
            OptKind::Sgd => format!(
                "SGD(lr={}, momentum={}, weight_decay={})",
                self.lr, self.momentum, self.weight_decay
            ),
            OptKind::Adam => format!(
                "Adam(lr={}, betas=({}, {}), eps={}, weight_decay={})",
                self.lr, self.beta1, self.beta2, self.eps, self.weight_decay
            ),
            OptKind::AdamW => format!(
                "AdamW(lr={}, betas=({}, {}), eps={}, weight_decay={})",
                self.lr, self.beta1, self.beta2, self.eps, self.weight_decay
            ),
        }
    }
}

pub fn construct_opt_spec(
    kind: OptKind,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let fname = kind.name();
    if let Some(params) = kwarg(kwargs, "params") {
        let _ = params;
        return Err(NyxError::type_error(format!(
            "ai.{}() is a compile-time optimizer spec and takes no 'params'; use nyxo.optim.{} \
             for a parameter-bound optimizer, or pass ai.{}(lr=...) to model.compile()",
            fname, fname, fname
        )));
    }
    if args.len() > 1 {
        return Err(NyxError::type_error(format!(
            "{}() takes at most one positional argument (lr), got {}",
            fname,
            args.len()
        )));
    }
    let mut s = OptSpecObj::new(kind);
    reject_unknown(
        kwargs,
        match kind {
            OptKind::Sgd => &["lr", "momentum", "dampening", "weight_decay", "nesterov"],
            OptKind::Adam | OptKind::AdamW => {
                &["lr", "betas", "beta1", "beta2", "eps", "weight_decay"]
            }
        },
        fname,
    )?;
    let lr_default = s.lr;
    s.lr = opt_finite(args, kwargs, 0, "lr", lr_default)?;
    match kind {
        OptKind::Sgd => {
            s.momentum = opt_finite(args, kwargs, 1, "momentum", 0.0)?;
            s.dampening = opt_finite(args, kwargs, 2, "dampening", 0.0)?;
            s.weight_decay = opt_finite(args, kwargs, 3, "weight_decay", 0.0)?;
            if let Some(v) = kwarg(kwargs, "nesterov") {
                if !matches!(v, Value::None) {
                    s.nesterov = as_bool(v, "nesterov")?;
                }
            }
        }
        OptKind::Adam | OptKind::AdamW => {
            if let Some(v) = kwarg(kwargs, "betas") {
                let xs = super::super::value_to_f64_list(v, "betas")?;
                if xs.len() != 2 {
                    return Err(NyxError::value_error("betas must be a pair (beta1, beta2)"));
                }
                s.beta1 = xs[0];
                s.beta2 = xs[1];
            }
            if let Some(v) = kwarg(kwargs, "beta1") {
                if !matches!(v, Value::None) {
                    s.beta1 = finite(v, "beta1")?;
                }
            }
            if let Some(v) = kwarg(kwargs, "beta2") {
                if !matches!(v, Value::None) {
                    s.beta2 = finite(v, "beta2")?;
                }
            }
            s.eps = opt_finite(args, kwargs, 1, "eps", 1e-8)?;
            let wd_default = if kind == OptKind::AdamW { 0.01 } else { 0.0 };
            s.weight_decay = opt_finite(args, kwargs, 2, "weight_decay", wd_default)?;
        }
    }
    s.validate()?;
    let key: &'static str = match kind {
        OptKind::Sgd => "nyxo.SGD",
        OptKind::Adam => "nyxo.Adam",
        OptKind::AdamW => "nyxo.AdamW",
    };
    Ok(super::super::new_native(
        key,
        fname,
        "nyxo.ai",
        std::rc::Rc::new(s),
    ))
}

// ---------------------------------------------------------------------------
// Loss specs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossKind {
    CrossEntropy,
    SoftmaxCrossEntropy,
    NLL,
    MSE,
    MAE,
    BCEWithLogits,
    BinaryCrossEntropy,
    Huber,
}

impl LossKind {
    pub fn name(self) -> &'static str {
        match self {
            LossKind::CrossEntropy => "CrossEntropy",
            LossKind::SoftmaxCrossEntropy => "SoftmaxCrossEntropy",
            LossKind::NLL => "NLL",
            LossKind::MSE => "MSE",
            LossKind::MAE => "MAE",
            LossKind::BCEWithLogits => "BCEWithLogits",
            LossKind::BinaryCrossEntropy => "BinaryCrossEntropy",
            LossKind::Huber => "Huber",
        }
    }
    pub fn key(self) -> &'static str {
        match self {
            LossKind::CrossEntropy => "cross_entropy",
            LossKind::SoftmaxCrossEntropy => "softmax_cross_entropy",
            LossKind::NLL => "nll",
            LossKind::MSE => "mse",
            LossKind::MAE => "mae",
            LossKind::BCEWithLogits => "bce_with_logits",
            LossKind::BinaryCrossEntropy => "binary_cross_entropy",
            LossKind::Huber => "huber",
        }
    }
    pub fn from_key(s: &str) -> Option<Self> {
        Some(match s {
            "cross_entropy" | "CrossEntropy" | "categorical_crossentropy" => LossKind::CrossEntropy,
            "softmax_cross_entropy" => LossKind::SoftmaxCrossEntropy,
            "nll" | "NLL" | "nll_loss" => LossKind::NLL,
            "mse" | "MSE" | "mse_loss" | "mean_squared_error" => LossKind::MSE,
            "mae" | "MAE" | "l1" | "l1_loss" | "mean_absolute_error" => LossKind::MAE,
            "bce_with_logits" | "BCEWithLogits" | "binary_crossentropy" => LossKind::BCEWithLogits,
            "binary_cross_entropy" => LossKind::BinaryCrossEntropy,
            "huber" | "Huber" => LossKind::Huber,
            _ => return None,
        })
    }
    /// True when the loss consumes integer class indices (`[N, C]` logits,
    /// `[N]` int64 targets).
    pub fn uses_class_targets(self) -> bool {
        matches!(
            self,
            LossKind::CrossEntropy | LossKind::SoftmaxCrossEntropy | LossKind::NLL
        )
    }
    pub fn is_binary(self) -> bool {
        matches!(self, LossKind::BCEWithLogits | LossKind::BinaryCrossEntropy)
    }
}

#[derive(Clone, Debug)]
pub struct LossSpecObj {
    pub kind: LossKind,
    pub reduction: String,
    pub ignore_index: Option<i64>,
    pub eps: f64,
    pub delta: f64,
    pub label_smoothing: f64,
}

impl LossSpecObj {
    pub fn new(kind: LossKind) -> Self {
        LossSpecObj {
            kind,
            reduction: "mean".to_string(),
            ignore_index: None,
            eps: 1e-12,
            delta: 1.0,
            label_smoothing: 0.0,
        }
    }
    pub fn validate(&self) -> Result<(), NyxError> {
        if !matches!(self.reduction.as_str(), "mean" | "sum" | "none") {
            return Err(NyxError::value_error(format!(
                "reduction must be 'mean', 'sum' or 'none', got '{}'",
                self.reduction
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0 && self.eps < 0.5) {
            return Err(NyxError::value_error(format!(
                "eps must be in (0, 0.5), got {}",
                self.eps
            )));
        }
        if !(self.delta.is_finite() && self.delta > 0.0) {
            return Err(NyxError::value_error(format!(
                "delta must be finite and > 0, got {}",
                self.delta
            )));
        }
        if !(self.label_smoothing.is_finite() && (0.0..=1.0).contains(&self.label_smoothing)) {
            return Err(NyxError::value_error(format!(
                "label_smoothing must be in [0, 1], got {}",
                self.label_smoothing
            )));
        }
        if self.label_smoothing > 0.0
            && !matches!(
                self.kind,
                LossKind::CrossEntropy | LossKind::SoftmaxCrossEntropy
            )
        {
            return Err(NyxError::value_error(format!(
                "label_smoothing is only supported by CrossEntropy/SoftmaxCrossEntropy, not {}",
                self.kind.name()
            )));
        }
        Ok(())
    }
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("kind", Json::str(self.kind.key()));
        o.set("reduction", Json::str(&self.reduction));
        if let Some(i) = self.ignore_index {
            o.set("ignore_index", Json::Int(i));
        }
        o.set("eps", Json::float(self.eps));
        o.set("delta", Json::float(self.delta));
        if self.label_smoothing > 0.0 {
            o.set("label_smoothing", Json::float(self.label_smoothing));
        }
        o
    }
    pub fn from_json(j: &Json) -> Result<Self, NyxError> {
        let ks = j
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| NyxError::value_error("loss config is missing 'kind'"))?;
        let kind = LossKind::from_key(ks)
            .ok_or_else(|| NyxError::value_error(format!("unknown loss '{}'", ks)))?;
        let mut s = LossSpecObj::new(kind);
        if let Some(v) = j.get("reduction").and_then(|v| v.as_str()) {
            s.reduction = v.to_string();
        }
        if let Some(v) = j.get("ignore_index").and_then(|v| v.as_i64()) {
            s.ignore_index = Some(v);
        }
        if let Some(v) = j.get("eps").and_then(|v| v.as_f64()) {
            s.eps = v;
        }
        if let Some(v) = j.get("delta").and_then(|v| v.as_f64()) {
            s.delta = v;
        }
        if let Some(v) = j.get("label_smoothing").and_then(|v| v.as_f64()) {
            s.label_smoothing = v;
        }
        s.validate()?;
        Ok(s)
    }
    pub fn summary(&self) -> String {
        if self.label_smoothing > 0.0 {
            format!(
                "{}(reduction='{}', label_smoothing={})",
                self.kind.name(),
                self.reduction,
                self.label_smoothing
            )
        } else {
            format!("{}(reduction='{}')", self.kind.name(), self.reduction)
        }
    }
}

pub fn construct_loss_spec(
    kind: LossKind,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let fname = kind.name();
    let mut s = LossSpecObj::new(kind);
    reject_unknown(
        kwargs,
        &[
            "reduction",
            "ignore_index",
            "eps",
            "delta",
            "label_smoothing",
        ],
        fname,
    )?;
    if let Some(v) = opt_arg(args, kwargs, 0, "reduction") {
        if !matches!(v, Value::None) {
            s.reduction = as_string(v, "reduction")?;
        }
    }
    if let Some(v) = kwarg(kwargs, "ignore_index") {
        if !matches!(v, Value::None) {
            s.ignore_index = Some(as_i64(v, "ignore_index")?);
        }
    }
    s.eps = opt_finite(args, kwargs, 1, "eps", 1e-12)?;
    s.delta = opt_finite(args, kwargs, 2, "delta", 1.0)?;
    if let Some(v) = kwarg(kwargs, "label_smoothing") {
        if !matches!(v, Value::None) {
            s.label_smoothing = as_f64(v, "label_smoothing")?;
        }
    }
    s.validate()?;
    let key: &'static str = match kind {
        LossKind::CrossEntropy => "nyxo.CrossEntropy",
        LossKind::SoftmaxCrossEntropy => "nyxo.SoftmaxCrossEntropy",
        LossKind::NLL => "nyxo.NLL",
        LossKind::MSE => "nyxo.MSE",
        LossKind::MAE => "nyxo.MAE",
        LossKind::BCEWithLogits => "nyxo.BCEWithLogits",
        LossKind::BinaryCrossEntropy => "nyxo.BinaryCrossEntropy",
        LossKind::Huber => "nyxo.Huber",
    };
    Ok(super::super::new_native(
        key,
        fname,
        "nyxo.ai",
        std::rc::Rc::new(s),
    ))
}

/// Build a loss spec from a string name or an existing spec value.
pub fn loss_spec_from_value(v: &Value) -> Result<LossSpecObj, NyxError> {
    if let Some(rc) = super::super::native_rc::<LossSpecObj>(v) {
        return Ok((*rc).clone());
    }
    if let Value::Str(s) = v {
        let kind = LossKind::from_key(s).ok_or_else(|| {
            NyxError::value_error(format!(
                "unknown loss '{}'; expected one of cross_entropy, mse, mae, bce_with_logits, \
                 binary_cross_entropy, nll, huber or a loss object such as ai.CrossEntropy()",
                s
            ))
        })?;
        return Ok(LossSpecObj::new(kind));
    }
    Err(NyxError::type_error(format!(
        "loss must be a loss object (e.g. ai.CrossEntropy()) or a loss name, got '{}'",
        v.type_name()
    )))
}

/// Build an optimizer spec from a string name or an existing spec value.
pub fn opt_spec_from_value(v: &Value) -> Result<OptSpecObj, NyxError> {
    if let Some(rc) = super::super::native_rc::<OptSpecObj>(v) {
        return Ok((*rc).clone());
    }
    if let Value::Str(s) = v {
        let kind = OptKind::from_key(s).ok_or_else(|| {
            NyxError::value_error(format!(
                "unknown optimizer '{}'; expected 'adam', 'adamw' or 'sgd' or a spec object \
                 such as ai.AdamW(lr=0.001)",
                s
            ))
        })?;
        return Ok(OptSpecObj::new(kind));
    }
    Err(NyxError::type_error(format!(
        "optimizer must be a spec object (e.g. ai.AdamW(lr=0.001)) or an optimizer name, got '{}'",
        v.type_name()
    )))
}

fn require_float_var<'a>(pred: &'a Var, what: &str) -> Result<&'a Var, NyxError> {
    if !pred.dtype().is_float() {
        return Err(NyxError::type_error(format!(
            "{} expects floating-point predictions, got {}",
            what,
            pred.dtype().name()
        )));
    }
    Ok(pred)
}

/// Shape-compatible regression/binary target as a float variable.
fn float_target_for(pred: &Var, target: &Tensor, what: &str) -> Result<Var, NyxError> {
    let mut t = target.clone();
    let ps = pred.shape();
    let mut ts = t.shape().to_vec();
    if ps.len() == 2 && ps[1] == 1 && ts.len() == 1 && ts[0] == ps[0] {
        t = t.reshape(&[ps[0], 1]).map_err(terr_)?;
        ts = vec![ps[0], 1];
    }
    if ts != ps {
        return Err(NyxError::value_error(format!(
            "{} shape mismatch: prediction {:?} vs target {:?}",
            what, ps, ts
        )));
    }
    if t.dtype() != pred.dtype() {
        t = t.cast(pred.dtype());
    }
    Ok(Var::leaf(t))
}

fn terr_(e: nyx_tensor::TensorError) -> NyxError {
    super::super::terr(e)
}

fn check_finite_targets(y: &Tensor, what: &str) -> Result<(), NyxError> {
    if y.dtype().is_float() {
        for v in y.to_vec_f64() {
            if !v.is_finite() {
                return Err(NyxError::value_error(format!(
                    "{} target contains a non-finite value",
                    what
                )));
            }
        }
    }
    Ok(())
}

fn huber_elementwise(pred: &Var, target: &Var, delta: f64) -> Result<Var, NyxError> {
    let diff = A::sub(pred, target).map_err(aerr)?;
    let abs = A::abs(&diff).map_err(aerr)?;
    let quad = A::mul_scalar(&A::mul(&diff, &diff).map_err(aerr)?, 0.5).map_err(aerr)?;
    let half_delta = 0.5 * delta;
    let lin = A::mul_scalar(
        &A::sub(&abs, &Var::leaf(Tensor::scalar(half_delta, abs.dtype()))).map_err(aerr)?,
        delta,
    )
    .map_err(aerr)?;
    // Constant 0/1 mask from the detached values: gradient flows through the
    // selected branch only, which is exactly the Huber derivative.
    let abs_t = abs.data();
    let mask_bool = T::compare_scalar(&abs_t, delta, CompareKind::Le).map_err(terr_)?;
    let mask = mask_bool.cast(abs.dtype());
    let not_mask =
        T::sub_scalar(&T::mul_scalar(&mask, -1.0).map_err(terr_)?, -1.0).map_err(terr_)?;
    let a = A::mul(&quad, &Var::leaf(mask)).map_err(aerr)?;
    let b = A::mul(&lin, &Var::leaf(not_mask)).map_err(aerr)?;
    A::add(&a, &b).map_err(aerr)
}

fn reduce_result(elem: &Var, reduction: &str) -> Result<Var, NyxError> {
    match reduction {
        "mean" => A::mean_all(elem).map_err(aerr),
        "sum" => A::sum_all(elem).map_err(aerr),
        "none" => Ok(elem.clone()),
        other => Err(NyxError::value_error(format!(
            "unsupported loss reduction '{}'",
            other
        ))),
    }
}

/// Normalise class-loss inputs: `[N, C]` logits with `[N]` targets, or token
/// logits `[B, T, C]` with `[B, T]` targets (flattened to `[B*T, C]`/`[B*T]`).
fn flatten_class_loss_inputs(
    pred: &Var,
    y: &Tensor,
    what: &str,
    expect: &str,
    y_name: &str,
) -> Result<(Var, Tensor), NyxError> {
    if pred.ndim() < 2 {
        return Err(NyxError::value_error(format!(
            "{} expects {}; got prediction shape {:?}",
            what,
            expect,
            pred.shape()
        )));
    }
    let ps = pred.shape();
    let leading: Vec<usize> = ps[..ps.len() - 1].to_vec();
    if y.shape() != leading.as_slice() {
        return Err(NyxError::value_error(format!(
            "{} expects {} matching the logits' leading dimensions {:?}, got {:?}",
            what,
            y_name,
            leading,
            y.shape()
        )));
    }
    if !y.dtype().is_int() {
        return Err(NyxError::type_error(format!(
            "{} expects integer class targets, got {}; cast the labels to int or use a \
             regression loss",
            what,
            y.dtype().name()
        )));
    }
    let rows: usize = leading.iter().product();
    let classes = ps[ps.len() - 1];
    let p2 = if pred.ndim() == 2 {
        pred.clone()
    } else {
        pred.reshape(&[rows, classes])
            .map_err(|e| NyxError::value_error(format!("{}: {}", what, e)))?
    };
    let y2 = if y.ndim() == 1 {
        y.clone()
    } else {
        y.reshape(&[rows]).map_err(terr_)?
    };
    Ok((p2, y2))
}

/// Compute the scalar (or per-element, for `reduction="none"`) loss variable
/// for `pred` against dataset-style target `y`.
pub fn compute_loss(spec: &LossSpecObj, pred: &Var, y: &Tensor) -> Result<Var, NyxError> {
    let what = spec.kind.name();
    require_float_var(pred, what)?;
    let loss = match spec.kind {
        LossKind::CrossEntropy | LossKind::SoftmaxCrossEntropy => {
            let (p2, y2) = flatten_class_loss_inputs(
                pred,
                y,
                what,
                "logits [N, C] (or token logits [B, T, C])",
                "integer targets [N] (or [B, T])",
            )?;
            nyx_nn::losses::cross_entropy_loss_smoothed(
                &p2,
                &y2,
                spec.ignore_index,
                &spec.reduction,
                spec.label_smoothing,
            )
            .map_err(nerr)?
        }
        LossKind::NLL => {
            let (p2, y2) = flatten_class_loss_inputs(
                pred,
                y,
                what,
                "log-probabilities [N, C] (or [B, T, C])",
                "integer targets [N] (or [B, T])",
            )?;
            nyx_nn::losses::nll_loss(&p2, &y2, spec.ignore_index, &spec.reduction).map_err(nerr)?
        }
        LossKind::MSE => {
            let t = float_target_for(pred, y, what)?;
            check_finite_targets(&t.data(), what)?;
            nyx_nn::losses::mse_loss(pred, &t, &spec.reduction).map_err(nerr)?
        }
        LossKind::MAE => {
            let t = float_target_for(pred, y, what)?;
            check_finite_targets(&t.data(), what)?;
            nyx_nn::losses::l1_loss(pred, &t, &spec.reduction).map_err(nerr)?
        }
        LossKind::BCEWithLogits => {
            let t = float_target_for(pred, y, what)?;
            check_finite_targets(&t.data(), what)?;
            for v in t.data().to_vec_f64() {
                if !(0.0..=1.0).contains(&v) {
                    return Err(NyxError::value_error(
                        "BCEWithLogits targets must lie in [0, 1]",
                    ));
                }
            }
            nyx_nn::losses::bce_with_logits_loss(pred, &t, &spec.reduction).map_err(nerr)?
        }
        LossKind::BinaryCrossEntropy => {
            let t = float_target_for(pred, y, what)?;
            check_finite_targets(&t.data(), what)?;
            for v in pred.data().to_vec_f64() {
                if v < 0.0 || v > 1.0 || !v.is_finite() {
                    return Err(NyxError::value_error(
                        "BinaryCrossEntropy expects probabilities in [0, 1]",
                    ));
                }
            }
            nyx_nn::losses::binary_cross_entropy_loss(pred, &t, &spec.reduction, spec.eps)
                .map_err(nerr)?
        }
        LossKind::Huber => {
            let t = float_target_for(pred, y, what)?;
            check_finite_targets(&t.data(), what)?;
            let elem = huber_elementwise(pred, &t, spec.delta)?;
            reduce_result(&elem, &spec.reduction)?
        }
    };
    Ok(loss)
}

/// Classification / regression metric on detached predictions.
pub fn compute_metric(
    name: &str,
    pred: &Tensor,
    y: &Tensor,
    loss: &LossSpecObj,
) -> Result<Option<f64>, NyxError> {
    match name {
        "accuracy" | "acc" => match loss.kind {
            LossKind::CrossEntropy | LossKind::SoftmaxCrossEntropy | LossKind::NLL => {
                if pred.ndim() < 2 || !y.dtype().is_int() {
                    return Err(NyxError::value_error(
                        "accuracy metric expects logits [N, C] (or [B, T, C]) and integer \
                         targets [N] (or [B, T])",
                    ));
                }
                let ps = pred.shape();
                let leading = &ps[..ps.len() - 1];
                if y.shape() != leading {
                    return Err(NyxError::value_error(format!(
                        "accuracy metric shape mismatch: logits {:?} vs targets {:?}",
                        pred.shape(),
                        y.shape()
                    )));
                }
                if pred.ndim() == 2 {
                    return Ok(Some(nyx_nn::losses::accuracy(pred, y).map_err(nerr)?));
                }
                let rows: usize = leading.iter().product();
                let classes = ps[ps.len() - 1];
                let p2 = pred.reshape(&[rows, classes]).map_err(terr_)?;
                let y2 = y.reshape(&[rows]).map_err(terr_)?;
                Ok(Some(nyx_nn::losses::accuracy(&p2, &y2).map_err(nerr)?))
            }
            LossKind::BCEWithLogits | LossKind::BinaryCrossEntropy => {
                // Accept [N] or [N, 1] logits/probabilities against [N] targets.
                let p = if pred.ndim() == 2 && pred.shape()[1] == 1 {
                    pred.reshape(&[pred.shape()[0]]).map_err(terr_)?
                } else {
                    pred.clone()
                };
                let t = if y.ndim() == 2 && y.shape()[1] == 1 {
                    y.reshape(&[y.shape()[0]]).map_err(terr_)?
                } else {
                    y.clone()
                };
                if p.ndim() != 1 || t.ndim() != 1 || p.shape()[0] != t.shape()[0] {
                    return Err(NyxError::value_error(format!(
                        "binary accuracy expects [N] predictions and targets, got {:?} and {:?}",
                        pred.shape(),
                        y.shape()
                    )));
                }
                let ps = p.to_vec_f64();
                let ts = t.to_vec_f64();
                let mut correct = 0usize;
                for (a, b) in ps.iter().zip(ts.iter()) {
                    let predicted: f64 = if loss.kind == LossKind::BCEWithLogits {
                        if *a >= 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    } else if *a >= 0.5 {
                        1.0
                    } else {
                        0.0
                    };
                    let truth: f64 = if *b >= 0.5 { 1.0 } else { 0.0 };
                    if (predicted - truth).abs() < 1e-12 {
                        correct += 1;
                    }
                }
                if ps.is_empty() {
                    return Err(NyxError::value_error("accuracy on empty batch"));
                }
                Ok(Some(correct as f64 / ps.len() as f64))
            }
            _ => Err(NyxError::value_error(
                "accuracy metric requires a classification loss (cross-entropy or binary \
                 cross-entropy)",
            )),
        },
        "mae" | "l1" => {
            let p = pred.to_vec_f64();
            let t = y.to_vec_f64();
            if p.len() != t.len() || p.is_empty() {
                return Err(NyxError::value_error(format!(
                    "mae metric shape mismatch: prediction {:?} vs target {:?}",
                    pred.shape(),
                    y.shape()
                )));
            }
            let sum: f64 = p.iter().zip(t.iter()).map(|(a, b)| (a - b).abs()).sum();
            Ok(Some(sum / p.len() as f64))
        }
        "mse" => {
            let p = pred.to_vec_f64();
            let t = y.to_vec_f64();
            if p.len() != t.len() || p.is_empty() {
                return Err(NyxError::value_error(format!(
                    "mse metric shape mismatch: prediction {:?} vs target {:?}",
                    pred.shape(),
                    y.shape()
                )));
            }
            let sum: f64 = p.iter().zip(t.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
            Ok(Some(sum / p.len() as f64))
        }
        other => Err(NyxError::value_error(format!(
            "unknown metric '{}'; supported metrics: accuracy, mae, mse",
            other
        ))),
    }
}

pub fn metric_names_from_value(
    v: Option<&Value>,
    _loss: &LossSpecObj,
) -> Result<Option<Vec<String>>, NyxError> {
    match v {
        None | Some(Value::None) => Ok(None),
        Some(Value::Str(s)) => Ok(Some(vec![s.to_string()])),
        Some(Value::List(_)) | Some(Value::Tuple(_)) => {
            let names = super::super::value_to_string_list(v.unwrap(), "metrics")?;
            Ok(Some(names))
        }
        Some(other) => Err(NyxError::type_error(format!(
            "metrics must be a list of metric names or a single name, got '{}'",
            other.type_name()
        ))),
    }
}

pub fn default_metrics(loss: &LossSpecObj) -> Vec<String> {
    if loss.kind.uses_class_targets() || loss.kind.is_binary() {
        vec!["accuracy".to_string()]
    } else {
        vec!["mae".to_string()]
    }
}
