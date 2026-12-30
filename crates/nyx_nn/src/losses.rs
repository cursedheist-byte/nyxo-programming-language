//! Loss functions built on the autograd operations.

use nyx_autograd::ops as A;
use nyx_autograd::Var;
use nyx_tensor::{ops as T, Tensor};

use crate::{NnError, Result};

fn reduce(loss: Var, count: usize, reduction: &str) -> Result<Var> {
    match reduction {
        "mean" => {
            if count == 0 {
                return Err(NnError::Invalid(
                    "cannot take the mean of an empty loss tensor".to_string(),
                ));
            }
            Ok(A::div_scalar(&loss, count as f64)?)
        }
        "sum" => Ok(loss),
        "none" => Ok(loss),
        other => Err(NnError::Invalid(format!(
            "unsupported loss reduction '{}' (expected 'mean', 'sum' or 'none')",
            other
        ))),
    }
}

fn sum_or_elementwise(loss: &Var, reduction: &str) -> Result<Var> {
    match reduction {
        "mean" | "sum" => Ok(A::sum_all(loss)?),
        "none" => Ok(loss.clone()),
        other => Err(NnError::Invalid(format!(
            "unsupported loss reduction '{}' (expected 'mean', 'sum' or 'none')",
            other
        ))),
    }
}

/// Mean squared error between same-shape predictions and targets.
///
/// Delegates to the fused autograd primitive (single graph node and single-pass
/// backward for contiguous CPU F32 tensors; generic fallback otherwise).
pub fn mse_loss(pred: &Var, target: &Var, reduction: &str) -> Result<Var> {
    if !matches!(reduction, "mean" | "sum" | "none") {
        return Err(NnError::Invalid(format!(
            "unsupported loss reduction '{}' (expected 'mean', 'sum' or 'none')",
            reduction
        )));
    }
    if reduction == "mean" && pred.numel() == 0 {
        return Err(NnError::Invalid(
            "cannot take the mean of an empty loss tensor".to_string(),
        ));
    }
    Ok(A::mse_loss(pred, target, reduction)?)
}

/// Mean absolute error.
pub fn l1_loss(pred: &Var, target: &Var, reduction: &str) -> Result<Var> {
    if pred.shape() != target.shape() {
        return Err(NnError::Shape(format!(
            "l1_loss shape mismatch: {:?} vs {:?}",
            pred.shape(),
            target.shape()
        )));
    }
    let diff = A::sub(pred, target)?;
    let s = sum_or_elementwise(&A::abs(&diff)?, reduction)?;
    reduce(s, pred.numel(), reduction)
}

/// Cross-entropy from raw logits `[N, C]` with integer targets `[N]`.
pub fn cross_entropy_loss(
    logits: &Var,
    targets: &Tensor,
    ignore_index: Option<i64>,
    reduction: &str,
) -> Result<Var> {
    if !matches!(reduction, "mean" | "sum" | "none") {
        return Err(NnError::Invalid(format!(
            "unsupported loss reduction '{}' (expected 'mean', 'sum' or 'none')",
            reduction
        )));
    }
    if reduction == "none" {
        // Elementwise NLL: -log_softmax(logits)[n, target[n]].
        let lp = A::log_softmax(logits, -1)?;
        let classes = lp.shape()[1];
        let (w, _valid) = A::nll_weights(targets, classes, ignore_index)?;
        let wv = Var::leaf(w.cast(lp.dtype()));
        let picked = A::sum_axis(&A::mul(&lp, &wv)?, 1, false)?;
        return Ok(A::mul_scalar(&picked, -1.0)?);
    }
    // nll_loss already supports mean/sum reductions.
    Ok(A::cross_entropy(logits, targets, ignore_index, reduction)?)
}

/// Cross-entropy with label smoothing (`eps` in `[0, 1]`).
///
/// With `K` classes the smoothed target is `q = (1 - eps) * one_hot(t) + eps / K`,
/// so the per-sample loss is `(1 - eps) * NLL + eps * mean_k(-log_softmax_k)`.
/// Ignored samples contribute nothing and are excluded from the `"mean"`
/// denominator.  `eps == 0.0` delegates to [`cross_entropy_loss`].
pub fn cross_entropy_loss_smoothed(
    logits: &Var,
    targets: &Tensor,
    ignore_index: Option<i64>,
    reduction: &str,
    label_smoothing: f64,
) -> Result<Var> {
    if !label_smoothing.is_finite() || !(0.0..=1.0).contains(&label_smoothing) {
        return Err(NnError::Invalid(format!(
            "label_smoothing must be in [0, 1], got {}",
            label_smoothing
        )));
    }
    if label_smoothing == 0.0 {
        return cross_entropy_loss(logits, targets, ignore_index, reduction);
    }
    if !matches!(reduction, "mean" | "sum" | "none") {
        return Err(NnError::Invalid(format!(
            "unsupported loss reduction '{}' (expected 'mean', 'sum' or 'none')",
            reduction
        )));
    }
    let shape = logits.shape();
    if shape.len() != 2 {
        return Err(NnError::Shape(format!(
            "cross_entropy expects [N, C] logits, got {:?}",
            shape
        )));
    }
    let (n, classes) = (shape[0], shape[1]);
    if targets.numel() != n {
        return Err(NnError::Shape(format!(
            "cross_entropy got {} targets for batch of {}",
            targets.numel(),
            n
        )));
    }
    let lp = A::log_softmax(logits, -1)?;
    let (w, valid) = A::nll_weights(targets, classes, ignore_index)?;
    let wv = Var::leaf(w.cast(lp.dtype()));
    // Per-sample -log p[target] and mean_k(-log p_k).
    let nll = A::mul_scalar(&A::sum_axis(&A::mul(&lp, &wv)?, 1, false)?, -1.0)?;
    let smooth = A::mul_scalar(&A::sum_axis(&lp, 1, false)?, -1.0 / classes as f64)?;
    let mixed = A::add(
        &A::mul_scalar(&nll, 1.0 - label_smoothing)?,
        &A::mul_scalar(&smooth, label_smoothing)?,
    )?;
    // Drop ignored rows from elementwise/sum/mean reductions alike.
    let w_host = w.to_vec_f32();
    let mut keep = vec![0.0f32; n];
    for i in 0..n {
        if w_host[i * classes..(i + 1) * classes]
            .iter()
            .any(|v| *v != 0.0)
        {
            keep[i] = 1.0;
        }
    }
    let keep_t = Tensor::from_slice_f32(&[n], &keep)?.cast(lp.dtype());
    let masked = A::mul(&mixed, &Var::leaf(keep_t))?;
    match reduction {
        "none" => Ok(masked),
        "sum" => Ok(A::sum_all(&masked)?),
        "mean" => {
            if valid == 0 {
                return Err(NnError::Invalid(
                    "cross_entropy mean over zero non-ignored targets".to_string(),
                ));
            }
            Ok(A::div_scalar(&A::sum_all(&masked)?, valid as f64)?)
        }
        _ => unreachable!(),
    }
}

/// Negative log-likelihood from log-probabilities `[N, C]`.
pub fn nll_loss(
    log_probs: &Var,
    targets: &Tensor,
    ignore_index: Option<i64>,
    reduction: &str,
) -> Result<Var> {
    Ok(A::nll_loss(log_probs, targets, ignore_index, reduction)?)
}

/// Binary cross-entropy with logits (numerically stable):
/// `max(x, 0) - x*z + ln(1 + exp(-|x|))`.
pub fn bce_with_logits_loss(logits: &Var, targets: &Var, reduction: &str) -> Result<Var> {
    if logits.shape() != targets.shape() {
        return Err(NnError::Shape(format!(
            "bce_with_logits_loss shape mismatch: {:?} vs {:?}",
            logits.shape(),
            targets.shape()
        )));
    }
    let relu = A::relu(logits)?;
    let xz = A::mul(logits, targets)?;
    let abs = A::abs(logits)?;
    let neg_abs = A::neg(&abs)?;
    let exp = A::exp(&neg_abs)?;
    let ones = Var::leaf(Tensor::ones(&abs.shape(), exp.dtype()));
    let log_term = A::log(&A::add(&ones, &exp)?)?;
    let per_elem = A::add(&A::sub(&relu, &xz)?, &log_term)?;
    let s = sum_or_elementwise(&per_elem, reduction)?;
    reduce(s, logits.numel(), reduction)
}

/// Binary cross-entropy from probabilities (clamped to `[eps, 1-eps]`).
pub fn binary_cross_entropy_loss(
    probs: &Var,
    targets: &Var,
    reduction: &str,
    eps: f64,
) -> Result<Var> {
    if probs.shape() != targets.shape() {
        return Err(NnError::Shape(format!(
            "binary_cross_entropy_loss shape mismatch: {:?} vs {:?}",
            probs.shape(),
            targets.shape()
        )));
    }
    if !(eps > 0.0 && eps < 0.5) {
        return Err(NnError::Invalid(format!(
            "eps must be in (0, 0.5), got {}",
            eps
        )));
    }
    let p = A::clamp(probs, eps, 1.0 - eps)?;
    let ones = Var::leaf(Tensor::ones(&p.shape(), p.dtype()));
    let log_p = A::log(&p)?;
    let log_1mp = A::log(&A::sub(&ones, &p)?)?;
    let term = A::add(
        &A::mul(targets, &log_p)?,
        &A::mul(&A::sub(&ones, targets)?, &log_1mp)?,
    )?;
    let loss = A::neg(&term)?;
    let s = sum_or_elementwise(&loss, reduction)?;
    reduce(s, probs.numel(), reduction)
}

/// Softmax followed by NLL (equivalent to `cross_entropy_loss` on probabilities).
pub fn softmax_cross_entropy_loss(
    logits: &Var,
    targets: &Tensor,
    ignore_index: Option<i64>,
    reduction: &str,
) -> Result<Var> {
    cross_entropy_loss(logits, targets, ignore_index, reduction)
}

/// Argmax accuracy for classification logits `[N, C]` against integer targets.
pub fn accuracy(logits: &Tensor, targets: &Tensor) -> Result<f64> {
    if logits.ndim() != 2 || targets.ndim() != 1 || logits.shape()[0] != targets.shape()[0] {
        return Err(NnError::Shape(format!(
            "accuracy expects logits [N, C] and targets [N], got {:?} and {:?}",
            logits.shape(),
            targets.shape()
        )));
    }
    let n = logits.shape()[0];
    if n == 0 {
        return Err(NnError::Invalid("accuracy on empty batch".to_string()));
    }
    let pred = T::argmax(logits, Some(1))?;
    let p = pred.to_vec_i64();
    let t = targets.to_vec_i64();
    let correct = p.iter().zip(t.iter()).filter(|(a, b)| a == b).count();
    Ok(correct as f64 / n as f64)
}

/// Perplexity from a mean token-level cross-entropy loss.
pub fn perplexity(mean_loss: f64) -> f64 {
    mean_loss.exp()
}
