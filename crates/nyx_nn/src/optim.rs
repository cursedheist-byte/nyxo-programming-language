//! Optimizers, gradient clipping and learning-rate schedules.
//!
//! Updates are computed with `nyx_tensor` operations inside a `no_grad`
//! region, so optimizer steps never build autograd graphs.  Optimizer state is
//! exposed as named tensors so checkpoints can resume mid-training.

use nyx_autograd::{with_no_grad, Var};
use nyx_tensor::{ops as T, DType, Tensor};

use crate::layers::Parameter;
use crate::{NnError, Result};

/// All parameters that require gradients, for optimizers.
pub fn trainable(params: &[Parameter]) -> Vec<Parameter> {
    params
        .iter()
        .filter(|p| p.var.requires_grad())
        .cloned()
        .collect()
}

pub trait Optimizer {
    /// Apply one update to all parameters that currently hold a gradient.
    fn step(&mut self);
    /// Clear gradients of all managed parameters.
    fn zero_grad(&mut self);
    fn learning_rate(&self) -> f64;
    fn set_learning_rate(&mut self, lr: f64);
    fn step_count(&self) -> u64;
    /// Optimizer state as named tensors (buffers plus a scalar step counter).
    fn state_dict(&self) -> Vec<(String, Tensor)>;
    /// Restore optimizer state produced by `state_dict`.
    fn load_state_dict(&mut self, tensors: &[(String, Tensor)]) -> Result<()>;
    fn param_count(&self) -> usize;
}

/// Validate a gradient against its parameter's dtype/shape and cast if the
/// gradient was promoted (e.g. mixed-dtype graph).
fn grad_as_param(p: &Parameter) -> Option<(Tensor, Tensor)> {
    let g = p.grad()?;
    let data = p.data();
    let mut g = if g.dtype() != data.dtype() {
        g.cast(data.dtype())
    } else {
        g
    };
    // Backward ops may hand back strided views (e.g. a transposed Linear
    // weight gradient); optimizers operate on dense buffers.
    if !g.is_contiguous() {
        g = g.contiguous();
    }
    Some((data, g))
}

fn add_opt(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(T::add(a, b)?)
}

// ---------------------------------------------------------------------------
// SGD
// ---------------------------------------------------------------------------

pub struct Sgd {
    pub params: Vec<Parameter>,
    pub lr: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
    buffers: Vec<Option<Tensor>>,
    step_count: u64,
}

impl Sgd {
    pub fn new(params: Vec<Parameter>, lr: f64) -> Result<Sgd> {
        Self::with_options(params, lr, 0.0, 0.0, 0.0, false)
    }

    pub fn with_options(
        params: Vec<Parameter>,
        lr: f64,
        momentum: f64,
        dampening: f64,
        weight_decay: f64,
        nesterov: bool,
    ) -> Result<Sgd> {
        if !(lr >= 0.0 && lr.is_finite()) {
            return Err(NnError::Invalid(format!("invalid learning rate {}", lr)));
        }
        if !(0.0..1.0).contains(&momentum) && momentum != 0.0 {
            return Err(NnError::Invalid(format!("invalid momentum {}", momentum)));
        }
        if weight_decay < 0.0 {
            return Err(NnError::Invalid(format!(
                "weight decay must be non-negative, got {}",
                weight_decay
            )));
        }
        if nesterov && (momentum <= 0.0 || dampening != 0.0) {
            return Err(NnError::Invalid(
                "Nesterov momentum requires momentum > 0 and dampening == 0".to_string(),
            ));
        }
        let n = params.len();
        Ok(Sgd {
            params,
            lr,
            momentum,
            dampening,
            weight_decay,
            nesterov,
            buffers: vec![None; n],
            step_count: 0,
        })
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        self.step_count += 1;
        with_no_grad(|| -> Result<()> {
            for (i, p) in self.params.iter().enumerate() {
                let Some((data, mut g)) = grad_as_param(p) else {
                    continue;
                };
                if self.weight_decay != 0.0 {
                    g = add_opt(&g, &T::mul_scalar(&data, self.weight_decay)?)?;
                }
                if self.momentum != 0.0 {
                    let buf = match &self.buffers[i] {
                        Some(b) => T::add(
                            &T::mul_scalar(b, self.momentum)?,
                            &T::mul_scalar(&g, 1.0 - self.dampening)?,
                        )?,
                        None => g.clone(),
                    };
                    self.buffers[i] = Some(buf.clone());
                    g = if self.nesterov {
                        add_opt(&g, &T::mul_scalar(&buf, self.momentum)?)?
                    } else {
                        buf
                    };
                }
                let updated = T::sub(&data, &T::mul_scalar(&g, self.lr)?)?;
                p.var.set_data(updated)?;
            }
            Ok(())
        })
        .expect("SGD update uses matching shapes and dtypes");
    }

    fn zero_grad(&mut self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn step_count(&self) -> u64 {
        self.step_count
    }

    fn state_dict(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        out.push((
            "sgd.step".to_string(),
            Tensor::scalar(self.step_count as f64, DType::F64),
        ));
        for (i, b) in self.buffers.iter().enumerate() {
            if let Some(t) = b {
                out.push((format!("sgd.momentum.{}", i), t.clone()));
            }
        }
        out
    }

    fn load_state_dict(&mut self, tensors: &[(String, Tensor)]) -> Result<()> {
        let mut seen_step = false;
        let mut new_buffers: Vec<Option<Tensor>> = vec![None; self.params.len()];
        for (name, t) in tensors {
            if name == "sgd.step" {
                self.step_count = t.item_i64()?.max(0) as u64;
                seen_step = true;
            } else if let Some(rest) = name.strip_prefix("sgd.momentum.") {
                let idx: usize = rest
                    .parse()
                    .map_err(|_| NnError::Format(format!("bad SGD state key '{}'", name)))?;
                if idx >= self.params.len() {
                    return Err(NnError::Format(format!(
                        "SGD state index {} out of range for {} parameters",
                        idx,
                        self.params.len()
                    )));
                }
                if t.shape() != self.params[idx].var.shape().as_slice() {
                    return Err(NnError::Shape(format!(
                        "SGD momentum buffer {} shape {:?} does not match parameter {:?}",
                        idx,
                        t.shape(),
                        self.params[idx].var.shape()
                    )));
                }
                new_buffers[idx] = Some(t.cast(self.params[idx].var.dtype()));
            } else {
                return Err(NnError::Format(format!(
                    "unexpected SGD state key '{}'",
                    name
                )));
            }
        }
        if !seen_step {
            return Err(NnError::NotFound(
                "SGD state is missing 'sgd.step'".to_string(),
            ));
        }
        self.buffers = new_buffers;
        Ok(())
    }

    fn param_count(&self) -> usize {
        self.params.len()
    }
}

// ---------------------------------------------------------------------------
// Adam / AdamW
// ---------------------------------------------------------------------------

/// Adam-family optimizer.  With `decoupled = true` weight decay is applied
/// directly to the weights (AdamW, Loshchilov & Hutter 2019); otherwise the L2
/// penalty is added to the gradient (classic Adam).
pub struct AdamW {
    pub params: Vec<Parameter>,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub decoupled: bool,
    m: Vec<Option<Tensor>>,
    v: Vec<Option<Tensor>>,
    step_count: u64,
    prefix: &'static str,
}

impl AdamW {
    pub fn new(params: Vec<Parameter>, lr: f64) -> Result<AdamW> {
        Self::with_options(params, lr, 0.9, 0.999, 1e-8, 0.01, true, "adamw")
    }

    /// Classic Adam (coupled L2 weight decay, default decay 0).
    pub fn adam(params: Vec<Parameter>, lr: f64) -> Result<AdamW> {
        Self::with_options(params, lr, 0.9, 0.999, 1e-8, 0.0, false, "adam")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        params: Vec<Parameter>,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        decoupled: bool,
        prefix: &'static str,
    ) -> Result<AdamW> {
        if !(lr >= 0.0 && lr.is_finite()) {
            return Err(NnError::Invalid(format!("invalid learning rate {}", lr)));
        }
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err(NnError::Invalid(format!(
                "Adam betas must be in [0, 1), got ({}, {})",
                beta1, beta2
            )));
        }
        if !(eps > 0.0 && eps.is_finite()) {
            return Err(NnError::Invalid(format!("invalid Adam eps {}", eps)));
        }
        if weight_decay < 0.0 || !weight_decay.is_finite() {
            return Err(NnError::Invalid(format!(
                "invalid weight decay {}",
                weight_decay
            )));
        }
        let n = params.len();
        Ok(AdamW {
            params,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            decoupled,
            m: vec![None; n],
            v: vec![None; n],
            step_count: 0,
            prefix,
        })
    }

    /// Fused single-pass AdamW update for contiguous CPU f32 parameters.
    /// Performs the identical IEEE-754 f32 operation sequence as the generic
    /// tensor-op path below, but without the intermediate tensor allocations
    /// and kernel launches (13+ temporaries per parameter per step).
    fn update_one_f32_fast(
        &mut self,
        i: usize,
        data: &Tensor,
        g: &Tensor,
        bc1: f64,
        bc2: f64,
    ) -> Option<Tensor> {
        let ds = data.as_f32_slice()?;
        let gs = g.as_f32_slice()?;
        let n = ds.len();
        if gs.len() != n {
            return None;
        }
        let shape = data.shape().to_vec();
        if self.m[i].is_none() {
            self.m[i] = Some(Tensor::zeros(&shape, DType::F32));
        }
        if self.v[i].is_none() {
            self.v[i] = Some(Tensor::zeros(&shape, DType::F32));
        }
        let ms = self.m[i].as_mut()?.as_f32_slice_mut()?;
        let vs = self.v[i].as_mut()?.as_f32_slice_mut()?;
        if ms.len() != n || vs.len() != n {
            return None;
        }
        let beta1 = self.beta1 as f32;
        let one_minus_beta1 = (1.0 - self.beta1) as f32;
        let beta2 = self.beta2 as f32;
        let one_minus_beta2 = (1.0 - self.beta2) as f32;
        let wd = self.weight_decay as f32;
        let lr = self.lr as f32;
        let eps = self.eps as f32;
        let bc1f = bc1 as f32;
        let bc2f = bc2 as f32;
        let coupled = !self.decoupled && self.weight_decay != 0.0;
        let decoupled = self.decoupled && self.weight_decay != 0.0;
        let mut out = vec![0.0f32; n];
        for j in 0..n {
            let p = ds[j];
            let mut grad = gs[j];
            if coupled {
                grad = grad + p * wd;
            }
            let m_prev = ms[j];
            let v_prev = vs[j];
            let m_new = m_prev * beta1 + grad * one_minus_beta1;
            let grad_sq = grad * grad;
            let v_new = v_prev * beta2 + grad_sq * one_minus_beta2;
            ms[j] = m_new;
            vs[j] = v_new;
            let m_hat = m_new / bc1f;
            let v_hat = v_new / bc2f;
            let denom = v_hat.sqrt() + eps;
            let update = m_hat / denom;
            let step_term = if decoupled { update + p * wd } else { update };
            out[j] = p - step_term * lr;
        }
        Tensor::from_slice_f32(&shape, &out).ok()
    }

    fn update_one(
        &mut self,
        i: usize,
        data: &Tensor,
        g: &Tensor,
        bc1: f64,
        bc2: f64,
    ) -> Result<Tensor> {
        if data.dtype() == DType::F32 && g.dtype() == DType::F32 {
            if let Some(updated) = self.update_one_f32_fast(i, data, g, bc1, bc2) {
                return Ok(updated);
            }
        }
        let mut grad = g.clone();
        if !self.decoupled && self.weight_decay != 0.0 {
            grad = add_opt(&grad, &T::mul_scalar(data, self.weight_decay)?)?;
        }
        let m_prev = self.m[i]
            .clone()
            .unwrap_or_else(|| Tensor::zeros(data.shape(), data.dtype()));
        let v_prev = self.v[i]
            .clone()
            .unwrap_or_else(|| Tensor::zeros(data.shape(), data.dtype()));
        let m = add_opt(
            &T::mul_scalar(&m_prev, self.beta1)?,
            &T::mul_scalar(&grad, 1.0 - self.beta1)?,
        )?;
        let grad_sq = T::mul(&grad, &grad)?;
        let v = add_opt(
            &T::mul_scalar(&v_prev, self.beta2)?,
            &T::mul_scalar(&grad_sq, 1.0 - self.beta2)?,
        )?;
        self.m[i] = Some(m.clone());
        self.v[i] = Some(v.clone());
        let m_hat = T::div_scalar(&m, bc1)?;
        let v_hat = T::div_scalar(&v, bc2)?;
        let denom = T::add_scalar(&T::sqrt(&v_hat)?, self.eps)?;
        let update = T::div(&m_hat, &denom)?;
        let step_term = if self.decoupled && self.weight_decay != 0.0 {
            add_opt(&update, &T::mul_scalar(data, self.weight_decay)?)?
        } else {
            update
        };
        Ok(T::sub(data, &T::mul_scalar(&step_term, self.lr)?)?)
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) {
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);
        let prefix = self.prefix;
        with_no_grad(|| -> Result<()> {
            for i in 0..self.params.len() {
                let Some((data, g)) = grad_as_param(&self.params[i]) else {
                    continue;
                };
                let updated = self.update_one(i, &data, &g, bc1, bc2)?;
                self.params[i].var.set_data(updated)?;
            }
            Ok(())
        })
        .expect("Adam update uses matching shapes and dtypes");
        let _ = prefix;
    }

    fn zero_grad(&mut self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn step_count(&self) -> u64 {
        self.step_count
    }

    fn state_dict(&self) -> Vec<(String, Tensor)> {
        let p = self.prefix;
        let mut out = vec![
            (
                format!("{}.step", p),
                Tensor::scalar(self.step_count as f64, DType::F64),
            ),
            (format!("{}.lr", p), Tensor::scalar(self.lr, DType::F64)),
        ];
        for (i, (mi, vi)) in self.m.iter().zip(self.v.iter()).enumerate() {
            if let Some(t) = mi {
                out.push((format!("{}.m.{}", p, i), t.clone()));
            }
            if let Some(t) = vi {
                out.push((format!("{}.v.{}", p, i), t.clone()));
            }
        }
        out
    }

    fn load_state_dict(&mut self, tensors: &[(String, Tensor)]) -> Result<()> {
        let p = self.prefix;
        let step_key = format!("{}.step", p);
        let lr_key = format!("{}.lr", p);
        let mut seen_step = false;
        let mut new_lr: Option<f64> = None;
        let mut new_step: Option<u64> = None;
        let mut new_m: Vec<Option<Tensor>> = vec![None; self.params.len()];
        let mut new_v: Vec<Option<Tensor>> = vec![None; self.params.len()];
        for (name, t) in tensors {
            if *name == step_key {
                if seen_step {
                    return Err(NnError::Format(format!(
                        "duplicate optimizer state key '{}'",
                        name
                    )));
                }
                let s = t.item_i64()?;
                if s < 0 {
                    return Err(NnError::Format(format!(
                        "optimizer state step must be non-negative, got {}",
                        s
                    )));
                }
                new_step = Some(s as u64);
                seen_step = true;
            } else if *name == lr_key {
                if new_lr.is_some() {
                    return Err(NnError::Format(format!(
                        "duplicate optimizer state key '{}'",
                        name
                    )));
                }
                let lr = t.item_f64()?;
                if !(lr >= 0.0 && lr.is_finite()) {
                    return Err(NnError::Format(format!(
                        "optimizer state learning rate must be finite and non-negative, got {}",
                        lr
                    )));
                }
                new_lr = Some(lr);
            } else if let Some(rest) = name.strip_prefix(&format!("{}.m.", p)) {
                let idx: usize = rest
                    .parse()
                    .map_err(|_| NnError::Format(format!("bad optimizer state key '{}'", name)))?;
                if idx >= self.params.len() {
                    return Err(NnError::Format(format!(
                        "optimizer state index {} out of range for {} parameters",
                        idx,
                        self.params.len()
                    )));
                }
                if new_m[idx].is_some() {
                    return Err(NnError::Format(format!(
                        "duplicate optimizer state key '{}'",
                        name
                    )));
                }
                if t.shape() != self.params[idx].var.shape().as_slice() {
                    return Err(NnError::Shape(format!(
                        "optimizer state '{}' shape {:?} does not match parameter {:?}",
                        name,
                        t.shape(),
                        self.params[idx].var.shape()
                    )));
                }
                new_m[idx] = Some(t.cast(self.params[idx].var.dtype()));
            } else if let Some(rest) = name.strip_prefix(&format!("{}.v.", p)) {
                let idx: usize = rest
                    .parse()
                    .map_err(|_| NnError::Format(format!("bad optimizer state key '{}'", name)))?;
                if idx >= self.params.len() {
                    return Err(NnError::Format(format!(
                        "optimizer state index {} out of range for {} parameters",
                        idx,
                        self.params.len()
                    )));
                }
                if new_v[idx].is_some() {
                    return Err(NnError::Format(format!(
                        "duplicate optimizer state key '{}'",
                        name
                    )));
                }
                if t.shape() != self.params[idx].var.shape().as_slice() {
                    return Err(NnError::Shape(format!(
                        "optimizer state '{}' shape {:?} does not match parameter {:?}",
                        name,
                        t.shape(),
                        self.params[idx].var.shape()
                    )));
                }
                new_v[idx] = Some(t.cast(self.params[idx].var.dtype()));
            } else {
                return Err(NnError::Format(format!(
                    "unexpected optimizer state key '{}' (expected '{}.*')",
                    name, p
                )));
            }
        }
        if !seen_step {
            return Err(NnError::NotFound(format!(
                "optimizer state is missing '{}'",
                step_key
            )));
        }
        let step = new_step.unwrap_or(0);
        // Once at least one step has run every parameter must have both
        // moments; otherwise a resumed run would silently restart Adam from
        // zero for the missing parameters.
        if step > 0 {
            for i in 0..self.params.len() {
                if new_m[i].is_none() {
                    return Err(NnError::NotFound(format!(
                        "optimizer state is missing '{}.m.{}'",
                        p, i
                    )));
                }
                if new_v[i].is_none() {
                    return Err(NnError::NotFound(format!(
                        "optimizer state is missing '{}.v.{}'",
                        p, i
                    )));
                }
            }
        }
        self.step_count = step;
        if let Some(lr) = new_lr {
            self.lr = lr;
        }
        self.m = new_m;
        self.v = new_v;
        Ok(())
    }

    fn param_count(&self) -> usize {
        self.params.len()
    }
}

// ---------------------------------------------------------------------------
// Gradient clipping
// ---------------------------------------------------------------------------

/// Clip gradients in place by global L2 norm.  Returns the norm *before*
/// clipping.  Non-finite norms are left untouched and returned so callers can
/// detect divergence instead of hiding it.
pub fn clip_grad_norm(params: &[Parameter], max_norm: f64) -> Result<f64> {
    if !(max_norm > 0.0 && max_norm.is_finite()) {
        return Err(NnError::Invalid(format!(
            "max_norm must be positive, got {}",
            max_norm
        )));
    }
    let mut total_sq = 0.0f64;
    let mut grads: Vec<Option<Tensor>> = Vec::with_capacity(params.len());
    for p in params {
        let g = p.grad();
        if let Some(gt) = &g {
            let vals = gt.contiguous().to_vec_f64();
            for v in vals {
                total_sq += v * v;
            }
        }
        grads.push(g);
    }
    let norm = total_sq.sqrt();
    if !norm.is_finite() {
        return Ok(norm);
    }
    if norm > max_norm {
        let clip_coef = max_norm / (norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad() {
                let scaled = T::mul_scalar(&g, clip_coef)?.cast(p.var.dtype());
                p.var.set_grad(Some(scaled))?;
            }
        }
    }
    Ok(norm)
}

/// Clip each gradient elementwise to `[-max_abs, max_abs]`.
pub fn clip_grad_value(params: &[Parameter], max_abs: f64) -> Result<()> {
    if !(max_abs > 0.0 && max_abs.is_finite()) {
        return Err(NnError::Invalid(format!(
            "max_abs must be positive, got {}",
            max_abs
        )));
    }
    for p in params {
        if let Some(g) = p.grad() {
            let clipped = T::clamp(&g, -max_abs, max_abs)?.cast(p.var.dtype());
            p.var.set_grad(Some(clipped))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Learning-rate schedules
// ---------------------------------------------------------------------------

/// Learning-rate schedule as a pure function of the optimizer step index.
#[derive(Clone, Debug)]
pub enum LrSchedule {
    Constant,
    /// Linear warmup for `warmup_steps`, then constant.
    WarmupConstant {
        warmup_steps: u64,
    },
    /// Linear warmup followed by cosine decay to `min_lr_ratio` of `base_lr`.
    Cosine {
        warmup_steps: u64,
        total_steps: u64,
        min_lr_ratio: f64,
    },
    /// Multiply by `gamma` every `step_size` steps.
    Step {
        step_size: u64,
        gamma: f64,
    },
    /// Linear decay from `base_lr` to 0 over `total_steps`.
    Linear {
        warmup_steps: u64,
        total_steps: u64,
    },
}

impl LrSchedule {
    pub fn lr_at(&self, base_lr: f64, step: u64) -> f64 {
        match *self {
            LrSchedule::Constant => base_lr,
            LrSchedule::WarmupConstant { warmup_steps } => {
                if warmup_steps == 0 || step >= warmup_steps {
                    base_lr
                } else {
                    base_lr * (step as f64 + 1.0) / warmup_steps as f64
                }
            }
            LrSchedule::Cosine {
                warmup_steps,
                total_steps,
                min_lr_ratio,
            } => {
                if warmup_steps > 0 && step < warmup_steps {
                    base_lr * (step as f64 + 1.0) / warmup_steps as f64
                } else {
                    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
                    let progress = ((step.saturating_sub(warmup_steps)) as f64
                        / decay_steps as f64)
                        .clamp(0.0, 1.0);
                    let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                    base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos)
                }
            }
            LrSchedule::Step { step_size, gamma } => {
                if step_size == 0 {
                    base_lr
                } else {
                    base_lr * gamma.powi((step / step_size) as i32)
                }
            }
            LrSchedule::Linear {
                warmup_steps,
                total_steps,
            } => {
                if warmup_steps > 0 && step < warmup_steps {
                    base_lr * (step as f64 + 1.0) / warmup_steps as f64
                } else if step >= total_steps {
                    0.0
                } else {
                    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
                    let progress = (step - warmup_steps) as f64 / decay_steps as f64;
                    base_lr * (1.0 - progress).max(0.0)
                }
            }
        }
    }
}

/// Set requires_grad on all given variables (convenience for freezing).
pub fn set_requires_grad(vars: &[Var], flag: bool) -> Result<()> {
    for v in vars {
        v.set_requires_grad(flag)?;
    }
    Ok(())
}

#[allow(dead_code)]
fn _keep_dtype_used(_: DType) {}
