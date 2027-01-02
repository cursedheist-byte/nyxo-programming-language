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

/// Non-owning F32 gradient layout accepted by the fused SGD kernel.
enum GradF32<'a> {
    Dense(&'a [f32]),
    /// Compact transposed 2-D view with strides `[1, rows]`.
    Transposed2D {
        src: &'a [f32],
        offset: usize,
        rows: usize,
        cols: usize,
    },
}

fn grad_f32_layout(g: &Tensor) -> Option<GradF32<'_>> {
    if g.dtype() != DType::F32 {
        return None;
    }
    if g.is_contiguous() {
        return Some(GradF32::Dense(g.as_f32_slice()?));
    }
    if g.ndim() == 2 && g.strides() == [1, g.shape()[0]] {
        let rows = g.shape()[0];
        let cols = g.shape()[1];
        if rows == 0 || cols == 0 {
            return None;
        }
        let src = g.as_f32_storage_slice()?;
        let offset = g.storage_offset();
        let last = offset
            .checked_add((cols - 1).checked_mul(rows)?)?
            .checked_add(rows - 1)?;
        if last < src.len() {
            return Some(GradF32::Transposed2D {
                src,
                offset,
                rows,
                cols,
            });
        }
    }
    None
}

/// Bit-exact fused `out[j] = data[j] - grad[j] * lr` for plain SGD.  AVX1
/// processes eight lanes with separate multiply and subtract instructions
/// (no FMA contraction), matching the scalar IEEE-754 rounding per element.
fn sgd_plain_update_f32(data: &[f32], grad: &[f32], out: &mut [f32], lr: f32) {
    debug_assert_eq!(data.len(), grad.len());
    debug_assert_eq!(data.len(), out.len());
    let n = data.len();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; the slices are live for `n` elements and
            // `out` is exclusively borrowed (does not alias the inputs).
            unsafe { sgd_plain_update_avx(data.as_ptr(), grad.as_ptr(), out.as_mut_ptr(), n, lr) };
            return;
        }
    }
    for j in 0..n {
        out[j] = data[j] - grad[j] * lr;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn sgd_plain_update_avx(
    data: *const f32,
    grad: *const f32,
    out: *mut f32,
    n: usize,
    lr: f32,
) {
    use std::arch::x86_64::*;
    let vlr = _mm256_set1_ps(lr);
    let mut j = 0usize;
    while j + 8 <= n {
        let p = _mm256_loadu_ps(data.add(j));
        let g = _mm256_loadu_ps(grad.add(j));
        let r = _mm256_sub_ps(p, _mm256_mul_ps(g, vlr));
        _mm256_storeu_ps(out.add(j), r);
        j += 8;
    }
    while j < n {
        *out.add(j) = *data.add(j) - *grad.add(j) * lr;
        j += 1;
    }
}

/// In-place variant for dense plain SGD (`data[j] -= grad[j] * lr`).
/// Reads and writes each element once, so the bit result matches the
/// out-of-place kernel exactly.
fn sgd_plain_update_inplace_f32(data: &mut [f32], grad: &[f32], lr: f32) {
    debug_assert_eq!(data.len(), grad.len());
    let n = data.len();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; `data` and `grad` are distinct live slices
            // (mutable/exclusive and shared), and each lane is read before its
            // own output is stored.
            unsafe { sgd_plain_update_inplace_avx(data.as_mut_ptr(), grad.as_ptr(), n, lr) };
            return;
        }
    }
    for j in 0..n {
        data[j] -= grad[j] * lr;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn sgd_plain_update_inplace_avx(data: *mut f32, grad: *const f32, n: usize, lr: f32) {
    use std::arch::x86_64::*;
    let vlr = _mm256_set1_ps(lr);
    let mut j = 0usize;
    while j + 8 <= n {
        let p = _mm256_loadu_ps(data.add(j));
        let g = _mm256_loadu_ps(grad.add(j));
        let r = _mm256_sub_ps(p, _mm256_mul_ps(g, vlr));
        _mm256_storeu_ps(data.add(j), r);
        j += 8;
    }
    while j < n {
        *data.add(j) = *data.add(j) - *grad.add(j) * lr;
        j += 1;
    }
}

/// In-place plain SGD for all layouts accepted by [`fused_sgd_f32`].
/// Returns `false` without modifying `data` when the operands do not match
/// the supported F32 layouts or element counts.
fn fused_sgd_f32_plain_inplace(data: &mut Tensor, grad: &Tensor, lr: f64) -> bool {
    if data.dtype() != DType::F32 || grad.dtype() != DType::F32 {
        return false;
    }
    let n = data.numel();
    if grad.numel() != n {
        return false;
    }
    let Some(layout) = grad_f32_layout(grad) else {
        return false;
    };
    let Some(ds) = data.as_f32_slice_mut() else {
        return false;
    };
    if ds.len() != n {
        return false;
    }
    let lr32 = lr as f32;
    match &layout {
        GradF32::Dense(gs) => sgd_plain_update_inplace_f32(ds, gs, lr32),
        GradF32::Transposed2D {
            src,
            offset,
            rows,
            cols,
        } => {
            const TILE: usize = 16;
            let (rows, cols, offset) = (*rows, *cols, *offset);
            let mut rb = 0usize;
            while rb < rows {
                let r1 = (rb + TILE).min(rows);
                let mut cb = 0usize;
                while cb < cols {
                    let c1 = (cb + TILE).min(cols);
                    for c in cb..c1 {
                        let col = offset + c * rows;
                        for r in rb..r1 {
                            let j = r * cols + c;
                            ds[j] -= src[col + r] * lr32;
                        }
                    }
                    cb += TILE;
                }
                rb += TILE;
            }
        }
    }
    true
}

/// Fused out-of-place SGD update for CPU F32 parameters and F32 gradients.
/// Performs the same IEEE-754 f32 operation sequence as the generic tensor-op
/// path, but writes the updated parameter in one pass without intermediate
/// `mul_scalar` / `sub` / momentum temporaries and accepts strided
/// transposed gradient views directly.
fn fused_sgd_f32(
    data: &Tensor,
    grad: &Tensor,
    lr: f64,
    momentum: f64,
    dampening: f64,
    weight_decay: f64,
    nesterov: bool,
    buffer: &mut Option<Tensor>,
) -> Option<Tensor> {
    let ds = data.as_f32_slice()?;
    let n = ds.len();
    if grad.numel() != n {
        return None;
    }
    let layout = grad_f32_layout(grad)?;
    // Validate any existing momentum buffer before touching state.
    if momentum != 0.0 {
        if let Some(b) = buffer.as_ref() {
            if b.dtype() != DType::F32
                || b.shape() != data.shape()
                || b.as_f32_slice().map_or(true, |s| s.len() != n)
            {
                return None;
            }
        }
    }
    let wd_on = weight_decay != 0.0;
    let has_mom = momentum != 0.0;
    let wd = weight_decay as f32;
    let mom = momentum as f32;
    let keep = (1.0 - dampening) as f32;
    let lr32 = lr as f32;

    if !wd_on && !has_mom {
        match &layout {
            GradF32::Dense(gs) => {
                // Dense grads (including the fused linear path) write the
                // result directly into a fresh buffer without zero-filling it.
                // SAFETY: `sgd_plain_update_f32` writes every element of `out`
                // before the tensor is exposed.
                let mut out = unsafe { Tensor::uninit_f32(data.shape()) };
                let os = out.as_f32_slice_mut()?;
                sgd_plain_update_f32(ds, gs, os, lr32);
                return Some(out);
            }
            GradF32::Transposed2D { .. } => {}
        }
    }

    // Only the general/transposed paths need an owned shape copy.
    let shape = data.shape().to_vec();
    let mut out = Tensor::full(&shape, 0.0, DType::F32);
    let os = out.as_f32_slice_mut()?;

    if !wd_on && !has_mom {
        match &layout {
            GradF32::Dense(_) => unreachable!("dense path returned above"),
            GradF32::Transposed2D {
                src,
                offset,
                rows,
                cols,
            } => {
                // Cache-blocked traversal: source columns are contiguous in
                // `r`, destination rows are contiguous in `c`.
                const TILE: usize = 16;
                let rows = *rows;
                let cols = *cols;
                let offset = *offset;
                let mut rb = 0usize;
                while rb < rows {
                    let r1 = (rb + TILE).min(rows);
                    let mut cb = 0usize;
                    while cb < cols {
                        let c1 = (cb + TILE).min(cols);
                        for c in cb..c1 {
                            let col = offset + c * rows;
                            for r in rb..r1 {
                                let j = r * cols + c;
                                os[j] = ds[j] - src[col + r] * lr32;
                            }
                        }
                        cb += TILE;
                    }
                    rb += TILE;
                }
            }
        }
        return Some(out);
    }

    let mut buf_was_none = false;
    if has_mom && buffer.is_none() {
        // The first momentum step initialises the buffer from the (possibly
        // weight-decayed) gradient.  Start from a zero tensor and fill it
        // during the fused pass.
        *buffer = Some(Tensor::full(&shape, 0.0, DType::F32));
        buf_was_none = true;
    }
    let mut bs: Option<&mut [f32]> = if has_mom {
        let b = buffer.as_mut()?;
        b.as_f32_slice_mut()
    } else {
        None
    };
    if has_mom && bs.as_ref().map_or(true, |s| s.len() != n) {
        return None;
    }

    macro_rules! apply_one {
        ($j:expr, $gj:expr) => {{
            let j = $j;
            let p = ds[j];
            let mut gj = $gj;
            if wd_on {
                gj = gj + p * wd;
            }
            if has_mom {
                let b = bs.as_deref_mut().expect("validated momentum buffer");
                let nb = if buf_was_none {
                    gj
                } else {
                    b[j] * mom + gj * keep
                };
                b[j] = nb;
                gj = if nesterov { gj + nb * mom } else { nb };
            }
            os[j] = p - gj * lr32;
        }};
    }

    match &layout {
        GradF32::Dense(gs) => {
            for j in 0..n {
                apply_one!(j, gs[j]);
            }
        }
        GradF32::Transposed2D {
            src,
            offset,
            rows,
            cols,
        } => {
            const TILE: usize = 16;
            let rows = *rows;
            let cols = *cols;
            let offset = *offset;
            let mut rb = 0usize;
            while rb < rows {
                let r1 = (rb + TILE).min(rows);
                let mut cb = 0usize;
                while cb < cols {
                    let c1 = (cb + TILE).min(cols);
                    for c in cb..c1 {
                        let col = offset + c * rows;
                        for r in rb..r1 {
                            apply_one!(r * cols + c, src[col + r]);
                        }
                    }
                    cb += TILE;
                }
                rb += TILE;
            }
        }
    }
    Some(out)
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
        let lr = self.lr;
        let momentum = self.momentum;
        let dampening = self.dampening;
        let weight_decay = self.weight_decay;
        let nesterov = self.nesterov;
        with_no_grad(|| -> Result<()> {
            let params = &self.params;
            let buffers = &mut self.buffers;
            for i in 0..params.len() {
                let var = &params[i].var;
                // Borrow the parameter and gradient directly for the fused
                // update; cloning both Tensors here only duplicated their
                // shape/stride vectors on every optimiser step.
                let updated = var.with_data_grad_mut(|data, grad| -> Result<Option<Tensor>> {
                    let Some(g) = grad else {
                        return Ok(None);
                    };
                    if momentum == 0.0
                        && weight_decay == 0.0
                        && fused_sgd_f32_plain_inplace(data, g, lr)
                    {
                        return Ok(None);
                    }
                    if data.dtype() == DType::F32 && g.dtype() == DType::F32 {
                        if let Some(updated) = fused_sgd_f32(
                            data,
                            g,
                            lr,
                            momentum,
                            dampening,
                            weight_decay,
                            nesterov,
                            &mut buffers[i],
                        ) {
                            return Ok(Some(updated));
                        }
                    }
                    let mut g = g.clone();
                    if weight_decay != 0.0 {
                        g = add_opt(&g, &T::mul_scalar(data, weight_decay)?)?;
                    }
                    if momentum != 0.0 {
                        let buf = match &buffers[i] {
                            Some(b) => T::add(
                                &T::mul_scalar(b, momentum)?,
                                &T::mul_scalar(&g, 1.0 - dampening)?,
                            )?,
                            None => g.clone(),
                        };
                        buffers[i] = Some(buf.clone());
                        g = if nesterov {
                            add_opt(&g, &T::mul_scalar(&buf, momentum)?)?
                        } else {
                            buf
                        };
                    }
                    Ok(Some(T::sub(data, &T::mul_scalar(&g, lr)?)?))
                })?;
                if let Some(updated) = updated {
                    var.set_data(updated)?;
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The pre-fusion optimizer update expressed with tensor ops, used as the
    /// bit-exact reference for the fused F32 SGD kernel.
    fn ref_sgd_step(
        data: &Tensor,
        g: &Tensor,
        lr: f64,
        momentum: f64,
        dampening: f64,
        weight_decay: f64,
        nesterov: bool,
        buffer: &mut Option<Tensor>,
    ) -> Tensor {
        let mut grad = g.clone();
        if weight_decay != 0.0 {
            grad = T::add(&grad, &T::mul_scalar(data, weight_decay).unwrap()).unwrap();
        }
        if momentum != 0.0 {
            let buf = match buffer {
                Some(b) => T::add(
                    &T::mul_scalar(b, momentum).unwrap(),
                    &T::mul_scalar(&grad, 1.0 - dampening).unwrap(),
                )
                .unwrap(),
                None => grad.clone(),
            };
            *buffer = Some(buf.clone());
            grad = if nesterov {
                T::add(&grad, &T::mul_scalar(&buf, momentum).unwrap()).unwrap()
            } else {
                buf
            };
        }
        T::sub(data, &T::mul_scalar(&grad, lr).unwrap()).unwrap()
    }

    fn f32_bits(t: &Tensor) -> Vec<u32> {
        t.to_vec_f32().iter().map(|x| x.to_bits()).collect()
    }

    fn grid(rows: usize, cols: usize, seed: f32, salt: f32) -> Tensor {
        let n = rows * cols;
        let data: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 3.0 + salt)
            .collect();
        Tensor::from_slice_f32(&[rows, cols], &data).unwrap()
    }

    fn assert_step_parity(
        data: &Tensor,
        grad: &Tensor,
        lr: f64,
        momentum: f64,
        dampening: f64,
        weight_decay: f64,
        nesterov: bool,
        steps: usize,
    ) {
        let mut fused_data = data.clone();
        let mut fused_buf: Option<Tensor> = None;
        let mut ref_data = data.clone();
        let mut ref_buf: Option<Tensor> = None;
        for step in 0..steps {
            let expected = ref_sgd_step(
                &ref_data,
                grad,
                lr,
                momentum,
                dampening,
                weight_decay,
                nesterov,
                &mut ref_buf,
            );
            let got = fused_sgd_f32(
                &fused_data,
                grad,
                lr,
                momentum,
                dampening,
                weight_decay,
                nesterov,
                &mut fused_buf,
            )
            .expect("fused kernel accepts dense or transposed-2D F32 gradient");
            assert_eq!(
                f32_bits(&got),
                f32_bits(&expected),
                "step {step} parameter bits differ (lr={lr}, mom={momentum}, damp={dampening}, wd={weight_decay}, nesterov={nesterov})"
            );
            match (&fused_buf, &ref_buf) {
                (Some(a), Some(b)) => assert_eq!(
                    f32_bits(a),
                    f32_bits(b),
                    "step {step} momentum buffer bits differ"
                ),
                (None, None) => {}
                _ => panic!("step {step} momentum buffer presence differs"),
            }
            fused_data = got;
            ref_data = expected;
        }
    }

    #[test]
    fn fused_sgd_matches_generic_bit_for_bit_dense() {
        let data = grid(5, 7, 0.3, -0.4);
        let grad = grid(5, 7, 1.7, 0.2);
        assert_step_parity(&data, &grad, 0.1, 0.0, 0.0, 0.0, false, 1);
        assert_step_parity(&data, &grad, 0.01, 0.0, 0.0, 0.02, false, 3);
        assert_step_parity(&data, &grad, 0.05, 0.9, 0.0, 0.0, true, 4);
        assert_step_parity(&data, &grad, 0.03, 0.8, 0.25, 0.01, false, 4);
        assert_step_parity(&data, &grad, 0.02, 0.9, 0.0, 0.005, true, 3);
    }

    #[test]
    fn fused_sgd_matches_generic_bit_for_bit_transposed_view() {
        let data = grid(5, 7, 0.9, -0.1);
        // Base [7, 5] contiguous transposed gives gradient shape [5, 7]
        // with strides [1, 5], the live backward layout for Linear weights.
        let base = grid(7, 5, 2.3, 0.6);
        let grad = base.transpose(0, 1).unwrap();
        assert_eq!(grad.shape(), data.shape());
        assert_eq!(grad.strides(), &[1, 5]);
        assert!(!grad.is_contiguous());
        assert!(matches!(
            grad_f32_layout(&grad),
            Some(GradF32::Transposed2D { .. })
        ));
        assert_step_parity(&data, &grad, 0.1, 0.0, 0.0, 0.0, false, 1);
        assert_step_parity(&data, &grad, 0.02, 0.9, 0.25, 0.03, false, 4);
        assert_step_parity(&data, &grad, 0.04, 0.7, 0.0, 0.0, true, 3);
        assert_step_parity(&data, &grad, 0.015, 0.6, 0.0, 0.01, true, 3);
    }

    #[test]
    fn fused_sgd_declines_unsupported_layouts_and_sgd_falls_back() {
        let data = grid(2, 12, 0.4, 0.2);
        let base = grid(2, 24, 1.1, -0.3);
        // Row-sliced view: shape [2, 12] with strides [24, 1], neither dense
        // nor the compact transposed-2D layout accepted by the fused kernel.
        let grad = base.slice(&[(0, 2), (0, 12)]).unwrap();
        assert_eq!(grad.shape(), data.shape());
        assert!(!grad.is_contiguous());
        assert!(grad_f32_layout(&grad).is_none());
        let mut buf = None;
        assert!(fused_sgd_f32(&data, &grad, 0.1, 0.0, 0.0, 0.0, false, &mut buf).is_none());

        // Public optimizer path must still produce the generic result when
        // the fused kernel declines the layout.
        let p = Parameter::new("w", Var::leaf_requires_grad(data.clone()).unwrap());
        p.var.set_grad(Some(grad.clone())).unwrap();
        let mut opt = Sgd::with_options(vec![p.clone()], 0.05, 0.9, 0.2, 0.03, false).unwrap();
        let mut ref_buf = None;
        let mut expected = ref_sgd_step(&data, &grad, 0.05, 0.9, 0.2, 0.03, false, &mut ref_buf);
        opt.step();
        assert_eq!(f32_bits(&p.data()), f32_bits(&expected));
        // Second step exercises existing momentum state with the generic path.
        expected = ref_sgd_step(&expected, &grad, 0.05, 0.9, 0.2, 0.03, false, &mut ref_buf);
        opt.step();
        assert_eq!(f32_bits(&p.data()), f32_bits(&expected));
    }

    #[test]
    fn sgd_public_step_matches_generic_with_transposed_gradient() {
        let data = grid(5, 7, 0.1, 0.5);
        let base = grid(7, 5, 0.7, -0.2);
        let grad = base.transpose(0, 1).unwrap();
        let p = Parameter::new("w", Var::leaf_requires_grad(data.clone()).unwrap());
        p.var.set_grad(Some(grad.clone())).unwrap();
        let mut opt = Sgd::with_options(vec![p.clone()], 0.02, 0.9, 0.0, 0.01, true).unwrap();
        let mut ref_buf = None;
        let mut expected = data;
        for _ in 0..3 {
            expected = ref_sgd_step(&expected, &grad, 0.02, 0.9, 0.0, 0.01, true, &mut ref_buf);
            opt.step();
            assert_eq!(f32_bits(&p.data()), f32_bits(&expected));
        }
        // State dict exposes the fused momentum buffer and round-trips it.
        let sd = opt.state_dict();
        assert!(sd.iter().any(|(k, _)| k == "sgd.momentum.0"));
        let mut restored = Sgd::with_options(vec![p.clone()], 0.02, 0.9, 0.0, 0.01, true).unwrap();
        restored.load_state_dict(&sd).unwrap();
        assert_eq!(restored.step_count(), 3);
    }
}
