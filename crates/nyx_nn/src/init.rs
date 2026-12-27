//! Deterministic parameter initialisers.
//!
//! All initialisers use `nyx_tensor::Rng` (SplitMix64 + Box-Muller), so a given
//! seed produces identical tensors across runs and platforms.

use nyx_tensor::{DType, Rng, Tensor};

use crate::{NnError, Result};

fn check_shape(shape: &[usize]) -> Result<usize> {
    let mut n = 1usize;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| NnError::Invalid("shape overflows usize".to_string()))?;
    }
    Ok(n)
}

fn finish(shape: &[usize], vals: &[f64], dtype: DType) -> Result<Tensor> {
    if !dtype.is_float() {
        return Err(NnError::Invalid(format!(
            "initialisers require a floating-point dtype, got {}",
            dtype.name()
        )));
    }
    Ok(Tensor::from_slice_with_dtype(shape, vals, dtype)?)
}

/// Uniform samples in `[low, high)`.
pub fn uniform(shape: &[usize], low: f64, high: f64, dtype: DType, seed: u64) -> Result<Tensor> {
    if !(high >= low) {
        return Err(NnError::Invalid(format!(
            "uniform requires high >= low, got low={} high={}",
            low, high
        )));
    }
    let n = check_shape(shape)?;
    let mut rng = Rng::new(seed);
    let vals: Vec<f64> = (0..n)
        .map(|_| low + (high - low) * rng.next_f64())
        .collect();
    finish(shape, &vals, dtype)
}

/// Normal samples with the given mean and standard deviation.
pub fn normal(shape: &[usize], mean: f64, std: f64, dtype: DType, seed: u64) -> Result<Tensor> {
    if std < 0.0 || !std.is_finite() {
        return Err(NnError::Invalid(format!("invalid normal std {}", std)));
    }
    let n = check_shape(shape)?;
    let mut rng = Rng::new(seed);
    let vals: Vec<f64> = (0..n).map(|_| mean + std * rng.normal()).collect();
    finish(shape, &vals, dtype)
}

/// Constant tensor.
pub fn constant(shape: &[usize], value: f64, dtype: DType) -> Result<Tensor> {
    check_shape(shape)?;
    if !dtype.is_float() {
        return Err(NnError::Invalid(format!(
            "constant initialiser requires a floating-point dtype, got {}",
            dtype.name()
        )));
    }
    Ok(Tensor::full(shape, value, dtype))
}

/// Xavier/Glorot uniform using `fan_in` and `fan_out`.
pub fn xavier_uniform(
    shape: &[usize],
    fan_in: usize,
    fan_out: usize,
    dtype: DType,
    seed: u64,
) -> Result<Tensor> {
    if fan_in == 0 || fan_out == 0 {
        return Err(NnError::Invalid(
            "xavier fan_in/fan_out must be positive".to_string(),
        ));
    }
    let limit = (6.0 / (fan_in + fan_out) as f64).sqrt();
    uniform(shape, -limit, limit, dtype, seed)
}

/// Xavier/Glorot normal.
pub fn xavier_normal(
    shape: &[usize],
    fan_in: usize,
    fan_out: usize,
    dtype: DType,
    seed: u64,
) -> Result<Tensor> {
    if fan_in == 0 || fan_out == 0 {
        return Err(NnError::Invalid(
            "xavier fan_in/fan_out must be positive".to_string(),
        ));
    }
    let std = (2.0 / (fan_in + fan_out) as f64).sqrt();
    normal(shape, 0.0, std, dtype, seed)
}

/// Kaiming/He uniform (default `a = sqrt(5)` gives the classic
/// `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` bound).
pub fn kaiming_uniform(shape: &[usize], fan_in: usize, dtype: DType, seed: u64) -> Result<Tensor> {
    if fan_in == 0 {
        return Err(NnError::Invalid(
            "kaiming fan_in must be positive".to_string(),
        ));
    }
    let bound = 1.0 / (fan_in as f64).sqrt();
    uniform(shape, -bound, bound, dtype, seed)
}

/// Kaiming/He normal.
pub fn kaiming_normal(shape: &[usize], fan_in: usize, dtype: DType, seed: u64) -> Result<Tensor> {
    if fan_in == 0 {
        return Err(NnError::Invalid(
            "kaiming fan_in must be positive".to_string(),
        ));
    }
    normal(shape, 0.0, (2.0 / fan_in as f64).sqrt(), dtype, seed)
}

/// Truncated normal (resamples values outside two standard deviations).
pub fn truncated_normal(
    shape: &[usize],
    mean: f64,
    std: f64,
    dtype: DType,
    seed: u64,
) -> Result<Tensor> {
    if std < 0.0 || !std.is_finite() {
        return Err(NnError::Invalid(format!(
            "invalid truncated normal std {}",
            std
        )));
    }
    let n = check_shape(shape)?;
    let mut rng = Rng::new(seed);
    let mut vals = Vec::with_capacity(n);
    while vals.len() < n {
        let x = rng.normal();
        if x.abs() <= 2.0 {
            vals.push(mean + std * x);
        }
    }
    finish(shape, &vals, dtype)
}

/// Orthogonal initialisation via Gram-Schmidt on the rows of a normal matrix.
/// Only defined for 2-D shapes.
pub fn orthogonal(shape: &[usize], gain: f64, dtype: DType, seed: u64) -> Result<Tensor> {
    if shape.len() != 2 {
        return Err(NnError::Invalid(format!(
            "orthogonal initialisation expects a 2-D shape, got {:?}",
            shape
        )));
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows > cols {
        return Err(NnError::Invalid(
            "orthogonal initialisation requires rows <= cols".to_string(),
        ));
    }
    let raw = normal(shape, 0.0, 1.0, DType::F64, seed)?;
    let mut mat = raw.to_vec_f64();
    for r in 0..rows {
        for prev in 0..r {
            let mut dot = 0.0;
            for c in 0..cols {
                dot += mat[r * cols + c] * mat[prev * cols + c];
            }
            for c in 0..cols {
                mat[r * cols + c] -= dot * mat[prev * cols + c];
            }
        }
        let norm = (0..cols)
            .map(|c| mat[r * cols + c] * mat[r * cols + c])
            .sum::<f64>()
            .sqrt();
        if norm < 1e-12 {
            return Err(NnError::Invalid(
                "orthogonal initialisation produced a degenerate row".to_string(),
            ));
        }
        for c in 0..cols {
            mat[r * cols + c] = mat[r * cols + c] / norm * gain;
        }
    }
    finish(shape, &mat, dtype)
}

/// Deterministic zero initialiser.
pub fn zeros(shape: &[usize], dtype: DType) -> Result<Tensor> {
    check_shape(shape)?;
    if !dtype.is_float() {
        return Err(NnError::Invalid(format!(
            "zeros initialiser requires a floating-point dtype, got {}",
            dtype.name()
        )));
    }
    Ok(Tensor::zeros(shape, dtype))
}
