//! Neural-network kernels: activations, normalisation, convolution, pooling,
//! embedding and tensor joining.  All kernels operate on arbitrary leading
//! batch dimensions where the semantics allow it.

use std::sync::Arc;

use crate::ops::{unary_map, BinaryOp};
use crate::{
    broadcast_shape, contiguous_strides, AlignedVec, DType, Device, Result, Storage, Tensor,
    TensorError,
};

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

fn float_out(a: &Tensor) -> DType {
    if a.dtype().is_float() {
        a.dtype()
    } else {
        DType::F32
    }
}

/// An optional f32 parameter (weight/bias) resolved to a contiguous slice.
/// Compact contiguous F32 tensors are borrowed in place (no allocation or
/// f64 round-trip); non-contiguous F32 views are copied once; other dtypes
/// are converted to f32.
enum ParamF32<'a> {
    None,
    Borrowed(&'a [f32]),
    ContigTensor(Tensor),
    Converted(Vec<f32>),
}

impl ParamF32<'_> {
    fn as_slice(&self) -> Option<&[f32]> {
        match self {
            ParamF32::None => None,
            ParamF32::Borrowed(s) => Some(s),
            ParamF32::ContigTensor(t) => {
                let s = t.storage.as_f32_slice().expect("F32 storage");
                Some(&s[t.offset..t.offset + t.numel()])
            }
            ParamF32::Converted(v) => Some(v.as_slice()),
        }
    }
}

fn resolve_f32_param<'a>(
    tensor: Option<&'a Tensor>,
    what: &str,
    expected: usize,
) -> Result<ParamF32<'a>> {
    let (param, len) = match tensor {
        None => return Ok(ParamF32::None),
        Some(t) if t.dtype() == DType::F32 => {
            let s = t.storage.as_f32_slice().expect("F32 storage");
            if t.is_contiguous() && t.offset + t.numel() <= s.len() {
                let len = t.numel();
                (ParamF32::Borrowed(&s[t.offset..t.offset + len]), len)
            } else {
                let c = t.contiguous();
                let len = c.numel();
                (ParamF32::ContigTensor(c), len)
            }
        }
        Some(t) => {
            let v = t.contiguous().to_vec_f32();
            let len = v.len();
            (ParamF32::Converted(v), len)
        }
    };
    if len != expected {
        return Err(TensorError::ShapeMismatch(format!(
            "{} has {} elements, expected {}",
            what, len, expected
        )));
    }
    Ok(param)
}

/// Apply a scalar f32 function to a contiguous tensor without f64
/// round-trips.  Closure inlining produces tight vectorisable loops.
fn map_f32(a: &Tensor, f: impl Fn(f32) -> f32) -> Tensor {
    let src = a.compact_cow();
    let n = src.numel();
    // SAFETY: the loop below writes every one of the `n` output elements.
    let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
    if n > 0 {
        let xs = src.storage.as_f32_slice().expect("F32 storage");
        let out = st.as_f32_slice_mut().expect("F32 output storage");
        let x = &xs[src.offset..src.offset + n];
        for i in 0..n {
            out[i] = f(x[i]);
        }
    }
    Tensor::from_storage(
        st,
        src.shape.clone(),
        contiguous_strides(&src.shape),
        0,
        Device::Cpu,
    )
}

/// Apply a kernel `f(x_slice, out_slice)` that writes every output element
/// into a fresh contiguous F32 tensor without a zero-fill pass.
fn map_f32_out(a: &Tensor, kernel: impl FnOnce(&[f32], &mut [f32])) -> Tensor {
    let src = a.compact_cow();
    let n = src.numel();
    // SAFETY: every caller passes a runtime-dispatched activation kernel (or
    // equivalent closure) that writes all `n` output elements.  When `n == 0`
    // the buffer is empty and the kernel is not called.
    let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
    if n > 0 {
        let xs = src.storage.as_f32_slice().expect("F32 storage");
        let out = st.as_f32_slice_mut().expect("F32 output storage");
        kernel(&xs[src.offset..src.offset + n], &mut out[..n]);
    }
    Tensor::from_storage(
        st,
        src.shape.clone(),
        contiguous_strides(&src.shape),
        0,
        Device::Cpu,
    )
}

/// Apply a runtime-dispatched `vecmath` kernel to a contiguous F64 tensor.
///
/// The fused elementwise evaluator (`nyx_uir::eval`) uses the same kernels, so
/// an unfused chain of these tensor ops and its fused equivalent produce
/// bit-identical F64 outputs on every dispatch path.
fn map_f64_vecmath(a: &Tensor, op: crate::vecmath::MathUnary) -> Tensor {
    let src = a.compact_cow();
    let n = src.numel();
    // SAFETY: every element is first copied from `src` (or the buffer is empty)
    // and then transformed in place by `unary_f64`.
    let mut st = Storage::F64(unsafe { AlignedVec::uninit(n) });
    if n > 0 {
        let xs = src.storage.as_f64_slice().expect("F64 storage");
        let out = st.as_f64_slice_mut().expect("F64 output storage");
        out[..n].copy_from_slice(&xs[src.offset..src.offset + n]);
        crate::vecmath::unary_f64(op, &mut out[..n]);
    }
    Tensor::from_storage(
        st,
        src.shape.clone(),
        contiguous_strides(&src.shape),
        0,
        Device::Cpu,
    )
}

pub fn sigmoid(a: &Tensor) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        return Ok(map_f32_out(a, crate::cpu::sigmoid_f32));
    }
    if a.dtype() == DType::F64 {
        return Ok(map_f64_vecmath(a, crate::vecmath::MathUnary::Sigmoid));
    }
    let out = float_out(a);
    let src = a.contiguous();
    let mut t = Tensor::zeros(&src.shape, out);
    for i in 0..src.numel() {
        t.storage_mut()
            .set_f64(i, sigmoid_f64(src.storage.get_f64(i)));
    }
    Ok(t)
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn tanh(a: &Tensor) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        return Ok(map_f32_out(a, crate::cpu::tanh_f32));
    }
    if a.dtype() == DType::F64 {
        return Ok(map_f64_vecmath(a, crate::vecmath::MathUnary::Tanh));
    }
    let out = float_out(a);
    let src = a.contiguous();
    let mut t = Tensor::zeros(&src.shape, out);
    for i in 0..src.numel() {
        t.storage_mut().set_f64(i, src.storage.get_f64(i).tanh());
    }
    Ok(t)
}

pub fn relu(a: &Tensor) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        return Ok(map_f32_out(a, crate::cpu::relu_f32));
    }
    if a.dtype().is_float() {
        unary_map(a, |x| if x > 0.0 { x } else { 0.0 })
    } else {
        let src = a.contiguous();
        let mut t = Tensor::zeros(&src.shape, src.dtype());
        for i in 0..src.numel() {
            t.storage_mut().set_i64(i, src.storage.get_i64(i).max(0));
        }
        Ok(t)
    }
}

pub fn leaky_relu(a: &Tensor, negative_slope: f64) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        let slope = negative_slope as f32;
        return Ok(map_f32_out(a, move |x, out| {
            crate::cpu::leaky_relu_f32(x, out, slope)
        }));
    }
    let out = float_out(a);
    let src = a.contiguous();
    let mut t = Tensor::zeros(&src.shape, out);
    for i in 0..src.numel() {
        let x = src.storage.get_f64(i);
        t.storage_mut()
            .set_f64(i, if x > 0.0 { x } else { x * negative_slope });
    }
    Ok(t)
}

/// Abramowitz & Stegun 7.1.26 approximation of erf, max absolute error 1.5e-7.
pub fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

/// Exact GELU (using erf approximation) or the tanh approximation.
pub fn gelu(a: &Tensor, approximate_tanh: bool) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        if approximate_tanh {
            return Ok(map_f32_out(a, crate::cpu::gelu_tanh_f32));
        }
        return Ok(map_f32_out(a, crate::cpu::gelu_f32));
    }
    let out = float_out(a);
    let src = a.contiguous();
    let mut t = Tensor::zeros(&src.shape, out);
    let c = (2.0 / std::f64::consts::PI).sqrt();
    for i in 0..src.numel() {
        let x = src.storage.get_f64(i);
        let y = if approximate_tanh {
            0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
        } else {
            0.5 * x * (1.0 + erf_approx(x / std::f64::consts::SQRT_2))
        };
        t.storage_mut().set_f64(i, y);
    }
    Ok(t)
}

pub fn silu(a: &Tensor) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        return Ok(map_f32_out(a, crate::cpu::silu_f32));
    }
    if a.dtype() == DType::F64 {
        return Ok(map_f64_vecmath(a, crate::vecmath::MathUnary::Silu));
    }
    let out = float_out(a);
    let src = a.contiguous();
    let mut t = Tensor::zeros(&src.shape, out);
    for i in 0..src.numel() {
        let x = src.storage.get_f64(i);
        t.storage_mut().set_f64(i, x * sigmoid_f64(x));
    }
    Ok(t)
}

pub fn exp(a: &Tensor) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        return Ok(map_f32_out(a, crate::cpu::exp_f32));
    }
    if a.dtype() == DType::F64 {
        return Ok(map_f64_vecmath(a, crate::vecmath::MathUnary::Exp));
    }
    unary_map(a, |x| x.exp())
}

pub fn log(a: &Tensor) -> Result<Tensor> {
    if a.dtype() == DType::F32 {
        return Ok(map_f32(a, |x| x.ln()));
    }
    unary_map(a, |x| x.ln())
}

// ---------------------------------------------------------------------------
// Softmax family
// ---------------------------------------------------------------------------

fn normalize_axis(axis: isize, ndim: usize) -> Result<usize> {
    if ndim == 0 {
        return Err(TensorError::InvalidArgument(
            "softmax requires at least a 1-D tensor".to_string(),
        ));
    }
    let a = if axis < 0 { axis + ndim as isize } else { axis };
    if a < 0 || a >= ndim as isize {
        return Err(TensorError::InvalidArgument(format!(
            "axis {} out of range for rank {}",
            axis, ndim
        )));
    }
    Ok(a as usize)
}

/// Contiguous last-axis f32 softmax/log-softmax: one pass for max, one for
/// exp/sum, one for output; f32 math with no f64 scratch and row parallelism
/// through the shared tensor thread pool.
fn softmax_last_axis_f32(src: &Tensor, axis_len: usize, outer: usize, log: bool) -> Tensor {
    let n = src.numel();
    // SAFETY: the row closure below writes every element of every row (each
    // branch fills the whole destination row).
    let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
    if n > 0 {
        let xs = src.storage.as_f32_slice().expect("F32 storage");
        let base = src.offset;
        let out = st.as_f32_slice_mut().expect("F32 output storage");
        crate::cpu::parallel_rows_f32(out, outer, axis_len, |r, dst| {
            let x = &xs[base + r * axis_len..base + (r + 1) * axis_len];
            // Runtime-dispatched AVX1/scalar max reduction (NaN-ignoring, same
            // semantics as a `-inf`-seeded `f32::max` fold).
            let m = crate::cpu::row_max_f32(x);
            let sum = if m == f32::NEG_INFINITY {
                // All -inf (or empty) slice: exp gives 0; normalisation yields NaN.
                for d in dst.iter_mut() {
                    *d = 0.0;
                }
                0.0f32
            } else {
                // AVX1/scalar exp + sum pass (runtime dispatched).
                crate::cpu::softmax_exp_row_f32(x, dst, m)
            };
            if log {
                // Compute (x - max) - log(sum) rather than x - (max + log(sum)):
                // identical mathematically, but avoids catastrophic cancellation
                // when |max| is large (e.g. logits around -1000).
                if m == f32::NEG_INFINITY {
                    for d in dst.iter_mut() {
                        *d = f32::NAN;
                    }
                } else {
                    let log_sum = sum.ln();
                    for j in 0..axis_len {
                        dst[j] = (x[j] - m) - log_sum;
                    }
                }
            } else {
                crate::cpu::scale_f32_inplace(dst, 1.0 / sum);
            }
        });
    }
    Tensor::from_storage(
        st,
        src.shape.clone(),
        contiguous_strides(&src.shape),
        0,
        Device::Cpu,
    )
}

/// Numerically stable softmax along `axis` (negative axes allowed).
/// Subtracting the per-slice maximum makes overflow impossible for finite
/// inputs; all-`-inf` slices produce NaN like PyTorch/NumPy.
pub fn softmax(a: &Tensor, axis: isize) -> Result<Tensor> {
    let axis = normalize_axis(axis, a.ndim())?;
    let out_dtype = float_out(a);
    if a.dtype() == DType::F32 {
        let axis_len = a.shape[axis];
        let outer: usize = a.shape[..axis].iter().product();
        let inner: usize = a.shape[axis + 1..].iter().product();
        if inner == 1 {
            let src = a.compact_cow();
            return Ok(softmax_last_axis_f32(&src, axis_len, outer, false));
        }
    }
    let src = a.contiguous();
    let shape = src.shape.clone();
    let axis_len = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out = Tensor::zeros(&shape, out_dtype);
    // Work in f64 scratch so float32 inputs do not lose precision in the
    // normalisation step, then round once to the output dtype.
    let mut slice = vec![0.0f64; axis_len];
    for o in 0..outer {
        for i in 0..inner {
            let mut m = f64::NEG_INFINITY;
            for p in 0..axis_len {
                let v = src.storage.get_f64((o * axis_len + p) * inner + i);
                slice[p] = v;
                if v > m {
                    m = v;
                }
            }
            let mut sum = 0.0f64;
            for p in 0..axis_len {
                let e = if slice[p] == f64::NEG_INFINITY || m == f64::NEG_INFINITY {
                    0.0
                } else {
                    (slice[p] - m).exp()
                };
                slice[p] = e;
                sum += e;
            }
            for p in 0..axis_len {
                out.storage_mut()
                    .set_f64((o * axis_len + p) * inner + i, slice[p] / sum);
            }
        }
    }
    Ok(out)
}

/// Contiguous last-axis f32 softmax with a fused pre-scale: equivalent to
/// `softmax(scalar_op(a, scale, Mul), axis)` bit-for-bit, without writing the
/// scaled intermediate tensor.
fn softmax_last_axis_scaled_f32(src: &Tensor, axis_len: usize, outer: usize, scale: f32) -> Tensor {
    let n = src.numel();
    // SAFETY: the row closure below writes every element of every row (each
    // branch fills the whole destination row).
    let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
    if n > 0 {
        let xs = src.storage.as_f32_slice().expect("F32 storage");
        let base = src.offset;
        let out = st.as_f32_slice_mut().expect("F32 output storage");
        crate::cpu::parallel_rows_f32(out, outer, axis_len, |r, dst| {
            let x = &xs[base + r * axis_len..base + (r + 1) * axis_len];
            // The maximum of the rounded f32 products `x * scale` matches
            // `row_max_f32` applied to an unfused scalar multiply.
            let m = crate::cpu::row_max_scaled_f32(x, scale);
            let sum = if m == f32::NEG_INFINITY {
                // All -inf (or empty) scaled slice: exp gives 0; the final
                // normalization step yields NaN, exactly like unfused softmax.
                for d in dst.iter_mut() {
                    *d = 0.0;
                }
                0.0f32
            } else {
                crate::cpu::softmax_exp_row_scaled_f32(x, dst, m, scale)
            };
            crate::cpu::scale_f32_inplace(dst, 1.0 / sum);
        });
    }
    Tensor::from_storage(
        st,
        src.shape.clone(),
        contiguous_strides(&src.shape),
        0,
        Device::Cpu,
    )
}

/// Softmax of `a * scale` along `axis` (negative axes allowed).
///
/// Bit-for-bit equivalent to
/// `softmax(scalar_op(a, scale, BinaryOp::Mul)?, axis)`: each elementwise f32
/// product is rounded before the row maximum and subtraction.  Contiguous f32
/// inputs normalized along the last axis fuse the multiply into the max and
/// exp/sum passes and never materialize the scaled intermediate; all other
/// shapes and dtypes use the exact unfused fallback.
pub fn softmax_scaled(a: &Tensor, scale: f64, axis: isize) -> Result<Tensor> {
    let axis = normalize_axis(axis, a.ndim())?;
    if a.dtype() == DType::F32 {
        let axis_len = a.shape[axis];
        let outer: usize = a.shape[..axis].iter().product();
        let inner: usize = a.shape[axis + 1..].iter().product();
        if inner == 1 {
            let src = a.compact_cow();
            return Ok(softmax_last_axis_scaled_f32(
                &src,
                axis_len,
                outer,
                scale as f32,
            ));
        }
    }
    let scaled = crate::ops::scalar_op(a, scale, BinaryOp::Mul)?;
    softmax(&scaled, axis as isize)
}

/// Numerically stable log-softmax along `axis`.
pub fn log_softmax(a: &Tensor, axis: isize) -> Result<Tensor> {
    let axis = normalize_axis(axis, a.ndim())?;
    let out_dtype = float_out(a);
    if a.dtype() == DType::F32 {
        let axis_len = a.shape[axis];
        let outer: usize = a.shape[..axis].iter().product();
        let inner: usize = a.shape[axis + 1..].iter().product();
        if inner == 1 {
            let src = a.compact_cow();
            return Ok(softmax_last_axis_f32(&src, axis_len, outer, true));
        }
    }
    let src = a.contiguous();
    let shape = src.shape.clone();
    let axis_len = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out = Tensor::zeros(&shape, out_dtype);
    let mut slice = vec![0.0f64; axis_len];
    for o in 0..outer {
        for i in 0..inner {
            let mut m = f64::NEG_INFINITY;
            for p in 0..axis_len {
                let v = src.storage.get_f64((o * axis_len + p) * inner + i);
                slice[p] = v;
                if v > m {
                    m = v;
                }
            }
            let mut sum = 0.0f64;
            for p in 0..axis_len {
                let e = if slice[p] == f64::NEG_INFINITY || m == f64::NEG_INFINITY {
                    0.0
                } else {
                    (slice[p] - m).exp()
                };
                sum += e;
            }
            let lse = m + sum.ln();
            for p in 0..axis_len {
                out.storage_mut()
                    .set_f64((o * axis_len + p) * inner + i, slice[p] - lse);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

/// Layer normalisation over the trailing `normalized_shape` dimensions.
///
/// `weight` and `bias` must either be `None` or broadcast to `normalized_shape`.
/// Statistics are computed per normalised group and the biased variance is
/// used (matching PyTorch `torch.nn.LayerNorm`).
pub fn layer_norm(
    a: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    if normalized_shape.is_empty() || normalized_shape.len() > a.ndim() {
        return Err(TensorError::InvalidArgument(format!(
            "layer_norm normalized_shape {:?} incompatible with input {:?}",
            normalized_shape, a.shape
        )));
    }
    let lead = a.ndim() - normalized_shape.len();
    if &a.shape[lead..] != normalized_shape {
        return Err(TensorError::ShapeMismatch(format!(
            "layer_norm input tail {:?} does not match normalized_shape {:?}",
            &a.shape[lead..],
            normalized_shape
        )));
    }
    let group: usize = normalized_shape.iter().product();
    if group == 0 {
        return Err(TensorError::InvalidArgument(
            "layer_norm over zero-sized dimension".to_string(),
        ));
    }
    let batch: usize = a.shape[..lead].iter().product();
    let out_dtype = float_out(a);
    let src = a.compact_cow();
    // Native f32 LayerNorm: f32 statistics and affine transform, row-parallel.
    if src.dtype() == DType::F32 && out_dtype == DType::F32 {
        let n = src.numel();
        // SAFETY: when n > 0 the row closure writes every element of every
        // `batch` rows (n == batch * group); n == 0 yields an empty buffer.
        let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
        if n > 0 {
            let w32 = resolve_f32_param(weight, "layer_norm weight", group)?;
            let b32 = resolve_f32_param(bias, "layer_norm bias", group)?;
            let xs = src.storage.as_f32_slice().expect("F32 storage");
            let base = src.offset;
            let out = st.as_f32_slice_mut().expect("F32 output storage");
            let eps32 = eps as f32;
            let inv_group = 1.0f32 / group as f32;
            let wslice = w32.as_slice();
            let bslice = b32.as_slice();
            crate::cpu::parallel_rows_f32(out, batch, group, |r, dst| {
                let x = &xs[base + r * group..base + (r + 1) * group];
                crate::cpu::layer_norm_row_f32(x, dst, wslice, bslice, eps32, inv_group);
            });
        }
        return Ok(Tensor::from_storage(
            st,
            src.shape.clone(),
            contiguous_strides(&src.shape),
            0,
            Device::Cpu,
        ));
    }
    let mut out = Tensor::zeros(&src.shape, out_dtype);
    let wv = match weight {
        Some(w) => Some(w.contiguous().to_vec_f64()),
        None => None,
    };
    let bv = match bias {
        Some(b) => Some(b.contiguous().to_vec_f64()),
        None => None,
    };
    if let Some(ref w) = wv {
        if w.len() != group {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm weight has {} elements, expected {}",
                w.len(),
                group
            )));
        }
    }
    if let Some(ref b) = bv {
        if b.len() != group {
            return Err(TensorError::ShapeMismatch(format!(
                "layer_norm bias has {} elements, expected {}",
                b.len(),
                group
            )));
        }
    }
    for r in 0..batch.max(1) {
        let base = r * group;
        let mut mean = 0.0f64;
        for i in 0..group {
            mean += src.storage.get_f64(base + i);
        }
        mean /= group as f64;
        let mut var = 0.0f64;
        for i in 0..group {
            let d = src.storage.get_f64(base + i) - mean;
            var += d * d;
        }
        var /= group as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..group {
            let mut y = (src.storage.get_f64(base + i) - mean) * inv;
            if let Some(ref w) = wv {
                y *= w[i];
            }
            if let Some(ref b) = bv {
                y += b[i];
            }
            out.storage_mut().set_f64(base + i, y);
        }
    }
    Ok(out)
}

/// Root-mean-square normalisation over the trailing dimension(s).
pub fn rms_norm(
    a: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    if normalized_shape.is_empty() || normalized_shape.len() > a.ndim() {
        return Err(TensorError::InvalidArgument(format!(
            "rms_norm normalized_shape {:?} incompatible with input {:?}",
            normalized_shape, a.shape
        )));
    }
    let lead = a.ndim() - normalized_shape.len();
    if &a.shape[lead..] != normalized_shape {
        return Err(TensorError::ShapeMismatch(format!(
            "rms_norm input tail {:?} does not match {:?}",
            &a.shape[lead..],
            normalized_shape
        )));
    }
    let group: usize = normalized_shape.iter().product();
    let batch: usize = a.shape[..lead].iter().product();
    let out_dtype = float_out(a);
    let src = a.compact_cow();
    if group == 0 {
        return Err(TensorError::InvalidArgument(
            "rms_norm over zero-sized dimension".to_string(),
        ));
    }
    // Native f32 RMSNorm: sum of squares in f32, row-parallel.
    if src.dtype() == DType::F32 && out_dtype == DType::F32 {
        let n = src.numel();
        // SAFETY: when n > 0 the row closure writes every element of every
        // `batch` rows (n == batch * group); n == 0 yields an empty buffer.
        let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
        if n > 0 {
            let w32 = resolve_f32_param(weight, "rms_norm weight", group)?;
            let xs = src.storage.as_f32_slice().expect("F32 storage");
            let base = src.offset;
            let out = st.as_f32_slice_mut().expect("F32 output storage");
            let eps32 = eps as f32;
            let inv_group = 1.0f32 / group as f32;
            let wslice = w32.as_slice();
            crate::cpu::parallel_rows_f32(out, batch, group, |r, dst| {
                let x = &xs[base + r * group..base + (r + 1) * group];
                crate::cpu::rms_norm_row_f32(x, dst, wslice, eps32, inv_group);
            });
        }
        return Ok(Tensor::from_storage(
            st,
            src.shape.clone(),
            contiguous_strides(&src.shape),
            0,
            Device::Cpu,
        ));
    }
    let mut out = Tensor::zeros(&src.shape, out_dtype);
    let wv = match weight {
        Some(w) => {
            let v = w.contiguous().to_vec_f64();
            if v.len() != group {
                return Err(TensorError::ShapeMismatch(format!(
                    "rms_norm weight has {} elements, expected {}",
                    v.len(),
                    group
                )));
            }
            Some(v)
        }
        None => None,
    };
    for r in 0..batch.max(1) {
        let base = r * group;
        let mut ss = 0.0f64;
        for i in 0..group {
            let x = src.storage.get_f64(base + i);
            ss += x * x;
        }
        let inv = 1.0 / (ss / group as f64 + eps).sqrt();
        for i in 0..group {
            let mut y = src.storage.get_f64(base + i) * inv;
            if let Some(ref w) = wv {
                y *= w[i];
            }
            out.storage_mut().set_f64(base + i, y);
        }
    }
    Ok(out)
}

/// Batch normalisation for 2-D `[N, C]` or 4-D `[N, C, H, W]` (or 3-D
/// `[N, C, L]`) inputs.  In training mode the batch statistics are returned so
/// callers can update running estimates; in eval mode `running_mean` and
/// `running_var` are used.
pub fn batch_norm(
    a: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> Result<(Tensor, Option<Tensor>, Option<Tensor>)> {
    if a.ndim() < 2 {
        return Err(TensorError::InvalidArgument(
            "batch_norm expects at least 2-D input [N, C, ...]".to_string(),
        ));
    }
    let n = a.shape[0];
    let c = a.shape[1];
    let spatial: usize = a.shape[2..].iter().product();
    let out_dtype = float_out(a);
    let src = a.contiguous();
    let mut out = Tensor::zeros(&src.shape, out_dtype);
    let mut mean = vec![0.0f64; c];
    let mut var = vec![0.0f64; c];
    let count = (n * spatial) as f64;
    if count == 0.0 {
        return Err(TensorError::InvalidArgument(
            "batch_norm over empty batch".to_string(),
        ));
    }
    if training {
        for ch in 0..c {
            let mut m = 0.0;
            for ni in 0..n {
                for s in 0..spatial {
                    m += src.storage.get_f64((ni * c + ch) * spatial + s);
                }
            }
            m /= count;
            let mut v = 0.0;
            for ni in 0..n {
                for s in 0..spatial {
                    let d = src.storage.get_f64((ni * c + ch) * spatial + s) - m;
                    v += d * d;
                }
            }
            v /= count;
            mean[ch] = m;
            var[ch] = v;
        }
    } else {
        let rm = running_mean
            .ok_or_else(|| {
                TensorError::InvalidArgument("batch_norm eval mode needs running_mean".to_string())
            })?
            .contiguous();
        let rv = running_var
            .ok_or_else(|| {
                TensorError::InvalidArgument("batch_norm eval mode needs running_var".to_string())
            })?
            .contiguous();
        if rm.numel() != c || rv.numel() != c {
            return Err(TensorError::ShapeMismatch(format!(
                "batch_norm running stats length {} / {} != channels {}",
                rm.numel(),
                rv.numel(),
                c
            )));
        }
        for ch in 0..c {
            mean[ch] = rm.storage.get_f64(ch);
            var[ch] = rv.storage.get_f64(ch);
        }
    }
    let wv = weight.map(|w| w.contiguous().to_vec_f64());
    let bv = bias.map(|b| b.contiguous().to_vec_f64());
    if let Some(ref w) = wv {
        if w.len() != c {
            return Err(TensorError::ShapeMismatch(format!(
                "batch_norm weight length {} != channels {}",
                w.len(),
                c
            )));
        }
    }
    if let Some(ref b) = bv {
        if b.len() != c {
            return Err(TensorError::ShapeMismatch(format!(
                "batch_norm bias length {} != channels {}",
                b.len(),
                c
            )));
        }
    }
    for ni in 0..n {
        for ch in 0..c {
            let inv = 1.0 / (var[ch] + eps).sqrt();
            let w = wv.as_ref().map(|w| w[ch]).unwrap_or(1.0);
            let b = bv.as_ref().map(|b| b[ch]).unwrap_or(0.0);
            for s in 0..spatial {
                let idx = (ni * c + ch) * spatial + s;
                let y = (src.storage.get_f64(idx) - mean[ch]) * inv * w + b;
                out.storage_mut().set_f64(idx, y);
            }
        }
    }
    if training {
        let new_mean = Tensor::from_slice_f64(&[c], &mean)?;
        let new_var = Tensor::from_slice_f64(&[c], &var)?;
        let _ = momentum;
        Ok((out, Some(new_mean), Some(new_var)))
    } else {
        Ok((out, None, None))
    }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

/// Gather rows of `weight` (`[V, D]`, or `[V, ...]`) for integer `indices`.
pub fn embedding(weight: &Tensor, indices: &Tensor) -> Result<Tensor> {
    if weight.ndim() < 2 {
        return Err(TensorError::ShapeMismatch(format!(
            "embedding weight must be at least 2-D, got {:?}",
            weight.shape
        )));
    }
    let vocab = weight.shape[0];
    let row: usize = weight.shape[1..].iter().product();
    // Borrow directly when the weight already spans a dense row-major range;
    // `contiguous()` clones the Tensor struct (shape/strides Vecs) even when
    // no copy is needed.
    let w_total = vocab.saturating_mul(row);
    let w_dense = weight.is_contiguous()
        && weight
            .offset
            .checked_add(w_total)
            .map_or(false, |end| end <= weight.storage.len());
    let w_owned;
    let wc: &Tensor = if w_dense {
        weight
    } else {
        w_owned = weight.contiguous();
        &w_owned
    };
    let n = indices.numel();
    let tail = &weight.shape[1..];
    let mut out_shape = Vec::with_capacity(indices.ndim() + tail.len());
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(tail);
    let idx_dense = indices.is_contiguous()
        && indices
            .offset
            .checked_add(n)
            .map_or(false, |end| end <= indices.storage.len());
    let idx_owned;
    let idx_c: &Tensor = if idx_dense {
        indices
    } else {
        idx_owned = indices.contiguous();
        &idx_owned
    };
    // Native f32 gather: validate indices, then copy raw row slices.
    if wc.dtype() == DType::F32 && !indices.dtype().is_float() {
        // Borrow native I64/I32 index storage directly (no per-call Vec
        // allocation on the common token-id path); other integer/bool dtypes
        // fall back to the conversion helper.
        enum Ids<'a> {
            I64(&'a [i64]),
            I32(&'a [i32]),
            Owned(Vec<i64>),
        }
        let ids = match &*idx_c.storage {
            Storage::I64(v) if idx_c.offset + n <= v.len() => {
                Ids::I64(&v.as_slice()[idx_c.offset..idx_c.offset + n])
            }
            Storage::I32(v) if idx_c.offset + n <= v.len() => {
                Ids::I32(&v.as_slice()[idx_c.offset..idx_c.offset + n])
            }
            _ => Ids::Owned(idx_c.to_vec_i64()),
        };
        fn validate_ids<T: Copy + Into<i64>>(slice: &[T], vocab: usize) -> Result<()> {
            for &raw in slice {
                let id: i64 = raw.into();
                if id < 0 || id as usize >= vocab {
                    return Err(TensorError::IndexOutOfBounds(format!(
                        "embedding index {} out of range for vocab size {}",
                        id, vocab
                    )));
                }
            }
            Ok(())
        }
        match &ids {
            Ids::I64(s) => validate_ids(*s, vocab)?,
            Ids::I32(s) => validate_ids(*s, vocab)?,
            Ids::Owned(s) => validate_ids(s.as_slice(), vocab)?,
        }
        let ws = wc.storage.as_f32_slice().expect("F32 storage");
        let base = wc.offset;
        // SAFETY: when `n * row > 0`, the parallel row copy below writes every
        // output element (all `n` rows and all `row` columns) before the
        // storage is wrapped in a Tensor; when `n * row == 0` the buffer is
        // empty.
        let mut st = Storage::F32(unsafe { AlignedVec::uninit(n * row) });
        if n > 0 && row > 0 {
            let out = st.as_f32_slice_mut().expect("F32 output storage");
            struct ConstF32(*const f32);
            unsafe impl Send for ConstF32 {}
            unsafe impl Sync for ConstF32 {}
            struct MutF32(*mut f32);
            unsafe impl Send for MutF32 {}
            unsafe impl Sync for MutF32 {}
            let ws_ptr = ConstF32(unsafe { ws.as_ptr().add(base) });
            let out_ptr = MutF32(out.as_mut_ptr());
            // A 16 KiB-row gather already benefits from the physical-core team
            // once each worker has at least 4 KiB of rows; larger gathers stay
            // capped at the configured/physical core count.  Very small
            // gathers stay serial to avoid dispatch latency.
            let elems = n.saturating_mul(row);
            let threads = if elems >= 16_384 && n > 1 {
                let by_work = (elems / 4_096).max(2);
                crate::cpu::configured_threads()
                    .min(crate::cpu::physical_cores())
                    .min(n)
                    .min(by_work)
                    .max(1)
            } else {
                1
            };
            let wsrc = ws_ptr.0 as usize;
            let odst = out_ptr.0 as usize;
            // Copy `row` floats.  A runtime-length `copy_nonoverlapping` per
            // row lowers to a library memcpy call; for the common small/medium
            // embedding rows that per-row call overhead dominates.  Run the
            // whole index range under one AVX target-feature function so the
            // vector copy is inlined and the loop can be unrolled.
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx")]
            unsafe fn copy_rows_avx<T: Copy + Into<i64>>(
                ids_slice: &[T],
                k0: usize,
                k1: usize,
                wsrc: usize,
                odst: usize,
                row: usize,
            ) {
                use std::arch::x86_64::*;
                let src_base = wsrc as *const f32;
                let dst_base = odst as *mut f32;
                let row_bytes = row * std::mem::size_of::<f32>();
                let prefetch_bytes = row_bytes.min(256);
                for k in k0..k1 {
                    // Prefetch the leading lines of the row two iterations
                    // ahead; random table gathers miss L2 and the sequential
                    // copy loop otherwise waits on each row's first line.
                    if k + 2 < k1 {
                        let next: i64 = ids_slice[k + 2].into();
                        let p = src_base.add(next as usize * row) as *const i8;
                        let mut off = 0usize;
                        while off < prefetch_bytes {
                            _mm_prefetch(p.add(off), _MM_HINT_T0);
                            off += 64;
                        }
                    }
                    let id: i64 = ids_slice[k].into();
                    let src = src_base.add(id as usize * row);
                    let dst = dst_base.add(k * row);
                    let mut j = 0usize;
                    while j + 32 <= row {
                        let v0 = _mm256_loadu_ps(src.add(j));
                        let v1 = _mm256_loadu_ps(src.add(j + 8));
                        let v2 = _mm256_loadu_ps(src.add(j + 16));
                        let v3 = _mm256_loadu_ps(src.add(j + 24));
                        _mm256_storeu_ps(dst.add(j), v0);
                        _mm256_storeu_ps(dst.add(j + 8), v1);
                        _mm256_storeu_ps(dst.add(j + 16), v2);
                        _mm256_storeu_ps(dst.add(j + 24), v3);
                        j += 32;
                    }
                    while j + 8 <= row {
                        let v = _mm256_loadu_ps(src.add(j));
                        _mm256_storeu_ps(dst.add(j), v);
                        j += 8;
                    }
                    while j < row {
                        *dst.add(j) = *src.add(j);
                        j += 1;
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            fn has_avx() -> bool {
                std::arch::is_x86_feature_detected!("avx")
            }

            #[cfg(not(target_arch = "x86_64"))]
            fn has_avx() -> bool {
                false
            }

            unsafe fn copy_rows_fallback<T: Copy + Into<i64>>(
                ids_slice: &[T],
                k0: usize,
                k1: usize,
                wsrc: usize,
                odst: usize,
                row: usize,
            ) {
                let src_base = wsrc as *const f32;
                let dst_base = odst as *mut f32;
                for k in k0..k1 {
                    let id: i64 = ids_slice[k].into();
                    let src = src_base.add(id as usize * row);
                    let dst = dst_base.add(k * row);
                    if row < 8 {
                        for j in 0..row {
                            *dst.add(j) = *src.add(j);
                        }
                    } else {
                        std::ptr::copy_nonoverlapping(src, dst, row);
                    }
                }
            }

            // Dispatch on the concrete index slice type once instead of
            // matching an enum inside every row copy.
            fn gather_rows<T: Copy + Sync + Into<i64>>(
                ids_slice: &[T],
                wsrc: usize,
                odst: usize,
                n: usize,
                row: usize,
                threads: usize,
            ) {
                let tasks = if threads > 1 { (threads * 2).min(n) } else { 1 };
                let use_avx = has_avx() && row >= 8;
                crate::cpu::parallel_for(tasks, threads.min(tasks), move |t| {
                    let k0 = t * n / tasks;
                    let k1 = (t + 1) * n / tasks;
                    // SAFETY: row ranges are disjoint per task, every index was
                    // bounds-checked above, both allocations outlive the
                    // synchronous call, and `use_avx` only enables the AVX
                    // function when the running CPU advertises AVX.
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx {
                            copy_rows_avx(ids_slice, k0, k1, wsrc, odst, row);
                        } else {
                            copy_rows_fallback(ids_slice, k0, k1, wsrc, odst, row);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let _ = use_avx;
                            copy_rows_fallback(ids_slice, k0, k1, wsrc, odst, row);
                        }
                    }
                });
            }
            match &ids {
                Ids::I64(s) => gather_rows(*s, wsrc, odst, n, row, threads),
                Ids::I32(s) => gather_rows(*s, wsrc, odst, n, row, threads),
                Ids::Owned(s) => gather_rows(s.as_slice(), wsrc, odst, n, row, threads),
            }
        }
        let strides = contiguous_strides(&out_shape);
        return Ok(Tensor::from_storage(st, out_shape, strides, 0, Device::Cpu));
    }
    let mut out = Tensor::zeros(&out_shape, weight.dtype());
    for k in 0..n {
        let id = if indices.dtype().is_float() {
            let f = idx_c.storage.get_f64(idx_c.offset + k);
            if f.fract() != 0.0 {
                return Err(TensorError::InvalidArgument(format!(
                    "embedding indices must be integers, got {}",
                    f
                )));
            }
            f as i64
        } else {
            idx_c.storage.get_i64(idx_c.offset + k)
        };
        if id < 0 || id as usize >= vocab {
            return Err(TensorError::IndexOutOfBounds(format!(
                "embedding index {} out of range for vocab size {}",
                id, vocab
            )));
        }
        let src = id as usize * row;
        let dst = k * row;
        if weight.dtype().is_float() {
            for j in 0..row {
                out.storage_mut()
                    .set_f64(dst + j, wc.storage.get_f64(src + j));
            }
        } else {
            for j in 0..row {
                out.storage_mut()
                    .set_i64(dst + j, wc.storage.get_i64(src + j));
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Joining tensors
// ---------------------------------------------------------------------------

pub fn concat(tensors: &[Tensor], axis: isize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(TensorError::InvalidArgument(
            "concat requires at least one tensor".to_string(),
        ));
    }
    let ndim = tensors[0].ndim();
    if ndim == 0 {
        return Err(TensorError::InvalidArgument(
            "concat cannot join scalars; use stack".to_string(),
        ));
    }
    let ax = if axis < 0 { axis + ndim as isize } else { axis };
    if ax < 0 || ax >= ndim as isize {
        return Err(TensorError::InvalidArgument(format!(
            "concat axis {} out of range for rank {}",
            axis, ndim
        )));
    }
    let ax = ax as usize;
    let mut dtype = tensors[0].dtype();
    for t in tensors.iter().skip(1) {
        if t.ndim() != ndim {
            return Err(TensorError::ShapeMismatch(format!(
                "concat rank mismatch: {:?} vs {:?}",
                tensors[0].shape, t.shape
            )));
        }
        for d in 0..ndim {
            if d != ax && t.shape[d] != tensors[0].shape[d] {
                return Err(TensorError::ShapeMismatch(format!(
                    "concat shapes {:?} and {:?} differ outside axis {}",
                    tensors[0].shape, t.shape, ax
                )));
            }
        }
        dtype = crate::promote_dtype(dtype, t.dtype());
    }
    let mut shape = tensors[0].shape.clone();
    shape[ax] = tensors.iter().map(|t| t.shape[ax]).sum();
    let out_n: usize = shape.iter().product();
    let outer: usize = shape[..ax].iter().product();
    let inner: usize = shape[ax + 1..].iter().product();
    let mut storage = Storage::zeros(dtype, out_n);
    let out_axis = shape[ax];
    let mut axis_off = 0usize;
    let use_int = !dtype.is_float();
    for t in tensors {
        let tc = t.contiguous();
        let len = tc.shape[ax];
        for o in 0..outer {
            for p in 0..len {
                for i in 0..inner {
                    let src = (o * len + p) * inner + i;
                    let dst = (o * out_axis + axis_off + p) * inner + i;
                    if use_int {
                        storage.set_i64(dst, tc.storage.get_i64(src));
                    } else {
                        storage.set_f64(dst, tc.storage.get_f64(src));
                    }
                }
            }
        }
        axis_off += len;
    }
    let strides = contiguous_strides(&shape);
    Ok(Tensor::from_storage(
        storage,
        shape,
        strides,
        0,
        Device::Cpu,
    ))
}

pub fn stack(tensors: &[Tensor], axis: isize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(TensorError::InvalidArgument(
            "stack requires at least one tensor".to_string(),
        ));
    }
    let base_ndim = tensors[0].ndim();
    let out_ndim = base_ndim + 1;
    let ax = if axis < 0 {
        axis + out_ndim as isize
    } else {
        axis
    };
    if ax < 0 || ax >= out_ndim as isize {
        return Err(TensorError::InvalidArgument(format!(
            "stack axis {} out of range for output rank {}",
            axis, out_ndim
        )));
    }
    let ax = ax as usize;
    let expanded: Vec<Tensor> = tensors
        .iter()
        .map(|t| t.unsqueeze(ax))
        .collect::<Result<Vec<_>>>()?;
    concat(&expanded, ax as isize)
}

/// Split into `sizes` chunks along `axis`.
pub fn split(t: &Tensor, sizes: &[usize], axis: isize) -> Result<Vec<Tensor>> {
    let ndim = t.ndim();
    let ax = if axis < 0 { axis + ndim as isize } else { axis };
    if ax < 0 || ax >= ndim as isize {
        return Err(TensorError::InvalidArgument(format!(
            "split axis {} out of range for rank {}",
            axis, ndim
        )));
    }
    let ax = ax as usize;
    let total: usize = sizes.iter().sum();
    if total != t.shape[ax] {
        return Err(TensorError::ShapeMismatch(format!(
            "split sizes {:?} sum to {}, axis {} has {}",
            sizes, total, ax, t.shape[ax]
        )));
    }
    let mut out = Vec::with_capacity(sizes.len());
    let mut start = 0usize;
    for &len in sizes {
        let mut shape = t.shape.clone();
        let mut offset = t.offset + start * t.strides[ax];
        shape[ax] = len;
        let _ = &mut offset;
        out.push(Tensor {
            storage: Arc::clone(&t.storage),
            shape,
            strides: t.strides.clone(),
            offset,
            device: t.device,
        });
        start += len;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Convolution and pooling (NCHW)
// ---------------------------------------------------------------------------

fn conv_out_dim(
    size: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Option<usize> {
    let eff = dilation * (k.saturating_sub(1)) + 1;
    let padded = size + 2 * pad;
    if padded < eff {
        return None;
    }
    Some((padded - eff) / stride + 1)
}

/// 2-D cross-correlation over NCHW inputs (the operation deep-learning
/// frameworks call `conv2d`).  Supports stride, padding, dilation and groups.
pub fn conv2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    groups: usize,
) -> Result<Tensor> {
    if input.ndim() != 4 || weight.ndim() != 4 {
        return Err(TensorError::ShapeMismatch(format!(
            "conv2d expects 4-D input and weight, got {:?} and {:?}",
            input.shape, weight.shape
        )));
    }
    let (n, cin, h, w) = (
        input.shape[0],
        input.shape[1],
        input.shape[2],
        input.shape[3],
    );
    let (cout, cin_g, kh, kw) = (
        weight.shape[0],
        weight.shape[1],
        weight.shape[2],
        weight.shape[3],
    );
    if groups == 0 || cin % groups != 0 || cout % groups != 0 || cin_g != cin / groups {
        return Err(TensorError::ShapeMismatch(format!(
            "conv2d channels: input C={}, weight C={}, groups={} are incompatible",
            cin, cin_g, groups
        )));
    }
    let out_h = conv_out_dim(h, kh, stride.0, padding.0, dilation.0).ok_or_else(|| {
        TensorError::ShapeMismatch(format!(
            "conv2d kernel {}x{} does not fit input {}x{} with padding ({}, {})",
            kh, kw, h, w, padding.0, padding.1
        ))
    })?;
    let out_w = conv_out_dim(w, kw, stride.1, padding.1, dilation.1).ok_or_else(|| {
        TensorError::ShapeMismatch(format!(
            "conv2d kernel {}x{} does not fit input {}x{} with padding ({}, {})",
            kh, kw, h, w, padding.0, padding.1
        ))
    })?;
    if let Some(b) = bias {
        if b.numel() != cout {
            return Err(TensorError::ShapeMismatch(format!(
                "conv2d bias length {} != output channels {}",
                b.numel(),
                cout
            )));
        }
    }
    let out_dtype = crate::promote_dtype(input.dtype(), weight.dtype());
    let ic = input.contiguous();
    let wc = weight.contiguous();
    let bc = bias.map(|b| b.contiguous());
    let mut out = Tensor::zeros(&[n, cout, out_h, out_w], out_dtype);
    let cout_g = cout / groups;
    for ni in 0..n {
        for g in 0..groups {
            for co_l in 0..cout_g {
                let co = g * cout_g + co_l;
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let mut acc = 0.0f64;
                        for ci_l in 0..cin_g {
                            let ci = g * cin_g + ci_l;
                            for ky in 0..kh {
                                let ih = oh * stride.0 + ky * dilation.0;
                                if ih < padding.0 {
                                    continue;
                                }
                                let ih = ih - padding.0;
                                if ih >= h {
                                    continue;
                                }
                                for kx in 0..kw {
                                    let iw = ow * stride.1 + kx * dilation.1;
                                    if iw < padding.1 {
                                        continue;
                                    }
                                    let iw = iw - padding.1;
                                    if iw >= w {
                                        continue;
                                    }
                                    let iv =
                                        ic.storage.get_f64(((ni * cin + ci) * h + ih) * w + iw);
                                    let wv = wc
                                        .storage
                                        .get_f64(((co * cin_g + ci_l) * kh + ky) * kw + kx);
                                    acc += iv * wv;
                                }
                            }
                        }
                        if let Some(ref b) = bc {
                            acc += b.storage.get_f64(co);
                        }
                        out.storage_mut()
                            .set_f64(((ni * cout + co) * out_h + oh) * out_w + ow, acc);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// 2-D max or average pooling over NCHW input.
pub fn pool2d(
    input: &Tensor,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    is_max: bool,
) -> Result<Tensor> {
    if input.ndim() != 4 {
        return Err(TensorError::ShapeMismatch(format!(
            "pool2d expects 4-D NCHW input, got {:?}",
            input.shape
        )));
    }
    if kernel.0 == 0 || kernel.1 == 0 || stride.0 == 0 || stride.1 == 0 {
        return Err(TensorError::InvalidArgument(
            "pool2d kernel and stride must be positive".to_string(),
        ));
    }
    let (n, c, h, w) = (
        input.shape[0],
        input.shape[1],
        input.shape[2],
        input.shape[3],
    );
    let out_h = conv_out_dim(h, kernel.0, stride.0, padding.0, 1).ok_or_else(|| {
        TensorError::InvalidArgument("pool2d kernel larger than padded input".to_string())
    })?;
    let out_w = conv_out_dim(w, kernel.1, stride.1, padding.1, 1).ok_or_else(|| {
        TensorError::InvalidArgument("pool2d kernel larger than padded input".to_string())
    })?;
    let ic = input.contiguous();
    let out_dtype = if input.dtype().is_float() {
        input.dtype()
    } else {
        DType::F32
    };
    let mut out = Tensor::zeros(&[n, c, out_h, out_w], out_dtype);
    for ni in 0..n {
        for ci in 0..c {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut best = f64::NEG_INFINITY;
                    let mut sum = 0.0;
                    let mut count = 0usize;
                    for ky in 0..kernel.0 {
                        let ih = (oh * stride.0 + ky) as isize - padding.0 as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        for kx in 0..kernel.1 {
                            let iw = (ow * stride.1 + kx) as isize - padding.1 as isize;
                            if iw < 0 || iw >= w as isize {
                                continue;
                            }
                            let v = ic
                                .storage
                                .get_f64(((ni * c + ci) * h + ih as usize) * w + iw as usize);
                            sum += v;
                            count += 1;
                            if v > best {
                                best = v;
                            }
                        }
                    }
                    let v = if is_max {
                        if count == 0 {
                            f64::NAN
                        } else {
                            best
                        }
                    } else if count == 0 {
                        f64::NAN
                    } else {
                        sum / count as f64
                    };
                    out.storage_mut()
                        .set_f64(((ni * c + ci) * out_h + oh) * out_w + ow, v);
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Misc helpers used by sampling and metrics
// ---------------------------------------------------------------------------

/// Scale-invariant comparison helper used by tests and benchmarks: maximum
/// absolute difference between two tensors after broadcasting.
pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
    let d = crate::ops::abs(&crate::ops::sub(a, b)?)?;
    Ok(d.to_vec_f64().into_iter().fold(0.0f64, |m, v| m.max(v)))
}

/// Elementwise comparison with tolerance, returning the fraction of elements
/// within tolerance and the maximum absolute error.
pub fn allclose(a: &Tensor, b: &Tensor, rtol: f64, atol: f64) -> Result<(bool, f64)> {
    let sa = broadcast_shape(a.shape(), b.shape())?;
    let ba = a.broadcast_to(&sa)?.contiguous();
    let bb = b.broadcast_to(&sa)?.contiguous();
    let mut max_err = 0.0f64;
    let mut ok = true;
    for i in 0..ba.numel() {
        let x = ba.storage.get_f64(i);
        let y = bb.storage.get_f64(i);
        let err = (x - y).abs();
        if err > max_err {
            max_err = err;
        }
        if !(err <= atol + rtol * y.abs()) {
            ok = false;
        }
    }
    Ok((ok, max_err))
}

/// Matrix transpose-free scalar helper: sum of elementwise `a * b` as f64.
pub fn dot_flat(a: &Tensor, b: &Tensor) -> Result<f64> {
    let p = crate::ops::binary_op(a, b, BinaryOp::Mul)?;
    Ok(p.to_vec_f64().into_iter().sum())
}
