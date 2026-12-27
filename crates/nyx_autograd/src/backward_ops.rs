//! Gradient formulas for structured kernels (convolution, pooling, indexing,
//! normalisation, reductions).  All accumulated math is performed in f64 (i128
//! is not needed because gradients are only defined for floating point
//! tensors) and rounded once into the destination tensor's dtype.

use nyx_tensor::{contiguous_strides, DType, Result as TResult, Tensor, TensorError};

use crate::{AutogradError, VResult};

fn tensor_from_f64(shape: &[usize], data: &[f64], dtype: DType) -> VResult<Tensor> {
    Ok(Tensor::from_slice_with_dtype(shape, data, dtype)?)
}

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
        None
    } else {
        Some((padded - eff) / stride + 1)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_backward(
    x: &Tensor,
    w: &Tensor,
    gy: &Tensor,
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    groups: usize,
    bias_present: bool,
) -> VResult<(Tensor, Tensor, Option<Tensor>)> {
    let (n, cin, h, wd) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (cout, cin_g, kh, kw) = (w.shape()[0], w.shape()[1], w.shape()[2], w.shape()[3]);
    let (oh_n, ow_n) = (gy.shape()[2], gy.shape()[3]);
    let xc = x.contiguous();
    let wc = w.contiguous();
    let gc = gy.contiguous();
    let xv = xc.to_vec_f64();
    let wv = wc.to_vec_f64();
    let gv = gc.to_vec_f64();
    let cout_g = cout / groups;
    let mut dx = vec![0.0f64; x.numel()];
    let mut dw = vec![0.0f64; w.numel()];
    let mut db = vec![0.0f64; cout];
    for ni in 0..n {
        for g in 0..groups {
            for co_l in 0..cout_g {
                let co = g * cout_g + co_l;
                for oh in 0..oh_n {
                    for ow in 0..ow_n {
                        let gval = gv[((ni * cout + co) * oh_n + oh) * ow_n + ow];
                        if gval == 0.0 {
                            // Still participates in no accumulation; skip for speed.
                            continue;
                        }
                        db[co] += gval;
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
                                    if iw >= wd {
                                        continue;
                                    }
                                    let xi = ((ni * cin + ci) * h + ih) * wd + iw;
                                    let wi = ((co * cin_g + ci_l) * kh + ky) * kw + kx;
                                    dx[xi] += gval * wv[wi];
                                    dw[wi] += gval * xv[xi];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let dx_t = tensor_from_f64(x.shape(), &dx, x.dtype())?;
    let dw_t = tensor_from_f64(w.shape(), &dw, w.dtype())?;
    let db_t = if bias_present {
        Some(tensor_from_f64(&[cout], &db, w.dtype())?)
    } else {
        None
    };
    Ok((dx_t, dw_t, db_t))
}

pub(crate) fn pool2d_backward(
    x: &Tensor,
    gy: &Tensor,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    is_max: bool,
) -> VResult<Tensor> {
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oh_n, ow_n) = (gy.shape()[2], gy.shape()[3]);
    let xc = x.contiguous();
    let gc = gy.contiguous();
    let xv = xc.to_vec_f64();
    let gv = gc.to_vec_f64();
    let mut dx = vec![0.0f64; x.numel()];
    for ni in 0..n {
        for ci in 0..c {
            for oh in 0..oh_n {
                for ow in 0..ow_n {
                    let gval = gv[((ni * c + ci) * oh_n + oh) * ow_n + ow];
                    if is_max {
                        let mut best = f64::NEG_INFINITY;
                        let mut best_pos: Option<usize> = None;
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
                                let pos = ((ni * c + ci) * h + ih as usize) * w + iw as usize;
                                let v = xv[pos];
                                if v > best || (best_pos.is_none() && !v.is_nan()) {
                                    best = v;
                                    best_pos = Some(pos);
                                }
                            }
                        }
                        if let Some(pos) = best_pos {
                            dx[pos] += gval;
                        }
                    } else {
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
                                count += 1;
                            }
                        }
                        if count == 0 {
                            continue;
                        }
                        let share = gval / count as f64;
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
                                let pos = ((ni * c + ci) * h + ih as usize) * w + iw as usize;
                                dx[pos] += share;
                            }
                        }
                    }
                }
            }
        }
    }
    tensor_from_f64(x.shape(), &dx, x.dtype())
}

pub(crate) fn max_axis_backward_argmax(
    x_shape: &[usize],
    axis: usize,
    keepdim: bool,
    gy: &Tensor,
    argmax: &Tensor,
) -> VResult<Tensor> {
    let axis_len = x_shape[axis];
    let outer: usize = x_shape[..axis].iter().product();
    let inner: usize = x_shape[axis + 1..].iter().product();
    let gc = gy.contiguous();
    let gv = gc.to_vec_f64();
    let ac = argmax.contiguous();
    let av = ac.to_vec_i64();
    let mut dx = vec![0.0f64; x_shape.iter().product()];
    let _ = (keepdim, axis_len);
    for o in 0..outer {
        for i in 0..inner {
            let p = av[o * inner + i];
            if p < 0 || p as usize >= axis_len {
                return Err(AutogradError::Invalid(format!(
                    "argmax index {} out of range for axis length {}",
                    p, axis_len
                )));
            }
            let gflat = o * inner + i;
            dx[(o * axis_len + p as usize) * inner + i] += gv[gflat];
        }
    }
    Ok(Tensor::from_slice_f64(x_shape, &dx)?.cast(gy.dtype()))
}

/// Gradient of `narrow` / `slice` / `select`: scatter `g` into zeros of the
/// original shape.  `ranges` is expressed in the original tensor's coordinates.
pub(crate) fn scatter_view_backward(
    orig_shape: &[usize],
    ranges: &[(usize, usize)],
    g: &Tensor,
    dtype: DType,
) -> VResult<Tensor> {
    let gc = g.contiguous();
    let gv = gc.to_vec_f64();
    let orig_strides = contiguous_strides(orig_shape);
    let mut dx = vec![0.0f64; orig_shape.iter().product()];
    let out_shape: Vec<usize> = ranges.iter().map(|(s, e)| e - s).collect();
    let n: usize = out_shape.iter().product();
    if n == 0 {
        return Ok(Tensor::zeros(orig_shape, dtype));
    }
    let mut idx = vec![0usize; out_shape.len()];
    for flat in 0..n {
        let mut off = 0usize;
        for d in 0..idx.len() {
            off += (idx[d] + ranges[d].0) * orig_strides[d];
        }
        dx[off] += gv[flat];
        for d in (0..idx.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    tensor_from_f64(orig_shape, &dx, dtype)
}

pub(crate) fn select_backward(
    orig_shape: &[usize],
    dim: usize,
    index: usize,
    g: &Tensor,
    dtype: DType,
) -> VResult<Tensor> {
    let gc = g.contiguous();
    let gv = gc.to_vec_f64();
    let orig_strides = contiguous_strides(orig_shape);
    let out_shape: Vec<usize> = orig_shape
        .iter()
        .enumerate()
        .filter(|(d, _)| *d != dim)
        .map(|(_, &s)| s)
        .collect();
    // The k-th logical output axis corresponds to the k-th original axis that
    // is not `dim`, so its storage stride must skip the removed dimension.
    let out_strides: Vec<usize> = orig_strides
        .iter()
        .enumerate()
        .filter(|(d, _)| *d != dim)
        .map(|(_, &s)| s)
        .collect();
    let n: usize = out_shape.iter().product();
    let mut dx = vec![0.0f64; orig_shape.iter().product()];
    if n == 0 {
        return Ok(Tensor::zeros(orig_shape, dtype));
    }
    let mut idx = vec![0usize; out_shape.len()];
    for flat in 0..n {
        let mut off = index * orig_strides[dim];
        for d in 0..out_shape.len() {
            off += idx[d] * out_strides[d];
        }
        dx[off] += gv[flat];
        for d in (0..idx.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    tensor_from_f64(orig_shape, &dx, dtype)
}

pub(crate) fn embedding_backward(
    weight_shape: &[usize],
    indices: &Tensor,
    gy: &Tensor,
    weight_dtype: DType,
) -> VResult<Tensor> {
    let vocab = weight_shape[0];
    let row: usize = weight_shape[1..].iter().product();
    let gc = gy.contiguous();
    let gv = gc.to_vec_f64();
    let ids = indices.to_vec_i64();
    let mut dw = vec![0.0f64; vocab * row];
    for k in 0..indices.numel() {
        let id = ids[k];
        if id < 0 || id as usize >= vocab {
            return Err(AutogradError::Invalid(format!(
                "embedding index {} out of range for vocab {}",
                id, vocab
            )));
        }
        let base = id as usize * row;
        let src = k * row;
        for j in 0..row {
            dw[base + j] += gv[src + j];
        }
    }
    tensor_from_f64(weight_shape, &dw, weight_dtype)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_backward(
    x: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    gy: &Tensor,
    eps: f64,
) -> VResult<(Tensor, Option<Tensor>, Option<Tensor>)> {
    let group: usize = normalized_shape.iter().product();
    let lead = x.ndim() - normalized_shape.len();
    let batch: usize = x.shape()[..lead].iter().product();
    let xc = x.contiguous();
    let gc = gy.contiguous();
    let xv = xc.to_vec_f64();
    let gv = gc.to_vec_f64();
    let wv: Option<Vec<f64>> = weight.map(|w| w.contiguous().to_vec_f64());
    let mut dx = vec![0.0f64; x.numel()];
    let mut dw = vec![0.0f64; group];
    let mut db = vec![0.0f64; group];
    for r in 0..batch {
        let base = r * group;
        let mut mean = 0.0;
        for i in 0..group {
            mean += xv[base + i];
        }
        mean /= group as f64;
        let mut var = 0.0;
        for i in 0..group {
            let d = xv[base + i] - mean;
            var += d * d;
        }
        var /= group as f64;
        let inv = 1.0 / (var + eps).sqrt();
        let mut xhat = vec![0.0f64; group];
        let mut dyw = vec![0.0f64; group];
        let mut sum_dyw = 0.0;
        let mut sum_dyw_xhat = 0.0;
        for i in 0..group {
            xhat[i] = (xv[base + i] - mean) * inv;
            let w_i = wv.as_ref().map(|w| w[i]).unwrap_or(1.0);
            dyw[i] = gv[base + i] * w_i;
            sum_dyw += dyw[i];
            sum_dyw_xhat += dyw[i] * xhat[i];
            dw[i] += gv[base + i] * xhat[i];
            db[i] += gv[base + i];
        }
        for i in 0..group {
            dx[base + i] =
                inv / group as f64 * (group as f64 * dyw[i] - sum_dyw - xhat[i] * sum_dyw_xhat);
        }
    }
    let dx_t = tensor_from_f64(x.shape(), &dx, x.dtype())?;
    let dw_t = weight
        .map(|w| {
            Tensor::from_slice_with_dtype(w.shape(), &dw, w.dtype()).map_err(AutogradError::from)
        })
        .transpose()?;
    let db_t = bias
        .map(|b| {
            Tensor::from_slice_with_dtype(b.shape(), &db, b.dtype()).map_err(AutogradError::from)
        })
        .transpose()?;
    Ok((dx_t, dw_t, db_t))
}

pub(crate) fn rms_norm_backward(
    x: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    gy: &Tensor,
    eps: f64,
) -> VResult<(Tensor, Option<Tensor>)> {
    let group: usize = normalized_shape.iter().product();
    let lead = x.ndim() - normalized_shape.len();
    let batch: usize = x.shape()[..lead].iter().product();
    let xc = x.contiguous();
    let gc = gy.contiguous();
    let xv = xc.to_vec_f64();
    let gv = gc.to_vec_f64();
    let wv: Option<Vec<f64>> = weight.map(|w| w.contiguous().to_vec_f64());
    let mut dx = vec![0.0f64; x.numel()];
    let mut dw = vec![0.0f64; group];
    for r in 0..batch {
        let base = r * group;
        let mut ss = 0.0;
        for i in 0..group {
            ss += xv[base + i] * xv[base + i];
        }
        let inv = 1.0 / (ss / group as f64 + eps).sqrt();
        let mut dot = 0.0;
        for i in 0..group {
            let w_i = wv.as_ref().map(|w| w[i]).unwrap_or(1.0);
            dot += gv[base + i] * w_i * xv[base + i];
            dw[i] += gv[base + i] * xv[base + i] * inv;
        }
        let coeff = dot * inv * inv * inv / group as f64;
        for i in 0..group {
            let w_i = wv.as_ref().map(|w| w[i]).unwrap_or(1.0);
            dx[base + i] = gv[base + i] * w_i * inv - xv[base + i] * coeff;
        }
    }
    let dx_t = tensor_from_f64(x.shape(), &dx, x.dtype())?;
    let dw_t = weight
        .map(|w| {
            Tensor::from_slice_with_dtype(w.shape(), &dw, w.dtype()).map_err(AutogradError::from)
        })
        .transpose()?;
    Ok((dx_t, dw_t))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_norm_backward(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    eps: f64,
    gy: &Tensor,
) -> VResult<(Tensor, Option<Tensor>, Option<Tensor>)> {
    let n = x.shape()[0];
    let c = x.shape()[1];
    let spatial: usize = x.shape()[2..].iter().product();
    let xc = x.contiguous();
    let gc = gy.contiguous();
    let xv = xc.to_vec_f64();
    let gv = gc.to_vec_f64();
    let wv: Option<Vec<f64>> = weight.map(|w| w.contiguous().to_vec_f64());
    let mut dx = vec![0.0f64; x.numel()];
    let mut dw = vec![0.0f64; c];
    let mut db = vec![0.0f64; c];
    let count = (n * spatial) as f64;
    let rm = running_mean.map(|m| m.contiguous().to_vec_f64());
    let rv = running_var.map(|v| v.contiguous().to_vec_f64());
    for ch in 0..c {
        let w_ch = wv.as_ref().map(|w| w[ch]).unwrap_or(1.0);
        let (mean, inv) = if training {
            let mut m = 0.0;
            for ni in 0..n {
                for s in 0..spatial {
                    m += xv[(ni * c + ch) * spatial + s];
                }
            }
            m /= count;
            let mut v = 0.0;
            for ni in 0..n {
                for s in 0..spatial {
                    let d = xv[(ni * c + ch) * spatial + s] - m;
                    v += d * d;
                }
            }
            v /= count;
            (m, 1.0 / (v + eps).sqrt())
        } else {
            let m = rm.as_ref().map(|v| v[ch]).unwrap_or(0.0);
            let v = rv.as_ref().map(|v| v[ch]).unwrap_or(1.0);
            (m, 1.0 / (v + eps).sqrt())
        };
        let mut sum_dy = 0.0;
        let mut sum_dy_xhat = 0.0;
        for ni in 0..n {
            for s in 0..spatial {
                let idx = (ni * c + ch) * spatial + s;
                let xhat = (xv[idx] - mean) * inv;
                sum_dy += gv[idx];
                sum_dy_xhat += gv[idx] * xhat;
                dw[ch] += gv[idx] * xhat;
                db[ch] += gv[idx];
            }
        }
        for ni in 0..n {
            for s in 0..spatial {
                let idx = (ni * c + ch) * spatial + s;
                if training {
                    let xhat = (xv[idx] - mean) * inv;
                    dx[idx] = w_ch * inv / count * (count * gv[idx] - sum_dy - xhat * sum_dy_xhat);
                } else {
                    dx[idx] = gv[idx] * w_ch * inv;
                }
            }
        }
    }
    let dx_t = tensor_from_f64(x.shape(), &dx, x.dtype())?;
    let dw_t = weight
        .map(|w| {
            Tensor::from_slice_with_dtype(w.shape(), &dw, w.dtype()).map_err(AutogradError::from)
        })
        .transpose()?;
    let db_t = bias
        .map(|b| {
            Tensor::from_slice_with_dtype(b.shape(), &db, b.dtype()).map_err(AutogradError::from)
        })
        .transpose()?;
    Ok((dx_t, dw_t, db_t))
}

#[allow(dead_code)]
pub(crate) fn check_shape(actual: &[usize], expected: &[usize]) -> TResult<()> {
    if actual != expected {
        Err(TensorError::ShapeMismatch(format!(
            "expected shape {:?}, got {:?}",
            expected, actual
        )))
    } else {
        Ok(())
    }
}
