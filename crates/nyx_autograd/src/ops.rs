//! Differentiable operations.  Each function has a symmetric [`Var`] method.

use nyx_tensor::nn_ops as N;
use nyx_tensor::ops as T;
use nyx_tensor::{broadcast_shape, DType, Device, Rng, Tensor};

use crate::backward_ops as B;
use crate::{is_grad_enabled, make_op, unbroadcast, AutogradError, VResult, Var};

fn norm_axis(axis: isize, ndim: usize) -> VResult<usize> {
    let n = ndim as isize;
    let a = if axis < 0 { axis + n } else { axis };
    if a < 0 || a >= n || ndim == 0 {
        return Err(AutogradError::Invalid(format!(
            "axis {} out of range for rank {}",
            axis, ndim
        )));
    }
    Ok(a as usize)
}

// ---------------------------------------------------------------------------
// Binary arithmetic
// ---------------------------------------------------------------------------

pub fn add(a: &Var, b: &Var) -> VResult<Var> {
    let ad = a.data();
    let bd = b.data();
    let out = T::add(&ad, &bd)?;
    let sa = ad.shape().to_vec();
    let sb = bd.shape().to_vec();
    let need_a = a.requires_grad();
    let need_b = b.requires_grad();
    Ok(make_op(vec![a.clone(), b.clone()], out, "add", move |g| {
        if need_a && need_b && sa == sb {
            let ga = unbroadcast(g, &sa)?;
            return Ok(vec![Some(ga.clone()), Some(ga)]);
        }
        let ga = if need_a {
            Some(unbroadcast(g, &sa)?)
        } else {
            None
        };
        let gb = if need_b {
            Some(unbroadcast(g, &sb)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }))
}

pub fn sub(a: &Var, b: &Var) -> VResult<Var> {
    let ad = a.data();
    let bd = b.data();
    let out = T::sub(&ad, &bd)?;
    let sa = ad.shape().to_vec();
    let sb = bd.shape().to_vec();
    let need_a = a.requires_grad();
    let need_b = b.requires_grad();
    Ok(make_op(vec![a.clone(), b.clone()], out, "sub", move |g| {
        let ga = if need_a {
            Some(unbroadcast(g, &sa)?)
        } else {
            None
        };
        let gb = if need_b {
            Some(unbroadcast(&T::neg(g)?, &sb)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }))
}

pub fn mul(a: &Var, b: &Var) -> VResult<Var> {
    let ad = a.data();
    let bd = b.data();
    let out = T::mul(&ad, &bd)?;
    let sa = ad.shape().to_vec();
    let sb = bd.shape().to_vec();
    let need_a = a.requires_grad();
    let need_b = b.requires_grad();
    // `c = x * x` (or two aliases of the same variable): both partial
    // derivatives are identical, so evaluate g * x once and let the normal
    // two-edge accumulation produce 2 * g * x.
    let same = std::rc::Rc::ptr_eq(&a.inner, &b.inner);
    Ok(make_op(vec![a.clone(), b.clone()], out, "mul", move |g| {
        if same {
            if !need_a && !need_b {
                return Ok(vec![None, None]);
            }
            let grad = unbroadcast(&T::mul(g, &ad)?, &sa)?;
            let ga = if need_a { Some(grad.clone()) } else { None };
            let gb = if need_b { Some(grad) } else { None };
            return Ok(vec![ga, gb]);
        }
        let ga = if need_a {
            Some(unbroadcast(&T::mul(g, &bd)?, &sa)?)
        } else {
            None
        };
        let gb = if need_b {
            Some(unbroadcast(&T::mul(g, &ad)?, &sb)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }))
}

pub fn div(a: &Var, b: &Var) -> VResult<Var> {
    let ad = a.data();
    let bd = b.data();
    let out = T::div(&ad, &bd)?;
    let sa = ad.shape().to_vec();
    let sb = bd.shape().to_vec();
    let need_a = a.requires_grad();
    let need_b = b.requires_grad();
    Ok(make_op(vec![a.clone(), b.clone()], out, "div", move |g| {
        let ga = if need_a {
            Some(unbroadcast(&T::div(g, &bd)?, &sa)?)
        } else {
            None
        };
        let gb = if need_b {
            let b_sq = T::mul(&bd, &bd)?;
            let num = T::neg(&T::mul(g, &ad)?)?;
            Some(unbroadcast(&T::div(&num, &b_sq)?, &sb)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }))
}

/// Elementwise power `a ** b` with both operands tensors.
pub fn pow(a: &Var, b: &Var) -> VResult<Var> {
    let ad = a.data();
    let bd = b.data();
    let out = T::pow(&ad, &bd)?;
    let sa = a.shape();
    let sb = b.shape();
    let out_saved = out.clone();
    Ok(make_op(vec![a.clone(), b.clone()], out, "pow", move |g| {
        // da = g * b * a^(b-1)
        let bm1 = T::sub_scalar(&bd, 1.0)?;
        let apow = T::pow(&ad, &bm1)?;
        let a_part = T::mul(&T::mul(g, &bd)?, &apow)?;
        let ga = unbroadcast(&a_part, &sa)?;
        // db = g * out * ln(a)
        let ln_a = T::unary_map(&ad, |x| x.ln())?;
        let b_part = T::mul(&T::mul(g, &out_saved)?, &ln_a)?;
        let gb = unbroadcast(&b_part, &sb)?;
        Ok(vec![Some(ga), Some(gb)])
    }))
}

pub fn add_scalar(a: &Var, s: f64) -> VResult<Var> {
    let out = T::add_scalar(&a.data(), s)?;
    Ok(make_op(vec![a.clone()], out, "add_scalar", move |g| {
        Ok(vec![Some(g.clone())])
    }))
}

pub fn sub_scalar(a: &Var, s: f64) -> VResult<Var> {
    let out = T::sub_scalar(&a.data(), s)?;
    Ok(make_op(vec![a.clone()], out, "sub_scalar", move |g| {
        Ok(vec![Some(g.clone())])
    }))
}

pub fn mul_scalar(a: &Var, s: f64) -> VResult<Var> {
    let out = T::mul_scalar(&a.data(), s)?;
    Ok(make_op(vec![a.clone()], out, "mul_scalar", move |g| {
        Ok(vec![Some(T::mul_scalar(g, s)?)])
    }))
}

pub fn div_scalar(a: &Var, s: f64) -> VResult<Var> {
    let out = T::div_scalar(&a.data(), s)?;
    Ok(make_op(vec![a.clone()], out, "div_scalar", move |g| {
        Ok(vec![Some(T::div_scalar(g, s)?)])
    }))
}

/// `a ** s` for a constant scalar exponent.
pub fn pow_scalar(a: &Var, s: f64) -> VResult<Var> {
    let ad = a.data();
    let out = T::pow_scalar(&ad, s)?;
    Ok(make_op(vec![a.clone()], out, "pow_scalar", move |g| {
        let lower = T::pow_scalar(&ad, s - 1.0)?;
        let scaled = T::mul_scalar(&lower, s)?;
        Ok(vec![Some(T::mul(g, &scaled)?)])
    }))
}

pub fn neg(a: &Var) -> VResult<Var> {
    let out = T::neg(&a.data())?;
    Ok(make_op(vec![a.clone()], out, "neg", move |g| {
        Ok(vec![Some(T::neg(g)?)])
    }))
}

pub fn abs(a: &Var) -> VResult<Var> {
    let ad = a.data();
    let out = T::abs(&ad)?;
    let dtype = ad.dtype();
    Ok(make_op(vec![a.clone()], out, "abs", move |g| {
        let pos = T::compare_scalar(&ad, 0.0, T::CompareKind::Ge)?.cast(dtype);
        // factor = 1 where x >= 0, -1 where x < 0
        let factor = T::sub_scalar(&T::mul_scalar(&pos, 2.0)?, 1.0)?;
        Ok(vec![Some(T::mul(g, &factor)?)])
    }))
}

pub fn clamp(a: &Var, min: f64, max: f64) -> VResult<Var> {
    let ad = a.data();
    let out = T::clamp(&ad, min, max)?;
    let dtype = ad.dtype();
    Ok(make_op(vec![a.clone()], out, "clamp", move |g| {
        let ge = T::compare_scalar(&ad, min, T::CompareKind::Ge)?;
        let le = T::compare_scalar(&ad, max, T::CompareKind::Le)?;
        let mask = T::mul(&ge, &le)?.cast(dtype);
        Ok(vec![Some(T::mul(g, &mask)?)])
    }))
}

pub fn sqrt(a: &Var) -> VResult<Var> {
    let ad = a.data();
    let out = T::sqrt(&ad)?;
    let saved = out.clone();
    Ok(make_op(vec![a.clone()], out, "sqrt", move |g| {
        let two_out = T::mul_scalar(&saved, 2.0)?;
        Ok(vec![Some(T::div(g, &two_out)?)])
    }))
}

pub fn exp(a: &Var) -> VResult<Var> {
    let out = N::exp(&float_data(&a.data()))?;
    let saved = out.clone();
    Ok(make_op(vec![a.clone()], out, "exp", move |g| {
        Ok(vec![Some(T::mul(g, &saved)?)])
    }))
}

pub fn log(a: &Var) -> VResult<Var> {
    let ad = float_data(&a.data());
    let out = N::log(&ad)?;
    Ok(make_op(vec![a.clone()], out, "log", move |g| {
        Ok(vec![Some(T::div(g, &ad)?)])
    }))
}

fn float_data(t: &Tensor) -> Tensor {
    if t.dtype().is_float() {
        t.clone()
    } else {
        t.cast(DType::F64)
    }
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

pub fn relu(a: &Var) -> VResult<Var> {
    let ad = a.data();
    let out = N::relu(&ad)?;
    let dtype = ad.dtype();
    Ok(make_op(vec![a.clone()], out, "relu", move |g| {
        if dtype == DType::F32 && g.dtype() == DType::F32 {
            let xsrc = ad.contiguous();
            let gsrc = g.contiguous();
            let n = gsrc.numel();
            let xv = xsrc.as_f32_slice().expect("contiguous F32 storage");
            let gv = gsrc.as_f32_slice().expect("contiguous F32 storage");
            let mut outv = vec![0.0f32; n];
            nyx_tensor::cpu::relu_backward_f32(xv, gv, &mut outv);
            let t = Tensor::from_slice_f32(gsrc.shape(), &outv)?;
            return Ok(vec![Some(t)]);
        }
        let mask = T::compare_scalar(&ad, 0.0, T::CompareKind::Gt)?.cast(dtype);
        Ok(vec![Some(T::mul(g, &mask)?)])
    }))
}

pub fn leaky_relu(a: &Var, negative_slope: f64) -> VResult<Var> {
    let ad = a.data();
    let out = N::leaky_relu(&ad, negative_slope)?;
    let dtype = ad.dtype();
    Ok(make_op(vec![a.clone()], out, "leaky_relu", move |g| {
        let pos = T::compare_scalar(&ad, 0.0, T::CompareKind::Gt)?.cast(dtype);
        let ones = Tensor::full(ad.shape(), 1.0, dtype);
        let neg = T::sub(&ones, &pos)?;
        let factor = T::add(&pos, &T::mul_scalar(&neg, negative_slope)?)?;
        Ok(vec![Some(T::mul(g, &factor)?)])
    }))
}

pub fn gelu(a: &Var, approximate_tanh: bool) -> VResult<Var> {
    let ad = a.data();
    let out = N::gelu(&ad, approximate_tanh)?;
    let dtype = ad.dtype();
    Ok(make_op(vec![a.clone()], out, "gelu", move |g| {
        let xv = ad.contiguous().to_vec_f64();
        let gv = g.contiguous().to_vec_f64();
        let c = (2.0 / std::f64::consts::PI).sqrt();
        let sqrt2 = std::f64::consts::SQRT_2;
        let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        let mut dx = vec![0.0f64; xv.len()];
        for i in 0..xv.len() {
            let x = xv[i];
            let d = if approximate_tanh {
                let u = c * (x + 0.044715 * x * x * x);
                let t = u.tanh();
                let du = c * (1.0 + 3.0 * 0.044715 * x * x);
                0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
            } else {
                let cdf = 0.5 * (1.0 + N::erf_approx(x / sqrt2));
                let pdf = (-0.5 * x * x).exp() * inv_sqrt_2pi;
                cdf + x * pdf
            };
            dx[i] = gv[i] * d;
        }
        Ok(vec![Some(Tensor::from_slice_with_dtype(
            ad.shape(),
            &dx,
            dtype,
        )?)])
    }))
}

pub fn sigmoid(a: &Var) -> VResult<Var> {
    let out = N::sigmoid(&float_data(&a.data()))?;
    let saved = out.clone();
    Ok(make_op(vec![a.clone()], out, "sigmoid", move |g| {
        // dy/dx = y * (1 - y)
        let ones = Tensor::full(saved.shape(), 1.0, saved.dtype());
        let d = T::mul(&saved, &T::sub(&ones, &saved)?)?;
        Ok(vec![Some(T::mul(g, &d)?)])
    }))
}

pub fn tanh(a: &Var) -> VResult<Var> {
    let out = N::tanh(&float_data(&a.data()))?;
    let saved = out.clone();
    Ok(make_op(vec![a.clone()], out, "tanh", move |g| {
        let ones = Tensor::full(saved.shape(), 1.0, saved.dtype());
        let d = T::sub(&ones, &T::mul(&saved, &saved)?)?;
        Ok(vec![Some(T::mul(g, &d)?)])
    }))
}

pub fn silu(a: &Var) -> VResult<Var> {
    let ad = float_data(&a.data());
    let out = N::silu(&ad)?;
    Ok(make_op(vec![a.clone()], out, "silu", move |g| {
        let sig = N::sigmoid(&ad)?;
        let ones = Tensor::full(ad.shape(), 1.0, sig.dtype());
        let inner = T::add_scalar(&T::mul(&ad, &T::sub(&ones, &sig)?)?, 1.0)?;
        let d = T::mul(&sig, &inner)?;
        Ok(vec![Some(T::mul(g, &d)?)])
    }))
}

/// Numerically stable softmax along `axis`.
pub fn softmax(a: &Var, axis: isize) -> VResult<Var> {
    let ad = float_data(&a.data());
    let ax = norm_axis(axis, ad.ndim())?;
    let out = N::softmax(&ad, axis)?;
    let saved = out.clone();
    Ok(make_op(vec![a.clone()], out, "softmax", move |g| {
        // dx = y * (g - sum(g * y, axis, keepdim))
        let gy = T::mul(g, &saved)?;
        let s = T::sum_axis(&gy, ax, true)?;
        let diff = T::sub(g, &s)?;
        Ok(vec![Some(T::mul(&saved, &diff)?)])
    }))
}

pub fn log_softmax(a: &Var, axis: isize) -> VResult<Var> {
    let ad = float_data(&a.data());
    let ax = norm_axis(axis, ad.ndim())?;
    let out = N::log_softmax(&ad, axis)?;
    let saved = out.clone();
    Ok(make_op(vec![a.clone()], out, "log_softmax", move |g| {
        // dx = g - exp(y) * sum(g, axis, keepdim)
        let s = T::sum_axis(g, ax, true)?;
        let exp_y = N::exp(&saved)?;
        let prod = T::mul(&exp_y, &s)?;
        Ok(vec![Some(T::sub(g, &prod)?)])
    }))
}

// ---------------------------------------------------------------------------
// Matmul
// ---------------------------------------------------------------------------

fn swap_last_two(t: &Tensor) -> VResult<Tensor> {
    let n = t.ndim();
    if n < 2 {
        return Err(AutogradError::Invalid(
            "internal: swap_last_two needs rank >= 2".to_string(),
        ));
    }
    Ok(t.transpose(n - 2, n - 1)?)
}

pub fn matmul(a: &Var, b: &Var) -> VResult<Var> {
    let ad = a.data();
    let bd = b.data();
    if ad.ndim() == 0 || bd.ndim() == 0 {
        return Err(AutogradError::Shape(
            "matmul requires at least 1-D operands; use '*' for scalars".to_string(),
        ));
    }
    let out = T::matmul(&ad, &bd)?;
    let a_shape = ad.shape().to_vec();
    let b_shape = bd.shape().to_vec();
    let a_1d = ad.ndim() == 1;
    let b_1d = bd.ndim() == 1;
    let need_da = a.requires_grad();
    let need_db = b.requires_grad();
    let a2_shape = if a_1d {
        vec![1, ad.shape()[0]]
    } else {
        a_shape.clone()
    };
    let b2_shape = if b_1d {
        vec![bd.shape()[0], 1]
    } else {
        b_shape.clone()
    };
    let mut c2_shape = broadcast_shape(
        &a2_shape[..a2_shape.len() - 2],
        &b2_shape[..b2_shape.len() - 2],
    )?;
    c2_shape.push(a2_shape[a2_shape.len() - 2]);
    c2_shape.push(b2_shape[b2_shape.len() - 1]);
    let a2_reshaped = if a_1d {
        Some(ad.reshape(&a2_shape)?)
    } else {
        None
    };
    let b2_reshaped = if b_1d {
        Some(bd.reshape(&b2_shape)?)
    } else {
        None
    };
    Ok(make_op(
        vec![a.clone(), b.clone()],
        out,
        "matmul",
        move |g| {
            let gc_owned;
            let gc: &Tensor = if g.is_contiguous() {
                g
            } else {
                gc_owned = g.contiguous();
                &gc_owned
            };
            let dc2 = if gc.shape() == c2_shape.as_slice() {
                gc.clone()
            } else {
                gc.reshape(&c2_shape)?
            };
            let a2_view = a2_reshaped.as_ref().unwrap_or(&ad);
            let b2_view = b2_reshaped.as_ref().unwrap_or(&bd);
            // dA = dC @ B^T, dB = A^T @ dC (batched, then unbroadcast).  Only
            // compute the gradients whose operand actually requires grad; e.g.
            // the constant input of a first layer does not need dX, which
            // avoids a full GEMM in training backward passes.
            let finish =
                |g2: &Tensor, target2: &[usize], final_shape: &[usize]| -> VResult<Tensor> {
                    let u = unbroadcast(g2, target2)?;
                    if u.shape() == final_shape {
                        Ok(u)
                    } else {
                        Ok(u.reshape(final_shape)?.contiguous())
                    }
                };
            let da = if need_da {
                let da2 = T::matmul(&dc2, &swap_last_two(b2_view)?)?;
                Some(finish(&da2, &a2_shape, &a_shape)?)
            } else {
                None
            };
            let db = if need_db {
                let db2 = T::matmul(&swap_last_two(a2_view)?, &dc2)?;
                Some(finish(&db2, &b2_shape, &b_shape)?)
            } else {
                None
            };
            Ok(vec![da, db])
        },
    ))
}

/// Fused affine layer `y = x @ weight^T + bias` with a single autograd node.
///
/// `weight` has shape `[out, in]` and `bias`, when present, has shape `[out]`.
/// Inputs with rank <= 2 use one fused node whose backward computes only the
/// needed gradients: `dW = dY^T @ X`, `db = sum(dY, 0)` and `dX = dY @ W`.
/// Higher-rank (batched) inputs delegate to the generic matmul + add chain so
/// broadcast reductions keep their exact per-batch accumulation order.
pub fn linear(input: &Var, weight: &Var, bias: Option<&Var>) -> VResult<Var> {
    let need_x = input.requires_grad();
    let need_w = weight.requires_grad();
    let has_bias = bias.is_some();
    let need_b = bias.map_or(false, |b| b.requires_grad());
    // Validate operands and run the forward kernel while borrowing the input,
    // weight and bias tensors directly.  Cloning each Tensor only to pass it
    // to the kernel also cloned its shape/stride vectors on every call.
    let (out, x_1d, in_f, out_f) = input.with_data(|xd| {
        weight.with_data(|wd| -> VResult<(Option<Tensor>, bool, usize, usize)> {
            if wd.ndim() != 2 {
                return Err(AutogradError::Shape(format!(
                    "linear weight must be 2-D, got shape {:?}",
                    wd.shape()
                )));
            }
            if xd.ndim() == 0 {
                return Err(AutogradError::Shape(
                    "matmul requires at least 1-D operands; use '*' for scalars".to_string(),
                ));
            }
            let out_f = wd.shape()[0];
            let in_f = wd.shape()[1];
            if *xd.shape().last().unwrap() != in_f {
                return Err(AutogradError::Shape(format!(
                    "linear input last dimension {:?} does not match weight in_features {}",
                    xd.shape().last().unwrap(),
                    in_f
                )));
            }
            if let Some(b) = bias {
                b.with_data(|bdata| -> VResult<()> {
                    if bdata.ndim() != 1 || bdata.shape()[0] != out_f {
                        return Err(AutogradError::Shape(format!(
                            "linear bias shape {:?} does not match out_features {}",
                            bdata.shape(),
                            out_f
                        )));
                    }
                    Ok(())
                })?;
            }
            if xd.ndim() > 2 {
                // Higher-rank inputs take the generic broadcast path below.
                return Ok((None, false, in_f, out_f));
            }
            let out = match bias {
                Some(b) => b.with_data(|bd| T::linear(xd, wd, Some(bd)))?,
                None => T::linear(xd, wd, None)?,
            };
            Ok((Some(out), xd.ndim() == 1, in_f, out_f))
        })
    })?;
    let Some(out) = out else {
        let wt = transpose(weight, 0, 1)?;
        let y = matmul(input, &wt)?;
        return match bias {
            Some(b) => add(&y, b),
            None => Ok(y),
        };
    };
    if !is_grad_enabled() || !(need_x || need_w || need_b) {
        return Ok(Var::new(out, false));
    }
    // A 1-D input needs its original shape for the backward reshape; for the
    // common >=2-D case avoid allocating an unused shape vector.
    let x_shape = if x_1d {
        input.with_data(|xd| xd.shape().to_vec())
    } else {
        Vec::new()
    };
    // Only keep the operand snapshots the backward closure actually reads:
    // the training-step input does not require grad, so its weight snapshot is
    // not needed to compute dW and can be released before the node is built.
    let wd_bwd = if need_x { Some(weight.data()) } else { None };
    let xd_bwd = if need_w { Some(input.data()) } else { None };
    let mut inputs = Vec::with_capacity(if has_bias { 3 } else { 2 });
    inputs.push(input.clone());
    inputs.push(weight.clone());
    if let Some(b) = bias {
        inputs.push(b.clone());
    }
    Ok(make_op(inputs, out, "linear", move |g| {
        let gc_owned;
        let gc: &Tensor = if g.is_contiguous() {
            g
        } else {
            gc_owned = g.contiguous();
            &gc_owned
        };
        let g2_tmp;
        let g2 = if x_1d {
            g2_tmp = gc.reshape(&[1, out_f])?;
            &g2_tmp
        } else {
            gc
        };
        let dx = if need_x {
            let w = wd_bwd.as_ref().ok_or_else(|| {
                AutogradError::Invalid("internal: linear weight snapshot missing".to_string())
            })?;
            let d2 = T::matmul(g2, w)?;
            Some(if x_1d { d2.reshape(&x_shape)? } else { d2 })
        } else {
            None
        };
        let dw = if need_w {
            let x = xd_bwd.as_ref().ok_or_else(|| {
                AutogradError::Invalid("internal: linear input snapshot missing".to_string())
            })?;
            let x2_tmp;
            let x2 = if x_1d {
                x2_tmp = x.reshape(&[1, in_f])?;
                &x2_tmp
            } else {
                x
            };
            let gt = g2.transpose(0, 1)?;
            Some(T::matmul(&gt, x2)?)
        } else {
            None
        };
        let db = if has_bias && need_b {
            Some(T::sum_axis(g2, 0, false)?)
        } else {
            None
        };
        let mut grads = Vec::with_capacity(if has_bias { 3 } else { 2 });
        grads.push(dx);
        grads.push(dw);
        if has_bias {
            grads.push(db);
        }
        Ok(grads)
    }))
}

/// 1-D dot product (scalar output).
pub fn dot(a: &Var, b: &Var) -> VResult<Var> {
    if a.ndim() != 1 || b.ndim() != 1 {
        return Err(AutogradError::Shape(format!(
            "dot expects two 1-D tensors, got {:?} and {:?}",
            a.shape(),
            b.shape()
        )));
    }
    matmul(a, b)
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

pub fn sum_all(a: &Var) -> VResult<Var> {
    let x = a.data();
    let out = T::sum_all(&x)?;
    let shape = x.shape().to_vec();
    Ok(make_op(vec![a.clone()], out, "sum", move |g| {
        // Scalar seed broadcast to the reduced shape.
        let scalar_grad = if g.ndim() == 0 {
            g.clone()
        } else {
            g.reshape(&[])?.contiguous()
        };
        let full = if shape.is_empty() {
            scalar_grad
        } else {
            scalar_grad.broadcast_to(&shape)?.contiguous()
        };
        Ok(vec![Some(full)])
    }))
}

pub fn mean_all(a: &Var) -> VResult<Var> {
    let n = a.numel();
    if n == 0 {
        return Err(AutogradError::Invalid(
            "mean of a zero-element tensor is undefined".to_string(),
        ));
    }
    let x = float_data(&a.data());
    let out = T::mean_all(&x)?;
    let shape = x.shape().to_vec();
    Ok(make_op(vec![a.clone()], out, "mean", move |g| {
        let scalar_grad = if g.ndim() == 0 {
            g.clone()
        } else {
            g.reshape(&[])?.contiguous()
        };
        let full = if shape.is_empty() {
            scalar_grad
        } else {
            scalar_grad.broadcast_to(&shape)?.contiguous()
        };
        Ok(vec![Some(T::div_scalar(&full, n as f64)?)])
    }))
}

/// Materialise the MSE input gradients in one pass.  Each element performs
/// the same IEEE-754 f32 sequence as the per-input closures
/// (`d = pred - target; t = scale * d; grad = t + t`, negated for `target`),
/// without allocating a closure-backed tensor per operand when both operands
/// require gradients.
fn fill_mse_grads(
    shape: &[usize],
    ps: &[f32],
    ts: &[f32],
    scalar_s: Option<f32>,
    gs: &[f32],
    need_p: bool,
    need_t: bool,
) -> VResult<(Option<Tensor>, Option<Tensor>)> {
    let n = ps.len();
    debug_assert_eq!(ts.len(), n);
    // SAFETY: the loops below write every element of each allocated buffer
    // before it is wrapped in a returned Tensor.
    let mut pgrad = if need_p {
        Some(unsafe { Tensor::uninit_f32(shape) })
    } else {
        None
    };
    let mut tgrad = if need_t {
        Some(unsafe { Tensor::uninit_f32(shape) })
    } else {
        None
    };
    match (pgrad.as_mut(), tgrad.as_mut()) {
        (Some(pg), Some(tg)) => {
            let po = pg
                .as_f32_slice_mut()
                .ok_or_else(|| AutogradError::Invalid("internal: F32 gradient buffer".into()))?;
            let to = tg
                .as_f32_slice_mut()
                .ok_or_else(|| AutogradError::Invalid("internal: F32 gradient buffer".into()))?;
            if let Some(s) = scalar_s {
                for i in 0..n {
                    let d = ps[i] - ts[i];
                    let t = s * d;
                    let v = t + t;
                    po[i] = v;
                    to[i] = -v;
                }
            } else {
                for i in 0..n {
                    let d = ps[i] - ts[i];
                    let t = gs[i] * d;
                    let v = t + t;
                    po[i] = v;
                    to[i] = -v;
                }
            }
        }
        (Some(pg), None) => {
            let po = pg
                .as_f32_slice_mut()
                .ok_or_else(|| AutogradError::Invalid("internal: F32 gradient buffer".into()))?;
            if let Some(s) = scalar_s {
                for i in 0..n {
                    let d = ps[i] - ts[i];
                    let t = s * d;
                    po[i] = t + t;
                }
            } else {
                for i in 0..n {
                    let d = ps[i] - ts[i];
                    let t = gs[i] * d;
                    po[i] = t + t;
                }
            }
        }
        (None, Some(tg)) => {
            let to = tg
                .as_f32_slice_mut()
                .ok_or_else(|| AutogradError::Invalid("internal: F32 gradient buffer".into()))?;
            if let Some(s) = scalar_s {
                for i in 0..n {
                    let d = ps[i] - ts[i];
                    let t = s * d;
                    to[i] = -(t + t);
                }
            } else {
                for i in 0..n {
                    let d = ps[i] - ts[i];
                    let t = gs[i] * d;
                    to[i] = -(t + t);
                }
            }
        }
        (None, None) => {}
    }
    Ok((pgrad, tgrad))
}

/// Mean squared error between same-shape predictions and targets.
///
/// Contiguous CPU F32 tensors take a fused single-node path: the forward
/// kernel rounds each `diff` and `diff * diff` in f32 and accumulates in f64
/// exactly like the unfused `sub -> mul -> sum -> div` chain; the backward
/// kernel recomputes the difference and writes the gradient in one pass.  All
/// other dtypes and layouts delegate to that unfused chain.
pub fn mse_loss(pred: &Var, target: &Var, reduction: &str) -> VResult<Var> {
    if !matches!(reduction, "mean" | "sum" | "none") {
        return Err(AutogradError::Invalid(format!(
            "unsupported loss reduction '{}' (expected 'mean', 'sum' or 'none')",
            reduction
        )));
    }
    let need_p = pred.requires_grad();
    let need_t = target.requires_grad();
    let (fast, count) = pred.with_data(|pd| {
        target.with_data(|td| -> VResult<(bool, usize)> {
            if pd.shape() != td.shape() {
                return Err(AutogradError::Shape(format!(
                    "mse_loss shape mismatch: {:?} vs {:?}",
                    pd.shape(),
                    td.shape()
                )));
            }
            let fast = pd.dtype() == DType::F32
                && td.dtype() == DType::F32
                && pd.device() == Device::Cpu
                && td.device() == Device::Cpu
                && pd.is_contiguous()
                && td.is_contiguous();
            Ok((fast, pd.numel()))
        })
    })?;
    if reduction == "mean" && count == 0 {
        return Err(AutogradError::Invalid(
            "cannot take the mean of an empty loss tensor".to_string(),
        ));
    }
    if !fast {
        let diff = sub(pred, target)?;
        let sq = mul(&diff, &diff)?;
        let s = match reduction {
            "mean" | "sum" => sum_all(&sq)?,
            _ => sq,
        };
        return match reduction {
            "mean" => Ok(div_scalar(&s, count as f64)?),
            _ => Ok(s),
        };
    }
    let mean = reduction == "mean";
    let scalar_loss = reduction != "none";
    let out = pred.with_data(|pd| {
        target.with_data(|td| -> VResult<Tensor> {
            let ps = pd.as_f32_slice().ok_or_else(|| {
                AutogradError::Invalid(
                    "internal: contiguous F32 pred slice unavailable".to_string(),
                )
            })?;
            let ts = td.as_f32_slice().ok_or_else(|| {
                AutogradError::Invalid(
                    "internal: contiguous F32 target slice unavailable".to_string(),
                )
            })?;
            if scalar_loss {
                let mut acc = 0.0f64;
                for i in 0..count {
                    let d = ps[i] - ts[i];
                    let sq = d * d;
                    acc += sq as f64;
                }
                let mut val = acc as f32;
                if mean {
                    val /= count as f32;
                }
                Ok(Tensor::scalar(val as f64, DType::F32))
            } else {
                Ok(Tensor::from_fn_f32(pd.shape(), |i| {
                    let d = ps[i] - ts[i];
                    d * d
                }))
            }
        })
    })?;
    if !is_grad_enabled() || (!need_p && !need_t) {
        return Ok(Var::new(out, false));
    }
    // Snapshot the operands for backward only when a graph node is built.
    let pd = pred.data();
    let td = target.data();
    let count_f32 = count as f32;
    Ok(make_op(
        vec![pred.clone(), target.clone()],
        out,
        "mse_loss",
        move |g| {
            let gc_owned;
            let gc: &Tensor = if g.is_contiguous() {
                g
            } else {
                gc_owned = g.contiguous();
                &gc_owned
            };
            let gs = gc.as_f32_slice().ok_or_else(|| {
                AutogradError::Invalid(
                    "internal: contiguous F32 loss gradient unavailable".to_string(),
                )
            })?;
            let ps = pd.as_f32_slice().ok_or_else(|| {
                AutogradError::Invalid(
                    "internal: contiguous F32 pred slice unavailable".to_string(),
                )
            })?;
            let ts = td.as_f32_slice().ok_or_else(|| {
                AutogradError::Invalid(
                    "internal: contiguous F32 target slice unavailable".to_string(),
                )
            })?;
            let (scalar_s, gs_for_elem) = if scalar_loss {
                if gs.len() != 1 {
                    return Err(AutogradError::Shape(format!(
                        "mse_loss scalar gradient has {} elements",
                        gs.len()
                    )));
                }
                let g0 = gs[0];
                (Some(if mean { g0 / count_f32 } else { g0 }), &[][..])
            } else {
                if gs.len() != count {
                    return Err(AutogradError::Shape(format!(
                        "mse_loss elementwise gradient has {} elements, expected {}",
                        gs.len(),
                        count
                    )));
                }
                (None, gs)
            };
            let (gp, gt) =
                fill_mse_grads(pd.shape(), ps, ts, scalar_s, gs_for_elem, need_p, need_t)?;
            let mut grads = Vec::with_capacity(2);
            grads.push(gp);
            grads.push(gt);
            Ok(grads)
        },
    ))
}

pub fn sum_axis(a: &Var, axis: usize, keepdim: bool) -> VResult<Var> {
    let x = a.data();
    let out = T::sum_axis(&x, axis, keepdim)?;
    let in_shape = x.shape().to_vec();
    Ok(make_op(vec![a.clone()], out, "sum_axis", move |g| {
        let gk = if keepdim {
            g.clone()
        } else {
            g.unsqueeze(axis)?
        };
        Ok(vec![Some(gk.broadcast_to(&in_shape)?.contiguous())])
    }))
}

pub fn mean_axis(a: &Var, axis: usize, keepdim: bool) -> VResult<Var> {
    let x = a.data();
    let out = T::mean_axis(&x, axis, keepdim)?;
    let in_shape = x.shape().to_vec();
    let axis_len = x.shape()[axis];
    let scale = 1.0 / axis_len as f64;
    Ok(make_op(vec![a.clone()], out, "mean_axis", move |g| {
        let gk = if keepdim {
            g.clone()
        } else {
            g.unsqueeze(axis)?
        };
        let full = gk.broadcast_to(&in_shape)?.contiguous();
        Ok(vec![Some(T::mul_scalar(&full, scale)?)])
    }))
}

/// Maximum along `axis`; gradients route to the first argmax position.
pub fn max_axis(a: &Var, axis: usize, keepdim: bool) -> VResult<Var> {
    let x = a.data();
    let out = T::max_axis(&x, axis, keepdim)?;
    let argm = T::argmax(&x, Some(axis))?;
    let in_shape = x.shape().to_vec();
    Ok(make_op(vec![a.clone()], out, "max_axis", move |g| {
        let dx = B::max_axis_backward_argmax(&in_shape, axis, keepdim, g, &argm)?;
        Ok(vec![Some(dx)])
    }))
}

/// Elementwise maximum (subgradient to the larger operand, ties split to `a`).
pub fn maximum(a: &Var, b: &Var) -> VResult<Var> {
    let ad = a.data();
    let bd = b.data();
    let out = T::maximum(&ad, &bd)?;
    let sa = a.shape();
    let sb = b.shape();
    let dtype = out.dtype();
    Ok(make_op(
        vec![a.clone(), b.clone()],
        out,
        "maximum",
        move |g| {
            let out_shape = g.shape().to_vec();
            let av = ad.broadcast_to(&out_shape)?.contiguous();
            let bv = bd.broadcast_to(&out_shape)?.contiguous();
            // mask_a = a >= b
            let mut ga = vec![0.0f64; g.numel()];
            let mut gb = vec![0.0f64; g.numel()];
            let gv = g.contiguous().to_vec_f64();
            let ax = av.to_vec_f64();
            let bx = bv.to_vec_f64();
            for i in 0..gv.len() {
                if ax[i] >= bx[i] {
                    ga[i] = gv[i];
                } else {
                    gb[i] = gv[i];
                }
            }
            let ga = Tensor::from_slice_with_dtype(&out_shape, &ga, dtype)?;
            let gb = Tensor::from_slice_with_dtype(&out_shape, &gb, dtype)?;
            Ok(vec![
                Some(unbroadcast(&ga, &sa)?),
                Some(unbroadcast(&gb, &sb)?),
            ])
        },
    ))
}

// ---------------------------------------------------------------------------
// Shape, views, indexing
// ---------------------------------------------------------------------------

pub fn reshape(a: &Var, shape: &[usize]) -> VResult<Var> {
    let x = a.data();
    let out = x.reshape(shape)?;
    let in_shape = x.shape().to_vec();
    Ok(make_op(vec![a.clone()], out, "reshape", move |g| {
        Ok(vec![Some(g.contiguous().reshape(&in_shape)?.contiguous())])
    }))
}

pub fn transpose(a: &Var, d0: usize, d1: usize) -> VResult<Var> {
    let out = a.data().transpose(d0, d1)?;
    Ok(make_op(vec![a.clone()], out, "transpose", move |g| {
        // Return a strided view; consumers that need a dense buffer (optimizer
        // updates, the matmul kernels) materialise it themselves.  For the
        // ubiquitous Linear weight transpose this avoids an extra full-matrix
        // copy-transpose during backward.
        Ok(vec![Some(g.transpose(d0, d1)?)])
    }))
}

/// Transpose the last two dimensions (a 2-D tensor's `.T`).
pub fn t(a: &Var) -> VResult<Var> {
    if a.ndim() != 2 {
        return Err(AutogradError::Invalid(format!(
            "T requires a 2-D tensor, got shape {:?}",
            a.shape()
        )));
    }
    transpose(a, 0, 1)
}

pub fn permute(a: &Var, axes: &[usize]) -> VResult<Var> {
    let out = a.data().permute(axes)?;
    let ndim = a.ndim();
    let mut inv = vec![0usize; ndim];
    for (i, &ax) in axes.iter().enumerate() {
        inv[ax] = i;
    }
    Ok(make_op(vec![a.clone()], out, "permute", move |g| {
        Ok(vec![Some(g.permute(&inv)?.contiguous())])
    }))
}

pub fn unsqueeze(a: &Var, dim: usize) -> VResult<Var> {
    let out = a.data().unsqueeze(dim)?;
    let in_shape = a.shape();
    Ok(make_op(vec![a.clone()], out, "unsqueeze", move |g| {
        Ok(vec![Some(g.contiguous().reshape(&in_shape)?.contiguous())])
    }))
}

pub fn squeeze(a: &Var) -> VResult<Var> {
    let out = a.data().squeeze();
    let in_shape = a.shape();
    Ok(make_op(vec![a.clone()], out, "squeeze", move |g| {
        Ok(vec![Some(g.contiguous().reshape(&in_shape)?.contiguous())])
    }))
}

pub fn broadcast_to(a: &Var, shape: &[usize]) -> VResult<Var> {
    let out = a.data().broadcast_to(shape)?;
    let in_shape = a.shape();
    Ok(make_op(vec![a.clone()], out, "broadcast_to", move |g| {
        Ok(vec![Some(unbroadcast(g, &in_shape)?)])
    }))
}

pub fn slice(a: &Var, ranges: &[(usize, usize)]) -> VResult<Var> {
    let x = a.data();
    if ranges.len() != x.ndim() {
        return Err(AutogradError::Invalid(format!(
            "slice needs {} ranges, got {}",
            x.ndim(),
            ranges.len()
        )));
    }
    let norm: Vec<(usize, usize)> = ranges
        .iter()
        .enumerate()
        .map(|(d, &(s, e))| {
            let dim = x.shape()[d];
            let s = s.min(dim);
            let e = e.min(dim).max(s);
            (s, e)
        })
        .collect();
    let out = x.slice(&norm)?;
    let in_shape = x.shape().to_vec();
    let dtype = x.dtype();
    let norm_saved = norm.clone();
    Ok(make_op(vec![a.clone()], out, "slice", move |g| {
        Ok(vec![Some(B::scatter_view_backward(
            &in_shape,
            &norm_saved,
            g,
            dtype,
        )?)])
    }))
}

pub fn select(a: &Var, dim: usize, index: usize) -> VResult<Var> {
    let x = a.data();
    let out = x.select(dim, index)?;
    let in_shape = x.shape().to_vec();
    let dtype = x.dtype();
    Ok(make_op(vec![a.clone()], out, "select", move |g| {
        Ok(vec![Some(B::select_backward(
            &in_shape, dim, index, g, dtype,
        )?)])
    }))
}

pub fn narrow(a: &Var, dim: usize, start: usize, len: usize) -> VResult<Var> {
    let x = a.data();
    let out = x.narrow(dim, start, len)?;
    let in_shape = x.shape().to_vec();
    let dtype = x.dtype();
    let mut ranges: Vec<(usize, usize)> = in_shape.iter().map(|&s| (0, s)).collect();
    ranges[dim] = (start, start + len);
    Ok(make_op(vec![a.clone()], out, "narrow", move |g| {
        Ok(vec![Some(B::scatter_view_backward(
            &in_shape, &ranges, g, dtype,
        )?)])
    }))
}

/// Split into chunks along `axis`; each chunk is a differentiable `narrow`.
pub fn split(a: &Var, sizes: &[usize], axis: usize) -> VResult<Vec<Var>> {
    let total: usize = sizes.iter().sum();
    if axis >= a.ndim() {
        return Err(AutogradError::Invalid(format!(
            "split axis {} out of range for rank {}",
            axis,
            a.ndim()
        )));
    }
    if total != a.shape()[axis] {
        return Err(AutogradError::Shape(format!(
            "split sizes {:?} sum to {}, axis {} has {}",
            sizes,
            total,
            axis,
            a.shape()[axis]
        )));
    }
    let mut out = Vec::with_capacity(sizes.len());
    let mut start = 0usize;
    for &len in sizes {
        out.push(narrow(a, axis, start, len)?);
        start += len;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Concatenation, stacking, embedding
// ---------------------------------------------------------------------------

pub fn concat(vars: &[Var], axis: isize) -> VResult<Var> {
    if vars.is_empty() {
        return Err(AutogradError::Invalid(
            "concat requires at least one variable".to_string(),
        ));
    }
    let datas: Vec<Tensor> = vars.iter().map(|v| v.data()).collect();
    let ndim = datas[0].ndim();
    let ax = if axis < 0 { axis + ndim as isize } else { axis };
    if ax < 0 || ax >= ndim as isize || ndim == 0 {
        return Err(AutogradError::Invalid(format!(
            "concat axis {} out of range for rank {}",
            axis, ndim
        )));
    }
    let ax = ax as usize;
    let out = N::concat(&datas, axis)?;
    let sizes: Vec<usize> = datas.iter().map(|t| t.shape()[ax]).collect();
    Ok(make_op(vars.to_vec(), out, "concat", move |g| {
        let parts = N::split(&g.contiguous(), &sizes, ax as isize)?;
        Ok(parts.into_iter().map(|p| Some(p.contiguous())).collect())
    }))
}

pub fn stack(vars: &[Var], axis: isize) -> VResult<Var> {
    if vars.is_empty() {
        return Err(AutogradError::Invalid(
            "stack requires at least one variable".to_string(),
        ));
    }
    let datas: Vec<Tensor> = vars.iter().map(|v| v.data()).collect();
    let out_ndim = datas[0].ndim() + 1;
    let ax = if axis < 0 {
        axis + out_ndim as isize
    } else {
        axis
    };
    if ax < 0 || ax >= out_ndim as isize {
        return Err(AutogradError::Invalid(format!(
            "stack axis {} out of range for output rank {}",
            axis, out_ndim
        )));
    }
    let ax = ax as usize;
    let out = N::stack(&datas, axis)?;
    let sizes = vec![1usize; vars.len()];
    Ok(make_op(vars.to_vec(), out, "stack", move |g| {
        let parts = N::split(&g.contiguous(), &sizes, ax as isize)?;
        let mut grads = Vec::with_capacity(parts.len());
        for p in parts {
            grads.push(Some(p.select(ax, 0)?.contiguous()));
        }
        Ok(grads)
    }))
}

/// Row gather from an embedding matrix.  `indices` is non-differentiable.
pub fn embedding(weight: &Var, indices: &Var) -> VResult<Var> {
    if indices.requires_grad() {
        return Err(AutogradError::Invalid(
            "embedding indices cannot require gradients".to_string(),
        ));
    }
    let wd = weight.data();
    let idx = indices.data();
    let out = N::embedding(&wd, &idx)?;
    let w_shape = wd.shape().to_vec();
    let dtype = wd.dtype();
    Ok(make_op(
        vec![weight.clone(), indices.clone()],
        out,
        "embedding",
        move |g| {
            let dw = B::embedding_backward(&w_shape, &idx, g, dtype)?;
            Ok(vec![Some(dw), None])
        },
    ))
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

pub fn layer_norm(
    a: &Var,
    normalized_shape: &[usize],
    weight: Option<&Var>,
    bias: Option<&Var>,
    eps: f64,
) -> VResult<Var> {
    let x = a.data();
    let wd = weight.map(|w| w.data());
    let bd = bias.map(|b| b.data());
    let out = N::layer_norm(&x, normalized_shape, wd.as_ref(), bd.as_ref(), eps)?;
    let ns = normalized_shape.to_vec();
    let has_weight = weight.is_some();
    let has_bias = bias.is_some();
    let mut inputs = vec![a.clone()];
    if let Some(w) = weight {
        inputs.push(w.clone());
    }
    if let Some(b) = bias {
        inputs.push(b.clone());
    }
    Ok(make_op(inputs, out, "layer_norm", move |g| {
        let (dx, dw, db) = B::layer_norm_backward(&x, &ns, wd.as_ref(), bd.as_ref(), g, eps)?;
        let mut grads = vec![Some(dx)];
        if has_weight {
            grads.push(dw);
        }
        if has_bias {
            grads.push(db);
        }
        Ok(grads)
    }))
}

pub fn rms_norm(
    a: &Var,
    normalized_shape: &[usize],
    weight: Option<&Var>,
    eps: f64,
) -> VResult<Var> {
    let x = a.data();
    let wd = weight.map(|w| w.data());
    let out = N::rms_norm(&x, normalized_shape, wd.as_ref(), eps)?;
    let ns = normalized_shape.to_vec();
    let has_weight = weight.is_some();
    let mut inputs = vec![a.clone()];
    if let Some(w) = weight {
        inputs.push(w.clone());
    }
    Ok(make_op(inputs, out, "rms_norm", move |g| {
        let (dx, dw) = B::rms_norm_backward(&x, &ns, wd.as_ref(), g, eps)?;
        let mut grads = vec![Some(dx)];
        if has_weight {
            grads.push(dw);
        }
        Ok(grads)
    }))
}

pub fn batch_norm(
    a: &Var,
    weight: Option<&Var>,
    bias: Option<&Var>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> VResult<Var> {
    let x = a.data();
    let wd = weight.map(|w| w.data());
    let bd = bias.map(|b| b.data());
    let (out, _, _) = N::batch_norm(
        &x,
        wd.as_ref(),
        bd.as_ref(),
        running_mean,
        running_var,
        training,
        momentum,
        eps,
    )?;
    let rm = running_mean.cloned();
    let rv = running_var.cloned();
    let has_weight = weight.is_some();
    let has_bias = bias.is_some();
    let mut inputs = vec![a.clone()];
    if let Some(w) = weight {
        inputs.push(w.clone());
    }
    if let Some(b) = bias {
        inputs.push(b.clone());
    }
    Ok(make_op(inputs, out, "batch_norm", move |g| {
        let (dx, dw, db) = B::batch_norm_backward(
            &x,
            wd.as_ref(),
            bd.as_ref(),
            rm.as_ref(),
            rv.as_ref(),
            training,
            eps,
            g,
        )?;
        let mut grads = vec![Some(dx)];
        if has_weight {
            grads.push(dw);
        }
        if has_bias {
            grads.push(db);
        }
        Ok(grads)
    }))
}

// ---------------------------------------------------------------------------
// Convolution, pooling, dropout, losses
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    input: &Var,
    weight: &Var,
    bias: Option<&Var>,
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    groups: usize,
) -> VResult<Var> {
    let x = input.data();
    let w = weight.data();
    let bd = bias.map(|b| b.data());
    let out = N::conv2d(&x, &w, bd.as_ref(), stride, padding, dilation, groups)?;
    let mut inputs = vec![input.clone(), weight.clone()];
    if let Some(b) = bias {
        inputs.push(b.clone());
    }
    let bias_present = bias.is_some();
    Ok(make_op(inputs, out, "conv2d", move |g| {
        let (dx, dw, db) =
            B::conv2d_backward(&x, &w, g, stride, padding, dilation, groups, bias_present)?;
        let mut grads = vec![Some(dx), Some(dw)];
        if bias_present {
            grads.push(db);
        }
        Ok(grads)
    }))
}

pub fn pool2d(
    input: &Var,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    is_max: bool,
) -> VResult<Var> {
    let x = input.data();
    let out = N::pool2d(&x, kernel, stride, padding, is_max)?;
    Ok(make_op(vec![input.clone()], out, "pool2d", move |g| {
        let dx = B::pool2d_backward(&x, g, kernel, stride, padding, is_max)?;
        Ok(vec![Some(dx)])
    }))
}

/// Build a dropout mask (scale `1/(1-p)` on kept elements) as a constant leaf.
pub fn dropout_mask(
    shape: &[usize],
    p: f64,
    training: bool,
    seed: u64,
    dtype: DType,
) -> VResult<Tensor> {
    if !(0.0..1.0).contains(&p) {
        return Err(AutogradError::Invalid(format!(
            "dropout probability must be in [0, 1), got {}",
            p
        )));
    }
    if !dtype.is_float() {
        return Err(AutogradError::Invalid(
            "dropout requires a floating-point tensor".to_string(),
        ));
    }
    let scale = 1.0 / (1.0 - p);
    if !training {
        return Ok(Tensor::full(shape, 1.0, dtype));
    }
    let n: usize = shape.iter().product();
    let mut rng = Rng::new(seed);
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        vals.push(if rng.next_f64() >= p { scale } else { 0.0 });
    }
    Ok(Tensor::from_slice_with_dtype(shape, &vals, dtype)?)
}

/// Inverted dropout.  In eval mode (or `p == 0`) the input is returned as-is.
/// The mask is deterministic for a given `seed` and does not require grad.
pub fn dropout(a: &Var, p: f64, training: bool, seed: u64) -> VResult<Var> {
    if !(0.0..1.0).contains(&p) {
        return Err(AutogradError::Invalid(format!(
            "dropout probability must be in [0, 1), got {}",
            p
        )));
    }
    if !training || p == 0.0 {
        return Ok(a.clone());
    }
    if !a.dtype().is_float() {
        return Err(AutogradError::Invalid(
            "dropout requires a floating-point tensor".to_string(),
        ));
    }
    let mask = dropout_mask(&a.shape(), p, true, seed, a.dtype())?;
    let mask_var = Var::leaf(mask);
    mul(a, &mask_var)
}

/// One-hot class weights for NLL/cross-entropy: shape `[N, classes]`, zero for
/// ignored samples.  Returned as float32.
pub fn nll_weights(
    targets: &Tensor,
    classes: usize,
    ignore_index: Option<i64>,
) -> VResult<(Tensor, usize)> {
    let tc = targets.contiguous();
    if tc.ndim() != 1 {
        return Err(AutogradError::Invalid(format!(
            "NLL targets must be 1-D, got shape {:?}",
            tc.shape()
        )));
    }
    let n = tc.shape()[0];
    let ids = tc.to_vec_i64();
    let mut w = vec![0.0f32; n * classes];
    let mut valid = 0usize;
    for (i, &id) in ids.iter().enumerate() {
        if let Some(ig) = ignore_index {
            if id == ig {
                continue;
            }
        }
        if id < 0 || id as usize >= classes {
            return Err(AutogradError::IndexOutOfBounds(format!(
                "target {} out of range for {} classes",
                id, classes
            )));
        }
        w[i * classes + id as usize] = 1.0;
        valid += 1;
    }
    Ok((Tensor::from_slice_f32(&[n, classes], &w)?, valid))
}

/// Negative log-likelihood loss from log-probabilities `[N, C]`.
/// `reduction` is `"mean"` or `"sum"`.
pub fn nll_loss(
    log_probs: &Var,
    targets: &Tensor,
    ignore_index: Option<i64>,
    reduction: &str,
) -> VResult<Var> {
    let shape = log_probs.shape();
    if shape.len() != 2 {
        return Err(AutogradError::Shape(format!(
            "nll_loss expects [N, C] log-probabilities, got {:?}",
            shape
        )));
    }
    let n = shape[0];
    let classes = shape[1];
    if targets.numel() != n {
        return Err(AutogradError::Shape(format!(
            "nll_loss got {} targets for batch of {}",
            targets.numel(),
            n
        )));
    }
    let (w, valid) = nll_weights(targets, classes, ignore_index)?;
    if valid == 0 && reduction == "mean" {
        return Err(AutogradError::Invalid(
            "nll_loss mean over zero non-ignored targets".to_string(),
        ));
    }
    let wv = Var::leaf(w.cast(log_probs.dtype()));
    let picked = mul(log_probs, &wv)?;
    let total = sum_all(&picked)?;
    let loss = mul_scalar(&total, -1.0)?;
    match reduction {
        "sum" => Ok(loss),
        "mean" => {
            if valid == 0 {
                Ok(loss)
            } else {
                div_scalar(&loss, valid as f64)
            }
        }
        other => Err(AutogradError::Invalid(format!(
            "unsupported nll_loss reduction '{}' (expected 'mean' or 'sum')",
            other
        ))),
    }
}

/// Cross-entropy from raw logits `[N, C]` (numerically stable log-softmax + NLL).
pub fn cross_entropy(
    logits: &Var,
    targets: &Tensor,
    ignore_index: Option<i64>,
    reduction: &str,
) -> VResult<Var> {
    if logits.ndim() != 2 {
        return Err(AutogradError::Shape(format!(
            "cross_entropy expects [N, C] logits, got {:?}",
            logits.shape()
        )));
    }
    let lp = log_softmax(logits, -1)?;
    nll_loss(&lp, targets, ignore_index, reduction)
}

/// Concatenate a list of same-shape variables along a new leading axis.
pub fn vstack(vars: &[Var]) -> VResult<Var> {
    stack(vars, 0)
}

impl Var {
    pub fn add(&self, other: &Var) -> VResult<Var> {
        add(self, other)
    }
    pub fn sub(&self, other: &Var) -> VResult<Var> {
        sub(self, other)
    }
    pub fn mul(&self, other: &Var) -> VResult<Var> {
        mul(self, other)
    }
    pub fn div(&self, other: &Var) -> VResult<Var> {
        div(self, other)
    }
    pub fn pow(&self, other: &Var) -> VResult<Var> {
        pow(self, other)
    }
    pub fn add_scalar(&self, s: f64) -> VResult<Var> {
        add_scalar(self, s)
    }
    pub fn sub_scalar(&self, s: f64) -> VResult<Var> {
        sub_scalar(self, s)
    }
    pub fn mul_scalar(&self, s: f64) -> VResult<Var> {
        mul_scalar(self, s)
    }
    pub fn div_scalar(&self, s: f64) -> VResult<Var> {
        div_scalar(self, s)
    }
    pub fn pow_scalar(&self, s: f64) -> VResult<Var> {
        pow_scalar(self, s)
    }
    pub fn neg(&self) -> VResult<Var> {
        neg(self)
    }
    pub fn abs(&self) -> VResult<Var> {
        abs(self)
    }
    pub fn clamp(&self, min: f64, max: f64) -> VResult<Var> {
        clamp(self, min, max)
    }
    pub fn sqrt(&self) -> VResult<Var> {
        sqrt(self)
    }
    pub fn exp(&self) -> VResult<Var> {
        exp(self)
    }
    pub fn log(&self) -> VResult<Var> {
        log(self)
    }
    pub fn relu(&self) -> VResult<Var> {
        relu(self)
    }
    pub fn leaky_relu(&self, slope: f64) -> VResult<Var> {
        leaky_relu(self, slope)
    }
    pub fn gelu(&self) -> VResult<Var> {
        gelu(self, false)
    }
    pub fn gelu_tanh(&self) -> VResult<Var> {
        gelu(self, true)
    }
    pub fn sigmoid(&self) -> VResult<Var> {
        sigmoid(self)
    }
    pub fn tanh(&self) -> VResult<Var> {
        tanh(self)
    }
    pub fn silu(&self) -> VResult<Var> {
        silu(self)
    }
    pub fn softmax(&self, axis: isize) -> VResult<Var> {
        softmax(self, axis)
    }
    pub fn log_softmax(&self, axis: isize) -> VResult<Var> {
        log_softmax(self, axis)
    }
    pub fn matmul(&self, other: &Var) -> VResult<Var> {
        matmul(self, other)
    }
    pub fn dot(&self, other: &Var) -> VResult<Var> {
        dot(self, other)
    }
    pub fn linear(&self, weight: &Var, bias: Option<&Var>) -> VResult<Var> {
        linear(self, weight, bias)
    }
    pub fn mse_loss(&self, target: &Var, reduction: &str) -> VResult<Var> {
        mse_loss(self, target, reduction)
    }
    pub fn sum(&self) -> VResult<Var> {
        sum_all(self)
    }
    pub fn mean(&self) -> VResult<Var> {
        mean_all(self)
    }
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> VResult<Var> {
        sum_axis(self, axis, keepdim)
    }
    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> VResult<Var> {
        mean_axis(self, axis, keepdim)
    }
    pub fn max_axis(&self, axis: usize, keepdim: bool) -> VResult<Var> {
        max_axis(self, axis, keepdim)
    }
    pub fn maximum(&self, other: &Var) -> VResult<Var> {
        maximum(self, other)
    }
    pub fn reshape(&self, shape: &[usize]) -> VResult<Var> {
        reshape(self, shape)
    }
    pub fn transpose(&self, d0: usize, d1: usize) -> VResult<Var> {
        transpose(self, d0, d1)
    }
    pub fn t(&self) -> VResult<Var> {
        t(self)
    }
    pub fn permute(&self, axes: &[usize]) -> VResult<Var> {
        permute(self, axes)
    }
    pub fn unsqueeze(&self, dim: usize) -> VResult<Var> {
        unsqueeze(self, dim)
    }
    pub fn squeeze(&self) -> VResult<Var> {
        squeeze(self)
    }
    pub fn broadcast_to(&self, shape: &[usize]) -> VResult<Var> {
        broadcast_to(self, shape)
    }
    pub fn slice(&self, ranges: &[(usize, usize)]) -> VResult<Var> {
        slice(self, ranges)
    }
    pub fn select(&self, dim: usize, index: usize) -> VResult<Var> {
        select(self, dim, index)
    }
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> VResult<Var> {
        narrow(self, dim, start, len)
    }
    pub fn split(&self, sizes: &[usize], axis: usize) -> VResult<Vec<Var>> {
        split(self, sizes, axis)
    }
    pub fn concat(vars: &[Var], axis: isize) -> VResult<Var> {
        concat(vars, axis)
    }
    pub fn stack(vars: &[Var], axis: isize) -> VResult<Var> {
        stack(vars, axis)
    }
    pub fn embedding(weight: &Var, indices: &Var) -> VResult<Var> {
        embedding(weight, indices)
    }
    pub fn layer_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Var>,
        bias: Option<&Var>,
        eps: f64,
    ) -> VResult<Var> {
        layer_norm(self, normalized_shape, weight, bias, eps)
    }
    pub fn rms_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Var>,
        eps: f64,
    ) -> VResult<Var> {
        rms_norm(self, normalized_shape, weight, eps)
    }
    pub fn conv2d(
        &self,
        weight: &Var,
        bias: Option<&Var>,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> VResult<Var> {
        conv2d(self, weight, bias, stride, padding, dilation, groups)
    }
    pub fn pool2d(
        &self,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        is_max: bool,
    ) -> VResult<Var> {
        pool2d(self, kernel, stride, padding, is_max)
    }
    pub fn dropout(&self, p: f64, training: bool, seed: u64) -> VResult<Var> {
        dropout(self, p, training, seed)
    }
}
