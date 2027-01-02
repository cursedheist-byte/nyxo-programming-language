//! Elementwise kernels, reductions, matrix multiplication and random fills.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::cpu;
use crate::{
    broadcast_shape, contiguous_strides, promote_dtype, AlignedVec, DType, Device, Result, Storage,
    Tensor, TensorError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
}

#[inline]
fn f32_bin_op(op: BinaryOp) -> Option<cpu::F32BinOp> {
    match op {
        BinaryOp::Add => Some(cpu::F32BinOp::Add),
        BinaryOp::Sub => Some(cpu::F32BinOp::Sub),
        BinaryOp::Mul => Some(cpu::F32BinOp::Mul),
        BinaryOp::Div => Some(cpu::F32BinOp::Div),
        _ => None,
    }
}

/// Map an operand view to the broadcast output shape, returning logical
/// strides relative to the output shape (0 for broadcast dimensions).
fn broadcast_strides(t: &Tensor, out_shape: &[usize]) -> Result<(Vec<usize>, usize)> {
    if out_shape.len() < t.ndim() {
        return Err(TensorError::ShapeMismatch(format!(
            "cannot broadcast {:?} to {:?}",
            t.shape, out_shape
        )));
    }
    let lead = out_shape.len() - t.ndim();
    let mut strides = vec![0usize; out_shape.len()];
    for d in 0..t.ndim() {
        let od = lead + d;
        if t.shape[d] == out_shape[od] {
            strides[od] = t.strides[d];
        } else if t.shape[d] == 1 {
            strides[od] = 0;
        } else {
            return Err(TensorError::ShapeMismatch(format!(
                "operand shape {:?} is not broadcastable to {:?}",
                t.shape, out_shape
            )));
        }
    }
    Ok((strides, t.offset))
}

#[inline]
fn apply_binary_float(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Pow => a.powf(b),
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
    }
}

#[inline]
fn apply_binary_int(op: BinaryOp, a: i64, b: i64) -> i64 {
    match op {
        BinaryOp::Add => a.wrapping_add(b),
        BinaryOp::Sub => a.wrapping_sub(b),
        BinaryOp::Mul => a.wrapping_mul(b),
        BinaryOp::Div => {
            if b == 0 {
                0
            } else {
                a.wrapping_div(b)
            }
        }
        BinaryOp::Pow => {
            if b < 0 {
                0
            } else if b > u32::MAX as i64 {
                if a == 0 {
                    0
                } else if a == 1 {
                    1
                } else {
                    0
                }
            } else {
                a.wrapping_pow(b as u32)
            }
        }
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
    }
}

/// Elementwise binary operation with NumPy broadcasting and dtype promotion.
pub fn binary_op(a: &Tensor, b: &Tensor, op: BinaryOp) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    // True division of two integer/bool tensors promotes to float64, matching
    // NumPy/PyTorch rather than truncating.
    let out_dtype = if op == BinaryOp::Div && !a.dtype().is_float() && !b.dtype().is_float() {
        DType::F64
    } else if op == BinaryOp::Pow {
        if a.dtype().is_float() || b.dtype().is_float() {
            promote_dtype(a.dtype(), b.dtype())
        } else {
            DType::F64
        }
    } else {
        promote_dtype(a.dtype(), b.dtype())
    };
    let (sa, oa) = broadcast_strides(a, &out_shape)?;
    let (sb, ob) = broadcast_strides(b, &out_shape)?;
    let n: usize = out_shape.iter().product();
    let int_out = !out_dtype.is_float() && out_dtype != DType::Bool;
    let a_int = !a.dtype().is_float() && a.dtype() != DType::Bool;
    let b_int = !b.dtype().is_float() && b.dtype() != DType::Bool;
    let integer_math = int_out && a_int && b_int && !matches!(op, BinaryOp::Div | BinaryOp::Pow);

    if n == 0 {
        let strides = contiguous_strides(&out_shape);
        return Ok(Tensor::from_storage(
            Storage::zeros(out_dtype, 0),
            out_shape,
            strides,
            0,
            Device::Cpu,
        ));
    }

    // Native f32 elementwise path: contiguous loops without per-element f64
    // round-trips or index recomputation on the common shapes.
    if out_dtype == DType::F32 && a.dtype() == DType::F32 && b.dtype() == DType::F32 {
        let av = a.storage.as_f32_slice().expect("F32 storage");
        let bv = b.storage.as_f32_slice().expect("F32 storage");
        // Every branch below writes all n output elements before returning,
        // so the buffer can skip the zero-fill of `zeros`.
        let mut store = Storage::F32(unsafe { AlignedVec::uninit(n) });
        {
            let out = store.as_f32_slice_mut().expect("F32 output storage");
            macro_rules! bin_rows {
                ($f:expr) => {{
                    let cols = *out_shape.last().expect("rank >= 1");
                    let rows = n / cols;
                    for r in 0..rows {
                        let base = r * cols;
                        let orow = &mut out[base..base + cols];
                        let xrow = &av[oa + base..oa + base + cols];
                        let yrow = &bv[ob..ob + cols];
                        for j in 0..cols {
                            orow[j] = $f(xrow[j], yrow[j]);
                        }
                    }
                }};
            }
            macro_rules! bin_same {
                ($f:expr) => {{
                    let x = &av[oa..oa + n];
                    let y = &bv[ob..ob + n];
                    for i in 0..n {
                        out[i] = $f(x[i], y[i]);
                    }
                }};
            }
            macro_rules! bin_bcast {
                () => {{
                    let ndim = out_shape.len();
                    let mut idx = vec![0usize; ndim];
                    for flat in 0..n {
                        let mut pa = oa;
                        let mut pb = ob;
                        for d in 0..ndim {
                            pa += idx[d] * sa[d];
                            pb += idx[d] * sb[d];
                        }
                        let x = av[pa];
                        let y = bv[pb];
                        out[flat] = match op {
                            BinaryOp::Add => x + y,
                            BinaryOp::Sub => x - y,
                            BinaryOp::Mul => x * y,
                            BinaryOp::Div => x / y,
                            BinaryOp::Pow => x.powf(y),
                            BinaryOp::Max => x.max(y),
                            BinaryOp::Min => x.min(y),
                        };
                        for d in (0..ndim).rev() {
                            idx[d] += 1;
                            if idx[d] < out_shape[d] {
                                break;
                            }
                            idx[d] = 0;
                        }
                    }
                }};
            }
            let a_full = a.shape == out_shape && a.is_contiguous();
            let b_full = b.shape == out_shape && b.is_contiguous();
            let cols = out_shape.last().copied().unwrap_or(0);
            let b_bias = a_full && b.ndim() == 1 && b.shape[0] == cols && b.is_contiguous();
            let a_bias = b_full && a.ndim() == 1 && a.shape[0] == cols && a.is_contiguous();
            if a_full && b_full {
                if let Some(bop) = f32_bin_op(op) {
                    cpu::binary_f32(bop, &av[oa..oa + n], &bv[ob..ob + n], out);
                } else {
                    match op {
                        BinaryOp::Pow => bin_same!(|x: f32, y: f32| x.powf(y)),
                        BinaryOp::Max => bin_same!(|x: f32, y: f32| x.max(y)),
                        BinaryOp::Min => bin_same!(|x: f32, y: f32| x.min(y)),
                        _ => unreachable!(),
                    }
                }
            } else if b_bias {
                // Row-wise bias op (transformer linear layers, MLP, ...).
                if let Some(bop) = f32_bin_op(op) {
                    let rows = n / cols;
                    let bslice = &bv[ob..ob + cols];
                    for r in 0..rows {
                        let base = r * cols;
                        cpu::binary_f32(
                            bop,
                            &av[oa + base..oa + base + cols],
                            bslice,
                            &mut out[base..base + cols],
                        );
                    }
                } else {
                    match op {
                        BinaryOp::Pow => bin_rows!(|x: f32, y: f32| x.powf(y)),
                        BinaryOp::Max => bin_rows!(|x: f32, y: f32| x.max(y)),
                        BinaryOp::Min => bin_rows!(|x: f32, y: f32| x.min(y)),
                        _ => unreachable!(),
                    }
                }
            } else if a_bias {
                // Left-hand 1-D bias against full right operand.
                let rows = n / cols;
                if let Some(bop) = f32_bin_op(op) {
                    let aslice = &av[oa..oa + cols];
                    for r in 0..rows {
                        let base = r * cols;
                        cpu::binary_f32(
                            bop,
                            aslice,
                            &bv[ob + base..ob + base + cols],
                            &mut out[base..base + cols],
                        );
                    }
                } else {
                    for r in 0..rows {
                        let base = r * cols;
                        let xrow = &av[oa..oa + cols];
                        let yrow = &bv[ob + base..ob + base + cols];
                        let orow = &mut out[base..base + cols];
                        match op {
                            BinaryOp::Pow => {
                                for j in 0..cols {
                                    orow[j] = xrow[j].powf(yrow[j]);
                                }
                            }
                            BinaryOp::Max => {
                                for j in 0..cols {
                                    orow[j] = xrow[j].max(yrow[j]);
                                }
                            }
                            BinaryOp::Min => {
                                for j in 0..cols {
                                    orow[j] = xrow[j].min(yrow[j]);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            } else {
                bin_bcast!();
            }
        }
        return Ok(Tensor {
            storage: Arc::new(store),
            shape: out_shape.clone(),
            strides: contiguous_strides(&out_shape),
            offset: 0,
            device: Device::Cpu,
        });
    }

    let mut storage = Storage::zeros(out_dtype, n);
    let mut off = 0usize;
    let ndim = out_shape.len();
    let mut idx = vec![0usize; ndim];
    for flat in 0..n {
        let mut pa = oa;
        let mut pb = ob;
        for d in 0..ndim {
            pa += idx[d] * sa[d];
            pb += idx[d] * sb[d];
        }
        if integer_math {
            let av = a.storage.get_i64(pa);
            let bv = b.storage.get_i64(pb);
            storage.set_i64(flat, apply_binary_int(op, av, bv));
        } else if matches!(op, BinaryOp::Max | BinaryOp::Min)
            && a.dtype() == DType::Bool
            && b.dtype() == DType::Bool
        {
            let av = a.storage.get_i64(pa);
            let bv = b.storage.get_i64(pb);
            storage.set_i64(
                flat,
                if op == BinaryOp::Max {
                    av.max(bv)
                } else {
                    av.min(bv)
                },
            );
        } else {
            let av = a.storage.get_f64(pa);
            let bv = b.storage.get_f64(pb);
            storage.set_f64(flat, apply_binary_float(op, av, bv));
        }
        let _ = (off, &mut idx);
        for d in (0..ndim).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
        off += 1;
    }
    Ok(Tensor {
        storage: Arc::new(storage),
        shape: out_shape.clone(),
        strides: contiguous_strides(&out_shape),
        offset: 0,
        device: Device::Cpu,
    })
}

pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary_op(a, b, BinaryOp::Add)
}
pub fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary_op(a, b, BinaryOp::Sub)
}
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary_op(a, b, BinaryOp::Mul)
}
pub fn div(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary_op(a, b, BinaryOp::Div)
}
pub fn pow(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary_op(a, b, BinaryOp::Pow)
}
pub fn maximum(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary_op(a, b, BinaryOp::Max)
}
pub fn minimum(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary_op(a, b, BinaryOp::Min)
}

/// Elementwise scalar operation, preserving the tensor dtype unless the op
/// itself requires a float result (e.g. `pow` with fractional exponents).
pub fn scalar_op(a: &Tensor, scalar: f64, op: BinaryOp) -> Result<Tensor> {
    let out_dtype = if a.dtype().is_float() {
        a.dtype()
    } else if op == BinaryOp::Div {
        DType::F64
    } else {
        a.dtype()
    };
    let n = a.numel();
    let src = a.compact_cow();
    if out_dtype == DType::F32 && src.dtype() == DType::F32 {
        let xs = src.storage.as_f32_slice().expect("F32 storage");
        let s = scalar as f32;
        // SAFETY: every branch below writes all `n` output elements.
        let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
        if n > 0 {
            let out = st.as_f32_slice_mut().expect("F32 output storage");
            let x = &xs[src.offset..src.offset + n];
            if let Some(bop) = f32_bin_op(op) {
                cpu::scalar_f32(bop, x, s, out);
            } else {
                match op {
                    BinaryOp::Pow => {
                        for i in 0..n {
                            out[i] = x[i].powf(s);
                        }
                    }
                    BinaryOp::Max => {
                        for i in 0..n {
                            out[i] = x[i].max(s);
                        }
                    }
                    BinaryOp::Min => {
                        for i in 0..n {
                            out[i] = x[i].min(s);
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        return Ok(Tensor {
            storage: Arc::new(st),
            shape: src.shape.clone(),
            strides: contiguous_strides(&src.shape),
            offset: 0,
            device: Device::Cpu,
        });
    }
    if out_dtype == DType::F64 && src.dtype() == DType::F64 {
        // Direct f64 slice path: avoids per-element Storage dtype dispatch,
        // which dominated F64 scalar operations.  Match outside the loop so
        // each branch is a tight, auto-vectorisable loop.
        let xs = src.storage.as_f64_slice().expect("F64 storage");
        // SAFETY: the `iter_mut().zip(x.iter())` loop below writes all `n`
        // output elements for every operator variant.
        let mut st = Storage::F64(unsafe { AlignedVec::uninit(n) });
        if n > 0 {
            let out = st.as_f64_slice_mut().expect("F64 output storage");
            let x = &xs[src.offset..src.offset + n];
            match op {
                BinaryOp::Add => out
                    .iter_mut()
                    .zip(x.iter())
                    .for_each(|(o, v)| *o = *v + scalar),
                BinaryOp::Sub => out
                    .iter_mut()
                    .zip(x.iter())
                    .for_each(|(o, v)| *o = *v - scalar),
                BinaryOp::Mul => out
                    .iter_mut()
                    .zip(x.iter())
                    .for_each(|(o, v)| *o = *v * scalar),
                BinaryOp::Div => out
                    .iter_mut()
                    .zip(x.iter())
                    .for_each(|(o, v)| *o = *v / scalar),
                BinaryOp::Pow => out
                    .iter_mut()
                    .zip(x.iter())
                    .for_each(|(o, v)| *o = v.powf(scalar)),
                BinaryOp::Max => out
                    .iter_mut()
                    .zip(x.iter())
                    .for_each(|(o, v)| *o = v.max(scalar)),
                BinaryOp::Min => out
                    .iter_mut()
                    .zip(x.iter())
                    .for_each(|(o, v)| *o = v.min(scalar)),
            }
        }
        return Ok(Tensor {
            storage: Arc::new(st),
            shape: src.shape.clone(),
            strides: contiguous_strides(&src.shape),
            offset: 0,
            device: Device::Cpu,
        });
    }
    let mut storage = Storage::zeros(out_dtype, n);
    let integer_math = !out_dtype.is_float()
        && out_dtype != DType::Bool
        && !a.dtype().is_float()
        && !matches!(op, BinaryOp::Div | BinaryOp::Pow);
    for i in 0..n {
        if integer_math {
            storage.set_i64(
                i,
                apply_binary_int(op, src.storage.get_i64(i), scalar as i64),
            );
        } else if out_dtype == DType::Bool {
            let x = apply_binary_float(op, src.storage.get_f64(i), scalar);
            storage.set_i64(i, (x != 0.0 && !x.is_nan()) as i64);
        } else {
            storage.set_f64(i, apply_binary_float(op, src.storage.get_f64(i), scalar));
        }
    }
    Ok(Tensor {
        storage: Arc::new(storage),
        shape: src.shape.clone(),
        strides: contiguous_strides(&src.shape),
        offset: 0,
        device: Device::Cpu,
    })
}

pub fn add_scalar(a: &Tensor, s: f64) -> Result<Tensor> {
    scalar_op(a, s, BinaryOp::Add)
}
pub fn sub_scalar(a: &Tensor, s: f64) -> Result<Tensor> {
    scalar_op(a, s, BinaryOp::Sub)
}
pub fn mul_scalar(a: &Tensor, s: f64) -> Result<Tensor> {
    scalar_op(a, s, BinaryOp::Mul)
}
pub fn div_scalar(a: &Tensor, s: f64) -> Result<Tensor> {
    scalar_op(a, s, BinaryOp::Div)
}
pub fn pow_scalar(a: &Tensor, s: f64) -> Result<Tensor> {
    scalar_op(a, s, BinaryOp::Pow)
}

/// Unary elementwise map preserving dtype for float tensors.
pub fn unary_map(a: &Tensor, f: impl Fn(f64) -> f64) -> Result<Tensor> {
    let src = a.compact_cow();
    let n = src.numel();
    if src.dtype() == DType::F32 {
        let xs = src.storage.as_f32_slice().expect("F32 storage");
        // SAFETY: every element is written below (loop covers `n`).
        let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
        if n > 0 {
            let out = st.as_f32_slice_mut().expect("F32 output storage");
            let x = &xs[src.offset..src.offset + n];
            for i in 0..n {
                out[i] = f(x[i] as f64) as f32;
            }
        }
        return Ok(Tensor {
            storage: Arc::new(st),
            shape: src.shape.clone(),
            strides: contiguous_strides(&src.shape),
            offset: 0,
            device: Device::Cpu,
        });
    }
    if src.dtype() == DType::F64 {
        let xs = src.storage.as_f64_slice().expect("F64 storage");
        // SAFETY: the loop below writes all `n` output elements.
        let mut st = Storage::F64(unsafe { AlignedVec::uninit(n) });
        if n > 0 {
            let out = st.as_f64_slice_mut().expect("F64 output storage");
            let x = &xs[src.offset..src.offset + n];
            for i in 0..n {
                out[i] = f(x[i]);
            }
        }
        return Ok(Tensor {
            storage: Arc::new(st),
            shape: src.shape.clone(),
            strides: contiguous_strides(&src.shape),
            offset: 0,
            device: Device::Cpu,
        });
    }
    let mut out = Tensor::zeros(&src.shape, src.dtype());
    for i in 0..n {
        out.storage_mut().set_f64(i, f(src.storage.get_f64(i)));
    }
    Ok(out)
}

pub fn neg(a: &Tensor) -> Result<Tensor> {
    if a.dtype().is_float() {
        unary_map(a, |x| -x)
    } else {
        let src = a.contiguous();
        let mut out = Tensor::zeros(&src.shape, src.dtype());
        for i in 0..src.numel() {
            out.storage_mut()
                .set_i64(i, src.storage.get_i64(i).wrapping_neg());
        }
        Ok(out)
    }
}

pub fn abs(a: &Tensor) -> Result<Tensor> {
    if a.dtype().is_float() {
        unary_map(a, |x| x.abs())
    } else {
        let src = a.contiguous();
        let mut out = Tensor::zeros(&src.shape, src.dtype());
        for i in 0..src.numel() {
            out.storage_mut()
                .set_i64(i, src.storage.get_i64(i).saturating_abs());
        }
        Ok(out)
    }
}

pub fn sqrt(a: &Tensor) -> Result<Tensor> {
    let out_dtype = if a.dtype().is_float() {
        a.dtype()
    } else {
        DType::F64
    };
    let src = a.contiguous();
    let mut out = Tensor::zeros(&src.shape, out_dtype);
    for i in 0..src.numel() {
        out.storage_mut().set_f64(i, src.storage.get_f64(i).sqrt());
    }
    Ok(out)
}

/// Elementwise equality; returns a Bool tensor.
pub fn equal(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let (sa, oa) = broadcast_strides(a, &out_shape)?;
    let (sb, ob) = broadcast_strides(b, &out_shape)?;
    let n: usize = out_shape.iter().product();
    let mut storage = Storage::zeros(DType::Bool, n);
    let ndim = out_shape.len();
    let mut idx = vec![0usize; ndim];
    for flat in 0..n {
        let mut pa = oa;
        let mut pb = ob;
        for d in 0..ndim {
            pa += idx[d] * sa[d];
            pb += idx[d] * sb[d];
        }
        let eq = if !a.dtype().is_float() && !b.dtype().is_float() {
            a.storage.get_i64(pa) == b.storage.get_i64(pb)
        } else {
            a.storage.get_f64(pa) == b.storage.get_f64(pb)
        };
        storage.set_i64(flat, eq as i64);
        for d in (0..ndim).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    let strides = contiguous_strides(&out_shape);
    Ok(Tensor::from_storage(
        storage,
        out_shape,
        strides,
        0,
        Device::Cpu,
    ))
}

/// Comparison against a scalar (returns Bool tensor).
pub fn compare_scalar(a: &Tensor, s: f64, kind: CompareKind) -> Result<Tensor> {
    let src = a.contiguous();
    let n = src.numel();
    // Typed contiguous fast paths: avoid per-element Storage dispatch while
    // preserving the exact f64 promotion semantics of Storage::get_f64.
    macro_rules! compare_float {
        ($vals:expr) => {{
            let vals = $vals;
            let mut bytes = AlignedVec::<u8>::zeros(n);
            let dst = bytes.as_mut_slice();
            match kind {
                CompareKind::Lt => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) < s) as u8;
                    }
                }
                CompareKind::Le => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) <= s) as u8;
                    }
                }
                CompareKind::Gt => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) > s) as u8;
                    }
                }
                CompareKind::Ge => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) >= s) as u8;
                    }
                }
                CompareKind::Eq => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) == s) as u8;
                    }
                }
                CompareKind::Ne => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) != s) as u8;
                    }
                }
            }
            return Ok(Tensor::from_storage(
                Storage::Bool(bytes),
                src.shape.clone(),
                contiguous_strides(&src.shape),
                0,
                Device::Cpu,
            ));
        }};
    }
    match src.storage.as_ref() {
        Storage::F32(v) => compare_float!(&v[..n]),
        Storage::F64(v) => compare_float!(&v[..n]),
        Storage::I64(v) => compare_float!(&v[..n]),
        Storage::U8(v) => {
            let vals = &v[..n];
            let mut bytes = AlignedVec::<u8>::zeros(n);
            let dst = bytes.as_mut_slice();
            match kind {
                CompareKind::Lt => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) < s) as u8;
                    }
                }
                CompareKind::Le => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) <= s) as u8;
                    }
                }
                CompareKind::Gt => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) > s) as u8;
                    }
                }
                CompareKind::Ge => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) >= s) as u8;
                    }
                }
                CompareKind::Eq => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) == s) as u8;
                    }
                }
                CompareKind::Ne => {
                    for i in 0..n {
                        dst[i] = ((vals[i] as f64) != s) as u8;
                    }
                }
            }
            return Ok(Tensor::from_storage(
                Storage::Bool(bytes),
                src.shape.clone(),
                contiguous_strides(&src.shape),
                0,
                Device::Cpu,
            ));
        }
        Storage::Bool(v) => {
            // Storage::get_f64 maps any non-zero byte to 1.0 and zero to 0.0.
            let vals = &v[..n];
            let mut bytes = AlignedVec::<u8>::zeros(n);
            let dst = bytes.as_mut_slice();
            for i in 0..n {
                let x = (vals[i] != 0) as i64 as f64;
                dst[i] = match kind {
                    CompareKind::Lt => x < s,
                    CompareKind::Le => x <= s,
                    CompareKind::Gt => x > s,
                    CompareKind::Ge => x >= s,
                    CompareKind::Eq => x == s,
                    CompareKind::Ne => x != s,
                } as u8;
            }
            return Ok(Tensor::from_storage(
                Storage::Bool(bytes),
                src.shape.clone(),
                contiguous_strides(&src.shape),
                0,
                Device::Cpu,
            ));
        }
        _ => {}
    }
    let mut out = Tensor::zeros(&src.shape, DType::Bool);
    for i in 0..n {
        let x = src.storage.get_f64(i);
        let b = match kind {
            CompareKind::Lt => x < s,
            CompareKind::Le => x <= s,
            CompareKind::Gt => x > s,
            CompareKind::Ge => x >= s,
            CompareKind::Eq => x == s,
            CompareKind::Ne => x != s,
        };
        out.storage_mut().set_i64(i, b as i64);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareKind {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

fn matmul_f64_2d(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut bt = cpu::take_f64_scratch(n * k);
    for j in 0..n {
        for p in 0..k {
            bt[j * k + p] = b[p * n + j];
        }
    }
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let br = &bt[j * k..(j + 1) * k];
            let mut s = 0.0f64;
            for p in 0..k {
                s += ar[p] * br[p];
            }
            out[i * n + j] = s;
        }
    }
    cpu::give_f64_scratch(bt);
    out
}

/// Generic 2-D matmul used for dtypes other than f32/f64.  Accumulates in
/// f64 for float dtypes and i128 for integer dtypes (two's-complement wrap on
/// store), so there is no intermediate precision loss for int64 products.
fn matmul_generic_2d(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    k: usize,
    n: usize,
    out_dtype: DType,
) -> Tensor {
    let ac = a.contiguous();
    let bc = b.contiguous();
    let mut out = Tensor::zeros(&[m, n], out_dtype);
    let use_int = !out_dtype.is_float() && !a.dtype().is_float() && !b.dtype().is_float();
    for i in 0..m {
        for j in 0..n {
            if use_int {
                let mut acc: i128 = 0;
                for p in 0..k {
                    let av = ac.storage.get_i64(i * k + p) as i128;
                    let bv = bc.storage.get_i64(p * n + j) as i128;
                    acc = acc.wrapping_add(av.wrapping_mul(bv));
                }
                out.storage_mut().set_i64(i * n + j, acc as i64);
            } else {
                let mut acc = 0.0f64;
                for p in 0..k {
                    let av = ac.storage.get_f64(i * k + p);
                    let bv = bc.storage.get_f64(p * n + j);
                    acc += av * bv;
                }
                out.storage_mut().set_f64(i * n + j, acc);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Bounded cache of packed 16-column B panels for repeated matmul weights
// ---------------------------------------------------------------------------

struct PackedBEntry {
    /// `Arc::as_ptr` identity of the source storage allocation.
    storage_id: usize,
    ptr: usize,
    elems: usize,
    k: usize,
    n: usize,
    transposed: bool,
    packed: Arc<Vec<f32>>,
    /// Pins the source allocation so its address cannot be reused while the
    /// cache entry is alive.  Every mutable accessor invalidates the entries
    /// for its storage before mutating (see `invalidate_packed_b_for_storage`),
    /// so a cached packed panel can never outlive a mutation of its source
    /// while the pin keeps the slice address stable for cache hits.
    _pin: Arc<Storage>,
}

const PACKED_B_MAX_ENTRIES: usize = 16;
const PACKED_B_MAX_BYTES: usize = 64 * 1024 * 1024;
const PACKED_B_MIN_BYTES: usize = 8 * 1024;

fn packed_b_cache() -> &'static Mutex<Vec<PackedBEntry>> {
    static CACHE: OnceLock<Mutex<Vec<PackedBEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Number of live cache entries, read lock-free by mutable tensor accessors so
/// mutations while the cache is empty never touch the cache mutex.
static PACKED_B_ENTRIES: AtomicUsize = AtomicUsize::new(0);

/// Drop every packed-panel cache entry derived from `storage_id` (the
/// `Arc::as_ptr` identity of the tensor storage).  `Tensor` mutation paths call
/// this before `Arc::make_mut`, so an in-place update (for example an optimiser
/// step on a parameter whose panels were cached by a previous forward pass)
/// cannot read stale packed data, while the pin held by this cache is dropped
/// first so a mutation with no other owner proceeds without a copy.
pub(crate) fn invalidate_packed_b_for_storage(storage_id: usize) {
    if PACKED_B_ENTRIES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut guard = packed_b_cache().lock().unwrap_or_else(|e| e.into_inner());
    let before = guard.len();
    guard.retain(|e| e.storage_id != storage_id);
    if guard.len() != before {
        PACKED_B_ENTRIES.store(guard.len(), Ordering::Relaxed);
    }
}

/// Non-inserting packed-panel cache lookup.  `b` is the row-major `[k, n]`
/// buffer when `transposed` is false, or the row-major `[n, k]` buffer whose
/// transpose is the logical `[k, n]` operand when `transposed` is true.  Only
/// operands with `n % 16 == 0` and at least [`PACKED_B_MIN_BYTES`] bytes are
/// cacheable; a hit refreshes the entry's LRU position.
fn lookup_packed_b(b: &[f32], k: usize, n: usize, transposed: bool) -> Option<Arc<Vec<f32>>> {
    if k == 0 || n == 0 || n % 16 != 0 {
        return None;
    }
    let elems = k * n;
    if elems * 4 < PACKED_B_MIN_BYTES || b.len() < elems {
        return None;
    }
    let ptr = b.as_ptr() as usize;
    let mut guard = packed_b_cache().lock().unwrap_or_else(|e| e.into_inner());
    let pos = guard.iter().position(|e| {
        e.ptr == ptr && e.elems == elems && e.k == k && e.n == n && e.transposed == transposed
    })?;
    let entry = guard.remove(pos);
    let packed = Arc::clone(&entry.packed);
    guard.push(entry);
    Some(packed)
}

/// Packed-B cache lookup.  With `transposed=false`, `b` is the row-major
/// `[k, n]` matrix itself.  With `transposed=true`, `b` is the underlying
/// row-major `[n, k]` buffer and the logical operand is its transpose
/// (`B[p, j] = b[j * k + p]`), matching the `[1, k]` strides of a transposed
/// matmul operand.  Only operands with `n % 16 == 0` use the packed kernels.
fn get_packed_b(
    storage: Arc<Storage>,
    b: &[f32],
    k: usize,
    n: usize,
    transposed: bool,
) -> Option<Arc<Vec<f32>>> {
    if k == 0 || n == 0 || n % 16 != 0 {
        return None;
    }
    let elems = k * n;
    if elems * 4 < PACKED_B_MIN_BYTES || b.len() < elems {
        return None;
    }
    let ptr = b.as_ptr() as usize;
    let storage_id = Arc::as_ptr(&storage) as usize;
    {
        let mut guard = packed_b_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|e| {
            e.ptr == ptr && e.elems == elems && e.k == k && e.n == n && e.transposed == transposed
        }) {
            let entry = guard.remove(pos);
            let packed = Arc::clone(&entry.packed);
            guard.push(entry);
            return Some(packed);
        }
    }
    let packed = Arc::new(if transposed {
        cpu::pack_b_panels_transposed_f32(&b[..elems], k, n)
    } else {
        cpu::pack_b_panels_f32(&b[..elems], k, n)
    });
    let mut guard = packed_b_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = guard.iter().position(|e| {
        e.ptr == ptr && e.elems == elems && e.k == k && e.n == n && e.transposed == transposed
    }) {
        let entry = guard.remove(pos);
        let existing = Arc::clone(&entry.packed);
        guard.push(entry);
        return Some(existing);
    }
    guard.push(PackedBEntry {
        storage_id,
        ptr,
        elems,
        k,
        n,
        transposed,
        packed: Arc::clone(&packed),
        _pin: storage,
    });
    let mut total: usize = guard.iter().map(|e| e.packed.len() * 4).sum();
    while guard.len() > PACKED_B_MAX_ENTRIES || total > PACKED_B_MAX_BYTES {
        let removed = guard.remove(0);
        total = total.saturating_sub(removed.packed.len() * 4);
    }
    PACKED_B_ENTRIES.store(guard.len(), Ordering::Relaxed);
    Some(packed)
}

/// 2-D matrix multiply for a specific output dtype.
fn matmul_2d_dtype(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    k: usize,
    n: usize,
    out_dtype: DType,
) -> Tensor {
    matmul_2d_dtype_bias(a, b, m, k, n, out_dtype, None)
}

/// Native f32 GEMM dispatch with an optional per-column f32 bias epilogue.
fn gemm_packed_opt(
    a: &[f32],
    packed: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n_pad: usize,
    n_out: usize,
    bias: Option<&[f32]>,
    act: Option<cpu::F32UnaryOp>,
) {
    match (bias, act) {
        (Some(bv), Some(op)) => {
            cpu::gemm_f32_packed_panels_bias_act(a, packed, c, m, k, n_pad, n_out, bv, op)
        }
        (Some(bv), None) => cpu::gemm_f32_packed_panels_bias(a, packed, c, m, k, n_pad, n_out, bv),
        (None, None) => cpu::gemm_f32_packed_panels(a, packed, c, m, k, n_pad, n_out),
        (None, Some(_)) => unreachable!("fused activation epilogue requires a bias"),
    }
}

fn gemm_dense_opt(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    act: Option<cpu::F32UnaryOp>,
) {
    match (bias, act) {
        (Some(bv), Some(op)) => cpu::gemm_f32_bias_act(a, b, c, m, k, n, bv, op),
        (Some(bv), None) => cpu::gemm_f32_bias(a, b, c, m, k, n, bv),
        (None, None) => cpu::gemm_f32(a, b, c, m, k, n),
        (None, Some(_)) => unreachable!("fused activation epilogue requires a bias"),
    }
}

/// Bias-aware variant of [`matmul_2d_dtype`].  `bias` is only supported for
/// the F32 CPU path (where it is a contiguous per-column slice of length `n`)
/// and is added in f32 after the full k reduction, matching an unfused
/// `matmul` followed by a broadcast `add` bit-for-bit.
fn matmul_2d_dtype_bias(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    k: usize,
    n: usize,
    out_dtype: DType,
    bias: Option<&[f32]>,
) -> Tensor {
    matmul_2d_dtype_bias_act(a, b, m, k, n, out_dtype, bias, None)
}

fn matmul_2d_dtype_bias_act(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    k: usize,
    n: usize,
    out_dtype: DType,
    bias: Option<&[f32]>,
    act: Option<cpu::F32UnaryOp>,
) -> Tensor {
    if out_dtype == DType::F32
        && a.dtype() == DType::F32
        && b.dtype() == DType::F32
        && a.device() == Device::Cpu
        && b.device() == Device::Cpu
    {
        let afull = a.storage.as_f32_slice().expect("F32 storage");
        let bfull = b.storage.as_f32_slice().expect("F32 storage");
        let nonzero = m > 0 && k > 0 && n > 0;
        let a_contig = a.is_contiguous() && a.offset + m * k <= afull.len();
        let b_contig = b.is_contiguous() && b.offset + k * n <= bfull.len();
        // Degenerate transposed views of a dense row-major buffer: logical
        // `[rows, cols]` with strides `[1, rows]` (e.g. `swap_last_two` in the
        // matmul backward pass).  Only exact stride matches take these paths.
        let a_transposed = nonzero
            && !a_contig
            && a.strides == [1, m]
            && a.offset + (k - 1) * m + (m - 1) < afull.len();
        let b_transposed = nonzero
            && !b_contig
            && b.strides == [1, k]
            && b.offset + (n - 1) * k + (k - 1) < bfull.len();
        // Every F32 GEMM path below writes all m*n output elements (the packed
        // path only runs when n is a multiple of 16, so there is no column
        // tail).  Using uninitialised storage avoids a redundant zero-fill of
        // the output buffer on every matmul.
        let mut storage = Storage::F32(unsafe { AlignedVec::uninit(m * n) });
        {
            let out = storage.as_f32_slice_mut().expect("F32 output storage");
            let mut done = false;
            if b_contig {
                let bslice = &bfull[b.offset..b.offset + k * n];
                if let Some(packed) = get_packed_b(Arc::clone(&b.storage), bslice, k, n, false) {
                    if a_transposed {
                        match (bias, act) {
                            (Some(bv), Some(op)) => cpu::gemm_f32_a_transposed_packed_bias_act(
                                afull, a.offset, &packed, out, m, k, n, bv, op,
                            ),
                            (Some(bv), None) => cpu::gemm_f32_a_transposed_packed_bias(
                                afull, a.offset, &packed, out, m, k, n, bv,
                            ),
                            (None, None) => cpu::gemm_f32_a_transposed_packed(
                                afull, a.offset, &packed, out, m, k, n,
                            ),
                            (None, Some(_)) => {
                                unreachable!("fused activation epilogue requires a bias")
                            }
                        }
                    } else if a_contig {
                        gemm_packed_opt(
                            &afull[a.offset..a.offset + m * k],
                            &packed,
                            out,
                            m,
                            k,
                            n,
                            n,
                            bias,
                            act,
                        );
                    } else {
                        let ac = a.contiguous();
                        let av = ac.storage.as_f32_slice().expect("contiguous F32 storage");
                        let a_off = ac.offset;
                        gemm_packed_opt(
                            &av[a_off..a_off + m * k],
                            &packed,
                            out,
                            m,
                            k,
                            n,
                            n,
                            bias,
                            act,
                        );
                    }
                    done = true;
                }
            } else if b_transposed && a_contig && n % 16 == 0 {
                let bslice = &bfull[b.offset..b.offset + k * n];
                if let Some(packed) = get_packed_b(Arc::clone(&b.storage), bslice, k, n, true) {
                    gemm_packed_opt(
                        &afull[a.offset..a.offset + m * k],
                        &packed,
                        out,
                        m,
                        k,
                        n,
                        n,
                        bias,
                        act,
                    );
                    done = true;
                }
            }
            if !done {
                // Avoid cloning contiguous operands: `contiguous()` clones the
                // Tensor struct (including its shape/strides `Vec`s) even when
                // the data is already dense.
                if a_contig && b_contig {
                    gemm_dense_opt(
                        &afull[a.offset..a.offset + m * k],
                        &bfull[b.offset..b.offset + k * n],
                        out,
                        m,
                        k,
                        n,
                        bias,
                        act,
                    );
                } else if a_contig {
                    let bc = b.contiguous();
                    let bv = bc.storage.as_f32_slice().expect("contiguous F32 storage");
                    let b_off = bc.offset;
                    gemm_dense_opt(
                        &afull[a.offset..a.offset + m * k],
                        &bv[b_off..b_off + k * n],
                        out,
                        m,
                        k,
                        n,
                        bias,
                        act,
                    );
                } else if b_contig {
                    let ac = a.contiguous();
                    let av = ac.storage.as_f32_slice().expect("contiguous F32 storage");
                    let a_off = ac.offset;
                    gemm_dense_opt(
                        &av[a_off..a_off + m * k],
                        &bfull[b.offset..b.offset + k * n],
                        out,
                        m,
                        k,
                        n,
                        bias,
                        act,
                    );
                } else {
                    let ac = a.contiguous();
                    let av = ac.storage.as_f32_slice().expect("contiguous F32 storage");
                    let a_off = ac.offset;
                    let bc = b.contiguous();
                    let bv = bc.storage.as_f32_slice().expect("contiguous F32 storage");
                    let b_off = bc.offset;
                    gemm_dense_opt(
                        &av[a_off..a_off + m * k],
                        &bv[b_off..b_off + k * n],
                        out,
                        m,
                        k,
                        n,
                        bias,
                        act,
                    );
                }
            }
        }
        return Tensor::from_storage(storage, vec![m, n], vec![n, 1], 0, Device::Cpu);
    }
    if out_dtype == DType::F64 && a.dtype() == DType::F64 && b.dtype() == DType::F64 {
        debug_assert!(bias.is_none() && act.is_none());
        let ac = a.contiguous();
        let bc = b.contiguous();
        let av = ac.to_vec_f64();
        let bv = bc.to_vec_f64();
        let out = matmul_f64_2d(&av, &bv, m, k, n);
        let storage = Storage::F64(AlignedVec::from_slice(&out));
        return Tensor::from_storage(storage, vec![m, n], vec![n, 1], 0, Device::Cpu);
    }
    debug_assert!(bias.is_none() && act.is_none());
    matmul_generic_2d(a, b, m, k, n, out_dtype)
}

/// Finish the packed-X linear fast path: run the kernel into a fresh
/// uninitialised output buffer and wrap it with the broadcast batch shape.
fn linear_packed_x_out(
    packed_xt: &[f32],
    wslice: &[f32],
    x: &Tensor,
    bias: Option<&Tensor>,
    m: usize,
    k: usize,
    n: usize,
) -> Tensor {
    // SAFETY: `linear_f32_packed_xt*` writes every one of the m*n elements
    // before the storage is exposed.
    let mut storage = Storage::F32(unsafe { AlignedVec::uninit(m * n) });
    {
        let out = storage.as_f32_slice_mut().expect("F32 output storage");
        match bias {
            Some(b) => {
                let bslice = b.as_f32_slice().expect("contiguous F32 bias");
                cpu::linear_f32_packed_xt_bias(packed_xt, wslice, out, m, k, n, bslice);
            }
            None => cpu::linear_f32_packed_xt(packed_xt, wslice, out, m, k, n),
        }
    }
    let mut out_shape = x.shape[..x.ndim() - 1].to_vec();
    out_shape.push(n);
    let strides = contiguous_strides(&out_shape);
    Tensor::from_storage(storage, out_shape, strides, 0, Device::Cpu)
}

/// Finish the packed-B linear fast path.
fn linear_packed_b_out(
    xslice: &[f32],
    packed: &[f32],
    x: &Tensor,
    bias: Option<&Tensor>,
    m: usize,
    k: usize,
    n: usize,
) -> Tensor {
    // SAFETY: `gemm_f32_packed_panels*` writes every one of the m*n elements
    // before the storage is exposed.
    let mut storage = Storage::F32(unsafe { AlignedVec::uninit(m * n) });
    {
        let out = storage.as_f32_slice_mut().expect("F32 output storage");
        match bias {
            Some(b) => {
                let bslice = b.as_f32_slice().expect("contiguous F32 bias");
                cpu::gemm_f32_packed_panels_bias(xslice, packed, out, m, k, n, n, bslice);
            }
            None => cpu::gemm_f32_packed_panels(xslice, packed, out, m, k, n, n),
        }
    }
    let mut out_shape = x.shape[..x.ndim() - 1].to_vec();
    out_shape.push(n);
    let strides = contiguous_strides(&out_shape);
    Tensor::from_storage(storage, out_shape, strides, 0, Device::Cpu)
}

/// Fused affine/linear forward: `y = x @ weight^T + bias`, matching
/// `matmul(x, weight.transpose(-2, -1))` followed by adding a `[out]` bias.
///
/// `weight` has shape `[out, in]` and `x` has shape `[..., in]`.  On the
/// common CPU F32 path the weight is consumed directly as a transposed GEMM
/// operand through the packed-panel cache, bias addition is fused into the
/// GEMM epilogue, and the output buffer is allocated uninitialised.  All other
/// layouts and dtypes fall back to the generic matmul + add implementation so
/// numerical semantics stay identical.
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if weight.ndim() != 2 {
        return Err(TensorError::ShapeMismatch(format!(
            "linear weight must be 2-D, got shape {:?}",
            weight.shape
        )));
    }
    let out_f = weight.shape[0];
    let in_f = weight.shape[1];
    if x.ndim() == 0 {
        return Err(TensorError::ShapeMismatch(
            "linear input must have at least one dimension".to_string(),
        ));
    }
    if *x.shape.last().unwrap() != in_f {
        return Err(TensorError::ShapeMismatch(format!(
            "linear input last dimension {:?} does not match weight in_features {}",
            x.shape.last().unwrap(),
            in_f
        )));
    }
    if let Some(b) = bias {
        if b.ndim() != 1 || b.shape[0] != out_f {
            return Err(TensorError::ShapeMismatch(format!(
                "linear bias shape {:?} does not match out_features {}",
                b.shape, out_f
            )));
        }
    }
    if x.dtype() == DType::F32
        && weight.dtype() == DType::F32
        && bias.map_or(true, |b| b.dtype() == DType::F32)
        && x.device() == Device::Cpu
        && weight.device() == Device::Cpu
        && bias.map_or(true, |b| b.device() == Device::Cpu)
        && x.is_contiguous()
        && weight.is_contiguous()
        && bias.map_or(true, |b| b.is_contiguous())
        && x.numel() > 0
        && in_f > 0
        && out_f > 0
        && out_f % 16 == 0
    {
        let m = x.numel() / in_f;
        let k = in_f;
        let n = out_f;
        let xfull = x.storage.as_f32_slice().expect("F32 storage");
        let wfull = weight.storage.as_f32_slice().expect("F32 storage");
        let xslice = &xfull[x.offset..x.offset + m * k];
        let wslice = &wfull[weight.offset..weight.offset + k * n];
        // Cache-augmented dispatch.  The packed-X layout is cached by storage
        // identity and invalidated by the same mutation hooks as packed B.
        // A cached activation transpose pays off when the same batch is fed
        // repeatedly while weights change in place every step (training
        // loops); a cached weight transpose pays off when one weight is
        // applied to fresh inputs every call (inference).  Probe both caches
        // without packing, then on a cold pair warm both entries once so the
        // next call reveals which operand is actually being reused.
        let x_cacheable = m >= 16 && m % 16 == 0 && k >= 4;
        if x_cacheable {
            if let Some(packed_xt) = lookup_packed_b(xslice, k, m, true) {
                return Ok(linear_packed_x_out(
                    packed_xt.as_slice(),
                    wslice,
                    x,
                    bias,
                    m,
                    k,
                    n,
                ));
            }
        }
        if let Some(packed) = lookup_packed_b(wslice, k, n, true) {
            return Ok(linear_packed_b_out(
                xslice,
                packed.as_slice(),
                x,
                bias,
                m,
                k,
                n,
            ));
        }
        if x_cacheable {
            // Cold activations and weights: populate both caches.  If the
            // activation is too small to cache, the weight path below handles
            // it.
            let _ = get_packed_b(Arc::clone(&weight.storage), wslice, k, n, true);
            if let Some(packed_xt) = get_packed_b(Arc::clone(&x.storage), xslice, k, m, true) {
                return Ok(linear_packed_x_out(
                    packed_xt.as_slice(),
                    wslice,
                    x,
                    bias,
                    m,
                    k,
                    n,
                ));
            }
        }
        if let Some(packed) = get_packed_b(Arc::clone(&weight.storage), wslice, k, n, true) {
            return Ok(linear_packed_b_out(
                xslice,
                packed.as_slice(),
                x,
                bias,
                m,
                k,
                n,
            ));
        }
    }
    let wt = weight.transpose(0, 1)?;
    let y = matmul(x, &wt)?;
    match bias {
        Some(b) => add(&y, b),
        None => Ok(y),
    }
}

/// Fused matrix multiply with a broadcast bias epilogue:
/// `matmul_bias(a, b, bias) == add(matmul(a, b), bias)` bit-for-bit.
///
/// The fast path handles CPU F32 2-D x 2-D products with a contiguous
/// per-column bias of shape `[n]` or `[1, n]`: the bias is added in f32
/// inside the GEMM microkernels after the full k reduction, which is
/// arithmetically identical to a separate broadcast add but avoids a second
/// pass over the output.  Every other dtype, rank, layout or bias shape
/// (scalars, `[m, 1]`, `[m, n]`, `[1, 1]`, ...) falls back to the exact
/// unfused `matmul` + `add` composition, preserving its errors and rounding.
pub fn matmul_bias(a: &Tensor, b: &Tensor, bias: &Tensor) -> Result<Tensor> {
    if a.ndim() == 2
        && b.ndim() == 2
        && a.dtype() == DType::F32
        && b.dtype() == DType::F32
        && bias.dtype() == DType::F32
        && a.device() == Device::Cpu
        && b.device() == Device::Cpu
        && bias.device() == Device::Cpu
    {
        let m = a.shape[0];
        let k = a.shape[1];
        let n = b.shape[1];
        let per_column = (bias.ndim() == 1 && bias.shape[0] == n)
            || (bias.ndim() == 2 && bias.shape[0] == 1 && bias.shape[1] == n);
        if b.shape[0] == k && per_column {
            if let Some(bs) = bias.as_f32_slice() {
                return Ok(matmul_2d_dtype_bias(a, b, m, k, n, DType::F32, Some(bs)));
            }
        }
    }
    let y = matmul(a, b)?;
    add(&y, bias)
}

/// Apply a standalone elementwise activation tensor op, matching the exact
/// unfused kernel (including dtype promotion and layout handling) bit-for-bit.
fn apply_activation(a: &Tensor, act: cpu::F32UnaryOp) -> Result<Tensor> {
    use crate::nn_ops;
    match act {
        cpu::F32UnaryOp::Neg => neg(a),
        cpu::F32UnaryOp::Abs => abs(a),
        cpu::F32UnaryOp::Sqrt => sqrt(a),
        cpu::F32UnaryOp::Exp => nn_ops::exp(a),
        cpu::F32UnaryOp::Log => nn_ops::log(a),
        cpu::F32UnaryOp::Tanh => nn_ops::tanh(a),
        cpu::F32UnaryOp::Sigmoid => nn_ops::sigmoid(a),
        cpu::F32UnaryOp::Relu => nn_ops::relu(a),
        cpu::F32UnaryOp::Gelu => nn_ops::gelu(a, false),
        cpu::F32UnaryOp::Silu => nn_ops::silu(a),
    }
}

/// Fused matrix multiply with broadcast bias and activation epilogue:
/// `matmul_bias_act(a, b, bias, act) == act(matmul_bias(a, b, bias))`
/// bit-for-bit.
///
/// The fast path handles CPU F32 2-D x 2-D products with a contiguous
/// per-column bias of shape `[n]` or `[1, n]`: the bias add and activation
/// both execute inside the GEMM microkernel epilogue after the full k
/// reduction.  Every other dtype, rank, layout or bias shape falls back to
/// the exact unfused `matmul_bias` followed by the matching standalone
/// activation op, preserving errors, promotion and NaN semantics.
pub fn matmul_bias_act(
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    act: cpu::F32UnaryOp,
) -> Result<Tensor> {
    if a.ndim() == 2
        && b.ndim() == 2
        && a.dtype() == DType::F32
        && b.dtype() == DType::F32
        && bias.dtype() == DType::F32
        && a.device() == Device::Cpu
        && b.device() == Device::Cpu
        && bias.device() == Device::Cpu
    {
        let m = a.shape[0];
        let k = a.shape[1];
        let n = b.shape[1];
        let per_column = (bias.ndim() == 1 && bias.shape[0] == n)
            || (bias.ndim() == 2 && bias.shape[0] == 1 && bias.shape[1] == n);
        if b.shape[0] == k && per_column {
            if let Some(bs) = bias.as_f32_slice() {
                return Ok(matmul_2d_dtype_bias_act(
                    a,
                    b,
                    m,
                    k,
                    n,
                    DType::F32,
                    Some(bs),
                    Some(act),
                ));
            }
        }
    }
    let y = matmul_bias(a, b, bias)?;
    apply_activation(&y, act)
}

/// General matrix multiplication following NumPy semantics:
/// 1-D x 1-D -> scalar, 1-D x 2-D / 2-D x 1-D promote the missing dimension,
/// and higher ranks multiply batches with broadcasting.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(TensorError::ShapeMismatch(
            "matmul requires at least 1-D operands; use '*' for scalars".to_string(),
        ));
    }
    let out_dtype = if a.dtype().is_float() || b.dtype().is_float() {
        promote_dtype(a.dtype(), b.dtype())
    } else {
        promote_dtype(a.dtype(), b.dtype())
    };
    let out_dtype = if out_dtype == DType::Bool {
        DType::I64
    } else {
        out_dtype
    };

    // Common dense 2-D x 2-D case: skip Tensor struct cloning, 1-D promotion
    // bookkeeping and final shape rewriting entirely.
    if a.ndim() == 2 && b.ndim() == 2 {
        let m = a.shape[0];
        let k = a.shape[1];
        let kb = b.shape[0];
        let n = b.shape[1];
        if k != kb {
            return Err(TensorError::ShapeMismatch(format!(
                "matmul dimension mismatch: {:?} and {:?} (inner dimensions {} and {})",
                a.shape, b.shape, k, kb
            )));
        }
        return Ok(matmul_2d_dtype(a, b, m, k, n, out_dtype));
    }

    // Promote 1-D operands to matrices and remember to squeeze the added axis.
    let mut a2 = a.clone();
    let mut b2 = b.clone();
    let mut a_was_1d = false;
    let mut b_was_1d = false;
    if a2.ndim() == 1 {
        a2 = Tensor {
            storage: Arc::clone(&a2.storage),
            shape: vec![1, a2.shape[0]],
            strides: vec![a2.shape[0], 1],
            offset: a2.offset,
            device: a2.device,
        };
        a_was_1d = true;
    }
    if b2.ndim() == 1 {
        b2 = Tensor {
            storage: Arc::clone(&b2.storage),
            shape: vec![b2.shape[0], 1],
            strides: vec![1, 1],
            offset: b2.offset,
            device: b2.device,
        };
        b_was_1d = true;
    }
    let a_nd = a2.ndim();
    let b_nd = b2.ndim();
    let m = a2.shape[a_nd - 2];
    let k = a2.shape[a_nd - 1];
    let kb = b2.shape[b_nd - 2];
    let n = b2.shape[b_nd - 1];
    if k != kb {
        return Err(TensorError::ShapeMismatch(format!(
            "matmul dimension mismatch: {:?} and {:?} (inner dimensions {} and {})",
            a.shape, b.shape, k, kb
        )));
    }
    let a_batch = &a2.shape[..a_nd - 2];
    let b_batch = &b2.shape[..b_nd - 2];
    let out_batch = broadcast_shape(a_batch, b_batch)?;
    let batch_n: usize = out_batch.iter().product();
    let mut out_shape = out_batch.clone();
    out_shape.push(if a_was_1d { 1 } else { m });
    out_shape.push(if b_was_1d { 1 } else { n });
    let batch_dims = out_batch.len();
    let out_total: usize = out_shape.iter().product();
    if batch_dims == 0 {
        let res = matmul_2d_dtype(&a2, &b2, m, k, n, out_dtype);
        let mut res = res;
        let final_shape = match (a_was_1d, b_was_1d) {
            (true, true) => vec![],
            (true, false) => vec![n],
            (false, true) => vec![m],
            (false, false) => vec![m, n],
        };
        res.shape = final_shape.clone();
        res.strides = contiguous_strides(&final_shape);
        return Ok(res);
    }

    // Make operands contiguous so batch strides are the prefix strides of the
    // packed layout; this also gives a single code path for transposed views.
    let a2 = a2.contiguous();
    let b2 = b2.contiguous();
    if out_dtype == DType::F32 && a2.dtype() == DType::F32 && b2.dtype() == DType::F32 {
        let am = a2.storage.as_f32_slice().expect("contiguous F32 storage");
        let bm = b2.storage.as_f32_slice().expect("contiguous F32 storage");
        let a_bstrides = if a_batch.is_empty() {
            vec![0usize; batch_dims]
        } else {
            broadcast_batch_strides(a_batch, &a2.strides[..a_batch.len()], &out_batch)?
        };
        let b_bstrides = if b_batch.is_empty() {
            vec![0usize; batch_dims]
        } else {
            broadcast_batch_strides(b_batch, &b2.strides[..b_batch.len()], &out_batch)?
        };
        let mut cstore = Storage::F32(AlignedVec::zeros(out_total));
        {
            let cm = cstore.as_f32_slice_mut().expect("F32 output storage");
            let mut a_offs = Vec::with_capacity(batch_n);
            let mut b_offs = Vec::with_capacity(batch_n);
            let mut out_idx = vec![0usize; batch_dims];
            for _flat_b in 0..batch_n {
                let mut a_off = a2.offset;
                let mut b_off = b2.offset;
                for d in 0..batch_dims {
                    a_off += out_idx[d] * a_bstrides[d];
                    b_off += out_idx[d] * b_bstrides[d];
                }
                if a_off + m * k > am.len() || b_off + k * n > bm.len() {
                    return Err(TensorError::ShapeMismatch(
                        "internal batched matmul offset out of range".to_string(),
                    ));
                }
                a_offs.push(a_off);
                b_offs.push(b_off);
                for d in (0..batch_dims).rev() {
                    out_idx[d] += 1;
                    if out_idx[d] < out_batch[d] {
                        break;
                    }
                    out_idx[d] = 0;
                }
            }
            cpu::gemm_f32_batched(am, bm, cm, &a_offs, &b_offs, m, k, n);
        }
        let mut final_shape = out_batch.clone();
        if !a_was_1d {
            final_shape.push(m);
        }
        if !b_was_1d {
            final_shape.push(n);
        }
        let strides = contiguous_strides(&final_shape);
        return Ok(Tensor::from_storage(
            cstore,
            final_shape,
            strides,
            0,
            Device::Cpu,
        ));
    }
    let mut storage = Storage::zeros(out_dtype, out_total);
    let a_bstrides = if a_batch.is_empty() {
        vec![0usize; batch_dims]
    } else {
        broadcast_batch_strides(a_batch, &a2.strides[..a_batch.len()], &out_batch)?
    };
    let b_bstrides = if b_batch.is_empty() {
        vec![0usize; batch_dims]
    } else {
        broadcast_batch_strides(b_batch, &b2.strides[..b_batch.len()], &out_batch)?
    };
    let out_mat = m * n;
    let mut out_idx = vec![0usize; batch_dims];
    for flat_b in 0..batch_n {
        let mut a_off = 0usize;
        let mut b_off = 0usize;
        for d in 0..batch_dims {
            a_off += out_idx[d] * a_bstrides[d];
            b_off += out_idx[d] * b_bstrides[d];
        }
        // Each batch matrix is contiguous (batch stride is m*k / k*n, or 0
        // for broadcast batch dimensions).
        let am = &a2.storage;
        let bm = &b2.storage;
        let mut am_f = vec![0.0f64; m * k];
        let mut bm_f = vec![0.0f64; k * n];
        if a_off + m * k > am.len() || b_off + k * n > bm.len() {
            // Broadcast batch dims legitimately index zero offsets; any other
            // out-of-range offset indicates a malformed view.
            return Err(TensorError::ShapeMismatch(
                "internal batched matmul offset out of range".to_string(),
            ));
        }
        for idx in 0..m * k {
            am_f[idx] = am.get_f64(a_off + idx);
        }
        for idx in 0..k * n {
            bm_f[idx] = bm.get_f64(b_off + idx);
        }
        let ct = matmul_f64_2d(&am_f, &bm_f, m, k, n);
        let out_base = flat_b * out_mat;
        let use_int = !out_dtype.is_float();
        for i in 0..m {
            for j in 0..n {
                if use_int {
                    storage.set_i64(out_base + i * n + j, ct[i * n + j] as i64);
                } else {
                    storage.set_f64(out_base + i * n + j, ct[i * n + j]);
                }
            }
        }
        for d in (0..batch_dims).rev() {
            out_idx[d] += 1;
            if out_idx[d] < out_batch[d] {
                break;
            }
            out_idx[d] = 0;
        }
    }
    // Squeeze promoted dimensions.
    let mut final_shape = out_batch.clone();
    if !a_was_1d {
        final_shape.push(m);
    }
    if !b_was_1d {
        final_shape.push(n);
    }
    if a_was_1d && b_was_1d {
        // handled in batch_dims == 0 branch, but keep consistent if reached
    }
    Ok(Tensor {
        storage: Arc::new(storage),
        shape: final_shape.clone(),
        strides: contiguous_strides(&final_shape),
        offset: 0,
        device: Device::Cpu,
    })
}

fn broadcast_batch_strides(
    operand: &[usize],
    operand_strides: &[usize],
    out: &[usize],
) -> Result<Vec<usize>> {
    let lead = out.len() - operand.len();
    let mut out_strides = vec![0usize; out.len()];
    for d in 0..operand.len() {
        let od = lead + d;
        if operand[d] == out[od] {
            out_strides[od] = operand_strides[d];
        } else if operand[d] == 1 {
            // A size-1 batch dimension can be broadcast; it sits at a fixed
            // offset within the operand, so its output stride is zero.
            out_strides[od] = 0;
        } else {
            return Err(TensorError::ShapeMismatch(format!(
                "batch dimensions {:?} and {:?} are not broadcastable",
                operand, out
            )));
        }
    }
    Ok(out_strides)
}

/// 1-D dot product.  The result is a scalar tensor with promoted dtype.
pub fn dot(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.ndim() != 1 || b.ndim() != 1 {
        return Err(TensorError::ShapeMismatch(format!(
            "dot expects two 1-D tensors, got {:?} and {:?}",
            a.shape, b.shape
        )));
    }
    if a.shape[0] != b.shape[0] {
        return Err(TensorError::ShapeMismatch(format!(
            "dot length mismatch: {} vs {}",
            a.shape[0], b.shape[0]
        )));
    }
    let mut r = matmul(&a.unsqueeze(0)?, &b.unsqueeze(1)?)?;
    r = r.reshape(&[])?;
    Ok(r)
}

/// Sum of all elements as a scalar tensor.  Float dtypes preserve their type;
/// integer/bool inputs produce int64.
pub fn sum_all(a: &Tensor) -> Result<Tensor> {
    let src = a.compact_cow();
    let out_dtype = if a.dtype().is_float() {
        a.dtype()
    } else {
        DType::I64
    };
    let mut out = Tensor::zeros(&[], out_dtype);
    if out_dtype.is_float() {
        let n = src.numel();
        let mut acc = 0.0f64;
        if let Some(v) = src.storage.as_f32_slice() {
            for &x in &v[..n] {
                acc += x as f64;
            }
        } else if let Some(v) = src.storage.as_f64_slice() {
            for &x in &v[..n] {
                acc += x;
            }
        } else {
            for i in 0..n {
                acc += src.storage.get_f64(i);
            }
        }
        out.storage_mut().set_f64(0, acc);
    } else {
        let mut acc: i64 = 0;
        for i in 0..src.numel() {
            acc = acc.wrapping_add(src.storage.get_i64(i));
        }
        out.storage_mut().set_i64(0, acc);
    }
    Ok(out)
}

pub fn mean_all(a: &Tensor) -> Result<Tensor> {
    let n = a.numel();
    let sum = sum_all(a)?;
    if n == 0 {
        return Ok(Tensor::scalar(f64::NAN, DType::F64));
    }
    let out_dtype = if a.dtype().is_float() {
        a.dtype()
    } else {
        DType::F64
    };
    let value = sum.item_f64()? / n as f64;
    Ok(Tensor::scalar(value, out_dtype))
}

fn normalize_axis(axis: usize, ndim: usize) -> Result<usize> {
    if axis >= ndim {
        Err(TensorError::InvalidArgument(format!(
            "axis {} out of range for rank {}",
            axis, ndim
        )))
    } else {
        Ok(axis)
    }
}

fn reduction_shape(shape: &[usize], axis: usize, keepdim: bool) -> Vec<usize> {
    let mut out = Vec::with_capacity(shape.len());
    for (d, &s) in shape.iter().enumerate() {
        if d == axis {
            if keepdim {
                out.push(1);
            }
        } else {
            out.push(s);
        }
    }
    out
}

/// AVX1 helper for a reduction across `axis_len` contiguous rows of
/// `inner` columns: lanes are independent output columns, so each lane adds
/// rows in the same order as the scalar f64 accumulator and produces
/// bit-identical results.  Groups of four columns use 256-bit f64 adds; the
/// final `<4` columns run the scalar tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn reduce_inner_columns_f32_avx(
    vals: *const f32,
    outv: *mut f32,
    axis_len: usize,
    inner: usize,
) {
    use std::arch::x86_64::*;
    let mut i0 = 0usize;
    while i0 + 4 <= inner {
        let mut acc = _mm256_setzero_pd();
        let mut p = 0usize;
        while p < axis_len {
            let x = _mm_loadu_ps(vals.add(p * inner + i0));
            let xd = _mm256_cvtps_pd(x);
            acc = _mm256_add_pd(acc, xd);
            p += 1;
        }
        let y = _mm256_cvtpd_ps(acc);
        _mm_storeu_ps(outv.add(i0), y);
        i0 += 4;
    }
    while i0 < inner {
        let mut acc = 0.0f64;
        let mut p = 0usize;
        while p < axis_len {
            acc += *vals.add(p * inner + i0) as f64;
            p += 1;
        }
        *outv.add(i0) = acc as f32;
        i0 += 1;
    }
}

/// Reduce a dense logical-order F32 buffer along one axis into `outv`,
/// accumulating each output element in f64 in axis order (matching the
/// generic typed loop's rounding).
fn reduce_axis_f32(vals: &[f32], outv: &mut [f32], axis_len: usize, outer: usize, inner: usize) {
    if inner == 1 {
        for (o, slot) in outv.iter_mut().enumerate().take(outer) {
            let base = o * axis_len;
            let mut acc = 0.0f64;
            for p in 0..axis_len {
                acc += vals[base + p] as f64;
            }
            *slot = acc as f32;
        }
    } else if outer == 1 {
        #[cfg(target_arch = "x86_64")]
        if inner >= 4 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; `vals` has axis_len*inner elements and
            // `outv` has inner elements, both live for the synchronous call.
            unsafe {
                reduce_inner_columns_f32_avx(vals.as_ptr(), outv.as_mut_ptr(), axis_len, inner);
            }
            return;
        }
        if inner <= 128 {
            let mut accs = [0.0f64; 128];
            let acc = &mut accs[..inner];
            for p in 0..axis_len {
                let base = p * inner;
                for i in 0..inner {
                    acc[i] += vals[base + i] as f64;
                }
            }
            for i in 0..inner {
                outv[i] = acc[i] as f32;
            }
        } else {
            let mut accs = vec![0.0f64; inner];
            for p in 0..axis_len {
                let base = p * inner;
                for i in 0..inner {
                    accs[i] += vals[base + i] as f64;
                }
            }
            for i in 0..inner {
                outv[i] = accs[i] as f32;
            }
        }
    } else {
        #[cfg(target_arch = "x86_64")]
        if inner >= 4 && is_x86_feature_detected!("avx") {
            for o in 0..outer {
                // SAFETY: each outer slice spans axis_len*inner contiguous
                // values and writes its own distinct `inner` outputs.
                unsafe {
                    reduce_inner_columns_f32_avx(
                        vals.as_ptr().add(o * axis_len * inner),
                        outv.as_mut_ptr().add(o * inner),
                        axis_len,
                        inner,
                    );
                }
            }
            return;
        }
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f64;
                for p in 0..axis_len {
                    let idx = (o * axis_len + p) * inner + i;
                    acc += vals[idx] as f64;
                }
                outv[o * inner + i] = acc as f32;
            }
        }
    }
}

/// Sum along one axis.
pub fn sum_axis(a: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    let axis = normalize_axis(axis, a.ndim())?;
    let out_shape = reduction_shape(&a.shape, axis, keepdim);
    let out_dtype = if a.dtype().is_float() {
        a.dtype()
    } else {
        DType::I64
    };
    let out_n: usize = out_shape.iter().product();
    // Dense CPU F32 fast path: borrow the logical-order slice directly (no
    // Tensor clone when the input is already contiguous) and write the result
    // straight into its final aligned buffer.
    if out_dtype == DType::F32 && a.device() == Device::Cpu {
        let axis_len = a.shape()[axis];
        let outer: usize = a.shape()[..axis].iter().product();
        let inner: usize = a.shape()[axis + 1..].iter().product();
        let owned;
        let vals: &[f32] = match a.as_f32_slice() {
            Some(s) => s,
            None => {
                owned = a.contiguous();
                match owned.as_f32_slice() {
                    Some(s) => s,
                    None => &[],
                }
            }
        };
        if vals.len() == a.numel() {
            // SAFETY: `reduce_axis_f32` writes all `out_n` output elements.
            let mut buf = unsafe { AlignedVec::<f32>::uninit(out_n) };
            reduce_axis_f32(vals, buf.as_mut_slice(), axis_len, outer, inner);
            let storage = Storage::F32(buf);
            return Ok(Tensor {
                storage: Arc::new(storage),
                shape: out_shape.clone(),
                strides: contiguous_strides(&out_shape),
                offset: 0,
                device: Device::Cpu,
            });
        }
    }
    let src = a.contiguous();
    let axis_len = src.shape[axis];
    let outer: usize = src.shape[..axis].iter().product();
    let inner: usize = src.shape[axis + 1..].iter().product();
    // Typed f32/f64 reductions avoid per-element Storage dispatch while
    // retaining the f64 accumulation order and rounding of the generic loop.
    if out_dtype.is_float() {
        if let Some(vals) = src.storage.as_f32_slice() {
            let vals = &vals[..src.numel()];
            let mut outv = vec![0.0f32; out_n];
            if inner == 1 {
                for o in 0..outer {
                    let base = o * axis_len;
                    let mut acc = 0.0f64;
                    for p in 0..axis_len {
                        acc += vals[base + p] as f64;
                    }
                    outv[o] = acc as f32;
                }
            } else if outer == 1 {
                let mut accs = vec![0.0f64; inner];
                for p in 0..axis_len {
                    let base = p * inner;
                    for i in 0..inner {
                        accs[i] += vals[base + i] as f64;
                    }
                }
                for i in 0..inner {
                    outv[i] = accs[i] as f32;
                }
            } else {
                for o in 0..outer {
                    for i in 0..inner {
                        let mut acc = 0.0f64;
                        for p in 0..axis_len {
                            let idx = (o * axis_len + p) * inner + i;
                            acc += vals[idx] as f64;
                        }
                        outv[o * inner + i] = acc as f32;
                    }
                }
            }
            let storage = Storage::F32(AlignedVec::from_slice(&outv));
            return Ok(Tensor {
                storage: Arc::new(storage),
                shape: out_shape.clone(),
                strides: contiguous_strides(&out_shape),
                offset: 0,
                device: Device::Cpu,
            });
        }
        if let Some(vals) = src.storage.as_f64_slice() {
            let vals = &vals[..src.numel()];
            let mut outv = vec![0.0f64; out_n];
            if inner == 1 {
                for o in 0..outer {
                    let base = o * axis_len;
                    let mut acc = 0.0f64;
                    for p in 0..axis_len {
                        acc += vals[base + p];
                    }
                    outv[o] = acc;
                }
            } else if outer == 1 {
                let mut accs = vec![0.0f64; inner];
                for p in 0..axis_len {
                    let base = p * inner;
                    for i in 0..inner {
                        accs[i] += vals[base + i];
                    }
                }
                for i in 0..inner {
                    outv[i] = accs[i];
                }
            } else {
                for o in 0..outer {
                    for i in 0..inner {
                        let mut acc = 0.0f64;
                        for p in 0..axis_len {
                            let idx = (o * axis_len + p) * inner + i;
                            acc += vals[idx];
                        }
                        outv[o * inner + i] = acc;
                    }
                }
            }
            let storage = Storage::F64(AlignedVec::from_slice(&outv));
            return Ok(Tensor {
                storage: Arc::new(storage),
                shape: out_shape.clone(),
                strides: contiguous_strides(&out_shape),
                offset: 0,
                device: Device::Cpu,
            });
        }
    }
    let mut storage = Storage::zeros(out_dtype, out_n);
    for o in 0..outer {
        for i in 0..inner {
            if out_dtype.is_float() {
                let mut acc = 0.0f64;
                for p in 0..axis_len {
                    let idx = (o * axis_len + p) * inner + i;
                    acc += src.storage.get_f64(idx);
                }
                storage.set_f64(o * inner + i, acc);
            } else {
                let mut acc: i64 = 0;
                for p in 0..axis_len {
                    let idx = (o * axis_len + p) * inner + i;
                    acc = acc.wrapping_add(src.storage.get_i64(idx));
                }
                storage.set_i64(o * inner + i, acc);
            }
        }
    }
    Ok(Tensor {
        storage: Arc::new(storage),
        shape: out_shape.clone(),
        strides: contiguous_strides(&out_shape),
        offset: 0,
        device: Device::Cpu,
    })
}

pub fn mean_axis(a: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    let axis = normalize_axis(axis, a.ndim())?;
    let out_shape = reduction_shape(&a.shape, axis, keepdim);
    let axis_len = a.shape[axis];
    let sums = sum_axis(a, axis, keepdim)?;
    let out_dtype = if a.dtype().is_float() {
        a.dtype()
    } else {
        DType::F64
    };
    let mut out = Tensor::zeros(&out_shape, out_dtype);
    for i in 0..sums.numel() {
        let v = if axis_len == 0 {
            f64::NAN
        } else {
            sums.storage.get_f64(i) / axis_len as f64
        };
        out.storage_mut().set_f64(i, v);
    }
    Ok(out)
}

/// Max/min along one axis (propagating NaN like NumPy: first NaN wins).
pub fn reduce_axis_extreme(a: &Tensor, axis: usize, keepdim: bool, is_max: bool) -> Result<Tensor> {
    let axis = normalize_axis(axis, a.ndim())?;
    let out_shape = reduction_shape(&a.shape, axis, keepdim);
    let out_n: usize = out_shape.iter().product();
    let src = a.contiguous();
    let axis_len = src.shape[axis];
    if axis_len == 0 {
        return Err(TensorError::InvalidArgument(
            "zero-size array has no identity for maximum/minimum".to_string(),
        ));
    }
    let mut storage = Storage::zeros(src.dtype(), out_n);
    let outer: usize = src.shape[..axis].iter().product();
    let inner: usize = src.shape[axis + 1..].iter().product();
    let integer = !src.dtype().is_float();
    for o in 0..outer {
        for i in 0..inner {
            if integer {
                let mut best = src.storage.get_i64(o * axis_len * inner + i);
                for p in 1..axis_len {
                    let v = src.storage.get_i64((o * axis_len + p) * inner + i);
                    best = if is_max { best.max(v) } else { best.min(v) };
                }
                storage.set_i64(o * inner + i, best);
            } else {
                let mut best = src.storage.get_f64(o * axis_len * inner + i);
                for p in 1..axis_len {
                    let v = src.storage.get_f64((o * axis_len + p) * inner + i);
                    if v.is_nan() {
                        best = v;
                    } else if best.is_nan() {
                        // keep NaN
                    } else if is_max {
                        if v > best {
                            best = v;
                        }
                    } else if v < best {
                        best = v;
                    }
                }
                storage.set_f64(o * inner + i, best);
            }
        }
    }
    Ok(Tensor {
        storage: Arc::new(storage),
        shape: out_shape.clone(),
        strides: contiguous_strides(&out_shape),
        offset: 0,
        device: Device::Cpu,
    })
}

pub fn max_axis(a: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    reduce_axis_extreme(a, axis, keepdim, true)
}

pub fn min_axis(a: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    reduce_axis_extreme(a, axis, keepdim, false)
}

pub fn max_all(a: &Tensor) -> Result<f64> {
    if a.numel() == 0 {
        return Err(TensorError::InvalidArgument(
            "max of empty tensor".to_string(),
        ));
    }
    let src = a.compact_cow();
    let mut best = src.storage.get_f64(0);
    for i in 1..src.numel() {
        let v = src.storage.get_f64(i);
        if v.is_nan() {
            best = v;
        } else if !best.is_nan() && v > best {
            best = v;
        }
    }
    Ok(best)
}

pub fn min_all(a: &Tensor) -> Result<f64> {
    if a.numel() == 0 {
        return Err(TensorError::InvalidArgument(
            "min of empty tensor".to_string(),
        ));
    }
    let src = a.compact_cow();
    let mut best = src.storage.get_f64(0);
    for i in 1..src.numel() {
        let v = src.storage.get_f64(i);
        if v.is_nan() {
            best = v;
        } else if !best.is_nan() && v < best {
            best = v;
        }
    }
    Ok(best)
}

/// Index of the maximum along `axis` (or over the flattened tensor when
/// `axis` is `None`), returned as int64.
pub fn argmax(a: &Tensor, axis: Option<usize>) -> Result<Tensor> {
    let src = a.contiguous();
    match axis {
        None => {
            if src.numel() == 0 {
                return Err(TensorError::InvalidArgument(
                    "argmax of empty tensor".to_string(),
                ));
            }
            let mut best_i = 0usize;
            let mut best = src.storage.get_f64(0);
            for i in 1..src.numel() {
                let v = src.storage.get_f64(i);
                if v > best || (best.is_nan() && false) {
                    best = v;
                    best_i = i;
                }
            }
            Ok(Tensor::scalar(best_i as f64, DType::I64))
        }
        Some(axis) => {
            let axis = normalize_axis(axis, src.ndim())?;
            let axis_len = src.shape[axis];
            if axis_len == 0 {
                return Err(TensorError::InvalidArgument(
                    "argmax over empty axis".to_string(),
                ));
            }
            let out_shape = reduction_shape(&src.shape, axis, false);
            let mut out = Tensor::zeros(&out_shape, DType::I64);
            let outer: usize = src.shape[..axis].iter().product();
            let inner: usize = src.shape[axis + 1..].iter().product();
            for o in 0..outer {
                for i in 0..inner {
                    let mut best_p = 0usize;
                    let mut best = src.storage.get_f64(o * axis_len * inner + i);
                    for p in 1..axis_len {
                        let v = src.storage.get_f64((o * axis_len + p) * inner + i);
                        if v > best {
                            best = v;
                            best_p = p;
                        }
                    }
                    out.storage_mut().set_i64(o * inner + i, best_p as i64);
                }
            }
            Ok(out)
        }
    }
}

/// Clip values to [min, max].
pub fn clamp(a: &Tensor, min: f64, max: f64) -> Result<Tensor> {
    unary_map(a, |x| x.max(min).min(max))
}

// ---------------------------------------------------------------------------
// Random number generation (deterministic SplitMix64 + Box-Muller)
// ---------------------------------------------------------------------------

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng {
            state: seed.wrapping_add(0x9e3779b97f4a7c15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn normal(&mut self) -> f64 {
        // Box-Muller with a cached second sample would need extra state; draw
        // two uniforms each call, deterministic and simple.
        let mut u1 = self.next_f64();
        if u1 < 1e-300 {
            u1 = 1e-300;
        }
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Deterministic normal tensor (float32 by default in callers).
pub fn randn(shape: &[usize], dtype: DType, seed: u64) -> Result<Tensor> {
    if !dtype.is_float() {
        return Err(TensorError::InvalidArgument(
            "randn requires a floating-point dtype".to_string(),
        ));
    }
    let n: usize = shape.iter().product();
    let mut rng = Rng::new(seed);
    let mut storage = Storage::zeros(dtype, n);
    for i in 0..n {
        storage.set_f64(i, rng.normal());
    }
    Ok(Tensor::from_storage(
        storage,
        shape.to_vec(),
        contiguous_strides(shape),
        0,
        Device::Cpu,
    ))
}

/// Deterministic uniform tensor in [0, 1).
pub fn rand(shape: &[usize], dtype: DType, seed: u64) -> Result<Tensor> {
    if !dtype.is_float() {
        return Err(TensorError::InvalidArgument(
            "rand requires a floating-point dtype".to_string(),
        ));
    }
    let n: usize = shape.iter().product();
    let mut rng = Rng::new(seed);
    let mut storage = Storage::zeros(dtype, n);
    for i in 0..n {
        storage.set_f64(i, rng.next_f64());
    }
    Ok(Tensor::from_storage(
        storage,
        shape.to_vec(),
        contiguous_strides(shape),
        0,
        Device::Cpu,
    ))
}

/// Sequentially generated arange with float or integer dtype.
pub fn arange(start: f64, end: f64, step: f64, dtype: DType) -> Result<Tensor> {
    if step == 0.0 || step.is_nan() {
        return Err(TensorError::InvalidArgument(
            "arange step must be non-zero".to_string(),
        ));
    }
    let mut vals = Vec::new();
    let mut x = start;
    let n = (((end - start) / step).ceil()).max(0.0) as usize;
    for _ in 0..n {
        if (step > 0.0 && x >= end) || (step < 0.0 && x <= end) {
            break;
        }
        vals.push(x);
        x += step;
    }
    Tensor::from_slice_with_dtype(&[vals.len()], &vals, dtype)
}

/// Identity matrix.
pub fn eye(n: usize, m: Option<usize>, dtype: DType) -> Tensor {
    let cols = m.unwrap_or(n);
    let mut t = Tensor::zeros(&[n, cols], dtype);
    for i in 0..n.min(cols) {
        let _ = t.set_f64(&[i, i], 1.0);
    }
    t
}

#[cfg(test)]
mod cache_policy_tests {
    use super::*;

    fn tensor(shape: &[usize], seed: u32) -> Tensor {
        let n: usize = shape.iter().product();
        let mut values = Vec::with_capacity(n);
        let mut s = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        for _ in 0..n {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = ((s >> 8) as f32) / ((1u32 << 24) as f32);
            values.push(unit * 2.0 - 1.0);
        }
        Tensor::from_slice_f32(shape, &values).unwrap()
    }

    fn naive_linear(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Vec<f32> {
        let (m, k) = (x.shape[0], x.shape[1]);
        let n = w.shape[0];
        let xs = x.as_f32_slice().unwrap();
        let ws = w.as_f32_slice().unwrap();
        let bs = bias.map(|b| b.as_f32_slice().unwrap());
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc = acc + xs[i * k + p] * ws[j * k + p];
                }
                if let Some(bv) = bs {
                    acc = acc + bv[j];
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    fn has_packed(t: &Tensor, k: usize, n: usize, transposed: bool) -> bool {
        let s = t.as_f32_slice().unwrap();
        lookup_packed_b(s, k, n, transposed).is_some()
    }

    #[test]
    fn linear_cache_policy_reuses_activation_when_weights_change_in_place() {
        let x = tensor(&[32, 64], 1);
        let mut w = tensor(&[64, 64], 2);
        let b = tensor(&[64], 3);
        // Cold call warms both the fixed-batch activation cache and the
        // weight cache.
        let y0 = linear(&x, &w, Some(&b)).unwrap();
        assert_eq!(y0.to_vec_f32(), naive_linear(&x, &w, Some(&b)));
        assert!(has_packed(&x, 64, 32, true), "activation cache warmed");
        assert!(has_packed(&w, 64, 64, true), "weight cache warmed");
        // In-place weight mutation invalidates only the weight entry, leaving
        // the activation entry reusable.
        {
            let ws = w.as_f32_slice_mut().unwrap();
            for (i, v) in ws.iter_mut().enumerate() {
                *v = *v - 0.01 * (i as f32 + 1.0);
            }
        }
        assert!(!has_packed(&w, 64, 64, true), "weight entry invalidated");
        assert!(has_packed(&x, 64, 32, true), "activation entry kept");
        let y1 = linear(&x, &w, Some(&b)).unwrap();
        assert_eq!(y1.to_vec_f32(), naive_linear(&x, &w, Some(&b)));
        // The packed-X hit path must not re-cache the mutated weight.
        assert!(!has_packed(&w, 64, 64, true));
        // Fresh activation storage with the same weight enters the cold path,
        // warms the weight again, and then inference hits the weight cache.
        let x2 = tensor(&[32, 64], 4);
        let y2 = linear(&x2, &w, Some(&b)).unwrap();
        assert_eq!(y2.to_vec_f32(), naive_linear(&x2, &w, Some(&b)));
        assert!(has_packed(&w, 64, 64, true), "weight cache warmed again");
        assert!(has_packed(&x2, 64, 32, true));
        let x3 = tensor(&[32, 64], 5);
        let y3 = linear(&x3, &w, Some(&b)).unwrap();
        assert_eq!(y3.to_vec_f32(), naive_linear(&x3, &w, Some(&b)));
        // Fresh x on the weight-hit path must not be inserted into the cache.
        assert!(!has_packed(&x3, 64, 32, true));
    }
}
