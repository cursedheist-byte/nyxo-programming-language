//! Runtime-dispatched elementwise math kernels over contiguous slices.
//!
//! These kernels back the fused elementwise evaluator and are reusable by
//! tensor activations.  Every AVX1 path is selected at run time
//! (`is_x86_feature_detected!`) and has a scalar fallback with the same
//! semantics.  Only AVX1/SSE2 instructions are used (the reference machine has
//! no AVX2/FMA); FMA contraction is never requested, so multiply and add are
//! evaluated separately in IEEE-754 order.
//!
//! `exp`, `tanh` and `sigmoid` use a Cody-Waite range reduction and a degree-13
//! Taylor polynomial in f64, evaluated as independent pairs of adjacent terms
//! so the Horner dependency chain is roughly halved without changing the
//! polynomial or its truncation error.  Accuracy against the platform libm is
//! checked by the `vecmath` unit tests in `nyx_tensor`.

/// Elementwise unary operations supported by the fused evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathUnary {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Tanh,
    Sigmoid,
    Relu,
    Gelu,
    Silu,
}

/// Elementwise binary operations supported by the fused evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathBinary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
}

/// Elementwise tensor-scalar operations supported by the fused evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathScalar {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Compile-time operation tags for the four-lane AVX helpers.
///
/// Passing a tag as the `const OP` parameter of [`avx4_unary_tag`],
/// [`avx4_binary_tag`] or [`avx4_scalar_tag`] lets the compiler fold the
/// operation selection out of the caller's hot loop, so no per-vector branch
/// or non-inlined call remains.
pub mod avx4_tags {
    pub const U_NEG: u8 = 0;
    pub const U_ABS: u8 = 1;
    pub const U_SQRT: u8 = 2;
    pub const U_EXP: u8 = 3;
    pub const U_LOG: u8 = 4;
    pub const U_TANH: u8 = 5;
    pub const U_SIGMOID: u8 = 6;
    pub const U_RELU: u8 = 7;
    pub const U_GELU: u8 = 8;
    pub const U_SILU: u8 = 9;

    pub const B_ADD: u8 = 0;
    pub const B_SUB: u8 = 1;
    pub const B_MUL: u8 = 2;
    pub const B_DIV: u8 = 3;
    pub const B_POW: u8 = 4;
    pub const B_MAX: u8 = 5;
    pub const B_MIN: u8 = 6;

    pub const S_ADD: u8 = 0;
    pub const S_SUB: u8 = 1;
    pub const S_MUL: u8 = 2;
    pub const S_DIV: u8 = 3;
    pub const S_POW: u8 = 4;
}

#[inline]
pub fn stable_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn unary_scalar(op: MathUnary, x: f64) -> f64 {
    match op {
        MathUnary::Neg => -x,
        MathUnary::Abs => x.abs(),
        MathUnary::Sqrt => x.sqrt(),
        MathUnary::Exp => x.exp(),
        MathUnary::Log => x.ln(),
        MathUnary::Tanh => x.tanh(),
        MathUnary::Sigmoid => stable_sigmoid_f64(x),
        MathUnary::Relu => {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        MathUnary::Gelu => {
            0.5 * x * (1.0 + crate::nn_ops::erf_approx(x / std::f64::consts::SQRT_2))
        }
        MathUnary::Silu => x * stable_sigmoid_f64(x),
    }
}

/// IEEE 754-2008 `maxNum(a, b)` with a deterministic signed-zero rule: a zero
/// result is `-0.0` only when both operands are `-0.0`, otherwise `+0.0`.  A
/// NaN operand returns the other operand (and two NaNs return the second).
///
/// Rust's `f64::max` currently follows the same rule in optimized builds but
/// not in unoptimized builds, so the kernels use this function on both the
/// scalar fallback and the NaN fallback lanes to keep every build and every
/// dispatch path bit-identical.
#[inline]
pub(crate) fn max_num_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() && b.is_sign_negative() {
            a
        } else {
            0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

/// IEEE 754-2008 `minNum(a, b)` with a deterministic signed-zero rule: a zero
/// result is `-0.0` when either operand is `-0.0`, otherwise `+0.0`.
#[inline]
pub(crate) fn min_num_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn binary_scalar(op: MathBinary, a: f64, b: f64) -> f64 {
    match op {
        MathBinary::Add => a + b,
        MathBinary::Sub => a - b,
        MathBinary::Mul => a * b,
        MathBinary::Div => a / b,
        MathBinary::Pow => a.powf(b),
        MathBinary::Max => max_num_f64(a, b),
        MathBinary::Min => min_num_f64(a, b),
    }
}

#[inline]
fn scalar_scalar(op: MathScalar, x: f64, s: f64) -> f64 {
    match op {
        MathScalar::Add => x + s,
        MathScalar::Sub => x - s,
        MathScalar::Mul => x * s,
        MathScalar::Div => x / s,
        MathScalar::Pow => x.powf(s),
    }
}

/// Serial reference kernel for [`unary_f64`] over one contiguous slice.
fn unary_f64_slice(op: MathUnary, buf: &mut [f64]) {
    if buf.is_empty() {
        return;
    }
    if matches!(op, MathUnary::Log | MathUnary::Gelu) {
        unary_f64_scalar(op, buf);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if buf.len() >= 4 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX is detectable on this CPU and the kernel only
            // accesses the `buf.len()` elements of the live mutable slice.
            unsafe {
                unary_f64_avx(op, buf.as_mut_ptr(), buf.len());
            }
            return;
        }
    }
    unary_f64_scalar(op, buf);
}

/// Apply `op` in place to every element of `buf` (f64).  Large slices are split
/// into four-lane aligned chunks across the tensor pool; every element runs the
/// same kernel and scalar tail as the serial path, so results are bit-identical
/// for every length and team size.
pub fn unary_f64(op: MathUnary, buf: &mut [f64]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    let team = crate::cpu::elementwise_team(n);
    if team <= 1 {
        unary_f64_slice(op, buf);
        return;
    }
    let ptr = buf.as_mut_ptr() as usize;
    crate::cpu::parallel_chunks(n, team, 4, |start, end| {
        // SAFETY: chunks are disjoint sub-ranges of the live mutable slice;
        // `parallel_chunks` joins every worker before returning.
        let part =
            unsafe { std::slice::from_raw_parts_mut((ptr as *mut f64).add(start), end - start) };
        unary_f64_slice(op, part);
    });
}

fn unary_f64_scalar(op: MathUnary, buf: &mut [f64]) {
    for x in buf.iter_mut() {
        *x = unary_scalar(op, *x);
    }
}

/// Serial reference kernel for [`binary_f64`] over one contiguous slice.
fn binary_f64_slice(op: MathBinary, dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    if matches!(op, MathBinary::Pow) {
        for i in 0..n {
            dst[i] = dst[i].powf(rhs[i]);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 4 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX detected; dst and rhs are live for n elements and
            // the kernel reads/writes elementwise without aliasing rhs.
            unsafe {
                binary_f64_avx(op, dst.as_mut_ptr(), rhs.as_ptr(), n);
            }
            return;
        }
    }
    for i in 0..n {
        dst[i] = binary_scalar(op, dst[i], rhs[i]);
    }
}

/// `dst[i] = op(dst[i], rhs[i])` for equal-length f64 slices.  Large slices are
/// split into four-lane aligned chunks across the tensor pool with identical
/// per-element results.
pub fn binary_f64(op: MathBinary, dst: &mut [f64], rhs: &[f64]) {
    let n = dst.len();
    // Safe public API: the AVX kernels write `dst` and read `rhs` by pointer,
    // so a short `rhs` must panic rather than cause out-of-bounds reads.
    assert!(
        rhs.len() >= n,
        "binary_f64 requires rhs.len() >= dst.len() (got {} < {})",
        rhs.len(),
        n
    );
    if n == 0 {
        return;
    }
    let team = crate::cpu::elementwise_team(n);
    if team <= 1 {
        binary_f64_slice(op, dst, rhs);
        return;
    }
    let dptr = dst.as_mut_ptr() as usize;
    let rptr = rhs.as_ptr() as usize;
    crate::cpu::parallel_chunks(n, team, 4, |start, end| {
        let len = end - start;
        // SAFETY: chunks are disjoint sub-ranges of the live slices; `dst` is
        // exclusively borrowed and `rhs` is a shared borrow for the sync call.
        let d = unsafe { std::slice::from_raw_parts_mut((dptr as *mut f64).add(start), len) };
        let r = unsafe { std::slice::from_raw_parts((rptr as *const f64).add(start), len) };
        binary_f64_slice(op, d, r);
    });
}

/// Serial reference kernel for [`scalar_f64`] over one contiguous slice.
fn scalar_f64_slice(op: MathScalar, s: f64, buf: &mut [f64]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    if matches!(op, MathScalar::Pow) {
        for x in buf.iter_mut() {
            *x = x.powf(s);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 4 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX detected and `buf` is live for n elements.
            unsafe {
                scalar_f64_avx(op, s, buf.as_mut_ptr(), n);
            }
            return;
        }
    }
    for x in buf.iter_mut() {
        *x = scalar_scalar(op, *x, s);
    }
}

/// `buf[i] = op(buf[i], s)` for f64.  Large slices are split into four-lane
/// aligned chunks across the tensor pool with identical per-element results.
pub fn scalar_f64(op: MathScalar, s: f64, buf: &mut [f64]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    let team = crate::cpu::elementwise_team(n);
    if team <= 1 {
        scalar_f64_slice(op, s, buf);
        return;
    }
    let ptr = buf.as_mut_ptr() as usize;
    crate::cpu::parallel_chunks(n, team, 4, |start, end| {
        // SAFETY: chunks are disjoint sub-ranges of the live mutable slice.
        let part =
            unsafe { std::slice::from_raw_parts_mut((ptr as *mut f64).add(start), end - start) };
        scalar_f64_slice(op, s, part);
    });
}

/// Serial reference kernel for [`clamp_f64`] over one contiguous slice.
fn clamp_f64_slice(buf: &mut [f64], lo: f64, hi: f64) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    // minpd/maxpd return the second operand when either input is NaN.  That
    // matches `x.max(lo)` for a NaN `x` (the bound is returned), but a NaN
    // bound must follow Rust's `f64::max/min` rules (return the other value),
    // so keep NaN bounds on the scalar path.
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 4 && !lo.is_nan() && !hi.is_nan() && is_x86_feature_detected!("avx") {
            // SAFETY: AVX detected, bounds are ordered (no NaN), and `buf` is
            // live for n elements.
            unsafe {
                clamp_f64_avx(buf.as_mut_ptr(), lo, hi, n);
            }
            return;
        }
    }
    for x in buf.iter_mut() {
        *x = clamp_scalar_f64(*x, lo, hi);
    }
}

/// Clamp every element with the reference expression `x.max(lo).min(hi)`.
/// Large slices are split into four-lane aligned chunks across the tensor pool
/// with identical per-element results.
pub fn clamp_f64(buf: &mut [f64], lo: f64, hi: f64) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    let team = crate::cpu::elementwise_team(n);
    if team <= 1 {
        clamp_f64_slice(buf, lo, hi);
        return;
    }
    let ptr = buf.as_mut_ptr() as usize;
    crate::cpu::parallel_chunks(n, team, 4, |start, end| {
        // SAFETY: chunks are disjoint sub-ranges of the live mutable slice.
        let part =
            unsafe { std::slice::from_raw_parts_mut((ptr as *mut f64).add(start), end - start) };
        clamp_f64_slice(part, lo, hi);
    });
}

/// Scalar reference for [`unary_f64`]: identical semantics to the slice
/// kernel and the four-lane AVX helper, used for vector tails.
#[inline]
pub fn unary_scalar_f64(op: MathUnary, x: f64) -> f64 {
    unary_scalar(op, x)
}

/// Scalar reference for [`binary_f64`].
#[inline]
pub fn binary_scalar_f64(op: MathBinary, a: f64, b: f64) -> f64 {
    binary_scalar(op, a, b)
}

/// Scalar reference for [`scalar_f64`].
#[inline]
pub fn scalar_scalar_f64(op: MathScalar, x: f64, s: f64) -> f64 {
    scalar_scalar(op, x, s)
}

/// Scalar reference for [`clamp_f64`] (`min_num(max_num(x, lo), hi)`).
#[inline]
pub fn clamp_scalar_f64(x: f64, lo: f64, hi: f64) -> f64 {
    min_num_f64(max_num_f64(x, lo), hi)
}

/// Convert f32 values to f64 (exact widening).
pub fn f32_to_f64(src: &[f32], dst: &mut [f64]) {
    let n = src.len();
    assert!(
        dst.len() >= n,
        "f32_to_f64 requires dst.len() >= src.len() (got {} < {})",
        dst.len(),
        n
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 4 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX detected and both slices are live for n elements.
            unsafe {
                f32_to_f64_avx(src.as_ptr(), dst.as_mut_ptr(), n);
            }
            return;
        }
    }
    for i in 0..n {
        dst[i] = src[i] as f64;
    }
}

/// Convert f64 values to f32 with round-to-nearest-even.
pub fn f64_to_f32(src: &[f64], dst: &mut [f32]) {
    let n = src.len();
    assert!(
        dst.len() >= n,
        "f64_to_f32 requires dst.len() >= src.len() (got {} < {})",
        dst.len(),
        n
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 4 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX detected and both slices are live for n elements.
            unsafe {
                f64_to_f32_avx(src.as_ptr(), dst.as_mut_ptr(), n);
            }
            return;
        }
    }
    for i in 0..n {
        dst[i] = src[i] as f32;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx")]
    pub(super) unsafe fn abs_f64x4(v: __m256d) -> __m256d {
        let sign = _mm256_set1_pd(-0.0);
        _mm256_andnot_pd(sign, v)
    }

    /// Approximate `exp(x)` for four f64 lanes with `|x| <= 700`.
    ///
    /// Range reduction: `x = n*ln2 + r` with `|r| <= ln2/2`, using a split
    /// `ln2_hi + ln2_lo` so `n*ln2` is exact for the reduced range.  The
    /// polynomial is the degree-13 Taylor series in `r`; scaling is exact
    /// through the IEEE-754 exponent field.  Callers route NaN and out-of-range
    /// lanes to the scalar fallback before calling this helper.
    #[inline]
    #[target_feature(enable = "avx")]
    pub(super) unsafe fn exp_f64x4(x: __m256d) -> __m256d {
        let inv_ln2 = _mm256_set1_pd(std::f64::consts::LOG2_E);
        let ln2_hi = _mm256_set1_pd(f64::from_bits(0x3fe6_2e42_fee0_0000));
        let ln2_lo = _mm256_set1_pd(f64::from_bits(0x3dea_39ef_3579_3c76));
        let n = _mm256_round_pd(_mm256_mul_pd(x, inv_ln2), 0x08);
        let r = _mm256_sub_pd(
            _mm256_sub_pd(x, _mm256_mul_pd(n, ln2_hi)),
            _mm256_mul_pd(n, ln2_lo),
        );
        // Taylor coefficients 1/k!, written as divisions so they round once
        // to the nearest f64 at compile time.
        // Pair the series as b_k(r^2) + r * c_k(r^2), i.e. evaluate adjacent
        // coefficient pairs in parallel and combine in r^2.  Every pair is an
        // exact same-order sum of two Taylor terms; the shorter dependency
        // chain is what removes the Horner latency bottleneck on AVX1.
        let c = |k: f64| _mm256_set1_pd(k);
        let r2 = _mm256_mul_pd(r, r);
        let b0 = _mm256_add_pd(c(1.0), r);
        let b1 = _mm256_add_pd(c(1.0 / 2.0), _mm256_mul_pd(c(1.0 / 6.0), r));
        let b2 = _mm256_add_pd(c(1.0 / 24.0), _mm256_mul_pd(c(1.0 / 120.0), r));
        let b3 = _mm256_add_pd(c(1.0 / 720.0), _mm256_mul_pd(c(1.0 / 5040.0), r));
        let b4 = _mm256_add_pd(c(1.0 / 40320.0), _mm256_mul_pd(c(1.0 / 362880.0), r));
        let b5 = _mm256_add_pd(c(1.0 / 3628800.0), _mm256_mul_pd(c(1.0 / 39916800.0), r));
        let b6 = _mm256_add_pd(
            c(1.0 / 479001600.0),
            _mm256_mul_pd(c(1.0 / 6227020800.0), r),
        );
        let mut t = _mm256_add_pd(_mm256_mul_pd(b6, r2), b5);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b4);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b3);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b2);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b1);
        let p = _mm256_add_pd(b0, _mm256_mul_pd(t, r2));

        // Convert the integral exponents to four f64 scales 2^n by building
        // the IEEE-754 exponent field with 128-bit integer operations.
        let ki = _mm256_cvtpd_epi32(n);
        let sign32 = _mm_srai_epi32(ki, 31);
        let lo64 = _mm_unpacklo_epi32(ki, sign32);
        let hi64 = _mm_unpackhi_epi32(ki, sign32);
        let bias = _mm_set1_epi64x(1023);
        let lo64 = _mm_slli_epi64(_mm_add_epi64(lo64, bias), 52);
        let hi64 = _mm_slli_epi64(_mm_add_epi64(hi64, bias), 52);
        let scale = _mm256_castsi128_si256(lo64);
        let scale = _mm256_insertf128_si256(scale, hi64, 1);
        _mm256_mul_pd(p, _mm256_castsi256_pd(scale))
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn exp_f64x4_checked(v: __m256d) -> __m256d {
        let abs = abs_f64x4(v);
        let max = _mm256_set1_pd(700.0);
        let bad = _mm256_or_pd(
            _mm256_cmp_pd(abs, max, _CMP_GT_OQ),
            _mm256_cmp_pd(v, v, _CMP_UNORD_Q),
        );
        if _mm256_movemask_pd(bad) != 0 {
            let mut a = [0.0f64; 4];
            _mm256_storeu_pd(a.as_mut_ptr(), v);
            for x in a.iter_mut() {
                *x = x.exp();
            }
            return _mm256_loadu_pd(a.as_ptr());
        }
        exp_f64x4(v)
    }

    /// Vectorized stable sigmoid for four lanes with `|x| <= 700` and no NaN.
    ///
    /// A single `vdivpd` computes `1 / (1 + exp(-|x|))`; the negative branch
    /// multiplies by `exp(-|x|)` instead of dividing a second time.  This is
    /// within the documented 6-ulp bound of `stable_sigmoid_f64` for the
    /// checked range (the error stays below 4 ulp in the randomized sweep).
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn sigmoid_f64x4(x: __m256d) -> __m256d {
        let ax = abs_f64x4(x);
        let e = exp_f64x4(_mm256_sub_pd(_mm256_setzero_pd(), ax));
        let den = _mm256_add_pd(_mm256_set1_pd(1.0), e);
        let one = _mm256_set1_pd(1.0);
        let pos = _mm256_div_pd(one, den);
        let neg = _mm256_mul_pd(e, pos);
        let mask = _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_GE_OQ);
        _mm256_blendv_pd(neg, pos, mask)
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn sigmoid_f64x4_checked(v: __m256d) -> __m256d {
        let abs = abs_f64x4(v);
        let bad = _mm256_or_pd(
            _mm256_cmp_pd(abs, _mm256_set1_pd(700.0), _CMP_GT_OQ),
            _mm256_cmp_pd(v, v, _CMP_UNORD_Q),
        );
        if _mm256_movemask_pd(bad) != 0 {
            let mut a = [0.0f64; 4];
            _mm256_storeu_pd(a.as_mut_ptr(), v);
            for x in a.iter_mut() {
                *x = stable_sigmoid_f64(*x);
            }
            return _mm256_loadu_pd(a.as_ptr());
        }
        sigmoid_f64x4(v)
    }

    /// Approximate `exp(x) - 1` for four lanes with `|x| <= 40` using the same
    /// Cody-Waite reduction and Taylor polynomial as `exp_f64x4`, but without
    /// forming `1 + p` before subtracting one.  This avoids the cancellation
    /// that a plain `exp(x) - 1` suffers near zero, which is what makes the
    /// `tanh` kernel accurate for small arguments.  The scaling step uses
    /// `expm1(r) * 2^n + (2^n - 1)`, where `2^n - 1` is exact for `|n| <= 52`.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn expm1_f64x4(x: __m256d) -> __m256d {
        let inv_ln2 = _mm256_set1_pd(std::f64::consts::LOG2_E);
        let ln2_hi = _mm256_set1_pd(f64::from_bits(0x3fe6_2e42_fee0_0000));
        let ln2_lo = _mm256_set1_pd(f64::from_bits(0x3dea_39ef_3579_3c76));
        let n = _mm256_round_pd(_mm256_mul_pd(x, inv_ln2), 0x08);
        let r = _mm256_sub_pd(
            _mm256_sub_pd(x, _mm256_mul_pd(n, ln2_hi)),
            _mm256_mul_pd(n, ln2_lo),
        );
        // r + r^2/2! + ... + r^13/13! evaluated as paired adjacent terms (see
        // `exp_f64x4`) to shorten the serial dependency chain.
        let c = |k: f64| _mm256_set1_pd(k);
        let r2 = _mm256_mul_pd(r, r);
        let b0 = _mm256_add_pd(c(1.0), _mm256_mul_pd(c(1.0 / 2.0), r));
        let b1 = _mm256_add_pd(c(1.0 / 6.0), _mm256_mul_pd(c(1.0 / 24.0), r));
        let b2 = _mm256_add_pd(c(1.0 / 120.0), _mm256_mul_pd(c(1.0 / 720.0), r));
        let b3 = _mm256_add_pd(c(1.0 / 5040.0), _mm256_mul_pd(c(1.0 / 40320.0), r));
        let b4 = _mm256_add_pd(c(1.0 / 362880.0), _mm256_mul_pd(c(1.0 / 3628800.0), r));
        let b5 = _mm256_add_pd(c(1.0 / 39916800.0), _mm256_mul_pd(c(1.0 / 479001600.0), r));
        let mut t = c(1.0 / 6227020800.0);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b5);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b4);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b3);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b2);
        t = _mm256_add_pd(_mm256_mul_pd(t, r2), b1);
        let q = _mm256_add_pd(b0, _mm256_mul_pd(t, r2));
        let p = _mm256_mul_pd(r, q);
        let one = _mm256_set1_pd(1.0);

        let ki = _mm256_cvtpd_epi32(n);
        let sign32 = _mm_srai_epi32(ki, 31);
        let lo64 = _mm_unpacklo_epi32(ki, sign32);
        let hi64 = _mm_unpackhi_epi32(ki, sign32);
        let bias = _mm_set1_epi64x(1023);
        let lo64 = _mm_slli_epi64(_mm_add_epi64(lo64, bias), 52);
        let hi64 = _mm_slli_epi64(_mm_add_epi64(hi64, bias), 52);
        let scale = _mm256_castsi128_si256(lo64);
        let scale = _mm256_insertf128_si256(scale, hi64, 1);
        let scale_d = _mm256_castsi256_pd(scale);
        _mm256_add_pd(_mm256_mul_pd(p, scale_d), _mm256_sub_pd(scale_d, one))
    }

    /// Vectorized `tanh` for four non-NaN lanes (any finite or infinite input).
    ///
    /// `tanh(x) = sign(x) * expm1(2|x|) / (expm1(2|x|) + 2)`.  Because the
    /// numerator does not subtract two nearly equal values, small arguments
    /// stay accurate; for `|x| >= 20` the quotient rounds to exactly 1.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn tanh_f64x4(x: __m256d) -> __m256d {
        let signmask = _mm256_set1_pd(-0.0);
        let ax = _mm256_andnot_pd(signmask, x);
        let axc = _mm256_min_pd(ax, _mm256_set1_pd(20.0));
        let e = expm1_f64x4(_mm256_add_pd(axc, axc));
        let mag = _mm256_div_pd(e, _mm256_add_pd(e, _mm256_set1_pd(2.0)));
        _mm256_or_pd(_mm256_andnot_pd(signmask, mag), _mm256_and_pd(x, signmask))
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn tanh_f64x4_checked(v: __m256d) -> __m256d {
        let bad = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
        if _mm256_movemask_pd(bad) != 0 {
            let mut a = [0.0f64; 4];
            _mm256_storeu_pd(a.as_mut_ptr(), v);
            for x in a.iter_mut() {
                *x = x.tanh();
            }
            return _mm256_loadu_pd(a.as_ptr());
        }
        tanh_f64x4(v)
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn silu_f64x4_checked(v: __m256d) -> __m256d {
        let abs = abs_f64x4(v);
        let bad = _mm256_or_pd(
            _mm256_cmp_pd(abs, _mm256_set1_pd(700.0), _CMP_GT_OQ),
            _mm256_cmp_pd(v, v, _CMP_UNORD_Q),
        );
        if _mm256_movemask_pd(bad) != 0 {
            let mut a = [0.0f64; 4];
            _mm256_storeu_pd(a.as_mut_ptr(), v);
            for x in a.iter_mut() {
                *x = *x * stable_sigmoid_f64(*x);
            }
            return _mm256_loadu_pd(a.as_ptr());
        }
        _mm256_mul_pd(v, sigmoid_f64x4(v))
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn relu_f64x4(v: __m256d) -> __m256d {
        let mask = _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_GT_OQ);
        _mm256_and_pd(v, mask)
    }

    /// Rust `f64::max` for four lanes.  NaN lanes (and, conservatively, the
    /// other lanes of a vector that contains a NaN) are evaluated with the
    /// scalar operation so NaN and signed-zero behavior match exactly.
    ///
    /// For ordered lanes the only case where `_mm256_max_pd` disagrees with
    /// Rust is a zero result with mixed-sign zero operands: `maxpd` returns
    /// its second operand, while Rust always yields `+0.0` unless both
    /// operands are negative (in which case both are `-0.0`).  Merging the
    /// sign with AND reproduces that rule.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn max_f64x4(a: __m256d, b: __m256d) -> __m256d {
        let unord = _mm256_cmp_pd(a, a, _CMP_UNORD_Q);
        let unord = _mm256_or_pd(unord, _mm256_cmp_pd(b, b, _CMP_UNORD_Q));
        if _mm256_movemask_pd(unord) != 0 {
            let mut va = [0.0f64; 4];
            let mut vb = [0.0f64; 4];
            _mm256_storeu_pd(va.as_mut_ptr(), a);
            _mm256_storeu_pd(vb.as_mut_ptr(), b);
            for i in 0..4 {
                va[i] = max_num_f64(va[i], vb[i]);
            }
            return _mm256_loadu_pd(va.as_ptr());
        }
        let r = _mm256_max_pd(a, b);
        let signmask = _mm256_set1_pd(-0.0);
        let zero = _mm256_setzero_pd();
        let is_zero = _mm256_cmp_pd(r, zero, _CMP_EQ_OQ);
        let zero_sign = _mm256_and_pd(_mm256_and_pd(a, signmask), _mm256_and_pd(b, signmask));
        _mm256_blendv_pd(r, zero_sign, is_zero)
    }

    /// Rust `f64::min` for four lanes (see [`max_f64x4`] for NaN and
    /// signed-zero handling; a zero result is `-0.0` if either operand has a
    /// negative sign, so the merged sign is the OR of the operand signs).
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn min_f64x4(a: __m256d, b: __m256d) -> __m256d {
        let unord = _mm256_cmp_pd(a, a, _CMP_UNORD_Q);
        let unord = _mm256_or_pd(unord, _mm256_cmp_pd(b, b, _CMP_UNORD_Q));
        if _mm256_movemask_pd(unord) != 0 {
            let mut va = [0.0f64; 4];
            let mut vb = [0.0f64; 4];
            _mm256_storeu_pd(va.as_mut_ptr(), a);
            _mm256_storeu_pd(vb.as_mut_ptr(), b);
            for i in 0..4 {
                va[i] = min_num_f64(va[i], vb[i]);
            }
            return _mm256_loadu_pd(va.as_ptr());
        }
        let r = _mm256_min_pd(a, b);
        let signmask = _mm256_set1_pd(-0.0);
        let zero = _mm256_setzero_pd();
        let is_zero = _mm256_cmp_pd(r, zero, _CMP_EQ_OQ);
        let zero_sign = _mm256_or_pd(_mm256_and_pd(a, signmask), _mm256_and_pd(b, signmask));
        _mm256_blendv_pd(r, zero_sign, is_zero)
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn unary_f64_avx(op: MathUnary, ptr: *mut f64, n: usize) {
        let mut i = 0usize;
        match op {
            MathUnary::Neg => {
                let sign = _mm256_set1_pd(-0.0);
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, _mm256_xor_pd(_mm256_loadu_pd(p), sign));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, _mm256_xor_pd(_mm256_loadu_pd(p), sign));
                    i += 4;
                }
            }
            MathUnary::Abs => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, abs_f64x4(_mm256_loadu_pd(p)));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, abs_f64x4(_mm256_loadu_pd(p)));
                    i += 4;
                }
            }
            MathUnary::Sqrt => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, _mm256_sqrt_pd(_mm256_loadu_pd(p)));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, _mm256_sqrt_pd(_mm256_loadu_pd(p)));
                    i += 4;
                }
            }
            MathUnary::Exp => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, exp_f64x4_checked(_mm256_loadu_pd(p)));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, exp_f64x4_checked(_mm256_loadu_pd(p)));
                    i += 4;
                }
            }
            MathUnary::Tanh => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, tanh_f64x4_checked(_mm256_loadu_pd(p)));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, tanh_f64x4_checked(_mm256_loadu_pd(p)));
                    i += 4;
                }
            }
            MathUnary::Sigmoid => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, sigmoid_f64x4_checked(_mm256_loadu_pd(p)));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, sigmoid_f64x4_checked(_mm256_loadu_pd(p)));
                    i += 4;
                }
            }
            MathUnary::Relu => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, relu_f64x4(_mm256_loadu_pd(p)));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, relu_f64x4(_mm256_loadu_pd(p)));
                    i += 4;
                }
            }
            MathUnary::Silu => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, silu_f64x4_checked(_mm256_loadu_pd(p)));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, silu_f64x4_checked(_mm256_loadu_pd(p)));
                    i += 4;
                }
            }
            MathUnary::Log | MathUnary::Gelu => {}
        }
        while i < n {
            *ptr.add(i) = unary_scalar(op, *ptr.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn binary_f64_avx(op: MathBinary, dst: *mut f64, rhs: *const f64, n: usize) {
        let mut i = 0usize;
        match op {
            MathBinary::Add => {
                while i + 4 <= n {
                    let p = dst.add(i);
                    let r = rhs.add(i);
                    _mm256_storeu_pd(p, _mm256_add_pd(_mm256_loadu_pd(p), _mm256_loadu_pd(r)));
                    i += 4;
                }
            }
            MathBinary::Sub => {
                while i + 4 <= n {
                    let p = dst.add(i);
                    let r = rhs.add(i);
                    _mm256_storeu_pd(p, _mm256_sub_pd(_mm256_loadu_pd(p), _mm256_loadu_pd(r)));
                    i += 4;
                }
            }
            MathBinary::Mul => {
                while i + 4 <= n {
                    let p = dst.add(i);
                    let r = rhs.add(i);
                    _mm256_storeu_pd(p, _mm256_mul_pd(_mm256_loadu_pd(p), _mm256_loadu_pd(r)));
                    i += 4;
                }
            }
            MathBinary::Div => {
                while i + 4 <= n {
                    let p = dst.add(i);
                    let r = rhs.add(i);
                    _mm256_storeu_pd(p, _mm256_div_pd(_mm256_loadu_pd(p), _mm256_loadu_pd(r)));
                    i += 4;
                }
            }
            MathBinary::Max => {
                while i + 4 <= n {
                    let p = dst.add(i);
                    let a = _mm256_loadu_pd(p);
                    let b = _mm256_loadu_pd(rhs.add(i));
                    _mm256_storeu_pd(p, max_f64x4(a, b));
                    i += 4;
                }
            }
            MathBinary::Min => {
                while i + 4 <= n {
                    let p = dst.add(i);
                    let a = _mm256_loadu_pd(p);
                    let b = _mm256_loadu_pd(rhs.add(i));
                    _mm256_storeu_pd(p, min_f64x4(a, b));
                    i += 4;
                }
            }
            MathBinary::Pow => {}
        }
        while i < n {
            *dst.add(i) = binary_scalar(op, *dst.add(i), *rhs.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn scalar_f64_avx(op: MathScalar, s: f64, ptr: *mut f64, n: usize) {
        let sv = _mm256_set1_pd(s);
        let mut i = 0usize;
        match op {
            MathScalar::Add => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, _mm256_add_pd(_mm256_loadu_pd(p), sv));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, _mm256_add_pd(_mm256_loadu_pd(p), sv));
                    i += 4;
                }
            }
            MathScalar::Sub => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, _mm256_sub_pd(_mm256_loadu_pd(p), sv));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, _mm256_sub_pd(_mm256_loadu_pd(p), sv));
                    i += 4;
                }
            }
            MathScalar::Mul => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, _mm256_mul_pd(_mm256_loadu_pd(p), sv));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, _mm256_mul_pd(_mm256_loadu_pd(p), sv));
                    i += 4;
                }
            }
            MathScalar::Div => {
                while i + 16 <= n {
                    for k in 0..4 {
                        let p = ptr.add(i + k * 4);
                        _mm256_storeu_pd(p, _mm256_div_pd(_mm256_loadu_pd(p), sv));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let p = ptr.add(i);
                    _mm256_storeu_pd(p, _mm256_div_pd(_mm256_loadu_pd(p), sv));
                    i += 4;
                }
            }
            MathScalar::Pow => {}
        }
        while i < n {
            *ptr.add(i) = scalar_scalar(op, *ptr.add(i), s);
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn clamp_f64_avx(ptr: *mut f64, lo: f64, hi: f64, n: usize) {
        let lov = _mm256_set1_pd(lo);
        let hiv = _mm256_set1_pd(hi);
        let mut i = 0usize;
        while i + 4 <= n {
            let p = ptr.add(i);
            let v = _mm256_loadu_pd(p);
            // Use the NaN/signed-zero-aware helpers so the vector path is
            // bit-identical to `x.max(lo).min(hi)`.
            let v = min_f64x4(max_f64x4(v, lov), hiv);
            _mm256_storeu_pd(p, v);
            i += 4;
        }
        while i < n {
            *ptr.add(i) = min_num_f64(max_num_f64(*ptr.add(i), lo), hi);
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn f32_to_f64_avx(src: *const f32, dst: *mut f64, n: usize) {
        let mut i = 0usize;
        while i + 16 <= n {
            for k in 0..4 {
                let v = _mm_loadu_ps(src.add(i + k * 4));
                _mm256_storeu_pd(dst.add(i + k * 4), _mm256_cvtps_pd(v));
            }
            i += 16;
        }
        while i + 4 <= n {
            let v = _mm_loadu_ps(src.add(i));
            _mm256_storeu_pd(dst.add(i), _mm256_cvtps_pd(v));
            i += 4;
        }
        while i < n {
            *dst.add(i) = *src.add(i) as f64;
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn f64_to_f32_avx(src: *const f64, dst: *mut f32, n: usize) {
        let mut i = 0usize;
        while i + 16 <= n {
            for k in 0..4 {
                let v = _mm256_loadu_pd(src.add(i + k * 4));
                _mm_storeu_ps(dst.add(i + k * 4), _mm256_cvtpd_ps(v));
            }
            i += 16;
        }
        while i + 4 <= n {
            let v = _mm256_loadu_pd(src.add(i));
            _mm_storeu_ps(dst.add(i), _mm256_cvtpd_ps(v));
            i += 4;
        }
        while i < n {
            *dst.add(i) = *src.add(i) as f32;
            i += 1;
        }
    }

    // -----------------------------------------------------------------------
    // Four-lane (AVX1) primitives used by compiled fused-elementwise programs.
    //
    // These mirror the slice kernels above lane for lane so a vector-stack
    // evaluator that keeps intermediates in registers/stack slots produces
    // bit-identical results to the tiled slice evaluator.  Public callers must
    // invoke them only inside an AVX-enabled caller (or after runtime feature
    // detection) with valid four-element pointers/slices.
    // -----------------------------------------------------------------------

    /// Load four `f32` values and widen them exactly to four `f64` lanes.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_load_f32(src: *const f32) -> __m256d {
        _mm256_cvtps_pd(_mm_loadu_ps(src))
    }

    /// Load four contiguous `f64` lanes.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_load_f64(src: *const f64) -> __m256d {
        _mm256_loadu_pd(src)
    }

    /// Round four `f64` lanes once to `f32` and store them.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_store_f32(v: __m256d, dst: *mut f32) {
        _mm_storeu_ps(dst, _mm256_cvtpd_ps(v));
    }

    /// Store four `f64` lanes.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_store_f64(v: __m256d, dst: *mut f64) {
        _mm256_storeu_pd(dst, v);
    }

    /// Broadcast one scalar to four lanes.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_splat(v: f64) -> __m256d {
        _mm256_set1_pd(v)
    }

    /// Four-lane unary operation with the same semantics and dispatch choices
    /// as [`unary_f64`] (including scalar fallbacks for `Log`/`Gelu` and the
    /// checked vector helpers for range/NaN inputs).
    #[inline]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_unary(op: MathUnary, v: __m256d) -> __m256d {
        match op {
            MathUnary::Neg => _mm256_xor_pd(v, _mm256_set1_pd(-0.0)),
            MathUnary::Abs => abs_f64x4(v),
            MathUnary::Sqrt => _mm256_sqrt_pd(v),
            MathUnary::Exp => exp_f64x4_checked(v),
            MathUnary::Tanh => tanh_f64x4_checked(v),
            MathUnary::Sigmoid => sigmoid_f64x4_checked(v),
            MathUnary::Relu => relu_f64x4(v),
            MathUnary::Silu => silu_f64x4_checked(v),
            MathUnary::Log | MathUnary::Gelu => {
                let mut a = [0.0f64; 4];
                _mm256_storeu_pd(a.as_mut_ptr(), v);
                for x in a.iter_mut() {
                    *x = unary_scalar(op, *x);
                }
                _mm256_loadu_pd(a.as_ptr())
            }
        }
    }

    /// Four-lane binary operation matching [`binary_f64`] bit for bit.
    #[inline]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_binary(op: MathBinary, a: __m256d, b: __m256d) -> __m256d {
        match op {
            MathBinary::Add => _mm256_add_pd(a, b),
            MathBinary::Sub => _mm256_sub_pd(a, b),
            MathBinary::Mul => _mm256_mul_pd(a, b),
            MathBinary::Div => _mm256_div_pd(a, b),
            MathBinary::Max => max_f64x4(a, b),
            MathBinary::Min => min_f64x4(a, b),
            MathBinary::Pow => {
                let mut va = [0.0f64; 4];
                let mut vb = [0.0f64; 4];
                _mm256_storeu_pd(va.as_mut_ptr(), a);
                _mm256_storeu_pd(vb.as_mut_ptr(), b);
                for i in 0..4 {
                    va[i] = binary_scalar(op, va[i], vb[i]);
                }
                _mm256_loadu_pd(va.as_ptr())
            }
        }
    }

    /// Four-lane scalar operation matching [`scalar_f64`] bit for bit.
    #[inline]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_scalar(op: MathScalar, s: f64, v: __m256d) -> __m256d {
        let sv = _mm256_set1_pd(s);
        match op {
            MathScalar::Add => _mm256_add_pd(v, sv),
            MathScalar::Sub => _mm256_sub_pd(v, sv),
            MathScalar::Mul => _mm256_mul_pd(v, sv),
            MathScalar::Div => _mm256_div_pd(v, sv),
            MathScalar::Pow => {
                let mut a = [0.0f64; 4];
                _mm256_storeu_pd(a.as_mut_ptr(), v);
                for x in a.iter_mut() {
                    *x = scalar_scalar(op, *x, s);
                }
                _mm256_loadu_pd(a.as_ptr())
            }
        }
    }

    /// Four-lane clamp matching [`clamp_f64`] bit for bit, including NaN
    /// bounds, signed zero and NaN input lanes.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_clamp(v: __m256d, lo: f64, hi: f64) -> __m256d {
        let lov = _mm256_set1_pd(lo);
        let hiv = _mm256_set1_pd(hi);
        min_f64x4(max_f64x4(v, lov), hiv)
    }

    /// Scalar-lane fallback used by the compile-time tagged helpers for the
    /// operations that are not vectorised (`Log`, `Gelu`).
    #[inline(always)]
    #[target_feature(enable = "avx")]
    unsafe fn avx4_unary_scalar_lanes<const OP: u8>(v: __m256d) -> __m256d {
        use crate::vecmath::avx4_tags::*;
        let mut a = [0.0f64; 4];
        _mm256_storeu_pd(a.as_mut_ptr(), v);
        for slot in a.iter_mut() {
            let x = *slot;
            *slot = if OP == U_LOG {
                x.ln()
            } else {
                debug_assert!(OP == U_GELU);
                0.5 * x * (1.0 + crate::nn_ops::erf_approx(x / std::f64::consts::SQRT_2))
            };
        }
        _mm256_loadu_pd(a.as_ptr())
    }

    /// Four-lane unary operation selected by a compile-time tag from
    /// [`avx4_tags`].  The tag constant propagates after inlining, leaving
    /// only the requested operation's body in the caller's loop.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_unary_tag<const OP: u8>(v: __m256d) -> __m256d {
        use crate::vecmath::avx4_tags::*;
        if OP == U_NEG {
            _mm256_xor_pd(v, _mm256_set1_pd(-0.0))
        } else if OP == U_ABS {
            abs_f64x4(v)
        } else if OP == U_SQRT {
            _mm256_sqrt_pd(v)
        } else if OP == U_EXP {
            exp_f64x4_checked(v)
        } else if OP == U_LOG || OP == U_GELU {
            avx4_unary_scalar_lanes::<OP>(v)
        } else if OP == U_TANH {
            tanh_f64x4_checked(v)
        } else if OP == U_SIGMOID {
            sigmoid_f64x4_checked(v)
        } else if OP == U_RELU {
            relu_f64x4(v)
        } else {
            debug_assert!(OP == U_SILU);
            silu_f64x4_checked(v)
        }
    }

    /// Four-lane binary operation selected by a compile-time tag from
    /// [`avx4_tags`], matching [`binary_f64`] bit for bit.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_binary_tag<const OP: u8>(a: __m256d, b: __m256d) -> __m256d {
        use crate::vecmath::avx4_tags::*;
        if OP == B_ADD {
            _mm256_add_pd(a, b)
        } else if OP == B_SUB {
            _mm256_sub_pd(a, b)
        } else if OP == B_MUL {
            _mm256_mul_pd(a, b)
        } else if OP == B_DIV {
            _mm256_div_pd(a, b)
        } else if OP == B_MAX {
            max_f64x4(a, b)
        } else if OP == B_MIN {
            min_f64x4(a, b)
        } else {
            debug_assert!(OP == B_POW);
            let mut va = [0.0f64; 4];
            let mut vb = [0.0f64; 4];
            _mm256_storeu_pd(va.as_mut_ptr(), a);
            _mm256_storeu_pd(vb.as_mut_ptr(), b);
            for i in 0..4 {
                va[i] = va[i].powf(vb[i]);
            }
            _mm256_loadu_pd(va.as_ptr())
        }
    }

    /// Four-lane scalar operation selected by a compile-time tag from
    /// [`avx4_tags`], matching [`scalar_f64`] bit for bit.
    #[inline(always)]
    #[target_feature(enable = "avx")]
    pub unsafe fn avx4_scalar_tag<const OP: u8>(s: f64, v: __m256d) -> __m256d {
        use crate::vecmath::avx4_tags::*;
        let sv = _mm256_set1_pd(s);
        if OP == S_ADD {
            _mm256_add_pd(v, sv)
        } else if OP == S_SUB {
            _mm256_sub_pd(v, sv)
        } else if OP == S_MUL {
            _mm256_mul_pd(v, sv)
        } else if OP == S_DIV {
            _mm256_div_pd(v, sv)
        } else {
            debug_assert!(OP == S_POW);
            let mut a = [0.0f64; 4];
            _mm256_storeu_pd(a.as_mut_ptr(), v);
            for slot in a.iter_mut() {
                *slot = slot.powf(s);
            }
            _mm256_loadu_pd(a.as_ptr())
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86::{
    avx4_binary, avx4_binary_tag, avx4_clamp, avx4_load_f32, avx4_load_f64, avx4_scalar,
    avx4_scalar_tag, avx4_splat, avx4_store_f32, avx4_store_f64, avx4_unary, avx4_unary_tag,
};

#[cfg(target_arch = "x86_64")]
use x86::{
    binary_f64_avx, clamp_f64_avx, f32_to_f64_avx, f64_to_f32_avx, scalar_f64_avx, unary_f64_avx,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Distance in representable f64 values between two equal-sign finite
    /// numbers (sign-magnitude order mapped to monotonic integers).
    fn ulp_dist(a: f64, b: f64) -> u64 {
        fn ordered(v: f64) -> i64 {
            let i = v.to_bits() as i64;
            if i < 0 {
                i64::MIN - i
            } else {
                i
            }
        }
        (ordered(a) - ordered(b)).unsigned_abs()
    }

    fn assert_ulp_close(op: MathUnary, x: f64, got: f64, want: f64, max_ulp: u64) {
        if want.is_nan() {
            assert!(got.is_nan(), "{op:?} at {x}: expected NaN, got {got}");
            return;
        }
        if want.is_infinite() {
            assert_eq!(got, want, "{op:?} at {x}");
            return;
        }
        assert!(
            got.is_finite() && ulp_dist(got, want) <= max_ulp,
            "{op:?} at {x}: got {:.17e} ({:016x}) want {:.17e} ({:016x}), {} ulp",
            got,
            got.to_bits(),
            want,
            want.to_bits(),
            ulp_dist(got, want)
        );
    }

    #[test]
    fn avx_unary_matches_scalar_within_few_ulp() {
        let specials = [
            -700.5,
            -709.0,
            -700.0,
            -100.0,
            -10.0,
            -1.0,
            -1.0e-12,
            -1.0e-300,
            -0.0,
            0.0,
            1.0e-300,
            1.0e-12,
            1.0,
            10.0,
            100.0,
            700.0,
            709.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        // Dense grids covering the ranges where each kernel is exercised.
        let mut xs: Vec<f64> = (-4000..=4000).map(|i| i as f64 * 0.01).collect();
        xs.extend((-100_000..=100_000).map(|i| i as f64 * 0.0005));
        xs.extend((-60_000..=60_000).map(|i| i as f64 * 0.001 + 1.0e-9));
        xs.extend(specials);

        for op in [
            MathUnary::Neg,
            MathUnary::Abs,
            MathUnary::Sqrt,
            MathUnary::Exp,
            MathUnary::Log,
            MathUnary::Tanh,
            MathUnary::Sigmoid,
            MathUnary::Relu,
            MathUnary::Gelu,
            MathUnary::Silu,
        ] {
            let mut buf = xs.clone();
            unary_f64(op, &mut buf);
            match op {
                MathUnary::Exp | MathUnary::Tanh | MathUnary::Sigmoid | MathUnary::Silu => {
                    let max_ulp = match op {
                        MathUnary::Exp => 4,
                        MathUnary::Tanh => 4,
                        MathUnary::Sigmoid => 6,
                        MathUnary::Silu => 16,
                        _ => unreachable!(),
                    };
                    for (i, &x) in xs.iter().enumerate() {
                        let want = unary_scalar(op, x);
                        assert_ulp_close(op, x, buf[i], want, max_ulp);
                    }
                }
                // These kernels are either exact IEEE operations or run the
                // scalar implementation directly.
                _ => {
                    for (i, &x) in xs.iter().enumerate() {
                        let want = unary_scalar(op, x);
                        let got = buf[i];
                        if want.is_nan() {
                            assert!(got.is_nan(), "{op:?} at {x}");
                        } else {
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "{op:?} at {x}: got {got} want {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Randomized sweep guarding the paired-polynomial evaluation order.  The
    /// dense grids above cover systematic ranges; this adds log-uniform
    /// magnitudes (including subnormals) with mixed signs so worst-case ULP
    /// points cannot hide between fixed grid steps.
    #[test]
    fn avx_transcendentals_meet_ulp_bound_on_randomized_inputs() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut xs: Vec<f64> = Vec::with_capacity(400_004);
        for i in 0..400_000 {
            let r = next();
            let sign = if r & 1 == 0 { 1.0 } else { -1.0 };
            let x = if i % 4 == 0 {
                // Linear sweep folded across [-40, 40].
                let u = (r >> 11) as f64 / (1u64 << 53) as f64;
                (u - 0.5) * 80.0
            } else {
                let u = (r >> 11) as f64 / (1u64 << 53) as f64;
                sign * 10f64.powf(-320.0 + 322.0 * u)
            };
            xs.push(x);
        }
        xs.extend([
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            -700.0,
            700.0,
            -40.0,
            40.0,
            -0.0,
            0.0,
        ]);
        for (op, max_ulp) in [
            (MathUnary::Exp, 4u64),
            (MathUnary::Tanh, 4),
            (MathUnary::Sigmoid, 6),
            (MathUnary::Silu, 16),
        ] {
            let mut buf = xs.clone();
            unary_f64(op, &mut buf);
            let mut worst = 0u64;
            for (i, &x) in xs.iter().enumerate() {
                let want = unary_scalar(op, x);
                if want.is_finite() && buf[i].is_finite() {
                    worst = worst.max(ulp_dist(buf[i], want));
                }
                assert_ulp_close(op, x, buf[i], want, max_ulp);
            }
            assert!(worst <= max_ulp, "{op:?} worst {worst} ulp");
        }
    }

    #[test]
    fn unary_kernels_handle_all_tail_lengths() {
        for len in [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65,
        ] {
            let base: Vec<f64> = (0..len).map(|i| -3.0 + i as f64 * 0.37).collect();
            for op in [
                MathUnary::Neg,
                MathUnary::Abs,
                MathUnary::Sqrt,
                MathUnary::Exp,
                MathUnary::Tanh,
                MathUnary::Sigmoid,
                MathUnary::Relu,
                MathUnary::Silu,
            ] {
                let mut buf = base.clone();
                unary_f64(op, &mut buf);
                for i in 0..len {
                    let want = unary_scalar(op, base[i]);
                    if matches!(op, MathUnary::Neg | MathUnary::Abs | MathUnary::Relu) {
                        assert_eq!(buf[i].to_bits(), want.to_bits());
                    } else if want.is_finite() {
                        assert!(
                            ulp_dist(buf[i], want) <= 16
                                || (buf[i] - want).abs() <= 4.0e-16 * want.abs().max(1.0),
                            "{op:?} len {len} index {i}: got {} want {}",
                            buf[i],
                            want
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn avx_binary_scalar_and_clamp_match_scalar() {
        let xs: Vec<f64> = (-300..=300).map(|i| i as f64 * 0.013).collect();
        let ys: Vec<f64> = (-300..=300)
            .map(|i| (300 - i) as f64 * 0.007 + 0.5)
            .collect();
        for op in [
            MathBinary::Add,
            MathBinary::Sub,
            MathBinary::Mul,
            MathBinary::Div,
            MathBinary::Pow,
            MathBinary::Max,
            MathBinary::Min,
        ] {
            let mut buf = xs.clone();
            binary_f64(op, &mut buf, &ys);
            for i in 0..xs.len() {
                let want = match op {
                    MathBinary::Add => xs[i] + ys[i],
                    MathBinary::Sub => xs[i] - ys[i],
                    MathBinary::Mul => xs[i] * ys[i],
                    MathBinary::Div => xs[i] / ys[i],
                    MathBinary::Pow => xs[i].powf(ys[i]),
                    MathBinary::Max => xs[i].max(ys[i]),
                    MathBinary::Min => xs[i].min(ys[i]),
                };
                assert_eq!(buf[i].to_bits(), want.to_bits(), "{:?} at {}", op, i);
            }
        }
        // NaN handling in Max/Min must follow Rust's f64 semantics.
        let mut buf = vec![f64::NAN, 1.0, f64::NAN, -2.0, 3.0];
        let rhs = vec![1.0, f64::NAN, f64::NAN, -5.0, 2.0];
        binary_f64(MathBinary::Max, &mut buf, &rhs);
        assert_eq!(buf[0], 1.0);
        assert_eq!(buf[1], 1.0);
        assert!(buf[2].is_nan());
        assert_eq!(buf[3], -2.0);
        assert_eq!(buf[4], 3.0);
        let mut buf = vec![f64::NAN, 1.0, f64::NAN, -2.0, 3.0];
        binary_f64(MathBinary::Min, &mut buf, &rhs);
        assert_eq!(buf[0], 1.0);
        assert_eq!(buf[1], 1.0);
        assert!(buf[2].is_nan());
        assert_eq!(buf[3], -5.0);
        assert_eq!(buf[4], 2.0);

        for op in [
            MathScalar::Add,
            MathScalar::Sub,
            MathScalar::Mul,
            MathScalar::Div,
            MathScalar::Pow,
        ] {
            let mut buf = xs.clone();
            scalar_f64(op, 1.25, &mut buf);
            for i in 0..xs.len() {
                let want = match op {
                    MathScalar::Add => xs[i] + 1.25,
                    MathScalar::Sub => xs[i] - 1.25,
                    MathScalar::Mul => xs[i] * 1.25,
                    MathScalar::Div => xs[i] / 1.25,
                    MathScalar::Pow => xs[i].powf(1.25),
                };
                assert_eq!(buf[i].to_bits(), want.to_bits(), "{:?} at {}", op, i);
            }
        }
        let mut buf = vec![-3.0, -0.5, 0.0, 0.25, 2.0, 10.0, f64::NAN, 1.0];
        clamp_f64(&mut buf, -1.0, 1.5);
        let want = [-1.0, -0.5, 0.0, 0.25, 1.5, 1.5, -1.0, 1.0];
        assert_eq!(buf, want);

        // Signed-zero behavior of max/min is deterministic: max prefers +0.0
        // unless both operands are -0.0; min prefers -0.0 if either operand is
        // -0.0.  This is checked on all AVX lanes and a scalar tail lane.
        let zero_lhs = [-0.0f64, 0.0, -0.0, 0.0];
        let zero_rhs = [0.0f64, -0.0, -0.0, 0.0];
        let mut buf = zero_lhs.to_vec();
        binary_f64(MathBinary::Max, &mut buf, &zero_rhs);
        assert_eq!(
            buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![0, 0, (-0.0f64).to_bits(), 0]
        );
        let mut buf = zero_lhs.to_vec();
        binary_f64(MathBinary::Min, &mut buf, &zero_rhs);
        assert_eq!(
            buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![
                (-0.0f64).to_bits(),
                (-0.0f64).to_bits(),
                (-0.0f64).to_bits(),
                0
            ]
        );
        // Mixed signed-zero / negative / positive pairs across all four AVX
        // lanes plus a scalar tail lane.
        let lhs = [-0.0, 0.0, -2.0, 2.0, -0.0, 0.0, -5.0, 5.0, -0.0];
        let rhs = [0.0, -0.0, -0.0, -0.0, -0.5, 0.5, 0.0, -0.0, -0.0];
        for (name, op) in [("max", MathBinary::Max), ("min", MathBinary::Min)] {
            let mut buf = lhs.to_vec();
            binary_f64(op, &mut buf, &rhs);
            for i in 0..lhs.len() {
                let want = if matches!(op, MathBinary::Max) {
                    max_num_f64(lhs[i], rhs[i])
                } else {
                    min_num_f64(lhs[i], rhs[i])
                };
                assert_eq!(
                    buf[i].to_bits(),
                    want.to_bits(),
                    "{name} index {i}: lhs {} rhs {}",
                    lhs[i],
                    rhs[i]
                );
            }
        }

        // Clamp with signed zero bounds and with NaN in the values follows
        // `min_num(max_num(x, lo), hi)` bit-for-bit on AVX and scalar lanes.
        let inputs = [-2.0, -0.0, 0.0, 2.0, f64::NAN, 1.0, -1.0, 0.5, -0.25];
        for (lo, hi) in [
            (-1.0, 1.5),
            (-0.0, 1.0),
            (0.0, 0.0),
            (-1.0, -0.0),
            (0.0, 0.0),
        ] {
            let mut buf = inputs.to_vec();
            clamp_f64(&mut buf, lo, hi);
            for (i, &x) in inputs.iter().enumerate() {
                assert_eq!(
                    buf[i].to_bits(),
                    min_num_f64(max_num_f64(x, lo), hi).to_bits(),
                    "clamp lo={lo} hi={hi} x={x} index {i}"
                );
            }
        }
        // NaN bounds are not allowed on the AVX path and must follow the same
        // max/min semantics on the scalar path.
        for (lo, hi) in [(f64::NAN, 1.0), (-1.0, f64::NAN), (f64::NAN, f64::NAN)] {
            let mut buf = inputs.to_vec();
            clamp_f64(&mut buf, lo, hi);
            for (i, &x) in inputs.iter().enumerate() {
                assert_eq!(
                    buf[i].to_bits(),
                    min_num_f64(max_num_f64(x, lo), hi).to_bits(),
                    "clamp lo={lo} hi={hi} x={x} index {i}"
                );
            }
        }
    }

    #[test]
    fn short_slices_panic_before_any_pointer_access() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        // Each helper is public and safe; a too-short destination or RHS must
        // panic deterministically instead of relying on debug_assert!.
        assert!(catch_unwind(AssertUnwindSafe(|| {
            binary_f64(MathBinary::Add, &mut [1.0, 2.0], &[1.0]);
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            f32_to_f64(&[1.0f32, 2.0], &mut [0.0f64]);
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            f64_to_f32(&[1.0f64, 2.0], &mut [0.0f32]);
        }))
        .is_err());
    }

    fn parallel_sample(n: usize) -> Vec<f64> {
        let specials = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            1.0e-300,
            -1.0e-300,
            700.0,
            -700.0,
            -745.0,
            1.0e-9,
            -1.0e-9,
            0.5,
            -0.5,
            1.5,
            -1.5,
        ];
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i % 257 == 0 {
                out.push(specials[(i / 257) % specials.len()]);
            } else if i % 257 == 1 && n > 1 {
                out.push((i as f64) * 0.37 - 3.0);
            } else {
                out.push(((i as f64) * 0.001_37).sin() * 12.0);
            }
        }
        if n >= 4098 {
            out[4095] = -0.0;
            out[4096] = f64::NAN;
            out[4097] = 1.0e-310;
            out[n - 1] = -700.0;
        }
        out
    }

    #[test]
    fn parallel_elementwise_is_bit_identical_to_serial_reference() {
        if crate::cpu::physical_cores() > 1 {
            assert!(crate::cpu::elementwise_team(16_384) > 1);
        }
        let sizes = [
            0usize, 1, 3, 4, 5, 4095, 4096, 4097, 4103, 8191, 8192, 16_387, 20_003,
        ];
        let unary_ops = [
            MathUnary::Neg,
            MathUnary::Abs,
            MathUnary::Sqrt,
            MathUnary::Exp,
            MathUnary::Log,
            MathUnary::Tanh,
            MathUnary::Sigmoid,
            MathUnary::Relu,
            MathUnary::Gelu,
            MathUnary::Silu,
        ];
        let binary_ops = [
            MathBinary::Add,
            MathBinary::Sub,
            MathBinary::Mul,
            MathBinary::Div,
            MathBinary::Pow,
            MathBinary::Max,
            MathBinary::Min,
        ];
        let scalar_ops = [
            MathScalar::Add,
            MathScalar::Sub,
            MathScalar::Mul,
            MathScalar::Div,
            MathScalar::Pow,
        ];
        for &n in &sizes {
            let base = parallel_sample(n);
            for op in unary_ops {
                let mut got = base.clone();
                unary_f64(op, &mut got);
                let mut want = base.clone();
                unary_f64_slice(op, &mut want);
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "unary {op:?} n={n} i={i} x={}",
                        base[i]
                    );
                }
            }
            let rhs = parallel_sample(n).into_iter().rev().collect::<Vec<_>>();
            for op in binary_ops {
                let mut got = base.clone();
                binary_f64(op, &mut got, &rhs);
                let mut want = base.clone();
                binary_f64_slice(op, &mut want, &rhs);
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "binary {op:?} n={n} i={i} a={} b={}",
                        base[i],
                        rhs[i]
                    );
                }
            }
            for op in scalar_ops {
                for &s in &[1.25, -0.375, 0.0, -2.0, 3.0] {
                    let mut got = base.clone();
                    scalar_f64(op, s, &mut got);
                    let mut want = base.clone();
                    scalar_f64_slice(op, s, &mut want);
                    for i in 0..n {
                        assert_eq!(
                            got[i].to_bits(),
                            want[i].to_bits(),
                            "scalar {op:?} s={s} n={n} i={i} x={}",
                            base[i]
                        );
                    }
                }
            }
            for &(lo, hi) in &[
                (-1.0, 1.5),
                (0.0, f64::INFINITY),
                (f64::NEG_INFINITY, 0.0),
                (f64::NAN, 1.0),
                (-1.0, f64::NAN),
            ] {
                let mut got = base.clone();
                clamp_f64(&mut got, lo, hi);
                let mut want = base.clone();
                clamp_f64_slice(&mut want, lo, hi);
                for i in 0..n {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "clamp lo={lo} hi={hi} n={n} i={i} x={}",
                        base[i]
                    );
                }
            }
        }
    }

    #[test]
    fn conversions_are_bit_exact_for_finite_and_special_values() {
        let xs: Vec<f32> = (-1000..=1000)
            .map(|i| i as f32 * 0.017)
            .chain([
                0.0,
                -0.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                f32::MIN_POSITIVE,
                f32::MAX,
            ])
            .collect();
        let mut wide = vec![0.0f64; xs.len()];
        f32_to_f64(&xs, &mut wide);
        for (i, &x) in xs.iter().enumerate() {
            assert_eq!(wide[i].to_bits(), (x as f64).to_bits());
        }
        let mut back = vec![0.0f32; xs.len()];
        f64_to_f32(&wide, &mut back);
        for (i, &x) in xs.iter().enumerate() {
            if x.is_nan() {
                assert!(back[i].is_nan());
            } else {
                assert_eq!(back[i].to_bits(), x.to_bits());
            }
        }
        // f64 values that round (not truncate) to f32.
        let ys = [
            1.0 + 1.0 / 134217728.0,
            1.0 + 3.0 / 134217728.0,
            -1.0 - 3.0 / 134217728.0,
            f64::MAX,
            -f64::MAX,
            1.0e-300,
        ];
        let mut out = vec![0.0f32; ys.len()];
        f64_to_f32(&ys, &mut out);
        for (i, &y) in ys.iter().enumerate() {
            assert_eq!(out[i].to_bits(), (y as f32).to_bits(), "index {}", i);
        }
    }
}
