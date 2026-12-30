//! Runtime CPU feature detection, reusable scratch buffers and safe AVX1
//! kernels.
//!
//! Every SIMD path is selected at run time (`is_x86_feature_detected!`) and
//! has a scalar fallback.  The reference machine (Ivy Bridge) has AVX1 but no
//! AVX2/FMA, so the vector kernels deliberately use only AVX1 instructions and
//! unaligned loads.  No floating-point contraction is enabled: the AVX loop
//! performs separate multiply and add instructions, preserving IEEE-754
//! evaluation order relative to the scalar loop when FMA is absent.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Features relevant to the tensor backend.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    pub sse2: bool,
    pub sse4_1: bool,
    pub sse4_2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub neon: bool,
}

#[derive(Clone, Debug)]
pub struct CpuInfo {
    pub logical_cpus: usize,
    pub architecture: &'static str,
    pub features: CpuFeatures,
    pub simd_backend: &'static str,
}

/// Detect the instructions actually available on this CPU.
pub fn detect_cpu() -> CpuInfo {
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let features = CpuFeatures {
        sse2: is_x86_feature_detected!("sse2"),
        sse4_1: is_x86_feature_detected!("sse4.1"),
        sse4_2: is_x86_feature_detected!("sse4.2"),
        avx: is_x86_feature_detected!("avx"),
        avx2: is_x86_feature_detected!("avx2"),
        fma: is_x86_feature_detected!("fma"),
        neon: false,
    };
    #[cfg(target_arch = "aarch64")]
    let features = CpuFeatures {
        neon: std::arch::is_aarch64_feature_detected!("neon"),
        ..CpuFeatures::default()
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let features = CpuFeatures::default();

    let simd_backend = if features.avx {
        "avx1-runtime"
    } else if features.sse2 {
        "sse2-runtime"
    } else if features.neon {
        "neon-runtime"
    } else {
        "scalar"
    };
    CpuInfo {
        logical_cpus: logical_cpus.max(1),
        architecture: std::env::consts::ARCH,
        features,
        simd_backend,
    }
}

/// CUDA device discovery is deliberately explicit: this build compiles no
/// CUDA kernels, so `available` is always `false` and CUDA placement requests
/// fail rather than silently running on the CPU.  The probe still loads the
/// vendor driver dynamically to report a truthful hardware inventory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaProbe {
    pub available: bool,
    pub devices: Vec<CudaDeviceInfo>,
    pub reason: String,
    /// Whether the CUDA driver library loaded and `cuInit(0)` succeeded.
    pub driver_loaded: bool,
    /// Raw `cuDriverGetVersion` value (e.g. 9010 = CUDA 9.1) when available.
    pub driver_version: Option<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub index: usize,
    pub name: String,
    pub total_memory_bytes: u64,
    pub compute_capability: Option<(u32, u32)>,
}

/// Probe for CUDA execution.  No CUDA kernel backend is compiled into this
/// build, so `available` is always `false`; the vendor driver is queried
/// dynamically (zero link-time dependency) to populate `devices` and `reason`
/// with real metadata.  Real GPU execution lives in `crate::gpu` (OpenCL).
pub fn probe_cuda() -> CudaProbe {
    crate::gpu::cuda::probe()
}

static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static F32_SCRATCH: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
    static F64_SCRATCH: RefCell<Vec<Vec<f64>>> = const { RefCell::new(Vec::new()) };
}

/// Counters for the thread-local scratch-buffer pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolStats {
    pub hits: u64,
    pub misses: u64,
}

pub fn pool_stats() -> PoolStats {
    PoolStats {
        hits: POOL_HITS.load(Ordering::Relaxed),
        misses: POOL_MISSES.load(Ordering::Relaxed),
    }
}

pub fn reset_pool_stats() {
    POOL_HITS.store(0, Ordering::Relaxed);
    POOL_MISSES.store(0, Ordering::Relaxed);
}

fn take_scratch<T: Copy + Default>(
    pool: &'static std::thread::LocalKey<RefCell<Vec<Vec<T>>>>,
    len: usize,
) -> Vec<T> {
    // `try_with` keeps this sound during thread teardown.
    if let Ok(out) = pool.try_with(|p| {
        let mut p = p.borrow_mut();
        if let Some(mut v) = p.pop() {
            POOL_HITS.fetch_add(1, Ordering::Relaxed);
            v.clear();
            v.resize(len, T::default());
            v
        } else {
            POOL_MISSES.fetch_add(1, Ordering::Relaxed);
            vec![T::default(); len]
        }
    }) {
        return out;
    }
    vec![T::default(); len]
}

fn give_scratch<T>(pool: &'static std::thread::LocalKey<RefCell<Vec<Vec<T>>>>, mut buf: Vec<T>) {
    buf.clear();
    let _ = pool.try_with(|p| {
        let mut p = p.borrow_mut();
        if p.len() < 8 {
            p.push(buf);
        }
    });
}

pub(crate) fn take_f32_scratch(len: usize) -> Vec<f32> {
    take_scratch(&F32_SCRATCH, len)
}

pub(crate) fn give_f32_scratch(buf: Vec<f32>) {
    give_scratch(&F32_SCRATCH, buf)
}

pub(crate) fn take_f64_scratch(len: usize) -> Vec<f64> {
    take_scratch(&F64_SCRATCH, len)
}

pub(crate) fn give_f64_scratch(buf: Vec<f64>) {
    give_scratch(&F64_SCRATCH, buf)
}

/// Fast, accurate `exp` for f32 (range reduction in f64, degree-7 polynomial
/// on `[-ln2/2, ln2/2]`, exact power-of-two scaling).  Verified to be within
/// 1 ULP of the correctly-rounded f64 result across the entire normal f32
/// range, including subnormal outputs.  Roughly 20x faster than the platform
/// libm `expf`, which matters in GELU/softmax loops.
#[inline]
pub fn fast_exp_f32(x: f32) -> f32 {
    const LOG2E: f64 = 1.442_695_040_888_963_4;
    const LN2: f64 = 0.693_147_180_559_945_3;
    if !x.is_finite() {
        if x.is_nan() {
            return x;
        }
        return if x > 0.0 { x } else { 0.0 };
    }
    if x >= 88.722_84 {
        return f32::INFINITY;
    }
    if x <= -103.972_08 {
        return 0.0;
    }
    let xd = x as f64;
    let kf = (xd * LOG2E).round();
    let r = (xd - kf * LN2) as f32;
    let p = 1.0f32
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668
                        + r * (0.008_333_334 + r * (0.001_388_888_9 + r * 0.000_198_412_7))))));
    let k = kf as i32;
    if k >= 128 {
        // exp(88.72284) ~= 3.4e38: split 2^128 into 2^127 * 2 so the
        // intermediate never overflows before the final rounding.
        (p * f32::from_bits(254u32 << 23)) * 2.0
    } else if k >= -126 {
        p * f32::from_bits(((k + 127) as u32) << 23)
    } else {
        // Subnormal outputs: scale by 2^(k+64) then 2^-64.
        let s1 = f32::from_bits(((k + 64 + 127) as u32) << 23);
        let s2 = f32::from_bits(((-64 + 127) as u32) << 23);
        (p * s1) * s2
    }
}

/// Exact GELU (`0.5*x*(1 + erf(x/sqrt(2)))`) using the A&S 7.1.26 erf
/// approximation and `fast_exp_f32`, evaluated branchlessly.
#[inline]
pub fn gelu_scalar_f32(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs().min(6.0);
    let t = 1.0f32 / (1.0f32 + 0.327_591_1f32 * az);
    let y = 1.0f32
        - (((((1.061_405_4f32 * t - 1.453_152f32) * t) + 1.421_413_7f32) * t - 0.284_496_74f32)
            * t
            + 0.254_829_6f32)
            * t
            * fast_exp_f32(-az * az);
    let erf = y.copysign(z);
    0.5 * x * (1.0 + erf)
}

/// AVX1 eight-wide A&S 7.1.26 GELU.  The polynomial order and constants match
/// [`gelu_scalar_f32`], so results agree to within 1 ULP.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn gelu_f32_inplace_avx(buf: &mut [f32]) {
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn gelu8(v: __m256) -> __m256 {
        let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
        let one = _mm256_set1_ps(1.0);
        let half = _mm256_set1_ps(0.5);
        let pp = _mm256_set1_ps(0.327_591_1);
        let a1 = _mm256_set1_ps(0.254_829_6);
        let a2 = _mm256_set1_ps(-0.284_496_74);
        let a3 = _mm256_set1_ps(1.421_413_7);
        let a4 = _mm256_set1_ps(-1.453_152);
        let a5 = _mm256_set1_ps(1.061_405_4);
        let signmask = _mm256_set1_ps(-0.0);
        let z = _mm256_mul_ps(v, inv_sqrt2);
        // min_ps(6, |z|) keeps NaN inputs NaN (second operand propagates).
        let az = _mm256_min_ps(_mm256_set1_ps(6.0), _mm256_andnot_ps(signmask, z));
        let d = _mm256_add_ps(one, _mm256_mul_ps(pp, az));
        let t = _mm256_div_ps(one, d);
        let mut poly = _mm256_add_ps(_mm256_mul_ps(a5, t), a4);
        poly = _mm256_add_ps(_mm256_mul_ps(poly, t), a3);
        poly = _mm256_add_ps(_mm256_mul_ps(poly, t), a2);
        poly = _mm256_add_ps(_mm256_mul_ps(poly, t), a1);
        poly = _mm256_mul_ps(poly, t);

        // exp(-az*az) for az in [0, 6] -> exponent in [-36, 0], k in [-52, 0].
        let earg = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(az, az));
        let log2e = _mm256_set1_ps(1.442_695_1);
        let ln2 = _mm256_set1_ps(0.693_147_2);
        let kf = _mm256_round_ps(
            _mm256_mul_ps(earg, log2e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_sub_ps(earg, _mm256_mul_ps(kf, ln2));
        let c7 = _mm256_set1_ps(1.0 / 5040.0);
        let c6 = _mm256_set1_ps(1.0 / 720.0);
        let c5 = _mm256_set1_ps(1.0 / 120.0);
        let c4 = _mm256_set1_ps(1.0 / 24.0);
        let c3 = _mm256_set1_ps(1.0 / 6.0);
        let mut ep = _mm256_add_ps(_mm256_mul_ps(c7, r), c6);
        ep = _mm256_add_ps(_mm256_mul_ps(ep, r), c5);
        ep = _mm256_add_ps(_mm256_mul_ps(ep, r), c4);
        ep = _mm256_add_ps(_mm256_mul_ps(ep, r), c3);
        ep = _mm256_add_ps(_mm256_mul_ps(ep, r), _mm256_set1_ps(0.5));
        ep = _mm256_add_ps(_mm256_mul_ps(ep, r), one);
        ep = _mm256_add_ps(_mm256_mul_ps(ep, r), one);
        let ki = _mm256_castsi256_ps(_mm256_cvtps_epi32(kf));
        let lo = _mm_castps_si128(_mm256_extractf128_ps(ki, 0));
        let hi = _mm_castps_si128(_mm256_extractf128_ps(ki, 1));
        let bias = _mm_set1_epi32(127);
        let lo = _mm_slli_epi32(_mm_add_epi32(lo, bias), 23);
        let hi = _mm_slli_epi32(_mm_add_epi32(hi, bias), 23);
        let scale = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_castsi128_ps(lo)),
            _mm_castsi128_ps(hi),
            1,
        );
        let e = _mm256_mul_ps(ep, scale);
        let y_abs = _mm256_sub_ps(one, _mm256_mul_ps(poly, e));
        let sign = _mm256_and_ps(z, signmask);
        let erf = _mm256_or_ps(y_abs, sign);
        _mm256_mul_ps(_mm256_mul_ps(half, v), _mm256_add_ps(one, erf))
    }
    let n = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        let v1 = _mm256_loadu_ps(ptr.add(i + 8));
        let v2 = _mm256_loadu_ps(ptr.add(i + 16));
        let v3 = _mm256_loadu_ps(ptr.add(i + 24));
        _mm256_storeu_ps(ptr.add(i), gelu8(v0));
        _mm256_storeu_ps(ptr.add(i + 8), gelu8(v1));
        _mm256_storeu_ps(ptr.add(i + 16), gelu8(v2));
        _mm256_storeu_ps(ptr.add(i + 24), gelu8(v3));
        i += 32;
    }
    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        _mm256_storeu_ps(ptr.add(i), gelu8(v0));
        i += 8;
    }
    while i < n {
        *ptr.add(i) = gelu_scalar_f32(*ptr.add(i));
        i += 1;
    }
}

/// In-place exact GELU over a contiguous f32 slice.  Uses an AVX1 runtime
/// kernel when available (about 8x faster than the scalar erf loop) and a
/// scalar fallback elsewhere.
pub fn gelu_f32_inplace(buf: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if buf.len() >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: feature detection above guards the AVX1 kernel.
            unsafe {
                gelu_f32_inplace_avx(buf);
            }
            return;
        }
    }
    for v in buf.iter_mut() {
        *v = gelu_scalar_f32(*v);
    }
}

/// Elementwise f32 binary operation supported by the AVX1 fast paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F32BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

macro_rules! def_bin_vec_avx {
    ($name:ident, $simd:ident, $scalar:expr) => {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = "avx")]
        unsafe fn $name(x: *const f32, y: *const f32, out: *mut f32, n: usize) {
            use std::arch::x86_64::*;
            let mut i = 0usize;
            while i + 32 <= n {
                let a0 = _mm256_loadu_ps(x.add(i));
                let b0 = _mm256_loadu_ps(y.add(i));
                let a1 = _mm256_loadu_ps(x.add(i + 8));
                let b1 = _mm256_loadu_ps(y.add(i + 8));
                let a2 = _mm256_loadu_ps(x.add(i + 16));
                let b2 = _mm256_loadu_ps(y.add(i + 16));
                let a3 = _mm256_loadu_ps(x.add(i + 24));
                let b3 = _mm256_loadu_ps(y.add(i + 24));
                _mm256_storeu_ps(out.add(i), $simd(a0, b0));
                _mm256_storeu_ps(out.add(i + 8), $simd(a1, b1));
                _mm256_storeu_ps(out.add(i + 16), $simd(a2, b2));
                _mm256_storeu_ps(out.add(i + 24), $simd(a3, b3));
                i += 32;
            }
            while i + 8 <= n {
                let a0 = _mm256_loadu_ps(x.add(i));
                let b0 = _mm256_loadu_ps(y.add(i));
                _mm256_storeu_ps(out.add(i), $simd(a0, b0));
                i += 8;
            }
            while i < n {
                *out.add(i) = ($scalar)(*x.add(i), *y.add(i));
                i += 1;
            }
        }
    };
}

macro_rules! def_bin_scalar_avx {
    ($name:ident, $simd:ident, $scalar:expr) => {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = "avx")]
        unsafe fn $name(x: *const f32, s: f32, out: *mut f32, n: usize) {
            use std::arch::x86_64::*;
            let sv = _mm256_set1_ps(s);
            let mut i = 0usize;
            while i + 32 <= n {
                let a0 = _mm256_loadu_ps(x.add(i));
                let a1 = _mm256_loadu_ps(x.add(i + 8));
                let a2 = _mm256_loadu_ps(x.add(i + 16));
                let a3 = _mm256_loadu_ps(x.add(i + 24));
                _mm256_storeu_ps(out.add(i), $simd(a0, sv));
                _mm256_storeu_ps(out.add(i + 8), $simd(a1, sv));
                _mm256_storeu_ps(out.add(i + 16), $simd(a2, sv));
                _mm256_storeu_ps(out.add(i + 24), $simd(a3, sv));
                i += 32;
            }
            while i + 8 <= n {
                let a0 = _mm256_loadu_ps(x.add(i));
                _mm256_storeu_ps(out.add(i), $simd(a0, sv));
                i += 8;
            }
            while i < n {
                *out.add(i) = ($scalar)(*x.add(i), s);
                i += 1;
            }
        }
    };
}

def_bin_vec_avx!(add_f32_avx, _mm256_add_ps, |a: f32, b: f32| a + b);
def_bin_vec_avx!(sub_f32_avx, _mm256_sub_ps, |a: f32, b: f32| a - b);
def_bin_vec_avx!(mul_f32_avx, _mm256_mul_ps, |a: f32, b: f32| a * b);
def_bin_vec_avx!(div_f32_avx, _mm256_div_ps, |a: f32, b: f32| a / b);
def_bin_scalar_avx!(add_scalar_f32_avx, _mm256_add_ps, |a: f32, b: f32| a + b);
def_bin_scalar_avx!(sub_scalar_f32_avx, _mm256_sub_ps, |a: f32, b: f32| a - b);
def_bin_scalar_avx!(mul_scalar_f32_avx, _mm256_mul_ps, |a: f32, b: f32| a * b);
def_bin_scalar_avx!(div_scalar_f32_avx, _mm256_div_ps, |a: f32, b: f32| a / b);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn relu_f32_avx(buf: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm256_loadu_ps(buf.add(i));
        let v1 = _mm256_loadu_ps(buf.add(i + 8));
        let v2 = _mm256_loadu_ps(buf.add(i + 16));
        let v3 = _mm256_loadu_ps(buf.add(i + 24));
        _mm256_storeu_ps(buf.add(i), _mm256_max_ps(v0, zero));
        _mm256_storeu_ps(buf.add(i + 8), _mm256_max_ps(v1, zero));
        _mm256_storeu_ps(buf.add(i + 16), _mm256_max_ps(v2, zero));
        _mm256_storeu_ps(buf.add(i + 24), _mm256_max_ps(v3, zero));
        i += 32;
    }
    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(buf.add(i));
        _mm256_storeu_ps(buf.add(i), _mm256_max_ps(v0, zero));
        i += 8;
    }
    while i < n {
        let v = *buf.add(i);
        *buf.add(i) = if v > 0.0 { v } else { 0.0 };
        i += 1;
    }
}

/// Same-shape elementwise f32 op (`out[i] = x[i] op y[i]`).  AVX1 uses the
/// exact per-element IEEE-754 operations of the scalar loop (no reassociation),
/// so results are bit-identical.
pub fn binary_f32(op: F32BinOp, x: &[f32], y: &[f32], out: &mut [f32]) {
    let n = out.len();
    debug_assert!(x.len() >= n && y.len() >= n);
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; all slices are alive and non-overlapping
            // by Rust's aliasing rules and have at least `n` elements.
            unsafe {
                let (xp, yp, op_ptr) = (x.as_ptr(), y.as_ptr(), out.as_mut_ptr());
                match op {
                    F32BinOp::Add => add_f32_avx(xp, yp, op_ptr, n),
                    F32BinOp::Sub => sub_f32_avx(xp, yp, op_ptr, n),
                    F32BinOp::Mul => mul_f32_avx(xp, yp, op_ptr, n),
                    F32BinOp::Div => div_f32_avx(xp, yp, op_ptr, n),
                }
            }
            return;
        }
    }
    match op {
        F32BinOp::Add => {
            for i in 0..n {
                out[i] = x[i] + y[i];
            }
        }
        F32BinOp::Sub => {
            for i in 0..n {
                out[i] = x[i] - y[i];
            }
        }
        F32BinOp::Mul => {
            for i in 0..n {
                out[i] = x[i] * y[i];
            }
        }
        F32BinOp::Div => {
            for i in 0..n {
                out[i] = x[i] / y[i];
            }
        }
    }
}

/// Elementwise f32 op with a broadcast scalar (`out[i] = x[i] op s`).
/// Add a shared 1-D bias vector to every row of `out` (row-major `rows x cols`)
/// in place.  Used as the fused epilogue of the affine/linear kernel so the
/// bias pass reads and writes the GEMM output while it is still hot in cache.
pub fn add_bias_rows_f32(out: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
    debug_assert!(out.len() >= rows * cols);
    debug_assert!(bias.len() >= cols);
    if rows == 0 || cols == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if cols >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX detected; `out` has rows*cols elements and `bias` has
            // at least cols; rows cover disjoint slices.
            unsafe {
                let o = out.as_mut_ptr();
                for r in 0..rows {
                    add_bias_row_avx(o.add(r * cols), bias.as_ptr(), cols);
                }
            }
            return;
        }
    }
    for r in 0..rows {
        let base = r * cols;
        for j in 0..cols {
            out[base + j] += bias[j];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn add_bias_row_avx(row: *mut f32, bias: *const f32, cols: usize) {
    use std::arch::x86_64::*;
    let mut j = 0usize;
    while j + 32 <= cols {
        let b0 = _mm256_loadu_ps(bias.add(j));
        let b1 = _mm256_loadu_ps(bias.add(j + 8));
        let b2 = _mm256_loadu_ps(bias.add(j + 16));
        let b3 = _mm256_loadu_ps(bias.add(j + 24));
        let o0 = _mm256_loadu_ps(row.add(j));
        let o1 = _mm256_loadu_ps(row.add(j + 8));
        let o2 = _mm256_loadu_ps(row.add(j + 16));
        let o3 = _mm256_loadu_ps(row.add(j + 24));
        _mm256_storeu_ps(row.add(j), _mm256_add_ps(o0, b0));
        _mm256_storeu_ps(row.add(j + 8), _mm256_add_ps(o1, b1));
        _mm256_storeu_ps(row.add(j + 16), _mm256_add_ps(o2, b2));
        _mm256_storeu_ps(row.add(j + 24), _mm256_add_ps(o3, b3));
        j += 32;
    }
    while j + 8 <= cols {
        let b = _mm256_loadu_ps(bias.add(j));
        let o = _mm256_loadu_ps(row.add(j));
        _mm256_storeu_ps(row.add(j), _mm256_add_ps(o, b));
        j += 8;
    }
    while j < cols {
        *row.add(j) = *row.add(j) + *bias.add(j);
        j += 1;
    }
}

pub fn scalar_f32(op: F32BinOp, x: &[f32], s: f32, out: &mut [f32]) {
    let n = out.len();
    debug_assert!(x.len() >= n);
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; slices are alive with at least `n` elements.
            unsafe {
                let (xp, op_ptr) = (x.as_ptr(), out.as_mut_ptr());
                match op {
                    F32BinOp::Add => add_scalar_f32_avx(xp, s, op_ptr, n),
                    F32BinOp::Sub => sub_scalar_f32_avx(xp, s, op_ptr, n),
                    F32BinOp::Mul => mul_scalar_f32_avx(xp, s, op_ptr, n),
                    F32BinOp::Div => div_scalar_f32_avx(xp, s, op_ptr, n),
                }
            }
            return;
        }
    }
    match op {
        F32BinOp::Add => {
            for i in 0..n {
                out[i] = x[i] + s;
            }
        }
        F32BinOp::Sub => {
            for i in 0..n {
                out[i] = x[i] - s;
            }
        }
        F32BinOp::Mul => {
            for i in 0..n {
                out[i] = x[i] * s;
            }
        }
        F32BinOp::Div => {
            for i in 0..n {
                out[i] = x[i] / s;
            }
        }
    }
}

/// In-place multiply: `buf[i] *= s`.
pub fn scale_f32_inplace(buf: &mut [f32], s: f32) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; `buf` is a valid mutable slice of `n`.
            unsafe {
                let ptr = buf.as_mut_ptr();
                let sv = s;
                // Reuse the AVX scalar loop in place: x and out are the same
                // allocation, which is safe because each 8-wide load completes
                // before the corresponding store and lanes are independent.
                mul_scalar_f32_avx(ptr, sv, ptr, n);
            }
            return;
        }
    }
    for v in buf.iter_mut() {
        *v *= s;
    }
}

/// In-place ReLU matching `if x > 0 { x } else { 0 }` (NaN -> +0).
pub fn relu_f32_inplace(buf: &mut [f32]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; `buf` is valid for `n` elements.
            unsafe {
                relu_f32_avx(buf.as_mut_ptr(), n);
            }
            return;
        }
    }
    for v in buf.iter_mut() {
        *v = if *v > 0.0 { *v } else { 0.0 };
    }
}

/// In-place ReLU backward matching `g * (x > 0 ? 1.0 : 0.0)` bit-for-bit:
/// positive inputs pass the gradient through unchanged; non-positive inputs
/// (including NaN) multiply by zero so signed zeros, infinities and NaNs
/// follow the same IEEE-754 results as the unfused compare/cast/mul path.
pub fn relu_backward_f32(x: &[f32], g: &[f32], out: &mut [f32]) {
    let n = out.len();
    debug_assert!(x.len() >= n && g.len() >= n);
    for i in 0..n {
        let xi = x[i];
        let gi = g[i];
        out[i] = if xi > 0.0 { gi } else { gi * 0.0 };
    }
}

// ---------------------------------------------------------------------------
// AVX1/scalar row kernels for softmax and normalisation (f32)
// ---------------------------------------------------------------------------

/// Pairwise horizontal sum of eight lanes, deterministic for a given input.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn hsum_f32x8(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_shuffle_ps(s, s, 0xB1);
    let sums = _mm_add_ps(s, shuf);
    let hi2 = _mm_unpackhi_ps(sums, sums);
    let sums = _mm_add_ss(sums, hi2);
    _mm_cvtss_f32(sums)
}

/// Eight-wide `2^k` for integral `kf` lanes already clamped to [-126, 127].
/// Only 256-bit floating-point ops and 128-bit integer ops are used (256-bit
/// integer shifts/adds are AVX2 and must never appear in an AVX1 kernel).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn pow2_f32x8(kf: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let ki = _mm256_cvtps_epi32(kf);
    let kips = _mm256_castsi256_ps(ki);
    let lo = _mm_castps_si128(_mm256_castps256_ps128(kips));
    let hi = _mm_castps_si128(_mm256_extractf128_ps(kips, 1));
    let bias = _mm_set1_epi32(127);
    let lo = _mm_slli_epi32(_mm_add_epi32(lo, bias), 23);
    let hi = _mm_slli_epi32(_mm_add_epi32(hi, bias), 23);
    _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_castsi128_ps(lo)),
        _mm_castsi128_ps(hi),
        1,
    )
}

/// Eight-wide f32 exponential with Cody-Waite range reduction and a degree-7
/// Taylor polynomial.  Matches [`fast_exp_f32`] closely (within a few ULP for
/// normal outputs and identical saturation to 0/INFINITY outside
/// [-103.97208, 88.72284]); NaN inputs propagate.  Only AVX1/SSE2 is used and
/// no FMA contraction is requested.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn exp_f32x8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let inf = _mm256_set1_ps(f32::INFINITY);
    let lo = _mm256_set1_ps(-103.972_08);
    let hi = _mm256_set1_ps(88.722_84);
    // NaN propagates because min/max return the second operand when unordered.
    let xc = _mm256_min_ps(hi, _mm256_max_ps(lo, x));
    let under = _mm256_cmp_ps::<_CMP_LE_OQ>(x, lo);
    let over = _mm256_cmp_ps::<_CMP_GE_OQ>(x, hi);

    // 1.5 * 2^23: adding/subtracting the magic constant rounds to nearest
    // integer for |v| < 2^22 (all our arguments are < 150).
    let magic = _mm256_set1_ps(12_582_912.0);
    let kf = _mm256_sub_ps(
        _mm256_add_ps(
            _mm256_mul_ps(xc, _mm256_set1_ps(1.442_695_040_888_963_4)),
            magic,
        ),
        magic,
    );
    let r = _mm256_sub_ps(
        _mm256_sub_ps(xc, _mm256_mul_ps(kf, _mm256_set1_ps(0.693_145_751_953_125))),
        _mm256_mul_ps(kf, _mm256_set1_ps(1.428_606_765_330_187e-6)),
    );
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0 / 720.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(0.5));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), one);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), one);

    // Normal outputs: exponent k clamped to [-126, 127].
    let kn = _mm256_min_ps(
        _mm256_max_ps(kf, _mm256_set1_ps(-126.0)),
        _mm256_set1_ps(127.0),
    );
    let y_normal = _mm256_mul_ps(p, pow2_f32x8(kn));
    // Subnormal outputs (k in [-150, -127]): 2^(k+64) * 2^-64.
    let ks = _mm256_min_ps(
        _mm256_max_ps(kf, _mm256_set1_ps(-150.0)),
        _mm256_set1_ps(-127.0),
    );
    let k1 = _mm256_add_ps(ks, _mm256_set1_ps(64.0));
    let scale2 = _mm256_set1_ps(f32::from_bits((63u32) << 23)); // 2^-64
    let y_sub = _mm256_mul_ps(_mm256_mul_ps(p, pow2_f32x8(k1)), scale2);
    let is_sub = _mm256_cmp_ps::<_CMP_LT_OQ>(kf, _mm256_set1_ps(-126.0));
    let mut y = _mm256_blendv_ps(y_normal, y_sub, is_sub);
    y = _mm256_blendv_ps(y, zero, under);
    y = _mm256_blendv_ps(y, inf, over);
    y
}

/// Scalar fallback for the softmax exp/sum pass; matches the historical
/// four-accumulator reduction order exactly.
fn softmax_exp_row_scalar(x: &[f32], dst: &mut [f32], m: f32) -> f32 {
    let n = x.len();
    let body = n - n % 4;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut j = 0usize;
    while j < body {
        let e0 = fast_exp_f32(x[j] - m);
        let e1 = fast_exp_f32(x[j + 1] - m);
        let e2 = fast_exp_f32(x[j + 2] - m);
        let e3 = fast_exp_f32(x[j + 3] - m);
        dst[j] = e0;
        dst[j + 1] = e1;
        dst[j + 2] = e2;
        dst[j + 3] = e3;
        s0 += e0;
        s1 += e1;
        s2 += e2;
        s3 += e3;
        j += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while j < n {
        let e = fast_exp_f32(x[j] - m);
        dst[j] = e;
        sum += e;
        j += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn softmax_exp_row_avx(x: &[f32], dst: &mut [f32], m: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mvec = _mm256_set1_ps(m);
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let e0 = exp_f32x8(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i)), mvec));
        let e1 = exp_f32x8(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8)), mvec));
        let e2 = exp_f32x8(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i + 16)), mvec));
        let e3 = exp_f32x8(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i + 24)), mvec));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), e0);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i + 8), e1);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i + 16), e2);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i + 24), e3);
        s0 = _mm256_add_ps(s0, e0);
        s1 = _mm256_add_ps(s1, e1);
        s2 = _mm256_add_ps(s2, e2);
        s3 = _mm256_add_ps(s3, e3);
        i += 32;
    }
    let mut sum = hsum_f32x8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    while i + 8 <= n {
        let e = exp_f32x8(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i)), mvec));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), e);
        sum += hsum_f32x8(e);
        i += 8;
    }
    while i < n {
        let e = fast_exp_f32(x[i] - m);
        dst[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

/// Compute `dst[j] = exp(x[j] - m)` for one softmax row and return the sum.
/// Uses the AVX1 eight-wide kernel when available and a scalar fallback with
/// the original reduction order otherwise.
pub fn softmax_exp_row_f32(x: &[f32], dst: &mut [f32], m: f32) -> f32 {
    let n = x.len();
    debug_assert!(dst.len() >= n);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && is_x86_feature_detected!("avx") {
            // SAFETY: AVX1 detected; both slices have at least `n` elements.
            return unsafe { softmax_exp_row_avx(x, dst, m) };
        }
    }
    softmax_exp_row_scalar(x, dst, m)
}

fn layer_norm_row_scalar(
    x: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    eps: f32,
    inv_group: f32,
) {
    let group = x.len();
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= group {
        a0 += x[i];
        a1 += x[i + 1];
        a2 += x[i + 2];
        a3 += x[i + 3];
        i += 4;
    }
    let mut mean = (a0 + a1) + (a2 + a3);
    while i < group {
        mean += x[i];
        i += 1;
    }
    mean *= inv_group;
    let mut v0 = 0.0f32;
    let mut v1 = 0.0f32;
    let mut v2 = 0.0f32;
    let mut v3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= group {
        let d0 = x[i] - mean;
        let d1 = x[i + 1] - mean;
        let d2 = x[i + 2] - mean;
        let d3 = x[i + 3] - mean;
        v0 += d0 * d0;
        v1 += d1 * d1;
        v2 += d2 * d2;
        v3 += d3 * d3;
        i += 4;
    }
    let mut var = (v0 + v1) + (v2 + v3);
    while i < group {
        let d = x[i] - mean;
        var += d * d;
        i += 1;
    }
    var *= inv_group;
    let inv = 1.0f32 / (var + eps).sqrt();
    match (w, b) {
        (Some(w), Some(b)) => {
            for i in 0..group {
                dst[i] = (x[i] - mean) * inv * w[i] + b[i];
            }
        }
        (Some(w), None) => {
            for i in 0..group {
                dst[i] = (x[i] - mean) * inv * w[i];
            }
        }
        (None, Some(b)) => {
            for i in 0..group {
                dst[i] = (x[i] - mean) * inv + b[i];
            }
        }
        (None, None) => {
            for i in 0..group {
                dst[i] = (x[i] - mean) * inv;
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn layer_norm_row_avx(
    x: &[f32],
    dst: &mut [f32],
    w: *const f32,
    b: *const f32,
    eps: f32,
    inv_group: f32,
) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let dp = dst.as_mut_ptr();
    // Pass 1: mean with four independent 8-lane accumulators.
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xp.add(i)));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xp.add(i + 8)));
        s2 = _mm256_add_ps(s2, _mm256_loadu_ps(xp.add(i + 16)));
        s3 = _mm256_add_ps(s3, _mm256_loadu_ps(xp.add(i + 24)));
        i += 32;
    }
    let mut sum = hsum_f32x8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    while i + 8 <= n {
        sum += hsum_f32x8(_mm256_loadu_ps(xp.add(i)));
        i += 8;
    }
    while i < n {
        sum += *xp.add(i);
        i += 1;
    }
    let mean = sum * inv_group;
    // Pass 2: biased variance around the computed mean.
    let mvec = _mm256_set1_ps(mean);
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = _mm256_setzero_ps();
    let mut v2 = _mm256_setzero_ps();
    let mut v3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mvec);
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 8)), mvec);
        let d2 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 16)), mvec);
        let d3 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 24)), mvec);
        v0 = _mm256_add_ps(v0, _mm256_mul_ps(d0, d0));
        v1 = _mm256_add_ps(v1, _mm256_mul_ps(d1, d1));
        v2 = _mm256_add_ps(v2, _mm256_mul_ps(d2, d2));
        v3 = _mm256_add_ps(v3, _mm256_mul_ps(d3, d3));
        i += 32;
    }
    let mut var_sum = hsum_f32x8(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mvec);
        var_sum += hsum_f32x8(_mm256_mul_ps(d, d));
        i += 8;
    }
    while i < n {
        let d = *xp.add(i) - mean;
        var_sum += d * d;
        i += 1;
    }
    let var = var_sum * inv_group;
    let inv = 1.0f32 / (var + eps).sqrt();
    let ivec = _mm256_set1_ps(inv);
    // Pass 3: normalise, then apply weight and bias in-place from L1.
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mvec);
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 8)), mvec);
        let d2 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 16)), mvec);
        let d3 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 24)), mvec);
        _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(d0, ivec));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(d1, ivec));
        _mm256_storeu_ps(dp.add(i + 16), _mm256_mul_ps(d2, ivec));
        _mm256_storeu_ps(dp.add(i + 24), _mm256_mul_ps(d3, ivec));
        i += 32;
    }
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mvec);
        _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(d, ivec));
        i += 8;
    }
    while i < n {
        *dp.add(i) = (*xp.add(i) - mean) * inv;
        i += 1;
    }
    if !w.is_null() {
        mul_f32_avx(dp, w, dp, n);
    }
    if !b.is_null() {
        add_f32_avx(dp, b, dp, n);
    }
}

/// One f32 LayerNorm row: mean/variance in f32, biased variance, then
/// `(x - mean) * inv * weight + bias`.  Dispatches to an AVX1 kernel for groups
/// of at least 32 elements when available and a scalar fallback otherwise.
pub fn layer_norm_row_f32(
    x: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    eps: f32,
    inv_group: f32,
) {
    debug_assert_eq!(x.len(), dst.len());
    debug_assert!(w.map_or(true, |s| s.len() == x.len()));
    debug_assert!(b.map_or(true, |s| s.len() == x.len()));
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if x.len() >= 32 && is_x86_feature_detected!("avx") {
            let wptr = w.map_or(std::ptr::null(), |s| s.as_ptr());
            let bptr = b.map_or(std::ptr::null(), |s| s.as_ptr());
            // SAFETY: AVX1 detected; slices are valid for x.len() elements.
            unsafe {
                layer_norm_row_avx(x, dst, wptr, bptr, eps, inv_group);
            }
            return;
        }
    }
    layer_norm_row_scalar(x, dst, w, b, eps, inv_group);
}

fn rms_norm_row_scalar(x: &[f32], dst: &mut [f32], w: Option<&[f32]>, eps: f32, inv_group: f32) {
    let group = x.len();
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= group {
        let d0 = x[i];
        let d1 = x[i + 1];
        let d2 = x[i + 2];
        let d3 = x[i + 3];
        a0 += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
        i += 4;
    }
    let mut ss = (a0 + a1) + (a2 + a3);
    while i < group {
        ss += x[i] * x[i];
        i += 1;
    }
    let inv = 1.0f32 / (ss * inv_group + eps).sqrt();
    match w {
        Some(w) => {
            for i in 0..group {
                dst[i] = x[i] * inv * w[i];
            }
        }
        None => {
            for i in 0..group {
                dst[i] = x[i] * inv;
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn rms_norm_row_avx(x: &[f32], dst: &mut [f32], w: *const f32, eps: f32, inv_group: f32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm256_loadu_ps(xp.add(i));
        let d1 = _mm256_loadu_ps(xp.add(i + 8));
        let d2 = _mm256_loadu_ps(xp.add(i + 16));
        let d3 = _mm256_loadu_ps(xp.add(i + 24));
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(d0, d0));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(d1, d1));
        s2 = _mm256_add_ps(s2, _mm256_mul_ps(d2, d2));
        s3 = _mm256_add_ps(s3, _mm256_mul_ps(d3, d3));
        i += 32;
    }
    let mut ss = hsum_f32x8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    while i + 8 <= n {
        let d = _mm256_loadu_ps(xp.add(i));
        ss += hsum_f32x8(_mm256_mul_ps(d, d));
        i += 8;
    }
    while i < n {
        ss += *xp.add(i) * *xp.add(i);
        i += 1;
    }
    let inv = 1.0f32 / (ss * inv_group + eps).sqrt();
    let ivec = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 32 <= n {
        _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), ivec));
        _mm256_storeu_ps(
            dp.add(i + 8),
            _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), ivec),
        );
        _mm256_storeu_ps(
            dp.add(i + 16),
            _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 16)), ivec),
        );
        _mm256_storeu_ps(
            dp.add(i + 24),
            _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 24)), ivec),
        );
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), ivec));
        i += 8;
    }
    while i < n {
        *dp.add(i) = *xp.add(i) * inv;
        i += 1;
    }
    if !w.is_null() {
        mul_f32_avx(dp, w, dp, n);
    }
}

/// One f32 RMSNorm row: sum of squares, then `x * inv * weight`, with AVX1
/// dispatch and scalar fallback.
pub fn rms_norm_row_f32(x: &[f32], dst: &mut [f32], w: Option<&[f32]>, eps: f32, inv_group: f32) {
    debug_assert_eq!(x.len(), dst.len());
    debug_assert!(w.map_or(true, |s| s.len() == x.len()));
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if x.len() >= 32 && is_x86_feature_detected!("avx") {
            let wptr = w.map_or(std::ptr::null(), |s| s.as_ptr());
            // SAFETY: AVX1 detected; slices are valid for x.len() elements.
            unsafe {
                rms_norm_row_avx(x, dst, wptr, eps, inv_group);
            }
            return;
        }
    }
    rms_norm_row_scalar(x, dst, w, eps, inv_group);
}

/// Cache-blocked transpose of a compact `[rows, cols]` view with strides
/// `[1, rows]` (source element `(i, j)` at `src[sbase + i + j*rows]`) into
/// destination row-major `[rows, cols]` at `dst[dbase + i*cols + j]`.
fn transpose_f32_blocked(
    src: &[f32],
    sbase: usize,
    dst: &mut [f32],
    dbase: usize,
    rows: usize,
    cols: usize,
) {
    const TILE: usize = 16;
    debug_assert!(sbase + rows * cols <= src.len());
    debug_assert!(dbase + rows * cols <= dst.len());
    // SAFETY: bounds asserted above; every (i, j) writes a unique element.
    unsafe {
        let sp = src.as_ptr().add(sbase);
        let dp = dst.as_mut_ptr().add(dbase);
        let mut jb = 0usize;
        while jb < cols {
            let j1 = (jb + TILE).min(cols);
            let mut ib = 0usize;
            while ib < rows {
                let i1 = (ib + TILE).min(rows);
                let mut j = jb;
                while j < j1 {
                    let sr = sp.add(j * rows);
                    let mut i = ib;
                    while i < i1 {
                        *dp.add(i * cols + j) = *sr.add(i);
                        i += 1;
                    }
                    j += 1;
                }
                ib += TILE;
            }
            jb += TILE;
        }
    }
}

/// Cache-blocked transpose of a `[rows, cols]` view with source leading
/// dimension `ld` (`ld >= rows`): source element `(i, j)` is at
/// `src[sbase + i + j*ld]`; destination is compact row-major `[rows, cols]` at
/// `dst[dbase + i*cols + j]`.  Used for transposed head views that are slices
/// of a wider matrix (for example a `[S, Dh]` block inside `[S, H*Dh]`).
fn transpose_f32_blocked_ld(
    src: &[f32],
    sbase: usize,
    dst: &mut [f32],
    dbase: usize,
    rows: usize,
    cols: usize,
    ld: usize,
) {
    const TILE: usize = 16;
    debug_assert!(rows <= ld);
    debug_assert!(sbase + (cols.saturating_sub(1)) * ld + rows <= src.len());
    debug_assert!(dbase + rows * cols <= dst.len());
    // SAFETY: bounds asserted above; every (i, j) writes a unique element.
    unsafe {
        let sp = src.as_ptr().add(sbase);
        let dp = dst.as_mut_ptr().add(dbase);
        let mut jb = 0usize;
        while jb < cols {
            let j1 = (jb + TILE).min(cols);
            let mut ib = 0usize;
            while ib < rows {
                let i1 = (ib + TILE).min(rows);
                let mut j = jb;
                while j < j1 {
                    let sr = sp.add(j * ld);
                    let mut i = ib;
                    while i < i1 {
                        *dp.add(i * cols + j) = *sr.add(i);
                        i += 1;
                    }
                    j += 1;
                }
                ib += TILE;
            }
            jb += TILE;
        }
    }
}

/// Gather an f32 view described by `shape`/`strides` (base `offset` inside
/// `src`) into row-major `dst` (`dst.len() == numel`).
///
/// Fast paths cover the layouts produced by attention permutes/transposes:
/// an innermost stride of 1 copies contiguous rows, compact batched 2-D
/// transposes (strides `[1, rows]`) and leading-dimension batched transposes
/// (strides `[..., 1, ld]`, `ld >= rows`) use a cache-blocked transpose.  Any
/// other layout falls back to a generic multi-index loop.
pub fn gather_f32(src: &[f32], offset: usize, shape: &[usize], strides: &[usize], dst: &mut [f32]) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let ndim = shape.len();
    // Validate the highest accessed offset once; malformed views fall back to
    // the bounds-checked generic loop (which panics deterministically).
    let mut max_off = offset;
    let mut valid = offset < src.len();
    if valid {
        for d in 0..ndim {
            let span = (shape[d] - 1).saturating_mul(strides[d]);
            match max_off.checked_add(span) {
                Some(v) if v < src.len() => max_off = v,
                _ => {
                    valid = false;
                    break;
                }
            }
        }
    }
    if valid {
        // Broadcast of a single element (all strides zero, including rank 0):
        // fill directly instead of walking the generic multi-index loop.
        if strides.iter().all(|&s| s == 0) {
            dst.fill(src[offset]);
            return;
        }
        if ndim == 0 {
            dst[0] = src[offset];
            return;
        }
        // Innermost stride 1: every prefix row is a contiguous memcpy.
        if strides[ndim - 1] == 1 {
            let inner = shape[ndim - 1];
            let rows = n / inner;
            let prefix_ndim = ndim - 1;
            let mut idx = vec![0usize; prefix_ndim];
            for r in 0..rows {
                let mut cur = offset;
                for d in 0..prefix_ndim {
                    cur += idx[d] * strides[d];
                }
                // SAFETY: validated max_off bounds this row inside `src`, and
                // row `r` lies inside `dst` because rows * inner == n.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().add(cur),
                        dst.as_mut_ptr().add(r * inner),
                        inner,
                    );
                }
                for d in (0..prefix_ndim).rev() {
                    idx[d] += 1;
                    if idx[d] < shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            return;
        }
        // Batched 2-D transpose: shape [..., rows, cols], strides
        // [..., 1, rows], with contiguous batch prefixes.
        if ndim >= 2 && strides[ndim - 2] == 1 && strides[ndim - 1] == shape[ndim - 2] {
            let rows = shape[ndim - 2];
            let cols = shape[ndim - 1];
            let batch_stride = rows * cols;
            let prefix_ndim = ndim - 2;
            let mut batch = 1usize;
            let mut contiguous = true;
            for d in 0..prefix_ndim {
                batch *= shape[d];
            }
            let mut expect = batch_stride;
            for d in (0..prefix_ndim).rev() {
                if strides[d] != expect {
                    contiguous = false;
                    break;
                }
                expect = match expect.checked_mul(shape[d]) {
                    Some(v) => v,
                    None => {
                        contiguous = false;
                        break;
                    }
                };
            }
            if contiguous {
                for b in 0..batch {
                    let sbase = offset + b * batch_stride;
                    let dbase = b * batch_stride;
                    transpose_f32_blocked(src, sbase, dst, dbase, rows, cols);
                }
                return;
            }
        }
        // Batched 2-D transpose with a wider source leading dimension, e.g. a
        // transposed `[S, Dh]` head view inside a `[S, H*Dh]` projection.
        // Shape `[..., rows, cols]`, strides `[..., 1, ld]` with `ld >= rows`;
        // each batch prefix (arbitrary strides) writes a contiguous block.
        if ndim >= 2 && strides[ndim - 2] == 1 {
            let rows = shape[ndim - 2];
            let cols = shape[ndim - 1];
            let ld = strides[ndim - 1];
            if rows > 0 && cols > 0 && ld >= rows {
                let prefix_ndim = ndim - 2;
                let mut batch = 1usize;
                for d in 0..prefix_ndim {
                    batch *= shape[d];
                }
                let mat = rows * cols;
                let mut idx = vec![0usize; prefix_ndim];
                for b in 0..batch {
                    let mut sbase = offset;
                    for d in 0..prefix_ndim {
                        sbase += idx[d] * strides[d];
                    }
                    transpose_f32_blocked_ld(src, sbase, dst, b * mat, rows, cols, ld);
                    for d in (0..prefix_ndim).rev() {
                        idx[d] += 1;
                        if idx[d] < shape[d] {
                            break;
                        }
                        idx[d] = 0;
                    }
                }
                return;
            }
        }
    }
    // Generic multi-index gather.
    let mut idx = vec![0usize; ndim];
    for flat in 0..n {
        let mut off = offset;
        for d in 0..ndim {
            off += idx[d] * strides[d];
        }
        dst[flat] = src[off];
        for d in (0..ndim).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// Scalar dot product for f32 slices of equal length.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// AVX1 dot product selected at run time.  Uses four 8-lane accumulators and
/// separate mul/add instructions (no FMA contraction).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn dot_f32_avx_unchecked(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = _mm256_loadu_ps(pa.add(i));
        let b0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));
        let a1 = _mm256_loadu_ps(pa.add(i + 8));
        let b1 = _mm256_loadu_ps(pb.add(i + 8));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, b1));
        let a2 = _mm256_loadu_ps(pa.add(i + 16));
        let b2 = _mm256_loadu_ps(pb.add(i + 16));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(a2, b2));
        let a3 = _mm256_loadu_ps(pa.add(i + 24));
        let b3 = _mm256_loadu_ps(pb.add(i + 24));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(a3, b3));
        i += 32;
    }
    while i + 8 <= n {
        let av = _mm256_loadu_ps(pa.add(i));
        let bv = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(av, bv));
        i += 8;
    }
    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum = _mm256_add_ps(sum01, sum23);
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let v = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(v);
    let sums = _mm_add_ps(v, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

/// Dot product dispatching to AVX1 when the CPU supports it.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if a.len() >= 32 && is_x86_feature_detected!("avx") {
            // SAFETY: feature detected at run time and pointers/lengths come
            // from two live slices of at least `n` elements.
            return unsafe { dot_f32_avx_unchecked(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// AXPY helper used by tiled kernels.
#[inline]
pub fn axpy_f32_scalar(alpha: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * *xi;
    }
}

// ---------------------------------------------------------------------------
// Reusable work-sharing thread pool
// ---------------------------------------------------------------------------

type Job = Arc<dyn Fn(usize) + Send + Sync + 'static>;

struct PoolState {
    job: Option<Job>,
    remaining: usize,
    busy: bool,
}

struct ThreadPool {
    state: Mutex<PoolState>,
    /// One wake-up condvar per worker.  A dispatch only signals the workers
    /// that actually participate in the job, so idle workers stay parked and
    /// do not compete for CPU with the active math threads.
    worker_cvs: Vec<Condvar>,
    done_cv: Condvar,
    generation: AtomicU64,
    /// Number of participants in the current job, written before `generation`
    /// is bumped and read by workers after observing the generation change.
    participants: AtomicUsize,
    /// Number of participating workers that have not yet finished the current
    /// job.  The dispatching thread spins on this counter instead of sleeping
    /// on a condvar, avoiding an OS wake-up on the critical path.
    remaining: AtomicUsize,
    /// Per-worker "currently parked on its condvar" flags, guarded by `state`
    /// so the dispatcher only issues a condvar notification when needed.
    sleeping: Vec<AtomicBool>,
    workers: AtomicUsize,
}

fn lock_state(m: &Mutex<PoolState>) -> std::sync::MutexGuard<'_, PoolState> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_state<'a>(
    cv: &Condvar,
    g: std::sync::MutexGuard<'a, PoolState>,
) -> std::sync::MutexGuard<'a, PoolState> {
    match cv.wait(g) {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Number of CPU worker threads used by tensor kernels.  Honours
/// `NYXO_NUM_THREADS` (a positive integer) and otherwise uses the logical CPU
/// count reported by the operating system.
pub fn configured_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let env = std::env::var("NYXO_NUM_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        env.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
    })
}

fn pool() -> &'static Arc<ThreadPool> {
    static POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let planned = configured_threads().saturating_sub(1);
        let p = Arc::new(ThreadPool {
            state: Mutex::new(PoolState {
                job: None,
                remaining: 0,
                busy: false,
            }),
            worker_cvs: (0..planned).map(|_| Condvar::new()).collect(),
            done_cv: Condvar::new(),
            generation: AtomicU64::new(0),
            participants: AtomicUsize::new(1),
            remaining: AtomicUsize::new(0),
            sleeping: (0..planned).map(|_| AtomicBool::new(false)).collect(),
            workers: AtomicUsize::new(planned),
        });
        for idx in 0..planned {
            let pc = Arc::clone(&p);
            let spawned = std::thread::Builder::new()
                .name(format!("nyx-tensor-{}", idx + 1))
                .spawn(move || worker_loop(pc, idx + 1));
            if spawned.is_err() {
                p.workers.fetch_sub(1, Ordering::Relaxed);
            }
        }
        p
    })
}

/// Workers spin briefly before parking on the condvar.  A hot pool avoids the
/// OS wake-up cost for back-to-back dispatches inside a single op (GEMM pack +
/// compute, batched matmul, attention) and across repeated calls; when idle for
/// longer than the window they park and consume no CPU.  Workers that are not
/// selected for a job park immediately instead of spinning, so a 2- or
/// 4-thread dispatch never burns CPU on the remaining pool threads.
const WORKER_SPIN_WINDOW: std::time::Duration = std::time::Duration::from_micros(100);
/// The dispatching thread spins this long for its helpers, then parks on the
/// condvar instead of burning CPU on the tail of long jobs.
const DISPATCHER_SPIN_WINDOW: std::time::Duration = std::time::Duration::from_micros(100);

fn worker_loop(pool: Arc<ThreadPool>, id: usize) {
    let idx = id - 1;
    let mut seen = 0u64;
    'outer: loop {
        let mut deadline = std::time::Instant::now() + WORKER_SPIN_WINDOW;
        loop {
            let g = pool.generation.load(Ordering::Acquire);
            if g != seen {
                seen = g;
                if id < pool.participants.load(Ordering::Relaxed) {
                    break;
                }
                // Not selected for this job: park right away for the next one.
                deadline = std::time::Instant::now();
            }
            if std::time::Instant::now() >= deadline {
                let mut st = lock_state(&pool.state);
                pool.sleeping[idx].store(true, Ordering::Release);
                while pool.generation.load(Ordering::Acquire) == seen {
                    st = wait_state(&pool.worker_cvs[idx], st);
                }
                pool.sleeping[idx].store(false, Ordering::Relaxed);
                drop(st);
                continue 'outer;
            }
            let mut spins = 0u32;
            while spins < 256 {
                if pool.generation.load(Ordering::Acquire) != seen {
                    break;
                }
                spins += 1;
                std::hint::spin_loop();
            }
        }
        let job = {
            let st = lock_state(&pool.state);
            match st.job.clone() {
                Some(j) => j,
                None => continue 'outer,
            }
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(id)));
        pool.remaining.fetch_sub(1, Ordering::AcqRel);
        let mut st = lock_state(&pool.state);
        if st.remaining > 0 {
            st.remaining -= 1;
            if st.remaining == 0 {
                st.busy = false;
                pool.done_cv.notify_all();
            }
        }
    }
}

fn dispatch_pool(threads: usize, job: Job) {
    let p = pool();
    let capacity = p.workers.load(Ordering::Relaxed).saturating_add(1);
    let participants = threads.min(capacity).max(1);
    if participants <= 1 {
        job(0);
        return;
    }
    let mut st = lock_state(&p.state);
    while st.busy {
        st = wait_state(&p.done_cv, st);
    }
    st.busy = true;
    st.remaining = participants - 1;
    st.job = Some(Arc::clone(&job));
    p.remaining.store(participants - 1, Ordering::Release);
    p.participants.store(participants, Ordering::Relaxed);
    p.generation.fetch_add(1, Ordering::Release);
    for idx in 0..participants - 1 {
        if p.sleeping[idx].load(Ordering::Relaxed) {
            p.worker_cvs[idx].notify_one();
        }
    }
    drop(st);

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(0))).is_err();

    // Spin briefly for the helpers to finish (hot path for short parallel
    // regions such as per-row kernels), then park on the condvar so long jobs
    // do not waste the caller's core while waiting for the tail.
    let deadline = std::time::Instant::now() + DISPATCHER_SPIN_WINDOW;
    while p.remaining.load(Ordering::Acquire) != 0 {
        if std::time::Instant::now() >= deadline {
            break;
        }
        std::hint::spin_loop();
    }
    let mut st = lock_state(&p.state);
    while st.busy {
        st = wait_state(&p.done_cv, st);
    }
    st.job = None;
    drop(st);
    if panicked {
        panic!("nyx_tensor parallel job panicked");
    }
}

/// Run `f(task)` for `task` in `0..n_tasks` across at most `threads` threads.
/// Tasks are claimed dynamically from a shared atomic counter, so uneven tile
/// costs balance automatically.  The caller blocks until every task finishes,
/// which also keeps borrowed closure captures valid for the whole call.
pub fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, threads: usize, f: F) {
    if n_tasks == 0 {
        return;
    }
    let threads = threads.max(1).min(n_tasks);
    if threads == 1 {
        for t in 0..n_tasks {
            f(t);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    // SAFETY: `dispatch_pool` does not return until all workers have finished,
    // so the borrowed closure outlives every use of the erased reference.
    let f_dyn: &(dyn Fn(usize) + Sync) = &f;
    let f_static: &'static (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(f_dyn) };
    let job: Job = Arc::new(move |_wid: usize| loop {
        let t = next.fetch_add(1, Ordering::Relaxed);
        if t >= n_tasks {
            break;
        }
        f_static(t);
    });
    dispatch_pool(threads, job);
}

// ---------------------------------------------------------------------------
// Native f32 GEMM: packed B panels + 4x16 AVX1 register-blocked microkernels
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SendConstF32(*const f32);
// SAFETY: the pointee is an immutable slice that outlives the synchronous job.
unsafe impl Send for SendConstF32 {}
unsafe impl Sync for SendConstF32 {}
impl SendConstF32 {
    #[inline]
    fn get(self) -> *const f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendMutF32(*mut f32);
// SAFETY: workers write disjoint row blocks of the output buffer.
unsafe impl Send for SendMutF32 {}
unsafe impl Sync for SendMutF32 {}
impl SendMutF32 {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Multiply a 4-row by 16-column tile.  `b` points at a packed panel with row
/// stride `bs` (16 for packed panels); `c` has row stride `cs`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn micro_4x16_avx1(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    k: usize,
    bs: usize,
    cs: usize,
) {
    use std::arch::x86_64::*;
    let a1 = a.add(k);
    let a2 = a.add(2 * k);
    let a3 = a.add(3 * k);
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut bp = b;
    let mut p = 0usize;
    while p + 2 <= k {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        let av0 = _mm256_broadcast_ss(&*a.add(p));
        c00 = _mm256_add_ps(c00, _mm256_mul_ps(av0, b0));
        c01 = _mm256_add_ps(c01, _mm256_mul_ps(av0, b1));
        let av1 = _mm256_broadcast_ss(&*a1.add(p));
        c10 = _mm256_add_ps(c10, _mm256_mul_ps(av1, b0));
        c11 = _mm256_add_ps(c11, _mm256_mul_ps(av1, b1));
        let av2 = _mm256_broadcast_ss(&*a2.add(p));
        c20 = _mm256_add_ps(c20, _mm256_mul_ps(av2, b0));
        c21 = _mm256_add_ps(c21, _mm256_mul_ps(av2, b1));
        let av3 = _mm256_broadcast_ss(&*a3.add(p));
        c30 = _mm256_add_ps(c30, _mm256_mul_ps(av3, b0));
        c31 = _mm256_add_ps(c31, _mm256_mul_ps(av3, b1));
        let bp1 = bp.add(bs);
        let b0 = _mm256_loadu_ps(bp1);
        let b1 = _mm256_loadu_ps(bp1.add(8));
        let p1 = p + 1;
        let av0 = _mm256_broadcast_ss(&*a.add(p1));
        c00 = _mm256_add_ps(c00, _mm256_mul_ps(av0, b0));
        c01 = _mm256_add_ps(c01, _mm256_mul_ps(av0, b1));
        let av1 = _mm256_broadcast_ss(&*a1.add(p1));
        c10 = _mm256_add_ps(c10, _mm256_mul_ps(av1, b0));
        c11 = _mm256_add_ps(c11, _mm256_mul_ps(av1, b1));
        let av2 = _mm256_broadcast_ss(&*a2.add(p1));
        c20 = _mm256_add_ps(c20, _mm256_mul_ps(av2, b0));
        c21 = _mm256_add_ps(c21, _mm256_mul_ps(av2, b1));
        let av3 = _mm256_broadcast_ss(&*a3.add(p1));
        c30 = _mm256_add_ps(c30, _mm256_mul_ps(av3, b0));
        c31 = _mm256_add_ps(c31, _mm256_mul_ps(av3, b1));
        bp = bp1.add(bs);
        p += 2;
    }
    if p < k {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        let av0 = _mm256_broadcast_ss(&*a.add(p));
        c00 = _mm256_add_ps(c00, _mm256_mul_ps(av0, b0));
        c01 = _mm256_add_ps(c01, _mm256_mul_ps(av0, b1));
        let av1 = _mm256_broadcast_ss(&*a1.add(p));
        c10 = _mm256_add_ps(c10, _mm256_mul_ps(av1, b0));
        c11 = _mm256_add_ps(c11, _mm256_mul_ps(av1, b1));
        let av2 = _mm256_broadcast_ss(&*a2.add(p));
        c20 = _mm256_add_ps(c20, _mm256_mul_ps(av2, b0));
        c21 = _mm256_add_ps(c21, _mm256_mul_ps(av2, b1));
        let av3 = _mm256_broadcast_ss(&*a3.add(p));
        c30 = _mm256_add_ps(c30, _mm256_mul_ps(av3, b0));
        c31 = _mm256_add_ps(c31, _mm256_mul_ps(av3, b1));
    }
    _mm256_storeu_ps(c, c00);
    _mm256_storeu_ps(c.add(8), c01);
    _mm256_storeu_ps(c.add(cs), c10);
    _mm256_storeu_ps(c.add(cs + 8), c11);
    _mm256_storeu_ps(c.add(2 * cs), c20);
    _mm256_storeu_ps(c.add(2 * cs + 8), c21);
    _mm256_storeu_ps(c.add(3 * cs), c30);
    _mm256_storeu_ps(c.add(3 * cs + 8), c31);
}

/// Multiply a 6-row by 16-column tile.  Twelve accumulator registers plus two
/// packed-B vectors and one broadcast leave one YMM register free on AVX1,
/// increasing B-register reuse by 50% over the 4x16 tile while preserving the
/// same left-to-right k accumulation order per output element.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn micro_6x16_avx1(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    k: usize,
    bs: usize,
    cs: usize,
) {
    use std::arch::x86_64::*;
    let a1 = a.add(k);
    let a2 = a.add(2 * k);
    let a3 = a.add(3 * k);
    let a4 = a.add(4 * k);
    let a5 = a.add(5 * k);
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();
    let mut bp = b;
    let mut p = 0usize;
    while p + 2 <= k {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        let av = _mm256_broadcast_ss(&*a.add(p));
        c00 = _mm256_add_ps(c00, _mm256_mul_ps(av, b0));
        c01 = _mm256_add_ps(c01, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a1.add(p));
        c10 = _mm256_add_ps(c10, _mm256_mul_ps(av, b0));
        c11 = _mm256_add_ps(c11, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a2.add(p));
        c20 = _mm256_add_ps(c20, _mm256_mul_ps(av, b0));
        c21 = _mm256_add_ps(c21, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a3.add(p));
        c30 = _mm256_add_ps(c30, _mm256_mul_ps(av, b0));
        c31 = _mm256_add_ps(c31, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a4.add(p));
        c40 = _mm256_add_ps(c40, _mm256_mul_ps(av, b0));
        c41 = _mm256_add_ps(c41, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a5.add(p));
        c50 = _mm256_add_ps(c50, _mm256_mul_ps(av, b0));
        c51 = _mm256_add_ps(c51, _mm256_mul_ps(av, b1));

        let bp1 = bp.add(bs);
        let b0 = _mm256_loadu_ps(bp1);
        let b1 = _mm256_loadu_ps(bp1.add(8));
        let p1 = p + 1;
        let av = _mm256_broadcast_ss(&*a.add(p1));
        c00 = _mm256_add_ps(c00, _mm256_mul_ps(av, b0));
        c01 = _mm256_add_ps(c01, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a1.add(p1));
        c10 = _mm256_add_ps(c10, _mm256_mul_ps(av, b0));
        c11 = _mm256_add_ps(c11, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a2.add(p1));
        c20 = _mm256_add_ps(c20, _mm256_mul_ps(av, b0));
        c21 = _mm256_add_ps(c21, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a3.add(p1));
        c30 = _mm256_add_ps(c30, _mm256_mul_ps(av, b0));
        c31 = _mm256_add_ps(c31, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a4.add(p1));
        c40 = _mm256_add_ps(c40, _mm256_mul_ps(av, b0));
        c41 = _mm256_add_ps(c41, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a5.add(p1));
        c50 = _mm256_add_ps(c50, _mm256_mul_ps(av, b0));
        c51 = _mm256_add_ps(c51, _mm256_mul_ps(av, b1));
        bp = bp1.add(bs);
        p += 2;
    }
    if p < k {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        let av = _mm256_broadcast_ss(&*a.add(p));
        c00 = _mm256_add_ps(c00, _mm256_mul_ps(av, b0));
        c01 = _mm256_add_ps(c01, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a1.add(p));
        c10 = _mm256_add_ps(c10, _mm256_mul_ps(av, b0));
        c11 = _mm256_add_ps(c11, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a2.add(p));
        c20 = _mm256_add_ps(c20, _mm256_mul_ps(av, b0));
        c21 = _mm256_add_ps(c21, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a3.add(p));
        c30 = _mm256_add_ps(c30, _mm256_mul_ps(av, b0));
        c31 = _mm256_add_ps(c31, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a4.add(p));
        c40 = _mm256_add_ps(c40, _mm256_mul_ps(av, b0));
        c41 = _mm256_add_ps(c41, _mm256_mul_ps(av, b1));
        let av = _mm256_broadcast_ss(&*a5.add(p));
        c50 = _mm256_add_ps(c50, _mm256_mul_ps(av, b0));
        c51 = _mm256_add_ps(c51, _mm256_mul_ps(av, b1));
    }
    _mm256_storeu_ps(c, c00);
    _mm256_storeu_ps(c.add(8), c01);
    _mm256_storeu_ps(c.add(cs), c10);
    _mm256_storeu_ps(c.add(cs + 8), c11);
    _mm256_storeu_ps(c.add(2 * cs), c20);
    _mm256_storeu_ps(c.add(2 * cs + 8), c21);
    _mm256_storeu_ps(c.add(3 * cs), c30);
    _mm256_storeu_ps(c.add(3 * cs + 8), c31);
    _mm256_storeu_ps(c.add(4 * cs), c40);
    _mm256_storeu_ps(c.add(4 * cs + 8), c41);
    _mm256_storeu_ps(c.add(5 * cs), c50);
    _mm256_storeu_ps(c.add(5 * cs + 8), c51);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn micro_1x16_avx1(a: *const f32, b: *const f32, c: *mut f32, k: usize, bs: usize) {
    use std::arch::x86_64::*;
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut bp = b;
    for p in 0..k {
        let av = _mm256_broadcast_ss(&*a.add(p));
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        c0 = _mm256_add_ps(c0, _mm256_mul_ps(av, b0));
        c1 = _mm256_add_ps(c1, _mm256_mul_ps(av, b1));
        bp = bp.add(bs);
    }
    _mm256_storeu_ps(c, c0);
    _mm256_storeu_ps(c.add(8), c1);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn micro_4x8_avx1(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    k: usize,
    bs: usize,
    cs: usize,
) {
    use std::arch::x86_64::*;
    let a1 = a.add(k);
    let a2 = a.add(2 * k);
    let a3 = a.add(3 * k);
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut c2 = _mm256_setzero_ps();
    let mut c3 = _mm256_setzero_ps();
    let mut bp = b;
    for p in 0..k {
        let b0 = _mm256_loadu_ps(bp);
        c0 = _mm256_add_ps(c0, _mm256_mul_ps(_mm256_broadcast_ss(&*a.add(p)), b0));
        c1 = _mm256_add_ps(c1, _mm256_mul_ps(_mm256_broadcast_ss(&*a1.add(p)), b0));
        c2 = _mm256_add_ps(c2, _mm256_mul_ps(_mm256_broadcast_ss(&*a2.add(p)), b0));
        c3 = _mm256_add_ps(c3, _mm256_mul_ps(_mm256_broadcast_ss(&*a3.add(p)), b0));
        bp = bp.add(bs);
    }
    _mm256_storeu_ps(c, c0);
    _mm256_storeu_ps(c.add(cs), c1);
    _mm256_storeu_ps(c.add(2 * cs), c2);
    _mm256_storeu_ps(c.add(3 * cs), c3);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn micro_1x8_avx1(a: *const f32, b: *const f32, c: *mut f32, k: usize, bs: usize) {
    use std::arch::x86_64::*;
    let mut c0 = _mm256_setzero_ps();
    let mut bp = b;
    for p in 0..k {
        let av = _mm256_broadcast_ss(&*a.add(p));
        c0 = _mm256_add_ps(c0, _mm256_mul_ps(av, _mm256_loadu_ps(bp)));
        bp = bp.add(bs);
    }
    _mm256_storeu_ps(c, c0);
}

/// Scalar 4x16 microkernel preserving left-to-right k accumulation.  Used on
/// CPUs without AVX.
#[inline]
unsafe fn micro_4x16_scalar(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    k: usize,
    bs: usize,
    cs: usize,
) {
    let mut acc = [[0.0f32; 16]; 4];
    let mut bp = b;
    for p in 0..k {
        let av = [
            *a.add(p),
            *a.add(k + p),
            *a.add(2 * k + p),
            *a.add(3 * k + p),
        ];
        for j in 0..16 {
            let bv = *bp.add(j);
            acc[0][j] += av[0] * bv;
            acc[1][j] += av[1] * bv;
            acc[2][j] += av[2] * bv;
            acc[3][j] += av[3] * bv;
        }
        bp = bp.add(bs);
    }
    for r in 0..4 {
        for j in 0..16 {
            *c.add(r * cs + j) = acc[r][j];
        }
    }
}

unsafe fn micro_1x16_scalar(a: *const f32, b: *const f32, c: *mut f32, k: usize, bs: usize) {
    let mut acc = [0.0f32; 16];
    let mut bp = b;
    for p in 0..k {
        let av = *a.add(p);
        for j in 0..16 {
            acc[j] += av * *bp.add(j);
        }
        bp = bp.add(bs);
    }
    for j in 0..16 {
        *c.add(j) = acc[j];
    }
}

unsafe fn gemm_f32_task(
    a: *const f32,
    b: *const f32,
    packed_b: *const f32,
    c: *mut f32,
    k: usize,
    n: usize,
    n_full: usize,
    row_start: usize,
    row_end: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let use_avx = is_x86_feature_detected!("avx");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let use_avx = false;

    // Packed full 16-column panels: B rows are contiguous (stride 16), so the
    // microkernel streams sequentially through L1 instead of striding by `n`.
    let panels = n_full / 16;
    for jp in 0..panels {
        let bp = packed_b.add(jp * k * 16);
        let j0 = jp * 16;
        let mut i = row_start;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if use_avx {
            while i + 6 <= row_end {
                micro_6x16_avx1(a.add(i * k), bp, c.add(i * n + j0), k, 16, n);
                i += 6;
            }
            while i + 4 <= row_end {
                micro_4x16_avx1(a.add(i * k), bp, c.add(i * n + j0), k, 16, n);
                i += 4;
            }
            while i < row_end {
                micro_1x16_avx1(a.add(i * k), bp, c.add(i * n + j0), k, 16);
                i += 1;
            }
        }
        if !use_avx || cfg!(not(any(target_arch = "x86", target_arch = "x86_64"))) {
            while i + 4 <= row_end {
                micro_4x16_scalar(a.add(i * k), bp, c.add(i * n + j0), k, 16, n);
                i += 4;
            }
            while i < row_end {
                micro_1x16_scalar(a.add(i * k), bp, c.add(i * n + j0), k, 16);
                i += 1;
            }
        }
    }

    let mut j0 = n_full;
    if j0 + 8 <= n {
        let bp = b.add(j0);
        let mut i = row_start;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if use_avx {
            while i + 4 <= row_end {
                micro_4x8_avx1(a.add(i * k), bp, c.add(i * n + j0), k, n, n);
                i += 4;
            }
            while i < row_end {
                micro_1x8_avx1(a.add(i * k), bp, c.add(i * n + j0), k, n);
                i += 1;
            }
        }
        if !use_avx || cfg!(not(any(target_arch = "x86", target_arch = "x86_64"))) {
            for i in row_start..row_end {
                for j in 0..8 {
                    let mut s = 0.0f32;
                    for p in 0..k {
                        s += *a.add(i * k + p) * *b.add(p * n + j0 + j);
                    }
                    *c.add(i * n + j0 + j) = s;
                }
            }
        }
        j0 += 8;
    }
    // Scalar column tails.
    while j0 < n {
        for i in row_start..row_end {
            let mut s = 0.0f32;
            for p in 0..k {
                s += *a.add(i * k + p) * *b.add(p * n + j0);
            }
            *c.add(i * n + j0) = s;
        }
        j0 += 1;
    }
}

/// Pack the full 16-column panels of `b` (k x n row-major) into a panel-major
/// buffer of `k * n_full` floats: panel `jp` holds rows `p` with 16 contiguous
/// columns, so microkernels stream sequentially through each panel.
fn pack_b_panels_into(b: &[f32], k: usize, n: usize, n_full: usize, packed: &mut [f32]) {
    let panels = n_full / 16;
    for jp in 0..panels {
        let dst = &mut packed[jp * k * 16..(jp + 1) * k * 16];
        let src_col = jp * 16;
        for p in 0..k {
            let s = p * n + src_col;
            dst[p * 16..p * 16 + 16].copy_from_slice(&b[s..s + 16]);
        }
    }
}

/// Pack a logically transposed `k x n` matrix into the same panel-major
/// layout as [`pack_b_panels_f32`].  `src` is the underlying dense `n x k`
/// row-major buffer, so `B[p, j] = src[j * k + p]`.
pub fn pack_b_panels_transposed_f32(src: &[f32], k: usize, n: usize) -> Vec<f32> {
    debug_assert!(src.len() >= k * n);
    let n_full = (n / 16) * 16;
    let panels = n_full / 16;
    if panels == 0 || k == 0 {
        return Vec::new();
    }
    let mut packed = vec![0.0f32; n_full * k];
    let sptr = SendConstF32(src.as_ptr());
    let pptr = SendMutF32(packed.as_mut_ptr());
    let pack_threads = if n_full * k >= 65_536 {
        configured_threads().min(panels).max(1)
    } else {
        1
    };
    parallel_for(panels, pack_threads, move |jp: usize| {
        // SAFETY: each panel owns a disjoint range of `packed`, and `src` is
        // immutable for the duration of this synchronous call.
        unsafe {
            let dst = pptr.get().add(jp * k * 16);
            let j_base = jp * 16;
            for lane in 0..16 {
                let col = sptr.get().add((j_base + lane) * k);
                for p in 0..k {
                    *dst.add(p * 16 + lane) = *col.add(p);
                }
            }
        }
    });
    packed
}

/// Pack the full 16-column panels of a row-major `k x n` matrix into the
/// panel-major layout consumed by [`gemm_f32_packed_panels`].  Large panels
/// are packed in parallel over the shared pool.
pub fn pack_b_panels_f32(b: &[f32], k: usize, n: usize) -> Vec<f32> {
    debug_assert!(b.len() >= k * n);
    let n_full = (n / 16) * 16;
    let panels = n_full / 16;
    if panels == 0 || k == 0 {
        return Vec::new();
    }
    let mut packed = vec![0.0f32; n_full * k];
    let bptr = SendConstF32(b.as_ptr());
    let pptr = SendMutF32(packed.as_mut_ptr());
    let pack_threads = if n_full * k >= 65_536 {
        configured_threads().min(panels).max(1)
    } else {
        1
    };
    parallel_for(panels, pack_threads, move |jp: usize| {
        // SAFETY: each panel owns a disjoint range of `packed`, and `b` is
        // immutable for the duration of this synchronous call.
        unsafe {
            let dst = pptr.get().add(jp * k * 16);
            let src_col = jp * 16;
            for p in 0..k {
                std::ptr::copy_nonoverlapping(bptr.get().add(p * n + src_col), dst.add(p * 16), 16);
            }
        }
    });
    packed
}

/// Serial native f32 matrix multiply (never touches the thread pool).  Used
/// for small products and inside batch-parallel jobs.
/// Minimum `m * n * k` work before a GEMM dispatches to the shared thread pool.
/// Below this, wake-up/synchronisation latency and helper spinning cost more
/// than the parallel speed-up (tiny layers and small attention heads).
const GEMM_PARALLEL_MIN_WORK: usize = 100_000;

pub fn gemm_f32_serial(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= k * n);
    debug_assert!(c.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for v in c[..m * n].iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let n_full = (n / 16) * 16;
    let mut packed = take_f32_scratch(n_full * k);
    pack_b_panels_into(b, k, n, n_full, &mut packed);
    // SAFETY: pointers come from live slices sized above; `packed` has
    // `n_full * k` floats and `gemm_f32_task` only reads full panels from it.
    unsafe {
        gemm_f32_task(
            a.as_ptr(),
            b.as_ptr(),
            packed.as_ptr(),
            c.as_mut_ptr(),
            k,
            n,
            n_full,
            0,
            m,
        );
    }
    give_f32_scratch(packed);
}

/// Native f32 matrix multiply: `c[m, n] = a[m, k] * b[k, n]`, all row-major
/// contiguous.  Large products pack B into 16-column panels, then use the
/// reusable thread pool with AVX1 4x16 register-blocked microkernels and
/// dynamic row-band scheduling; small products stay on the calling thread.
fn pack_b_for_gemm(b: &[f32], k: usize, n: usize, n_full: usize) -> Vec<f32> {
    let panels = n_full / 16;
    let mut packed = vec![0.0f32; n_full * k];
    if panels > 0 {
        let bptr = SendConstF32(b.as_ptr());
        let pptr = SendMutF32(packed.as_mut_ptr());
        let pack_threads = if n_full * k >= 65_536 {
            configured_threads().min(panels).max(1)
        } else {
            1
        };
        parallel_for(panels, pack_threads, move |jp: usize| {
            // SAFETY: each panel owns a disjoint range of `packed`, and `b`
            // is immutable for the duration of this synchronous call.
            unsafe {
                let dst = pptr.get().add(jp * k * 16);
                let src_col = jp * 16;
                for p in 0..k {
                    std::ptr::copy_nonoverlapping(
                        bptr.get().add(p * n + src_col),
                        dst.add(p * 16),
                        16,
                    );
                }
            }
        });
    }
    packed
}

/// Native f32 matrix multiply: `c[m, n] = a[m, k] * b[k, n]`, all row-major
/// contiguous.  Large products pack B into 16-column panels, then use the
/// reusable thread pool with AVX1 4x16 register-blocked microkernels and
/// dynamic row-band scheduling; small products stay on the calling thread.
pub fn gemm_f32(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= k * n);
    debug_assert!(c.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for v in c[..m * n].iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let work = m * n * k;
    let threads = if work >= GEMM_PARALLEL_MIN_WORK {
        configured_threads().min((m + 3) / 4).max(1)
    } else {
        1
    };
    let task_rows: usize = if m >= 64 { 16 } else { 4 };
    let n_tasks = (m + task_rows - 1) / task_rows;

    // Pack B into 16-column panels (panel-major layout).  Only full panels are
    // packed; the remaining <16 columns are handled directly from `b`.
    let n_full = (n / 16) * 16;
    let packed = pack_b_for_gemm(b, k, n, n_full);

    let a_ptr = SendConstF32(a.as_ptr());
    let b_ptr = SendConstF32(b.as_ptr());
    let pb_ptr = SendConstF32(packed.as_ptr());
    let c_ptr = SendMutF32(c.as_mut_ptr());
    parallel_for(n_tasks, threads, move |t: usize| {
        let r0 = t * task_rows;
        let r1 = (r0 + task_rows).min(m);
        if r0 < r1 {
            // SAFETY: a, b and packed are immutable inputs alive for the whole
            // call; output row ranges of distinct tasks never overlap.
            unsafe {
                gemm_f32_task(
                    a_ptr.get(),
                    b_ptr.get(),
                    pb_ptr.get(),
                    c_ptr.get(),
                    k,
                    n,
                    n_full,
                    r0,
                    r1,
                );
            }
        }
    });
}

/// Native f32 matrix multiply for a transposed A view with pre-packed B:
/// `a` holds the dense row-major buffer of shape `[k, m]` starting at `a_off`,
/// representing the logical `m x k` matrix `A[i, p] = a[a_off + p * m + i]`,
/// and `packed` holds the 16-column panel-major packing of `B` (`k x n`,
/// `n % 16 == 0`).  Each worker gathers its own small A row band into a
/// contiguous scratch buffer and reuses it across all N panels, avoiding the
/// full-matrix transpose copy the generic path would allocate.
pub fn gemm_f32_a_transposed_packed(
    a: &[f32],
    a_off: usize,
    packed: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert!(a.len() >= a_off + m * k);
    debug_assert!(n % 16 == 0);
    debug_assert!(packed.len() >= k * n);
    debug_assert!(c.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for v in c[..m * n].iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let work = m * n * k;
    let cap = if work < 16_000_000 {
        configured_threads().min(4)
    } else {
        configured_threads()
    };
    let threads = if work >= GEMM_PARALLEL_MIN_WORK {
        cap.min((m + 3) / 4).max(1)
    } else {
        1
    };
    let task_rows: usize = if m >= 64 { 16 } else { 4 };
    let n_tasks = (m + task_rows - 1) / task_rows;
    let a_ptr = SendConstF32(a.as_ptr());
    let pb_ptr = SendConstF32(packed.as_ptr());
    let c_ptr = SendMutF32(c.as_mut_ptr());
    parallel_for(n_tasks, threads, move |t: usize| {
        let r0 = t * task_rows;
        let r1 = (r0 + task_rows).min(m);
        if r0 < r1 {
            let band = r1 - r0;
            let mut abuf = vec![0.0f32; band * k];
            // Gather the band from the transposed source; reads are contiguous
            // along the band for each p, writes are row-major into abuf.
            for p in 0..k {
                let src_base = a_off + p * m + r0;
                // SAFETY: indices are bounded by the assertions above and r0 + band <= m.
                unsafe {
                    let src = a_ptr.get().add(src_base);
                    for li in 0..band {
                        abuf[li * k + p] = *src.add(li);
                    }
                }
            }
            // SAFETY: abuf is row-major `band x k`, all inputs are alive, and
            // distinct tasks write disjoint output row bands.
            unsafe {
                gemm_f32_packed_task(
                    abuf.as_ptr(),
                    pb_ptr.get(),
                    c_ptr.get().add(r0 * n),
                    k,
                    n,
                    n,
                    0,
                    band,
                );
            }
        }
    });
}

/// Multiply `a[m, k]` by a pre-packed, panel-major B matrix covering the first
/// `n_pad` (a multiple of 16) output columns and write those columns into
/// `c[m, n_out]` row-major.  Columns `n_pad..n_out` are left untouched.
///
/// `packed` holds `n_pad / 16` panels; panel `jp` stores `k` rows of 16
/// contiguous f32 columns (`packed[jp*k*16 + p*16 + lane] = B[p, jp*16+lane]`).
/// This is the same layout produced internally by [`gemm_f32`]; exposing it
/// lets quantized and other generated-weight kernels fuse dequantisation with
/// packing and reuse the AVX1 4x16 microkernels without an unpacked copy.
pub fn gemm_f32_packed_panels(
    a: &[f32],
    packed: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n_pad: usize,
    n_out: usize,
) {
    debug_assert!(a.len() >= m * k);
    debug_assert!(n_pad % 16 == 0);
    debug_assert!(n_pad <= n_out);
    debug_assert!(packed.len() >= n_pad * k);
    debug_assert!(c.len() >= m * n_out);
    if m == 0 || n_pad == 0 {
        return;
    }
    if k == 0 {
        for i in 0..m {
            for j in 0..n_pad {
                c[i * n_out + j] = 0.0;
            }
        }
        return;
    }
    let work = m * n_pad * k;
    let avail = configured_threads();
    // Small shapes are latency-bound: on SMT hosts using every logical CPU
    // adds dispatch/synchronisation cost and hyperthread contention.  Cap
    // small GEMMs at 4 workers; large GEMMs still use the full pool.
    let cap = if work < 16_000_000 {
        avail.min(4)
    } else {
        avail
    };
    let threads = if work >= GEMM_PARALLEL_MIN_WORK {
        cap.min((m + 3) / 4).max(1)
    } else {
        1
    };
    let task_rows: usize = if m >= 64 { 16 } else { 4 };
    let n_tasks = (m + task_rows - 1) / task_rows;
    let a_ptr = SendConstF32(a.as_ptr());
    let pb_ptr = SendConstF32(packed.as_ptr());
    let c_ptr = SendMutF32(c.as_mut_ptr());
    parallel_for(n_tasks, threads, move |t: usize| {
        let r0 = t * task_rows;
        let r1 = (r0 + task_rows).min(m);
        if r0 < r1 {
            // SAFETY: `a` and `packed` are immutable inputs alive for the
            // whole call; output row bands of distinct tasks are disjoint.
            unsafe {
                gemm_f32_packed_task(
                    a_ptr.get(),
                    pb_ptr.get(),
                    c_ptr.get(),
                    k,
                    n_out,
                    n_pad,
                    r0,
                    r1,
                );
            }
        }
    });
}

unsafe fn gemm_f32_packed_task(
    a: *const f32,
    packed_b: *const f32,
    c: *mut f32,
    k: usize,
    n_out: usize,
    n_pad: usize,
    row_start: usize,
    row_end: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let use_avx = is_x86_feature_detected!("avx");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let use_avx = false;
    let panels = n_pad / 16;
    for jp in 0..panels {
        let bp = packed_b.add(jp * k * 16);
        let j0 = jp * 16;
        let mut i = row_start;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if use_avx {
            while i + 6 <= row_end {
                micro_6x16_avx1(a.add(i * k), bp, c.add(i * n_out + j0), k, 16, n_out);
                i += 6;
            }
            while i + 4 <= row_end {
                micro_4x16_avx1(a.add(i * k), bp, c.add(i * n_out + j0), k, 16, n_out);
                i += 4;
            }
            while i < row_end {
                micro_1x16_avx1(a.add(i * k), bp, c.add(i * n_out + j0), k, 16);
                i += 1;
            }
        }
        if !use_avx || cfg!(not(any(target_arch = "x86", target_arch = "x86_64"))) {
            while i + 4 <= row_end {
                micro_4x16_scalar(a.add(i * k), bp, c.add(i * n_out + j0), k, 16, n_out);
                i += 4;
            }
            while i < row_end {
                micro_1x16_scalar(a.add(i * k), bp, c.add(i * n_out + j0), k, 16);
                i += 1;
            }
        }
    }
}

/// Batched f32 matrix multiply: for each `bi`, `c[bi] = a[a_off[bi]] *
/// b[b_off[bi]]`.  Batch-parallel when each matrix is small enough that one
/// matrix per worker balances well; a single large matrix falls back to
/// intra-matrix `gemm_f32`.
pub fn gemm_f32_batched(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    a_offsets: &[usize],
    b_offsets: &[usize],
    m: usize,
    k: usize,
    n: usize,
) {
    let batch = a_offsets.len();
    if batch == 0 || m == 0 || n == 0 {
        return;
    }
    let mat = m * n;
    let work_per = m * k * n;
    let total_work = work_per * batch;
    if batch == 1 {
        if total_work >= GEMM_PARALLEL_MIN_WORK {
            let ao = a_offsets[0];
            let bo = b_offsets[0];
            gemm_f32(
                &a[ao..ao + m * k],
                &b[bo..bo + k * n],
                &mut c[..mat],
                m,
                k,
                n,
            );
        } else {
            gemm_f32_serial(&a[..m * k], &b[..k * n], &mut c[..mat], m, k, n);
        }
        return;
    }
    let threads = if total_work >= GEMM_PARALLEL_MIN_WORK {
        configured_threads().min(batch).max(1)
    } else {
        1
    };
    if threads <= 1 {
        for bi in 0..batch {
            let ao = a_offsets[bi];
            let bo = b_offsets[bi];
            gemm_f32_serial(
                &a[ao..ao + m * k],
                &b[bo..bo + k * n],
                &mut c[bi * mat..(bi + 1) * mat],
                m,
                k,
                n,
            );
        }
        return;
    }
    let a_ptr = SendConstF32(a.as_ptr());
    let b_ptr = SendConstF32(b.as_ptr());
    let c_ptr = SendMutF32(c.as_mut_ptr());
    parallel_for(batch, threads, move |bi: usize| {
        let ao = a_offsets[bi];
        let bo = b_offsets[bi];
        // SAFETY: batch index `bi` is claimed by exactly one worker; offsets
        // were bounds-checked by the caller; buffers outlive the job.
        unsafe {
            let aslice = std::slice::from_raw_parts(a_ptr.get().add(ao), m * k);
            let bslice = std::slice::from_raw_parts(b_ptr.get().add(bo), k * n);
            let cslice = std::slice::from_raw_parts_mut(c_ptr.get().add(bi * mat), mat);
            gemm_f32_serial(aslice, bslice, cslice, m, k, n);
        }
    });
}

/// Parallel row-wise helper: calls `f(row, &mut out[row*row_len..])` for every
/// row.  Used by softmax / normalisation kernels so they share the persistent
/// pool with GEMM instead of spawning threads per call.
pub fn parallel_rows_f32<F>(out: &mut [f32], rows: usize, row_len: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let threads = if rows * row_len >= 32_768 {
        configured_threads().min(rows).max(1)
    } else {
        1
    };
    let out_ptr = SendMutF32(out.as_mut_ptr());
    let next = AtomicUsize::new(0);
    // SAFETY: closure reference is alive until dispatch_pool returns.
    let f_dyn: &(dyn Fn(usize, &mut [f32]) + Sync) = &f;
    let f_static: &'static (dyn Fn(usize, &mut [f32]) + Sync + 'static) =
        unsafe { std::mem::transmute(f_dyn) };
    let job: Job = Arc::new(move |_wid: usize| {
        loop {
            let r = next.fetch_add(1, Ordering::Relaxed);
            if r >= rows {
                break;
            }
            // SAFETY: every row index is claimed by exactly one worker, and the
            // output slice is alive for the duration of the synchronous job.
            let row =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(r * row_len), row_len) };
            f_static(r, row);
        }
    });
    dispatch_pool(threads, job);
}
