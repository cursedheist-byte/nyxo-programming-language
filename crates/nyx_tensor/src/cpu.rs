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
use std::sync::atomic::{AtomicU64, Ordering};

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

/// CUDA device discovery is deliberately explicit: the CPU-only build never
/// reports a CUDA device and never silently executes a CUDA request on the CPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaProbe {
    pub available: bool,
    pub devices: Vec<CudaDeviceInfo>,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub index: usize,
    pub name: String,
    pub total_memory_bytes: u64,
    pub compute_capability: Option<(u32, u32)>,
}

/// Probe for a CUDA runtime.  This crate links no CUDA driver/runtime, so the
/// compiled-in backend reports unavailable with an explicit reason.  A future
/// feature-gated CUDA backend replaces this probe; the API shape is stable.
pub fn probe_cuda() -> CudaProbe {
    CudaProbe {
        available: false,
        devices: Vec::new(),
        reason: "CUDA backend is not compiled into this build (no CUDA runtime linked)".to_string(),
    }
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
    if let Ok(mut out) = pool.try_with(|p| {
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
