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
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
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
    participants: usize,
    busy: bool,
}

struct ThreadPool {
    state: Mutex<PoolState>,
    start_cv: Condvar,
    done_cv: Condvar,
    generation: AtomicU64,
    /// Number of participating workers that have not yet finished the current
    /// job.  The dispatching thread spins on this counter instead of sleeping
    /// on a condvar, avoiding an OS wake-up on the critical path.
    remaining: AtomicUsize,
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
                participants: 1,
                busy: false,
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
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
/// longer than the window they park and consume no CPU.
const WORKER_SPIN_WINDOW: std::time::Duration = std::time::Duration::from_micros(100);
/// The dispatching thread spins this long for its helpers, then parks on the
/// condvar instead of burning CPU on the tail of long jobs.
const DISPATCHER_SPIN_WINDOW: std::time::Duration = std::time::Duration::from_micros(100);

fn worker_loop(pool: Arc<ThreadPool>, id: usize) {
    let mut seen = 0u64;
    loop {
        let deadline = std::time::Instant::now() + WORKER_SPIN_WINDOW;
        loop {
            if pool.generation.load(Ordering::Acquire) != seen {
                break;
            }
            let mut spins = 0u32;
            let mut ready = false;
            while spins < 256 {
                if pool.generation.load(Ordering::Acquire) != seen {
                    ready = true;
                    break;
                }
                spins += 1;
                std::hint::spin_loop();
            }
            if ready {
                break;
            }
            if std::time::Instant::now() >= deadline {
                let mut st = lock_state(&pool.state);
                while pool.generation.load(Ordering::Acquire) == seen {
                    st = wait_state(&pool.start_cv, st);
                }
                break;
            }
        }
        let gen = pool.generation.load(Ordering::Acquire);
        if gen == seen {
            continue;
        }
        seen = gen;
        let (job, participants) = {
            let st = lock_state(&pool.state);
            match st.job.clone() {
                Some(j) => (j, st.participants),
                None => continue,
            }
        };
        if id < participants {
            // Only participating workers run and complete the job; idle workers
            // that merely observed the new generation must not count down.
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
    st.participants = participants;
    st.remaining = participants - 1;
    st.job = Some(Arc::clone(&job));
    p.remaining.store(participants - 1, Ordering::Release);
    p.generation.fetch_add(1, Ordering::Release);
    p.start_cv.notify_all();
    drop(st);

    let panicked =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(0))).is_err();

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
    let f_static: &'static (dyn Fn(usize) + Sync + 'static) =
        unsafe { std::mem::transmute(f_dyn) };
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn micro_1x16_avx1(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    k: usize,
    bs: usize,
) {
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
        let av = [*a.add(p), *a.add(k + p), *a.add(2 * k + p), *a.add(3 * k + p)];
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

/// Serial native f32 matrix multiply (never touches the thread pool).  Used
/// for small products and inside batch-parallel jobs.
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
    let threads = if work >= 100_000 {
        configured_threads().min((m + 3) / 4).max(1)
    } else {
        1
    };
    let task_rows: usize = if m >= 64 { 16 } else { 4 };
    let n_tasks = (m + task_rows - 1) / task_rows;

    // Pack B into 16-column panels (panel-major layout).  Only full panels are
    // packed; the remaining <16 columns are handled directly from `b`.
    let n_full = (n / 16) * 16;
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
    let threads = if work >= 100_000 {
        configured_threads().min((m + 3) / 4).max(1)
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
        if total_work >= 100_000 {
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
    let threads = if total_work >= 100_000 {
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
            let row = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(r * row_len), row_len) };
            f_static(r, row);
        }
    });
    dispatch_pool(threads, job);
}
