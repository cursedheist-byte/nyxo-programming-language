//! Shared types, deterministic data generation and JSON output for the NYXO
//! AI benchmark harness.

use std::time::Instant;

use nyx_json::Json;
use nyx_tensor::{DType, Tensor};

#[derive(Clone, Debug)]
pub struct Fingerprint {
    pub numel: usize,
    pub first: f64,
    pub sum: f64,
    pub abs_sum: f64,
}

#[derive(Clone, Debug)]
pub struct BenchRow {
    pub name: String,
    pub category: String,
    pub shape: String,
    pub dtype: String,
    pub warmup: usize,
    pub iters: usize,
    pub total_ms: f64,
    pub per_iter_ms: f64,
    pub rate: f64,
    pub rate_unit: String,
    pub flops_per_iter: Option<f64>,
    pub fingerprint: Option<Fingerprint>,
    pub extra: Vec<(String, Json)>,
    pub notes: String,
}

impl BenchRow {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("name", Json::str(self.name.clone()));
        o.set("id", Json::str(self.name.clone()));
        o.set("category", Json::str(self.category.clone()));
        o.set("shape", Json::str(self.shape.clone()));
        o.set("dtype", Json::str(self.dtype.clone()));
        o.set("warmup", Json::int(self.warmup as i64));
        o.set("iters", Json::int(self.iters as i64));
        o.set("total_ms", Json::float(round6(self.total_ms)));
        o.set("per_iter_ms", Json::float(round6(self.per_iter_ms)));
        o.set("rate", Json::float(round6(self.rate)));
        o.set("rate_unit", Json::str(self.rate_unit.clone()));
        // Per-rep raw timings (when recorded) feed a statistics block with a
        // distribution-free order-statistic 95% confidence interval for the
        // median.  `per_iter_ms` is the median of the raw samples.
        let mut raw: Option<Vec<f64>> = None;
        for (k, v) in &self.extra {
            if k == "raw_timings_ms" {
                if let Json::Array(items) = v {
                    raw = Some(
                        items
                            .iter()
                            .filter_map(|x| x.as_f64())
                            .collect::<Vec<f64>>(),
                    );
                }
            }
        }
        let stats_input: Vec<f64> = match &raw {
            Some(r) if !r.is_empty() => r.clone(),
            _ => vec![self.per_iter_ms],
        };
        let st = describe_samples(&stats_input);
        let mut stats = Json::obj();
        stats.set("n", Json::int(st.n as i64));
        stats.set("median_ms", Json::float(round6(st.median_ms)));
        stats.set("mean_ms", Json::float(round6(st.mean_ms)));
        stats.set("std_ms", Json::float(round6(st.std_ms)));
        stats.set("min_ms", Json::float(round6(st.min_ms)));
        stats.set("max_ms", Json::float(round6(st.max_ms)));
        stats.set("ci95_low_ms", Json::float(round6(st.ci95_low_ms)));
        stats.set("ci95_high_ms", Json::float(round6(st.ci95_high_ms)));
        stats.set("ci95_method", Json::str(st.ci95_method));
        stats.set("raw_available", Json::Bool(raw.is_some()));
        o.set("statistics", stats);
        if let Some(r) = raw {
            o.set(
                "raw_timings_ms",
                Json::Array(r.iter().map(|x| Json::float(round6(*x))).collect()),
            );
        }
        if let Some(f) = self.flops_per_iter {
            o.set("flops_per_iter", Json::float(f));
            o.set(
                "gflops",
                Json::float(if self.per_iter_ms > 0.0 {
                    f / (self.per_iter_ms / 1000.0) / 1e9
                } else {
                    0.0
                }),
            );
        }
        if let Some(fp) = &self.fingerprint {
            let mut f = Json::obj();
            f.set("numel", Json::int(fp.numel as i64));
            f.set("first", Json::float(fp.first));
            f.set("sum", Json::float(fp.sum));
            f.set("abs_sum", Json::float(fp.abs_sum));
            o.set("fingerprint", f);
        }
        for (k, v) in &self.extra {
            o.set(k.clone(), v.clone());
        }
        if let Some(m) = process_memory() {
            let mut mem = Json::obj();
            mem.set("working_set_bytes", Json::int(m.working_set as i64));
            mem.set(
                "peak_working_set_bytes",
                Json::int(m.peak_working_set as i64),
            );
            o.set("process_memory", mem);
        }
        o.set("notes", Json::str(self.notes.clone()));
        o
    }
}

pub fn round6(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    (x * 1e6).round() / 1e6
}

/// Summary statistics for a list of per-rep timings (milliseconds).
#[derive(Clone, Debug)]
pub struct SampleStats {
    pub n: usize,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub std_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub ci95_low_ms: f64,
    pub ci95_high_ms: f64,
    pub ci95_method: &'static str,
}

pub fn median_sorted(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    }
}

/// `max k` such that `P(Bin(n, 0.5) <= k) <= 0.025`, used for the
/// distribution-free order-statistic confidence interval of the median.
fn binom_lower_quantile(n: usize) -> Option<usize> {
    if n > 1024 {
        return None;
    }
    let denom = 2f64.powi(n as i32);
    let mut cdf = 0.0f64;
    let mut coeff = 1.0f64; // C(n, 0)
    let mut best = 0usize;
    let half = n / 2;
    for k in 0..=half.saturating_sub(1) {
        if k > 0 {
            coeff = coeff * (n - k + 1) as f64 / k as f64;
        }
        cdf += coeff / denom;
        if cdf <= 0.025 {
            best = k;
        } else {
            break;
        }
    }
    Some(best)
}

pub fn describe_samples(samples: &[f64]) -> SampleStats {
    let mut xs: Vec<f64> = samples.to_vec();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    if n == 0 {
        return SampleStats {
            n: 0,
            median_ms: 0.0,
            mean_ms: 0.0,
            std_ms: 0.0,
            min_ms: 0.0,
            max_ms: 0.0,
            ci95_low_ms: 0.0,
            ci95_high_ms: 0.0,
            ci95_method: "none",
        };
    }
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n as f64 - 1.0)
    } else {
        0.0
    };
    let (lo_idx, hi_idx, method) = if n < 2 {
        // Same degenerate-interval label as compare_results.py describe_samples.
        (0, 0, "none_n1")
    } else {
        match binom_lower_quantile(n) {
            Some(k) if k < n / 2 => (k, n - 1 - k, "order_statistic_binomial_exact_95pct"),
            _ => {
                // Normal approximation to the binomial for large n.
                let k = ((n as f64) / 2.0 - 0.98 * (n as f64).sqrt())
                    .floor()
                    .max(0.0) as usize;
                let k = k.min(n / 2 - 1);
                (k, n - 1 - k, "order_statistic_normal_approx_95pct")
            }
        }
    };
    SampleStats {
        n,
        median_ms: median_sorted(&xs),
        mean_ms: mean,
        std_ms: var.sqrt(),
        min_ms: xs[0],
        max_ms: xs[n - 1],
        ci95_low_ms: xs[lo_idx],
        ci95_high_ms: xs[hi_idx],
        ci95_method: method,
    }
}

/// Per-rep timing block.  Every measured iteration is timed individually so
/// raw samples can be published, inspected for outliers and tested
/// statistically; `median_ms` is the row's headline per-iteration time.
#[derive(Clone, Debug)]
pub struct Timing {
    pub raw_ms: Vec<f64>,
    pub total_ms: f64,
    pub median_ms: f64,
}

impl Timing {
    pub fn from_raw(raw_ms: Vec<f64>) -> Timing {
        let total_ms: f64 = raw_ms.iter().sum();
        let mut sorted = raw_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_ms = median_sorted(&sorted);
        Timing {
            raw_ms,
            total_ms,
            median_ms,
        }
    }

    pub fn as_extra(&self) -> (String, Json) {
        (
            "raw_timings_ms".to_string(),
            Json::Array(
                self.raw_ms
                    .iter()
                    .map(|x| Json::float(round6(*x)))
                    .collect(),
            ),
        )
    }
}

/// Run `warmup` unmeasured iterations, then `reps` individually timed
/// measured iterations.
pub fn time_reps(warmup: usize, reps: usize, mut f: impl FnMut()) -> Timing {
    // Protocol 3.0: no harness row reports fewer than 30 measured repetitions.
    let reps = reps.max(30);
    for _ in 0..warmup {
        f();
    }
    let mut raw = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        f();
        raw.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    Timing::from_raw(raw)
}

/// Build a `BenchRow` from a `Timing`, deriving the rate from the median.
pub fn row_from_timing(
    name: &str,
    category: &str,
    shape: &str,
    dtype: &str,
    warmup: usize,
    timing: Timing,
    rate: f64,
    rate_unit: &str,
    flops_per_iter: Option<f64>,
    fingerprint: Option<Fingerprint>,
    mut extra: Vec<(String, Json)>,
    notes: &str,
) -> BenchRow {
    let reps = timing.raw_ms.len();
    extra.push(timing.as_extra());
    BenchRow {
        name: name.to_string(),
        category: category.to_string(),
        shape: shape.to_string(),
        dtype: dtype.to_string(),
        warmup,
        iters: reps,
        total_ms: timing.total_ms,
        per_iter_ms: timing.median_ms,
        rate,
        rate_unit: rate_unit.to_string(),
        flops_per_iter,
        fingerprint,
        extra,
        notes: notes.to_string(),
    }
}

/// Process memory counters for honest per-row memory reporting.
#[derive(Clone, Copy, Debug)]
pub struct ProcMemory {
    pub working_set: u64,
    pub peak_working_set: u64,
}

#[cfg(windows)]
pub fn process_memory() -> Option<ProcMemory> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut c = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    // SAFETY: valid out-pointer with the documented `cb` size.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    if ok == 0 {
        None
    } else {
        Some(ProcMemory {
            working_set: c.working_set_size as u64,
            peak_working_set: c.peak_working_set_size as u64,
        })
    }
}

#[cfg(not(windows))]
pub fn process_memory() -> Option<ProcMemory> {
    None
}

/// Deterministic pseudo-random f32 data shared bit-for-bit with
/// `benchmarks/ai/python_baseline.py`.  Values are exact binary fractions so
/// both implementations start from identical inputs.
pub fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let base = seed.wrapping_mul(12345).wrapping_add(12345);
    for i in 0..len {
        let k = ((i as u64).wrapping_mul(1103515245).wrapping_add(base) % 2048) as f32;
        out.push((k / 1024.0 - 1.0) * scale);
    }
    out
}

pub fn det_tensor(shape: &[usize], seed: u64, scale: f32, dtype: DType) -> Result<Tensor, String> {
    let n: usize = shape.iter().product();
    if dtype == DType::F32 {
        Tensor::from_slice_f32(shape, &det_f32(seed, n, scale)).map_err(|e| e.to_string())
    } else {
        let data: Vec<f64> = det_f32(seed, n, scale)
            .into_iter()
            .map(|x| x as f64)
            .collect();
        Tensor::from_slice_with_dtype(shape, &data, dtype).map_err(|e| e.to_string())
    }
}

pub fn det_scaled_tensor(
    shape: &[usize],
    seed: u64,
    scale: f32,
    add: f32,
    dtype: DType,
) -> Result<Tensor, String> {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = det_f32(seed, n, scale)
        .into_iter()
        .map(|x| x + add)
        .collect();
    if dtype == DType::F32 {
        Tensor::from_slice_f32(shape, &data).map_err(|e| e.to_string())
    } else {
        let data64: Vec<f64> = data.into_iter().map(|x| x as f64).collect();
        Tensor::from_slice_with_dtype(shape, &data64, dtype).map_err(|e| e.to_string())
    }
}

/// Deterministic index matrix shared with the Python baseline.
pub fn det_indices(rows: usize, cols: usize, modulus: usize) -> Tensor {
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            data.push(((r * 7 + c * 13 + 3) % modulus) as i64);
        }
    }
    Tensor::from_slice_i64(&[rows, cols], &data).expect("valid index tensor")
}

pub fn fingerprint(t: &Tensor) -> Fingerprint {
    let vals = t.to_vec_f64();
    let first = vals.first().copied().unwrap_or(0.0);
    let sum: f64 = vals.iter().sum();
    let abs_sum: f64 = vals.iter().map(|x| x.abs()).sum();
    Fingerprint {
        numel: vals.len(),
        first,
        sum,
        abs_sum,
    }
}

pub fn write_results(path: &str, environment: &Json, rows: &[BenchRow]) -> Result<(), String> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create directory {}: {}", parent.display(), e))?;
        }
    }
    let mut root = Json::obj();
    root.set("suite", Json::str("nyxo_ai_bench"));
    root.set("version", Json::str(env!("CARGO_PKG_VERSION")));
    root.set("environment", environment.clone());
    root.set(
        "benchmarks",
        Json::Array(rows.iter().map(|r| r.to_json()).collect()),
    );
    std::fs::write(path, root.stringify()).map_err(|e| format!("write {}: {}", path, e))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared transformer-block forward pass (nyx_tensor ops only)
// ---------------------------------------------------------------------------

pub struct BlockWeights {
    pub ln1_w: Tensor,
    pub ln1_b: Tensor,
    pub wq: Tensor,
    pub bq: Tensor,
    pub wk: Tensor,
    pub bk: Tensor,
    pub wv: Tensor,
    pub bv: Tensor,
    pub wo: Tensor,
    pub bo: Tensor,
    pub ln2_w: Tensor,
    pub ln2_b: Tensor,
    pub w1: Tensor,
    pub b1: Tensor,
    pub w2: Tensor,
    pub b2: Tensor,
}

pub const BLOCK_B: usize = 2;
pub const BLOCK_S: usize = 128;
pub const BLOCK_D: usize = 256;
pub const BLOCK_H: usize = 4;
pub const BLOCK_HD: usize = 64;
pub const BLOCK_FF: usize = 1024;

pub fn block_flops() -> f64 {
    let bs = (BLOCK_B * BLOCK_S) as f64;
    let d = BLOCK_D as f64;
    let ff = BLOCK_FF as f64;
    let proj = 4.0 * 2.0 * bs * d * d;
    let attn = 2.0 * 2.0 * (BLOCK_B * BLOCK_H * BLOCK_S * BLOCK_S * BLOCK_HD) as f64;
    let mlp = 2.0 * 2.0 * bs * d * ff;
    proj + attn + mlp
}

pub fn block_weights() -> Result<BlockWeights, String> {
    let f = DType::F32;
    Ok(BlockWeights {
        ln1_w: det_scaled_tensor(&[BLOCK_D], 72, 0.25, 1.0, f)?,
        ln1_b: det_tensor(&[BLOCK_D], 73, 0.1, f)?,
        wq: det_tensor(&[BLOCK_D, BLOCK_D], 74, 0.125, f)?,
        bq: det_tensor(&[BLOCK_D], 77, 0.05, f)?,
        wk: det_tensor(&[BLOCK_D, BLOCK_D], 75, 0.125, f)?,
        bk: det_tensor(&[BLOCK_D], 78, 0.05, f)?,
        wv: det_tensor(&[BLOCK_D, BLOCK_D], 76, 0.125, f)?,
        bv: det_tensor(&[BLOCK_D], 79, 0.05, f)?,
        wo: det_tensor(&[BLOCK_D, BLOCK_D], 80, 0.125, f)?,
        bo: det_tensor(&[BLOCK_D], 81, 0.05, f)?,
        ln2_w: det_scaled_tensor(&[BLOCK_D], 82, 0.25, 1.0, f)?,
        ln2_b: det_tensor(&[BLOCK_D], 83, 0.1, f)?,
        w1: det_tensor(&[BLOCK_D, BLOCK_FF], 84, 0.125, f)?,
        b1: det_tensor(&[BLOCK_FF], 85, 0.05, f)?,
        w2: det_tensor(&[BLOCK_FF, BLOCK_D], 86, 0.125, f)?,
        b2: det_tensor(&[BLOCK_D], 87, 0.05, f)?,
    })
}

pub fn block_forward(x: &Tensor, w: &BlockWeights) -> Result<Tensor, String> {
    let e = |e: nyx_tensor::TensorError| e.to_string();
    let bs = BLOCK_B * BLOCK_S;
    let h =
        nyx_tensor::layer_norm(x, &[BLOCK_D], Some(&w.ln1_w), Some(&w.ln1_b), 1e-5).map_err(e)?;
    let flat = h.reshape(&[bs, BLOCK_D]).map_err(e)?;
    let q = nyx_tensor::add(&nyx_tensor::matmul(&flat, &w.wq).map_err(e)?, &w.bq)
        .map_err(e)?
        .reshape(&[BLOCK_B, BLOCK_S, BLOCK_H, BLOCK_HD])
        .map_err(e)?
        .permute(&[0, 2, 1, 3])
        .map_err(e)?;
    let k = nyx_tensor::add(&nyx_tensor::matmul(&flat, &w.wk).map_err(e)?, &w.bk)
        .map_err(e)?
        .reshape(&[BLOCK_B, BLOCK_S, BLOCK_H, BLOCK_HD])
        .map_err(e)?
        .permute(&[0, 2, 1, 3])
        .map_err(e)?;
    let v = nyx_tensor::add(&nyx_tensor::matmul(&flat, &w.wv).map_err(e)?, &w.bv)
        .map_err(e)?
        .reshape(&[BLOCK_B, BLOCK_S, BLOCK_H, BLOCK_HD])
        .map_err(e)?
        .permute(&[0, 2, 1, 3])
        .map_err(e)?;
    let kt = k.transpose(2, 3).map_err(e)?;
    let scores =
        nyx_tensor::mul_scalar(&nyx_tensor::matmul(&q, &kt).map_err(e)?, 0.125).map_err(e)?;
    let probs = nyx_tensor::softmax(&scores, -1).map_err(e)?;
    let ctx = nyx_tensor::matmul(&probs, &v)
        .map_err(e)?
        .permute(&[0, 2, 1, 3])
        .map_err(e)?
        .reshape(&[bs, BLOCK_D])
        .map_err(e)?;
    let attn = nyx_tensor::add(&nyx_tensor::matmul(&ctx, &w.wo).map_err(e)?, &w.bo)
        .map_err(e)?
        .reshape(&[BLOCK_B, BLOCK_S, BLOCK_D])
        .map_err(e)?;
    let x1 = nyx_tensor::add(x, &attn).map_err(e)?;
    let h2 =
        nyx_tensor::layer_norm(&x1, &[BLOCK_D], Some(&w.ln2_w), Some(&w.ln2_b), 1e-5).map_err(e)?;
    let flat2 = h2.reshape(&[bs, BLOCK_D]).map_err(e)?;
    let ff1 = nyx_tensor::add(&nyx_tensor::matmul(&flat2, &w.w1).map_err(e)?, &w.b1).map_err(e)?;
    let act = nyx_tensor::relu(&ff1).map_err(e)?;
    let ff2 = nyx_tensor::add(&nyx_tensor::matmul(&act, &w.w2).map_err(e)?, &w.b2)
        .map_err(e)?
        .reshape(&[BLOCK_B, BLOCK_S, BLOCK_D])
        .map_err(e)?;
    nyx_tensor::add(&x1, &ff2).map_err(e)
}
