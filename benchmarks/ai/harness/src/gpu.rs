//! Real GPU (OpenCL) benchmarks: startup/compilation, host transfers and
//! device kernels, with device-side event timing separated from host end-to-
//! end wall time.
//!
//! Nothing in this module runs or reports GPU rows unless
//! [`nyx_tensor::gpu::probe_opencl`] discovers a usable GPU device AND
//! [`nyx_tensor::gpu::GpuContext::verify_execution`] proves that a kernel ran
//! on that device and produced the expected result.  If that is not the case
//! the section prints the explicit reason and emits no GPU rows; CPU rows are
//! never labelled as GPU.

use std::time::Instant;

use nyx_json::Json;
use nyx_tensor::gpu::{
    probe_opencl, EventProfiling, GpuContext, GpuError, GpuStream, GpuTensor, OpenClDeviceInfo,
};
use nyx_tensor::Tensor;

use crate::common::*;

fn gpu_error(e: GpuError) -> String {
    e.to_string()
}

fn fingerprint_f32(vals: &[f32]) -> Fingerprint {
    let first = vals.first().copied().unwrap_or(0.0) as f64;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for v in vals {
        sum += *v as f64;
        abs_sum += (*v as f64).abs();
    }
    Fingerprint {
        numel: vals.len(),
        first,
        sum,
        abs_sum,
    }
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d.is_nan() {
            return f32::NAN;
        }
        if d > m {
            m = d;
        }
    }
    m
}

fn f32_tensor(shape: &[usize], seed: u64, scale: f32) -> Result<Tensor, String> {
    let n: usize = shape.iter().product();
    Tensor::from_slice_f32(shape, &det_f32(seed, n, scale)).map_err(|e| e.to_string())
}

fn f32_scaled_tensor(shape: &[usize], seed: u64, scale: f32, add: f32) -> Result<Tensor, String> {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = det_f32(seed, n, scale)
        .into_iter()
        .map(|x| x + add)
        .collect();
    Tensor::from_slice_f32(shape, &data).map_err(|e| e.to_string())
}

fn device_extras(info: &OpenClDeviceInfo) -> Vec<(String, Json)> {
    vec![
        ("backend".to_string(), Json::str("opencl")),
        ("device".to_string(), Json::str(&info.name)),
        ("platform".to_string(), Json::str(&info.platform_name)),
        ("vendor".to_string(), Json::str(&info.vendor)),
        (
            "driver_version".to_string(),
            Json::str(&info.driver_version),
        ),
        (
            "device_version".to_string(),
            Json::str(&info.device_version),
        ),
        (
            "opencl_c_version".to_string(),
            Json::str(&info.opencl_c_version),
        ),
        (
            "compute_units".to_string(),
            Json::int(info.compute_units as i64),
        ),
        (
            "max_clock_mhz".to_string(),
            Json::int(info.max_clock_mhz as i64),
        ),
        (
            "max_work_group_size".to_string(),
            Json::int(info.max_work_group_size as i64),
        ),
        (
            "local_memory_bytes".to_string(),
            Json::int(info.local_memory_bytes as i64),
        ),
        (
            "global_memory_bytes".to_string(),
            Json::int(info.global_memory_bytes as i64),
        ),
    ]
}

struct DeviceTiming {
    /// Device-side event duration (`end - start`) per measured rep, ms.
    kernel_raw_ms: Vec<f64>,
    /// Host wall time from enqueue to event completion per measured rep, ms.
    e2e_raw_ms: Vec<f64>,
}

impl DeviceTiming {
    fn kernel(&self) -> Timing {
        Timing::from_raw(self.kernel_raw_ms.clone())
    }
    fn e2e_stats(&self) -> SampleStats {
        describe_samples(&self.e2e_raw_ms)
    }
}

/// Warm up, then time each rep on the device: enqueue `f`, wait for the
/// command's OpenCL event and read its profiling timestamps (kernel/transfer
/// duration) plus host end-to-end wall time.  Returns the per-rep timings and
/// the output of the last measured rep.
fn measure_gpu<F>(
    warmup: usize,
    reps: usize,
    stream: &GpuStream,
    mut f: F,
) -> Result<(DeviceTiming, Option<GpuTensor>), String>
where
    F: FnMut() -> Result<Option<GpuTensor>, String>,
{
    let mut kernel_raw = Vec::with_capacity(reps);
    let mut e2e_raw = Vec::with_capacity(reps);
    for _ in 0..warmup {
        let out = f()?;
        drop(out);
        stream.finish().map_err(gpu_error)?;
    }
    let mut last_out = None;
    for _ in 0..reps {
        let start = Instant::now();
        let out = f()?;
        let ev = stream
            .last_event()
            .ok_or_else(|| "GPU command did not record an OpenCL event".to_string())?;
        ev.wait().map_err(gpu_error)?;
        e2e_raw.push(start.elapsed().as_secs_f64() * 1000.0);
        let prof: EventProfiling = ev.profiling().map_err(gpu_error)?;
        kernel_raw.push(prof.duration_ms());
        last_out = out;
    }
    Ok((
        DeviceTiming {
            kernel_raw_ms: kernel_raw,
            e2e_raw_ms: e2e_raw,
        },
        last_out,
    ))
}

/// Optional CPU reference used to verify the GPU output.
struct Verify<'a> {
    what: &'a str,
    tolerance: f32,
    reference: Vec<f32>,
}

struct GpuBenchSpec<'a> {
    name: &'a str,
    category: &'a str,
    shape: &'a str,
    warmup: usize,
    reps: usize,
    flops_per_iter: Option<f64>,
    bytes_per_iter: Option<u64>,
    working_set_bytes: i64,
    notes: &'a str,
    verify: Option<Verify<'a>>,
}

fn push_e2e_extras(extra: &mut Vec<(String, Json)>, timing: &DeviceTiming) {
    let e2e = timing.e2e_stats();
    extra.push((
        "e2e_raw_timings_ms".to_string(),
        Json::Array(
            timing
                .e2e_raw_ms
                .iter()
                .map(|x| Json::float(round6(*x)))
                .collect(),
        ),
    ));
    extra.push((
        "e2e_median_ms".to_string(),
        Json::float(round6(e2e.median_ms)),
    ));
    extra.push(("e2e_min_ms".to_string(), Json::float(round6(e2e.min_ms))));
    extra.push(("e2e_max_ms".to_string(), Json::float(round6(e2e.max_ms))));
    extra.push((
        "e2e_ci95_low_ms".to_string(),
        Json::float(round6(e2e.ci95_low_ms)),
    ));
    extra.push((
        "e2e_ci95_high_ms".to_string(),
        Json::float(round6(e2e.ci95_high_ms)),
    ));
}

fn build_gpu_row<F>(
    ctx: &GpuContext,
    spec: GpuBenchSpec<'_>,
    stream: &GpuStream,
    f: F,
) -> Result<BenchRow, String>
where
    F: FnMut() -> Result<Option<GpuTensor>, String>,
{
    let info = ctx.device_info();
    let (timing, last) = measure_gpu(spec.warmup, spec.reps, stream, f)?;
    let out = last.ok_or_else(|| format!("GPU benchmark {} produced no output", spec.name))?;
    let host_vals = ctx.download_f32(&out, stream).map_err(gpu_error)?;
    let fp = fingerprint_f32(&host_vals);
    let kernel_t = timing.kernel();
    let e2e = timing.e2e_stats();
    let rate = if kernel_t.median_ms > 0.0 {
        1000.0 / kernel_t.median_ms
    } else {
        0.0
    };
    let mut extra = device_extras(info);
    extra.push(("execution_verified".to_string(), Json::Bool(true)));
    extra.push((
        "timing_source".to_string(),
        Json::str("opencl_event_profiling (CL_PROFILING_COMMAND_START..END)"),
    ));
    extra.push((
        "e2e_timing_source".to_string(),
        Json::str("host_wall_clock enqueue_to_event_completion"),
    ));
    push_e2e_extras(&mut extra, &timing);
    extra.push(("reps".to_string(), Json::int(spec.reps as i64)));
    extra.push((
        "working_set_bytes_estimate".to_string(),
        Json::int(spec.working_set_bytes),
    ));
    if let Some(bytes) = spec.bytes_per_iter {
        extra.push(("bytes_per_iter".to_string(), Json::int(bytes as i64)));
    }
    let mut verified = true;
    if let Some(v) = spec.verify {
        let diff = max_abs_diff_f32(&host_vals, &v.reference);
        let ok = diff.is_finite() && diff <= v.tolerance;
        verified = verified && ok;
        extra.push(("verified_against".to_string(), Json::str(v.what)));
        extra.push((
            "max_abs_diff_vs_cpu".to_string(),
            Json::float(round6(diff as f64)),
        ));
        extra.push((
            "verification_tolerance".to_string(),
            Json::float(round6(v.tolerance as f64)),
        ));
    }
    extra.push(("result_verified".to_string(), Json::Bool(verified)));
    let row = row_from_timing(
        spec.name,
        spec.category,
        spec.shape,
        "float32",
        spec.warmup,
        kernel_t,
        rate,
        "ops/s",
        spec.flops_per_iter,
        Some(fp),
        extra,
        spec.notes,
    );
    println!(
        "{:<40} kernel {:>9.4} ms  e2e {:>9.4} ms  {:>9.2} ops/s  verified={}",
        row.name, row.per_iter_ms, e2e.median_ms, row.rate, verified
    );
    Ok(row)
}

fn startup_row(
    name: &str,
    warmup: usize,
    raw_ms: Vec<f64>,
    build_ms: &[f64],
    info: &OpenClDeviceInfo,
    extra_note: &str,
) -> BenchRow {
    let timing = Timing::from_raw(raw_ms);
    let median = timing.median_ms;
    let rate = if median > 0.0 { 1000.0 / median } else { 0.0 };
    let mut extra = device_extras(info);
    extra.push(("execution_verified".to_string(), Json::Bool(true)));
    extra.push(("timing_source".to_string(), Json::str("host_wall_clock")));
    let mut builds_sorted = build_ms.to_vec();
    builds_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    extra.push((
        "program_build_ms_raw".to_string(),
        Json::Array(build_ms.iter().map(|x| Json::float(round6(*x))).collect()),
    ));
    extra.push((
        "program_build_ms_min".to_string(),
        Json::float(round6(builds_sorted.first().copied().unwrap_or(0.0))),
    ));
    extra.push((
        "program_build_ms_median".to_string(),
        Json::float(round6(median_sorted(&builds_sorted))),
    ));
    extra.push((
        "program_build_ms_max".to_string(),
        Json::float(round6(builds_sorted.last().copied().unwrap_or(0.0))),
    ));
    extra.push((
        "program_source_bytes".to_string(),
        Json::int(nyx_tensor::gpu::kernels::KERNEL_SOURCE.len() as i64),
    ));
    extra.push((
        "kernel_count".to_string(),
        Json::int(nyx_tensor::gpu::kernels::KERNEL_NAMES.len() as i64),
    ));
    extra.push(("build_options".to_string(), Json::str("")));
    extra.push(("context_open_note".to_string(), Json::str(extra_note)));
    let row = row_from_timing(
        name,
        "gpu_startup",
        "OpenCL context + command queue + clBuildProgram",
        "float32",
        warmup,
        timing,
        rate,
        "opens/s",
        None,
        None,
        extra,
        "host wall time of GpuContext::open_default(): clCreateContext, clCreateCommandQueue, clCreateProgramWithSource, clBuildProgram",
    );
    println!(
        "{:<40} {:>9.4} ms  {:>9.2} opens/s  (build median {:.4} ms)",
        row.name,
        row.per_iter_ms,
        row.rate,
        median_sorted(&builds_sorted)
    );
    row
}

fn transfer_row(
    ctx: &GpuContext,
    info: &OpenClDeviceInfo,
    name: &str,
    direction: &str,
    n: usize,
    timing: &DeviceTiming,
    fp: Fingerprint,
    exact: bool,
    timing_source: &str,
) -> BenchRow {
    let bytes = (n * 4) as u64;
    let mut extra = device_extras(info);
    extra.push(("execution_verified".to_string(), Json::Bool(true)));
    extra.push(("timing_source".to_string(), Json::str(timing_source)));
    push_e2e_extras(&mut extra, timing);
    extra.push(("bytes_per_iter".to_string(), Json::int(bytes as i64)));
    extra.push(("roundtrip_exact".to_string(), Json::Bool(exact)));
    extra.push((
        "reps".to_string(),
        Json::int(timing.kernel_raw_ms.len() as i64),
    ));
    let kt = timing.kernel();
    let e2e = timing.e2e_stats();
    let rate = if kt.median_ms > 0.0 {
        1000.0 / kt.median_ms
    } else {
        0.0
    };
    let row = row_from_timing(
        name,
        "gpu_transfer",
        &format!(
            "{} float32 = {} bytes {} (pageable memory, blocking)",
            n, bytes, direction
        ),
        "float32",
        2,
        kt,
        rate,
        "ops/s",
        None,
        Some(fp),
        extra,
        "blocking OpenCL buffer transfer; device event time is the headline, host wall-clock e2e is reported in e2e_* extras; content verified by exact round trip",
    );
    println!(
        "{:<40} device {:>9.4} ms  e2e {:>9.4} ms  ({:.2} GB/s device)",
        row.name,
        row.per_iter_ms,
        e2e.median_ms,
        bytes as f64 / (row.per_iter_ms / 1000.0) / 1e9
    );
    let _ = ctx;
    row
}

pub fn run_gpu() -> Result<Vec<BenchRow>, String> {
    let probe = probe_opencl();
    if !probe.available {
        println!("GPU section skipped (explicit): {}", probe.reason);
        return Ok(Vec::new());
    }
    println!("GPU probe: {}", probe.reason);

    // Cold startup: the first context open in this fresh process compiles the
    // whole OpenCL program.  The driver's on-disk shader cache is not cleared.
    let cold_start = Instant::now();
    let ctx = GpuContext::open_default().map_err(|e| format!("GPU open failed: {}", e))?;
    let cold_open_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    let cold_build_ms = ctx.program_build_ms();
    let info = ctx.device_info().clone();

    // Prove real device execution before emitting any GPU row.
    let selftest = ctx
        .verify_execution()
        .map_err(|e| format!("GPU self-test execution failed: {}", e))?;
    if !selftest.passed {
        return Err(format!("GPU self-test FAILED: {:?}", selftest));
    }
    println!(
        "GPU verified: device={} build={:.3} ms self_test max_abs_error={} sum_abs_error={} e2e={:.3} ms",
        info.name, cold_build_ms, selftest.max_abs_error, selftest.sum_abs_error, selftest.e2e_ms
    );

    let mut rows = Vec::new();
    rows.push(startup_row(
        "gpu.startup.open_context_cold",
        0,
        vec![cold_open_ms],
        &[cold_build_ms],
        &info,
        "first GpuContext::open_default() in a fresh process; includes clBuildProgram of the full OpenCL C kernel source. The NVIDIA driver's on-disk shader cache was not cleared, so a truly cache-cold compile may be slower.",
    ));

    // Warm startup: subsequent context opens in the same process.
    {
        let warmup = 1usize;
        let reps = 30usize;
        let mut raw = Vec::with_capacity(reps);
        let mut builds = Vec::with_capacity(reps);
        for i in 0..(warmup + reps) {
            let t0 = Instant::now();
            let c = GpuContext::open_default().map_err(|e| format!("warm open failed: {}", e))?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let b = c.program_build_ms();
            let st = c
                .verify_execution()
                .map_err(|e| format!("warm context self-test failed: {}", e))?;
            if !st.passed {
                return Err("warm context self-test failed".to_string());
            }
            drop(c);
            if i >= warmup {
                raw.push(ms);
                builds.push(b);
            }
        }
        rows.push(startup_row(
            "gpu.startup.open_context_warm",
            warmup,
            raw,
            &builds,
            &info,
            "subsequent GpuContext::open_default() calls in the same process after one warmup open; includes clBuildProgram, which the NVIDIA driver may serve from its shader cache.",
        ));
    }

    let s = ctx.default_stream();

    // ---- host/device transfers (4 MiB = 1,048,576 f32) --------------------
    {
        let n = 1_048_576usize;
        let data = det_f32(900, n, 1.0);
        let fp = fingerprint_f32(&data);
        let (timing, last) = measure_gpu(2, 30, s, || {
            Ok(Some(ctx.upload_f32(&[n], &data, s).map_err(gpu_error)?))
        })?;
        let uploaded = last.expect("upload output");
        let mut back = vec![0f32; n];
        uploaded.read_into(&mut back, s).map_err(gpu_error)?;
        let exact = max_abs_diff_f32(&data, &back) == 0.0;
        rows.push(transfer_row(
            &ctx,
            &info,
            "gpu.transfer.h2d_4MB_f32",
            "host -> device",
            n,
            &timing,
            fp,
            exact,
            "opencl_event_profiling of clEnqueueWriteBuffer(blocking=1)",
        ));
    }
    {
        let n = 1_048_576usize;
        let data = det_f32(901, n, 1.0);
        let fp = fingerprint_f32(&data);
        let g = ctx.upload_f32(&[n], &data, s).map_err(gpu_error)?;
        s.finish().map_err(gpu_error)?;
        let mut out = vec![0f32; n];
        let (timing, _) = measure_gpu(2, 30, s, || {
            g.read_into(&mut out, s).map_err(gpu_error)?;
            Ok(None)
        })?;
        let exact = max_abs_diff_f32(&data, &out) == 0.0;
        rows.push(transfer_row(
            &ctx,
            &info,
            "gpu.transfer.d2h_4MB_f32",
            "device -> host",
            n,
            &timing,
            fp,
            exact,
            "opencl_event_profiling of clEnqueueReadBuffer(blocking=1)",
        ));
    }

    // ---- elementwise add / silu over 1M f32 -------------------------------
    {
        let n = 1_048_576usize;
        let a = det_f32(910, n, 1.0);
        let b = det_f32(911, n, 1.0);
        let ga = ctx.upload_f32(&[n], &a, s).map_err(gpu_error)?;
        let gb = ctx.upload_f32(&[n], &b, s).map_err(gpu_error)?;
        let ta = Tensor::from_slice_f32(&[n], &a).map_err(|e| e.to_string())?;
        let tb = Tensor::from_slice_f32(&[n], &b).map_err(|e| e.to_string())?;
        let cpu = nyx_tensor::add(&ta, &tb)
            .map_err(|e| e.to_string())?
            .to_vec_f32();
        rows.push(build_gpu_row(
            &ctx,
            GpuBenchSpec {
                name: "gpu.elementwise.add_1M_f32",
                category: "gpu_kernel",
                shape: "1,048,576 f32 elementwise add",
                warmup: 5,
                reps: 30,
                flops_per_iter: Some(n as f64),
                bytes_per_iter: Some((n * 4 * 3) as u64),
                working_set_bytes: (n * 4 * 3) as i64,
                notes: "OpenCL C elementwise add (256-thread work-groups); headline = device event time, e2e = host enqueue to event completion",
                verify: Some(Verify {
                    what: "nyx_tensor::add (native CPU f32 kernel)",
                    tolerance: 1e-6,
                    reference: cpu,
                }),
            },
            s,
            || Ok(Some(ga.add(&gb, s).map_err(gpu_error)?)),
        )?);
    }
    {
        let n = 1_048_576usize;
        let a = det_f32(912, n, 5.0);
        let ga = ctx.upload_f32(&[n], &a, s).map_err(gpu_error)?;
        let ta = Tensor::from_slice_f32(&[n], &a).map_err(|e| e.to_string())?;
        let cpu = nyx_tensor::silu(&ta)
            .map_err(|e| e.to_string())?
            .to_vec_f32();
        rows.push(build_gpu_row(
            &ctx,
            GpuBenchSpec {
                name: "gpu.elementwise.silu_1M_f32",
                category: "gpu_kernel",
                shape: "1,048,576 f32 SiLU activation",
                warmup: 5,
                reps: 30,
                flops_per_iter: None,
                bytes_per_iter: Some((n * 4 * 2) as u64),
                working_set_bytes: (n * 4 * 2) as i64,
                notes: "OpenCL C SiLU x*sigmoid(x) with numerically stable sigmoid; headline = device event time, e2e in extras",
                verify: Some(Verify {
                    what: "nyx_tensor::silu (native CPU f32 kernel)",
                    tolerance: 1e-5,
                    reference: cpu,
                }),
            },
            s,
            || Ok(Some(ga.silu(s).map_err(gpu_error)?)),
        )?);
    }

    // ---- GEMV [1024,1024] x [1024] ----------------------------------------
    {
        let (m, k) = (1024usize, 1024usize);
        let a = f32_tensor(&[m, k], 920, 0.5)?;
        let x = f32_tensor(&[k], 921, 1.0)?;
        let ga = ctx.upload_tensor(&a, s).map_err(gpu_error)?;
        let gx = ctx.upload_tensor(&x, s).map_err(gpu_error)?;
        let cpu = nyx_tensor::matmul(&a, &x.reshape(&[k, 1]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
            .reshape(&[m])
            .map_err(|e| e.to_string())?
            .to_vec_f32();
        rows.push(build_gpu_row(
            &ctx,
            GpuBenchSpec {
                name: "gpu.gemv.1024x1024_f32",
                category: "gpu_kernel",
                shape: "1024x1024 @ 1024 -> 1024",
                warmup: 5,
                reps: 30,
                flops_per_iter: Some(2.0 * (m * k) as f64),
                bytes_per_iter: Some(((m * k + k + m) * 4) as u64),
                working_set_bytes: ((m * k + k + m) * 4) as i64,
                notes: "OpenCL C GEMV: one 64-thread work-group per output row with local-memory reduction; 2*M*K FLOPs",
                verify: Some(Verify {
                    what: "nyx_tensor::matmul(A, x as column) (native CPU f32 kernel)",
                    tolerance: 5e-3,
                    reference: cpu,
                }),
            },
            s,
            || Ok(Some(ga.gemv(&gx, s).map_err(gpu_error)?)),
        )?);
    }

    // ---- GEMM 512x512 (matches CPU row tensor.matmul.512x512_f32) ----------
    {
        let n = 512usize;
        let a = f32_tensor(&[n, n], 1, 0.5)?;
        let b = f32_tensor(&[n, n], 2, 0.5)?;
        let ga = ctx.upload_tensor(&a, s).map_err(gpu_error)?;
        let gb = ctx.upload_tensor(&b, s).map_err(gpu_error)?;
        let cpu = nyx_tensor::matmul(&a, &b)
            .map_err(|e| e.to_string())?
            .to_vec_f32();
        rows.push(build_gpu_row(
            &ctx,
            GpuBenchSpec {
                name: "gpu.gemm.512x512_f32",
                category: "gpu_kernel",
                shape: "512x512 @ 512x512",
                warmup: 3,
                reps: 30,
                flops_per_iter: Some(2.0 * (n * n * n) as f64),
                bytes_per_iter: None,
                working_set_bytes: (3 * n * n * 4) as i64,
                notes: "OpenCL C GEMM with 16x16 local-memory tiles (one work-item per output element); 2*N^3 FLOPs; inputs uploaded once, square device buffers created once (not timed)",
                verify: Some(Verify {
                    what: "nyx_tensor::matmul 512x512 (native CPU f32 AVX1 kernel)",
                    tolerance: 5e-3,
                    reference: cpu,
                }),
            },
            s,
            || Ok(Some(ga.matmul(&gb, s).map_err(gpu_error)?)),
        )?);
    }

    // ---- reduction: sum of 1M f32 -----------------------------------------
    // `sum_all` over 1M elements launches TWO in-order kernels (1M -> 1024
    // partials, then 1024 -> 1), so the last event only describes the tiny
    // final stage.  The headline is therefore the host wall time of the full
    // op (enqueue through completion of the last kernel); the final-stage
    // event duration is reported as an extra.
    {
        let n = 1_048_576usize;
        let a = det_f32(930, n, 1.0);
        let ga = ctx.upload_f32(&[n], &a, s).map_err(gpu_error)?;
        let ta = Tensor::from_slice_f32(&[n], &a).map_err(|e| e.to_string())?;
        let cpu_sum = nyx_tensor::sum_all(&ta)
            .map_err(|e| e.to_string())?
            .to_vec_f64()[0] as f32;
        let warmup = 5usize;
        let reps = 30usize;
        for _ in 0..warmup {
            let gs = ga.sum_all(s).map_err(gpu_error)?;
            let ev = s.last_event().ok_or("no event after sum_all")?;
            ev.wait().map_err(gpu_error)?;
            drop(gs);
        }
        let mut e2e_raw = Vec::with_capacity(reps);
        let mut last_stage = Vec::with_capacity(reps);
        let mut last_out = None;
        for _ in 0..reps {
            let t0 = Instant::now();
            let gs = ga.sum_all(s).map_err(gpu_error)?;
            let ev = s
                .last_event()
                .ok_or_else(|| "sum_all did not record an OpenCL event".to_string())?;
            ev.wait().map_err(gpu_error)?;
            e2e_raw.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_stage.push(ev.profiling().map_err(gpu_error)?.duration_ms());
            last_out = Some(gs);
        }
        let gs = last_out.expect("sum output");
        let got = ctx.download_f32(&gs, s).map_err(gpu_error)?;
        let diff = (got[0] - cpu_sum).abs();
        let tol = 0.25f32;
        let verified = diff.is_finite() && diff <= tol;
        let fp = fingerprint_f32(&got);
        let timing = Timing::from_raw(e2e_raw.clone());
        let rate = if timing.median_ms > 0.0 {
            1000.0 / timing.median_ms
        } else {
            0.0
        };
        let mut extra = device_extras(&info);
        extra.push(("execution_verified".to_string(), Json::Bool(true)));
        extra.push((
            "timing_source".to_string(),
            Json::str("host_wall_clock: enqueue of all stages -> completion of last kernel event (full op, 2 in-order kernel launches)"),
        ));
        let last_stage_median = describe_samples(&last_stage).median_ms;
        extra.push((
            "last_stage_kernel_event_ms_median".to_string(),
            Json::float(round6(last_stage_median)),
        ));
        extra.push((
            "last_stage_kernel_event_ms_raw".to_string(),
            Json::Array(last_stage.iter().map(|x| Json::float(round6(*x))).collect()),
        ));
        extra.push((
            "e2e_timing_source".to_string(),
            Json::str("same as headline (full op host wall time)"),
        ));
        extra.push((
            "e2e_raw_timings_ms".to_string(),
            Json::Array(e2e_raw.iter().map(|x| Json::float(round6(*x))).collect()),
        ));
        extra.push((
            "e2e_median_ms".to_string(),
            Json::float(round6(timing.median_ms)),
        ));
        let e2e_st = describe_samples(&e2e_raw);
        let mut e2e_st_json = Json::obj();
        e2e_st_json.set("n", Json::int(e2e_st.n as i64));
        e2e_st_json.set("median_ms", Json::float(round6(e2e_st.median_ms)));
        e2e_st_json.set("min_ms", Json::float(round6(e2e_st.min_ms)));
        e2e_st_json.set("max_ms", Json::float(round6(e2e_st.max_ms)));
        e2e_st_json.set("ci95_low_ms", Json::float(round6(e2e_st.ci95_low_ms)));
        e2e_st_json.set("ci95_high_ms", Json::float(round6(e2e_st.ci95_high_ms)));
        e2e_st_json.set("ci95_method", Json::str(e2e_st.ci95_method));
        e2e_st_json.set("raw_available", Json::Bool(true));
        extra.push(("e2e_statistics".to_string(), e2e_st_json));
        extra.push(("reps".to_string(), Json::int(reps as i64)));
        extra.push(("bytes_per_iter".to_string(), Json::int((n * 4) as i64)));
        extra.push((
            "working_set_bytes_estimate".to_string(),
            Json::int((n * 4) as i64),
        ));
        extra.push((
            "verified_against".to_string(),
            Json::str("nyx_tensor::sum_all (CPU f64 accumulation, cast to f32)"),
        ));
        extra.push((
            "max_abs_diff_vs_cpu".to_string(),
            Json::float(round6(diff as f64)),
        ));
        extra.push((
            "verification_tolerance".to_string(),
            Json::float(round6(tol as f64)),
        ));
        extra.push(("result_verified".to_string(), Json::Bool(verified)));
        let row = row_from_timing(
            "gpu.reduction.sum_1M_f32",
            "gpu_kernel",
            "1,048,576 f32 -> scalar sum",
            "float32",
            warmup,
            timing,
            rate,
            "ops/s",
            Some(n as f64),
            Some(fp),
            extra,
            "OpenCL C two-stage tree reduction: 256 threads x 4 elements per 1024-element chunk. The op is two in-order kernel launches, so the headline is the host wall time of the complete sum_all call (enqueue -> last kernel complete); the last-stage event duration (tiny) is reported separately.",
        );
        println!(
            "{:<40} full-op {:>9.4} ms  last-stage kernel {:>8.4} ms  {:>9.2} ops/s  verified={}",
            row.name, row.per_iter_ms, last_stage_median, row.rate, verified
        );
        rows.push(row);
    }

    // ---- softmax [256, 1024] (matches CPU row) -----------------------------
    {
        let x = f32_tensor(&[256, 1024], 21, 4.0)?;
        let gx = ctx.upload_tensor(&x, s).map_err(gpu_error)?;
        let cpu = nyx_tensor::softmax(&x, -1)
            .map_err(|e| e.to_string())?
            .to_vec_f32();
        rows.push(build_gpu_row(
            &ctx,
            GpuBenchSpec {
                name: "gpu.softmax.256x1024_f32",
                category: "gpu_kernel",
                shape: "256 rows x 1024 cols, axis=-1",
                warmup: 5,
                reps: 30,
                flops_per_iter: None,
                bytes_per_iter: Some((256 * 1024 * 4 * 2) as u64),
                working_set_bytes: 2 * 256 * 1024 * 4,
                notes: "OpenCL C row softmax: one 256-thread work-group per row with local max/sum reductions and exp; stable max-subtracted",
                verify: Some(Verify {
                    what: "nyx_tensor::softmax(axis=-1) (native CPU f32 kernel)",
                    tolerance: 1e-5,
                    reference: cpu,
                }),
            },
            s,
            || Ok(Some(gx.softmax(s).map_err(gpu_error)?)),
        )?);
    }

    // ---- layernorm [256, 512] (matches CPU row) ----------------------------
    {
        let x = f32_tensor(&[256, 512], 31, 1.5)?;
        let w = f32_scaled_tensor(&[512], 32, 0.5, 1.0)?;
        let b = f32_tensor(&[512], 33, 0.25)?;
        let gx = ctx.upload_tensor(&x, s).map_err(gpu_error)?;
        let gw = ctx.upload_tensor(&w, s).map_err(gpu_error)?;
        let gb = ctx.upload_tensor(&b, s).map_err(gpu_error)?;
        let cpu = nyx_tensor::layer_norm(&x, &[512], Some(&w), Some(&b), 1e-5)
            .map_err(|e| e.to_string())?
            .to_vec_f32();
        rows.push(build_gpu_row(
            &ctx,
            GpuBenchSpec {
                name: "gpu.layernorm.256x512_f32",
                category: "gpu_kernel",
                shape: "256 rows x 512 cols, affine weight+bias, eps=1e-5",
                warmup: 5,
                reps: 30,
                flops_per_iter: None,
                bytes_per_iter: Some(((256 * 512 * 2 + 512 * 2) * 4) as u64),
                working_set_bytes: ((256 * 512 * 2 + 512 * 2) * 4) as i64,
                notes: "OpenCL C LayerNorm: one 256-thread work-group per row, local reductions for mean and biased variance, rsqrt, affine scale/shift",
                verify: Some(Verify {
                    what: "nyx_tensor::layer_norm (native CPU f32 kernel)",
                    tolerance: 1e-3,
                    reference: cpu,
                }),
            },
            s,
            || Ok(Some(gx.layer_norm(&gw, &gb, 1e-5, s).map_err(gpu_error)?)),
        )?);
    }

    // ---- fused attention [16,128,64] (matches CPU row 4x4x128x64) ----------
    {
        let (b, h, seq, d) = (4usize, 4usize, 128usize, 64usize);
        let heads = b * h;
        let q = f32_tensor(&[heads, seq, d], 51, 0.5)?;
        let k = f32_tensor(&[heads, seq, d], 52, 0.5)?;
        let v = f32_tensor(&[heads, seq, d], 53, 0.5)?;
        let gq = ctx.upload_tensor(&q, s).map_err(gpu_error)?;
        let gk = ctx.upload_tensor(&k, s).map_err(gpu_error)?;
        let gv = ctx.upload_tensor(&v, s).map_err(gpu_error)?;
        // CPU reference with identical math: Q@K^T * 0.125 -> softmax(-1) -> @V.
        let kt = k.transpose(1, 2).map_err(|e| e.to_string())?;
        let scores = nyx_tensor::mul_scalar(
            &nyx_tensor::matmul(&q, &kt).map_err(|e| e.to_string())?,
            0.125,
        )
        .map_err(|e| e.to_string())?;
        let probs = nyx_tensor::softmax(&scores, -1).map_err(|e| e.to_string())?;
        let cpu = nyx_tensor::matmul(&probs, &v)
            .map_err(|e| e.to_string())?
            .to_vec_f32();
        let scale = 0.125f32;
        rows.push(build_gpu_row(
            &ctx,
            GpuBenchSpec {
                name: "gpu.attention.4x4x128x64_f32",
                category: "gpu_kernel",
                shape: "B=4, H=4, S=128, D=64 (head-major 16x128x64), non-causal",
                warmup: 3,
                reps: 30,
                flops_per_iter: Some(2.0 * 2.0 * (b * h * seq * seq * d) as f64),
                bytes_per_iter: None,
                working_set_bytes: (3 * heads * seq * d * 4) as i64,
                notes: "OpenCL C fused scaled dot-product attention: one 64-thread work-group per (head, query row) with single-pass online softmax and 4 dim accumulators per work-item (head_dim <= 256). This is a simple fused online-softmax kernel, not FlashAttention. scale=0.125 applied inside the kernel; Q@K^T, softmax and P@V all inside one launch",
                verify: Some(Verify {
                    what: "CPU reference: nyx_tensor matmul(Q, K^T) * 0.125 -> softmax(-1) -> matmul(P, V)",
                    tolerance: 2e-3,
                    reference: cpu,
                }),
            },
            s,
            || {
                Ok(Some(
                    gq.attention(&gk, &gv, heads, seq, seq, d, false, scale, s)
                        .map_err(gpu_error)?,
                ))
            },
        )?);
    }

    Ok(rows)
}
