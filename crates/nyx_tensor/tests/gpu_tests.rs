//! Real-GPU backend tests (OpenCL).
//!
//! Every test calls [`open_or_skip`]: if OpenCL or a usable GPU device is not
//! present, the test prints the explicit probe/open reason and returns without
//! pretending the GPU ran.  When a GPU is present every operation is executed
//! on the device and compared against the native CPU kernels or a host
//! reference.

use std::sync::Arc;

use nyx_tensor::gpu::*;
use nyx_tensor::*;

fn open_or_skip(test: &str) -> Option<GpuContext> {
    let probe = probe_opencl();
    if !probe.available {
        eprintln!("[{}] skipping GPU test: {}", test, probe.reason);
        return None;
    }
    match GpuContext::open_default() {
        Ok(ctx) => Some(ctx),
        Err(GpuError::Unavailable(reason)) => {
            eprintln!("[{}] skipping GPU test: {}", test, reason);
            None
        }
        Err(e) => panic!("[{}] GPU context open failed unexpectedly: {}", test, e),
    }
}

fn det(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let base = seed.wrapping_mul(12345).wrapping_add(12345);
    for i in 0..len {
        let k = ((i as u64).wrapping_mul(1103515245).wrapping_add(base) % 2048) as f32;
        out.push((k / 1024.0 - 1.0) * scale);
    }
    out
}

fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let mut m = 0.0f32;
    for (g, w) in got.iter().zip(want) {
        assert!(!g.is_nan(), "GPU result contains NaN");
        let d = (g - w).abs();
        if d > m {
            m = d;
        }
    }
    m
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    let m = max_abs_diff(got, want);
    assert!(
        m <= tol,
        "{}: max abs diff {} exceeds tolerance {}",
        what,
        m,
        tol
    );
}

fn scalar(v: f64) -> f32 {
    v as f32
}

#[test]
fn opencl_probe_reports_gpu_only() {
    let probe = probe_opencl();
    for p in &probe.platforms {
        assert!(!p.name.is_empty());
    }
    for d in &probe.devices {
        assert!(d.device_available, "usable device must report available");
        assert!(d.compiler_available, "usable device must have a compiler");
        assert!(!d.name.is_empty());
        assert!(d.max_work_group_size >= 256);
        assert!(d.global_memory_bytes > 0);
        assert!(d.compute_units > 0);
        assert!(
            !probe
                .excluded_cpu_devices
                .iter()
                .any(|c| c.starts_with(&format!("{} ", d.name))),
            "a CPU OpenCL device must never be returned as a GPU device"
        );
    }
    assert_eq!(probe.available, !probe.devices.is_empty());
    if !probe.available {
        assert!(!probe.reason.is_empty());
        eprintln!("OpenCL GPU unavailable: {}", probe.reason);
    } else {
        for (i, d) in probe.devices.iter().enumerate() {
            assert_eq!(d.index, i, "GPU device indices are dense");
        }
    }
}

#[test]
fn gpu_self_test_executes_on_device() {
    let Some(ctx) = open_or_skip("self_test") else {
        return;
    };
    let info = ctx.device_info().clone();
    let st = ctx.verify_execution().expect("GPU self-test execution");
    assert!(st.passed, "GPU self-test failed: {:?}", st);
    assert_eq!(st.device_name, info.name);
    assert!(st.max_abs_error <= 1e-4, "add error {}", st.max_abs_error);
    assert!(
        st.sum_abs_error <= st.expected_sum.abs().max(1.0) * 1e-4,
        "sum error {}",
        st.sum_abs_error
    );
    assert!(st.e2e_ms > 0.0);
    assert!(st.kernel_ms >= 0.0);
    eprintln!(
        "GPU self-test passed on {}: max_abs_error={}, sum_abs_error={}, compile={:.1} ms, kernel={:.3} ms, e2e={:.3} ms",
        info.name, st.max_abs_error, st.sum_abs_error, ctx.program_build_ms(), st.kernel_ms, st.e2e_ms
    );
}

#[test]
fn gpu_elementwise_and_activations_match_cpu() {
    let Some(ctx) = open_or_skip("elementwise") else {
        return;
    };
    let s = ctx.default_stream();
    let n = 1031usize;
    let a = det(1, n, 3.0);
    let b = det(2, n, 2.0);
    let ta = Tensor::from_slice_f32(&[n], &a).unwrap();
    let tb = Tensor::from_slice_f32(&[n], &b).unwrap();
    let ga = ctx.upload_tensor(&ta, s).unwrap();
    let gb = ctx.upload_tensor(&tb, s).unwrap();
    assert_eq!(ga.shape(), &[n]);
    assert_eq!(ga.len_bytes(), n * 4);
    assert_eq!(ga.dtype(), DType::F32);

    close(
        &ctx.download_f32(&ga.add(&gb, s).unwrap(), s).unwrap(),
        &add(&ta, &tb).unwrap().to_vec_f32(),
        1e-6,
        "add",
    );
    close(
        &ctx.download_f32(&ga.sub(&gb, s).unwrap(), s).unwrap(),
        &sub(&ta, &tb).unwrap().to_vec_f32(),
        1e-6,
        "sub",
    );
    close(
        &ctx.download_f32(&ga.mul(&gb, s).unwrap(), s).unwrap(),
        &mul(&ta, &tb).unwrap().to_vec_f32(),
        1e-6,
        "mul",
    );
    close(
        &ctx.download_f32(&ga.add_scalar(0.375, s).unwrap(), s)
            .unwrap(),
        &add_scalar(&ta, 0.375).unwrap().to_vec_f32(),
        1e-6,
        "add_scalar",
    );
    close(
        &ctx.download_f32(&ga.mul_scalar(-0.625, s).unwrap(), s)
            .unwrap(),
        &mul_scalar(&ta, -0.625).unwrap().to_vec_f32(),
        1e-6,
        "mul_scalar",
    );
    let act =
        Tensor::from_slice_f32(&[8], &[-5.0, -1.0, -0.25, 0.0, 0.25, 1.0, 3.0, 12.0]).unwrap();
    let gact = ctx.upload_tensor(&act, s).unwrap();
    close(
        &ctx.download_f32(&gact.relu(s).unwrap(), s).unwrap(),
        &relu(&act).unwrap().to_vec_f32(),
        0.0,
        "relu",
    );
    for (name, got, want, tol) in [
        (
            "sigmoid",
            ctx.download_f32(&gact.sigmoid(s).unwrap(), s).unwrap(),
            sigmoid(&act).unwrap().to_vec_f32(),
            2e-6,
        ),
        (
            "tanh",
            ctx.download_f32(&gact.tanh(s).unwrap(), s).unwrap(),
            tanh(&act).unwrap().to_vec_f32(),
            2e-6,
        ),
        (
            "silu",
            ctx.download_f32(&gact.silu(s).unwrap(), s).unwrap(),
            silu(&act).unwrap().to_vec_f32(),
            2e-6,
        ),
        (
            "gelu",
            ctx.download_f32(&gact.gelu(false, s).unwrap(), s).unwrap(),
            gelu(&act, false).unwrap().to_vec_f32(),
            5e-6,
        ),
        (
            "gelu_tanh",
            ctx.download_f32(&gact.gelu(true, s).unwrap(), s).unwrap(),
            gelu(&act, true).unwrap().to_vec_f32(),
            5e-6,
        ),
    ] {
        close(&got, &want, tol, name);
    }

    // Non-contiguous CPU view: upload preserves logical row-major order.
    let base = Tensor::from_slice_f32(&[4, 5], &det(9, 20, 1.5)).unwrap();
    let view = base.transpose(0, 1).unwrap();
    assert!(!view.is_contiguous());
    let gview = ctx.upload_tensor(&view, s).unwrap();
    assert_eq!(gview.shape(), &[5, 4]);
    close(
        &ctx.download_f32(&gview, s).unwrap(),
        &view.to_vec_f32(),
        0.0,
        "non-contiguous upload",
    );

    // Empty tensor round-trip.
    let ge = ctx.upload_f32(&[0, 3], &[], s).unwrap();
    assert_eq!(ge.numel(), 0);
    assert_eq!(ge.len_bytes(), 0);
    let ge2 = ge.add(&ge, s).unwrap();
    assert_eq!(ge2.shape(), &[0, 3]);
    assert!(ge2.to_vec_f32(s).unwrap().is_empty());
}

#[test]
fn gpu_matmul_and_gemv_match_cpu() {
    let Some(ctx) = open_or_skip("matmul") else {
        return;
    };
    let s = ctx.default_stream();
    // Non-tile-multiple shapes exercise boundary predication in the 16x16 kernel.
    for &(m, k, n) in &[
        (1usize, 1usize, 1usize),
        (7, 9, 5),
        (37, 29, 41),
        (64, 64, 64),
    ] {
        let a = Tensor::from_slice_f32(&[m, k], &det(10 + m as u64, m * k, 1.0)).unwrap();
        let b = Tensor::from_slice_f32(&[k, n], &det(20 + n as u64, k * n, 1.0)).unwrap();
        let ga = ctx.upload_tensor(&a, s).unwrap();
        let gb = ctx.upload_tensor(&b, s).unwrap();
        let gc = ga.matmul(&gb, s).unwrap();
        assert_eq!(gc.shape(), &[m, n]);
        let got = ctx.download_f32(&gc, s).unwrap();
        let want = matmul(&a, &b).unwrap().to_vec_f32();
        let tol = 1e-4 * (k as f32).sqrt();
        close(&got, &want, tol, &format!("matmul {}x{}x{}", m, k, n));

        let x = Tensor::from_slice_f32(&[k], &det(30 + k as u64, k, 1.0)).unwrap();
        let gx = ctx.upload_tensor(&x, s).unwrap();
        let gy = ga.gemv(&gx, s).unwrap();
        assert_eq!(gy.shape(), &[m]);
        let got_v = ctx.download_f32(&gy, s).unwrap();
        let want_v = matmul(&a, &x.reshape(&[k, 1]).unwrap())
            .unwrap()
            .reshape(&[m])
            .unwrap()
            .to_vec_f32();
        close(
            &got_v,
            &want_v,
            1e-4 * (k as f32).sqrt(),
            &format!("gemv {}x{}", m, k),
        );
    }

    // Zero inner dimension -> zeros; zero rows/cols -> empty.
    let az = Tensor::from_slice_f32(&[3, 0], &[]).unwrap();
    let bz = Tensor::from_slice_f32(&[0, 2], &[]).unwrap();
    let gz = ctx
        .upload_tensor(&az, s)
        .unwrap()
        .matmul(&ctx.upload_tensor(&bz, s).unwrap(), s)
        .unwrap();
    assert_eq!(gz.shape(), &[3, 2]);
    assert_eq!(ctx.download_f32(&gz, s).unwrap(), vec![0.0; 6]);

    let a_empty = ctx.upload_f32(&[0, 4], &[], s).unwrap();
    let b4 = ctx.upload_f32(&[4, 3], &[1.0; 12], s).unwrap();
    let out = a_empty.matmul(&b4, s).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);

    // Shape errors are surfaced, not papered over.
    let bad = ctx.upload_f32(&[2, 2], &[1.0; 4], s).unwrap();
    match b4.matmul(&bad, s) {
        Err(GpuError::Shape(_)) => {}
        other => panic!("expected Shape error, got {:?}", other),
    }
}

#[test]
fn gpu_reductions_match_cpu() {
    let Some(ctx) = open_or_skip("reductions") else {
        return;
    };
    let s = ctx.default_stream();
    for &n in &[1usize, 7, 255, 256, 1024, 1025, 5000, 70_000] {
        let data = det(100 + n as u64, n, 1.0);
        let t = Tensor::from_slice_f32(&[n], &data).unwrap();
        let g = ctx.upload_tensor(&t, s).unwrap();
        let gs = g.sum_all(s).unwrap();
        assert!(gs.shape().is_empty());
        assert_eq!(gs.numel(), 1);
        let got_sum = ctx.download_f32(&gs, s).unwrap()[0];
        let want_sum = scalar(sum_all(&t).unwrap().to_vec_f64()[0]);
        let tol = (n as f32).sqrt() * 1e-4 + want_sum.abs() * 2e-5;
        assert!(
            (got_sum - want_sum).abs() <= tol,
            "sum n={}: got {} want {} tol {}",
            n,
            got_sum,
            want_sum,
            tol
        );
        let got_mean = ctx.download_f32(&g.mean_all(s).unwrap(), s).unwrap()[0];
        let want_mean = scalar(mean_all(&t).unwrap().to_vec_f64()[0]);
        assert!(
            (got_mean - want_mean).abs() <= tol / n as f32 + 2e-5,
            "mean n={}: got {} want {}",
            n,
            got_mean,
            want_mean
        );
        let got_max = ctx.download_f32(&g.max_all(s).unwrap(), s).unwrap()[0];
        let want_max = max_all(&t).unwrap() as f32;
        assert_eq!(got_max, want_max, "max n={}", n);
    }
    // All-negative data must not clamp max to 0.
    let neg = ctx.upload_f32(&[4], &[-5.5, -2.25, -9.0, -3.0], s).unwrap();
    assert_eq!(
        ctx.download_f32(&neg.max_all(s).unwrap(), s).unwrap()[0],
        -2.25
    );
    // Empty sum is zero; empty mean/max are explicit errors.
    let empty = ctx.upload_f32(&[0], &[], s).unwrap();
    assert_eq!(
        ctx.download_f32(&empty.sum_all(s).unwrap(), s).unwrap()[0],
        0.0
    );
    assert!(matches!(
        empty.mean_all(s),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        empty.max_all(s),
        Err(GpuError::InvalidArgument(_))
    ));
}

#[test]
fn gpu_softmax_and_layernorm_match_cpu() {
    let Some(ctx) = open_or_skip("softmax_layernorm") else {
        return;
    };
    let s = ctx.default_stream();
    for &(rows, cols) in &[(1usize, 1usize), (5, 37), (4, 256), (3, 1000)] {
        let t = Tensor::from_slice_f32(&[rows, cols], &det(200 + cols as u64, rows * cols, 4.0))
            .unwrap();
        let g = ctx.upload_tensor(&t, s).unwrap();
        close(
            &ctx.download_f32(&g.softmax(s).unwrap(), s).unwrap(),
            &softmax(&t, -1).unwrap().to_vec_f32(),
            2e-6,
            &format!("softmax {}x{}", rows, cols),
        );
        close(
            &ctx.download_f32(&g.log_softmax(s).unwrap(), s).unwrap(),
            &log_softmax(&t, -1).unwrap().to_vec_f32(),
            2e-5,
            &format!("log_softmax {}x{}", rows, cols),
        );
        let w = Tensor::from_slice_f32(&[cols], &det(300 + cols as u64, cols, 0.25)).unwrap();
        let b = Tensor::from_slice_f32(&[cols], &det(400 + cols as u64, cols, 0.5)).unwrap();
        let gw = ctx.upload_tensor(&w, s).unwrap();
        let gb = ctx.upload_tensor(&b, s).unwrap();
        let got = ctx
            .download_f32(&g.layer_norm(&gw, &gb, 1e-5, s).unwrap(), s)
            .unwrap();
        let want = layer_norm(&t, &[cols], Some(&w), Some(&b), 1e-5)
            .unwrap()
            .to_vec_f32();
        close(&got, &want, 2e-4, &format!("layer_norm {}x{}", rows, cols));
    }
    // 1-D softmax has a single row.
    let v = Tensor::from_slice_f32(&[33], &det(500, 33, 5.0)).unwrap();
    let gv = ctx.upload_tensor(&v, s).unwrap();
    close(
        &ctx.download_f32(&gv.softmax(s).unwrap(), s).unwrap(),
        &softmax(&v, -1).unwrap().to_vec_f32(),
        2e-6,
        "softmax 1-D",
    );
    // Large logits must not overflow thanks to max subtraction.
    let big = ctx
        .upload_f32(
            &[2, 4],
            &[
                1000.0, 1001.0, 999.0, 1000.0, -1000.0, -999.0, -1001.0, -1000.0,
            ],
            s,
        )
        .unwrap();
    let p = ctx.download_f32(&big.softmax(s).unwrap(), s).unwrap();
    assert!((p[..4].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!((p[4..].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(p.iter().all(|x| x.is_finite()));
}

fn attention_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    seq: usize,
    seq_kv: usize,
    dim: usize,
    causal: bool,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * seq * dim];
    for h in 0..heads {
        for i in 0..seq {
            let nkeys = if causal { (i + 1).min(seq_kv) } else { seq_kv };
            let mut scores = Vec::with_capacity(nkeys);
            let mut m = f32::NEG_INFINITY;
            for j in 0..nkeys {
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += q[(h * seq + i) * dim + d] as f64 * k[(h * seq_kv + j) * dim + d] as f64;
                }
                let sc = (dot as f32) * scale;
                m = m.max(sc);
                scores.push(sc);
            }
            let exps: Vec<f64> = scores.iter().map(|&s| ((s - m) as f64).exp()).collect();
            let denom: f64 = exps.iter().sum();
            for d in 0..dim {
                let mut acc = 0.0f64;
                for j in 0..nkeys {
                    acc += (exps[j] / denom) * v[(h * seq_kv + j) * dim + d] as f64;
                }
                out[(h * seq + i) * dim + d] = acc as f32;
            }
        }
    }
    out
}

#[test]
fn gpu_attention_matches_cpu_reference() {
    let Some(ctx) = open_or_skip("attention") else {
        return;
    };
    let s = ctx.default_stream();
    for &(heads, seq, seq_kv, dim, causal) in &[
        (1usize, 1usize, 1usize, 4usize, false),
        (2, 16, 16, 8, false),
        (2, 16, 16, 8, true),
        (1, 5, 9, 100, false), // cross-attention, dim not a multiple of 64
        (4, 32, 32, 64, true), // benchmark-like head count/shape
    ] {
        let q = det(600 + dim as u64, heads * seq * dim, 1.0);
        let k = det(610 + dim as u64, heads * seq_kv * dim, 1.0);
        let v = det(620 + dim as u64, heads * seq_kv * dim, 1.0);
        let gq = ctx.upload_f32(&[heads, seq, dim], &q, s).unwrap();
        let gk = ctx.upload_f32(&[heads, seq_kv, dim], &k, s).unwrap();
        let gv = ctx.upload_f32(&[heads, seq_kv, dim], &v, s).unwrap();
        let scale = 1.0 / (dim as f32).sqrt();
        let go = gq
            .attention(&gk, &gv, heads, seq, seq_kv, dim, causal, scale, s)
            .unwrap();
        assert_eq!(go.shape(), &[heads, seq, dim]);
        let got = ctx.download_f32(&go, s).unwrap();
        let want = attention_reference(&q, &k, &v, heads, seq, seq_kv, dim, causal, scale);
        close(
            &got,
            &want,
            2e-4,
            &format!(
                "attention h={} s={} kv={} d={} causal={}",
                heads, seq, seq_kv, dim, causal
            ),
        );
    }
    // Unsupported head dim and bad shapes are explicit errors.
    let q = ctx.upload_f32(&[1, 2, 260], &[0.0; 520], s).unwrap();
    let k = ctx.upload_f32(&[1, 2, 260], &[0.0; 520], s).unwrap();
    match q.attention(&k, &k, 1, 2, 2, 260, false, 1.0, s) {
        Err(GpuError::InvalidArgument(m)) => assert!(m.contains("256"), "{}", m),
        other => panic!("expected head_dim limit error, got {:?}", other),
    }
    let bad_k = ctx.upload_f32(&[1, 2, 8], &[0.0; 16], s).unwrap();
    let q2 = ctx.upload_f32(&[1, 2, 8], &[0.0; 16], s).unwrap();
    assert!(matches!(
        q2.attention(&bad_k, &bad_k, 1, 2, 3, 8, false, 1.0, s),
        Err(GpuError::Shape(_))
    ));
    let q_bad_shape = ctx.upload_f32(&[2, 2, 8], &[0.0; 32], s).unwrap();
    assert!(matches!(
        q_bad_shape.attention(&bad_k, &bad_k, 1, 2, 2, 8, false, 1.0, s),
        Err(GpuError::Shape(_))
    ));
}

#[test]
fn gpu_streams_events_and_buffer_reuse() {
    let Some(ctx) = open_or_skip("streams_events") else {
        return;
    };
    let s = ctx.default_stream();
    assert!(s.profiling_enabled());
    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = vec![1.25; n];
    let ga = ctx.upload_f32(&[n], &a, s).unwrap();
    let gb = ctx.upload_f32(&[n], &b, s).unwrap();
    let gc = ga.add(&gb, s).unwrap();
    let ev = s.last_event().expect("kernel event recorded");
    // Enqueue is asynchronous: before waiting, the kernel is queued or running
    // (or already complete on a fast device), never in an error state.
    assert!(matches!(
        ev.status().unwrap(),
        EventStatus::Queued | EventStatus::Submitted | EventStatus::Running | EventStatus::Complete
    ));
    ev.wait().unwrap();
    assert_eq!(ev.status().unwrap(), EventStatus::Complete);
    let prof = ev.profiling().unwrap();
    assert!(prof.end_ns >= prof.start_ns);
    assert!(prof.duration_ns() < 5_000_000_000, "sane duration");
    let out = ctx.download_f32(&gc, s).unwrap();
    for i in 0..n {
        assert!((out[i] - (a[i] + b[i])).abs() <= 1e-6);
    }
    // The D2H transfer also records a profiling event.
    let dev_ev = s.last_event().expect("transfer event recorded");
    let dev_prof = dev_ev.profiling().unwrap();
    assert!(dev_prof.end_ns >= dev_prof.start_ns);

    // Additional streams are independent queues; a non-profiling stream
    // rejects profiling queries with the OpenCL error code.
    let s2 = ctx.create_stream(true).unwrap();
    let s3 = ctx.create_stream(false).unwrap();
    assert!(!s3.profiling_enabled());
    // Chain two operations on s2 to check in-order execution.
    let x = ga.mul_scalar(2.0, &s2).unwrap();
    let y = x.add_scalar(3.0, &s2).unwrap();
    s2.finish().unwrap();
    let yv = ctx.download_f32(&y, &s2).unwrap();
    for i in 0..n {
        assert!((yv[i] - (a[i] * 2.0 + 3.0)).abs() <= 1e-5);
    }
    let ev2 = s2.last_event().unwrap();
    ev2.wait().unwrap();
    assert!(ev2.profiling().is_ok());
    assert_eq!(
        s3.last_event().map(|e| e.status().unwrap()),
        None,
        "no commands enqueued on s3 yet"
    );
    let z = ga.add(&gb, &s3).unwrap();
    s3.finish().unwrap();
    let ev3 = s3.last_event().unwrap();
    assert_eq!(ev3.status().unwrap(), EventStatus::Complete);
    assert_eq!(
        ev3.profiling().unwrap_err().code(),
        Some(-7),
        "profiling on a non-profiling queue returns CL_PROFILING_INFO_NOT_AVAILABLE"
    );
    assert_eq!(ctx.download_f32(&z, &s3).unwrap().len(), n);

    // Buffer pool: repeated same-size operations reuse device memory.
    let before = ctx.memory_stats();
    for _ in 0..32 {
        let up = ctx.upload_f32(&[n], &a, s).unwrap();
        let t = up.add(&gb, s).unwrap();
        let _ = t.to_vec_f32(s).unwrap();
    }
    let after = ctx.memory_stats();
    assert!(
        after.reuses >= before.reuses + 16,
        "expected pooled buffer reuse, before={:?} after={:?}",
        before,
        after
    );
    assert!(
        after.allocs - before.allocs <= 4,
        "pool should avoid repeated clCreateBuffer, delta allocs = {}",
        after.allocs - before.allocs
    );
    assert_eq!(
        after.live_buffers, before.live_buffers,
        "temporaries are dropped after each iteration"
    );
    assert!(after.kernels_launched >= before.kernels_launched + 32);
    assert!(after.bytes_h2d >= before.bytes_h2d + 32 * n as u64 * 4);
    assert!(after.bytes_d2h >= before.bytes_d2h + 32 * n as u64 * 4);
    let _ = ctx.memory_stats();
}

#[test]
fn gpu_errors_are_explicit() {
    if probe_opencl().available {
        match GpuContext::open(9999) {
            Err(GpuError::Unavailable(m)) => assert!(m.contains("9999"), "{}", m),
            other => panic!("expected Unavailable for bad device index, got {:?}", other),
        }
    }
    let Some(ctx) = open_or_skip("errors") else {
        return;
    };
    let s = ctx.default_stream();
    // Upload validation.
    assert!(matches!(
        ctx.upload_f32(&[2, 2], &[1.0, 2.0, 3.0], s),
        Err(GpuError::Shape(_))
    ));
    let f64t = Tensor::from_slice_f64(&[2], &[1.0, 2.0]).unwrap();
    assert!(matches!(
        ctx.upload_tensor(&f64t, s),
        Err(GpuError::UnsupportedDType(_))
    ));
    let i64t = Tensor::from_slice_i64(&[2], &[1, 2]).unwrap();
    assert!(matches!(
        ctx.upload_tensor(&i64t, s),
        Err(GpuError::UnsupportedDType(_))
    ));
    let a = ctx.upload_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0], s).unwrap();
    let b = ctx.upload_f32(&[3], &[1.0, 2.0, 3.0], s).unwrap();
    assert!(matches!(a.add(&b, s), Err(GpuError::Shape(_))));
    assert!(matches!(a.matmul(&b, s), Err(GpuError::Shape(_))));
    assert!(matches!(
        a.layer_norm(&b, &b, 1e-5, s),
        Err(GpuError::Shape(_))
    ));
    let scalar_t = ctx.upload_f32(&[], &[2.0], s).unwrap();
    assert!(matches!(scalar_t.softmax(s), Err(GpuError::Shape(_))));
    // Matrix with zero-width layer norm is rejected.
    let zero_cols = ctx.upload_f32(&[2, 0], &[], s).unwrap();
    let empty_w = ctx.upload_f32(&[0], &[], s).unwrap();
    assert!(matches!(
        zero_cols.layer_norm(&empty_w, &empty_w, 1e-5, s),
        Err(GpuError::InvalidArgument(_))
    ));
    // Explicit error messages are meaningful.
    let e = GpuError::OpenCl {
        api: "clTest",
        code: -5,
    };
    assert_eq!(e.code(), Some(-5));
    assert!(e.to_string().contains("CL_OUT_OF_RESOURCES"));
    // A second context can be opened and closed without disturbing the first.
    if probe_opencl().devices.len() >= 1 {
        let ctx2 = GpuContext::open(0).expect("second context");
        assert!(ctx2.verify_execution().unwrap().passed);
        // Buffers from different contexts cannot be mixed.
        let s2 = ctx2.default_stream();
        let other = ctx2.upload_f32(&[2, 2], &[0.0; 4], s2).unwrap();
        assert!(matches!(
            a.add(&other, s),
            Err(GpuError::InvalidArgument(_))
        ));
        assert!(matches!(a.add(&b, s2), Err(GpuError::InvalidArgument(_))));
        assert!(matches!(
            ctx.download_f32(&other, s),
            Err(GpuError::InvalidArgument(_))
        ));
    }
}

#[test]
fn gpu_concurrent_streams_and_cleanup() {
    let Some(ctx) = open_or_skip("concurrency") else {
        return;
    };
    let ctx = Arc::new(ctx);
    // Repeated allocation / release cycles.
    {
        let s = ctx.default_stream();
        let mut keep = Vec::new();
        for i in 0..48 {
            let n = 100 + (i % 7) * 64;
            let g = ctx.upload_f32(&[n], &vec![i as f32; n], s).unwrap();
            let h = g.mul_scalar(2.0, s).unwrap();
            if i % 5 == 0 {
                keep.push(h);
            }
        }
        let stats = ctx.memory_stats();
        assert!(stats.live_buffers >= keep.len());
        drop(keep);
        s.finish().unwrap();
        let after = ctx.memory_stats();
        assert!(after.pooled_buffers > 0);
        assert!(after.pooled_buffers <= 64);
    }
    // Concurrent uploads/ops on separate streams sharing one context.
    let mut handles = Vec::new();
    for t in 0..4usize {
        let ctx = ctx.clone();
        handles.push(std::thread::spawn(move || {
            let s = ctx.create_stream(true).unwrap();
            for rep in 0..8usize {
                let m = 24usize;
                let k = 16usize;
                let n = 20usize;
                let a = det(1000 + t as u64 * 100 + rep as u64, m * k, 1.0);
                let b = det(2000 + t as u64 * 100 + rep as u64, k * n, 1.0);
                let ta = Tensor::from_slice_f32(&[m, k], &a).unwrap();
                let tb = Tensor::from_slice_f32(&[k, n], &b).unwrap();
                let ga = ctx.upload_tensor(&ta, &s).unwrap();
                let gb = ctx.upload_tensor(&tb, &s).unwrap();
                let gc = ga.matmul(&gb, &s).unwrap();
                let got = ctx.download_f32(&gc, &s).unwrap();
                let want = matmul(&ta, &tb).unwrap().to_vec_f32();
                close(&got, &want, 1e-3, "concurrent matmul");
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread must not panic");
    }
    let after = ctx.memory_stats();
    assert_eq!(
        after.live_buffers, 0,
        "all worker tensors dropped: {:?}",
        after
    );
    // Context drops cleanly; reopening proves the runtime state is intact.
    drop(ctx);
    if let Ok(ctx3) = GpuContext::open_default() {
        assert!(ctx3.verify_execution().unwrap().passed);
    }
}
