//! Scheduler and determinism tests for the shared tensor thread pool and the
//! row-parallel softmax / LayerNorm / RMSNorm paths.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use nyx_tensor::cpu;
use nyx_tensor::{
    configured_threads, layer_norm, physical_cores, rms_norm, softmax, Tensor,
    ROW_PARALLEL_MIN_ELEMS,
};

fn lcg_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn physical_core_count_is_bounded_by_configured_threads() {
    let logical = configured_threads();
    let physical = physical_cores();
    assert!(physical >= 1, "physical cores must be positive");
    assert!(
        physical <= logical,
        "physical cores {} exceed configured threads {}",
        physical,
        logical
    );
}

#[test]
fn row_batch_below_threshold_runs_serially_on_caller_thread() {
    let rows = 32usize;
    let row_len = 64usize; // 2_048 elements < ROW_PARALLEL_MIN_ELEMS
    assert!(rows * row_len < ROW_PARALLEL_MIN_ELEMS);
    let mut out = vec![f32::NAN; rows * row_len];
    let caller = std::thread::current().id();
    let off_caller = AtomicBool::new(false);
    let calls = AtomicUsize::new(0);
    cpu::parallel_rows_f32(&mut out, rows, row_len, |r, dst| {
        if std::thread::current().id() != caller {
            off_caller.store(true, Ordering::Relaxed);
        }
        calls.fetch_add(1, Ordering::Relaxed);
        for (j, slot) in dst.iter_mut().enumerate() {
            *slot = (r * row_len + j) as f32;
        }
    });
    assert!(
        !off_caller.load(Ordering::Relaxed),
        "small row batch must stay on the caller thread"
    );
    assert_eq!(calls.load(Ordering::Relaxed), rows);
    for r in 0..rows {
        for j in 0..row_len {
            assert_eq!(out[r * row_len + j], (r * row_len + j) as f32);
        }
    }
}

#[test]
fn row_batch_at_or_above_threshold_writes_every_row_once_and_repeats() {
    for &(rows, row_len) in &[(64usize, 512usize), (128, 256), (33, 1000)] {
        assert!(rows * row_len >= ROW_PARALLEL_MIN_ELEMS);
        let mut out = vec![f32::NAN; rows * row_len];
        for round in 0..8usize {
            out.fill(f32::NAN);
            let calls = AtomicUsize::new(0);
            cpu::parallel_rows_f32(&mut out, rows, row_len, |r, dst| {
                calls.fetch_add(1, Ordering::Relaxed);
                for (j, slot) in dst.iter_mut().enumerate() {
                    *slot = ((r * 131 + j * 17 + round * 3) % 4096) as f32;
                }
            });
            assert_eq!(calls.load(Ordering::Relaxed), rows);
            for r in 0..rows {
                for j in 0..row_len {
                    let want = ((r * 131 + j * 17 + round * 3) % 4096) as f32;
                    assert_eq!(
                        out[r * row_len + j],
                        want,
                        "rows={} row_len={} round={} r={} j={}",
                        rows,
                        row_len,
                        round,
                        r,
                        j
                    );
                }
            }
        }
    }
}

#[test]
fn concurrent_dispatchers_do_not_deadlock_or_corrupt() {
    let mut handles = Vec::new();
    for t in 0usize..4 {
        handles.push(std::thread::spawn(move || {
            let tasks = 37usize;
            let out: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(usize::MAX)).collect();
            for round in 0usize..40 {
                for slot in &out {
                    slot.store(usize::MAX, Ordering::Relaxed);
                }
                cpu::parallel_for(tasks, 4, |i| {
                    out[i].store((t + 1) * 10_000 + round * 100 + i, Ordering::Relaxed);
                });
                for (i, slot) in out.iter().enumerate() {
                    assert_eq!(
                        slot.load(Ordering::Relaxed),
                        (t + 1) * 10_000 + round * 100 + i
                    );
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("dispatcher thread panicked");
    }
}

#[test]
fn parallel_softmax_batch_matches_single_row_bitwise() {
    let rows = 64usize;
    let cols = 512usize;
    assert!(rows * cols >= ROW_PARALLEL_MIN_ELEMS);
    let data = lcg_f32(rows * cols, 0x5eed_5151, 2.5);
    let batched = Tensor::from_slice_f32(&[rows, cols], &data).unwrap();
    let got = softmax(&batched, 1).unwrap().to_vec_f32();
    for r in 0..rows {
        let row = Tensor::from_slice_f32(&[1, cols], &data[r * cols..(r + 1) * cols]).unwrap();
        let want = softmax(&row, 1).unwrap().to_vec_f32();
        for (j, expect) in want.iter().enumerate() {
            assert_eq!(
                got[r * cols + j].to_bits(),
                expect.to_bits(),
                "softmax row {} col {}",
                r,
                j
            );
        }
    }
    let again = softmax(&batched, 1).unwrap().to_vec_f32();
    for (a, b) in got.iter().zip(again.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn parallel_norm_batches_match_single_row_bitwise() {
    let rows = 128usize;
    let cols = 256usize;
    assert!(rows * cols >= ROW_PARALLEL_MIN_ELEMS);
    let data = lcg_f32(rows * cols, 0x0bad_7701, 3.0);
    let weight = lcg_f32(cols, 0x1111_2222, 1.25);
    let bias = lcg_f32(cols, 0x3333_4444, 0.5);
    let x_batch = Tensor::from_slice_f32(&[rows, cols], &data).unwrap();
    let w = Tensor::from_slice_f32(&[cols], &weight).unwrap();
    let b = Tensor::from_slice_f32(&[cols], &bias).unwrap();

    let ln_batch = layer_norm(&x_batch, &[cols], Some(&w), Some(&b), 1e-5)
        .unwrap()
        .to_vec_f32();
    let rms_batch = rms_norm(&x_batch, &[cols], Some(&w), 1e-6)
        .unwrap()
        .to_vec_f32();
    for r in 0..rows {
        let row = Tensor::from_slice_f32(&[1, cols], &data[r * cols..(r + 1) * cols]).unwrap();
        let ln_one = layer_norm(&row, &[cols], Some(&w), Some(&b), 1e-5)
            .unwrap()
            .to_vec_f32();
        let rms_one = rms_norm(&row, &[cols], Some(&w), 1e-6)
            .unwrap()
            .to_vec_f32();
        for j in 0..cols {
            let k = r * cols + j;
            assert_eq!(
                ln_batch[k].to_bits(),
                ln_one[j].to_bits(),
                "layer_norm row {} col {}",
                r,
                j
            );
            assert_eq!(
                rms_batch[k].to_bits(),
                rms_one[j].to_bits(),
                "rms_norm row {} col {}",
                r,
                j
            );
        }
    }
}

#[test]
fn mixed_small_and_large_teams_do_not_skip_work_or_wrap_counters() {
    // Alternate 2-thread and full-team dispatch across several concurrent
    // callers.  A worker that is not selected for a small team must never
    // mistake the next large team's participant count for its own, and every
    // task of every dispatch must run exactly once.
    let mut handles = Vec::new();
    for t in 0usize..4 {
        handles.push(std::thread::spawn(move || {
            for round in 0usize..60 {
                let threads = if round % 3 == 0 {
                    2
                } else {
                    configured_threads().max(2)
                };
                let tasks = 53usize;
                let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                let want = t * 100_000 + round * 1000;
                cpu::parallel_for(tasks, threads, |i| {
                    let spins = (i * 131 + round * 17 + t) % 97;
                    for _ in 0..spins {
                        std::hint::spin_loop();
                    }
                    hits[i].store(want + i + 1, Ordering::Relaxed);
                });
                for (i, slot) in hits.iter().enumerate() {
                    assert_eq!(
                        slot.load(Ordering::Relaxed),
                        want + i + 1,
                        "round={} i={}",
                        round,
                        i
                    );
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("dispatcher thread panicked");
    }
}

#[test]
fn panicking_parallel_job_propagates_and_leaves_pool_usable() {
    let result = std::panic::catch_unwind(|| {
        cpu::parallel_for(16, configured_threads().max(2), |i| {
            if i == 7 {
                panic!("intentional worker panic");
            }
        });
    });
    assert!(result.is_err(), "parallel_for must propagate job panics");
    let tasks = 64usize;
    let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
    cpu::parallel_for(tasks, configured_threads().max(2), |i| {
        hits[i].store(i + 1, Ordering::Relaxed);
    });
    for (i, slot) in hits.iter().enumerate() {
        assert_eq!(slot.load(Ordering::Relaxed), i + 1);
    }
}

#[test]
fn helper_panics_propagate_in_every_round() {
    let threads = configured_threads().max(2);
    let tasks = threads * 8;
    for round in 0..40usize {
        let result = std::panic::catch_unwind(|| {
            cpu::parallel_for(tasks, threads, |i| {
                if i == tasks - 1 {
                    panic!("helper panic round {}", round);
                }
            });
        });
        assert!(
            result.is_err(),
            "panic in task {} was swallowed in round {}",
            tasks - 1,
            round
        );
    }
    // The pool stays usable after repeated helper panics.
    let tasks = 64usize;
    let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
    cpu::parallel_for(tasks, threads, |i| {
        hits[i].store(i + 1, Ordering::Relaxed);
    });
    for (i, slot) in hits.iter().enumerate() {
        assert_eq!(slot.load(Ordering::Relaxed), i + 1);
    }
}

#[test]
fn nested_pool_requests_run_inline_without_deadlock() {
    let threads = configured_threads().max(2);
    let n = 20_003usize;
    let xs: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.013).sin() * 5.0 + (i as f32) * 0.0001)
        .collect();
    let mut want = vec![0f32; n];
    cpu::tanh_f32(&xs, &mut want);
    let ys: Vec<f64> = xs.iter().map(|&v| v as f64 * 0.25).collect();
    let mut want64 = ys.clone();
    nyx_tensor::vecmath::unary_f64(nyx_tensor::vecmath::MathUnary::Tanh, &mut want64);

    // Each outer job task requests a full elementwise team.  Because the
    // caller is already a pool participant, the nested dispatch must run its
    // chunks inline on that thread instead of waiting for the single dispatch
    // slot it is itself occupying.
    let tasks = threads.min(4);
    let mut nested32: Vec<Vec<f32>> = (0..tasks).map(|_| vec![0f32; n]).collect();
    let mut nested64: Vec<Vec<f64>> = (0..tasks).map(|_| ys.clone()).collect();
    let ptrs32: Vec<usize> = nested32
        .iter_mut()
        .map(|v| v.as_mut_ptr() as usize)
        .collect();
    let ptrs64: Vec<usize> = nested64
        .iter_mut()
        .map(|v| v.as_mut_ptr() as usize)
        .collect();
    let xs_addr = xs.as_ptr() as usize;
    let want_addr = want.as_ptr() as usize;
    let want64_addr = want64.as_ptr() as usize;
    cpu::parallel_for(tasks, threads, |ti| {
        // SAFETY: task `ti` exclusively owns `nested32[ti]`/`nested64[ti]`, `xs`
        // and the expected vectors are immutable for the synchronous call.
        let out = unsafe { std::slice::from_raw_parts_mut(ptrs32[ti] as *mut f32, n) };
        let x = unsafe { std::slice::from_raw_parts(xs_addr as *const f32, n) };
        cpu::tanh_f32(x, out);
        let buf = unsafe { std::slice::from_raw_parts_mut(ptrs64[ti] as *mut f64, n) };
        nyx_tensor::vecmath::unary_f64(nyx_tensor::vecmath::MathUnary::Tanh, buf);
        let want_s = unsafe { std::slice::from_raw_parts(want_addr as *const f32, n) };
        let want64_s = unsafe { std::slice::from_raw_parts(want64_addr as *const f64, n) };
        for i in 0..n {
            assert_eq!(out[i].to_bits(), want_s[i].to_bits());
            assert_eq!(buf[i].to_bits(), want64_s[i].to_bits());
        }
    });
    for ti in 0..tasks {
        for i in 0..n {
            assert_eq!(nested32[ti][i].to_bits(), want[i].to_bits());
            assert_eq!(nested64[ti][i].to_bits(), want64[i].to_bits());
        }
    }
}

#[test]
fn concurrent_callers_of_parallel_elementwise_match_serial_bits() {
    let n = 16_389usize;
    let base: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0071).sin() * 9.0).collect();
    let mut want = vec![0f32; n];
    cpu::sigmoid_f32(&base, &mut want);
    let mut handles = Vec::new();
    for t in 0..4usize {
        let base = base.clone();
        let want = want.clone();
        handles.push(std::thread::spawn(move || {
            for round in 0..10usize {
                let mut out = vec![f32::NAN; n];
                cpu::sigmoid_f32(&base, &mut out);
                for i in 0..n {
                    assert_eq!(
                        out[i].to_bits(),
                        want[i].to_bits(),
                        "thread={t} round={round} i={i}"
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("concurrent elementwise caller panicked");
    }
}
