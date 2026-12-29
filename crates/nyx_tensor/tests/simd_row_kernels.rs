//! Accuracy tests for the runtime-dispatched row kernels in `nyx_tensor::cpu`
//! (f32 softmax exp/sum, LayerNorm and RMSNorm rows).  The AVX1 paths are
//! exercised automatically when the host supports AVX; scalar references are
//! computed independently in f64.

use nyx_tensor::cpu;

fn lcg_values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn softmax_exp_row_matches_scalar_reference() {
    for &n in &[8usize, 9, 15, 16, 31, 32, 33, 64, 127, 512, 513] {
        let mut x = lcg_values(n, 0x1234 + n as u64, 12.0);
        if n >= 4 {
            x[0] = -1000.0;
            x[1] = 0.0;
            x[n / 2] = -87.5;
            x[n - 1] = -0.25;
        }
        let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut dst = vec![f32::NAN; n];
        let sum = cpu::softmax_exp_row_f32(&x, &mut dst, m);
        let mut ref_sum64 = 0.0f64;
        for i in 0..n {
            let want = cpu::fast_exp_f32(x[i] - m);
            let got = dst[i];
            ref_sum64 += want as f64;
            if want == 0.0 {
                assert_eq!(got, 0.0, "n={} i={} x={}", n, i, x[i]);
            } else {
                let ulp = (want.abs() * 1.0e-6).max(f32::MIN_POSITIVE);
                assert!(
                    (got - want).abs() <= 4.0 * ulp,
                    "n={} i={} x={} got={} want={}",
                    n,
                    i,
                    x[i],
                    got,
                    want
                );
            }
        }
        let ref_sum = ref_sum64 as f32;
        assert!(
            (sum - ref_sum).abs() <= 1.0e-5 * ref_sum.max(1.0),
            "n={} sum={} ref_sum={}",
            n,
            sum,
            ref_sum
        );
    }
}

#[test]
fn softmax_exp_row_handles_nonpositive_extremes() {
    let x = [0.0f32, -1.0, -88.0, -104.0, -f32::INFINITY, -87.33];
    let m = 0.0f32;
    let mut dst = [f32::NAN; 6];
    let sum = cpu::softmax_exp_row_f32(&x, &mut dst, m);
    assert_eq!(dst[0], 1.0);
    assert_eq!(dst[3], 0.0);
    assert_eq!(dst[4], 0.0);
    assert!(dst[1] > 0.36 && dst[1] < 0.38);
    assert!(dst[2] > 0.0 && dst[2] < 1.0e-36);
    assert!(sum > 1.0 && sum < 1.5);
}

#[test]
fn layer_norm_row_matches_f64_reference() {
    for &group in &[4usize, 17, 32, 40, 64, 128, 512, 777] {
        let x = lcg_values(group, 0xABC + group as u64, 6.0);
        let w = lcg_values(group, 0xDEF + group as u64, 1.5);
        let b = lcg_values(group, 0x555 + group as u64, 0.75);
        let eps = 1.0e-5f32;
        let mean64 = x.iter().map(|&v| v as f64).sum::<f64>() / group as f64;
        let var64 = x
            .iter()
            .map(|&v| {
                let d = v as f64 - mean64;
                d * d
            })
            .sum::<f64>()
            / group as f64;
        let inv64 = 1.0 / (var64 + eps as f64).sqrt();
        // Scalar path (< 32) and AVX1 path (>= 32) are both checked here.
        for (iw, ib, wslice, bslice) in [
            (false, false, None, None),
            (true, false, Some(w.as_slice()), None),
            (false, true, None, Some(b.as_slice())),
            (true, true, Some(w.as_slice()), Some(b.as_slice())),
        ] {
            let mut dst = vec![f32::NAN; group];
            cpu::layer_norm_row_f32(&x, &mut dst, wslice, bslice, eps, 1.0f32 / group as f32);
            for i in 0..group {
                let mut want = (x[i] as f64 - mean64) * inv64;
                if iw {
                    want *= w[i] as f64;
                }
                if ib {
                    want += b[i] as f64;
                }
                let tol = 2.0e-4 * want.abs().max(1.0);
                assert!(
                    (dst[i] as f64 - want).abs() <= tol,
                    "group={} w={} b={} i={} got={} want={}",
                    group,
                    iw,
                    ib,
                    i,
                    dst[i],
                    want
                );
            }
        }
    }
}

#[test]
fn rms_norm_row_matches_f64_reference() {
    for &group in &[4usize, 17, 32, 40, 64, 128, 512, 777] {
        let x = lcg_values(group, 0x777 + group as u64, 6.0);
        let w = lcg_values(group, 0x888 + group as u64, 1.5);
        let eps = 1.0e-6f32;
        let ss64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
        let inv64 = 1.0 / (ss64 / group as f64 + eps as f64).sqrt();
        for (iw, wslice) in [(false, None), (true, Some(w.as_slice()))] {
            let mut dst = vec![f32::NAN; group];
            cpu::rms_norm_row_f32(&x, &mut dst, wslice, eps, 1.0f32 / group as f32);
            for i in 0..group {
                let mut want = x[i] as f64 * inv64;
                if iw {
                    want *= w[i] as f64;
                }
                let tol = 2.0e-4 * want.abs().max(1.0);
                assert!(
                    (dst[i] as f64 - want).abs() <= tol,
                    "group={} w={} i={} got={} want={}",
                    group,
                    iw,
                    i,
                    dst[i],
                    want
                );
            }
        }
    }
}

#[test]
fn norm_rows_handle_zero_and_constant_inputs() {
    let zeros = vec![0.0f32; 64];
    let ones = vec![3.0f32; 64];
    for (x, rms_expect) in [(&zeros[..], 0.0f32), (&ones[..], 1.0f32)] {
        let mut dst = vec![f32::NAN; x.len()];
        cpu::layer_norm_row_f32(x, &mut dst, None, None, 1.0e-5, 1.0 / 64.0);
        for &v in &dst {
            assert!(v.abs() < 1.0e-5, "layer_norm constant row gave {}", v);
        }
        let mut dst = vec![f32::NAN; x.len()];
        cpu::rms_norm_row_f32(x, &mut dst, None, 1.0e-6, 1.0 / 64.0);
        for &v in &dst {
            assert!(
                v.is_finite() && (v - rms_expect).abs() < 1.0e-5,
                "rms_norm gave {} expected {}",
                v,
                rms_expect
            );
        }
    }
}
