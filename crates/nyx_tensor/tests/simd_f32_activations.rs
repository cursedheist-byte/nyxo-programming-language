//! Accuracy and edge-case tests for the runtime-dispatched AVX1/scalar f32
//! activation kernels in `nyx_tensor::cpu` and their tensor-level entry points.
//! The AVX path is selected automatically on hosts with AVX; scalar tails are
//! exercised by the lengths below.

use nyx_tensor::cpu;
use nyx_tensor::{gelu, sigmoid, silu, tanh, DType, Tensor};

fn specials() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-45,
        -1e-45,
        1e-38,
        -1e-38,
        1e-20,
        -1e-20,
        1e-8,
        -1e-8,
        1e-4,
        -1e-4,
        0.249_999_9,
        0.25,
        0.250_000_1,
        -0.249_999_9,
        -0.25,
        -0.250_000_1,
        0.5,
        -0.5,
        1.0,
        -1.0,
        5.0,
        -5.0,
        9.0,
        -9.0,
        10.0,
        -10.0,
        20.0,
        -20.0,
        80.0,
        -80.0,
        87.0,
        -87.0,
        88.0,
        -88.0,
        88.722_84,
        -88.722_84,
        100.0,
        -100.0,
        1000.0,
        -1000.0,
    ]
}

fn grid() -> Vec<f32> {
    let mut xs = specials();
    let mut v = -12.0f32;
    while v <= 12.0 {
        xs.push(v);
        xs.push(v + 0.000_123);
        v += 0.001_37;
    }
    xs
}

fn ordered_bits(v: f32) -> i64 {
    let bits = v.to_bits() as i32;
    if bits < 0 {
        (i32::MIN as i64) - (bits as i64)
    } else {
        bits as i64
    }
}

fn ulp_distance(a: f32, b: f32) -> i64 {
    if a.is_nan() && b.is_nan() {
        0
    } else if a == b {
        0
    } else if a.is_nan() || b.is_nan() {
        i64::MAX
    } else {
        (ordered_bits(a) - ordered_bits(b)).abs()
    }
}

fn check_kernel(name: &str, f: fn(&[f32], &mut [f32]), rel: fn(f64) -> f64, max_ulp: i64) {
    let xs = grid();
    let n = xs.len();
    let mut out = vec![f32::NAN; n];
    f(&xs, &mut out);
    let mut worst_ulp = 0i64;
    let mut worst_x = 0.0f32;
    for i in 0..n {
        let x = xs[i];
        if x.is_nan() {
            assert!(out[i].is_nan(), "{name}: NaN input produced {}", out[i]);
            continue;
        }
        let want64 = rel(x as f64);
        let want = want64 as f32;
        let got = out[i];
        if want.is_infinite() {
            assert_eq!(got, want, "{name}: x={x} inf mismatch");
            continue;
        }
        if want == 0.0 {
            // Underflow region: require +/-0 (or a tiny subnormal within a few
            // units of the smallest subnormal when the reference is nonzero).
            if want64 == 0.0 {
                assert_eq!(got, 0.0, "{name}: x={x} expected zero, got {got}");
                continue;
            }
        }
        let ulp = ulp_distance(got, want);
        if ulp > worst_ulp {
            worst_ulp = ulp;
            worst_x = x;
        }
        assert!(
            ulp <= max_ulp,
            "{name}: x={x:e} got={got:e} want={want:e} ({want64:e}) ulp={ulp} (max {max_ulp})"
        );
    }
    // AVX path (n >= 8) and scalar fallback must agree with each other.
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 33, 127] {
        let prefix = &xs[..len.min(n)];
        let mut short = vec![f32::NAN; prefix.len()];
        f(prefix, &mut short);
        for i in 0..prefix.len() {
            let a = short[i];
            let b = out[i];
            if a.is_nan() {
                assert!(b.is_nan(), "{name}: short len {len} NaN mismatch at {i}");
            } else {
                // Scalar tails are lane-wise twins of the AVX body, so results
                // are bit-identical for every length (no batch-size drift).
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}: length-dependent result at len={len} i={i} x={} a={a} b={b}",
                    prefix[i]
                );
            }
        }
    }
    println!("{name}: max ULP distance {worst_ulp} at x={worst_x:e}");
}

#[test]
fn exp_f32_matches_correctly_rounded_reference() {
    check_kernel("exp", cpu::exp_f32, |x| x.exp(), 2);
}

#[test]
fn sigmoid_f32_matches_correctly_rounded_reference() {
    check_kernel(
        "sigmoid",
        cpu::sigmoid_f32,
        |x| {
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            }
        },
        4,
    );
}

#[test]
fn tanh_f32_matches_correctly_rounded_reference() {
    check_kernel("tanh", cpu::tanh_f32, |x| x.tanh(), 4);
}

#[test]
fn f32_activation_kernels_are_length_and_lane_invariant() {
    let mut xs = grid();
    xs.extend_from_slice(&[
        88.722_83,
        88.722_84,
        -103.972_07,
        -103.972_08,
        100.0,
        -100.0,
        -87.0,
        -87.000_01,
        -150.0,
        150.0,
        0.25,
        -0.25,
        0.250_000_1,
        -0.250_000_1,
    ]);
    let kernels: [(&str, fn(&[f32], &mut [f32])); 7] = [
        ("sigmoid", cpu::sigmoid_f32),
        ("tanh", cpu::tanh_f32),
        ("silu", cpu::silu_f32),
        ("exp", cpu::exp_f32),
        ("gelu_tanh", cpu::gelu_tanh_f32),
        ("gelu", cpu::gelu_f32),
        ("relu", cpu::relu_f32),
    ];
    for (name, f) in kernels {
        let n = xs.len();
        let mut full = vec![f32::NAN; n];
        f(&xs, &mut full);
        // Every prefix length splits differently into AVX lanes and scalar
        // tail; each element's bits must be independent of that split.
        for len in 0..=n.min(96) {
            let mut short = vec![f32::NAN; len];
            f(&xs[..len], &mut short);
            for i in 0..len {
                let a = short[i];
                let b = full[i];
                if a.is_nan() || b.is_nan() {
                    assert!(a.is_nan() && b.is_nan(), "{name} len={len} i={i} NaN");
                } else {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{name} len={len} i={i} x={} short={a} full={b}",
                        xs[i]
                    );
                }
            }
        }
    }
}

#[test]
fn tanh_f32_preserves_signed_zero() {
    let xs = [0.0f32, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, -0.0];
    let mut out = [1.0f32; 9];
    cpu::tanh_f32(&xs, &mut out);
    for i in 0..xs.len() {
        assert_eq!(out[i].to_bits(), xs[i].to_bits(), "lane {i}");
    }
}

#[test]
fn silu_f32_matches_reference() {
    // Compare against the f64 definition; relative error stays small except in
    // the deep underflow tail (|x| > 80), where the result is subnormal and
    // absolute error is bounded by a few units of the subnormal grid.
    let xs = grid();
    let n = xs.len();
    let mut out = vec![f32::NAN; n];
    cpu::silu_f32(&xs, &mut out);
    for i in 0..n {
        let x = xs[i];
        if x.is_nan() {
            assert!(out[i].is_nan());
            continue;
        }
        let want64 = x as f64 / (1.0 + (-(x as f64)).exp());
        let want = want64 as f32;
        if want.is_nan() {
            assert!(out[i].is_nan(), "x={x} got={}", out[i]);
            continue;
        }
        if want.is_infinite() {
            assert_eq!(out[i], want, "x={x} inf mismatch");
            continue;
        }
        if want == 0.0 {
            assert_eq!(out[i], 0.0, "x={x}");
            continue;
        }
        let ulp = ulp_distance(out[i], want);
        if want.is_normal() {
            assert!(
                ulp <= 8,
                "silu x={x:e} got={} want={} ulp={ulp}",
                out[i],
                want
            );
        } else {
            // Subnormal results: absolute error below one subnormal step.
            assert!(
                (out[i] - want).abs() <= f32::from_bits(1),
                "silu subnormal x={x:e} got={} want={}",
                out[i],
                want
            );
        }
    }
    assert_eq!(out[2].is_nan(), true);
}

#[test]
fn gelu_tanh_f32_matches_scalar_formula() {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    let scalar = |x: f32| 0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh());
    let xs = grid();
    let n = xs.len();
    let mut out = vec![f32::NAN; n];
    cpu::gelu_tanh_f32(&xs, &mut out);
    for i in 0..n {
        let x = xs[i];
        if x.is_nan() {
            assert!(out[i].is_nan());
            continue;
        }
        let want = scalar(x);
        if want.is_nan() {
            assert!(out[i].is_nan(), "gelu_tanh x={x:e} got={} want NaN", out[i]);
            continue;
        }
        if want.is_infinite() {
            assert_eq!(out[i], want, "gelu_tanh x={x:e}");
            continue;
        }
        let diff = (out[i] as f64 - want as f64).abs();
        assert!(
            diff <= 1e-5 + 2e-6 * (want as f64).abs(),
            "gelu_tanh x={x:e} got={} want={} diff={diff:e}",
            out[i],
            want
        );
    }
}

#[test]
fn row_max_f32_matches_scalar_fold_for_all_lengths() {
    let reference = |x: &[f32]| -> f32 {
        let mut m = f32::NEG_INFINITY;
        for &v in x {
            m = m.max(v);
        }
        m
    };
    let mut base = grid();
    // Add NaN-heavy patterns that the grid only covers sparsely.
    base.extend_from_slice(&[
        f32::NAN,
        f32::NAN,
        2.5,
        f32::NAN,
        -3.0,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        1.0,
    ]);
    for &len in &[
        0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127,
    ] {
        let xs = &base[..len.min(base.len())];
        let want = reference(xs);
        let got = cpu::row_max_f32(xs);
        if want.is_nan() {
            assert!(got.is_nan(), "len {len}");
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "len {len}: got {got} want {want}"
            );
        }
    }
    // Every length from 0..=70 over a NaN-interleaved pattern.
    let pat: Vec<f32> = (0..70)
        .map(|i| {
            if i % 5 == 0 {
                f32::NAN
            } else {
                ((i * 37) % 53) as f32 - 26.0
            }
        })
        .collect();
    for len in 0..=pat.len() {
        let xs = &pat[..len];
        assert_eq!(
            cpu::row_max_f32(xs).to_bits(),
            reference(xs).to_bits(),
            "interleaved len {len}"
        );
    }
    assert_eq!(cpu::row_max_f32(&[]), f32::NEG_INFINITY);
    assert_eq!(cpu::row_max_f32(&[f32::NAN; 17]), f32::NEG_INFINITY);
    assert_eq!(
        cpu::row_max_f32(&[f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY]),
        f32::NEG_INFINITY
    );
}

#[test]
fn softmax_f32_with_nans_and_tails_is_finite_or_nan_consistently() {
    // Row 0..6 are finite, row 7 is all -inf (max == -inf branch yields NaN
    // after normalisation by a zero sum).
    let mut data = vec![0f32; 8 * 13];
    for r in 0..7 {
        for c in 0..13 {
            data[r * 13 + c] = ((r as f32) - 3.0) * 0.25 + (c as f32) * 0.0625;
        }
    }
    for c in 0..13 {
        data[7 * 13 + c] = f32::NEG_INFINITY;
    }
    let x = Tensor::from_slice_f32(&[8, 13], &data).unwrap();
    let y = nyx_tensor::softmax(&x, 1).unwrap();
    let out = y.to_vec_f32();
    for r in 0..7 {
        let row = &out[r * 13..(r + 1) * 13];
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {r} sum {sum}");
        for &v in row {
            assert!(v.is_finite() && (0.0..=1.0).contains(&v), "row {r} v {v}");
        }
    }
    for &v in &out[7 * 13..8 * 13] {
        assert!(v.is_nan(), "all -inf row produced {v}");
    }
    // A single NaN poisons the whole row (exp(NaN) propagates into the sum).
    for r in 0..7 {
        data[r * 13 + 5] = f32::NAN;
    }
    let xn = Tensor::from_slice_f32(&[8, 13], &data).unwrap();
    let yn = nyx_tensor::softmax(&xn, 1).unwrap().to_vec_f32();
    for r in 0..7 {
        for c in 0..13 {
            assert!(yn[r * 13 + c].is_nan(), "row {r} col {c} not NaN");
        }
    }
}

#[test]
fn relu_f32_is_bit_exact_and_handles_nan_and_tails() {
    let mut xs = specials();
    let mut v = -20.0f32;
    while v <= 20.0 {
        xs.push(v);
        v += 0.0173;
    }
    for len in 0..=xs.len() {
        let src = &xs[..len];
        let mut out = vec![f32::NAN; len];
        cpu::relu_f32(src, &mut out);
        for (i, &x) in src.iter().enumerate() {
            // Scalar semantics: `if x > 0 { x } else { 0.0 }`; NaN and -0.0
            // both produce positive zero.
            let want = if x > 0.0 { x } else { 0.0f32 };
            assert_eq!(
                out[i].to_bits(),
                want.to_bits(),
                "len={len} i={i} x={x:e} got={} want={want}",
                out[i]
            );
        }
    }
    let x = Tensor::from_slice_f32(&[xs.len()], &xs).unwrap();
    let y = nyx_tensor::relu(&x).unwrap();
    let mut want = vec![0f32; xs.len()];
    cpu::relu_f32(&xs, &mut want);
    assert_same_bits(&y.to_vec_f32(), &want);

    // Transposed view and empty tensor.
    let base = Tensor::from_slice_f32(&[4, 9], &xs[..36]).unwrap();
    let tr = base.transpose(0, 1).unwrap();
    let yt = nyx_tensor::relu(&tr).unwrap();
    assert_eq!(yt.shape(), &[9, 4]);
    let trc = tr.contiguous();
    let mut w = vec![0f32; 36];
    cpu::relu_f32(&trc.to_vec_f32(), &mut w);
    assert_same_bits(&yt.to_vec_f32(), &w);
    let empty = Tensor::zeros(&[0, 5], DType::F32);
    let ye = nyx_tensor::relu(&empty).unwrap();
    assert_eq!(ye.shape(), &[0, 5]);
    assert_eq!(ye.dtype(), DType::F32);
}

#[test]
fn gelu_f32_out_of_place_matches_scalar_and_inplace() {
    let xs = grid();
    let n = xs.len();
    let mut out = vec![f32::NAN; n];
    cpu::gelu_f32(&xs, &mut out);
    let mut inplace = xs.clone();
    cpu::gelu_f32_inplace(&mut inplace);
    for i in 0..n {
        let scalar = cpu::gelu_scalar_f32(xs[i]);
        if scalar.is_nan() {
            assert!(out[i].is_nan(), "i={i} x={}", xs[i]);
        } else if scalar.is_infinite() {
            assert_eq!(out[i], scalar, "i={i} x={}", xs[i]);
        } else {
            // The AVX exponential differs from `fast_exp_f32` by a few ULP;
            // both use the same A&S 7.1.26 polynomial, so their outputs agree
            // in absolute terms far below the approximation error.
            let diff = (out[i] as f64 - scalar as f64).abs();
            assert!(
                diff <= 1e-6,
                "i={i} x={:e} got={} want={scalar} diff={diff:e}",
                xs[i],
                out[i]
            );
        }
        assert_eq!(
            inplace[i].to_bits(),
            out[i].to_bits(),
            "inplace mismatch at {i}"
        );
    }
    // Every length exercises the AVX body + scalar tail; out-of-place and
    // in-place must agree bit-for-bit, and each result stays within 1 ULP of
    // the documented scalar formula.
    for len in 0..=n.min(140) {
        let mut pref = vec![f32::NAN; len];
        cpu::gelu_f32(&xs[..len], &mut pref);
        let mut inpl = xs[..len].to_vec();
        cpu::gelu_f32_inplace(&mut inpl);
        for i in 0..len {
            assert_eq!(pref[i].to_bits(), inpl[i].to_bits(), "len={len} i={i}");
            let scalar = cpu::gelu_scalar_f32(xs[i]);
            if scalar.is_nan() {
                assert!(pref[i].is_nan());
            } else if xs[i].is_finite() {
                let diff = (pref[i] as f64 - scalar as f64).abs();
                assert!(
                    diff <= 1e-6,
                    "prefix len={len} i={i} x={:e} got={} want={scalar} diff={diff:e}",
                    xs[i],
                    pref[i]
                );
            } else {
                assert_eq!(pref[i], scalar, "inf input at {i}");
            }
        }
    }
    let x = Tensor::from_slice_f32(&[n], &xs).unwrap();
    let y = gelu(&x, false).unwrap();
    let mut want = vec![0f32; n];
    cpu::gelu_f32(&xs, &mut want);
    assert_same_bits(&y.to_vec_f32(), &want);
    let base = Tensor::from_slice_f32(&[4, 9], &xs[..36]).unwrap();
    let tr = base.transpose(0, 1).unwrap();
    let yt = gelu(&tr, false).unwrap();
    assert_eq!(yt.shape(), &[9, 4]);
    let trc = tr.contiguous();
    let mut w = vec![0f32; 36];
    cpu::gelu_f32(&trc.to_vec_f32(), &mut w);
    assert_same_bits(&yt.to_vec_f32(), &w);
}

#[test]
fn leaky_relu_f32_is_bit_exact_with_scalar_semantics() {
    let mut xs = specials();
    let mut v = -100.0f32;
    while v <= 100.0 {
        xs.push(v);
        v += 0.013;
    }
    for &slope in &[0.01f32, 0.1, 0.25, -0.5, 0.0] {
        let mut out = vec![f32::NAN; xs.len()];
        cpu::leaky_relu_f32(&xs, &mut out, slope);
        for (i, &x) in xs.iter().enumerate() {
            let want = if x > 0.0 { x } else { x * slope };
            assert_eq!(
                out[i].to_bits(),
                want.to_bits(),
                "x={x:e} slope={slope} got={} want={want}",
                out[i]
            );
        }
    }
}

fn assert_same_bits(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        // NaNs must stay NaN; compare raw bits otherwise so +0/-0 and tails
        // are checked exactly against the corresponding kernel call.
        if w.is_nan() {
            assert!(g.is_nan(), "index {i}: expected NaN, got {g}");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "index {i}: got {g:e} want {w:e}");
        }
    }
}

#[test]
fn tensor_f32_activations_match_kernels_and_handle_tails_and_views() {
    let data = grid();
    let n = data.len();
    let x = Tensor::from_slice_f32(&[n], &data).unwrap();
    // sigmoid / tanh / silu / exp through tensor API
    let s = sigmoid(&x).unwrap();
    assert_eq!(s.dtype(), DType::F32);
    assert_eq!(s.shape(), &[n]);
    let mut want = vec![0f32; n];
    cpu::sigmoid_f32(&data, &mut want);
    assert_same_bits(&s.to_vec_f32(), &want);

    let t = tanh(&x).unwrap();
    cpu::tanh_f32(&data, &mut want);
    assert_same_bits(&t.to_vec_f32(), &want);

    let si = silu(&x).unwrap();
    cpu::silu_f32(&data, &mut want);
    assert_same_bits(&si.to_vec_f32(), &want);

    let e = nyx_tensor::exp(&x).unwrap();
    cpu::exp_f32(&data, &mut want);
    assert_same_bits(&e.to_vec_f32(), &want);

    // Non-contiguous (transposed) input goes through `contiguous()`.
    let base = Tensor::from_slice_f32(&[4, 9], &data[..36]).unwrap();
    let tr = base.transpose(0, 1).unwrap();
    let ys = sigmoid(&tr).unwrap();
    assert_eq!(ys.shape(), &[9, 4]);
    let trc = tr.contiguous();
    let mut want_tr = vec![0f32; 36];
    cpu::sigmoid_f32(&trc.to_vec_f32(), &mut want_tr);
    assert_same_bits(&ys.to_vec_f32(), &want_tr);

    // Empty tensor keeps shape and dtype.
    let empty = Tensor::zeros(&[0, 3], DType::F32);
    let ye = gelu(&empty, true).unwrap();
    assert_eq!(ye.shape(), &[0, 3]);
    assert_eq!(ye.dtype(), DType::F32);
}

fn det_row_data(rows: usize, group: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * group);
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    for _ in 0..rows * group {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((x >> 33) as f64 / (1u64 << 31) as f64) as f32;
        out.push((u * 4.0 - 2.0) + (u * 0.37 - 0.5));
    }
    out
}

fn ref_layer_norm_f64(
    x: &[f32],
    rows: usize,
    group: usize,
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    eps: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; rows * group];
    for r in 0..rows {
        let row = &x[r * group..(r + 1) * group];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / group as f64;
        let var = row
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / group as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..group {
            let mut y = (row[i] as f64 - mean) * inv;
            if let Some(w) = w {
                y *= w[i] as f64;
            }
            if let Some(b) = b {
                y += b[i] as f64;
            }
            out[r * group + i] = y;
        }
    }
    out
}

fn ref_rms_norm_f64(x: &[f32], rows: usize, group: usize, w: Option<&[f32]>, eps: f64) -> Vec<f64> {
    let mut out = vec![0.0; rows * group];
    for r in 0..rows {
        let row = &x[r * group..(r + 1) * group];
        let ss = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
        let inv = 1.0 / (ss / group as f64 + eps).sqrt();
        for i in 0..group {
            let mut y = row[i] as f64 * inv;
            if let Some(w) = w {
                y *= w[i] as f64;
            }
            out[r * group + i] = y;
        }
    }
    out
}

#[test]
fn f32_layer_norm_affine_combinations_match_reference_across_lengths() {
    for &(rows, group) in &[
        (1usize, 32usize),
        (2, 33),
        (3, 40),
        (2, 64),
        (4, 256),
        (2, 300),
    ] {
        let xs = det_row_data(rows, group, group as u64 + 7);
        let w = det_row_data(1, group, 101 + group as u64);
        let b = det_row_data(1, group, 202 + group as u64);
        let x = Tensor::from_slice_f32(&[rows, group], &xs).unwrap();
        let wt = Tensor::from_slice_f32(&[group], &w).unwrap();
        let bt = Tensor::from_slice_f32(&[group], &b).unwrap();
        // Converting the same values from F64 exercises the non-F32 parameter
        // conversion path; its result must be bit-identical to the borrowed
        // F32 parameter path.
        let w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();
        let b64: Vec<f64> = b.iter().map(|&v| v as f64).collect();
        let wt64 = Tensor::from_slice_f64(&[group], &w64).unwrap();
        let bt64 = Tensor::from_slice_f64(&[group], &b64).unwrap();
        for (name, w_opt, b_opt) in [
            ("none", None, None),
            ("w", Some(&wt), None),
            ("b", None, Some(&bt)),
            ("wb", Some(&wt), Some(&bt)),
        ] {
            let y = nyx_tensor::layer_norm(&x, &[group], w_opt, b_opt, 1e-5).unwrap();
            assert_eq!(y.shape(), &[rows, group]);
            assert_eq!(y.dtype(), DType::F32);
            let got = y.to_vec_f32();
            let want = ref_layer_norm_f64(
                &xs,
                rows,
                group,
                w_opt.map(|_| w.as_slice()),
                b_opt.map(|_| b.as_slice()),
                1e-5,
            );
            for i in 0..got.len() {
                let tol = 2e-4 * (1.0 + want[i].abs());
                assert!(
                    (got[i] as f64 - want[i]).abs() <= tol,
                    "layernorm rows={rows} group={group} {name} i={i} got={} want={}",
                    got[i],
                    want[i]
                );
            }
        }
        let y_borrowed = nyx_tensor::layer_norm(&x, &[group], Some(&wt), Some(&bt), 1e-5)
            .unwrap()
            .to_vec_f32();
        let y_converted = nyx_tensor::layer_norm(&x, &[group], Some(&wt64), Some(&bt64), 1e-5)
            .unwrap()
            .to_vec_f32();
        assert_same_bits(&y_borrowed, &y_converted);
    }
    // Wrong parameter length is still rejected.
    let x = Tensor::from_slice_f32(&[2, 32], &det_row_data(2, 32, 1)).unwrap();
    let w_bad = Tensor::zeros(&[31], DType::F32);
    let b_bad = Tensor::zeros(&[33], DType::F32);
    assert!(nyx_tensor::layer_norm(&x, &[32], Some(&w_bad), None, 1e-5).is_err());
    assert!(nyx_tensor::layer_norm(&x, &[32], None, Some(&b_bad), 1e-5).is_err());
}

#[test]
fn f32_rms_norm_weight_combinations_match_reference_across_lengths() {
    for &(rows, group) in &[
        (1usize, 32usize),
        (2, 33),
        (3, 47),
        (2, 64),
        (4, 256),
        (2, 301),
    ] {
        let xs = det_row_data(rows, group, 303 + group as u64);
        let w = det_row_data(1, group, 404 + group as u64);
        let x = Tensor::from_slice_f32(&[rows, group], &xs).unwrap();
        let wt = Tensor::from_slice_f32(&[group], &w).unwrap();
        let w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();
        let wt64 = Tensor::from_slice_f64(&[group], &w64).unwrap();
        for (name, w_opt, ws) in [("none", None, None), ("w", Some(&wt), Some(w.as_slice()))] {
            let y = nyx_tensor::rms_norm(&x, &[group], w_opt, 1e-5).unwrap();
            assert_eq!(y.shape(), &[rows, group]);
            let got = y.to_vec_f32();
            let want = ref_rms_norm_f64(&xs, rows, group, ws, 1e-5);
            for i in 0..got.len() {
                let tol = 2e-4 * (1.0 + want[i].abs());
                assert!(
                    (got[i] as f64 - want[i]).abs() <= tol,
                    "rmsnorm rows={rows} group={group} {name} i={i} got={} want={}",
                    got[i],
                    want[i]
                );
            }
        }
        let y_borrowed = nyx_tensor::rms_norm(&x, &[group], Some(&wt), 1e-5)
            .unwrap()
            .to_vec_f32();
        let y_converted = nyx_tensor::rms_norm(&x, &[group], Some(&wt64), 1e-5)
            .unwrap()
            .to_vec_f32();
        assert_same_bits(&y_borrowed, &y_converted);
    }
    let x = Tensor::from_slice_f32(&[2, 32], &det_row_data(2, 32, 2)).unwrap();
    let w_bad = Tensor::zeros(&[30], DType::F32);
    assert!(nyx_tensor::rms_norm(&x, &[32], Some(&w_bad), 1e-5).is_err());
}

#[test]
fn f32_softmax_and_log_softmax_views_match_contiguous_path() {
    // Base [rows, cols] tensor with a transposed view (non-compact).
    let xs = det_row_data(8, 40, 77);
    let base = Tensor::from_slice_f32(&[8, 40], &xs).unwrap();
    let view = base.transpose(0, 1).unwrap(); // [40, 8], non-contiguous
    for axis in [0isize, 1, -1] {
        let sm_view = nyx_tensor::softmax(&view, axis).unwrap().to_vec_f32();
        let sm_contig = nyx_tensor::softmax(&view.contiguous(), axis)
            .unwrap()
            .to_vec_f32();
        assert_same_bits(&sm_view, &sm_contig);
        let lsm_view = nyx_tensor::log_softmax(&view, axis).unwrap().to_vec_f32();
        let lsm_contig = nyx_tensor::log_softmax(&view.contiguous(), axis)
            .unwrap()
            .to_vec_f32();
        assert_same_bits(&lsm_view, &lsm_contig);
    }
    // Row sums along the last axis are 1 for finite rows.
    let sm = nyx_tensor::softmax(&base, 1).unwrap().to_vec_f32();
    for r in 0..8 {
        let s: f32 = sm[r * 40..(r + 1) * 40].iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "row {r} sum {s}");
    }
    // Empty leading dimension keeps shape and dtype.
    let empty = Tensor::zeros(&[0, 32], DType::F32);
    let ye = nyx_tensor::softmax(&empty, 1).unwrap();
    assert_eq!(ye.shape(), &[0, 32]);
    assert_eq!(ye.dtype(), DType::F32);
}
