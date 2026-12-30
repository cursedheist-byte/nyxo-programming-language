//! Numerical parity tests for the fused `linear` and `mse_loss` primitives
//! against the equivalent composed autograd graphs they replace.

use nyx_autograd::gradcheck::{gradcheck, GradCheckConfig};
use nyx_autograd::ops as A;
use nyx_autograd::*;
use nyx_tensor::ops as T;
use nyx_tensor::{DType, Tensor};

fn lcg_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (s >> 40) as u32 & 0x00ff_ffff;
        out.push(bits as f32 / 8_388_608.0 - 1.0);
    }
    out
}

fn lcg_f64(n: usize, seed: u64) -> Vec<f64> {
    lcg_f32(n, seed)
        .into_iter()
        .map(|v| v as f64 * 1.0000001)
        .collect()
}

fn tensor_f32(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_slice_f32(shape, &lcg_f32(n, seed)).unwrap()
}

fn tensor_f64(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_slice_f64(shape, &lcg_f64(n, seed)).unwrap()
}

fn assert_same_tensor(got: &Option<Tensor>, want: &Option<Tensor>, what: &str) {
    match (got, want) {
        (None, None) => {}
        (Some(g), Some(w)) => {
            assert_eq!(g.shape(), w.shape(), "{what}: shape");
            assert_eq!(g.dtype(), w.dtype(), "{what}: dtype");
            match g.dtype() {
                DType::F32 => {
                    let gv = g.to_vec_f32();
                    let wv = w.to_vec_f32();
                    for (i, (a, b)) in gv.iter().zip(wv.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{what}: element {i} got {a:?} want {b:?}"
                        );
                    }
                }
                DType::F64 => {
                    let gv = g.to_vec_f64();
                    let wv = w.to_vec_f64();
                    for (i, (a, b)) in gv.iter().zip(wv.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{what}: element {i} got {a:?} want {b:?}"
                        );
                    }
                }
                other => panic!("{what}: unexpected dtype {other}"),
            }
        }
        _ => panic!("{what}: missing gradient on one side"),
    }
}

fn assert_same_output(got: &Tensor, want: &Tensor, what: &str) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    assert_eq!(got.dtype(), want.dtype(), "{what}: dtype");
    match got.dtype() {
        DType::F32 => {
            let g = got.to_vec_f32();
            let w = want.to_vec_f32();
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{what}: element {i} got {a:?} want {b:?}"
                );
            }
        }
        DType::F64 => {
            let g = got.to_vec_f64();
            let w = want.to_vec_f64();
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{what}: element {i} got {a:?} want {b:?}"
                );
            }
        }
        other => panic!("{what}: unexpected dtype {other}"),
    }
}

struct LinearResult {
    out: Tensor,
    gx: Option<Tensor>,
    gw: Option<Tensor>,
    gb: Option<Tensor>,
}

fn run_linear(
    fused: bool,
    x_data: &Tensor,
    w_data: &Tensor,
    b_data: Option<&Tensor>,
    rg_x: bool,
    rg_w: bool,
    rg_b: bool,
    seed: &Tensor,
) -> LinearResult {
    let x = Var::new(x_data.clone(), rg_x);
    let w = Var::new(w_data.clone(), rg_w);
    let b = b_data.map(|t| Var::new(t.clone(), rg_b));
    let out = if fused {
        A::linear(&x, &w, b.as_ref()).unwrap()
    } else {
        let y = x.matmul(&w.t().unwrap()).unwrap();
        match &b {
            Some(b) => y.add(b).unwrap(),
            None => y,
        }
    };
    if out.requires_grad() {
        out.backward_from(seed).unwrap();
    }
    LinearResult {
        out: out.data(),
        gx: x.grad(),
        gw: w.grad(),
        gb: b.as_ref().and_then(|b| b.grad()),
    }
}

fn linear_seed(shape: &[usize], dtype: DType, seed: u64) -> Tensor {
    match dtype {
        DType::F32 => tensor_f32(shape, seed),
        DType::F64 => tensor_f64(shape, seed),
        other => panic!("unsupported {other}"),
    }
}

#[test]
fn linear_forward_and_backward_match_composite_graph() {
    // (input shape, out_features, in_features)
    let shapes: &[(&[usize], usize, usize)] = &[
        (&[64], 32, 64),
        (&[1, 64], 32, 64),
        (&[4, 64], 32, 64),
        (&[17, 64], 32, 64),
        (&[3, 5, 64], 32, 64),
        (&[5, 24], 48, 24),
        (&[3, 20], 7, 20),
    ];
    let mut seed_counter = 100u64;
    for &(x_shape, out_f, in_f) in shapes {
        let mut out_shape: Vec<usize> = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(out_f);
        for dtype in [DType::F32, DType::F64] {
            let mk = |shape: &[usize], s: u64| match dtype {
                DType::F32 => tensor_f32(shape, s),
                _ => tensor_f64(shape, s),
            };
            seed_counter += 1;
            let x = mk(x_shape, seed_counter);
            seed_counter += 1;
            let w = mk(&[out_f, in_f], seed_counter);
            seed_counter += 1;
            let b = mk(&[out_f], seed_counter);
            seed_counter += 1;
            let seed = mk(&out_shape, seed_counter);

            // Every combination of requires_grad flags, including none.
            for flags in [
                (false, false, false),
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (true, true, false),
                (true, false, true),
                (false, true, true),
                (true, true, true),
            ] {
                for bias_on in [false, true] {
                    if flags.2 && !bias_on {
                        continue;
                    }
                    let what = format!(
                        "linear {:?} out={} in={} {:?} flags={:?} bias={}",
                        x_shape, out_f, in_f, dtype, flags, bias_on
                    );
                    let bias = if bias_on { Some(&b) } else { None };
                    let fused = run_linear(true, &x, &w, bias, flags.0, flags.1, flags.2, &seed);
                    let comp = run_linear(false, &x, &w, bias, flags.0, flags.1, flags.2, &seed);
                    assert_same_output(&fused.out, &comp.out, &what);
                    assert_same_tensor(&fused.gx, &comp.gx, &format!("{what} gx"));
                    assert_same_tensor(&fused.gw, &comp.gw, &format!("{what} gw"));
                    assert_same_tensor(&fused.gb, &comp.gb, &format!("{what} gb"));
                    if !flags.0 && !flags.1 && !flags.2 {
                        assert!(fused.gx.is_none() && fused.gw.is_none() && fused.gb.is_none());
                    }
                }
            }
        }
    }
}

#[test]
fn linear_handles_non_contiguous_inputs_and_mixed_dtypes() {
    // Non-contiguous x: transpose of [64, 5] -> [5, 64].
    let x_base = tensor_f32(&[64, 5], 201);
    let x = x_base.transpose(0, 1).unwrap();
    assert!(!x.is_contiguous());
    // Contiguous packed-path weight.
    let w = tensor_f32(&[32, 64], 202);
    let b = tensor_f32(&[32], 203);
    let seed = tensor_f32(&[5, 32], 204);
    let fused = run_linear(true, &x, &w, Some(&b), true, true, true, &seed);
    let comp = run_linear(false, &x, &w, Some(&b), true, true, true, &seed);
    assert_same_output(&fused.out, &comp.out, "noncontig x out");
    assert_same_tensor(&fused.gx, &comp.gx, "noncontig x gx");
    assert_same_tensor(&fused.gw, &comp.gw, "noncontig x gw");
    assert_same_tensor(&fused.gb, &comp.gb, "noncontig x gb");

    // Non-contiguous weight: transpose of [64, 32] -> [32, 64].
    let w_base = tensor_f32(&[64, 32], 205);
    let w_t = w_base.transpose(0, 1).unwrap();
    assert!(!w_t.is_contiguous());
    let x2 = tensor_f32(&[4, 64], 206);
    let seed2 = tensor_f32(&[4, 32], 207);
    let fused = run_linear(true, &x2, &w_t, Some(&b), true, true, true, &seed2);
    let comp = run_linear(false, &x2, &w_t, Some(&b), true, true, true, &seed2);
    assert_same_output(&fused.out, &comp.out, "noncontig w out");
    assert_same_tensor(&fused.gx, &comp.gx, "noncontig w gx");
    assert_same_tensor(&fused.gw, &comp.gw, "noncontig w gw");
    assert_same_tensor(&fused.gb, &comp.gb, "noncontig w gb");

    // Offset slice of a larger input.
    let x_big = tensor_f32(&[10, 64], 208);
    let x_slice = x_big.slice(&[(2, 8), (0, 64)]).unwrap();
    let seed3 = tensor_f32(&[6, 32], 209);
    let fused = run_linear(true, &x_slice, &w, Some(&b), true, true, true, &seed3);
    let comp = run_linear(false, &x_slice, &w, Some(&b), true, true, true, &seed3);
    assert_same_output(&fused.out, &comp.out, "sliced x out");
    assert_same_tensor(&fused.gx, &comp.gx, "sliced x gx");
    assert_same_tensor(&fused.gw, &comp.gw, "sliced x gw");
    assert_same_tensor(&fused.gb, &comp.gb, "sliced x gb");

    // Mixed precision: F32 input, F64 weight and bias promote to F64.
    let x32 = tensor_f32(&[3, 16], 210);
    let w64 = tensor_f64(&[16, 16], 211);
    let b64 = tensor_f64(&[16], 212);
    let seed64 = tensor_f64(&[3, 16], 213);
    let fused = run_linear(true, &x32, &w64, Some(&b64), true, true, true, &seed64);
    let comp = run_linear(false, &x32, &w64, Some(&b64), true, true, true, &seed64);
    assert_eq!(fused.out.dtype(), DType::F64);
    assert_same_output(&fused.out, &comp.out, "mixed out");
    assert_same_tensor(&fused.gx, &comp.gx, "mixed gx");
    assert_same_tensor(&fused.gw, &comp.gw, "mixed gw");
    assert_same_tensor(&fused.gb, &comp.gb, "mixed gb");
}

#[test]
fn linear_reports_shape_errors_like_validation_contract() {
    let x = Var::new(tensor_f32(&[3, 8], 220), true);
    let w = Var::new(tensor_f32(&[16, 8], 221), true);
    let b = Var::new(tensor_f32(&[16], 222), true);
    assert!(A::linear(&Var::new(Tensor::scalar(1.0, DType::F32), true), &w, None).is_err());
    assert!(A::linear(&x, &Var::new(tensor_f32(&[16], 223), true), None).is_err());
    assert!(A::linear(&x, &Var::new(tensor_f32(&[16, 8, 1], 224), true), None).is_err());
    assert!(A::linear(&Var::new(tensor_f32(&[3, 7], 225), true), &w, None).is_err());
    assert!(A::linear(&x, &w, Some(&Var::new(tensor_f32(&[8], 226), true))).is_err());
    assert!(A::linear(&x, &w, Some(&Var::new(tensor_f32(&[16, 1], 227), true))).is_err());
    let y = A::linear(&x, &w, Some(&b)).unwrap();
    assert_eq!(y.shape(), &[3, 16]);
}

#[test]
fn linear_f64_passes_gradcheck_for_1d_and_2d_inputs() {
    let cfg = GradCheckConfig::f64_default();
    for x_shape in [&[4usize][..], &[3usize, 4][..], &[2usize, 2, 4][..]] {
        let n: usize = x_shape.iter().product();
        let x = var_f64(x_shape, &lcg_f64(n, 230), true).unwrap();
        let w = var_f64(&[5, 4], &lcg_f64(20, 231), true).unwrap();
        let b = var_f64(&[5], &lcg_f64(5, 232), true).unwrap();
        let report = gradcheck(
            |vars| {
                let y = A::linear(&vars[0], &vars[1], Some(&vars[2]))?;
                A::sum_all(&y)
            },
            &[x.clone(), w.clone(), b.clone()],
            &cfg,
        )
        .unwrap();
        assert!(report.passed, "shape {x_shape:?}: {}", report.summary());
        assert_eq!(report.failed_elements, 0);
    }
}

struct LossResult {
    out: Tensor,
    gp: Option<Tensor>,
    gt: Option<Tensor>,
}

fn composite_mse(pred: &Var, target: &Var, reduction: &str) -> VResult<Var> {
    let diff = A::sub(pred, target)?;
    let sq = A::mul(&diff, &diff)?;
    let count = pred.numel();
    let s = match reduction {
        "mean" | "sum" => A::sum_all(&sq)?,
        _ => sq,
    };
    match reduction {
        "mean" => A::div_scalar(&s, count as f64),
        _ => Ok(s),
    }
}

fn run_mse(
    fused: bool,
    p_data: &Tensor,
    t_data: &Tensor,
    reduction: &str,
    rg_p: bool,
    rg_t: bool,
    seed: &Tensor,
) -> LossResult {
    let p = Var::new(p_data.clone(), rg_p);
    let t = Var::new(t_data.clone(), rg_t);
    let out = if fused {
        A::mse_loss(&p, &t, reduction).unwrap()
    } else {
        composite_mse(&p, &t, reduction).unwrap()
    };
    if out.requires_grad() {
        out.backward_from(seed).unwrap();
    }
    LossResult {
        out: out.data(),
        gp: p.grad(),
        gt: t.grad(),
    }
}

#[test]
fn mse_loss_forward_and_backward_match_composite_chain() {
    // (shape) cases: scalar, 1-D odd, 2-D with tails, 3-D.
    let shapes: &[&[usize]] = &[&[], &[1], &[7], &[4, 5], &[2, 3, 17]];
    let mut seed_counter = 300u64;
    for &shape in shapes {
        for dtype in [DType::F32, DType::F64] {
            let mk = |s: u64| match dtype {
                DType::F32 => tensor_f32(shape, s),
                _ => tensor_f64(shape, s),
            };
            seed_counter += 1;
            let p = mk(seed_counter);
            seed_counter += 1;
            let t = mk(seed_counter);
            for reduction in ["mean", "sum", "none"] {
                seed_counter += 1;
                let seed = match reduction {
                    "none" => mk(seed_counter),
                    _ => match dtype {
                        DType::F32 => Tensor::scalar(1.375, DType::F32),
                        _ => Tensor::scalar(1.375, DType::F64),
                    },
                };
                for (rg_p, rg_t) in [(false, false), (true, false), (false, true), (true, true)] {
                    let what = format!(
                        "mse {:?} {:?} {} flags=({},{})",
                        shape, dtype, reduction, rg_p, rg_t
                    );
                    let fused = run_mse(true, &p, &t, reduction, rg_p, rg_t, &seed);
                    let comp = run_mse(false, &p, &t, reduction, rg_p, rg_t, &seed);
                    assert_same_output(&fused.out, &comp.out, &what);
                    assert_same_tensor(&fused.gp, &comp.gp, &format!("{what} gp"));
                    assert_same_tensor(&fused.gt, &comp.gt, &format!("{what} gt"));
                }
            }
        }
    }
}

#[test]
fn mse_loss_fallbacks_match_composite_for_views_and_other_dtypes() {
    // Non-contiguous F32 views take the composite fallback inside mse_loss.
    let p_base = tensor_f32(&[5, 4], 400);
    let t_base = tensor_f32(&[5, 4], 401);
    let p = p_base.transpose(0, 1).unwrap(); // [4,5] non-contiguous
    let t = t_base.transpose(0, 1).unwrap(); // [4,5] non-contiguous
    assert!(!p.is_contiguous() && !t.is_contiguous());
    for reduction in ["mean", "sum", "none"] {
        let seed = match reduction {
            "none" => tensor_f32(&[4, 5], 402),
            _ => Tensor::scalar(-2.25, DType::F32),
        };
        let fused = run_mse(true, &p, &t, reduction, true, true, &seed);
        let comp = run_mse(false, &p, &t, reduction, true, true, &seed);
        assert_same_output(&fused.out, &comp.out, &format!("view {reduction}"));
        assert_same_tensor(&fused.gp, &comp.gp, &format!("view {reduction} gp"));
        assert_same_tensor(&fused.gt, &comp.gt, &format!("view {reduction} gt"));
    }

    // Offset sliced F32 inputs are still contiguous, so they exercise the
    // fused path with a non-zero storage offset.
    let p_big = tensor_f32(&[10, 4], 403);
    let t_big = tensor_f32(&[10, 4], 404);
    let p_s = p_big.slice(&[(3, 9), (0, 4)]).unwrap();
    let t_s = t_big.slice(&[(1, 7), (0, 4)]).unwrap();
    let seed = Tensor::scalar(0.5, DType::F32);
    let fused = run_mse(true, &p_s, &t_s, "mean", true, true, &seed);
    let comp = run_mse(false, &p_s, &t_s, "mean", true, true, &seed);
    assert_same_output(&fused.out, &comp.out, "sliced mean");
    assert_same_tensor(&fused.gp, &comp.gp, "sliced gp");
    assert_same_tensor(&fused.gt, &comp.gt, "sliced gt");

    // Mixed F32 pred / F64 target promotes like the composite chain.
    let p32 = tensor_f32(&[3, 4], 405);
    let t64 = tensor_f64(&[3, 4], 406);
    for reduction in ["mean", "sum", "none"] {
        let seed = match reduction {
            "none" => tensor_f64(&[3, 4], 407),
            _ => Tensor::scalar(1.0, DType::F64),
        };
        let fused = run_mse(true, &p32, &t64, reduction, true, true, &seed);
        let comp = run_mse(false, &p32, &t64, reduction, true, true, &seed);
        assert_same_output(&fused.out, &comp.out, &format!("mixed {reduction}"));
        assert_same_tensor(&fused.gp, &comp.gp, &format!("mixed {reduction} gp"));
        assert_same_tensor(&fused.gt, &comp.gt, &format!("mixed {reduction} gt"));
    }
}

#[test]
fn mse_loss_empty_and_scalar_edge_cases_and_errors() {
    // Empty tensors: sum is zero, none is empty, mean is rejected.
    for dtype in [DType::F32, DType::F64] {
        let p = Tensor::zeros(&[0, 3], dtype);
        let t = Tensor::zeros(&[0, 3], dtype);
        for reduction in ["sum", "none"] {
            let seed = if reduction == "sum" {
                Tensor::ones(&[], dtype)
            } else {
                Tensor::zeros(&[0, 3], dtype)
            };
            let pv = Var::new(p.clone(), true);
            let tv = Var::new(t.clone(), true);
            let out = A::mse_loss(&pv, &tv, reduction).unwrap();
            if reduction == "sum" {
                assert!(out.shape().is_empty());
            } else {
                assert_eq!(out.shape(), &[0, 3]);
            }
            out.backward_from(&seed).unwrap();
            if reduction == "sum" {
                assert_eq!(out.item_f64().unwrap(), 0.0);
            }
            assert_eq!(pv.grad().unwrap().shape(), &[0, 3]);
            assert_eq!(tv.grad().unwrap().shape(), &[0, 3]);
        }
        let err = A::mse_loss(
            &Var::new(p.clone(), true),
            &Var::new(t.clone(), true),
            "mean",
        )
        .unwrap_err();
        assert!(err.to_string().contains("empty"));
    }

    // Scalar (0-D) tensors, scalar seed, sum and mean (count == 1).
    let p = Var::new(Tensor::scalar(1.5, DType::F32), true);
    let t = Var::new(Tensor::scalar(-0.5, DType::F32), true);
    for reduction in ["mean", "sum", "none"] {
        let pv = Var::new(p.data(), true);
        let tv = Var::new(t.data(), true);
        let out = A::mse_loss(&pv, &tv, reduction).unwrap();
        assert!(out.shape().is_empty());
        out.backward_from(&Tensor::scalar(2.0, DType::F32)).unwrap();
        let gp = pv.grad().unwrap().item_f64().unwrap();
        let gt = tv.grad().unwrap().item_f64().unwrap();
        // d/dp (p - t)^2 * seed = 2 * (p - t) * seed; p - t = 2.0.
        assert!((gp - 8.0).abs() < 1e-6, "gp={gp}");
        assert!((gt + 8.0).abs() < 1e-6, "gt={gt}");
    }

    // Validation errors: bad reduction and mismatched shapes.
    let x = Var::new(tensor_f32(&[2, 2], 410), true);
    let y = Var::new(tensor_f32(&[2, 2], 411), true);
    assert!(A::mse_loss(&x, &y, "median").is_err());
    let z = Var::new(tensor_f32(&[2, 3], 412), true);
    assert!(A::mse_loss(&x, &z, "mean").is_err());
    assert!(A::mse_loss(&x, &z, "none").is_err());
}

#[test]
fn mse_loss_f64_passes_gradcheck() {
    let cfg = GradCheckConfig::f64_default();
    let p = var_f64(&[3, 4], &lcg_f64(12, 420), true).unwrap();
    let t = var_f64(&[3, 4], &lcg_f64(12, 421), true).unwrap();
    for reduction in ["mean", "sum"] {
        let red = reduction.to_string();
        let report = gradcheck(
            |vars| A::mse_loss(&vars[0], &vars[1], &red),
            &[p.clone(), t.clone()],
            &cfg,
        )
        .unwrap();
        assert!(report.passed, "{reduction}: {}", report.summary());
    }
    // F32 path sanity: gradients equal the closed form at an interior point.
    let p32 = var_f32(&[5], &[0.5, -1.25, 2.0, 0.75, -0.5], true).unwrap();
    let t32 = var_f32(&[5], &[0.0, 0.25, 1.0, -0.75, 0.5], true).unwrap();
    let out = A::mse_loss(&p32, &t32, "mean").unwrap();
    let diffs = [0.5f32, -1.5, 1.0, 1.5, -1.0];
    let want: f32 = diffs.iter().map(|d| d * d).sum::<f32>() / 5.0;
    assert_eq!(out.data().to_vec_f32(), vec![want]);
    out.backward().unwrap();
    for (i, d) in diffs.iter().enumerate() {
        let gp = p32.grad().unwrap().to_vec_f32()[i];
        let gt = t32.grad().unwrap().to_vec_f32()[i];
        let w = 2.0 * d / 5.0;
        assert!((gp - w).abs() < 1e-6, "gp[{i}]={gp} want {w}");
        assert!((gt + w).abs() < 1e-6, "gt[{i}]={gt} want {}", -w);
    }
}
