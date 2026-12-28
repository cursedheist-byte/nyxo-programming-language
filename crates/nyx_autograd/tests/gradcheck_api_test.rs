use std::cell::Cell;

use nyx_autograd::gradcheck::{gradcheck, GradCheckConfig};
use nyx_autograd::ops::*;
use nyx_autograd::*;
use nyx_tensor::{DType, Tensor};

fn leaf_f64(shape: &[usize], data: &[f64]) -> Var {
    var_f64(shape, data, true).unwrap()
}

fn leaf_f32(shape: &[usize], data: &[f32]) -> Var {
    var_f32(shape, data, true).unwrap()
}

#[test]
fn gradcheck_f64_reports_pass_and_restores_inputs() {
    let a = leaf_f64(&[2, 3], &[0.5, -1.25, 2.0, 0.75, 1.5, -0.5]);
    let b = leaf_f64(&[3], &[1.2, -0.8, 0.4]);
    let original_a = a.data().to_vec_f64();
    let config = GradCheckConfig::f64_default();
    let report = gradcheck(
        |vars| {
            let (a, b) = (&vars[0], &vars[1]);
            let s = a.add(b)?;
            let p = a.mul(b)?;
            let q = a.div(b)?;
            let act = silu(&a.mul(a)?)?.add(&tanh(&s)?)?;
            let combined = s.add(&p)?.add(&q)?.add(&act)?;
            sum_all(&combined.mul_scalar(0.37)?)
        },
        &[a.clone(), b.clone()],
        &config,
    )
    .unwrap();
    assert!(report.passed, "{}", report.summary());
    assert_eq!(report.failed_elements, 0);
    assert_eq!(report.inputs, 2);
    assert_eq!(report.total_elements, 9);
    assert_eq!(report.checked_elements, 9);
    assert!(report.max_abs_error < 1e-5, "{}", report.summary());
    assert!(report.max_rel_error.is_finite());
    assert_eq!(report.output_value, {
        let out = silu(&a.mul(&a).unwrap())
            .unwrap()
            .add(&tanh(&a.add(&b).unwrap()).unwrap())
            .unwrap();
        let combined = a
            .add(&b)
            .unwrap()
            .add(&a.mul(&b).unwrap())
            .unwrap()
            .add(&a.div(&b).unwrap())
            .unwrap()
            .add(&out)
            .unwrap();
        sum_all(&combined.mul_scalar(0.37).unwrap())
            .unwrap()
            .item_f64()
            .unwrap()
    });
    // Inputs restored exactly and gradients cleared.
    assert_eq!(a.data().to_vec_f64(), original_a);
    assert!(a.grad().is_none());
    assert!(b.grad().is_none());

    // Deterministic subsampling checks exactly the requested count.
    let sampled = gradcheck(
        |vars| {
            let x = &vars[0];
            sum_all(&x.mul(x)?.mul(x)?)
        },
        &[a],
        &GradCheckConfig {
            max_elements_per_input: Some(2),
            ..config.clone()
        },
    )
    .unwrap();
    assert!(sampled.passed);
    assert_eq!(sampled.checked_elements, 2);
    assert_eq!(sampled.total_elements, 6);
}

#[test]
fn gradcheck_f32_uses_explicit_looser_tolerance() {
    let x = leaf_f32(&[2, 2], &[0.3, -0.7, 1.1, 0.05]);
    let w = leaf_f32(&[2, 2], &[0.5, -0.25, 0.75, 1.0]);
    let config = GradCheckConfig::f32_default();
    assert_eq!(config.eps, 1e-2);
    assert_eq!(config.atol, 2e-3);
    assert_eq!(config.rtol, 2e-2);
    let report = gradcheck(
        |vars| {
            let (x, w) = (&vars[0], &vars[1]);
            let h = gelu(&x.mul(w)?, false)?;
            let h = sigmoid(&h)?;
            let s = sum_all(&h)?;
            let m = s.add(&sum_all(&x.mul(x)?)?)?;
            mean_all(&m)
        },
        &[x.clone(), w.clone()],
        &config,
    )
    .unwrap();
    assert!(report.passed, "{}", report.summary());
    assert_eq!(report.checked_elements, 8);
    assert!(report.max_abs_error <= 2e-3, "{}", report.summary());
    assert_eq!(GradCheckConfig::for_dtype(DType::F32).unwrap(), config);
    assert_eq!(
        GradCheckConfig::for_dtype(DType::F64).unwrap(),
        GradCheckConfig::f64_default()
    );
    assert!(GradCheckConfig::for_dtype(DType::I32).is_err());
}

#[test]
fn gradcheck_detects_mismatch_and_rejects_bad_targets() {
    // Deliberately non-deterministic graph: each call changes the scalar
    // multiplier, so finite differences do not measure the analytic graph.
    let x = leaf_f64(&[3], &[0.5, 1.0, -0.25]);
    let calls = Cell::new(0u64);
    let report = gradcheck(
        |vars| {
            let c = calls.get() + 1;
            calls.set(c);
            sum_all(&vars[0].mul_scalar(c as f64)?)
        },
        &[x.clone()],
        &GradCheckConfig::f64_default(),
    )
    .unwrap();
    assert!(!report.passed);
    assert!(report.failed_elements > 0);
    assert!(report.worst.is_some());
    assert_eq!(report.checked_elements, 3);
    assert_eq!(x.data().to_vec_f64(), vec![0.5, 1.0, -0.25]);
    assert!(report.into_result().is_err());

    // Non-scalar output.
    let y = leaf_f64(&[2], &[1.0, 2.0]);
    let err = gradcheck(
        |vars| Ok(vars[0].mul_scalar(2.0)?),
        std::slice::from_ref(&y),
        &GradCheckConfig::f64_default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("scalar"), "{}", err);

    // Wrong dtype, frozen input, non-leaf input, missing grad, invalid config.
    let i = Var::new(Tensor::from_slice_i64(&[2], &[1, 2]).unwrap(), true);
    assert!(gradcheck(|v| Ok(v[0].clone()), &[i], &GradCheckConfig::f64_default()).is_err());
    let frozen = Var::leaf(Tensor::from_slice_f64(&[2], &[1.0, 2.0]).unwrap());
    assert!(gradcheck(
        |v| Ok(v[0].clone()),
        &[frozen],
        &GradCheckConfig::f64_default()
    )
    .is_err());
    let derived = y.mul_scalar(2.0).unwrap();
    assert!(gradcheck(
        |v| Ok(v[0].clone()),
        &[derived],
        &GradCheckConfig::f64_default()
    )
    .is_err());
    let err = gradcheck(
        |_| Ok(Var::leaf(Tensor::scalar(1.0, DType::F64))),
        std::slice::from_ref(&y),
        &GradCheckConfig::f64_default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("require"), "{}", err);
    let bad_cfg = GradCheckConfig {
        eps: 0.0,
        ..GradCheckConfig::f64_default()
    };
    assert!(bad_cfg.validate().is_err());
    assert!(GradCheckConfig {
        atol: -1.0,
        ..GradCheckConfig::f64_default()
    }
    .validate()
    .is_err());
    assert!(gradcheck(
        |v| Ok(v[0].clone()),
        &[y],
        &GradCheckConfig {
            max_elements_per_input: Some(0),
            ..GradCheckConfig::f64_default()
        }
    )
    .is_err());
    assert!(gradcheck(
        |_| Ok(Var::leaf(Tensor::scalar(1.0, DType::F64))),
        &[],
        &GradCheckConfig::f64_default()
    )
    .is_err());
}
