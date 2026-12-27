//! Shared test helpers: finite-difference gradients and tolerance assertions.

#![allow(dead_code)]

use nyx_autograd::Var;
use nyx_tensor::Tensor;

/// Central finite-difference gradient of a scalar closure w.r.t. every element
/// of `param`.  `loss` must recompute the forward pass from live parameter data.
pub fn numeric_grad(param: &Var, loss: &dyn Fn() -> f64) -> Vec<f64> {
    let data = param.data();
    let shape = data.shape().to_vec();
    let dtype = data.dtype();
    let base = data.to_vec_f64();
    let eps = 1e-6;
    let mut out = vec![0.0; base.len()];
    for i in 0..base.len() {
        let mut plus = base.clone();
        plus[i] += eps;
        param
            .set_data(Tensor::from_slice_with_dtype(&shape, &plus, dtype).unwrap())
            .unwrap();
        let lp = loss();
        let mut minus = base.clone();
        minus[i] -= eps;
        param
            .set_data(Tensor::from_slice_with_dtype(&shape, &minus, dtype).unwrap())
            .unwrap();
        let lm = loss();
        param.set_data(data.clone()).unwrap();
        out[i] = (lp - lm) / (2.0 * eps);
    }
    out
}

pub fn assert_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{}: length mismatch {} vs {}",
        what,
        actual.len(),
        expected.len()
    );
    let mut worst = 0.0f64;
    let mut worst_i = 0usize;
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let d = (a - e).abs();
        if d > worst {
            worst = d;
            worst_i = i;
        }
    }
    assert!(
        worst <= tol,
        "{}: max abs diff {:.3e} at index {} (actual {:.8}, expected {:.8}), tolerance {:.1e}",
        what,
        worst,
        worst_i,
        actual[worst_i],
        expected[worst_i],
        tol
    );
}

pub fn assert_all_finite(t: &Tensor, what: &str) {
    for v in t.to_vec_f64() {
        assert!(v.is_finite(), "{}: non-finite value {}", what, v);
    }
}
