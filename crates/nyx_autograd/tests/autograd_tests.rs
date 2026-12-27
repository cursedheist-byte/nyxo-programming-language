use nyx_autograd::ops::*;
use nyx_autograd::*;
use nyx_tensor::{DType, Tensor};

fn leaf64(shape: &[usize], data: &[f64]) -> Var {
    var_f64(shape, data, true).unwrap()
}

/// Central finite-difference gradient check for scalar-valued graph builders.
fn check_grad(build: impl Fn(&[Var]) -> Var, inputs: Vec<Var>, eps: f64, tol: f64) {
    let out = build(&inputs);
    assert_eq!(out.numel(), 1, "gradcheck target must be scalar");
    out.backward().unwrap();
    let analytic: Vec<Tensor> = inputs
        .iter()
        .map(|v| v.grad().expect("missing grad"))
        .collect();
    let out_val = out.item_f64().unwrap();
    assert!(
        out_val.is_finite(),
        "forward result not finite: {}",
        out_val
    );
    for (k, inp) in inputs.iter().enumerate() {
        let base = inp.data().to_vec_f64();
        let shape = inp.shape();
        let mut numeric = vec![0.0f64; base.len()];
        for i in 0..base.len() {
            let mut plus = base.clone();
            plus[i] += eps;
            inp.set_data(Tensor::from_slice_f64(&shape, &plus).unwrap());
            let fp = build(&inputs).item_f64().unwrap();
            let mut minus = base.clone();
            minus[i] -= eps;
            inp.set_data(Tensor::from_slice_f64(&shape, &minus).unwrap());
            let fm = build(&inputs).item_f64().unwrap();
            numeric[i] = (fp - fm) / (2.0 * eps);
        }
        inp.set_data(Tensor::from_slice_f64(&shape, &base).unwrap());
        let an = analytic[k].contiguous().to_vec_f64();
        let scale = an
            .iter()
            .zip(numeric.iter())
            .map(|(a, b)| a.abs().max(b.abs()))
            .fold(1.0f64, f64::max);
        for i in 0..an.len() {
            let err = (an[i] - numeric[i]).abs();
            assert!(
                err <= tol * scale + tol,
                "input {} element {}: analytic {} vs numeric {} (err {})",
                k,
                i,
                an[i],
                numeric[i],
                err
            );
        }
        inp.zero_grad();
    }
}

fn leaf32(shape: &[usize], data: &[f32]) -> Var {
    var_f32(shape, data, true).unwrap()
}

#[test]
fn arithmetic_gradients_broadcast() {
    let a = leaf64(&[2, 3], &[1.0, -2.0, 3.5, 0.5, 4.0, -1.5]);
    let b = leaf64(&[3], &[0.5, 2.0, -1.0]);
    check_grad(
        |vars| {
            let (a, b) = (&vars[0], &vars[1]);
            let s = a.add(b).unwrap();
            let p = a.mul(b).unwrap();
            let q = a.div(b).unwrap();
            let pw = a.mul(a).unwrap().pow_scalar(1.5).unwrap();
            let c = s.add(&p).unwrap().add(&q).unwrap().add(&pw).unwrap();
            sum_all(&c.mul_scalar(0.3).unwrap()).unwrap()
        },
        vec![a.clone(), b.clone()],
        1e-6,
        1e-5,
    );
    // sub and neg
    let a = leaf64(&[3], &[1.0, 2.0, 3.0]);
    let b = leaf64(&[3], &[0.2, -0.4, 1.1]);
    check_grad(
        |vars| sum_all(&sub(&vars[0], &vars[1]).unwrap().neg().unwrap()).unwrap(),
        vec![a, b],
        1e-6,
        1e-6,
    );
    // broadcasting a scalar-like column against a row, multiplied and divided.
    let col = leaf64(&[2, 1], &[1.5, -0.5]);
    let row = leaf64(&[1, 3], &[0.3, 1.2, -2.0]);
    check_grad(
        |vars| {
            let t = mul(&vars[0], &vars[1]).unwrap();
            let t = div(&t, &add_scalar(&vars[0].abs().unwrap(), 0.5).unwrap()).unwrap();
            sum_all(&t).unwrap()
        },
        vec![col, row],
        1e-6,
        1e-5,
    );
}

#[test]
fn scalar_and_elementwise_unary_grads() {
    let x = leaf64(&[4], &[0.8, -1.3, 2.2, 0.05]);
    check_grad(
        |v| {
            let x = &v[0];
            let mut y = add_scalar(x, 1.0).unwrap();
            y = sub_scalar(&y, 0.25).unwrap();
            y = mul_scalar(&y, 2.0).unwrap();
            y = div_scalar(&y, 3.0).unwrap();
            y = pow_scalar(&y.abs().unwrap(), 2.5).unwrap();
            sum_all(&y).unwrap()
        },
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    let x = leaf64(&[4], &[0.8, 1.3, 2.2, 0.5]);
    check_grad(
        |v| {
            let x = &v[0];
            let y = x.exp().unwrap().add(&x.log().unwrap()).unwrap();
            let y = y.add(&x.sqrt().unwrap()).unwrap();
            sum_all(&y).unwrap()
        },
        vec![x],
        1e-6,
        1e-5,
    );
    let x = leaf64(&[5], &[-1.2, -0.3, 0.4, 1.5, 2.5]);
    check_grad(
        |v| sum_all(&clamp(&v[0], -1.0, 2.0).unwrap()).unwrap(),
        vec![x],
        1e-6,
        1e-5,
    );
}

#[test]
fn activation_gradients() {
    let x = leaf64(&[6], &[-1.5, -0.7, 0.2, 0.9, 1.8, 2.4]);
    // relu (avoid kink at 0)
    check_grad(
        |v| sum_all(&v[0].relu().unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-6,
    );
    check_grad(
        |v| sum_all(&leaky_relu(&v[0], 0.2).unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-6,
    );
    check_grad(
        |v| sum_all(&sigmoid(&v[0]).unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |v| sum_all(&tanh(&v[0]).unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |v| sum_all(&gelu(&v[0], false).unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |v| sum_all(&gelu(&v[0], true).unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |v| sum_all(&silu(&v[0]).unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |v| sum_all(&abs(&v[0]).unwrap()).unwrap(),
        vec![x],
        1e-6,
        1e-5,
    );
}

#[test]
fn softmax_and_log_softmax_grads() {
    let logits = leaf64(&[2, 3], &[0.4, -0.2, 1.1, 2.0, 0.1, -0.7]);
    for axis in [0isize, 1, -1] {
        let l = logits.clone();
        check_grad(
            |v| sum_all(&softmax(&v[0], axis).unwrap().mul(&v[0]).unwrap()).unwrap(),
            vec![l],
            1e-6,
            1e-5,
        );
        let l = logits.clone();
        check_grad(
            |v| {
                let lp = log_softmax(&v[0], axis).unwrap();
                // Weighted sum so every entry participates.
                let w = var_f64(&[2, 3], &[1.0, -0.5, 0.25, 0.75, 1.5, -1.0], false).unwrap();
                sum_all(&lp.mul(&w).unwrap()).unwrap()
            },
            vec![l],
            1e-6,
            1e-5,
        );
    }
}

#[test]
fn matmul_gradients_general() {
    // 2-D
    let a = leaf64(&[2, 3], &[0.1, 0.2, -0.3, 0.4, -0.5, 0.6]);
    let b = leaf64(&[3, 2], &[0.7, -0.8, 0.9, 1.0, -1.1, 0.2]);
    check_grad(
        |v| {
            let mm = matmul(&v[0], &v[1]).unwrap();
            let wt = var_f64(&[2, 2], &[1.0, -2.0, 0.5, 3.0], false).unwrap();
            sum_all(&mm.mul(&wt).unwrap()).unwrap()
        },
        vec![a.clone(), b.clone()],
        1e-6,
        1e-5,
    );
    // 1-D dot
    let u = leaf64(&[3], &[0.2, -0.4, 0.7]);
    let v = leaf64(&[3], &[0.9, 0.1, -0.3]);
    check_grad(
        |vars| dot(&vars[0], &vars[1]).unwrap(),
        vec![u.clone(), v.clone()],
        1e-6,
        1e-5,
    );
    // batched with broadcast on batch dims and 1-D promotion
    let ab = leaf64(
        &[2, 2, 3],
        &(0..12).map(|i| (i as f64 - 5.0) * 0.1).collect::<Vec<_>>(),
    );
    let bb = leaf64(
        &[3, 2],
        &(0..6).map(|i| (i as f64 - 2.0) * 0.15).collect::<Vec<_>>(),
    );
    check_grad(
        |vars| sum_all(&matmul(&vars[0], &vars[1]).unwrap()).unwrap(),
        vec![ab.clone(), bb.clone()],
        1e-6,
        1e-5,
    );
    let vec1d = leaf64(&[3], &[0.3, -0.2, 0.5]);
    check_grad(
        |vars| sum_all(&matmul(&vars[0], &vars[1]).unwrap().pow_scalar(2.0).unwrap()).unwrap(),
        vec![ab, vec1d.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |vars| sum_all(&matmul(&vars[0], &vars[1]).unwrap()).unwrap(),
        vec![vec1d.clone(), bb],
        1e-6,
        1e-5,
    );
}

#[test]
fn reduction_grads() {
    let x = leaf64(&[2, 3], &[0.5, 1.5, -2.0, 3.0, 0.25, -1.0]);
    check_grad(|v| sum_all(&v[0]).unwrap(), vec![x.clone()], 1e-6, 1e-6);
    check_grad(|v| mean_all(&v[0]).unwrap(), vec![x.clone()], 1e-6, 1e-6);
    check_grad(
        |v| {
            sum_axis(&v[0], 1, false)
                .unwrap()
                .mul_scalar(0.5)
                .unwrap()
                .sum()
                .unwrap()
        },
        vec![x.clone()],
        1e-6,
        1e-6,
    );
    check_grad(
        |v| {
            sum_axis(&v[0], 0, true)
                .unwrap()
                .pow_scalar(2.0)
                .unwrap()
                .sum()
                .unwrap()
        },
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |v| {
            mean_axis(&v[0], 1, false)
                .unwrap()
                .pow_scalar(2.0)
                .unwrap()
                .sum()
                .unwrap()
        },
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    // max_axis routes gradient to the maximum element per row
    let m = max_axis(&x, 1, false).unwrap();
    m.backward().unwrap();
    let g = x.grad().unwrap().contiguous().to_vec_f64();
    // row0 max is 1.5 (idx 1); row1 max is 3.0 (idx 0)
    assert_eq!(g, vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);
    x.zero_grad();
    // gradient through values that depend on the output
    check_grad(
        |v| sum_all(&max_axis(&v[0], 0, true).unwrap().pow_scalar(2.0).unwrap()).unwrap(),
        vec![x.clone()],
        1e-6,
        1e-5,
    );
    // maximum with ties/two operands
    let a = leaf64(&[3], &[1.0, 5.0, 2.0]);
    let b = leaf64(&[3], &[2.0, 3.0, 2.5]);
    let out = maximum(&a, &b).unwrap();
    out.backward().unwrap();
    assert_eq!(a.grad().unwrap().to_vec_f64(), vec![0.0, 1.0, 0.0]);
    assert_eq!(b.grad().unwrap().to_vec_f64(), vec![1.0, 0.0, 1.0]);
}

#[test]
fn view_and_indexing_grads() {
    let x = leaf64(&[2, 3], &[0.5, 1.5, -2.0, 3.0, 0.25, -1.0]);
    check_grad(
        |v| {
            let t = v[0].t().unwrap(); // [3,2]
            let r = t.reshape(&[2, 3]).unwrap(); // copy, different permutation
            sum_all(&r.mul_scalar(2.0).unwrap()).unwrap()
        },
        vec![x.clone()],
        1e-6,
        1e-6,
    );
    check_grad(
        |v| {
            let w = var_f64(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], false).unwrap();
            sum_all(&v[0].t().unwrap().mul(&w).unwrap()).unwrap()
        },
        vec![x.clone()],
        1e-6,
        1e-6,
    );
    check_grad(
        |v| {
            let w = var_f64(
                &[3, 2, 4],
                &(0..24).map(|i| i as f64 * 0.25).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            let p = reshape(&v[0], &[2, 3, 1])
                .unwrap()
                .broadcast_to(&[4, 2, 3, 1])
                .unwrap();
            let p2 = p.reshape(&[4, 2, 3]).unwrap();
            sum_all(&p2.mul_scalar(1.5).unwrap()).unwrap()
        },
        vec![x.clone()],
        1e-6,
        1e-6,
    );
    let x3 = leaf64(
        &[2, 3, 4],
        &(0..24).map(|i| (i as f64) * 0.25 - 2.0).collect::<Vec<_>>(),
    );
    check_grad(
        |v| {
            let s = slice(&v[0], &[(0, 2), (1, 3), (1, 4)]).unwrap();
            let w = var_f64(
                &s.shape(),
                &(0..s.numel())
                    .map(|i| i as f64 * 0.1 - 0.5)
                    .collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            sum_all(&s.mul(&w).unwrap()).unwrap()
        },
        vec![x3.clone()],
        1e-6,
        1e-6,
    );
    check_grad(
        |v| {
            let s = select(&v[0], 1, 2).unwrap(); // [2,4]
            let w = var_f64(
                &s.shape(),
                &(0..s.numel()).map(|i| i as f64 + 1.0).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            sum_all(&s.mul(&w).unwrap()).unwrap()
        },
        vec![x3.clone()],
        1e-6,
        1e-6,
    );
    check_grad(
        |v| {
            let n = narrow(&v[0], 2, 1, 2).unwrap(); // [2,3,2]
            sum_all(&n.mul_scalar(3.0).unwrap()).unwrap()
        },
        vec![x3.clone()],
        1e-6,
        1e-6,
    );
    // unsqueeze / squeeze / permute
    check_grad(
        |v| {
            let p = permute(&v[0], &[2, 0, 1]).unwrap();
            let w = var_f64(
                &[4, 2, 3],
                &(0..24).map(|i| (i as f64) * 0.1 - 1.0).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            let y = p.mul(&w).unwrap();
            sum_all(&y.unsqueeze(0).unwrap().squeeze().unwrap()).unwrap()
        },
        vec![x3.clone()],
        1e-6,
        1e-6,
    );
    // multi-use node: gradient accumulates through both paths
    let y = add(&x.mul(&x).unwrap(), &x.mul_scalar(3.0).unwrap()).unwrap();
    y.sum().unwrap().backward().unwrap();
    let g = x.grad().unwrap().to_vec_f64();
    for (i, xi) in x.data().to_vec_f64().iter().enumerate() {
        assert!((g[i] - (2.0 * xi + 3.0)).abs() < 1e-9);
    }
}

#[test]
fn concat_stack_and_embedding_grads() {
    let a = leaf64(&[2, 2], &[0.1, 0.2, 0.3, 0.4]);
    let b = leaf64(&[2, 2], &[-0.1, 0.5, 0.2, -0.3]);
    check_grad(
        |v| {
            let c0 = concat(&[v[0].clone(), v[1].clone()], 0).unwrap(); // [4,2]
            let c1 = concat(&[v[0].clone(), v[1].clone()], 1).unwrap(); // [2,4]
            let w0 = var_f64(
                &[4, 2],
                &(0..8).map(|i| i as f64 * 0.2 + 0.1).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            let w1 = var_f64(
                &[2, 4],
                &(0..8).map(|i| 0.9 - i as f64 * 0.1).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            let s = stack(&[v[0].clone(), v[1].clone()], 1).unwrap(); // [2,2,2]
            let ws = var_f64(&[2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], false).unwrap();
            let t = sum_all(&c0.mul(&w0).unwrap()).unwrap();
            let t = t.add(&sum_all(&c1.mul(&w1).unwrap()).unwrap()).unwrap();
            let t = t.add(&sum_all(&s.mul(&ws).unwrap()).unwrap()).unwrap();
            t
        },
        vec![a.clone(), b.clone()],
        1e-6,
        1e-5,
    );
    // split
    check_grad(
        |v| {
            let parts = v[0].split(&[1, 1], 0).unwrap();
            let x = sum_all(&parts[0].pow_scalar(2.0).unwrap()).unwrap();
            let y = sum_all(&parts[1].mul_scalar(3.0).unwrap()).unwrap();
            x.add(&y).unwrap()
        },
        vec![a.clone()],
        1e-6,
        1e-5,
    );
    // embedding with repeated indices accumulates gradients
    let idx_data = Tensor::from_slice_i64(&[4], &[1, 0, 1, 1]).unwrap();
    let w = leaf64(&[3, 2], &[0.5, -1.0, 2.0, 0.25, -0.5, 1.5]);
    check_grad(
        |v| {
            let idx = Var::leaf(idx_data.clone());
            let e = embedding(&v[0], &idx).unwrap(); // [4, 2]
            let wt = var_f64(
                &[4, 2],
                &[1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 0.25, 0.75],
                false,
            )
            .unwrap();
            sum_all(&e.mul(&wt).unwrap()).unwrap()
        },
        vec![w.clone()],
        1e-6,
        1e-5,
    );
    // explicit check: row 1 used 3 times
    let idx = Var::leaf(idx_data);
    let e = embedding(&w, &idx).unwrap();
    sum_all(&e).unwrap().backward().unwrap();
    let g = w.grad().unwrap().to_vec_f64();
    // weights all ones through sum: row0 once, row1 thrice, row2 zero
    assert_eq!(g, vec![1.0, 1.0, 3.0, 3.0, 0.0, 0.0]);
}

#[test]
fn normalization_grads() {
    let x = leaf64(&[2, 4], &[0.5, 1.5, -2.0, 3.0, 0.25, -1.0, 2.5, 0.75]);
    let w = leaf64(&[4], &[1.1, 0.9, 1.3, 0.7]);
    let b = leaf64(&[4], &[0.1, -0.2, 0.3, 0.05]);
    check_grad(
        |v| {
            let y = layer_norm(&v[0], &[4], Some(&v[1]), Some(&v[2]), 1e-5).unwrap();
            let wt = var_f64(
                &[2, 4],
                &[1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, 0.75],
                false,
            )
            .unwrap();
            sum_all(&y.mul(&wt).unwrap()).unwrap()
        },
        vec![x.clone(), w.clone(), b.clone()],
        1e-6,
        1e-5,
    );
    // layer_norm without affine parameters and with multi-dim normalized shape
    let x3 = leaf64(
        &[2, 2, 2],
        &(0..8).map(|i| i as f64 * 0.3 - 1.2).collect::<Vec<_>>(),
    );
    check_grad(
        |v| {
            let y = layer_norm(&v[0], &[2, 2], None, None, 1e-5).unwrap();
            let wt = var_f64(
                &[2, 2, 2],
                &(0..8).map(|i| 1.0 + i as f64 * 0.2).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            sum_all(&y.mul(&wt).unwrap()).unwrap()
        },
        vec![x3.clone()],
        1e-6,
        1e-5,
    );
    // rms_norm
    let rw = leaf64(&[4], &[1.2, 0.8, 1.1, 0.9]);
    check_grad(
        |v| {
            let y = rms_norm(&v[0], &[4], Some(&v[1]), 1e-5).unwrap();
            let wt = var_f64(&[2, 4], &[1.0, 0.5, -1.0, 2.0, 0.3, -0.7, 1.4, 0.6], false).unwrap();
            sum_all(&y.mul(&wt).unwrap()).unwrap()
        },
        vec![x.clone(), rw.clone()],
        1e-6,
        1e-5,
    );
    // batch_norm training mode
    let bn_x = leaf64(&[2, 2, 1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let bw = leaf64(&[2], &[1.3, 0.8]);
    let bb = leaf64(&[2], &[0.2, -0.1]);
    check_grad(
        |v| {
            let y =
                batch_norm(&v[0], Some(&v[1]), Some(&v[2]), None, None, true, 0.1, 1e-5).unwrap();
            let wt = var_f64(
                &[2, 2, 1, 2],
                &[1.0, 0.5, -1.0, 2.0, 0.3, -0.7, 1.4, 0.6],
                false,
            )
            .unwrap();
            sum_all(&y.mul(&wt).unwrap()).unwrap()
        },
        vec![bn_x.clone(), bw.clone(), bb.clone()],
        1e-6,
        1e-5,
    );
    // batch_norm eval mode uses running stats
    let rm = Tensor::from_slice_f64(&[2], &[0.5, -0.25]).unwrap();
    let rv = Tensor::from_slice_f64(&[2], &[1.5, 0.75]).unwrap();
    check_grad(
        |v| {
            let y = batch_norm(
                &v[0],
                Some(&v[1]),
                None,
                Some(&rm),
                Some(&rv),
                false,
                0.1,
                1e-5,
            )
            .unwrap();
            sum_all(&y.mul(&v[0]).unwrap()).unwrap()
        },
        vec![bn_x.clone(), bw.clone()],
        1e-6,
        1e-5,
    );
}

#[test]
fn conv2d_and_pool_grads() {
    let x = leaf64(
        &[1, 2, 3, 3],
        &(0..18).map(|i| (i as f64) * 0.1 - 0.8).collect::<Vec<_>>(),
    );
    let w = leaf64(
        &[2, 2, 2, 2],
        &(0..16).map(|i| (i as f64) * 0.05 - 0.3).collect::<Vec<_>>(),
    );
    let b = leaf64(&[2], &[0.1, -0.2]);
    check_grad(
        |v| {
            let y = conv2d(&v[0], &v[1], Some(&v[2]), (1, 1), (0, 0), (1, 1), 1).unwrap();
            let wt = var_f64(
                &y.shape(),
                &(0..y.numel())
                    .map(|i| (i as f64) * 0.07 + 0.2)
                    .collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            sum_all(&y.mul(&wt).unwrap()).unwrap()
        },
        vec![x.clone(), w.clone(), b.clone()],
        1e-6,
        1e-5,
    );
    // stride 2, padding 1, dilation 1, groups 2, no bias (1 input channel per group)
    let wg = leaf64(
        &[2, 1, 2, 2],
        &(0..8).map(|i| (i as f64) * 0.1 - 0.35).collect::<Vec<_>>(),
    );
    check_grad(
        |v| {
            let y = conv2d(&v[0], &v[1], None, (2, 2), (1, 1), (1, 1), 2).unwrap();
            sum_all(&y.mul(&y).unwrap()).unwrap()
        },
        vec![x.clone(), wg],
        1e-6,
        1e-5,
    );
    // dilation 2 with asymmetric kernel
    let wd = leaf64(&[1, 2, 2, 1], &[0.2, -0.4, 0.6, 0.1]);
    check_grad(
        |v| {
            let y = conv2d(&v[0], &v[1], None, (1, 1), (0, 0), (2, 2), 1).unwrap();
            let wt = var_f64(
                &y.shape(),
                &(0..y.numel())
                    .map(|i| 1.0 + i as f64 * 0.1)
                    .collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            sum_all(&y.mul(&wt).unwrap()).unwrap()
        },
        vec![x.clone(), wd],
        1e-6,
        1e-5,
    );
    // pooling
    let px = leaf64(
        &[1, 1, 4, 4],
        &(0..16)
            .map(|i| ((i * 7) % 11) as f64 * 0.1)
            .collect::<Vec<_>>(),
    );
    check_grad(
        |v| {
            let y = pool2d(&v[0], (2, 2), (1, 1), (0, 0), true).unwrap();
            let wt = var_f64(
                &y.shape(),
                &(0..y.numel())
                    .map(|i| 0.5 + i as f64 * 0.25)
                    .collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            sum_all(&y.mul(&wt).unwrap()).unwrap()
        },
        vec![px.clone()],
        1e-6,
        1e-5,
    );
    check_grad(
        |v| {
            let y = pool2d(&v[0], (3, 3), (2, 2), (1, 1), false).unwrap();
            sum_all(&y.mul(&y).unwrap()).unwrap()
        },
        vec![px],
        1e-6,
        1e-5,
    );
}

#[test]
fn dropout_and_loss_grads() {
    // Dropout keeps values scaled by 1/(1-p) and is deterministic for a seed.
    let x = leaf32(&[20], &(0..20).map(|i| i as f32 * 0.1).collect::<Vec<_>>());
    let y1 = dropout(&x, 0.3, true, 123).unwrap();
    let y2 = dropout(&x, 0.3, true, 123).unwrap();
    assert_eq!(y1.data().to_vec_f32(), y2.data().to_vec_f32());
    let yv = y1.data().to_vec_f32();
    assert!(yv.iter().any(|&v| v == 0.0));
    // non-zero values must equal x/(1-p)
    for i in 0..20 {
        assert!(yv[i] == 0.0 || (yv[i] - (i as f32 * 0.1) / 0.7).abs() < 1e-5);
    }
    sum_all(&y1).unwrap().backward().unwrap();
    let g = x.grad().unwrap().to_vec_f32();
    let mut kept = 0usize;
    for i in 0..20 {
        // The mask is recovered from the gradient (x[0] is zero, so the
        // forward value alone cannot distinguish "dropped" from "kept zero").
        assert!(
            g[i] == 0.0 || (g[i] - 1.0 / 0.7).abs() < 1e-6,
            "grad {}",
            g[i]
        );
        assert!((yv[i] - g[i] * (i as f32 * 0.1)).abs() < 1e-5);
        if g[i] != 0.0 {
            kept += 1;
        }
    }
    assert!(kept > 0 && kept < 20, "dropout kept {} of 20", kept);
    // eval mode is the identity
    let xe = leaf32(&[3], &[1.0, 2.0, 3.0]);
    let ye = dropout(&xe, 0.5, false, 1).unwrap();
    assert_eq!(ye.data().to_vec_f32(), vec![1.0, 2.0, 3.0]);
    assert!(dropout(&xe, 1.0, true, 1).is_err());
    assert!(dropout(&xe, -0.1, true, 1).is_err());

    // NLL loss: gradient wrt logits equals softmax - one_hot
    let logits = leaf64(
        &[3, 4],
        &[
            0.2, -0.5, 1.1, 0.3, -1.0, 0.4, 0.6, -0.2, 0.9, 0.1, -0.7, 0.5,
        ],
    );
    let targets = Tensor::from_slice_i64(&[3], &[2, 0, 3]).unwrap();
    let loss = cross_entropy(&logits, &targets, None, "mean").unwrap();
    loss.backward().unwrap();
    let g = logits.grad().unwrap().to_vec_f64();
    // independent reference in f64
    let lv = logits.data().to_vec_f64();
    for n in 0..3 {
        let row = &lv[n * 4..n * 4 + 4];
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|x| (x - m).exp()).collect();
        let s: f64 = exps.iter().sum();
        for c in 0..4 {
            let p = exps[c] / s;
            let expected = (p - if c == [2usize, 0, 3][n] { 1.0 } else { 0.0 }) / 3.0;
            assert!((g[n * 4 + c] - expected).abs() < 1e-12, "n={} c={}", n, c);
        }
    }
    // loss equals mean of -log p_target
    let mut ref_loss = 0.0;
    for n in 0..3 {
        let row = &lv[n * 4..n * 4 + 4];
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
        ref_loss += -(row[[2usize, 0, 3][n]] - lse);
    }
    ref_loss /= 3.0;
    assert!((loss.item_f64().unwrap() - ref_loss).abs() < 1e-12);

    // ignore_index and sum reduction
    let t2 = Tensor::from_slice_i64(&[3], &[2, -100, 3]).unwrap();
    let loss2 = cross_entropy(&logits, &t2, Some(-100), "sum").unwrap();
    let mut ref_sum = 0.0;
    for (n, t) in [(0usize, 2usize), (2usize, 3usize)] {
        let row = &lv[n * 4..n * 4 + 4];
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
        ref_sum += -(row[t] - lse);
    }
    assert!((loss2.item_f64().unwrap() - ref_sum).abs() < 1e-12);
    // ignored row must get zero gradient
    logits.zero_grad();
    loss2.backward().unwrap();
    let g2 = logits.grad().unwrap().to_vec_f64();
    for c in 0..4 {
        assert_eq!(g2[4 + c], 0.0);
    }
    // nll_loss directly equals cross_entropy on log_softmax
    let t3 = Tensor::from_slice_i64(&[3], &[1, 2, 0]).unwrap();
    let l3 = leaf64(&[3, 4], &lv);
    let manual = nll_loss(&log_softmax(&l3, -1).unwrap(), &t3, None, "mean").unwrap();
    let ce = cross_entropy(&l3, &t3, None, "mean").unwrap();
    assert!((manual.item_f64().unwrap() - ce.item_f64().unwrap()).abs() < 1e-12);
    // out of range target is rejected
    assert!(cross_entropy(
        &l3,
        &Tensor::from_slice_i64(&[3], &[0, 1, 9]).unwrap(),
        None,
        "mean"
    )
    .is_err());
}

#[test]
fn grad_modes_accumulation_and_lifetimes() {
    let x = leaf64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let y = x.mul_scalar(2.0).unwrap().pow_scalar(2.0).unwrap(); // 4 x^2
    y.retain_grad();
    // two backward passes accumulate on the leaf.
    y.sum().unwrap().backward().unwrap();
    y.sum().unwrap().backward().unwrap();
    let g1 = x.grad().unwrap().to_vec_f64();
    for i in 0..4 {
        assert!((g1[i] - 2.0 * (8.0 * x.data().to_vec_f64()[i])).abs() < 1e-9);
    }
    assert!(
        y.grad().is_some(),
        "retain_grad intermediate must hold a gradient"
    );
    x.zero_grad();
    assert!(x.grad().is_none());
    // without retain_grad, the intermediate keeps no gradient
    let z = x.mul_scalar(3.0).unwrap();
    z.sum().unwrap().backward().unwrap();
    assert!(z.grad().is_none());
    x.zero_grad();
    // no_grad prevents graph construction and does not touch gradients.
    let guard = no_grad();
    assert!(!is_grad_enabled());
    let w = x.mul(&x).unwrap();
    assert!(!w.requires_grad());
    assert!(w.op_name().is_none());
    drop(guard);
    assert!(is_grad_enabled());
    assert!(w.backward().is_err());
    // with_no_grad restores on exit
    with_no_grad(|| {
        let q = x.add_scalar(1.0).unwrap();
        assert!(!q.requires_grad());
    });
    assert!(is_grad_enabled());
    // detach
    let d = x.detach();
    assert!(!d.requires_grad());
    assert!(d.is_leaf());
    // a node built while grad mode is enabled requires grad even if one operand
    // was produced under no_grad.
    let mix = x.mul(&w).unwrap();
    assert!(mix.requires_grad());
    assert!(!w.requires_grad());
    // requires_grad on integer tensors is rejected
    let int_t = Var::leaf(Tensor::from_slice_i64(&[2], &[1, 2]).unwrap());
    assert!(int_t.requires_grad_().is_err());
    // setting requires_grad_ on a float leaf enables tracking
    let f = Var::leaf(Tensor::from_slice_f32(&[2], &[1.0, 2.0]).unwrap());
    assert!(!f.requires_grad());
    f.requires_grad_().unwrap();
    assert!(f.requires_grad());
    let out = f.mul(&f).unwrap();
    out.sum().unwrap().backward().unwrap();
    assert_eq!(f.grad().unwrap().to_vec_f32(), vec![2.0, 4.0]);
    // deep chain should not overflow the Rust stack
    let mut cur = leaf32(&[1], &[0.5]);
    for _ in 0..2000 {
        cur = cur.add_scalar(0.001).unwrap();
    }
    cur.backward().unwrap();
}

#[test]
fn dtype_behaviour_and_errors() {
    // float32 gradients accumulate in float32 with no silent promotion.
    let a = leaf32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = leaf32(&[2, 2], &[0.5, -0.5, 1.0, 2.0]);
    let c = matmul(&a, &b).unwrap();
    assert_eq!(c.dtype(), DType::F32);
    sum_all(&c).unwrap().backward().unwrap();
    assert_eq!(a.grad().unwrap().dtype(), DType::F32);
    assert_eq!(b.grad().unwrap().dtype(), DType::F32);
    // float32 x float64 promotes to float64 but leaf grads return to leaf dtype.
    let a = leaf32(&[2], &[1.0, 2.0]);
    let b = leaf64(&[2], &[0.5, -1.5]);
    let out = a.mul(&b).unwrap();
    assert_eq!(out.dtype(), DType::F64);
    sum_all(&out).unwrap().backward().unwrap();
    assert_eq!(a.grad().unwrap().dtype(), DType::F32);
    assert_eq!(b.grad().unwrap().dtype(), DType::F64);
    assert_eq!(a.grad().unwrap().to_vec_f32(), vec![0.5, -1.5]);
    // matmul shape mismatch is an error before graph construction
    let m1 = leaf32(&[2, 3], &[0.0; 6]);
    let m2 = leaf32(&[2, 3], &[0.0; 6]);
    assert!(matmul(&m1, &m2).is_err());
    // backward seed shape mismatch is rejected
    let x = leaf64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let y = x.sum().unwrap();
    assert!(y.backward_from(&Tensor::zeros(&[2], DType::F64)).is_err());
    // unsupported reduction name
    let logits = leaf64(&[1, 2], &[0.1, 0.2]);
    assert!(cross_entropy(
        &logits,
        &Tensor::from_slice_i64(&[1], &[0]).unwrap(),
        None,
        "none"
    )
    .is_err());
    // hmm: a scalar leaf multiplies with a [2,2] tensor and unbroadcasts correctly.
    let s = leaf64(&[], &[2.0]);
    let t = leaf64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let p = s.mul(&t).unwrap();
    assert_eq!(p.shape(), vec![2, 2]);
    sum_all(&p).unwrap().backward().unwrap();
    assert_eq!(s.grad().unwrap().item_f64().unwrap(), 10.0);
    assert_eq!(t.grad().unwrap().to_vec_f64(), vec![2.0; 4]);
    // node introspection
    let info = p.node_info().unwrap();
    assert_eq!(info.op, "mul");
    assert_eq!(info.inputs.len(), 2);
    assert_eq!(info.out_shape, vec![2, 2]);
    let _ = var_scalar(1.0, false).unwrap();
}
