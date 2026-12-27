mod common;

use common::{assert_all_finite, assert_close, numeric_grad};
use nyx_autograd::Var;
use nyx_nn::init;
use nyx_nn::layers::{
    Conv2d, Dropout, Embedding, Flatten, Gelu, LayerNorm, Linear, Lstm, Module, NormLayer, Pool2d,
    ReLU, RmsNorm, Rnn, Sequential, Sigmoid, Softmax,
};
use nyx_nn::NnError;
use nyx_tensor::{DType, Tensor};

fn var_f64(shape: &[usize], data: &[f64]) -> Var {
    Var::leaf_requires_grad(Tensor::from_slice_f64(shape, data).unwrap()).unwrap()
}

#[test]
fn linear_forward_matches_manual_and_backward_matches_finite_differences() {
    // y = x @ W^T + b, x [2,3], W [2,3], b [2].
    let w = Tensor::from_slice_f64(&[2, 3], &[0.1, -0.2, 0.3, 0.4, 0.5, -0.6]).unwrap();
    let b = Tensor::from_slice_f64(&[2], &[0.05, -0.1]).unwrap();
    let linear = Linear::from_tensors(w.clone(), Some(b.clone())).unwrap();
    let x = var_f64(&[2, 3], &[1.0, 2.0, -1.0, 0.5, -0.5, 2.0]);
    let y = linear.forward(&x).unwrap();
    assert_eq!(y.shape(), vec![2, 2]);
    // Row 0: [1*0.1 + 2*(-0.2) + (-1)*0.3 + 0.05, 1*0.4 + 2*0.5 + (-1)*(-0.6) - 0.1]
    //        = [0.1 - 0.4 - 0.3 + 0.05, 0.4 + 1.0 + 0.6 - 0.1] = [-0.55, 1.9]
    // Row 1: [0.5*0.1 + (-0.5)*(-0.2) + 2*0.3 + 0.05, 0.5*0.4 + (-0.5)*0.5 + 2*(-0.6) - 0.1]
    //        = [0.05 + 0.1 + 0.6 + 0.05, 0.2 - 0.25 - 1.2 - 0.1] = [0.80, -1.35]
    assert_close(
        &y.data().to_vec_f64(),
        &[-0.55, 1.9, 0.80, -1.35],
        1e-12,
        "linear forward",
    );

    let coeffs = Tensor::from_slice_f64(&[2, 2], &[0.7, -1.3, 0.2, 0.9]).unwrap();
    let loss_var = |x: &Var| -> Var {
        let out = linear.forward(x).unwrap();
        let c = Var::leaf(coeffs.clone());
        out.mul(&c).unwrap().sum().unwrap()
    };
    let loss = |x: &Var| -> f64 { loss_var(x).item_f64().unwrap() };
    let lv = loss_var(&x);
    lv.backward().unwrap();
    let gx = x.grad().unwrap().to_vec_f64();
    let ngx = numeric_grad(&x, &|| loss(&x));
    assert_close(&gx, &ngx, 1e-5, "linear dL/dx");
    let gw = linear.weight.grad().unwrap().to_vec_f64();
    let ngw = numeric_grad(&linear.weight, &|| loss(&x));
    assert_close(&gw, &ngw, 1e-5, "linear dL/dW");
    let gb = linear.bias.as_ref().unwrap().grad().unwrap().to_vec_f64();
    let ngb = numeric_grad(linear.bias.as_ref().unwrap(), &|| loss(&x));
    assert_close(&gb, &ngb, 1e-5, "linear dL/db");
    // Analytic bias grad = column sums of coeffs.
    assert_close(&gb, &[0.9, -0.4], 1e-10, "linear bias grad analytic");
}

#[test]
fn linear_supports_zero_bias_and_rank_three_inputs() {
    let w = Tensor::from_slice_f64(&[2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let linear = Linear::from_tensors(w, None).unwrap();
    let x = var_f64(&[2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let y = linear.forward(&x).unwrap();
    assert_eq!(y.shape(), vec![2, 2, 2]);
    assert_close(
        &y.data().to_vec_f64(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        1e-12,
        "identity",
    );
    // Wrong last dimension is rejected.
    let bad = Var::leaf(Tensor::zeros(&[2, 3], DType::F64));
    assert!(matches!(linear.forward(&bad), Err(NnError::Shape(_))));
    // Mismatched bias shape is rejected at construction.
    let w2 = Tensor::zeros(&[3, 2], DType::F64);
    let b2 = Tensor::zeros(&[2], DType::F64);
    assert!(matches!(
        Linear::from_tensors(w2, Some(b2)),
        Err(NnError::Shape(_))
    ));
}

#[test]
fn layer_norm_and_rms_norm_match_reference_and_gradients() {
    let x_data = [
        0.5, -1.5, 2.0, 1.0, 3.0, -2.0, 0.0, 0.25, -0.75, 1.5, 0.5, 2.5,
    ];
    let ln = LayerNorm::from_tensors(
        Tensor::from_slice_f64(&[3], &[1.2, 0.8, -0.5]).unwrap(),
        Tensor::from_slice_f64(&[3], &[0.1, -0.2, 0.3]).unwrap(),
        1e-5,
    )
    .unwrap();
    let x = var_f64(&[2, 2, 3], &x_data);
    let y = ln.norm(&x).unwrap();
    // Reference computation.
    let eps = 1e-5;
    let means: Vec<f64> = x_data
        .chunks(3)
        .map(|c| c.iter().sum::<f64>() / 3.0)
        .collect();
    let vars: Vec<f64> = x_data
        .chunks(3)
        .zip(&means)
        .map(|(c, m)| c.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / 3.0)
        .collect();
    let gw = [1.2, 0.8, -0.5];
    let gb = [0.1, -0.2, 0.3];
    let mut expected = Vec::new();
    for ((xs, m), v) in x_data.chunks(3).zip(&means).zip(&vars) {
        for j in 0..3 {
            expected.push((xs[j] - m) / (v + eps).sqrt() * gw[j] + gb[j]);
        }
    }
    assert_close(
        &y.data().to_vec_f64(),
        &expected,
        1e-12,
        "layernorm forward",
    );
    let loss_ln_var = || -> Var { ln.norm(&x).unwrap().pow_scalar(2.0).unwrap().sum().unwrap() };
    let loss_ln = || -> f64 { loss_ln_var().item_f64().unwrap() };
    let l = loss_ln_var();
    l.backward().unwrap();
    let gx = x.grad().unwrap().to_vec_f64();
    let ngx = numeric_grad(&x, &|| loss_ln());
    assert_close(&gx, &ngx, 1e-5, "layernorm dL/dx");
    let gw_actual = ln.weight.grad().unwrap().to_vec_f64();
    let ngw = numeric_grad(&ln.weight, &|| loss_ln());
    assert_close(&gw_actual, &ngw, 1e-5, "layernorm dL/dgamma");
    let gb_actual = ln.bias.grad().unwrap().to_vec_f64();
    let ngb = numeric_grad(&ln.bias, &|| loss_ln());
    assert_close(&gb_actual, &ngb, 1e-5, "layernorm dL/dbeta");

    // RMSNorm: x / sqrt(mean(x^2) + eps) * weight.
    let rms = RmsNorm::from_tensors(
        Tensor::from_slice_f64(&[3], &[0.5, 1.5, -2.0]).unwrap(),
        1e-6,
    )
    .unwrap();
    let xv = Var::leaf(Tensor::from_slice_f64(&[2, 3], &[1.0, 2.0, 3.0, -1.0, 0.0, 1.0]).unwrap());
    let yv = rms.norm(&xv).unwrap();
    let mut exp_rms = Vec::new();
    for row in xv.data().to_vec_f64().chunks(3) {
        let ms = row.iter().map(|v| v * v).sum::<f64>() / 3.0;
        let r = 1.0 / (ms + 1e-6).sqrt();
        exp_rms.extend([row[0] * r * 0.5, row[1] * r * 1.5, row[2] * r * -2.0]);
    }
    assert_close(&yv.data().to_vec_f64(), &exp_rms, 1e-12, "rmsnorm forward");

    // NormLayer enum dispatches identically.
    let nl = NormLayer::rms(3, 1e-6, DType::F64).unwrap();
    assert_eq!(nl.norm(&xv).unwrap().shape(), vec![2, 3]);
}

#[test]
fn embedding_forward_and_gradient_accumulates_duplicate_indices() {
    let w = Tensor::from_slice_f64(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let emb = Embedding::from_weight(w, None).unwrap();
    let ids = Tensor::from_slice_i64(&[2, 2], &[0, 2, 0, 1]).unwrap();
    let out = emb.forward_ids(&ids).unwrap();
    assert_eq!(out.shape(), vec![2, 2, 2]);
    assert_close(
        &out.data().to_vec_f64(),
        &[1.0, 2.0, 5.0, 6.0, 1.0, 2.0, 3.0, 4.0],
        1e-12,
        "embedding gather",
    );
    let coeffs =
        Tensor::from_slice_f64(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 2.0]).unwrap();
    let c = Var::leaf(coeffs);
    let loss = out.mul(&c).unwrap().sum().unwrap();
    loss.backward().unwrap();
    // Row 0 appears twice: coeffs[0] + coeffs[2] = [1.5, 0.5].
    // Row 1 appears once: coeffs[3] = [-1, 2].
    // Row 2 appears once: coeffs[1] = [0, 1].
    assert_close(
        &emb.weight.grad().unwrap().to_vec_f64(),
        &[1.5, 0.5, -1.0, 2.0, 0.0, 1.0],
        1e-12,
        "embedding grad accumulation",
    );
    // Float indices are rejected.
    let bad = Tensor::from_slice_f32(&[2], &[0.0, 1.0]).unwrap();
    assert!(emb.forward_ids(&bad).is_err());
}

#[test]
fn dropout_scaling_determinism_and_eval_mode() {
    let mut d = Dropout::new(0.5, 1234).unwrap();
    let x = Var::leaf(
        Tensor::from_slice_f64(&[10, 10], &(0..100).map(|i| i as f64).collect::<Vec<_>>()).unwrap(),
    );
    let t1 = d.forward(&x).unwrap().data().to_vec_f64();
    let t2 = d.forward(&x).unwrap().data().to_vec_f64();
    // Training masks differ between calls (counter advances) but the same
    // fraction is dropped; every kept value is scaled by 1/(1-p) = 2.
    assert_ne!(t1, t2);
    let mut zeros = 0;
    for (i, v) in t1.iter().enumerate() {
        if *v == 0.0 {
            zeros += 1;
        } else {
            assert!((v - 2.0 * i as f64).abs() < 1e-12);
        }
    }
    assert!(
        zeros > 20 && zeros < 80,
        "unexpected dropout zeros: {}",
        zeros
    );
    // Deterministic given the same seed and history.
    let da = Dropout::new(0.3, 99).unwrap();
    let db = Dropout::new(0.3, 99).unwrap();
    assert_eq!(
        da.forward(&x).unwrap().data().to_vec_f64(),
        db.forward(&x).unwrap().data().to_vec_f64()
    );
    // Eval mode is the identity.
    d.set_training(false);
    assert_eq!(
        d.forward(&x).unwrap().data().to_vec_f64(),
        x.data().to_vec_f64()
    );
    // Invalid probability is rejected.
    assert!(Dropout::new(1.0, 1).is_err());
    assert!(Dropout::new(-0.1, 1).is_err());
}

#[test]
fn conv2d_and_pool2d_match_hand_computed_reference() {
    // 1x1x3x3 input, 1 output channel, 2x2 kernel of ones, stride 1 -> 2x2 output.
    let conv = Conv2d::new(1, 1, (2, 2), (1, 1), (0, 0), (1, 1), 1, true, DType::F64, 7).unwrap();
    conv.weight
        .set_data(Tensor::from_slice_f64(&[1, 1, 2, 2], &[1.0, 1.0, 1.0, 1.0]).unwrap())
        .unwrap();
    conv.bias
        .as_ref()
        .unwrap()
        .set_data(Tensor::from_slice_f64(&[1], &[0.5]).unwrap())
        .unwrap();
    let x = Var::leaf_requires_grad(
        Tensor::from_slice_f64(
            &[1, 1, 3, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        )
        .unwrap(),
    )
    .unwrap();
    let y = conv.conv(&x).unwrap();
    assert_eq!(y.shape(), vec![1, 1, 2, 2]);
    // windows: (1+2+4+5)+0.5=12.5, (2+3+5+6)+0.5=16.5, (4+5+7+8)+0.5=24.5, (5+6+8+9)+0.5=28.5
    assert_close(
        &y.data().to_vec_f64(),
        &[12.5, 16.5, 24.5, 28.5],
        1e-12,
        "conv2d forward",
    );
    let loss = y.pow_scalar(2.0).unwrap().sum().unwrap();
    loss.backward().unwrap();
    let gw = numeric_grad(&conv.weight, &|| {
        conv.conv(&x)
            .unwrap()
            .pow_scalar(2.0)
            .unwrap()
            .sum()
            .unwrap()
            .item_f64()
            .unwrap()
    });
    assert_close(
        &conv.weight.grad().unwrap().to_vec_f64(),
        &gw,
        1e-5,
        "conv2d dL/dW",
    );
    let gx = numeric_grad(&x, &|| {
        conv.conv(&x)
            .unwrap()
            .pow_scalar(2.0)
            .unwrap()
            .sum()
            .unwrap()
            .item_f64()
            .unwrap()
    });
    assert_close(&x.grad().unwrap().to_vec_f64(), &gx, 1e-5, "conv2d dL/dx");

    // 2x2 max pool stride 2 over the conv output.
    let pooled = Pool2d::max((2, 2), (2, 2), (0, 0)).pool(&y).unwrap();
    assert_eq!(pooled.shape(), vec![1, 1, 1, 1]);
    assert_close(&pooled.data().to_vec_f64(), &[28.5], 1e-12, "max pool");
    let pooled_avg = Pool2d::avg((2, 2), (2, 2), (0, 0)).pool(&y).unwrap();
    assert_close(
        &pooled_avg.data().to_vec_f64(),
        &[(12.5 + 16.5 + 24.5 + 28.5) / 4.0],
        1e-12,
        "avg pool",
    );

    // With padding=1 and 3x3 kernel of ones, an all-ones 3x3 input gives
    // corners=4, edges=6 and centre=9.
    let conv_pad = Conv2d::new(
        1,
        1,
        (3, 3),
        (1, 1),
        (1, 1),
        (1, 1),
        1,
        false,
        DType::F64,
        1,
    )
    .unwrap();
    conv_pad
        .weight
        .set_data(Tensor::from_slice_f64(&[1, 1, 3, 3], &[1.0; 9]).unwrap())
        .unwrap();
    let ones = Var::leaf(Tensor::ones(&[1, 1, 3, 3], DType::F64));
    let yp = conv_pad.conv(&ones).unwrap();
    assert_eq!(yp.shape(), vec![1, 1, 3, 3]);
    assert_close(
        &yp.data().to_vec_f64(),
        &[4.0, 6.0, 4.0, 6.0, 9.0, 6.0, 4.0, 6.0, 4.0],
        1e-12,
        "padded conv",
    );
}

#[test]
fn recurrent_layers_produce_finite_outputs_and_gradients() {
    let x = Var::leaf_requires_grad(
        Tensor::from_slice_f64(&[1, 3, 2], &[0.1, 0.2, -0.3, 0.4, 0.5, -0.6]).unwrap(),
    )
    .unwrap();
    let rnn = Rnn::new(2, 4, DType::F64, 11).unwrap();
    let out = rnn.run(&x).unwrap();
    assert_eq!(out.shape(), vec![1, 3, 4]);
    assert_all_finite(&out.data(), "rnn output");
    out.pow_scalar(2.0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    let g = rnn.weight_hh.grad().expect("rnn weight_hh grad");
    assert!(
        g.to_vec_f64().iter().any(|v| v.abs() > 1e-12),
        "rnn gradients must be non-zero"
    );
    assert!(x.grad().is_some());

    let x2 = Var::leaf_requires_grad(
        Tensor::from_slice_f64(&[1, 3, 2], &[0.1, 0.2, -0.3, 0.4, 0.5, -0.6]).unwrap(),
    )
    .unwrap();
    let lstm = Lstm::new(2, 3, DType::F64, 12).unwrap();
    let out2 = lstm.run(&x2).unwrap();
    assert_eq!(out2.shape(), vec![1, 3, 3]);
    assert_all_finite(&out2.data(), "lstm output");
    out2.pow_scalar(2.0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert!(lstm
        .weight_ih
        .grad()
        .unwrap()
        .to_vec_f64()
        .iter()
        .any(|v| v.abs() > 1e-12));
    // Wrong input size is rejected with a shape error.
    let bad = Var::leaf(Tensor::zeros(&[1, 2, 5], DType::F64));
    assert!(matches!(rnn.forward(&bad), Err(NnError::Shape(_))));
    assert!(matches!(lstm.forward(&bad), Err(NnError::Shape(_))));
}

#[test]
fn activation_modules_and_sequential_container() {
    let x = Var::leaf(Tensor::from_slice_f64(&[2, 3], &[-1.0, 0.0, 2.0, 0.5, -0.5, 1.5]).unwrap());
    let relu = ReLU.forward(&x).unwrap();
    assert_close(
        &relu.data().to_vec_f64(),
        &[0.0, 0.0, 2.0, 0.5, 0.0, 1.5],
        1e-12,
        "relu",
    );
    let sig = Sigmoid.forward(&x).unwrap();
    let exp_sig: Vec<f64> = x
        .data()
        .to_vec_f64()
        .iter()
        .map(|v| 1.0 / (1.0 + (-v).exp()))
        .collect();
    assert_close(&sig.data().to_vec_f64(), &exp_sig, 1e-12, "sigmoid");
    for gelu in [Gelu::exact(), Gelu::tanh()] {
        let g = gelu.forward(&x).unwrap();
        assert_all_finite(&g.data(), "gelu");
    }
    let sm = Softmax::last().forward(&x).unwrap();
    let rows = sm.data().to_vec_f64();
    assert!((rows[0] + rows[1] + rows[2] - 1.0).abs() < 1e-12);
    assert!((rows[3] + rows[4] + rows[5] - 1.0).abs() < 1e-12);

    // Sequential of Linear -> ReLU -> Linear with named parameters.
    let l1 = Linear::new(3, 4, true, DType::F64, 1)
        .unwrap()
        .with_name("l1");
    let l2 = Linear::new(4, 2, true, DType::F64, 2)
        .unwrap()
        .with_name("l2");
    let mut seq = Sequential::new(vec![Box::new(l1), Box::new(ReLU), Box::new(l2)]);
    let y = seq.run(&x).unwrap();
    assert_eq!(y.shape(), vec![2, 2]);
    let names: Vec<String> = seq
        .named_parameters()
        .iter()
        .map(|(n, _)| n.clone())
        .collect();
    assert_eq!(
        names,
        vec!["0.l1.weight", "0.l1.bias", "2.l2.weight", "2.l2.bias"]
    );
    // Strict state dict: a missing key fails, a round-trip succeeds.
    let sd = seq.state_dict();
    let mut mangled = sd.clone();
    mangled.pop();
    assert!(matches!(
        seq.load_state_dict(&mangled),
        Err(NnError::NotFound(_))
    ));
    let extra = {
        let mut e = sd.clone();
        e.push(("bogus".to_string(), Tensor::zeros(&[1], DType::F64)));
        e
    };
    assert!(seq.load_state_dict(&extra).is_err());
    let mut wrong_shape = sd.clone();
    wrong_shape[0].1 = Tensor::zeros(&[1, 1], DType::F64);
    assert!(matches!(
        seq.load_state_dict(&wrong_shape),
        Err(NnError::Shape(_))
    ));
    seq.load_state_dict(&sd).unwrap();
    seq.set_training_all(false);
    assert!(!seq.training());

    let flat = Flatten
        .forward(&Var::leaf(Tensor::zeros(&[2, 3, 4], DType::F64)))
        .unwrap();
    assert_eq!(flat.shape(), vec![2, 12]);
}

#[test]
fn initialisers_respect_bounds_seed_and_orthogonality() {
    let u1 = init::uniform(&[200], -0.5, 0.5, DType::F64, 5).unwrap();
    let u2 = init::uniform(&[200], -0.5, 0.5, DType::F64, 5).unwrap();
    assert_eq!(u1.to_vec_f64(), u2.to_vec_f64());
    assert!(u1.to_vec_f64().iter().all(|v| *v >= -0.5 && *v <= 0.5));
    let n = init::truncated_normal(&[500], 0.0, 1.0, DType::F64, 6).unwrap();
    assert!(n.to_vec_f64().iter().all(|v| v.abs() <= 2.0));
    // Orthogonal square matrix: Q Q^T = I.
    let q = init::orthogonal(&[4, 4], 1.0, DType::F64, 9).unwrap();
    let prod = nyx_tensor::ops::matmul(&q, &q.t().unwrap())
        .unwrap()
        .to_vec_f64();
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod[i * 4 + j] - expected).abs() < 1e-10);
        }
    }
    // Xavier / Kaiming produce finite values of the right shape and dtype.
    let x = init::xavier_uniform(&[8, 16], 16, 8, DType::F32, 3).unwrap();
    assert_eq!(x.shape(), &[8, 16]);
    assert_eq!(x.dtype(), DType::F32);
    assert_all_finite(&x, "xavier");
    let k = init::kaiming_normal(&[6, 5], 5, DType::F16, 4).unwrap();
    assert_eq!(k.dtype(), DType::F16);
    assert_eq!(
        init::zeros(&[2, 3], DType::F64).unwrap().to_vec_f64(),
        vec![0.0; 6]
    );
}
