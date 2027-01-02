mod common;

use common::{assert_all_finite, assert_close};
// (assert_all_finite is used for tensor outputs below)
use nyx_autograd::Var;
use nyx_nn::layers::Parameter;
use nyx_nn::losses;
use nyx_nn::optim::{
    clip_grad_norm, clip_grad_value, trainable, AdamW, LrSchedule, Optimizer, Sgd,
};
use nyx_nn::NnError;
use nyx_tensor::{DType, Tensor};

/// Quadratic `sum((w - target)^2)` as a Var expression with fresh graph.
fn quadratic_loss(w: &Var, target: &Tensor) -> Var {
    let t = Var::leaf(target.clone());
    let d = w.sub(&t).unwrap();
    d.mul(&d).unwrap().sum().unwrap()
}

fn param(shape: &[usize], data: &[f64]) -> Parameter {
    Parameter::new(
        "w",
        Var::leaf_requires_grad(Tensor::from_slice_f64(shape, data).unwrap()).unwrap(),
    )
}

#[test]
fn sgd_matches_closed_form_update_and_converges() {
    let target = Tensor::from_slice_f64(&[3], &[0.5, -1.0, 2.0]).unwrap();
    let p = param(&[3], &[1.0, 2.0, 3.0]);
    let mut opt = Sgd::new(vec![p.clone()], 0.1).unwrap();
    // Exact single step: w <- w - lr * 2 (w - target).
    let mut expected = vec![1.0, 2.0, 3.0];
    let t = target.to_vec_f64();
    for step in 1..=60 {
        opt.zero_grad();
        let loss = quadratic_loss(&p.var, &target);
        loss.backward().unwrap();
        opt.step();
        for i in 0..3 {
            expected[i] -= 0.1 * 2.0 * (expected[i] - t[i]);
        }
        if step == 1 || step == 10 || step == 60 {
            assert_close(&p.data().to_vec_f64(), &expected, 1e-12, "sgd trajectory");
        }
    }
    assert_eq!(opt.step_count(), 60);
    assert_eq!(opt.learning_rate(), 0.1);
    assert_eq!(opt.param_count(), 1);
    let final_loss = quadratic_loss(&p.var, &target).item_f64().unwrap();
    assert!(
        final_loss < 1e-4,
        "SGD did not converge: loss {}",
        final_loss
    );

    // Momentum + weight decay still reduces the loss and records state.
    let p2 = param(&[3], &[1.0, 2.0, 3.0]);
    let mut sgd_m = Sgd::with_options(vec![p2.clone()], 0.05, 0.9, 0.0, 0.0, true).unwrap();
    let start = quadratic_loss(&p2.var, &target).item_f64().unwrap();
    for _ in 0..200 {
        sgd_m.zero_grad();
        quadratic_loss(&p2.var, &target).backward().unwrap();
        sgd_m.step();
    }
    let end = quadratic_loss(&p2.var, &target).item_f64().unwrap();
    assert!(
        end < start * 1e-3,
        "momentum SGD did not converge: {} -> {}",
        start,
        end
    );
    let sd = sgd_m.state_dict();
    assert!(sd.iter().any(|(k, _)| k == "sgd.step"));
    assert!(sd.iter().any(|(k, _)| k.starts_with("sgd.momentum.")));

    // Nesterov requires momentum and zero dampening.
    assert!(Sgd::with_options(vec![p.clone()], 0.1, 0.0, 0.0, 0.0, true).is_err());
    assert!(Sgd::with_options(vec![p.clone()], -1.0, 0.0, 0.0, 0.0, false).is_err());
}

#[test]
fn adamw_and_adam_converge_and_weight_decay_differs() {
    let target = Tensor::from_slice_f64(&[4], &[1.0, -2.0, 0.5, 3.0]).unwrap();
    let run = |decoupled: bool, wd: f64| -> (Vec<f64>, f64) {
        let p = param(&[4], &[0.0, 0.0, 0.0, 0.0]);
        let mut opt = if decoupled {
            AdamW::with_options(vec![p.clone()], 0.05, 0.9, 0.999, 1e-8, wd, true, "adamw").unwrap()
        } else {
            AdamW::with_options(vec![p.clone()], 0.05, 0.9, 0.999, 1e-8, wd, false, "adam").unwrap()
        };
        let start = quadratic_loss(&p.var, &target).item_f64().unwrap();
        for _ in 0..300 {
            opt.zero_grad();
            quadratic_loss(&p.var, &target).backward().unwrap();
            opt.step();
        }
        let end = quadratic_loss(&p.var, &target).item_f64().unwrap();
        let _ = start;
        (p.data().to_vec_f64(), end)
    };
    let (w_plain, loss_plain) = run(true, 0.0);
    assert!(
        loss_plain < 1e-6,
        "AdamW did not converge: loss {}",
        loss_plain
    );
    assert_close(
        &w_plain,
        &[1.0, -2.0, 0.5, 3.0],
        1e-2,
        "AdamW converged weights",
    );

    let (w_wd, _) = run(true, 0.5);
    let (w_adam, _) = run(false, 0.5);
    // Decoupled decay shrinks weights toward zero; L2 decay does not shrink the
    // optimum as strongly.  They must not be identical.
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm(&w_wd) < norm(&w_plain));
    assert!((norm(&w_wd) - norm(&w_adam)).abs() > 1e-3);
    assert!(
        w_wd.iter().all(|v| v.is_finite()),
        "adamw weights must be finite"
    );

    // Invalid hyperparameters are rejected.
    let p = param(&[1], &[0.0]);
    assert!(
        AdamW::with_options(vec![p.clone()], 0.1, 1.0, 0.999, 1e-8, 0.0, true, "adamw").is_err()
    );
    assert!(
        AdamW::with_options(vec![p.clone()], 0.1, 0.9, 0.999, 0.0, 0.0, true, "adamw").is_err()
    );
    assert!(AdamW::new(vec![p], -0.1).is_err());
}

#[test]
fn optimizer_state_resume_matches_uninterrupted_training() {
    let target = Tensor::from_slice_f64(&[3], &[2.0, -1.0, 0.25]).unwrap();
    let init = [0.3, 0.7, -0.4];
    // Reference: 20 uninterrupted steps.
    let pa = param(&[3], &init);
    let mut oa = AdamW::new(vec![pa.clone()], 0.05).unwrap();
    for _ in 0..20 {
        oa.zero_grad();
        quadratic_loss(&pa.var, &target).backward().unwrap();
        oa.step();
    }
    // Interrupted: 8 steps, snapshot, fresh optimizer, 12 more steps.
    let pb = param(&[3], &init);
    let mut ob = AdamW::new(vec![pb.clone()], 0.05).unwrap();
    for _ in 0..8 {
        ob.zero_grad();
        quadratic_loss(&pb.var, &target).backward().unwrap();
        ob.step();
    }
    let sd = ob.state_dict();
    assert!(sd.iter().any(|(k, _)| k == "adamw.step"));
    assert!(sd.iter().any(|(k, _)| k == "adamw.m.0"));
    let weights_at_8 = pb.data();
    let mut oc = AdamW::new(vec![pb.clone()], 0.05).unwrap();
    oc.load_state_dict(&sd).unwrap();
    assert_eq!(oc.step_count(), 8);
    for _ in 0..12 {
        oc.zero_grad();
        quadratic_loss(&pb.var, &target).backward().unwrap();
        oc.step();
    }
    assert_eq!(oc.step_count(), 20);
    assert_close(
        &pa.data().to_vec_f64(),
        &pb.data().to_vec_f64(),
        1e-12,
        "resume equivalence",
    );
    assert_ne!(weights_at_8.to_vec_f64(), pa.data().to_vec_f64());

    // Malformed optimizer state is rejected.
    let mut bad = sd.clone();
    bad.retain(|(k, _)| k != "adamw.step");
    assert!(matches!(
        oc.load_state_dict(&bad),
        Err(NnError::NotFound(_))
    ));
    let mut bad2 = sd.clone();
    bad2.push(("adamw.m.99".to_string(), Tensor::zeros(&[3], DType::F64)));
    assert!(matches!(oc.load_state_dict(&bad2), Err(NnError::Format(_))));
    let mut bad3 = sd.clone();
    for (k, t) in bad3.iter_mut() {
        if k == "adamw.m.0" {
            *t = Tensor::zeros(&[2, 2], DType::F64);
        }
    }
    assert!(matches!(oc.load_state_dict(&bad3), Err(NnError::Shape(_))));
}

#[test]
fn gradient_clipping_and_frozen_parameter_filtering() {
    let p = param(&[2], &[0.0, 0.0]);
    p.var
        .set_grad(Some(Tensor::from_slice_f64(&[2], &[3.0, 4.0]).unwrap()))
        .unwrap();
    let norm = clip_grad_norm(&[p.clone()], 2.5).unwrap();
    assert!((norm - 5.0).abs() < 1e-12);
    // clip_coef = max_norm / (norm + 1e-6) = 2.5 / 5.000001.
    let coef = 2.5 / (5.0 + 1e-6);
    assert_close(
        &p.grad().unwrap().to_vec_f64(),
        &[3.0 * coef, 4.0 * coef],
        1e-12,
        "clipped by norm",
    );
    // Clipping when below threshold leaves the gradient unchanged.
    let p_small = param(&[2], &[0.0, 0.0]);
    p_small
        .var
        .set_grad(Some(Tensor::from_slice_f64(&[2], &[0.2, 0.2]).unwrap()))
        .unwrap();
    let n2 = clip_grad_norm(&[p_small.clone()], 2.5).unwrap();
    assert!((n2 - (0.08f64).sqrt()).abs() < 1e-12);
    assert_close(
        &p_small.grad().unwrap().to_vec_f64(),
        &[0.2, 0.2],
        1e-15,
        "unchanged grad",
    );

    clip_grad_value(&[p.clone()], 1.0).unwrap();
    assert_close(
        &p.grad().unwrap().to_vec_f64(),
        &[1.0, 1.0],
        1e-12,
        "clipped by value",
    );

    // Non-finite gradient is reported, not silently laundered.
    let p_nan = param(&[2], &[0.0, 0.0]);
    p_nan
        .var
        .set_grad(Some(
            Tensor::from_slice_f64(&[2], &[f64::INFINITY, 0.0]).unwrap(),
        ))
        .unwrap();
    let n3 = clip_grad_norm(&[p_nan.clone()], 1.0).unwrap();
    assert!(n3.is_infinite());
    assert!(p_nan.grad().unwrap().to_vec_f64()[0].is_infinite());
    assert!(clip_grad_norm(&[p.clone()], 0.0).is_err());

    // trainable() filters frozen parameters.
    let frozen = param(&[2], &[1.0, 2.0]);
    frozen.var.set_requires_grad(false).unwrap();
    let list = vec![p.clone(), frozen.clone()];
    assert_eq!(trainable(&list).len(), 1);
    assert_eq!(trainable(&list)[0].name, "w");
}

#[test]
fn learning_rate_schedules_follow_their_formulas() {
    let base = 1.0;
    assert_eq!(LrSchedule::Constant.lr_at(base, 100), 1.0);
    let warm = LrSchedule::WarmupConstant { warmup_steps: 4 };
    assert!((warm.lr_at(base, 0) - 0.25).abs() < 1e-12);
    assert!((warm.lr_at(base, 3) - 1.0).abs() < 1e-12);
    assert!((warm.lr_at(base, 4) - 1.0).abs() < 1e-12);

    let cos = LrSchedule::Cosine {
        warmup_steps: 10,
        total_steps: 110,
        min_lr_ratio: 0.1,
    };
    assert!((cos.lr_at(base, 0) - 0.1).abs() < 1e-12);
    assert!((cos.lr_at(base, 9) - 1.0).abs() < 1e-12);
    assert!((cos.lr_at(base, 60) - 0.55).abs() < 1e-9);
    assert!((cos.lr_at(base, 110) - 0.1).abs() < 1e-12);
    assert!((cos.lr_at(base, 500) - 0.1).abs() < 1e-12);
    let mut prev = f64::INFINITY;
    for step in 10..=110 {
        let lr = cos.lr_at(base, step);
        assert!(lr <= prev + 1e-12, "cosine schedule must be non-increasing");
        prev = lr;
    }

    let step_sched = LrSchedule::Step {
        step_size: 5,
        gamma: 0.5,
    };
    assert!((step_sched.lr_at(base, 0) - 1.0).abs() < 1e-12);
    assert!((step_sched.lr_at(base, 4) - 1.0).abs() < 1e-12);
    assert!((step_sched.lr_at(base, 5) - 0.5).abs() < 1e-12);
    assert!((step_sched.lr_at(base, 10) - 0.25).abs() < 1e-12);

    let lin = LrSchedule::Linear {
        warmup_steps: 0,
        total_steps: 100,
    };
    assert!((lin.lr_at(base, 0) - 1.0).abs() < 1e-12);
    assert!((lin.lr_at(base, 50) - 0.5).abs() < 1e-12);
    assert_eq!(lin.lr_at(base, 100), 0.0);
    assert_eq!(lin.lr_at(base, 150), 0.0);
}

#[test]
fn loss_functions_are_numerically_stable_and_match_references() {
    // Cross-entropy vs manual log-softmax for logits [3, 4].
    let logits_data = [
        1.0, 2.0, 0.5, -1.0, // row 0
        0.1, 0.1, 0.1, 0.1, // row 1
        3.0, -2.0, 0.0, 1.0, // row 2
    ];
    let targets = Tensor::from_slice_i64(&[3], &[1, 3, 0]).unwrap();
    let logits =
        Var::leaf_requires_grad(Tensor::from_slice_f64(&[3, 4], &logits_data).unwrap()).unwrap();
    let manual: Vec<f64> = logits_data
        .chunks(4)
        .zip([1usize, 3, 0])
        .map(|(row, t)| {
            let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
            -(row[t] - lse)
        })
        .collect();
    let mean = losses::cross_entropy_loss(&logits, &targets, None, "mean").unwrap();
    let sum = losses::cross_entropy_loss(&logits, &targets, None, "sum").unwrap();
    let none = losses::cross_entropy_loss(&logits, &targets, None, "none").unwrap();
    assert_close(&none.data().to_vec_f64(), &manual, 1e-12, "ce none");
    assert_close(
        &[sum.item_f64().unwrap()],
        &[manual.iter().sum()],
        1e-12,
        "ce sum",
    );
    assert_close(
        &[mean.item_f64().unwrap()],
        &[manual.iter().sum::<f64>() / 3.0],
        1e-12,
        "ce mean",
    );
    // Gradient of mean CE is (softmax - onehot) / N.
    mean.backward().unwrap();
    let g = logits.grad().unwrap().to_vec_f64();
    let mut expected_g = Vec::new();
    for (row, &t) in logits_data.chunks(4).zip(&[1usize, 3, 0]) {
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let denom: f64 = row.iter().map(|v| (v - m).exp()).sum();
        for (j, v) in row.iter().enumerate() {
            let p = (v - m).exp() / denom;
            expected_g.push((p - if j == t { 1.0 } else { 0.0 }) / 3.0);
        }
    }
    assert_close(&g, &expected_g, 1e-12, "ce gradient");

    // ignore_index excludes samples from both mean and gradient.
    let ig = Tensor::from_slice_i64(&[3], &[1, -100, 0]).unwrap();
    let ce_ig = losses::cross_entropy_loss(&logits, &ig, Some(-100), "mean").unwrap();
    let manual_ig = (manual[0] + manual[2]) / 2.0;
    assert!((ce_ig.item_f64().unwrap() - manual_ig).abs() < 1e-12);
    // Out-of-range target is rejected.
    let bad_targets = Tensor::from_slice_i64(&[3], &[1, 4, 0]).unwrap();
    assert!(losses::cross_entropy_loss(&logits, &bad_targets, None, "mean").is_err());

    // Large-magnitude logits must not overflow: BCE-with-logits is linear in x.
    let huge = Var::leaf(Tensor::from_slice_f64(&[4], &[1000.0, -1000.0, 0.0, -50.0]).unwrap());
    let bce_t = Var::leaf(Tensor::from_slice_f64(&[4], &[1.0, 0.0, 1.0, 1.0]).unwrap());
    let bce = losses::bce_with_logits_loss(&huge, &bce_t, "none").unwrap();
    let bce_vals = bce.data().to_vec_f64();
    // max(x,0) - x*z + ln(1+exp(-|x|)) ~ max(x,0) - x*z for |x| = 1000.
    let expected_bce: Vec<f64> = [1000.0f64, -1000.0, 0.0, -50.0]
        .iter()
        .zip([1.0f64, 0.0, 1.0, 1.0])
        .map(|(x, z)| x.max(0.0) - x * z + (1.0 + (-x.abs()).exp()).ln())
        .collect();
    assert_all_finite(&bce.data(), "bce logits");
    assert_close(&bce_vals, &expected_bce, 1e-12, "bce with logits stable");
    let bce_mean = losses::bce_with_logits_loss(&huge, &bce_t, "mean").unwrap();
    assert!((bce_mean.item_f64().unwrap() - expected_bce.iter().sum::<f64>() / 4.0).abs() < 1e-12);

    // Softmax overflow stability: logits around +1e4 with large offset.
    let shifted = Var::leaf(Tensor::from_slice_f64(&[1, 3], &[10000.0, 10001.0, 9999.0]).unwrap());
    let t0 = Tensor::from_slice_i64(&[1], &[1]).unwrap();
    let ce_shift = losses::cross_entropy_loss(&shifted, &t0, None, "mean").unwrap();
    let denom = 1.0 + 1.0f64.exp() + (-1.0f64).exp();
    let expected_shift = denom.ln() - 1.0f64;
    assert!((ce_shift.item_f64().unwrap() - expected_shift).abs() < 1e-9);

    // MSE / L1 / BCE probabilities / accuracy / perplexity.
    let pred = Var::leaf(Tensor::from_slice_f64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap());
    let targ = Var::leaf(Tensor::from_slice_f64(&[2, 2], &[0.0, 2.0, 5.0, 4.0]).unwrap());
    let mse = losses::mse_loss(&pred, &targ, "mean").unwrap();
    assert!((mse.item_f64().unwrap() - (1.0 + 0.0 + 4.0 + 0.0) / 4.0).abs() < 1e-12);
    let l1 = losses::l1_loss(&pred, &targ, "sum").unwrap();
    assert!((l1.item_f64().unwrap() - 3.0).abs() < 1e-12);
    assert!(matches!(
        losses::mse_loss(&pred, &targ, "bogus"),
        Err(NnError::Invalid(_))
    ));
    assert!(losses::mse_loss(&pred, &Var::leaf(Tensor::zeros(&[3], DType::F64)), "mean").is_err());

    // Probability BCE clamps and validates eps.
    let probs = Var::leaf(Tensor::from_slice_f64(&[2], &[0.0, 1.0]).unwrap());
    let pt = Var::leaf(Tensor::from_slice_f64(&[2], &[1.0, 0.0]).unwrap());
    let pbce = losses::binary_cross_entropy_loss(&probs, &pt, "mean", 1e-5).unwrap();
    let v = pbce.item_f64().unwrap();
    assert_all_finite(&pbce.data(), "bce probs");
    assert!(
        v > 5.0,
        "clamped BCE should be large for confident wrong preds, got {}",
        v
    );
    assert!(losses::binary_cross_entropy_loss(&probs, &pt, "mean", 0.7).is_err());

    let class_logits =
        Tensor::from_slice_f64(&[3, 3], &[0.1, 0.9, 0.0, 0.8, 0.1, 0.1, 0.2, 0.3, 0.9]).unwrap();
    let class_targets = Tensor::from_slice_i64(&[3], &[1, 0, 0]).unwrap();
    assert!((losses::accuracy(&class_logits, &class_targets).unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert!((losses::perplexity(0.0) - 1.0).abs() < 1e-12);
    assert!((losses::perplexity(2.0f64.ln()) - 2.0).abs() < 1e-12);
}

#[test]
fn label_smoothed_cross_entropy_matches_reference_and_gradient() {
    // 3 samples, 4 classes; one sample ignored.
    let logits_data = [1.0, 2.0, 0.5, -1.0, 0.1, 0.1, 0.1, 0.1, 3.0, -2.0, 0.0, 1.0];
    let targets = Tensor::from_slice_i64(&[3], &[1, -100, 0]).unwrap();
    let eps = 0.2f64;
    let logits =
        Var::leaf_requires_grad(Tensor::from_slice_f64(&[3, 4], &logits_data).unwrap()).unwrap();
    let loss =
        losses::cross_entropy_loss_smoothed(&logits, &targets, Some(-100), "mean", eps).unwrap();
    // Independent reference: (1-eps)*NLL + eps*mean_k(-log p_k), mean over 2 valid rows.
    let mut expected = 0.0;
    let mut expected_g = Vec::new();
    for (row, &t) in logits_data.chunks(4).zip(&[1i64, -100, 0]) {
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let denom: f64 = row.iter().map(|v| (v - m).exp()).sum();
        let log_probs: Vec<f64> = row
            .iter()
            .map(|v| (v - m).exp() / denom)
            .map(f64::ln)
            .collect();
        if t == -100 {
            expected_g.extend(std::iter::repeat(0.0).take(4));
            continue;
        }
        let nll = -log_probs[t as usize];
        let smooth = -log_probs.iter().sum::<f64>() / 4.0;
        expected += ((1.0 - eps) * nll + eps * smooth) / 2.0;
        // d/dlogit = (softmax - q) / valid where q = (1-eps)*onehot + eps/K.
        for j in 0..4 {
            let p = log_probs[j].exp();
            let q = if j == t as usize {
                1.0 - eps + eps / 4.0
            } else {
                eps / 4.0
            };
            expected_g.push((p - q) / 2.0);
        }
    }
    assert!(
        (loss.item_f64().unwrap() - expected).abs() < 1e-12,
        "smoothed CE value"
    );
    loss.backward().unwrap();
    let g = logits.grad().unwrap().to_vec_f64();
    for (a, b) in g.iter().zip(expected_g.iter()) {
        assert!((a - b).abs() < 1e-12, "smoothed CE grad {} vs {}", a, b);
    }
    // eps = 0 equals plain cross-entropy.
    let plain = losses::cross_entropy_loss(&logits, &targets, Some(-100), "sum").unwrap();
    let zero =
        losses::cross_entropy_loss_smoothed(&logits, &targets, Some(-100), "sum", 0.0).unwrap();
    assert!((plain.item_f64().unwrap() - zero.item_f64().unwrap()).abs() < 1e-12);
    // Out-of-range eps and all-ignored mean are rejected.
    assert!(
        losses::cross_entropy_loss_smoothed(&logits, &targets, Some(-100), "mean", 1.5).is_err()
    );
    assert!(
        losses::cross_entropy_loss_smoothed(&logits, &targets, Some(-100), "mean", -0.1).is_err()
    );
    let all_ig = Tensor::from_slice_i64(&[3], &[-100, -100, -100]).unwrap();
    assert!(
        losses::cross_entropy_loss_smoothed(&logits, &all_ig, Some(-100), "mean", 0.1).is_err()
    );
}

#[test]
fn fused_f32_linear_mse_sgd_step_matches_composite_reference() {
    use nyx_autograd::ops as A;
    use nyx_nn::layers::{Linear, Module};

    fn data(n: usize, seed: u64) -> Vec<f32> {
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
    fn bits_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{what}: element {i}: {x:?} vs {y:?}"
            );
        }
    }
    // Fast fused path shapes: out_features % 16 == 0 and packed cache hit.
    let (batch, din, dout) = (8usize, 64usize, 32usize);
    let x_data = Tensor::from_slice_f32(&[batch, din], &data(batch * din, 501)).unwrap();
    let w_data = Tensor::from_slice_f32(&[dout, din], &data(dout * din, 502)).unwrap();
    let b_data = Tensor::from_slice_f32(&[dout], &data(dout, 503)).unwrap();
    let t_data = Tensor::from_slice_f32(&[batch, dout], &data(batch * dout, 504)).unwrap();

    let layer = Linear::from_tensors(w_data.clone(), Some(b_data.clone())).unwrap();
    let x = Var::new(x_data.clone(), true);
    let t = Var::new(t_data.clone(), true);
    let y = layer.forward(&x).unwrap();
    assert_eq!(y.shape(), vec![batch, dout]);
    let loss = losses::mse_loss(&y, &t, "mean").unwrap();
    loss.backward().unwrap();

    // Same computation composed from matmul + add + sub/mul/sum/div nodes.
    let x2 = Var::new(x_data.clone(), true);
    let w2 = Var::new(w_data.clone(), true);
    let b2 = Var::new(b_data.clone(), true);
    let t2 = Var::new(t_data.clone(), true);
    let y_ref = x2.matmul(&w2.t().unwrap()).unwrap().add(&b2).unwrap();
    let d = A::sub(&y_ref, &t2).unwrap();
    let sq = A::mul(&d, &d).unwrap();
    let loss_ref = A::div_scalar(&A::sum_all(&sq).unwrap(), (batch * dout) as f64).unwrap();
    loss_ref.backward().unwrap();

    bits_eq(
        &y.data().to_vec_f32(),
        &y_ref.data().to_vec_f32(),
        "linear forward",
    );
    bits_eq(
        &loss.data().to_vec_f32(),
        &loss_ref.data().to_vec_f32(),
        "mse loss scalar",
    );
    bits_eq(
        &x.grad().unwrap().to_vec_f32(),
        &x2.grad().unwrap().to_vec_f32(),
        "input grad",
    );
    bits_eq(
        &layer.weight.grad().unwrap().to_vec_f32(),
        &w2.grad().unwrap().to_vec_f32(),
        "weight grad",
    );
    bits_eq(
        &layer.bias.as_ref().unwrap().grad().unwrap().to_vec_f32(),
        &b2.grad().unwrap().to_vec_f32(),
        "bias grad",
    );
    bits_eq(
        &t.grad().unwrap().to_vec_f32(),
        &t2.grad().unwrap().to_vec_f32(),
        "target grad",
    );

    // Plain SGD (no momentum / weight decay) takes the dense `from_fn_f32`
    // update path; the result must be bit-identical to `p - lr * g`.
    let params = vec![
        Parameter::new("weight", layer.weight.clone()),
        Parameter::new("bias", layer.bias.clone().unwrap()),
    ];
    let lr = 0.05f32;
    let mut opt = Sgd::new(params, lr as f64).unwrap();
    opt.step();
    let gs_w = layer.weight.grad().unwrap().to_vec_f32();
    let want_w: Vec<f32> = w_data
        .to_vec_f32()
        .iter()
        .zip(gs_w.iter())
        .map(|(&w, &g)| w - g * lr)
        .collect();
    bits_eq(
        &layer.weight.data().to_vec_f32(),
        &want_w,
        "sgd weight update",
    );
    let gs_b = layer.bias.as_ref().unwrap().grad().unwrap().to_vec_f32();
    let want_b: Vec<f32> = b_data
        .to_vec_f32()
        .iter()
        .zip(gs_b.iter())
        .map(|(&b, &g)| b - g * lr)
        .collect();
    bits_eq(
        &layer.bias.as_ref().unwrap().data().to_vec_f32(),
        &want_b,
        "sgd bias update",
    );
    assert_eq!(opt.step_count(), 1);

    // The forward above populated the packed-B cache for the weight storage.
    // The in-place plain SGD step must invalidate those panels: the next
    // forward has to use the updated weights and match an independent fresh
    // module built from a deep copy of them.
    let updated_w = layer.weight.data();
    let updated_b = layer.bias.as_ref().unwrap().data();
    let fresh_w = Tensor::from_slice_f32(&[dout, din], &updated_w.to_vec_f32()).unwrap();
    let fresh_b = Tensor::from_slice_f32(&[dout], &updated_b.to_vec_f32()).unwrap();
    let fresh_layer = Linear::from_tensors(fresh_w, Some(fresh_b)).unwrap();
    let x_after = Var::new(x_data.clone(), true);
    let y_fresh = fresh_layer.forward(&x_after).unwrap();
    let y_after = layer.forward(&x).unwrap();
    bits_eq(
        &y_after.data().to_vec_f32(),
        &y_fresh.data().to_vec_f32(),
        "linear forward after in-place sgd",
    );
}

#[test]
fn plain_f32_sgd_in_place_is_bit_exact_and_preserves_aliases() {
    // Dense gradient layouts with lengths covering the AVX body and scalar tail.
    for &n in &[1usize, 7, 8, 31, 64] {
        let pvals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let gvals: Vec<f32> = (0..n)
            .map(|i| ((i * 7) % 11) as f32 * 0.125 - 0.5)
            .collect();
        let p = Parameter::new(
            "p",
            Var::leaf_requires_grad(Tensor::from_slice_f32(&[n], &pvals).unwrap()).unwrap(),
        );
        let alias = p.var.data();
        let lr = 0.1f64;
        let lr32 = lr as f32;
        p.var
            .set_grad(Some(Tensor::from_slice_f32(&[n], &gvals).unwrap()))
            .unwrap();
        let mut opt = Sgd::new(vec![p.clone()], lr).unwrap();
        opt.step();
        let got = p.data().to_vec_f32();
        for i in 0..n {
            let want = pvals[i] - gvals[i] * lr32;
            assert_eq!(got[i].to_bits(), want.to_bits(), "dense n={n} elem {i}");
        }
        // A previously borrowed tensor alias must keep the pre-step values
        // (copy-on-write) exactly like the old replace-tensor path.
        let old = alias.to_vec_f32();
        for i in 0..n {
            assert_eq!(old[i].to_bits(), pvals[i].to_bits(), "alias n={n} elem {i}");
        }
        // The gradient tensor itself is untouched.
        assert_eq!(
            p.var.grad().unwrap().to_vec_f32(),
            gvals,
            "gradient mutated for n={n}"
        );
        assert_eq!(opt.step_count(), 1);
    }

    // Transposed 2-D gradient layout: logical shape [rows, cols], strides
    // [1, rows] (the layout produced by Linear weight backward).
    let rows = 5usize;
    let cols = 7usize;
    let pvals: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 5) % 17) as f32 * 0.1875 - 1.25)
        .collect();
    let base: Vec<f32> = (0..cols * rows)
        .map(|i| ((i * 11) % 23) as f32 * 0.0625 - 0.75)
        .collect();
    let base_t = Tensor::from_slice_f32(&[cols, rows], &base).unwrap();
    let g = base_t.transpose(0, 1).unwrap();
    assert_eq!(g.shape(), &[rows, cols]);
    assert_eq!(g.strides(), &[1, rows]);
    assert!(!g.is_contiguous());
    let logical_g = g.to_vec_f32();
    let p = Parameter::new(
        "w",
        Var::leaf_requires_grad(Tensor::from_slice_f32(&[rows, cols], &pvals).unwrap()).unwrap(),
    );
    let alias = p.var.data();
    let lr = 0.25f64;
    let lr32 = lr as f32;
    p.var.set_grad(Some(g)).unwrap();
    let mut opt = Sgd::new(vec![p.clone()], lr).unwrap();
    opt.step();
    let got = p.data().to_vec_f32();
    for j in 0..rows * cols {
        let want = pvals[j] - logical_g[j] * lr32;
        assert_eq!(
            got[j].to_bits(),
            want.to_bits(),
            "transposed grad elem {j}: got {} want {}",
            got[j],
            want
        );
    }
    let old = alias.to_vec_f32();
    for j in 0..rows * cols {
        assert_eq!(old[j].to_bits(), pvals[j].to_bits(), "transposed alias {j}");
    }
}
