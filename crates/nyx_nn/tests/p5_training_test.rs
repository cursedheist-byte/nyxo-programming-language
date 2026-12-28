mod common;

use std::fs;
use std::path::PathBuf;

use common::assert_close;
use nyx_autograd::gradcheck::{gradcheck, GradCheckConfig, GradCheckReport};
use nyx_autograd::ops as A;
use nyx_autograd::{AutogradError, Var};
use nyx_nn::data::{collate_windows, Batch, CausalLmDataset, DataLoader};
use nyx_nn::layers::{Conv2d, Embedding, LayerNorm, Linear, Module, Pool2d, RmsNorm};
use nyx_nn::losses;
use nyx_nn::optim::{trainable, AdamW, LrSchedule, Optimizer};
use nyx_nn::train::{TrainConfig, Trainer};
use nyx_nn::transformer::{CausalLM, ModelConfig};
use nyx_tensor::{DType, Tensor};

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "nyxo_nn_p5_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&d).unwrap();
    d
}

fn var64(shape: &[usize], data: &[f64], requires_grad: bool) -> Var {
    Var::new(
        Tensor::from_slice_with_dtype(shape, data, DType::F64).unwrap(),
        requires_grad,
    )
}

fn aerr(e: nyx_nn::NnError) -> AutogradError {
    AutogradError::Invalid(e.to_string())
}

fn report_f64(
    label: &str,
    build: impl Fn(&[Var]) -> nyx_autograd::VResult<Var>,
    inputs: &[Var],
    sample: Option<usize>,
) -> GradCheckReport {
    let cfg = GradCheckConfig {
        max_elements_per_input: sample,
        ..GradCheckConfig::f64_default()
    };
    let report = gradcheck(build, inputs, &cfg).unwrap_or_else(|e| panic!("{}: {}", label, e));
    println!("{}: {}", label, report.summary());
    assert!(report.passed, "{}: {}", label, report.summary());
    report
}

fn tiny_cfg() -> ModelConfig {
    let mut c = ModelConfig::tiny(16);
    c.hidden_size = 16;
    c.intermediate_size = 24;
    c.num_layers = 1;
    c.num_heads = 2;
    c.num_kv_heads = 1;
    c.max_seq_len = 16;
    c
}

fn grad_model_cfg(dtype: DType) -> ModelConfig {
    let mut c = ModelConfig::tiny(16);
    c.hidden_size = 8;
    c.intermediate_size = 12;
    c.num_layers = 2;
    c.num_heads = 2;
    c.num_kv_heads = 1;
    c.max_seq_len = 8;
    c.dropout = 0.0;
    c.dtype = dtype;
    c
}

fn cycle_tokens(len: usize, period: u32) -> Vec<u32> {
    (0..len).map(|i| (i as u32 % period) + 1).collect()
}

fn gradcheck_values(shape: &[usize], start: f64, step: f64) -> Vec<f64> {
    (0..shape.iter().product::<usize>())
        .map(|i| start + step * (i as f64) - 0.37 * ((i % 5) as f64))
        .collect()
}

// ===========================================================================
// Finite-difference gradient verification (P5)
// ===========================================================================

#[test]
fn gradcheck_autograd_operators_and_nn_layers() {
    // Elementwise arithmetic, broadcasting and every smooth activation.
    let x = var64(&[2, 3], &[0.4, -0.8, 1.3, -1.1, 0.25, 0.9], true);
    let w = var64(&[3], &[0.7, -0.35, 1.15], true);
    let r = report_f64(
        "ops/activations+broadcast",
        |v| {
            let (x, w) = (&v[0], &v[1]);
            let a = x.mul(w)?;
            let p = x.mul(x)?.add_scalar(0.5)?.pow_scalar(1.5)?;
            let t = A::gelu(&a, false)?
                .add(&A::gelu(&a, true)?)?
                .add(&A::sigmoid(&a)?)?
                .add(&A::tanh(&a)?)?
                .add(&A::silu(&a)?)?;
            let q = A::log(&A::exp(&a)?.add_scalar(1.0)?)?;
            A::mean_all(&t.add(&p)?.add(&q)?.mul_scalar(0.3)?)
        },
        &[x.clone(), w.clone()],
        None,
    );
    assert_eq!(r.checked_elements, 9);

    // Matmul, bmm-adjacent reshape/transpose/permute, softmax/log-softmax,
    // reductions, concat/slice/select.
    let a = var64(&[2, 3], &[0.2, -0.6, 0.9, 0.4, 0.1, -0.3], true);
    let b = var64(&[3, 4], &gradcheck_values(&[3, 4], -0.5, 0.11), true);
    let r = report_f64(
        "ops/matmul+softmax+reductions+views",
        |v| {
            let (a, b) = (&v[0], &v[1]);
            let h = A::matmul(a, b)?; // [2,4]
            let s = A::softmax(&h, -1)?;
            let lp = A::log_softmax(&h, -1)?;
            let col = A::sum_axis(&h, 1, true)?; // [2,1]
            let row = A::mean_axis(&h, 0, true)?; // [1,4]
            let joined = A::concat(&[h.clone(), s.clone(), lp.clone()], 1)?; // [2,12]
            let shuffled = A::permute(&joined, &[1, 0])?.transpose(0, 1)?;
            let sliced = A::slice(&joined, &[(0, 2), (2, 8)])?;
            let picked = A::select(&col, 1, 0)?.reshape(&[2, 1])?;
            let total = A::sum_all(&shuffled)?.add(&A::mean_all(&sliced)?)?;
            let extra = A::sum_all(&picked)?.add(&A::sum_all(&row)?)?;
            total.add(&extra)
        },
        &[a.clone(), b.clone()],
        None,
    );
    assert!(r.checked_elements >= 8);

    // Normalisation ops (training-mode batch norm).
    let nx = var64(&[2, 4], &gradcheck_values(&[2, 4], -0.8, 0.23), true);
    let gamma = var64(&[4], &[1.1, 0.7, -0.4, 0.9], true);
    let beta = var64(&[4], &[0.1, -0.2, 0.3, 0.05], true);
    let r = report_f64(
        "ops/layer_norm+rms_norm+batch_norm",
        |v| {
            let (x, g, b) = (&v[0], &v[1], &v[2]);
            let ln = A::layer_norm(x, &[4], Some(g), Some(b), 1e-5)?;
            let rms = A::rms_norm(x, &[4], Some(g), 1e-5)?;
            let bn = A::batch_norm(x, Some(g), Some(b), None, None, true, 0.1, 1e-5)?;
            A::mean_all(&ln.add(&rms)?.add(&bn)?)
        },
        &[nx.clone(), gamma.clone(), beta.clone()],
        None,
    );
    assert!(r.passed, "{}", r.summary());

    // Conv2d + average pooling.
    let cx = var64(
        &[1, 1, 4, 4],
        &gradcheck_values(&[1, 1, 4, 4], -0.7, 0.19),
        true,
    );
    let cw = var64(
        &[2, 1, 3, 3],
        &gradcheck_values(&[2, 1, 3, 3], -0.4, 0.17),
        true,
    );
    let cb = var64(&[2], &[0.2, -0.3], true);
    let r = report_f64(
        "ops/conv2d+avgpool2d",
        |v| {
            let h = A::conv2d(&v[0], &v[1], Some(&v[2]), (1, 1), (0, 0), (1, 1), 1)?;
            let p = A::pool2d(&h, (2, 2), (1, 1), (0, 0), false)?;
            A::mean_all(&A::sigmoid(&p)?)
        },
        &[cx.clone(), cw.clone(), cb.clone()],
        None,
    );
    assert!(r.passed, "{}", r.summary());

    // Embedding (index tensor is a constant), concat and deterministic dropout.
    let ew = var64(&[5, 3], &gradcheck_values(&[5, 3], -0.5, 0.13), true);
    let idx = Var::leaf(Tensor::from_slice_i64(&[2, 2], &[1, 4, 0, 3]).unwrap());
    let dx = var64(&[2, 3], &[0.2, -0.4, 0.7, 1.1, -0.3, 0.5], true);
    let r = report_f64(
        "ops/embedding+concat+dropout",
        |v| {
            let emb = A::embedding(&v[0], &idx)?.reshape(&[4, 3])?;
            let d = A::dropout(&v[1], 0.25, true, 7)?;
            let c = A::concat(&[emb, d], 0)?;
            let k = A::slice(&c, &[(0, 6), (1, 3)])?;
            A::mean_all(&k.mul(&k)?)
        },
        &[ew.clone(), dx.clone()],
        None,
    );
    assert!(r.passed, "{}", r.summary());

    // Module-level layers: Linear, Linear+LoRA, LayerNorm, RmsNorm, Embedding,
    // Conv2d, Pool2d.  Parameter variables are passed to `gradcheck` by
    // cloning the handle (same Rc), so perturbations reach the live module.
    let linear = Linear::new(3, 2, true, DType::F64, 11).unwrap();
    let lx = var64(&[2, 3], &gradcheck_values(&[2, 3], 0.1, 0.21), true);
    let bias = linear.bias.clone().unwrap();
    let r = report_f64(
        "module/Linear(input,weight,bias)",
        |v| {
            let y = linear.forward(&v[0]).map_err(aerr)?;
            A::mean_all(&A::gelu(&y, false)?)
        },
        &[lx.clone(), linear.weight.clone(), bias.clone()],
        None,
    );
    assert!(r.passed);

    let mut lora_linear = Linear::new(3, 2, true, DType::F64, 17).unwrap();
    lora_linear.attach_lora(2, 4.0, 19).unwrap();
    {
        let lora = lora_linear.lora.as_ref().unwrap();
        let bdata = gradcheck_values(lora.b.shape().as_slice(), -0.3, 0.27);
        lora.b
            .set_data(Tensor::from_slice_with_dtype(&lora.b.shape(), &bdata, DType::F64).unwrap())
            .unwrap();
    }
    let lora = lora_linear.lora.as_ref().unwrap();
    let lora_a = lora.a.clone();
    let lora_b = lora.b.clone();
    let lx2 = var64(&[2, 3], &gradcheck_values(&[2, 3], -0.2, 0.31), true);
    let r = report_f64(
        "module/Linear+LoRA",
        |v| {
            let y = lora_linear.forward(&v[0]).map_err(aerr)?;
            A::mean_all(&A::gelu(&y, false)?)
        },
        &[lx2.clone(), lora_a.clone(), lora_b.clone()],
        None,
    );
    assert!(r.passed);

    let ln = LayerNorm::new(&[4], 1e-5, DType::F64).unwrap();
    ln.weight
        .set_data(Tensor::from_slice_with_dtype(&[4], &[1.2, 0.8, -0.5, 0.9], DType::F64).unwrap())
        .unwrap();
    ln.bias
        .set_data(Tensor::from_slice_with_dtype(&[4], &[0.1, -0.2, 0.3, 0.0], DType::F64).unwrap())
        .unwrap();
    let ln_x = var64(&[2, 4], &gradcheck_values(&[2, 4], -0.6, 0.27), true);
    let r = report_f64(
        "module/LayerNorm",
        |v| {
            let y = ln.norm(&v[0]).map_err(aerr)?;
            A::mean_all(&y.mul(&y)?)
        },
        &[ln_x.clone(), ln.weight.clone(), ln.bias.clone()],
        None,
    );
    assert!(r.passed);

    let rms = RmsNorm::new(&[4], 1e-5, DType::F64).unwrap();
    rms.weight
        .set_data(Tensor::from_slice_with_dtype(&[4], &[0.7, 1.3, -0.6, 1.1], DType::F64).unwrap())
        .unwrap();
    let r = report_f64(
        "module/RmsNorm",
        |v| {
            let y = rms.norm(&v[0]).map_err(aerr)?;
            A::mean_all(&y.mul(&y)?)
        },
        &[ln_x.clone(), rms.weight.clone()],
        None,
    );
    assert!(r.passed);

    let emb = Embedding::new(5, 3, DType::F64, 23).unwrap();
    let ids = Tensor::from_slice_i64(&[2, 3], &[0, 2, 4, 1, 3, 0]).unwrap();
    let r = report_f64(
        "module/Embedding",
        |v| {
            let _ = &v[0];
            let y = emb.forward_ids(&ids).map_err(aerr)?;
            A::mean_all(&A::silu(&y)?)
        },
        &[emb.weight.clone()],
        None,
    );
    assert!(r.passed);

    let conv = Conv2d::new(
        1,
        2,
        (3, 3),
        (1, 1),
        (0, 0),
        (1, 1),
        1,
        true,
        DType::F64,
        29,
    )
    .unwrap();
    let cx2 = var64(
        &[1, 1, 4, 4],
        &gradcheck_values(&[1, 1, 4, 4], -0.9, 0.21),
        true,
    );
    let r = report_f64(
        "module/Conv2d",
        |v| {
            let y = conv.conv(&v[0]).map_err(aerr)?;
            A::mean_all(&A::tanh(&y)?)
        },
        &[cx2.clone(), conv.weight.clone(), conv.bias.clone().unwrap()],
        None,
    );
    assert!(r.passed);

    let pool = Pool2d::max((2, 2), (1, 1), (0, 0));
    let px = var64(
        &[1, 1, 4, 4],
        &gradcheck_values(&[1, 1, 4, 4], -0.5, 0.23),
        true,
    );
    let r = report_f64(
        "module/Pool2d(max)",
        |v| {
            let y = pool.pool(&v[0]).map_err(aerr)?;
            A::mean_all(&y)
        },
        &[px],
        None,
    );
    assert!(r.passed);
    let _ = linear;
}

#[test]
fn gradcheck_losses() {
    let logits = var64(
        &[3, 4],
        &[
            0.4, -0.7, 1.1, 0.2, -0.3, 0.8, 0.1, -0.9, 0.5, 0.6, -0.2, 0.0,
        ],
        true,
    );
    let targets = Tensor::from_slice_i64(&[3], &[2, 0, 3]).unwrap();
    let r = report_f64(
        "loss/cross_entropy_loss(mean)",
        |v| Ok(losses::cross_entropy_loss(&v[0], &targets, None, "mean").map_err(aerr)?),
        &[logits.clone()],
        None,
    );
    assert!(r.passed);
    let r = report_f64(
        "loss/cross_entropy_loss(sum,ignore)",
        |v| {
            Ok(losses::cross_entropy_loss(
                &v[0],
                &Tensor::from_slice_i64(&[3], &[2, -100, 3]).unwrap(),
                Some(-100),
                "sum",
            )
            .map_err(aerr)?)
        },
        &[logits.clone()],
        None,
    );
    assert!(r.passed);
    let r = report_f64(
        "loss/nll_loss(log_softmax,mean)",
        |v| {
            let lp = A::log_softmax(&v[0], -1)?;
            Ok(losses::nll_loss(&lp, &targets, None, "mean").map_err(aerr)?)
        },
        &[logits.clone()],
        None,
    );
    assert!(r.passed);

    let pred = var64(&[2, 3], &[0.5, -0.2, 1.1, 0.3, -0.8, 0.7], true);
    let target = var64(&[2, 3], &[0.1, 0.4, -0.6, 0.9, -0.1, 0.2], true);
    let r = report_f64(
        "loss/mse_loss(mean)",
        |v| Ok(losses::mse_loss(&v[0], &v[1], "mean").map_err(aerr)?),
        &[pred.clone(), target.clone()],
        None,
    );
    assert!(r.passed);
    let r = report_f64(
        "loss/l1_loss(sum)",
        |v| Ok(losses::l1_loss(&v[0], &v[1], "sum").map_err(aerr)?),
        &[pred.clone(), target.clone()],
        None,
    );
    assert!(r.passed);

    let bce_t = var64(&[2, 3], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], true);
    let r = report_f64(
        "loss/bce_with_logits_loss(mean)",
        |v| Ok(losses::bce_with_logits_loss(&v[0], &v[1], "mean").map_err(aerr)?),
        &[pred.clone(), bce_t.clone()],
        None,
    );
    assert!(r.passed);

    let probs = var64(&[2, 3], &[0.3, 0.6, 0.2, 0.7, 0.45, 0.8], true);
    let bce_probs_t = var64(&[2, 3], &[1.0, 0.0, 0.0, 1.0, 0.5, 0.25], true);
    let r = report_f64(
        "loss/binary_cross_entropy_loss(mean)",
        |v| Ok(losses::binary_cross_entropy_loss(&v[0], &v[1], "mean", 1e-6).map_err(aerr)?),
        &[probs.clone(), bce_probs_t.clone()],
        None,
    );
    assert!(r.passed);
}

fn pick_params<'a>(params: &'a [nyx_nn::Parameter], suffixes: &[&str]) -> Vec<nyx_autograd::Var> {
    let mut out = Vec::new();
    for suffix in suffixes {
        let p = params
            .iter()
            .find(|p| p.name == *suffix || p.name.ends_with(suffix))
            .unwrap_or_else(|| panic!("parameter ending with {} not found", suffix));
        out.push(p.var.clone());
    }
    out
}

#[test]
fn gradcheck_causal_lm_f64_and_f32_sampled() {
    // F64 full causal LM (RMSNorm + SwiGLU, RoPE, GQA, tied embeddings).
    let model = CausalLM::new(grad_model_cfg(DType::F64), 7).unwrap();
    let params = model.parameters();
    let chosen = pick_params(
        &params,
        &[
            "token_emb.weight",
            "blocks.0.attn.q_proj.weight",
            "blocks.0.attn.k_proj.weight",
            "blocks.1.mlp.gate.weight",
            "norm_f.weight",
        ],
    );
    let tokens = Tensor::from_slice_i64(&[1, 5], &[1, 3, 5, 7, 9]).unwrap();
    let targets = Tensor::from_slice_i64(&[5], &[3, 5, 7, 9, 11]).unwrap();
    let build = |_: &[Var]| {
        let logits = model.forward_tokens(&tokens).map_err(aerr)?;
        let v = logits.shape()[2];
        let flat = logits.reshape(&[5, v])?;
        Ok(losses::cross_entropy_loss(&flat, &targets, None, "mean").map_err(aerr)?)
    };
    let cfg = GradCheckConfig {
        max_elements_per_input: Some(2),
        ..GradCheckConfig::f64_default()
    };
    let report = gradcheck(build, &chosen, &cfg).unwrap_or_else(|e| panic!("CausalLM f64: {}", e));
    println!("model/CausalLM gate|cpu|f64: {}", report.summary());
    assert!(report.passed, "{}", report.summary());
    assert_eq!(report.checked_elements, 10);

    // Second architecture variant: LayerNorm + GELU + learned positions +
    // untied LM head, checking every differentiable block in one graph.
    let mut cfg2 = grad_model_cfg(DType::F64);
    cfg2.rms_norm = false;
    cfg2.use_rope = false;
    cfg2.tie_embeddings = false;
    cfg2.activation = "gelu".to_string();
    cfg2.bias = true;
    cfg2.num_layers = 1;
    let model2 = CausalLM::new(cfg2, 13).unwrap();
    let params2 = model2.parameters();
    let chosen2 = pick_params(
        &params2,
        &[
            "position_emb.weight",
            "blocks.0.attn.v_proj.weight",
            "blocks.0.mlp.fc2.bias",
            "lm_head.weight",
            "norm_f.bias",
        ],
    );
    let tokens2 = Tensor::from_slice_i64(&[1, 4], &[2, 4, 6, 8]).unwrap();
    let targets2 = Tensor::from_slice_i64(&[4], &[4, 6, 8, 10]).unwrap();
    let build2 = |_: &[Var]| {
        let logits = model2.forward_tokens(&tokens2).map_err(aerr)?;
        let v = logits.shape()[2];
        let flat = logits.reshape(&[4, v])?;
        Ok(losses::cross_entropy_loss(&flat, &targets2, None, "mean").map_err(aerr)?)
    };
    let cfg = GradCheckConfig {
        max_elements_per_input: Some(2),
        ..GradCheckConfig::f64_default()
    };
    let report2 =
        gradcheck(build2, &chosen2, &cfg).unwrap_or_else(|e| panic!("CausalLM alt: {}", e));
    println!("model/CausalLM alt|f64: {}", report2.summary());
    assert!(report2.passed, "{}", report2.summary());

    // LoRA adapters: base frozen, gradients only through A and B.
    let mut lora_model = CausalLM::new(grad_model_cfg(DType::F64), 17).unwrap();
    lora_model.apply_lora(2, 4.0, 21).unwrap();
    // Make B non-zero so gradients with respect to A are non-trivial too.
    let lparams = lora_model.parameters();
    for p in &lparams {
        if p.name.ends_with("lora_b") {
            let vals = gradcheck_values(p.var.shape().as_slice(), -0.2, 0.19);
            p.var
                .set_data(Tensor::from_slice_with_dtype(&p.var.shape(), &vals, DType::F64).unwrap())
                .unwrap();
        }
    }
    let lchosen = pick_params(
        &lparams,
        &[
            "blocks.0.attn.q_proj.lora_a",
            "blocks.0.attn.q_proj.lora_b",
            "blocks.1.mlp.gate.lora_a",
            "blocks.1.mlp.gate.lora_b",
        ],
    );
    let ltok = Tensor::from_slice_i64(&[1, 4], &[1, 2, 3, 4]).unwrap();
    let ltgt = Tensor::from_slice_i64(&[4], &[2, 3, 4, 5]).unwrap();
    let lbuild = |_: &[Var]| {
        let logits = lora_model.forward_tokens(&ltok).map_err(aerr)?;
        let v = logits.shape()[2];
        let flat = logits.reshape(&[4, v])?;
        Ok(losses::cross_entropy_loss(&flat, &ltgt, None, "mean").map_err(aerr)?)
    };
    let lcfg = GradCheckConfig {
        max_elements_per_input: Some(2),
        ..GradCheckConfig::f64_default()
    };
    let lreport = gradcheck(lbuild, &lchosen, &lcfg).unwrap_or_else(|e| panic!("LoRA: {}", e));
    println!("lora/CausalLM|f64: {}", lreport.summary());
    assert!(lreport.passed, "{}", lreport.summary());
    assert_eq!(lreport.checked_elements, 8);

    // F32 tiny model with explicitly wider tolerances.
    let f32_model = CausalLM::new(grad_model_cfg(DType::F32), 23).unwrap();
    let f32_params = f32_model.parameters();
    let f32_chosen = pick_params(
        &f32_params,
        &[
            "token_emb.weight",
            "blocks.0.attn.q_proj.weight",
            "blocks.1.mlp.down.weight",
            "norm_f.weight",
        ],
    );
    let f32_tokens = Tensor::from_slice_i64(&[1, 4], &[1, 3, 5, 7]).unwrap();
    let f32_targets = Tensor::from_slice_i64(&[4], &[3, 5, 7, 9]).unwrap();
    let f32_build = |_: &[Var]| {
        let logits = f32_model.forward_tokens(&f32_tokens).map_err(aerr)?;
        let v = logits.shape()[2];
        let flat = logits.reshape(&[4, v])?;
        Ok(losses::cross_entropy_loss(&flat, &f32_targets, None, "mean").map_err(aerr)?)
    };
    let f32_cfg = GradCheckConfig {
        max_elements_per_input: Some(2),
        ..GradCheckConfig::f32_default()
    };
    let f32_report = gradcheck(f32_build, &f32_chosen, &f32_cfg)
        .unwrap_or_else(|e| panic!("CausalLM f32: {}", e));
    println!("model/CausalLM|f32: {}", f32_report.summary());
    assert!(f32_report.passed, "{}", f32_report.summary());
    assert!(
        f32_report.max_abs_error <= f32_cfg.atol,
        "{}",
        f32_report.summary()
    );
}

// ===========================================================================
// Training engine behaviour
// ===========================================================================

fn manual_step(
    model: &CausalLM,
    opt: &mut AdamW,
    batch: &Batch,
    max_norm: Option<f64>,
) -> (f64, f64) {
    let params = opt.params.clone();
    opt.zero_grad();
    let logits = model.forward_tokens(&batch.input_ids).unwrap();
    let b = batch.input_ids.shape()[0];
    let t = batch.input_ids.shape()[1];
    let v = logits.shape()[2];
    let flat = logits.reshape(&[b * t, v]).unwrap();
    let flat_t = batch.targets.contiguous().reshape(&[b * t]).unwrap();
    let loss = losses::cross_entropy_loss(&flat, &flat_t, None, "mean").unwrap();
    let value = loss.item_f64().unwrap();
    loss.backward().unwrap();
    let mut norm = 0.0f64;
    for p in &params {
        if let Some(g) = p.grad() {
            for x in g.contiguous().to_vec_f64() {
                norm += x * x;
            }
        }
    }
    let norm = norm.sqrt();
    if let Some(max) = max_norm {
        nyx_nn::optim::clip_grad_norm(&params, max).unwrap();
    }
    opt.step();
    (value, norm)
}

#[test]
fn gradient_accumulation_partial_final_group_uses_actual_group_length() {
    // 36 tokens, seq 8 => 28 windows; batch 7 => 4 batches; accum 3 => groups
    // of 3 + 1 micro-batches.  The final single-batch group must be scaled by
    // 1/1 rather than 1/3 so its gradient norm matches the full-batch mean.
    let tokens = cycle_tokens(36, 7);
    let dataset = CausalLmDataset::new(tokens, 8).unwrap();
    assert_eq!(dataset.len(), 28);
    let loader = DataLoader::new(dataset.clone(), 7, false, 0).unwrap();
    assert_eq!(loader.num_batches(), 4);
    let cfg = TrainConfig {
        base_lr: 0.01,
        weight_decay: 0.0,
        max_grad_norm: Some(100.0),
        grad_accum_steps: 3,
        schedule: LrSchedule::Constant,
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 0,
    };
    let mut trainer = Trainer::new(CausalLM::new(tiny_cfg(), 4242).unwrap(), cfg).unwrap();
    let summary = trainer.train(&loader, None, 1, None, None, |_| {}).unwrap();
    assert_eq!(summary.optimizer_steps, 2);

    // Reference: one step over the first 21 windows (batches 0..3) and one
    // step over the final 7 windows (batch 3), both full-batch means.
    let order = loader.order(0);
    let first = collate_windows(&dataset.tokens, 8, &order[..21]).unwrap();
    let second = collate_windows(&dataset.tokens, 8, &order[21..28]).unwrap();
    let reference = CausalLM::new(tiny_cfg(), 4242).unwrap();
    let mut opt = AdamW::with_options(
        trainable(&reference.parameters()),
        0.01,
        0.9,
        0.999,
        1e-8,
        0.0,
        true,
        "adamw",
    )
    .unwrap();
    let (loss1, _) = manual_step(&reference, &mut opt, &first, Some(100.0));
    let (loss2, norm2) = manual_step(&reference, &mut opt, &second, Some(100.0));
    let ref_mean_loss = (loss1 * 21.0 + loss2 * 7.0) / 28.0;
    // F32 reduction order differs between one 21-window batch and three
    // 7-window micro-batches, hence the disclosed 1e-4 tolerance.
    assert_close(
        &[summary.history[0].train_loss],
        &[ref_mean_loss],
        1e-4,
        "partial-group training loss",
    );
    assert_close(
        &[summary.history[0].grad_norm],
        &[norm2],
        2e-3,
        "partial-group final gradient norm",
    );
    // With the old 1/accum scaling this norm was ~1/3 too small.
    assert!(
        summary.history[0].grad_norm > norm2 * 0.9,
        "final group grad norm {} should match full-batch {}",
        summary.history[0].grad_norm,
        norm2
    );
    let wa = trainer.model.state_dict();
    let wb = reference.state_dict();
    for ((na, ta), (nb, tb)) in wa.iter().zip(wb.iter()) {
        assert_eq!(na, nb);
        assert_close(
            &ta.to_vec_f64(),
            &tb.to_vec_f64(),
            2e-4,
            &format!("partial-group weights for {}", na),
        );
    }
}

fn assert_weights_equal(a: &CausalLM, b: &CausalLM, what: &str) {
    let sa = a.state_dict();
    let sb = b.state_dict();
    assert_eq!(sa.len(), sb.len(), "{}: state dict length", what);
    for ((na, ta), (nb, tb)) in sa.iter().zip(sb.iter()) {
        assert_eq!(na, nb, "{}: name order", what);
        assert_eq!(
            ta.to_raw_bytes(),
            tb.to_raw_bytes(),
            "{}: weights differ for {}",
            what,
            na
        );
    }
}

#[test]
fn dropout_checkpoint_resume_matches_uninterrupted_run() {
    let mut model_cfg = tiny_cfg();
    model_cfg.dropout = 0.25;
    let tokens = cycle_tokens(64, 13);
    let dataset = CausalLmDataset::new(tokens, 8).unwrap();
    let loader = DataLoader::new(dataset, 4, true, 99).unwrap();
    assert_eq!(loader.num_batches(), 14);
    let cfg = TrainConfig {
        base_lr: 0.02,
        weight_decay: 0.01,
        max_grad_norm: Some(1.0),
        grad_accum_steps: 2,
        schedule: LrSchedule::Cosine {
            warmup_steps: 2,
            total_steps: 14,
            min_lr_ratio: 0.1,
        },
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 0,
    };

    let mut uninterrupted = Trainer::new(
        CausalLM::new(model_cfg.clone(), 31415).unwrap(),
        cfg.clone(),
    )
    .unwrap();
    let sum_un = uninterrupted
        .train(&loader, None, 2, None, None, |_| {})
        .unwrap();
    assert_eq!(sum_un.optimizer_steps, 14);

    let dir = temp_dir("dropout_resume");
    let mut part = Trainer::new(CausalLM::new(model_cfg.clone(), 31415).unwrap(), cfg).unwrap();
    part.train(&loader, None, 1, Some(&dir), None, |_| {})
        .unwrap();
    let saved_counters = part.model.dropout_counters();
    assert!(
        saved_counters.iter().any(|&c| c > 0),
        "dropout masks must have been drawn: {:?}",
        saved_counters
    );
    // 14 batches in epoch 1; one attention + one MLP mask per batch per block.
    assert_eq!(saved_counters, vec![14, 14], "saved mask counters");
    let state_json = fs::read_to_string(dir.join("train_state.json")).unwrap();
    assert!(
        state_json.contains("\"dropout_state\""),
        "checkpoint must persist dropout seeds and counters"
    );
    let saved_state = part.model.dropout_state();
    let mut resumed = Trainer::load_checkpoint(&dir).unwrap();
    assert_eq!(
        resumed.model.dropout_counters(),
        saved_counters,
        "load_checkpoint must restore dropout counters"
    );
    assert_eq!(
        resumed.model.dropout_state(),
        saved_state,
        "load_checkpoint must restore dropout seeds and counters"
    );
    assert_eq!(
        resumed.state.dropout_state.len(),
        2,
        "persisted state covers every block site"
    );
    let sum_b = resumed
        .train(&loader, None, 1, Some(&dir), None, |_| {})
        .unwrap();
    assert_eq!(sum_b.optimizer_steps, 14);
    assert_weights_equal(
        &resumed.model,
        &uninterrupted.model,
        "dropout checkpoint resume",
    );
    // Optimizer moments and step count match bit-for-bit.
    let oa = resumed.optimizer.state_dict();
    let ob = uninterrupted.optimizer.state_dict();
    assert_eq!(oa.len(), ob.len());
    for ((na, ta), (nb, tb)) in oa.iter().zip(ob.iter()) {
        assert_eq!(na, nb);
        assert_eq!(ta.to_raw_bytes(), tb.to_raw_bytes(), "optimizer {}", na);
    }
    assert_eq!(resumed.optimizer.step_count(), 14);
    assert_eq!(
        resumed.model.dropout_counters(),
        uninterrupted.model.dropout_counters(),
        "resumed run must continue the exact mask sequence"
    );
    assert_eq!(resumed.model.dropout_counters(), vec![28, 28]);
    // Full history matches on all deterministic metrics.
    assert_eq!(sum_b.history.len(), sum_un.history.len());
    for (i, (a, b)) in sum_b.history.iter().zip(sum_un.history.iter()).enumerate() {
        assert_eq!(a.epoch, b.epoch, "epoch {}", i);
        assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits(), "loss {}", i);
        assert_eq!(a.train_accuracy.to_bits(), b.train_accuracy.to_bits());
        assert_eq!(a.grad_norm.to_bits(), b.grad_norm.to_bits());
        assert_eq!(a.lr.to_bits(), b.lr.to_bits());
        assert_eq!(a.optimizer_steps, b.optimizer_steps);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.samples, b.samples);
    }
    // A legacy state without dropout_state still loads (fresh counters/seeds).
    let legacy = state_json.replace("\"dropout_state\":", "\"legacy_dropout_state\":");
    fs::write(dir.join("train_state.json"), legacy).unwrap();
    assert!(Trainer::load_checkpoint(&dir).is_ok());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn trainer_rejects_non_f32_mixed_precision_models() {
    let cfg = TrainConfig {
        base_lr: 0.01,
        weight_decay: 0.0,
        max_grad_norm: Some(1.0),
        grad_accum_steps: 1,
        schedule: LrSchedule::Constant,
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 0,
    };
    for dtype in [DType::F16, DType::BF16] {
        let mut mc = tiny_cfg();
        mc.dtype = dtype;
        let model = CausalLM::new(mc, 5).unwrap();
        let err = match Trainer::new(model, cfg.clone()) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("Trainer must reject {}", dtype.name()),
        };
        assert!(
            err.contains("F32") && err.contains("mixed-precision"),
            "unexpected error: {}",
            err
        );
    }
    // An F64 model is also outside the verified F32 training path.
    let mut mc = tiny_cfg();
    mc.dtype = DType::F64;
    let model = CausalLM::new(mc, 5).unwrap();
    assert!(Trainer::new(model, cfg).is_err());
}
