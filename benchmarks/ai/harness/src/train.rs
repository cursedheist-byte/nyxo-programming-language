//! ML training-step benchmarks (domain B): forward, loss, backward and
//! optimizer steps using `nyx_autograd` + `nyx_nn`.  These rows are NYXO-only
//! on this host because no comparable Python deep-learning framework is
//! installed (PyTorch is not available for this Python/CPU combination).

use std::fs;
use std::time::Instant;

use nyx_autograd::gradcheck::{gradcheck, GradCheckConfig, GradCheckReport};
use nyx_autograd::ops as A;
use nyx_autograd::{AutogradError, Var};
use nyx_json::Json;
use nyx_nn::data::{collate_windows, CausalLmDataset, DataLoader};
use nyx_nn::layers::{Linear, Module};
use nyx_nn::losses::{self, cross_entropy_loss};
use nyx_nn::optim::{clip_grad_norm, trainable, AdamW, LrSchedule, Optimizer};
use nyx_nn::train::{TrainConfig, Trainer};
use nyx_nn::transformer::{CausalLM, ModelConfig};
use nyx_tensor::{DType, Tensor};

use crate::common::*;

/// Supplementary training phase breakdown (protocol 3.0): raw per-rep phase
/// timings and their median plus samples/s. These describe the same measured
/// steps as the headline total; they are timing-derived diagnostics and are
/// excluded from cross-block/cross-side deterministic equality.
fn push_phase_extras(
    extra: &mut Vec<(String, Json)>,
    phases: &[(&str, Vec<f64>)],
    samples_per_sec: f64,
) {
    for (name, raw) in phases {
        if raw.is_empty() {
            continue;
        }
        let st = Timing::from_raw(raw.clone());
        extra.push((
            format!("phase_{}_median_ms", name),
            Json::float(round6(st.median_ms)),
        ));
        extra.push((
            format!("phase_{}_raw_ms", name),
            Json::Array(raw.iter().map(|x| Json::float(round6(*x))).collect()),
        ));
    }
    extra.push((
        "samples_per_sec".to_string(),
        Json::float(round6(samples_per_sec)),
    ));
}

fn target_labels(n: usize, classes: usize) -> Tensor {
    let data: Vec<i64> = (0..n).map(|i| ((i * 7 + 3) % classes) as i64).collect();
    Tensor::from_slice_i64(&[n], &data).expect("labels")
}

fn model_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 512,
        hidden_size: 128,
        intermediate_size: 256,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        max_seq_len: 64,
        rope_theta: 10000.0,
        rms_norm: true,
        use_rope: true,
        tie_embeddings: true,
        dropout: 0.0,
        eps: 1e-5,
        bias: false,
        activation: "gelu".to_string(),
        dtype: DType::F32,
    }
}

struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn new() -> Result<Mlp, String> {
        let e = |err: nyx_nn::NnError| err.to_string();
        Ok(Mlp {
            fc1: Linear::new(512, 512, true, DType::F32, 101).map_err(e)?,
            fc2: Linear::new(512, 10, true, DType::F32, 102).map_err(e)?,
        })
    }
    fn parameters(&self) -> Vec<nyx_nn::Parameter> {
        let mut p = self.fc1.parameters();
        p.extend(self.fc2.parameters());
        p
    }
    fn forward(&self, x: &Var) -> Result<Var, String> {
        let e = |err: nyx_nn::NnError| err.to_string();
        let h = self.fc1.forward(x).map_err(e)?;
        let h = h.relu().map_err(|err| err.to_string())?;
        self.fc2.forward(&h).map_err(e)
    }
}

fn mlp_flops() -> f64 {
    // Forward matmul FLOPs; forward+backward is conventionally ~3x forward.
    2.0 * (128.0 * 512.0 * 512.0 + 128.0 * 512.0 * 10.0)
}

fn aerr(e: nyx_nn::NnError) -> AutogradError {
    AutogradError::Invalid(e.to_string())
}

fn grad_bench_model_config(dtype: DType) -> ModelConfig {
    let mut c = ModelConfig::tiny(32);
    c.hidden_size = 16;
    c.intermediate_size = 32;
    c.num_layers = 1;
    c.num_heads = 2;
    c.num_kv_heads = 1;
    c.max_seq_len = 8;
    c.dropout = 0.0;
    c.dtype = dtype;
    c
}

fn tiny_trainer_config() -> ModelConfig {
    let mut c = ModelConfig::tiny(16);
    c.hidden_size = 16;
    c.intermediate_size = 24;
    c.num_layers = 1;
    c.num_heads = 2;
    c.num_kv_heads = 1;
    c.max_seq_len = 16;
    c
}

/// Reference manual training step used to verify the trainer accumulation fix
/// (mirrors `nyx_nn`'s P5 accumulation test).
fn manual_train_step(
    model: &CausalLM,
    opt: &mut AdamW,
    batch: &nyx_nn::data::Batch,
    max_norm: Option<f64>,
) -> Result<(f64, f64), String> {
    let params = opt.params.clone();
    opt.zero_grad();
    let logits = model
        .forward_tokens(&batch.input_ids)
        .map_err(|e| e.to_string())?;
    let b = batch.input_ids.shape()[0];
    let t = batch.input_ids.shape()[1];
    let v = logits.shape()[2];
    let flat = logits.reshape(&[b * t, v]).map_err(|e| e.to_string())?;
    let flat_targets = batch
        .targets
        .contiguous()
        .reshape(&[b * t])
        .map_err(|e| e.to_string())?;
    let loss = cross_entropy_loss(&flat, &flat_targets, None, "mean").map_err(|e| e.to_string())?;
    let value = loss.item_f64().map_err(|e| e.to_string())?;
    loss.backward().map_err(|e| e.to_string())?;
    let mut norm_sq = 0.0f64;
    for p in &params {
        if let Some(g) = p.grad() {
            for x in g.contiguous().to_vec_f64() {
                norm_sq += x * x;
            }
        }
    }
    let norm = norm_sq.sqrt();
    if let Some(max) = max_norm {
        clip_grad_norm(&params, max).map_err(|e| e.to_string())?;
    }
    opt.step();
    Ok((value, norm))
}

fn state_dict_max_abs_diff(
    a: &[(String, Tensor)],
    b: &[(String, Tensor)],
    what: &str,
) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err(format!(
            "{}: state dict length {} vs {}",
            what,
            a.len(),
            b.len()
        ));
    }
    let mut max_diff = 0.0f64;
    for ((na, ta), (nb, tb)) in a.iter().zip(b.iter()) {
        if na != nb {
            return Err(format!("{}: tensor name {} vs {}", what, na, nb));
        }
        if ta.shape() != tb.shape() {
            return Err(format!("{}: shape mismatch for {}", what, na));
        }
        for (x, y) in ta.to_vec_f64().iter().zip(tb.to_vec_f64().iter()) {
            let d = (x - y).abs();
            if d.is_nan() {
                return Err(format!("{}: NaN in {}", what, na));
            }
            if d > max_diff {
                max_diff = d;
            }
        }
    }
    Ok(max_diff)
}

fn dir_size_bytes(dir: &std::path::Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    total += meta.len();
                }
            }
        }
    }
    total
}

pub fn run_train() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();
    let e = |err: nyx_nn::NnError| err.to_string();
    let batch = 128usize;

    // 1. Full MLP training step (zero_grad + forward + CE loss + backward + AdamW).
    {
        let mlp = Mlp::new()?;
        let param_count: usize = mlp.parameters().iter().map(|p| p.numel()).sum();
        let mut opt = AdamW::new(mlp.parameters(), 1e-3).map_err(e)?;
        let x = Var::new(det_tensor(&[batch, 512], 110, 0.5, DType::F32)?, false);
        let target = target_labels(batch, 10);
        let warmup = 3usize;
        let reps = 30usize;
        let mut step = || -> Result<f64, String> {
            opt.zero_grad();
            let logits = mlp.forward(&x)?;
            let loss = cross_entropy_loss(&logits, &target, None, "mean").map_err(e)?;
            let value = loss.item_f64().map_err(|err| err.to_string())?;
            loss.backward().map_err(|err| err.to_string())?;
            opt.step();
            Ok(value)
        };
        for _ in 0..warmup {
            let _ = step()?;
        }
        let mut raw = Vec::with_capacity(reps);
        let mut losses = Vec::with_capacity(reps);
        let mut phase_forward = Vec::with_capacity(reps);
        let mut phase_backward = Vec::with_capacity(reps);
        let mut phase_optimizer = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            opt.zero_grad();
            let tf = Instant::now();
            let logits = mlp.forward(&x)?;
            let loss = cross_entropy_loss(&logits, &target, None, "mean").map_err(e)?;
            let value = loss.item_f64().map_err(|err| err.to_string())?;
            phase_forward.push(tf.elapsed().as_secs_f64() * 1000.0);
            let tb = Instant::now();
            loss.backward().map_err(|err| err.to_string())?;
            phase_backward.push(tb.elapsed().as_secs_f64() * 1000.0);
            let to = Instant::now();
            opt.step();
            phase_optimizer.push(to.elapsed().as_secs_f64() * 1000.0);
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
            losses.push(value);
        }
        let loss0 = losses[0];
        let loss1 = *losses.last().unwrap();
        if !(loss1 < loss0) {
            return Err(format!(
                "mlp training step did not reduce loss: {} -> {}",
                loss0, loss1
            ));
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let mut extra = vec![
            timing_extra,
            ("parameters".to_string(), Json::int(param_count as i64)),
            (
                "loss_first_measured".to_string(),
                Json::float(round6(loss0)),
            ),
            ("loss_last_measured".to_string(), Json::float(round6(loss1))),
            ("loss_decreased".to_string(), Json::Bool(loss1 < loss0)),
            (
                "working_set_bytes_estimate".to_string(),
                Json::int(
                    ((batch * 512 + 512 * 512 + 512 + 512 * 10 + 10 + batch * 10) * 4) as i64,
                ),
            ),
        ];
        push_phase_extras(
            &mut extra,
            &[
                ("forward_loss", phase_forward),
                ("backward", phase_backward),
                ("optimizer", phase_optimizer),
            ],
            batch as f64 * rate,
        );
        let row = BenchRow {
            name: "mlp.train_step.b128_512_512_10_adamw_f32".to_string(),
            category: "ml_train".to_string(),
            shape: "batch=128, Linear(512->512)+ReLU+Linear(512->10), cross-entropy mean, AdamW(lr=1e-3, wd=0.01)".to_string(),
            dtype: "float32 parameters/activations, int64 targets".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "training steps/s".to_string(),
            flops_per_iter: Some(3.0 * mlp_flops()),
            fingerprint: None,
            extra,
            notes: "full training step: optimizer.zero_grad, forward, cross_entropy_loss(mean), backward, AdamW.step; flops = 3x forward matmul FLOPs; loss decrease verified; supplementary phase_* timings and samples_per_sec reported".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} steps/s  loss {:.4} -> {:.4}",
            row.name, row.per_iter_ms, row.rate, loss0, loss1
        );
        rows.push(row);
    }

    // 2. MLP forward + loss + backward only (no optimizer update).
    {
        let mlp = Mlp::new()?;
        let opt_flags = mlp.parameters();
        let x = Var::new(det_tensor(&[batch, 512], 110, 0.5, DType::F32)?, false);
        let target = target_labels(batch, 10);
        let warmup = 3usize;
        let reps = 30usize;
        let step = || -> Result<f64, String> {
            for p in &opt_flags {
                p.zero_grad();
            }
            let logits = mlp.forward(&x)?;
            let loss = cross_entropy_loss(&logits, &target, None, "mean").map_err(e)?;
            let value = loss.item_f64().map_err(|err| err.to_string())?;
            loss.backward().map_err(|err| err.to_string())?;
            Ok(value)
        };
        for _ in 0..warmup {
            let _ = step()?;
        }
        let mut raw = Vec::with_capacity(reps);
        let mut loss_value = 0.0;
        let mut phase_forward = Vec::with_capacity(reps);
        let mut phase_backward = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            for p in &opt_flags {
                p.zero_grad();
            }
            let tf = Instant::now();
            let logits = mlp.forward(&x)?;
            let loss = cross_entropy_loss(&logits, &target, None, "mean").map_err(e)?;
            loss_value = loss.item_f64().map_err(|err| err.to_string())?;
            phase_forward.push(tf.elapsed().as_secs_f64() * 1000.0);
            let tb = Instant::now();
            loss.backward().map_err(|err| err.to_string())?;
            phase_backward.push(tb.elapsed().as_secs_f64() * 1000.0);
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let mut extra = vec![
            timing_extra,
            ("loss_value".to_string(), Json::float(round6(loss_value))),
            (
                "working_set_bytes_estimate".to_string(),
                Json::int(
                    ((batch * 512 + 512 * 512 + 512 + 512 * 10 + 10 + batch * 10) * 4) as i64,
                ),
            ),
        ];
        push_phase_extras(
            &mut extra,
            &[
                ("forward_loss", phase_forward),
                ("backward", phase_backward),
            ],
            batch as f64 * rate,
        );
        let row = BenchRow {
            name: "mlp.forward_backward.b128_512_512_10_f32".to_string(),
            category: "ml_train".to_string(),
            shape: "batch=128, Linear(512->512)+ReLU+Linear(512->10), cross-entropy mean, backward only".to_string(),
            dtype: "float32 parameters/activations, int64 targets".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "forward+backward steps/s".to_string(),
            flops_per_iter: Some(3.0 * mlp_flops()),
            fingerprint: None,
            extra,
            notes: "zero_grad, forward, cross_entropy_loss(mean), backward (no optimizer step); flops = 3x forward matmul FLOPs; supplementary phase_* timings and samples_per_sec reported".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} steps/s  loss={:.4}",
            row.name, row.per_iter_ms, row.rate, loss_value
        );
        rows.push(row);
    }

    // 3. AdamW optimizer step only.
    {
        let mlp = Mlp::new()?;
        let params = mlp.parameters();
        let param_count: usize = params.iter().map(|p| p.numel()).sum();
        let mut opt = AdamW::new(params.clone(), 1e-3).map_err(e)?;
        // Populate gradients once so the timed step has real gradient tensors.
        {
            let x = Var::new(det_tensor(&[batch, 512], 110, 0.5, DType::F32)?, false);
            let target = target_labels(batch, 10);
            let logits = mlp.forward(&x)?;
            let loss = cross_entropy_loss(&logits, &target, None, "mean").map_err(e)?;
            loss.backward().map_err(|err| err.to_string())?;
        }
        let warmup = 3usize;
        let reps = 30usize;
        for _ in 0..warmup {
            opt.step();
        }
        let mut raw = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            opt.step();
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        for p in &params {
            let finite = p.data().to_vec_f32().iter().all(|v| v.is_finite());
            if !finite {
                return Err("non-finite parameter after repeated AdamW steps".to_string());
            }
            p.zero_grad();
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let row = BenchRow {
            name: "mlp.optimizer_step.adamw_512x512_f32".to_string(),
            category: "ml_train".to_string(),
            shape: "267,786 parameters (512x512 + 512 + 512x10 + 10), AdamW(lr=1e-3, wd=0.01), pre-populated gradients".to_string(),
            dtype: "float32".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "optimizer steps/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(param_count as i64)),
                (
                    "working_set_bytes_estimate".to_string(),
                    Json::int(((512 * 512 + 512 + 512 * 10 + 10) as f64 * 4.0 * 4.0) as i64),
                ),
            ],
            notes: "AdamW.step only (parameter update with m/v moments; gradient tensors pre-populated and constant)".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} steps/s",
            row.name, row.per_iter_ms, row.rate
        );
        rows.push(row);
    }

    // 4. Small CausalLM training step (forward + cross-entropy + backward + AdamW).
    {
        let cfg = model_config();
        let model = CausalLM::new(cfg.clone(), 7).map_err(e)?;
        let param_count = model.num_parameters();
        let mut opt = AdamW::new(nyx_nn::optim::trainable(&model.parameters()), 1e-3).map_err(e)?;
        let mut token_data = Vec::with_capacity(32);
        for t in 0..32usize {
            token_data.push(((t * 17 + 5) % cfg.vocab_size) as i64);
        }
        let tokens = Tensor::from_slice_i64(&[1, 32], &token_data).expect("tokens");
        let target = target_labels(32, cfg.vocab_size);
        let warmup = 2usize;
        let reps = 30usize;
        let mut step = || -> Result<f64, String> {
            opt.zero_grad();
            let logits = model.forward_tokens(&tokens).map_err(e)?;
            let flat = logits
                .reshape(&[32, cfg.vocab_size])
                .map_err(|err| err.to_string())?;
            let loss = cross_entropy_loss(&flat, &target, None, "mean").map_err(e)?;
            let value = loss.item_f64().map_err(|err| err.to_string())?;
            loss.backward().map_err(|err| err.to_string())?;
            opt.step();
            Ok(value)
        };
        for _ in 0..warmup {
            let _ = step()?;
        }
        let mut raw = Vec::with_capacity(reps);
        let mut losses = Vec::with_capacity(reps);
        let mut phase_forward = Vec::with_capacity(reps);
        let mut phase_backward = Vec::with_capacity(reps);
        let mut phase_optimizer = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            opt.zero_grad();
            let tf = Instant::now();
            let logits = model.forward_tokens(&tokens).map_err(e)?;
            let flat = logits
                .reshape(&[32, cfg.vocab_size])
                .map_err(|err| err.to_string())?;
            let loss = cross_entropy_loss(&flat, &target, None, "mean").map_err(e)?;
            let value = loss.item_f64().map_err(|err| err.to_string())?;
            phase_forward.push(tf.elapsed().as_secs_f64() * 1000.0);
            let tb = Instant::now();
            loss.backward().map_err(|err| err.to_string())?;
            phase_backward.push(tb.elapsed().as_secs_f64() * 1000.0);
            let to = Instant::now();
            opt.step();
            phase_optimizer.push(to.elapsed().as_secs_f64() * 1000.0);
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
            losses.push(value);
        }
        let loss0 = losses[0];
        let loss1 = *losses.last().unwrap();
        if !(loss1 < loss0) {
            return Err(format!(
                "causal LM training step did not reduce loss: {} -> {}",
                loss0, loss1
            ));
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let mut extra = vec![
            timing_extra,
            ("parameters".to_string(), Json::int(param_count as i64)),
            (
                "loss_first_measured".to_string(),
                Json::float(round6(loss0)),
            ),
            ("loss_last_measured".to_string(), Json::float(round6(loss1))),
            ("loss_decreased".to_string(), Json::Bool(loss1 < loss0)),
        ];
        push_phase_extras(
            &mut extra,
            &[
                ("forward_loss", phase_forward),
                ("backward", phase_backward),
                ("optimizer", phase_optimizer),
            ],
            1.0 * rate,
        );
        let row = BenchRow {
            name: "causal_lm.train_step.b1x32_f32".to_string(),
            category: "ml_train".to_string(),
            shape: "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256; forward + CE loss + backward + AdamW(lr=1e-3)".to_string(),
            dtype: "float32 weights/activations/gradients, int64 tokens".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "training steps/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra,
            notes: "full CausalLM training step (optimizer.zero_grad, forward_tokens with grad, cross_entropy_loss(mean), backward, AdamW.step); loss decrease verified; supplementary phase_* timings and samples_per_sec reported".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} steps/s  loss {:.4} -> {:.4}",
            row.name, row.per_iter_ms, row.rate, loss0, loss1
        );
        rows.push(row);
    }

    // 5. Finite-difference gradient verification (P5 gradcheck API) of a
    //    float64 2-layer MLP: input, weights and biases, every element checked.
    {
        let fc1 = Linear::new(8, 12, true, DType::F64, 101).map_err(e)?;
        let fc2 = Linear::new(12, 4, true, DType::F64, 102).map_err(e)?;
        let x_data = det_scaled_tensor(&[4, 8], 211, 0.5, 0.0, DType::F64)?;
        let target = Var::new(
            det_scaled_tensor(&[4, 4], 212, 0.3, 0.0, DType::F64)?,
            false,
        );
        let x = Var::new(x_data, true);
        let inputs = vec![
            x.clone(),
            fc1.weight.clone(),
            fc1.bias.clone().unwrap(),
            fc2.weight.clone(),
            fc2.bias.clone().unwrap(),
        ];
        let total_elements: usize = inputs.iter().map(|v| v.numel()).sum();
        let build = |v: &[Var]| -> nyx_autograd::VResult<Var> {
            let h = fc1.forward(&v[0]).map_err(aerr)?;
            let h = A::gelu(&h, false)?;
            let out = fc2.forward(&h).map_err(aerr)?;
            let diff = out.sub(&target)?;
            let sq = diff.mul(&diff)?;
            A::mean_all(&sq)
        };
        let gcfg = GradCheckConfig::f64_default();
        let run = || -> Result<GradCheckReport, String> {
            let r = gradcheck(build, &inputs, &gcfg).map_err(|err| err.to_string())?;
            if !r.passed {
                return Err(format!("MLP gradcheck failed: {}", r.summary()));
            }
            Ok(r)
        };
        let warmup = 1usize;
        let reps = 30usize;
        for _ in 0..warmup {
            let _ = run()?;
        }
        let mut raw = Vec::with_capacity(reps);
        let mut last: Option<GradCheckReport> = None;
        for _ in 0..reps {
            let t = Instant::now();
            let r = run()?;
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
            last = Some(r);
        }
        let r = last.ok_or_else(|| "gradcheck produced no report".to_string())?;
        if r.checked_elements != total_elements || r.failed_elements != 0 {
            return Err(format!(
                "MLP gradcheck covered {}/{} elements with {} failures",
                r.checked_elements, total_elements, r.failed_elements
            ));
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let row = BenchRow {
            name: "gradcheck.mlp.b4x8_8_12_4_f64".to_string(),
            category: "ml_train".to_string(),
            shape: "x[4,8] f64 -> Linear(8->12)+GELU+Linear(12->4) -> MSE(mean) vs [4,4]; checks x, W1, b1, W2, b2 (192 elements)".to_string(),
            dtype: "float64 inputs/parameters/target, central differences (eps=1e-6, atol=1e-5, rtol=1e-4)".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "gradcheck passes/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                (
                    "gradcheck_checked_elements".to_string(),
                    Json::int(r.checked_elements as i64),
                ),
                (
                    "gradcheck_total_elements".to_string(),
                    Json::int(r.total_elements as i64),
                ),
                (
                    "gradcheck_failed_elements".to_string(),
                    Json::int(r.failed_elements as i64),
                ),
                (
                    "gradcheck_max_abs_error".to_string(),
                    Json::float(r.max_abs_error),
                ),
                (
                    "gradcheck_max_rel_error".to_string(),
                    Json::float(r.max_rel_error),
                ),
                ("gradcheck_eps".to_string(), Json::float(r.config.eps)),
                ("gradcheck_atol".to_string(), Json::float(r.config.atol)),
                ("gradcheck_rtol".to_string(), Json::float(r.config.rtol)),
                ("self_verified".to_string(), Json::Bool(r.passed)),
            ],
            notes: "finite-difference gradient verification through the public nyx_autograd::gradcheck API: analytic reverse-mode gradients vs central differences under no_grad, element-wise criterion |a-n| <= atol + rtol*max(|a|,|n|), original inputs restored; every element checked".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} passes/s  max_abs={:.3e} checked={}/{}",
            row.name,
            row.per_iter_ms,
            row.rate,
            r.max_abs_error,
            r.checked_elements,
            r.total_elements
        );
        rows.push(row);
    }

    // 6. Finite-difference gradient verification through a float64 CausalLM
    //    (embedding, RoPE GQA attention, SwiGLU MLP, RMSNorm, tied LM head,
    //    cross-entropy), sampled elements per chosen parameter tensor.
    {
        let model = CausalLM::new(grad_bench_model_config(DType::F64), 23).map_err(e)?;
        let params = model.parameters();
        let pick = |suffix: &str| -> Result<Var, String> {
            params
                .iter()
                .find(|p| p.name == suffix || p.name.ends_with(suffix))
                .map(|p| p.var.clone())
                .ok_or_else(|| format!("parameter ending with '{}' not found", suffix))
        };
        let chosen = vec![
            pick("token_emb.weight")?,
            pick("blocks.0.attn.q_proj.weight")?,
            pick("blocks.0.mlp.gate.weight")?,
            pick("norm_f.weight")?,
        ];
        let total_elements: usize = chosen.iter().map(|v| v.numel()).sum();
        let tokens = Tensor::from_slice_i64(&[1, 5], &[1, 3, 5, 7, 9]).expect("tokens");
        let targets = Tensor::from_slice_i64(&[5], &[3, 5, 7, 9, 11]).expect("targets");
        let build = |_: &[Var]| -> nyx_autograd::VResult<Var> {
            let logits = model.forward_tokens(&tokens).map_err(aerr)?;
            let v = logits.shape()[2];
            let flat = logits.reshape(&[5, v])?;
            losses::cross_entropy_loss(&flat, &targets, None, "mean").map_err(aerr)
        };
        let gcfg = GradCheckConfig {
            max_elements_per_input: Some(2),
            ..GradCheckConfig::f64_default()
        };
        let expected_checked = chosen.len() * 2;
        let run = || -> Result<GradCheckReport, String> {
            let r = gradcheck(build, &chosen, &gcfg).map_err(|err| err.to_string())?;
            if !r.passed {
                return Err(format!("CausalLM gradcheck failed: {}", r.summary()));
            }
            Ok(r)
        };
        let warmup = 1usize;
        let reps = 30usize;
        for _ in 0..warmup {
            let _ = run()?;
        }
        let mut raw = Vec::with_capacity(reps);
        let mut last: Option<GradCheckReport> = None;
        for _ in 0..reps {
            let t = Instant::now();
            let r = run()?;
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
            last = Some(r);
        }
        let r = last.ok_or_else(|| "gradcheck produced no report".to_string())?;
        if r.checked_elements != expected_checked || r.failed_elements != 0 {
            return Err(format!(
                "CausalLM gradcheck covered {}/{} sampled elements with {} failures",
                r.checked_elements, expected_checked, r.failed_elements
            ));
        }
        if r.total_elements != total_elements {
            return Err(format!(
                "CausalLM gradcheck reported {} total elements, expected {}",
                r.total_elements, total_elements
            ));
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let row = BenchRow {
            name: "gradcheck.causal_lm.b1x5_f64_sampled".to_string(),
            category: "ml_train".to_string(),
            shape: "CausalLM vocab=32 D=16 layers=1 heads=2 kv=1 FF=32 (SwiGLU+RoPE+RMSNorm+tied), B=1 S=5; 4 parameter tensors x 2 sampled elements = 8 checked".to_string(),
            dtype: "float64 parameters/activations, int64 tokens, central differences (eps=1e-6, atol=1e-5, rtol=1e-4)".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "sampled gradcheck passes/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                (
                    "gradcheck_checked_elements".to_string(),
                    Json::int(r.checked_elements as i64),
                ),
                (
                    "gradcheck_total_elements".to_string(),
                    Json::int(r.total_elements as i64),
                ),
                (
                    "gradcheck_failed_elements".to_string(),
                    Json::int(r.failed_elements as i64),
                ),
                (
                    "gradcheck_max_abs_error".to_string(),
                    Json::float(r.max_abs_error),
                ),
                (
                    "gradcheck_max_rel_error".to_string(),
                    Json::float(r.max_rel_error),
                ),
                ("gradcheck_eps".to_string(), Json::float(r.config.eps)),
                ("gradcheck_atol".to_string(), Json::float(r.config.atol)),
                ("gradcheck_rtol".to_string(), Json::float(r.config.rtol)),
                (
                    "gradcheck_max_elements_per_input".to_string(),
                    Json::int(2),
                ),
                ("self_verified".to_string(), Json::Bool(r.passed)),
            ],
            notes: "finite-difference verification of a full CausalLM graph in float64 via nyx_autograd::gradcheck with deterministic sampling (2 evenly spread elements per chosen parameter tensor: token_emb.weight, blocks.0.attn.q_proj.weight, blocks.0.mlp.gate.weight, norm_f.weight); every checked element passes the explicit f64 tolerance".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} passes/s  max_abs={:.3e} checked={}/{}",
            row.name,
            row.per_iter_ms,
            row.rate,
            r.max_abs_error,
            r.checked_elements,
            r.total_elements
        );
        rows.push(row);
    }

    // 7. LoRA training step: adapters only are trainable, base weights frozen.
    {
        let cfg = model_config();
        let mut model = CausalLM::new(cfg.clone(), 7).map_err(e)?;
        let lora_modules = model.apply_lora(8, 16.0, 11).map_err(e)?;
        let all_params = model.parameters();
        let total_params: usize = all_params.iter().map(|p| p.numel()).sum();
        let trainable_params = trainable(&all_params);
        let lora_params: usize = trainable_params.iter().map(|p| p.numel()).sum();
        let lr = 3e-3;
        let mut opt = AdamW::new(trainable_params, lr).map_err(e)?;
        let mut token_data = Vec::with_capacity(32);
        for t in 0..32usize {
            token_data.push(((t * 17 + 5) % cfg.vocab_size) as i64);
        }
        let tokens = Tensor::from_slice_i64(&[1, 32], &token_data).expect("tokens");
        let target = target_labels(32, cfg.vocab_size);
        let warmup = 2usize;
        let reps = 30usize;
        let mut step = || -> Result<f64, String> {
            opt.zero_grad();
            let logits = model.forward_tokens(&tokens).map_err(e)?;
            let flat = logits
                .reshape(&[32, cfg.vocab_size])
                .map_err(|err| err.to_string())?;
            let loss = cross_entropy_loss(&flat, &target, None, "mean").map_err(e)?;
            let value = loss.item_f64().map_err(|err| err.to_string())?;
            loss.backward().map_err(|err| err.to_string())?;
            opt.step();
            Ok(value)
        };
        for _ in 0..warmup {
            let _ = step()?;
        }
        let mut raw = Vec::with_capacity(reps);
        let mut losses = Vec::with_capacity(reps);
        let mut phase_forward = Vec::with_capacity(reps);
        let mut phase_backward = Vec::with_capacity(reps);
        let mut phase_optimizer = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            opt.zero_grad();
            let tf = Instant::now();
            let logits = model.forward_tokens(&tokens).map_err(e)?;
            let flat = logits
                .reshape(&[32, cfg.vocab_size])
                .map_err(|err| err.to_string())?;
            let loss = cross_entropy_loss(&flat, &target, None, "mean").map_err(e)?;
            let value = loss.item_f64().map_err(|err| err.to_string())?;
            phase_forward.push(tf.elapsed().as_secs_f64() * 1000.0);
            let tb = Instant::now();
            loss.backward().map_err(|err| err.to_string())?;
            phase_backward.push(tb.elapsed().as_secs_f64() * 1000.0);
            let to = Instant::now();
            opt.step();
            phase_optimizer.push(to.elapsed().as_secs_f64() * 1000.0);
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
            losses.push(value);
        }
        let loss0 = losses[0];
        let loss1 = *losses.last().unwrap();
        if !(loss1 < loss0) {
            return Err(format!(
                "LoRA training step did not reduce loss: {} -> {}",
                loss0, loss1
            ));
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let mut extra = vec![
            timing_extra,
            ("parameters".to_string(), Json::int(total_params as i64)),
            ("lora_parameters".to_string(), Json::int(lora_params as i64)),
            ("lora_modules".to_string(), Json::int(lora_modules as i64)),
            ("lora_rank".to_string(), Json::int(8)),
            (
                "loss_first_measured".to_string(),
                Json::float(round6(loss0)),
            ),
            ("loss_last_measured".to_string(), Json::float(round6(loss1))),
            ("loss_decreased".to_string(), Json::Bool(loss1 < loss0)),
        ];
        push_phase_extras(
            &mut extra,
            &[
                ("forward_loss", phase_forward),
                ("backward", phase_backward),
                ("optimizer", phase_optimizer),
            ],
            1.0 * rate,
        );
        let row = BenchRow {
            name: "causal_lm.lora_train_step.b1x32_f32".to_string(),
            category: "ml_train".to_string(),
            shape: "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256; LoRA rank=8 alpha=16 on 12 linear projections (4 attention + 2 MLP per layer x 2 layers); forward + CE loss + backward + AdamW(lr=3e-3) on adapters only".to_string(),
            dtype: "float32 base weights (frozen) and LoRA adapters (trainable), int64 tokens".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "training steps/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra,
            notes: "full CausalLM LoRA training step (CausalLM::apply_lora(rank=8, alpha=16), optimizer over trainable adapter parameters only, forward_tokens with grad, cross_entropy_loss(mean), backward, AdamW.step); loss decrease verified; supplementary phase_* timings and samples_per_sec reported".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} steps/s  loss {:.4} -> {:.4}  lora_params={}",
            row.name, row.per_iter_ms, row.rate, loss0, loss1, lora_params
        );
        rows.push(row);
    }

    // 8. Trainer gradient accumulation with a partial final group (P5 fix):
    //    4 micro-batches with accum=3 => groups of 3 and 1; both steps are
    //    scaled by their actual group length.  Result is verified against a
    //    manual full-batch-mean reference.
    {
        let tokens: Vec<u32> = (0..36).map(|i| ((i % 7) + 1) as u32).collect();
        let dataset = CausalLmDataset::new(tokens, 8).map_err(e)?;
        let loader = DataLoader::new(dataset.clone(), 7, false, 0).map_err(e)?;
        if loader.num_batches() != 4 {
            return Err(format!(
                "grad accum row expected 4 micro-batches, got {}",
                loader.num_batches()
            ));
        }
        let tcfg = TrainConfig {
            base_lr: 0.01,
            weight_decay: 0.0,
            max_grad_norm: Some(100.0),
            grad_accum_steps: 3,
            schedule: LrSchedule::Constant,
            total_steps: 0,
            log_every: 0,
            checkpoint_every_steps: 0,
        };
        let params_count = CausalLM::new(tiny_trainer_config(), 4242)
            .map_err(e)?
            .num_parameters();
        let warmup = 1usize;
        let reps = 30usize;
        let mut raw = Vec::with_capacity(reps);
        let mut last: Option<(Trainer, nyx_nn::train::TrainSummary)> = None;
        for i in 0..(warmup + reps) {
            let model = CausalLM::new(tiny_trainer_config(), 4242).map_err(e)?;
            let mut trainer = Trainer::new(model, tcfg.clone()).map_err(e)?;
            let t = Instant::now();
            let summary = trainer
                .train(&loader, None, 1, None, None, |_| {})
                .map_err(e)?;
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if i >= warmup {
                raw.push(dt);
            }
            last = Some((trainer, summary));
        }
        let (trainer, summary) = last.ok_or_else(|| "no trainer result".to_string())?;
        // Reference: one step over the first 21 windows (3 micro-batches),
        // one step over the final 7 windows (1 micro-batch), both full means.
        let order = loader.order(0);
        let first = collate_windows(&dataset.tokens, 8, &order[..21]).map_err(e)?;
        let second = collate_windows(&dataset.tokens, 8, &order[21..28]).map_err(e)?;
        let reference = CausalLM::new(tiny_trainer_config(), 4242).map_err(e)?;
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
        .map_err(e)?;
        let (loss1, _) = manual_train_step(&reference, &mut opt, &first, Some(100.0))?;
        let (loss2, norm2) = manual_train_step(&reference, &mut opt, &second, Some(100.0))?;
        let ref_mean_loss = (loss1 * 21.0 + loss2 * 7.0) / 28.0;
        let weight_diff = state_dict_max_abs_diff(
            &trainer.model.state_dict(),
            &reference.state_dict(),
            "gradient accumulation weights",
        )?;
        let loss_diff = (summary.history[0].train_loss - ref_mean_loss).abs();
        let norm_diff = (summary.history[0].grad_norm - norm2).abs();
        if summary.optimizer_steps != 2 {
            return Err(format!(
                "grad accum row expected 2 optimizer steps, got {}",
                summary.optimizer_steps
            ));
        }
        if !(weight_diff <= 2e-4 && loss_diff <= 1e-4 && norm_diff <= 2e-3) {
            return Err(format!(
                "trainer accumulation mismatch vs full-batch reference: weights={:.3e} loss={:.3e} grad_norm={:.3e}",
                weight_diff, loss_diff, norm_diff
            ));
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let row = BenchRow {
            name: "trainer.grad_accum.b7x8_accum3_f32".to_string(),
            category: "ml_train".to_string(),
            shape: "tiny CausalLM vocab=16 D=16 layers=1, 36 tokens, seq=8, batch=7 => 28 windows / 4 micro-batches, accum=3 => 2 optimizer steps (groups 3+1)".to_string(),
            dtype: "float32 parameters/activations, int64 tokens".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "trainer epochs/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(params_count as i64)),
                (
                    "micro_batches".to_string(),
                    Json::int(loader.num_batches() as i64),
                ),
                (
                    "optimizer_steps".to_string(),
                    Json::int(summary.optimizer_steps as i64),
                ),
                (
                    "training_loss".to_string(),
                    Json::float(round6(summary.history[0].train_loss)),
                ),
                (
                    "loss_abs_diff_vs_reference".to_string(),
                    Json::float(loss_diff),
                ),
                (
                    "grad_norm_abs_diff_vs_reference".to_string(),
                    Json::float(norm_diff),
                ),
                (
                    "max_abs_weight_diff_vs_reference".to_string(),
                    Json::float(weight_diff),
                ),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "one Trainer::train epoch with grad_accum_steps=3 over 4 micro-batches (the last group has 1 micro-batch and is scaled by 1/1, not 1/3); verified once after timing against a manual two-step reference (21-window batch mean + 7-window batch mean) for loss (<=1e-4), final grad norm (<=2e-3) and all weights (<=2e-4)".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} epochs/s  w_diff={:.2e}",
            row.name, row.per_iter_ms, row.rate, weight_diff
        );
        rows.push(row);
    }

    // 9. Trainer checkpoint save + load roundtrip on a dropout-enabled model:
    //    weights, optimizer state, step/epoch counters and dropout seed/counter
    //    state must round-trip exactly.
    {
        let mut cfg = model_config();
        cfg.dropout = 0.1;
        let tokens: Vec<u32> = (0..32)
            .map(|i| ((i * 17 + 5) % cfg.vocab_size) as u32)
            .collect();
        let dataset = CausalLmDataset::new(tokens, 8).map_err(e)?;
        let loader = DataLoader::new(dataset, 4, false, 0).map_err(e)?;
        let tcfg = TrainConfig {
            base_lr: 1e-3,
            weight_decay: 0.01,
            max_grad_norm: Some(1.0),
            grad_accum_steps: 2,
            schedule: LrSchedule::Constant,
            total_steps: 0,
            log_every: 0,
            checkpoint_every_steps: 0,
        };
        let model = CausalLM::new(cfg.clone(), 7).map_err(e)?;
        let mut trainer = Trainer::new(model, tcfg).map_err(e)?;
        let dir = std::env::temp_dir().join(format!("nyxo_ai_bench_ckpt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let setup_t = Instant::now();
        let setup_summary = trainer
            .train(&loader, None, 1, None, None, |_| {})
            .map_err(e)?;
        let setup_ms = setup_t.elapsed().as_secs_f64() * 1000.0;
        let saved_counters = trainer.model.dropout_counters();
        let saved_dropout = trainer.model.dropout_state();
        if !saved_counters.iter().any(|&c| c > 0) {
            return Err(format!(
                "checkpoint row: dropout counters did not advance: {:?}",
                saved_counters
            ));
        }
        let warmup = 1usize;
        let reps = 30usize;
        let mut raw = Vec::with_capacity(reps);
        let mut loaded_last: Option<Trainer> = None;
        for i in 0..(warmup + reps) {
            let t = Instant::now();
            trainer.save_checkpoint(&dir, None).map_err(e)?;
            let loaded = Trainer::load_checkpoint(&dir).map_err(e)?;
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if i >= warmup {
                raw.push(dt);
            }
            loaded_last = Some(loaded);
        }
        let loaded = loaded_last.ok_or_else(|| "no checkpoint load".to_string())?;
        let weight_diff = state_dict_max_abs_diff(
            &loaded.model.state_dict(),
            &trainer.model.state_dict(),
            "checkpoint weights",
        )?;
        let opt_diff = state_dict_max_abs_diff(
            &loaded.optimizer.state_dict(),
            &trainer.optimizer.state_dict(),
            "checkpoint optimizer",
        )?;
        let state_text =
            fs::read_to_string(dir.join("train_state.json")).map_err(|err| err.to_string())?;
        let dropout_restored = loaded.model.dropout_state() == saved_dropout
            && loaded.model.dropout_counters() == saved_counters
            && loaded.state.dropout_state.len() == saved_dropout.len()
            && loaded
                .state
                .dropout_state
                .iter()
                .zip(saved_dropout.iter())
                .all(|(s, p)| s.seed == p.0 && s.counter == p.1);
        let step_equal = loaded.optimizer.step_count() == trainer.optimizer.step_count();
        let epoch_equal = loaded.state.epoch == trainer.state.epoch
            && loaded.state.tokens_seen == trainer.state.tokens_seen;
        let dropout_field = state_text.contains("\"dropout_state\"");
        if !(weight_diff == 0.0
            && opt_diff == 0.0
            && dropout_restored
            && step_equal
            && epoch_equal
            && dropout_field)
        {
            return Err(format!(
                "checkpoint roundtrip mismatch: weights={:.3e} optimizer={:.3e} dropout_restored={} step_equal={} epoch_equal={} dropout_field={}",
                weight_diff, opt_diff, dropout_restored, step_equal, epoch_equal, dropout_field
            ));
        }
        let checkpoint_bytes = dir_size_bytes(&dir);
        let _ = fs::remove_dir_all(&dir);
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
        let row = BenchRow {
            name: "trainer.checkpoint_roundtrip.b1x8_f32".to_string(),
            category: "ml_train".to_string(),
            shape: "CausalLM vocab=512 D=128 layers=2 heads=4 kv=2 FF=256 dropout=0.1, 295,552 params; save model+optimizer+train_state JSON then load + validate; 32 training tokens, seq=8, batch=4, 6 micro-batches / 3 optimizer steps (accum=2) in untimed setup".to_string(),
            dtype: "float32 weights/optimizer moments, JSON trainer state, Safetensors files".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate,
            rate_unit: "save+load roundtrips/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                (
                    "checkpoint_weights_max_abs_diff".to_string(),
                    Json::float(weight_diff),
                ),
                (
                    "checkpoint_optimizer_max_abs_diff".to_string(),
                    Json::float(opt_diff),
                ),
                (
                    "dropout_state_restored".to_string(),
                    Json::Bool(dropout_restored),
                ),
                (
                    "dropout_sites".to_string(),
                    Json::int(saved_dropout.len() as i64),
                ),
                (
                    "checkpoint_bytes".to_string(),
                    Json::int(checkpoint_bytes as i64),
                ),
                (
                    "optimizer_steps".to_string(),
                    Json::int(trainer.optimizer.step_count() as i64),
                ),
                (
                    "setup_ms".to_string(),
                    Json::float(round6(setup_ms)),
                ),
                (
                    "setup_optimizer_steps".to_string(),
                    Json::int(setup_summary.optimizer_steps as i64),
                ),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "timed per rep: Trainer::save_checkpoint (model.safetensors, optimizer.safetensors, train_config.json, train_state.json with dropout_state seed/counter pairs) + Trainer::load_checkpoint; verified after timing: weights and optimizer tensors identical (max abs diff 0.0), dropout seeds/counters restored, optimizer step and epoch/tokens counters equal".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} roundtrips/s  bytes={} dropout_restored={}",
            row.name, row.per_iter_ms, row.rate, checkpoint_bytes, dropout_restored
        );
        rows.push(row);
    }

    Ok(rows)
}
