//! ML training-step benchmarks (domain B): forward, loss, backward and
//! optimizer steps using `nyx_autograd` + `nyx_nn`.  These rows are NYXO-only
//! on this host because no comparable Python deep-learning framework is
//! installed (PyTorch is not available for this Python/CPU combination).

use std::time::Instant;

use nyx_autograd::Var;
use nyx_json::Json;
use nyx_nn::layers::{Linear, Module};
use nyx_nn::losses::cross_entropy_loss;
use nyx_nn::optim::{AdamW, Optimizer};
use nyx_nn::transformer::{CausalLM, ModelConfig};
use nyx_tensor::{DType, Tensor};

use crate::common::*;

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
        for _ in 0..reps {
            let t = Instant::now();
            let value = step()?;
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
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(param_count as i64)),
                ("loss_first_measured".to_string(), Json::float(round6(loss0))),
                ("loss_last_measured".to_string(), Json::float(round6(loss1))),
                ("loss_decreased".to_string(), Json::Bool(loss1 < loss0)),
                (
                    "working_set_bytes_estimate".to_string(),
                    Json::int(((batch * 512 + 512 * 512 + 512 + 512 * 10 + 10 + batch * 10) * 4) as i64),
                ),
            ],
            notes: "full training step: optimizer.zero_grad, forward, cross_entropy_loss(mean), backward, AdamW.step; flops = 3x forward matmul FLOPs; loss decrease verified".to_string(),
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
        for _ in 0..reps {
            let t = Instant::now();
            loss_value = step()?;
            raw.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let timing = Timing::from_raw(raw);
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let rate = 1000.0 / per_iter_ms;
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
            extra: vec![
                timing_extra,
                ("loss_value".to_string(), Json::float(round6(loss_value))),
                (
                    "working_set_bytes_estimate".to_string(),
                    Json::int(((batch * 512 + 512 * 512 + 512 + 512 * 10 + 10 + batch * 10) * 4) as i64),
                ),
            ],
            notes: "zero_grad, forward, cross_entropy_loss(mean), backward (no optimizer step); flops = 3x forward matmul FLOPs".to_string(),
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
        for _ in 0..reps {
            let t = Instant::now();
            let value = step()?;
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
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(param_count as i64)),
                ("loss_first_measured".to_string(), Json::float(round6(loss0))),
                ("loss_last_measured".to_string(), Json::float(round6(loss1))),
                ("loss_decreased".to_string(), Json::Bool(loss1 < loss0)),
            ],
            notes: "full CausalLM training step (optimizer.zero_grad, forward_tokens with grad, cross_entropy_loss(mean), backward, AdamW.step); loss decrease verified".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} steps/s  loss {:.4} -> {:.4}",
            row.name, row.per_iter_ms, row.rate, loss0, loss1
        );
        rows.push(row);
    }

    Ok(rows)
}
