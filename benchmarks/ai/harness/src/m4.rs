//! Mission 4 AI capability benchmarks: integrated `nyx_nn` training layers
//! (BatchNorm1d, label-smoothed cross-entropy, MHA/GQA, pre-norm transformer
//! block, LoRA Linear) plus the native `nyx_media` AVI encoder.
//!
//! All matched rows are compared against independent manual NumPy references
//! in `benchmarks/ai/python_baseline_m4.py` (the strongest executable
//! equivalent on this host; PyTorch/PEFT/OpenCV are not installed offline).
//! Every matched row uses deterministic inputs/weights shared bit-for-bit with
//! the Python reference.  Training-step rows follow Protocol 3.0 precedent:
//! loss-first/loss-last extras with an inequality self-check rather than an
//! output fingerprint.

use std::time::Instant;

use nyx_autograd::ops as A;
use nyx_autograd::Var;
use nyx_json::Json;
use nyx_media::Video;
use nyx_nn::layers::{BatchNorm1d, Linear, Module, NormLayer};
use nyx_nn::losses::cross_entropy_loss_smoothed;
use nyx_nn::optim::{AdamW, Optimizer, Sgd};
use nyx_nn::transformer::{Mlp, ModelConfig, MultiHeadAttention, TransformerBlock};
use nyx_tensor::{DType, Tensor};

use crate::common::*;

fn e<D: std::fmt::Display>(err: D) -> String {
    err.to_string()
}

fn fp_bytes(data: &[u8]) -> Fingerprint {
    let mut first = 0.0f64;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for (i, &b) in data.iter().enumerate() {
        let v = b as f64;
        if i == 0 {
            first = v;
        }
        sum += v;
        abs_sum += v.abs();
    }
    Fingerprint {
        numel: data.len(),
        first,
        sum,
        abs_sum,
    }
}

// Row-wise decorrelated deterministic inputs.
//
// common::det_f32 has period 2048 along its flat index, which is fine for the
// Protocol 2.5/3.0 rows but would make every 8th row of a [256, 256] matrix
// identical (collapsing all attention heads) and every 8th token of a
// [2, 64, 256] activation identical.  Protocol 4.0 therefore seeds each row
// independently with seed + row * 7919 (the 1000th prime); both this harness
// and python_baseline_m4.py implement the identical row-wise schedule.
const ROW_SEED_STEP: u64 = 7919;

fn det_m4_scaled(
    shape: &[usize],
    seed: u64,
    scale: f32,
    add: f32,
    dtype: DType,
) -> Result<Tensor, String> {
    let last = *shape.last().ok_or("empty shape")?;
    let rows: usize = shape[..shape.len() - 1].iter().product::<usize>().max(1);
    let mut data = Vec::with_capacity(rows * last);
    for r in 0..rows {
        let row_seed = seed.wrapping_add((r as u64).wrapping_mul(ROW_SEED_STEP));
        for v in det_f32(row_seed, last, scale) {
            data.push(v + add);
        }
    }
    if dtype == DType::F32 {
        Tensor::from_slice_f32(shape, &data).map_err(|e| e.to_string())
    } else {
        let data64: Vec<f64> = data.into_iter().map(|x| x as f64).collect();
        Tensor::from_slice_with_dtype(shape, &data64, dtype).map_err(|e| e.to_string())
    }
}

fn det_m4(shape: &[usize], seed: u64, scale: f32, dtype: DType) -> Result<Tensor, String> {
    det_m4_scaled(shape, seed, scale, 0.0, dtype)
}

fn labels(n: usize, classes: usize) -> Tensor {
    let data: Vec<i64> = (0..n).map(|i| ((i * 7 + 3) % classes) as i64).collect();
    Tensor::from_slice_i64(&[n], &data).expect("labels")
}

// ---------------------------------------------------------------------------
// 0. Native BatchNorm kernel (direct nyx_tensor call, no autograd wrapper)
// ---------------------------------------------------------------------------

fn run_native_bn_forward() -> Result<BenchRow, String> {
    let w = det_m4_scaled(&[64], 501, 0.25, 1.0, DType::F32)?;
    let b = det_m4(&[64], 502, 0.25, DType::F32)?;
    let x = det_m4(&[128, 64], 503, 1.0, DType::F32)?;
    let (out, _, _) =
        nyx_tensor::nn_ops::batch_norm(&x, Some(&w), Some(&b), None, None, true, 0.1, 1e-5)
            .map_err(e)?;
    let fp = fingerprint(&out);
    if !fp.first.is_finite() || !fp.sum.is_finite() || !fp.abs_sum.is_finite() {
        return Err("m4.native.batch_norm_forward produced non-finite output".to_string());
    }
    let warmup = 3usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let (y, _, _) =
            nyx_tensor::nn_ops::batch_norm(&x, Some(&w), Some(&b), None, None, true, 0.1, 1e-5)
                .expect("native batch norm");
        std::hint::black_box(y);
    });
    let per = timing.median_ms;
    let row = row_from_timing(
        "m4.native.batch_norm_forward.b128x64_f32",
        "ml_layers",
        "batch=128, features=64, eps=1e-5, training=True (direct nyx_tensor kernel; no autograd graph, no running-stat update)",
        "float32",
        warmup,
        timing,
        1000.0 / per,
        "ops/s",
        Some(6.0 * 128.0 * 64.0),
        Some(fp),
        vec![],
        "nyx_tensor::nn_ops::batch_norm direct native kernel call (batch mean/biased variance accumulated in f64, affine weight/bias, output f32); native-tier baseline for the integrated BatchNorm1d row; fingerprint = normalized output [128,64]",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} ops/s",
        row.name, row.per_iter_ms, row.rate
    );
    Ok(row)
}

// ---------------------------------------------------------------------------
// 1-2. BatchNorm1d
// ---------------------------------------------------------------------------

fn run_bn_forward() -> Result<BenchRow, String> {
    let bn = BatchNorm1d::new(64, 1e-5, 0.1, DType::F32).map_err(e)?;
    bn.weight
        .set_data(det_m4_scaled(&[64], 501, 0.25, 1.0, DType::F32)?)
        .map_err(e)?;
    bn.bias
        .set_data(det_m4(&[64], 502, 0.25, DType::F32)?)
        .map_err(e)?;
    let x = Var::new(det_m4(&[128, 64], 503, 1.0, DType::F32)?, false);
    let out = bn.forward(&x).map_err(e)?;
    let fp = fingerprint(&out.data());
    if !fp.first.is_finite() || !fp.sum.is_finite() || !fp.abs_sum.is_finite() {
        return Err("m4.bn1d.forward produced non-finite output".to_string());
    }
    let warmup = 3usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let y = bn.forward(&x).expect("bn forward");
        std::hint::black_box(y);
    });
    let per = timing.median_ms;
    let row = row_from_timing(
        "m4.bn1d.forward_train.b128x64_f32",
        "ml_layers",
        "batch=128, features=64, eps=1e-5, momentum=0.1, training=True",
        "float32",
        warmup,
        timing,
        1000.0 / per,
        "ops/s",
        Some(6.0 * 128.0 * 64.0),
        Some(fp),
        vec![],
        "nyx_nn::layers::BatchNorm1d::forward in training mode (batch mean/biased variance in f64, affine, running-stat update); fingerprint = normalized output [128,64]",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} ops/s",
        row.name, row.per_iter_ms, row.rate
    );
    Ok(row)
}

fn run_bn_train_step() -> Result<BenchRow, String> {
    let bn = BatchNorm1d::new(64, 1e-5, 0.1, DType::F32).map_err(e)?;
    bn.weight
        .set_data(det_m4_scaled(&[64], 501, 0.25, 1.0, DType::F32)?)
        .map_err(e)?;
    bn.bias
        .set_data(det_m4(&[64], 502, 0.25, DType::F32)?)
        .map_err(e)?;
    let params = bn.parameters();
    let param_count: usize = params.iter().map(|p| p.numel()).sum();
    let mut opt = Sgd::new(params, 0.01).map_err(e)?;
    let x = Var::new(det_m4(&[128, 64], 503, 1.0, DType::F32)?, false);
    let target = Var::new(
        det_m4_scaled(&[128, 64], 504, 0.5, 0.25, DType::F32)?,
        false,
    );
    let step = |opt: &mut Sgd| -> Result<f64, String> {
        opt.zero_grad();
        let y = bn.forward(&x).map_err(e)?;
        let diff = A::sub(&y, &target).map_err(e)?;
        let sq = A::mul(&diff, &diff).map_err(e)?;
        let loss = A::mean_all(&sq).map_err(e)?;
        let val = loss.item_f64().map_err(e)?;
        loss.backward().map_err(e)?;
        opt.step();
        Ok(val)
    };
    let warmup = 3usize;
    for _ in 0..warmup {
        step(&mut opt)?;
    }
    let reps = 30usize;
    let mut raw = Vec::with_capacity(reps);
    let mut losses = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        let v = step(&mut opt)?;
        raw.push(t.elapsed().as_secs_f64() * 1000.0);
        losses.push(v);
    }
    let loss0 = losses[0];
    let loss1 = *losses.last().unwrap();
    if !(loss1 < loss0) {
        return Err(format!(
            "m4.bn1d.train_step loss did not decrease: {} -> {}",
            loss0, loss1
        ));
    }
    let timing = Timing::from_raw(raw);
    let per = timing.median_ms;
    let extra = vec![
        ("parameters".to_string(), Json::int(param_count as i64)),
        (
            "loss_first_measured".to_string(),
            Json::float(round6(loss0)),
        ),
        ("loss_last_measured".to_string(), Json::float(round6(loss1))),
        ("loss_decreased".to_string(), Json::Bool(loss1 < loss0)),
    ];
    let row = row_from_timing(
        "m4.bn1d.train_step.b128x64_f32",
        "ml_train",
        "batch=128, features=64, MSE loss, SGD(lr=0.01), 30 sequential steps",
        "float32 parameters/activations/targets",
        warmup,
        timing,
        1000.0 / per,
        "steps/s",
        Some(3.0 * 6.0 * 128.0 * 64.0),
        None,
        extra,
        "BatchNorm1d training step: zero_grad, forward (training), mean squared error to deterministic target, reverse-mode autograd backward, SGD(lr=0.01) update; 3 warmup + 30 measured steps; loss decrease verified",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} steps/s  loss {:.4} -> {:.4}",
        row.name, row.per_iter_ms, row.rate, loss0, loss1
    );
    Ok(row)
}

// ---------------------------------------------------------------------------
// 3-4. Label-smoothed cross-entropy
// ---------------------------------------------------------------------------

fn ce_loss(logits: &Var, targets: &Tensor) -> Result<Var, String> {
    cross_entropy_loss_smoothed(logits, targets, None, "mean", 0.1).map_err(e)
}

fn run_ce_forward() -> Result<BenchRow, String> {
    let logits_t = det_m4(&[64, 1000], 511, 2.0, DType::F32)?;
    let targets = labels(64, 1000);
    let logits = Var::new(logits_t.clone(), true);
    let loss = ce_loss(&logits, &targets)?;
    let fp = fingerprint(&loss.data());
    let warmup = 3usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let lg = Var::new(logits_t.clone(), true);
        let l = ce_loss(&lg, &targets).expect("ce forward");
        let v = l.item_f64().expect("ce loss value");
        std::hint::black_box(v);
    });
    let per = timing.median_ms;
    let row = row_from_timing(
        "m4.ce.label_smoothing.forward.b64x1000_f32",
        "ml_loss",
        "N=64, C=1000, label_smoothing=0.1, mean reduction",
        "float32 logits, int64 targets",
        warmup,
        timing,
        1000.0 / per,
        "ops/s",
        Some(5.0 * 64.0 * 1000.0),
        Some(fp),
        vec![],
        "nyx_nn::losses::cross_entropy_loss_smoothed(eps=0.1, mean): stable log-softmax, (1-eps)*NLL + eps*mean(-log p_k), scalar mean; fingerprint = loss value",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} ops/s",
        row.name, row.per_iter_ms, row.rate
    );
    Ok(row)
}

fn run_ce_backward() -> Result<BenchRow, String> {
    let logits_t = det_m4(&[64, 1000], 511, 2.0, DType::F32)?;
    let targets = labels(64, 1000);
    let logits = Var::new(logits_t.clone(), true);
    let loss = ce_loss(&logits, &targets)?;
    let loss_value = loss.item_f64().map_err(e)?;
    loss.backward().map_err(e)?;
    let grad = logits
        .grad()
        .ok_or("ce backward produced no logits gradient")?;
    let fp = fingerprint(&grad);
    if !fp.first.is_finite() || !fp.sum.is_finite() || !fp.abs_sum.is_finite() {
        return Err("m4.ce.label_smoothing.backward produced non-finite gradient".to_string());
    }
    let warmup = 3usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let lg = Var::new(logits_t.clone(), true);
        let l = ce_loss(&lg, &targets).expect("ce backward loss");
        l.backward().expect("ce backward");
        let g = lg.grad().expect("ce gradient");
        std::hint::black_box(g);
    });
    let per = timing.median_ms;
    let extra = vec![("loss_value".to_string(), Json::float(round6(loss_value)))];
    let row = row_from_timing(
        "m4.ce.label_smoothing.backward.b64x1000_f32",
        "ml_loss",
        "N=64, C=1000, label_smoothing=0.1, mean reduction, forward+backward",
        "float32 logits, int64 targets",
        warmup,
        timing,
        1000.0 / per,
        "ops/s",
        Some(3.0 * 5.0 * 64.0 * 1000.0),
        Some(fp),
        extra,
        "nyx_nn::losses::cross_entropy_loss_smoothed(eps=0.1, mean) + reverse-mode autograd backward; fingerprint = gradient w.r.t. logits [64,1000]",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} ops/s",
        row.name, row.per_iter_ms, row.rate
    );
    Ok(row)
}

// ---------------------------------------------------------------------------
// 5-6. MultiHeadAttention / GQA
// ---------------------------------------------------------------------------

fn build_attention(n_heads: usize, n_kv_heads: usize) -> Result<MultiHeadAttention, String> {
    let attn = MultiHeadAttention::new(256, n_heads, n_kv_heads, true, false, 0.0, DType::F32, 701)
        .map_err(e)?;
    let kv_dim = n_kv_heads * (256 / n_heads);
    attn.q_proj
        .weight
        .set_data(det_m4(&[256, 256], 522, 0.125, DType::F32)?)
        .map_err(e)?;
    attn.k_proj
        .weight
        .set_data(det_m4(&[kv_dim, 256], 523, 0.125, DType::F32)?)
        .map_err(e)?;
    attn.v_proj
        .weight
        .set_data(det_m4(&[kv_dim, 256], 524, 0.125, DType::F32)?)
        .map_err(e)?;
    attn.o_proj
        .weight
        .set_data(det_m4(&[256, 256], 525, 0.125, DType::F32)?)
        .map_err(e)?;
    Ok(attn)
}

fn attention_flops(b: usize, t: usize, d: usize, h: usize, hkv: usize) -> f64 {
    let hd = (d / h) as f64;
    let kv = (hkv * (d / h)) as f64;
    let btf = (b * t * d) as f64;
    let proj = 2.0 * btf * (d as f64 + kv + kv + d as f64);
    let attn = 4.0 * b as f64 * h as f64 * t as f64 * t as f64 * hd;
    proj + attn
}

fn run_attention(
    name: &str,
    n_heads: usize,
    n_kv_heads: usize,
    shape: &str,
) -> Result<BenchRow, String> {
    let attn = build_attention(n_heads, n_kv_heads)?;
    let x = Var::new(det_m4(&[2, 64, 256], 521, 0.5, DType::F32)?, false);
    let out = attn.forward_attn(&x, None).map_err(e)?;
    let fp = fingerprint(&out.data());
    if !fp.first.is_finite() || !fp.sum.is_finite() || !fp.abs_sum.is_finite() {
        return Err(format!("{} produced non-finite output", name));
    }
    let warmup = 2usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let y = attn.forward_attn(&x, None).expect("attention forward");
        std::hint::black_box(y);
    });
    let per = timing.median_ms;
    let row = row_from_timing(
        name,
        "ml_layers",
        shape,
        "float32",
        warmup,
        timing,
        1000.0 / per,
        "ops/s",
        Some(attention_flops(2, 64, 256, n_heads, n_kv_heads)),
        Some(fp),
        vec![],
        if n_heads == n_kv_heads {
            "nyx_nn::transformer::MultiHeadAttention::forward_attn (causal, no RoPE, no dropout, no bias): Q/K/V/O projections, scaled dot-product attention with -1e9 causal mask, softmax, output projection; fingerprint = output [2,64,256]"
        } else {
            "nyx_nn::transformer::MultiHeadAttention::forward_attn with grouped-query attention (8 query heads / 2 KV heads, group=4, causal, no RoPE, no dropout, no bias); fingerprint = output [2,64,256]"
        },
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} ops/s",
        row.name, row.per_iter_ms, row.rate
    );
    Ok(row)
}

// ---------------------------------------------------------------------------
// 7-8. Pre-norm TransformerBlock (RMSNorm, causal GQA, SwiGLU)
// ---------------------------------------------------------------------------

const BLOCK_M4_B: usize = 2;
const BLOCK_M4_T: usize = 32;
const BLOCK_M4_D: usize = 128;
const BLOCK_M4_I: usize = 256;
const BLOCK_M4_H: usize = 4;
const BLOCK_M4_HKV: usize = 2;

fn build_block_m4() -> Result<TransformerBlock, String> {
    let cfg = ModelConfig {
        vocab_size: 32,
        hidden_size: BLOCK_M4_D,
        intermediate_size: BLOCK_M4_I,
        num_layers: 1,
        num_heads: BLOCK_M4_H,
        num_kv_heads: BLOCK_M4_HKV,
        max_seq_len: 64,
        rope_theta: 10000.0,
        rms_norm: true,
        use_rope: false,
        tie_embeddings: true,
        dropout: 0.0,
        eps: 1e-5,
        bias: false,
        activation: "silu".to_string(),
        dtype: DType::F32,
    };
    let block = TransformerBlock::new(&cfg, 0, 123).map_err(e)?;
    let kv_dim = BLOCK_M4_HKV * (BLOCK_M4_D / BLOCK_M4_H);
    block
        .attn
        .q_proj
        .weight
        .set_data(det_m4(&[BLOCK_M4_D, BLOCK_M4_D], 532, 0.1, DType::F32)?)
        .map_err(e)?;
    block
        .attn
        .k_proj
        .weight
        .set_data(det_m4(&[kv_dim, BLOCK_M4_D], 533, 0.1, DType::F32)?)
        .map_err(e)?;
    block
        .attn
        .v_proj
        .weight
        .set_data(det_m4(&[kv_dim, BLOCK_M4_D], 534, 0.1, DType::F32)?)
        .map_err(e)?;
    block
        .attn
        .o_proj
        .weight
        .set_data(det_m4(&[BLOCK_M4_D, BLOCK_M4_D], 535, 0.1, DType::F32)?)
        .map_err(e)?;
    match &block.norm1 {
        NormLayer::Rms(r) => {
            r.weight
                .set_data(det_m4_scaled(&[BLOCK_M4_D], 536, 0.1, 1.0, DType::F32)?)
                .map_err(e)?;
        }
        _ => return Err("m4 block norm1 is not RMSNorm".to_string()),
    }
    match &block.norm2 {
        NormLayer::Rms(r) => {
            r.weight
                .set_data(det_m4_scaled(&[BLOCK_M4_D], 537, 0.1, 1.0, DType::F32)?)
                .map_err(e)?;
        }
        _ => return Err("m4 block norm2 is not RMSNorm".to_string()),
    }
    match &block.mlp.mlp {
        Mlp::SwiGlu { gate, up, down } => {
            gate.weight
                .set_data(det_m4(&[BLOCK_M4_I, BLOCK_M4_D], 538, 0.1, DType::F32)?)
                .map_err(e)?;
            up.weight
                .set_data(det_m4(&[BLOCK_M4_I, BLOCK_M4_D], 539, 0.1, DType::F32)?)
                .map_err(e)?;
            down.weight
                .set_data(det_m4(&[BLOCK_M4_D, BLOCK_M4_I], 540, 0.1, DType::F32)?)
                .map_err(e)?;
        }
        _ => return Err("m4 block MLP is not SwiGLU".to_string()),
    }
    Ok(block)
}

fn block_m4_flops() -> f64 {
    let b = BLOCK_M4_B as f64;
    let t = BLOCK_M4_T as f64;
    let d = BLOCK_M4_D as f64;
    let i = BLOCK_M4_I as f64;
    let h = BLOCK_M4_H as f64;
    let hd = (BLOCK_M4_D / BLOCK_M4_H) as f64;
    let kv_dim = (BLOCK_M4_D / BLOCK_M4_H) as f64 * BLOCK_M4_HKV as f64;
    let proj = 2.0 * b * t * d * (d + kv_dim + kv_dim + d);
    let attn = 4.0 * b * h * t * t * hd;
    let mlp = 3.0 * 2.0 * b * t * d * i;
    let norms = 2.0 * 6.0 * b * t * d;
    proj + attn + mlp + norms
}

fn run_block_forward() -> Result<BenchRow, String> {
    let block = build_block_m4()?;
    let x = Var::new(
        det_m4(&[BLOCK_M4_B, BLOCK_M4_T, BLOCK_M4_D], 531, 0.5, DType::F32)?,
        false,
    );
    let out = block.forward_block(&x, None).map_err(e)?;
    let fp = fingerprint(&out.data());
    if !fp.first.is_finite() || !fp.sum.is_finite() || !fp.abs_sum.is_finite() {
        return Err("m4.block.forward produced non-finite output".to_string());
    }
    let warmup = 2usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let y = block.forward_block(&x, None).expect("block forward");
        std::hint::black_box(y);
    });
    let per = timing.median_ms;
    let row = row_from_timing(
        "m4.block.forward.b2x32x128_h4_kv2_f32",
        "ml_layers",
        "B=2, T=32, D=128, FF=256, H=4, Hkv=2, RMSNorm, SwiGLU, causal, no RoPE",
        "float32",
        warmup,
        timing,
        1000.0 / per,
        "ops/s",
        Some(block_m4_flops()),
        Some(fp),
        vec![],
        "nyx_nn::transformer::TransformerBlock::forward_block (pre-norm RMSNorm -> causal GQA attention -> residual -> RMSNorm -> SwiGLU MLP -> residual, no RoPE, dropout 0); fingerprint = output [2,32,128]",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} ops/s",
        row.name, row.per_iter_ms, row.rate
    );
    Ok(row)
}

fn run_block_train_step() -> Result<BenchRow, String> {
    let block = build_block_m4()?;
    let params = block.parameters();
    let param_count: usize = params.iter().map(|p| p.numel()).sum();
    let mut opt =
        AdamW::with_options(params, 1e-3, 0.9, 0.999, 1e-8, 0.0, true, "adamw").map_err(e)?;
    let x = Var::new(
        det_m4(&[BLOCK_M4_B, BLOCK_M4_T, BLOCK_M4_D], 531, 0.5, DType::F32)?,
        false,
    );
    let step = |opt: &mut AdamW| -> Result<f64, String> {
        opt.zero_grad();
        let out = block.forward_block(&x, None).map_err(e)?;
        let sq = A::mul(&out, &out).map_err(e)?;
        let loss = A::mean_all(&sq).map_err(e)?;
        let val = loss.item_f64().map_err(e)?;
        loss.backward().map_err(e)?;
        opt.step();
        Ok(val)
    };
    let warmup = 2usize;
    for _ in 0..warmup {
        step(&mut opt)?;
    }
    let reps = 30usize;
    let mut raw = Vec::with_capacity(reps);
    let mut losses = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        let v = step(&mut opt)?;
        raw.push(t.elapsed().as_secs_f64() * 1000.0);
        losses.push(v);
    }
    let loss0 = losses[0];
    let loss1 = *losses.last().unwrap();
    if !(loss1 < loss0) {
        return Err(format!(
            "m4.block.train_step loss did not decrease: {} -> {}",
            loss0, loss1
        ));
    }
    let timing = Timing::from_raw(raw);
    let per = timing.median_ms;
    let extra = vec![
        ("parameters".to_string(), Json::int(param_count as i64)),
        (
            "loss_first_measured".to_string(),
            Json::float(round6(loss0)),
        ),
        ("loss_last_measured".to_string(), Json::float(round6(loss1))),
        ("loss_decreased".to_string(), Json::Bool(loss1 < loss0)),
    ];
    let row = row_from_timing(
        "m4.block.train_step.b2x32x128_h4_kv2_f32",
        "ml_train",
        "B=2, T=32, D=128, FF=256, H=4, Hkv=2, RMSNorm, SwiGLU, causal, mse loss, AdamW(lr=1e-3, wd=0), 30 sequential steps",
        "float32 parameters/activations",
        warmup,
        timing,
        1000.0 / per,
        "steps/s",
        Some(3.0 * block_m4_flops()),
        None,
        extra,
        "TransformerBlock training step: zero_grad, forward_block, mean squared output loss, reverse-mode autograd backward through RMSNorm/GQA/SwiGLU/residuals, AdamW(lr=1e-3, betas 0.9/0.999, eps 1e-8, wd=0) step; 2 warmup + 30 measured steps; loss decrease verified",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} steps/s  loss {:.4} -> {:.4}",
        row.name, row.per_iter_ms, row.rate, loss0, loss1
    );
    Ok(row)
}

// ---------------------------------------------------------------------------
// 9. LoRA Linear forward
// ---------------------------------------------------------------------------

fn run_lora_forward() -> Result<BenchRow, String> {
    let mut lin = Linear::new(256, 512, false, DType::F32, 901).map_err(e)?;
    lin.weight
        .set_data(det_m4(&[512, 256], 541, 0.08, DType::F32)?)
        .map_err(e)?;
    lin.attach_lora(8, 16.0, 902).map_err(e)?;
    {
        let lora = lin
            .lora
            .as_ref()
            .ok_or("LoRA adapter missing after attach")?;
        lora.a
            .set_data(det_m4(&[8, 256], 542, 0.15, DType::F32)?)
            .map_err(e)?;
        lora.b
            .set_data(det_m4(&[512, 8], 543, 0.2, DType::F32)?)
            .map_err(e)?;
    }
    let x = Var::new(det_m4(&[64, 256], 544, 0.5, DType::F32)?, false);
    let out = lin.forward(&x).map_err(e)?;
    let fp = fingerprint(&out.data());
    if !fp.first.is_finite() || !fp.sum.is_finite() || !fp.abs_sum.is_finite() {
        return Err("m4.lora.linear_forward produced non-finite output".to_string());
    }
    let warmup = 3usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let y = lin.forward(&x).expect("lora linear forward");
        std::hint::black_box(y);
    });
    let per = timing.median_ms;
    let flops = 2.0 * 64.0 * 256.0 * 512.0 + 2.0 * 64.0 * 256.0 * 8.0 + 2.0 * 64.0 * 8.0 * 512.0;
    let row = row_from_timing(
        "m4.lora.linear_forward.b64x256_to512_r8_f32",
        "ml_layers",
        "M=64, K=256, N=512, rank=8, alpha=16.0, bias=False",
        "float32",
        warmup,
        timing,
        1000.0 / per,
        "ops/s",
        Some(flops),
        Some(fp),
        vec![],
        "nyx_nn::layers::Linear with LoRA adapter (rank=8, alpha=16, scale=2; frozen base weight; integrated path materializes W + scale*(B@A) per forward); fingerprint = output [64,512]; flops = logical fused LoRA FLOPs",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>10.2} ops/s",
        row.name, row.per_iter_ms, row.rate
    );
    Ok(row)
}

// ---------------------------------------------------------------------------
// 10. Native AVI video encode (NYXO-ONLY)
// ---------------------------------------------------------------------------

fn make_video() -> Video {
    let (w, h, n) = (320usize, 240usize, 4usize);
    let mut frames = Vec::with_capacity(n);
    for t in 0..n {
        let mut f = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                f[i] = ((x * 255) / (w - 1)) as u8;
                f[i + 1] = ((y * 255) / (h - 1)) as u8;
                f[i + 2] = ((x + y + t * 40) % 256) as u8;
            }
        }
        frames.push(f);
    }
    Video {
        width: w,
        height: h,
        fps: 30.0,
        frames,
    }
}

fn run_video_encode() -> Result<BenchRow, String> {
    let video = make_video();
    let bytes = video.encode_avi();
    let decoded = Video::decode_avi(&bytes).map_err(e)?;
    // AVI stores the frame interval as integer microseconds, so 30 fps
    // decodes as 1e6/33333 = 30.0003 fps; frames/dimensions must be exact.
    if decoded.width != video.width
        || decoded.height != video.height
        || decoded.frames != video.frames
        || (decoded.fps - video.fps).abs() > 0.01
    {
        return Err("AVI encode/decode roundtrip mismatch".to_string());
    }
    let fp = fp_bytes(&bytes);
    let nbytes = bytes.len();
    let warmup = 2usize;
    let reps = 30usize;
    let timing = time_reps(warmup, reps, || {
        let b = video.encode_avi();
        std::hint::black_box(b);
    });
    let per = timing.median_ms;
    let rate = nbytes as f64 / 1e6 / (per / 1000.0);
    let extra = vec![
        ("encoded_bytes".to_string(), Json::int(nbytes as i64)),
        ("frames".to_string(), Json::int(4)),
        ("width".to_string(), Json::int(320)),
        ("height".to_string(), Json::int(240)),
        ("fps".to_string(), Json::float(30.0)),
        ("roundtrip_verified".to_string(), Json::Bool(true)),
    ];
    let row = row_from_timing(
        "m4.video.avi_encode.4x320x240_rgb24",
        "media_video",
        "4 frames, 320x240 RGB24, fps=30",
        "u8 RGB frames -> AVI bytes",
        warmup,
        timing,
        rate,
        "MB/s (AVI output)",
        None,
        Some(fp),
        extra,
        "nyx_media::video::Video::encode_avi: uncompressed 24-bit BI_RGB AVI with idx1 index, bottom-up rows, RIFF padding; encode/decode roundtrip verified before timing; fingerprint = AVI bytes; no external video codec library (OpenCV/PyAV/ffmpeg) installed, so NYXO-ONLY",
    );
    println!(
        "{:<46} {:>9.3} ms  {:>8.1} MB/s  bytes={}",
        row.name, row.per_iter_ms, row.rate, nbytes
    );
    Ok(row)
}

pub fn run_m4() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();
    rows.push(run_native_bn_forward()?);
    rows.push(run_bn_forward()?);
    rows.push(run_bn_train_step()?);
    rows.push(run_ce_forward()?);
    rows.push(run_ce_backward()?);
    rows.push(run_attention(
        "m4.mha.forward.b2x64x256_h8_f32",
        8,
        8,
        "B=2, T=64, D=256, H=8, Hkv=8, causal, no RoPE",
    )?);
    rows.push(run_attention(
        "m4.gqa.forward.b2x64x256_h8_kv2_f32",
        8,
        2,
        "B=2, T=64, D=256, H=8, Hkv=2, causal, no RoPE",
    )?);
    rows.push(run_block_forward()?);
    rows.push(run_block_train_step()?);
    rows.push(run_lora_forward()?);
    rows.push(run_video_encode()?);
    Ok(rows)
}
