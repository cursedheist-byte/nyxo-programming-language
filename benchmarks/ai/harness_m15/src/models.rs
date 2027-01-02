//! Small causal language-model inference, KV-cache decode and generation
//! benchmarks using `nyx_nn`.

use std::time::Instant;

use nyx_json::Json;
use nyx_nn::generate::{generate, GenerationConfig};
use nyx_nn::infer::{CausalLMEngine, InferKvCache};
use nyx_nn::quant::QuantConfig;
use nyx_nn::tokenizer::Tokenizer;
use nyx_nn::transformer::{CausalLM, KvCache, ModelConfig};
use nyx_tensor::{DType, Tensor};

use crate::common::*;

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f64, String> {
    if a.shape() != b.shape() {
        return Err(format!(
            "max_abs_diff shape mismatch {:?} vs {:?}",
            a.shape(),
            b.shape()
        ));
    }
    let av = a.to_vec_f32();
    let bv = b.to_vec_f32();
    let mut md = 0.0f64;
    for (x, y) in av.iter().zip(bv.iter()) {
        let d = (*x as f64 - *y as f64).abs();
        if d > md {
            md = d;
        }
    }
    Ok(md)
}

pub fn model_config() -> ModelConfig {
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

fn token_batch(batch: usize, seq: usize, vocab: usize) -> Tensor {
    let mut data = Vec::with_capacity(batch * seq);
    for b in 0..batch {
        for t in 0..seq {
            data.push(((b * 131 + t * 17 + 5) % vocab) as i64);
        }
    }
    Tensor::from_slice_i64(&[batch, seq], &data).expect("token batch")
}

/// Resolve the exported checkpoint directory used for the supplementary model
/// load measurement.  The campaign runs from the repository root; the fallback
/// resolves the same committed directory relative to the harness crate.
fn model_export_dir() -> Result<std::path::PathBuf, String> {
    if let Ok(p) = std::env::var("NYXO_MODEL_DIR") {
        let path = std::path::PathBuf::from(p);
        if path.join("config.json").exists() && path.join("model.safetensors").exists() {
            return Ok(path);
        }
        return Err(format!(
            "NYXO_MODEL_DIR={} has no config.json/model.safetensors",
            path.display()
        ));
    }
    let candidates = [
        std::path::PathBuf::from("benchmarks/ai/results/model_export"),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../results/model_export"),
    ];
    for path in candidates {
        if path.join("config.json").exists() && path.join("model.safetensors").exists() {
            return Ok(path);
        }
    }
    Err("model_export checkpoint not found (benchmarks/ai/results/model_export); run from the repository root".to_string())
}

/// Supplementary protocol-3.0 model loading measurement: one cold engine load
/// via `CausalLMEngine::from_pretrained` followed by five warm loads from the
/// same committed checkpoint.  Reported only as `model_load_*` extras; not part
/// of any timed inference row.
fn measure_model_load() -> Result<Vec<(String, Json)>, String> {
    let dir = model_export_dir()?;
    let t = Instant::now();
    let cold = CausalLMEngine::from_pretrained(&dir, None).map_err(|e| e.to_string())?;
    let cold_ms = t.elapsed().as_secs_f64() * 1000.0;
    drop(cold);
    let mut warm = Vec::with_capacity(5);
    for _ in 0..5 {
        let t = Instant::now();
        let engine = CausalLMEngine::from_pretrained(&dir, None).map_err(|e| e.to_string())?;
        warm.push(t.elapsed().as_secs_f64() * 1000.0);
        drop(engine);
    }
    let st = Timing::from_raw(warm.clone());
    Ok(vec![
        (
            "model_load_cold_ms".to_string(),
            Json::float(round6(cold_ms)),
        ),
        (
            "model_load_warm_median_ms".to_string(),
            Json::float(round6(st.median_ms)),
        ),
        (
            "model_load_warm_samples_ms".to_string(),
            Json::Array(warm.iter().map(|x| Json::float(round6(*x))).collect()),
        ),
    ])
}

pub fn run_models() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();
    let cfg = model_config();
    cfg.validate().map_err(|e| e.to_string())?;
    let load_extras = measure_model_load()?;
    let model = CausalLM::new(cfg.clone(), 7).map_err(|e| e.to_string())?;
    let params = model.num_parameters();
    let input_bytes = |batch: usize, seq: usize| (batch * seq * 8) as i64;

    // 1. Full forward, batch 1 x 32 tokens (inference: autograd disabled).
    {
        let tokens = token_batch(1, 32, cfg.vocab_size);
        let (warmup, reps) = (2usize, 30usize);
        let mut last: Option<Tensor> = None;
        let timing = time_reps(warmup, reps, || {
            let v = nyx_autograd::with_no_grad(|| model.forward_tokens(&tokens))
                .expect("forward_tokens");
            last = Some(v.data().contiguous());
        });
        let out = last.unwrap();
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let tokens_per_iter = 32.0;
        let mut extras = vec![
            timing_extra,
            ("parameters".to_string(), Json::int(params as i64)),
            (
                "tokens_per_iter".to_string(),
                Json::int(tokens_per_iter as i64),
            ),
            (
                "forwards_per_sec".to_string(),
                Json::float(1000.0 / per_iter_ms),
            ),
            ("input_bytes".to_string(), Json::int(input_bytes(1, 32))),
        ];
        extras.extend(load_extras.clone());
        let row = BenchRow {
            name: "model.forward.b1x32_f32".to_string(),
            category: "model_inference".to_string(),
            shape: "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256".to_string(),
            dtype: "float32 weights/activations, int64 tokens".to_string(),
            warmup,
            iters: reps,
            total_ms,
            per_iter_ms,
            rate: tokens_per_iter / (per_iter_ms / 1000.0),
            rate_unit: "tokens/s (batch*seq per forward)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: extras,
            notes:
                "nyx_nn::CausalLM::forward_tokens under no_grad; includes LM head logits [1,32,512]; includes supplementary model_load_* extras measured once at section start"
                    .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.1} {}",
            row.name, row.per_iter_ms, row.rate, row.rate_unit
        );
        rows.push(row);
    }

    // 2. Full forward, batch 4 x 32 tokens.
    {
        let tokens = token_batch(4, 32, cfg.vocab_size);
        let (warmup, reps) = (2usize, 30usize);
        let mut last: Option<Tensor> = None;
        let timing = time_reps(warmup, reps, || {
            let v = nyx_autograd::with_no_grad(|| model.forward_tokens(&tokens))
                .expect("forward_tokens");
            last = Some(v.data().contiguous());
        });
        let out = last.unwrap();
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let tokens_per_iter = 128.0;
        let row = BenchRow {
            name: "model.forward.b4x32_f32".to_string(),
            category: "model_inference".to_string(),
            shape: "B=4, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256".to_string(),
            dtype: "float32 weights/activations, int64 tokens".to_string(),
            warmup,
            iters: reps,
            total_ms,
            per_iter_ms,
            rate: tokens_per_iter / (per_iter_ms / 1000.0),
            rate_unit: "tokens/s (batch*seq per forward)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(params as i64)),
                (
                    "tokens_per_iter".to_string(),
                    Json::int(tokens_per_iter as i64),
                ),
                (
                    "forwards_per_sec".to_string(),
                    Json::float(1000.0 / per_iter_ms),
                ),
                ("input_bytes".to_string(), Json::int(input_bytes(4, 32))),
            ],
            notes: "batched forward (B=4, S=32); includes LM head logits [4,32,512]".to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.1} {}",
            row.name, row.per_iter_ms, row.rate, row.rate_unit
        );
        rows.push(row);
    }

    // 3. KV-cache decode throughput: 24 single-token steps after a 4-token prefill.
    {
        let steps = 24usize;
        let (warmup, reps) = (2usize, 30usize);
        let prefill = [1u32, 7, 42, 100];
        let mut decode_samples: Vec<f64> = Vec::with_capacity(reps);
        let mut prefill_total_ms = 0.0f64;
        let run_once = || -> (f64, f64, Tensor) {
            let mut cache = KvCache::new(cfg.num_layers);
            let t0 = Instant::now();
            model.forward_cached(&prefill, &mut cache).expect("prefill");
            let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let mut last_out: Option<Tensor> = None;
            for i in 0..steps {
                let tok = ((i * 19 + 3) % cfg.vocab_size) as u32;
                let out = model
                    .forward_cached(&[tok], &mut cache)
                    .expect("cached step");
                last_out = Some(out.contiguous());
            }
            let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
            (prefill_ms, decode_ms, last_out.expect("decode step output"))
        };
        for _ in 0..warmup {
            let _ = run_once();
        }
        let mut out: Option<Tensor> = None;
        for _ in 0..reps {
            let (p, d, o) = run_once();
            prefill_total_ms += p;
            decode_samples.push(d);
            out = Some(o);
        }
        let out = out.expect("at least one measured decode run");
        let timing = Timing::from_raw(decode_samples);
        let decode_total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let per_token_ms = per_iter_ms / steps as f64;
        let row = BenchRow {
            name: "model.kv_cache_decode.24steps_f32".to_string(),
            category: "model_inference".to_string(),
            shape: format!(
                "B=1, 4-token prefill + {} single-token steps, D=128, layers=2",
                steps
            ),
            dtype: "float32 KV cache / logits, int64 token".to_string(),
            warmup,
            iters: reps,
            total_ms: decode_total_ms,
            per_iter_ms,
            rate: steps as f64 / (per_iter_ms / 1000.0),
            rate_unit: "tokens/s (decode steps)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: vec![
                timing_extra,
                ("steps_per_iter".to_string(), Json::int(steps as i64)),
                ("per_token_ms".to_string(), Json::float(per_token_ms)),
                (
                    "prefill_ms_avg".to_string(),
                    Json::float(prefill_total_ms / reps as f64),
                ),
                (
                    "kv_cache_bytes_final".to_string(),
                    Json::int(
                        (cfg.num_layers
                            * 2
                            * (prefill.len() + steps)
                            * cfg.num_kv_heads
                            * cfg.head_dim()
                            * 4) as i64,
                    ),
                ),
            ],
            notes:
                "forward_cached decode loop; prefill is re-run untimed before each measured decode"
                    .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms/24tok  {:>10.1} {}  ({:.3} ms/token)",
            row.name, row.per_iter_ms, row.rate, row.rate_unit, per_token_ms
        );
        rows.push(row);
    }

    // 4. End-to-end greedy generation with prompt processing and KV cache.
    {
        let tok = Tokenizer::byte_level();
        let prompt = "the quick brown fox";
        let gen_cfg = GenerationConfig::greedy(24);
        let (warmup, reps) = (1usize, 30usize);
        let mut last = None;
        let mut wall_samples: Vec<f64> = Vec::with_capacity(reps);
        let mut prefill_sum = 0.0f64;
        let mut decode_sum = 0.0f64;
        let mut first_sum = 0.0f64;
        for round in 0..(warmup + reps) {
            let start = Instant::now();
            let out = generate(&model, &tok, prompt, &gen_cfg, |_id, _piece| {})
                .map_err(|e| e.to_string())?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
            if round >= warmup {
                wall_samples.push(wall_ms);
                prefill_sum += out.prefill_ms;
                decode_sum += out.decode_ms;
                first_sum += out.first_token_ms;
                last = Some(out);
            }
        }
        let out = last.ok_or_else(|| "generation produced no result".to_string())?;
        let timing = Timing::from_raw(wall_samples);
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let avg_tokens = out.tokens.len() as f64;
        let decode_tps = if decode_sum > 0.0 {
            ((avg_tokens - 1.0).max(0.0) * reps as f64) / (decode_sum / 1000.0)
        } else {
            0.0
        };
        let e2e_tps = (avg_tokens * reps as f64) / (total_ms / 1000.0);
        // Headline rate uses the median per-iteration time like every other
        // row (rate * per_iter_ms == tokens * 1000); the mean-based pooled
        // end-to-end throughput is reported separately as an extra.
        let rate_tps = if per_iter_ms > 0.0 {
            avg_tokens / (per_iter_ms / 1000.0)
        } else {
            0.0
        };
        let row = BenchRow {
            name: "model.generate.greedy_24tok_f32".to_string(),
            category: "model_inference".to_string(),
            shape: format!(
                "prompt='{}' ({} bytes), max_new_tokens=24, D=128, layers=2",
                prompt,
                tok.encode(prompt).map(|v| v.len()).unwrap_or(0)
            ),
            dtype: "float32 weights/KV cache, byte-level tokenizer".to_string(),
            warmup,
            iters: reps,
            total_ms,
            per_iter_ms,
            rate: rate_tps,
            rate_unit: "tokens/s (end-to-end incl. prompt)".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(params as i64)),
                ("generated_tokens_avg".to_string(), Json::float(avg_tokens)),
                ("first_token_ms_avg".to_string(), Json::float(first_sum / reps as f64)),
                ("prefill_ms_avg".to_string(), Json::float(prefill_sum / reps as f64)),
                ("decode_ms_avg".to_string(), Json::float(decode_sum / reps as f64)),
                ("decode_tokens_per_sec".to_string(), Json::float(decode_tps)),
                ("end_to_end_tokens_per_sec".to_string(), Json::float(e2e_tps)),
                ("kv_cache_peak_bytes".to_string(), Json::int(out.kv_cache_bytes as i64)),
                ("finish_reason".to_string(), Json::str(out.finish_reason.as_str())),
                (
                    "generated_token_ids".to_string(),
                    Json::Array(out.tokens.iter().map(|t| Json::int(*t as i64)).collect()),
                ),
            ],
            notes: "generate() greedy decoding (temperature=0); first-token latency and decode rate reported separately"
                .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  e2e={:.1} tok/s  decode={:.1} tok/s  ttft={:.2} ms",
            row.name,
            row.per_iter_ms,
            e2e_tps,
            decode_tps,
            first_sum / reps as f64
        );
        rows.push(row);
    }

    // 5. Context scaling: prompt-processing (prefill) latency for T=8/32/64.
    for &seq in &[8usize, 32usize, 64usize] {
        let tokens = token_batch(1, seq, cfg.vocab_size);
        let (warmup, reps) = (2usize, 30usize);
        let mut last: Option<Tensor> = None;
        let timing = time_reps(warmup, reps, || {
            let v = nyx_autograd::with_no_grad(|| model.forward_tokens(&tokens))
                .expect("forward_tokens");
            last = Some(v.data().contiguous());
        });
        let out = last.expect("prefill output");
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: format!("model.prefill.t{}_f32", seq),
            category: "model_inference".to_string(),
            shape: format!(
                "B=1, prompt T={} tokens, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256",
                seq
            ),
            dtype: "float32 weights/activations, int64 tokens".to_string(),
            warmup,
            iters: reps,
            total_ms,
            per_iter_ms,
            rate: seq as f64 / (per_iter_ms / 1000.0),
            rate_unit: "tokens/s (prefill)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(params as i64)),
                ("prompt_tokens".to_string(), Json::int(seq as i64)),
                ("prefill_ms".to_string(), Json::float(per_iter_ms)),
                ("logits_numel".to_string(), Json::int(out.numel() as i64)),
                ("input_bytes".to_string(), Json::int((seq * 8) as i64)),
            ],
            notes: "CausalLM::forward_tokens under no_grad over a T-token prompt (prompt processing only, logits [1,T,512])"
                .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.1} tokens/s (prefill T={})",
            row.name, row.per_iter_ms, row.rate, seq
        );
        rows.push(row);
    }

    // 6. Decode step latency as a function of cached context length.
    for &ctx_len in &[8usize, 32usize, 60usize] {
        let prefill: Vec<u32> = (0..ctx_len)
            .map(|i| ((i * 17 + 3) % cfg.vocab_size) as u32)
            .collect();
        let (warmup, reps) = (2usize, 30usize);
        let run_once = || -> (f64, Tensor) {
            let mut cache = KvCache::new(cfg.num_layers);
            model.forward_cached(&prefill, &mut cache).expect("prefill");
            let t0 = Instant::now();
            let out = model
                .forward_cached(&[7u32], &mut cache)
                .expect("decode step");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            (ms, out.contiguous())
        };
        for _ in 0..warmup {
            let _ = run_once();
        }
        let mut samples: Vec<f64> = Vec::with_capacity(reps);
        let mut last: Option<Tensor> = None;
        for _ in 0..reps {
            let (ms, o) = run_once();
            samples.push(ms);
            last = Some(o);
        }
        let out = last.expect("decode output");
        let timing = Timing::from_raw(samples);
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: format!("model.decode_step.ctx{}_f32", ctx_len),
            category: "model_inference".to_string(),
            shape: format!(
                "B=1, cached context {} tokens + 1 decode step, D=128, layers=2, kv_heads=2",
                ctx_len
            ),
            dtype: "float32 KV cache/logits, int64 token".to_string(),
            warmup,
            iters: reps,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "decode steps/s".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: vec![
                timing_extra,
                ("per_token_ms".to_string(), Json::float(per_iter_ms)),
                ("context_tokens".to_string(), Json::int(ctx_len as i64)),
                (
                    "kv_cache_bytes_final".to_string(),
                    Json::int(
                        (cfg.num_layers * 2 * (ctx_len + 1) * cfg.num_kv_heads * cfg.head_dim() * 4)
                            as i64,
                    ),
                ),
            ],
            notes: "one forward_cached decode step after a fresh prefill of ctx tokens (prefill untimed); logits [1,1,512]"
                .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.1} steps/s  ({:.3} ms/token, ctx={})",
            row.name, row.per_iter_ms, row.rate, per_iter_ms, ctx_len
        );
        rows.push(row);
    }

    // 7. Plain-tensor InferenceEngine forward (no autograd tape), batch 1 x 32.
    //    Compared against the ONNX Runtime reference (`model.engine.forward.b1x32_f32`).
    let eng_f32 = CausalLMEngine::from_causal_lm(&model, None).map_err(|e| e.to_string())?;
    let tokens_b1x32 = token_batch(1, 32, cfg.vocab_size);
    let f32_logits_b1x32 = {
        let (warmup, reps) = (2usize, 30usize);
        let mut last: Option<Tensor> = None;
        let timing = time_reps(warmup, reps, || {
            let v = eng_f32
                .forward_tokens(&tokens_b1x32)
                .expect("engine forward");
            last = Some(v);
        });
        let out = last.expect("engine forward output");
        let module_ref = nyx_autograd::with_no_grad(|| model.forward_tokens(&tokens_b1x32))
            .map_err(|e| e.to_string())?
            .data()
            .contiguous();
        let diff_vs_module = max_abs_diff(&out, &module_ref)?;
        let per_iter_ms = timing.median_ms;
        let tokens_per_iter = 32.0;
        let row = BenchRow {
            name: "model.engine.forward.b1x32_f32".to_string(),
            category: "model_inference".to_string(),
            shape: "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256"
                .to_string(),
            dtype: "float32 weights/activations (plain tensors, no autograd tape), int64 tokens"
                .to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: tokens_per_iter / (per_iter_ms / 1000.0),
            rate_unit: "tokens/s (batch*seq per forward)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: vec![
                timing.as_extra(),
                ("parameters".to_string(), Json::int(params as i64)),
                (
                    "tokens_per_iter".to_string(),
                    Json::int(tokens_per_iter as i64),
                ),
                (
                    "forwards_per_sec".to_string(),
                    Json::float(1000.0 / per_iter_ms),
                ),
                ("input_bytes".to_string(), Json::int(input_bytes(1, 32))),
                (
                    "engine_quantization".to_string(),
                    Json::str("none_f32"),
                ),
                (
                    "weight_bytes".to_string(),
                    Json::int(eng_f32.weight_bytes as i64),
                ),
                (
                    "f32_weight_bytes".to_string(),
                    Json::int(eng_f32.f32_weight_bytes as i64),
                ),
                (
                    "weight_compression_ratio".to_string(),
                    Json::float(round6(eng_f32.compression_ratio())),
                ),
                (
                    "max_abs_diff_vs_module_forward".to_string(),
                    Json::float(diff_vs_module),
                ),
            ],
            notes: "nyx_nn::infer::CausalLMEngine::forward_tokens (plain-tensor inference engine with fused attention, no autograd tape); logits [1,32,512]"
                .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.1} {}",
            row.name, row.per_iter_ms, row.rate, row.rate_unit
        );
        rows.push(row);
        out
    };

    // 8. InferenceEngine decode step at cached context 32 (matches
    //    `model.engine.decode_step.ctx32_f32`).
    {
        let ctx_len = 32usize;
        let prefill: Vec<u32> = (0..ctx_len)
            .map(|i| ((i * 17 + 3) % cfg.vocab_size) as u32)
            .collect();
        let (warmup, reps) = (2usize, 30usize);
        let run_once = || -> (f64, Tensor) {
            let mut cache = InferKvCache::new(cfg.num_layers);
            eng_f32
                .prefill(&prefill, &mut cache)
                .expect("engine prefill");
            let t0 = Instant::now();
            let out = eng_f32
                .forward_cached(&[7u32], &mut cache)
                .expect("engine decode step");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            (ms, out)
        };
        for _ in 0..warmup {
            let _ = run_once();
        }
        let mut samples: Vec<f64> = Vec::with_capacity(reps);
        let mut last: Option<Tensor> = None;
        for _ in 0..reps {
            let (ms, o) = run_once();
            samples.push(ms);
            last = Some(o);
        }
        let out = last.expect("engine decode output");
        let timing = Timing::from_raw(samples);
        let per_iter_ms = timing.median_ms;
        let row = BenchRow {
            name: "model.engine.decode_step.ctx32_f32".to_string(),
            category: "model_inference".to_string(),
            shape: format!(
                "B=1, cached context {} tokens + 1 decode step, D=128, layers=2, kv_heads=2",
                ctx_len
            ),
            dtype: "float32 KV cache/logits, plain-tensor inference engine".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "decode steps/s".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: vec![
                timing.as_extra(),
                ("per_token_ms".to_string(), Json::float(per_iter_ms)),
                (
                    "context_tokens".to_string(),
                    Json::int(ctx_len as i64),
                ),
                (
                    "kv_cache_bytes_final".to_string(),
                    Json::int(
                        (cfg.num_layers * 2 * (ctx_len + 1) * cfg.num_kv_heads * cfg.head_dim() * 4)
                            as i64,
                    ),
                ),
                ("engine_quantization".to_string(), Json::str("none_f32")),
            ],
            notes: "one CausalLMEngine::forward_cached decode step after a fresh prefill of 32 tokens (prefill untimed); logits [1,1,512]"
                .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.1} steps/s  ({:.3} ms/token, ctx={})",
            row.name, row.per_iter_ms, row.rate, per_iter_ms, ctx_len
        );
        rows.push(row);
    }

    // 9. InferenceEngine end-to-end greedy generation (matches
    //    `model.engine.generate.greedy_24tok_f32`).
    {
        let tok = Tokenizer::byte_level();
        let prompt = "the quick brown fox";
        let prompt_ids: Vec<u32> = tok.encode(prompt).map_err(|e| e.to_string())?;
        let (warmup, reps) = (1usize, 30usize);
        let mut wall_samples: Vec<f64> = Vec::with_capacity(reps);
        let mut last: Option<Vec<u32>> = None;
        for round in 0..(warmup + reps) {
            let start = Instant::now();
            let toks = eng_f32
                .generate_greedy(&prompt_ids, 24, None)
                .map_err(|e| e.to_string())?;
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if round >= warmup {
                wall_samples.push(ms);
                last = Some(toks);
            }
        }
        let toks = last.expect("engine generation output");
        let timing = Timing::from_raw(wall_samples);
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let e2e_tps = (toks.len() as f64 * reps as f64) / (total_ms / 1000.0);
        let rate_tps = if per_iter_ms > 0.0 {
            toks.len() as f64 / (per_iter_ms / 1000.0)
        } else {
            0.0
        };
        let row = BenchRow {
            name: "model.engine.generate.greedy_24tok_f32".to_string(),
            category: "model_inference".to_string(),
            shape: format!(
                "prompt='{}' ({} bytes), max_new_tokens=24, D=128, layers=2",
                prompt,
                prompt_ids.len()
            ),
            dtype: "float32 weights/KV cache, plain-tensor inference engine".to_string(),
            warmup,
            iters: reps,
            total_ms,
            per_iter_ms,
            rate: rate_tps,
            rate_unit: "tokens/s (end-to-end incl. prompt)".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("parameters".to_string(), Json::int(params as i64)),
                (
                    "generated_tokens_avg".to_string(),
                    Json::float(toks.len() as f64),
                ),
                ("engine_quantization".to_string(), Json::str("none_f32")),
                (
                    "prompt_tokens".to_string(),
                    Json::int(prompt_ids.len() as i64),
                ),
                (
                    "end_to_end_tokens_per_sec".to_string(),
                    Json::float(e2e_tps),
                ),
                // generate_greedy always emits exactly `max_new_tokens` tokens
                // (no EOS stopping in this deterministic benchmark), so the
                // finish reason is "length" and is reported explicitly.
                ("finish_reason".to_string(), Json::str("length")),
                (
                    "generated_token_ids".to_string(),
                    Json::Array(toks.iter().map(|t| Json::int(*t as i64)).collect()),
                ),
            ],
            notes: "CausalLMEngine::generate_greedy: prefill + KV-cache greedy decode loop (no autograd); random-init model repeats a single token"
                .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  e2e={:.1} tok/s  (engine greedy)",
            row.name, row.per_iter_ms, e2e_tps
        );
        rows.push(row);
    }

    // 10. Weight-only quantized engines (INT8 per-channel, INT4 group-32):
    //     NYXO-only rows (no quantized reference runtime installed), each
    //     self-checked against the f32 engine on identical inputs.  Bounds are
    //     pre-registered in the protocol and printed; quantization error is
    //     reported, not hidden.
    for (row_name, label, cfg_q, bound) in [
        (
            "model.quant.int8_per_channel.forward.b1x32",
            "int8_per_channel_sym",
            QuantConfig::int8_per_channel(),
            0.05f64,
        ),
        (
            "model.quant.int4_group32.forward.b1x32",
            "int4_group32_sym",
            QuantConfig::int4_group(32),
            0.5f64,
        ),
    ] {
        let eng_q =
            CausalLMEngine::from_causal_lm(&model, Some(cfg_q)).map_err(|e| e.to_string())?;
        let (warmup, reps) = (2usize, 30usize);
        let mut last: Option<Tensor> = None;
        let timing = time_reps(warmup, reps, || {
            let v = eng_q
                .forward_tokens(&tokens_b1x32)
                .expect("quant engine forward");
            last = Some(v);
        });
        let out = last.expect("quant engine output");
        let diff = max_abs_diff(&out, &f32_logits_b1x32)?;
        let finite = out.to_vec_f32().iter().all(|v| v.is_finite());
        let self_verified = finite && diff <= bound;
        let per_iter_ms = timing.median_ms;
        let tokens_per_iter = 32.0;
        let row = BenchRow {
            name: row_name.to_string(),
            category: "model_inference".to_string(),
            shape: "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256".to_string(),
            dtype: format!(
                "weight-only quantized ({}), f32 activations/KV cache, int64 tokens",
                label
            ),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: tokens_per_iter / (per_iter_ms / 1000.0),
            rate_unit: "tokens/s (batch*seq per forward)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fingerprint(&out)),
            extra: vec![
                timing.as_extra(),
                ("parameters".to_string(), Json::int(params as i64)),
                (
                    "tokens_per_iter".to_string(),
                    Json::int(tokens_per_iter as i64),
                ),
                (
                    "forwards_per_sec".to_string(),
                    Json::float(1000.0 / per_iter_ms),
                ),
                ("engine_quantization".to_string(), Json::str(label)),
                (
                    "weight_bytes".to_string(),
                    Json::int(eng_q.weight_bytes as i64),
                ),
                (
                    "f32_weight_bytes".to_string(),
                    Json::int(eng_q.f32_weight_bytes as i64),
                ),
                (
                    "weight_compression_ratio".to_string(),
                    Json::float(round6(eng_q.compression_ratio())),
                ),
                (
                    "linear_parameters".to_string(),
                    Json::int(eng_q.linear_parameters as i64),
                ),
                (
                    "max_abs_diff_vs_f32_engine".to_string(),
                    Json::float(diff),
                ),
                (
                    "self_check_max_abs_diff_bound".to_string(),
                    Json::float(bound),
                ),
                ("self_verified".to_string(), Json::Bool(self_verified)),
            ],
            notes: "nyx_nn::infer::CausalLMEngine with weight-only quantized linear layers (packed weights, fused quantized_matmul, fused attention); output differs from f32 because quantization is lossy"
                .to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.1} {}  diff_vs_f32={:.5} ratio={:.3}",
            row.name,
            row.per_iter_ms,
            row.rate,
            row.rate_unit,
            diff,
            eng_q.compression_ratio()
        );
        rows.push(row);
    }

    Ok(rows)
}
