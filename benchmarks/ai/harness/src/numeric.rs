//! CPU tensor-kernel and transformer-block benchmarks.

use nyx_json::Json;
use nyx_nn::attention::fused_attention;
use nyx_nn::quant::{quantize, quantized_matmul, QuantConfig};
use nyx_nn::tokenizer::Tokenizer;
use nyx_tensor::{DType, Tensor};

use crate::common::*;

#[allow(clippy::too_many_arguments)]
fn kernel_bench<F>(
    name: &str,
    category: &str,
    shape: &str,
    dtype: &str,
    warmup: usize,
    reps: usize,
    flops: Option<f64>,
    rate_unit: &str,
    memory_bytes: i64,
    mut extra: Vec<(String, Json)>,
    notes: &str,
    mut f: F,
) -> Result<BenchRow, String>
where
    F: FnMut() -> Result<Tensor, String>,
{
    let mut last: Option<Tensor> = None;
    let timing = time_reps(warmup, reps, || {
        last = Some(f().expect("numeric benchmark kernel failed"));
    });
    let out = last.ok_or_else(|| format!("benchmark {} produced no output", name))?;
    let rate = if timing.median_ms > 0.0 {
        1000.0 / timing.median_ms
    } else {
        0.0
    };
    extra.push((
        "working_set_bytes_estimate".to_string(),
        Json::int(memory_bytes),
    ));
    extra.push(("reps".to_string(), Json::int(reps as i64)));
    Ok(row_from_timing(
        name,
        category,
        shape,
        dtype,
        warmup,
        timing,
        rate,
        rate_unit,
        flops,
        Some(fingerprint(&out)),
        extra,
        notes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn tensor_bench<F>(
    name: &str,
    category: &str,
    shape: &str,
    dtype: &str,
    warmup: usize,
    reps: usize,
    flops: Option<f64>,
    rate_unit: &str,
    memory_bytes: i64,
    notes: &str,
    f: F,
) -> Result<BenchRow, String>
where
    F: FnMut() -> Result<Tensor, String>,
{
    kernel_bench(
        name,
        category,
        shape,
        dtype,
        warmup,
        reps,
        flops,
        rate_unit,
        memory_bytes,
        Vec::new(),
        notes,
        f,
    )
}

/// Weight-only quantized matmul row: `x[256,512] f32 @ W[256,512]^T + bias`.
/// The Python mirror quantizes/dequantizes the identical weight with the same
/// rounding rules and calls OpenBLAS SGEMM on the dequantized f32 weight.
fn quant_matmul_row(name: &str, cfg: QuantConfig) -> Result<BenchRow, String> {
    let (m, k, n) = (256usize, 512usize, 256usize);
    let x = det_tensor(&[m, k], 101, 0.5, DType::F32)?;
    let w = det_tensor(&[n, k], 102, 0.25, DType::F32)?;
    let bias = det_tensor(&[n], 103, 0.1, DType::F32)?;
    let q = quantize(&w, cfg).map_err(|e| e.to_string())?;
    let weight_bytes_quantized = q.memory_bytes() as i64;
    let weight_bytes_f32 = q.original_f32_bytes() as i64;
    let compression_ratio = q.compression_ratio();
    let memory_bytes = (m * k * 4 + n * k * 4 + m * n * 4 + n * 4) as i64 + weight_bytes_quantized;
    let flops = 2.0 * (m * k * n) as f64;
    let extra = vec![
        ("quantization".to_string(), Json::str(cfg.label())),
        (
            "weight_bytes_quantized".to_string(),
            Json::int(weight_bytes_quantized),
        ),
        ("weight_bytes_f32".to_string(), Json::int(weight_bytes_f32)),
        (
            "weight_compression_ratio".to_string(),
            Json::float(round6(compression_ratio)),
        ),
    ];
    kernel_bench(
        name,
        "quantized_kernel",
        "x[256,512] f32 @ quantized W[256,512]^T + bias[256] -> [256,256]",
        "float32 activations, weight-only quantized",
        2,
        30,
        Some(flops),
        "ops/s",
        memory_bytes,
        extra,
        "hybrid weight-only quantized matmul: batches of >=8 rows dequantise W into panel-major 16-column scratch panels and reuse the AVX1 4x16 GEMM microkernels, smaller batches accumulate directly from packed weights; no row-major f32 weight copy is materialised",
        || quantized_matmul(&x, &q, Some(&bias)).map_err(|e| e.to_string()),
    )
}

/// Compact table of (row name, metric, value) used for per-benchmark extras.
fn print_row(r: &BenchRow) {
    println!(
        "{:<36} {:>9.3} ms  {:>10.2} {}  fp_sum={}",
        r.name,
        r.per_iter_ms,
        r.rate,
        r.rate_unit,
        r.fingerprint
            .as_ref()
            .map(|f| format!("{:.4}", f.sum))
            .unwrap_or_else(|| "-".to_string())
    );
}

pub fn run_numeric() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();
    let f = DType::F32;
    let e = |err: nyx_tensor::TensorError| err.to_string();

    // 1. Matmul 512x512 f32.
    {
        let n = 512usize;
        let a = det_tensor(&[n, n], 1, 0.5, f)?;
        let b = det_tensor(&[n, n], 2, 0.5, f)?;
        let row = tensor_bench(
            "tensor.matmul.512x512_f32",
            "tensor_cpu",
            "512x512 @ 512x512",
            "float32",
            2,
            30,
            Some(2.0 * (n * n * n) as f64),
            "ops/s",
            3145728,
            "nyx_tensor dense f32 matmul; 2*N^3 FLOPs",
            || nyx_tensor::matmul(&a, &b).map_err(e),
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 2. Batched matmul [8,128,128] x [8,128,128].
    {
        let (batch, n) = (8usize, 128usize);
        let a = det_tensor(&[batch, n, n], 11, 0.5, f)?;
        let b = det_tensor(&[batch, n, n], 12, 0.5, f)?;
        let row = tensor_bench(
            "tensor.bmm.8x128x128_f32",
            "tensor_cpu",
            "batch=8, 128x128 @ 128x128",
            "float32",
            3,
            30,
            Some(batch as f64 * 2.0 * (n * n * n) as f64),
            "ops/s",
            1572864,
            "nyx_tensor::matmul batched semantics (shared 2-D path)",
            || nyx_tensor::matmul(&a, &b).map_err(e),
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 3. Row-wise softmax [256, 1024] f32.
    {
        let x = det_tensor(&[256, 1024], 21, 4.0, f)?;
        let row = tensor_bench(
            "tensor.softmax.256x1024_f32",
            "tensor_cpu",
            "256 rows x 1024 cols, axis=-1",
            "float32",
            5,
            30,
            None,
            "ops/s",
            2097152,
            "stable max-subtracted softmax",
            || nyx_tensor::softmax(&x, -1).map_err(e),
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 4. LayerNorm [256, 512] f32 with affine weight/bias.
    {
        let x = det_tensor(&[256, 512], 31, 1.5, f)?;
        let w = det_scaled_tensor(&[512], 32, 0.5, 1.0, f)?;
        let b = det_tensor(&[512], 33, 0.25, f)?;
        let row = tensor_bench(
            "tensor.layernorm.256x512_f32",
            "tensor_cpu",
            "256 rows x 512 cols, normalized_shape=[512]",
            "float32",
            5,
            30,
            None,
            "ops/s",
            1052672,
            "layer_norm with affine weight and bias, eps=1e-5",
            || nyx_tensor::layer_norm(&x, &[512], Some(&w), Some(&b), 1e-5).map_err(e),
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 5. Embedding lookup table [8192, 256], indices [128, 64].
    {
        let table = det_tensor(&[8192, 256], 41, 1.0, f)?;
        let idx = det_indices(128, 64, 8192);
        let row = tensor_bench(
            "tensor.embedding.8192x256_idx128x64_f32",
            "tensor_cpu",
            "table 8192x256, indices 128x64",
            "float32",
            3,
            30,
            None,
            "ops/s",
            16842752,
            "nyx_tensor::embedding gather into contiguous output",
            || nyx_tensor::embedding(&table, &idx).map_err(e),
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 6. Multi-head attention core: scores + softmax + weighted values.
    {
        let (b, h, s, d) = (4usize, 4usize, 128usize, 64usize);
        let q = det_tensor(&[b, h, s, d], 51, 0.5, f)?;
        let k = det_tensor(&[b, h, s, d], 52, 0.5, f)?;
        let v = det_tensor(&[b, h, s, d], 53, 0.5, f)?;
        let flops = 2.0 * 2.0 * (b * h * s * s * d) as f64;
        let row = tensor_bench(
            "tensor.attention.4x4x128x64_f32",
            "tensor_cpu",
            "B=4, H=4, S=128, D=64",
            "float32",
            2,
            30,
            Some(flops),
            "ops/s",
            2097152,
            "Q@K^T * 1/sqrt(64), softmax(-1), P@V (batched matmul + softmax)",
            || {
                let kt = k.transpose(2, 3).map_err(e)?;
                let scores =
                    nyx_tensor::mul_scalar(&nyx_tensor::matmul(&q, &kt).map_err(e)?, 0.125)
                        .map_err(e)?;
                let probs = nyx_tensor::softmax(&scores, -1).map_err(e)?;
                nyx_tensor::matmul(&probs, &v).map_err(e)
            },
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 7. MLP block: Linear(512->2048) + ReLU + Linear(2048->512), batch 128.
    {
        let batch = 128usize;
        let x = det_tensor(&[batch, 512], 61, 0.5, f)?;
        let w1 = det_tensor(&[512, 2048], 62, 0.25, f)?;
        let b1 = det_tensor(&[2048], 63, 0.1, f)?;
        let w2 = det_tensor(&[2048, 512], 64, 0.25, f)?;
        let b2 = det_tensor(&[512], 65, 0.1, f)?;
        let flops = 2.0 * 2.0 * (batch * 512 * 2048) as f64;
        let row = tensor_bench(
            "tensor.mlp.128x512_2048_relu_f32",
            "tensor_cpu",
            "batch=128, 512->2048->512",
            "float32",
            2,
            30,
            Some(flops),
            "ops/s",
            9971712,
            "two matmuls + bias add + ReLU + bias add; matmul FLOPs only",
            || {
                let h =
                    nyx_tensor::add(&nyx_tensor::matmul(&x, &w1).map_err(e)?, &b1).map_err(e)?;
                let a = nyx_tensor::relu(&h).map_err(e)?;
                nyx_tensor::add(&nyx_tensor::matmul(&a, &w2).map_err(e)?, &b2).map_err(e)
            },
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 8. Full pre-norm transformer block: B=2, S=128, D=256, H=4, FF=1024.
    {
        let x = det_tensor(&[BLOCK_B, BLOCK_S, BLOCK_D], 71, 0.5, f)?;
        let w = block_weights()?;
        let flops = block_flops();
        let row = tensor_bench(
            "tensor.transformer_block.2x128x256_f32",
            "tensor_cpu",
            "B=2, S=128, D=256, H=4, Dh=64, FF=1024",
            "float32",
            2,
            30,
            Some(flops),
            "ops/s",
            5513216,
            "LayerNorm -> QKV proj -> attention -> O proj -> residual -> LayerNorm -> ReLU MLP -> residual",
            || block_forward(&x, &w),
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 9-11. Weight-only quantized matmul (INT8 per-channel, INT8 affine
    // per-tensor, INT4 group-32).  Matched against independent Python mirrors.
    for (name, cfg) in [
        (
            "quant.matmul.int8_per_channel.256x512x256",
            QuantConfig::int8_per_channel(),
        ),
        (
            "quant.matmul.int8_affine_per_tensor.256x512x256",
            QuantConfig::new(
                nyx_nn::quant::QuantBits::Int8,
                nyx_nn::quant::QuantGranularity::PerTensor,
                false,
            ),
        ),
        (
            "quant.matmul.int4_group32.256x512x256",
            QuantConfig::int4_group(32),
        ),
    ] {
        let row = quant_matmul_row(name, cfg)?;
        print_row(&row);
        rows.push(row);
    }

    // 12. Fused causal GQA attention (single-pass online softmax) vs Python's
    // materialised reference attention.  Not FlashAttention: plain CPU kernel.
    {
        let (b, hq, hkv, s, d) = (4usize, 4usize, 2usize, 128usize, 64usize);
        let q = det_tensor(&[b, hq, s, d], 151, 0.5, f)?;
        let k = det_tensor(&[b, hkv, s, d], 152, 0.5, f)?;
        let v = det_tensor(&[b, hkv, s, d], 153, 0.5, f)?;
        let causal_pairs = (s * (s + 1) / 2) as f64;
        let flops = 2.0 * 2.0 * (b * hq) as f64 * causal_pairs * d as f64;
        let memory_bytes = ((b * hq * s * d) + 2 * (b * hkv * s * d) + (b * hq * s * d)) as i64 * 4;
        let row = tensor_bench(
            "attention.fused.causal_gqa.4x4x128x64_f32",
            "attention_kernel",
            "B=4, Hq=4, Hkv=2, S=128, D=64, causal, start_pos=0",
            "float32",
            2,
            30,
            Some(flops),
            "ops/s",
            memory_bytes,
            "fused online-softmax CPU attention (single pass, GQA, causal, row-parallel via thread pool); FLOPs count the causal lower triangle only",
            || fused_attention(&q, &k, &v, true, 0).map_err(|e| e.to_string()),
        )?;
        print_row(&row);
        rows.push(row);
    }

    // 13. Tokenization: byte-level encode + decode round trip.
    {
        let tok = Tokenizer::byte_level();
        let unit = "the quick brown fox jumps over the lazy dog 0123456789 nyxo ";
        let text = unit.repeat(4000);
        let expected_ids = tok.encode(&text).map_err(|e| e.to_string())?;
        let roundtrip = tok.decode(&expected_ids).map_err(|e| e.to_string())?;
        if roundtrip != text {
            return Err("byte-level tokenizer roundtrip mismatch".to_string());
        }
        let warmup = 2usize;
        let reps = 30usize;
        let timing = time_reps(warmup, reps, || {
            let ids = tok.encode(&text).expect("encode");
            let decoded = tok.decode(&ids).expect("decode");
            std::hint::black_box(decoded.len());
        });
        let per_iter_ms = timing.median_ms;
        let bytes = text.len() as f64;
        let tokens = expected_ids.len() as f64;
        let tokens_per_sec = tokens / (per_iter_ms / 1000.0);
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "tokenizer.byte_level_encode_decode_240k".to_string(),
            category: "tokenization".to_string(),
            shape: format!(
                "{} bytes -> {} tokens -> text",
                text.len(),
                expected_ids.len()
            ),
            dtype: "u32 token ids / utf-8".to_string(),
            warmup,
            iters: reps,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: bytes / (per_iter_ms / 1000.0) / 1e6,
            rate_unit: "MB/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("bytes_per_iter".to_string(), Json::int(text.len() as i64)),
                (
                    "tokens_per_iter".to_string(),
                    Json::int(expected_ids.len() as i64),
                ),
                ("tokens_per_sec".to_string(), Json::float(tokens_per_sec)),
                ("roundtrip_ok".to_string(), Json::Bool(roundtrip == text)),
                (
                    "working_set_bytes_estimate".to_string(),
                    Json::int((text.len() * 2 + expected_ids.len() * 4) as i64),
                ),
            ],
            notes: "Tokenizer::byte_level() encode + decode of UTF-8 ASCII text".to_string(),
        };
        println!(
            "{:<36} {:>9.3} ms  {:>10.2} MB/s  tokens/s={:.0}",
            row.name, row.per_iter_ms, row.rate, tokens_per_sec
        );
        rows.push(row);
    }

    Ok(rows)
}
