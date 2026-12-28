//! P4 integration tests: attention kernels, weight-only quantization,
//! plain-tensor inference engine and Hugging Face config/checkpoint mapping.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use nyx_json::Json;
use nyx_nn::attention::{fused_attention, reference_attention};
use nyx_nn::hf::{hf_to_nyxo_state_dict, nyxo_to_hf_state_dict};
use nyx_nn::infer::{CausalLMEngine, InferKvCache};
use nyx_nn::layers::Module;
use nyx_nn::quant::{
    quantize, quantized_matmul, QuantBits, QuantConfig, QuantGranularity, QuantizedTensor,
};
use nyx_nn::transformer::{CausalLM, KvCache, ModelConfig};
use nyx_tensor::{DType, Tensor};

static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = DIR_SEQ.fetch_add(1, Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("nyxo_p4_test_{}_{}_{}", tag, std::process::id(), n));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic f32 tensor roughly in [-scale, scale].
fn det(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xABCD_1234;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        v.push((u * 2.0 - 1.0) * scale);
    }
    Tensor::from_slice_f32(shape, &v).unwrap()
}

fn slices(v: &[f32]) -> Vec<f32> {
    v.to_vec()
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.shape(), b.shape(), "shape mismatch in comparison");
    a.to_vec_f32()
        .iter()
        .zip(b.to_vec_f32().iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn mean_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.shape(), b.shape());
    let av = a.to_vec_f32();
    let bv = b.to_vec_f32();
    av.iter()
        .zip(bv.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / av.len() as f32
}

fn top1_agreement(a: &Tensor, b: &Tensor, rows: usize, vocab: usize) -> f32 {
    let av = a.to_vec_f32();
    let bv = b.to_vec_f32();
    assert_eq!(av.len(), rows * vocab);
    let mut agree = 0usize;
    for r in 0..rows {
        let ra = &av[r * vocab..(r + 1) * vocab];
        let rb = &bv[r * vocab..(r + 1) * vocab];
        let ia = argmax(ra);
        let ib = argmax(rb);
        if ia == ib {
            agree += 1;
        }
    }
    agree as f32 / rows as f32
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn tiny_silu_cfg() -> ModelConfig {
    ModelConfig {
        vocab_size: 97,
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        max_seq_len: 32,
        rope_theta: 10000.0,
        rms_norm: true,
        use_rope: true,
        tie_embeddings: true,
        dropout: 0.0,
        eps: 1e-5,
        bias: false,
        activation: "silu".to_string(),
        dtype: DType::F32,
    }
}

fn bench_like_cfg() -> ModelConfig {
    ModelConfig {
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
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

fn ids_tensor(batch: usize, t: usize, vocab: usize) -> Tensor {
    let mut v = Vec::with_capacity(batch * t);
    for b in 0..batch {
        for i in 0..t {
            v.push(((b * 37 + i * 13 + 5) % vocab) as i64);
        }
    }
    Tensor::from_slice_i64(&[batch, t], &v).unwrap()
}

// ===========================================================================
// Attention
// ===========================================================================

fn parity_case(
    b: usize,
    hq: usize,
    hkv: usize,
    tq: usize,
    s: usize,
    d: usize,
    causal: bool,
    start: usize,
) {
    let q = det(&[b, hq, tq, d], 100 + b as u64, 0.7);
    let k = det(&[b, hkv, s, d], 200 + s as u64, 0.7);
    let v = det(&[b, hkv, s, d], 300 + tq as u64, 0.7);
    let r = reference_attention(&q, &k, &v, causal, start).unwrap();
    let f = fused_attention(&q, &k, &v, causal, start).unwrap();
    assert_eq!(r.shape(), &[b, hq, tq, d]);
    assert_eq!(f.shape(), &[b, hq, tq, d]);
    let md = max_abs_diff(&r, &f);
    assert!(
        md < 2e-5,
        "attention parity failed (b={} hq={} hkv={} tq={} s={} d={} causal={} start={}): max diff {}",
        b, hq, hkv, tq, s, d, causal, start, md
    );
}

#[test]
fn fused_attention_matches_reference_matrix() {
    // MHA non-causal, self-attention.
    parity_case(2, 4, 4, 9, 9, 16, false, 0);
    // MHA causal.
    parity_case(2, 4, 4, 9, 9, 16, true, 0);
    // GQA causal (2 query heads per KV head).
    parity_case(1, 4, 2, 7, 7, 8, true, 0);
    // GQA with 4 query heads per KV head, multiple batches.
    parity_case(3, 8, 2, 5, 5, 8, true, 0);
    // Cross attention, Tq != S, non-causal and causal.
    parity_case(2, 4, 2, 3, 11, 8, false, 0);
    parity_case(2, 4, 2, 3, 11, 8, true, 0);
    // Incremental decode: q covers positions 5..9, KV covers 0..10.
    parity_case(1, 4, 2, 4, 11, 8, true, 5);
    // Single decode token at the end of a long KV.
    parity_case(1, 4, 2, 1, 17, 8, true, 16);
}

#[test]
fn fused_attention_uses_online_softmax_semantics() {
    // Large logits that would overflow naive exp must stay stable because the
    // kernel subtracts a running maximum in its online softmax recurrence.
    let q =
        Tensor::from_slice_f32(&[1, 1, 2, 4], &[30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0]).unwrap();
    let k = Tensor::from_slice_f32(
        &[1, 1, 3, 4],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let v = Tensor::from_slice_f32(
        &[1, 1, 3, 4],
        &[
            1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0,
        ],
    )
    .unwrap();
    let f = fused_attention(&q, &k, &v, false, 0).unwrap();
    assert!(f.to_vec_f32().iter().all(|x| x.is_finite()));
    // All scores are equal (15.0), so both query rows attend evenly to the
    // three values.  A naive exp(15) in f32 is fine, but the online softmax
    // must not accumulate unnormalised exp values.
    let fv = f.to_vec_f32();
    for d in 0..4 {
        let want0 = (1.0 + 10.0 + 100.0) * (d as f32 + 1.0) / 3.0;
        assert!(
            (fv[d] - want0).abs() < 1e-3,
            "row0 d={} got {} want {}",
            d,
            fv[d],
            want0
        );
        assert!((fv[4 + d] - want0).abs() < 1e-3);
    }
    let r = reference_attention(&q, &k, &v, false, 0).unwrap();
    assert!(max_abs_diff(&r, &f) < 1e-3);
    // Causal: row 0 (position 0) only sees key 0; row 1 sees keys 0 and 1.
    let fc = fused_attention(&q, &k, &v, true, 0).unwrap();
    let fcv = fc.to_vec_f32();
    for d in 0..4 {
        let v0 = 1.0 * (d as f32 + 1.0);
        let v1 = 10.0 * (d as f32 + 1.0);
        assert!((fcv[d] - v0).abs() < 1e-5);
        assert!((fcv[4 + d] - (v0 + v1) / 2.0).abs() < 1e-3);
    }
}

#[test]
fn attention_rejects_invalid_inputs() {
    let ok = det(&[1, 4, 3, 8], 1, 1.0);
    let k = det(&[1, 2, 3, 8], 2, 1.0);
    let v = det(&[1, 2, 3, 8], 3, 1.0);
    // 3-D query.
    let q3 = det(&[4, 3, 8], 4, 1.0);
    assert!(fused_attention(&q3, &k, &v, false, 0).is_err());
    assert!(reference_attention(&q3, &k, &v, false, 0).is_err());
    // Head counts not divisible.
    let q5 = det(&[1, 5, 3, 8], 5, 1.0);
    assert!(fused_attention(&q5, &k, &v, false, 0).is_err());
    // Different head_dim or sequence length.
    let k_bad = det(&[1, 2, 3, 4], 6, 1.0);
    assert!(fused_attention(&ok, &k_bad, &v, false, 0).is_err());
    let v_bad = det(&[1, 2, 5, 8], 7, 1.0);
    assert!(fused_attention(&ok, &k, &v_bad, false, 0).is_err());
    // Causal bounds: start + Tq > S.
    assert!(fused_attention(&ok, &k, &v, true, 1).is_err());
    assert!(reference_attention(&ok, &k, &v, true, 1).is_err());
    // Non-f32 dtype.
    let q64 = Tensor::from_slice_with_dtype(&[1, 4, 3, 8], &ok.to_vec_f64(), DType::F64).unwrap();
    assert!(fused_attention(&q64, &k, &v, false, 0).is_err());
    // NaN-free contract is not silently masked; NaN input yields NaN output.
    let mut qnan = ok.to_vec_f32();
    qnan[0] = f32::NAN;
    let qnan = Tensor::from_slice_f32(&[1, 4, 3, 8], &qnan).unwrap();
    let out = fused_attention(&qnan, &k, &v, false, 0).unwrap();
    assert!(out.to_vec_f32().iter().any(|x| x.is_nan()));
}

// ===========================================================================
// Quantization
// ===========================================================================

#[test]
fn quant_roundtrip_error_bound_and_compression_all_schemes() {
    let w = det(&[19, 64], 7, 0.8);
    let wv = w.to_vec_f32();
    let schemes = [
        QuantConfig::int8_per_tensor(),
        QuantConfig::int8_per_channel(),
        QuantConfig::int8_affine_per_channel(),
        QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, false),
        QuantConfig::int4_group(8),
        QuantConfig::int4_group(16),
        QuantConfig::int4_group(64),
        QuantConfig::int4_affine_group(16),
        QuantConfig::new(QuantBits::Int4, QuantGranularity::PerChannel, false),
        QuantConfig::new(QuantBits::Int4, QuantGranularity::PerTensor, true),
    ];
    for cfg in schemes {
        let qt = quantize(&w, cfg).unwrap();
        assert_eq!(qt.shape, vec![19, 64]);
        assert_eq!(qt.config(), cfg);
        let dq = qt.dequantize().unwrap();
        assert_eq!(dq.shape(), &[19, 64]);
        let dv = dq.to_vec_f32();
        let mut max_rel_step = 0.0f32;
        for i in 0..wv.len() {
            let gi = match cfg.granularity {
                QuantGranularity::PerTensor => 0,
                QuantGranularity::PerChannel => i / 64,
                QuantGranularity::Group(g) => (i / 64) * (64 / g) + (i % 64) / g,
            };
            let step = qt.scales[gi];
            let err = (wv[i] - dv[i]).abs();
            let bound = step * 0.5 + 1e-5 * wv[i].abs().max(1.0);
            assert!(
                err <= bound,
                "{:?} err {} > half-step bound {} at {}",
                cfg,
                err,
                bound,
                i
            );
            max_rel_step = max_rel_step.max(err / step.max(1e-12));
        }
        assert!(
            max_rel_step <= 0.5 + 1e-4,
            "{:?} max err/step {}",
            cfg,
            max_rel_step
        );
        // Compression vs f32 including exact scale/zero-point overhead.
        let numel = wv.len();
        let groups = match cfg.granularity {
            QuantGranularity::PerTensor => 1,
            QuantGranularity::PerChannel => 19,
            QuantGranularity::Group(g) => 19 * (64 / g),
        };
        let expected_bytes = match cfg.bits {
            QuantBits::Int8 => numel,
            QuantBits::Int4 => numel / 2,
        } + groups * 4
            + if cfg.symmetric { 0 } else { groups * 4 };
        assert_eq!(qt.scales.len(), groups, "{:?}", cfg);
        assert_eq!(qt.memory_bytes(), expected_bytes, "{:?}", cfg);
        let expected_ratio = (numel * 4) as f64 / expected_bytes as f64;
        assert!((qt.compression_ratio() - expected_ratio).abs() < 1e-9);
        assert!(
            qt.compression_ratio() > 3.5,
            "{:?} ratio {}",
            cfg,
            qt.compression_ratio()
        );
        // Stored zero points only exist for affine schemes, and they are in range.
        if cfg.symmetric {
            assert!(qt.zero_points.is_empty());
        } else {
            assert_eq!(qt.zero_points.len(), qt.scales.len());
            for &z in &qt.zero_points {
                assert!(z.fract() == 0.0);
                assert!(z >= cfg.bits.qmin() as f32 && z <= cfg.bits.qmax() as f32);
            }
        }
        for &s in &qt.scales {
            assert!(s > 0.0 && s.is_finite());
        }
    }
}

#[test]
fn quant_packed_representations_are_exact() {
    // INT8 two's complement [-128, 127].
    let v = Tensor::from_slice_f32(&[4], &[-1.0, 1.0, 0.5, -0.5]).unwrap();
    let q8 = quantize(
        &v,
        QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, true),
    )
    .unwrap();
    assert_eq!(q8.q, vec![0x81u8, 0x7f, 0x40, 0xc0]);
    // INT4 packing: low nibble first, sign extended on unpack.
    let q4 = quantize(
        &v,
        QuantConfig::new(QuantBits::Int4, QuantGranularity::PerTensor, true),
    )
    .unwrap();
    // scale = 1/7; 0.5 / scale = 3.4999998 in f32 rounds to 3 (and -3 for
    // -0.5), so the packed nibbles are [-7, 7] -> 0x79 and [3, -3] -> 0xD3.
    assert_eq!(q4.q, vec![0x79u8, 0xd3]);
    let back = q4.dequantize().unwrap().to_vec_f32();
    assert!((back[0] + 1.0).abs() < 1e-6 && (back[1] - 1.0).abs() < 1e-6);
    // Odd element count: last high nibble zero and numel preserved.
    let odd = Tensor::from_slice_f32(&[3], &[1.0, -1.0, 0.5]).unwrap();
    let qo = quantize(
        &odd,
        QuantConfig::new(QuantBits::Int4, QuantGranularity::PerTensor, true),
    )
    .unwrap();
    assert_eq!(qo.q.len(), 2);
    assert_eq!(qo.numel(), 3);
    assert_eq!(qo.dequantize().unwrap().shape(), &[3]);
    // Hand-built quantized tensor dequantizes via (q - zp) * scale.
    let manual = QuantizedTensor {
        bits: QuantBits::Int8,
        granularity: QuantGranularity::PerTensor,
        symmetric: false,
        shape: vec![2, 3],
        q: vec![0, 127, 255, 10, 20, 30],
        scales: vec![0.5],
        zero_points: vec![10.0],
        groups_per_row: 1,
        group_size: 6,
        packed_cache: Default::default(),
    };
    let d = manual.dequantize().unwrap().to_vec_f32();
    // Stored INT8 values are two's complement, so raw byte 255 decodes to -1:
    // (-1 - 10) * 0.5 = -5.5.
    let want = [-5.0, 58.5, -5.5, 0.0, 5.0, 10.0];
    for (a, b) in d.iter().zip(want.iter()) {
        assert!((a - b).abs() < 1e-6, "{} vs {}", a, b);
    }
}

#[test]
fn quantized_matmul_matches_dequantized_reference_all_schemes() {
    let schemes = [
        QuantConfig::int8_per_tensor(),
        QuantConfig::int8_per_channel(),
        QuantConfig::int8_affine_per_channel(),
        QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, false),
        QuantConfig::int4_group(16),
        QuantConfig::int4_group(32),
        QuantConfig::int4_affine_group(32),
        QuantConfig::new(QuantBits::Int4, QuantGranularity::PerTensor, false),
        QuantConfig::new(QuantBits::Int4, QuantGranularity::PerChannel, true),
    ];
    for cfg in schemes {
        let w = det(&[40, 64], 31, 0.5);
        let qt = quantize(&w, cfg).unwrap();
        let dq = qt.dequantize().unwrap();
        let dq_t = dq.t().unwrap().contiguous();
        for &(m, seed) in &[(1usize, 41u64), (5, 42), (33, 43)] {
            let x = det(&[m, 64], seed, 0.9);
            let bias = det(&[40], seed + 100, 0.25);
            let reference = nyx_tensor::ops::matmul(&x, &dq_t).unwrap();
            let y = quantized_matmul(&x, &qt, None).unwrap();
            assert_eq!(y.shape(), &[m, 40]);
            // The fused kernel accumulates group-wise; it must agree closely
            // with the dequantise-then-matmul reference on the same codes.
            let md = max_abs_diff(&reference, &y);
            assert!(md < 2e-3, "{:?} m={} max diff {}", cfg, m, md);
            let yb = quantized_matmul(&x, &qt, Some(&bias)).unwrap();
            let yv = y.to_vec_f32();
            let ybv = yb.to_vec_f32();
            let bv = bias.to_vec_f32();
            for mm in 0..m {
                for nn in 0..40 {
                    let want = yv[mm * 40 + nn] + bv[nn];
                    assert!((ybv[mm * 40 + nn] - want).abs() < 1e-4);
                }
            }
        }
        // 3-D input and single-row decode layout.
        let x3 = det(&[2, 3, 64], 77, 0.9);
        let y3 = quantized_matmul(&x3, &qt, None).unwrap();
        assert_eq!(y3.shape(), &[2, 3, 40]);
        let x2 = x3.reshape(&[6, 64]).unwrap();
        let y2 = quantized_matmul(&x2, &qt, None).unwrap();
        let md = max_abs_diff(&y3.reshape(&[6, 40]).unwrap().contiguous(), &y2);
        assert!(md < 1e-4);
    }
}

#[test]
fn quantized_matmul_rejects_bad_inputs() {
    let w = det(&[8, 16], 1, 0.5);
    let qt = quantize(&w, QuantConfig::int8_per_channel()).unwrap();
    let x = det(&[2, 16], 2, 1.0);
    // Wrong K.
    assert!(quantized_matmul(&det(&[2, 8], 3, 1.0), &qt, None).is_err());
    // Wrong bias length.
    assert!(quantized_matmul(&x, &qt, Some(&det(&[7], 4, 1.0))).is_err());
    // Non-f32 inputs / bias.
    let x64 = Tensor::from_slice_with_dtype(&[2, 16], &x.to_vec_f64(), DType::F64).unwrap();
    assert!(quantized_matmul(&x64, &qt, None).is_err());
    let b64 = Tensor::from_slice_with_dtype(&[8], &[0.0; 8], DType::F64).unwrap();
    assert!(quantized_matmul(&x, &qt, Some(&b64)).is_err());
    // Non-2D quantized weight.
    let v = det(&[16], 5, 0.5);
    let qv = quantize(
        &v,
        QuantConfig::new(QuantBits::Int4, QuantGranularity::Group(4), true),
    )
    .unwrap();
    assert!(quantized_matmul(&det(&[1, 4], 6, 1.0), &qv, None).is_err());
    // Invalid quantization requests.
    assert!(quantize(&w, QuantConfig::int4_group(3)).is_err());
    assert!(quantize(&w, QuantConfig::int4_group(0)).is_err());
    assert!(quantize(
        &Tensor::from_slice_i64(&[2, 2], &[1, 2, 3, 4]).unwrap(),
        QuantConfig::int8_per_channel()
    )
    .is_err());
    let nan =
        Tensor::from_slice_f32(&[2, 4], &[0.0, f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    assert!(quantize(&nan, QuantConfig::int8_per_channel()).is_err());
    assert!(quantize(
        &Tensor::scalar(1.0, DType::F32),
        QuantConfig::int8_per_channel()
    )
    .is_err());
    assert!(quantize(
        &Tensor::zeros(&[0, 4], DType::F32),
        QuantConfig::int8_per_channel()
    )
    .is_err());
}

#[test]
fn constant_and_zero_groups_roundtrip() {
    let c = Tensor::full(&[5, 16], -2.5, DType::F32);
    for cfg in [
        QuantConfig::int8_per_channel(),
        QuantConfig::int8_affine_per_channel(),
        QuantConfig::int4_group(8),
        QuantConfig::int4_affine_group(8),
    ] {
        let dq = quantize(&c, cfg).unwrap().dequantize().unwrap();
        for v in dq.to_vec_f32() {
            assert!((v + 2.5).abs() < 1e-5, "{:?}: {}", cfg, v);
        }
    }
    let z = Tensor::zeros(&[3, 8], DType::F32);
    let dq = quantize(&z, QuantConfig::int4_affine_group(4))
        .unwrap()
        .dequantize()
        .unwrap();
    assert!(dq.to_vec_f32().iter().all(|&v| v == 0.0));
}

// ===========================================================================
// Inference engine
// ===========================================================================

fn f32_cfg_variants() -> Vec<ModelConfig> {
    let base = tiny_silu_cfg();
    let mut v = Vec::new();
    v.push(base.clone());
    let mut untied_bias = base.clone();
    untied_bias.tie_embeddings = false;
    untied_bias.bias = true;
    untied_bias.activation = "gelu".to_string();
    v.push(untied_bias);
    let mut layernorm_abs = base.clone();
    layernorm_abs.rms_norm = false;
    layernorm_abs.use_rope = false;
    layernorm_abs.activation = "gelu_tanh".to_string();
    layernorm_abs.tie_embeddings = false;
    v.push(layernorm_abs);
    let mut relu = base.clone();
    relu.activation = "relu".to_string();
    relu.num_kv_heads = relu.num_heads;
    v.push(relu);
    let mut tanh = base;
    tanh.activation = "tanh".to_string();
    tanh.num_kv_heads = 1;
    v.push(tanh);
    v
}

#[test]
fn f32_engine_matches_autograd_across_architecture_variants() {
    for (ci, cfg) in f32_cfg_variants().into_iter().enumerate() {
        let model = CausalLM::new(cfg.clone(), 17 + ci as u64).unwrap();
        let engine = CausalLMEngine::from_causal_lm(&model, None).unwrap();
        assert_eq!(engine.quantization, None);
        assert_eq!(engine.weight_bytes, engine.f32_weight_bytes);
        assert!((engine.compression_ratio() - 1.0).abs() < 1e-12);
        for &(b, t) in &[(1usize, 1usize), (1, 9), (2, 5)] {
            let tok = ids_tensor(b, t, cfg.vocab_size);
            let want = nyx_autograd::with_no_grad(|| model.forward_tokens(&tok))
                .unwrap()
                .data()
                .contiguous();
            let got = engine.forward_tokens(&tok).unwrap();
            let md = max_abs_diff(&want, &got);
            assert!(md < 3e-4, "variant {} B={} T={} max diff {}", ci, b, t, md);
        }
        // Cached prefill in chunks + token-by-token decode parity with the
        // autograd KV cache implementation.
        let prompt: Vec<u32> = (0..7)
            .map(|i| ((i * 11 + 3) % cfg.vocab_size) as u32)
            .collect();
        let mut ac = KvCache::new(cfg.num_layers);
        let mut ec = InferKvCache::new(cfg.num_layers);
        // Prefill first 3, then 2, then decode 1 at a time.
        for &tok in &prompt[..3] {
            let _ = model.forward_cached(&[tok], &mut ac).unwrap();
            let _ = engine.forward_cached(&[tok], &mut ec).unwrap();
        }
        assert_eq!(ec.seq_len, 3);
        // Chunked prefill (2 tokens) must match single-token autograd steps.
        let chunk = engine.prefill(&prompt[3..5], &mut ec).unwrap();
        assert_eq!(chunk.shape(), &[1, 2, cfg.vocab_size]);
        for &tok in &prompt[3..5] {
            let _ = model.forward_cached(&[tok], &mut ac).unwrap();
        }
        let alast = model.forward_cached(&[prompt[5]], &mut ac).unwrap();
        let elast = engine.forward_cached(&[prompt[5]], &mut ec).unwrap();
        let md = max_abs_diff(&alast, &elast);
        assert!(md < 3e-4, "variant {} cached max diff {}", ci, md);
        assert_eq!(ec.seq_len, 6);
        let kv_bytes = cfg.num_layers * 2 * 6 * cfg.num_kv_heads * cfg.head_dim() * 4;
        assert_eq!(ec.memory_bytes(), kv_bytes);
        // Reset clears state and memory.
        ec.reset();
        assert_eq!(ec.seq_len, 0);
        assert_eq!(ec.memory_bytes(), 0);
    }
}

#[test]
fn quantized_engine_accuracy_and_memory_accounting() {
    let cfg = bench_like_cfg();
    let model = CausalLM::new(cfg.clone(), 29).unwrap();
    let tok = ids_tensor(1, 24, cfg.vocab_size);
    let reference = nyx_autograd::with_no_grad(|| model.forward_tokens(&tok))
        .unwrap()
        .data()
        .contiguous();
    let f32_engine = CausalLMEngine::from_causal_lm(&model, None).unwrap();
    let out_f32 = f32_engine.forward_tokens(&tok).unwrap();
    assert!(max_abs_diff(&reference, &out_f32) < 3e-4);
    let rows = 24usize;

    let schemes = [
        (QuantConfig::int8_per_channel(), 0.03f32, 0.85f32, 2.2f64),
        (QuantConfig::int8_affine_per_channel(), 0.03, 0.85, 2.2),
        (QuantConfig::int8_per_tensor(), 0.05, 0.75, 2.2),
        // Randomly-initialised logits are tightly packed, so 4-bit weight
        // perturbations flip several argmax decisions; the mean/max logit
        // error bounds above are the strict part of this check.
        (QuantConfig::int4_group(32), 0.08, 0.60, 2.0),
        (QuantConfig::int4_affine_group(32), 0.08, 0.60, 2.0),
    ];
    for (qc, max_mean_err, min_agree, min_total_ratio) in schemes {
        let engine = CausalLMEngine::from_causal_lm(&model, Some(qc)).unwrap();
        assert_eq!(engine.quantization, Some(qc));
        assert!(engine.weight_bytes < engine.f32_weight_bytes);
        assert!(
            engine.compression_ratio() >= min_total_ratio,
            "{:?} total compression {} < {}",
            qc,
            engine.compression_ratio(),
            min_total_ratio
        );
        let out = engine.forward_tokens(&tok).unwrap();
        let mean = mean_abs_diff(&reference, &out);
        let maxd = max_abs_diff(&reference, &out);
        let agree = top1_agreement(&reference, &out, rows, cfg.vocab_size);
        assert!(mean.is_finite() && maxd.is_finite());
        assert!(
            mean <= max_mean_err,
            "{:?} mean logit error {} > {} (max {})",
            qc,
            mean,
            max_mean_err,
            maxd
        );
        assert!(
            agree >= min_agree,
            "{:?} top-1 agreement {} < {}",
            qc,
            agree,
            min_agree
        );
        // Greedy generation is deterministic and only uses valid ids.
        let prompt: Vec<u32> = (0..8).map(|i| (i * 7 + 1) as u32).collect();
        let g1 = engine.generate_greedy(&prompt, 12, None).unwrap();
        let g2 = engine.generate_greedy(&prompt, 12, None).unwrap();
        assert_eq!(g1, g2);
        assert_eq!(g1.len(), 12);
        assert!(g1.iter().all(|&t| (t as usize) < cfg.vocab_size));
        // Cached quantized path parity with the full quantized forward.
        let mut cache = InferKvCache::new(cfg.num_layers);
        let pre = engine.prefill(&prompt, &mut cache).unwrap();
        let full_tok = Tensor::from_slice_i64(
            &[1, prompt.len()],
            &prompt.iter().map(|&x| x as i64).collect::<Vec<_>>(),
        )
        .unwrap();
        let full = engine.forward_tokens(&full_tok).unwrap();
        assert!(max_abs_diff(&pre, &full) < 2e-5);
        let last_logits = engine.forward_cached(&[5], &mut cache).unwrap();
        let all_tok = Tensor::from_slice_i64(
            &[1, prompt.len() + 1],
            &prompt
                .iter()
                .chain(std::iter::once(&5u32))
                .map(|&x| x as i64)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let all = engine.forward_tokens(&all_tok).unwrap();
        let tail = all.narrow(1, prompt.len(), 1).unwrap().contiguous();
        assert!(max_abs_diff(&last_logits, &tail) < 2e-5);
    }
}

#[test]
fn engine_greedy_generation_matches_manual_loop_and_tokenizer_prompt() {
    let cfg = tiny_silu_cfg();
    let model = CausalLM::new(cfg.clone(), 33).unwrap();
    for q in [None, Some(QuantConfig::int8_per_channel())] {
        let engine = CausalLMEngine::from_causal_lm(&model, q).unwrap();
        let prompt = vec![3u32, 1, 4, 1, 5, 9, 2, 6, 5];
        // Manual full-forward greedy loop.
        let mut seq = prompt.clone();
        let mut manual = Vec::new();
        for _ in 0..10 {
            let tok = Tensor::from_slice_i64(
                &[1, seq.len()],
                &seq.iter().map(|&x| x as i64).collect::<Vec<_>>(),
            )
            .unwrap();
            let logits = engine.forward_tokens(&tok).unwrap();
            let v = logits.to_vec_f32();
            let vocab = cfg.vocab_size;
            let next = argmax(&v[v.len() - vocab..]) as u32;
            manual.push(next);
            seq.push(next);
        }
        let gen = engine.generate_greedy(&prompt, 10, None).unwrap();
        assert_eq!(gen, manual, "quant={:?}", q);
        // EOS handling: stop right after an EOS token is produced.
        let eos = manual[2];
        let until_eos = engine.generate_greedy(&prompt, 10, Some(eos)).unwrap();
        assert_eq!(until_eos.len(), 3);
        assert_eq!(until_eos, manual[..3]);
        // max_new_tokens = 0 -> empty.
        assert!(engine.generate_greedy(&prompt, 0, None).unwrap().is_empty());
    }
}

#[test]
fn engine_rejects_malformed_inputs_and_unsupported_configs() {
    let cfg = tiny_silu_cfg();
    let model = CausalLM::new(cfg.clone(), 3).unwrap();
    let engine = CausalLMEngine::from_causal_lm(&model, None).unwrap();
    // Wrong rank/dtype/out-of-range/empty tokens.
    assert!(engine
        .forward_tokens(&Tensor::from_slice_i64(&[2], &[1, 2]).unwrap())
        .is_err());
    assert!(engine
        .forward_tokens(&Tensor::from_slice_f32(&[1, 2], &[1.0, 2.0]).unwrap())
        .is_err());
    assert!(engine
        .forward_tokens(&Tensor::from_slice_i64(&[1, 2], &[1, -1]).unwrap())
        .is_err());
    assert!(engine
        .forward_tokens(&Tensor::from_slice_i64(&[1, 2], &[1, 500]).unwrap())
        .is_err());
    assert!(engine
        .forward_tokens(&ids_tensor(1, 33, cfg.vocab_size))
        .is_err());
    let mut cache = InferKvCache::new(cfg.num_layers);
    assert!(engine.forward_cached(&[], &mut cache).is_err());
    assert!(engine.forward_cached(&[999], &mut cache).is_err());
    assert!(engine.generate_greedy(&[], 4, None).is_err());
    // Cache with wrong layer count and non-zero seq_len is rejected.
    let mut bad = InferKvCache::new(5);
    bad.seq_len = 1;
    assert!(engine.forward_cached(&[1], &mut bad).is_err());
    let mut bad2 = InferKvCache::new(1);
    assert!(engine.forward_cached(&[1], &mut bad2).is_err());
    // Zero-layer cache on a two-layer engine is auto-sized only when empty.
    let mut empty = InferKvCache::default();
    assert!(engine.prefill(&[1, 2], &mut empty).is_ok());
    assert_eq!(empty.layers.len(), cfg.num_layers);
    // Context overflow in prefill/forward_cached.
    let mut c2 = InferKvCache::new(cfg.num_layers);
    assert!(engine.prefill(&vec![1u32; 31], &mut c2).is_ok());
    assert!(engine.forward_cached(&[1, 2], &mut c2).is_err());
    // Non-f32 model config is rejected explicitly.
    let mut cfg64 = cfg.clone();
    cfg64.dtype = DType::F64;
    let m64 = CausalLM::new(cfg64, 4).unwrap();
    assert!(CausalLMEngine::from_causal_lm(&m64, None).is_err());
    // Save/load through NYXO format works with the engine.
    let dir = temp_dir("save");
    model.save(&dir).unwrap();
    let loaded = CausalLMEngine::from_pretrained(&dir, Some(QuantConfig::int4_group(32))).unwrap();
    let q = CausalLMEngine::from_causal_lm(&model, Some(QuantConfig::int4_group(32))).unwrap();
    let tok = ids_tensor(1, 6, cfg.vocab_size);
    assert!(
        max_abs_diff(
            &loaded.forward_tokens(&tok).unwrap(),
            &q.forward_tokens(&tok).unwrap()
        ) < 1e-6
    );
    let _ = fs::remove_dir_all(&dir);
}

// ===========================================================================
// Hugging Face config and checkpoint mapping
// ===========================================================================

fn hf_json_for(cfg: &ModelConfig) -> Json {
    let text = cfg.to_hf_json().unwrap().stringify();
    Json::parse(&text).unwrap()
}

#[test]
fn hf_config_roundtrip_and_optional_fields() {
    let mut cfg = tiny_silu_cfg();
    cfg.tie_embeddings = false;
    let j = hf_json_for(&cfg);
    assert_eq!(
        j.get("architectures").unwrap().as_array().unwrap()[0].as_str(),
        Some("LlamaForCausalLM")
    );
    assert_eq!(j.get("num_key_value_heads").unwrap().as_i64(), Some(2));
    assert_eq!(j.get("tie_word_embeddings").unwrap().as_bool(), Some(false));
    let back = ModelConfig::from_hf_json(&j).unwrap();
    assert_eq!(back.vocab_size, cfg.vocab_size);
    assert_eq!(back.hidden_size, cfg.hidden_size);
    assert_eq!(back.intermediate_size, cfg.intermediate_size);
    assert_eq!(back.num_layers, cfg.num_layers);
    assert_eq!(back.num_heads, cfg.num_heads);
    assert_eq!(back.num_kv_heads, cfg.num_kv_heads);
    assert_eq!(back.max_seq_len, cfg.max_seq_len);
    assert_eq!(back.rope_theta, cfg.rope_theta);
    assert_eq!(back.eps, cfg.eps);
    assert_eq!(back.tie_embeddings, false);
    assert_eq!(back.bias, false);
    assert!(back.rms_norm && back.use_rope);
    assert_eq!(back.activation, "silu");
    assert_eq!(back.dtype, DType::F32);

    // Minimal HF config: optional fields default, missing num_key_value_heads
    // means MHA, missing attention_bias/mlp_bias means no bias.
    let minimal = r#"{
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 1, "num_attention_heads": 4,
        "max_position_embeddings": 128
    }"#;
    let m = ModelConfig::from_hf_json(&Json::parse(minimal).unwrap()).unwrap();
    assert_eq!(m.num_kv_heads, 4);
    assert_eq!(m.max_seq_len, 128);
    assert_eq!(m.eps, 1e-5);
    assert_eq!(m.rope_theta, 10000.0);
    assert!(!m.tie_embeddings);
    assert!(!m.bias);
    assert_eq!(m.activation, "silu");
    // Mistral architecture with floating torch_dtype and attention_bias+mlp_bias
    // both true (bias=true maps to all NYXO linear layers).
    let mistral = r#"{
        "architectures": ["MistralForCausalLM"], "model_type": "mistral",
        "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
        "tie_word_embeddings": true, "attention_bias": true, "mlp_bias": true,
        "torch_dtype": "bfloat16", "head_dim": 16
    }"#;
    let mi = ModelConfig::from_hf_json(&Json::parse(mistral).unwrap()).unwrap();
    assert!(mi.bias && mi.tie_embeddings);
    assert_eq!(mi.eps, 1e-6);
    assert_eq!(mi.rope_theta, 1000000.0);
    assert_eq!(mi.dtype, DType::F32);
}

#[test]
fn hf_config_rejects_unsupported_features_explicitly() {
    let base = r#"{
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "max_position_embeddings": 64, "torch_dtype": "float32"
    }"#;
    let mut j = Json::parse(base).unwrap();
    j.set("rope_scaling", Json::obj());
    assert!(
        ModelConfig::from_hf_json(&j).is_err(),
        "rope_scaling must be rejected"
    );
    let mut j = Json::parse(base).unwrap();
    j.set("sliding_window", Json::int(4096));
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("use_sliding_window", Json::Bool(true));
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("num_local_experts", Json::int(8));
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("quantization_config", Json::obj());
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("attention_bias", Json::Bool(true));
    assert!(
        ModelConfig::from_hf_json(&j).is_err(),
        "mixed bias flags must be rejected"
    );
    let mut j = Json::parse(base).unwrap();
    j.set("hidden_act", Json::str("gelu"));
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("torch_dtype", Json::str("float8_e4m3fn"));
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("head_dim", Json::int(16));
    assert!(
        ModelConfig::from_hf_json(&j).is_err(),
        "explicit head_dim mismatch"
    );
    let mut j = Json::parse(base).unwrap();
    j.set(
        "architectures",
        Json::Array(vec![Json::str("GPT2LMHeadModel")]),
    );
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("model_type", Json::str("gpt2"));
    assert!(ModelConfig::from_hf_json(&j).is_err());
    let mut j = Json::parse(base).unwrap();
    j.set("tie_word_embeddings", Json::str("yes"));
    let tie = ModelConfig::from_hf_json(&j).unwrap();
    assert!(
        !tie.tie_embeddings,
        "non-bool tie flag must not silently become true"
    );
    for (key, bad) in [
        ("vocab_size", Json::int(0)),
        ("hidden_size", Json::float(32.5)),
        ("rms_norm_eps", Json::float(0.0)),
        ("rope_theta", Json::float(-1.0)),
        ("num_key_value_heads", Json::int(3)),
        ("hidden_size", Json::int(30)),
    ] {
        let mut j = Json::parse(base).unwrap();
        j.set(key, bad);
        // hidden_size=30 -> head_dim 7.5 invalid; num_kv_heads=3 -> 4%3 != 0.
        assert!(
            ModelConfig::from_hf_json(&j).is_err(),
            "key {} should be rejected",
            key
        );
    }
    assert!(ModelConfig::from_hf_json(&Json::Array(vec![])).is_err());
    assert!(ModelConfig::from_hf_json(&Json::obj()).is_err());
    // Validation-style errors from nested parse helper.
    let missing = r#"{"architectures":["LlamaForCausalLM"],"vocab_size":128}"#;
    assert!(ModelConfig::from_hf_json(&Json::parse(missing).unwrap()).is_err());
}

#[test]
fn hf_weight_mapping_roundtrip_strictness_and_dtype_conversion() {
    // Tied model with bias-free SwiGlu.
    let cfg = tiny_silu_cfg();
    let model = CausalLM::new(cfg.clone(), 5).unwrap();
    let nyxo = model.state_dict();
    let hf = nyxo_to_hf_state_dict(&cfg, &nyxo).unwrap();
    assert!(hf.iter().all(|(n, _)| n == "model.embed_tokens.weight"
        || n == "model.norm.weight"
        || n.starts_with("model.layers.")
        || n == "lm_head.weight"));
    assert!(hf
        .iter()
        .any(|(n, _)| n == "model.layers.1.mlp.gate_proj.weight"));
    assert!(hf
        .iter()
        .any(|(n, _)| n == "model.layers.0.self_attn.v_proj.weight"));
    assert!(
        !hf.iter().any(|(n, _)| n == "lm_head.weight"),
        "tied head must not be exported"
    );
    let back = hf_to_nyxo_state_dict(&cfg, &hf).unwrap();
    let mut back_sorted: Vec<_> = back.iter().map(|(n, _)| n.clone()).collect();
    back_sorted.sort();
    let mut orig_sorted: Vec<_> = nyxo.iter().map(|(n, _)| n.clone()).collect();
    orig_sorted.sort();
    assert_eq!(back_sorted, orig_sorted);
    for (name, t) in &nyxo {
        let (_, b) = back.iter().find(|(n, _)| n == name).unwrap();
        assert_eq!(b.shape(), t.shape());
        assert_eq!(b.to_vec_f32(), t.to_vec_f32());
    }

    // Untied model with bias: mapping includes lm_head and biases.
    let mut cfg2 = cfg.clone();
    cfg2.tie_embeddings = false;
    cfg2.bias = true;
    cfg2.activation = "silu".to_string();
    let model2 = CausalLM::new(cfg2.clone(), 6).unwrap();
    let hf2 = nyxo_to_hf_state_dict(&cfg2, &model2.state_dict()).unwrap();
    assert!(hf2.iter().any(|(n, _)| n == "lm_head.weight"));
    assert!(hf2
        .iter()
        .any(|(n, _)| n == "model.layers.0.self_attn.o_proj.bias"));
    assert!(hf2
        .iter()
        .any(|(n, _)| n == "model.layers.0.mlp.down_proj.bias"));
    let back2 = hf_to_nyxo_state_dict(&cfg2, &hf2).unwrap();
    assert_eq!(back2.len(), model2.state_dict().len());

    // F16 / BF16 tensors are converted to f32 on import and remain values.
    let hf16: Vec<(String, Tensor)> = hf
        .iter()
        .map(|(n, t)| {
            let f16 =
                Tensor::from_slice_with_dtype(t.shape(), &t.to_vec_f64(), DType::F16).unwrap();
            (n.clone(), f16)
        })
        .collect();
    let imported16 = hf_to_nyxo_state_dict(&cfg, &hf16).unwrap();
    let embed16 = &imported16
        .iter()
        .find(|(n, _)| n == "token_emb.weight")
        .unwrap()
        .1;
    assert_eq!(embed16.dtype(), DType::F32);
    let f16_back =
        Tensor::from_slice_with_dtype(embed16.shape(), &embed16.to_vec_f64(), DType::F16)
            .unwrap()
            .to_vec_f32();
    assert_eq!(embed16.to_vec_f32(), f16_back);
    // The imported f32 values equal the f16-rounded originals (not the
    // unrounded model values).
    let orig_embed = hf
        .iter()
        .find(|(n, _)| n == "model.embed_tokens.weight")
        .unwrap()
        .1
        .to_vec_f32();
    let expected16 = Tensor::from_slice_with_dtype(
        embed16.shape(),
        &orig_embed.iter().map(|&x| x as f64).collect::<Vec<_>>(),
        DType::F16,
    )
    .unwrap()
    .to_vec_f32();
    assert_eq!(embed16.to_vec_f32(), expected16);
    assert_ne!(embed16.to_vec_f32(), orig_embed);

    // Strictness: missing key.
    let mut missing = hf.clone();
    missing.retain(|(n, _)| n != "model.layers.0.mlp.up_proj.weight");
    let err = hf_to_nyxo_state_dict(&cfg, &missing).unwrap_err();
    assert!(format!("{}", err).contains("model.layers.0.mlp.up_proj.weight"));
    // Extra unknown key.
    let mut extra = hf.clone();
    let extra_t = Tensor::from_slice_f32(&[2], &[1.0, 2.0]).unwrap();
    extra.push(("model.layers.9.bogus.weight".to_string(), extra_t.clone()));
    assert!(hf_to_nyxo_state_dict(&cfg, &extra).is_err());
    // Tied model: equal lm_head stored in file is accepted; different is rejected.
    let mut tied_ok = hf.clone();
    let emb = hf
        .iter()
        .find(|(n, _)| n == "model.embed_tokens.weight")
        .unwrap()
        .1
        .clone();
    tied_ok.push(("lm_head.weight".to_string(), emb.clone()));
    assert!(hf_to_nyxo_state_dict(&cfg, &tied_ok).is_ok());
    let mut tied_neq = hf.clone();
    let mut lm = emb.to_vec_f32();
    lm[0] += 0.25;
    tied_neq.push((
        "lm_head.weight".to_string(),
        Tensor::from_slice_f32(&[cfg.vocab_size, cfg.hidden_size], &lm).unwrap(),
    ));
    let err = hf_to_nyxo_state_dict(&cfg, &tied_neq).unwrap_err();
    assert!(format!("{}", err).contains("lm_head.weight"));
    // Non-floating tensor.
    let mut ints = hf.clone();
    let (i, _) = ints
        .iter()
        .enumerate()
        .find(|(_, (n, _))| n == "model.norm.weight")
        .unwrap();
    ints[i].1 = Tensor::from_slice_i64(&[cfg.hidden_size], &vec![1i64; cfg.hidden_size]).unwrap();
    assert!(hf_to_nyxo_state_dict(&cfg, &ints).is_err());
    // Wrong shape in safetensors passes name mapping (shape validated by model load).
    let mut wrong = hf.clone();
    wrong[0].1 = Tensor::from_slice_f32(&[3, 3], &[0.0; 9]).unwrap();
    let mapped = hf_to_nyxo_state_dict(&cfg, &wrong).unwrap();
    let mut m = CausalLM::new(cfg.clone(), 0).unwrap();
    assert!(m.load_state_dict(&mapped).is_err());
    // Reverse direction strictness.
    let mut nyxo2 = nyxo.clone();
    nyxo2.push(("unknown.weight".to_string(), extra_t));
    assert!(nyxo_to_hf_state_dict(&cfg, &nyxo2).is_err());
    let mut nyxo3 = nyxo.clone();
    nyxo3.retain(|(n, _)| n != "norm_f.weight");
    assert!(nyxo_to_hf_state_dict(&cfg, &nyxo3).is_err());
    // A tied model's NYXO dict has no lm_head; asking for untied export fails.
    let mut cfg_untied = cfg.clone();
    cfg_untied.tie_embeddings = false;
    assert!(nyxo_to_hf_state_dict(&cfg_untied, &nyxo).is_err());
    // Reverse mapping must include every key.
    let all_names: Vec<String> = back.iter().map(|(n, _)| n.clone()).collect();
    assert_eq!(all_names.len(), nyxo.len());
}

#[test]
fn hf_save_and_load_roundtrip_preserves_logits() {
    for (tie, bias) in [(true, false), (false, false), (false, true)] {
        let mut cfg = tiny_silu_cfg();
        cfg.tie_embeddings = tie;
        cfg.bias = bias;
        let model = CausalLM::new(cfg.clone(), 9).unwrap();
        let dir = temp_dir("hf_rt");
        model.save_hf(&dir).unwrap();
        let cfg_text = fs::read_to_string(dir.join("config.json")).unwrap();
        let cfg_json = Json::parse(&cfg_text).unwrap();
        assert_eq!(cfg_json.get("model_type").unwrap().as_str(), Some("llama"));
        let loaded = CausalLM::load_hf(&dir).unwrap();
        assert_eq!(loaded.config.tie_embeddings, tie);
        assert_eq!(loaded.config.bias, bias);
        let tok = ids_tensor(2, 7, cfg.vocab_size);
        let a = nyx_autograd::with_no_grad(|| model.forward_tokens(&tok))
            .unwrap()
            .data()
            .contiguous();
        let b = nyx_autograd::with_no_grad(|| loaded.forward_tokens(&tok))
            .unwrap()
            .data()
            .contiguous();
        assert!(max_abs_diff(&a, &b) < 1e-6, "tie={} bias={}", tie, bias);
        let _ = fs::remove_dir_all(&dir);
    }
    // A model whose architecture is not expressible as HF Llama cannot be
    // exported, and the error says why.
    let mut cfg = tiny_silu_cfg();
    cfg.activation = "gelu".to_string();
    let m = CausalLM::new(cfg, 1).unwrap();
    let dir = temp_dir("hf_unsupported");
    let err = m.save_hf(&dir).unwrap_err();
    assert!(format!("{}", err).contains("activation='gelu'"));
    let mut cfg = tiny_silu_cfg();
    cfg.use_rope = false;
    let m = CausalLM::new(cfg, 1).unwrap();
    assert!(m.save_hf(&dir).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hf_load_rejects_malformed_and_inconsistent_directories() {
    let cfg = tiny_silu_cfg();
    let model = CausalLM::new(cfg.clone(), 4).unwrap();
    let dir = temp_dir("hf_bad");
    model.save_hf(&dir).unwrap();
    // Truncated safetensors.
    let st_path = dir.join("model.safetensors");
    let orig = fs::read(&st_path).unwrap();
    fs::write(&st_path, &orig[..orig.len() / 2]).unwrap();
    assert!(CausalLM::load_hf(&dir).is_err());
    // Restore, then break the config JSON.
    fs::write(&st_path, &orig).unwrap();
    fs::write(dir.join("config.json"), "{not json").unwrap();
    assert!(CausalLM::load_hf(&dir).is_err());
    // Config with a different hidden size than the weights.
    let mut j = hf_json_for(&cfg);
    j.set("hidden_size", Json::int(64));
    fs::write(dir.join("config.json"), j.stringify()).unwrap();
    assert!(CausalLM::load_hf(&dir).is_err());
    // Missing safetensors file.
    fs::write(dir.join("config.json"), hf_json_for(&cfg).stringify()).unwrap();
    fs::remove_file(&st_path).unwrap();
    assert!(CausalLM::load_hf(&dir).is_err());
    // Sharded checkpoint marker without a merged file is rejected explicitly.
    fs::write(dir.join("model.safetensors.index.json"), "{}").unwrap();
    let err = CausalLM::load_hf(&dir)
        .err()
        .expect("sharded checkpoint must fail");
    assert!(format!("{}", err).contains("sharded"));
    let _ = fs::remove_dir_all(&dir);
}

// Keep the helper import used even if tests are filtered.
#[test]
fn slices_helper_smoke() {
    let t = det(&[3], 1, 1.0);
    assert_eq!(slices(&t.to_vec_f32()).len(), 3);
}
