mod common;

use std::fs;
use std::path::PathBuf;

use common::{assert_all_finite, assert_close};
use nyx_autograd::Var;
use nyx_json::Json;
use nyx_nn::formats::safetensors;
use nyx_nn::optim::{AdamW, Optimizer};
use nyx_nn::transformer::{CausalLM, KvCache, ModelConfig, RopeCache};
use nyx_nn::{Module, NnError};
use nyx_tensor::{DType, Tensor};

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "nyxo_nn_tr_{}_{}_{}",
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

fn tiny_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 24,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        max_seq_len: 16,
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

fn ids_tensor(shape: &[usize], data: &[i64]) -> Tensor {
    Tensor::from_slice_i64(shape, data).unwrap()
}

#[test]
fn rope_cache_rotation_formula_norm_and_relative_property() {
    let rope = RopeCache::new(4, 8, 10000.0, DType::F64).unwrap();
    // Position 0 is the identity.
    let q = Var::leaf(Tensor::from_slice_f64(&[1, 1, 1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap());
    let out0 = rope.apply(&q, 0).unwrap().data().to_vec_f64();
    assert_close(&out0, &[1.0, 2.0, 3.0, 4.0], 1e-12, "rope at position 0");
    // Position 1 with manual rotation: pair (x0,x2) uses inv_freq[0]=1,
    // pair (x1,x3) uses inv_freq[1]=10000^(-2/4)=0.01.
    let out1 = rope.apply(&q, 1).unwrap().data().to_vec_f64();
    let (c0, s0) = (1.0f64.cos(), 1.0f64.sin());
    let (c1, s1) = ((0.01f64).cos(), (0.01f64).sin());
    let expected = [
        1.0 * c0 - 3.0 * s0,
        2.0 * c1 - 4.0 * s1,
        3.0 * c0 + 1.0 * s0,
        4.0 * c1 + 2.0 * s1,
    ];
    assert_close(&out1, &expected, 1e-12, "rope at position 1");
    // Rotation preserves the norm for any position.
    let qn = q
        .data()
        .to_vec_f64()
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    for pos in 0..8 {
        let o = rope.apply(&q, pos).unwrap().data().to_vec_f64();
        let on = o.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (on - qn).abs() < 1e-12,
            "rope must preserve norm at pos {}",
            pos
        );
    }
    // Relative-position property: <R(p)q, R(p+d)k> depends only on d.
    let seq_q = Var::leaf(
        Tensor::from_slice_f64(
            &[1, 1, 4, 4],
            &[
                1.0, 0.0, 0.5, -1.0, 0.2, 0.3, 0.4, 0.5, -0.5, 0.7, 0.1, 0.9, 0.3, -0.2, 0.8, 0.6,
            ],
        )
        .unwrap(),
    );
    let seq_k = Var::leaf(
        Tensor::from_slice_f64(
            &[1, 1, 4, 4],
            &[
                0.4, -0.3, 0.2, 0.1, 0.9, 0.5, -0.4, 0.2, 0.1, 0.6, 0.3, -0.7, -0.2, 0.8, 0.5, 0.4,
            ],
        )
        .unwrap(),
    );
    let rq0 = rope.apply(&seq_q, 0).unwrap().data().to_vec_f64();
    let rk0 = rope.apply(&seq_k, 0).unwrap().data().to_vec_f64();
    let dot = |a: &[f64], b: &[f64], t: usize| -> f64 {
        (0..4).map(|j| a[t * 4 + j] * b[t * 4 + j]).sum()
    };
    let reference_adjacent = dot(&rq0, &rk0, 1); // q at 0, k at 1
    let rq_late = rope.apply(&seq_q, 4).unwrap().data().to_vec_f64();
    let rk_late = rope.apply(&seq_k, 4).unwrap().data().to_vec_f64();
    let late_adjacent = dot(&rq_late, &rk_late, 1); // q at 4, k at 5
    assert!(
        (reference_adjacent - late_adjacent).abs() < 1e-10,
        "RoPE dot product must be translation invariant: {} vs {}",
        reference_adjacent,
        late_adjacent
    );
    // Different relative distances give different dot products here.
    let reference_same = dot(&rq0, &rk0, 0);
    assert!((reference_adjacent - reference_same).abs() > 1e-4);
    // Odd head_dim / non-positive theta are rejected.
    assert!(RopeCache::new(3, 8, 10000.0, DType::F32).is_err());
    assert!(RopeCache::new(4, 8, 0.0, DType::F32).is_err());
    // Out-of-range positions are a shape error.
    let long = Var::leaf(Tensor::zeros(&[1, 1, 10, 4], DType::F64));
    assert!(matches!(rope.apply(&long, 0), Err(NnError::Shape(_))));
}

#[test]
fn kv_cache_incremental_decoding_matches_full_forward_across_architectures() {
    let variants: Vec<(&str, Box<dyn Fn(&mut ModelConfig)>)> = vec![
        ("rope_gqa_swiglu_rms", Box::new(|_| {})),
        (
            "learned_pos_mha_gelu_layernorm_untied",
            Box::new(|c| {
                c.use_rope = false;
                c.rms_norm = false;
                c.activation = "gelu".to_string();
                c.num_kv_heads = c.num_heads;
                c.tie_embeddings = false;
                c.bias = true;
            }),
        ),
        (
            "rope_mha_standard_relu",
            Box::new(|c| {
                c.activation = "relu".to_string();
                c.num_kv_heads = c.num_heads;
                c.num_layers = 1;
                c.rms_norm = false;
            }),
        ),
    ];
    let tokens = [3i64, 17, 0, 9, 31, 5];
    for (name, mutate) in variants {
        let mut cfg = tiny_config();
        mutate(&mut cfg);
        let mut model = CausalLM::new(cfg, 777).unwrap();
        model.set_training_all(false);
        let full = model
            .forward_tokens(&ids_tensor(&[1, 6], &tokens))
            .unwrap()
            .data()
            .contiguous();
        assert_eq!(full.shape(), &[1, 6, 32]);
        assert_all_finite(&full, name);
        let full_vals = full.to_vec_f64();

        // Prefill the first three tokens in one call, then decode one at a time.
        let mut cache = KvCache::new(model.blocks.len());
        let prefill = model.forward_cached(&[3, 17, 0], &mut cache).unwrap();
        assert_eq!(prefill.shape(), &[1, 1, 32]);
        assert_eq!(cache.seq_len, 3);
        assert!(cache.memory_bytes() > 0);
        let pv = prefill.to_vec_f64();
        assert_close(
            &pv,
            &full_vals[2 * 32..3 * 32],
            1e-4,
            &format!("{} prefilled last-position logits", name),
        );
        for (step, &tok) in tokens[3..].iter().enumerate() {
            let out = model.forward_cached(&[tok as u32], &mut cache).unwrap();
            assert_eq!(out.shape(), &[1, 1, 32]);
            let pos = 3 + step;
            assert_eq!(cache.seq_len, pos + 1);
            let expected = &full_vals[pos * 32..(pos + 1) * 32];
            assert_close(
                &out.to_vec_f64(),
                expected,
                1e-4,
                &format!("{} cached step {} logits", name, pos),
            );
        }
        // Feeding the same suffix in one chunk also agrees.
        let mut cache2 = KvCache::new(model.blocks.len());
        model.forward_cached(&[3, 17], &mut cache2).unwrap();
        let out = model.forward_cached(&[0, 9, 31, 5], &mut cache2).unwrap();
        assert_close(
            &out.to_vec_f64(),
            &full_vals[5 * 32..6 * 32],
            1e-4,
            &format!("{} chunked suffix logits", name),
        );
        // Resetting the cache frees state.
        cache.reset();
        assert_eq!(cache.seq_len, 0);
        assert_eq!(cache.memory_bytes(), 0);
    }
}

#[test]
fn causal_mask_blocks_future_tokens_and_batch_matches_single() {
    let cfg = tiny_config();
    let model = CausalLM::new(cfg, 42).unwrap();
    let a = model
        .forward_tokens(&ids_tensor(&[1, 5], &[1, 2, 3, 4, 5]))
        .unwrap()
        .data()
        .to_vec_f64();
    let b = model
        .forward_tokens(&ids_tensor(&[1, 5], &[1, 2, 3, 4, 30]))
        .unwrap()
        .data()
        .to_vec_f64();
    for pos in 0..4 {
        assert_eq!(
            &a[pos * 32..(pos + 1) * 32],
            &b[pos * 32..(pos + 1) * 32],
            "changing token 4 must not affect logits at position {}",
            pos
        );
    }
    assert_ne!(&a[4 * 32..5 * 32], &b[4 * 32..5 * 32]);

    // Batched forward: row 0 equals the single-sequence forward.
    let batch = model
        .forward_tokens(&ids_tensor(&[2, 5], &[1, 2, 3, 4, 5, 7, 8, 9, 10, 11]))
        .unwrap();
    assert_eq!(batch.shape(), vec![2, 5, 32]);
    let bv = batch.data().to_vec_f64();
    assert_close(&bv[..5 * 32], &a, 1e-5, "batch row 0 vs single");
    let single2 = model
        .forward_tokens(&ids_tensor(&[1, 5], &[7, 8, 9, 10, 11]))
        .unwrap()
        .data()
        .to_vec_f64();
    assert_close(&bv[5 * 32..], &single2, 1e-5, "batch row 1 vs single");

    // Learned position embeddings also broadcast over a batch correctly.
    let mut cfg2 = tiny_config();
    cfg2.use_rope = false;
    let model2 = CausalLM::new(cfg2, 43).unwrap();
    let bt = model2
        .forward_tokens(&ids_tensor(&[2, 4], &[1, 2, 3, 4, 5, 6, 7, 8]))
        .unwrap()
        .data()
        .to_vec_f64();
    let st = model2
        .forward_tokens(&ids_tensor(&[1, 4], &[5, 6, 7, 8]))
        .unwrap()
        .data()
        .to_vec_f64();
    assert_close(
        &bt[4 * 32..],
        &st,
        1e-5,
        "learned positions batch row 1 vs single",
    );

    // Dropout model: eval mode is deterministic.
    let mut cfg3 = tiny_config();
    cfg3.dropout = 0.1;
    let mut drop_model = CausalLM::new(cfg3, 44).unwrap();
    drop_model.set_training_all(false);
    let d1 = drop_model
        .forward_tokens(&ids_tensor(&[1, 4], &[1, 2, 3, 4]))
        .unwrap()
        .data()
        .to_vec_f64();
    let d2 = drop_model
        .forward_tokens(&ids_tensor(&[1, 4], &[1, 2, 3, 4]))
        .unwrap()
        .data()
        .to_vec_f64();
    assert_eq!(d1, d2);
}

#[test]
fn config_validation_and_json_roundtrip() {
    let cfg = tiny_config();
    cfg.validate().unwrap();
    let json = cfg.to_json();
    let text = json.stringify();
    let back = ModelConfig::from_json(&Json::parse(&text).unwrap()).unwrap();
    assert_eq!(back.vocab_size, cfg.vocab_size);
    assert_eq!(back.hidden_size, cfg.hidden_size);
    assert_eq!(back.num_kv_heads, cfg.num_kv_heads);
    assert_eq!(back.activation, cfg.activation);
    assert_eq!(back.dtype, cfg.dtype);

    let check_invalid = |mutate: &dyn Fn(&mut ModelConfig), what: &str| {
        let mut c = tiny_config();
        mutate(&mut c);
        assert!(c.validate().is_err(), "expected invalid config: {}", what);
    };
    check_invalid(&|c| c.vocab_size = 0, "zero vocab");
    check_invalid(&|c| c.num_heads = 3, "hidden not divisible by heads");
    check_invalid(&|c| c.num_kv_heads = 3, "heads not multiple of kv heads");
    check_invalid(&|c| c.num_layers = 0, "zero layers");
    check_invalid(&|c| c.max_seq_len = 0, "zero max_seq_len");
    check_invalid(&|c| c.dropout = 1.0, "dropout 1.0");
    check_invalid(
        &|c| c.activation = "swishy".to_string(),
        "unknown activation",
    );
    check_invalid(&|c| c.dtype = DType::I32, "integer dtype");
    check_invalid(&|c| c.head_dim_set_odd(), "odd head_dim with rope");

    // Unknown architecture and missing fields are rejected when loading.
    let mut j = cfg.to_json();
    j.set("architecture", Json::str("llama"));
    assert!(matches!(
        ModelConfig::from_json(&j),
        Err(NnError::Format(_))
    ));
    let mut j2 = cfg.to_json();
    j2.set("num_heads", Json::int(0));
    assert!(ModelConfig::from_json(&j2).is_err());
    let mut j3 = cfg.to_json();
    j3.set("dtype", Json::str("F8"));
    assert!(ModelConfig::from_json(&j3).is_err());
    assert!(CausalLM::new(j2_to_cfg_zero_heads(), 0).is_err());
}

// Helper extension to build an odd head_dim config without exposing internals.
trait OddHeadDim {
    fn head_dim_set_odd(&mut self);
}
impl OddHeadDim for ModelConfig {
    fn head_dim_set_odd(&mut self) {
        self.hidden_size = 12;
        self.num_heads = 4; // head_dim = 3 (odd)
        self.num_kv_heads = 2;
        self.intermediate_size = 20;
    }
}

fn j2_to_cfg_zero_heads() -> ModelConfig {
    let mut c = tiny_config();
    c.num_layers = 0;
    c
}

#[test]
fn model_save_load_roundtrip_and_corruption_validation() {
    let cfg = tiny_config();
    let model = CausalLM::new(cfg.clone(), 2024).unwrap();
    let tokens = ids_tensor(&[1, 5], &[1, 4, 9, 16, 25]);
    let reference = model.forward_tokens(&tokens).unwrap().data().to_vec_f64();
    let dir = temp_dir("save");
    model.save(&dir).unwrap();
    assert!(dir.join("config.json").exists());
    assert!(dir.join("model.safetensors").exists());
    let loaded = CausalLM::load(&dir).unwrap();
    assert_eq!(loaded.config.hidden_size, cfg.hidden_size);
    let out = loaded.forward_tokens(&tokens).unwrap().data().to_vec_f64();
    assert_eq!(out, reference, "save/load must be bit-identical");
    assert_eq!(loaded.num_parameters(), model.num_parameters());
    // Determinism: same seed gives same weights, different seed differs.
    let m2 = CausalLM::new(cfg.clone(), 2024).unwrap();
    let r2 = m2.forward_tokens(&tokens).unwrap().data().to_vec_f64();
    assert_eq!(r2, reference);
    let m3 = CausalLM::new(cfg.clone(), 2025).unwrap();
    let r3 = m3.forward_tokens(&tokens).unwrap().data().to_vec_f64();
    assert_ne!(r3, reference);

    // Parameter count equals the sum of state_dict tensor sizes.
    let sd = model.state_dict();
    let total: usize = sd.iter().map(|(_, t)| t.numel()).sum();
    assert_eq!(total, model.num_parameters());
    let names: Vec<&str> = sd.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"token_emb.weight"));
    assert!(names.contains(&"blocks.0.attn.q_proj.weight"));
    assert!(names.contains(&"blocks.1.mlp.down.weight"));
    assert!(names.contains(&"norm_f.weight"));
    // Tied embeddings have no separate lm_head.
    assert!(!names.contains(&"lm_head.weight"));
    // Expected parameter count: token_emb (32*16) + per block [attn q(16*16)+k(8*16)+v(8*16)+o(16*16) + 2 norms(16) + mlp gate(24*16)+up(24*16)+down(16*24)] + norm_f(16).
    let block = 16 * 16 + 8 * 16 + 8 * 16 + 16 * 16 + 2 * 16 + 3 * 24 * 16;
    assert_eq!(model.num_parameters(), 32 * 16 + 2 * block + 16);

    // Corrupt config (hidden size mismatch) -> missing parameter / shape error.
    let bad_dir = temp_dir("badcfg");
    let mut j = cfg.to_json();
    j.set("hidden_size", Json::int(32));
    fs::write(bad_dir.join("config.json"), j.stringify()).unwrap();
    fs::copy(
        dir.join("model.safetensors"),
        bad_dir.join("model.safetensors"),
    )
    .unwrap();
    assert!(CausalLM::load(&bad_dir).is_err());

    // Corrupt weights file: truncated file / added unknown tensor / wrong shape.
    let good_bytes = fs::read(dir.join("model.safetensors")).unwrap();
    fs::write(
        bad_dir.join("model.safetensors"),
        &good_bytes[..good_bytes.len() / 2],
    )
    .unwrap();
    assert!(CausalLM::load(&bad_dir).is_err());
    let mut tensors = safetensors::from_bytes(&good_bytes).unwrap();
    tensors.push((
        "unexpected.weight".to_string(),
        Tensor::zeros(&[2], DType::F32),
    ));
    let extra_bytes = safetensors::to_bytes(&tensors).unwrap();
    fs::write(bad_dir.join("model.safetensors"), extra_bytes).unwrap();
    assert!(loaded_is_err(&bad_dir));
    let mut tensors2 = safetensors::from_bytes(&good_bytes).unwrap();
    tensors2[0].1 = Tensor::zeros(&[3, 3], DType::F32);
    fs::write(
        bad_dir.join("model.safetensors"),
        safetensors::to_bytes(&tensors2).unwrap(),
    )
    .unwrap();
    assert!(loaded_is_err(&bad_dir));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&bad_dir);
}

fn loaded_is_err(dir: &PathBuf) -> bool {
    CausalLM::load(dir).is_err()
}

#[test]
fn forward_and_cache_error_paths() {
    let cfg = tiny_config();
    let model = CausalLM::new(cfg, 5).unwrap();
    // Wrong rank / dtype.
    assert!(model
        .forward_tokens(&ids_tensor(&[4], &[1, 2, 3, 4]))
        .is_err());
    assert!(model
        .forward_tokens(&Tensor::zeros(&[1, 4], DType::F32))
        .is_err());
    assert!(model
        .forward_tokens(&Tensor::zeros(&[1, 0], DType::I64))
        .is_err());
    // Out-of-vocabulary token id.
    assert!(model
        .forward_tokens(&ids_tensor(&[1, 2], &[1, 32]))
        .is_err());
    assert!(model
        .forward_tokens(&ids_tensor(&[1, 2], &[1, -1]))
        .is_err());
    // Longer than max_seq_len.
    let too_long: Vec<i64> = (0..17).map(|i| (i % 32) as i64).collect();
    assert!(model
        .forward_tokens(&ids_tensor(&[1, 17], &too_long))
        .is_err());

    // Cache errors: empty input, bad layer count, bad token id, overflow context.
    let mut cache = KvCache::new(model.blocks.len());
    assert!(model.forward_cached(&[], &mut cache).is_err());
    assert!(model.forward_cached(&[99], &mut cache).is_err());
    let mut wrong_cache = KvCache::new(1);
    assert!(model.forward_cached(&[1], &mut wrong_cache).is_err());
    let mut small = tiny_config();
    small.max_seq_len = 4;
    let small_model = CausalLM::new(small, 6).unwrap();
    let mut c = KvCache::new(small_model.blocks.len());
    small_model.forward_cached(&[1, 2, 3, 4], &mut c).unwrap();
    assert_eq!(c.seq_len, 4);
    assert!(matches!(
        small_model.forward_cached(&[1], &mut c),
        Err(NnError::Shape(_))
    ));

    // Cross-attention produces the right shape and is differentiable.
    let block_model = CausalLM::new(tiny_config(), 7).unwrap();
    let attn = &block_model.blocks[0].attn;
    let q = Var::leaf_requires_grad(
        Tensor::from_slice_f32(
            &[2, 3, 16],
            &(0..96).map(|i| (i as f32) * 0.01).collect::<Vec<_>>(),
        )
        .unwrap(),
    )
    .unwrap();
    let kv = Var::leaf_requires_grad(
        Tensor::from_slice_f32(
            &[2, 5, 16],
            &(0..160).map(|i| (i as f32) * 0.005).collect::<Vec<_>>(),
        )
        .unwrap(),
    )
    .unwrap();
    let out = attn
        .forward_cross(&q, &kv, block_model.rope.as_ref())
        .unwrap();
    assert_eq!(out.shape(), vec![2, 3, 16]);
    out.sum().unwrap().backward().unwrap();
    assert!(q.grad().is_some());
    // Cross-attention is non-causal: changing a trailing key/value position
    // must influence the output.
    let mut kv2_data = kv.data().to_vec_f64();
    for v in kv2_data.iter_mut().skip(4 * 16).take(16) {
        *v += 1.0;
    }
    let kv2 = Var::leaf(Tensor::from_slice_with_dtype(&[2, 5, 16], &kv2_data, DType::F32).unwrap());
    let out2 = attn
        .forward_cross(&q, &kv2, block_model.rope.as_ref())
        .unwrap();
    assert_ne!(out.data().to_vec_f64(), out2.data().to_vec_f64());
}

#[test]
fn lora_adapters_initial_identity_training_and_merge_equivalence() {
    let cfg = tiny_config();
    let mut model = CausalLM::new(cfg, 99).unwrap();
    model.set_training_all(false);
    let tokens = ids_tensor(&[1, 6], &[2, 5, 8, 11, 14, 17]);
    let base = model.forward_tokens(&tokens).unwrap().data().to_vec_f64();
    let base_params = model.parameters().len();
    model.apply_lora(4, 8.0, 123).unwrap();
    // 2 layers * (4 attention projections + 3 SwiGLU projections) = 14 adapters.
    let lora_sd = model.state_dict();
    let lora_keys: Vec<&str> = lora_sd
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| n.ends_with("lora_a") || n.ends_with("lora_b"))
        .collect();
    assert_eq!(lora_keys.len(), 14 * 2);
    // B is zero-initialised: adapted model initially equals base model.
    let adapted0 = model.forward_tokens(&tokens).unwrap().data().to_vec_f64();
    assert_close(&adapted0, &base, 1e-6, "LoRA identity at init");
    // Only adapters are trainable; base weights are frozen.
    let trainable: Vec<String> = model
        .parameters()
        .into_iter()
        .filter(|p| p.var.requires_grad())
        .map(|p| p.name)
        .collect();
    assert_eq!(trainable.len(), 14 * 2);
    assert!(trainable
        .iter()
        .all(|n| n.ends_with("lora_a") || n.ends_with("lora_b")));
    assert_eq!(model.parameters().len(), base_params + 14 * 2);

    // One optimisation step with a simple training loss updates only adapters.
    let target = ids_tensor(&[1, 6], &[3, 6, 9, 12, 15, 18]);
    let mut opt = AdamW::new(nyx_nn::optim::trainable(&model.parameters()), 0.05).unwrap();
    opt.zero_grad();
    let logits = model.forward_tokens(&tokens).unwrap();
    let b = 1;
    let t = 6;
    let v = 32;
    let flat = logits.reshape(&[b * t, v]).unwrap();
    let loss =
        nyx_nn::losses::cross_entropy_loss(&flat, &target.reshape(&[b * t]).unwrap(), None, "mean")
            .unwrap();
    let loss0 = loss.item_f64().unwrap();
    loss.backward().unwrap();
    for p in model.parameters() {
        if p.var.requires_grad() {
            assert!(
                p.grad().is_some(),
                "adapter {} must receive gradients",
                p.name
            );
        } else {
            assert!(
                p.grad().is_none(),
                "frozen parameter {} must not receive gradients",
                p.name
            );
        }
    }
    opt.step();
    let adapted1 = model.forward_tokens(&tokens).unwrap();
    let loss1 = nyx_nn::losses::cross_entropy_loss(
        &adapted1.reshape(&[b * t, v]).unwrap(),
        &target.reshape(&[b * t]).unwrap(),
        None,
        "mean",
    )
    .unwrap()
    .item_f64()
    .unwrap();
    assert!(
        loss1 < loss0,
        "LoRA step should reduce the loss: {} -> {}",
        loss0,
        loss1
    );
    let adapted_vals = adapted1.data().to_vec_f64();
    assert_ne!(adapted_vals, base);

    // Merge: outputs stay the same, adapters disappear, all base params train.
    model.merge_lora().unwrap();
    let merged = model.forward_tokens(&tokens).unwrap().data().to_vec_f64();
    assert_close(&merged, &adapted_vals, 1e-4, "merged LoRA equivalence");
    let merged_sd = model.state_dict();
    assert!(merged_sd.iter().all(|(n, _)| !n.contains("lora")));
    // After merge only the base weights remain (14*2 fewer tensors).
    let after_keys: Vec<&str> = merged_sd.iter().map(|(n, _)| n.as_str()).collect();
    assert!(!after_keys.iter().any(|n| n.contains("lora")));
    assert_eq!(merged_sd.len(), base_params);
    assert!(model.parameters().iter().all(|p| p.var.requires_grad()));
    // Saving a merged model and loading it works again (no adapter keys).
    let dir = temp_dir("lora");
    model.save(&dir).unwrap();
    let reloaded = CausalLM::load(&dir).unwrap();
    assert_close(
        &reloaded
            .forward_tokens(&tokens)
            .unwrap()
            .data()
            .to_vec_f64(),
        &merged,
        1e-6,
        "reloaded merged model",
    );
    let _ = fs::remove_dir_all(&dir);
}
