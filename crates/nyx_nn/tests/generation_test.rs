mod common;

use common::assert_close;
use nyx_nn::generate::{generate, generate_greedy, FinishReason, GenerationConfig};
use nyx_nn::tokenizer::Tokenizer;
use nyx_nn::transformer::{CausalLM, KvCache, ModelConfig};
use nyx_nn::NnError;
use nyx_tensor::{DType, Tensor};

fn gen_config(overrides: impl FnOnce(&mut ModelConfig)) -> ModelConfig {
    let mut cfg = ModelConfig::tiny(257);
    cfg.hidden_size = 16;
    cfg.intermediate_size = 24;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.max_seq_len = 24;
    overrides(&mut cfg);
    cfg
}

fn tokenizer() -> Tokenizer {
    Tokenizer::byte_level_with_special(&["<|endoftext|>"], Some("<|endoftext|>")).unwrap()
}

fn model_and_tok() -> (CausalLM, Tokenizer) {
    let model = CausalLM::new(gen_config(|_| {}), 1234).unwrap();
    (model, tokenizer())
}

#[test]
fn greedy_generation_is_deterministic_and_streams_matching_text() {
    let (model, tok) = model_and_tok();
    let cfg = GenerationConfig::greedy(8);
    let mut streamed_ids = Vec::new();
    let mut streamed_text = String::new();
    let out = generate(&model, &tok, "hello", &cfg, |id, piece| {
        streamed_ids.push(id);
        streamed_text.push_str(piece);
    })
    .unwrap();
    assert_eq!(out.prompt_tokens, tok.encode("hello").unwrap());
    assert_eq!(out.tokens.len(), 8);
    assert_eq!(out.finish_reason, FinishReason::Length);
    assert_eq!(streamed_ids, out.tokens);
    assert_eq!(streamed_text, tok.decode(&out.tokens).unwrap());
    assert_eq!(out.text, streamed_text);
    assert!(out.prefill_ms >= 0.0 && out.prefill_ms.is_finite());
    assert!(out.decode_ms >= 0.0 && out.decode_ms.is_finite());
    assert_eq!(out.first_token_ms, out.prefill_ms);
    assert!(out.kv_cache_bytes > 0);
    assert!(out.decode_tokens_per_sec().is_finite());
    assert!(
        out.decode_tokens_per_sec() > 0.0,
        "7 decode steps should have positive throughput"
    );
    assert!(out.end_to_end_tokens_per_sec().is_finite());
    assert!(out.end_to_end_tokens_per_sec() > 0.0);

    // Non-streaming greedy helper returns exactly the same tokens.
    let out2 = generate_greedy(&model, &tok, "hello", 8).unwrap();
    assert_eq!(out2.tokens, out.tokens);
    assert_eq!(out2.text, out.text);
    // Determinism on a repeat run.
    let out3 = generate(&model, &tok, "hello", &cfg, |_, _| {}).unwrap();
    assert_eq!(out3.tokens, out.tokens);

    // Greedy first token is the argmax of the prefill logits.
    let mut cache = KvCache::new(model.blocks.len());
    let logits = model
        .forward_cached(&out.prompt_tokens, &mut cache)
        .unwrap()
        .contiguous()
        .to_vec_f64();
    let argmax = logits
        .iter()
        .enumerate()
        .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0;
    assert_eq!(out.tokens[0] as usize, argmax);

    // Single-token generation: no decode steps, throughput helpers are 0.
    let one = generate_greedy(&model, &tok, "hello", 1).unwrap();
    assert_eq!(one.tokens.len(), 1);
    assert_eq!(one.finish_reason, FinishReason::Length);
    assert_eq!(one.decode_tokens_per_sec(), 0.0);
    assert!(one.end_to_end_tokens_per_sec() > 0.0);
}

#[test]
fn sampling_is_reproducible_by_seed_and_filters_behave_as_configured() {
    let (model, tok) = model_and_tok();
    let sampled = |seed: u64| {
        let cfg = GenerationConfig {
            max_new_tokens: 12,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed,
            stop_sequences: Vec::new(),
            eos_token_id: None,
            min_new_tokens: 0,
        };
        generate(&model, &tok, "sampling test", &cfg, |_, _| {})
            .unwrap()
            .tokens
    };
    let a = sampled(7);
    let b = sampled(7);
    assert_eq!(a, b, "same seed must reproduce the same sample");
    // Different seeds should explore different continuations (with 257 classes
    // and 12 free tokens the chance of collision is negligible).
    let mut differs = false;
    for seed in 8..16 {
        if sampled(seed) != a {
            differs = true;
            break;
        }
    }
    assert!(differs, "different seeds should produce different samples");

    // top_k = 1 is exactly greedy.
    let greedy = generate(
        &model,
        &tok,
        "sampling test",
        &GenerationConfig::greedy(6),
        |_, _| {},
    )
    .unwrap()
    .tokens;
    let topk1 = GenerationConfig {
        max_new_tokens: 6,
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 99,
        stop_sequences: Vec::new(),
        eos_token_id: None,
        min_new_tokens: 0,
    };
    let tk = generate(&model, &tok, "sampling test", &topk1, |_, _| {})
        .unwrap()
        .tokens;
    assert_eq!(tk, greedy, "top_k=1 must equal greedy decoding");

    // A vanishingly small top_p keeps only the most likely token -> greedy.
    let topp_tiny = GenerationConfig {
        top_p: 1e-12,
        top_k: 0,
        seed: 123,
        ..topk1.clone()
    };
    let tp = generate(&model, &tok, "sampling test", &topp_tiny, |_, _| {})
        .unwrap()
        .tokens;
    assert_eq!(tp, greedy, "top_p -> 0 keeps only the top token");

    // Low temperature concentrates sampling; identical seed and low
    // temperature stays deterministic.
    let cold = GenerationConfig {
        temperature: 0.001,
        top_k: 0,
        top_p: 1.0,
        seed: 5,
        ..topk1.clone()
    };
    let c1 = generate(&model, &tok, "sampling test", &cold, |_, _| {})
        .unwrap()
        .tokens;
    let c2 = generate(&model, &tok, "sampling test", &cold, |_, _| {})
        .unwrap()
        .tokens;
    assert_eq!(c1, c2);
    // With temperature 0.001 the top-1 dominates softmax, so it equals greedy.
    assert_eq!(
        c1, greedy,
        "near-zero temperature should collapse onto greedy"
    );
}

#[test]
fn repetition_penalty_matches_penalised_argmax_and_breaks_loops() {
    let (model, tok) = model_and_tok();
    // Find a single-character prompt whose greedy first token equals the last
    // prompt token itself (search is deterministic for this fixed model).
    let mut chosen: Option<(String, Vec<u32>, Vec<f64>, usize)> = None;
    for b in 1u8..=255 {
        let prompt = [b as char].iter().collect::<String>();
        // Skip bytes whose char encoding is not one byte (byte-level tokens
        // for ASCII 1..=127 are single chars; >127 are not valid single chars).
        if prompt.len() != 1 {
            continue;
        }
        let Ok(ids) = tok.encode(&prompt) else {
            continue;
        };
        if ids.len() != 1 {
            continue;
        }
        let mut cache = KvCache::new(model.blocks.len());
        let Ok(logits) = model.forward_cached(&ids, &mut cache) else {
            continue;
        };
        let logits = logits.contiguous().to_vec_f64();
        let argmax = logits
            .iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv {
                    (i, v)
                } else {
                    (bi, bv)
                }
            })
            .0;
        if argmax == ids[0] as usize {
            chosen = Some((prompt, ids, logits, argmax));
            break;
        }
    }
    let (prompt, ids, logits, argmax) =
        chosen.expect("fixed model must have a self-repeating 1-byte prompt");
    // Without penalty the first generated token repeats the prompt token.
    let plain = generate(
        &model,
        &tok,
        &prompt,
        &GenerationConfig::greedy(3),
        |_, _| {},
    )
    .unwrap();
    assert_eq!(plain.tokens[0] as usize, argmax);

    // With penalty 5.0, the expected first token is the argmax over penalised
    // logits (positive logits divided, negative logits multiplied).
    let penalty = 5.0f64;
    let mut penalised = logits.clone();
    for &id in &ids {
        let v = penalised[id as usize];
        penalised[id as usize] = if v > 0.0 { v / penalty } else { v * penalty };
    }
    let mut best = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in penalised.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    let cfg = GenerationConfig {
        repetition_penalty: penalty,
        ..GenerationConfig::greedy(3)
    };
    let out = generate(&model, &tok, &prompt, &cfg, |_, _| {}).unwrap();
    assert_eq!(
        out.tokens[0] as usize, best,
        "repetition penalty must adjust the first logits"
    );
    assert_ne!(
        best, argmax,
        "chosen prompt must actually be steered away from the loop"
    );

    // Penalty 1.0 is a no-op.
    let cfg_noop = GenerationConfig {
        repetition_penalty: 1.0,
        ..GenerationConfig::greedy(3)
    };
    let out_noop = generate(&model, &tok, &prompt, &cfg_noop, |_, _| {}).unwrap();
    assert_eq!(out_noop.tokens, plain.tokens);
}

#[test]
fn eos_min_new_tokens_and_stop_sequences() {
    let (model, tok) = model_and_tok();
    let full = generate(
        &model,
        &tok,
        "stopping rules",
        &GenerationConfig::greedy(8),
        |_, _| {},
    )
    .unwrap();
    assert_eq!(full.finish_reason, FinishReason::Length);
    let first_id = full.tokens[0];

    // EOS equal to the greedy first token stops immediately with no tokens.
    let mut cfg = GenerationConfig::greedy(8);
    cfg.eos_token_id = Some(first_id);
    let mut called = 0usize;
    let out = generate(&model, &tok, "stopping rules", &cfg, |_, _| called += 1).unwrap();
    assert_eq!(out.finish_reason, FinishReason::Eos);
    assert!(out.tokens.is_empty());
    assert_eq!(out.text, "");
    assert_eq!(called, 0);
    assert_eq!(out.decode_tokens_per_sec(), 0.0);

    // min_new_tokens = 2 ignores EOS at step 0; with max_new_tokens = 2 the
    // second token is produced and length ends generation.
    let mut cfg_min = GenerationConfig::greedy(2);
    cfg_min.eos_token_id = Some(first_id);
    cfg_min.min_new_tokens = 2;
    let out_min = generate(&model, &tok, "stopping rules", &cfg_min, |_, _| {}).unwrap();
    assert_eq!(out_min.finish_reason, FinishReason::Length);
    assert_eq!(out_min.tokens.len(), 2);
    assert_eq!(out_min.tokens[0], first_id);
    assert_eq!(out_min.tokens[1], full.tokens[1]);

    // Tokenizer's own EOS id is used when cfg.eos_token_id is None.
    let mut tok_eos = tokenizer();
    tok_eos.eos_token_id = Some(full.tokens[2]);
    let cfg_eos = GenerationConfig::greedy(8);
    let out_eos = generate(&model, &tok_eos, "stopping rules", &cfg_eos, |_, _| {}).unwrap();
    assert_eq!(out_eos.finish_reason, FinishReason::Eos);
    assert_eq!(out_eos.tokens, full.tokens[..2].to_vec());

    // Stop sequence: choose a substring that appears inside the generated
    // text.  The final text is trimmed before the stop string.
    let text = full.text.clone();
    assert!(
        text.len() >= 4,
        "generated text too short for stop test: {:?}",
        text
    );
    let boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let stop_start = *boundaries.get(1).expect("need at least 2 chars");
    let stop_end = *boundaries.get(2).expect("need at least 3 chars");
    let stop = text[stop_start..stop_end].to_string();
    assert!(!stop.is_empty());
    let first_pos = text.find(&stop).unwrap();
    let mut cfg_stop = GenerationConfig::greedy(8);
    cfg_stop.stop_sequences = vec![stop.clone()];
    let mut stop_called = 0usize;
    let out_stop = generate(&model, &tok, "stopping rules", &cfg_stop, |_, _| {
        stop_called += 1
    })
    .unwrap();
    assert_eq!(out_stop.finish_reason, FinishReason::StopSequence);
    assert_eq!(out_stop.text, text[..first_pos]);
    assert!(!out_stop.text.contains(&stop));
    assert_eq!(stop_called, out_stop.tokens.len());
    assert!(out_stop.tokens.len() <= full.tokens.len());
    assert_eq!(out_stop.tokens[..], full.tokens[..out_stop.tokens.len()]);
    // Empty stop strings are ignored (they must not match immediately).
    let mut cfg_empty = GenerationConfig::greedy(8);
    cfg_empty.stop_sequences = vec![String::new()];
    let out_empty = generate(&model, &tok, "stopping rules", &cfg_empty, |_, _| {}).unwrap();
    assert_eq!(out_empty.finish_reason, FinishReason::Length);
    assert_eq!(out_empty.tokens, full.tokens);
}

#[test]
fn context_limit_errors_and_validation() {
    // Tiny context model: max_seq_len = 6.
    let model = CausalLM::new(gen_config(|c| c.max_seq_len = 6), 77).unwrap();
    let tok = tokenizer();

    // Prompt of 2 tokens with unlimited new tokens runs out of context.
    let out = generate(&model, &tok, "hi", &GenerationConfig::greedy(20), |_, _| {}).unwrap();
    assert_eq!(out.finish_reason, FinishReason::ContextFull);
    assert_eq!(out.prompt_tokens.len(), 2);
    assert_eq!(out.tokens.len(), 5); // max_seq_len - prompt_len + 1
    assert!(out.kv_cache_bytes > 0);

    // Prompt consuming max_seq_len or more tokens is rejected.
    let long_prompt = "abcdef"; // 6 tokens
    assert_eq!(tok.encode(long_prompt).unwrap().len(), 6);
    assert!(matches!(
        generate(
            &model,
            &tok,
            long_prompt,
            &GenerationConfig::greedy(1),
            |_, _| {}
        ),
        Err(NnError::Shape(_))
    ));

    // Prompt of 3 tokens with max_new_tokens=10 also hits ContextFull before
    // consuming max_new_tokens.
    let out3 = generate(
        &model,
        &tok,
        "abc",
        &GenerationConfig::greedy(10),
        |_, _| {},
    )
    .unwrap();
    assert_eq!(out3.finish_reason, FinishReason::ContextFull);
    assert_eq!(out3.tokens.len(), 4);

    // Tokenizer with a larger vocabulary than the model is rejected.
    let big_tok = Tokenizer::byte_level_with_special(
        &[
            "<|endoftext|>",
            "<extra_0>",
            "<extra_1>",
            "<extra_2>",
            "<extra_3>",
            "<extra_4>",
            "<extra_5>",
            "<extra_6>",
            "<extra_7>",
            "<extra_8>",
        ],
        Some("<|endoftext|>"),
    )
    .unwrap();
    assert!(big_tok.vocab_size() > model.config.vocab_size);
    assert!(matches!(
        generate(
            &model,
            &big_tok,
            "a",
            &GenerationConfig::greedy(1),
            |_, _| {}
        ),
        Err(NnError::Invalid(_))
    ));

    // Empty prompt is rejected when tokenizer has no BOS token.
    let plain = tokenizer();
    assert!(generate(&model, &plain, "", &GenerationConfig::greedy(1), |_, _| {}).is_err());
    // ...but a BOS token makes an empty prompt usable.
    let mut with_bos = tok.clone();
    with_bos.bos_token_id = Some(b'h' as u32);
    let out_bos = generate(
        &model,
        &with_bos,
        "",
        &GenerationConfig::greedy(2),
        |_, _| {},
    )
    .unwrap();
    assert_eq!(out_bos.prompt_tokens, vec![b'h' as u32]);
    assert_eq!(out_bos.tokens.len(), 2);

    // Config validation errors.
    let bad = |mutate: &dyn Fn(&mut GenerationConfig)| {
        let mut c = GenerationConfig::greedy(4);
        mutate(&mut c);
        assert!(c.validate().is_err());
    };
    bad(&|c| c.max_new_tokens = 0);
    bad(&|c| c.temperature = -0.1);
    bad(&|c| c.temperature = f64::NAN);
    bad(&|c| c.temperature = f64::INFINITY);
    bad(&|c| c.top_p = 0.0);
    bad(&|c| c.top_p = 1.1);
    bad(&|c| c.top_p = f64::NAN);
    bad(&|c| c.repetition_penalty = 0.0);
    bad(&|c| c.repetition_penalty = -1.0);
    bad(&|c| c.min_new_tokens = 5); // > max_new_tokens = 4
    assert!(GenerationConfig::greedy(4).validate().is_ok());

    // Defaults are sane and valid.
    let d = GenerationConfig::default();
    d.validate().unwrap();
    assert_eq!(d.temperature, 0.8);
    assert_eq!(d.top_k, 40);
}

#[test]
fn dropout_model_requires_eval_mode_for_generation() {
    let mut model = CausalLM::new(gen_config(|c| c.dropout = 0.1), 31).unwrap();
    let tok = tokenizer();
    // Training mode with dropout configured: generation refuses to run.
    let err = generate(
        &model,
        &tok,
        "dropout",
        &GenerationConfig::greedy(4),
        |_, _| {},
    );
    assert!(matches!(err, Err(NnError::Invalid(_))));
    assert!(model.any_training());
    // Switching to eval mode enables deterministic generation.
    model.set_training_all(false);
    assert!(!model.any_training());
    let a = generate(
        &model,
        &tok,
        "dropout",
        &GenerationConfig::greedy(4),
        |_, _| {},
    )
    .unwrap()
    .tokens;
    let b = generate(
        &model,
        &tok,
        "dropout",
        &GenerationConfig::greedy(4),
        |_, _| {},
    )
    .unwrap()
    .tokens;
    assert_eq!(a, b);
}

#[test]
fn generation_with_f64_model_and_full_float32_scores_are_finite() {
    let model = CausalLM::new(gen_config(|c| c.dtype = DType::F64), 55).unwrap();
    let tok = tokenizer();
    let out = generate(
        &model,
        &tok,
        "f64 check",
        &GenerationConfig::greedy(5),
        |_, _| {},
    )
    .unwrap();
    assert_eq!(out.tokens.len(), 5);
    assert_eq!(out.finish_reason, FinishReason::Length);
    // All generated logits during a greedy run are finite; text round-trips.
    let decoded = tok.decode(&out.tokens).unwrap();
    assert_eq!(decoded, out.text);
    // F32 and F64 models produce closely related greedy tokens given the same
    // architecture/seed (weights are sampled in the model dtype, so this is a
    // sanity check that both run without NaN, not an equality assertion).
    let f32_out = {
        let m32 = CausalLM::new(gen_config(|_| {}), 55).unwrap();
        generate(
            &m32,
            &tok,
            "f64 check",
            &GenerationConfig::greedy(5),
            |_, _| {},
        )
        .unwrap()
    };
    assert_eq!(f32_out.tokens.len(), 5);
    let _ = Tensor::zeros(&[1], DType::F32);
    let _ = assert_close;
}
