//! Autoregressive text generation from a [`CausalLM`].
//!
//! Supports greedy decoding, temperature sampling, top-k, nucleus (top-p),
//! repetition penalty, stop sequences, EOS stopping and per-token streaming.
//! Prompt processing (prefill) and token-by-token decoding are timed
//! separately.  The KV cache makes each decode step process one position; when
//! the cache reaches `max_seq_len` generation stops with
//! [`FinishReason::Length`] rather than silently wrapping the context.

use std::time::Instant;

use nyx_tensor::Rng;

use crate::tokenizer::Tokenizer;
use crate::transformer::{CausalLM, KvCache};
use crate::{NnError, Result};

#[derive(Clone, Debug)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    /// `0.0` selects greedy decoding.
    pub temperature: f64,
    /// `0` disables top-k filtering.
    pub top_k: usize,
    /// `1.0` disables nucleus filtering.
    pub top_p: f64,
    /// `1.0` disables repetition penalty.
    pub repetition_penalty: f64,
    pub seed: u64,
    pub stop_sequences: Vec<String>,
    pub eos_token_id: Option<u32>,
    pub min_new_tokens: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        GenerationConfig {
            max_new_tokens: 64,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 42,
            stop_sequences: Vec::new(),
            eos_token_id: None,
            min_new_tokens: 0,
        }
    }
}

impl GenerationConfig {
    pub fn greedy(max_new_tokens: usize) -> GenerationConfig {
        GenerationConfig {
            max_new_tokens,
            temperature: 0.0,
            ..Default::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_new_tokens == 0 {
            return Err(NnError::Invalid(
                "max_new_tokens must be positive".to_string(),
            ));
        }
        if !(self.temperature >= 0.0) || !self.temperature.is_finite() {
            return Err(NnError::Invalid(format!(
                "temperature must be a finite non-negative number, got {}",
                self.temperature
            )));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(NnError::Invalid(format!(
                "top_p must be in (0, 1], got {}",
                self.top_p
            )));
        }
        if !(self.repetition_penalty > 0.0) || !self.repetition_penalty.is_finite() {
            return Err(NnError::Invalid(format!(
                "repetition_penalty must be positive, got {}",
                self.repetition_penalty
            )));
        }
        if self.min_new_tokens > self.max_new_tokens {
            return Err(NnError::Invalid(format!(
                "min_new_tokens {} exceeds max_new_tokens {}",
                self.min_new_tokens, self.max_new_tokens
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    StopSequence,
    Length,
    ContextFull,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Eos => "eos",
            FinishReason::StopSequence => "stop_sequence",
            FinishReason::Length => "length",
            FinishReason::ContextFull => "context_full",
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerationOutput {
    pub prompt_tokens: Vec<u32>,
    pub tokens: Vec<u32>,
    pub text: String,
    pub finish_reason: FinishReason,
    /// Time to process the prompt (and choose the first token), milliseconds.
    pub prefill_ms: f64,
    /// Total time spent in the decode loop, milliseconds: sampling the first
    /// token from the prefill logits, decoding subsequent tokens, and any
    /// cached forward passes between them.
    pub decode_ms: f64,
    /// Total wall time until the first token was selected (prefill), milliseconds.
    pub first_token_ms: f64,
    pub kv_cache_bytes: usize,
}

impl GenerationOutput {
    /// Decode throughput measured over tokens produced after the prefill step.
    pub fn decode_tokens_per_sec(&self) -> f64 {
        let n = self.tokens.len().saturating_sub(1);
        if n == 0 || self.decode_ms <= 0.0 {
            0.0
        } else {
            n as f64 / (self.decode_ms / 1000.0)
        }
    }

    /// End-to-end tokens per second including prompt processing.
    pub fn end_to_end_tokens_per_sec(&self) -> f64 {
        let total_ms = self.prefill_ms + self.decode_ms;
        if self.tokens.is_empty() || total_ms <= 0.0 {
            0.0
        } else {
            self.tokens.len() as f64 / (total_ms / 1000.0)
        }
    }
}

fn apply_repetition_penalty(logits: &mut [f64], seen: &[u32], penalty: f64) {
    if penalty == 1.0 {
        return;
    }
    let mut used = vec![false; logits.len()];
    for &id in seen {
        let i = id as usize;
        if i < logits.len() && !used[i] {
            used[i] = true;
            let v = logits[i];
            logits[i] = if v > 0.0 { v / penalty } else { v * penalty };
        }
    }
}

/// Choose the next token from logits using the configured decoding strategy.
/// `logits` is modified in place (repetition penalty, temperature).
fn sample_token(
    logits: &mut [f64],
    seen: &[u32],
    cfg: &GenerationConfig,
    rng: &mut Rng,
) -> Result<u32> {
    let v = logits.len();
    if v == 0 {
        return Err(NnError::Invalid("logits vector is empty".to_string()));
    }
    if logits.iter().any(|x| x.is_nan()) {
        return Err(NnError::Invalid(
            "cannot sample from logits containing NaN".to_string(),
        ));
    }
    apply_repetition_penalty(logits, seen, cfg.repetition_penalty);
    if cfg.temperature == 0.0 {
        let mut best = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best = i;
            }
        }
        return Ok(best as u32);
    }
    let inv_t = 1.0 / cfg.temperature;
    // Sort indices by descending logit (ties: lower index first) for top-k/top-p.
    let mut order: Vec<usize> = (0..v).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut k = v;
    if cfg.top_k > 0 && cfg.top_k < k {
        k = cfg.top_k;
    }
    let candidates = &order[..k];
    let max_l = candidates
        .iter()
        .map(|&i| logits[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = candidates
        .iter()
        .map(|&i| ((logits[i] - max_l) * inv_t).exp())
        .collect();
    let total: f64 = exps.iter().sum();
    if !(total > 0.0) || !total.is_finite() {
        return Err(NnError::Invalid(
            "softmax normaliser is not finite while sampling".to_string(),
        ));
    }
    let mut probs: Vec<f64> = exps.iter().map(|e| e / total).collect();
    if cfg.top_p < 1.0 {
        let mut cum = 0.0;
        let mut keep = 0usize;
        for (i, p) in probs.iter().enumerate() {
            cum += *p;
            keep = i + 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        // Renormalise the kept nucleus.
        let renorm: f64 = probs[..keep].iter().sum();
        probs.truncate(keep);
        if renorm > 0.0 {
            for p in probs.iter_mut() {
                *p /= renorm;
            }
        }
    }
    let r = rng.next_f64();
    let mut cum = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if r < cum {
            return Ok(candidates[i] as u32);
        }
    }
    Ok(candidates[probs.len() - 1] as u32)
}

/// Generate a continuation for `prompt`.
///
/// `on_token` is invoked for every newly generated (non-EOS) token with the
/// token id and its incremental text piece.  Call `model.set_training_all(false)`
/// before generating if the model was configured with dropout.
pub fn generate<F>(
    model: &CausalLM,
    tokenizer: &Tokenizer,
    prompt: &str,
    cfg: &GenerationConfig,
    mut on_token: F,
) -> Result<GenerationOutput>
where
    F: FnMut(u32, &str),
{
    cfg.validate()?;
    if model.config.dropout > 0.0 && model.any_training() {
        return Err(NnError::Invalid(
            "generation with a dropout model requires eval mode: call model.set_training_all(false) first"
                .to_string(),
        ));
    }
    if tokenizer.vocab_size() > model.config.vocab_size {
        return Err(NnError::Invalid(format!(
            "tokenizer vocabulary ({}) is larger than model vocabulary ({})",
            tokenizer.vocab_size(),
            model.config.vocab_size
        )));
    }
    let mut prompt_tokens = tokenizer.encode(prompt)?;
    if prompt_tokens.is_empty() {
        if let Some(b) = tokenizer.bos_token_id {
            prompt_tokens.push(b);
        } else {
            return Err(NnError::Invalid(
                "prompt encoded to zero tokens and tokenizer has no BOS token".to_string(),
            ));
        }
    }
    for &t in &prompt_tokens {
        if t as usize >= model.config.vocab_size {
            return Err(NnError::Invalid(format!(
                "prompt token id {} is outside the model vocabulary {}",
                t, model.config.vocab_size
            )));
        }
    }
    if prompt_tokens.len() >= model.config.max_seq_len {
        return Err(NnError::Shape(format!(
            "prompt has {} tokens but model max_seq_len is {} (needs room for at least one generated token)",
            prompt_tokens.len(),
            model.config.max_seq_len
        )));
    }
    let eos = cfg.eos_token_id.or(tokenizer.eos_token_id);
    let mut cache = KvCache::new(model.blocks.len());
    let start_all = Instant::now();
    let logits_var = model.forward_cached(&prompt_tokens, &mut cache)?;
    let mut logits_vec = logits_var.contiguous().to_vec_f64();
    let first_token_ms = start_all.elapsed().as_secs_f64() * 1000.0;
    let prefill_ms = first_token_ms;
    let decode_start = Instant::now();
    let mut rng = Rng::new(cfg.seed);
    let mut seen: Vec<u32> = prompt_tokens.clone();
    let mut generated: Vec<u32> = Vec::new();
    let mut streamed = String::new();
    let finish;
    // Stop strings are matched against the decoded stream so far.
    let mut stopped_by_sequence = false;
    let mut step_tokens = 0usize;
    loop {
        if generated.len() >= cfg.max_new_tokens {
            finish = FinishReason::Length;
            break;
        }
        let id = sample_token(&mut logits_vec, &seen, cfg, &mut rng)?;
        let allow_stop = generated.len() >= cfg.min_new_tokens;
        if allow_stop {
            if let Some(e) = eos {
                if id == e {
                    finish = FinishReason::Eos;
                    break;
                }
            }
        }
        generated.push(id);
        seen.push(id);
        let piece = tokenizer.decode(&[id])?;
        streamed.push_str(&piece);
        on_token(id, &piece);
        step_tokens += 1;
        if allow_stop && !cfg.stop_sequences.is_empty() {
            if let Some(hit) = cfg
                .stop_sequences
                .iter()
                .find(|s| !s.is_empty() && streamed.contains(s.as_str()))
            {
                let _ = hit;
                stopped_by_sequence = true;
                finish = FinishReason::StopSequence;
                break;
            }
        }
        if generated.len() >= cfg.max_new_tokens {
            finish = FinishReason::Length;
            break;
        }
        if cache.seq_len >= model.config.max_seq_len {
            finish = FinishReason::ContextFull;
            break;
        }
        let next_logits = model.forward_cached(&[id], &mut cache)?;
        logits_vec = next_logits.contiguous().to_vec_f64();
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    let _ = step_tokens;
    let mut text = tokenizer.decode(&generated)?;
    if stopped_by_sequence {
        let mut cut: Option<usize> = None;
        for s in &cfg.stop_sequences {
            if !s.is_empty() {
                if let Some(pos) = text.find(s.as_str()) {
                    cut = Some(cut.map_or(pos, |c| c.min(pos)));
                }
            }
        }
        if let Some(c) = cut {
            text.truncate(c);
        }
    }
    Ok(GenerationOutput {
        prompt_tokens,
        tokens: generated,
        text,
        finish_reason: finish,
        prefill_ms,
        decode_ms,
        first_token_ms,
        kv_cache_bytes: cache.memory_bytes(),
    })
}

/// Greedy generation returning the generated token ids and text.
pub fn generate_greedy(
    model: &CausalLM,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
) -> Result<GenerationOutput> {
    let cfg = GenerationConfig::greedy(max_new_tokens);
    generate(model, tokenizer, prompt, &cfg, |_, _| {})
}
