//! Transformer language-model components: RoPE, multi-head / grouped-query
//! attention with an incremental KV cache, feed-forward blocks, pre-norm
//! transformer blocks and a causal language model.

use std::cell::Cell;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use nyx_autograd::ops as A;
use nyx_autograd::Var;
use nyx_json::Json;
use nyx_tensor::nn_ops as N;
use nyx_tensor::{DType, Tensor};

use crate::layers::{Dropout, Embedding, LayerNorm, Linear, Module, NormLayer, Parameter, RmsNorm};
use crate::{NnError, Result};

fn derive_seed(seed: u64, salt: u64) -> u64 {
    let mut z = seed
        .wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub rope_theta: f64,
    pub rms_norm: bool,
    pub use_rope: bool,
    pub tie_embeddings: bool,
    pub dropout: f64,
    pub eps: f64,
    pub bias: bool,
    /// "gelu", "gelu_tanh", "relu", "tanh" (standard MLP) or "silu" (SwiGLU).
    pub activation: String,
    pub dtype: DType,
}

impl ModelConfig {
    /// A small CPU-friendly default (character/tiny-corpus scale).
    pub fn tiny(vocab_size: usize) -> ModelConfig {
        ModelConfig {
            vocab_size,
            hidden_size: 64,
            intermediate_size: 172,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            max_seq_len: 128,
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

    pub fn head_dim(&self) -> usize {
        if self.num_heads == 0 {
            0
        } else {
            self.hidden_size / self.num_heads
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.intermediate_size == 0 {
            return Err(NnError::Invalid(
                "model dimensions vocab_size, hidden_size and intermediate_size must be positive"
                    .to_string(),
            ));
        }
        if self.num_layers == 0 || self.num_heads == 0 || self.num_kv_heads == 0 {
            return Err(NnError::Invalid(
                "num_layers, num_heads and num_kv_heads must be positive".to_string(),
            ));
        }
        if self.hidden_size % self.num_heads != 0 {
            return Err(NnError::Invalid(format!(
                "hidden_size {} is not divisible by num_heads {}",
                self.hidden_size, self.num_heads
            )));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(NnError::Invalid(format!(
                "num_heads {} must be a multiple of num_kv_heads {}",
                self.num_heads, self.num_kv_heads
            )));
        }
        if self.head_dim() % 2 != 0 && self.use_rope {
            return Err(NnError::Invalid(format!(
                "RoPE requires an even head_dim, got {}",
                self.head_dim()
            )));
        }
        if self.max_seq_len == 0 {
            return Err(NnError::Invalid("max_seq_len must be positive".to_string()));
        }
        if !(self.rope_theta > 0.0 && self.rope_theta.is_finite()) {
            return Err(NnError::Invalid(format!(
                "invalid rope_theta {}",
                self.rope_theta
            )));
        }
        if !(self.eps > 0.0 && self.eps.is_finite()) {
            return Err(NnError::Invalid(format!("invalid eps {}", self.eps)));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(NnError::Invalid(format!(
                "invalid dropout {}",
                self.dropout
            )));
        }
        if !matches!(
            self.activation.as_str(),
            "gelu" | "gelu_tanh" | "relu" | "tanh" | "silu"
        ) {
            return Err(NnError::Invalid(format!(
                "unsupported activation '{}'",
                self.activation
            )));
        }
        if !self.dtype.is_float() {
            return Err(NnError::Invalid(format!(
                "model dtype must be floating point, got {}",
                self.dtype.name()
            )));
        }
        Ok(())
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("vocab_size", Json::int(self.vocab_size as i64));
        o.set("hidden_size", Json::int(self.hidden_size as i64));
        o.set(
            "intermediate_size",
            Json::int(self.intermediate_size as i64),
        );
        o.set("num_layers", Json::int(self.num_layers as i64));
        o.set("num_heads", Json::int(self.num_heads as i64));
        o.set("num_kv_heads", Json::int(self.num_kv_heads as i64));
        o.set("max_seq_len", Json::int(self.max_seq_len as i64));
        o.set("rope_theta", Json::float(self.rope_theta));
        o.set("rms_norm", Json::Bool(self.rms_norm));
        o.set("use_rope", Json::Bool(self.use_rope));
        o.set("tie_embeddings", Json::Bool(self.tie_embeddings));
        o.set("dropout", Json::float(self.dropout));
        o.set("eps", Json::float(self.eps));
        o.set("bias", Json::Bool(self.bias));
        o.set("activation", Json::str(self.activation.clone()));
        o.set("dtype", Json::str(self.dtype.name()));
        o.set("architecture", Json::str("nyxo_causal_lm"));
        o
    }

    pub fn from_json(j: &Json) -> Result<ModelConfig> {
        let arch = j.get("architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "nyxo_causal_lm" {
            return Err(NnError::Format(format!(
                "unsupported model architecture '{}' (expected 'nyxo_causal_lm')",
                arch
            )));
        }
        let req_usize = |key: &str| -> Result<usize> {
            let v = j
                .get(key)
                .and_then(|v| v.as_i64())
                .ok_or_else(|| NnError::Format(format!("config missing integer '{}'", key)))?;
            if v <= 0 {
                return Err(NnError::Format(format!(
                    "config '{}' must be positive",
                    key
                )));
            }
            Ok(v as usize)
        };
        let req_f64 = |key: &str, default: f64| -> f64 {
            j.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
        };
        let dtype_name = j.get("dtype").and_then(|v| v.as_str()).unwrap_or("F32");
        let dtype = DType::from_name(dtype_name)
            .ok_or_else(|| NnError::Format(format!("unknown dtype '{}'", dtype_name)))?;
        let cfg = ModelConfig {
            vocab_size: req_usize("vocab_size")?,
            hidden_size: req_usize("hidden_size")?,
            intermediate_size: req_usize("intermediate_size")?,
            num_layers: req_usize("num_layers")?,
            num_heads: req_usize("num_heads")?,
            num_kv_heads: req_usize("num_kv_heads")?,
            max_seq_len: req_usize("max_seq_len")?,
            rope_theta: req_f64("rope_theta", 10000.0),
            rms_norm: j.get("rms_norm").and_then(|v| v.as_bool()).unwrap_or(true),
            use_rope: j.get("use_rope").and_then(|v| v.as_bool()).unwrap_or(true),
            tie_embeddings: j
                .get("tie_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            dropout: req_f64("dropout", 0.0),
            eps: req_f64("eps", 1e-5),
            bias: j.get("bias").and_then(|v| v.as_bool()).unwrap_or(false),
            activation: j
                .get("activation")
                .and_then(|v| v.as_str())
                .unwrap_or("silu")
                .to_string(),
            dtype,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct RopeCache {
    pub head_dim: usize,
    pub max_seq: usize,
    /// `[max_seq, head_dim/2]`
    pub cos: Tensor,
    pub sin: Tensor,
}

impl RopeCache {
    pub fn new(head_dim: usize, max_seq: usize, theta: f64, dtype: DType) -> Result<RopeCache> {
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(NnError::Invalid(format!(
                "RoPE head_dim must be positive and even, got {}",
                head_dim
            )));
        }
        if max_seq == 0 {
            return Err(NnError::Invalid(
                "RoPE max_seq must be positive".to_string(),
            ));
        }
        if !(theta > 0.0 && theta.is_finite()) {
            return Err(NnError::Invalid(format!(
                "RoPE theta must be positive and finite, got {}",
                theta
            )));
        }
        let half = head_dim / 2;
        let inv_freq: Vec<f64> = (0..half)
            .map(|j| theta.powf(-(2.0 * j as f64) / head_dim as f64))
            .collect();
        let mut cos = vec![0.0f64; max_seq * half];
        let mut sin = vec![0.0f64; max_seq * half];
        for pos in 0..max_seq {
            for j in 0..half {
                let angle = pos as f64 * inv_freq[j];
                cos[pos * half + j] = angle.cos();
                sin[pos * half + j] = angle.sin();
            }
        }
        Ok(RopeCache {
            head_dim,
            max_seq,
            cos: Tensor::from_slice_with_dtype(&[max_seq, half], &cos, dtype)?,
            sin: Tensor::from_slice_with_dtype(&[max_seq, half], &sin, dtype)?,
        })
    }

    /// Apply rotary position embeddings to `q` of shape `[B, H, T, D]`; rows
    /// `[start_pos, start_pos + T)` of the table are used.  The rotation is
    /// applied to `(x[..., :D/2], x[..., D/2:])` pairs (GPT-NeoX / HF
    /// "rotate_half" convention).
    pub fn apply(&self, q: &Var, start_pos: usize) -> Result<Var> {
        let shape = q.shape();
        if shape.len() != 4 {
            return Err(NnError::Shape(format!(
                "RoPE expects a 4-D [B,H,T,D] tensor, got {:?}",
                shape
            )));
        }
        let (t, d) = (shape[2], shape[3]);
        if d != self.head_dim {
            return Err(NnError::Shape(format!(
                "RoPE head_dim is {} but tensor has {}",
                self.head_dim, d
            )));
        }
        if start_pos + t > self.max_seq {
            return Err(NnError::Shape(format!(
                "RoPE positions {}..{} exceed max_seq {}",
                start_pos,
                start_pos + t,
                self.max_seq
            )));
        }
        let half = d / 2;
        let c = self.cos.narrow(0, start_pos, t)?.contiguous();
        let s = self.sin.narrow(0, start_pos, t)?.contiguous();
        let c_full = N::concat(&[c.clone(), c], -1)?; // [T, D]
        let s_full = N::concat(&[s.clone(), s], -1)?;
        let cos_v = Var::leaf(c_full.unsqueeze(0)?.unsqueeze(0)?.contiguous());
        let sin_v = Var::leaf(s_full.unsqueeze(0)?.unsqueeze(0)?.contiguous());
        let x1 = q.narrow(3, 0, half)?;
        let x2 = q.narrow(3, half, half)?;
        let rot = A::concat(&[x2.neg()?, x1], 3)?;
        let out = A::add(&A::mul(q, &cos_v)?, &A::mul(&rot, &sin_v)?)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// KV cache
// ---------------------------------------------------------------------------

/// Per-layer key/value cache for incremental autoregressive decoding.
#[derive(Clone, Debug, Default)]
pub struct KvCache {
    pub layers: Vec<Option<(Tensor, Tensor)>>,
    pub seq_len: usize,
}

impl KvCache {
    pub fn new(num_layers: usize) -> KvCache {
        KvCache {
            layers: vec![None; num_layers],
            seq_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.layers.iter_mut().for_each(|l| *l = None);
        self.seq_len = 0;
    }

    /// Approximate bytes held by cached K/V tensors.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|(k, v)| (k.numel() + v.numel()) * k.dtype().itemsize())
            .sum()
    }
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Gelu,
    GeluTanh,
    Tanh,
    Silu,
}

impl Activation {
    pub fn from_name(name: &str) -> Result<Activation> {
        match name {
            "relu" => Ok(Activation::Relu),
            "gelu" => Ok(Activation::Gelu),
            "gelu_tanh" => Ok(Activation::GeluTanh),
            "tanh" => Ok(Activation::Tanh),
            "silu" => Ok(Activation::Silu),
            other => Err(NnError::Invalid(format!(
                "unsupported activation '{}'",
                other
            ))),
        }
    }
    pub fn apply(&self, x: &Var) -> Result<Var> {
        Ok(match self {
            Activation::Relu => x.relu()?,
            Activation::Gelu => x.gelu()?,
            Activation::GeluTanh => x.gelu_tanh()?,
            Activation::Tanh => x.tanh()?,
            Activation::Silu => x.silu()?,
        })
    }
}

// ---------------------------------------------------------------------------
// Multi-head attention
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct MultiHeadAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub dropout_p: f64,
    training: bool,
    drop_seed: u64,
    drop_counter: Cell<u64>,
}

impl MultiHeadAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        causal: bool,
        bias: bool,
        dropout_p: f64,
        dtype: DType,
        seed: u64,
    ) -> Result<MultiHeadAttention> {
        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(NnError::Invalid(format!(
                "invalid attention head counts: n_heads={} n_kv_heads={}",
                n_heads, n_kv_heads
            )));
        }
        if hidden_size % n_heads != 0 {
            return Err(NnError::Invalid(format!(
                "hidden_size {} not divisible by n_heads {}",
                hidden_size, n_heads
            )));
        }
        let head_dim = hidden_size / n_heads;
        let kv_dim = n_kv_heads * head_dim;
        let mut q_proj = Linear::new(hidden_size, hidden_size, bias, dtype, derive_seed(seed, 1))?;
        let mut k_proj = Linear::new(hidden_size, kv_dim, bias, dtype, derive_seed(seed, 2))?;
        let mut v_proj = Linear::new(hidden_size, kv_dim, bias, dtype, derive_seed(seed, 3))?;
        let mut o_proj = Linear::new(hidden_size, hidden_size, bias, dtype, derive_seed(seed, 4))?;
        // Default parameter names so a standalone attention module has a unique
        // state dict; `TransformerBlock`/`CausalLM` overwrite them with their
        // hierarchical prefixes.
        q_proj.name = "q_proj".to_string();
        k_proj.name = "k_proj".to_string();
        v_proj.name = "v_proj".to_string();
        o_proj.name = "o_proj".to_string();
        Ok(MultiHeadAttention {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            causal,
            dropout_p,
            training: true,
            drop_seed: derive_seed(seed, 5),
            drop_counter: Cell::new(0),
        })
    }

    /// Number of attention-dropout masks drawn by this module.
    pub fn dropout_counter(&self) -> u64 {
        self.drop_counter.get()
    }

    /// Restore the attention-dropout mask counter from a checkpoint.
    pub fn set_dropout_counter(&self, value: u64) {
        self.drop_counter.set(value);
    }

    /// Seed mixed with the attention-dropout mask counter.
    pub fn dropout_seed(&self) -> u64 {
        self.drop_seed
    }

    /// Restore the attention-dropout seed from a checkpoint.
    pub fn set_dropout_seed(&mut self, seed: u64) {
        self.drop_seed = seed;
    }

    fn project(&self, proj: &Linear, x: &Var, heads: usize) -> Result<Var> {
        let shape = x.shape();
        let (b, t) = (shape[0], shape[1]);
        let y = proj.forward(x)?;
        Ok(y.reshape(&[b, t, heads, self.head_dim])?.transpose(1, 2)?)
    }

    fn expand_kv_var(kv: &Var, n_heads: usize) -> Result<Var> {
        let shape = kv.shape();
        let (b, hkv, s, d) = (shape[0], shape[1], shape[2], shape[3]);
        if hkv == n_heads {
            return Ok(kv.clone());
        }
        let rep = n_heads / hkv;
        Ok(kv
            .unsqueeze(2)?
            .broadcast_to(&[b, hkv, rep, s, d])?
            .reshape(&[b, n_heads, s, d])?)
    }

    fn drop(&self, x: &Var) -> Result<Var> {
        if !self.training || self.dropout_p == 0.0 {
            return Ok(x.clone());
        }
        let c = self.drop_counter.get().wrapping_add(1);
        self.drop_counter.set(c);
        let seed = self
            .drop_seed
            .wrapping_add(c.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Ok(A::dropout(x, self.dropout_p, true, seed)?)
    }

    /// Shared attention core.
    ///
    /// `x` is `[B, T_new, hidden]`; `start_pos` is the absolute position of the
    /// first new token; `cache` holds previously computed `[B, Hkv, S_prev, D]`
    /// keys/values.  Returns `(output [B,T_new,hidden], k_all_tensor, v_all_tensor)`.
    #[allow(clippy::too_many_arguments)]
    fn core(
        &self,
        x: &Var,
        rope: Option<&RopeCache>,
        cache: Option<(&Tensor, &Tensor)>,
        causal: bool,
        start_pos: usize,
    ) -> Result<(Var, Tensor, Tensor)> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(NnError::Shape(format!(
                "attention expects [B, T, hidden], got {:?}",
                shape
            )));
        }
        let (b, t) = (shape[0], shape[1]);
        let mut q = self.project(&self.q_proj, x, self.n_heads)?;
        let mut k_new = self.project(&self.k_proj, x, self.n_kv_heads)?;
        let v_new = self.project(&self.v_proj, x, self.n_kv_heads)?;
        if let Some(r) = rope {
            q = r.apply(&q, start_pos)?;
            k_new = r.apply(&k_new, start_pos)?;
        }
        let (k_all, v_all) = match cache {
            Some((kp, vp)) => {
                if kp.shape()[0] != b || vp.shape()[0] != b {
                    return Err(NnError::Shape(format!(
                        "KV cache batch {} does not match input batch {}",
                        kp.shape()[0],
                        b
                    )));
                }
                let k_cat = N::concat(&[kp.contiguous(), k_new.data().contiguous()], 2)?;
                let v_cat = N::concat(&[vp.contiguous(), v_new.data().contiguous()], 2)?;
                (Var::leaf(k_cat), Var::leaf(v_cat))
            }
            None => {
                if start_pos != 0 {
                    return Err(NnError::Invalid(
                        "non-zero start_pos requires a KV cache".to_string(),
                    ));
                }
                (k_new, v_new)
            }
        };
        let k_all_t = k_all.data().contiguous();
        let v_all_t = v_all.data().contiguous();
        let s = k_all_t.shape()[2];
        let k_exp = Self::expand_kv_var(&k_all, self.n_heads)?;
        let v_exp = Self::expand_kv_var(&v_all, self.n_heads)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = q.matmul(&k_exp.transpose(2, 3)?)?.mul_scalar(scale)?;
        if causal && t > 1 {
            let mut mask = vec![0.0f64; t * s];
            for i in 0..t {
                let q_pos = start_pos + i;
                for j in 0..s {
                    if j > q_pos {
                        mask[i * s + j] = -1.0e9;
                    }
                }
            }
            let mask_t = Tensor::from_slice_with_dtype(&[t, s], &mask, x.dtype())?;
            scores = scores.add(&Var::leaf(mask_t))?;
        } else if !causal {
            // No mask: every query attends to every key.
        }
        let probs = self.drop(&scores.softmax(-1)?)?;
        let ctx = probs.matmul(&v_exp)?; // [B, H, T, D]
        let ctx = ctx
            .transpose(1, 2)?
            .reshape(&[b, t, self.n_heads * self.head_dim])?;
        let out = self.o_proj.forward(&ctx)?;
        Ok((out, k_all_t, v_all_t))
    }

    /// Self-attention forward pass (`x` [B, T, hidden]).
    pub fn forward_attn(&self, x: &Var, rope: Option<&RopeCache>) -> Result<Var> {
        Ok(self.core(x, rope, None, self.causal, 0)?.0)
    }

    /// Cross-attention: queries from `q_in`, keys/values from `kv_in`
    /// (encoder-decoder style, no causal mask).  Both inputs are `[B, T, hidden]`.
    pub fn forward_cross(&self, q_in: &Var, kv_in: &Var, rope: Option<&RopeCache>) -> Result<Var> {
        let q_shape = q_in.shape();
        let kv_shape = kv_in.shape();
        if q_shape.len() != 3 || kv_shape.len() != 3 {
            return Err(NnError::Shape(
                "cross-attention expects 3-D query and key/value inputs".to_string(),
            ));
        }
        let (b, tq) = (q_shape[0], q_shape[1]);
        let tk = kv_shape[1];
        let mut q = self.project(&self.q_proj, q_in, self.n_heads)?;
        let mut k = self.project(&self.k_proj, kv_in, self.n_kv_heads)?;
        let v = self.project(&self.v_proj, kv_in, self.n_kv_heads)?;
        if let Some(r) = rope {
            q = r.apply(&q, 0)?;
            k = r.apply(&k, 0)?;
        }
        let k_exp = Self::expand_kv_var(&k, self.n_heads)?;
        let v_exp = Self::expand_kv_var(&v, self.n_heads)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = q.matmul(&k_exp.transpose(2, 3)?)?.mul_scalar(scale)?;
        let probs = self.drop(&scores.softmax(-1)?)?;
        let ctx = probs.matmul(&v_exp)?;
        let ctx = ctx
            .transpose(1, 2)?
            .reshape(&[b, tq, self.n_heads * self.head_dim])?;
        let _ = tk;
        Ok(self.o_proj.forward(&ctx)?)
    }

    /// Incremental forward pass with KV cache.  `x` is `[B, T_new, hidden]`.
    pub fn forward_cached(
        &self,
        x: &Var,
        rope: Option<&RopeCache>,
        cache: Option<(&Tensor, &Tensor)>,
        start_pos: usize,
    ) -> Result<(Var, Tensor, Tensor)> {
        self.core(x, rope, cache, self.causal, start_pos)
    }

    pub fn parameters(&self) -> Vec<Parameter> {
        let mut p = self.q_proj.parameters();
        p.extend(self.k_proj.parameters());
        p.extend(self.v_proj.parameters());
        p.extend(self.o_proj.parameters());
        p
    }

    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    pub fn is_training(&self) -> bool {
        self.training
    }

    pub fn set_lora_requires(&self, flag: bool) -> Result<()> {
        for l in [&self.q_proj, &self.k_proj, &self.v_proj, &self.o_proj] {
            l.set_requires_grad(flag)?;
        }
        Ok(())
    }

    pub fn merge_lora(&mut self) -> Result<()> {
        for l in [
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.o_proj,
        ] {
            l.merge_lora()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Feed-forward network
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum Mlp {
    Standard {
        fc1: Linear,
        fc2: Linear,
        act: Activation,
    },
    SwiGlu {
        gate: Linear,
        up: Linear,
        down: Linear,
    },
}

#[derive(Clone)]
pub struct FeedForward {
    pub mlp: Mlp,
    pub dropout: Option<Dropout>,
}

impl FeedForward {
    pub fn new(
        hidden: usize,
        intermediate: usize,
        activation: &str,
        bias: bool,
        dtype: DType,
        seed: u64,
    ) -> Result<FeedForward> {
        let mlp = if activation == "silu" {
            Mlp::SwiGlu {
                gate: Linear::new(hidden, intermediate, bias, dtype, derive_seed(seed, 1))?,
                up: Linear::new(hidden, intermediate, bias, dtype, derive_seed(seed, 2))?,
                down: Linear::new(intermediate, hidden, bias, dtype, derive_seed(seed, 3))?,
            }
        } else {
            Mlp::Standard {
                fc1: Linear::new(hidden, intermediate, bias, dtype, derive_seed(seed, 1))?,
                fc2: Linear::new(intermediate, hidden, bias, dtype, derive_seed(seed, 2))?,
                act: Activation::from_name(activation)?,
            }
        };
        Ok(FeedForward { mlp, dropout: None })
    }

    pub fn forward_ff(&self, x: &Var) -> Result<Var> {
        match &self.mlp {
            Mlp::Standard { fc1, fc2, act } => {
                let h = fc1.forward(x)?;
                let h = act.apply(&h)?;
                let h = match &self.dropout {
                    Some(d) => d.forward(&h)?,
                    None => h,
                };
                Ok(fc2.forward(&h)?)
            }
            Mlp::SwiGlu { gate, up, down } => {
                let g = gate.forward(x)?.silu()?;
                let u = up.forward(x)?;
                let h = g.mul(&u)?;
                let h = match &self.dropout {
                    Some(d) => d.forward(&h)?,
                    None => h,
                };
                Ok(down.forward(&h)?)
            }
        }
    }

    pub fn parameters(&self) -> Vec<Parameter> {
        match &self.mlp {
            Mlp::Standard { fc1, fc2, .. } => {
                let mut p = fc1.parameters();
                p.extend(fc2.parameters());
                p
            }
            Mlp::SwiGlu { gate, up, down } => {
                let mut p = gate.parameters();
                p.extend(up.parameters());
                p.extend(down.parameters());
                p
            }
        }
    }

    pub fn set_training(&mut self, training: bool) {
        if let Some(d) = &mut self.dropout {
            d.set_training(training);
        }
    }

    pub fn set_lora_requires(&self, flag: bool) -> Result<()> {
        match &self.mlp {
            Mlp::Standard { fc1, fc2, .. } => {
                fc1.set_requires_grad(flag)?;
                fc2.set_requires_grad(flag)?;
            }
            Mlp::SwiGlu { gate, up, down } => {
                gate.set_requires_grad(flag)?;
                up.set_requires_grad(flag)?;
                down.set_requires_grad(flag)?;
            }
        }
        Ok(())
    }

    pub fn merge_lora(&mut self) -> Result<()> {
        match &mut self.mlp {
            Mlp::Standard { fc1, fc2, .. } => {
                fc1.merge_lora()?;
                fc2.merge_lora()?;
            }
            Mlp::SwiGlu { gate, up, down } => {
                gate.merge_lora()?;
                up.merge_lora()?;
                down.merge_lora()?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Transformer block
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct TransformerBlock {
    pub attn: MultiHeadAttention,
    pub norm1: NormLayer,
    pub norm2: NormLayer,
    pub mlp: FeedForward,
    training: bool,
}

impl TransformerBlock {
    pub fn new(cfg: &ModelConfig, block_idx: usize, seed: u64) -> Result<TransformerBlock> {
        let prefix = format!("blocks.{}", block_idx);
        let mut attn = MultiHeadAttention::new(
            cfg.hidden_size,
            cfg.num_heads,
            cfg.num_kv_heads,
            true,
            cfg.bias,
            cfg.dropout,
            cfg.dtype,
            derive_seed(seed, 100 + block_idx as u64),
        )?;
        attn.q_proj.name = format!("{}.attn.q_proj", prefix);
        attn.k_proj.name = format!("{}.attn.k_proj", prefix);
        attn.v_proj.name = format!("{}.attn.v_proj", prefix);
        attn.o_proj.name = format!("{}.attn.o_proj", prefix);
        let norm1 = if cfg.rms_norm {
            NormLayer::rms(cfg.hidden_size, cfg.eps, cfg.dtype)?
        } else {
            NormLayer::layer(cfg.hidden_size, cfg.eps, cfg.dtype)?
        }
        .with_name(&format!("{}.norm1", prefix));
        let norm2 = if cfg.rms_norm {
            NormLayer::rms(cfg.hidden_size, cfg.eps, cfg.dtype)?
        } else {
            NormLayer::layer(cfg.hidden_size, cfg.eps, cfg.dtype)?
        }
        .with_name(&format!("{}.norm2", prefix));
        let mut mlp = FeedForward::new(
            cfg.hidden_size,
            cfg.intermediate_size,
            &cfg.activation,
            cfg.bias,
            cfg.dtype,
            derive_seed(seed, 200 + block_idx as u64),
        )?;
        match &mut mlp.mlp {
            Mlp::Standard { fc1, fc2, .. } => {
                fc1.name = format!("{}.mlp.fc1", prefix);
                fc2.name = format!("{}.mlp.fc2", prefix);
            }
            Mlp::SwiGlu { gate, up, down } => {
                gate.name = format!("{}.mlp.gate", prefix);
                up.name = format!("{}.mlp.up", prefix);
                down.name = format!("{}.mlp.down", prefix);
            }
        }
        if cfg.dropout > 0.0 {
            mlp.dropout = Some(Dropout::new(
                cfg.dropout,
                derive_seed(seed, 300 + block_idx as u64),
            )?);
        }
        Ok(TransformerBlock {
            attn,
            norm1,
            norm2,
            mlp,
            training: true,
        })
    }

    fn norm1_forward(&self, x: &Var) -> Result<Var> {
        self.norm1.norm(x)
    }
    fn norm2_forward(&self, x: &Var) -> Result<Var> {
        self.norm2.norm(x)
    }

    pub fn forward_block(&self, x: &Var, rope: Option<&RopeCache>) -> Result<Var> {
        let h = self.norm1_forward(x)?;
        let a = self.attn.forward_attn(&h, rope)?;
        let x = x.add(&a)?;
        let h2 = self.norm2_forward(&x)?;
        let m = self.mlp.forward_ff(&h2)?;
        Ok(x.add(&m)?)
    }

    pub fn forward_cached(
        &self,
        x: &Var,
        rope: Option<&RopeCache>,
        cache: Option<(&Tensor, &Tensor)>,
        start_pos: usize,
    ) -> Result<(Var, Tensor, Tensor)> {
        let h = self.norm1_forward(x)?;
        let (a, k, v) = self.attn.forward_cached(&h, rope, cache, start_pos)?;
        let x = x.add(&a)?;
        let h2 = self.norm2_forward(&x)?;
        let m = self.mlp.forward_ff(&h2)?;
        Ok((x.add(&m)?, k, v))
    }

    pub fn parameters(&self) -> Vec<Parameter> {
        let mut p = self.attn.parameters();
        p.extend(self.norm1.parameters());
        p.extend(self.norm2.parameters());
        p.extend(self.mlp.parameters());
        p
    }

    pub fn set_training(&mut self, training: bool) {
        self.training = training;
        self.attn.set_training(training);
        self.mlp.set_training(training);
    }

    pub fn is_training(&self) -> bool {
        self.training
    }
}

// ---------------------------------------------------------------------------
// Causal language model
// ---------------------------------------------------------------------------

/// A decoder-only transformer language model.
///
/// Logits for tokens `[B, T]` are `[B, T, vocab]`.  With `use_rope = false`
/// learned absolute position embeddings are used.  `forward_cached` performs
/// incremental decoding with a [`KvCache`] so each generated token costs one
/// query position instead of a full re-prefill.
#[derive(Clone)]
struct FastPathCache {
    config: ModelConfig,
    weights: Vec<Tensor>,
    engine: crate::infer::CausalLMEngine,
}

#[derive(Clone)]
pub struct CausalLM {
    pub config: ModelConfig,
    pub token_emb: Embedding,
    pub position_emb: Option<Embedding>,
    pub blocks: Vec<TransformerBlock>,
    pub norm_f: NormLayer,
    pub lm_head: Option<Linear>,
    pub rope: Option<RopeCache>,
    /// Lazily built plain-tensor execution plan for inference calls.  Shared
    /// between clones of the model and rebuilt whenever the config or any
    /// parameter storage changes.
    fast_cache: Arc<Mutex<Option<FastPathCache>>>,
}

impl CausalLM {
    pub fn new(config: ModelConfig, seed: u64) -> Result<CausalLM> {
        config.validate()?;
        let s = derive_seed(seed, 0);
        let token_emb = Embedding::new(
            config.vocab_size,
            config.hidden_size,
            config.dtype,
            derive_seed(s, 1),
        )?
        .with_name("token_emb");
        let position_emb = if config.use_rope {
            None
        } else {
            Some(
                Embedding::new(
                    config.max_seq_len,
                    config.hidden_size,
                    config.dtype,
                    derive_seed(s, 2),
                )?
                .with_name("position_emb"),
            )
        };
        let rope = if config.use_rope {
            Some(RopeCache::new(
                config.head_dim(),
                config.max_seq_len,
                config.rope_theta,
                config.dtype,
            )?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            blocks.push(TransformerBlock::new(
                &config,
                i,
                derive_seed(s, 10 + i as u64),
            )?);
        }
        let norm_f = if config.rms_norm {
            NormLayer::rms(config.hidden_size, config.eps, config.dtype)?
        } else {
            NormLayer::layer(config.hidden_size, config.eps, config.dtype)?
        }
        .with_name("norm_f");
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(
                Linear::new(
                    config.hidden_size,
                    config.vocab_size,
                    false,
                    config.dtype,
                    derive_seed(s, 3),
                )?
                .with_name("lm_head"),
            )
        };
        Ok(CausalLM {
            config,
            token_emb,
            position_emb,
            blocks,
            norm_f,
            lm_head,
            rope,
            fast_cache: Arc::new(Mutex::new(None)),
        })
    }

    fn push_linear_weights(l: &Linear, out: &mut Vec<Tensor>) {
        out.push(l.weight.data());
        if let Some(b) = &l.bias {
            out.push(b.data());
        }
    }

    fn push_norm_weights(n: &NormLayer, out: &mut Vec<Tensor>) {
        match n {
            NormLayer::Layer(l) => {
                out.push(l.weight.data());
                out.push(l.bias.data());
            }
            NormLayer::Rms(r) => out.push(r.weight.data()),
        }
    }

    /// Snapshot every parameter tensor whose contents feed the forward pass.
    /// Keeping the `Tensor` clones alive pins each storage allocation so that
    /// any replacement (or copy-on-write mutation) is detected by pointer
    /// comparison in `fast_engine`.
    fn weight_snapshot(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        out.push(self.token_emb.weight.data());
        if let Some(pe) = &self.position_emb {
            out.push(pe.weight.data());
        }
        for b in &self.blocks {
            for l in [
                &b.attn.q_proj,
                &b.attn.k_proj,
                &b.attn.v_proj,
                &b.attn.o_proj,
            ] {
                Self::push_linear_weights(l, &mut out);
            }
            Self::push_norm_weights(&b.norm1, &mut out);
            Self::push_norm_weights(&b.norm2, &mut out);
            match &b.mlp.mlp {
                Mlp::Standard { fc1, fc2, .. } => {
                    Self::push_linear_weights(fc1, &mut out);
                    Self::push_linear_weights(fc2, &mut out);
                }
                Mlp::SwiGlu { gate, up, down } => {
                    Self::push_linear_weights(gate, &mut out);
                    Self::push_linear_weights(up, &mut out);
                    Self::push_linear_weights(down, &mut out);
                }
            }
        }
        Self::push_norm_weights(&self.norm_f, &mut out);
        if let Some(h) = &self.lm_head {
            Self::push_linear_weights(h, &mut out);
        }
        out
    }

    fn fast_path_eligible(&self) -> bool {
        if self.config.dtype != DType::F32 || self.config.dropout != 0.0 {
            return false;
        }
        if self.blocks.iter().any(|b| !b.attn.causal) {
            return false;
        }
        let no_lora = |l: &Linear| l.lora.is_none();
        if self.lm_head.as_ref().map_or(false, |h| !no_lora(h)) {
            return false;
        }
        self.blocks.iter().all(|b| {
            no_lora(&b.attn.q_proj)
                && no_lora(&b.attn.k_proj)
                && no_lora(&b.attn.v_proj)
                && no_lora(&b.attn.o_proj)
                && match &b.mlp.mlp {
                    Mlp::Standard { fc1, fc2, .. } => no_lora(fc1) && no_lora(fc2),
                    Mlp::SwiGlu { gate, up, down } => no_lora(gate) && no_lora(up) && no_lora(down),
                }
        })
    }

    fn fast_engine(&self) -> Result<Option<crate::infer::CausalLMEngine>> {
        if !self.fast_path_eligible() {
            return Ok(None);
        }
        let snapshot = self.weight_snapshot();
        let mut guard = self
            .fast_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cache) = guard.as_ref() {
            if cache.config == self.config
                && cache.weights.len() == snapshot.len()
                && cache.weights.iter().zip(snapshot.iter()).all(|(a, b)| {
                    // Sharing the allocation alone is not enough: a parameter
                    // can be replaced by a different view (shape, strides,
                    // offset, dtype or device) over the same storage.  Every
                    // component that feeds the cached fast weights must match.
                    a.shares_storage_with(b)
                        && a.shape() == b.shape()
                        && a.strides() == b.strides()
                        && a.storage_offset() == b.storage_offset()
                        && a.dtype() == b.dtype()
                        && a.device() == b.device()
                })
            {
                return Ok(Some(cache.engine.clone()));
            }
        }
        let engine = match crate::infer::CausalLMEngine::from_causal_lm(self, None) {
            Ok(e) => e,
            // Unsupported layouts fall back to the generic autograd-free path
            // (which performs its own validation and reports its own errors).
            Err(_) => return Ok(None),
        };
        *guard = Some(FastPathCache {
            config: self.config.clone(),
            weights: snapshot,
            engine: engine.clone(),
        });
        Ok(Some(engine))
    }

    /// Number of scalar parameters.
    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }

    fn validate_token_ids(tokens: &Tensor) -> Result<Vec<i64>> {
        if tokens.ndim() != 2 {
            return Err(NnError::Shape(format!(
                "token ids must have shape [B, T], got {:?}",
                tokens.shape()
            )));
        }
        if !tokens.dtype().is_int() {
            return Err(NnError::Invalid(format!(
                "token ids must be integer, got {}",
                tokens.dtype().name()
            )));
        }
        if tokens.numel() == 0 {
            return Err(NnError::Invalid("token id tensor is empty".to_string()));
        }
        Ok(tokens.contiguous().to_vec_i64())
    }

    fn embeddings(&self, tokens: &Tensor, start_pos: usize) -> Result<Var> {
        let shape = tokens.shape();
        let t = shape[1];
        let ids = Self::validate_token_ids(tokens)?;
        for &id in &ids {
            if id < 0 || id as usize >= self.config.vocab_size {
                return Err(NnError::IndexOutOfBoundsFmt(format!(
                    "token id {} out of range for vocabulary size {}",
                    id, self.config.vocab_size
                )));
            }
        }
        let mut x = self.token_emb.forward_ids(tokens)?;
        if let Some(pe) = &self.position_emb {
            if start_pos + t > self.config.max_seq_len {
                return Err(NnError::Shape(format!(
                    "sequence positions {}..{} exceed max_seq_len {}",
                    start_pos,
                    start_pos + t,
                    self.config.max_seq_len
                )));
            }
            let pos_ids = Tensor::from_slice_i64(
                &[1, t],
                &(start_pos..start_pos + t)
                    .map(|p| p as i64)
                    .collect::<Vec<_>>(),
            )?;
            let pos = pe.forward_ids(&pos_ids)?; // [1, T, H]
            if shape[0] > 1 {
                x = x.add(&pos.broadcast_to(&[shape[0], t, self.config.hidden_size])?)?;
            } else {
                x = x.add(&pos)?;
            }
        }
        Ok(x)
    }

    fn logits_from_hidden(&self, x: &Var) -> Result<Var> {
        let h = self.norm_f.norm(x)?;
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => {
                // Tied embeddings: h [B, T, H] @ token_emb.weight^T [H, V]
                let w_t = self.token_emb.weight.t()?;
                Ok(h.matmul(&w_t)?)
            }
        }
    }

    /// Full forward pass over token ids `[B, T]` returning logits `[B, T, V]`.
    pub fn forward_tokens(&self, tokens: &Tensor) -> Result<Var> {
        let shape = tokens.shape();
        if tokens.ndim() != 2 {
            return Err(NnError::Shape(format!(
                "CausalLM.forward expects tokens [B, T], got {:?}",
                shape
            )));
        }
        let t = shape[1];
        if t == 0 {
            return Err(NnError::Invalid(
                "cannot run the model on an empty sequence".to_string(),
            ));
        }
        if t > self.config.max_seq_len {
            return Err(NnError::Shape(format!(
                "sequence length {} exceeds max_seq_len {}",
                t, self.config.max_seq_len
            )));
        }
        if !nyx_autograd::is_grad_enabled() {
            if let Some(engine) = self.fast_engine()? {
                let logits = engine.forward_tokens(tokens)?;
                return Ok(Var::leaf(logits));
            }
        }
        let mut x = self.embeddings(tokens, 0)?;
        for block in &self.blocks {
            x = block.forward_block(&x, self.rope.as_ref())?;
        }
        self.logits_from_hidden(&x)
    }

    /// Incremental forward over new token ids (single batch of size 1) using
    /// and updating `cache`.  Returns logits `[1, 1, V]` for the last token.
    pub fn forward_cached(&self, token_ids: &[u32], cache: &mut KvCache) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(NnError::Invalid(
                "forward_cached requires at least one token".to_string(),
            ));
        }
        // `forward_cached` returns plain logits (no autograd graph), so the
        // plain-tensor plan is always valid here regardless of grad mode.
        if let Some(engine) = self.fast_engine()? {
            let mut icache = crate::infer::InferKvCache {
                layers: cache.layers.clone(),
                seq_len: cache.seq_len,
            };
            let logits = engine.forward_cached(token_ids, &mut icache)?;
            cache.layers = icache.layers;
            cache.seq_len = icache.seq_len;
            return Ok(logits);
        }
        if cache.layers.len() != self.blocks.len() {
            if cache.layers.is_empty() && cache.seq_len == 0 {
                cache.layers = vec![None; self.blocks.len()];
            } else {
                return Err(NnError::Invalid(format!(
                    "KV cache has {} layers but model has {}",
                    cache.layers.len(),
                    self.blocks.len()
                )));
            }
        }
        let t_new = token_ids.len();
        let start = cache.seq_len;
        if start + t_new > self.config.max_seq_len {
            return Err(NnError::Shape(format!(
                "KV cache position {} + {} exceeds max_seq_len {}",
                start, t_new, self.config.max_seq_len
            )));
        }
        for &id in token_ids {
            if id as usize >= self.config.vocab_size {
                return Err(NnError::Invalid(format!(
                    "token id {} out of range for vocabulary size {}",
                    id, self.config.vocab_size
                )));
            }
        }
        let ids = Tensor::from_slice_i64(
            &[1, t_new],
            &token_ids.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        )?;
        let x = self.embeddings(&ids, start)?;
        let mut h = x;
        let mut new_cache: Vec<Option<(Tensor, Tensor)>> = Vec::with_capacity(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            let cached_ref = cache.layers[i].as_ref().map(|(k, v)| (k, v));
            let (out, k, v) = block.forward_cached(&h, self.rope.as_ref(), cached_ref, start)?;
            new_cache.push(Some((k, v)));
            h = out;
        }
        cache.layers = new_cache;
        cache.seq_len = start + t_new;
        let logits_var = self.logits_from_hidden(&h)?; // [1, T_new, V]
        let logits = logits_var.data().contiguous();
        let v = self.config.vocab_size;
        // Take the last position only: [1, 1, V].
        let last = logits.narrow(1, t_new - 1, 1)?.contiguous();
        Ok(last.reshape(&[1, 1, v])?.contiguous())
    }

    /// Enable or disable training mode (dropout).
    pub fn set_training_all(&mut self, training: bool) {
        for b in &mut self.blocks {
            b.set_training(training);
        }
    }

    /// Whether any attention block is still in training mode (stochastic
    /// dropout active).  Generation refuses to run in that state when the
    /// model uses dropout.
    pub fn any_training(&self) -> bool {
        self.blocks.iter().any(|b| b.attn.is_training())
    }

    /// Snapshot all stochastic dropout mask counters in a stable order:
    /// two entries per block (attention dropout, MLP dropout).
    pub fn dropout_counters(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.blocks.len() * 2);
        for b in &self.blocks {
            out.push(b.attn.dropout_counter());
            out.push(b.mlp.dropout.as_ref().map(|d| d.counter()).unwrap_or(0));
        }
        out
    }

    /// Snapshot stochastic dropout state `(seed, counter)` in a stable order:
    /// two entries per block (attention dropout, MLP dropout; `(0, 0)` when a
    /// block has no MLP dropout configured).
    pub fn dropout_state(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::with_capacity(self.blocks.len() * 2);
        for b in &self.blocks {
            out.push((b.attn.dropout_seed(), b.attn.dropout_counter()));
            match &b.mlp.dropout {
                Some(d) => out.push((d.seed(), d.counter())),
                None => out.push((0, 0)),
            }
        }
        out
    }

    /// Restore stochastic dropout seeds and mask counters saved by
    /// [`CausalLM::dropout_state`].  Both are required: model loading rebuilds
    /// modules from `config.json`, which does not carry the construction seed.
    pub fn restore_dropout_state(&mut self, states: &[(u64, u64)]) -> Result<()> {
        let expected = self.blocks.len() * 2;
        if states.len() != expected {
            return Err(NnError::Format(format!(
                "dropout state has {} entries, expected {}",
                states.len(),
                expected
            )));
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let (aseed, acount) = states[2 * i];
            b.attn.set_dropout_seed(aseed);
            b.attn.set_dropout_counter(acount);
            if let Some(d) = b.mlp.dropout.as_mut() {
                let (mseed, mcount) = states[2 * i + 1];
                d.set_seed(mseed);
                d.set_counter(mcount);
            }
        }
        Ok(())
    }

    /// Attach LoRA adapters to every attention and feed-forward projection and
    /// freeze embeddings, norms and the LM head.  Only adapters remain trainable.
    pub fn apply_lora(&mut self, rank: usize, alpha: f64, seed: u64) -> Result<usize> {
        self.token_emb.weight.set_requires_grad(false)?;
        if let Some(pe) = &self.position_emb {
            pe.weight.set_requires_grad(false)?;
        }
        for p in self.norm_f.parameters() {
            p.var.set_requires_grad(false)?;
        }
        if let Some(h) = &self.lm_head {
            h.set_requires_grad(false)?;
        }
        let mut count = 0usize;
        for (i, b) in self.blocks.iter_mut().enumerate() {
            for p in b.norm1.parameters() {
                p.var.set_requires_grad(false)?;
            }
            for p in b.norm2.parameters() {
                p.var.set_requires_grad(false)?;
            }
            let s = derive_seed(seed, 5000 + i as u64);
            for (j, l) in [
                &mut b.attn.q_proj,
                &mut b.attn.k_proj,
                &mut b.attn.v_proj,
                &mut b.attn.o_proj,
            ]
            .into_iter()
            .enumerate()
            {
                if l.lora.is_none() {
                    l.attach_lora(rank, alpha, derive_seed(s, j as u64))?;
                    count += 1;
                }
            }
            match &mut b.mlp.mlp {
                Mlp::Standard { fc1, fc2, .. } => {
                    for (j, l) in [fc1, fc2].into_iter().enumerate() {
                        if l.lora.is_none() {
                            l.attach_lora(rank, alpha, derive_seed(s, 10 + j as u64))?;
                            count += 1;
                        }
                    }
                }
                Mlp::SwiGlu { gate, up, down } => {
                    for (j, l) in [gate, up, down].into_iter().enumerate() {
                        if l.lora.is_none() {
                            l.attach_lora(rank, alpha, derive_seed(s, 10 + j as u64))?;
                            count += 1;
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    /// Merge all LoRA adapters into base weights and unfreeze the parameters.
    pub fn merge_lora(&mut self) -> Result<()> {
        for b in &mut self.blocks {
            b.attn.merge_lora()?;
            b.mlp.merge_lora()?;
            for p in b.norm1.parameters() {
                p.var.set_requires_grad(true)?;
            }
            for p in b.norm2.parameters() {
                p.var.set_requires_grad(true)?;
            }
        }
        self.token_emb.weight.set_requires_grad(true)?;
        if let Some(pe) = &self.position_emb {
            pe.weight.set_requires_grad(true)?;
        }
        for p in self.norm_f.parameters() {
            p.var.set_requires_grad(true)?;
        }
        if let Some(h) = &self.lm_head {
            h.set_requires_grad(true)?;
        }
        Ok(())
    }

    /// Write `config.json` and `model.safetensors` into `dir`.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        fs::write(dir.join("config.json"), self.config.to_json().stringify())?;
        crate::formats::safetensors::save_file(dir.join("model.safetensors"), &self.state_dict())?;
        Ok(())
    }

    /// Load a model saved by [`CausalLM::save`].  Validates config, tensor
    /// names, shapes and dtypes; any mismatch is an error.
    pub fn load(dir: impl AsRef<Path>) -> Result<CausalLM> {
        let dir = dir.as_ref();
        let cfg_text = fs::read_to_string(dir.join("config.json"))?;
        let cfg_json = Json::parse(&cfg_text)?;
        let config = ModelConfig::from_json(&cfg_json)?;
        let tensors = crate::formats::safetensors::load_file(dir.join("model.safetensors"))?;
        let mut model = CausalLM::new(config, 0)?;
        model.load_state_dict(&tensors)?;
        Ok(model)
    }
}

impl Module for CausalLM {
    fn forward(&self, x: &Var) -> Result<Var> {
        self.forward_tokens(&x.data())
    }

    fn parameters(&self) -> Vec<Parameter> {
        let mut p = self.token_emb.parameters();
        if let Some(pe) = &self.position_emb {
            p.extend(pe.parameters());
        }
        for b in &self.blocks {
            p.extend(b.parameters());
        }
        p.extend(self.norm_f.parameters());
        if let Some(h) = &self.lm_head {
            p.extend(h.parameters());
        }
        p
    }

    fn set_training(&mut self, training: bool) {
        self.set_training_all(training);
    }

    fn training(&self) -> bool {
        true
    }
}

// Small helper so the embedding validation error has a stable variant without
// depending on a runtime-specific error type.
impl NnError {
    #[allow(non_snake_case)]
    fn IndexOutOfBoundsFmt(msg: String) -> NnError {
        NnError::Shape(msg)
    }
}

#[allow(dead_code)]
fn _keep_imports(_: Option<(LayerNorm, RmsNorm)>) {}
