//! Hugging Face Llama-style `config.json` and checkpoint mapping.
//!
//! This module maps the validated subset of HF Llama/Mistral causal-LM assets
//! that matches NYXO's architecture exactly:
//!
//! * RMSNorm pre-norm blocks (`rms_norm_eps`), RoPE (`rope_theta`, no scaling)
//! * multi-head / grouped-query attention with `o_proj` and no sliding window
//! * gated SiLU MLP (`gate_proj` / `up_proj` / `down_proj`)
//! * tied or untied `lm_head`
//!
//! Everything outside that subset (MoE, sliding-window attention, rope
//! scaling, QK-norm, mixed attention/MLP bias flags, unknown activation or
//! quantized checkpoints, sharded index files) is rejected with an explicit
//! error instead of being approximated.  Loaded floating-point tensors are
//! upcast to f32; NYXO always runs the loaded model in f32.
//!
//! Weight-name mapping (`hf_to_nyxo_state_dict` / `nyxo_to_hf_state_dict`):
//!
//! | Hugging Face | NYXO |
//! |---|---|
//! | `model.embed_tokens.weight` | `token_emb.weight` |
//! | `model.layers.N.self_attn.{q,k,v,o}_proj.{weight,bias}` | `blocks.N.attn.{q,k,v,o}_proj.{weight,bias}` |
//! | `model.layers.N.input_layernorm.weight` | `blocks.N.norm1.weight` |
//! | `model.layers.N.post_attention_layernorm.weight` | `blocks.N.norm2.weight` |
//! | `model.layers.N.mlp.gate_proj.weight` | `blocks.N.mlp.gate.weight` |
//! | `model.layers.N.mlp.up_proj.weight` | `blocks.N.mlp.up.weight` |
//! | `model.layers.N.mlp.down_proj.weight` | `blocks.N.mlp.down.weight` |
//! | `model.norm.weight` | `norm_f.weight` |
//! | `lm_head.weight` | `lm_head.weight` |

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use nyx_json::Json;
use nyx_tensor::{DType, Tensor};

use crate::formats::safetensors;
use crate::layers::Module;
use crate::transformer::{CausalLM, ModelConfig};
use crate::{NnError, Result};

fn req_usize(j: &Json, key: &str) -> Result<usize> {
    let v = j
        .get(key)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| NnError::Format(format!("HF config missing integer '{}'", key)))?;
    if v <= 0 {
        return Err(NnError::Format(format!(
            "HF config '{}' must be positive, got {}",
            key, v
        )));
    }
    Ok(v as usize)
}

fn req_f64(j: &Json, key: &str) -> Result<f64> {
    let v = j
        .get(key)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| NnError::Format(format!("HF config missing number '{}'", key)))?;
    if !(v > 0.0 && v.is_finite()) {
        return Err(NnError::Format(format!(
            "HF config '{}' must be positive and finite, got {}",
            key, v
        )));
    }
    Ok(v)
}

impl ModelConfig {
    /// Parse a Hugging Face Llama/Mistral-style `config.json` into a
    /// [`ModelConfig`].  Unsupported HF features fail explicitly.
    pub fn from_hf_json(j: &Json) -> Result<ModelConfig> {
        if j.as_object().is_none() {
            return Err(NnError::Format(
                "HF config.json root must be a JSON object".to_string(),
            ));
        }
        let archs = j
            .get("architectures")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                NnError::Format("HF config missing 'architectures' array".to_string())
            })?;
        let mut arch_ok = false;
        for a in archs {
            match a.as_str() {
                Some("LlamaForCausalLM") | Some("MistralForCausalLM") => arch_ok = true,
                _ => {}
            }
        }
        if !arch_ok {
            return Err(NnError::Format(format!(
                "unsupported HF architectures {:?} (supported: LlamaForCausalLM, MistralForCausalLM)",
                archs
                    .iter()
                    .map(|a| a.as_str().unwrap_or("<non-string>").to_string())
                    .collect::<Vec<_>>()
            )));
        }
        if let Some(mt) = j.get("model_type") {
            let mt = mt.as_str().unwrap_or("");
            if mt != "llama" && mt != "mistral" {
                return Err(NnError::Format(format!(
                    "unsupported HF model_type '{}' (supported: llama, mistral)",
                    mt
                )));
            }
        }
        // Reject HF features that this architecture mapping cannot represent.
        if let Some(rs) = j.get("rope_scaling") {
            if !rs.is_null() {
                return Err(NnError::Format(
                    "HF rope_scaling is not supported (only unscaled RoPE is mapped)".to_string(),
                ));
            }
        }
        for key in ["sliding_window", "quantization_config"] {
            if let Some(v) = j.get(key) {
                if !v.is_null() {
                    if key == "sliding_window" && v.as_i64().is_none() {
                        // Some configs write null or an object; any non-null is rejected.
                    }
                    return Err(NnError::Format(format!(
                        "HF config '{}' is not supported by the NYXO Llama mapping",
                        key
                    )));
                }
            }
        }
        if let Some(v) = j.get("use_sliding_window") {
            if v.as_bool() == Some(true) {
                return Err(NnError::Format(
                    "HF use_sliding_window=true is not supported".to_string(),
                ));
            }
        }
        if let Some(v) = j.get("num_local_experts") {
            if v.as_i64().unwrap_or(0) > 0 {
                return Err(NnError::Format(
                    "HF MoE configs (num_local_experts > 0) are not supported".to_string(),
                ));
            }
        }
        let vocab_size = req_usize(j, "vocab_size")?;
        let hidden_size = req_usize(j, "hidden_size")?;
        let intermediate_size = req_usize(j, "intermediate_size")?;
        let num_layers = req_usize(j, "num_hidden_layers")?;
        let num_heads = req_usize(j, "num_attention_heads")?;
        let num_kv_heads = match j.get("num_key_value_heads") {
            Some(v) if !v.is_null() => {
                let n = v.as_i64().ok_or_else(|| {
                    NnError::Format("HF 'num_key_value_heads' must be an integer".to_string())
                })?;
                if n <= 0 {
                    return Err(NnError::Format(
                        "HF 'num_key_value_heads' must be positive".to_string(),
                    ));
                }
                n as usize
            }
            _ => num_heads,
        };
        let max_seq_len = req_usize(j, "max_position_embeddings")?;
        if let Some(hd) = j.get("head_dim") {
            if !hd.is_null() {
                let v = hd.as_i64().unwrap_or(-1);
                if hidden_size % num_heads != 0 || v != (hidden_size / num_heads) as i64 {
                    return Err(NnError::Format(format!(
                        "HF explicit head_dim {} does not match hidden_size/num_attention_heads ({} / {})",
                        v, hidden_size, num_heads
                    )));
                }
            }
        }
        let eps = match j.get("rms_norm_eps") {
            Some(_) => req_f64(j, "rms_norm_eps")?,
            None => 1e-5,
        };
        let rope_theta = match j.get("rope_theta") {
            Some(_) => req_f64(j, "rope_theta")?,
            None => 10000.0,
        };
        let tie_embeddings = j
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let attention_bias = j
            .get("attention_bias")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mlp_bias = j.get("mlp_bias").and_then(|v| v.as_bool()).unwrap_or(false);
        if attention_bias != mlp_bias {
            return Err(NnError::Format(format!(
                "HF mixed bias flags (attention_bias={}, mlp_bias={}) are not representable; NYXO uses one bias flag for all linear layers",
                attention_bias, mlp_bias
            )));
        }
        let hidden_act = j
            .get("hidden_act")
            .and_then(|v| v.as_str())
            .unwrap_or("silu");
        if hidden_act != "silu" {
            return Err(NnError::Format(format!(
                "unsupported HF hidden_act '{}' (only 'silu' gated MLP maps to NYXO)",
                hidden_act
            )));
        }
        match j.get("torch_dtype").and_then(|v| v.as_str()) {
            None => {}
            Some("float32") | Some("float16") | Some("bfloat16") => {}
            Some(other) => {
                return Err(NnError::Format(format!(
                "unsupported HF torch_dtype '{}' (supported: float32, float16, bfloat16 or null)",
                other
            )))
            }
        }
        let cfg = ModelConfig {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            max_seq_len,
            rope_theta,
            rms_norm: true,
            use_rope: true,
            tie_embeddings,
            dropout: 0.0,
            eps,
            bias: attention_bias,
            activation: "silu".to_string(),
            // NYXO executes loaded checkpoints in f32; HF container dtype may
            // be f16/bf16 and is handled during tensor conversion.
            dtype: DType::F32,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Emit a Hugging Face Llama-style `config.json` for this configuration.
    /// Requires the gated-SiLU RMSNorm RoPE architecture that HF Llama maps.
    pub fn to_hf_json(&self) -> Result<Json> {
        self.validate()?;
        if self.activation != "silu" || !self.rms_norm || !self.use_rope {
            return Err(NnError::Format(format!(
                "model configuration (activation='{}', rms_norm={}, use_rope={}) cannot be represented as a Hugging Face Llama config",
                self.activation, self.rms_norm, self.use_rope
            )));
        }
        let mut o = Json::obj();
        o.set(
            "architectures",
            Json::Array(vec![Json::str("LlamaForCausalLM")]),
        );
        o.set("model_type", Json::str("llama"));
        o.set("vocab_size", Json::int(self.vocab_size as i64));
        o.set("hidden_size", Json::int(self.hidden_size as i64));
        o.set(
            "intermediate_size",
            Json::int(self.intermediate_size as i64),
        );
        o.set("num_hidden_layers", Json::int(self.num_layers as i64));
        o.set("num_attention_heads", Json::int(self.num_heads as i64));
        o.set("num_key_value_heads", Json::int(self.num_kv_heads as i64));
        o.set(
            "max_position_embeddings",
            Json::int(self.max_seq_len as i64),
        );
        o.set("rms_norm_eps", Json::float(self.eps));
        o.set("rope_theta", Json::float(self.rope_theta));
        o.set("hidden_act", Json::str("silu"));
        o.set("tie_word_embeddings", Json::Bool(self.tie_embeddings));
        o.set("attention_bias", Json::Bool(self.bias));
        o.set("mlp_bias", Json::Bool(self.bias));
        o.set("torch_dtype", Json::str("float32"));
        o.set("use_cache", Json::Bool(true));
        Ok(o)
    }
}

/// All `(nyxo_name, hf_name)` pairs for linear/norm/embedding weights of a
/// configuration (the entries with `hf_name == None` are NYXO-only, such as
/// `lm_head.weight` of a tied model).
fn weight_name_pairs(cfg: &ModelConfig) -> Vec<(String, Option<String>)> {
    let mut pairs: Vec<(String, Option<String>)> = Vec::new();
    pairs.push((
        "token_emb.weight".to_string(),
        Some("model.embed_tokens.weight".to_string()),
    ));
    for i in 0..cfg.num_layers {
        let prefix = format!("blocks.{}", i);
        let hf = format!("model.layers.{}", i);
        for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            pairs.push((
                format!("{}.attn.{}.weight", prefix, p),
                Some(format!("{}.self_attn.{}.weight", hf, p)),
            ));
            if cfg.bias {
                pairs.push((
                    format!("{}.attn.{}.bias", prefix, p),
                    Some(format!("{}.self_attn.{}.bias", hf, p)),
                ));
            }
        }
        pairs.push((
            format!("{}.norm1.weight", prefix),
            Some(format!("{}.input_layernorm.weight", hf)),
        ));
        pairs.push((
            format!("{}.norm2.weight", prefix),
            Some(format!("{}.post_attention_layernorm.weight", hf)),
        ));
        for (n, h) in [
            ("gate", "gate_proj"),
            ("up", "up_proj"),
            ("down", "down_proj"),
        ] {
            pairs.push((
                format!("{}.mlp.{}.weight", prefix, n),
                Some(format!("{}.mlp.{}.weight", hf, h)),
            ));
            if cfg.bias {
                pairs.push((
                    format!("{}.mlp.{}.bias", prefix, n),
                    Some(format!("{}.mlp.{}.bias", hf, h)),
                ));
            }
        }
    }
    pairs.push((
        "norm_f.weight".to_string(),
        Some("model.norm.weight".to_string()),
    ));
    pairs.push((
        "lm_head.weight".to_string(),
        if cfg.tie_embeddings {
            None
        } else {
            Some("lm_head.weight".to_string())
        },
    ));
    pairs
}

fn tensor_to_f32(t: &Tensor) -> Result<Tensor> {
    if !t.dtype().is_float() {
        return Err(NnError::Invalid(format!(
            "HF checkpoint contains non-floating tensor dtype {}",
            t.dtype().name()
        )));
    }
    if t.dtype() == DType::F32 {
        return Ok(t.contiguous());
    }
    let v = t.contiguous().to_vec_f32();
    Ok(Tensor::from_slice_f32(t.shape(), &v)?)
}

fn tensors_equal(a: &Tensor, b: &Tensor) -> bool {
    a.shape() == b.shape() && a.dtype() == b.dtype() && {
        if a.dtype() == DType::F32 {
            a.contiguous().to_vec_f32() == b.contiguous().to_vec_f32()
        } else {
            a.contiguous().to_vec_f64() == b.contiguous().to_vec_f64()
        }
    }
}

/// Convert a Hugging Face-named state dict into NYXO state-dict names,
/// strictly validated: missing keys, unexpected keys, non-floating tensors and
/// a tied `lm_head.weight` that differs from `model.embed_tokens.weight` are
/// errors.  Floating tensors are converted to f32.
pub fn hf_to_nyxo_state_dict(
    cfg: &ModelConfig,
    hf: &[(String, Tensor)],
) -> Result<Vec<(String, Tensor)>> {
    let pairs = weight_name_pairs(cfg);
    let mut out: Vec<(String, Tensor)> = Vec::new();
    let mut used: HashSet<&str> = HashSet::new();
    let mut embed: Option<&Tensor> = None;
    for (name, t) in hf {
        if name == "model.embed_tokens.weight" {
            embed = Some(t);
        }
    }
    for (nyxo, hf_opt) in &pairs {
        match hf_opt {
            Some(hf_name) => {
                let (_, t) = hf
                    .iter()
                    .find(|(k, _)| k.as_str() == hf_name.as_str())
                    .ok_or_else(|| {
                        NnError::NotFound(format!(
                            "HF checkpoint is missing tensor '{}' (needed for '{}')",
                            hf_name, nyxo
                        ))
                    })?;
                used.insert(hf_name.as_str());
                out.push((nyxo.clone(), tensor_to_f32(t)?));
            }
            None => {
                // Tied lm_head: not part of the NYXO state dict.  If the HF
                // file still stores it, it must equal the embedding matrix.
                if nyxo == "lm_head.weight" {
                    if let Some((_, lm)) = hf.iter().find(|(k, _)| k == "lm_head.weight") {
                        used.insert("lm_head.weight");
                        let e = embed.ok_or_else(|| {
                            NnError::Format(
                                "HF checkpoint has lm_head.weight but no model.embed_tokens.weight"
                                    .to_string(),
                            )
                        })?;
                        if lm.shape() != e.shape() || !tensors_equal(lm, e) {
                            return Err(NnError::Format(
                                "tied HF checkpoint has lm_head.weight differing from model.embed_tokens.weight; refusing to silently pick one"
                                    .to_string(),
                            ));
                        }
                    }
                }
            }
        }
    }
    for (name, _) in hf {
        if !used.contains(name.as_str()) {
            return Err(NnError::Invalid(format!(
                "unexpected tensor '{}' in HF checkpoint",
                name
            )));
        }
    }
    Ok(out)
}

/// Convert a NYXO state dict into Hugging Face Llama tensor names.  All NYXO
/// keys must map; missing NYXO keys and extra tensors are errors.
pub fn nyxo_to_hf_state_dict(
    cfg: &ModelConfig,
    nyxo: &[(String, Tensor)],
) -> Result<Vec<(String, Tensor)>> {
    let pairs = weight_name_pairs(cfg);
    let mut out: Vec<(String, Tensor)> = Vec::new();
    let mut used: HashSet<&str> = HashSet::new();
    for (nyxo_name, hf_name) in &pairs {
        let Some(hf_name) = hf_name else { continue };
        let (_, t) = nyxo.iter().find(|(k, _)| k == nyxo_name).ok_or_else(|| {
            NnError::NotFound(format!(
                "NYXO state dict is missing tensor '{}' (needed for HF '{}')",
                nyxo_name, hf_name
            ))
        })?;
        used.insert(nyxo_name.as_str());
        out.push((hf_name.clone(), t.contiguous()));
    }
    for (name, _) in nyxo {
        if !used.contains(name.as_str()) {
            return Err(NnError::Invalid(format!(
                "NYXO tensor '{}' has no Hugging Face Llama mapping",
                name
            )));
        }
    }
    Ok(out)
}

impl CausalLM {
    /// Write a Hugging Face-compatible directory: `config.json` in HF Llama
    /// format and `model.safetensors` with HF tensor names.  Only models with
    /// gated-SiLU RMSNorm RoPE architecture can be exported; any other
    /// configuration is rejected explicitly.
    pub fn save_hf(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        let cfg_json = self.config.to_hf_json()?;
        let hf_tensors = nyxo_to_hf_state_dict(&self.config, &self.state_dict())?;
        fs::create_dir_all(dir)?;
        fs::write(dir.join("config.json"), cfg_json.stringify())?;
        safetensors::save_file(dir.join("model.safetensors"), &hf_tensors)?;
        Ok(())
    }

    /// Load a Hugging Face Llama/Mistral-style directory (`config.json` +
    /// `model.safetensors`).  All tensors are validated strictly and upcast to
    /// f32.  Sharded checkpoints (`model.safetensors.index.json`) are rejected.
    pub fn load_hf(dir: impl AsRef<Path>) -> Result<CausalLM> {
        let dir = dir.as_ref();
        if dir.join("model.safetensors.index.json").exists()
            && !dir.join("model.safetensors").exists()
        {
            return Err(NnError::Format(
                "sharded HF checkpoints (model.safetensors.index.json) are not supported"
                    .to_string(),
            ));
        }
        let cfg_text = fs::read_to_string(dir.join("config.json"))?;
        let cfg_json = Json::parse(&cfg_text)?;
        let config = ModelConfig::from_hf_json(&cfg_json)?;
        let hf_tensors = safetensors::load_file(dir.join("model.safetensors"))?;
        let nyxo_tensors = hf_to_nyxo_state_dict(&config, &hf_tensors)?;
        let mut model = CausalLM::new(config, 0)?;
        model.load_state_dict(&nyxo_tensors)?;
        Ok(model)
    }
}
