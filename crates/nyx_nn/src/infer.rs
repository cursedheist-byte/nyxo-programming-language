//! Plain-tensor causal-LM inference engine with optional weight-only
//! quantized linear layers, fused attention and an inference KV cache.
//!
//! The autograd [`CausalLM`](crate::transformer::CausalLM) is designed for
//! training.  This module provides a separate, deterministic inference path
//! that operates directly on plain f32 tensors (no tape, no `Var` wrappers):
//!
//! * Linear projections run through [`InferLinear`], which either holds f32
//!   weights (`x @ W^T + b`) or a packed [`QuantizedTensor`] evaluated by
//!   [`quantized_matmul`](crate::quant::quantized_matmul) without
//!   materialising an f32 copy of the weight.
//! * Embeddings, norms and activations reuse the native `nyx_tensor` kernels
//!   (`embedding`, `rms_norm`, `layer_norm`, `silu`, `gelu`).
//! * Attention uses the fused online-softmax kernel from
//!   [`crate::attention`] with grouped-query attention and an inference KV
//!   cache ([`InferKvCache`]).
//!
//! The same engine accepts `quantization = None` (f32 weights) or a
//! [`QuantConfig`] so benchmarks can separate engine gains from quantization.
//! Embeddings, norms and the tied output head remain f32; only 2-D linear
//! weights are quantized (weight-only quantization).  Activations and the KV
//! cache remain f32.

use std::sync::Arc;

use nyx_tensor::cpu;
use nyx_tensor::nn_ops as N;
use nyx_tensor::ops as T;
use nyx_tensor::{AlignedVec, DType, Storage, Tensor};

use crate::attention::fused_attention;
use crate::layers::{Linear, NormLayer};
use crate::quant::{quantize, quantized_matmul, QuantConfig, QuantizedTensor};
use crate::transformer::{Activation, CausalLM, Mlp, ModelConfig};
use crate::{NnError, Result};

// ---------------------------------------------------------------------------
// Linear layer
// ---------------------------------------------------------------------------

/// Weight storage for an inference linear layer.
#[derive(Clone)]
pub enum InferWeight {
    /// Unquantized f32 weight, pre-transposed to `[in, out]`, with optional bias `[out]`.
    F32 { wt: Tensor, bias: Option<Tensor> },
    /// Weight-only quantized `[out, in]` weight with optional f32 bias `[out]`.
    Quant {
        w: QuantizedTensor,
        bias: Option<Tensor>,
    },
}

impl InferWeight {
    pub fn memory_bytes(&self) -> usize {
        match self {
            InferWeight::F32 { wt, bias } => {
                (wt.numel() + bias.as_ref().map(|b| b.numel()).unwrap_or(0)) * 4
            }
            InferWeight::Quant { w, bias } => {
                w.memory_bytes() + bias.as_ref().map(|b| b.numel() * 4).unwrap_or(0)
            }
        }
    }
}

/// Inference linear layer `y = x @ W^T + b` for f32 inputs of shape `[..., in]`.
#[derive(Clone)]
pub struct InferLinear {
    pub weight: InferWeight,
    pub in_features: usize,
    pub out_features: usize,
}

impl InferLinear {
    /// Build from an `[out, in]` float weight and optional `[out]` bias.
    /// `cfg = None` keeps f32 weights; `Some(cfg)` stores a weight-only
    /// quantized copy.
    pub fn from_parts(
        weight: &Tensor,
        bias: Option<&Tensor>,
        cfg: Option<QuantConfig>,
    ) -> Result<Self> {
        if weight.ndim() != 2 {
            return Err(NnError::Shape(format!(
                "InferLinear weight must be 2-D [out, in], got {:?}",
                weight.shape()
            )));
        }
        let (out_f, in_f) = (weight.shape()[0], weight.shape()[1]);
        let w32 = to_f32_tensor(weight)?;
        let b32 = match bias {
            Some(b) => {
                if b.shape() != [out_f] {
                    return Err(NnError::Shape(format!(
                        "InferLinear bias shape {:?} does not match out_features {}",
                        b.shape(),
                        out_f
                    )));
                }
                Some(to_f32_tensor(b)?)
            }
            None => None,
        };
        let weight = match cfg {
            Some(c) => InferWeight::Quant {
                w: quantize(&w32, c)?,
                bias: b32,
            },
            None => {
                let wt = w32.t()?.contiguous();
                InferWeight::F32 { wt, bias: b32 }
            }
        };
        Ok(InferLinear {
            weight,
            in_features: in_f,
            out_features: out_f,
        })
    }

    /// Build from a trainable [`Linear`] module (its current effective weights).
    pub fn from_linear(l: &Linear, cfg: Option<QuantConfig>) -> Result<Self> {
        let w = l.weight.data();
        let b = l.bias.as_ref().map(|v| v.data());
        Self::from_parts(&w, b.as_ref(), cfg)
    }

    pub fn memory_bytes(&self) -> usize {
        self.weight.memory_bytes()
    }

    /// Bytes this layer would occupy with unquantized f32 weights.
    pub fn f32_equivalent_bytes(&self) -> usize {
        let bias = match &self.weight {
            InferWeight::F32 { bias, .. } | InferWeight::Quant { bias, .. } => {
                bias.as_ref().map(|b| b.numel() * 4).unwrap_or(0)
            }
        };
        self.in_features * self.out_features * 4 + bias
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.dtype() != DType::F32 {
            return Err(NnError::Invalid(format!(
                "InferLinear input must be f32, got {}",
                x.dtype().name()
            )));
        }
        let xs = x.shape().to_vec();
        if xs.is_empty() || *xs.last().unwrap() != self.in_features {
            return Err(NnError::Shape(format!(
                "InferLinear expects last dimension {}, got input shape {:?}",
                self.in_features, xs
            )));
        }
        let xc = x.contiguous();
        match &self.weight {
            InferWeight::F32 { wt, bias } => {
                let m = xc.numel() / self.in_features;
                let x2 = xc.reshape(&[m, self.in_features])?;
                let y = T::matmul(&x2, wt)?; // [m, out]
                let mut out_shape = xs;
                let last = out_shape.len() - 1;
                out_shape[last] = self.out_features;
                match bias {
                    None => Ok(y.reshape(&out_shape)?.contiguous()),
                    Some(b) => {
                        let (n, out_n) = (m, self.out_features);
                        let yv = y.to_vec_f32();
                        let bv = b.to_vec_f32();
                        let mut out = vec![0.0f32; yv.len()];
                        for r in 0..n {
                            let src = &yv[r * out_n..(r + 1) * out_n];
                            let dst = &mut out[r * out_n..(r + 1) * out_n];
                            for i in 0..out_n {
                                dst[i] = src[i] + bv[i];
                            }
                        }
                        Ok(Tensor::from_slice_f32(&out_shape, &out)?)
                    }
                }
            }
            InferWeight::Quant { w, bias } => quantized_matmul(&xc, w, bias.as_ref()),
        }
    }
}

fn to_f32_tensor(t: &Tensor) -> Result<Tensor> {
    if !t.dtype().is_float() {
        return Err(NnError::Invalid(format!(
            "expected a floating-point tensor, got {}",
            t.dtype().name()
        )));
    }
    if t.dtype() == DType::F32 {
        return Ok(t.contiguous());
    }
    let data = t.contiguous().to_vec_f32();
    Ok(Tensor::from_slice_f32(t.shape(), &data)?)
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

/// Inference normalisation layer (RMSNorm or LayerNorm) holding plain tensors.
#[derive(Clone)]
pub struct InferNorm {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub rms: bool,
    pub eps: f64,
    pub dim: usize,
}

impl InferNorm {
    pub fn from_norm(n: &NormLayer) -> Result<Self> {
        match n {
            NormLayer::Rms(r) => Ok(InferNorm {
                weight: to_f32_tensor(&r.weight.data())?,
                bias: None,
                rms: true,
                eps: r.eps,
                dim: r.normalized_shape.iter().product(),
            }),
            NormLayer::Layer(l) => Ok(InferNorm {
                weight: to_f32_tensor(&l.weight.data())?,
                bias: Some(to_f32_tensor(&l.bias.data())?),
                rms: false,
                eps: l.eps,
                dim: l.normalized_shape.iter().product(),
            }),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        (self.weight.numel() + self.bias.as_ref().map(|b| b.numel()).unwrap_or(0)) * 4
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.rms {
            Ok(N::rms_norm(x, &[self.dim], Some(&self.weight), self.eps)?)
        } else {
            Ok(N::layer_norm(
                x,
                &[self.dim],
                Some(&self.weight),
                self.bias.as_ref(),
                self.eps,
            )?)
        }
    }
}

// ---------------------------------------------------------------------------
// RoPE tables for f32 inference
// ---------------------------------------------------------------------------

/// Precomputed RoPE cos/sin tables (f32) using the GPT-NeoX / HF
/// "rotate_half" convention, identical to `RopeCache` in `transformer.rs`.
#[derive(Clone)]
pub struct InferRope {
    pub head_dim: usize,
    pub half: usize,
    pub max_seq: usize,
    /// `[max_seq, half]`
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl InferRope {
    pub fn new(head_dim: usize, max_seq: usize, theta: f64) -> Result<Self> {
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
        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            for j in 0..half {
                let angle = pos as f64 * inv_freq[j];
                cos[pos * half + j] = angle.cos() as f32;
                sin[pos * half + j] = angle.sin() as f32;
            }
        }
        Ok(InferRope {
            head_dim,
            half,
            max_seq,
            cos,
            sin,
        })
    }

    /// Apply RoPE in place to `buf` laid out as `[B, H, T, D]`, where query
    /// position `ti` uses table row `start_pos + ti`.
    pub fn apply_inplace(&self, buf: &mut [f32], b: usize, h: usize, t: usize, start_pos: usize) {
        let d = self.head_dim;
        let half = self.half;
        for bi in 0..b {
            for hi in 0..h {
                for ti in 0..t {
                    let pos = start_pos + ti;
                    let c = &self.cos[pos * half..(pos + 1) * half];
                    let s = &self.sin[pos * half..(pos + 1) * half];
                    let off = ((bi * h + hi) * t + ti) * d;
                    for j in 0..half {
                        let x1 = buf[off + j];
                        let x2 = buf[off + j + half];
                        buf[off + j] = x1 * c[j] - x2 * s[j];
                        buf[off + j + half] = x2 * c[j] + x1 * s[j];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// KV cache
// ---------------------------------------------------------------------------

/// Inference KV cache: per-layer `(K, V)` tensors of shape
/// `[1, H_kv, seq_len, head_dim]` in f32.
#[derive(Clone, Debug, Default)]
pub struct InferKvCache {
    pub layers: Vec<Option<(Tensor, Tensor)>>,
    pub seq_len: usize,
}

impl InferKvCache {
    pub fn new(num_layers: usize) -> InferKvCache {
        InferKvCache {
            layers: vec![None; num_layers],
            seq_len: 0,
        }
    }
    pub fn reset(&mut self) {
        self.layers.iter_mut().for_each(|l| *l = None);
        self.seq_len = 0;
    }
    /// Exact bytes held by the cached f32 K/V tensors.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|(k, v)| (k.numel() + v.numel()) * 4)
            .sum()
    }
}

// ---------------------------------------------------------------------------
// Transformer blocks
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct InferAttention {
    pub q_proj: InferLinear,
    pub k_proj: InferLinear,
    pub v_proj: InferLinear,
    pub o_proj: InferLinear,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

#[derive(Clone)]
pub enum InferMlp {
    Standard {
        fc1: InferLinear,
        fc2: InferLinear,
        activation: Activation,
    },
    SwiGlu {
        gate: InferLinear,
        up: InferLinear,
        down: InferLinear,
    },
}

#[derive(Clone)]
pub struct InferBlock {
    pub attn: InferAttention,
    pub norm1: InferNorm,
    pub norm2: InferNorm,
    pub mlp: InferMlp,
}

impl InferBlock {
    fn memory_bytes(&self) -> usize {
        let mut b = self.attn.q_proj.memory_bytes()
            + self.attn.k_proj.memory_bytes()
            + self.attn.v_proj.memory_bytes()
            + self.attn.o_proj.memory_bytes()
            + self.norm1.memory_bytes()
            + self.norm2.memory_bytes();
        b += match &self.mlp {
            InferMlp::Standard { fc1, fc2, .. } => fc1.memory_bytes() + fc2.memory_bytes(),
            InferMlp::SwiGlu { gate, up, down } => {
                gate.memory_bytes() + up.memory_bytes() + down.memory_bytes()
            }
        };
        b
    }

    fn f32_equivalent_bytes(&self) -> usize {
        let mut b = self.attn.q_proj.f32_equivalent_bytes()
            + self.attn.k_proj.f32_equivalent_bytes()
            + self.attn.v_proj.f32_equivalent_bytes()
            + self.attn.o_proj.f32_equivalent_bytes()
            + self.norm1.memory_bytes()
            + self.norm2.memory_bytes();
        b += match &self.mlp {
            InferMlp::Standard { fc1, fc2, .. } => {
                fc1.f32_equivalent_bytes() + fc2.f32_equivalent_bytes()
            }
            InferMlp::SwiGlu { gate, up, down } => {
                gate.f32_equivalent_bytes()
                    + up.f32_equivalent_bytes()
                    + down.f32_equivalent_bytes()
            }
        };
        b
    }
}

fn apply_activation(x: &Tensor, act: Activation) -> Result<Tensor> {
    Ok(match act {
        Activation::Relu => N::relu(x)?,
        Activation::Gelu => N::gelu(x, false)?,
        Activation::GeluTanh => N::gelu(x, true)?,
        Activation::Tanh => N::tanh(x)?,
        Activation::Silu => N::silu(x)?,
    })
}

/// Layout helpers between `[B, T, H, D]` (projection output) and `[B, H, T, D]`
/// (attention kernel layout).
fn bthd_to_bhtd(src: &[f32], b: usize, t: usize, h: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..h {
                let so = ((bi * t + ti) * h + hi) * d;
                let dof = ((bi * h + hi) * t + ti) * d;
                out[dof..dof + d].copy_from_slice(&src[so..so + d]);
            }
        }
    }
    out
}

fn bhtd_to_bthd(src: &[f32], b: usize, h: usize, t: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..t {
                let so = ((bi * h + hi) * t + ti) * d;
                let dof = ((bi * t + ti) * h + hi) * d;
                out[dof..dof + d].copy_from_slice(&src[so..so + d]);
            }
        }
    }
    out
}

/// Concatenate two `[B, H, S, D]` f32 tensors along the sequence axis.
fn concat_seq(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let sa = a.shape();
    let sb = b.shape();
    if sa.len() != 4 || sb.len() != 4 || sa[0] != sb[0] || sa[1] != sb[1] || sa[3] != sb[3] {
        return Err(NnError::Shape(format!(
            "KV cache concat shape mismatch: {:?} vs {:?}",
            sa, sb
        )));
    }
    let (bs, h, s1, d) = (sa[0], sa[1], sa[2], sa[3]);
    let s2 = sb[2];
    let av = a.contiguous().to_vec_f32();
    let bv = b.contiguous().to_vec_f32();
    let s = s1 + s2;
    let mut out = vec![0.0f32; bs * h * s * d];
    for bi in 0..bs {
        for hi in 0..h {
            let ao = (bi * h + hi) * s1 * d;
            let bo = (bi * h + hi) * s2 * d;
            let oo = (bi * h + hi) * s * d;
            out[oo..oo + s1 * d].copy_from_slice(&av[ao..ao + s1 * d]);
            out[oo + s1 * d..oo + s * d].copy_from_slice(&bv[bo..bo + s2 * d]);
        }
    }
    Ok(Tensor::from_slice_f32(&[bs, h, s, d], &out)?)
}

// ---------------------------------------------------------------------------
// Pre-packed plain-f32 execution plan (used for unquantized engines)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FastConst(*const f32);
// SAFETY: points into an immutable input buffer that outlives the synchronous call.
unsafe impl Send for FastConst {}
unsafe impl Sync for FastConst {}

#[derive(Clone, Copy)]
struct FastMut(*mut f32);
// SAFETY: each worker/task writes a disjoint row/chunk of the output buffer.
unsafe impl Send for FastMut {}
unsafe impl Sync for FastMut {}

fn pack_wt_panels(wt: &[f32], k: usize, n: usize) -> Vec<f32> {
    let panels = n / 16;
    let mut packed = vec![0.0f32; panels * 16 * k];
    for jp in 0..panels {
        let col = jp * 16;
        let dst_panel = &mut packed[jp * k * 16..(jp + 1) * k * 16];
        for p in 0..k {
            dst_panel[p * 16..p * 16 + 16]
                .copy_from_slice(&wt[p * n + col..p * n + col + 16]);
        }
    }
    packed
}

/// Pre-transposed f32 linear with its output columns pre-packed into the
/// 16-wide panels consumed by `nyx_tensor::cpu::gemm_f32_packed_panels`.
#[derive(Clone)]
struct FastLinear {
    in_features: usize,
    out_features: usize,
    n_full: usize,
    packed: std::sync::Arc<Vec<f32>>,
    wt: Tensor,
    bias: Option<Vec<f32>>,
}

impl FastLinear {
    fn from_wt_bias(wt: &Tensor, bias: Option<&Tensor>, k: usize, n: usize) -> Result<Self> {
        let wt = wt.contiguous();
        let wv = wt
            .as_f32_slice()
            .ok_or_else(|| NnError::Invalid("FastLinear weight is not f32".to_string()))?;
        if wv.len() != k * n {
            return Err(NnError::Shape(format!(
                "FastLinear weight has {} values, expected {}x{}",
                wv.len(),
                k,
                n
            )));
        }
        let packed = pack_wt_panels(wv, k, n);
        let bias = match bias {
            Some(b) => Some(
                b.contiguous()
                    .as_f32_slice()
                    .ok_or_else(|| NnError::Invalid("FastLinear bias is not f32".to_string()))?
                    .to_vec(),
            ),
            None => None,
        };
        Ok(FastLinear {
            in_features: k,
            out_features: n,
            n_full: (n / 16) * 16,
            packed: std::sync::Arc::new(packed),
            wt,
            bias,
        })
    }

    fn from_infer(l: &InferLinear) -> Result<Self> {
        let InferWeight::F32 { wt, bias } = &l.weight else {
            return Err(NnError::Invalid(
                "FastLinear requires an f32 InferLinear".to_string(),
            ));
        };
        Self::from_wt_bias(wt, bias.as_ref(), l.in_features, l.out_features)
    }

    /// `out[m, out_features] = x[m, in_features] @ W^T + bias`.
    fn forward_into(&self, x: &[f32], m: usize, out: &mut [f32]) {
        let k = self.in_features;
        let n = self.out_features;
        debug_assert!(x.len() >= m * k);
        debug_assert!(out.len() >= m * n);
        if m == 0 {
            return;
        }
        if self.n_full > 0 {
            cpu::gemm_f32_packed_panels(
                x,
                &self.packed,
                out,
                m,
                k,
                self.n_full,
                n,
            );
        }
        if self.n_full < n {
            let wt = self.wt.as_f32_slice().expect("FastLinear wt f32");
            for r in 0..m {
                let xr = &x[r * k..(r + 1) * k];
                let orow = &mut out[r * n..(r + 1) * n];
                for j in self.n_full..n {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc += xr[p] * wt[p * n + j];
                    }
                    orow[j] = acc;
                }
            }
        }
        if let Some(b) = &self.bias {
            for r in 0..m {
                let orow = &mut out[r * n..(r + 1) * n];
                for j in 0..n {
                    orow[j] += b[j];
                }
            }
        }
    }
}

#[derive(Clone)]
struct FastNorm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    rms: bool,
    eps: f64,
    dim: usize,
}

impl FastNorm {
    fn from_infer(n: &InferNorm) -> Result<Self> {
        let weight = n
            .weight
            .contiguous()
            .as_f32_slice()
            .ok_or_else(|| NnError::Invalid("norm weight is not f32".to_string()))?
            .to_vec();
        let bias = match &n.bias {
            Some(b) => Some(
                b.contiguous()
                    .as_f32_slice()
                    .ok_or_else(|| NnError::Invalid("norm bias is not f32".to_string()))?
                    .to_vec(),
            ),
            None => None,
        };
        Ok(FastNorm {
            weight,
            bias,
            rms: n.rms,
            eps: n.eps,
            dim: n.dim,
        })
    }

    fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let group = self.dim;
        let rows = x.len() / group;
        debug_assert_eq!(x.len(), rows * group);
        debug_assert!(out.len() >= x.len());
        let w = &self.weight;
        let b = self.bias.as_deref();
        let eps32 = self.eps as f32;
        let inv_group = 1.0f32 / group as f32;
        cpu::parallel_rows_f32(&mut out[..rows * group], rows, group, |r, dst| {
            let xr = &x[r * group..(r + 1) * group];
            if self.rms {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut i = 0usize;
                while i + 4 <= group {
                    let d0 = xr[i];
                    let d1 = xr[i + 1];
                    let d2 = xr[i + 2];
                    let d3 = xr[i + 3];
                    a0 += d0 * d0;
                    a1 += d1 * d1;
                    a2 += d2 * d2;
                    a3 += d3 * d3;
                    i += 4;
                }
                let mut ss = (a0 + a1) + (a2 + a3);
                while i < group {
                    ss += xr[i] * xr[i];
                    i += 1;
                }
                let inv = 1.0f32 / (ss * inv_group + eps32).sqrt();
                for i in 0..group {
                    dst[i] = xr[i] * inv * w[i];
                }
            } else {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut i = 0usize;
                while i + 4 <= group {
                    a0 += xr[i];
                    a1 += xr[i + 1];
                    a2 += xr[i + 2];
                    a3 += xr[i + 3];
                    i += 4;
                }
                let mut mean = (a0 + a1) + (a2 + a3);
                while i < group {
                    mean += xr[i];
                    i += 1;
                }
                mean *= inv_group;
                let mut v0 = 0.0f32;
                let mut v1 = 0.0f32;
                let mut v2 = 0.0f32;
                let mut v3 = 0.0f32;
                let mut i = 0usize;
                while i + 4 <= group {
                    let d0 = xr[i] - mean;
                    let d1 = xr[i + 1] - mean;
                    let d2 = xr[i + 2] - mean;
                    let d3 = xr[i + 3] - mean;
                    v0 += d0 * d0;
                    v1 += d1 * d1;
                    v2 += d2 * d2;
                    v3 += d3 * d3;
                    i += 4;
                }
                let mut var = (v0 + v1) + (v2 + v3);
                while i < group {
                    let d = xr[i] - mean;
                    var += d * d;
                    i += 1;
                }
                var *= inv_group;
                let inv = 1.0f32 / (var + eps32).sqrt();
                match b {
                    Some(b) => {
                        for i in 0..group {
                            dst[i] = (xr[i] - mean) * inv * w[i] + b[i];
                        }
                    }
                    None => {
                        for i in 0..group {
                            dst[i] = (xr[i] - mean) * inv * w[i];
                        }
                    }
                }
            }
        });
    }
}

#[inline]
fn sigmoid_fast_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + cpu::fast_exp_f32(-x))
    } else {
        let e = cpu::fast_exp_f32(x);
        e / (1.0 + e)
    }
}

fn apply_activation_inplace(buf: &mut [f32], act: Activation) {
    match act {
        Activation::Relu => {
            for v in buf.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
        Activation::Tanh => {
            for v in buf.iter_mut() {
                *v = v.tanh();
            }
        }
        Activation::Silu => {
            for v in buf.iter_mut() {
                *v = *v * sigmoid_fast_f32(*v);
            }
        }
        Activation::Gelu => {
            cpu::gelu_f32_inplace(buf);
        }
        Activation::GeluTanh => {
            let c = (2.0f32 / std::f32::consts::PI).sqrt();
            for v in buf.iter_mut() {
                let x = *v;
                *v = 0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh());
            }
        }
    }
}

#[derive(Clone)]
struct FastAttention {
    q_proj: FastLinear,
    k_proj: FastLinear,
    v_proj: FastLinear,
    o_proj: FastLinear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

#[derive(Clone)]
enum FastMlp {
    Standard {
        fc1: FastLinear,
        fc2: FastLinear,
        activation: Activation,
    },
    SwiGlu {
        gate: FastLinear,
        up: FastLinear,
        down: FastLinear,
    },
}

#[derive(Clone)]
struct FastBlock {
    attn: FastAttention,
    norm1: FastNorm,
    norm2: FastNorm,
    mlp: FastMlp,
}

/// Reusable activation buffers for the plain-f32 inference plan.  Growing a
/// buffer once (during warm-up) avoids per-call heap allocation and zero-fill
/// of the multi-megabyte intermediate tensors on every forward pass.  The
/// mutex makes concurrent calls on a shared engine safe while keeping the
/// plan `Clone`.
#[derive(Default)]
struct FastScratch {
    x: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
    q: Vec<f32>,
    k_raw: Vec<f32>,
    v_raw: Vec<f32>,
    k_all: Vec<f32>,
    v_all: Vec<f32>,
    ctx: Vec<f32>,
    ao: Vec<f32>,
    a1: Vec<f32>,
    m: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl FastScratch {
    #[inline]
    fn ensure(buf: &mut Vec<f32>, len: usize) {
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
    }
}

#[derive(Clone)]
struct FastF32Model {
    token_emb: Tensor,
    position_emb: Option<Tensor>,
    blocks: Vec<FastBlock>,
    norm_f: FastNorm,
    lm_head: Option<FastLinear>,
    tied_head: Option<FastLinear>,
    rope: Option<InferRope>,
    scratch: Arc<std::sync::Mutex<FastScratch>>,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_chunk_d32_avx(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    hq: usize,
    hkv: usize,
    tq: usize,
    s: usize,
    start_pos: usize,
    causal: bool,
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let d = 32usize;
    let group = hq / hkv;
    let scale = 1.0f32 / (d as f32).sqrt();
    let zero = _mm256_setzero_ps();
    for row in r0..r1 {
        let bh = row / tq;
        let ti = row % tq;
        let hi = bh % hq;
        let bi = bh / hq;
        let hk = hi / group;
        let allowed = if causal {
            (start_pos + ti + 1).min(s)
        } else {
            s
        };
        let qoff = ((bi * tq + ti) * hq + hi) * d;
        let qp = q.add(qoff);
        let q0 = _mm256_loadu_ps(qp);
        let q1 = _mm256_loadu_ps(qp.add(8));
        let q2 = _mm256_loadu_ps(qp.add(16));
        let q3 = _mm256_loadu_ps(qp.add(24));
        let kbase = (bi * hkv + hk) * s * d;
        let vbase = kbase;
        let ooff = ((bi * tq + ti) * hq + hi) * d;
        let mut a0 = zero;
        let mut a1 = zero;
        let mut a2 = zero;
        let mut a3 = zero;
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        for j in 0..allowed {
            let kp = k.add(kbase + j * d);
            let p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kp));
            let p1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kp.add(8)));
            let p2 = _mm256_mul_ps(q2, _mm256_loadu_ps(kp.add(16)));
            let p3 = _mm256_mul_ps(q3, _mm256_loadu_ps(kp.add(24)));
            let sumv = _mm256_add_ps(
                _mm256_add_ps(p0, p1),
                _mm256_add_ps(p2, p3),
            );
            let hi128 = _mm256_extractf128_ps(sumv, 1);
            let lo128 = _mm256_castps256_ps128(sumv);
            let sv = _mm_add_ps(lo128, hi128);
            let sh = _mm_movehl_ps(sv, sv);
            let sv = _mm_add_ps(sv, sh);
            let sh = _mm_shuffle_ps(sv, sv, 1);
            let sc = _mm_cvtss_f32(_mm_add_ss(sv, sh)) * scale;
            if sc > m {
                let alpha = if m == f32::NEG_INFINITY {
                    0.0
                } else {
                    cpu::fast_exp_f32(m - sc)
                };
                let av = _mm256_set1_ps(alpha);
                a0 = _mm256_mul_ps(a0, av);
                a1 = _mm256_mul_ps(a1, av);
                a2 = _mm256_mul_ps(a2, av);
                a3 = _mm256_mul_ps(a3, av);
                l *= alpha;
                m = sc;
            }
            let w = cpu::fast_exp_f32(sc - m);
            l += w;
            let wv = _mm256_set1_ps(w);
            let vp = v.add(vbase + j * d);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(wv, _mm256_loadu_ps(vp)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(wv, _mm256_loadu_ps(vp.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(wv, _mm256_loadu_ps(vp.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(wv, _mm256_loadu_ps(vp.add(24))));
        }
        let inv = if l > 0.0 { 1.0f32 / l } else { 0.0 };
        let iv = _mm256_set1_ps(inv);
        let op = out.add(ooff);
        _mm256_storeu_ps(op, _mm256_mul_ps(a0, iv));
        _mm256_storeu_ps(op.add(8), _mm256_mul_ps(a1, iv));
        _mm256_storeu_ps(op.add(16), _mm256_mul_ps(a2, iv));
        _mm256_storeu_ps(op.add(24), _mm256_mul_ps(a3, iv));
    }
}

impl FastF32Model {
    fn apply_rope_bthd(
        rope: &InferRope,
        buf: &mut [f32],
        b: usize,
        t: usize,
        h: usize,
        start_pos: usize,
    ) {
        let d = rope.head_dim;
        let half = rope.half;
        for bi in 0..b {
            for ti in 0..t {
                let pos = start_pos + ti;
                let c = &rope.cos[pos * half..(pos + 1) * half];
                let s = &rope.sin[pos * half..(pos + 1) * half];
                for hi in 0..h {
                    let off = ((bi * t + ti) * h + hi) * d;
                    for j in 0..half {
                        let x1 = buf[off + j];
                        let x2 = buf[off + j + half];
                        buf[off + j] = x1 * c[j] - x2 * s[j];
                        buf[off + j + half] = x2 * c[j] + x1 * s[j];
                    }
                }
            }
        }
    }

    /// Convert new keys/values from `[T, Hkv*D]` (B=1) into a `[1,Hkv,S,D]`
    /// cache buffer, appending to an optional previous cache in one copy.
    fn append_kv(
        prev: Option<&(Tensor, Tensor)>,
        new_k: &[f32],
        new_v: &[f32],
        batch: usize,
        hkv: usize,
        t: usize,
        d: usize,
    ) -> Result<(Tensor, Tensor)> {
        let s_prev = match prev {
            Some((pk, pv)) => {
                let ks = pk.shape();
                let vs = pv.shape();
                if ks.len() != 4
                    || vs.len() != 4
                    || ks[0] != 1
                    || ks[1] != hkv
                    || ks[3] != d
                    || vs != ks
                {
                    return Err(NnError::Shape(format!(
                        "KV cache shape mismatch: k {:?}, v {:?}, expected [1,{},S,{}]",
                        ks, vs, hkv, d
                    )));
                }
                ks[2]
            }
            None => 0,
        };
        let s = s_prev + t;
        let n = batch * hkv * s * d;
        let mut ka = AlignedVec::<f32>::zeros(n);
        let mut va = AlignedVec::<f32>::zeros(n);
        {
            let ks = ka.as_mut_slice();
            let vs = va.as_mut_slice();
            if let Some((pk, pv)) = prev {
                if batch != 1 {
                    return Err(NnError::Shape(format!(
                        "KV cache append supports batch 1, got {}",
                        batch
                    )));
                }
                let pk_s = pk.as_f32_slice().ok_or_else(|| {
                    NnError::Invalid("KV cache key tensor is not contiguous f32".to_string())
                })?;
                let pv_s = pv.as_f32_slice().ok_or_else(|| {
                    NnError::Invalid("KV cache value tensor is not contiguous f32".to_string())
                })?;
                for hk in 0..hkv {
                    let prev_len = s_prev * d;
                    ks[hk * s * d..hk * s * d + prev_len]
                        .copy_from_slice(&pk_s[hk * s_prev * d..(hk + 1) * s_prev * d]);
                    vs[hk * s * d..hk * s * d + prev_len]
                        .copy_from_slice(&pv_s[hk * s_prev * d..(hk + 1) * s_prev * d]);
                }
            }
            for bi in 0..batch {
                for ti in 0..t {
                    for hk in 0..hkv {
                        let src = ((bi * t + ti) * hkv + hk) * d;
                        let dst = ((bi * hkv + hk) * s + s_prev + ti) * d;
                        ks[dst..dst + d].copy_from_slice(&new_k[src..src + d]);
                        vs[dst..dst + d].copy_from_slice(&new_v[src..src + d]);
                    }
                }
            }
        }
        let shape = [batch, hkv, s, d];
        let kt = Tensor::from_storage_checked(Storage::F32(ka), &shape)
            .map_err(|e| NnError::Invalid(e.to_string()))?;
        let vt = Tensor::from_storage_checked(Storage::F32(va), &shape)
            .map_err(|e| NnError::Invalid(e.to_string()))?;
        Ok((kt, vt))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_bthd_into(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        b: usize,
        hq: usize,
        hkv: usize,
        tq: usize,
        s: usize,
        d: usize,
        causal: bool,
        start_pos: usize,
    ) {
        let group = hq / hkv;
        let scale = 1.0f32 / (d as f32).sqrt();
        let rows = b * hq * tq;
        let work = rows * s * d;
        let threads = if work >= 131_072 {
            cpu::configured_threads().min(4).min(rows).max(1)
        } else {
            1
        };
        let q_ptr = FastConst(q.as_ptr());
        let k_ptr = FastConst(k.as_ptr());
        let v_ptr = FastConst(v.as_ptr());
        let o_ptr = FastMut(out.as_mut_ptr());
        let rows_per = rows.div_ceil(threads).max(1);
        let tasks = rows.div_ceil(rows_per);
        let run_chunk = move |chunk: usize| {
            let (q_ptr, k_ptr, v_ptr, o_ptr) = (q_ptr, k_ptr, v_ptr, o_ptr);
            let r0 = chunk * rows_per;
            let r1 = (r0 + rows_per).min(rows);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if d == 32 && is_x86_feature_detected!("avx") {
                    // SAFETY: AVX1 detected; q/k/v/out regions match the
                    // validated shapes and this chunk's rows are disjoint.
                    unsafe {
                        attention_chunk_d32_avx(
                            q_ptr.0, k_ptr.0, v_ptr.0, o_ptr.0, hq, hkv, tq, s,
                            start_pos, causal, r0, r1,
                        );
                    }
                    return;
                }
            }
            let mut acc = vec![0.0f32; d];
            for row in r0..r1 {
                let bh = row / tq;
                let ti = row % tq;
                let hi = bh % hq;
                let bi = bh / hq;
                let hk = hi / group;
                let allowed = if causal {
                    (start_pos + ti + 1).min(s)
                } else {
                    s
                };
                // SAFETY: q,k,v are immutable and outlive the synchronous call;
                // `row` is unique to this chunk and `out` has rows*d elements.
                let qoff = ((bi * tq + ti) * hq + hi) * d;
                let qrow = unsafe { std::slice::from_raw_parts(q_ptr.0.add(qoff), d) };
                let kbase = (bi * hkv + hk) * s * d;
                let vbase = kbase;
                let ooff = ((bi * tq + ti) * hq + hi) * d;
                let orow = unsafe { std::slice::from_raw_parts_mut(o_ptr.0.add(ooff), d) };
                acc.fill(0.0);
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for j in 0..allowed {
                    let krow = unsafe {
                        std::slice::from_raw_parts(k_ptr.0.add(kbase + j * d), d)
                    };
                    let sc = cpu::dot_f32(qrow, krow) * scale;
                    if sc > m {
                        let alpha = if m == f32::NEG_INFINITY {
                            0.0
                        } else {
                            cpu::fast_exp_f32(m - sc)
                        };
                        for a in acc.iter_mut() {
                            *a *= alpha;
                        }
                        l *= alpha;
                        m = sc;
                    }
                    let w = cpu::fast_exp_f32(sc - m);
                    l += w;
                    let vrow = unsafe {
                        std::slice::from_raw_parts(v_ptr.0.add(vbase + j * d), d)
                    };
                    for dd in 0..d {
                        acc[dd] += w * vrow[dd];
                    }
                }
                let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                for dd in 0..d {
                    orow[dd] = acc[dd] * inv;
                }
            }
        };
        if tasks <= 1 {
            run_chunk(0);
        } else {
            cpu::parallel_for(tasks, tasks, run_chunk);
        }
    }

    fn run(
        &self,
        ids: &[i64],
        batch: usize,
        t: usize,
        start_pos: usize,
        mut cache: Option<&mut InferKvCache>,
    ) -> Result<Tensor> {
        let bt = batch * t;
        let hidden = self.norm_f.dim;
        let vocab = match (&self.lm_head, &self.tied_head) {
            (Some(h), _) => h.out_features,
            (_, Some(h)) => h.out_features,
            _ => {
                return Err(NnError::Invalid(
                    "engine has neither lm_head nor tied embeddings".to_string(),
                ))
            }
        };
        let mut guard = self
            .scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let s = &mut *guard;
        let n_hidden = bt * hidden;
        FastScratch::ensure(&mut s.x, n_hidden);
        FastScratch::ensure(&mut s.h1, n_hidden);
        FastScratch::ensure(&mut s.h2, n_hidden);
        // Embeddings (gather + optional learned position addition).
        let emb = self.token_emb.as_f32_slice().ok_or_else(|| {
            NnError::Invalid("token embedding is not contiguous f32".to_string())
        })?;
        for i in 0..bt {
            let id = ids[i] as usize;
            let src = id * hidden;
            s.x[i * hidden..(i + 1) * hidden].copy_from_slice(&emb[src..src + hidden]);
        }
        if let Some(pe) = &self.position_emb {
            let pv = pe.as_f32_slice().ok_or_else(|| {
                NnError::Invalid("position embedding is not contiguous f32".to_string())
            })?;
            for bi in 0..batch {
                for ti in 0..t {
                    let dst = (bi * t + ti) * hidden;
                    let src = (start_pos + ti) * hidden;
                    for j in 0..hidden {
                        s.x[dst + j] += pv[src + j];
                    }
                }
            }
        }

        for (li, block) in self.blocks.iter().enumerate() {
            let att = &block.attn;
            let hq = att.n_heads;
            let hkv = att.n_kv_heads;
            let d = att.head_dim;
            let n_q = bt * hq * d;
            let n_kv_new = bt * hkv * d;
            FastScratch::ensure(&mut s.q, n_q);
            FastScratch::ensure(&mut s.k_raw, n_kv_new);
            FastScratch::ensure(&mut s.v_raw, n_kv_new);
            FastScratch::ensure(&mut s.ctx, n_q);
            FastScratch::ensure(&mut s.ao, n_hidden);
            block.norm1.forward_into(&s.x[..n_hidden], &mut s.h1[..n_hidden]);
            att.q_proj.forward_into(&s.h1[..n_hidden], bt, &mut s.q[..n_q]);
            att.k_proj
                .forward_into(&s.h1[..n_hidden], bt, &mut s.k_raw[..n_kv_new]);
            att.v_proj
                .forward_into(&s.h1[..n_hidden], bt, &mut s.v_raw[..n_kv_new]);
            if let Some(rope) = &self.rope {
                if start_pos + t > rope.max_seq {
                    return Err(NnError::Shape(format!(
                        "RoPE positions {}..{} exceed max_seq {}",
                        start_pos,
                        start_pos + t,
                        rope.max_seq
                    )));
                }
                Self::apply_rope_bthd(rope, &mut s.q[..n_q], batch, t, hq, start_pos);
                Self::apply_rope_bthd(rope, &mut s.k_raw[..n_kv_new], batch, t, hkv, start_pos);
            }
            let seq = start_pos + t;
            match cache.as_deref_mut() {
                Some(c) => {
                    if batch != 1 {
                        return Err(NnError::Shape(format!(
                            "KV-cached inference supports batch 1, got {}",
                            batch
                        )));
                    }
                    let prev = c.layers.get(li).and_then(|l| l.as_ref());
                    let (ka, va) = Self::append_kv(
                        prev,
                        &s.k_raw[..n_kv_new],
                        &s.v_raw[..n_kv_new],
                        batch,
                        hkv,
                        t,
                        d,
                    )?;
                    c.layers[li] = Some((ka.clone(), va.clone()));
                    let k_s = ka.as_f32_slice().ok_or_else(|| {
                        NnError::Invalid("attention keys not contiguous f32".to_string())
                    })?;
                    let v_s = va.as_f32_slice().ok_or_else(|| {
                        NnError::Invalid("attention values not contiguous f32".to_string())
                    })?;
                    Self::attention_bthd_into(
                        &s.q[..n_q],
                        k_s,
                        v_s,
                        &mut s.ctx[..n_q],
                        batch,
                        hq,
                        hkv,
                        t,
                        seq,
                        d,
                        true,
                        start_pos,
                    );
                }
                None => {
                    let n_kv = batch * hkv * seq * d;
                    FastScratch::ensure(&mut s.k_all, n_kv);
                    FastScratch::ensure(&mut s.v_all, n_kv);
                    for bi in 0..batch {
                        for ti in 0..t {
                            for hk in 0..hkv {
                                let src = ((bi * t + ti) * hkv + hk) * d;
                                let dst = ((bi * hkv + hk) * seq + ti) * d;
                                s.k_all[dst..dst + d]
                                    .copy_from_slice(&s.k_raw[src..src + d]);
                                s.v_all[dst..dst + d]
                                    .copy_from_slice(&s.v_raw[src..src + d]);
                            }
                        }
                    }
                    Self::attention_bthd_into(
                        &s.q[..n_q],
                        &s.k_all[..n_kv],
                        &s.v_all[..n_kv],
                        &mut s.ctx[..n_q],
                        batch,
                        hq,
                        hkv,
                        t,
                        seq,
                        d,
                        true,
                        start_pos,
                    );
                }
            }
            att.o_proj.forward_into(&s.ctx[..n_q], bt, &mut s.ao[..n_hidden]);
            for i in 0..n_hidden {
                s.x[i] += s.ao[i];
            }
            block.norm2.forward_into(&s.x[..n_hidden], &mut s.h2[..n_hidden]);
            match &block.mlp {
                FastMlp::Standard {
                    fc1,
                    fc2,
                    activation,
                } => {
                    let ff = fc1.out_features;
                    let n_ff = bt * ff;
                    FastScratch::ensure(&mut s.a1, n_ff);
                    FastScratch::ensure(&mut s.m, n_hidden);
                    fc1.forward_into(&s.h2[..n_hidden], bt, &mut s.a1[..n_ff]);
                    if bt >= 2 && n_ff >= 32_768 {
                        cpu::parallel_rows_f32(&mut s.a1[..n_ff], bt, ff, |_, row| {
                            apply_activation_inplace(row, *activation)
                        });
                    } else {
                        apply_activation_inplace(&mut s.a1[..n_ff], *activation);
                    }
                    fc2.forward_into(&s.a1[..n_ff], bt, &mut s.m[..n_hidden]);
                    for i in 0..n_hidden {
                        s.x[i] += s.m[i];
                    }
                }
                FastMlp::SwiGlu { gate, up, down } => {
                    let ff = gate.out_features;
                    let n_ff = bt * ff;
                    FastScratch::ensure(&mut s.gate, n_ff);
                    FastScratch::ensure(&mut s.up, n_ff);
                    FastScratch::ensure(&mut s.m, n_hidden);
                    gate.forward_into(&s.h2[..n_hidden], bt, &mut s.gate[..n_ff]);
                    up.forward_into(&s.h2[..n_hidden], bt, &mut s.up[..n_ff]);
                    for i in 0..n_ff {
                        let v = s.gate[i];
                        s.gate[i] = v * sigmoid_fast_f32(v) * s.up[i];
                    }
                    down.forward_into(&s.gate[..n_ff], bt, &mut s.m[..n_hidden]);
                    for i in 0..n_hidden {
                        s.x[i] += s.m[i];
                    }
                }
            }
        }
        if let Some(c) = cache.as_deref_mut() {
            c.seq_len = start_pos + t;
        }
        self.norm_f.forward_into(&s.x[..n_hidden], &mut s.h1[..n_hidden]);
        // The LM head overwrites every output element (full panels plus any
        // scalar tail in `FastLinear::forward_into`), so storage needs no
        // zero-fill or intermediate logits copy.
        let mut storage = Storage::F32(unsafe { AlignedVec::uninit(bt * vocab) });
        {
            let logits_out = storage.as_f32_slice_mut().expect("F32 logits storage");
            match (&self.lm_head, &self.tied_head) {
                (Some(head), _) => head.forward_into(&s.h1[..n_hidden], bt, logits_out),
                (_, Some(head)) => head.forward_into(&s.h1[..n_hidden], bt, logits_out),
                _ => unreachable!(),
            }
        }
        let shape = [batch, t, vocab];
        Tensor::from_storage_checked(storage, &shape)
            .map_err(|e| NnError::Invalid(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Deterministic f32 causal-LM inference engine with optional weight-only
/// quantization.  See the module documentation for scope and limitations.
#[derive(Clone)]
pub struct CausalLMEngine {
    pub config: ModelConfig,
    pub token_emb: Tensor,
    pub position_emb: Option<Tensor>,
    pub blocks: Vec<InferBlock>,
    pub norm_f: InferNorm,
    pub lm_head: Option<InferLinear>,
    /// Pre-transposed tied output head `[H, V]` used when `lm_head` is `None`.
    pub tied_head_t: Option<Tensor>,
    pub rope: Option<InferRope>,
    /// `None` for f32 weights; `Some(cfg)` when linear weights are quantized.
    pub quantization: Option<QuantConfig>,
    /// Actual bytes held by the engine's weight tensors (quantized where applicable).
    pub weight_bytes: usize,
    /// Bytes of the same parameters in f32 (for compression accounting).
    pub f32_weight_bytes: usize,
    /// Number of scalar linear-layer weights (before quantization).
    pub linear_parameters: usize,
    /// Pre-packed f32 execution plan (unquantized engines only).
    fast_f32: Option<std::sync::Arc<FastF32Model>>,
}

/// Alias emphasising the primary use case (weight-only quantized inference).
pub type QuantizedCausalLM = CausalLMEngine;

impl CausalLMEngine {
    /// Build an engine from a [`CausalLM`].  `quantization = None` keeps f32
    /// weights; `Some(cfg)` quantizes every 2-D linear weight.
    pub fn from_causal_lm(model: &CausalLM, quantization: Option<QuantConfig>) -> Result<Self> {
        let cfg = &model.config;
        cfg.validate()?;
        if cfg.dtype != DType::F32 {
            return Err(NnError::Invalid(format!(
                "CausalLMEngine supports f32 parameter tensors only, got config dtype {}",
                cfg.dtype.name()
            )));
        }
        if let Some(q) = quantization {
            if !matches!(q.granularity, crate::quant::QuantGranularity::PerChannel)
                && !matches!(q.granularity, crate::quant::QuantGranularity::PerTensor)
                && match q.granularity {
                    crate::quant::QuantGranularity::Group(g) => g == 0,
                    _ => false,
                }
            {
                return Err(NnError::Invalid(
                    "quantization group size must be positive".to_string(),
                ));
            }
        }
        let token_emb = to_f32_tensor(&model.token_emb.weight.data())?;
        if token_emb.shape() != [cfg.vocab_size, cfg.hidden_size] {
            return Err(NnError::Shape(format!(
                "token embedding shape {:?} does not match config",
                token_emb.shape()
            )));
        }
        let position_emb = match &model.position_emb {
            Some(pe) => Some(to_f32_tensor(&pe.weight.data())?),
            None => None,
        };
        let rope = if cfg.use_rope {
            Some(InferRope::new(
                cfg.head_dim(),
                cfg.max_seq_len,
                cfg.rope_theta,
            )?)
        } else {
            None
        };
        let mut linear_parameters = 0usize;
        let mut blocks = Vec::with_capacity(model.blocks.len());
        for block in &model.blocks {
            let attn = &block.attn;
            let q_proj = InferLinear::from_linear(&attn.q_proj, quantization)?;
            let k_proj = InferLinear::from_linear(&attn.k_proj, quantization)?;
            let v_proj = InferLinear::from_linear(&attn.v_proj, quantization)?;
            let o_proj = InferLinear::from_linear(&attn.o_proj, quantization)?;
            for l in [&q_proj, &k_proj, &v_proj, &o_proj] {
                linear_parameters += l.in_features * l.out_features;
            }
            let mlp = match &block.mlp.mlp {
                Mlp::Standard { fc1, fc2, act } => {
                    let a = InferLinear::from_linear(fc1, quantization)?;
                    let b = InferLinear::from_linear(fc2, quantization)?;
                    linear_parameters +=
                        a.in_features * a.out_features + b.in_features * b.out_features;
                    InferMlp::Standard {
                        fc1: a,
                        fc2: b,
                        activation: *act,
                    }
                }
                Mlp::SwiGlu { gate, up, down } => {
                    let g = InferLinear::from_linear(gate, quantization)?;
                    let u = InferLinear::from_linear(up, quantization)?;
                    let d = InferLinear::from_linear(down, quantization)?;
                    linear_parameters += g.in_features * g.out_features
                        + u.in_features * u.out_features
                        + d.in_features * d.out_features;
                    InferMlp::SwiGlu {
                        gate: g,
                        up: u,
                        down: d,
                    }
                }
            };
            blocks.push(InferBlock {
                attn: InferAttention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    n_heads: attn.n_heads,
                    n_kv_heads: attn.n_kv_heads,
                    head_dim: attn.head_dim,
                },
                norm1: InferNorm::from_norm(&block.norm1)?,
                norm2: InferNorm::from_norm(&block.norm2)?,
                mlp,
            });
        }
        let norm_f = InferNorm::from_norm(&model.norm_f)?;
        let lm_head = match &model.lm_head {
            Some(h) => {
                let ih = InferLinear::from_linear(h, quantization)?;
                linear_parameters += ih.in_features * ih.out_features;
                Some(ih)
            }
            None => None,
        };
        let tied_head_t = if lm_head.is_none() {
            Some(token_emb.t()?.contiguous())
        } else {
            None
        };
        let fixed_bytes = token_emb.numel() * 4
            + position_emb.as_ref().map(|p| p.numel() * 4).unwrap_or(0)
            + norm_f.memory_bytes()
            + tied_head_t.as_ref().map(|t| t.numel() * 4).unwrap_or(0);
        let mut weight_bytes = fixed_bytes;
        let mut f32_weight_bytes = fixed_bytes;
        for b in &blocks {
            weight_bytes += b.memory_bytes();
            f32_weight_bytes += b.f32_equivalent_bytes();
        }
        if let Some(h) = &lm_head {
            weight_bytes += h.memory_bytes();
            f32_weight_bytes += h.f32_equivalent_bytes();
        }
        // Linear parameters (source, unquantized count) are exposed for
        // compression reporting; norms/embeddings are never quantized.
        let _ = linear_parameters;
        let fast_f32 = if quantization.is_none() {
            let mut fblocks = Vec::with_capacity(blocks.len());
            for b in &blocks {
                let attn = &b.attn;
                let fmlp = match &b.mlp {
                    InferMlp::Standard {
                        fc1,
                        fc2,
                        activation,
                    } => FastMlp::Standard {
                        fc1: FastLinear::from_infer(fc1)?,
                        fc2: FastLinear::from_infer(fc2)?,
                        activation: *activation,
                    },
                    InferMlp::SwiGlu { gate, up, down } => FastMlp::SwiGlu {
                        gate: FastLinear::from_infer(gate)?,
                        up: FastLinear::from_infer(up)?,
                        down: FastLinear::from_infer(down)?,
                    },
                };
                fblocks.push(FastBlock {
                    attn: FastAttention {
                        q_proj: FastLinear::from_infer(&attn.q_proj)?,
                        k_proj: FastLinear::from_infer(&attn.k_proj)?,
                        v_proj: FastLinear::from_infer(&attn.v_proj)?,
                        o_proj: FastLinear::from_infer(&attn.o_proj)?,
                        n_heads: attn.n_heads,
                        n_kv_heads: attn.n_kv_heads,
                        head_dim: attn.head_dim,
                    },
                    norm1: FastNorm::from_infer(&b.norm1)?,
                    norm2: FastNorm::from_infer(&b.norm2)?,
                    mlp: fmlp,
                });
            }
            let flm = match &lm_head {
                Some(h) => Some(FastLinear::from_infer(h)?),
                None => None,
            };
            let tied = match (&lm_head, &tied_head_t) {
                (None, Some(w)) => Some(FastLinear::from_wt_bias(
                    w,
                    None,
                    cfg.hidden_size,
                    cfg.vocab_size,
                )?),
                _ => None,
            };
            Some(std::sync::Arc::new(FastF32Model {
                token_emb: token_emb.clone(),
                position_emb: position_emb.clone(),
                blocks: fblocks,
                norm_f: FastNorm::from_infer(&norm_f)?,
                lm_head: flm,
                tied_head: tied,
                rope: rope.clone(),
                scratch: Arc::new(std::sync::Mutex::new(FastScratch::default())),
            }))
        } else {
            None
        };
        Ok(CausalLMEngine {
            config: cfg.clone(),
            token_emb,
            position_emb,
            blocks,
            norm_f,
            lm_head,
            tied_head_t,
            rope,
            quantization,
            weight_bytes,
            f32_weight_bytes,
            linear_parameters,
            fast_f32,
        })
    }

    /// Load a NYXO model directory (`config.json` + `model.safetensors`, as
    /// written by `CausalLM::save`) and build an engine.  The f32 checkpoint is
    /// materialised first and then quantized when `quantization` is `Some`.
    pub fn from_pretrained(
        dir: impl AsRef<std::path::Path>,
        quantization: Option<QuantConfig>,
    ) -> Result<Self> {
        let model = CausalLM::load(dir)?;
        Self::from_causal_lm(&model, quantization)
    }

    /// Compression ratio of engine weights relative to f32 (`f32_weight_bytes
    /// / weight_bytes`).  Includes norms/embeddings, so it is lower than the
    /// ratio of the quantized linear weights alone.
    pub fn compression_ratio(&self) -> f64 {
        self.f32_weight_bytes as f64 / self.weight_bytes.max(1) as f64
    }

    fn validate_ids(&self, tokens: &Tensor) -> Result<Vec<i64>> {
        if tokens.ndim() != 2 {
            return Err(NnError::Shape(format!(
                "engine expects token ids [B, T], got {:?}",
                tokens.shape()
            )));
        }
        if !tokens.dtype().is_int() {
            return Err(NnError::Invalid(format!(
                "token ids must be integer, got {}",
                tokens.dtype().name()
            )));
        }
        let sh = tokens.shape();
        if sh[0] == 0 || sh[1] == 0 {
            return Err(NnError::Invalid("token id tensor is empty".to_string()));
        }
        if sh[1] > self.config.max_seq_len {
            return Err(NnError::Shape(format!(
                "sequence length {} exceeds max_seq_len {}",
                sh[1], self.config.max_seq_len
            )));
        }
        let ids = tokens.contiguous().to_vec_i64();
        for &id in &ids {
            if id < 0 || id as usize >= self.config.vocab_size {
                return Err(NnError::Shape(format!(
                    "token id {} out of range for vocabulary size {}",
                    id, self.config.vocab_size
                )));
            }
        }
        Ok(ids)
    }

    fn embed(&self, ids: &[i64], b: usize, t: usize, start_pos: usize) -> Result<Tensor> {
        let id_t = Tensor::from_slice_i64(&[b, t], ids)?;
        let mut x = N::embedding(&self.token_emb, &id_t)?;
        x = x.contiguous();
        if t > 1 || b > 1 {
            // [B,T,H]
        }
        if let Some(pe) = &self.position_emb {
            if start_pos + t > self.config.max_seq_len {
                return Err(NnError::Shape(format!(
                    "positions {}..{} exceed max_seq_len {}",
                    start_pos,
                    start_pos + t,
                    self.config.max_seq_len
                )));
            }
            let pos: Vec<i64> = (start_pos..start_pos + t).map(|p| p as i64).collect();
            let pos_t = Tensor::from_slice_i64(&[1, t], &pos)?;
            let p = N::embedding(pe, &pos_t)?; // [1,T,H]
            x = T::add(&x, &p)?;
        }
        Ok(x)
    }

    /// Core sequence forward.  When `cache` is `Some`, `batch` must be 1 and
    /// each layer appends its new K/V to the cache before attention.
    fn run(
        &self,
        ids: &[i64],
        batch: usize,
        t: usize,
        start_pos: usize,
        mut cache: Option<&mut InferKvCache>,
    ) -> Result<Tensor> {
        if let Some(fast) = &self.fast_f32 {
            return fast.run(ids, batch, t, start_pos, cache);
        }
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let mut x = self.embed(ids, batch, t, start_pos)?;
        for (li, block) in self.blocks.iter().enumerate() {
            let h = block.norm1.forward(&x)?;
            let att = &block.attn;
            let hq = att.n_heads;
            let hkv = att.n_kv_heads;
            let d = att.head_dim;
            let q_raw = att.q_proj.forward(&h)?; // [B,T,Hq*D]
            let k_raw = att.k_proj.forward(&h)?; // [B,T,Hkv*D]
            let v_raw = att.v_proj.forward(&h)?;
            let mut q_b = bthd_to_bhtd(&q_raw.to_vec_f32(), batch, t, hq, d);
            let mut k_b = bthd_to_bhtd(&k_raw.to_vec_f32(), batch, t, hkv, d);
            let v_b = bthd_to_bhtd(&v_raw.to_vec_f32(), batch, t, hkv, d);
            if let Some(rope) = &self.rope {
                if start_pos + t > rope.max_seq {
                    return Err(NnError::Shape(format!(
                        "RoPE positions {}..{} exceed max_seq {}",
                        start_pos,
                        start_pos + t,
                        rope.max_seq
                    )));
                }
                rope.apply_inplace(&mut q_b, batch, hq, t, start_pos);
                rope.apply_inplace(&mut k_b, batch, hkv, t, start_pos);
            }
            let q_t = Tensor::from_slice_f32(&[batch, hq, t, d], &q_b)?;
            let k_new = Tensor::from_slice_f32(&[batch, hkv, t, d], &k_b)?;
            let v_new = Tensor::from_slice_f32(&[batch, hkv, t, d], &v_b)?;
            let (k_all, v_all) = match cache.as_deref_mut() {
                Some(c) => {
                    if batch != 1 {
                        return Err(NnError::Shape(format!(
                            "KV-cached inference supports batch 1, got {}",
                            batch
                        )));
                    }
                    let (k_all, v_all) = match c.layers.get(li).and_then(|l| l.as_ref()) {
                        Some((pk, pv)) => (concat_seq(pk, &k_new)?, concat_seq(pv, &v_new)?),
                        None => (k_new, v_new),
                    };
                    c.layers[li] = Some((k_all.clone(), v_all.clone()));
                    (k_all, v_all)
                }
                None => (k_new, v_new),
            };
            let ctx = fused_attention(&q_t, &k_all, &v_all, true, start_pos)?; // [B,Hq,T,D]
            let ctx_b = bhtd_to_bthd(&ctx.to_vec_f32(), batch, hq, t, d);
            let ctx_t = Tensor::from_slice_f32(&[batch, t, hq * d], &ctx_b)?;
            let a = att.o_proj.forward(&ctx_t)?;
            x = T::add(&x, &a)?;
            let h2 = block.norm2.forward(&x)?;
            let m = match &block.mlp {
                InferMlp::Standard {
                    fc1,
                    fc2,
                    activation,
                } => {
                    let a1 = fc1.forward(&h2)?;
                    let a2 = apply_activation(&a1, *activation)?;
                    fc2.forward(&a2)?
                }
                InferMlp::SwiGlu { gate, up, down } => {
                    let g = N::silu(&gate.forward(&h2)?)?;
                    let u = up.forward(&h2)?;
                    let gu = T::mul(&g, &u)?;
                    down.forward(&gu)?
                }
            };
            x = T::add(&x, &m)?;
        }
        if let Some(c) = cache.as_deref_mut() {
            c.seq_len = start_pos + t;
        }
        let h = self.norm_f.forward(&x)?; // [B,T,H]
        let logits = match (&self.lm_head, &self.tied_head_t) {
            (Some(head), _) => head.forward(&h)?,
            (None, Some(wt)) => {
                let hc = h.contiguous();
                let h2 = hc.reshape(&[batch * t, hidden])?;
                let y = T::matmul(&h2, wt)?; // [B*T,V]
                y.reshape(&[batch, t, cfg.vocab_size])?.contiguous()
            }
            _ => {
                return Err(NnError::Invalid(
                    "engine has neither lm_head nor tied embeddings".to_string(),
                ))
            }
        };
        Ok(logits)
    }

    /// Full forward over token ids `[B, T]` (integer dtype), returning f32
    /// logits `[B, T, vocab]`.  No cache is used or modified.  Deterministic
    /// inference: dropout is never applied.
    pub fn forward_tokens(&self, tokens: &Tensor) -> Result<Tensor> {
        let ids = self.validate_ids(tokens)?;
        let sh = tokens.shape();
        self.run(&ids, sh[0], sh[1], 0, None)
    }

    /// Incremental forward (batch 1) over `token_ids`, appending new K/V to
    /// `cache` and returning logits `[1, 1, vocab]` for the last token (same
    /// contract as `CausalLM::forward_cached`).
    pub fn forward_cached(&self, token_ids: &[u32], cache: &mut InferKvCache) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(NnError::Invalid(
                "forward_cached requires at least one token".to_string(),
            ));
        }
        if cache.layers.len() != self.blocks.len() {
            if cache.layers.is_empty() && cache.seq_len == 0 {
                cache.layers = vec![None; self.blocks.len()];
            } else {
                return Err(NnError::Invalid(format!(
                    "KV cache has {} layers but engine has {}",
                    cache.layers.len(),
                    self.blocks.len()
                )));
            }
        }
        let start = cache.seq_len;
        let t = token_ids.len();
        if start + t > self.config.max_seq_len {
            return Err(NnError::Shape(format!(
                "KV cache position {} + {} exceeds max_seq_len {}",
                start, t, self.config.max_seq_len
            )));
        }
        let mut ids = Vec::with_capacity(t);
        for &id in token_ids {
            if id as usize >= self.config.vocab_size {
                return Err(NnError::Invalid(format!(
                    "token id {} out of range for vocabulary size {}",
                    id, self.config.vocab_size
                )));
            }
            ids.push(id as i64);
        }
        let logits = self.run(&ids, 1, t, start, Some(cache))?; // [1,T,V]
        let v = self.config.vocab_size;
        let last = logits.narrow(1, t - 1, 1)?.contiguous();
        Ok(last.reshape(&[1, 1, v])?.contiguous())
    }

    /// Prefill `token_ids` (batch 1) into a fresh/continuing cache and return
    /// the logits `[1, T, vocab]` for every prompt position.
    pub fn prefill(&self, token_ids: &[u32], cache: &mut InferKvCache) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(NnError::Invalid(
                "prefill requires at least one token".to_string(),
            ));
        }
        if cache.layers.len() != self.blocks.len() {
            if cache.layers.is_empty() && cache.seq_len == 0 {
                cache.layers = vec![None; self.blocks.len()];
            } else {
                return Err(NnError::Invalid(format!(
                    "KV cache has {} layers but engine has {}",
                    cache.layers.len(),
                    self.blocks.len()
                )));
            }
        }
        let start = cache.seq_len;
        let t = token_ids.len();
        if start + t > self.config.max_seq_len {
            return Err(NnError::Shape(format!(
                "KV cache position {} + {} exceeds max_seq_len {}",
                start, t, self.config.max_seq_len
            )));
        }
        let mut ids = Vec::with_capacity(t);
        for &id in token_ids {
            if id as usize >= self.config.vocab_size {
                return Err(NnError::Invalid(format!(
                    "token id {} out of range for vocabulary size {}",
                    id, self.config.vocab_size
                )));
            }
            ids.push(id as i64);
        }
        self.run(&ids, 1, t, start, Some(cache))
    }

    /// Deterministic greedy generation with a KV cache.  Returns only the
    /// newly generated token ids (not including the prompt).  Stops at `eos`
    /// (if the generated token equals it) or when `max_seq_len` is reached.
    pub fn generate_greedy(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos: Option<u32>,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(NnError::Invalid(
                "generate_greedy requires a non-empty prompt".to_string(),
            ));
        }
        let mut cache = InferKvCache::new(self.blocks.len());
        let logits = self.prefill(prompt, &mut cache)?;
        let mut out = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(out);
        }
        let mut last = argmax_last_logits(&logits, self.config.vocab_size)?;
        out.push(last);
        if Some(last) == eos {
            return Ok(out);
        }
        while out.len() < max_new_tokens && cache.seq_len < self.config.max_seq_len {
            let logits = self.forward_cached(&[last], &mut cache)?;
            last = argmax_last_logits(&logits, self.config.vocab_size)?;
            out.push(last);
            if Some(last) == eos {
                break;
            }
        }
        Ok(out)
    }
}

fn argmax_last_logits(logits: &Tensor, vocab: usize) -> Result<u32> {
    let vals = logits.contiguous().to_vec_f32();
    if vals.len() < vocab || vocab == 0 {
        return Err(NnError::Shape(
            "logits do not contain a full vocabulary row".to_string(),
        ));
    }
    let row = &vals[vals.len() - vocab..];
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    Ok(best as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{QuantBits, QuantGranularity};
    use crate::transformer::KvCache;
    use nyx_tensor::DType;

    fn tiny_cfg() -> ModelConfig {
        ModelConfig {
            vocab_size: 96,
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

    fn ids(batch: usize, t: usize, vocab: usize) -> Tensor {
        let mut v = Vec::with_capacity(batch * t);
        for b in 0..batch {
            for i in 0..t {
                v.push(((b * 37 + i * 11 + 3) % vocab) as i64);
            }
        }
        Tensor::from_slice_i64(&[batch, t], &v).unwrap()
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.shape(), b.shape());
        a.to_vec_f32()
            .iter()
            .zip(b.to_vec_f32().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn f32_engine_matches_autograd_forward_and_cached() {
        let model = CausalLM::new(tiny_cfg(), 11).unwrap();
        let engine = CausalLMEngine::from_causal_lm(&model, None).unwrap();
        for &(b, t) in &[(1usize, 1usize), (1, 7), (2, 5)] {
            let tok = ids(b, t, model.config.vocab_size);
            let want = nyx_autograd::with_no_grad(|| model.forward_tokens(&tok))
                .unwrap()
                .data()
                .contiguous();
            let got = engine.forward_tokens(&tok).unwrap();
            let md = max_diff(&want, &got);
            assert!(
                md < 2e-4,
                "f32 engine full forward diff {} for B={} T={}",
                md,
                b,
                t
            );
        }
        // Cached prefill + decode parity with the autograd KV path.
        let prompt: Vec<u32> = (0..6).map(|i| (i * 13 + 1) as u32).collect();
        let mut ac = KvCache::new(model.config.num_layers);
        let mut ec = InferKvCache::new(model.config.num_layers);
        let mut alast = Tensor::zeros(&[1], DType::F32);
        let mut elast = Tensor::zeros(&[1], DType::F32);
        for &tok in &prompt {
            alast = model.forward_cached(&[tok], &mut ac).unwrap();
            elast = engine.forward_cached(&[tok], &mut ec).unwrap();
        }
        let md = max_diff(&alast, &elast);
        assert!(md < 2e-4, "cached prefill diff {}", md);
        assert_eq!(ec.seq_len, prompt.len());
        assert_eq!(
            ec.memory_bytes(),
            2 * (2 * prompt.len() * model.config.num_kv_heads * model.config.head_dim() * 4)
        );
        for step in 0..5u32 {
            let tok = (step * 7 + 2) % model.config.vocab_size as u32;
            alast = model.forward_cached(&[tok], &mut ac).unwrap();
            elast = engine.forward_cached(&[tok], &mut ec).unwrap();
            assert!(max_diff(&alast, &elast) < 2e-4, "decode step {}", step);
        }
        // Prefill API returns all-position logits matching full forward.
        let mut pc = InferKvCache::new(model.config.num_layers);
        let pl = engine.prefill(&prompt, &mut pc).unwrap();
        let tok_t = Tensor::from_slice_i64(
            &[1, prompt.len()],
            &prompt.iter().map(|&x| x as i64).collect::<Vec<_>>(),
        )
        .unwrap();
        let want = engine.forward_tokens(&tok_t).unwrap();
        assert!(max_diff(&pl, &want) < 1e-5);
    }

    #[test]
    fn quantized_engine_parity_and_compression() {
        let mut cfg = tiny_cfg();
        cfg.activation = "gelu".to_string();
        cfg.tie_embeddings = false;
        let model = CausalLM::new(cfg.clone(), 5).unwrap();
        let tok = ids(1, 9, cfg.vocab_size);
        let reference = nyx_autograd::with_no_grad(|| model.forward_tokens(&tok))
            .unwrap()
            .data()
            .contiguous();
        let qcfgs = [
            QuantConfig::int8_per_channel(),
            QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, true),
            QuantConfig::int4_group(16),
            QuantConfig::int4_affine_group(16),
        ];
        let mut prev_err = f32::INFINITY;
        for qc in qcfgs {
            let engine = CausalLMEngine::from_causal_lm(&model, Some(qc)).unwrap();
            assert!(engine.compression_ratio() > 1.5, "{:?}", qc);
            let out = engine.forward_tokens(&tok).unwrap();
            let md = max_diff(&reference, &out);
            let mean = reference
                .to_vec_f32()
                .iter()
                .zip(out.to_vec_f32().iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / reference.numel() as f32;
            assert!(md.is_finite() && mean.is_finite());
            // int4 is coarser than int8; both must track the f32 model closely
            // on this tiny well-conditioned model.
            let limit = match qc.bits {
                QuantBits::Int8 => 0.05,
                QuantBits::Int4 => 0.15,
            };
            assert!(mean < limit, "{:?} mean logit error {}", qc, mean);
            let _ = prev_err;
            prev_err = mean;
        }
    }

    #[test]
    fn greedy_generation_matches_autograd_generate_on_f32_engine() {
        let model = CausalLM::new(tiny_cfg(), 21).unwrap();
        let engine = CausalLMEngine::from_causal_lm(&model, None).unwrap();
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5];
        let tok_t = Tensor::from_slice_i64(
            &[1, prompt.len()],
            &prompt.iter().map(|&x| x as i64).collect::<Vec<_>>(),
        )
        .unwrap();
        let logits = nyx_autograd::with_no_grad(|| model.forward_tokens(&tok_t))
            .unwrap()
            .data()
            .contiguous();
        let last = logits.narrow(1, prompt.len() - 1, 1).unwrap().contiguous();
        let lv = last.to_vec_f32();
        let mut best = 0usize;
        for i in 1..lv.len() {
            if lv[i] > lv[best] {
                best = i;
            }
        }
        let gen = engine.generate_greedy(&prompt, 1, None).unwrap();
        assert_eq!(gen, vec![best as u32]);

        // Longer generation is deterministic and bounded.
        let a = engine.generate_greedy(&prompt, 10, None).unwrap();
        let b = engine.generate_greedy(&prompt, 10, None).unwrap();
        assert_eq!(a, b);
        assert!(a.len() <= 10);
        for &t in &a {
            assert!((t as usize) < tiny_cfg().vocab_size);
        }
        // Context limit: max_seq_len 32, prompt 5.  The first token is sampled
        // from the prefill logits without consuming a new position; 27 decode
        // steps fill positions 5..31, giving 28 generated tokens in total.
        let full = engine.generate_greedy(&prompt, 100, None).unwrap();
        assert_eq!(full.len(), 28);
    }

    #[test]
    fn engine_rejects_bad_inputs() {
        let model = CausalLM::new(tiny_cfg(), 3).unwrap();
        let engine = CausalLMEngine::from_causal_lm(&model, None).unwrap();
        let bad = Tensor::from_slice_i64(&[1, 2], &[1, -5]).unwrap();
        assert!(engine.forward_tokens(&bad).is_err());
        let oob = Tensor::from_slice_i64(&[1, 2], &[1, 1000]).unwrap();
        assert!(engine.forward_tokens(&oob).is_err());
        let one_d = Tensor::from_slice_i64(&[3], &[1, 2, 3]).unwrap();
        assert!(engine.forward_tokens(&one_d).is_err());
        let longs = ids(1, 33, 96);
        assert!(engine.forward_tokens(&longs).is_err());
        let mut cache = InferKvCache::new(2);
        assert!(engine.forward_cached(&[], &mut cache).is_err());
        assert!(engine.forward_cached(&[999], &mut cache).is_err());
        assert!(engine.generate_greedy(&[], 4, None).is_err());
        let wrong_cache = InferKvCache::new(5);
        let mut wc = wrong_cache.clone();
        wc.seq_len = 1;
        assert!(engine.forward_cached(&[1], &mut wc).is_err());
    }
}
