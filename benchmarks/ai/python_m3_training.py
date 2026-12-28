#!/usr/bin/env python3
"""Independent NumPy/OpenBLAS references for the 25 CPU-only NYXO rows
introduced as NYXO-only in protocol 2.5.

This module covers the 9 training/correctness rows (domain B) and the two
weight-only quantized model inference rows (domain C).  It is intentionally a
manual NumPy implementation (forward, analytical reverse-mode backward, AdamW,
finite-difference gradcheck, checkpoint persistence) rather than PyTorch /
TensorFlow / JAX / PEFT, none of which are installed in the offline benchmark
environment.  The quantized model reference mirrors the weight-only
dequantize-then-SGEMM path already used for the protocol 2.5 quant.matmul rows.

All inputs, seeds, shapes, precision, warmup and per-rep iteration counts match
`benchmarks/ai/harness/src/train.rs` and `benchmarks/ai/harness/src/models.rs`
(and the Mission 3 protocol 3.0 rows).
"""

import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

import python_baseline as PB
import onnx_graph as OG

F32 = np.float32
F64 = np.float64
MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Deterministic initialisation (mirrors nyx_tensor::Rng + nyx_nn::init)
# ---------------------------------------------------------------------------

def derive_seed(seed, salt):
    z = (seed + salt * 0x9E3779B97F4A7C15 + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


class SplitMixRng:
    def __init__(self, seed):
        self.state = (int(seed) + 0x9E3779B97F4A7C15) & MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64(self):
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def normal(self):
        u1 = max(self.next_f64(), 1e-300)
        u2 = self.next_f64()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def uniform(shape, low, high, dtype, seed):
    rng = SplitMixRng(seed)
    n = int(np.prod(shape)) if shape else 1
    vals = np.empty(n, dtype=np.float64)
    span = float(high) - float(low)
    for i in range(n):
        vals[i] = float(low) + span * rng.next_f64()
    return vals.astype(dtype).reshape(shape)


def kaiming_uniform(shape, fan_in, dtype, seed):
    bound = 1.0 / math.sqrt(float(fan_in))
    return uniform(shape, -bound, bound, dtype, seed)


def normal(shape, mean, std, dtype, seed):
    rng = SplitMixRng(seed)
    n = int(np.prod(shape)) if shape else 1
    vals = np.empty(n, dtype=np.float64)
    for i in range(n):
        vals[i] = float(mean) + float(std) * rng.normal()
    return vals.astype(dtype).reshape(shape)


def linear_init(in_f, out_f, bias, dtype, seed):
    p = {"weight": kaiming_uniform((out_f, in_f), in_f, dtype, seed)}
    if bias:
        bound = 1.0 / math.sqrt(float(in_f))
        p["bias"] = uniform((out_f,), -bound, bound, dtype, (seed ^ 0xA5A5_5A5A) & MASK64)
    return p


# ---------------------------------------------------------------------------
# NumPy CausalLM with analytical backward (RMSNorm, RoPE, GQA, GELU/SwiGLU)
# ---------------------------------------------------------------------------

def gelu_f32_as(x):
    """A&S 7.1.26 erf-approximation GELU used by nyx_tensor f32."""
    x = x.astype(F32, copy=False)
    z = (x * F32(0.70710677)).astype(F32)
    az = np.minimum(np.abs(z), F32(6.0)).astype(F32)
    t = (F32(1.0) / (F32(1.0) + F32(0.3275911) * az)).astype(F32)
    poly = (F32(1.0614054) * t - F32(1.453152)).astype(F32)
    poly = (poly * t + F32(1.4214137)).astype(F32)
    poly = (poly * t - F32(0.28449674)).astype(F32)
    poly = (poly * t + F32(0.2548296)).astype(F32)
    y = (F32(1.0) - poly * t * np.exp(-(az * az)).astype(F32)).astype(F32)
    erf = np.copysign(y, z).astype(F32)
    return (F32(0.5) * x * (F32(1.0) + erf)).astype(F32)


def gelu_f64_exact(x):
    x = np.asarray(x, dtype=F64)
    flat = x.ravel()
    erf = np.array([math.erf(float(v) / math.sqrt(2.0)) for v in flat], dtype=F64)
    return (0.5 * x * (1.0 + erf.reshape(x.shape))).astype(F64)


def gelu_bwd(x, dy, dtype):
    if dtype == F32:
        # derivative of the exact-GELU definition (consistent to ~1e-7 with the
        # A&S forward; the protocol's tolerance is 1e-4/1e-5).
        xf = x.astype(F64)
        cdf = 0.5 * (1.0 + np.vectorize(math.erf)(xf / math.sqrt(2.0)))
        pdf = np.exp(-0.5 * xf * xf) / math.sqrt(2.0 * math.pi)
        return ((dy.astype(F64) * (cdf + xf * pdf)).astype(F32))
    xf = x.astype(F64)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(xf / math.sqrt(2.0)))
    pdf = np.exp(-0.5 * xf * xf) / math.sqrt(2.0 * math.pi)
    return (dy.astype(F64) * (cdf + xf * pdf)).astype(F64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def silu_bwd(x, dy):
    s = 1.0 / (1.0 + np.exp(-x))
    return dy * (s + x * s * (1.0 - s))


def rmsnorm_fwd(x, w, eps):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(ms + eps)
    y = x * r * w
    return y, (x, r)


def rmsnorm_bwd(dy, cache, w):
    x, r = cache
    g = dy * w
    dx = r * (g - x * (r * r) * np.mean(g * x, axis=-1, keepdims=True))
    dw = np.sum(dy * x * r, axis=tuple(range(x.ndim - 1)))
    return dx, dw


def softmax_np(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def cross_entropy_np(logits, targets, dtype):
    """Mean cross-entropy over flattened [N, V] logits; returns (loss, dlogits)."""
    v_shape = logits.shape
    flat = logits.reshape(-1, v_shape[-1])
    t = targets.reshape(-1).astype(np.int64)
    m = np.max(flat, axis=-1, keepdims=True)
    shifted = flat - m
    e = np.exp(shifted)
    denom = np.sum(e, axis=-1, keepdims=True)
    log_probs = shifted - np.log(denom)
    n = flat.shape[0]
    rows = np.arange(n)
    losses = -(log_probs[rows, t])
    # Rust cross_entropy(mean) accumulates in f32 for f32 tensors, f64 for f64.
    loss = float(np.asarray(losses, dtype=dtype).mean())
    prob = (e / denom).astype(dtype)
    prob[rows, t] -= dtype(1.0)
    dlogits = (prob / dtype(n)).astype(dtype).reshape(v_shape)
    return loss, dlogits


def make_config(vocab=512, hidden=128, inter=256, layers=2, heads=4, kv=2,
                max_seq=64, theta=10000.0, rms_norm=True, use_rope=True,
                tie=True, dropout=0.0, eps=1e-5, bias=False, activation="gelu",
                dtype=F32):
    return dict(vocab=vocab, hidden=hidden, inter=inter, layers=layers,
                heads=heads, kv_heads=kv, max_seq=max_seq, rope_theta=theta,
                rms_norm=rms_norm, use_rope=use_rope, tie=tie, dropout=dropout,
                eps=eps, bias=bias, activation=activation, dtype=dtype)


def main_model_config(dtype=F32):
    return make_config(vocab=512, hidden=128, inter=256, layers=2, heads=4,
                       kv=2, max_seq=64, theta=10000.0, rms_norm=True,
                       use_rope=True, tie=True, dropout=0.0, eps=1e-5,
                       bias=False, activation="gelu", dtype=dtype)


def tiny_config(vocab=32, hidden=16, inter=32, layers=1, heads=2, kv=1,
                max_seq=8, dropout=0.0, dtype=F32):
    c = make_config(vocab=vocab, hidden=hidden, inter=inter, layers=layers,
                    heads=heads, kv=kv, max_seq=max_seq, theta=10000.0,
                    rms_norm=True, use_rope=True, tie=True, dropout=dropout,
                    eps=1e-5, bias=False, activation="silu", dtype=dtype)
    return c


class CausalLMNumPy:
    """Explicit-parameter CausalLM with manual reverse-mode autograd."""

    def __init__(self, cfg, seed):
        self.cfg = dict(cfg)
        self.dtype = cfg["dtype"]
        self.params = {}
        self.lora = {}
        self.lora_scale = {}
        self.dropout_sites = []
        self.dropout_counter = []
        self.lora_alpha = None
        self.lora_rank = None
        self._init_params(seed)

    def _add(self, name, arr):
        self.params[name] = np.array(arr, dtype=self.dtype, copy=True)

    def _linear(self, name, in_f, out_f, bias, seed):
        p = linear_init(in_f, out_f, bias, self.dtype, seed)
        self._add(name + ".weight", p["weight"])
        if bias:
            self._add(name + ".bias", p["bias"])

    def _init_params(self, seed):
        c = self.cfg
        d = self.dtype
        s = derive_seed(seed, 0)
        self._add("token_emb.weight",
                  normal((c["vocab"], c["hidden"]), 0.0, 0.02, d, derive_seed(s, 1)))
        hd = c["hidden"] // c["heads"]
        kv_dim = c["kv_heads"] * hd
        for i in range(c["layers"]):
            bseed = derive_seed(s, 10 + i)
            aseed = derive_seed(bseed, 100 + i)
            pre = "blocks.%d" % i
            self._linear(pre + ".attn.q_proj", c["hidden"], c["hidden"], c["bias"], derive_seed(aseed, 1))
            self._linear(pre + ".attn.k_proj", c["hidden"], kv_dim, c["bias"], derive_seed(aseed, 2))
            self._linear(pre + ".attn.v_proj", c["hidden"], kv_dim, c["bias"], derive_seed(aseed, 3))
            self._linear(pre + ".attn.o_proj", c["hidden"], c["hidden"], c["bias"], derive_seed(aseed, 4))
            self._add(pre + ".norm1.weight", np.ones(c["hidden"], dtype=d))
            self._add(pre + ".norm2.weight", np.ones(c["hidden"], dtype=d))
            mseed = derive_seed(bseed, 200 + i)
            if c["activation"] == "silu":
                self._linear(pre + ".mlp.gate", c["hidden"], c["inter"], c["bias"], derive_seed(mseed, 1))
                self._linear(pre + ".mlp.up", c["hidden"], c["inter"], c["bias"], derive_seed(mseed, 2))
                self._linear(pre + ".mlp.down", c["inter"], c["hidden"], c["bias"], derive_seed(mseed, 3))
            else:
                self._linear(pre + ".mlp.fc1", c["hidden"], c["inter"], c["bias"], derive_seed(mseed, 1))
                self._linear(pre + ".mlp.fc2", c["inter"], c["hidden"], c["bias"], derive_seed(mseed, 2))
            if c["dropout"] > 0.0:
                self.dropout_sites.append(("attn", i, derive_seed(bseed, 100 + i), 0))
                self.dropout_sites.append(("mlp", i, derive_seed(bseed, 300 + i), 0))
                self.dropout_counter.extend([0, 0])
        self._add("norm_f.weight", np.ones(c["hidden"], dtype=d))
        if not c["tie"]:
            self._linear("lm_head", c["hidden"], c["vocab"], c["bias"], derive_seed(s, 3))
        if c["use_rope"]:
            hd = c["hidden"] // c["heads"]
            half = hd // 2
            inv = np.array([c["rope_theta"] ** (-(2.0 * j) / float(hd))
                            for j in range(half)], dtype=np.float64)
            pos = np.arange(c["max_seq"], dtype=np.float64)[:, None] * inv[None, :]
            self.rope_cos = np.cos(pos).astype(d)
            self.rope_sin = np.sin(pos).astype(d)
        else:
            self.rope_cos = self.rope_sin = None

    # --- parameter helpers -------------------------------------------------
    def param_names(self, trainable_only=False):
        names = list(self.params.keys())
        lora_names = []
        for mod in sorted(self.lora.keys()):
            lora_names.append(mod + ".lora_A")
            lora_names.append(mod + ".lora_B")
        if trainable_only and self.lora:
            return sorted(lora_names)
        return names + sorted(lora_names)

    def num_parameters(self, trainable_only=False):
        total = 0
        if trainable_only and self.lora:
            for mod in self.lora:
                total += self.lora[mod]["A"].size + self.lora[mod]["B"].size
            return total
        total += sum(int(v.size) for v in self.params.values())
        for mod in self.lora:
            total += self.lora[mod]["A"].size + self.lora[mod]["B"].size
        return total

    def get_param(self, name):
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            mod, which = name.rsplit(".lora_", 1)
            return self.lora[mod]["A" if which == "A" else "B"]
        return self.params[name]

    def set_param(self, name, value):
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            mod, which = name.rsplit(".lora_", 1)
            self.lora[mod]["A" if which == "A" else "B"] = value
        else:
            self.params[name] = value

    def attach_lora(self, mod, rank, alpha, seed):
        if mod.endswith(".bias"):
            return
        w = self.params.get(mod + ".weight")
        if w is None:
            return
        out_f, in_f = w.shape
        a = kaiming_uniform((rank, in_f), in_f, self.dtype, seed)
        b = np.zeros((out_f, rank), dtype=self.dtype)
        self.lora[mod] = {"A": a, "B": b, "rank": rank, "alpha": alpha,
                          "scale": float(alpha) / float(rank)}

    def drop_add_lora(self, mod, seed):
        w = self.params.get(mod + ".weight")
        if w is None:
            return
        out_f, rank = self.lora[mod]["B"].shape
        self.lora[mod]["B"] = zeros((out_f, rank), self.dtype)

    def apply_lora(self, rank=8, alpha=16.0, seed=11):
        count = 0
        c = self.cfg
        for i in range(c["layers"]):
            pre = "blocks.%d" % i
            s = derive_seed(seed, 5000 + i)
            for j, nm in enumerate(("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj")):
                self.attach_lora(pre + "." + nm, rank, alpha, derive_seed(s, j))
                count += 1
            if c["activation"] == "silu":
                mnames = ("mlp.gate", "mlp.up", "mlp.down")
            else:
                mnames = ("mlp.fc1", "mlp.fc2")
            for j, nm in enumerate(mnames):
                self.attach_lora(pre + "." + nm, rank, alpha, derive_seed(s, 10 + j))
                count += 1
        return count

    def effective_weight(self, mod, linear_kind):
        """linear_kind is 'weight' or 'bias'."""
        key = mod + "." + linear_kind
        w = self.params[key]
        if linear_kind == "weight" and mod in self.lora:
            L = self.lora[mod]
            return (w + self.dtype(L["scale"]) * (L["B"] @ L["A"])).astype(self.dtype)
        return w

    def set_training(self, flag):
        self._training_flag = bool(flag)

    def _dropout(self, x, site_idx, training):
        if not training or self.cfg["dropout"] == 0.0:
            return x, None
        # deterministic inverted dropout seeded from site seed/counter
        site_seed = self.dropout_sites[site_idx][2]
        counter = self.dropout_counter[site_idx] + 1
        self.dropout_counter[site_idx] = counter
        rng = SplitMixRng(derive_seed(site_seed, counter))
        p = float(self.cfg["dropout"])
        flat = x.ravel()
        mask = np.empty(flat.size, dtype=self.dtype)
        keep = self.dtype(1.0 / (1.0 - p))
        for j in range(flat.size):
            mask[j] = keep if rng.next_f64() >= p else self.dtype(0.0)
        mask = mask.reshape(x.shape)
        return (x * mask).astype(self.dtype), mask

    def dropout_state(self):
        return [(self.dropout_sites[i][2], self.dropout_counter[i])
                for i in range(len(self.dropout_sites))]

    def restore_dropout_state(self, state):
        self.dropout_sites = [(s[0], s[1], s[2], c) for s, c in zip(self.dropout_sites, state)]
        self.dropout_counter = [int(c) for _, c in state]

    # --- ops ---------------------------------------------------------------
    def _linear_fwd(self, mod, x, cache, training=False):
        keyw = mod + ".weight"
        keyb = mod + ".bias"
        w = self.effective_weight(mod, "weight")
        b = self.params.get(keyb)
        if b is not None and mod in self.lora:
            b = self.params[keyb]
        y = x @ w.T
        if b is not None:
            y = y + b
        y = y.astype(self.dtype, copy=False)
        cache[mod] = {"x": x, "w": w}
        return y

    def _linear_bwd(self, mod, dy, cache, grads, trainable):
        item = cache[mod]
        x = item["x"]
        w = item["w"]
        x2 = x.reshape(-1, x.shape[-1])
        dy2 = dy.reshape(-1, dy.shape[-1])
        dweff = (dy2.T @ x2).astype(self.dtype)
        dx = (dy2 @ w).reshape(x.shape)
        if mod in self.lora:
            if trainable is None or (mod + ".lora_A") in trainable:
                L = self.lora[mod]
                scale = self.dtype(L["scale"])
                grads[mod + ".lora_A"] = grads.get(mod + ".lora_A", np.zeros_like(L["A"])) + (
                    scale * (L["B"].T @ dweff)).astype(self.dtype)
                grads[mod + ".lora_B"] = grads.get(mod + ".lora_B", np.zeros_like(L["B"])) + (
                    scale * (dweff @ L["A"].T)).astype(self.dtype)
        else:
            wkey = mod + ".weight"
            if trainable is None or wkey in trainable:
                grads[wkey] = grads.get(wkey, np.zeros_like(self.params[wkey])) + dweff
        bkey = mod + ".bias"
        if bkey in self.params and (trainable is None or bkey in trainable):
            grads[bkey] = grads.get(bkey, np.zeros_like(self.params[bkey])) + dy2.sum(axis=0).astype(self.dtype)
        return dx.astype(self.dtype, copy=False)

    def _apply_rope(self, x, positions_cos, positions_sin, half):
        c = np.concatenate([positions_cos, positions_cos], axis=-1)[None, None, :, :]
        s = np.concatenate([positions_sin, positions_sin], axis=-1)[None, None, :, :]
        x1 = x[..., :half]
        x2 = x[..., half:]
        rot = np.concatenate([-x2, x1], axis=-1)
        return (x * c + rot * s).astype(self.dtype)

    def _rope_bwd(self, dy, positions_cos, positions_sin, half):
        c = np.concatenate([positions_cos, positions_cos], axis=-1)[None, None, :, :]
        s = np.concatenate([positions_sin, positions_sin], axis=-1)[None, None, :, :]
        # dy is [B, H, S, HD]; c/s broadcast to [1,1,S,HD]
        dy1 = dy[..., :half]
        dy2 = dy[..., half:]
        c1 = c[..., :half]
        c2 = c[..., half:]
        s1 = s[..., :half]
        s2 = s[..., half:]
        dx1 = dy1 * c1 + dy2 * s2
        dx2 = -dy1 * s1 + dy2 * c2
        return np.concatenate([dx1, dx2], axis=-1).astype(self.dtype)

    # --- forward -----------------------------------------------------------
    def forward(self, tokens, training=False, need_cache=True):
        c = self.cfg
        d = self.dtype
        tokens = np.asarray(tokens, dtype=np.int64)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        B, S = tokens.shape
        E = self.params["token_emb.weight"]
        x = E[tokens].astype(d, copy=False)
        cache = {"tokens": tokens, "B": B, "S": S, "layers": [], "training": bool(training)}
        hd = c["hidden"] // c["heads"]
        half = hd // 2
        kv_dim = c["kv_heads"] * hd
        group = c["heads"] // c["kv_heads"]
        cos_s = self.rope_cos[:S] if c["use_rope"] else None
        sin_s = self.rope_sin[:S] if c["use_rope"] else None
        scale = d(1.0 / math.sqrt(float(hd)))
        mask = np.triu(np.ones((S, S), dtype=bool), 1)
        drop_idx = 0
        for i in range(c["layers"]):
            pre = "blocks.%d" % i
            lc = {}
            n1, n1_cache = rmsnorm_fwd(x, self.params[pre + ".norm1.weight"], d(c["eps"]))
            lc["n1"] = n1
            lc["n1_r"] = n1_cache[1]
            lc["x_in"] = x
            lc["pre"] = pre
            q = self._linear_fwd(pre + ".attn.q_proj", n1, lc, training)
            k = self._linear_fwd(pre + ".attn.k_proj", n1, lc, training)
            v = self._linear_fwd(pre + ".attn.v_proj", n1, lc, training)
            q = q.reshape(B, S, c["heads"], hd).transpose(0, 2, 1, 3)
            k = k.reshape(B, S, c["kv_heads"], hd).transpose(0, 2, 1, 3)
            v = v.reshape(B, S, c["kv_heads"], hd).transpose(0, 2, 1, 3)
            if c["use_rope"]:
                q = self._apply_rope(q, cos_s, sin_s, half)
                k = self._apply_rope(k, cos_s, sin_s, half)
            kx = np.repeat(k, group, axis=1)
            vx = np.repeat(v, group, axis=1)
            scores = (q @ kx.transpose(0, 1, 3, 2)).astype(d) * scale
            scores = np.where(mask[None, None, :, :], d(-1e9), scores).astype(d)
            probs = softmax_np(scores, axis=-1).astype(d)
            ctx = (probs @ vx).transpose(0, 2, 1, 3).reshape(B, S, c["hidden"]).astype(d)
            a_raw = self._linear_fwd(pre + ".attn.o_proj", ctx, lc, training)
            if c["dropout"] > 0.0:
                a, a_mask = self._dropout(a_raw, drop_idx, training)
                lc["attn_drop_mask"] = a_mask
            else:
                a, lc["attn_drop_mask"] = a_raw, None
            if c["dropout"] > 0.0:
                drop_idx += 1
            x1 = (x + a).astype(d)
            n2, n2_cache = rmsnorm_fwd(x1, self.params[pre + ".norm2.weight"], d(c["eps"]))
            lc["x1"] = x1
            lc["n2"] = n2
            lc["n2_r"] = n2_cache[1]
            lc["q"] = q
            lc["k"] = k
            lc["v"] = v
            lc["probs"] = probs
            lc["ctx"] = ctx
            lc["mask"] = mask
            if c["activation"] == "silu":
                gpre = self._linear_fwd(pre + ".mlp.gate", n2, lc, training)
                upre = self._linear_fwd(pre + ".mlp.up", n2, lc, training)
                g = silu(gpre).astype(d)
                u = upre
                h = (g * u).astype(d)
                if c["dropout"] > 0.0:
                    hd_in, h_mask = self._dropout(h, drop_idx, training)
                    lc["mlp_drop_mask"] = h_mask
                else:
                    hd_in, lc["mlp_drop_mask"] = h, None
                if c["dropout"] > 0.0:
                    drop_idx += 1
                ff = self._linear_fwd(pre + ".mlp.down", hd_in, lc, training)
                lc.update({"gpre": gpre, "upre": upre, "g": g, "u": u, "h_drop": hd_in, "ff": ff})
            else:
                pre1 = self._linear_fwd(pre + ".mlp.fc1", n2, lc, training)
                if d == F32:
                    act = gelu_f32_as(pre1)
                else:
                    act = gelu_f64_exact(pre1)
                if c["dropout"] > 0.0:
                    act_d, act_mask = self._dropout(act, drop_idx, training)
                    lc["mlp_drop_mask"] = act_mask
                else:
                    act_d, lc["mlp_drop_mask"] = act, None
                if c["dropout"] > 0.0:
                    drop_idx += 1
                ff = self._linear_fwd(pre + ".mlp.fc2", act_d, lc, training)
                lc.update({"pre1": pre1, "act_drop": act_d, "ff": ff})
            x = (x1 + ff).astype(d)
            lc["x_out"] = x
            if need_cache:
                cache["layers"].append(lc)
        h_final, nf_cache = rmsnorm_fwd(x, self.params["norm_f.weight"], d(c["eps"]))
        if c["tie"]:
            logits = (h_final @ E.T).astype(d)
            cache["tie"] = True
        else:
            logits = self._linear_fwd("lm_head", h_final, cache, training)
            cache["tie"] = False
        cache["h_final"] = h_final
        cache["nf_x"] = nf_cache[0]
        cache["nf_r"] = nf_cache[1]
        cache["x_final"] = x
        return logits.astype(d, copy=False), cache

    # --- backward ----------------------------------------------------------
    def backward(self, cache, dlogits, trainable=None, accumulate=None):
        c = self.cfg
        d = self.dtype
        grads = {} if accumulate is None else accumulate
        B, S = cache["B"], cache["S"]
        hd = c["hidden"] // c["heads"]
        half = hd // 2
        kv_dim = c["kv_heads"] * hd
        group = c["heads"] // c["kv_heads"]
        cos_s = self.rope_cos[:S] if c["use_rope"] else None
        sin_s = self.rope_sin[:S] if c["use_rope"] else None
        scale = d(1.0 / math.sqrt(float(hd)))

        def add_grad(name, g):
            if trainable is not None and name not in trainable:
                return
            grads[name] = grads.get(name, np.zeros_like(self.params[name])) + g.astype(d)

        # output norm / tied head
        if cache["tie"]:
            E = self.params["token_emb.weight"]
            hf = cache["h_final"]
            if trainable is None or "token_emb.weight" in trainable:
                dE_head = (dlogits.reshape(-1, c["vocab"]).T @ hf.reshape(-1, c["hidden"])).astype(d)
                grads["token_emb.weight"] = grads.get("token_emb.weight", np.zeros_like(E)) + dE_head
            dh = (dlogits @ E).astype(d)
        else:
            dh = self._linear_bwd("lm_head", dlogits, cache, grads, trainable)
        dx, dw_nf = rmsnorm_bwd(dh, (cache["nf_x"], cache["nf_r"]),
                                self.params["norm_f.weight"])
        dx = dx.astype(d)
        add_grad("norm_f.weight", dw_nf)

        drop_idx_forward = []
        for lc in cache["layers"]:
            drop_idx_forward.append(lc)

        for i in reversed(range(c["layers"])):
            lc = cache["layers"][i]
            pre = lc["pre"]
            x1 = lc["x1"]
            n2 = lc["n2"]
            dout = dx
            # residual: x = x1 + ff
            d_ff = dout
            d_x1 = dout
            if c["activation"] == "silu":
                dh_drop = self._linear_bwd(pre + ".mlp.down", d_ff, lc, grads, trainable)
                if lc.get("mlp_drop_mask") is not None:
                    dh_drop = (dh_drop * lc["mlp_drop_mask"]).astype(d)
                # dh_drop is gradient wrt h = g*u (post-dropout input)
                g = lc["g"]
                u = lc["u"]
                gpre = lc["gpre"]
                dg = (dh_drop * u).astype(d)
                du = (dh_drop * g).astype(d)
                dgpre = silu_bwd(gpre, dg).astype(d)
                dg_dn2 = self._linear_bwd(pre + ".mlp.gate", dgpre, lc, grads, trainable)
                du_dn2 = self._linear_bwd(pre + ".mlp.up", du, lc, grads, trainable)
                dn2 = (dg_dn2 + du_dn2).astype(d)
            else:
                d_act_drop = self._linear_bwd(pre + ".mlp.fc2", d_ff, lc, grads, trainable)
                if lc.get("mlp_drop_mask") is not None:
                    d_act_drop = (d_act_drop * lc["mlp_drop_mask"]).astype(d)
                dpre1 = gelu_bwd(lc["pre1"], d_act_drop, d).astype(d)
                dn2 = self._linear_bwd(pre + ".mlp.fc1", dpre1, lc, grads, trainable)
            dn2 = dn2.astype(d)
            dx_norm2, dw_n2 = rmsnorm_bwd(dn2, (x1, lc["n2_r"]),
                                          self.params[pre + ".norm2.weight"])
            d_x1 = (d_x1 + dx_norm2).astype(d)
            add_grad(pre + ".norm2.weight", dw_n2)

            # attention residual: x1 = x_in + dropout(a_raw)
            d_x_in = d_x1
            d_a_raw = d_x1
            if lc.get("attn_drop_mask") is not None:
                d_a_raw = (d_a_raw * lc["attn_drop_mask"]).astype(d)
            d_ctx = self._linear_bwd(pre + ".attn.o_proj", d_a_raw, lc, grads, trainable)
            # ctx=[B,S,H] -> [B,H,S,HD]
            dctx_h = d_ctx.reshape(B, S, c["heads"], hd).transpose(0, 2, 1, 3)
            probs = lc["probs"]
            vx = np.repeat(lc["v"], group, axis=1)
            q = lc["q"]
            kx = np.repeat(lc["k"], group, axis=1)
            dprobs = (dctx_h @ vx.transpose(0, 1, 3, 2)).astype(d)
            dvx = (probs.transpose(0, 1, 3, 2) @ dctx_h).astype(d)
            dscores = (probs * (dprobs - np.sum(dprobs * probs, axis=-1, keepdims=True))).astype(d)
            dscores = (dscores * scale).astype(d)
            dq = (dscores @ kx).astype(d)
            dkx = (dscores.transpose(0, 1, 3, 2) @ q).astype(d)
            # sum repeated query-head gradients back into KV heads
            dk_rope = dkx.reshape(B, c["kv_heads"], group, S, hd).sum(axis=2).astype(d)
            dv = dvx.reshape(B, c["kv_heads"], group, S, hd).sum(axis=2).astype(d)
            if c["use_rope"]:
                dq = self._rope_bwd(dq, cos_s, sin_s, half)
                dk_rope = self._rope_bwd(dk_rope, cos_s, sin_s, half)
            dq_flat = dq.transpose(0, 2, 1, 3).reshape(B, S, c["heads"] * hd)
            dk_flat = dk_rope.transpose(0, 2, 1, 3).reshape(B, S, kv_dim)
            dv_flat = dv.transpose(0, 2, 1, 3).reshape(B, S, kv_dim)
            dn1_q = self._linear_bwd(pre + ".attn.q_proj", dq_flat, lc, grads, trainable)
            dn1_k = self._linear_bwd(pre + ".attn.k_proj", dk_flat, lc, grads, trainable)
            dn1_v = self._linear_bwd(pre + ".attn.v_proj", dv_flat, lc, grads, trainable)
            dn1 = (dn1_q + dn1_k + dn1_v).astype(d)
            dx_norm1, dw_n1 = rmsnorm_bwd(dn1, (lc["x_in"], lc["n1_r"]),
                                          self.params[pre + ".norm1.weight"])
            add_grad(pre + ".norm1.weight", dw_n1)
            dx = (d_x_in + dx_norm1).astype(d)

        # token embedding lookup gradient
        if trainable is None or "token_emb.weight" in trainable:
            E = self.params["token_emb.weight"]
            dE = grads.get("token_emb.weight", np.zeros_like(E))
            np.add.at(dE, cache["tokens"].reshape(-1), dx.reshape(-1, c["hidden"]))
            grads["token_emb.weight"] = dE
        return grads


def zeros(shape, dtype):
    return np.zeros(shape, dtype=dtype)


def zeros_like(a):
    return np.zeros_like(a)


# ---------------------------------------------------------------------------
# Optimizer / training helpers
# ---------------------------------------------------------------------------

class AdamWNumPy:
    def __init__(self, model, param_names, lr, beta1=0.9, beta2=0.999,
                 eps=1e-8, weight_decay=0.01, decoupled=True):
        self.model = model
        self.names = list(param_names)
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.decoupled = bool(decoupled)
        self.m = {}
        self.v = {}
        self.step_count = 0

    def zero_grad(self):
        return None

    def step(self, grads):
        self.step_count += 1
        t = self.step_count
        bc1 = 1.0 - self.beta1 ** t
        bc2 = 1.0 - self.beta2 ** t
        dtype = self.model.dtype
        for name in self.names:
            p = self.model.get_param(name)
            g = grads.get(name)
            if g is None:
                continue
            g = g.astype(dtype, copy=False)
            if not self.decoupled and self.weight_decay != 0.0:
                g = (g + p * dtype(self.weight_decay)).astype(dtype)
            m_prev = self.m.get(name)
            v_prev = self.v.get(name)
            if m_prev is None:
                m_prev = np.zeros_like(p)
                v_prev = np.zeros_like(p)
            m = (m_prev * dtype(self.beta1) + g * dtype(1.0 - self.beta1)).astype(dtype)
            v = (v_prev * dtype(self.beta2) + (g * g) * dtype(1.0 - self.beta2)).astype(dtype)
            self.m[name] = m
            self.v[name] = v
            m_hat = m / dtype(bc1)
            v_hat = v / dtype(bc2)
            denom = np.sqrt(v_hat).astype(dtype) + dtype(self.eps)
            update = (m_hat / denom).astype(dtype)
            if self.decoupled and self.weight_decay != 0.0:
                step_term = (update + p * dtype(self.weight_decay)).astype(dtype)
            else:
                step_term = update
            newp = (p - step_term * dtype(self.lr)).astype(dtype)
            self.model.set_param(name, newp)

    def state_dict(self):
        out = {"step": self.step_count, "lr": self.lr}
        for name in self.names:
            if name in self.m:
                out["m:" + name] = self.m[name].copy()
                out["v:" + name] = self.v[name].copy()
        return out

    def load_state_dict(self, state):
        self.step_count = int(state["step"])
        self.lr = float(state["lr"])
        self.m = {}
        self.v = {}
        for name in self.names:
            if ("m:" + name) in state:
                self.m[name] = np.array(state["m:" + name], copy=True)
                self.v[name] = np.array(state["v:" + name], copy=True)


def clip_grad_norm(grads, names, max_norm):
    total_sq = 0.0
    for n in names:
        g = grads.get(n)
        if g is not None:
            gf = g.astype(np.float64)
            total_sq += float(np.sum(gf * gf))
    norm = math.sqrt(total_sq)
    if math.isfinite(norm) and norm > max_norm:
        coef = float(max_norm) / (norm + 1e-6)
        for n in names:
            if n in grads:
                grads[n] = (grads[n].astype(np.float64) * coef).astype(grads[n].dtype)
    return norm


def mlp_init(seed1=101, seed2=102, dtype=F32):
    return {
        "fc1": linear_init(512, 512, True, dtype, seed1),
        "fc2": linear_init(512, 10, True, dtype, seed2),
    }


def det_labels(n, classes):
    i = np.arange(n, dtype=np.int64)
    return ((i * 7 + 3) % classes).astype(np.int64)


def _phase_extras(phases, samples_per_sec):
    """Protocol 3.0 supplementary training-phase breakdown extras."""
    out = {}
    for name, raw in phases:
        if not raw:
            continue
        out["phase_%s_median_ms" % name] = round(PB.median_of(raw), 6)
        out["phase_%s_raw_ms" % name] = [round(v, 6) for v in raw]
    out["samples_per_sec"] = round(samples_per_sec, 6)
    return out


def mlp_forward_backward(mlp, x, targets, dtype=F32, need_grads=True, phase=None):
    _tf = time.perf_counter() if phase is not None else None
    w1, b1 = mlp["fc1"]["weight"], mlp["fc1"]["bias"]
    w2, b2 = mlp["fc2"]["weight"], mlp["fc2"]["bias"]
    pre = (x @ w1.T + b1).astype(dtype)
    act = np.maximum(pre, dtype(0.0)).astype(dtype)
    logits = (act @ w2.T + b2).astype(dtype)
    loss, dlogits = cross_entropy_np(logits, targets, dtype)
    if phase is not None:
        phase["forward_loss_ms"] = (time.perf_counter() - _tf) * 1000.0
    if not need_grads:
        return loss, logits, None
    _tb = time.perf_counter() if phase is not None else None
    dlogits_flat = dlogits.reshape(-1, dlogits.shape[-1])
    act_flat = act.reshape(-1, act.shape[-1])
    pre_flat = pre.reshape(-1, pre.shape[-1])
    x_flat = x.reshape(-1, x.shape[-1])
    grads = {}
    grads["fc2.weight"] = (dlogits_flat.T @ act_flat).astype(dtype)
    grads["fc2.bias"] = dlogits_flat.sum(axis=0).astype(dtype)
    dact = (dlogits_flat @ w2).reshape(act.shape).astype(dtype)
    dpre = (dact * (pre > dtype(0.0))).astype(dtype)
    dpre_flat = dpre.reshape(-1, pre.shape[-1])
    grads["fc1.weight"] = (dpre_flat.T @ x_flat).astype(dtype)
    grads["fc1.bias"] = dpre_flat.sum(axis=0).astype(dtype)
    if phase is not None:
        phase["backward_ms"] = (time.perf_counter() - _tb) * 1000.0
    return loss, logits, grads


def mlp_step(mlp, x, targets, opt, dtype=F32):
    loss, _, grads = mlp_forward_backward(mlp, x, targets, dtype)
    opt.step(grads)
    return loss


def apply_mlp_grads(mlp, grads, dtype=F32):
    for k in ("fc1", "fc2"):
        for part in ("weight", "bias"):
            g = grads.get(k + "." + part)
            if g is not None:
                mlp[k][part] = (mlp[k][part] - dtype(0.0) * g).astype(dtype)


# ---------------------------------------------------------------------------
# Row runners
# ---------------------------------------------------------------------------

def run_training_section(r, env, model_dir=None):
    """Emit the 9 training/correctness reference rows."""
    rows = []

    batch = 128
    x_mlp = PB.det_f32(110, batch * 512, 0.5).reshape(batch, 512)
    target_mlp = det_labels(batch, 10)
    flops = 3.0 * (2.0 * (batch * 512.0 * 512.0 + batch * 512.0 * 10.0))

    # 1. MLP full training step
    def mlp_train_row():
        mlp = mlp_init()
        opt = AdamWNumPy(None, [], 1e-3)  # placeholder replaced below
        class PObj:
            dtype = F32
        opt.model = PObj()
        opt.names = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
        # wrap get/set on the nested dict
        def getp(name):
            k, part = name.split(".")
            return mlp[k][part]
        def setp(name, val):
            k, part = name.split(".")
            mlp[k][part] = val
        opt.getp = getp
        opt.setp = setp
        # use a tiny adapter in step via monkey-patched methods
        class OptAdapter(AdamWNumPy):
            def __init__(self_):
                super().__init__(None, opt.names, 1e-3)
                self_.model = PObj()
            def step(self_, grads):
                self_.step_count += 1
                t = self_.step_count
                bc1 = 1.0 - self_.beta1 ** t
                bc2 = 1.0 - self_.beta2 ** t
                dtype = F32
                for name in self_.names:
                    p = getp(name)
                    g = grads.get(name)
                    if g is None:
                        continue
                    g = g.astype(dtype, copy=False)
                    if not self_.decoupled and self_.weight_decay != 0.0:
                        g = (g + p * dtype(self_.weight_decay)).astype(dtype)
                    m0 = self_.m.get(name, np.zeros_like(p))
                    v0 = self_.v.get(name, np.zeros_like(p))
                    m = (m0 * dtype(self_.beta1) + g * dtype(1.0 - self_.beta1)).astype(dtype)
                    v = (v0 * dtype(self_.beta2) + (g * g) * dtype(1.0 - self_.beta2)).astype(dtype)
                    self_.m[name] = m
                    self_.v[name] = v
                    mh = (m / dtype(bc1)).astype(dtype)
                    vh = (v / dtype(bc2)).astype(dtype)
                    upd = (mh / (np.sqrt(vh).astype(dtype) + dtype(self_.eps))).astype(dtype)
                    st = (upd + p * dtype(self_.weight_decay)).astype(dtype)
                    setp(name, (p - st * dtype(self_.lr)).astype(dtype))
        opt = OptAdapter()
        losses = []
        def step():
            loss, _, grads = mlp_forward_backward(mlp, x_mlp, target_mlp, F32)
            opt.step(grads)
            return loss
        warmup = 3
        iters = 30
        for _ in range(warmup):
            step()
        raw = []
        phase_fwd, phase_bwd, phase_opt = [], [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            phase = {}
            loss, _, grads = mlp_forward_backward(mlp, x_mlp, target_mlp, F32, phase=phase)
            to0 = time.perf_counter()
            opt.step(grads)
            phase_opt.append((time.perf_counter() - to0) * 1000.0)
            raw.append((time.perf_counter() - t0) * 1000.0)
            losses.append(loss)
            phase_fwd.append(phase["forward_loss_ms"])
            phase_bwd.append(phase["backward_ms"])
        loss0, loss1 = losses[0], losses[-1]
        extras = {
            "parameters": 267786,
            "loss_first_measured": round(loss0, 6),
            "loss_last_measured": round(loss1, 6),
            "loss_decreased": bool(loss1 < loss0),
            "working_set_bytes_estimate": int((batch * 512 + 512 * 512 + 512 + 512 * 10 + 10 + batch * 10) * 4),
        }
        extras.update(_phase_extras(
            [("forward_loss", phase_fwd), ("backward", phase_bwd), ("optimizer", phase_opt)],
            batch * (1000.0 / PB.median_of(raw))))
        out = r._finish(
            "mlp.train_step.b128_512_512_10_adamw_f32", "ml_train",
            "batch=128, Linear(512->512)+ReLU+Linear(512->10), cross-entropy mean, AdamW(lr=1e-3, wd=0.01)",
            "float32 parameters/activations, int64 targets", warmup, iters, raw, None,
            "training steps/s",
            "NumPy manual forward/backward/AdamW reference: zero_grad, forward, cross_entropy_loss(mean), backward, decoupled AdamW update; flops = 3x forward matmul FLOPs; supplementary phase_* timings and samples_per_sec reported",
            flops=flops, fp=False,
            extras=extras,
            rate_scale=1.0,
        )
        return out
    mlp_train_row()
    rows.append(r.rows[-1])

    # 2. MLP forward + backward only
    def mlp_fb_row():
        mlp = mlp_init()
        warmup, iters = 3, 30
        def step():
            loss, _, _ = mlp_forward_backward(mlp, x_mlp, target_mlp, F32)
            return loss
        for _ in range(warmup):
            step()
        raw = []
        losses = []
        phase_fwd, phase_bwd = [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            phase = {}
            loss, _, _ = mlp_forward_backward(mlp, x_mlp, target_mlp, F32, phase=phase)
            raw.append((time.perf_counter() - t0) * 1000.0)
            losses.append(loss)
            phase_fwd.append(phase["forward_loss_ms"])
            phase_bwd.append(phase["backward_ms"])
        loss_value = losses[-1]
        extras = {
            "loss_value": round(loss_value, 6),
            "working_set_bytes_estimate": int((batch * 512 + 512 * 512 + 512 + 512 * 10 + 10 + batch * 10) * 4),
        }
        extras.update(_phase_extras(
            [("forward_loss", phase_fwd), ("backward", phase_bwd)],
            batch * (1000.0 / PB.median_of(raw))))
        r._finish(
            "mlp.forward_backward.b128_512_512_10_f32", "ml_train",
            "batch=128, Linear(512->512)+ReLU+Linear(512->10), cross-entropy mean, backward only",
            "float32 parameters/activations, int64 targets", warmup, iters, raw, None,
            "forward+backward steps/s",
            "NumPy manual forward/backward reference without optimizer step; flops = 3x forward matmul FLOPs; supplementary phase_* timings and samples_per_sec reported",
            flops=flops, fp=False,
            extras=extras,
        )
    mlp_fb_row()
    rows.append(r.rows[-1])

    # 3. AdamW step only on pre-populated gradients
    def mlp_opt_row():
        mlp = mlp_init()
        loss, _, grads = mlp_forward_backward(mlp, x_mlp, target_mlp, F32)
        names = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
        class OptAdapter(AdamWNumPy):
            def __init__(self_):
                super().__init__(None, names, 1e-3)
                self_.model = type("P", (), {"dtype": F32})()
            def step(self_, grads_):
                self_.step_count += 1
                t = self_.step_count
                bc1 = 1.0 - self_.beta1 ** t
                bc2 = 1.0 - self_.beta2 ** t
                dtype = F32
                for name in self_.names:
                    k, part = name.split(".")
                    p = mlp[k][part]
                    g = grads_.get(name)
                    if g is None:
                        continue
                    g = g.astype(dtype, copy=False)
                    m0 = self_.m.get(name, np.zeros_like(p))
                    v0 = self_.v.get(name, np.zeros_like(p))
                    m = (m0 * dtype(self_.beta1) + g * dtype(1.0 - self_.beta1)).astype(dtype)
                    v = (v0 * dtype(self_.beta2) + (g * g) * dtype(1.0 - self_.beta2)).astype(dtype)
                    self_.m[name] = m
                    self_.v[name] = v
                    mh = (m / dtype(bc1)).astype(dtype)
                    vh = (v / dtype(bc2)).astype(dtype)
                    upd = (mh / (np.sqrt(vh).astype(dtype) + dtype(self_.eps))).astype(dtype)
                    st = (upd + p * dtype(self_.weight_decay)).astype(dtype)
                    mlp[k][part] = (p - st * dtype(self_.lr)).astype(dtype)
        opt = OptAdapter()
        warmup, iters = 3, 30
        for _ in range(warmup):
            opt.step(grads)
        raw = []
        for _ in range(iters):
            t0 = time.perf_counter()
            opt.step(grads)
            raw.append((time.perf_counter() - t0) * 1000.0)
        # After timing, verify finiteness (and drain m/v as harness does).
        all_finite = all(np.all(np.isfinite(mlp[k][p])) for k in ("fc1", "fc2") for p in ("weight", "bias"))
        opt.m.clear()
        opt.v.clear()
        r._finish(
            "mlp.optimizer_step.adamw_512x512_f32", "ml_train",
            "267,786 parameters (512x512 + 512 + 512x10 + 10), AdamW(lr=1e-3, wd=0.01), pre-populated gradients",
            "float32", warmup, iters, raw, None, "optimizer steps/s",
            "NumPy AdamW reference step only (m/v moments, bias correction, decoupled weight decay) on constant pre-populated gradients; all updated parameters finite",
            fp=False,
            extras=lambda _: {
                "parameters": 267786,
                "working_set_bytes_estimate": int((512 * 512 + 512 + 512 * 10 + 10) * 4 * 4),
                "self_checked_finite": bool(all_finite),
            },
        )
    mlp_opt_row()
    rows.append(r.rows[-1])

    # 4. CausalLM training step
    def causal_train_row():
        cfg = main_model_config(F32)
        model = CausalLMNumPy(cfg, 7)
        names = model.param_names(trainable_only=False)
        opt = AdamWNumPy(model, names, 1e-3)
        toks = np.array([[(t * 17 + 5) % 512 for t in range(32)]], dtype=np.int64)
        tgt = det_labels(32, 512).reshape(1, 32)
        losses = []
        def step():
            logits, cache = model.forward(toks, training=False)
            loss, dlogits = cross_entropy_np(logits, tgt, F32)
            grads = model.backward(cache, dlogits, trainable=None)
            opt.step(grads)
            return loss
        warmup, iters = 2, 30
        for _ in range(warmup):
            step()
        raw = []
        phase_fwd, phase_bwd, phase_opt = [], [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            tf0 = time.perf_counter()
            logits, cache = model.forward(toks, training=False)
            loss, dlogits = cross_entropy_np(logits, tgt, F32)
            phase_fwd.append((time.perf_counter() - tf0) * 1000.0)
            tb0 = time.perf_counter()
            grads = model.backward(cache, dlogits, trainable=None)
            phase_bwd.append((time.perf_counter() - tb0) * 1000.0)
            to0 = time.perf_counter()
            opt.step(grads)
            phase_opt.append((time.perf_counter() - to0) * 1000.0)
            losses.append(loss)
            raw.append((time.perf_counter() - t0) * 1000.0)
        loss0, loss1 = losses[0], losses[-1]
        extras = {
            "parameters": int(model.num_parameters()),
            "loss_first_measured": round(loss0, 6),
            "loss_last_measured": round(loss1, 6),
            "loss_decreased": bool(loss1 < loss0),
        }
        extras.update(_phase_extras(
            [("forward_loss", phase_fwd), ("backward", phase_bwd), ("optimizer", phase_opt)],
            1000.0 / PB.median_of(raw)))
        r._finish(
            "causal_lm.train_step.b1x32_f32", "ml_train",
            "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256; forward + CE loss + backward + AdamW(lr=1e-3)",
            "float32 weights/activations/gradients, int64 tokens", warmup, iters, raw, None,
            "training steps/s",
            "NumPy manual CausalLM forward/backward/AdamW reference (RMSNorm, RoPE, GQA, GELU, tied LM head, cross-entropy mean); loss decrease verified; supplementary phase_* timings and samples_per_sec reported",
            fp=False,
            extras=extras,
        )
    causal_train_row()
    rows.append(r.rows[-1])

    # 5. Gradcheck MLP f64
    def gradcheck_mlp_row():
        dtype = F64
        fc1 = linear_init(8, 12, True, dtype, 101)
        fc2 = linear_init(12, 4, True, dtype, 102)
        x = np.array(PB.det_f32(211, 4 * 8, 0.5), dtype=F64).reshape(4, 8)  # det_scaled_tensor add 0
        # common.rs det_scaled_tensor scale 0.5 add 0.0 on f64 uses f64 arithmetic?
        # Mirror by casting the same f32 sequence to f64 (within 1e-7 of det_f64).
        target = np.array(PB.det_f32(212, 4 * 4, 0.3), dtype=F64).reshape(4, 4)
        params = [
            ("x", x),
            ("fc1.weight", fc1["weight"]),
            ("fc1.bias", fc1["bias"]),
            ("fc2.weight", fc2["weight"]),
            ("fc2.bias", fc2["bias"]),
        ]
        def fwd(ps):
            xv = ps["x"]
            pre = xv @ fc1["weight"].T + fc1["bias"]
            act = gelu_f64_exact(pre)
            out = act @ fc2["weight"].T + fc2["bias"]
            diff = out - target
            return (diff * diff).mean()
        def analytic():
            pre = x @ fc1["weight"].T + fc1["bias"]
            act = gelu_f64_exact(pre)
            out = act @ fc2["weight"].T + fc2["bias"]
            diff = out - target
            dout = (2.0 / diff.size) * diff
            g = {}
            g["fc2.weight"] = dout.reshape(-1, 4).T @ act.reshape(-1, 12)
            g["fc2.bias"] = dout.reshape(-1, 4).sum(axis=0)
            dact = dout @ fc2["weight"]
            dpre = gelu_bwd(pre, dact, dtype)
            g["fc1.weight"] = dpre.reshape(-1, 12).T @ x.reshape(-1, 8)
            g["fc1.bias"] = dpre.reshape(-1, 12).sum(axis=0)
            g["x"] = dpre @ fc1["weight"]
            return g
        def run_check():
            g = analytic()
            eps, atol, rtol = 1e-6, 1e-5, 1e-4
            max_abs = 0.0
            max_rel = 0.0
            failed = 0
            checked = 0
            total = 0
            for name, arr in params:
                flat = arr.ravel()
                ga = g[name].ravel()
                total += flat.size
                for idx in range(flat.size):
                    orig = flat[idx]
                    flat[idx] = orig + eps
                    lp = fwd({"x": x, "fc1.weight": fc1["weight"], "fc1.bias": fc1["bias"],
                              "fc2.weight": fc2["weight"], "fc2.bias": fc2["bias"]})
                    flat[idx] = orig - eps
                    lm = fwd({"x": x, "fc1.weight": fc1["weight"], "fc1.bias": fc1["bias"],
                              "fc2.weight": fc2["weight"], "fc2.bias": fc2["bias"]})
                    flat[idx] = orig
                    num = (lp - lm) / (2.0 * eps)
                    a = float(ga[idx])
                    err = abs(a - num)
                    tol = atol + rtol * max(abs(a), abs(num))
                    max_abs = max(max_abs, err)
                    if abs(a) > 0:
                        max_rel = max(max_rel, err / max(abs(a), abs(num), 1e-300))
                    if err > tol:
                        failed += 1
                    checked += 1
            return checked, total, failed, max_abs, max_rel
        warmup, iters = 1, 30
        res = None
        for _ in range(warmup):
            res = run_check()
        raw = []
        for _ in range(iters):
            t0 = time.perf_counter()
            res = run_check()
            raw.append((time.perf_counter() - t0) * 1000.0)
        checked, total, failed, max_abs, max_rel = res
        self_verified = bool(failed == 0 and max_abs <= 1e-5)
        r._finish(
            "gradcheck.mlp.b4x8_8_12_4_f64", "ml_train",
            "x[4,8] f64 -> Linear(8->12)+GELU+Linear(12->4) -> MSE(mean) vs [4,4]; checks x, W1, b1, W2, b2 (192 elements)",
            "float64 inputs/parameters/target, central differences (eps=1e-6, atol=1e-5, rtol=1e-4)",
            warmup, iters, raw, None, "gradcheck passes/s",
            "NumPy manual analytical backward vs central finite differences for all 192 input/parameter elements of a float64 2-layer MLP; element-wise criterion |a-n| <= atol + rtol*max(|a|,|n|)",
            fp=False,
            extras=lambda _: {
                "gradcheck_checked_elements": int(checked),
                "gradcheck_total_elements": int(total),
                "gradcheck_failed_elements": int(failed),
                "gradcheck_max_abs_error": float(max_abs),
                "gradcheck_max_rel_error": float(max_rel),
                "gradcheck_eps": 1e-6,
                "gradcheck_atol": 1e-5,
                "gradcheck_rtol": 1e-4,
                "self_verified": bool(self_verified),
            },
        )
    gradcheck_mlp_row()
    rows.append(r.rows[-1])

    # 6. Gradcheck CausalLM f64 sampled
    def gradcheck_lm_row():
        dtype = F64
        cfg = tiny_config(vocab=32, hidden=16, inter=32, layers=1, heads=2, kv=1,
                          max_seq=8, dropout=0.0, dtype=F64)
        model = CausalLMNumPy(cfg, 23)
        tokens = np.array([[1, 3, 5, 7, 9]], dtype=np.int64)
        targets = np.array([[3, 5, 7, 9, 11]], dtype=np.int64)
        chosen = ["token_emb.weight", "blocks.0.attn.q_proj.weight",
                  "blocks.0.mlp.gate.weight", "norm_f.weight"]
        # Deterministic 2 evenly-spread flat indices per tensor
        picks = []
        for name in chosen:
            arr = model.params[name]
            flat = arr.ravel()
            idxs = [int(i * (flat.size - 1) / 1) for i in range(2)] if flat.size >= 2 else [0]
            # evenly spread over [0, size-1]
            idxs = [0, flat.size - 1] if flat.size >= 2 else [0]
            for idx in idxs:
                picks.append((name, idx))
        def run_check():
            logits, cache = model.forward(tokens, training=False)
            loss, dlogits = cross_entropy_np(logits, targets, F64)
            grads = model.backward(cache, dlogits, trainable=None)
            eps, atol, rtol = 1e-6, 1e-5, 1e-4
            checked = 0
            failed = 0
            max_abs = 0.0
            max_rel = 0.0
            total_elements = sum(int(model.params[n].size) for n in chosen)
            for name, idx in picks:
                arr = model.params[name]
                flat = arr.ravel()
                orig = float(flat[idx])
                flat[idx] = orig + eps
                lp_logits, _ = model.forward(tokens, training=False)
                lp = float(np.mean(np.asarray(np.mean(-np.log(np.exp((lp_logits - np.max(lp_logits, -1, keepdims=True)) / 1.0)) * 0.0, -1), dtype=F64)))
                # clean CE calculation below
                def ce(log):
                    flatl = log.reshape(-1, log.shape[-1])
                    m = np.max(flatl, axis=-1, keepdims=True)
                    sh = flatl - m
                    e = np.exp(sh)
                    lse = m[..., 0] + np.log(np.sum(e, axis=-1))
                    return float(np.mean(lse - flatl[np.arange(flatl.shape[0]), targets.reshape(-1)], dtype=F64))
                lp = ce(lp_logits)
                flat[idx] = orig - eps
                lm_logits, _ = model.forward(tokens, training=False)
                lm = ce(lm_logits)
                flat[idx] = orig
                num = (lp - lm) / (2.0 * eps)
                a = float(grads[name].ravel()[idx])
                err = abs(a - num)
                tol = atol + rtol * max(abs(a), abs(num))
                max_abs = max(max_abs, err)
                if abs(a) > 0:
                    max_rel = max(max_rel, err / max(abs(a), abs(num), 1e-300))
                if err > tol:
                    failed += 1
                checked += 1
            return checked, total_elements, failed, max_abs, max_rel
        warmup, iters = 1, 30
        res = None
        for _ in range(warmup):
            res = run_check()
        raw = []
        for _ in range(iters):
            t0 = time.perf_counter()
            res = run_check()
            raw.append((time.perf_counter() - t0) * 1000.0)
        checked, total, failed, max_abs, max_rel = res
        self_verified = bool(failed == 0 and max_abs <= 1e-5 and checked == 8)
        r._finish(
            "gradcheck.causal_lm.b1x5_f64_sampled", "ml_train",
            "CausalLM vocab=32 D=16 layers=1 heads=2 kv=1 FF=32 (SwiGLU+RoPE+RMSNorm+tied), B=1 S=5; 4 parameter tensors x 2 sampled elements = 8 checked",
            "float64 parameters/activations, int64 tokens, central differences (eps=1e-6, atol=1e-5, rtol=1e-4)",
            warmup, iters, raw, None, "sampled gradcheck passes/s",
            "NumPy manual analytical backward of a float64 CausalLM (embedding, RoPE, GQA attention, RMSNorm, SwiGLU, tied LM head, cross-entropy) vs central finite differences on 2 evenly-spaced elements of 4 parameter tensors",
            fp=False,
            extras=lambda _: {
                "gradcheck_checked_elements": int(checked),
                "gradcheck_total_elements": int(total),
                "gradcheck_failed_elements": int(failed),
                "gradcheck_max_abs_error": float(max_abs),
                "gradcheck_max_rel_error": float(max_rel),
                "gradcheck_eps": 1e-6,
                "gradcheck_atol": 1e-5,
                "gradcheck_rtol": 1e-4,
                "gradcheck_max_elements_per_input": 2,
                "self_verified": bool(self_verified),
            },
        )
    gradcheck_lm_row()
    rows.append(r.rows[-1])

    # 7. LoRA training step
    def lora_train_row():
        cfg = main_model_config(F32)
        model = CausalLMNumPy(cfg, 7)
        lora_modules = model.apply_lora(rank=8, alpha=16.0, seed=11)
        names = model.param_names(trainable_only=True)
        lora_params = model.num_parameters(trainable_only=True)
        total_params = model.num_parameters(trainable_only=False)
        opt = AdamWNumPy(model, names, 3e-3)
        toks = np.array([[(t * 17 + 5) % 512 for t in range(32)]], dtype=np.int64)
        tgt = det_labels(32, 512).reshape(1, 32)
        losses = []
        def step():
            logits, cache = model.forward(toks, training=False)
            loss, dlogits = cross_entropy_np(logits, tgt, F32)
            grads = model.backward(cache, dlogits, trainable=set(names))
            opt.step(grads)
            return loss
        warmup, iters = 2, 30
        for _ in range(warmup):
            step()
        raw = []
        phase_fwd, phase_bwd, phase_opt = [], [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            tf0 = time.perf_counter()
            logits, cache = model.forward(toks, training=False)
            loss, dlogits = cross_entropy_np(logits, tgt, F32)
            phase_fwd.append((time.perf_counter() - tf0) * 1000.0)
            tb0 = time.perf_counter()
            grads = model.backward(cache, dlogits, trainable=set(names))
            phase_bwd.append((time.perf_counter() - tb0) * 1000.0)
            to0 = time.perf_counter()
            opt.step(grads)
            phase_opt.append((time.perf_counter() - to0) * 1000.0)
            losses.append(loss)
            raw.append((time.perf_counter() - t0) * 1000.0)
        loss0, loss1 = losses[0], losses[-1]
        extras = {
            "parameters": int(total_params),
            "lora_parameters": int(lora_params),
            "lora_modules": int(lora_modules),
            "lora_rank": 8,
            "loss_first_measured": round(loss0, 6),
            "loss_last_measured": round(loss1, 6),
            "loss_decreased": bool(loss1 < loss0),
        }
        extras.update(_phase_extras(
            [("forward_loss", phase_fwd), ("backward", phase_bwd), ("optimizer", phase_opt)],
            1000.0 / PB.median_of(raw)))
        r._finish(
            "causal_lm.lora_train_step.b1x32_f32", "ml_train",
            "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256; LoRA rank=8 alpha=16 on 12 linear projections (4 attention + 2 MLP per layer x 2 layers); forward + CE loss + backward + AdamW(lr=3e-3) on adapters only",
            "float32 base weights (frozen) and LoRA adapters (trainable), int64 tokens",
            warmup, iters, raw, None, "training steps/s",
            "NumPy manual LoRA reference: A=kaiming_uniform [rank,in], B=0, effective W = W_frozen + (alpha/rank) B A, gradients only for A/B, AdamW(lr=3e-3) on adapters; loss decrease verified; supplementary phase_* timings and samples_per_sec reported",
            fp=False,
            extras=extras,
        )
    lora_train_row()
    rows.append(r.rows[-1])

    # 8. Trainer gradient accumulation with partial final group
    def grad_accum_row():
        cfg = tiny_config(vocab=16, hidden=16, inter=24, layers=1, heads=2,
                          kv=1, max_seq=16, dropout=0.0, dtype=F32)
        tokens = np.array([((i % 7) + 1) for i in range(36)], dtype=np.int64)
        seq = 8
        windows = [(tokens[s:s + seq], tokens[s + 1:s + seq + 1]) for s in range(len(tokens) - seq)]
        batches = []
        for start in range(0, 28, 7):
            idxs = list(range(start, min(start + 7, 28)))
            inp = np.stack([windows[i][0] for i in idxs], axis=0)
            tgt = np.stack([windows[i][1] for i in idxs], axis=0)
            batches.append((inp, tgt))
        # reference full-batch groups (21 and 7 windows)
        first_idx = list(range(0, 21))
        second_idx = list(range(21, 28))
        def collate(idxs):
            inp = np.stack([windows[i][0] for i in idxs], axis=0)
            tgt = np.stack([windows[i][1] for i in idxs], axis=0)
            return inp, tgt
        ref_first = collate(first_idx)
        ref_second = collate(second_idx)

        def run_epoch_params():
            model = CausalLMNumPy(cfg, 4242)
            names = model.param_names()
            opt = AdamWNumPy(model, names, 0.01, weight_decay=0.0)
            # accumulation path
            grads_acc = {}
            group_len = 3
            bi = 0
            losses = []
            total_tokens = 0
            weighted_loss = 0.0
            num_windows = 0
            for bi, (inp, tgt) in enumerate(batches):
                if bi % 3 == 0:
                    grads_acc = {}
                    group_len = min(3, len(batches) - bi)
                # batch CE mean is over B*S tokens, each window has same S,
                # so scaling by 1/group_len gives the full-group mean.
                logits, cache = model.forward(inp, training=False)
                loss, dlogits = cross_entropy_np(logits, tgt, F32)
                scale = F32(1.0 / float(group_len))
                g = model.backward(cache, (dlogits * scale).astype(F32), trainable=None)
                for k, v in g.items():
                    grads_acc[k] = grads_acc.get(k, np.zeros_like(v)) + v
                losses.append(loss)
                weighted_loss += loss * inp.shape[0]
                num_windows += inp.shape[0]
                if (bi + 1) % group_len == 0 or bi == len(batches) - 1:
                    clip_grad_norm(grads_acc, names, 100.0)
                    opt.step(grads_acc)
                    grads_acc = {}
            train_loss = weighted_loss / max(num_windows, 1)
            return model, opt, train_loss, float(opt.step_count), losses

        def ref_manual():
            model = CausalLMNumPy(cfg, 4242)
            names = model.param_names()
            opt = AdamWNumPy(model, names, 0.01, weight_decay=0.0)
            def manual_step(batch, max_norm=100.0):
                inp, tgt = batch
                logits, cache = model.forward(inp, training=False)
                loss, dlogits = cross_entropy_np(logits, tgt, F32)
                grads = model.backward(cache, dlogits, trainable=None)
                gnorm = clip_grad_norm(grads, names, max_norm)
                opt.step(grads)
                return loss, gnorm
            loss1, _ = manual_step(ref_first)
            loss2, norm2 = manual_step(ref_second)
            ref_mean_loss = (loss1 * 21.0 + loss2 * 7.0) / 28.0
            return model, ref_mean_loss, norm2

        def run_once():
            model, opt, train_loss, steps, _ = run_epoch_params()
            ref_model, ref_loss, norm2 = ref_manual()
            # summary history[0].grad_norm is last group's norm2; recompute from
            # the accumulation path by re-running? Store it in closure below.
            return model, ref_model, train_loss, ref_loss, norm2, steps
        # run timing loop (fresh model+trainer per rep)
        warmup, iters = 1, 30
        res = None
        raw = []
        for it in range(warmup + iters):
            t0 = time.perf_counter()
            model, opt, train_loss, steps, _ = run_epoch_params()
            dt = (time.perf_counter() - t0) * 1000.0
            if it >= warmup:
                raw.append(dt)
            res = (model, opt, train_loss, steps)
        model, opt, train_loss, steps = res
        ref_model, ref_loss, norm2 = ref_manual()
        # last group grad norm from accumulation path: derive from model? We
        # record norm during a verification accumulation run with hooks.
        def verify_norm():
            m = CausalLMNumPy(cfg, 4242)
            names = m.param_names()
            opts = AdamWNumPy(m, names, 0.01, weight_decay=0.0)
            grads_acc = {}
            last_norm = 0.0
            for bi, (inp, tgt) in enumerate(batches):
                if bi % 3 == 0:
                    grads_acc = {}
                    gl = min(3, len(batches) - bi)
                logits, cache = m.forward(inp, training=False)
                loss, dlogits = cross_entropy_np(logits, tgt, F32)
                g = m.backward(cache, (dlogits * F32(1.0 / gl)).astype(F32), trainable=None)
                for k, v in g.items():
                    grads_acc[k] = grads_acc.get(k, np.zeros_like(v)) + v
                if (bi + 1) % gl == 0 or bi == len(batches) - 1:
                    last_norm = clip_grad_norm(grads_acc, names, 100.0)
                    opts.step(grads_acc)
                    grads_acc = {}
            return last_norm
        last_norm = verify_norm()
        loss_diff = abs(train_loss - ref_loss)
        norm_diff = abs(last_norm - norm2)
        weight_diff = 0.0
        for name in model.param_names():
            a = model.get_param(name).astype(F64)
            b = ref_model.get_param(name).astype(F64)
            weight_diff = max(weight_diff, float(np.max(np.abs(a - b))))
        self_verified = bool(steps == 2 and loss_diff <= 1e-4 and norm_diff <= 2e-3 and weight_diff <= 2e-4)
        r._finish(
            "trainer.grad_accum.b7x8_accum3_f32", "ml_train",
            "tiny CausalLM vocab=16 D=16 layers=1, 36 tokens, seq=8, batch=7 => 28 windows / 4 micro-batches, accum=3 => 2 optimizer steps (groups 3+1)",
            "float32 parameters/activations, int64 tokens", warmup, iters, raw, None,
            "trainer epochs/s",
            "NumPy manual Trainer accumulation reference: 4 micro-batches of 7 windows grouped 3+1, gradients scaled by actual group length, global-norm clip 100, AdamW(lr=0.01, wd=0); verified against two manual full-batch-mean steps (21 + 7 windows)",
            fp=False,
            extras=lambda _: {
                "parameters": int(ref_model.num_parameters()),
                "micro_batches": 4,
                "optimizer_steps": int(steps),
                "training_loss": round(train_loss, 6),
                "loss_abs_diff_vs_reference": float(loss_diff),
                "grad_norm_abs_diff_vs_reference": float(norm_diff),
                "max_abs_weight_diff_vs_reference": float(weight_diff),
                "self_verified": bool(self_verified),
            },
        )
    grad_accum_row()
    rows.append(r.rows[-1])

    # 9. Trainer checkpoint roundtrip
    def checkpoint_row():
        cfg = main_model_config(F32)
        cfg["dropout"] = 0.1
        tokens = np.array([((i * 17 + 5) % 512) for i in range(32)], dtype=np.int64)
        seq = 8
        windows = [(tokens[s:s + seq], tokens[s + 1:s + seq + 1]) for s in range(len(tokens) - seq)]
        batches = []
        for start in range(0, len(windows), 4):
            idxs = list(range(start, min(start + 4, len(windows))))
            if len(idxs) < 4:
                break
            inp = np.stack([windows[i][0] for i in idxs], axis=0)
            tgt = np.stack([windows[i][1] for i in idxs], axis=0)
            batches.append((inp, tgt))
        # 24 windows / batch 4 = 6 micro-batches, accum 2 -> 3 steps
        batches = batches[:6]
        model = CausalLMNumPy(cfg, 7)
        names = model.param_names()
        opt = AdamWNumPy(model, names, 1e-3)
        setup_t0 = time.perf_counter()
        grads_acc = {}
        group_len = 2
        for bi, (inp, tgt) in enumerate(batches):
            if bi % 2 == 0:
                grads_acc = {}
                group_len = min(2, len(batches) - bi)
            logits, cache = model.forward(inp, training=True)
            loss, dlogits = cross_entropy_np(logits, tgt, F32)
            g = model.backward(cache, (dlogits * F32(1.0 / group_len)).astype(F32), trainable=None)
            for k, v in g.items():
                grads_acc[k] = grads_acc.get(k, np.zeros_like(v)) + v
            if (bi + 1) % group_len == 0 or bi == len(batches) - 1:
                clip_grad_norm(grads_acc, names, 1.0)
                opt.step(grads_acc)
                grads_acc = {}
        setup_ms = (time.perf_counter() - setup_t0) * 1000.0
        saved_weights = {k: v.copy() for k, v in model.params.items()}
        saved_dropout = model.dropout_state()
        saved_opt = opt.state_dict()
        saved_counters = list(model.dropout_counter)
        assert any(c > 0 for c in saved_counters), "dropout counters did not advance"
        assert len(saved_dropout) == 4, "expected 4 dropout sites"
        tmpdir = Path(tempfile.gettempdir()) / ("nyxo_py_m3_ckpt_%d" % os.getpid())
        tmpdir.mkdir(parents=True, exist_ok=True)
        def save():
            payload = {
                "format": "numpy_ckpt_v1",
                "params": {k: v for k, v in model.params.items()},
                "optimizer": saved_opt if False else opt.state_dict(),
                "state": {
                    "epoch": 1, "tokens_seen": 192, "samples_seen": 24,
                    "optimizer_step": opt.step_count,
                    "dropout_state": saved_dropout,
                },
            }
            np.savez(tmpdir / "checkpoint.npz", **{"p:" + k: v for k, v in payload["params"].items()},
                     **{"o:" + k: v for k, v in payload["optimizer"].items() if isinstance(v, np.ndarray) and not k.startswith("m:") and not k.startswith("v:")},
                     **{"om:" + k[2:]: v for k, v in payload["optimizer"].items() if k.startswith("m:")},
                     **{"ov:" + k[2:]: v for k, v in payload["optimizer"].items() if k.startswith("v:")})
            (tmpdir / "state.json").write_text(json.dumps({
                "epoch": 1, "tokens_seen": 192, "samples_seen": 24,
                "optimizer_step": opt.step_count, "optimizer_lr": opt.lr,
                "dropout_state": [[int(s), int(c)] for s, c in saved_dropout],
            }), encoding="utf-8")
        def load():
            state = json.loads((tmpdir / "state.json").read_text(encoding="utf-8"))
            data = np.load(tmpdir / "checkpoint.npz", allow_pickle=False)
            new_params = {}
            new_m = {}
            new_v = {}
            for key in data.files:
                if key.startswith("p:"):
                    new_params[key[2:]] = np.array(data[key], copy=True)
                elif key.startswith("om:"):
                    new_m[key[3:]] = np.array(data[key], copy=True)
                elif key.startswith("ov:"):
                    new_v[key[3:]] = np.array(data[key], copy=True)
            m2 = CausalLMNumPy(cfg, 7)
            m2.params = new_params
            restored = [(int(seed), int(counter)) for seed, counter in state["dropout_state"]]
            m2.dropout_counter = [counter for _, counter in restored]
            m2.dropout_sites = [
                (site[0], site[1], seed, counter)
                for site, (seed, counter) in zip(m2.dropout_sites, restored)
            ]
            o2 = AdamWNumPy(m2, names, state["optimizer_lr"])
            o2.step_count = int(state["optimizer_step"])
            o2.m = new_m
            o2.v = new_v
            return m2, o2, state
        warmup, iters = 1, 30
        for _ in range(warmup):
            save()
            load()
        raw = []
        for _ in range(iters):
            t0 = time.perf_counter()
            save()
            loaded, loaded_opt, loaded_state = load()
            raw.append((time.perf_counter() - t0) * 1000.0)
        loaded, loaded_opt, loaded_state = load()
        weight_diff = 0.0
        for name in names:
            a = loaded.params[name].astype(F64)
            b = model.params[name].astype(F64)
            weight_diff = max(weight_diff, float(np.max(np.abs(a - b))))
        opt_diff = 0.0
        for name in names:
            if name in opt.m:
                opt_diff = max(opt_diff, float(np.max(np.abs(loaded_opt.m[name].astype(F64) - opt.m[name].astype(F64)))))
                opt_diff = max(opt_diff, float(np.max(np.abs(loaded_opt.v[name].astype(F64) - opt.v[name].astype(F64)))))
        dropout_restored = (loaded.dropout_state() == saved_dropout)
        step_equal = loaded_opt.step_count == opt.step_count
        total_bytes = (tmpdir / "checkpoint.npz").stat().st_size + (tmpdir / "state.json").stat().st_size
        self_verified = bool(weight_diff == 0.0 and opt_diff == 0.0 and dropout_restored and step_equal
                             and loaded_opt.step_count == 3 and saved_counters and any(c > 0 for c in saved_counters))
        # cleanup temp dir
        for f in tmpdir.iterdir():
            try:
                f.unlink()
            except OSError:
                pass
        try:
            tmpdir.rmdir()
        except OSError:
            pass
        r._finish(
            "trainer.checkpoint_roundtrip.b1x8_f32", "ml_train",
            "CausalLM vocab=512 D=128 layers=2 heads=4 kv=2 FF=256 dropout=0.1, 295,552 params; save model+optimizer+state JSON then load + validate; 32 training tokens, seq=8, batch=4, 6 micro-batches / 3 optimizer steps (accum=2) in untimed setup",
            "float32 weights/optimizer moments, JSON trainer state, NumPy npz checkpoint",
            warmup, iters, raw, None, "save+load roundtrips/s",
            "NumPy manual trainer checkpoint reference: setup trains 3 optimizer steps with inverted dropout (4 sites, seeded counters); each timed rep saves weights+moments+dropout state to npz/JSON temp files and reloads, verifying exact restoration",
            fp=False,
            extras=lambda _: {
                "checkpoint_weights_max_abs_diff": float(weight_diff),
                "checkpoint_optimizer_max_abs_diff": float(opt_diff),
                "dropout_state_restored": bool(dropout_restored),
                "dropout_sites": int(len(saved_dropout)),
                "checkpoint_bytes": int(total_bytes),
                "optimizer_steps": int(opt.step_count),
                "setup_ms": round(setup_ms, 6),
                "setup_optimizer_steps": int(opt.step_count),
                "self_verified": bool(self_verified),
            },
        )
    checkpoint_row()
    rows.append(r.rows[-1])

    return rows


# ---------------------------------------------------------------------------
# Quantized model rows (domain C) - NumPy dequantize + SGEMM
# ---------------------------------------------------------------------------

def _build_quant_reference(model_dir):
    cfg, W = OG.load_model_dir(Path(model_dir))
    dtype = F32
    V = cfg["vocab_size"]
    D = cfg["hidden_size"]
    L = cfg["num_layers"]
    H = cfg["num_heads"]
    KV = cfg["num_kv_heads"]
    HD = D // H
    FF = cfg["intermediate_size"]
    eps = F32(cfg["eps"])
    half = HD // 2
    theta = float(cfg["rope_theta"])
    inv_freq = np.array([theta ** (-(2.0 * j) / HD) for j in range(half)], dtype=np.float64)
    pos = np.arange(cfg["max_seq_len"], dtype=np.float64)[:, None] * inv_freq[None, :]
    RC = np.cos(pos).astype(F32)
    RS = np.sin(pos).astype(F32)

    def gelu_as(x):
        return gelu_f32_as(x)

    def rmsnorm(x, w):
        x = x.astype(F32, copy=False)
        ms = np.mean(x * x, axis=-1, keepdims=True).astype(F32)
        return ((x / np.sqrt(ms + eps).astype(F32)).astype(F32) * w).astype(F32)

    def rope(x, n):
        c = RC[:n][None, None, :, :]
        s = RS[:n][None, None, :, :]
        c = np.concatenate([c, c], axis=-1)
        s = np.concatenate([s, s], axis=-1)
        x1 = x[..., :half]
        x2 = x[..., half:]
        rot = np.concatenate([-x2, x1], axis=-1)
        return (x * c + rot * s).astype(F32)

    def make_forward(qspec):
        weight_bytes = 524800  # token_emb + materialized tied head + norm_f (f32)
        quant = {}
        if qspec is not None:
            bits, gran, gsize = qspec
            for i in range(L):
                pre = "blocks.%d" % i
                for nm, key in [("attn.q_proj", "q_proj"), ("attn.k_proj", "k_proj"),
                                ("attn.v_proj", "v_proj"), ("attn.o_proj", "o_proj"),
                                ("mlp.fc1", "fc1"), ("mlp.fc2", "fc2")]:
                    w = W[pre + "." + nm + ".weight"].astype(F32)
                    if nm.startswith("mlp"):
                        *_, last = nm.split(".")
                    q = PB.quantize_weight(w, bits, gran, True, gsize)
                    quant[pre + "." + nm] = q
                    weight_bytes += int(q["memory_bytes"])
            weight_bytes += 2048  # RMSNorm weights in 2 blocks
        else:
            weight_bytes = 1444352

        def fwd(tokens):
            B, S = tokens.shape
            emb = W["token_emb.weight"].astype(F32)
            x = emb[tokens].astype(F32)
            rep = H // KV
            for i in range(L):
                pre = "blocks.%d" % i
                h = rmsnorm(x, W[pre + ".norm1.weight"].astype(F32))

                def proj(nm):
                    key = pre + "." + nm
                    if qspec is not None:
                        return quant[key]["dq"]
                    return W[key + ".weight"].astype(F32)

                wq = proj("attn.q_proj")
                wk = proj("attn.k_proj")
                wv = proj("attn.v_proj")
                wo = proj("attn.o_proj")
                q = (h @ wq.T).reshape(B, S, H, HD).transpose(0, 2, 1, 3)
                k = (h @ wk.T).reshape(B, S, KV, HD).transpose(0, 2, 1, 3)
                v = (h @ wv.T).reshape(B, S, KV, HD).transpose(0, 2, 1, 3)
                q = rope(q, S)
                k = rope(k, S)
                kx = np.repeat(k, rep, axis=1)
                vx = np.repeat(v, rep, axis=1)
                sc = (q @ kx.transpose(0, 1, 3, 2)).astype(F32) * F32(1.0 / math.sqrt(float(HD)))
                mask = np.triu(np.ones((S, S), dtype=bool), 1)
                sc = np.where(mask[None, None], F32(-1e9), sc).astype(F32)
                m = np.max(sc, axis=-1, keepdims=True)
                e = np.exp((sc - m).astype(F32)).astype(F32)
                p = (e / np.sum(e, axis=-1, keepdims=True)).astype(F32)
                ctx = (p @ vx).transpose(0, 2, 1, 3).reshape(B, S, D)
                attn = (ctx @ wo.T).astype(F32)
                x1 = (x + attn).astype(F32)
                h2 = rmsnorm(x1, W[pre + ".norm2.weight"].astype(F32))
                w1 = proj("mlp.fc1")
                w2 = proj("mlp.fc2")
                fc1 = (h2 @ w1.T).astype(F32)
                g = gelu_as(fc1)
                fc2 = (g @ w2.T).astype(F32)
                x = (x1 + fc2).astype(F32)
            h = rmsnorm(x, W["norm_f.weight"].astype(F32))
            return (h @ emb.T).astype(F32)

        return fwd, weight_bytes

    return cfg, W, make_forward


def run_quant_section(r, env, model_dir):
    """Emit the two quantized CausalLM forward reference rows."""
    cfg, W, make_forward = _build_quant_reference(model_dir)
    V, D, L = cfg["vocab_size"], cfg["hidden_size"], cfg["num_layers"]
    H, KV, FF = cfg["num_heads"], cfg["num_kv_heads"], cfg["intermediate_size"]
    tokens = np.array([[(t * 17 + 5) % V for t in range(32)]], dtype=np.int64)
    fwd_f32, _ = make_forward(None)
    out_f32 = fwd_f32(tokens)
    spec_dim_common = dict(vocab=V, D=D, layers=L, heads=H, kv_heads=KV, FF=FF,
                           parameters=295552, linear_parameters=229376,
                           f32_weight_bytes=1444352)
    # total parameters/linear params are model constants
    V = cfg["vocab_size"]
    shape = "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256"
    rows = []
    for name, qname, qlabel, bits, gran, gsize, bound in [
        ("model.quant.int8_per_channel.forward.b1x32", "int8_per_channel_sym",
         "int8_per_channel_sym", 8, "per_channel", None, 0.05),
        ("model.quant.int4_group32.forward.b1x32", "int4_group32_sym",
         "int4_group32_sym", 4, "group", 32, 0.5),
    ]:
        fwd, weight_bytes = make_forward((bits, gran, gsize))
        out = fwd(tokens)
        max_diff = float(np.max(np.abs(out.astype(F64) - out_f32.astype(F64))))
        self_verified = bool(np.all(np.isfinite(out)) and max_diff <= bound)
        warmup, iters = 2, 30
        raw = []
        for _ in range(warmup):
            out = fwd(tokens)
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fwd(tokens)
            raw.append((time.perf_counter() - t0) * 1000.0)
        per_iter_ms = PB.median_of(raw)
        r._finish(
            name, "model_inference", shape,
            "weight-only quantized (%s), f32 activations/KV cache, int64 tokens" % qname,
            warmup, iters, raw, out, "tokens/s (batch*seq per forward)",
            "NumPy/OpenBLAS reference for weight-only quantized CausalLM forward: 12 linear projections quantized with nyx_nn-compatible rounding/scales then dequantized to f32 and executed with SGEMMs; embeddings/tied LM head/norms remain f32; max_abs_diff vs NumPy f32 forward checked",
            fp=True, rate_scale=32.0,
            extras=lambda _, out=out, weight_bytes=weight_bytes, max_diff=max_diff,
                           bound=bound, self_verified=self_verified, qname=qname: {
                "parameters": 295552,
                "tokens_per_iter": 32,
                "forwards_per_sec": 1000.0 / (PB.median_of(raw) if raw else 1.0),
                "engine_quantization": qname,
                "weight_bytes": int(weight_bytes),
                "f32_weight_bytes": 1444352,
                "weight_compression_ratio": round(1444352.0 / float(weight_bytes), 5),
                "linear_parameters": 229376,
                "max_abs_diff_vs_f32_engine": max_diff,
                "self_check_max_abs_diff_bound": bound,
                "self_verified": bool(self_verified),
            },
        )
    return rows
