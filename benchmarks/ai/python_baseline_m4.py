#!/usr/bin/env python3
"""Protocol 4.0 Python/NumPy reference driver for the Mission 4 rows.

Independent manual NumPy float32 implementations of the integrated `nyx_nn`
layers measured in `benchmarks/ai/harness/src/m4.rs`:

* BatchNorm (native kernel row + integrated `BatchNorm1d` forward/train step)
* label-smoothed cross-entropy forward and backward
* multi-head attention and grouped-query attention forward
* pre-norm RMSNorm + causal GQA + SwiGLU transformer block forward / train step
* LoRA Linear forward (fused base + B@A adapter)

PyTorch, TensorFlow, JAX and PEFT are not installed in this offline
environment, so NumPy is the strongest executable reference available.
Every row starts from weights generated with the exact same `det_tensor`
stream as the Rust harness (bit-identical float32 arrays) and is summarised
with the same float64 fingerprint reduction (numel, first, sum, abs_sum).
Training-step rows follow the Protocol 3.0 precedent: no output fingerprint,
instead loss-first/loss-last extras plus a verified loss decrease.
"""

import argparse
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np

import python_baseline as PB

F32 = np.float32


# Row-wise decorrelated deterministic inputs, bit-identical to m4.rs::det_m4.
#
# common::det_f32 has period 2048 along its flat index; for matrices/activations
# wider structured shapes that would repeat every 8th row/token and collapse
# attention heads. Protocol 4.0 seeds each row independently with
# seed + row * 7919 (the 1000th prime); within-row values remain det_f32.
ROW_SEED_STEP = 7919


def _det_rows(seed: int, shape, scale: float, add: float) -> np.ndarray:
    shape = tuple(int(x) for x in shape)
    cols = shape[-1]
    rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    parts = []
    for r in range(rows):
        row = PB.det_f32(seed + r * ROW_SEED_STEP, cols, scale)
        if add != 0.0:
            row = (row + F32(add)).astype(F32, copy=False)
        parts.append(row)
    return np.concatenate(parts).reshape(shape).astype(F32, copy=False)


def det(seed: int, shape, scale: float) -> np.ndarray:
    return _det_rows(seed, shape, scale, 0.0)


def det_scaled(seed: int, shape, scale: float, add: float) -> np.ndarray:
    return _det_rows(seed, shape, scale, add)


# ---------------------------------------------------------------------------
# BatchNorm
# ---------------------------------------------------------------------------

BN_B, BN_C, BN_EPS, BN_MOMENTUM = 128, 64, 1e-5, 0.1


def bn_parts():
    w = det_scaled(501, (BN_C,), 0.25, 1.0)
    b = det(502, (BN_C,), 0.25)
    x = det(503, (BN_B, BN_C), 1.0)
    return w, b, x


def bn_forward_np(x, w, b, eps=BN_EPS):
    """Train-mode BatchNorm in the NYXO kernel's order: f64 stats, f32 output."""
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    b64 = b.astype(np.float64)
    mean = x64.mean(axis=0)
    var = ((x64 - mean) ** 2).mean(axis=0)
    inv = 1.0 / np.sqrt(var + eps)
    y = ((x64 - mean) * inv) * w64 + b64
    return y.astype(F32), mean, var, inv


def make_bn_step():
    """BatchNorm1d training step: forward + MSE + autograd backward + SGD."""
    w0, b0, x = bn_parts()
    target = det_scaled(504, (BN_B, BN_C), 0.5, 0.25)
    x64 = x.astype(np.float64)
    count = float(BN_B)
    lr = F32(0.01)
    state = {
        "w": w0.astype(F32, copy=True),
        "b": b0.astype(F32, copy=True),
    }
    # Batch statistics depend only on x and eps (fixed across steps).
    mean = x64.mean(axis=0)
    var = ((x64 - mean) ** 2).mean(axis=0)
    inv = 1.0 / np.sqrt(var + BN_EPS)
    xhat64 = (x64 - mean) * inv

    def step():
        w = state["w"].astype(np.float64)
        b = state["b"].astype(np.float64)
        y = (xhat64 * w + b).astype(F32)
        diff = (y - target).astype(F32)
        sq = (diff * diff).astype(F32)
        loss = F32(sq.astype(np.float64).sum() / (BN_B * BN_C))
        # dL/dy = 2*(y - target)/(N*C), computed as in reverse-mode autograd
        dy64 = (F32(2.0 / (BN_B * BN_C)) * diff).astype(np.float64)
        dw = (dy64 * xhat64).sum(axis=0)
        db = dy64.sum(axis=0)
        # dx is computed by the real kernel/autograd even though x is an input
        sum_dy = dy64.sum(axis=0)
        sum_dy_xhat = (dy64 * xhat64).sum(axis=0)
        _dx = (w / count) * inv * (count * dy64 - sum_dy - xhat64 * sum_dy_xhat)
        state["w"] = (state["w"] - lr * dw.astype(F32)).astype(F32)
        state["b"] = (state["b"] - lr * db.astype(F32)).astype(F32)
        return loss

    return step


# ---------------------------------------------------------------------------
# Label-smoothed cross-entropy
# ---------------------------------------------------------------------------

CE_N, CE_C, CE_EPS = 64, 1000, 0.1


def ce_data():
    logits = det(511, (CE_N, CE_C), 2.0)
    targets = ((np.arange(CE_N, dtype=np.int64) * 7 + 3) % CE_C).astype(np.int64)
    return logits, targets


def log_softmax_f32(logits):
    m = logits.max(axis=-1, keepdims=True)
    shifted = (logits - m).astype(F32, copy=False)
    e = np.exp(shifted).astype(F32, copy=False)
    lse = np.log(e.sum(axis=-1, keepdims=True, dtype=F32)).astype(F32, copy=False)
    return (shifted - lse).astype(F32, copy=False)


def smoothed_ce_forward(logits, targets, eps=CE_EPS):
    lp = log_softmax_f32(logits)
    rows = np.arange(CE_N)
    nll = (-lp[rows, targets]).astype(F32, copy=False)
    smooth = (-lp.mean(axis=-1, dtype=F32)).astype(F32, copy=False)
    mixed = (F32(1.0 - eps) * nll + F32(eps) * smooth).astype(F32, copy=False)
    loss = mixed.mean(dtype=F32).astype(F32, copy=False)
    return loss, lp


def smoothed_ce_backward(logits, targets, eps=CE_EPS):
    loss, lp = smoothed_ce_forward(logits, targets, eps)
    p = np.exp(lp).astype(F32, copy=False)
    onehot = np.zeros_like(p)
    onehot[np.arange(CE_N), targets] = F32(1.0)
    g = (F32(1.0 - eps) * (p - onehot) + F32(eps) * (p - F32(1.0 / CE_C))).astype(F32, copy=False)
    g = (g / F32(CE_N)).astype(F32, copy=False)
    return loss, g


# ---------------------------------------------------------------------------
# Attention (MHA / GQA) forward and backward helpers
# ---------------------------------------------------------------------------

def split_heads(y, b, t, h, hd):
    return y.reshape(b, t, h, hd).transpose(0, 2, 1, 3)


def merge_heads(z, b, t, h, hd):
    return z.transpose(0, 2, 1, 3).reshape(b, t, h * hd)


def linear_fwd(x, w):
    return (x.reshape(-1, w.shape[1]) @ w.T).reshape(x.shape[:-1] + (w.shape[0],)).astype(F32, copy=False)


def attention_fwd(x, wq, wk, wv, wo, n_heads, n_kv_heads, causal=True):
    b, t, d = x.shape
    hd = d // n_heads
    q = split_heads(linear_fwd(x, wq), b, t, n_heads, hd)
    k = split_heads(linear_fwd(x, wk), b, t, n_kv_heads, hd)
    v = split_heads(linear_fwd(x, wv), b, t, n_kv_heads, hd)
    rep = n_heads // n_kv_heads
    if rep > 1:
        k_exp = np.repeat(k, rep, axis=1)
        v_exp = np.repeat(v, rep, axis=1)
    else:
        k_exp, v_exp = k, v
    scale = F32(1.0 / math.sqrt(hd))
    scores = (q @ k_exp.transpose(0, 1, 3, 2)).astype(F32, copy=False)
    scores = (scores * scale).astype(F32, copy=False)
    if causal and t > 1:
        mask = np.triu(np.full((t, t), -1.0e9, dtype=F32), k=1)
        scores = (scores + mask).astype(F32, copy=False)
    probs = PB.softmax(scores, axis=-1).astype(F32, copy=False)
    ctx = (probs @ v_exp).astype(F32, copy=False)
    merged = merge_heads(ctx, b, t, n_heads, hd).astype(F32, copy=False)
    out = linear_fwd(merged, wo)
    cache = {
        "x": x, "q": q, "k_exp": k_exp, "v_exp": v_exp, "probs": probs,
        "merged": merged, "scale": scale, "rep": rep, "b": b, "t": t, "d": d,
        "h": n_heads, "hkv": n_kv_heads, "hd": hd,
    }
    return out, cache


def attention_bwd(cache, dout, wq, wk, wv, wo):
    b, t, d, h, hkv, hd = (cache[k] for k in ("b", "t", "d", "h", "hkv", "hd"))
    x, q, k_exp, v_exp = cache["x"], cache["q"], cache["k_exp"], cache["v_exp"]
    probs, merged, scale, rep = cache["probs"], cache["merged"], cache["scale"], cache["rep"]
    # output projection
    dwo = (dout.reshape(-1, d).T @ merged.reshape(-1, d)).astype(F32, copy=False)
    dmerged = (dout @ wo).astype(F32, copy=False)
    dctx = split_heads(dmerged, b, t, h, hd)
    # context = probs @ v
    dv_exp = (probs.transpose(0, 1, 3, 2) @ dctx).astype(F32, copy=False)
    dprobs = (dctx @ v_exp.transpose(0, 1, 3, 2)).astype(F32, copy=False)
    # softmax backward
    dot = (dprobs * probs).sum(axis=-1, keepdims=True, dtype=F32)
    dscores = (probs * (dprobs - dot)).astype(F32, copy=False)
    dscores = (dscores * scale).astype(F32, copy=False)
    dq = (dscores @ k_exp).astype(F32, copy=False)
    dk_exp = (dscores.transpose(0, 1, 3, 2) @ q).astype(F32, copy=False)
    # reduce repeated KV heads
    if rep > 1:
        dk = dk_exp.reshape(b, hkv, rep, t, hd).sum(axis=2, dtype=F32)
        dv = dv_exp.reshape(b, hkv, rep, t, hd).sum(axis=2, dtype=F32)
    else:
        dk, dv = dk_exp, dv_exp
    dq_flat = merge_heads(dq, b, t, h, hd).astype(F32, copy=False)
    dk_flat = merge_heads(dk, b, t, hkv, hd).astype(F32, copy=False)
    dv_flat = merge_heads(dv, b, t, hkv, hd).astype(F32, copy=False)
    xf = x.reshape(-1, d)
    dwq = (dq_flat.reshape(-1, h * hd).T @ xf).astype(F32, copy=False)
    dwk = (dk_flat.reshape(-1, hkv * hd).T @ xf).astype(F32, copy=False)
    dwv = (dv_flat.reshape(-1, hkv * hd).T @ xf).astype(F32, copy=False)
    dx = ((dq_flat @ wq) + (dk_flat @ wk) + (dv_flat @ wv)).astype(F32, copy=False)
    return dx, {"wq": dwq, "wk": dwk, "wv": dwv, "wo": dwo}


def attention_flops_fwd(b, t, d, h, hkv):
    hd = d / h
    kv = hkv * hd
    proj = 2.0 * b * t * d * (d + kv + kv + d)
    attn = 4.0 * b * h * t * t * hd
    return proj + attn


def mha_weights(n_heads, n_kv_heads, d=256, hd=32):
    kv = n_kv_heads * (d // n_heads)
    return (
        det(522, (d, d), 0.125),
        det(523, (kv, d), 0.125),
        det(524, (kv, d), 0.125),
        det(525, (d, d), 0.125),
    )


# ---------------------------------------------------------------------------
# Transformer block (RMSNorm + causal GQA + SwiGLU)
# ---------------------------------------------------------------------------

B_B, B_T, B_D, B_I, B_H, B_HKV = 2, 32, 128, 256, 4, 2
B_HD = B_D // B_H
B_KV = B_HKV * B_HD
B_EPS = 1e-5


def block_weights():
    return {
        "wq": det(532, (B_D, B_D), 0.1),
        "wk": det(533, (B_KV, B_D), 0.1),
        "wv": det(534, (B_KV, B_D), 0.1),
        "wo": det(535, (B_D, B_D), 0.1),
        "n1": det_scaled(536, (B_D,), 0.1, 1.0),
        "n2": det_scaled(537, (B_D,), 0.1, 1.0),
        "wg": det(538, (B_I, B_D), 0.1),
        "wu": det(539, (B_I, B_D), 0.1),
        "wd": det(540, (B_D, B_I), 0.1),
    }


def block_flops_fwd():
    b, t, d, i, h = float(B_B), float(B_T), float(B_D), float(B_I), float(B_H)
    hd = d / h
    kv = hd * B_HKV
    proj = 2.0 * b * t * d * (d + kv + kv + d)
    attn = 4.0 * b * h * t * t * hd
    mlp = 3.0 * 2.0 * b * t * d * i
    norms = 2.0 * 6.0 * b * t * d
    return proj + attn + mlp + norms


def rmsnorm_fwd(x, w, eps=B_EPS):
    ss = (x * x).sum(axis=-1, keepdims=True, dtype=F32)
    inv = (F32(1.0) / np.sqrt(ss * F32(1.0 / x.shape[-1]) + F32(eps))).astype(F32, copy=False)
    return ((x * inv) * w).astype(F32, copy=False), inv


def rmsnorm_bwd(x, w, inv, dy):
    g = (dy * w).astype(F32, copy=False)
    mean_gx = (g * x).mean(axis=-1, keepdims=True, dtype=F32)
    dx = (g * inv - x * (inv * inv * inv) * mean_gx).astype(F32, copy=False)
    axes = tuple(range(dy.ndim - 1))
    dw = (dy * x * inv).sum(axis=axes, dtype=F32).astype(F32, copy=False)
    return dx, dw


def silu_fwd(x):
    return (x / (F32(1.0) + np.exp(-x))).astype(F32, copy=False)


def silu_bwd(x, dy):
    sig = (F32(1.0) / (F32(1.0) + np.exp(-x))).astype(F32, copy=False)
    return (dy * sig * (F32(1.0) + x * (F32(1.0) - sig))).astype(F32, copy=False)


def block_fwd(x, w):
    h1, inv1 = rmsnorm_fwd(x, w["n1"])
    a, attn_cache = attention_fwd(h1, w["wq"], w["wk"], w["wv"], w["wo"], B_H, B_HKV, True)
    x1 = (x + a).astype(F32, copy=False)
    h2, inv2 = rmsnorm_fwd(x1, w["n2"])
    gpre = linear_fwd(h2, w["wg"])
    g = silu_fwd(gpre)
    u = linear_fwd(h2, w["wu"])
    h = (g * u).astype(F32, copy=False)
    m = linear_fwd(h, w["wd"])
    out = (x1 + m).astype(F32, copy=False)
    aux = {
        "x": x, "h1": h1, "inv1": inv1, "attn": attn_cache, "x1": x1,
        "h2": h2, "inv2": inv2, "gpre": gpre, "g": g, "u": u, "h": h,
    }
    return out, aux


def block_backward(aux, dout, w):
    x, h1, inv1, x1 = aux["x"], aux["h1"], aux["inv1"], aux["x1"]
    h2, inv2, gpre, g, u, h = aux["h2"], aux["inv2"], aux["gpre"], aux["g"], aux["u"], aux["h"]
    grads = {}
    # out = x1 + m
    dx1 = dout.astype(F32, copy=True)
    dm = dout
    # m = h @ wd.T
    grads["wd"] = (dm.reshape(-1, B_D).T @ h.reshape(-1, B_I)).astype(F32, copy=False)
    dh = (dm @ w["wd"]).astype(F32, copy=False)
    dg = (dh * u).astype(F32, copy=False)
    du = (dh * g).astype(F32, copy=False)
    dgpre = silu_bwd(gpre, dg)
    grads["wg"] = (dgpre.reshape(-1, B_I).T @ h2.reshape(-1, B_D)).astype(F32, copy=False)
    grads["wu"] = (du.reshape(-1, B_I).T @ h2.reshape(-1, B_D)).astype(F32, copy=False)
    dh2 = ((dgpre @ w["wg"]) + (du @ w["wu"])).astype(F32, copy=False)
    dx1_n, grads["n2"] = rmsnorm_bwd(x1, w["n2"], inv2, dh2)
    dx1 = (dx1 + dx1_n).astype(F32, copy=False)
    # x1 = x + a
    dx0 = dx1.astype(F32, copy=True)
    da = dx1
    dh1, ag = attention_bwd(aux["attn"], da, w["wq"], w["wk"], w["wv"], w["wo"])
    grads.update(ag)
    dx0_n, grads["n1"] = rmsnorm_bwd(x, w["n1"], inv1, dh1)
    dx0 = (dx0 + dx0_n).astype(F32, copy=False)
    return dx0, grads


class BlockAdamW:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.names = ["wq", "wk", "wv", "wo", "n1", "n2", "wg", "wu", "wd"]
        self.lr = F32(lr)
        self.beta1 = F32(beta1)
        self.beta2 = F32(beta2)
        self.eps = F32(eps)
        self.m = {k: np.zeros_like(params[k]) for k in self.names}
        self.v = {k: np.zeros_like(params[k]) for k in self.names}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        bc1 = F32(1.0 - float(self.beta1) ** self.t)
        bc2 = F32(1.0 - float(self.beta2) ** self.t)
        for k in self.names:
            g = grads[k]
            self.m[k] = (self.beta1 * self.m[k] + (F32(1.0) - self.beta1) * g).astype(F32, copy=False)
            self.v[k] = (self.beta2 * self.v[k] + (F32(1.0) - self.beta2) * (g * g)).astype(F32, copy=False)
            mhat = (self.m[k] / bc1).astype(F32, copy=False)
            vhat = (self.v[k] / bc2).astype(F32, copy=False)
            upd = (self.lr * mhat / (np.sqrt(vhat) + self.eps)).astype(F32, copy=False)
            params[k] = (params[k] - upd).astype(F32, copy=False)


def make_block_train_step():
    w = block_weights()
    x = det(531, (B_B, B_T, B_D), 0.5)
    opt = BlockAdamW(w)
    n_elems = B_B * B_T * B_D
    params = w  # updated in place through opt.step(params, grads)

    def step():
        out, aux = block_fwd(x, params)
        loss = float((out.astype(np.float64) ** 2).mean())
        dout = (out * F32(2.0 / n_elems)).astype(F32, copy=False)
        _dx, grads = block_backward(aux, dout, params)
        opt.step(params, grads)
        return F32(loss)

    return step, params


# ---------------------------------------------------------------------------
# LoRA Linear forward
# ---------------------------------------------------------------------------

def make_lora_forward():
    w = det(541, (512, 256), 0.08)
    a = det(542, (8, 256), 0.15)
    b = det(543, (512, 8), 0.2)
    x = det(544, (64, 256), 0.5)
    scale = F32(16.0 / 8.0)

    def run():
        delta = ((b @ a) * scale).astype(F32, copy=False)
        weff = (w + delta).astype(F32, copy=False)
        return (x @ weff.T).astype(F32, copy=False)

    return run


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def run_m4_section(r: PB.Runner):
    # 0. native BatchNorm kernel (direct nyx_tensor::nn_ops::batch_norm)
    w, b, x = bn_parts()

    def native_bn():
        y, _, _, _ = bn_forward_np(x, w, b)
        return y

    r.run(
        "m4.native.batch_norm_forward.b128x64_f32", "ml_layers",
        "batch=128, features=64, eps=1e-5, training=True (direct nyx_tensor kernel; no autograd graph, no running-stat update)",
        "float32", 3, 30, native_bn, "ops/s",
        "NumPy manual train-mode BatchNorm (f64 mean/biased variance, affine, f32 output)",
        flops=6.0 * 128.0 * 64.0, fp=True,
    )

    # 1. integrated BatchNorm1d forward (training mode)
    r.run(
        "m4.bn1d.forward_train.b128x64_f32", "ml_layers",
        "batch=128, features=64, eps=1e-5, momentum=0.1, training=True",
        "float32", 3, 30, native_bn, "ops/s",
        "NumPy manual train-mode BatchNorm matching nyx_nn::BatchNorm1d::forward output",
        flops=6.0 * 128.0 * 64.0, fp=True,
    )

    # 2. BatchNorm1d training step (forward + MSE + backward + SGD)
    step = make_bn_step()
    losses = []

    def bn_step():
        v = step()
        losses.append(float(v))
        return v

    r.run(
        "m4.bn1d.train_step.b128x64_f32", "ml_train",
        "batch=128, features=64, MSE loss, SGD(lr=0.01), 30 sequential steps",
        "float32 parameters/activations/targets", 3, 30, bn_step, "steps/s",
        "NumPy manual BatchNorm forward (training), MSE loss, explicit backward for weight/bias (batch-statistics path), SGD(lr=0.01); 3 warmup + 30 measured sequential steps",
        flops=3.0 * 6.0 * 128.0 * 64.0, fp=False,
        extras=lambda _out: {
            "parameters": 128,
            # Runner runs 3 warmup calls before the 30 measured steps; the
            # recorded losses include warmup calls, so measured starts at [3].
            "loss_first_measured": round(losses[3], 6),
            "loss_last_measured": round(losses[-1], 6),
            "loss_decreased": bool(losses[-1] < losses[3]),
        },
    )

    # 3. label-smoothed cross-entropy forward
    logits, targets = ce_data()

    def ce_fwd():
        loss, _ = smoothed_ce_forward(logits, targets)
        return loss

    r.run(
        "m4.ce.label_smoothing.forward.b64x1000_f32", "ml_loss",
        "N=64, C=1000, label_smoothing=0.1, mean reduction",
        "float32 logits, int64 targets", 3, 30, ce_fwd, "ops/s",
        "NumPy manual label-smoothed cross-entropy (stable f32 log-softmax, 0.9*NLL + 0.1*uniform, mean)",
        flops=5.0 * 64.0 * 1000.0, fp=True,
    )

    # 4. label-smoothed cross-entropy forward + backward
    def ce_bwd():
        loss, g = smoothed_ce_backward(logits, targets)
        return g

    last_loss = {}

    def ce_bwd_tracked():
        loss, g = smoothed_ce_backward(logits, targets)
        last_loss["v"] = float(loss)
        return g

    r.run(
        "m4.ce.label_smoothing.backward.b64x1000_f32", "ml_loss",
        "N=64, C=1000, label_smoothing=0.1, mean reduction, forward+backward",
        "float32 logits, int64 targets", 3, 30, ce_bwd_tracked, "ops/s",
        "NumPy manual label-smoothed cross-entropy forward + analytic logits gradient ((1-eps)*(p-onehot)+eps*(p-1/C))/N",
        flops=3.0 * 5.0 * 64.0 * 1000.0, fp=True,
        extras=lambda _out: {"loss_value": round(last_loss.get("v", 0.0), 6)},
    )

    # 5. multi-head attention forward (H=8, Hkv=8)
    x_attn = det(521, (2, 64, 256), 0.5)
    wq8, wk8, wv8, wo8 = mha_weights(8, 8)

    def mha_fwd():
        out, _ = attention_fwd(x_attn, wq8, wk8, wv8, wo8, 8, 8, True)
        return out

    r.run(
        "m4.mha.forward.b2x64x256_h8_f32", "ml_layers",
        "B=2, T=64, D=256, H=8, Hkv=8, causal, no RoPE",
        "float32", 2, 30, mha_fwd, "ops/s",
        "NumPy manual multi-head causal self-attention (Q/K/V/O projections, 1/sqrt(hd) scale, -1e9 causal mask, softmax, output projection)",
        flops=attention_flops_fwd(2, 64, 256, 8, 8), fp=True,
    )

    # 6. grouped-query attention forward (H=8, Hkv=2)
    wqg, wkg, wvg, wog = mha_weights(8, 2)

    def gqa_fwd():
        out, _ = attention_fwd(x_attn, wqg, wkg, wvg, wog, 8, 2, True)
        return out

    r.run(
        "m4.gqa.forward.b2x64x256_h8_kv2_f32", "ml_layers",
        "B=2, T=64, D=256, H=8, Hkv=2, causal, no RoPE",
        "float32", 2, 30, gqa_fwd, "ops/s",
        "NumPy manual grouped-query causal attention (8 query heads, 2 KV heads repeated 4x, causal mask, softmax)",
        flops=attention_flops_fwd(2, 64, 256, 8, 2), fp=True,
    )

    # 7. pre-norm transformer block forward
    wblk = block_weights()
    x_blk = det(531, (B_B, B_T, B_D), 0.5)

    def blk_fwd():
        out, _ = block_fwd(x_blk, wblk)
        return out

    r.run(
        "m4.block.forward.b2x32x128_h4_kv2_f32", "ml_layers",
        "B=2, T=32, D=128, FF=256, H=4, Hkv=2, RMSNorm, SwiGLU, causal, no RoPE",
        "float32", 2, 30, blk_fwd, "ops/s",
        "NumPy manual pre-norm transformer block: RMSNorm -> causal GQA -> residual -> RMSNorm -> SwiGLU MLP -> residual",
        flops=block_flops_fwd(), fp=True,
    )

    # 8. transformer block training step (forward + MSE + backward + AdamW)
    blk_step, _params = make_block_train_step()
    blk_losses = []

    def blk_train():
        v = blk_step()
        blk_losses.append(float(v))
        return v

    n_params = B_D * B_D + 2 * B_KV * B_D + B_D * B_D + 2 * B_D + 3 * B_I * B_D
    r.run(
        "m4.block.train_step.b2x32x128_h4_kv2_f32", "ml_train",
        "B=2, T=32, D=128, FF=256, H=4, Hkv=2, RMSNorm, SwiGLU, causal, mse loss, AdamW(lr=1e-3, wd=0), 30 sequential steps",
        "float32 parameters/activations", 2, 30, blk_train, "steps/s",
        "NumPy manual transformer block forward + explicit reverse-mode backward (RMSNorm, GQA, SwiGLU, residuals) + AdamW(lr=1e-3, betas 0.9/0.999, eps 1e-8, wd=0); 2 warmup + 30 measured steps",
        flops=3.0 * block_flops_fwd(), fp=False,
        extras=lambda _out: {
            "parameters": n_params,
            # Runner runs 2 warmup calls before the 30 measured steps.
            "loss_first_measured": round(blk_losses[2], 6),
            "loss_last_measured": round(blk_losses[-1], 6),
            "loss_decreased": bool(blk_losses[-1] < blk_losses[2]),
        },
    )

    # 9. LoRA Linear forward
    lora_fwd = make_lora_forward()
    r.run(
        "m4.lora.linear_forward.b64x256_to512_r8_f32", "ml_layers",
        "M=64, K=256, N=512, rank=8, alpha=16.0, bias=False",
        "float32", 3, 30, lora_fwd, "ops/s",
        "NumPy manual LoRA Linear: effective weight W + (alpha/rank)*(B@A), scale=2, then x @ W_eff.T",
        flops=2.0 * 64.0 * 256.0 * 512.0 + 2.0 * 64.0 * 256.0 * 8.0 + 2.0 * 64.0 * 8.0 * 512.0,
        fp=True,
    )


ROW_PREFIX = "m4."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/ai/results/python_m4_bench.json")
    ap.add_argument("--only", default=None,
                    help="comma list of row-name substrings (default: all 10 matched CPU rows)")
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None

    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    env = {
        "runner": "python_baseline_m4.py",
        "protocol_version": "4.0",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "blas_name": blas.get("name"),
        "blas_version": blas.get("version"),
        "blas_configuration": blas.get("openblas configuration"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "openblas_num_threads_env": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "float_precision": "float32 inputs/outputs/weights (BatchNorm statistics f64 as in NYXO kernel; fingerprints reduced in float64)",
        "reference_attribution": (
            "Independent manual NumPy manual reference implementations authored for this benchmark; "
            "NOT PyTorch/TensorFlow/JAX/PEFT (none installed offline)"
        ),
    }
    print("== Python/NumPy Protocol 4.0 baseline (Mission 4 rows) ==")
    for k in ("python_version", "numpy_version", "blas_name", "blas_version",
              "openblas_num_threads_env", "omp_num_threads_env", "logical_cpus"):
        print("  %s: %s" % (k, env.get(k)))
    print()

    r = PB.Runner()
    run_m4_section(r)
    rows = r.rows
    if only:
        rows = [row for row in rows if any(s in row["name"] for s in only)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = {
        "suite": "python_m4_baseline",
        "protocol_version": "4.0",
        "environment": env,
        "benchmarks": rows,
    }
    out_path.write_text(json.dumps(root, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nwrote %d benchmark rows to %s" % (len(rows), out_path))


if __name__ == "__main__":
    main()
