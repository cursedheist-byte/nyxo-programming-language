#!/usr/bin/env python3
"""Python/NumPy (OpenBLAS) baseline for the NYXO AI benchmark harness.

Uses the exact same deterministic inputs, weights, shapes, float32 precision
and iteration counts as `benchmarks/ai/harness` (Rust).  Every output is
summarised with the same fingerprint (numel, first, sum, abs_sum computed in
float64) so `compare_results.py` can verify numerical equivalence.

Covered rows: CPU tensor kernels, transformer block forward pass, byte-level
tokenization round trip, stdlib `json` round trip, and NumPy brute-force
vector search.  Model-level CausalLM inference is *not* measured here because
no Python deep-learning framework (PyTorch/transformers) is installed in the
offline benchmark environment; those results are NYXO-only.
"""

import argparse
import ctypes
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

F32 = np.float32

# --- shared constants with benchmarks/ai/harness/src/common.rs -------------
BLOCK_B, BLOCK_S, BLOCK_D, BLOCK_H, BLOCK_HD, BLOCK_FF = 2, 128, 256, 4, 64, 1024


def det_f32(seed: int, length: int, scale: float) -> np.ndarray:
    """Bit-identical to common.rs::det_f32."""
    i = np.arange(length, dtype=np.int64)
    base = seed * 12345 + 12345
    k = ((i * 1103515245 + base) % 2048).astype(F32)
    return ((k / F32(1024.0)) - F32(1.0)) * F32(scale)


def det_scaled_tensor(seed: int, length: int, scale: float, add: float) -> np.ndarray:
    return (det_f32(seed, length, scale) + F32(add)).astype(F32)


def det_indices(rows: int, cols: int, modulus: int) -> np.ndarray:
    r = np.arange(rows, dtype=np.int64)[:, None]
    c = np.arange(cols, dtype=np.int64)[None, :]
    return ((r * 7 + c * 13 + 3) % modulus).astype(np.int64)


def fingerprint(a: np.ndarray) -> dict:
    f = np.asarray(a).astype(np.float64).ravel()
    return {
        "numel": int(f.size),
        "first": float(f[0]) if f.size else 0.0,
        "sum": float(f.sum()),
        "abs_sum": float(np.abs(f).sum()),
    }


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def layer_norm(x, w, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + F32(eps))) * w + b


# --- shared transformer block (mirrors common.rs::block_forward) -----------
def block_weights() -> dict:
    """Build the same weights as common.rs::block_weights (seed order == Rust)."""
    return dict(
        ln1_w=det_scaled_tensor(72, BLOCK_D, 0.25, 1.0),
        ln1_b=det_f32(73, BLOCK_D, 0.1),
        wq=det_f32(74, BLOCK_D * BLOCK_D, 0.125).reshape(BLOCK_D, BLOCK_D),
        bq=det_f32(77, BLOCK_D, 0.05),
        wk=det_f32(75, BLOCK_D * BLOCK_D, 0.125).reshape(BLOCK_D, BLOCK_D),
        bk=det_f32(78, BLOCK_D, 0.05),
        wv=det_f32(76, BLOCK_D * BLOCK_D, 0.125).reshape(BLOCK_D, BLOCK_D),
        bv=det_f32(79, BLOCK_D, 0.05),
        wo=det_f32(80, BLOCK_D * BLOCK_D, 0.125).reshape(BLOCK_D, BLOCK_D),
        bo=det_f32(81, BLOCK_D, 0.05),
        ln2_w=det_scaled_tensor(82, BLOCK_D, 0.25, 1.0),
        ln2_b=det_f32(83, BLOCK_D, 0.1),
        w1=det_f32(84, BLOCK_D * BLOCK_FF, 0.125).reshape(BLOCK_D, BLOCK_FF),
        b1=det_f32(85, BLOCK_FF, 0.05),
        w2=det_f32(86, BLOCK_FF * BLOCK_D, 0.125).reshape(BLOCK_FF, BLOCK_D),
        b2=det_f32(87, BLOCK_D, 0.05),
    )


def block_forward(x, w):
    bs = BLOCK_B * BLOCK_S
    h = layer_norm(x, w["ln1_w"], w["ln1_b"], 1e-5)
    flat = h.reshape(bs, BLOCK_D)
    q = (flat @ w["wq"] + w["bq"]).reshape(BLOCK_B, BLOCK_S, BLOCK_H, BLOCK_HD).transpose(0, 2, 1, 3)
    k = (flat @ w["wk"] + w["bk"]).reshape(BLOCK_B, BLOCK_S, BLOCK_H, BLOCK_HD).transpose(0, 2, 1, 3)
    v = (flat @ w["wv"] + w["bv"]).reshape(BLOCK_B, BLOCK_S, BLOCK_H, BLOCK_HD).transpose(0, 2, 1, 3)
    kt = k.transpose(0, 1, 3, 2)
    scores = (q @ kt) * F32(0.125)
    probs = softmax(scores, axis=-1)
    ctx = (probs @ v).transpose(0, 2, 1, 3).reshape(bs, BLOCK_D)
    attn = (ctx @ w["wo"] + w["bo"]).reshape(BLOCK_B, BLOCK_S, BLOCK_D)
    x1 = x + attn
    h2 = layer_norm(x1, w["ln2_w"], w["ln2_b"], 1e-5)
    flat2 = h2.reshape(bs, BLOCK_D)
    ff1 = flat2 @ w["w1"] + w["b1"]
    act = np.maximum(ff1, F32(0.0))
    ff2 = (act @ w["w2"] + w["b2"]).reshape(BLOCK_B, BLOCK_S, BLOCK_D)
    return x1 + ff2


# --- P4 quantization mirror (nyx_nn::quant) --------------------------------

def round_half_away_f32(x) -> np.ndarray:
    """f32 round-to-nearest with ties away from zero (matches Rust f32::round).

    The rounding decision is made on the exact f64 value of each f32 input so
    no intermediate f32 add can flip a tie (e.g. 0.49999997 + 0.5).
    """
    xd = np.asarray(x, dtype=F32).astype(np.float64)
    r = np.floor(np.abs(xd) + 0.5)
    return np.copysign(r, xd).astype(F32)


def quantize_weight(w: np.ndarray, bits: int, granularity: str, symmetric: bool,
                    group_size=None) -> dict:
    """Mirror of nyx_nn::quant::QuantizedTensor::quantize for a 2-D f32 weight.

    All arithmetic is float32 in the same operation order as the Rust code and
    rounding is half-away-from-zero.  Returns the dequantized f32 weight plus
    the packed-size accounting (values + f32 scales + f32 zero points).
    """
    w = np.ascontiguousarray(w, dtype=F32)
    if w.ndim != 2:
        raise ValueError("expected a 2-D weight")
    rows, cols = w.shape
    qmin, qmax = (-128, 127) if bits == 8 else (-8, 7)
    if granularity == "per_tensor":
        groups_per_row = 1
        gsize = rows * cols
        groups = w.reshape(1, gsize)
        label_gran = "per_tensor"
    elif granularity == "per_channel":
        groups_per_row = 1
        gsize = cols
        groups = w.reshape(rows, cols)
        label_gran = "per_channel"
    else:
        if group_size is None or cols % group_size != 0:
            raise ValueError("group size must divide the last dimension")
        groups_per_row = cols // group_size
        gsize = group_size
        groups = w.reshape(rows * groups_per_row, gsize)
        label_gran = "group%d" % group_size
    ng = groups.shape[0]
    lo = groups.min(axis=1)
    hi = groups.max(axis=1)
    max_abs = np.abs(groups).max(axis=1)
    if symmetric:
        scales = (max_abs / F32(qmax)).astype(F32)
        scales = np.where(scales > 0, scales, F32(1.0)).astype(F32)
        zps = None
    else:
        const = hi == lo
        raw_scale = ((hi - lo) / F32(qmax - qmin)).astype(F32)
        safe_scale = np.where(raw_scale > 0, raw_scale, F32(1.0)).astype(F32)
        qc = round_half_away_f32(np.clip(lo, F32(qmin), F32(qmax)))
        zp_const = (qc - lo).astype(F32)
        zp_aff = round_half_away_f32(F32(qmin) - lo / safe_scale)
        zp_aff = np.clip(zp_aff, F32(qmin), F32(qmax)).astype(F32)
        scales = np.where(const, F32(1.0), safe_scale).astype(F32)
        zps = np.where(const, zp_const, zp_aff).astype(F32)
    if granularity == "per_tensor":
        sg = scales.reshape(1, 1)
        zpg = None if symmetric else zps.reshape(1, 1)
    else:
        sg = np.repeat(scales.reshape(rows, groups_per_row), gsize, axis=1)
        zpg = None if symmetric else np.repeat(zps.reshape(rows, groups_per_row), gsize, axis=1)
    if symmetric:
        qf = round_half_away_f32(w / sg)
    else:
        qf = round_half_away_f32(w / sg + zpg)
    q = np.clip(qf, F32(qmin), F32(qmax)).astype(np.int32)
    numel = rows * cols
    if symmetric:
        dq = (q.astype(F32) * sg).astype(F32)
    else:
        dq = ((q.astype(F32) - zpg) * sg).astype(F32)
    q_bytes = numel if bits == 8 else (numel + 1) // 2
    memory_bytes = q_bytes + ng * 4 + (0 if symmetric else ng * 4)
    label = "%s_%s_%s" % ("int8" if bits == 8 else "int4", label_gran,
                          "sym" if symmetric else "affine")
    return {
        "dq": dq,
        "memory_bytes": int(memory_bytes),
        "original_f32_bytes": int(numel * 4),
        "compression_ratio": float(numel * 4) / float(max(memory_bytes, 1)),
        "label": label,
    }


def quantized_matmul_ref(x, qw, bias):
    """Independent reference for the quantized matmul row: dequantized f32
    weight (same rounding rules as nyx_nn::quant) times OpenBLAS SGEMM + bias."""
    y = (x.astype(F32) @ qw["dq"].T).astype(F32)
    return (y + bias.astype(F32)).astype(F32)


# --- P4 attention reference mirror (nyx_nn::attention::reference_attention) --

def gqa_causal_reference(q, k, v, start_pos=0):
    """Materialised causal grouped-query attention in float32.

    q [B, Hq, Tq, D], k/v [B, Hkv, S, D]; query head h reads KV head
    h // (Hq / Hkv).  Scores/paddings are materialised (the naive reference,
    not an online-softmax kernel).
    """
    b, hq, tq, d = q.shape
    bk, hkv, s, dk = k.shape
    if bk != b or dk != d or hq % hkv != 0 or start_pos + tq > s:
        raise ValueError("invalid attention shapes")
    group = hq // hkv
    scale = F32(1.0 / math.sqrt(float(d)))
    k_exp = np.repeat(k, group, axis=1)
    v_exp = np.repeat(v, group, axis=1)
    scores = (q.astype(F32) @ k_exp.transpose(0, 1, 3, 2).astype(F32)).astype(F32) * scale
    qi = np.arange(tq)[:, None] + start_pos
    kj = np.arange(s)[None, :]
    masked = kj > qi
    scores = np.where(masked[None, None, :, :], F32(-1e9), scores).astype(F32)
    probs = softmax(scores, axis=-1)
    return (probs @ v_exp.astype(F32)).astype(F32)


def build_json_doc(records: int) -> list:
    tags = ["alpha", "beta", "gamma", "delta"]
    items = []
    for i in range(records):
        items.append(
            {
                "id": i,
                "name": "record-%05d" % i,
                "active": i % 3 != 0,
                "score": i * 0.25 - 10.0,
                "tags": [tags[(i + t) % len(tags)] for t in range(4)],
                "meta": {"group": i % 16, "shard": i % 7, "ok": i % 2 == 0},
            }
        )
    return items


def median_of(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _binom_lower_quantile(n):
    """max k such that P(Bin(n, 0.5) <= k) <= 0.025 (exact integer arithmetic)."""
    if n > 1024:
        return None
    limit = 0.025 * (1 << n)
    cdf = 0
    best = 0
    for k in range(0, n // 2):
        cdf += math.comb(n, k)
        if cdf <= limit:
            best = k
        else:
            break
    return best


def describe_samples(samples):
    s = sorted(samples)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / (n - 1) if n > 1 else 0.0
    k = _binom_lower_quantile(n)
    if k is not None and n >= 2 and k < n // 2:
        lo, hi = k, n - 1 - k
        method = "order_statistic_binomial_exact_95pct"
    else:
        k = max(0, int(math.floor(n / 2.0 - 0.98 * math.sqrt(n))))
        k = min(k, n // 2 - 1)
        lo, hi = k, n - 1 - k
        method = "order_statistic_normal_approx_95pct"
    return {
        "n": n,
        "median_ms": round(median_of(s), 6),
        "mean_ms": round(mean, 6),
        "std_ms": round(math.sqrt(var), 6),
        "min_ms": round(s[0], 6),
        "max_ms": round(s[-1], 6),
        "ci95_low_ms": round(s[lo], 6),
        "ci95_high_ms": round(s[hi], 6),
        "ci95_method": method,
        "raw_available": True,
    }


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory():
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        pmc = _ProcessMemoryCounters()
        pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
        ok = k32.K32GetProcessMemoryInfo(
            ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.byref(pmc), pmc.cb
        )
        if ok:
            return {
                "working_set_bytes": int(pmc.WorkingSetSize),
                "peak_working_set_bytes": int(pmc.PeakWorkingSetSize),
            }
    except Exception:
        return None
    return None


class Runner:
    def __init__(self):
        self.rows = []

    def _finish(self, name, category, shape, dtype, warmup, iters, raw_ms, out,
                rate_unit, notes, flops=None, fp=True, extras=None, rate_scale=1.0):
        total_ms = sum(raw_ms)
        per_iter_ms = median_of(raw_ms)
        if callable(extras):
            extras = extras(out)
        byte_field = None
        if extras:
            for key in ("bytes_per_iter", "bytes"):
                if key in extras:
                    byte_field = extras[key]
                    break
        if rate_unit.startswith("MB/s") and byte_field is not None:
            rate = byte_field / (per_iter_ms / 1000.0) / 1e6
        else:
            rate = rate_scale * 1000.0 / per_iter_ms
        row = {
            "name": name,
            "id": name,
            "category": category,
            "shape": shape,
            "dtype": dtype,
            "warmup": warmup,
            "iters": iters,
            "total_ms": round(total_ms, 6),
            "per_iter_ms": round(per_iter_ms, 6),
            "rate": round(rate, 6),
            "rate_unit": rate_unit,
            "raw_timings_ms": [round(x, 6) for x in raw_ms],
            "statistics": describe_samples(raw_ms),
            "notes": notes,
        }
        if flops is not None:
            row["flops_per_iter"] = flops
            row["gflops"] = flops / (per_iter_ms / 1000.0) / 1e9
        if fp and out is not None:
            row["fingerprint"] = fingerprint(out) if not callable(fp) else fp(out)
        if extras:
            row["extras"] = extras
        mem = process_memory()
        if mem is not None:
            row["process_memory"] = mem
        self.rows.append(row)
        print("%-44s %9.3f ms  %12.2f %s" % (name, per_iter_ms, row["rate"], rate_unit), flush=True)
        return out

    def run(self, name, category, shape, dtype, warmup, iters, fn, rate_unit,
            notes, flops=None, fp=True, extras=None, rate_scale=1.0):
        """Run `warmup` untimed iterations, then `iters` individually timed reps.

        `per_iter_ms` is the median of the per-rep samples; the full raw
        timing list and a distribution-free 95% CI for the median are emitted
        with the same schema as the Rust harness (`harness/src/common.rs`).
        `rate = rate_scale * 1000 / per_iter_ms` unless the row is byte-based
        (MB/s rows derive rate from `bytes_per_iter`/`bytes` in extras).
        """
        out = None
        for _ in range(warmup):
            out = fn()
        raw_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn()
            raw_ms.append((time.perf_counter() - t0) * 1000.0)
        return self._finish(name, category, shape, dtype, warmup, iters, raw_ms, out,
                            rate_unit, notes, flops, fp, extras, rate_scale)

    def run_measured(self, name, category, shape, dtype, warmup, iters, fn, rate_unit,
                     notes, flops=None, fp=True, extras=None, rate_scale=1.0):
        """Like `run`, but `fn()` returns `(elapsed_ms, out)` and the caller
        times only the measured region inside each rep (e.g. decode loop after
        an untimed prefill), matching the Rust harness rows."""
        out = None
        for _ in range(warmup):
            _, out = fn()
        raw_ms = []
        for _ in range(iters):
            ms, out = fn()
            raw_ms.append(float(ms))
        return self._finish(name, category, shape, dtype, warmup, iters, raw_ms, out,
                            rate_unit, notes, flops, fp, extras, rate_scale)


def run_models_section(r, env, model_dir):
    """ONNX Runtime reference rows for the CausalLM benchmark model.

    The ONNX graph is encoded by `benchmarks/ai/onnx_graph.py` from the exact
    Safetensors checkpoint exported by `nyx_ai_bench --export-model` (same
    weights, shapes, token ids and control flow as the NYXO model rows).
    """
    import hashlib
    import onnxruntime as ort

    from onnx_graph import OnnxCausalLM, prompt_byte_ids

    _load_t0 = time.perf_counter()
    model = OnnxCausalLM(model_dir)
    load_cold_ms = (time.perf_counter() - _load_t0) * 1000.0
    load_warm = []
    for _ in range(5):
        _load_t0 = time.perf_counter()
        _extra_model = OnnxCausalLM(model_dir)
        load_warm.append((time.perf_counter() - _load_t0) * 1000.0)
        del _extra_model
    load_extras = {
        "model_load_cold_ms": round(load_cold_ms, 6),
        "model_load_warm_median_ms": round(median_of(load_warm), 6),
        "model_load_warm_samples_ms": [round(x, 6) for x in load_warm],
    }
    env["onnxruntime_reference_provider"] = "CPUExecutionProvider"
    env["onnxruntime_session_providers"] = list(model.providers)
    env["onnxruntime_model_sha256"] = hashlib.sha256(model.model_bytes).hexdigest()
    env["onnxruntime_model_bytes"] = len(model.model_bytes)
    env["onnxruntime_graph"] = (
        "ONNX IR 7, opset 17; hand-encoded protobuf in benchmarks/ai/onnx_graph.py "
        "(PyTorch/transformers/onnx Python packages not installed offline)"
    )
    env["onnxruntime_model_source"] = (
        "benchmarks/ai/results/model_export (config.json + model.safetensors, 17 tensors, "
        "exported by nyx_ai_bench --export-model from nyx_nn::transformer::CausalLM::new(cfg, 7))"
    )
    env["onnxruntime_session_threads"] = (
        "intra_op_num_threads=0, inter_op_num_threads=0 (ONNX Runtime defaults)"
    )
    print("== ONNX Runtime model reference ==")
    print("  onnxruntime %s providers=%s model_bytes=%d sha256=%s"
          % (ort.__version__, model.providers, len(model.model_bytes),
             env["onnxruntime_model_sha256"][:16]), flush=True)

    V = int(model.vocab)
    params = 295552
    ort_note = ("ONNX Runtime %s CPUExecutionProvider on the hand-encoded ONNX graph of the "
                "exported Safetensors checkpoint" % ort.__version__)
    dtype_logits = "float32 weights/activations, int64 tokens"

    def token_batch(batch, seq):
        return np.array([[(bi * 131 + t * 17 + 5) % V for t in range(seq)] for bi in range(batch)],
                        dtype=np.int64)

    shape_b1x32 = "B=1, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256"
    inp_b1x32 = token_batch(1, 32)
    inp_b4x32 = token_batch(4, 32)

    def model_extras(tokens_per_iter, input_bytes, extra=None):
        out = {"parameters": params, "tokens_per_iter": tokens_per_iter,
               "input_bytes": input_bytes}
        if extra:
            out.update(extra)
        return out

    # 1-2. Full forward B=1x32 and B=4x32.
    r.run("model.forward.b1x32_f32", "model_inference", shape_b1x32, dtype_logits,
          2, 30, lambda: model.forward(inp_b1x32),
          "tokens/s (batch*seq per forward)",
          ort_note + "; full forward -> logits [1,32,512]; includes supplementary model_load_* extras measured once at section start",
          rate_scale=32.0, extras=model_extras(32, 256, load_extras))
    r.run("model.forward.b4x32_f32", "model_inference",
          "B=4, S=32, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256",
          dtype_logits, 2, 30, lambda: model.forward(inp_b4x32),
          "tokens/s (batch*seq per forward)",
          ort_note + "; batched forward -> logits [4,32,512]",
          rate_scale=128.0, extras=model_extras(128, 1024))

    # 3. KV-cache decode: untimed 4-token prefill, timed 24 single-token steps.
    prefill4 = np.array([[1, 7, 42, 100]], dtype=np.int64)

    def kv_decode_once():
        _logits, past, _ = model.run(prefill4, None, 0)
        plen = 4
        last = None
        t0 = time.perf_counter()
        for i in range(24):
            tok = (i * 19 + 3) % V
            last, past, _ = model.decode_last(tok, past, plen)
            plen += 1
        ms = (time.perf_counter() - t0) * 1000.0
        return ms, last

    r.run_measured("model.kv_cache_decode.24steps_f32", "model_inference",
                   "B=1, 4-token prefill + 24 single-token steps, D=128, layers=2",
                   "float32 KV cache / logits, int64 token", 2, 30, kv_decode_once,
                   "tokens/s (decode steps)",
                   ort_note + "; prefill is re-run untimed before each measured 24-step decode loop",
                   rate_scale=24.0,
                   extras={"steps_per_iter": 24, "kv_cache_bytes_final": 2 * 2 * 28 * 2 * 32 * 4})

    # 4. End-to-end greedy generation.
    prompt_ids = prompt_byte_ids("the quick brown fox")

    def generate_once():
        t0 = time.perf_counter()
        toks, finish = model.generate_greedy(prompt_ids, 24)
        ms = (time.perf_counter() - t0) * 1000.0
        return ms, (toks, finish)

    def gen_extras(out):
        toks, finish = out
        return {"parameters": params, "generated_tokens_avg": float(len(toks)),
                "finish_reason": finish,
                "generated_token_ids": [int(t) for t in toks],
                "prompt_tokens": len(prompt_ids)}

    r.run_measured("model.generate.greedy_24tok_f32", "model_inference",
                   "prompt='the quick brown fox' (19 bytes), max_new_tokens=24, D=128, layers=2",
                   "float32 weights/KV cache, byte-level tokenizer", 1, 30, generate_once,
                   "tokens/s (end-to-end incl. prompt)",
                   ort_note + "; greedy decoding (temperature=0), prefill + cached decode steps",
                   fp=False, rate_scale=24.0, extras=gen_extras)

    # 5. Prefill latency for T=8/32/64.
    for seq in (8, 32, 64):
        ids = token_batch(1, seq)

        def prefill_extras(out, seq=seq):
            return {"parameters": params, "prompt_tokens": seq,
                    "logits_numel": int(out.size), "input_bytes": seq * 8}

        r.run("model.prefill.t%d_f32" % seq, "model_inference",
              "B=1, prompt T=%d tokens, vocab=512, D=128, layers=2, heads=4, kv_heads=2, FF=256" % seq,
              dtype_logits, 2, 30, lambda ids=ids: model.forward(ids),
              "tokens/s (prefill)",
              ort_note + "; prompt processing -> logits [1,%d,512]" % seq,
              rate_scale=float(seq), extras=prefill_extras)

    # 6. Single cached decode step at context 8/32/60.
    for ctx in (8, 32, 60):
        prefill_ids = np.array([[(i * 17 + 3) % V for i in range(ctx)]], dtype=np.int64)

        def decode_once(prefill_ids=prefill_ids, ctx=ctx):
            _logits, past, _ = model.run(prefill_ids, None, 0)
            t0 = time.perf_counter()
            out, _past2, _ = model.decode_last(7, past, ctx)
            ms = (time.perf_counter() - t0) * 1000.0
            return ms, out

        r.run_measured("model.decode_step.ctx%d_f32" % ctx, "model_inference",
                       "B=1, cached context %d tokens + 1 decode step, D=128, layers=2, kv_heads=2" % ctx,
                       "float32 KV cache/logits, int64 token", 2, 30, decode_once,
                       "decode steps/s",
                       ort_note + "; one cached decode step after an untimed prefill of %d tokens; logits [1,1,512]" % ctx,
                       extras={"context_tokens": ctx,
                               "kv_cache_bytes_final": 2 * 2 * (ctx + 1) * 2 * 32 * 4})

    # 7-9. Inference-engine rows: same numerical reference as the module rows.
    r.run("model.engine.forward.b1x32_f32", "model_inference", shape_b1x32,
          "float32 weights/activations (plain tensors, no autograd tape), int64 tokens",
          2, 30, lambda: model.forward(inp_b1x32), "tokens/s (batch*seq per forward)",
          ort_note + "; reference for the plain-tensor NYXO inference engine forward",
          rate_scale=32.0,
          extras={"parameters": params, "tokens_per_iter": 32, "input_bytes": 256,
                  "engine_quantization": "none_f32"})

    ctx32 = 32
    prefill32 = np.array([[(i * 17 + 3) % V for i in range(ctx32)]], dtype=np.int64)

    def engine_decode_once():
        _logits, past, _ = model.run(prefill32, None, 0)
        t0 = time.perf_counter()
        out, _past2, _ = model.decode_last(7, past, ctx32)
        ms = (time.perf_counter() - t0) * 1000.0
        return ms, out

    r.run_measured("model.engine.decode_step.ctx32_f32", "model_inference",
                   "B=1, cached context 32 tokens + 1 decode step, D=128, layers=2, kv_heads=2",
                   "float32 KV cache/logits, plain-tensor inference engine", 2, 30,
                   engine_decode_once, "decode steps/s",
                   ort_note + "; reference for the plain-tensor inference engine decode step",
                   extras={"context_tokens": 32, "kv_cache_bytes_final": 2 * 2 * 33 * 2 * 32 * 4,
                           "engine_quantization": "none_f32"})

    def engine_gen_extras(out):
        ex = gen_extras(out)
        ex["engine_quantization"] = "none_f32"
        return ex

    r.run_measured("model.engine.generate.greedy_24tok_f32", "model_inference",
                   "prompt='the quick brown fox' (19 bytes), max_new_tokens=24, D=128, layers=2",
                   "float32 weights/KV cache, plain-tensor inference engine", 1, 30, generate_once,
                   "tokens/s (end-to-end incl. prompt)",
                   ort_note + "; reference for the plain-tensor inference engine greedy generation",
                   fp=False, rate_scale=24.0, extras=engine_gen_extras)


# --- Data engineering section helpers (shared with harness/src/data.rs) -----

DATA_CSV_ROWS = 200000
DATA_JOIN_ROWS = 20000
DATA_CSV_HEADER = "id,cat,region,amount,qty,active,note"
DATA_REGIONS = ("north", "south", "east", "west")


def build_data_csv() -> str:
    """Byte-identical to harness/src/data.rs build_csv()."""
    out = [DATA_CSV_HEADER]
    for i in range(DATA_CSV_ROWS):
        k = (i * 7919) % 100000
        out.append("%d,cat_%d,%s,%d.%02d,%d,%s,item-%d" % (
            i, i % 8, DATA_REGIONS[(i * 7) % 4], k // 100, k % 100,
            (i * 13) % 50 + 1, "true" if i % 3 != 0 else "false", i % 97))
    return "\n".join(out) + "\n"


def fnv1a64_hex(text: str) -> str:
    h = 0xcbf29ce484222325
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def schema_of_df(df) -> str:
    """Column type list ('int,str,...') derived from the DataFrame dtypes."""
    import pandas as pd
    parts = []
    for c in range(df.shape[1]):
        dt = df.dtypes.iloc[c]
        if pd.api.types.is_bool_dtype(dt):
            parts.append("bool")
        elif pd.api.types.is_integer_dtype(dt):
            parts.append("int")
        elif pd.api.types.is_float_dtype(dt):
            parts.append("float")
        else:
            parts.append("str")
    return ",".join(parts)


def _cell_contrib(v) -> float:
    import pandas as pd
    if v is None:
        return 0.0
    if isinstance(v, (bool, np.bool_)):
        return 1.0 if bool(v) else 0.0
    if isinstance(v, (int, float, np.integer, np.floating)):
        fv = float(v)
        return 0.0 if math.isnan(fv) else fv
    try:
        if pd.isna(v):
            return 0.0
    except (TypeError, ValueError):
        pass
    return float(sum(str(v).encode("utf-8")))


def table_fingerprint(df) -> dict:
    """Order-insensitive table fingerprint matching harness/src/data.rs:
    per-cell contribution (null=0, int/float=numeric value, bool=1/0, string=sum
    of UTF-8 bytes), numel = rows * cols, first = row 0 col 0 contribution."""
    import pandas as pd
    rows, cols = int(df.shape[0]), int(df.shape[1])
    if rows == 0 or cols == 0:
        return {"numel": rows * cols, "first": 0.0, "sum": 0.0, "abs_sum": 0.0}
    first = _cell_contrib(df.iat[0, 0])
    total = 0.0
    abs_total = 0.0
    for c in range(cols):
        dt = df.dtypes.iloc[c]
        col = df.iloc[:, c]
        if (pd.api.types.is_bool_dtype(dt) or pd.api.types.is_integer_dtype(dt)
                or pd.api.types.is_float_dtype(dt)):
            vals = col.to_numpy(dtype=np.float64, na_value=0.0)
            vals = np.where(np.isnan(vals), 0.0, vals)
            total += float(vals.sum())
            abs_total += float(np.abs(vals).sum())
        else:
            text = "".join("" if v is None else str(v) for v in col.tolist())
            b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.float64)
            if b.size:
                total += float(b.sum())
                abs_total += float(b.sum())
    return {"numel": rows * cols, "first": first, "sum": total, "abs_sum": abs_total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/ai/results/python_numpy_bench.json")
    ap.add_argument("--only", default=None,
                    help="comma list: numeric,quant,attention,tokenizer,json,vector,models,media,data")
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "results" / "model_export"))
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    want = lambda s: only is None or s in only

    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    env = {
        "runner": "python_baseline.py",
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
        "float_precision": "float32 inputs/outputs (fingerprints summed in float64)",
    }
    try:
        import onnxruntime as _ort
        env["onnxruntime_version"] = _ort.__version__
        env["onnxruntime_providers_available"] = _ort.get_available_providers()
    except Exception as exc:  # pragma: no cover - optional reference runtime
        env["onnxruntime_version"] = None
        env["onnxruntime_import_error"] = str(exc)
    print("== Python/NumPy baseline ==")
    for k in ("python_version", "numpy_version", "blas_name", "blas_version",
              "blas_configuration", "openblas_num_threads_env", "logical_cpus"):
        print("  %s: %s" % (k, env[k]))
    print()
    r = Runner()

    if want("numeric"):
        # 1. matmul 512x512 f32
        n = 512
        a = det_f32(1, n * n, 0.5).reshape(n, n)
        b = det_f32(2, n * n, 0.5).reshape(n, n)
        r.run("tensor.matmul.512x512_f32", "tensor_cpu", "512x512 @ 512x512", "float32",
              2, 30, lambda: a @ b, "ops/s",
              "NumPy float32 @ (OpenBLAS SGEMM); 2*N^3 FLOPs", flops=2.0 * n ** 3)

        # 2. batched matmul [8,128,128]
        batch, m = 8, 128
        a = det_f32(11, batch * m * m, 0.5).reshape(batch, m, m)
        b = det_f32(12, batch * m * m, 0.5).reshape(batch, m, m)
        r.run("tensor.bmm.8x128x128_f32", "tensor_cpu", "batch=8, 128x128 @ 128x128",
              "float32", 3, 30, lambda: np.matmul(a, b), "ops/s",
              "NumPy batched float32 matmul (looped SGEMM)", flops=batch * 2.0 * m ** 3)

        # 3. softmax [256,1024] axis=-1
        x = det_f32(21, 256 * 1024, 4.0).reshape(256, 1024)
        r.run("tensor.softmax.256x1024_f32", "tensor_cpu",
              "256 rows x 1024 cols, axis=-1", "float32", 5, 30,
              lambda: softmax(x, axis=-1), "ops/s",
              "NumPy max-subtracted float32 softmax")

        # 4. layer_norm [256,512] affine eps=1e-5
        x = det_f32(31, 256 * 512, 1.5).reshape(256, 512)
        w = det_scaled_tensor(32, 512, 0.5, 1.0)
        bias = det_f32(33, 512, 0.25)
        r.run("tensor.layernorm.256x512_f32", "tensor_cpu",
              "256 rows x 512 cols, normalized_shape=[512]", "float32", 5, 30,
              lambda: layer_norm(x, w, bias, 1e-5), "ops/s",
              "NumPy float32 layer norm with affine weight/bias, eps=1e-5")

        # 5. embedding table [8192,256] indices [128,64]
        table = det_f32(41, 8192 * 256, 1.0).reshape(8192, 256)
        idx = det_indices(128, 64, 8192)
        r.run("tensor.embedding.8192x256_idx128x64_f32", "tensor_cpu",
              "table 8192x256, indices 128x64", "float32", 3, 30,
              lambda: table[idx], "ops/s",
              "NumPy fancy-index gather into contiguous output")

        # 6. attention core [4,4,128,64]
        B, H, S, D = 4, 4, 128, 64
        q = det_f32(51, B * H * S * D, 0.5).reshape(B, H, S, D)
        k = det_f32(52, B * H * S * D, 0.5).reshape(B, H, S, D)
        v = det_f32(53, B * H * S * D, 0.5).reshape(B, H, S, D)

        def attention():
            kt = k.transpose(0, 1, 3, 2)
            scores = (q @ kt) * F32(0.125)
            return softmax(scores, axis=-1) @ v

        r.run("tensor.attention.4x4x128x64_f32", "tensor_cpu", "B=4, H=4, S=128, D=64",
              "float32", 2, 30, attention, "ops/s",
              "NumPy batched Q@K^T*0.125, softmax(-1), P@V",
              flops=2.0 * 2.0 * B * H * S * S * D)

        # 7. MLP 128x512 -> 2048 -> 512 ReLU
        batch = 128
        x = det_f32(61, batch * 512, 0.5).reshape(batch, 512)
        w1 = det_f32(62, 512 * 2048, 0.25).reshape(512, 2048)
        b1 = det_f32(63, 2048, 0.1)
        w2 = det_f32(64, 2048 * 512, 0.25).reshape(2048, 512)
        b2 = det_f32(65, 512, 0.1)

        def mlp():
            h = x @ w1 + b1
            act = np.maximum(h, F32(0.0))
            return act @ w2 + b2

        r.run("tensor.mlp.128x512_2048_relu_f32", "tensor_cpu",
              "batch=128, 512->2048->512", "float32", 2, 30, mlp, "ops/s",
              "NumPy two SGEMMs + bias + ReLU + bias; matmul FLOPs only",
              flops=2.0 * 2.0 * batch * 512 * 2048)

        # 8. full pre-norm transformer block B=2,S=128,D=256,H=4,FF=1024
        x = det_f32(71, BLOCK_B * BLOCK_S * BLOCK_D, 0.5).reshape(BLOCK_B, BLOCK_S, BLOCK_D)
        w = block_weights()
        bs = float(BLOCK_B * BLOCK_S)
        d, ff = float(BLOCK_D), float(BLOCK_FF)
        flops = (4.0 * 2.0 * bs * d * d + 2.0 * 2.0 * BLOCK_B * BLOCK_H * BLOCK_S * BLOCK_S * BLOCK_HD
                 + 2.0 * 2.0 * bs * d * ff)
        r.run("tensor.transformer_block.2x128x256_f32", "tensor_cpu",
              "B=2, S=128, D=256, H=4, Dh=64, FF=1024", "float32", 2, 30,
              lambda: block_forward(x, w), "ops/s",
              "NumPy pre-norm transformer block: LN, QKV, attention, O proj, residual, LN, ReLU MLP, residual",
              flops=flops)

    if want("quant"):
        m, k, n = 256, 512, 256
        xq = det_f32(101, m * k, 0.5).reshape(m, k)
        wq = det_f32(102, n * k, 0.25).reshape(n, k)
        bq = det_f32(103, n, 0.1)
        for name, bits, gran, sym, gsize in [
            ("quant.matmul.int8_per_channel.256x512x256", 8, "per_channel", True, None),
            ("quant.matmul.int8_affine_per_tensor.256x512x256", 8, "per_tensor", False, None),
            ("quant.matmul.int4_group32.256x512x256", 4, "group", True, 32),
        ]:
            qw = quantize_weight(wq, bits, gran, sym, gsize)
            out = quantized_matmul_ref(xq, qw, bq)
            r.run(name, "quantized_kernel",
                  "x[256,512] f32 @ quantized W[256,512]^T + bias[256] -> [256,256]",
                  "float32 activations, weight-only quantized (%s)" % qw["label"],
                  2, 30, lambda qw=qw: quantized_matmul_ref(xq, qw, bq), "ops/s",
                  "NumPy mirror of nyx_nn::quant quantize+dequantize (f32 arithmetic, half-away-from-zero rounding) "
                  "then OpenBLAS SGEMM on the dequantized weight + bias; quantization happens once before timing",
                  flops=2.0 * m * k * n,
                  extras={"quantization": qw["label"],
                          "weight_bytes_quantized": qw["memory_bytes"],
                          "weight_bytes_f32": qw["original_f32_bytes"],
                          "weight_compression_ratio": round(qw["compression_ratio"], 6),
                          "working_set_bytes_estimate": int(
                              xq.nbytes + wq.nbytes + qw["memory_bytes"] + xq.shape[0] * wq.shape[0] * 4 + bq.nbytes)})
            print("   quant ref fingerprint:", fingerprint(out), flush=True)

    if want("attention"):
        b, hq, hkv, s, d = 4, 4, 2, 128, 64
        qa = det_f32(151, b * hq * s * d, 0.5).reshape(b, hq, s, d)
        ka = det_f32(152, b * hkv * s * d, 0.5).reshape(b, hkv, s, d)
        va = det_f32(153, b * hkv * s * d, 0.5).reshape(b, hkv, s, d)
        out = gqa_causal_reference(qa, ka, va, start_pos=0)
        # Useful causal FLOPs = 2 (QK^T) + 2 (PV) over the S*(S+1)/2 allowed pairs
        # for each (batch, query head), matching the NYXO harness counter.
        causal_flops = 2.0 * 2.0 * b * hq * (s * (s + 1) / 2.0) * d
        r.run("attention.fused.causal_gqa.4x4x128x64_f32", "attention_kernel",
              "B=4, Hq=4, Hkv=2, S=128, D=64, causal, start_pos=0",
              "float32", 2, 30, lambda: gqa_causal_reference(qa, ka, va, 0), "ops/s",
              "NumPy materialised causal GQA reference attention: Q@K^T * 1/sqrt(64), causal mask, "
              "softmax(-1), P@V; flops = useful causal 2*2*B*Hq*(S*(S+1)/2)*D",
              flops=causal_flops)
        print("   attention ref fingerprint:", fingerprint(out), flush=True)

    if want("models"):
        run_models_section(r, env, args.model_dir)

    if want("tokenizer"):
        unit = b"the quick brown fox jumps over the lazy dog 0123456789 nyxo "
        text_bytes = unit * 4000
        text = text_bytes.decode("ascii")

        def tokenize_roundtrip():
            ids = list(text.encode("utf-8"))
            return bytes(ids).decode("utf-8")

        out = tokenize_roundtrip()
        assert out == text
        r.run("tokenizer.byte_level_encode_decode_240k", "tokenization",
              "%d bytes -> %d bytes -> text" % (len(text_bytes), len(text_bytes)),
              "u32 token ids / utf-8", 2, 30, lambda: tokenize_roundtrip(), "MB/s",
              "pure-Python UTF-8 byte-list encode + join decode (no external tokenizer library installed offline)",
              fp=False, extras={"bytes_per_iter": len(text_bytes), "roundtrip_ok": True})

    if want("json"):
        doc = build_json_doc(512)

        def dumps(d):
            return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

        s = dumps(doc)
        assert json.loads(s) == doc

        def roundtrip():
            t = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
            p = json.loads(t)
            return p

        r.run("agent.json.stringify_parse_512records", "agent_runtime",
              "512 objects", "utf-8 JSON", 5, 60, roundtrip, "MB/s (round trip)",
              "CPython stdlib json.dumps + json.loads round trip of the same 512-record document (compact separators)",
              fp=False, extras={"bytes": len(s.encode("utf-8")), "equality_verified": True})

    if want("vector"):
        dim, n = 128, 2048
        flat = det_f32(500, n * dim, 1.0).reshape(n, dim)
        q = flat[17].astype(np.float64)
        mat = flat.astype(np.float64)
        mat_norm = np.sqrt((mat * mat).sum(axis=1))
        q_norm = float(np.sqrt((q * q).sum()))
        groups = np.arange(n) % 8

        ids = np.arange(n, dtype=np.int64)

        def cosine_score(idx):
            return float(np.clip((mat[idx] @ q) / (q_norm * mat_norm[idx]), -1.0, 1.0))

        def cos_search():
            dots = mat @ q
            scores = np.clip(dots / (q_norm * mat_norm), -1.0, 1.0).astype(F32)
            # Deterministic tie-break by ascending id, matching VectorIndex.
            return np.lexsort((ids, -scores))[:10]

        top = cos_search()
        r.run("agent.vector_index.cosine_2048x128_top10", "vector_search",
              "2048 vectors, dim 128, k=10, metric=cosine, no filter", "float32", 20, 400,
              cos_search, "queries/s",
              "NumPy float64 dot/norm cosine + lexsort top-10 with ascending-id tie-break (OpenBLAS SGEMV); no metadata",
              fp=False, extras={"top_index": int(top[0]), "top_score": cosine_score(int(top[0]))})

        mask = groups == 3

        mask_ids = np.flatnonzero(mask)

        def cos_search_filtered():
            m = mat[mask]
            norms = mat_norm[mask]
            dots = m @ q
            scores = np.clip(dots / (q_norm * norms), -1.0, 1.0).astype(F32)
            return mask_ids[np.lexsort((mask_ids, -scores))[:10]]

        topf = cos_search_filtered()
        r.run("agent.vector_index.cosine_2048x128_top10_filtered", "vector_search",
              "2048 vectors, dim 128, k=10, filter group=3 (1/8 match)", "float32", 20, 400,
              cos_search_filtered, "queries/s",
              "NumPy pre-masked float64 cosine + ascending-id tie-broken lexsort top-10; no metadata",
              fp=False, extras={"top_index": int(topf[0]), "top_score": cosine_score(int(topf[0]))})

    if want("media"):
        import io
        import wave
        import zlib
        from PIL import Image as PILImage

        media_dir = Path(__file__).resolve().parent / "fixtures"
        png_bytes = (media_dir / "image" / "photo_1024x768.png").read_bytes()

        def decode_png_ref():
            with PILImage.open(io.BytesIO(png_bytes)) as im:
                im.load()
                rgb = im.convert("RGB")
                return np.frombuffer(rgb.tobytes(), dtype=np.uint8)

        dec = decode_png_ref()
        assert dec.size == 1024 * 768 * 3
        r.run("media.image.decode_png_1024x768", "media_image",
              "1024x768 RGB 8-bit PNG -> raw RGB bytes", "u8 RGB pixels", 2, 30,
              decode_png_ref, "MB/s (compressed input)",
              "Pillow (libpng-derived) Image.open(...).load() + convert('RGB').tobytes() on the same PNG fixture",
              fp=True,
              extras={"bytes": len(png_bytes), "compressed_bytes": len(png_bytes),
                      "width": 1024, "height": 768, "channels": 3, "raw_bytes": dec.size})

        with PILImage.open(io.BytesIO(png_bytes)) as im:
            src_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)

        def bilinear_resize_np(arr, new_w, new_h):
            """NumPy mirror of nyx_media bilinear resize (half-pixel centres)."""
            h, w, c = arr.shape
            a = arr.astype(np.float32)
            ys = (np.arange(new_h, dtype=np.float64) + 0.5) * (h / new_h) - 0.5
            xs = (np.arange(new_w, dtype=np.float64) + 0.5) * (w / new_w) - 0.5
            y0f = np.floor(ys)
            wy = (ys - y0f).astype(np.float32)[:, None, None]
            x0f = np.floor(xs)
            wx = (xs - x0f).astype(np.float32)[None, :, None]
            y0 = np.clip(y0f, 0, h - 1).astype(np.int64)
            y1 = np.clip(y0f + 1, 0, h - 1).astype(np.int64)
            x0 = np.clip(x0f, 0, w - 1).astype(np.int64)
            x1 = np.clip(x0f + 1, 0, w - 1).astype(np.int64)
            p00 = a[y0][:, x0]
            p01 = a[y0][:, x1]
            p10 = a[y1][:, x0]
            p11 = a[y1][:, x1]
            one = np.float32(1.0)
            top = p00 * (one - wx) + p01 * wx
            bot = p10 * (one - wx) + p11 * wx
            v = top * (one - wy) + bot * wy
            return np.clip(np.floor(v + np.float32(0.5)), 0.0, 255.0).astype(np.uint8)

        r.run("media.image.resize_1024x768_to_256x192", "media_image",
              "1024x768 RGB -> 256x192 RGB", "u8 RGB pixels", 3, 30,
              lambda: bilinear_resize_np(src_arr, 256, 192), "Mpixels/s",
              "NumPy vectorised mirror of the documented NYXO bilinear formula (half-pixel centres, "
              "clamp-to-edge, round half away from zero, float32 weights)", fp=True,
              extras={"out_width": 256, "out_height": 192, "channels": 3},
              rate_scale=256 * 192 / 1e6)

        # Audio reference: identical decoded int16 samples -> vectorised NumPy log-mel.
        with wave.open(str(media_dir / "audio" / "tone_10s_16k.wav"), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getframerate() == 16000
            raw16 = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw16, dtype="<i2").astype(np.float64) / 32768.0
        SR, NFFT, HOP, NMELS = 16000, 512, 160, 80
        win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT, dtype=np.float64) / (NFFT - 1))

        def mel_fb(sr_, n_fft, n_mels, fmin, fmax):
            nyq = sr_ / 2.0
            fmin = min(max(fmin, 0.0), nyq)
            fmax = min(max(fmax, fmin), nyq)
            hz2m = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
            m2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
            pts = m2hz(np.linspace(hz2m(fmin), hz2m(fmax), n_mels + 2))
            bins = n_fft // 2 + 1
            fb = np.zeros((n_mels, bins), dtype=np.float64)
            bin_hz = sr_ / n_fft
            for m in range(n_mels):
                left, center, right = pts[m], pts[m + 1], pts[m + 2]
                for k in range(bins):
                    f = k * bin_hz
                    if left < f <= center and center > left:
                        fb[m, k] = (f - left) / (center - left)
                    elif center < f < right and right > center:
                        fb[m, k] = (right - f) / (right - center)
                    fb[m, k] = np.float32(fb[m, k])
            return fb

        fb80 = mel_fb(SR, NFFT, NMELS, 0.0, 8000.0)
        frames_n = 1 + (samples.size - NFFT) // HOP
        frame_idx = np.arange(NFFT)[None, :] + HOP * np.arange(frames_n)[:, None]

        def logmel_ref():
            seg = samples[frame_idx] * win
            spec = np.fft.rfft(seg, axis=1)
            power = spec.real ** 2 + spec.imag ** 2
            mel = power @ fb80.T
            return np.log(np.maximum(mel, 1e-10)).T.astype(np.float32)

        lm = logmel_ref()
        assert lm.shape == (NMELS, frames_n)
        r.run("media.audio.logmel_10s_16k_80mel", "media_audio",
              "160000 samples (10 s @ 16 kHz) -> [80, %d]" % frames_n,
              "f32 samples -> f32 log-mel", 1, 30, logmel_ref, "STFT frames/s",
              "NumPy float64 rfft on frames * symmetric Hann, power spectrum, HTK mel filterbank "
              "(80 filters) matrix product, ln(max(E,1e-10)), cast to float32", fp=True,
              extras={"frames": frames_n, "n_fft": NFFT, "hop": HOP, "n_mels": NMELS,
                      "samples": int(samples.size)},
              rate_scale=frames_n / 1.0)

        # PNG encode reference: filter-0 scanlines + stored-block zlib + CRC chunks.
        enc_src = bilinear_resize_np(src_arr, 256, 192)
        ew, eh = 256, 192
        zeros_col = np.zeros((eh, 1), dtype=np.uint8)
        flat_rgb = enc_src.reshape(eh, ew * 3)

        def png_encode_ref():
            raw = np.concatenate([zeros_col, flat_rgb], axis=1).tobytes()
            z = zlib.compress(raw, 0)
            def chunk(t, d):
                return (len(d).to_bytes(4, "big") + t + d
                        + (zlib.crc32(t + d) & 0xFFFFFFFF).to_bytes(4, "big"))
            ihdr = ew.to_bytes(4, "big") + eh.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])
            sig = b"\x89PNG\r\n\x1a\n"
            png = sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", z) + chunk(b"IEND", b"")
            return np.frombuffer(png, dtype=np.uint8)

        enc_out = png_encode_ref()
        with PILImage.open(io.BytesIO(enc_out.tobytes())) as im:
            assert im.size == (ew, eh) and im.mode == "RGB"
            assert np.array_equal(np.asarray(im), enc_src)
        r.run("media.image.encode_png_256x192", "media_image",
              "256x192 RGB raw -> PNG bytes", "u8 RGB pixels -> PNG", 2, 30,
              png_encode_ref, "MB/s (output)",
              "NumPy scanline assembly + zlib.compress(raw, 0) stored blocks + zlib.crc32 chunks; "
              "output verified decodable by Pillow", fp=True,
              extras={"bytes": int(enc_out.size), "encoded_bytes": int(enc_out.size),
                      "roundtrip_verified": True})

    if want("data"):
        import io
        import pandas as pd

        env["pandas_version"] = pd.__version__
        csv_text = build_data_csv()
        csv_bytes = len(csv_text.encode("utf-8"))
        csv_fnv1a = fnv1a64_hex(csv_text)
        print("data fixture: %d rows x 7 cols, %d CSV bytes, fnv1a=%s"
              % (DATA_CSV_ROWS, csv_bytes, csv_fnv1a), flush=True)

        def data_shape_extras(out):
            return {"rows": DATA_CSV_ROWS, "cols": 7,
                    "out_rows": int(out.shape[0]), "out_cols": int(out.shape[1]),
                    "column_types": schema_of_df(out)}

        def id_head_tail(out):
            ex = data_shape_extras(out)
            ex.update({"head_ids": [int(v) for v in out["id"].head(8).tolist()],
                       "tail_ids": [int(v) for v in out["id"].tail(8).tolist()]})
            return ex

        def read_extras(out):
            ex = id_head_tail(out)
            ex.update({"csv_bytes": csv_bytes, "csv_fnv1a": csv_fnv1a})
            return ex

        def do_read():
            return pd.read_csv(io.StringIO(csv_text))

        left = do_read()
        assert left.shape == (DATA_CSV_ROWS, 7), left.shape
        assert schema_of_df(left) == "int,str,str,float,int,bool,str", schema_of_df(left)

        r.run("data.csv.read_200k_rows", "data_processing",
              "200,000 rows x 7 cols CSV -> typed DataFrame",
              "int,str,str,float,int,bool,str", 1, 30, do_read, "rows/s",
              "pandas %s pd.read_csv(io.StringIO(text)) on the identical 200,000-row CSV string "
              "(C tokenizer + type inference)" % pd.__version__,
              fp=table_fingerprint, extras=read_extras, rate_scale=DATA_CSV_ROWS)

        def do_filter():
            return left[(left["amount"] > 500.0) & left["active"]]

        filtered = do_filter()
        exp_count = sum(1 for i in range(DATA_CSV_ROWS)
                        if ((i * 7919) % 100000) / 100.0 > 500.0 and i % 3 != 0)
        assert filtered.shape[0] == exp_count, (filtered.shape[0], exp_count)
        assert [int(v) for v in filtered["id"].head(1).tolist()] == [
            next(i for i in range(DATA_CSV_ROWS)
                 if ((i * 7919) % 100000) / 100.0 > 500.0 and i % 3 != 0)]
        r.run("data.filter_200k_rows", "data_processing",
              "200,000 rows -> amount > 500.0 AND active == true (preserves row order)",
              "int,str,str,float,int,bool,str", 2, 30, do_filter, "rows/s",
              "pandas boolean mask ((amount > 500.0) & active) creating a new DataFrame in row order",
              fp=table_fingerprint, extras=id_head_tail, rate_scale=DATA_CSV_ROWS)

        def do_group():
            return (left.groupby("cat", sort=True)
                        .agg(sum_amount=("amount", "sum"),
                             sum_qty=("qty", "sum"),
                             count_note=("note", "count"))
                        .reset_index())

        grouped = do_group()
        assert grouped.shape == (8, 4), grouped.shape
        assert schema_of_df(grouped) == "str,float,int,int", schema_of_df(grouped)
        assert [str(v) for v in grouped["cat"].tolist()] == ["cat_%d" % k for k in range(8)]
        r.run("data.group_sum_200k_rows", "data_processing",
              "200,000 rows, 8 groups by cat -> sum(amount), sum(qty), count(note)",
              "str,float,int,int", 2, 30, do_group, "rows/s",
              "pandas groupby('cat', sort=True).agg(sum/count).reset_index() (hash groupby, groups sorted by key)",
              fp=table_fingerprint, extras=data_shape_extras, rate_scale=DATA_CSV_ROWS)

        def do_sort():
            return left.sort_values(["amount", "id"], ascending=[False, True],
                                    kind="mergesort")

        sorted_df = do_sort()
        assert sorted_df.shape == (DATA_CSV_ROWS, 7), sorted_df.shape
        r.run("data.sort_200k_rows", "data_processing",
              "200,000 rows sorted by amount DESC, id ASC (ties broken by id)",
              "int,str,str,float,int,bool,str", 2, 30, do_sort, "rows/s",
              "pandas sort_values(['amount', 'id'], ascending=[False, True], kind='mergesort') "
              "(multi-key stable sort + gather)",
              fp=table_fingerprint, extras=id_head_tail, rate_scale=DATA_CSV_ROWS)

        rid = np.arange(DATA_JOIN_ROWS, dtype=np.int64)
        right = pd.DataFrame({
            "id": rid,
            "bucket": ["b_%d" % (int(v) % 10) for v in rid],
            "weight": ((rid * 37) % 1000).astype(np.float64) / 10.0,
        })

        def do_join():
            return left.merge(right, on="id", how="inner")

        joined = do_join()
        assert joined.shape == (DATA_JOIN_ROWS, 9), joined.shape
        assert list(joined.columns) == ["id", "cat", "region", "amount", "qty",
                                        "active", "note", "bucket", "weight"]
        assert schema_of_df(joined) == "int,str,str,float,int,bool,str,str,float", schema_of_df(joined)
        r.run("data.join_inner_200k_20k", "data_processing",
              "200,000-row left table INNER JOIN 20,000-row lookup on id -> 20,000 rows x 9 cols",
              "int,str,str,float,int,bool,str,str,float", 2, 30, do_join, "rows/s",
              "pandas merge(right, on='id', how='inner') hash join; output = left columns + "
              "right non-key columns, left row order preserved",
              fp=table_fingerprint, extras=id_head_tail, rate_scale=DATA_CSV_ROWS)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = {"suite": "python_numpy_baseline", "environment": env, "benchmarks": r.rows}
    out_path.write_text(json.dumps(root, indent=2), encoding="utf-8")
    print("\nwrote %d benchmark rows to %s" % (len(r.rows), out_path))


if __name__ == "__main__":
    main()
