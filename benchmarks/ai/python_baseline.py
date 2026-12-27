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

    def run(self, name, category, shape, dtype, warmup, iters, fn, rate_unit,
            notes, flops=None, fp=True, extras=None):
        """Run `warmup` untimed iterations, then `iters` individually timed reps.

        `per_iter_ms` is the median of the per-rep samples; the full raw
        timing list and a distribution-free 95% CI for the median are emitted
        with the same schema as the Rust harness (`harness/src/common.rs`).
        """
        out = None
        for _ in range(warmup):
            out = fn()
        raw_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn()
            raw_ms.append((time.perf_counter() - t0) * 1000.0)
        total_ms = sum(raw_ms)
        per_iter_ms = median_of(raw_ms)
        byte_field = None
        if extras:
            for key in ("bytes_per_iter", "bytes"):
                if key in extras:
                    byte_field = extras[key]
                    break
        if rate_unit.startswith("MB/s") and byte_field is not None:
            rate = byte_field / (per_iter_ms / 1000.0) / 1e6
        else:
            rate = 1000.0 / per_iter_ms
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
            row["fingerprint"] = fingerprint(out)
        if extras:
            row["extras"] = extras
        mem = process_memory()
        if mem is not None:
            row["process_memory"] = mem
        self.rows.append(row)
        print("%-44s %9.3f ms  %12.2f %s" % (name, per_iter_ms, row["rate"], rate_unit), flush=True)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/ai/results/python_numpy_bench.json")
    ap.add_argument("--only", default=None, help="comma list: numeric,tokenizer,json,vector")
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

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = {"suite": "python_numpy_baseline", "environment": env, "benchmarks": r.rows}
    out_path.write_text(json.dumps(root, indent=2), encoding="utf-8")
    print("\nwrote %d benchmark rows to %s" % (len(r.rows), out_path))


if __name__ == "__main__":
    main()
