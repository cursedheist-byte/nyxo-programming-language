#!/usr/bin/env python3
"""Protocol 5.0 Python reference driver for the Mission 5 unified-compiler rows.

Independent executable references for the matched rows measured in
`benchmarks/ai/harness/src/m5.rs`:

* scalar UIR programs: manual CPython 3.14.7 loops (64-bit integer sum loop,
  arbitrary-precision integer factorial, float64 arithmetic loop) and a manual
  NumPy float64 scalar+tensor+reduction cross-domain equivalent;
* an F64 elementwise chain before/after shared-optimizer fusion, matched
  against one manual NumPy float64 chain (two matched rows);
* one integrated `nyx_nn` Linear + MSE + SGD training step: manual NumPy f32
  forward + explicit analytic backward + SGD on bit-identical deterministic
  weights (seed 701/702), inputs (703) and targets (704);
* eight AIG tensor graph workloads executed by both the legacy AIG executor
  and the AIG -> UIR pipeline: manual NumPy f32 implementations of matmul,
  row-wise softmax, LayerNorm, RMSNorm, a two-layer ReLU MLP, embedding
  gather, single-head self-attention and a fused `tanh(x) + 0.5*y` expression.

Each AIG workload is emitted twice, once under the legacy row name and once
under the UIR row name: both NYXO execution paths are matched against the
same independent NumPy reference on identical deterministic inputs.

PyTorch, TensorFlow, JAX and PEFT are not installed in this offline
environment, so manual NumPy (OpenBLAS) is the strongest executable tensor
reference available; CPython itself is the reference runtime for scalar loops.
All deterministic inputs are generated with the same `det_f32` stream as
`common.rs`, so arrays are bit-identical to the Rust harness inputs, and
outputs are summarised with the same float64 fingerprint
(numel, first, sum, abs_sum).  Training-step rows follow the Protocol 3.0/4.0
precedent: no output fingerprint, instead loss-first/loss-last extras with a
verified loss decrease and cross-side loss agreement.
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

import python_baseline as PB

F32 = np.float32


# ---------------------------------------------------------------------------
# Deterministic input helpers (bit-identical to common.rs)
# ---------------------------------------------------------------------------

def det(shape, seed: int, scale: float) -> np.ndarray:
    n = int(np.prod(shape))
    return PB.det_f32(seed, n, scale).reshape(shape).astype(F32, copy=False)


def det_scaled(shape, seed: int, scale: float, add: float) -> np.ndarray:
    n = int(np.prod(shape))
    return (PB.det_f32(seed, n, scale) + F32(add)).astype(F32, copy=False).reshape(shape)


# ---------------------------------------------------------------------------
# Scalar / cross-domain references
# ---------------------------------------------------------------------------

def py_sum_loop(n: int) -> int:
    s = 0
    for i in range(n + 1):
        s += i
    return s


def py_float_loop(iters: int) -> float:
    x = 0.0
    for _ in range(iters):
        x = x * 1.0001 + 0.5
    return x


def py_bigint_factorial(n: int) -> int:
    acc = 1
    for i in range(2, n + 1):
        acc *= i
    return acc


def cross_domain_ref() -> float:
    # UIR program: Splat x=1.5 f64 [4,4] -> TensorScalar Mul 2.0 ->
    # Reduce Sum -> TensorToScalar -> Add Cast(n=7 Int -> f64).
    t = np.full((4, 4), 1.5, dtype=np.float64)
    scaled = t * 2.0
    s = float(scaled.sum())
    return s + float(7)


# ---------------------------------------------------------------------------
# Training step reference (Linear 64->64 + MSE mean + SGD lr=0.05)
# ---------------------------------------------------------------------------

TRAIN_B, TRAIN_IN, TRAIN_OUT = 32, 64, 64
TRAIN_LR = 0.05


def make_train_step():
    w0 = det((TRAIN_OUT, TRAIN_IN), 701, 0.125)
    b0 = det((TRAIN_OUT,), 702, 0.1)
    x = det((TRAIN_B, TRAIN_IN), 703, 0.5)
    target = det((TRAIN_B, TRAIN_IN), 704, 0.5)
    lr = F32(TRAIN_LR)
    n = TRAIN_B * TRAIN_OUT
    state = {"w": w0.astype(F32, copy=True), "b": b0.astype(F32, copy=True)}

    def step():
        w = state["w"]
        b = state["b"]
        y = (x @ w.T + b).astype(F32, copy=False)
        diff = (y - target).astype(F32, copy=False)
        sq = (diff * diff).astype(F32, copy=False)
        loss = F32(sq.astype(np.float64).sum() / n)
        # dy = d(mean(diff^2))/dy = 2*diff/n
        dy = (F32(2.0 / n) * diff).astype(F32, copy=False)
        dw = (dy.T @ x).astype(F32, copy=False)
        db = dy.sum(axis=0, dtype=F32).astype(F32, copy=False)
        state["w"] = (w - lr * dw).astype(F32, copy=False)
        state["b"] = (b - lr * db).astype(F32, copy=False)
        return loss

    return step, w0.size + b0.size


# ---------------------------------------------------------------------------
# AIG tensor workload references (manual NumPy float32)
# ---------------------------------------------------------------------------

def aig_matmul():
    a = det((256, 256), 601, 0.5)
    b = det((256, 256), 602, 0.5)

    def run():
        return (a @ b).astype(F32, copy=False)

    return run, 2.0 * 256.0 * 256.0 * 256.0, 65536


def aig_softmax():
    x = det((64, 512), 603, 2.0)

    def run():
        return PB.softmax(x, axis=1).astype(F32, copy=False)

    return run, 5.0 * 64.0 * 512.0, 32768


def aig_layernorm():
    x = det((64, 256), 604, 1.0)
    w = det_scaled((256,), 605, 0.25, 1.0)
    b = det((256,), 606, 0.1)

    def run():
        return PB.layer_norm(x, w, b, 1e-5).astype(F32, copy=False)

    return run, 6.0 * 64.0 * 256.0, 16384


def aig_rmsnorm():
    x = det((64, 256), 607, 1.0)
    w = det_scaled((256,), 608, 0.25, 1.0)
    inv_n = F32(1.0 / 256.0)

    def run():
        ss = (x * x).sum(axis=-1, keepdims=True, dtype=F32)
        inv = (F32(1.0) / np.sqrt(ss * inv_n + F32(1e-5))).astype(F32, copy=False)
        return ((x * inv) * w).astype(F32, copy=False)

    return run, 5.0 * 64.0 * 256.0, 16384


def aig_mlp_relu():
    x = det((32, 256), 609, 0.5)
    w1 = det((256, 512), 610, 0.125)
    b1 = det((512,), 611, 0.1)
    w2 = det((512, 256), 612, 0.125)
    b2 = det((256,), 613, 0.1)

    def run():
        h = (x @ w1 + b1).astype(F32, copy=False)
        h = np.maximum(h, F32(0.0)).astype(F32, copy=False)
        return (h @ w2 + b2).astype(F32, copy=False)

    flops = 2.0 * 32.0 * 256.0 * 512.0 + 2.0 * 32.0 * 512.0 * 256.0
    return run, flops, 8192


def aig_embedding():
    w = det((1024, 64), 614, 0.5)
    idx = PB.det_indices(32, 8, 1024)

    def run():
        return w[idx]

    return run, None, 16384


def aig_attention_single_head():
    q = det((64, 64), 615, 0.5)
    k = det((64, 64), 616, 0.5)
    v = det((64, 64), 617, 0.5)

    def run():
        scores = (q @ k.T).astype(F32, copy=False)
        scaled = (scores * F32(0.125)).astype(F32, copy=False)
        probs = PB.softmax(scaled, axis=1).astype(F32, copy=False)
        return (probs @ v).astype(F32, copy=False)

    flops = 2.0 * 2.0 * 64.0 * 64.0 * 64.0 + 5.0 * 64.0 * 64.0
    return run, flops, 4096


def aig_fused_elementwise():
    x = det((64, 256), 618, 0.5)
    y = det((64, 256), 619, 0.5)

    def run():
        return (np.tanh(x) + F32(0.5) * y).astype(F32, copy=False)

    return run, 4.0 * 64.0 * 256.0, 16384


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def run_m5_section(r: PB.Runner):
    # --- 1. scalar UIR sum loop: CPython reference for interpreter + JIT rows
    expected_sum = 20000100000

    def sum_ref():
        v = py_sum_loop(200000)
        assert v == expected_sum
        return v

    for suffix in ("interpreter", "jit"):
        r.run(
            "m5.uir.scalar.sum_loop." + suffix, "uir_scalar", "n=200000", "int64",
            3, 30, sum_ref, "ops/s",
            "manual CPython 3.14.7 integer loop summing 0..=200000 (same workload as the UIR sum loop); reference runtime interpreter",
            fp=False, extras=lambda out: {"result_value": int(out)},
        )

    # --- 2. BigInt factorial(50): CPython arbitrary-precision reference
    expected_fact = ("30414093201713378043612608166064768844377641568960512000000000000")

    def fact_ref():
        v = py_bigint_factorial(50)
        assert str(v) == expected_fact
        return v

    r.run(
        "m5.uir.bigint.factorial50.interpreter", "uir_scalar", "n=50", "bigint",
        3, 30, fact_ref, "ops/s",
        "manual CPython 3.14.7 arbitrary-precision integer loop computing 50! (exact decimal compared)",
        fp=False, extras=lambda out: {"result_decimal": str(out)},
    )

    # --- 3. Float64 loop: CPython float64 reference for the JIT row
    def float_loop_ref():
        return py_float_loop(200000)

    r.run(
        "m5.uir.scalar.float_loop.jit", "uir_scalar", "iters=200000", "float64",
        3, 30, float_loop_ref, "ops/s",
        "manual CPython 3.14.7 float64 loop x = x*1.0001 + 0.5 for 200000 iterations (exact result value compared)",
        fp=False, extras=lambda out: {"result_value": float(out)},
    )

    # --- 4. Cross-domain UIR scalar+tensor+reduction program
    def cross_ref():
        return cross_domain_ref()

    r.run(
        "m5.uir.cross_domain.scalar_tensor_mix", "uir_cross_domain",
        "scalar f64 + tensor[4,4] f64 reduce + int", "mixed float64/int64",
        3, 30, cross_ref, "ops/s",
        "manual NumPy float64 equivalent: np.full((4,4), 1.5) * 2.0 -> sum -> float + 7.0",
        fp=False, extras=lambda out: {"result_value": float(out)},
    )

    # --- 4b. F64 elementwise chain (before/after shared optimizer fusion)
    x_chain = PB.det_f32(620, 64 * 256, 2.0).astype(np.float64).reshape(64, 256)

    def elem_chain_ref():
        h = np.tanh(x_chain)
        h = h * 0.5
        h = h + 0.75
        s = 1.0 / (1.0 + np.exp(-h))
        y = s * 1.25
        return y + 0.1

    for suffix in ("unfused", "fused"):
        r.run(
            "m5.uir.tensor.elem_chain." + suffix, "uir_tensor_fusion",
            "64x256 f64 6-op chain: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1",
            "float64", 3, 30, elem_chain_ref, "ops/s",
            "manual NumPy float64 elementwise chain matching the UIR %s execution path" % suffix,
            fp=True,
        )

    # --- 5. Linear + MSE + SGD sequential training step
    step, n_params = make_train_step()
    losses = []

    def train_step_ref():
        v = step()
        losses.append(float(v))
        return v

    r.run(
        "m5.train.linear_mse_step.b32x64_f32", "training_workflow",
        "batch=32, in=64, out=64, MSE, SGD lr=0.05", "float32",
        3, 30, train_step_ref, "steps/s",
        "manual NumPy f32 Linear forward (explicit det_tensor weights seeds 701/702, x=703, target=704), "
        "MSE mean loss, explicit analytic backward for weight/bias, SGD(lr=0.05); 3 warmup + 30 measured sequential steps",
        fp=False,
        extras=lambda _out: {
            "parameters": n_params,
            "loss_first_measured": losses[3],
            "loss_last_measured": losses[-1],
            "loss_decreased": bool(losses[-1] < losses[3]),
        },
    )

    # --- 6. AIG workloads: one manual NumPy reference row per NYXO executor row
    aig_rows = [
        ("matmul.256x256_f32", "aig_matmul", "256x256 @ 256x256", aig_matmul),
        ("softmax.64x512_f32", "aig_softmax", "rows=64, cols=512, axis=1", aig_softmax),
        ("layernorm.64x256_f32", "aig_norm", "rows=64, cols=256, eps=1e-5", aig_layernorm),
        ("rmsnorm.64x256_f32", "aig_norm", "rows=64, cols=256, eps=1e-5", aig_rmsnorm),
        ("mlp_relu.32x256x512_f32", "aig_mlp", "32x256 -> 512 -> 256, ReLU", aig_mlp_relu),
        ("embedding.1024x64_idx32x8_f32", "aig_embedding",
         "vocab=1024, dim=64, idx=32x8", aig_embedding),
        ("attention_single_head.64x64_f32", "aig_attention",
         "seq=64, dim=64, single head, scale=0.125", aig_attention_single_head),
        ("fused_elementwise.64x256_f32", "aig_elementwise",
         "64x256 tanh(x)+0.5*y", aig_fused_elementwise),
    ]
    for key, category, shape, factory in aig_rows:
        fn, flops, numel = factory()
        for prefix in ("aig_legacy", "aig_uir"):
            def run(fn=fn, numel=numel):
                out = fn()
                assert out.size == numel
                return out

            r.run(
                "m5.%s.%s" % (prefix, key), category, shape, "float32",
                3, 30, run, "ops/s",
                "manual NumPy 2.5.2 float32 reference for %s (legacy AIG executor and AIG->UIR pipeline are each matched against this same workload on identical deterministic inputs)" % key,
                flops=flops, fp=True,
            )


ROW_PREFIX = "m5."


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/ai/results/python_m5_bench.json")
    ap.add_argument("--only", default=None,
                    help="comma list of row-name substrings (default: all 24 matched rows)")
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None

    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    env = {
        "runner": "python_baseline_m5.py",
        "protocol_version": "5.0",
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
        "float_precision": "f32 for AIG and training rows (fingerprints reduced in float64); CPython int/float64 for scalar rows",
        "reference_attribution": (
            "Independent manual references authored for Protocol 5.0: CPython 3.14.7 loops for scalar rows and "
            "NumPy 2.5.2 / OpenBLAS 0.3.34 arrays for tensor/training rows; NOT PyTorch/TensorFlow/JAX (none installed offline)"
        ),
    }
    print("== Python/NumPy Protocol 5.0 reference (Mission 5 rows) ==")
    for k in ("python_version", "numpy_version", "blas_name", "blas_version",
              "openblas_num_threads_env", "omp_num_threads_env", "logical_cpus"):
        print("  %s: %s" % (k, env.get(k)))
    print()

    r = PB.Runner()
    run_m5_section(r)
    rows = r.rows
    if only:
        rows = [row for row in rows if any(s in row["name"] for s in only)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = {
        "suite": "python_m5_baseline",
        "protocol_version": "5.0",
        "environment": env,
        "benchmarks": rows,
    }
    out_path.write_text(json.dumps(root, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nwrote %d benchmark rows to %s" % (len(rows), out_path))


if __name__ == "__main__":
    main()
