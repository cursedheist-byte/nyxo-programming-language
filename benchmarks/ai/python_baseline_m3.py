#!/usr/bin/env python3
"""Protocol 3.0 Python reference driver for the 25 CPU rows that were
NYXO-only in protocol 2.5.

Sections
--------
* ``training`` - 9 training rows + 2 weight-only quantized CausalLM rows
  (independent NumPy implementations of the exact NYXO model/optimizer/
  gradient-check/grad-accum/checkpoint workloads; ONNX Runtime supplies the
  f32 reference used for the quantized-model self-check).
* ``agents``   - 14 agent/retriever/ANN/SSE/tool-batch rows (stdlib + NumPy).

Every emitted row carries the same ``name``, deterministic workload, dtype and
warmup/repetition counts as the matching NYXO harness row.  Fingerprints use
the same float64 reduction (numel, first, sum, abs_sum) as the Rust harness.

External frameworks (PyTorch, TensorFlow, JAX, PEFT, FAISS, hnswlib, LangGraph,
LangChain, llama.cpp) are not installed in this offline environment; these
files are explicit NumPy/stdlib reference implementations, not those
frameworks.  See AI_BENCHMARK_PROTOCOL_3.md section "Reference attribution".
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

import python_baseline as PB
import python_m3_training as Training
import python_m3_agents as Agents


def collect_env():
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    env = {
        "runner": "python_baseline_m3.py",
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
        "float_precision": "float32 inputs/outputs (fingerprints summed in float64); gradcheck rows float64",
        "reference_attribution": (
            "NumPy/stdlib reference implementations authored for this benchmark; "
            "not PyTorch/TensorFlow/JAX/PEFT/FAISS/hnswlib/LangGraph/LangChain"
        ),
    }
    try:
        import onnxruntime as _ort
        env["onnxruntime_version"] = _ort.__version__
        env["onnxruntime_providers_available"] = _ort.get_available_providers()
    except Exception as exc:  # pragma: no cover
        env["onnxruntime_version"] = None
        env["onnxruntime_import_error"] = str(exc)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/ai/results/python_m3_bench.json")
    ap.add_argument("--only", default=None,
                    help="comma list: training,quant,agents (default: all 25 rows)")
    ap.add_argument("--model-dir",
                    default=str(Path(__file__).resolve().parent / "results" / "model_export"))
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    want = lambda s: only is None or s in only

    env = collect_env()
    print("== Python/NumPy Protocol 3.0 baseline (25 previously NYXO-only CPU rows) ==")
    for k in ("python_version", "numpy_version", "blas_name", "blas_version",
              "openblas_num_threads_env", "omp_num_threads_env", "logical_cpus"):
        print("  %s: %s" % (k, env.get(k)))
    print()

    r = PB.Runner()
    if want("training"):
        Training.run_training_section(r, env)
    if want("quant"):
        Training.run_quant_section(r, env, args.model_dir)
    if want("agents"):
        Agents.run_agents_section(r, env)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = {
        "suite": "python_m3_baseline",
        "protocol_version": "3.0",
        "environment": env,
        "benchmarks": r.rows,
    }
    out_path.write_text(json.dumps(root, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nwrote %d benchmark rows to %s" % (len(r.rows), out_path))


if __name__ == "__main__":
    main()
