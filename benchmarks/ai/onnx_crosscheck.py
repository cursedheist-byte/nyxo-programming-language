#!/usr/bin/env python3
"""Cross-runtime ONNX check: load the ONNX file written by the dependency-free
NYXO writer (`nyx_nn::formats::onnx`) in ONNX Runtime and compare its output
with the NYXO-computed expected output.

Usage:
    python benchmarks/ai/onnx_crosscheck.py [--dir DIR] [--json OUT]

The directory must contain `meta.json`, `input.bin` and `expected.bin` as
written by `nyx_ai_bench --export-onnx DIR`.  Exit status is non-zero when
ONNX Runtime is unavailable or the outputs disagree beyond tolerance.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOL = 1e-5


def fingerprint(x: np.ndarray) -> dict:
    a = np.asarray(x, dtype=np.float64).ravel()
    return {
        "numel": int(a.size),
        "first": float(a[0]) if a.size else 0.0,
        "sum": float(a.sum()),
        "abs_sum": float(np.abs(a).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="benchmarks/ai/results/onnx_crosscheck")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    try:
        import onnxruntime as ort
    except ImportError as e:
        print(f"onnx_crosscheck: onnxruntime unavailable: {e}")
        return 2
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    x = np.fromfile(d / meta["input_file"], dtype="<f4").reshape(meta["input_shape"])
    expected = np.fromfile(d / meta["expected_file"], dtype="<f4").reshape(meta["output_shape"])

    so = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(d / meta["model"]), sess_options=so, providers=["CPUExecutionProvider"]
    )
    outs = sess.run([meta["output_name"]], {meta["input_name"]: x})
    got = np.asarray(outs[0], dtype=np.float32)
    if got.shape != expected.shape:
        print(f"onnx_crosscheck: FAIL shape {got.shape} != {expected.shape}")
        return 1
    diff = np.abs(got.astype(np.float64) - expected.astype(np.float64))
    scale = np.maximum(1.0, np.maximum(np.abs(got), np.abs(expected)))
    rel = diff / scale
    max_abs = float(diff.max()) if diff.size else 0.0
    max_rel = float(rel.max()) if rel.size else 0.0
    ok = bool(np.all(diff <= TOL * scale))
    report = {
        "model": meta["model"],
        "onnxruntime_version": ort.__version__,
        "providers": sess.get_providers(),
        "input_shape": list(x.shape),
        "output_shape": list(got.shape),
        "expected_fingerprint": meta.get("expected_fingerprint"),
        "ort_fingerprint": fingerprint(got),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "tolerance": f"abs(got-expected) <= {TOL} * max(1,|got|,|expected|)",
        "passed": ok,
    }
    print(json.dumps(report, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("onnx_crosscheck:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
