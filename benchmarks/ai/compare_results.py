#!/usr/bin/env python3
"""Aggregate repeated NYXO/Python benchmark runs, verify outputs and compare.

Reads `results/raw/run{1..3}_nyxo.json` and `results/raw/run{1..3}_python.json`,
takes the median of the three independent runs per benchmark (timings, rates
and numeric extras), checks that deterministic fingerprints are identical
across runs, verifies NYXO vs NumPy outputs, and writes:

  results/nyxo_ai_bench.json    median NYXO results (full harness output)
  results/python_numpy_bench.json  median Python baseline results
  results/comparison.json       machine-readable comparison + checks
  results/comparison.md         human-readable comparison table

Exit code is non-zero if any correctness verification fails.
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    mid = n // 2
    if n % 2:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


def load_runs(results_dir: Path, prefix: str, runs: int):
    out = []
    for i in range(1, runs + 1):
        path = results_dir / "raw" / ("run%d_%s.json" % (i, prefix))
        if not path.exists():
            raise SystemExit("missing raw run file: %s" % path)
        out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def aggregate_dict(dicts):
    """Median numeric values that differ between runs; keep constants."""
    base = copy.deepcopy(dicts[0])
    for key, first in list(base.items()):
        vals = [d.get(key) for d in dicts]
        if key == "fingerprint" or key in ("warmup", "iters", "flops_per_iter"):
            continue
        if isinstance(first, dict) and all(isinstance(v, dict) for v in vals):
            base[key] = aggregate_dict(vals)
            continue
        if all(is_number(v) for v in vals):
            if all(float(v) == float(vals[0]) for v in vals):
                continue
            med = median([float(v) for v in vals])
            if all(isinstance(v, int) for v in vals) and med == int(med):
                base[key] = int(med)
            else:
                base[key] = med
    return base


def merge_runs(runs, label):
    base_rows = runs[0]["benchmarks"]
    names = [r["name"] for r in base_rows]
    for run in runs[1:]:
        other = [r["name"] for r in run["benchmarks"]]
        if other != names:
            raise SystemExit("%s runs have different benchmark row sets" % label)
    merged = []
    fp_drift = []
    for idx, name in enumerate(names):
        rows = [run["benchmarks"][idx] for run in runs]
        merged_row = aggregate_dict(rows)
        fps = [r.get("fingerprint") for r in rows]
        if fps[0] is not None:
            if any(f is None for f in fps):
                raise SystemExit("%s row %s: fingerprint missing in one run" % (label, name))
            drift = 0.0
            for key in ("numel", "first", "sum", "abs_sum"):
                vals = [f[key] for f in fps]
                if key == "numel":
                    if len(set(vals)) != 1:
                        raise SystemExit("%s row %s: numel differs across runs" % (label, name))
                    continue
                if max(vals) - min(vals) > 1e-9 * max(1.0, max(abs(v) for v in vals)):
                    raise SystemExit(
                        "%s row %s: fingerprint %s is not deterministic across runs: %r"
                        % (label, name, key, vals)
                    )
                drift = max(drift, max(vals) - min(vals))
            fp_drift.append({"name": name, "max_abs_drift": drift})
        merged.append(merged_row)
    return merged, fp_drift


def extra(row, key, default=None):
    if key in row:
        return row[key]
    ex = row.get("extras")
    if isinstance(ex, dict) and key in ex:
        return ex[key]
    return default


def numel_of(row):
    fp = row.get("fingerprint")
    return fp["numel"] if fp else None


def compare(nyxo_rows, py_rows):
    nm = {r["name"]: r for r in nyxo_rows}
    pm = {r["name"]: r for r in py_rows}
    results = []
    for name, py in pm.items():
        if name not in nm:
            results.append({"name": name, "matched": False, "reason": "missing in NYXO results"})
            continue
        nx = nm[name]
        checks = []
        ok = True

        def check(kind, passed, detail):
            nonlocal ok
            ok = ok and passed
            checks.append({"kind": kind, "passed": passed, "detail": detail})

        check(
            "iterations",
            nx["warmup"] == py["warmup"] and nx["iters"] == py["iters"],
            "NYXO warmup=%d iters=%d; Python warmup=%d iters=%d"
            % (nx["warmup"], nx["iters"], py["warmup"], py["iters"]),
        )
        fnx, fpy = nx.get("fingerprint"), py.get("fingerprint")
        fp_detail = None
        if fnx and fpy:
            check("numel", fnx["numel"] == fpy["numel"], "NYXO %d, Python %d" % (fnx["numel"], fpy["numel"]))
            deltas = {}
            fp_ok = True
            for key in ("first", "sum", "abs_sum"):
                a, b = float(fnx[key]), float(fpy[key])
                tol = 2e-4 * max(1.0, abs(a), abs(b)) + 1e-5
                d = b - a
                deltas[key] = {"nyxo": a, "python": b, "diff": d, "tolerance": tol}
                fp_ok = fp_ok and abs(d) <= tol
            check("fingerprint", fp_ok, deltas)
            fp_detail = deltas
        elif (fnx is None) != (fpy is None):
            check("fingerprint", False, "fingerprint present on only one side")

        if name.startswith("tokenizer."):
            check("roundtrip", bool(extra(nx, "roundtrip_ok")) and bool(extra(py, "roundtrip_ok")),
                  "NYXO=%r Python=%r" % (extra(nx, "roundtrip_ok"), extra(py, "roundtrip_ok")))
            bu = extra(nx, "bytes_per_iter")
            bp = extra(py, "bytes_per_iter")
            check("bytes", bu == bp, "NYXO %r, Python %r" % (bu, bp))
        if name.startswith("agent.json."):
            bu, bp = extra(nx, "bytes"), extra(py, "bytes")
            check("serialized_bytes", bu == bp, "NYXO %r, Python %r" % (bu, bp))
            check(
                "equality_verified",
                bool(extra(nx, "equality_verified")) and bool(extra(py, "equality_verified")),
                "round-trip equality verified on both sides",
            )
        if name.startswith("agent.vector_index."):
            py_idx = extra(py, "top_index")
            py_id = "doc-%05d" % py_idx if isinstance(py_idx, int) else None
            nx_id = extra(nx, "top_id")
            check("top_id", py_id == nx_id, "NYXO %r, Python %r (index %r)" % (nx_id, py_id, py_idx))
            ns, ps = extra(nx, "top_score"), extra(py, "top_score")
            if ns is not None and ps is not None:
                check("top_score", abs(float(ns) - float(ps)) <= 1e-5,
                      "NYXO %r, Python %r" % (ns, ps))

        ratio = py["per_iter_ms"] / nx["per_iter_ms"]
        results.append(
            {
                "name": name,
                "category": nx.get("category"),
                "matched": True,
                "shape": nx.get("shape"),
                "dtype": nx.get("dtype"),
                "nyxo_ms": nx["per_iter_ms"],
                "python_ms": py["per_iter_ms"],
                "time_ratio_python_over_nyxo": ratio,
                "nyxo_faster": ratio > 1.0,
                "verified": ok,
                "checks": checks,
                "nyxo_fingerprint": fnx,
                "python_fingerprint": fpy,
                "fingerprint_detail": fp_detail,
                "nyxo_extra": {k: extra(nx, k) for k in
                               ("bytes", "bytes_per_iter", "top_id", "top_score") if extra(nx, k) is not None},
                "python_extra": {k: extra(py, k) for k in
                                 ("bytes", "bytes_per_iter", "top_index", "top_score") if extra(py, k) is not None},
            }
        )
    matched = [r for r in results if r.get("matched")]
    unmatched = [r for r in results if not r.get("matched")]
    nyxo_only = [r["name"] for r in nyxo_rows if r["name"] not in pm]
    return matched, unmatched, nyxo_only


def geomean(values):
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def fmt_ms(x):
    if x >= 10:
        return "%.2f" % x
    if x >= 1:
        return "%.3f" % x
    return "%.4f" % x


def write_markdown(path: Path, nyxo_env, py_env, matched, unmatched, nyxo_only, fp_drift, nyxo_rows):
    lines = []
    lines.append("# NYXO vs Python/NumPy AI benchmark comparison")
    lines.append("")
    lines.append("Generated by `benchmarks/ai/compare_results.py` from three independent runs per")
    lines.append("harness (median of the three runs). Both harnesses use identical deterministic")
    lines.append("inputs, float32 precision, shapes, warmup and iteration counts.")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines.append("- NYXO harness: %s/%s, %s logical CPUs, SIMD backend `%s`, AVX=%s AVX2=%s FMA=%s, CUDA available=%s (%s)"
                 % (nyxo_env.get("os"), nyxo_env.get("arch"), nyxo_env.get("logical_cpus"),
                    nyxo_env.get("simd_backend"), nyxo_env.get("cpu_avx"), nyxo_env.get("cpu_avx2"),
                    nyxo_env.get("cpu_fma"), nyxo_env.get("cuda_available"), nyxo_env.get("cuda_reason")))
    lines.append("- Python baseline: Python %s, NumPy %s, %s %s, OPENBLAS_NUM_THREADS=%s, OMP_NUM_THREADS=%s, logical CPUs=%s"
                 % (py_env.get("python_version"), py_env.get("numpy_version"), py_env.get("blas_name"),
                    py_env.get("blas_version"), py_env.get("openblas_num_threads_env"),
                    py_env.get("omp_num_threads_env"), py_env.get("logical_cpus")))
    lines.append("- Build profile: `%s`" % nyxo_env.get("build_profile"))
    lines.append("")
    lines.append("## Matched comparisons")
    lines.append("")
    lines.append("`NumPy/NYXO time` is `python_median_ms / nyxo_median_ms`: values below 1.0 mean")
    lines.append("NumPy/OpenBLAS is faster than NYXO; values above 1.0 mean NYXO is faster.")
    lines.append("")
    lines.append("| Benchmark | Shape | NYXO ms | NumPy ms | NumPy/NYXO time | Verification |")
    lines.append("|---|---|---:|---:|---:|---|")
    for r in matched:
        ver = "PASS" if r["verified"] else "FAIL"
        if r["fingerprint_detail"]:
            d = r["fingerprint_detail"]
            ver += " fp (max abs d_sum=%.2e, abs d_abs_sum=%.2e)" % (
                abs(d["sum"]["diff"]), abs(d["abs_sum"]["diff"]))
        extras = r.get("nyxo_extra") or {}
        if "top_id" in extras:
            ver += " top_id=%s" % extras["top_id"]
        lines.append("| `%s` | %s | %s | %s | %.3f | %s |" % (
            r["name"], r["shape"], fmt_ms(r["nyxo_ms"]), fmt_ms(r["python_ms"]),
            r["time_ratio_python_over_nyxo"], ver))
    lines.append("")
    tensor = [r for r in matched if r["category"] == "tensor_cpu"]
    others = [r for r in matched if r["category"] != "tensor_cpu"]
    if tensor:
        gm = geomean([r["time_ratio_python_over_nyxo"] for r in tensor])
        wins = sum(1 for r in tensor if r["nyxo_faster"])
        lines.append("- Tensor kernel rows: NYXO faster on %d/%d; geomean NumPy/NYXO time ratio %.3f (NumPy faster overall)."
                     % (wins, len(tensor), gm))
    if others:
        gm = geomean([r["time_ratio_python_over_nyxo"] for r in others])
        wins = sum(1 for r in others if r["nyxo_faster"])
        lines.append("- Tokenizer/JSON/vector rows: NYXO faster on %d/%d; geomean NumPy (or CPython json) / NYXO time ratio %.3f."
                     % (wins, len(others), gm))
    lines.append("- All %d matched rows verified: %s." % (
        len(matched), "PASS" if all(r["verified"] for r in matched) else "FAIL"))
    lines.append("")
    if fp_drift:
        worst = max(fp_drift, key=lambda d: d["max_abs_drift"])
        lines.append("Fingerprint determinism across the three runs: worst absolute drift %.3e (`%s`)."
                     % (worst["max_abs_drift"], worst["name"]))
        lines.append("")
    lines.append("## NYXO-only rows (no comparable Python baseline installed offline)")
    lines.append("")
    lines.append("| Benchmark | Shape | NYXO ms (median) | Key metrics |")
    lines.append("|---|---|---:|---|")
    row_map = {r["name"]: r for r in nyxo_rows}
    for name in nyxo_only:
        r = row_map[name]
        extras = []
        if "rate" in r:
            extras.append("%.2f %s" % (r["rate"], r.get("rate_unit", "")))
        for key in ("first_token_ms_avg", "decode_tokens_per_sec", "end_to_end_tokens_per_sec",
                    "per_token_ms", "prefill_ms_avg", "parameters", "kv_cache_peak_bytes",
                    "top_id", "latency_us", "chunks_per_iter"):
            if key in r:
                extras.append("%s=%s" % (key, r[key]))
        lines.append("| `%s` | %s | %s | %s |" % (
            name, r.get("shape", ""), fmt_ms(r["per_iter_ms"]), ", ".join(extras)))
    lines.append("")
    if unmatched:
        lines.append("## Unmatched Python rows")
        lines.append("")
        for r in unmatched:
            lines.append("- `%s`: %s" % (r["name"], r.get("reason")))
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- NumPy rows measure NumPy array operations (OpenBLAS SGEMM/SGEMV for matrix products);")
    lines.append("  NYXO rows measure the dependency-free `nyx_tensor` Rust engine (AVX1 runtime kernel, scalar")
    lines.append("  fallback, tiled multithreaded matmul for large shapes). This is a comparison against an")
    lines.append("  established optimized CPU tensor backend, not just a language-syntax comparison.")
    lines.append("- Python tokenizer row is a pure-Python UTF-8 byte-list round trip because no external")
    lines.append("  tokenizer library (HuggingFace tokenizers / SentencePiece) is installed offline.")
    lines.append("- Python `json` row uses the CPython stdlib C-accelerated `json` module on the same document.")
    lines.append("- Python vector rows use NumPy float64 dot/norm search with ascending-id tie-break and no")
    lines.append("  metadata handling; NYXO rows use `nyx_agents::vector::VectorIndex` (f32 vectors, f64 scoring,")
    lines.append("  per-entry JSON metadata filter/clone). Python numbers are therefore a lower bound on a")
    lines.append("  like-for-like metadata-aware implementation.")
    lines.append("- GPU: not available in this build/host; no GPU results are reported and CPU runs are never")
    lines.append("  labelled as GPU.")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    results_dir = Path(args.results_dir)

    nyxo_runs = load_runs(results_dir, "nyxo", args.runs)
    py_runs = load_runs(results_dir, "python", args.runs)
    nyxo_rows, nyxo_drift = merge_runs(nyxo_runs, "NYXO")
    py_rows, py_drift = merge_runs(py_runs, "Python")

    nyxo_merged = copy.deepcopy(nyxo_runs[0])
    nyxo_merged["aggregation"] = {
        "method": "median of %d independent runs" % args.runs,
        "raw_files": ["raw/run%d_nyxo.json" % i for i in range(1, args.runs + 1)],
    }
    nyxo_merged["benchmarks"] = nyxo_rows
    py_merged = copy.deepcopy(py_runs[0])
    py_merged["aggregation"] = {
        "method": "median of %d independent runs" % args.runs,
        "raw_files": ["raw/run%d_python.json" % i for i in range(1, args.runs + 1)],
    }
    py_merged["benchmarks"] = py_rows

    (results_dir / "nyxo_ai_bench.json").write_text(json.dumps(nyxo_merged, indent=2), encoding="utf-8")
    (results_dir / "python_numpy_bench.json").write_text(json.dumps(py_merged, indent=2), encoding="utf-8")

    matched, unmatched, nyxo_only = compare(nyxo_rows, py_rows)
    all_ok = all(r["verified"] for r in matched) and not unmatched
    summary = {
        "environment": {"nyxo": nyxo_runs[0]["environment"], "python": py_runs[0]["environment"]},
        "runs": args.runs,
        "nyxo_fingerprint_drift": nyxo_drift,
        "python_fingerprint_drift": py_drift,
        "matched": matched,
        "unmatched_python_rows": unmatched,
        "nyxo_only_rows": nyxo_only,
        "all_verified": all_ok,
    }
    (results_dir / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(results_dir / "comparison.md", nyxo_runs[0]["environment"], py_runs[0]["environment"],
                   matched, unmatched, nyxo_only, nyxo_drift + py_drift, nyxo_rows)

    print("%-58s %10s %10s %8s  %s" % ("benchmark", "NYXO ms", "NumPy ms", "py/nyx", "verified"))
    for r in matched:
        print("%-58s %10.4f %10.4f %8.3f  %s" % (
            r["name"], r["nyxo_ms"], r["python_ms"], r["time_ratio_python_over_nyxo"],
            "PASS" if r["verified"] else "FAIL"))
    for d in nyxo_drift + py_drift:
        if d["max_abs_drift"] > 0:
            print("  fingerprint drift %s: %.3e" % (d["name"], d["max_abs_drift"]))
    print("\nall verified: %s" % all_ok)
    if not all_ok:
        for r in matched:
            if not r["verified"]:
                for c in r["checks"]:
                    if not c["passed"]:
                        print("  FAILED %s %s: %s" % (r["name"], c["kind"], c["detail"]))
        for u in unmatched:
            print("  UNMATCHED %s: %s" % (u["name"], u.get("reason")))
        sys.exit(1)


if __name__ == "__main__":
    main()
