#!/usr/bin/env python3
"""Aggregate repeated NYXO/Python benchmark runs, verify outputs, compare and
emit the Mission 2 benchmark manifest.

Reads `results/raw/run{1..N}_nyxo.json` and `results/raw/run{1..N}_python.json`,
pools the per-rep raw timings of all runs per benchmark, checks deterministic
fingerprints, verifies NYXO vs reference outputs, computes the metric triple

    R_t          = T_NYXO / T_ref          (lower is better for NYXO)
    S            = T_ref / T_NYXO = 1/R_t  (speedup of NYXO; > 1 NYXO faster)
    R_throughput = P_NYXO / P_ref          (> 1 NYXO has higher throughput)

with distribution-free 95% CIs for the medians and Mann-Whitney U / Welch
tests for close comparisons, and writes:

  results/nyxo_ai_bench.json         pooled NYXO results
  results/python_numpy_bench.json    pooled Python reference results
  results/comparison.json            machine-readable comparison + checks
  results/comparison.md              human-readable comparison tables
  ../AI_BENCHMARK_MANIFEST.json      full manifest (protocol + measured data +
                                     raw timings + checksums + memory)

Exit code is non-zero if any correctness verification or manifest coverage
check fails.
"""

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Statistics (stdlib only, no scipy dependency)
# ---------------------------------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def variance(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _binom_lower_quantile(n):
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
    """Median, mean, sample std, min/max and distribution-free 95% CI of the
    median (exact order-statistic interval from the binomial distribution for
    n <= 1024, normal approximation above that)."""
    s = sorted(samples)
    n = len(s)
    if n == 0:
        return {"n": 0}
    k = _binom_lower_quantile(n)
    if k is not None and n >= 2 and k < n // 2:
        lo, hi = k, n - 1 - k
        method = "order_statistic_binomial_exact_95pct"
    elif n >= 2:
        k = max(0, int(math.floor(n / 2.0 - 0.98 * math.sqrt(n))))
        k = min(k, n // 2 - 1)
        lo, hi = k, n - 1 - k
        method = "order_statistic_normal_approx_95pct"
    else:
        lo = hi = 0
        method = "none_n1"
    return {
        "n": n,
        "median_ms": round(median(s), 6),
        "mean_ms": round(mean(s), 6),
        "std_ms": round(math.sqrt(variance(s)), 6),
        "min_ms": round(s[0], 6),
        "max_ms": round(s[-1], 6),
        "ci95_low_ms": round(s[lo], 6),
        "ci95_high_ms": round(s[hi], 6),
        "ci95_method": method,
    }


def _normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _average_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U test (normal approximation with tie and
    continuity correction).  Positive `rank_biserial` and positive `z` mean
    samples in `a` tend to be larger than samples in `b`."""
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return None
    combined = list(a) + list(b)
    ranks = _average_ranks(combined)
    r_a = sum(ranks[:na])
    u_a = r_a - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    # Tie correction.
    counts = {}
    for v in combined:
        counts[v] = counts.get(v, 0) + 1
    n = na + nb
    tie_term = sum(c ** 3 - c for c in counts.values())
    var = na * nb / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0:
        return {"u_a": u_a, "z": 0.0, "p_value": 1.0, "rank_biserial": 0.0,
                "method": "mann_whitney_u_normal_approx_tie_corrected"}
    diff = u_a - mu
    z = (diff - 0.5 * (1 if diff > 0 else -1)) / math.sqrt(var)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return {
        "u_a": round(u_a, 3),
        "z": round(z, 4),
        "p_value": round(p, 6),
        "rank_biserial": round(2.0 * u_a / (na * nb) - 1.0, 4),
        "method": "mann_whitney_u_normal_approx_tie_corrected",
    }


def welch_test(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    va, vb = variance(a), variance(b)
    se2 = va / na + vb / nb
    if se2 <= 0:
        return {"t": 0.0, "df": na + nb - 2, "p_value": 1.0, "method": "welch_t_normal_approx_p"}
    t = (mean(a) - mean(b)) / math.sqrt(se2)
    denom = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = (se2 ** 2) / denom if denom > 0 else na + nb - 2
    # n >= 30 per side in practice; normal approximation to Student-t is used
    # and disclosed.  The rank test above is the primary robustness check.
    p = 2.0 * (1.0 - _normal_cdf(abs(t)))
    return {
        "t": round(t, 4),
        "df": round(df, 2),
        "p_value": round(p, 6),
        "mean_diff_ms": round(mean(a) - mean(b), 6),
        "method": "welch_t_normal_approx_p",
    }


# ---------------------------------------------------------------------------
# Loading and pooling
# ---------------------------------------------------------------------------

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


def extra(row, key, default=None):
    if key in row:
        return row[key]
    ex = row.get("extras")
    if isinstance(ex, dict) and key in ex:
        return ex[key]
    return default


def raw_samples(rows):
    """Pool per-rep timings from all runs; fall back to per_iter_ms."""
    pooled = []
    used_raw = True
    for r in rows:
        raw = r.get("raw_timings_ms")
        if isinstance(raw, list) and raw:
            pooled.extend(float(x) for x in raw)
        else:
            used_raw = False
            pooled.append(float(r["per_iter_ms"]))
    return pooled, used_raw


def aggregate_dict(dicts):
    """Median numeric values that differ between runs; keep constants."""
    base = copy.deepcopy(dicts[0])
    for key, first in list(base.items()):
        vals = [d.get(key) for d in dicts]
        if key in ("fingerprint", "warmup", "iters", "flops_per_iter",
                   "raw_timings_ms", "statistics", "process_memory", "reps",
                   "e2e_raw_timings_ms", "e2e_statistics", "program_build_ms_raw",
                   "last_stage_kernel_event_ms_raw"):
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
        samples, used_raw = raw_samples(rows)
        stats = describe_samples(samples)
        # Work performed per timed rep is rate * per_iter_ms.  It is constant
        # across runs (e.g. 1000 ops, 8000 concurrent calls, 24 decode tokens,
        # 240000 tokenizer bytes, 71967 JSON bytes) and lets the pooled rate be
        # recomputed with the correct unit for every row.
        works = [float(r["rate"]) * float(r["per_iter_ms"]) for r in rows]
        work_per_ms = median(works)
        merged_row["raw_timings_ms"] = [round(x, 6) for x in samples]
        merged_row["statistics"] = dict(stats, raw_available=used_raw,
                                        pooled_across_runs=len(runs))
        merged_row["reps"] = len(samples)
        merged_row["per_iter_ms"] = round(stats["median_ms"], 6)
        merged_row["total_ms"] = round(sum(samples), 6)
        if merged_row["per_iter_ms"] > 0 and "rate_unit" in merged_row:
            merged_row["rate"] = round(work_per_ms / merged_row["per_iter_ms"], 6)
        # Process memory: report the peak seen across runs.
        mems = [r.get("process_memory") for r in rows if r.get("process_memory")]
        if mems:
            merged_row["process_memory"] = {
                "working_set_bytes_max": max(m["working_set_bytes"] for m in mems),
                "peak_working_set_bytes_max": max(m["peak_working_set_bytes"] for m in mems),
            }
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
        # Pool per-rep GPU extra timings across runs (host e2e wall time,
        # program build time, final reduction stage event) so their statistics
        # cover every run rather than only run 1.
        for list_key, base_key, stat_key in (
            ("e2e_raw_timings_ms", "e2e", "e2e_statistics"),
            ("program_build_ms_raw", "program_build_ms", None),
            ("last_stage_kernel_event_ms_raw", "last_stage_kernel_event_ms", None),
        ):
            pooled_extra = []
            all_present = True
            for r in rows:
                v = r.get(list_key)
                if isinstance(v, list) and v:
                    pooled_extra.extend(float(x) for x in v)
                else:
                    all_present = False
                    break
            if not all_present or not pooled_extra:
                continue
            merged_row[list_key] = [round(x, 6) for x in pooled_extra]
            est = describe_samples(pooled_extra)
            est["pooled_across_runs"] = len(rows)
            if stat_key is not None:
                est["raw_available"] = True
                merged_row[stat_key] = est
            # Harness key names: e2e_{min,median,max}_ms,
            # program_build_ms_{min,median,max},
            # last_stage_kernel_event_ms_{min,median,max}.
            suffix = "_ms" if base_key == "e2e" else ""
            merged_row["%s_min%s" % (base_key, suffix)] = round(est["min_ms"], 6)
            merged_row["%s_median%s" % (base_key, suffix)] = round(est["median_ms"], 6)
            merged_row["%s_max%s" % (base_key, suffix)] = round(est["max_ms"], 6)
            if base_key == "e2e":
                merged_row["e2e_ci95_low_ms"] = round(est["ci95_low_ms"], 6)
                merged_row["e2e_ci95_high_ms"] = round(est["ci95_high_ms"], 6)
        merged.append(merged_row)
    return merged, fp_drift


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare(nyxo_rows, py_rows, protocol_map):
    nm = {r["name"]: r for r in nyxo_rows}
    pm = {r["name"]: r for r in py_rows}
    results = []
    for name, py in pm.items():
        proto = protocol_map.get(name, {})
        if proto and proto.get("reference_available") is False:
            results.append({
                "name": name,
                "matched": False,
                "reason": "row is protocol NYXO-only (reference_available=false) but a reference row was emitted",
            })
            continue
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
            "NYXO warmup=%d iters=%d; Reference warmup=%d iters=%d"
            % (nx["warmup"], nx["iters"], py["warmup"], py["iters"]),
        )
        # Per-row tolerance comes from the static protocol when present
        # (defaults preserve the original domain-A f32 fingerprint rule).
        tol_spec = proto.get("tolerance") or {}
        rel_tol = float(tol_spec.get("rel", 2e-4))
        abs_floor = float(tol_spec.get("abs_floor", 1e-5))
        fnx, fpy = nx.get("fingerprint"), py.get("fingerprint")
        fp_detail = None
        if fnx and fpy:
            check("numel", fnx["numel"] == fpy["numel"], "NYXO %d, Reference %d" % (fnx["numel"], fpy["numel"]))
            deltas = {}
            fp_ok = True
            for key in ("first", "sum", "abs_sum"):
                a, b = float(fnx[key]), float(fpy[key])
                tol = rel_tol * max(1.0, abs(a), abs(b)) + abs_floor
                d = b - a
                deltas[key] = {"nyxo": a, "reference": b, "diff": d, "tolerance": tol}
                fp_ok = fp_ok and abs(d) <= tol
            check("fingerprint", fp_ok, deltas)
            fp_detail = deltas
        elif (fnx is None) != (fpy is None):
            check("fingerprint", False, "fingerprint present on only one side")

        # Generation rows have no tensor fingerprint on either side; verify
        # the exact generated token sequence and finish reason instead.
        nx_ids, py_ids = extra(nx, "generated_token_ids"), extra(py, "generated_token_ids")
        if nx_ids is not None or py_ids is not None:
            ids_ok = (
                isinstance(nx_ids, list)
                and isinstance(py_ids, list)
                and len(nx_ids) > 0
                and nx_ids == py_ids
            )
            detail = {
                "equal": ids_ok,
                "nyxo_tokens": len(nx_ids) if isinstance(nx_ids, list) else None,
                "reference_tokens": len(py_ids) if isinstance(py_ids, list) else None,
            }
            if isinstance(nx_ids, list) and isinstance(py_ids, list) and nx_ids != py_ids:
                first_diff = next(
                    ({"index": i, "nyxo": a, "reference": b}
                     for i, (a, b) in enumerate(zip(nx_ids, py_ids)) if a != b),
                    None,
                )
                detail["first_difference"] = first_diff
            check("generated_token_ids", ids_ok, detail)
        nx_finish, py_finish = extra(nx, "finish_reason"), extra(py, "finish_reason")
        if nx_finish is not None or py_finish is not None:
            check(
                "finish_reason",
                nx_finish is not None and nx_finish == py_finish,
                "NYXO %r, Reference %r" % (nx_finish, py_finish),
            )
        # A protocol row that declares a numeric-fingerprint tolerance must
        # actually have compared a fingerprint; token rows must have compared
        # a non-empty generated sequence.  This prevents a row from passing on
        # timing/iteration checks alone.
        if tol_spec.get("kind") == "numeric_fingerprint_vs_reference" and not (fnx and fpy):
            check("reference_fingerprint_present", False, "protocol expects a logits fingerprint comparison")
        if tol_spec.get("kind") == "exact_token_ids" and not (nx_ids and py_ids):
            check("generated_token_ids_present", False, "protocol expects generated_token_ids on both sides")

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
        if name.startswith("data."):
            # P9 data engineering rows (domain F): table schema/shape/hash and
            # order-sensitive ids must match exactly on top of the fingerprint.
            required = ("rows", "cols", "out_rows", "out_cols", "column_types")
            missing_keys = [k for k in required
                            if extra(nx, k) is None or extra(py, k) is None]
            check("data_shape_fields_present", not missing_keys,
                  "missing on at least one side: %s" % (missing_keys or "none"))
            for key in ("csv_bytes", "csv_fnv1a", "rows", "cols", "out_rows", "out_cols",
                        "column_types", "head_ids", "tail_ids"):
                a_v, p_v = extra(nx, key), extra(py, key)
                if a_v is not None or p_v is not None:
                    check(key, a_v == p_v, "NYXO %r, Reference %r" % (a_v, p_v))

        t_nyxo = nx["statistics"]["median_ms"]
        t_ref = py["statistics"]["median_ms"]
        R_t = t_nyxo / t_ref
        S = t_ref / t_nyxo
        p_nyxo = nx.get("rate")
        p_ref = py.get("rate")
        R_throughput = (p_nyxo / p_ref) if (p_nyxo and p_ref) else None
        ns = nx.get("raw_timings_ms") or [float(nx["per_iter_ms"])]
        ps = py.get("raw_timings_ms") or [float(py["per_iter_ms"])]
        mw = mann_whitney(ns, ps)
        wt = welch_test(ns, ps)
        close = 0.95 <= S <= 1.05
        if R_throughput is not None:
            check(
                "throughput_consistency",
                abs(R_throughput - 1.0 / R_t) <= 1e-3 * max(1.0, R_throughput),
                "R_throughput=%.6f, 1/R_t=%.6f" % (R_throughput, 1.0 / R_t),
            )
        if mw is not None:
            if mw["p_value"] < 0.05:
                verdict = "NYXO_faster_statistically_significant" if S > 1.0 else "reference_faster_statistically_significant"
            else:
                verdict = "statistically_indistinguishable_at_0.05"
        else:
            verdict = "insufficient_samples_for_test"
        results.append(
            {
                "name": name,
                "id": name,
                "domain": proto.get("domain"),
                "domain_code": proto.get("domain_code"),
                "category": nx.get("category"),
                "matched": True,
                "shape": nx.get("shape"),
                "dtype": nx.get("dtype"),
                "nyxo_ms": t_nyxo,
                "python_ms": t_ref,
                "T_NYXO_ms": t_nyxo,
                "T_ref_ms": t_ref,
                "R_t": round(R_t, 6),
                "S": round(S, 6),
                "P_NYXO": p_nyxo,
                "P_ref": p_ref,
                "rate_unit": nx.get("rate_unit"),
                "R_throughput": round(R_throughput, 6) if R_throughput is not None else None,
                "throughput_inverse_consistent": (
                    abs(R_throughput - 1.0 / R_t) <= 1e-3 * max(1.0, R_throughput)
                    if R_throughput is not None else None
                ),
                "nyxo_faster": R_t < 1.0,
                "close_comparison": close,
                "nyxo_statistics": nx["statistics"],
                "python_statistics": py["statistics"],
                "mann_whitney": mw,
                "welch": wt,
                "verdict": verdict,
                # Deprecated alias kept for older scripts: S = T_ref / T_NYXO.
                "time_ratio_python_over_nyxo": round(S, 6),
                "verified": ok,
                "checks": checks,
                "nyxo_fingerprint": fnx,
                "python_fingerprint": fpy,
                "fingerprint_detail": fp_detail,
                "nyxo_extra": {k: extra(nx, k) for k in
                               ("bytes", "bytes_per_iter", "top_id", "top_score",
                                "generated_token_ids", "finish_reason", "prompt_tokens",
                                "parameters", "engine_quantization", "weight_bytes",
                                "weight_compression_ratio") if extra(nx, k) is not None},
                "python_extra": {k: extra(py, k) for k in
                                 ("bytes", "bytes_per_iter", "top_index", "top_score",
                                  "generated_token_ids", "finish_reason", "prompt_tokens",
                                  "parameters", "engine_quantization", "weight_bytes",
                                  "weight_compression_ratio") if extra(py, k) is not None},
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


def fmt_val(v):
    if isinstance(v, float):
        a = abs(v)
        if a >= 100:
            return "%.1f" % v
        if a >= 1:
            return "%.3f" % v
        if a >= 0.001 or a == 0:
            return "%.5f" % v
        return "%.3e" % v
    return str(v)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def write_markdown(path: Path, nyxo_env, py_env, matched, unmatched, nyxo_only, fp_drift, nyxo_rows, protocol_map,
                   gpu_vs_cpu=None):
    gpu_vs_cpu = gpu_vs_cpu or []
    gpu_only = [n for n in nyxo_only if n.startswith("gpu.")]
    nyxo_only_cpu = [n for n in nyxo_only if not n.startswith("gpu.")]
    lines = []
    lines.append("# NYXO vs Python/NumPy AI benchmark comparison")
    lines.append("")
    lines.append("Generated by `benchmarks/ai/compare_results.py` from three independent runs per")
    lines.append("harness. Raw per-rep timings of all runs are pooled (n = 3 x reps per row: 90 for 30-rep")
    lines.append("rows, 30 for 10-rep rows, 15 for 5-rep rows, as declared per row); the reported time is the")
    lines.append("pooled median with a distribution-free 95% confidence interval for the median. Both")
    lines.append("harnesses use identical deterministic inputs, shapes, precision, warmup and per-rep")
    lines.append("iteration counts (declared per row in `benchmark_protocol.json`).")
    lines.append("")
    lines.append("Metric definitions (unambiguous):")
    lines.append("")
    lines.append("- `T_NYXO`, `T_ref`: pooled median per-iteration wall time in milliseconds.")
    lines.append("- `R_t = T_NYXO / T_ref`: time ratio. `R_t < 1` means NYXO is faster; `R_t > 1` slower.")
    lines.append("- `S = T_ref / T_NYXO = 1 / R_t`: speedup of NYXO over the reference. `S > 1` NYXO faster.")
    lines.append("- `R_throughput = P_NYXO / P_ref`: throughput ratio. `> 1` NYXO has higher throughput.")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines.append("- NYXO harness: %s/%s, %s logical CPUs, SIMD backend `%s`, AVX=%s AVX2=%s FMA=%s, CUDA available=%s (%s)"
                 % (nyxo_env.get("os"), nyxo_env.get("arch"), nyxo_env.get("logical_cpus"),
                    nyxo_env.get("simd_backend"), nyxo_env.get("cpu_avx"), nyxo_env.get("cpu_avx2"),
                    nyxo_env.get("cpu_fma"), nyxo_env.get("cuda_available"), nyxo_env.get("cuda_reason")))
    rustc_line = (nyxo_env.get("rustc_version") or "").splitlines()
    lines.append("- Compiler: %s; build profile `%s` (%s)"
                 % (rustc_line[0] if rustc_line else "unknown", nyxo_env.get("cargo_profile"),
                    nyxo_env.get("cargo_profile_settings")))
    lines.append("- Python baseline: Python %s, NumPy %s, %s %s, OPENBLAS_NUM_THREADS=%s, OMP_NUM_THREADS=%s, logical CPUs=%s"
                 % (py_env.get("python_version"), py_env.get("numpy_version"), py_env.get("blas_name"),
                    py_env.get("blas_version"), py_env.get("openblas_num_threads_env"),
                    py_env.get("omp_num_threads_env"), py_env.get("logical_cpus")))
    if py_env.get("pandas_version"):
        lines.append("- Data reference: pandas %s on CPython %s (NumPy %s) for the five domain F data-processing rows (data.*); both harnesses build identical in-memory inputs (exact csv_bytes/csv_fnv1a checked)."
                     % (py_env.get("pandas_version"), py_env.get("python_version"), py_env.get("numpy_version")))
    if py_env.get("onnxruntime_version"):
        lines.append("- ONNX Runtime model reference: onnxruntime %s, provider `%s` (available: %s), %s; model sha256 `%s`"
                     % (py_env.get("onnxruntime_version"),
                        py_env.get("onnxruntime_reference_provider") or "CPUExecutionProvider",
                        ", ".join(py_env.get("onnxruntime_providers_available") or []),
                        py_env.get("onnxruntime_graph"),
                        py_env.get("onnxruntime_model_sha256")))
        if py_env.get("onnxruntime_session_threads"):
            lines.append("- ONNX Runtime session threads: %s" % py_env.get("onnxruntime_session_threads"))
    if gpu_only:
        dev = next((d for d in (nyxo_env.get("opencl_devices") or []) if d), {})
        lines.append("- GPU backend: OpenCL 1.1 (dynamically loaded runtime), device `%s` (%s, driver %s, %s, %s compute units, %.0f MiB global memory); execution verified by the in-harness device self-test before any GPU row."
                     % (dev.get("name"), dev.get("device_version"), dev.get("driver_version"),
                        dev.get("opencl_c_version"), dev.get("compute_units"),
                        (dev.get("global_memory_bytes") or 0) / (1024.0 * 1024.0)))
        lines.append("- Excluded OpenCL CPU device(s): %s. CUDA: available=%s (%s)"
                     % (", ".join(nyxo_env.get("opencl_excluded_cpu_devices") or []) or "none",
                        nyxo_env.get("cuda_available"), nyxo_env.get("cuda_reason")))
    lines.append("")
    lines.append("## Matched comparisons")
    lines.append("")
    lines.append("| Benchmark | NYXO ms (95% CI) | Ref ms (95% CI) | R_t = T_NYXO/T_ref | S = T_ref/T_NYXO | R_throughput | p (Mann-Whitney) | Verdict | Verification |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for r in matched:
        ver = "PASS" if r["verified"] else "FAIL"
        if r["fingerprint_detail"]:
            d = r["fingerprint_detail"]
            ver += " fp (max |d_sum|=%.2e, |d_abs_sum|=%.2e)" % (
                abs(d["sum"]["diff"]), abs(d["abs_sum"]["diff"]))
        extras = r.get("nyxo_extra") or {}
        if "top_id" in extras:
            ver += " top_id=%s" % extras["top_id"]
        if "generated_token_ids" in extras:
            ver += " tokens=%d" % len(extras["generated_token_ids"])
        if "finish_reason" in extras:
            ver += " finish=%s" % extras["finish_reason"]
        if "engine_quantization" in extras:
            ver += " quant=%s" % extras["engine_quantization"]
        nst, pst = r["nyxo_statistics"], r["python_statistics"]
        lines.append("| `%s` | %s [%s, %s] | %s [%s, %s] | %.3f | %.3f | %s | %.4f | %s%s | %s |" % (
            r["name"], fmt_ms(r["nyxo_ms"]), fmt_ms(nst["ci95_low_ms"]), fmt_ms(nst["ci95_high_ms"]),
            fmt_ms(r["python_ms"]), fmt_ms(pst["ci95_low_ms"]), fmt_ms(pst["ci95_high_ms"]),
            r["R_t"], r["S"],
            ("%.3f" % r["R_throughput"]) if r["R_throughput"] is not None else "n/a",
            r["mann_whitney"]["p_value"] if r["mann_whitney"] else float("nan"),
            r["verdict"], " (close)" if r["close_comparison"] else "", ver))
    lines.append("")
    # Per-domain summary.  Domains are reported separately and never combined
    # into a single score.
    lines.append("## Per-domain summary (no combined score)")
    lines.append("")
    lines.append("| Domain | Matched rows | NYXO wins | NYXO losses | Geomean S (matched) | Geomean R_t | NYXO-only rows (no ratio) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    domain_order = sorted({r.get("domain") for r in matched if r.get("domain")} |
                          {protocol_map.get(n, {}).get("domain") for n in nyxo_only_cpu} - {None})
    for dom in domain_order:
        dm = [r for r in matched if r.get("domain") == dom]
        do = [n for n in nyxo_only_cpu if protocol_map.get(n, {}).get("domain") == dom]
        wins = sum(1 for r in dm if r["nyxo_faster"])
        losses = sum(1 for r in dm if not r["nyxo_faster"])
        if dm:
            gm_s = geomean([r["S"] for r in dm])
            gm_rt = geomean([r["R_t"] for r in dm])
            lines.append("| `%s` | %d | %d | %d | %.3f | %.3f | %d |" % (
                dom, len(dm), wins, losses, gm_s, gm_rt, len(do)))
        else:
            lines.append("| `%s` | 0 | 0 | 0 | n/a | n/a | %d |" % (dom, len(do)))
    lines.append("")
    lines.append("Wins/losses count matched rows with a reference implementation on this host. Rows in the")
    lines.append("NYXO-only column have no reference and are never counted as wins. Domain codes:")
    lines.append("A = numerical computing, B = ML training, C = model inference, D = AI data infrastructure,")
    lines.append("E = agents, F = data engineering. A geomean is only computed inside a domain, never across domains.")
    lines.append("")
    def category_line(title, subset, reference_name):
        nonlocal lines
        if not subset:
            return
        gm = geomean([r["S"] for r in subset])
        wins = sum(1 for r in subset if r["nyxo_faster"])
        lines.append("- %s: NYXO faster on %d/%d; geometric mean S = %.3f, geometric mean R_t = %.3f (vs %s)."
                     % (title, wins, len(subset), gm, 1.0 / gm, reference_name))

    category_line("Tensor kernel rows (domain A)",
                  [r for r in matched if r.get("category") == "tensor_cpu"], "NumPy/OpenBLAS")
    category_line("Quantized matmul rows (domain A)",
                  [r for r in matched if r.get("category") == "quantized_kernel"],
                  "NumPy dequantize + OpenBLAS SGEMM; NYXO fused kernel dequantizes per call")
    category_line("Fused attention rows (domain A)",
                  [r for r in matched if r.get("category") == "attention_kernel"],
                  "materialised NumPy causal GQA reference (NYXO kernel is not FlashAttention)")
    category_line("Model inference rows (domain C)",
                  [r for r in matched if r.get("domain") == "C_model_inference"],
                  "ONNX Runtime 1.30.0 CPU on the exported checkpoint graph")
    category_line("Data infrastructure rows (domain D)",
                  [r for r in matched if r.get("domain") == "D_ai_data_infrastructure"],
                  "Python stdlib/NumPy baseline")
    category_line("Data processing rows (domain F)",
                  [r for r in matched if r.get("category") == "data_processing"],
                  "pandas 3.0.5 (C parser / Cython groupby / NumPy sort and merge)")
    other_cats = [
        r for r in matched
        if r.get("category") not in ("tensor_cpu", "quantized_kernel", "attention_kernel", "data_processing")
        and r.get("domain") not in ("C_model_inference", "D_ai_data_infrastructure")
    ]
    category_line("Other matched rows", other_cats, "Python baseline")
    lines.append("- All %d matched rows verified: %s." % (
        len(matched), "PASS" if all(r["verified"] for r in matched) else "FAIL"))
    lines.append("")
    if fp_drift:
        worst = max(fp_drift, key=lambda d: d["max_abs_drift"])
        lines.append("Fingerprint determinism across the three runs: worst absolute drift %.3e (`%s`)."
                     % (worst["max_abs_drift"], worst["name"]))
        lines.append("")
    lines.append("## NYXO-only rows (no reference implementation available on this host)")
    lines.append("")
    lines.append("These rows are single-host NYXO measurements and are reported without any win/loss")
    lines.append("ratio. Domains are never combined into one score.")
    lines.append("")
    lines.append("| Benchmark | Shape | NYXO ms (95% CI) | Key metrics |")
    lines.append("|---|---|---:|---|")
    row_map = {r["name"]: r for r in nyxo_rows}
    for name in nyxo_only_cpu:
        r = row_map[name]
        st = r["statistics"]
        extras = []
        if "rate" in r:
            extras.append("%.2f %s" % (r["rate"], r.get("rate_unit", "")))
        for key in ("first_token_ms_avg", "decode_tokens_per_sec", "end_to_end_tokens_per_sec",
                    "per_token_ms", "prefill_ms_avg", "parameters", "kv_cache_peak_bytes",
                    "top_id", "top_score", "latency_us", "loss_first_measured", "loss_last_measured",
                    "vectors", "matching_vectors", "m", "ef_search", "ann_recall_at_10",
                    "ann_filtered_recall_at_10", "file_bytes", "live_vectors_after",
                    "nodes_after", "tombstones_after", "events_per_iter", "deltas_per_iter",
                    "workers", "calls_per_iter", "ann_persistence_mismatches",
                    "ann_update_errors", "sse_decode_mismatches", "tool_batch_mismatches",
                    "engine_quantization", "weight_bytes", "f32_weight_bytes",
                    "weight_compression_ratio", "linear_parameters",
                    "max_abs_diff_vs_f32_engine", "self_check_max_abs_diff_bound",
                    "self_verified", "max_abs_diff_vs_module_forward",
                    "gradcheck_checked_elements", "gradcheck_max_abs_error",
                    "gradcheck_failed_elements", "lora_parameters", "lora_modules",
                    "loss_abs_diff_vs_reference", "grad_norm_abs_diff_vs_reference",
                    "max_abs_weight_diff_vs_reference", "checkpoint_weights_max_abs_diff",
                    "checkpoint_optimizer_max_abs_diff", "dropout_state_restored",
                    "checkpoint_bytes", "optimizer_steps", "training_loss"):
            val = extra(r, key)
            if val is not None:
                extras.append("%s=%s" % (key, fmt_val(val) if not isinstance(val, bool) else str(val).lower()))
        lines.append("| `%s` | %s | %s [%s, %s] | %s |" % (
            name, r.get("shape", ""), fmt_ms(st["median_ms"]), fmt_ms(st["ci95_low_ms"]),
            fmt_ms(st["ci95_high_ms"]), ", ".join(extras)))
    lines.append("")
    if gpu_only:
        lines.append("## Real GPU results (OpenCL, NYXO-only rows)")
        lines.append("")
        lines.append("These rows ran on the real OpenCL GPU device after `GpuContext::verify_execution()` passed")
        lines.append("on the device; every row's output was downloaded and compared against the native CPU result")
        lines.append("(`result_verified=true` in the manifest). No reference GPU framework (PyTorch/CuPy) is installed")
        lines.append("on this host, so GPU rows are reported without any win/loss ratio against an external reference.")
        lines.append("`Device ms` is the OpenCL event profiling duration of the kernel/transfer; `Host e2e ms` is the")
        lines.append("host wall time from enqueue to completion of the same command (`e2e_*` extras, pooled across runs).")
        lines.append("")
        lines.append("| Benchmark | Device ms (95% CI) | Host e2e ms (95% CI) | Rate | Verified | Timing source |")
        lines.append("|---|---:|---:|---:|---|---|")
        for name in gpu_only:
            r = row_map[name]
            st = r["statistics"]
            e2e_st = r.get("e2e_statistics") or (r.get("statistics") if "e2e_median_ms" not in r else None)
            if e2e_st and "ci95_low_ms" in e2e_st:
                e2e_txt = "%s [%s, %s]" % (fmt_ms(e2e_st["median_ms"]), fmt_ms(e2e_st["ci95_low_ms"]),
                                          fmt_ms(e2e_st["ci95_high_ms"]))
            else:
                e2e_txt = "n/a" if r.get("e2e_median_ms") is None else fmt_ms(float(r["e2e_median_ms"]))
            verified = r.get("result_verified")
            if verified is None:
                verified = r.get("roundtrip_exact")
            if verified is None:
                # Startup rows: the context was only counted after the device
                # self-test executed and passed on the GPU.
                verified = r.get("execution_verified") is True
            ts = r.get("timing_source") or ""
            ts_short = "host wall clock" if ts.startswith("host_wall_clock") else (
                "OpenCL event profiling" if ts.startswith("opencl_event_profiling") else ts)
            lines.append("| `%s` | %s [%s, %s] | %s | %s %s | %s | %s |" % (
                name, fmt_ms(st["median_ms"]), fmt_ms(st["ci95_low_ms"]), fmt_ms(st["ci95_high_ms"]),
                e2e_txt, fmt_val(r.get("rate", 0.0)), r.get("rate_unit", ""),
                "PASS" if verified else "FAIL", ts_short))
        lines.append("")
        if gpu_vs_cpu:
            lines.append("### NYXO GPU vs NYXO CPU on identical workloads (informational, not an external win/loss)")
            lines.append("")
            lines.append("CPU numbers are the pooled medians of the matching CPU rows from the same runs; GPU numbers")
            lines.append("are the device event time (kernel) and the host end-to-end time of the same GPU row.")
            lines.append("")
            lines.append("| GPU row | CPU row | GPU kernel ms | GPU host e2e ms | NYXO CPU ms | S_cpu/gpu_kernel | S_cpu/gpu_e2e | GPU faster (kernel) | GPU faster (e2e) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---|---|")
            for g in gpu_vs_cpu:
                lines.append("| `%s` | `%s` | %s | %s | %s | %.3f | %.3f | %s | %s |" % (
                    g["gpu_id"], g["cpu_id"], fmt_ms(g["gpu_kernel_ms"]), fmt_ms(g["gpu_host_e2e_ms"]),
                    fmt_ms(g["cpu_ms"]), g["S_cpu_over_gpu_kernel"], g["S_cpu_over_gpu_e2e"],
                    "yes" if g["gpu_faster_kernel"] else "no",
                    "yes" if g["gpu_faster_e2e"] else "no"))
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
    lines.append("  fallback, packed-B tiled multithreaded matmul with a persistent thread pool). This is a")
    lines.append("  comparison against an established optimized CPU tensor backend, not a language-syntax comparison.")
    lines.append("- Statistical tests: two-sided Mann-Whitney U (normal approximation with tie and continuity")
    lines.append("  correction) is primary because timing samples are right-skewed; Welch's t-test (normal-approx")
    lines.append("  p) is reported alongside. Comparisons with 0.95 <= S <= 1.05 are flagged `close`; a p-value")
    lines.append("  >= 0.05 with S in that band is reported as statistically indistinguishable.")
    lines.append("- Python tokenizer row is a pure-Python UTF-8 byte-list round trip because no external")
    lines.append("  tokenizer library (HuggingFace tokenizers / SentencePiece) is installed offline.")
    lines.append("- Python `json` row uses the CPython stdlib C-accelerated `json` module on the same document.")
    lines.append("- Python vector rows use NumPy float64 dot/norm search with ascending-id tie-break and no")
    lines.append("  metadata handling; NYXO rows use `nyx_agents::vector::VectorIndex` (f32 vectors, f64 scoring,")
    lines.append("  per-entry JSON metadata filter/clone). Python numbers are therefore a lower bound on a")
    lines.append("  like-for-like metadata-aware implementation.")
    lines.append("- Quantized matmul rows (domain A): NYXO runs the fused `nyx_nn::quant::quantized_matmul` kernel,")
    lines.append("  which reads packed quantized weights and dequantizes them inside every timed call. Since protocol")
    lines.append("  2.4 the kernel is hybrid: for M>=8 and every full 16-column panel it dequantises the panel once")
    lines.append("  into 16-column-major f32 scratch (no row-major f32 weight copy) and calls the AVX1 4x16 GEMM")
    lines.append("  microkernel over 16-row task bands; small batches and column tails accumulate directly from the")
    lines.append("  packed weights. The Python reference mirrors the exact quantization rules (float32, ties")
    lines.append("  half-away-from-zero, per-channel / per-tensor affine / group-32 layouts) once before timing and")
    lines.append("  then runs OpenBLAS SGEMM on the pre-dequantized f32 weight. The fingerprint check verifies")
    lines.append("  numerical equivalence of the quantization and matmul result, not equal work: this is not an")
    lines.append("  apples-to-apples SGEMM comparison (NYXO still unpacks quantized storage every call) and NYXO's")
    lines.append("  losses on these rows are reported as measured.")
    lines.append("- Multimodal preprocessing rows (domain D, protocol 2.4): `media.image.decode_png_1024x768` compares")
    lines.append("  the dependency-free `nyx_media::Image::decode_png` (CRC-verified chunks, full DEFLATE inflate,")
    lines.append("  scanline unfiltering) with Pillow 12.3.0 on the same committed 1024x768 PNG fixture; fingerprints are")
    lines.append("  exact. `media.image.resize_1024x768_to_256x192` compares `Image::resize_bilinear` with a NumPy mirror")
    lines.append("  of the identical documented bilinear formula (half-pixel centres, clamp-to-edge, f32 weights, round")
    lines.append("  half away from zero); fingerprints are exact. `media.audio.logmel_10s_16k_80mel` compares")
    lines.append("  `nyx_media::log_mel_spectrogram` (f32 symmetric Hann, radix-2 FFT, power spectrum, HTK mel filterbank,")
    lines.append("  ln floor 1e-10) with NumPy float64 rfft + matrix product on the same decoded 16 kHz PCM16 fixture")
    lines.append("  (tolerance 1e-3 relative + 1e-2 absolute for f32-vs-f64 rounding). `media.image.encode_png_256x192`")
    lines.append("  compares `Image::encode_png` (filter-0 scanlines, stored-block zlib, CRC-32 chunks) with NumPy +")
    lines.append("  `zlib.compress(raw, 0)`; both outputs are valid PNGs of identical length on the fixture, byte")
    lines.append("  fingerprints are compared at 1e-3 relative because stored-block split boundaries may differ, and")
    lines.append("  each side verifies its output decodes back to the input pixels. Decode/encode/audio timings are")
    lines.append("  single-threaded on the NYXO side and the reference side is CPython + C libraries; losses are reported")
    lines.append("  honestly.")
    lines.append("- P9 data engineering rows (domain F, protocol 2.5): `data.*` compare the dependency-free")
    lines.append("  `nyx_data` columnar engine (RFC 4180 CSV parser with type inference and byte-arena string")
    lines.append("  columns, typed mask filters, hash group-by with f64/i64 accumulators, multi-key sort, hash join)")
    lines.append("  against pandas 3.0.5 on the identical in-memory 200,000-row CSV (8,176,974 bytes; exact")
    lines.append("  `csv_bytes` and FNV-1a 64 hash checked on both sides) and identical 20,000-row lookup table.")
    lines.append("  Parse/build of the input table is excluded from the filter/group/sort/join timings on both")
    lines.append("  sides. Table fingerprints (row-major per-cell sum) are verified at rel=1e-9 + abs_floor=1e-5")
    lines.append("  for read/filter/sort/join and rel=1e-7 + abs_floor=1e-6 for group-by (float64 summation order")
    lines.append("  differs); row/column counts, schema strings, csv hash and order-sensitive head/tail ids are")
    lines.append("  checked for exact equality. The NYXO side is single-threaded; losses are reported honestly.")
    lines.append("- Fused attention row (domain A): NYXO runs a real single-pass online-softmax CPU GQA kernel")
    lines.append("  (`nyx_nn::attention::fused_attention`) with causal bound; it is explicitly NOT FlashAttention.")
    lines.append("  The Python reference is a materialised causal GQA implementation (scores, mask, softmax, P@V via")
    lines.append("  batched OpenBLAS GEMMs). The timing gap includes the reference's score-matrix materialisation and")
    lines.append("  is not a claim of beating FlashAttention.")
    lines.append("- P6 ANN rows (domain D, NYXO-only; FAISS/hnswlib unavailable): `nyx_agents::ann::AnnIndex` is a")
    lines.append("  deterministic HNSW graph (M=16, ef_construction=200, ef_search=64) with tombstoned deletes,")
    lines.append("  metadata filters evaluated on collected nodes, batch queries, strict graph validation on load")
    lines.append("  and JSON persistence (`nyxo.ann_index.v1`). Recall@10 is measured against NYXO's own exact")
    lines.append("  VectorIndex over 32 held-out queries (self-check >= 0.95); the persistence row uses a 128-vector")
    lines.append("  index because nyx_json save+load dominates at 2,048 vectors. These rows have no external")
    lines.append("  ANN baseline and never count as wins/losses.")
    lines.append("- P6 SSE row (domain C, NYXO-only): `OpenAiStreamDecoder`/`SseParser` decode a deterministic")
    lines.append("  128-delta OpenAI chat-completion stream fed in 97-byte chunks (events split across chunks),")
    lines.append("  verified for exact content, event count, finish_reason and model; no network or provider is")
    lines.append("  involved and no external decoder baseline exists on this host.")
    lines.append("- P6 tool-batch rows (domain E, NYXO-only): `Agent::run` executes 8 tool calls that each sleep")
    lines.append("  2 ms sequentially (max_parallel_tools=1) or as two groups of 4 on scoped worker threads")
    lines.append("  (max_parallel_tools=4), with results/records/events verified in input order. The ~2x wall-time")
    lines.append("  difference is sleep-bound scheduling, not a CPU throughput claim; no external agent framework")
    lines.append("  baseline exists on this host.")
    lines.append("- P5 training rows (domain B, NYXO-only): `gradcheck.*` run the public finite-difference checker")
    lines.append("  (`nyx_autograd::gradcheck`) with explicit f64 tolerances; `trainer.grad_accum.*` verifies the partial")
    lines.append("  final accumulation group against a manual full-batch-mean reference; `trainer.checkpoint_roundtrip.*`")
    lines.append("  verifies exact weight/optimizer state and dropout seed/counter restore; LoRA training step reports")
    lines.append("  adapter-only optimization. All are self-checked by protocol-declared bounds and never count as wins.")
    lines.append("- Mixed-precision training (AMP, fp16/bf16 compute, loss scaling) is NOT implemented or verified; the")
    lines.append("  Trainer rejects non-F32 models explicitly and no mixed-precision row is reported.")
    lines.append("- Model rows (domain C): ONNX Runtime 1.30.0 CPUExecutionProvider executes an ONNX graph (IR 7,")
    lines.append("  opset 17) hand-encoded by `benchmarks/ai/onnx_graph.py` from the Safetensors checkpoint exported by")
    lines.append("  `nyx_ai_bench --export-model` (PyTorch, transformers and `onnx` Python packages are not installed).")
    lines.append("  The reference uses the same weights/inputs/greedy loop. NYXO's GELU uses the A&S 7.1.26 erf")
    lines.append("  approximation whereas ORT uses exact erf, hence logits differ by ~1e-5..1e-4; fingerprints are")
    lines.append("  checked with a 2e-4 relative + 1e-5 absolute floor and greedy token ids/finish_reason exactly.")
    lines.append("- Engine rows: `model.engine.*` measure the plain-tensor `nyx_nn::infer::CausalLMEngine` (no autograd")
    lines.append("  tape, fused attention, same ORT reference and identical inputs as their `model.*` counterparts).")
    lines.append("- Quantized model rows `model.quant.*` are NYXO-only (no external quantized runtime was executed on")
    lines.append("  this host): INT8 per-channel-symmetric and INT4 group-32 symmetric weight-only engines, self-checked")
    lines.append("  against the NYXO f32 engine on identical inputs with pre-registered max-abs-diff bounds (0.05 and 0.5).")
    lines.append("  Weight compression covers the 7 linear layers only (229,376 of 295,552 parameters); embeddings, tied")
    lines.append("  LM head and norms remain f32. Lossy quantization error is reported, and these rows never count as")
    lines.append("  wins or losses.")
    lines.append("- All model rows use the same tiny randomly initialised CausalLM (295,552 parameters, seed 7) for")
    lines.append("  numerical verification and timing only; these numbers say nothing about language quality.")
    if gpu_only:
        lines.append("- GPU rows executed real OpenCL kernels on the device named in the Environment section; the")
        lines.append("  CPU-only OpenCL device (Intel CPU runtime) was excluded and never used. GPU startup/compilation")
        lines.append("  (`gpu.startup.*`), host/device transfers (`gpu.transfer.*`), device kernel time and host e2e")
        lines.append("  time are separate rows/columns. `gpu.reduction.sum_1M_f32` is a two-launch op, so its headline")
        lines.append("  is the host wall time of the complete op. The attention kernel is a simple fused online-softmax")
        lines.append("  kernel and is not FlashAttention. CPU rows never include GPU numbers and CPU rows are never")
        lines.append("  labelled as GPU.")
    else:
        lines.append("- GPU: no OpenCL GPU device executed in this run (%s); no GPU results are reported and CPU"
                     % (nyxo_env.get("opencl_reason") or "unavailable"))
        lines.append("  runs are never labelled as GPU.")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def load_protocol(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, {b["id"]: b for b in data["benchmarks"]}


def sha256_json(obj):
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def gpu_device_summary(nyxo_env):
    devs = nyxo_env.get("opencl_devices")
    if isinstance(devs, list) and devs and isinstance(devs[0], dict):
        d = devs[0]
        return {
            "name": d.get("name"),
            "platform": d.get("platform"),
            "vendor": d.get("vendor"),
            "driver_version": d.get("driver_version"),
            "device_version": d.get("device_version"),
            "opencl_c_version": d.get("opencl_c_version"),
            "compute_units": d.get("compute_units"),
            "max_clock_mhz": d.get("max_clock_mhz"),
            "max_work_group_size": d.get("max_work_group_size"),
            "global_memory_bytes": d.get("global_memory_bytes"),
            "local_memory_bytes": d.get("local_memory_bytes"),
            "address_bits": d.get("address_bits"),
        }
    return None


def hardware_section(nyxo_env, py_env, gpu_rows_count=0):
    gpu_dev = gpu_device_summary(nyxo_env) if gpu_rows_count else None
    if gpu_rows_count:
        note = ("GPU rows were executed on a real OpenCL GPU device (verified by the in-harness device self-test "
                "before any GPU row); CPU rows ran on the CPU. No CPU row is labelled as GPU.")
    else:
        note = "All benchmark rows are CPU-only. No GPU execution was performed or claimed."
    return {
        "host_os": nyxo_env.get("os"),
        "host_arch": nyxo_env.get("arch"),
        "logical_cpus": nyxo_env.get("logical_cpus"),
        "numa": "single socket (not probed)",
        "cpu_isa_detected": {
            "sse2": nyxo_env.get("cpu_sse2"),
            "sse4_1": nyxo_env.get("cpu_sse4_1"),
            "sse4_2": nyxo_env.get("cpu_sse4_2"),
            "avx": nyxo_env.get("cpu_avx"),
            "avx2": nyxo_env.get("cpu_avx2"),
            "fma": nyxo_env.get("cpu_fma"),
            "neon": nyxo_env.get("cpu_neon"),
        },
        "nyxo_simd_backend": nyxo_env.get("simd_backend"),
        "gpu_backend": nyxo_env.get("gpu_backend"),
        "gpu_opencl_available": nyxo_env.get("opencl_available"),
        "gpu_opencl_reason": nyxo_env.get("opencl_reason"),
        "gpu_opencl_platforms": nyxo_env.get("opencl_platforms"),
        "gpu_opencl_devices": nyxo_env.get("opencl_devices"),
        "gpu_opencl_excluded_cpu_devices": nyxo_env.get("opencl_excluded_cpu_devices"),
        "gpu_cuda_available": nyxo_env.get("cuda_available"),
        "gpu_cuda_reason": nyxo_env.get("cuda_reason"),
        "gpu_cuda_driver_loaded": nyxo_env.get("cuda_driver_loaded"),
        "gpu_cuda_driver_version": nyxo_env.get("cuda_driver_version"),
        "gpu_devices_used": 1 if gpu_rows_count else 0,
        "gpu_device_used": gpu_dev,
        "note": note,
        "platform_detail": py_env.get("platform"),
        "reference_blas": "%s %s" % (py_env.get("blas_name"), py_env.get("blas_version")),
    }


def compiler_section(nyxo_env, py_env):
    return {
        "rustc_version": nyxo_env.get("rustc_version"),
        "cargo_version": nyxo_env.get("cargo_version"),
        "build_profile": nyxo_env.get("build_profile"),
        "profile_settings": nyxo_env.get("cargo_profile_settings"),
        "rustflags_env": nyxo_env.get("rustflags_env"),
        "target": "%s-%s" % (nyxo_env.get("arch"), nyxo_env.get("os")),
        "nyx_tensor_threads_effective": nyxo_env.get("nyx_tensor_threads"),
        "nyx_num_threads_env": nyxo_env.get("nyx_num_threads_env"),
        "reference_python_version": py_env.get("python_version"),
        "reference_numpy_version": py_env.get("numpy_version"),
        "reference_openblas_threads_env": py_env.get("openblas_num_threads_env"),
        "reference_omp_threads_env": py_env.get("omp_num_threads_env"),
        "reference_onnxruntime_version": py_env.get("onnxruntime_version"),
        "reference_onnxruntime_providers_available": py_env.get("onnxruntime_providers_available"),
        "reference_onnxruntime_reference_provider": py_env.get("onnxruntime_reference_provider"),
        "reference_onnxruntime_session_providers": py_env.get("onnxruntime_session_providers"),
        "reference_onnxruntime_graph": py_env.get("onnxruntime_graph"),
        "reference_onnxruntime_model_sha256": py_env.get("onnxruntime_model_sha256"),
        "reference_onnxruntime_model_bytes": py_env.get("onnxruntime_model_bytes"),
        "reference_onnxruntime_model_source": py_env.get("onnxruntime_model_source"),
        "reference_onnxruntime_session_threads": py_env.get("onnxruntime_session_threads"),
    }


GPU_CPU_DEFAULT_BACKEND = "CPU / nyx_tensor native kernels (runtime-dispatched, thread pool); no GPU"


def build_manifest(protocol_doc, protocol_map, matched, nyxo_rows, py_rows, nyxo_env, py_env, runs,
                   gpu_vs_cpu=None):
    gpu_vs_cpu = gpu_vs_cpu or []
    matched_map = {r["name"]: r for r in matched}
    nyxo_map = {r["name"]: r for r in nyxo_rows}
    py_map = {r["name"]: r for r in py_rows}
    gpu_rows = [r for r in nyxo_rows if r["name"].startswith("gpu.")]
    gpu_executed = len(gpu_rows) > 0
    opencl_available = bool(nyxo_env.get("opencl_available"))
    entries = []
    missing = []
    gpu_skipped = []
    missing_reference = [
        rid for rid, p in protocol_map.items()
        if p.get("reference_available") and rid in nyxo_map and rid not in py_map
    ]
    self_check_failures = []
    detail_keys = (
        "parameters", "linear_parameters", "tokens_per_iter", "forwards_per_sec",
        "prompt_tokens", "logits_numel", "generated_tokens_avg", "engine_quantization",
        "quantization", "weight_bytes", "f32_weight_bytes", "weight_bytes_quantized",
        "weight_bytes_f32", "weight_compression_ratio", "working_set_bytes_estimate",
        "self_verified", "max_abs_diff_vs_f32_engine", "self_check_max_abs_diff_bound",
        "max_abs_diff_vs_module_forward", "context_tokens", "steps_per_iter",
        "prefill_ms_avg", "first_token_ms_avg", "decode_ms_avg", "decode_tokens_per_sec",
        "end_to_end_tokens_per_sec", "kv_cache_bytes_final", "kv_cache_peak_bytes",
        "generated_token_ids", "finish_reason",
        "gradcheck_checked_elements", "gradcheck_total_elements", "gradcheck_failed_elements",
        "gradcheck_max_abs_error", "gradcheck_max_rel_error", "gradcheck_eps",
        "gradcheck_atol", "gradcheck_rtol", "gradcheck_max_elements_per_input",
        "lora_parameters", "lora_modules", "lora_rank",
        "micro_batches", "optimizer_steps", "training_loss",
        "loss_abs_diff_vs_reference", "grad_norm_abs_diff_vs_reference",
        "max_abs_weight_diff_vs_reference",
        "checkpoint_weights_max_abs_diff", "checkpoint_optimizer_max_abs_diff",
        "dropout_state_restored", "dropout_sites", "checkpoint_bytes",
        # P6 rows: ANN search/mutations/persistence, SSE decode, agent tool batches.
        "ann_build_ms", "ann_queries", "ann_recall_at_10", "ann_recall_at_10_error",
        "ann_recall_self_check_bound", "ann_filtered_recall_at_10",
        "ann_filtered_recall_at_10_error", "ann_filtered_recall_self_check_bound",
        "ann_persistence_mismatches", "ann_update_errors", "persistence_format",
        "file_bytes", "vectors", "dim", "matching_vectors", "m", "ef_construction",
        "ef_search", "queries_per_iter", "per_query_us", "mutations_per_iter",
        "live_vectors", "live_vectors_after", "nodes_after", "tombstones_after",
        "input_bytes", "chunk_bytes", "deltas_per_iter", "events_per_iter",
        "output_bytes", "mb_per_sec", "sse_decode_mismatches", "workers",
        "calls_per_iter", "calls", "sleep_ms_per_call", "tool_batch_mismatches",
        "latency_us", "top_id", "top_score",
        # P7/P8 rows: tokenizer/JSON/vector extras and media preprocessing.
        "bytes_per_iter", "compressed_bytes", "raw_bytes", "width", "height",
        "channels", "frames", "n_fft", "hop", "n_mels", "samples",
        "out_width", "out_height", "encoded_bytes", "roundtrip_verified",
        # P9 data engineering rows (domain F).
        "csv_bytes", "csv_fnv1a", "rows", "cols", "out_rows", "out_cols",
        "column_types", "head_ids", "tail_ids",
    )
    for row_id, proto in protocol_map.items():
        nx = nyxo_map.get(row_id)
        py = py_map.get(row_id)
        m = matched_map.get(row_id)
        if nx is None:
            if proto.get("requires_gpu") and not opencl_available:
                gpu_skipped.append(row_id)
            else:
                missing.append(row_id)
            continue
        is_gpu = proto.get("execution_backend") == "opencl" or row_id.startswith("gpu.")
        if is_gpu and nx.get("execution_verified") is not True:
            missing.append(row_id)
            continue
        st_nx = nx["statistics"]

        # Protocol-declared self-checks (used for NYXO-only rows such as the
        # weight-only quantized models that have no external reference
        # runtime).  Failure makes the whole run fail.
        self_check_result = None
        sc = proto.get("self_check")
        if sc:
            metric = sc.get("metric")
            bound = float(sc.get("bound"))
            value = extra(nx, metric)
            flag = extra(nx, "self_verified")
            reported_bound = extra(nx, "self_check_max_abs_diff_bound")
            value_ok = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and 0.0 <= float(value) <= bound
            )
            bound_ok = (
                reported_bound is None
                or abs(float(reported_bound) - bound) <= 1e-12
            )
            flag_ok = (flag is True) if sc.get("require_self_verified", True) else True
            passed = bool(value_ok and bound_ok and flag_ok)
            self_check_result = {
                "metric": metric,
                "value": value,
                "bound": bound,
                "reported_bound": reported_bound,
                "self_verified": flag,
                "passed": passed,
                "method": sc.get("method")
                or "pre-registered self-check against the NYXO f32 engine on identical inputs (NYXO-only row, not an external win/loss)",
            }
            if not passed:
                self_check_failures.append({"id": row_id, "detail": self_check_result})

        entry = {
            "id": row_id,
            "domain": proto["domain"],
            "category": nx.get("category"),
            "workload": proto["workload"],
            "shape": nx.get("shape"),
            "framework": {
                "nyxo": proto["framework_nyxo"],
                "reference": proto["framework_reference"],
                "reference_note": proto.get("framework_reference_note"),
            },
            "backend": {
                "nyxo": proto.get("backend_nyxo", GPU_CPU_DEFAULT_BACKEND),
                "execution": "gpu_opencl" if is_gpu else "cpu",
                "reference": proto["backend_reference"],
            },
            "hardware": {
                "cpu_logical": nyxo_env.get("logical_cpus"),
                "simd_backend": nyxo_env.get("simd_backend"),
                "avx": nyxo_env.get("cpu_avx"),
                "avx2": nyxo_env.get("cpu_avx2"),
                "fma": nyxo_env.get("cpu_fma"),
                "gpu": (
                    "%s (%s; %s; driver %s; %s compute units; %s MiB global memory; execution verified by device self-test)"
                    % (nx.get("device"), nx.get("platform"), nx.get("device_version"),
                       nx.get("driver_version"), nx.get("compute_units"),
                       int((nx.get("global_memory_bytes") or 0) / (1024 * 1024)))
                    if is_gpu else "none used"
                ),
                "gpu_device": gpu_device_summary(nyxo_env) if is_gpu else None,
            },
            "dims": proto["dims"],
            "dtype": proto["dtype"],
            "precision": proto["precision"],
            "batch": proto["batch"],
            "algorithm": proto["algorithm"],
            "threads": {
                "nyxo_policy": proto["threads_nyxo"],
                "nyxo_env": nyxo_env.get("nyx_num_threads_env"),
                "reference_policy": proto["threads_reference"],
                "reference_openblas_env": py_env.get("openblas_num_threads_env"),
                "reference_omp_env": py_env.get("omp_num_threads_env"),
            },
            "compiler_config": compiler_section(nyxo_env, py_env),
            "warmup_per_run": nx.get("warmup"),
            "reps_per_run": nx.get("iters"),
            "runs": runs,
            "total_reps_pooled_nyxo": st_nx["n"],
            "expected_output": {
                "description": proto["expected_output"],
                "nyxo_fingerprint": nx.get("fingerprint"),
                "reference_fingerprint": py.get("fingerprint") if py else None,
                "nyxo_generated_token_ids": extra(nx, "generated_token_ids"),
                "reference_generated_token_ids": extra(py, "generated_token_ids") if py else None,
            },
            "tolerance": proto["tolerance"],
            "self_check": self_check_result,
            "details": {
                "nyxo": {k: extra(nx, k) for k in detail_keys if extra(nx, k) is not None},
                "reference": {k: extra(py, k) for k in detail_keys if extra(py, k) is not None} if py else None,
            },
            "raw_timings_ms": {
                "nyxo": nx.get("raw_timings_ms"),
                "reference": py.get("raw_timings_ms") if py else None,
            },
            "statistics": {
                "nyxo": st_nx,
                "reference": py["statistics"] if py else None,
            },
            "memory": {
                "working_set_bytes_estimate_inputs_outputs": proto.get("memory_bytes_estimate"),
                "nyxo_process_memory": nx.get("process_memory"),
                "reference_process_memory": py.get("process_memory") if py else None,
                "kv_cache_bytes_final": extra(nx, "kv_cache_bytes_final") or extra(nx, "kv_cache_peak_bytes"),
                "weight_bytes": extra(nx, "weight_bytes"),
                "f32_weight_bytes": extra(nx, "f32_weight_bytes"),
                "weight_bytes_quantized": extra(nx, "weight_bytes_quantized"),
                "weight_bytes_f32": extra(nx, "weight_bytes_f32"),
                "weight_compression_ratio": extra(nx, "weight_compression_ratio"),
                "working_set_bytes_estimate": extra(nx, "working_set_bytes_estimate"),
                "quantization": extra(nx, "quantization") or extra(nx, "engine_quantization"),
            },
            "throughput": {
                "nyxo_rate": nx.get("rate"),
                "nyxo_unit": nx.get("rate_unit"),
                "reference_rate": py.get("rate") if py else None,
                "reference_unit": py.get("rate_unit") if py else None,
                "R_throughput": m["R_throughput"] if m else None,
            },
            "timing": {
                "headline_source": nx.get("timing_source", "host_wall_clock per-iteration (warm)"),
                "e2e_timing_source": nx.get("e2e_timing_source"),
                "e2e_median_ms": nx.get("e2e_median_ms"),
                "e2e_statistics": nx.get("e2e_statistics"),
                "e2e_min_ms": nx.get("e2e_min_ms"),
                "e2e_max_ms": nx.get("e2e_max_ms"),
                "e2e_raw_timings_ms": nx.get("e2e_raw_timings_ms"),
                "program_build_ms_median": nx.get("program_build_ms_median"),
                "program_build_ms_raw": nx.get("program_build_ms_raw"),
                "bytes_per_iter": nx.get("bytes_per_iter"),
                "cpu_counterpart": proto.get("cpu_counterpart"),
                "execution_verified": nx.get("execution_verified"),
                "result_verified": nx.get("result_verified"),
                "max_abs_diff_vs_cpu": nx.get("max_abs_diff_vs_cpu"),
                "verified_against": nx.get("verified_against"),
                "verification_tolerance": nx.get("verification_tolerance"),
            },
            "notes": nx.get("notes"),
            "reference_available": bool(proto.get("reference_available")) and py is not None,
        }
        if m:
            entry["comparison"] = {
                "T_NYXO_ms": m["T_NYXO_ms"],
                "T_ref_ms": m["T_ref_ms"],
                "R_t": m["R_t"],
                "S": m["S"],
                "R_throughput": m["R_throughput"],
                "nyxo_faster": m["nyxo_faster"],
                "close_comparison": m["close_comparison"],
                "mann_whitney": m["mann_whitney"],
                "welch": m["welch"],
                "verdict": m["verdict"],
                "verified": m["verified"],
            }
            checksum_fp = m.get("python_fingerprint") or m.get("nyxo_fingerprint")
            checksum_source = "reference_fingerprint" if m.get("python_fingerprint") else "nyxo_fingerprint"
        else:
            entry["comparison"] = None
            checksum_fp = nx.get("fingerprint")
            checksum_source = "nyxo_fingerprint"
        if checksum_fp is not None:
            entry["checksum"] = {
                "algorithm": "sha256",
                "source": checksum_source,
                "over": "canonical JSON (sorted keys, compact separators) of the fingerprint object {numel, first, sum, abs_sum}",
                "hex": sha256_json(checksum_fp),
            }
        else:
            # Rows without tensor outputs (tokenizer/JSON/agents): checksum the
            # structural verification extras that are deterministic.
            structural_keys = (
                "bytes_per_iter", "bytes", "stream_events_per_run", "tool_steps", "threads",
                "calls_per_iter", "text_bytes", "audit_entries", "result", "vectors", "dim",
                "matching_vectors", "indexed_chunks", "context_chars", "sources", "parameters",
                "steps_per_iter", "kv_cache_peak_bytes", "finish_reason", "input_bytes",
                "roundtrip_ok", "equality_verified", "output_verified", "top_id", "top_doc",
                "generated_token_ids", "loss_value", "loss_first_measured",
                "loss_last_measured", "loss_decreased",
                "engine_quantization", "weight_bytes", "f32_weight_bytes",
                "weight_compression_ratio", "self_verified",
                "max_abs_diff_vs_f32_engine", "self_check_max_abs_diff_bound",
                "linear_parameters", "quantization", "weight_bytes_quantized",
                "weight_bytes_f32", "parameters", "prompt_tokens", "generated_tokens_avg",
                "tokens_per_iter", "max_abs_diff_vs_module_forward",
                "gradcheck_checked_elements", "gradcheck_total_elements",
                "gradcheck_failed_elements", "gradcheck_max_abs_error",
                "gradcheck_max_rel_error", "gradcheck_eps", "gradcheck_atol",
                "gradcheck_rtol", "gradcheck_max_elements_per_input",
                "lora_parameters", "lora_modules", "lora_rank", "micro_batches",
                "optimizer_steps", "training_loss", "loss_abs_diff_vs_reference",
                "grad_norm_abs_diff_vs_reference", "max_abs_weight_diff_vs_reference",
                "checkpoint_weights_max_abs_diff", "checkpoint_optimizer_max_abs_diff",
                "dropout_state_restored", "dropout_sites", "checkpoint_bytes",
                # P6 deterministic structural fields (timing-dependent extras such
                # as ann_build_ms/latency_us/mb_per_sec are deliberately excluded).
                "top_score", "m", "ef_construction", "ef_search", "ann_queries",
                "ann_recall_at_10", "ann_recall_at_10_error",
                "ann_recall_self_check_bound", "ann_filtered_recall_at_10",
                "ann_filtered_recall_at_10_error",
                "ann_filtered_recall_self_check_bound",
                "ann_persistence_mismatches", "persistence_format", "file_bytes",
                "queries_per_iter", "mutations_per_iter", "live_vectors",
                "live_vectors_after", "nodes_after", "tombstones_after",
                "ann_update_errors", "chunk_bytes", "deltas_per_iter",
                "events_per_iter", "output_bytes", "sse_decode_mismatches",
                "workers", "calls", "sleep_ms_per_call", "tool_batch_mismatches",
                # P9 deterministic data-processing fields.
                "csv_bytes", "csv_fnv1a", "rows", "cols", "out_rows", "out_cols",
                "column_types", "head_ids", "tail_ids",
            )
            structural = {k: extra(nx, k) for k in structural_keys if extra(nx, k) is not None}
            if structural:
                entry["checksum"] = {
                    "algorithm": "sha256",
                    "source": "structural_verification_fields",
                    "over": "canonical JSON of deterministic structural fields",
                    "payload": structural,
                    "hex": sha256_json(structural),
                }
            else:
                entry["checksum"] = None
        entries.append(entry)

    manifest = {
        "manifest_version": protocol_doc.get("protocol_version"),
        "protocol_version": protocol_doc.get("protocol_version"),
        "suite": protocol_doc["suite"],
        "title": "NYXO AI benchmark manifest (Mission 2)",
        "generated_by": "benchmarks/ai/compare_results.py",
        "protocol_source": "benchmarks/ai/benchmark_protocol.json",
        "metric_definitions": {
            "T_NYXO": "pooled median per-iteration wall time of the NYXO implementation in milliseconds (per-rep timings across all runs)",
            "T_ref": "pooled median per-iteration wall time of the reference implementation under identical workload, inputs, dtype, warmup and reps",
            "P_NYXO": "NYXO throughput in the row's rate unit, derived from T_NYXO (rate = 1 / T for ops/steps; bytes / T for tokenizer MB/s)",
            "P_ref": "reference throughput derived from T_ref in the same unit",
            "R_t": "T_NYXO / T_ref. Lower is better for NYXO: R_t < 1 means NYXO is faster, R_t > 1 means NYXO is slower.",
            "S": "T_ref / T_NYXO = 1 / R_t. Speedup of NYXO over the reference: S > 1 NYXO faster, S < 1 NYXO slower.",
            "R_throughput": "P_NYXO / P_ref. > 1 means NYXO has higher throughput; equals 1 / R_t when P = 1 / T.",
            "S_vs_R_t": "S and R_t are exact reciprocals; reports always state which one is shown.",
        },
        "domains": protocol_doc["domains"],
        "policies": {
            "separate_domains": True,
            "combined_score": None,
            "combined_score_policy": "No combined score across the six domains; each domain is reported separately.",
            "gpu_policy": (
                "Real GPU execution on an OpenCL 1.1 device (dynamically loaded runtime, runtime-compiled kernels) "
                "verified by GpuContext::verify_execution() before any GPU row. GPU rows carry execution_backend='opencl', "
                "device event time vs host e2e time vs startup/compile vs transfer separately. No reference GPU framework "
                "is installed, so GPU rows are NYXO-only and never counted as external wins/losses; NYXO-GPU vs NYXO-CPU "
                "comparisons (gpu_vs_cpu_nyxo) are informational. CPU rows never include GPU numbers."
                if gpu_executed else
                "No GPU execution was performed in this run (%s); no GPU results are claimed and CPU rows are never labelled GPU."
                % (nyxo_env.get("opencl_reason") or "GPU unavailable")
            ),
            "reps_policy": "Each harness run times every measured iteration individually; rows use >= 30 reps per run where practical, pooled across runs. gpu.startup.open_context_cold is a single sample per run (cold first open cannot be repeated in-process) pooled across runs; gpu.startup.open_context_warm uses 1 warmup + 5 reps per run.",
            "close_comparison_policy": "Two-sided Mann-Whitney U (normal approx, tie/continuity corrected) and Welch t (normal-approx p) are reported for every matched row; 0.95 <= S <= 1.05 is flagged close.",
            "ci_policy": "95% confidence interval of the median via distribution-free order statistics (exact binomial for n <= 1024).",
            "reference_policy": "Reference values exist only where the reference framework executed on this host; NYXO-only rows are never reported as wins.",
            "model_reference_policy": "Model rows are verified against ONNX Runtime 1.30.0 CPUExecutionProvider running an ONNX graph hand-encoded in benchmarks/ai/onnx_graph.py from the exported Safetensors checkpoint (PyTorch/transformers/onnx packages unavailable offline). Logit fingerprints use 2e-4 relative + 1e-5 absolute tolerance (GELU erf approximation differs: A&S 7.1.26 vs exact erf); greedy rows require exact generated_token_ids and finish_reason equality.",
            "quantization_policy": "Weight-only quantized model rows (model.quant.*) are NYXO-only (reference_available=false) and require protocol-declared self-checks against the NYXO f32 engine (max_abs_diff <= 0.05 INT8 per-channel, <= 0.5 INT4 group-32) to pass; they never count as wins/losses. Quantized matmul rows compare NYXO's fused kernel (dequantize per call) against a NumPy quantization mirror + OpenBLAS SGEMM on pre-dequantized weights; the different work is disclosed.",
            "self_check_policy": "NYXO-only rows with a protocol-declared self_check (model.quant.*, P5 gradcheck/trainer rows, P6 ANN/SSE/tool-batch rows) must report the named metric within [0, bound] and self_verified=true; compare_results.py fails the run otherwise. Self-checks verify correctness/state against NYXO's own exact reference or deterministic expectation and never convert a NYXO-only row into a win or loss.",
            "p6_ann_policy": "P6 ANN rows (agent.ann.*) are NYXO-only because FAISS/hnswlib are not installed on this host. HNSW recall@10 over 32 held-out queries is verified against NYXO's own exact VectorIndex (error <= 0.05); persistence identity and incremental mutation accounting are exact self-checks. The persistence row uses a 128-vector index (nyx_json save+load dominates at 2,048 vectors), while search/filter/batch/mutation rows use the full 2,048-vector graph.",
            "cold_warm_policy": "CPU and GPU kernel rows measure warm per-iteration time after warmup reps. Compilation/startup (gpu.startup.*), H2D/D2H transfers (gpu.transfer.*) and host end-to-end time (e2e_* extras, e2e_statistics) are separate. Exception: gpu.reduction.sum_1M_f32 is a two-launch op, so its headline is the complete-op host wall time, as stated in its timing_source.",
            "p7_p8_policy": "Protocol 2.4 adds P7 fast paths and P8 multimodal preprocessing on the same workloads as protocol 2.3: JSON parser strict fast path with exact document/source equivalence checks, byte-level tokenizer with exact id/text roundtrip, exact vector search with bounded worst-first top-k heap and AVX1 f64 dot at dim>=16 (tie-break score desc, id asc), hybrid packed-panel quantized matmul (disclosed in the quant rows), and four media.* rows against Pillow/NumPy/zlib on committed fixtures. Decode and resize media fingerprints must match exactly; log-mel and PNG encode fingerprints use the per-row tolerances stated in the protocol because of f32-vs-f64 accumulation and stored-block split boundaries respectively. Multimodal rows never convert a loss into a win; reference rows exist for all four and are timed on this host.",
            "p9_data_policy": "Protocol 2.5 adds domain F_data_engineering with five matched data.* rows comparing the dependency-free nyx_data columnar engine against pandas 3.0.5. Both harnesses generate the identical 200,000-row CSV in memory (8,176,974 bytes; exact csv_bytes and FNV-1a 64 hash checked) and the identical 20,000-row lookup table. Parse/build of the input table is excluded from filter/group/sort/join timings on both sides. Table fingerprints (numel, first, sum, abs_sum of per-cell contributions) are verified at rel=1e-9 + abs_floor=1e-5 for read/filter/sort/join and rel=1e-7 + abs_floor=1e-6 for group-by (f64 summation order); rows, cols, out_rows, out_cols, column_types, csv_bytes, csv_fnv1a and head_ids/tail_ids must match exactly. NYXO rows are single-threaded; losses are reported as measured.",
        },
        "environment": {
            "nyxo_harness": nyxo_env,
            "python_reference": py_env,
            "hardware": hardware_section(nyxo_env, py_env, len(gpu_rows)),
            "compiler_config": compiler_section(nyxo_env, py_env),
        },
        "gpu_execution": {
            "executed": gpu_executed,
            "rows_measured": len(gpu_rows),
            "backend": "opencl" if gpu_executed else None,
            "device": gpu_device_summary(nyxo_env) if gpu_executed else None,
            "opencl_available": opencl_available,
            "reason": nyxo_env.get("opencl_reason"),
            "excluded_cpu_devices": nyxo_env.get("opencl_excluded_cpu_devices"),
            "skipped_protocol_rows": gpu_skipped,
            "execution_verification": "Every GPU row was emitted only after GpuContext::verify_execution() passed on the device; each row's output was downloaded and compared against the native CPU result (timing.result_verified / max_abs_diff_vs_cpu)." if gpu_executed else None,
        },
        "gpu_vs_cpu_nyxo": gpu_vs_cpu,
        "benchmark_count": len(entries),
        "benchmarks": entries,
    }
    return manifest, missing, missing_reference, self_check_failures


def gpu_vs_cpu_summary(protocol_map, nyxo_rows):
    """Informational comparison of GPU rows against the matching NYXO CPU
    rows (same engine, same workload).  Never an external reference win/loss."""
    nyxo_map = {r["name"]: r for r in nyxo_rows}
    out = []
    for name, proto in protocol_map.items():
        cp = proto.get("cpu_counterpart")
        if not cp or name not in nyxo_map or cp not in nyxo_map:
            continue
        g = nyxo_map[name]
        c = nyxo_map[cp]
        if g.get("execution_verified") is not True:
            continue
        t_gpu_kernel = g["statistics"]["median_ms"]
        t_gpu_e2e = g.get("e2e_median_ms", t_gpu_kernel)
        t_cpu = c["statistics"]["median_ms"]
        e2e_st = g.get("e2e_statistics")
        if e2e_st is None and "e2e_median_ms" in g:
            e2e_st = g.get("statistics")
        out.append({
            "gpu_id": name,
            "cpu_id": cp,
            "gpu_kernel_ms": t_gpu_kernel,
            "gpu_host_e2e_ms": t_gpu_e2e,
            "gpu_e2e_statistics": e2e_st,
            "cpu_ms": t_cpu,
            "cpu_statistics": c.get("statistics"),
            "R_t_gpu_kernel_over_cpu": round(t_gpu_kernel / t_cpu, 6),
            "S_cpu_over_gpu_kernel": round(t_cpu / t_gpu_kernel, 6),
            "R_t_gpu_e2e_over_cpu": round(t_gpu_e2e / t_cpu, 6),
            "S_cpu_over_gpu_e2e": round(t_cpu / t_gpu_e2e, 6),
            "gpu_faster_kernel": t_gpu_kernel < t_cpu,
            "gpu_faster_e2e": t_gpu_e2e < t_cpu,
            "note": "NYXO GPU (OpenCL device event time / host e2e) vs NYXO CPU (host wall time) on the identical workload; informational, not an external reference win/loss",
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--protocol", default=str(HERE / "benchmark_protocol.json"))
    ap.add_argument("--manifest", default=str(HERE / "AI_BENCHMARK_MANIFEST.json"))
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    results_dir = Path(args.results_dir)

    nyxo_runs = load_runs(results_dir, "nyxo", args.runs)
    py_runs = load_runs(results_dir, "python", args.runs)
    nyxo_rows, nyxo_drift = merge_runs(nyxo_runs, "NYXO")
    py_rows, py_drift = merge_runs(py_runs, "Python")

    nyxo_merged = copy.deepcopy(nyxo_runs[0])
    nyxo_merged["aggregation"] = {
        "method": "pooled per-rep raw timings across %d independent runs; median + order-statistic 95%% CI" % args.runs,
        "raw_files": ["raw/run%d_nyxo.json" % i for i in range(1, args.runs + 1)],
    }
    nyxo_merged["benchmarks"] = nyxo_rows
    py_merged = copy.deepcopy(py_runs[0])
    py_merged["aggregation"] = {
        "method": "pooled per-rep raw timings across %d independent runs; median + order-statistic 95%% CI" % args.runs,
        "raw_files": ["raw/run%d_python.json" % i for i in range(1, args.runs + 1)],
    }
    py_merged["benchmarks"] = py_rows

    (results_dir / "nyxo_ai_bench.json").write_text(json.dumps(nyxo_merged, indent=2) + "\n", encoding="utf-8")
    (results_dir / "python_numpy_bench.json").write_text(json.dumps(py_merged, indent=2) + "\n", encoding="utf-8")

    protocol_doc, protocol_map = load_protocol(Path(args.protocol))
    matched, unmatched, nyxo_only = compare(nyxo_rows, py_rows, protocol_map)
    all_ok = all(r["verified"] for r in matched) and not unmatched
    gpu_only = [n for n in nyxo_only if n.startswith("gpu.")]
    nyxo_only_cpu = [n for n in nyxo_only if not n.startswith("gpu.")]
    gpu_vs_cpu = gpu_vs_cpu_summary(protocol_map, nyxo_rows)

    manifest, missing, missing_reference, self_check_failures = build_manifest(
        protocol_doc, protocol_map, matched, nyxo_rows, py_rows,
        nyxo_runs[0]["environment"], py_runs[0]["environment"], args.runs,
        gpu_vs_cpu)
    manifest_ok = not missing and not missing_reference and not self_check_failures
    if gpu_only:
        # Every measured GPU row must have verified its output against CPU.
        row_map_chk = {r["name"]: r for r in nyxo_rows}
        for name in gpu_only:
            r = row_map_chk[name]
            if r.get("execution_verified") is not True or r.get("result_verified") is False:
                print("  GPU ROW NOT VERIFIED: %s" % name)
                manifest_ok = False
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "metric_definitions": manifest["metric_definitions"],
        "environment": {"nyxo": nyxo_runs[0]["environment"], "python": py_runs[0]["environment"]},
        "runs": args.runs,
        "nyxo_fingerprint_drift": nyxo_drift,
        "python_fingerprint_drift": py_drift,
        "matched": matched,
        "unmatched_python_rows": unmatched,
        "nyxo_only_rows": nyxo_only_cpu,
        "gpu_rows": gpu_only,
        "gpu_execution": manifest["gpu_execution"],
        "gpu_vs_cpu_nyxo": gpu_vs_cpu,
        "all_verified": all_ok,
        "manifest_ok": manifest_ok,
        "manifest": str(Path(args.manifest)),
        "manifest_benchmarks": manifest["benchmark_count"],
        "manifest_missing_measured_rows": missing,
        "manifest_missing_reference_rows": missing_reference,
        "self_check_failures": self_check_failures,
        "manifest_skipped_gpu_rows": manifest["gpu_execution"]["skipped_protocol_rows"],
    }
    (results_dir / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown(results_dir / "comparison.md", nyxo_runs[0]["environment"], py_runs[0]["environment"],
                   matched, unmatched, nyxo_only, nyxo_drift + py_drift, nyxo_rows, protocol_map,
                   gpu_vs_cpu)

    print("%-46s %9s %9s %7s %7s %7s %8s  %s" % (
        "benchmark", "NYXO ms", "Ref ms", "R_t", "S", "R_thr", "p(MW-U)", "verified"))
    for r in matched:
        print("%-46s %9.4f %9.4f %7.3f %7.3f %7s %8.4f  %s%s" % (
            r["name"], r["nyxo_ms"], r["python_ms"], r["R_t"], r["S"],
            ("%.3f" % r["R_throughput"]) if r["R_throughput"] is not None else "n/a",
            r["mann_whitney"]["p_value"] if r["mann_whitney"] else float("nan"),
            "PASS" if r["verified"] else "FAIL",
            " (close)" if r["close_comparison"] else ""))
    gpu_row_map = {r["name"]: r for r in nyxo_rows}
    for name in gpu_only:
        r = gpu_row_map[name]
        st = r["statistics"]
        gv = r.get("result_verified")
        if gv is None:
            gv = r.get("roundtrip_exact")
        if gv is None:
            gv = "self-test PASS (context)" if r.get("execution_verified") is True else False
        print("%-46s %9.4f %9s %7s %7s %7s %8s  GPU verified=%s" % (
            name, st["median_ms"], "n/a", "n/a", "n/a", "n/a", "n/a", gv))
    for g in gpu_vs_cpu:
        print("  NYXO GPU vs NYXO CPU: %-32s gpu_kernel=%.4f ms gpu_e2e=%.4f ms cpu=%.4f ms S_cpu/gpu_kernel=%.3f S_cpu/gpu_e2e=%.3f"
              % (g["gpu_id"], g["gpu_kernel_ms"], g["gpu_host_e2e_ms"], g["cpu_ms"],
                 g["S_cpu_over_gpu_kernel"], g["S_cpu_over_gpu_e2e"]))
    for d in nyxo_drift + py_drift:
        if d["max_abs_drift"] > 0:
            print("  fingerprint drift %s: %.3e" % (d["name"], d["max_abs_drift"]))
    # Report protocol-declared self-checks (NYXO-only quantized rows) in stdout.
    for entry in manifest["benchmarks"]:
        sc = entry.get("self_check")
        if sc:
            print("  self-check %-48s %s=%.6g <= %.6g -> %s" % (
                entry["id"], sc["metric"], float(sc["value"]), sc["bound"],
                "PASS" if sc["passed"] else "FAIL"))
    print("\nall matched verified: %s; manifest ok: %s; manifest rows: %d; missing measured rows: %s; missing reference rows: %s; self-check failures: %d" % (
        all_ok, manifest_ok, manifest["benchmark_count"], missing or "none",
        missing_reference or "none", len(self_check_failures)))
    if not all_ok or not manifest_ok:
        for r in matched:
            if not r["verified"]:
                for c in r["checks"]:
                    if not c["passed"]:
                        print("  FAILED %s %s: %s" % (r["name"], c["kind"], c["detail"]))
        for u in unmatched:
            print("  UNMATCHED %s: %s" % (u["name"], u.get("reason")))
        for m in missing:
            print("  MISSING MEASURED ROW for manifest protocol entry: %s" % m)
        for m in missing_reference:
            print("  MISSING REFERENCE ROW for protocol entry with reference_available=true: %s" % m)
        for scf in self_check_failures:
            print("  SELF-CHECK FAILED %s: %s" % (scf["id"], scf["detail"]))
        sys.exit(1)


if __name__ == "__main__":
    main()
