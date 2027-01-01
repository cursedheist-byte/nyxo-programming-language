#!/usr/bin/env python3
"""Independent validator, comparator and auditor for Protocol 14.0 (Iteration 7).

Reads benchmark_protocol_m14.json, the 24 raw block files written by
run_campaign_m14.py (8 ABBA blocks x 3 sides) and raw_m14/campaign_run.json:

    benchmarks/ai/results/raw_m14/block{1..8}_m14.json
    benchmarks/ai/results/raw_m14/block{1..8}_m13_control.json
    benchmarks/ai/results/raw_m14/block{1..8}_python_m5.json
    benchmarks/ai/results/raw_m14/campaign_run.json

Sides:
    m14          current Iteration 7 code + Protocol 14.0 harness_m14 timing (primary)
    m13_control  frozen Protocol 13.0 primary binary + frozen harness_m13 timing
                 (control; exact Iteration 6 binary, not rebuilt)
    python_m5    pinned unchanged python_baseline_m5.py (24 matched rows)

Writes ONLY new Protocol 14.0 artifacts:
    benchmarks/ai/results/comparison_m14.json
    benchmarks/ai/results/comparison_m14.md
    benchmarks/ai/results/methodology_audit_m14.json
    benchmarks/ai/protocol14_manifest.json
    benchmarks/ai/PROTOCOL_14_SCORECARD.md

Frozen Protocol 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0 and 13.0 artifacts
are never modified; every SHA-256 pinned in protocol["frozen_history_hashes"] is
re-verified.

Verdict rules against the pinned Python reference are unchanged from Protocol 13.0:
    NYXO WIN  iff S > 1 and bootstrap CI low(S) > 1 and Mann-Whitney p < 0.01
    NYXO LOSS iff S < 1 and bootstrap CI high(S) < 1 and Mann-Whitney p < 0.01
    STATISTICAL TIE otherwise (ties are never promoted to wins)
    INVALID if any validation/correctness check fails on the row
    NYXO-ONLY when reference_available=false (never a win or loss)

The Iteration 7 code-change contrast m14 vs m13_control uses S = T_m13_control / T_m14
with the same strict rule, reported as FASTER/SLOWER/NO SIGNIFICANT DIFFERENCE
and never counted as a matched external verdict.
"""

import datetime as _dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compare_results import (  # noqa: E402
    describe_samples,
    geomean,
    mann_whitney,
    median,
    welch_test,
)

PROTOCOL_PATH = HERE / "benchmark_protocol_m14.json"
RAW_DIR = HERE / "results" / "raw_m14"
COMPARISON_JSON = HERE / "results" / "comparison_m14.json"
COMPARISON_MD = HERE / "results" / "comparison_m14.md"
AUDIT_JSON = HERE / "results" / "methodology_audit_m14.json"
MANIFEST_JSON = HERE / "protocol14_manifest.json"
SCORECARD_MD = HERE / "PROTOCOL_14_SCORECARD.md"

BOOTSTRAP_N = 2000
BLOCKS = [1, 2, 3, 4, 5, 6, 7, 8]
NYXO_SIDES = ["m14", "m13_control"]
SIDES = NYXO_SIDES + ["python_m5"]
SIDE_ROLE = {
    "m14": "current Iteration 7 code + Protocol 14.0 harness_m14 timing (primary candidate)",
    "m13_control": "frozen Protocol 13.0 primary binary + frozen harness_m13 timing (control; exact Iteration 6 binary, not rebuilt)",
    "python_m5": "pinned unchanged python_baseline_m5.py external reference (direct tier)",
}
CODE_CONTRAST = (
    "m14_vs_m13_control",
    "m14",
    "m13_control",
    "Iteration 7 code effect under identical timing methodology: S = T_m13_control / T_m14 (>1 means m14 faster)",
)
EXPECTED_STEP_OUTPUTS = [
    "block1_m14.json",
    "block1_m13_control.json",
    "block1_python_m5.json",
    "block2_python_m5.json",
    "block2_m13_control.json",
    "block2_m14.json",
    "block3_m14.json",
    "block3_m13_control.json",
    "block3_python_m5.json",
    "block4_python_m5.json",
    "block4_m13_control.json",
    "block4_m14.json",
    "block5_m14.json",
    "block5_m13_control.json",
    "block5_python_m5.json",
    "block6_python_m5.json",
    "block6_m13_control.json",
    "block6_m14.json",
    "block7_m14.json",
    "block7_m13_control.json",
    "block7_python_m5.json",
    "block8_python_m5.json",
    "block8_m13_control.json",
    "block8_m14.json",
]

REFERENCE_FILES = [
    HERE / "python_baseline_m5.py",
    HERE / "python_baseline.py",
    HERE / "compare_results.py",
    HERE / "run_campaign_m14.py",
    HERE / "compare_results_m14.py",
    HERE / "benchmark_protocol_m14.json",
    HERE / "run_campaign_m13.py",
    HERE / "compare_results_m13.py",
    HERE / "benchmark_protocol_m13.json",
    HERE / "harness_m14" / "Cargo.toml",
    HERE / "harness_m14" / "src" / "m5.rs",
    HERE / "harness_m14" / "src" / "main.rs",
    HERE / "harness_m14" / "src" / "common.rs",
    HERE / "harness_m13" / "Cargo.toml",
    HERE / "harness_m13" / "src" / "m5.rs",
    HERE / "harness_m13" / "src" / "main.rs",
    HERE / "harness_m13" / "src" / "common.rs",
]

REQUIRED_SOURCE_HASHES = [
    "benchmarks/ai/benchmark_protocol_m14.json",
    "benchmarks/ai/run_campaign_m14.py",
    "benchmarks/ai/compare_results_m14.py",
    "benchmarks/ai/python_baseline_m5.py",
    "benchmarks/ai/benchmark_protocol_m13.json",
    "benchmarks/ai/harness_m14/Cargo.toml",
    "benchmarks/ai/harness_m14/src/main.rs",
    "benchmarks/ai/harness_m14/src/m5.rs",
    "benchmarks/ai/harness_m14/src/common.rs",
    "benchmarks/ai/harness_m13/Cargo.toml",
    "benchmarks/ai/harness_m13/src/main.rs",
    "benchmarks/ai/harness_m13/src/m5.rs",
    "benchmarks/ai/harness_m13/src/common.rs",
]

EXPECTED_UNITS = {
    "m5.uir.scalar.sum_loop.interpreter": "ops/s",
    "m5.uir.scalar.sum_loop.jit": "ops/s",
    "m5.uir.scalar.sum_loop.aot": "ops/s",
    "m5.uir.bigint.factorial50.interpreter": "ops/s",
    "m5.uir.scalar.float_loop.jit": "ops/s",
    "m5.uir.cross_domain.scalar_tensor_mix": "ops/s",
    "m5.uir.tensor.elem_chain.unfused": "ops/s",
    "m5.uir.tensor.elem_chain.fused": "ops/s",
    "m5.train.linear_mse_step.b32x64_f32": "steps/s",
    "m5.aig_legacy.matmul.256x256_f32": "ops/s",
    "m5.aig_uir.matmul.256x256_f32": "ops/s",
    "m5.aig_legacy.softmax.64x512_f32": "ops/s",
    "m5.aig_uir.softmax.64x512_f32": "ops/s",
    "m5.aig_legacy.layernorm.64x256_f32": "ops/s",
    "m5.aig_uir.layernorm.64x256_f32": "ops/s",
    "m5.aig_legacy.rmsnorm.64x256_f32": "ops/s",
    "m5.aig_uir.rmsnorm.64x256_f32": "ops/s",
    "m5.aig_legacy.mlp_relu.32x256x512_f32": "ops/s",
    "m5.aig_uir.mlp_relu.32x256x512_f32": "ops/s",
    "m5.aig_legacy.embedding.1024x64_idx32x8_f32": "ops/s",
    "m5.aig_uir.embedding.1024x64_idx32x8_f32": "ops/s",
    "m5.aig_legacy.attention_single_head.64x64_f32": "ops/s",
    "m5.aig_uir.attention_single_head.64x64_f32": "ops/s",
    "m5.aig_legacy.fused_elementwise.64x256_f32": "ops/s",
    "m5.aig_uir.fused_elementwise.64x256_f32": "ops/s",
}

EXPECTED_FLOPS = {
    "m5.aig_legacy.matmul.256x256_f32": 2.0 * 256 * 256 * 256,
    "m5.aig_uir.matmul.256x256_f32": 2.0 * 256 * 256 * 256,
    "m5.aig_legacy.softmax.64x512_f32": 5.0 * 64 * 512,
    "m5.aig_uir.softmax.64x512_f32": 5.0 * 64 * 512,
    "m5.aig_legacy.layernorm.64x256_f32": 6.0 * 64 * 256,
    "m5.aig_uir.layernorm.64x256_f32": 6.0 * 64 * 256,
    "m5.aig_legacy.rmsnorm.64x256_f32": 5.0 * 64 * 256,
    "m5.aig_uir.rmsnorm.64x256_f32": 5.0 * 64 * 256,
    "m5.aig_legacy.mlp_relu.32x256x512_f32": (
        2.0 * 32 * 256 * 512 + 2.0 * 32 * 512 * 256
    ),
    "m5.aig_uir.mlp_relu.32x256x512_f32": (
        2.0 * 32 * 256 * 512 + 2.0 * 32 * 512 * 256
    ),
    "m5.aig_legacy.attention_single_head.64x64_f32": (
        2.0 * 2.0 * 64 * 64 * 64 + 5.0 * 64 * 64
    ),
    "m5.aig_uir.attention_single_head.64x64_f32": (
        2.0 * 2.0 * 64 * 64 * 64 + 5.0 * 64 * 64
    ),
    "m5.aig_legacy.fused_elementwise.64x256_f32": 4.0 * 64 * 256,
    "m5.aig_uir.fused_elementwise.64x256_f32": 4.0 * 64 * 256,
}

ALLOWED_NYXO_METADATA_EXTRAS = {
    "nyxo_engine", "loop_n", "jit_compiled", "jit_native_calls", "loop_iters",
    "native_subset", "planned_strategy", "actual_strategy", "program",
    "optimizer_applied", "fused_regions_created", "elementwise_ops_fused",
    "optimizer_rounds", "memory_slots_reused", "memory_peak_bytes",
    "memory_naive_bytes", "lowered_to_uir", "aot_subprocess", "aot_instructions",
    "aot_entry_printed_result", "graph_nodes_after_opt", "graph_fused_groups",
    "graph_opt_total_changes", "uir_values_after_opt",
    "uir_fused_regions_created", "uir_elementwise_ops_fused",
    "uir_optimizer_rounds",
}
AOT_ONLY_EXTRAS = {
    "result_value", "nyxo_engine", "aot_subprocess", "aot_instructions",
    "aot_entry_printed_result", "loop_n",
}
NYXO_BASE_KEYS = {
    "name", "id", "category", "shape", "dtype", "warmup", "iters", "total_ms",
    "per_iter_ms", "rate", "rate_unit", "statistics", "raw_timings_ms",
    "flops_per_iter", "gflops", "fingerprint", "process_memory", "notes",
}
ALLOWED_CLASSES = [
    "NYXO WIN", "NYXO LOSS", "STATISTICAL TIE", "NYXO-ONLY", "INVALID",
    "NOT YET TESTED",
]
FINGERPRINT_FIELDS = ("first", "sum", "abs_sum")
NUMERIC_FP_TOL_REL = 2e-4
NUMERIC_FP_TOL_FLOOR = 1e-5


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_utf8(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path, obj):
    write_utf8(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def now_utc():
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def finite_positive(x):
    return finite_number(x) and x > 0


def finite_nonneg(x):
    return finite_number(x) and x >= 0


def all_finite_recursive(obj):
    if isinstance(obj, dict):
        return all(all_finite_recursive(v) for v in obj.values())
    if isinstance(obj, list):
        return all(all_finite_recursive(v) for v in obj)
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return math.isfinite(obj)
    return True


def extract_extras(row):
    """Deterministic extras of a raw row (Python `extras` dict or NYXO top-level extras)."""
    if isinstance(row.get("extras"), dict):
        return dict(row["extras"])
    return {k: v for k, v in row.items() if k not in NYXO_BASE_KEYS}


def expected_rate(row, med_ms):
    unit = row.get("rate_unit")
    if unit in ("ops/s", "steps/s"):
        return 1000.0 / med_ms
    return None


def bootstrap_ratio(cand_raw, base_raw, key):
    """Seeded bootstrap 95% CI for S = median(baseline) / median(candidate)."""
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    c_arr = np.asarray(cand_raw, dtype=np.float64)
    b_arr = np.asarray(base_raw, dtype=np.float64)
    c_idx = rng.integers(0, c_arr.size, size=(BOOTSTRAP_N, c_arr.size))
    b_idx = rng.integers(0, b_arr.size, size=(BOOTSTRAP_N, b_arr.size))
    c_med = np.median(c_arr[c_idx], axis=1)
    b_med = np.median(b_arr[b_idx], axis=1)
    s_star = b_med / c_med
    lo, hi = np.percentile(s_star, [2.5, 97.5], method="linear")
    return {
        "resamples": BOOTSTRAP_N,
        "seed_uint64": seed,
        "seed_key": key,
        "seed_source": "first 64 bits of SHA-256(seed_key) big-endian, numpy.random.default_rng",
        "estimator": "median(T_baseline*) / median(T_candidate*), independent resampling with replacement per side",
        "percentile_method": "linear interpolation (numpy.percentile default)",
        "ci95_low_S": round(float(lo), 6),
        "ci95_high_S": round(float(hi), 6),
        "ci95_low_S_exact": float(lo),
        "ci95_high_S_exact": float(hi),
    }


def strict_verdict(S, boot, mw):
    if mw is not None and S > 1.0 and boot["ci95_low_S_exact"] > 1.0 and mw["p_value"] < 0.01:
        return "NYXO WIN", "NYXO_faster_statistically_significant"
    if mw is not None and S < 1.0 and boot["ci95_high_S_exact"] < 1.0 and mw["p_value"] < 0.01:
        return "NYXO LOSS", "reference_faster_statistically_significant"
    return "STATISTICAL TIE", "statistically_indistinguishable_or_inconclusive"


def contrast_verdict(S, boot, mw):
    if mw is None:
        return "NO SIGNIFICANT DIFFERENCE"
    if S > 1.0 and boot["ci95_low_S_exact"] > 1.0 and mw["p_value"] < 0.01:
        return "FASTER"
    if S < 1.0 and boot["ci95_high_S_exact"] < 1.0 and mw["p_value"] < 0.01:
        return "SLOWER"
    return "NO SIGNIFICANT DIFFERENCE"


def load_json_file(path, label, errors):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001
        errors.append("%s (%s): %s" % (label, path, exc))
        return None


def class_counts(rows):
    c = {k: 0 for k in ALLOWED_CLASSES}
    for r in rows:
        c[r["classification"]] = c.get(r["classification"], 0) + 1
    return c


def geomean_s(rows):
    vals = [r["S_exact"] for r in rows
            if r.get("matched") and r.get("verified") and r.get("S_exact") is not None]
    return {"geomean_S_matched_verified": round(geomean(vals), 6) if vals else None,
            "n_matched_verified": len(vals)}


def main():
    cfg = {}
    errs = []
    protocol = load_json_file(PROTOCOL_PATH, "protocol", errs)
    if protocol is None:
        raise SystemExit("cannot read protocol: %s" % errs)
    proto_rows = protocol["benchmarks"]
    proto_map = {r["id"]: r for r in proto_rows}
    proto_ids = [r["id"] for r in proto_rows]
    cfg["protocol_sha256"] = sha256_file(PROTOCOL_PATH)

    def pair_meta(rid):
        row = proto_map[rid]
        val = row.get("validation") or {}
        return (row.get("pair_id") or val.get("pair_id"),
                row.get("pair_role") or val.get("pair_role"))

    # ---------------- raw file loading -----------------------------------
    parse_errors = []
    raw = {side: {} for side in SIDES}
    raw_hashes = {}
    for b in BLOCKS:
        for side in SIDES:
            fn = "block%d_%s.json" % (b, side)
            p = RAW_DIR / fn
            obj = load_json_file(p, fn, parse_errors)
            raw[side][b] = obj
            if obj is not None and p.exists():
                raw_hashes[fn] = {
                    "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(p),
                    "bytes": p.stat().st_size,
                }
    campaign_path = RAW_DIR / "campaign_run.json"
    campaign_run = load_json_file(campaign_path, "campaign_run", parse_errors)
    if campaign_path.exists():
        raw_hashes["campaign_run.json"] = {
            "path": str(campaign_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(campaign_path),
            "bytes": campaign_path.stat().st_size,
        }

    global_checks = []

    def gcheck(cid, passed, detail):
        global_checks.append({"id": cid, "passed": bool(passed), "detail": detail})

    # ---------------- frozen history immutability ------------------------
    frozen = protocol.get("frozen_history_hashes") or {}
    frozen_errors = []
    for relpath, expected in sorted(frozen.items()):
        p = ROOT / relpath
        actual = sha256_file(p) if p.exists() else None
        if actual != expected:
            frozen_errors.append("%s expected %s actual %s" % (relpath, expected, actual))
    gcheck("frozen_history_hashes", bool(frozen) and not frozen_errors,
           "all %d frozen Protocol 13.0 / historical files match recorded SHA-256" % len(frozen)
           if not frozen_errors else "; ".join(frozen_errors[:8]))

    hist = protocol.get("historical_protocols", {})
    hist_results = {}
    hist_ok = True
    for key in ("protocol_2_5", "protocol_3_0", "protocol_4_0", "protocol_5_0",
                "protocol_6_0", "protocol_7_0", "protocol_8_0", "protocol_9_0",
                "protocol_10_0", "protocol_11_0", "protocol_12_0", "protocol_13_0"):
        h = hist.get(key) or {}
        relpath = h.get("path")
        p = (ROOT / relpath) if relpath else None
        expected = h.get("sha256")
        actual = sha256_file(p) if (p is not None and p.exists()) else None
        ok = expected is not None and actual == expected
        hist_ok = hist_ok and ok
        hist_results[key] = {"path": relpath, "expected_sha256": expected,
                             "actual_sha256": actual, "unchanged": ok}
    gcheck("historical_protocols_immutable", hist_ok,
           "; ".join("%s unchanged=%s" % (k, v["unchanged"]) for k, v in hist_results.items()))

    # ---------------- raw parse / schema ---------------------------------
    schema_errors = []
    nyx_rows_ok = True
    matched_ids = [r["id"] for r in proto_rows if r.get("reference_available")]
    for side in NYXO_SIDES:
        for b in BLOCKS:
            bo = raw[side].get(b)
            if not isinstance(bo, dict):
                nyx_rows_ok = False
                schema_errors.append("block%d_%s missing" % (b, side))
                continue
            if bo.get("suite") != "nyxo_ai_bench":
                schema_errors.append("block%d_%s suite=%r" % (b, side, bo.get("suite")))
            rows = bo.get("benchmarks", [])
            names = [r.get("name") for r in rows]
            if names != proto_ids:
                nyx_rows_ok = False
                schema_errors.append("block%d_%s row names mismatch (n=%d)" % (b, side, len(names)))
            for r in rows:
                if r.get("name") != r.get("id"):
                    schema_errors.append("block%d_%s %s id!=name" % (b, side, r.get("name")))
    py_rows_ok = True
    for b in BLOCKS:
        po = raw["python_m5"].get(b)
        if not isinstance(po, dict):
            py_rows_ok = False
            schema_errors.append("block%d_python_m5 missing" % b)
            continue
        if po.get("suite") != "python_m5_baseline" or str(po.get("protocol_version")) != "5.0":
            schema_errors.append("block%d_python_m5 suite/protocol=%r/%r"
                                 % (b, po.get("suite"), po.get("protocol_version")))
        pnames = [r.get("name") for r in po.get("benchmarks", [])]
        if pnames != matched_ids:
            py_rows_ok = False
            schema_errors.append("block%d_python_m5 row names mismatch (n=%d)" % (b, len(pnames)))
    parse_ok = not parse_errors and nyx_rows_ok and py_rows_ok
    n_parsed = sum(1 for side in SIDES for b in BLOCKS if isinstance(raw[side].get(b), dict))
    gcheck("raw_files_parse", parse_ok,
           "%d/%d raw block files parsed and declared expected suite/protocol%s"
           % (n_parsed, len(SIDES) * len(BLOCKS),
              "" if not (parse_errors or schema_errors)
              else "; errors=" + "; ".join((parse_errors + schema_errors)[:6])))
    gcheck("schema_and_row_sets", nyx_rows_ok and py_rows_ok,
           "2 NYXO sides x %d blocks x 25 rows and %d blocks x 24 Python m5 rows; row order equals protocol order; no duplicate rows" % (len(BLOCKS), len(BLOCKS))
           if (nyx_rows_ok and py_rows_ok) else "; ".join(schema_errors[:8]))

    # ---------------- environment consistency ----------------------------
    env_errors = []
    env_by_side = {}
    for side in NYXO_SIDES:
        envs = {}
        for b in BLOCKS:
            bo = raw[side].get(b)
            if isinstance(bo, dict):
                e = dict(bo.get("environment") or {})
                for volatile in ("unix_time_utc", "process_working_set_bytes_at_start"):
                    e.pop(volatile, None)
                envs[b] = e
        if len(envs) == len(BLOCKS):
            base = envs[1]
            for b in BLOCKS[1:]:
                if envs[b] != base:
                    keys = sorted(set(base) | set(envs[b]))
                    diff = [k for k in keys if base.get(k) != envs[b].get(k)]
                    env_errors.append("%s environment differs block%d: %s" % (side, b, diff[:6]))
            env_by_side[side] = base
        else:
            env_errors.append("missing %s environments" % side)
            env_by_side[side] = {}
    provenance = {
        "m14": {
            "harness_crate": "benchmarks/ai/harness_m14",
            "harness_package": "nyx_ai_bench_m14",
            "protocol_version": "14.0",
            "timing_marker": "Protocol 14.0",
        },
        "m13_control": {
            "harness_crate": "benchmarks/ai/harness_m13",
            "harness_package": "nyx_ai_bench_m13",
            "protocol_version": "13.0",
            "timing_marker": "Protocol 13.0",
        },
    }
    for side in NYXO_SIDES:
        e = env_by_side.get(side, {})
        prov = provenance[side]
        if e.get("harness_crate") != prov["harness_crate"]:
            env_errors.append("%s harness_crate=%r" % (side, e.get("harness_crate")))
        if e.get("harness_package") != prov["harness_package"]:
            env_errors.append("%s harness_package=%r" % (side, e.get("harness_package")))
        if e.get("row_family") != "m5":
            env_errors.append("%s row_family=%r" % (side, e.get("row_family")))
        if str(e.get("protocol_version")) != prov["protocol_version"]:
            env_errors.append("%s protocol_version=%r" % (side, e.get("protocol_version")))
        tmr = e.get("timing_methodology_revision")
        if not isinstance(tmr, str) or prov["timing_marker"] not in tmr:
            env_errors.append("%s timing_methodology_revision missing/incorrect" % side)
        if e.get("harness_version") != "0.1.0":
            env_errors.append("%s harness_version=%r" % (side, e.get("harness_version")))
        if e.get("build_profile") != "release":
            env_errors.append("%s build_profile=%r" % (side, e.get("build_profile")))
        if e.get("nyx_tensor_threads") != 8:
            env_errors.append("%s nyx_tensor_threads=%r" % (side, e.get("nyx_tensor_threads")))
    stable_hw = [
        "os", "arch", "logical_cpus", "simd_backend", "cpu_sse2", "cpu_sse4_1",
        "cpu_sse4_2", "cpu_avx", "cpu_avx2", "cpu_fma", "cpu_neon", "cuda_available",
        "cuda_devices", "gpu_backend", "opencl_available", "opencl_devices",
        "opencl_platforms", "opencl_excluded_cpu_devices",
    ]
    ref_env = env_by_side.get("m14", {})
    for side in NYXO_SIDES:
        for k in stable_hw:
            if env_by_side.get(side, {}).get(k) != ref_env.get(k):
                env_errors.append("hardware field %s differs on %s" % (k, side))
    py_envs = {}
    for b in BLOCKS:
        if isinstance(raw["python_m5"].get(b), dict):
            py_envs[b] = raw["python_m5"][b].get("environment") or {}
    env_py = {}
    if len(py_envs) == len(BLOCKS):
        env_py = py_envs[1]
        for b in BLOCKS[1:]:
            if py_envs[b] != env_py:
                env_errors.append("python_m5 environment differs block%d" % b)
    else:
        env_errors.append("missing Python environments")
    for k, exp in (("python_version", "3.14.7"), ("numpy_version", "2.5.2"),
                   ("blas_name", "scipy-openblas"), ("openblas_num_threads_env", "8"),
                   ("omp_num_threads_env", "8"), ("runner", "python_baseline_m5.py"),
                   ("protocol_version", "5.0")):
        if str(env_py.get(k)) != exp:
            env_errors.append("Python env %s=%r expected %s" % (k, env_py.get(k), exp))
    if not str(env_py.get("blas_version", "")).startswith("0.3.34"):
        env_errors.append("Python blas_version=%r expected 0.3.34.x" % env_py.get("blas_version"))
    gcheck("environment_consistency", not env_errors,
           "all %d blocks per side report identical hardware/software/thread environment; m14 declares harness_m14 "
           "protocol 14.0; m13_control declares frozen harness_m13 protocol 13.0; both NYXO sides release, 8 tensor "
           "threads and identical CPU/OpenCL environment; Python 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 threads 8"
           % len(BLOCKS)
           if not env_errors else "; ".join(env_errors[:8]))

    # ---------------- campaign_run ---------------------------------------
    camp_errors = []
    if not isinstance(campaign_run, dict):
        camp_errors.append("campaign_run.json missing or unparsable")
    else:
        if campaign_run.get("ok") is not True:
            camp_errors.append("campaign_run ok=%r" % campaign_run.get("ok"))
        if str(campaign_run.get("protocol_version")) != "14.0":
            camp_errors.append("campaign_run protocol_version=%r" % campaign_run.get("protocol_version"))
        blocks_rec = campaign_run.get("blocks") or []
        if len(blocks_rec) != len(BLOCKS):
            camp_errors.append("campaign_run has %d blocks (expected %d)" % (len(blocks_rec), len(BLOCKS)))
        steps = []
        for blk in blocks_rec:
            if "host_processes_before_block" not in blk:
                camp_errors.append("block %r missing host_processes_before_block" % blk.get("block"))
            if len(blk.get("steps", [])) != 3:
                camp_errors.append("block %r has %d steps (expected 3)"
                                   % (blk.get("block"), len(blk.get("steps", []))))
            for st in blk.get("steps", []):
                steps.append(st)
        if len(steps) != 3 * len(BLOCKS):
            camp_errors.append("campaign_run has %d steps (expected %d)" % (len(steps), 3 * len(BLOCKS)))
        for st in steps:
            if st.get("exit_code") != 0 or not st.get("written"):
                camp_errors.append("%s exit=%r written=%r"
                                   % (st.get("output"), st.get("exit_code"), st.get("written")))
            key = st.get("output")
            if key in raw_hashes and st.get("sha256") != raw_hashes[key]["sha256"]:
                camp_errors.append("%s sha mismatch" % key)
            if key not in raw_hashes:
                camp_errors.append("%s not parsed from raw dir" % key)
        if [s.get("output") for s in steps] != EXPECTED_STEP_OUTPUTS:
            camp_errors.append("unexpected step order")
        src = campaign_run.get("source_hashes") or {}
        for rel in REQUIRED_SOURCE_HASHES:
            p = ROOT / rel
            if rel not in src:
                camp_errors.append("campaign_run missing source hash: %s" % rel)
            elif p.exists() and src[rel] != sha256_file(p):
                camp_errors.append("source hash mismatch vs campaign_run: %s" % rel)
        for rel, recorded in src.items():
            p = ROOT / rel
            actual = sha256_file(p) if p.exists() else None
            if actual != recorded:
                camp_errors.append("source hash mismatch vs campaign_run: %s" % rel)
        bins = campaign_run.get("binaries") or {}
        hash_to_kinds = {}
        for kind in NYXO_SIDES:
            rec = bins.get(kind)
            if not isinstance(rec, dict):
                camp_errors.append("missing binary record %s" % kind)
                continue
            bp = Path(rec.get("path", ""))
            if not bp.exists():
                camp_errors.append("binary missing for %s: %s" % (kind, bp))
                continue
            actual = sha256_file(bp)
            if actual != rec.get("sha256"):
                camp_errors.append("binary hash mismatch for %s" % kind)
            if rec.get("bytes") != bp.stat().st_size:
                camp_errors.append("binary size mismatch for %s" % kind)
            hash_to_kinds.setdefault(actual, []).append(kind)
        for h, kinds in hash_to_kinds.items():
            if len(kinds) > 1:
                camp_errors.append("sides share an identical binary hash: %s" % kinds)
        pin_specs = {
            "m14": (protocol.get("compiler_config") or {}).get("primary_m14") or {},
            "m13_control": (protocol.get("compiler_config") or {}).get("control_m13_control") or {},
        }
        for kind, pin in pin_specs.items():
            rec = bins.get(kind) or {}
            if not pin.get("binary_sha256") or not pin.get("binary_bytes"):
                camp_errors.append("protocol missing pinned binary record for %s" % kind)
                continue
            if rec.get("sha256") != pin.get("binary_sha256"):
                camp_errors.append(
                    "%s binary sha256=%r != protocol pin %r"
                    % (kind, rec.get("sha256"), pin.get("binary_sha256"))
                )
            if rec.get("bytes") != pin.get("binary_bytes"):
                camp_errors.append(
                    "%s binary bytes=%r != protocol pin %r"
                    % (kind, rec.get("bytes"), pin.get("binary_bytes"))
                )
    gcheck("campaign_run_manifest", not camp_errors,
           "campaign_run.json ok=true, %d/%d steps exit 0, written, SHA-256 match raw block files, "
           "step order matches ABBA design, source hashes match current sources and protocol/scripts, "
           "2 distinct side binaries present, hash-matched and equal to protocol pin records"
           % (len(EXPECTED_STEP_OUTPUTS), len(EXPECTED_STEP_OUTPUTS))
           if not camp_errors else "; ".join(camp_errors[:8]))

    hist_artifacts = [
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_13.md",
        "benchmarks/ai/benchmark_protocol_m13.json",
        "benchmarks/ai/results/comparison_m13.json",
        "benchmarks/ai/results/comparison_m13.md",
        "benchmarks/ai/results/methodology_audit_m13.json",
        "benchmarks/ai/protocol13_manifest.json",
        "benchmarks/ai/PROTOCOL_13_SCORECARD.md",
        "benchmarks/ai/results/raw_m13/campaign_run.json",
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_12.md",
        "benchmarks/ai/benchmark_protocol_m12.json",
        "benchmarks/ai/results/comparison_m12.json",
        "benchmarks/ai/results/comparison_m12.md",
        "benchmarks/ai/results/methodology_audit_m12.json",
        "benchmarks/ai/protocol12_manifest.json",
        "benchmarks/ai/PROTOCOL_12_SCORECARD.md",
        "benchmarks/ai/results/raw_m12/campaign_run.json",
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_11.md",
        "benchmarks/ai/benchmark_protocol_m11.json",
        "benchmarks/ai/results/comparison_m11.json",
        "benchmarks/ai/results/comparison_m11.md",
        "benchmarks/ai/results/methodology_audit_m11.json",
        "benchmarks/ai/protocol11_manifest.json",
        "benchmarks/ai/PROTOCOL_11_SCORECARD.md",
        "benchmarks/ai/results/raw_m11/campaign_run.json",
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_10.md",
        "benchmarks/ai/benchmark_protocol_m10.json",
        "benchmarks/ai/results/comparison_m10.json",
        "benchmarks/ai/results/comparison_m10.md",
        "benchmarks/ai/results/methodology_audit_m10.json",
        "benchmarks/ai/protocol10_manifest.json",
        "benchmarks/ai/PROTOCOL_10_SCORECARD.md",
        "benchmarks/ai/results/raw_m10/campaign_run.json",
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_9.md",
        "benchmarks/ai/benchmark_protocol_m9.json",
        "benchmarks/ai/results/comparison_m9.json",
        "benchmarks/ai/results/comparison_m9.md",
        "benchmarks/ai/results/methodology_audit_m9.json",
        "benchmarks/ai/protocol9_manifest.json",
        "benchmarks/ai/PROTOCOL_9_SCORECARD.md",
        "benchmarks/ai/results/raw_m9/campaign_run.json",
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_8.md",
        "benchmarks/ai/benchmark_protocol_m8.json",
        "benchmarks/ai/results/comparison_m8.json",
        "benchmarks/ai/results/comparison_m8.md",
        "benchmarks/ai/results/methodology_audit_m8.json",
        "benchmarks/ai/protocol8_manifest.json",
        "benchmarks/ai/PROTOCOL_8_SCORECARD.md",
        "benchmarks/ai/results/raw_m8/campaign_run.json",
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md",
        "benchmarks/ai/benchmark_protocol_m7.json",
        "benchmarks/ai/results/comparison_m7.json",
        "benchmarks/ai/results/comparison_m7.md",
        "benchmarks/ai/results/methodology_audit_m7.json",
        "benchmarks/ai/mission7_manifest.json",
        "benchmarks/ai/MISSION_7_SCORECARD.md",
        "benchmarks/ai/results/raw_m7/campaign_run.json",
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md",
        "benchmarks/ai/benchmark_protocol_m6.json",
        "benchmarks/ai/results/comparison_m6.json",
        "benchmarks/ai/results/comparison_m6.md",
        "benchmarks/ai/results/methodology_audit_m6.json",
        "benchmarks/ai/mission6_manifest.json",
        "benchmarks/ai/MISSION_6_SCORECARD.md",
        "benchmarks/ai/results/raw_m6/campaign_run.json",
    ]
    hist_artifacts_missing = [p for p in hist_artifacts if not (ROOT / p).exists()]
    gcheck("historical_protocol_13_0_artifacts_present", not hist_artifacts_missing,
           "Protocol 6.0/7.0/8.0/9.0/10.0/11.0/12.0/13.0 artifacts present and untouched (all hashes verified above): "
           + ", ".join(hist_artifacts) if not hist_artifacts_missing
           else "missing: " + ", ".join(hist_artifacts_missing))

    # ---------------- reference sources ----------------------------------
    reference_sources = []
    missing_ref = []
    for p in REFERENCE_FILES:
        if p.exists():
            reference_sources.append({
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(p), "bytes": p.stat().st_size,
            })
        else:
            missing_ref.append(str(p))
    gcheck("reference_sources_present", not missing_ref,
           "all %d Protocol 14.0 source/harness/reference files present" % len(REFERENCE_FILES)
           if not missing_ref else "missing: " + ", ".join(missing_ref))

    cfg["env_by_side"] = env_by_side
    cfg["env_py"] = env_py
    cfg["hist_results"] = hist_results
    cfg["reference_sources"] = reference_sources
    cfg["missing_ref"] = missing_ref
    cfg["parse_errors"] = parse_errors
    cfg["raw_hashes"] = raw_hashes

    # ---------------- per-row validation ---------------------------------
    row_checks = {rid: [] for rid in proto_ids}

    def rcheck(rid, kind, passed, detail):
        row_checks[rid].append({"kind": kind, "passed": bool(passed), "detail": detail})

    def get_row(side, b, rid):
        bo = raw[side].get(b)
        if not isinstance(bo, dict):
            return None
        for r in bo.get("benchmarks", []):
            if r.get("name") == rid:
                return r
        return None

    pooled = {side: {} for side in SIDES}
    pooled_extras = {side: {} for side in SIDES}

    for rid in proto_ids:
        proto = proto_map[rid]
        val = proto.get("validation") or {}
        kind = val.get("kind")
        matched = bool(proto.get("reference_available"))
        side_order = list(NYXO_SIDES) + (["python_m5"] if matched else [])

        samples = {s: [] for s in side_order}
        fp_blocks = {s: [] for s in side_order}
        extras_blocks = {s: [] for s in side_order}
        extras_by_side = {s: [] for s in side_order}
        block_medians = {s: [] for s in side_order}
        all_rows_side = {s: [] for s in side_order}
        rate_units = {s: [] for s in side_order}
        flops_seen = {s: [] for s in side_order}

        finite_ok = True
        arithmetic_errors = []
        positive_errors = []
        stat_errors = []
        schedule_errors = []

        for side in side_order:
            for b in BLOCKS:
                row = get_row(side, b, rid)
                if row is None:
                    arithmetic_errors.append("%s block%d missing row" % (side, b))
                    continue
                all_rows_side[side].append((b, row))
                if not all_finite_recursive(row):
                    finite_ok = False
                raw_t = row.get("raw_timings_ms")
                if not isinstance(raw_t, list):
                    arithmetic_errors.append("%s block%d raw_timings_ms missing" % (side, b))
                    continue
                unit = row.get("rate_unit")
                rate_units[side].append(unit)
                if len(raw_t) != proto["reps"]:
                    schedule_errors.append("%s b%d len(raw)=%d expected %d"
                                           % (side, b, len(raw_t), proto["reps"]))
                if row.get("iters") != proto["reps"]:
                    schedule_errors.append("%s b%d iters=%r expected %d"
                                           % (side, b, row.get("iters"), proto["reps"]))
                if row.get("warmup") != proto["warmup"]:
                    schedule_errors.append("%s b%d warmup=%r expected %d"
                                           % (side, b, row.get("warmup"), proto["warmup"]))
                if unit != EXPECTED_UNITS[rid]:
                    arithmetic_errors.append("%s b%d rate_unit=%r expected %r"
                                             % (side, b, unit, EXPECTED_UNITS[rid]))
                if not raw_t or not all(finite_positive(x) for x in raw_t):
                    positive_errors.append("%s b%d has non-finite/non-positive raw samples" % (side, b))
                    continue
                samples[side].extend(raw_t)
                block_medians[side].append(median(raw_t))
                if abs(row.get("total_ms", 0.0) - sum(raw_t)) > 2e-3 + 1e-6 * len(raw_t):
                    arithmetic_errors.append("%s b%d total_ms=%.6f sum(raw)=%.6f"
                                             % (side, b, row.get("total_ms", -1), sum(raw_t)))
                row_med = median(raw_t)
                if abs(row.get("per_iter_ms", 0.0) - row_med) > 2e-6:
                    arithmetic_errors.append("%s b%d per_iter_ms=%.8f median(raw)=%.8f"
                                             % (side, b, row.get("per_iter_ms", -1), row_med))
                exp_rate = expected_rate(row, row_med)
                if exp_rate is None or abs(row.get("rate", -1) - exp_rate) > 2e-3 + 1e-6 * abs(exp_rate):
                    arithmetic_errors.append("%s b%d rate=%r expected=%.6f"
                                             % (side, b, row.get("rate"), exp_rate or -1))
                fp = row.get("flops_per_iter")
                if rid in EXPECTED_FLOPS:
                    flops_seen[side].append(fp)
                    if not finite_positive(fp) or abs(fp - EXPECTED_FLOPS[rid]) > 1e-4:
                        arithmetic_errors.append("%s b%d flops_per_iter=%r expected %.1f"
                                                 % (side, b, fp, EXPECTED_FLOPS[rid]))
                    exp_gf = float(fp) * float(row.get("rate", 0.0)) / 1e9
                    if not finite_nonneg(row.get("gflops")) or abs(row["gflops"] - exp_gf) > 1e-6 + 1e-6 * abs(exp_gf):
                        arithmetic_errors.append("%s b%d gflops=%r expected=%.9f"
                                                 % (side, b, row.get("gflops"), exp_gf))
                else:
                    if fp is not None or row.get("gflops") is not None:
                        arithmetic_errors.append("%s b%d unexpected flops/gflops" % (side, b))
                st = describe_samples(raw_t)
                reported = row.get("statistics") or {}
                for key in ("n", "median_ms", "mean_ms", "std_ms", "min_ms", "max_ms",
                            "ci95_low_ms", "ci95_high_ms"):
                    if key not in reported or abs(float(reported[key]) - float(st[key])) > 2e-6:
                        stat_errors.append("%s b%d stats.%s=%r recomputed=%r"
                                           % (side, b, key, reported.get(key), st.get(key)))
                if reported.get("ci95_method") != st.get("ci95_method"):
                    stat_errors.append("%s b%d ci95_method mismatch" % (side, b))
                fp_obj = row.get("fingerprint")
                if fp_obj is not None:
                    fp_blocks[side].append(fp_obj)
                extras = extract_extras(row)
                extras_blocks[side].append((b, extras))
                extras_by_side[side].append(extras)

        for side in side_order:
            pooled_extras[side][rid] = dict(extras_by_side[side][0]) if extras_by_side[side] else {}
            arr = samples[side]
            if arr:
                pstats = dict(describe_samples(arr), raw_available=True, pooled_across_blocks=len(BLOCKS))
                pstats["p50_ms"] = pstats["median_ms"]
                pstats["p95_ms"] = round(float(np.percentile(arr, 95, method="linear")), 6)
            else:
                pstats = None
            pooled[side][rid] = {
                "raw": list(arr),
                "median_exact": median(arr) if arr else None,
                "statistics": pstats,
                "block_medians": list(block_medians[side]),
                "fingerprint": fp_blocks[side][0] if fp_blocks[side] else None,
                "rate_unit": rate_units[side][0] if rate_units[side] else None,
                "samples_by_block": {str(b): (get_row(side, b, rid) or {}).get("raw_timings_ms", [])
                                     for b in BLOCKS},
            }

        # 1) arithmetic + schedule
        rcheck(rid, "raw_arithmetic", not arithmetic_errors,
               "per-block total_ms/median/rate/flops/gflops and sample count=%d verified on all blocks and sides" % proto["reps"]
               if not arithmetic_errors else "; ".join(arithmetic_errors[:8]))
        rcheck(rid, "schedule_and_warmup", not schedule_errors,
               "iters=%d and warmup=%d match protocol on every block and side"
               % (proto["reps"], proto["warmup"])
               if not schedule_errors else "; ".join(schedule_errors[:8]))
        rcheck(rid, "raw_samples_finite_positive", not positive_errors,
               "all raw per-rep timing samples finite and positive on all sides"
               if not positive_errors else "; ".join(positive_errors[:8]))
        rcheck(rid, "statistics_match_raw", not stat_errors,
               "n/median/mean/std/min/max/ci95/ci95_method match describe_samples within 2e-6 ms on all sides"
               if not stat_errors else "; ".join(stat_errors[:8]))
        rcheck(rid, "all_numeric_values_finite", finite_ok,
               "all numeric values in raw rows finite" if finite_ok else "non-finite numeric value present")
        if rid in EXPECTED_FLOPS:
            flops_ok = all(
                bool(flops_seen[s]) and all(abs(x - EXPECTED_FLOPS[rid]) <= 1e-4 for x in flops_seen[s])
                for s in side_order
            )
            rcheck(rid, "work_per_iter_consistent", flops_ok,
                   "flops_per_iter=%.1f constant across blocks and all sides" % EXPECTED_FLOPS[rid]
                   if flops_ok else "flops_per_iter mismatch on one or more sides")

        # 2) deterministic fields across blocks and sides
        det_fields = ("name", "category", "shape", "dtype", "warmup", "iters", "rate_unit")
        det_errors = []
        base_fields = {}
        for side in side_order:
            rows_side = all_rows_side[side]
            if not rows_side:
                continue
            base = rows_side[0][1]
            base_fields[side] = base
            for b, row in rows_side[1:]:
                for f in det_fields:
                    if row.get(f) != base.get(f):
                        det_errors.append("%s b%d %s=%r != block1 %r"
                                          % (side, b, f, row.get(f), base.get(f)))
        nb = base_fields.get("m14")
        if nb is not None:
            for side, pb in base_fields.items():
                if side == "m14":
                    continue
                for f in det_fields:
                    if nb.get(f) != pb.get(f):
                        det_errors.append("side mismatch %s: %s=%r m14=%r"
                                          % (side, f, pb.get(f), nb.get(f)))
            for f in ("category", "dtype"):
                if nb.get(f) != proto.get(f):
                    det_errors.append("m14 %s=%r != protocol row %s=%r"
                                      % (f, nb.get(f), f, proto.get(f)))
        rcheck(rid, "deterministic_fields", not det_errors,
               "name/category/shape/dtype/warmup/iters/rate_unit constant across blocks and all sides; "
               "category/dtype equal protocol row"
               if not det_errors else "; ".join(det_errors[:8]))

        # 3) deterministic extras across blocks
        ex_errors = []
        for side in side_order:
            entries = extras_blocks[side]
            if not entries:
                continue
            base_ex = entries[0][1]
            for b, ex in entries[1:]:
                if ex != base_ex:
                    ex_errors.append("%s b%d extras differ from block1: %r vs %r" % (side, b, ex, base_ex))
        rcheck(rid, "deterministic_extras_constant", not ex_errors,
               "deterministic extras constant across %d blocks on every side" % len(BLOCKS)
               if not ex_errors else "; ".join(ex_errors[:4]))

        # 4) row-kind-specific correctness
        def metadata_errors(ex, side):
            errs = []
            declared = set(val.get("nyxo_only_extras") or [])
            bad = declared - ALLOWED_NYXO_METADATA_EXTRAS
            if bad:
                errs.append("protocol declares non-allowlisted metadata extras %s" % sorted(bad))
            overrides_eq = (val.get("required_equals_overrides") or {})
            overrides_min = (val.get("required_min_overrides") or {})
            if set(overrides_eq) - set(NYXO_SIDES) or set(overrides_min) - set(NYXO_SIDES):
                errs.append("protocol metadata overrides name unknown sides")
            req_eq = dict(val.get("required_equals") or {})
            req_eq.update(overrides_eq.get(side) or {})
            req_min = dict(val.get("required_min") or {})
            req_min.update(overrides_min.get(side) or {})
            for key, expected in req_eq.items():
                if key not in ex:
                    errs.append("%s missing metadata %s" % (side, key))
                elif ex.get(key) != expected:
                    errs.append("%s %s=%r expected %r" % (side, key, ex.get(key), expected))
            for key, minimum in req_min.items():
                v = ex.get(key)
                if not finite_number(v) or v < float(minimum):
                    errs.append("%s %s=%r expected >= %r" % (side, key, v, minimum))
            for key, sub in (val.get("required_contains") or {}).items():
                v = ex.get(key)
                if not isinstance(v, str) or sub not in v:
                    errs.append("%s %s=%r expected to contain %r" % (side, key, v, sub))
            for key in (val.get("required_true") or []):
                if ex.get(key) is not True:
                    errs.append("%s %s=%r expected true" % (side, key, ex.get(key)))
            return errs

        def no_fp_check(label="row"):
            bad = []
            for side in side_order:
                fp0 = pooled[side][rid]["fingerprint"]
                if fp0 is not None:
                    bad.append("%s has unexpected fingerprint %r" % (side, fp0))
            rcheck(rid, "no_output_fingerprint_expected", not bad,
                   "%s carries no output fingerprint on any side" % label if not bad
                   else "; ".join(bad[:8]))

        rf_ex = pooled_extras["python_m5"].get(rid, {}) if matched else {}

        if matched and kind == "scalar_result":
            no_fp_check("scalar-result row")
            num_eq = val.get("numeric_equal") or {}
            str_eq = val.get("exact_string_equal") or {}
            declared_shared = set(num_eq) | set(str_eq)
            declared_nx = declared_shared | set(val.get("nyxo_only_extras") or [])
            scalar_errors = []
            if set(rf_ex) != declared_shared:
                scalar_errors.append("reference extras keys=%s expected shared=%s"
                                     % (sorted(rf_ex), sorted(declared_shared)))
            for side in NYXO_SIDES:
                ex = pooled_extras[side].get(rid, {})
                if set(ex) != declared_nx:
                    scalar_errors.append("%s extras keys=%s expected shared+metadata=%s"
                                         % (side, sorted(ex), sorted(declared_nx)))
                for key, tol in num_eq.items():
                    a, b = ex.get(key), rf_ex.get(key)
                    if not finite_number(a) or not finite_number(b) or abs(a - b) > float(tol):
                        scalar_errors.append("%s %s nyxo=%r ref=%r tol=%s" % (side, key, a, b, tol))
                for key, expected in str_eq.items():
                    a, b = ex.get(key), rf_ex.get(key)
                    if a != expected or b != expected:
                        scalar_errors.append("%s %s nyxo=%r ref=%r expected=%r" % (side, key, a, b, expected))
            rcheck(rid, "scalar_result_matches_reference", not scalar_errors,
                   "shared scalar result matches reference exactly on both NYXO sides: numeric=%s strings=%s"
                   % (num_eq or "{}", {k: str(v)[:24] for k, v in str_eq.items()} or "{}")
                   if not scalar_errors else "; ".join(scalar_errors[:8]))
            meta_errs = []
            for side in NYXO_SIDES:
                meta_errs.extend(metadata_errors(pooled_extras[side].get(rid, {}), side))
            rcheck(rid, "nyxo_metadata_contract", not meta_errs,
                   "declared NYXO metadata keys and required equals/min/contains/true checks pass on both NYXO sides"
                   if not meta_errs else "; ".join(meta_errs[:8]))

        elif matched and kind == "numeric_fingerprint":
            fp_errors = []
            rf_fp = pooled["python_m5"][rid]["fingerprint"]
            exp_numel = (val.get("numeric_equal_exact") or {}).get("numel")
            if rf_fp is None:
                fp_errors.append("reference fingerprint missing")
            else:
                if len(set(json.dumps(x, sort_keys=True) for x in fp_blocks["python_m5"])) != 1:
                    fp_errors.append("reference fingerprint differs across blocks")
                if exp_numel is not None and rf_fp.get("numel") != exp_numel:
                    fp_errors.append("reference numel=%r expected %r" % (rf_fp.get("numel"), exp_numel))
                for f in FINGERPRINT_FIELDS:
                    if not finite_number(rf_fp.get(f)):
                        fp_errors.append("reference %s non-numeric (%r)" % (f, rf_fp.get(f)))
            for side in NYXO_SIDES:
                nx_fp = pooled[side][rid]["fingerprint"]
                if nx_fp is None:
                    fp_errors.append("%s fingerprint missing" % side)
                    continue
                if len(set(json.dumps(x, sort_keys=True) for x in fp_blocks[side])) != 1:
                    fp_errors.append("%s fingerprint differs across blocks" % side)
                if exp_numel is not None and nx_fp.get("numel") != exp_numel:
                    fp_errors.append("%s numel=%r expected %r" % (side, nx_fp.get("numel"), exp_numel))
                if rf_fp is None:
                    continue
                for f in FINGERPRINT_FIELDS:
                    a, b = nx_fp.get(f), rf_fp.get(f)
                    if not finite_number(a) or not finite_number(b):
                        fp_errors.append("%s %s non-numeric (%r, %r)" % (side, f, a, b))
                        continue
                    tol = NUMERIC_FP_TOL_REL * max(1.0, abs(a), abs(b)) + NUMERIC_FP_TOL_FLOOR
                    if abs(a - b) > tol:
                        fp_errors.append("%s %s=%.9g ref=%.9g diff=%.3g tol=%.3g"
                                         % (side, f, a, b, abs(a - b), tol))
            rcheck(rid, "fingerprint_determinism_and_tolerance", not fp_errors,
                   "fingerprints constant across %d blocks on all sides; numel=%s; first/sum/abs_sum within "
                   "2e-4*max(1,|a|,|b|)+1e-5 on both NYXO sides vs reference" % (len(BLOCKS), (rf_fp or {}).get("numel"))
                   if not fp_errors else "; ".join(fp_errors[:8]))

            cross_errors = []
            fps_nx = {s: pooled[s][rid]["fingerprint"] for s in NYXO_SIDES}
            a, b = fps_nx.get("m14"), fps_nx.get("m13_control")
            if a is not None and b is not None:
                if a.get("numel") != b.get("numel"):
                    cross_errors.append("m14 vs m13_control numel %r vs %r"
                                        % (a.get("numel"), b.get("numel")))
                for f in FINGERPRINT_FIELDS:
                    x, y = a.get(f), b.get(f)
                    if not finite_number(x) or not finite_number(y):
                        cross_errors.append("m14 vs m13_control %s non-numeric" % f)
                        continue
                    tol = NUMERIC_FP_TOL_REL * max(1.0, abs(x), abs(y)) + NUMERIC_FP_TOL_FLOOR
                    if abs(x - y) > tol:
                        cross_errors.append("m14 vs m13_control %s %.9g vs %.9g" % (f, x, y))
            elif a is None or b is None:
                cross_errors.append("missing NYXO fingerprint(s)")
            rcheck(rid, "cross_side_fingerprint_agreement", not cross_errors,
                   "both NYXO sides agree on fingerprint numel and fields within the protocol tolerance"
                   if not cross_errors else "; ".join(cross_errors[:8]))

            num_extras = val.get("numeric_equal_extras") or {}
            declared_shared = set(num_extras)
            declared_nx = declared_shared | set(val.get("nyxo_only_extras") or [])
            shared_errors = []
            if set(rf_ex) != declared_shared:
                shared_errors.append("reference extras keys=%s expected shared=%s"
                                     % (sorted(rf_ex), sorted(declared_shared)))
            for side in NYXO_SIDES:
                ex = pooled_extras[side].get(rid, {})
                if set(ex) != declared_nx:
                    shared_errors.append("%s extras keys=%s expected shared+metadata=%s"
                                         % (side, sorted(ex), sorted(declared_nx)))
                for key, tol in num_extras.items():
                    a, b = ex.get(key), rf_ex.get(key)
                    if not finite_number(a) or not finite_number(b) or abs(a - b) > float(tol):
                        shared_errors.append("%s %s nyxo=%r ref=%r tol=%s" % (side, key, a, b, tol))
            rcheck(rid, "shared_deterministic_extras_equal", not shared_errors,
                   "declared shared extras match within tolerance on both NYXO sides: %s" % (num_extras or "{}")
                   if not shared_errors else "; ".join(shared_errors[:8]))
            meta_errs = []
            for side in NYXO_SIDES:
                meta_errs.extend(metadata_errors(pooled_extras[side].get(rid, {}), side))
            rcheck(rid, "nyxo_metadata_contract", not meta_errs,
                   "declared NYXO optimizer/engine metadata keys and required equals/min/contains checks pass on both NYXO sides"
                   if not meta_errs else "; ".join(meta_errs[:8]))

        elif matched and kind == "training_step":
            no_fp_check("training-step row")
            need = ("parameters", "loss_first_measured", "loss_last_measured", "loss_decreased")
            num_eq = val.get("numeric_equal") or {}
            flags_true = val.get("flags_true") or []
            declared_shared = set(need)
            declared_nx = declared_shared | set(val.get("nyxo_only_extras") or [])
            param_errors = []
            det_eq = val.get("deterministic_equal") or []
            if "parameters" not in det_eq:
                param_errors.append("protocol validation does not declare parameters deterministic_equal")
            rule = val.get("rule", "")
            m = re.search(r"identical parameter count \((\d+)\)", rule)
            exp_params = int(m.group(1)) if m else None
            if set(rf_ex) != declared_shared:
                param_errors.append("reference training extras keys=%s expected=%s"
                                    % (sorted(rf_ex), sorted(declared_shared)))
            if exp_params is not None and rf_ex.get("parameters") != exp_params:
                param_errors.append("reference parameters=%r protocol expects %s"
                                    % (rf_ex.get("parameters"), exp_params))
            for side in NYXO_SIDES:
                ex = pooled_extras[side].get(rid, {})
                if set(ex) != declared_nx:
                    param_errors.append("%s training extras keys=%s expected=%s"
                                        % (side, sorted(ex), sorted(declared_nx)))
                if ex.get("parameters") != rf_ex.get("parameters"):
                    param_errors.append("%s parameters=%r ref=%r"
                                        % (side, ex.get("parameters"), rf_ex.get("parameters")))
                if exp_params is not None and ex.get("parameters") != exp_params:
                    param_errors.append("%s parameters=%r protocol expects %s"
                                        % (side, ex.get("parameters"), exp_params))
            rcheck(rid, "training_parameters_match", not param_errors,
                   "parameters=%s identical across blocks, both NYXO sides, reference and protocol rule"
                   % rf_ex.get("parameters") if not param_errors else "; ".join(param_errors[:6]))

            loss_errors = []
            for side in side_order:
                ex = pooled_extras[side].get(rid, {})
                first, last = ex.get("loss_first_measured"), ex.get("loss_last_measured")
                if not finite_number(first) or not finite_number(last):
                    loss_errors.append("%s losses non-numeric" % side)
                    continue
                if not (last < first):
                    loss_errors.append("%s loss does not decrease (%.8f -> %.8f)" % (side, first, last))
                if ex.get("loss_decreased") is not True:
                    loss_errors.append("%s loss_decreased=%r" % (side, ex.get("loss_decreased")))
            rcheck(rid, "training_loss_decreased", not loss_errors,
                   "loss_last_measured < loss_first_measured and loss_decreased=true on all sides"
                   if not loss_errors else "; ".join(loss_errors[:8]))

            match_errors = []
            for side in NYXO_SIDES:
                ex = pooled_extras[side].get(rid, {})
                for key, tol in num_eq.items():
                    a, b = ex.get(key), rf_ex.get(key)
                    if not finite_number(a) or not finite_number(b) or abs(a - b) > float(tol):
                        match_errors.append("%s %s nyxo=%r ref=%r tol=%s" % (side, key, a, b, tol))
                for key in flags_true:
                    if ex.get(key) is not True or rf_ex.get(key) is not True:
                        match_errors.append("%s %s nyxo=%r ref=%r expected true"
                                            % (side, key, ex.get(key), rf_ex.get(key)))
            rcheck(rid, "training_losses_match_reference", not match_errors,
                   "loss_first/loss_last match reference within %s and flags_true=%s on both NYXO sides: "
                   "ref=(%r, %r)" % (num_eq, flags_true, rf_ex.get("loss_first_measured"),
                                     rf_ex.get("loss_last_measured"))
                   if not match_errors else "; ".join(match_errors[:8]))
            meta_errs = []
            for side in NYXO_SIDES:
                meta_errs.extend(metadata_errors(pooled_extras[side].get(rid, {}), side))
            rcheck(rid, "nyxo_metadata_contract", not meta_errs,
                   "declared NYXO training metadata keys and required equals/contains checks pass on both NYXO sides"
                   if not meta_errs else "; ".join(meta_errs[:8]))

        elif (not matched) and kind == "nyxo_only_self_check":
            no_fp_check("NYXO-only AOT row")
            self_errors = []
            allowed_extras = set(val.get("allowed_extras") or [])
            if allowed_extras - AOT_ONLY_EXTRAS:
                self_errors.append("protocol allows unexpected AOT extras %s"
                                   % sorted(allowed_extras - AOT_ONLY_EXTRAS))
            for side in NYXO_SIDES:
                ex = pooled_extras[side].get(rid, {})
                if set(ex) != allowed_extras:
                    self_errors.append("%s AOT extras keys=%s expected=%s"
                                       % (side, sorted(ex), sorted(allowed_extras)))
                for key, expected in (val.get("expected_extras") or {}).items():
                    if ex.get(key) != expected:
                        self_errors.append("%s %s=%r expected %r" % (side, key, ex.get(key), expected))
                self_errors.extend(metadata_errors(ex, side))
            rcheck(rid, "nyxo_only_self_check", not self_errors,
                   "result_value=20000100000, aot_subprocess=true, aot_entry_printed_result=true, "
                   "aot_instructions>=1, extras keys/values deterministic, no fingerprint on both NYXO sides"
                   if not self_errors else "; ".join(self_errors[:8]))

        else:
            rcheck(rid, "row_kind_supported", False,
                   "unsupported protocol validation kind=%r reference_available=%r"
                   % (kind, proto.get("reference_available")))

    # ---------------- NYXO-internal pair parity checks -------------------
    pair_groups = {}
    for rid in proto_ids:
        pid, _role = pair_meta(rid)
        if pid:
            pair_groups.setdefault(pid, []).append(rid)
    pair_parity_failed = []
    for pid in sorted(pair_groups):
        members = pair_groups[pid]
        if len(members) != 2:
            pair_parity_failed.append("pair %s has %d members (expected 2)" % (pid, len(members)))
            for m in members:
                rcheck(m, "pair_fingerprint_parity", False, "pair %s has %d members" % (pid, len(members)))
            continue
        roles = {pair_meta(m)[1]: m for m in members}
        if set(roles) not in ({"legacy", "uir"}, {"unfused", "fused"}):
            pair_parity_failed.append("pair %s has unexpected roles %s" % (pid, sorted(roles)))
            for m in members:
                rcheck(m, "pair_fingerprint_parity", False, "pair %s has unexpected roles %s" % (pid, sorted(roles)))
            continue
        base_rid = roles.get("legacy") or roles.get("unfused")
        cand_rid = roles.get("uir") or roles.get("fused")
        fp_failures = []
        ok_sides = 0
        fp_last = None
        for side in NYXO_SIDES:
            fp_base = pooled[side][base_rid]["fingerprint"] if base_rid else None
            fp_cand = pooled[side][cand_rid]["fingerprint"] if cand_rid else None
            fp_last = fp_base
            same = (fp_base is not None and fp_cand is not None
                    and json.dumps(fp_base, sort_keys=True) == json.dumps(fp_cand, sort_keys=True))
            if same:
                ok_sides += 1
            else:
                fp_failures.append("side %s: baseline=%r candidate=%r" % (side, fp_base, fp_cand))
        if not fp_failures:
            for m in members:
                rcheck(m, "pair_fingerprint_parity", True,
                       "pair %s: baseline/candidate NYXO fingerprints bit-identical on both NYXO sides (%s)"
                       % (pid, fp_last))
        else:
            pair_parity_failed.append("pair %s: %d/%d sides identical (%s)"
                                      % (pid, ok_sides, len(NYXO_SIDES), fp_failures[0][:160]))
            for m in members:
                rcheck(m, "pair_fingerprint_parity", False,
                       "pair %s: %d/%d NYXO sides bit-identical; %s"
                       % (pid, ok_sides, len(NYXO_SIDES), "; ".join(fp_failures[:4])))
    gcheck("nyxo_internal_pair_parity", not pair_parity_failed,
           "all %d NYXO-internal pairs (%s) have bit-identical output fingerprints on both NYXO sides"
           % (len(pair_groups), ", ".join(sorted(pair_groups)))
           if not pair_parity_failed else "; ".join(pair_parity_failed[:8]))

    # ---------------- compare and classify -------------------------------
    results = []
    for idx, rid in enumerate(proto_ids):
        proto = proto_map[rid]
        matched = bool(proto.get("reference_available"))
        checks = row_checks[rid]
        raw0 = get_row("m14", 1, rid) or {}
        side_results = {}
        throughput_records = []
        close_records = []
        for side in NYXO_SIDES:
            nx = pooled[side][rid]
            rf = pooled["python_m5"].get(rid) if matched else None
            if not nx["raw"]:
                side_results[side] = {
                    "side": side, "role": SIDE_ROLE[side],
                    "T_NYXO_ms": None, "T_ref_ms": None, "R_t": None, "S": None, "S_exact": None,
                    "P_NYXO": None, "P_ref": None, "rate_unit": nx["rate_unit"],
                    "R_throughput": None, "throughput_inverse_consistent": None,
                    "nyxo_faster": None, "close_comparison": None,
                    "nyxo_statistics": nx["statistics"], "reference_statistics": None,
                    "nyxo_block_medians_ms": [], "reference_block_medians_ms": [],
                    "nyxo_raw_count": 0, "reference_raw_count": 0,
                    "nyxo_fingerprint": nx["fingerprint"], "reference_fingerprint": None,
                    "bootstrap_S": None, "mann_whitney": None, "welch": None, "p_value": None,
                    "classification": "INVALID", "verdict": "missing_data", "verified": False,
                    "nyxo_extra": dict(pooled_extras[side].get(rid, {})), "reference_extra": {},
                }
                continue
            if not matched:
                T_n = nx["median_exact"]
                P_n = 1000.0 / T_n if nx["rate_unit"] in ("ops/s", "steps/s") else None
                side_results[side] = {
                    "side": side, "role": SIDE_ROLE[side],
                    "T_NYXO_ms": round(T_n, 6), "T_ref_ms": None, "R_t": None, "S": None, "S_exact": None,
                    "P_NYXO": round(P_n, 6) if P_n is not None else None, "P_ref": None,
                    "rate_unit": nx["rate_unit"], "R_throughput": None,
                    "throughput_inverse_consistent": None, "nyxo_faster": None, "close_comparison": False,
                    "nyxo_statistics": nx["statistics"], "reference_statistics": None,
                    "nyxo_block_medians_ms": [round(x, 6) for x in nx["block_medians"]],
                    "reference_block_medians_ms": [],
                    "nyxo_raw_count": len(nx["raw"]), "reference_raw_count": 0,
                    "nyxo_fingerprint": nx["fingerprint"], "reference_fingerprint": None,
                    "bootstrap_S": None, "mann_whitney": None, "welch": None, "p_value": None,
                    "classification": "NYXO-ONLY", "verdict": "nyxo_only_no_external_reference",
                    "verified": False,
                    "nyxo_extra": dict(pooled_extras[side].get(rid, {})), "reference_extra": {},
                }
                continue
            if rf is None or not rf["raw"]:
                side_results[side] = {
                    "side": side, "role": SIDE_ROLE[side],
                    "T_NYXO_ms": round(nx["median_exact"], 6), "T_ref_ms": None, "R_t": None,
                    "S": None, "S_exact": None, "P_NYXO": None, "P_ref": None,
                    "rate_unit": nx["rate_unit"], "R_throughput": None,
                    "throughput_inverse_consistent": None, "nyxo_faster": None, "close_comparison": None,
                    "nyxo_statistics": nx["statistics"], "reference_statistics": None,
                    "nyxo_block_medians_ms": [round(x, 6) for x in nx["block_medians"]],
                    "reference_block_medians_ms": [],
                    "nyxo_raw_count": len(nx["raw"]), "reference_raw_count": 0,
                    "nyxo_fingerprint": nx["fingerprint"], "reference_fingerprint": None,
                    "bootstrap_S": None, "mann_whitney": None, "welch": None, "p_value": None,
                    "classification": "INVALID", "verdict": "missing_data", "verified": False,
                    "nyxo_extra": dict(pooled_extras[side].get(rid, {})), "reference_extra": {},
                }
                continue
            T_n = nx["median_exact"]
            T_r = rf["median_exact"]
            R_t = T_n / T_r
            S = T_r / T_n
            if nx["rate_unit"] in ("ops/s", "steps/s"):
                P_n = 1000.0 / T_n
                P_r = 1000.0 / T_r
            else:
                P_n = P_r = None
            R_thr = (P_n / P_r) if (P_n is not None and P_r is not None) else None
            cons = (R_thr is not None and abs(R_thr - 1.0 / R_t) <= 1e-3 * max(1.0, abs(R_thr)))
            close = 0.95 <= S <= 1.05
            mw = mann_whitney(nx["raw"], rf["raw"])
            wt = welch_test(nx["raw"], rf["raw"])
            boot = bootstrap_ratio(nx["raw"], rf["raw"], "%s|%s|python_m5" % (rid, side))
            throughput_records.append((side, cons, R_thr, R_t))
            if close:
                close_records.append((side, len(nx["raw"]), len(rf["raw"])))
            side_results[side] = {
                "side": side, "role": SIDE_ROLE[side],
                "T_NYXO_ms": round(T_n, 6), "T_ref_ms": round(T_r, 6),
                "R_t": round(R_t, 6), "S": round(S, 6), "S_exact": S,
                "P_NYXO": round(P_n, 6) if P_n is not None else None,
                "P_ref": round(P_r, 6) if P_r is not None else None,
                "rate_unit": nx["rate_unit"],
                "R_throughput": round(R_thr, 6) if R_thr is not None else None,
                "throughput_inverse_consistent": cons,
                "nyxo_faster": bool(R_t < 1.0), "close_comparison": bool(close),
                "nyxo_statistics": nx["statistics"], "reference_statistics": rf["statistics"],
                "nyxo_block_medians_ms": [round(x, 6) for x in nx["block_medians"]],
                "reference_block_medians_ms": [round(x, 6) for x in rf["block_medians"]],
                "nyxo_raw_count": len(nx["raw"]), "reference_raw_count": len(rf["raw"]),
                "nyxo_fingerprint": nx["fingerprint"], "reference_fingerprint": rf["fingerprint"],
                "bootstrap_S": boot, "mann_whitney": mw, "welch": wt,
                "p_value": mw["p_value"] if mw else None,
                "classification": "PENDING", "verdict": "pending", "verified": False,
                "nyxo_extra": dict(pooled_extras[side].get(rid, {})),
                "reference_extra": dict(pooled_extras["python_m5"].get(rid, {})),
            }
        if matched:
            t_cons_errs = []
            t_cons_details = []
            for side, cons, R_thr, R_t in throughput_records:
                if not cons:
                    t_cons_errs.append("%s R_throughput=%r 1/R_t=%.9f"
                                       % (side, R_thr, (1.0 / R_t) if R_t else -1.0))
                else:
                    rel = abs(R_thr - 1.0 / R_t) / max(1.0, abs(R_thr))
                    t_cons_details.append("%s rel=%.2e" % (side, rel))
            rcheck(rid, "throughput_ratio_consistency",
                   (not t_cons_errs) and len(throughput_records) == len(NYXO_SIDES),
                   "R_throughput == 1/R_t within 1e-3 on both NYXO sides (%s)" % ", ".join(t_cons_details)
                   if not t_cons_errs else "; ".join(t_cons_errs[:8]))
            if close_records:
                bad_close = [(s, a, b) for s, a, b in close_records if a < 101 or b < 101]
                rcheck(rid, "close_comparison_min_101_pooled_reps", not bad_close,
                       "close comparisons (0.95<=S<=1.05) on %d side(s); pooled counts nyxo/reference >= 101 on every close side"
                       % len(close_records)
                       if not bad_close else "; ".join("%s nyxo=%d reference=%d" % x for x in bad_close))
        ok = all(c["passed"] for c in checks)
        for side in NYXO_SIDES:
            sr = side_results[side]
            sr["verified"] = bool(ok)
            if not ok:
                if sr.get("S_exact") is not None or (not matched and sr.get("T_NYXO_ms") is not None):
                    sr["classification"] = "INVALID"
                    sr["verdict"] = "validation_failed"
            elif not matched:
                if sr.get("T_NYXO_ms") is not None:
                    sr["classification"] = "NYXO-ONLY"
                    sr["verdict"] = "nyxo_only_no_external_reference"
            elif sr.get("bootstrap_S") is not None and sr.get("mann_whitney") is not None:
                cls, vd = strict_verdict(sr["S_exact"], sr["bootstrap_S"], sr["mann_whitney"])
                sr["classification"] = cls
                sr["verdict"] = vd
            else:
                sr["classification"] = "INVALID"
                sr["verdict"] = "missing_data"
        prim = side_results["m14"]
        entry = {
            "index": idx, "id": rid, "name": rid, "benchmark_id": rid,
            "domain": proto.get("domain"), "category": proto.get("category"), "tier": proto.get("tier"),
            "reference_tier": "direct" if matched else None,
            "matched": matched, "reference_available": matched, "nyxo_only": not matched,
            "reference_suite": proto.get("reference_suite"),
            "reference_source": proto.get("reference_source"),
            "reference_attribution": proto.get("reference_attribution"),
            "shape": raw0.get("shape"), "dtype": proto.get("dtype"),
            "precision": proto.get("precision"), "batch": proto.get("batch"),
            "workload": proto.get("workload"),
            "rate_unit": prim.get("rate_unit"),
            "T_NYXO_ms": prim.get("T_NYXO_ms"), "nyxo_ms": prim.get("T_NYXO_ms"),
            "T_ref_ms": prim.get("T_ref_ms"), "reference_ms": prim.get("T_ref_ms"),
            "R_t": prim.get("R_t"), "S": prim.get("S"), "S_exact": prim.get("S_exact"),
            "P_NYXO": prim.get("P_NYXO"), "P_ref": prim.get("P_ref"),
            "R_throughput": prim.get("R_throughput"),
            "throughput_inverse_consistent": prim.get("throughput_inverse_consistent"),
            "nyxo_faster": prim.get("nyxo_faster"), "close_comparison": prim.get("close_comparison"),
            "nyxo_statistics": prim.get("nyxo_statistics"),
            "reference_statistics": prim.get("reference_statistics"),
            "nyxo_block_medians_ms": prim.get("nyxo_block_medians_ms"),
            "reference_block_medians_ms": prim.get("reference_block_medians_ms"),
            "nyxo_raw_count": prim.get("nyxo_raw_count"),
            "reference_raw_count": prim.get("reference_raw_count"),
            "nyxo_fingerprint": prim.get("nyxo_fingerprint"),
            "reference_fingerprint": prim.get("reference_fingerprint"),
            "bootstrap_S": prim.get("bootstrap_S"), "mann_whitney": prim.get("mann_whitney"),
            "welch": prim.get("welch"), "p_value": prim.get("p_value"),
            "classification": prim["classification"], "verdict": prim["verdict"],
            "verified": bool(ok),
            "checks": checks,
            "failure_reasons": [c for c in checks if not c["passed"]],
            "nyxo_extra": dict(pooled_extras["m14"].get(rid, {})),
            "reference_extra": dict(pooled_extras["python_m5"].get(rid, {})) if matched else {},
            "sides": side_results,
            "side_classifications": {s: side_results[s]["classification"] for s in NYXO_SIDES},
        }
        results.append(entry)

    # strict classification cross-check: recompute every side verdict from its metrics
    class_errors = []
    for r in results:
        rid = r["id"]
        ok_row = all(c["passed"] for c in r["checks"])
        for side in NYXO_SIDES:
            sr = r["sides"][side]
            if not ok_row:
                if sr["classification"] != "INVALID":
                    class_errors.append("%s %s invalid row but classified %s" % (rid, side, sr["classification"]))
                continue
            if r["nyxo_only"]:
                if sr["classification"] != "NYXO-ONLY":
                    class_errors.append("%s %s nyxo-only classified %s" % (rid, side, sr["classification"]))
                continue
            if sr.get("S_exact") is None or sr.get("bootstrap_S") is None or sr.get("mann_whitney") is None:
                class_errors.append("%s %s missing metrics for classification" % (rid, side))
                continue
            S = sr["S_exact"]
            lo = sr["bootstrap_S"]["ci95_low_S_exact"]
            hi = sr["bootstrap_S"]["ci95_high_S_exact"]
            p = sr["mann_whitney"]["p_value"]
            exp = ("NYXO WIN" if (S > 1 and lo > 1 and p < 0.01) else
                   "NYXO LOSS" if (S < 1 and hi < 1 and p < 0.01) else "STATISTICAL TIE")
            if sr["classification"] != exp:
                class_errors.append("%s %s classified %s expected %s"
                                    % (rid, side, sr["classification"], exp))
        if r["classification"] != r["sides"]["m14"]["classification"]:
            class_errors.append("%s top-level classification %s != m14 side %s"
                                % (rid, r["classification"], r["sides"]["m14"]["classification"]))
    gcheck("strict_classification_crosscheck", not class_errors,
           "all %d rows x 2 NYXO sides recomputed from strict rules (WIN/LOSS require S, CI and p<0.01; ties never wins)"
           % len(results) if not class_errors else "; ".join(class_errors[:8]))

    # ---------------- NYXO-internal code contrast (m14 vs m13_control) ------
    tiers = []
    for r in proto_rows:
        if r["tier"] not in tiers:
            tiers.append(r["tier"])
    domains = []
    for r in proto_rows:
        if r["domain"] not in domains:
            domains.append(r["domain"])

    cname, cand, base, desc = CODE_CONTRAST
    contrast_entries = []
    contrast_cross_errors = []
    for rid in proto_ids:
        proto = proto_map[rid]
        row_valid = all(c["passed"] for c in row_checks[rid])
        tc = pooled[cand][rid]["median_exact"]
        tb = pooled[base][rid]["median_exact"]
        if finite_positive(tc) and finite_positive(tb):
            S_cb = tb / tc
            boot = bootstrap_ratio(pooled[cand][rid]["raw"], pooled[base][rid]["raw"],
                                   "%s|%s|%s" % (rid, cand, base))
            mw = mann_whitney(pooled[cand][rid]["raw"], pooled[base][rid]["raw"])
            wt = welch_test(pooled[cand][rid]["raw"], pooled[base][rid]["raw"])
            block_ratios = [cm / bm for cm, bm in zip(pooled[cand][rid]["block_medians"],
                                                      pooled[base][rid]["block_medians"])]
            br_geo = (geomean(block_ratios) if block_ratios and all(finite_positive(x) for x in block_ratios) else None)
            verdict = contrast_verdict(S_cb, boot, mw) if row_valid else "INVALID"
            exp_v = ("INVALID" if not row_valid else
                     "FASTER" if (mw is not None and S_cb > 1 and boot["ci95_low_S_exact"] > 1 and mw["p_value"] < 0.01) else
                     "SLOWER" if (mw is not None and S_cb < 1 and boot["ci95_high_S_exact"] < 1 and mw["p_value"] < 0.01) else
                     "NO SIGNIFICANT DIFFERENCE")
            if verdict != exp_v:
                contrast_cross_errors.append("%s contrast verdict %s expected %s" % (rid, verdict, exp_v))
            contrast_entries.append({
                "row_id": rid, "index": proto_ids.index(rid), "tier": proto.get("tier"),
                "domain": proto.get("domain"), "contrast": cname, "candidate_side": cand,
                "baseline_side": base, "description": desc,
                "candidate_median_ms": round(tc, 6), "baseline_median_ms": round(tb, 6),
                "S_candidate_over_baseline": round(S_cb, 6), "S_exact": S_cb,
                "candidate_over_baseline_time_ratio": round(tc / tb, 6),
                "percent_time_change_candidate_vs_baseline": round((tc / tb - 1.0) * 100.0, 3),
                "block_geomean_candidate_over_baseline_time_ratio": (round(br_geo, 6) if br_geo is not None else None),
                "block_median_ratios_candidate_over_baseline": [round(x, 6) for x in block_ratios],
                "bootstrap_S": boot, "mann_whitney": mw, "welch": wt,
                "p_value": mw["p_value"] if mw else None,
                "verdict": verdict, "row_valid": bool(row_valid),
            })
        else:
            contrast_cross_errors.append("%s missing/invalid timing for code contrast" % rid)
            contrast_entries.append({
                "row_id": rid, "index": proto_ids.index(rid), "tier": proto.get("tier"),
                "domain": proto.get("domain"), "contrast": cname, "candidate_side": cand,
                "baseline_side": base, "description": desc,
                "candidate_median_ms": tc, "baseline_median_ms": tb,
                "S_candidate_over_baseline": None, "S_exact": None,
                "candidate_over_baseline_time_ratio": None,
                "percent_time_change_candidate_vs_baseline": None,
                "block_geomean_candidate_over_baseline_time_ratio": None,
                "block_median_ratios_candidate_over_baseline": [],
                "bootstrap_S": None, "mann_whitney": None, "welch": None, "p_value": None,
                "verdict": "INVALID", "row_valid": bool(row_valid),
            })
    gcheck("side_contrast_strict_crosscheck", not contrast_cross_errors,
           "all %d m14 vs m13_control code-contrast rows recomputed from strict FASTER/SLOWER rule "
           "(S, CI and p<0.01; otherwise NO SIGNIFICANT DIFFERENCE)" % len(contrast_entries)
           if not contrast_cross_errors else "; ".join(contrast_cross_errors[:8]))

    def summarize_entries(entries):
        c = {"FASTER": 0, "SLOWER": 0, "NO SIGNIFICANT DIFFERENCE": 0, "INVALID": 0}
        for e in entries:
            c[e["verdict"]] = c.get(e["verdict"], 0) + 1
        vals = [e["S_exact"] for e in entries if e["verdict"] != "INVALID" and e.get("S_exact") is not None]
        return {"rows": len(entries), "counts": c,
                "geomean_S": round(geomean(vals), 6) if vals else None, "n": len(vals)}

    # ---------------- NYXO-internal pair timing deltas ------------------
    pair_summaries = []
    for pid in sorted(pair_groups):
        members = pair_groups[pid]
        if len(members) != 2:
            continue
        roles = {pair_meta(m)[1]: m for m in members}
        base_role = "unfused" if "unfused" in roles else "legacy"
        cand_role = "fused" if "fused" in roles else "uir"
        base_rid, cand_rid = roles.get(base_role), roles.get(cand_role)
        if not base_rid or not cand_rid:
            continue
        for side in NYXO_SIDES:
            tb = pooled[side][base_rid]["median_exact"]
            tc = pooled[side][cand_rid]["median_exact"]
            if not (finite_positive(tb) and finite_positive(tc)):
                continue
            time_ratio = tc / tb
            fp_base = pooled[side][base_rid]["fingerprint"]
            fp_cand = pooled[side][cand_rid]["fingerprint"]
            fps_same = (fp_base is not None and fp_cand is not None
                        and json.dumps(fp_base, sort_keys=True) == json.dumps(fp_cand, sort_keys=True))
            mw_pair = mann_whitney(pooled[side][cand_rid]["raw"], pooled[side][base_rid]["raw"])
            pair_summaries.append({
                "side": side, "pair_id": pid,
                "kind": "elementwise_fusion" if base_role == "unfused" else "aig_legacy_vs_uir",
                "baseline_id": base_rid, "baseline_role": base_role,
                "candidate_id": cand_rid, "candidate_role": cand_role,
                "baseline_median_ms": round(tb, 6), "candidate_median_ms": round(tc, 6),
                "candidate_over_baseline_time_ratio": round(time_ratio, 6),
                "candidate_time_delta_percent": round((time_ratio - 1.0) * 100.0, 3),
                "candidate_relative_to_baseline": ("slower" if time_ratio > 1.0 else "faster" if time_ratio < 1.0 else "equal"),
                "candidate_vs_baseline_mann_whitney_p": (None if mw_pair is None else mw_pair.get("p_value")),
                "fingerprints_bit_identical": fps_same,
                "supplementary_only": True,
                "note": "NYXO-internal pair timing delta (baseline=unfused/legacy, candidate=fused/uir), side=%s; "
                        "supplementary only, not a matched verdict and never counted as WIN/LOSS." % side,
            })

    # ---------------- summaries ------------------------------------------
    def side_summary(side):
        rows_s = []
        for r in results:
            sr = r["sides"][side]
            rows_s.append({
                "id": r["id"], "matched": r["matched"], "tier": r["tier"], "domain": r["domain"],
                "classification": sr["classification"], "S_exact": sr.get("S_exact"),
                "verified": sr.get("verified"), "T_NYXO_ms": sr.get("T_NYXO_ms"),
            })

        def block_summary(sub):
            c = {k: 0 for k in ALLOWED_CLASSES}
            for x in sub:
                c[x["classification"]] = c.get(x["classification"], 0) + 1
            vals = [x["S_exact"] for x in sub if x["matched"] and x["verified"] and x["S_exact"] is not None]
            return {"rows": len(sub), "counts": c,
                    "geomean_S_matched_verified": round(geomean(vals), 6) if vals else None,
                    "n_matched_verified": len(vals)}

        overall = block_summary(rows_s)
        return {
            "side": side, "role": SIDE_ROLE[side], "rows": len(rows_s),
            "matched_rows": sum(1 for x in rows_s if x["matched"]),
            "nyxo_only_rows": sum(1 for x in rows_s if not x["matched"]),
            "counts": overall["counts"],
            "geomean_S_matched_verified_all_tiers_context_only": overall["geomean_S_matched_verified"],
            "n_matched_verified": overall["n_matched_verified"],
            "by_tier": {t: block_summary([x for x in rows_s if x["tier"] == t]) for t in tiers},
            "by_domain": {dm: block_summary([x for x in rows_s if x["domain"] == dm]) for dm in domains},
        }

    side_summaries = {side: side_summary(side) for side in NYXO_SIDES}
    by_tier = side_summaries["m14"]["by_tier"]
    by_domain = side_summaries["m14"]["by_domain"]

    contrast_entries_code = [e for e in contrast_entries if e["contrast"] == cname]
    overall_code = summarize_entries(contrast_entries_code)
    external_contrast_summaries = []
    for cand_side, label, label_desc in (
        ("m14", "m14_vs_python_m5", "primary candidate vs pinned external reference"),
        ("m13_control", "m13_control_vs_python_m5", "control side vs pinned external reference"),
    ):
        ss = side_summaries[cand_side]
        external_contrast_summaries.append({
            "contrast": label, "kind": "side_vs_external_reference",
            "candidate_side": cand_side, "baseline_side": "python_m5",
            "description": label_desc, "rows": ss["rows"],
            "matched_rows": ss["matched_rows"], "nyxo_only_rows": ss["nyxo_only_rows"],
            "counts": ss["counts"],
            "geomean_S_matched_verified": ss["geomean_S_matched_verified_all_tiers_context_only"],
            "n_matched_verified": ss["n_matched_verified"],
            "by_tier": ss["by_tier"], "by_domain": ss["by_domain"],
            "note": "Matched verdicts vs the pinned external reference under the strict Protocol 14.0 rules "
                    "(WIN/LOSS require S, bootstrap 95% CI and Mann-Whitney p<0.01; ties never wins; "
                    "NYXO-ONLY rows never wins or losses).",
        })
    code_contrast_summary = {
        "contrast": cname, "kind": "nyxo_internal_code_change",
        "candidate_side": cand, "baseline_side": base, "description": desc,
        "rows": overall_code["rows"], "counts": overall_code["counts"],
        "geomean_S_all_rows_internal": overall_code["geomean_S"], "n": overall_code["n"],
        "by_tier": {t: summarize_entries([e for e in contrast_entries_code if e["tier"] == t]) for t in tiers},
        "by_domain": {dm: summarize_entries([e for e in contrast_entries_code if e["domain"] == dm]) for dm in domains},
        "note": "NYXO-internal engineering attribution contrast (candidate m14 vs baseline m13_control, "
                "S = T_m13_control/T_m14, >1 means m14 faster under identical timing methodology); "
                "never counted as a matched verdict against the external reference.",
    }
    contrast_summaries = external_contrast_summaries + [code_contrast_summary]

    summary = {
        "primary_side": "m14",
        "total_rows": len(results),
        "matched_rows": sum(1 for r in results if r["matched"]),
        "nyxo_only_rows": sum(1 for r in results if r["nyxo_only"]),
        "by_tier": by_tier,
        "by_domain": by_domain,
        "pairs": pair_summaries,
        "side_summaries_vs_reference": side_summaries,
        "contrast_summaries": contrast_summaries,
        "tier_policy": "No cross-tier pooled score or single combined headline is produced for verdicts against the "
                       "pinned external reference. Verdicts are reported separately per tier and per domain for the "
                       "primary m14 side and for the m13_control control side. The m14 vs m13_control code-change contrast "
                       "and NYXO-internal pair deltas are engineering attribution only and are never counted as "
                       "matched WIN/LOSS verdicts.",
    }
    all_failed = []
    for r in results:
        for c in r["checks"]:
            if not c["passed"]:
                all_failed.append({"id": r["id"], "kind": c["kind"], "detail": c["detail"]})
    rows_all_passed = all(r["verified"] for r in results)
    validation = {
        "all_rows_passed": rows_all_passed,
        "rows_passed": sum(1 for r in results if r["verified"]),
        "rows_total": len(results),
        "total_checks": sum(len(r["checks"]) for r in results),
        "failed_check_count": len(all_failed),
        "failed_checks": all_failed,
        "global_checks_passed": all(g["passed"] for g in global_checks),
    }
    generated_utc = now_utc()

    # ---------------- protocol audit checks ------------------------------
    def karma(kind):
        return [(r["id"], c) for r in results for c in r["checks"] if c["kind"] == kind]

    def sum_check(kinds, requirement, extra_ok=True, extra_detail=""):
        items = [(rid, c) for kind in kinds for rid, c in karma(kind)]
        passed = bool(items) and all(c["passed"] for _, c in items) and extra_ok
        npass = sum(1 for _, c in items if c["passed"])
        detail = "%d/%d related row checks passed%s" % (
            npass, len(items), ("; " + extra_detail) if extra_detail else "")
        return {"requirement": requirement, "passed": passed, "detail": detail}

    raw_ok_all = (not parse_errors) and nyx_rows_ok and py_rows_ok and isinstance(campaign_run, dict)
    protocol_audit_checks = [
        sum_check(["raw_arithmetic", "schedule_and_warmup", "statistics_match_raw"],
                  "raw block files parse; sample counts/iters/warmup match protocol; arithmetic and statistics recomputed on all 3 sides",
                  raw_ok_all,
                  "%d raw files + campaign_run parsed; %d/%d rows arithmetic ok" % (
                      len(SIDES) * len(BLOCKS),
                      sum(1 for r in results if all(
                          c["passed"] for c in r["checks"]
                          if c["kind"] in ("raw_arithmetic", "schedule_and_warmup", "statistics_match_raw"))),
                      len(results))),
        sum_check(["raw_samples_finite_positive", "all_numeric_values_finite"],
                  "raw samples are finite positive numbers; all numeric values finite on all sides"),
        sum_check(["deterministic_fields", "deterministic_extras_constant"],
                  "deterministic fields and deterministic extras constant across blocks and sides"),
        sum_check(["scalar_result_matches_reference", "fingerprint_determinism_and_tolerance",
                   "shared_deterministic_extras_equal", "no_output_fingerprint_expected",
                   "cross_side_fingerprint_agreement"],
                  "scalar results exact/string-equal to reference; numeric fingerprints deterministic across blocks and within "
                  "2e-4*max(1,|a|,|b|)+1e-5 vs reference on both NYXO sides; shared deterministic extras match; "
                  "NYXO sides agree pairwise; no unexpected fingerprints"),
        sum_check(["nyxo_metadata_contract"],
                  "declared NYXO metadata (JIT compiled/native calls, strategy, optimizer/fusion, graph/UIR, training "
                  "lowered_to_uir=false, AOT) passes required equals/min/contains/true checks on both NYXO sides"),
        sum_check(["training_parameters_match", "training_loss_decreased", "training_losses_match_reference"],
                  "training-step rows: identical parameter count, loss strictly decreases and first/last losses match "
                  "within 1e-4 on both NYXO sides and the reference"),
        sum_check(["nyxo_only_self_check"],
                  "NYXO-only AOT row: result_value=20000100000, aot_subprocess=true, aot_entry_printed_result=true, "
                  "aot_instructions>=1, extras deterministic, no fingerprint on both NYXO sides"),
        sum_check(["pair_fingerprint_parity"],
                  "NYXO-internal pairs: elem_chain unfused/fused and all 8 AIG legacy/UIR pairs have bit-identical "
                  "output fingerprints on both NYXO sides"),
        sum_check(["throughput_ratio_consistency", "work_per_iter_consistent",
                   "close_comparison_min_101_pooled_reps"],
                  "work_per_iter and rate_unit constant; R_throughput consistent with 1/R_t on both NYXO sides; "
                  "close comparisons have >=101 pooled reps"),
    ]
    for i, pc in enumerate(protocol_audit_checks):
        pc["index"] = i
    protocol_audit_ok = all(pc["passed"] for pc in protocol_audit_checks)
    audit_ok = bool(rows_all_passed and all(g["passed"] for g in global_checks) and protocol_audit_ok)

    # ---------------- manifest / comparison / scorecard ------------------
    manifest_audit_meta = {
        "script": "benchmarks/ai/compare_results_m14.py",
        "audit_artifact": "benchmarks/ai/results/methodology_audit_m14.json",
        "audit_ok": audit_ok,
    }
    manifest_benchmarks_list = []
    for r in results:
        rid = r["id"]
        me = {
            "index": r["index"], "id": rid, "name": r["name"],
            "benchmark_id": r["benchmark_id"], "domain": r["domain"],
            "category": r["category"], "tier": r["tier"],
            "reference_tier": r["reference_tier"],
            "matched": r["matched"], "reference_available": r["reference_available"],
            "nyxo_only": r["nyxo_only"],
            "protocol": {k: proto_map[rid].get(k) for k in (
                "workload", "framework_nyxo", "framework_reference", "backend_reference",
                "framework_reference_note", "dims", "dtype", "precision", "batch",
                "algorithm", "threads_nyxo", "threads_reference", "warmup", "reps",
                "expected_output", "tolerance", "memory_bytes_estimate",
                "reference_suite", "reference_source", "reference_attribution",
                "validation", "domain", "category", "tier")},
            "shape": r["shape"], "precision": r["precision"], "workload": r["workload"],
            "T_NYXO_ms": r["T_NYXO_ms"], "T_ref_ms": r["T_ref_ms"],
            "R_t": r["R_t"], "S": r["S"], "S_exact": r.get("S_exact"),
            "P_NYXO": r["P_NYXO"], "P_ref": r["P_ref"], "rate_unit": r["rate_unit"],
            "R_throughput": r["R_throughput"],
            "nyxo_statistics": r["nyxo_statistics"],
            "reference_statistics": r["reference_statistics"],
            "nyxo_block_medians_ms": r["nyxo_block_medians_ms"],
            "reference_block_medians_ms": r["reference_block_medians_ms"],
            "nyxo_raw_count": r["nyxo_raw_count"],
            "reference_raw_count": r["reference_raw_count"],
            "nyxo_raw_samples_ms_by_block": pooled["m14"][rid]["samples_by_block"],
            "reference_raw_samples_ms_by_block": (pooled["python_m5"][rid]["samples_by_block"]
                                                  if r["matched"] else None),
            "nyxo_fingerprint": r["nyxo_fingerprint"],
            "reference_fingerprint": r["reference_fingerprint"],
            "bootstrap_S": r["bootstrap_S"], "mann_whitney": r["mann_whitney"],
            "welch": r["welch"], "nyxo_extra": r["nyxo_extra"],
            "reference_extra": r["reference_extra"],
            "classification": r["classification"], "verdict": r["verdict"],
            "verified": r["verified"], "failure_reasons": r["failure_reasons"],
            "checks": r["checks"],
            "sides": {},
            "contrasts": [e for e in contrast_entries if e["row_id"] == rid],
        }
        for side in NYXO_SIDES:
            sr = r["sides"][side]
            nx_pool = pooled[side][rid]
            me["sides"][side] = {
                "side": side, "role": sr.get("role"),
                "T_NYXO_ms": sr.get("T_NYXO_ms"), "T_ref_ms": sr.get("T_ref_ms"),
                "R_t": sr.get("R_t"), "S": sr.get("S"), "S_exact": sr.get("S_exact"),
                "P_NYXO": sr.get("P_NYXO"), "P_ref": sr.get("P_ref"),
                "rate_unit": sr.get("rate_unit"), "R_throughput": sr.get("R_throughput"),
                "throughput_inverse_consistent": sr.get("throughput_inverse_consistent"),
                "nyxo_faster": sr.get("nyxo_faster"), "close_comparison": sr.get("close_comparison"),
                "nyxo_statistics": sr.get("nyxo_statistics"),
                "reference_statistics": sr.get("reference_statistics"),
                "nyxo_block_medians_ms": sr.get("nyxo_block_medians_ms"),
                "reference_block_medians_ms": sr.get("reference_block_medians_ms"),
                "nyxo_raw_count": sr.get("nyxo_raw_count"),
                "reference_raw_count": sr.get("reference_raw_count"),
                "nyxo_raw_samples_ms_by_block": nx_pool["samples_by_block"],
                "reference_raw_samples_ms_by_block": (pooled["python_m5"][rid]["samples_by_block"]
                                                      if r["matched"] else None),
                "nyxo_fingerprint": sr.get("nyxo_fingerprint"),
                "reference_fingerprint": sr.get("reference_fingerprint"),
                "bootstrap_S": sr.get("bootstrap_S"),
                "mann_whitney": sr.get("mann_whitney"),
                "welch": sr.get("welch"), "p_value": sr.get("p_value"),
                "classification": sr.get("classification"), "verdict": sr.get("verdict"),
                "verified": sr.get("verified"),
                "nyxo_extra": sr.get("nyxo_extra"),
                "reference_extra": sr.get("reference_extra"),
            }
        manifest_benchmarks_list.append(me)

    block_raw_files = [raw_hashes[k] for k in sorted(raw_hashes) if k != "campaign_run.json"]
    campaign_manifest = {
        "design": protocol["campaign_design"],
        "raw_dir": "benchmarks/ai/results/raw_m14",
        "raw_files": block_raw_files,
        "campaign_run": {
            "path": "benchmarks/ai/results/raw_m14/campaign_run.json",
            "sha256": raw_hashes.get("campaign_run.json", {}).get("sha256"),
            "started_utc": campaign_run.get("started_utc") if isinstance(campaign_run, dict) else None,
            "finished_utc": campaign_run.get("finished_utc") if isinstance(campaign_run, dict) else None,
            "ok": campaign_run.get("ok") if isinstance(campaign_run, dict) else None,
            "binaries": campaign_run.get("binaries") if isinstance(campaign_run, dict) else None,
            "block_orders": campaign_run.get("block_orders") if isinstance(campaign_run, dict) else None,
            "host_snapshots": [
                {"block": blk.get("block"), "started_utc": blk.get("started_utc"),
                 "host_processes_before_block": blk.get("host_processes_before_block")}
                for blk in (campaign_run or {}).get("blocks", [])
            ] if isinstance(campaign_run, dict) else [],
            "steps": [dict(st) for blk in (campaign_run or {}).get("blocks", [])
                      for st in blk.get("steps", [])] if isinstance(campaign_run, dict) else [],
        },
    }
    metric_definitions = {
        "T_NYXO_ms_primary": "pooled median per-rep wall time of the primary m14 side in ms (8 blocks x 30 reps = 240 samples; AOT row: 240 complete subprocess launches)",
        "T_side_ms": "pooled median per-rep wall time of each NYXO side (m14, m13_control) in ms over 240 samples",
        "T_ref_ms": "pooled median per-rep wall time of the direct external reference (unchanged manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 generator) in ms",
        "R_t": "T_NYXO_ms / T_ref_ms (<1 means NYXO faster)",
        "S": "T_ref_ms / T_NYXO_ms (>1 means NYXO faster); S_exact is unrounded",
        "S_code_contrast": "T_m13_control / T_m14 on pooled medians (>1 means m14 faster on that row); NYXO-internal attribution only",
        "P_NYXO": "NYXO throughput in row rate_unit: 1000/median_ms for ops/s and steps/s",
        "P_ref": "reference throughput in same rate_unit",
        "R_throughput": "P_NYXO / P_ref; equals 1/R_t when both sides use identical work definition",
        "tier": "native / runtime / integrated / end-to-end (NYXO workload tier); direct = external reference tier",
        "pair_delta": "supplementary NYXO-internal candidate_median / baseline_median time ratio for elem_chain (fused/unfused) and 8 AIG (UIR/legacy) pairs on each NYXO side; never a matched verdict",
        "code_contrast": "S = T_m13_control/T_m14 per row; FASTER/SLOWER require S, bootstrap 95% CI and Mann-Whitney p<0.01; block_geomean_candidate_over_baseline_time_ratio reports mean block-level median ratio (candidate/baseline).",
    }
    manifest = {
        "manifest_version": "14.0",
        "protocol_version": "14.0",
        "suite": protocol["suite"],
        "title": protocol["title"],
        "generated_by": "benchmarks/ai/compare_results_m14.py",
        "generated_utc": generated_utc,
        "protocol_source": {
            "path": "benchmarks/ai/benchmark_protocol_m14.json",
            "sha256": cfg["protocol_sha256"],
            "protocol_version": protocol["protocol_version"],
            "title": protocol["title"],
        },
        "sides": [{"side": s, "role": SIDE_ROLE[s]} for s in SIDES],
        "metric_definitions": metric_definitions,
        "classification_rules": protocol["classification_rules"],
        "summary": summary,
        "counts": summary,
        "pairs": pair_summaries,
        "side_contrasts": contrast_entries,
        "hardware": protocol["hardware"],
        "software": protocol["software"],
        "backend_versions": protocol["backend_versions"],
        "compiler_config": protocol["compiler_config"],
        "thread_policy": protocol["thread_policy"],
        "timing_methodology": protocol["timing_methodology"],
        "warmup_and_reps": protocol["warmup_and_reps"],
        "statistics": protocol["statistics"],
        "ratio_definitions": protocol["ratio_definitions"],
        "correctness_policy": protocol["correctness_policy"],
        "campaign": campaign_manifest,
        "environment": {
            "m14": cfg["env_by_side"].get("m14"),
            "m13_control": cfg["env_by_side"].get("m13_control"),
            "python_m5": cfg["env_py"],
            "consistency": not env_errors,
        },
        "reference_attribution": protocol["reference_attribution"],
        "blocked_external_references": protocol["blocked_external_references"],
        "protocol_metadata": {k: v for k, v in protocol.items() if k != "benchmarks"},
        "audit": manifest_audit_meta,
        "benchmark_count": len(results),
        "benchmarks": manifest_benchmarks_list,
    }

    comparison = {
        "comparison_version": "14.0",
        "protocol_version": "14.0",
        "suite": protocol["suite"],
        "generated_by": "benchmarks/ai/compare_results_m14.py",
        "generated_utc": generated_utc,
        "protocol": {
            "path": "benchmarks/ai/benchmark_protocol_m14.json",
            "sha256": cfg["protocol_sha256"],
            "title": protocol["title"],
            "historical_protocols": hist_results,
            "frozen_history_hash_count": len(frozen),
        },
        "sides": [{"side": s, "role": SIDE_ROLE[s]} for s in SIDES],
        "campaign": campaign_manifest,
        "metric_definitions": metric_definitions,
        "ratio_definitions": protocol["ratio_definitions"],
        "classification_rules": protocol["classification_rules"],
        "summary": summary,
        "side_summaries_vs_reference": side_summaries,
        "contrast_summaries": contrast_summaries,
        "side_contrasts": contrast_entries,
        "rows_total": len(results),
        "rows_matched": summary["matched_rows"],
        "rows_nyxo_only": summary["nyxo_only_rows"],
        "pairs": pair_summaries,
        "tier_reporting_policy": protocol["tier_reporting_policy"],
        "validation": validation,
        "results": results,
        "manifest": {
            "path": "benchmarks/ai/protocol14_manifest.json",
            "benchmark_count": len(results),
            "sha256_computed_after_write": True,
            "note": "Full raw per-block samples for all three sides, protocol row metadata, code-change contrasts and checks are in protocol14_manifest.json.",
        },
        "methodology_audit": manifest_audit_meta,
        "global_checks": global_checks,
        "protocol_audit_checks": protocol_audit_checks,
    }

    # ---------------- markdown renderers ---------------------------------
    def fmt_p(p):
        if p is None:
            return "-"
        if p == 0:
            return "0.00e+00"
        if p < 1e-4:
            return "%.2e" % p
        return "%.4f" % p

    def fmt_ms(x):
        if x is None:
            return "-"
        return "%.4g" % x

    SHORT_CLASS = {
        "NYXO WIN": "WIN", "NYXO LOSS": "LOSS", "STATISTICAL TIE": "TIE",
        "NYXO-ONLY": "ONLY", "INVALID": "INVALID", "NOT YET TESTED": "NOT TESTED",
    }

    def row_perf_table(rows):
        lines = [
            "| # | Benchmark | Domain | Tier | Classification | T_NYXO ms | T_ref ms | R_t | S | 95% CI S (bootstrap) | MW p | R_thr | Correctness |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---|",
        ]
        for r in rows:
            corr = "PASS (%d/%d)" % (sum(1 for c in r["checks"] if c["passed"]), len(r["checks"]))
            if r["nyxo_only"]:
                lines.append("| %d | %s | %s | %s | %s | %s | - | - | - | - | - | - | %s |" % (
                    r["index"], r["id"], r["domain"], r["tier"], r["classification"],
                    fmt_ms(r["T_NYXO_ms"]), corr))
            else:
                boot = r["bootstrap_S"] or {}
                ci = "[%.3f, %.3f]" % (boot.get("ci95_low_S", float("nan")),
                                       boot.get("ci95_high_S", float("nan")))
                mw = fmt_p((r.get("mann_whitney") or {}).get("p_value"))
                lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    r["index"], r["id"], r["domain"], r["tier"], r["classification"],
                    fmt_ms(r["T_NYXO_ms"]), fmt_ms(r["T_ref_ms"]),
                    "-" if r["R_t"] is None else "%.4f" % r["R_t"],
                    "-" if r["S"] is None else "%.4f" % r["S"],
                    ci, mw, "-" if r["R_throughput"] is None else "%.4f" % r["R_throughput"],
                    corr))
        return "\n".join(lines)

    def all_sides_table(rows):
        lines = [
            "| # | Benchmark | Tier | m14 ms | m14 S / verdict | m13_control ms | m13_control S / verdict |",
            "|---:|---|---|---:|---|---:|---|",
        ]
        for r in rows:
            cells = [str(r["index"]), r["id"], r["tier"]]

            def cell(side):
                sr = r["sides"][side]
                t = fmt_ms(sr.get("T_NYXO_ms"))
                if r["nyxo_only"]:
                    return t, "T=%s / %s" % (t, SHORT_CLASS.get(sr.get("classification"), "-"))
                s = "-" if sr.get("S") is None else "%.4f" % sr["S"]
                return t, "%s / %s" % (s, SHORT_CLASS.get(sr.get("classification"), "-"))

            m14t, m14s = cell("m14")
            ct, cs = cell("m13_control")
            cells += [m14t, m14s, ct, cs]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def code_contrast_table(rows):
        lines = [
            "| # | Benchmark | Tier | m14 ms | m13_control ms | S m14/m13_control | 95% CI S | MW p | Block geo time ratio | Verdict |",
            "|---:|---|---|---:|---:|---:|---|---:|---:|---|",
        ]
        for e in rows:
            boot = e.get("bootstrap_S") or {}
            ci = "-" if not boot else "[%.3f, %.3f]" % (boot.get("ci95_low_S", float("nan")),
                                                         boot.get("ci95_high_S", float("nan")))
            lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                e["index"], e["row_id"], e["tier"],
                fmt_ms(e["candidate_median_ms"]), fmt_ms(e["baseline_median_ms"]),
                "-" if e["S_candidate_over_baseline"] is None else "%.4f" % e["S_candidate_over_baseline"],
                ci, fmt_p(e.get("p_value")),
                "-" if e["block_geomean_candidate_over_baseline_time_ratio"] is None
                else "%.4f" % e["block_geomean_candidate_over_baseline_time_ratio"],
                e["verdict"]))
        return "\n".join(lines)

    def direct_reference_table(rows):
        lines = [
            "| # | Benchmark (NYXO tier) | Reference suite | Reference implementation | T_ref ms | P_ref | Reference 95% CI (ms) | n |",
            "|---:|---|---|---|---:|---:|---|---:|",
        ]
        for r in rows:
            if not r["matched"]:
                continue
            st = r["reference_statistics"] or {}
            ci = "[%s, %s]" % (fmt_ms(st.get("ci95_low_ms")), fmt_ms(st.get("ci95_high_ms")))
            lines.append("| %d | %s (%s) | %s | %s | %s | %s %s | %s | %d |" % (
                r["index"], r["id"], r["tier"], r["reference_suite"],
                proto_map[r["id"]].get("reference_source"),
                fmt_ms(r["T_ref_ms"]),
                fmt_ms(r["P_ref"]), r["rate_unit"] or "", ci, r["reference_raw_count"]))
        return "\n".join(lines)

    def pair_table(rows):
        lines = [
            "| Side | Pair ID | Kind | Baseline (role) | Candidate (role) | Baseline median ms | Candidate median ms | Candidate / baseline | Delta % | Relative | MW p | Fingerprints identical |",
            "|---|---|---|---|---|---:|---:|---:|---:|---|---:|---|",
        ]
        for p in rows:
            lines.append("| %s | %s | %s | %s (%s) | %s (%s) | %s | %s | %.4f | %+.2f%% | %s | %s | %s |" % (
                p["side"], p["pair_id"], p["kind"], p["baseline_id"], p["baseline_role"],
                p["candidate_id"], p["candidate_role"],
                fmt_ms(p["baseline_median_ms"]), fmt_ms(p["candidate_median_ms"]),
                p["candidate_over_baseline_time_ratio"], p["candidate_time_delta_percent"],
                p["candidate_relative_to_baseline"], fmt_p(p.get("candidate_vs_baseline_mann_whitney_p")),
                "yes" if p["fingerprints_bit_identical"] else "NO"))
        return "\n".join(lines)

    def block_table_lines(block_map, keys, first_header):
        out = [
            "| %s | Rows | Matched | NYXO-ONLY | NYXO WIN | NYXO LOSS | STATISTICAL TIE | INVALID | NOT YET TESTED | Geomean S (matched, verified) | n |" % first_header,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t in keys:
            b = block_map[t]
            c = b["counts"]
            matched_n = b["rows"] - c["NYXO-ONLY"]
            out.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %s | %d |" % (
                t, b["rows"], matched_n, c["NYXO-ONLY"], c["NYXO WIN"], c["NYXO LOSS"],
                c["STATISTICAL TIE"], c["INVALID"], c["NOT YET TESTED"],
                "-" if b["geomean_S_matched_verified"] is None else "%.4f" % b["geomean_S_matched_verified"],
                b["n_matched_verified"]))
        return out

    summary_lines = block_table_lines(by_tier, tiers, "Tier")
    domain_lines = block_table_lines(by_domain, domains, "Domain")

    side_summary_lines = [
        "| Side | Role | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S native | Geomean S runtime | Geomean S integrated | Geomean S end-to-end |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for side in NYXO_SIDES:
        ss = side_summaries[side]
        c = ss["counts"]

        def tg(t):
            b = ss["by_tier"].get(t) or {}
            g = b.get("geomean_S_matched_verified")
            return "-" if g is None else "%.4f (n=%d)" % (g, b.get("n_matched_verified", 0))

        side_summary_lines.append("| %s | %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s | %s |" % (
            side, SIDE_ROLE[side], ss["rows"], ss["matched_rows"], ss["nyxo_only_rows"],
            c["NYXO WIN"], c["NYXO LOSS"], c["STATISTICAL TIE"], c["INVALID"],
            tg("native"), tg("runtime"), tg("integrated"), tg("end-to-end")))

    code_contrast_lines = [
        "| Contrast | Candidate vs baseline | FASTER | SLOWER | NO SIG DIFF | INVALID | Geomean S (all, n) | native | runtime | integrated | end-to-end |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cs = code_contrast_summary
    c = cs["counts"]

    def cg(t):
        b = cs["by_tier"].get(t) or {}
        g = b.get("geomean_S")
        return "-" if g is None else "%.4f (n=%d)" % (g, b.get("n", 0))

    code_contrast_lines.append("| %s | %s vs %s | %d | %d | %d | %d | %s (n=%d) | %s | %s | %s | %s |" % (
        cs["contrast"], cs["candidate_side"], cs["baseline_side"],
        c["FASTER"], c["SLOWER"], c["NO SIGNIFICANT DIFFERENCE"], c["INVALID"],
        "-" if cs["geomean_S_all_rows_internal"] is None else "%.4f" % cs["geomean_S_all_rows_internal"],
        cs["n"], cg("native"), cg("runtime"), cg("integrated"), cg("end-to-end")))

    tier_label = {"native": "Native tier (tiered UIR JIT)",
                  "runtime": "Runtime tier (UIR interpreter / tensor interpreter / optimizer)",
                  "integrated": "Integrated tier (AIG legacy and AIG->UIR pipeline)",
                  "end-to-end": "End-to-end tier (standalone AOT subprocess / full training step)"}
    per_tier_sections = []
    for t in tiers:
        subset = [r for r in results if r["tier"] == t]
        per_tier_sections.append("### %s\n\n%s\n" % (tier_label.get(t, t), row_perf_table(subset)))
    tier_tables_md = "\n".join(per_tier_sections)

    side_def_lines = [
        "- `m14`: %s." % SIDE_ROLE["m14"],
        "- `m13_control`: %s." % SIDE_ROLE["m13_control"],
        "- `python_m5`: %s." % SIDE_ROLE["python_m5"],
    ]

    validation_lines = [
        "- Rows passing all checks: %d/%d" % (validation["rows_passed"], validation["rows_total"]),
        "- Row checks: %d total, %d failed" % (validation["total_checks"], validation["failed_check_count"]),
        "- Global checks: %d/%d passed" % (sum(1 for g in global_checks if g["passed"]), len(global_checks)),
        "- Protocol audit checks: %d/%d passed" % (sum(1 for c in protocol_audit_checks if c["passed"]), len(protocol_audit_checks)),
        "- Audit verdict: `%s`" % ("PASS" if (audit_ok and protocol_audit_ok) else "FAIL"),
        "- Frozen Protocol 2.5/3.0/4.0/5.0/6.0/7.0/8.0/9.0/10.0/11.0/12.0/13.0 artifacts: %d pinned hashes re-verified; historical protocol files unchanged: %s"
        % (len(frozen), all(v["unchanged"] for v in hist_results.values())),
        "- Full raw samples for all three sides, checking details and hashes: `benchmarks/ai/protocol14_manifest.json`, "
        "`benchmarks/ai/results/methodology_audit_m14.json`, `benchmarks/ai/results/raw_m14/`.",
    ]

    comparison_md = "\n".join([
        "# NYXO AI Benchmark Comparison - Protocol 14.0 (Iteration 7)",
        "",
        "Generated by `benchmarks/ai/compare_results_m14.py` at %s." % generated_utc,
        "Protocol SHA-256 `%s`; Protocol 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0 and 13.0 artifacts untouched (%d frozen-history hashes verified)."
        % (cfg["protocol_sha256"], len(frozen)),
        "",
        "Protocol 14.0 re-measures the 25 inherited compiler/runtime/tensor/training rows across three paired sides: "
        "`m14` (current Iteration 7 code + Protocol 14.0 harness_m14 timing, primary), `m13_control` (frozen Protocol 13.0 "
        "primary binary + frozen harness_m13 timing, control; exact Iteration 6 binary, not rebuilt) and the pinned "
        "unchanged manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 reference generator. 24 rows are matched against "
        "the external reference; the standalone AOT subprocess row is NYXO-ONLY. Strict verdict rules against the external "
        "reference are unchanged (pooled medians across 8 ABBA blocks, seeded bootstrap 95% CI for S, Mann-Whitney U p < 0.01); "
        "ties are never wins; NYXO-ONLY rows are never wins or losses; verdicts are reported per tier and domain with no "
        "pooled cross-tier headline. The m14 vs m13_control contrast isolates the Iteration 7 code changes under identical "
        "timing methodology.",
        "",
        "### Sides",
        "",
        "\n".join(side_def_lines),
        "",
        "`m14` and `m13_control` run the same 25 rows with the same shapes/dtypes/algorithms and identical harness timing code; "
        "the only deliberate differences are the compiled code changes and the harness metadata (m14 protocol 14.0 / "
        "harness_m14 vs frozen protocol 13.0 / harness_m13). The Python reference is unmodified since Protocol 5.0.",
        "",
        "## Summary by side vs pinned external reference",
        "",
        "\n".join(side_summary_lines),
        "",
        "## Primary side (m14) summary by tier",
        "",
        "\n".join(summary_lines),
        "",
        "## Primary side (m14) summary by domain",
        "",
        "\n".join(domain_lines),
        "",
        "## Iteration 7 code-change contrast (m14 vs m13_control, engineering attribution only)",
        "",
        "Contrast S = T_m13_control / T_m14 (>1 means m14 faster), same seeded bootstrap 95% CI "
        "(seed = SHA-256('<row id>|m14|m13_control>')) and Mann-Whitney U p < 0.01 threshold; block-level median-ratio "
        "geometric means and Welch diagnostics are in the JSON manifest. This is an internal attribution contrast only "
        "and never alters side-vs-reference verdicts.",
        "",
        "\n".join(code_contrast_lines),
        "",
        "## Rows by tier - primary m14 vs external reference",
        "",
        tier_tables_md,
        "",
        "## All NYXO sides vs external reference",
        "",
        "Legend: WIN = NYXO WIN, LOSS = NYXO LOSS, TIE = STATISTICAL TIE, ONLY = NYXO-ONLY, INVALID = failed checks. "
        "Each cell shows the side's pooled median ms and its S / verdict against the same pinned Python reference samples.",
        "",
        all_sides_table(results),
        "",
        "## m14 vs m13_control per-row code-change contrast",
        "",
        code_contrast_table(contrast_entries),
        "",
        "## NYXO-internal pair deltas (supplementary, not matched verdicts)",
        "",
        "The elementwise fusion pair and the 8 AIG legacy/UIR pairs compare NYXO execution paths on identical inputs. "
        "Pair deltas are reported per NYXO side and are never counted as matched verdicts.",
        "",
        pair_table(pair_summaries),
        "",
        "## Direct reference tier (external CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34)",
        "",
        "The table below reports the direct execution of the unchanged external reference generator `benchmarks/ai/python_baseline_m5.py` "
        "on the same host. These numbers are environment/reference context only and are never attributed to NYXO. "
        "PyTorch, TensorFlow, JAX and PEFT are not installed; references are independent manual CPython loops "
        "and manual NumPy 2.5.2 implementations, not PyTorch.",
        "",
        direct_reference_table(results),
        "",
        "## Validation and audit",
        "",
        "\n".join(validation_lines),
        "",
    ])

    scorecard_md = "\n".join([
        "# NYXO AI Performance Objective - Protocol 14.0 Scorecard (Iteration 7)",
        "",
        "Generated by `benchmarks/ai/compare_results_m14.py` at %s. Protocol SHA-256 `%s`." % (
            generated_utc, cfg["protocol_sha256"]),
        "Historical Protocol 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0 and 13.0 artifacts, raw data and reports remain "
        "byte-identical and authoritative for their own rows (%d frozen-history hashes verified)." % len(frozen),
        "",
        "Protocol 14.0 re-measures the 25 inherited compiler/runtime/tensor/training rows with a three-side paired design: "
        "`m14` (current Iteration 7 code + Protocol 14.0 harness_m14 timing, primary), `m13_control` (frozen Protocol 13.0 "
        "primary binary + frozen harness_m13 timing, control; exact Iteration 6 binary, not rebuilt) and the pinned unchanged "
        "`python_baseline_m5.py` reference. 24 rows are matched against the external reference; 1 standalone AOT subprocess "
        "row is NYXO-ONLY. Strict classification uses pooled medians across 8 ABBA blocks, seeded bootstrap 95% CI for S and "
        "Mann-Whitney U at alpha = 0.01 (ties never promoted to wins; NYXO-ONLY never counted as wins/losses). Verdicts are "
        "reported per tier and domain only - no combined cross-tier headline. The m14 vs m13_control code-change contrast and "
        "NYXO-internal pair deltas are engineering attribution only.",
        "",
        "## Summary by side vs external reference",
        "",
        "\n".join(side_summary_lines),
        "",
        "## Primary side (m14) summary by tier",
        "",
        "\n".join(summary_lines),
        "",
        "## Primary side (m14) summary by domain",
        "",
        "\n".join(domain_lines),
        "",
        "## Iteration 7 code-change contrast (m14 vs m13_control, engineering attribution only)",
        "",
        "\n".join(code_contrast_lines),
        "",
        "## Rows by tier - primary m14 vs external reference",
        "",
        tier_tables_md,
        "",
        "## All NYXO sides vs external reference",
        "",
        all_sides_table(results),
        "",
        "## m14 vs m13_control per-row code-change contrast",
        "",
        code_contrast_table(contrast_entries),
        "",
        "## NYXO-internal pair deltas (supplementary, not matched verdicts)",
        "",
        pair_table(pair_summaries),
        "",
        "## Direct reference tier (external CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34)",
        "",
        direct_reference_table(results),
        "",
        "## Validation",
        "",
        "- Rows passing all validation checks: **%d/%d**" % (validation["rows_passed"], validation["rows_total"]),
        "- Checks: **%d total, %d failed**" % (validation["total_checks"], validation["failed_check_count"]),
        "- Global checks: **%d/%d passed**; protocol audit checks: **%d/%d passed**; audit: **%s**" % (
            sum(1 for g in global_checks if g["passed"]), len(global_checks),
            sum(1 for c in protocol_audit_checks if c["passed"]), len(protocol_audit_checks),
            "PASS" if (audit_ok and protocol_audit_ok) else "FAIL"),
        "",
        "## Notes",
        "",
        "- Ratios against the external reference: `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO`, `R_throughput = P_NYXO / P_ref`; "
        "`R_throughput = 1/R_t` is verified within 1e-3 relative on every matched row and side.",
        "- Code-change contrast S = T_m13_control / T_m14 (>1 means m14 faster). Positive contrast verdicts are engineering "
        "attribution only and are never counted as matched verdicts against the external reference.",
        "- Tiers: native (tiered UIR JIT rows), runtime (UIR scalar/tensor interpreter and optimizer rows), integrated "
        "(8 AIG workloads, legacy executor and AIG->UIR cached module), end-to-end (standalone AOT subprocess row and "
        "full zero_grad -> forward -> loss -> backward -> SGD training row). The direct reference tier is external "
        "CPython/NumPy/OpenBLAS execution and is not a NYXO tier.",
        "- Geomean S is shown per tier/domain only as context for verified matched rows; n is given. No pooled "
        "cross-tier score or single combined headline is produced.",
        "- Timing: harness_m14 reuses the exact Protocol 13.0 timing code (correctness, expected-value comparisons and "
        "fingerprint scans are outside the timed closures). The m14 vs m13_control contrast therefore isolates the "
        "Iteration 7 code changes under identical timing methodology.",
        "- Host disclosure: shared Windows workstation with no CPU pinning or process priority elevation; active "
        "interactive load is recorded per block in `campaign_run.json`. Interleaved ABBA blocks, pooled medians, "
        "distribution-free CIs and seeded bootstrap intervals are used; nonparametric tests do not remove load noise.",
        "- Raw per-rep timings, checks, SHAs and protocol metadata: `benchmarks/ai/protocol14_manifest.json`, "
        "`benchmarks/ai/results/methodology_audit_m14.json`, `benchmarks/ai/benchmark_protocol_m14.json`, "
        "`benchmarks/ai/results/raw_m14/`.",
        "",
    ])

    # ---------------- write outputs and audit -----------------------------
    write_json(COMPARISON_JSON, comparison)
    write_utf8(COMPARISON_MD, comparison_md)
    write_json(MANIFEST_JSON, manifest)
    write_utf8(SCORECARD_MD, scorecard_md)

    output_paths = [COMPARISON_JSON, COMPARISON_MD, MANIFEST_JSON, SCORECARD_MD]
    outputs = []
    mismatch = []
    for p in output_paths:
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        disk = p.read_bytes()
        rec = {"path": rel, "bytes": len(disk), "sha256": hashlib.sha256(disk).hexdigest()}
        outputs.append(rec)
    # verify re-read from disk matches recorded bytes/hash
    for rec in outputs:
        disk = (ROOT / rec["path"]).read_bytes()
        if len(disk) != rec["bytes"] or hashlib.sha256(disk).hexdigest() != rec["sha256"]:
            mismatch.append(rec["path"])

    audit = {
        "audit_version": "14.0",
        "protocol_version": "14.0",
        "suite": protocol["suite"],
        "generated_by": "benchmarks/ai/compare_results_m14.py",
        "generated_utc": generated_utc,
        "audit_ok": bool(audit_ok and protocol_audit_ok and not mismatch),
        "protocol": {
            "path": "benchmarks/ai/benchmark_protocol_m14.json",
            "sha256": cfg["protocol_sha256"],
            "protocol_version": protocol["protocol_version"],
            "rows": len(proto_rows),
            "frozen_history_hashes_verified": len(frozen),
        },
        "historical_protocols": hist_results,
        "raw_campaign": {
            "raw_dir": "benchmarks/ai/results/raw_m14",
            "raw_files": block_raw_files,
            "campaign_run": raw_hashes.get("campaign_run.json"),
            "parse_errors": parse_errors,
        },
        "reference_sources": reference_sources,
        "missing_reference_sources": missing_ref,
        "protocol_audit_checks": protocol_audit_checks,
        "global_checks": global_checks,
        "row_checks_summary": {
            "total_rows": len(results),
            "rows_all_checks_passed": validation["rows_passed"],
            "total_checks": validation["total_checks"],
            "failed_check_count": validation["failed_check_count"],
            "failed_checks": validation["failed_checks"],
            "per_row": [{"id": r["id"], "tier": r["tier"], "classification": r["classification"],
                         "side_classifications": r["side_classifications"],
                         "verified": r["verified"], "n_checks": len(r["checks"]),
                         "failed": [c["kind"] for c in r["checks"] if not c["passed"]]}
                        for r in results],
        },
        "classification_counts": {
            "by_tier": {t: by_tier[t]["counts"] for t in tiers},
            "by_domain": {dm: by_domain[dm]["counts"] for dm in domains},
            "by_side": {s: side_summaries[s]["counts"] for s in NYXO_SIDES},
            "side_contrasts": {cs["contrast"]: cs["counts"] for cs in contrast_summaries},
            "tier_policy": summary["tier_policy"],
        },
        "outputs": outputs,
        "output_note": "methodology_audit_m14.json cannot include its own SHA-256; the other four output "
                       "artifacts' hashes were verified against on-disk bytes after writing.",
        "on_disk_hash_mismatch": mismatch,
    }
    write_json(AUDIT_JSON, audit)

    # ---------------- console summary ------------------------------------
    print("Protocol 14.0 comparison: %d rows (%d matched, %d NYXO-only), 3 sides" % (
        len(results), summary["matched_rows"], summary["nyxo_only_rows"]))
    for side in NYXO_SIDES:
        ss = side_summaries[side]
        c = ss["counts"]
        print("  side %-11s matched=%d WIN=%d LOSS=%d TIE=%d NYXO-ONLY=%d INVALID=%d" % (
            side, ss["matched_rows"], c["NYXO WIN"], c["NYXO LOSS"], c["STATISTICAL TIE"],
            c["NYXO-ONLY"], c["INVALID"]))
    for t in tiers:
        c = by_tier[t]["counts"]
        print("  tier %-10s rows=%d WIN=%d LOSS=%d TIE=%d NYXO-ONLY=%d INVALID=%d geomeanS=%s (n=%d)" % (
            t, by_tier[t]["rows"], c["NYXO WIN"], c["NYXO LOSS"], c["STATISTICAL TIE"],
            c["NYXO-ONLY"], c["INVALID"],
            by_tier[t]["geomean_S_matched_verified"], by_tier[t]["n_matched_verified"]))
    for cs in contrast_summaries:
        c = cs["counts"]
        if cs["kind"] == "nyxo_internal_code_change":
            print("  contrast %-22s FASTER=%d SLOWER=%d NSD=%d INVALID=%d geomeanS=%s (n=%d)" % (
                cs["contrast"], c["FASTER"], c["SLOWER"], c["NO SIGNIFICANT DIFFERENCE"],
                c["INVALID"], cs["geomean_S_all_rows_internal"], cs["n"]))
        else:
            print("  contrast %-22s WIN=%d LOSS=%d TIE=%d ONLY=%d INVALID=%d geomeanS=%s (n=%d)" % (
                cs["contrast"], c["NYXO WIN"], c["NYXO LOSS"], c["STATISTICAL TIE"],
                c["NYXO-ONLY"], c["INVALID"], cs["geomean_S_matched_verified"],
                cs["n_matched_verified"]))
    for r in results:
        if r["matched"]:
            print("  %-48s %-16s S=%8.4f  CI=[%.3f, %.3f]  p=%s  checks=%d/%d" % (
                r["id"], r["classification"], r["S"],
                r["bootstrap_S"]["ci95_low_S"], r["bootstrap_S"]["ci95_high_S"],
                fmt_p(r["mann_whitney"]["p_value"]),
                sum(1 for c in r["checks"] if c["passed"]), len(r["checks"])))
        else:
            print("  %-48s %-16s T=%.4f ms  checks=%d/%d" % (
                r["id"], r["classification"], r["T_NYXO_ms"],
                sum(1 for c in r["checks"] if c["passed"]), len(r["checks"])))
    print("Code contrast m14 vs m13_control: FASTER=%d SLOWER=%d NSD=%d geomeanS=%s" % (
        overall_code["counts"]["FASTER"], overall_code["counts"]["SLOWER"],
        overall_code["counts"]["NO SIGNIFICANT DIFFERENCE"], overall_code["geomean_S"]))
    print("Validation: rows %d/%d, checks %d (failed %d), globals %d/%d, protocol audit %d/%d, audit_ok=%s" % (
        validation["rows_passed"], validation["rows_total"], validation["total_checks"],
        validation["failed_check_count"],
        sum(1 for g in global_checks if g["passed"]), len(global_checks),
        sum(1 for c in protocol_audit_checks if c["passed"]), len(protocol_audit_checks),
        audit_ok and protocol_audit_ok and not mismatch))
    if validation["failed_checks"]:
        for f in validation["failed_checks"][:20]:
            print("  FAILED %s :: %s :: %s" % (f["id"], f["kind"], f["detail"][:300]))
    for g in global_checks:
        if not g["passed"]:
            print("  GLOBAL FAIL %s :: %s" % (g["id"], g["detail"][:300]))
    for pc in protocol_audit_checks:
        if not pc["passed"]:
            print("  PROTOCOL AUDIT FAIL [%s] %s :: %s" % (pc["index"], pc["requirement"], pc["detail"][:300]))
    return 0 if (audit_ok and protocol_audit_ok and not mismatch) else 1


if __name__ == "__main__":
    raise SystemExit(main())
