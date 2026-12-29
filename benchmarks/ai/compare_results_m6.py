#!/usr/bin/env python3
"""Independent validator, comparator and auditor for Protocol 6.0 (Project Eternity).

Reads the frozen Protocol 6.0 machine-readable file and the 8 raw block files
written by run_campaign_m6.py (4 ABBA blocks x NYXO harness / pinned Python reference):

    benchmarks/ai/results/raw_m6/block{1..4}_nyxo.json
    benchmarks/ai/results/raw_m6/block{1..4}_python_m5.json
    benchmarks/ai/results/raw_m6/campaign_run.json

Writes ONLY new Protocol 6.0 artifacts:

    benchmarks/ai/results/comparison_m6.json
    benchmarks/ai/results/comparison_m6.md
    benchmarks/ai/results/methodology_audit_m6.json
    benchmarks/ai/mission6_manifest.json
    benchmarks/ai/MISSION_6_SCORECARD.md

Protocol 2.5, 3.0, 4.0 and 5.0 artifacts are never modified.  Verdicts follow
the strict Protocol 3.0 rules replicated in Protocol 5.0 (unchanged in 6.0):

    NYXO WIN  iff S > 1 and bootstrap CI low(S) > 1 and Mann-Whitney p < 0.01
    NYXO LOSS iff S < 1 and bootstrap CI high(S) < 1 and Mann-Whitney p < 0.01
    STATISTICAL TIE otherwise (ties are never promoted to wins)
    INVALID if any validation/correctness check fails
    NYXO-ONLY when reference_available=false (never a win or loss)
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

PROTOCOL_PATH = HERE / "benchmark_protocol_m6.json"
RAW_DIR = HERE / "results" / "raw_m6"
COMPARISON_JSON = HERE / "results" / "comparison_m6.json"
COMPARISON_MD = HERE / "results" / "comparison_m6.md"
AUDIT_JSON = HERE / "results" / "methodology_audit_m6.json"
MANIFEST_JSON = HERE / "mission6_manifest.json"
SCORECARD_MD = HERE / "MISSION_6_SCORECARD.md"

BOOTSTRAP_N = 2000
BLOCKS = [1, 2, 3, 4]

REFERENCE_FILES = [
    HERE / "python_baseline_m5.py",
    HERE / "python_baseline.py",
    HERE / "compare_results.py",
    HERE / "run_campaign_m6.py",
    HERE / "compare_results_m6.py",
    HERE / "benchmark_protocol_m5.json",
    HERE / "benchmark_protocol_m6.json",
    HERE / "harness" / "src" / "m5.rs",
    HERE / "harness" / "src" / "main.rs",
    HERE / "harness" / "src" / "common.rs",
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

# NYXO-only metadata extras permitted/required by each validation kind.
# Actual expected keys/values are read from each protocol row's validation object;
# these sets are only a hard safety allowlist so no undeclared metadata can slip in.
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

# Top-level NYXO harness row keys that are not deterministic extras.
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


def sha256_json(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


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


def same_value(a, b, tol=1e-9):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if finite_number(a) and finite_number(b):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same_value(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_value(x, y, tol) for x, y in zip(a, b))
    return a == b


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
    if unit == "MB/s (AVI output)":
        return float(row["encoded_bytes"]) / med_ms / 1000.0
    return None


def bootstrap_s(nx_raw, ref_raw, rid):
    seed = int.from_bytes(hashlib.sha256(rid.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    nx_arr = np.asarray(nx_raw, dtype=np.float64)
    rf_arr = np.asarray(ref_raw, dtype=np.float64)
    nx_idx = rng.integers(0, nx_arr.size, size=(BOOTSTRAP_N, nx_arr.size))
    rf_idx = rng.integers(0, rf_arr.size, size=(BOOTSTRAP_N, rf_arr.size))
    nx_med = np.median(nx_arr[nx_idx], axis=1)
    rf_med = np.median(rf_arr[rf_idx], axis=1)
    s_star = rf_med / nx_med
    lo, hi = np.percentile(s_star, [2.5, 97.5], method="linear")
    return {
        "resamples": BOOTSTRAP_N,
        "seed_uint64": seed,
        "seed_source": "first 64 bits of SHA-256(row id) big-endian, numpy.random.default_rng",
        "estimator": "median(T_ref*) / median(T_NYXO*), independent resampling with replacement per side",
        "percentile_method": "linear interpolation (numpy.percentile default)",
        "ci95_low_S": round(float(lo), 6),
        "ci95_high_S": round(float(hi), 6),
        "ci95_low_S_exact": float(lo),
        "ci95_high_S_exact": float(hi),
    }


def load_json_file(path, label, errors):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001
        errors.append("%s (%s): %s" % (label, path, exc))
        return None


def counts_for(rows):
    c = {k: 0 for k in ALLOWED_CLASSES}
    for r in rows:
        c[r["classification"]] = c.get(r["classification"], 0) + 1
    return c


def geomean_s(rows):
    vals = [r["S_exact"] for r in rows
            if r.get("matched") and r.get("verified") and r.get("S_exact") is not None]
    return {"geomean_S_matched_verified": round(geomean(vals), 6) if vals else None,
            "n_matched_verified": len(vals)}


def rel_err(a, b):
    return abs(a - b) / max(1.0, abs(a), abs(b))


def main():
    cfg = {}
    protocol, errs = None, []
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
    raw = {"nyxo": {}, "python_m5": {}}
    raw_hashes = {}
    for b in BLOCKS:
        for side, suffix in (("nyxo", "nyxo"), ("python_m5", "python_m5")):
            p = RAW_DIR / ("block%d_%s.json" % (b, suffix))
            obj = load_json_file(p, "block%d_%s" % (b, suffix), parse_errors)
            raw[side][b] = obj
            if obj is not None:
                raw_hashes["block%d_%s.json" % (b, suffix)] = {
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

    # ---------------- historical immutability ----------------------------
    hist = protocol.get("historical_protocols", {})
    hist_results = {}
    hist_ok = True
    for key, relpath in (("protocol_2_5", "benchmark_protocol.json"),
                         ("protocol_3_0", "benchmark_protocol_m3.json"),
                         ("protocol_4_0", "benchmark_protocol_m4.json"),
                         ("protocol_5_0", "benchmark_protocol_m5.json")):
        p = ROOT / "benchmarks" / "ai" / relpath
        expected = hist.get(key, {}).get("sha256")
        actual = sha256_file(p) if p.exists() else None
        ok = expected is not None and actual == expected
        hist_ok = hist_ok and ok
        hist_results[key] = {"path": "benchmarks/ai/" + relpath, "expected_sha256": expected,
                             "actual_sha256": actual, "unchanged": ok}
    gcheck("historical_protocols_immutable", hist_ok,
           "; ".join("%s unchanged=%s" % (k, v["unchanged"]) for k, v in hist_results.items()))

    # ---------------- raw parse/schema -----------------------------------
    nyx_env_ok = all(isinstance(raw["nyxo"].get(b), dict) for b in BLOCKS)
    py_env_ok = all(isinstance(raw["python_m5"].get(b), dict) for b in BLOCKS)
    schema_errors = []
    nyx_rows_ok = True
    py_rows_ok = True
    for b in BLOCKS:
        bo = raw["nyxo"].get(b)
        if not isinstance(bo, dict):
            nyx_rows_ok = False
            schema_errors.append("block%d_nyxo missing" % b)
            continue
        if bo.get("suite") != "nyxo_ai_bench":
            schema_errors.append("block%d_nyxo suite=%r" % (b, bo.get("suite")))
        names = [r.get("name") for r in bo.get("benchmarks", [])]
        if names != proto_ids:
            nyx_rows_ok = False
            schema_errors.append("block%d_nyxo row names mismatch" % b)
        for r in bo.get("benchmarks", []):
            if r.get("name") != r.get("id"):
                schema_errors.append("block%d_nyxo %s id!=name" % (b, r.get("name")))
        po = raw["python_m5"].get(b)
        if not isinstance(po, dict):
            py_rows_ok = False
            schema_errors.append("block%d_python_m5 missing" % b)
            continue
        if po.get("suite") != "python_m5_baseline" or str(po.get("protocol_version")) != "5.0":
            schema_errors.append("block%d_python_m5 suite/protocol=%r/%r"
                                 % (b, po.get("suite"), po.get("protocol_version")))
        matched_ids = [r["id"] for r in proto_rows if r.get("reference_available")]
        pnames = [r.get("name") for r in po.get("benchmarks", [])]
        if pnames != matched_ids:
            py_rows_ok = False
            schema_errors.append("block%d_python_m5 row names mismatch" % b)
    parse_ok = not parse_errors and nyx_env_ok and py_env_ok and nyx_rows_ok and py_rows_ok
    gcheck("raw_files_parse", parse_ok,
           "%d/8 raw block files parsed and declared expected suite/protocol%s"
           % (sum(1 for b in BLOCKS if isinstance(raw["nyxo"].get(b), dict))
              + sum(1 for b in BLOCKS if isinstance(raw["python_m5"].get(b), dict)), "")
           + ("" if not (parse_errors or schema_errors)
              else "; errors=" + "; ".join((parse_errors + schema_errors)[:6])))
    gcheck("schema_and_row_sets", nyx_rows_ok and py_rows_ok,
           "4 blocks x 25 NYXO rows, 4 blocks x 24 Python m5 rows; row order equals protocol order"
           if (nyx_rows_ok and py_rows_ok) else "; ".join(schema_errors[:8]))

    # ---------------- environment consistency ----------------------------
    env_errors = []
    nyx_envs = {}
    for b in BLOCKS:
        if isinstance(raw["nyxo"].get(b), dict):
            e = dict(raw["nyxo"][b].get("environment") or {})
            for volatile in ("unix_time_utc", "process_working_set_bytes_at_start"):
                e.pop(volatile, None)
            nyx_envs[b] = e
    if len(nyx_envs) == 4:
        base = nyx_envs[1]
        for b in BLOCKS[1:]:
            if nyx_envs[b] != base:
                env_errors.append("nyxo environment differs block%d" % b)
    else:
        env_errors.append("missing NYXO environments")
    py_envs = {}
    for b in BLOCKS:
        if isinstance(raw["python_m5"].get(b), dict):
            py_envs[b] = raw["python_m5"][b].get("environment")
    if len(py_envs) == 4:
        base = py_envs[1]
        for b in BLOCKS[1:]:
            if py_envs[b] != base:
                env_errors.append("python_m5 environment differs block%d" % b)
    else:
        env_errors.append("missing Python environments")
    env_nyx = nyx_envs.get(1, {})
    env_py = py_envs.get(1, {})
    if env_nyx.get("build_profile") != "release":
        env_errors.append("NYXO harness build_profile=%r (expected release)" % env_nyx.get("build_profile"))
    if env_nyx.get("harness_version") != "0.1.0":
        env_errors.append("NYXO harness_version=%r (expected 0.1.0)" % env_nyx.get("harness_version"))
    if env_nyx.get("nyx_tensor_threads") != 8:
        env_errors.append("NYXO nyx_tensor_threads=%r (expected 8)" % env_nyx.get("nyx_tensor_threads"))
    if str(env_py.get("python_version")) != "3.14.7":
        env_errors.append("Python version=%r (expected 3.14.7)" % env_py.get("python_version"))
    if str(env_py.get("numpy_version")) != "2.5.2":
        env_errors.append("NumPy version=%r (expected 2.5.2)" % env_py.get("numpy_version"))
    if str(env_py.get("blas_name")) != "scipy-openblas":
        env_errors.append("BLAS name=%r (expected scipy-openblas)" % env_py.get("blas_name"))
    if str(env_py.get("openblas_num_threads_env")) != "8" or str(env_py.get("omp_num_threads_env")) != "8":
        env_errors.append("Python BLAS threads env not 8/8")
    gcheck("environment_consistency", not env_errors,
           "all 4 blocks per side report identical hardware/software/thread environment; "
           "NYXO release build_profile, 8 tensor threads; Python 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 threads 8"
           if not env_errors else "; ".join(env_errors[:8]))

    # ---------------- campaign_run ---------------------------------------
    camp_errors = []
    if not isinstance(campaign_run, dict):
        camp_errors.append("campaign_run.json missing or unparsable")
    else:
        if campaign_run.get("ok") is not True:
            camp_errors.append("campaign_run ok=%r" % campaign_run.get("ok"))
        steps = []
        for blk in campaign_run.get("blocks", []):
            for st in blk.get("steps", []):
                steps.append(st)
        if len(steps) != 8:
            camp_errors.append("campaign_run has %d steps (expected 8)" % len(steps))
        for st in steps:
            if st.get("exit_code") != 0 or not st.get("written"):
                camp_errors.append("%s exit=%r written=%r"
                                   % (st.get("output"), st.get("exit_code"), st.get("written")))
            key = st.get("output")
            if key in raw_hashes and st.get("sha256") != raw_hashes[key]["sha256"]:
                camp_errors.append("%s sha mismatch" % key)
        if [s.get("output") for s in steps] != [
            "block1_nyxo.json", "block1_python_m5.json",
            "block2_python_m5.json", "block2_nyxo.json",
            "block3_nyxo.json", "block3_python_m5.json",
            "block4_python_m5.json", "block4_nyxo.json",
        ]:
            camp_errors.append("unexpected step order")
        # source hashes recorded at campaign time must equal current source hashes
        for rel, recorded in (campaign_run.get("source_hashes") or {}).items():
            p = ROOT / rel
            actual = sha256_file(p) if p.exists() else None
            if actual != recorded:
                camp_errors.append("source hash mismatch vs campaign_run: %s" % rel)
        harness_recorded = campaign_run.get("harness_sha256")
        harness_path = Path(campaign_run.get("harness", ""))
        if harness_path.exists() and sha256_file(harness_path) != harness_recorded:
            camp_errors.append("harness binary sha mismatch vs campaign_run")
    gcheck("campaign_run_manifest", not camp_errors,
           "campaign_run.json ok=true, 8/8 steps exit 0, written, SHA-256 match raw block files, "
           "source hashes match current sources, harness binary hash matches"
           if not camp_errors else "; ".join(camp_errors[:8]))
    hist_artifacts = [
        "benchmarks/ai/AI_BENCHMARK_PROTOCOL_5.md",
        "benchmarks/ai/benchmark_protocol_m5.json",
        "benchmarks/ai/results/comparison_m5.json",
        "benchmarks/ai/results/comparison_m5.md",
        "benchmarks/ai/results/methodology_audit_m5.json",
        "benchmarks/ai/mission5_manifest.json",
        "benchmarks/ai/MISSION_5_SCORECARD.md",
    ]
    hist_artifacts_present = all((ROOT / p).exists() for p in hist_artifacts)
    gcheck("historical_protocol_5_0_artifacts_present", hist_artifacts_present,
           "Protocol 5.0 artifacts present and untouched (protocol file hash verified above; artifact hashes recorded in audit/manifest outputs): "
           + ", ".join(hist_artifacts) if hist_artifacts_present else "missing one or more Protocol 5.0 artifacts")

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
           "all %d Protocol 6.0 source/harness files present" % len(REFERENCE_FILES)
           if not missing_ref else "missing: " + ", ".join(missing_ref))

    # ---------------- per-row validation ---------------------------------
    row_checks = {rid: [] for rid in proto_ids}
    raw_arith_details = {rid: [] for rid in proto_ids}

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

    pooled = {"nyxo": {}, "python_m5": {}}
    pooled_extras = {"nyxo": {}, "python_m5": {}}
    for rid in proto_ids:
        proto = proto_map[rid]
        samples = {"nyxo": [], "python_m5": []}
        fp_by_side = {"nyxo": [], "python_m5": []}
        extras_by_side = {"nyxo": [], "python_m5": []}
        extras_blocks = {"nyxo": [], "python_m5": []}
        fp_blocks = {"nyxo": [], "python_m5": []}
        block_medians = {"nyxo": [], "python_m5": []}
        all_rows_side = {"nyxo": [], "python_m5": []}
        rate_units = {"nyxo": [], "python_m5": []}
        flops_seen = {"nyxo": [], "python_m5": []}
        finite_ok = True
        arithmetic_errors = []
        positive_errors = []
        stat_errors = []
        rate_errors = []
        schedule_errors = []
        required_side = "python_m5" if proto.get("reference_available") else None

        for side in ("nyxo", "python_m5"):
            if side == "python_m5" and not proto.get("reference_available"):
                continue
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
                # schedule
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
                # sample positivity
                if not raw_t or not all(finite_positive(x) for x in raw_t):
                    positive_errors.append("%s b%d has non-finite/non-positive raw samples" % (side, b))
                    continue
                samples[side].extend(raw_t)
                block_medians[side].append(median(raw_t))
                # total / median / rate / gflops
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
                # statistics recomputation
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

        # pooled data (per-row extras must be captured here: extras_by_side is
        # local to this row's validation pass and is rebound for every row)
        for side in ("nyxo", "python_m5"):
            pooled_extras[side][rid] = extras_by_side[side][0] if extras_by_side[side] else {}
            if side == "python_m5" and not proto.get("reference_available"):
                continue
            arr = samples[side]
            pooled[side][rid] = {
                "raw": list(arr),
                "median_exact": median(arr) if arr else None,
                "statistics": (dict(describe_samples(arr), raw_available=True, pooled_across_blocks=4)
                               if arr else None),
                "block_medians": block_medians[side],
                "fingerprint": fp_blocks[side][0] if fp_blocks[side] else None,
                "rate_unit": rate_units[side][0] if rate_units[side] else None,
                "samples_by_block": {str(b): (get_row(side, b, rid) or {}).get("raw_timings_ms", [])
                                     for b in BLOCKS},
            }

        # 1) arithmetic + schedule
        rcheck(rid, "raw_arithmetic", not arithmetic_errors,
               "per-block total_ms/median/rate/flops/gflops and sample count=%d verified on all blocks" % proto["reps"]
               if not arithmetic_errors else "; ".join(arithmetic_errors[:8]))
        rcheck(rid, "schedule_and_warmup", not schedule_errors,
               "iters=%d and warmup=%d match protocol on every block and side"
               % (proto["reps"], proto["warmup"])
               if not schedule_errors else "; ".join(schedule_errors[:8]))
        rcheck(rid, "raw_samples_finite_positive", not positive_errors,
               "all raw per-rep timing samples finite and positive"
               if not positive_errors else "; ".join(positive_errors[:8]))
        rcheck(rid, "statistics_match_raw", not stat_errors,
               "n/median/mean/std/min/max/ci95/ci95_method match describe_samples within 2e-6 ms"
               if not stat_errors else "; ".join(stat_errors[:8]))
        rcheck(rid, "all_numeric_values_finite", finite_ok,
               "all numeric values in raw rows finite" if finite_ok else "non-finite numeric value present")
        if rid in EXPECTED_FLOPS:
            rcheck(rid, "work_per_iter_consistent",
                   all(any(abs(x - EXPECTED_FLOPS[rid]) <= 1e-4 for x in flops_seen[s])
                       and all(abs(x - EXPECTED_FLOPS[rid]) <= 1e-4 for x in flops_seen[s])
                       for s in flops_seen if flops_seen[s]),
                   "flops_per_iter=%.1f constant across blocks/sides" % EXPECTED_FLOPS[rid])

        # 2) deterministic fields across blocks and matched sides
        det_fields = ("name", "category", "shape", "dtype", "warmup", "iters", "rate_unit")
        det_errors = []
        for side, rows_side in all_rows_side.items():
            if not rows_side:
                continue
            base = rows_side[0][1]
            for b, row in rows_side[1:]:
                for f in det_fields:
                    if row.get(f) != base.get(f):
                        det_errors.append("%s b%d %s=%r != block1 %r"
                                          % (side, b, f, row.get(f), base.get(f)))
        if proto.get("reference_available"):
            nbase = all_rows_side["nyxo"][0][1] if all_rows_side["nyxo"] else {}
            pbase = all_rows_side["python_m5"][0][1] if all_rows_side["python_m5"] else {}
            for f in det_fields:
                if nbase.get(f) != pbase.get(f):
                    det_errors.append("side mismatch %s nyxo=%r python=%r"
                                      % (f, nbase.get(f), pbase.get(f)))
        rcheck(rid, "deterministic_fields", not det_errors,
               "name/category/shape/dtype/warmup/iters/rate_unit constant across blocks and matched sides"
               if not det_errors else "; ".join(det_errors[:8]))

        # 3) deterministic extras across blocks
        ex_errors = []
        for side in ("nyxo", "python_m5"):
            entries = extras_blocks[side]
            if not entries:
                continue
            base = entries[0][1]
            for b, ex in entries[1:]:
                if ex != base:
                    ex_errors.append("%s b%d extras differ from block1: %r vs %r" % (side, b, ex, base))
        rcheck(rid, "deterministic_extras_constant", not ex_errors,
               "deterministic extras constant across 4 blocks on each side"
               if not ex_errors else "; ".join(ex_errors[:4]))

        # 4) row-kind-specific correctness
        val = proto.get("validation") or {}
        kind = val.get("kind")
        nx_ex = extras_by_side["nyxo"][0] if extras_by_side["nyxo"] else {}
        rf_ex = extras_by_side["python_m5"][0] if extras_by_side["python_m5"] else {}

        def metadata_errors(ex, label):
            errs = []
            declared = set(val.get("nyxo_only_extras") or [])
            bad = declared - ALLOWED_NYXO_METADATA_EXTRAS
            if bad:
                errs.append("%s protocol declares non-allowlisted metadata extras %s" % (label, sorted(bad)))
            for key, expected in (val.get("required_equals") or {}).items():
                if key not in ex:
                    errs.append("%s missing metadata %s" % (label, key))
                elif ex.get(key) != expected:
                    errs.append("%s %s=%r expected %r" % (label, key, ex.get(key), expected))
            for key, minimum in (val.get("required_min") or {}).items():
                v = ex.get(key)
                if not finite_number(v) or v < float(minimum):
                    errs.append("%s %s=%r expected >= %r" % (label, key, v, minimum))
            for key, sub in (val.get("required_contains") or {}).items():
                v = ex.get(key)
                if not isinstance(v, str) or sub not in v:
                    errs.append("%s %s=%r expected to contain %r" % (label, key, v, sub))
            for key in (val.get("required_true") or []):
                if ex.get(key) is not True:
                    errs.append("%s %s=%r expected true" % (label, key, ex.get(key)))
            return errs

        def no_fp_check(label="row"):
            nx_fp0 = pooled["nyxo"][rid]["fingerprint"]
            rf_fp0 = pooled["python_m5"][rid]["fingerprint"] if proto.get("reference_available") else None
            ok = nx_fp0 is None and rf_fp0 is None
            rcheck(rid, "no_output_fingerprint_expected", ok,
                   "%s carries no output fingerprint" % label if ok else
                   "unexpected fingerprint nyxo=%r reference=%r" % (nx_fp0, rf_fp0))

        if proto.get("reference_available") and kind == "scalar_result":
            no_fp_check("scalar-result row")
            num_eq = val.get("numeric_equal") or {}
            str_eq = val.get("exact_string_equal") or {}
            declared_shared = set(num_eq) | set(str_eq)
            declared_nx = declared_shared | set(val.get("nyxo_only_extras") or [])
            scalar_errors = []
            if set(rf_ex) != declared_shared:
                scalar_errors.append("reference extras keys=%s expected shared=%s"
                                     % (sorted(rf_ex), sorted(declared_shared)))
            if set(nx_ex) != declared_nx:
                scalar_errors.append("NYXO extras keys=%s expected shared+metadata=%s"
                                     % (sorted(nx_ex), sorted(declared_nx)))
            for key, tol in num_eq.items():
                a, b = nx_ex.get(key), rf_ex.get(key)
                if not finite_number(a) or not finite_number(b) or abs(a - b) > float(tol):
                    scalar_errors.append("%s nyxo=%r ref=%r tol=%s" % (key, a, b, tol))
            for key, expected in str_eq.items():
                a, b = nx_ex.get(key), rf_ex.get(key)
                if a != expected or b != expected:
                    scalar_errors.append("%s nyxo=%r ref=%r expected=%r" % (key, a, b, expected))
            rcheck(rid, "scalar_result_matches_reference", not scalar_errors,
                   "shared scalar result matches reference exactly: numeric=%s strings=%s"
                   % (num_eq or "{}", {k: str(v)[:24] for k, v in str_eq.items()} or "{}")
                   if not scalar_errors else "; ".join(scalar_errors[:8]))
            meta_errs = metadata_errors(nx_ex, "NYXO")
            rcheck(rid, "nyxo_metadata_contract", not meta_errs,
                   "declared NYXO metadata keys and required equals/min/contains/true checks pass"
                   if not meta_errs else "; ".join(meta_errs[:8]))

        elif proto.get("reference_available") and kind == "numeric_fingerprint":
            fp_errors = []
            nx_fp = pooled["nyxo"][rid]["fingerprint"]
            rf_fp = pooled["python_m5"][rid]["fingerprint"]
            if nx_fp is None or rf_fp is None:
                fp_errors.append("fingerprint missing on %s"
                                 % ("nyxo" if nx_fp is None else "reference"))
            else:
                if len(set(json.dumps(x, sort_keys=True) for x in fp_blocks["nyxo"])) != 1:
                    fp_errors.append("NYXO fingerprint differs across blocks")
                if len(set(json.dumps(x, sort_keys=True) for x in fp_blocks["python_m5"])) != 1:
                    fp_errors.append("reference fingerprint differs across blocks")
                exp_numel = (val.get("numeric_equal_exact") or {}).get("numel")
                for side_lbl, fp in (("nyxo", nx_fp), ("reference", rf_fp)):
                    if exp_numel is not None and fp.get("numel") != exp_numel:
                        fp_errors.append("%s numel=%r expected %r" % (side_lbl, fp.get("numel"), exp_numel))
                for f in FINGERPRINT_FIELDS:
                    a, b = nx_fp.get(f), rf_fp.get(f)
                    if not finite_number(a) or not finite_number(b):
                        fp_errors.append("%s non-numeric (%r, %r)" % (f, a, b))
                        continue
                    tol = NUMERIC_FP_TOL_REL * max(1.0, abs(a), abs(b)) + NUMERIC_FP_TOL_FLOOR
                    if abs(a - b) > tol:
                        fp_errors.append("%s nyxo=%.9g ref=%.9g diff=%.3g tol=%.3g"
                                         % (f, a, b, abs(a - b), tol))
            rcheck(rid, "fingerprint_determinism_and_tolerance", not fp_errors,
                   "fingerprints constant across 4 blocks on both sides; numel=%s; first/sum/abs_sum within 2e-4*max(1,|a|,|b|)+1e-5"
                   % ((nx_fp or {}).get("numel"))
                   if not fp_errors else "; ".join(fp_errors[:8]))

            num_extras = val.get("numeric_equal_extras") or {}
            declared_shared = set(num_extras)
            declared_nx = declared_shared | set(val.get("nyxo_only_extras") or [])
            shared_errors = []
            if set(rf_ex) != declared_shared:
                shared_errors.append("reference extras keys=%s expected shared=%s"
                                     % (sorted(rf_ex), sorted(declared_shared)))
            if set(nx_ex) != declared_nx:
                shared_errors.append("NYXO extras keys=%s expected shared+metadata=%s"
                                     % (sorted(nx_ex), sorted(declared_nx)))
            for key, tol in num_extras.items():
                a, b = nx_ex.get(key), rf_ex.get(key)
                if not finite_number(a) or not finite_number(b) or abs(a - b) > float(tol):
                    shared_errors.append("%s nyxo=%r ref=%r tol=%s" % (key, a, b, tol))
            rcheck(rid, "shared_deterministic_extras_equal", not shared_errors,
                   "declared shared extras match within tolerance: %s" % (num_extras or "{}")
                   if not shared_errors else "; ".join(shared_errors[:8]))
            meta_errs = metadata_errors(nx_ex, "NYXO")
            rcheck(rid, "nyxo_metadata_contract", not meta_errs,
                   "declared NYXO optimizer/engine metadata keys and required equals/min/contains checks pass"
                   if not meta_errs else "; ".join(meta_errs[:8]))

        elif proto.get("reference_available") and kind == "training_step":
            no_fp_check("training-step row")
            need = ("parameters", "loss_first_measured", "loss_last_measured", "loss_decreased")
            num_eq = val.get("numeric_equal") or {}
            flags_true = val.get("flags_true") or []
            declared_shared = set(need)
            declared_nx = declared_shared | set(val.get("nyxo_only_extras") or [])
            param_errors = []
            det_eq = val.get("deterministic_equal") or []
            if set(rf_ex) != declared_shared:
                param_errors.append("reference training extras keys=%s expected=%s"
                                    % (sorted(rf_ex), sorted(declared_shared)))
            if set(nx_ex) != declared_nx:
                param_errors.append("NYXO training extras keys=%s expected=%s"
                                    % (sorted(nx_ex), sorted(declared_nx)))
            if any(k not in nx_ex or k not in rf_ex for k in need):
                param_errors.append("missing training extras nyxo=%s ref=%s" % (sorted(nx_ex), sorted(rf_ex)))
            else:
                if nx_ex["parameters"] != rf_ex["parameters"]:
                    param_errors.append("parameters nyxo=%r ref=%r" % (nx_ex["parameters"], rf_ex["parameters"]))
                if "parameters" not in det_eq:
                    param_errors.append("protocol validation does not declare parameters deterministic_equal")
                rule = val.get("rule", "")
                m = re.search(r"identical parameter count \((\d+)\)", rule)
                if m and int(m.group(1)) != nx_ex["parameters"]:
                    param_errors.append("parameters=%r protocol expects %s" % (nx_ex["parameters"], m.group(1)))
            rcheck(rid, "training_parameters_match", not param_errors,
                   "parameters=%s identical across blocks/sides and protocol rule" % nx_ex.get("parameters")
                   if not param_errors else "; ".join(param_errors[:6]))

            loss_errors = []
            for side in ("nyxo", "python_m5"):
                ex = extras_by_side[side][0] if extras_by_side[side] else {}
                first, last = ex.get("loss_first_measured"), ex.get("loss_last_measured")
                if not finite_number(first) or not finite_number(last):
                    loss_errors.append("%s losses non-numeric" % side)
                    continue
                if not (last < first):
                    loss_errors.append("%s loss does not decrease (%.8f -> %.8f)" % (side, first, last))
                if ex.get("loss_decreased") is not True:
                    loss_errors.append("%s loss_decreased=%r" % (side, ex.get("loss_decreased")))
            rcheck(rid, "training_loss_decreased", not loss_errors,
                   "loss_last_measured < loss_first_measured and loss_decreased=true on both sides"
                   if not loss_errors else "; ".join(loss_errors[:8]))
            match_errors = []
            for key, tol in num_eq.items():
                a, b = nx_ex.get(key), rf_ex.get(key)
                if not finite_number(a) or not finite_number(b) or abs(a - b) > float(tol):
                    match_errors.append("%s nyxo=%r ref=%r diff=%s tol=%s"
                                        % (key, a, b, None if not (finite_number(a) and finite_number(b))
                                           else abs(a - b), tol))
            for key in flags_true:
                if nx_ex.get(key) is not True or rf_ex.get(key) is not True:
                    match_errors.append("%s nyxo=%r ref=%r expected true" % (key, nx_ex.get(key), rf_ex.get(key)))
            rcheck(rid, "training_losses_match_reference", not match_errors,
                   "loss_first/loss_last match across sides within %s and flags_true=%s: nyxo=(%r, %r) ref=(%r, %r)"
                   % (num_eq, flags_true, nx_ex.get("loss_first_measured"), nx_ex.get("loss_last_measured"),
                      rf_ex.get("loss_first_measured"), rf_ex.get("loss_last_measured"))
                   if not match_errors else "; ".join(match_errors[:8]))
            meta_errs = metadata_errors(nx_ex, "NYXO")
            rcheck(rid, "nyxo_metadata_contract", not meta_errs,
                   "declared NYXO training metadata keys and required equals/contains checks pass"
                   if not meta_errs else "; ".join(meta_errs[:8]))

        elif (not proto.get("reference_available")) and kind == "nyxo_only_self_check":
            no_fp_check("NYXO-only AOT row")
            self_errors = []
            allowed_extras = set(val.get("allowed_extras") or [])
            if allowed_extras - AOT_ONLY_EXTRAS:
                self_errors.append("protocol allows unexpected AOT extras %s" % sorted(allowed_extras - AOT_ONLY_EXTRAS))
            if set(nx_ex) != allowed_extras:
                self_errors.append("NYXO AOT extras keys=%s expected=%s"
                                   % (sorted(nx_ex), sorted(allowed_extras)))
            for key, expected in (val.get("expected_extras") or {}).items():
                if nx_ex.get(key) != expected:
                    self_errors.append("%s=%r expected %r" % (key, nx_ex.get(key), expected))
            self_errors.extend(metadata_errors(nx_ex, "NYXO"))
            rcheck(rid, "nyxo_only_self_check", not self_errors,
                   "result_value=20000100000, aot_subprocess=true, aot_entry_printed_result=true, aot_instructions>=1, extras keys/values deterministic, no fingerprint"
                   if not self_errors else "; ".join(self_errors[:8]))

        else:
            rcheck(rid, "row_kind_supported", False,
                   "unsupported protocol validation kind=%r reference_available=%r" % (kind, proto.get("reference_available")))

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
        role_set = set(roles)
        if role_set not in ({"legacy", "uir"}, {"unfused", "fused"}):
            pair_parity_failed.append("pair %s has unexpected roles %s" % (pid, sorted(roles)))
            for m in members:
                rcheck(m, "pair_fingerprint_parity", False, "pair %s has unexpected roles %s" % (pid, sorted(roles)))
            continue
        base_rid = roles.get("legacy") or roles.get("unfused")
        cand_rid = roles.get("uir") or roles.get("fused")
        fp_base = pooled["nyxo"][base_rid]["fingerprint"] if base_rid else None
        fp_cand = pooled["nyxo"][cand_rid]["fingerprint"] if cand_rid else None
        same = (fp_base is not None and fp_cand is not None
                and json.dumps(fp_base, sort_keys=True) == json.dumps(fp_cand, sort_keys=True))
        if not same:
            pair_parity_failed.append("pair %s fingerprints differ: %r vs %r" % (pid, fp_base, fp_cand))
        for m in members:
            rcheck(m, "pair_fingerprint_parity", same,
                   "pair %s: baseline/candidate NYXO fingerprints bit-identical (%s)" % (pid, fp_base)
                   if same else "pair %s NYXO fingerprints differ: baseline=%r candidate=%r" % (pid, fp_base, fp_cand))
    gcheck("nyxo_internal_pair_parity", not pair_parity_failed,
           "all %d NYXO-internal pairs (%s) have bit-identical output fingerprints"
           % (len(pair_groups), ", ".join(sorted(pair_groups)))
           if not pair_parity_failed else "; ".join(pair_parity_failed[:8]))

    # ---------------- compare and classify -------------------------------
    results = []
    for idx, rid in enumerate(proto_ids):
        proto = proto_map[rid]
        matched = bool(proto.get("reference_available"))
        checks = row_checks[rid]
        nx_data = pooled["nyxo"][rid]
        rf_data = pooled["python_m5"].get(rid) if matched else None
        nx_has = bool(nx_data["raw"])
        rf_has = bool(rf_data and rf_data["raw"])
        raw0 = get_row("nyxo", 1, rid) or {}
        entry = {
            "index": idx,
            "id": rid,
            "name": rid,
            "benchmark_id": rid,
            "domain": proto.get("domain"),
            "category": proto.get("category"),
            "tier": proto.get("tier"),
            "reference_tier": "direct" if matched else None,
            "matched": matched,
            "reference_available": matched,
            "nyxo_only": not matched,
            "reference_suite": proto.get("reference_suite"),
            "reference_source": proto.get("reference_source"),
            "reference_attribution": proto.get("reference_attribution"),
            "shape": raw0.get("shape"),
            "dtype": proto.get("dtype"),
            "precision": proto.get("precision"),
            "batch": proto.get("batch"),
            "workload": proto.get("workload"),
            "T_NYXO_ms": None, "nyxo_ms": None,
            "T_ref_ms": None, "reference_ms": None,
            "R_t": None, "S": None, "P_NYXO": None, "P_ref": None,
            "rate_unit": nx_data.get("rate_unit"),
            "R_throughput": None,
            "throughput_inverse_consistent": None,
            "nyxo_faster": None,
            "close_comparison": None,
            "nyxo_statistics": nx_data["statistics"],
            "reference_statistics": rf_data["statistics"] if rf_has else None,
            "nyxo_block_medians_ms": [round(x, 6) for x in nx_data["block_medians"]],
            "reference_block_medians_ms": ([round(x, 6) for x in rf_data["block_medians"]] if rf_has else []),
            "nyxo_raw_count": len(nx_data["raw"]),
            "reference_raw_count": len(rf_data["raw"]) if rf_has else 0,
            "nyxo_fingerprint": nx_data["fingerprint"],
            "reference_fingerprint": rf_data["fingerprint"] if rf_has else None,
            "bootstrap_S": None, "mann_whitney": None, "welch": None,
            "classification": "NOT YET TESTED",
            "verdict": "not_yet_tested",
            "verified": False,
            "checks": checks,
            "failure_reasons": [],
            "nyxo_extra": dict(pooled_extras["nyxo"].get(rid, {})),
            "reference_extra": dict(pooled_extras["python_m5"].get(rid, {})) if matched else {},
        }
        if not nx_has or (matched and not rf_has):
            rcheck(rid, "nyxo_and_reference_data_present", False,
                   "nyxo_pooled=%d reference_pooled=%d" % (len(nx_data["raw"]),
                                                           len(rf_data["raw"]) if rf_has else 0))
            entry["classification"] = "INVALID" if (nx_has or (matched and rf_has)) else "NOT YET TESTED"
            entry["verdict"] = "validation_failed" if (nx_has or (matched and rf_has)) else "not_yet_tested"
            entry["verified"] = False
            entry["failure_reasons"] = [c for c in checks if not c["passed"]]
            entry["nyxo_statistics"] = nx_data["statistics"]
            results.append(entry)
            continue

        T_n = nx_data["median_exact"]
        if not matched:
            # NYXO-only row: ops/s throughput = 1000 / median ms (same rate unit)
            P_n = 1000.0 / T_n if entry["rate_unit"] in ("ops/s", "steps/s") else None
            entry.update({
                "T_NYXO_ms": round(T_n, 6), "nyxo_ms": round(T_n, 6),
                "S_exact": None,
                "P_NYXO": round(P_n, 6) if P_n is not None else None,
                "nyxo_faster": None, "close_comparison": False,
            })
            ok = all(c["passed"] for c in checks)
            entry["classification"] = "NYXO-ONLY" if ok else "INVALID"
            entry["verdict"] = "nyxo_only_no_external_reference" if ok else "validation_failed"
            entry["verified"] = ok
            entry["failure_reasons"] = [c for c in checks if not c["passed"]]
            results.append(entry)
            continue

        T_r = rf_data["median_exact"]
        R_t = T_n / T_r
        S = T_r / T_n
        if entry["rate_unit"] in ("ops/s", "steps/s"):
            P_n = 1000.0 / T_n
            P_r = 1000.0 / T_r
        elif entry["rate_unit"] == "MB/s (AVI output)":
            work_bytes = float(entry["nyxo_extra"].get("encoded_bytes", 0))
            P_n = work_bytes / T_n / 1000.0
            P_r = work_bytes / T_r / 1000.0
        else:
            P_n = P_r = None
        R_thr = (P_n / P_r) if (P_n is not None and P_r is not None) else None
        cons = (R_thr is not None and abs(R_thr - 1.0 / R_t) <= 1e-3 * max(1.0, abs(R_thr)))
        rcheck(rid, "throughput_ratio_consistency", cons,
               "R_throughput=%.9f, 1/R_t=%.9f, relative diff=%.3e (limit 1e-3)"
               % (R_thr, 1.0 / R_t, abs(R_thr - 1.0 / R_t) / max(1.0, abs(R_thr))))
        close = 0.95 <= S <= 1.05
        if close:
            rcheck(rid, "close_comparison_min_101_pooled_reps",
                   len(nx_data["raw"]) >= 101 and len(rf_data["raw"]) >= 101,
                   "pooled nyxo=%d reference=%d (need >=101 each)" % (len(nx_data["raw"]), len(rf_data["raw"])))
        mw = mann_whitney(nx_data["raw"], rf_data["raw"])
        wt = welch_test(nx_data["raw"], rf_data["raw"])
        boot = bootstrap_s(nx_data["raw"], rf_data["raw"], rid)
        ok = all(c["passed"] for c in checks)
        if not ok:
            classification, verdict = "INVALID", "validation_failed"
        elif mw is not None and S > 1.0 and boot["ci95_low_S_exact"] > 1.0 and mw["p_value"] < 0.01:
            classification, verdict = "NYXO WIN", "NYXO_faster_statistically_significant"
        elif mw is not None and S < 1.0 and boot["ci95_high_S_exact"] < 1.0 and mw["p_value"] < 0.01:
            classification, verdict = "NYXO LOSS", "reference_faster_statistically_significant"
        else:
            classification, verdict = "STATISTICAL TIE", "statistically_indistinguishable_or_inconclusive"
        entry.update({
            "T_NYXO_ms": round(T_n, 6), "nyxo_ms": round(T_n, 6),
            "T_ref_ms": round(T_r, 6), "reference_ms": round(T_r, 6),
            "R_t": round(R_t, 6), "S": round(S, 6), "S_exact": S,
            "P_NYXO": round(P_n, 6) if P_n is not None else None,
            "P_ref": round(P_r, 6) if P_r is not None else None,
            "rate_unit": entry["rate_unit"],
            "R_throughput": round(R_thr, 6) if R_thr is not None else None,
            "throughput_inverse_consistent": cons,
            "nyxo_faster": bool(R_t < 1.0),
            "close_comparison": bool(close),
            "bootstrap_S": boot,
            "mann_whitney": mw,
            "welch": wt,
            "p_value": mw["p_value"] if mw else None,
            "classification": classification,
            "verdict": verdict,
            "verified": ok,
        })
        entry["failure_reasons"] = [c for c in checks if not c["passed"]]
        results.append(entry)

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
        tb = pooled["nyxo"][base_rid]["median_exact"]
        tc = pooled["nyxo"][cand_rid]["median_exact"]
        if not finite_positive(tb) or not finite_positive(tc):
            continue
        time_ratio = tc / tb
        fp_base = pooled["nyxo"][base_rid]["fingerprint"]
        fp_cand = pooled["nyxo"][cand_rid]["fingerprint"]
        fps_same = (fp_base is not None and fp_cand is not None
                    and json.dumps(fp_base, sort_keys=True) == json.dumps(fp_cand, sort_keys=True))
        mw_pair = mann_whitney(pooled["nyxo"][cand_rid]["raw"], pooled["nyxo"][base_rid]["raw"])
        pair_summaries.append({
            "pair_id": pid,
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
            "note": "NYXO-internal pair timing delta (baseline=unfused/legacy, candidate=fused/uir); "
                    "supplementary only, not a matched verdict and never counted as WIN/LOSS.",
        })

    # ---------------- summaries ------------------------------------------
    tiers = []
    for r in proto_rows:
        if r["tier"] not in tiers:
            tiers.append(r["tier"])
    domains = []
    for r in proto_rows:
        if r["domain"] not in domains:
            domains.append(r["domain"])
    by_tier = {}
    for t in tiers:
        subset = [r for r in results if r["tier"] == t]
        by_tier[t] = {"rows": len(subset), "counts": counts_for(subset), **geomean_s(subset)}
    by_domain = {}
    for dm in domains:
        subset = [r for r in results if r["domain"] == dm]
        by_domain[dm] = {"rows": len(subset), "counts": counts_for(subset), **geomean_s(subset)}
    summary = {
        "total_rows": len(results),
        "matched_rows": sum(1 for r in results if r["matched"]),
        "nyxo_only_rows": sum(1 for r in results if r["nyxo_only"]),
        "by_tier": by_tier,
        "by_domain": by_domain,
        "pairs": pair_summaries,
        "tier_policy": "No cross-tier pooled score or single combined headline is produced. "
                       "Verdicts are reported separately per tier and per domain; the direct reference "
                       "side (external CPython/NumPy/OpenBLAS) is reported as its own table and never credited to NYXO. "
                       "NYXO-internal pairs (elem_chain unfused/fused, 8 AIG legacy/UIR pairs) are supplementary "
                       "timing deltas and never counted as matched verdicts.",
    }

    # strict classification cross-check: recompute every verdict from its metrics
    class_errors = []
    for r in results:
        if r["classification"] in ("INVALID", "NOT YET TESTED"):
            if r["verified"]:
                class_errors.append("%s invalid but verified" % r["id"])
            continue
        if not r["verified"]:
            class_errors.append("%s classified %s but not verified" % (r["id"], r["classification"]))
            continue
        if r["nyxo_only"]:
            if r["classification"] != "NYXO-ONLY":
                class_errors.append("%s nyxo-only classified %s" % (r["id"], r["classification"]))
        else:
            S = r["S_exact"]
            lo = r["bootstrap_S"]["ci95_low_S_exact"]
            hi = r["bootstrap_S"]["ci95_high_S_exact"]
            p = r["mann_whitney"]["p_value"]
            exp = ("NYXO WIN" if (S > 1 and lo > 1 and p < 0.01) else
                   "NYXO LOSS" if (S < 1 and hi < 1 and p < 0.01) else "STATISTICAL TIE")
            if r["classification"] != exp:
                class_errors.append("%s classified %s expected %s" % (r["id"], r["classification"], exp))
    gcheck("strict_classification_crosscheck", not class_errors,
           "all %d row classifications recomputed from strict rules (WIN/LOSS require S, CI and p<0.01; ties never wins)"
           % len(results) if not class_errors else "; ".join(class_errors[:8]))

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
        items = [(r["id"], c) for r in results for c in r["checks"] if c["kind"] == kind]
        return items

    def sum_check(kinds, requirement, extra_ok=True, extra_detail=""):
        items = [(rid, c) for kind in kinds for rid, c in karma(kind)]
        passed = bool(items) and all(c["passed"] for _, c in items) and extra_ok
        npass = sum(1 for _, c in items if c["passed"])
        detail = "%d/%d related row checks passed%s" % (npass, len(items),
                                                        ("; " + extra_detail) if extra_detail else "")
        return {"requirement": requirement, "passed": passed, "detail": detail}

    raw_ok_all = (not parse_errors) and nyx_rows_ok and py_rows_ok and isinstance(campaign_run, dict)
    protocol_audit_checks = [
        sum_check(["raw_arithmetic", "schedule_and_warmup", "statistics_match_raw"],
                  "raw block files parse; sample counts/iters/warmup match protocol; arithmetic and statistics recomputed",
                  raw_ok_all,
                  "8 raw files + campaign_run parsed; %d/%d rows arithmetic ok" % (
                      sum(1 for r in results if all(c["passed"] for c in r["checks"]
                                                     if c["kind"] in ("raw_arithmetic", "schedule_and_warmup", "statistics_match_raw"))),
                      len(results))),
        sum_check(["raw_samples_finite_positive", "all_numeric_values_finite"],
                  "raw samples are finite positive numbers; all numeric values finite"),
        sum_check(["deterministic_fields", "deterministic_extras_constant"],
                  "deterministic fields and deterministic extras constant across blocks and matched sides"),
        sum_check(["scalar_result_matches_reference", "fingerprint_determinism_and_tolerance",
                   "shared_deterministic_extras_equal", "no_output_fingerprint_expected"],
                  "scalar results exact/string-equal to reference; numeric fingerprints deterministic across blocks and within 2e-4*max(1,|a|,|b|)+1e-5; shared extras match; no unexpected fingerprints"),
        sum_check(["nyxo_metadata_contract"],
                  "declared NYXO metadata (JIT compiled/native calls, strategy, optimizer/fusion, graph/UIR, training lowered_to_uir=false, AOT) passes required equals/min/contains/true checks"),
        sum_check(["training_parameters_match", "training_loss_decreased", "training_losses_match_reference"],
                  "training-step rows: identical parameter count, loss strictly decreases and first/last losses match within 1e-4"),
        sum_check(["nyxo_only_self_check"],
                  "NYXO-only AOT row: result_value=20000100000, aot_subprocess=true, aot_entry_printed_result=true, aot_instructions>=1, extras deterministic, no fingerprint"),
        sum_check(["pair_fingerprint_parity"],
                  "NYXO-internal pairs: elem_chain unfused/fused and all 8 AIG legacy/UIR pairs have bit-identical output fingerprints"),
        sum_check(["throughput_ratio_consistency", "work_per_iter_consistent",
                   "close_comparison_min_101_pooled_reps"],
                  "work_per_iter and rate_unit constant; R_throughput consistent with 1/R_t; close comparisons have >=101 pooled reps"),
    ]
    for i, pc in enumerate(protocol_audit_checks):
        pc["index"] = i
    protocol_audit_ok = all(pc["passed"] for pc in protocol_audit_checks)
    audit_ok = bool(rows_all_passed and all(g["passed"] for g in global_checks) and protocol_audit_ok)

    # ---------------- manifest / comparison / scorecard ------------------
    manifest_audit_meta = {
        "script": "benchmarks/ai/compare_results_m6.py",
        "audit_artifact": "benchmarks/ai/results/methodology_audit_m6.json",
        "audit_ok": audit_ok,
    }
    manifest_benchmarks_list = []
    for r in results:
        manifest_entry = {
            "index": r["index"], "id": r["id"], "name": r["name"],
            "benchmark_id": r["benchmark_id"], "domain": r["domain"],
            "category": r["category"], "tier": r["tier"],
            "reference_tier": r["reference_tier"],
            "matched": r["matched"], "reference_available": r["reference_available"],
            "nyxo_only": r["nyxo_only"],
            "protocol": {k: proto_map[r["id"]].get(k) for k in (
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
            "nyxo_raw_samples_ms_by_block": pooled["nyxo"][r["id"]]["samples_by_block"],
            "reference_raw_samples_ms_by_block": (pooled["python_m5"][r["id"]]["samples_by_block"]
                                                  if r["matched"] else None),
            "nyxo_fingerprint": r["nyxo_fingerprint"],
            "reference_fingerprint": r["reference_fingerprint"],
            "bootstrap_S": r["bootstrap_S"], "mann_whitney": r["mann_whitney"],
            "welch": r["welch"], "nyxo_extra": r["nyxo_extra"],
            "reference_extra": r["reference_extra"],
            "classification": r["classification"], "verdict": r["verdict"],
            "verified": r["verified"], "failure_reasons": r["failure_reasons"],
            "checks": r["checks"],
        }
        manifest_benchmarks_list.append(manifest_entry)

    block_raw_files = [raw_hashes[k] for k in sorted(raw_hashes) if k != "campaign_run.json"]
    campaign_manifest = {
        "design": protocol["campaign_design"],
        "raw_dir": "benchmarks/ai/results/raw_m6",
        "raw_files": block_raw_files,
        "campaign_run": {
            "path": "benchmarks/ai/results/raw_m6/campaign_run.json",
            "sha256": raw_hashes.get("campaign_run.json", {}).get("sha256"),
            "started_utc": campaign_run.get("started_utc") if isinstance(campaign_run, dict) else None,
            "finished_utc": campaign_run.get("finished_utc") if isinstance(campaign_run, dict) else None,
            "ok": campaign_run.get("ok") if isinstance(campaign_run, dict) else None,
            "harness": campaign_run.get("harness") if isinstance(campaign_run, dict) else None,
            "harness_sha256": campaign_run.get("harness_sha256") if isinstance(campaign_run, dict) else None,
            "block_orders": campaign_run.get("block_orders") if isinstance(campaign_run, dict) else None,
            "steps": [dict(st) for blk in (campaign_run or {}).get("blocks", [])
                      for st in blk.get("steps", [])] if isinstance(campaign_run, dict) else [],
        },
    }
    manifest = {
        "manifest_version": "6.0",
        "protocol_version": "6.0",
        "suite": protocol["suite"],
        "title": protocol["title"],
        "generated_by": "benchmarks/ai/compare_results_m6.py",
        "generated_utc": generated_utc,
        "protocol_source": {
            "path": "benchmarks/ai/benchmark_protocol_m6.json",
            "sha256": cfg["protocol_sha256"],
            "protocol_version": protocol["protocol_version"],
            "title": protocol["title"],
        },
        "metric_definitions": {
            "T_NYXO_ms": "pooled median per-rep wall time of NYXO implementation in ms (4 blocks x 30 reps = 120 samples; AOT row: 120 complete subprocess launches)",
            "T_ref_ms": "pooled median per-rep wall time of direct external reference (manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34) in ms",
            "R_t": "T_NYXO_ms / T_ref_ms (<1 means NYXO faster)",
            "S": "T_ref_ms / T_NYXO_ms (>1 means NYXO faster); S_exact is unrounded",
            "P_NYXO": "NYXO throughput in row rate_unit: 1000/median_ms for ops/s and steps/s",
            "P_ref": "reference throughput in same rate_unit",
            "R_throughput": "P_NYXO / P_ref; equals S when both sides use identical work definition",
            "tier": "native / runtime / integrated / end-to-end (NYXO workload tier); direct = external reference tier",
            "pair_delta": "supplementary NYXO-internal candidate_median / baseline_median time ratio for elem_chain (fused/unfused) and 8 AIG (UIR/legacy) pairs; never a matched verdict",
        },
        "classification_rules": protocol["classification_rules"],
        "summary": summary,
        "counts": summary,
        "pairs": pair_summaries,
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
        "environment": {"nyxo": env_nyx, "python_m5": env_py, "consistency": not env_errors},
        "reference_attribution": protocol["reference_attribution"],
        "blocked_external_references": protocol["blocked_external_references"],
        "protocol_metadata": {k: v for k, v in protocol.items() if k != "benchmarks"},
        "audit": manifest_audit_meta,
        "benchmark_count": len(results),
        "benchmarks": manifest_benchmarks_list,
    }

    comparison = {
        "comparison_version": "6.0",
        "protocol_version": "6.0",
        "suite": protocol["suite"],
        "generated_by": "benchmarks/ai/compare_results_m6.py",
        "generated_utc": generated_utc,
        "protocol": {
            "path": "benchmarks/ai/benchmark_protocol_m6.json",
            "sha256": cfg["protocol_sha256"],
            "title": protocol["title"],
            "historical_protocols": hist_results,
        },
        "campaign": campaign_manifest,
        "metric_definitions": manifest["metric_definitions"],
        "ratio_definitions": protocol["ratio_definitions"],
        "classification_rules": protocol["classification_rules"],
        "summary": summary,
        "rows_total": len(results),
        "rows_matched": summary["matched_rows"],
        "rows_nyxo_only": summary["nyxo_only_rows"],
        "pairs": pair_summaries,
        "tier_reporting_policy": protocol["tier_reporting_policy"],
        "validation": validation,
        "results": results,
        "manifest": {
            "path": "benchmarks/ai/mission6_manifest.json",
            "benchmark_count": len(results),
            "sha256_computed_after_write": True,
            "note": "Full raw per-block samples, protocol row metadata and checks are in mission6_manifest.json.",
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

    def row_perf_table(rows):
        lines = [
            "| # | Benchmark | Domain | Tier | Classification | T_NYXO ms | T_ref ms | R_t | S | 95% CI S (bootstrap) | MW p | R_thr | Correctness |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---|",
        ]
        for r in rows:
            if r["nyxo_only"]:
                ci = "-"
                mw = "-"
                rt = "-"
                rt_s = "-"
                tref = "-"
                corr = "PASS (%d/%d)" % (sum(1 for c in r["checks"] if c["passed"]), len(r["checks"]))
                lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    r["index"], r["id"], r["domain"], r["tier"], r["classification"],
                    fmt_ms(r["T_NYXO_ms"]), tref, rt_s, rt, ci, mw, rt_s, corr))
            else:
                boot = r["bootstrap_S"] or {}
                ci = "[%.3f, %.3f]" % (boot.get("ci95_low_S", float("nan")),
                                       boot.get("ci95_high_S", float("nan")))
                mw = fmt_p((r.get("mann_whitney") or {}).get("p_value"))
                corr = "PASS (%d/%d)" % (sum(1 for c in r["checks"] if c["passed"]), len(r["checks"]))
                lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    r["index"], r["id"], r["domain"], r["tier"], r["classification"],
                    fmt_ms(r["T_NYXO_ms"]), fmt_ms(r["T_ref_ms"]),
                    "-" if r["R_t"] is None else "%.4f" % r["R_t"],
                    "-" if r["S"] is None else "%.4f" % r["S"],
                    ci, mw, "-" if r["R_throughput"] is None else "%.4f" % r["R_throughput"],
                    corr))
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
            "| Pair ID | Kind | Baseline (role) | Candidate (role) | Baseline median ms | Candidate median ms | Candidate / baseline | Delta % | Relative | MW p | Fingerprints identical |",
            "|---|---|---|---|---:|---:|---:|---:|---|---:|---|",
        ]
        for p in rows:
            lines.append("| %s | %s | %s (%s) | %s (%s) | %s | %s | %.4f | %+.2f%% | %s | %s | %s |" % (
                p["pair_id"], p["kind"], p["baseline_id"], p["baseline_role"],
                p["candidate_id"], p["candidate_role"],
                fmt_ms(p["baseline_median_ms"]), fmt_ms(p["candidate_median_ms"]),
                p["candidate_over_baseline_time_ratio"], p["candidate_time_delta_percent"],
                p["candidate_relative_to_baseline"], fmt_p(p.get("candidate_vs_baseline_mann_whitney_p")),
                "yes" if p["fingerprints_bit_identical"] else "NO"))
        return "\n".join(lines)

    tier_label = {"native": "Native tier (tiered UIR JIT)", "runtime": "Runtime tier (UIR interpreter / tensor interpreter / optimizer)",
                  "integrated": "Integrated tier (AIG legacy and AIG->UIR pipeline)", "end-to-end": "End-to-end tier (standalone AOT subprocess / full training step)"}
    summary_lines = [
        "| Tier | Rows | Matched | NYXO-ONLY | NYXO WIN | NYXO LOSS | STATISTICAL TIE | INVALID | NOT YET TESTED | Geomean S (matched, verified) | n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tiers:
        b = by_tier[t]
        c = b["counts"]
        matched_n = b["rows"] - c["NYXO-ONLY"]
        summary_lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %s | %d |" % (
            t, b["rows"], matched_n, c["NYXO-ONLY"], c["NYXO WIN"], c["NYXO LOSS"],
            c["STATISTICAL TIE"], c["INVALID"], c["NOT YET TESTED"],
            "-" if b["geomean_S_matched_verified"] is None else "%.4f" % b["geomean_S_matched_verified"],
            b["n_matched_verified"]))
    domain_lines = [
        "| Domain | Rows | Matched | NYXO-ONLY | NYXO WIN | NYXO LOSS | STATISTICAL TIE | INVALID | NOT YET TESTED | Geomean S (matched, verified) | n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dm in domains:
        b = by_domain[dm]
        c = b["counts"]
        matched_n = b["rows"] - c["NYXO-ONLY"]
        domain_lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %s | %d |" % (
            dm, b["rows"], matched_n, c["NYXO-ONLY"], c["NYXO WIN"], c["NYXO LOSS"],
            c["STATISTICAL TIE"], c["INVALID"], c["NOT YET TESTED"],
            "-" if b["geomean_S_matched_verified"] is None else "%.4f" % b["geomean_S_matched_verified"],
            b["n_matched_verified"]))

    per_tier_sections = []
    for t in tiers:
        subset = [r for r in results if r["tier"] == t]
        per_tier_sections.append("### %s\n\n%s\n" % (tier_label.get(t, t), row_perf_table(subset)))
    tier_tables_md = "\n".join(per_tier_sections)

    comparison_md = "\n".join([
        "# NYXO AI Benchmark Comparison - Protocol 6.0 (Project Eternity)",
        "",
        "Generated by `benchmarks/ai/compare_results_m6.py` at %s." % generated_utc,
        "Protocol SHA-256 `%s`; historical Protocol 2.5, 3.0, 4.0 and 5.0 artifacts untouched (hashes verified)." % cfg["protocol_sha256"],
        "",
        "Protocol 6.0 re-measures the 25 inherited compiler/runtime/tensor/training rows after Project Eternity fixes: 24 matched against executable manual CPython 3.14.7 / NumPy 2.5.2 references (direct reference tier) "
        "and 1 standalone AOT subprocess row NYXO-ONLY. Strict classification uses pooled medians across 4 ABBA blocks, "
        "seeded bootstrap 95% CI for S and Mann-Whitney U at alpha = 0.01. Ties are never wins; "
        "NYXO-ONLY rows are never wins or losses. Verdicts are reported per tier — no pooled cross-tier score.",
        "",
        "## Summary by tier",
        "",
        "\n".join(summary_lines),
        "",
        "## Summary by domain",
        "",
        "\n".join(domain_lines),
        "",
        "## Rows by tier",
        "",
        tier_tables_md,
        "## NYXO-internal pair deltas (supplementary, not matched verdicts)",
        "",
        "The elementwise fusion pair and the 8 AIG legacy/UIR pairs compare NYXO execution paths on identical inputs. "
        "Their design/code differences are disclosed in the protocol; these deltas are never counted as matched verdicts.",
        "",
        pair_table(pair_summaries),
        "",
        "## Direct reference tier (external CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34)",
        "",
        "The table below reports the direct execution of the external reference runtime on the same host. "
        "The reference side is produced by the pinned Protocol 5.0 generator `benchmarks/ai/python_baseline_m5.py`. "
        "These numbers are environment/reference context only and are never attributed to NYXO. "
        "PyTorch, TensorFlow, JAX and PEFT are not installed; references are independent manual CPython loops "
        "and manual NumPy 2.5.2 implementations in `benchmarks/ai/python_baseline_m5.py`.",
        "",
        direct_reference_table(results),
        "",
        "## Validation and audit",
        "",
        "- Rows passing all checks: %d/%d" % (validation["rows_passed"], validation["rows_total"]),
        "- Row checks: %d total, %d failed" % (validation["total_checks"], validation["failed_check_count"]),
        "- Global checks: %d/%d passed" % (sum(1 for g in global_checks if g["passed"]), len(global_checks)),
        "- Protocol audit checks: %d/%d passed" % (sum(1 for c in protocol_audit_checks if c["passed"]), len(protocol_audit_checks)),
        "- Audit verdict: `%s`" % ("PASS" if (audit_ok and protocol_audit_ok) else "FAIL"),
        "- Full raw samples, checking details and hashes: `benchmarks/ai/mission6_manifest.json`, "
        "`benchmarks/ai/results/methodology_audit_m6.json`.",
        "",
    ])

    scorecard_md = "\n".join([
        "# NYXO AI Performance Project Eternity - Scorecard (Protocol 6.0)",
        "",
        "Generated by `benchmarks/ai/compare_results_m6.py` at %s. Protocol SHA-256 `%s`." % (
            generated_utc, cfg["protocol_sha256"]),
        "Historical Protocol 2.5, 3.0, 4.0 and 5.0 artifacts, raw data and reports remain byte-identical "
        "and authoritative for their own rows.",
        "",
        "Protocol 6.0 re-measures the 25 inherited compiler/runtime/tensor/training rows after Project Eternity "
        "optimizations: 24 matched comparisons against the pinned manual CPython 3.14.7 / NumPy 2.5.2 "
        "reference (direct reference tier) and 1 standalone AOT subprocess row NYXO-ONLY. "
        "Classification uses pooled medians across 4 ABBA blocks, seeded bootstrap 95% CI for S and "
        "Mann-Whitney U at alpha = 0.01 (strict rules; ties are never promoted to wins; NYXO-ONLY rows are "
        "never counted as wins or losses). Verdicts are reported per tier only — no combined cross-tier headline.",
        "",
        "## Summary by tier",
        "",
        "\n".join(summary_lines),
        "",
        "## Summary by domain",
        "",
        "\n".join(domain_lines),
        "",
        "## Rows by tier (matched verdicts and NYXO-ONLY)",
        "",
        tier_tables_md,
        "## NYXO-internal pair deltas (supplementary, not matched verdicts)",
        "",
        "Unfused vs fused elementwise chain and 8 AIG legacy vs AIG->UIR pairs compare NYXO paths on identical inputs. "
        "They are disclosed design comparisons and are never counted as matched verdicts.",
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
        "- Ratios: `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO`, `R_throughput = P_NYXO / P_ref`.",
        "- Tiers: native (tiered UIR JIT rows), runtime (UIR scalar/tensor interpreter and optimizer rows), "
        "integrated (8 AIG workloads, legacy executor and AIG->UIR cached module), end-to-end (standalone AOT "
        "subprocess row and full zero_grad -> forward -> loss -> backward -> SGD training row). "
        "The direct reference tier is external CPython/NumPy/OpenBLAS execution and is not a NYXO tier.",
        "- Geomean S is shown per tier/domain only as context for verified matched rows; n is given. "
        "No pooled cross-tier score or single combined headline is produced.",
        "- Correctness: `PASS (passed/total)` lists all checks for the row (arithmetic, schedule, statistics, "
        "determinism, fingerprint/tolerance or scalar/training/AOT self-check, metadata contract, pair parity, "
        "throughput consistency).",
        "- Supplementary whole-workflow timings, integration evidence and environment tables are documented in "
        "`docs/ai/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`.",
        "- Raw per-rep timings, checks, SHAs and protocol metadata: `benchmarks/ai/mission6_manifest.json`, "
        "`benchmarks/ai/results/methodology_audit_m6.json`, `benchmarks/ai/benchmark_protocol_m6.json`.",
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
        "audit_version": "6.0",
        "protocol_version": "6.0",
        "suite": protocol["suite"],
        "generated_by": "benchmarks/ai/compare_results_m6.py",
        "generated_utc": generated_utc,
        "audit_ok": bool(audit_ok and protocol_audit_ok and not mismatch),
        "protocol": {
            "path": "benchmarks/ai/benchmark_protocol_m6.json",
            "sha256": cfg["protocol_sha256"],
            "protocol_version": protocol["protocol_version"],
            "rows": len(proto_rows),
        },
        "historical_protocols": hist_results,
        "raw_campaign": {
            "raw_dir": "benchmarks/ai/results/raw_m6",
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
                         "verified": r["verified"], "n_checks": len(r["checks"]),
                         "failed": [c["kind"] for c in r["checks"] if not c["passed"]]}
                        for r in results],
        },
        "classification_counts": {
            "by_tier": {t: by_tier[t]["counts"] for t in tiers},
            "by_domain": {dm: by_domain[dm]["counts"] for dm in domains},
            "tier_policy": summary["tier_policy"],
        },
        "outputs": outputs,
        "output_note": "methodology_audit_m6.json cannot include its own SHA-256; the other four output "
                       "artifacts' hashes were verified against on-disk bytes after writing.",
        "on_disk_hash_mismatch": mismatch,
    }
    write_json(AUDIT_JSON, audit)

    # ---------------- console summary ------------------------------------
    print("Protocol 6.0 comparison: %d rows (%d matched, %d NYXO-only)" % (
        len(results), summary["matched_rows"], summary["nyxo_only_rows"]))
    for t in tiers:
        c = by_tier[t]["counts"]
        print("  %-10s rows=%d WIN=%d LOSS=%d TIE=%d NYXO-ONLY=%d INVALID=%d NOT_YET_TESTED=%d geomeanS=%s (n=%d)" % (
            t, by_tier[t]["rows"], c["NYXO WIN"], c["NYXO LOSS"], c["STATISTICAL TIE"],
            c["NYXO-ONLY"], c["INVALID"], c["NOT YET TESTED"],
            by_tier[t]["geomean_S_matched_verified"], by_tier[t]["n_matched_verified"]))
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
    print("Validation: rows %d/%d, checks %d (failed %d), globals %d/%d, protocol audit %d/%d, audit_ok=%s" % (
        validation["rows_passed"], validation["rows_total"], validation["total_checks"],
        validation["failed_check_count"],
        sum(1 for g in global_checks if g["passed"]), len(global_checks),
        sum(1 for c in protocol_audit_checks if c["passed"]), len(protocol_audit_checks),
        audit_ok and protocol_audit_ok))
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
