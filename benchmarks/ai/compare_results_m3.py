#!/usr/bin/env python3
"""Protocol 3.0 (Mission 3) comparator, independent auditor and manifest generator.

Reads benchmarks/ai/benchmark_protocol_m3.json and the 12 ABBA campaign files in
benchmarks/ai/results/raw_m3/ (block{1..4} for NYXO, original Python and M3
Python), validates every row independently, pools per-rep samples, computes
R_t = T_NYXO/T_ref, S = T_ref/T_NYXO, R_throughput = P_NYXO/P_ref with
distribution-free median CIs, seeded bootstrap S CIs, Mann-Whitney U / Welch
tests and writes ONLY Protocol 3.0 outputs:

  results/comparison_m3.json
  results/comparison_m3.md
  results/methodology_audit_m3.json
  mission3_manifest.json
  MISSION_3_SCORECARD.md

Historical Protocol 2.5 artifacts are read-only inputs at most and are never
written.  Exit status is non-zero if any audit or row validation check fails.
"""

import argparse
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
    extra,
    geomean,
    is_number,
    mann_whitney,
    median,
    welch_test,
)

PROTOCOL_PATH = HERE / "benchmark_protocol_m3.json"
RAW_DIR = HERE / "results" / "raw_m3"
COMPARISON_JSON = HERE / "results" / "comparison_m3.json"
COMPARISON_MD = HERE / "results" / "comparison_m3.md"
AUDIT_JSON = HERE / "results" / "methodology_audit_m3.json"
MANIFEST_JSON = HERE / "mission3_manifest.json"
SCORECARD_MD = HERE / "MISSION_3_SCORECARD.md"
REFERENCE_SOURCES = [
    HERE / "python_baseline.py",
    HERE / "python_baseline_m3.py",
    HERE / "python_m3_training.py",
    HERE / "python_m3_agents.py",
    HERE / "compare_results.py",
    HERE / "run_campaign_m3.py",
    HERE / "benchmark_protocol_m3.json",
]
HISTORICAL_PROTOCOL = HERE / "benchmark_protocol.json"

BLOCK_FILES = []
for _b in range(1, 5):
    BLOCK_FILES.append((_b, "nyxo", RAW_DIR / ("block%d_nyxo.json" % _b)))
    BLOCK_FILES.append((_b, "python", RAW_DIR / ("block%d_python.json" % _b)))
    BLOCK_FILES.append((_b, "python_m3", RAW_DIR / ("block%d_python_m3.json" % _b)))

OLD_INDICES = list(range(0, 12)) + list(range(21, 34)) + list(range(36, 40)) + list(range(66, 75))
NEW_INDICES = list(range(12, 21)) + [34, 35] + list(range(40, 54))
GPU_INDICES = list(range(54, 66))
assert len(OLD_INDICES) == 38 and len(NEW_INDICES) == 25 and len(GPU_INDICES) ==12

BASE_KEYS = {
    "name", "id", "category", "shape", "dtype", "warmup", "iters", "total_ms",
    "per_iter_ms", "rate", "rate_unit", "statistics", "raw_timings_ms", "notes",
    "fingerprint", "process_memory", "reps", "gflops", "flops_per_iter",
    "extras",
}
TIMING_EXCLUDE_EXACT = {
    "latency_us", "per_call_us", "per_call_us_wall", "per_query_us", "per_token_ms",
    "prefill_ms", "prefill_ms_avg", "first_token_ms_avg", "decode_ms_avg",
    "decode_tokens_per_sec", "end_to_end_tokens_per_sec", "forwards_per_sec",
    "events_per_sec", "steps_per_sec", "mb_per_sec", "samples_per_sec",
    "ann_build_ms", "setup_ms", "roundtrips_per_sec", "tokens_per_sec",
    "gflops", "gateway_throughput",
}
TIMING_EXCLUDE_PREFIXES = (
    "phase_", "e2e", "program_build_ms_", "last_stage_kernel_event_ms_",
    "model_load_", "setup_ms",
)
NON_CROSS_DETERMINISTIC = {
    # Compared with explicit numeric tolerances or disclosed as different.
    "top_score", "max_abs_diff_vs_f32_engine", "gradcheck_max_abs_error",
    "gradcheck_max_rel_error", "training_loss", "grad_norm_abs_diff_vs_reference",
    "loss_abs_diff_vs_reference", "max_abs_weight_diff_vs_reference",
    "loss_first_measured", "loss_last_measured", "loss_value",
    "ann_recall_at_10", "ann_recall_at_10_error",
    "ann_filtered_recall_at_10", "ann_filtered_recall_at_10_error",
    "file_bytes", "persistence_format", "checkpoint_bytes", "result",
}
GPU_TOLERANCE_BOUNDS = {
    "gpu.elementwise.add_1M_f32": 1e-6,
    "gpu.elementwise.silu_1M_f32": 1e-5,
    "gpu.gemv.1024x1024_f32": 5e-3,
    "gpu.gemm.512x512_f32": 5e-3,
    "gpu.reduction.sum_1M_f32": 0.25,
    "gpu.softmax.256x1024_f32": 1e-5,
    "gpu.layernorm.256x512_f32": 1e-3,
    "gpu.attention.4x4x128x64_f32": 2e-3,
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj):
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_utf8(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path, obj):
    write_utf8(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def finite_positive(x):
    return is_number(x) and math.isfinite(float(x)) and float(x) > 0.0


def finite_nonneg(x):
    return is_number(x) and math.isfinite(float(x)) and float(x) >= 0.0


def same_value(a, b):
    """Exact deterministic equality with a tiny float guard for JSON round trips."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(float(a)) and math.isfinite(float(b))):
            return False
        return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)), abs(float(b)))
    return a == b


def is_timing_key(key):
    if key in TIMING_EXCLUDE_EXACT or key in BASE_KEYS:
        return True
    return any(key.startswith(p) for p in TIMING_EXCLUDE_PREFIXES)


def row_name(row):
    return row.get("name") or row.get("id")


def get_checks(row):
    return discipline_checks.setdefault(row_name(row), [])


def add_row_check(checks, kind, passed, detail=""):
    checks.append({"kind": kind, "passed": bool(passed), "detail": detail})


def class_counts(rows):
    out = {}
    for r in rows:
        c = r.get("classification", "NOT YET TESTED")
        out[c] = out.get(c, 0) + 1
    return out


def fmt_ms(x):
    if x is None:
        return "-"
    x = float(x)
    if x >= 100:
        return "%.2f" % x
    if x >= 1:
        return "%.3f" % x
    if x >= 0.001:
        return "%.4f" % x
    return "%.3e" % x


def fmt_ratio(x, digits=3):
    if x is None:
        return "-"
    return ("%." + str(digits) + "f") % float(x)


def fmt_p(x):
    if x is None:
        return "-"
    if x < 1e-6:
        return "%.2e" % x
    return "%.4f" % x


def esc_cell(v):
    if v is None:
        return "-"
    s = str(v).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    return s


def truncate(s, n):
    s = str(s)
    return s if len(s) <= n else s[: max(0, n - 1)] + "…"


NYXO_ENV_EXPECTED = {
    "os": "windows", "arch": "x86_64", "cpu_architecture": "x86_64", "logical_cpus": 8,
    "simd_backend": "avx1-runtime", "cpu_sse2": True, "cpu_sse4_1": True,
    "cpu_sse4_2": True, "cpu_avx": True, "cpu_avx2": False, "cpu_fma": False,
    "cpu_neon": False, "cuda_available": False, "opencl_available": True,
    "gpu_backend": "opencl", "build_profile": "release", "target_pointer_width": 64,
    "rayon_num_threads_env": None, "nyx_num_threads_env": None,
    "nyx_tensor_threads": 8, "rustflags_env": None, "cargo_profile": "release",
    "harness_package": "nyx_ai_bench", "harness_version": "0.1.0",
}
GPU_DEVICE_EXPECTED = {
    "name": "GeForce GT 730", "vendor": "NVIDIA Corporation", "platform": "NVIDIA CUDA",
    "driver_version": "391.35", "device_version": "OpenCL 1.1 CUDA",
    "opencl_c_version": "OpenCL C 1.1", "compute_units": 2, "max_clock_mhz": 1400,
    "max_work_group_size": 1024, "global_memory_bytes": 4294967296,
    "local_memory_bytes": 49152,
}
PY_ENV_COMMON = {
    "python_version": "3.14.7", "numpy_version": "2.5.2", "blas_name": "scipy-openblas",
    "blas_version": "0.3.34.0.0", "logical_cpus": 8,
    "openblas_num_threads_env": "8", "omp_num_threads_env": "8",
    "onnxruntime_version": "1.30.0",
}


def env_matches(env, expected):
    bad = []
    for k, v in expected.items():
        if env.get(k) != v:
            bad.append("%s expected %r got %r" % (k, v, env.get(k)))
    return bad


def check_nyxo_env(env):
    bad = env_matches(env, NYXO_ENV_EXPECTED)
    rustc = env.get("rustc_version") or ""
    cargo = env.get("cargo_version") or ""
    if not rustc.startswith("rustc 1.101.0"):
        bad.append("rustc_version=%r" % rustc.splitlines()[:1])
    if not cargo.startswith("cargo 1.101.0"):
        bad.append("cargo_version=%r" % cargo)
    settings = env.get("cargo_profile_settings") or ""
    if 'lto="thin"' not in settings or "codegen-units=1" not in settings:
        bad.append("cargo_profile_settings=%r" % settings)
    devs = env.get("opencl_devices")
    if not isinstance(devs, list) or not devs or not isinstance(devs[0], dict):
        bad.append("opencl_devices missing")
    else:
        dev = devs[0]
        for k, v in GPU_DEVICE_EXPECTED.items():
            if dev.get(k) != v:
                bad.append("gpu.%s expected %r got %r" % (k, v, dev.get(k)))
    excluded = env.get("opencl_excluded_cpu_devices")
    if not isinstance(excluded, list) or not excluded or not any("i7-3770" in str(x) for x in excluded):
        bad.append("opencl_excluded_cpu_devices=%r" % (excluded,))
    return bad


def check_python_env(env, kind):
    bad = env_matches(env, PY_ENV_COMMON)
    runner = "python_baseline.py" if kind == "python" else "python_baseline_m3.py"
    if env.get("runner") != runner:
        bad.append("runner expected %r got %r" % (runner, env.get("runner")))
    if kind == "python":
        if env.get("onnxruntime_reference_provider") != "CPUExecutionProvider":
            bad.append("onnxruntime_reference_provider=%r" % env.get("onnxruntime_reference_provider"))
        if "CPUExecutionProvider" not in (env.get("onnxruntime_session_providers") or []):
            bad.append("onnxruntime_session_providers=%r" % env.get("onnxruntime_session_providers"))
        if env.get("onnxruntime_model_sha256") != "a6e3fcf807cd0efa36df582b4c17b98b1ae9d572374549003aea308185256fed":
            bad.append("onnxruntime_model_sha256=%r" % env.get("onnxruntime_model_sha256"))
        if env.get("pandas_version") != "3.0.5":
            bad.append("pandas_version=%r" % env.get("pandas_version"))
    else:
        attr = env.get("reference_attribution") or ""
        for word in ("NumPy", "not PyTorch"):
            if word not in attr:
                bad.append("reference_attribution missing %r" % word)
    return bad


def env_minus_dynamic(env):
    return {k: v for k, v in env.items() if k not in ("process_working_set_bytes_at_start", "unix_time_utc")}


# === PART 3 ===


def main():
    ap = argparse.ArgumentParser(description="Validate and compare Protocol 3.0 Mission 3 results")
    ap.add_argument("--protocol", default=str(PROTOCOL_PATH))
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    protocol_path = Path(args.protocol)
    raw_dir = Path(args.raw_dir)
    global_checks = []
    audit_checks = []

    def gcheck(cid, passed, detail=""):
        rec = {"id": cid, "passed": bool(passed), "detail": detail}
        global_checks.append(rec)
        return rec["passed"]

    def acheck(cid, passed, detail=""):
        rec = {"id": cid, "passed": bool(passed), "detail": detail}
        audit_checks.append(rec)
        return rec["passed"]

    # ---- protocol ---------------------------------------------------------
    try:
        protocol_doc = json.loads(protocol_path.read_text(encoding="utf-8"))
        proto_rows = protocol_doc["benchmarks"]
        proto_map = {r["id"]: r for r in proto_rows}
    except Exception as exc:  # noqa: BLE001
        print("FATAL: cannot load protocol %s: %s" % (protocol_path, exc), file=sys.stderr)
        return 2
    proto_ids = [r["id"] for r in proto_rows]
    if len(proto_ids) != 75 or len(set(proto_ids)) != 75:
        print("FATAL: protocol must contain 75 unique rows, got %d (%d unique)" % (len(proto_ids), len(set(proto_ids))), file=sys.stderr)
        return 2
    protocol_sha = sha256_file(protocol_path)
    old_ids = [proto_ids[i] for i in OLD_INDICES]
    new_ids = [proto_ids[i] for i in NEW_INDICES]
    gpu_ids = [proto_ids[i] for i in GPU_INDICES]
    old_set, new_set, gpu_set = set(old_ids), set(new_ids), set(gpu_ids)
    row_sets_ok = (
        len(old_set) == 38 and len(new_set) == 25 and len(gpu_set) == 12
        and old_set | new_set | gpu_set == set(proto_ids)
        and all(proto_map[r].get("reference_available") is True for r in old_ids + new_ids)
        and all(proto_map[r].get("reference_available") is False for r in gpu_ids)
    )
    gcheck("protocol_partition", row_sets_ok, "75 rows = 38 old matched + 25 new matched + 12 GPU NYXO-only")
    historic = protocol_doc.get("historical_protocol") or {}
    hist_ok = False
    hist_detail = "historical protocol missing"
    if HISTORICAL_PROTOCOL.exists():
        actual_hist = sha256_file(HISTORICAL_PROTOCOL)
        hist_ok = actual_hist == historic.get("sha256")
        hist_detail = "actual=%s expected=%s" % (actual_hist, historic.get("sha256"))
    gcheck("historical_protocol_immutable", hist_ok, hist_detail)

    # ---- validation containers -------------------------------------------
    row_checks = {rid: [] for rid in proto_ids}
    row_errors = {rid: [] for rid in proto_ids}

    def rcheck(rid, kind, passed, detail=""):
        rec = {"kind": kind, "passed": bool(passed), "detail": detail}
        row_checks[rid].append(rec)
        if not passed:
            row_errors[rid].append("%s: %s" % (kind, str(detail)[:400]))
        return rec["passed"]

    # ---- load 12 raw files ------------------------------------------------
    blocks = {"nyxo": [], "python": [], "python_m3": []}
    raw_files_meta = []
    parse_failures = []
    for b, kind, default_path in BLOCK_FILES:
        path = raw_dir / default_path.name
        if not path.exists():
            parse_failures.append("%s missing" % path.name)
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            parse_failures.append("%s parse error: %s" % (path.name, exc))
            continue
        blocks[kind].append({"block": b, "path": path, "doc": doc, "sha256": sha256_file(path)})
        raw_files_meta.append({"block": b, "side": kind, "path": "benchmarks/ai/results/raw_m3/" + path.name, "sha256": sha256_file(path)})
    if parse_failures or any(len(blocks[k]) != 4 for k in blocks):
        print("FATAL: raw campaign files incomplete/invalid: %s" % "; ".join(parse_failures), file=sys.stderr)
        audit = {"protocol_version": "3.0", "audit_ok": False, "parse_failures": parse_failures,
                 "raw_files": raw_files_meta, "audit_checks": [{"id": "raw_files_parse", "passed": False, "detail": parse_failures}]}
        write_json(AUDIT_JSON, audit)
        return 1
    gcheck("raw_files_parse", True, "12/12 raw block files parsed as UTF-8 JSON")

    # ---- document schema, row sets/counts, environment -------------------
    doc_bad = []
    expected_suite = {"nyxo": ("nyxo_ai_bench", "0.1.0"), "python": ("python_numpy_baseline", None), "python_m3": ("python_m3_baseline", "3.0")}
    row_maps = {"nyxo": [], "python": [], "python_m3": []}
    expected_ids_by_kind = {"nyxo": proto_ids, "python": old_ids, "python_m3": new_ids}
    for kind in ("nyxo", "python", "python_m3"):
        names_ref = None
        for ent in blocks[kind]:
            doc = ent["doc"]
            if not isinstance(doc, dict):
                doc_bad.append("%s not object" % ent["path"].name)
                continue
            suite, ver = expected_suite[kind]
            if doc.get("suite") != suite:
                doc_bad.append("%s suite=%r expected %r" % (ent["path"].name, doc.get("suite"), suite))
            if kind == "nyxo" and doc.get("version") != ver:
                doc_bad.append("%s version=%r expected %r" % (ent["path"].name, doc.get("version"), ver))
            if kind == "python_m3" and doc.get("protocol_version") != ver:
                doc_bad.append("%s protocol_version=%r expected %r" % (ent["path"].name, doc.get("protocol_version"), ver))
            if kind == "nyxo":
                env_bad = check_nyxo_env(doc.get("environment") or {})
            else:
                env_bad = check_python_env(doc.get("environment") or {}, kind)
            if env_bad:
                doc_bad.append("%s (%s env): %s" % (ent["path"].name, kind, "; ".join(env_bad)))
            bmarks = doc.get("benchmarks")
            if not isinstance(bmarks, list):
                doc_bad.append("%s benchmarks not list" % ent["path"].name)
                continue
            names = []
            idbad = []
            mp = {}
            for r in bmarks:
                if not isinstance(r, dict):
                    idbad.append("non-object row")
                    continue
                nm = row_name(r)
                if not nm:
                    idbad.append("row without name/id")
                    continue
                if r.get("id") is not None and r.get("id") != nm:
                    idbad.append("%s id mismatch %r" % (nm, r.get("id")))
                if nm in mp:
                    idbad.append("duplicate row %s" % nm)
                mp[nm] = r
                names.append(nm)
            if set(names) != set(expected_ids_by_kind[kind]):
                missing = sorted(set(expected_ids_by_kind[kind]) - set(names))
                extra_rows = sorted(set(names) - set(expected_ids_by_kind[kind]))
                doc_bad.append("%s row set mismatch missing=%s extra=%s" % (ent["path"].name, missing[:5], extra_rows[:5]))
            if len(names) != len(expected_ids_by_kind[kind]):
                doc_bad.append("%s row count=%d expected=%d" % (ent["path"].name, len(names), len(expected_ids_by_kind[kind])))
            if idbad:
                doc_bad.append("%s row identity problems: %s" % (ent["path"].name, idbad[:5]))
            if names_ref is None:
                names_ref = names
            elif names != names_ref:
                doc_bad.append("%s row order differs across blocks" % ent["path"].name)
            row_maps[kind].append(mp)
    gcheck("schema_and_row_sets", not doc_bad, "12 block files verified: 4x75 NYXO, 4x38 Python original, 4x25 Python M3" if not doc_bad else doc_bad[:15])

    # Environment values must be consistent across blocks (apart from dynamic keys).
    env_bad = []
    for kind in ("nyxo", "python", "python_m3"):
        base_env = env_minus_dynamic(blocks[kind][0]["doc"].get("environment") or {})
        for ent in blocks[kind][1:]:
            if env_minus_dynamic(ent["doc"].get("environment") or {}) != base_env:
                env_bad.append("%s block %d environment differs" % (kind, ent["block"]))
    gcheck("environment_consistency", not env_bad, "all 4 blocks per side report identical hardware/software/thread environment" if not env_bad else env_bad)

    # ---- per-block arithmetic, collection ---------------------------------
    side_list = ("nyxo", "python", "python_m3")
    ref_kind = {rid: ("python" if rid in old_set else "python_m3" if rid in new_set else None) for rid in proto_ids}
    phase_rows = {proto_ids[i] for i in (12, 13, 15, 18)}
    phase_rows_with_optimizer = {proto_ids[i] for i in (12, 15, 18)}
    model_load_row = proto_ids[21]

    def extract_extras(row):
        if isinstance(row.get("extras"), dict):
            return dict(row["extras"])
        return {k: v for k, v in row.items() if k not in BASE_KEYS}

    sample_errors = {rid: [] for rid in proto_ids}
    fp_errors = {rid: [] for rid in proto_ids}
    extra_errors = {rid: [] for rid in proto_ids}
    supp_errors = {rid: [] for rid in proto_ids}
    gpu_errors = {rid: [] for rid in proto_ids}
    work_values = {rid: [] for rid in proto_ids}
    pooled_raw = {k: {} for k in side_list}
    block_medians = {k: {rid: [] for rid in proto_ids} for k in side_list}
    fp_blocks = {k: {rid: [] for rid in proto_ids} for k in side_list}
    extras_blocks = {k: {rid: [] for rid in proto_ids} for k in side_list}
    block_rows = {k: {rid: [] for rid in proto_ids} for k in side_list}
    rate_units = {k: {rid: set() for rid in proto_ids} for k in side_list}
    # supplementary raw collections per side/row
    supp_phase = {k: {rid: {} for rid in phase_rows} for k in side_list}
    supp_model_load = {k: {model_load_row: {"cold": [], "warm": []}} for k in side_list}
    supp_gpu = {"nyxo": {rid: {"e2e": [], "pbuild": [], "last_stage": []} for rid in gpu_ids}}

    for kind in side_list:
        for ent in blocks[kind]:
            b = ent["block"]
            mp = row_maps[kind][b - 1]
            for rid, row in mp.items():
                p = proto_map[rid]
                block_rows[kind][rid].append(row)
                errs = sample_errors[rid]
                iters = row.get("iters")
                warmup = row.get("warmup")
                if iters != p.get("reps") or not isinstance(iters, int) or iters <= 0:
                    errs.append("%s b%d iters=%r != protocol reps=%r" % (kind, b, iters, p.get("reps")))
                if warmup != p.get("warmup"):
                    errs.append("%s b%d warmup=%r != protocol warmup=%r" % (kind, b, warmup, p.get("warmup")))
                if rid != proto_ids[54] and isinstance(iters, int) and iters < 30:
                    errs.append("%s b%d iters=%d < 30" % (kind, b, iters))
                if rid == proto_ids[54] and isinstance(iters, int) and iters != 1:
                    errs.append("%s b%d cold-open iters=%r != 1" % (kind, b, iters))
                if "reps" in row and row.get("reps") != iters:
                    errs.append("%s b%d reps extra=%r != iters=%r" % (kind, b, row.get("reps"), iters))
                raw = row.get("raw_timings_ms")
                if not isinstance(raw, list) or not raw:
                    errs.append("%s b%d raw_timings_ms missing/empty" % (kind, b))
                    raw_f = []
                else:
                    if not all(finite_positive(x) for x in raw):
                        errs.append("%s b%d raw samples contain non-finite/non-positive values" % (kind, b))
                    raw_f = [float(x) for x in raw if is_number(x) and math.isfinite(float(x))]
                if isinstance(iters, int) and len(raw_f) != iters:
                    errs.append("%s b%d raw sample count %d != iters %d" % (kind, b, len(raw_f), iters))
                st = row.get("statistics")
                if not isinstance(st, dict) or not raw_f:
                    errs.append("%s b%d statistics missing" % (kind, b))
                    recomp = describe_samples(raw_f) if raw_f else None
                else:
                    recomp = describe_samples(raw_f)
                    if st.get("n") != len(raw_f):
                        errs.append("%s b%d statistics.n=%r != %d" % (kind, b, st.get("n"), len(raw_f)))
                    if st.get("raw_available") is not True:
                        errs.append("%s b%d statistics.raw_available=%r" % (kind, b, st.get("raw_available")))
                    for key in ("median_ms", "mean_ms", "std_ms", "min_ms", "max_ms", "ci95_low_ms", "ci95_high_ms"):
                        if not is_number(st.get(key)) or abs(float(st.get(key)) - float(recomp[key])) > 2e-6:
                            errs.append("%s b%d statistics.%s=%r recomputed=%r" % (kind, b, key, st.get(key), recomp.get(key)))
                    if st.get("ci95_method") != recomp.get("ci95_method"):
                        errs.append("%s b%d ci95_method=%r != %r" % (kind, b, st.get("ci95_method"), recomp.get("ci95_method")))
                raw_median = median(raw_f) if raw_f else None
                if raw_median is not None:
                    if not is_number(row.get("per_iter_ms")) or abs(float(row["per_iter_ms"]) - raw_median) > 2e-6:
                        errs.append("%s b%d per_iter_ms=%r != raw median %r" % (kind, b, row.get("per_iter_ms"), raw_median))
                    if not is_number(row.get("total_ms")) or abs(float(row["total_ms"]) - sum(raw_f)) > (1e-4 + 5e-7 * len(raw_f)):
                        errs.append("%s b%d total_ms=%r != sum(raw) %r" % (kind, b, row.get("total_ms"), sum(raw_f)))
                rate = row.get("rate")
                if not finite_positive(rate):
                    errs.append("%s b%d rate invalid: %r" % (kind, b, rate))
                else:
                    per_ms = float(row.get("per_iter_ms")) if is_number(row.get("per_iter_ms")) and float(row["per_iter_ms"]) > 0 else None
                    if per_ms is not None:
                        work = float(rate) * per_ms / 1000.0
                        work_values[rid].append((kind, b, work))
                        re_rate = work * 1000.0 / per_ms
                        if abs(float(rate) - re_rate) > 1e-3 * max(1.0, abs(float(rate)), abs(re_rate)):
                            errs.append("%s b%d rate inconsistent" % (kind, b))
                ru = row.get("rate_unit")
                if not isinstance(ru, str) or not ru:
                    errs.append("%s b%d rate_unit missing" % (kind, b))
                else:
                    rate_units[kind][rid].add(ru)
                pooled_raw[kind].setdefault(rid, []).extend(raw_f)
                if raw_median is not None:
                    block_medians[kind][rid].append(raw_median)
                fp = row.get("fingerprint")
                if fp is not None:
                    if not isinstance(fp, dict) or not all(k in fp for k in ("numel", "first", "sum", "abs_sum")):
                        errs.append("%s b%d malformed fingerprint" % (kind, b))
                fp_blocks[kind][rid].append((b, fp))
                extras_blocks[kind][rid].append((b, extract_extras(row)))

    # ---- supplementary timing extras (phase / model load / GPU auxiliaries) -
    for rid in phase_rows:
        for kind in ("nyxo", "python_m3"):
            rows = block_rows[kind][rid]
            prefixes = ["phase_forward_loss", "phase_backward"]
            if rid in phase_rows_with_optimizer:
                prefixes.append("phase_optimizer")
            for bi, row in enumerate(rows):
                ex = extract_extras(row)
                for prefix in prefixes:
                    k_med, k_raw = prefix + "_median_ms", prefix + "_raw_ms"
                    med, raw = ex.get(k_med), ex.get(k_raw)
                    if not isinstance(raw, list) or len(raw) != row.get("iters"):
                        supp_errors[rid].append("%s b%d %s raw list length mismatch/missing" % (kind, bi + 1, k_raw))
                    elif not all(finite_positive(x) for x in raw):
                        supp_errors[rid].append("%s b%d %s has non-finite/non-positive sample" % (kind, bi + 1, k_raw))
                    else:
                        if not finite_positive(med) or abs(float(med) - median(raw)) > 1e-5:
                            supp_errors[rid].append("%s b%d %s=%r != median(raw)=%r" % (kind, bi + 1, k_med, med, median(raw)))
                    if isinstance(raw, list):
                        supp_phase[kind][rid].setdefault(prefix, []).extend(float(x) for x in raw if is_number(x))
                sps = ex.get("samples_per_sec")
                batch = proto_map[rid].get("batch")
                if not finite_positive(sps) or not is_number(batch) or float(batch) <= 0:
                    supp_errors[rid].append("%s b%d samples_per_sec/batch invalid (%r, %r)" % (kind, bi + 1, sps, batch))
                else:
                    expected_sps = float(batch) * 1000.0 / float(row["per_iter_ms"])
                    if abs(float(sps) - expected_sps) > 1e-5 * max(1.0, expected_sps):
                        supp_errors[rid].append("%s b%d samples_per_sec=%r != batch*1000/per_iter_ms=%r" % (kind, bi + 1, sps, expected_sps))
                if rid not in phase_rows_with_optimizer:
                    for k in ("phase_optimizer_median_ms", "phase_optimizer_raw_ms"):
                        if k in ex:
                            supp_errors[rid].append("%s b%d unexpected %s" % (kind, bi + 1, k))
    for rid in model_load_row and [model_load_row]:
        for kind in ("nyxo", "python"):
            for bi, row in enumerate(block_rows[kind][rid]):
                ex = extract_extras(row)
                cold = ex.get("model_load_cold_ms")
                warm = ex.get("model_load_warm_samples_ms")
                wmed = ex.get("model_load_warm_median_ms")
                if not finite_positive(cold):
                    supp_errors[rid].append("%s b%d model_load_cold_ms invalid: %r" % (kind, bi + 1, cold))
                if not isinstance(warm, list) or len(warm) != 5 or not all(finite_positive(x) for x in warm):
                    supp_errors[rid].append("%s b%d model_load_warm_samples_ms must have 5 finite positive samples" % (kind, bi + 1))
                else:
                    if not finite_positive(wmed) or abs(float(wmed) - median(warm)) > 1e-5:
                        supp_errors[rid].append("%s b%d model_load_warm_median_ms=%r != median(warm samples)=%r" % (kind, bi + 1, wmed, median(warm)))
                    supp_model_load[kind][rid]["warm"].extend(float(x) for x in warm)
                if finite_positive(cold):
                    supp_model_load[kind][rid]["cold"].append(float(cold))
                # check keys are exactly the declared supplementation (no phase on model row etc)
                for k in ex:
                    if k.startswith("phase_") or k == "samples_per_sec":
                        supp_errors[rid].append("%s b%d unexpected %s" % (kind, bi + 1, k))
    # No phase/samples_per_sec/model_load keys outside their declared rows.
    for rid in proto_ids:
        if rid in phase_rows or rid == model_load_row:
            continue
        kinds = ["nyxo"] + ([ref_kind[rid]] if ref_kind.get(rid) else [])
        for kind in kinds:
            for bi, row in enumerate(block_rows[kind][rid]):
                ex = extract_extras(row)
                for k in ex:
                    if k.startswith("phase_") or k == "samples_per_sec":
                        supp_errors[rid].append("%s b%d unexpected %s outside declared row" % (kind, bi + 1, k))
                    if k.startswith("model_load_"):
                        supp_errors[rid].append("%s b%d unexpected %s outside declared row" % (kind, bi + 1, k))

    startup_gpu = {proto_ids[54], proto_ids[55]}
    transfer_gpu = {proto_ids[56], proto_ids[57]}
    compute_gpu = {proto_ids[i] for i in range(58, 66)}
    for rid in gpu_ids:
        proto = proto_map[rid]
        for bi, row in enumerate(block_rows["nyxo"][rid]):
            ex = extract_extras(row)
            errs = gpu_errors[rid]
            if row.get("execution_verified") is not True:
                errs.append("b%d execution_verified=%r" % (bi + 1, row.get("execution_verified")))
            for k, v in (("backend", "opencl"), ("device", "GeForce GT 730"),
                         ("driver_version", "391.35"), ("platform", "NVIDIA CUDA"),
                         ("device_version", "OpenCL 1.1 CUDA"), ("opencl_c_version", "OpenCL C 1.1"),
                         ("compute_units", 2), ("global_memory_bytes", 4294967296),
                         ("local_memory_bytes", 49152)):
                if row.get(k) != v:
                    errs.append("b%d %s=%r expected %r" % (bi + 1, k, row.get(k), v))
            if not isinstance(row.get("timing_source"), str) or not row.get("timing_source"):
                errs.append("b%d timing_source missing" % (bi + 1))
            fp = row.get("fingerprint")
            if rid in startup_gpu:
                p_raw = ex.get("program_build_ms_raw")
                if not isinstance(p_raw, list) or len(p_raw) != row.get("iters") or not all(finite_positive(x) for x in p_raw):
                    errs.append("b%d program_build_ms_raw invalid/len mismatch" % (bi + 1))
                else:
                    desc = describe_samples(p_raw)
                    for rk, dk in (("program_build_ms_median", "median_ms"), ("program_build_ms_min", "min_ms"), ("program_build_ms_max", "max_ms")):
                        rv = ex.get(rk)
                        if not is_number(rv) or abs(float(rv) - float(desc[dk])) > 2e-4:
                            errs.append("b%d %s=%r != recomputed %r" % (bi + 1, rk, rv, desc[dk]))
                    supp_gpu["nyxo"][rid]["pbuild"].extend(float(x) for x in p_raw)
                for k in ("program_source_bytes", "kernel_count"):
                    v = ex.get(k)
                    if not isinstance(v, int) or v <= 0:
                        errs.append("b%d %s invalid: %r" % (bi + 1, k, v))
            if rid in transfer_gpu:
                if row.get("roundtrip_exact") is not True:
                    errs.append("b%d roundtrip_exact=%r" % (bi + 1, row.get("roundtrip_exact")))
                if not finite_positive(ex.get("bytes_per_iter")):
                    errs.append("b%d bytes_per_iter invalid: %r" % (bi + 1, ex.get("bytes_per_iter")))
                if fp is None:
                    errs.append("b%d transfer fingerprint missing" % (bi + 1))
            if rid in compute_gpu:
                if row.get("result_verified") is not True:
                    errs.append("b%d result_verified=%r" % (bi + 1, row.get("result_verified")))
                diff = ex.get("max_abs_diff_vs_cpu")
                vt = ex.get("verification_tolerance")
                expected_bound = GPU_TOLERANCE_BOUNDS[rid]
                if not finite_nonneg(diff):
                    errs.append("b%d max_abs_diff_vs_cpu invalid: %r" % (bi + 1, diff))
                if not finite_positive(vt) or abs(float(vt) - expected_bound) > 1e-12 * max(1.0, expected_bound):
                    errs.append("b%d verification_tolerance=%r expected %r" % (bi + 1, vt, expected_bound))
                if finite_nonneg(diff) and finite_positive(vt) and float(diff) > min(float(vt), expected_bound) + 1e-15:
                    errs.append("b%d max_abs_diff_vs_cpu=%r > tolerance=%r" % (bi + 1, diff, vt))
                if not isinstance(ex.get("verified_against"), str) or not ex.get("verified_against"):
                    errs.append("b%d verified_against missing" % (bi + 1))
                if "bytes_per_iter" in ex and not finite_positive(ex.get("bytes_per_iter")):
                    errs.append("b%d bytes_per_iter invalid" % (bi + 1))
                if not finite_positive(ex.get("working_set_bytes_estimate")):
                    errs.append("b%d working_set_bytes_estimate invalid" % (bi + 1))
                if fp is None:
                    errs.append("b%d compute fingerprint missing" % (bi + 1))
                if rid == proto_ids[62]:
                    lraw = ex.get("last_stage_kernel_event_ms_raw")
                    lmed = ex.get("last_stage_kernel_event_ms_median")
                    if not isinstance(lraw, list) or len(lraw) != row.get("iters") or not all(finite_positive(x) for x in lraw):
                        errs.append("b%d last_stage_kernel_event_ms_raw invalid/len mismatch" % (bi + 1))
                    elif not is_number(lmed) or abs(float(lmed) - median(lraw)) > 2e-4:
                        errs.append("b%d last_stage_kernel_event_ms_median=%r != median(raw)=%r" % (bi + 1, lmed, median(lraw)))
                    else:
                        supp_gpu["nyxo"][rid]["last_stage"].extend(float(x) for x in lraw)
            # e2e timing validation on every transfer/compute GPU row
            if rid in transfer_gpu or rid in compute_gpu:
                eraw = ex.get("e2e_raw_timings_ms")
                if not isinstance(eraw, list) or len(eraw) != row.get("iters") or not all(finite_positive(x) for x in eraw):
                    errs.append("b%d e2e_raw_timings_ms invalid/len mismatch" % (bi + 1))
                else:
                    desc = describe_samples(eraw)
                    if rid == proto_ids[62]:
                        emed = ex.get("e2e_median_ms")
                        if not is_number(emed) or abs(float(emed) - median(eraw)) > 2e-4:
                            errs.append("b%d e2e_median_ms=%r != median(e2e_raw)=%r" % (bi + 1, emed, median(eraw)))
                        est = ex.get("e2e_statistics")
                        if not isinstance(est, dict):
                            errs.append("b%d e2e_statistics missing" % (bi + 1))
                        else:
                            if est.get("n") != len(eraw) or est.get("raw_available") is not True:
                                errs.append("b%d e2e_statistics n/raw_available mismatch" % (bi + 1))
                            for k in ("median_ms", "mean_ms", "std_ms", "min_ms", "max_ms", "ci95_low_ms", "ci95_high_ms"):
                                if k in est and (not is_number(est[k]) or abs(float(est[k]) - float(desc[k])) > 2e-4):
                                    errs.append("b%d e2e_statistics.%s=%r != recomputed %r" % (bi + 1, k, est[k], desc[k]))
                    else:
                        for rk, dk in (("e2e_median_ms", "median_ms"), ("e2e_min_ms", "min_ms"), ("e2e_max_ms", "max_ms"),
                                       ("e2e_ci95_low_ms", "ci95_low_ms"), ("e2e_ci95_high_ms", "ci95_high_ms")):
                            rv = ex.get(rk)
                            if not is_number(rv) or abs(float(rv) - float(desc[dk])) > 2e-4:
                                errs.append("b%d %s=%r != recomputed %r" % (bi + 1, rk, rv, desc[dk]))
                    supp_gpu["nyxo"][rid]["e2e"].extend(float(x) for x in eraw)
            if rid in startup_gpu:
                for k in ("e2e_raw_timings_ms", "e2e_median_ms"):
                    if k in ex:
                        errs.append("b%d unexpected %s on startup row" % (bi + 1, k))

    # ---- fingerprint determinism across blocks ----------------------------
    fingerprints = {k: {} for k in side_list}
    for kind in side_list:
        for rid in proto_ids:
            entries = fp_blocks[kind][rid]
            if not entries:
                continue
            present = [(b, fp) for b, fp in entries if fp is not None]
            if present and len(present) != len(entries):
                fp_errors[rid].append("%s fingerprint present in only some blocks" % kind)
            if not present:
                continue
            base = present[0][1]
            try:
                if not all(is_number(base[k]) for k in ("numel", "first", "sum", "abs_sum")):
                    raise TypeError("non-numeric fingerprint field")
                if not all(math.isfinite(float(base[k])) for k in ("first", "sum", "abs_sum")):
                    raise ValueError("non-finite fingerprint field")
            except Exception as exc:  # noqa: BLE001
                fp_errors[rid].append("%s malformed fingerprint: %s" % (kind, exc))
                continue
            max_drift = 0.0
            for b, fp in present[1:]:
                if not isinstance(fp, dict) or not all(k in fp for k in ("numel", "first", "sum", "abs_sum")):
                    fp_errors[rid].append("%s b%d malformed fingerprint" % (kind, b))
                    continue
                if fp.get("numel") != base.get("numel"):
                    fp_errors[rid].append("%s fingerprint numel differs: %r vs %r" % (kind, fp.get("numel"), base.get("numel")))
                for k in ("first", "sum", "abs_sum"):
                    try:
                        va, vb = float(base[k]), float(fp[k])
                    except Exception:  # noqa: BLE001
                        fp_errors[rid].append("%s fingerprint %s non-numeric" % (kind, k))
                        continue
                    tol = 1e-9 * max(1.0, abs(va), abs(vb))
                    if not math.isfinite(vb) or abs(va - vb) > tol:
                        fp_errors[rid].append("%s fingerprint %s not deterministic across blocks: %r vs %r" % (kind, k, va, vb))
                    max_drift = max(max_drift, abs(va - vb) if math.isfinite(vb) else float("inf"))
            fingerprints[kind][rid] = base

    # ---- deterministic extras constant across blocks ----------------------
    extras_first = {k: {} for k in side_list}
    for kind in side_list:
        for rid in proto_ids:
            entries = extras_blocks[kind][rid]
            if not entries:
                continue
            val_obj = proto_map[rid].get("validation")
            excluded_cross = set(val_obj.get("excluded_from_cross_check") or []) if isinstance(val_obj, dict) else set()
            filtered = [(b, {k: v for k, v in ex.items()
                             if not is_timing_key(k) and k not in excluded_cross})
                        for b, ex in entries]
            base_keys = set(filtered[0][1].keys())
            for b, ex in filtered[1:]:
                ks = set(ex.keys())
                if ks != base_keys:
                    extra_errors[rid].append("%s b%d deterministic extra keys differ: missing=%s extra=%s" % (
                        kind, b, sorted(base_keys - ks)[:5], sorted(ks - base_keys)[:5]))
            for key in sorted(base_keys):
                vals = [(b, ex[key]) for b, ex in filtered if key in ex]
                first_val = vals[0][1]
                for b, v in vals[1:]:
                    if not same_value(first_val, v):
                        extra_errors[rid].append("%s deterministic extra %s drifts across blocks: %r vs %r (b%d)" % (kind, key, first_val, v, b))
                        break
            extras_first[kind][rid] = entries[0][1]

    # ---- work per iteration consistency + pooled stats --------------------
    work_per_iter = {}
    for rid in proto_ids:
        wv = work_values[rid]
        if not wv:
            sample_errors[rid].append("no positive work_per_iter (rate*per_iter_ms/1000) values")
            work_per_iter[rid] = None
            continue
        works = [w for _, _, w in wv]
        wmax, wmin = max(works), min(works)
        scale = max(1.0, max(abs(wmax), abs(wmin)))
        if wmax - wmin > 1e-4 * scale:
            sample_errors[rid].append("work_per_iter varies across blocks/sides: min=%r max=%r" % (wmin, wmax))
        work_per_iter[rid] = median(works)
    matched_ids = [r for r in proto_ids if ref_kind[r] is not None]
    for rid in matched_ids:
        rk = ref_kind[rid]
        nu = rate_units["nyxo"][rid]
        ru = rate_units[rk][rid]
        if len(nu) != 1 or len(ru) != 1 or nu != ru:
            sample_errors[rid].append("rate_unit mismatch/inconsistent: nyxo=%r reference=%r" % (sorted(nu), sorted(ru)))
        # equal warmup/iters across sides (already validated per block against protocol)
        for bi in range(4):
            nrow, rrow = block_rows["nyxo"][rid][bi], block_rows[rk][rid][bi]
            if nrow.get("warmup") != rrow.get("warmup") or nrow.get("iters") != rrow.get("iters"):
                sample_errors[rid].append("b%d warmup/iters differ across sides" % (bi + 1))

    pooled = {k: {} for k in side_list}
    for kind in side_list:
        for rid, samples in pooled_raw[kind].items():
            if not samples:
                continue
            st = describe_samples(samples)
            st["raw_available"] = True
            st["pooled_across_blocks"] = 4
            med_exact = median(samples)
            if abs(float(st["median_ms"]) - med_exact) > 1e-6:
                sample_errors[rid].append("%s pooled median %r != recomputed %r" % (kind, st["median_ms"], med_exact))
            pooled[kind][rid] = {
                "raw": samples, "statistics": st, "median_exact": med_exact,
                "block_medians": list(block_medians[kind][rid]),
                "fingerprint": fingerprints[kind].get(rid),
                "extras": extras_first[kind].get(rid) or {},
                "work_per_iter": work_per_iter[rid],
                "rate_unit": sorted(rate_units[kind][rid])[0] if rate_units[kind][rid] else None,
            }

    SENT = object()

    # ---- record aggregate per-row raw/fingerprint/extras/supp checks ------
    for rid in proto_ids:
        rcheck(rid, "raw_arithmetic", not sample_errors[rid],
               "all per-block arithmetic, sample counts, rates and pooled medians verified" if not sample_errors[rid] else sample_errors[rid][:8])
        has_fp_side = any(fp_blocks[k][rid] for k in side_list)
        if has_fp_side:
            rcheck(rid, "fingerprint_determinism", not fp_errors[rid],
                   "fingerprint constant across 4 blocks" if not fp_errors[rid] else fp_errors[rid][:6])
        rcheck(rid, "deterministic_extras_across_blocks", not extra_errors[rid],
               "all non-timing extras constant across 4 blocks (protocol-declared excluded_from_cross_check extras exempt)" if not extra_errors[rid] else extra_errors[rid][:6])
        val_obj = proto_map[rid].get("validation")
        if isinstance(val_obj, dict):
            for key in val_obj.get("excluded_from_cross_check") or []:
                obs = {}
                missing_side = []
                for kind in side_list:
                    rows_k = block_rows[kind][rid]
                    if not rows_k:
                        continue
                    vals = [(extract_extras(row) or {}).get(key, SENT) for row in rows_k]
                    if any(v is SENT for v in vals):
                        missing_side.append(kind)
                    else:
                        obs[kind] = vals
                numeric_ok = all(
                    isinstance(vals, list) and vals and all(
                        (is_number(x) and math.isfinite(float(x)) and float(x) >= 0)
                        or (isinstance(x, str) and len(x) > 0)
                        for x in vals)
                    for vals in obs.values())
                ok_ex = not missing_side and bool(obs) and numeric_ok
                detail_ex = {"values_by_block": {k: v for k, v in obs.items()},
                             "missing_side": missing_side,
                             "note": "protocol declares this key excluded_from_cross_check; informational on each side, not compared across implementations"}
                rcheck(rid, "declared_excluded_extra:%s" % key, ok_ex, detail_ex)
        declared_supp = rid in phase_rows or rid == model_load_row or rid in gpu_ids
        if declared_supp or supp_errors[rid]:
            rcheck(rid, "supplementary_timing_extras", not supp_errors[rid],
                   "declared supplementary timing extras well-formed and internally consistent" if not supp_errors[rid] else supp_errors[rid][:8])
        if rid in gpu_ids:
            rcheck(rid, "gpu_execution_verification", not gpu_errors[rid],
                   "OpenCL GPU execution/result verification flags and bounds passed on all 4 blocks" if not gpu_errors[rid] else gpu_errors[rid][:8])

    def side_ex(rid, side):
        if side == "nx":
            return extras_first["nyxo"].get(rid) or {}
        rk = ref_kind[rid]
        return extras_first[rk].get(rid) or {} if rk else {}

    def compare_fp(rid, rel, abs_floor, kind="fingerprint"):
        rk = ref_kind[rid]
        nx_fp = fingerprints["nyxo"].get(rid)
        py_fp = fingerprints[rk].get(rid) if rk else None
        ok = isinstance(nx_fp, dict) and isinstance(py_fp, dict)
        detail = {}
        if not ok:
            rcheck(rid, kind, False, "fingerprint missing on one/both sides: nyxo=%r ref=%r" % (nx_fp is not None, py_fp is not None))
            return False
        if nx_fp.get("numel") != py_fp.get("numel"):
            ok = False
            detail["numel"] = {"nyxo": nx_fp.get("numel"), "reference": py_fp.get("numel")}
        for key in ("first", "sum", "abs_sum"):
            try:
                a, b = float(nx_fp[key]), float(py_fp[key])
            except Exception:  # noqa: BLE001
                ok = False
                detail[key] = {"nyxo": nx_fp.get(key), "reference": py_fp.get(key), "error": "non-numeric"}
                continue
            tol = float(rel) * max(1.0, abs(a), abs(b)) + float(abs_floor)
            d = b - a
            detail[key] = {"nyxo": a, "reference": b, "diff": d, "tolerance": tol}
            if not (math.isfinite(a) and math.isfinite(b) and abs(d) <= tol):
                ok = False
        rcheck(rid, kind, ok, detail)
        return ok

    def tol_fp(rid, rel, abs_floor):
        return compare_fp(rid, rel, abs_floor, "fingerprint_tolerance")

    EXPECTED = {
        proto_ids[16]: {"gradcheck_checked_elements": 192, "gradcheck_total_elements": 192,
                        "gradcheck_failed_elements": 0, "gradcheck_eps": 1e-6,
                        "gradcheck_atol": 1e-5, "gradcheck_rtol": 1e-4},
        proto_ids[17]: {"gradcheck_checked_elements": 8, "gradcheck_total_elements": 1296,
                        "gradcheck_failed_elements": 0, "gradcheck_eps": 1e-6,
                        "gradcheck_atol": 1e-5, "gradcheck_rtol": 1e-4,
                        "gradcheck_max_elements_per_input": 2},
        proto_ids[18]: {"lora_modules": 12, "lora_parameters": 26624, "lora_rank": 8},
        proto_ids[19]: {"micro_batches": 4, "optimizer_steps": 2},
        proto_ids[20]: {"dropout_sites": 4, "optimizer_steps": 3, "setup_optimizer_steps": 3},
        proto_ids[34]: {"engine_quantization": "int8_per_channel_sym", "tokens_per_iter": 32,
                        "linear_parameters": 229376, "parameters": 295552,
                        "weight_bytes": 762368, "f32_weight_bytes": 1444352,
                        "weight_compression_ratio": 1.89456, "self_check_max_abs_diff_bound": 0.05},
        proto_ids[35]: {"engine_quantization": "int4_group32_sym", "tokens_per_iter": 32,
                        "linear_parameters": 229376, "parameters": 295552,
                        "weight_bytes": 670208, "f32_weight_bytes": 1444352,
                        "weight_compression_ratio": 2.15508, "self_check_max_abs_diff_bound": 0.5},
        proto_ids[36]: {"bytes_per_iter": 240000},
        proto_ids[40]: {"indexed_chunks": 480},
        proto_ids[42]: {"result": 42.0},
        proto_ids[43]: {"threads": 8, "calls_per_iter": 8000},
        proto_ids[44]: {"text_bytes": 315, "stream_events_per_run": 27, "output_verified": True},
        proto_ids[45]: {"tool_steps": 9},
        proto_ids[46]: {"vectors": 2048, "dim": 128, "m": 16, "ef_construction": 200,
                        "ef_search": 64, "ann_queries": 32},
        proto_ids[47]: {"vectors": 2048, "matching_vectors": 256, "ann_queries": 32, "m": 16, "ef_search": 64},
        proto_ids[48]: {"queries_per_iter": 32, "vectors": 2048},
        proto_ids[49]: {"vectors": 128, "dim": 128},
        proto_ids[50]: {"live_vectors": 2064, "live_vectors_after": 2064, "nodes_after": 3088,
                        "tombstones_after": 1024, "mutations_per_iter": 48},
        proto_ids[51]: {"input_bytes": 21946, "chunk_bytes": 97, "deltas_per_iter": 128,
                        "events_per_iter": 130, "output_bytes": 786},
        proto_ids[52]: {"calls": 8, "calls_per_iter": 8, "sleep_ms_per_call": 2, "workers": 1},
        proto_ids[53]: {"calls": 8, "calls_per_iter": 8, "sleep_ms_per_call": 2, "workers": 4},
    }

    def check_expected(rid):
        exp = EXPECTED.get(rid)
        if not exp:
            return
        sides = [("nyxo", extras_first["nyxo"].get(rid) or {})]
        rk = ref_kind[rid]
        if rk:
            sides.append(("reference", extras_first[rk].get(rid) or {}))
        for key, want in exp.items():
            failures = []
            for label, ex in sides:
                got = ex.get(key, SENT)
                if got is SENT or not same_value(got, want):
                    failures.append("%s=%r" % (label, None if got is SENT else got))
            rcheck(rid, "expected:%s" % key, not failures,
                   "expected %r; got %s" % (want, "; ".join(failures) if failures else "match"))

    def check_finite_difference(rid):
        sides = [("nyxo", side_ex(rid, "nx")), ("reference", side_ex(rid, "ref"))]
        ok = True
        details = []
        for label, ex in sides:
            for key, want in (("gradcheck_eps", 1e-6), ("gradcheck_atol", 1e-5), ("gradcheck_rtol", 1e-4)):
                if not is_number(ex.get(key)) or float(ex.get(key)) != want:
                    ok = False
                    details.append("%s %s=%r" % (label, key, ex.get(key)))
            if ex.get("gradcheck_failed_elements") != 0 or not isinstance(ex.get("gradcheck_failed_elements"), int):
                ok = False
                details.append("%s failed=%r" % (label, ex.get("gradcheck_failed_elements")))
            if not finite_nonneg(ex.get("gradcheck_max_abs_error")) or float(ex.get("gradcheck_max_abs_error")) > 1e-5:
                ok = False
                details.append("%s max_abs_error=%r" % (label, ex.get("gradcheck_max_abs_error")))
            if not finite_nonneg(ex.get("gradcheck_max_rel_error")):
                ok = False
                details.append("%s max_rel_error=%r" % (label, ex.get("gradcheck_max_rel_error")))
            if ex.get("self_verified") is not True:
                ok = False
                details.append("%s self_verified=%r" % (label, ex.get("self_verified")))
        rcheck(rid, "finite_difference_criteria", ok,
               "both sides satisfy eps=1e-6 atol=1e-5 rtol=1e-4 failed=0 max_abs_error<=1e-5 self_verified=true" if ok else details)

    def all_numbers_finite(obj):
        if isinstance(obj, bool) or obj is None or isinstance(obj, str):
            return True
        if isinstance(obj, (int, float)):
            return math.isfinite(float(obj))
        if isinstance(obj, dict):
            return all(all_numbers_finite(v) for v in obj.values())
        if isinstance(obj, list):
            return all(all_numbers_finite(v) for v in obj)
        return True

    def apply_self_check(rid):
        sc = proto_map[rid].get("self_check")
        if not sc:
            return
        metric = sc.get("metric")
        bound = float(sc.get("bound"))
        ok = True
        details = []
        sides = [("nyxo", side_ex(rid, "nx"))]
        rk = ref_kind[rid]
        if rk:
            sides.append(("reference", side_ex(rid, "ref")))
        for label, ex in sides:
            val = ex.get(metric, SENT)
            if val is SENT or not finite_nonneg(val) or float(val) > bound + 1e-15:
                ok = False
                details.append("%s %s=%r bound=%r" % (label, metric, None if val is SENT else val, bound))
            if sc.get("require_self_verified", True) and ex.get("self_verified") is not True:
                ok = False
                details.append("%s self_verified=%r" % (label, ex.get("self_verified")))
            for k, v in ex.items():
                if "self_check_bound" in k:
                    if not is_number(v) or abs(float(v) - bound) > 1e-12 * max(1.0, bound):
                        ok = False
                        details.append("%s %s=%r expected bound %r" % (label, k, v, bound))
        rcheck(rid, "self_check:%s" % metric, ok,
               "both sides in [0, %.6g] with self_verified=true" % bound if ok else details)
        if rid in (proto_ids[16], proto_ids[17]):
            check_finite_difference(rid)

    def apply_validation(rid):
        v = proto_map[rid].get("validation")
        if not isinstance(v, dict):
            return
        nx_ex, py_ex = side_ex(rid, "nx"), side_ex(rid, "ref")
        # Rows without a reference (GPU) are handled by GPU checks only.
        if ref_kind[rid] is None:
            return
        for key in v.get("deterministic_equal", []) or []:
            a, b = nx_ex.get(key, SENT), py_ex.get(key, SENT)
            ok = a is not SENT and b is not SENT and same_value(a, b)
            rcheck(rid, "deterministic_equal:%s" % key, ok,
                   "nyxo=%r reference=%r" % (None if a is SENT else a, None if b is SENT else b))
        for key, tol in (v.get("numeric_equal") or {}).items():
            tol = float(tol)
            a, b = nx_ex.get(key, SENT), py_ex.get(key, SENT)
            ok = (a is not SENT and b is not SENT and is_number(a) and is_number(b)
                  and math.isfinite(float(a)) and math.isfinite(float(b))
                  and abs(float(a) - float(b)) <= tol + 1e-12 * max(1.0, abs(float(a)), abs(float(b))))
            rcheck(rid, "numeric_equal:%s" % key, ok,
                   "nyxo=%r reference=%r |diff|<=%g" % (None if a is SENT else a, None if b is SENT else b, tol))
        for key, bound in (v.get("numeric_le") or {}).items():
            bound = float(bound)
            failures = []
            for label, ex in (("nyxo", nx_ex), ("reference", py_ex)):
                val = ex.get(key, SENT)
                if val is SENT or not finite_nonneg(val) or float(val) > bound + 1e-15:
                    failures.append("%s=%r" % (label, None if val is SENT else val))
            rcheck(rid, "numeric_le:%s" % key, not failures,
                   "both sides in [0, %g]%s" % (bound, "" if not failures else "; " + ", ".join(failures)))
        for key in v.get("flags_true", []) or []:
            ok = nx_ex.get(key) is True and py_ex.get(key) is True
            rcheck(rid, "flags_true:%s" % key, ok,
                   "nyxo=%r reference=%r" % (nx_ex.get(key), py_ex.get(key)))
        for key in v.get("python_only_flags_true", []) or []:
            ok = py_ex.get(key) is True
            rcheck(rid, "python_only_flags_true:%s" % key, ok, "reference=%r" % py_ex.get(key))
        for key in v.get("informational_numeric_finite_nonnegative", []) or []:
            failures = []
            for label, ex in (("nyxo", nx_ex), ("reference", py_ex)):
                val = ex.get(key, SENT)
                if val is SENT or not finite_nonneg(val):
                    failures.append("%s=%r" % (label, None if val is SENT else val))
            rcheck(rid, "informational_numeric:%s" % key, not failures,
                   "finite non-negative on both sides" if not failures else ", ".join(failures))
        for spec in v.get("special", []) or []:
            if spec == "loss_decreased_and_last_lt_first":
                failures = []
                for label, ex in (("nyxo", nx_ex), ("reference", py_ex)):
                    first, last = ex.get("loss_first_measured"), ex.get("loss_last_measured")
                    if ex.get("loss_decreased") is not True or not is_number(first) or not is_number(last):
                        failures.append("%s fields invalid" % label)
                    elif not (math.isfinite(float(first)) and math.isfinite(float(last)) and float(last) < float(first)):
                        failures.append("%s last %r !< first %r" % (label, last, first))
                rcheck(rid, "special:" + spec, not failures,
                       "loss strictly decreased on both sides" if not failures else "; ".join(failures))
            elif spec == "loss_value_constant_across_blocks":
                failures = []
                rk = ref_kind[rid]
                for label, kind in (("nyxo", "nyxo"), ("reference", rk)):
                    vals = [(extract_extras(row).get("loss_value", SENT)) for row in block_rows[kind][rid]]
                    if any(v is SENT or not is_number(v) or not math.isfinite(float(v)) for v in vals):
                        failures.append("%s loss_value missing/invalid" % label)
                    elif max(float(v) for v in vals) - min(float(v) for v in vals) > 1e-4:
                        failures.append("%s loss_value range %r" % (label, vals))
                rcheck(rid, "special:" + spec, not failures,
                       "loss_value constant across all 4 blocks on both sides (range <= 1e-4)" if not failures else "; ".join(failures))
            elif spec == "nyxo_completed_finite":
                rows_ok = True
                for row in block_rows["nyxo"][rid]:
                    if not all_numbers_finite(row):
                        rows_ok = False
                ok = rows_ok and not sample_errors[rid]
                rcheck(rid, "special:" + spec, ok,
                       "NYXO completed all declared reps and every numeric value in all blocks is finite" if ok else "non-finite value or incomplete reps")
            elif spec == "context_budget_valid":
                failures = []
                for label, ex in (("nyxo", nx_ex), ("reference", py_ex)):
                    cc, src = ex.get("context_chars"), ex.get("sources")
                    if not is_number(cc) or not is_number(src) or not (0 < float(cc) <= 900) or float(src) < 1:
                        failures.append("%s context_chars=%r sources=%r" % (label, cc, src))
                rcheck(rid, "special:" + spec, not failures,
                       "0 < context_chars <= 900 and sources >= 1 on both sides" if not failures else "; ".join(failures))
            else:
                rcheck(rid, "special:" + str(spec), False, "unsupported special validation token")
        if "fingerprint" in v:
            fr = v["fingerprint"]
            compare_fp(rid, fr.get("rel", 2e-4), fr.get("abs_floor", 1e-5), "validation_fingerprint")
        apply_self_check(rid)

    # === PART 6B ===
    # ---- all numeric values finite in every raw row ------------------------
    for rid in proto_ids:
        sides_chk = [("nyxo", r) for r in block_rows["nyxo"][rid]]
        rk0 = ref_kind.get(rid)
        if rk0:
            sides_chk += [("reference", r) for r in block_rows[rk0][rid]]
        bad_finite = [label for label, row in sides_chk if not all_numbers_finite(row)]
        rcheck(rid, "all_numeric_values_finite", not bad_finite,
               "every numeric value in all 4 blocks is finite on all sides" if not bad_finite
               else "non-finite numbers on: %s" % bad_finite)

    # ---- row-specific correctness dispatch --------------------------------
    LEGACY_EXPLICIT = {
        "top_score", "top_id", "top_index", "bytes", "roundtrip_ok", "equality_verified",
        "bytes_per_iter", "result", "audit_entries", "generated_token_ids", "finish_reason",
        "csv_bytes", "csv_fnv1a", "rows", "cols", "out_rows", "out_cols", "column_types",
        "head_ids", "tail_ids",
    }
    DATA_FIELDS = ("csv_bytes", "csv_fnv1a", "rows", "cols", "out_rows", "out_cols",
                   "column_types", "head_ids", "tail_ids")
    for rid in proto_ids:
        proto = proto_map[rid]
        rk = ref_kind.get(rid)
        if rid in gpu_set:
            check_expected(rid)
            continue
        tol = proto.get("tolerance") or {}
        kind = tol.get("kind")
        nx_ex = extras_first["nyxo"].get(rid) or {}
        py_ex = (extras_first[rk].get(rid) or {}) if rk else {}
        v = proto.get("validation")

        # Fingerprint rows without a validation object (legacy rows 0-11, 21-33,
        # 36-39, 66-74): enforce the per-row protocol tolerance here.
        if not isinstance(v, dict) and kind in ("numeric_fingerprint", "numeric_fingerprint_vs_reference"):
            rel = float(tol.get("rel", 2e-4))
            absf = float(tol.get("abs_floor", 1e-5))
            compare_fp(rid, rel, absf, "fingerprint_tolerance")

        if isinstance(v, dict):
            apply_validation(rid)
            # Every non-timing extra present in the new-row data must be
            # declared in the protocol validation object (or self-check /
            # explicit expectation) so nothing deterministic escapes review.
            allowed = set()
            allowed |= set(v.get("deterministic_equal") or [])
            allowed |= set((v.get("numeric_equal") or {}).keys())
            allowed |= set((v.get("numeric_le") or {}).keys())
            allowed |= set(v.get("flags_true") or [])
            allowed |= set(v.get("python_only_flags_true") or [])
            allowed |= set(v.get("python_only_allowed") or [])
            allowed |= set(v.get("derived_timing_only") or [])
            allowed |= set(v.get("informational_numeric_finite_nonnegative") or [])
            allowed |= set(v.get("excluded_from_cross_check") or [])
            allowed |= set((v.get("disclosed_differences") or {}).keys())
            sc = proto.get("self_check")
            if isinstance(sc, dict) and sc.get("metric"):
                allowed.add(sc["metric"])
            allowed |= set(EXPECTED.get(rid, {}).keys())
            if rid in (proto_ids[46], proto_ids[47]):
                allowed.add("top_id")
            present = {k for k in (set(nx_ex) | set(py_ex))
                       if k not in BASE_KEYS and k not in ("shape", "dtype", "name", "id", "category")
                       and not is_timing_key(k)}
            unaccounted = sorted(present - allowed)
            rcheck(rid, "extras_accounted_for", not unaccounted,
                   "all non-timing extras are declared/validated (%d keys)" % len(present) if not unaccounted
                   else "undeclared non-timing extras: %s" % unaccounted)

        if rid == proto_ids[36]:
            rcheck(rid, "roundtrip_ok",
                   nx_ex.get("roundtrip_ok") is True and py_ex.get("roundtrip_ok") is True,
                   "nyxo=%r reference=%r" % (nx_ex.get("roundtrip_ok"), py_ex.get("roundtrip_ok")))
            a, b = nx_ex.get("bytes_per_iter"), py_ex.get("bytes_per_iter")
            rcheck(rid, "bytes_per_iter_equal", is_number(a) and is_number(b) and a == b,
                   "nyxo=%r reference=%r" % (a, b))
        elif rid == proto_ids[37]:
            a, b = nx_ex.get("bytes"), py_ex.get("bytes")
            rcheck(rid, "serialized_bytes_equal", is_number(a) and is_number(b) and a == b,
                   "nyxo=%r reference=%r" % (a, b))
            rcheck(rid, "equality_verified",
                   nx_ex.get("equality_verified") is True and py_ex.get("equality_verified") is True,
                   "nyxo=%r reference=%r" % (nx_ex.get("equality_verified"), py_ex.get("equality_verified")))
        elif rid in (proto_ids[38], proto_ids[39]):
            py_idx = py_ex.get("top_index")
            py_id = ("doc-%05d" % py_idx) if isinstance(py_idx, int) and not isinstance(py_idx, bool) else None
            nx_id = nx_ex.get("top_id")
            rcheck(rid, "top_id_matches", nx_id is not None and py_id == nx_id,
                   "nyxo=%r reference=%r (top_index=%r)" % (nx_id, py_id, py_idx))
            ns, ps = nx_ex.get("top_score"), py_ex.get("top_score")
            if ns is not None and ps is not None:
                rcheck(rid, "top_score_matches",
                       is_number(ns) and is_number(ps) and abs(float(ns) - float(ps)) <= 1e-5,
                       "nyxo=%r reference=%r |diff|<=1e-5" % (ns, ps))
            else:
                # Legacy Protocol 2.5 rule: top_score is compared only when both
                # sides emit it. The filtered NYXO row reports top_id only; the
                # Python reference score must still be finite and on [0, 1].
                ok_ts = (ns is None and rid == proto_ids[39] and is_number(ps)
                         and 0.0 <= float(ps) <= 1.0)
                rcheck(rid, "top_score_informational_reference_only", ok_ts,
                       "nyxo=%r reference=%r (legacy rule: compare score only when both present; filtered NYXO emits top_id only)" % (ns, ps))
        elif rid in (proto_ids[30], proto_ids[33]):
            nx_ids, py_ids = nx_ex.get("generated_token_ids"), py_ex.get("generated_token_ids")
            ids_ok = (
                isinstance(nx_ids, list) and isinstance(py_ids, list)
                and len(nx_ids) == 24 and len(py_ids) == 24 and nx_ids == py_ids
                and all(isinstance(x, int) and not isinstance(x, bool) for x in nx_ids)
            )
            detail = {"equal": ids_ok, "nyxo_len": len(nx_ids) if isinstance(nx_ids, list) else None,
                      "reference_len": len(py_ids) if isinstance(py_ids, list) else None}
            if isinstance(nx_ids, list) and isinstance(py_ids, list) and nx_ids != py_ids:
                detail["first_difference"] = next(
                    ({"index": i, "nyxo": a, "reference": b}
                     for i, (a, b) in enumerate(zip(nx_ids, py_ids)) if a != b), None)
            rcheck(rid, "generated_token_ids_exact_24", ids_ok, detail)
            nf, pf = nx_ex.get("finish_reason"), py_ex.get("finish_reason")
            rcheck(rid, "finish_reason_equal", nf is not None and nf == pf,
                   "nyxo=%r reference=%r" % (nf, pf))
            rcheck(rid, "no_fingerprint_emitted",
                   fingerprints["nyxo"].get(rid) is None and fingerprints[rk].get(rid) is None,
                   "protocol row is exact_token_ids with no logits fingerprint")
        elif rid in range(70, 75):
            required = ("rows", "cols", "out_rows", "out_cols", "column_types")
            missing = [k for k in required if nx_ex.get(k) is None or py_ex.get(k) is None]
            rcheck(rid, "data_shape_fields_present", not missing,
                   "missing on at least one side: %s" % (missing or "none"))
            for key in DATA_FIELDS:
                if key in nx_ex or key in py_ex:
                    av, pv = nx_ex.get(key), py_ex.get(key)
                    rcheck(rid, "data_field:" + key, (key in nx_ex) and (key in py_ex) and av == pv,
                           "nyxo=%r reference=%r" % (av, pv))

        if rid == proto_ids[40]:
            a, b = nx_ex.get("top_doc"), py_ex.get("top_doc")
            rcheck(rid, "top_doc_nonempty_equal", isinstance(a, str) and a != "" and a == b,
                   "nyxo=%r reference=%r" % (a, b))
        if rid in (proto_ids[46], proto_ids[47]):
            a, b = nx_ex.get("top_id"), py_ex.get("top_id")
            rcheck(rid, "ann_top_id_matches_exact",
                   isinstance(a, str) and a != "" and a == b,
                   "nyxo=%r reference=%r" % (a, b))
        check_expected(rid)

    # ---- legacy rows: all shared deterministic extras must agree ----------
    for rid in matched_ids:
        if isinstance(proto_map[rid].get("validation"), dict):
            continue
        rk = ref_kind[rid]
        nx_ex = extras_first["nyxo"].get(rid) or {}
        py_ex = extras_first[rk].get(rid) or {}
        diffs = []
        for key in sorted(set(nx_ex) & set(py_ex)):
            if key in BASE_KEYS or key in LEGACY_EXPLICIT or is_timing_key(key):
                continue
            if not same_value(nx_ex[key], py_ex[key]):
                diffs.append({"key": key, "nyxo": nx_ex[key], "reference": py_ex[key]})
        rcheck(rid, "shared_deterministic_extras_equal", not diffs,
               "all shared non-timing extras equal on both sides" if not diffs else diffs[:8])

    # === PART 7 ===
    # ---- pooled comparison, bootstrap ratio CIs, strict classification ----
    BOOTSTRAP_N = 2000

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

    def pooled_aux_stats(samples):
        if not samples:
            return None
        st = describe_samples(samples)
        st["raw_available"] = True
        return {"n": len(samples), "raw_ms": list(samples), "statistics": st,
                "median_ms": median(samples)}

    def build_training_phase(rid):
        out = {}
        for kind, label in (("nyxo", "nyxo"), ("python_m3", "reference")):
            d = supp_phase[kind][rid]
            obj = {}
            for prefix, plabel in (("phase_forward_loss", "forward_loss"),
                                   ("phase_backward", "backward"),
                                   ("phase_optimizer", "optimizer")):
                if prefix in d and d[prefix]:
                    obj[plabel] = pooled_aux_stats(d[prefix])
            out[label] = obj
        return out

    def build_model_load():
        out = {}
        for kind, label in (("nyxo", "nyxo"), ("python", "reference")):
            cold = supp_model_load[kind][model_load_row]["cold"]
            warm = supp_model_load[kind][model_load_row]["warm"]
            out[label] = {"cold": pooled_aux_stats(cold), "warm": pooled_aux_stats(warm)}
        return out

    def build_gpu_supp(rid):
        d = supp_gpu["nyxo"][rid]
        out = {}
        if d["e2e"]:
            out["e2e"] = pooled_aux_stats(d["e2e"])
        if d["pbuild"]:
            out["program_build"] = pooled_aux_stats(d["pbuild"])
        if d["last_stage"]:
            out["last_stage_kernel_event"] = pooled_aux_stats(d["last_stage"])
        return out

    ALLOWED_CLASSES = ["NYXO WIN", "NYXO LOSS", "STATISTICAL TIE", "NYXO-ONLY", "INVALID", "NOT YET TESTED"]
    results = []
    for idx, rid in enumerate(proto_ids):
        proto = proto_map[rid]
        rk = ref_kind[rid]
        is_gpu = rid in gpu_set
        checks = row_checks[rid]
        nx_has = rid in pooled["nyxo"] and len(pooled["nyxo"][rid]["raw"]) > 0
        ref_has = bool(rk and rid in pooled[rk] and len(pooled[rk][rid]["raw"]) > 0)
        raw0 = block_rows["nyxo"][rid][0]
        entry = {
            "index": idx,
            "id": rid,
            "name": rid,
            "benchmark_id": rid,
            "domain": proto.get("domain"),
            "category": proto.get("category") or raw0.get("category"),
            "matched": bool(rk is not None),
            "reference_available": bool(rk is not None),
            "nyxo_only": bool(is_gpu),
            "reference_suite": proto.get("reference_suite"),
            "reference_source": proto.get("reference_source"),
            "reference_attribution": proto.get("reference_attribution"),
            "shape": raw0.get("shape"),
            "dtype": proto.get("dtype") or raw0.get("dtype"),
            "precision": proto.get("precision"),
            "batch": proto.get("batch"),
            "workload": proto.get("workload"),
            "T_NYXO_ms": None, "nyxo_ms": None, "T_ref_ms": None, "reference_ms": None,
            "R_t": None, "S": None, "P_NYXO": None, "P_ref": None, "rate_unit": None,
            "R_throughput": None, "throughput_inverse_consistent": None,
            "nyxo_faster": None, "close_comparison": None,
            "nyxo_statistics": pooled["nyxo"].get(rid, {}).get("statistics"),
            "reference_statistics": pooled[rk][rid]["statistics"] if ref_has else None,
            "nyxo_block_medians_ms": [round(x, 6) for x in pooled["nyxo"].get(rid, {}).get("block_medians", [])],
            "reference_block_medians_ms": ([round(x, 6) for x in pooled[rk][rid]["block_medians"]] if ref_has else []),
            "nyxo_raw_count": len(pooled["nyxo"].get(rid, {}).get("raw", [])),
            "reference_raw_count": len(pooled[rk][rid]["raw"]) if ref_has else 0,
            "nyxo_fingerprint": pooled["nyxo"].get(rid, {}).get("fingerprint"),
            "reference_fingerprint": pooled[rk][rid]["fingerprint"] if ref_has else None,
            "bootstrap_S": None,
            "mann_whitney": None,
            "welch": None,
            "classification": "NOT YET TESTED",
            "verdict": "not_yet_tested",
            "verified": False,
            "checks": checks,
            "failure_reasons": [],
        }
        if is_gpu:
            if not nx_has:
                ok = False
                classification = "NOT YET TESTED"
                verdict = "not_yet_tested"
            else:
                ok = all(c["passed"] for c in checks)
                classification = "NYXO-ONLY" if ok else "INVALID"
                verdict = "nyxo_only_no_external_gpu_reference" if ok else "validation_failed"
                nx_data = pooled["nyxo"][rid]
                T_n = nx_data["median_exact"]
                work = work_per_iter[rid]
                entry.update({
                    "T_NYXO_ms": round(T_n, 6),
                    "nyxo_ms": round(T_n, 6),
                    "P_NYXO": round(work * 1000.0 / T_n, 6) if work else None,
                    "rate_unit": nx_data["rate_unit"],
                    "nyxo_faster": None,
                    "close_comparison": False,
                })
            entry["classification"] = classification
            entry["verdict"] = verdict
            entry["verified"] = ok
            entry["failure_reasons"] = [c for c in checks if not c["passed"]]
            entry["gpu_supplementary_timing"] = build_gpu_supp(rid)
        else:
            if not nx_has and not ref_has:
                ok = False
                classification = "NOT YET TESTED"
                verdict = "not_yet_tested"
                entry["classification"] = classification
                entry["verdict"] = verdict
                entry["verified"] = False
            elif not nx_has or not ref_has:
                rcheck(rid, "nyxo_and_reference_data_present", False,
                       "nyxo_rows=%d reference_rows=%d" % (entry["nyxo_raw_count"], entry["reference_raw_count"]))
                ok = False
                classification = "INVALID"
                verdict = "validation_failed"
                entry["classification"] = classification
                entry["verdict"] = verdict
                entry["verified"] = False
                entry["failure_reasons"] = [c for c in checks if not c["passed"]]
            else:
                nx_data = pooled["nyxo"][rid]
                rf_data = pooled[rk][rid]
                T_n = nx_data["median_exact"]
                T_r = rf_data["median_exact"]
                R_t = T_n / T_r
                S = T_r / T_n
                work = work_per_iter[rid]
                P_n = work * 1000.0 / T_n
                P_r = work * 1000.0 / T_r
                R_thr = P_n / P_r
                cons = abs(R_thr - 1.0 / R_t) <= 1e-3 * max(1.0, R_thr)
                rcheck(rid, "throughput_ratio_consistency", cons,
                       "R_throughput=%.9f, 1/R_t=%.9f, relative diff=%.3e (limit 1e-3)"
                       % (R_thr, 1.0 / R_t, abs(R_thr - 1.0 / R_t) / max(1.0, abs(R_thr))))
                mw = mann_whitney(nx_data["raw"], rf_data["raw"])
                wt = welch_test(nx_data["raw"], rf_data["raw"])
                boot = bootstrap_s(nx_data["raw"], rf_data["raw"], rid)
                close = 0.95 <= S <= 1.05
                if close:
                    rcheck(rid, "close_comparison_min_101_pooled_reps",
                           len(nx_data["raw"]) >= 101 and len(rf_data["raw"]) >= 101,
                           "pooled nyxo=%d reference=%d (need >=101 each)"
                           % (len(nx_data["raw"]), len(rf_data["raw"])))
                ok = all(c["passed"] for c in checks)
                if not ok:
                    classification = "INVALID"
                    verdict = "validation_failed"
                elif mw is not None and S > 1.0 and boot["ci95_low_S_exact"] > 1.0 and mw["p_value"] < 0.01:
                    classification = "NYXO WIN"
                    verdict = "NYXO_faster_statistically_significant"
                elif mw is not None and S < 1.0 and boot["ci95_high_S_exact"] < 1.0 and mw["p_value"] < 0.01:
                    classification = "NYXO LOSS"
                    verdict = "reference_faster_statistically_significant"
                else:
                    classification = "STATISTICAL TIE"
                    verdict = "statistically_indistinguishable_or_inconclusive"
                entry.update({
                    "T_NYXO_ms": round(T_n, 6), "nyxo_ms": round(T_n, 6),
                    "T_ref_ms": round(T_r, 6), "reference_ms": round(T_r, 6),
                    "R_t": round(R_t, 6), "S": round(S, 6), "S_exact": S,
                    "P_NYXO": round(P_n, 6), "P_ref": round(P_r, 6),
                    "rate_unit": nx_data["rate_unit"],
                    "R_throughput": round(R_thr, 6),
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
        if rid in phase_rows:
            entry["training_phase_breakdown"] = build_training_phase(rid)
        if rid == model_load_row:
            entry["model_load"] = build_model_load()
        # compact selected extras for quick inspection (full extras in manifest)
        entry["nyxo_extra"] = {k: v for k, v in (extras_first["nyxo"].get(rid) or {}).items()
                               if k in ("bytes", "bytes_per_iter", "top_id", "top_score", "generated_token_ids",
                                        "finish_reason", "prompt_tokens", "parameters", "engine_quantization",
                                        "weight_bytes", "weight_compression_ratio", "self_verified",
                                        "max_abs_diff_vs_f32_engine", "gradcheck_max_abs_error",
                                        "ann_recall_at_10", "ann_filtered_recall_at_10",
                                        "tool_batch_mismatches", "sse_decode_mismatches")}
        entry["reference_extra"] = ({k: v for k, v in (extras_first[rk].get(rid) or {}).items()
                                     if k in ("bytes", "bytes_per_iter", "top_id", "top_index", "top_score",
                                              "generated_token_ids", "finish_reason", "prompt_tokens", "parameters",
                                              "engine_quantization", "weight_bytes", "weight_compression_ratio",
                                              "self_verified", "max_abs_diff_vs_f32_engine",
                                              "gradcheck_max_abs_error", "ann_recall_at_10",
                                              "ann_filtered_recall_at_10", "tool_batch_mismatches",
                                              "sse_decode_mismatches")} if rk else {})
        results.append(entry)

    def count_classes(rows_subset):
        c = {k: 0 for k in ALLOWED_CLASSES}
        for r in rows_subset:
            c[r["classification"]] += 1
        return c

    def group_summary(rows_subset, key_fn):
        groups = {}
        for r in rows_subset:
            k = key_fn(r)
            if k is None:
                continue
            g = groups.setdefault(k, {"counts": {c: 0 for c in ALLOWED_CLASSES}, "S_values": [], "S_rows": []})
            g["counts"][r["classification"]] += 1
            if r["matched"] and r["verified"] and r.get("S_exact") is not None:
                g["S_values"].append(r["S_exact"])
                g["S_rows"].append(r["id"])
        out = {}
        for k in sorted(groups):
            g = groups[k]
            gm = geomean(g["S_values"]) if g["S_values"] else None
            out[k] = {
                "counts": g["counts"],
                "geomean_S_matched_verified": round(gm, 6) if gm is not None else None,
                "geomean_S_n_matched": len(g["S_values"]),
                "matched_rows": g["S_rows"],
            }
        return out

    by_id = {r["id"]: r for r in results}
    old_results = [by_id[r] for r in old_ids]
    new_results = [by_id[r] for r in new_ids]
    gpu_results = [by_id[r] for r in gpu_ids]
    matched_results = old_results + new_results
    summary = {
        "total_rows": len(results),
        "old_matched_rows": len(old_results),
        "new_matched_rows": len(new_results),
        "gpu_nyxo_only_rows": len(gpu_results),
        "overall": count_classes(results),
        "matched_63": count_classes(matched_results),
        "old_38": count_classes(old_results),
        "new_25": count_classes(new_results),
        "gpu_12": count_classes(gpu_results),
        "by_domain": group_summary(results, lambda r: r["domain"]),
        "by_category": group_summary(results, lambda r: r["category"]),
    }
    # strict-classification and count cross-check
    counts_ok = True
    count_details = []
    for r in results:
        cls = r["classification"]
        if cls not in ALLOWED_CLASSES:
            counts_ok = False; count_details.append("%s bad class %r" % (r["id"], cls)); continue
        if r["matched"] and r["verified"]:
            mw_p = r["mann_whitney"]["p_value"] if r["mann_whitney"] else None
            boot = r["bootstrap_S"] or {}
            lo, hi = boot.get("ci95_low_S_exact"), boot.get("ci95_high_S_exact")
            S = r["S_exact"]
            if cls == "NYXO WIN":
                if not (S > 1.0 and lo is not None and lo > 1.0 and mw_p is not None and mw_p < 0.01):
                    counts_ok = False; count_details.append("%s WIN criteria not met" % r["id"])
            elif cls == "NYXO LOSS":
                if not (S < 1.0 and hi is not None and hi < 1.0 and mw_p is not None and mw_p < 0.01):
                    counts_ok = False; count_details.append("%s LOSS criteria not met" % r["id"])
            elif cls == "STATISTICAL TIE":
                if (S > 1.0 and lo is not None and lo > 1.0 and mw_p is not None and mw_p < 0.01) or \
                   (S < 1.0 and hi is not None and hi < 1.0 and mw_p is not None and mw_p < 0.01):
                    counts_ok = False; count_details.append("%s TIE but significant criteria met" % r["id"])
        elif r["matched"] and not r["verified"]:
            if cls != "INVALID":
                counts_ok = False; count_details.append("%s unverified but class %r" % (r["id"], cls))
        elif r["nyxo_only"]:
            if r["verified"] and cls != "NYXO-ONLY":
                counts_ok = False; count_details.append("%s gpu verified but class %r" % (r["id"], cls))
    def sum_counts(c):
        return (c["NYXO WIN"] + c["NYXO LOSS"] + c["STATISTICAL TIE"] + c["NYXO-ONLY"]
                + c["INVALID"] + c["NOT YET TESTED"])
    if sum_counts(summary["overall"]) != 75 or sum_counts(summary["matched_63"]) != 63 or \
       sum_counts(summary["gpu_12"]) != 12 or sum_counts(summary["old_38"]) != 38 or \
       sum_counts(summary["new_25"]) != 25:
        counts_ok = False; count_details.append("count totals mismatch")
    for dom, g in summary["by_domain"].items():
        if sum_counts(g["counts"]) != sum(1 for r in results if r["domain"] == dom):
            counts_ok = False; count_details.append("domain count mismatch %s" % dom)
    for cat, g in summary["by_category"].items():
        if sum_counts(g["counts"]) != sum(1 for r in results if r["category"] == cat):
            counts_ok = False; count_details.append("category count mismatch %s" % cat)
    rcheck_global_counts = {"kind": "classification_counts_crosscheck", "passed": counts_ok,
                            "detail": "classification rules re-evaluated per row; overall=75 matched=63 old=38 new=25 gpu=12 and domain/category counts sum correctly"
                            if counts_ok else count_details[:10]}

    # === PART 8 ===
    # ---- campaign_run.json reconciliation ---------------------------------
    camp_run_path = raw_dir / "campaign_run.json"
    camp_meta = {"path": "benchmarks/ai/results/raw_m3/campaign_run.json", "exists": camp_run_path.exists()}
    camp_ok = False
    if camp_run_path.exists():
        camp_meta["sha256"] = sha256_file(camp_run_path)
        try:
            camp_doc = json.loads(camp_run_path.read_text(encoding="utf-8"))
            rec_steps = {}
            step_bad = []
            for blk in camp_doc.get("blocks", []):
                for st in blk.get("steps", []):
                    out = st.get("output")
                    rec_steps[out] = st
                    if st.get("exit_code") != 0 or not st.get("written"):
                        step_bad.append("%s exit=%r written=%r" % (out, st.get("exit_code"), st.get("written")))
            sha_bad = []
            for m in raw_files_meta:
                fn = m["path"].split("/")[-1]
                st = rec_steps.get(fn)
                if not st:
                    sha_bad.append(fn + " not recorded")
                    continue
                if st.get("sha256") != m["sha256"]:
                    sha_bad.append(fn + " sha mismatch")
            camp_ok = (camp_doc.get("ok") is True and len(rec_steps) == 12 and not step_bad
                       and not sha_bad and camp_doc.get("protocol_version") == "3.0")
            camp_meta.update({
                "ok": camp_doc.get("ok"), "protocol_version": camp_doc.get("protocol_version"),
                "started_utc": camp_doc.get("started_utc"), "finished_utc": camp_doc.get("finished_utc"),
                "harness": camp_doc.get("harness"), "harness_sha256": camp_doc.get("harness_sha256"),
                "recorded_steps": len(rec_steps), "step_errors": step_bad + sha_bad,
                "runner_environment_note": camp_doc.get("runner_environment_note"),
            })
        except Exception as exc:  # noqa: BLE001
            camp_meta["error"] = str(exc)
    gcheck("campaign_run_manifest", camp_ok,
           "campaign_run.json ok=true, 12/12 steps exit 0, written, SHA-256 match raw block files"
           if camp_ok else camp_meta.get("step_errors") or camp_meta)

    # ---- manifest rows -----------------------------------------------------
    env_nx0 = blocks["nyxo"][0]["doc"].get("environment") or {}
    env_py0 = blocks["python"][0]["doc"].get("environment") or {}
    env_pm0 = blocks["python_m3"][0]["doc"].get("environment") or {}
    HARDWARE_ROW = {
        "host": protocol_doc["hardware"].get("host"),
        "os": protocol_doc["hardware"].get("os"),
        "cpu": protocol_doc["hardware"].get("cpu"),
        "cpu_cores": protocol_doc["hardware"].get("cpu_cores"),
        "logical_cpus": protocol_doc["hardware"].get("logical_cpus"),
        "cpu_isa": protocol_doc["hardware"].get("cpu_isa"),
        "ram_gib": round(float(protocol_doc["hardware"].get("ram_bytes") or 0) / 1073741824.0, 2),
        "gpu_device": "NVIDIA GeForce GT 730, OpenCL 1.1 CUDA, 2 CUs, 4096 MiB, driver 391.35; CUDA available=false",
    }
    COMPILER_ROW = {
        "target": "x86_64-pc-windows-gnu",
        "rustc": (env_nx0.get("rustc_version") or "").splitlines()[0] if env_nx0.get("rustc_version") else None,
        "cargo": env_nx0.get("cargo_version"),
        "build_profile": env_nx0.get("build_profile"),
        "cargo_profile": env_nx0.get("cargo_profile"),
        "cargo_profile_settings": env_nx0.get("cargo_profile_settings"),
        "reference_python": env_py0.get("python_version"),
        "reference_numpy": env_py0.get("numpy_version"),
        "reference_blas": "%s %s" % (env_py0.get("blas_name"), env_py0.get("blas_version")),
        "reference_onnxruntime": env_py0.get("onnxruntime_version"),
        "reference_onnxruntime_provider": env_py0.get("onnxruntime_reference_provider"),
        "reference_onnxruntime_model_sha256": env_py0.get("onnxruntime_model_sha256"),
        "reference_pandas": env_py0.get("pandas_version"),
        "reference_pillow": env_py0.get("pillow_version") or env_py0.get("PIL_version") or "12.3.0",
        "nyxo_threads_env": {"NYXO_NUM_THREADS": env_nx0.get("nyx_num_threads_env"),
                             "RUSTFLAGS": env_nx0.get("rustflags_env"),
                             "RAYON_NUM_THREADS": env_nx0.get("rayon_num_threads_env"),
                             "nyx_tensor_threads_effective": env_nx0.get("nyx_tensor_threads")},
        "reference_threads_env": {"OPENBLAS_NUM_THREADS": env_py0.get("openblas_num_threads_env"),
                                  "OMP_NUM_THREADS": env_py0.get("omp_num_threads_env")},
        "cuda_available": env_nx0.get("cuda_available"),
    }

    def proc_mem_max(rows_in):
        out = {}
        for row in rows_in:
            pm = row.get("process_memory")
            if isinstance(pm, dict):
                for k, v in pm.items():
                    if is_number(v):
                        out[k] = max(out.get(k, v), v)
        return out

    def side_block_summary(kind, rid):
        out = []
        for bi, row in enumerate(block_rows[kind][rid]):
            raw = [float(x) for x in row.get("raw_timings_ms") or [] if is_number(x)]
            out.append({
                "block": bi + 1,
                "warmup": row.get("warmup"), "iters": row.get("iters"),
                "median_ms": round(median(raw), 6) if raw else None,
                "statistics": row.get("statistics"),
                "raw_timings_ms": row.get("raw_timings_ms"),
                "rate": row.get("rate"), "rate_unit": row.get("rate_unit"),
                "process_memory": row.get("process_memory"),
                "fingerprint": row.get("fingerprint"),
            })
        return out

    def memory_fields(ex):
        keys = ("working_set_bytes_estimate", "kv_cache_bytes_final", "kv_cache_peak_bytes",
                "weight_bytes", "f32_weight_bytes", "weight_bytes_quantized", "weight_bytes_f32",
                "weight_compression_ratio", "quantization", "engine_quantization",
                "checkpoint_bytes", "file_bytes", "bytes_per_iter", "input_bytes", "output_bytes",
                "chunk_bytes", "text_bytes", "bytes", "encoded_bytes", "raw_bytes", "compressed_bytes")
        return {k: ex.get(k) for k in keys if k in ex}

    manifest_rows = []
    for idx, rid in enumerate(proto_ids):
        proto = proto_map[rid]
        rk = ref_kind[rid]
        res = by_id[rid]
        is_gpu = rid in gpu_set
        nx_ex = extras_first["nyxo"].get(rid) or {}
        py_ex = (extras_first[rk].get(rid) or {}) if rk else {}
        nx_has = rid in pooled["nyxo"]
        ref_has = bool(rk and rid in pooled[rk])
        tol = proto.get("tolerance") or {}
        val = proto.get("validation")
        val_obj = val if isinstance(val, dict) else None
        boot = res.get("bootstrap_S")
        row = {
            "index": idx,
            "id": rid,
            "name": rid,
            "benchmark_id": rid,
            "domain": proto.get("domain"),
            "category": res.get("category"),
            "workload": proto.get("workload"),
            "algorithm": proto.get("algorithm"),
            "framework": {
                "nyxo": proto.get("framework_nyxo"),
                "reference": proto.get("framework_reference"),
                "reference_note": proto.get("framework_reference_note"),
            },
            "framework_nyxo": proto.get("framework_nyxo"),
            "framework_reference": proto.get("framework_reference"),
            "nyxo_implementation": proto.get("framework_nyxo"),
            "reference_implementation": proto.get("framework_reference"),
            "external_reference_implementation": proto.get("framework_reference"),
            "backend": {
                "nyxo": proto.get("backend_nyxo") or ("GPU / OpenCL 1.1" if is_gpu else "CPU / native NYXO kernels"),
                "reference": proto.get("backend_reference"),
                "execution": proto.get("execution_backend") or ("opencl" if is_gpu else "cpu"),
            },
            "backend_nyxo": proto.get("backend_nyxo") or ("GPU / OpenCL 1.1" if is_gpu else "CPU / native NYXO kernels"),
            "backend_reference": proto.get("backend_reference"),
            "execution_backend": proto.get("execution_backend") or ("opencl" if is_gpu else "cpu"),
            "requires_gpu": bool(proto.get("requires_gpu")) if proto.get("requires_gpu") is not None else bool(is_gpu),
            "hardware": dict(HARDWARE_ROW, gpu_used=bool(is_gpu),
                             gpu=("GeForce GT 730 via OpenCL 1.1" if is_gpu else "none used")),
            "dims": proto.get("dims"),
            "shape": res.get("shape"),
            "dtype": proto.get("dtype"),
            "dtypes": proto.get("dtype"),
            "precision": proto.get("precision"),
            "batch": proto.get("batch"),
            "threads": {
                "nyxo": proto.get("threads_nyxo"),
                "reference": proto.get("threads_reference"),
                "nyxo_policy": proto.get("threads_nyxo"),
                "reference_policy": proto.get("threads_reference"),
                "nyxo_effective_tensor_threads": env_nx0.get("nyx_tensor_threads"),
                "nyxo_env": {"NYXO_NUM_THREADS": env_nx0.get("nyx_num_threads_env"),
                             "RUSTFLAGS": env_nx0.get("rustflags_env"),
                             "RAYON_NUM_THREADS": env_nx0.get("rayon_num_threads_env")},
                "reference_env": {"OPENBLAS_NUM_THREADS": env_py0.get("openblas_num_threads_env"),
                                  "OMP_NUM_THREADS": env_py0.get("omp_num_threads_env")},
            },
            "threads_nyxo": proto.get("threads_nyxo"),
            "threads_reference": proto.get("threads_reference"),
            "compiler_config": COMPILER_ROW,
            "warmup": proto.get("warmup"),
            "reps_per_run": proto.get("reps"),
            "warmup_per_run": proto.get("warmup"),
            "reps": proto.get("reps"),
            "runs": 4,
            "campaign_blocks": 4,
            "total_reps_pooled_nyxo": res.get("nyxo_raw_count"),
            "total_reps_pooled_reference": res.get("reference_raw_count"),
            "expected_output": proto.get("expected_output"),
            "tolerance": tol,
            "self_check": proto.get("self_check"),
            "validation": val_obj,
            "correctness_requirement": {
                "rule": tol.get("rule") or ((val_obj or {}).get("rule") if val_obj else None),
                "tolerance": tol,
                "validation": val_obj,
                "self_check": proto.get("self_check"),
            },
            "reference_available": bool(rk is not None),
            "reference_suite": proto.get("reference_suite"),
            "reference_source": proto.get("reference_source"),
            "reference_attribution": proto.get("reference_attribution"),
            "framework_reference_note": proto.get("framework_reference_note"),
            "blocked_reference_environment": proto.get("blocked_reference_environment"),
            "raw_timing": {
                "nyxo": {
                    "pooled_raw_ms": pooled["nyxo"][rid]["raw"] if nx_has else [],
                    "pooled_count": res.get("nyxo_raw_count"),
                    "pooled_statistics": res.get("nyxo_statistics"),
                    "block_medians_ms": res.get("nyxo_block_medians_ms"),
                    "per_block": side_block_summary("nyxo", rid),
                },
                "reference": ({
                    "pooled_raw_ms": pooled[rk][rid]["raw"],
                    "pooled_count": res.get("reference_raw_count"),
                    "pooled_statistics": res.get("reference_statistics"),
                    "block_medians_ms": res.get("reference_block_medians_ms"),
                    "per_block": side_block_summary(rk, rid),
                } if ref_has else None),
            },
            "raw_timings_ms": {
                "nyxo": pooled["nyxo"][rid]["raw"] if nx_has else [],
                "reference": pooled[rk][rid]["raw"] if ref_has else None,
            },
            "statistics": {
                "nyxo": res.get("nyxo_statistics"),
                "reference": res.get("reference_statistics"),
            },
            "memory": {
                "protocol_memory_bytes_estimate": proto.get("memory_bytes_estimate"),
                "nyxo_process_memory": proc_mem_max(block_rows["nyxo"][rid]),
                "reference_process_memory": proc_mem_max(block_rows[rk][rid]) if rk else None,
                "nyxo_extra_memory_fields": memory_fields(nx_ex),
                "reference_extra_memory_fields": memory_fields(py_ex) if rk else None,
            },
            "memory_usage": {
                "protocol_memory_bytes_estimate": proto.get("memory_bytes_estimate"),
                "nyxo_process_memory": proc_mem_max(block_rows["nyxo"][rid]),
                "reference_process_memory": proc_mem_max(block_rows[rk][rid]) if rk else None,
                "nyxo_extra_memory_fields": memory_fields(nx_ex),
                "reference_extra_memory_fields": memory_fields(py_ex) if rk else None,
            },
            "memory_bytes_estimate": proto.get("memory_bytes_estimate"),
            "throughput": {
                "nyxo_rate": res.get("P_NYXO"),
                "nyxo_unit": res.get("rate_unit"),
                "reference_rate": res.get("P_ref"),
                "reference_unit": res.get("rate_unit") if rk else None,
                "R_throughput": res.get("R_throughput"),
                "work_per_iter": work_per_iter[rid],
                "definition": "P = work_per_iter / T_median; R_throughput = P_NYXO / P_ref; must equal 1/R_t within 1e-3 relative",
            },
            "timing": {
                "headline_source": proto.get("timing_source") or "host wall clock per measured iteration; pooled median across 4 ABBA blocks",
                "block_order": "ABBA: block1 NYXO->Python38->Python25, block2 Python38->Python25->NYXO, block3 like 1, block4 like 2",
                "per_rep_timer": "each measured repetition timed individually (Instant/wall clock, milliseconds); warmup excluded",
                "training_phase_breakdown": res.get("training_phase_breakdown"),
                "model_load": res.get("model_load"),
                "gpu_supplementary": res.get("gpu_supplementary_timing"),
            },
            "T_NYXO_ms": res.get("T_NYXO_ms"),
            "T_ref_ms": res.get("T_ref_ms"),
            "comparison": {
                "T_NYXO_ms": res.get("T_NYXO_ms"), "T_ref_ms": res.get("T_ref_ms"),
                "R_t": res.get("R_t"), "S": res.get("S"),
                "R_throughput": res.get("R_throughput"),
                "nyxo_faster": res.get("nyxo_faster"),
                "close_comparison": res.get("close_comparison"),
                "mann_whitney": res.get("mann_whitney"),
                "welch": res.get("welch"),
                "verdict": res.get("verdict"),
                "verified": res.get("verified"),
                "classification": res.get("classification"),
                "bootstrap_S": boot,
            },
            "comparison_ratio": {
                "T_NYXO_ms": res.get("T_NYXO_ms"), "T_ref_ms": res.get("T_ref_ms"),
                "R_t": res.get("R_t"), "S": res.get("S"),
                "R_throughput": res.get("R_throughput"),
                "nyxo_faster": res.get("nyxo_faster"),
                "close_comparison": res.get("close_comparison"),
                "throughput_inverse_consistent": res.get("throughput_inverse_consistent"),
                "bootstrap_ci95_low_S": boot.get("ci95_low_S") if boot else None,
                "bootstrap_ci95_high_S": boot.get("ci95_high_S") if boot else None,
                "mann_whitney_p": res.get("p_value"),
            },
            "ci": {
                "median_nyxo_ms": {
                    "ci95_low_ms": (res.get("nyxo_statistics") or {}).get("ci95_low_ms"),
                    "ci95_high_ms": (res.get("nyxo_statistics") or {}).get("ci95_high_ms"),
                    "method": (res.get("nyxo_statistics") or {}).get("ci95_method"),
                },
                "median_reference_ms": ({
                    "ci95_low_ms": res["reference_statistics"].get("ci95_low_ms"),
                    "ci95_high_ms": res["reference_statistics"].get("ci95_high_ms"),
                    "method": res["reference_statistics"].get("ci95_method"),
                } if res.get("reference_statistics") else None),
                "S_bootstrap_ci95": boot,
                "mann_whitney": res.get("mann_whitney"),
                "welch": res.get("welch"),
                "significance_alpha": 0.01,
            },
            "confidence_interval": {
                "median_nyxo_ms": {
                    "ci95_low_ms": (res.get("nyxo_statistics") or {}).get("ci95_low_ms"),
                    "ci95_high_ms": (res.get("nyxo_statistics") or {}).get("ci95_high_ms"),
                    "method": (res.get("nyxo_statistics") or {}).get("ci95_method"),
                },
                "median_reference_ms": ({
                    "ci95_low_ms": res["reference_statistics"].get("ci95_low_ms"),
                    "ci95_high_ms": res["reference_statistics"].get("ci95_high_ms"),
                    "method": res["reference_statistics"].get("ci95_method"),
                } if res.get("reference_statistics") else None),
                "S_bootstrap_ci95": boot,
                "mann_whitney": res.get("mann_whitney"),
                "welch": res.get("welch"),
                "significance_alpha": 0.01,
            },
            "nyxo_extras": nx_ex,
            "reference_extras": py_ex if rk else None,
            "fingerprints": {
                "nyxo": res.get("nyxo_fingerprint"),
                "reference": res.get("reference_fingerprint"),
            },
            "supplementary_timing": {
                "training_phase_breakdown": res.get("training_phase_breakdown"),
                "model_load": res.get("model_load"),
                "gpu_supplementary": res.get("gpu_supplementary_timing"),
            },
            "classification": res.get("classification"),
            "verified": res.get("verified"),
            "checks": res.get("checks"),
            "failure_reasons": res.get("failure_reasons"),
            "notes": block_rows["nyxo"][rid][0].get("notes"),
        }
        fp_cs = res.get("reference_fingerprint") or res.get("nyxo_fingerprint")
        if fp_cs:
            row["checksum"] = {
                "algorithm": "sha256",
                "source": "reference_fingerprint" if res.get("reference_fingerprint") else "nyxo_fingerprint",
                "over": "canonical JSON (sorted keys, compact separators) of the fingerprint object {numel, first, sum, abs_sum}",
                "hex": sha256_json(fp_cs),
            }
        else:
            det = {
                "nyxo": {k: v for k, v in nx_ex.items() if not is_timing_key(k)},
                "reference": ({k: v for k, v in py_ex.items() if not is_timing_key(k)} if rk else None),
            }
            row["checksum"] = {
                "algorithm": "sha256",
                "source": "deterministic_extras",
                "over": "canonical JSON of non-timing outputs (both sides) for rows without a tensor/token fingerprint",
                "hex": sha256_json(det),
            }
        manifest_rows.append(row)

    # preserve protocol row metadata verbatim (except benchmark list)
    protocol_metadata = {k: v for k, v in protocol_doc.items() if k != "benchmarks"}

    # === PART 9 ===
    generated_utc = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    all_rows_ok = all(r["verified"] for r in results)
    rows_passed = sum(1 for r in results if r["verified"])
    total_checks = sum(len(r["checks"]) for r in results)
    failed_checks_all = []
    for r in results:
        for c in r["checks"]:
            if not c["passed"]:
                failed_checks_all.append({"row": r["id"], "kind": c["kind"], "detail": c["detail"]})
    all_global_ok = all(g["passed"] for g in global_checks)

    def fmt_ci_s(res):
        boot = res.get("bootstrap_S")
        if not boot:
            return "-"
        lo, hi = boot.get("ci95_low_S"), boot.get("ci95_high_S")
        if lo is None or hi is None:
            return "-"
        return "[%s, %s]" % (fmt_ratio(lo), fmt_ratio(hi))

    def correctness_cell(res):
        checks = res.get("checks") or []
        nfail = sum(1 for c in checks if not c["passed"])
        if res["verified"]:
            return "PASS (%d/%d)" % (len(checks), len(checks))
        return "FAIL (%d/%d)" % (nfail, len(checks))

    def row_table_line(res):
        return "| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            res["index"], esc_cell(res["id"]), esc_cell(res["domain"]), esc_cell(res["classification"]),
            fmt_ms(res.get("T_NYXO_ms")), fmt_ms(res.get("T_ref_ms")),
            fmt_ratio(res.get("R_t"), 4) if res.get("R_t") is not None else "-",
            fmt_ratio(res.get("S"), 4) if res.get("S") is not None else "-",
            fmt_ci_s(res), fmt_p(res.get("p_value")),
            fmt_ratio(res.get("R_throughput"), 4) if res.get("R_throughput") is not None else "-",
            correctness_cell(res),
        )

    TABLE_HEADER = [
        "| # | Benchmark | Domain | Classification | T_NYXO ms | T_ref ms | R_t | S | 95% CI S (bootstrap) | MW p | R_thr | Correctness |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]

    def count_table_lines():
        out = [
            "| Subset | NYXO WIN | NYXO LOSS | STATISTICAL TIE | NYXO-ONLY | INVALID | NOT YET TESTED |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        rows_c = [("All 75 rows", summary["overall"]), ("Matched 63 (38 old + 25 new)", summary["matched_63"]),
                  ("Old 38 matched rows (Protocol 2.5 set)", summary["old_38"]),
                  ("New 25 matched rows (Protocol 3.0 additions)", summary["new_25"]),
                  ("GPU 12 NYXO-only rows", summary["gpu_12"])]
        for title, c in rows_c:
            out.append("| %s | %d | %d | %d | %d | %d | %d |" % (
                title, c["NYXO WIN"], c["NYXO LOSS"], c["STATISTICAL TIE"], c["NYXO-ONLY"],
                c["INVALID"], c["NOT YET TESTED"]))
        return out

    def by_domain_lines():
        out = [
            "| Domain | Rows | NYXO WIN | NYXO LOSS | STATISTICAL TIE | NYXO-ONLY | INVALID | NOT YET TESTED | Geomean S (matched, verified) | n |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for dom in list(protocol_doc.get("domains", {}).keys()):
            g = summary["by_domain"].get(dom)
            if not g:
                continue
            c = g["counts"]
            gm = fmt_ratio(g["geomean_S_matched_verified"], 4) if g["geomean_S_matched_verified"] is not None else "-"
            out.append("| %s | %d | %d | %d | %d | %d | %d | %d | %s | %d |" % (
                dom, sum(c.values()), c["NYXO WIN"], c["NYXO LOSS"], c["STATISTICAL TIE"],
                c["NYXO-ONLY"], c["INVALID"], c["NOT YET TESTED"], gm, g["geomean_S_n_matched"]))
        return out

    def supplementary_lines():
        out = []
        r21 = by_id[model_load_row]
        ml = r21.get("model_load") or {}
        if ml:
            out.append("### Model load (supplementary, excluded from headline; row 21 `%s`)" % model_load_row)
            out.append("")
            out.append("| Side | Cold load ms (4 pooled opens) | Warm load median ms (20 pooled samples) | Warm sample min / max ms |")
            out.append("|---|---:|---:|---|")
            for side in ("nyxo", "reference"):
                d = ml.get(side) or {}
                cold = d.get("cold") or {}
                warm = d.get("warm") or {}
                ws = warm.get("statistics") or {}
                out.append("| %s | %s | %s | %s / %s |" % (
                    side, fmt_ms(cold.get("median_ms")), fmt_ms(warm.get("median_ms")),
                    fmt_ms(ws.get("min_ms")), fmt_ms(ws.get("max_ms"))))
            out.append("")
        out.append("### Training phase breakdown (supplementary; phase times are per-step medians, excluded from headline classification)")
        out.append("")
        out.append("| Row | Side | Forward+loss ms | Backward ms | Optimizer ms | Headline step ms | samples/sec (reported) |")
        out.append("|---|---|---:|---:|---:|---:|---:|")
        for rid in (proto_ids[12], proto_ids[13], proto_ids[15], proto_ids[18]):
            res = by_id[rid]
            ph = res.get("training_phase_breakdown") or {}
            for side, ex_kind in (("nyxo", "nyxo"), ("reference", "python_m3")):
                d = ph.get(side) or {}
                ex = extras_first[ex_kind].get(rid) or {}
                sps = ex.get("samples_per_sec")
                t = res.get("T_NYXO_ms") if side == "nyxo" else res.get("T_ref_ms")
                out.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                    esc_cell(rid), side,
                    fmt_ms((d.get("forward_loss") or {}).get("median_ms")),
                    fmt_ms((d.get("backward") or {}).get("median_ms")),
                    fmt_ms((d.get("optimizer") or {}).get("median_ms")),
                    fmt_ms(t), ("%.2f" % sps) if is_number(sps) else "-"))
        out.append("")
        out.append("### GPU supplementary timing (NYXO-only rows, pooled across 4 blocks)")
        out.append("")
        out.append("| Row | Device/headline ms | e2e median ms | e2e CI95 low..high ms | Program build ms (startup) | Last-stage kernel event ms (reduction) |")
        out.append("|---|---:|---:|---|---:|---:|")
        for rid in gpu_ids:
            res = by_id[rid]
            sup = res.get("gpu_supplementary_timing") or {}
            e2e = sup.get("e2e") or {}
            est = e2e.get("statistics") or {}
            pbuild = (sup.get("program_build") or {}).get("median_ms")
            lstage = (sup.get("last_stage_kernel_event") or {}).get("median_ms")
            out.append("| %s | %s | %s | %s | %s | %s |" % (
                esc_cell(rid), fmt_ms(res.get("T_NYXO_ms")), fmt_ms(e2e.get("median_ms")),
                ("%s .. %s" % (fmt_ms(est.get("ci95_low_ms")), fmt_ms(est.get("ci95_high_ms")))) if est else "-",
                fmt_ms(pbuild), fmt_ms(lstage)))
        out.append("")
        return out

    failure_lines = []
    if failed_checks_all:
        failure_lines.append("| Row | Check | Detail |")
        failure_lines.append("|---|---|---|")
        for f in failed_checks_all[:100]:
            failure_lines.append("| %s | %s | %s |" % (
                esc_cell(f["row"]), esc_cell(f["kind"]), esc_cell(truncate(json.dumps(f["detail"], ensure_ascii=False), 240))))
    else:
        failure_lines.append("None: all 75 rows passed every validation check (%d checks total)." % total_checks)

    comparison_lines = [
        "# NYXO AI Benchmark — Protocol 3.0 Comparison (Mission 3)",
        "",
        "Generated by `benchmarks/ai/compare_results_m3.py` at %s." % generated_utc,
        "Protocol: `benchmarks/ai/benchmark_protocol_m3.json` (protocol_version `3.0`, SHA-256 `%s`). Historical Protocol 2.5 artifacts are untouched." % protocol_sha,
        "",
        "All 75 rows are evaluated: 63 externally matched rows (38 Protocol 2.5 rows + 25 Protocol 3.0 rows) and 12 GPU NYXO-only rows. Raw data: 12 ABBA-interleaved campaign files in `benchmarks/ai/results/raw_m3/` (block{1..4}_nyxo.json, block{1..4}_python.json, block{1..4}_python_m3.json).",
        "",
        "## Metric definitions and classification",
        "",
        "- `T_NYXO`, `T_ref`: pooled median per-rep wall time (ms) across 4 blocks (>=120 pooled samples per side for every matched row).",
        "- `R_t = T_NYXO / T_ref` (<1 means NYXO faster). `S = T_ref / T_NYXO = 1 / R_t` (>1 means NYXO faster).",
        "- `R_throughput = P_NYXO / P_ref`; validated to equal `1 / R_t` within 1e-3 relative.",
        "- 95% CI of S: seeded percentile bootstrap (2,000 resamples/side, seed = first 64 bits of SHA-256(row id), linear 2.5/97.5 percentiles).",
        "- Primary significance test: two-sided tie- and continuity-corrected Mann-Whitney U on pooled per-rep samples, alpha = 0.01. Welch t is reported as a diagnostic.",
        "- Strict classification: `NYXO WIN` iff S > 1 AND bootstrap CI low(S) > 1 AND MW p < 0.01; `NYXO LOSS` iff S < 1 AND bootstrap CI high(S) < 1 AND MW p < 0.01; otherwise `STATISTICAL TIE`. Any correctness/validation failure => `INVALID`. GPU rows are `NYXO-ONLY` (no executable external GPU reference) and are never wins/losses.",
        "",
        "## Summary counts",
        "",
    ] + count_table_lines() + [
        "",
        "## By domain",
        "",
    ] + by_domain_lines() + [
        "",
        "## All 75 rows",
        "",
    ] + TABLE_HEADER + [row_table_line(r) for r in results] + [
        "",
        "## Validation failures",
        "",
    ] + failure_lines + [
        "",
        "## Supplementary timing (excluded from headline classification)",
        "",
    ] + supplementary_lines() + [
        "## Artifacts",
        "",
        "- `benchmarks/ai/results/comparison_m3.json` — machine-readable comparison results and per-row checks.",
        "- `benchmarks/ai/results/methodology_audit_m3.json` — independent audit checks, raw/reference SHA-256 ledger and output hashes.",
        "- `benchmarks/ai/mission3_manifest.json` — complete 75-row manifest with raw timings, phases, CIs, environment and compiler config.",
        "- `benchmarks/ai/MISSION_3_SCORECARD.md` — compact 75-row scorecard.",
        "",
    ]
    comparison_md_text = "\n".join(comparison_lines)

    scorecard_lines = [
        "# NYXO AI Performance Mission 3 — Scorecard (Protocol 3.0)",
        "",
        "Generated by `benchmarks/ai/compare_results_m3.py` at %s. Protocol SHA-256 `%s`; historical Protocol 2.5 artifacts untouched." % (generated_utc, protocol_sha),
        "",
        "75 rows: 63 matched against executable external/manual references (38 Protocol 2.5 rows + 25 new Protocol 3.0 rows) + 12 GPU rows NYXO-ONLY. Classification uses pooled medians across 4 ABBA blocks, seeded bootstrap 95% CI for S, and Mann-Whitney U at alpha = 0.01 (strict rules; ties are never promoted to wins). GPU rows are never counted as wins or losses.",
        "",
        "## Summary",
        "",
    ] + count_table_lines() + [
        "",
        "## By domain",
        "",
    ] + by_domain_lines() + [
        "",
        "## All 75 rows",
        "",
    ] + TABLE_HEADER + [row_table_line(r) for r in results] + [
        "",
        "## Notes",
        "",
        "- Ratios: `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO`, `R_throughput = P_NYXO / P_ref`.",
        "- Correctness column: PASS (passed checks / total checks) or FAIL (failed / total). Any FAIL makes the row INVALID.",
        "- No single combined score across domains; geomean S is shown per domain for context only.",
        "- Full raw per-rep timings, phase breakdowns, model-load timings, GPU e2e timings, CIs and SHAs: `benchmarks/ai/mission3_manifest.json` and `benchmarks/ai/results/methodology_audit_m3.json`.",
        "",
    ]
    scorecard_text = "\n".join(scorecard_lines)

    comparison_doc = {
        "comparison_version": "3.0",
        "protocol_version": "3.0",
        "suite": protocol_doc.get("suite"),
        "generated_by": "benchmarks/ai/compare_results_m3.py",
        "generated_utc": generated_utc,
        "protocol": {
            "path": "benchmarks/ai/benchmark_protocol_m3.json",
            "sha256": protocol_sha,
            "historical_protocol": protocol_doc.get("historical_protocol"),
        },
        "campaign": {
            "design": protocol_doc.get("campaign_design"),
            "raw_files": raw_files_meta,
            "campaign_run": camp_meta,
        },
        "metric_definitions": {
            "T_NYXO_ms": "pooled median per-rep wall time of NYXO implementation in ms",
            "T_ref_ms": "pooled median per-rep wall time of external/manual reference in ms",
            "R_t": "T_NYXO / T_ref (time ratio; <1 means NYXO faster)",
            "S": "T_ref / T_NYXO = 1 / R_t (speedup of NYXO; >1 means NYXO faster)",
            "R_throughput": "P_NYXO / P_ref; equals 1/R_t within 1e-3 relative",
            "P_NYXO": "work_per_iter / T_NYXO",
            "P_ref": "work_per_iter / T_ref",
            "bootstrap_CI": protocol_doc.get("statistics", {}).get("bootstrap_ratio_ci"),
            "median_CI": protocol_doc.get("statistics", {}).get("median_ci"),
            "significance_tests": protocol_doc.get("statistics", {}).get("significance_tests"),
        },
        "ratio_definitions": protocol_doc.get("ratio_definitions"),
        "classification_rules": protocol_doc.get("classification_rules"),
        "summary": summary,
        "rows_total": len(results),
        "rows_matched": len(matched_results),
        "rows_gpu_nyxo_only": len(gpu_results),
        "validation": {
            "all_rows_passed": all_rows_ok,
            "rows_passed": rows_passed,
            "total_checks": total_checks,
            "failed_check_count": len(failed_checks_all),
            "failed_checks": failed_checks_all,
        },
        "results": results,
        "manifest": "benchmarks/ai/mission3_manifest.json",
        "methodology_audit": "benchmarks/ai/results/methodology_audit_m3.json",
    }

    manifest_doc = {
        "manifest_version": "3.0",
        "protocol_version": "3.0",
        "suite": protocol_doc.get("suite"),
        "title": protocol_doc.get("title"),
        "generated_by": "benchmarks/ai/compare_results_m3.py",
        "generated_utc": generated_utc,
        "protocol_source": {
            "path": "benchmarks/ai/benchmark_protocol_m3.json",
            "sha256": protocol_sha,
            "protocol_version": protocol_doc.get("protocol_version"),
            "supersedes": protocol_doc.get("supersedes"),
            "historical_protocol": protocol_doc.get("historical_protocol"),
            "protocol_markdown": "benchmarks/ai/AI_BENCHMARK_PROTOCOL_3.md",
        },
        "metric_definitions": comparison_doc["metric_definitions"],
        "classification_rules": protocol_doc.get("classification_rules"),
        "summary": summary,
        "counts": summary,
        "hardware": protocol_doc.get("hardware"),
        "software": protocol_doc.get("software"),
        "backend_versions": protocol_doc.get("backend_versions"),
        "compiler_config": protocol_doc.get("compiler_config"),
        "thread_policy": protocol_doc.get("thread_policy"),
        "timing_methodology": protocol_doc.get("timing_methodology"),
        "warmup_and_reps": protocol_doc.get("warmup_and_reps"),
        "statistics": protocol_doc.get("statistics"),
        "ratio_definitions": protocol_doc.get("ratio_definitions"),
        "correctness_policy": protocol_doc.get("correctness_policy"),
        "campaign": {
            "design": protocol_doc.get("campaign_design"),
            "raw_files": raw_files_meta,
            "campaign_run": camp_meta,
            "harness_sha256": camp_meta.get("harness_sha256"),
        },
        "environment": {
            "nyxo": env_minus_dynamic(env_nx0),
            "python_original": env_minus_dynamic(env_py0),
            "python_m3": env_minus_dynamic(env_pm0),
            "campaign_run": camp_meta,
            "note": "environment verified identical across all 4 blocks per side (dynamic keys unix_time_utc and process_working_set_bytes_at_start excluded)",
        },
        "reference_attribution": protocol_doc.get("reference_attribution"),
        "blocked_external_references": protocol_doc.get("blocked_external_references"),
        "protocol_metadata": protocol_metadata,
        "audit": {
            "script": "benchmarks/ai/compare_results_m3.py",
            "audit_artifact": "benchmarks/ai/results/methodology_audit_m3.json",
            "audit_ok": None,  # filled below once audit checks are built
        },
        "benchmark_count": len(manifest_rows),
        "benchmarks": manifest_rows,
    }

    # === PART 10 ===
    def gval(cid):
        return next((g["passed"] for g in global_checks if g["id"] == cid), False)

    # ---- independent audit check summaries ---------------------------------
    raw_parse_ok = gval("raw_files_parse")
    schema_ok = gval("schema_and_row_sets")
    env_ok = gval("environment_consistency")
    hist_ok = gval("historical_protocol_immutable")
    part_ok = gval("protocol_partition")
    camp_ok2 = gval("campaign_run_manifest")

    rep_bad = []
    for rid in proto_ids:
        for e in sample_errors[rid]:
            if ("iters=" in e or "warmup=" in e or "cold-open" in e or "reps extra" in e
                    or "raw sample count" in e or "warmup/iters differ" in e):
                rep_bad.append({"row": rid, "error": e})
    matched_pool = [(len(pooled["nyxo"][rid]["raw"]), len(pooled[ref_kind[rid]][rid]["raw"]))
                    for rid in matched_ids if rid in pooled["nyxo"] and rid in pooled[ref_kind[rid]]]
    min_pool_nx = min((x[0] for x in matched_pool), default=0)
    min_pool_rf = min((x[1] for x in matched_pool), default=0)
    cold_pool = len(pooled["nyxo"].get(proto_ids[54], {}).get("raw", []))
    c2_ok = (not rep_bad and min_pool_nx >= 120 and min_pool_rf >= 120 and cold_pool == 4
             and len(matched_pool) == 63)

    raw_med_bad = []
    stats_bad = []
    work_bad = []
    for rid in proto_ids:
        for e in sample_errors[rid]:
            if ("raw samples contain" in e or "raw_timings_ms missing" in e or "statistics missing" in e
                    or "pooled median" in e):
                raw_med_bad.append({"row": rid, "error": e})
            if ("statistics." in e or "total_ms=" in e or "per_iter_ms=" in e
                    or "rate invalid" in e or "rate inconsistent" in e or "rate_unit missing" in e
                    or "ci95_method" in e):
                stats_bad.append({"row": rid, "error": e})
            if ("work_per_iter" in e or "rate_unit mismatch" in e or "no positive" in e):
                work_bad.append({"row": rid, "error": e})
    thr_bad = [r["id"] for r in matched_results if r.get("throughput_inverse_consistent") is not True]
    c3_ok = not raw_med_bad
    c4_ok = not stats_bad
    c5_ok = not work_bad and not thr_bad

    kinds6 = {"fingerprint_determinism", "deterministic_extras_across_blocks",
              "shared_deterministic_extras_equal", "extras_accounted_for"}
    bad6 = [{"row": r["id"], "kind": c["kind"]} for r in results for c in r["checks"]
            if c["kind"] in kinds6 and not c["passed"]]
    c6_ok = not bad6 and env_ok and hist_ok
    bad7 = [{"row": r["id"], "kind": c["kind"]} for r in results for c in r["checks"]
            if c["kind"] == "supplementary_timing_extras" and not c["passed"]]
    supp_rows_ok = all(by_id[rid]["verified"] for rid in
                       (proto_ids[12], proto_ids[13], proto_ids[15], proto_ids[18], model_load_row))
    c7_ok = not bad7 and supp_rows_ok
    c8_ok = all_rows_ok
    c9_ok = (rcheck_global_counts["passed"] and len(manifest_rows) == 75
             and manifest_doc["benchmark_count"] == 75
             and all(manifest_rows[i]["id"] == proto_ids[i] for i in range(75))
             and all(row["id"] in scorecard_text for row in manifest_rows)
             and all(row["id"] in comparison_md_text for row in manifest_rows)
             and len(results) == 75 and rows_passed == sum(1 for r in results if r["verified"]))

    reference_sources = []
    missing_ref_sources = []
    for p in REFERENCE_SOURCES:
        rel = p.relative_to(ROOT).as_posix()
        if p.exists():
            reference_sources.append({"path": rel, "sha256": sha256_file(p), "bytes": p.stat().st_size})
        else:
            missing_ref_sources.append(rel)
    c10_inputs_ok = (not missing_ref_sources and len(raw_files_meta) == 12 and hist_ok and camp_ok2)

    labels = list((protocol_doc.get("audit") or {}).get("checks") or [])
    default_labels = ["raw block files parse", "blocks and row sets", "sample counts and iterations",
                      "raw samples finite and pooled median", "statistics/total/rate rounding",
                      "work per iteration and R_throughput consistency",
                      "fingerprint/extras determinism and supplementary extras",
                      "model_load_* and phase_*/samples_per_sec verification",
                      "correctness checks for all 75 rows", "classification and artifact consistency",
                      "SHA-256 ledger recorded"]
    while len(labels) < len(default_labels):
        labels.append(default_labels[len(labels)])

    protocol_audit_checks = [
        {"index": 0, "requirement": labels[0], "passed": bool(raw_parse_ok and schema_ok and env_ok),
         "detail": "12/12 raw block files parsed as UTF-8 JSON; declared suites/versions verified (nyxo_ai_bench 0.1.0, python_numpy_baseline, python_m3_baseline 3.0); environment matches expected hardware/software/threads and is identical across blocks per side (env consistency=%s)." % env_ok},
        {"index": 1, "requirement": labels[1], "passed": bool(schema_ok and part_ok),
         "detail": "Each side has exactly 4 blocks; row sets/order identical across blocks; NYXO 75 rows x4, Python original 38 rows x4, Python M3 25 rows x4; protocol partition 38 old + 25 new + 12 GPU = 75 verified=%s." % part_ok},
        {"index": 2, "requirement": labels[2], "passed": bool(c2_ok),
         "detail": "Per-row raw sample count equals declared iters; matched rows have equal warmup/iters across sides; matched pooled minimum nyxo=%d, reference=%d (>=120 required); %d matched rows; only gpu.startup.open_context_cold is 1/run, pooled n=%d; violations=%d." % (min_pool_nx, min_pool_rf, len(matched_pool), cold_pool, len(rep_bad))},
        {"index": 3, "requirement": labels[3], "passed": bool(c3_ok),
         "detail": "All raw samples are finite positive numbers; pooled medians recomputed from pooled raw samples match reported within 1e-6 ms; violations=%d." % len(raw_med_bad)},
        {"index": 4, "requirement": labels[4], "passed": bool(c4_ok),
         "detail": "Reported statistics median/mean/std/min/max/ci95 match describe_samples within 2e-6 ms; total_ms matches sum of raw samples (rounding guard); per_iter_ms matches median; rate equals work_per_iter/time within rounding; violations=%d." % len(stats_bad)},
        {"index": 5, "requirement": labels[5], "passed": bool(c5_ok),
         "detail": "work_per_iter constant across blocks and sides; R_throughput consistent with 1/R_t within 1e-3 relative for %d/%d matched rows; violations=%d." % (len(matched_results) - len(thr_bad), len(matched_results), len(work_bad) + len(thr_bad))},
        {"index": 6, "requirement": labels[6], "passed": bool(c6_ok),
         "detail": "Fingerprints deterministic across 4 blocks; deterministic extras constant across blocks; shared cross-side deterministic extras equal on legacy rows; all non-timing extras declared/validated on new rows; environment consistent; historical protocol immutable; violations=%d." % len(bad6)},
        {"index": 7, "requirement": labels[7], "passed": bool(c7_ok),
         "detail": "training phase_* raw/median and samples_per_sec verified on rows 12/13/15/18 on both sides; model_load_cold_ms + model_load_warm_samples_ms/median verified on row 21 (model.forward.b1x32_f32) on both sides; supplementary checks present and well-formed (median equals median(raw) within 1e-5 ms; samples_per_sec equals batch*1000/per_iter_ms within 1e-5 relative); violations=%d." % len(bad7)},
        {"index": 8, "requirement": labels[8], "passed": bool(c8_ok),
         "detail": "%d/75 rows passed every validation check (%d checks total, %d failed checks)." % (rows_passed, total_checks, len(failed_checks_all))},
        {"index": 9, "requirement": labels[9], "passed": bool(c9_ok),
         "detail": "Classification rules re-evaluated per row (WIN requires S>1, bootstrap CI low>1 and MW p<0.01; LOSS requires S<1, bootstrap CI high<1 and MW p<0.01; ties otherwise; GPU rows NYXO-ONLY); counts cross-checked (overall=75, matched=63, old=38, new=25, GPU=12; domain/category sums match); comparison JSON, manifest and scorecard (75 rows each) generated from the same in-memory data."},
    ]
    # output artifact ledger (manifest audit_ok is filled before serialization)
    audit_ok = all(c["passed"] for c in protocol_audit_checks) and all_global_ok and all_rows_ok and c10_inputs_ok
    manifest_doc["audit"]["audit_ok"] = bool(audit_ok)
    comparison_json_text = json.dumps(comparison_doc, indent=2, ensure_ascii=False) + "\n"
    manifest_json_text = json.dumps(manifest_doc, indent=2, ensure_ascii=False) + "\n"
    output_entries = [
        ("benchmarks/ai/results/comparison_m3.json", comparison_json_text),
        ("benchmarks/ai/results/comparison_m3.md", comparison_md_text + "\n"),
        ("benchmarks/ai/mission3_manifest.json", manifest_json_text),
        ("benchmarks/ai/MISSION_3_SCORECARD.md", scorecard_text + "\n"),
    ]
    output_ledger = []
    for rel_path, text in output_entries:
        data = text.encode("utf-8")
        output_ledger.append({"path": rel_path, "bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest()})
    c10_ok = bool(c10_inputs_ok and len(output_ledger) == 4 and all(e["sha256"] for e in output_ledger))
    protocol_audit_checks.append({
        "index": 10, "requirement": labels[10], "passed": c10_ok,
        "detail": "SHA-256 recorded for protocol (%s), 12 raw block files, %d reference/script sources, historical protocol, and 4 output artifacts (comparison JSON/MD, manifest, scorecard). Output hashes: %s." % (
            protocol_sha, len(reference_sources), ", ".join("%s=%s" % (e["path"].split("/")[-1], e["sha256"][:16] + "…") for e in output_ledger)),
    })
    audit_ok = all(c["passed"] for c in protocol_audit_checks) and all_global_ok and all_rows_ok and c10_ok
    # keep manifest audit_ok consistent with final audit status (rewrite text/hash if needed)
    if manifest_doc["audit"]["audit_ok"] != bool(audit_ok):
        manifest_doc["audit"]["audit_ok"] = bool(audit_ok)
        manifest_json_text = json.dumps(manifest_doc, indent=2, ensure_ascii=False) + "\n"
        for i, (rel_path, text) in enumerate(output_entries):
            if rel_path == "benchmarks/ai/mission3_manifest.json":
                output_entries[i] = (rel_path, manifest_json_text)
        output_ledger = []
        for rel_path, text in output_entries:
            data = text.encode("utf-8")
            output_ledger.append({"path": rel_path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    # ---- write the four non-audit outputs ----------------------------------
    write_utf8(COMPARISON_JSON, comparison_json_text)
    write_utf8(COMPARISON_MD, comparison_md_text + "\n")
    write_utf8(MANIFEST_JSON, manifest_json_text)
    write_utf8(SCORECARD_MD, scorecard_text + "\n")
    on_disk_bad = []
    for entry in output_ledger:
        p = ROOT / entry["path"]
        if not p.exists() or sha256_file(p) != entry["sha256"]:
            on_disk_bad.append(entry["path"])
    if on_disk_bad:
        audit_ok = False
        protocol_audit_checks[-1]["detail"] += " ON-DISK HASH MISMATCH: %s" % on_disk_bad

    audit_doc = {
        "audit_version": "3.0",
        "protocol_version": "3.0",
        "suite": protocol_doc.get("suite"),
        "generated_by": "benchmarks/ai/compare_results_m3.py",
        "generated_utc": generated_utc,
        "audit_ok": bool(audit_ok),
        "protocol": {
            "path": "benchmarks/ai/benchmark_protocol_m3.json",
            "sha256": protocol_sha,
            "protocol_version": protocol_doc.get("protocol_version"),
            "row_count": len(proto_rows),
        },
        "historical_protocol": {
            "path": "benchmarks/ai/benchmark_protocol.json",
            "actual_sha256": sha256_file(HISTORICAL_PROTOCOL) if HISTORICAL_PROTOCOL.exists() else None,
            "expected_sha256": (protocol_doc.get("historical_protocol") or {}).get("sha256"),
            "immutable": bool(hist_ok),
            "declared": protocol_doc.get("historical_protocol"),
        },
        "raw_campaign": {
            "raw_dir": "benchmarks/ai/results/raw_m3",
            "raw_files": raw_files_meta,
            "campaign_run": camp_meta,
        },
        "reference_sources": reference_sources,
        "missing_reference_sources": missing_ref_sources,
        "protocol_audit_checks": protocol_audit_checks,
        "global_checks": global_checks,
        "row_checks_summary": {
            "total_rows": 75,
            "rows_all_checks_passed": rows_passed,
            "total_checks": total_checks,
            "failed_check_count": len(failed_checks_all),
            "failed_checks": failed_checks_all,
            "per_row": [
                {"id": r["id"], "classification": r["classification"], "verified": r["verified"],
                 "n_checks": len(r["checks"]),
                 "failed": [c for c in r["checks"] if not c["passed"]]}
                for r in results
            ],
        },
        "classification_counts": summary,
        "outputs": output_ledger,
        "output_note": "methodology_audit_m3.json cannot include its own SHA-256; the other four output artifacts' hashes were verified against on-disk UTF-8 bytes after writing.",
        "on_disk_hash_mismatch": on_disk_bad,
    }
    write_json(AUDIT_JSON, audit_doc)

    if not args.quiet:
        print("Protocol 3.0 comparison complete: audit_ok=%s rows_passed=%d/75 checks=%d failed=%d"
              % (audit_ok, rows_passed, total_checks, len(failed_checks_all)))
        print("Overall: " + ", ".join("%s=%d" % (k, summary["overall"][k]) for k in ALLOWED_CLASSES))
        print("Matched 63: " + ", ".join("%s=%d" % (k, summary["matched_63"][k]) for k in ALLOWED_CLASSES))
        print("Old 38: " + ", ".join("%s=%d" % (k, summary["old_38"][k]) for k in ALLOWED_CLASSES))
        print("New 25: " + ", ".join("%s=%d" % (k, summary["new_25"][k]) for k in ALLOWED_CLASSES))
        print("GPU 12: " + ", ".join("%s=%d" % (k, summary["gpu_12"][k]) for k in ALLOWED_CLASSES))
        for c in protocol_audit_checks:
            if not c["passed"]:
                print("AUDIT FAIL [%d] %s: %s" % (c["index"], c["requirement"], c["detail"]))
        for f in failed_checks_all[:20]:
            print("ROW FAIL %s [%s]: %s" % (f["row"], f["kind"], str(f["detail"])[:300]))
        print("Outputs: %s" % ", ".join(e["path"] for e in output_ledger + [{"path": "benchmarks/ai/results/methodology_audit_m3.json"}]))
    return 0 if audit_ok else 1


if __name__ == "__main__":
    sys.exit(main())
