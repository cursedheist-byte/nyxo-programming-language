#!/usr/bin/env python3
"""Run the Protocol 4.0 / Mission 4 ABBA benchmark campaign.

Executes four interleaved blocks (N-P, P-N, N-P, P-N):

    block 1: NYXO (--only m4) -> Python m4 reference
    block 2: Python m4 reference -> NYXO (--only m4)
    block 3: NYXO (--only m4) -> Python m4 reference
    block 4: Python m4 reference -> NYXO (--only m4)

Each process writes its raw JSON to ``benchmarks/ai/results/raw_m4/``:
    block{1..4}_nyxo.json        (11 rows: 10 matched + 1 NYXO-only)
    block{1..4}_python_m4.json   (10 matched rows)

Environment per child process:
    NYXO harness:  PYTHONUTF8=1; OPENBLAS_NUM_THREADS, OMP_NUM_THREADS,
                   NYXO_NUM_THREADS, RUSTFLAGS and RAYON_NUM_THREADS removed.
    Python m4 ref: PYTHONUTF8=1, OPENBLAS_NUM_THREADS=8, OMP_NUM_THREADS=8;
                   NYXO_NUM_THREADS/RUSTFLAGS/RAYON_NUM_THREADS removed.

Logs and exit codes are written under raw_m4/logs/ and campaign_run.json.
The script writes ONLY Protocol 4.0 artifacts and never touches Protocol 2.5
or Protocol 3.0 files.
"""

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_RAW = HERE / "results" / "raw_m4"
DEFAULT_HARNESS = Path(r"E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench.exe")

BLOCK_ORDERS = [
    [("nyxo", "block1_nyxo.json"), ("python_m4", "block1_python_m4.json")],
    [("python_m4", "block2_python_m4.json"), ("nyxo", "block2_nyxo.json")],
    [("nyxo", "block3_nyxo.json"), ("python_m4", "block3_python_m4.json")],
    [("python_m4", "block4_python_m4.json"), ("nyxo", "block4_nyxo.json")],
]

SOURCE_FILES = [
    HERE / "benchmark_protocol_m4.json",
    HERE / "harness" / "src" / "m4.rs",
    HERE / "harness" / "src" / "main.rs",
    HERE / "harness" / "src" / "common.rs",
    HERE / "python_baseline_m4.py",
    HERE / "run_campaign_m4.py",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def child_env(kind, base):
    env = dict(base)
    for key in ("NYXO_NUM_THREADS", "RUSTFLAGS", "RAYON_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    if kind != "nyxo":
        env["OPENBLAS_NUM_THREADS"] = "8"
        env["OMP_NUM_THREADS"] = "8"
    return env


def step_command(kind, out_path, harness):
    if kind == "nyxo":
        return [str(harness), "--only", "m4", "--out", str(out_path)]
    if kind == "python_m4":
        return [sys.executable, str(HERE / "python_baseline_m4.py"), "--out", str(out_path)]
    raise ValueError("unknown campaign step kind: %s" % kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW))
    ap.add_argument("--harness", default=str(DEFAULT_HARNESS))
    ap.add_argument("--pause-between-blocks", type=float, default=1.0)
    ap.add_argument("--pause-between-steps", type=float, default=0.2)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    harness = Path(args.harness)
    if not raw_dir.is_absolute():
        raw_dir = (ROOT / raw_dir).resolve()
    if not harness.is_absolute():
        harness = (ROOT / harness).resolve()
    if not harness.exists():
        raise SystemExit("release harness not found: %s" % harness)
    logs_dir = raw_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_record = {
        "protocol_version": "4.0",
        "runner": "benchmarks/ai/run_campaign_m4.py",
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "repo_root": str(ROOT),
        "harness": str(harness),
        "harness_sha256": sha256_file(harness),
        "harness_bytes": harness.stat().st_size,
        "raw_dir": str(raw_dir),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "source_hashes": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
                          for p in SOURCE_FILES if p.exists()},
        "runner_environment_note": (
            "NYXO child: PYTHONUTF8=1, OPENBLAS/OMP/NYXO_NUM_THREADS/RUSTFLAGS/RAYON_NUM_THREADS removed; "
            "Python m4 child: PYTHONUTF8=1, OPENBLAS_NUM_THREADS=8, OMP_NUM_THREADS=8, "
            "NYXO_NUM_THREADS/RUSTFLAGS/RAYON_NUM_THREADS removed"
        ),
        "block_orders": [" -> ".join(kind for kind, _ in steps) for steps in BLOCK_ORDERS],
        "blocks": [],
    }

    failed = False
    try:
        for b_idx, steps in enumerate(BLOCK_ORDERS, start=1):
            block_rec = {"block": b_idx, "steps": []}
            run_record["blocks"].append(block_rec)
            for s_idx, (kind, filename) in enumerate(steps, start=1):
                out_path = raw_dir / filename
                if out_path.exists():
                    out_path.unlink()
                log_path = logs_dir / (filename[:-5] + ".log")
                env = child_env(kind, os.environ)
                cmd = step_command(kind, out_path, harness)
                t0 = time.monotonic()
                proc = subprocess.run(
                    cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace",
                )
                elapsed = round(time.monotonic() - t0, 3)
                log_path.write_text(proc.stdout or "", encoding="utf-8")
                step_rec = {
                    "step": s_idx,
                    "kind": kind,
                    "output": filename,
                    "log": "logs/" + log_path.name,
                    "command": cmd,
                    "exit_code": proc.returncode,
                    "elapsed_seconds": elapsed,
                    "written": out_path.exists(),
                    "sha256": sha256_file(out_path) if out_path.exists() else None,
                    "env": {
                        "PYTHONUTF8": env.get("PYTHONUTF8"),
                        "OPENBLAS_NUM_THREADS": env.get("OPENBLAS_NUM_THREADS"),
                        "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS"),
                        "NYXO_NUM_THREADS": env.get("NYXO_NUM_THREADS"),
                        "RUSTFLAGS": env.get("RUSTFLAGS"),
                        "RAYON_NUM_THREADS": env.get("RAYON_NUM_THREADS"),
                    },
                }
                block_rec["steps"].append(step_rec)
                print("block %d step %d %-9s exit=%d %.2fs -> %s"
                      % (b_idx, s_idx, kind, proc.returncode, elapsed, filename), flush=True)
                if proc.returncode != 0 or not out_path.exists():
                    failed = True
                    raise RuntimeError("campaign step failed: block %d %s (exit %d); see %s"
                                       % (b_idx, kind, proc.returncode, log_path))
                if args.pause_between_steps > 0:
                    time.sleep(args.pause_between_steps)
            if b_idx < len(BLOCK_ORDERS) and args.pause_between_blocks > 0:
                time.sleep(args.pause_between_blocks)
    except Exception as exc:  # noqa: BLE001 - record failure in campaign_run.json
        run_record["error"] = str(exc)
        failed = True
    finally:
        run_record["finished_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        run_record["ok"] = not failed
        (raw_dir / "campaign_run.json").write_text(
            json.dumps(run_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if failed:
        print("CAMPAIGN FAILED: %s" % run_record.get("error"), file=sys.stderr)
        return 1
    print("campaign complete: 8 raw files in %s" % raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
