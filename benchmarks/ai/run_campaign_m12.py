#!/usr/bin/env python3
"""Run the Protocol 12.0 three-way ABBA verification campaign.

Executes four blocks.  Each block runs two NYXO measurement sides and the
pinned, unchanged Protocol 5.0 Python reference generator:

    block1: m12 -> m11_rebuild -> python_m5
    block2: python_m5 -> m11_rebuild -> m12
    block3: m12 -> m11_rebuild -> python_m5
    block4: python_m5 -> m11_rebuild -> m12

Sides:
    m12          current code (Iteration 5) + Protocol 12.0 harness_m12 timing
    m11_rebuild  clean-HEAD 6dbdac0 rebuild of the Protocol 11.0 release binary
                 + frozen harness_m11 timing (control; disclosed as source-
                 equivalent to the original lost m11 binary)
    python_m5    pinned python_baseline_m5.py (unchanged since Protocol 5.0)

Each NYXO child runs with `--only m5 --out <block file>`; the Python child
runs `python_baseline_m5.py --out <block file>`.  Raw files, per-step logs,
host process snapshots and binary/source hashes are written under
``benchmarks/ai/results/raw_m12/``.  No frozen Protocol 11.0 or earlier file is
read for writing or modified.  The timing code in harness_m12 is unchanged
from harness_m11/harness_m10/harness_m9/harness_m8/harness_m7, so the m12 vs
m11_rebuild contrast isolates the Iteration 5 code changes under identical
timing methodology.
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
DEFAULT_RAW = HERE / "results" / "raw_m12"
DEFAULT_BINARIES = {
    "m12": Path(r"E:\nyxo-target\scratch_objective\nyx_ai_bench_m12_frozen.exe"),
    "m11_rebuild": Path(
        r"E:\nyxo-target\scratch_objective\nyx_ai_bench_m11_head_rebuild.exe"
    ),
}
NYXO_SIDES = ("m12", "m11_rebuild")

BLOCK_ORDERS = [
    [
        ("m12", "block1_m12.json"),
        ("m11_rebuild", "block1_m11_rebuild.json"),
        ("python_m5", "block1_python_m5.json"),
    ],
    [
        ("python_m5", "block2_python_m5.json"),
        ("m11_rebuild", "block2_m11_rebuild.json"),
        ("m12", "block2_m12.json"),
    ],
    [
        ("m12", "block3_m12.json"),
        ("m11_rebuild", "block3_m11_rebuild.json"),
        ("python_m5", "block3_python_m5.json"),
    ],
    [
        ("python_m5", "block4_python_m5.json"),
        ("m11_rebuild", "block4_m11_rebuild.json"),
        ("m12", "block4_m12.json"),
    ],
]

SOURCE_FILES = [
    HERE / "benchmark_protocol_m12.json",
    HERE / "run_campaign_m12.py",
    HERE / "compare_results_m12.py",
    HERE / "python_baseline_m5.py",
    HERE / "benchmark_protocol_m11.json",
    HERE / "harness_m12" / "Cargo.toml",
    HERE / "harness_m12" / "src" / "main.rs",
    HERE / "harness_m12" / "src" / "m5.rs",
    HERE / "harness_m12" / "src" / "common.rs",
    HERE / "harness_m11" / "Cargo.toml",
    HERE / "harness_m11" / "src" / "main.rs",
    HERE / "harness_m11" / "src" / "m5.rs",
    HERE / "harness_m11" / "src" / "common.rs",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def child_env(kind, base):
    env = dict(base)
    for key in (
        "NYXO_NUM_THREADS",
        "RUSTFLAGS",
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    if kind == "python_m5":
        env["OPENBLAS_NUM_THREADS"] = "8"
        env["OMP_NUM_THREADS"] = "8"
    return env


def step_command(kind, out_path, binaries):
    if kind == "python_m5":
        return [
            sys.executable,
            str(HERE / "python_baseline_m5.py"),
            "--out",
            str(out_path),
        ]
    if kind in binaries:
        return [str(binaries[kind]), "--only", "m5", "--out", str(out_path)]
    raise ValueError("unknown campaign step kind: %s" % kind)


def host_snapshot():
    """Top processes by cumulative CPU seconds (Windows PowerShell), best effort."""
    try:
        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            "Get-Process | Sort-Object CPU -Descending | Select-Object -First 10 "
            "Name,Id,CPU,WorkingSet64 | ConvertTo-Json -Compress",
        ]
        out = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=30
        )
        if out.returncode == 0 and out.stdout.strip():
            data = json.loads(out.stdout)
            if isinstance(data, dict):
                data = [data]
            return [
                {
                    "name": str(d.get("Name")),
                    "pid": d.get("Id"),
                    "cpu_seconds": d.get("CPU"),
                    "working_set_bytes": d.get("WorkingSet64"),
                }
                for d in data
            ]
    except Exception as exc:  # noqa: BLE001 - snapshot is diagnostic only
        return {"error": str(exc)}
    return {"error": "empty host snapshot"}


def binary_record(path):
    p = Path(path)
    return {
        "path": str(p),
        "exists": p.exists(),
        "bytes": p.stat().st_size if p.exists() else None,
        "sha256": sha256_file(p) if p.exists() else None,
        "mtime_utc": (
            _dt.datetime.fromtimestamp(p.stat().st_mtime, _dt.timezone.utc).isoformat()
            if p.exists()
            else None
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW))
    ap.add_argument("--m12", default=str(DEFAULT_BINARIES["m12"]))
    ap.add_argument("--m11-rebuild", default=str(DEFAULT_BINARIES["m11_rebuild"]))
    ap.add_argument("--pause-between-blocks", type=float, default=1.0)
    ap.add_argument("--pause-between-steps", type=float, default=0.2)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_absolute():
        raw_dir = (ROOT / raw_dir).resolve()
    binaries = {
        "m12": Path(args.m12).resolve(),
        "m11_rebuild": Path(args.m11_rebuild).resolve(),
    }
    for kind, path in binaries.items():
        if not path.exists():
            raise SystemExit("required %s binary not found: %s" % (kind, path))
    logs_dir = raw_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_record = {
        "protocol_version": "12.0",
        "runner": "benchmarks/ai/run_campaign_m12.py",
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "repo_root": str(ROOT),
        "raw_dir": str(raw_dir),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "binaries": {kind: binary_record(path) for kind, path in binaries.items()},
        "side_roles": {
            "m12": "current code (Iteration 5) + Protocol 12.0 harness_m12 timing",
            "m11_rebuild": (
                "clean-HEAD 6dbdac0 rebuild of the Protocol 11.0 release binary + "
                "frozen harness_m11 timing (control; source-equivalent rebuild of "
                "the lost original m11 binary)"
            ),
            "python_m5": "pinned unchanged python_baseline_m5.py reference",
        },
        "source_hashes": {
            str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
            for p in SOURCE_FILES
            if p.exists()
        },
        "runner_environment_note": (
            "NYXO children: PYTHONUTF8=1; OPENBLAS/OMP/NYXO_NUM_THREADS, RUSTFLAGS and "
            "RAYON_NUM_THREADS removed. Python reference child: PYTHONUTF8=1, "
            "OPENBLAS_NUM_THREADS=8, OMP_NUM_THREADS=8; NYXO_NUM_THREADS/RUSTFLAGS/"
            "RAYON_NUM_THREADS removed."
        ),
        "runner_environment": {
            "PYTHONUTF8": os.environ.get("PYTHONUTF8"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "NYXO_NUM_THREADS": os.environ.get("NYXO_NUM_THREADS"),
            "RUSTFLAGS": os.environ.get("RUSTFLAGS"),
            "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS"),
        },
        "block_orders": [
            " -> ".join(kind for kind, _ in steps) for steps in BLOCK_ORDERS
        ],
        "blocks": [],
    }

    failed = False
    try:
        for b_idx, steps in enumerate(BLOCK_ORDERS, start=1):
            block_rec = {
                "block": b_idx,
                "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "host_processes_before_block": host_snapshot(),
                "steps": [],
            }
            run_record["blocks"].append(block_rec)
            for s_idx, (kind, filename) in enumerate(steps, start=1):
                out_path = raw_dir / filename
                if out_path.exists():
                    out_path.unlink()
                log_path = logs_dir / (filename[:-5] + ".log")
                env = child_env(kind, os.environ)
                cmd = step_command(kind, out_path, binaries)
                t0 = time.monotonic()
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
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
                print(
                    "block %d step %d %-12s exit=%d %.2fs -> %s"
                    % (b_idx, s_idx, kind, proc.returncode, elapsed, filename),
                    flush=True,
                )
                if proc.returncode != 0 or not out_path.exists():
                    failed = True
                    log_tail = "\n".join((proc.stdout or "").splitlines()[-25:])
                    raise RuntimeError(
                        "campaign step failed: block %d %s (exit %d); log %s\n%s"
                        % (b_idx, kind, proc.returncode, log_path, log_tail)
                    )
                if args.pause_between_steps > 0:
                    time.sleep(args.pause_between_steps)
            block_rec["finished_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
            if b_idx < len(BLOCK_ORDERS) and args.pause_between_blocks > 0:
                time.sleep(args.pause_between_blocks)
    except Exception as exc:  # noqa: BLE001 - record failure in campaign_run.json
        run_record["error"] = str(exc)
        failed = True
    finally:
        run_record["finished_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        run_record["ok"] = not failed
        (raw_dir / "campaign_run.json").write_text(
            json.dumps(run_record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if failed:
        print("CAMPAIGN FAILED: %s" % run_record.get("error"), file=sys.stderr)
        return 1
    print("campaign complete: 12 raw files in %s" % raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
