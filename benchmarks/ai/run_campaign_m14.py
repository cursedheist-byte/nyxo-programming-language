#!/usr/bin/env python3
"""Run the Protocol 14.0 three-way ABBA verification campaign.

Executes eight blocks.  Each block runs two NYXO measurement sides and the
pinned, unchanged Protocol 5.0 Python reference generator:

    block1: m14 -> m13_control -> python_m5
    block2: python_m5 -> m13_control -> m14
    block3: m14 -> m13_control -> python_m5
    block4: python_m5 -> m13_control -> m14
    block5: m14 -> m13_control -> python_m5
    block6: python_m5 -> m13_control -> m14
    block7: m14 -> m13_control -> python_m5
    block8: python_m5 -> m13_control -> m14

Sides:
    m14          current code (Iteration 7) + Protocol 14.0 harness_m14 timing
    m13_control  frozen Protocol 13.0 primary binary (exact SHA-256 recorded in
                 Protocol 13.0 results) + frozen harness_m13 timing, used as the
                 unchanged Iteration 6 control
    python_m5    pinned python_baseline_m5.py (unchanged since Protocol 5.0)

Each NYXO child runs with `--only m5 --out <block file>`; the Python child
runs `python_baseline_m5.py --out <block file>`.  Raw files, per-step logs,
host process snapshots and binary/source hashes are written under
``benchmarks/ai/results/raw_m14/``.  No frozen Protocol 13.0 or earlier file is
read for writing or modified.  The timing code in harness_m14 is unchanged
from harness_m13/harness_m12/harness_m11/harness_m10/harness_m9/harness_m8/harness_m7, so
the m14 vs m13_control contrast isolates the Iteration 7 code changes under
identical timing methodology.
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
DEFAULT_RAW = HERE / "results" / "raw_m14"
DEFAULT_BINARIES = {
    "m14": Path(r"E:\nyxo-target\scratch_objective\nyx_ai_bench_m14_frozen.exe"),
    "m13_control": Path(
        r"E:\nyxo-target\scratch_objective\nyx_ai_bench_m13_frozen.exe"
    ),
}
NYXO_SIDES = ("m14", "m13_control")

BLOCK_ORDERS = [
    [
        ("m14", "block1_m14.json"),
        ("m13_control", "block1_m13_control.json"),
        ("python_m5", "block1_python_m5.json"),
    ],
    [
        ("python_m5", "block2_python_m5.json"),
        ("m13_control", "block2_m13_control.json"),
        ("m14", "block2_m14.json"),
    ],
    [
        ("m14", "block3_m14.json"),
        ("m13_control", "block3_m13_control.json"),
        ("python_m5", "block3_python_m5.json"),
    ],
    [
        ("python_m5", "block4_python_m5.json"),
        ("m13_control", "block4_m13_control.json"),
        ("m14", "block4_m14.json"),
    ],
    [
        ("m14", "block5_m14.json"),
        ("m13_control", "block5_m13_control.json"),
        ("python_m5", "block5_python_m5.json"),
    ],
    [
        ("python_m5", "block6_python_m5.json"),
        ("m13_control", "block6_m13_control.json"),
        ("m14", "block6_m14.json"),
    ],
    [
        ("m14", "block7_m14.json"),
        ("m13_control", "block7_m13_control.json"),
        ("python_m5", "block7_python_m5.json"),
    ],
    [
        ("python_m5", "block8_python_m5.json"),
        ("m13_control", "block8_m13_control.json"),
        ("m14", "block8_m14.json"),
    ]
]

SOURCE_FILES = [
    HERE / "benchmark_protocol_m14.json",
    HERE / "run_campaign_m14.py",
    HERE / "compare_results_m14.py",
    HERE / "python_baseline_m5.py",
    HERE / "benchmark_protocol_m13.json",
    HERE / "harness_m14" / "Cargo.toml",
    HERE / "harness_m14" / "src" / "main.rs",
    HERE / "harness_m14" / "src" / "m5.rs",
    HERE / "harness_m14" / "src" / "common.rs",
    HERE / "harness_m13" / "Cargo.toml",
    HERE / "harness_m13" / "src" / "main.rs",
    HERE / "harness_m13" / "src" / "m5.rs",
    HERE / "harness_m13" / "src" / "common.rs",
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
    ap.add_argument("--m14", default=str(DEFAULT_BINARIES["m14"]))
    ap.add_argument("--m13-control", default=str(DEFAULT_BINARIES["m13_control"]))
    ap.add_argument("--pause-between-blocks", type=float, default=1.0)
    ap.add_argument("--pause-between-steps", type=float, default=0.2)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_absolute():
        raw_dir = (ROOT / raw_dir).resolve()
    binaries = {
        "m14": Path(args.m14).resolve(),
        "m13_control": Path(args.m13_control).resolve(),
    }
    for kind, path in binaries.items():
        if not path.exists():
            raise SystemExit("required %s binary not found: %s" % (kind, path))
    logs_dir = raw_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_record = {
        "protocol_version": "14.0",
        "runner": "benchmarks/ai/run_campaign_m14.py",
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "repo_root": str(ROOT),
        "raw_dir": str(raw_dir),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "binaries": {kind: binary_record(path) for kind, path in binaries.items()},
        "side_roles": {
            "m14": "current code (Iteration 7) + Protocol 14.0 harness_m14 timing",
            "m13_control": (
                "frozen Protocol 13.0 primary binary + frozen harness_m13 timing "
                "(exact Iteration 6 control, not rebuilt)"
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
    print("campaign complete: 24 raw files in %s" % raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
