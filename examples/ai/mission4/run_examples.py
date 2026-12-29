#!/usr/bin/env python3
"""Run the six Mission 4 NYXO AI examples and record their results.

Usage (from anywhere):
    python examples/ai/mission4/run_examples.py --bin E:/nyxo-target/.../nyxo.exe

By default the binary is taken from $NYXO_BIN, then the release/debug cargo
target directory (E:/nyxo-target/x86_64-pc-windows-gnu), then target/.
The examples are executed from the repository root because they write scratch
artifacts under `.tmp/mission4/` and print deterministic result lines.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE / "results"

EXAMPLES = [
    ("A", "a_classification.nyx", "Tabular classification (CSV, four-line workflow, checkpoint)"),
    ("B", "b_regression.nyx", "Regression (CSV/arrays, MSE/Huber/MAE, checkpoint)"),
    ("C", "c_image_classification.nyx", "Image classification (PNG folders, vision, Conv2D)"),
    ("D", "d_transformer_lm.nyx", "Tiny transformer LM (from_text, TransformerBlock, generation)"),
    ("E", "e_finetune_lora.nyx", "LoRA fine-tuning (frozen base, adapter, merge/save/load)"),
    ("F", "f_inference.nyx", "Inference (load_model, predict/proba/batch, CLI entry point)"),
]


def find_bin(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("NYXO_BIN")
    if env:
        candidates.append(Path(env))
    candidates += [
        Path("E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe"),
        Path("E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"),
        ROOT / "target" / "release" / "nyxo.exe",
        ROOT / "target" / "debug" / "nyxo.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise SystemExit("no nyxo binary found; pass --bin or set NYXO_BIN")


def run(cmd: list[str], cwd: Path) -> dict:
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=600)
    secs = time.perf_counter() - start
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "seconds": round(secs, 3),
        "stdout": proc.stdout.replace("\r\n", "\n"),
        "stderr": proc.stderr.replace("\r\n", "\n"),
    }


def git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=20
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=None, help="path to nyxo executable")
    ap.add_argument("--no-write", action="store_true", help="do not update results files")
    args = ap.parse_args()
    nyxo = find_bin(args.bin).resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Fresh scratch directory so every example starts from its own generated data.
    scratch = ROOT / ".tmp" / "mission4"
    if scratch.exists():
        import shutil

        shutil.rmtree(scratch)

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": git_head(),
        "binary": str(nyxo),
        "binary_bytes": nyxo.stat().st_size,
        "binary_mtime_utc": datetime.fromtimestamp(nyxo.stat().st_mtime, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "examples": [],
        "cli_infer": [],
    }

    ok_all = True
    for letter, rel, desc in EXAMPLES:
        entry = run([str(nyxo), "run", f"examples/ai/mission4/{rel}"], ROOT)
        lines = [ln for ln in entry["stdout"].splitlines() if ln.strip()]
        tail_ok = any(ln.strip() == f"{letter}_OK True" for ln in lines)
        entry.update(
            {
                "example": letter,
                "file": f"examples/ai/mission4/{rel}",
                "description": desc,
                "ok": entry["returncode"] == 0 and tail_ok,
                "key_lines": lines,
            }
        )
        if entry["returncode"] != 0 or not tail_ok:
            ok_all = False
        report["examples"].append(entry)
        print(
            f"[{letter}] exit={entry['returncode']} {entry['seconds']:.3f}s "
            f"ok={entry['ok']} lines={len(lines)}"
        )
        if not entry["ok"]:
            sys.stderr.write(entry["stderr"] + "\n" + entry["stdout"] + "\n")

    # CLI inference: real `nyxo ai infer` invocations against the saved model.
    for label, value, expected in [("positive", "0.8,0.9", "1"), ("negative", "-0.9,-0.8", "0")]:
        entry = run(
            [
                str(nyxo),
                "ai",
                "infer",
                "examples/ai/mission4/f_inference.nyx",
                "--input",
                value,
                "--checkpoint",
                ".tmp/mission4/f_model.nyxk",
                "--quiet",
            ],
            ROOT,
        )
        out_lines = [ln for ln in entry["stdout"].splitlines() if ln.strip()]
        last = out_lines[-1].strip() if out_lines else ""
        entry.update(
            {
                "label": label,
                "input": value,
                "expected": expected,
                "result_line": last,
                "ok": entry["returncode"] == 0 and last == expected,
            }
        )
        if not entry["ok"]:
            ok_all = False
        report["cli_infer"].append(entry)
        print(
            f"[cli infer {label}] exit={entry['returncode']} {entry['seconds']:.3f}s "
            f"result={last!r} ok={entry['ok']}"
        )

    report["ok"] = ok_all
    if not args.no_write:
        (RESULTS / "examples_m4_results.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        md = [
            "# Mission 4 example run results",
            "",
            f"- Generated (UTC): {report['generated_utc']}",
            f"- Git commit: `{report['git_head']}`",
            f"- Binary: `{report['binary']}` ({report['binary_bytes']} bytes)",
            f"- Host: {report['host']['platform']} / {report['host']['machine']}",
            "",
            "| Example | Script | Exit | Seconds | OK |",
            "|---|---|---:|---:|---|",
        ]
        for e in report["examples"]:
            md.append(
                f"| {e['example']} | `{e['file']}` | {e['returncode']} | {e['seconds']} | {e['ok']} |"
            )
        md += ["", "| CLI infer input | Expected | Result | Exit | Seconds | OK |", "|---|---|---|---:|---:|---|"]
        for c in report["cli_infer"]:
            md.append(
                f"| `{c['input']}` | {c['expected']} | {c['result_line']} |"
                f" {c['returncode']} | {c['seconds']} | {c['ok']} |"
            )
        md += ["", f"Overall: **{'PASS' if ok_all else 'FAIL'}**", "", "## Recorded stdout", ""]
        for e in report["examples"]:
            md += [f"### Example {e['example']}: {e['description']}", "", "```text"]
            md += e["key_lines"]
            md += ["```", ""]
        (RESULTS / "EXAMPLES_M4_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("OVERALL", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
