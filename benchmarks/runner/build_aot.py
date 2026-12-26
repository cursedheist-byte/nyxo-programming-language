#!/usr/bin/env python3
"""Build ahead-of-time (AOT) binaries for the benchmark suites.

Runs `nyxo build --aot benchmarks/suites/<suite>/bench.nyx -o
benchmarks/build/aot/<suite>.exe` for every suite.  Suites outside the AOT
numeric subset are reported as skipped with the compiler diagnostic; they are
not benchmarked as AOT.  Compilation time is measured separately from run time
and written to benchmarks/build/aot_info.json together with the compiler used
and the SHA-256 of each produced binary.

Environment:
  NYXO        path to the nyxo executable (default: release build under
              CARGO_TARGET_DIR or target/)
  NYXO_CC     C compiler used by `nyxo build --aot`
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITES = ROOT / "benchmarks" / "suites"
BUILD = ROOT / "benchmarks" / "build"
AOT_DIR = BUILD / "aot"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_nyxo() -> str:
    if os.environ.get("NYXO"):
        return os.environ["NYXO"]
    target = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target:
        candidates.append(Path(target) / "x86_64-pc-windows-gnu" / "release" / "nyxo.exe")
        candidates.append(Path(target) / "release" / "nyxo.exe")
    candidates.append(ROOT / "target" / "release" / "nyxo.exe")
    for c in candidates:
        if c.exists():
            return str(c)
    found = shutil.which("nyxo")
    if found:
        return found
    raise SystemExit("no nyxo executable found; set NYXO")


def main():
    nyxo = find_nyxo()
    AOT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    cc = env.get("NYXO_CC")
    if cc and Path(cc).exists():
        env["PATH"] = str(Path(cc).resolve().parent) + os.pathsep + env.get("PATH", "")
    info = {
        "nyxo": nyxo,
        "nyxo_version": subprocess.run([nyxo, "--version"], capture_output=True, text=True).stdout.strip(),
        "cc": cc or shutil.which("x86_64-w64-mingw32-clang") or shutil.which("clang"),
        "aot_flags": ["-O3", "-march=native", "-std=gnu11", "-static"],
        "suites": {},
    }
    for suite in sorted(p for p in SUITES.iterdir() if p.is_dir()):
        name = suite.name
        out = AOT_DIR / f"{name}.exe"
        if out.exists():
            out.unlink()
        t0 = time.perf_counter()
        p = subprocess.run(
            [nyxo, "build", "--aot", str(suite / "bench.nyx"), "-o", str(out)],
            capture_output=True, text=True, env=env,
        )
        elapsed = time.perf_counter() - t0
        if p.returncode == 0 and out.exists():
            info["suites"][name] = {
                "supported": True,
                "binary": str(out),
                "sha256": sha256(out),
                "compile_seconds": elapsed,
            }
            print(f"aot built {name:22} ({elapsed:.2f}s)")
        else:
            msg = (p.stderr or p.stdout).strip().splitlines()
            reason = msg[0] if msg else f"exit {p.returncode}"
            info["suites"][name] = {"supported": False, "reason": reason, "compile_seconds": elapsed}
            print(f"aot skip  {name:22} {reason}")
    (BUILD / "aot_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    supported = sum(1 for v in info["suites"].values() if v["supported"])
    print(f"aot: {supported}/{len(info['suites'])} suites compiled")


if __name__ == "__main__":
    main()
