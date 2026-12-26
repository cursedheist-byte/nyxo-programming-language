#!/usr/bin/env python3
"""Build the C++ and Rust benchmark binaries for every suite.

Outputs go to benchmarks/build/{cpp,rust}/<suite>.exe.  The exact compiler
commands and versions are written to benchmarks/build/build_info.json so the
report can cite them.  Python and NYXO need no build step.

Environment overrides:
  NYXO_CXX   path to the C++ compiler (default: x86_64-w64-mingw32-clang++ on PATH)
  RUSTC      path to rustc (default: rustc on PATH)
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITES = ROOT / "benchmarks" / "suites"
BUILD = ROOT / "benchmarks" / "build"

CXX_FLAGS = ["-O3", "-march=native", "-std=c++20", "-static", "-fno-exceptions", "-fno-rtti"]
RUST_FLAGS = ["-C", "opt-level=3", "-C", "target-cpu=native", "-C", "lto=thin", "-C", "codegen-units=1"]


def run(cmd, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.stderr.write("FAILED: " + " ".join(cmd) + "\n" + p.stdout + p.stderr + "\n")
        raise SystemExit(1)
    return p.stdout.strip()


def main():
    cxx = os.environ.get("NYXO_CXX") or shutil.which("x86_64-w64-mingw32-clang++") or shutil.which("clang++")
    rustc = os.environ.get("RUSTC") or shutil.which("rustc")
    if not cxx:
        raise SystemExit("no C++ compiler found; set NYXO_CXX")
    if not rustc:
        raise SystemExit("no rustc found; set RUSTC")
    env = dict(os.environ)
    cxx_dir = str(Path(cxx).resolve().parent)
    env["PATH"] = cxx_dir + os.pathsep + env.get("PATH", "")
    # rustc drives the GNU linker; keep the llvm-mingw directory out of its PATH
    # so its `x86_64-w64-mingw32-gcc` shim is not shadowed by the clang wrapper.
    rust_env = dict(os.environ)

    (BUILD / "cpp").mkdir(parents=True, exist_ok=True)
    (BUILD / "rust").mkdir(parents=True, exist_ok=True)
    info = {
        "cxx": cxx,
        "cxx_version": run([cxx, "--version"], env).splitlines()[0],
        "cxx_flags": CXX_FLAGS,
        "rustc": rustc,
        "rustc_version": run([rustc, "--version"], rust_env),
        "rust_flags": RUST_FLAGS,
        "binaries": {},
    }
    for suite in sorted(p for p in SUITES.iterdir() if p.is_dir()):
        name = suite.name
        cpp_src = suite / "bench.cpp"
        rs_src = suite / "bench.rs"
        cpp_out = BUILD / "cpp" / f"{name}.exe"
        rs_out = BUILD / "rust" / f"{name}.exe"
        run([cxx, *CXX_FLAGS, str(cpp_src), "-o", str(cpp_out)], env)
        run([rustc, *RUST_FLAGS, str(rs_src), "-o", str(rs_out)], rust_env)
        info["binaries"][name] = {"cpp": str(cpp_out), "rust": str(rs_out)}
        print(f"built {name}")
    (BUILD / "build_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
