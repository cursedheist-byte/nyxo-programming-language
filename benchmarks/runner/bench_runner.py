#!/usr/bin/env python3
"""Four-language NYXO benchmark runner.

Every in-process suite prints two lines:

    CHECKSUM <value>
    ELAPSED_NS <integer nanoseconds>

The runner starts a fresh process per run, discards warmup runs, verifies that
every language produced the same checksum, and aggregates the self-timed
workload durations.  Startup programs are timed externally (whole process wall
clock) because they have no workload to time from inside.

Runs are interleaved: repetition `r` executes every selected language once
before repetition `r + 1` starts.  This keeps slow machine drift (background
load, thermal state) spread evenly across languages instead of letting it
land on whichever language happened to run last.

Raw per-run samples are written as JSON; summaries are written as JSON and CSV.
Nothing is rounded before it is stored.

Optional language `nyxo-aot` runs the ahead-of-time compiled binaries produced
by `nyxo build --aot` (see benchmarks/runner/build_aot.py); it is only valid
for suites inside the AOT numeric subset and is not measured for startup.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITES_DIR = ROOT / "benchmarks" / "suites"
STARTUP_DIR = ROOT / "benchmarks" / "startup"
BUILD_DIR = ROOT / "benchmarks" / "build"
RESULTS_DIR = ROOT / "benchmarks" / "results"
LANGS = ("nyxo", "python", "cpp", "rust")
OPTIONAL_LANGS = ("nyxo-aot", "nyxo-base")
ALL_LANGS = LANGS + OPTIONAL_LANGS


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(sorted_vals, p):
    """Nearest-rank percentile (p in 0..100)."""
    if not sorted_vals:
        return float("nan")
    k = max(1, math.ceil(p / 100.0 * len(sorted_vals)))
    return sorted_vals[min(k, len(sorted_vals)) - 1]


def summarize(samples):
    s = sorted(samples)
    n = len(s)
    mean = statistics.fmean(s)
    return {
        "n": n,
        "median": statistics.median(s),
        "mean": mean,
        "min": s[0],
        "max": s[-1],
        "stdev": statistics.stdev(s) if n > 1 else 0.0,
        "p95": percentile(s, 95),
    }


def parse_output(text):
    checksum = None
    elapsed = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("CHECKSUM "):
            checksum = line[len("CHECKSUM "):].strip()
        elif line.startswith("ELAPSED_NS "):
            elapsed = int(line[len("ELAPSED_NS "):].strip())
    return checksum, elapsed


class Runner:
    def __init__(self, args):
        self.args = args
        self.nyxo = Path(args.nyxo).resolve()
        self.nyxo_base = Path(args.nyxo_base).resolve()
        self.python = Path(args.python).resolve()
        self.cpp_dir = BUILD_DIR / "cpp"
        self.rust_dir = BUILD_DIR / "rust"
        self.aot_dir = BUILD_DIR / "aot"
        self.tmp = BUILD_DIR / "tmp"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.timeout = args.timeout
        self.nyxo_args = [x for x in args.nyxo_args.split() if x]

    def command(self, lang, kind, name):
        if kind == "suite":
            d = SUITES_DIR / name
            if lang == "nyxo":
                return [str(self.nyxo), "run", *self.nyxo_args, str(d / "bench.nyx")]
            if lang == "nyxo-base":
                return [str(self.nyxo_base), "run", str(d / "bench.nyx")]
            if lang == "nyxo-aot":
                return [str(self.aot_dir / f"{name}.exe")]
            if lang == "python":
                return [str(self.python), str(d / "bench.py")]
            if lang == "cpp":
                return [str(self.cpp_dir / f"{name}.exe")]
            return [str(self.rust_dir / f"{name}.exe")]
        # startup
        if lang == "nyxo":
            return [str(self.nyxo), "run", *self.nyxo_args, str(STARTUP_DIR / f"{name}.nyx")]
        if lang == "nyxo-base":
            return [str(self.nyxo_base), "run", str(STARTUP_DIR / f"{name}.nyx")]
        if lang == "python":
            return [str(self.python), str(STARTUP_DIR / f"{name}.py")]
        if lang == "cpp":
            return [str(BUILD_DIR / "startup" / f"{name}_cpp.exe")]
        return [str(BUILD_DIR / "startup" / f"{name}_rs.exe")]

    def run_once(self, cmd):
        t0 = time.perf_counter_ns()
        try:
            p = subprocess.run(
                cmd, cwd=str(self.tmp), capture_output=True, text=True,
                timeout=self.timeout, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timeout after {self.timeout}s", "wall_ns": None}
        wall = time.perf_counter_ns() - t0
        if p.returncode != 0:
            return {"ok": False, "error": f"exit {p.returncode}: {p.stderr.strip()[:400]}", "wall_ns": wall}
        return {"ok": True, "stdout": p.stdout, "stderr": p.stderr, "wall_ns": wall}

    def run_suite(self, name, langs):
        cmds = {}
        for lang in langs:
            cmd = self.command(lang, "suite", name)
            if not Path(cmd[0]).exists():
                raise SystemExit(f"missing executable for {lang}/{name}: {cmd[0]}")
            cmds[lang] = cmd
        # Warm every language before the first measured repetition.
        for _ in range(self.args.warmups):
            for lang in langs:
                r = self.run_once(cmds[lang])
                if not r["ok"]:
                    raise SystemExit(f"warmup failed {lang}/{name}: {r['error']}")
        samples = {lang: [] for lang in langs}
        walls = {lang: [] for lang in langs}
        checksums = {lang: set() for lang in langs}
        # Interleave languages per repetition so machine drift is shared.
        for _ in range(self.args.runs):
            for lang in langs:
                r = self.run_once(cmds[lang])
                if not r["ok"]:
                    raise SystemExit(f"run failed {lang}/{name}: {r['error']}")
                c, e = parse_output(r["stdout"])
                if c is None or e is None:
                    raise SystemExit(f"bad output {lang}/{name}: {r['stdout']!r}")
                checksums[lang].add(c)
                samples[lang].append(e)
                walls[lang].append(r["wall_ns"])
        out = {}
        for lang in langs:
            if len(checksums[lang]) != 1:
                raise SystemExit(f"unstable checksum {lang}/{name}: {checksums[lang]}")
            out[lang] = {
                "checksum": next(iter(checksums[lang])),
                "elapsed_ns": samples[lang],
                "wall_ns": walls[lang],
                "elapsed_summary": summarize(samples[lang]),
                "wall_summary": summarize(walls[lang]),
                "command": cmds[lang],
            }
        cs = {v["checksum"] for v in out.values()}
        if len(cs) != 1:
            raise SystemExit(f"checksum mismatch in {name}: " + ", ".join(f"{k}={v['checksum']}" for k, v in out.items()))
        return out

    def run_startup(self, name, langs):
        cmds = {}
        for lang in langs:
            cmd = self.command(lang, "startup", name)
            if not Path(cmd[0]).exists():
                raise SystemExit(f"missing executable for startup {lang}/{name}: {cmd[0]}")
            cmds[lang] = cmd
        for _ in range(self.args.warmups):
            for lang in langs:
                r = self.run_once(cmds[lang])
                if not r["ok"]:
                    raise SystemExit(f"startup warmup failed {lang}/{name}: {r['error']}")
        walls = {lang: [] for lang in langs}
        for _ in range(self.args.runs):
            for lang in langs:
                r = self.run_once(cmds[lang])
                if not r["ok"]:
                    raise SystemExit(f"startup run failed {lang}/{name}: {r['error']}")
                walls[lang].append(r["wall_ns"])
        out = {}
        for lang in langs:
            out[lang] = {
                "wall_ns": walls[lang],
                "wall_summary": summarize(walls[lang]),
                "command": cmds[lang],
            }
        return out


def build_startup_binaries():
    """Compile the C++/Rust startup programs if their binaries are missing."""
    cpp_dir = BUILD_DIR / "startup"
    cpp_dir.mkdir(parents=True, exist_ok=True)
    info_path = BUILD_DIR / "build_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    cxx = info.get("cxx") or os.environ.get("NYXO_CXX") or shutil.which("x86_64-w64-mingw32-clang++")
    rustc = info.get("rustc") or os.environ.get("RUSTC") or shutil.which("rustc")
    cxx_flags = info.get("cxx_flags", ["-O3", "-march=native", "-std=c++20", "-static"])
    rust_flags = info.get("rust_flags", ["-C", "opt-level=3", "-C", "target-cpu=native", "-C", "lto=thin"])
    env = dict(os.environ)
    if cxx:
        env["PATH"] = str(Path(cxx).resolve().parent) + os.pathsep + env.get("PATH", "")
    for name in ("empty", "imports"):
        cpp_out = cpp_dir / f"{name}_cpp.exe"
        rs_out = cpp_dir / f"{name}_rs.exe"
        if not cpp_out.exists() and cxx:
            subprocess.run([cxx, *cxx_flags, str(STARTUP_DIR / f"{name}.cpp"), "-o", str(cpp_out)], check=True, env=env)
        if not rs_out.exists() and rustc:
            subprocess.run([rustc, *rust_flags, str(STARTUP_DIR / f"{name}.rs"), "-o", str(rs_out)], check=True)
    return cpp_dir


def collect_environment(args):
    info = {}
    info_path = BUILD_DIR / "build_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    aot_info_path = BUILD_DIR / "aot_info.json"
    aot_info = json.loads(aot_info_path.read_text(encoding="utf-8")) if aot_info_path.exists() else {}
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version,
        "python_executable": str(Path(sys.executable).resolve()),
        "nyxo_executable": str(Path(args.nyxo).resolve()),
        "nyxo_sha256": sha256(Path(args.nyxo)) if Path(args.nyxo).exists() else None,
        "nyxo_args": args.nyxo_args,
        "nyxo_base_executable": str(Path(args.nyxo_base).resolve()),
        "nyxo_base_sha256": sha256(Path(args.nyxo_base)) if Path(args.nyxo_base).exists() else None,
        "nyxo_version_output": subprocess.run([args.nyxo, "--version"], capture_output=True, text=True).stdout.strip(),
        "runs": args.runs,
        "warmups": args.warmups,
        "timeout_seconds": args.timeout,
        "interleaved": True,
        "cxx": info.get("cxx"),
        "cxx_version": info.get("cxx_version"),
        "cxx_flags": info.get("cxx_flags"),
        "rustc": info.get("rustc"),
        "rustc_version": info.get("rustc_version"),
        "rust_flags": info.get("rust_flags"),
        "aot": aot_info,
        "note": "In-process suites time only the workload with each language's monotonic clock; "
                "startup programs are timed externally (process wall clock). Repetitions are "
                "interleaved across languages to spread machine drift evenly.",
    }
    return env


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="result set name, e.g. baseline-0.1.0")
    ap.add_argument("--nyxo", default=str(ROOT / "benchmarks" / "baselines" / "nyxo-0.1.0-original.exe"))
    ap.add_argument("--nyxo-args", default="", help="extra arguments passed to `nyxo run`, e.g. '--tier 2'")
    ap.add_argument("--nyxo-base", default=str(ROOT / "benchmarks" / "baselines" / "nyxo-0.1.0-original.exe"),
                    help="original 0.1.0 binary for same-session baseline comparison (language `nyxo-base`)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--runs", type=int, default=25)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--suites", default="", help="comma-separated subset; default all")
    ap.add_argument("--skip-startup", action="store_true")
    args = ap.parse_args()
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    for l in langs:
        if l not in ALL_LANGS:
            raise SystemExit(f"unknown language {l}")

    build_startup_binaries()
    runner = Runner(args)
    out_dir = RESULTS_DIR / "raw" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    env = collect_environment(args)
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")

    suite_names = sorted(p.name for p in SUITES_DIR.iterdir() if p.is_dir())
    if args.suites:
        wanted = [x.strip() for x in args.suites.split(",") if x.strip()]
        suite_names = [s for s in suite_names if s in wanted]

    inprocess = {}
    for name in suite_names:
        suite_langs = list(langs)
        if "nyxo-aot" in suite_langs and not (BUILD_DIR / "aot" / f"{name}.exe").exists():
            print(f"[suite] {name:22} skipping nyxo-aot (not built: outside the AOT subset)", flush=True)
            suite_langs.remove("nyxo-aot")
        t0 = time.perf_counter()
        res = runner.run_suite(name, suite_langs)
        inprocess[name] = res
        parts = " ".join(f"{l}={res[l]['elapsed_summary']['median']/1e6:.3f}ms" for l in suite_langs)
        print(f"[suite] {name:22} checksum={next(iter(res.values()))['checksum']} {parts} ({time.perf_counter()-t0:.1f}s)", flush=True)
        # Persist after every suite so a crash never loses completed data.
        (out_dir / "inprocess_raw.json").write_text(json.dumps(inprocess, indent=2) + "\n", encoding="utf-8")

    startup = {}
    if not args.skip_startup:
        startup_langs = [l for l in langs if l in LANGS or l == "nyxo-base"]
        for name in ("empty", "imports"):
            res = runner.run_startup(name, startup_langs)
            startup[name] = res
            parts = " ".join(f"{l}={res[l]['wall_summary']['median']/1e6:.3f}ms" for l in startup_langs)
            print(f"[startup] {name:20} {parts}", flush=True)
            (out_dir / "startup_raw.json").write_text(json.dumps(startup, indent=2) + "\n", encoding="utf-8")

    # Summaries
    rows = []
    for name, res in inprocess.items():
        for lang in langs:
            if lang not in res:
                continue
            s = res[lang]["elapsed_summary"]
            rows.append({
                "suite": name, "language": lang, "checksum": res[lang]["checksum"],
                "n": s["n"], "median_ns": s["median"], "mean_ns": s["mean"], "min_ns": s["min"],
                "max_ns": s["max"], "stdev_ns": s["stdev"], "p95_ns": s["p95"],
                "median_ms": s["median"] / 1e6,
            })
    fields = ["suite", "language", "checksum", "n", "median_ns", "mean_ns", "min_ns", "max_ns", "stdev_ns", "p95_ns", "median_ms"]
    write_csv(out_dir / "inprocess_summary.csv", rows, fields)
    (out_dir / "inprocess_summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    srows = []
    for name, res in startup.items():
        for lang in res:
            s = res[lang]["wall_summary"]
            srows.append({
                "program": name, "language": lang, "n": s["n"], "median_ns": s["median"], "mean_ns": s["mean"],
                "min_ns": s["min"], "max_ns": s["max"], "stdev_ns": s["stdev"], "p95_ns": s["p95"],
                "median_ms": s["median"] / 1e6,
            })
    sfields = ["program", "language", "n", "median_ns", "mean_ns", "min_ns", "max_ns", "stdev_ns", "p95_ns", "median_ms"]
    write_csv(out_dir / "startup_summary.csv", srows, sfields)
    (out_dir / "startup_summary.json").write_text(json.dumps(srows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote results to {out_dir}")


if __name__ == "__main__":
    main()
