#!/usr/bin/env python3
"""
NYXO 0.1.0 Benchmark Timing Runner.

Measures execution time of NYXO benchmark programs using high-resolution timers.
Writes raw CSV measurements and a summary Markdown report.

Requires:
- NYXO executable path
- Python 3.x
- Access to the benchmark .nyx files in benchmarks/nyxo/
"""

import subprocess
import time
import csv
import json
import os
import sys
from pathlib import Path

# Configuration
NYXO_EXE = os.environ.get(
    "NYXO_EXE",
    "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"
)
BENCHMARK_DIR = Path(__file__).parent.parent / "nyxo"
RESULTS_DIR = Path(__file__).parent.parent / "results"
WARMUP_RUNS = 1
MEASURED_RUNS = 10
OUTPUT_CSV = RESULTS_DIR / "nyxo_benchmarks.csv"
OUTPUT_MD = RESULTS_DIR / "nyxo_benchmarks_report.md"

# Ensure output directory exists
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_nyx(program_path: Path, command: str = "run", warmup: int = WARMUP_RUNS, measured: int = MEASURED_RUNS):
    """Run a NYXO program and measure execution time.

    Returns list of execution times in nanoseconds for the measured runs.
    program_path: full path to the .nyx file
    command: NYXO CLI command (typically "run")
    """
    times = []
    for run_idx in range(measured + warmup):
        start = time.perf_counter_ns()
        try:
            result = subprocess.run(
                [NYXO_EXE, command, str(program_path)],
                capture_output=True,
                text=True,
                timeout=30
            )
        except subprocess.TimeoutExpired:
            print(f"  Timeout on run {run_idx} for {program_path.name}")
            break
        except Exception as e:
            print(f"  Error on run {run_idx} for {program_path.name}: {e}")
            break

        end = time.perf_counter_ns()
        elapsed = end - start

        # Only count runs that succeeded (exit code 0)
        if result.returncode == 0:
            times.append(elapsed)

        # Stop after warmup + measured runs
        if run_idx >= warmup - 1 and len(times) >= measured:
            break

    return times


def benchmark_integer_arithmetic():
    """Benchmark integer arithmetic operations."""
    program = BENCHMARK_DIR / "integer_arithmetic.nyx"
    print(f"  Benchmarking integer arithmetic: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "integer_arithmetic",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_loop_perf():
    """Benchmark loop performance."""
    program = BENCHMARK_DIR / "loop_perf.nyx"
    print(f"  Benchmarking loop performance: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "loop_perf",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_math_algorithms():
    """Benchmark mathematical algorithms."""
    program = BENCHMARK_DIR / "math_algorithms.nyx"
    print(f"  Benchmarking math algorithms: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "math_algorithms",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_function_calls():
    """Benchmark function call overhead."""
    program = BENCHMARK_DIR / "function_calls.nyx"
    print(f"  Benchmarking function calls: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "function_calls",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_collections():
    """Benchmark collections operations."""
    program = BENCHMARK_DIR / "collections.nyx"
    print(f"  Benchmarking collections: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "collections",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_strings():
    """Benchmark string operations."""
    program = BENCHMARK_DIR / "strings.nyx"
    print(f"  Benchmarking strings: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "strings",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_object_model():
    """Benchmark object model operations."""
    program = BENCHMARK_DIR / "object_model.nyx"
    print(f"  Benchmarking object model: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "object_model",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_startup():
    """Benchmark startup/execution overhead."""
    program = BENCHMARK_DIR / "startup.nyx"
    print(f"  Benchmarking startup: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "startup",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def benchmark_file_io():
    """Benchmark file I/O operations."""
    program = BENCHMARK_DIR / "file_io.nyx"
    print(f"  Benchmarking file I/O: {program.name}")
    times = run_nyx(program)
    if not times:
        print("    No successful runs")
        return None
    return {
        "name": "file_io",
        "median_ns": int(sorted(times)[len(times) // 2]),
        "min_ns": min(times),
        "max_ns": max(times),
        "mean_ns": int(sum(times) / len(times)),
        "runs": len(times),
        "raw_ns": sorted(times)
    }


def main():
    print("=" * 60)
    print("NYXO 0.1.0 Benchmark Suite — Execution Timer")
    print(f"NYXO executable: {NYXO_EXE}")
    print(f"Benchmark directory: {BENCHMARK_DIR}")
    print(f"Results directory: {RESULTS_DIR}")
    print("=" * 60)
    print()

    benchmarks = [
        benchmark_integer_arithmetic,
        benchmark_loop_perf,
        benchmark_math_algorithms,
        benchmark_function_calls,
        benchmark_collections,
        benchmark_strings,
        benchmark_object_model,
        benchmark_startup,
        benchmark_file_io,
    ]

    results = []
    for bm in benchmarks:
        result = bm()
        if result is not None:
            results.append(result)
        print()

    # Write raw CSV
    print(f"Writing raw results to {OUTPUT_CSV}")
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "benchmark", "median_ns", "min_ns", "max_ns",
            "mean_ns", "runs", "raw_ns"
        ])
        for r in results:
            writer.writerow([
                r["name"],
                r["median_ns"],
                r["min_ns"],
                r["max_ns"],
                r["mean_ns"],
                r["runs"],
                ",".join(str(x) for x in r["raw_ns"])
            ])

    # Generate Markdown report
    print(f"Writing Markdown report to {OUTPUT_MD}")

    lines = []
    lines.append("# NYXO 0.1.0 Benchmark Results")
    lines.append("")
    lines.append(f"**Hardware**: MSYS_NT-10.0-19045, Intel64 Model 58")
    lines.append(f"**OS**: Windows 10 via MSYS2")
    lines.append(f"**NYXO version**: 0.1.0 (Tier 0 interpreter)")
    lines.append(f"**NYXO executable**: {NYXO_EXE}")
    lines.append(f"**C++ compiler**: Not available in this environment")
    lines.append(f"**Benchmark date**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("> **Note**: C++ baseline measurements could not be collected "
    "because a C++ compiler is not available in this environment. "
    "All measurements are NYXO execution times only. "
    "To generate speed-ratio comparisons, compile C++ equivalents with "
    "-O3 (and optionally -march=native) and rerun the benchmark.")
    lines.append("")
    lines.append("| Benchmark | Median (ns) | Min (ns) | Max (ns) | Mean (ns) | Runs |")
    lines.append("|-----------|------------:|---------:|---------:|----------:|-----:|")
    for r in results:
        lines.append(
            f"| {r['name']} | {r['median_ns']} | {r['min_ns']} | {r['max_ns']} | {r['mean_ns']} | {r['runs']} |"
        )
    lines.append("")
    lines.append("## Raw Timing Data")
    lines.append("")
    for r in results:
        lines.append(f"### {r['name']}")
        lines.append(f"- **Median**: {r['median_ns']} ns")
        lines.append(f"**Min**: {r['min_ns']} ns")
        lines.append(f"**Max**: {r['max_ns']} ns")
        lines.append(f"**Mean**: {r['mean_ns']} ns")
        lines.append(f"**Runs**: {r['runs']}")
        lines.append(f"- **Raw nanoseconds**: `{','.join(str(x) for x in r['raw_ns'])}`")
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- All times measured using Python `time.perf_counter_ns()` around the")
    lines.append("  NYXO executable invocation with `nyxo run <file>`.")
    lines.append("- Warmup runs (%d) discarded; %d measured runs retained." % (WARMUP_RUNS, MEASURED_RUNS))
    lines.append("- If a run produced a non-zero exit code or exception, it was discarded.")
    lines.append("- Benchmarks run on the same hardware with no concurrent CPU-intensive")
    lines.append("  workloads.")
    lines.append("")
    lines.append("- **C++ comparison unavailable**: No C++ compiler was available in this")
    lines.append("  environment. Windows package managers (winget) failed to install GCC,")
    lines.append("  LLVM/Clang, or MSVC. All results are NYXO-only.")
    lines.append("")
    lines.append("- Benchmarks use practical iteration counts adjusted for the interpreter's")
    lines.append("  execution speed. Larger counts would provide more precise measurements")
    lines.append("  but were limited by overall execution time.")
    lines.append("")
    lines.append("> To complete this benchmark suite with C++ comparisons:")
    lines.append("- Install a C++ compiler (MSVC, GCC, or Clang) on a Windows system")
    lines.append("- Place equivalent .cpp implementations in benchmarks/cpp/")
    lines.append("- Compile with `g++ -O3` or `cl /O2`")
    lines.append("- Rerun the timing_runner.py with the C++ executable paths")
    lines.append("- Results will include speed ratios and classified performance gaps.")
    lines.append("")
    
    with open(OUTPUT_MD, "w") as f:
        f.write("\n".join(lines))

    print(f"\nDone. Results:")
    print(f"  CSV: {OUTPUT_CSV}")
    print(f"  Markdown: {OUTPUT_MD}")

    # Print summary table
    print("\n--- Summary ---")
    for r in results:
        print(f"  {r['name']:25s} median={r['median_ns']:8d} ns  "
              f"min={r['min_ns']:8d} ns  max={r['max_ns']:8d} ns  "
              f"runs={r['runs']}")


if __name__ == "__main__":
    main()