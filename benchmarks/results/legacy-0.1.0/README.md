# Legacy 0.1.0 benchmark results (archived, not a trusted baseline)

These files are the benchmark artifacts that existed before the performance
program started. They are kept for provenance only. **Do not cite them as
measurements.** See `docs/performance/BENCHMARK_AUDIT.md` for the full audit.

| File | Origin | Why it is not trustworthy |
|---|---|---|
| `nyxo_benchmarks.csv` | `benchmarks/results/nyxo_benchmarks.csv` (commit `388495e`) | Raw values are nanoseconds, but the report and desktop summary printed them as microseconds (off by 1,000,000x). Only 3 benchmarks were measured. |
| `nyxo_benchmarks_report.md` | `benchmarks/results/nyxo_benchmarks_report.md` (commit `388495e`) | Names the debug executable path while the desktop summary claims the release executable. No checksums, no workload-only timing, no C++/Python/Rust raw data. |
| `desktop_benchmarks.md` | `C:\Users\hp\OneDrive\Desktop\benchmarks.md` | Contains Python and Rust numbers with no raw data or runner, a Rust "benchmark" that is a Hello World stub, and the same ns-to-us unit error. |

The trusted baseline is `benchmarks/results/raw/baseline-0.1.0/`, produced by
`benchmarks/runner/bench_runner.py` against
`benchmarks/baselines/nyxo-0.1.0-original.exe` (SHA-256 recorded in
`environment.json`).
