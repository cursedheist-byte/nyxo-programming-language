# 09 — Performance model, benchmarks, and claims

> **Status:** Phase 0 methodology. No performance numbers exist yet. Every number in a future report must come from the harness described here.
> **Rule:** correctness is measured before speed. A fast wrong answer is a failed benchmark.

## 1. What "performance" means

NYXO has several distinct performance surfaces. They must be measured and reported separately:

| Surface | Metric | Why it matters |
|---|---|---|
| Cold start | wall time to first output | CLI scripts, editors, serverless |
| Dynamic execution | wall/CPU time for untyped Python-style code | the compatibility workload |
| JIT warmup | time and work to reach steady state | short scripts may never amortize compilation |
| Steady-state native code | wall/CPU time after tier-up | long-running kernels and services |
| Memory | peak RSS, retained heap, code-cache size | laptops, containers, many processes |
| Compile time | parse/check/build wall time | developer loop |
| Binary size | on-disk executable | distribution |
| I/O and services | throughput, p50/p99 latency | web, database, AI |
| AI training | step time, tokens/s, time-to-quality | sidecar and planner effectiveness |

A single "NYXO is N× faster" statement is not meaningful. Reports name the surface, workload, input size, build flags, hardware, and comparison point.

## 2. Measurement principles

1. **Same work.** Every implementation computes the same result and is checked against a reference output/checksum before timing.
2. **Same inputs.** Inputs are generated deterministically from a seed and stored or reproducible by version.
3. **Same semantics.** NYXO is not allowed to disable bounds checks, exception behavior, or Python semantics to win a comparison. C++ comparators may use their normal release flags; those flags are declared.
4. **No benchmark-specific compiler behavior.** Recognizing a benchmark function and specializing it is cheating. The compiler must not contain benchmark names, constants, or patterns.
5. **Cold and warm are separate.** JIT results are reported with warmup, tier, and time-to-tier. A steady-state number does not hide a 2-second warmup.
6. **Memory is part of the result.** Peak RSS and code-cache size are reported for every benchmark where meaningful.
7. **Raw data is retained.** Medians alone are not evidence. The harness stores per-run samples, environment manifests, and logs.
8. **No silent exclusions.** A benchmark removed or quarantined is listed with the reason, date, and issue. Outliers are shown, not deleted.
9. **Interleaved comparison.** A/B runs alternate where possible to reduce thermal and frequency drift.
10. **Reproduction is a deliverable.** A release report includes commands and a manifest sufficient for an independent party to rerun it.

## 3. Benchmark suite

### 3.1 Language and runtime kernels

| Benchmark | Shape | Measures |
|---|---|---|
| `fib` | recursive `fib(n)`, n = 30–35 | call overhead, integer arithmetic, recursion |
| `nbody` | N-body simulation, fixed steps | floating-point math, object/array access |
| `spectral_norm` | fixed iteration count | FP arithmetic and loops |
| `mandelbrot` | fixed grid and iteration cap | nested loops, FP, output checksum |
| `matmul` | N×N multiply, N = 128–512 | memory locality, loop optimization, SIMD |
| `sieve` | primes below N | integer ops, list/array access, branching |
| `dict` | word frequency over a fixed corpus | hashing, strings, dict operations |
| `strings` | join/split/format workloads | allocation and string representation |
| `json` | parse + serialize a fixed document | runtime + stdlib performance |
| `startup` | empty script, hello, small imports | cold start and module loading |
| `exceptions` | raise/catch in a loop | exception path cost |
| `generators` | generator pipeline | frame/state-machine overhead |

Each kernel exists in three forms where meaningful: untyped NYXO (Python semantics), typed/optimized NYXO (proven types), and a C++/Rust reference. The untyped and typed results are reported separately; comparing only the typed version to CPython while hiding the untyped cost would be misleading.

### 3.2 Typed numeric benchmarks

These exercise the optimizer and native code generation:

- `matmul_f64`, `matmul_f32` on flat typed buffers;
- `nbody_f64` with structs/arrays;
- `spectral_norm_f64`;
- `mandelbrot_f64` with output buffer;
- `sieve_u8` with typed arrays;
- a SIMD-friendly elementwise kernel;
- a parallel map/reduce kernel using `@parallel` where legal.

Comparators: C++20 `-O3` (with and without `-march=native`, declared), Rust `-O`, and optionally NumPy/Numba for context. A separate comparison notes that NumPy uses BLAS, which is not a language implementation; it is not presented as a fair pure-language baseline.

### 3.3 Services

| Workload | Setup | Metrics |
|---|---|---|
| JSON echo | one route returning a small JSON object | requests/s, p50/p99, CPU per request |
| JSON validation | body model with several fields | requests/s, 200/422 behavior |
| Database CRUD | SQLite writes/reads through `@database` | requests/s, p50/p99, transaction time |
| Static file | small file served from disk | requests/s, throughput |
| WebSocket echo | small messages | messages/s, p99 latency |
| Async fan-out | N sleeps/HTTP calls | wall time, concurrency, loop responsiveness |

Comparators: CPython + FastAPI/Uvicorn and CPython + Flask/Gunicorn on the same machine, plus a raw Rust HTTP baseline for the server core (labeled as a lower bound, not a language comparison). Worker counts and keep-alive settings are identical and recorded.

### 3.4 AI

AI performance is reported as sidecar performance, not language speed:

- fixed tabular training step time and time-to-quality;
- small language-model tokens/s and step time;
- checkpoint write/read throughput;
- inference latency for a fixed batch;
- sidecar startup and IPC overhead;
- direct PyTorch reference on the same environment.

The engine must report the overhead of the sidecar boundary; if it exceeds 10% of step time for a representative workload, that is a finding, not a footnote.

### 3.5 Compile-time and size

- parse/check time for a fixed corpus;
- AOT build wall time and peak compiler memory;
- JIT compile latency per function (median/p95) and code-cache size;
- executable size for hello and a small web app;
- incremental rebuild time after a one-line change.

## 4. Comparators

| Implementation | Version pin | Notes |
|---|---|---|
| CPython | 3.13.x exact patch | primary compatibility and dynamic baseline |
| PyPy | 7.3.x for Python 3.11 | optional JIT context; not a compatibility target |
| C++ | g++/clang++ pinned, `-O3`, C++20 | numeric baseline; flags recorded |
| Rust | stable pinned, `--release` | systems baseline |
| FastAPI/Uvicorn | pinned | web baseline |
| Flask/Gunicorn | pinned | web baseline |
| PyTorch | pinned in sidecar | AI baseline |
| NumPy/Numba | pinned | context only, labeled |

Comparators are installed from the same lockfile/environment where possible. GPU benchmarks use the same driver and power settings; clocks are not locked unless the harness verifies it can do so, and that limitation is recorded.

## 5. Harness

### 5.1 Two layers

1. **Process-level** (`hyperfine` or an equivalent runner): end-to-end wall time, startup, I/O, build times. Shell overhead is measured and subtracted or included consistently.
2. **In-process**: `perf_counter_ns` around a kernel after an explicit warmup; used for tiers and instruction-level work. CPU time and allocated bytes are collected where the OS permits.

Both layers run the same programs and checksums. A result that appears only in the in-process harness is not used for a user-facing claim unless the process-level result agrees.

### 5.2 Protocol

- Warmup: at least 1 untimed run for AOT/interpreter; for JIT, report cold, after Tier 1, and after Tier 2, with the time/tier threshold recorded.
- Repetitions: at least 30 for short benchmarks; adaptive up to 100 when variance is high; at least 10 for long workloads.
- Order: A/B interleaved; the order is randomized with a recorded seed.
- CPU affinity: pinned on Linux (`taskset`) and Windows (affinity mask) where possible. Hyperthreading and SMT state recorded.
- Power: laptop power plan/high performance recorded but not assumed; desktop governor recorded. Thermal throttling monitored; runs with a >5% frequency drop are rejected and rerun.
- Isolation: no concurrent builds, browsers, or training jobs on the measurement machine. Container/VM status is recorded.
- Timers: monotonic clocks; Windows QueryPerformanceCounter; resolution recorded.
- Memory: peak RSS from the OS; child processes included for web workers; code-cache size from the runtime.

### 5.3 Statistics

- Report every sample, plus median, MAD, min, max, and a 95% bootstrap confidence interval for the median.
- Ratios are computed per paired run where possible, with a bootstrap CI for the ratio.
- A difference is called real only when the CI excludes no-difference and the effect exceeds the benchmark's noise floor.
- Never report a mean without the distribution; one slow run can move a mean.
- Timeouts and crashes are failures, not missing data.

## 6. Environment manifest

Every run writes `manifest.json`:

```json
{
  "schema": 1,
  "timestamp_utc": "...",
  "nyxo": {"version": "...", "commit": "...", "build": "release", "flags": ["--opt=3"]},
  "os": {"name": "...", "version": "...", "kernel": "...", "arch": "x86_64"},
  "cpu": {"model": "...", "cores": 8, "threads": 16, "base_mhz": 3600, "microcode": "..."},
  "memory_gb": 32,
  "gpu": {"model": "...", "driver": "...", "vram_gb": 8},
  "toolchains": {"rustc": "...", "llvm": "...", "gcc": "...", "clang": "..."},
  "python": {"version": "3.13.x", "implementation": "CPython"},
  "comparators": {"pypy": "...", "fastapi": "...", "pytorch": "..."},
  "power": {"plan": "...", "governor": "..."},
  "virtualization": "none",
  "command": "...",
  "seed": 1234
}
```

Machine names, usernames, and absolute paths are not required for reproduction; paths are redacted unless `--include-paths` is set. The manifest is hashed and stored with the raw samples.

## 7. Results format

```text
bench/results/
  2026-01-01T120000Z/
    manifest.json
    raw/
      fib.cpython.jsonl
      fib.nyxo-dynamic.jsonl
      fib.nyxo-native.jsonl
    summary.json
    summary.md
    checksums.txt
```

`summary.json` contains per-benchmark: implementation, tier, samples, median, MAD, CI, peak RSS, exit status, checksum match, and notes. `summary.md` is generated from it; no hand-edited numbers. Invalid or excluded runs carry an explicit reason and are still stored.

## 8. Regression gates

| Gate | Threshold | Action |
|---|---|---|
| Correctness checksum | any mismatch | hard fail; performance data discarded |
| PR smoke (stable kernels) | median >10% slower than main | block merge pending investigation or documented noise waiver |
| Nightly (stable suite) | median >5% slower | open a regression issue; block release if sustained |
| Nightly (noisy suite) | >10% slower and CI excludes zero | investigate; do not auto-revert |
| Compile time | >20% slower on corpus | investigate |
| Binary size | >10% growth | require justification |
| Memory | >10% growth | investigate |
| Web p99 | >15% slower | investigate; throughput and latency reported together |
| AI step time | >10% slower than pinned baseline | investigate sidecar or planner |

Thresholds are starting points, tuned only with recorded variance data. A gate can be waived with a reason, owner, and expiry. The waiver is visible in the release report. No gate is disabled to make a release look good.

Regression detection uses the same machine and a pinned baseline commit. Cross-machine comparisons are not used for pass/fail. If the runner changes, a new baseline is established and the discontinuity is documented.

## 9. Fairness and anti-cheating

1. The benchmark program is checked in and reviewed independently of the compiler.
2. Output checksums are computed from the same algorithm; C++ may not skip work that NYXO must perform.
3. C++ `-O3` may eliminate dead code; the harness uses the result in a way that prevents full elimination, identically for all implementations where possible. The technique is documented and applied consistently.
4. NYXO runtime checks may not be disabled for benchmark builds. A separate "unsafe/native" comparison, if any, is labeled and never presented as the default result.
5. JIT compilation time is included in cold metrics and reported separately for warm metrics. Hiding warmup is prohibited.
6. No precomputed results, memoization, or benchmark-specific special cases in the compiler/stdlib.
7. No comparing a multi-threaded implementation to a single-threaded one without stating it. Threads, workers, and process counts are recorded.
8. No cherry-picking the fastest run; all samples are included, and the median is the headline.
9. No comparing across hardware or library versions without stating the mismatch.
10. Benchmark code is scanned for suspicious patterns in review; the compiler's optimization remarks are checked for benchmark-name-dependent behavior.

## 10. Claims policy

Allowed:

- "On machine M, build B, benchmark X (input N), NYXO median was T, compared with CPython 3.13.x median C; ratio R with 95% CI [a, b]."
- "Typed numeric kernels are within the stated target on the declared suite; object-heavy dynamic code is X% of CPython on the declared suite."
- "JIT warmup costs W ms on benchmark X; cold execution is slower than CPython for this workload."

Forbidden:

- "NYXO is faster than C++" without a workload, machine, build, and ratio.
- "Native performance" as a universal property.
- Headline numbers from a single run or a cherry-picked benchmark.
- Comparing NYXO's best typed kernel to CPython's untyped loop and calling it a language-wide result.
- Claiming AI model quality from training loss alone, or speed from a sidecar microbenchmark.

### 10.1 v1.0 performance envelope (targets, not claims)

| Target | Aspiration | Status |
|---|---|---|
| Typed numeric kernels vs C++ `-O3` | within 1.5× on matmul/nbody/spectral norm | not measured |
| Dynamic object-heavy suite vs CPython 3.13 | at least parity on median | not measured |
| Cold start, hello world | ≤ 50 ms on a modern desktop, warm OS cache | not measured |
| Tier 1 compile latency | ≤ 10 ms median per function | not measured |
| Time to steady state, small kernel | ≤ 1 s | not measured |
| Peak RSS, object-heavy suite | ≤ 2× CPython | not measured |
| Web JSON throughput vs FastAPI/Uvicorn | ≥ 1.5× at equal workers | not measured |
| AI sidecar overhead vs direct PyTorch | ≤ 10% step time | not measured |
| `nyxo build` hello world | ≤ 5 s on CI hardware | not measured |

These are engineering targets used to prioritize work. They are not promises, and they will be revised with data. A target that is missed is reported as missed.

## 11. Benchmark phases

| Phase | Deliverable |
|---|---|
| 2 | Process and in-process harness; Tier 0 vs CPython on the language subset; correctness checksums |
| 3 | AOT startup/size; first numeric comparisons; build-time measurements |
| 4 | Tier 1/2 warmup curves; typed kernels vs C++; deopt overhead; memory |
| 6 | Compatibility corpus performance; package-heavy startup; optimization-on/off equivalence |
| 7 | Web/database/async benchmarks; worker scaling; latency distributions |
| 8 | AI step time, sidecar overhead, resume/checkpoint costs |
| 9 | Public suite, cross-platform matrix, package install time |
| 10 | Release report with independent reproduction instructions; regression baselines |

## 12. Known measurement limitations

- Laptop and cloud CPU frequency behavior is noisy; results are labeled and never used as universal baselines.
- Windows and Linux timers/memory accounting differ; cross-OS comparisons are reported separately, not pooled.
- GPU clocks and drivers vary; AI results state whether clocks were locked.
- JIT warmup depends on thresholds that may change; reports record thresholds and commit.
- Compile-time results depend on LLVM version, linkers, filesystem cache, and antivirus; the manifest records what it can.
- Benchmarks are not a substitute for application profiling. A language can win microbenchmarks and lose real workloads; application traces are a later deliverable.

