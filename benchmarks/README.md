# NYXO benchmark suite

This directory contains the four-language benchmark harness built for the
0.1.0 performance program. The old 0.1.0 files (three benchmarks, ns printed as
µs, no C++ data) are archived under `results/legacy-0.1.0/` for provenance only
and must not be cited as measurements. See
[`../docs/performance/BENCHMARK_AUDIT.md`](../docs/performance/BENCHMARK_AUDIT.md)
for the audit and full methodology.

## Layout

```text
benchmarks/
  suites/<name>/bench.{nyx,py,cpp,rs}   # 18 equivalent workloads
  startup/{empty,imports}.{nyx,py,cpp,rs}
  runner/bench_runner.py                # interleaved multi-language runner
  runner/build_benchmarks.py            # builds C++/Rust comparators + build_info.json
  runner/build_aot.py                   # builds `nyxo build --aot` binaries + aot_info.json
  runner/compare_results.py             # before/after regression + checksum gate
  baselines/nyxo-0.1.0-original.exe     # frozen original 0.1.0 interpreter (SHA-256 d7e98ac5…)
  results/raw/<label>/                  # every measured set (raw JSON, summaries CSV/JSON, environment)
  results/legacy-0.1.0/                 # archived untrusted 0.1.0 artifacts
  build/                                # compiled comparators (git-ignored)
  results/build/{build_info,aot_info}.json  # tracked copies of compiler flags and AOT build records
  NYXO_PERFORMANCE_REPORT.md            # final report answering the 12 evaluation questions
```

## Suites

| Suite | Workload | AOT subset? |
|---|---|---|
| `integer_arithmetic` | 150,000 iterations of add/mul/floor-div/mod | yes |
| `bigint_arithmetic` | 40,000 iterations on 200-bit integers (fixed-width 256-bit C++/Rust) | no |
| `float_ops` | 300,000 iterations of FP division/add | yes |
| `loops_nested` | 600 × 600 nested accumulation | yes |
| `branch_heavy` | 200,000 iterations of a 5-way `if/elif` chain | yes |
| `function_calls` | 150,000 calls to a 3-argument function | yes |
| `fibonacci_recursive` | `fib(24)` (150,049 calls) | yes |
| `string_ops` | join/split/character scan/len over 8,000 items | no |
| `list_ops` | 100,000 appends, indexed RMW, reverse traversal | no |
| `dict_ops` | 2,500 inserts/reads + 1,250 deletions | no |
| `set_ops` | 2,500 adds + 3,000 membership tests | no |
| `sorting` | `xs.sort()` of 6,000 pseudo-random ints + checksum loop | no |
| `object_alloc` | 15,000 `Point` constructions, attribute writes, method call | no |
| `method_calls` | 50,000 `c.bump(1)` calls mutating an attribute | no |
| `matrix_multiply` | 24 × 24 triple loop over nested lists | no |
| `primes_sieve` | Sieve of Eratosthenes to 30,000 | no |
| `file_io` | write/read/split/delete a 20,000-line file | no |
| `builtin_bulk` | `sum`/`min`/`max`/`len`/`sorted` over 8,000 integers | no |
| `startup/empty` | process wall time for an empty program | n/a |
| `startup/imports` | process wall time for stdlib imports | n/a |

All 18 in-process programs print `CHECKSUM <value>` and `ELAPSED_NS <int>`;
the runner rejects any suite where language checksums differ. Startup is
timed externally and never mixed into the in-process numbers. Warmups (3) are
discarded, 25 measured repetitions are kept per language/suite, and repetition
order is interleaved/rotated across languages. Each summary row stores `n`,
`median`, `mean`, `min`, `max`, `stdev` and `p95`; every per-run sample is in
`inprocess_raw.json` / `startup_raw.json`.

## Building the comparators

```powershell
# C++ and Rust comparators (flags and versions recorded in build/build_info.json)
$env:NYXO_CXX = 'E:\llvm-mingw\full\llvm-mingw-20261202-ucrt-x86_64\bin\x86_64-w64-mingw32-clang++.exe'
python benchmarks\runner\build_benchmarks.py

# AOT binaries for the supported numeric subset (records compile time + sha256)
$env:NYXO = 'E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe'
$env:NYXO_CC = 'E:\llvm-mingw\full\llvm-mingw-20261202-ucrt-x86_64\bin\x86_64-w64-mingw32-clang.exe'
python benchmarks\runner\build_aot.py
```

Reference compiler flags:

- C++: `-O3 -march=native -std=c++20 -static -fno-exceptions -fno-rtti` (clang 23.1.7)
- Rust: `-C opt-level=3 -C target-cpu=native -C lto=thin -C codegen-units=1` (rustc 1.101.0)
- AOT (`nyxo build --aot`): `-O3 -march=native -std=gnu11 -static` (clang 23.1.7)
- NYXO release: `cargo build --release --offline` with the workspace
  `release` profile (`lto = "thin"`, `codegen-units = 1`), rustc 1.101.0
- CPython: 3.14.7 (the installed reference interpreter on this machine)

## Running

```powershell
# Full 25-run set (the authoritative invocation used for optimized-0.1.0)
$env:PYTHONUTF8 = '1'
python benchmarks\runner\bench_runner.py `
  --label optimized-0.1.0 `
  --nyxo E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe `
  --runs 25 --warmups 3 `
  --langs nyxo,nyxo-base,python,cpp,rust,nyxo-aot

# Tier comparison (0 = tree-walker, 1 = VM, 2 = VM + specialization, 3 = + JIT)
python benchmarks\runner\bench_runner.py --label tier2-0.1.0 `
  --nyxo E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe `
  --nyxo-args "--tier 2" --runs 7 --warmups 1 --langs nyxo `
  --suites integer_arithmetic,loops_nested,fibonacci_recursive `
  --skip-startup
```

`--nyxo-base` defaults to `benchmarks/baselines/nyxo-0.1.0-original.exe` and
appears as language `nyxo-base` in the same session as `nyxo`, which is the
preferred before/after comparison on this shared machine. `--suites` takes a
comma-separated list; `--skip-startup` skips the two startup programs.

## Regression gate

```powershell
python benchmarks\runner\compare_results.py BASE_LABEL NEW_LABEL
python benchmarks\runner\compare_results.py optimized-0.1.0-pre-promotion optimized-0.1.0 `
  --langs nyxo --threshold 0.05 --md compare.md --json compare.json
```

`compare_results.py` accepts labels under `results/raw/` or paths, compares
`inprocess_summary.json` medians, reports the ratio `base / new` (greater than
1 = new faster) per suite/language, exits 1 on any checksum mismatch or a
regression worse than `--threshold` (default 5%), and can save Markdown/JSON.
It also handles partial result sets (`only-base` / `only-new`).

## AOT notes

Six of the 18 suites are in the documented AOT subset (`branch_heavy`,
`fibonacci_recursive`, `float_ops`, `function_calls`, `integer_arithmetic`,
`loops_nested`). Unsupported suites are recorded in `build/aot_info.json` with
their `error[NYX0001]` diagnostic and are never timed as AOT. Compile time
(≈0.8–1.0 s per supported suite with clang) is recorded separately and is not
included in workload timings. The generated C is standalone; the NYXO
interpreter is not linked.

## Results and claims

- Authoritative final data: `results/raw/optimized-0.1.0/`
- Trusted original baseline: `results/raw/baseline-0.1.0/`
- Dedicated tier sweep: `results/raw/tier{0,1,2,3}-0.1.0/`
- Provenance of every directory: `results/README.md`
- Findings, ratios, caveats and answers to the 12 questions:
  [`NYXO_PERFORMANCE_REPORT.md`](NYXO_PERFORMANCE_REPORT.md)

Bottleneck ranking and architecture: `docs/performance/ARCHITECTURE_AUDIT.md`;
benchmark audit: `docs/performance/BENCHMARK_AUDIT.md`; optimisation history:
`docs/performance/OPTIMIZATION_LOG.md`; backend decision:
`docs/adr/0009-tiered-execution-implementation.md`.
