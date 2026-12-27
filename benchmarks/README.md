# NYXO benchmark suite

This directory contains the multi-language benchmark harness built for the
0.1.0 performance program. The final runs compare six configurations —
`nyxo` (default Tier 3 runtime), `nyxo-base` (frozen original interpreter),
`python` (CPython 3.14.7), `cpp` (per-suite audited optimized C++), `rust`
(release Rust), and `nyxo-aot` (native AOT output) — on unchanged canonical
workloads. The old 0.1.0 files (three benchmarks, ns printed as µs, no C++
data) are archived under `results/legacy-0.1.0/` for provenance only and must
not be cited as measurements. See
[`../docs/performance/BENCHMARK_AUDIT.md`](../docs/performance/BENCHMARK_AUDIT.md)
for the audit and full methodology.

## Layout

```text
benchmarks/
  suites/<name>/bench.{nyx,py,cpp,rs}   # 18 equivalent workloads (unchanged canonical programs)
  startup/{empty,imports}.{nyx,py,cpp,rs}
  runner/bench_runner.py                # interleaved multi-language runner (up to six configurations)
  runner/build_benchmarks.py            # builds C++/Rust comparators + build_info.json
  runner/build_aot.py                   # builds `nyxo build --aot` binaries + aot_info.json
  runner/compare_results.py             # before/after regression + checksum gate
  baselines/nyxo-0.1.0-original.exe     # frozen original 0.1.0 interpreter (SHA-256 d7e98ac5…)
  results/raw/<label>/                  # every measured set (raw JSON, summaries CSV/JSON, environment, analysis)
  results/legacy-0.1.0/                 # archived untrusted 0.1.0 artifacts
  results/build/{build_info,aot_info}.json  # tracked copies of compiler flags and AOT build records
  results/cpp-baseline-audit.json       # per-suite C++ build audit (16 clang_lto, 2 clang_no_lto)
  build/                                # compiled comparators (git-ignored)
  build/cpp_active_mapping.json         # active per-suite C++ mapping matching the audit
  NYXO_PERFORMANCE_REPORT.md            # final report answering the 12 evaluation questions
```

## Suites

| Suite | Workload | AOT (static subset)? |
|---|---|---|
| `integer_arithmetic` | 150,000 iterations of add/mul/floor-div/mod | yes |
| `bigint_arithmetic` | 40,000 iterations on 200-bit integers (fixed-width 256-bit C++/Rust) | yes |
| `float_ops` | 300,000 iterations of FP division/add | yes |
| `loops_nested` | 600 × 600 nested accumulation | yes |
| `branch_heavy` | 200,000 iterations of a 5-way `if/elif` chain | yes |
| `function_calls` | 150,000 calls to a 3-argument function | yes |
| `fibonacci_recursive` | `fib(24)` (150,049 calls) | yes |
| `string_ops` | join/split/character scan/len over 8,000 items | yes |
| `list_ops` | 100,000 appends, indexed RMW, reverse traversal | yes |
| `dict_ops` | 2,500 inserts/reads + 1,250 deletions | yes |
| `set_ops` | 2,500 adds + 3,000 membership tests | yes |
| `sorting` | `xs.sort()` of 6,000 pseudo-random ints + checksum loop | yes |
| `object_alloc` | 15,000 `Point` constructions, attribute writes, method call | yes |
| `method_calls` | 50,000 `c.bump(1)` calls mutating an attribute | yes |
| `matrix_multiply` | 24 × 24 triple loop over nested lists | yes |
| `primes_sieve` | Sieve of Eratosthenes to 30,000 | yes |
| `file_io` | write/read/split/delete a 20,000-line file | yes |
| `builtin_bulk` | `sum`/`min`/`max`/`len`/`sorted` over 8,000 integers | yes |
| `startup/empty` | process wall time for an empty program | n/a |
| `startup/imports` | process wall time for stdlib imports | n/a |

All 18 canonical suites compile with `nyxo build --aot` and pass checksum
verification within the documented static subset (the language subset still
rejects closures, generators, comprehensions, `try/except`, slices,
inheritance, arbitrary imports, etc. with `error[NYX0001]`; see
`../docs/adr/0010-native-compiler-backend.md`). The canonical benchmark
programs and `benchmark_manifest.json` were never modified; optimized AOT
binaries live only in separate build output.

All 18 in-process programs print `CHECKSUM <value>` and `ELAPSED_NS <int>`;
the runner rejects any suite where language checksums differ. Startup is
timed externally and never mixed into the in-process numbers. Warmups (3) are
discarded, measured repetitions are interleaved/rotated across all six
configurations, and every summary row stores `n`, `median`, `mean`, `min`,
`max`, `stdev` and `p95`; every per-run sample is in `inprocess_raw.json` /
`startup_raw.json`. The final authoritative set uses **31 measured runs**; the
AOT-vs-C++ confirmation uses **101 measured runs + 5 warmups**; the tier sweep
uses **15 measured runs + 3 warmups**.

## Building the comparators

```powershell
# C++ and Rust comparators (flags and versions recorded in results/build/build_info.json).
# The final runs use the audited per-suite C++ binaries (16 clang_lto, 2 clang_no_lto;
# see results/cpp-baseline-audit.json and build/cpp_active_mapping.json).
$env:NYXO_CXX = 'E:\llvm-mingw\full\llvm-mingw-20261202-ucrt-x86_64\bin\x86_64-w64-mingw32-clang++.exe'
python benchmarks\runner\build_benchmarks.py

# AOT binaries for all 18 canonical suites (records compile time + sha256 in aot_info.json)
$env:NYXO = 'E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe'
$env:NYXO_CC = 'E:\llvm-mingw\full\llvm-mingw-20261202-ucrt-x86_64\bin\x86_64-w64-mingw32-clang.exe'
python benchmarks\runner\build_aot.py
```

Compiler flags actually used for the final measurements:

- C++: per-suite audited selection — `clang_lto` for 16 suites:
  `-O3 -DNDEBUG -march=native -flto -std=c++20 -static -fno-exceptions -fno-rtti`;
  `clang_no_lto` for `loops_nested` and `set_ops`: `-O3 -march=native
  -std=c++20 -static -fno-exceptions -fno-rtti` (clang 23.1.7). All 18
  binaries match `chosen_sha256` in `results/cpp-baseline-audit.json`.
  (`environment.json` records the plain non-LTO reference flag list; see the
  provenance note in `docs/performance/BENCHMARK_AUDIT.md` §2.3.)
- Rust: `-C opt-level=3 -C target-cpu=native -C lto=thin -C codegen-units=1`
  (rustc 1.101.0).
- AOT (`nyxo build --aot`): codegen invokes clang 23.1.7 with
  `-O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w ... -lm`.
- NYXO release: `cargo build --release --offline` with the workspace
  `release` profile (`lto = "thin"`, `codegen-units = 1`), rustc 1.101.0;
  final binary SHA-256 `ac77afc6…`.
- CPython: 3.14.7 (the installed reference interpreter on this machine).

## Running

```powershell
# Final authoritative 31-run six-configuration set (optimized-0.1.0-native)
$env:PYTHONUTF8 = '1'
python benchmarks\runner\bench_runner.py `
  --label optimized-0.1.0-native `
  --nyxo E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe `
  --runs 31 --warmups 3 `
  --langs nyxo,nyxo-base,python,cpp,rust,nyxo-aot

# 101-run AOT-vs-C++ confirmation (confirm-0.1.0-native)
python benchmarks\runner\bench_runner.py `
  --label confirm-0.1.0-native `
  --nyxo E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe `
  --runs 101 --warmups 5 --langs nyxo-aot,cpp --skip-startup

# Tier comparison (same release binary; tier0-native-0.1.0 ... tier3-native-0.1.0)
python benchmarks\runner\bench_runner.py --label tier3-native-0.1.0 `
  --nyxo E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe `
  --nyxo-args "--tier 3" --runs 15 --warmups 3 --langs nyxo `
  --suites branch_heavy,dict_ops,fibonacci_recursive,function_calls,integer_arithmetic,loops_nested `
  --skip-startup
```

`--nyxo-base` defaults to `benchmarks/baselines/nyxo-0.1.0-original.exe` and
appears as language `nyxo-base` in the same session as `nyxo`, which is the
preferred before/after comparison on this shared machine. `--suites` takes a
comma-separated list; `--skip-startup` skips the two startup programs.
`build_aot.py` writes AOT binaries under `benchmarks/build/aot/` and
`build_benchmarks.py` writes comparators under `benchmarks/build/`.

## Regression gate

```powershell
python benchmarks\runner\compare_results.py baseline-0.1.0 optimized-0.1.0-native `
  --langs nyxo --threshold 0.05 `
  --md benchmarks\results\raw\optimized-0.1.0-native\compare-baseline-vs-optimized.md `
  --json benchmarks\results\raw\optimized-0.1.0-native\compare-baseline-vs-optimized.json
```

`compare_results.py` accepts labels under `results/raw/` or paths, compares
`inprocess_summary.json` medians, reports the ratio `base / new` (greater than
1 = new faster) per suite/language, exits 1 on any checksum mismatch or a
regression worse than `--threshold` (default 5%), and can save Markdown/JSON.
It also handles partial result sets (`only-base` / `only-new`). The final
comparison reports 17 NYXO improvements and the single `file_io` regression
(0.889x vs the committed baseline; 1.022x vs same-session `nyxo-base`), with
all checksums matching.

## AOT notes

All 18 suites are compiled by the typed-SSA native AOT compiler through
`nyxo build --aot` (clang 23.1.7, `-O3 -DNDEBUG -march=native -flto -static
-std=gnu11 -w ... -lm`). Compile time (1.034–1.936 s per suite, sum 23.008 s,
median 1.193 s) is recorded separately in
`results/build/aot_info.json` and is not included in workload timings. The
generated C is standalone; the NYXO interpreter/VM is not linked. Language
constructs outside the supported static subset fail at AOT compile time with
line-numbered `error[NYX0001]`; see
`../docs/adr/0010-native-compiler-backend.md` for the exact subset and runtime
limits (arena never freed, dict table-order iteration, panic errors).

## Results and claims

- Authoritative final data: `results/raw/optimized-0.1.0-native/` (31 runs, 6 configurations)
- AOT-vs-C++ confirmation: `results/raw/confirm-0.1.0-native/` (101 runs)
- Same-binary tier sweep: `results/raw/tier{0,1,2,3}-native-0.1.0/`
- Trusted original baseline: `results/raw/baseline-0.1.0/`
- Previous (pre-native) set: `results/raw/optimized-0.1.0/`
- Provenance of every directory: `results/README.md`
- Findings, ratios, confidence intervals, caveats and answers to the 12
  questions: [`NYXO_PERFORMANCE_REPORT.md`](NYXO_PERFORMANCE_REPORT.md)

Headline: native AOT wins **18/18** against the audited optimized C++ baseline
(31-run geometric mean 2.023x; 101-run confirmation 18/18, 2.028x, all CI
lower bounds > 1.0, p = 0.0001; thin margins on `branch_heavy` 1.03x,
`bigint_arithmetic` 1.06–1.07x, `matrix_multiply` 1.07–1.08x, `file_io`
1.08–1.13x; `fibonacci_recursive` 57.34x is memoisation-assisted). The default
Tier 3 runtime is 10.009x faster than the frozen baseline geometrically (17/18
faster, `file_io` 0.889x), beats CPython on 4 suites with 1 tie and loses 13,
and loses to C++ and Rust on all 18.

Bottleneck ranking and architecture: `docs/performance/ARCHITECTURE_AUDIT.md`;
benchmark audit: `docs/performance/BENCHMARK_AUDIT.md`; optimisation history:
`docs/performance/OPTIMIZATION_LOG.md`; backend decisions:
`docs/adr/0009-tiered-execution-implementation.md` and
`docs/adr/0010-native-compiler-backend.md`.
