# Benchmark audit and methodology

This document records what was wrong with the legacy 0.1.0 benchmark data, what
replaced it, and how the current numbers were produced. The final authoritative
raw data is `benchmarks/results/raw/optimized-0.1.0-native/` (31 interleaved
runs, six language configurations, all 18 suites + startup), with the 101-run
AOT-vs-C++ confirmation in `confirm-0.1.0-native/` and the same-binary tier
sweep in `tier{0,1,2,3}-native-0.1.0/`. Historical result sets remain under
`benchmarks/results/raw/`; `benchmarks/results/legacy-0.1.0/` keeps the old
untrusted files only for provenance.

## 1. Legacy 0.1.0 artifacts (untrusted)

The files that existed before this program were `benchmarks.md` on the Desktop,
`benchmarks/results/nyxo_benchmarks.csv`, `nyxo_benchmarks_report.md` and the
old `benchmarks/README.md`. They are preserved verbatim under
`benchmarks/results/legacy-0.1.0/`.

| Defect | Evidence |
|---|---|
| Nanoseconds printed as microseconds (1,000,000x error) | `nyxo_benchmarks.csv` stores raw nanoseconds (`2300899` for `integer_arithmetic`) while `nyxo_benchmarks_report.md` calls the median "~2.3μs"; the correct value is ~2.3 ms (which is also a process-wall measurement including startup, not the loop). |
| Only 3 of 23 categories measured | The old CSV contains three rows (`integer_arithmetic`, `function_calls`, `startup`); the remaining suites either timed out at 30 s or were never run. |
| No C++ data | The old report says no C++ compiler was found and lists C++ as N/A, yet `benchmarks.md` included "speedup" columns with no source data. |
| Invalid Rust "benchmark" | The Desktop file compared against a Hello-World-style Rust stub that did no equivalent work. |
| Debug/release confusion | The old report names the debug executable path while the Desktop summary claims the release executable. |
| No observability or statistics | No checksums, no warmups, no repeated runs, no standard deviation, no raw per-run samples, no compiler flags, no environment manifest. |
| Misleading suite sizes | Several suites used iteration counts that forced 30 s timeouts on the interpreter, so "results" were missing for the slowest categories. |

The old `benchmarks/README.md` claimed the infrastructure was "fully
implemented" while acknowledging that C++ could not run. It is replaced by this
directory's current `benchmarks/README.md`.

## 2. Current benchmark system

### 2.1 Layout

```text
benchmarks/
  suites/<name>/bench.{nyx,py,cpp,rs}   # 18 equivalent workloads
  startup/{empty,imports}.{nyx,py,cpp,rs}
  runner/bench_runner.py                # interleaved multi-language runner (up to six configurations)
  runner/build_benchmarks.py            # builds C++ and Rust binaries, records flags
  runner/build_aot.py                   # builds `nyxo build --aot` binaries, records compile time
  runner/compare_results.py             # regression / checksum gate between two result sets
  baselines/nyxo-0.1.0-original.exe     # frozen 0.1.0 Tier 0 interpreter (SHA-256 d7e98ac5…)
  results/legacy-0.1.0/                 # archived untrusted files
  results/raw/<label>/                  # raw per-run JSON, summaries in JSON + CSV, environment.json, analysis
  results/build/{build_info,aot_info}.json  # tracked compiler flags / AOT build records
  results/cpp-baseline-audit.json       # per-suite C++ build selection audit (16 LTO, 2 non-LTO)
  build/cpp_active_mapping.json         # audit -> active per-suite C++ build mapping (git-ignored aid)
  build/                                # compiled comparators (git-ignored)
```

### 2.2 Suites and coverage

| Suite | Prompt category | Workload |
|---|---|---|
| `integer_arithmetic` | Integer arithmetic | 150,000 iterations of add/mul/floor-div/mod |
| `bigint_arithmetic` | Arbitrary precision | 40,000 iterations on 200-bit integers (fixed-width `U256` in C++/Rust modulo 2^200) |
| `float_ops` | Floating point | 300,000 iterations of FP division/add |
| `loops_nested` | Loops / nested loops | 600 x 600 nested accumulation |
| `branch_heavy` | Branch-heavy | 200,000 iterations of a 5-way `if/elif` chain |
| `function_calls` | Function calls | 150,000 calls to a 3-argument function |
| `fibonacci_recursive` | Recursion / Fibonacci | `fib(24)` (150,049 recursive calls) |
| `string_ops` | Strings | join/split/character scan/len over 8,000 generated items |
| `list_ops` | Lists / arrays | 100,000 append plus indexed read-modify-write and reverse traversal |
| `dict_ops` | Hash maps | 2,500 inserts, 2,500 lookups, 1,250 indexed deletions |
| `set_ops` | Sets | 2,500 adds and 3,000 membership tests |
| `sorting` | Sorting | `xs.sort()` of 6,000 pseudo-random integers plus checksum loop |
| `object_alloc` | Object allocation / attribute access | 15,000 `Point` constructions with `__init__`, attribute writes, method call |
| `method_calls` | Method calls | 50,000 `c.bump(1)` calls mutating one attribute |
| `matrix_multiply` | Matrix multiplication | 24 x 24 triple loop over nested lists |
| `primes_sieve` | Prime generation | Sieve of Eratosthenes to 30,000 |
| `file_io` | File I/O | Write, read, split and delete a 20,000-line file |
| `builtin_bulk` | Large data processing / builtins | `sum`/`min`/`max`/`len`/`sorted` over 8,000 integers |
| `startup/empty`, `startup/imports` | Startup overhead / module imports | Process wall time for an empty program and one importing stdlib modules |

Attribute access is measured inside `object_alloc` (attribute reads/writes,
construction and a method call) and `method_calls` (attribute mutation inside a
bound method); there is no separate attribute-only suite.

All in-process programs print `CHECKSUM <value>` before `ELAPSED_NS <int>`;
the runner executes the workload **before** printing the checksum, so the
computed value is observed. The runner refuses to compare languages whose
checksums differ (the final 31-run set has one checksum per suite shared by
all six configurations, including AOT on all 18 suites).

### 2.3 Language implementation rules

- **NYXO (optimized):** release build of this repository's `nyxo.exe`, default
  tier 3 (`--tier 3`), SHA-256 recorded per result set in `environment.json`.
  The final binary (`ac77afc6…`) is copied into `release/nyxo.exe`.
- **Original NYXO 0.1.0 (`nyxo-base`):** frozen
  `benchmarks/baselines/nyxo-0.1.0-original.exe` (identical to the original
  `release/nyxo.exe`, SHA-256 `d7e98ac5…`). The committed `baseline-0.1.0` set
  measures this binary; the final set also measures it in the same session as
  `nyxo-base` so that machine drift affects both equally.
- **CPython:** 3.14.7 (`C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe`).
  (The specification anchors language compatibility to 3.13; 3.14.7 is the
  installed reference on this machine. Differential fixtures are recorded from
  the project's interpreter, and `tools/diff_corpus.py` reports CPython's
  version.)
- **C++:** clang 23.1.7 (`x86_64-w64-mingw32-clang++`, llvm-mingw UCRT). The
  C++ comparator is the **per-suite audited best legitimate ordinary release
  build**, selected by 31 interleaved runs with 3 warmups and ties within 2%
  preferring LTO: `clang_lto` = `-O3 -DNDEBUG -march=native -flto -std=c++20
  -static -fno-exceptions -fno-rtti`, `clang_no_lto` = `-O3 -march=native
  -std=c++20 -static -fno-exceptions -fno-rtti`. The final mapping is **16
  suites `clang_lto`** and **2 suites `clang_no_lto`** (`loops_nested`,
  `set_ops`); see `benchmarks/results/cpp-baseline-audit.json` and
  `benchmarks/build/cpp_active_mapping.json`. All 18 binaries under
  `benchmarks/build/cpp/` were SHA-256 verified against each suite's
  `chosen_sha256` before the final runs. **Provenance note:** `environment.json`
  stores the runner's plain non-LTO `cxx_flags` reference list and a four-flag
  `aot.aot_flags` reference list; the binaries actually executed are the
  audited per-suite C++ builds described here and the AOT binaries compiled
  with the full flags below (`build_info.json`, `aot_info.json`,
  `cpp-baseline-audit.json` are the provenance records).
- **Rust:** rustc 1.101.0 (`stable-x86_64-pc-windows-gnu`), flags
  `-C opt-level=3 -C target-cpu=native -C lto=thin -C codegen-units=1`.
- **AOT (`nyxo-aot`):** `nyxo build --aot` output for **all 18 canonical
  suites** through the typed-SSA native compiler (`crates/nyx_runtime/src/native/`)
  compiled by clang 23.1.7 with `-O3 -DNDEBUG -march=native -flto -static
  -std=gnu11 -w ... -lm`. Compile time (1.034–1.936 s per suite, sum 23.008 s)
  is recorded per suite in `environment.json` / `aot_info.json` and is never
  included in run time. The subset still excludes many language features
  (closures, generators, comprehensions, `try/except`, slices, inheritance,
  arbitrary imports), which are rejected with `error[NYX0001]`; see
  `docs/adr/0010-native-compiler-backend.md`.

### 2.4 Timing protocol

- Each language runs the workload in-process with its own monotonic clock
  (`time.perf_counter_ns` for NYXO/Python; `steady_clock`/`Instant` for
  C++/Rust). Only the workload region between `t0` and `t1` is timed; setup,
  checksum printing and process startup are outside the timed region.
- `bench_runner.py` compiles/loads each program once per suite and spawns a
  fresh process per repetition, parsing `CHECKSUM` and `ELAPSED_NS`.
- **Warmups:** 3 untimed runs, then **31 measured runs** per language and
  suite in the final authoritative set (`optimized-0.1.0-native`, six
  configurations: `nyxo,nyxo-base,python,cpp,rust,nyxo-aot`); earlier sets used
  25 runs. The final set includes only runs whose stdout parsed and whose
  checksum matched the suite checksum; every per-run sample is retained in
  `inprocess_raw.json`.
- **Interleaving:** for each repetition the language order is rotated so
  machine drift is spread across languages. The runner records
  `"interleaved": true` in `environment.json`. The original committed
  `baseline-0.1.0` set was collected before interleaving existed; it is paired
  with the same-session `nyxo-base` rows in the final set for drift-free
  before/after ratios.
- **101-run AOT-vs-C++ confirmation (`confirm-0.1.0-native`):** 5 warmups +
  101 measured interleaved runs of `nyxo-aot` vs `cpp`, all 18 suites, startup
  skipped. `analysis.json` reports median ratio `C++ / AOT`, an independent
  4,000-resample paired-bootstrap 95% CI, AUC = P(random C++ sample > random
  AOT sample, ties 0.5), a 10,000-resample permutation p-value for the median
  difference, paired-repetition wins and the 2% classification rule (`NYXO
  WIN` if median AOT < 0.98 x median C++, `STATISTICAL TIE` within 2%, else
  `NYXO LOSS`). The 31-run `analysis.json` uses a 2,000-resample paired-index
  bootstrap CI of the median ratio and the same classification rule.
- **Tier sweep (`tier{0,1,2,3}-native-0.1.0`):** 15 runs + 3 warmups, same
  release binary, `--langs nyxo --skip-startup`, six suites, `--tier 0/1/2/3`.
  Tier 0 in the release binary includes shared interpreter fast paths and is
  not the frozen original binary.
- **Startup:** separate process-wall measurements of
  `benchmarks/startup/{empty,imports}` (31 runs in the final set). Startup is
  never mixed into the sustained-execution numbers.
- **Statistics:** for every suite/language row, CSV and JSON store `n`,
  `median`, `mean`, `min`, `max`, `stdev`, `p95`. Medians are used for the
  headline tables because the machine is shared and occasionally noisy;
  full distributions (including max) remain in raw data and Appendix A of the
  report.

### 2.5 Environment and known limitations

- Machine: Windows 10 19045, AMD64, Intel64 Family 6 Model 58 (8 logical CPUs),
  shared with background desktop processes; CPU frequency and background load
  varied between sessions. That is why every optimisation checkpoint and the
  final set include an interleaved original-binary baseline where practical,
  and why the report quotes both absolute medians and same-session ratios.
- **C++ black-box safeguard:** C++ sources print the final checksum, which
  keeps the value observable, but they do not call an explicit
  `black_box`-style barrier (C++20 has no standard one). Their measured times
  are consistent with executed work (for example C++ `fib(24)` takes ~0.15–0.16
  ms for 150,049 calls while the `black_box`-protected Rust version takes
  ~0.17 ms), so the reported C++ numbers are not degenerate constant folds. An
  explicit compiler barrier is a reasonable future hardening; it does not
  change the default Tier 3 conclusion (0/18 vs C++). It is stated for
  transparency in interpreting the small AOT-vs-C++ margins.
- Rust's `report` function passes the checksum through `std::hint::black_box`.
- **AOT subset coverage:** all 18 canonical suites are compiled by the
  typed-SSA AOT compiler and pass checksums; the compiler still supports only a
  static subset of the language (no closures, generators, comprehensions,
  `try/except`, slices, inheritance, arbitrary imports, etc., rejected with
  `error[NYX0001]`). AOT runtime divergences from Tier 0/CPython (arena never
  frees, dict iteration in open-address table order, `nx_panic` errors) are
  documented in the report and ADR-0010.
- **No OS sampling profiler trace:** Windows Performance Recorder / Visual
  Studio Profiler traces were not captured in this environment. Bottleneck
  ranking in `ARCHITECTURE_AUDIT.md` is based on per-suite timings, the
  cross-language gaps, and the measured effect of each optimisation.
  `nyxo profile` reports tier/JIT statistics, not CPU samples.
- **Startup noise:** startup is dominated by OS process creation (~6 ms on
  this machine) and is noisy when background tasks run; final values are
  6.127 ms (`empty`) and 7.245 ms (`imports`), with a historical quieter
  `optimized-0.1.0-startup` set preserved alongside the final set.
- **Session drift / thin margins:** the shared host varied between sessions.
  Default Tier 3 `file_io` is 0.889x the archived `baseline-0.1.0` median but
  1.022x the same-session frozen original; it is reported as a regression
  against the committed baseline. The 15-run tier sweep's `dict_ops` Tier 3
  median (10.324 ms vs 6.5–6.7 ms on other tiers, identical checksum and no
  differing code path) is treated as scheduling noise, not a tier effect. In
  the AOT-vs-C++ comparison, thin margins (`branch_heavy` 1.03x,
  `bigint_arithmetic` 1.06–1.07x, `matrix_multiply` 1.07–1.08x, `file_io`
  1.08–1.13x) triggered the 101-run confirmation; `fibonacci_recursive`
  (57.34x) is memoisation-assisted.

## 3. Result-set provenance

| Directory under `benchmarks/results/raw/` | Runs | What it is |
|---|---|---|
| `baseline-0.1.0` | 25 + warmups | Trusted baseline of original 0.1.0 vs CPython/C++/Rust (no interleaving yet; snapshot for the unmodified interpreter). Its `cpp` rows used the pre-audit non-LTO reference build, so they are **not** used for final audited C++ ratios. |
| `optimized-0.1.0-native` | 31 + 3 warmups | **Final authoritative set**: release binary `ac77afc6…` (default Tier 3) plus `nyxo-aot` (all 18 suites), `nyxo-base`, CPython, audited C++ and Rust in the same interleaved session; all 18 suites + startup. Includes `analysis.json` and `compare-*.{json,md}` (the baseline comparison notes the one `file_io` regression and exits 1 by design). |
| `confirm-0.1.0-native` | 101 + 5 warmups | **Final AOT-vs-C++ confirmation**: `nyxo-aot` vs `cpp`, all 18 suites, startup skipped; independent bootstrap CI, AUC, permutation p, paired wins, classification in `analysis.json`. |
| `tier0-native-0.1.0` … `tier3-native-0.1.0` | 15 + 3 warmups | Same release binary `ac77afc6…`, `--langs nyxo --skip-startup`, six suites (`branch_heavy`, `dict_ops`, `fibonacci_recursive`, `function_calls`, `integer_arithmetic`, `loops_nested`). |
| `optimized-0.1.0` | 25 + warmups | Previous authoritative set (binary `89bdc3cc…`, runtime through `9f1c204`, original scalar AOT on 6 suites). Superseded for final claims; kept for before/after comparison and provenance. |
| `optimized-0.1.0-startup` | 25 | Dedicated quieter startup-only run on the pre-promotion build (`4b36d300…`), kept for startup context. |
| `optimized-0.1.0-pre-promotion` | 25 + warmups | Previous candidate (`c56b350` runtime) before guarded top-level loop promotion; kept for provenance. |
| `optimized-0.1.0-noisy` | 25 + warmups | Aborted earlier run taken while the machine was heavily loaded; preserved, not used for claims. |
| `tier0-0.1.0` … `tier3-0.1.0` | 7 + 1 | Earlier tier sweep on binary `89bdc3cc…`, 10 suites, startup skipped. Historical; superseded by `tier*-native-0.1.0`. |
| `wip-*` | 5–7 | Intermediate checkpoints from development (some partial suite sets; different binaries). Useful only for direction/regression checks; not authoritative. |

`benchmarks/runner/compare_results.py BASE NEW` compares any two sets,
reports per-suite ratios and status, and exits non-zero on a checksum mismatch
or a regression worse than `--threshold` (default 5%). For the final set,
`optimized-0.1.0-native/compare-baseline-vs-optimized.*` compares
`baseline-0.1.0` vs the default Tier 3 `nyxo` rows and reports 17 improvements
and the one `file_io` regression (0.889x; 1.022x against same-session
`nyxo-base`), with all checksums matching. Build/provenance records are tracked
under `benchmarks/results/build/` (`build_info.json`, `aot_info.json`),
`benchmarks/results/cpp-baseline-audit.json`, and (for the active per-suite
mapping) `benchmarks/build/cpp_active_mapping.json`.
