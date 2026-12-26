# NYXO 0.1.0 Performance Report

**Date:** 2026-12-27  
**Repository:** `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077` (branch `main`)  
**Runtime commit:** `9f1c204` ("perf: promote pure top-level loops to guarded slot frames")  
**Final release binary:** `release/nyxo.exe` = `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe`, SHA-256 `89bdc3cc887bf948937cbca4e16472501684699dc61a3adf81c50296573d9d41`  
**Authoritative raw data:** `benchmarks/results/raw/optimized-0.1.0/` (25 measured runs + 3 warmups, interleaved, all 18 suites + startup, all six language configurations)  
**Trusted original baseline:** `benchmarks/results/raw/baseline-0.1.0/` (25 runs + 3 warmups, frozen original `nyxo.exe` SHA-256 `d7e98ac58e340b7da45fcc3e03bec103bf910980487b6d5f0bc2b8e641baee2a`)

This report is generated only from saved raw data and actual test runs. No result is fabricated, no workload is altered between languages, all checksums agree, and the original interpreter remains available as Tier 0. **NYXO does not beat C++ or Rust on any benchmark in this suite**; the closest result is the AOT-compiled `loops_nested` at 1.20x C++ time. Details follow.

---

## 1. Executive summary

| Question | Short answer |
|---|---|
| Original performance | Trusted baseline: 18 suites took 10.685–748.069 ms; on average **14.09x slower than CPython** (all 18 suites slower) and ~848x slower than C++. |
| Optimized performance | Final default binary: 0.884–110.527 ms per suite; `fibonacci_recursive` 0.989 ms, `loops_nested` 56.449 ms, `integer_arithmetic` 76.410 ms, `sorting` 3.462 ms, `set_ops` 0.884 ms. |
| How much faster | **10.44x geometric-mean speedup** vs original baseline (1.17x–431.21x; all 18 suites faster); **9.42x** vs the same-session frozen original (`nyxo-base`). Median speedup 4.51x. |
| vs CPython 3.14.7 | NYXO is faster on **5 of 18** suites (`fibonacci_recursive` 18.44x, `loops_nested` 1.54x, `integer_arithmetic` 1.34x, `branch_heavy` 1.21x, `sorting` 1.04x); geometric mean is **1.45x slower** than CPython because 13 suites still lose. Startup is 5.1x/7.4x faster. |
| vs optimized C++ | Slower on **18 of 18** suites with the default binary (5.77x–1256.95x, geometric mean 81.8x slower). AOT-compiled subset (6 suites): 1.20x–13.2x slower, closest `loops_nested` 0.453 vs 0.378 ms (1.20x). |
| vs optimized Rust | Slower on **18 of 18** suites (5.68x–692.1x, geometric mean 77.8x slower). |
| Genuinely beats C++? | **No suite.** No claim is made; see §4.7. |
| Still loses? | All 18 suites vs C++ and Rust; 13 suites vs CPython; startup vs C++/Rust. |
| JIT implemented | Narrow Tier 3 x86-64 JIT for hot pure-integer functions (guarded arithmetic, comparisons, `if`, locals/params, self-recursion, overflow/div-zero/recursion guards, bailout to VM). **Not** a general JIT; see §4.9. |
| Native compilation | Yes for the documented scalar subset: `nyxo build --aot` produces standalone C-compiled binaries for **6 of 18** suites, checksums match, 0.818–0.968 s compile time each. |
| Biggest optimizations | O(n log n) sort + container fast paths (107x sorting, 296x set_ops, 175x builtin_bulk); JIT (431x fibonacci); class/call fast paths (18.8x method_calls, 13.6x object_alloc, 8.05x function_calls); VM + guarded loop slots (4.24x–4.77x on integer/loop/branch suites). |
| Remaining compatibility limits | Generators/`async` stay on Tier 0; JIT covers pure-integer functions only; AOT is a 6/18 scalar subset with overflow error rather than BigInt promotion; traceback column differs between Tier 0 and VM/JIT; two CPython 3.14 fixture-drift cases; plan-only CLI flags still unimplemented. |

---

## 2. Method, environment and reproducibility

### 2.1 Environment and compiler flags

| Component | Details |
|---|---|
| Machine / OS | Windows 10 (`10.0.19045`), AMD64, Intel64 Family 6 Model 58 Stepping 9, 8 logical CPUs (shared development desktop, noisy) |
| NYXO (optimized) | `cargo build --release --offline`, rustc 1.101.0 (`4fe83d837 2026-12-22`), workspace release profile `lto = "thin"`, `codegen-units = 1`; binary SHA-256 `89bdc3cc…` |
| NYXO (original baseline) | Frozen `benchmarks/baselines/nyxo-0.1.0-original.exe`, SHA-256 `d7e98ac5…` (also language `nyxo-base` in the final run) |
| CPython | 3.14.7 (`C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe`). The specification anchors compatibility to 3.13; 3.14.7 is the installed reference on this machine and is reported by `diff_corpus.py`. |
| C++ | clang 23.1.7 (`x86_64-w64-mingw32-clang++`, llvm-mingw UCRT): `-O3 -march=native -std=c++20 -static -fno-exceptions -fno-rtti` |
| Rust | rustc 1.101.0 (`stable-x86_64-pc-windows-gnu`): `-C opt-level=3 -C target-cpu=native -C lto=thin -C codegen-units=1`; checksum passed through `std::hint::black_box` |
| AOT (`nyxo-aot`) | `nyxo build --aot` emits C; clang 23.1.7 compiles with `-O3 -march=native -std=gnu11 -static`. Compile time recorded separately: median 0.869 s, range 0.818–0.968 s for the 6 supported suites (sum 5.253 s). |

All compiler paths, versions, flags, executable hashes and AOT results are recorded in `benchmarks/results/raw/optimized-0.1.0/environment.json`; C++/Rust build details are also in `benchmarks/results/build/build_info.json` (tracked copy; generated into the git-ignored `benchmarks/build/`), and AOT details in `benchmarks/results/build/aot_info.json`.

### 2.2 Measurement protocol

- **18 in-process suites** (`benchmarks/suites/<name>/bench.{nyx,py,cpp,rs}`) plus two startup programs (`empty`, `imports`) cover the requested categories: integer/BigInt/float arithmetic, loops, nested loops, branch-heavy code, calls, recursion/Fibonacci, strings, lists, maps/dicts, sets, sorting, object allocation, attribute access (inside object_alloc and method_calls), method calls, matrix multiply, primes, file I/O, imports, startup and large-data builtins. See `benchmarks/README.md` for the mapping.
- Each in-process program times only the workload between its own monotonic clock calls (`time.perf_counter()` for NYXO/Python, `steady_clock`/`Instant` for C++/Rust) and prints `CHECKSUM <value>` then `ELAPSED_NS <int>`. Setup and printing are outside the timed region. Startup programs are timed externally as whole-process wall time and are never mixed into in-process results.
- **Warmups:** 3 discarded runs, then **25 measured runs** per suite/language. Repetitions are **interleaved/rotated** across languages so drift affects all languages evenly. Raw per-run samples are retained in `inprocess_raw.json` / `startup_raw.json`.
- **Statistics:** `n`, median, mean, min, max, stdev and P95 are stored per row in `inprocess_summary.{json,csv}` and `startup_summary.{json,csv}`. Headline tables use medians because the host is shared; distributions are in Appendix A/B and raw JSON.
- **Checksums:** every language produces the same checksum for every suite (verified by the runner and by a consistency check over the final summary; `nyxo-aot` included where supported).
- **C++ black-box caveat:** C++ sources print the computed checksum, so the result is observable, but C++20 has no standard `std::hint::black_box`; no explicit barrier was added. Measured C++ times are consistent with real executed work (e.g. `fib(24)` 0.153 ms vs `black_box`-protected Rust 0.172 ms), so they are not constant-folded. This is a hardening opportunity, not a reason to discount the C++ gap.
- **Drift caveat:** absolute medians vary between sessions (e.g. unpromoted suites moved 1.4–2x between the pre-promotion and final sets). The final set therefore includes the frozen original binary as `nyxo-base` in the same session; both baseline-vs-final and same-session ratios are reported.

### 2.3 Legacy 0.1.0 data is not used

The pre-existing 0.1.0 files (only 3 benchmarks, nanoseconds printed as microseconds, no C++ data, a Hello-World Rust stand-in, no checksums/repetitions) are archived in `benchmarks/results/legacy-0.1.0/` and audited in `docs/performance/BENCHMARK_AUDIT.md`. They are not cited as measurements anywhere in this report.

---

## 3. Results

### 3.1 Main table (median milliseconds; 25 runs)

`Base NYXO` = original 0.1.0 from `baseline-0.1.0`; `Final NYXO` = optimized default Tier 3 from `optimized-0.1.0`; `Speedup` = base / final; `Same-session` = `nyxo-base` / final within `optimized-0.1.0`; `AOT` = `nyxo-aot` where the suite compiles (— = outside the AOT subset).

| Suite | Base NYXO | Final NYXO | Speedup vs base | Same-session speedup | CPython | C++ | Rust | AOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bigint_arithmetic | 122.587 | 71.396 | 1.72x | 1.50x | 26.028 | 0.318 | 0.311 | — |
| branch_heavy | 249.907 | 58.886 | 4.24x | 3.77x | 71.314 | 0.318 | 0.292 | 4.200 |
| builtin_bulk | 350.590 | 2.004 | 174.97x | 176.59x | 0.438 | 0.236 | 0.164 | — |
| dict_ops | 250.967 | 6.701 | 37.45x | 37.75x | 1.062 | 0.073 | 0.075 | — |
| fibonacci_recursive | 426.656 | 0.989 | 431.21x | 336.31x | 18.246 | 0.153 | 0.172 | 0.764 |
| file_io | 10.685 | 9.121 | 1.17x | 1.04x | 3.069 | 1.582 | 1.605 | — |
| float_ops | 363.207 | 110.527 | 3.29x | 2.48x | 99.632 | 1.144 | 1.179 | 9.520 |
| function_calls | 511.269 | 63.527 | 8.05x | 6.67x | 56.282 | 0.573 | 0.805 | 3.134 |
| integer_arithmetic | 323.945 | 76.410 | 4.24x | 3.60x | 102.406 | 0.816 | 0.851 | 6.824 |
| list_ops | 197.565 | 85.971 | 2.30x | 2.22x | 68.930 | 0.216 | 0.250 | — |
| loops_nested | 269.478 | 56.449 | 4.77x | 4.07x | 87.110 | 0.378 | 0.404 | 0.453 |
| matrix_multiply | 16.779 | 8.673 | 1.93x | 1.79x | 4.854 | 0.007 | 0.055 | — |
| method_calls | 748.069 | 39.807 | 18.79x | 17.40x | 11.451 | 0.081 | 0.126 | — |
| object_alloc | 559.399 | 41.042 | 13.63x | 12.27x | 12.217 | 0.967 | 0.059 | — |
| primes_sieve | 55.162 | 25.939 | 2.13x | 2.08x | 19.817 | 0.075 | 0.108 | — |
| set_ops | 261.424 | 0.884 | 295.79x | 295.60x | 0.685 | 0.028 | 0.065 | — |
| sorting | 370.293 | 3.462 | 106.96x | 101.29x | 3.596 | 0.166 | 0.198 | — |
| string_ops | 72.073 | 32.951 | 2.19x | 2.01x | 11.314 | 0.522 | 0.314 | — |
| **Geometric mean** | — | — | **10.44x** | **9.42x** | NYXO 1.45x slower (geomean) | NYXO 81.8x slower | NYXO 77.8x slower | 6/18 suites |

**Ratios (other language / NYXO; >1 means NYXO faster):**

| Suite | CPython / NYXO | C++ / NYXO | Rust / NYXO | AOT / NYXO |
|---|---:|---:|---:|---:|
| bigint_arithmetic | 0.36x | 0.0045x | 0.0044x | — |
| branch_heavy | 1.21x | 0.0054x | 0.0050x | 0.07x |
| builtin_bulk | 0.22x | 0.1179x | 0.0819x | — |
| dict_ops | 0.16x | 0.0108x | 0.0112x | — |
| fibonacci_recursive | 18.44x | 0.1544x | 0.1742x | 0.77x |
| file_io | 0.34x | 0.1734x | 0.1760x | — |
| float_ops | 0.90x | 0.0104x | 0.0107x | 0.09x |
| function_calls | 0.89x | 0.0090x | 0.0127x | 0.05x |
| integer_arithmetic | 1.34x | 0.0107x | 0.0111x | 0.09x |
| list_ops | 0.80x | 0.0025x | 0.0029x | — |
| loops_nested | 1.54x | 0.0067x | 0.0072x | 0.01x |
| matrix_multiply | 0.56x | 0.0008x | 0.0063x | — |
| method_calls | 0.29x | 0.0020x | 0.0032x | — |
| object_alloc | 0.30x | 0.0236x | 0.0014x | — |
| primes_sieve | 0.76x | 0.0029x | 0.0042x | — |
| set_ops | 0.78x | 0.0319x | 0.0731x | — |
| sorting | 1.04x | 0.0479x | 0.0572x | — |
| string_ops | 0.34x | 0.0159x | 0.0095x | — |

- **NYXO vs C++:** default binary is 5.77x (`file_io`) to 1256.95x (`matrix_multiply`) slower; geometric mean 81.8x. The default JIT gets `fibonacci_recursive` to 6.48x C++ time, the only default suite under 8x.
- **NYXO vs Rust:** default binary is 5.68x (`file_io`) to 692.1x (`object_alloc`) slower; geometric mean 77.8x.
- **NYXO vs CPython:** wins on 5 suites (listed above); closest losses are `float_ops` (0.90x = 11% slower), `function_calls` (0.89x = 13% slower), `list_ops` (0.80x), `set_ops` (0.78x), `primes_sieve` (0.76x). Largest remaining losses: `dict_ops` 6.3x slower, `builtin_bulk` 4.6x, `method_calls` 3.5x, `object_alloc` 3.4x, `bigint_arithmetic` 2.7x, `string_ops` 2.9x.
- All 18 final medians are faster than the original baseline and faster than the same-session `nyxo-base` row.

### 3.2 Startup (whole-process wall time, median ms; 25 runs)

| Program | Original NYXO | Final NYXO | `nyxo-base` same session | CPython | C++ | Rust |
|---|---:|---:|---:|---:|---:|---:|
| empty | 6.488 | 6.663 | 6.633 | 33.820 | 6.537 | 5.780 |
| imports | 7.572 | 7.809 | 8.012 | 57.512 | 6.758 | 5.701 |

Startup is OS-process dominated: final NYXO is 5.1x (`empty`) and 7.4x (`imports`) faster than CPython, within 0.13–1.05 ms of C++ (1.02x/1.16x slower) and 0.88–2.1 ms of Rust (1.15x/1.37x slower). Changes between original and final startup are within process noise (`nyxo-base`/final ratios 1.00x and 1.03x). Startup is also preserved separately in `optimized-0.1.0-startup/`.

### 3.3 Tier sweep (same final binary, 7 runs + 1 warmup, 10 suites; directional)

`tier0-0.1.0` … `tier3-0.1.0` were run with `--tier 0/1/2/3`, `--langs nyxo`, no startup. **Note:** Tier 0 in the final binary still includes the shared interpreter fast paths, so it is not the frozen original binary; and 7 runs are noisy, so differences on non-JIT suites are directional only.

| Suite | Tier 0 (ms) | Tier 1 (ms) | Tier 2 (ms) | Tier 3 (ms) | Tier 0 / Tier 1 | Tier 1 / Tier 3 |
|---|---:|---:|---:|---:|---:|---:|
| bigint_arithmetic | 81.398 | 92.250 | 92.132 | 90.698 | 0.88x | 1.02x |
| branch_heavy | 111.418 | 66.310 | 68.579 | 70.247 | 1.68x | 0.94x |
| dict_ops | 6.629 | 6.695 | 7.072 | 6.687 | 0.99x | 1.00x |
| fibonacci_recursive | 159.775 | 56.147 | 60.740 | **0.972** | 2.85x | **57.76x** |
| float_ops | 147.002 | 111.025 | 129.863 | 114.718 | 1.32x | 0.97x |
| function_calls | 225.354 | 96.043 | 119.064 | **73.248** | 2.35x | **1.31x** |
| integer_arithmetic | 123.513 | 77.740 | 73.584 | 88.036 | 1.59x | 0.88x |
| loops_nested | 102.257 | 57.962 | 61.752 | 55.765 | 1.76x | 1.04x |
| method_calls | 83.246 | 39.004 | 42.659 | 44.967 | 2.13x | 0.87x |
| object_alloc | 70.987 | 43.153 | 41.343 | 41.666 | 1.65x | 1.04x |

Read this as: the VM tier (Tier 1, which already includes slot frames and guarded top-level loop promotion) is a large win over the interpreter (1.3–2.9x on the compute/call/object suites; bigint 0.88x and dict 0.99x are not wins in this 7-run sweep). Tier 3 is decisive on `fibonacci_recursive` (0.972 vs 60.740 ms at Tier 2, ~62x) and clearly helps `function_calls` (73.248 vs 119.064 ms at Tier 2; JIT applies to the hot called helper).

**Tier 2 is inconclusive in this sweep, and the report does not claim a broad Tier 2 win.** Tier 2 medians differed from Tier 1 by −5.3% to +24.0%: faster on `integer_arithmetic` (−5.3%) and `object_alloc` (−4.2%), slower on `function_calls` (+24.0%), `float_ops` (+17.0%), `method_calls` (+9.4%), `fibonacci_recursive` (+8.2%), `loops_nested` (+6.5%), `dict_ops` (+5.6%) and `branch_heavy` (+3.4%). The per-run ranges overlap heavily (e.g. Tier 1 `float_ops` 105.08–131.92 ms vs Tier 2 113.08–162.59 ms; Tier 1 `function_calls` 93.44–108.94 ms vs Tier 2 95.00–132.80 ms; full per-run samples are in each `tier*/inprocess_raw.json`). Tier 3 also includes Tier 2 specialization and does not repeat most of those increases on non-JIT suites (`float_ops` 114.718, `loops_nested` 55.765, `dict_ops` 6.687, `branch_heavy` 70.247 ms), so the Tier 1→2 differences are treated as 7-run measurement variation, not a durable effect. Likewise, Tier 3 vs Tier 2 on non-JIT suites is mixed and within run-to-run variation (e.g. `integer_arithmetic` 88.036 vs 73.584 ms) and no Tier 3 slowdown is claimed; a dedicated higher-repetition tier experiment would be needed to resolve these small deltas.

### 3.4 AOT results (6 supported suites)

| Suite | AOT (ms) | CPython (ms) | C++ (ms) | AOT vs CPython | AOT time / C++ time | Compile time (s) |
|---|---:|---:|---:|---:|---:|---:|
| branch_heavy | 4.200 | 71.314 | 0.318 | 16.98x faster | 13.2x slower | 0.968 |
| fibonacci_recursive | 0.764 | 18.246 | 153.0 µs | 23.89x faster | 4.99x slower | 0.857 |
| float_ops | 9.520 | 99.632 | 1.144 | 10.47x faster | 8.32x slower | 0.827 |
| function_calls | 3.134 | 56.282 | 0.573 | 17.96x faster | 5.47x slower | 0.818 |
| integer_arithmetic | 6.824 | 102.406 | 0.816 | 15.01x faster | 8.36x slower | 0.902 |
| loops_nested | **0.453** | 87.110 | 0.378 | 192.47x faster | **1.20x slower** | 0.882 |

AOT output is genuinely standalone (interpreter not linked), every checksum matches, and it beats CPython on all six supported suites. It is still slower than clang-compiled C++ on all six. The other 12 suites fail AOT compilation with `error[NYX0001]` diagnostics and are not measured as AOT (recorded in `benchmarks/results/build/aot_info.json`).

---

## 4. Answers to the 12 evaluation questions

### 4.1 What was NYXO's original performance?

From the trusted `baseline-0.1.0` set (25 runs, frozen original binary `d7e98ac5…`): medians ranged from **10.685 ms** (`file_io`) and **16.779 ms** (`matrix_multiply`) up to **748.069 ms** (`method_calls`), **559.399 ms** (`object_alloc`), **511.269 ms** (`function_calls`), **426.656 ms** (`fibonacci_recursive`), **370.293 ms** (`sorting`) and **363.207 ms** (`float_ops`). Key compute suites: `integer_arithmetic` 323.945 ms, `loops_nested` 269.478 ms, `branch_heavy` 249.907 ms, `bigint_arithmetic` 122.587 ms, `string_ops` 72.073 ms, `primes_sieve` 55.162 ms.

Against the same baseline session's comparators, original NYXO was **slower than CPython on all 18 suites**, geometric mean **14.09x slower** (range 1.39x on `file_io` to 813x on `builtin_bulk`), **~848x slower than C++** (range 5.24x to 9270x), and **~809x slower than Rust** (range 4.82x to 9323x). Startup was 6.488 ms (`empty`) and 7.572 ms (`imports`), already faster than CPython (33.056 / 57.250 ms) and close to C++/Rust.

### 4.2 What is the optimized performance?

Final default build (`optimized-0.1.0`, 25 runs, interleaved, SHA-256 `89bdc3cc…`), medians in ms:

`fibonacci_recursive` **0.989** (JIT), `set_ops` **0.884**, `builtin_bulk` **2.004**, `sorting` **3.462**, `dict_ops` **6.701**, `matrix_multiply` **8.673**, `file_io` **9.121**, `primes_sieve` **25.939**, `string_ops` **32.951**, `method_calls` **39.807**, `object_alloc` **41.042**, `loops_nested` **56.449**, `branch_heavy` **58.886**, `function_calls` **63.527**, `bigint_arithmetic` **71.396**, `integer_arithmetic` **76.410**, `list_ops` **85.971**, `float_ops` **110.527**.

AOT-compiled medians for the 6 supported suites: `loops_nested` **0.453**, `fibonacci_recursive` **0.764**, `function_calls` **3.134**, `branch_heavy` **4.200**, `integer_arithmetic` **6.824**, `float_ops` **9.520** ms. Startup is 6.663 ms (`empty`) and 7.809 ms (`imports`). Per-run spread (min/mean/max/stdev/P95) is in Appendix A and the raw CSV/JSON.

### 4.3 How much faster is NYXO now?

- **Versus the committed original baseline:** **10.44x geometric-mean speedup** across 18 suites; **18/18 suites faster**, range **1.17x** (`file_io`) to **431.21x** (`fibonacci_recursive`); median speedup 4.51x.
- **Versus the same-session frozen original (`nyxo-base`):** **9.42x geometric-mean speedup**, range 1.04x–336.31x, median 3.92x. This is the drift-resistant number and agrees closely with the baseline ratio.
- Largest speedups: `fibonacci_recursive` 431.21x, `set_ops` 295.79x, `builtin_bulk` 174.97x, `sorting` 106.96x, `dict_ops` 37.45x, `method_calls` 18.79x, `object_alloc` 13.63x, `function_calls` 8.05x, `loops_nested` 4.77x, `branch_heavy` 4.24x, `integer_arithmetic` 4.24x.
- Smallest gains: `file_io` 1.17x (no targeted I/O rewrite; OS-dominated) and `bigint_arithmetic` 1.72x (boxed BigInt path remains).

### 4.4 How does NYXO compare against CPython?

- **Wins (5/18):** `fibonacci_recursive` **18.44x faster** (0.989 vs 18.246 ms), `loops_nested` **1.54x** (56.449 vs 87.110), `integer_arithmetic` **1.34x** (76.410 vs 102.406), `branch_heavy` **1.21x** (58.886 vs 71.314), `sorting` **1.04x** (3.462 vs 3.596).
- **Losses (13/18):** `float_ops` 0.90x (11% slower), `function_calls` 0.89x, `list_ops` 0.80x, `set_ops` 0.78x, `primes_sieve` 0.76x, `matrix_multiply` 0.56x, `bigint_arithmetic` 0.36x, `string_ops` 0.34x, `file_io` 0.34x, `object_alloc` 0.30x, `method_calls` 0.29x, `builtin_bulk` 0.22x, `dict_ops` 0.16x.
- **Geometric mean:** NYXO is **1.45x slower** than CPython across the 18 suites (`CPython/NYXO` geomean 0.69x) because the remaining container/object/string losses outweigh the five wins.
- **AOT subset:** AOT beats CPython on all 6 supported suites by 10.47x–192.47x (see §3.4).
- **Startup:** NYXO is faster than CPython on both startup programs: 6.663 vs 33.820 ms (`empty`, 5.1x) and 7.809 vs 57.512 ms (`imports`, 7.4x).

### 4.5 How does NYXO compare against optimized C++?

The default optimized NYXO is **slower than C++ on all 18 suites**: slowdown factors from **5.77x** (`file_io`, 9.121 vs 1.582 ms) and **6.48x** (`fibonacci_recursive`, 0.989 vs 0.153 ms) to **1256.95x** (`matrix_multiply`, 8.673 vs 0.0069 ms); geometric mean **81.8x slower**. Per-suite `C++/NYXO` ratios are in §3.1.

The AOT path is much closer on the 6 suites it supports: **1.20x** slower on `loops_nested` (0.453 vs 0.378 ms — the best NYXO result relative to C++ in this suite), **4.99x** on `fibonacci_recursive`, **5.47x** on `function_calls`, **8.32x** on `float_ops`, **8.36x** on `integer_arithmetic`, **13.2x** on `branch_heavy`. Even AOT does not beat C++ on any suite.

### 4.6 How does NYXO compare against optimized Rust?

Default NYXO is **slower than Rust on all 18 suites**: **5.68x** (`file_io`, 9.121 vs 1.605 ms) and **5.74x** (`fibonacci_recursive`, 0.989 vs 0.172 ms) at the closest, up to **692.1x** (`object_alloc`, 41.042 vs 0.0593 ms); geometric mean **77.8x slower**. Startup is 1.15x (`empty`) and 1.37x (`imports`) slower than Rust. AOT binaries were compared primarily against C++/CPython in §3.4, but are likewise slower than Rust (e.g. `loops_nested` 0.453 vs 0.404 ms).

### 4.7 Which workloads genuinely beat C++?

**None.** Zero of the 18 default runs and zero of the 6 AOT runs are faster than the corresponding optimized C++ binary. The closest is AOT `loops_nested` at 1.20x C++ time (0.453 vs 0.378 ms). The ambition to beat C++ on selected workloads was not reached; no benchmark or ratio is claimed as a C++ win.

### 4.8 Which workloads still lose?

- **Against C++ and Rust:** all 18 suites (default path), and all 6 AOT-supported suites against C++.
- **Against CPython (13 of 18):** `bigint_arithmetic`, `builtin_bulk`, `dict_ops`, `file_io`, `float_ops`, `function_calls`, `list_ops`, `matrix_multiply`, `method_calls`, `object_alloc`, `primes_sieve`, `set_ops`, `string_ops`. The nearest misses are `float_ops` (11% slower) and `function_calls` (13% slower); the largest are `dict_ops` (6.3x slower), `builtin_bulk` (4.6x), `method_calls` (3.5x) and `object_alloc` (3.4x).
- **Startup:** NYXO loses to C++ (by 0.13 ms empty, 1.05 ms imports) and Rust (by 0.88 ms, 2.11 ms), though it beats CPython.
- **AOT vs C++:** all 6 supported suites lose (1.20x–13.2x).

### 4.9 What JIT features are implemented?

Tier 3 (`crates/nyx_runtime/src/jit.rs`, commit `95a4153`) is a **narrow native JIT**, not a general-purpose JIT:

- **Selection:** hot functions (`call_count >= JIT_THRESHOLD = 64`, positional args, no keywords, exact arity ≤ 8) compile lazily and cache native code on the `Function`; functions outside the subset are marked `jit_dead` and stay on Tier 1/0; `MAX_BAILOUTS = 16` disables a function after repeated guard failures. `--tier 2`/`--no-jit` disables Tier 3.
- **Supported language subset:** integer literals (small ints), parameters and locals, `+`, `-`, `*`, `//`, `%`, unary `+`/`-`/`not`, single comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), conditional expressions, `if`/`else` statements, assignment and `+=`/`-=`/`*=` on names, `pass`, integer `return`, and direct self-recursion with matching arity.
- **Code generation:** hand-written x86-64 assembler emitting Microsoft x64 ABI code into a `VirtualAlloc` RWX page, flushed with `FlushInstructionCache`. Signature: `fn(args: *const i64, out: *mut i64, depth: u64, limit: u64) -> u64` (0 ok, 1 bailout, 2 recursion-limit exceeded).
- **Guards and exact semantics:** every add/sub/mul/negation checks the overflow flag; division/modulo check zero divisors and implement Python floor-division/modulo signs; any guard failure returns bailout, the call is re-run by the Tier 1 bytecode VM (which promotes to BigInt or raises the Python error), and the bailout counter increments. Recursion depth is propagated so the VM raises `RecursionError`. Self-recursive calls verify the function name still resolves to the same function object, preserving rebinding semantics.
- **Not implemented (do not treat as a complete JIT):** loops/`break`/`continue`/OSR, floats/strings/BigInt/containers/classes/exceptions, calls to other functions, argument keywords/defaults/varargs, GC stack maps or safepoints (unnecessary only because the subset never allocates or touches GC objects), non-x86-64/non-Windows targets, and general deoptimization state beyond whole-call bailout.

Measured JIT effect: `fibonacci_recursive` 0.989 ms vs 426.656 ms baseline (**431x**; 18.44x faster than CPython; 6.48x slower than C++; tier sweep Tier 2 60.740 ms → Tier 3 0.972 ms), `function_calls` 63.527 ms vs 511.269 ms baseline (Tier 1 96.043 → Tier 3 73.248 ms in the 7-run sweep). Functions outside the subset stay on the VM/interpreter.

### 4.10 Does native compilation work?

**Yes, for the documented scalar subset — not for the whole language.**

- `nyxo build --aot FILE [-o OUT]` (commit `d88a478`, `aot.rs`) parses the source, emits standalone C with an embedded minimal runtime, and invokes `NYXO_CC` (or `clang`/`gcc`/`cc`) with `-O3 -march=native -std=gnu11 -static`. The output does not link or require `nyxo.exe`.
- **6 of 18 benchmark suites compile and pass checksum verification:** `branch_heavy`, `fibonacci_recursive`, `float_ops`, `function_calls`, `integer_arithmetic`, `loops_nested`; compile times 0.818–0.968 s (median 0.869 s, total 5.253 s), recorded in `benchmarks/results/build/aot_info.json` and `environment.json`.
- **12 suites are rejected at compile time** with line-numbered `error[NYX0001]` diagnostics (lists/dicts/sets, strings methods, classes/methods, imports other than `time`, exceptions, generators, etc.). They are not silently skipped or miscompiled.
- AOT is a real win where it applies: all 6 supported suites beat CPython (10.47x–192.47x) and `loops_nested` reaches 0.453 ms (1.20x C++ time), but it is still slower than C++ on every supported suite. BigInt promotion is not part of the AOT subset; integer overflow terminates with an error rather than promoting to BigInt.

### 4.11 Which optimizations produced the largest improvements?

Ranked by measured impact (full commit-by-commit log in `docs/performance/OPTIMIZATION_LOG.md`):

1. **Container/sort/interpreter fast paths (`9df893e`)** — `sorting` 370.293 → 3.462 ms (**106.96x**), `set_ops` 261.424 → 0.884 ms (**295.79x**), `builtin_bulk` 350.590 → 2.004 ms (**174.97x**); with the dict deletion log (`2d8e921`) `dict_ops` 250.967 → 6.701 ms (**37.45x**). These largest factors came from removing quadratic sort and linear bucket/deletion scans.
2. **Tier 3 JIT (`95a4153`)** — `fibonacci_recursive` 426.656 → 0.989 ms (**431.21x**; same-session 336.31x), the single largest non-quadratic win; `function_calls` benefits from JIT-compiled helper calls (8.05x overall vs baseline).
3. **Class/method/constructor fast paths, MRO cache, FNV name maps, pooled frames (`5eb2f32`, `c56b350`)** — `method_calls` 748.069 → 39.807 ms (**18.79x**), `object_alloc` 559.399 → 41.042 ms (**13.63x**), `function_calls` 511.269 → 63.527 ms (**8.05x**).
4. **Bytecode VM/verifier + slot frames (`dd46eb8`) and guarded top-level loop slot promotion (`9f1c204`)** — `loops_nested` 269.478 → 56.449 ms (**4.77x**; 4.07x same-session), `branch_heavy` 4.24x, `integer_arithmetic` 4.24x, `float_ops` 3.29x. VM only (Tier 1, which already includes slot-mode frames and guarded top-level loop promotion; loop promotion is active whenever the VM is enabled and is not gated on Tier 2) gives 1.3–2.9x over Tier 0 on the compute/call/object suites in the 7-run sweep; Tier 2 adds only integer feedback specialization, and its isolated effect is inconclusive in the 7-run sweep (Tier 2 medians ranged from 5% faster to 24% slower than Tier 1 across the 10 suites, with overlapping per-run ranges; see §3.3).
5. **AOT C backend (`d88a478`)** — up to 192x vs CPython and 1.20x vs C++ on `loops_nested`, but only 6/18 suites.
6. **Smaller/remaining:** BigInt operations improved only 1.72x (still 2.7x slower than CPython, 225x slower than C++); `file_io` improved 1.17x (no targeted rewrite); `float_ops` still 11% slower than CPython.

*Caveat:* no OS sampling profiler trace (ETW/WPR/VS Profiler) was captured in this environment; attribution is from per-suite timings, cross-language gaps, WIP checkpoints and per-commit verification, not from instruction-level profiles.

### 4.12 What compatibility limitations remain?

- **Tier 0 is retained and is the reference.** `--tier 0` runs the tree-walking interpreter. Generators and `async` functions stay on Tier 0. Closures, `try`/exceptions, comprehensions, varargs and other constructs not lowered by the slot-mode compiler fall back to env-mode chunks or the interpreter (`ExecStmt`/`EvalExpr`); Tier 1/2/3 are optimizations, not a second semantics.
- **JIT is intentionally partial.** No loops, floats, strings, BigInt, containers, classes, exceptions, or calls other than direct self-recursion; no GC safepoints/stack maps; x86-64 Windows ABI only; whole-call bailout rather than per-instruction deopt; 16-bailout cap. A general optimizing JIT (the planning Cranelift/LLVM tiers of ADR-0003) is not implemented; see ADR-0009.
- **AOT is a scalar subset.** Only 6/18 benchmark suites compile; no lists/dicts/classes/imports beyond `time`/exceptions/generators/string methods; BigInt promotion is replaced by a runtime overflow error inside the subset; no embedded interpreter, static import linking, cross-compilation or `--aot=auto|strict`; output depends on the host C compiler and `-march=native` (not portable across CPUs).
- **Traceback columns:** for some runtime errors the Tier 0 traceback arrow points at the statement-start column while VM/JIT point at the failing expression column (pre-existing; e.g. `x = n`). Error class and message match, and the cross-tier test compares those.
- **Windows `os.environ` casing fix (`a715f3a`):** keys are uppercased to match CPython's `nt.environ`; this fixed differential failures in `glob_shutil.nyx` and `io_os_datetime.nyx` and is a compatibility fix, not a limitation.
- **Differential corpus:** `tools/diff_corpus.py` reports 161/163 agreement; the two failures are `keyword_module` and `token_module`, where CPython 3.14 output differs from the recorded `.expected` file while NYXO still matches `.expected` (`cpython_ok=False nyxo_ok=True`). The specification anchors compatibility to CPython 3.13 while the installed reference is 3.14.7. `tools/gen/*diff.py` results are reported in §5.
- **CLI scope:** only `run` (with `--tier`/`--no-jit`), `check`, `build` (directory/file check plus `--aot`), `fmt`, `test`, `repl`, `version`/`help` exist in 0.1.0; the planned Phase 9 commands/options in `docs/spec/08-cli-and-tooling.md` (package manager, LSP/DAP, `--opt`, `--jit`, profiling, `-m`, `-c`, etc.) are not implemented. Unknown options are rejected.
- **Bottleneck/benchmark limits:** BigInt-heavy, object-heavy and container-heavy code still lose to CPython/C++/Rust; all suites lose to C++/Rust. No OS profiler trace, noisy shared host, C++ lacks an explicit black-box barrier, and the suite has 18 in-process workloads covering the 23 requested categories (some categories such as attribute access are folded into `object_alloc`/`method_calls`; there is no separate attribute-only workload).
- **Packaging:** the optimized `release/nyxo.exe` is updated; the legacy `nyxo-setup-0.1.0.exe` installer and `nyxo-source-0.1.0.zip` in `release/` remain the original 0.1.0 bootstrap artifacts because Inno Setup is not available on this host (see `release/README.md`). The frozen original runtime is preserved as `benchmarks/baselines/nyxo-0.1.0-original.exe`.

---

## 5. Verification and test results

All commands were run in the repository on the final source/binary state (runtime commit `9f1c204`, binary SHA-256 `89bdc3cc…`) unless noted. Saved outputs: `docs/performance/verification/cargo_test_final.txt`, `nyxo_test_final.txt`, `diff_corpus_final.txt` and `gen_diff_final.txt`.

| Check | Result |
|---|---|
| `cargo test --offline` | **PASS, exit 0**: `nyx_runtime` lib **52 passed, 0 failed**; `corpus.rs` **5 passed, 0 failed**; `tiers.rs` **1 passed, 0 failed** (one test loops over **22 inline programs**, comparing stdout and error class/message across tiers 0, 1, 2, 3); frontend/CLI test binaries 0 tests. |
| `nyxo test crates\nyx_runtime\tests\cases` | **PASS**: `test: 180 cases, 0 failures`, exit 0 (final release binary, default Tier 3). |
| Cross-tier equivalence (`crates/nyx_runtime/tests/tiers.rs`) | **PASS** for 22 programs including integer overflow/BigInt promotion, floor-div/mod signs, JIT recursion/guards/bailouts/div-zero/recursion error, defaults/keywords, plain classes/inheritance/super, closures, exceptions, tracebacks, dict/set/sort, strings, loops, promoted top-level loops + guard fallback + errors, generators on interpreter, booleans/chained comparisons, globals and mixed numerics. |
| `python tools/diff_corpus.py --nyxo <release>` | **161/163 agree with CPython 3.14.7**; 2 `FAIL`s: `keyword_module: cpython_ok=False nyxo_ok=True`, `token_module: cpython_ok=False nyxo_ok=True` (CPython 3.14 fixture drift; NYXO matches recorded `.expected`). |
| `python tools\gen\bigintdiff.py` | **71 cases, 0 differences**, exit 0. |
| `python tools\gen\*diff.py` (all 20 scripts) | **All 20 exited 0 with 0 differences** on the final binary (details in the note below). |
| Benchmark checksums | All 18 final suites agree across `nyxo`, `nyxo-base`, `python`, `cpp`, `rust` and (where built) `nyxo-aot`; AOT supported suites match too. |
| `benchmarks/runner/compare_results.py` regression gate | `wip-promote` vs `optimized-0.1.0-pre-promotion`: 0 regressions, 0 checksum mismatches on the four shared suites (`wip-promote/compare-wip-promote-vs-pre-promotion.{json,md}`); final vs baseline comparison also passes with 18/18 NYXO improvements (see `optimized-0.1.0/compare-baseline-vs-optimized.*`). |
| Release build | `cargo build --release --offline` succeeded; final binary `--version` prints `nyxo 0.1.0 (tiered: interpreter, bytecode VM, specialization, native JIT)`; copied to `release/nyxo.exe` and hash recorded in `release/checksums.txt` and `release/README.md`. |
| AOT smoke/AOT suite build | `build_aot.py` built 6/18 binaries, all ran with matching checksums; 12/18 produced documented `error[NYX0001]` diagnostics. |

*`tools/gen/*diff.py` final-run record (final release binary, `PYTHONUTF8=1`, all 20 scripts exit 0):* `base64diff` 470 cases / 0 differences; `bigintdiff` 71 / 0; `binasciidiff` 86 / 0; `bisectdiff` 58 / 0; `bytearraydiff` 195 / 0; `caldiff` 86 cases, 0 failures; `copydiff` 95 / 0; `decdiff` 0 differences; `difflibdiff` 333 cases, 1,567 lines / 0; `heapqdiff` 70 / 0; `htmldiff` 3,380 / 0; `justdiff` 393 lines / 0; `lookupdiff` 149,791 names / 0; `mrodiff` 57 cases, 115 lines / 0; `normdiff` 23,428 lines / 0; `rediff` 45,942 cases / 0; `reprdiff` 0; `structdiff` 153 / 0; `textwrapdiff` 45 / 0; `ucdiff` 0. The decoded run log is saved at `docs/performance/verification/gen_diff_final.txt` (see also `docs/performance/OPTIMIZATION_LOG.md`).

*Documentation validator:* `python tools\validate_docs.py` reports YAML 0 errors, EBNF 0 errors, traceability 0 errors and no broken links or table warnings in any file added or changed by this program. It still exits 1 on this checkout because of pre-existing issues outside this work: 413 broken links and 53 table warnings, all in vendored `editors/vscode/node_modules/**/README.md`, plus version-mention warnings in historical session logs. None of the changed/new documentation files appear in the broken-link or table-warning output.

---

## 6. Commits and deliverables

### 6.1 Commit history of the performance program

| Commit | Summary |
|---|---|
| `c3832c4` | `bench: add verified four-language benchmark suite and 0.1.0 baseline` — 18 suites, startup, runner, frozen original baseline, legacy archive; baseline 25-run set. |
| `9df893e` | `perf(runtime): interpreter fast paths, indexed dict/set, boxed errors, O(n log n) sort` |
| `dd46eb8` | `feat(vm): bytecode compiler, verifier and stack VM with slot frames` |
| `95a4153` | `feat(jit): Tier 3 x86-64 native JIT for hot integer functions` |
| `d88a478` | `feat(aot): nyxo build --aot numeric-subset C backend; interleaved runner` |
| `5eb2f32` | `perf(attrs): cache class MRO and add plain-class attribute fast path` |
| `2d8e921` | `perf(dict): make indexed removal O(log n + bucket) with a deletion log` |
| `c56b350` | `perf(calls): plain-class method/constructor paths, FNV name maps, pooled VM frames` |
| `a715f3a` | `fix: Windows os.environ case parity, cross-tier tests, regression comparison tool` |
| `9f1c204` | `perf: promote pure top-level loops to guarded slot frames` |

### 6.2 Deliverables map

| Deliverable | Where |
|---|---|
| Reliable four-language benchmarks (plus AOT + frozen baseline) | `benchmarks/suites/`, `benchmarks/startup/`, `benchmarks/runner/bench_runner.py`, `build_benchmarks.py` |
| Bytecode VM + verifier | `crates/nyx_runtime/src/vm.rs` |
| Tiered JIT | `crates/nyx_runtime/src/jit.rs`; CLI `--tier`, `--no-jit`; ADR-0009 |
| Native compilation where feasible | `crates/nyx_runtime/src/aot.rs`; `nyxo build --aot`; `benchmarks/runner/build_aot.py` |
| Integer fast paths | `vm.rs` `BinaryInt`/`CompareInt`; shared interpreter arithmetic fast paths (`9df893e`); slot promotion (`9f1c204`) |
| Optimized function calls | plain-class method/constructor fast paths, pooled frames (`c56b350`); JIT self-recursion (`95a4153`) |
| Inline caching | MRO cache (`5eb2f32`); plain-class attribute/method dispatch; cached module MRO; cached function chunks/JIT code (`function_chunk`, `jit_code`) |
| Reduced allocation overhead | pooled VM frames/value stacks/slot frames, FNV `StrMap` for class attrs/env, dict deletion log; shared interpreter fast paths |
| Performance regression tests | `benchmarks/runner/compare_results.py`; `crates/nyx_runtime/tests/tiers.rs`; VM/JIT unit tests in `vm.rs`/`jit.rs` |
| Updated architecture docs | `docs/performance/ARCHITECTURE_AUDIT.md`, `BENCHMARK_AUDIT.md`, `OPTIMIZATION_LOG.md`, `docs/adr/0009-tiered-execution-implementation.md` |
| Benchmark source | `benchmarks/suites/*/bench.{nyx,py,cpp,rs}`, `benchmarks/startup/` |
| Raw benchmark results | `benchmarks/results/raw/` (authoritative `optimized-0.1.0`, `baseline-0.1.0`, `tier*-0.1.0`, WIP/noisy sets, archive `legacy-0.1.0`) |
| Before/after reports | `benchmarks/NYXO_PERFORMANCE_REPORT.md` (this file), `docs/performance/OPTIMIZATION_LOG.md` |
| Desktop report | `C:\Users\hp\OneDrive\Desktop\NYXO_PERFORMANCE_REPORT.md` (copy of this file) |
| Updated CLI documentation | `docs/spec/08-cli-and-tooling.md` (§3.1, §4.1), CLI `--help` in `crates/nyxo_cli/src/main.rs` |
| Release-ready optimized build | `release/nyxo.exe` (SHA-256 `89bdc3cc…`), `release/checksums.txt`, `release/README.md`, `RELEASE_NOTES.md`; workspace build verified |

### 6.3 Raw-data references

- Final authoritative set: `benchmarks/results/raw/optimized-0.1.0/{environment.json,inprocess_raw.json,inprocess_summary.json,inprocess_summary.csv,startup_raw.json,startup_summary.json,startup_summary.csv,compare-baseline-vs-optimized.json,compare-baseline-vs-optimized.md}`
- Trusted original baseline: `benchmarks/results/raw/baseline-0.1.0/`
- Same final binary tier sweep: `benchmarks/results/raw/tier{0,1,2,3}-0.1.0/`
- Dedicated quiet startup run: `benchmarks/results/raw/optimized-0.1.0-startup/`
- Pre-promotion candidate (historical only): `benchmarks/results/raw/optimized-0.1.0-pre-promotion/`
- Development checkpoints: `benchmarks/results/raw/wip-*/` (partial, directional only)
- Rejected noisy run: `benchmarks/results/raw/optimized-0.1.0-noisy/` (not used for any claim)
- Untrusted legacy 0.1.0 files: `benchmarks/results/legacy-0.1.0/`
- Provenance of every set: `benchmarks/results/README.md`; methodology: `docs/performance/BENCHMARK_AUDIT.md`; architecture: `docs/performance/ARCHITECTURE_AUDIT.md`; per-commit log: `docs/performance/OPTIMIZATION_LOG.md`.

---

## Appendix A — Final NYXO statistics (ms, 25 runs, `optimized-0.1.0`)

| Suite | Median | Mean | Min | Max | Stdev | P95 |
|---|---:|---:|---:|---:|---:|---:|
| bigint_arithmetic | 71.396 | 71.492 | 68.046 | 75.612 | 1.711 | 74.543 |
| branch_heavy | 58.886 | 58.620 | 48.489 | 65.665 | 4.379 | 65.235 |
| builtin_bulk | 2.004 | 1.988 | 1.611 | 2.183 | 0.136 | 2.176 |
| dict_ops | 6.701 | 6.723 | 6.335 | 7.443 | 0.252 | 7.171 |
| fibonacci_recursive | 0.989 | 0.992 | 0.937 | 1.166 | 0.047 | 1.062 |
| file_io | 9.121 | 9.157 | 8.233 | 10.336 | 0.468 | 9.698 |
| float_ops | 110.527 | 115.206 | 101.079 | 160.192 | 14.270 | 154.929 |
| function_calls | 63.527 | 63.548 | 57.338 | 68.090 | 2.323 | 67.614 |
| integer_arithmetic | 76.410 | 78.492 | 69.944 | 101.076 | 7.940 | 95.943 |
| list_ops | 85.971 | 92.751 | 76.867 | 128.479 | 15.184 | 125.755 |
| loops_nested | 56.449 | 60.945 | 45.641 | 124.248 | 15.383 | 84.073 |
| matrix_multiply | 8.673 | 9.159 | 7.291 | 15.821 | 1.823 | 12.511 |
| method_calls | 39.807 | 43.573 | 35.045 | 68.579 | 8.728 | 66.043 |
| object_alloc | 41.042 | 41.353 | 38.133 | 46.772 | 1.850 | 45.102 |
| primes_sieve | 25.939 | 26.635 | 22.819 | 32.160 | 2.634 | 31.471 |
| set_ops | 0.884 | 0.838 | 0.625 | 1.339 | 0.179 | 1.229 |
| sorting | 3.462 | 3.522 | 3.250 | 3.917 | 0.185 | 3.897 |
| string_ops | 32.951 | 35.129 | 27.033 | 53.921 | 7.234 | 50.698 |

## Appendix B — Original NYXO statistics (ms, 25 runs, `baseline-0.1.0`)

| Suite | Median | Mean | Min | Max | Stdev | P95 |
|---|---:|---:|---:|---:|---:|---:|
| bigint_arithmetic | 122.587 | 122.018 | 105.910 | 132.964 | 6.969 | 132.184 |
| branch_heavy | 249.907 | 253.361 | 231.860 | 289.874 | 15.107 | 285.359 |
| builtin_bulk | 350.590 | 352.810 | 346.722 | 383.474 | 7.178 | 359.683 |
| dict_ops | 250.967 | 255.686 | 243.848 | 318.832 | 16.569 | 290.879 |
| fibonacci_recursive | 426.656 | 506.833 | 373.530 | 827.417 | 144.912 | 786.070 |
| file_io | 10.685 | 11.522 | 9.611 | 16.563 | 1.926 | 15.280 |
| float_ops | 363.207 | 398.465 | 308.814 | 620.603 | 92.740 | 585.186 |
| function_calls | 511.269 | 546.658 | 478.621 | 737.343 | 75.500 | 713.786 |
| integer_arithmetic | 323.945 | 336.493 | 272.765 | 482.569 | 54.625 | 456.609 |
| list_ops | 197.565 | 209.531 | 168.264 | 282.813 | 32.831 | 275.765 |
| loops_nested | 269.478 | 280.044 | 206.953 | 394.224 | 51.557 | 381.638 |
| matrix_multiply | 16.779 | 16.844 | 14.355 | 19.339 | 1.329 | 19.172 |
| method_calls | 748.069 | 773.491 | 699.392 | 897.078 | 64.157 | 890.192 |
| object_alloc | 559.399 | 565.624 | 538.614 | 636.264 | 23.866 | 606.185 |
| primes_sieve | 55.162 | 55.656 | 49.998 | 63.497 | 3.287 | 63.447 |
| set_ops | 261.424 | 266.478 | 247.589 | 308.288 | 15.142 | 293.607 |
| sorting | 370.293 | 379.396 | 346.956 | 464.077 | 35.098 | 449.610 |
| string_ops | 72.073 | 77.839 | 57.355 | 134.450 | 18.967 | 120.439 |

## Appendix C — Final startup statistics (ms, 25 runs)

| Program | Language | n | Median | Mean | Min | Max | Stdev | P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| empty | nyxo | 25 | 6.663 | 6.789 | 5.998 | 8.029 | 0.541 | 7.839 |
| empty | nyxo-base | 25 | 6.633 | 6.873 | 5.718 | 8.236 | 0.594 | 8.027 |
| empty | python | 25 | 33.820 | 34.413 | 31.833 | 43.738 | 2.629 | 38.915 |
| empty | cpp | 25 | 6.537 | 6.736 | 6.146 | 7.765 | 0.479 | 7.719 |
| empty | rust | 25 | 5.780 | 5.834 | 4.938 | 6.780 | 0.477 | 6.706 |
| imports | nyxo | 25 | 7.809 | 9.516 | 6.886 | 21.237 | 3.659 | 17.305 |
| imports | nyxo-base | 25 | 8.012 | 9.846 | 7.303 | 23.709 | 3.828 | 15.663 |
| imports | python | 25 | 57.512 | 71.062 | 53.578 | 125.587 | 24.847 | 122.380 |
| imports | cpp | 25 | 6.758 | 8.365 | 5.719 | 22.759 | 3.667 | 13.789 |
| imports | rust | 25 | 5.701 | 7.652 | 5.139 | 29.183 | 4.960 | 12.545 |

All per-run samples, language medians/means/ranges/stdev/P95/checksums for every suite (including CPython, C++, Rust and AOT), and both `nyxo-aot`-supported and unsupported diagnostics are in `benchmarks/results/raw/optimized-0.1.0/` and `benchmarks/results/raw/baseline-0.1.0/`.
