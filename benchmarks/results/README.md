# Benchmark result sets

Every directory under `raw/` is produced by `benchmarks/runner/bench_runner.py`
and contains:

| File | Contents |
|---|---|
| `environment.json` | Timestamp, platform/CPU, Python/C++/Rust versions and exact flags (reference lists; see provenance note below), NYXO executable path + SHA-256 + `--version`, `--nyxo-args`, run/warmup counts, timeout, `interleaved`, and the AOT build summary/compile times/flags. |
| `inprocess_raw.json` | One entry per suite and language: checksum, per-run `elapsed_ns` and `wall_ns` arrays, full command, summary stats. |
| `inprocess_summary.json` / `.csv` | Per-suite/language `n`, `median_ns`, `mean_ns`, `min_ns`, `max_ns`, `stdev_ns`, `p95_ns`, `median_ms`, checksum. |
| `startup_raw.json` | Per-run process wall-time samples for `empty` and `imports`. |
| `startup_summary.json` / `.csv` | Startup statistics in the same format (files present only when startup timing was not skipped). |
| `analysis.json` | Present in `optimized-0.1.0-native/` and `confirm-0.1.0-native/`: per-suite ratios, bootstrap confidence intervals, classification (`NYXO WIN`/`STATISTICAL TIE`/`NYXO LOSS`) and, for the 101-run confirmation, AUC, permutation p-value and paired-repetition win counts. |
| `compare-*.json` / `.md` | Present where `compare_results.py` output was saved (e.g. `wip-promote` and `optimized-0.1.0-native/compare-baseline-vs-optimized*`). |

## Authoritative sets (final 0.1.0)

| Directory | Produced by | Use |
|---|---|---|
| `optimized-0.1.0-native/` | Release binary SHA-256 `ac77afc6…` (default Tier 3), **31 runs + 3 warmups**, interleaved, languages `nyxo,nyxo-base,python,cpp,rust,nyxo-aot`, all 18 suites + startup. C++ rows use the per-suite audited builds (16 `clang_lto`, 2 `clang_no_lto`); AOT rows cover all 18 suites. | **Final authoritative set** used by `benchmarks/NYXO_PERFORMANCE_REPORT.md`. Includes same-session `nyxo-base`, `analysis.json`, and `compare-baseline-vs-optimized*` (default Tier 3 vs archived baseline: 17 faster, one `file_io` regression at 0.889x, all checksums match; exit 1 by design). |
| `confirm-0.1.0-native/` | Same release binary, **101 runs + 5 warmups**, interleaved, `nyxo-aot` vs `cpp`, all 18 suites, startup skipped. | Final AOT-vs-C++ confirmation: `analysis.json` shows 18/18 `NYXO WIN`, geometric mean 2.028x (1.03x–56.63x), every bootstrap CI lower bound > 1.0, permutation p = 0.0001, 88–101 paired wins per suite. |
| `tier0-native-0.1.0/` … `tier3-native-0.1.0/` | Same release binary `ac77afc6…` run with `--tier 0`, `1`, `2`, `3`; **15 runs + 3 warmups**, `--langs nyxo --skip-startup`, six suites (`branch_heavy`, `dict_ops`, `fibonacci_recursive`, `function_calls`, `integer_arithmetic`, `loops_nested`). | Final same-binary tier sweep. Tier 3 improves `fibonacci_recursive` (57.161 → 1.019 ms vs Tier 2) and `function_calls` (95.933 → 80.308 ms); `dict_ops` Tier 3 outlier (10.324 ms vs 6.5–6.7 ms) is documented as shared-host scheduling noise (identical checksum, no differing code path). |
| `baseline-0.1.0/` | 25 runs + 3 warmups, frozen original `nyxo.exe` SHA-256 `d7e98ac5…`, all 18 suites + startup, languages `nyxo,python,cpp,rust`; not interleaved. | Trusted baseline for original 0.1.0. Note: its `cpp` rows used the pre-audit non-LTO reference build, so final audited C++ comparisons use `optimized-0.1.0-native/` instead. |

**Provenance note.** `environment.json` records the runner's plain non-LTO
`cxx_flags` list and a four-flag `aot.aot_flags` list; the binaries actually
executed in the final sets are (a) the audited per-suite C++ builds whose
hashes match `chosen_sha256` in `cpp-baseline-audit.json` (16 LTO, 2 no-LTO)
and (b) the native AOT binaries compiled with
`-O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w ... -lm`. Tracked
provenance records: `build_info.json`, `aot_info.json`,
`cpp-baseline-audit.json`; the active mapping (matching the audit) is in
`benchmarks/build/cpp_active_mapping.json`.

## Historical / previous checkpoint sets

| Directory | What it is |
|---|---|
| `optimized-0.1.0/` | Previous authoritative set (25 runs + 3 warmups, binary SHA-256 `89bdc3cc…`, runtime through `9f1c204`, original scalar AOT on 6 suites; predates the per-suite C++ audit). Superseded for final claims; kept for before/after comparison and provenance. |
| `optimized-0.1.0-startup/` | Dedicated startup-only run (25 runs) on the pre-promotion final candidate `4b36d300…`. Historical startup context. |
| `optimized-0.1.0-pre-promotion/` | 25-run set of candidate binary `4b36d300…` (runtime through `c56b350`, before guarded loop promotion). Historical checkpoint only. |
| `tier0-0.1.0/` … `tier3-0.1.0/` | Earlier binary `89bdc3cc…` run with `--tier 0`, `1`, `2`, `3`; 7 runs + 1 warmup, `--langs nyxo`, 10 selected suites, startup skipped. Historical; superseded by `tier*-native-0.1.0/`. |
| `optimized-0.1.0-noisy/` | Aborted earlier 25-run attempt taken under heavy background load. Preserved for provenance; not used for any claim. |
| `wip-all/`, `wip-fastpaths/`, `wip-indexed/`, `wip-vm/`, `wip-jit/`, `wip-plain/`, `wip-fnv/`, `wip-callfast/`, `wip-pool/`, `wip-dict/`, `wip-promote/` | Intermediate 5–7 run checkpoints from development (different binaries, some partial suite sets). `wip-promote/` contains `compare-wip-promote-vs-pre-promotion.{json,md}` (0 regressions, 0 checksum mismatches on four shared suites). Retained for auditability; none is cited as a headline result. |

Note on `optimized-0.1.0/`: it predates the per-suite C++ baseline audit and
the native compiler (its `nyxo-aot` rows cover 6/18 suites). Only its raw
per-run data and `environment.json` are cited as provenance; final claims use
`optimized-0.1.0-native/` and `confirm-0.1.0-native/`.

WIP sets have different binaries, suite subsets, run counts and machine load.
They are retained so the optimisation history is auditable; none is cited as a
headline result.

## Build / audit records

- `build/build_info.json` — C++/Rust compiler paths, versions, flags and
  comparator binary hashes.
- `build/aot_info.json` — AOT compiler path/flags, per-suite support (18/18),
  compile times (sum 23.008 s, median 1.193 s, range 1.034–1.936 s) and output
  hashes.
- `cpp-baseline-audit.json` — 31-run interleaved audit of C++ configurations
  (`clang_no_lto` vs `clang_lto`) per suite: configs checked, medians, `chosen`
  config and `chosen_sha256` (16 `clang_lto`, 2 `clang_no_lto`: `loops_nested`,
  `set_ops`). All 18 binaries under `benchmarks/build/cpp/` match the recorded
  hashes; `benchmarks/build/cpp_active_mapping.json` matches the audit
  `chosen` mapping.

Tracked copies under `results/build/` are the ones committed from the
git-ignored `benchmarks/build/` output directory.

## Legacy files

`legacy-0.1.0/` holds the original 0.1.0 benchmark artifacts before this
program (see `legacy-0.1.0/README.md` and `docs/performance/BENCHMARK_AUDIT.md`).
They are untrusted and must not be cited.
