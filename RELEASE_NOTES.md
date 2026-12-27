# NYXO 0.1.0 — Release Notes

## Summary

NYXO 0.1.0 is a Python-compatible language runtime with a tiered execution
architecture and a native AOT compiler. The original recursive tree-walking
interpreter remains as **Tier 0** (the semantic reference and fallback). The
default build adds:

- **Tier 1:** bytecode compiler, abstract-interpretation verifier and stack VM
  with slot frames for simple functions and guarded slot frames for pure
  top-level loops;
- **Tier 2:** runtime integer specialization (`BinaryInt`/`CompareInt` feedback
  patching with deoptimisation);
- **Tier 3:** a native x86-64 JIT for hot pure-integer functions and regions:
  integer parameters/locals, `while`, `for i in range(...)` (1–3 arguments,
  negative steps, `break`/`continue`, nested loops), `if`/`else` and
  conditional expressions, `+ - * // %`, unary ops, comparisons, assignments
  and augmented assignments, `return`, and direct self-recursion. It compiles
  after `JIT_THRESHOLD = 64` calls, checks integer type/overflow/zero-divisor/
  range/recursion guards, bails out to the Tier 1 VM for deoptimisation, enters
  a 4096-call cooldown and re-profiles after 16 bailouts, maps executable
  memory W^X (no RWX), and manages a bounded code cache (default 8 MiB) with
  full eviction and epoch-based lazy recompilation. `nyxo profile` reports
  per-tier/JIT statistics. **It is an incomplete general JIT:** no floats,
  strings, BigInt, containers, classes, exceptions, cross-function calls, OSR
  or PGO; Windows x86-64 ABI only;
- **AOT:** `nyxo build --aot FILE [-o OUT]` runs the NYXO AST through typed
  SSA IR, constraint type inference, optimisation/range/representation passes
  and C code generation with an embedded runtime, then invokes clang 23.1.7
  with `-O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w ... -lm` to
  produce a standalone static native executable. It compiles all 18 canonical
  benchmark suites within its documented static subset (functions, classes
  without inheritance, lists/dicts/sets, strings, arbitrary-precision integer
  promotion, file I/O, `time`), and rejects unsupported constructs with
  `error[NYX0001]` diagnostics. It is **not** a whole-language compiler: it
  uses a bump arena that never frees, iterates dicts in open-address table
  order rather than Python insertion order, aborts on errors instead of
  unwinding exceptions, and does not support closures, generators,
  comprehensions, slices, `try/except/finally`, inheritance/decorators,
  default/keyword/starred arguments or imports other than the supported
  `time`/`os.remove` forms. No interpreter or VM is linked into AOT output.

The runtime keeps arbitrary-precision `int`/BigInt, CPython-compatible
datetime/timedelta, classes, closures, exceptions, generators, strings/bytes,
containers, imports and the standard-library modules. The frozen original
Tier 0 0.1.0 executable is preserved at
`benchmarks/baselines/nyxo-0.1.0-original.exe`.

## Artifacts

- `release/nyxo.exe` — **updated tiered runtime with native AOT compiler**
  (interpreter, bytecode VM, specialization, native JIT; SHA-256
  `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`, size
  14,569,919 bytes). This is the same binary measured in
  `benchmarks/results/raw/optimized-0.1.0-native/`,
  `benchmarks/results/raw/confirm-0.1.0-native/` and
  `benchmarks/results/raw/tier{0,1,2,3}-native-0.1.0/`, and used by
  `benchmarks/runner/build_aot.py` to compile all 18 AOT binaries.
- `release/nyxo-setup-0.1.0.exe` — original 0.1.0 bootstrap installer (embeds
  the original Tier 0 runtime). Inno Setup is not installed on the
  performance-development host, so the installer was not rebuilt; see
  `release/README.md`.
- `release/nyxo-source-0.1.0.zip` — original 0.1.0 bootstrap source snapshot
  (predates the performance work); current source is the `main` branch.
- `release/nyxo-language-support-0.1.0.vsix` — VS Code language extension.
- `release/checksums.txt` — SHA-256 checksums; only the `nyxo.exe` line was
  updated.

## CLI commands

`run` (with `--tier 0..3`, `--tier=N`, `--no-jit`), `profile <file>` (with
`--tier 0..3`, `--tier=N`, `--no-jit`, `--json`, `--cache-limit N`; N must be
at least 4096 bytes), `check`, `build <path>` (check sources), `build --aot
<file> [-o OUT | --output OUT]`, `fmt`, `test`, `repl`, `version`/`--version`,
`help`/`--help`. `nyxo profile` runs the program normally (program stdout is
unchanged), resets JIT statistics first, and writes the profile summary and
per-function lines (or one JSON object) to stderr. Planned Phase 9 commands and
flags are documented in `docs/spec/08-cli-and-tooling.md` and are not
implemented yet.

## Verification

Fresh saved verification logs are in `docs/performance/verification/`
(`*_native_final.txt`). Summary:

- `cargo test --offline`: exit 0 — **76 tests passed, 0 failed**: 61 runtime
  library tests (including 20 `jit::tests`), 5 corpus tests, 6
  `tests/native_passes.rs` AOT IR/runtime pass tests, 1 `tests/tiers.rs`
  cross-tier test over 22 inline programs (tiers 0–3 compared for stdout and
  error class/message), and 3 `crates/nyxo_cli/tests/profile.rs` tests; 0 doc
  tests failed.
- `nyxo test crates/nyx_runtime/tests/cases`: **180 cases, 0 failures**.
- `tools/diff_corpus.py --nyxo release/nyxo.exe`: **161/163 agree with CPython
  3.14.7**; the 2 remaining cases (`keyword_module`, `token_module`) are
  CPython-3.14 fixture drift where NYXO still matches the recorded `.expected`
  (`cpython_ok=False nyxo_ok=True`). One earlier run scored 160/163 because
  `filecmp_module` flaked on CPython's shallow mtime comparison; a direct
  CPython rerun matches `.expected`.
- `tools/gen/*diff.py` (20 differential suites including `bigintdiff.py`):
  **20 scripts exit 0, 0 differences**.
- `tools/validate_docs.py`: YAML/EBNF/traceability checks pass and no warning is
  emitted for files added or changed by the performance work; the tool still
  exits 1 on this checkout because of pre-existing warnings in vendored
  `editors/vscode/node_modules` and historical logs.
- Benchmark suite: 18 workloads + 2 startup programs; all language checksums
  match across all six configurations (`nyxo`, `nyxo-base`, `python`, `cpp`,
  `rust`, `nyxo-aot`). Authoritative 31-run data is in
  `benchmarks/results/raw/optimized-0.1.0-native/`; the 101-run AOT-vs-C++
  confirmation is in `benchmarks/results/raw/confirm-0.1.0-native/`; tier sweep
  data is in `benchmarks/results/raw/tier{0,1,2,3}-native-0.1.0/`.
- AOT: **all 18 canonical benchmark suites compile** through the typed-SSA
  compiler and pass checksum verification (`check_aot.py aot`: 18/18); compile
  times 1.034–1.936 s per suite (sum 23.008 s, median 1.193 s), recorded in
  `benchmarks/results/build/aot_info.json`. Unsupported language constructs are
  rejected with line-numbered `error[NYX0001]` diagnostics.

## Performance summary (see `benchmarks/NYXO_PERFORMANCE_REPORT.md`)

- **Default Tier 3 runtime:** **10.009x geometric-mean speedup** over the
  frozen original 0.1.0 baseline across 18 suites (17/18 faster; 0.889x–421.56x);
  **9.709x** vs the same-session frozen original binary (18/18 faster, min
  1.022x). `file_io` is 12.5% slower than the committed baseline median
  (12.017 vs 10.685 ms, 0.889x) but 1.022x the same-session original; it is
  disclosed as the one regression relative to the archived baseline set.
- **Default Tier 3 vs CPython 3.14.7:** faster on 4 of 18 suites
  (`fibonacci_recursive` 19.14x, `loops_nested` 1.53x, `integer_arithmetic`
  1.41x, `branch_heavy` 1.24x), statistical tie on `set_ops` (1.00x), slower on
  13; geometric mean 0.664x (1.51x slower overall).
- **Default Tier 3 vs optimized C++/Rust:** slower on all 18 suites
  (geometric means 0.011x vs C++ and 0.012x vs Rust). No default-runtime C++
  or Rust win is claimed.
- **Native AOT vs audited optimized C++ (per-suite best of 16 `clang_lto` +
  2 `clang_no_lto` builds):** **18/18 wins** in the 31-run set (1.03x–57.34x,
  geometric mean **2.023x**) and **18/18 wins** in the 101-run confirmation
  (geometric mean **2.028x**, every 95% CI lower bound > 1.0, all permutation
  p = 0.0001). Margins are thin on `branch_heavy` (1.03x), `bigint_arithmetic`
  (1.06–1.07x), `matrix_multiply` (1.07–1.08x) and `file_io` (1.08–1.13x), and
  `fibonacci_recursive` (57.34x) includes memoisation of the pure single-argument
  recursive integer function.
- **Native AOT vs CPython 3.14.7 / Rust:** **18/18 wins** vs CPython (geometric
  mean 121.012x); **15/18 wins** vs Rust (geometric mean 2.217x; losses
  `branch_heavy` 0.95x, `object_alloc` 0.43x, `string_ops` 0.84x).
- **Startup (median, 31 runs):** 6.127 ms empty / 7.245 ms imports — 5.12x/7.15x
  faster than CPython, 1.01x/1.18x slower than C++, 1.16x/1.39x slower than
  Rust.

## Known limitations

- JIT is narrow and incomplete as a general JIT: pure-integer functions/regions
  with `while`/`range` loops and direct self-recursion only; no floats,
  strings, BigInt, containers, classes, exceptions, arbitrary calls, OSR or
  PGO; Windows x86-64 ABI only; no GC stack maps/safepoints are needed only
  because the compiled subset allocates nothing.
- AOT covers the documented static subset and rejects the rest at compile time
  with `NYX0001`. Arena allocation never frees (no refcount/GC); dict iteration
  is in open-address table order, not insertion order; errors abort via
  `nx_panic` rather than Python exception unwinding; `try/except/finally`,
  closures, lambdas, generators, `async`, `yield`, comprehensions, slices,
  `with`, `bytes`, complex numbers, inheritance/decorators, default/keyword/
  starred arguments, and arbitrary imports are unsupported.
- Generators/`async` remain on the Tier 0 interpreter; closures, `try`,
  comprehensions and varargs use env-mode/fallback paths in the VM.
- Traceback column can differ between Tier 0 and VM/JIT for some errors; class
  and message match.
- Default Tier 3 code is still slower than CPython on 13 suites (1 tie) and
  slower than C++/Rust on all 18; BigInt/container/object/string-heavy default
  paths remain behind CPython and native code. `dict_ops` in the 15-run Tier 3
  sweep showed a transient 10.324 ms outlier vs 6.5–6.7 ms on other tiers with
  identical checksum and no differing code path; it is treated as shared-host
  scheduling noise, not a claimed speedup or regression.
- `nyxo profile` reports tier/JIT statistics; it is not a sampling CPU
  profiler. Plan-only flags and commands remain unimplemented.
- The original 0.1.0 installer/source archive/VS Code extension in `release/`
  are legacy artifacts; only `release/nyxo.exe` and its checksum line were
  refreshed.

## Original bootstrap release (historical)

The initial 0.1.0 bootstrap was a Tier 0 tree-walking interpreter with
arbitrary-precision integers, datetime/timedelta, standard-library modules,
CLI (`run`, `check`, `build`, `fmt`, `test`, `repl`, `version`), a VS Code
extension and a Windows Inno Setup script. Its benchmark artifacts are
archived under `benchmarks/results/legacy-0.1.0/` for provenance only; they
are untrusted (see `docs/performance/BENCHMARK_AUDIT.md`).
