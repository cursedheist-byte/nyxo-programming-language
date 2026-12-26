# NYXO 0.1.0 — Release Notes

## Summary

NYXO 0.1.0 is a Python-compatible language runtime with a tiered execution
architecture. The original recursive tree-walking interpreter remains as
**Tier 0** (the semantic reference and fallback). The default build adds:

- **Tier 1:** bytecode compiler, abstract-interpretation verifier and stack VM
  with slot frames for simple functions and guarded slot frames for pure
  top-level loops;
- **Tier 2:** runtime integer specialization (`BinaryInt`/`CompareInt` feedback
  patching with deoptimisation);
- **Tier 3:** a native x86-64 JIT for hot pure-integer functions (guarded
  arithmetic, comparisons, `if`, locals, self-recursion, bailout to the VM);
- **AOT:** `nyxo build --aot FILE [-o OUT]` compiles the documented scalar
  numeric subset to standalone C and invokes a host C compiler.

The runtime keeps arbitrary-precision `int`/BigInt, CPython-compatible
datetime/timedelta, classes, closures, exceptions, generators, strings/bytes,
containers, imports and the standard-library modules. The frozen original
Tier 0 0.1.0 executable is preserved at
`benchmarks/baselines/nyxo-0.1.0-original.exe`.

## Artifacts

- `release/nyxo.exe` — **updated tiered runtime** (interpreter, bytecode VM,
  specialization, native JIT), SHA-256
  `89bdc3cc887bf948937cbca4e16472501684699dc61a3adf81c50296573d9d41`. This is
  the binary measured in `benchmarks/results/raw/optimized-0.1.0/`.
- `release/nyxo-setup-0.1.0.exe` — original 0.1.0 bootstrap installer (embeds
  the original Tier 0 runtime). Inno Setup is not installed on the
  performance-development host, so the installer was not rebuilt; see
  `release/README.md`.
- `release/nyxo-source-0.1.0.zip` — original 0.1.0 bootstrap source snapshot
  (predates the performance work); current source is the `main` branch.
- `release/nyxo-language-support-0.1.0.vsix` — VS Code language extension.
- `release/checksums.txt` — SHA-256 checksums for the above files.

## CLI commands

`run` (with `--tier 0..3`, `--tier=N`, `--no-jit`), `check`, `build <path>`
(check sources), `build --aot <file> [-o OUT]`, `fmt`, `test`, `repl`,
`version`/`--version`, `help`/`--help`. Planned Phase 9 commands and flags are
documented in `docs/spec/08-cli-and-tooling.md` and are not implemented yet.

## Verification

Saved verification logs are in `docs/performance/verification/`. Summary:

- `cargo test --offline`: exit 0 — 52 runtime unit tests, 5 corpus tests and
  1 cross-tier test over 22 inline programs (tiers 0–3 compared for stdout and
  error class/message).
- `nyxo test crates/nyx_runtime/tests/cases`: 180 cases, 0 failures.
- `tools/diff_corpus.py --nyxo release/nyxo.exe`: 161/163 agree with CPython
  3.14.7; the 2 remaining cases (`keyword_module`, `token_module`) are
  CPython-3.14 fixture drift where NYXO still matches the recorded `.expected`.
- `tools/gen/*diff.py` (20 differential suites including `bigintdiff.py`):
  0 differences.
- `tools/validate_docs.py`: YAML/EBNF/traceability checks pass and no warning is
  emitted for files added or changed by the performance work; the tool still
  exits 1 on this checkout because of pre-existing warnings in vendored
  `editors/vscode/node_modules` and historical logs.
- Benchmark suite: 18 workloads + 2 startup programs, all language checksums
  match, raw data and report under `benchmarks/`.
- AOT: 6 of 18 benchmark suites compile (scalar subset) and pass checksum
  verification; the other 12 report line-numbered `error[NYX0001]` diagnostics.

## Performance summary (see `benchmarks/NYXO_PERFORMANCE_REPORT.md`)

- **10.44x geometric-mean speedup** over the original 0.1.0 baseline across 18
  suites (18/18 faster; 1.17x–431.21x); **9.42x** vs the same-session frozen
  original binary.
- Faster than CPython on 5 of 18 suites (`fibonacci_recursive` 18.44x,
  `loops_nested` 1.54x, `integer_arithmetic` 1.34x, `branch_heavy` 1.21x,
  `sorting` 1.04x); geometric mean is 1.45x slower than CPython overall.
- Slower than C++ and Rust on all 18 suites. AOT gets closest to C++ on
  `loops_nested` (0.453 ms vs 0.378 ms, 1.20x slower). **No C++ wins are
  claimed.**
- Startup: 6.66 ms empty / 7.81 ms imports (5.1x / 7.4x faster than CPython;
  close to C++/Rust process-launch cost).

## Known limitations

- JIT is narrow: pure-integer functions only, no loops/floats/strings/BigInt/
  containers/classes/exceptions, no calls other than direct self-recursion, no
  GC safepoints, Windows x86-64 ABI only.
- AOT covers only the documented scalar subset (6/18 benchmark suites); most
  of the language is rejected at compile time with `NYX0001`. Integer overflow
  raises an error inside AOT rather than promoting to BigInt.
- Generators/`async` remain on the Tier 0 interpreter; closures, `try`,
  comprehensions and varargs use env-mode/fallback paths.
- Traceback column can differ between Tier 0 and VM/JIT for some errors; class
  and message match.
- BigInt/container/object/string-heavy code is still slower than CPython or
  C++/Rust; full CPython parity is not claimed (CPython 3.14.7 is the installed
  differential reference while the compatibility anchor is 3.13).
- The original 0.1.0 installer/source archive in `release/` are legacy artifacts;
  only `release/nyxo.exe` is the updated tiered build.

## Original bootstrap release (historical)

The initial 0.1.0 bootstrap was a Tier 0 tree-walking interpreter with
arbitrary-precision integers, datetime/timedelta, standard-library modules,
CLI (`run`, `check`, `build`, `fmt`, `test`, `repl`, `version`), a VS Code
extension and a Windows Inno Setup script. Its benchmark artifacts are
archived under `benchmarks/results/legacy-0.1.0/` for provenance only; they
are untrusted (see `docs/performance/BENCHMARK_AUDIT.md`).
