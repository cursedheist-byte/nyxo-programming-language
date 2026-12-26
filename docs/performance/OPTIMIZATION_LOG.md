# Optimisation log

Chronological record of the 0.1.0 performance program: baseline, hypothesis,
change, verification and measured outcome for each commit. Commit hashes are
in `main` history; raw result sets live under `benchmarks/results/raw/`.

> **Measurement caveat.** The Windows development machine is shared and its
> background load varied between sessions. Absolute medians from different
> sessions are not directly comparable; for example several suites that the
> last commit did not touch moved by 1.4–2x between the pre-promotion and final
> 25-run sets. The trustworthy before/after evidence is therefore:
>
> 1. the committed `baseline-0.1.0` set (original binary), and
> 2. the **same-session** `nyxo-base` rows inside the final `optimized-0.1.0`
>    set (frozen original binary interleaved with the final binary).
>
> WIP sets (`wip-*`) are partial, differ in run count/suite subset and binary,
> and are cited only as directional checkpoint evidence. They are never used
> for a headline ratio.

## Baseline — `c3832c4` (benchmark foundation)

**Before.** The repository had only three legacy measurements, ns printed as µs,
no C++ data, no checksums, no repetitions. See
`docs/performance/BENCHMARK_AUDIT.md`.

**Change.** Added the 18-suite `bench.{nyx,py,cpp,rs}` corpus, startup
programs, `bench_runner.py`, `build_benchmarks.py`, the frozen original
`benchmarks/baselines/nyxo-0.1.0-original.exe` (SHA-256 `d7e98ac5…`), archived
legacy artifacts, and the 25-run + 3-warmup baseline set
`benchmarks/results/raw/baseline-0.1.0/`.

**Verification.** Every language/suite checksum agrees; `cargo test --offline`
passes on the unmodified interpreter.

**Baseline medians (ms, `baseline-0.1.0`, 25 runs).** Original NYXO vs CPython
3.14.7 / C++ clang 23.1.7 `-O3 -march=native` / Rust 1.101 `-C opt-level=3`:
integer_arithmetic 323.945 vs 100.547 / 0.815 / 0.849; loops_nested 269.478 vs
84.549 / 0.368 / 0.400; branch_heavy 249.907 vs 69.870 / 0.320 / 0.288;
float_ops 363.207 vs 99.615 / 1.142 / 1.183; function_calls 511.269 vs 64.447
/ 0.611 / 0.826; fibonacci_recursive 426.656 vs 25.191 / 0.153 / 0.172;
bigint_arithmetic 122.587 vs 27.484 / 0.319 / 0.315; sorting 370.293 vs 3.849 /
0.167 / 0.199; builtin_bulk 350.590 vs 0.431 / 0.238 / 0.163; dict_ops 250.967
vs 1.118 / 0.073 / 0.075; set_ops 261.424 vs 0.578 / 0.028 / 0.064;
method_calls 748.069 vs 11.977 / 0.081 / 0.123; object_alloc 559.399 vs 12.356
/ 0.939 / 0.060; list_ops 197.565 vs 64.532 / 0.213 / 0.249; string_ops 72.073
vs 11.214 / 0.502 / 0.298; matrix_multiply 16.779 vs 4.809 / 0.007 / 0.049;
primes_sieve 55.162 vs 19.761 / 0.070 / 0.102; file_io 10.685 vs 7.670 / 2.038
/ 2.219. Startup empty 6.488 vs Python 33.056 / C++ 6.270 / Rust 5.631 ms.

## 1. Interpreter fast paths, containers and sort — `9df893e`

**Bottleneck.** `sorting` and `builtin_bulk` were dominated by an O(n²) sort;
`dict_ops`/`set_ops` by linear scans/hashing and value boxing; the evaluator
re-implemented generic operator/method handling per AST node.

**Hypothesis.** Replacing the quadratic sort, indexing dict/set buckets, boxing
error payloads and short-circuiting common operator/builtin cases would remove
order-of-magnitude costs without touching semantics.

**Change.** `builtins.rs`, `interp.rs`, `value.rs` (+ small call-site updates):
O(n log n) sort, indexed dict/set lookup, boxed errors, fast paths for common
operators and builtins.

**Verification.** `cargo test --offline`; 180-case corpus; differential suites
(`tools/gen/*diff.py`, `tools/diff_corpus.py`, BigInt diff) run with 0 NYXO
differences (two fixture-drift cases documented in the report). Partial WIP
checkpoints `wip-fastpaths`/`wip-indexed` (5 runs, no same-session baseline)
showed sorting at 4.655 ms and set_ops at ~1.0 ms versus a 370 ms / 261 ms
baseline.

**Final evidence.** `sorting` 370.293 → 3.462 ms (106.96x vs baseline, 101.29x
vs same-session `nyxo-base`); `set_ops` 261.424 → 0.884 ms (295.79x / 295.60x);
`builtin_bulk` 350.590 → 2.004 ms (174.97x / 176.59x); `dict_ops` 250.967 →
6.701 ms after the later deletion-log commit.

## 2. Bytecode compiler, verifier and stack VM — `dd46eb8`

**Bottleneck.** Every expression/statement re-entered the recursive AST
evaluator; module and function variables lived in hash-map environments.

**Hypothesis.** Compiling functions to a verified stack bytecode with flat slot
frames, while keeping an env-mode fallback for unsupported constructs, would
cut dispatch and variable-access cost on loops, branches, calls and arithmetic.

**Change.** New `vm.rs` (~2.4k lines): `Instr`, `Chunk`, abstract-interpretation
verifier (stack/iterator depth, jump/operand checks, merge consistency),
slot-mode compiler for eligible functions, env-mode compiler with
`ExecStmt`/`EvalExpr` fallback, source spans/tracebacks, lazy cached chunks.
`interp.rs` calls the VM when compiled. Tier 0 tree-walker remains selectable
and handles generators/`async`.

**Verification.** VM unit tests in `vm.rs`; `cargo test --offline`; corpus 180
cases; differential suites; later cross-tier suite exercises tiers 0–3 on the
same programs. `wip-vm` (5 runs, partial, no same-session baseline) was taken
mid-integration and is mixed/noisy: `fibonacci_recursive` 358.355 ms,
`function_calls` 488.121 ms, `sorting` 5.385 ms and `set_ops` 1.077 ms versus
the baseline, while several other suites were slower than baseline at that
snapshot (e.g. `integer_arithmetic` 724.765 ms, `method_calls` 1813.799 ms).
It is retained for provenance only and is not used as a measurement.

**Final evidence (whole stack; VM is default).** integer_arithmetic 323.945 →
76.410 ms (4.24x / 3.60x same-session); loops_nested 269.478 → 56.449 ms
(4.77x / 4.07x); branch_heavy 249.907 → 58.886 ms (4.24x / 3.77x); float_ops
363.207 → 110.527 ms (3.29x / 2.48x).

## 3. Tier 3 x86-64 JIT — `95a4153`

**Bottleneck.** Recursive integer calls (`fib(24)` = 150,049 calls, 426.7 ms
baseline, 2.84 µs/call) and small hot functions were still paying bytecode
dispatch and frame setup.

**Hypothesis.** A narrow native emitter for hot pure-integer functions, with
overflow/div-zero guards and bailout to the VM, could make recursive integer
calls approach native speed while keeping exact BigInt/error semantics.

**Change.** New `jit.rs` x86-64 assembler (Microsoft x64 ABI, RWX page,
`FlushInstructionCache`), `JIT_THRESHOLD = 64`, `MAX_BAILOUTS = 16`,
`jit_dead`, self-recursion, integer params/locals/arithmetic/comparisons/if/
assign/aug-assign; CLI `--tier` / `--no-jit`; `set_tier(0..3)`.

**Verification.** JIT unit tests (guard bailout on non-integers, large
multiplication, division by zero, recursion error, deep recursion), cross-tier
equivalence, `cargo test --offline`, corpus, differential suites.

**Final evidence.** fibonacci_recursive 426.656 → 0.989 ms (431.21x vs
baseline, 336.31x vs same-session `nyxo-base`); 18.44x faster than CPython.
Tier sweep (`tier2-0.1.0` vs `tier3-0.1.0`, 7 runs, same binary): fib 60.740 →
0.972 ms (~62x), function_calls 119.064 → 73.248 ms (~1.63x); other measured
suites have no JIT effect or are within 7-run noise.

## 4. Scalar-subset AOT via C plus interleaved runner — `d88a478`

**Hypothesis.** Most native potential of the numeric subset can be reached
without linking LLVM into `nyxo.exe` by emitting standalone C and invoking the
host C compiler; a separate AOT tier would expose the achievable ceiling.

**Change.** `aot.rs`: parser pipeline → C codegen + compact embedded runtime,
`find_cc()` (`NYXO_CC`/`clang`/`gcc`/`cc`), flags `-O3 -march=native -std=gnu11
-static`, line-numbered `error[NYX0001]` diagnostics for unsupported constructs;
CLI `nyxo build --aot FILE [-o OUT]`; `build_aot.py` records compile time and
binary hashes. `bench_runner.py`: interleaved repetitions, optional
`nyxo-aot` language, startup/`nyxo-base` language support.

**Verification.** 6/18 suites compile (`branch_heavy`, `fibonacci_recursive`,
`float_ops`, `function_calls`, `integer_arithmetic`, `loops_nested`) with
matching checksums; unsupported 12 suites fail at compile time with documented
diagnostics and are skipped, never measured as AOT.

**Final evidence.** AOT medians: integer_arithmetic 6.824 ms (15.0x faster than
CPython), loops_nested 0.453 ms (192.5x faster than CPython, 1.20x slower than
C++ 0.378 ms — the closest any NYXO path gets to C++), branch_heavy 4.200 ms,
float_ops 9.520 ms, function_calls 3.134 ms, fibonacci_recursive 0.764 ms.
Compile time ≈0.82–0.97 s per suite (recorded in `environment.json`).

## 5. MRO cache and plain-class attribute fast path — `5eb2f32`

**Bottleneck.** `method_calls` (748.1 ms baseline, ~15 µs/call) and
`object_alloc` (559.4 ms baseline) rebuilt/inspected the class hierarchy on
every attribute access; `nyxo-base` support added to the runner.

**Change.** MRO cache with invalidations on base changes; plain-class
(hook/descriptor/slot-free) attribute resolution direct from instance dict and
class table; runner language filter includes `nyxo-base`.

**Verification.** Plain-class and inheritance cross-tier tests, `cargo test`,
corpus, differential suites. WIP `wip-plain` and `wip-all` (5 runs) showed
direction: `wip-all` method_calls 74.345 ms vs same-session base 758.233 ms
(10.2x) and object_alloc 80.905 vs 559.507 ms (6.9x) before the later
method/constructor/pooling commit.

**Final evidence.** method_calls 748.069 → 39.807 ms (18.79x / 17.40x);
object_alloc 559.399 → 41.042 ms (13.63x / 12.27x).

## 6. Dict deletion log — `2d8e921`

**Bottleneck.** Removing an entry in the middle of an insertion-ordered dict
shifted the index array, O(n) per deletion (`dict_ops` 250.967 ms baseline).

**Change.** `Dict` records tombstones in a deletion log and applies removal as
O(log n + bucket) maintenance in `value.rs`, preserving iteration order and
Python equality/order semantics.

**Verification.** Dict/set unit + corpus + differential suites (`justdiff`,
`lookupdiff`, etc.); WIP `wip-dict` (7 runs, partial) dict_ops 7.019 ms vs
same-session base 254.992 ms (36.3x).

**Final evidence.** dict_ops 250.967 → 6.701 ms (37.45x / 37.75x); still 6.3x
slower than CPython 1.062 ms.

## 7. Call paths, FNV name maps, pooled VM frames — `c56b350`

**Bottleneck.** Method/constructor calls still paid generic binding paths;
class/environment attribute maps used SipHash; VM frames/stacks allocated per
call; functions that failed JIT compilation were retried on every call.

**Change.** Plain-class method and constructor fast paths; `StrMap` with FNV
hashing for `Class.attrs` and `Scope.vars` (`Function.attrs` kept as std
HashMap); pooled VM frames/value stacks; `jit_dead` marker.

**Verification.** Class/method cross-tier tests, `cargo test`, corpus,
differential suites. WIP `wip-callfast` and `wip-pool` (7 runs, partial)
showed function_calls 80.832 → 72.860 ms, method_calls 59.247 → 41.650 ms,
object_alloc 59.280 → 45.323 ms against same-session base 500–740 ms.

**Final evidence.** function_calls 511.269 → 63.527 ms (8.05x / 6.67x);
method_calls 748.069 → 39.807 ms; object_alloc 559.399 → 41.042 ms. The
pre-promotion 25-run candidate (`optimized-0.1.0-pre-promotion`) was produced
at this point.

## 8. Windows `os.environ` parity, cross-tier tests, regression tool — `a715f3a`

**Issue.** Differential suite runs found `glob_shutil.nyx`/`io_os_datetime.nyx`
failures because Windows `os.environ` did not uppercase keys like CPython's
`nt.environ`; there was also no automated cross-tier equivalence test or
result-set regression gate.

**Change.** `files.rs` uppercases environment keys on Windows to match
`nt.environ`; `crates/nyx_runtime/tests/tiers.rs` runs 22 inline programs across
tiers 0–3 comparing stdout and error class/message (including promoted-loop
cases added in the next commit); `benchmarks/runner/compare_results.py`
compares two result sets and exits non-zero on checksum mismatch/regression;
runner startup language filter includes `nyxo-base`.

**Verification.** `cargo test --offline` exits 0; corpus 180/180; differential
suites pass; compare tool validated between result sets. No performance claim.

## 9. Guarded slot frames for pure top-level loops — `9f1c204`

**Bottleneck.** Module bodies run in env-mode bytecode: every top-level loop
variable (`total`, `acc`, `a`, `b`, `i`) was read/written through the module
`Env` dictionary. That dominated `integer_arithmetic`, `loops_nested`,
`branch_heavy`, `float_ops` after the VM.

**Hypothesis.** A top-level loop written entirely in a pure scalar subset can
run its variables in flat slots while a guard proves no user code can observe
the module dict mid-loop; on guard failure the loop falls back to an env-mode
copy.

**Change.** `vm.rs`: `IsRange`, `PreloadSlot`, `FlushSlot` opcodes + verifier
rules; `try_promoted_loop`/`finish_loop` and pure-analysis helpers; `run_chunk_env`
pooled slot frame; name load/store checks locals before slot-mode globals;
module `for`/`while` promotion with guard requiring `Value::Range` and
`Value::is_scalar_primitive` variables; slots flushed on every exit; slow copy
reuses evaluated iterable (does not call a shadowed `range` twice); unbound
slots are not written. `value.rs`: `is_scalar_primitive`.

**Verification.** New VM unit tests (`module_chunk`,
`top_level_pure_loops_are_promoted_to_slots`,
`top_level_loops_outside_the_pure_subset_are_not_promoted`); cross-tier tests
for promoted loops, guard fallback and mid-loop error; custom 18 edge-case
programs matched CPython and all tiers semantically; `cargo test --offline`
(passes; 52 lib + 5 corpus + 1 cross-tier); `nyxo test` 180/180; differential
suites 0 differences. `wip-promote` 7-run partial run vs same-session base:
branch_heavy 60.941 vs 230.254 ms (3.78x), loops_nested 58.907 vs 220.832 ms
(3.75x), integer_arithmetic 74.200 vs 282.495 ms (3.81x), float_ops 110.627 vs
281.205 ms (2.54x); `compare_results.py` reported 0 regressions and 0 checksum
mismatches vs the pre-promotion set (`wip-promote/compare-wip-promote-vs-pre-promotion.{json,md}`).

**Final evidence.** loops_nested 269.478 → 56.449 ms (4.77x baseline / 4.07x
same-session); branch_heavy 4.24x / 3.77x; integer_arithmetic 4.24x / 3.60x;
float_ops 3.29x / 2.48x. No isolated per-commit delta is claimed because the
pre-promotion and final sets are different sessions; the final build includes
this commit and its binary SHA-256 is `89bdc3cc…`. For context only, the
base-relative ratios (same-session frozen `nyxo-base` / candidate) moved from
the pre-promotion set to the final set as follows on the four promoted-loop
suites: `loops_nested` 2.44x → 4.07x, `integer_arithmetic` 2.71x → 3.60x,
`branch_heavy` 2.88x → 3.77x, `float_ops` 1.86x → 2.48x. Non-promoted suites
also drifted between those sessions (e.g. `function_calls` 7.49x → 6.67x,
`set_ops` 374x → 296x) because the frozen baseline itself ran 1.3–1.7x slower
in the earlier session, so those base-relative movements are consistent with
a real promotion effect but are not treated as a controlled measurement.

## Final state — `optimized-0.1.0`

25 runs + 3 warmups, interleaved, all 18 suites + startup, languages
`nyxo,nyxo-base,python,cpp,rust,nyxo-aot`, binary SHA-256 `89bdc3cc…`.
Geometric-mean speedup vs committed baseline: **10.44x** across 18 suites
(range 1.17x `file_io` to 431.21x `fibonacci_recursive`); vs same-session
`nyxo-base`: **9.42x**. Against CPython the median-time ratio is 1.21–18.44x
in NYXO's favour on 5 suites (`fibonacci_recursive`, `loops_nested`,
`integer_arithmetic`, `branch_heavy`, `sorting`) and 0.16–0.90x on the other
13. No suite is faster than C++ or Rust; the closest NYXO path is AOT
`loops_nested` at 1.20x C++ time. Full tables and the 12 answers are in
`benchmarks/NYXO_PERFORMANCE_REPORT.md`.
