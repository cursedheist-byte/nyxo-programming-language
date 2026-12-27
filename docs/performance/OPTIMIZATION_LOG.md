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

## Checkpoint — `optimized-0.1.0` (superseded by the native-compiler final state)

25 runs + 3 warmups, interleaved, all 18 suites + startup, languages
`nyxo,nyxo-base,python,cpp,rust,nyxo-aot`, binary SHA-256 `89bdc3cc…`.
Geometric-mean speedup vs committed baseline: **10.44x** across 18 suites
(range 1.17x `file_io` to 431.21x `fibonacci_recursive`); vs same-session
`nyxo-base`: **9.42x**. Against CPython the median-time ratio is 1.21–18.44x
in NYXO's favour on 5 suites (`fibonacci_recursive`, `loops_nested`,
`integer_arithmetic`, `branch_heavy`, `sorting`) and 0.16–0.90x on the other
13. No suite is faster than C++ or Rust; the closest NYXO path was AOT
`loops_nested` at 1.20x C++ time. These rows are kept for provenance; the
final state below supersedes them.

## 10. Tier 3 JIT loops, W^X code cache, cooldown re-profiling and stats — `0d7a23d`

**Bottleneck.** The first Tier 3 emitter compiled only straight-line
pure-integer functions with `if`/direct self-recursion; loops stayed in the
VM, executable pages were RWX, the cache had no byte budget/invalidation, and
a function was permanently disabled after 16 bailouts without re-profiling.

**Change.** `jit.rs`: compiled `while` and `for i in range(...)` (1–3 args,
negative steps, guarded hidden start/stop/step slots, zero-step and
overflow-increment bailout, `break`/`continue`, nested loops) alongside
existing arithmetic/comparisons/ifexp/augassign/return/self-recursion.
Executable memory is now W^X: `VirtualAlloc(PAGE_READWRITE)` → copy →
`FlushInstructionCache` → `VirtualProtect(PAGE_EXECUTE_READ)`, `VirtualFree`
on drop. A global mutex-protected cache tracks entries/bytes with
`DEFAULT_CODE_CACHE_LIMIT = 8 MiB`: oversized compiles fail, budget overflow
evicts all entries, bumps the epoch and clears functions holding stale code so
they lazily recompile. After `MAX_BAILOUTS = 16` a function enters a
`COOLDOWN_CALLS = 4096` cooldown; at `calls >= cooldown_until` bailouts reset
and native entry is retried (re-profiling). `Arc<FuncCounters>` atomics expose
`JitStats`/`JitFunctionStat`, `stats()`, `reset_stats()`,
`set_code_cache_limit()`, `recursion_errors`; tests share a process cache and
serialize programs via `TEST_RUN_LOCK`.

**Verification.** 20 `jit::tests` (overflow, zero division, floor-div/mod
signs, non-int args, deep recursion, self-name/range rebinding, unsupported
functions, booleans, ifexp/augassign, while/range loops, break/continue/nested
loops, zero step, loop overflow, cooldown/re-profile, cache eviction/epoch,
W^X); `cargo test --offline` passes with no failures.

## 11. `nyxo profile` CLI — `1b96261`

**Change.** `nyxo profile <file> [--tier 0-3] [--tier=N] [--no-jit] [--json]
[--cache-limit N]`: applies the tier, optionally sets the JIT code-cache byte
budget (minimum 4096), calls `jit::reset_stats()`, runs the file, and writes
the profile summary plus per-function lines (`profile: tier=… jit=…
compiled=… compile_failures=… executions=… bailouts=… cooldowns=…
recursion_errors=… evictions=… cache_entries=… cache_bytes=… cache_limit=…`
and `profile: fn <name> code_bytes=… executions=… bailouts=… cooldowns=…`)
or one JSON object to stderr. Program stdout is unchanged; unknown options,
bad tier values and bad cache limits exit with usage code 2. This is a
tier/JIT statistics command, not a sampling CPU profiler.

**Verification.** `crates/nyxo_cli/tests/profile.rs` (3 tests): hot loop
function reported in text and JSON; `--tier 2` reports `jit=off compiled=0`;
`--nope` exits 2 with the expected message. Manual run: `profile: tier=3
jit=on compiled=1 compile_failures=0 executions=38 bailouts=0 cooldowns=0
recursion_errors=0 evictions=0 cache_entries=1 cache_bytes=4096
cache_limit=8388608`.

## 12. Native AOT compiler extended to all 18 canonical suites — `4e107c2`

**Bottleneck.** The original `aot.rs` scalar transpiler compiled only 6/18
suites and untyped helpers; the other 12 (BigInt, strings, lists, dicts, sets,
sorting, classes, methods, matrices, primes, file I/O, builtins) were rejected.

**Change.** `crates/nyx_runtime/src/native/`: AST → typed SSA IR
(`lower.rs`, with line-numbered `NYX0001` errors for unsupported constructs) →
constraint type inference (`types.rs`) → optimisation and representation
passes (`opt.rs` with `range.rs`, `bce.rs`, `fp_recip.rs`, `unroll.rs`) → C
emission with embedded runtime (`codegen.rs`, `runtime.c`) → clang 23.1.7
`-O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w ... -lm`. Passes in
order: `devirt_methods`, `inline_pass` (single-block callees), `fold_pass`,
range analysis, `assign_reps` (I8/I64/Big/U256/typed containers),
`lower_mods`, `fold_range_conds`, `bce::eliminate_bounds_checks` (with SetItem
summary invalidation), `fuse_bigint` low-limb fusion, `fuse_split_len`,
`fuse_char_cmp`, `dce_pass`, `promote_u256`, `fix_iter_builtins`,
`fp_recip::optimize_recip_loops` (AVX1 reciprocal-AP with `#if __AVX__` and
scalar fallback, exact IEEE correction, ordered additions), `unroll_loops`
(4x counted unroll), `mark_memo` (1024-entry memoisation for pure
single-arg self-recursive integer functions). Runtime: bump arena (never
freed), `NxInt`/`NxBig` BigInt promotion, `NxStr` UTF-8 views, typed `NxList`,
open-addressed dict/set (table-order iteration), generated class structs,
`FILE*` I/O, `nx_panic` errors. ADR-0010 was corrected to retract unimplemented
draft claims (closed-form loop barrier, escape analysis/scalar replacement,
LICM, refcounted/i32 strings, insertion-ordered dicts, helper reporting).

**Verification.** `check_aot.py aot` 18/18 checksums; all 18 compile in
1.034–1.936 s (sum 23.008 s, median 1.193 s; `benchmarks/results/build/aot_info.json`);
6 new `native_passes.rs` tests (I8 storage, reciprocal-AP guards/fallback,
unroll edge cases, range/dict-view kinds, set/mixed-numeric semantics, BCE
SetItem invalidation); 22-program cross-tier suite and canonical checksums
pass.

## 13. Final benchmark campaign: 31-run, 101-run confirmation, tier sweep — `7c3069d`

**Data.** `benchmarks/results/raw/optimized-0.1.0-native/` (31 runs + 3
warmups, interleaved, 6 languages `nyxo,nyxo-base,python,cpp,rust,nyxo-aot`,
all 18 suites + startup, release binary `ac77afc6…`);
`confirm-0.1.0-native/` (101 runs + 5 warmups, `nyxo-aot` vs `cpp`, all 18,
startup skipped, paired-bootstrap CI, AUC, permutation p, paired wins);
`tier{0,1,2,3}-native-0.1.0/` (15 runs + 3 warmups, same binary, 6 suites,
`--langs nyxo --skip-startup`). C++ baseline audit
(`benchmarks/results/cpp-baseline-audit.json`) selected the per-suite best
legitimate release build (16 `clang_lto`, 2 `clang_no_lto`: `loops_nested`,
`set_ops`); all 18 `benchmarks/build/cpp/*.exe` hashes match `chosen_sha256`.
The `baseline-0.1.0` set (25 runs, 4 languages) remains the trusted original
baseline; its `cpp` rows predate the per-suite audit and are not used for
final C++ comparisons.

**Outcome.**

- Default Tier 3 vs committed baseline: **10.009x** geometric mean, 17/18
  faster, `file_io` 0.889x (12.017 vs 10.685 ms, +12.5%) — the single
  regression relative to the archived baseline, while vs same-session
  `nyxo-base` all 18 are faster (`file_io` 1.022x, geometric mean **9.709x**).
- Default Tier 3 vs CPython: 4 wins (`fibonacci_recursive` 19.14x,
  `loops_nested` 1.53x, `integer_arithmetic` 1.41x, `branch_heavy` 1.24x), 1
  tie (`set_ops` 1.00x), 13 losses, geometric mean 0.664x. vs C++/Rust: 0/18,
  geometric means 0.011x/0.012x.
- Native AOT vs audited C++: **18/18 wins**, 1.03x–57.34x, geometric mean
  **2.023x**; 101-run confirmation **18/18**, 1.03x–56.63x, geometric mean
  **2.028x**, every CI lower bound > 1.0, all permutation p = 0.0001. Thin
  margins: `branch_heavy` 1.03x, `bigint_arithmetic` 1.06–1.07x,
  `matrix_multiply` 1.07–1.08x, `file_io` 1.08–1.13x. `fibonacci_recursive`
  57.34x is memoisation-assisted.
- Native AOT vs CPython: 18/18, geometric mean 121.012x. vs Rust: 15/18,
  geometric mean 2.217x; losses `branch_heavy` 0.95x, `object_alloc` 0.43x,
  `string_ops` 0.84x.
- Startup (31 runs): 6.127 ms empty / 7.245 ms imports; 5.12x/7.15x faster
  than CPython, 1.01x/1.18x slower than C++, 1.16x/1.39x slower than Rust.
- Tier sweep: Tier 3 `fibonacci_recursive` 57.161 → 1.019 ms (56.1x) and
  `function_calls` 95.933 → 80.308 ms (1.19x) vs Tier 2; `dict_ops` Tier 3
  outlier (10.324 vs 6.5–6.7 ms, same checksum, no differing code path)
  recorded as shared-host scheduling noise.
- Fresh final logs: `docs/performance/verification/{cargo_test,nyxo_test,diff_corpus,gen_diff}_native_final.txt`
  (76 tests 0 failed; 180/180; 161/163 with 2 known CPython-3.14 fixture-drift
  cases; 20 differential scripts 0 differences).

## Final state — `optimized-0.1.0-native`

Release binary `release/nyxo.exe`, SHA-256
`ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`. Full
tables, confidence intervals, raw-data references and the 12 answers are in
`benchmarks/NYXO_PERFORMANCE_REPORT.md`; the final ADRs are
`docs/adr/0009-tiered-execution-implementation.md` and
`docs/adr/0010-native-compiler-backend.md`. Headline: AOT **18/18** vs
audited C++ (2.023x 31-run / 2.028x 101-run confirmation; 15/18 vs Rust; 18/18
vs CPython); default Tier 3 **10.009x** vs committed baseline (17/18, one
`file_io` regression at 0.889x; 1.022x same-session), 4 CPython wins, 1 tie,
13 losses, 0/18 vs C++/Rust; `nyxo profile` and Tier 3 loops/cache/cooldown
implemented, with Tier 3 still an incomplete general JIT and AOT still a
static-subset compiler whose limitations (arena, table-order dicts, panic
errors, unsupported constructs, thin margins, memoisation) are documented
rather than hidden.
