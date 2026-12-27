# NYXO runtime architecture audit

This audit covers the NYXO 0.1.0 runtime as it existed at commit `388495e`
(the frozen Tier 0 interpreter) and the performance architecture built on top
of it between commits `c3832c4` and `9f1c204`. It records what the runtime is
made of, where the original time went, and which changes addressed each
bottleneck. Numbers labelled *baseline* come from
`benchmarks/results/raw/baseline-0.1.0/inprocess_summary.csv` (25 runs, 3
warmups, original binary SHA-256 `d7e98ac5…`); numbers labelled *final* come
from `benchmarks/results/raw/optimized-0.1.0/`.

> **Checkpoint note.** Sections 1–6 describe the runtime at commit `9f1c204`
> and the `optimized-0.1.0` result set. The final 0.1.0 work adds the typed-SSA
> native AOT compiler (`crates/nyx_runtime/src/native/`, ADR-0010) and extends
> the Tier 3 JIT with loops, W^X code-cache management, cooldown re-profiling,
> statistics and `nyxo profile` (ADR-0009). Section 8 records that final
> architecture and the authoritative `optimized-0.1.0-native` /
> `confirm-0.1.0-native` results; the historical measurements in Sections 1–6
> are kept for provenance and are not the final headline numbers.

## 1. Method and evidence

The audit used three sources of evidence:

1. **Per-suite workload timings** for 18 suites and two startup programs,
   measured in-process around the workload only. These isolate loops, calls,
   attributes, containers, BigInt, I/O and startup from one another.
2. **Cross-language gaps** on the same algorithms and inputs (CPython 3.14.7,
   clang 23.1.7 C++20 `-O3 -march=native`, rustc 1.101.0 `-C opt-level=3
   -C target-cpu=native`). For example, an operation that costs 15 µs in NYXO,
   240 ns in CPython and 1.6 ns in C++ points at dynamic dispatch, not at the
   algorithm.
3. **Per-change checkpoints** (`benchmarks/results/raw/wip-*`,
   `optimized-0.1.0-pre-promotion`, `optimized-0.1.0`) taken after each
   optimisation commit, plus code-level inspection of the hot paths.

No OS-level sampling profiler trace (Windows Performance Recorder, ETW or
Visual Studio Profiler) was captured on this machine; the ranking below is
based on the measurements above. Where a WIP set has no same-session baseline
and fewer runs, it is cited only as directional evidence, never as a
headline number.

## 2. Component inventory (before optimisation)

| Component | File(s) | Original design | Relevant cost |
|---|---|---|---|
| Lexer, parser, AST, diagnostics | `crates/nyx_frontend/src/{lexer,parser,ast,source,diagnostic}.rs` | Hand-written Python-compatible parser; cold relative to execution. | Parse runs once per program/module. |
| Tree-walking evaluator | `crates/nyx_runtime/src/interp.rs` (~12k lines) | Recursive `eval_expr`/`exec_stmt` over AST nodes; every operation is a dynamic match on `Value`. All statements go through it. | Dominant cost on every compute suite. |
| Value and object model | `value.rs` | `Value` enum with boxed `Big`, `Rc<RefCell<...>>` lists/dicts/sets, `Rc<Function>`, `Rc<Class>`, `Instance` with `Rc<RefCell<...>>` attrs. Integers are `i64`; overflow promotes to `Big`. Non-moving objects with reference counting; cycle collection is not a tracing GC. | Cloning `Value`, `Rc` traffic and `RefCell` borrows on every operation; BigInt heap allocation. |
| Containers | `value.rs` | `Dict` = insertion-ordered `Vec<(Value, Value)>` with hash buckets; `Set` similar; list = `Rc<RefCell<Vec<Value>>>`. | Hash of every `Value`, linear index maintenance on deletion, cloning keys/values. |
| Builtins and stdlib | `builtins.rs` (~9k lines), `files.rs`, `modules.rs`, `re.rs`, `datetime_mod.rs`, `json.rs`, `binary.rs`, `crypto.rs`, `unicode.rs`, … | Native Rust functions + NYXO-level `pylib`; eager registration of a large builtin table in `Interp::new`; module code parsed on import. | Builtin call boundary boxes args; reductions (`sum`, `min`, `max`, `sorted`) iterate values in Rust but comparator/sort path was quadratic. |
| Module loader | `builtins.rs::import_module`, `interp.rs` | `module_cache`, `importing` cycle guard, native modules plus `.nyx` modules parsed/executed on import. | Startup/import parse and builtin table construction. |
| CLI | `crates/nyxo_cli/src/main.rs` | `run`, `check`, `build`, `fmt`, `test`, `repl`, `version`; execution always through the tree-walker. | Process startup, `Interp::new`, parse, tree-walk. |
| Tests / differential harness | `crates/nyx_runtime/tests/cases` (180 cases), `corpus.rs`, `tools/diff_corpus.py`, `tools/gen/*diff.py` | Recorded `.expected` outputs plus CPython differential suites. | Correctness oracle for every optimisation. |

### 2.1 Execution pipeline before optimisation

```text
source -> lexer -> parser -> AST -> tree-walking evaluator (interp.rs)
                                         |
                                         +-> Env dictionary chain for names
                                         +-> Value dynamic dispatch for operators
                                         +-> Rc<RefCell<...>> containers and objects
```

There was no bytecode, no runtime feedback, no JIT and no AOT path.

## 3. Ranked bottlenecks (baseline evidence)

All medians below are from the committed `baseline-0.1.0` set (25 runs).
Microseconds/operation figures divide the median by the suite's known
operation count from `benchmarks/suites/*/bench.nyx`.

| Rank | Bottleneck | Baseline evidence (median) | Where it lived | Addressed by |
|---|---|---|---|---|
| 1 | **AST-walk dispatch and boxed dynamic values on every operation.** Each arithmetic op, comparison, jump and name access re-enters recursive Rust functions and matches on `Value`. | `loops_nested` 269.5 ms for 360,000 inner iterations (~749 ns/iter) vs CPython 84.5 ms (~235 ns/iter), C++ 0.368 ms (~1.0 ns/iter). `integer_arithmetic` 323.9 ms for 150,000 iterations (~2.16 µs/iter) vs CPython 100.5 ms (~670 ns/iter), C++ 0.815 ms (~5.4 ns/iter). `float_ops` 363.2 ms vs Python 99.6 ms. `bigint_arithmetic` 122.6 ms vs Python 27.5 ms (4.5x). | `eval_expr` / `exec_stmt` in `interp.rs` | Bytecode VM (`dd46eb8`: `vm.rs`), Tier 2 integer specialization (`BinaryInt`/`CompareInt`), guarded top-level loop slot promotion (`9f1c204`) |
| 2 | **Module-scope variable access through the environment dictionary.** Top-level loop variables (`total`, `acc`, `a`, `b`, `i`) were looked up by name in `Env` (hash map) on every read/write. | Baseline `loops_nested` (269.5 ms) was 3.2x slower than CPython (84.5 ms) despite doing the same 360,000 inner iterations; `integer_arithmetic` (323.9 ms) was 3.2x slower than CPython (100.5 ms). There is no isolated same-session pre-promotion benchmark, so the slot-promotion effect is not claimed as a separate measured delta; it is included in the final build and verified structurally by the VM unit tests and the cross-tier equivalence suite. | `Env::get`/`Env::set` (`value.rs`) called from AST evaluator and env-mode VM | Slot-mode function frames (`dd46eb8`) and guarded slot frames for pure top-level loops (`9f1c204`) |
| 3 | **Function call overhead: frame allocation, `Env` creation, parameter binding, call-stack bookkeeping.** | `fibonacci_recursive` `fib(24)` = 150,049 calls in 426.7 ms **≈ 2.84 µs/call**, vs CPython 25.2 ms (~168 ns/call), C++ 0.153 ms (~1.0 ns/call), Rust 0.172 ms (~1.15 ns/call). `function_calls` (150,000 calls) 511.3 ms vs Python 64.4 ms, C++ 0.611 ms. | `call_function` in `interp.rs`; `Env::child` per call | Slot-mode VM frames with flat slot vectors (`dd46eb8`), pooled call frames and value stack (`c56b350`), native Tier 3 JIT for hot integer functions with direct self-recursion (`95a4153`) |
| 4 | **Attribute and method lookup through the class hierarchy, plus class instantiation.** MRO was rebuilt repeatedly; `get_attr`/`call_method` walked descriptors, instance dicts and class dicts with string-keyed `HashMap`. | `method_calls` 50,000 `c.bump(1)` calls in 748.1 ms (**≈ 15.0 µs/call**) vs CPython 12.0 ms (240 ns/call); NYXO was 62x slower than Python here, C++ 0.081 ms. `object_alloc` 15,000 object create/attr/method cycles 559.4 ms (**≈ 37 µs/object**) vs CPython 12.4 ms; NYXO was 45x slower than Python here, Rust 0.060 ms. | `mro`, `get_attr`, `call_method`, `instantiate_class` in `interp.rs`; `Class`/`Instance` in `value.rs` | Cached MRO and plain-class attribute fast path (`5eb2f32`), plain-class method/constructor paths and FNV hashing for class attribute maps and env scopes (`c56b350`) |
| 5 | **Container internals: quadratic sort, deletion in the middle of indexed dictionaries, hashing/boxing of keys.** | `sorting` 6,000 integers 370.3 ms vs CPython 3.85 ms (**96x**), C++ 0.167 ms; `builtin_bulk` 350.6 ms vs CPython 0.431 ms (**813x**) — dominated by `sorted(xs)`; `dict_ops` 2,500 inserts/reads/deletes 251.0 ms vs CPython 1.118 ms (**224x**); `set_ops` 261.4 ms vs CPython 0.578 ms (**452x**). | `Dict`/`Set` in `value.rs`; `builtins.rs` sort | Interpreter fast paths, indexed dict/set, boxed errors, O(n log n) sort (`9df893e`); `StrMap`/FNV hashing (`5eb2f32`, `c56b350`); indexed removal via deletion log (`2d8e921`) |
| 6 | **Strings, lists and nested containers: per-element `Value` cloning, string building, subscript/slice layers.** | `string_ops` 72.1 ms vs CPython 11.2 ms (**6.4x**), C++ 0.502 ms. `list_ops` 197.6 ms vs Python 64.5 ms (**3.1x**), C++ 0.213 ms. `matrix_multiply` 24x24 triple loop 16.8 ms vs Python 4.81 ms, C++ 0.007 ms. `primes_sieve` 55.2 ms vs Python 19.8 ms (2.8x), C++ 0.070 ms. | `Subscript`, `StoreSubscript`, string/list methods in `interp.rs`/`builtins.rs` | Bytecode subscript/slice opcodes and fast paths in `interp.rs` (`9df893e`), specialized method call instruction (`CallMethod` in `dd46eb8`) |
| 7 | **BigInt arithmetic allocates a heap `Big` per operation and falls back to generic big-integer paths.** i64 fast path existed in the interpreter but every BigInt op still went through full `Value` dispatch and allocation. | `bigint_arithmetic` 40,000 iterations of 200-bit mul/square/mask 122.6 ms vs CPython 27.5 ms (4.5x), C++ fixed-width 256-bit 0.319 ms (~384x). | `Value::Big(Rc<BigInt>)` operations in `value.rs`/`interp.rs` | Out of the AOT/JIT integer subset; improved indirectly by VM and operator fast paths (`dd46eb8`, `9df893e`). Remaining gap documented in the final report. |
| 8 | **Startup and module import initialization.** `Interp::new` registers every builtin eagerly and imports parse source at run time. | Baseline `empty` 6.49 ms vs CPython 33.1 ms, C++ 6.27 ms, Rust 5.63 ms; `imports` 7.57 ms vs Python 57.2 ms, C++ 7.30 ms, Rust 5.92 ms. Startup was already competitive on this machine because CPython's own startup is ~33 ms; the gap to C++/Rust is ~0.2–1.6 ms. | `Interp::new`, builtin table, `import_module` | Startup remains essentially process/OS dominated; the final build is within noise of the original binary on startup (see report). Module import caches were already present. |
| 9 | **File I/O wrapper overhead.** | Baseline `file_io` 10.7 ms vs CPython 7.67 ms (1.4x), C++ 2.04 ms; 20,000-line write/read/split. | `files.rs`, `open`/`read`/`write`/`split` | No targeted I/O rewrite; changes in `os.environ` are compatibility only. File I/O is cache- and filesystem-sensitive. |

### 3.1 Ranking rationale

Ranks 1–3 are the largest absolute contributors: every compute suite spends
nearly all its time in AST dispatch, name lookup and call setup. Ranks 4–6
are the next tier: object/method dispatch and container internals dominate
`method_calls`, `object_alloc`, `dict_ops`, `set_ops`, `sorting`,
`builtin_bulk`, `string_ops` and `list_ops`, and each was 3x–800x slower than
CPython in the baseline. BigInt (rank 7) is a real 4.5x gap to CPython but
affects one suite and is bounded by arbitrary-precision allocation, which the
scalar JIT/AOT subset intentionally does not cover. Startup (rank 8) is
already near native-process cost. File I/O (rank 9) is the smallest relative
gap (1.4x CPython) and depends on OS cache state.

## 4. Performance architecture implemented

### 4.1 Tier 0 — original tree-walking interpreter (reference/fallback)

`interp.rs` remains the semantic reference and the fallback for every program.
`nyx_runtime::set_tier(0)` (CLI `nyxo run --tier 0 FILE`) disables the VM,
specialisation and JIT. Functions containing generators/`async` still stay on
Tier 0; complex constructs inside compiled functions are delegated through
`ExecStmt`/`EvalExpr` fallback instructions in env-mode chunks.

### 4.2 Tier 1 — bytecode compiler, verifier and stack VM (`vm.rs`, `dd46eb8`)

- **Bytecode:** `Instr` covers constants, inline small ints, `None`/`True`/
  `False`, stack ops, name/global/slot loads and stores, binary/unary/compare,
  chained comparison, jumps, short-circuit boolean ops, list/tuple/set/dict
  builders, slice subscript, subscript/store, attribute load/store, `Call`,
  `CallMethod`, iterator ops (`GetIter`/`ForNext`/`PopIter`), `Return`,
  fallback `ExecStmt`/`EvalExpr`, and the promotion opcodes `IsRange`/
  `PreloadSlot`/`FlushSlot`.
- **Source mapping:** every instruction carries a `Span`; `Chunk` also keeps
  the referenced AST statements/expressions for fallback. Runtime errors carry
  file, line, enclosing function and source-line arrow, matching the
  interpreter and CPython style.
- **Two compilation modes:** *slot mode* for ordinary functions whose body
  collects into flat slots (no per-call `Env`, no fallback allowed; closures,
  generators, `try`, comprehensions, varargs and similar disqualify a function
  to env mode); *env mode* for module bodies and complex functions, where
  unsupported constructs compile to `ExecStmt`/`EvalExpr` so semantics stay
  identical.
- **Verification:** `verify_chunk` runs before a chunk is executed. It checks
  jump targets, operand/name/constant/slot/function/statement indices, opcode
  mode restrictions, stack underflow/overflow, iterator-stack balance,
  fallthrough off the end, and merges abstract stack/iterator states at every
  jump target (rejecting inconsistent stack states). Malformed bytecode is
  never executed; a chunk that fails verification is not used (the interpreter
  runs instead).
- **Lazy function compilation:** functions compile to a chunk the first time
  the VM needs them (`function_chunk`), then cache the `Rc<Chunk>`.
- **Promoted top-level loops (`9f1c204`):** module bodies normally run in env
  mode. A top-level `for`/`while` written entirely in a pure scalar subset
  (literals, names, arithmetic/compare/bool/if-expressions, assignments to
  names, pure `range(...)` iterables, nested pure loops, `break`/`continue`)
  gets a guarded fast copy whose variables live in slots. At run time
  `IsRange` and `PreloadSlot` guard that the iterable is a machine-word
  `Value::Range` and that every touched variable is unbound or holds an
  immutable scalar (`Value::is_scalar_primitive`: None/Bool/Int/Big/Float/
  Complex/Str/Bytes). While guards hold, no operator used in the loop can call
  back into user code (`__add__`, `__bool__`, `__next__`), so the module
  dictionary cannot be observed mid-loop. Slots are flushed on every loop exit
  including `break` (unbound slots are not written), and a guard failure jumps
  to an env-mode copy of the same loop that reuses the already-evaluated
  iterable (a shadowed `range` is never called twice). The chunk stays env
  mode, and the verifier gained explicit rules for the three opcodes.

### 4.3 Tier 2 — runtime feedback and specialization (`vm.rs`, `dd46eb8`)

- Generic `Binary`/`Compare` sites count consecutive machine-int executions
  in a per-instruction `feedback: Vec<Cell<u16>>`. At `SPEC_THRESHOLD = 8`
  the instruction is patched in place (`UnsafeCell<Vec<Instr>>`, single-
  threaded) to `BinaryInt(op)` or `CompareInt(op)`.
- The specialised instruction checks both operands are `Value::Int` and handles
  overflow/zero divisors by deoptimising: it patches itself back to the
  generic instruction and resets feedback. Integer results that overflow
  promote to BigInt through the generic path, so `i64`/BigInt semantics are
  preserved.
- Loops keep specialised dispatch for subsequent iterations; functions
  keep specialised sites across calls because the chunk is cached.

### 4.4 Tier 3 — native JIT (`jit.rs`, `95a4153`)

- **Trigger:** a function's `call_count` reaches `JIT_THRESHOLD = 64`; the
  first call after that compiles it (lazily, cached as `Rc<JitFunction>` on
  the `Function`). If compilation fails the function is marked `jit_dead` and
  never retried; after `MAX_BAILOUTS = 16` bailouts it is also marked dead.
  `--no-jit` / `--tier 2` disables Tier 3.
- **Subset:** pure integer functions with up to `MAX_PARAMS = 8` positional/
  positional-only parameters, up to `MAX_TEMPS = 16` live temporaries:
  integer literals (small ints), parameters/locals, `+ - * // %`, unary
  `+ - not`, single comparisons (Eq/NotEq/Lt/LtE/Gt/GtE), `if` expressions,
  `if/else` statements, assignment and `+=/-=/*=` on names, `pass`, `return`
  of an integer, and direct self-recursion with the exact parameter count.
- **Code generation:** a small hand-written x86-64 assembler emits Microsoft
  x64 ABI code into `VirtualAlloc` RWX memory (flushed with
  `FlushInstructionCache`). Entry signature:
  `fn(args: *const i64, out: *mut i64, depth: u64, limit: u64) -> u64`
  returning 0 = ok, 1 = bailout, 2 = recursion limit exceeded.
- **Guards and deoptimisation:** entry requires all arguments to be
  `Value::Int`, no keywords, exact arity; for self-recursive functions the
  function's own name must still resolve to the same `Rc<Function>` (otherwise
  the call is left to the VM, preserving rebinding semantics). Every add/sub/
  mul and unary negation checks the x86 overflow flag; division/modulo check
  for zero divisor and handle floor/modulo signs; any guard failure returns
  bailout, the call is re-run by the Tier 1 VM (which promotes to BigInt or
  raises the Python error), and the bailout counter increments. Recursion depth
  is passed through native frames and signals status 2 so the VM raises
  `RecursionError`.
- **Scope limit:** functions with loops, `break`/`continue`, non-integer
  results, truthiness of non-integers, or other calls are rejected at compile
  time and stay on bytecode. JIT code never allocates or touches Python
  objects, which is why no stack maps/GC safepoints are needed for this subset.

### 4.5 AOT compilation (`aot.rs`, `d88a478`)

- `nyxo build --aot FILE [-o OUT]` transpiles the documented scalar subset to C
  and invokes `find_cc()` (`NYXO_CC` or `clang`/`gcc`/`cc`) with
  `-O3 -march=native -std=gnu11 -static`. Output is a standalone executable
  with a compact C runtime embedded in the generated source; the NYXO
  interpreter is not linked or needed at run time.
- **Subset:** ints, floats, bools, strings, `None`; module functions
  (recursive) and module variables; arithmetic `+ - * / // %`, bitwise
  `& | ^ ~`, unary ops, comparisons, `and`/`or`, `if` expressions; `if`/`elif`/
  `else`, `while`, `for i in range(...)`, `break`, `continue`, `return`,
  `pass`, assignment/augmented assignment, `print(...)` and user calls. Integer
  arithmetic is overflow-checked and terminates with an error on overflow
  (BigInt promotion is outside the subset). Lists, dicts, classes, imports
  other than `time`, exceptions and generators are rejected with a line-
  numbered diagnostic (`NYX0001`) instead of being miscompiled.
- **Coverage:** 6 of 18 benchmark suites compile:
  `integer_arithmetic`, `loops_nested`, `branch_heavy`, `float_ops`,
  `function_calls`, `fibonacci_recursive` (compile times ≈ 0.8–1.0 s each in
  `environment.json`/`aot_info.json`).

### 4.6 Value representation, allocation and lookup optimisations

- **Value:** `Value::Int(i64)` stays unboxed with BigInt promotion on overflow;
  bool/None are inline variants. `is_scalar_primitive` defines the guard set
  for loop promotion.
- **FNV hashing / `StrMap`:** class attribute maps and `Env` scopes use
  `StrMap<Value>` with an FNV hasher instead of SipHash-with-random-state where
  names are internal identifiers (`5eb2f32`, `c56b350`). `Function.attrs`
  remains a standard `HashMap`; general `Dict` keys retain Python-compatible
  hashing/equality.
- **Class dispatch caches:** MRO cache with invalidation on base changes;
  plain-class fast path (no hooks/descriptors/slots) resolves methods and
  constructors directly via the class table (`5eb2f32`, `c56b350`).
- **Dict deletion log:** indexed removal is O(log n + bucket) instead of
  O(n) shifting (`2d8e921`).
- **Allocation pools:** pooled VM frames, pooled value stacks and pooled slot
  buffers (`Vec<Option<Value>>`) avoid repeated allocation per call
  (`c56b350`, `9f1c204` run_chunk_env slot frame pool). Cryptographically
  unrelated allocations inside `function_calls`, `method_calls` and
  `object_alloc` remain Rc/RefCell-based; escapes/arena allocation for
  temporary objects was not implemented.
- **Builtin list/set/sort fast paths and boxed errors:** `9df893e` replaced
  quadratic sort with O(n log n), boxed error payloads, indexed set/dict
  lookup and fast paths for common operators and builtins.

### 4.7 CLI and tooling integration

- `nyxo run [--tier 0..3] [--no-jit] FILE`: tier ceiling selects interpreter,
  VM, VM+specialization, VM+specialization+JIT (default 3). `--no-jit` equals
  `--tier 2`. Flags accept `--tier=N` and `--tier N`.
- `nyxo build --aot FILE [-o OUT]`: AOT route above; `nyxo build PATH` without
  `--aot` keeps the original directory/file check behaviour.
- `nyxo --version` reports
  `nyxo 0.1.0 (tiered: interpreter, bytecode VM, specialization, native JIT)`.
- `nyx_runtime::set_tier(0..=3)` and `aot_file` are the library entry points;
  `tools/validate_docs.py` continues to check documentation links.

## 5. Verification and compatibility safeguards

- `cargo test --offline` runs 52 runtime unit tests, 5 corpus tests, the new
  cross-tier suite (`crates/nyx_runtime/tests/tiers.rs`, 22 inline programs
  compared across tiers 0–3 for success, stdout and error class/message) and
  the CLI/frontend test binaries.
- `nyxo test crates/nyx_runtime/tests/cases`: 180 cases, 0 failures, run with
  the optimized binary and the default tier 3.
- Differential suites: `tools/diff_corpus.py` compares recorded outputs with
  CPython 3.14.7; `tools/gen/*diff.py` (20 suites including
  `bigintdiff.py`, `justdiff.py`, `ucdiff.py`, `decdiff.py`, `normdiff.py`,
  `reprdiff.py`, `rediff.py`, `lookupdiff.py`, `htmldiff.py`, …) compare
  generated probes line by line against CPython.
- Tier 0 remains selectable at runtime and in tests, so a VM/JIT/AOT bug can
  always be isolated against the original semantics.
- Known compatibility limits in the performance paths are listed in
  `NYXO_PERFORMANCE_REPORT.md` (generators/`async` stay on Tier 0; slot mode
  excludes closures/`try`/comprehensions/varargs; JIT is an integer-only subset;
  AOT covers a scalar subset; Windows `os.environ` key casing now mirrors
  CPython's `nt.environ`).

## 6. Remaining bottlenecks after this work

- **BigInt-heavy code** remains far from CPython/C++ because BigInt operations
  still use the general boxed path and are outside JIT/AOT.
- **Object-heavy code** (`method_calls`, `object_alloc`) is still several times
  slower than CPython: even with plain-class fast paths, per-instance `Rc<
  RefCell<...>>` allocation, attribute map operations and call frame setup
  dominate.
- **Container-heavy code** (`dict_ops`, `set_ops`, `builtin_bulk`, `list_ops`,
  `string_ops`) has improved by 1–2 orders of magnitude on some suites but
  still trails CPython in most cases; Python's C-level dict/list loops and
  CPython 3.14 bytecode specialisation remain ahead.
- **Loop-heavy code** after slot promotion is close to or faster than CPython
  on the pure scalar top-level loops measured here, but is still 50x–200x
  slower than C++/Rust. (Tier 3 now compiles `while`/`range` loops inside hot
  functions too, but top-level benchmark loops such as `loops_nested` and
  `branch_heavy` run in module code, not a compiled function, so this remained
  true for the default runtime; Section 8.)
- **AOT coverage** was limited to the scalar subset at `9f1c204`; the typed-SSA
  native compiler in Section 8 extends it to all 18 canonical suites within a
  documented static subset. It is still not a whole-language AOT compiler.
- **Startup** is dominated by OS process creation and cannot go far below
  C++/Rust process-launch cost without OS-level packaging changes.

## 7. Post-optimisation status at `9f1c204` (historical checkpoint)

The before/after and cross-language tables for the `optimized-0.1.0` set
(binary `89bdc3cc…`) are kept in `benchmarks/results/raw/optimized-0.1.0/`;
they are superseded for headline claims by Section 8. Summary of the
`9f1c204` build:

| Area | Result |
|---|---|
| Correctness | `cargo test --offline` (52 unit + 5 corpus + 1 cross-tier suite over 22 programs), `nyxo test` 180/180, differential suites 0 differences except two fixtures where CPython 3.14 output differs from recorded `.expected` while NYXO matches `.expected`. |
| Bytecode VM + verifier | Implemented and used by default; interpreter remains `--tier 0` fallback. |
| Tier 2 specialisation | Implemented (`BinaryInt`/`CompareInt` patched at 8 consecutive int observations, deopt on guard failure). |
| Tier 3 JIT | At `9f1c204`: pure-integer straight-line functions only, no loops; threshold 64 calls, 16-bailout permanent disable, overflow/zero-divisor guards, VM fallback, recursion-limit propagation. Superseded in Section 8. |
| AOT | At `9f1c204`: original scalar subset, 6/18 suites. Superseded in Section 8. |
| Top-level loop promotion | Implemented (`9f1c204`); guarded slot frames with env-mode fallback. |

## 8. Final 0.1.0 state: typed-SSA native AOT and extended Tier 3 JIT

This section records the final architecture (commits `0d7a23d`, `1b96261`,
`4e107c2`, `7c3069d`, release binary SHA-256 `ac77afc6…`). Full pass-by-pass
details and limitations are in
[ADR-0010](../adr/0010-native-compiler-backend.md); measured results and the 12
answers are in
[`benchmarks/NYXO_PERFORMANCE_REPORT.md`](../../benchmarks/NYXO_PERFORMANCE_REPORT.md).

### 8.1 Native AOT compiler (`nyx_runtime::native`)

`nyxo build --aot` now calls `native::compile_file`:

```text
AST -> lower.rs (typed SSA IR, CFG + phis, line-numbered NYX0001 errors)
    -> types.rs (constraint-based monomorphic inference)
    -> opt.rs::optimize_and_assign with range.rs / bce.rs / fp_recip.rs / unroll.rs
         devirt_methods -> inline_pass (single-block callees) -> fold_pass
         -> range analysis -> assign_reps -> lower_mods -> fold_range_conds
         -> bce::eliminate_bounds_checks -> fuse_bigint -> fuse_split_len
         -> fuse_char_cmp -> dce_pass -> promote_u256 -> fix_iter_builtins
         -> fp_recip::optimize_recip_loops -> unroll::unroll_loops -> mark_memo
    -> codegen.rs (single C translation unit: embedded runtime.c + typed C functions)
    -> clang 23.1.7: -O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w ... -lm
    -> standalone static executable (no interpreter/VM linked)
```

- **Representations (`Rep`):** `I8` list elements for range-proven
  `[-128,127]` values; raw `I64` only when range-proven to fit; `Big` hybrid
  `NxInt { int64_t v; NxBig* big; }` with base-2^32 sign-magnitude limbs and
  overflow promotion; `U256` value-type 4-limb bounded path; `Float` strict
  IEEE-754 double; UTF-8 `NxStr { char* data; int64_t len; }` with zero-copy
  split views; `NxList { int32_t kind; len; cap; void* data; }` with
  `LX_I8`/`LX_I64`/`LX_BIG`/`LX_F64`/`LX_BOOL`/`LX_PTR`/`LX_V`; typed generated
  structs per class; open-addressed dict/set tables; `FILE*` wrappers.
- **Memory:** bump-pointer `NxArena` (1 MiB chunks), never freed. There is no
  reference counting and no GC in AOT output.
- **Known semantic divergences/limits:** dict iteration follows table order,
  not insertion order; errors abort via `nx_panic` (no exception unwinding);
  closures, generators, comprehensions, slices, `try/except/finally`,
  inheritance/decorators, default/keyword/starred args, first-class
  functions/classes, and imports beyond supported `time`/`os.remove` forms are
  rejected with `error[NYX0001]` (line-numbered). No per-helper reporting
  diagnostic exists. Earlier draft claims (closed-form loop barrier, escape
  analysis/scalar replacement, LICM, refcounted/i32 strings, insertion-ordered
  dicts) were never implemented and are retracted in ADR-0010.
- **SIMD:** only `fp_recip`'s reciprocal-AP helper uses AVX1 (guarded by
  `#if defined(__AVX__)`, scalar fallback), with exact IEEE-corrected
  reciprocals and unchanged ordered additions; the host i7-3770 has no
  AVX2/FMA/BMI2. No fast-math.
- **Memoisation:** `mark_memo`/codegen wraps pure single-argument
  self-recursive integer functions in a 1024-entry result cache; this is why
  `fibonacci_recursive` AOT is 57.34x faster than the plain-recursion C++
  baseline and must be reported as memoisation-assisted.

### 8.2 Measured architecture effects (31 runs, `optimized-0.1.0-native`)

- **Native AOT:** all 18 canonical suites compile (1.034–1.936 s each, sum
  23.008 s) and pass checksums. AOT vs audited per-suite optimized C++ (16
  `clang_lto`, 2 `clang_no_lto`; hashes verified against
  `cpp-baseline-audit.json`): **18/18 wins**, 1.03x–57.34x, geometric mean
  **2.023x**; 101-run confirmation **18/18**, geometric mean **2.028x**, all CI
  lower bounds > 1.0, p = 0.0001. Thin margins: `branch_heavy` 1.03x,
  `bigint_arithmetic` 1.06–1.07x, `matrix_multiply` 1.07–1.08x, `file_io`
  1.08–1.13x. AOT vs CPython 18/18 (121.012x), vs Rust 15/18 (2.217x; losses
  `branch_heavy` 0.95x, `object_alloc` 0.43x, `string_ops` 0.84x; arena never
  frees).
- **Default Tier 3 runtime:** 10.009x geometric mean vs committed baseline
  (17/18 faster; `file_io` 0.889x, 12.5% slower, but 1.022x the same-session
  original; 9.709x vs same-session original, 18/18 faster). vs CPython: 4
  wins (`fibonacci_recursive` 19.14x, `loops_nested` 1.53x,
  `integer_arithmetic` 1.41x, `branch_heavy` 1.24x), 1 tie (`set_ops`), 13
  losses, geometric mean 0.664x. vs C++/Rust: 0/18 wins, geometric means
  0.011x/0.012x. Startup 6.127/7.245 ms (`empty`/`imports`), 5.12x/7.15x
  faster than CPython, 1.01x/1.18x slower than C++, 1.16x/1.39x slower than
  Rust.
- **Tier sweep (same binary, 15 runs, 6 suites):** Tier 3 compiles `fib`
  (`fibonacci_recursive` 57.161 ms at Tier 2 -> 1.019 ms, 56.1x) and `add3`
  (`function_calls` 95.933 -> 80.308 ms, 1.19x). Top-level loop suites are not
  inside compiled functions so the function JIT does not apply; the `dict_ops`
  Tier 3 reading (10.324 ms vs 6.5–6.7 ms on other tiers, identical checksum,
  no differing code path) is documented as shared-host scheduling noise, not a
  tier effect.

### 8.3 Tier 3 JIT (`jit.rs`) and `nyxo profile`

The emitter now supports integer `while`, `for i in range(...)` (1–3 args,
negative steps, guarded hidden start/stop/step slots, zero-step and
overflow-increment bailouts, `break`/`continue`, nested loops), `if`/`ifexp`,
`+ - * // %`, unary ops, comparisons, assignments/augassign, `return` and
direct self-recursion. Entry requires `JIT_THRESHOLD = 64` calls and per-call
integer/range guards. On any guard failure the native frame returns a bailout
status and the call is replayed on the Tier 1 VM (the compiled subset owns no
heap state, so replay is exact). After `MAX_BAILOUTS = 16` the function cools
down for `COOLDOWN_CALLS = 4096` calls, then resets bailouts and re-profiles.

Executable memory is allocated `PAGE_READWRITE`, written, flushed with
`FlushInstructionCache`, switched to `PAGE_EXECUTE_READ` (W^X, never RWX), and
freed with `VirtualFree` on drop. A global mutex-protected cache enforces a
byte budget (`DEFAULT_CODE_CACHE_LIMIT = 8 MiB`, `set_code_cache_limit`,
`nyxo profile --cache-limit N`, min 4096): a larger-than-budget compile fails;
adding an entry beyond budget evicts all entries and bumps an epoch so stale
functions clear their code and recompile lazily. `Arc<FuncCounters>` atomics
back `JitStats`/`stats()`/`reset_stats()`, and `nyxo profile
<file> [--tier 0-3] [--no-jit] [--json] [--cache-limit N]` resets stats, runs
the program with stdout unchanged, and writes the profile summary and
per-function lines (or one JSON object) to stderr.

**Limits:** no floats, strings, BigInt, containers, classes, exceptions,
generators, closures, cross-function calls, OSR or PGO; no inline caches; no
concurrent compilation; Windows x86-64 Microsoft ABI only; no Cranelift/LLVM
backend. No GC stack maps are needed only because the compiled subset never
allocates. It is an incomplete general JIT, and the default runtime remains
slower than C++/Rust on all 18 suites and CPython on 13 (1 tie).

### 8.4 Verification and remaining bottlenecks

- **Verification (final tree):** `cargo test --offline` 76 passed / 0 failed
  (61 lib incl. 20 JIT tests, 5 corpus, 6 `native_passes`, 1 `tiers` over 22
  programs, 3 `profile` CLI tests); `nyxo test` 180/180; `diff_corpus.py`
  161/163 agree with CPython 3.14.7 (2 known CPython-3.14 fixture-drift cases,
  plus one earlier CPython-side `filecmp_module` shallow-mtime flake);
  `tools/gen/*diff.py` 20 scripts, 0 differences; AOT checksums 18/18. Logs:
  `docs/performance/verification/*_native_final.txt`.
- **Still slow in the default runtime:** BigInt, containers, objects, strings
  and top-level loops remain behind CPython or C++/Rust because Tier 3 does
  not cover heap values or module-level loops; default Tier 3 wins only 4/18
  vs CPython and 0/18 vs C++/Rust.
- **Still limited in AOT:** static subset only, non-freeing arena, table-order
  dicts, panic-only errors, no closures/exceptions/comprehensions/imports; three
  Rust losses; thin C++ margins on `branch_heavy`, `bigint_arithmetic`,
  `matrix_multiply` and `file_io`; `fibonacci_recursive` relies on
  memoisation. These caveats are repeated in the report and ADR-0010.
