# 05 — Compiler pipeline, execution tiers, and build system

> **Status:** Phase 0 draft. Normative for Phases 1–5 and the performance architecture through Phase 10.
> **Core invariant:** every program has a correct generic execution path. Specialization is an optimization with a guard and a deoptimization route, never a second semantics.

## 1. Pipeline overview

```text
 source (.py | .nyx)
   |
   v
 [lexer] -> tokens + trivia + source map
   |
   v
 [parser] -> AST (spans, error nodes)
   |
   v
 [resolver/lowering] -> HIR (names resolved, Python semantics explicit)
   |
   v
 [semantic analysis] -> types, effects, escape facts, call graph, purity
   |
   v
 [TIR] -> typed SSA with unions, guards, exception edges
   |
   v
 [MIR] -> memory-explicit CFG: allocations, refcounts, safepoints, stack maps
   |
   +--> [Tier 0 bytecode] --> interpreter
   +--> [Tier 1 Cranelift] --> baseline JIT
   +--> [Tier 2 LLVM] --> optimizing JIT and AOT
   |
   v
 [linker/runtime] -> native executable or module cache
```

The front end is shared by all execution modes. Tier 0 always exists; a native build is not allowed to require a compiler at runtime unless it embeds one deliberately (it does not in v1.0).

## 2. Workspace and crate boundaries

Planned Rust workspace (created incrementally; no placeholder directories):

| Crate | Responsibility |
|---|---|
| `nyxo-driver` | Orchestrates compilation, linking, caching, CLI commands |
| `nyxo-syntax` | Source map, lexer, parser, AST, diagnostics |
| `nyxo-hir` | Name resolution, scopes, Python desugaring, HIR |
| `nyxo-semantics` | Class/MRO analysis, effects, purity, call graph |
| `nyxo-types` | Inference, representations, guards |
| `nyxo-ir` | TIR and MIR definitions, verifier |
| `nyxo-opt` | Target-independent optimization passes |
| `nyxo-vm` | Tier 0 bytecode VM and inline caches |
| `nyxo-jit` | Tiering, profiles, invalidation, OSR, deopt |
| `nyxo-codegen-cranelift` | Tier 1 code generation |
| `nyxo-codegen-llvm` | Tier 2 and AOT code generation |
| `nyxo-runtime` | Objects, GC, exceptions, frames, modules, threads |
| `nyxo-stdlib` | NYXO and native standard library modules |
| `nyxo-lsp` / `nyxo-dap` | Language server and debug adapter |
| `nyxo-ai` | AI supervisor and sidecar protocol |
| `xtask` | Reproducible build, packaging, benchmark, and release tasks |

Toolchain policy:

- Rust stable, pinned in `rust-toolchain.toml` once Phase 1 starts. No nightly features in shipped code.
- Cranelift pinned to an exact version for Tier 1. It is a stable, fast-compiling baseline backend; generated code is checked by the same stack-map/deopt protocol as LLVM.
- LLVM 18 or 19, pinned and verified at build time. Initially accessed through a safe wrapper (`inkwell` or equivalent); direct `llvm-sys` only in audited modules. Prebuilt LLVM SDKs are used in CI; version drift is a build error, not a warning.
- `unsafe` Rust is confined to runtime/native-boundary crates, documented, and covered by Miri/sanitizer tests.

Dependency policy: workspace-internal crates first; vetted ecosystem crates for HTTP, SQLite, TLS, hashing, and serialization; no dependency is added without a license/security review and a reason recorded in the PR. The compiler does not depend on CPython.

## 3. Front end and HIR

### 3.1 Resolution

Resolution builds symbol tables for modules, functions, classes, comprehensions, and exception handlers. It determines local/cell/free/global/builtin classification, detects `global`/`nonlocal` violations, and mangles private names. Dynamic constructs (`exec`, `eval`, `globals()` mutation, `__build_class__` overrides, star imports) are recorded as escape hatches that limit later assumptions.

Name resolution errors are compile-time errors with the same categories as Python (`NameError` is a runtime error, but `SyntaxError`-level binding errors are compile-time; unbound locals become runtime `UnboundLocalError`). The distinction is part of Python and must not be generalized.

### 3.2 Lowering to HIR

HIR makes Python semantics explicit and removes syntactic sugar without executing user code:

| Source construct | HIR lowering obligations |
|---|---|
| Function definition | create function object at the right time; evaluate defaults and annotations in definition order; set `__qualname__`, `__module__`, `__doc__`, `__annotations__`; apply decorators bottom-up |
| Class definition | evaluate bases/keywords; create namespace; execute body in class scope; call metaclass with the namespace; run `__set_name__`; call `__init_subclass__`; apply decorators |
| Decorator | evaluate decorator expressions top-down, apply bottom-up; statement decorators lower to context-manager entry/exit or value application per [06](06-builtins.md) |
| `for` | `iter`/`__next__`; `StopIteration`; `else`; cleanup of temporaries |
| Comprehension | implicit function scope; evaluate outermost iterable outside; walrus binding to the containing scope; async iteration variant |
| `with` | enter/exit protocol, exception suppression, multiple managers; special-method lookup on the type |
| `try`/`except*` | handler matching, splitting, chaining, `else`/`finally`, exception state save/restore |
| `match` | subject evaluation once, pattern tests in order, capture binding, guards, irrefutability checks |
| Generator/async function | state machine over suspension points; frame ownership; cleanup/close/throw |
| Import | `__import__` semantics, `fromlist`, package context, `__all__` for star imports |
| `assert` | conditional on `__debug__`; message evaluation only on failure |
| Annotations | Python 3.13 evaluation order; store per documented semantics; no compile-time execution of arbitrary annotation expressions |
| Assignment/unpacking | evaluation order, target writes, starred targets, augmented assignment read-modify-write, `del` |
| `super()` | zero-argument form with the `__class__` cell; explicit form; descriptor binding |

HIR is also where NYXO extensions become library calls and explicit contracts. No directive is implemented by rewriting Python semantics: `@web` becomes route registration, `@display` becomes a scoped sink, `train` becomes a runtime training call, and capability `call` becomes an audited call.

### 3.3 Semantic analysis

The analysis stage produces:

- a **module graph** with static imports and possible dynamic imports;
- a **call graph** with direct, devirtualized, and unknown edges;
- **class facts:** MRO, layout, descriptors, version counters, possible subclasses;
- **type facts and representation refinements** per SSA value;
- **effect summaries** per function;
- **escape facts** for allocation sites;
- **exception summaries** where statically known;
- **purity/race-free certificates** for `@parallel`;
- **optimization barriers** for tracing, reflection, `gc`, weakrefs, `id`, and monkeypatching.

Analyses are conservative. A missing fact costs performance; an incorrect fact costs correctness. Every fact used for speculative optimization must have a guard or an invalidation path.

## 4. TIR and MIR

### 4.1 TIR: typed SSA

TIR is SSA with explicit blocks, phis, unions, and exception edges. Operations fall into three classes:

1. **specialized operations** (`int.add.checked`, `list.get_exact`, `str.concat`) with representation types;
2. **guarded operations** (exact type, class version, container length) whose failure edges lead to deopt or generic fallback;
3. **generic operations** (calls into runtime helpers that implement full Python protocol dispatch).

TIR preserves Python evaluation order and exception points. An operation that can raise has an exception edge to the nearest handler or an escape edge. Purity metadata never permits moving a raising operation across a potentially raising operation unless the exception behavior is proven unchanged.

### 4.2 MIR: memory and runtime contract

MIR makes the runtime contract explicit:

- every allocation and its lifetime region;
- every reference-count acquire/release and ownership transfer;
- calls with hidden context, argument shapes, and return ownership;
- safepoints with stack maps and deopt state;
- exception checks and handler targets;
- frame materialization points;
- native roots for calls that may re-enter Python;
- GC-tracked fields and write barriers (only where the collector needs them).

A MIR verifier checks dominance, type/representation consistency, exception-edge coverage, refcount balance, and stack-map completeness. Unverified MIR is a compiler bug.

## 5. Execution tiers

### 5.1 Tier 0 — interpreter

Tier 0 is a register-based bytecode VM designed for fast startup and complete semantics, not for peak speed. It provides:

- immediate execution with no warmup;
- inline caches for attributes, calls, and binary operations;
- precise frames for tracing and generators;
- the fallback path for deoptimization and dynamic imports in AOT builds.

The bytecode is NYXO-internal. It is not CPython bytecode and is not a compatibility surface. Its format is versioned with the cache and may change between compiler versions.

### 5.2 Tier 1 — baseline JIT

On function entry counts and loop back-edges, hot functions are compiled with Cranelift. Tier 1:

- uses generic runtime helpers for dynamic operations;
- specializes only with cheap exact-type guards where the MIR already provides them;
- compiles quickly (target: single-digit milliseconds for typical functions on desktop hardware, measured and tracked);
- emits stack maps and deopt states sufficient for GC, exceptions, and safety;
- never runs ahead of source-level semantics for tracing/reflection: enabling tracing deopts affected code.

Tier 1 is the workhorse for dynamic Python code. It should beat Tier 0 substantially without requiring whole-program type knowledge.

### 5.3 Tier 2 — optimizing JIT and AOT

Tier 2 uses LLVM with profile feedback and static analysis:

- aggressive inlining, devirtualization, scalar replacement, escape analysis;
- int/float unboxing with overflow and type guards;
- bounds-check elimination for exact lists under length guards;
- loop-invariant code motion, unrolling, strength reduction;
- reference-count elision and allocation sinking under ownership proofs;
- exception-path outlining and block layout;
- SIMD/auto-vectorization only where the transformation is bit-exact for Python floats (elementwise operations) or applies to integer/bitwise loops; reductions that reassociate floats are forbidden unless an explicit numeric API requests them.

Tier 2 never assumes annotations. It uses proven types, guarded runtime feedback, and exact-type checks. It is selected per function; a function that cannot be profitably optimized stays at Tier 1.

### 5.4 AOT builds

`nyxo build` produces a self-contained executable:

1. All statically reachable modules are compiled with Tier 2 where legal, with Tier 1/Tier 0 fallbacks embedded.
2. Dynamically imported modules are interpreted by the embedded Tier 0 engine unless `--aot=strict` is requested; strict mode rejects unresolvable dynamic imports at build time.
3. The runtime, standard library subset, and native modules are linked into the artifact.
4. No compiler or LLVM is required at runtime.
5. Debug information and Python source locations are embedded or referenced according to `--debuginfo`.

AOT is an optimization mode, not a semantic mode. The same program compiled AOT and run under the JIT must produce identical observable behavior. PGO is optional; when used, the profile hash is recorded in the build metadata, and a profile-free build remains the default for reproducibility.

### 5.5 Tiering policy

| Event | Action |
|---|---|
| Function called | increment counter; Tier 0 until threshold |
| Call/back-edge threshold reached | enqueue Tier 1 compile on a background compiler thread |
| Tier 1 hot and profile available | enqueue Tier 2 compile (budgeted) |
| Guard fails | deopt to generic entry at the current safepoint; increment failure counter |
| Deopt rate too high | disable that specialization for the function/process; report under `--report=optimizations` |
| Code invalidated | mark stale; new calls enter the generic entry; running activations finish or deopt at safepoints |
| Tracing enabled | deopt affected code and disable speculative compilation until disabled |

Thresholds are adaptive and configurable (`NYXO_JIT_THRESHOLD`, `--jit=off`, `--jit=baseline`, `--jit=auto`). The default must favor startup: small scripts should finish before JIT compilation becomes worthwhile.

### 5.6 On-stack replacement (OSR)

Phase 4 implements OSR for long-running loops: at a loop back-edge, a hot loop is compiled with its current induction variables and live values as entry state, and the running activation transfers into the compiled loop. OSR requires:

- a complete deopt state at the loop entry;
- no duplicated side effects or refcount imbalances during transfer;
- correct exception-handler mapping;
- a fallback to the interpreter on any guard failure.

Until OSR lands, tier-up happens at function entry. This is a known limitation and is measured (a long-running top-level loop may not optimize); the roadmap tracks it.

## 6. Optimization passes

Passes are grouped; each has preconditions and tests. The order below is indicative; the pipeline is stabilized with an optimization-remarks system before aggressive passes are enabled by default.

### 6.1 HIR/TIR passes

1. constant folding for safe built-ins and literal operations;
2. dead code and unreachable-handler elimination;
3. union narrowing and guard simplification;
4. function inlining (small, effect-compatible, call-site guarded);
5. devirtualization with class-version guards;
6. scalar replacement of aggregates proven non-escaping;
7. loop canonicalization, unswitching, invariant motion, strength reduction;
8. bounds-check and overflow-check elimination under proven guards;
9. string/bytes operation fusion where allocation is proven unobservable;
10. exception-edge outlining and cold-path splitting.

### 6.2 MIR passes

1. reference-count acquisition/release placement and elision;
2. allocation sinking and stack promotion;
3. destructor/finalizer scheduling that respects observable ordering;
4. safepoint minimization while retaining stack-map precision;
5. block layout and calling-convention lowering.

### 6.3 Optimization barriers

Optimization MUST be disabled or guarded when the program can observe the difference:

| Observation | Effect |
|---|---|
| `sys.settrace`/`sys.setprofile` active | deopt affected code; no inlining across traced frames that changes events |
| `gc` introspection/finalizers/weakrefs | no allocation elision that changes finalization or weakref clearing |
| `id()`/`sys.getrefcount` | no object merging, stack allocation, or refcount removal that changes observable identity/count |
| class/method mutation | invalidate devirtualization and attribute-shape assumptions |
| `globals()`/`exec`/`eval` | invalidate global-constant and call-target assumptions |
| signal handlers / threads | no reordering that changes synchronization-visible effects |
| debug builds | preserve enough state for breakpoints and stack traces |

## 7. Type feedback and PGO

Profiles record:

- call/back-edge counts;
- exact observed types and shapes at operations;
- branch outcomes;
- call targets;
- container sizes (bucketed);
- deopt reasons.

Profile data is versioned, keyed by source hash and function identity, and stored under `.nyxo/profiles/`. It never changes results. Invalid or mismatched profiles are ignored with a warning. `--pgo` enables profile use for AOT; `--pgo=generate` writes a profile during a training run. PGO builds record the profile hash in artifact metadata.

Feedback is not a license to skip guards: a type observed 99.9% of the time can still change on the next call. Tier 2 specializes with checks at entry and at mutation boundaries, and deoptimizes when they fail.

## 8. Calling convention and deoptimization

Compiled functions expose:

- a **generic entry** accepting `Value` arguments and a hidden execution context;
- one or more **specialized entries** with unboxed arguments and a guard prelude;
- a **deopt table** mapping native PCs to source positions, live interpreter values, frame state, and handler targets.

Ownership: arguments are borrowed unless the signature says otherwise; the return value is owned; the callee must restore refcount balance on every exit, including exceptions and deopts. The verifier enforces this. Native calls use handles/rooted values; a raw object pointer stored across a safepoint without a root is a bug.

Deopt reconstructs the interpreter frame at the safepoint. It MUST be idempotent with respect to side effects: any operation whose effects have already occurred is recorded in the frame state; no operation is repeated. A guard that cannot prove this is placed before, not after, the side effect.

## 9. Diagnostics, debug info, and observability

- **Compile diagnostics** carry stable codes, primary/secondary spans, notes, and fix-its. Machine-readable JSON is stable for tooling.
- **Optimization remarks** (`--report=optimizations`) list inlining, specialization, deopt decisions, and failed requests from `@speed`, with source locations and reasons.
- **Debug info:** DWARF (Linux/macOS) and PDB (Windows) map native PCs to NYXO source lines; Python frames/locals are materialized on demand for debuggers.
- **Crash reports** include build ID, target triple, source hashes, native stack, and current Python frame when safe. They redact environment secrets and file contents.
- **Tracing/profiling:** `sys.settrace`, `cProfile`-style sampling, and native perf integration are separate facilities. Sampling must not claim Python-line attribution better than the debug info supports.

## 10. Incremental, parallel, and reproducible builds

### 10.1 Incremental compilation

- The module graph is content-hashed. Unchanged modules reuse cached artifacts.
- Cache keys include compiler version, target triple, dialect, optimization level, feature flags, and relevant environment inputs.
- Compilation may run modules in parallel (Rayon), but output ordering, symbol allocation, and diagnostics are deterministic.
- Cache corruption is detected by checksums and falls back to recompilation.

### 10.2 Reproducibility

A release build is reproducible when, given the same source, lockfile, pinned toolchain, target, and flags, it produces byte-identical artifacts. Requirements:

- no timestamps, random seeds, host paths, usernames, or process IDs in outputs;
- stable symbol mangling and section ordering;
- sorted metadata and deterministic hash iteration;
- recorded build ID derived from content;
- optional PGO profiles are hashed and declared;
- dependency and LLVM/Cranelift versions are pinned;
- `nyxo build --reproducible` rejects inputs that cannot be reproduced.

CI builds twice in separate directories/machines and compares hashes. Debug info paths are remapped.

## 11. JIT and runtime security

- JIT memory is W^X: writable during emission, executable after sealing, never both.
- Code caches are per-process, guarded by a random key where the platform supports it.
- Generated code is verified from MIR; no source text is executed during compilation.
- The compiler does not import user modules, run decorators, or execute default arguments at build time.
- Sandbox mode isolates compilation and execution, restricts filesystem/network/process access, and disables native FFI.
- A JIT bug is a security bug. Fuzzing, differential interpretation/JIT testing, and sanitizer runs are mandatory before enabling a new optimization tier by default.

## 12. Phase 3 and Phase 4 acceptance criteria

**Phase 3 — native compilation:**

1. `nyxo build hello.nyx` produces a self-contained executable on Windows, Linux, and macOS that prints the same output as `nyxo run`.
2. A configurable numeric benchmark runs at a measured multiple of Tier 0; the number is recorded, not assumed.
3. Debug info maps a deliberate crash/breakpoint to the correct NYXO source line on each platform.
4. AOT executables require no compiler, Python installation, or LLVM at runtime.
5. Interpreter and AOT outputs match on the Phase 2/3 differential suite.
6. Builds are reproducible in the CI double-build test (or the exception is documented).

**Phase 4 — types and optimizer:**

1. Guard/deopt tests under monkeypatching, class mutation, container mutation, and globals rebinding pass with no observable difference.
2. Optimized vs unoptimized differential suite: zero semantic differences, including exception paths and finalization.
3. OSR works for long-running loops, or the limitation is explicitly measured and documented; either way, no silent incorrectness.
4. Three canonical kernels show statistically significant speedups over Tier 0 and Tier 1, with a published benchmark manifest.
5. PGO builds reproduce and produce identical results to non-PGO builds.
6. `@speed` remarks show which requested optimizations were applied or rejected and why.
7. No unchecked `unsafe` expansion at the JIT boundary; stack maps verified at every safepoint.

## 13. Deliberate non-goals

- CPython bytecode compatibility or `.pyc` import/export.
- A second language semantics for "native mode."
- Whole-program static typing as a requirement for running code.
- A JIT that ignores tracing/debugging or makes debuggers unreliable.
- Cross-compilation in v1.0 (host-native builds first; cross-compilation is a packaging project). This does not remove the Windows/Linux/macOS requirement: each target is built on its own CI runner.

