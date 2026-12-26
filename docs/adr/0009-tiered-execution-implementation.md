# ADR-0009: Tiered execution implementation for the 0.1.0 performance program

- **Status:** Accepted (implementation record; supersedes ADR-0003's backend and tier naming for 0.1.0).
- **Date:** 2026-12-27
- **Deciders:** NYXO 0.1.0 performance program
- **Supersedes:** [ADR-0003](0003-tiered-execution.md) (backend choice and tier numbering only; the tiered-execution principle and the mandatory generic fallback remain in force).
- **Amends:** ADR-0001's assumption that LLVM/Cranelift bindings are linked in the initial runtime.

## Context

ADR-0003 selected four execution paths over one semantic pipeline: a register
bytecode Tier 0, a Cranelift baseline JIT Tier 1, an LLVM optimizing JIT Tier 2
and an LLVM AOT compiler. It was an **accepted-for-planning** decision written
before any compiler code or measurements existed. The Cranelift spike brief
(`docs/resolution/cranelift-spike-decision-brief.md`) also recorded that no
Cranelift/LLVM toolchain or binding was present in the build environment.

The 0.1.0 performance work started from the opposite end: a working,
dependency-light tree-walking interpreter in `crates/nyx_runtime/src/interp.rs`,
a Python-compatible parser, `num-bigint`/`num-traits` as the only external
crates, and an offline build (`cargo test --offline`, `cargo build --release
--offline`). The machine has clang 23.1.7 (llvm-mingw) and rustc 1.101.0, but
no vendored Cranelift or LLVM Rust crates and no LLVM SDK link step for the
runtime binary. A backend had to:

1. keep the offline workspace build and the single self-contained `nyxo.exe`;
2. preserve the interpreter as the exact semantic fallback;
3. deliver measurable wins on the 18-suite benchmark (not a prototype that is
   never selected);
4. be honest about its optimization scope, measured against C++/Rust and
   CPython rather than against a target number.

The measured bottlenecks (see `docs/performance/ARCHITECTURE_AUDIT.md`) were
not only arithmetic code generation: AST dispatch, name lookup, call-frame
allocation, class/MRO lookup, container internals and quadratic sort each
dominated different suites. A heavy optimizing compiler backend would not by
itself have fixed those.

## Decision

Implement tiered execution for 0.1.0 with the following concrete mapping. The
tier numbers differ from ADR-0003's planning names; the names below are what
the CLI, tests and reports use.

| Tier | ADR-0003 planning name | 0.1.0 implementation |
|---|---|---|
| Tier 0 | Register bytecode interpreter | Original tree-walking interpreter (`interp.rs`), kept as the semantic reference and selectable fallback (`--tier 0`). It is not a register bytecode machine. |
| Tier 1 | Cranelift baseline JIT | Stack bytecode compiler, verifier and VM (`vm.rs`), with flat slot frames for simple functions, env-mode chunks for complex functions/modules, and guarded slot promotion for pure top-level loops. Default on. |
| Tier 2 | LLVM optimizing JIT | In-place integer specialization feedback (`BinaryInt`/`CompareInt`) on top of Tier 1 (`vm.rs`). |
| Tier 3 | (covered by Tier 2 in ADR-0003) | Hand-written x86-64 native JIT emitter (`jit.rs`) for hot pure-integer functions, entered lazily and deoptimising to the Tier 1 VM on guard failure. |
| AOT | LLVM AOT compilation | `nyxo build --aot` transpiles a documented scalar subset to C and invokes a host C compiler (`NYXO_CC` or `clang`/`gcc`/`cc`); unsupported constructs get `error[NYX0001]` diagnostics. |

The implementation intentionally does **not** claim the planned Cranelift and
LLVM JIT tiers. Specifically:

- **Bytecode VM and verifier (Tier 1).** `vm.rs` compiles the AST into a stack
  bytecode with a pre-execution verifier (abstract stack/iterator-depth
  merges, bounds checking, mode checks). It falls back to the tree-walker for
  generators/`async` and for constructs not lowered by a chunk. Out-of-subset
  statements inside env-mode chunks are executed by the interpreter via
  `ExecStmt`/`EvalExpr`, preserving semantics. Pure top-level loops compiled by
  the module compiler get a guarded copy whose variables live in slots; the
  guard requires a `Value::Range` iterable and scalar-primitive variables,
  flushes slots on every exit, and falls back to an env-mode copy reusing the
  already-evaluated iterable. This loop promotion is active whenever the VM is
  enabled (tiers 1–3); it is not gated on Tier 2.
- **Specialisation (Tier 2).** Per-instruction feedback (`SPEC_ENABLED`, set by
  `set_tier(2)` and above) patches generic arithmetic/comparison instructions
  to integer-specialised forms after `SPEC_THRESHOLD = 8` consecutive
  machine-int observations and deoptimises on guard failure or overflow. It is
  the only behaviour Tier 2 adds over Tier 1.
- **Native JIT (Tier 3).** `jit.rs` is a small x86-64 assembler (Microsoft x64
  ABI on Windows, `VirtualAlloc` RWX pages, `FlushInstructionCache`) for
  functions in a pure-integer subset: integer parameters/locals, `+ - * // %`,
  unary `+ - not`, comparisons, `if` expressions, `if`/`else`, assignments and
  augmented assignments, `return`, and direct self-recursion. It triggers at
  `JIT_THRESHOLD = 64` calls, checks overflow/division-by-zero/recursion depth
  on the native path, and returns a bailout status that reruns the call on the
  Tier 1 VM; after `MAX_BAILOUTS = 16` it marks the function dead. It never
  allocates Python objects and therefore requires no GC stack maps for this
  subset. Functions outside the subset stay on Tier 1/0.
- **AOT.** `aot.rs` emits standalone C with a compact embedded runtime for the
  scalar subset (ints/floats/bools/strings/None, module functions with
  recursion, `if`/`elif`/`else`, `while`, `for i in range(...)`,
  `break`/`continue`, `return`, assignment/augmented assignment, `print` and
  user calls; `import time` only), compiles with
  `-O3 -march=native -std=gnu11 -static`, and rejects everything else with a
  line-numbered `NYX0001` diagnostic. It is a narrow numeric-subset AOT
  compiler, not a whole-language static compiler. The full interpreter is not
  embedded in AOT output.

Tier 0 remains the semantic reference; all tiers are tested for the same
results, stdout and error class/message by
`crates/nyx_runtime/tests/tiers.rs`. `nyx_runtime::set_tier(0..=3)` and
`nyxo run --tier N` / `--no-jit` select the ceiling.

## Alternatives considered

| Alternative | Why not chosen for 0.1.0 |
|---|---|
| **Cranelift baseline JIT (ADR-0003 Tier 1)** | No Cranelift crates/toolchain are vendored in this offline workspace; adding them would change the dependency/build footprint and cannot be verified with `--offline`. It would also require object/GC integration beyond the measured hot subset. Not rejected forever: see revisit criteria. |
| **LLVM optimizing JIT (ADR-0003 Tier 2)** | Same offline/dependency issue, plus LLVM compile latency and the larger ABI/stack-map problem. No LLVM Rust bindings or linkable SDK are present in the build. |
| **LLVM AOT (ADR-0003 AOT)** | Unavailable offline for the runtime binary. Delegating the scalar subset to the already-installed C compiler captures the optimization benefit for the subset that can be safely emitted, without linking LLVM into `nyxo.exe`. |
| **Own x86-64 emitter for JIT (chosen)** | Small, auditable, no dependencies; fast compile; covers the hot pure-integer function subset with explicit overflow/bailout guards. Its scope is deliberately narrow and its peak optimization is below a real optimizing compiler. |
| **Transpile JIT to C and dlopen** | Would require a C compiler at run time and dynamic loading, hurt warmup, and complicate guards/deopt. Rejected for JIT; retained only for explicit AOT builds. |
| **Interpreter-only optimization** | The interpreter-only path improved containers/sort substantially but left integer loops and recursive calls far behind CPython; measured checkpoints (`wip-*`) showed the VM/JIT/call changes were needed. |

## Consequences

**Positive**

- The offline workspace still builds with only `num-bigint`/`num-traits`;
  `nyxo.exe` remains self-contained.
- All performance features are real, default-on (except AOT, which is an
  explicit command) and regression-tested; tier 0 proves semantic equivalence.
- Verification, deoptimisation, recursion-limit propagation and overflow
  handling are explicit and covered by `tiers.rs`.
- AOT output is genuinely standalone for the scalar subset and is compiled at
  `-O3 -march=native` by clang; compile time is recorded separately.

**Negative / limits**

- The JIT does not cover heap values, strings, containers, loops, closures,
  generators, exceptions, non-integer arithmetic or non-self calls; those
  suites remain on the VM/interpreter and are tens to hundreds of times slower
  than C++/Rust.
- No GC stack maps or safepoints are needed only because the JIT subset never
  allocates or holds Python objects. Extending the JIT to objects requires a
  real rooting/deopt design (the D5/D6 question in the Cranelift spike brief
  is still open for any future GC-touching JIT).
- AOT rejects most of the language with diagnostics (6 of 18 benchmark suites
  compile). There is no strict/auto AOT mode, no embedded interpreter, and no
  static import linking.
- One hand-written backend is target-specific (x86-64 Windows ABI today); the
  C AOT route is portable through the host C compiler, the JIT is not yet.
- The tier numbering no longer matches ADR-0003's planning names, which could
  confuse readers of older documents; this ADR is the reference for 0.1.0.

## Revisit criteria

Revisit this decision when any of the following becomes true:

1. **Vendored compiler backend available.** If Cranelift or LLVM bindings can
   be built and shipped under the offline/reproducible constraints, supersede
   this ADR with measured comparisons against the current emitter (compile
   time, code quality, binary size, maintenance).
2. **JIT scope expands to GC-managed values.** Adding lists, dicts, strings,
   classes, exceptions or calls to other functions requires stack maps/shadow
   frames, deopt state and GC stress tests; the current no-allocation subset
   argument no longer applies.
3. **AOT coverage is a release requirement beyond the scalar subset.** If
   whole-program/static import AOT is required, the C-transpiler subset should
   be reassessed against LLVM or a richer C backend with a real runtime
   embedding story.
4. **Non-Windows x86-64/Linux/ARM targets.** The hand-written emitter needs
   ABI/target work; Cranelift/LLVM would become more attractive.

The generic fallback (Tier 0 interpreter) must never be removed: it is the
correctness reference and the fallback for every unsupported construct.

## References

- [ADR-0003: tiered execution](0003-tiered-execution.md) (superseded for backend choice and tier naming)
- [ADR-0001: implementation language](0001-implementation-language-rust.md)
- [Cranelift spike decision brief](../resolution/cranelift-spike-decision-brief.md)
- [Architecture audit](../performance/ARCHITECTURE_AUDIT.md)
- [Benchmark audit and methodology](../performance/BENCHMARK_AUDIT.md)
- [Performance report](../../benchmarks/NYXO_PERFORMANCE_REPORT.md)
- `crates/nyx_runtime/src/{vm.rs,jit.rs,aot.rs}` and
  `crates/nyx_runtime/tests/tiers.rs`
