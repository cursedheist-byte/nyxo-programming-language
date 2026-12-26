# NYXO

**A Python-compatible language with a native compiler, an integrated runtime, and built-in application and AI tooling.**

> **Status: 0.1.0 tiered runtime.** A Rust front end (lexer, parser, diagnostics) and runtime live under `crates/`. The original tree-walking interpreter is retained as **Tier 0** (reference/fallback); the default build adds a verified bytecode VM and integer specialization (Tiers 1-2), a native x86-64 JIT for hot pure-integer functions (Tier 3), and a scalar-subset AOT compiler (`nyxo build --aot`). `nyxo run examples/hello.nyx` prints `Hello, World!` and the test corpus passes. Performance is measured against CPython, optimized C++ and Rust in [`benchmarks/NYXO_PERFORMANCE_REPORT.md`](benchmarks/NYXO_PERFORMANCE_REPORT.md); planned features (full Cranelift/LLVM tiers, package manager, LSP/DAP, AI engine, Python interop) are not implemented, and the licence is still unresolved.

## Getting started

```powershell
cargo build
.\target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\hello.nyx
.\target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\smoke.nyx
.\target\x86_64-pc-windows-gnu\debug\nyxo.exe check examples\hello.nyx
cargo test
```

Building on Windows needs the GNU target with llvm-mingw on `PATH`; see
[docs/dev/environment.md](docs/dev/environment.md). What is implemented, tested and
still missing is tracked in [docs/dev/implementation-log.md](docs/dev/implementation-log.md),
and the diagnostic codes the front end emits are listed in
[docs/dev/diagnostics.md](docs/dev/diagnostics.md).

## Performance (0.1.0)

```powershell
# `cargo build --release --offline`; workspace .cargo/config.toml redirects target-dir to E:/nyxo-target
E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe --version
nyxo run --tier 3 examples\hello.nyx     # default: VM + specialization + native JIT
nyxo run --tier 0 examples\hello.nyx     # original tree-walking interpreter
nyxo run --no-jit examples\hello.nyx     # same as --tier 2
nyxo build --aot examples\hello.nyx -o hello.exe
```

- **Speedup:** 10.44x geometric mean over the frozen original 0.1.0 interpreter
  across 18 suites (18/18 faster, 1.17x–431.21x; 9.42x vs the same-session
  original binary).
- **vs CPython 3.14.7:** faster on 5/18 suites (`fibonacci_recursive` 18.44x,
  `loops_nested` 1.54x, `integer_arithmetic` 1.34x, `branch_heavy` 1.21x,
  `sorting` 1.04x); 1.45x slower geometric mean overall.
- **vs optimized C++/Rust:** slower on all 18 suites; the AOT-compiled
  `loops_nested` is 1.20x C++ time, the closest result. No C++ win is claimed.
- **Native paths:** the Tier 3 JIT covers hot pure-integer functions (no loops,
  floats, containers, classes or general calls); AOT covers a scalar subset
  (6/18 benchmark suites) and rejects everything else with `error[NYX0001]`.
- **Docs:** [`benchmarks/NYXO_PERFORMANCE_REPORT.md`](benchmarks/NYXO_PERFORMANCE_REPORT.md),
  [`docs/performance/ARCHITECTURE_AUDIT.md`](docs/performance/ARCHITECTURE_AUDIT.md),
  [`docs/performance/BENCHMARK_AUDIT.md`](docs/performance/BENCHMARK_AUDIT.md),
  [`docs/performance/OPTIMIZATION_LOG.md`](docs/performance/OPTIMIZATION_LOG.md),
  [`docs/adr/0009-tiered-execution-implementation.md`](docs/adr/0009-tiered-execution-implementation.md),
  [`benchmarks/README.md`](benchmarks/README.md),
  [`docs/spec/08-cli-and-tooling.md`](docs/spec/08-cli-and-tooling.md).

## The contract in one paragraph

NYXO accepts **CPython 3.13 language semantics** as its compatibility anchor. A valid Python program using supported L1/L2 features, compiled in the `python` dialect (`.py`), must produce the same observable behavior. The `nyxo` dialect (`.nyx`) adds statement grammar only where CPython would already raise a `SyntaxError`; directive names such as `@web` use Python's ordinary decorator resolution and are shadowed by user bindings. Valid Python remains parseable as NYXO. Native performance comes from a tiered compiler — interpreter, baseline JIT, optimizing JIT/AOT — using type inference, runtime feedback, guards, and deoptimization. It never comes from silently changing Python behavior. Integrated features (`@display`, `@web`, `@database`, AI training, and the rest) are opt-in, specified extensions with explicit failure modes, not hidden rewrites of Python.

## Design principles

1. **Semantics before speed.** Optimizations are valid only when they preserve the Python behavior the program can observe. When proof is impossible, NYXO inserts guards or stays generic.
2. **Python is the compatibility baseline, not a suggestion.** Syntax is taken from CPython, not approximated. Divergences are bugs unless documented, justified, and tested.
3. **Extensions extend, never reinterpret.** New statement grammar is accepted only where Python fails to parse. Decorator directives such as `@web` reuse Python's ordinary decorator resolution; user bindings shadow them.
4. **Fast when proven, generic when not.** Every function has a correct generic path. Specialization is an optimization with a deoptimization route, never a separate meaning.
5. **Integrated does not mean entangled.** Web, database, display, UI, GPU, and AI are layered on a small core through explicit interfaces. A program that uses none of them pays only for the core runtime.
6. **Automatic must be inspectable.** The AI engine and optimizer report what they chose, why, and what they could not do. No hidden downloads, migrations, or destructive overwrites.
7. **Claims require measurements.** Benchmarks are reproducible, machine-described, and published in full. No universal 'faster than C++' claim is permitted.

## Status and scope

**The Phase 0 package defined the language, compatibility contract, type system, runtime model, compiler pipeline, built-in features, AI workflow, CLI, benchmark methodology, and the gates for Phases 1–10.** It contained no compiler code; the bootstrap implementation that followed it is described in [docs/dev/implementation-log.md](docs/dev/implementation-log.md), which separates what is designed from what is implemented, tested and verified.

What NYXO is not, at this stage or in v1.0:

- Not a fork of CPython and not a Python wrapper. The compiler, runtime, and standard library are NYXO-owned.
- Not bytecode- or C-ABI-compatible with CPython in v1.0. Pure-Python compatibility is the first target; C extensions are a later compatibility lane.
- Not a promise that every PyPI package works on day one.
- Not free-threaded Python semantics. The default execution model preserves GIL-observable behavior; true parallelism is opt-in through `@parallel` and `parallel` APIs.
- Not an 'automatic good model' button. The AI engine automates configuration, validation, and reporting; it cannot manufacture signal from data that does not contain it.

## Specification map

| Document | Contents |
|---|---|
| [00 — Overview](docs/spec/00-overview.md) | Goals, non-goals, compatibility levels, dialects, execution profiles, quality bars, glossary |
| [01 — Lexical and grammar](docs/spec/01-lexical-and-grammar.md) | Source handling, full Python 3.13 coverage, NYXO grammar extensions and their conflict analysis |
| [02 — Python compatibility](docs/spec/02-python-compatibility.md) | The compatibility contract, divergence policy, differential testing, C-extension strategy |
| [03 — Type system](docs/spec/03-type-system.md) | Gradual typing, flow-sensitive inference, representation types, guards, effects |
| [04 — Runtime and memory](docs/spec/04-runtime-and-memory.md) | Object model, value representation, reference counting plus cycle collection, exceptions, generators, async, modules, threads |
| [05 — Compiler pipeline](docs/spec/05-compiler-pipeline.md) | AST → HIR → TIR → MIR, interpreter, JIT tiers, AOT, optimizer passes, diagnostics, reproducibility |
| [06 — Built-in features](docs/spec/06-builtins.md) | Exact semantics for `@display`, `@web`, `@database`, `@async`, `@parallel`, `@ui`, `@gpu`, `@test`, `@speed` |
| [07 — AI engine](docs/spec/07-ai-engine.md) | Dataset validation, task inference, planning, training, checkpoints, evaluation, sidecar architecture, guardrails |
| [08 — CLI and tooling](docs/spec/08-cli-and-tooling.md) | Commands, manifest, packages, exit codes, LSP/DAP, install and distribution |
| [09 — Performance and benchmarks](docs/spec/09-performance-and-benchmarks.md) | Benchmark suite, methodology, result schema, anti-cheating rules, claims policy |
| [10 — Roadmap and gates](docs/spec/10-roadmap.md) | Phases 1–10 objectives, deliverables, acceptance criteria, risks, open decisions |
| [Grammar extensions](docs/spec/grammar-extensions.ebnf) | Formal EBNF for the NYXO additions and their integration points |
| [Requirements traceability](docs/spec/requirements-traceability.yaml) | Master-brief requirements mapped to a specification section and a phase gate |
| [Phase 0 report](docs/phases/phase-0-report.md) | Objective, decisions, files, validation performed, limitations, next phase |

Architecture decisions are recorded as [ADRs](docs/adr/). The specification is normative only where it is implemented and tested; the documents mark draft behavior clearly.

## Architecture at a glance

```text
  .py / .nyx source
        |
        v
  lexer + parser (CPython 3.13 grammar + NYXO extensions)
        |
        v
  AST -> resolver -> HIR -> typed TIR -> MIR
        |                    |
        |                    +--> Tier 0 bytecode VM (full semantics, fast startup)
        |                    +--> Tier 1 Cranelift JIT (baseline, low compile latency)
        |                    +--> Tier 2 LLVM JIT / AOT (optimistic, guarded, deoptimizing)
        |
        v
  runtime: objects, refcount + cycle collector, exceptions, frames,
           modules/imports, generators, async, GIL-equivalent execution lock
        |
        +--> standard library (NYXO + native Rust modules)
        +--> @display  @web  @database  @ui  @gpu  @test  @speed
        +--> AI engine (Rust supervisor + pinned PyTorch sidecar)
```

The diagram above is the long-term specification architecture (the Phase 0 design). For the **0.1.0 implementation**, [ADR-0009](docs/adr/0009-tiered-execution-implementation.md) supersedes the planned backend names and tier numbering: Tier 0 is the original tree-walking interpreter (AOT fallback/reference), Tier 1 is the verified stack bytecode VM (with slot frames and guarded top-level loop promotion), Tier 2 adds runtime integer specialization, Tier 3 is a narrow x86-64 JIT for hot pure-integer functions, and AOT is a standalone-C scalar subset compiled by the host C compiler. No Cranelift or LLVM backend is linked. The tiers differ only in how aggressively execution is specialized; they do not differ in language semantics.

## Key decisions

| Area | Decision | ADR |
|---|---|---|
| Implementation language | Rust for compiler, runtime, CLI, and service layers | [0001](docs/adr/0001-implementation-language-rust.md) |
| Compatibility anchor | CPython 3.13 semantics, with a versioned upgrade process | [0002](docs/adr/0002-python-3-13-semantics-target.md) |
| Execution | 0.1.0: Tier 0 tree-walking interpreter, Tier 1 bytecode VM, Tier 2 integer specialization, Tier 3 x86-64 JIT, C-transpiled scalar AOT (planning: Tier 0/1/2 + Cranelift/LLVM per ADR-0003) | [0003](docs/adr/0003-tiered-execution.md), [0009](docs/adr/0009-tiered-execution-implementation.md) |
| Memory | Non-moving objects, reference counting plus cycle collection; 16-byte tagged `Value`; unboxed specialized paths | [0004](docs/adr/0004-memory-model-refcount-cycle-gc.md) |
| Extensions | `.py` is strict Python; `.nyx` adds statement grammar only where Python is invalid, plus directive built-ins that use ordinary decorator resolution | [0005](docs/adr/0005-dialect-model-and-extensions.md) |
| AI backend | Rust supervisor launching a pinned Python/PyTorch sidecar over a versioned local protocol | [0006](docs/adr/0006-ai-engine-python-sidecar.md) |
| Concurrency | GIL-observable semantics by default; `@parallel` is opt-in, checked, and isolated | [0007](docs/adr/0007-concurrency-single-threaded-semantics.md) |
| Upstream reuse | CPython grammar and tests used as references under PSF-2.0 with attribution; license decision pending | [0008](docs/adr/0008-upstream-reuse-and-licensing.md) |

## Compatibility at a glance

| Level | Meaning | v1.0 commitment |
|---|---|---|
| L1 — Core language | Syntax, evaluation order, numeric behavior, object model, exceptions, scoping | Required |
| L2 — Standard library | Documented behavior of shipped modules | Required for the declared module matrix |
| L3 — CPython implementation details | Refcount timing, small-int identity, exact messages, GC internals | Not promised; documented where observable |
| L4 — C ABI / C extensions | Binary compatibility with CPython extension modules | Not in v1.0; research lane |

See [02 — Python compatibility](docs/spec/02-python-compatibility.md) for the divergence list and the testing oracle.

## What the 0.1.0 runtime does not claim

- The tiered paths are partial by design: the Tier 3 JIT covers hot pure-integer functions only (no loops, floats, containers, classes, exceptions or non-self calls); `nyxo build --aot` covers a documented scalar subset (6 of 18 benchmark suites) and rejects everything else with line-numbered `error[NYX0001]` diagnostics. Generators and `async` stay on Tier 0. See `benchmarks/NYXO_PERFORMANCE_REPORT.md` for measured results and limits.
- Performance is measured honestly against CPython 3.14.7, optimized C++ and Rust: NYXO is 10.44x faster (geometric mean) than the original 0.1.0 interpreter, beats CPython on 5 of 18 suites, and is slower than C++ and Rust on all 18. No C++ wins are claimed.
- The planned Cranelift/LLVM tiers, typed MIR pipeline, package manager, LSP/DAP, profiler, and the AI engine (`@display`, `@web`, `@database`, `@ui`, `@gpu`, `@test`, `@speed` directives and PyTorch sidecar) are not implemented.
- Python interop does not exist. `.py` files parse under the `python` dialect, but nothing imports a CPython module or shares a C ABI.
- The licence is unresolved (ADR-0008).

## Repository status

The Rust workspace has three crates: `nyx_frontend` (source model, lexer, parser, diagnostics), `nyx_runtime` (values, built-ins, tree-walking interpreter, `vm.rs` bytecode VM + verifier, `jit.rs` Tier 3 x86-64 JIT, `aot.rs` scalar-subset C backend) and `nyxo_cli` (the `nyxo` binary). A corpus harness under `crates/nyx_runtime/tests` runs every `.nyx` fixture byte-for-byte, and `tests/tiers.rs` checks tiers 0–3 for matching output and errors on 22 inline programs. The 18-suite four-language benchmark and raw results live under `benchmarks/`; findings are in [`benchmarks/NYXO_PERFORMANCE_REPORT.md`](benchmarks/NYXO_PERFORMANCE_REPORT.md). `tools/validate_docs.py` checks links, YAML, EBNF and traceability for the documentation set.

The traceability tables in the specification still describe the design baseline rather than every 0.1.0 implementation detail.

## Next milestone

Extend native coverage and close the remaining gaps: a general optimizing JIT (Cranelift/LLVM or an expanded emitter with GC safepoints and loop support), wider AOT coverage, faster BigInt/containers/objects/strings (the suites still behind CPython and native code), and the remaining L1/CLI specification items. The JIT/AOT engineering record and revisit criteria are in [ADR-0009](docs/adr/0009-tiered-execution-implementation.md).

## License

Unresolved. The recommended position and the obligations created by using CPython's grammar and test corpus as references are recorded in [ADR-0008](docs/adr/0008-upstream-reuse-and-licensing.md). No license file is added until the project owner approves one.

