# NYXO

**A Python-compatible language with a native compiler, an integrated runtime, and built-in application and AI tooling.**

> **Status: Phase 0 — language specification and architecture. Implementation has not started.**
>
> This repository currently contains the Phase 0 specification and its documentation validator. There is no compiler, runtime, or working `.nyx` implementation yet. Every performance number in these documents is a target, a measurement plan, or a constraint — not a result.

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

**Phase 0 is complete when this specification passes review.** It defines the language, compatibility contract, type system, runtime model, compiler pipeline, built-in features, AI workflow, CLI, benchmark methodology, and the gates for Phases 1–10. It deliberately contains no compiler code.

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

The dynamic and native execution profiles differ only in how aggressively the compiler specializes. They do not differ in language semantics.

## Key decisions

| Area | Decision | ADR |
|---|---|---|
| Implementation language | Rust for compiler, runtime, CLI, and service layers | [0001](docs/adr/0001-implementation-language-rust.md) |
| Compatibility anchor | CPython 3.13 semantics, with a versioned upgrade process | [0002](docs/adr/0002-python-3-13-semantics-target.md) |
| Execution | Tier 0 interpreter, Tier 1 Cranelift, Tier 2 LLVM JIT/AOT | [0003](docs/adr/0003-tiered-execution.md) |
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

## What Phase 0 does not claim

- No syntax has been parsed and no semantics have been executed by NYXO.
- No performance target has been demonstrated. The targets in the benchmark document are engineering goals with acceptance tests attached.
- The AI engine has not trained a model. Its workflow, safety rules, and integration architecture are specified; implementation begins in Phase 8.
- The built-in web, database, display, and UI specifications define intended semantics. They do not certify FastAPI/Flask, SQLAlchemy, or GUI-toolkit parity.

## Repository status

Only documentation and its validation tooling exist at Phase 0. The lone script under `tools/` checks links, YAML, EBNF, and traceability; it is not a compiler or runtime. The planned Rust workspace and its crate boundaries are described in [05 — Compiler pipeline](docs/spec/05-compiler-pipeline.md). Directories are created when their first real module lands, not to make the tree look complete.

## Next gate

Phase 1 begins only after this specification is reviewed. Its gate is defined in [10 — Roadmap and gates](docs/spec/10-roadmap.md#4-phase-1--lexer-parser-ast-diagnostics): a lexer, parser, AST, and diagnostics that parse the Python 3.13 syntax corpus without crashes, with spans and error recovery, plus passing grammar tests for every NYXO extension.

## License

Unresolved. The recommended position and the obligations created by using CPython's grammar and test corpus as references are recorded in [ADR-0008](docs/adr/0008-upstream-reuse-and-licensing.md). No license file is added until the project owner approves one.

