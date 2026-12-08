# 00 — Overview: product, contract, and vocabulary

> **Status:** Phase 0 draft (normative direction). No implementation yet.
> **Normative keywords:** MUST, MUST NOT, SHOULD, SHOULD NOT, MAY are used as defined in RFC 2119.

## 1. Purpose

NYXO is a programming language and toolchain with four deliverables:

1. **A Python-compatible language front end.** The source language is CPython 3.13. NYXO adds statement grammar only where Python syntax is invalid; decorator directives such as `@web` use ordinary name resolution and can be shadowed.
2. **A native compiler and runtime.** A tiered execution engine compiles hot and statically provable code to machine code while preserving Python semantics.
3. **An integrated application standard library.** Display windows, HTTP services, databases, UI, GPU compute, testing, and optimization requests are first-class, specified features.
4. **An AI development engine.** Dataset validation, task inference, model planning, training, evaluation, and reporting behind a small, inspectable surface.

The project exists to make a specific trade viable: **Python's learning curve and dynamic semantics, with a credible path to native performance and integrated production features, without lying about either compatibility or speed.**

## 2. Product goals

| ID | Goal | How it is judged |
|---|---|---|
| G1 | Run valid Python 3.13 correctly | Differential test suite against CPython on the declared compatibility corpus; zero silent divergences |
| G2 | Compile provable code to native machine code | AOT executables on Windows, Linux, macOS; benchmark report with per-workload ratios |
| G3 | Preserve semantics under optimization | Optimized and unoptimized builds produce identical observable results on the full conformance corpus |
| G4 | Make ordinary web, database, display, and UI tasks possible without external frameworks | End-to-end examples, load tests, SQL conformance tests, accessibility checks |
| G5 | Make small-model training practical without ML infrastructure knowledge | Dataset validation, reproducible runs, resumable checkpoints, evaluation reports, explicit limitations |
| G6 | Be beginner-friendly without being toy-like | Clear diagnostics, one-command workflows, inspectable generated artifacts, escape hatches |
| G7 | Be reproducible and auditable | Pinned toolchains, hashed inputs, deterministic build option, published benchmark manifests |
| G8 | Be a sustainable independent implementation | Modular crates, no CPython runtime dependency, stable internal interfaces, documented ADRs |

## 3. Non-goals

These are exclusions, not deferrals disguised as decisions:

- **N1 — CPython source fork.** NYXO does not embed or patch CPython to claim compatibility.
- **N2 — Universal C-extension compatibility in v1.0.** Binary extension modules require the CPython C-API/ABI. A bridge is a later research lane; pure-Python packages come first.
- **N3 — Bytecode compatibility.** NYXO does not read or emit CPython `.pyc` files in v1.0. Tooling may expose its own stable IR, but CPython bytecode is not a goal.
- **N4 — Free-threaded semantics in v1.0.** Running Python-visible code in parallel remains opt-in and checked. Removing the GIL is not a prerequisite for native speed on single-threaded and native-parallel workloads.
- **N5 — A separate dialect that 'fixes' Python.** NYXO does not silently change integer division, truthiness, scoping, mutation, or error behavior. Convenience features live behind explicit directives.
- **N6 — Full ML research automation.** The AI engine does not invent labels, evaluate without held-out data, guarantee accuracy, or choose architectures without reporting uncertainty.
- **N7 — All of PyPI at launch.** Package compatibility is a measured rollout, not a claim.

## 4. The compatibility contract

### 4.1 Anchor version

CPython **3.13.x** is the semantic anchor. The exact patch level used by the conformance suite is pinned in the test harness and recorded in every compatibility report. Grammar and language behavior follow the CPython 3.13 reference; standard-library behavior follows the 3.13 documentation for the modules NYXO ships.

The anchor is a versioned contract, not a permanent choice. Upgrading the anchor (for example to 3.14 with PEP 649 deferred annotations) requires:

1. a new compatibility report covering the delta,
2. an ADR recording removed or changed behavior,
3. a deprecation window for NYXO-only code affected by the change, and
4. a minor-version release, never a patch release.

### 4.2 Four levels of compatibility

| Level | Scope | Contract | Verification |
|---|---|---|---|
| **L1 Core** | Lexing, parsing, scoping, evaluation order, numeric semantics, object model, exceptions, generators, async, imports | MUST match CPython for programs that stay within documented Python behavior | Differential execution against CPython, language test corpus |
| **L2 Standard library** | The modules listed in the shipped compatibility matrix | MUST match documented behavior for the supported subset; unsupported options fail loudly | Per-module conformance suites, CPython-derived tests where licensing permits |
| **L3 Implementation detail** | Refcount timing, object addresses, small-int interning, GC thresholds, exact diagnostic text | NOT guaranteed; behavior may differ; known differences are documented | Explicit non-normative tests only |
| **L4 C ABI** | CPython extension modules and `ctypes`-visible CPython internals | NOT supported in v1.0 | Out of scope; research lane |

### 4.3 The Python superset invariant

> **Invariant P1.** Let *P* be a program that CPython 3.13 accepts and runs successfully using only L1/L2 features and modules available in both implementations. Compiling *P* with NYXO in `python` dialect must produce the same observable behavior: standard output and error, exit status, exception types and arguments, file and network effects, and values returned to the host.

> **Invariant P2.** Every program accepted by CPython 3.13 must parse in NYXO's `nyxo` dialect and retain the same behavior, except where the program depends on names supplied by NYXO (which CPython would treat as undefined) or performs dynamic namespace mutation that defeats static resolution. NYXO grammar additions MUST NOT occupy syntax that CPython accepts; directive built-ins participate in ordinary name resolution and are shadowed by user bindings.

P2 is a source-level guarantee, not a promise that Python programs using `@speed` as a user-defined decorator get NYXO's optimization. Directive behavior requires the NYXO built-in object; user bindings shadow it like any Python name.

### 4.4 Divergence policy

A divergence is one of:

- **D1 — Compatibility bug.** Fix it. Release blockers until waived.
- **D2 — Documented deviation.** Allowed only when CPython behavior is explicitly implementation-defined, unsafe, or impossible to reproduce without unacceptable cost. Requires an ADR, an entry in the compatibility document, a conformance waiver with an owner and expiry, and a release-note entry.
- **D3 — Undefined/implementation-specific behavior.** Neither implementation promises it; tests must not assert it. Examples: object identity of equal integers, refcount values, GC timing.

No performance excuse may justify D2. No undocumented D2 may ship.

### 4.5 Dialects

| Dialect | Extension | Syntax | Use |
|---|---|---|---|
| `python` | `.py` | Exactly CPython 3.13; NYXO extensions are syntax errors | Compiling existing code, compatibility testing, conservative adoption |
| `nyxo` | `.nyx` | CPython 3.13 plus the extensions in document 01 | New NYXO code and opt-in source-level features |

Dependencies do not change a module's dialect. A `.nyx` module may import a `.py` module and vice versa. NYXO-only syntax never leaks into `.py`. Extension-triggered side effects (such as auto-starting a web server) are enabled only when the entry module is `.nyx` or when a CLI command requests them.

### 4.6 Execution profiles versus semantics

| Profile | Selection | Specialization | Semantics |
|---|---|---|---|
| Dynamic | Default for `python` dialect and `--profile=dynamic` | Runtime feedback, guarded JIT, no mandatory annotations | Full Python dynamic behavior |
| Native | Default for `nyxo` dialect builds and `--profile=native` | AOT/JIT where types and lifetimes are proven or guarded; generic fallback stubs | Full Python dynamic behavior |

A program's results MUST NOT depend on the profile. An optimization may change *how fast* and *how much memory* a program uses within documented bounds; it may not change *what* the program computes, which exceptions it raises, when finalizers run beyond documented tolerance, or the order of observable I/O.

## 5. Quality bars

These are release gates, not aspirations:

1. **Correctness:** 100% of the mandatory conformance corpus passes; every failure is a tracked waiver.
2. **Compatibility:** L1/L2 behavior matches on the declared matrix; L3 differences are documented.
3. **Optimization safety:** optimized and unoptimized builds agree on the corpus, including exception traces and finalization-sensitive tests.
4. **Security:** web defaults are local-only, database APIs are parameterized by default, AI datasets and model files are treated as untrusted input, and no feature silently downloads or deletes.
5. **Diagnostics:** every compile error has a stable code, a source span, and an actionable message. Internal panics are bugs.
6. **Reproducibility:** a release build can be reproduced from source, pinned toolchain, and a manifest; benchmarks record their environment.
7. **Accessibility:** display and UI output has a non-graphical fallback; generated web docs are keyboard-navigable; errors are readable without color.

## 6. Planned components

NYXO is one toolchain with layered components. The compiler and runtime are Rust; the standard library mixes NYXO source and native Rust modules; the AI backend is a supervised Python sidecar in Phase 8.

| Component | Responsibility | Introduced |
|---|---|---|
| `nyxo-syntax` | Source map, lexer, parser, AST, spans, diagnostics | Phase 1 |
| `nyxo-resolve` / `nyxo-hir` | Scopes, names, desugaring, semantic checks | Phase 1–2 |
| `nyxo-types` | Inference, representation types, guards, effects | Phase 4 |
| `nyxo-ir` / `nyxo-opt` | TIR/MIR, optimization passes | Phase 4 |
| `nyxo-vm` | Tier 0 bytecode interpreter | Phase 2 |
| `nyxo-jit` | Tiering, profiles, Cranelift/LLVM JIT | Phase 3–4 |
| `nyxo-runtime` | Objects, GC, exceptions, frames, modules, threads | Phase 2–5 |
| `nyxo-stdlib` | Core and integrated standard library | Phase 5–7 |
| `nyxo-web`, `nyxo-db`, `nyxo-display`, `nyxo-ui`, `nyxo-gpu` | Integrated runtime services | Phase 7+ |
| `nyxo-ai` | Supervisor, planner, sidecar protocol | Phase 8 |
| `nyxo-cli`, `nyxo-lsp`, `nyxo-dap` | Developer tooling | Phase 1, 9 |

Crate boundaries are plans, not promises of immutability. Public API surfaces require an ADR before stabilization.

## 7. Glossary

| Term | Meaning |
|---|---|
| **Anchor** | The CPython version whose observable behavior defines compatibility |
| **Dialect** | `python` (strict) or `nyxo` (superset) parsing/behavior mode |
| **Directive** | A built-in decorator or marker with specified extended semantics (`@web`, `@display`, ...) |
| **Capability** | A runtime permission for a class of effects (filesystem, network, GPU, AI training) |
| **Capability call** | A call prefixed with `call`, making the capability request explicit and auditable |
| **Profile** | Dynamic or native optimization strategy; does not change semantics |
| **Tier 0/1/2** | Interpreter, baseline JIT, optimizing JIT/AOT |
| **Guard** | A runtime check that validates a specialization assumption; failure triggers deoptimization |
| **Deopt** | Reconstruction of generic execution state from optimized code without repeating side effects |
| **HIR/TIR/MIR** | Resolved high-level IR, typed SSA IR, and memory-explicit mid-level IR |
| **Observable behavior** | Output, exit status, exception type/args, I/O effects, and host-visible results |
| **Model plan** | An inspectable, validated description of a proposed AI training run; no model is allocated until training starts |
| **Training run** | One execution of a model plan with an immutable configuration hash and artifact directory |
| **Compatibility waiver** | A versioned, owned, expiring exception to a conformance requirement |

## 8. Open decisions

These require owner or community input; the specification states the working assumption where implementation cannot wait:

1. **Project license.** Recommended: Apache-2.0 with a PSF attribution notice for referenced CPython grammar/tests. Pending approval.
2. **Package registry governance.** Namespacing, signing, revocation, and whether a central registry exists in Phase 9.
3. **Python version upgrade cadence.** Working assumption: evaluate each October release, upgrade the anchor on a two-release cadence, with a compatibility report.
4. **C-extension bridge.** Research options: embedded CPython compatibility worker, ABI shim, or targeted native ports. No commitment in v1.0.
5. **Telemetry.** Working assumption: absent from the compiler; AI-training reports stay local; any future telemetry is opt-in, documented, and off in CI.
6. **`@ui` scope.** Working assumption: desktop widgets only in the first release; no mobile or web target until the desktop layer is stable.
7. **Registry/cloud training.** Out of scope for v1.0; the architecture leaves a provider interface, but no hosted service is specified.

