# 10 — Roadmap, phase gates, and release criteria

> **Status:** Phase 0 plan. Phases are sequential in dependency, not necessarily in calendar time. No phase begins until the previous gate passes or a written waiver is approved.
> **No dates are promised here.** Estimates without a team, budget, and measured velocity would be fiction.

## 1. How phases work

1. Each phase has an objective, deliverables, and measurable exit criteria.
2. A phase report follows the required template: objective, implementation details, files created/modified, tests performed, test results, known limitations, next phase.
3. Correctness gates are hard. A performance target that is missed is reported, not hidden; a correctness failure blocks the phase.
4. Every phase updates the conformance matrix, benchmark baselines, and known-limitations list.
5. A phase may be split (for example 9a/9b) without weakening its gate; it may not be declared complete on demos alone.
6. Work from a later phase may be prototyped earlier only in a branch or spike; it does not count as delivered.

## 2. Phase summary

| Phase | Theme | Primary artifact | Gate in one line |
|---|---|---|---|
| 0 | Specification | docs + ADRs + traceability | Docs validate; scope and semantics are reviewable |
| 1 | Front end | lexer, parser, AST, diagnostics | Python 3.13 parse parity on the corpus; no parser crashes |
| 2 | Tier 0 runtime | interpreter, basic objects, CLI run | Phase 2 language subset passes differential tests |
| 3 | AOT | native executables | Self-contained builds on three OSes match interpreter output |
| 4 | Types + JIT | inference, guards, Cranelift/LLVM | Zero optimized/unoptimized divergences; measured speedups |
| 5 | Full runtime | classes, exceptions, generators, async, GC, threads | Full L1 core suite passes or has approved waivers |
| 6 | Python compatibility | stdlib, differential oracle, packages | C0/C1 conformance and 15 pure-Python packages |
| 7 | Built-ins | display, web, database, async, parallel, UI, test | End-to-end demos, security tests, load tests |
| 8 | AI engine | sidecar, planner, training, reports | Tabular + small LM end-to-end, resumable, honest reports |
| 9 | Ecosystem | packages, LSP/DAP, GPU, Postgres, installers | Clean-install workflows on three OSes; ecosystem demos |
| 10 | Release | hardening, audits, reports | v1.0 criteria met and published |

## 3. Phase 0 — Specification

**Objective:** define the language, runtime, compiler, built-ins, AI engine, CLI, performance methodology, and release gates before writing production code.

**Deliverables:** this document set, ADRs 0001–0008, requirements traceability, and a Phase 0 report with validation evidence.

**Exit criteria:**

1. Every relative link resolves; every YAML file parses; the grammar extension references only defined productions or documented CPython productions.
2. The specification states compatibility level, divergences, non-goals, and known limitations explicitly.
3. No compiler/runtime code is presented as existing before it does.
4. An independent reviewer can identify the next phase's acceptance tests.

**Evidence:** [Phase 0 report](../phases/phase-0-report.md) records the file inventory, automated validation, known limitations, and review status.

## 4. Phase 1 — Lexer, parser, AST, diagnostics

**Objective:** parse Python 3.13 and NYXO extensions into a source-accurate AST, with excellent errors. No execution.

**Deliverables:**

- Rust workspace and pinned toolchain;
- source map, Unicode/indentation handling, tokenizer, f-string handling;
- recursive-descent parser with Pratt expressions, full Python 3.13 grammar;
- `train`, `call`, statement decorators, `@async` keyword rule;
- AST with stable IDs and byte spans; diagnostics with codes and fixes;
- parse-only test harness over the conformance corpus;
- fuzzing and differential parse checks against CPython's `ast`;
- `nyxo check --parse-only` or equivalent internal command.

**Exit criteria:**

1. 100% of the curated C1 syntax corpus parses, except Android/iOS/embedded-only constructs explicitly listed; every mismatch is either fixed or a documented parser divergence.
2. AST spans round-trip to exact source slices for all nodes in the corpus; property tests enforce containment and ordering.
3. Extension tests cover valid, invalid, and shadowed-directive cases, including `@async` in both dialects.
4. 24 CPU-hours of grammar-aware fuzzing produce no panic, hang, or unbounded memory growth.
5. Diagnostics include primary/secondary spans and stable codes for malformed input.
6. The parser never executes user code, imports user modules, or evaluates annotations/defaults.

**Risks:** f-string tokenization, soft-keyword conflicts, indentation errors, huge files. Mitigation: differential corpus, size limits, fuzzing.

## 5. Phase 2 — Tier 0 interpreter and basic runtime

**Objective:** run useful Python-subset programs correctly and establish the runtime/GC/CLI foundation.

**Deliverables:**

- HIR, name resolution, and a Tier 0 register bytecode VM;
- `Value`, object header, exact int/float/bool arithmetic, strings, lists/dicts/tuples, slices;
- functions, closures, defaults, calls, conditionals, loops, `for`/`else`, `break`/`continue`;
- basic exceptions (`try`/`except`/`finally`/`raise`), with tracebacks;
- modules, imports, `__main__`, `sys.argv`;
- RC + a first cycle collector for containers; frames sufficient for tracebacks;
- `nyxo run`, `nyxo repl`, and a minimal `nyxo check`;
- conformance harness and benchmark harness skeletons.

**Exit criteria:**

1. The Phase 2 differential suite (100+ programs covering the subset) passes byte-for-byte on stdout and exit status, except documented waivers.
2. No crashes or panics on malformed user input; errors are catchable Python exceptions or compile diagnostics.
3. Reference-count balance and basic cycle-collection tests pass in debug builds.
4. Startup and memory baselines are recorded; no performance claim is made yet.
5. The REPL handles multiline definitions and reports syntax errors without exiting.

**Explicit non-goals:** classes, descriptors, generators/async, metaclasses, full stdlib, JIT.

## 6. Phase 3 — AOT native compilation

**Objective:** produce self-contained native executables from supported programs, with debug info and interpreter fallback.

**Deliverables:**

- MIR with explicit ownership/safepoints; verifier;
- LLVM AOT backend for the Phase 2/3 subset;
- runtime linking, startup/shutdown, embedded stdlib subset;
- dynamic-import fallback via the embedded interpreter (`--aot=strict` rejects it);
- DWARF/PDB line mapping;
- deterministic build pipeline and double-build reproducibility test;
- Windows/Linux/macOS CI artifacts.

**Exit criteria:**

1. `nyxo build hello.nyx` produces a self-contained executable on all three OSes; it runs with no Python, NYXO, or LLVM installed.
2. Output and exit status match `nyxo run` across the Phase 2/3 differential suite.
3. A deliberate division-by-zero traceback maps to the correct source line in the debugger/stack trace on each platform.
4. Reproducible builds are byte-identical in the CI double-build test, or the non-reproducible input is identified and documented.
5. A first numeric benchmark is measured against C++ `-O3`; results are published even if NYXO loses.
6. Incremental rebuild after a one-line change is measured and within the declared budget.

**Risks:** LLVM integration and link size, debug-info portability, stack maps for GC. Mitigation: Cranelift baseline in Phase 4, early debug-info spike, explicit root protocol.

## 7. Phase 4 — Type inference, guards, JIT, optimizer

**Objective:** make dynamic Python code fast without changing semantics, and make typed numeric code competitive.

**Deliverables:**

- flow-sensitive type/representation inference; union narrowing; exact-type rules;
- TIR guards, class/global versioning, invalidation;
- Cranelift Tier 1 baseline JIT and tiering policy;
- LLVM Tier 2 optimizing JIT; PGO; OSR; deopt/reconstruction;
- escape analysis, refcount elision, allocation sinking, inlining, bounds/overflow elimination;
- `@speed` request/report plumbing;
- differential optimization-on/off suite; guard/deopt tests.

**Exit criteria:**

1. Zero semantic divergences between optimized and unoptimized execution on the conformance suite, including exceptions, finalizers, tracing, and identity.
2. Monkeypatching, class mutation, container mutation, and globals rebinding cannot produce stale optimized behavior without a deopt.
3. Three canonical typed kernels show measured speedups over Tier 0 and Tier 1; ratios and environment are published.
4. OSR works for long-running loops, or the limitation is explicitly measured and documented; no silent miscompilation.
5. PGO builds reproduce and produce identical results to non-PGO builds.
6. `@speed` remarks explain applied and rejected optimizations; `--require-speed` fails on unmet requests.
7. Stack maps are verified at every safepoint in tests; no unrooted managed pointer survives a collection.

## 8. Phase 5 — Full language runtime and semantics

**Objective:** implement the rest of the L1 core language and the runtime services it depends on.

**Deliverables:**

- classes, metaclasses, MRO, descriptors, `__slots__`, properties, `super()`;
- exception groups, chaining, notes, traceback fidelity;
- generators, `yield from`, `close`/`throw`, async/await, async generators, the asyncio subset;
- frames, `sys.settrace`/`setprofile`, `inspect`-level materialization, PEP 667 locals;
- full cycle GC, finalizers, weakrefs, resurrection, shutdown behavior;
- threads, locks, signals, GIL-equivalent execution lock, blocking-I/O lock release;
- import system, namespace packages, relative imports, `-m`;
- native module boundary v1;
- L1 core differential suite completion.

**Exit criteria:**

1. L1 core conformance passes except approved differential waivers; every waiver has a test and a documented reason.
2. GC/finalizer/weakref torture tests pass; long-running leak tests show no unbounded growth.
3. Generator/async/cancellation tests pass at every suspension point.
4. Tracing and debugging tests observe the documented events and line numbers.
5. Thread tests cover lock release, signals, deadlock detection, and shutdown.
6. No P0/P1 correctness bugs open in the runtime.

## 9. Phase 6 — Python compatibility and standard library

**Objective:** make NYXO credible for existing Python code and establish the published compatibility claim.

**Deliverables:**

- differential oracle harness and corpus layers C0–C4;
- stdlib tiers: must-ship, supported, partial, experimental, unsupported;
- Rust/NYXO implementations of the must-ship modules;
- 15 pure-Python package adoption tests;
- optimization-equivalence suite;
- compatibility report generator and waiver register;
- C-extension gap analysis (implementation not required for v1.0).

**Exit criteria:**

1. C0/C1 conformance is 100% except published waivers; each waiver is justified and tested.
2. The must-ship stdlib matrix is implemented at its declared level; no module is listed as supported without tests.
3. 15 declared pure-Python packages install from `nyxo.lock`, import, and pass their documented smoke/use tests.
4. Optimized vs unoptimized behavior is identical on the compatibility corpus.
5. Performance on package-heavy startup and the dynamic suite is measured against CPython and published, including losses.
6. The compatibility report clearly separates L1, L2, L3, and L4 claims.

**Explicit non-goal:** CPython C-extension ABI (L4) in v1.0.

## 10. Phase 7 — Integrated built-ins

**Objective:** deliver the day-one features that make NYXO more than a fast Python.

**Deliverables:**

- `@display` (terminal + window modes, tables, progress);
- `@web` (routing, validation, JSON, middleware, auth basics, WebSockets, OpenAPI, dev/prod, workers);
- `@database` (SQLite, CRUD, transactions, migrations, pooling);
- `@async` offload and worker pool;
- `@parallel` certification and process backend;
- `@ui` MVP;
- `@test` runner;
- cross-feature integration tests, security tests, load tests.

**Exit criteria:**

1. All Phase 7 acceptance tests in [06 — Built-in features](06-builtins.md) pass.
2. A CRUD web app with SQLite, validation, auth, and a test suite runs from a clean project on Windows/Linux/macOS.
3. Web load tests report throughput and p99 at declared worker counts; production defaults are secure.
4. Parallel certification rejects unsafe functions and passes deterministic map/reduce tests.
5. Display fallback is byte-identical in terminal mode; UI examples run on all desktop targets.
6. No feature silently degrades an explicitly requested mode.
7. Security review covers path traversal, SQL injection, request limits, WebSocket origin checks, and artifact handling.

**Scope note:** `@gpu` and PostgreSQL are Phase 9. `@speed` was delivered in Phase 4.

## 11. Phase 8 — AI training engine

**Objective:** deliver the `locate` → `AI.create` → `train` workflow with reproducible, honest results.

**Deliverables:**

- Rust AI supervisor and pinned Python/PyTorch sidecar;
- dataset registry, parsing, validation, manifests, splits, quality gates;
- task inference and model planner;
- tabular training and small language-model training from scratch;
- checkpoints, resume, OOM recovery, budgets;
- evaluation, baselines, confidence intervals, model card, report;
- safe artifact format and load;
- CLI `nyxo ai` commands.

**Exit criteria:** all Phase 8 acceptance criteria in [07 — AI engine](07-ai-engine.md#11-phase-8-acceptance-criteria), including end-to-end tabular and LM runs, resume, offline operation, no silent downloads, and no pickle.

**Risks:** model quality, GPU fragmentation, sidecar provisioning, data licensing. Mitigation: baselines and honest reporting, CPU fallback, pinned environments, explicit consent.

## 12. Phase 9 — Ecosystem, tooling, and advanced built-ins

**Objective:** make NYXO usable as a daily tool and close the remaining v1.0 feature gaps.

**Deliverables:**

- package manager: manifest/lock/resolver, pure-Python PyPI wheels, NYXO packages, offline cache;
- LSP and DAP; formatter, docs generator, bench runner;
- installers and `nyxo doctor`;
- PostgreSQL backend and async adapter evaluation;
- `@gpu` first backend with CPU reference;
- native parallel backend for certified pure functions;
- UI accessibility pass and broader widget set;
- registry protocol and self-hosted index; public registry governance is separate.

**Exit criteria:**

1. All Phase 9 acceptance criteria in [08 — CLI and tooling](08-cli-and-tooling.md#19-phase-9-acceptance-criteria) pass.
2. A clean install supports run/test/build/fmt/package workflows on all three OSes.
3. Pure-Python dependency install is reproducible and offline-capable; native wheels fail with the Phase 10 explanation.
4. LSP diagnostics/completion/hover/definition work in two clients; DAP stepping works.
5. PostgreSQL CRUD/migrations/transactions pass integration tests against a pinned server.
6. `@gpu` elementwise/matmul match CPU reference within declared tolerances; unsupported constructs fail at compile time.
7. Accessibility audit has no blocking findings for MVP widgets.
8. Formatter and parser AST-preservation properties pass.

**Note:** Phase 9 is intentionally the largest phase and may be split into 9a (tooling/packages) and 9b (GPU/Postgres/accessibility) with separate reports. The gate above still applies to v1.0.

## 13. Phase 10 — Release hardening

**Objective:** ship v1.0 with evidence, not slogans.

**Deliverables:**

- full conformance report with waivers;
- security audit, dependency audit, fuzzing campaign;
- cross-platform reproducibility verification;
- complete benchmark report with raw data and reproduction instructions;
- installer signing/notarization;
- documentation, migration/adoption guide, known-limitations page;
- license and third-party notices;
- release checklist and rollback plan.

**Exit criteria (v1.0 definition of done):**

1. L1 core is implemented and conformance-tested; L2 stdlib status is published per module; L3/L4 non-goals are explicit.
2. C0/C1 compatibility is 100% except approved, documented waivers.
3. At least 15 pure-Python packages work; the native-wheel limitation is prominent.
4. Native builds are self-contained, reproducible, and debug-info-verified on Windows, Linux, and macOS.
5. JIT/optimizer correctness gates pass; no known P0/P1 miscompilation or memory-safety bug.
6. Built-ins and AI meet their phase gates; no feature is marked supported without tests.
7. Benchmark report is published with methodology, hardware manifests, raw data, and honest losses.
8. Security audit has no open critical/high findings; capability defaults are documented.
9. Installers are signed/notarized where platform policy requires; uninstall is clean.
10. Documentation covers installation, language reference, compatibility, built-ins, AI, CLI, and troubleshooting.
11. Open decisions that block release (license, registry governance, telemetry) are resolved and recorded.

## 14. Cross-cutting workstreams

| Workstream | Starts | Cadence |
|---|---|---|
| Conformance corpus and waivers | Phase 1 | every phase |
| Differential testing | Phase 2 | continuous |
| Benchmarks and regression gates | Phase 2 | nightly/PR smoke |
| Fuzzing | Phase 1 | continuous |
| Security review | Phase 3 | phases 3, 7, 8, 10, plus ad hoc |
| Documentation | Phase 0 | every change |
| ADRs | Phase 0 | before architectural changes |
| Platform CI | Phase 1 | every merge |
| Accessibility | Phase 7 | Phase 9 gate |
| License/dependency audit | Phase 1 | every dependency add; Phase 10 full |

## 15. Risk register

| Risk | Likelihood | Impact | Mitigation | Trigger |
|---|---|---|---|---|
| Scope exceeds a small team | high | high | phase gates; cut line; non-goals; no dates; 9a/9b split | gate slips two iterations |
| LLVM build/integration cost | medium | high | prebuilt pinned LLVM; Cranelift fallback; isolate backend | build time > budget or ABI instability |
| Precise GC/stack maps are buggy | medium | critical | early prototype; verifier; stress tests; Miri/sanitizers | any unrooted pointer finding |
| Python semantic drift | medium | high | pinned 3.13.x; differential oracle; waivers; upstream tests | corpus mismatch without waiver |
| Performance targets missed | medium | high | publish measurements; optimize by data; no cheating | target missed at gate |
| C-extension gap limits adoption | high | high | document; Phase 10 bridge; pure-Python package focus | package tests blocked by native deps |
| AI quality disappointing | medium | medium | baselines; clear scope; small models; honest reports | model loses baseline |
| Sidecar provisioning/GPU failures | medium | medium | pinned envs, CPU fallback, doctor, offline bundle | install/training failure rate |
| Integrated-service security flaws | medium | critical | capability model, audits, limits, fuzzing | any critical finding |
| Windows/macOS divergence | medium | high | CI on all platforms; platform-specific tests | platform-only failure |
| Package ecosystem/registry governance | medium | medium | self-hosted protocol first; open decision | publish blocked |
| Licensing contamination | low | high | license audit; no GPL/unknown code; notices | dependency with incompatible license |
| Team burnout / unclear ownership | medium | medium | phase reports; explicit owners; stop rules | repeated gate misses |

## 16. Open decisions blocking later phases

| Decision | Proposal | Needed before |
|---|---|---|
| Project license | Apache-2.0 (patent grant, permissive) | Phase 1 code publication |
| Registry governance | Self-hosted spec; public registry operated separately | Phase 9 |
| Python upgrade cadence | Annual review; 3.13 anchor for v1.0; 3.14 after release | Phase 6 |
| C-extension bridge | Separate compatibility process, not in-process CPython | Phase 10 planning |
| Telemetry | Off by default; opt-in crash reports; never source/data | Phase 10 |
| `@ui` platform scope | Desktop only for v1.0 | Phase 7 |
| Cloud/distributed AI | Out of scope; local-first | Phase 8 |
| Default pretrained models | None without consent; cached only | Phase 8 |
| Free-threading | Not in v1.0; revisit with ecosystem evidence | post-v1.0 |

## 17. What v1.0 is not

- A drop-in replacement for every CPython C extension.
- A complete implementation of every stdlib module at CPython parity.
- A universal C++ killer or a promise that all Python code gets faster.
- A distributed training or model-serving platform.
- A mobile/web UI toolkit, image-generation system, or speech system.
- An AGI or autonomous-agent product.

These are boundaries, not failures. Stating them is part of shipping honestly.

