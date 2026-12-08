# Phase 0 report — Specification and architecture

> **Status:** Automated validation passed; independent specification review is the remaining Phase 0 gate. No compiler, runtime, or executable NYXO feature exists yet.

## 1. Objective

Produce the technical architecture and language specification for NYXO before writing production compiler code. The phase had to define, with enough precision to test later:

- the Python compatibility contract and divergence policy;
- lexical rules, grammar, AST, and diagnostics;
- the type system, guards, effects, and optimization boundary;
- the runtime object model, memory management, exceptions, generators, async, modules, and threading;
- the compiler pipeline from AST through HIR/TIR/MIR to interpreter, JIT, and AOT;
- integrated features (`@display`, `@web`, `@database`, `@async`, `@parallel`, `@ui`, `@gpu`, `@test`, `@speed`);
- the AI workflow from dataset location to model report;
- CLI, package management, tooling, installation, and exit codes;
- reproducible benchmark methodology;
- phases, measurable gates, risks, and v1.0 release criteria.

The explicit non-objective was to avoid pretending the language was implemented. No compiler or runtime code was generated in this phase.

## 2. Implementation details

### 2.1 Document set

Eleven specification documents cover the language and product surface. They use RFC 2119 keywords for normative statements, status banners for draft behavior, and cross-links to the relevant ADR or acceptance gate.

| Document | Focus |
|---|---|
| `00-overview.md` | Goals, non-goals, compatibility levels, dialects, profiles, glossary |
| `01-lexical-and-grammar.md` | Source model, Python 3.13 grammar, extensions, diagnostics, AST spans |
| `02-python-compatibility.md` | Observable behavior, L1–L4, differential oracle, waivers, stdlib matrix |
| `03-type-system.md` | Gradual types, representation types, inference, guards, effects, deopt |
| `04-runtime-and-memory.md` | `Value`, objects, RC/cycle GC, roots, exceptions, frames, async, modules, threads |
| `05-compiler-pipeline.md` | HIR/TIR/MIR, Tier 0/1/2, AOT, passes, diagnostics, reproducibility |
| `06-builtins.md` | Semantics and acceptance tests for integrated features |
| `07-ai-engine.md` | Dataset registry, planning, training lifecycle, sidecar, safety, reports |
| `08-cli-and-tooling.md` | Commands, config, packages, exit codes, LSP/DAP, distribution |
| `09-performance-and-benchmarks.md` | Suite, harness, statistics, anti-cheating, claims policy |
| `10-roadmap.md` | Phases, gates, risks, open decisions, v1.0 definition of done |

### 2.2 Formal artifacts

- `grammar-extensions.ebnf` specifies only the grammar delta: `train_stmt`, `capability_expr`, `async_directive_def`, and the extended `decorated` production. It lists external CPython 3.13 productions explicitly.
- `requirements-traceability.yaml` maps 37 requirements to specification sections, delivery phases, and verification methods, plus 16 Phase 0 artifacts and 11 phase gates.
- Eight ADRs record the decisions that are expensive to reverse: Rust, CPython 3.13, tiered execution, memory model, dialect model, AI sidecar, concurrency, and upstream licensing.

### 2.3 Key decisions

| Area | Decision |
|---|---|
| Implementation | Rust, pinned toolchain, `unsafe` confined to runtime/codegen/FFI |
| Compatibility | CPython 3.13.x, with L1/L2 promised and L3/L4 bounded |
| Execution | Tier 0 bytecode, Tier 1 Cranelift, Tier 2 LLVM, AOT with interpreter fallback |
| Memory | Non-moving objects, reference counting plus precise cycle collection, 16-byte tagged `Value` |
| Dialects | `.py` strict Python; `.nyx` adds statement grammar only where Python is invalid, plus built-in decorator directives resolved by identity |
| Concurrency | GIL-equivalent execution lock by default; checked, opt-in parallelism |
| AI | Rust supervisor plus pinned Python/PyTorch sidecar over local IPC; no pickle |
| License | Apache-2.0 proposed; owner approval pending |

### 2.4 Scope discipline

No `compiler/`, `runtime/`, or `stdlib/` directory was created. The repository contains documentation, the grammar delta, the traceability file, and a documentation validator. This preserves the rule that directories appear with their first real module, not to make the tree look complete.

## 3. Files created/modified

Line counts are total lines, including blank lines, at the time of this report.

| File | Lines | Role |
|---|---:|---|
| `README.md` | 124 | Entry point, scope, specification map, key decisions, next gate |
| `docs/spec/00-overview.md` | 162 | Goals, non-goals, compatibility contract, profiles |
| `docs/spec/01-lexical-and-grammar.md` | 337 | Lexical rules, grammar coverage, extensions, diagnostics |
| `docs/spec/02-python-compatibility.md` | 268 | Compatibility levels, oracle, divergence register, stdlib tiers |
| `docs/spec/03-type-system.md` | 230 | Type language, inference, guards, effects, deopt |
| `docs/spec/04-runtime-and-memory.md` | 306 | Object model, memory, runtime services, threads |
| `docs/spec/05-compiler-pipeline.md` | 355 | IRs, tiers, AOT, optimizer, reproducibility |
| `docs/spec/06-builtins.md` | 643 | Integrated feature semantics and acceptance |
| `docs/spec/07-ai-engine.md` | 469 | Dataset-to-report AI workflow and sidecar |
| `docs/spec/08-cli-and-tooling.md` | 360 | CLI, packages, tooling, distribution |
| `docs/spec/09-performance-and-benchmarks.md` | 275 | Benchmark methodology and claims |
| `docs/spec/10-roadmap.md` | 356 | Phases, gates, risks, release criteria |
| `docs/spec/grammar-extensions.ebnf` | 114 | Formal grammar delta |
| `docs/spec/requirements-traceability.yaml` | 721 | Requirement-to-evidence map |
| `docs/adr/0001`–`0008` | 501 | Eight architecture decision records |
| `docs/adr/README.md` | 23 | ADR index and status |
| `tools/validate_docs.py` | 292 | Link, YAML, EBNF, traceability, and table validator |
| `docs/phases/phase-0-report.md` | — | Phase report |

### 3.1 Corrections made during validation

- Fixed ADR reference paths that resolved relative to `docs/adr/` instead of the repository root.
- Fixed the runtime document's `@parallel` anchor (`#6-parallel`).
- Removed a duplicate `operator` entry from the stdlib must-ship list.
- Escaped literal `|` characters inside two CLI option table cells.
- Corrected the README's Phase 1 anchor to the actual roadmap heading.
- Clarified, in README, overview, grammar, and ADR-0005, that new **statement grammar** starts where Python is invalid, while decorator directives on functions use ordinary name resolution. This avoids overclaiming that every extension is a syntax error in CPython.
- Added an ADR index and a repeatable documentation validator.

No files were deleted. No compiler, runtime, or package code was created.

## 4. Tests performed

| Test | Method | Scope |
|---|---|---|
| Relative links | `python tools/validate_docs.py` | Every Markdown link and heading anchor under the repository |
| YAML syntax | PyYAML 6.0.3 via the validator | `requirements-traceability.yaml` |
| EBNF integrity | Validator parser | Duplicate productions, undefined nonterminals, unused productions |
| Traceability shape | Validator | Unique IDs, required fields, status values, referenced spec files, phase coverage, gate ordering |
| Heading numbering | Validator | Numbered `## N.` headings in every document |
| Table shape | Validator | Escaped-pipe-aware row width checks |
| Version mentions | Validator | Flags Python 3.12/3.14 references outside sidecar context |
| Manual cross-reference review | Read and grep | ADR links, roadmap anchors, feature phase map, CPython version consistency |
| Decorator-order probe | Local CPython (version 3.14.7) | Confirmed decorator expressions evaluate top-to-bottom and apply bottom-up; used only to validate the specification's ordering rule, not as a 3.13 conformance result |

The validator is not a conformance test. It checks documentation structure, not whether a parser or runtime behaves like CPython.

## 5. Test results

Final command:

```text
python tools/validate_docs.py
```

Final output:

```text
Links checked: 71
YAML OK: docs\spec\requirements-traceability.yaml
EBNF OK: 5 productions, 4 integration roots
Traceability OK: 37 requirements, 16 artifacts, 11 gates
Markdown files: 22
Broken links/anchors: 0
YAML errors: 0
EBNF errors: 0
Traceability errors: 0
Heading numbering warnings: 0
Version warnings: 1
  WARN docs\adr\0002-python-3-13-semantics-target.md:48: mentions Python 3.14 without sidecar context: | CPython 3.14 | Newer semantics and deferred annotations add work before v1.0; ecosystem adoption is younger |
Table warnings: 0
```

### 5.1 Phase 0 exit criteria check

| Roadmap criterion | Evidence | Result |
|---|---|---|
| Relative links, YAML, EBNF, and traceability validate | Validator output above | Pass |
| Compatibility levels, divergences, and non-goals are explicit | `00-overview.md`, `02-python-compatibility.md`, `10-roadmap.md` | Pass |
| No compiler or runtime is presented as existing | README status; file inventory; no compiler/runtime directories | Pass |
| A reviewer can identify the next phase's acceptance tests | Phase 1 gate in §7 and `10-roadmap.md` | Ready for review |

Interpretation:

- **PASS:** 0 broken relative links or anchors, 0 YAML errors, 0 EBNF errors, 0 traceability errors, 0 heading-numbering warnings, and 0 table-shape warnings.
- **Expected informational warning:** ADR-0002 mentions a newer minor version in its rejected-alternatives table. This is intentional historical context, not a compatibility target.
- **Not measured:** execution speed, memory use, parser acceptance, semantic conformance, AI quality, web throughput, or any other runtime property. None can be measured before Phase 1.
- **Platform coverage:** validation ran on Windows. No Linux or macOS validation was performed in this phase.

Phase 0 automated gate: **PASS**. Independent review of the specification is still required before Phase 1 begins.

## 6. Known limitations

1. **Specification only.** There is no compiler, runtime, standard library, CLI, or working `.nyx` program.
2. **No performance evidence.** Every performance figure is a target or methodology, not a result.
3. **Review pending.** The documents have not been independently reviewed by a language implementer, security reviewer, or legal reviewer.
4. **License unresolved.** Apache-2.0 is proposed; no license file exists until the owner approves it. CPython/PSF, LLVM, PyTorch, and dependency obligations still need formal review.
5. **No CPython C-extension ABI in v1.0.** Pure-Python compatibility is the first target; native wheels are rejected with an explanation.
6. **No full stdlib or package guarantee.** Module status is declared per tier; 15 pure-Python packages is the Phase 6 target, not a current result.
7. **No free-threaded semantics.** GIL-observable behavior is preserved; `@parallel` is opt-in and checked.
8. **AI scope is narrow.** Tabular and small language models are specified; image, speech, distributed, and cloud training are out of scope. The sidecar uses Python 3.12.x, not the language's 3.13 compatibility anchor.
9. **`@ui` is desktop-only and MVP-scoped.** `@gpu` and PostgreSQL are Phase 9, not Phase 0 or Phase 7.
10. **No dates or effort estimates.** The roadmap is ordered by dependency and gates, not by calendar promises.
11. **Validator limits.** It does not fetch external URLs, render Markdown, validate a formal YAML schema, or test a real parser. Anchor checks use a GitHub-style slug approximation; a different renderer may disagree on edge cases.
12. **Environment limits.** No Rust toolchain or LLVM is installed, so no implementation spike was possible or attempted.

## 7. Next phase

Phase 1 is the compiler front end: lexer, parser, AST, source maps, diagnostics, and the NYXO grammar extensions. It has not started.

Entry conditions:

1. The specification is reviewed and accepted, with review comments resolved or explicitly deferred.
2. The project license is approved before public implementation code is published.
3. The Phase 1 corpus and exclusion list are identified.

Phase 1 exit gate (from [10 — Roadmap](../spec/10-roadmap.md)):

1. The curated Python 3.13 syntax corpus parses with accept/reject parity, except documented limits.
2. AST spans slice back to exact source for every node in the corpus.
3. Extension tests cover valid, invalid, shadowed, and `@async` cases in both dialects.
4. 24 CPU-hours of grammar-aware fuzzing produce no panic, hang, or unbounded memory growth.
5. Diagnostics have stable codes and primary/secondary spans.
6. The parser never executes user code or imports user modules.

Recommended first implementation steps:

1. Create the Rust workspace only when the first lexer module is ready.
2. Pin the Rust toolchain and commit the lockfile.
3. Build the corpus harness before optimizing the parser.
4. Treat every parser divergence as a failing test or a written waiver, never as a silent difference.

Phase 0 is ready for review. It is not a claim that NYXO exists as an implementation.
