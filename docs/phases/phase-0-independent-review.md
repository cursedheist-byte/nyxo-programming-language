# Phase 0 independent review — architecture and language specification

> **Status:** Independent technical review of the Phase 0 specification. **No implementation has started.** This review does not modify any specification, ADR, roadmap, traceability, or report file; it is the only document produced by the review.
> **Scope:** Every file under `docs/` (`README.md`, `docs/spec/00`–`10`, `grammar-extensions.ebnf`, `requirements-traceability.yaml`, `docs/adr/0001`–`0008` and `docs/adr/README.md`, `docs/phases/phase-0-report.md`) plus `tools/validate_docs.py`.
> **Verdict:** see [§13](#13-final-verdict). Exactly one verdict is issued, at the end of this document.

---

## 1. Review charter and method

### 1.1 What this review is

This is an independent senior-compiler-architecture review of the *documented* Phase 0 deliverables. It answers one question: **is this specification a sound, self-consistent, and buildable foundation for a Python-compatible language with native performance, or does it commit the project to decisions that will not survive contact with an implementation?**

It is not:

- an implementation review (no implementation exists);
- a conformance result (no parser, no runtime, no oracle run);
- a legal, security, or accessibility audit — the licensing and security material reviewed here is *architectural*, and a lawyer and a dedicated security reviewer remain required;
- an endorsement of any performance claim: every performance figure in the specification is a target or a methodology, and this review treats it as such.

### 1.2 How the review was performed

1. **Full read** of all 22 Markdown documents, the EBNF delta, the 721-line traceability file, and the validator.
2. **Cross-document consistency pass**: every normative rule was checked against the documents that consume it (grammar ↔ parser strategy ↔ AST contract ↔ lowering; types ↔ guards ↔ MIR ↔ deopt; runtime ↔ concurrency ↔ built-ins; built-ins ↔ roadmap phases ↔ traceability phases; CLI ↔ runtime ↔ stdlib; benchmarks ↔ claims policy ↔ roadmap gates).
3. **Feasibility pass**: each hard decision (Cranelift + LLVM tiers, precise stack maps with a non-moving RC heap, capability model, process-based `@parallel`, Python/PyTorch sidecar, three-OS AOT) was assessed for hidden complexity and for the *actual system-level constraints* of the chosen dependencies, using publicly documented behavior of those dependencies as the reference.
4. **Reverse-engineering pass**: the specification was read as if it had to be implemented by a small team tomorrow — what is unspecified, what is ambiguous, what will block the first sprint.

Line references (for example `04:130`) point at the reviewed revision of the file they name. They are stable enough to locate the text; they are not part of any contract.

### 1.3 Severity scale used in this review

| Severity | Meaning |
|---|---|
| **Critical** | An architectural contradiction or unspecified core mechanism that makes a phase gate unachievable as written, or that would force a rewrite of a core component after code exists. Must be resolved before Phase 1 starts. |
| **High** | A real correctness, security, or schedule risk inside one component. Must be resolved before the phase that first depends on it; can be tracked as a condition. |
| **Medium** | A gap or ambiguity that will cause rework, inconsistent implementation, or user-visible surprise if left to the implementer's judgment. |
| **Low** | Editorial, precision, or robustness nit. Resolve opportunistically. |

### 1.4 Required finding fields

Every finding in §4–§11 carries exactly these fields: **Finding ID**, **Severity**, **Affected document(s)**, **Technical problem**, **Why it matters**, **Proposed correction**, **Acceptance criteria for resolution**. Findings are grouped by review area; the consolidated index is in [§3](#3-findings-index).

---

## 2. Summary judgment

### 2.1 What is strong

- **The compatibility contract is unusually disciplined.** L1/L2/L3/L4, the D1/D2/D3 divergence taxonomy (`00:72–80`), the expiring-waiver rule (`02:186–199`), the differential oracle with explicit normalization limits (`02:100–126`), and the honesty rules in the benchmark and AI documents are the parts most language projects omit. They are the reason this review can recommend conditions rather than rejection.
- **The superset invariant is stated as a falsifiable property.** "NYXO grammar additions MUST NOT occupy syntax that CPython accepts" (`00:68`) plus the per-extension conflict table (`01:121–133`) is the right shape for an extension grammar, and it is testable — which is more than most "superset of Python" claims.
- **The AST/source-map contract is implementation-grade.** Byte offsets as the single source of truth, derived UTF-16 positions, trivia preservation for the formatter, and `synthetic` spans (`01:239–256`) are decisions that are expensive to retrofit and cheap to get right now.
- **Hierarchical IR (HIR/TIR/MIR) with MIR as the single memory/ownership contract** (`05:118–143`) is the correct way to serve an interpreter, two JIT backends and AOT from one pipeline — *provided* the obligations in §5 are tightened.
- **Non-goals are real non-goals.** Free-threading, L4 C ABI, bytecode compatibility, cross-compilation, cloud training, and "native performance as a universal property" are all explicitly excluded (`10:346–356`, `09:230–236`). That is unusually honest.
- **Documentation validation exists and passes.** The validator (all links and anchors resolve; 0 YAML/EBNF/traceability/table errors) makes consistency debt visible instead of free.

### 2.2 What is weak

1. **Several core mechanisms are named but not designed.** Statement decorators carry *two mutually incompatible runtime models* and no lowering contract (IR-01). The capability model is advisory in development mode yet relied on as a containment boundary elsewhere (SEC-01, SEC-02). `@parallel` claims identical semantics for its process and thread backends while object identity across the process boundary is explicitly not preserved (CONC-01). Guard invalidation is described in prose but has no defined *representation* (TYPE-01).
2. **Tier 1 is put on the correctness-critical hot path of the entire runtime, but it is specced in two bullet points** while Tier 2 (which has more text) is the *less* risky of the two to get wrong (TD-01, JIT-01, JIT-02). The specification over-invests in the optional tier and under-invests in the mandatory one.
3. **One phase (Phase 4) carries the entire optimizer, both JITs, OSR, PGO, escape analysis, refcount elision, and the type system** (`10:122–144`). If any part of this specification is unrealistic for v1.0, it is that concentration, not the feature list.
4. **Some targets are not credible as stated** — in particular the 1.5× web-throughput target against FastAPI/Uvicorn (`09:248`) and parity-vs-CPython on object-heavy dynamic code *while also* claiming 2× memory headroom for 16-byte values plus non-atomic refcounting are, at minimum, unproven and deserve a stated risk rather than a table cell.
5. **The traceability file overstates evidence.** Every one of the 37 requirements is `status: specified` and every gate is `not_started`/`in_progress`, which is correct, but the file also records "verified" as an allowed status without ever defining *who* signs a verification — so future phases can drift into self-certification.

### 2.3 Overall technical judgment

The specification is **coherent, well-structured, and substantially better than typical pre-implementation documentation**. The compatibility contract, the divergence policy, the AST contract, and the honesty rules are genuinely reusable assets. Nothing found in this review suggests the *direction* is wrong.

What is missing is not vision but **mechanism**: a small number of load-bearing designs (statement-decorator lowering, capability enforcement point, guard identity, Tier 1's rooting contract, `@parallel` equivalence, and the Phase 4 decomposition) are declared rather than specified. Each of them is cheap to fix **now, on paper**, and expensive to fix after the first compiler code exists — which is precisely the reason this review is happening before Phase 1.

---

## 3. Findings index

43 findings: 3 Critical, 19 High, 18 Medium, 3 Low. Area columns refer to §4–§11 (with §11.8 for conditions); consolidated cross-cutting views are in §12.

| ID | Sev | Area | One-line statement |
|---|---|---|---|
| DEC-01 | Critical | §4 | Several load-bearing architectural decisions have no ADR and are reversible only at high cost |
| IR-01 | Critical | §5 | Statement decorators have two incompatible runtime models and no lowering contract |
| PY-01 | High | §4 | "Python 3.13 compatible" is defined against a patch level the project cannot pin outside the oracle |
| PY-02 | High | §4 | `sys.version_info` impersonation is a one-way door for packages that read patch-level behavior |
| PY-03 | High | §4 | No fidelity contract for `inspect`, `dataclasses`, `typing`, `abc`, `enum` — the reflection layer Python code actually uses |
| PY-04 | Medium | §4 | Type-parameter scopes, PEP 695 laziness, and `__type_params__` are not in the lowering obligations |
| GR-01 | High | §5 | `extended_decorated_stmt` is too small to match the documented placement matrix and the prose |
| GR-02 | High | §5 | `train` and `call` need unbounded lookahead that the specified parser and `capability_expr` cannot express |
| GR-03 | Medium | §5 | The EBNF delta is not mechanically checkable, so "parse parity" cannot be proven by construction |
| GR-04 | Medium | §5 | Unspecified lexer-level obligations (f-string quoting, t-strings, `<>`/`!=`, encoding edge cases) |
| AST-01 | High | §5 | One AST, two dialects, no provenance field: formatter, LSP, and rename cannot be dialect-correct |
| AST-02 | Medium | §5 | Source-map contract omits replacement fields, f-string nesting, and trivia ownership |
| AST-03 | Low | §5 | `SourceFile` keeps both raw and newline-normalized text with no canonicality rule |
| TYPE-01 | High | §5 | Guard/invalidation state has no representation, ownership, or cost model |
| TYPE-02 | Medium | §5 | "Proven types" for `@speed` and typed kernels rest on a dataflow analysis whose convergence/cost is unspecified |
| TYPE-03 | Medium | §5 | Soundness policy forbids `unsafe` in analysis but does not define the trusted proof boundary |
| RT-01 | High | §6 | 16-byte tagged `Value` + non-moving heap + header layout have no ADR and no size/layout budget |
| RT-02 | High | §6 | Precise, non-interruptible cycle collection is unspecified (when, on which thread, how after `fork`/at exit) |
| RT-03 | Medium | §6 | Refcount saturation, overflow, and debug shadow-count policy are underspecified |
| JIT-01 | High | §7 | Cranelift's safepoint/stack-map capability is assumed, not verified; fallback semantics undefined |
| JIT-02 | High | §7 | Tier 1 (baseline JIT) is under-specified relative to Tier 2 while being the correctness-critical tier |
| JIT-03 | High | §7 | Statepoint obligations for allocation, I/O, and blocking calls are missing; `MemoryError` at safepoints is unimplementable as written |
| TD-01 | Medium | §7 | No tiering decision framework (cost model, hysteresis, deopt-rate policy) documented for implementers |
| TD-02 | Medium | §7 | Deopt tables lack a **versioned format contract**, which blocks self-contained AOT with Tier 1 fallback |
| COMPAT-01 | High | §8 | The "Must ship" L2 matrix is far wider than Phases 5–6 can realistically deliver |
| COMPAT-02 | Medium | §8 | `pickle`, `multiprocessing`, `ssl`, and `asyncio` subsets have no stated boundary |
| CONC-01 | High | §8 | `@parallel` process and thread backends cannot have the claimed identical semantics |
| CONC-02 | Medium | §8 | Event-loop thread affinity, `ui.run`, and the execution lock interact without a stated model |
| EXT-01 | Medium | §9 | Directive identity, shadowing, and compile-time gating are specified three ways |
| EXT-02 | Medium | §9 | `@web`/`@database`/`@ui` lack resource-limit and error-model defaults |
| AI-01 | High | §10 | Sidecar reproducibility claims are not achievable on GPU, and the honesty text does not say so early enough |
| AI-02 | Medium | §10 | Sidecar pinning (Python 3.12.x) conflicts with the licensing/dependency policy and has no rotation rule |
| SEC-01 | High | §10 | Capability model is advisory in the default profile and is not a containment boundary |
| SEC-02 | Medium | §10 | JIT hardening story omits several concrete obligations |
| X-01 | High | §10 | The three-OS delivery requirement is not risk-managed per component |
| X-02 | Medium | §10 | No cost model or staffing assumption anywhere, so phase gates cannot be triaged |
| X-03 | Critical | §11 / §10 | Phase 1's own exit criteria cannot be honestly evaluated against the specification as written |
| PERF-01 | High | §11 | Some envelope targets are not credible as stated and are not tied to a risk |
| PERF-02 | Medium | §11 | Benchmark methodology omits variance control, cross-language fairness code review, and CI noise policy |
| ROAD-01 | High | §11 | Phase 4 is an unrealistic single-gate bundle; Phase 9 mixes tooling, packages, GPU, and Postgres |
| AUD-01 | Medium | §11 | The AI sidecar is a compatibility and audit surface outside the conformance contract |
| DOC-01 | Low | §11 | Traceability has no sign-off ownership or evidence-retention policy |
| DOC-02 | Low | §11 | Two editorial contradictions (per-thread arenas, Python 3.12 mention) |

---

## 4. Area: Python 3.13 compatibility feasibility, and missing / unrealistic decisions

### 4.1 Evaluation

CPython 3.13 is a defensible anchor (`docs/adr/0002`): PEP 695 generics, PEP 701 f-strings, PEP 667 frame locals, and a grammar that is stable in practice. The spec goes further than most compatibility plans by *naming* the four levels and by making every deviation either a bug or an expiring waiver. The feasibility question is therefore not "is 3.13 a good target" — it is "is L1+L2 reachable inside the declared gates, and is the *identity* strategy survivable?"

Three structural issues limit feasibility as written:

1. **Patch-level truth.** `02:46` pins "CPython 3.13.x" and `02:89` shows `sys.version_info == (3, 13, 12, 'final', 0)` as an example. Patch-level differences inside 3.13 are exactly the things that break code (`_PyFrame` layout changes in 3.13 point releases, `sys.getrefcount` shims, `typing` deprecations). A project that neither ships those patch-level behaviors nor tells the truth about the patch adverises a compatibility it does not deliver (PY-01).
2. **Identity vs. feature gating.** `sys.version_info` reporting the anchor while `sys.implementation.name` reports `nyxo` (`02:86–96`) is the right *shape*, but it creates a permanent two-variable contract: every future `sys.version_info` bump is a semantic upgrade, and no downgrade is possible (PY-02).
3. **The reflection layer.** Real-world Python code — `dataclasses`, `typing`, `inspect`, `abc`, `enum`, `functools.singledispatch` — depends on *code-object-level* metadata (parameter kinds, `__wrapped__`, `__slots__` introspection, `__annotations__` laziness). D-21 (`02:194`) waives bytecode inspection but says nothing about the attributes this layer reads. That gap is invisible in the stdlib matrix and will surface as "supported module, broken behavior" (PY-03).

Overall: **feasible with conditions.** Nothing in L1 is infeasible; L2 breadth is the schedule risk (COMPAT-01).

### 4.2 Findings

#### DEC-01 — Missing decisions: the set of architecture decisions that need an ADR is not closed

- **Severity:** Critical
- **Affected documents:** `docs/adr/README.md`, `docs/spec/05-compiler-pipeline.md` (§3–§5), `docs/spec/03-type-system.md`, `docs/spec/01-lexical-and-grammar.md` (§5.3), `docs/spec/04-runtime-and-memory.md` (§2, §4).
- **Technical problem:** `10:309` says "ADRs: before architectural changes", and `docs/adr/README.md` enumerates eight decisions. But several decisions that are *at least* as expensive to reverse are specified only in passing: (a) the capability/effect enforcement point (compiler vs runtime); (b) directive identity and statement-decorator lowering model; (c) the 16-byte `Value` and object-header layout, including the immediate-vs-pointer tag space; (d) the Cranelift-vs-LLVM split of responsibility (i.e. *why two backends*, which ADR-0003 asserts but does not decompose); (e) the process-vs-thread default for `@parallel`; (f) the cache/manifest format contract shared by compiler cache, JIT code cache, and AOT fallback stubs; (g) the phase decomposition itself after ROAD-01. Each of these binds every future component and none is recorded with alternatives, consequences, and revisit criteria.
- **Why it matters:** ADRs are the only mechanism the project has to prevent a later quiet reversal of a decision that is cited by three documents. The two most consequential of these (capability enforcement point, statement-decorator model) are precisely the ones where this review found contradictions (IR-01, SEC-01). Without an ADR, the contradiction is discovered at implementation time by whoever happens to read both documents first.
- **Proposed correction:** Before Phase 1 code, add ADR-0009 (capability and effect enforcement point), ADR-0010 (directive identity, statement decorators, and lowering), ADR-0011 (object layout and `Value` tag budget), ADR-0012 (multi-backend responsibility split and code-cache format), and record the phase re-decomposition (ROAD-01) as an amendment to `10-roadmap.md` plus ADR-0003. Each must include the standard sections (Context, Decision, Consequences, Alternatives, Revisit criteria) used by ADRs 0001–0008.
- **Acceptance criteria:** (1) every gap in the consolidated register (§12.1, M1–M14) is either closed by an ADR under the allocation in §11.8 condition Σ1 or explicitly closed as "documented in section X" with an owner; (2) `docs/adr/README.md` lists every record with status; (3) `tools/validate_docs.py` (or a new check) fails if a spec section marked `[DECISION]` links to a non-existent ADR; (4) each record states at least two rejected alternatives and a revisit criterion; (5) no two ADRs assign the same decision to different owners.

#### PY-01 — Patch-level compatibility is claimed but not deliverable

- **Severity:** High
- **Affected documents:** `docs/spec/02-python-compatibility.md` (§5, §6.1), `docs/adr/0002-python-3-13-semantics-target.md` (Decision, Consequences), `docs/spec/09-performance-and-benchmarks.md` (§4).
- **Technical problem:** ADR-0002 pins "the exact patch version … in the conformance harness and release reports" and `09:110` pins "3.13.x exact patch" as a comparator. But the release artifact users consume has *one* `sys.version_info` value, and it cannot be "3.13.x". CPython patch releases change observable behavior (bug fixes to `typing`, `asyncio`, `dataclass` slots, and in 3.13 the interpreter's frame/AI internals that leak through `inspect`). The spec asserts conformance "against the harness patch" and simultaneously exposes a single version number to programs.
- **Why it matters:** A library that branches on `sys.version_info >= (3, 13, 12)` will get NYXO's answer for a patch level the project never conformance-tested — and may never have seen. This is the mirror image of D-01 ("tell the truth about identity"): the project tells the truth about *implementation* name and lies (by rounding) about the *patch*. The waiver register has no entry for it.
- **Proposed correction:** Add a divergence D-25 ("patch level is a floor, not an equality") to `02` §7 and to the ADR-0002 consequences; state in `02` §5 that NYXO reports the *lowest* patch level whose behavior it claims, must not advance that number without a completed conformance run against that exact patch, and must document any patch-level behavior it deliberately does not reproduce. Also make `nyxo compat` print the oracle patch used per release.
- **Acceptance criteria:** (1) `02` contains D-25 with class D2, a waiver template, and a release-note requirement; (2) the release procedure in `10-roadmap.md` Phase 10 requires attaching the exact oracle patch to the compatibility report; (3) a test asserts that the value reported by `sys.version_info` appears verbatim in the current release's compatibility report; (4) ADR-0002's Consequences describe this limitation.

#### PY-02 — `sys.version_info` impersonation is a one-way door with no governance

- **Severity:** High
- **Affected documents:** `docs/spec/02-python-compatibility.md` (§5), `docs/adr/0002`, `docs/spec/10-roadmap.md` (§16).
- **Technical problem:** `02:96` forbids `NYXO_EMULATE_CPYTHON`, so the reported version is the only compatibility statement the runtime can make. Yet `10-roadmap.md` §16 lists "Python upgrade cadence" as an *open* decision that only needs resolution "before Phase 6" — after the runtime already hard-codes identity behavior, and with a "two-release cadence" working assumption (`00:157`) that contradicts ADR-0002's "annual review" and the "3.13 for v1.0" line.
- **Why it matters:** The version number is consumed by packaging metadata (`requires-python`), dependency resolvers, and feature gates. If the cadence is decided late, either the number drifts silently or the ecosystem lock-in (packages pinning `>= 3.13`) outlives the decision. Also: if the anchor ever *downgrades* (e.g. to align with a valid sidecar), the spec forbids it only implicitly.
- **Proposed correction:** Close the cadence decision before Phase 1 and record it in ADR-0002 as an amendment: upgrade procedure, minimum conformance evidence, and an explicit statement that the reported version never decreases. Add to `02` §5 a "consumers of this number" table (packaging metadata, resolvers, feature gates) so future readers understand the blast radius.
- **Acceptance criteria:** (1) ADR-0002 has an accepted amendendum describing cadence and monotonicity; (2) `10-roadmap.md` §16 no longer lists the cadence as open (or lists it as decided with a link to the amendment); (3) `02` §5 contains the consumer table; (4) the traceability `open_decisions` entry for the anchor reflects the decision.

#### PY-03 — No fidelity contract for the reflection layer

- **Severity:** High
- **Affected documents:** `docs/spec/02-python-compatibility.md` (§7 D-21, §8 matrix), `docs/spec/04-runtime-and-memory.md` (§6, §7), `docs/spec/05-compiler-pipeline.md` (§3.2).
- **Technical problem:** `02:194` (D-21) excludes bytecode/code-object inspection, but the modules marked "Must ship" include `inspect`, `typing`, `dataclasses`, `abc`, and `enum`. These are *built on* the reflection layer: `inspect.signature` needs parameter kinds and defaults with the right sentinel semantics; `dataclasses` needs `__annotations__`, `__slots__` creation, `__set_name__` for fields, and `functools.partial`-compatible generated signatures; `typing.get_type_hints` needs module/class namespaces and `ForwardRef` evaluation; `abc` needs `__abstractmethods__` computation at class creation; `enum` needs member ordering and `_value_`/`_name_` invariants. None of this appears in the HIR lowering obligations (`05:83–99`) or the runtime frame/call sections (`04:176–203`).
- **Why it matters:** This is the layer where "it imports, therefore it works" fails most often and where fixes are *cross-cutting* (they touch lowering, class creation, and frame materialization simultaneously). Discovering it during Phase 6 means retrofitting class creation and the function object.
- **Proposed correction:** Add a normative subsection to `02` ("Reflection surface") enumerating the exact attributes/functions that must be correct per module (`__annotations__`, `__defaults__`, `__kwdefaults__`, `__wrapped__`, `__signature__`, `__type_params__`, `__abstractmethods__`, `__slots__` descriptors, `__set_name__`, `_name_`/`_value_`); add the corresponding obligations to `05` §3.2 and the frame/class sections of `04`; make each one a named conformance test.
- **Acceptance criteria:** (1) the reflection surface table exists with per-module requirements and CPython references; (2) each row has a committed C0 test id in the traceability file; (3) HIR obligations list class creation (`__set_name__`, `__abstractmethods__`, `__slots__` descriptors) and function-object metadata explicitly; (4) `dataclasses` and `enum` cannot be marked *Supported* with an open reflection-surface test.

#### PY-04 — PEP 695 semantics are absent from the lowering obligations

- **Severity:** Medium
- **Affected documents:** `docs/spec/01-lexical-and-grammar.md` (§3 coverage), `docs/spec/05-compiler-pipeline.md` (§3.1–3.2), `docs/spec/02-python-compatibility.md` (§4.1), `docs/adr/0002`.
- **Technical problem:** ADR-0002 justifies 3.13 partly because of "PEP 695 type parameters". The grammar document lists type parameters as covered, but neither resolution (`05:73–78`) nor lowering (`05:83–99`) mentions the dedicated implicit scope PEP 695 introduces for `class C[T]`/`def f[T]()` (annotations and bodies are lazily bound; the scope outlives the call; `__type_params__` is exposed), nor `type Alias = ...` statements with lazy value evaluation.
- **Why it matters:** A lexer that tokenizes `[T]` and a parser that accepts it produces a program that *looks* supported while its scoping is silently wrong. Lazily evaluated type-parameter scopes are precisely the kind of construct that erase-analysis and inlining must treat as a barrier.
- **Proposed correction:** Add a "type parameter scope" row to the `05` §3.1 resolution table and to §3.2 lowering obligations (scope creation, lazy binding, `__type_params__` publication, alias statement semantics, interaction with `from __future__ import annotations`); add it to the escape-barrier list in `03` §3.2 (`03:108`).
- **Acceptance criteria:** (1) `05` tables contain the row; (2) `03` §3.2 lists type-parameter scopes as a conservative-analysis trigger; (3) a C0 test set covers nested generics, aliases, and `__type_params__` pointing at the scoping rules; (4) the type-system document states whether type parameters participate in inference at all in v1.0.

---

## 5. Areas: Grammar correctness; AST and source mapping; gradual typing and inference

### 5.1 Grammar correctness and ambiguities

The extension grammar is small — three productions plus one amended production — which is the right instinct. The conflict table (`01:121–133`) is correct for the rows it lists: statement decorators and both keywords begin in syntax CPython rejects, and `@web` on a `def` is defended by ordinary name resolution. Four problems remain.

#### IR-01 — Statement decorators have two incompatible runtime models and no lowering contract

- **Severity:** Critical
- **Affected documents:** `docs/spec/01-lexical-and-grammar.md` (§5.3), `docs/spec/05-compiler-pipeline.md` (§3.2 rows Decorator and Class definition), `docs/spec/06-builtins.md` (§1, §2, §4, §12), `docs/spec/grammar-extensions.ebnf`.
- **Technical problem:** `01` §5.3 defines **two** mechanisms for the same syntactic form and never states which directives use which:
  - *execution decorators* — decorator expressions are evaluated top to bottom, the resulting context managers are entered top to bottom and exited bottom to top, equivalent to `with outer, inner:` (`01:155–170`);
  - *value decorators* — the right-hand side is evaluated first, decorators are applied bottom-up to the value, then the final value is assigned, so `@a @b x = value` means `x = a(b(value))` (`01:172`).

  The placement matrix never assigns a directive to a model. `@database` on an assignment is a value decorator (`06` §12 shows `db = database(connect(...))` as its `.py` equivalent), but `@web` on `def` retains Python decorator semantics while *also* registering a route (`01:179`), `@display` on a `for` loop is an execution wrapper, `@test` on `async def` registers with a runner, and `@ui` "marks a function returning a widget tree" while `nyxo run` "mounts it when it is the entry UI" (`06` §8.2) — three mutually different relationships between the decorator, the decorated object, and the runtime.

  Compounding this, `05` §3.2's lowering table gives one line for all decorators — "evaluate decorator expressions top-down, apply bottom-up; statement decorators lower to context-manager entry/exit or value application per 06" — which defers the decision back to the document that does not make it. The combination is under-determined at every layer:
  1. **Timing.** For a value decorator on an assignment target that is not yet bound, the RHS is evaluated before the decorator is applied (`01:172`), which differs from function decorators (applied after the object exists) in evaluation order and in exception attribution.
  2. **Scope.** A context-manager wrapper introduces a new control-flow region with its own exception handling (`01:170`), so `return`/`break`/`continue`/`yield` inside a decorated statement must be lowered through it — behavior the grammar does not even permit today (GR-01).
  3. **Directive enforcement.** `01:176` restricts extended statements to built-in directives, yet `01:235` requires that compiler behavior depend on **runtime identity** of the directive object. Those two rules are reconcilable only if the parser/lowering records the *unresolved* directive expression and the runtime performs both identity checking and application — a design neither document states.
  4. **Interaction with `05` §3.2's class/function paths.** `@web` and `@test` need the decorated function object *plus* side effects (route table, test registry); `@display` needs a wrapper *without* changing the callable's identity or `__name__` (or the spec must say it does).
- **Why it matters:** Statement decorators are the syntax on which the entire "integrated built-in features" value proposition rests — every IntegratedService feature the brief asks for is reached through one. If their lowering is ambiguous, then either (a) lowering is implemented per-directive inside the compiler, which contradicts the identity/shadowing rule and the "no directive is implemented by rewriting Python semantics" statement (`05:100`); or (b) lowering is generic and each directive re-implements its own convention at runtime, producing inconsistent evaluation order across `@display`, `@database` and `@web`. Both outcomes require a rewrite once users depend on them. This is the highest-risk semantic gap in the specification.
- **Proposed correction:** Add a normative "directive application model" section to `01` §5.3 (and an ADR-0010) that: (1) classifies every directive in `06` as **value**, **execution**, **registration**, or **metadata**, in one table; (2) fixes evaluation order for each class and forbids mixing classes on one statement; (3) defines the runtime protocol each class uses (a context-manager protocol with a documented `__enter__` return convention; a value protocol `f(value) -> value`; a registration protocol that returns the function unchanged; a metadata protocol that sets attributes only); (4) states that the parser records directive expressions unresolved and that resolution/identity checking happens at the HIR boundary, with the rule for what happens when the name is rebound between parse and execution; (5) requires wrapper-created callables to preserve `__name__`, `__qualname__`, `__module__`, `__doc__`, and `__wrapped__`.
- **Acceptance criteria:** (1) the classification table exists with one row per directive and no directive unassigned; (2) a test per directive proves evaluation order, exception propagation, and identity of the resulting callable; (3) `@display` wrapper preserves introspection attributes (`inspect.signature` equality); (4) no directive's semantics are implemented by compiler rewriting — proven by a test where the directive name is shadowed and the generic path is taken; (5) the `05` §3.2 row links to the new normative section instead of deferring to `06`.

#### GR-01 — `extended_decorated_stmt` does not match the documented directive placement matrix

- **Severity:** High
- **Affected documents:** `docs/spec/grammar-extensions.ebnf` (lines 87–99), `docs/spec/01-lexical-and-grammar.md` (§5.1, §5.2, §5.3), `docs/spec/06-builtins.md` (§2, §4).
- **Technical problem:** The EBNF allows exactly eight alternatives: `assignment`, `expression_stmt`, `if_stmt`, `while_stmt`, `for_stmt`, `try_stmt`, `with_stmt`, `match_stmt`. The prose in `01` §5.3 additionally asserts that *execution-decorated* statements may contain `return`, `break`, and `continue` "following the same legality rules as inside a `with` block" (`01:178`) — which is meaningless unless `return_stmt`, `raise_stmt`, `break_stmt`, `continue_stmt`, `pass_stmt`, `del_stmt`, `assert_stmt` and `global`/`nonlocal` statements can themselves be decorated (otherwise there is nothing to put them *inside* except an `if`). The same omission recurs where the document writes decorator placement examples in `06` (e.g. `@display` on an `assert` or `@database` on `del`). Additionally, the EBNF has no alternative for a *decorated statement nested inside another statement*, so `@display
if x:
    @display
    print(1)` cannot be derived: `if_stmt`'s suites are `simple_stmts`/`statements`, and `statements` derives from `stmt`, not from `decorated`.
- **Why it matters:** This is the difference between a grammar that can generate the language and one that cannot. A parser author will either extend the grammar ad hoc (creating an unlisted extension surface) or reject valid documented programs. Both outcomes violate the "authoritative delta" claim in `01:113` and leave the negative-dialect tests (`01` §9.3) unable to enumerate what to reject.
- **Proposed correction:** Extend `extended_decorated_stmt` to the complete set of statements permitted by the placement matrix (adding `return_stmt`, `raise_stmt`, `break_stmt`, `continue_stmt`, `del_stmt`, `assert_stmt`, `pass_stmt`, and `global_stmt`/`nonlocal_stmt` if `06` allows them); add a `statements ::= statement+`-style integration point stating explicitly that `decorated` may appear wherever `stmt` may appear inside a suite; and publish the resulting placement matrix as a table in `06` mapping each directive to the statement kinds it accepts and rejects.
- **Acceptance criteria:** (1) `grammar-extensions.ebnf` derives every example in `01` §5.3 and every decorator example in `06`; (2) a table in `06` lists directive × statement-kind placement with a test per cell; (3) nested decorated statements parse in both dialects (accept in `nyxo`, `SyntaxError` in `python`); (4) the validator checks that every production referenced in the placement table exists in the EBNF.

#### GR-02 — `train` and `call` require unbounded lookahead that the EBNF cannot express

- **Severity:** High
- **Affected documents:** `docs/spec/grammar-extensions.ebnf` (lines 28–57), `docs/spec/01-lexical-and-grammar.md` (§4.1, §5.3, §5.4), `docs/spec/07-ai-engine.md` (§1).
- **Technical problem:** Both productions are ambiguous with valid Python in ways that depend on *what follows several tokens later*. `train model` is fine, but `train` is also a legal name, so `train(x)` is a call; `train.m` is an attribute; `train = 1` is an assignment. `train model with {...}` additionally puts a keyword-like `with` after a name, which CPython would parse as an expression followed by a compound statement. Likewise `capability_expr ::= 'call' call` is claimed to be usable "wherever a named_expression is accepted" (`ebnf:14–15`), but `named_expression` appears inside argument lists, subscripts, comprehensions, and comparison chains, where `call` is overwhelmingly used as an *argument name*: `f(call=x)`, `d[call]`, `f(call, other)`, `sorted(items, key=call)` all become ambiguous with a `call` capability expression, and the disambiguation rule differs per context. The EBNF states neither a resolution rule nor a maximal-munch/backtracking semantics, and the parser strategy (`01:97–105`) only says "hand-written recursive descent", where unbounded backtracking is a documented performance trap (`01` §9.8 demands linear time).
- **Why it matters:** Ambiguity in a *superset* grammar is the single highest-risk defect class: an ambiguity that resolves differently from CPython silently changes an existing program's meaning (violating P1/P2 at once). It also cannot be fuzz-tested reliably, because the fuzzer needs a normative answer.
- **Proposed correction:** Specify recognition as an explicit, context-free *disambiguation algorithm*: for `train`, require the token sequence `NAME 'train' NAME ( 'with' <expr> )? NEWLINE` at a statement position, and state that `train` is only a soft keyword when followed by a `NAME` that is followed by NEWLINE or the keyword `with`; for `call`, restrict `capability_expr` to argument/value positions where an expression is expected *and* the following token is a `NAME` starting a call (dotted or not) — explicitly excluding keyword-argument positions (`NAME '=' expr`), and publish the exclusion list. Add the exact token sequences to `01` §5.3/§5.4 and give both a `NameError`-equivalent fallback rule when the pattern does not match.
- **Acceptance criteria:** (1) `01` contains the token-level recognition rule for both forms with an explicit list of contexts where the form is *not* recognized; (2) a conformance test asserts that every CPython-accepted program whose only NYXO-looking tokens are uses of `train`/`call` as names parses identically in both dialects; (3) a grammar-aware fuzz corpus exercises the near-miss sequences (`train model(`, `train = train`, `f(call=x)`, `call(x)`, `call`); (4) the parser's worst-case token lookahead is bounded and documented.

#### GR-03 — The grammar delta is not mechanically checkable

- **Severity:** Medium
- **Affected documents:** `docs/spec/grammar-extensions.ebnf` (header), `tools/validate_docs.py`, `docs/spec/10-roadmap.md` (§4 exit criteria).
- **Technical problem:** The delta is a commented *prose* file whose productions are not linked to a checked-in copy of CPython's `python.gram`. The validator only checks that productions are not duplicated and that referenced nonterminals are not undefined; it cannot verify that the extended `decorated` production is a superset of CPython's, that no removed alternative exists, or that the integration points listed in the header are complete. Meanwhile Phase 1's exit criterion 1 ("100% of the curated corpus parses") is the only evidence of parity.
- **Why it matters:** Qualitative parity checks are exactly what CPython's own PEG grammar avoids by being generated and diffed. A prose delta drifts silently; the first reliable detection is a Phase 1 test failure that nobody can attribute.
- **Proposed correction:** Add a checkable artifact: a build-time (or validator-time) extraction of the CPython 3.13 production list from a pinned `python.gram`, a machine-readable statement of the delta (`grammar-delta.toml`: productions added, productions *replaced* with the full prior body, integration points), and a CI check that each added production's first terminal cannot start a CPython production in the same context.
- **Acceptance criteria:** (1) the delta file references the pinned `python.gram` hash; (2) the validator reports added/replaced productions and fails on replaced-but-unrecorded ones; (3) Phase 1 exit criterion 1 references the delta check as a precondition; (4) the PSF attribution required by ADR-0008 is present in the delta file.

#### GR-04 — Unspecified lexer obligations

- **Severity:** Medium
- **Affected documents:** `docs/spec/01-lexical-and-grammar.md` (§2, §3), `docs/adr/0002`.
- **Technical problem:** `01` §2 covers encoding and newlines; §3 covers token classes at a summary level. The following 3.13-specific obligations that are *known* to be subtle are not mentioned: PEP 701 f-string rules (same-quote nesting, backslashes in replacement fields, comment handling inside multi-line replacement fields, and the `FSTRING_START/MIDDLE/END` token split that the EBNF already assumes); the removal of `<>`; `!=` handling; numeric literal underscores/ranges with error recovery ("invalid decimal literal" spans); soft keywords beyond `train`/`call` (`match`, `case`, `type`); the `type Alias = ...` statement's interaction with soft keywords; and the required behavior for `TabError` vs `IndentationError` (mentioned as `NYX1010` but without the categorical rule).
- **Why it matters:** These are the highest-density bug sites in *any* Python re-implementation and the cheapest to specify in a table. Their absence means the parser author derives rules from a local CPython installation by trial and error.
- **Proposed correction:** Add a normative "lexer obligations" table to `01` §2–§3 with one row per item above and the expected diagnostic code where applicable.
- **Acceptance criteria:** (1) the table exists with a test id per row; (2) `<>` is an explicit `NYX1xxx` diagnostic with a fix-it; (3) Python 3.13's f-string nesting forms all parse and are covered by parser tests; (4) `TabError`-vs-`IndentationError` rules are stated as a decision table.

### 5.2 AST and source mapping

#### AST-01 — One AST, two dialects, no provenance

- **Severity:** High
- **Affected documents:** `docs/spec/01-lexical-and-grammar.md` (§6 AST contract, §5), `docs/spec/08-cli-and-tooling.md` (§6 fmt, §17.1 LSP), `docs/spec/00-overview.md` (§4.5).
- **Technical problem:** `01` §6 lists `SourceFile` fields (path, text, newline-normalized text, line table, offset map, encoding, dialect) and enumerates AST node properties (stable IDs, byte spans, parent-independent construction). There is no node-level provenance indicating *why* an alternative was chosen. Two programs that differ only in dialect can legitimately produce structurally identical trees for a program that uses only common syntax, but for a program using extended syntax the tree contains nodes (decorated statement, `train`, `capability_expr`) that have no `.py` rendering at all. Meanwhile `08` §6 promises `nyxo fmt` round-trips NYXO-only syntax and `08` §17.1 promises rename and safe code actions. When a `.nyx` file uses `@database` on an assignment, the formatter must not "helpfully" rewrite it into the `.py` equivalent (`06:596–608`), and a rename must not touch a directive name it merely resolved.
- **Why it matters:** This is a correctness constraint on the *tooling*, not cosmetics: a formatter that normalizes dialect is a data-loss bug in CI for users, and a rename that rewrites `web` when it is a user function corrupts code. Both are discovered late, in the editor, by users.
- **Proposed correction:** Add to `01` §6: (a) every node records the production/alternative that produced it and whether the construct is dialect-extended; (b) tokens and nodes carry the *dialect* they were parsed under plus a `maximal_rendering` classification (`both`, `nyx-only`, `py-only`); (c) a normative statement that the formatter preserves dialect-extended constructs byte-for-byte-except-whitespace and never substitutes `06` §12 equivalents; (d) rename/code-action rules only apply to nodes whose resolved binding is a user symbol.
- **Acceptance criteria:** (1) the AST contract lists provenance and dialect fields; (2) formatter round-trip tests run on `.nyx` files containing every directive form in `06`, asserting AST equality modulo spans; (3) a rename test proves directive names are untouched; (4) LSP code actions never convert syntax between dialects.

#### AST-02 — Source-map omissions

- **Severity:** Medium
- **Affected documents:** `docs/spec/01-lexical-and-grammar.md` (§6), `docs/spec/08-cli-and-tooling.md` (§17.1), `docs/spec/05-compiler-pipeline.md` (§9 debug info).
- **Technical problem:** The contract mandates byte spans for nodes and trivia for formatting. It does not say: how f-string replacement fields are mapped (an f-string has one AST node but *n* sub-expressions whose spans live inside the string literal, plus implicit concatenation and nested quotes); who owns a comment that sits between two nodes (trailing trivia vs leading trivia — a classic formatter divergence); how synthetic nodes introduced by lowering behave for *diagnostics* (a `NYX2xxx` error on a desugared comprehension must point at a span in the original source); or how line/column maps survive non-UTF-8 source encodings.
- **Why it matters:** These are precisely the mapping questions that produce wrong squiggles in the editor and non-idempotent formatting. They are cheap to decide now and politically expensive to change after users see edits.
- **Proposed correction:** Extend `01` §6 with: replacement-field mapping rule; trivia ownership rule (leading trivia belongs to the following node except the first line of a block); a `synthetic` origin chain required for diagnostics; and the encoding-to-offset derivation table.
- **Acceptance criteria:** (1) §6 contains all four; (2) formatter idempotence tests cover comments in every inter-node position; (3) a test proves a diagnostic on a lowered `match` case guard points into the original source; (4) astral-plane and non-UTF-8 sources are covered.

#### AST-03 — `SourceFile` stores both raw and normalized text without a canonicality rule

- **Severity:** Low
- **Affected documents:** `docs/spec/01-lexical-and-grammar.md` (§2, §6).
- **Technical problem:** `SourceFile` carries `text` and `normalized-newline text`, and byte spans are "authoritative". It is not stated which buffer spans index (raw or normalized) nor how a formatter writes back (preserving CRLF on Windows? normalizing?).
- **Why it matters:** Ambiguity here produces off-by-one spans on Windows files — a bug class that is invisible on CI where files are written with `\n`.
- **Proposed correction:** State that spans index the *normalized* buffer, that an offset map converts to raw bytes, and that the formatter preserves the detected newline style unless `--newline=` overrides it.
- **Acceptance criteria:** (1) the rule is written; (2) tests run on CRLF and mixed-newline fixtures; (3) `nyxo fmt` output diff is empty on already-formatted CRLF files.

### 5.3 Gradual typing and inference

#### TYPE-01 — Guard state has no representation, ownership, or cost model

- **Severity:** High
- **Affected documents:** `docs/spec/03-type-system.md` (§3.1, §4), `docs/spec/05-compiler-pipeline.md` (§3.3, §4, §8), `docs/spec/04-runtime-and-memory.md` (§3).
- **Technical problem:** `03` §4 lists nine guard kinds and what invalidates each, plus a table of deopt MUSTs. What is missing is the *object* being described: Are guards identity-checked pointer comparisons against a symbolized global, integer equality against a version counter, or tagged bits in the `Value`? Who owns the version counters (per class, per module, per instance-shape), where do they live, are they monotonic, and what is the cost per mutation? How does a guard survive AOT (symbol relocation) and the code cache (version keying)? How many guards may a function allocate before tier-up is refused? These determine the calling convention, the MIR representation, and the invalidation trampoline design simultaneously.
- **Why it matters:** Guards are the interface between the type system, the object model, and the JIT. If the representation is chosen implicitly by the first implementer, Tier 2 (and possibly Tier 1) will be rebuilt around it. It is also the mechanism on which the entire "optimization on/off equivalence" gate (`10:138`) rests.
- **Proposed correction:** Add a "guard representation" section to `03` §4 specifying: guard kinds as a closed enum, their encoding in MIR, the counter objects (class version, module version, attribute/shape version, function identity), monotonicity, storage (symbolized, relocatable), and the invalidation protocol (trampoline vs deopt-patch vs GC-rooted indirection). Cross-link from `05` §4.1 and §8.
- **Acceptance criteria:** (1) the section exists with an encoding table; (2) MIR's guard operations are listed with their verification rules; (3) a conformance test demonstrates monkeypatching, `setattr` on a class, `__slots__` insertion, and module reload all invalidate within one call; (4) the cost of a version bump is stated in operations (e.g. "one decrement plus a monotonic write").

#### TYPE-02 — "Proven types" rest on an unspecified dataflow analysis

- **Severity:** Medium
- **Affected documents:** `docs/spec/03-type-system.md` (§3, §3.2), `docs/spec/09-performance-and-benchmarks.md` (§3.2), `docs/spec/05-compiler-pipeline.md` (§6.1).
- **Technical problem:** The performance envelope promises typed numeric kernels "within 1.5× of C++ -O3" (`09:242`) on programs whose types are *proven*, and `03` §3.3 permits specialization from annotations only under proven call sites, runtime guards, or an explicit contract. The analysis that establishes "proven" is described as flow-sensitive inference over SSA with union narrowing — but with no statement about fixed-point convergence bounds, budget, incremental recomputation on edit, behavior across module boundaries, or what happens when a function is exported and re-imported. Without that, "proven" is a claim the implementation cannot defend, and every strict-mode error is contestable.
- **Why it matters:** The typed-kernel target is one of the few *quantitative* promises in the spec; if the analysis is conservative or slow, the target fails and the failure is attributed to codegen rather than to the analysis.
- **Proposed correction:** State the analysis contract: algorithm class, worst-case bound, deterministic iteration order (needed for reproducible diagnostics), per-function budget with a fallback to `Dynamic`, and a required "why not proven" explanation attached to every specialization refusal (which `@speed` reporting can surface).
- **Acceptance criteria:** (1) the contract is written in `03` §3; (2) `--report=optimizations` emits the reason string for both applied and refused specializations; (3) a benchmark shows analysis time is proportional to function size and does not regress Tier 1 latency; (4) strict mode diagnostics cite the analysis step that failed.

#### TYPE-03 — The soundness policy does not define the proof boundary

- **Severity:** Medium
- **Affected documents:** `docs/spec/03-type-system.md` (§9), `docs/spec/05-compiler-pipeline.md` (§11).
- **Technical problem:** `03` §9.2 says analysis code has no `unsafe` access to Python objects because it operates on IR; the runtime and codegen are the only places `unsafe` is allowed. But `@parallel`'s race-free certificate (`06:406–417`) and escape analysis (`03` §6) are *soundness-critical proofs*: a wrong certificate is a data race, and a wrong escape proof is a use-after-free or a badly timed `__del__`. There is no statement of which components are in the trusted proof boundary, nor of the verification (differential, Miri, fuzzing) each requires.
- **Why it matters:** In every production compiler the trusted boundary is explicit, because that is the set of components a bug in which produces *silent* miscompilation rather than a crash. Here it is implicit and split across three documents.
- **Proposed correction:** Add a trusted-boundary table to `03` §9 or `05` §11: component, invariant it establishes, what depends on it, and the mandatory verification (property tests, differential runs, sanitizer/Miri, fuzz budget). Require that any change to a trusted component triggers the full optimization-equivalence suite.
- **Acceptance criteria:** (1) the table exists; (2) CI enforces the extra suite on trusted-boundary paths; (3) each entry names its failure mode if the invariant is violated; (4) the security review in Phase 3 covers the table.

---

## 6. Areas: Runtime object model; reference counting and cycle collection

### 6.1 Evaluation

The memory model is the most defensible architectural bet in the document set: non-moving objects make `id`, weakrefs, and native handles work without pinning; no NaN boxing keeps float identity; RC plus a precise cycle collector matches the finalization behavior real Python programs depend on. The `Value` immediate-with-overflow-tag algorithm for arbitrary-precision integers is elegant and correct as described. The weaknesses are all *unspecified* rather than *wrong*: there is no size budget, no layout ADR, no collector scheduling model, and no refcount policy beyond "saturate".

#### RT-01 — No object-layout ADR and no size budget

- **Severity:** High
- **Affected documents:** `docs/spec/04-runtime-and-memory.md` (§2.2, §3), `docs/adr/0004-memory-model-refcount-cycle-gc.md`, `docs/spec/03-type-system.md` (§2), `docs/spec/09-performance-and-benchmarks.md` (§10.1).
- **Technical problem:** ADR-0004 fixes the `Value` at 16 bytes and forbids NaN boxing, but no document fixes: the object header size (the spec says "header" without a layout — type pointer, flags, refcount width, GC bits, weakref list head); the per-type layouts for instances beyond the "three layouts" note in `04` §3; the tag space budget (how many immediate tags remain for future types such as interned small strings or symbols); the alignment/hash caching policy for containers; or whether `Value` tags overlap with GC marking bits. The benchmark envelope simultaneously promises "peak RSS ≤ 2× CPython" on the object-heavy suite (`09:247`) — while a 16-byte `Value` alone is 2× a CPython local slot and every boxed object carries a header.
- **Why it matters:** Header layout and tag space are the least reversible decisions in a runtime. Changing a header size after the code cache, AOT layout, stack maps, and native module ABI exist is a rewrite. The RSS target as stated is arithmetically hard to hit with 16-byte values and boxed small objects, and the document does not acknowledge the tension.
- **Proposed correction:** Add ADR-0011 (object layout and tag budget) containing: the exact header field layout with widths and ordering, the `Value` tag enumeration with at least one reserved range, the container layouts, the alignment workaround for `u64` payloads (see RT-03), and an RSS estimate per object size class. Revise the `09` §10.1 RSS row to state the size classes that dominate and the assumed overhead, or split the target by workload.
- **Acceptance criteria:** (1) ADR-0011 exists with a normative layout table; (2) `04` §2.2 references it and removes the "depending on implementation" hedge; (3) the MIR/codegen documents reference the header offsets symbolically; (4) `09` re-states the RSS target with an explicit overhead assumption and a statement of what would falsify it.

#### RT-02 — Precise, non-interruptible cycle collection has no scheduling model

- **Severity:** High
- **Affected documents:** `docs/spec/04-runtime-and-memory.md` (§4.2, §4.3, §10.1), `docs/adr/0007-concurrency-single-threaded-semantics.md`.
- **Technical problem:** `04` §4.2 says the collector is "stop-the-world with a threshold" and that incremental/generational collection is a later performance project. `04` §4.3 requires precise roots at every safepoint. Nowhere is it stated: on which thread collection runs (the execution-lock holder? the allocating thread?), whether collection can be triggered inside an allocation while an arbitrary object's `__del__` is running, what happens to *other* interpreter instances (process model) or subinterpreters, whether a collection can run inside a native extension that holds borrowed pointers, or how a collection interacts with `fork()` (child has copied refcounts and copied roots), `exec`/module teardown at shutdown (`04` §4.5 says best-effort), and signal handlers. The phrase "stop-the-world" is used, but the world is defined nowhere (one interpreter? all threads? all workers?).
- **Why it matters:** Cycle collection is the component with the highest ratio of "specified behavior" to "specified mechanism" in the whole document, and it is exactly where production implementations die: Python's own GC has a documented scheduling contract, a `gc.collect()` trigger point, and a shutdown protocol. Without one, `gc.disable()` + long-running daemons will leak and OOM, and developers will see nondeterministic pauses inside unrelated code.
- **Proposed correction:** Add a "collector scheduling" subsection specifying: the trigger points (allocation watermarks, `gc.collect()`, explicit thresholds), the lock protocol (collection happens under the execution lock; blocking-collection forbidden inside finalizers), re-entrancy rules (collection requested during collection is deferred), `fork()` policy (the child resets thresholds and treats copied roots as live), shutdown protocol, and the interaction with `@parallel` worker processes.
- **Acceptance criteria:** (1) the subsection exists with a state machine for collection requests; (2) GC torture tests cover allocation-during-collection, finalizer-triggered allocation, `fork` in the middle of a cycle, and `gc.disable()` leak detection via a bounded-memory test; (3) a documented guarantee (e.g. "collection runs only while no other Python code is executing under the lock") appears in `04` and D-10 of `02`; (4) the benchmark methodology includes a pause-time metric for the object-heavy suite.

#### RT-03 — Reference-count policy beyond "saturate" is unspecified

- **Severity:** Medium
- **Affected documents:** `docs/spec/04-runtime-and-memory.md` (§4.1, §4.4), `docs/spec/05-compiler-pipeline.md` (§6.2), `docs/adr/0007`.
- **Technical problem:** `04` §4.1 selects a `u32` saturating count with a debug shadow counter; §4.4 describes per-thread arenas "protected by the execution lock". Three consequences are left open: (i) saturation at `u32::MAX` makes objects permanently immortal — the model must say whether that is `MemoryError`, a documented D2, or impossible by construction; (ii) three-word-codegen subtlety — because `Value` is `tag:8 | aux:8 | payload:64` (ADR-0004), a refcount `u32` immediately precedes a `u64` payload, causing 4 bytes of padding per object (size/alignment, relevant to RT-01); (iii) "per-thread arenas" combined with ``thread``-local reservation for Tier 1 is not defined: a per-thread arena under a global lock still requires cross-thread free handling when the final decrement happens on another thread.
- **Why it matters:** Immortal objects are a silent memory leak; a per-thread arena model in a GIL-equivalent runtime is either a contradiction or an unstated global allocator with thread caches. Both are cheap to state and expensive to retrofit.
- **Proposed correction:** State the refcount failure policy explicitly (recommend: saturating count is a documented D2 limit; debug builds panic; leak accounting recorded under `--report=memory`), add the header-ordering requirement to ADR-0011, and replace "per-thread arenas" with a concrete allocator statement (thread-local caches over a global arena set, cross-thread frees deferred to a queue drained at safepoints).
- **Acceptance criteria:** (1) the policy is in `04` §4.1 with a matching D-entry in `02`; (2) ADR-0011 records the field ordering; (3) `04` §4.4 names the allocator model and its reclamation path; (4) `--report=memory` lists arena/queue statistics.

---

## 7. Areas: Cranelift and LLVM integration; tiered execution and deoptimization

### 7.1 Evaluation

The four-path design (ADR-0003) is well motivated and the alternatives table is honest about the costs. Deoptimization MUSTs (`03:136–141`, `05:285`) are correctly stated. Two things are wrong at the *architecture* level rather than the detail level: the specification makes Tier 1 — the baseline JIT through which every hot function and every deopt fallback passes — the most correctness-critical component in the system while giving it two bullet points of design; and it assumes that the two backends can both honour the same rooting protocol without checking that the cheaper backend can express it.

#### JIT-01 — The Cranelift rooting/safepoint assumption is unverified

- **Severity:** High
- **Affected documents:** `docs/spec/05-compiler-pipeline.md` (§2, §5.2), `docs/spec/04-runtime-and-memory.md` (§4.3), `docs/adr/0003-tiered-execution.md`.
- **Technical problem:** `05:65` says "generated code is checked by the same stack-map/deopt protocol as LLVM" and ADR-0003 assigns Tier 1 to Cranelift. However, Cranelift's *documented stable* facility for exact, LLVM-style statepoint root sets is narrower than LLVM's: it provides stack maps and exception/`OutgoingArg`-style safepoint metadata, but it does not offer the value-based statepoint machinery (explicit list of live managed references passed to the GC) that `04` §4.3 requires for precise, non-conservative collection. The specification nowhere states how Tier 1 satisfies precise rooting — via spill-all-at-call safepoints, a register-shadow stack, or a per-frame root slice rebuilt in Rust — nor what happens if none is decorative. This is a load-bearing platform assumption recorded as a passing phrase.
- **Why it matters:** If the assume-my-spill-slots-are-exact approach is wrong, Tier 1 is not merely slower — it silently retains dead objects or frees live ones. The fix is architectural: it changes the calling convention, the interrupt protocol, and the deopt entry. Discovering it during Phase 4 invalidates the Phase 5 GC work.
- **Proposed correction:** Replace the sentence in `05` §2 with a verification spike as an explicit Phase 1 (not Phase 4) deliverable: "compile a function with live managed references, at a safepoint, and prove to the collector that the root set is exact" using the pinned Cranelift version. If the spill strategy is insufficient, adopt either a register-shadow root table (a Rust-side shadow stack pushed/popped at frame entry/exit) or the LLVM statepoint approach for both backends, and record the choice as an amendment to ADR-0003/ADR-0011.
- **Acceptance criteria:** (1) a spike document with measured results exists before Tier 1 is written; (2) `05` §5.2 names the root protocol for Tier 1 explicitly; (3) a test triggers allocation inside a Tier 1 frame holding the last reference to an object and proves collection neither frees nor retains it; (4) ADR-0003 records the verification and the fallback.

#### JIT-02 — Tier 1 is under-specified relative to Tier 2

- **Severity:** High
- **Affected documents:** `docs/spec/05-compiler-pipeline.md` (§5.2, §5.5), `docs/adr/0003`.
- **Technical problem:** Tier 2 receives eleven bullets of behavior (§5.3) and Tier 1 receives six short ones (§5.2) that mostly restate MIR. Missing from Tier 1's contract: what "generic runtime helpers" are (and their ABI: hidden context, error-status return, who owns temporaries), whether inline caches are emitted or only invoked, whether line tables are always emitted (needed for tracebacks and deopt), whether Tier 1 is *allowed* to fail to compile (what happens on Cranelift OOM or unsupported construct — permanent Tier 0? partial compilation? abort?), whether Tier 1 code can be partially deoptimized, and how Tier 1 interacts with the stack map of a Tier 0 caller (cross-tier frames).
- **Why it matters:** Most Python code in production never reaches Tier 2; Tier 1 is where the project's dynamic-code performance claim is actually settled. A baseline JIT without an explicit helper ABI and failure mode produces a second, divergent calling convention that Tier 2 must then accommodate.
- **Proposed correction:** Expand §5.2 to a first-class section with: helper ABI, inline-cache protocol, mandatory line tables, compile-failure policy (fixed: stay Tier 0, record reason, no partial codegen), cross-tier frame rules, memory accounting for code, and the `--jit=baseline` determinism guarantee.
- **Acceptance criteria:** (1) the expanded section exists; (2) Tier 1 compile-failure paths are tested (forced OOM, unsupported construct) and never produce incorrect behavior; (3) tracebacks and `sys.settrace` line events work identically from Tier 1; (4) an ABI document lists every helper with its signature and ownership rules.

#### JIT-03 — Safepoint obligations are incomplete and one is unimplementable as written

- **Severity:** High
- **Affected documents:** `docs/spec/04-runtime-and-memory.md` (§4.3, §4.4, §10.1), `docs/spec/05-compiler-pipeline.md` (§4.2, §6.3), `docs/spec/03-type-system.md` (§5).
- **Technical problem:** `04:132` mandates safepoints at "calls, allocation points, backward branches, and loop back-edges". But the effects model (`03` §5) allows `io(filesystem)`, `block(io)`, `block(lock)`, and `sleep`; ADR-0007 requires the execution lock to be released around blocking calls; `04` §4.4 says "allocation failure raises `MemoryError` at a safepoint"; and `04` §10.1 says signals are delivered "at safepoints". Four obligations are missing: (a) **allocation points are every implicit allocation** (every concatenation, every `str()` call, every list append), so the stated safepoint set is far denser than the document implies — and Tier 1's target latency depends on it; (b) **signals** are asynchronous and cannot be delivered only at compiler-chosen safepoints if a long-running native loop exists; the async-signal protocol (a handler that only sets a flag vs one that must run Python code) is unstated; (c) **blocking calls** must interact with the collector: a sleeping thread holds no lock, but it *holds references*, so the root set must be readable for a thread that is not executing generated code; (d) `MemoryError` at a safepoint conflates two things — allocation failure is detected in the allocator, and then "at a safepoint" either means the allocator cannot raise (so who raises?) or that the failure is deferred to the next safepoint (which is unimplementable, because the failing operation must produce the value *now*).
- **Why it matters:** (b) and (c) are correctness and liveness issues; (d) is an internal contradiction between two normative statements in the same document. Each is individually small but jointly they decide whether the runtime can have a working thread/async model.
- **Proposed correction:** Rewrite `04` §4.3 as four explicit tables: safepoint classes with their placement rules; signal delivery protocol (async handler → pending flag → poll at check points, with a guaranteed poll at each bytecode boundary in Tier 0 and each back-edge in Tier 1/2); blocking-call protocol (lock release, root set publish, wake-up path); allocation-failure protocol (`MemoryError` raised by the allocating operation, never deferred; the "safepoint" language removed or clarified to mean "a point where the allocator may fail cleanly").
- **Acceptance criteria:** (1) the tables exist; (2) a test delivers a signal while Tier 1 code runs a tight loop and proves the handler eventually runs; (3) a GC test collects while another thread sleeps in a released-lock call and proves the sleeping thread's roots are respected; (4) `--memory-limit` produces a catchable `MemoryError` whose traceback points at the allocating line; (5) the text contains no normative sentence asserting both "fail at safepoint" and "allocator raises".

#### TD-01 — Tiering decision framework is not documented

- **Severity:** Medium
- **Affected documents:** `docs/spec/05-compiler-pipeline.md` (§5.5), `docs/spec/09-performance-and-benchmarks.md` (§3.5, §12).
- **Technical problem:** The policy table gives events but not the *decision function*: compile-cost estimate vs. predicted gain, per-function budget, global compile-queue backpressure, hysteresis to avoid flip-flopping between tiers, instrumentation overhead (counters), how `--opt` levels map to tier enablement, and what happens when the compile queue is saturated while a benchmark runs. `09` §3.5 requires reporting "JIT compile latency per function (median/p95)" and "code-cache size", which presupposes these decisions.
- **Why it matters:** Tiering policy is user-visible: it decides whether a server's first 300 requests are slow, whether a CLI tool ever compiles anything, and whether benchmark numbers are reproducible. It is also the easiest place to accidentally violate the "no benchmark-specific special cases" rule.
- **Proposed correction:** Add a "tiering decision" subsection with the counter layout, thresholds' meaning in work units (not wall time, to stay reproducible), hysteresis (N consecutive observations), queue policy, and a hard rule that thresholds are identical for all programs (no per-benchmark tuning).
- **Acceptance criteria:** (1) the subsection exists; (2) thresholds are recorded in every benchmark manifest; (3) a test proves `--jit=off` and `--jit=baseline` produce identical results (only speed differs); (4) the compile queue behaves deterministically under parallelism.

#### TD-02 — Deopt tables need a versioned format contract (AOT + fallback)

- **Severity:** Medium
- **Affected documents:** `docs/spec/05-compiler-pipeline.md` (§5.4, §8, §10.1), `docs/spec/04-runtime-and-memory.md` (§9.2), `docs/spec/08-cli-and-tooling.md` (§4).
- **Technical problem:** AOT builds embed "Tier 1/Tier 0 fallbacks" (`05:188`) and dynamic imports run in the embedded interpreter, which means an AOT artifact must contain, in serialized form: MIR or bytecode, deopt tables (native PC → source position, live values, frame state, handler targets), stack maps, and the code-cache key. `05` §10.1 specifies cache keys are content-hashed and versioned; §8 specifies the deopt table's *contents* but not its *encoding*; and no document states a compatibility guarantee for deopt tables across compiler versions, nor whether an AOT artifact may be recompiled incrementally at runtime. Without that contract, the interaction between AOT binaries and the JIT cache is undefined, and the Phase 3 exit criterion "no LLVM at runtime" is verified only for the static subset.
- **Why it matters:** The deopt table is the interface between compiled artifacts and the interpreter. If its encoding is informal, AOT becomes either non-incremental or version-brittle, and the `--reproducible` guarantee cannot extend to it.
- **Proposed correction:** Specify a versioned binary format for deopt metadata and stack maps (schema, endianness, alignment, section names, version field), require AOT artifacts to carry it, state the compatibility rule (metadata version bump invalidates caches exactly like compiler-version bump), and require the reproducibility test in `05` §10.2 to cover compiled artifact bytes.
- **Acceptance criteria:** (1) the format is documented with a schema; (2) fuzzing includes corrupted deopt metadata; (3) an AOT binary run after a compiler upgrade either works or reports a precise incompatibility; (4) double-build comparison includes the metadata sections.

---

## 8. Areas: Python standard-library compatibility; concurrency and parallel execution

### 8.1 Standard library

#### COMPAT-01 — The L2 "Must ship" matrix is wider than the phases that deliver it

- **Severity:** High
- **Affected documents:** `docs/spec/02-python-compatibility.md` (§8), `docs/spec/10-roadmap.md` (§9 Phase 6), `docs/spec/requirements-traceability.yaml`.
- **Technical problem:** The "Must ship" tier (`02:215`) names 45 modules including `ssl`, `socket`, `asyncio`, `subprocess`, `http`, `threading`, `hashlib`/`hmac`/`secrets`, `struct`, `pickle` (subset), `re`, `datetime`, `dataclasses`, and `typing`. Phase 5 delivers the *language* runtime (classes, generators, async, threads, imports); Phase 6 is the only phase that delivers stdlib breadth, and its exit criteria additionally demand "15 pure-Python packages work" and "C0/C1 conformance". Each of `ssl`, `socket`, `asyncio`, `re`, `datetime`, and `threading` is individually a multi-person, multi-month project in any implementation.
- **Why it matters:** The "Must ship" label is a release gate. If it is aspirational, the Phase 6 gate either silently shrinks or slips indefinitely — exactly the failure mode the risk register calls "scope exceeds a small team" (`10:318`). Shrinking the list publicly after the fact reads as a redefinition of "Python-compatible".
- **Proposed correction:** Split the list into three tiers with independent gates: `M1` (Phases 5.5/6) the modules pure-Python packages actually need (`sys`, `builtins`, `types`, `operator`, `collections`, `itertools`, `functools`, `math`, `io`, `os`, `pathlib`, `json`, `re`, `datetime`, `time`, `random`, `string`, `textwrap`, `traceback`, `warnings`, `contextlib`, `dataclasses`, `typing` runtime subset, `abc`, `enum`, `copy`, `logging`); `M2` (Phase 7) network, crypto, subprocess, `asyncio` subset; `M3` (Phase 9) the rest. Attach an effort class (High/Medium/Low) per module.
- **Acceptance criteria:** (1) the matrix has tier and effort columns; (2) `10` Phase 6 exit criteria reference `M1` directly; (3) traceability rows for L2 enumerate their tier; (4) no module is marked *Supported* without a listed conformance suite.

#### COMPAT-02 — Subset boundaries for `pickle`, `multiprocessing`, `ssl`, and `asyncio` are unstated

- **Severity:** Medium
- **Affected documents:** `docs/spec/02-python-compatibility.md` (§7 D-18–D-20, §8), `docs/spec/04-runtime-and-memory.md` (§8, §10.3), `docs/spec/06-builtins.md` (§6.3).
- **Technical problem:** D-18 promises a "planned subset" of `pickle` "with cross-implementation loading tested separately"; D-19 promises spawn-first `multiprocessing`; D-20 promises a public `asyncio` subset; `04` §9.2 forbids reading CPython `.pyc`, so pickling classes and functions must encode module plus calling conventions NYXO controls. The documents never say which pickle protocols are in scope, which object kinds are picklable, whether CPython-to-NYXO pickle interop is a v1.0 gate, which `asyncio` symbols are public, or how `multiprocessing` relates to the `@parallel` worker pool — two separate process models with two serializers.
- **Why it matters:** Subset boundaries are the difference between "partial module" and "works until it doesn't". A user who pickles across implementations discovers the boundary in production, and two process pools with two serialization formats is avoidable duplication.
- **Proposed correction:** Add a per-module "subset contract" table (public names, excluded names with `NotImplementedError` messages, interoperability statement); make `@parallel` reuse the `multiprocessing` spawn machinery and serializer; make pickle interop an explicit Phase 10 research item with a measured compatibility percentage.
- **Acceptance criteria:** (1) tables exist for `pickle`, `multiprocessing`, `ssl`, `asyncio`, `inspect`, `typing`; (2) each excluded name raises naming this section; (3) `@parallel` and `multiprocessing` share one serializer with one test suite; (4) D-18 states the current interop result verbatim in every release note.

### 8.2 Concurrency and parallel execution

#### CONC-01 — `@parallel`'s two backends cannot share the claimed semantics

- **Severity:** High
- **Affected documents:** `docs/spec/06-builtins.md` (§6.2–§6.4), `docs/spec/04-runtime-and-memory.md` (§10.2), `docs/adr/0007`, `docs/spec/03-type-system.md` (§5, §6).
- **Technical problem:** `06` §6.3 states the process backend does not preserve object identity across the boundary and serializes arguments/results, while the native-thread backend (Phase 9) runs functions "compiled to native code with no shared Python objects". Yet the user-visible contract (`06` §6.2, §6.4) is stated once and identically for both: ordered results, `ExceptionGroup` aggregation in input order, deterministic reduction shape, `workers=`/`chunk=` semantics, and "small workloads fall back to sequential". Sequential fallback is observable under the process backend (identity preserved, no copying). Additionally `03` §5 forbids `@parallel` functions from writing globals or closure-reachable objects, but a certified function runs in a fresh interpreter with a fresh module graph, so module-level initialization runs N times — a semantic difference from running once in the parent.
- **Why it matters:** The central promise of `@parallel` is "same results, safely, with the backend as an optimization" (`04:249`). If backend choice is observable through import side effects, identity, or traceback shape, users write backend-specific code and the certificate loses its value.
- **Proposed correction:** Specify one normative execution model: a single worker bootstrap (imports run in the parent; worker state derives from an explicit snapshot), a documented result-normalization step making results backend-independent (returned objects are always values, never identities), a rule that fallback MUST be observationally equivalent, and a requirement that the native backend pass the same conformance suite byte-for-byte. State exception reconstruction (aggregate into a documented `ParallelWorkerError` carrying a remote traceback as text, ordered per `ExceptionGroup` rules).
- **Acceptance criteria:** (1) the execution-model section exists in `06` §6; (2) one suite (import side-effect count, identity, exception shape) passes against both backends identically; (3) fallback equivalence is proven by test; (4) the certificate treats module-level mutable state as a forbidden write.

#### CONC-02 — Event loop, UI thread, and the execution lock have no stated model

- **Severity:** Medium
- **Affected documents:** `docs/spec/04-runtime-and-memory.md` (§8, §10.3), `docs/spec/06-builtins.md` (§5, §8.4), `docs/adr/0007`.
- **Technical problem:** The event loop is Tokio-based with Python code running under the execution lock; `@ui` requires a UI thread with `ui.invoke` routing; `ui.run` blocks whereas `asyncio.run` creates and closes a loop. Unspecified: which thread owns the loop; whether `ui.run` implies a loop; what happens when a `@ui` callback awaits (does the lock release, and can another thread then run Python?); whether `@web` workers and `@ui` share a loop; and the exact lock protocol across `await`.
- **Why it matters:** These are the interactions in the first realistic integrated application (a UI that fetches over HTTP and writes to SQLite). Leaving them to the implementer produces the classic deadlock (UI thread waiting on a lock held by a blocking handler) and reentrancy bugs (callbacks mutating widget state off-thread).
- **Proposed correction:** Add a threading-model section to `04` §10.3: thread inventory (main, UI, worker, reactor), lock ownership, the suspension rule (`await` releases the lock and marks the coroutine suspended), `ui.invoke` bounded-queue semantics, and the rule that `ui.run` owns the main thread and the loop.
- **Acceptance criteria:** (1) the section exists with a diagram; (2) an integration test awaits a network call inside a UI callback while another thread runs CPU work without deadlock; (3) `ui.invoke` from a blocking handler is proven non-blocking for the UI thread; (4) the deadlock-detection workstream covers these scenarios.

---

## 9. Area: NYXO-specific extensions

### 9.1 Evaluation

Designing extensions a Python program cannot accidentally acquire is genuinely hard, and the split "syntax only where CPython raises `SyntaxError`, directives by name resolution" (`01` §5.2) is the right principle. The remaining weaknesses are that the same directive requirement is stated differently in three places, and that the integrated services' defaults, limits and error model are thinner than the language's.

#### EXT-01 — Directive identity, shadowing, and compile-time gating are specified three ways

- **Severity:** Medium
- **Affected documents:** `docs/spec/01-lexical-and-grammar.md` (§5.2, §5.3, §5.5), `docs/spec/06-builtins.md` (§1, §11.1), `docs/spec/00-overview.md` (§4.3 P2, §4.5).
- **Technical problem:** `01` §5.3 says only built-in directives are permitted on extended statements and raises `DirectiveError` otherwise; `01` §5.5 and `06` §11.1 say compiler optimizations must be guarded by directive object identity at run time or by a statically proven binding, and that a user binding wins; `01:237` and `06:448` define the single spelling exception (`@async`); `00:89` says extension-triggered side effects apply only when the entry module is `.nyx`. There is no single normative rule stating *when* the directive check happens (parse-time spelling, resolution-time binding, or run-time identity), how directive objects are bound in the `nyxo` namespace, or whether the `.py` dialect reaches the same names.
- **Why it matters:** This rule is user-visible three ways — shadowing, dialect gating, and auto-starting services. Implementers reading different documents will produce different precedence, and users will not be able to predict them.
- **Proposed correction:** Write one numbered rule in `00` §4.3 P2, referenced from `01` and `06`: directives are module-level names in the `nyxo` namespace; the compiler may use the built-in semantics only after proving the binding (statically or by identity guard); the `python` dialect has no directives; the entry-module side-effect policy is a CLI/runtime policy and belongs in `08`, not in the language contract.
- **Acceptance criteria:** (1) one normative rule, referenced from all three documents; (2) tests cover shadowing at module, local and global scope plus dynamic rebinding; (3) `@display` in `.py` produces a documented dialect diagnostic; (4) `00` §4.5 references the `08` policy instead of restating it.

#### EXT-02 — Integrated services lack resource-limit and error-model defaults

- **Severity:** Medium
- **Affected documents:** `docs/spec/06-builtins.md` (§1, §3, §4, §8), `docs/spec/08-cli-and-tooling.md` (§15), `docs/spec/00-overview.md` (§5.4).
- **Technical problem:** `06` §3 covers `@web` routes, validation, auth and CSRF; §4 covers `@database` migrations and parameterization. Limits appear only inside exit criteria ("request limits" in `10:219`) and no directive has a normative defaults table: max body size, header count/size, request timeout, WebSocket message size/rate, connection limits, SQL statement timeout, pool size. The error model is also unstated — which Python exception type each failure raises and how the web layer renders it. AI errors have codes (`NYX7101`–`NYX7115`) but `06` has no consolidated diagnostic/exception table.
- **Why it matters:** Secure-by-default is a quality bar (`00:107`), and secure defaults are numbers. Without them the HTTP layer, the test client, and the dev server can diverge silently.
- **Proposed correction:** Add a defaults table per directive to `06` §1 (limit, default, config key, behavior on exceed, exception type), plus a directive-wide diagnostic/exception code table; require each default to fail closed.
- **Acceptance criteria:** (1) tables exist for `@web`, `@database`, `@ui`, `@gpu`, `@display`; (2) tests assert each default is enforceable and each exceed raises the documented type; (3) the Phase 7 security review checks the table item by item; (4) `08` §15 documents every key.

---

## 10. Areas: AI sidecar architecture; security and process isolation; cross-platform feasibility

### 10.1 AI sidecar architecture

#### AI-01 — Sidecar determinism claims need a per-configuration contract

- **Severity:** High
- **Affected documents:** `docs/spec/07-ai-engine.md` (§5.4, §11), `docs/spec/09-performance-and-benchmarks.md` (§3.4, §10), `docs/adr/0006-ai-engine-python-sidecar.md`.
- **Technical problem:** `07` §5.4 correctly refuses to promise bitwise reproducibility across GPUs, but its acceptance criterion 6 ("same seed/hardware/environment yields identical metrics in the deterministic test configuration") and ADR-0006's revisit criterion are evaluated against a single boolean. GPU determinism depends on kernel selection, atomics, TF32, cuDNN algorithm choice, and thread counts; CPU determinism depends on pinned BLAS threading. The document says "the report says whether the run was bitwise reproducible" but does not define how that is *established* (which is exactly what a dishonest or naive implementation will get wrong).
- **Why it matters:** The AI engine's differentiator is honesty. If reproducibility is declared per run rather than measured per configuration, users will compare incomparable runs and the report cannot protect them — the failure mode the document itself warns about.
- **Proposed correction:** Introduce determinism classes (`bitwise`, `statistically stable`, `unverified`) reported automatically, a shipped `determinism-matrix.json` of known-good configurations, and a `nyxo ai doctor --determinism-check` that runs the same job twice and classifies the result. Record thread counts and library versions in every manifest.
- **Acceptance criteria:** (1) the class table is in `07`; (2) `doctor` reports a class for the current machine; (3) no report claims bitwise reproducibility without a matrix entry; (4) the benchmark harness reports sidecar overhead with the same protocol across backends.

#### AI-02 — Sidecar pin rotation and licensing obligations have no owner or cadence

- **Severity:** Medium
- **Affected documents:** `docs/spec/07-ai-engine.md` (§7.2, §7.4), `docs/spec/08-cli-and-tooling.md` (§13), `docs/adr/0006`, `docs/adr/0008-upstream-reuse-and-licensing.md`, `docs/spec/10-roadmap.md` (§14, §16).
- **Technical problem:** The sidecar pins "Python 3.12.x" with exact wheel hashes (`07:349`). ADR-0008 requires NOTICE attribution and an audit on every update; nothing states how often the pin rotates, who audits it, how the offline bundle is versioned, or how sidecar CVEs (PyTorch, Arrow, image decoders) are tracked. A pinned interpreter also leaves CPython's security support window earlier than the 3.13 anchor's.
- **Why it matters:** A pinned environment without a rotation policy becomes an unpatched environment. The project would be shipping a second Python installation whose vulnerabilities are invisible to the main release process.
- **Proposed correction:** Add a sidecar lifecycle rule to `07` §7.2 and an amendment to ADR-0006: rotation tied to Python security releases; an audit cadence owned by a named workstream in `10` §14; auto-generated NOTICE diffed in CI; a `nyxo ai doctor` check reporting pin age and, when online, known advisories.
- **Acceptance criteria:** (1) the rule is written; (2) the sidecar lockfile is verified like `--locked`; (3) NOTICE generation is automated and diffed; (4) doctor reports pin age and advisories.

### 10.2 Security and process isolation

#### SEC-01 — The capability model is advisory by default and is not a containment boundary

- **Severity:** High
- **Affected documents:** `docs/spec/04-runtime-and-memory.md` (§11), `docs/spec/05-compiler-pipeline.md` (§11), `docs/spec/06-builtins.md` (§3, §4), `docs/spec/07-ai-engine.md` (§7.4), `docs/spec/08-cli-and-tooling.md` (§17.2), `docs/spec/10-roadmap.md` (§13 exit criterion 8).
- **Technical problem:** `04` §11 says "normal development mode grants common capabilities with warnings where appropriate; `--sandbox` starts from deny". That is a warning system in the default profile, yet other documents treat capabilities as a boundary: `07:375` says custom model code runs "with the same sandbox capability model as the main process"; `05` §11 claims sandbox mode "isolates compilation and execution"; `01` §5.4 presents `call` as making capability requests "explicit and auditable", implying enforcement. No document names the enforcement *mechanism* (path allowlisting, syscall filtering, job objects, sandbox profiles) or states which capabilities can be enforced on which OS — and one mechanism cannot enforce the same set of capabilities on Windows, Linux, and macOS.
- **Why it matters:** A capability system that only warns is a false sense of security, and the specification currently uses it to justify running *arbitrary user model code* in the AI supervisor process. That is the highest-severity claim in the document set: the failure mode is user code execution with the user's credentials.
- **Proposed correction:** Split the concept: (a) **audit** — always-on diagnostics for capability use, with a statically provable warning when the effect set cannot be determined; (b) **enforcement** — `--sandbox`, implemented per platform, documented per OS, and *refusing to start* where a granted capability cannot be enforced. Delete or narrow the claim that sidecar custom code inherits the sandbox; require out-of-process isolation or a consent dialog that states it is uncontained.
- **Acceptance criteria:** (1) the audit/enforcement split is normative in `04` §11; (2) a per-platform enforcement matrix exists with tests; (3) `--sandbox` exits 7 where a granted capability cannot be enforced; (4) the custom-code warning states containment status verbatim; (5) `@web` binds loopback-only by default and non-loopback binding requires an explicit flag, tested.

#### SEC-02 — JIT and runtime hardening obligations are incomplete

- **Severity:** Medium
- **Affected documents:** `docs/spec/05-compiler-pipeline.md` (§11), `docs/spec/04-runtime-and-memory.md` (§9.2, §9.3, §12).
- **Technical problem:** §11 correctly requires W^X and a guarded code cache. Not covered: code-cache integrity on load (hash plus structural validation before execution), code lifetime on unload/reload and dangling pointers reachable from `__del__`/weakref callbacks, stack-exhaustion behavior in native frames (a `RecursionError` needs a guard page or an explicit depth counter in Tier 1/2), and fuzzing of the *MIR verifier* (the parser is fuzzed; the verifier is what stands between a compiler bug and miscompilation).
- **Why it matters:** "A JIT bug is a security bug" is stated without enumerating which attacks are in scope. Cache poisoning, native-stack exhaustion, and verifier bypass are the three most common.
- **Proposed correction:** Add subsections for code-cache integrity (hash on load, per-entry validation against MIR), code lifetime, recursion depth checks in compiled frames, and MIR-verifier fuzzing as a named workstream with a budget.
- **Acceptance criteria:** (1) each item has a normative statement; (2) a corrupted cache entry is refused, never executed; (3) deep recursion in Tier 1/2 raises `RecursionError` instead of faulting; (4) verifier fuzzing appears in `10` §14 with a CPU-hour budget.

### 10.3 Cross-platform feasibility

#### X-01 — Three-OS delivery is not risk-managed per component

- **Severity:** High
- **Affected documents:** `docs/spec/10-roadmap.md` (§14, §15), `docs/spec/08-cli-and-tooling.md` (§4, §18), `docs/spec/05-compiler-pipeline.md` (§11), `docs/adr/0001-implementation-language-rust.md`, `docs/spec/07-ai-engine.md` (§11).
- **Technical problem:** Every phase gate assumes Windows, Linux, and macOS in lockstep. The per-platform work is distributed unevenly and is not itemized: (a) `--onefile` AOT on Windows requires an MSVC toolchain and linker; installer signing needs a code-signing certificate and runner access, which is an *external* dependency; (b) JIT on Windows differs in memory-protection and unwind conventions (SEH vs DWARF), and only DWARF/PDB are mentioned; (c) `@ui` needs at least one renderer per OS; (d) `@gpu` needs Metal on macOS and CUDA elsewhere; (e) `multiprocessing`/`fork` differs on macOS; (f) the AI sidecar's wheels differ by platform (CPU/CUDA/MPS); (g) `@web` TLS uses different trust stores per OS. The risk register records cross-platform divergence as a single medium row.
- **Why it matters:** Three-OS parity is the largest schedule multiplier in the program and silently multiplies the cost of every low-level feature — JIT, GC, debug info, installers, UI.
- **Proposed correction:** Add a platform matrix to `10`: capability × OS × status × owning phase; declare the Windows toolchain requirement and the signing prerequisites as external blocking dependencies; and require each acceptance criterion to say which OSes are mandatory and which are "tested if hardware available".
- **Acceptance criteria:** (1) the matrix exists and appears in every phase report; (2) every red cell has an alternative or a dated waiver; (3) CI platforms are named per row; (4) the AI macOS clause is quoted verbatim rather than paraphrased inconsistently.

#### X-02 — No cost model or cut line makes gate slips untriageable

- **Severity:** Medium
- **Affected documents:** `docs/spec/10-roadmap.md` (§2, §15), `docs/phases/phase-0-report.md` (§6.10).
- **Technical problem:** The roadmap is deliberately date-free. That is defensible, but across ten phases there is no relative effort model and no written cut line, so the mitigation "cut line; non-goals; 9a/9b split" cannot be executed consistently: nobody knows what gets dropped first.
- **Why it matters:** Without a cut line, every gate slip becomes a negotiation over scope, and the default outcome is shipping fewer tested features rather than declaring fewer features.
- **Proposed correction:** Add effort classes (S/M/L/XL with definitions) to the phase table and a written ordered cut line listing which deliverables are sacrificed first.
- **Acceptance criteria:** (1) effort classes exist with definitions; (2) a cut line lists at least three deliverables in order; (3) phase reports state slips in these terms.

---

## 11. Areas: Performance assumptions and benchmark methodology; missing decisions; contradictions; unrealistic items; bottlenecks; hidden complexity

### 11.1 Performance assumptions and benchmark methodology

#### PERF-01 — Some envelope targets are not credible as stated and are not tied to a risk

- **Severity:** High
- **Affected documents:** `docs/spec/09-performance-and-benchmarks.md` (§10.1), `docs/spec/10-roadmap.md` (§15 risk register), `docs/adr/0004-memory-model-refcount-cycle-gc.md`.
- **Technical problem:** `09` §10.1 is labelled honestly as targets rather than claims and every row says not measured, which is the right form. Three rows are nonetheless implausible enough that they will damage credibility if published unqualified and then missed:
    1. **Web JSON throughput ≥ 1.5× FastAPI/Uvicorn at equal workers** (`09:248`). Uvicorn's socket handling is already native (uvloop/httptools), so the delta must come from the request *semantics* layer — Python frames, validation, JSON encode, framework overhead — while NYXO still runs Python handlers under the execution lock. A 1.5× whole-server win over an async Rust-backed stack is a research-grade claim for a first release.
    2. **Dynamic object-heavy suite at ≥ parity with CPython 3.13** (`09:243`) combined with **peak RSS ≤ 2× CPython** (`09:247`) while using 16-byte values (doubling every local slot), a per-object reference count, precise stack maps at every call/allocation/back-edge, and a non-generational collector. Each is individually defensible; together they describe a memory profile that is unproven and, on the object-heavy suite, likely worse than 2× unless collection is incremental from day one.
    3. **Cold start ≤ 50 ms for hello world** (`09:244`) combined with a Tier 1 median compile latency of ≤ 10 ms and Tier 2 in the same process: the budget is dominated by runtime init, LLVM/Cranelift library load, and module import, none of which the document apportions.
- **Why it matters:** The claims policy (`09` §10) forbids universal performance claims, so the envelope *is* the performance contract. A target that is not credible invites either silent revision (damaging trust) or optimization pressure toward benchmark shapes (damaging the language). Neither appears in the risk register, which lists only one generic performance row.
- **Proposed correction:** For each risky row, state the assumption that makes it achievable, the measurement that would falsify it, and a date-free trigger for revising it (for example: if parity on the dynamic suite is not reached by the Phase 5 gate, revise the target to 2× CPython and publish the reason). Split the RSS row by workload and mark the web-throughput row as a stretch goal that is not a v1.0 gate.
- **Acceptance criteria:** (1) each risky row has an assumption, a falsifier, and a revision trigger; (2) the risk register gains one row per risky target with an owner; (3) no release note cites a target as achieved without the benchmark manifest; (4) the owner explicitly classifies the web target as gating or non-gating.

#### PERF-02 — Benchmark methodology omissions

- **Severity:** Medium
- **Affected documents:** `docs/spec/09-performance-and-benchmarks.md` (§4, §5, §8, §9), `docs/spec/10-roadmap.md` (§14).
- **Technical problem:** The methodology is unusually strong (median + MAD + bootstrap CI, manifests, anti-cheating rules, no cherry-picking). It still omits: (a) a cross-language fairness review protocol — the C++/Rust reference programs and the NYXO programs must be reviewed together by a reviewer who does not own the compiler, with a committed artifact; (b) a CI noise policy (which benchmarks gate, which are informational; machine classes; how cloud CPU variability is excluded from pass/fail); (c) thermal and power-state control (clocks are not locked unless verifiable, but the resulting bias is not bounded); (d) an explicit rule that JIT thresholds are recorded *and* that benchmarks run with default thresholds, with no benchmark-only overrides.
- **Why it matters:** The anti-cheating rules only work if the review is a named step with an artifact. Without a committed fairness review and a noise policy, regressions will be accepted or rejected on noise.
- **Proposed correction:** Add a fairness-review template required per published suite; define two CI tiers (nightly gating on a fixed machine class, PR smoke as informational); require thermal-state recording and a cooldown protocol; forbid threshold overrides in benchmark runs.
- **Acceptance criteria:** (1) the template exists and is filled for the v1.0 suite; (2) the noise policy is written and CI enforces the tier separation; (3) manifests record cooldown, thermal notes, and thresholds; (4) a reviewer who did not author the compiler signs the fairness artifact.

### 11.2 Missing architectural decisions

Beyond DEC-01, the following decisions are absent and will be needed before their phase starts:

| Missing decision | First needed | Consequence if deferred |
|---|---|---|
| Error/exception taxonomy for integrated services (which exception classes the runtime owns; how they render over HTTP, DAP and LSP) | Phase 7 | Three subsystems invent three error models |
| Conformance corpus licensing and storage (selected CPython `Lib/test` cases) | Phase 1 | Retrofitting attribution and PSF notices across the corpus |
| Serialization format shared by `@parallel`, `pickle`, `multiprocessing`, and the AI sidecar | Phase 7 | Four incompatible serializers (see COMPAT-02) |
| Module-ID and cache-key identity function (source hash, package hash, dialect, profile) | Phase 2 | Silent cache-invalidation bugs |
| Determinism classification for AI (AI-01) | Phase 8 | Reports that overstate reproducibility |
| `.nyxmodel` archive format versioning | Phase 8 | Model artifacts later releases cannot open |
| Telemetry and `nyxo doctor` network policy (offline by default?) | Phase 9 | Doctor phoning home without consent |
| Contribution licensing (DCO vs CLA) | before external contributions | Ambiguous provenance of contributions |

### 11.3 Contradictions between documents

These are direct contradictions (as opposed to gaps). Each should be corrected in the owning document.

| # | Contradiction | Documents | Resolution |
|---|---|---|---|
| C1 | Tiers all share one MIR contract, yet Tier 1 has no defined helper ABI, failure mode, or root protocol | `05` §5.2 vs `05` §5.3, ADR-0003 | JIT-01, JIT-02 |
| C2 | Statement decorators are context managers on execution *or* value decorators with `x = a(b(value))` semantics, with no rule deciding which applies to which directive | `01` §5.3 vs `05` §3.2 row Decorator | IR-01 |
| C3 | `@parallel` promises identical semantics for both backends, while the process backend preserves no identity and v1 does not attempt ownership analysis for argument mutation | `06` §6.3 vs `04` §10.2 vs `06` §6.2 | CONC-01 |
| C4 | `MemoryError` is raised at a safepoint, yet the failing operation must raise synchronously | `04` §4.4 vs `04` §5.1 | JIT-03 |
| C5 | Capabilities are treated as an enforced security boundary, yet development mode grants common capabilities with warnings | `04` §11 vs `07` §7.4, `05` §11, `08` §17.2 | SEC-01 |
| C6 | The entry-module auto-start policy is stated as a language rule in `00` §4.5 but is a CLI behaviour in `08` §3 | `00` §4.5 vs `08` §3 | EXT-01 |
| C7 | `@gpu` and PostgreSQL are Phase 9 deliverables in the feature map and phase objectives, but the v1.0 definition of done in `10` §13 never mentions either | `06` §14 vs `10` §13 | Make both explicit v1.0 deliverables or explicit non-goals |
| C8 | `NYXO_HOME` is described as relocating all user state, while per-OS defaults (`%APPDATA%`, `~/.config`) and the AI env cache use different roots with no override rule | `08` §15 vs `07` §7.2 | State the relocation rule per root |
| C9 | `sys.version_info` reports the anchor, `02` §4.2 forbids claiming compatibility that has not passed, and ADR-0002 pins an exact patch in the harness — consistent only if the reported patch is exact | `02` §5 vs ADR-0002 | PY-01, PY-02 |
| C10 | Sidecar overhead over 10% triggers a native fast path in ADR-0006, but no phase lists that path and `07` §7.5 rejects the obvious alternative | `09` §10.1 vs `07` §7.5 vs ADR-0006 | Add the native tabular path to Phase 9 or drop the remediation |

### 11.4 Features unrealistic for v1.0

Ranked by risk. The recommendation is *not* to remove them from the language design, but to remove them from the v1.0 **gate**:

1. **The full `@web` framework surface inside Phase 7** (auth, CSRF, WebSocket, worker modes, middleware, test client) — a framework is a product; scope it to a documented MVP before the gate.
2. **`@ui` with a native renderer on three OSes plus AccessKit accessibility in Phase 9** — the accessibility gate is realistic; three-platform native rendering in the same release is not.
3. **`@gpu` with CUDA + Metal + Vulkan** — `06` §9.3 already permits a single first backend; make the other two non-goals in writing.
4. **PostgreSQL** — SQLite first with Postgres behind a flag is defensible for v1.0; the current plan puts Postgres in the same gate as the package manager.
5. **LSP + DAP at VS Code quality** (rename, semantic tokens, inlay hints, expression evaluation) in the same phase as packages, GPU, and Postgres.
6. **A self-hosted registry protocol with signatures** — the protocol is cheap; trust and revocation are not, and governance is still an open decision.
7. **CPython pickle interop** — realistically a research item (COMPAT-02).
8. **`sys.settrace` fidelity with `f_locals` write-through on optimized frames** — the likeliest source of an escalated D2 waiver. Make always-deopt-on-tracing the v1.0 default rather than an event-triggered behaviour.

### 11.5 Potential performance bottlenecks

| # | Bottleneck | Where it bites | Mitigation already in spec | Missing |
|---|---|---|---|---|
| B1 | Refcount traffic on every `Value` copy | Dynamic code, list/dict operations | Refcount elision under ownership proofs (`03` §6) | Escape analysis is a Phase 4 deliverable with no fallback if it under-delivers; no measured cost budget |
| B2 | Safepoints at calls, allocations, and back-edges | Every implicit allocation (`+` on str, `list.append`) | Safepoint minimization (`05` §6.2) | No metric tying safepoint density to latency (JIT-03) |
| B3 | Stop-the-world cycle collection | Long-running servers with cycles | Threshold-based triggering | No pause-time budget or measurement in `09` (RT-02) |
| B4 | Tier 1 compilation on a background thread | Startup latency, benchmark variance | Thresholds favour startup | No compile-contention policy; whether the compiler thread needs the execution lock to read MIR is unstated |
| B5 | Process-pool serialization for `@parallel` | Small workloads, large objects | Sequential fallback | Threshold undefined; fallback observable (CONC-01) |
| B6 | One execution lock vs. web throughput | Multi-core servers | Multi-process workers | No per-core throughput target; ADR-0007 revisit criterion is qualitative |
| B7 | Stack maps at every safepoint | Code size, compile time | Precise-only allocation (`05` §6.2) | No per-function code-size budget in `09` §3.5 |
| B8 | Debug shadow refcounts | Debug-build timings misleading benchmarks | Release saturates | No rule that debug builds are never compared (PERF-02) |

### 11.6 Hidden implementation complexity

These items have systematically underestimated cost. Each deserves either an explicit spike or an explicit non-goal.

1. **Precise rooting across two backends** (JIT-01) — the largest hidden cost; it touches every call, every allocation, and both code generators.
2. **Deopt correctness with side effects** — reconstructing frames without repeating effects requires a per-operation discipline that the MIR verifier must enforce, not documentation.
3. **PEP 667 `f_locals` write-through from optimized frames** — a second deopt direction (sync-back or re-optimization) that no phase currently owns.
4. **`sys.settrace` line-event fidelity across tiers** — exact line tables at every tier plus correct events at tier transitions.
5. **`except*` and exception groups** — splitting, merging, and `__context__` chaining interact with `finally` and generator `throw`; CPython's behavior here is intricate.
6. **Async generators with `athrow`/`aclose`** — cooperative cancellation plus the token protocol.
7. **The import system** — PEP 420 namespaces, the import lock, partially initialized circular imports, and `__spec__`/`__package__` are each subtle and collectively get one bullet in `04` §9.1.
8. **F-string tokenization per PEP 701** (GR-04) — the highest-bug-density lexer task in modern Python.
9. **`re` compatibility** — CPython's backtracking engine and its documented quirks are a full subproject; realistically a vetted crate with a documented behavioral gap.
10. **`dataclasses`, `enum`, `typing`** (PY-03) — each is a small framework built on the reflection layer.
11. **Installer signing and notarization on three OSes** — external dependencies (certificates, Apple notary, Windows signing) that no phase gate can absorb technically.
12. **AI sidecar provisioning** — wheel availability, CUDA version matrices, multi-GB disk usage, and offline bundles are a distribution problem on the scale of the compiler.

### 11.7 Roadmap realism

#### ROAD-01 — Phase 4 is an unrealistic single-gate bundle; Phase 9 mixes unrelated risk

- **Severity:** High
- **Affected documents:** `docs/spec/10-roadmap.md` (§7 Phase 4, §12 Phase 9), `docs/spec/requirements-traceability.yaml`, `docs/adr/0003-tiered-execution.md`.
- **Technical problem:** Phase 4's deliverables are flow-sensitive type/representation inference, union narrowing, exact-type rules, TIR guards with class/global versioning and invalidation, the Cranelift Tier 1 JIT and its tiering policy, the LLVM Tier 2 JIT, PGO, OSR, deopt/reconstruction, escape analysis, refcount elision, allocation sinking, inlining, bounds/overflow elimination, `@speed` plumbing, and a differential optimization-on/off suite — behind one gate. Each italicized item is a major project; the combination exceeds Phases 1–3 combined. Phase 9 similarly bundles the package manager (resolver, lockfile, registry protocol, publishing), LSP, DAP, formatter, docs generator, installers, Postgres, GPU, and accessibility.
- **Why it matters:** A gate that cannot be passed in one step will either be passed dishonestly (a subset, with the rest carried silently) or blocked. The roadmap describes phase discipline but no amendment procedure for splitting a phase retroactively.
- **Proposed correction:** Re-decompose Phase 4 into 4a (guard/versioning infrastructure and optimization-equivalence harness), 4b (Cranelift Tier 1 and tiering), 4c (LLVM Tier 2, PGO, OSR, deopt), 4d (escape analysis, refcount elision, allocation sinking), each with its own gate and benchmark deliverable; split Phase 9 into 9a (tooling/packages) and 9b (GPU/Postgres/accessibility), as the document already contemplates. Add an amendment procedure requiring each split to be recorded in the traceability gates.
- **Acceptance criteria:** (1) the roadmap lists sub-gates with individual exit criteria; (2) no sub-gate bundles a correctness gate with a performance gate; (3) traceability has one gate entry per sub-phase; (4) the amendment procedure is written in `10` §2.

### 11.8 Audit, documentation, and process

#### AUD-01 — The AI sidecar is a compatibility and audit surface outside the conformance contract

- **Severity:** Medium
- **Affected documents:** `docs/spec/02-python-compatibility.md` (§5, §6), `docs/spec/07-ai-engine.md` (§5.4, §7.2), `docs/adr/0006-ai-engine-python-sidecar.md`, `docs/adr/0008-upstream-reuse-and-licensing.md`.
- **Technical problem:** The sidecar is a second Python implementation shipped inside the product with a different interpreter version, its own dependency tree, CVEs, licenses, and behavioral surface. `02` does not mention it: there is no statement that sidecar results are outside NYXO's Python compatibility, no release-report requirement listing the exact Python patch and wheel versions, and no run-time verification beyond a hash check of the environment.
- **Why it matters:** If the sidecar drifts (a cached environment from an older release, a mirrored wheel), the training report's reproducibility claims become unverifiable and the attribution story includes different library versions than the NOTICE file.
- **Proposed correction:** Add a short sidecar-boundary section to `02` §5 stating what the sidecar does and does not promise, and require `07`'s report to embed a verifiable environment manifest that `nyxo ai runs verify` can check offline.
- **Acceptance criteria:** (1) `02` has the boundary section; (2) the report embeds a verifiable manifest; (3) `nyxo ai doctor` detects a drifted environment; (4) NOTICE generation includes the resolved wheel set with versions.

#### X-03 — Phase 1, executed honestly against this specification, cannot meet its own date-free exit criteria

- **Severity:** Critical
- **Affected documents:** `docs/spec/10-roadmap.md` (§4 Phase 1), `docs/spec/01-lexical-and-grammar.md` (§9 Phase 1 acceptance), `docs/spec/grammar-extensions.ebnf`, `docs/phases/phase-0-report.md` (§7 entry conditions).
- **Technical problem:** Phase 1's exit criteria require (a) 100% parse parity on a curated CPython 3.13 corpus, (b) AST spans that slice back to exact source for every node, (c) extension tests covering valid, invalid, shadowed, and `@async` cases, (d) 24 CPU-hours of fuzzing with zero panics, hangs, or unbounded allocation, and (e) diagnostics with stable codes and primary/secondary spans. As reviewed, the Phase 1 inputs are not sufficient to satisfy (a) and (c):
  1. The extension grammar does not derive every documented program (GR-01), so extension tests cannot be enumerated from a normative source.
  2. The recognition rules for `train` and `call` are stated in prose that cannot be implemented without inventing a disambiguation algorithm (GR-02); any such invention must be re-validated against the corpus, which changes parity results.
  3. The AST contract omits the provenance dialect that (b) and (c) need in order to distinguish "accepted, therefore identical" from "accepted because NYXO extended it" (AST-01).
  4. The lexer obligations that dominate corpus-pass rates — PEP 701 f-strings, soft-keyword handling beyond `train`/`call`, indentation error categories — are not specified (GR-04), so "parity" has no definition to test against.

  None of this is a criticism of the ambition of Phase 1; it is an observation that **Phase 1's gate is written against a specification that does not yet define its inputs.** A team starting Phase 1 today would be inventing normative grammar while claiming to implement it, and the resulting front end would be the de-facto specification — the exact inversion this phase was designed to prevent.
- **Why it matters:** Phase 1 is the first point where the documents are tested by code. If its gate cannot be evaluated, the project loses the evidence that its phase discipline works, and every later gate inherits the same weakness. It also means an honest Phase 1 report would have to record clause-level failures that a dishonest one can simply not mention, because no criterion is mechanically checkable as written.
- **Proposed correction:** Treat the conditions in §11.8 (Σ1, Σ3, Σ4, plus the lexer-obligation table from GR-04) as **Phase 1 entry criteria**, not merely review follow-ups. Additionally: publish the Phase 1 corpus source list and exclusion list before coding (already entry condition 3 in `phase-0-report.md` §7); define "parse parity" operationally as a differential AST comparison against CPython 3.13's `ast` module with an explicit node-mapping table; and make the fuzzing budget a CI artifact (hours, seeds, corpus hashes) rather than a claim.
- **Acceptance criteria:** (1) `10` §4 lists the specification conditions as entry criteria; (2) the corpus and exclusion list are committed and reviewable before the parser exists; (3) parity is defined by a committed node-mapping table from CPython `ast` to NYXO AST; (4) the fuzzing evidence artifact (hours, seeds, corpus hash) is required by the gate; (5) the Phase 1 report template requires a per-criterion pass/fail with evidence links (DOC-01).
#### DOC-01 — Traceability lacks sign-off ownership and evidence retention

- **Severity:** Low
- **Affected documents:** `docs/spec/requirements-traceability.yaml`, `docs/phases/phase-0-report.md`.
- **Technical problem:** Statuses are enumerated (`specified`, `in_progress`, `implemented`, `verified`, `waived`, `deferred`) but no field records who verified a requirement or which artifact proves it. Phase gates are status-only for the same reason.
- **Why it matters:** Without evidence links, verified is an assertion. The Phase 10 release gate depends on enumerating evidence for C0/C1 conformance.
- **Proposed correction:** Add `evidence:` (artifact paths or CI job ids) and `verified_by:` (role) to each requirement and gate; require `verified` to reference at least one evidence entry.
- **Acceptance criteria:** (1) the schema change is documented and validated; (2) the validator rejects `verified` without evidence; (3) all eleven gates carry evidence fields by Phase 1.

#### DOC-02 — Editorial contradictions to fix in place

- **Severity:** Low
- **Affected documents:** `docs/spec/04-runtime-and-memory.md` (§4.4), `docs/adr/0006-ai-engine-python-sidecar.md`, `docs/adr/0002-python-3-13-semantics-target.md`, `tools/validate_docs.py`.
- **Technical problem:** (a) `04` §4.4 says per-thread size-class arenas are protected by the execution lock — under one execution lock, per-thread arenas add contention without isolation and conflict with the stop-the-world allocator assumption (RT-03); (b) the document validator's version heuristic flags every mention of a Python version other than the anchor, including ADR-0002's deliberate table row comparing against the next Python release and this review's own quotation of it; the exception must be encoded rather than tolerated as a permanent warning.
- **Why it matters:** Both are small, but both are the kind of unresolved inconsistency that makes a reviewer distrust otherwise-correct prose, and the allocator sentence actively misleads the implementer of a single-lock runtime.
- **Proposed correction:** Rewrite (a) as a concrete allocator model; make (b) explicit with an allowlist entry justified in `tools/validate_docs.py`.
- **Acceptance criteria:** (1) `04` §4.4 describes an allocator model without per-thread claims; (2) the validator reports zero warnings on a clean tree; (3) the allowlist entry is justified in code comments.

---

## 11.8 Gate conditions and verdict

### 12.1 Conditions for the verdict

Phase 1 is the compiler front end and does not touch most architectural findings, but the Critical items bind the whole program and are cheapest to resolve now. The verdict is conditional on:

| # | Condition | Resolves | Owner |
|---|---|---|---|
| Σ1 | Close the consolidated decision register (§12.1, M1–M14) by recording ADR-0009 (capability/effect enforcement point; audit vs enforcement), ADR-0010 (directive identity and statement-decorator lowering), ADR-0011 (object layout, tag budget, refcount policy), and ADR-0012 (multi-backend responsibility, Tier 1 root protocol, code-cache and deopt format), and by assigning every remaining register row to a named section owner | DEC-01, IR-01, RT-01, RT-03, RT-05, JIT-01, SEC-01, TYPE-01, X-01 | Architecture owner |
| Σ2 | Approve the project license (Apache-2.0 proposal) and record it in ADR-0008, `00` §8, `10` §16, and the traceability `open_decisions` entry | License, which `10` §16 gates on Phase 1 | Project owner |
| Σ3 | Correct the grammar delta, the disambiguation rules, and the lexer-obligation table; make the delta mechanically checkable | GR-01, GR-02, GR-03, GR-04, X-03 | Language owner |
| Σ4 | Specify AST provenance and dialect, and complete the source-map contract | AST-01, AST-02 | Front-end owner |
| Σ5 | Specify the Tier 1 contract and schedule the Cranelift rooting spike as a Phase 1 deliverable | JIT-01, JIT-02, JIT-03 | Codegen owner |
| Σ6 | Split Phase 4 and Phase 9 into sub-gates; add the roadmap amendment procedure | ROAD-01, X-02 | Project owner |
| Σ7 | Re-state the L2 matrix with tiers and effort classes; mark the web-throughput target non-gating | COMPAT-01, PERF-01 | Compatibility owner |
| Σ8 | Add the guard-representation section and the single normative directive-identity rule | TYPE-01, EXT-01 | Type-system owner |

Σ1 and Σ2 are prerequisites for Phase 1 code (the license is the reason Phase 1 publication is blocked). Σ3 and Σ4 are prerequisites for the Phase 1 gate (X-03 explains why the gate cannot be evaluated without them). Σ5–Σ8 must be resolved before the phase that first depends on them (Phase 3 for Σ5/Σ6, Phase 4 for Σ7/Σ8) and must be carried as dated, owned conditions in the traceability file.

Findings marked High but not attached to a condition must still be resolved, or explicitly waived with a written reason, before the phase that depends on them. Medium and Low findings should be folded into the owning document before hand-off to implementers; they do not block Phase 1.

### 12.2 What the owner must decide

1. **License** — accept Apache-2.0 as proposed with the PSF/LLVM/PyTorch attribution plan in ADR-0008. This review is not a legal opinion; a lawyer must confirm the CPython/PSF position for a grammar-and-tests reference and the sidecar redistribution story.
2. **Accept or reject each condition Σ1–Σ8**, and assign an owner to each.
3. **Accept the verdict**, which authorizes Phase 1 to start *only after* the conditions are closed and a Phase 1 kickoff is explicitly requested.
4. **Answer the two scope questions** this review surfaces but does not decide: whether `@gpu` and PostgreSQL are v1.0 deliverables or explicit non-goals (C7, §11.4), and whether the web-throughput and dynamic-parity targets are gates or aspirations (PERF-01).

### 12.3 Verdict

The specification is architecturally sound, internally reviewable, honest about its limits, and worth building on. It is not yet sufficient to begin implementation without correction, because a small number of load-bearing mechanisms are declared rather than designed, and because the license that gates code publication is unresolved.

No Critical finding in this review is an argument to abandon the architecture. Each is an argument to write four more ADRs and three more pages of normative text before the first lexer line. The single verdict for this review is issued once, in [§13](#13-final-verdict).

The conditions attached to it are Σ1–Σ8 in §11.8 plus approval of the project license. **Phase 1 does not start automatically.** The project owner must approve these findings and the license decision before implementation begins.

---

## 12. Consolidated registers

### 12.1 Missing architectural decisions (consolidated)

| # | Missing decision | First needed | Consequence if deferred | Finding |
|---|---|---|---|---|
| M1 | Capability and effect **enforcement point** (compiler vs runtime) and audit-vs-enforcement split | Phase 3 | Two contradictory security stories; `call` becomes decorative | DEC-01, SEC-01 |
| M2 | Directive identity, statement-decorator classes, and application protocol | Phase 1 | Two incompatible lowering models; inconsistent evaluation order | DEC-01, IR-01, EXT-01 |
| M3 | Object header layout, `Value` tag budget, refcount policy, allocator model | Phase 2 | Header changes invalidate cache, stack maps, and native ABI | DEC-01, RT-01, RT-03 |
| M4 | Tier 1 root/safepoint protocol and helper ABI; multi-backend responsibility split | Phase 1 (spike) | Tier 1 cannot satisfy precise GC; GC work redone | DEC-01, JIT-01, JIT-02 |
| M5 | Deopt-table and stack-map **binary format** contract, shared by JIT cache and AOT | Phase 3 | AOT cannot embed Tier 1 fallback safely; reproducibility cannot cover artifacts | DEC-01, TD-02 |
| M6 | `@parallel` execution model shared by process and thread backends | Phase 7 | Backend choice observable; certificate worthless | CONC-01 |
| M7 | Guard representation and invalidation state ownership | Phase 4 | Calling convention and MIR churn after implementation | TYPE-01 |
| M8 | Reflection surface per stdlib module (`inspect`, `typing`, `dataclasses`, `enum`, `abc`) | Phase 5 | Cross-cutting retrofit of class creation and function objects | PY-03 |
| M9 | Shared serialization format (parallel workers, pickle subset, sidecar) | Phase 7 | Four incompatible serializers | COMPAT-02 |
| M10 | Determinism classification for AI runs | Phase 8 | Reports that overstate reproducibility | AI-01 |
| M11 | Sidecar pin rotation, CVE tracking, and license audit ownership | Phase 8 | Unpatched second Python runtime shipped | AI-02, AUD-01 |
| M12 | Error/exception taxonomy for integrated services and their wire/DAP renderings | Phase 7 | Three independently invented error models | EXT-02 |
| M13 | Platform matrix for the three-OS requirement, including external prerequisites (signing, notarization) | Phase 1 | Schedule surprise at Phases 9–10 | X-01 |
| M14 | Traceability evidence and sign-off fields (who verified, which artifact) | Phase 1 | Verified becomes an assertion | DOC-01 |

### 12.2 Contradictions between documents (consolidated)

See the detailed table in §11.3 (C1–C10). Summary of the ten conflicts and their owning findings:

| # | Conflict (one line) | Finding | Owning document to correct |
|---|---|---|---|
| C1 | One MIR contract vs. Tier 1 with no defined ABI, failure mode, or root protocol | JIT-01, JIT-02 | `05` |
| C2 | Statement decorators: context managers *or* value decorators, undecided | IR-01 | `01` |
| C3 | `@parallel` identical semantics vs. identity not preserved vs. no ownership analysis | CONC-01 | `06` |
| C4 | `MemoryError` at a safepoint vs. synchronous raise | JIT-03 | `04` |
| C5 | Enforced capabilities vs. advisory development mode | SEC-01 | `04` |
| C6 | Entry-module auto-start as a language rule vs. a CLI rule | EXT-01 | `00` / `08` |
| C7 | `@gpu`/Postgres in Phase 9 objectives vs. absent from the v1.0 definition of done | §11.4 | `10` |
| C8 | `NYXO_HOME` relocation vs. per-OS roots for config and AI environments | EXT-01 | `08` |
| C9 | Anchor version reporting vs. exact-patch conformance claims | PY-01, PY-02 | `02` |
| C10 | 10% sidecar-overhead remediation with no phase that delivers it | §11.3 | `10` / ADR-0006 |

### 12.3 Features unrealistic for v1.0

Ordered by risk. Removing them from the **v1.0 gate** (not from the language design) is the recommended action.

1. Full `@web` framework surface (auth, CSRF, WebSocket, middleware, test client) inside Phase 7 — §11.4(1), EXT-02.
2. `@ui` native rendering on three OSes plus accessibility in the same release — §11.4(2), X-01.
3. `@gpu` with three backends — §11.4(3), `06` §9.3 already permits one.
4. PostgreSQL in the same gate as the package manager — §11.4(4), C7.
5. LSP + DAP at full quality in Phase 9 — §11.4(5), ROAD-01.
6. Signed self-hosted registry protocol including trust/revocation — §11.4(6), open decision.
7. CPython `pickle` interoperability — §11.4(7), COMPAT-02.
8. `sys.settrace` `f_locals` write-through on optimized frames — §11.4(8), hidden complexity §11.6(3).
9. The full 45-module "Must ship" L2 list by Phases 5–6 — COMPAT-01.
10. Whole-optimizer Phase 4 (two JITs + OSR + PGO + escape analysis + refcount elision) as one gate — ROAD-01.

### 12.4 Potential performance bottlenecks

See §11.5 (B1–B8). In order of expected impact: refcount traffic on copied `Value`s; safepoint/stack-map density at calls and every implicit allocation; stop-the-world cycle collection pauses; one execution lock against multi-core web throughput; process-pool serialization for `@parallel`; Tier 1 compile contention; code size from precise stack maps; and misleading debug-build measurements.

### 12.5 Hidden implementation complexity

See §11.6. The five most underestimated items: precise rooting across two backends; deopt correctness with observable side effects; PEP 667 `f_locals` write-through from optimized frames; `sys.settrace` line-event fidelity across tiers; and PEP 701 f-string tokenization. Each of these is a place where a plausible-looking implementation passes tests and silently violates semantics under load.

---

## 13. Final verdict

```text
APPROVED WITH CONDITIONS
```

**Conditions:** Σ1–Σ8 in §11.8 plus approval of the project license (Σ2).

**Scope of approval:** the architecture, the compatibility contract, the memory model, the tiered-execution strategy, the built-in feature design, the AI sidecar split, and the benchmark/claims methodology are approved as the basis for implementation **once the conditions are closed**. Nothing in this review approves implementation of v1.0, and no performance, conformance, or quality claim in the specification has been validated.

**Phase 1 does not begin automatically.** The project owner must (1) accept or reject each finding and condition, (2) resolve the license decision, and (3) explicitly authorize Phase 1. Until then the repository remains documentation plus its validator.

---

## Appendix A. Review coverage

| Reviewed artifact | Coverage | Notes |
|---|---|---|
| `README.md` | Full | Scope claims and status banner are accurate for the repository state |
| `docs/spec/00-overview.md` | Full | Contract, invariants P1/P2, dialects, profiles, glossary, open decisions |
| `docs/spec/01-lexical-and-grammar.md` | Full | Lexing, grammar coverage, extensions, AST contract, diagnostics, limits, Phase 1 gate |
| `docs/spec/02-python-compatibility.md` | Full | Levels, identity, oracle, corpus, waivers, divergence register, stdlib strategy, C ABI lane |
| `docs/spec/03-type-system.md` | Full | Type lattice, representations, inference, guards, effects, escape, strictness, numerics, soundness |
| `docs/spec/04-runtime-and-memory.md` | Full | Objects, containers, RC/GC, roots, allocation, finalization, exceptions, frames, calls, generators, imports, threads, capabilities |
| `docs/spec/05-compiler-pipeline.md` | Full | Crates, HIR/TIR/MIR, tiers, AOT, OSR, passes, PGO, deopt, diagnostics, incremental/reproducible, security, gates |
| `docs/spec/06-builtins.md` | Full | All nine directives, `.py` equivalents, integration rules, phase map, limitations |
| `docs/spec/07-ai-engine.md` | Full | UX contract, `locate`, planning, training, evaluation, artifacts, sidecar, safety, CLI, gates |
| `docs/spec/08-cli-and-tooling.md` | Full | Commands, exit codes, config, packages, LSP/DAP, installation, gates |
| `docs/spec/09-performance-and-benchmarks.md` | Full | Suite, comparators, harness, statistics, manifests, regression gates, anti-cheating, claims, envelope |
| `docs/spec/10-roadmap.md` | Full | Phases 0–10, workstreams, risk register, open decisions, v1.0 non-goals |
| `docs/spec/grammar-extensions.ebnf` | Full | Five productions, integration points, recognition notes |
| `docs/spec/requirements-traceability.yaml` | Full structure | 37 requirements, 16 artifacts, 11 gates, 7 open decisions |
| `docs/adr/0001`–`0008`, `docs/adr/README.md` | Full | Decisions, consequences, alternatives, revisit criteria |
| `docs/phases/phase-0-report.md` | Full | Validation evidence, limitations, next-phase entry conditions |
| `tools/validate_docs.py` | Reviewed | Structure and link validation only; not a conformance tool |

**Not performed (out of scope for this review):** legal/licensing opinion; security penetration testing; accessibility audit; any execution of CPython 3.13 for differential behavior; any compiler, runtime, or benchmark work. The environment has no Rust toolchain and no LLVM installed, so no architectural claim here is backed by a compilation spike; the JIT-01 rooting question in particular remains a *risk to be retired by spike*, not a proven blocker.

**Repository state after this review:** one file added (`docs/phases/phase-0-independent-review.md`). No existing file was modified, and no compiler, runtime, or stdlib directory exists.
