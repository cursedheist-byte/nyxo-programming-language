# Finding resolution matrix — all 43 review findings

> **Status:** PROPOSED. Dispositions only; no specification, ADR, or roadmap file has been modified. Companion: [critical-findings-resolution.md](critical-findings-resolution.md).
> **Source:** `docs/phases/phase-0-independent-review.md` §3 (43 findings: 3 Critical, 19 High, 18 Medium, 3 Low).

## Disposition vocabulary

| Code | Meaning | Exit condition |
|---|---|---|
| **A — Resolved by proposal** | a complete mechanism with acceptance criteria exists in this package | owner accepts; the named amendment is applied |
| **B — Conditional** | the mechanism is proposed but an amendment is still to be drafted, or the finding is only partly covered | amendment written and reviewed |
| **C — Deferred to phase** | correct to fix later; fixing now would be speculative | closed at the phase gate with evidence |
| **D — Owner decision** | a scope or policy choice only the owner can make | decision recorded in the roadmap or an ADR |

## Summary

| Disposition | Critical | High | Medium | Low | Total |
|---|---|---|---|---|---|
| A — Resolved by proposal | 3 | 11 | 4 | 1 | 19 |
| B — Conditional | 0 | 6 | 11 | 2 | 19 |
| C — Deferred to phase | 0 | 0 | 2 | 0 | 2 |
| D — Owner decision | 0 | 2 | 1 | 0 | 3 |
| **Total** | **3** | **19** | **18** | **3** | **43** |

Recounted from the per-finding rows: A = 19, B = 19, C = 2, D = 3; severity totals 3 Critical, 19 High, 18 Medium, 3 Low. The rows are authoritative if the two ever disagree.

## Matrix

| ID | Sev | Finding | Disp. | Proposed action | Target | Verification |
|---|---|---|---|---|---|---|
| DEC-01 | Critical | Missing architectural decision records | A | 14 ADRs, ADR-0009–0022, one per register item M1–M14 | Before Phase 1 | ADR register acceptance criteria 1–5; M↔ADR bijection |
| IR-01 | Critical | Incompatible statement-decorator models | A | `decorator-semantics.md` + ADR-0010; one decorator, two classes | Before Phase 1 | tests T1–T15; single `DecoratedStmt` node |
| X-03 | Critical | Phase 1 grammar and AST gate not implementable | A | `grammar-corrections.ebnf` F1–F6, recognition rules, provenance, P1–P10 | Before Phase 1 | P1–P10 with committed artifacts |
| PY-01 | High | Patch-level compatibility claimed but not deliverable | B | pin the exact 3.13 patch in `02` §5 and in the harness; publish it in `sys.version_info` and every report | Phase 2 | harness records the patch; a test asserts the string |
| PY-02 | High | `sys.version_info` impersonation is a one-way door | B | add a governance rule: impersonation is a compatibility claim, versioned per release, revocable only by ADR; expose `sys.implementation.name` as `nyxo` | Phase 2 | `00`/`02` amendment; a test asserts both fields |
| PY-03 | High | No fidelity contract for reflection | A | ADR-0016 reflection matrix with stored/computed/deopt-trigger states | Phase 5 | matrix tests; `dataclasses`/`enum`/`inspect` suites |
| PY-04 | Medium | PEP 695 semantics absent from lowering | C | parse type parameters in Phase 1, specify `__type_params__` and lazy evaluation at Phase 5 | Phase 5 | `01`/`05` amendment; generic-alias tests |
| GR-01 | High | Grammar does not match the placement matrix | A | F1 `plain_assignment`, F2 `expression_only_stmt`, F4 decorator split | Before Phase 1 | P4 positive/negative matrix per production |
| GR-02 | High | `train`/`call` need unbounded lookahead | A | F5/F6 fixed shapes; two-token recognition rules | Before Phase 1 | P5 recognition-safety tests |
| GR-03 | Medium | Grammar delta not mechanically checkable | A | one corrected grammar file; test matrix generated from it | Before Phase 1 | P4 generated coverage |
| GR-04 | Medium | Unspecified lexer obligations | C | write the lexer-obligation table (PEP 701 f-strings, soft keywords, indentation categories) as a Phase 1 entry deliverable | Before Phase 1 | table committed before parser work |
| AST-01 | High | One AST, two dialects, no provenance | A | per-node `origin` and root `dialect`; `Desugared` + `origin_site` | Before Phase 1 | P6 provenance assertions |
| AST-02 | Medium | Source-map omissions | B | complete the source-map contract: end positions, UTF-16 derivation, synthetic spans, trivia ownership | Phase 1 | span round-trip on the corpus (P3) |
| AST-03 | Low | `SourceFile` stores raw and normalized text without a rule | B | define one canonical text plus an offset index; raw retained only for diagnostics | Phase 1 | a test asserts slicing equivalence |
| TYPE-01 | High | Guard state has no representation or cost model | A | ADR-0015: `GuardId`, per-module table, epoch invalidation | Phase 4 | guard tests 1–4 |
| TYPE-02 | Medium | "Proven types" rest on an unspecified analysis | B | specify the dataflow analysis (must/may, fixpoint, widening) in `03` §4 | Phase 4 | analysis termination and precision tests |
| TYPE-03 | Medium | Soundness policy does not define the proof boundary | B | state what a proof covers (types, effects, races) and what it does not | Phase 4 | `03` amendment; waiver rules |
| RT-01 | High | No object-layout ADR or size budget | A | ADR-0011: 16-byte `Value`, tag partition, 8-byte header | Phase 2 | compile-time size assertions; tag-enumeration test |
| RT-02 | High | Cycle collection has no scheduling model | B | add a scheduling section to `04` §5: trigger, pause budget, interruption points | Phase 2 | pause-time benchmark; stress test |
| RT-03 | Medium | Refcount policy beyond saturation unspecified | A | ADR-0011: non-atomic, saturating, single allocator | Phase 2 | saturation test; debug balance tests |
| JIT-01 | High | Cranelift rooting/safepoint assumption unverified | A | ADR-0012 shadow root stack + Phase 1 spike gate | Before Phase 3 | spike report; GC stress in Tier 1 |
| JIT-02 | High | Tier 1 under-specified relative to Tier 2 | A | ADR-0012: Tier 1 conservative, helper ABI, deopt-only failure | Before Phase 3 | spec amendment; deopt test |
| JIT-03 | High | Safepoint obligations incomplete; one unimplementable | B | adopt ADR-0012 §4 and amend `04` §4.4/§5.1 (open contradiction O1) | Phase 3 | `MemoryError`-at-safepoint test |
| TD-01 | Medium | Tiering decision framework undocumented | B | document thresholds, OSR rules, and per-tier budgets in `05` §6.1 | Phase 3 | threshold table; tier-up test |
| TD-02 | Medium | Deopt tables need a versioned format | A | ADR-0013 `NYXMETA v1` shared by JIT cache and AOT | Phase 3 | round-trip, corruption refusal, AOT fallback |
| COMPAT-01 | High | L2 must-ship matrix wider than delivering phases | B | split into M1/M2/M3 tiers with effort classes; Phase 6 gate references M1 | Phase 5 | tiered matrix; gate wording |
| COMPAT-02 | Medium | Subset boundaries unstated for four modules | B | ADR-0017 splits internal format from `pickle`; add per-module subset tables | Phase 7 | subset tables; excluded names raise |
| CONC-01 | High | `@parallel` backends cannot share semantics | A | ADR-0014 snapshot bootstrap, values-not-identities, ordered errors | Phase 7 | digest equality at 1/2/8 workers; `is` false |
| CONC-02 | Medium | Event loop, UI thread, execution lock unmodelled | B | add a threading-model section to `04` §10.3 | Phase 5 | deadlock integration test |
| EXT-01 | Medium | Directive identity specified three ways | B | ADR-0010 gives one rule; still split `00` §4.5 policy into `08` | Before Phase 1 | one normative rule; shadowing tests T7 |
| EXT-02 | Medium | Integrated services lack limit and error defaults | B | defaults table per directive plus the ADR-0020 taxonomy | Phase 7 | each default enforceable; exception type asserted |
| AI-01 | High | Sidecar determinism needs a per-configuration contract | A | ADR-0018 measured determinism classes and matrix | Phase 8 | doctor check; report cannot claim unmeasured class |
| AI-02 | Medium | Sidecar pin rotation and licensing have no owner | A | ADR-0019 lifecycle, NOTICE automation, CVE reporting | Phase 8 | stale NOTICE fails CI; doctor reports age |
| SEC-01 | High | Capability model advisory, not containment | B | ADR-0009 audit/enforcement split; still edit `07` §7.4 claim and `04` §11 | Before Phase 1 (audit) | enforcement matrix; exit 7 test |
| SEC-02 | Medium | JIT and runtime hardening incomplete | B | add cache integrity, code lifetime, recursion checks, MIR fuzzing to `05` §11/§12 | Phase 4 | corrupted-cache refusal; recursion test |
| X-01 | High | Three-OS delivery not risk-managed per component | A | ADR-0021 platform matrix with blocking external prerequisites | Phase 1 (matrix) | every cell assigned; phase reports reproduce it |
| X-02 | Medium | No cost model or cut line | D | owner adds effort classes and an ordered cut line to `10` §15 | Before Phase 1 | three deliverables listed in sacrifice order |
| PERF-01 | High | Envelope targets not credible, not risk-linked | D | owner classifies each risky target as gating or aspirational; add assumption/falsifier per row | Before Phase 4 | revised `09` §10.1 table |
| PERF-02 | Medium | Benchmark methodology omissions | B | fairness-review template, two CI tiers, thermal protocol | Phase 4 | template filled; noise policy in CI |
| ROAD-01 | High | Phase 4 bundle unrealistic; Phase 9 mixes risk | D | owner splits Phase 4 into 4a–4d and Phase 9 into 9a/9b; add amendment procedure | Before Phase 4 | sub-gates in `10` and traceability |
| AUD-01 | Medium | Sidecar outside the conformance contract | B | sidecar boundary section in `02` §5; verifiable environment manifest | Phase 8 | `runs verify`; drift detection |
| DOC-01 | Low | Traceability lacks evidence and sign-off | A | ADR-0022 adds `evidence`, `verified_by`, `waiver` | Before Phase 1 | validator rejects bare `verified` |
| DOC-02 | Low | Editorial contradictions | B | rewrite `04` §4.4 allocator sentence; encode the version-check exception | Phase 1 | zero validator warnings |

## Mapping to the review's conditions

| Condition | Findings it closes | Status after this package |
|---|---|---|
| Σ1 (four ADRs) | DEC-01, IR-01, RT-01, RT-03, JIT-01, SEC-01, TYPE-01 | proposal complete; acceptance pending |
| Σ2 (license) | — | **not addressed here**; owner and counsel only |
| Σ3 (grammar, recognition, lexer table) | GR-01, GR-02, GR-03, GR-04, X-03 | grammar and recognition done; lexer table deferred (C) |
| Σ4 (AST provenance, source map) | AST-01, AST-02 | provenance done; source-map completion conditional (B) |
| Σ5 (Tier 1 contract, spike) | JIT-01, JIT-02, JIT-03 | ADR-0012 complete; JIT-03 amendment conditional |
| Σ6 (phase split, cut line) | ROAD-01, X-02 | owner decision (D) |
| Σ7 (L2 tiers, web target) | COMPAT-01, PERF-01 | conditional (B) and owner decision (D) |
| Σ8 (guards, directive rule) | TYPE-01, EXT-01 | ADR-0015 complete; EXT-01 partially conditional |

Σ1 also names `RT-05`. The review's finding index contains `RT-01`–`RT-03` only, so `RT-05` is a dangling cross-reference in the condition table, not a 44th finding. It is recorded here rather than silently dropped; the owner may wish to correct Σ1 when the conditions are next edited.

## Honest accounting

- **Nineteen findings — the three Critical and sixteen others — have a fully specified resolution in this package.** Most of the High-severity ones reached this state because their mechanism was already half-written in the specification and needed a decision rather than new design.
- **Nineteen findings remain conditional** because the mechanism exists but the owning document has not been amended. That is deliberate: the owner asked for proposals, not edits.
- **Three require owner decisions** that no technical document can make: the phase decomposition, the cost model, and which performance targets gate v1.0.
- **Two findings are deferred.** PY-04 (PEP 695 semantics) belongs to the phase that owns generics, and GR-04 (lexer obligations) should be derived from the pinned corpus rather than guessed.
