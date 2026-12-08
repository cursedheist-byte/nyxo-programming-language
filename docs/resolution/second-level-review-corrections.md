# Second-level review corrections

> **Status:** PROPOSED. Second correction package for Phase 0. It answers A–F of the second-level architectural review of the five first-level deliverables. Nothing in it is accepted; no ADR is filed; `docs/spec/`, `docs/adr/` and `docs/phases/` are unmodified.
> **Reads with:** [critical-findings-resolution.md](critical-findings-resolution.md), [proposed-adr-register.md](proposed-adr-register.md), [decorator-semantics.md](decorator-semantics.md), [grammar-corrections.ebnf](grammar-corrections.ebnf), [finding-resolution-matrix.md](finding-resolution-matrix.md).
> **Deliverables of this package:** this document, [parser-recovery-rules.md](parser-recovery-rules.md), [directive-binding-semantics.md](directive-binding-semantics.md), [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md), [ai-dataflow-contract.md](ai-dataflow-contract.md), and the “Second-level amendment proposals” appendix of the register.
> **Approval material and readiness audit:** [approval-sheet.md](approval-sheet.md), [cranelift-spike-decision-brief.md](cranelift-spike-decision-brief.md), [implementation-readiness-audit.md](implementation-readiness-audit.md), [implementation-roadmap.md](implementation-roadmap.md).

## 1. What the second level found

The first-level package answered the three Criticals. The second level asked whether those answers are *specifications* or *summaries*, and found six areas where a parser implementer or a code generator would still have to invent behaviour:

| # | Area | The question the first level left open | Document |
|---|---|---|---|
| A | grammar and diagnostics | a code was named, but not when it fires, how far recovery goes, in what order codes compete, or what the spans are; P4 demanded a shadowing test for productions that contain no name | [parser-recovery-rules.md](parser-recovery-rules.md) |
| B | directive identity | the name is not reserved, but nothing says what “is the directive” is compared against, what rebinding does, or how often the expression runs | [directive-binding-semantics.md](directive-binding-semantics.md) |
| C | Tier 1 GC and deopt | the ADR relies on a register mask and on passing a 16-byte `Value` to a helper; neither is available as assumed | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) |
| D | guard invalidation | a module epoch and a per-guard bitmap are both named, their interaction is not, and a deopt frequency is implied that the design never measures | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §10 |
| E | AI dataflow | three statements and three objects, but no statement fixes which dataset `train model` uses when a model was created before a second `locate` | [ai-dataflow-contract.md](ai-dataflow-contract.md) |
| F | five ADRs | spike criteria and “identical bytes” claims that are not falsifiable as written | appendix F of the register |

## 2. A — diagnostics become a procedure

Three checks, one recovery function, one precedence table:

| Check | Fires on | Code | Where |
|---|---|---|---|
| **D** | decorator list longer than 1, target is not a definition | `NYX1005` | at the NEWLINE of the last decorator |
| **T** | target cannot carry a statement directive, or the value form's RHS loads its directive's own name | `NYX1007` | at the target's first token |
| **S** | assignment target is not a single target | `NYX1008` | at the target span |

Every diagnostic is emitted only after the statement has been consumed to the checkpoint `C(T)`: the first logical-line NEWLINE, or the end of a compound body. No statement receives two primary codes; where two rules compete, the precedence table decides. `@a @b return 1` is `NYX1005`. `@speed for a, b in rows:` is `NYX1007`, because the placement is wrong before the loop target is examined.

P4 is restated, not weakened: a production is tested in each category that applies to it (POS, GATE, SHADOW, NEG, MISUSE, REC, SPAN), with an applicability table generated from the grammar. A cell marked *not established* must carry a reason, and “cannot appear in valid Python” is only a legal reason for `SHADOW`, only when the production contains no `NAME`.

## 3. B — identity without the compiler holding an opinion

| Layer | Source of truth | Used by |
|---|---|---|
| may this syntax exist here? | the directive dictionary, used only by diagnostics | parser, `nyxo check` |
| which object runs? | the resolved binding, compared by identity at run time | the program |
| what code is emitted? | one expression, the same for every decorator: `with D:` or `D(rhs)` | lowering |

Because the emitted code never depends on the resolved binding, the compiler and the runtime cannot disagree. Rebinding is ordinary Python, so `display = other` runs `other` and `nyxo check` says so. Aliases work by identity. The decorator expression is evaluated exactly once, before the RHS.

## 4. C — the Tier 1 contract, corrected

Two assumptions in ADR-0012 as filed are wrong, and a spike that merely proved “a mask can be produced” would have caught neither. Area D is the second half of the same document, §10.

| Assumption | Why it fails | Correction |
|---|---|---|
| a `u64` register mask names which registers hold roots | a mask is a presumed live-in set, and one wrong bit either frees a live object or retains a dead one | frame slots are the only precise root store; registers hold temporaries only between two safepoints |
| a helper receives a `Value` | a 16-byte aggregate's passing mode is a rustc-internal, target-specific convention; the common observation (`i128` in a vector register) is **unverified here** and would not hold on 32-bit targets either | the call boundary uses a stated 8-byte `Word`, independent of any ABI inference; criterion C10 settles the observation per triple |

The shadow frame is specified field by field, with offsets, invariants, allocator and the GC walk. The spike criteria C1–C9 ask for a recovered root, a deopt that resumes at the exact stage, and a measured cost, none of which a mask can satisfy.

```text
Claim                                                          Status
one epoch comparison per guard region, not per guard            to be counted by D1
one module epoch bump per invalidating mutation                to be counted by D2
at most one deopt per region per epoch                         to be counted by D3
"deoptimization is rarely triggered"                           WITHDRAWN from ADR-0015
"shadow-stack removal is worth 3%+"                            unmeasured note, revisit trigger only
```

Every “to be counted” above is a design bound, not a measured result. The withdrawn sentence is removed rather than deferred; D4 is the finding that removed it, not an item still in flight.

## 5. E — the sketch stays three lines because the default is the correct case

The dataflow contract adds no concept; it makes the implicit path the right one. One `locate` registers exactly one dataset, so a bare `AI.create` selects it explicitly, logs it, and records its hash in the plan. `train` then re-validates that hash instead of re-selecting. A second `locate` does not silently change what an existing model trains on, and an ambiguous registry is `NYX7102` instead of a heuristic.

## 6. Dependencies

| Package | Needs | Blocks |
|---|---|---|
| [parser-recovery-rules.md](parser-recovery-rules.md) | grammar-corrections.ebnf | the parser's diagnostic tests (P9) and the fuzzing baseline (P8) |
| [directive-binding-semantics.md](directive-binding-semantics.md) | ADR-0011 and the directive dictionary | the ADR-0010 lowering implementation |
| [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) | ADR-0011 and ADR-0013 | the Cranelift spike, hence JIT-01 |
| [ai-dataflow-contract.md](ai-dataflow-contract.md) | `07` §3–§5 | Phase 8 only |

Nothing here blocks the four Phase-1 ADRs (0009, 0010, 0011, 0022). ADR-0011's `Value` convention is now stated precisely enough that ADR-0012 can no longer assume otherwise.

## 7. Register: dispositions, one label per item

Dispositions come from a closed set, and no item carries two of them:

| Label | Meaning |
|---|---|
| **closed by proposal** | answered in full inside this package; nothing external is needed to act on it |
| **closed by amendment** | the same, expressed as a field-level change to a numbered ADR |
| **withdrawn** | the original claim is removed, not left pending; the replacement is weaker and stated |
| **unverified** | the claim rests on an ABI or runtime observation this repository cannot reproduce; it is specified but not confirmed |
| **open** | cannot be closed without an artifact this repository does not contain |

| ID | Finding | Disposition | Evidence |
|---|---|---|---|
| A1 | `NYX1005` recovery | closed by proposal | recovery doc §4 |
| A2 | `NYX1007` recovery and spans | closed by proposal | recovery doc §5, §6.2 |
| A3 | `NYX1008` recovery and spans | closed by proposal | recovery doc §6.3 |
| A4 | error precedence | closed by proposal | recovery doc §7: eleven rules, two competition cases |
| A5 | P4 applicability | closed by proposal | recovery doc §9 |
| A6 | one primary diagnostic per statement | closed by proposal | recovery doc §8 |
| B1 | compile-time identity | closed by proposal | binding doc §3 |
| B2 | runtime lookup | closed by proposal | binding doc §5 |
| B3 | rebinding | closed by proposal | binding doc §6 |
| B4 | exact-once evaluation | closed by proposal | binding doc §7, four options, one adopted |
| B5 | capture versus verification | closed by proposal | binding doc §3 with §5 |
| B6 | aliases and imports | closed by proposal | binding doc §8 |
| C1 | actual register-root preservation | open, conditional on C1 | C contract §2, §9 |
| C2 | safepoint register-save protocol | closed by proposal | C contract §2, §3 |
| C3 | shadow frame layout | closed by proposal | C contract §2.2, field by field |
| C4 | 16-byte `Value` handling | closed by proposal | C contract §5 |
| C5 | platform helper ABI | closed by proposal | C contract §8 |
| C5a | the `i128`-in-a-vector-register observation behind C5 | unverified, assigned to C10 | C contract §2.1 |
| C6 | GC visibility of live values | closed by proposal | C contract §4 |
| C7 | deopt triggers | closed by proposal | C contract §6 |
| C8 | exact MIR resume | closed by proposal | C contract §6, stage rule |
| C9 | side-effect preservation | closed by proposal | C contract §7 |
| C10 | exceptions versus deopts | closed by proposal | C contract §8 |
| CA | the spike shows a recovery | open: a criterion cannot be met before the spike runs | C contract C1–C10 |
| D1 | epoch versus per-guard validity | closed by proposal | C contract §10 |
| D2 | guard-region dependencies | closed by proposal | C contract §10, `derived_from` |
| D3 | invalidation complexity | closed by proposal | C contract §10 |
| D4 | deopt frequency | **withdrawn**: the “rarely triggered” sentence is removed and replaced by a bounded claim | C contract §10 |
| E1 | `locate` loads a dataset | closed by proposal | E contract §2, §3 |
| E2 | `Dataset` representation | closed by proposal | E contract §3 |
| E3 | `AI.create` receives or discovers | closed by proposal | E contract §4 |
| E4 | which dataset `train` selects | closed by proposal | E contract §6 |
| E5 | configuration resolution order | closed by proposal | E contract §6, eight ordered steps |
| E6 | multiple datasets | closed by proposal | E contract §7 |
| E7 | missing or invalid datasets | closed by proposal | E contract §8 |
| F1a–c | ADR-0011 precision | closed by amendment | register F1 |
| F2a–d | ADR-0012 precision | closed by amendment | register F2 |
| F3a–d | ADR-0014 worker entry point | open: the mechanism can be named, its parity cannot be shown without an implementation | register F3 |
| F4a–c | ADR-0018 falsifiability | closed by amendment | register F4 |
| F5a–c | ADR-0022 separations | closed by amendment | register F5 |

| Tally | Count | Items |
|---|---|---|
| closed by proposal | 25 | A1–A6, B1–B6, C2–C10, D1–D3, E1–E7 |
| closed by amendment | 16 | F1a–c, F2a–d, F4a–c, F5a–c |
| withdrawn | 1 | D4 |
| unverified | 1 | C5a |
| open | 3 | C1, CA, F3 |
| **total** | **46** | every identifier in this table appears exactly once |

**Why the earlier “30 / 2 / 2” was wrong.** It counted *questions* in some places and *identifiers* in others, put D4 in two dispositions at once (“resolved as a non-claim” while also listed as withdrawn), and omitted C5a entirely. The rule now is one identifier, one label, and the tally above is the only accounting that is maintained.

| Artifact | Purpose | Status |
|---|---|---|
| C1–C10 | the Cranelift spike's exit criteria | not run |
| D1–D5 | guard counts the report must publish | not run |
| A1–A6, B1–B6, E1–E7 | Phase-specific test criteria | not run |

None of these is evidence that anything works. They are the criteria by which it will be judged.

## 8. Decisions the owner is asked to make

Thirteen decisions, grouped by what they gate. Each one lists its exact statement, where it lives, and what accepting or rejecting it changes. Phase 1 (the ADRs and the first parser) does **not** depend on any of them; the two that are irrecoverable once work starts are marked.

### 8.1 Must be settled before the named work starts

| # | Decision, exactly | Document and section | If accepted | If rejected | Blocks Phase 1? |
|---|---|---|---|---|---|
| D1 | Adopt three separate checks — D (multiple statement decorators), T (placement), S (target shape) — each with its own primary span, and recover to the checkpoint `C(T)`. | [parser-recovery-rules.md](parser-recovery-rules.md) §§2–6 | the parser has one specified procedure, and P9's diagnostic tests have expected spans to assert | each malformed statement needs an ad-hoc rule, and `NYX1005`/`NYX1007`/`NYX1008` spans become whatever the first implementer chose | no |
| D2 | Adopt the eleven-rule precedence table, so that no statement receives two primary codes. | [parser-recovery-rules.md](parser-recovery-rules.md) §7 | `@a @b return 1` is `NYX1005`, `@speed for a, b in rows:` is `NYX1007`, deterministically | two implementers legitimately emit different codes for the same file, and the conformance corpus cannot be byte-exact | no |
| D3 | Reject `@database db = database('path')` with `NYX1007` instead of treating the self-loading RHS as satisfied. | [parser-recovery-rules.md](parser-recovery-rules.md) §5.2 | the value form has exactly one RHS shape, and the error names the repair | `database(...)` is silently accepted, then the dataset is loaded twice (once by the RHS, once by the directive) | no |
| D4 | Replace the mandatory per-production shadow test with a **category applicability** table (POS, GATE, SHADOW, NEG, MISUSE, REC, SPAN), where “cannot appear in valid Python” is legal only for `SHADOW` and only when the production contains no `NAME`. | [parser-recovery-rules.md](parser-recovery-rules.md) §9 | every production gets tests that *can* fail; the matrix is generated and gaps carry reasons | P4 demands an impossible test (`@display`-style shadowing for `train_stmt`), which is either skipped silently or faked | no |
| D5 | Correct ADR-0012 so that frame slots are the only precise root store, registers hold temporaries only between two safepoints, and the helper boundary is an 8-byte `Word`. | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §2, §11 | the spike tests a protocol that is correct without any ABI inference | the spike spends its budget proving a register mask that §2 then discards, and the second spike is unscheduled | no, but **irrecoverable** once the spike starts |
| D6 | Replace the spike's exit criteria with C1–C10: a recovered root after a GC during the call, a deopt that resumes at the exact stage, an inspected ABI, and a *measured* cost. | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §9 | “the spike passed” means the mechanism works, not that a mask was printed | JIT-01 is closed on evidence that proves nothing about root safety | no, but **irrecoverable** once the spike passes |
| D7 | Withdraw ADR-0015's “deoptimization is rarely triggered” and publish only counted bounds (D1–D3). | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §10 | the spec stops asserting a performance property it never measures | a later report repeats an unmeasured claim as if it were a finding | no |
| D8 | Adopt identity-not-spelling for directive binding, with `.py`-identical rebinding (`display = other` runs `other`). | [directive-binding-semantics.md](directive-binding-semantics.md) §3–6 | the emitted code is identical for every decorator, so the compiler never judges, and rebinding parity is testable | a rebound `display` behaves differently in `.nyx` than in `.py`, and B3's parity test cannot be written | no |
| D9 | Adopt “the decorator expression is evaluated exactly once, before the RHS”, superseding the RHS-first sentence at `01` §5.3. | [directive-binding-semantics.md](directive-binding-semantics.md) §7 | one observable evaluation order, matching Python's decorator application order | two readings remain in force, and `01` §5.3 is the one a test would be written against | no |
| D10 | Adopt a per-interpretation dataset registry with explicit selection when more than one dataset is registered. | [ai-dataflow-contract.md](ai-dataflow-contract.md) §4, §5 | the sketch runs as written, and an ambiguous registry is an error rather than a guess | a notebook cell's `locate` silently changes another cell's `AI.create`, and the selection is order-dependent | no (Phase 8) |
| D11 | Adopt “the model is bound to the dataset it was created with; `train` re-validates instead of re-selecting”, and “one dataset per model in v1.0”. | [ai-dataflow-contract.md](ai-dataflow-contract.md) §6, §7 | plan hash and training data cannot diverge, and a change requires a new plan | two documents describe two different selections for the same `train model` | no (Phase 8) |

### 8.2 Already settled inside this package, recorded for sign-off

| # | Decision, exactly | Document and section | If accepted | If rejected | Blocks Phase 1? |
|---|---|---|---|---|---|
| D12 | Record the single-decorator rule and the four new codes `NYX1005`–`NYX1008`, which the first-level package introduced without an explicit ruling. | [decorator-semantics.md](decorator-semantics.md) §6.2 of [parser-recovery-rules.md](parser-recovery-rules.md) §4, §7 | the code table is complete and each code names one repair | the parser has no code to emit for two of its own stated errors | no |
| D13 | Keep `@gpu` and the PostgreSQL backend out of v1.0 (C7). | [critical-findings-resolution.md](critical-findings-resolution.md) C7 | v1.0's scope matches the perf targets it can actually meet | `@gpu` becomes a v1.0 obligation with no backend and no benchmark | no |

Two rules apply to all thirteen: none of them is provisional once a test is written against it, and none of them is a measurement. Rejecting D5, D6 or D7 late means re-litigating a spike result, not editing a document.

### 8.3 The six questions this package cannot answer

These are not decisions the package can recommend; they are the items §7 records as open or unverified, listed so they are not mistaken for settled.

| # | Item | Why it is not a decision | Who closes it |
|---|---|---|---|
| Q1 | C1 — are roots actually preserved | requires the spike's GC-stress run | the spike report, against C1–C4 |
| Q2 | CA — does the spike show a recovery | requires the spike to run | the spike report |
| Q3 | C5a — the aggregate-passing observation | requires a compiler; none is installed here | the spike, criterion C10 |
| Q4 | F3 — worker entry-point parity | requires an implementation of `@parallel` | the Phase 7 report, against F3a–d |
| Q5 | D4 — deopt frequency | withdrawn, not deferred: nothing further to answer | closed by this package |
| Q6 | PERF-01 envelope targets | first-level finding, outside this package's scope | the owner, before the perf workstream |

## 9. Refinements of first-level text

The first-level package resolved five contradictions (O1–O5). The second level adds none and refines two sentences:

| # | Where | First level says | Correction |
|---|---|---|---|
| N1 | ADR-0010, `06` §1.1 | the directive is “identified after name resolution”, which reads as a compile-time verdict | the compiler records a claim, and the runtime decides; the emitted code is identical either way |
| N2 | ADR-0012 acceptance criterion 1 | “register masks and shadow frames on three functions” | “root values recovered after a GC during a call, on three functions” |

## 10. What this package does not do

- It does not modify `docs/spec/*`, `docs/adr/*`, `docs/phases/*`, or the first-level deliverables. The only first-level file it touches is the register, and only by appending an appendix.
- It does not file an ADR, write compiler code, or start Phase 1.
- It claims no measurement. The Cranelift spike has not run, and no number here is a result.

## 11. The final report, in one table

| Area | Question | Answer | Status |
|---|---|---|---|
| A | when does each diagnostic fire, how far does recovery go, which code wins | three checks D, T, S; recovery to the checkpoint `C(T)`; eleven precedence rules | closed by proposal |
| A | P4 demanded a shadow test for productions with no name | category applicability gate | closed by proposal |
| B | what is identity, what is binding, what is rebinding, how often does the expression run | identity by object, binding by ordinary Python lookup, evaluation exactly once before the RHS | closed by proposal |
| C | are roots actually preserved across a GC-possible call | frame slots are the only precise root store; registers hold temporaries only between two safepoints | conditional on C1 |
| C | what does the spike have to show | recovered roots, a resume stage, a measured cost, not a mask | criterion accepted; demonstration pending |
| D | epochs, per-guard validity, dependencies, complexity, deopt frequency | two granularities, `derived_from`, O(1) epoch plus O(dead guards), and the rarity claim withdrawn | closed by proposal |
| E | how a dataset reaches training | one registered dataset is selected once at `AI.create`, recorded in the plan, re-validated at `train` | closed by proposal |
| F | five ADR defects | precise counters and mechanisms in appendix F | closed by amendment, except F3 which stays open |

## 12. Open questions carried to the owner

| # | Question | Recommended |
|---|---|---|
| 1 | Accept the single-decorator rule (D2 of the decorator document)? | yes |
| 2 | Accept `NYX1005`–`NYX1008` as new codes? | yes, they are disjoint and each names one repair |
| 3 | Accept the P4 restatement in place of the first-level sentence? | yes |
| 4 | Accept the Tier 1 correction before any spike is scheduled? | yes, spending spike budget on a mask that would then be discarded is the bigger risk |
| 5 | Accept that `@gpu` and the PostgreSQL backend stay out of v1.0 (C7)? | yes |
| 6 | Accept the C7 recommendation in the *dataflow* contract (one dataset per model in v1.0)? | yes |

All six are the owner's calls. Nothing in this package is binding until they are made.

## 13. Consistency pass (verification round)

Five things were checked after the package was first assembled, and four changed a document. The fifth confirmed the accounting. None of them changes a decision; they change what the package is allowed to *assert*.

| # | Check | Result | Correction applied |
|---|---|---|---|
| V1 | the `i128`-in-a-vector-register ABI observation | **not verifiable here**: no `rustc`, `cargo`, `clang`, `llc`, `llvm-config` or `gcc` is installed, and no Rust or LLVM tree exists in the usual install locations | no longer stated as a fact; §2.1 of the C contract separates the verified language fact from the unverified target-specific observation, names the two triples and the `CallConv`s it applies to, and assigns verification to criterion C10. The same pass found the claim described the wrong shape: ADR-0011's `Value` is a struct with a tag, not a bare union |
| V2 | ADR-0015's deopt-rarity status | the finding appeared as both “open” and “resolved as a non-claim” | one label now: **withdrawn**. The sentence is removed, not deferred; the substitute claim is explicitly bounded, and D5 forbids a report from re-introducing it |
| V3 | the “30 / 2 / 2” tally | **wrong**: it mixed questions with identifiers, counted D4 twice, and omitted C5a | §7 is rebuilt on a closed label set and counts identifiers: 25 closed by proposal, 16 closed by amendment, 1 withdrawn, 1 unverified, 3 open, 46 in total. Disclosed rather than quietly corrected, because the wrong number was in the record |
| V4 | all decisions carry statements, locations, and both consequences | the eight decisive ones did; the four rulings already settled in the package, and the C7 scope decision, did not | §8 now lists all thirteen, with a document and section, an accept consequence, a reject consequence and a Phase-1 answer for each |
| V5 | claims that no artifact supports | the two “measured by D1–D3” entries implied results | reworded to “to be counted by”; no criterion in this package has been run |

Two further statements were softened rather than kept, because they asserted a mechanism the repository cannot demonstrate: the guard section no longer claims that “at which point there is no deopt at all”, and the C contract no longer offers to pass a `Value` to a helper by reference to the platform ABI.

## 14. Approval record

| Field | Value |
|---|---|
| Package status | PROPOSED |
| Areas answered | A, B, C, D, E, F |
| Closed by proposal | 25 |
| Closed by amendment | 16 |
| Withdrawn | 1 (D4, the ADR-0015 rarity sentence) |
| Unverified, assigned to a spike criterion | 1 (C5a) |
| Open | 3 (C1, CA, F3) |
| Decisions prepared | 13, none made |
| Phase 1 state | still NOT AUTHORIZED |
| Approved by | _pending_ |
| Date | _pending_ |
