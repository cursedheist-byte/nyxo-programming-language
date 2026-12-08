# Approval sheet: the 13 pending decisions

> **Status:** PREPARED FOR OWNER APPROVAL. Nothing here is decided. Each row is one decision, extracted from [second-level-review-corrections.md](second-level-review-corrections.md) §8 and its source documents.
> **Reading rule:** “prevents X in code” never means X is currently prevented, because no code exists. Every claim below is about what a future implementation would be permitted to do.

## 1. How to read a row

| Field | Meaning |
|---|---|
| Options | the alternatives a decision actually has, including “do nothing” where that is coherent |
| Advantages / disadvantages | technical, for the option recommended in the source document |
| Accept / reject | what happens to the *documents* and to a future implementation |
| Before Phase 1 | whether the first parser cannot be written honestly without it |
| Reversible | whether the choice can be revisited without discarding work that was built on it |

## 2. Block A — front end (Parser and diagnostics)

### D1 — Three separate checks D, T, S, one recovery checkpoint

| Field | Content |
|---|---|
| Plain meaning | A malformed decorated statement gets exactly one error code, chosen by a stated test: D (more than one decorator), T (allowed here or not), S (target shape). The parser then skips to the end of that statement and keeps going. |
| Options | (a) three checks, one checkpoint, as proposed; (b) one catch-all “bad decorator” code; (c) leave recovery to the implementer |
| Advantage | the diagnostics are testable with concrete spans; recovery is linear and provably terminating (§8 progress rule) |
| Disadvantage | more parser code than one catch-all code, and spans must be tracked precisely |
| If accepted | [parser-recovery-rules.md](parser-recovery-rules.md) becomes the normative procedure; P9's tests have expected spans |
| If rejected | each implementer invents recovery, and two parsers legitimately disagree on the same file |
| Before Phase 1 | **yes** |
| Reversible | mostly: adding codes later is cheap, but changing an already-tested span contract is not |

### D2 — Eleven-rule precedence table, one primary code per statement

| Field | Content |
|---|---|
| Plain meaning | When two problems exist in one statement, a fixed table decides which one is reported. Never two. |
| Options | (a) the proposed table; (b) report every problem found; (c) report the first detected |
| Advantage | deterministic order, so a conformance corpus can assert exact diagnostics |
| Disadvantage | a second real problem in the same statement is deferred to the second parse pass |
| If accepted | `@a @b return 1` is `NYX1005`; `@speed for a, b in rows:` is `NYX1007`, always |
| If rejected | the same file can produce different first errors depending on parser internals |
| Before Phase 1 | **yes** |
| Reversible | yes while the corpus is small; no once diagnostics are asserted byte-exactly |

### D3 — Reject `@database db = database('path')` with `NYX1007`

| Field | Content |
|---|---|
| Plain meaning | The value form is `db = database(rhs)`; the RHS is *data*, never a directive call that would itself load the dataset. |
| Options | (a) reject with `NYX1007`; (b) allow it and define double-loading; (c) allow it only when the path is identical |
| Advantage | one meaning for the RHS, and the error message names the repair |
| Disadvantage | an author who wrote the self-loading form must change their line |
| If accepted | the value form has exactly one shape |
| If rejected | the same dataset can be loaded twice with two different lifetimes, and `01` §5.4 would need a new rule |
| Before Phase 1 | **yes** (it is a parse-level rejection) |
| Reversible | yes: relaxing a rejection is backward-compatible |

### D4 — P4 becomes a category-applicability gate

| Field | Content |
|---|---|
| Plain meaning | Each grammar production is tested in the categories that make sense for it, not in a mandatory fixed list. “No shadowing test possible” must carry a reason that is itself checked. |
| Options | (a) the applicability gate; (b) mandatory shadow test for every production; (c) no coverage gate |
| Advantage | every test *can* fail; the matrix is generated, and gaps are auditable |
| Disadvantage | requires the generator to read the grammar file and to reason about `NAME` presence |
| If accepted | the coverage matrix becomes a Phase 1 artifact |
| If rejected | P4 demands an impossible test for e.g. `train_stmt` shadowing, which is skipped silently or faked |
| Before Phase 1 | **yes** (the tests are written in Phase 1) |
| Reversible | yes, it is a test-plan decision, not a language decision |

### D12 — Record the single-decorator rule and codes `NYX1005`–`NYX1008`

| Field | Content |
|---|---|
| Plain meaning | Write down two rulings the first-level package already made implicitly: one statement decorator per statement, and the four error codes for the ways that rule can break. |
| Options | (a) record them; (b) allow stacked statement decorators later; (c) renumber the codes |
| Advantage | the parser has a defined code for every error it is required to emit |
| Disadvantage | the code table grows by four entries, and codes are expensive to change later |
| If accepted | the code table is complete for Phase 1 |
| If rejected | two of the parser's own stated errors have no code |
| Before Phase 1 | **yes** |
| Reversible | no, once a corpus asserts the numbers |

### D8 — Identity-not-spelling, `.py`-identical rebinding

| Field | Content |
|---|---|
| Plain meaning | A directive is recognised by *which object the name resolves to at run time*, not by how it was spelled at compile time. Reassigning `display` behaves exactly as it would in Python. |
| Options | (a) identity, compiled code independent of the binding; (b) spelling, so the compiler locks the directive and rebinding is an error; (c) spelling, but rebinding silently ignores the new value |
| Advantage | the emitted code is the same for every decorator, so compiler and runtime cannot disagree; `.py` parity is testable |
| Disadvantage | a user who rebinds a directive gets no protection and no warning beyond `nyxo check` |
| If accepted | [directive-binding-semantics.md](directive-binding-semantics.md) governs; B3 is a differential test against `.py` |
| If rejected | `.nyx` and `.py` diverge for a rebound name, which is a compatibility regression |
| Before Phase 1 | no (it is a lowering and runtime rule) |
| Reversible | no, once anything relies on rebinding behaviour |

### D9 — Decorator expression evaluated exactly once, before the RHS

| Field | Content |
|---|---|
| Plain meaning | In `db = database(rhs)`, the decorator is worked out first and only once, then the right-hand side. |
| Options | (a) once, before the RHS; (b) once, after the RHS; (c) twice (lookup + call) |
| Advantage | matches Python's decorator application order and removes an ambiguity in `01` §5.3 |
| Disadvantage | it supersedes a sentence already in the specification, which must be recorded as superseded, not silently changed |
| If accepted | one observable order, testable with a side-effecting decorator |
| If rejected | two orders remain in force and whichever is implemented will contradict one document |
| Before Phase 1 | no |
| Reversible | no: it is an observable execution-order property |

## 3. Block B — Tier 1 runtime and JIT

### D5 — Frame slots are the only precise root store; `Word` at the helper boundary

| Field | Content |
|---|---|
| Plain meaning | Stop assuming a CPU-register mask tells the collector which registers hold pointers. Spill every live value into its described shadow-frame slot before any call that could collect, and pass an 8-byte word. |
| Options | (a) the shadow-slot protocol; (b) a register-mask protocol; (c) conservative stack scanning |
| Advantage | correctness holds without any ABI inference; verifiable by a stress test |
| Disadvantage | extra stores on the critical path, whose size must be measured (C9) |
| If accepted | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §2 governs the spike |
| If rejected | the spike proves a mask the protocol then abandons, and no one knows whether the alternative is safe |
| Before Phase 1 | no (Phase 4), but **must precede the spike** |
| Reversible | **no**, see [cranelift-spike-decision-brief.md](cranelift-spike-decision-brief.md) |

### D6 — The spike must prove a recovery, not a mask

| Field | Content |
|---|---|
| Plain meaning | “The JIT works” means a GC ran in the middle of generated code and the live object was found again with the same address, and a failed fast path resumed at the right step. Not “a register mask printed”. |
| Options | (a) criteria C1–C10; (b) “mask obtainable and frame emittable” (as ADR-0012 says today); (c) rely on the JIT author's judgement |
| Advantage | the exit criteria can only be met by a working mechanism |
| Disadvantage | a heavier spike, and a plausible-looking prototype will *fail* the criteria |
| If accepted | JIT-01 can only be closed on evidence |
| If rejected | JIT-01 is closed on a criterion that proves nothing about root safety, the largest correctness risk in the project |
| Before Phase 1 | no, but **must precede any spike run** |
| Reversible | **no**: a spike “passed” under the old criteria cannot be un-passed |

### D7 — Withdraw ADR-0015's “rarely triggered”; publish counted bounds only

| Field | Content |
|---|---|
| Plain meaning | The spec said deoptimization is rarely triggered. Nothing measures that. Remove the sentence; keep only statements that a counter can check. |
| Options | (a) withdraw and substitute a bounded claim; (b) keep it as an expectation; (c) measure it later and leave the sentence |
| Advantage | the specification stops asserting a performance property it never measures |
| Disadvantage | one fewer favourable statement about the design |
| If accepted | D1–D3 counts replace it |
| If rejected | a release report can repeat an unmeasured claim as a finding, which is exactly the failure mode the first-level review named |
| Before Phase 1 | no |
| Reversible | yes, but any reinstatement needs its own measurement |

## 4. Block C — AI engine

### D10 — Per-interpretation dataset registry, explicit selection when ambiguous

| Field | Content |
|---|---|
| Plain meaning | `locate` registers a dataset for the current interpreter run. If exactly one is registered, `AI.create` uses it. If two, it is an error that tells you to pass `dataset=`, rather than a guess. |
| Options | (a) per-interpretation registry with an ambiguity error; (b) process-global registry; (c) require an explicit dataset always |
| Advantage | the three-line sketch in the brief still runs, and selection is deterministic |
| Disadvantage | an implicit selection exists at all, which is one concept the developer never sees until it fails |
| If accepted | [ai-dataflow-contract.md](ai-dataflow-contract.md) §4–§5 governs Phase 8 |
| If rejected | notebook cells become order-dependent, and the sketch in the brief does not run |
| Before Phase 1 | no (Phase 8) |
| Reversible | yes before Phase 8; no after datasets are registered by user code |

### D11 — The model is bound to its dataset; `train` re-validates instead of re-selecting

| Field | Content |
|---|---|
| Plain meaning | A model records which dataset it was created with. Later `locate` calls never silently change what `train` trains on; a changed file is an error, not a silent re-plan. |
| Options | (a) binding by hash; (b) re-select at `train`; (c) re-select only if the model has no dataset |
| Advantage | the plan hash and the training data can never diverge |
| Disadvantage | to train on new data the user must create a new model, which is one more step |
| If accepted | `NYX7103` covers a stale hash, and no run starts |
| If rejected | two documents describe two different selections for the same `train model` |
| Before Phase 1 | no (Phase 8) |
| Reversible | yes before Phase 8 |

## 5. Block D — scope

### D13 — `@gpu` and the PostgreSQL backend stay out of v1.0

| Field | Content |
|---|---|
| Plain meaning | Two advertised capabilities are deferred to Phase 9 rather than promised for v1.0. |
| Options | (a) defer both; (b) promise `@gpu` in v1.0; (c) promise PostgreSQL in v1.0 |
| Advantage | v1.0's scope matches what can be delivered and measured |
| Disadvantage | two bullet points of the brief are delivered later than the rest |
| If accepted | Phase 7 is built-ins, Phase 9 is ecosystem |
| If rejected | `@gpu` becomes a v1.0 obligation with no backend, no reference hardware and no benchmark |
| Before Phase 1 | no |
| Reversible | yes: adding a deferred feature earlier is always possible |

## 6. Summary

| ID | Blocks Phase 1 | Reversible | Recommended by the package |
|---|---|---|---|
| D1 | yes | mostly | accept |
| D2 | yes | while small | accept |
| D3 | yes | yes | accept |
| D4 | yes | yes | accept |
| D12 | yes | no | agree |
| D8 | no | no | accept |
| D9 | no | no | accept |
| D5 | no, but before the spike | no | accept |
| D6 | no, but before the spike | no | accept |
| D7 | no | yes | accept |
| D10 | no | yes (before Phase 8) | accept |
| D11 | no | yes (before Phase 8) | accept |
| D13 | no | yes | accept |

Five decisions block Phase 1. Three are irreversible once code is written against them. Two share one spike, described in the companion brief.
