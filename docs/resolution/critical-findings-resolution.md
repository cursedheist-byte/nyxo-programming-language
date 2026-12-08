# Phase 0 critical findings — resolution proposal

> **Status:** PROPOSED. Awaiting project-owner approval. **Phase 1 is not authorized and does not start from this document.**
> **Scope:** the three Critical findings of `docs/phases/phase-0-independent-review.md` — DEC-01, IR-01, X-03 — plus the dependency structure that ties them to the rest of the review.
> **What this document is not:** it is not an amendment. No file under `docs/spec/`, `docs/adr/`, or `docs/phases/` has been modified, no ADR has been filed, no compiler code exists, and no claim in the review has been re-tested. It is a decision package for the owner.

## Deliverables and how they fit

| File | Resolves | Contents |
|---|---|---|
| `critical-findings-resolution.md` (this file) | DEC-01, IR-01, X-03 | the three resolutions, alternatives, dependencies, contradiction audit, acceptance |
| [proposed-adr-register.md](proposed-adr-register.md) | DEC-01 | fourteen ADR proposals, ADR-0009–ADR-0022, one per missing decision M1–M14 |
| [decorator-semantics.md](decorator-semantics.md) | IR-01 | one normative execution model, classification of all nine directives, protocols, tests |
| [grammar-corrections.ebnf](grammar-corrections.ebnf) | X-03 (grammar half) | corrected extension grammar with six documented fixes |
| [finding-resolution-matrix.md](finding-resolution-matrix.md) | all 43 | disposition, owner, dependency, and verification for every review finding |

## Summary of the three resolutions

| Finding | Problem in one line | Proposed resolution | Residual risk |
|---|---|---|---|
| DEC-01 (Critical) | Decisions that bind every component are described in prose but never recorded, so a later reader can reverse them silently | fourteen ADRs with alternatives, consequences, dependencies and acceptance criteria; four of them block Phase 1 | the owner may reject an ADR and reopen its decision; each rejection is localized |
| IR-01 (Critical) | Statement decorators have two incompatible runtime models and no directive is classified | one decorator per extended statement; two classes; execution lowers to `with`, value lowers to `= D(rhs)`; identity checked after resolution | `@display` on generators/async functions is rejected in v1.0 |
| X-03 (Critical) | Phase 1's gate cannot be evaluated because the grammar does not derive every documented program and parity has no definition | corrected grammar, deterministic recognition rules, AST provenance, ten measurable acceptance criteria | the grammar is still a proposal; the corpus and node-mapping table remain Phase 1 deliverables |

None of the three requires abandoning an architectural choice. Each is a specification change that is cheaper now than after code exists, which is why the review placed them before Phase 1.

---

## Critical 1 — DEC-01: missing architectural decision records

### What the review found

`10` §14's workstream table says ADRs are written "before architectural changes"; `docs/adr/README.md` enumerates eight decisions (0001–0008). Fourteen further decisions that bind every future component are stated only in prose, without alternatives, consequences, or revisit criteria: capability enforcement (M1), directive identity and lowering (M2), object layout and tag budget (M3), backend responsibility and Tier 1 roots (M4), metadata format (M5), `@parallel` execution model (M6), guard representation (M7), reflection surface (M8), serialization (M9), AI determinism (M10), sidecar lifecycle (M11), error taxonomy (M12), platform matrix (M13), traceability evidence (M14).

### Resolution

Fourteen records, `ADR-0009`–`ADR-0022`, in [proposed-adr-register.md](proposed-adr-register.md). Each contains Context, Decision, Alternatives (two to four, with advantages, disadvantages, and implementation consequences), Consequences, Dependencies, Acceptance criteria, and Revisit criteria — the same shape as ADRs 0001–0008, so filing is mechanical.

### Alternatives considered for the approach itself

| Approach | Advantages | Disadvantages | Consequence | Verdict |
|---|---|---|---|---|
| **Fourteen records (chosen)** | each decision has one owner and one reversal point; reviews are local; filing is mechanical | more documents to maintain; cross-links must stay honest | the register becomes the map of the architecture | adopted |
| One consolidated "architecture decisions" document | less overhead, one place to read | no per-decision status, no individual acceptance, and a rejected decision taints the whole file | the owner must accept or reject everything at once | rejected |
| Fold each decision into the owning specification section | no new files | prose cannot carry alternatives or revisit triggers; this is exactly the current failure mode | the same findings recur | rejected |
| Defer records until the phase that needs them | no work now | the four decisions that block Phase 1 (M1, M2, M3, M14) are the ones already contradicted across documents | contradictions are discovered by implementers | rejected |

### Blocking set and rationale

| ADR | Blocks Phase 1 because |
|---|---|
| ADR-0009 | the front end must know whether effects are inferred in HIR; `call` parsing already depends on the model |
| ADR-0010 | the parser's post-decorator decision and the HIR node shape depend on it |
| ADR-0011 | the AST is not affected, but the first runtime commit is; deciding later invalidates the calling convention |
| ADR-0022 | Phase 1's gate needs evidence fields to be evaluable at all |

The remaining ten are required before their phase, not before Phase 1. Filing them now costs one review pass and removes the risk that a later phase inherits an unrecorded assumption.

### Acceptance criteria (measurable)

1. All fourteen records exist in `docs/adr/` with `Status: Proposed` and are listed in `docs/adr/README.md`.
2. Each record cites at least two rejected alternatives and one revisit criterion (add a heading-presence check to the validator when the records are filed).
3. Every `M1`–`M14` row in the review's §12.1 maps to exactly one ADR id, and the mapping is stated both in the register and in the review so drift is detectable.
4. The four blocking records are accepted (status `Accepted`) or explicitly rejected with a written objection before Phase 1.
5. The validator fails when a specification section marked `[DECISION]` links to a missing ADR.

---

## Critical 2 — IR-01: incompatible statement-decorator execution models

### What the review found

`01` §5.3 specifies two mechanisms for one syntax: execution decorators become nested `with` blocks (top-down enter, bottom-up exit), and value decorators become `x = a(b(value))` (RHS first, bottom-up application). No document assigns a directive to a model. `05` §3.2 defers to `06`; `06` classifies nothing. `@display` is an execution wrapper, `@database` is a value transform, `@web` is a registration, `@async` is a wrapper, and `@ui`/`@gpu`/`@parallel`/`@speed`/`@test` are markers or registrations — five different relationships behind one syntax.

### Alternatives considered

| Model | Advantages | Disadvantages | Implementation consequence | Verdict |
|---|---|---|---|---|
| **A. Classified model, one decorator (chosen)** | each directive has exactly one lowering; deterministic order; no partial-failure rules; `05:100` stays true (library calls, no semantic rewrite) | a combined `@display @database db = ...` is written as `db = database(connect(...))` plus `with display:` where the handle is used | one HIR node, two lowerings, two protocols; two directives have statement forms | adopted |
| B. All statement decorators are context managers | one protocol; no new evaluation rules | `__enter__` cannot rebind the assignment target, so `@database` cannot wrap `db`; the feature is unimplementable as written | `@database` would need a compiler-private rewrite, contradicting `05:100` | rejected |
| C. All statement decorators are value transforms | trivial lowering; one protocol | a value transform cannot bracket a loop's dynamic extent, so `@display` loses its meaning | the display feature becomes a no-op wrapper | rejected |
| D. Per-directive lowering inside the compiler | maximum freedom | every new directive becomes a compiler change; contradicts the extension-as-library principle; identity/shadowing rule becomes unenforceable | the compiler grows a switch over directive names | rejected |
| E. N decorators, ordered composition | composable | requires enter-failure ordering, mixed-class rules and exception attribution, none specified | more normative text than v1.0 needs | deferred (revisit rule defined) |

### The chosen model in one paragraph

Decorators on `def`/`class`/`async def` keep Python semantics exactly. An extended statement takes exactly one decorator. The decorator's class is a property of the resolved **built-in** directive object, decided in HIR after name resolution: **execution** lowers to `with D: S`, **value** lowers to `T = D(rhs)`. A shadowed name is `NYX1004`; a second decorator is `NYX1005`; a misplaced directive is `NYX1006`/`NYX1007`/`NYX1008`. `@display` is the only execution directive and `@database` the only value directive; the other seven have no statement form.

### Measurable acceptance criteria

1. The classification table in [decorator-semantics.md](decorator-semantics.md) assigns a statement class to all nine directives; a test fails if a directive has no row.
2. All fifteen tests in that document's test matrix pass, including shadowing (T7) and two-decorator rejection (T8).
3. The HIR contains exactly one `DecoratedStmt` node kind and exactly two lowerings; a code-structure test rejects a third.
4. `@display` on a generator or `async def` raises `NYX6305` (T15).
5. The formatter round-trips every decorated form byte-identically (T14).
6. No directive's runtime behavior is produced by a compiler rewrite: a shadowed directive takes the generic path and the build report says so (T7, T13).

### Dependencies

ADR-0010 (this resolution), ADR-0011 (directive objects are heap objects with the documented layout), ADR-0020 (codes `NYX1004`–`NYX1008`). Downstream: `06` §2/§4 restate their statement forms as references, not as independent definitions.

---

## Critical 3 — X-03: Phase 1 grammar and AST acceptance are not implementable as written

### What the review found, and what is wrong with the current grammar

Phase 1 must demonstrate "100% parse parity" and "every extension has positive and negative tests" against `grammar-extensions.ebnf`. Six defects make that impossible to evaluate:

| # | Defect | Evidence | Effect on the gate |
|---|---|---|---|
| G1 | `extended_decorated_stmt ::= assignment` admits annotated, augmented, chained and `yield`-target forms with no rule for any of them | `grammar-extensions.ebnf:92` vs `01:177` | `NYX1003` is unreachable from the grammar, and multi-target forms have no diagnostic |
| G2 | `extended_decorated_stmt ::= expression_stmt` includes `return`, `import`, `raise`, `assert`, `del`, `yield` | `grammar-extensions.ebnf:93` | grammar accepts statements the specification forbids |
| G3 | `capability_expr` is integrated at `named_expression`, so `dataset = call locate(...)` at `01:201` — and any assignment RHS — does not parse | `grammar-extensions.ebnf:14–15` vs `01:201` | the canonical capability example fails its own grammar |
| G4 | `decorated` admits `extended_decorated_stmt` as an alternative to `funcdef`/`classdef`, so a decorator *list* can precede a statement, and the production overlaps `async_directive_def` | `grammar-extensions.ebnf:87–90` | decorator count and `@async` precedence are ambiguous |
| G5 | `train` recognition is prose ("at statement start, followed by a NAME") with no rule for what happens otherwise | `01:70–75` | the parser must invent behavior; the test matrix cannot enumerate cases |
| G6 | `call` recognition is prose ("callee begins with NAME"); parenthesized callees are undecidable | `01:73`, `grammar-extensions.ebnf:48–56` | `call (f)(x)` has two readings |

### Resolution

**Grammar.** [grammar-corrections.ebnf](grammar-corrections.ebnf) replaces four productions (`capability_expr`, `async_directive_def`, `extended_decorated_stmt`, and the `decorated` integration point), keeps `train_stmt` unchanged, and adds seven (`capability_callee`, `statement_decorator`, `extended_stmt`, `plain_assignment`, `annotated_assignment`, `augmented_assignment`, `expression_only_stmt`), with each fix labelled F1–F6. Annotated and augmented assignments parse so that the already-documented `NYX1003` is reachable; they never lower. The key changes: `plain_assignment` (single target, plain `=`), `expression_only_stmt` (expression statements only), `capability_expr` integrated at `atom` rather than `named_expression`, `statement_decorator` as a single production separate from `decorators`, a callee shape of `NAME ('.' NAME)* '(' [arguments] ')'`, and `train` requiring `NAME` as its second token.

**Recognition rules.** Both soft keywords are decided by two-token lookahead on the same logical line, never by consuming a newline.

```text
recognize_train(tokens, i):            # i = statement start
  return tokens[i].kind == NAME
     and tokens[i].text == 'train'
     and tokens[i+1].kind == NAME      # same logical line, enforced by NEWLINE

recognize_capability(tokens, i):       # i = atom position
  return tokens[i].kind == NAME
     and tokens[i].text == 'call'
     and tokens[i+1].kind == NAME      # not '(' , '.' , '[' , NEWLINE
```

Both sequences (`train NAME`, `call NAME`) are `SyntaxError` in CPython, so recognition cannot change the meaning of a valid program — the P2 invariant is preserved by construction rather than by argument. Every other occurrence of `train` or `call` is an ordinary name and follows Python's rules, including `train = 1`, `train(x)`, `train.x`, `call(x)`, `call (f)(x)`, `call[0]`, and `call.foo()`.

**AST provenance.** The parse AST gains a per-node `origin` field and a root `dialect` field; `synthetic` keeps its existing meaning (created during lowering, span borrowed from an origin). Rules:

1. `origin ∈ {Python, Nyxo, Desugared}`; `Desugared` nodes carry `origin_site` (the node id they came from).
2. In the `python` dialect, the parse AST contains **zero** nodes whose origin is not `Python`.
3. In the `nyxo` dialect, source that is valid Python produces an AST whose `Python` projection is structurally identical to the `.py` parse (same node kinds, same order, same spans); only `origin` may differ.
4. Statement-decorator lowering happens in HIR, so the parse AST keeps a `DecoratedStmt` node; the formatter therefore never sees a synthetic `With`.
5. A node's `origin` is not inherited implicitly: a node built from a NYXO-only production is `Nyxo`; a node produced by lowering is `Desugared`, even if its children are `Python`.

**Parity definition.** "Parse parity" becomes a differential comparison through a committed node-mapping table (CPython `ast` kind → NYXO node kind, with position normalization rules). The table is a Phase 1 deliverable and is itself reviewed; without it, parity is an opinion.

### Alternatives considered

| Approach | Advantages | Disadvantages | Verdict |
|---|---|---|---|
| **Hand-written parser with two-token lookahead (chosen)** | exact control of recovery, spans and dialect gating; matches `01` §4.1 | recognition rules must be written and tested explicitly | adopted |
| PEG parser generated from a merged CPython+NYXO grammar | one grammar artifact; ordered choice expresses lookahead | loses CPython's error recovery quality; dialect gating duplicates the grammar; the merged grammar is harder to diff against CPython | rejected |
| Spell `train`/`call` as reserved keywords | trivial recognition | breaks P2 for every program using those names; `call` is common in Python code | rejected |
| Keep `named_expression` integration and add a second production for assignment RHS | smallest grammar change | two integration points for one form; `return`, `if`, and call arguments each need their own rule | rejected |

### Updated parser acceptance criteria (replaces `01` §9 and `10` Phase 1 exit criteria 1–6)

| # | Criterion | Measurement |
|---|---|---|
| P1 | Corpus is pinned and reviewable | file list plus SHA-256 manifest committed before the parser exists; exclusion list with reasons |
| P2 | Accept/reject parity | for every corpus file, NYXO `python` dialect accepts iff CPython 3.13 `ast.parse` accepts; zero unexplained differences |
| P3 | AST equivalence | per the committed node-mapping table, 100% of corpus files compare equal after documented position normalization; every normalization rule has a test |
| P4 | Extension coverage | every production in `grammar-corrections.ebnf` has ≥1 positive, ≥1 dialect-gated, ≥1 shadowed, and ≥1 misuse test; the matrix is generated from the grammar file, not hand-listed |
| P5 | Recognition safety | for each of the two soft keywords, a test proves every non-matching occurrence parses as the identical Python AST |
| P6 | Provenance | zero non-`Python` origins in the `python` dialect; `Python` projection equality for the valid-Python subset of `.nyx` |
| P7 | Determinism | parsing the same source twice yields identical node ids, order, and spans; diagnosis order is stable |
| P8 | Fuzzing | ≥24 CPU-hours, committed seed corpus and corpus hash, zero panics, hangs, or unbounded allocations |
| P9 | Error quality | a committed malformed corpus asserts code, primary span, and at least one actionable note per case |
| P10 | Performance | parsing is linear in tokens on generated files: time per token at 1M tokens within 1.25× of 100k tokens |

Mapping from the six criteria this replaces: old 1 → P1–P3 (the corpus is pinned, acceptance is differential, ASTs are compared); old 2 → P3 plus AST-02's span contract; old 3 → P4–P6; old 4 → P8; old 5 → P9; old 6 is retained verbatim as a hard constraint (the parser never executes user code) and is not restated above. P7 and P10 are new: determinism is needed for reproducible deopt and diagnostics, and linearity is needed before the corpus grows.

### Dependencies

Grammar corrections depend on IR-01's classification (the placement matrix is enforced in HIR and must agree with the grammar's `extended_stmt`). AST provenance depends on nothing but must land before the parity harness is written, or the harness will compare the wrong thing. P1–P10 depend on the corpus contract, which is a Phase 1 entry condition, not a Phase 1 output.

---

## Dependency graph

Edges point from a decision to the decision that needs it. No cycles: every edge increases the wave number.

```text
W1  ADR-0009      ADR-0011      ADR-0017   ADR-0019   ADR-0022
      |            |    \          |          |
      |            |     \         |          +--> ADR-0018 (matrix ships with the pin)
      |            |      \        +--> ADR-0014 (values cross process boundaries)
      |            |       +--> ADR-0013 --> ADR-0014
      |            +--> ADR-0012 --> ADR-0013
      +--> ADR-0020 --> ADR-0014
W2  ADR-0010  ADR-0012  ADR-0018  ADR-0020
W3  ADR-0013  ADR-0015
W4  ADR-0014  ADR-0016  ADR-0021
```

| Decision | Depends on | Blocks | Earliest phase |
|---|---|---|---|
| ADR-0009 capability | — | ADR-0020, ADR-0021 | Phase 1 (audit) |
| ADR-0011 layout | — | ADR-0012, 0013, 0015, 0016 | Phase 2 |
| ADR-0012 backends | ADR-0011 | ADR-0013, 0015 | Phase 3 spike |
| ADR-0013 metadata | ADR-0011, 0012 | ADR-0014 | Phase 3 |
| ADR-0015 guards | ADR-0011, 0012 | ADR-0016 | Phase 4 |
| ADR-0010 decorators | ADR-0011, 0020 | IR-01 closure | Phase 1 |
| ADR-0017 serialization | — | ADR-0014 | Phase 7 |
| ADR-0014 `@parallel` | ADR-0017, 0020 | — | Phase 7 |
| ADR-0016 reflection | ADR-0011, 0015 | Phase 5 | Phase 5 |
| ADR-0020 errors | ADR-0009 | ADR-0014, web layer, CLI, DAP | Phase 2 |
| ADR-0018 determinism | ADR-0019 | Phase 8 report | Phase 8 |
| ADR-0019 sidecar | — | ADR-0018 | Phase 8 |
| ADR-0021 platform | ADR-0009, 0012, 0019 | Phase 9–10 gates | Phase 1 (matrix) |
| ADR-0022 traceability | — | Phase 1 gate evidence | Phase 1 |

**Critical-path reading:** ADR-0011 → ADR-0012 → ADR-0013 is the longest chain that touches the compiler core. It starts in Phase 2 and ends before Phase 3 ships, which is why the Cranelift spike is a Phase 1 deliverable in ADR-0012: the spike is the only way to retire the ADR-0012 risk before the chain is committed.

## Contradiction audit

### Statements these proposals supersede

Each row is an existing sentence the owner would be approving a replacement for. None has been edited.

| Source | Current statement | Superseded by | Why it is a contradiction, not an addition |
|---|---|---|---|
| `01:155–172` | execution decorators *and* value decorators, unassigned | IR-01 §D3, classification table | two mechanisms for one form |
| `01:172` | "RHS is evaluated first" | IR-01 §D4 | expression order vs application order conflated |
| `01:176` | only built-in directives on extended statements | IR-01 §D5 | keeps the rule, adds *when* it is checked |
| `01:179` | decorators on `def` remain Python decorators | IR-01 §D1 | consistent; made normative rather than illustrative |
| `05:100` | no directive implemented by rewriting Python semantics | IR-01 lowering | preserved: `with` and `= D(rhs)` are library calls |
| `05` §3.2 Decorator row | "per 06" | IR-01 §D3 | 06 never says which |
| `grammar-extensions.ebnf:87–99` | `decorated ::= decorators (... extended_decorated_stmt)` | `grammar-corrections.ebnf` F4 | decorator list before a statement |
| `grammar-extensions.ebnf:92–93` | `assignment`, `expression_stmt` | F1, F2 | too broad for `01` §5.3 |
| `grammar-extensions.ebnf:14–15` | `capability_expr` at `named_expression` | F3 | excludes the documented example |
| `01:70–75` | `train` recognition in prose | F5, recognition rule | not decidable as written |
| `01:73`, EBNF:48–56 | `call` recognition in prose | F6, recognition rule | parenthesized callee ambiguous |

### Consistency checks performed on the proposals

| Check | Result |
|---|---|
| P1 (Python source is valid NYXO) | preserved: both soft-keyword recognitions require a token sequence CPython rejects; the decorator extension requires `SyntaxError` input; `@async` remains the single spelling exception |
| P2 (NYXO additions never occupy valid Python) | preserved by construction, and now testable per production (P5) |
| `05:100` (no semantic rewriting) | preserved: execution lowers to `with`, value to a call; both are Python constructs |
| ADR-0005 dialect model | consistent: every extension is gated on the `nyxo` dialect; `python` dialect has zero non-`Python` AST origins |
| Directive identity | now exercised in one place (HIR), not three; `@speed` keeps its existing guard rule |
| Error codes | `NYX1004`–`NYX1008` and `NYX6305` are new allocations in existing ranges; no collision with codes named in `01`/`06`/`07` |
| Grammar terminals | all nonterminals in `grammar-corrections.ebnf` are either defined there or imported from CPython's grammar; no orphan production |
| ADR ↔ register mapping | bijective: ADR-0009…ADR-0022 ↔ M1…M14, one to one |
| Phase placement | every ADR names its earliest phase and no ADR requires Phase 1 work beyond the four blocking records and the grammar/AST corrections |

### Contradictions that remain open

These are review findings outside the three Criticals; the proposals above do **not** close them, and the resolution matrix tracks each one.

| # | Still contradictory | Finding | Owner action |
|---|---|---|---|
| O1 | `MemoryError` at a safepoint vs synchronous raise | JIT-03 | amend `04` §4.4/§5.1 with the safepoint rule (ADR-0012 §4 defines the mechanism) |
| O2 | Capabilities advisory vs containment claims | SEC-01 | ADR-0009 supplies the split; the sidecar claim in `07:375` must still be edited |
| O3 | `@gpu`/Postgres in Phase 9 vs absent from v1.0 definition of done | C7 | owner scope decision; see the Owner decisions table below |
| O4 | `NYXO_HOME` vs per-OS config roots | C8 | `08` §15 edit, not covered here |
| O5 | Sidecar overhead remediation with no owning phase | C10 | `10` Phase 9 amendment or ADR-0006 revision |

## Owner decisions

| # | Decision | Recommended | Reversible? |
|---|---|---|---|
| 1 | Accept the fourteen ADRs as a package, or record individual rejections | accept ADR-0009, 0010, 0011, 0022 now; schedule 0012–0021 for their phases | yes, each independently |
| 2 | Accept IR-01 §D2 (one decorator per extended statement) | yes | yes, with the stated revisit rule |
| 3 | Accept the `@display` generator/async rejection | yes for v1.0 | yes |
| 4 | Accept `NYX1004`–`NYX1008`, `NYX6305` | yes | yes |
| 5 | Accept `grammar-corrections.ebnf` as the replacement grammar | yes | yes, before Phase 1 only |
| 6 | Accept AST `origin`/`Desugared` provenance and the parity definition | yes | no after the parity harness is written |
| 7 | Approve the corpus contract as a Phase 1 *entry* condition | yes | no after coding starts |
| 8 | Answer C7 (`@gpu`, PostgreSQL in v1.0?) and PERF-01 (which targets gate) | not recommended here | yes |

## What this proposal deliberately does not do

- It does not amend `docs/spec/*`, `docs/adr/*`, or `docs/phases/*`. Every superseded sentence is listed above instead.
- It does not file ADRs. Filing is mechanical once the owner accepts a record.
- It does not create `compiler/`, `runtime/`, or `stdlib/`, and it writes no Rust.
- It does not claim any of this has been validated by a compiler; the grammar and semantics are reviewed on paper only.
- It does not, by itself, close the 40 non-Critical findings. Sixteen of them gain a proposed mechanism; the rest remain conditional, deferred, or owner decisions. [finding-resolution-matrix.md](finding-resolution-matrix.md) records every disposition.

## Approval record

| Field | Value |
|---|---|
| Package status | PROPOSED |
| Findings resolved by proposal | DEC-01, IR-01, X-03 |
| Findings outside the three Criticals | 40 (16 with a proposed mechanism, 19 conditional amendments, 2 deferred, 3 owner decisions) |
| Phase 1 state | NOT AUTHORIZED — blocked on owner approval, the license decision, and the four blocking ADRs |
| Approved by | _pending_ |
| Date | _pending_ |

> Approval of this package authorizes the specification amendments and ADR filings listed above. It does **not** authorize Phase 1: that requires a separate, explicit kickoff after the license decision (review condition Σ2), which this package cannot make on the owner's behalf.
