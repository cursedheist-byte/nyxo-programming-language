# Cranelift spike decision brief (D5 and D6)

> **Status:** BRIEF FOR ONE OWNER DECISION, written before any spike is scheduled. It contains no measurements, because none exist.
> **Question it answers:** why are D5 and D6 the two decisions that cannot be revisited cheaply, and what does each option actually buy?

## 1. What exactly are we deciding?

| Decision | In one sentence | What it is not |
|---|---|---|
| **D5** | Which mechanism the Tier 1 JIT uses to make live values visible to the collector across a call that may collect. | It is not “we run a JIT”. Tiers are settled in ADR-0003. |
| **D6** | What evidence is sufficient to declare that mechanism working. | It is not a schedule or a team size. |

Concretely, D5 chooses between:

| Option | Mechanism | What the collector reads |
|---|---|---|
| D5-a | shadow frame slots, written before every collecting call | the frame, plus a per-slot tag byte |
| D5-b | a register-mask / stack-map description of live-in registers | whatever the mask claims is live-in |
| D5-c | conservative scanning of the machine stack | every word that looks like a pointer |

D6 chooses between:

| Option | Pass condition | What a pass proves |
|---|---|---|
| D6-a (this package) | C1–C10: a live object survives a GC inside generated code and is reloaded with the same address; a failed fast path resumes at the correct stage; the ABI is inspected; the cost is measured | the mechanism works end to end |
| D6-b (ADR-0012 today) | a register mask can be printed and a frame emitted for three sample functions | code generation runs |
| D6-c | no formal criteria | nothing reproducible |

## 2. Why the choice is hard to reverse once the spike runs

The spike is not a document. It is the first Rust code in the project, and it will be built around whichever mechanism D5 names:

| # | Reason it cannot simply be swapped afterwards |
|---|---|
| R1 | **The generated code shape differs.** D5-a emits a store to a frame slot before each call. D5-b assumes the collector can read registers. Porting one to the other rewrites the call protocol, not a table. |
| R2 | **The collector is written against one interface.** A frame-walking collector cannot walk a register mask, and vice versa; the root-walk API is the thing being tested. |
| R3 | **A pass under the weak criteria is not provisional.** Once a commit or a report says “the spike passed” under D6-b, the honest record of that pass exists forever, and the later decision happens on top of an unproven foundation with a recounting cost. |
| R4 | **Phase 4 conformance reproduces the bug.** A wrong rooting mechanism fails “zero optimized/unoptimized divergences” in the way that looks like a program+GC bug, at a point where the JIT is already integrated. |
| R5 | **The cost of the alternative is never learned.** If D5-a is adopted and never stress-tested, nobody can say what the register-mask path would have cost, so the question reopens with no data. |

Reversing D5 later is therefore not an edit; it is a second spike, on top of a first one whose result now has to be formally withdrawn.

## 3. What could go wrong if we choose incorrectly

### 3.1 Choosing D5-b (a register-mask protocol) and being wrong

| Failure | Observable form | Why it is caught late |
|---|---|---|
| A live object is freed | use-after-free, then a crash or silent corruption under load | only appears when GC runs at exactly that safepoint, i.e. under memory pressure |
| A dead object is retained | unbounded memory growth, finalizers delayed | looks like a leak in *user* code, not in the JIT |
| A stack map is simply absent for a safepoint | the same two failures, at one function only | rare paths are exactly the rare code |

### 3.2 Choosing D5-a (shadow slots) and being wrong

| Failure | Observable form | Why it is less dangerous |
|---|---|---|
| The performance cost exceeds the budget | the C9 measurement fails the spike | a measurable, pre-agreed consequence |
| A slot is not written before some call | the same two failure modes as D5-b | a single mechanical rule, fuzzable per safepoint |

### 3.3 Choosing D6-b and being wrong

The failure mode is not a crash. It is a project that believes its largest correctness risk is closed when nothing tested it. That is the specific failure the first-level review named for this project and that the second-level package found ADR-0012 committing.

## 4. What evidence supports each option

### 4.1 Evidence present in this repository

| # | Evidence | Where | Strength |
|---|---|---|---|
| E1 | The specification **forbids** conservative scanning, so D5-c is not a legal option | `04` §4.3 | Decisive against D5-c |
| E2 | ADR-0011 fixes a 16-byte `Value` passed by value at the *native* boundary, so no protocol may assume a register mask describes pointer fields | ADR-0011 Consequences | Supports D5-a |
| E3 | ADR-0012 as filed relies on register masks and never states which registers, which targets, or how a safepoint verifies them; it is “unverified” in the first-level matrix | JIT-01 in [finding-resolution-matrix.md](finding-resolution-matrix.md) | Supports reopening the assumption |
| E4 | The Phase 0 report records that **no Rust toolchain or LLVM is installed**, so no spike has been attempted | [phase-0-report.md](../phases/phase-0-report.md) §6 | Why no measurement exists |
| E5 | The only verification mechanism available for either option is a GC-stress test, which C1–C4 define | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §9 | Supports D6-a regardless of D5 |

### 4.2 Evidence **not** present in this repository

| # | Claim | Status |
|---|---|---|
| N1 | “Cranelift can produce a usable register mask for every code shape” | **unverified**, no compiler installed, no IR inspected |
| N2 | “Cranelift does not describe vector-register arguments in stack maps” | **unverified**; the earlier `i128`/`xmm0` phrasing was itself target-specific and described the wrong `Value` shape. See [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §2.1 |
| N3 | “the slot-spill cost is small” | **unverified**; C9 exists specifically to measure it |
| N4 | “a register-mask protocol is cheaper than spilling” | **unverified**; nobody has compared them |

**No number in this brief is a measurement.** N1–N4 are exactly what the spike must produce, whichever option D5 selects.

### 4.3 What is being weighed, not proven

| Criterion | D5-a | D5-b | Who can state it now |
|---|---|---|---|
| Correctness rests on an ABI guarantee | no | yes (unverified) | ABI-dependent design cannot be verified here |
| Correctness verifiable by stress test | yes | only if masks are correct | C1–C4 are written for D5-a |
| Certain per-call cost | yes, measured by C9 | unknown | neither measured |
| Possible per-call cost | higher | lower, if masks work | assumption, not evidence |

## 5. The recommendation, and its limits

The package supports **D5-a with D6-a**: take the protocol whose correctness does not depend on an unverified compiler behaviour, and require the spike to *demonstrate a real recovery* rather than to print a mask.

Its limits, stated so the recommendation cannot be read as a result:

- It does not prove the shadow protocol is fast. C9 measures it, and it may fail.
- It does not prove register masks are unusable. It declines to build on something it cannot check.
- If a later spike shows the masks Cranelift produces are properly described by stack maps, the register path becomes a **measured alternative**, and revisiting ADR-0012 is legitimate then. Today it would be a guess in either direction.

## 6. What the decision is not

- It does not close JIT-01. Only the spike report does, against C1–C10.
- It does not schedule the spike. It decides what the spike is asked to prove.
- It commits no Rust code, because no code may be written in this phase.
