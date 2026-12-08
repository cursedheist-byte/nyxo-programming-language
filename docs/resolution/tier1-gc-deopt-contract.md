# Tier 1 GC and deoptimization contract (C and D of the second-level review)

> **Status:** PROPOSED amendment to ADR-0012 and ADR-0015. Extends, does not replace, [proposed-adr-register.md](proposed-adr-register.md).
> **Resolves:** C (actual register-root preservation, safepoint register-save protocol, shadow frame layout, the 16-byte `Value` at the boundary, helper ABI per platform, GC visibility, deopt triggers, effective resume point, side-effect preservation, exceptions versus deopt) and **D** (§10: module epochs versus per-guard validity, guard-region dependencies, invalidation complexity, deopt frequency, and the claims those frequencies need).
> **Corrects two unverified assumptions in ADR-0012 as first filed** (§7 and §2.4). They were plausible when written and are wrong from the perspective of what Cranelift actually guarantees; a spike that only proved “a register mask can be produced” would have discovered neither.

## 1. What the first-level ADR-0012 assumed

| Claim as filed | Status after review |
|---|---|
| Root protocol 2: “a per-safepoint **register mask**” names which registers hold roots | **unverified and probably unavailable**: a raw `u64` register mask is a *presumed* live-in set, not a verified one. See §2. |
| Spike criterion (a): “the register mask at each safepoint is obtainable” | **insufficient**: a mask can be printed without ever proving that a masked register holds the root it claims. See §9. |
| Spike criterion (b): “the shadow-stack frame can be emitted” | too weak: the frame must be walkable at a safepoint whose register roots have already been recovered. |
| “MIR resume point” | under-defined: it names an operation, but not the *stage* of that operation. See §6. |
| Root protocol 2: “stack maps are not required to describe spill slots beyond the frame record” | inverted: helpers that allocate may trigger GC, so the caller's roots must be **complete before the helper runs**, and a register that the helper may clobber must already be spilled. See §2.4. |
| Helper ABI: “return `Value` by sret or in registers per the platform ABI” | named no calling convention on any target; “per the platform ABI” is not checkable, and a 16-byte aggregate's passing mode is not something a root protocol may rely on. See §8. |

## 2. Root preservation: the shadow-frame-as-canonical protocol

**Decision: Tier 1 never relies on a register mask to describe a root.** Every live reference is either in a described **frame slot** or passed to a safepoint as a **`CoreValue`**, and GC walks frame slots only. Registers are not roots at any point at which a safepoint can call a helper.

Relaxing an earlier assumption is allowed when the relaxed protocol is *provably* correct without the assumption, and it buys implementation time on the critical path. It costs the abstraction cost of spilling live values around calls, and a per-function bytes measurement is the compensation (§11, C9).

### 2.1 Three representations, deliberately

| Name | Layout | Where | Precise roots? |
|---|---|---|---|
| `Value` (spec, ADR-0011) | a **16-byte struct**, not a bare union: `tag: u8`, `aux: u8`, `payload: u64`, 8-byte aligned, `payload` at offset 8 | the specification's `Value`; predeclared and by-value at the native boundary | not by itself |
| `CoreValue` | `{ payload: u64, tag: u8 }` with 8-byte alignment and `payload` in slot 0 | the compiler's internal value; never a call argument | in a described slot; **never** across a helper call |
| `Word` | `u64` | `(payload, tag)` packed, in a described slot | **no**: precise only together with the slot's tag byte |

**Why the third exists, in two parts, of different strength.**

*Verified (a language fact):* Rust's `extern "Rust"` ABI does not promise how a 16-byte aggregate is passed. It is a compiler-internal convention that may change between versions and targets, so no protocol may be built on it. This is why the call boundary is a stated 8-byte contract rather than an inference. Under the two ABIs the register table of this section names, the shape is unambiguous: a 16-byte aggregate (`{ u8, u8, u64 }`, as ADR-0011 defines it) is two `INTEGER` chunks on x86-64 SysV and two registers of `i64` size on AArch64. It follows that the x86-64 register that carries `payload` is **not** described by a mask that describes integer live-ins.

*Unverified (an observation this repository cannot reproduce):* an earlier draft of this section said Rust lowers such a value to `i128` and passes it in a vector register (`xmm0`/`v0`). That is a **target-and-version-specific observation**, not a universal rule, and it was also describing the wrong shape: ADR-0011's `Value` is a struct with a tag, whose `payload` offset a union would not give it. It is retained only as a note on why a bare union must never be substituted for the struct. Where it holds, it holds for one rustc version and one target, and it would not hold on a 32-bit target. Cranelift's own ABI (`cranelift_codegen::isa::CallConv`) follows its own rules rather than rustc's. **No compiler or LLVM is installed in the environment where this package was written**, so the claim was not inspected in generated IR or assembly. Both this review and the spike must treat it as an unverified assumption, and criterion C10 exists to settle it.

**What the decision needs, and what it does not.** The `Word` boundary is adopted because a stated 8-byte contract holds by construction and rests on no ABI inference. The unverified observation is context, not a premise: if it were false on some target, the protocol would still be correct, and C10 would report what that target actually does. `Word` is the only thing permitted at a call boundary; the tag stays in the frame record, so a spilled immediate is 8 bytes, not 16.

### 2.2 Shadow frame layout (`NYXMETA v1`, ADR-0013)

```text
ShadowFrame {              // allocated in the Tier 1 thread arena, not on the machine stack
  prev:      *ShadowFrame  // 8
  return_pc: usize         // 8   native pc, for deopt and for stack traces
  mir_pp:    u32           // 4   current MIR program point (safepoint id)
  depth:     u16           // 2
  flags:     u16           // 2   BLOCKING, TRACED, HAS_INLINED, OOM_PENDING
  nwords:     u16          // 2
  ntags:      u16          // 2
  words:      [Word; nwords]            // live references and immediates
  tags:       [u8;   ntags]             // ONE byte per DISCRIMINATED word
  kind:       [u8;   ntags]             // REGISTER_SPILLED | TEMPORARY | ARGUMENT | INLINED_RETURNED
  slot_page:  u16                       // index of this frame's emit plan in the metadata
}
```

| Property | Rule |
|---|---|
| Who allocates | Codegen, not the runtime: the frame lives in an arena reached from the thread context. A helper may trigger GC but never allocates a frame. |
| Soundness invariant | A slot is precise only together with its tag byte. `tag == OBJECT` and `side_table` says movable → the `Word` is a root. Otherwise it is not. The tag is **never** derived from the `Word`. |
| Slot assignment | Not per safepoint. A variable keeps its slot for the whole function; what varies with the program point is only which slots are live, described by the frame plan in `slot_page`. So `nwords` is on the order of the function's variable count, not of its safepoint count. |
| Index width | `ntags ≤ 65535`; the kind byte explains why the frame is short (spills, not whole live sets). If that ever forces a wider format, the metadata version changes, not the semantics. |
| Spill is explicit | The rule is not “never a `Value` in a register”. It is: a live reference must be in its slot before any call that may GC; a register may hold a temporary copy only until the next such call. The LIR-level consequence is a local rule: an instruction that produces a reference is admissible only between two safepoints, which is where it gets spilled. |
| Stack maps in Tier 1 | Tier 1 emits no stack maps of its own. It does not inline, has no virtualizable locals and no optimized unwinding, and its only safepoint action is deopt, so what it needs is the shadow frame plan plus the deopt table. If a future Tier 1 inlines, this becomes an ADR-0013 change (additive field), not a new protocol here. |
| Caller obligations | At every call that may run GC: every live reference is in its slot, the shadow frame is pushed, and its `slot_page` matches the current program point. A helper is therefore never required to inspect the caller's registers. |

## 3. Safepoint register-save protocol

| Step | Tier 1 does | Tier 0 does |
|---|---|---|
| 1. Spill | every live reference goes to its frame slot before a call | lives in a pointer-indexed frame |
| 2. Describe | the frame's `tags` and `kind` bytes as above | the frame layout is statutory |
| 3. Mark | no mask: the caller marks nothing | `GC.busy` is set by the helper |
| 4. Call | an `extern "C"` helper | an interpretation loop step |
| 5. Resume | reload from slots; immediates restore from `Word` | unchanged |

A register mask is therefore not a component of the v1.0 protocol. It would become one only together with inlining, and the frame format already has room for it.

## 4. What GC sees

| Root set | Owner |
|---|---|
| the shadow frame chain, walked via `prev` from the thread context's root reference | every tier that pushes frames |
| the interpreter's pointer-indexed frame stack | Tier 0 |
| module globals, native roots, extension roots | boundary |

Tier 1 sees roots exactly as Tier 0 does. Whether a slot was pushed from a register or written directly by a store is invisible to the collector: the `tag` byte decides.

## 5. The 16-byte `Value` at the boundary

| Requirement | Statement |
|---|---|
| The implementation's `Value` must be 16 bytes and ABI-stable | an acceptance test (`size_of`) as ADR-0011 requires |
| The ABI must not be given a token register by Cranelift | the generic path uses `Word`, never `Value`; passing `Value` to a helper is a code-shape error |
| Passing the 16-byte `Value` to a helper as an aggregate is **not** specified by this contract | it would rest on the unverified ABI assumption of §2.1 and be target-specific; the boundary uses `Word` |
| Immediates keep no refcount and are recovered from `Word` | an immediate is never a GC root, never finalizes, and 16-bit storage is not a requirement |

An immediate that does not fit in 8 bytes (`BIGINT`, or a float whose payload the tag needs) is not storable as a `Word` and is carried as an `OBJECT` instead. The tag assignment in ADR-0011's table already permits this, and the boundary keeps the 16-byte layout.

## 6. Deoptimization triggers and exact MIR resume

| Trigger | Detected | Action |
|---|---|---|
| Safepoint failure (allocation failure, OOM flag) | helper returns a status | deopt *at the current safepoint*, then raise `MemoryError` in Tier 0 |
| Tracing enabled (`sys.settrace`) | a version check at a safepoint | deopt and **disable Tier 1 for the affected code** until tracing is off |
| Debugger attach | same | same |
| A future Tier 2 guard failure | profile/counter, no version check | Tier 2 deopt, and it lands on Tier 0 or Tier 1 (a Tier 1 frame is a legal target) |
| Cancellation or pending signal | the helper's step counter | interrupt only at a safepoint, never in the middle of generated code |

The **program point is in `NYXMETA v1`, not here**. What this document adds is the *stage* rule:

| Stage | Resume in Tier 0 |
|---|---|
| Before the effect | re-execute the operation |
| The helper has started but not committed (allocation, protocol dispatch) | re-enter the generic routine for that operation, not the fast path |
| The effect is committed (a store, a call, a raised exception) | continue *after* it. The `OOM_PENDING` flag is the model for it (and `EXC_PENDING` for an exception) |

The deopt has public visibility: `--report=optimizations` names the safepoint, the stage, and the reason. It is implemented as `DeoptInfo`, ADR-0013's record.

## 7. Side effects must never be repeated

The Tier 1 protocol makes this structural, not a check: a deopt happens *at a safepoint*, i.e. after the frame is consistent, and every effect that has occurred before the safepoint is recorded as committed in the frame state (a store's address, the result of the call, the pending exception). No operation is re-executed unless it is provably idempotent, and no such operation exists in the spec.

The one case that is not structural is a protocol helper that performs a side effect and then fails. `05` §8's placement rule (“a guard that cannot prove idempotence is placed before, not after, the side effect”) is the protection there, and Tier 1 is protected by construction because it has no guards.

## 8. Runtime exceptions versus deoptimization

| | Python exception | Deopt |
|---|---|---|
| Meaning | the program behaves as Python defines | the compiler chose a specialization it cannot finish |
| Observable at the source level | yes, always | no: pre-deopt and post-deopt states must have identical observable state |
| Control | unwinds to a handler, or escapes the frame | transfers control to Tier 0 at the same MIR point and re-executes the stage |
| Can be mixed | never: an exception inside a helper sets `EXC_PENDING` and returns to codegen, which branches to the handler with no deopt | a deopt never carries an exception |

Tier 1 has exactly one failure edge, the OOM status. Every other error path returns a status to codegen, which branches to a handler, so a deopt can never be caused by an exception.

## 9. The spike must show a recovery, not a mask

| # | Spike requirement | Measurement |
|---|---|---|
| C1 | Root values are **actually recovered** after the call | a live object crosses a call that triggers `gc.collect()`; the test asserts the object was reachable (survives) **and** that the slot was rewritten from its register spill after the helper returned, with the same address |
| C2 | Root set is complete | a GC-stress test runs `gc.collect()` at every safepoint; no object that is still referenced is freed (no fail-fast on a doubled observable count) |
| C3 | No root depends on a register | assertion that the frame's slots cover 100% of live references at each safepoint for a corpus of 20 functions; a real `≥ 3` clause of C1 |
| C4 | Finalizers are not retented | the conservatism test from §4 of the spec passes: an object that becomes unreachable before the call is finalized *during* the call, not after |
| C5 | Deopt resume | a blocked resume at a mid-function safepoint produces the same observable state and continues at the same MIR point in a Tier 0 run; a second variant starts the process under the profiler |
| C6 | Immediates load and store | an `INT` and a `FLOAT` cross a spill and a call byte-identically (NaN payloads included) |
| C7 | Helper ABI holds | no helper calls compiled code, and every helper receives `(ctx, args..., sret)` in `cranelift_module::Signature` form, verified by a signature table test |
| C8 | No unobvious allocation | the frame arena never grows during a call-shape test; a frame is per-`cranelift::codegen` compile unit |
| C9 | The cost is measured | per-function bytes and per-call instructions are recorded before/after adopting the spill protocol. The abstract cost of spilling is stated, not assumed. One use case: microbenchmark of a function with 3 live references and a call in a loop |
| C10 | The ABI claim of §2.1 is settled | emitted IR or assembly is inspected for ADR-0011's `Value` struct at a `CallConv::SystemV`/`CallConv::AppleAarch64` boundary on the two supported triples (`x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`): which registers carry `payload`, and whether a stack map describes them; the finding is recorded per triple and is not generalized |

## 10. Guards: module epoch versus per-guard validity

| Question | Resolution |
|---|---|
| Module epoch vs per-guard validity | two mechanisms, different granularity: a per-module `epoch` bumped on any invalidation, and a per-guard `dead` bitmap. A guard region is hot iff `epoch == expected_epoch`; the bitmap is consulted lazily, at the next region boundary, to decide which regions to retire. |
| Guard-region dependencies | a derived guard (e.g. a shape guard implied by a class-version guard) does not get its own invalidation: it is valid exactly while its prerequisite is. The dependency is recorded in the guard table entry (`derived_from: GuardId`), so the region's cost model sees both guards and can decide to hoist the epoch check. |
| Invalidation complexity | counting: `O(1)` rebuild, `O(dead guards)` bitmap mark, `O(affected regions)` dispatch. Not counting: the next epoch mismatch in any region simply misses and rebuilds. The two costs are separated so the claim survives code growth. |
| Deopt frequency | the design decides invalidation *frequency*, not deopt frequency. Invalidation frequency is at most `#(class/global mutations that affect compiled code)`. A deopt happens when a call enters a region whose epoch has moved, and ADR-0015 already caps it at one per region per epoch (D3). Nothing in the design measures how often that happens in a real program. |
| The claim ADR-0015 as filed made | “it is expected that deoptimization is rarely triggered”. **Withdrawn**: it is presented as a consequence of the design, and the design does not measure it. |
| The claim this contract substitutes | a *bounded* claim, not a frequency claim: “one epoch comparison per region, one epoch bump per invalidating mutation, and at most one deopt per region per epoch”. Each clause is counted by D1, D2 and D3. It says nothing about how often a program actually deoptimizes, and no document in this package may present it as a performance result. |

| # | Criterion | Measurement |
|---|---|---|
| D1 | Region hoisting | a code-shape test counts epoch comparisons per function: exactly one per region, zero per guard |
| D2 | Bulk invalidation | defining one new class bumps exactly one module epoch and marks only the guards that named that class |
| D3 | No storm | a loop that redefines a method 100 times deopts at most once per compiled region per epoch (a counter, not an average) |
| D4 | Derived guards | a derived guard is never marked dead without its prerequisite; a test mutates the prerequisite and observes the derived guard's region retire |
| D5 | The claim is a number | the report states “epoch comparisons per region” and “bumps per mutation” as measured counts, and states no deopt *frequency* or *rarity*; a report that does re-introduces the withdrawn sentence |

## 11. Recommended change to ADR-0012 (filed, not applied)

| ADR-0012 field | Recommended change |
|---|---|
| Decision 2 (root protocol) | replace the register-mask sentence with §2: frame slots as the sole precise root store; registers may hold temporaries between two safepoints; `Word` is the call-boundary representation |
| Decision 3 (helper ABI) | replace “sret or registers per the platform ABI” with the explicit `cranelift_module::Signature` rule of §8 |
| Decision 5 (spike) | replace “(a) register masks obtainable, (b) frame emittable” with C1–C9 |
| Acceptance 1 | replace “register masks on three functions” with “root values recovered on three functions, with spill-rewrite assertion” (C1) and “the ABI assumption is settled per triple” (C10) |
| Acceptance 4 | keep; add “the helper ABI is checked against the generated signatures” |
| Consequences (cost) | replace “one push/pop per call” with “one push/pop per call plus spills of live references across calls; cost measured, not assumed” |
| Revisit criteria | replace “if precise maps are available, drop the shadow stack” with “if the spike shows Cranelift describes vector-register arguments in stack maps, evaluate a register-root protocol with the same C1–C9 suite” |

The same document applies the same discipline to ADR-0015 (D1–D5 above).

## 12. What this document does not do

- It does not close JIT-01. JIT-01's status is *conditional*: the spike must run. Until it does, every statement here is a specification, not a measurement, and §9's C9 is exactly the criterion that turns it into one.
- It does not claim any benchmark. The number “3%+” that appeared in ADR-0012's revisit criterion remains an unmeasured note and is now labelled so.
- It did not verify its own ABI observation. §2.1 separates the verified language fact from the unverified target-specific one, and C10 assigns the verification to the spike.
- It writes no Rust and touches no specification file.
