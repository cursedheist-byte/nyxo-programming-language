# Proposed ADR register (DEC-01 resolution)

> **Status:** PROPOSED. Fourteen new architecture decision records, `ADR-0009` to `ADR-0022`, one per missing decision `M1`–`M14` identified in the independent review (§12.1). None is accepted; none is filed in `docs/adr/` yet. `docs/adr/README.md` and the specification are unmodified.
> **Resolves:** DEC-01 (Critical), and the decision-level part of RT-01, RT-03, JIT-01, JIT-02, TD-02, TYPE-01, CONC-01, COMPAT-02, AI-01, AI-02, SEC-01, X-01, X-02, EXT-02, DOC-01.
> **Completeness:** each record carries Status, Context, Decision, Alternatives, Consequences, Dependencies, Acceptance and Revisit criteria. `Date` and `References` are omitted because `docs/adr/README.md` step 2 requires them at filing time and they can only be filled then.
> **How to approve:** accept or reject each record individually. A rejected record returns to the owner with a written objection; it does not block the others. Each accepted record is then filed verbatim as `docs/adr/NNNN-<slug>.md` and cross-linked from the specification sections listed under *Amendments on acceptance*.

## Register

| ADR | Register | Decision in one line | Depends on | Applies from |
|---|---|---|---|---|
| [ADR-0009](#adr-0009) | M1 | The compiler audits capabilities; the runtime enforces them at one broker. Audit and enforcement are separate mechanisms with separate guarantees | — | Phase 1 (audit), Phase 3 (enforcement) |
| [ADR-0010](#adr-0010) | M2 | One decorator per extended statement; two classes (execution, value); lowering to `with` and `= D(rhs)`; identity check after resolution | ADR-0011 (object model), ADR-0020 (codes) | Phase 1 |
| [ADR-0011](#adr-0011) | M3 | 16-byte `Value` with a fixed tag partition; 8-byte object header; non-moving; saturating refcount; one allocator per runtime | — | Phase 2 |
| [ADR-0012](#adr-0012) | M4 | MIR is the only inter-tier contract; Tier 1 uses a shadow root stack and a fixed C helper ABI; failure deopts at the next safepoint | ADR-0011 | Phase 3 spike |
| [ADR-0013](#adr-0013) | M5 | One versioned metadata format carries stack maps, safepoints, deopt actions and guard tables for every tier and for AOT | ADR-0011, ADR-0012 | Phase 3 |
| [ADR-0014](#adr-0014) | M6 | `@parallel` has one execution model: snapshot bootstrap, always-serialized values, no identity, ordered aggregate errors; both backends run one suite | ADR-0017, ADR-0020 | Phase 7 |
| [ADR-0015](#adr-0015) | M7 | Guards are 32-bit ids into a per-module table with explicit invalidation epochs; no inline pointer compares | ADR-0011, ADR-0012 | Phase 4 |
| [ADR-0016](#adr-0016) | M8 | A written reflection matrix defines which attributes are stored, computed, or deopt triggers, per module | ADR-0011, ADR-0015 | Phase 5 |
| [ADR-0017](#adr-0017) | M9 | One internal serialization format (`NYXSER v1`) for workers and the sidecar; `pickle` keeps its own wire format for interop | — | Phase 7 |
| [ADR-0018](#adr-0018) | M10 | AI results carry a determinism class measured per configuration, not a per-run boolean | ADR-0019 | Phase 8 |
| [ADR-0019](#adr-0019) | M11 | The sidecar pin rotates on Python security releases under a named owner, with automated NOTICE and CVE checks | — | Phase 8 |
| [ADR-0020](#adr-0020) | M12 | One `NyxoError` taxonomy with stable codes, retryability, and wire renderings shared by web, database, CLI and the sidecar | ADR-0009 | Phase 2 (skeleton), Phase 7 (complete) |
| [ADR-0021](#adr-0021) | M13 | A capability-by-OS matrix names mandatory and best-effort platforms; external prerequisites are blocking dependencies, not deliverables | ADR-0009, ADR-0012, ADR-0019 | Phase 1 |
| [ADR-0022](#adr-0022) | M14 | Traceability records evidence artifacts and a role-based verifier; `verified` without evidence fails validation | — | Phase 1 |

Dependency waves (see [critical-findings-resolution.md](critical-findings-resolution.md#dependency-graph)): **W1** ADR-0009, 0011, 0017, 0019, 0022; **W2** ADR-0010, 0012, 0018, 0020; **W3** ADR-0013, 0015; **W4** ADR-0014, 0016, 0021.

---

## ADR-0009

### Capability audit and enforcement point

- **Status:** Proposed
- **Register item:** M1
- **Context:** `04` §11 describes capabilities as a runtime check while `01` §5.4 sells `call` as an auditable, compile-time-visible request. `07` §7.4 runs user model code under the same model. The review found that development mode only warns (SEC-01), so nothing currently prevents the model from being read as a containment boundary.
- **Decision:** Two mechanisms, never conflated.
  1. **Audit (compiler, always on).** HIR computes an effect summary per function over a closed set: `fs`, `net`, `process`, `gpu`, `db`, `ai`, `env`, `time`, `random`. A call site whose callee has a known effect set is checked against the active policy at compile time; unknown callees produce a `NYX3xxx` *audit* diagnostic, not an error, unless explicit-capability mode is on. The summary is stored in `.nyxmeta` and shown by `nyxo check --effects`.
  2. **Enforcement (runtime, one broker).** Every effectful primitive enters through `CapabilityBroker::request(Cap, Site)`. The broker holds the process policy, records the audit event, and returns `CapabilityError` (a `PermissionError` subclass) before any side effect. `call` is a *site annotation* that the broker records; it grants nothing.
  3. **Sandbox mode is enforcement-only and fail-closed.** `--sandbox` installs a deny-by-default policy and, per platform, an OS-level confinement profile. If a granted capability cannot be enforced on the current platform, `nyxo` refuses to start with exit code 7 rather than pretending.
- **Alternatives considered:**
  - **Compile-time enforcement only.** *Advantage:* zero runtime cost, best diagnostics. *Disadvantage:* defeated by `getattr`, `eval`, `importlib`, native extensions, and any dynamic dispatch; cannot be called a boundary. *Consequence:* the AI sidecar's arbitrary-code claim stays false. Rejected.
  - **OS sandbox only.** *Advantage:* real containment. *Disadvantage:* coarse (whole-process), different mechanism per OS, poor diagnostics, and no way to express per-call policy for a library. *Consequence:* `call` becomes decorative. Rejected as the sole mechanism, retained as the sandbox layer.
  - **Capability-passing at the type level (object-capability model).** *Advantage:* statically sound. *Disadvantage:* requires a linear/affine type discipline that conflicts with Python's aliasing and with gradual typing; would change ordinary code. *Consequence:* breaks L1 compatibility. Rejected for v1.0; may be revisited as an opt-in strictness mode.
- **Consequences:** effect inference becomes load-bearing for diagnostics and must be conservative; every runtime primitive acquires one extra indirection on the slow path only; `--sandbox` gains a platform matrix (ADR-0021); `call` documentation changes from "enables" to "annotates and audits".
- **Dependencies:** none. ADR-0020 depends on this record for the error type; ADR-0021 depends on it for the enforcement matrix.
- **Acceptance criteria:** (1) `nyxo check --effects` prints an effect set for every public function and an unknown-callee audit for dynamic dispatch; (2) a test proves a denied capability raises before the side effect (no file created, no socket opened); (3) `--sandbox` exits 7 on a platform where a granted capability has no enforcement; (4) the sidecar's custom-code path prints its containment status verbatim; (5) the audit event schema is versioned and documented.
- **Revisit criteria:** revisit if dynamic-dispatch audit noise exceeds 5% of diagnostics in the corpus, or if a platform can enforce all nine capabilities.

---

## ADR-0010

### Directive identity and statement-decorator lowering

- **Status:** Proposed
- **Register item:** M2
- **Context:** `01` §5.3 defines execution decorators and value decorators and assigns neither to a directive; `05` §3.2 defers the choice to `06`; `06` classifies nothing. The parser, HIR and each directive can therefore disagree.
- **Decision:** Adopt [decorator-semantics.md](decorator-semantics.md) in full: Python decorators unchanged on definitions; exactly one decorator per extended statement (NYX1005 otherwise); two statement classes (execution → `with D: S`, value → `T = D(rhs)`); class is a property of the resolved built-in directive object; identity checked after name resolution (NYX1004 when shadowed); placement validated in HIR with specific codes.
- **Alternatives considered:**
  - **All statement decorators are context managers.** *Advantage:* one protocol. *Disadvantage:* `@database` must return a proxy through `__enter__`, which cannot rebind the assignment target, so `db` would remain the raw handle. *Consequence:* `@database` becomes unimplementable as written. Rejected.
  - **All statement decorators are value transforms.** *Advantage:* one protocol, trivial lowering. *Disadvantage:* `@display` cannot bracket a `for` loop's execution; capturing only a value does not create a dynamic extent. *Consequence:* the display feature as specified is unimplementable. Rejected.
  - **Per-directive bespoke lowering inside the compiler.** *Advantage:* maximum freedom. *Disadvantage:* contradicts `05:100` ("no directive is implemented by rewriting Python semantics") and makes every future directive a compiler change. *Consequence:* the extension surface stops being a library. Rejected.
  - **N decorators with ordered composition.** *Advantage:* composable. *Disadvantage:* requires enter-failure ordering, mixed-class rules, and exception attribution; all unspecified. *Consequence:* more normative text than v1.0 needs. Deferred; the single-decorator rule is the v1.0 decision.
- **Consequences:** two directives have statement forms and seven do not; the formatter keeps a `DecoratedStmt` node; `05` §3.2's Decorator row splits into two rows; `@display` on generator and async functions is rejected with NYX6305.
- **Dependencies:** ADR-0011 (the directive objects are ordinary heap objects), ADR-0020 (code allocation).
- **Acceptance criteria:** the fifteen tests in [decorator-semantics.md](decorator-semantics.md#test-matrix-acceptance-evidence) pass, and no directive has compiler-private lowering.
- **Revisit criteria:** see the revisit rule in the decorator document (two conditions, both required).

---

## ADR-0011

### Object layout, `Value` tag partition, and allocation

- **Status:** Proposed
- **Register item:** M3
- **Context:** `04` §2 fixes a 16-byte `Value` (`tag:8 | aux:8 | payload:64`) and a non-moving object model, but never partitions the tag space, fixes the header, or says how immediates are distinguished. Every later decision (calling convention, stack maps, native ABI, cache format) depends on this and is expensive to change.
- **Decision:**
  - `Value` is 16 bytes, 8-byte aligned: `tag: u8`, `aux: u8`, `payload: u64` (little-endian in memory, `payload` holds a pointer or an immediate).
  - Tag partition: `0x00–0x1F` immediates (`None`, `True`, `False`, `Ellipsis`, small int in `payload` as `i64` with `aux` unused, `NotImplemented`); `0x20–0x3F` reserved for future immediates; `0x40–0x7F` built-in heap kinds (fixed type id in `aux`); `0x80–0xFE` heap object whose type is dynamic (`aux` = 0, type read from the header); `0xFF` indirect/boxed escape hatch, never produced by v1.0 code.
  - Immediate small ints cover the `i64` range; anything wider boxes to an arbitrary-precision `int`. `aux` is zero for immediates except small int (`aux = 0`) and float is **not** an immediate (a 64-bit float cannot carry its tag without shrinking the mantissa).
  - Object header is 8 bytes: `refcount: u32`, `type: u16`, `flags: u16`; type-specific fields follow at 8-byte alignment. `flags` carries `HAS_FINALIZER`, `IS_WEAKREFABLE`, `IN_CYCLE_CANDIDATE`, `IMMORTAL`.
  - Refcount is non-atomic and saturating at `u32::MAX`; saturation pins the object for the process lifetime and is reported by `nyxo doctor`.
  - One allocator per runtime (size-class arenas, thread-local free lists), not per-thread arenas; stop-the-world collection requires a single ownership point (see RT-03).
- **Alternatives considered:**
  - **NaN boxing (8-byte values).** *Advantage:* halves every slot, better cache behavior, no tag byte. *Disadvantage:* 64-bit floats and 64-bit ints cannot both be immediate; pointer payloads need canonicalization; every float operation must re-canonicalize NaNs; debugging is materially harder. *Consequence:* the `int` fast path shrinks to 48 bits and exact `float` semantics acquire a canonicalization rule. Rejected for v1.0; recorded as the main future memory optimization.
  - **24-byte value (tag + payload + aux).** *Advantage:* no partition pressure, room for inline floats. *Disadvantage:* +50% on every slot and container element; measured cost in the object-heavy suite that the performance envelope already treats as risky. Rejected.
  - **Tagged pointers only (no immediate int).** *Advantage:* simplest tag space. *Disadvantage:* every integer allocation, which destroys the most common fast path. Rejected.
- **Consequences:** the 16-byte claim survives; float is never immediate; the tag space has a documented reserve; `aux` is meaningful only for built-in kinds; the native ABI passes `Value` in two registers.
- **Dependencies:** none. ADR-0012, ADR-0013, ADR-0015, ADR-0016 depend on it.
- **Acceptance criteria:** (1) `size_of::<Value>() == 16` and `align_of::<Value>() == 8` are compile-time assertions; (2) a layout test enumerates every tag and fails on an unassigned one; (3) a saturation test pins an object and observes it in `doctor`; (4) header size and field offsets are documented and asserted; (5) no code outside the layout module constructs a `Value` from raw parts.
- **Revisit criteria:** revisit if the object-heavy benchmark shows >2× CPython RSS with the documented workload, at which point NaN boxing is evaluated against the same benchmark.

---

## ADR-0012

### Backend responsibility, Tier 1 roots, and the helper ABI

- **Status:** Proposed
- **Register item:** M4
- **Context:** `05` §5.2 says all tiers share the MIR contract, but Tier 1 has no root protocol, no helper ABI, and no failure mode, while Tier 2 has all three in prose. JIT-01 records that Cranelift's ability to produce precise stack maps for every safepoint is unverified. Tier 1 is on the correctness-critical path (it is the default tier after warm-up), so an unspecified protocol here is the largest single technical risk in the program.
- **Decision:**
  1. **Responsibility.** Tier 0 interprets MIR. Tier 1 (Cranelift) compiles MIR with *no* speculative optimizations: no inlining beyond trivial leaf helpers, no escape analysis, no refcount elision, no guard elimination. Tier 2 (LLVM) owns all speculation and all guard insertion. A guard that Tier 1 cannot prove is simply not present, because Tier 1 does not speculate.
  2. **Root protocol.** Tier 1 maintains an explicit **shadow root stack** in the thread context: each compiled frame pushes a frame record `{prev, nslots, slot_kind[], slots[]}` at entry and pops at exit; every live `Value` that can hold a heap pointer is either in a register tracked by a per-safepoint *register mask* or spilled to a described slot. GC walks the shadow stack, not the machine stack. Stack maps remain the source of truth for *which registers* hold roots; they are not required to describe spill slots beyond the frame record.
  3. **Helper ABI.** All runtime calls go through `extern "C" fn(ctx: *mut ThreadContext, ...)` helpers with fixed signatures; helpers may allocate, may trigger GC at a safepoint, and return `Value` by sret or in registers per the platform ABI. No helper may call back into compiled code.
  4. **Failure mode.** Tier 1 never half-executes a deopt: it records the current MIR program point at each safepoint; on failure it reconstructs the MIR frame and resumes at that point in Tier 0. Allocation failure raises `MemoryError` at the safepoint, after roots are consistent.
  5. **Spike before commitment.** The Phase 1 deliverable includes a Cranelift spike that proves (a) the register mask at each safepoint is obtainable, and (b) the shadow-stack frame can be emitted. If (a) fails, the fallback is a conservative register-save protocol for Tier 1 only, documented here.
- **Alternatives considered:**
  - **Precise stack maps for both registers and spills in Tier 1.** *Advantage:* no shadow stack, less per-call overhead. *Disadvantage:* depends on a Cranelift API surface that is not verified to exist for arbitrary safepoints; a gap discovered in Phase 4 invalidates the calling convention. *Consequence:* high schedule risk on the critical tier. Rejected as the primary plan; retained as the optimization if the spike proves it.
  - **No GC in Tier 1 (fall back to Tier 0 at every allocation).** *Advantage:* trivial correctness. *Disadvantage:* removes Tier 1's reason to exist for allocation-heavy Python code. Rejected.
  - **Handle-based rooting (every object reached through an index).** *Advantage:* trivially correct, no stack maps. *Disadvantage:* an indirection on every field access and a handle table that must be kept consistent; measured cost is large for Python-shaped code. Rejected.
  - **Tier 1 performs inlining and guard elimination like Tier 2.** *Advantage:* one optimizer. *Disadvantage:* doubles the deopt surface and puts speculation on the default tier. Rejected: Tier 1 stays conservative by design.
- **Consequences:** Tier 1 is slower than it could be and much easier to trust; the shadow stack costs one push/pop per call; the helper ABI becomes a stable internal contract; the Phase 1 spike is a gate, not a nice-to-have.
- **Dependencies:** ADR-0011. ADR-0013 and ADR-0015 depend on it.
- **Acceptance criteria:** (1) the spike report shows register masks and shadow frames for three representative functions, or records the conservative fallback; (2) a GC stress test collects while Tier 1 frames are live and finds no unrooted object; (3) a deopt test resumes in Tier 0 at the exact MIR point with identical observable state; (4) no Tier 1 helper calls compiled code; (5) `MemoryError` is raised at a safepoint with a consistent shadow stack.
- **Revisit criteria:** revisit after the spike; if precise maps are available, drop the shadow stack for a measured 3%+ win.

---

## ADR-0013

### Metadata format for stack maps, safepoints, deopt and guards

- **Status:** Proposed
- **Register item:** M5
- **Context:** Tier 2 emits deopt tables, Tier 1 needs safepoint/root descriptions, and AOT must embed a Tier 0 fallback. `05` and `03` describe the *contents* of these tables but never a format, so three producers would invent three encodings and the AOT fallback could not be validated against the JIT.
- **Decision:** One format, `NYXMETA v1`, embedded as a section in `.nyxo` artifacts and in the JIT cache. Contents: header (`magic`, `version`, `pointer_size`, `endianness`, `content_hash`); function table (name hash, MIR id, code span); per function: frame layout, safepoint table (`pc → {root_mask, stack_slots[], deopt_action}`), inline-frame table, guard table (`guard_id → {kind, operand, epoch}`), and exception table. Encoded as fixed-width little-endian records with a varint side table, compressed with a pinned zstd level; determinism requires a fixed encoder version.
- **Alternatives considered:**
  - **Per-backend formats.** *Advantage:* each backend does what it likes. *Disadvantage:* AOT cannot embed a Tier 1 fallback that the JIT can consume; cache entries become backend-locked. *Consequence:* the AOT fallback in `05` §7 becomes unimplementable. Rejected.
  - **DWARF as the metadata format.** *Advantage:* standard, tooling exists. *Disadvantage:* DWARF describes locations, not deopt actions or guard epochs; consumers would still need a side table. *Consequence:* two formats, one of them heavy. Rejected for runtime metadata; DWARF remains the debug-info format.
  - **FlatBuffers/Cap'n Proto.** *Advantage:* schema evolution, generated code. *Disadvantage:* a build dependency in the compiler core and non-trivial deterministic encoding guarantees. *Consequence:* supply-chain and reproducibility cost for little gain. Rejected; a hand-rolled fixed-width format is smaller and easier to hash.
- **Consequences:** one encoder, one decoder, one validator; the cache is portable across tiers; a version mismatch forces recompilation rather than execution.
- **Dependencies:** ADR-0011, ADR-0012.
- **Acceptance criteria:** (1) a round-trip test encodes and decodes a corpus of functions with identical bytes on two runs; (2) a corrupted section is refused before execution; (3) AOT fallback and JIT cache use the same decoder; (4) the format has a written versioning policy (additive fields only within a major version).
- **Revisit criteria:** revisit if metadata exceeds 15% of artifact size on the corpus.

---

## ADR-0014

### `@parallel` execution model

- **Status:** Proposed
- **Register item:** M6
- **Context:** `06` §6.3 says the process backend preserves no identity and serializes values, while `06` §6.2 and §6.4 state one identical contract for both backends; fallback to sequential is observable under the process backend. Nothing says whether worker imports re-run module side effects.
- **Decision:**
  1. **Bootstrap.** The parent imports the module graph once and builds a *worker snapshot* (module-level immutable values plus an explicit list of re-importable modules). Workers start from the snapshot; they do not re-execute module top-level code. Modules that cannot be snapshotted make the function uncertifiable with a documented diagnostic.
  2. **Values, never identities.** Arguments and results are always serialized through `NYXSER` (ADR-0017), including in sequential fallback. A returned object is a value; `is` across the boundary is never true and is documented as such.
  3. **Fallback equivalence.** Sequential fallback must be observationally identical to parallel execution, including copy semantics, error aggregation order, and the absence of shared mutation. A test asserts this by running the same job with `workers=1,2,8` and comparing a canonical result digest.
  4. **Errors.** A worker exception is re-raised in the parent as `ParallelWorkerError` carrying the remote traceback as text, aggregated in input order into an `ExceptionGroup`. Frame objects are not transported.
  5. **Backends.** The process backend is the only v1.0 backend. The native-thread backend, when added, must pass the same suite unchanged; it is not a second contract.
- **Alternatives considered:**
  - **Imports run in each worker (fork-like isolation).** *Advantage:* fresh state, simple implementation. *Disadvantage:* module side effects run N times, violating the "backend is an optimization" promise. *Consequence:* users write backend-specific code. Rejected.
  - **Shared-memory threads as the default.** *Advantage:* no serialization cost. *Disadvantage:* reintroduces shared mutable state under one execution lock; the certificate cannot be enforced. Rejected for v1.0.
  - **`fork()` on POSIX, spawn elsewhere.** *Advantage:* cheap startup. *Disadvantage:* divergent semantics across OSes and unsafe with threads. Rejected.
- **Consequences:** worker startup requires a snapshot step; module-level state is explicitly non-shared; the certificate gains a module-state clause.
- **Dependencies:** ADR-0017, ADR-0020.
- **Acceptance criteria:** (1) a module with a top-level counter shows one increment regardless of worker count; (2) `is` is false across the boundary in both backends; (3) `workers=1` and `workers=8` produce identical canonical digests on the conformance suite; (4) exception order matches input order in 100 randomized runs.
- **Revisit criteria:** revisit when the native backend lands; the contract may not change, only the implementation.

---

## ADR-0015

### Guard representation and invalidation

- **Status:** Proposed
- **Register item:** M7
- **Context:** `03` §4–§6 describes guards (class version, global version, type id, shape) and their invalidation, but not their representation, ownership, or cost. Type-system work cannot start without it, and MIR must know whether a guard is a value, a call, or a table entry.
- **Decision:** A guard is a 32-bit `GuardId` resolved through a per-module guard table with entries `{kind, operand, epoch, site}`. Four kinds in v1.0: `class_version(class_id, version)`, `global_version(global_id, version)`, `type_id(value_slot, type_id)`, `shape(class_id, field_bitmap)`. Invalidation increments a module epoch and marks affected ids dead via a bitmap; compiled code checks `epoch == expected_epoch` once per guard region, not per guard. Guards are side-effect-free and are placed only before a side effect; no guard may follow a store, a call with effects, or an allocation that can raise.
- **Alternatives considered:**
  - **Inline pointer/version compare per guard.** *Advantage:* no indirection. *Disadvantage:* one branch per guard and no way to invalidate in bulk. *Consequence:* pathological deopt storms on class redefinition. Rejected.
  - **Dependency lists per guard (each guard records what invalidates it).** *Advantage:* precise invalidation. *Disadvantage:* memory and bookkeeping on every guard, and the list must itself be maintained under the execution lock. Rejected for v1.0.
  - **Global epoch only (no per-module tables).** *Advantage:* trivial. *Disadvantage:* any class definition anywhere invalidates everything. *Consequence:* unusable with dynamic imports. Rejected.
- **Consequences:** invalidation is O(affected guards), not O(all); MIR carries `GuardId` operands; the metadata format (ADR-0013) stores guard tables.
- **Dependencies:** ADR-0011, ADR-0012.
- **Acceptance criteria:** (1) redefining a method invalidates exactly the guards that observed the class and no others (test counts deopts); (2) no guard is emitted after a side effect (MIR verifier check); (3) epoch check is hoisted per region, verified by a code-shape test; (4) guard tables round-trip through NYXMETA.
- **Revisit criteria:** revisit if guard-table indirection exceeds 2% on the dynamic suite.

---

## ADR-0016

### Reflection surface and its deopt obligations

- **Status:** Proposed
- **Register item:** M8
- **Context:** `04` §9.1 mentions reflection in one bullet; `03` lists reflection as an optimization barrier. `inspect`, `typing`, `dataclasses`, `enum`, `abc`, and `functools` all depend on attributes (`__code__`, `__globals__`, `__defaults__`, `__wrapped__`, `f_locals`, `__annotations__`) whose exact mutability determines whether optimized frames can exist.
- **Decision:** A written matrix, per module, with three states per attribute: **stored** (a real field, readable and writable, no deopt), **computed** (materialized on read, deopt not required), **deopt trigger** (writing it, or reading it from an optimized frame, forces deoptimization of that frame). v1.0 decisions: `__code__`, `__defaults__`, `__kwdefaults__`, `__annotations__`, `__dict__` are stored; `f_locals` is a PEP 667 proxy and a deopt trigger; `__globals__` is stored and read-only; `__wrapped__` is stored (ADR-0010 writes it). Any reflection API not in the matrix is unsupported and raises `NotImplementedError` naming the matrix section.
- **Alternatives considered:**
  - **Full CPython fidelity including `frame.f_locals` write-through.** *Advantage:* maximum compatibility. *Disadvantage:* requires a sync-back protocol from optimized frames, a second deopt direction, and ownership of an intricate CPython behavior. *Consequence:* weeks of work on a rarely used path. Deferred: v1.0 makes writing `f_locals` a deopt trigger and documents the difference.
  - **Minimal reflection (no `inspect` support beyond signatures).** *Advantage:* cheap. *Disadvantage:* `dataclasses`, `typing`, and every test framework break. Rejected.
  - **Lazy materialization without deopt.** *Advantage:* fast common path. *Disadvantage:* the materialized view goes stale when optimized code mutates state. Rejected: silently wrong.
- **Consequences:** the matrix is a compatibility contract, not an implementation note; `sys.settrace` and `sys.setprofile` are deopt triggers for the frames they observe; tooling can rely on the matrix.
- **Dependencies:** ADR-0011, ADR-0015.
- **Acceptance criteria:** (1) every attribute in the matrix has a test for read, write, and optimized-frame behavior; (2) `inspect.signature`, `dataclasses.dataclass`, `enum.Enum`, and `functools.wraps` pass their CPython-derived suites; (3) a frame observed by `sys.settrace` deopts and reports correct line events; (4) unsupported reflection raises with the matrix section named.
- **Revisit criteria:** revisit PEP 667 write-through in v1.x if the compatibility corpus shows real-world dependence.

---

## ADR-0017

### Internal serialization format

- **Status:** Proposed
- **Register item:** M9
- **Context:** `@parallel` workers, `multiprocessing`, the AI sidecar, and the package cache each need to move values between processes; `02` D-18 promises a `pickle` subset with interop tested separately. Without one format, four serializers appear and none is versioned.
- **Decision:** `NYXSER v1` is the single *internal* format: a self-describing binary encoding with a header (`magic`, version, endianness, type-table hash), length-prefixed records, and an explicit allowlist of serializable types (scalars, `str`, `bytes`, `list`, `tuple`, `dict`, `set`, `frozenset`, dataclasses, `Enum`, `datetime`, arrays via a typed buffer record, and user classes that opt in). Decoding is allowlist-first: an unknown type id is an error, never a dynamic import. `pickle` is **not** replaced: the `pickle` module implements CPython protocols 4/5 on its own wire format for interop, and `pickle`'s security policy (no unpickling of untrusted data) is unchanged. The sidecar uses `NYXSER` over its IPC channel.
- **Alternatives considered:**
  - **Use `pickle` everywhere.** *Advantage:* one implementation, interop for free. *Disadvantage:* pickle is code-executing by design; using it as an internal transport makes every worker boundary a deserialization attack surface and freezes the format to CPython's. *Consequence:* contradicts `07` §9's artifact policy. Rejected.
  - **MessagePack/Arrow.** *Advantage:* mature, fast. *Disadvantage:* two formats again (Arrow for arrays, MessagePack for scalars) or poor Python type coverage; extra dependencies in the runtime. Rejected for v1.0.
  - **Reuse the package artifact format.** *Advantage:* one encoder. *Disadvantage:* artifacts are code+cache, not values; the trust model differs. Rejected.
- **Consequences:** one encoder with a documented type table; `pickle` interop stays a separate, measured item (COMPAT-02); serialization failures are `ParallelSerializationError` before work starts where statically detectable.
- **Dependencies:** none. ADR-0014 and the sidecar protocol depend on it.
- **Acceptance criteria:** (1) round-trip tests for every allowlisted type, including dataclasses and `Enum`; (2) an unknown type id fails with a stable error and no import; (3) the format is versioned and refuses a newer major version; (4) `pickle` interop results are reported as a percentage, never as a claim.
- **Revisit criteria:** revisit if a vetted format (e.g. a maintained Arrow IPC binding) removes the hand-written encoder without adding a code-execution path.

---

## ADR-0018

### AI determinism classes

- **Status:** Proposed
- **Register item:** M10
- **Context:** `07` §5.4 refuses to promise bitwise reproducibility across GPUs, but its acceptance criterion and ADR-0006's revisit trigger are evaluated against a single boolean, and nothing defines how the boolean is established.
- **Decision:** Every training or evaluation run is tagged with a determinism class, **measured**, not declared: `bitwise` (two consecutive runs on the same configuration produce identical metric bytes), `statistically stable` (metrics agree within a documented tolerance), `unverified` (not measured, or measured and failing both). The class is computed by `nyxo ai doctor --determinism-check` and recorded in the run manifest together with thread counts, library versions, device, and driver. A release ships `determinism-matrix.json` listing configurations that reached `bitwise`.
- **Alternatives considered:**
  - **Per-run boolean declared by the sidecar.** *Advantage:* cheap. *Disadvantage:* not measured; a naïve implementation returns `true` because the user passed `deterministic=True`. *Consequence:* the dishonesty failure the document warns about. Rejected.
  - **Promise bitwise everywhere.** *Advantage:* simple marketing. *Disadvantage:* false on GPU atomics, cuDNN heuristics, TF32, and multi-GPU reductions. Rejected.
  - **No determinism claim at all.** *Advantage:* safe. *Disadvantage:* removes a real differentiator and hides information users need for debugging. Rejected.
- **Consequences:** the doctor command becomes a release gate; manifests grow a small, versioned block; the report never prints a class it did not measure.
- **Dependencies:** ADR-0019 (the matrix ships with the pinned environment).
- **Acceptance criteria:** (1) `doctor --determinism-check` runs the same job twice and reports a class; (2) a run report cannot claim `bitwise` without a matrix entry; (3) manifests contain thread counts and library versions; (4) the tolerance for `statistically stable` is written and versioned.
- **Revisit criteria:** revisit when a backend provides a documented bitwise mode.

---

## ADR-0019

### Sidecar lifecycle, pinning and attribution

- **Status:** Proposed
- **Register item:** M11
- **Context:** The sidecar pins an interpreter and wheel set (`07` §7.2) with hashes. ADR-0008 requires NOTICE attribution and an audit on every update, but no owner, cadence, or rotation rule exists; a pinned runtime left unrotated becomes an unpatched runtime.
- **Decision:** A named workstream (`10` §14) owns the sidecar. Rotation is triggered by every CPython security release for the pinned minor line and by any High/CVE advisory in the wheel set, whichever comes first, and at minimum once per quarter. A lockfile with hashes is verified at startup; NOTICE is generated from the resolved wheel set, diffed in CI, and shipped; offline bundles carry a manifest version. `nyxo ai doctor` reports pin age and, when online, known advisories.
- **Alternatives considered:**
  - **Track the newest Python for the sidecar automatically.** *Advantage:* always patched. *Disadvantage:* PyTorch wheel availability lags releases; automatic upgrades break reproducibility. Rejected.
  - **Vendor the sidecar into the main build.** *Advantage:* one version story. *Disadvantage:* the compiler's release cadence becomes PyTorch's. Rejected.
- **Consequences:** two independent release clocks; the offline bundle must be regenerated per rotation; attribution automation becomes a build requirement.
- **Dependencies:** none. ADR-0018 depends on it for matrix shipping.
- **Acceptance criteria:** (1) CI fails on a stale NOTICE or an unhashed wheel; (2) `doctor` prints pin age and advisories; (3) a rotation runbook exists and has been executed once end-to-end; (4) the bundle manifest records the resolved versions.
- **Revisit criteria:** annual review of the rotation cadence against actual advisory volume.

---

## ADR-0020

### Error and diagnostic taxonomy

- **Status:** Proposed
- **Register item:** M12
- **Context:** `06` has per-feature codes but no common exception base or rendering contract; `07` has `NYX7101`–`NYX7115`; `08` has exit codes; the web layer renders HTTP. Without one taxonomy, three subsystems invent three error models (EXT-02, CONC-01).
- **Decision:** One base `NyxoError(Exception)` with `code: str`, `severity`, `retryable: bool`, `context: dict`, `http_status: int | None`, and `wire() -> dict`. Every integrated-service error subclasses it; every diagnostic has a stable code from the documented ranges (`01` §7.2). A single table maps exception class → code prefix → HTTP status → exit code → rendering rule (web body, CLI text, DAP message). Python built-ins used for compatibility (`TypeError`, `ValueError`, `PermissionError`) are preserved where Python code expects them, and `NyxoError` is used where NYXO is the only producer.
- **Alternatives considered:**
  - **Plain Python exceptions, no codes.** *Advantage:* familiar. *Disadvantage:* no stable machine contract; the CLI and web must re-derive meaning. Rejected.
  - **Codes only, no exception hierarchy.** *Advantage:* simple. *Disadvantage:* `except` cannot be used idiomatically. Rejected.
  - **One giant enum of codes with no classes.** *Advantage:* exhaustive. *Disadvantage:* users cannot catch categories. Rejected.
- **Consequences:** the web layer's error mapping is table-driven; `nyxo check --json` and DAP share the same code set; new features must allocate codes before shipping.
- **Dependencies:** ADR-0009 (`CapabilityError`), ADR-0014 (`ParallelWorkerError`), ADR-0010 (directive codes).
- **Acceptance criteria:** (1) every code in `06`, `07`, `08` appears in the table with class, HTTP status, and exit code; (2) no code is allocated twice (validator check); (3) a web 4xx/5xx and a CLI failure for the same cause share a code; (4) `NyxoError.wire()` is covered by a schema test.
- **Revisit criteria:** none expected; codes are append-only.

---

## ADR-0021

### Platform matrix and external prerequisites

- **Status:** Proposed
- **Register item:** M13
- **Context:** Every phase gate assumes Windows, Linux, and macOS in lockstep, but the per-platform cost is uneven (JIT memory protection and unwinding, `@ui` renderers, GPU backends, sidecar wheels, installer signing), and some prerequisites are external (certificates, notarization). The review found this to be the largest unmodelled schedule multiplier.
- **Decision:** A capability × OS matrix in `10`, with each cell marked `required`, `best-effort`, or `untested`, and each `required` cell naming its owning phase and CI platform. Mandatory for v1.0: Windows x86-64 and Linux x86-64 for the language, runtime, CLI, and AOT; macOS arm64 for the same; `@ui` requires one renderer per required OS but accessibility only on the two with automation; `@gpu` supports one backend per OS and may ship with none on macOS if the matrix says `untested` and the feature fails loudly. External prerequisites (code-signing certificate, Apple notarization credentials, CI runners) are listed as **blocking dependencies** of the phase that needs them, not as deliverables.
- **Alternatives considered:**
  - **Linux-only v1.0, other OSes later.** *Advantage:* fastest path. *Disadvantage:* contradicts the product requirement and makes the JIT/ABI Windows work a later rewrite. Rejected by the owner's stated scope; recorded as the fallback if macOS CI cannot be secured.
  - **All three OSes for every feature.** *Advantage:* clean promise. *Disadvantage:* triples the cost of every low-level item; the schedule absorbs it silently. Rejected.
  - **Declare parity without a matrix.** *Advantage:* no work. *Disadvantage:* exactly the current state, which the review rejected. Rejected.
- **Consequences:** phase reports must include the matrix; a red cell needs a waiver with an expiry; CI must name platforms per row.
- **Dependencies:** ADR-0009, ADR-0012, ADR-0019.
- **Acceptance criteria:** (1) the matrix exists with every cell assigned; (2) each phase report reproduces it; (3) external prerequisites have an owner and a date-free trigger; (4) a red `required` cell blocks the gate unless waived in writing.
- **Revisit criteria:** after Phase 5, when the real per-OS cost is known.

---

## ADR-0022

### Traceability evidence and sign-off

- **Status:** Proposed
- **Register item:** M14
- **Context:** `requirements-traceability.yaml` records status but not who verified a requirement or which artifact proves it, so `verified` is an assertion. The Phase 10 gate depends on enumerating evidence.
- **Decision:** Add three fields to every requirement and gate: `evidence: [path | job-id]`, `verified_by: role` (not a person), and `waiver: {reason, expires}` when applicable. `status: verified` requires at least one resolvable evidence entry; `waived` requires an unexpired waiver. The validator enforces both. Roles are `language`, `runtime`, `codegen`, `compat`, `security`, `release`.
- **Alternatives considered:**
  - **Free-text notes.** *Advantage:* no schema work. *Disadvantage:* unverifiable and unqueryable. Rejected.
  - **Separate evidence database.** *Advantage:* richer. *Disadvantage:* a second source of truth and a service to run. Rejected for v1.0; the YAML is the database.
- **Consequences:** the validator grows two checks; every phase report must attach evidence before claiming a gate; waivers expire visibly.
- **Dependencies:** none.
- **Acceptance criteria:** (1) validator rejects `verified` without evidence and `waived` without an unexpired waiver; (2) all eleven gates carry evidence by the end of Phase 1; (3) evidence paths resolve in CI; (4) a waiver expiry fails the build on the day it lapses.
- **Revisit criteria:** if evidence volume exceeds what YAML review can sustain, move to a generated index while keeping YAML as the source.

---

## Amendments required on acceptance

Filing these records is not sufficient: each accepted ADR requires a small, specified edit to the documents that currently contradict it. The edits are listed here so the owner can approve them together and so no accepted decision is left unreflected in the specification.

| ADR | Documents to amend | Edit |
|---|---|---|
| ADR-0009 | `04` §11, `05` §11, `07` §7.4, `08` §17.2 | Replace the single capability paragraph with the audit/enforcement split; restate `call` as annotation; state the sidecar's containment status |
| ADR-0010 | `01` §5.3, `05` §3.2, `06` §1.1 | Replace the two-model text with a reference to `decorator-semantics.md`; split the Decorator lowering row |
| ADR-0011 | `04` §2, §4.4 | Add the tag partition, header layout, and single-allocator rule |
| ADR-0012 | `05` §5.2, §5.3 | Add the root protocol, helper ABI, and Tier 1 failure mode; mark the spike as a Phase 1 deliverable |
| ADR-0013 | `05` §6.3, §7 | Replace prose table descriptions with the `NYXMETA v1` reference |
| ADR-0014 | `06` §6.2–§6.4 | Add the execution model; replace identity language |
| ADR-0015 | `03` §4, §6 | Add guard kinds, `GuardId`, and the epoch rule |
| ADR-0016 | `04` §9.1, `02` §8 | Add the reflection matrix reference and the supported API list |
| ADR-0017 | `02` D-18, `06` §6.3 | Add `NYXSER` as the internal format; keep `pickle` separate |
| ADR-0018 | `07` §5.4, §11 | Replace the boolean with the measured class |
| ADR-0019 | `07` §7.2, ADR-0006, `08` §13 | Add rotation, owner, NOTICE automation |
| ADR-0020 | `06` §1, `08` §2 | Add the taxonomy table and code-allocation rule |
| ADR-0021 | `10` §3, §13, §15 | Add the platform matrix and blocking prerequisites |
| ADR-0022 | `requirements-traceability.yaml`, `tools/validate_docs.py` | Add the three fields and two checks |

## Second-level amendment proposals (A–F)

Filing the records above was the first-level deliverable. The second-level review found five of them to be under-specified in ways a parser or a code generator would have to invent. The proposed amendments are below; each one is a *candidate edit to a record that is still unfiled*, so approving them changes the record before it is ever created, rather than amending a decision.

| CR | Finding | Documents | Nature of the change | Disposition |
|---|---|---|---|---|
| A | recovery and precedence | [parser-recovery-rules.md](parser-recovery-rules.md) | new normative supplement, no decision changed | resolved by proposal |
| B | identity, binding, rebinding | [directive-binding-semantics.md](directive-binding-semantics.md) | new normative supplement | resolved by proposal |
| C | Tier 1 roots and deopt | ADR-0012 | two assumptions in the filed text are **corrected**, not extended (register masks, `Value` passing) | resolved by amendment; the spike remains the gate |
| D | guard invalidation | ADR-0015 | relationships stated; one performance claim downgraded | resolved by amendment |
| E | dataset-to-training dataflow | `07` §§1, 3, 4, 5 via [ai-dataflow-contract.md](ai-dataflow-contract.md) | six questions get one answer each | resolved by proposal |
| F | additional observations | ADR-0011, 0012, 0014, 0018, 0022 | field additions and falsifiable counters | resolved by amendment, except F3 |

### F1 — ADR-0011 (object layout)

| # | Observation | Proposed change | Acceptance |
|---|---|---|---|
| F1a | “16-byte `Value`” is a **convention**, because Rust lowers it to an `i128` register for a 16-byte payload, so it cannot be the calling convention everywhere | keep 16 bytes as the spec and ABI at the object boundary; state that the *register* ABI at helper calls is the 8-byte `Word` of the deopt contract | a `size_of` test and a calling-convention test that fails when a `Value` is passed to a helper |
| F1b | the tag partition does not say how an immediate that does not fit in 8 bytes is stored | one line: such a value is carried as an `OBJECT` | a layout test enumerating every tag |
| F1c | “single allocator” is stated but not measured | add “the number of reachable allocators is exactly one in tests and in a release build” | a test that scans the runtime's allocator registry |

### F2 — ADR-0012 (Tier 1 roots and helper ABI)

| # | Observation | Proposed change | Acceptance |
|---|---|---|---|
| F2a | “register mask” unverified | [tier1-gc-deopt-contract.md](tier1-gc-deopt-contract.md) §2: frame slots are the only precise root store | C1–C9 of that document |
| F2b | spike too weak | spike proves **recovery**, not mask generation | C1: the object survives a GC during the call, is reloaded from its slot with the same address |
| F2c | “sret or registers per the platform ABI” names no ABI | every helper's signature is declared in `cranelift_module::Signature` terms; no helper receives a `Value` | a signature-table test |
| F2d | “MIR resume point” under-specified | the stage rule: before, in-flight, committed | a deopt-resume test asserts the next operation, not the resumed state |

### F3 — ADR-0014 (`@parallel` execution model)

| # | Observation | Proposed change | Acceptance |
|---|---|---|---|
| F3a | “worker snapshot” names no mechanism | name the **entry-point re-execution** mechanism: a child interpreter starts, imports a bootstrap module generated from the parent's snapshot, and resumes at a serialized entry point | a test asserts a module with a side effect runs it once, for `workers=1,2,8` |
| F3b | “module-level immutable values” are not defined | every module-level value is serialized; an unserializable one makes the function uncertifiable with a diagnostic naming the object | a test with a module-level `open()` handle |
| F3c | the platform split is unstated | Windows uses process spawn, POSIX uses process spawn too: no `fork` path in v1.0 | one suite on both platforms |
| F3d | cost claim absent | the cost model (RSS, start latency) is **measured**, not promised | a benchmark recorded in the Phase 7 report |

Status of F3: **conditional** on the entry-point re-execution mechanism, which this package can name but cannot prove renders the “backend is an optimization” promise honest. If it does not, `@parallel` must be re-scoped.

### F4 — ADR-0018 (determinism class)

| # | Observation | Proposed change | Acceptance |
|---|---|---|---|
| F4a | “identical metric bytes” is not falsifiable when runs differ slightly | add two measured numbers to the manifest: `mismatched_bytes` and `max_abs_delta` | the report prints both, and a class is claimed only from them |
| F4b | the class set is not ordered | order: `unverified` < `statistically stable` < `bitwise`; a run claims only a class it *measured* | a report cannot claim `bitwise` without two runs |
| F4c | the tolerance for “statistically stable” is unnamed | the tolerance is a versioned field of `determinism-matrix.json` | the matrix is a release artifact |

### F5 — ADR-0022 (traceability evidence)

| # | Observation | Proposed change | Acceptance |
|---|---|---|---|
| F5a | `evidence: [path \| job-id]` accepts an unverifiable id | `job-id` must be a resolvable link, and a path must exist at validation time | a validator test with a dangling path |
| F5b | `verified_by: role` has no separation-of-duties rule | the verifier role must differ from the role that produced the evidence | a test with `release` verifying `language` evidence passes, same role fails |
| F5c | a waiver is a reason and an expiry, and nothing else | the waiver must name the requirement and appear in the phase report | a phase-report checklist |

## Self-checks that guard §"Honest accounting"

| # | Check | Result |
|---|---|---|
| S1 | Every Critical has a resolution whose acceptance criteria are measurable on an artifact | yes: A (A1–A6), B (B1–B6), C (C1–C9), D (D1–D5), E (E1–E7) |
| S2 | Every second-level question has exactly one answer | yes, each in one document, each question listing its alternatives |
| S3 | No new contradiction is introduced | the superseded sentences are listed in [second-level-review-corrections.md](second-level-review-corrections.md) §14 |
| S4 | Nothing here is claimed as measured | no benchmark, no spike, no compiler exists in this repository |
| S5 | No original file is modified | `docs/spec/*`, `docs/adr/*`, `docs/phases/*` and the first-level package are untouched by this package, apart from appendix F of this register, which appends |

## Approval record

| Field | Value |
|---|---|
| Prepared by | Independent review follow-up (Phase 0) |
| Status | PROPOSED — no record accepted |
| Owner decision required | Accept, reject, or amend each of the fourteen records |
| Blocking for Phase 1 | ADR-0009, ADR-0010, ADR-0011, ADR-0022 |
| Not blocking Phase 1 | ADR-0012–0019 (needed at Phases 3–8), ADR-0020, ADR-0021 |
| Date approved | _pending_ |
| Signature | _pending_ |
