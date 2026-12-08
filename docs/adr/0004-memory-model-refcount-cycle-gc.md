# ADR-0004: Non-moving objects, reference counting, and a cycle collector

- **Status:** Accepted for Phase 0 planning.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

Python exposes object identity (`id`), weak references, finalizers, and native pointers. A moving garbage collector would invalidate addresses and require pinning or a read barrier for every native access. A pure tracing collector would delay finalizers and change when resources are released. Neither is acceptable for a runtime that claims Python semantics and hosts native services.

The generic value representation also matters. The common 8-byte NaN-boxed encoding steals bits from doubles; Python can observe NaN payload bits. A transparent 16-byte tagged value costs cache density but preserves every bit.

## Decision

1. **Objects never move.** `id(obj)` is the address and is stable for the object's lifetime.
2. **Reference counting** manages acyclic lifetimes and drives `__del__`/weakref timing for the common case.
3. **A tracing cycle collector** using trial deletion reclaims unreachable cycles. It is non-moving, precise, and rooted in stacks, frames, globals, native handles, and the finalizer queue.
4. **The generic `Value` is 16 bytes:** an 8-bit tag, 8 bits of auxiliary data, and a 64-bit payload. Integers in i64 range and IEEE-754 doubles are immediate; arbitrary-precision integers and other objects are heap pointers.
5. **No NaN boxing.** Float bits are preserved exactly.
6. **Precise stack maps** are mandatory at safepoints; conservative stack scanning is forbidden.
7. **Finalizers** run when the last reference is released or when the cycle collector proves unreachability; resurrection is supported once. Cycle-finalizer ordering is not guaranteed.

## Consequences

**Positive**

- `id`, weakrefs, and native pointers remain valid without pinning.
- Resource release is prompt for acyclic objects, matching common Python expectations.
- Float bit patterns and NaN payloads survive arithmetic/serialization.
- The object model is understandable and testable.

**Negative**

- 16-byte values and refcount traffic cost memory bandwidth and registers.
- Refcount operations must be correct on every path, including exceptions and deopts.
- The cycle collector needs traversal support from every container and native object.
- No compaction means fragmentation is possible; allocators must mitigate it.
- Finalizer timing in cycles will not match CPython exactly.

**Neutral**

- Small-integer caching exists as an optimization but is not an identity guarantee.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Moving generational GC | Breaks `id`, native pointers, and weakrefs; requires pinning/read barriers |
| Tracing-only GC | Delays finalization and changes resource-release behavior |
| NaN boxing | Steals double bit patterns; Python-observable corruption |
| 8-byte pointer tagging only | Cannot inline a full i64 or double; frequent boxing |
| 24/32-byte values | More cache pressure without a correctness benefit |

## Revisit criteria

Revisit representation only with measured evidence and a compatibility proof. Non-moving semantics are not negotiable for v1.0. Fragmentation or refcount overhead may justify allocator changes, not a moving collector.

## References

- [04 — Runtime and memory model](../spec/04-runtime-and-memory.md)
- [03 — Type system](../spec/03-type-system.md)
