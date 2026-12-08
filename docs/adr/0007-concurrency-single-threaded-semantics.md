# ADR-0007: Preserve GIL-equivalent concurrency semantics

- **Status:** Accepted for Phase 0 planning.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

Existing Python programs assume that two threads do not execute Python bytecode simultaneously. They rely on this for simple shared-state safety, for C extensions, and for the behavior of locks. Removing that assumption silently is a compatibility break, even if it improves CPU scaling.

At the same time, NYXO must support CPU-bound parallelism and web throughput. Free-threading (PEP 703-style) is a major runtime redesign with broad ecosystem implications and is not required to deliver the first release.

## Decision

1. Python-visible code executes under one interpreter-wide **execution lock**, equivalent to the GIL in its observable guarantee.
2. The lock is released around blocking I/O and documented synchronization waits, as CPython does.
3. Signals are delivered to the main thread at safepoints.
4. True CPU parallelism is opt-in:
   - `@parallel` + `parallel.map/reduce`, checked race-free, using isolated worker processes by default and native threads only for proven native-safe code;
   - web server multi-process mode;
   - native kernels only when effects/aliasing/order are proven.
5. v1.0 does not expose a free-threaded build or concurrent Python object mutation.
6. Native extensions must acquire the execution lock before calling back into Python.

## Consequences

**Positive**

- Existing threading semantics remain valid.
- Reference counting and cycle collection can use non-atomic operations under the lock.
- The C ABI story is simpler and matches existing extension assumptions.
- Parallelism has an explicit, auditable boundary.

**Negative**

- CPU-bound Python threads do not scale; users must use processes or `@parallel`.
- Web throughput relies on multiple processes, which do not share memory.
- The design may look outdated as the Python ecosystem moves toward free-threading.

**Neutral**

- Async tasks run on one event loop under the lock; this is the Python model, not a limitation unique to NYXO.

## Alternatives considered

| Alternative | Why rejected for v1.0 |
|---|---|
| Free-threaded runtime now | Breaks observable assumptions, complicates GC/refcounts, and lacks C-extension support |
| No lock at all | Changes Python semantics and breaks thread-safety assumptions |
| Actor model as the default | A different language model; incompatible with existing code |
| Process-only runtime | High memory/startup cost and no shared objects |

## Revisit criteria

After v1.0, evaluate a free-threaded mode with ecosystem evidence, per-object locking or biased reference counting, and a compatibility plan. It must be opt-in until proven safe.

## References

- [04 — Runtime and memory model](../spec/04-runtime-and-memory.md)
- [06 — Built-in features](../spec/06-builtins.md)
- [02 — Python compatibility](../spec/02-python-compatibility.md)
