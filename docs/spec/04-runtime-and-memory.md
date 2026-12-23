# 04 — Runtime and memory model

> **Status:** Phase 0 draft. Normative for the runtime implementation in Phases 2–5.
> **Design stance:** correct Python-observable lifetime and mutation semantics first; native efficiency through representation choices, escape analysis, and exact-type fast paths — not through a different object model.

## 1. Constraints

The runtime must support all of the following at the same time:

1. arbitrary-precision integers, IEEE-754 doubles, Unicode strings, ordered dictionaries, and user-defined classes;
2. reference-count-visible behavior for `__del__`, weak references, and the common cases Python programs observe;
3. mutable objects shared through Python references, with mutation visible exactly where Python says it is;
4. exceptions, generators, coroutines, frames, and tracebacks that can be inspected;
5. a GIL-equivalent guarantee for Python code, so existing threading assumptions do not silently break;
6. native code paths that avoid boxing, reference-count traffic, and generic dispatch when analysis proves it safe;
7. memory safety in the presence of untrusted input, without relying on the C API's ownership conventions.

The resulting model is deliberately close to CPython in semantics and deliberately different in implementation.

## 2. Value representation

### 2.1 The generic `Value`

The generic runtime value is a 16-byte tagged union:

```text
+--------+--------+----------------------------+
| tag:8  | aux:8  | payload:64                 |
+--------+--------+----------------------------+
```

| Tag | Payload | Notes |
|---|---|---|
| `NONE`, `TRUE`, `FALSE`, `ELLIPSIS`, `NOT_IMPLEMENTED` | none | Singletons; no allocation |
| `INT` | signed 64-bit | Fast path for integers in range; overflow promotes to `BIGINT` |
| `FLOAT` | IEEE-754 binary64 bits | Exact bits preserved, including NaN payloads |
| `BOOL` | 0/1 | Distinct from `INT` so `repr` and identity rules remain correct |
| `OBJECT` | aligned pointer | All heap objects: strings, big integers, containers, instances, types, modules, exceptions, frames |

**Current implementation status.** The `BIGINT` payload does not exist yet:
`crates/nyx_runtime` represents every integer as `Value::Int(i64)`, which is
also why an integer literal outside `i64` is a compile-time error (`NYX1207`)
rather than a boxed value. Until `BIGINT` lands, the promotion rule in
[03-type-system.md](03-type-system.md) §8 ("promote to arbitrary precision;
never wrap") cannot be honoured, and the runtime raises `OverflowError`
instead of returning a wrong number. `struct`'s `Q`/`N`/`P` codes share the
limit: an unsigned 64-bit value above `i64::MAX` is unrepresentable, so
`unpack` reports `OverflowError` where CPython returns the full value. Both
are the same gap and close together.

Why 16 bytes instead of the common 8-byte NaN-boxed representation: NaN-boxing must steal bit patterns from doubles. Python can observe a double's exact bits through `struct.pack`, `float.hex`-adjacent tooling, and serialization. Changing NaN payloads to encode tags creates a compatibility bug in exchange for cache density. NYXO chooses a transparent tagged union for the generic path and unboxed registers for specialized code. The cost is acceptable because specialized code does not use `Value` for hot arithmetic; the correctness benefit is not negotiable.

`Value` is `#[repr(C)]` and is the ABI type at the native boundary. Rust layout optimizations are not allowed to change it. Immediate values have no destructor and no reference count; only the `OBJECT` tag participates in reference counting.

### 2.2 Heap object header

Every heap object begins with:

```text
type: *const TypeObject   // exact type, not a vtable index
refcount: u32             // non-atomic under the execution lock; saturated, never wrapped
flags: u16                // GC-tracked, immortal, has-finalizer, hash-cached, ...
aux: u16                  // reserved, type-specific
```

followed by type-specific payload. Objects are aligned to at least 8 bytes. They never move. `id(obj)` is the object's address, unique for the object's lifetime; the numeric value is not otherwise stable or meaningful. Non-moving allocation is a deliberate choice: it keeps `id`, weak references, and native pointers valid without a moving-GC read barrier or a pinning protocol.

Reference counts saturate rather than wrap. Immortal objects (types, singletons, interned identifiers, module singletons) carry a flag and are never freed.

### 2.3 Exact-type dispatch

Built-in fast paths apply only when `type(value)` is the exact built-in. User subclasses may override `__add__`, `__eq__`, `__hash__`, `__bool__`, `__getitem__`, or any other special method; unboxing them without checking is a miscompilation. `bool` is handled explicitly because it is a distinct exact type that participates in integer operations.

Special methods are looked up on the type, not the instance, matching Python. Instance attributes named `__len__` do not make an object sized. Descriptor and metaclass behavior is part of the generic object protocol, not an optimization detail.

## 3. Object model

### 3.1 Types and classes

A `TypeObject` contains:

- name, qualified name, module;
- base tuple and C3 MRO;
- instance layout: dict offset, slot descriptors, weakref offset;
- method/attribute table with a version counter;
- numeric/sequence/mapping/iterator slots for fast protocol dispatch;
- flags (metaclass, abstract, final, immutable, GC-tracked, ...);
- the metaclass pointer.

Class creation, `__set_name__`, `__init_subclass__`, metaclass `__new__`/`__init__`, and MRO computation follow Python's documented order. The class version increments on any change that can affect attribute or slot lookup; compiled code guards on it.

### 3.2 Instances

Instances support three layouts:

1. **dict + weakref**, the general case;
2. **`__slots__`**, with descriptors for fixed offsets and an optional dict/weakref slot;
3. **native instance**, a runtime-defined object with explicit attribute getters/setters and optional GC traversal, used for built-ins and service objects.

Attribute access order follows Python: data descriptors on the type, instance dict, non-data descriptors/class attributes, `__getattr__`. `__getattribute__` overrides on the type wrap the whole process. Assignment follows data descriptors, then `__setattr__`, then instance dict/slots. The runtime must not add convenience fallbacks that change which hook runs.

### 3.3 Containers

- `list`: contiguous pointer array with capacity, length, and an iteration-version counter. Mutation during iteration raises `RuntimeError` where CPython does.
- `dict`: insertion-ordered hash table with compact entries; preserves order through deletion/reinsertion and resizing. Keys must follow Python equality/hash rules, including user classes and hash errors.
- `set`/`frozenset`: hash table; iteration order is unspecified but deterministic within a process for a fixed insertion sequence and seed. Do not promise CPython's exact order.
- `tuple`: immutable fixed array; may contain arbitrary values; exact-type checks for specialization.
- `str`: immutable Unicode sequence. The runtime may choose ASCII, UTF-8, or UTF-32 storage internally, but `len`, indexing, slicing, iteration, and comparison are by Unicode code point. No grapheme normalization is performed.
- `bytes`, `bytearray`, `memoryview`: byte-level semantics, including buffer protocol behavior where supported.

Reference-count operations are inserted at container boundaries. Containers are GC-tracked because they can form cycles.

## 4. Memory management

### 4.1 Reference counting

NYXO uses reference counting for Python-visible heap objects, with compiler-inserted acquire/release operations in MIR. The rules:

- A strong reference held in a live stack slot, object field, container, global, frame, or native root owns one count.
- Transferring ownership moves the count; it does not increment.
- Storing into a container increments the new value and decrements the old value.
- Returning a value transfers a new reference to the caller under the documented calling convention.
- Reference-count elision is permitted only under the escape/observation rules in [03 — Type system](03-type-system.md#6-escape-ownership-and-allocation).

The interpreter uses the same rules through helper operations. Debug builds maintain a shadow reference count and fail loudly on imbalance; release builds saturate.

### 4.2 Cycle collection

Reference counting cannot reclaim cycles. NYXO adds a tracing cycle collector:

1. It tracks container objects that can participate in cycles, not every object.
2. Collection starts from GC roots: thread stacks, interpreter frames, module globals, native roots, the finalizer queue, and registered extension roots.
3. It performs trial deletion on the candidate set, computing internal versus external references.
4. Unreachable objects are finalized and freed; reachable objects have their trial counts restored.
5. The collector is non-moving. It never compacts the heap.

Initial implementation is stop-the-world with a threshold; incremental/generational collection is a later performance project, not a semantic requirement. `gc.collect()`, `gc.enable()`, `gc.disable()`, `gc.get_count()`/`set_threshold()` work; `gc` statistics and generation internals are approximate and documented as L3.

### 4.3 Roots and stack maps

Precise collection requires knowing every live managed pointer. The interpreter's frame layout is known. JIT code emits stack maps at safepoints, and LLVM code uses statepoints or an equivalent explicit root protocol; a conservative stack scan is not acceptable because it would retain objects unpredictably and delay finalizers.

Safepoints are placed at calls, allocation points, backward branches, and loop back-edges. The compiler must be able to materialize a deoptimization state at each safepoint; the runtime must be able to walk all frames and native roots at each collection.

### 4.4 Allocation and OOM

- Small objects use per-thread size-class arenas protected by the execution lock; large objects use the system allocator.
- Allocation failure raises `MemoryError` at a safepoint; it never aborts the process. Internal allocations for diagnostics may fall back to a pre-reserved emergency buffer.
- Allocation limits (`--memory-limit`) are enforced by the runtime and produce a catchable error where possible. The OS may still kill the process; that is not a semantic guarantee.
- `tracemalloc`-style tracking is planned as a debugging facility, not a compatibility promise.

### 4.5 Finalization and weak references

`__del__` runs when the last reference is released for an acyclic object, or when the cycle collector determines an unreachable cycle. Timing and ordering in cycles are not guaranteed (D2/D3). Rules:

- Finalizers run with the execution lock held but may call Python code.
- An exception in a finalizer is reported to `sys.unraisablehook` and does not abort collection.
- Resurrection is supported once; the object is not freed and may be collected later.
- Weak references are cleared before the object's finalizer runs, matching Python's observable ordering.
- At interpreter shutdown, finalization is best-effort; daemon threads and cycles may be abandoned, as in CPython.

The collector must not free an object while a native callback or JIT register still holds it. All native entry points use explicit roots or handles.

## 5. Exceptions

### 5.1 Representation and propagation

An exception is an object with type, args, traceback, context, cause, and notes. The interpreter holds a per-thread current exception state. Operations that can raise return a status or set the pending exception; generated code checks the pending flag at the next safepoint and branches to the handler.

This is a CPython-style explicit exception state, not Rust `panic!` unwinding. Rust panics are reserved for internal bugs and are caught at the interpreter/FFI boundary, converted to an internal error, and reported as `NYX9000`. No Rust panic may unwind across the Python ABI.

### 5.2 Semantics

- `raise`, bare re-raise, `raise ... from ...`, implicit context chaining, and traceback attachment follow Python.
- `try`/`except`/`else`/`finally` and `except*` exception groups preserve execution order.
- `finally` runs on normal exit, exception, `return`, `break`, and `continue`; a new exception during unwinding replaces the old one with chaining.
- `SystemExit` and `KeyboardInterrupt` derive from `BaseException` and are not caught by `except Exception`.
- Generator `close()` raises `GeneratorExit`; yielding during close raises `RuntimeError`.
- Exceptions during interpreter shutdown and in finalizers go to the unraisable hook.

### 5.3 Tracebacks and performance

Tracebacks include Python frames, line numbers, source spans, and native frames where available. Hot paths should not allocate a traceback until an exception escapes a handler. The compiler may keep line tables compact and materialize frames lazily.

Known performance cost: every potentially throwing operation needs a check. The optimizer clusters checks, marks exception paths cold, and may use landing pads for calls with known exception behavior. Correctness outranks eliminating the check.

## 6. Frames and execution state

A frame contains:

- code/function reference, globals, builtins, locals, cell/free-variable arrays;
- instruction pointer or native return address;
- value stack or register spill area;
- exception state and current line;
- a materialization flag for optimized frames.

Optimized code keeps locals in registers or stack slots. A frame object is materialized on demand for tracebacks, `sys._getframe`, `inspect`, `sys.settrace`, generators, and debuggers. Materialization must produce Python-visible `f_locals` behavior consistent with PEP 667 (write-through where the scope is optimized), not a detached copy.

Enabling tracing deoptimizes the affected code to Tier 0. This is a performance decision, not a semantic one: `sys.settrace` must observe the events and line numbers Python promises. Disabling tracing allows re-optimization.

## 7. Calls and argument binding

Argument binding follows CPython 3.13 exactly:

- positional-only, positional-or-keyword, keyword-only, `*args`, `**kwargs`;
- duplicate/unknown/missing argument errors with the argument names;
- defaults evaluated once at definition time;
- bound method insertion of `self`;
- descriptor `__get__` binding;
- `__call__` on instances;
- vectorcall-style fast paths for exact built-ins and compiled functions;
- generator/coroutine functions are not executed by the call itself.

A compiled fast path may skip the generic binder only after checking the call shape. The fallback must produce the same errors and side effects.

## 8. Generators, coroutines, and async

Generators lower to heap-allocated frames with a state machine. `yield`, `yield from`, `send`, `throw`, and `close` preserve Python's delegation and exception semantics. Generator finalization is observable; `aclose` and async generators follow the same rules with awaitable cleanup.

Coroutines lower similarly, with suspension only at `await`. The runtime provides an event loop that implements the public `asyncio` subset: tasks, futures, cancellation, timeouts, `gather`, `TaskGroup`, async context managers/iterators, and `contextvars`. Private CPython loop internals are not compatibility targets.

Cancellation is cooperative at await points, as in Python. A blocked native call that does not release the execution lock cannot be cancelled promptly; the async checker warns about known blocking calls. The runtime MUST NOT pretend a cancelled coroutine stopped if it is still running.

## 9. Modules and imports

### 9.1 Import behavior

- `sys.modules` is authoritative for cached modules; import is idempotent per interpreter.
- The import lock serializes module initialization and supports circular imports with partially initialized modules, matching Python.
- Packages use `__init__.py`/`__init__.nyx`; namespace packages follow PEP 420.
- Relative imports use `__package__` and `__spec__`.
- The search path includes the script/project root, `NYXOPATH`, the project's package store, and built-in modules. `PYTHONPATH` is honored in the dynamic profile for `.py` adoption (documented D2); it is not scanned in native/profile builds unless explicitly enabled.
- `-m` execution sets `__name__ == "__main__"`, `sys.argv`, and package context as Python does.
- `.pth` files and `sitecustomize` are not executed. Global Python installations are not mutated or implicitly trusted.

### 9.2 Cache

The compiler caches parsed/compiled modules in `.nyx-cache/` keyed by source hash, compiler version, dialect, target, and flags. It does not read or write CPython `.pyc`. Cache entries are validated by content, not timestamps, and are safe to delete. A stale or corrupt cache falls back to source with a warning, never to wrong code.

### 9.3 Native modules

Built-in modules are Rust modules registered with a versioned ABI. A native module receives a context handle, not raw access to the thread-local state, and must use runtime APIs for allocation, reference counting, and exceptions. No C++ exception or Rust panic may cross the module boundary. Third-party native modules are a later, explicitly versioned facility.

## 10. Threads, async, and the execution lock

### 10.1 GIL-equivalent semantics

Python-visible code executes under one interpreter-widening lock (the execution lock). This preserves the assumptions that existing Python programs make about shared-memory mutation: two Python threads do not execute Python bytecode simultaneously. The implementation differs from CPython's GIL; the contract is the same.

- Blocking I/O releases the lock around the system call, as CPython does.
- `time.sleep`, file/socket operations, subprocess waits, and synchronization primitives release it where Python documents the behavior.
- The switch interval is configurable; scheduling order is not guaranteed (D3).
- Signals are delivered to the main thread at safepoints; a signal handler runs Python code on the main thread.
- Native extensions that call back into Python must reacquire the lock and establish roots.

### 10.2 True parallelism

NYXO does not remove the execution lock in v1.0. CPU-bound Python code is parallelized only through opt-in mechanisms:

1. **`@parallel`/`parallel.map`**: checked race-free functions executed on isolated worker processes, or on native threads when the code has been compiled to a thread-safe native form with no shared Python objects.
2. **Native numeric kernels**: the compiler may run pure native loops in parallel only when effects, aliasing, and result ordering are proven; the default is sequential.
3. **External processes**: the web server's multi-process mode and user-created subprocesses.

Parallel execution must not silently change Python object identity, exception ordering, or shared mutation. Worker-process results are copied back under a documented serialization contract; failures are aggregated into an exception group. See [06 — Built-in features](06-builtins.md#6-parallel).

### 10.3 Async integration

The event loop is native (Tokio-based) with a Python-visible `asyncio` compatibility layer. Async tasks run Python code under the execution lock; I/O completes on the native reactor and wakes tasks. This avoids two competing concurrency models while preserving Python's single-threaded async semantics. The loop's thread affinity and `asyncio.run` behavior follow the documented public API; private loop internals do not.

## 11. Capabilities and security

Memory safety is necessary but not sufficient. The runtime enforces effect capabilities:

| Capability | Covers |
|---|---|
| `fs.read` / `fs.write` | File and directory access, scoped by configured roots in sandbox mode |
| `net.bind` / `net.connect` | Listening and outbound sockets |
| `process.spawn` | Subprocess creation |
| `env.read` / `env.write` | Environment variables |
| `gpu.use` | Accelerator access |
| `ai.train` | Dataset access and training resources |
| `ffi.call` | Native library calls (future) |

Normal development mode grants common capabilities with warnings where appropriate; `--sandbox` starts from deny and requires explicit grants. Checks happen at the runtime boundary, not only in the compiler, because dynamic imports and reflection can reach APIs without a static call edge. Secrets are redacted from logs and error reports; environment reads can be marked sensitive.

## 12. Testing the runtime

The runtime is accepted only with:

1. **Reference-count balance tests** in debug builds and leak tests over long-running workloads.
2. **GC torture tests:** cycles, finalizers, weakrefs, resurrection, allocation failure injection, and collection during allocation.
3. **Exception-path tests:** every control-flow construct, exception groups, finalizers, and generator cleanup.
4. **Frame/tracing tests:** trace events, line numbers, `f_locals` writes, and debugger-style inspection.
5. **Thread tests:** lock release around blocking I/O, signal delivery, deadlock detection, and shutdown.
6. **Async tests:** cancellation at every await point, task groups, timeouts, and context propagation.
7. **Differential tests against CPython** for L1/L2 behavior.
8. **Sanitizer and Miri runs** on unsafe/native boundary code, plus stress campaigns on all platforms.
9. **Fuzzing:** malformed modules, cache files, and native boundary values.

## 13. Phase 2 and Phase 5 acceptance criteria

**Phase 2 (basic runtime):** value representation, exact int/float/bool arithmetic, strings, lists/dicts/tuples, functions and closures, conditionals, loops, basic exceptions, modules, and a Tier 0 interpreter. Differential tests for the Phase 2 language subset pass.

**Phase 5 (full runtime):** classes, descriptors, MRO, generators, async subset, exception groups, frames/tracing, GC/finalization, weakrefs, import system, threading, capabilities, and native module boundary. GC/finalizer/weakref suites pass; no known leaks in long-running tests; no P0 miscompilations; CPython differential suite for L1/L2 passes or has published waivers.

## 14. Known hard problems

| Problem | Current stance |
|---|---|
| Deterministic `__del__` timing in cycles | Approximate CPython; document; test common cases; do not promise order in cycles |
| Moving GC | Rejected for v1.0: breaks `id`, native pointers, weakrefs. Non-moving RC + cycle collector |
| Precise stack maps everywhere | Required; JIT statepoints/stack maps are a major Phase 4 deliverable |
| Frame materialization under optimization | Lazy and tested; tracing forces deopt |
| Async ecosystem interoperability | Public asyncio subset; package-by-package testing |
| Free-threaded execution | Not in v1.0; `@parallel` is the safe path |
| Native module ABI | Versioned, minimal, audited; third-party native modules later |

