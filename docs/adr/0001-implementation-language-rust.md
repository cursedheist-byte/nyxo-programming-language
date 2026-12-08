# ADR-0001: Implement NYXO in Rust

- **Status:** Accepted for Phase 0 planning; final owner sign-off pending.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

NYXO needs a compiler, a runtime with precise object lifetimes, a JIT/AOT backend, a web server, native database access, and platform integration on Windows, Linux, and macOS. The implementation language determines memory-safety risk, the ease of integrating LLVM/Cranelift, build reproducibility, and the pool of contributors.

The runtime manages untrusted input and executes user programs. A single memory-safety bug in the object model or native boundary can become a remote-code-execution vulnerability in a web application. The language also needs low-level control for tagged values, reference counts, stack maps, and FFI.

## Decision

Implement the compiler, runtime, standard library, CLI, services, and AI supervisor in **Rust**, pinned to a stable toolchain and the 2024 edition once Phase 1 begins.

- `unsafe` is confined to audited runtime, codegen, and FFI modules. Safe Rust is the default.
- Compiler data structures use arena/index-based IRs rather than recursive ownership graphs.
- C ABI boundaries use `#[repr(C)]` types, explicit handles, and no unwinding across the boundary.
- LLVM is accessed through a pinned, version-checked wrapper; Cranelift is pinned for the baseline JIT.
- Dependencies require license/security review; the compiler does not depend on CPython.

## Consequences

**Positive**

- Memory safety for the compiler and most runtime code, with a clear audit boundary.
- Strong tooling: Cargo, rustfmt, Clippy, Miri, sanitizers, reproducible lockfiles.
- Mature crates for HTTP, TLS, SQLite, serialization, and process management.
- Good Windows/Linux/macOS support and a growing systems/compiler community.
- LLVM and Cranelift both have first-class Rust bindings.

**Negative**

- Longer compile times than C++ for large crates; mitigated by incremental builds and crate splitting.
- The borrow checker pushes compiler authors toward arena/index designs, which is good for IRs but adds upfront design work.
- LLVM binding churn and prebuilt SDK packaging are operational burdens.
- A smaller pool of compiler engineers than C++.

**Neutral**

- Rust does not solve JIT correctness, GC precision, or Python semantics; those remain design obligations.
- Runtime performance depends on generated code and object layout, not on the implementation language alone.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| C++ | Mature compiler ecosystem, but memory-safety risk in a runtime handling untrusted input, weaker dependency/tooling story, and slow, fragmented builds |
| Zig | Promising low-level control, but an immature ecosystem for HTTP/TLS/LLVM integration and a smaller hiring pool at this stage |
| Go | Excellent tooling, but a GC and runtime that complicate precise Python object lifetimes and native interop; no LLVM-native story |
| C#/.NET | Strong tooling and GC, but a large managed runtime, harder AOT/LLVM integration, and platform packaging constraints |
| OCaml | Strong compiler tooling, but weak native ecosystem and FFI ergonomics for this scope |

## Revisit criteria

Revisit only if a measured blocker appears: LLVM binding maintenance becomes untenable, or a required platform cannot be supported with acceptable safety. A language rewrite is a last resort, not a style preference.

## References

- [05 — Compiler pipeline](../spec/05-compiler-pipeline.md)
- [04 — Runtime and memory model](../spec/04-runtime-and-memory.md)
- [ADR-0008](0008-upstream-reuse-and-licensing.md)
