# ADR-0003: Use tiered execution instead of one compiler

- **Status:** Accepted for Phase 0 planning. Backend choice and tier numbering for the 0.1.0 implementation are superseded by [ADR-0009](0009-tiered-execution-implementation.md); the decision below is kept unchanged as the original planning record.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

Python programs have conflicting performance needs. A one-line script must start immediately; a server must sustain throughput for hours; a numeric kernel must approach C++; and a debugger must see accurate frames. A single execution strategy cannot satisfy all four.

Options included an interpreter only, an LLVM-only JIT, a tracing JIT, and ahead-of-time compilation to C or C++. Each has a failure mode: slow startup, unpredictable warmup, huge compile latencies, or a second semantics.

## Decision

Use four execution paths over one semantic pipeline:

1. **Tier 0:** a register-based bytecode interpreter for startup, cold code, tracing, and fallback.
2. **Tier 1:** a Cranelift baseline JIT for hot functions, compiled quickly with generic runtime helpers and cheap guards.
3. **Tier 2:** an LLVM optimizing JIT with profile feedback, inlining, unboxing, escape analysis, and OSR.
4. **AOT:** LLVM compilation of statically reachable modules into a self-contained executable, with the Tier 0 interpreter embedded for dynamic imports unless `--aot=strict`.

All tiers consume the same HIR → TIR → MIR pipeline. Specialization is guarded; every optimized frame has a deoptimization state at every safepoint. Tiering is function-level initially; OSR is Phase 4.

## Consequences

**Positive**

- Fast startup with an incremental path to peak performance.
- Dynamic Python remains correct through the generic path.
- AOT covers deployment without requiring a compiler at runtime.
- Debugging and tracing can fall back to Tier 0 deterministically.

**Negative**

- Three code generators (interpreter, Cranelift, LLVM) multiply testing and maintenance.
- Deoptimization, stack maps, and invalidation are hard and must be correct.
- Tiering policy affects benchmark results and user experience; it needs measurement, not guesswork.

**Neutral**

- Compilation thresholds are implementation details and may change; reports record them.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Interpreter only | Fails the native-performance goal |
| LLVM-only JIT | Startup and compile latency are unacceptable for scripts; LLVM is a heavy dependency for every run |
| Tracing JIT only | Warmup and trace explosion are hard to predict; debugging and fallback are complicated |
| Transpile to C/C++ | Slow builds, ABI/toolchain complexity, and semantics drift through a second language |
| Cranelift only | Fast compilation, but weaker peak optimization than LLVM for numeric kernels |

## Revisit criteria

Revisit the number of tiers if measurements show Tier 1 is not worth its maintenance cost, or if LLVM compile latency cannot meet the startup budget. Do not remove the generic fallback: it is a correctness requirement, not an optimization.

## References

- [05 — Compiler pipeline](../spec/05-compiler-pipeline.md)
- [09 — Performance and benchmarks](../spec/09-performance-and-benchmarks.md)
