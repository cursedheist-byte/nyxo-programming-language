# ADR-0006: AI engine uses a pinned Python/PyTorch sidecar

- **Status:** Accepted for Phase 0 planning; revisit after Phase 8 measurements.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

The AI workflow needs dataset parsing, tokenization, transformer training, GPU acceleration, checkpointing, and evaluation. The mature ecosystem for these tasks is Python/PyTorch. Reimplementing it in Rust would delay the language, likely underperform, and duplicate years of work.

At the same time, NYXO must not become a CPython wrapper or expose PyTorch as the language runtime. Crashes, GPU driver faults, and dependency conflicts must not take down the user's program.

## Decision

Run training in a **separate, supervised Python sidecar** with a pinned environment:

- Rust supervisor and stable NYXO API (`Dataset`, `AI.create`, `train`);
- Python 3.12.x sidecar with pinned PyTorch, tokenizers, Arrow, and tabular libraries;
- local-only IPC (Unix socket/named pipe), versioned JSON control messages, Arrow/safetensors payloads, no pickle;
- per-user managed environment with hashes and offline bundle support;
- process isolation for crashes and memory pressure;
- no user-facing import of torch; no Python interpreter embedded in the NYXO runtime;
- explicit consent for downloads, pretrained weights, and licenses.

## Consequences

**Positive**

- Access to a mature, optimized training ecosystem and GPU support.
- Crash and dependency isolation from the language runtime.
- Reproducible environments via a lockfile, independent of the user's system Python.
- The NYXO API can evolve without exposing library internals.

**Negative**

- Two runtimes to install and diagnose; first-use provisioning is heavy.
- IPC and process startup add overhead, especially for small tabular runs.
- GPU driver/CUDA compatibility is fragmented across platforms.
- Sidecar security and dataset parsing require separate hardening.
- The project inherits PyTorch's license and dependency obligations.

**Neutral**

- The sidecar Python version need not match the language's CPython 3.13 compatibility anchor.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Embed libtorch in Rust | Large binaries, C++ ABI, slower access to Python tooling, harder packaging |
| ONNX Runtime only | Strong inference, weak training/checkpoint ecosystem |
| Pure Rust ML | Immature for transformers/GPU; delays the product |
| Remote training API | Violates local-first/privacy; adds a service dependency |
| Embed CPython in-process | Crash/GIL/dependency coupling; undermines the runtime contract |

## Revisit criteria

If sidecar overhead exceeds 10% of step time for representative workloads, add a native fast path for tabular models behind the same API. If packaging or GPU support becomes unmaintainable, evaluate libtorch or a different backend with measured evidence.

## References

- [07 — AI engine](../spec/07-ai-engine.md)
- [ADR-0007](0007-concurrency-single-threaded-semantics.md)
