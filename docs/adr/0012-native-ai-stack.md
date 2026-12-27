# ADR-0012: Native AI stack (workspace crates, `nyx_ai` runtime bridge)

- **Status:** Accepted (implementation record; amends the "AI backend" row for the current release; the historical Python sidecar decision in ADR-0006 is superseded for the native AI stack and no PyTorch sidecar is launched). §4's "native AOT does not include `nyx_ai`" boundary is superseded by [ADR-0015](0015-aot-tensor-compiler.md).
- **Date:** 2026-12-27
- **Deciders:** NYXO AI program
- **Related:** [ADR-0006](0006-ai-engine-python-sidecar.md) (historical sidecar design), [ADR-0008](0008-upstream-reuse-and-licensing.md) (licensing; unchanged), [ADR-0011](0011-ai-hardware-backend.md) (CPU-first hardware strategy), [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md) (graph optimisation boundary and benchmark policy), [ADR-0015](0015-aot-tensor-compiler.md) (AOT `nyx_ai` subset; supersedes §4).

## Context

The Phase 0 specification described an AI engine as a Rust supervisor launching
a pinned Python/PyTorch sidecar (ADR-0006). The build environment for this
release is offline and its Cargo registry contains only `num-bigint`,
`num-integer`, `num-traits` and `autocfg`; Python has NumPy 2.5.2 but no
PyTorch, ONNX Runtime, tokenizer or format packages. A sidecar could therefore
not be built, tested or shipped here, and the brief requires real, working
tensor/autograd/NN/transformer/agent/RAG functionality that is exercisable from
NYXO source.

The existing workspace already has a stable tree-walking interpreter and
bytecode VM with a dynamic object model (`Value`, `Instance`, `Class`), a
typed-SSA native AOT compiler for a static subset, and a 0.1.0 performance
baseline that must not regress. A new AI capability has to be additive: it must
not alter ordinary program semantics, must not slow down or break the AOT
benchmark subset, and must not add dependencies that cannot be built offline.

## Decision

1. **Implement the AI stack as pure-Rust workspace crates with no new external
   dependencies.**
   - `nyx_tensor`: storage, dtypes, devices, views/broadcasting, CPU kernels
     and NN primitives (ADR-0011 records the hardware strategy).
   - `nyx_autograd`: reverse-mode automatic differentiation.
   - `nyx_json`: dependency-free JSON shared by formats, agents and benchmarks.
   - `nyx_nn`: layers, optimisers, losses, schedules, tokenizers, datasets,
     trainer, generation, transformer blocks, `CausalLM`, and validated format
     readers/writers.
   - `nyx_agents`: provider-independent agents, tools/policies/workflows, RAG,
     vector search.
   - `nyx_aig`: tensor graph IR, optimiser, planner, executor.
   These crates are ordinary workspace members; they do not depend on the
   interpreter, so they are usable from Rust and are linked directly by the
   benchmark harness.

2. **Expose the stack to NYXO source as the `nyx_ai` package through a native
   object bridge in `crates/nyx_runtime/src/ai/`.** Exported classes carry a
   native constructor marker, and their instances hold a Rust payload in
   `Instance::native`. Attribute access, method calls, operators and
   formatting are routed to the bridge only when that payload is present;
   ordinary classes and objects never enter the AI code path. Crate errors are
   mapped to normal NYXO exceptions. The package is import-only and has no
   effect on programs that do not import it.

3. **Keep third-party infrastructure behind interfaces.** The `Embedder`,
   `Provider`, `HttpTransport` and `Tool` traits are the extension points for
   learned embeddings, hosted models, TLS transports and user tools. Built-in
   implementations are dependency-free. Model formats are implemented as
   validated subsets with explicit rejection of unsupported features rather
   than pretending whole-format support.

4. **Native AOT does not include `nyx_ai`.** `nyxo build --aot` targets the
   documented static subset; `import nyx_ai` is rejected there. AI programs run
   on the tiered interpreter/VM. This is recorded as a limitation, not hidden.

5. **Documentation and status are part of the feature.** Every crate has
   integration tests, the runtime has byte-exact `.nyx` AI cases, `examples/ai/`
   holds executable examples, and `docs/ai/STATUS.md` marks each component as
   implemented, partial, untested or unavailable. `docs/spec/07-ai-engine.md`
   remains the Phase 0 design record where it conflicts with this ADR and the
   `docs/ai/` documents; ADR-0011 and this ADR govern the shipped code.

## Consequences

- Positive: the AI stack builds offline, has deterministic CPU behaviour, is
  testable without network or external packages, adds no supply-chain surface,
  and is directly benchmarkable from Rust without interpreter noise. NYXO
  programs get first-class `Tensor`/`Var`/`nn`/`agents` objects with normal
  exception semantics.
- Negative: the tensor engine cannot match OpenBLAS on the reference host
  (measured 0/12 wins; see `benchmarks/ai/RESULTS.md`) and there is no GPU
  path. A sidecar would have given access to PyTorch's operator coverage and
  GPU kernels but would not run in this environment at all. Training is f32
  only, formats are subsets, and the bridge adds interpreter-specific code that
  must be maintained alongside each crate's API.
- Revisit criteria: (a) a supported offline/hosted toolchain with CUDA and
  PyTorch becomes available — revisit ADR-0006/ADR-0011 and consider optional
  interop rather than replacing the native engine; (b) kernel performance
  parity with an established CPU backend becomes a release gate — the
  dependency-free constraint must then be re-examined (e.g. vendored BLAS or a
  license-cleared dependency); (c) AOT grows module support — `nyx_ai` would
  need a static lowering path or an explicit foreign-object ABI, which is a
  new ADR.

## Alternatives considered

- **Python/PyTorch sidecar (ADR-0006):** impossible to build or test in the
  offline registry; rejected for this release, kept as a future interop
  option.
- **FFI to an external tensor library:** no library is installed, licensing is
  unresolved (ADR-0008), and Windows/Linux packaging would need vendoring;
  rejected.
- **Interpreter-only implementation in `nyx_runtime`:** simpler bridge, but
  not usable from Rust tests or the benchmark harness and would couple AI state
  to interpreter internals; rejected in favour of workspace crates plus a thin
  bridge.

## References

- `docs/ai/ARCHITECTURE.md`, `docs/ai/STATUS.md`, `docs/ai/INTEROP.md`
- ADR-0011, ADR-0013
- `crates/nyx_tensor`, `crates/nyx_autograd`, `crates/nyx_nn`,
  `crates/nyx_agents`, `crates/nyx_aig`, `crates/nyx_runtime/src/ai/`
