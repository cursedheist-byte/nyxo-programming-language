# ADR-0021: Omniversal P10 - explicit OpenCL graph execution in `nyx_aig` (`GpuCompiledGraph`)

- **Status:** Accepted (implementation record). Extends ADR-0013 (AI graph
  optimisation and benchmark policy) and ADR-0014 (OpenCL GPU backend).
  Benchmark protocol 2.5 is unchanged. Does not claim general GPU coverage,
  GPU autograd/training, CUDA execution or performance wins.
- **Date:** 2026-12-28
- **Deciders:** NYXO native AI stack / Omniversal program
- **Related:** [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md),
  [ADR-0020](0020-nyx-data-columnar-engine.md).

## Context

Through P9 the native AI compiler graph (`nyx_aig`) was CPU-only: the graph
interpreter and `CompiledGraph` executed every node on the CPU, a CUDA device
request failed explicitly, and `nyx_tensor::gpu` (OpenCL 1.1) was a separate
explicit API with its own f32 kernels. ADR-0014 listed "not integrated into
`nyx_aig` yet" as a gap. The Omniversal milestone list includes GPU and AI
compiler integration, so P10 closes that gap without pretending the OpenCL
subset is a complete device backend.

## Decision

1. **New module `nyx_aig::gpu`** (`crates/nyx_aig/src/gpu.rs`), exported from
   `nyx_aig`:
   - `GpuExecutionStats { nodes_executed, inputs_uploaded,
     constants_uploaded, outputs_downloaded, values_released }`.
   - `GpuCompiledGraph::compile(&Graph)`: validates the graph, applies the
     GPU-safe optimisations (constant folding, algebraic simplification, CSE,
     dead-code elimination; **no elementwise fusion** because fused
     expressions have no OpenCL kernel), validates again, then checks every
     live node against the supported subset. Unsupported ops or op
     configurations fail at compile time with
     `AigError::UnsupportedOp("node <id> (<op>): ...")`; non-CPU device
     requests fail with `AigError::DeviceUnavailable`; there is no silent CPU
     fallback.
   - `GpuCompiledGraph::run(&GpuContext, &GpuStream, &[Tensor]) -> Vec<Tensor>`:
     uploads host f32 inputs (count/shape/dtype checked explicitly), uploads
     constants, executes each op on the device via `GpuTensor` kernels,
     releases intermediate device buffers after their last consumer and
     downloads host f32 outputs.
   - `GpuCompiledGraph::run_device(&GpuContext, &GpuStream, Vec<GpuTensor>) ->
     Vec<GpuTensor>`: device-resident inputs/outputs with no host transfers
     inside the call. The compiled graph is reusable across calls; `last_stats()`
     reports the most recent execution.
   - Convenience `run_graph_gpu(&Graph, &GpuContext, &GpuStream, &[Tensor])`
     and `check_gpu_supported(&Graph)`.
2. **Supported OpenCL subset** (float32 only, matching the existing
   `nyx_tensor::gpu` kernels):
   - `Input`/`Const` float32;
   - `Binary` add/sub/mul on equal shapes (no broadcasting);
   - `Unary` relu/sigmoid/tanh/silu/gelu (exact erf-based GELU, same as CPU);
   - `Scalar` add/sub/mul;
   - `MatMul` 2-D x 2-D;
   - `ReduceAll` sum/mean/max;
   - `Softmax`/`LogSoftmax` along the last axis;
   - `LayerNorm` with affine weight+bias and a 1-D `normalized_shape` equal to
     the last dimension.
   Everything else fails explicitly at compile time: div/pow/max/min binary,
   neg/abs/sqrt/exp/log unaries, scalar div/pow, broadcasting, non-last-axis
   softmax, axis reductions, reduce-all min, reshape/transpose/permute/flatten/
   broadcast_to/concat, rms_norm, embedding, clip, fused elementwise nodes,
   non-float32 dtypes and `GpuTensor`-only device requests.
3. **Language runtime bridge** (`crates/nyx_runtime/src/ai/graph.rs`):
   - `Graph.compile_gpu() -> GpuCompiledGraph` (compiles only; opens no
     device), `GpuCompiledGraph(graph)`, `GpuCompiledGraph.compile(graph)`,
     module helpers `graph.run_graph_gpu(graph, inputs)` and
     `graph.check_gpu_supported(graph)`.
   - `GpuCompiledGraph`: `open()`, `is_open()`, `run(inputs)` (opens the
     default OpenCL context lazily, runs on its stream, returns CPU tensors),
     `last_stats()`, `inputs()`, `report()`, `stats()`, `graph()` / `to_json()`.
   - `Graph.run_gpu(inputs)` compiles and runs in one call.
   - Unsupported ops surface as `NotImplementedError`; device/context/runtime
     problems surface as `RuntimeError`; input mismatches as `ValueError`.
4. **Tests**:
   - `crates/nyx_aig/tests/gpu_graph_test.rs` (8 tests): real-GPU execution
     vs CPU on matmul+elementwise+softmax+reduce, LayerNorm+GELU+SiLU+sigmoid+
     tanh chain, log-softmax/scalar/reduce-mean/max, device-resident
     inputs/outputs, input count/shape/dtype errors and recovery, explicit
     compile-time rejection of unsupported ops/dtypes/fusion/CUDA requests and
     no-fusion compile check. GPU execution tests use `open_or_skip` (explicit
     skip reason when no OpenCL GPU is present).
   - `crates/nyx_runtime/tests/gpu_graph_runtime.rs` (1 test): language-level
     `nyx_ai.graph` GPU run vs CPU, reuse, helper/constructor/static paths,
     LayerNorm chain, bad-input recovery and explicit unsupported error; skips
     with the probe/open reason if no usable OpenCL GPU is present.
   - `crates/nyx_runtime/tests/ai_cases/10_gpu_graph.nyx` + `.expected`:
     deterministic compile-time/error checks that never open a device (pass on
     any host); `examples/ai/07_compiled_graph.nyx` section 7 demonstrates the
     subset and runs on the device when `gpu_available()` is true.

## Consequences

- `nyx_aig` now has an explicit real-GPU execution path (OpenCL 1.1 on the
  reference host's GeForce GT 730) reachable from Rust and from NYXO source.
- CPU `CompiledGraph`/`run_graph` remain the default and keep elementwise
  fusion; the GPU path deliberately skips fusion so the two paths can round
  differently within f32 tolerances (tests use explicit tolerances).
- No new dependencies, no protocol/benchmark changes in P10: no GPU
  performance claim is made for graph execution here. Existing GPU benchmark
  rows (protocol 2.5, 12 rows) remain kernel-level measurements.
- Limitations disclosed: f32 only; subset only; no GPU autograd/training, no
  quantized GPU kernels, no CUDA, no GPU memory planner beyond last-use
  release, host transfers count in `run()`. On the GT 730, kernel-level GEMM
  and attention were already slower than NYXO CPU (ADR-0014), so GPU graph
  execution is not claimed to be faster than CPU.

## Alternatives considered

- Adding implicit CPU fallback for unsupported nodes: rejected (would make
  "GPU" results dishonest and hide unsupported operations).
- Running `fuse_elementwise` and then lowering fused expressions to OpenCL:
  rejected for P10 (needs a new fused-expression OpenCL kernel; documented
  compile-time error instead).
- Mapping every `nyx_tensor` op to OpenCL first: rejected as much larger scope;
  the subset matches kernels that already exist and are verified in
  `nyx_tensor::gpu`.
- Adding GPU graph rows to the benchmark protocol immediately: deferred;
  protocol 2.5 stays comparable with P9 and no unmeasured speed claim is made.

## Revisit criteria

- Add fused-expression OpenCL kernels or more ops (div, reduce axes, reshape,
  rms_norm, embedding) only with parity tests against CPU and explicit
  supported-op documentation.
- Revisit GPU graph benchmarks when a fair external GPU baseline or a faster
  GPU is available; measure device-event and host-e2e time separately and
  verify outputs against CPU.

## References

- `crates/nyx_aig/src/gpu.rs`, `crates/nyx_aig/src/lib.rs`,
  `crates/nyx_aig/tests/gpu_graph_test.rs`.
- `crates/nyx_runtime/src/ai/graph.rs`, `crates/nyx_runtime/src/ai/mod.rs`,
  `crates/nyx_runtime/tests/gpu_graph_runtime.rs`,
  `crates/nyx_runtime/tests/ai_cases/10_gpu_graph.nyx`.
- `crates/nyx_tensor/src/gpu/mod.rs` (kernels and `GpuTensor` API),
  `docs/adr/0014-nyxo-gpu-backend.md`, `docs/ai/ARCHITECTURE.md`,
  `docs/ai/STATUS.md`, `docs/ai/README.md`.
