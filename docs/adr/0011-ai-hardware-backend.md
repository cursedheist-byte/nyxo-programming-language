# ADR-0011: AI hardware backend strategy (CPU-first, explicit CUDA boundary)

- **Status:** Accepted (with implementation notes; CUDA backend is not compiled or tested on the reference host).
- **Date:** 2026-12-27
- **Deciders:** NYXO AI program
- **Related:** [ADR-0006](0006-ai-engine-python-sidecar.md) (historical sidecar design, superseded for the native AI stack), [ADR-0010](0010-native-compiler-backend.md) (native compiler, unchanged).

## Context

NYXO's AI layer must execute tensor workloads with predictable numerical
behaviour, no silent device substitution, and a build that works in the
offline, dependency-constrained workspace. Before choosing a backend design the
team audited the reference host and toolchains:

| Probe | Result on reference host (2026-12-27) |
|---|---|
| CPU | Intel Core i7-3770 (Ivy Bridge), 4 physical cores / 8 logical CPUs, 3.40 GHz |
| CPU features | SSE2, SSE4.1, SSE4.2, AVX1; **no AVX2, FMA, or BMI2** |
| Discrete GPU | NVIDIA GeForce GT 730 (legacy Kepler-class card, compute capability ≈ 3.5) |
| CUDA toolchain | `nvcc`, `nvidia-smi`, CUDA runtime/driver import library, NVRTC: **not present on PATH** |
| Other GPU APIs | `cl`/OpenCL ICD and `vulkaninfo`: not present on PATH |
| Rust | rustc/cargo 1.101.0, `x86_64-pc-windows-gnu` target |
| Offline Cargo registry | only `num-bigint`, `num-integer`, `num-traits`, `autocfg` plus the workspace crates |
| Reference numerics | Python 3.14.7 + NumPy 2.5.2 (OpenBLAS 0.3.34); no PyTorch, ONNX Runtime, Safetensors, GGUF, SciPy or JAX installed |

The host therefore cannot compile, link, or execute CUDA kernels, and the
offline registry cannot supply GPU runtime crates, BLAS bindings, or framework
crunching dependencies. Any claim of GPU execution on this host would be false.

## Decision

1. **CPU is the only compiled and tested backend in this release.**
   `crates/nyx_tensor` owns storage and kernels; `Device::Cpu` is the sole
   usable device. All tensors, autograd graphs, modules, training loops and
   agent/RAG workloads run on the CPU backend.

2. **Runtime feature detection with scalar fallback.**
   `nyx_tensor::cpu::detect_cpu()` queries `is_x86_feature_detected!` at run
   time. Kernels are dispatched to AVX1 paths only when the CPU reports AVX
   (and only for shapes where the vector loop is profitable); SSE2/scalar code
   is always available as the reference fallback. FMA contraction is not
   enabled: the AVX1 dot kernel uses separate `vmulps`/`vaddps` so it produces
   the same IEEE-754 rounding as the scalar loop on hosts without FMA. No
   `-C target-cpu=native` assumption is baked into the build.

3. **Aligned, pooled, copy-on-write storage.**
   Owned buffers are 64-byte aligned (`AlignedVec`) to support unaligned and
   aligned vector loads, zero-initialised, and released on drop. Per-thread
   scratch buffers are pooled for matrix transpose tiles. Tensor views
   (`transpose`, `permute`, `slice`, `narrow`, `select`, `unsqueeze`,
   `broadcast_to`) share `Arc<Storage>`; mutation goes through
   `Arc::make_mut` so views never alias mutable state.

4. **CUDA is an explicit, feature-gated boundary, not a silent fallback.**
   `Device::parse("cuda")` and `Tensor::to_device(Device::Cuda(_))` consult
   `probe_cuda()`; in this build the probe returns `available: false` with
   the reason `"CUDA backend is not compiled into this build (no CUDA runtime
   linked)"`, and every CUDA request fails with
   `TensorError::UnsupportedDevice`. CPU execution is never reported as GPU
   execution. `CpuInfo` / `probe_cuda()` are exposed to NYXO programs and the
   CLI so device status is inspectable.

5. **Future CUDA backend (design only, not implemented).** A `cuda` Cargo
   feature (off by default, requires CUDA Toolkit ≥ 12 and a supported GPU)
   would: (a) dynamically load the NVIDIA driver API rather than hard-linking
   it, so CPU-only builds remain portable; (b) compile PTX from a small kernel
   set (elementwise, tiled GEMM, softmax/layernorm) via NVRTC or ship
   precompiled PTX; (c) upload/download through a pinned staging allocator with
   RAII cleanup and surfaced CUDA errors; (d) select CPU or CUDA only through
   explicit device placement and reject mixed-device operations unless an
   explicit copy is requested. This is deliberately out of scope for the
   current release and must not be described as available until built and
   measured on real hardware.

6. **Third-party AI infrastructure stays behind interfaces.**
   Because no external tensor/ML/format library is available offline, tensor
   ops, autograd, layers, optimisers, tokenizers and model-format readers are
   implemented natively in the `nyx_tensor`, `nyx_autograd`, `nyx_nn` and
   `nyx_agents` crates. Formats (Safetensors, minimal GGUF, ONNX subset) are
   implemented as validated readers/writers in `nyx_nn::formats`; the status
   of each is reported honestly in the ecosystem report. NumPy on the host is
   used only as an external correctness and benchmark reference.

## Consequences

- Positive: builds offline; deterministic CPU execution; reproducible
  benchmarks with documented hardware; no silent CPU-as-GPU lies; AVX1 vector
  kernels safely compiled for the reference Ivy Bridge host.
- Negative: no GPU acceleration is available in this release; large matmuls
  are bounded by 4-core AVX1 code and a simple tiled kernel rather than a
  vendor BLAS. CUDA support requires new code, CI hardware and separate
  verification before it can be advertised.
- Mitigation: the `Device` API, probe output and error messages make adding a
  CUDA backend additive; benchmarks and reports state the host, thread count
  and CPU features alongside every number.
