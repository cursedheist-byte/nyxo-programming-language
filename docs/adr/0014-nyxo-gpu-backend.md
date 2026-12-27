# ADR-0014: Real GPU backend via a dynamically loaded OpenCL runtime

- **Status:** Accepted (implementation record; implemented and verified on the
  reference host's NVIDIA GPU with OpenCL 1.1). Amends the hardware findings of
  ADR-0011; the CUDA decision of ADR-0011 (no CUDA kernels compiled, explicit
  failure) is unchanged.
- **Date:** 2026-12-27
- **Deciders:** NYXO tensor runtime and AI programs
- **Related:** [ADR-0011](0011-ai-hardware-backend.md), [ADR-0012](0012-native-ai-stack.md), [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md).

## Context

ADR-0011 recorded "CPU-first, explicit CUDA boundary" after concluding that
the reference host (Windows x86_64, NVIDIA GeForce GT 730, 8 logical CPUs,
offline) had no usable GPU compute path: CUDA Toolkit/NVRTC were absent, and
`cl`/OpenCL and Vulkan were assumed absent. Mission 2 requires **real GPU
acceleration** with discovery, selection, memory management, H2D/D2H transfers,
kernels, synchronisation, streams, errors and cleanup, while never claiming GPU
execution without real device execution and always keeping an explicit CPU
fallback.

A fresh hardware/toolchain investigation corrected the ADR-0011 findings:

| Probe | Result on the reference host |
|---|---|
| CPU | Intel Core i7-3770, 8 logical CPUs, SSE2/SSE4.1/SSE4.2/AVX (no AVX2, no FMA) |
| CUDA driver API (`C:\Windows\System32\nvcuda.dll`, loaded with `LoadLibraryA`) | **loaded**: driver version 9010 (CUDA 9.1); 1 device: `GeForce GT 730`, 4096 MiB, **compute capability 2.1 (Fermi)** — ADR-0011's "Kepler-class, cc 3.5" was wrong |
| CUDA toolchain (`nvcc`, `nvidia-smi`, NVRTC, `cuda.h`/import lib) | **not present** on PATH or in standard locations |
| Vulkan | `CreateInstance` fails (no usable loader/ICD); no `glslc`/`glslangValidator` shader compiler |
| DirectML / D3D12 DLLs | present, but no HLSL compiler (`dxc`/`fxc` absent) and no offline COM/Windows crates for a zero-dependency build |
| OpenCL runtime | **present and functional via the NVIDIA driver**: platform 0 `Intel(R) OpenCL` (OpenCL 1.2: 0 GPU, 1 CPU device i7-3770) and platform 1 `NVIDIA CUDA` (OpenCL 1.2 CUDA 9.1.84: **1 GPU**, 0 CPU) |
| OpenCL GPU device | `GeForce GT 730`, vendor NVIDIA, driver `391.35`, device version `OpenCL 1.1 CUDA`, **OpenCL C 1.1**, 2 compute units, 1400 MHz, max work-group 1024, max work-item sizes [1024, 1024, 64], 64-bit addresses, 4,294,967,296 B global memory, 1,073,741,824 B max allocation, 49,152 B local memory |
| OpenCL program build | `clBuildProgram` of the full kernel source succeeds at runtime (debug build of the first probe: ~6 ms; release harness: 4-35 ms under host load) |
| Offline Cargo registry | only `num-bigint`, `num-integer`, `num-traits`, `autocfg`; no `opencl3`, `ocl`, `cust`, `ash`, `vulkano`, `wgpu` or Windows COM crates |

Two conclusions followed. First, "no compiler on the host" does not prevent GPU
execution: the OpenCL driver ships an online compiler that compiles OpenCL C
at runtime, so **OpenCL 1.1 is the only real, verifiable GPU compute path on
this host**. Second, any GPU claim must be backed by device execution and an
output check, because both a CPU OpenCL device (Intel) and a driver-reported
but kernel-less CUDA device exist and could be mistaken for GPU execution.

## Decision

### 1. Backend: OpenCL 1.1, dynamically loaded, zero link-time dependencies

- GPU execution lives in a new module `nyx_tensor::gpu` implemented with zero
  external crates. The OpenCL runtime (`OpenCL.dll` on Windows,
  `libOpenCL.so` on Linux) is opened lazily with `LoadLibraryA`/`dlopen`; a
  CPU-only machine never loads it. Entry points are resolved dynamically
  (`clGetPlatformIDs`, `clGetDeviceIDs`, `clGetDeviceInfo`,
  `clCreateContext`, `clCreateCommandQueue`, `clCreateProgramWithSource`,
  `clBuildProgram`, `clCreateKernel`, `clSetKernelArg`, `clEnqueueNDRangeKernel`,
  `clEnqueueWriteBuffer`, `clEnqueueReadBuffer`, `clEnqueueBarrier`,
  `clWaitForEvents`, `clGetEventInfo`, `clGetEventProfilingInfo`,
  `clFinish`, `clFlush`, `clRelease*`, `clCreateBuffer`).
- The kernel source is OpenCL C 1.1, compiled on the selected device with
  `clBuildProgram` at context open (no build options, IEEE-compliant defaults,
  no relaxed math). Build time is measured (`GpuContext::program_build_ms`) and
  reported separately from kernel time. This avoids needing `nvcc`, NVRTC or a
  SPIR-V shader compiler while producing real device machine code.

### 2. Explicit device boundary; `Tensor`/`Device` stay CPU-only

- `Device::Cuda`/`probe_cuda()` remain the explicit CUDA boundary from
  ADR-0011: `probe_cuda()` now reports the real driver/device information
  (`driver_loaded`, `driver_version`, per-device `compute_capability`) but
  `available: false` with the reason that no CUDA kernels are compiled, so
  `Device::parse("cuda")`, `to_device(Cuda)` and CUDA graph requests still fail
  explicitly. No CUDA performance claim is made.
- `Tensor` and `Device` do **not** gain a GPU variant. GPU tensors are the
  separate `GpuTensor` type bound to a `GpuContext` and contiguous f32 device
  buffers. A CPU `Tensor` operation is always a CPU operation; passing a
  `GpuTensor` is explicit. This prevents accidental silent CPU fallback and
  keeps the CPU tensor engine and autograd unchanged.
- **Discovery is GPU-only.** `probe_opencl()` enumerates all platforms and
  devices but accepts only devices with `CL_DEVICE_TYPE_GPU`,
  `CL_DEVICE_AVAILABLE` and `CL_DEVICE_COMPILER_AVAILABLE`. CPU OpenCL devices
  are recorded in `excluded_cpu_devices` and never selected (the Intel i7
  CPU OpenCL device is explicitly excluded on the reference host). The probe is
  cached process-wide; setting `NYXO_DISABLE_GPU=1` forces an explicit
  `Unavailable` result.
- `GpuContext::open_default()`/`open(index)` return a typed `GpuError`
  (`Unavailable`, `OpenCl { api, code }`, `Build { log }`, `InvalidArgument`,
  `Shape`, `UnsupportedDType`) instead of falling back to the CPU. OpenCL
  failure codes are surfaced with the API name; `From<GpuError> for
  TensorError` maps them into the existing error type.
- **CPU fallback is the caller's explicit choice.** `nyx_ai` exposes
  `gpu_available()`, `gpu_info()`, `gpu_self_test()` (with explicit
  `executed_on_gpu`, `passed`, `error` fields) and an extended `device_info()`
  (`gpu_backend: "opencl"`, `opencl_gpu_available`, `opencl_gpu_reason`,
  `opencl_gpu_devices`, `tensor_placement: "cpu"`). Callers that want GPU work
  use `GpuContext`/`GpuTensor`; callers that want CPU work use `Tensor`. A
  failed GPU open or op never silently runs on the CPU and reports GPU.

### 3. API, memory, streams, events and cleanup

- `GpuContext`: owns the OpenCL context, the compiled program, a kernel cache
  (mutex-guarded name → kernel map), a size-keyed buffer pool and a
  profiling-enabled default stream. `Drop` releases kernels, program, pooled
  buffers and the context. A per-context launch lock serialises
  set-argument-plus-enqueue because OpenCL 1.1 kernels are not re-entrant
  across threads without external synchronisation.
- `GpuStream`: an in-order `clCreateCommandQueue` queue. The default stream is
  created with `CL_QUEUE_PROFILING_ENABLE`; `create_stream(false)` creates a
  non-profiling queue and profiling requests on it return the OpenCL error
  (`CL_PROFILING_INFO_NOT_AVAILABLE`, -7). Every enqueued op records an event,
  exposed via `GpuStream::last_event()`.
- `GpuEvent`: `wait()`, `status()` (`Queued`/`Submitted`/`Running`/`Complete`)
  and `profiling()` returning `EventProfiling { queued_ns, submit_ns,
  start_ns, end_ns }` with `duration_ms()`, `queue_wait_ns()`,
  `host_submit_ns()`. Event-based timing is the source of all GPU kernel and
  transfer numbers in benchmarks.
- `GpuBuffer`: raw f32 device buffer with blocking `write_f32`/`read_f32`
  (event recorded) and RAII release back to the context's pool (caps: 64
  pooled buffers, 256 MB total; counters `allocs`/`reuses`/`releases` in
  `GpuMemoryStats`). Buffers are allocated per-context on demand and reused
  only for an exact size match; ops that need zeroed memory launch
  `nyx_fill_f32` explicitly rather than assuming fresh buffer contents.
- `GpuTensor`: shape + f32 `GpuBuffer`; `upload_f32`/`upload_tensor` perform
  H2D in logical order even for non-contiguous CPU views (via `to_vec_f32`),
  `download_f32`/`download_tensor`/`to_vec_f32`/`read_into`/`to_tensor` perform
  D2H. Ops refuse tensors from another context (`InvalidArgument`) and check
  shapes/streams explicitly. Only f32 contiguous device buffers are supported;
  other dtypes return `UnsupportedDType`.
- Implemented ops (`GpuTensor`, all take `&GpuStream`):
  `add`, `sub`, `mul`, `add_scalar`, `mul_scalar`, `relu`, `sigmoid`, `tanh`,
  `silu`, `gelu(approximate_tanh)`, `matmul` (2-D), `gemv`, `sum_all`,
  `mean_all`, `max_all`, `softmax`, `log_softmax`, `layer_norm(weight, bias,
  eps)` and fused `attention(q, k, v, heads, seq, seq_kv, dim, causal, scale,
  stream)`.
- `GpuContext::verify_execution()` runs a self-test kernel (`a*b+c`-style
  probe) on the device, downloads the result and returns `GpuSelfTest`
  (`passed`, `executed_on_gpu`, `max_abs_error`, `sum_abs_error`, `e2e_ms`).
  Benchmark rows are emitted only after this passes; every benchmark output is
  additionally compared with the native CPU kernel.
- Cleanup: all OpenCL objects are released in `Drop` (`GpuStream` finishes and
  drains pending work; `GpuContextInner` releases kernels, program, pooled
  buffers, context). Tests assert `live_buffers == 0` after operations, reopen
  the context repeatedly, and exercise four concurrent thread-local streams.

### 4. Kernels and honest limits

OpenCL C 1.1 sources (`crates/nyx_tensor/src/gpu/kernels.rs`, 18 kernels):
`nyx_fill_f32`, `nyx_add_f32`, `nyx_sub_f32`, `nyx_mul_f32`,
`nyx_add_scalar_f32`, `nyx_mul_scalar_f32`, `nyx_relu_f32`, `nyx_sigmoid_f32`,
`nyx_tanh_f32`, `nyx_silu_f32`, `nyx_gelu_f32`, `nyx_gemm_f32` (16x16
local-memory tiled, one work-item per output element, bounds-checked),
`nyx_gemv_f32` (one 64-thread work-group per output row, local reduction),
`nyx_reduce_sum_stage`/`nyx_reduce_max_stage` (multi-stage tree reduction, host
loop), `nyx_softmax_f32` (`do_log` flag, one 256-thread work-group per row,
max-subtracted), `nyx_layernorm_f32` (one 256-thread work-group per row, two
passes, biased variance, affine), and `nyx_attention_f32` (one 64-thread
work-group per head/query row, single-pass online softmax, causal mask
support, `head_dim <= 256`, `scale` applied inside).

Limits stated plainly:

- This is **not FlashAttention**. The attention kernel is a straightforward
  fused online-softmax kernel; it does not use tiling over K/V blocks, shared
  memory staging or Tensor Cores.
- OpenCL C 1.1 / Fermi-class GT 730 (2 compute units): no subgroups, no
  double-precision requirement, no relaxed-math build options. GEMM has no
  register blocking and currently reaches ~29 GFLOP/s, slower than the host's
  AVX1 multi-threaded CPU GEMM (~99-100 GFLOP/s on 512x512).
- The GPU module is a tensor/device execution backend; it is not wired into
  `Tensor`, autograd, `nyx_nn` module placement, `nyx_aig` execution or the
  AOT compiler yet.
- No CUDA kernels exist in this build; CUDA is probed through the driver API
  and fails explicitly on use.

### 5. Benchmark and reporting policy

`benchmarks/ai/harness/src/gpu.rs` adds a `gpu` section (12 protocol rows in
`benchmark_protocol.json`, `requires_gpu: true`, domain A, NYXO-only because
no reference GPU framework is installed): context open + program build cold
and warm, 4 MiB H2D and D2H, elementwise add and SiLU over 1M f32, GEMV
1024x1024, GEMM 512x512, sum of 1M f32, softmax 256x1024, LayerNorm 256x512
and fused attention B=4/H=4/S=128/D=64. Rules:

1. A GPU row is emitted only if `probe_opencl()` finds a GPU device **and**
   `GpuContext::verify_execution()` passes on the device; otherwise the section
   prints the explicit reason and emits nothing. CPU rows are never labelled
   GPU.
2. Headline for kernel/transfer rows is the OpenCL event profiling duration;
   host wall-clock end-to-end time is stored separately (`e2e_raw_timings_ms`,
   `e2e_statistics`). Startup/compilation (`gpu.startup.*`) and transfers
   (`gpu.transfer.*`) are separate rows. `gpu.reduction.sum_1M_f32` is a
   two-launch op, so its headline is the complete-op host wall time and the
   final-stage event duration is a separate extra.
3. Every kernel row downloads its output and compares it against the native
   CPU implementation (`result_verified`, `max_abs_diff_vs_cpu`,
   `verification_tolerance`); transfers are verified by exact round trip.
4. GPU rows are NYXO-only and never counted as external wins. Rows with a
   `cpu_counterpart` are compared to the identical NYXO CPU workload in
   `gpu_vs_cpu_nyxo` as an informational table only.
5. The manifest records `gpu_execution` (`executed`, `backend`, `device`,
   `opencl_available`, `reason`, `excluded_cpu_devices`,
   `execution_verification`), and the hardware section records the OpenCL
   platform/device and CUDA probe state.

Measured summary (3 interleaved runs pooled, GeForce GT 730 / OpenCL 1.1,
full tables in `benchmarks/ai/RESULTS.md`): device event times were stable
across runs — GEMM 512x512 9.218 ms (29.1 GFLOP/s), attention 40.08 ms
(1.67 GFLOP/s), GEMV 1024x1024 0.409 ms, softmax 0.300 ms, LayerNorm 0.235 ms,
add 1M 0.968 ms, SiLU 1M 0.769 ms, 4 MiB H2D 1.445 ms and D2H 1.441 ms
(~2.9 GB/s). Against the NYXO CPU engine on identical workloads the GPU wins
softmax (9.05x kernel, 1.83x host e2e) and LayerNorm kernel time (2.55x,
0.42x host e2e under host load) but loses GEMM (0.29x kernel) and attention
(0.136x kernel). Host e2e times were inflated by concurrent desktop load
during runs 2-3; device event times were not.

## Consequences

- Positive: NYXO executes real GPU kernels on the host's NVIDIA GPU with
  output verification and event-level timing, zero new dependencies, explicit
  device errors, RAII cleanup, buffer reuse, streams/events and full manifest
  evidence. Hardware facts in ADR-0011 are corrected.
- Negative: the backend targets OpenCL 1.1 on a low-end 2-compute-unit GPU, so
  the naive tiled GEMM and fused attention kernels are slower than the CPU
  engine; there is no CUDA backend, no GPU autograd/NN/transformer execution,
  and no GPU framework comparison. `Tensor`/`Device` remain CPU-only.
- The OpenCL CPU device is excluded by design; GPU rows are therefore
  NYXO-only and add coverage without changing any external win/loss count.

## Alternatives considered

- **CUDA Driver API + PTX/NVRTC.** The driver and device are real (driver
  9.1, cc 2.1) but `nvcc`/NVRTC are absent and hand-writing PTX for sm_21 with
  no assembler/validator on the host would be unverifiable; CUDA remains a
  probed, explicit-failure boundary until a toolkit and kernels exist.
- **Vulkan Compute / DirectML.** Vulkan instance creation fails and no
  GLSL/HLSL compiler is present; DirectML/D3D12 would require a large COM
  binding layer with no offline crates. Both were rejected as unusable on the
  reference host.
- **Rust GPU crates (`opencl3`, `ocl`, `wgpu`, `cust`).** Not available in the
  offline registry and they would break the zero-dependency workspace policy;
  dynamic loading of the system OpenCL runtime gives the needed entry points
  directly.
- **Using the Intel CPU OpenCL device or silently falling back to CPU.**
  Rejected: that would be CPU execution mislabelled as GPU. CPU OpenCL
  devices are listed as excluded and are never used.

## Revisit criteria

- A CUDA toolkit/NVRTC becomes available or a supported GPU (cc >= 7.0) with
  an installable toolchain is added: add a CUDA kernel backend behind explicit
  feature detection, keep the OpenCL backend as fallback and re-benchmark.
- GPU integration into `Tensor`/`Device`, autograd, `nyx_nn` placement or
  `nyx_aig` execution requires a new ADR that specifies device transfer
  semantics, gradient correctness tests and GPU benchmarks.
- Optimising the OpenCL kernels (register-tiled GEMM, tiled/shared-memory
  attention) should be benchmarked against both the current kernels and the
  CPU engine before claiming improvement; FlashAttention-style kernels must be
  verified numerically and named only if the actual algorithm is implemented.

## References

- `crates/nyx_tensor/src/gpu/{mod.rs,opencl.rs,kernels.rs,cuda.rs,dynlib.rs}`
- `crates/nyx_tensor/tests/gpu_tests.rs`, `crates/nyx_tensor/examples/gpu_probe.rs`
- `crates/nyx_runtime/src/ai/tensor.rs` (`gpu_available`, `gpu_info`, `gpu_self_test`, `device_info`, `cuda_info`)
- `benchmarks/ai/harness/src/gpu.rs`, `benchmarks/ai/benchmark_protocol.json`, `benchmarks/ai/compare_results.py`, `benchmarks/ai/RESULTS.md`, `benchmarks/ai/AI_BENCHMARK_MANIFEST.json`
- ADR-0011 (hardware findings amended), ADR-0012 (native AI stack), ADR-0013 (benchmark policy).
