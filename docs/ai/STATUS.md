# AI component status matrix

Status is per component as of this change set on the reference host (Windows
x86_64, 8 logical CPUs, AVX1, no CUDA toolkit, offline; real OpenCL 1.1 GPU
execution through the NVIDIA driver on a GeForce GT 730). "Tested" means
automated tests exist and pass; "benchmarked" means measured results are in
`benchmarks/ai/RESULTS.md`; "externally validated" means checked against an
independent implementation/tool, which is called out where it did not happen.

Legend: **Implemented** = real working code with automated tests; **Partial**
= working subset with documented gaps; **Unavailable** = explicit error or not
compiled, never silently substituted.

## Core numerics and autograd

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Tensor storage, dtypes (F16/BF16/F32/F64/I8/I16/I32/I64/U8/U32/Bool) | Implemented | `nyx_tensor/tests/tensor_tests.rs` (15 tests), examples 01/08 | F16/BF16 are storage formats computed in f32; no hardware half kernels |
| Shapes, strides, views (transpose/permute/slice/select/broadcast), contiguous materialisation | Implemented | tensor tests, benchmark fingerprints | Reshape of non-contiguous copies |
| Broadcasting binary ops, matmul, batched matmul, reductions, activations, softmax/log-softmax, norms, embedding, conv2d/pool2d | Implemented | tensor tests, benchmarks (8 matched kernel rows PASS) | Native f32 paths for matmul/bmm/binary/scalar/softmax/log-softmax/LayerNorm/RMSNorm/activations/embedding/contiguous; reductions still f64; conv2d/pool2d still f64; pooled run: wins 4/8 vs OpenBLAS on domain A (bmm, softmax, LayerNorm, attention; loses matmul, embedding, MLP, transformer block) |
| CPU detection, AVX1 runtime dispatch, scalar fallback, aligned buffers, scratch pooling, persistent spin-then-park thread pool, packed-B tiled 4x16 GEMM microkernel, batch-parallel BMM | Implemented | `cpu.rs` tests, `detect_cpu()`/`configured_threads()` exposed | Only AVX1 path exists (no AVX2/AVX-512/NEON kernels); non-x86 uses scalar |
| GPU backend (OpenCL 1.1, `nyx_tensor::gpu`) | Implemented | `gpu_tests.rs` (10 tests), `examples/gpu_probe.rs`, 12 GPU benchmark rows verified vs CPU | Dynamically loaded OpenCL runtime (zero deps), runtime-compiled OpenCL C 1.1 kernels; GPU-only discovery (`CL_DEVICE_TYPE_GPU`; Intel CPU OpenCL device excluded); H2D/D2H, buffer pool, streams, events/profiling, typed errors, RAII cleanup, `verify_execution()` self-test; ops: add/sub/mul/scalars/ReLU/sigmoid/tanh/SiLU/GELU, GEMM, GEMV, sum/mean/max, softmax/log-softmax, LayerNorm, fused online-softmax attention (not FlashAttention). f32 contiguous buffers only; separate `GpuTensor` API, not a `Device` variant; not integrated into autograd/`nyx_nn`/`nyx_aig` yet; on GT 730 GEMM/attention are slower than NYXO CPU, softmax/LayerNorm faster at kernel level (ADR-0014) |
| CUDA backend | **Unavailable** | `probe_cuda()` reports driver 9.1 + 1 device (GT 730, cc 2.1) but `available=false`; runtime tests assert explicit error | No CUDA kernels compiled; ADR-0011 boundary unchanged |
| Autograd graph, grad accumulation, leaves, `zero_grad`, `no_grad`, `backward`, broadcasting unbroadcast | Implemented | `nyx_autograd/tests/autograd_tests.rs` (13 tests), example 02 | No higher-order gradients; `backward()` on non-scalar seeds ones |
| Gradients for arithmetic, powers, activations, reductions, softmax, reshape/transpose/views, norms, embedding, conv/pool | Implemented | autograd tests + finite differences (max diff ~8e-9 in example 02) | |
| Mixed precision (AMP autocast, fp16/bf16 compute, loss scaling) | **Unavailable** | — | Explicit `cast` only; training is f32 |

## Neural networks and transformers

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Linear, Embedding, LayerNorm, RmsNorm, activations, Dropout, Flatten, Conv2d, Pool2d, Rnn, Lstm, Sequential, Parameter, init | Implemented | `nyx_nn/tests/layers_test.rs`, example 03 | `Embedding(padding_idx)` does not zero the row at init |
| LoRA adapters on Linear | Partial | unit tests in `layers_test.rs` | Inference/training-time low-rank factors only; no PEFT/QLoRA tooling |
| Optimisers SGD (momentum/Nesterov/weight decay), Adam, AdamW, grad clipping, LR schedules | Implemented | `optim_losses_test.rs`, examples 03/04 | No fused optimiser kernels |
| Losses MSE, cross-entropy, NLL, BCE, BCE-with-logits | Implemented | `optim_losses_test.rs` | |
| Tokenizer: byte-level, BPE training, encode/decode, special tokens, JSON save/load | Partial | `tokenizer_test.rs`, example 04 | `to_json()`/`save()` omit dynamically added special tokens; not Hugging Face tokenizer.json compatible (own schema) |
| Datasets (`CausalLmDataset`), collation, shuffling, DataLoader, train/val split | Implemented | `train_test.rs` | In-memory slices; no streaming map-style datasets |
| Trainer: gradient accumulation, clipping, validation, metrics, checkpoints, resume, schedules, deterministic seeded shuffle | Implemented | `train_test.rs`, example 04 | Checkpoint = JSON state + Safetensors weights; f32 only |
| Transformer: RoPE, MHA/GQA, causal mask, FFN (GELU/SiLU/SwiGLU), pre/post-norm, KV cache, `CausalLM` | Implemented | `transformer_test.rs`, generation test, benchmarks | CPU-only; no FlashAttention, no paged attention, max_seq_len bounded by config |
| Generation: greedy, temperature, top-k, top-p, repetition penalty, stop sequences, EOS, streaming callback | Implemented | `generation_test.rs`, example 04 | Greedy/streaming over an in-process model; no beam search |
| Model-level baseline vs PyTorch/transformers | **Unavailable** | — | No PyTorch/transformers installed offline; model rows are NYXO-only |

## Interoperability

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Safetensors read/write | Implemented (own round trip) | `formats_test.rs`, example 08 | Supports NYXO dtypes; not cross-checked with the `safetensors` Python package (not installed) |
| GGUF v3 read/write | Partial | `formats_test.rs`, example 08 | F32/F16/BF16 and Q8_0 read; F32/F16/BF16 write + Q8_0 quantizer; rejects other quant types explicitly; not cross-checked with llama.cpp/gguf Python |
| ONNX model read/write/execute | Partial | `formats_test.rs`, example 08 | Validated operator subset: MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant; F32/F64/I32/I64/Bool; not cross-checked with onnxruntime |
| Hugging Face-compatible assets | **Unavailable** | — | No HF tokenizer/config loader; format sub-elements only |

## Agents, workflows and RAG

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Messages, roles, tool calls, structured tool schemas (`validate_schema`), tool registry and typed args | Implemented | `nyx_agents/tests/provider_tools_test.rs` | |
| Providers: `MockProvider`, `EchoProvider`, OpenAI-compatible chat-completions adapter (`OpenAIProvider`) | Implemented (mock tested; live API untested) | provider tests with local HTTP fixtures, example 05 | Built-in `TcpHttpTransport` is plain `http://` only; HTTPS needs an injected TLS transport; API key read from env var at call time, never logged |
| Tool policies: capabilities, enable/disable, `max_calls`, approval callback, timeout, retry, sandbox root/writable, audit log with redaction, cancellation tokens | Implemented | provider_tools_test.rs, example 05 | Sandboxing is path-canonicalisation confinement for built-in file tools; not an OS sandbox |
| Agent loop: multi-step, tool execution, structured errors, retries, step/tool/history limits, streaming events, memory recall, run reports | Implemented | agent_workflow_test.rs, example 05 | |
| Workflows: tool/set/template/conditional/parallel/retry/approval/checkpoint steps, output validation, resume from checkpoint | Implemented | agent_workflow_test.rs, example 05 | Parallel steps run on scoped threads; no distributed execution |
| Memory store with keyword/embedding recall | Implemented | `memory.rs` tests, example 05 | In-process, no persistence layer built in |
| Data: JSON/JSONL/CSV loading, streaming records, batching, preprocessing | Implemented | `rag_test.rs` | No network/database loaders |
| Chunking, `HashingEmbedder`, `VectorIndex` (cosine/dot/euclidean, metadata filters, top-k) | Implemented | `rag_test.rs`, benchmark (2 matched rows) | Brute-force exact search; no ANN index |
| Retriever / context construction with char budget and source list | Implemented | `rag_test.rs`, benchmark | |
| External vector DB adapters | **Unavailable** | — | Only the in-crate `VectorIndex`; the `Embedder` trait is the extension point |
| Real LLM-backed agent runs | **Untested** | — | No hosted provider/network test was executed in this environment |

## Graph optimisation and compiler integration

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| `nyx_aig` IR, shape/dtype inference, JSON serialisation, executor with stats | Implemented | `nyx_aig/tests/aig_test.rs` (27 tests), example 07 | |
| Optimiser: constant folding, simplify, CSE, elementwise fusion, dead elimination; static specialisation | Implemented | aig_test.rs, example 07 (17→11 nodes) | Scope: straight-line tensor graphs; no automatic loop/control-flow lowering |
| Kernel selection/cache, memory plan, `CompiledGraph` | Implemented | aig_test.rs, example 07 | Kernel plan chooses among CPU implementations only |
| CPU↔GPU dispatch | **Unavailable** | — | `nyx_aig` executor is CPU-only; `nyx_tensor::gpu` is an explicit separate GPU API not yet dispatched by `nyx_aig` (ADR-0014) |
| Native SSA scalar CSE (`local_cse_pass`) + SSA→`nyx_aig` float-region planning (`NYXO_AI_PLAN=1`) | Implemented | 3 regression tests in `native_passes.rs` | Planning is diagnostics-only; codegen unchanged |
| AOT tensor compiler (`import nyx_ai` in `nyxo build --aot`) | Implemented | 4 `p3_aot_*` regression tests in `native_passes.rs`, `examples/ai/09_aot_tensors.nyx`, 24-case static-validation batch | Boxed `NxV`/`NxTensor*` C runtime (`nx_ai_call_fn`, `nx_ai_method_t`, `nx_ai_fused_f32`); static shape/dtype validation, `cuda_available`/`gpu_available` and CPU device folds, tensor introspection folding, f32 elementwise fusion into one C loop; no `Var`/`nn`/formats/agents, no OpenCL in AOT, no exceptions/slices; 18/18 ordinary AOT checksums unchanged |

## Benchmarks

| Component | Status | Evidence | Notes |
|---|---|---|---|
| Permanent CPU benchmark harness (kernels, transformer block, CausalLM inference, training steps, agents/RAG/vector) | Implemented | `benchmarks/ai/harness`, 32 CPU rows + 12 GPU rows, 3 runs pooled, per-rep raw timings | Release build, offline; `AI_BENCHMARK_MANIFEST.json` + `benchmark_protocol.json` |
| Python/NumPy/OpenBLAS baseline with identical inputs and output verification | Implemented | `benchmarks/ai/python_baseline.py`, 12 matched rows PASS | NumPy 2.5.2 + OpenBLAS 0.3.34; 30+ reps per run; median + order-statistic 95% CI + Mann-Whitney U/Welch |
| GPU benchmarks (OpenCL) | Implemented (real device execution) | `harness/src/gpu.rs`, 12 rows, 3 runs pooled; every row verified vs native CPU | Cold/warm context + program build, 4 MiB H2D/D2H, add/SiLU 1M, GEMV, GEMM 512x512, sum 1M, softmax, LayerNorm, fused attention; headline = OpenCL event profiling time, host e2e separate; device self-test required before any row; NYXO-only (no GPU reference framework), GPU-vs-CPU information table in `gpu_vs_cpu_nyxo` |
| PyTorch/transformers model baseline | **Unavailable** | — | Not installed offline |
| NYXO vs NumPy/OpenBLAS/CPython on the reference host (5 separate domains, no combined score) | 4/12 matched rows won | `results/comparison.md` | Domain A 4/8 wins (geomean S=1.108, R_t=0.902; wins bmm, softmax, LayerNorm, attention; loses matmul, embedding, MLP, transformer block); domain D 0/4 wins (geomean S=0.077); domains B/C/E NYXO-only; 12 GPU rows NYXO-only |

## Test inventory (AI additions)

| Suite | Count |
|---|---|
| `nyx_tensor` integration tests | 15 CPU + 10 GPU (`gpu_tests.rs`) `#[test]` functions |
| `nyx_autograd` integration tests | 13 |
| `nyx_nn` integration tests | 50 |
| `nyx_agents` integration tests | 47 |
| `nyx_aig` integration tests | 27 |
| `nyx_runtime` AI cases (`.nyx`, byte-exact expected output) | 7 programs + harness test |
| `nyx_runtime` AI runtime unit tests in `src/ai/*` | included in crate test total |
| Native AI integration tests (`native_passes.rs`) | 7 (3 CSE/planning + 4 AOT tensor compiler) |
| Executable `.nyx` examples (`examples/ai/`) | 9 (09 runs under interpreter and AOT) |
| Benchmark harness rows (NYXO CPU + GPU) / matched Python rows | 32 + 12 / 12 |

The exact total workspace test count is reported in the final report after
`cargo test --offline --workspace`; existing non-AI tests remain in place and
unchanged.
