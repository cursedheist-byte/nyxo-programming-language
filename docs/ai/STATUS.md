# AI component status matrix

Status is per component as of this change set on the reference host (Windows
x86_64, 8 logical CPUs, AVX1, no CUDA toolkit, offline; real OpenCL 1.1 GPU
execution through the NVIDIA driver on a GeForce GT 730; ONNX Runtime 1.30.0
CPUExecutionProvider available on the Python side). "Tested" means automated
tests exist and pass; "benchmarked" means measured results are in
`benchmarks/ai/RESULTS.md`; "externally validated" means checked against an
independent implementation/tool, which is called out where it did not happen.

Legend: **Implemented** = real working code with automated tests; **Partial**
= working subset with documented gaps; **Unavailable** = explicit error or not
compiled, never silently substituted.

## Core numerics and autograd

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Tensor storage, dtypes (F16/BF16/F32/F64/I8/I16/I32/I64/U8/U32/Bool) | Implemented | `nyx_tensor/tests/tensor_tests.rs` (15 tests), examples 01/08 | F16/BF16 are storage formats computed in f32; no hardware half kernels. `f16_to_f32` subnormal exponent bug fixed with tests |
| Shapes, strides, views (transpose/permute/slice/select/broadcast), contiguous materialisation | Implemented | tensor tests, benchmark fingerprints | Reshape of non-contiguous copies |
| Broadcasting binary ops, matmul, batched matmul, reductions, activations, softmax/log-softmax, norms, embedding, conv2d/pool2d | Implemented | tensor tests, benchmarks (12 matched domain-A rows PASS) | Native f32 paths for matmul/bmm/binary/scalar/softmax/log-softmax/LayerNorm/RMSNorm/activations/embedding/contiguous; reductions still f64; conv2d/pool2d still f64; pooled protocol 2.2 run: domain A 6/12 wins (tensor 5/8, quantized matmul 0/3, fused attention 1/1), geomean S = 0.598 |
| CPU detection, AVX1 runtime dispatch, scalar fallback, aligned buffers, scratch pooling, persistent spin-then-park thread pool, packed-B tiled 4x16 GEMM microkernel, batch-parallel BMM | Implemented | `cpu.rs` tests, `detect_cpu()`/`configured_threads()` exposed | Only AVX1 path exists (no AVX2/AVX-512/NEON kernels); non-x86 uses scalar |
| GPU backend (OpenCL 1.1, `nyx_tensor::gpu`) | Implemented | `gpu_tests.rs` (10 tests), `examples/gpu_probe.rs`, 12 GPU benchmark rows verified vs CPU | Dynamically loaded OpenCL runtime (zero deps), runtime-compiled OpenCL C 1.1 kernels; GPU-only discovery (`CL_DEVICE_TYPE_GPU`; Intel CPU OpenCL device excluded); H2D/D2H, buffer pool, streams, events/profiling, typed errors, RAII cleanup, `verify_execution()` self-test; ops: add/sub/mul/scalars/ReLU/sigmoid/tanh/SiLU/GELU, GEMM, GEMV, sum/mean/max, softmax/log-softmax, LayerNorm, fused online-softmax attention (not FlashAttention). f32 contiguous buffers only; separate `GpuTensor` API, not a `Device` variant; not integrated into autograd/`nyx_nn`/`nyx_aig` yet; on GT 730 GEMM/attention are slower than NYXO CPU, softmax/LayerNorm faster at kernel level (ADR-0014) |
| CUDA backend | **Unavailable** | `probe_cuda()` reports driver 9.1 + 1 device (GT 730, cc 2.1) but `available=false`; runtime tests assert explicit error | No CUDA kernels compiled; ADR-0011 boundary unchanged |
| Autograd graph, grad accumulation, leaves, `zero_grad`, `no_grad`, `backward`, broadcasting unbroadcast | Implemented | `nyx_autograd/tests/autograd_tests.rs` (13 tests), example 02 | No higher-order gradients; `backward()` on non-scalar seeds ones |
| Gradients for arithmetic, powers, activations, reductions, softmax, reshape/transpose/views, norms, embedding, conv/pool | Implemented | autograd tests + finite differences (max diff ~8e-9 in example 02), `p5_training_test.rs` | |
| Public finite-difference gradient checker (`nyx_autograd::gradcheck`) | Implemented | `gradcheck_api_test.rs` (3 tests), `p5_training_test.rs` matrix, 2 Domain-B benchmark rows | `GradCheckConfig` presets f64 (eps 1e-6, atol 1e-5, rtol 1e-4) / f32 (1e-2, 2e-3, 2e-2), `max_elements_per_input` deterministic sampling, per-element criterion `|a-n| <= atol + rtol*max(|a|,|n|)`, original inputs restored, structured `GradCheckReport` (checked/total/failed, max errors, failures capped 32). Requires scalar output with `requires_grad` and F32/F64 floating leaf inputs; deterministic builders only |
| Mixed precision (AMP autocast, fp16/bf16 compute, loss scaling) | **Unavailable** | `p5_training_test.rs` asserts explicit rejection | Explicit `cast` only; `Trainer::new` rejects any model whose `ModelConfig.dtype != F32` with an explicit error; no mixed-precision row or claim |

## Neural networks, inference and transformers

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Linear, Embedding, LayerNorm, RmsNorm, activations, Dropout, Flatten, Conv2d, Pool2d, Rnn, Lstm, Sequential, Parameter, init | Implemented | `nyx_nn/tests/layers_test.rs`, example 03 | `Embedding(padding_idx)` does not zero the row at init |
| LoRA adapters on Linear / `CausalLM::apply_lora` | Partial | unit tests in `layers_test.rs`, finite-difference LoRA checks in `p5_training_test.rs`, `causal_lm.lora_train_step.b1x32_f32` benchmark | `apply_lora(rank, alpha, seed)` attaches adapters to attention + MLP projections (12 modules on the 2-layer GELU benchmark model: 26,624 adapter params of 322,176), freezes base parameters; `merge_lora()` folds back. No PEFT/QLoRA tooling |
| Optimisers SGD (momentum/Nesterov/weight decay), Adam, AdamW, grad clipping, LR schedules | Implemented | `optim_losses_test.rs`, examples 03/04 | No fused optimiser kernels |
| Losses MSE, cross-entropy, NLL, BCE, BCE-with-logits | Implemented | `optim_losses_test.rs` | |
| Tokenizer: byte-level, BPE training, encode/decode, special tokens, JSON save/load | Partial | `tokenizer_test.rs`, `p4_interop_test.rs`, example 04/08 | Reads/writes the Hugging Face `tokenizer.json` ByteLevel BPE subset (`model.vocab`, `model.merges`, `added_tokens`, `pre_tokenizer: ByteLevel`); dynamically added special tokens are persisted in `added_tokens`. Rejects non-null normalizer/post-processor, non-ByteLevel pre-tokenizer, `byte_fallback=true`, non-contiguous ids. No SentencePiece/tiktoken/full HF tokenizer features |
| Datasets (`CausalLmDataset`), collation, shuffling, DataLoader, train/val split | Implemented | `train_test.rs` | In-memory slices; no streaming map-style datasets |
| Trainer: gradient accumulation, clipping, validation, metrics, checkpoints, resume, schedules, deterministic seeded shuffle | Implemented | `train_test.rs`, `p5_training_test.rs`, example 04, 2 Domain-B benchmark rows | Partial final accumulation group is scaled by its actual group length (fixed; verified against manual full-batch-mean reference: weights 2.98e-8, loss 0.0, grad norm 2.75e-8 in benchmark). Checkpoint = `model.safetensors`, `optimizer.safetensors`, `train_config.json`, `train_state.json` (includes `dropout_state` seed/counter pairs); resume restores weights, optimiser moments, counters and dropout sequence exactly (benchmark roundtrip: 0.0 weight/optimizer diff, dropout restored). Legacy checkpoints without `dropout_state` load with a fresh dropout sequence. F32 models only; non-F32 rejected at construction |
| Transformer: RoPE, MHA/GQA, causal mask, FFN (GELU/SiLU/SwiGLU), pre/post-norm, KV cache, `CausalLM` | Implemented | `transformer_test.rs`, generation test, benchmarks | CPU-only; no FlashAttention, no paged attention, max_seq_len bounded by config |
| Generation: greedy, temperature, top-k, top-p, repetition penalty, stop sequences, EOS, streaming callback | Implemented | `generation_test.rs`, example 04 | Greedy/streaming over an in-process model; no beam search |
| Attention kernels: `reference_attention` and `fused_attention` | Implemented | `p4_test.rs` (parity across shapes/GQA/causal/non-causal/start_pos, online-softmax semantics, invalid-input rejection), `10_inference_quantization.nyx`, benchmark row | `fused_attention` is a real single-pass online-softmax CPU kernel with GQA and causal bound (row-parallel); **explicitly NOT FlashAttention** (no GPU, tiling, vectorised exp or backward). f32 only |
| Weight-only quantization: INT8/INT4, per-tensor/per-channel/group-32, symmetric/affine, packed storage, fused `quantized_matmul` | Implemented | `p4_test.rs` (round-trip bounds and memory accounting for all 5 recipes, exact packed representations, matmul vs dequantized reference, bad inputs, constant/zero groups), `08_inference_quant.nyx`, 3 benchmark rows | Weight-only, f32 activations/accumulation; no activation quantization, no integer GEMM, no quantized training. Packed INT8 = 1 byte/weight + f32 scales (+ zero point); INT4 = 2 nibbles/byte + f32 group scales. Scalar fused kernel; loses to pre-dequantized OpenBLAS (S = 0.112/0.078/0.053 in protocol 2.2) |
| Plain-tensor inference engine `CausalLMEngine` / `QuantizedCausalLM` (`nyx_nn::infer`) | Implemented | `p4_test.rs` (f32 engine matches autograd `forward_tokens` across architecture variants, quantized engine accuracy/memory, cached decode, greedy generation vs manual loop, bad-input rejection), `08_inference_quant.nyx`, 5 benchmark rows | No autograd tape; f32 or weight-only quantized linear layers; `forward_tokens`, `prefill`/`forward_cached` with `InferKvCache`, `generate_greedy`, `from_pretrained`, `from_hf_pretrained`. Embeddings, tied LM head and norms stay f32 |
| Model-level baseline vs ONNX Runtime | Implemented (external) | 13 matched `model.*` / `model.engine.*` rows vs ONNX Runtime 1.30.0 CPUExecutionProvider on a hand-encoded ONNX graph (IR 7, opset 17) built from the exported Safetensors checkpoint | Logits fingerprints match at 2e-4 relative + 1e-5 floor (NYXO GELU uses A&S 7.1.26 erf approximation vs ORT exact erf); 24 greedy token ids and `finish_reason=length` identical. Module `CausalLM` rows lose (S = 0.158..0.283); engine rows: forward S = 0.461 (loss), decode ctx32 S = 1.145 (win), generate S = 1.044 (win) in protocol 2.2. Tiny random seed-7 model (295,552 params) for numerical/timing checks only |
| Quantized model accuracy/memory self-checks | Implemented (NYXO-only) | 2 `model.quant.*` rows, protocol self-checks PASS | INT8 per-channel: weight bytes 762,368 (1.895x vs f32 linear weights), max abs logit diff 0.00964 <= 0.05; INT4 group-32: 670,208 bytes (2.155x), max abs diff 0.14421 <= 0.5. No external quantized runtime executed; never counted as win/loss |
| PyTorch / transformers model baseline | **Unavailable** | — | Packages not installed offline; ONNX Runtime is the external model reference |

## Interoperability

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Safetensors read/write | Implemented + independent fixtures | `formats_test.rs`, `p4_interop_test.rs`, example 08 | Own round trip plus an independent valid fixture (F32/I64/F16/BOOL, metadata header) and 12 malformed fixtures produced by `benchmarks/ai/interop_fixtures.py` (stdlib + NumPy only). The exported benchmark checkpoint was consumed by an independent Python Safetensors reader / ONNX encoder; Python `safetensors` package not installed |
| GGUF v3 read/write | Partial | `formats_test.rs`, `p4_interop_test.rs`, example 08 | F32/F16/BF16 and Q8_0 read; F32/F16/BF16 write + Q8_0 quantizer; rejects other quant types explicitly. Independently produced valid fixtures cover metadata KV types, 64-byte alignment padding, F16/Q8_0 payloads; a v2 file is explicitly rejected, plus 14 malformed files; not cross-checked with llama.cpp/gguf Python |
| ONNX model read/write/execute | Partial (own executor) / externally validated graph | `formats_test.rs`, `p4_interop_test.rs`, `onnx_crosscheck.py`, `onnx_graph.py`, example 08 | Own executor supports `MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant` (F32/F64/I32/I64/Bool) and executes an independently encoded Gemm+Relu+Gemm+Sigmoid fixture plus 11 malformed files from raw protobuf wire encoding; the valid model is also executed by ONNX Runtime as a sanity check of the independent encoder. Separately, `onnx_graph.py` hand-encodes a CausalLM graph from the Safetensors checkpoint and ONNX Runtime 1.30.0 executes it for all 13 matched model rows; NYXO does NOT load that CausalLM ONNX graph (no dynamic shapes / Gather / Expand / trig ops in NYXO's ONNX reader) |
| Hugging Face-compatible assets (`nyx_nn::hf`) | Partial | `p4_test.rs`, `p4_interop_test.rs`, `10_inference_quantization.nyx` | Llama/Mistral-style `config.json`, strict state-dict name mapping, `save_hf`/`load_hf` (`config.json` + `model.safetensors`). Independent fixtures: valid Llama dir, F16 upcast dir, tied no-lm_head dir, tied-mismatch/missing/unexpected/non-float/sharded/malformed dirs + 18 malformed configs, expected logits/greedy ids from an independent NumPy forward pass. Rejects MoE, sliding window, RoPE scaling, QK-norm, other activations, sharded checkpoints; no tokenizer-in-checkpoint loading, no full HF architecture coverage |
| Tokenizer JSON | Partial (HF BPE subset) | `tokenizer_test.rs`, `p4_interop_test.rs`, example 08 | ByteLevel BPE subset with independent valid fixture (GPT-2 byte alphabet + 9 merges, expected encodings from an independent BPE implementation) and 15 malformed fixtures. Not full HF `tokenizer.json` |
| State-dict and checkpoint formats | Implemented | `formats_test.rs`, `train_test.rs` | `Parameter`/module `state_dict()`; `CausalLM.save/load` (NYXO names), `save_hf/load_hf` (HF Llama names); `Trainer` checkpoints contain `model.safetensors`, `optimizer.safetensors`, `train_config.json` and `train_state.json` (with `dropout_state` since P5) |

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
| Chunking, `HashingEmbedder`, `VectorIndex` (cosine/dot/euclidean, metadata filters, top-k) | Implemented | `rag_test.rs`, benchmark (2 matched rows) | Brute-force exact search; no ANN index yet |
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
| Permanent CPU benchmark harness (kernels, quantized matmul, fused attention, transformer block, model inference + engine, training/gradcheck/grad-accum/checkpoint steps, agents/RAG/vector) | Implemented | `benchmarks/ai/harness`, 46 CPU rows + 12 GPU rows, 3 runs pooled, per-rep raw timings | Release build, offline; `AI_BENCHMARK_MANIFEST.json` (manifest 2.2, 58 entries) + `benchmark_protocol.json` (protocol 2.2, 58 rows; 29 matched + 17 CPU NYXO-only + 12 GPU NYXO-only) |
| Python/NumPy/OpenBLAS + ONNX Runtime reference harness with identical inputs/output verification | Implemented | `benchmarks/ai/python_baseline.py`, `onnx_graph.py`, 29 matched rows PASS | NumPy 2.5.2 + OpenBLAS 0.3.34; ONNX Runtime 1.30.0 CPUExecutionProvider on hand-encoded ONNX graph; 30+ reps per run; median + order-statistic 95% CI + Mann-Whitney U/Welch |
| GPU benchmarks (OpenCL) | Implemented (real device execution) | `harness/src/gpu.rs`, 12 rows, 3 runs pooled; every row verified vs native CPU | Cold/warm context + program build, 4 MiB H2D/D2H, add/SiLU 1M, GEMV, GEMM 512x512, sum 1M, softmax, LayerNorm, fused attention; headline = OpenCL event profiling time, host e2e separate; device self-test required before any row; NYXO-only (no GPU reference framework), GPU-vs-CPU information table in `gpu_vs_cpu_nyxo` |
| NYXO vs NumPy/OpenBLAS/CPython/ONNX Runtime on the reference host (5 separate domains, no combined score) | 8/29 matched rows won | `results/comparison.md` (protocol 2.2) | A: 6/12 wins (geomean S = 0.598): tensor 5/8, quant 0/3 losses (S = 0.112/0.078/0.053), fused attention 1/1 win (S = 3.338, not FlashAttention). B: 0 matched, 9 NYXO-only (4 training + 5 P5 gradcheck/LoRA/accum/checkpoint rows). C: 2/13 wins (geomean S = 0.297): module rows 0/10 (S = 0.158..0.283), engine forward S = 0.461 loss, decode ctx32 S = 1.145 win, generate S = 1.044 win; 2 NYXO-only quantized model rows self-checked PASS. D: 0/4 wins (geomean S = 0.075); 2 NYXO-only retriever rows. E: 0 matched, 4 NYXO-only. 12 GPU rows NYXO-only |
| Pre-registered NYXO-only self-checks (`self_check` in protocol) | Implemented | `compare_results.py` validates protocol-declared metric bound and `self_verified=true`, fails the run otherwise | 6 rows: `model.quant.int8_per_channel.forward.b1x32` (<= 0.05), `model.quant.int4_group32.forward.b1x32` (<= 0.5), `gradcheck.mlp.b4x8_8_12_4_f64` (<= 1e-5), `gradcheck.causal_lm.b1x5_f64_sampled` (<= 1e-5), `trainer.grad_accum.b7x8_accum3_f32` (weights <= 2e-4), `trainer.checkpoint_roundtrip.b1x8_f32` (weights diff 0.0); all 6 PASS |

## Test inventory (AI additions)

| Suite | Count |
|---|---|
| `nyx_tensor` integration tests | 15 CPU + 10 GPU (`gpu_tests.rs`) `#[test]` functions |
| `nyx_autograd` integration tests | 16 (13 `autograd_tests.rs` + 3 `gradcheck_api_test.rs`) |
| `nyx_nn` integration tests | 79 (50 existing + 18 `p4_test.rs` + 5 `p4_interop_test.rs` + 6 `p5_training_test.rs`) |
| `nyx_agents` integration tests | 47 |
| `nyx_aig` integration tests | 27 |
| `nyx_runtime` AI cases (`.nyx`, byte-exact expected output) | 8 programs + harness test |
| `nyx_runtime` AI runtime unit tests in `src/ai/*` | included in crate test total |
| Native AI integration tests (`native_passes.rs`) | 7 (3 CSE/planning + 4 AOT tensor compiler) |
| Executable `.nyx` examples (`examples/ai/`) | 10 (09 runs under interpreter and AOT) |
| Benchmark harness rows (NYXO CPU + GPU) / matched reference rows | 46 + 12 / 29 |
| Independent interop fixtures (`crates/nyx_nn/tests/fixtures/p4/`) | 101 files generated by `benchmarks/ai/interop_fixtures.py` |

Total workspace tests after P5: **292 passed, 0 failed** (`cargo test --offline
--workspace`, 2026-12-28); existing non-AI tests remain in place and unchanged.
