# NYXO AI Ecosystem Report

**Date:** 2026-12-27
**Repository:** `cursedheist-byte/nyxo-programming-language` (branch `main`)
**Code baseline for the AI work:** commit `7d855cb` (native AI stack, runtime
bridge, compiler hooks and eight executable examples); the documentation and
benchmark-suite commit is the direct child of `7d855cb` on `main`.
**Prior frozen release baseline:** commit `bd7879d` (0.1.0 report, ADRs, CLI
docs, `release/nyxo.exe` SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`,
`release/checksums.txt`, historical benchmark evidence). Nothing in that
baseline was rebuilt, rewritten or removed.

This report is written from the actual code, test runs and saved benchmark
results in this repository. Every number below was measured on the reference
host described in §11; anything not measured or not available is labelled as
such. The companion documents are in [`docs/ai/`](README.md) and
[`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md).

---

## Executive summary

NYXO now has a **native, CPU-first AI stack** implemented as six
zero-dependency Rust workspace crates and exposed to NYXO programs through the
`nyx_ai` package:

| Crate | Role | Status |
|---|---|---|
| `nyx_tensor` | Storage, 11 dtypes, views, broadcasting, CPU kernels, NN primitives | Implemented and tested; correct but **slower than NumPy/OpenBLAS** (0/8 wins) |
| `nyx_autograd` | Reverse-mode autograd (`Var`, `backward`, `no_grad`) | Implemented and tested against finite differences and analytic references |
| `nyx_json` | Dependency-free JSON value/parser/serializer | Implemented; used by formats, agents, benchmarks (slower than CPython `json`) |
| `nyx_nn` | Layers, optimisers, losses, schedules, tokenizer, datasets, trainer, generation, transformer/`CausalLM`, format readers/writers | Implemented and tested; f32 CPU only; formats are validated subsets |
| `nyx_agents` | Providers, tools/policies/sandbox/audit, agent loop, workflows/checkpoints, memory, RAG/vector search | Implemented and tested with mock/local transports; no live hosted-provider test |
| `nyx_aig` | Tensor graph IR, optimiser, kernel/memory planner, compiled executor, serialisation | Implemented and tested; CPU kernels only |

Highlights:

- **Executable from NYXO source:** `examples/ai/` contains 8 working `.nyx`
  programs; all exit 0. The interpreter also runs 7 byte-exact `.nyx` AI test
  cases.
- **Tests:** `cargo test --offline --workspace` runs **232 tests, 0 failures**
  (156 of them added by the AI work: 152 in the AI crates, 1 runtime harness
  covering 7 `.nyx` cases, 3 native-compiler regression tests). The unchanged
  corpus harness passes **180/180** cases.
- **Benchmarks (CPU, reference host):** 28 NYXO rows and 12 matched rows
  against NumPy 2.5.2/OpenBLAS 0.3.34 and CPython. **NYXO wins 0/12 matched
  rows**; tensor-engine geometric-mean time ratio is **0.136** (NumPy ~7.3x
  faster), tokenizer/JSON/vector ratio **0.076**. All 12 matched rows pass
  output verification. Model-level rows (`CausalLM`) are NYXO-only because
  PyTorch/transformers are not installed offline.
- **GPU:** **unavailable** — CUDA is not compiled into this build and no CUDA
  toolkit is installed. `probe_cuda()` reports unavailable with a reason;
  every CUDA request raises an explicit error; CPU execution is never
  presented as GPU. No GPU benchmark exists.
- **Native compiler:** `local_cse_pass` and SSA→`nyx_aig` float-region
  **planning** are wired in without changing codegen. All **18/18** AOT
  benchmark binaries rebuilt in this verification session produce the same
  checksums as the interpreter. The native AOT compiler still cannot compile
  programs that `import nyx_ai`.
- **General performance evidence preserved:** the 0.1.0 claims for the
  default Tier 3 runtime and the native AOT compiler against CPython 3.14.7,
  optimized C++ and Rust (see §12) are unchanged and remain the authoritative
  measurements for ordinary programs.

---

## Deliverables and commit chain

| Commit | Contents |
|---|---|
| `bd7879d` | Frozen 0.1.0 baseline (report, ADRs 0001-0010, release binary) |
| `d2c36e0` | `nyx_tensor`, `nyx_autograd`, ADR-0011 (AI hardware strategy) |
| `84f863f` | `nyx_json`, `nyx_nn` (layers, optim, losses, tokenizer, data, trainer, generation, transformer, formats) |
| `ffd7ea2` | `nyx_agents` (providers, tools, agent loop, workflows, memory, RAG/vector search) |
| `280646d` | `nyx_aig` (graph IR, optimiser, executor, planner, kernel cache, serialisation) |
| `78cfadd` | Runtime `nyx_ai` bridge (`crates/nyx_runtime/src/ai/`), interpreter hooks, 7 `.nyx` AI test cases and `ai_runtime` harness |
| `e76a526` | Native compiler AI scalar CSE pass, SSA→`nyx_aig` float-region planning, 3 regression tests |
| `7d855cb` | `examples/ai/` eight executable examples and their README |
| documentation/benchmark commit (direct child of `7d855cb`) | `benchmarks/ai/` (harness, baseline, comparison, raw/median results, README, RESULTS), `docs/ai/` (this report and companions), ADR-0012/0013, README/VS Code metadata updates, `Cargo.toml`/`Cargo.lock` workspace member |

Documentation added: `docs/ai/{README,ARCHITECTURE,STATUS,TRAINING,AGENTS_AND_RAG,INTEROP,BENCHMARKS,NYXO_AI_ECOSYSTEM_REPORT}.md`,
`docs/adr/0012-native-ai-stack.md`, `docs/adr/0013-ai-graph-optimization-and-benchmarks.md`,
`benchmarks/ai/{README,RESULTS}.md`, `examples/ai/README.md`, and an AI section
in the root `README.md`, the ADR index, and the VS Code extension
(`editors/vscode/src/extension.ts`, snippets, README, `package.json`, rebuilt
`nyxo-language-support-0.1.0.vsix`).

---

## 1. Implemented AI language features

NYXO programs reach the stack through the native `nyx_ai` package. The
interpreter recognizes objects created by `nyx_ai` constructors (they carry a
Rust payload in `Instance::native`) and routes attribute access, method calls,
operators and formatting to `crates/nyx_runtime/src/ai/{tensor,nn,agents,graph}.rs`.
Ordinary classes and programs that do not import `nyx_ai` never enter that code
path. Crate errors are mapped to normal NYXO exceptions (`RuntimeError`,
`TypeError`, `ValueError`, `OSError`, …) so `try`/`except` works.

| `nyx_ai` export (all also flattened at root) | Contents (actual runtime export names) |
|---|---|
| tensor constructors | `Tensor`, `tensor`, `zeros`, `ones`, `full`, `randn`, `rand`, `arange`, `eye`, `zeros_like`, `ones_like`, `full_like` |
| tensor functions | `add`, `sub`, `mul`, `div`, `pow`, `maximum`, `minimum`, `matmul`, `bmm`, `dot`, `dot_flat`, `neg`, `abs`, `sqrt`, `exp`, `log`, `relu`, `leaky_relu`, `gelu`, `sigmoid`, `tanh`, `silu`, `softmax`, `log_softmax`, `clamp`, `sum`, `mean`, `max`, `min`, `argmax`, `argmin`, `reshape`, `transpose`, `t`, `permute`, `flatten`, `unsqueeze`, `squeeze`, `broadcast_to`, `slice`, `narrow`, `select`, `split`, `concat`/`cat`, `stack`, `embedding`, `layer_norm`, `rms_norm`, `batch_norm`, `conv2d`, `pool2d`, `dropout`, `cast`, `contiguous`, `clone`, `to_device`, `equal`, `lt`, `le`, `gt`, `ge`, `ne`, `allclose`, `max_abs_diff` |
| autograd / device probes | `Var`, `var`, `no_grad`, `is_grad_enabled`, `manual_seed`, `default_seed`, `set_default_seed`, `nll_loss`, `cross_entropy`, `device_info`, `cuda_available`, `cuda_info`, `cpu_info`, `memory_stats`, `reset_memory_stats`, `dtypes`, `devices` |
| `nn` | classes `Linear`, `Embedding`, `LayerNorm`, `RmsNorm`, `ReLU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `Softmax`, `Dropout`, `Flatten`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `Pool2d`, `RNN`, `LSTM`, `Sequential`, `Parameter`, `ModelConfig`, `CausalLM`, `KvCache`, `Tokenizer`, `Dataset`, `DataLoader`, `GenerationConfig`, `TrainConfig`, `Trainer`; functions `generate`, `generate_greedy`, `load_tokenizer`, `train_bpe`, `split_tokens`, `load_model`, `save_model`, `load_checkpoint`, losses, `accuracy`, `perplexity`, `clip_grad_norm`, `clip_grad_value`, format functions |
| `optim` | `SGD`, `Adam`, `AdamW`, `clip_grad_norm`, `clip_grad_value` |
| `losses` | `mse_loss`, `l1_loss`, `cross_entropy_loss` (aliases `softmax_cross_entropy_loss`, and `nll_loss` for index targets), `bce_with_logits_loss`, `binary_cross_entropy_loss`, `accuracy`, `perplexity` |
| `formats` | `OnnxModel`/`OnnxNode` (`from_bytes`, `validate`, `execute`, `to_bytes`, `save`, `metadata`), `GgufFile` (`from_bytes`, `metadata`, `to_bytes`, `save`, tensor accessors), `safetensors_save`/`load`/`to_bytes`/`from_bytes`, `gguf_load`/`from_bytes`, `gguf_quantize_q8_0`, `gguf_dequantize_q8_0`, `gguf_to_f32`, `onnx_load`, `onnx_from_bytes`, `onnx_mlp` |
| `agents` | classes `MockProvider`, `EchoProvider`, `OpenAIProvider`, `OpenAICompatibleProvider`, `ToolRegistry`, `CallContext`, `Agent`, `HashingEmbedder`, `VectorIndex`, `Retriever`, `MemoryStore`, `Document`, `DocumentStream`, `Workflow`, `WorkflowRunner`, `Checkpoint`; helpers `validate_schema`, `validate_arguments`, `object_schema`, `simple_schema`, `json_eq`, `json_pointer`, `redact_json`, `render_template`, `render_json`, `lookup_path`, `is_truthy`, `evaluate_condition`, `chunk_text`, `chunk_documents`, `tokenize_words`, `documents_from_json`, `load_json_file`, `parse_jsonl`, `load_jsonl_file`, `load_jsonl_stream`, `parse_csv*`, `load_csv_file*`, `batch_documents`, `normalize_whitespace`, `preprocess_text` |
| `data` | the data helpers above (`Document`, `DocumentStream`, loaders, chunking, schema/rendering helpers) |
| `graph` | `Graph`, `CompiledGraph`, `optimize`, `fold_constants`, `simplify`, `cse`, `fuse_elementwise`, `eliminate_dead`, `specialize`, `kernel_plan`, `memory_plan`, `compile`, `run_graph`, `graph_to_json`, `graph_from_json` |

Rust-only items (in the crates, not exported to NYXO): `TransformerBlock`,
`MultiHeadAttention`, `FeedForward`, `LoraParts`, `Tool`/`FnTool` trait and
`ReadFileTool`/`WriteFileTool` wrappers (the runtime registers built-in tools
via `ToolRegistry.register_tool(name, policy=..., root=..., writable=...)`),
`Message`/`ToolPolicy`/`SandboxPolicy`/`RetryPolicy`/`AgentLimits` structs;
in the Rust crate the CPU/CUDA probes are `detect_cpu()`/`probe_cuda()`,
while the runtime exposes `cpu_info`, `cuda_available`, `cuda_info` and
`device_info`.

**Not implemented in the language layer:** the Phase 0 integrated directives
and sidecar (`@web`, `@database` extensions beyond existing behavior, `@ui`,
`@gpu`, `@test`, `@speed`, automatic task inference/planning, PyTorch sidecar).
`nyxo build --aot` rejects `import nyx_ai` (the AOT front end targets the
documented static subset). AI programs run on the interpreter/VM tiers.

**Executable evidence:** 8 examples in `examples/ai/` (outputs summarised in
§14 and `examples/ai/README.md`) and 7 `.nyx` cases in
`crates/nyx_runtime/tests/ai_cases/` (`01_tensors`, `02_autograd`, `03_nn`,
`04_lm_formats`, `05_agents_rag`, `06_graph`, `07_errors_edges`) compared
byte-for-byte against `.expected` files.

---

## 2. Tensor architecture

Source: `crates/nyx_tensor/src/{lib,cpu,ops,nn_ops}.rs` (about 3,750 lines),
tests in `crates/nyx_tensor/tests/tensor_tests.rs` (15 test functions).

- **Dtypes:** `F16`, `BF16`, `F32`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`,
  `U32`, `Bool`. Promotion follows an explicit `promote_dtype` lattice; casts
  are explicit (`cast(dtype)`) and integer conversion is defined in
  `Storage::set_f64`/`float_to_int`. F16/BF16 use round-to-nearest-even
  conversion helpers and are computed in f32 — no half-precision hardware
  kernels exist.
- **Storage:** `Arc<Storage>` over 64-byte-aligned `AlignedVec<T>` buffers
  (`Storage` is a typed enum with a zero-initialised allocation), plus shape,
  element strides, element offset, dtype and device on `Tensor`. `Arc::make_mut`
  gives copy-on-write for in-place fills. Per-thread scratch buffers for
  transpose tiles are pooled (`pool_stats()`, `reset_pool_stats()`); alignment
  remainder is observable (`alignment_remainder()`).
- **Devices:** `Device::Cpu` is the only usable device. `Device::parse("cuda")`
  and `Tensor::to_device(Device::Cuda(_))` consult `probe_cuda()` and fail with
  `TensorError::UnsupportedDevice` in this build (§4).
- **Views and layout:** `transpose`, `t`, `permute`, `slice`, `narrow`,
  `select`, `unsqueeze`, `squeeze` and `broadcast_to` return zero-copy views
  sharing `Arc<Storage>`; `reshape` is a view when contiguous and a copy
  otherwise; `contiguous()` materialises only non-contiguous tensors;
  `clone_data()` copies. Example 01 shows a transpose view with strides
  `(1, 3)` and `contiguous: False`.
- **Broadcasting:** right-aligned NumPy rules (`broadcast_shape`) for binary
  elementwise ops with zero-stride expansion; gradients of broadcast operations
  are reduced back with `nyx_autograd::unbroadcast`.
- **Operators (`ops.rs`, `nn_ops.rs`):** add/sub/mul/div/pow/maximum/minimum,
  comparisons, scalar variants, matmul, batched matmul, dot, reductions
  sum/mean/min/max/prod/argmax over all elements or one axis (with keepdim),
  exp/log/sqrt/abs/clamp, sigmoid/tanh/ReLU/LeakyReLU/GELU (exact and tanh
  approximation)/SiLU, softmax, log-softmax, LayerNorm, RMSNorm, BatchNorm,
  embedding gather, concat/stack/split, conv2d (stride, padding, dilation,
  groups, bias), pool2d (max/average), `allclose`, `max_abs_diff`, `dot_flat`.
- **CPU kernels:** `cpu::detect_cpu()` uses `is_x86_feature_detected!` and
  selects a runtime **AVX1 f32** path when available (no `target-cpu=native`,
  no FMA contraction — the AVX1 dot uses separate multiply/add so rounding
  matches the scalar loop on this host); scalar reference kernels exist for
  every operation; non-x86 builds use scalar code. Large matmuls split rows
  across `available_parallelism()` threads via scoped threads. The reference
  host reports `avx1-runtime`, SSE2/SSE4.1/SSE4.2/AVX true, AVX2/FMA false.
- **Numerical approach:** softmax/log-softmax subtract the row maximum;
  LayerNorm/RMSNorm/cross-entropy accumulate statistics in f64; no hidden
  downcasts.

**Limitations:** AVX2/AVX-512/NEON/FMA kernels do not exist; several kernels
convert through f64 per element; there is no BLAS/LAPACK integration; F16/BF16
compute is emulated via f32; the engine loses to OpenBLAS on all 8 measured
kernel rows (§11).

---

## 3. Autograd

Source: `crates/nyx_autograd/src/{lib,ops}.rs` (about 2,250 lines); tests:
`crates/nyx_autograd/tests/autograd_tests.rs` (13 test functions); example 02.

- **Graph model:** `Var` holds `Tensor` data, a `requires_grad` flag, an
  optional operation name and parent edges (implicit reverse-mode tape built
  during forward execution). `Var::new(data, requires_grad)`, `leaf`,
  `leaf_requires_grad`, `data()`, `shape()`, `numel()`, `dtype()`, `device()`,
  `requires_grad()`, `set_requires_grad()`, `requires_grad_()`, `set_data()`,
  `set_data_unchecked()`.
- **Gradients and lifetime:** each variable has optional gradient storage:
  `grad()`, `set_grad()`, `accumulate_grad()`, `zero_grad()`, `retain_grad()`,
  `is_leaf()`, `op_name()`, `node_info()`. Gradients accumulate across
  `backward()` calls until `zero_grad()`/`set_grad(None)`. `backward()` on a
  non-scalar seeds with ones; `backward()` on a variable that does not require
  grad is an error (`AutogradError`); `backward_from(seed)` accepts an explicit
  seed. Non-leaf `.grad` is retained only with `retain_grad()` (example 02
  prints `hidden.grad: [2.0, 2.0]`).
- **No-grad:** `no_grad()` returns a guard restoring the previous state;
  `with_no_grad(closure)` wraps a region; `is_grad_enabled()` reports the
  thread-local state. Operations inside a no-grad region produce constants
  that do not track history (example 02: `requires_grad = False`, `p.is_leaf =
  True`).
- **Differentiable operations:** add/sub/mul/div/pow (var-var and scalar
  variants), neg/abs/clamp/sqrt/exp/log, relu/leaky_relu/gelu/sigmoid/tanh/silu,
  softmax/log_softmax, matmul/dot, sum/mean/max over all elements or one axis
  (keepdim), maximum, reshape/transpose/t/permute/unsqueeze/squeeze/
  broadcast_to, slice/select/narrow/split/concat/stack, embedding, layer_norm,
  rms_norm, batch_norm, conv2d, pool2d, dropout (mask), nll_weights/nll_loss/
  cross_entropy, vstack. `unbroadcast` reduces broadcast gradients to input
  shape.
- **Verification:** analytic reference checks and central finite differences
  in `autograd_tests.rs`; example 02 reports finite-difference maximum error
  `8.4e-09` / `5.1e-09` for a composite function and 9/9 sampled MLP parameter
  checks pass; accumulation (`[24.0, -36.0]` after three backwards) matches
  the expected sum.

**Limitations:** first-order gradients only (no `create_graph`/double
backward, no Hessian-vector products); `backward()` on non-scalar seeds ones
(no `grad_outputs` argument except `backward_from`); no gradient checkpointing;
CPU float32/float64 only; in-place mutation of tensors used in a graph is not
tracked (use `set_data` on leaves before/after steps as the optimisers do).

---

## 4. CPU and GPU status

**CPU — implemented and benchmarked.** The CPU backend is the only compiled
and tested backend. It provides runtime CPU feature detection (SSE2, SSE4.1,
SSE4.2, AVX, AVX2, FMA, NEON probes), runtime dispatch to AVX1 f32 kernels
with scalar fallback, 64-byte-aligned zero-initialised buffers, pooled scratch
buffers, and multithreaded row-partitioned large matmuls
(`available_parallelism()`). `CpuInfo`, `probe_cuda()`, `pool_stats()` and
`reset_pool_stats()` are public Rust APIs and exposed to NYXO (`cpu_info`,
`cuda_available`). Measured CPU results are in §11: matmul 512x512 f32
26.48 GFLOP/s (10.14 ms), transformer block 6.30 GFLOP/s (69.21 ms), and
losses against NumPy/OpenBLAS on every matched kernel row.

**Host hardware/toolchain audit (2026-12-27):**

| Probe | Result |
|---|---|
| CPU | Intel Core i7-3770 (Ivy Bridge), 4 cores / 8 logical CPUs, 3.40 GHz |
| CPU features (Rust detection) | SSE2, SSE4.1, SSE4.2, AVX; **no AVX2, no FMA** |
| RAM | 16 GB |
| OS | Windows 10 Pro, x86_64 |
| Discrete GPU | NVIDIA GeForce GT 730 (legacy Kepler-class) |
| CUDA toolchain | `nvcc`, `nvidia-smi`, CUDA runtime/driver import library, NVRTC: **not present on PATH** |
| Other GPU APIs | `cl`/OpenCL ICD, `vulkaninfo`: not present |
| Rust | rustc/cargo 1.101.0, `x86_64-pc-windows-gnu` target |
| Offline Cargo registry | only `num-bigint`, `num-integer`, `num-traits`, `autocfg` + workspace crates |
| Python reference | Python 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0; no PyTorch/ONNX Runtime/Safetensors/GGUF/tokenizers/SciPy/JAX |

**GPU — explicitly unavailable (not compiled, not tested).** ADR-0011 records
the decision: a future CUDA backend would be a Cargo feature that dynamically
loads the driver API, compiles/loads kernels, uses RAII staging with surfaced
errors, and rejects mixed-device operations unless an explicit copy is
requested. In this build `probe_cuda()` returns `available: false` with the
reason `"CUDA backend is not compiled into this build (no CUDA runtime
linked)"`; `Device::parse("cuda")`, `Tensor.to_device("cuda")` and
`Graph.set_device("cuda")`/`CompiledGraph.compile()` raise explicit errors
(verified in tensor tests, the runtime error cases and example 07:
`cuda unavailable (explicit error): True`, graph device remains `cpu`).
`cuda_available` is recorded as `false` in every benchmark results file. There
are **no GPU benchmarks**, no CUDA kernels, no cuBLAS/cuDNN integration, and
no CPU-as-GPU substitution.

## 5. Neural network capabilities

Source: `crates/nyx_nn/src/` (8,103 lines: `layers.rs`, `optim.rs`,
`losses.rs`, `init.rs`, `data.rs`, `tokenizer.rs`, `train.rs`, `generate.rs`,
`transformer.rs`, `formats/`). Tests: 50 test functions across
`layers_test.rs` (9), `optim_losses_test.rs` (6), `train_test.rs` (7),
`tokenizer_test.rs` (5), `transformer_test.rs` (7), `generation_test.rs` (7),
`formats_test.rs` (9; listed under §interoperability). Runtime exposure:
`nyx_ai.nn`, `nyx_ai.optim`, `nyx_ai.losses`; example 03.

| Capability | Implemented in this change set | Verification |
|---|---|---|
| Layers | `Linear` (optional bias, rank-3 inputs, optional LoRA factors), `Embedding`, `LayerNorm`, `RmsNorm`, activation modules (`ReLU`, `Sigmoid`, `Tanh`, `SiLU`/`Swish`, `GELU`), `Dropout`, `Flatten`, `Conv2d`, `MaxPool2d`/`AvgPool2d`, `Rnn`, `Lstm`, `Sequential`, `Parameter`; `parameters()`, `forward()`, `state_dict()`, `load_state_dict()` | `layers_test.rs` compares forward and finite-difference/analytic gradients against hand-computed references; convolution/pooling vs hand-computed reference; recurrent outputs/gradients finite; dropout determinism/eval mode; initialisers bounds/seed/orthogonality |
| Parameters and initialisation | Named parameters sharing storage with modules; Xavier/Glorot, He, normal, uniform, orthogonal initialisers, deterministic given seed; `state_dict()` returns named tensors | `layers_test.rs`, `init.rs`; example 03 (`state_dict keys`, restored weights identical `True True`) |
| Forward/backprop | Modules take/return `Var`; mirror the `nyx_autograd` operations; gradients flow through Linear, norms, activations, dropout mask, Conv2d/pool2d, RNN/LSTM, Embedding (duplicate indices accumulate), transformer blocks | `layers_test.rs`, `transformer_test.rs`, `autograd_tests.rs` |
| Optimisers | `Sgd` (momentum, dampening, weight decay, Nesterov), `Adam`, `AdamW` (bias correction, decoupled weight decay), `clip_grad_norm`, `clip_grad_value`, freezing via `set_requires_grad`/`trainable`; optimiser state serialises to JSON for checkpoint/resume | `optim_losses_test.rs` closed-form SGD step, convergence, weight-decay difference, resume-matches-uninterrupted, clipping, frozen parameters |
| Losses | `mse_loss`, `l1_loss`, `cross_entropy_loss` (logits, ignore index, optional weights, mean/sum/none), `nll_loss`, `binary_cross_entropy_loss`, `bce_with_logits_loss`, `softmax_cross_entropy_loss`; `accuracy`, `perplexity` helpers | `optim_losses_test.rs` numerically stable references; runtime names verified in `.nyx` cases |
| LR schedules | Constant, warmup+constant, cosine with warmup + `min_lr_ratio`, step (gamma every N steps), linear with warmup | `optim_losses_test.rs` formula checks; `TrainConfig` JSON example 03 |
| Checkpoints / serialisation | `state_dict` + Safetensors save/load; `CausalLM.save(dir)`/`load(dir)` (config + Safetensors) with shape/dtype validation; `Trainer.save_checkpoint`/`load_checkpoint` store trainer state/config JSON + model weights; corrupted directories rejected | `formats_test.rs`, `transformer_test.rs` (`model_save_load_roundtrip_and_corruption_validation`), `train_test.rs` (`checkpoint_validation_rejects_corrupted_directories`), example 03/04 |
| Training examples | `examples/ai/03_neural_networks.nyx`: 1-D regression `Sequential(Linear, ReLU, Linear)` MSE 279.0093 → 0.0038 in 200 AdamW steps (converged); classifier cross-entropy loss 0.0025, accuracy 1.0; Embedding/Conv2d/AvgPool2d/RNN/LSTM shapes and grads; `TrainConfig` cosine schedule; Safetensors checkpoint restored | Executed with exit 0 (`examples/ai/README.md`) |

**Partial / absent (honest):** LoRA is a small adapter mechanism on `Linear`
(`apply_lora`, `merge_lora`, initial identity, merge equivalence tested); it is
not PEFT and there is no QLoRA or quantised training. `Embedding(padding_idx=0)`
stores `padding_idx` but does not zero that row during construction. Training
is f32 only. No fused optimiser kernels.

---

## 6. Transformer and LLM support

Source: `crates/nyx_nn/src/transformer.rs` (1,244 lines), `generate.rs` (390),
`tokenizer.rs` (783); runtime `crates/nyx_runtime/src/ai/nn.rs`; tests
`transformer_test.rs` (7), `generation_test.rs` (7), `tokenizer_test.rs` (5);
examples 04 and 08; benchmarks in §11.

- **Model:** `ModelConfig` (vocab size, hidden size, intermediate size, layers,
  query heads, KV heads for grouped-query attention, head dim derived, max
  sequence length, `rope_theta`, `use_rope`, `rms_norm` RMSNorm-vs-LayerNorm
  toggle, `tie_embeddings`, dropout, `eps`, `bias`, `activation` in
  gelu/gelu_tanh/relu/tanh/silu-SwiGLU, dtype) and `CausalLM`: token embedding,
  stacked pre-norm `TransformerBlock`s (RoPE rotary position cache, causal
  multi-head / grouped-query attention, FFN with GELU/SiLU/SwiGLU,
  RMSNorm or LayerNorm, residual connections), final norm, tied or untied LM
  head.
- **Positional / attention:** RoPE rotation formula, norm preservation and
  relative-position property tested (`rope_cache_rotation_formula_norm_and_relative_property`);
  causal mask blocks future tokens and batched forward matches single-sequence
  forward (`causal_mask_blocks_future_tokens_and_batch_matches_single`);
  GQA with `num_kv_heads` < `num_heads` (benchmark model: 4 query heads, 2 KV
  heads, head dim 32).
- **KV cache:** `KvCache` per-layer K/V reason: prompt prefill then single-token
  decode; incremental decoding matches full forward across architecture
  variants in `transformer_test.rs` and example 04; error paths (context limit,
  wrong batch/shape) tested; benchmark reports cached context scaling 8 → 60
  and KV-cache bytes.
- **Generation:** `GenerationConfig` + `generate` / `generate_greedy` and
  `CausalLM.generate*`: greedy (`temperature = 0`), temperature sampling,
  top-k, top-p (nucleus), repetition penalty, seeded sampling, stop sequences,
  EOS, `min_new_tokens`, streaming callback; `FinishReason` `Length`/`Eos`/
  `StopSequence`. Tests cover deterministic greedy text + streaming equality,
  seeded sampling reproducibility, filter behaviour, repetition-penalty
  argmax, EOS/min-new/stop sequences, context-limit errors, dropout model
  needing eval mode, and finite f32/f64 scores. No beam search.
- **Tokenizer interfaces:** `Tokenizer` byte-level (arbitrary UTF-8, empty
  input) and BPE trained on provided texts (`train_bpe`, deterministic merges,
  round-trip), special tokens atomic and round-trip, encode/decode, JSON
  save/load with malformed-input rejection; `Tokenizer.byte_level_with_special`
  and `add_special_tokens` exist. **Known limitation:** `to_json()`/`save()`
  omit dynamically added special tokens (re-add after loading; example 08
  does), and the schema is NYXO's own, not Hugging Face `tokenizer.json`.
- **Model loading/serialisation:** `CausalLM.save`/`load` and top-level
  `save_model`/`load_model` round-trip configs/weights via Safetensors with
  validation; `load_checkpoint` restores trainer state. No Hugging Face
  `from_pretrained`, no sharded checkpoint loader, no external LLM architecture
  loader. Benchmark model is 295,552 parameters (2 layers, D=128, FF=256, 4
  query heads, 2 KV heads, head dim 32, vocab 512, max_seq_len 64).
- **Measured model behaviour (NYXO-only, CPU, no_grad):** see §11 table —
  forward B=1×32 20.20 ms (1,584.2 tokens/s), B=4×32 61.96 ms (2,065.8
  tokens/s); prefill T=8/32/64 = 9.28/19.22/33.56 ms; decode step at ctx
  8/32/60 = 6.87/7.54/8.26 ms; 24-step KV decode 172.53 ms (7.19 ms/token,
  139.1 tokens/s); greedy 24 tokens from "the quick brown fox" 185.73 ms
  end-to-end, first-token latency 14.07 ms, decode 134.1 tokens/s, KV peak
  43,008 bytes, generated token id 245 repeated (randomly initialised model —
  a timing/mechanics benchmark, not a language-quality result).

**Absent:** CUDA/FlashAttention/paged attention/fused attention kernels,
long-context (>64 tokens) support or measurement, quantised inference
(apart from GGUF Q8_0 storage helpers), speculative decoding, beam search,
batch-continuous KV scheduling, real pretrained weights or a framework
baseline.

---

## 7. Training and inference workflow

Detailed reference: [`docs/ai/TRAINING.md`](TRAINING.md).

- **Data:** `CausalLmDataset` from token ids with fixed window, `collate_windows`,
  `DataLoader` (batch size, seeded shuffle, `drop_last`), `split_tokens`
  (deterministic train/val split with seed/fraction). In-memory slices; no
  streaming/map-style dataset.
- **Loop:** `Trainer::new(model, TrainConfig)`; `TrainConfig` holds
  `base_lr`, `weight_decay`, `max_grad_norm`, `grad_accum_steps`, schedule,
  `total_steps`, `log_every`, `checkpoint_every_steps`, batch/epoch fields,
  JSON round-trip with validation. Trainer supports gradient accumulation,
  gradient clipping, validation, metrics (per-batch and per-epoch loss,
  accuracy, grad norm, LR, perplexity helpers, tokens/s, samples/s, history),
  epoch and **mid-epoch** checkpoint/resume matching uninterrupted runs without
  repeating batches, and corrupted-checkpoint rejection.
- **Determinism:** seeded initialisers, seeded shuffle, seeded dropout masks;
  CPU kernels deterministic for identical shapes/thread counts. Tests:
  `training_reduces_loss_memorizes_corpus_and_is_deterministic`,
  `epoch_checkpoint_resume_matches_uninterrupted_run`,
  `mid_epoch_checkpoint_resumes_exactly_without_repeating_batches`.
- **Evidence of convergence:** example 03 (MSE 279.0093 → 0.0038 in 200 steps;
  classifier accuracy 1.0); unit tests train tiny models on synthetic tasks
  and a small corpus memorisation; example 04 trains a tiny randomly
  initialised GQA `CausalLM` on five sentences to exercise checkpoint/resume,
  KV-cache equivalence and deterministic sampling — it does not claim
  language quality.
- **Inference path:** forward/prefill/decode/generation under
  `with_no_grad`; first-token latency, decode speed and end-to-end speed
  measured separately (§11). No training throughput row exists in the
  permanent benchmark suite (training only has functional tests/examples).
- **Mixed precision, scaling, memory efficiency, quantisation:** **not
  implemented** — no AMP/autocast, no fp16/bf16 compute kernels (F16/BF16 are
  storage dtypes computed in f32), no loss scaling, no gradient checkpointing,
  no activation offloading, no quantised optimiser states, no distributed or
  data-parallel training. GGUF Q8_0 quantise/dequantise helpers exist for
  storage/interchange only.
- **Fine-tuning:** `apply_lora(rank, alpha, seed)` on `CausalLM` attention/MLP
  linears, freeze base weights via `set_lora_requires`/`trainable`, train
  adapters, `merge_lora()` for inference (tested for identity init, training
  and merge equivalence). No PEFT/QLoRA tooling.
- **What the numbers do not include:** process RSS/peak memory (only KV-cache
  bytes reported by the library plus parameter count), larger models/contexts,
  or comparison against PyTorch/transformers (not installed offline).

---

## 8. Agent architecture

Source: `crates/nyx_agents/src/` (7,142 lines across `agent.rs`, `tools.rs`,
`workflow.rs`, `provider.rs`, `message.rs`, `schema.rs`, `chunk.rs`, `data.rs`,
`embed.rs`, `vector.rs`, `retriever.rs`, `memory.rs`, `lib.rs`); runtime
wrapper `crates/nyx_runtime/src/ai/agents.rs`; detailed reference
[`docs/ai/AGENTS_AND_RAG.md`](AGENTS_AND_RAG.md); tests 47 across
`provider_tools_test.rs` (18), `agent_workflow_test.rs` (19) and
`rag_test.rs` (10), plus examples 05 and 06.

| Layer | Design as implemented |
|---|---|
| Messages | `Role` (System/User/Assistant/Tool), `Message` (role, content, tool calls, tool-call id, name), `ToolCall` (id, name, JSON arguments); OpenAI wire round-trip tested and malformed messages rejected |
| Providers | Provider-independent `Provider` trait (`name`, `complete`, optional `stream` via callback); `MockProvider` (scripted turns, stream chunking), `EchoProvider`, `OpenAiCompatibleProvider`/`OpenAIProvider` (OpenAI `/chat/completions` shape, `openai_request_json`, `parse_openai_response`); see §9 |
| Tools | `Tool` trait (`spec`, `call(CallContext, Json)`), `FnTool` adapter; built-in `ReadFileTool`, `WriteFileTool`, `ListDirTool`, `JsonQueryTool` (JSON pointer), `CalculatorTool`; `ToolRegistry` registration rules, duplicate/invalid names rejected, specs list; runtime `ToolRegistry.compute_tools()`/`file_tools()`/`register_tool` |
| Typed arguments / structured output | JSON-schema subset validation (`validate_schema`/`validate_arguments`: required fields, types, enums, nested objects/arrays, combinators, boolean schemas) before dispatch; workflow `ValidateOutput` steps and `output_schema` reject malformed results; `render_json` renders structured tool arguments. No provider-side `response_format` field exists |
| Permissions and sandboxing | Per-tool `ToolPolicy`: `enabled`, `allowed_capabilities` (Compute/ReadFiles/WriteFiles/Network), `requires_approval` via `ApprovalHandler`, `timeout_ms`, `max_calls` per run, `RetryPolicy` (attempts/backoff), `SandboxPolicy` (root dirs, writable, max bytes). File tools require a sandbox, canonicalise paths and reject escapes, unwritable writes and oversized payloads. **Application-level confinement, not OS/container isolation** |
| Safety/observability | `CallContext` carries call id, cancellation token, deadline/metadata; timeouts enforced around tool calls; cancellation is cooperative (boundaries/built-ins), not pre-emptive thread kill; audit log records tool, redacted arguments (keys like `api_key`, `password`, `secret`, `token`, `authorization`), outcome, duration, error; typed `AgentError` variants |
| Agent loop | `Agent` bundles name, system prompt, provider, model, registry, optional memory; defaults `max_steps` 8 provider calls, `max_tool_calls` 16, `max_history_messages` 50, provider retries/backoff. Loop: build messages (system, recalled memory, history, user) → provider call with retries → validate/authorise/execute tool calls within timeout/cancellation → append tool messages → repeat until final text. Returns output, steps, usage/token estimates, tool call records, audit; tool errors are returned to the model rather than crashing; step/tool budgets roll back atomically. Streaming `run_streaming` emits run/step/text-delta/tool-start/tool-finish/completion events; `run_with_options` accepts cancellation/deadline; conversation state snapshots save/load JSON |
| Workflows | `Workflow` ordered `Step`s: `Tool`, `Set`, `Template`, `Conditional`, `Sequence`, `Parallel` (scoped threads over copied variables, merge, conflicting writes disallowed), `Retry` (nested block, attempts/backoff), `HumanApproval`, `ValidateOutput`, `Function` (Rust closure, not serialisable), `Fail`. `WorkflowRunner` with approval handler, checkpoint path (atomic-write JSON), cancel/deadline, observer; `resume()`/`resume_from()` continue from recorded step without re-executing completed steps; JSON definition round-trip tested; sequential/conditional/parallel/retry/approval/checkpoint/resume/output-validation/cancellation all covered by tests and example 05 (outputs `a=10 b=ok` after resume, denial stops, retries and failed-output detection observed) |
| Memory | `MemoryStore` bounded entries with content/metadata/optional embedding; remember/recall (keyword overlap and/or cosine), returns `{entry, score}`; in-process only, no persistent backend; runtime example persists conversation around it |
| Security stance | No hardcoded credentials; model output treated as data (NYXO never `eval`s model text); tools explicitly registered by host; argument validation; redacted audit; limits documented above |

**Runtime wrapper scope:** the `.nyx` package exposes the main classes and
helpers listed in §1; some Rust-only constructs (custom `FnTool` closures with
typed Rust arguments, `ApprovalHandler` traits) are configured in NYXO via
JSON policies and constructor options instead of trait objects. Example 05
constructs a workflow dict with a `human_approval` step and runs it through
`WorkflowRunner(workflow, registry, approval=True)`; denial (`approval="deny"`)
stops the workflow with an exception. See `examples/ai/05_agents_tools.nyx`
for the exact working calls.

---

## 9. Provider compatibility

- **Implemented adapters:** `MockProvider` and `EchoProvider` (deterministic
  tests/diagnostics), and an **OpenAI-compatible** chat-completions adapter
  (`OpenAiCompatibleProvider`, runtime alias `OpenAIProvider` /
  `OpenAICompatibleProvider`). It builds and parses OpenAI-style
  `/chat/completions` JSON (`model`, `messages`, `tools`, `tool_choice`,
  `temperature`, `max_tokens`, `stop`) with tool calls. Because the provider
  takes a configurable `base_url`, any OpenAI-compatible server can in
  principle be targeted, but only its request/response shape has been
  tested — not any live service.
- **What was tested:** unit tests `openai_request_shape`,
  `message_openai_roundtrip`, and request/error paths against a **local HTTP
  fixture** (`openai_provider_roundtrip_over_http`,
  `openai_provider_http_errors_and_tool_calls`, `http_response_parsing_variants`).
  Streaming is exercised through the provider `stream` hook with
  `MockProvider`; example 05 measures 27 events from a 315-byte mock text.
- **What was not tested:** no live hosted provider request was made in this
  offline environment (OpenAI, Azure, Anthropic, Gemini, local llama.cpp/vLLM
  servers, etc.). There are no native Anthropic/Gemini/Bedrock adapters; those
  would require a new `Provider` implementation (and HTTPS transport).
- **Credentials:** API key is read from a named environment variable at call
  time (`with_api_key_env`), never hardcoded, never placed in request JSON,
  excluded from runtime introspection (`api_key_env` only), and sensitive keys
  are redacted in audit logs.
- **Transport limits:** the built-in `TcpHttpTransport` speaks plain `http://`
  only and rejects `https://` explicitly because the Rust standard library has
  no TLS. Real hosted HTTPS requires injecting a TLS-capable `HttpTransport`;
  timeouts apply to connect/read/write when configured. No proxy/retry-after/
  rate-limit header handling beyond documented error statuses and provider
  retry policy.
- **Structured tool calling and errors:** tool specs and JSON arguments are
  validated locally before dispatch; provider HTTP errors map to typed
  `ProviderError`/`AgentError` with status and body context; the agent retries
  provider failures under its retry/backoff limit; malformed tool-call JSON and
  missing fields are rejected visibly to the agent loop. Responses are not
  grammar-constrained by the provider; structured outputs are validated
  client-side by schemas/`ValidateOutput`.

---

## 10. Vector search and RAG

Source: `crates/nyx_agents/src/{chunk,data,embed,vector,retriever,memory}.rs`
(about 1,690 lines) + runtime helpers; detailed reference
[`docs/ai/AGENTS_AND_RAG.md`](AGENTS_AND_RAG.md); tests `rag_test.rs` (10,
including `memory_store_eviction_and_recall`); example 06; benchmarks in §11.

- **Data loading:** `Document { id, text, metadata }`; `documents_from_json`,
  JSON file loader, JSONL parser/streaming `DocumentStream`, CSV parser
  (quoted fields, typed columns, `parse_csv_records`, file variants),
  `preprocess_text`/`normalize_whitespace`, `batch_documents`; tests cover
  malformed CSV/JSON, quoting/escapes and preprocessing. No PDF/HTML/network
  loaders.
- **Chunking:** `Fixed { size_chars, overlap_chars }`, `Words { max_words,
  overlap_words }`, `Paragraphs { max_chars }` (packs paragraphs, hard-splits
  oversized), `Markdown { max_chars }` (headings, code fences kept intact);
  deterministic chunk ids (`chunk_key`), `chunk_documents` attaches doc
  metadata. Tests exercise all strategies including code-fence edge case.
- **Embeddings:** `Embedder` trait (`name`, `dim`, `embed`, `embed_batch`);
  built-in dependency-free deterministic `HashingEmbedder` (word/char n-gram
  hashing, L2 normalised). No learned embedding model is bundled; the trait is
  the extension point.
- **Vector index:** `VectorIndex` stores f32 vectors with JSON metadata;
  metrics `Cosine`, `Dot`, `Euclidean`; exact brute-force top-k
  (`search`, `search_batch`, ties broken by ascending id) with metadata filters
  (`Eq`, `Ne`, `In`, `Nin`, `Gt`, `Gte`, `Lt`, `Lte`, `Exists`, `Contains`,
  `And`/`Or`/`Not`); `add`, `upsert`, `remove`, `len`; mutation and validation
  paths (dimension mismatch, invalid ids/operations) tested. Score computed
  in f64 over stored f32 vectors. **O(n·d) brute force; no ANN index, no
  persistence, no external vector DB adapter** (the `Embedder`/filter design
  is the documented extension point).
- **Retriever and context:** `Retriever::new(embedder)`/`with_metric`; index
  documents (chunk → embed → store), `search(query, k, filter)` →
  `Retrieved { chunk, score }`, `remove_document`, `build_context(results,
  char_budget, ...)` → `RetrievalContext { text, sources, used_chars,
  truncated }` with bracketed source markers and a hard character budget.
  Tests cover indexing, search, removal, citations/budget/truncation.
- **Measured retrieval workload (NYXO-only, in-process, see §11):** 96 docs →
  480 chunks, `HashingEmbedder` dim 256, cosine top-5 search 0.277 ms
  (3,610.0 queries/s); `build_context` budget 900 → 624 chars in 0.295 ms
  (3,388.8 contexts/s); vector index 2048×128 top-10 unfiltered 1.269 ms
  (787.8 queries/s, top `doc-00001` score 1.0) and metadata-filtered 0.1945 ms
  (5,141.2 queries/s, top `doc-00011`). Matched Python/NumPy vector rows:
  NYXO loses both (ratios 0.161 and 0.456; Python computes float64 cosine on
  prebuilt arrays and pre-filters outside the timed region, so the filtered
  Python row is a lower bound that does less work than NYXO).

---

## Interoperability and model formats

Detailed reference: [`docs/ai/INTEROP.md`](INTEROP.md). Source:
`crates/nyx_nn/src/formats/{safetensors,gguf,onnx}.rs` (2,375 lines) plus
`tokenizer.rs`; tests `formats_test.rs` (9) and `tokenizer_test.rs` (5);
example 08. All readers validate magic/version, header bounds, shapes, dtypes,
payload sizes and offsets before returning tensors, and reject malformed or
hostile input (tests: `safetensors_rejects_malformed_and_hostile_inputs`,
`gguf_rejects_malformed_and_hostile_files`,
`onnx_validation_and_malformed_inputs`,
`json_deserialization_rejects_corrupt_graphs` for `nyx_aig`).

| Format | Read | Write | Execute | Validation status |
|---|---|---|---|---|
| **Safetensors** | yes, `F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL` (+`U32` where mapped) | yes | n/a | Own byte-exact round trips, all dtypes/layouts/files, malformed-input rejection. **Not** cross-checked with the Python `safetensors` package (not installed). Metadata header entries ignored/not emitted; index sharding unsupported |
| **GGUF v3** | metadata value types, `general.alignment`, F32/F16/BF16 tensors, Q8_0 (type 8) dequantisation to F32 | F32/F16/BF16 via high-level builder; `quantize_q8_0` produces 32-element blocks (1 f32 scale + 32 i8) consumed by `quantize_q8_0`/tensor APIs | n/a | Partial validated subset. Explicit errors for every other GGML quant type, unsupported version, truncation, duplicate names, misaligned offsets. **No real third-party GGUF file was loaded**; llama.cpp not installed |
| **ONNX** | subset protobuf `ModelProto`/`GraphProto` (IR version, opset import, inputs/outputs, initializers, nodes/attributes) | subset builder + `OnnxModel::mlp` | in-process `nyx_tensor` executor | Partial: ops `MatMul`, `Gemm`, `Add`, `Sub`, `Mul`, `Div`, `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `Reshape`, `Transpose`, `Constant`; dtypes F32/F64/I32/I64/Bool. `validate()` checks op support, names, cycles, initializer shapes. Rejects unsupported ops/attributes, dynamic/zero shapes, external data, control flow. **Not cross-checked with onnxruntime**; arbitrary PyTorch exports unsupported |
| **Tokenizer JSON** | own schema (byte-level or BPE vocab/merges/added tokens/EOS) | own schema | encode/decode | Round-trip tests; malformed input rejected. `to_json()` omits dynamically added special tokens; **not Hugging Face `tokenizer.json` compatible**; no SentencePiece/tiktoken loaders |
| **Hugging Face assets** | **no** | **no** | n/a | No `config.json` mapper, tokenizer loader, sharded `model.safetensors.index.json`, or `from_pretrained`; weight conversion from a real HF checkpoint was not attempted |

This section is deliberately conservative: passing NYXO's own round-trip and
self-consistency tests does **not** establish whole-format support. No
external format validator exists in the offline environment, and the report
does not claim ecosystem compatibility beyond these validated subsets.

---

## 11. AI benchmark results

Permanent suite: [`benchmarks/ai/`](../../benchmarks/ai/README.md); measured
tables and interpretation: [`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md);
methodology: [`docs/ai/BENCHMARKS.md`](BENCHMARKS.md); raw runs:
`benchmarks/ai/results/raw/run{1..3}_{nyxo,python}.json`; merged results:
`benchmarks/ai/results/{nyxo_ai_bench,python_numpy_bench}.json`,
`comparison.md`, `comparison.json`.

### Methodology summary

- **Harnesses:** Rust `nyx_ai_bench` (release, thin LTO, 1 codegen unit) links
  the workspace AI crates directly; `python_baseline.py` uses Python 3.14.7 +
  NumPy 2.5.2 + scipy-openblas 0.3.34.0.0 for the matched rows (stdlib `json`
  for JSON, pure-Python UTF-8 byte round trip for tokenization, float64 cosine
  over prebuilt arrays for vector search).
- **Fairness:** identical deterministic integer-only input/weight generator so
  f32 data is bit-identical; identical shapes, f32 compute precision, warmup
  and measured iteration counts. Python side:
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`; NYXO side:
  `available_parallelism()` = 8 threads for large matmuls, runtime AVX1
  kernels. This compares against an optimized established CPU backend, not
  naive Python loops.
- **Protocol:** each harness was run as **3 fresh independent processes**;
  `compare_results.py` takes the median per benchmark, verifies iteration
  counts matching and compares output fingerprints (`numel`, first element,
  float64 sum, float64 abs-sum) with tolerance
  `2e-4 * max(1, |a|, |b|) + 1e-5`, plus semantic checks (byte counts,
  round-trip text equality, top-1 ids/scores, token counts). Exit code 0; all
  12 matched rows PASS; worst fingerprint drift across the 3 runs = **0.0** on
  both sides.
- **Host:** Windows 10 Pro x86_64; Intel Core i7-3770 (4 cores / 8 logical
  CPUs, SSE2/SSE4.1/SSE4.2/AVX, **no AVX2/FMA**); 16 GB RAM; backend
  `avx1-runtime`. **`cuda_available = false`** with reason "CUDA backend is not
  compiled into this build (no CUDA runtime linked)". All numbers are CPU-only.
- **Rows:** 28 NYXO rows (9 numeric/tokenizer, 10 model-inference, 9
  agent/RAG/vector) and 12 matched Python rows.

### 11.1 Matched NYXO vs NumPy/OpenBLAS/CPython (CPU, medians)

`NumPy/NYXO time = python_median_ms / nyxo_median_ms`; values below 1.0 mean
NumPy/OpenBLAS/CPython is faster.

| Benchmark | Shape / workload | NYXO ms | NumPy ms | Ratio | Verify |
|---|---|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 512x512 @ 512x512 | 10.1384 | 2.1252 | 0.210 | PASS |
| `tensor.bmm.8x128x128_f32` | batch 8, 128x128 @ 128x128 | 15.0056 | 0.7578 | 0.050 | PASS |
| `tensor.softmax.256x1024_f32` | 256 rows × 1024 cols, axis -1 | 14.2285 | 2.8784 | 0.202 | PASS |
| `tensor.layernorm.256x512_f32` | 256 × 512, normalized_shape [512] | 2.6484 | 1.0704 | 0.404 | PASS |
| `tensor.embedding.8192x256_idx128x64_f32` | table 8192×256, indices 128×64 | 30.5549 | 2.3580 | 0.077 | PASS |
| `tensor.attention.4x4x128x64_f32` | B=4, H=4, S=128, D=64 | 50.6139 | 5.7040 | 0.113 | PASS |
| `tensor.mlp.128x512_2048_relu_f32` | batch 128, 512→2048→512, ReLU | 49.0920 | 5.5580 | 0.113 | PASS |
| `tensor.transformer_block.2x128x256_f32` | B=2, S=128, D=256, H=4, Dh=64, FF=1024 | 69.2110 | 9.4589 | 0.137 | PASS |
| `tokenizer.byte_level_encode_decode_240k` | 240,000 bytes → tokens → text | 366.3589 | 2.9161 | 0.008 | PASS |
| `agent.json.stringify_parse_512records` | 512 objects, 71,967 serialized bytes | 48.3595 | 2.7070 | 0.056 | PASS |
| `agent.vector_index.cosine_2048x128_top10` | 2048 vectors, dim 128, k=10, cosine | 1.2694 | 0.2049 | 0.161 | PASS |
| `agent.vector_index.cosine_2048x128_top10_filtered` | same, filter `group=3` | 0.1945 | 0.0886 | 0.456 | PASS |

**Result: NYXO wins 0 of 12 matched rows.** Tensor-kernel geometric-mean time
ratio **0.136** (NumPy/OpenBLAS faster by ~7.3x geometric mean); tokenizer/JSON/
vector geometric-mean ratio **0.076** (Python faster by ~13x geometric mean).
Closest rows: LayerNorm 0.404, filtered vector search 0.456 (Python filters
outside the timed region and does not clone metadata, so it does less work).
Largest losses: tokenizer 0.008, batched matmul 0.050, JSON 0.056, embedding
0.077.

Largest output differences against NumPy (all within tolerance): softmax sum
1.25e-6, LayerNorm abs-sum 3.69e-3 (of ~1,203), attention sum 6.88e-6, MLP sum
2.69e-3 (of ~662), transformer-block sum 7.09e-4 / abs-sum 8.04e-2.
Vector top-1 matches: `doc-00001` unfiltered (score 1.0), `doc-00011` filtered.

**NYXO derived kernel rates (medians):** matmul 26.48 GFLOP/s; batched matmul
2.24 GFLOP/s; softmax 70.28 ops/s; LayerNorm 377.59 ops/s; embedding gather
32.73 ops/s; attention 1.33 GFLOP/s; MLP 10.94 GFLOP/s; transformer block 6.30
GFLOP/s (436.2 MFLOP/iteration); tokenizer 0.655 MB/s round trip (655,095
tokens/s); JSON 1.49 MB/s round trip (20.7 round trips/s).

Why NYXO loses: `nyx_tensor` is dependency-free with runtime AVX1 f32 kernels
only (no AVX2/FMA, no BLAS/LAPACK, no cache blocking comparable to OpenBLAS),
per-element f64 conversions in several kernels, no SIMD JSON or tokenizer, and
single-threaded small-op paths; NumPy uses OpenBLAS Haswell-tuned
multithreaded assembly routines and CPython `json` is C-accelerated. The
losses are reported as losses, not hidden by changing workloads or precision.

### 11.2 Model-level inference (NYXO-only, CPU, f32, `with_no_grad`)

`nyx_nn::CausalLM`: 295,552 parameters, 2 layers, hidden 128, FF 256, 4 query
heads, 2 KV heads (GQA), head dim 32, vocab 512, max_seq_len 64, RoPE,
RMSNorm, GELU, tied embeddings, f32, seed 7. Randomly initialised: a
timing/mechanics benchmark, not quality. **No Python model baseline exists**
because PyTorch/transformers are not installed offline; these rows must not be
compared with PyTorch/GPU numbers from other setups.

| Row | Shape / setup | Median | Key metrics |
|---|---|---:|---|
| `model.forward.b1x32_f32` | B=1, S=32 | 20.20 ms | 1,584.2 tokens/s, 49.5 forwards/s, logits [1,32,512] |
| `model.forward.b4x32_f32` | B=4, S=32 | 61.96 ms | 2,065.8 tokens/s, 16.1 forwards/s, logits [4,32,512] |
| `model.prefill.t8_f32` | prompt T=8 | 9.28 ms | 862.0 tokens/s prefill |
| `model.prefill.t32_f32` | prompt T=32 | 19.22 ms | 1,665.2 tokens/s prefill |
| `model.prefill.t64_f32` | prompt T=64 | 33.56 ms | 1,906.8 tokens/s prefill |
| `model.decode_step.ctx8_f32` | cached ctx 8 + 1 step | 6.87 ms | 145.6 steps/s; KV cache 9,216 bytes |
| `model.decode_step.ctx32_f32` | cached ctx 32 + 1 step | 7.54 ms | 132.6 steps/s; KV cache 33,792 bytes |
| `model.decode_step.ctx60_f32` | cached ctx 60 + 1 step | 8.26 ms | 121.1 steps/s; KV cache 62,464 bytes |
| `model.kv_cache_decode.24steps_f32` | 4-token prefill + 24 single-token steps | 172.53 ms decode | 7.19 ms/token, 139.1 tokens/s; prefill avg 7.98 ms; final KV cache 28,672 bytes |
| `model.generate.greedy_24tok_f32` | prompt "the quick brown fox" (19 bytes), 24 new tokens | 185.73 ms end-to-end | first-token latency 14.07 ms; decode 134.1 tokens/s; end-to-end 129.2 tokens/s; KV peak 43,008 bytes; 24 generated tokens (`finish_reason=length`, id 245 repeated — random model) |

Observations: prefill scales super-linearly in T (9.28 → 19.22 → 33.56 ms for
T=8/32/64); per-token decode grows modestly with cached context (6.87 ms at
ctx 8 to 8.26 ms at ctx 60) because no fused attention kernel exists; batch
4×32 reaches 2,066 tokens/s vs 1,584 at 1×32 (~1.30x throughput for 4x tokens)
showing limited batch parallelism. Memory reported is KV-cache bytes from the
library plus static parameter count; process RSS is not measured. Prompt
processing (prefill) and generation (decode) are reported separately as
required. No training throughput row is benchmarked.

### 11.3 Agent, workflow and RAG workloads (NYXO-only, in-process, no network)

| Benchmark | Median | Derived metrics |
|---|---:|---|
| `agent.json.stringify_parse_512records` | 48.36 ms | 1.49 MB/s round trip, 20.7 round trips/s (also matched above) |
| `agent.tool_dispatch.add_sequential` | 2.538 µs/call | 393,980 calls/s (registry lookup, policy validation, closure call, audit) |
| `agent.tool_dispatch.add_concurrent_8threads` | 5.30 ms per 8,000-call batch | 1,508,267 calls/s wall (0.663 µs/call), 8 scoped threads sharing one `Arc<ToolRegistry>` |
| `agent.streaming.mock_text_315bytes` | 14.9 µs/run | 67,058 runs/s; 27 events/run (~1.81M events/s) via `MockProvider`, no network |
| `agent.workflow.parallel8_plus1` | 0.5795 ms | 1,725.6 workflows/s; 8 parallel + 1 sequential tool step (~15.5k tool steps/s) |
| `agent.vector_index.cosine_2048x128_top10` | 1.269 ms | 787.8 queries/s, top `doc-00001`, score 1.0 (matched above) |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.1945 ms | 5,141.2 queries/s, filter `group=3`, top `doc-00011` (matched above) |
| `agent.retriever.hashing256_search_top5` | 0.277 ms | 3,610.0 queries/s; 96 docs → 480 chunks; `HashingEmbedder` dim 256 + cosine |
| `agent.retriever.build_context_900chars` | 0.295 ms | 3,388.8 contexts/s; 624-char context with sources, budget 900 |

Agent notes: concurrent tool dispatch clears the audit log outside the timed
batch to keep audit size comparable; streaming/workflow rows use in-process
`MockProvider` and closure-backed tools so they measure orchestration overhead,
not provider HTTP latency or real file/network I/O. Peak process memory,
cold-start CLI latency, and multi-process contention are not measured.

---

## 12. General C++/Rust/CPython performance (frozen 0.1.0 evidence)

The AI work did not modify the 18-suite language benchmark, the frozen report
[`benchmarks/NYXO_PERFORMANCE_REPORT.md`](../../benchmarks/NYXO_PERFORMANCE_REPORT.md),
`release/nyxo.exe`, or `release/checksums.txt`. The following figures are the
authoritative 0.1.0 claims, restated verbatim in substance from that report:

| Comparison (18 canonical suites) | Default Tier 3 runtime | Native AOT (`nyxo build --aot`) |
|---|---|---|
| vs frozen original baseline | **10.009x** geomean speedup (17/18 faster; `file_io` 0.889x; same-session baseline 9.709x, 18/18 faster; range 0.889x–421.56x) | **182.27x** faster than default Tier 3; 1769.5x faster than same-session frozen base |
| vs CPython 3.14.7 | wins **4** (`fibonacci_recursive` 19.14x, `loops_nested` 1.53x, `integer_arithmetic` 1.41x, `branch_heavy` 1.24x), ties **1** (`set_ops` 1.00x), loses **13**; geomean **0.664x** (1.51x slower). Startup 5.12x/7.15x faster than CPython | wins **18/18**, geomean **121.012x** (range 2.28x–6,920.33x) |
| vs optimized C++ (audited best ordinary clang build per suite) | loses **18/18**, geomean **0.011x** | wins **18/18** in the 31-run authoritative set (1.03x–57.34x, geomean **2.023x**); 101-run confirmation: **18/18 NYXO WIN**, geomean **2.028x**, all paired-bootstrap 95% CI lower bounds > 1.0; thinnest `branch_heavy` 1.03x, CI [1.02, 1.03], AUC 0.871, permutation p = 0.0001, 88/101 paired repetitions faster |
| vs optimized Rust | loses **18/18**, geomean **0.012x** | wins **15/18**, geomean **2.217x**; loses 3: `branch_heavy` 0.95x, `object_alloc` 0.43x, `string_ops` 0.84x; no ties |

Caveats carried forward from the frozen report:

- The AOT `fibonacci_recursive` result (0.764 ms → 0.0028 ms, 0.0028 ms vs
  CPython) is **memoisation-assisted**; the report explains this explicitly
  and it is not presented as raw recursive speed.
- The default Tier 3 runtime is a bytecode VM with integer specialisation and
  a narrow pure-integer x86-64 JIT (no floats, strings, containers, classes,
  exceptions, cross-function calls, OSR/PGO); AOT covers the documented static
  subset (no generators/`async`, closures/lambdas, comprehensions,
  `try`/exceptions, slices, nested definitions, non-`time` imports,
  inheritance/decorators, default/kwargs), uses an arena that never frees,
  and has open-address dict iteration order.
- `release/nyxo.exe` remains the frozen binary with SHA-256
  `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`.
- **AI programs do not benefit from AOT:** `nyxo build --aot` rejects
  `import nyx_ai`; the AI stack runs on the tiered interpreter/VM and its
  Rust crates. The AOT-versus-C++/Rust wins therefore apply to ordinary NYXO
  programs in the AOT subset, not to `nyx_ai` tensor programs. Conversely,
  NYXO's AI tensor engine benchmarks measure the native Rust crates directly
  and are independent of language-tier overhead.
- `tools/gen/ucdiff.py`-style differential harnesses and `tools/diff_corpus.py`
  remain at their pre-existing results (see §14); two CPython 3.14 fixture-drift
  cases are pre-existing and unchanged by the AI work.

---

## 13. Numerical correctness

Correctness evidence comes from three independent layers: unit/reference tests
in each crate, finite-difference gradient checks, and cross-implementation
fingerprint verification against NumPy/OpenBLAS in the benchmark suite.

| Area | Evidence in this change set |
|---|---|
| **Stability** | `softmax_and_log_softmax_are_stable` (large-magnitude logits, row-max subtraction), `loss_functions_are_numerically_stable_and_match_references` (cross-entropy uses log-sum-exp / logits), LayerNorm/RMSNorm mean/variance accumulated in f64, `simplification_preserves_nan_and_dtype_semantics` and `numerical_stability_survives_optimization` in `nyx_aig` (optimiser must not fold/rewrite away NaN or change dtype), `generation_with_f64_model_and_full_float32_scores_are_finite`, recurrent outputs/gradients finite |
| **Precision / dtypes** | 11 dtypes with explicit `promote_dtype` lattice and explicit casts; `f16_bf16_roundtrip_and_edges` (round-to-nearest-even, F16/BF16 storage computed in f32); `integer_dtypes_do_not_go_through_float`; `dtype_behaviour_and_errors` in autograd; mixed f32/f64 model inference test; benchmark runs at f32 against NumPy f32 |
| **Gradients** | 13 autograd test functions compare analytic backward against central finite differences and hand-computed references for arithmetic/broadcasting, powers/unary, activations, softmax/log-softmax, general matmul, reductions, views/indexing, concat/stack/embedding, normalization, conv2d/pool2d, dropout/losses, accumulation/lifetime/no-grad. Example 02 reports finite-difference max error `8.4e-09` and `5.1e-09` for a composite function and 9/9 sampled MLP parameter checks passing; broadcast gradient accumulation gives `[24.0, -36.0]` after three backwards. Layer tests add layer-level finite-difference checks |
| **Reproducibility / determinism** | Seeded initialisers, shuffle, dropout masks, sampling; all 28 NYXO benchmark rows produced identical output fingerprints across 3 independent runs (0.0 drift); greedy generation deterministic across runs; `random_determinism_and_misc_ops`; training determinism test |
| **Convergence** | `training_reduces_loss_memorizes_corpus_and_is_deterministic`, optimiser convergence/closed-form tests, example 03 MSE 279.0093 → 0.0038 in 200 steps and classifier accuracy 1.0 |
| **Cross-implementation equivalence** | 12 matched rows vs NumPy 2.5.2/OpenBLAS: all PASS with documented tolerance `2e-4 * max(1, |a|, |b|) + 1e-5` on `(numel, first, float64 sum, float64 abs-sum)`; largest observed differences listed in §11.1 (e.g. softmax sum 1.25e-6, MLP sum 2.69e-3 of ~662, LayerNorm abs-sum 3.69e-3 of ~1,203) |
| **NaN/Inf and error isolation** | AIG optimiser NaN preservation test; invalid reshape/dtype/device/broadcast operations return typed errors; format readers reject malformed/hostile/truncated inputs; agent tool errors isolated and reported to the model; CUDA requests fail explicitly instead of falling back |
| **AVX1 vs scalar** | AVX1 f32 dot kernel uses separate multiply and add (no FMA contraction) so rounding matches the scalar loop on this host; `matmul_large_parallel_matches_reference` checks the multithreaded large matmul against the scalar reference; scalar kernels remain the reference and non-x86 fallback |

**What is not established (honest):**

- There is no formal ULP/error-bound proof for the kernels, and no exhaustive
  sweep of subnormals or extreme-exponent inputs beyond the named edge tests.
- **Mixed precision is not implemented**, so there is no AMP/loss-scaling
  accuracy or stability result to report; F16/BF16 are storage dtypes computed
  in f32 and never silently substituted for f32 training precision.
- No PyTorch/autograd or SciPy reference is installed offline; gradient checks
  rely on analytic hand-derived references and central finite differences.
- Long-training convergence at scale is not measured; convergence claims are
  limited to unit tests and tiny examples.
- Benchmark iteration counts are small (2 warmups + 5–8 measured iterations for
  the largest kernels); 3-run medians reduce scheduling noise but this is a
  short microbenchmark, not production profiling.
- Two pre-existing `diff_corpus.py` cases (`keyword_module`, `token_module`)
  reflect CPython 3.14 fixture drift relative to the stored `.expected` files;
  NYXO's outputs match the stored `.expected` files. They were not altered to
  hide anything and are unchanged by the AI work.

---

## 14. Test coverage and verification evidence

### 14.1 Workspace test suite

Command: `cargo test --offline --workspace` (rustc/cargo 1.101.0,
`x86_64-pc-windows-gnu`, 2026-12-27): **exit 0, 232 tests passed, 0 failed,
0 ignored** (doc-tests 0).

| Suite | Tests | Notes |
|---|---:|---|
| `nyx_tensor` (`tensor_tests.rs`) | 15 | dtypes, alignment, views, broadcasting, matmul/bmm, threaded large matmul vs scalar, softmax stability, norms, conv/pool, determinism |
| `nyx_autograd` (`autograd_tests.rs`) | 13 | arithmetic/broadcast, unary/powers, activations, softmax, matmul, reductions, views, concat/embedding, norms, conv/pool, dropout/losses, modes/accumulation/lifetime, dtype errors |
| `nyx_nn` | 50 | `layers_test` 9, `optim_losses_test` 6, `train_test` 7, `tokenizer_test` 5, `transformer_test` 7, `generation_test` 7, `formats_test` 9 |
| `nyx_agents` | 47 | `provider_tools_test` 18, `agent_workflow_test` 19, `rag_test` 10 |
| `nyx_aig` (`aig_test.rs`) | 27 | shape/dtype inference, validation, execution, folding, simplification + NaN semantics, CSE, fusion, dead elimination, MLP/transformer-block optimisation, stability under optimisation, CUDA error boundary, memory plan, kernel plan/cache, `CompiledGraph`, specialisation, JSON serialisation |
| `nyx_runtime` | 77 | 61 unit tests (existing runtime), `corpus` 5 (existing; runs 180 `.nyx` cases), `tiers` 1 (existing), `native_passes` 9 (6 existing + **3 AI regression tests**), `ai_runtime` 1 (**runs 7 `.nyx` AI cases byte-for-byte against `.expected`**) |
| `nyxo_cli` (`profile.rs`) | 3 | existing |
| `nyx_frontend`, `nyx_json` | 0 | library crates without test targets (JSON exercised through `nyx_nn`/`nyx_agents` tests) |
| **Total** | **232** | **Prior baseline was 76 tests; AI additions = 156** (152 AI-crate tests + 1 runtime harness covering 7 `.nyx` cases + 3 native-compiler regression tests) |

### 14.2 AI runtime `.nyx` cases

`crates/nyx_runtime/tests/ai_cases/` contains 7 programs with `.expected`
outputs: `01_tensors`, `02_autograd`, `03_nn`, `04_lm_formats`,
`05_agents_rag`, `06_graph`, `07_errors_edges`. The `ai_runtime` test runs the
real interpreter binary on each and compares stdout/exit byte-for-byte (also
verifies expected failure cases). All pass. Ordinary corpus tests are
unaffected.

### 14.3 Executable examples (`examples/ai/`)

All 8 `.nyx` programs exit 0 when run with the built debug CLI. Full outputs
and commands are in `examples/ai/README.md`; scratch files are written under
git-ignored `.tmp/nyxo_examples/`.

| Example | Verified highlights |
|---|---|
| `01_tensor_basics.nyx` | Strided transpose view `(3, 2)` strides `(1, 3)` non-contiguous; dtypes preserved; softmax row sums `[1.0, 1.0]`; `cuda available: False` with explicit-error note |
| `02_autograd_gradcheck.nyx` | Finite-difference max error `8.4e-09` / `5.1e-09`; 9/9 MLP sampled checks; accumulated grad `[24.0, -36.0]`; `no_grad`/`detach`/`retain_grad` behavior |
| `03_neural_networks.nyx` | Sequential model MSE `279.0093 -> 0.0038` in 200 steps; restored weights identical; classifier accuracy 1.0; embedding/conv+rnn/lstm shapes; TrainConfig JSON; Safetensors checkpoint restore |
| `04_transformer_lm.nyx` | Byte tokenizer vocab 256 (`hello, nyxo!` round-trip); BPE vocab 300, 11 tokens from 40 chars, round-trip True, eos 256; tiny `CausalLM` (13,944 params; vocab 256, hidden 24, 2 layers, 3 heads, head_dim 8, 18 tensors); causal mask preserved; 31 val sequences, train/val batches 43/8; epoch 1 train_loss 3.3324, val_loss 2.8865, 308.1 tokens/s, 19.3 samples/s; checkpoint restored epoch 2 (tokens 5,440, steps 86); resumed epoch produces 129 optimizer steps; save/load logits identical True; greedy 16 tokens (`fox runs the the`) first-token 9.73 ms, decode 162.9 tok/s, e2e 157.1 tok/s, KV 3,200 bytes; sampling deterministic by seed and differs for another seed; KV-cache prefill/step matches full forward True (512 bytes at seq 4) |
| `05_agents_tools.nyx` | Schema rejects missing field; compute tools `['calculate', 'json_query']`; calculate `50.0`; json_query `20`; 2-step agent output "The answer is 42." with tool call `42.0`, 3 audit entries; tool error isolated; 9 stream events (`run_started`, `step_started`, 6×`text_delta`, `completed`); 4 messages saved/restored; memory recall; sandbox write/read 26 bytes inside sandbox, escape raises `OSError`; `max_calls=1` raises `RuntimeError`; 8-step workflow vars `Invoice for Ada: 144.0 | tier: large | approved: True | parallel: audit email`; denial raises `OSError`; retry result `42.0`; checkpoint at step 1 resumed to `completed=True a=10 b=ok`; OpenAI-compatible adapter prints request URL `https://api.example.com/v1/chat/completions` (shape inspection only, no network); secret-like `api_key` redacted to `[REDACTED]` |
| `06_rag_vector_search.nyx` | 3 chunks for doc `d1`; `HashingEmbedder` dim 128 deterministic, unit norm; index 10 chunks cosine; retrieval scores `0.4041`, `0.5392`, `0.5272`; context sources `['d1','d1']`, 211 chars, `truncated: True`; add/remove/upsert/batch search; cosine top `[('a', 1.0), ('c', 0.9939)]`, filtered `['b']`; dot/euclidean rankings; CSV 4 records, JSONL streaming batches `['l1','l2']` + `['l3']`, loaded 3 records, batch sizes `[3, 1]` |
| `07_compiled_graph.nyx` | Optimise `17 -> 11` nodes (simplified 1, dead 1, fused 4, folded 0, changes 6); compiled 5 kernels, peak 184; output matches tensor reference `[[0.461, 0.539], [0.996, 0.004]]`; run stats 5 nodes executed, 1 fused node, peak_live 64; memory plan peak 184 vs naive 232 slots 7 saved 48 bytes; kernel plan classes include `cpu.elementwise.fused`, `cpu.elementwise.generic`, `cpu.matmul.f32.avx1`, `cpu.softmax.stable`; fusion/CSE `10 -> 6` (cse 1, fused_groups 1, fused 3) equivalent; static specialisation `5 -> 4` result `[12.0, 14.0, 16.0]`; JSON save/load 11 nodes equivalent; CUDA request raises explicit error (`True`), graph device stays `cpu` |
| `08_interop_formats.nyx` | Safetensors keys `linear.bias`/`linear.weight`/`lm_head.tied`, 276 bytes, round-trip + file reload True; GGUF v3 384 bytes, architecture `nyxo`, context 128, 2 tensors, weight match True, missing-tensor detection True, file reload True, f32 view shape `(2, 3)`; Q8_0 shape `(4, 32)`, 136 raw bytes, max abs error 0.0 on the constant block; ONNX opset 17, 4 nodes, 4 initializers, 515 bytes, graph equals tensor math `[[4.75], [0.0]]`, file reload True; tokenizer JSON vocab 259 both sides, `hello nyxo` round-trip True (special tokens re-registered after load) |

### 14.4 Regression and compatibility verification (run on 2026-12-27)

| Check | Command / scope | Result |
|---|---|---|
| Workspace tests | `cargo test --offline --workspace` | **232 passed, 0 failed** (exit 0) |
| Offline check | `cargo check --offline --workspace` | exit 0 |
| Formatting | rustfmt `--edition 2021 --check` on the 5 harness source files (`benchmarks/ai/harness/src/*.rs`) | exit 0 |
| NYXO corpus | `nyxo.exe test crates/nyx_runtime/tests/cases` | **180 cases, 0 failures** |
| Differential corpus | `python tools/diff_corpus.py --nyxo <debug nyxo.exe>` | **161/163 agree with CPython 3.14.7**; the 2 failures are the pre-existing fixture-drift cases `keyword_module` and `token_module` (`cpython_ok=False`, `nyxo_ok=True`, NYXO matches stored `.expected`); exit 1 as before the AI work |
| 20 differential harnesses | `python tools/gen/*diff.py` (base64, bigint, binascii, bisect, bytearray, cal, copy, dec, difflib, heapq, html, just, lookup, mro, norm, re, repr, struct, textwrap, uc) | **20/20 exit 0, 0 differences** (e.g. base64 470 cases, bytearray 195, difflib 333 cases/1,567 lines, html 3,380 cases, lookup 149,791 names, re 45,942 cases, struct 153 cases) |
| AOT checksum verification | Rebuilt all 18 canonical suites with `nyxo build --aot` (full llvm-mingw UCRT PATH) and compared interpreter vs AOT `CHECKSUM` for each | **18/18 match** (`bigint_arithmetic`, `branch_heavy`, `builtin_bulk`, `dict_ops`, `fibonacci_recursive`, `file_io`, `float_ops`, `function_calls`, `integer_arithmetic`, `list_ops`, `loops_nested`, `matrix_multiply`, `method_calls`, `object_alloc`, `primes_sieve`, `set_ops`, `sorting`, `string_ops`) |
| 8 AI examples | `nyxo.exe run examples/ai/*.nyx` | **8/8 exit 0** |
| Benchmark verification | `python benchmarks/ai/compare_results.py` | exit 0; 12/12 matched rows PASS; all verified; 0.0 fingerprint drift across 3 runs |
| VS Code extension | `tsc -p .`; `vsce package --allow-missing-repository` | compile exit 0; VSIX rebuilt (`nyxo-language-support-0.1.0.vsix` includes updated `out/extension.js`, `snippets/nyxo.json`, README, package.json) |
| Documentation validation | `python tools/validate_docs.py` | New docs/README/ADR/example links resolve; YAML/EBNF/traceability OK (`37 requirements, 16 artifacts, 11 gates`); Markdown files 502. All 413 broken-link errors are inside vendored `editors/vscode/node_modules/**` (pre-existing; 0 outside `node_modules`), alongside vendored markdown table warnings, pre-existing version-context warnings mentioning Python 3.14 (benchmark/report environment text) and one pre-existing legacy heading-numbering warning |

All checks were run sequentially; no concurrent cargo invocations. The frozen
release binary `release/nyxo.exe`, `release/checksums.txt`, historical
benchmark evidence and `benchmarks/NYXO_PERFORMANCE_REPORT.md` were not
modified or rebuilt.

### 14.5 Coverage gaps

No code-coverage instrumentation exists. Tests are functional and
reference-based, not exhaustive path coverage. Not covered by automation:
real GPU execution (unavailable), live LLM provider calls/network, external
format validators (not installed), OS-level sandboxing escape testing, very
long training or large-model convergence, fuzzing beyond named malformed-input
tests.

---

## 15. Known limitations

1. **GPU/CUDA is unavailable.** No CUDA backend, kernels, cuBLAS/cuDNN or GPU
   benchmarks exist in this build; `probe_cuda()` returns unavailable and
   `Device.parse("cuda")`, `Tensor.to_device("cuda")`, `Tensor.cuda()`,
   `Graph.set_device("cuda")`/`CompiledGraph.compile()` raise explicit errors.
   CPU is never silently substituted for GPU. The host also lacks a CUDA
   toolkit (`nvcc`/`nvidia-smi` absent, GT 730 legacy GPU).
2. **Tensor engine performance loses to NumPy/OpenBLAS on 0/12 matched rows**
   (tensor geomean ratio 0.136; tokenizer/JSON/vector geomean 0.076). Causes:
   AVX1-only runtime kernels (host lacks AVX2/FMA; no AVX2/AVX-512/NEON
   kernels), no BLAS/LAPACK, limited cache blocking, per-element f64
   conversions in several paths, no batching/fusion across eager ops outside
   `nyx_aig`, no SIMD JSON/tokenizer, no threaded small ops. Numbers are
   honest losses on the reference host.
3. **Native AOT does not support `import nyx_ai`.** The native compiler's AI
   additions are a semantics-preserving scalar CSE pass and analysis-only
   SSA→`nyx_aig` float-region planning (`NYXO_AI_PLAN=1` diagnostics); codegen
   still consumes original SSA. AOT performance claims apply to ordinary NYXO
   programs only, not to AI programs (which run on interpreter/VM + Rust
   crates).
4. **Training is f32-only and single-process.** No mixed precision/AMP,
   autocast, fp16/bf16 compute kernels, loss scaling, gradient checkpointing,
   activation offloading, distributed/data-parallel training, fused optimiser
   kernels, or streaming datasets. F16/BF16 are storage dtypes computed in f32.
5. **Fine-tuning is partial.** `Linear`/`CausalLM` LoRA adapters
   (`apply_lora`/`merge_lora`) exist and are tested for identity init, training
   and merge equivalence, but there is no PEFT integration, QLoRA, quantised
   training, or adapter format interoperability. GGUF Q8_0 quantise/dequantise
   helpers are storage/interchange only, not quantised inference/training.
   `Embedding(padding_idx=...)` does not zero the padded row at construction.
6. **Transformer/LLM scope is tiny and CPU-eager.** No pretrained weights, no
   Hugging Face `from_pretrained`, no FlashAttention/paged attention/fused
   kernels, no beam search, no speculative decoding, no continuous batching,
   no context lengths >64 measured, CPU-only; benchmark model is randomly
   initialised and its generated text is meaningless. No PyTorch/transformers
   model baseline exists (not installed offline). No training throughput
   benchmark row.
7. **Tokenizer limitations.** `Tokenizer.to_json()`/`save()` omit dynamically
   added special tokens (re-add after loading); schema is NYXO's own, not
   Hugging Face `tokenizer.json`; no SentencePiece/tiktoken/vocab-file
   loaders; BPE pretokenisation is word-level.
8. **Model formats are validated subsets, not externally validated.**
   Safetensors round-trips own files but ignored metadata/sharding and was not
   cross-checked with the `safetensors` package; GGUF v3 only F32/F16/BF16
   read/write + Q8_0 read/quantise, no real third-party GGUF loaded; ONNX only
   13 listed ops with static shapes and no onnxruntime/PyTorch export test;
   Hugging Face config/tokenizer/sharded assets unavailable. Passing own
   round-trip tests is not whole-format support.
9. **Agents/providers.** No live hosted-provider request was executed; only
   OpenAI-compatible request/response shape was tested (against fixtures/local
   HTTP). Built-in `TcpHttpTransport` is plain `http://` only (no TLS); HTTPS
   requires an injected TLS transport. No native Anthropic/Gemini adapters;
   no provider-side `response_format`/grammar-constrained structured outputs
   (validation is client-side). Streaming is tested via `MockProvider`, not a
   live SSE stream.
10. **Tool security is application-level.** Sandboxing is path
    canonicalisation/root confinement for built-in file tools, not an OS or
    container sandbox; cancellation is cooperative at tool/step boundaries,
    not pre-emptive thread kill; no memory/CPU quotas beyond timeouts/payload
    limits; workflow `Parallel` uses scoped threads, not distributed
    execution; `Step::Function` is Rust-only and not serialisable.
11. **RAG/vector search is exact brute force** O(n·d), in-process, no ANN
    index, no persistence, no external vector-database adapter, no PDF/HTML
    loaders, only a deterministic hashing embedder (no learned embeddings).
    Python filtered-vector comparison does less work (filters outside timed
    region, no metadata cloning).
12. **Benchmark scope limits.** No GPU rows, no PyTorch baseline, no process
    RSS/peak memory measurement (only KV-cache bytes + parameter count), small
    iteration counts for largest kernels, no multi-process contention, no
    cold-start CLI latency, no training-throughput rows, single host (noisy
    shared desktop).
13. **Pre-existing issues unchanged:** `tools/diff_corpus.py` 161/163
    (CPython 3.14 fixture drift in `keyword_module` and `token_module`; stored
    `.expected` preserved), narrow pure-integer JIT and documented AOT static
    subset limits, two rustfmt-diff files in the pre-existing runtime, licence
    unresolved, phase-0 integrated directives/PyTorch sidecar/package manager/
    LSP-DAP not implemented. `validate_docs.py` reports vendored
    `node_modules` markdown warnings and version-context warnings on new
    benchmark/report environment text.

---

## 16. Remaining engineering priorities

In priority order, with the evidence behind each:

1. **Tensor kernel performance (largest measurable gap: 0/12 wins).**
   Implement blocked/tiled SGEMM and AVX2/FMA kernels (with runtime dispatch
   and AVX1/scalar fallbacks), reduce per-element f64 conversions, fuse
   elementwise chains and attention steps, parallelise small/medium ops and
   embedding/normalisation, add SIMD fast paths for JSON and byte tokenisation.
   Success criterion: close the 7.3x tensor geomean gap to OpenBLAS and move
   matched rows to parity/win without losing output verification.
2. **CUDA backend behind an explicit Cargo feature (ADR-0011 design).**
   Dynamic driver loading, RAII allocations/streams with surfaced errors,
   kernel compilation/loading, CPU↔GPU explicit copies, rejection of mixed
   devices, and real GPU tests/benchmarks. Until then, keep the explicit
   unavailable boundary and never present CPU as GPU.
3. **Native AOT / JIT integration for `nyx_ai`.** Lower tensor graphs
   (`nyx_aig`) and elementwise/MLP regions to native code; make the existing
   analysis-only SSA float-region planning actionable without breaking
   ordinary `.nyx` semantics or the 18/18 AOT checksum/performance baseline.
4. **Training and memory efficiency.** Mixed precision/AMP with loss scaling
   where numerically justified, fused optimiser/attention kernels,
   memory-efficient/KV-paged attention, gradient checkpointing, quantised
   inference (building on GGUF Q8_0), PEFT/LoRA tooling, and larger-context
   benchmarks.
5. **Interoperability validation.** Add an environment with Python
   `safetensors`/`onnxruntime`/`gguf`/`tokenizers` and llama.cpp to
   cross-validate files, expand ONNX opset coverage, add GGUF Q4_K/Q6_K and
   real-model loading, and build Hugging Face config/tokenizer/sharded
   Safetensors support (subject to licensing). Keep strict magic/shape/dtype
   validation and report invalid files cleanly.
6. **Provider and agent production hardening.** TLS-capable `HttpTransport`
   (or pluggable adapter), live integration tests for OpenAI-compatible and
   other hosted/local providers, streaming SSE parsing, retry/rate-limit
   handling, persistent memory/store, external vector-DB adapter + ANN index,
   and an OS-level sandbox option. Preserve cooperative-cancellation and
   secret-redaction guarantees.
7. **Benchmark completeness.** Add PyTorch/transformers CPU and GPU baselines
   on identical weights/inputs/batch/context/precision, process RSS/peak
   memory, training throughput (tokens/s, samples/s with shapes/hardware),
   end-to-end CLI/VM overhead, and larger contexts/models.
8. **Test/CI and documentation hygiene.** Add CI for the new crates across
   Windows/Linux, fuzzing for formats/schemas/graph JSON, numerical error-bound
   tests (subnormals/extremes), and clearer separation of benchmark
   environment text from the docs validator's sidecar version-context check.
   Address the two pre-existing CPython 3.14 differential-corpus fixture drifts
   properly (by updating fixtures with review, never by altering NYXO output to
   mask a failure).
9. **Language/product roadmap (separate from the native stack).** If the
   original AI-first language vision is pursued further, resolve the Phase 0
   directive/PyTorch-sidecar decisions (ADR-0006, amended by ADR-0012) and add
   type/static analysis aids, package management, LSP/DAP, and a resolved
   project licence.

---

*End of report.*
