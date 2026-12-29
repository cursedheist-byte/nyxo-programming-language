# NYXO AI architecture

This document describes the native AI stack as implemented. It is an
implementation record, not a design aspiration: anything not listed here is
either in [STATUS.md](STATUS.md) as partial/unavailable or does not exist.

## Design constraints

1. **Offline, zero new external dependencies.** The workspace Cargo registry
   contains only `num-bigint`, `num-integer`, `num-traits` and `autocfg`, so
   every AI crate is pure Rust and depends only on workspace crates and `std`.
2. **CPU-first with honest device reporting.** `nyx_tensor` owns devices;
   CUDA is an explicit `CudaProbe`/`Device::Cuda` boundary that fails with
   `TensorError::UnsupportedDevice` when not compiled in (ADR-0011).
3. **One semantic path for ordinary code and tensors (Mission 5).** The AI
   crates are separate libraries, but the native compiler and `nyx_aig` share
   the `nyx_uir` typed SSA, optimiser and execution engines through explicit
   bridges (ADR-0027). The interpreter still routes `nyx_ai`/`nyxo.ai` calls
   into native payloads for objects tagged with native AI class markers.
4. **Everything claimed is tested.** Each crate has its own integration tests;
   the runtime has 12 byte-for-byte `.nyx` AI cases (Mission 4 adds
   `11_nyxo_four_line` and `12_nyxo_media`); Protocol 6.0
   (`benchmarks/ai/compare_results_m6.py`, Project Eternity) is the current
   protocol and validates numerical equivalence/parity for the 25 inherited
   UIR scalar, tensor, training and AIG rows (24 matched against the pinned
   manual Python/NumPy reference generator + 1 AOT NYXO-ONLY) plus
   protocol-declared self-checks; Protocol 5.0 (frozen pre-optimization
   baseline) and the historical 4.0/3.0/2.5 checks remain authoritative for
   their own rows. Independently produced format fixtures
   (`crates/nyx_nn/tests/fixtures/p4/`) validate the format readers.

## Crate map

| Crate | Source | Responsibility |
|---|---|---|
| `nyx_tensor` | `crates/nyx_tensor/src/{lib,cpu,ops,nn_ops}.rs` | Dtype/device/storage/views, runtime CPU detection, aligned buffers and pooling, AVX1/scalar kernels, elementwise/broadcast/matmul/reduction ops, NN primitives |
| `nyx_autograd` | `crates/nyx_autograd/src/{lib,ops,gradcheck}.rs` | `Var` (tensor + graph node), tape construction, reverse-mode backward, no-grad, public finite-difference `gradcheck` API |
| `nyx_json` | `crates/nyx_json/src/lib.rs` | Dependency-free JSON value/parser/serializer shared by NN formats, agents and benchmarks |
| `nyx_nn` | `crates/nyx_nn/src/` | Layers (incl. M4 `BatchNorm1d` and LoRA attach/merge on `Linear`), parameters/init, optimisers, losses (incl. M4 `cross_entropy_loss_smoothed`), schedules, tokenizer (HF BPE subset JSON), datasets/loader, trainer with checkpoint/resume, generation, transformer blocks (M4 `MultiHeadAttention`/GQA/`TransformerBlock` train paths), `CausalLM`, weight-only quantization (`quant.rs`), attention kernels (`attention.rs`), plain-tensor inference engine (`infer.rs`), Hugging Face config/state-dict/checkpoint interop (`hf.rs`), formats |
| `nyx_agents` | `crates/nyx_agents/src/` | Messages/roles, providers with retry/rate-limit/SSE streaming, built-in HTTP transport (WinHTTP HTTPS on Windows, plain TCP HTTP fallback), tools/policies/sandbox/audit/budgets/typed args, agent loop with bounded parallel tool batches, workflows/checkpoints, memory store, documents/chunking/embedding/vector index with persistence, HNSW ANN index, retriever/RAG |
| `nyx_media` | `crates/nyx_media/src/` | Dependency-free image/audio/video preprocessing: PNG/BMP/PPM/PGM decode, PNG/PPM encode, resize/crop/grayscale/tensor/patchify, WAV decode/encode, FFT/STFT/log-mel/MFCC, M4 uncompressed 24-bit RGB AVI encode/decode, temporal sampling and patch embedding (`video.rs`) |
| `nyx_data` | `crates/nyx_data/src/{value,column,csv,jsonl,table}.rs` | Dependency-free columnar data engine: typed columns with validity bits and a string arena, RFC 4180 CSV reader/writer with type inference, flat JSONL reader, filter, stable multi-key sort, hash group-by, hash join, deterministic split |
| `nyx_uir` | `crates/nyx_uir/src/{lib,ir,types,verify,eval,interp,opt,asm_x64,jit,strategy}.rs` | Mission 5 unified typed SSA IR (language values + tensors + metadata), verifier, reference semantics, SSA interpreter, coordinated scalar/tensor/cross-domain optimiser and memory plan, MASM x86-64 AOT backend, tiered x86-64 JIT (guards/deopt/cache), observable execution-strategy engine |
| `nyx_aig` | `crates/nyx_aig/src/{ir,opt,exec,plan,serialize,gpu,uir_bridge}.rs` | AI graph IR, shape/dtype inference, optimisation passes, compiled execution with stats, kernel selection/cache, memory planning, static specialisation, JSON serialisation, explicit OpenCL GPU execution of the f32 kernel subset (`GpuCompiledGraph`/`run_graph_gpu`, compile-time rejection of unsupported ops), Mission 5 lowering to UIR (`run_uir`, cached module, `NYXO_AIG_BACKEND=uir|unified`, `run_legacy` explicit) |
| `nyx_runtime::ai` | `crates/nyx_runtime/src/ai/{mod,tensor,nn,agents,graph}.rs`, `ai/nyxo/` | `nyx_ai` package bridge (native class objects, attribute/method/operator dispatch) and Mission 4 `nyxo.ai` high-level bridge (`mod.rs`, `spec.rs`, `dataset.rs`, `train.rs`, `device.rs`, `media.rs`) with a registered module surface and native payloads |
| `nyx_runtime::unified` + bridges | `crates/nyx_runtime/src/{unified.rs,native/uir_bridge.rs}` | Mission 5 source -> legacy IR -> UIR bridge, coverage/strategy/outcome reports, `run_with_strategy`, CLI support; AOT backend choice (`NYXO_AOT_BACKEND=uir` or no C compiler) |
| `nyx_ai_bench` | `benchmarks/ai/harness/` | Release benchmark binary used to produce `benchmarks/ai/results/` (Mission 5 rows in `m5.rs`) |

## Unified compiler and runtime (`nyx_uir`, Mission 5)

`nyx_uir` (10,006 source lines across 10 modules) is the single typed SSA
shared by the native pipeline, AOT, JIT and `nyx_aig` (ADR-0027). It is a
compiler IR and execution stack, not a wrapper around the legacy tensors:

- **Types and metadata (`types.rs`, `ir.rs`):** `Ty` covers `None`, `Bool`,
  `Int` (64-bit wrapping), `BigInt` (`num-bigint`), `Float32`, `Float64`,
  `Complex`, `Str`, `Bytes`, `List`, `Tuple`, `Dict`, `Set`, `Object`,
  `Function`, `Closure`, `Exception`, `Module`, `Tensor(TensorTy)` and `Any`.
  `TensorTy` carries dtype, shape, strides/layout, device (`UDevice::Cpu`,
  `Cuda(u32)`, `OpenCl(u32)`), ownership (`Owned`, `View`, `Borrowed`) and
  quantisation (`PerTensor`/`PerChannel`). Functions carry cached effect
  summaries, assumptions (`IntRange`, `Device`, `Aligned`, `PureFunction`) and
  an optional memory plan.
- **Instructions and control:** phi/conditional branches/loops, calls and
  indirect calls, recursion, traps/exceptions (`Throw`), `Free`, scalar
  arithmetic/comparisons/casts/builtins, containers, closures and objects, plus
  tensor ops: `TensorConst`, `Splat`, `MakeTensor`, `TensorToScalar`,
  `TensorBin`/`TensorUnary`/`TensorScalar`, `Clamp`, `FusedElementwise`,
  `MatMul`, views (`Reshape`, `Transpose`, `Permute`, `Flatten`, `Broadcast`),
  `Concat`, `Reduce`, `Softmax`, `LogSoftmax`, `LayerNorm`, `RmsNorm`,
  `Embedding`, `TensorCast`, `Quantize`, `Dequantize`, `DeviceTransfer`.
- **Verifier (`verify.rs`):** SSA dominance/use-before-def, CFG and phi
  integrity, type/shape inference checks, effect metadata freshness, tensor
  ownership/device/free rules and stale-metadata rejection.
- **Semantics and reference interpreter (`eval.rs`, `interp.rs`):** div/
  floor-div/mod traps on zero, float div/mod zero traps, negative integer
  exponent traps, shifts bounded 0..64, total numeric casts, exact BigInt, and
  tensor operations delegated to `nyx_tensor` kernels. The SSA interpreter is
  the reference execution engine for every supported op and records output and
  step counts.
- **Coordinated optimiser (`opt.rs`):** scalar constant folding/copy
  propagation/algebraic simplification/strength reduction, branch
  simplification and unreachable-block elimination, dominance-aware in-block
  CSE (const/cast/unary/comparison/binary only; float NaN constants skipped),
  dead-code elimination, tensor constant folding and view simplification,
  redundant device-transfer elimination, F64 non-quantised single-use
  elementwise region fusion (`FusedElementwise`), and liveness-based
  `plan_memory` with peak accounting. `OptReport` reports measured transform
  counts; the optimiser verifies input and output, compacts reachable blocks
  in BFS order and remaps phis and effects. Automatic fusion is restricted to
  F64 (F32 stays unfused to preserve rounding).
- **Standalone AOT (`asm_x64.rs`):** Windows x86-64 MASM (`ml64`) emission
  for a strict scalar subset (`Int`, `Bool`, `Float32`, `Float64`, `None`,
  constant strings; arithmetic, comparisons incl. NaN-correct flags, casts,
  phi/loops/recursion/calls, `Print`, `Abs`/`Min`/`Max`/`Sqrt`/`RangeCond`/
  `Assert`), linked with GNU `ld` and the Rust GNU toolchain's MinGW-w64 CRT
  into a console executable (no C compiler). Calling convention:
  `rcx` = argument array, `rdx` = return slot, `eax` = trap status; stack-slot
  SSA with parallel phi copies. BigInt, tensors, containers, closures,
  exceptions, non-scalar params/returns, dynamic values, I/O beyond constant
  `Print` and float `Mod` return explicit `Unsupported` errors - there is no
  interpreter fallback inside AOT output. `emit_masm` reports coverage without
  invoking `ml64`; `assemble_and_link` uses a unique scratch directory and
  cleans it up.
- **Tiered JIT (`jit.rs`):** compiles hot functions from the same verified,
  optimized UIR to MASM, links an export-only DLL with GNU `ld`, loads it with
  `LoadLibraryA`/`GetProcAddress` and calls
  `int64_t uir_jit_entry(int64_t argc, const int64_t* argv, int64_t* out)`.
  Calls below `hot_threshold` stay interpreted while profiled; optional
  argument specialisation guards argument bits before each native call and on
  mismatch deoptimises, invalidates the entry, resets the counter and
  reprofiles. The cache is bounded (default 16) and keyed per function
  (`{fn}#{engine}#generic|specialized`). Unsupported functions report
  `jit_unsupported_reason`; compile failures/evictions fall back to the
  interpreter and are counted; native traps are confirmed by the interpreter.
- **Strategy and coverage (`strategy.rs`, `nyx_runtime::unified`):**
  `StrategyEngine` classifies each function as `Interpreter`, `JitTiered`,
  `TensorInterpreter` or `AotCompiled` and returns an `ExecutionPlan` plus
  per-run decision/output/steps. Overrides `Auto/Interpreter/Jit/Tensor/Gpu/
  Aot` are honoured when valid; otherwise a visible fallback note is recorded
  and the valid CPU fallback runs (`Gpu` always notes UIR execution is
  CPU-only; `Aot` only selects a zero-argument scalar entry). `CoverageReport`
  reports source lines/bytes/functions, lowering coverage, legacy/UIR counts,
  optimiser counters, AOT support from `emit_masm`, instruction count and
  fallback text. CLI: `nyxo coverage <file> [--json]` and `nyxo strategy
  <file> [--override ...] [--run] [--json] [--specialize] [--hot N]
  [--no-native] [-o PATH]`.
- **Legacy native bridge (`native/uir_bridge.rs`):** two-phase liveness/type
  mapping of legacy SSA into UIR with cast insertion, explicit rejection of
  unsupported legacy constructs and BFS block compaction. Legacy range
  analysis marks unproven integer parameters as `Rep::Big`, which becomes
  `Ty::BigInt`; such functions are executed by the UIR interpreter and
  truthfully rejected by JIT/AOT, while zero-argument proven-64-bit functions
  JIT/AOT normally. `NYXO_AOT_BACKEND=uir` (or absence of a C compiler)
  routes the legacy `nyxo build --aot` pipeline through UIR/MASM; otherwise
  the existing C backend is retained. `NYXO_DUMP_UIR` prints the lowered UIR.

## Tensor engine (`nyx_tensor`)

- **Dtypes:** `F16`, `BF16`, `F32`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`,
  `U32`, `Bool`. Storage is a typed enum of 64-byte-aligned `AlignedVec<T>`
  buffers; casts are explicit, and integer conversion is checked/truncating as
  documented in `Storage::set_f64`/`float_to_int`.
- **Layout:** `Tensor` is `Arc<Storage>` + shape + element strides + element
  offset + dtype + device. `transpose`, `permute`, `slice`, `narrow`,
  `select`, `unsqueeze`, `squeeze` and `broadcast_to` return views that share
  storage (zero-copy); `reshape` returns a view only when contiguous, else a
  contiguous copy. `contiguous()` materialises only when needed.
  `clone_data()` copies; mutation goes through `Arc::make_mut`.
- **Broadcasting:** NumPy-style right-aligned broadcasting for binary ops
  (`broadcast_shape`), including zero-stride views for expanded dims.
- **Kernels:** `cpu::detect_cpu()` uses `is_x86_feature_detected!` and selects
  an AVX1 f32 path at runtime when AVX is present (no `target-cpu=native`,
  no FMA contraction); scalar reference implementations remain for every
  kernel. Large matmuls are split across `available_parallelism()` threads via
  scoped threads. Scratch buffers for transpose tiles are pooled per thread
  (`pool_stats()` / `reset_pool_stats()`). Other architectures and non-x86
  builds use the scalar path.
- **Ops:** add/sub/mul/div/pow/maximum/minimum, comparisons, matmul, batched
  matmul, dot, sum/mean/min/max/prod/argmax over all or one axis, softmax,
  log-softmax, ReLU/LeakyReLU/GELU (exact and tanh approximation)/SiLU/
  sigmoid/tanh, exp/log/sqrt/abs/clamp, LayerNorm, RMSNorm, BatchNorm
  (inference and batch statistics), embedding gather, concat/stack/split,
  conv2d (stride/padding/dilation/groups/bias), pool2d (max/avg),
  `allclose`/`max_abs_diff`.
- **Numerical stability:** softmax/log-softmax subtract the row maximum;
  LayerNorm/RMSNorm use f64 accumulation for mean/variance; cross-entropy takes
  logits and uses log-sum-exp. Reduced-precision inputs are upcast to f32 for
  computation and stored back with explicit rounding.

## Autograd (`nyx_autograd`)

- `Var` wraps `Tensor` data, `requires_grad`, and on non-leaf nodes the
  operation name and parent edges (an implicit reverse-mode tape built during
  forward execution). `Var::new(data, requires_grad)`, `leaf`, `data()`,
  `set_data()`, `requires_grad()`, `set_requires_grad()`.
- Gradients are stored per variable; `grad()`, `set_grad()`, `accumulate_grad()`,
  `zero_grad()`, `retain_grad()`, `backward()`, `backward_from(seed)`.
  `backward()` on a non-scalar seeds with ones; calling `backward()` when
  `requires_grad` is false raises an error. Gradients accumulate across calls
  until `zero_grad()`.
- `no_grad()` / `with_no_grad(f)` disable graph recording via a thread-local
  depth counter; `is_grad_enabled()` reports it.
- Differentiable operations cover arithmetic and scalar variants, powers,
  neg/abs/clamp/sqrt/exp/log, activations (ReLU, LeakyReLU, GELU, sigmoid,
  tanh, SiLU), softmax/log-softmax, matmul/dot, sum/mean/max over all or one
  axis, maximum, reshape/transpose/t/permute/unsqueeze/squeeze/broadcast_to/
  slice/select/narrow/split/concat/stack, embedding, layer_norm, rms_norm,
  batch_norm, conv2d, pool2d, dropout, NLL/cross-entropy. Broadcasting
  gradients are reduced back to the input shape (`unbroadcast`).
- **Public finite-difference checker (`gradcheck.rs`, ADR-0017):**
  `gradcheck(build, inputs, &GradCheckConfig)` compares analytic reverse-mode
  gradients against central differences `(f(x+eps) - f(x-eps)) / (2*eps)`
  computed under `no_grad`, element by element, against
  `|a - n| <= atol + rtol * max(|a|, |n|)`. `GradCheckConfig` presets:
  float64 `(eps 1e-6, atol 1e-5, rtol 1e-4)`, float32 `(1e-2, 2e-3, 2e-2)`;
  `for_dtype` accepts F32/F64 only; `max_elements_per_input` deterministically
  samples evenly spread elements. Output must be scalar with `requires_grad`;
  inputs must be F32/F64 floating leaves with `requires_grad`. Perturbed input
  data is restored and input gradients cleared unconditionally. `GradCheckReport`
  records `passed`, per-input checked/total/failed counts, `max_abs_error`,
  `max_rel_error`, the worst element and up to 32 failures, with `summary()`
  and `into_result()`. Builders must be deterministic (no stateful stochastic
  modules).
- Verified against finite differences and analytic references in
  `crates/nyx_autograd/tests/autograd_tests.rs`, `gradcheck_api_test.rs`,
  `crates/nyx_nn/tests/p5_training_test.rs` and example 02.

## Neural networks, transformer and training (`nyx_nn`)

- **Layers:** `Linear` (optional bias, LoRA factors), `Embedding`, `LayerNorm`,
  `RmsNorm`, activation modules, `Dropout`, `Flatten`, `Conv2d`, `Pool2d`,
  `Rnn`, `Lstm`, `Sequential`. Each exposes `parameters()` (mutable `Parameter`
  handles sharing storage with the module), `forward(&Var)`, `state_dict()`
  and `load_state_dict()`. Initialisers (Xavier/Glorot, He, normal, uniform)
  are deterministic given a seed.
- **Optimisers:** `Sgd` (momentum, dampening, weight decay, Nesterov),
  `Adam`, `AdamW` with bias correction, gradient clipping (`clip_grad_norm`)
  and learning-rate schedules (`LrSchedule`: constant, linear, cosine, warmup
  combinations) in `optim.rs`. Optimiser state serialises to JSON values for
  checkpointing.
- **Losses:** `mse_loss`, `cross_entropy` (logits, optional class weights and
  ignore index), `nll_loss`, `bce_loss`, `bce_with_logits_loss`.
- **Transformer:** `ModelConfig`, `RopeCache`, `KvCache`, `MultiHeadAttention`
  (causal mask, multi-head and grouped-query attention, RoPE), `FeedForward`
  (GELU/SiLU, SwiGLU), `TransformerBlock` (pre/post-norm, residuals),
  `CausalLM` (token embeddings, stacked blocks, final norm, tied or untied LM
  head, `forward_tokens`, `forward_cached`, `generate*`). `KvCache` stores per
  layer K/V for prompt prefill and single-token decode; cached and full forward
  are verified to agree in `transformer_test.rs` and example 04.
- **Generation:** `GenerationConfig` with `max_new_tokens`, `temperature`
  (0 = greedy), `top_k`, `top_p`, `repetition_penalty`, `seed`,
  `stop_sequences`, `eos_token_id`, `min_new_tokens`; `FinishReason`
  (`Length`, `Eos`, `StopSequence`); callback-based streaming and
  `generate_greedy`. See [TRAINING.md](TRAINING.md) for the trainer.
- **Trainer (`train.rs`, ADR-0017):** `Trainer::new(model, TrainConfig)`
  rejects models whose `ModelConfig.dtype != DType::F32` (mixed precision is
  not implemented or verified). Gradient accumulation scales each micro-batch
  group by its actual group length (`min(grad_accum_steps, remaining
  micro-batches)`), so a final partial group is a mean over its micro-batches
  and still triggers an optimiser step. Checkpoints write
  `model.safetensors`, `optimizer.safetensors`, `train_config.json` and
  `train_state.json`; `train_state.json` includes `dropout_state` as
  `{seed, counter}` decimal-string pairs per dropout site (two per block:
  attention, MLP). `CausalLM::dropout_state()/restore_dropout_state()` snapshot
  and restore per-site `(seed, counter)` values; `Dropout` and
  `MultiHeadAttention` expose seed/counter accessors. `load_checkpoint`
  restores weights, optimizer state, counters and dropout state (when
  present); legacy checkpoints without `dropout_state` load with a fresh mask
  sequence.
- **LoRA (`CausalLM::apply_lora`):** attaches adapters to the attention
  projections and MLP projections of every block, freezes token embeddings,
  norms and LM head, and leaves only adapter parameters trainable;
  `merge_lora()` folds adapters into base weights. Verified by finite
  differences in `p5_training_test.rs` and a Domain-B benchmark row.
- **Attention kernels (`attention.rs`):** `reference_attention` materialises
  the score matrix (GQA head mapping `h / (Hq/Hkv)`, scale `1/sqrt(D)`, causal
  bound `key_pos <= start_pos + query_pos`, softmax, `P @ V`);
  `fused_attention` is a single-pass CPU online-softmax kernel (row-parallel
  over the persistent pool, f32 only) computing the same result without
  materialising the `S x S` matrix. It is explicitly **not FlashAttention**
  (no GPU, tiling, vectorised exp or backward). See ADR-0016.
- **Weight-only quantization (`quant.rs`):** `QuantConfig { bits, granularity,
  symmetric }` with INT8/INT4, per-tensor/per-channel/group-N, symmetric or
  affine; packed storage (INT8 = 1 byte/weight + f32 scale(s)/zero point(s);
  INT4 = 2 nibbles/byte + one f32 scale per group); `Quantize`/`dequantize`
  with half-away-from-zero rounding and `quantized_matmul` (fused packed-weight
  dequantization + f32 accumulation). Weight-only: activations, biases, norms
  and KV cache stay f32; no integer-arithmetic GEMM.
- **Inference engine (`infer.rs`):** `CausalLMEngine` (alias
  `QuantizedCausalLM`) runs plain-tensor f32 or weight-quantized linear layers
  without autograd tape, with `fused_attention`, `InferKvCache`,
  `forward_tokens`, `prefill`/`forward_cached`, `generate_greedy`,
  `from_causal_lm`, `from_pretrained` and `from_hf_pretrained`. Embeddings,
  tied LM head and norms remain f32; weight accounting reports linear-only and
  f32-equivalent bytes.
- **Hugging Face interop (`hf.rs`):** `ModelConfig::from_hf_json/to_hf_json`
  and strict `hf_to_nyxo_state_dict`/`nyxo_to_hf_state_dict` plus
  `CausalLM::save_hf/load_hf` cover the Llama/Mistral subset (RMSNorm, RoPE,
  MHA/GQA, SwiGLU, tied/untied LM head); unsupported configs, sharded indexes
  and inconsistent tensor sets are explicit errors. See
  [INTEROP.md](INTEROP.md).

## Agents, workflows and RAG (`nyx_agents`)

See [AGENTS_AND_RAG.md](AGENTS_AND_RAG.md) for the detailed design. P6
hardening (ADR-0018) adds:

- **Transport (`provider.rs`, `winhttp.rs`):** `HttpTransport` with
  `post_json` and an incrementally streaming `post_json_stream`;
  `HttpResponse` carries lower-cased headers. `default_transport()` is
  `WinHttpTransport` on Windows and `TcpHttpTransport` elsewhere.
  `WinHttpTransport` loads `winhttp.dll` dynamically (`LoadLibraryW` /
  `GetProcAddress`, no new crate or import library), sends HTTPS with
  `WINHTTP_FLAG_SECURE`, requests TLS 1.2/1.3, rejects post-handshake
  security flags that are not secure or contain ignore-certificate bits, uses
  the system trust store, caches the session/connect handles for connection
  reuse, disables cookies, caps bodies (16 MiB default), decodes UTF-8
  incrementally and validates URLs/headers before any network I/O. Each
  exchange runs on a `nyxo-winhttp` worker thread; the caller enforces the
  total deadline and `CancellationToken` over a bounded `sync_channel(4)` of
  `Chunk`/`Done` messages. Aborting closes the request handle from the caller
  (`WinHttpCloseHandle`), unblocking synchronous WinHTTP calls; a drop guard
  closes the handle once. Certificate error codes map to a
  `Transport("TLS certificate validation failed for '<host>' ...")` message,
  12002 to `Timeout`, 12007/12029/12030 to resolve/connect transport errors
  and 12017 to `Cancelled`. `TcpHttpTransport` remains plain `http://` only.
- **Provider (`provider.rs`, `sse.rs`):** `ProviderRetryPolicy` (default one
  attempt; opt-in retries for 408/429/5xx/transport/timeout/transient with
  exponential backoff, capped `Retry-After`/`Retry-After-ms`, no retry on
  cancellation, 4xx or malformed success bodies), sliding-window `RateLimit`
  with interruptible waits, `AgentError::ProviderHttp { status, message }` for
  non-2xx, and `Provider::stream` over a real incrementally parsed SSE stream
  (`SseParser` handles LF/CRLF/CR across chunk boundaries, comments,
  multi-line data, `event`/`data`/`id`; `OpenAiStreamDecoder` handles
  `[DONE]`, error objects, model/usage, content deltas and fragmented tool
  calls). A non-SSE JSON body falls back to normal parsing; a
  `text/event-stream` response with no SSE events is an error.
- **Tools and agent loop (`tools.rs`, `agent.rs`):** `ToolArgs` typed
  accessors; run-correlated `AuditEntry`/`ToolEvent` records;
  `ToolRegistry` keeps run id, per-tool call counts and total calls in one
  `Mutex<BudgetState>` for atomic budget check-and-reserve;
  `execute_deferred` returns the event for deterministic emission.
  `AgentLimits::max_parallel_tools` (default 1) bounds concurrent calls from
  one assistant message; batches are capped by the remaining
  `max_tool_calls` budget and run on scoped threads, with events/audit/results
  emitted/processed in input order on the main thread; fatal errors are
  reported after the batch, rolling back the run while side effects, audit and
  emitted events remain.
- **Vector persistence and ANN (`vector.rs`, `ann.rs`):** `VectorIndex`
  `to_json`/`from_json`/`save`/`load` (`nyxo.vector_index.v1`, atomic writes,
  bit-exact f32 round-trip, strict validation). `AnnIndex` is a deterministic
  from-scratch HNSW graph (`AnnConfig { m: 16, ef_construction: 200,
  ef_search: 64, seed }`, SplitMix64 levels, diversity heuristic, bidirectional
  pruned links, tombstones, filters evaluated on collection, greedy + beam
  search, `(score desc, id asc)` tie-break) persisted as
  `nyxo.ann_index.v1` with strict graph validation and RNG continuation.
- **Runtime bridge (`crates/nyx_runtime/src/ai/agents.rs`):**
  `OpenAIProvider` accepts `retry_attempts`, `retry_base_backoff_ms`,
  `retry_max_backoff_ms`, `retry_max_retry_after_ms` and
  `rate_limit=[max_requests, window_ms]`; `Agent` exposes
  `max_parallel_tools` in its `limits` dict and a `limits()`/`get_limits()`
  getter. `AnnIndex`/vector persistence are not exposed to NYXO source yet
  (Rust API and benchmark harness only).

## Multimodal preprocessing (`nyx_media`, ADR-0019)

- **Images:** `decode_image` sniffs PNG/BMP/PPM by magic and delegates to
  `png::decode` (8-bit truecolour/greyscale/alpha and 1/2/4/8-bit
  greyscale/palette with tRNS; per-chunk CRC-32, Adler-32, full scanline
  unfiltering, own stored/fixed/dynamic-Huffman DEFLATE decoder), `bmp::decode`
  (24/32-bit BI_RGB) or `ppm::decode` (maxval 255, P6 RGB and P5 greyscale).
  `png::encode` emits filter-0 scanlines with stored-block zlib and CRC-32
  chunks; `ppm::encode` writes P6 (RGB) or P5 (greyscale). Ops: `resize_nearest`,
  `resize_bilinear` (half-pixel centres, clamp-to-edge, round half away from
  zero), `center_crop`, `to_rgb`, `to_grayscale` (Rec.601 fixed point),
  `to_tensor` `[C,H,W]` in `[0,1]`, `to_tensor_normalized`, `patchify`,
  `images_to_tensor`; `MAX_IMAGE_PIXELS = 100_000_000`.
- **Audio:** `wav::decode` for PCM 8/16/24/32-bit, IEEE float32/64 and
  `WAVE_FORMAT_EXTENSIBLE` (PCM/float subformats); `wav::encode_pcm16`,
  `to_mono`, `resample_linear`; `fft`/`stft_magnitude` (radix-2, symmetric
  Hann window, power spectrum), `mel_filterbank` (HTK), `log_mel_spectrogram`
  (`ln(max(E,1e-10))`), `dct_ii` (orthonormal) for MFCCs.
- **Video (Mission 4, `video.rs`):** uncompressed 24-bit RGB AVI encode/decode
  (`Video::new`, `encode_avi`, `decode_avi`, `decode_file`), `sample_temporal`
  (uniform temporal sampling), `to_tensor`/`from_tensor`, `patch_embedding`
  and `av_duration_delta` (`MAX_VIDEO_FRAMES = 200_000`); compressed video
  codecs are rejected. `nyxo.ai.video.embed` is temporal sampling plus patch
  embedding, not a learned audio-visual model.
- Unsupported codecs/formats (JPEG/WebP/GIF, 16-bit or interlaced PNG, ADPCM,
  MP3/FLAC/Opus, compressed video) return explicit
  `MediaError::Unsupported`. CPU-only, single-threaded. The Rust crate has no
  `nyx_ai` binding; Mission 4 exposes a subset through `nyxo.ai.vision`/
  `audio`/`video` (`crates/nyx_runtime/src/ai/nyxo/media.rs`), where
  `audio.transcribe` and `audio.speak` deliberately raise
  `NotImplementedError` (no ASR/TTS model).

## Columnar data engine (`nyx_data`, ADR-0020)

Dependency-free crate whose only dependency is `nyx_json`; all operations are
CPU-only, single-threaded and return `Result` with explicit `DataError`s.

- **Values and columns (`value.rs`, `column.rs`):** `Value { Null, Int(i64),
  Float(f64), Bool(bool), Str(String) }`, `DataType`, `CmpOp`. `Column` is
  `Int/Float/Bool { values, valid: Vec<bool> }` or `Str { data: Vec<u8>,
  offsets: Vec<u32>, valid: Vec<bool> }` (one byte arena per string column).
  Constructors `from_ints/from_opt_ints/from_floats/from_opt_floats/
  from_bools/from_opt_bools/from_strs/from_opt_strs`; `Table::get(row, col)`
  returns a `Value`, `column_at`, `schema_string`, `fingerprint_value`.
- **Filtering and sorting (`table.rs`):** `filter`/`filter_all` evaluate typed
  comparisons (`Eq/Ne/Lt/Le/Gt/Ge/IsNull/IsNotNull`); nulls compare false and
  passing rows keep input order. `sort_by` is stable, supports ascending and
  descending keys, always places nulls last, orders NaN after finite values
  and canonicalises `-0.0`/NaN key bits, then gathers all columns once into a
  new table.
- **Group-by:** hash aggregation on key cells (splitmix64 mixing, arena-string
  equality within buckets), emitted sorted ascending by key with nulls last.
  Output is key columns followed by `sum_*`/`mean_*`/`min_*`/`max_*`/`count_*`/
  `count_all`. Sum accepts Int/Float (empty/all-null group sum = 0), Mean
  returns Float, Min/Max keep the input numeric type, Count/CountAll return
  Int; all-null Mean/Min/Max are null.
- **Join:** `JoinType::Inner` and `JoinType::Left` hash joins on columns with
  identical data types; null keys match null keys. Output is the left columns
  plus the right non-key columns (duplicate names are an error); left order
  is preserved and multiple matches per left row follow right-row order.
- **CSV (`csv.rs`):** two-pass RFC 4180 parser: quoted fields, `""` escapes,
  embedded commas/newlines, CRLF/LF/CR, UTF-8 BOM strip, blank-line skip,
  unquoted empty = null, quoted empty = `""`, quoted numerics/booleans parsed
  by value, required non-empty unique header. Type inference per column is
  Int -> Float -> Bool -> Str with promotion (Int+Float = Float, otherwise
  Str) and special floats NaN/inf/-inf. Errors carry line numbers. `to_csv`
  quotes fields containing commas, quotes, newlines or edge spaces.
- **JSONL (`jsonl.rs`):** flat objects with scalar values only (nested
  objects/arrays rejected); missing keys become null; Int+Float coerces to
  Float, mixed types to Str; column order is the first-seen union of keys.
- **Split:** seeded Fisher-Yates (splitmix64) with fraction in (0,1) and
  `round(n * fraction)` train rows.
- **Not implemented:** Parquet/ORC/Avro/Arrow, out-of-core/streaming
  operators, multi-threaded execution, SQL, datetime/decimal/list dtypes,
  secondary indexes. No `nyx_ai` columnar binding exists; Mission 4's
  `nyxo.ai.Dataset` wraps CSV/JSON/JSONL loading (plus arrays/tensors/images/
  text) for training, not `filter`/`sort`/`group_by`/`join`.

## AI graph optimiser (`nyx_aig`)

- **IR:** `Graph` of `Node`s with typed inputs/outputs (`infer_node` computes
  shape and dtype), ops for elementwise binary/unary/scalar expressions,
  reductions, matmul, softmax, layer norm, embedding, reshape/transpose/
  concat/slice and constants.
- **Passes (`opt.rs`):** constant folding, algebraic simplification, common
  subexpression elimination, elementwise fusion into `ElemExpr` kernels
  (`cpu.elementwise.fused`), dead-node elimination, and `optimize()` which
  runs them in order and reports counts. `specialize(graph, feed)` bakes known
  input shapes/types.
- **Execution (`exec.rs`):** `Executor`/`run_graph` execute on `nyx_tensor`
  backing storage, dispatch fused elementwise expressions as single passes,
  and report per-node `ExecutionStats`.
- **Planning (`plan.rs`):** `select_kernel` chooses concrete implementations
  (e.g. `cpu.matmul.f32.avx1`, `cpu.softmax.stable`, `cpu.elementwise.fused`)
  from node op, dtype, layout and detected CPU; `KernelCache` memoises by
  `KernelKey`; `plan_memory` liveness-analyses buffers into reusable `BufferSlot`s;
  `CompiledGraph` ties validation, optimisation, planning, specialisation and
  cached execution together. Graphs serialise to/from JSON (`serialize.rs`).
- **Explicit OpenCL execution (`gpu.rs`, ADR-0021):** `GpuCompiledGraph`
  optimises with the GPU-safe passes (constant folding, simplification, CSE,
  dead-code elimination; no elementwise fusion), checks every live node at
  compile time and runs on a real `nyx_tensor::gpu` context. Supported f32
  subset: equal-shape add/sub/mul, relu/sigmoid/tanh/silu/gelu, scalar
  add/sub/mul, 2-D matmul, reduce-all sum/mean/max, last-axis softmax/
  log_softmax and affine LayerNorm with 1-D tail. Everything else fails with
  `AigError::UnsupportedOp` naming the node; there is no CPU fallback.
  `run()` takes host tensors (H2D/D2H counted in stats), `run_device()` takes
  and returns device-resident `GpuTensor`s. The interpreter exposes
  `Graph.compile_gpu()`, `Graph.run_gpu()`, `GpuCompiledGraph` (lazy context
  open, reusable) and the module helpers `run_graph_gpu`/`check_gpu_supported`;
  unsupported graphs raise `NotImplementedError`.
- **Unified UIR bridge (Mission 5, `uir_bridge.rs`, ADR-0027):** lowers every
  live AIG node to a UIR `main` with borrowed contiguous tensor parameters
  (`Device::Cuda(i)` maps to `UDevice::Cuda(i)`), checks inferred UIR
  shape/dtype against the AIG node, optimises and re-verifies. Mapped ops:
  `TensorConst`, binary/unary/scalar, `Clamp`, `FusedElementwise`, `MatMul`,
  `Reshape`, `Transpose`, `Permute`, `Flatten`, `Broadcast`, `Concat`,
  `Reduce`, `Softmax`, `LogSoftmax`, `LayerNorm`, `RmsNorm`, `Embedding`.
  `CompiledGraph::run_uir` executes the cached optimized UIR module;
  `run_graph`/`CompiledGraph::run` select it when `NYXO_AIG_BACKEND=uir` or
  `unified`, while the legacy executor stays the default without the switch
  and is available explicitly as `CompiledGraph::run_legacy`. Input
  validation, device errors, kernel cache and `last_stats` are preserved. In
  Protocol 6.0 all 8 AIG legacy/UIR pairs match bit-for-bit; UIR is faster on
  `fused_elementwise` (-60.40%) and `mlp_relu` (-17.21%), and slower on 6
  (matmul +46.62%, LayerNorm +6.49%, RMSNorm +5.45%, embedding +3.92%,
  attention +2.53%, softmax +0.53%); the UIR interpreter is CPU-only.

## Runtime bridge (`nyx_runtime::ai`)

`nyx_ai` is a native package: every exported class is registered with a
native constructor marker and its instances carry a Rust payload
(`Rc<dyn Any>`) in the interpreter's `Instance::native` field. The interpreter
routes attribute reads, method calls, operators and `str`/`repr` into
`crates/nyx_runtime/src/ai/{tensor,nn,agents,graph}.rs` when the instance has a
native payload; ordinary instances never enter that code. Errors from the
crates are mapped onto NYXO exceptions (`RuntimeError`/`TypeError`/`ValueError`
as appropriate), so `try/except` in NYXO code behaves normally. The package is
import-only (`import nyx_ai` or `from nyx_ai import ...`).

### High-level `nyxo.ai` bridge (Mission 4)

`nyxo.ai` is a second native module registered by
`crates/nyx_runtime/src/ai/nyxo/mod.rs` with 64 direct names and 17 submodules
(`tensor`, `autograd`, `nn`, `optim`, `losses`, `data`, `models`, `inference`,
`agents`, `vector`, `train`, `device`, `graph`, `formats`, `vision`, `audio`,
`video`). Its pieces:

- `spec.rs` validates construction specs for optimizers (`SGD`/`Adam`/`AdamW`),
  losses (`CrossEntropy`, `SoftmaxCrossEntropy`, `NLL`, `MSE`, `MAE`,
  `BCEWithLogits`, `BCE`, `Huber`, label smoothing validated 0..0.5), devices
  and model configs.
- `dataset.rs` builds `Dataset` objects (`from_csv`, `from_json`, `from_jsonl`,
  `from_arrays`, `from_tensor`, `from_images`, `from_text`; split, shuffle,
  normalize, take/head/tail, batch/batches, to_dict).
- `train.rs` implements `compile`, `fit` (validation, early stopping, schedulers,
  gradient clipping/accumulation, checkpoint/resume), `evaluate`, `predict`,
  `predict_classes`, `predict_proba`, `summary`, `save`/`load` of
  `nyxo.model.v1` checkpoints (magic `NYXOMOD1`, SHA-256 checked sections) and
  `save_checkpoint`/`load_checkpoint`; custom `ai.Model` checkpoint save/load
  and saving unmerged LoRA adapters raise explicit errors.
- `device.rs` exposes `device.best()` (here `cpu` only), device listing and
  explicit CUDA/OpenCL diagnostics; `media.rs` exposes `vision` image helpers,
  WAV/audio feature helpers and AVI video helpers, with `audio.transcribe` and
  `audio.speak` raising `NotImplementedError`.

A standard four-line workflow (`Sequential(...)`, `compile(...)`,
`Dataset.from_csv(...)`, `fit(...)`) runs entirely on the interpreter/VM (tier
3) and updates parameters for real; it is not supported by native AOT.
`nyxo ai check` performs lex/parse diagnostics plus string-based detection of
the workflow, not semantic AI analysis or graph capture.

Native AOT (`nyxo build --aot`) accepts a CPU-only `nyx_ai` subset through the
boxed C runtime (`NxV`/`NxTensor*`). `Var`/autograd, `nn`, `optim`, `losses`,
`formats`, `agents`, `data`, `graph` and the entire `nyxo.ai` module are
rejected by the AOT front end and run on the tiered interpreter/VM. See
ADR-0015 and ADR-0026.

## Native compiler integration

The native pipeline (`crates/nyx_runtime/src/native/`) has three AI-aware
components:

1. **`local_cse_pass` in `ai_opt.rs`:** merges duplicate *immutable scalar*
   SSA operations and constants within a basic block. It skips containers,
   membership tests, and `Unknown`/`Any` typed values; float constants are only
   merged when bitwise identical (including signed zero handling).
2. **SSA-to-`nyx_aig` float region planning:** straight-line pure float
   regions in a native module are extracted, lowered to a `nyx_aig::Graph`,
   optimised, and planned (kernels + memory) for diagnostics only. Codegen
   continues to consume the original SSA. Setting `NYXO_AI_PLAN=1` prints the
   `== ai plan:` summary during AOT builds.
3. **Tensor optimiser (`tensor_opt.rs`, ADR-0015):** `optimize_module` runs
   before scalar CSE and range analysis. Per function (up to 64 rounds) it
   builds an abstract value/use analysis, specialises device queries
   (`cuda_available`/`gpu_available` false, `.cpu()`/`to('cpu')` identity,
   reachable CUDA requests rejected), folds tensor introspection and
   shape-preserving methods, statically validates shapes/dtypes/indices against
   the runtime's rules, and fuses single-use f32 elementwise chains into
   `AiFused` stack-machine programs emitted as one C loop
   (`nx_ai_fused_f32`). Ordinary scalar identities are skipped for `Ty::Any`
   operands, and unary `-` on `Any` uses `nxv_neg` (fixing signed-zero parity).

Seven regression tests in `tests/native_passes.rs` cover CSE/planning and AOT
tensor lowering, folding, validation and fusion; `examples/ai/09_aot_tensors.nyx`
runs identically under the interpreter and AOT, and all 18 canonical AOT
benchmarks keep their pre-P3 checksums.

### Mission 5 UIR pipeline in the native compiler

The legacy native pipeline is retained (C backend when a C compiler is
available), and now also feeds the shared UIR stack:

1. **Lowering:** `lower_ir_to_uir` maps legacy SSA functions into `nyx_uir`
   with two-phase liveness/type analysis and explicit cast insertion; classes,
   methods, module globals, missing blocks, conflicting definitions, live
   `Undef` and unsupported types are rejected with explicit errors.
2. **Preparation:** `prepare_uir` verifies, optimizes, re-verifies and can
   return the `OptReport`; `NYXO_DUMP_UIR` dumps the resulting module.
3. **AOT:** when `NYXO_AOT_BACKEND=uir` is set or no C compiler is found,
   `nyxo build --aot` compiles through `nyx_uir::asm_x64` (MASM `ml64` +
   GNU `ld` + MinGW-w64 CRT). Unsupported programs return the combined
   explicit error; there is no silent interpreter fallback. If a C compiler is
   present and the variable is unset, the existing C backend is used.
4. **JIT:** `run_ir_via_uir_jit` executes the same lowered/optimized module
   through `nyx_uir::jit` with a configurable hot threshold and optional
   argument specialisation.
5. **Coverage and strategy:** `nyx_runtime::unified` and the CLI (`nyxo
   coverage`, `nyxo strategy`) report truthful lowering coverage, AOT support
   and errors, per-function strategy, overrides/fallback notes, captured
   output and step counts; the four-line `nyxo.ai` workflow remains
   interpreter/VM-only and is reported as not lowered.

Legacy range inference marks unproven integer parameters as `Rep::Big`; the
bridge consequently emits `Ty::BigInt` for parameterised source functions, so
those functions execute correctly in the UIR interpreter but are explicitly
ineligible for JIT/AOT. Zero-argument proven-64-bit functions compile and run
natively. This gap is documented, not hidden.

## Memory and lifetime management

- Tensors are reference counted through `Arc<Storage>`; views share storage
  and are materialised only when needed. Gradients live on `Var` nodes and are
  released when the graph (the last `Var` handle chain) is dropped;
  `zero_grad()`/`set_grad(None)` clears early.
- Cached graphs (`CompiledGraph`) pre-plan buffer slots and can reuse
  intermediate buffers across executions according to the liveness plan.
- UIR values carry explicit ownership (`Owned`, `View`, `Borrowed`); the
  verifier enforces free/release rules (views and borrowed handles are never
  freed, owned values are consumed by `Free` or returned). `plan_memory`
  computes liveness/interference over owned tensor values, reuses disjoint
  slots and records naive vs planned peak bytes on the function (`func.memory`).
  `FusedElementwise` regions and intermediate tensor values are backed by
  `nyx_tensor` buffers; UIR tensor execution is CPU-only.
- The runtime's ordinary value model (refcount + cycle collector) owns the
  native objects; dropping a `Var`/module/agent releases its Rust payload.

## What is not in this architecture

No CUDA/CuBLAS/cuDNN, no external BLAS/LAPACK, no embedded ONNX Runtime (ONNX
Runtime is used only as an external benchmark reference on the Python side),
no PyTorch interop, no distributed training, no FlashAttention kernel (only the
CPU online-softmax fused kernel), no integer-arithmetic quantized GEMM or
activation quantization, no quantisation-aware/quantized training, no
mixed-precision autocast/AMP, no paged attention and no sharded checkpoints.
CUDA is designed for in ADR-0011 and deliberately not claimed.

For GPU graph execution (ADR-0021): f32 subset only (no f64/f16, no
broadcasting, no fused elementwise OpenCL kernels, no reshape/transpose/concat/
reduce-axis/rms_norm/embedding kernels), no GPU autograd/training, no
quantized GPU kernels, no GPU memory planner beyond last-use release, and no
CUDA. On the reference GT 730 the kernel-level GEMM/attention rows are slower
than NYXO CPU (ADR-0014); no graph-execution speed claim is made.
For agents/RAG (ADR-0018): no TLS on non-Windows (the fallback transport is
plain HTTP only), no proxy authentication, client certificates, HTTP/2,
redirect following or chunked trailers, no hosted-LLM API test, no ANN SIMD
kernel/GPU/compaction/rebuild or external vector-database adapter, and no
runtime-bridge exposure of `AnnIndex` or `VectorIndex` persistence yet.
For multimodal (ADR-0019, Mission 4 video): no JPEG/WebP/GIF, 16-bit/interlaced
PNG, MP3/FLAC/Opus, compressed video, inverse STFT, windowed-sinc resampler,
ASR or TTS (`audio.transcribe`/`speak` raise `NotImplementedError`), and no
learned audio-visual model (`video.embed` is temporal sampling + patch
embedding). `nyx_media` has no `nyx_ai` binding; `nyxo.ai.vision/audio/video`
is the only runtime exposure. For data engineering (ADR-0020): no
Parquet/ORC/Arrow, streaming/out-of-core or multi-threaded data operators, SQL
layer or `nyx_ai`/`nyxo.ai` binding for `nyx_data`'s relational/table API
(`nyxo.ai.Dataset` only wraps data loading for training).
For `nyxo.ai` (ADR-0026): no native AOT support, no mixed precision/GPU
training/distributed execution, no custom `ai.Model` checkpoint save/load,
no automatic graph capture, and no real ASR/TTS. See [STATUS.md](STATUS.md),
ADR-0016, ADR-0018, ADR-0019, ADR-0020, ADR-0021 and ADR-0026.

For the Mission 5 unified stack (ADR-0027): AOT/JIT cover only the scalar UIR
subset described above (no BigInt, tensors, containers, closures, exceptions
or general I/O; float `Mod` unsupported; no interpreter fallback inside AOT
output; float-to-Int conversion uses `cvttsd2si`, which differs from Rust's
saturating cast for out-of-range values). The UIR interpreter is slower than
CPython on the measured scalar loops/BigInt workloads (Protocol 6.0:
`sum_loop` 51.238 vs 20.82185 ms, S = 0.4064; BigInt factorial 0.0266 vs
0.0062 ms, S = 0.2331) and executes tensors through `nyx_tensor` on the CPU
only. UIR has no GPU backend: `gpu` overrides record a CPU fallback; OpenCL
remains the separate f32 `nyx_tensor`/`nyx_aig` inference path and CUDA is
not compiled. Automatic fusion is limited to F64 non-quantised single-use
elementwise chains whose leaves are same-shape or scalar-broadcast;
Project Eternity's tiled vector-slot evaluator makes `elem_chain` fusion
27.75% faster than unfused (bit-identical), though both fused and unfused
rows still lose to NumPy. Switching AIG execution to UIR is faster on 2 of 8
workloads (`fused_elementwise`, `mlp_relu`) and slower on 6 in Protocol 6.0.
Training (`nyx_nn`/`nyx_autograd`, and `nyxo.ai`) does not lower to UIR;
`lowered_to_uir=false` is recorded in Protocol 5.0 and 6.0. Legacy range analysis
marks unproven integer parameters as `Rep::Big`, so parameterised source
functions are interpreter-only through the bridge.
