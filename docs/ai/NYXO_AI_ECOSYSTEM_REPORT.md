# NYXO AI Ecosystem Report — Mission 2: NYXO AI Engine 2.0

**Date:** 2026-12-28
**Repository:** `cursedheist-byte/nyxo-programming-language` (branch `main`,
remote `origin`)
**Frozen 0.1.0 baseline (untouched):** commit `bd7879d`; `release/nyxo.exe`
SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`;
historical 0.1.0 evidence, ADRs 0001–0010 and the canonical language
benchmarks remain at that commit and were never rebuilt, rewritten or removed.
**Milestone head documented here:** commit `2ac4f75` (P6 code/tests, benchmark
protocol 2.3 and docs/ADR-0018); this report is committed and pushed as its
direct child on `main`.

This report is written from the actual code, test runs and saved benchmark
results in this repository. Every number below was measured on the reference
host described in §21; anything not measured, not available or not installed
is labelled as such. The authoritative detailed results are in
[`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md); component
documents are in [`docs/ai/`](README.md) and architecture/decision records in
[`docs/adr/`](../adr/README.md).

---

## Executive summary

NYXO now has a **native, CPU-first AI stack** implemented as six
zero-external-dependency Rust workspace crates, a runtime bridge, a CPU-only
AOT tensor compiler path, a real OpenCL GPU kernel backend, and a permanent
manifest-backed benchmark suite:

| Crate | Role | Status |
|---|---|---|
| `nyx_tensor` | Storage, 11 dtypes, views/broadcasting, AVX1 + scalar CPU kernels, persistent thread pool, packed-B GEMM, OpenCL GPU module (`gpu`) | Implemented and tested; tensor rows 5/8 wins vs NumPy/OpenBLAS; GT 730 OpenCL backend works and every GPU row is CPU-verified |
| `nyx_autograd` | Reverse-mode autograd (`Var`, `backward`, `no_grad`) and public finite-difference `gradcheck` | Implemented and tested against finite differences and analytic references |
| `nyx_json` | Dependency-free JSON value/parser/serializer | Implemented; slower than CPython's C `json` (S = 0.056, reported as a loss) |
| `nyx_nn` | Layers, optimisers, losses, schedules, tokenizer, datasets, trainer, generation, transformer/`CausalLM`, weight-only quantization, fused attention, inference engine, HF interop, formats | Implemented and tested, f32 CPU only; validated format/interop subsets; module rows lose to ONNX Runtime, plain-tensor engine wins 2/3 matched rows |
| `nyx_agents` | Providers with retry/rate-limit/SSE streaming, built-in HTTP transport (WinHTTP HTTPS on Windows), tools/policies/sandbox/audit/budgets, bounded parallel tool batches, agent loop, workflows/checkpoints, memory, RAG/vector search, persistent `VectorIndex`, HNSW `AnnIndex` | Implemented and tested with local servers/fixtures; Windows HTTPS verified live against `https://httpbin.org/post`; no hosted LLM API request was executed |
| `nyx_aig` | Tensor graph IR, passes, kernel selection/cache, memory planning, compiled executor, JSON serialisation | Implemented and tested; CPU kernels only; also planned in the native compiler |

**Headline evidence (protocol 2.3, measured 2026-12-28 on the reference host):**

- **Tests:** `cargo test --offline --workspace` passes **340 tests, 0 failed,
  0 ignored** (48 tests added over the P5 total of 292: 12 `nyx_agents`
  in-crate unit tests and 36 P6 integration tests).
- **Executable evidence:** **10** `examples/ai/*.nyx` programs and **9**
  byte-exact runtime AI cases (`crates/nyx_runtime/tests/ai_cases/`), plus
  `09_aot_tensors.nyx` running under `nyxo build --aot`.
- **Benchmarks:** **66 protocol rows** = 54 CPU rows (29 matched against a
  reference + 25 NYXO-only) + 12 OpenCL GPU rows (NYXO-only); **37 NYXO-only
  rows** in total, never counted as wins or losses. `compare_results.py`
  exits 0: all 29 matched rows verify, all **14 protocol self-checks PASS**
  (4 P5 training, 2 quantized model, 8 P6), worst fingerprint drift 0.0,
  no missing measured/reference rows.
- **Matched results: 8 wins / 21 losses out of 29.** All 29 matched rows have
  Mann–Whitney U p < 0.0001 except `model.engine.generate.greedy_24tok_f32`
  (p = 0.0015, flagged *close* because 0.95 ≤ S ≤ 1.05).

| Domain (never combined into one score) | Matched rows | Wins | Losses | Geomean S | Geomean R_t | NYXO-only rows |
|---|---:|---:|---:|---:|---:|---:|
| A — numerical computing | 12 | 6 | 6 | 0.627 | 1.594 | 0 (plus 12 GPU rows) |
| B — machine-learning training | 0 | 0 | 0 | n/a | n/a | 9 |
| C — model inference | 13 | 2 | 11 | 0.294 | 3.406 | 3 (2 quantized model + SSE) |
| D — AI data infrastructure | 4 | 0 | 4 | 0.072 | 13.974 | 7 (2 retriever + 5 ANN) |
| E — agents/orchestration | 0 | 0 | 0 | n/a | n/a | 6 (4 prior + 2 tool-batch) |

What NYXO wins and what it loses, stated plainly:

- **Domain A:** tensor kernels win 5/8 (bmm 1.578, softmax 1.471, LayerNorm
  1.531, embedding 1.056, attention core 1.074) and lose 3/8 (matmul 0.878,
  MLP 0.679, transformer block 0.783). Weight-only quantized matmul loses
  all 3 rows badly (S = 0.117 / 0.082 / 0.054) to pre-dequantized OpenBLAS
  SGEMM; that row is **not equal work** and the loss is reported as measured.
  Fused CPU attention wins 1/1 (S = 3.801) against a materialised reference
  only and is **explicitly not FlashAttention**.
- **Domain C:** the module `CausalLM` loses all 10 rows (S = 0.143–0.273) to
  ONNX Runtime 1.30.0 CPU. The plain-tensor `CausalLMEngine` removes most of
  that overhead: `engine.forward` still loses (S = 0.512), while
  `engine.decode_step` at context 32 (S = 1.094) and greedy 24-token
  generation (S = 1.020, flagged close, p = 0.0015) win; all logits and 24
  greedy token ids are verified against ONNX Runtime.
- **Domain D:** NYXO loses all 4 matched rows to Python (tokenizer 0.008,
  JSON 0.056, exact vector search 0.155, filtered vector search 0.379),
  with the workload asymmetries disclosed in §21.
- **Domain B and E:** no external training or agent frameworks are installed;
  all 15 rows in those two domains are NYXO-only single-host measurements,
  including the new P5 gradcheck/LoRA/gradient-accumulation/checkpoint rows in
  Domain B and the P6 bounded tool-batch rows in Domain E (the P6 ANN and SSE
  rows are NYXO-only in Domains D and C and are covered in §21).
- **P6 NYXO-only highlights:** ANN top-10 search 0.0788 ms (12,690 q/s,
  recall@10 = 1.000 on the clustered benchmark data), filtered 0.0842 ms,
  batch32 2.721 ms, persistence roundtrip 48.392 ms (262,587 bytes, 0
  mismatches), 48 incremental mutations 13.469 ms (3,564 mutations/s); SSE
  decode 0.8164 ms (156,795 deltas/s, 0 mismatches); 8-call 2 ms-sleep tool
  batch 20.094 ms sequential vs 7.064 ms with 4 workers (2.84× wall-time
  reduction, 0 mismatches, sleep-bound scheduling test).
- **GPU:** the real OpenCL 1.1 backend on a GeForce GT 730 executes 18
  compiled kernels and 12 verified NYXO-only rows. Against NYXO's own CPU
  on identical workloads: softmax 7.001× faster kernel, LayerNorm 1.420×,
  GEMM 0.253× (slower), attention 0.134× (slower). No CUDA kernels exist.

---

## Deliverables and commit chain

The frozen 0.1.0 baseline (`bd7879d`) is untouched. Mission 1 delivered the
native AI stack (`d2c36e0`, `84f863f`, `ffd7ea2`, `280646d`, `78cfadd`,
`e76a526`, `7d855cb`, `f93254b`). Mission 2 added the following logical
commits on `main` (all pushed to `origin/main`):

| Stage | Commit | Contents |
|---|---|---|
| P1 | `280937d` | Persistent spin-then-park thread pool, packed-B tiled 4×16 AVX1 GEMM microkernel, batch-parallel BMM, native f32 kernels for binary/scalar/softmax/log-softmax/LayerNorm/RMSNorm/activations/embedding/contiguous |
| P2 | `8335acc` | Manifest-backed benchmark protocol v2: per-rep raw timings pooled over 3 runs, distribution-free CIs, Mann–Whitney U/Welch tests, five separate domains, 32 NYXO + 12 Python rows, `AI_BENCHMARK_MANIFEST.json`, MLP/CausalLM training rows |
| P3 | `c23ea8b`, `9507830` | Real dynamically loaded OpenCL 1.1 GPU backend with 18 kernels, events/profiling, buffer pool, verification, 12 GPU rows (ADR-0014); AOT `nyx_ai` tensor compiler integration with static validation, device/branch folding and f32 elementwise fusion (ADR-0015) |
| P4 | `f66e750`, `db2afbf`, `7b36007` | Weight-only INT8/INT4 quantization, fused CPU online-softmax attention, plain-tensor `CausalLMEngine`, Hugging Face Llama-subset interop, 101 independent format fixtures (ADR-0016); protocol 2.1 (quantized matmul/attention/model rows, ONNX Runtime 1.30.0 matched model reference, 58-row manifest); docs |
| P5 | `e368540`, `3530f49`, `b766538` | Public `nyx_autograd::gradcheck`, partial-group gradient-accumulation fix, exact dropout checkpoint resume, explicit F32-only trainer rejection (ADR-0017); protocol 2.2 (gradcheck/LoRA/grad-accum/checkpoint rows, 58 rows); docs |
| P6 | `f56f6a3`, `f7114a6`, `2ac4f75` | WinHTTP built-in HTTPS with OS certificate validation and worker-thread deadline/cancel, provider retry/`Retry-After`/rate limiting/SSE streaming, typed `ToolArgs`, run-correlated audit/events, atomic budgets, bounded parallel tool batches, `VectorIndex` persistence, from-scratch HNSW `AnnIndex`, runtime kwargs/`limits`, case `09_p6_agents.nyx` (ADR-0018); protocol 2.3 (66 rows, 8 P6 rows, 14 self-checks); regenerated results and docs |
| Report | this report | Final 22-section ecosystem report (repository copy plus byte-identical Desktop copy `NYXO_AI_ECOSYSTEM_REPORT.md`), rebuilt from the verified P1–P6 evidence and protocol 2.3 results |

Companion documents updated through P6:
`docs/ai/{README,ARCHITECTURE,STATUS,TRAINING,AGENTS_AND_RAG,INTEROP,BENCHMARKS,NYXO_AI_ECOSYSTEM_REPORT}.md`,
`docs/adr/0011`–`0018`, `benchmarks/ai/{README,RESULTS}.md`,
`benchmarks/ai/benchmark_protocol.json` (protocol 2.3),
`benchmarks/ai/AI_BENCHMARK_MANIFEST.json` (manifest 2.3).

---

## 1. Ecosystem overview and crate architecture

```
nyxo source (`import nyx_ai`) ──► interpreter runtime bridge (`crates/nyx_runtime/src/ai/`)
                                      │
        ┌───────────────┬─────────────┼──────────────┬───────────────┐
        ▼               ▼             ▼              ▼               ▼
   nyx_tensor      nyx_autograd     nyx_nn        nyx_agents       nyx_aig
        │               │             │              │               │
        └───────────────┴──────┬──────┴──────────────┴───────────────┘
                               ▼
                           nyx_json (shared JSON)
```

- **`nyx_tensor`** (`crates/nyx_tensor/src/{lib,cpu,ops,nn_ops}.rs`, `gpu/`):
  typed storage, views/broadcasting, CPU kernels (AVX1 runtime dispatch +
  scalar fallback), bound-checked NN primitives, persistent thread pool, and
  the separate OpenCL `gpu` module (`GpuContext`, `GpuTensor`, `GpuStream`,
  `GpuEvent`, `GpuBuffer`).
- **`nyx_autograd`** (`crates/nyx_autograd/src/{lib,ops,gradcheck}.rs`):
  reverse-mode tape on `Var`, no-grad mode, unbroadcast, public finite-
  difference gradient checker.
- **`nyx_json`** (`crates/nyx_json/src/lib.rs`): dependency-free JSON value,
  parser and serializer shared by formats, agents and benchmarks.
- **`nyx_nn`** (`crates/nyx_nn/src/`): layers/parameters/init, optimisers,
  losses, schedules, tokenizer, datasets/loader, trainer/checkpoints,
  transformer/`CausalLM`, generation, weight-only quantization (`quant.rs`),
  attention kernels (`attention.rs`), plain-tensor inference engine
  (`infer.rs`), Hugging Face subset (`hf.rs`), model formats (`formats/`).
- **`nyx_agents`** (`crates/nyx_agents/src/`): messages/providers, HTTP
  transport (`winhttp.rs` on Windows, `TcpHttpTransport` elsewhere), SSE
  (`sse.rs`), tools/policies/sandbox/audit/budgets (`tools.rs`), agent loop
  (`agent.rs`), workflows/checkpoints, memory, documents/chunking/embedding,
  exact vector index with persistence (`vector.rs`), HNSW ANN (`ann.rs`),
  retriever/RAG.
- **`nyx_aig`** (`crates/nyx_aig/src/{ir,opt,exec,plan,serialize}.rs`):
  tensor graph IR, shape/dtype inference, optimisation passes, kernel
  selection/cache, memory planning, compiled execution and JSON serialisation.
- **Runtime bridge** (`crates/nyx_runtime/src/ai/{mod,tensor,nn,agents,graph}.rs`):
  `nyx_ai` native package objects and dispatch; ordinary NYXO objects never
  enter this path.
- **Native compiler** (`crates/nyx_runtime/src/native/`): AI-aware scalar CSE,
  SSA→`nyx_aig` planning diagnostics, and the AOT `nyx_ai` CPU tensor subset
  (`tensor_opt.rs`, boxed C runtime `NxV`/`NxTensor*`).
- **Benchmark harness** (`benchmarks/ai/`): release `nyx_ai_bench`, Python/
  NumPy/OpenBLAS and ONNX Runtime references, `compare_results.py`, protocol
  and manifest generators, raw/pooled results, `RESULTS.md`.

## 2. Dependencies, licensing, platform compatibility and offline policy

- **Offline registry contains only four external crates:** `num-bigint
  0.4.8`, `num-integer 0.1.47`, `num-traits 0.2.19` and `autocfg 1.5.2`
  (transitive build helper). All four are dual-licensed **MIT OR Apache-2.0**
  (`num-*` from the Rust `num` ecosystem; `autocfg` is a build-time helper),
  support Rust 1.75+ (editions 2018/2021; declared MSRV 1.0–1.60), are pure
  Rust and add no platform-specific runtime requirements. Only `nyx_runtime` declares
  `num-bigint` + `num-traits` directly (bignum language semantics);
  `num-integer`/`autocfg` enter transitively through `num-bigint`.
- **All six AI crates add zero external dependencies.** They depend only on
  `std` and each other (`nyx_agents` depends only on `nyx_json` and
  `nyx_tensor`; `nyx_nn` on `nyx_tensor`, `nyx_autograd`, `nyx_json`; etc.).
  No TLS crate, BLAS/LAPACK, ML framework, tokenizer library, vector library
  or ONNX runtime is linked or vendored.
- **OS facilities are loaded dynamically, not linked as new crates:**
  `winhttp.dll` on Windows via `LoadLibraryW`/`GetProcAddress` (only
  `kernel32`, already used by `std`), and `OpenCL.dll`/`libOpenCL.so` via
  `LoadLibraryA`/`dlopen` for the GPU module. A machine without OpenCL never
  loads the library; a non-Windows build uses the plain-HTTP fallback.
- **Platform compatibility:** the reference host is Windows 10 x86_64 with
  Rust GNU `x86_64-pc-windows-gnu`, Python 3.14.7, NumPy 2.5.2 /
  scipy-openblas 0.3.34, ONNX Runtime 1.30.0 CPU. `nyx_tensor` compiles a
  scalar fallback for non-AVX/non-x86 CPUs (only the AVX1 path is
  performance-tuned). Built-in HTTPS is Windows-only; non-Windows `nyx_agents`
  remains plain `http://` unless a TLS-capable `HttpTransport` is injected.
  The public API and tests are otherwise portable Rust (the WinHTTP module is
  `#![cfg(windows)]`; live HTTPS tests are env-gated and skipped by default).
- **No dependency additions in Mission 2 (P1–P6).** Zero new crates were
  added; `Cargo.lock`'s external registry set is unchanged.

## 3. Tensor engine and CPU kernel work

Source: `crates/nyx_tensor/src/{lib,cpu,ops,nn_ops}.rs`; tests
`crates/nyx_tensor/tests/tensor_tests.rs` (15 tests) and `gpu_tests.rs` (10
tests); examples 01/08.

- **Dtypes:** `F16`, `BF16`, `F32`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`,
  `U32`, `Bool`. F16/BF16 are storage formats computed in f32 (no hardware
  half kernels); the `f16_to_f32` subnormal exponent bug found earlier was
  fixed with regression tests. Promotion uses an explicit lattice; casts are
  explicit.
- **Storage and layout:** `Tensor` is `Arc<Storage>` + shape + element
  strides + offset + dtype + device; 64-byte-aligned buffers with per-thread
  scratch pooling for transpose tiles. `transpose`/`permute`/`slice`/
  `narrow`/`select`/`unsqueeze`/`squeeze`/`broadcast_to` are zero-copy views;
  `reshape` copies only when non-contiguous; `Arc::make_mut` gives
  copy-on-write mutation.
- **Broadcasting and ops:** right-aligned NumPy rules for binary ops; add/sub/
  mul/div/pow/maximum/minimum, comparisons, scalar variants, matmul, batched
  matmul, dot, reductions (`sum`/`mean`/`min`/`max`/`prod`/`argmax` with
  axis/keepdim), exp/log/sqrt/abs/clamp, sigmoid/tanh/ReLU/LeakyReLU/GELU
  (exact + tanh approximation)/SiLU, softmax/log-softmax, LayerNorm, RMSNorm,
  BatchNorm, embedding gather, concat/stack/split, conv2d (stride, padding,
  dilation, groups, bias), pool2d (max/avg), `allclose`, `max_abs_diff`.
- **P1/P2 CPU engineering:** `cpu::detect_cpu()` uses
  `is_x86_feature_detected!` and dispatches to an AVX1 f32 path (no
  `target-cpu=native`, no FMA contraction; scalar reference kernels remain for
  every op). A persistent spin-then-park thread pool replaces per-op scoped
  threads; matmul uses a packed-B tiled 4×16 GEMM microkernel and batched
  matmul is batch-parallel. Native f32 paths cover matmul/bmm, binary/scalar
  ops, softmax/log-softmax, LayerNorm/RMSNorm, activations, embedding gather
  and contiguous materialisation. Reductions, conv2d and pool2d still compute
  through f64; there is no AVX2/AVX-512/FMA/NEON path and no external BLAS.
- **Measured performance (protocol 2.3, §21):** tensor rows win 5/8 vs
  NumPy/OpenBLAS 0.3.34 with 8 threads (geomean S = 1.082): bmm 1.578,
  softmax 1.471, LayerNorm 1.531, embedding 1.056, attention core 1.074;
  losses: matmul 0.878, MLP 0.679, transformer block 0.783. The engine is
  faster than earlier Mission 1/2 windows on most rows but remains behind
  OpenBLAS on GEMM-heavy patterns. Softmax/LayerNorm use max-subtraction and
  f64 statistics; no hidden downcasts.

## 4. Autograd and gradient verification

Source: `crates/nyx_autograd/src/{lib,ops,gradcheck}.rs`; tests
`autograd_tests.rs` (13), `gradcheck_api_test.rs` (3), `p5_training_test.rs`
(matrix in `nyx_nn`); example 02.

- **Graph model:** `Var` holds `Tensor` data, `requires_grad`, optional op
  name and parent edges (implicit reverse-mode tape built in forward).
  Gradients accumulate across `backward()` calls until `zero_grad()`;
  `backward()` on a non-scalar seeds ones; `backward_from(seed)` accepts an
  explicit seed; non-leaf gradients are retained only with `retain_grad()`.
  `no_grad()` / `with_no_grad(closure)` toggle a thread-local guard.
- **Differentiable ops:** arithmetic and scalar variants, powers, neg/abs/
  clamp/sqrt/exp/log, activations (ReLU, LeakyReLU, GELU, sigmoid, tanh,
  SiLU), softmax/log-softmax, matmul/dot, sum/mean/max, maximum, reshape/
  transpose/permute/unsqueeze/squeeze/broadcast_to, slice/select/narrow/split/
  concat/stack, embedding, layer_norm, rms_norm, batch_norm, conv2d, pool2d,
  dropout, NLL/cross-entropy; `unbroadcast` reduces broadcast gradients.
- **Public `gradcheck` (P5, ADR-0017):** `gradcheck(build, inputs,
  &GradCheckConfig)` compares analytic gradients with central differences
  `(f(x+eps) - f(x-eps)) / (2*eps)` under `no_grad`, element-wise, against
  `|a - n| <= atol + rtol * max(|a|, |n|)`. Presets: f64 `(1e-6, 1e-5, 1e-4)`,
  f32 `(1e-2, 2e-3, 2e-2)`; `for_dtype` accepts F32/F64 only;
  `max_elements_per_input` samples evenly spread elements deterministically.
  Output must be a scalar with `requires_grad`; inputs must be F32/F64
  floating leaves with `requires_grad`. Perturbed inputs are restored and
  input gradients cleared unconditionally. `GradCheckReport` reports
  passed/checked/total/failed counts, max abs/rel error, worst element and up
  to 32 failures (`summary()`, `into_result()`). Builders must be
  deterministic.
- **Measured (protocol 2.3, Domain B NYXO-only):** `gradcheck.mlp` (f64
  2-layer, 192/192 elements) 10.869 ms, max abs error 3.395e-09; sampled
  `gradcheck.causal_lm` (8/1296 elements across 4 tensors) 5.151 ms, max abs
  error 3.108e-10; both PASS pre-registered bounds.
- **Limits:** first-order gradients only (no double backward/HVP, no
  `create_graph`); no gradient checkpointing; in-place tensor mutation is not
  tracked.

## 5. Neural network layers, losses and optimisers

Source: `crates/nyx_nn/src/{layers,optim,losses,init,...}.rs`; tests
`layers_test.rs`, `optim_losses_test.rs`, `train_test.rs`, `p5_training_test.rs`.

- **Layers:** `Linear` (optional bias, LoRA factors), `Embedding`, `LayerNorm`,
  `RmsNorm`, activation modules, `Dropout`, `Flatten`, `Conv2d`, `Pool2d`,
  `Rnn`, `Lstm`, `Sequential`. Each exposes mutable `Parameter` handles
  sharing storage with the module, `forward(&Var)`, `state_dict()` and
  `load_state_dict()`. Initialisers (Xavier/Glorot, He, normal, uniform) are
  deterministic given a seed. `Embedding(padding_idx)` accepts the argument
  but does not zero the padding row at construction (documented gap).
- **Optimisers:** `Sgd` (momentum, dampening, weight decay, Nesterov), `Adam`,
  `AdamW` with bias correction, `clip_grad_norm`/`clip_grad_value`, and
  learning-rate schedules (constant, linear, cosine, warmup combinations).
  Optimiser state serialises to JSON for checkpoints. No fused optimiser
  kernels.
- **Losses:** `mse_loss`, `l1_loss`, `cross_entropy` (logits, optional class
  weights and ignore index), `nll_loss`, `bce_loss`, `bce_with_logits_loss`,
  plus accuracy/perplexity helpers.
- **LoRA:** `CausalLM::apply_lora(rank, alpha, seed)` attaches adapters to the
  attention and MLP projections (12 modules on the 2-layer benchmark model:
  26,624 adapter parameters of 322,176), freezes base parameters, and
  `merge_lora()` folds them back. Tested by finite differences and Domain-B
  row `causal_lm.lora_train_step` (30 steps, loss 6.039 → 4.313).
- **Limits:** no QLoRA/PEFT tooling, no fused kernels, no distributed/data-
  parallel training, no quantised or mixed-precision training.

## 6. Transformer language model and generation

Source: `crates/nyx_nn/src/{transformer,generation}.rs`; tests
`transformer_test.rs`, `generation_test.rs`; example 04.

- **Architecture:** `ModelConfig`, `RopeCache`, `KvCache`, `MultiHeadAttention`
  (causal mask, MHA/GQA, RoPE), `FeedForward` (GELU/SiLU, SwiGLU),
  `TransformerBlock` (pre/post-norm, residuals), `CausalLM` (token embeddings,
  stacked blocks, final norm, tied or untied LM head, `forward_tokens`,
  `forward_cached`, `generate*`). `KvCache` stores per-layer K/V for prompt
  prefill and single-token decode; cached and full forward are verified to
  agree in tests and example 04. CPU-only; no FlashAttention, paged attention
  or context beyond `max_seq_len`.
- **Generation:** `GenerationConfig` with `max_new_tokens`, `temperature`
  (0 = greedy), `top_k`, `top_p`, `repetition_penalty`, `seed`,
  `stop_sequences`, `eos_token_id`, `min_new_tokens`; `FinishReason`
  (`Length`, `Eos`, `StopSequence`); callback-based token streaming and
  `generate_greedy`. No beam search.
- **Benchmark model:** deterministic seed-7 tiny `CausalLM` (295,552
  parameters: 2 layers, hidden 128, FF 256, 4 query heads, 2 KV heads, head
  dim 32, vocab 512, max sequence 64, RMSNorm, RoPE, GELU, tied embeddings,
  f32) used for numerical/timing verification only; it says nothing about
  language quality or large-model behaviour.
- **Module-level measured performance (protocol 2.3 vs ONNX Runtime 1.30.0
  CPU):** every module `CausalLM` row loses (S = 0.143–0.273): forward B=1×32
  4.771 ms vs 0.8002 ms (S = 0.168), B=4×32 13.124 vs 1.883 ms (S = 0.143),
  24-step KV decode 35.423 vs 9.655 ms (S = 0.273), greedy 24 tokens 40.786
  vs 9.922 ms (S = 0.243), prefill t8/t32/t64 2.337/4.559/7.720 vs
  0.6310/1.022/1.507 ms (S = 0.270/0.224/0.195), decode ctx8/32/60
  1.425/1.787/2.006 vs 0.3634/0.3995/0.3937 ms (S = 0.255/0.224/0.196).
  All logits pass the 2e-4 relative + 1e-5 absolute tolerance (largest
  `|d_sum|` 9.74e-05 on prefill t64); 24 greedy token ids and
  `finish_reason=length` match exactly. See §8 for the faster plain-tensor
  engine.

## 7. Training engine hardening (P5)

Source: `crates/nyx_nn/src/{train,layers,transformer}.rs`,
`crates/nyx_autograd/src/gradcheck.rs`; tests `p5_training_test.rs` (6),
`gradcheck_api_test.rs` (3), `train_test.rs`; ADR-0017.

- **Gradient accumulation fix:** `Trainer` now scales each micro-batch group
  by its actual group length (`min(grad_accum_steps, remaining micro-batches)`)
  so a partial final group is a true mean over its micro-batches and still
  triggers an optimiser step. Verified against a manual full-batch-mean
  reference in `trainer.grad_accum` (4 micro-batches, accum=3 → groups 3+1):
  weight diff 2.98e-08, loss diff 0.0, grad-norm diff 2.75e-08, 2 optimiser
  steps.
- **Exact dropout checkpoint/resume:** `Trainer` checkpoints contain
  `model.safetensors`, `optimizer.safetensors`, `train_config.json` and
  `train_state.json`; the state records `dropout_state` as `{seed, counter}`
  decimal-string pairs per dropout site (4 sites on the benchmark model).
  `CausalLM::dropout_state()/restore_dropout_state()` and accessors on
  `Dropout`/`MultiHeadAttention` make resume exact. Legacy checkpoints without
  `dropout_state` load with a fresh mask sequence. Benchmark roundtrip
  (`trainer.checkpoint_roundtrip`, dropout=0.1, 3 optimiser steps, 3,552,383
  bytes) restores weights and optimizer with max abs diff 0.0 and dropout
  state exactly.
- **Explicit F32-only training:** `Trainer::new` rejects any model whose
  `ModelConfig.dtype != F32` with an explicit error; mixed precision / AMP /
  loss scaling are **not implemented** and no mixed-precision row or claim
  exists. There is no QLoRA, quantised training, checkpoint sharding, fused
  optimiser or distributed training.
- **Benchmark rows (Domain B, NYXO-only, protocol 2.3):** MLP train step
  17.605 ms (56.80 steps/s), forward+backward 8.427 ms (118.67/s), AdamW step
  9.054 ms (110.45/s), CausalLM train step 25.477 ms (39.25/s), LoRA train
  step 18.839 ms (53.08/s, loss 6.039 → 4.313), grad-accum 5.983 ms
  (167.14 epochs/s), checkpoint roundtrip 19.237 ms (51.98/s), plus the two
  gradcheck rows in §4. No PyTorch/JAX/PEFT baseline exists on this host; no
  win/loss ratios are claimed.

## 8. Plain-tensor inference engine (P4)

Source: `crates/nyx_nn/src/infer.rs`, `quant.rs`, `attention.rs`, `hf.rs`;
tests `p4_test.rs` (18), `p4_interop_test.rs` (5); ADR-0016; example 10 and
runtime case `08_inference_quant`.

- **Design:** `CausalLMEngine` (alias `QuantizedCausalLM`) runs plain-tensor
  f32 or weight-quantized linear layers with **no autograd tape** and fused
  attention, plus `InferKvCache`, `forward_tokens`, `prefill`/`forward_cached`,
  `generate_greedy`, `from_causal_lm`, `from_pretrained` and
  `from_hf_pretrained`. Embeddings, tied LM head and norms stay f32; weight
  accounting reports linear-only and f32-equivalent bytes. F32 engine output
  matches autograd `forward_tokens` across architecture variants in tests.
- **Matched results vs ONNX Runtime 1.30.0 CPU (protocol 2.3, same 295,552-
  param model, identical token inputs):**
  - `model.engine.forward.b1x32`: 1.626 ms vs 0.8331 ms, S = 0.512 — **loss**
    (1.95× slower; much faster than NYXO's own module 4.771 ms).
  - `model.engine.decode_step.ctx32`: 0.3515 ms vs 0.3846 ms, S = 1.094 —
    **win**.
  - `model.engine.generate.greedy_24tok`: 9.702 ms vs 9.895 ms, S = 1.020 —
    **win** (flagged close, p = 0.0015; 4.20× faster than NYXO's module
    40.786 ms).
  All three are verified by logits/token equality; greedy token ids and
  `finish_reason=length` match ONNX Runtime exactly (GELU difference: A&S
  7.1.26 erf approximation vs exact erf, within protocol tolerance).
- **Quantized model rows (NYXO-only, self-checked):** INT8 per-channel
  forward 2.513 ms, 762,368 weight bytes (1.895× vs 1,444,352 f32 linear
  bytes), max abs logit diff 0.00964 ≤ 0.05; INT4 group-32 3.847 ms, 670,208
  bytes (2.155×), max abs diff 0.14421 ≤ 0.5. Quantization is slower than
  the f32 engine here (scalar dequantize-and-FMA kernel); no external
  quantized runtime was executed, so these are accuracy/memory self-checks,
  not speed claims.
- **Limits:** inference engine is CPU-only f32/weight-only; no CUDA/OpenCL
  model execution, no paged/KV quantization, no speculative decoding, no
  production-scale models.

---

## 9. Weight-only quantization

Source: `crates/nyx_nn/src/quant.rs`; tests `p4_test.rs` (round-trip bounds
and memory accounting for all 5 recipes, exact packed bytes, matmul vs
dequantized reference, bad inputs, constant/zero groups), example 10 and
`08_inference_quant.nyx`; ADR-0016.

- **Recipes:** `QuantBits::{Int8, Int4}` × `QuantGranularity::{PerTensor,
  PerChannel, Group(g)}` × symmetric/affine via `QuantConfig { bits,
  granularity, symmetric }` (`int8_per_channel()`, `int8_affine_per_channel()`,
  `int8_per_tensor()`, `int4_group(g)`, `int4_affine_group(g)`, label parser).
- **Arithmetic:** symmetric `scale = max_abs / qmax` (127 INT8, 7 INT4),
  `q = clamp(round_half_away_from_zero(w / scale), qmin, qmax)`; zero group →
  scale 1, q 0. Affine `scale = (hi - lo) / (qmax - qmin)`,
  `zero_point = round_half_away(-qmin - lo/scale)`; constant weights get
  scale 1 and `zero_point = round(lo)`. Dequantization is
  `(q - zero_point) * scale`.
- **Packed storage:** INT8 is one two's-complement byte per weight plus f32
  scale(s) and optional zero point(s); INT4 is two signed nibbles per byte
  (low nibble first) plus f32 scale per group. `memory_bytes()`,
  `original_f32_bytes()` and `compression_ratio()` report actual footprint.
  Benchmark shapes: INT8 per-channel 132,096 bytes (3.97× vs 524,288 f32
  bytes), INT8 per-tensor affine 131,080 bytes (4.00×), INT4 group-32
  81,920 bytes (6.40×).
- **Fused `quantized_matmul`:** dequantizes packed weights on the fly inside
  the matmul and accumulates in f32 in row-major group order. **Weight-only:**
  activations, biases, outputs, norms, embeddings, attention and KV cache
  remain f32. There is no integer-arithmetic GEMM, activation quantization,
  quantized training, QAT or SIMD packing.
- **Measured performance (protocol 2.3, Domain A matched):** NYXO loses all
  three rows to the NumPy/OpenBLAS mirror: INT8 per-channel 5.321 ms vs
  0.6210 ms (S = 0.117), INT8 affine per-tensor 7.623 vs 0.6217 ms
  (S = 0.082), INT4 group-32 11.328 vs 0.6167 ms (S = 0.054); geomean
  S = 0.080. The workloads are **not equal work**: the reference mirrors the
  quantization once before timing and runs tuned OpenBLAS SGEMM on the
  pre-dequantized f32 weight, while NYXO dequantizes inside every timed call
  with a scalar kernel. Fingerprints verify numerical equivalence; the speed
  losses are reported as measured.
- **Model-level self-checks:** see §8 — INT8 762,368 bytes (1.895×) with
  max logit diff 0.00964 ≤ 0.05; INT4 group-32 670,208 bytes (2.155×) with
  0.14421 ≤ 0.5. No external quantized runtime was executed.

## 10. Attention kernels and the FlashAttention boundary

Source: `crates/nyx_nn/src/attention.rs`; tests `p4_test.rs` (parity across
shapes/GQA/causal/non-causal/start_pos, online-softmax semantics, invalid-input
rejection); ADR-0016.

- **`reference_attention`:** materialises the score matrix, applies GQA head
  mapping (`kv_head = query_head / (Hq / Hkv)`), scale `1/sqrt(D)`, causal mask
  (`key_pos <= start_pos + query_pos`), softmax and `P @ V`.
- **`fused_attention`:** a real single-pass CPU online-softmax kernel: one pass
  over keys/values per query row with running max/denominator/accumulator
  rescaling, row-parallel over the persistent thread pool, f32 only.
- **Explicit non-claim:** it is **not FlashAttention** — no GPU kernel, no
  tiling into SRAM, no vectorised exp, no backward pass, no Tensor Cores.
- **Measured (protocol 2.3):** matched row `attention.fused.causal_gqa`
  (B=4, Hq=4, Hkv=2, S=128, D=64, causal) runs 3.440 ms vs 13.075 ms for a
  materialised NumPy/OpenBLAS reference, S = 3.801 (win); the protocol
  discloses that the reference materialises the S×S score matrix, so this is
  not a comparison against FlashAttention. The separate tensor attention-core
  row `tensor.attention` is 5.380 vs 5.778 ms, S = 1.074 (win). The OpenCL GPU
  `gpu.attention` kernel is a separate NYXO-only kernel row (§12).

## 11. Model and tensor interoperability

Source: `crates/nyx_nn/src/formats/` (Safetensors, GGUF, ONNX),
`tokenizer.rs`, `hf.rs`; tests `formats_test.rs`, `p4_interop_test.rs`;
fixtures `crates/nyx_nn/tests/fixtures/p4/` (101 files generated by
`benchmarks/ai/interop_fixtures.py` with Python stdlib + NumPy only); ADR-0016;
[INTEROP.md](INTEROP.md).

| Format | Supported subset | Independent validation | Known gaps |
|---|---|---|---|
| Safetensors | Full read/write of supported dtypes (F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL/U32 where representable), `__metadata__`, strict offset/shape checks | 1 valid + 12 malformed fixtures; exported 1,183,832-byte seed-7 checkpoint (17 tensors) consumed by independent Python reader + ONNX encoder | Sharded `.safetensors.index.json` files; Python `safetensors` package not installed |
| GGUF | v3 only; metadata types, `general.alignment`, F32/F16/BF16, Q8_0 dequant + quantizer | Valid mixed-metadata/align64/Q8_0 fixtures; v2 rejected; 14 malformed fixtures | Other GGML quant types rejected; no llama.cpp graph loading or sharded files |
| ONNX (NYXO reader/writer/executor) | Own protobuf subset: `MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant`; `OnnxModel::mlp` builder; `validate()` + `execute()` | Valid independent Gemm+Relu+Gemm+Sigmoid fixture executes to expected values and is accepted by ONNX Runtime; 11 malformed files rejected | No dynamic shapes, control flow, opset > 13 features, quantized ops; NYXO does **not** load the benchmark CausalLM ONNX graph |
| ONNX Runtime model reference (`onnx_graph.py`) | Hand-encoded IR 7 / opset 17 causal-LM graph from the exported checkpoint; dynamic `[B,S]`, per-layer KV inputs | ONNX Runtime 1.30.0 CPU executes all 13 matched model rows vs NYXO | Reference only, not a NYXO loader; exact erf vs NYXO A&S GELU within tolerance |
| Tokenizer JSON | Hugging Face ByteLevel BPE subset (`vocab`, `merges`, `added_tokens`, ByteLevel pre-tokenizer/decoder, optional special-token hints) | 1 valid independent fixture (GPT-2 alphabet + 9 merges) + 15 malformed fixtures | No normalizers/post-processors, Unigram/WordPiece, SentencePiece, tiktoken, non-ByteLevel pre-tokenizers |
| Hugging Face assets (`nyx_nn::hf`) | Llama/Mistral-style config (RMSNorm, RoPE no scaling, MHA/GQA, SwiGLU, tied/untied LM head), strict name map, `save_hf`/`load_hf`, F16 upcast | 3 valid dirs match independent NumPy forward logits/greedy ids; 5 invalid dirs + 18 malformed configs rejected | No MoE, sliding window, RoPE scaling, QK-norm, sharded weights, tokenizer-in-dir; no real production checkpoint loaded |

All readers validate magic/version, bounds, shapes, dtypes, duplicate/
overlapping offsets and payload sizes before producing values, rejecting
malformed input explicitly rather than partial reads. The 13 matched
`model.*`/`model.engine.*` rows run the same exported checkpoint and token
inputs through both NYXO and ONNX Runtime; greedy ids and `finish_reason`
match exactly, logits pass the 2e-4 relative + 1e-5 absolute tolerance.
**Still not validated:** real third-party production models, Python
`safetensors`/`onnx`/`gguf`/`tokenizers`/`transformers` packages, llama.cpp,
SentencePiece, sharded checkpoints.

## 12. Real OpenCL GPU backend (P3)

Source: `crates/nyx_tensor/src/gpu/` (`mod.rs`, `kernels.rs`); tests
`gpu_tests.rs` (10); benchmark harness `benchmarks/ai/harness/src/gpu.rs`;
ADR-0014.

- **Backend:** zero-crate module dynamically loading `OpenCL.dll` /
  `libOpenCL.so` lazily; OpenCL C 1.1 sources compiled on the selected device
  via `clBuildProgram` (18 kernels, no build options, IEEE-compliant defaults).
  Discovery accepts only `CL_DEVICE_TYPE_GPU` + available + compiler available;
  the host's Intel CPU OpenCL device is explicitly excluded and recorded.
  `NYXO_DISABLE_GPU=1` forces an explicit unavailable result.
- **Device boundary:** `Tensor`/`Device` stay CPU-only; GPU tensors are the
  separate `GpuTensor` type bound to `GpuContext` (contiguous f32 device
  buffers). No silent CPU fallback: `GpuContext::open_*` returns typed
  `GpuError`s (`Unavailable`, `OpenCl`, `Build`, `InvalidArgument`, `Shape`,
  `UnsupportedDType`), and `nyx_ai` exposes `gpu_available()`, `gpu_info()`,
  `gpu_self_test()` and extended `device_info()`.
- **Memory/streams/events:** `GpuBuffer` RAII pool (exact-size reuse, caps 64
  buffers / 256 MB; `alloc`/`reuse`/`release` counters), in-order `GpuStream`
  (`CL_QUEUE_PROFILING_ENABLE` on the default stream), `GpuEvent`
  (`wait`/`status`/`profiling` with queued/submit/start/end timestamps), a
  per-context launch lock for OpenCL 1.1 argument/enqueue atomicity, and `Drop`
  cleanup with `live_buffers == 0` assertions in tests.
- **Ops/kernels:** fill, add/sub/mul, scalar add/mul, ReLU/sigmoid/tanh/SiLU/
  GELU, 16×16 local-memory tiled GEMM, GEMV (64-thread work-group per row),
  multi-stage tree reductions, softmax/log-softmax (256-thread work-group per
  row, max-subtracted), LayerNorm (two-pass biased variance + affine), and a
  fused online-softmax attention kernel (causal mask, `head_dim <= 256`).
- **Verification:** `GpuContext::verify_execution()` must pass before any GPU
  row is emitted; every kernel/transfer output is downloaded and compared with
  the native CPU result (`result_verified=true` in the manifest).
- **Measured results (protocol 2.3, GeForce GT 730, 2 compute units, OpenCL 1.1
  CUDA, driver 391.35; 12 NYXO-only rows, never counted as wins/losses):**
  cold context 53.144 ms, warm 33.479 ms (program build 3.73/1.38 ms); 4 MiB
  H2D 1.439 ms / D2H 1.424 ms; add 1M 1.005 ms; SiLU 1M 0.7769 ms; GEMV
  1024×1024 0.4140 ms; GEMM 512×512 9.235 ms (≈29 GFLOP/s); sum 1M 0.4250 ms;
  softmax 256×1024 0.2949 ms; LayerNorm 256×512 0.2341 ms; attention
  4×4×128×64 40.295 ms (device event times; host e2e in RESULTS.md).
- **GPU vs NYXO CPU on identical workloads (informational):** softmax
  7.001× kernel faster (5.602× e2e), LayerNorm 1.420× kernel (1.130× e2e),
  GEMM 0.253× (slower), attention 0.134× (slower). No external GPU framework
  (PyTorch/CuPy) is installed, so no external GPU comparison exists.
- **Boundary:** the GPU module is a separate tensor/device backend; it is not
  wired into `Tensor`, autograd, `nyx_nn` module placement, `nyx_aig`
  execution or the AOT compiler yet.

## 13. CUDA boundary and hardware strategy

Sources: `crates/nyx_tensor/src/cpu.rs` (`probe_cuda`), ADR-0011, ADR-0014;
tests assert explicit errors.

- **No CUDA kernels are compiled in this build.** `probe_cuda()` loads the
  driver API and reports real information (CUDA driver 9.1 loaded, 1 device:
  GeForce GT 730, 4096 MiB, compute capability 2.1) but `available=false` with
  the reason that no CUDA kernels exist. `cuda_available` is `false` in the
  interpreter and in the benchmark manifest.
- **Explicit failure, never substitution:** `Device::parse("cuda")`,
  `Tensor::to_device(Device::Cuda(..))`, `Graph.set_device("cuda")` and CUDA
  requests raise `TensorError::UnsupportedDevice` / explicit errors. AOT
  statically rejects reachable CUDA requests and folds dead-branch CUDA code
  away; AOT `gpu_available()` folds to `False` (OpenCL is not linked in AOT).
- **Strategy:** CPU-first with honest device reporting; the OpenCL GPU backend
  (ADR-0014) is the only executed GPU path. No CUDA toolkit/compiler is
  installed on the reference host, so CUDA performance is neither measured nor
  claimed. AOT is CPU-only and `Tensor`/`Device` never silently move work to a
  device.

## 14. `nyx_aig` graph optimiser and native-compiler planning

Sources: `crates/nyx_aig/src/{ir,opt,exec,plan,serialize}.rs`,
`crates/nyx_runtime/src/native/{ai_opt,lower,opt,...}.rs`; tests
`nyx_aig/tests/aig_test.rs` (27), `native_passes.rs`; example 07;
ADR-0013/ADR-0015.

- **IR:** `Graph` of typed `Node`s with shape/dtype inference (`infer_node`);
  ops cover elementwise binary/unary/scalar expressions, reductions, matmul,
  softmax, layer norm, embedding, reshape/transpose/concat/slice and constants.
- **Passes (`opt.rs`):** constant folding, algebraic simplification, common
  subexpression elimination, elementwise fusion into `ElemExpr` kernels
  (`cpu.elementwise.fused`), dead-node elimination; `optimize()` runs them in
  order and reports counts; `specialize(graph, feed)` bakes known shapes/types.
  Example 07 demonstrates a 17→11 node reduction.
- **Execution and planning:** `Executor`/`run_graph` execute on `nyx_tensor`
  storage, dispatch fused expressions as single passes and report per-node
  `ExecutionStats`. `select_kernel` chooses concrete CPU implementations from
  op/dtype/layout/detected CPU (e.g. `cpu.matmul.f32.avx1`,
  `cpu.softmax.stable`, `cpu.elementwise.fused`); `KernelCache` memoises by
  `KernelKey`; `plan_memory` liveness-analyses buffers into reusable
  `BufferSlot`s; `CompiledGraph` ties validation, optimisation, planning,
  specialisation and cached execution together. Graphs serialise to/from JSON.
  Scope: straight-line tensor graphs, CPU kernels only; no control-flow
  lowering, no GPU dispatch.
- **Native compiler integration:** `local_cse_pass` merges duplicate immutable
  scalar SSA operations/constants per basic block (skips containers,
  membership tests, unknown/any types; merges float constants only when
  bitwise identical including signed zero). SSA→`nyx_aig` float-region
  extraction optimises and plans straight-line pure float regions for
  **diagnostics only** (`NYXO_AI_PLAN=1` prints the plan); codegen still
  consumes the original SSA. Three regression tests cover CSE/planning.

## 15. AOT tensor compiler (`import nyx_ai` in `nyxo build --aot`)

Sources: `crates/nyx_runtime/src/native/{tensor_opt.rs,lower.rs,codegen.rs,
runtime.c}`, tests in `native_passes.rs` (`p3_aot_*`, 4 tests + CSE/planning =
7 total), `examples/ai/09_aot_tensors.nyx`; ADR-0015.

- **Supported subset:** `nyx_ai` tensor values, creation functions,
  elementwise operators/activations, views, reductions, softmax, matmul,
  concat/split and introspection compile ahead-of-time to C through the boxed
  `NxV`/`NxTensor*` runtime (`nx_ai_call_fn`, `nx_ai_method_t`,
  `nx_ai_fused_f32`, `nx_getattr_v`, etc.). `@`/`@=` lower to `matmul`, `bmm`
  normalises to `matmul`, `cat` to `concat`; `Var`/autograd, `nn`, `optim`,
  `losses`, `formats`, `agents`, `data` and `graph` are rejected by AOT and
  run on the tiered interpreter/VM. AOT has no OpenCL backend.
- **Tensor-aware optimisation (`tensor_opt::optimize_module`, before scalar
  CSE/range analysis, up to 64 rounds):**
  1. abstract-analysis fixpoint computing known tensor facts / scalars / lists
     / strings / unknown per SSA value;
  2. **device specialisation:** `cuda_available()`/`gpu_available()` fold to
     `False`, `.cpu()`/`.to('cpu')` fold to identity, reachable CUDA requests
     are rejected at compile time with an explicit "no CUDA backend" error and
     dead-branch CUDA disappears;
  3. **introspection/method folding:** `.shape`, `.ndim`, `.numel`, `.dtype`,
     `.device` and shape-preserving methods fold when static facts suffice;
  4. **static validation** against runtime rules: reshape element counts,
     matmul inner dims, index bounds/negative indices, item-assignment
     rejection, broadcasting, `clamp`/`arange`/transpose/permute/reduction/
     softmax/concat/split dims, ragged literals, invalid dtype names, reported
     as `in function '<name>': <msg>` before C code emission;
  5. **f32 elementwise fusion:** single-use same-block producer chains collapse
     into `AiFused` stack-machine programs emitted as one C loop
     (`nx_ai_fused_f32`) over 24 opcodes; all-constant subtrees fold in f64 then
     round to f32 matching the eager scalar path; transactional rollback if any
     op cannot preserve semantics; precision guards exclude operations the
     eager runtime evaluates in f64.
- **Ordinary-language guards:** numeric identities are no longer applied to
  `Ty::Any` operands (avoiding tensor dtype/NaN/signed-zero changes); DCE treats
  AI instructions as side-effecting roots; unary `-` on boxed `Any` emits
  `nxv_neg` (tensor negation and negative-zero parity).
- **Verification:** `09_aot_tensors.nyx` runs with byte-identical output under
  the interpreter and AOT; all **18/18** canonical language AOT benchmarks
  rebuilt with the P3 compiler keep their pre-P3 checksums; a scratch
  differential batch of 24 invalid-shaped + 20 valid programs rejected 22/24
  invalid with expected static errors (2 are semantically valid) and matched
  20/20 valid outputs with one intentional divergence (`gpu_available()` folds
  to `False` in AOT); 7 regression tests pass in `native_passes.rs`.
- **Limits:** distinct CPU-only AOT runtime, no exceptions/slices/generators/
  closures beyond pre-existing AOT limits, transcendental results can differ
  ~1 ulp from the interpreter due to libm, static validation only rejects when
  facts are known. No AOT tensor performance benchmark row was added.

## 16. NYXO language runtime bridge (`nyx_ai`)

Sources: `crates/nyx_runtime/src/ai/{mod,tensor,nn,agents,graph}.rs`; test
`crates/nyx_runtime/tests/ai_runtime.rs` runs all `.nyx` cases against
`.expected` files byte-for-byte (after trailing-newline trim).

- **Native objects, one semantic path:** objects created by `nyx_ai`
  constructors carry a Rust payload in `Instance::native`; the interpreter
  routes attribute access, method calls, operators and `str`/`repr` to the
  bridge only for those objects. Ordinary NYXO classes/programs that do not
  `import nyx_ai` never enter that path. Crate errors map to normal NYXO
  exceptions (`RuntimeError`, `TypeError`, `ValueError`, `OSError`, …), so
  `try`/`except` works.
- **Exported surface:** `nyx_ai` (and flattened root aliases):
  - tensor constructors/functions (`Tensor`, `tensor`, `zeros`, `ones`, `full`,
    `randn`, `rand`, `arange`, `eye`, `*_like`, operators, matmul/bmm/dot,
    activations, softmax/log_softmax, norms, embedding, conv2d/pool2d, views,
    reductions, comparisons, `allclose`, `max_abs_diff`, casts, device probes);
  - autograd (`Var`, `var`, `no_grad`, `is_grad_enabled`, `manual_seed`,
    losses, device/memory introspection);
  - `nn` (layers, `Sequential`, `Parameter`, `ModelConfig`, `CausalLM`,
    `KvCache`, `Tokenizer`, `Dataset`, `DataLoader`, `GenerationConfig`,
    `TrainConfig`, `Trainer`, `QuantConfig`/`QuantizedTensor`/`quantize`/
    `dequantize`/`quantized_matmul`, `InferenceEngine`/`QuantizedCausalLM`/
    `from_pretrained`/`from_hf_pretrained`, `reference_attention`/
    `fused_attention`, HF config/state-dict helpers, `save_hf`/`load_hf`);
  - `optim` (`SGD`, `Adam`, `AdamW`, clipping), `losses`, `formats`
    (Safetensors/GGUF/ONNX + tokenizer JSON), `agents` and `data`, `graph`
    (`Graph`, `CompiledGraph`, passes, kernel/memory plans, `run_graph`,
    JSON serialisation).
- **P6 runtime additions:** `OpenAIProvider` accepts `retry_attempts`,
  `retry_base_backoff_ms`, `retry_max_backoff_ms`, `retry_max_retry_after_ms`
  and `rate_limit=[max_requests, window_ms]` (2-element pair, positive
  `max_requests`; typed `ValueError` otherwise); `Agent` limits accept
  `max_parallel_tools` (clamped to ≥ 1), `limits()`/`get_limits()` returns the
  full limits dict including it, and `set_limits` updates it. New case
  `09_p6_agents.nyx` verifies provider kwargs and error cases, limits
  getter/setter, and 8-call tool batches with `max_parallel_tools=1` vs `4`
  producing identical ordered results (including `calculate` values
  0.0–14.0).
- **Executable corpus:** **10** examples in `examples/ai/` (`01_tensor_basics`,
  `02_autograd_gradcheck`, `03_neural_networks`, `04_transformer_lm`,
  `05_agents_tools`, `06_rag_vector_search`, `07_compiled_graph`,
  `08_interop_formats`, `09_aot_tensors`, `10_inference_quantization`) and
  **9** byte-exact runtime cases (`01_tensors`, `02_autograd`, `03_nn`,
  `04_lm_formats`, `05_agents_rag`, `06_graph`, `07_errors_edges`,
  `08_inference_quant`, `09_p6_agents`).
- **Not exposed / limits:** Rust-only APIs include `nyx_autograd::gradcheck`,
  `VectorIndex` JSON persistence (`to_json`/`from_json`/`save`/`load`),
  `AnnIndex` (HNSW) and custom `Tool`/`FnTool` traits; the bridge does not
  expose AOT compilation controls. No Phase 0 integrated directives (`@web`,
  `@gpu`, `@test`, etc.) exist; no PyTorch sidecar. `nyxo build --aot` accepts
  only the §15 CPU tensor subset.

---

## 17. Agents, providers, retries and built-in HTTPS transport (P6)

Sources: `crates/nyx_agents/src/{lib,provider,winhttp}.rs`; tests
`p6_transport_test.rs` (21), provider unit tests (2), WinHTTP unit tests (2),
example 05; ADR-0018.

- **Messages and provider abstraction.** `Role` (`System`, `User`, `Assistant`,
  `Tool`), `Message` (role, content, tool calls, tool call id, name) and
  `ToolCall` (id, name, JSON arguments). The `Provider` trait exposes `name()`,
  `model()`, `complete(&CompletionRequest)` and streaming `stream(&CompletionRequest,
  &CallContext, on_delta)`. `CompletionRequest` carries model, messages, tool
  specs, temperature, max tokens and stop sequences. Structured outputs are
  enforced on the tool/agent side (JSON-schema validation of tool arguments and
  workflow `ValidateOutput` steps), not by a provider-side `response_format`
  field. Implementations: `MockProvider` (scripted turns and chunked mock
  streaming), `EchoProvider` (diagnostics) and `OpenAiCompatibleProvider`
  (OpenAI-style `/chat/completions`, with `openai_request_json` and
  `parse_openai_response`).
- **Credentials.** Only environment variable *names* are stored. The provider
  reads the key at call time (`with_api_key_env`, `from_env()`); `from_env()`
  reads `NYXO_OPENAI_BASE_URL` (default `https://api.openai.com/v1`),
  `NYXO_OPENAI_MODEL` (default `gpt-4o-mini`) and `NYXO_OPENAI_API_KEY_ENV`
  (default `NYXO_OPENAI_API_KEY`). The key is never placed in request JSON; it
  is only added as `Authorization: Bearer ...`, is not logged, and the runtime
  bridge exposes `api_key_env`, never the key value.
- **Retries and `Retry-After`.** `ProviderRetryPolicy { max_attempts = 1,
  base_backoff_ms = 250, max_backoff_ms = 8_000, max_retry_after_ms = 60_000 }`
  (`attempts(n)`, `with_backoff_ms`, `with_max_retry_after_ms`). The default is
  one attempt, so existing callers and `AgentLimits::provider_retries`
  semantics are unchanged; callers opt in with `with_retry_policy` (or runtime
  `retry_*` kwargs). Retryable failures are HTTP 408, 429, 5xx, transport,
  timeout and transient errors. Cancellation, other 4xx responses, malformed
  success bodies and any failure after the context is cancelled/expired are
  never retried. Backoff is exponential `base * 2^(attempt-1)` capped at
  `max_backoff_ms`; a server `Retry-After` (delay-seconds or IMF-fixdate) or
  `Retry-After-ms` is honoured and capped at `max_retry_after_ms`. When a retry
  is exhausted or not allowed, non-2xx responses become
  `AgentError::ProviderHttp { status, message }`, where `message` is extracted
  from an OpenAI-style error body or is a 300-character excerpt; streamed error
  bodies are used when present.
- **Rate limiting and context.** `RateLimit { max_requests, window }`
  (`with_rate_limit(max_requests, window)`) limits provider *attempts*
  (retries included) in a sliding window. Waiting uses an interruptible sleep
  that checks `CallContext` cancellation and deadline at most every 10 ms, so
  rate-limited calls remain cancellable.
- **Transport boundary.** `HttpTransport` defines `post_json` and
  `post_json_stream` (with a default whole-body implementation for custom
  transports); `HttpResponse { status, headers, body }` exposes lower-cased
  response headers through `header(name)`. `default_transport()` returns
  `Arc<WinHttpTransport>` on Windows and `Arc<TcpHttpTransport>` elsewhere.
- **Built-in WinHTTP HTTPS (Windows, default).** `winhttp.rs` is
  `#![cfg(windows)]`, zero external crates and dynamically loads `winhttp.dll`
  with `LoadLibraryW`/`GetProcAddress` (only `kernel32`, which `std` already
  links, is involved). `https://` requests set `WINHTTP_FLAG_SECURE`; TLS 1.2
  plus TLS 1.3 are requested where the OS accepts the combined mask (older
  systems fall back to TLS 1.2), and the negotiated
  `WINHTTP_OPTION_SECURITY_FLAGS` must indicate a
  secure connection with none of the ignore-certificate bits
  (`IGNORE_UNKNOWN_CA`, `IGNORE_CERT_WRONG_USAGE`, `IGNORE_CERT_CN_INVALID`,
  `IGNORE_CERT_DATE_INVALID`). Certificate chain, hostname and expiry
  validation use the Windows trust store; there is no insecure knob and the
  module never calls `WinHttpSetOption` to ignore certificate errors.
- **URLs, headers, proxies and body.** `parse_http_url_any` accepts `http` and
  `https`, hostnames, IPv4, bracketed IPv6 literals, default ports and
  path+query, and rejects empty URLs, whitespace/control characters, userinfo
  (`@` in authority), bad schemes/ports and malformed IPv6 literals. Loopback
  hosts bypass proxies (`WINHTTP_ACCESS_TYPE_NO_PROXY`); other hosts use
  automatic proxy configuration with a fallback to the default proxy
  (`WINHTTP_ACCESS_TYPE_DEFAULT_PROXY`). Request header names must be visible
  ASCII without separators; values containing CR, LF or NUL are rejected before
  any network I/O; caller-supplied `Host`, `Content-Length`,
  `Transfer-Encoding` and `Connection` headers are ignored because WinHTTP
  computes them. Cookies are disabled. Response headers are parsed from the raw
  CRLF header block, lower-cased and exposed through `HttpResponse.headers` /
  `header(name)`. The body is decoded incrementally as UTF-8 (multi-byte
  sequences split across reads are buffered) and capped at 16 MiB by default
  (`with_max_response_bytes`); exceeding the cap is a typed transport error.
  Session and per-origin `(host, port, https)` connect handles are cached for
  connection reuse and closed on drop. Plain HTTP, streaming and error handling
  share the same transport.
- **Deadline and cancellation architecture.** Each exchange runs on a
  short-lived `nyxo-winhttp` worker thread while the caller waits on a bounded
  `sync_channel(4)` with `recv_timeout(stream_poll_interval)` (default 50 ms,
  minimum 5 ms), checking the total deadline and `CancellationToken` on every
  wake-up. `post_json_stream` delivers body chunks to the caller's callback in
  order on the calling thread. A shared
  `RequestCtl { state: Mutex<CtlState { handle, abort_requested }> }` lets the
  caller abort by closing the request handle (`WinHttpCloseHandle`) while the
  worker is blocked in synchronous WinHTTP; the blocked call unblocks as
  Windows error 12017 (`ERROR_WINHTTP_OPERATION_CANCELLED`). `FinishOnDrop` and
  an explicit `finish()` close the handle exactly once on every exit path,
  including panics. `WinHttpSetTimeouts` is still set best-effort from the
  remaining deadline, but the caller's worker wait is authoritative because
  synchronous `WinHttpSendRequest` was observed to ignore the receive/connect
  timeout while waiting for headers on this stack.
- **Error classification.** Certificate failures (Windows codes 12037, 12038,
  12044, 12045, 12057, 12157, 12169, 12170, 12175, 12179 and 12185–12188)
  become `AgentError::Transport("WinHttpSendRequest failed: TLS certificate
  validation failed for '<host>' (Windows error N: ...)")`; 12007 is a resolve
  failure, 12029/12030 connect failures, 12002 maps to `AgentError::Timeout`,
  12017 to `AgentError::Cancelled`, and other codes to a generic transport
  error.
- **Non-Windows fallback.** `TcpHttpTransport` supports plain `http://` only
  and rejects `https://` with an explicit error because `std` has no TLS
  client. It still implements incremental streaming and headers. HTTPS on
  non-Windows requires injecting a TLS-capable `HttpTransport`; this is an
  explicit limitation, not a silent downgrade.
- **Verified live, and what is not.** On 2026-12-28 the env-gated test
  `winhttp_live_https_certificate_validation` (`NYXO_LIVE_HTTPS=1`) passed a
  real `POST https://httpbin.org/post` with HTTP 200. A local Python TLS server
  with self-signed, expired and wrong-host certificates observed each TLS
  connection attempt and the client rejected each with Windows error 12175 and
  the mapped certificate message; `POST https://example.com/` validated TLS and
  returned HTTP 405. No hosted LLM API request was executed because no API key
  is available; provider retries, rate limiting and SSE streaming are verified
  against local HTTP servers and fixtures. Full evidence is repeated in §22.
  Proxy authentication, client certificates, HTTP/2, redirects and chunked
  trailers are not tested or claimed.

## 18. Streaming SSE, decoding and the agent loop (P6)

Sources: `crates/nyx_agents/src/{sse,provider,agent}.rs`; SSE unit tests (6),
`p6_transport_test.rs`, `p6_agents_test.rs`, `agent_workflow_test.rs`,
`09_p6_agents.nyx`, example 05; ADR-0018.

- **Incremental SSE parser.** `SseParser` operates on `&str` chunks and handles
  LF, CRLF and CR line endings, including a CRLF split across chunk boundaries
  via `pending_cr`. It ignores comment lines, recognises `event:`, `data:` and
  `id:` fields, joins multi-line `data` with `\n`, dispatches an event on a
  blank line, and `finish()` flushes a trailing block without a final blank
  line. `parse_sse_document(text)` is the whole-document helper.
- **OpenAI stream decoder.** `OpenAiStreamDecoder` consumes parsed SSE events
  and accumulates a `CompletionResponse`: it ignores `[DONE]`, surfaces
  streamed error objects as provider errors, records `model` and `usage`
  (falling back to `total_tokens = prompt_tokens + completion_tokens` when
  absent), accepts both `choices[].delta` and `choices[].message` content,
  merges fragmented `tool_calls` by `index` with name de-duplication and a
  `call_{idx}` fallback id, and parses the accumulated JSON arguments at
  `finish()`. It tracks `saw_sse()`, `events()` and `raw_body()`;
  `estimate_stream_tokens(response)` supplies token estimates when usage is
  absent.
- **Transport streaming contract.** `HttpTransport::post_json_stream` has a
  default implementation that calls `post_json` and invokes the callback with
  the whole body, so custom transports keep compiling. `WinHttpTransport` and
  `TcpHttpTransport` implement true incremental streaming. `HttpResponse`
  carries lower-cased response headers so callers can inspect
  `Content-Type`.
- **Provider streaming path.** `OpenAiCompatibleProvider::stream` sends
  `"stream": true`, calls `post_json_stream` with the call's cancellation
  token, feeds chunks through `SseParser`/`OpenAiStreamDecoder` and forwards
  content deltas to `on_delta` as they arrive. A callback error becomes a
  non-retryable `AgentError::Provider`. A non-SSE JSON response is parsed with
  `parse_openai_response` and emitted as one delta, so servers that ignore
  `stream` still work. A `text/event-stream` response with zero SSE events is
  an error. If a custom transport returns a body without invoking the
  callback, the body is fed to the decoder. Retries before any SSE event are
  supported; mid-stream cancellation is tested to stop promptly.
- **Agent abstraction.** `Agent` bundles name, system prompt, provider, model,
  `ToolRegistry`, `AgentLimits` and an optional `MemoryStore`. Entry points are
  `run(&str)`, `run_streaming(&str, emit)` and `run_with_options(&str,
  &RunOptions, emit)`; `RunOptions` carries a `CancellationToken`, deadline or
  timeout. Conversation state can be snapshotted with
  `to_state_json`/`save_state` and restored with
  `load_state_json`/`load_state`; `reset_conversation` clears it.
  `AgentLimits` defaults: `max_steps` 8 provider calls, `max_tool_calls` 16,
  `max_history_messages` 50, `provider_retries` 1,
  `provider_retry_backoff_ms` 0, `memory_recall` 3 and `max_parallel_tools` 1.
- **Run flow and events.** Each run calls `tools.begin_run()`, builds the
  message list (system prompt, recalled memory, history, user message), calls
  the provider (streaming when available; transient failures retried within
  limits while observing cancellation/deadline), validates tool-call arguments,
  checks policy and approval, executes calls within timeout/cancellation, and
  appends tool messages in a loop until the provider returns a final answer.
  `AgentRun` returns final text, step count, token/usage estimates, tool-call
  records (name, arguments, ok, error, duration) and audit entries.
  `AgentEvent`s cover run start, step start, text deltas, tool call
  start/finish and completion, enabling streaming UIs and logs. `AgentError`
  distinguishes provider, `ProviderHttp`, tool, schema, policy/approval,
  timeout, cancelled, limit, parse, transport and IO failures.
- **Measured and tested.** Streaming, fragmented tool calls, usage fields,
  `[DONE]`, malformed SSE/error events, non-SSE fallback, callback errors,
  transient retries and mid-stream cancellation are covered by the 6 SSE unit
  tests and `p6_transport_test.rs`. The Domain-E NYXO-only row
  `agent.streaming.mock_text_315bytes` measures 0.0153 ms per run (65,359
  runs/s, 27 events/run); the P6 SSE decode row is reported in §21. No hosted
  LLM provider response was streamed because no hosted API key was available.

## 19. Tools, safety policies, audit, atomic budgets and parallel batches (P6)

Sources: `crates/nyx_agents/src/{tools,agent}.rs`; tests
`provider_tools_test.rs` (18), `p6_agents_test.rs` (10), `agent_workflow_test.rs`
(19), `09_p6_agents.nyx`, example 05; ADR-0018.

- **Tools and built-ins.** `Tool` exposes `spec()` and `call(CallContext, Json)
  -> Result<Json>`; `FnTool` adapts closures. Built-in tools are
  `ReadFileTool`, `WriteFileTool`, `ListDirTool`, `JsonQueryTool` (JSON
  pointer) and `CalculatorTool`. `ToolRegistry` handles registration, tool
  specs, dispatch by name, event sinks and audit logging; argument schema
  validation (`validate_schema`/`validate_arguments`) checks required fields,
  types, enums and nested objects/arrays before execution.
- **Typed arguments (`ToolArgs<'a>`).** Wraps the JSON object passed to a tool
  and provides `new`, `raw`, `keys`, `has`, `get`, `reject_unknown_keys`,
  `str`/`opt_str`, `bool`/`opt_bool`, `i64`/`opt_i64`, `u64`/`opt_u64`,
  `usize`, `f64`/`opt_f64`, `array`/`opt_array`, `object`/`opt_object`,
  `str_list`/`opt_str_list`. Missing required fields and wrong types produce
  consistent `AgentError::Validation` messages (`'k' is required`,
  `'k' must be a string`, ...). It complements schema validation for tools
  invoked directly or with permissive schemas.
- **Per-tool policy.** `ToolPolicy` specifies `enabled`, `allowed_capabilities`
  (`Compute`, `ReadFiles`, `WriteFiles`, `Network`), `requires_approval`,
  `timeout_ms`, `max_calls`, `RetryPolicy` (max attempts, backoff) and
  `SandboxPolicy`. `ApprovalHandler` receives an `ApprovalRequest` and decides
  whether a restricted tool runs; a rejection returns a structured error to
  the agent. Budget exhaustion is checked before approval, so an exhausted
  call never prompts.
- **Sandbox.** `SandboxPolicy` is required for file-system capabilities.
  `SandboxPolicy::new(root)` is read-only with a 1 MiB default byte limit;
  `workspace(root)` adds write access, and
  `with_read_root`/`with_write_root`/`with_network`/`with_max_bytes` refine it.
  Built-in file tools canonicalise paths and reject paths outside configured
  roots, writes when no write root is set, and payloads over the limit. This
  is application-level path confinement for built-in file tools, **not** an
  OS/container sandbox.
- **Call context, timeouts and cancellation.** `CallContext` carries a call
  id, `CancellationToken`, deadline/timeout and metadata. Timeouts are
  enforced around tool execution; cancellation is cooperative (checked at
  tool/step boundaries and honoured by built-in tools, the HTTP transport and
  the test slow-tool fixture) and is never presented as pre-emptive thread
  termination.
- **Runs and atomic budgets.** Run id, per-tool call counts and total calls
  live in one `Mutex<BudgetState { run, call_counts, total_calls }>`.
  `check_budget`/`reserve_budget` perform the budget check and reservation
  atomically under that lock, so concurrent calls can never exceed `max_calls`
  or `set_run_call_limit`. `begin_run()` starts a new correlation id (the agent
  loop calls it per run; direct executions before any run use run 0). Budget
  denials are audited as `Denied` with `BudgetExceeded` and emitted as tool
  events.
- **Audit and events.** Every call appends an `AuditEntry` carrying `seq`,
  `run`, `tool`, redacted/truncated arguments, outcome, duration, error and
  attempts. Audit redaction masks sensitive keys including `api_key`,
  `password`, `secret`, `token`, `authorization` and `key` before truncation.
  `ToolEvent { run, tool, ok, outcome, attempts, duration_ms, error }`
  deliberately carries no argument payload. `ToolRegistry::execute` runs a call
  and emits the event; the public `execute_deferred` performs the work and
  returns `(Result<Json>, Option<ToolEvent>)` so a scheduler can emit events on
  its own thread in deterministic order. `set_event_sink` installs a listener.
- **Bounded parallel tool batches.** `AgentLimits::max_parallel_tools` (default
  1 = sequential) bounds how many tool calls from one assistant message may run
  concurrently. A batch is also capped by the remaining `max_tool_calls`
  budget, so a parallel batch can never execute a call that sequential
  execution would have rejected. All `ToolCallStarted` events for a batch are
  emitted before execution. A batch of size 1 runs inline; larger batches use
  `std::thread::scope` workers calling `tools.execute_deferred`. After
  joining, registry `ToolEvent`s are emitted on the main thread in input order;
  results are processed in input order and produce exactly one
  `ToolCallFinished` event and one tool-call record per started call. Non-fatal
  tool errors become error tool-result payloads (the model sees them and can
  recover). Fatal errors (`Cancelled`, `BudgetExceeded`, context expired) are
  deferred until every batch event/record is emitted, then the first fatal
  error is returned and the run rolls back conversation/runs/records while
  side effects, audit entries and already-emitted events remain visible.
  Worker panics propagate. Sequential and parallel runs are verified to be
  equivalent for side-effect-free tools. Workflow branches inside one run are
  not merged into this agent-level tool scheduler.
- **Tests and runtime surface.** `p6_agents_test.rs` (10 tests) covers
  `ToolArgs` accessors/errors, `ToolArgs` in a registered tool with audit, run
  ids/events/deferred execution, atomic budgets under concurrency, parallel
  batch execution, the `max_parallel_tools` bound, input-ordered
  results/events/audit, remaining tool-budget capping, fatal error ordering and
  sequential/parallel equivalence. The runtime case `09_p6_agents.nyx` verifies
  provider kwargs and error cases, `limits()`/`set_limits` and 8-call batches
  at `max_parallel_tools` 1 and 4 with identical ordered results (§16).

## 20. Workflows, memory, RAG and vector search / ANN (P5–P6)

Sources: `crates/nyx_agents/src/{workflow,memory,documents,chunking,embedding,
vector,retriever,ann}.rs`; tests `agent_workflow_test.rs` (19), `rag_test.rs`
(10), `p6_ann_test.rs` (5), ANN unit tests (2); examples 05 and 06; ADR-0018.

### Workflows and checkpoints

- **Workflow model.** `Workflow` is an ordered list of `Step`s with
  constructors `Step::tool`, `set`, `template`, `sequence`, `parallel`,
  `conditional`, `retry`, `approval`, `validate`, `function` and `fail`.
  `StepKind` variants: `Tool { tool, arguments, save_as }` (render JSON
  templates against workflow variables, call a registered tool, optionally
  save result), `Set`/`Template`, `Conditional` (through
  `evaluate_condition`), `Sequence`, `Parallel` (branches on scoped threads
  over copies of variables, merged afterwards; branches must not write
  conflicting keys), `Retry` (retries nested steps on transient errors),
  `HumanApproval` (asks the approval handler, stores the boolean decision),
  `ValidateOutput` (validates rendered output against a JSON schema),
  `Function(StepFn)` (Rust closure; not serialisable) and `Fail`.
  Workflows are serialisable to/from JSON except `Step::Function`.
- **Runner and resume.** `WorkflowRunner::new(workflow, Arc<ToolRegistry>)`
  plus `with_approval`, `with_checkpoint(path)`, `with_cancel`, `with_deadline`
  and `with_observer`; `run(initial_vars)` returns step logs, outputs and
  context. With `with_checkpoint`, progress is snapshotted as an atomic-write
  JSON `Checkpoint`; `resume()` / `resume_from(&checkpoint)` continues from the
  recorded step and does not re-execute completed steps. Output schemas and
  `ValidateOutput` steps reject malformed structured results; schema helpers
  (`validate_schema`, `json_eq`, `render_json`) are shared with tool argument
  validation. There is no distributed workflow execution.

### Memory

`MemoryStore` (`new(dim, max_entries)` or
`with_embedder(embedder, max_entries)`) keeps bounded `MemoryEntry` records
(content, metadata, optional embedding) and recalls by keyword overlap and/or
embedding cosine similarity. `remember(content, metadata)` returns an id,
`recall(query, k)` returns `MemoryHit { entry, score }`, and
`entries`/`clear`/`len` inspect or reset it. It is in-process only; no
persistent backend ships in the crate.

### RAG pipeline and exact `VectorIndex`

- **Documents and chunking.** `Document { id, text, metadata }` loaders cover
  JSON arrays, streaming JSONL (`DocumentStream`), CSV (`parse_csv`, typed
  columns) and files (`load_*_file`), plus `preprocess_text`,
  `normalize_whitespace` and `batch_documents`. `ChunkStrategy` supports
  `Fixed { size_chars, overlap_chars }`, `Words { max_words, overlap_words }`,
  `Paragraphs { max_chars }` (packs whole paragraphs and hard-splits oversized
  ones) and `Markdown { max_chars }` (splits at headings outside code fences).
  `chunk_text`/`chunk_documents` produce `Chunk { id, doc_id, index, text,
  metadata }` with deterministic ids (`chunk_key`).
- **Embeddings.** `Embedder` trait (`name`, `dim`, `embed`, `embed_batch`).
  Built-in `HashingEmbedder` hashes word/char n-grams into a fixed-dimension
  normalised vector deterministically with zero dependencies; no learned
  transformer embedding model is bundled.
- **Exact index.** `VectorIndex` stores f32 vectors with JSON metadata and
  supports `Metric::{Cosine, Dot, Euclidean}`, top-k `search`/`search_batch`,
  metadata `Filter` (`Eq`, `Ne`, `In`, `Nin`, `Gt`, `Gte`, `Lt`, `Lte`,
  `Exists`, `Contains`, plus `And`/`Or`/`Not` combinators), `add`, `upsert`,
  `remove`, `len`, `contains`, `metadata` and `vector`. Ties are broken by
  ascending id; search is exact brute force (`O(n*d)`). `Retriever::new(embedder)`
  / `with_metric` indexes documents (chunk + embed + store), searches with
  `search(query, k, filter) -> Retrieved { chunk, score }`, removes documents,
  and `build_context(results, char_budget, ...)` returns
  `RetrievalContext { text, sources, used_chars, truncated }` with bracketed
  source markers and a hard character budget. The retriever uses the exact
  `VectorIndex`.
- **VectorIndex persistence (P6, Rust API).** `to_json`/`from_json`/`save`/`load`
  use format `nyxo.vector_index.v1` (dimension, metric, vectors, metadata).
  Vectors round-trip bit-exactly as f32 via f64 widening; loads validate tag,
  dimension, metric, finiteness, unique ids and metadata shape. Saves are
  atomic via a temporary file and rename (`write_json_atomic`). This
  persistence API is not yet exposed through the `nyx_ai.agents` runtime
  bridge.

### HNSW approximate index (`AnnIndex`, P6)

- **Data structure and configuration.** `nyx_agents::ann::AnnIndex` is a
  from-scratch, zero-dependency Hierarchical Navigable Small World graph over
  the same metrics, filters, scoring formulas and `(score desc, id asc)`
  tie-break as `VectorIndex`. `AnnConfig { dim, metric, m = 16,
  ef_construction = 200, ef_search = 64, seed = 0x243F6A8885A308D3 }`
  (`with_m`, `with_ef_construction`, `with_ef_search`, `with_seed`,
  `validate`; validation ranges dim 1..=16,777,216, m 2..=1024, ef
  1..=100,000). Level generation uses a deterministic SplitMix64 RNG seeded
  from config with a layer cap of 63.
- **Build and search.** Insertion performs greedy descent, a beam search with
  `ef_construction` per visited layer, diversity-heuristic neighbour
  selection, bidirectional links, and pruning to `2*m` neighbours on layer 0
  and `m` above. Search does greedy descent through upper layers then beam
  search with `ef_search` on layer 0; `search_with_ef` overrides the beam
  width. `search_batch` runs queries sequentially inside one call.
- **API and semantics.** `new`, `with_config`, `config`, `dim`, `metric`,
  `add`, `upsert`, `remove`, `len`, `is_empty`, `contains`, `vector`,
  `metadata`, `node_count`, `deleted_count`, `max_level`, `clear`, `search`,
  `search_with_ef`, `search_batch`, `to_json`, `from_json`, `save`, `load`.
  Deletion is a tombstone: deleted nodes stay in the graph as routing hops
  but are never returned. Metadata filters are evaluated only on collected
  candidates while non-matching nodes still route, so selective filters do not
  collapse recall.
- **Persistence.** Format `nyxo.ann_index.v1` stores vectors, metadata,
  adjacency lists, levels, tombstones, entry point, RNG state and config.
  Reload performs strict graph validation (entry/max-level consistency,
  degree bounds, vector dimension/finiteness, unique live ids, empty-index
  consistency); restoring RNG state means continued insertion after reload
  reproduces an uninterrupted build.
- **Boundaries.** No product-quantisation/SIMD distance kernel, no GPU ANN, no
  compaction/rebuild API for tombstones, no concurrent mutation and no
  external vector database adapter. `AnnIndex` is a Rust crate and benchmark
  API at this milestone, not exposed through `nyx_ai.agents`; the retriever
  still uses the exact `VectorIndex`. FAISS and hnswlib are absent on the
  reference host, so there is no external ANN baseline.
- **Measured evidence.** §21 reports the 5 ANN NYXO-only self-check rows
  (unfiltered/filtered/batch search, 128-vector persistence roundtrip and 48
  incremental mutations) and the 2 retriever NYXO-only rows; the exact
  `VectorIndex` rows lose to NumPy/Python as measured (S = 0.155 and 0.379).

## 21. Benchmark methodology, protocol 2.3 and measured results

Authoritative details and raw/pooled data: `benchmarks/ai/RESULTS.md`,
`results/comparison.{md,json}`, `results/raw/run{1..3}_{nyxo,python}.json`,
`AI_BENCHMARK_MANIFEST.json` (manifest 2.3) and `benchmark_protocol.json`
(protocol 2.3).

### Reference host

| Item | Value |
|---|---|
| Host OS / arch | Windows 10 (10.0.19045), x86_64, 8 logical CPUs |
| CPU features detected | SSE2, SSE4.1, SSE4.2, AVX; **no AVX2, no FMA** (runtime backend `avx1-runtime`) |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench` (thin LTO, 1 codegen unit), rustc 1.101.0 (4fe83d837 2026-12-22), cargo 1.101.0 |
| NYXO threads | `NYXO_NUM_THREADS` unset; `nyx_tensor::cpu::configured_threads()` = 8 |
| Python baseline | Python 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0 (`DYNAMIC_ARCH Haswell MAX_THREADS=24`); `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` |
| ONNX Runtime reference | `onnxruntime` 1.30.0, `CPUExecutionProvider` (available: Azure, CPU), session defaults (`intra_op_num_threads=0`, `inter_op_num_threads=0`) |
| ONNX model reference | Hand-encoded IR 7 / opset 17 graph (1,468,511 bytes, SHA-256 `a6e3fcf807cd0efa36df582b4c17b98b1ae9d572374549003aea308185256fed`) from exported checkpoint (`model.safetensors`, 1,183,832 bytes, 17 tensors, SHA-256 `F273BF72F544C3AB051A54C60FBD7CD3FDC964B809123C528315E90E05CA6696`) |
| CUDA | `cuda_available=false`: driver 9.1 loaded, 1 device (GeForce GT 730, 4096 MiB, cc 2.1), no CUDA kernels compiled; requests fail explicitly |
| OpenCL GPU | GeForce GT 730, platform `NVIDIA CUDA`, vendor `NVIDIA Corporation`, driver 391.35, device version `OpenCL 1.1 CUDA`, OpenCL C 1.1, 2 compute units, 1400 MHz, max work-group 1024, 48 KiB local memory, 4096 MiB global, 64-bit addresses; 18 kernels compiled at context open |
| Excluded device | `Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz [Intel(R) OpenCL]` (filtered out by `CL_DEVICE_TYPE_GPU`; never used) |
| Host load | Shared desktop, noisy and bimodal (occasional multi-ms pauses visible in individual reps) |

### Protocol 2.3 rules and verification

- **Three independent fresh-process runs per harness.** All three NYXO runs
  were followed by all three Python runs in the same window (not interleaved).
  Every iteration was timed individually; raw per-rep timings were pooled
  across runs (n = 90 for 30-rep rows, 1,200 for 400-rep ANN search rows, 360
  for 120-rep rows, 30 for 10-rep rows, 45 for 15-rep rows, and 15/6 for the
  5-rep and single-sample-per-run GPU rows). The sequential window and host
  noise mean absolute times are not directly comparable with earlier windows;
  protocol 2.3 re-measured all rows and is authoritative for this milestone.
- **Metrics.** `T_NYXO`/`T_ref` are pooled medians in milliseconds;
  `R_t = T_NYXO / T_ref`; `S = T_ref / T_NYXO = 1 / R_t` (`S > 1` means NYXO
  faster); throughput ratio `R_throughput = P_NYXO / P_ref = 1 / R_t`
  (consistency checked within 1e-3 for every matched row). GPU device time is
  the OpenCL event profiling span; host end-to-end time is separate. No
  cross-domain combined score exists; geomeans are computed only within a
  domain.
- **Fairness split.** Both harnesses use identical deterministic inputs,
  shapes, warmup and iteration counts; matched rows use float32 (float64 only
  for gradcheck rows). NYXO uses its persistent pool with 8 threads and
  runtime-selected AVX1 kernels; Python uses 8 OpenBLAS/OMP threads.
  Disclosed asymmetries: the Python tokenizer row is a pure-Python UTF-8 byte
  round trip (no tokenizer library installed); Python JSON uses CPython's
  C-accelerated `json`; Python vector search uses prebuilt float64 NumPy arrays
  with no metadata handling while NYXO clones JSON metadata per hit; quantized
  matmul compares NYXO's dequantize-inside-call kernel to a reference that
  dequantizes once before timing and runs OpenBLAS SGEMM; fused attention is
  compared to a reference that materialises the S×S score matrix.
- **Verification policy.** Every output is checked against the protocol's
  pre-registered tolerance or self-check; a failure makes
  `compare_results.py` exit non-zero. Default f32 fingerprint tolerance is
  `2e-4 * max(1, |a|, |b|) + 1e-5` on `(numel, first, sum64, abs_sum64)`;
  model logits vs ONNX Runtime use the same tolerance (NYXO GELU uses the
  Abramowitz–Stegun 7.1.26 erf approximation, ORT uses exact erf); greedy rows
  require exact equality of the 24 token ids and `finish_reason=length`.
  The 14 NYXO-only self-check rows require `self_verified=true` plus their
  declared metric bound; the manifest covers every protocol row.
- **Run verification outcome.** `compare_results.py` exits 0: **all 29 matched
  rows PASS, all 14 protocol self-checks PASS, no missing measured or reference
  rows, no self-check failures, worst fingerprint drift 0.0** across the three
  runs (`nyxo_fingerprint_drift`/`python_fingerprint_drift`). Details:
  - Domain A: tensor fingerprints pass (largest `|d_sum|` 2.48e-03 and largest
    `|d_abs_sum|` 4.13e-02, both on
    `tensor.transformer_block.2x128x256_f32`); quantized matmul fingerprints
    pass (largest `|d_sum|` 3.54e-02 on
    `quant.matmul.int8_affine_per_tensor.256x512x256`, largest `|d_abs_sum|`
    5.05e-02 on `quant.matmul.int8_per_channel.256x512x256`); fused causal
    GQA attention matches the materialised reference (`|d_sum|` 1.63e-06,
    `|d_abs_sum|` 8.82e-05).
  - Domain C: all 13 matched rows match ONNX Runtime logits (largest `|d_sum|`
    9.74e-05 and largest `|d_abs_sum|` 1.33e-04, both on
    `model.prefill.t64_f32`, inside tolerance); the greedy row's 24 token ids
    and `finish_reason=length` match exactly.
  - Domain D: tokenizer round-trip and 240,000-byte length match on both
    sides; JSON serialized length is 71,967 bytes with round-trip equality on
    both sides; vector top-1 ids match (`doc-00001` unfiltered, `doc-00011`
    filtered) with scores within 1e-5.
  - Bounds verified: 4 P5 training self-checks (gradcheck MLP max abs error
    3.395e-09 ≤ 1e-5; sampled gradcheck CausalLM 3.108e-10 ≤ 1e-5;
    grad-accum weight diff 2.98e-08 ≤ 2e-4; checkpoint weights diff 0.0 = 0.0
    with optimizer diff 0 and dropout state restored), 2 quantized model rows
    (0.00964 ≤ 0.05; 0.14421 ≤ 0.5), 5 ANN rows (recall@10 error 0.0 ≤ 0.05
    for unfiltered/filtered/batch, persistence mismatches 0, update errors 0),
    SSE decode mismatches 0, and both tool-batch rows mismatches 0.
- **Statistical tests.** Pooled medians come with distribution-free 95%
  CIs; matched rows were compared with Mann–Whitney U and Welch t tests (full
  p-values in `results/comparison.md`). All 29 matched rows have
  Mann–Whitney U p < 0.05; every row except
  `model.engine.generate.greedy_24tok_f32` (p = 0.0015) has p < 0.0001 in this
  window, and all Domain A rows have p < 0.0001. `engine.generate` is flagged
  *close* because 0.95 ≤ S ≤ 1.05.

### Row accounting and per-domain summary

Protocol 2.3 has **66 rows** = 54 CPU rows (29 matched against a reference + 25
CPU NYXO-only) + 12 real OpenCL GPU rows (NYXO-only). **37 rows are NYXO-only**
(25 CPU + 12 GPU) and are never counted as wins or losses. **Matched result:
8 wins / 21 losses out of 29 matched rows.**

| Domain (never combined into one score) | Matched rows | Wins | Losses | Geomean S | Geomean R_t | NYXO-only rows |
|---|---:|---:|---:|---:|---:|---|
| `A_numerical_computing` | 12 | 6 | 6 | 0.627 | 1.594 | 0 (+12 GPU rows, reported separately below) |
| `B_machine_learning_training` | 0 | 0 | 0 | n/a | n/a | 9 |
| `C_model_inference` | 13 | 2 | 11 | 0.294 | 3.406 | 3 (2 quantized model + SSE) |
| `D_ai_data_infrastructure` | 4 | 0 | 4 | 0.072 | 13.974 | 7 (2 retriever + 5 ANN) |
| `E_agents_orchestration` | 0 | 0 | 0 | n/a | n/a | 6 (4 prior + 2 tool-batch) |

### Domain A — matched NYXO CPU vs NumPy/OpenBLAS

Release `nyx_ai_bench` vs Python 3.14.7 / NumPy 2.5.2 / scipy-openblas
0.3.34.0.0 (`OPENBLAS_NUM_THREADS=8`); NYXO persistent pool 8 threads, AVX1
kernels.

| Benchmark | NYXO ms (95% CI) | Ref ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 2.340 [2.262, 2.428] | 2.054 [2.031, 2.085] | 1.139 | 0.878 | loss |
| `tensor.bmm.8x128x128_f32` | 0.4636 [0.4552, 0.4773] | 0.7314 [0.7267, 0.7391] | 0.634 | 1.578 | **win** |
| `tensor.softmax.256x1024_f32` | 2.064 [2.053, 2.090] | 3.036 [2.942, 3.154] | 0.680 | 1.471 | **win** |
| `tensor.layernorm.256x512_f32` | 0.3325 [0.3287, 0.3488] | 0.5090 [0.5059, 0.5110] | 0.653 | 1.531 | **win** |
| `tensor.embedding.8192x256_idx128x64_f32` | 2.150 [2.125, 2.180] | 2.271 [2.253, 2.305] | 0.947 | 1.056 | **win** |
| `tensor.attention.4x4x128x64_f32` | 5.380 [5.287, 5.475] | 5.778 [5.689, 5.872] | 0.931 | 1.074 | **win** |
| `tensor.mlp.128x512_2048_relu_f32` | 8.126 [7.902, 8.517] | 5.519 [5.426, 5.755] | 1.472 | 0.679 | loss |
| `tensor.transformer_block.2x128x256_f32` | 11.649 [11.446, 12.072] | 9.123 [9.032, 9.311] | 1.277 | 0.783 | loss |
| `quant.matmul.int8_per_channel.256x512x256` | 5.321 [5.294, 5.373] | 0.6210 [0.6147, 0.6276] | 8.569 | 0.117 | loss |
| `quant.matmul.int8_affine_per_tensor.256x512x256` | 7.623 [7.576, 7.683] | 0.6217 [0.6177, 0.6263] | 12.263 | 0.082 | loss |
| `quant.matmul.int4_group32.256x512x256` | 11.328 [11.289, 11.378] | 0.6167 [0.6127, 0.6221] | 18.371 | 0.054 | loss |
| `attention.fused.causal_gqa.4x4x128x64_f32` | 3.440 [3.377, 3.488] | 13.075 [12.950, 13.216] | 0.263 | 3.801 | **win** |

Breakdown: tensor kernels 5/8 wins (geomean S = 1.082, R_t = 0.924);
quantized matmul 0/3 wins (geomean S = 0.080, R_t = 12.451; **not equal
work** — NYXO dequantizes packed weights inside every timed call with a scalar
kernel, while the reference mirrors quantization once before timing and runs
OpenBLAS SGEMM on pre-dequantized f32 weights; weight bytes 132,096 / 131,080 /
81,920 vs 524,288 f32 bytes, ratios 3.97× / 4.00× / 6.40×); fused attention 1/1
win (S = 3.801 vs a materialised NumPy reference; **explicitly not
FlashAttention**). All 12 rows have p < 0.0001.

### Domain B — NYXO-only training rows (no external baseline)

No PyTorch/transformers/JAX/PEFT training baseline exists on this host; these
nine rows are single-host NYXO measurements with no win/loss ratio.

| Benchmark | NYXO ms (95% CI) | Key metrics |
|---|---:|---|
| `mlp.train_step.b128_512_512_10_adamw_f32` | 17.605 [17.418, 17.762] | 56.80 steps/s, 267,786 params, loss 1.975 -> 1.607 |
| `mlp.forward_backward.b128_512_512_10_f32` | 8.427 [8.281, 8.539] | 118.67 steps/s |
| `mlp.optimizer_step.adamw_512x512_f32` | 9.054 [9.003, 9.104] | 110.45 steps/s |
| `causal_lm.train_step.b1x32_f32` | 25.477 [24.703, 25.742] | 39.25 steps/s, 295,552 params, loss 5.535 -> 1.028 |
| `gradcheck.mlp.b4x8_8_12_4_f64` | 10.869 [10.822, 11.004] | 92.01 passes/s, checked 192/192, failed 0, max_abs_error 3.395e-09, max_rel_error 1.376e-05, `self_verified=true` |
| `gradcheck.causal_lm.b1x5_f64_sampled` | 5.151 [5.117, 5.210] | 194.15 passes/s, checked 8/1296, failed 0, max_abs_error 3.108e-10, max_rel_error 5.440e-07, `self_verified=true` |
| `causal_lm.lora_train_step.b1x32_f32` | 18.839 [18.701, 19.043] | 53.08 steps/s, 322,176 params, LoRA 26,624 params / 12 modules (rank 8), loss 6.039 -> 4.313 (decreased=true) |
| `trainer.grad_accum.b7x8_accum3_f32` | 5.983 [5.905, 6.093] | 167.14 epochs/s, params 2224, optimizer_steps 2, loss diff 0.00e+00, grad-norm diff 2.75e-08, weight diff 2.98e-08, `self_verified=true` |
| `trainer.checkpoint_roundtrip.b1x8_f32` | 19.237 [19.124, 19.272] | 51.98 roundtrips/s, checkpoint_bytes 3,552,383, optimizer_steps 3, weights diff 0.0, optimizer diff 0.0, dropout_state_restored=true (4 sites), `self_verified=true` |

Protocol 2.3 self-checks are the two gradcheck rows, grad-accum and checkpoint
roundtrip (all PASS); the LoRA row is verified by the protocol inequality
`loss_last < loss_first` (6.039048 -> 4.313286, PASS).

### Domain C — matched vs ONNX Runtime 1.30.0 and NYXO-only rows

Both harnesses execute the same deterministic tiny `CausalLM` (295,552
parameters, seed 7: 2 layers, hidden 128, FF 256, 4 query heads, 2 KV heads,
head dim 32, vocab 512, max seq 64, RMSNorm, RoPE, GELU, tied embeddings, f32)
with identical token ids and greedy loop. NYXO runs the module `CausalLM`
under `no_grad` or the plain-tensor `CausalLMEngine`; the reference is ONNX
Runtime 1.30.0 `CPUExecutionProvider` on the hand-encoded graph.

| Benchmark | NYXO ms (95% CI) | ORT ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `model.forward.b1x32_f32` | 4.771 [4.633, 4.824] | 0.8002 [0.6998, 0.8383] | 5.963 | 0.168 | loss |
| `model.forward.b4x32_f32` | 13.124 [13.033, 13.245] | 1.883 [1.655, 2.052] | 6.970 | 0.143 | loss |
| `model.kv_cache_decode.24steps_f32` | 35.423 [35.201, 35.551] | 9.655 [9.419, 9.930] | 3.669 | 0.273 | loss |
| `model.generate.greedy_24tok_f32` | 40.786 [40.566, 41.005] | 9.922 [9.790, 10.475] | 4.111 | 0.243 | loss |
| `model.prefill.t8_f32` | 2.337 [2.315, 2.407] | 0.6310 [0.4664, 0.6359] | 3.703 | 0.270 | loss |
| `model.prefill.t32_f32` | 4.559 [4.471, 4.653] | 1.022 [0.8371, 1.029] | 4.461 | 0.224 | loss |
| `model.prefill.t64_f32` | 7.720 [7.645, 7.796] | 1.507 [1.288, 1.552] | 5.124 | 0.195 | loss |
| `model.decode_step.ctx8_f32` | 1.425 [1.411, 1.443] | 0.3634 [0.3603, 0.3696] | 3.921 | 0.255 | loss |
| `model.decode_step.ctx32_f32` | 1.787 [1.770, 1.814] | 0.3995 [0.3835, 0.4434] | 4.474 | 0.224 | loss |
| `model.decode_step.ctx60_f32` | 2.006 [1.982, 2.038] | 0.3937 [0.3905, 0.4030] | 5.095 | 0.196 | loss |
| `model.engine.forward.b1x32_f32` | 1.626 [1.617, 1.651] | 0.8331 [0.7847, 1.020] | 1.952 | 0.512 | loss |
| `model.engine.decode_step.ctx32_f32` | 0.3515 [0.3504, 0.3528] | 0.3846 [0.3787, 0.4270] | 0.914 | 1.094 | **win** |
| `model.engine.generate.greedy_24tok_f32` | 9.702 [9.671, 9.754] | 9.895 [9.721, 10.292] | 0.981 | 1.020 | **win** (close, p = 0.0015) |

Module `CausalLM` loses all 10 rows (S = 0.143–0.273, 3.7×–7.0× slower). The
plain-tensor engine removes most of that overhead (forward 1.626 ms vs
4.771 ms for the module), still loses `engine.forward` (S = 0.512), and wins
single-token decode at cached context 32 (S = 1.094) and greedy 24-token
generation (S = 1.020, flagged close, 4.20× faster than the module path).
Both engine wins and all logits are verified against ONNX Runtime; the 24
greedy token ids and `finish_reason=length` match exactly. Domain C NYXO-only
rows (3) are the two quantized model self-checks and the SSE decode row:

| Benchmark | NYXO ms (95% CI) | Engine | Weight bytes (ratio vs f32 linear) | Max abs logit diff vs f32 engine | Bound | Self-check |
|---|---:|---|---:|---:|---:|---|
| `model.quant.int8_per_channel.forward.b1x32` | 2.513 [2.505, 2.552] | INT8 per-channel symmetric | 762,368 (1.895×) | 0.00964 | 0.05 | PASS |
| `model.quant.int4_group32.forward.b1x32` | 3.847 [3.826, 3.904] | INT4 group-32 symmetric | 670,208 (2.155×) | 0.14421 | 0.5 | PASS |

f32 linear weight bytes = 1,444,352 (7 quantized linear layers cover 229,376
of 295,552 parameters; embeddings, tied LM head and norms remain f32, so the
whole-model ratio is smaller than the linear-only ratio). Throughput: 12,734
tokens/s (INT8) and 8,318 tokens/s (INT4) at B=1, S=32. The f32 engine runs
this workload in ~1.626 ms, so scalar packed dequantization is slower here;
no external quantized runtime was executed and these rows measure accuracy and
memory compression, not a speed claim.

| Benchmark | NYXO ms (95% CI) | Rate | Stream | Decode check | Self-check |
|---|---:|---:|---|---|---|
| `agent.sse.decode_openai_stream_128deltas` | 0.8164 [0.8129, 0.8284] | 156,795 delta events/s (26.8 MB/s) | 21,946 bytes, 128 deltas, 130 events, fed in 97-byte chunks | 786 output bytes exact, finish=`stop`, model=`gpt-bench` | mismatches 0 ≤ 0 -> PASS |

This SSE row times `OpenAiStreamDecoder`/`SseParser` in memory (no network,
TLS or provider) and is NYXO-only (n = 360).

### Domain D — matched vs Python and NYXO-only rows

| Benchmark | NYXO ms (95% CI) | Python ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | 359.952 [357.699, 361.075] | 2.883 [2.871, 2.913] | 124.860 | 0.008 | loss |
| `agent.json.stringify_parse_512records` | 47.928 [47.878, 47.988] | 2.668 [2.644, 2.691] | 17.962 | 0.056 | loss |
| `agent.vector_index.cosine_2048x128_top10` | 1.284 [1.278, 1.288] | 0.1992 [0.1988, 0.1997] | 6.446 | 0.155 | loss |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.2132 [0.2130, 0.2135] | 0.0808 [0.0807, 0.0811] | 2.638 | 0.379 | loss |

All four lose (geomean S = 0.072, R_t = 13.974) as measured. Python
tokenization is a pure-Python UTF-8 byte-list round trip (no tokenizer library
installed); Python JSON uses CPython's C-accelerated stdlib `json`; Python
vector search uses NumPy float64 dot/norm over prebuilt arrays with no metadata
handling while NYXO clones JSON metadata per hit. NYXO's implementations are
in-crate, zero-dependency Rust.

Domain D also has 7 NYXO-only rows. The two retriever rows measure:
`agent.retriever.hashing256_search_top5` 0.2788 ms (3,587 queries/s, top doc
`doc-004`) and `agent.retriever.build_context_900chars` 0.2863 ms (3,493
contexts/s, 624 chars of the 900-char budget returned). The five ANN rows use
the deterministic HNSW graph (`M=16`, `ef_construction=200`, `ef_search=64`)
over 2,048 clustered 128-d float32 vectors (32 clusters × 64 noisy points,
`det_f32`) and 32 held-out queries, with recall@10 checked against NYXO's own
exact `VectorIndex`; the build is untimed (454.8 ms median):

| Benchmark | NYXO ms (95% CI) | Rate | Verification / key metrics | Self-check |
|---|---:|---:|---|---|
| `agent.ann.cosine_2048x128_top10` | 0.0788 [0.0786, 0.0801] | 12,690.36 queries/s | recall@10 1.000 (error 0.000 ≤ 0.05) on 32 queries, top-1 `doc-00515` score 0.998667, n = 1,200 | recall error 0.0 ≤ 0.05 -> PASS |
| `agent.ann.cosine_2048x128_top10_filtered` | 0.0842 [0.0841, 0.0843] | 11,876.48 queries/s | filtered recall@10 1.000 (error 0.000 ≤ 0.05), filter `group=3` (256 of 2,048 match), top-1 `doc-00515`, n = 1,200 | filtered recall error 0.0 ≤ 0.05 -> PASS |
| `agent.ann.cosine_2048x128_batch32_top10` | 2.721 [2.710, 2.737] | 11,760.6 queries/s | 32 queries per iteration, 85.1 µs/query, recall@10 1.000 (error 0.000 ≤ 0.05), n = 360 | recall error 0.0 ≤ 0.05 -> PASS |
| `agent.ann.persistence_save_load_128x128` | 48.392 [48.182, 48.614] | 20.66 roundtrips/s | 128-vector index, `nyxo.ann_index.v1`, 262,587 bytes, reloaded `to_json()` identical (mismatches 0), n = 30 | mismatches 0 = 0 -> PASS |
| `agent.ann.incremental_update_2048x128` | 13.469 [12.764, 15.834] | 3,563.83 mutations/s | 48 mutations/iter (16 removes + 16 inserts + 16 upserts); live 2064, nodes 3088, tombstones 1024, errors 0, n = 90 | update errors 0 = 0 -> PASS |

Honest reading: recall@10 is 1.000 on this clustered synthetic dataset, not a
claim for arbitrary distributions; single-query HNSW search is 0.0788 ms vs
1.284 ms for the exact `VectorIndex` on the same data in this window (same NYXO
engine, informational only; the exact row is matched vs Python);
`search_batch` is sequential inside one call; and the persistence row uses
128 vectors because a 2,048-vector JSON round trip costs about 10 s, dominated
by `nyx_json`.

### Domain E — NYXO-only agent/orchestration rows

No external agent framework baseline exists on this host; all six rows are
NYXO-only. Rows 1–4 predate P6; rows 5–6 are the P6 tool-batch self-checks.

| Benchmark | NYXO ms (95% CI) | Key metrics |
|---|---:|---|
| `agent.tool_dispatch.add_sequential` | 0.0020 [0.0020, 0.0021] | 500,000 calls/s |
| `agent.tool_dispatch.add_concurrent_8threads` | 6.524 [6.493, 6.635] | 1,226,166 calls/s (8 threads × 1,000 calls/iter) |
| `agent.streaming.mock_text_315bytes` | 0.0153 [0.0152, 0.0153] | 65,359 runs/s (27 events/run) |
| `agent.workflow.parallel8_plus1` | 0.7495 [0.7464, 0.7547] | 1,334 workflows/s (9 tool steps) |
| `agent.tool_batch.mock8_sleep2ms_sequential` | 20.094 [19.577, 20.656] | 398 calls/s, 8 calls × 2 ms sleep, `max_parallel_tools=1`, mismatches 0, `self_verified=true` |
| `agent.tool_batch.mock8_sleep2ms_workers4` | 7.064 [6.772, 7.218] | 1,132 calls/s, 8 calls × 2 ms sleep, `max_parallel_tools=4`, mismatches 0, `self_verified=true` |

Rows 5 and 6 run the same MockProvider-backed `Agent::run` with eight tool
calls that each sleep 2 ms and double their integer argument; the 4-worker run
gives a ~2.84× wall-time reduction with all results verified in input order
(16 ms / 4 ms sleep floors dominate, so this measures batch scheduling and
ordered fan-in, not CPU throughput; n = 45 each).

### Real OpenCL GPU rows and NYXO GPU-vs-CPU comparison

These 12 rows ran on the real OpenCL GPU after `GpuContext::verify_execution()`
passed; every kernel/transfer output was downloaded and compared against the
native CPU result (`result_verified=true` in the manifest). No reference GPU
framework (PyTorch/CuPy) is installed, so there is **no external GPU comparison**
and all GPU rows are NYXO-only.

| Benchmark | Device ms (95% CI) | Host e2e ms | Rate | Verified |
|---|---:|---:|---:|---|
| `gpu.startup.open_context_cold` | 53.144 [52.349, 54.627] | same (host wall clock) | 18.8 | device self-test (`program_build_ms` median 3.73) |
| `gpu.startup.open_context_warm` | 33.479 [30.141, 39.643] | same (host wall clock) | 29.9 | device self-test (`program_build_ms` median 1.38) |
| `gpu.transfer.h2d_4MB_f32` | 1.439 [1.431, 1.447] | 1.727 | 694.9 | bit-exact round trip |
| `gpu.transfer.d2h_4MB_f32` | 1.424 [1.414, 1.433] | 1.646 | 702.0 | bit-exact round trip |
| `gpu.elementwise.add_1M_f32` | 1.005 [1.004, 1.014] | 1.109 | 994.7 | max abs diff 0.0 (tol 1e-06) |
| `gpu.elementwise.silu_1M_f32` | 0.7769 [0.7755, 0.7953] | 0.860 | 1,287.2 | max abs diff 0.0 (tol 1e-05) |
| `gpu.gemv.1024x1024_f32` | 0.4140 [0.4131, 0.4157] | 0.483 | 2,415.6 | max abs diff 1.5e-05 (tol 0.005) |
| `gpu.gemm.512x512_f32` | 9.235 [9.228, 9.249] | 9.633 | 108.3 | max abs diff 0.0 (tol 0.005) |
| `gpu.reduction.sum_1M_f32` | 0.4250 [0.4190, 0.4424] | 0.425 | 2,352.7 | max abs diff 0.0 (tol 0.25) |
| `gpu.softmax.256x1024_f32` | 0.2949 [0.2947, 0.2950] | 0.368 | 3,391.4 | max abs diff 0.0 (tol 1e-05) |
| `gpu.layernorm.256x512_f32` | 0.2341 [0.2339, 0.2344] | 0.294 | 4,271.8 | max abs diff 1e-06 (tol 0.001) |
| `gpu.attention.4x4x128x64_f32` | 40.295 [40.248, 40.935] | 41.383 | 24.8 | max abs diff 0.0 (tol 0.002) |

NYXO-internal GPU-vs-CPU information (not an external win/loss):

| GPU row | CPU row | GPU kernel ms | GPU e2e ms | NYXO CPU ms | S_cpu/gpu_kernel | S_cpu/gpu_e2e | GPU faster (kernel / e2e) |
|---|---|---:|---:|---:|---:|---:|---|
| `gpu.gemm.512x512_f32` | `tensor.matmul.512x512_f32` | 9.235 | 9.633 | 2.340 | 0.253 | 0.243 | no / no |
| `gpu.softmax.256x1024_f32` | `tensor.softmax.256x1024_f32` | 0.295 | 0.368 | 2.064 | 7.001 | 5.602 | yes / yes |
| `gpu.layernorm.256x512_f32` | `tensor.layernorm.256x512_f32` | 0.234 | 0.294 | 0.333 | 1.420 | 1.130 | yes / yes |
| `gpu.attention.4x4x128x64_f32` | `tensor.attention.4x4x128x64_f32` | 40.295 | 41.383 | 5.380 | 0.134 | 0.130 | no / no |

On this entry-level GT 730 (2 compute units, OpenCL 1.1), the GPU beats NYXO's
own CPU on softmax (7.00× kernel) and LayerNorm (1.42× kernel) but is slower
on GEMM (0.253×) and the straightforward per-query attention kernel (0.134×,
not FlashAttention).

## 22. Verification, tests, limitations, history and roadmap

### Test inventory and verification runs

`cargo test --offline --workspace` on 2026-12-28 passed **340 tests, 0 failed,
0 ignored** (48 added over the P5 total of 292: 12 `nyx_agents` in-crate unit
tests and 36 P6 integration tests). Existing non-AI tests remain in place.
The AI test inventory (from `docs/ai/STATUS.md`) is:

| Suite | Count |
|---|---:|
| `nyx_tensor` integration tests | 15 CPU + 10 GPU (`gpu_tests.rs`) |
| `nyx_autograd` integration tests | 16 (13 `autograd_tests.rs` + 3 `gradcheck_api_test.rs`) |
| `nyx_nn` integration tests | 79 (50 existing + 18 `p4_test.rs` + 5 `p4_interop_test.rs` + 6 `p5_training_test.rs`) |
| `nyx_agents` in-crate unit tests | 12 (2 ANN, 2 provider, 6 SSE, 2 WinHTTP) |
| `nyx_agents` integration tests | 83 (`provider_tools_test` 18, `rag_test` 10, `agent_workflow_test` 19, `p6_transport_test` 21, `p6_ann_test` 5, `p6_agents_test` 10) |
| `nyx_aig` integration tests | 27 |
| `nyx_runtime` AI cases (`.nyx`, byte-exact) | 9 programs + harness test (`09_p6_agents.nyx` added); runtime AI unit tests are included in the crate total |
| Native AI tests (`native_passes.rs`) | 7 (3 CSE/planning + 4 AOT tensor compiler) |
| Executable `.nyx` examples (`examples/ai/`) | 10 (`09_aot_tensors.nyx` runs under interpreter and AOT) |
| Benchmark rows / matched reference rows | 54 CPU + 12 GPU / 29 matched |
| Independent interop fixtures | 101 files generated by `benchmarks/ai/interop_fixtures.py` |

Other verification evidence:

- **Benchmark verification:** `python benchmarks/ai/compare_results.py` exits 0
  with all 29 matched rows PASS, all 14 self-checks PASS, manifest 2.3 covering
  all 66 rows, zero missing rows and worst fingerprint drift 0.0. Full per-row
  evidence is in §21 and `benchmarks/ai/RESULTS.md`.
- **Runtime cases:** `cargo test --offline -p nyx_runtime --test ai_runtime`
  compares all 9 `.nyx` cases against `.expected` files byte-for-byte (after
  trimming the trailing newline). The P6 case `09_p6_agents.nyx` exercises
  provider kwargs/error cases, limits get/set and 8-call batches at
  `max_parallel_tools` 1 and 4.
- **AOT parity:** `09_aot_tensors.nyx` produces byte-identical output under
  the interpreter and AOT; all 18/18 canonical language AOT suites rebuilt with
  the P3 compiler keep their pre-P3 checksums; the P3 differential batch
  (24 invalid-shaped + 20 valid programs) rejected 22/24 invalid programs with
  expected static errors (the other 2 are semantically valid), matched all 20
  valid numeric/structure outputs, with one intentional divergence
  (`gpu_available()` folds to `False` in AOT). See §15 and ADR-0015.
- **Interop fixtures:** 101 independently generated files (Python stdlib +
  NumPy only) validate Safetensors, GGUF v3, ONNX subset, tokenizer JSON and
  Hugging Face Llama-subset fixtures; malformed files are rejected explicitly.
  ONNX Runtime executes the NYXO-written ONNX fixture as an external sanity
  check, and the 13 model rows validate the exported checkpoint against the
  hand-encoded ONNX graph. See §11 and `docs/ai/INTEROP.md`.

### Live HTTPS evidence (2026-12-28)

- `NYXO_LIVE_HTTPS=1 cargo test ... winhttp_live_https_certificate_validation`
  passed a real `POST https://httpbin.org/post` returning HTTP 200 (the test is
  skipped by default when `NYXO_LIVE_HTTPS` is not set).
- A local Python TLS server with self-signed, expired and wrong-host
  certificates observed the TLS connection attempt (`server_connections=1` in
  each case) and the WinHTTP client rejected each with Windows error 12175 and
  the mapped `TLS certificate validation failed for '<host>'` message.
- A `POST https://example.com/` validated TLS and returned HTTP 405 (method
  not allowed), confirming the request reached the server over validated
  HTTPS.
- **No hosted LLM API request was executed** (no API key available). Provider
  retries, rate limiting and SSE streaming are verified against local HTTP
  servers and fixtures, not live inference services.

### Limitations and non-goals

- **Scope of execution:** CPU-first implementation. There are no CUDA kernels
  compiled in this build (driver is probed, CUDA requests fail explicitly) and
  CUDA performance is neither measured nor claimed. The OpenCL 1.1 backend is a
  separate `nyx_tensor::gpu` API and is not wired into `Tensor`, autograd,
  `nyx_nn` modules, `nyx_aig` dispatch or AOT compilation. OpenCL GEMM and
  attention are slower than NYXO CPU on the reference GT 730; softmax and
  LayerNorm are faster; no external GPU framework comparison exists.
- **AOT compiler:** supports only the CPU `nyx_ai` tensor subset (tensors,
  creation, elementwise/activations, views, reductions, softmax, matmul,
  concat/split, introspection); `Var`/autograd, `nn`, `optim`, `losses`,
  `formats`, `agents`, `data` and `graph` are rejected by AOT and run on the
  interpreter/VM. No OpenCL/CUDA in AOT; no AOT tensor performance benchmark
  row; no exceptions/slices/generators/closures beyond pre-existing AOT limits;
  transcendental results can differ by ~1 ulp from interpreter libm; static
  validation only rejects when facts are statically known.
- **Models and training:** all model rows use a tiny 295,552-parameter random
  seed-7 `CausalLM` for numerical/timing verification only; no production-scale
  model, long context (>64 tokens), paged attention or speculative decoding.
  Training is F32-only; mixed precision/AMP/fp16/bf16 compute and loss scaling
  are not implemented, and `Trainer::new` rejects non-F32 model configs
  explicitly. `Embedding(padding_idx)` does not zero the padding row at
  construction. There are no higher-order gradients/HVPs, gradient
  checkpointing or in-place mutation tracking in autograd; no fused optimizer
  kernels, distributed/data-parallel training, quantized training, QLoRA/PEFT
  tooling or checkpoint sharding.
- **Inference and quantization:** CPU-only inference; weight-only INT8/INT4
  with a scalar packed dequantize-and-FMA kernel (no integer GEMM, activation
  quantization, vectorized packing or quantized training). Quantized model
  rows are NYXO-only accuracy/memory self-checks; no external quantized
  runtime was executed. `fused_attention` is a real CPU online-softmax kernel
  but explicitly **not FlashAttention** (no GPU kernel, SRAM tiling, vectorized
  exp, backward pass or Tensor Cores).
- **Interoperability:** Safetensors, GGUF v3, ONNX, ByteLevel-BPE tokenizer
  JSON and Hugging Face Llama-subset support are validated subsets, not full
  format implementations. No sharded checkpoints, llama.cpp loading, GGML
  quant types beyond Q8_0, sentencepiece/tiktoken/full HF tokenizers, MoE,
  sliding window, RoPE scaling, QK-norm or real production checkpoints were
  validated. Python `safetensors`/`onnx`/`gguf`/`tokenizers`/`transformers`
  packages are not installed; ONNX Runtime is the only external model
  reference.
- **Agents, security and RAG:** built-in HTTPS is Windows-only (WinHTTP);
  non-Windows `nyx_agents` is plain `http://` unless a TLS-capable transport
  is injected. No proxy authentication, client certificates, HTTP/2, redirects
  or chunked trailers are tested/claimed. Tool cancellation is cooperative;
  sandboxing is path confinement for built-in file tools, not OS/container
  isolation; workflow execution is in-process (no distributed workflows);
  `MemoryStore` is in-process only; no hosted LLM API request was tested. ANN
  and `VectorIndex` JSON persistence are Rust APIs/benchmark harness features,
  not exposed through `nyx_ai.agents` in this milestone; ANN has no SIMD
  kernel, GPU execution, compaction/rebuild, concurrent mutation or external
  vector DB adapter, and `search_batch` is sequential; the retriever uses the
  exact index. FAISS/hnswlib and external agent/SSE frameworks are absent, so
  those rows are NYXO-only self-checks.
- **Benchmarking:** the host is shared, noisy and bimodal; the three NYXO runs
  were followed by the three Python runs (sequential, not interleaved), and
  absolute times are not window-independent. Quantized-matmul and
  fused-attention rows are disclosed as not equal algorithmic work. Only
  in-process library timing is measured (plus GPU host e2e); no process
  RSS/peak memory, cold CLI latency, external GPU baseline, PyTorch/transformers
  baseline or long-context comparison exists. Fingerprints are
  `(numel, first, sum64, abs_sum64)` plus semantic fields, not per-element
  tensor comparisons. No AOT performance rows were added.
- **Dependencies and platform:** the offline registry has only the four
  external crates `num-bigint`, `num-integer`, `num-traits` and `autocfg`
  (used for language bignum semantics); no new crate was added in P1–P6.
  `winhttp.dll` and `OpenCL.dll`/`libOpenCL.so` are loaded dynamically.
- **Non-goals:** no PyTorch sidecar/Phase-0 directives (`@web`, `@gpu`, `@test`,
  etc.), no replacement of the frozen 0.1.0 language baseline or its canonical
  benchmarks, no invented external baselines, no host-language code generation
  from model output, and no claims for features not implemented or tested.

### Historical comparison (protocol 2.1 → 2.2 → 2.3) and superseded reports

The prior Mission 1 report at commit `f93254b` (16 numbered sections, 232
tests, 28 NYXO rows, 12 matched, 0/12 matched wins) predates the P1–P6 work and
is historical only; this 22-section report and protocol 2.3 supersede it.
Within Mission 2, every window re-measured all rows on the shared host, so the
absolute times and geomeans differ partly from re-measurement noise and partly
from new rows; each newer window supersedes the previous one for current
documentation:

| Protocol / milestone | Rows | Matched A/C/D geomean S | Notes |
|---|---:|---|---|
| 2.1 / P4 (`db2afbf`, `7b36007`) | 53 | 0.657 / 0.312 / 0.084 | P4 inference, quantization, interop rows; P5 and P6 rows absent |
| 2.2 / P5 (`3530f49`, `b766538`) | 58 | 0.598 / 0.297 / 0.075 | Adds P5 gradcheck/LoRA/accumulation/checkpoint rows; P6 rows absent |
| 2.3 / P6 (`f7114a6`, `2ac4f75`, this report) | 66 | 0.627 / 0.294 / 0.072 | Adds 8 P6 rows; 14 self-checks; 340 tests; authoritative for this milestone |

The matched win count stayed 8/29 across the current protocol windows; the
geomean shifts (for example Domain A 0.598 → 0.627) reflect the re-measured
pooled window and changed row set, not a claim of a controlled speedup. The
frozen 0.1.0 baseline (`bd7879d`, `release/nyxo.exe` SHA-256
`ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`), ADRs
0001–0010 and canonical language benchmarks remain untouched.

### Roadmap and revisit criteria

These are conditional follow-ups, not claims of delivered work:

- **Non-Windows TLS and transport features:** revisit built-in HTTPS on
  non-Windows only with a zero-dependency platform API path or an approved TLS
  dependency; add proxy authentication, HTTP/2, redirects, client certificates
  or chunked trailers only with real tests.
- **Live providers:** run a reproducible hosted-provider test when an API key
  and network path are available; reconsider transport retry defaults only if
  production callers need them without opting in.
- **ANN and vector search:** add compaction/rebuild, SIMD distance kernels,
  parallel batch search and an external vector-database adapter; re-run ANN
  rows against FAISS/hnswlib if installed so they can become matched rows;
  expose `VectorIndex` persistence/`AnnIndex` through the runtime when a
  language-level use case is specified.
- **GPU and CUDA:** wiring the OpenCL backend into `Tensor`/autograd/`nyx_nn`/
  `nyx_aig`/AOT, or adding CUDA, requires a new ADR and real-device
  verification plus parity tests; improving GPU GEMM/attention is a separate
  optimization target. No CUDA claim can be made without a compiler/toolkit
  and measured kernels.
- **Measured losses:** close the disclosed gaps (GEMM/MLP/transformer-block and
  `engine.forward` performance; quantized-matmul scalar dequantization;
  tokenizer/JSON/vector search) only with new measured runs and without
  changing benchmark definitions post hoc.
- **Training and model scope:** mixed precision, higher-order gradients,
  fused optimizers, distributed training, and real production-model/format
  validation remain future work; any addition needs tests, docs, ADRs and
  honest benchmark rows.
- **Benchmarking:** when PyTorch/transformers/FAISS/hnswlib/PEFT or a GPU
  framework are installed, add matched references rather than estimates; add
  process memory/RSS and interleaved-run methodology as a documented protocol
  revision.
