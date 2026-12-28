# NYXO Ultimate AI Language Report — Omniversal Milestone (P1–P13)

**Date:** 2026-12-28
**Repository:** `cursedheist-byte/nyxo-programming-language` (branch `main`, remote `origin`)
**Frozen 0.1.0 baseline (untouched):** commit `bd7879d`; `release/nyxo.exe` SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`; historical 0.1.0 evidence, ADRs 0001–0010 and the canonical language benchmarks remain at that commit and were never rebuilt, rewritten or removed.
**Milestone head documented here:** commit `5227626` (P13 security hardening and deterministic fuzz-style regression tests), pushed to `origin/main`.
**Supersedes:** [`NYXO_AI_ECOSYSTEM_REPORT.md`](NYXO_AI_ECOSYSTEM_REPORT.md) (Mission 2, protocol 2.3, milestone head `2ac4f75`) for current-state reporting. The earlier report and its protocol-2.3 measurements remain as historical evidence and are not rewritten.

This report is written from the actual code, test runs and saved benchmark results in this repository. Every number below was measured on the reference host described in Section 15, or is explicitly labelled as unmeasured, unavailable or not installed. The authoritative detailed benchmark evidence is in [`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md), [`benchmarks/ai/results/comparison.json`](../../benchmarks/ai/results/comparison.json) and [`benchmarks/ai/AI_BENCHMARK_MANIFEST.json`](../../benchmarks/ai/AI_BENCHMARK_MANIFEST.json); component documents are in [`docs/ai/`](README.md) and architecture decision records in [`docs/adr/`](../adr/README.md).

This report is committed and pushed on `main` as the direct child of `5227626`. A byte-identical copy (`NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md`, verified by SHA-256 at delivery) is placed on the Desktop.

---

## Executive summary

NYXO is a Python-3-compatible language runtime (frozen 0.1.0 baseline) with a **native, CPU-first AI stack built as zero-external-dependency Rust crates**, exposed through the `nyx_ai` language package and the `nyxo` CLI. P1–P13 completed the AI-native platform: numerical computing with a real OpenCL GPU backend, reverse-mode autograd and verified training, a transformer/inference engine with weight-only quantization, multimodal preprocessing, model-format interop, agents with built-in HTTPS and streaming, exact and approximate vector/RAG search, a columnar data engine, explicit OpenCL execution of the `nyx_aig` compiler graph, CLI scaffolding/deployment/doctor tooling, VS Code integration, and a security/fuzz hardening pass.

| Measure | Result on the reference host |
|---|---|
| Workspace tests after P13 | **432 passed, 0 failed, 0 ignored** (`cargo test --offline --workspace`, 2026-12-28) |
| AI/data/media crates with zero external dependencies | **8**: `nyx_tensor`, `nyx_autograd`, `nyx_json`, `nyx_nn`, `nyx_agents`, `nyx_aig`, `nyx_media`, `nyx_data` |
| Benchmark protocol | **Protocol 2.5**, 75 rows = 63 CPU rows (38 matched + 25 NYXO-only) + 12 OpenCL GPU rows (NYXO-only), 6 separate domains, no combined score |
| Matched reference results (38 rows) | **13 wins, 25 losses**; 37/38 rows p < 0.05, one close (`data.sort_200k_rows`, S = 0.984, p = 0.5201) |
| Protocol self-checks | **14/14 PASS** (2 quantized model, 4 training, 5 ANN, 1 SSE, 2 tool-batch) |
| Benchmark integrity | `all_verified = true`, `manifest_ok = true`, fingerprint drift **0.0** for both harnesses, no missing rows |
| Executable examples | **10** `examples/ai/*.nyx` programs; **10** byte-exact AI runtime cases; **7** native AI pass tests |
| Independent fixtures | **101** interop fixtures; **22** expected + **11** raw + **2** benchmark media fixtures |
| ADRs | 24 decision records (0001–0024); ADR-0021–0024 cover P10–P13 |
| VS Code extension | 11 commands, formatting provider, GPU-graph hovers, headless smoke OK; VSIX 22,856 bytes; **no live VS Code window test** |
| GPU | Real OpenCL 1.1 execution on an NVIDIA GeForce GT 730 (2 compute units); **no CUDA kernels compiled or tested** |

**What NYXO wins and what it loses, stated plainly.** NYXO wins 4/12 matched rows in Domain A (numerical computing; geomean S = 0.954): batched matmul 1.416×, softmax 1.093×, LayerNorm 1.101×, and fused causal GQA attention 2.727× against a materialised NumPy/OpenBLAS reference (explicitly **not FlashAttention**). It loses dense matmul 0.852×, embedding 0.882×, attention core 0.937×, MLP 0.686× and transformer block 0.667× to NumPy/OpenBLAS, and loses all three weight-only quantized matmul rows (S = 0.584, 0.894, 0.723) against pre-dequantized OpenBLAS SGEMM — a disclosed non-equal-work comparison. In Domain C (LLM inference) NYXO wins 2/13 rows against ONNX Runtime 1.30.0 CPU (geomean S = 0.485): the plain-tensor engine wins decode at context 32 (2.124×) and greedy 24-token generation (2.043×), while all 10 `CausalLM` module rows and `engine.forward` lose. In Domain D (AI data infrastructure) NYXO wins 5/8 rows (geomean S = 0.984): tokenizer 1.244×, JSON 2.324×, exact vector top-k 1.921×, filtered vector top-k 1.100× and image resize 3.751×; it loses PNG decode 0.321×, log-mel 0.307× and PNG encode 0.388×. In Domain F (data engineering) NYXO wins 2/5 rows against pandas 3.0.5 (geomean S = 1.023): CSV read 2.731× and group-by 1.864×; filter 0.732× and inner join 0.306× lose, and sort is close (0.984×, p = 0.5201). Domains B (training, 9 rows) and E (agents, 6 rows) have **no external reference** on this host, so every row there is NYXO-only and is never counted as a win or loss. All **12 GPU rows** are NYXO-only; against NYXO's own CPU on identical workloads, OpenCL kernel time is faster for softmax (9.894×) and LayerNorm (1.970×) but slower for GEMM (0.296×) and attention (0.150×), and host end-to-end time is slower on the GPU for all four.

**What P7–P13 added over the Mission-2 report.** P7 added fast JSON, tokenizer, exact vector top-k and a hybrid packed-panel quantized GEMM (ADR-0019). P8 added the dependency-free `nyx_media` image/audio crate and protocol 2.4 (ADR-0019). P9 added the `nyx_data` columnar engine and protocol 2.5 Domain F (ADR-0020). P10 added explicit OpenCL execution of an f32 `nyx_aig` graph subset with compile-time rejection and no CPU fallback, plus the `nyx_ai.graph` bridge (ADR-0021). P11 added `nyxo new`, `doctor`, `deploy`, `verify` with SHA-256 bundle manifests (ADR-0022). P12 extended the VS Code extension to 11 CLI-backed commands, GPU-graph hovers and a headless smoke harness (ADR-0023). P13 hardened HTTP/URL/framing validation, sandbox network policy, audit redaction, bundle symlink verification and WAV/resampling bounds, adding 31 deterministic fuzz-style tests (ADR-0024). Protocol 2.5 benchmark data is unchanged by P10–P13 and remains authoritative.

**Headline limitations.** CUDA is compiled out and fails explicitly; there is no C compiler on PATH, so `nyxo build --aot` / `deploy --aot` success cannot be exercised locally; no live VS Code window or hosted LLM API test was run; PyTorch, TensorFlow, JAX, FAISS, hnswlib, Hugging Face tokenizers/transformers, Polars, PyArrow, DuckDB, CUDA toolkit and VS Code desktop are not installed offline; training is F32-only with no mixed precision; quantization is weight-only inference; `fused_attention` is not FlashAttention; model formats and the tokenizer are validated subsets; benchmark model rows use a tiny random 295,552-parameter model and measure numerical/timing correctness, not language quality; no real production HF/GGUF/ONNX checkpoint was loaded; NYXO-only rows have no external comparison. Full inventory in Section 19.

**Report map (the 20 required topics).** 1 Architecture · 2 Implemented capabilities · 3 Tensor, CPU and GPU performance · 4 Autograd correctness · 5 Training · 6 LLM inference · 7 Multimodal · 8 Interoperability · 9 Agents and agent-framework comparison · 10 Vector search and RAG · 11 Data processing · 12 Compiler integration · 13 Productivity and tooling · 14 Security · 15 Hardware and environment · 16 Complete benchmark tables (protocol 2.5) · 17 Raw references and reproducibility · 18 Verification, tests and test inventory · 19 Limitations · 20 Next priorities.

---

## 1. Architecture

NYXO layers the frozen Python-3-compatible language runtime beneath a native AI/data stack. AI crates are ordinary Rust workspace crates with no external dependencies; the interpreter reaches them only through explicit `nyx_ai` native objects, and native AOT reaches a validated CPU subset through generated C runtime calls.

```
NYXO source (import nyx_ai) or Python-compatible source
        |
  nyx_frontend (lexer, parser, AST)
        |
  nyx_runtime (tier 0 tree-walker, tier 1 bytecode VM, tier 2 integer specialization,
        |      tier 3 x86-64 JIT, native AOT typed-SSA compiler, tooling, crypto)
        |
        +-- nyx_ai native object bridge (crates/nyx_runtime/src/ai/)
        |       |-- tensor / Var / nn / optim / losses / formats
        |       |-- agents / data helpers / graph (CPU, and P10 explicit OpenCL subset)
        |       |-- nyx_ai.data document/CSV/JSONL/chunking helpers
        |
        +-- nyx_aig graph IR + optimisation + execution (CPU and explicit GPU subset)
        +-- native compiler: AI-aware CSE, SSA->nyx_aig planning, AOT nyx_ai tensor subset
```

| Crate | Role | External dependencies |
|---|---|---|
| `nyx_frontend` | Lexer, parser, AST for the NYXO/Python-compatible language | none beyond workspace |
| `nyx_runtime` | Tiered interpreter (T0–T3), native AOT compiler pipeline, `nyx_ai` bridge, project/deploy tooling, SHA-256 crypto | `nyx_frontend`, `nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_json`, `nyx_agents`, `nyx_aig`, `num-bigint`, `num-traits` |
| `nyxo_cli` | `nyxo` command-line interface (`run`, `profile`, `check`, `build`, `fmt`, `test`, `repl`, `version`, `help`, `new`, `doctor`, `deploy`, `verify`) | workspace crates only |
| `nyx_tensor` | Typed storage (11 dtypes), views/broadcasting, CPU kernels (AVX1 runtime dispatch + scalar fallback), persistent thread pool, OpenCL 1.1 `gpu` module | none (std) |
| `nyx_autograd` | Reverse-mode tape on `Var`, unbroadcast, `no_grad`, public finite-difference `gradcheck` | `nyx_tensor` |
| `nyx_json` | Strict, dependency-free JSON value, parser and serializer shared across crates | none (std) |
| `nyx_nn` | Layers, parameters/init, optimisers, losses, schedules, tokenizer, datasets/loader, `Trainer`/checkpoints, transformer/`CausalLM`, generation, weight-only quantization, CPU attention kernels, `CausalLMEngine`/`QuantizedCausalLM`, HF Llama subset, Safetensors/GGUF/ONNX formats | `nyx_tensor`, `nyx_autograd`, `nyx_json` |
| `nyx_agents` | Messages/providers, WinHTTP/TCP transports, SSE parser/decoder, tools/policies/sandbox/audit/atomic budgets, agent loop, bounded parallel tool batches, workflows/checkpoints, memory, documents/chunking/embedding, exact `VectorIndex` with persistence, HNSW `AnnIndex`, retriever/RAG | `nyx_json`, `nyx_tensor` |
| `nyx_aig` | Tensor graph IR, shape/dtype inference, optimisation passes, kernel selection/cache, memory plan, `CompiledGraph`, JSON serialisation, P10 explicit `gpu` module (`GpuCompiledGraph`) | `nyx_tensor`, `nyx_json` |
| `nyx_media` (P8) | PNG/BMP/PPM image decode/encode/resize/crop/grayscale/tensor/patchify, WAV PCM/float decode/encode, linear resampling, radix-2 FFT/STFT/log-mel/MFCC, own DEFLATE/CRC-32/Adler-32 | `nyx_tensor` |
| `nyx_data` (P9) | Columnar tables, typed nullable columns with string arena, RFC 4180 CSV/JSONL, filters, stable multi-key sort, hash group-by, hash join, seeded split | `nyx_json` |
| `benchmarks/ai/harness` | Release benchmark binary `nyx_ai_bench` linking the workspace crates; no external dependencies | workspace crates (`nyx_json` dev-only) |

**Dependency, licensing and offline policy.** The offline registry contains only four external crates: `num-bigint 0.4.8`, `num-integer 0.1.47`, `num-traits 0.2.19` and `autocfg 1.5.2` (a transitive build helper), all dual-licensed MIT OR Apache-2.0. Only `nyx_runtime` declares `num-bigint` and `num-traits` directly. P7–P13 added no crates; the workspace is edition 2021 with declared `rust-version = "1.75"`, release profile `lto = "thin"`, `codegen-units = 1`, and builds offline. OS facilities are loaded dynamically rather than linked: `winhttp.dll` through `LoadLibraryW`/`GetProcAddress` on Windows and `OpenCL.dll`/`libOpenCL.so` for GPU kernels. All code is safe Rust; there is no vendored BLAS, TLS, ML framework, tokenizer library, vector library, image library or ONNX runtime.

**Runtime bridge and exposure.** `nyx_ai` exposes `Tensor`, `Var`, `nn`, `optim`, `losses`, `formats`, `graph`, `agents`, and `data` helpers as native objects through `crates/nyx_runtime/src/ai/`. Ordinary NYXO/Python programs that do not import `nyx_ai` never enter that code path. The P10 GPU graph bridge lives in `crates/nyx_runtime/src/ai/graph.rs` (`Graph.compile_gpu()`, `Graph.run_gpu()`, `GpuCompiledGraph`, `graph.run_graph_gpu`, `graph.check_gpu_supported`). Several Rust APIs are deliberately **not** wrapped in the runtime bridge yet and are documented as such: `nyx_media`, `nyx_data`, `nyx_autograd::gradcheck`, `AnnIndex`, and `VectorIndex` persistence are Rust APIs and benchmark-harness features only.

**Execution tiers and boundaries.** The language runtime keeps the frozen 0.1.0 tiering: Tier 0 tree-walker, Tier 1 bytecode VM (slot frames, top-level loop promotion), Tier 2 integer specialization, Tier 3 x86-64 native JIT (hot integer functions, W^X code cache, cooldown re-profiling, stats) and the native AOT compiler (typed SSA IR, optimisation passes, C runtime and codegen). AI integration is additive: an AI-aware scalar CSE pass and diagnostics-only SSA-to-`nyx_aig` float-region planning, plus the AOT `nyx_ai` CPU tensor subset. Boundaries fail loudly rather than silently falling back: CUDA raises explicit errors; unsupported `nyx_aig` GPU nodes fail at compile time; AOT rejects autograd/nn/agents/graph; non-F32 training is rejected at `Trainer::new`; unsupported media codecs raise `MediaError::Unsupported`; non-Windows TLS requires an injected TLS-capable transport.

---

## 2. Implemented capabilities (P1–P13)

The frozen 0.1.0 baseline (`bd7879d`) is untouched. Mission 1 delivered the initial native AI stack (`d2c36e0`, `84f863f`, `ffd7ea2`, `280646d`, `78cfadd`, `e76a526`, `7d855cb`, `f93254b`). P1–P13 are the following logical commits on `main`, all pushed to `origin/main`:

| Stage | Commit(s) | Main capability | ADR |
|---|---|---|---|
| P1 | `280937d` | Persistent spin-then-park thread pool, packed-B tiled 4×16 AVX1 GEMM microkernel, batch-parallel BMM, native f32 kernels (binary/scalar/softmax/log-softmax/LayerNorm/RMSNorm/activations/embedding/contiguous) | — |
| P2 | `8335acc` | Manifest-backed benchmark protocol: pooled per-rep raw timings over 3 runs, distribution-free CIs, Mann-Whitney U/Welch tests, separate domains, `AI_BENCHMARK_MANIFEST.json`, MLP/CausalLM training rows | — |
| P3 | `c23ea8b`, `9507830` | Real dynamically loaded OpenCL 1.1 GPU backend with 18 kernels, events/profiling, buffer pool, verified execution, 12 GPU rows; AOT `nyx_ai` tensor compiler integration (static validation, device/branch folding, f32 fusion) | 0014, 0015 |
| P4 | `f66e750`, `db2afbf`, `7b36007` | Weight-only INT8/INT4 quantization, fused CPU online-softmax attention, plain-tensor `CausalLMEngine`, HF Llama subset, 101 interop fixtures; protocol 2.1 with 3 quantized matmul, fused attention and 13 ONNX Runtime model rows | 0016 |
| P5 | `e368540`, `3530f49`, `b766538` | Public `nyx_autograd::gradcheck`, partial-group gradient-accumulation fix, exact dropout checkpoint resume, explicit F32-only trainer rejection; protocol 2.2 Domain-B rows | 0017 |
| P6 | `f56f6a3`, `f7114a6`, `2ac4f75` | WinHTTP HTTPS with OS certificate validation, provider retry/`Retry-After`/rate limiting/SSE streaming, typed `ToolArgs`, run-correlated audit/events, atomic budgets, bounded parallel tool batches, `VectorIndex` persistence, from-scratch HNSW `AnnIndex`; protocol 2.3 (66 rows, 14 self-checks) | 0018 |
| P7 | `b79d26e` | Fast JSON scanner/writer, zero-merge byte tokenizer fast path, bounded-heap + AVX1 vector top-k, hybrid packed-panel quantized matmul (16-column f32 scratch panels × AVX1 4×16 microkernel for M ≥ 8) | 0019 |
| P8 | `918805e` | `nyx_media` dependency-free image/audio preprocessing crate; protocol 2.4 adds four `media.*` rows and updates the quantized-kernel description | 0019 |
| P9 | `a09dd11` | `nyx_data` columnar engine; protocol 2.5 adds Domain F with five `data.*` rows vs pandas 3.0.5; 75-row manifest | 0020 |
| P10 | `b05b13e` | `nyx_aig::gpu` explicit OpenCL `GpuCompiledGraph` for an f32 subset (compile-time `UnsupportedOp`, no CPU fallback, device-resident path) and `nyx_ai.graph` bridge | 0021 |
| P11 | `01fdb6a` | `nyxo new`, `doctor`, `deploy`, `verify`: JSON project manifest, SHA-256 verified bundles, launchers, optional AOT, diagnostics | 0022 |
| P12 | `a46b698` | VS Code extension: format/profile/test/deploy/doctor commands (11 total), formatting provider, `nyxo.testDirectory`, GPU-graph hovers, headless smoke harness, rebuilt VSIX | 0023 |
| P13 | `5227626` | Security hardening and 31 deterministic fuzz-style regression tests: HTTP/URL/framing validation, sandbox network enforcement, audit redaction, symlink-safe bundle verification, WAV/resample guards | 0024 |
| Report | this report | Final 20-topic report for P1–P13; repository copy plus byte-identical Desktop copy | — |

| Capability area | Status | Evidence and boundaries |
|---|---|---|
| Tensor storage/kernels (`nyx_tensor`) | Implemented | 11 dtypes (F16/BF16 storage computed in f32), views/broadcasting, AVX1 + scalar CPU kernels, persistent thread pool, packed-B GEMM; `nyx_tensor` tests 15 CPU + 10 GPU; benchmarked in Domain A |
| Autograd (`nyx_autograd`) | Implemented | Reverse-mode `Var`, broadcasting unbroadcast, `no_grad`, 16 integration tests; public finite-difference `gradcheck` with f32/f64 presets; no higher-order gradients |
| Neural networks, training (`nyx_nn`) | Implemented (F32-only) | Layers, optimisers, losses, schedules, datasets/DataLoader, `Trainer`, checkpoints/resume, LoRA adapters; 16 unit + 81 integration tests; mixed precision explicitly rejected |
| Inference/transformers (`nyx_nn`) | Implemented (CPU f32 / weight-only quantized) | `CausalLM` (RoPE, MHA/GQA, causal mask, GELU/SiLU/SwiGLU FFN, KV cache, sampling), `CausalLMEngine`/`QuantizedCausalLM`; 13 matched ONNX Runtime rows; no GPU/paged attention/beam search |
| Quantization/attention | Implemented (subset) | Weight-only INT8/INT4 per-tensor/per-channel/group-32 symmetric/affine; fused online-softmax CPU causal GQA attention (not FlashAttention); 3 matched quant rows (losses) + 1 fused attention row (win) |
| Model interop | Implemented subsets | Safetensors full F32/I64/F16/BOOL+metadata, GGUF v3 F32/F16/BF16/Q8_0, ONNX own-executor subset, HF Llama-style config/state dict, ByteLevel BPE tokenizer JSON; 101 independent fixtures; no real production checkpoint loaded offline |
| Agents (`nyx_agents`) | Implemented (local/fixture tested) | Providers, retry/rate limit, SSE streaming, WinHTTP HTTPS on Windows, TCP fallback, typed tools, policies/sandbox/audit/budgets, bounded parallel batches, workflows, memory; 107 tests; no hosted LLM API run |
| RAG/vector search | Implemented | Exact `VectorIndex` (cosine/dot/euclidean, filters, top-k, JSON persistence) and from-scratch HNSW `AnnIndex`; matched vector rows 2/2 wins; 5 ANN NYXO-only rows; no FAISS/hnswlib baseline |
| Multimodal (`nyx_media`, P8) | Implemented subset (Rust API) | PNG/BMP/PPM decode/encode + ops, WAV PCM/float decode/encode + resample, FFT/STFT/log-mel/MFCC; 16 tests; 4 matched media rows (1 win, 3 losses); no runtime binding |
| Columnar data (`nyx_data`, P9) | Implemented subset (Rust API) | Typed nullable columns, CSV/JSONL, filter, stable sort, group-by, hash join, seeded split; 18 + 7 fuzz + 1 doctest; 5 matched rows vs pandas (2 wins, 2 losses, 1 close); single-threaded |
| Graph compiler (`nyx_aig`) | Implemented + explicit GPU subset (P10) | IR, passes, cost-based kernel plan, memory plan, `CompiledGraph`; CPU fusion kept; GPU path f32 subset only with compile-time rejection; 35 tests + 1 runtime GPU test |
| Native/AOT compiler | Implemented (host C compiler needed) | Typed SSA, AI-aware CSE/planning, AOT `nyx_ai` CPU tensor subset with static validation/device folding/f32 fusion; 7 native pass tests; AOT success path not runnable on this host |
| CLI tooling (P11) | Implemented narrow subset | `new`, `doctor`, `deploy`, `verify`; JSON project manifest (not the `nyxo.toml` package manager); integrity-only SHA-256 bundles; 5 unit + 10 CLI integration tests |
| VS Code extension (P12) | Implemented; headless smoke only | 11 commands, formatting provider, hover/completion updates, `nyxo.testDirectory`; tsc clean, smoke OK, VSIX rebuilt; no live VS Code window test |
| Security hardening (P13) | Implemented + bounded fuzz-style tests | Shared HTTP/URL/framing validation, `allow_network` enforcement, normalised redaction, symlink-safe verify, WAV/resample bounds; 31 new tests; no OS sandbox, integrity-not-signing |

**Explicitly unavailable or untested (summary; details in Section 19):** CUDA execution, mixed precision/AMP, quantized training/activation quantization, integer GEMM, FlashAttention/paged attention/beam search, real production HF/GGUF/ONNX checkpoints, hosted LLM provider runs, external training/agent/vector/data baselines beyond those listed, non-Windows HTTPS, OS-level sandboxing, bundle signing, live VS Code extension-host testing, package manager/lockfile/registry, Parquet/Arrow/SQL/out-of-core data, and JPEG/WebP/GIF/MP3/FLAC/Opus media codecs.

---

## 3. Tensor, CPU and GPU performance

### 3.1 CPU tensor engine

`nyx_tensor` implements 11 dtypes (F16, BF16, F32, F64, I8, I16, I32, I64, U8, U32, Bool), typed contiguous storage, views (transpose, permute, slice, narrow, select, broadcast), broadcasting binary ops, matmul/batched matmul, reductions, softmax/log-softmax, LayerNorm/RMSNorm, activations, embedding, conv2d and pool2d. F16/BF16 are storage formats computed in f32; there are no hardware half kernels. Native f32 paths exist for matmul, bmm, binary/scalar ops, softmax/log-softmax, LayerNorm/RMSNorm, activations, embedding and contiguous copy; reductions, conv2d and pool2d still accumulate in f64.

The CPU backend uses AVX1 runtime dispatch with a scalar fallback (`simd_backend = avx1-runtime` on this host). There are **no AVX2, FMA, AVX-512 or NEON kernels**; the reference i7-3770 has SSE2/SSE4.1/SSE4.2/AVX but no AVX2/FMA. Parallelism comes from a persistent spin-then-park thread pool with 8 effective threads (`NYXO_NUM_THREADS` unset), 4×16 register-blocked AVX1 GEMM microkernels over 16-column packed B panels with 16-row task bands, batch-parallel BMM, and cached scratch buffers. Small shapes stay serial. P7 added the hybrid packed-panel quantized matmul (for M ≥ 8, N ≥ 16, K ≥ 16, full 16-column panels are dequantized once into 16-column-major f32 scratch and multiplied by the AVX1 4×16 GEMM microkernels; small batches and column tails accumulate directly from packed weights).

### 3.2 Domain A — matched reference results

Protocol 2.5 Domain A has 12 matched rows against NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 (8 threads) and a 1-row fused attention comparison; **NYXO wins 4/12, geomean S = 0.954 (geomean R_t = 1.049)**.

| Category | Rows | Wins | Geomean S | Reading |
|---|---:|---:|---:|---|
| Tensor CPU kernels | 8 | 3 | 0.928 | Wins: batched matmul 1.416×, softmax 1.093×, LayerNorm 1.101×. Losses: matmul 0.852×, embedding 0.882×, attention core 0.937×, MLP 0.686×, transformer block 0.667× |
| Weight-only quantized matmul | 3 | 0 | 0.723 | Losses: INT8 per-channel 0.584×, INT8 affine 0.894×, INT4 group-32 0.723× vs OpenBLAS SGEMM on pre-dequantized f32 weights; **not equal work** (fused kernel dequantizes inside the timed call) |
| Fused CPU attention | 1 | 1 | 2.727 | `attention.fused.causal_gqa.4x4x128x64_f32` 5.033 vs 13.72 ms; single-pass online-softmax kernel vs a materialised NumPy/OpenBLAS reference (the reference materialises the S×S score matrix); **not FlashAttention** |

The wins are real and measured on identical inputs, shapes and dtypes with verified fingerprints (drift 0.0). They are also shape- and kernel-specific. NYXO's AVX1 GEMM loses to OpenBLAS SGEMM on the 512×512 shape, and end-to-end MLP/transformer-block rows lose because several component kernels plus call overhead are involved. The fused attention row is a win against a materialised reference only; no FlashAttention implementation exists and none is claimed.

### 3.3 OpenCL GPU backend and GPU benchmark rows

`nyx_tensor::gpu` dynamically loads OpenCL and compiles 18 kernels from a 13,220-byte OpenCL C 1.1 source at context open. Discovery accepts GPU devices only (`CL_DEVICE_TYPE_GPU`); the Intel CPU OpenCL device on this host is excluded. The module provides host/device transfers, buffer pooling, streams, events with profiling, typed errors, RAII cleanup and `GpuContext::verify_execution()` (a real on-device self-test required before any GPU row is emitted). Every GPU benchmark row downloads its output and verifies it against the native CPU result. Ops covered by kernels: add/sub/mul, scalar ops, ReLU, sigmoid, tanh, SiLU, GELU, GEMM, GEMV, sum/mean/max, softmax/log-softmax, LayerNorm and fused online-softmax attention. Buffers are contiguous f32 only; this is a separate `GpuTensor` API, not an autograd/`nyx_nn` device.

The 12 GPU rows are **NYXO-only** (no reference GPU framework is installed on this host) and are listed in full in Section 16.4. Key facts from those rows on the GeForce GT 730:

- **Startup:** context + queue + `clBuildProgram` median 312.9 ms cold (3 pooled opens, build 23.51 ms median) and 422.3 ms warm (15 pooled opens, build 6.11 ms median). The warm sample was slower than cold in this pooled set; the driver's on-disk shader cache was not cleared, so this is not a controlled cache-cold measurement.
- **Transfers:** 4 MiB H2D event time 1.467 ms (host e2e 1.759 ms); D2H event time 1.700 ms (host e2e 2.134 ms); round-trip exact.
- **Kernels (OpenCL event time, host e2e in parentheses):** add 1M 1.011 ms (3.769 ms), SiLU 1M 0.7773 ms (3.844 ms), GEMV 1024×1024 0.4191 ms (3.161 ms, 4.967 GFLOP/s), GEMM 512×512 9.241 ms (12.31 ms, 29.05 GFLOP/s), two-stage sum 1M full-op host wall 3.052 ms (last-stage kernel event 0.006304 ms), softmax 256×1024 0.3025 ms (3.298 ms), LayerNorm 256×512 0.2372 ms (3.309 ms), attention 4×4×128×64 39.99 ms (42.66 ms, 1.678 GFLOP/s). All CPU comparisons pass within their stated tolerances (max abs diff 0.0 on add, SiLU, GEMM, reduction, softmax and attention; 1.5e-5 on GEMV; 1e-6 on LayerNorm).
- **GPU vs NYXO CPU on identical workloads (informational, not an external win/loss):** kernel time is faster on the GPU only for softmax (9.894×) and LayerNorm (1.970×); GEMM is 0.296× (CPU 3.38× faster) and attention is 0.150× (CPU 6.66× faster). Host end-to-end time is slower on the GPU for all four (S_cpu/e2e 0.908 for softmax, 0.141 for LayerNorm, 0.222 for GEMM, 0.141 for attention) because of launch/transfer/synchronisation overhead and the GT 730's 2 compute units. Full table in Section 16.6.
- **CUDA:** `cuda_available = false`. The CUDA driver 9.1 reports one device (GT 730, compute capability 2.1), but no CUDA kernels are compiled into this build. `Device.parse("cuda")`, `Tensor.to_device`, `Graph.set_device("cuda")` and CUDA graph compilation raise explicit errors; there is no CPU substitution.

### 3.4 P10 GPU graph execution (no performance claim)

P10 adds `nyx_aig::gpu` (Section 12): explicit OpenCL execution of an f32 graph subset through `GpuCompiledGraph`, reachable from Rust and from `nyx_ai.graph`. It is verified against CPU on the reference GPU (8 `nyx_aig` GPU tests and 1 runtime GPU test), skips explicitly when no GPU is available, and rejects unsupported nodes at compile time. **No GPU graph benchmark row exists in protocol 2.5**, so no speed claim is made for graph execution; on this GT 730 the kernel-level GEMM/attention results above already show where the device loses to NYXO's CPU.

**Bottom line for Section 3:** NYXO's CPU kernels are competitive on selected fused/bandwidth-bound ops (bmm, softmax, LayerNorm, fused online-softmax attention vs a materialised baseline) but lose on dense GEMM/MLP/transformer-block and on all weight-only quantized matmul rows against mature OpenBLAS paths; the OpenCL backend is real and verified but, on this 2-compute-unit GT 730, only beats NYXO's CPU at kernel level for softmax and LayerNorm and never at host e2e. No CUDA, no external GPU baseline.

---

## 4. Autograd correctness

**Design.** `nyx_autograd` builds a reverse-mode tape on `Var` values. It supports arithmetic, powers, activations, reductions, softmax, reshape/transpose/views, norms, embedding, conv/pool, unbroadcast of broadcast operands, `no_grad`, leaf gradient accumulation, `zero_grad`, `detach`, `set_data` and `backward()` (on a non-scalar, seeds ones). There are no higher-order gradients and no forward-mode mode. Gradient correctness is checked two ways: analytic unit tests (`autograd_tests.rs`, 13 tests) and finite differences.

**Public finite-difference checker.** `nyx_autograd::gradcheck` (public Rust API since P5, not exposed through the `nyx_ai` runtime bridge) provides `GradCheckConfig` with f64 preset (eps 1e-6, atol 1e-5, rtol 1e-4) and f32 preset (eps 1e-2, atol 2e-3, rtol 2e-2), deterministic `max_elements_per_input` sampling, per-element acceptance `abs(analytic - numeric) <= atol + rtol * max(abs(analytic), abs(numeric))`, restoration of the original inputs, and a structured `GradCheckReport` (checked/total/failed, max abs/rel error, failures capped at 32). It requires a scalar output with `requires_grad` and F32/F64 floating leaf inputs. `gradcheck_api_test.rs` contributes 3 tests; `p5_training_test.rs` exercises the operator matrix.

**Protocol 2.5 correctness evidence (Domain B, NYXO-only rows):**

| Benchmark row | Config | Elements checked | Failed | Max abs error | Max rel error | Median ms [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| `gradcheck.mlp.b4x8_8_12_4_f64` | f64, eps 1e-6, atol 1e-5, rtol 1e-4 | 192 / 192 | 0 | 3.3948e-9 | 1.3759e-5 | 10.68 [10.42, 10.96] |
| `gradcheck.causal_lm.b1x5_f64_sampled` | f64, eps 1e-6, atol 1e-5, rtol 1e-4, max 2 elements/input | 8 / 1,296 sampled | 0 | 3.1079e-10 | 5.4397e-7 | 5.123 [5.054, 5.235] |

Both rows pass the pre-registered `self_check` bound (max abs error ≤ 1e-5, `self_verified = true`). The MLP row checks every input element (192/192); the CausalLM row is a deterministic sampled check (8 of 1,296 elements, max 2 per input) because full finite differences over the transformer are expensive. Example `examples/ai/02_autograd_gradcheck.nyx` also passes its finite-difference checks with errors around 1e-9.

**Honest scope.** Finite-difference checks validate one scalar-output computational graph at a time under the stated tolerances; they do not prove correctness for all compositions or sizes. The sampled CausalLM result is evidence, not exhaustive coverage. Autograd is F32/F64-only, no mixed precision, and quantized or GPU autograd does not exist.

---

## 5. Training

**Stack.** `nyx_nn` provides layers (Linear, Embedding, LayerNorm, RmsNorm, activations, Dropout, Flatten, Conv2d, MaxPool2d/AvgPool2d, RNN, LSTM, Sequential, Parameter, initialisation), optimisers (SGD with momentum/Nesterov/weight decay, Adam, AdamW, gradient clipping, LR schedules), losses (MSE, L1, cross-entropy, NLL, BCE, BCE-with-logits, softmax cross-entropy, plus accuracy/perplexity helpers), in-memory datasets and `DataLoader` (seeded shuffle, collation), and `Trainer` (gradient accumulation, clipping, validation, metrics, checkpoints, resume, deterministic seeded shuffle). Training is **F32-only**: `Trainer::new` rejects any model whose `ModelConfig.dtype != F32`; mixed precision/AMP, loss scaling and fp16/bf16 compute do not exist and are explicitly rejected. There is no distributed training, no streaming map-style dataset and no quantized training.

**P5 fixes verified by tests and benchmarks:** partial final gradient-accumulation groups are now scaled by their actual group length, checked against a manual full-batch-mean reference on the same model/data/seed; checkpoints contain `model.safetensors`, `optimizer.safetensors`, `train_config.json` and `train_state.json` (including dropout seed/counter pairs) and resume restores weights, optimiser moments, step counters and the dropout sequence exactly. LoRA adapters (`apply_lora(rank, alpha, seed)`, `merge_lora()`) attach to attention and MLP projections (12 modules, rank 8 on the benchmark model), freeze base weights and are finite-difference checked; there is no PEFT/QLoRA tooling.

**Domain B — 9 NYXO-only rows (no PyTorch/PEFT on this host; never counted as wins or losses):**

| Benchmark | Median ms [95% CI] | Throughput | Verified facts |
|---|---:|---|---|
| `mlp.train_step.b128_512_512_10_adamw_f32` | 17.34 [17.09, 17.8] | 57.682 steps/s | 267,786 params; loss 1.974756 → 1.606676 (decreased) |
| `mlp.forward_backward.b128_512_512_10_f32` | 8.325 [8.203, 8.446] | 120.12 forward+backward steps/s | loss 2.302532 |
| `mlp.optimizer_step.adamw_512x512_f32` | 8.778 [8.714, 8.848] | 113.92 steps/s | 267,786 params |
| `causal_lm.train_step.b1x32_f32` | 26.54 [25.71, 27.92] | 37.684 steps/s | 295,552 params; loss 5.535269 → 1.02798 (decreased) |
| `gradcheck.mlp.b4x8_8_12_4_f64` | 10.68 [10.42, 10.96] | 93.603 passes/s | 192/192 elements, 0 failed; max abs 3.3948e-9; self-check PASS |
| `gradcheck.causal_lm.b1x5_f64_sampled` | 5.123 [5.054, 5.235] | 195.18 passes/s | 8/1,296 sampled, 0 failed; max abs 3.1079e-10; self-check PASS |
| `causal_lm.lora_train_step.b1x32_f32` | 18.99 [18.71, 19.42] | 52.671 steps/s | 322,176 params (26,624 LoRA, 12 modules, rank 8); loss 6.039048 → 4.313286 |
| `trainer.grad_accum.b7x8_accum3_f32` | 5.957 [5.821, 6.129] | 167.86 trainer epochs/s | 2,224 params; 4 micro-batches, 2 optimizer steps; loss 2.759889; loss abs diff 0.0; grad-norm diff 2.7498e-8; max weight diff 2.9802e-8; self-check PASS |
| `trainer.checkpoint_roundtrip.b1x8_f32` | 19.12 [18.29, 19.83] | 52.293 roundtrips/s | weights diff 0.0; optimizer diff 0.0; dropout restored (4 sites); 3,552,383 bytes; 3 optimizer steps, setup 145.41 ms; self-check PASS |

**Tests.** Training-related coverage lives in `nyx_nn` integration tests (81 total, including 6 `p5_training_test` tests covering gradcheck, LoRA, accumulation and checkpoint resume), plus `train_test.rs` and `optim_losses_test.rs`. **Honest reading:** these are single-host measurements of NYXO's own training loop with protocol self-checks (loss decreases, gradients match finite differences, accumulation equivalence, exact checkpoint roundtrip). They are not comparisons against PyTorch, JAX or any other trainer, because none is installed on this offline host. `nyx_autograd::gradcheck` is a Rust API, not yet available from `nyx_ai` source. `Embedding(padding_idx=i)` accepts the argument but does not zero row `i` at construction.

---

## 6. LLM inference

### 6.1 Stack

`nyx_nn` implements a small transformer language model: `CausalLM` with RoPE, multi-head and grouped-query attention, causal masking, FFN (GELU/SiLU/SwiGLU), pre/post-norm, KV cache, weight ties, generation with greedy/temperature/top-k/top-p/repetition penalty/stop sequences/EOS and a streaming callback (no beam search), plus save/load. `CausalLMEngine` / `QuantizedCausalLM` (`nyx_nn::infer`) is a plain-tensor inference path with **no autograd tape**, f32 or weight-only quantized linear layers (embeddings, tied LM head and norms stay f32), `forward_tokens`, `prefill`, `forward_cached` with `InferKvCache`, `generate_greedy`, `create_cache`, `from_pretrained` and `from_hf_pretrained`. The CPU is the only inference device; there is no GPU attention, paged attention, speculative decoding or CUDA path.

### 6.2 External reference setup and verification

All 13 matched Domain C rows compare against **ONNX Runtime 1.30.0 CPUExecutionProvider** running a hand-encoded ONNX graph (IR 7, opset 17) built in memory by `benchmarks/ai/onnx_graph.py` from the Safetensors checkpoint exported by `nyx_ai_bench --export-model` (`model_export/config.json` + `model.safetensors`, 17 tensors, 1,183,832 bytes, SHA-256 `f273bf72f544c3ab051a54c60fbd7cd3fdc964b809123c528315e90e05ca6696`; the generated ONNX graph is 1,468,511 bytes, SHA-256 `a6e3fcf807cd0efa36df582b4c17b98b1ae9d572374549003aea308185256fed`, as recorded in the benchmark metadata). PyTorch/transformers/onnx Python packages are not installed offline, so the ONNX graph is hand-encoded. Both sides run the **same tiny randomly initialised CausalLM: 295,552 parameters, seed 7**, used for numerical and timing verification only — this is not a language-quality benchmark. Logit fingerprints are checked at 2e-4 relative + 1e-5 absolute floor (NYXO GELU uses the A&S 7.1.26 erf approximation; ORT uses exact erf); all 24 greedy generated token ids and `finish_reason = length` are required to match exactly and do. Fingerprint drift across the 3 pooled runs is 0.0 for both harnesses.

### 6.3 Domain C — matched reference results

**NYXO wins 2/13, geomean S = 0.485 (geomean R_t = 2.064).**

| Benchmark | NYXO ms [95% CI] | ONNX Runtime ms [95% CI] | S | Verdict |
|---|---:|---:|---:|---|
| `model.forward.b1x32_f32` | 4.439 [4.407, 4.528] | 1.073 [1.026, 1.154] | 0.242 | loss |
| `model.forward.b4x32_f32` | 13.19 [13.05, 13.3] | 3.172 [2.96, 3.266] | 0.240 | loss |
| `model.kv_cache_decode.24steps_f32` | 34.58 [34.5, 34.73] | 15.98 [14.56, 17.06] | 0.462 | loss |
| `model.generate.greedy_24tok_f32` | 39.37 [39.01, 39.86] | 15.78 [15.11, 16.75] | 0.401 | loss |
| `model.prefill.t8_f32` | 2.306 [2.283, 2.349] | 0.775 [0.7308, 0.8598] | 0.336 | loss |
| `model.prefill.t32_f32` | 4.46 [4.43, 4.503] | 1.549 [1.444, 1.678] | 0.347 | loss |
| `model.prefill.t64_f32` | 7.709 [7.562, 7.938] | 2.081 [1.999, 2.131] | 0.270 | loss |
| `model.decode_step.ctx8_f32` | 1.424 [1.415, 1.435] | 0.7125 [0.6913, 0.7188] | 0.500 | loss |
| `model.decode_step.ctx32_f32` | 1.788 [1.769, 1.815] | 0.6736 [0.6475, 0.6976] | 0.377 | loss |
| `model.decode_step.ctx60_f32` | 2.002 [1.975, 2.019] | 0.6845 [0.6548, 0.7196] | 0.342 | loss |
| `model.engine.forward.b1x32_f32` | 1.613 [1.609, 1.625] | 1.379 [1.355, 1.412] | 0.855 | loss |
| `model.engine.decode_step.ctx32_f32` | 0.356 [0.3431, 0.3607] | 0.7562 [0.6708, 0.7957] | 2.124 | **win** |
| `model.engine.generate.greedy_24tok_f32` | 9.308 [9.231, 9.371] | 19.02 [17.81, 21.2] | 2.043 | **win** |

Reading: the autograd-free module rows lose 0/10 (S = 0.240–0.500) to ONNX Runtime's optimised CPU kernels. The plain-tensor engine removes most overhead: `engine.decode_step` at context 32 wins 2.124× and greedy 24-token generation wins 2.043×, while `engine.forward` still loses narrowly (0.855×). Win/loss verdicts are statistically significant (Mann-Whitney p < 0.0001 on every matched Domain C row).

### 6.4 Weight-only quantization and quantized model self-checks

Quantization is weight-only (linear layers; f32 activations and accumulation): INT8/INT4 with per-tensor affine, per-channel symmetric or group-32 symmetric schemes, packed storage (INT8 = 1 byte/weight + f32 scale/zero; INT4 = 2 nibbles/byte + f32 group scale) and a fused quantized matmul (hybrid packed-panel kernel since P7). There is no activation quantization, integer GEMM or quantized training. The two quantized model rows are NYXO-only (no external quantized runtime executed) and verified by pre-registered self-checks against NYXO's own f32 engine:

| Benchmark | Median ms [95% CI] | Throughput | Weight bytes vs f32 | Max abs logit diff | Bound | Self-check |
|---|---:|---|---:|---:|---:|---|
| `model.quant.int8_per_channel.forward.b1x32` | 1.73 [1.71, 1.755] | 18,500 tok/s (577.3 forwards/s) | 762,368 vs 1,444,352 (1.895×) | 0.00963974 | ≤ 0.05 | PASS |
| `model.quant.int4_group32.forward.b1x32` | 2.205 [2.191, 2.227] | 14,510 tok/s (452.6 forwards/s) | 670,208 vs 1,444,352 (2.155×) | 0.14421369 | ≤ 0.5 | PASS |

Both use the same 295,552-parameter model (32 tokens per forward). The INT4 model is slightly slower than INT8 here despite smaller weights because of unpacking overhead in the small-batch path.

### 6.5 Streaming decode

The SSE stream decoder row is categorized under Domain C as NYXO-only: `agent.sse.decode_openai_stream_128deltas` decodes a 21,946-byte OpenAI-style stream chunked at 97 bytes into 128 content deltas / 130 events (786 output bytes) in **0.4909 ms [0.4903, 0.4947]** — 260,720 delta events/s, 44.7 MB/s, 0 mismatches against the constructed stream (content, delta count, event count, finish_reason and model verified). `SseParser`/`OpenAiStreamDecoder` are tested for chunk-boundary invariance and random input in P13 (10 security-hardening tests include SSE cases), and provider streaming is verified against local HTTP servers/in-memory fixtures (no hosted LLM API key exists on this host).

### 6.6 Limits

No GPU/CUDA inference, no PyTorch/transformers baseline, no hosted LLM API request, no real production checkpoint loaded offline, no paged attention, no FlashAttention, no beam search, no speculative decoding, no KV-cache quantization, no batch-continuous serving. The benchmark model is a tiny random seed-7 model; results demonstrate correctness and relative kernel/overhead behaviour, not language quality or large-model performance.

---

## 7. Multimodal

**Scope.** P8 added `nyx_media`, a dependency-free (only `nyx_tensor` + `std`) pure-Rust multimodal preprocessing crate. It is a **Rust API only** — there is no `nyx_ai` runtime binding and no benchmark harness integration outside the Rust benchmark binary. Image support: PNG decode (8-bit truecolour, greyscale, alpha; 1/2/4/8-bit greyscale and palette; palette tRNS), BMP 24/32-bit BI_RGB, PPM/PGM (maxval 255); PNG encode (filter-0 scanlines, stored-block zlib, CRC chunks), PPM/PGM encode; ops `resize_nearest`, `resize_bilinear`, `center_crop`, `to_rgb`, `to_grayscale`, `to_tensor` ([C,H,W] in [0,1]), `to_tensor_normalized`, `patchify`, `images_to_tensor`. It ships its own DEFLATE decoder (stored/fixed/dynamic Huffman), CRC-32 and Adler-32, and full PNG scanline unfiltering (None/Sub/Up/Average/Paeth). Audio support: WAV PCM 8/16/24/32-bit, IEEE float32/64, `WAVE_FORMAT_EXTENSIBLE` (PCM/float), `encode_pcm16`, `to_mono`, `resample_linear`; radix-2 `fft`, symmetric `hann_window`, `stft_magnitude`, HTK `mel_filterbank`, `log_mel_spectrogram`, orthonormal `dct_ii` (MFCC); f32 arithmetic, power spectrum, `ln(max(E, 1e-10))`, no centre padding, no inverse FFT, no windowed-sinc resampler, no CQT.

**Explicitly rejected** (`MediaError::Unsupported` / `Format`): JPEG, WebP, GIF, 16-bit PNG, Adam7 interlaced PNG, 16-bpp BMP, non-BI_RGB BMP, PPM maxval other than 255, MP3, FLAC, Opus, A-law/mu-law/ADPCM, non-PCM/float extensible subformats, truncated/malformed inputs.

**Verification.** Independent fixtures and expected dumps are generated by `benchmarks/ai/media_fixtures.py` using Pillow 12.3.0 and NumPy 2.5.2: 22 expected entries + 11 raw dumps + 2 benchmark fixtures (`fixtures/image/photo_1024x768.png`, `fixtures/audio/tone_10s_16k.wav`). Tests: 10 `media_test.rs` integration tests plus 6 deterministic P13 fuzz/security tests (`media_fuzz_security.rs`) covering malformed headers, seeded mutations, hostile WAV metadata, resampling bounds and zlib/raw inflate streams. P13 hardened `encode_pcm16` with saturating `byte_rate`/`block_align` arithmetic and `resample_linear` with finite/range guards, a 100,000,000-frame cap, checked multiplication and `try_reserve_exact`, returning `MediaError::Format` instead of panicking or over-allocating.

**Protocol 2.5 matched media rows (Domain D) — 1 win, 3 losses:**

| Benchmark | NYXO ms [95% CI] | Reference ms [95% CI] | S | Verdict | Reference and disclosed asymmetry |
|---|---:|---:|---:|---|---|
| `media.image.decode_png_1024x768` | 48.06 [47.88, 48.45] | 15.43 [14.4, 16.29] | 0.321 | loss | Pillow 12.3.0 / libpng C decoder; exact byte fingerprint |
| `media.image.resize_1024x768_to_256x192` | 3.478 [3.467, 3.494] | 13.05 [12.73, 13.26] | 3.751 | **win** | NumPy mirror of the documented bilinear formula (half-pixel centres, clamp-to-edge, f32 weights, round half away from zero); exact byte fingerprint |
| `media.image.encode_png_256x192` | 0.3951 [0.3879, 0.3956] | 0.1535 [0.1526, 0.1565] | 0.388 | loss | NumPy + zlib stored blocks; both outputs are valid decodable PNGs of identical length; fingerprint tolerance 1e-3 relative |
| `media.audio.logmel_10s_16k_80mel` | 35.27 [34.98, 35.54] | 10.84 [10.76, 11] | 0.307 | loss | NumPy float64 rfft/HTK mel reference; tolerance 1e-3 relative + 1e-2 absolute |

Image rows geomean S = 0.776; audio row S = 0.307. **Honest reading:** the resize win is real against the documented reference formula but is not a comparison with Pillow's decoder/resizer; the decoder/encoder/log-mel losses reflect a from-scratch single-threaded decoder/encoder against mature C/NumPy implementations (zlib/pillow). `nyx_media` is single-threaded, has no GPU path, no runtime binding, and three of the four media rows lose. P13 fixes were tested against hostile WAV metadata and random inputs; they do not add new codecs.

---

## 8. Interoperability

Model and tensor interop is implemented in `nyx_nn::formats` and `nyx_nn::hf` as **validated subsets** with independent fixtures (101 files under `crates/nyx_nn/tests/fixtures/p4/`, generated by `benchmarks/ai/interop_fixtures.py` using only Python stdlib + NumPy, plus malformed fixtures). No `safetensors`, `gguf`, `onnx`, `tokenizers` or `transformers` Python packages are installed, and no real production checkpoint was loaded offline.

| Format | Supported subset | Independent validation | Explicitly unsupported / not validated |
|---|---|---|---|
| Safetensors | Read/write F32, F16, BF16, I64, I32, BOOL tensors; header metadata | Own round-trip; independent Python-encoded valid fixture (F32/I64/F16/BOOL + metadata); 12 malformed fixtures; the exported benchmark checkpoint was consumed by an independent Python Safetensors reader / ONNX encoder | No production checkpoint corpus; Python `safetensors` package not installed |
| GGUF v3 | Read F32/F16/BF16/Q8_0; write F32/F16/BF16; Q8_0 quantizer; metadata KV types; 64-byte alignment padding | Independent valid fixtures (metadata KV types, alignment padding, F16/Q8_0 payloads); 14 malformed fixtures; v2 explicitly rejected | No llama.cpp cross-check; other quant types rejected; no production GGUF model |
| ONNX (own executor) | `MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant` over F32/F64/I32/I64/Bool | Executes an independently encoded `Gemm+Relu+Gemm+Sigmoid` fixture and 11 malformed protobuf fixtures; the valid fixture is also executed by ONNX Runtime as a sanity check of the independent encoder | NYXO does **not** load the hand-encoded CausalLM ONNX graph (needs dynamic shapes, Gather, Expand, trig ops, etc.); ONNX Runtime is the external model reference, not NYXO's reader |
| ONNX Runtime model reference | Same tiny CausalLM exported by `nyx_ai_bench --export-model`; hand-encoded ONNX IR 7 / opset 17 (`benchmarks/ai/onnx_graph.py`) | ONNX Runtime 1.30.0 CPUExecutionProvider runs all 13 matched model rows; logits fingerprints and 24 greedy token ids verified | Hand-encoded graph; only CPUExecutionProvider used; model is 295,552 random parameters |
| Hugging Face assets (`nyx_nn::hf`) | Llama/Mistral-style `config.json`, strict HF state-dict name mapping, `save_hf`/`load_hf` (`config.json` + `model.safetensors`) | Independent fixtures: valid Llama dir, F16 upcast dir, tied no-lm_head dir; expected logits/greedy ids from an independent NumPy forward pass; malformed: tied-mismatch, missing/unexpected/non-float/sharded dirs and 18 malformed configs | Rejects MoE, sliding window, RoPE scaling, QK-norm, other activations, sharded checkpoints; no tokenizer loading from checkpoints; no full HF architecture coverage |
| Tokenizer JSON | Hugging Face ByteLevel BPE subset: `model.vocab`, `model.merges`, `added_tokens`, `pre_tokenizer: ByteLevel`; save/load | Independent valid fixture (GPT-2 byte alphabet + 9 merges, expected encodings from an independent BPE implementation); 15 malformed fixtures | Rejects non-null normalizer/post-processor, non-ByteLevel pre-tokenizer, `byte_fallback=true`, non-contiguous ids; no SentencePiece/tiktoken/full HF features |
| Training checkpoints | `model.safetensors`, `optimizer.safetensors`, `train_config.json`, `train_state.json` (with `dropout_state` since P5) | Own tests; exact roundtrip benchmark (weights/optimizer diff 0.0, dropout state restored) | Legacy checkpoints without `dropout_state` load with a fresh dropout sequence |

Examples `examples/ai/08_interop_formats.nyx` and `examples/ai/10_inference_quantization.nyx` exercise the formats, HF assets and quantization from NYXO source; `p4_interop_test.rs` (5 integration tests) and `formats_test.rs` cover the readers/writers. **Honest scope:** interop validates structure and numerics against independent encoders and ONNX Runtime for one small model; it is not a claim of production-format compatibility, and [`INTEROP.md`](INTEROP.md) records the exact per-format gaps.

---

## 9. Agents and agent-framework comparison

### 9.1 Implemented agent stack

`nyx_agents` implements: message/role/tool-call types; `MockProvider`, `EchoProvider` and an OpenAI-compatible `OpenAIProvider`; retry policy (opt-in retries for 408/429/5xx/transport/timeout/transient, honouring capped `Retry-After`, never retrying cancellation or other 4xx); sliding-window rate limiting; incremental SSE parsing/streaming (`SseParser`, `OpenAiStreamDecoder`); typed `ToolArgs` and schema validation; a tool registry with built-ins (`calculate`, `json_query`, `read_file`, `write_file`, `list_dir`); capabilities, enable/disable, atomic `max_calls`/run budget, approval callback, timeouts, retry, sandbox policies (root, writable, network), run-correlated audit log with redaction, cancellation tokens, typed `ToolEvent`s (no arguments), and bounded parallel tool batches (`AgentLimits::max_parallel_tools`, default 1 = sequential; scoped threads; input-ordered events/audit/results; fatal errors reported after batch events with conversation/record rollback). Workflows support tool/set/template/conditional/parallel/retry/approval/checkpoint steps, output validation and resume; memory store has keyword/embedding recall; data helpers load JSON/JSONL/CSV and chunk documents.

**Transport and live checks.** On Windows the default transport is a dynamically loaded `WinHttpTransport` with `WINHTTP_FLAG_SECURE`, TLS 1.2/1.3, OS trust-store certificate validation (no insecure knob), a worker-thread request with caller deadline/cancellation that closes the handle to unblock, connection reuse, cookies disabled, a 16 MiB cap and incremental UTF-8 decoding. Non-Windows falls back to plain `http://` `TcpHttpTransport` unless a TLS-capable transport is injected. Earlier live checks (recorded in ADR-0018/STATUS) verified a POST to `https://httpbin.org/post` returned HTTP 200, local self-signed/expired/wrong-host certificates were rejected (Windows error 12175), and `https://example.com/` POST returned HTTP 405 over valid TLS. **No hosted LLM API request was executed** (no API key available); provider retries, rate limits, SSE streaming and tools are verified against local HTTP/TLS servers and in-memory fixtures.

P13 hardening shared by both transports and tools (details Section 14): header-name/value validation, reserved framing headers never forwarded from callers, URL validation, overflow-safe chunked decoding with CRLF check, three-digit status range, `SandboxPolicy::allow_network` enforcement, normalised secret-key redaction, and 10 new security tests.

### 9.2 Agent comparison — what exists and what does not

**There is no external agent-framework comparison in this repository.** LangChain, LlamaIndex, AutoGPT or any other agent framework is not installed on the offline host, and no hosted-LLM agent benchmark was run. Protocol 2.5 Domain E contains **six NYXO-only rows** (never counted as wins or losses); the one matched row with `agent_runtime` category (`agent.json.stringify_parse_512records`) is a JSON microbenchmark in Domain D, not an agent-framework comparison. The six rows use a `MockProvider` and synthetic tools/sleeps and are verified by pre-registered self-checks:

| Benchmark | Median ms [95% CI] | Throughput | What is measured and verified |
|---|---:|---|---|
| `agent.tool_dispatch.add_sequential` | 0.0021 [0.0021, 0.0021] | 476,190 calls/s (2.1 µs/call) | In-process `add` tool dispatch; result 42.0; 2,021 audit entries |
| `agent.tool_dispatch.add_concurrent_8threads` | 7.905 [7.418, 8.247] | 1,012,000 calls/s (1.0227 µs wall/call) | 8 threads, 8,000 calls per iteration |
| `agent.streaming.mock_text_315bytes` | 0.0246 [0.0246, 0.0247] | 40,650 runs/s (1,097,561 events/s) | 315-byte mock stream, 27 events per run, output verified |
| `agent.workflow.parallel8_plus1` | 0.893 [0.8844, 0.9071] | 1,119.9 workflows/s (10,328.8 steps/s) | 9 tool steps (8 parallel + 1); workflow verified |
| `agent.tool_batch.mock8_sleep2ms_sequential` | 22.05 [21.76, 22.31] | 362.77 calls/s | 8 tool calls × 2 ms sleep, 1 worker, 0 mismatches (self-check PASS) |
| `agent.tool_batch.mock8_sleep2ms_workers4` | 5.948 [5.705, 6.014] | 1,344.9 calls/s | 8 tool calls × 2 ms sleep, 4 workers, 0 mismatches (self-check PASS) |

The parallel tool-batch row is **3.71× lower wall time** than the sequential row (22.0528 ms → 5.9482 ms) with identical input-ordered results. That is a scheduling/overhead measurement with a mock provider and sleep tools, not a real-LLM agent comparison.

**Matched JSON row (Domain D, not an agent-framework row):** `agent.json.stringify_parse_512records` — NYXO 1.515 ms [1.505, 1.523] vs Python 3.520 ms [3.384, 3.639], S = 2.324, p < 0.0001, **win**, against CPython's C `json` module on 512 records.

**Tests:** `nyx_agents` has 107 tests (12 unit + 95 integration: `provider_tools_test` 18, `rag_test` 12, `agent_workflow_test` 19, `p6_transport_test` 21, `p6_ann_test` 5, `p6_agents_test` 10, `security_hardening_test` 10). Sandboxing is path-canonicalisation confinement for built-in file tools, **not an OS sandbox**; memory is in-process only; workflows are single-process; no distributed execution or persistence layer is built in. The P13 `allow_network` fix closes a logical policy hole, not an OS isolation gap.

---

## 10. Vector search and RAG

**Exact vector search (`VectorIndex`).** Cosine, dot-product or Euclidean scoring; metadata filters; top-k using a bounded worst-first heap (only k hits materialised, no full sort) with an AVX1 f64 dot kernel for dim ≥ 16 and scalar tail; deterministic tie-break `(score desc, id asc)` verified against a brute-force reference. P7 added the heap and AVX1 kernel. `to_json`/`from_json`/`save`/`load` (`nyxo.vector_index.v1`, atomic writes, bit-exact f32 round trip, strict validation) exist as a Rust API; they are **not yet exposed through `nyx_ai.agents`**. `HashingEmbedder`, chunking, `Retriever` with char-budgeted context assembly and source lists, and JSON/JSONL/CSV loaders complete the RAG path; `VectorIndex` and `Retriever` are available in `nyx_ai.agents`.

**Matched vector rows (Domain D, 2/2 wins; category geomean S = 1.454):**

| Benchmark | NYXO ms [95% CI] | Reference ms [95% CI] | S | Verdict |
|---|---:|---:|---:|---|
| `agent.vector_index.cosine_2048x128_top10` | 0.1069 [0.1061, 0.1077] | 0.2054 [0.2049, 0.2062] | 1.921 | **win** |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.074 [0.0739, 0.0743] | 0.0814 [0.0809, 0.0817] | 1.100 | **win** |

These are wins over the Python reference harness on identical vectors, queries and filters; they follow the P7 fast paths (protocol-2.3 S was 0.155 / 0.379). **NYXO-only retriever rows** (no external RAG framework reference exists): `agent.retriever.hashing256_search_top5` 0.0439 ms [0.0438, 0.0443], 22,779 queries/s, 480 chunks, top doc `doc-004` score 0.5781; `agent.retriever.build_context_900chars` 0.0503 ms [0.0502, 0.0504], 19,881 contexts/s, 624 chars from 5 sources.

**Approximate search (`AnnIndex`, HNSW).** From-scratch HNSW in `nyx_agents/src/ann.rs`: deterministic SplitMix64 levels, heuristic neighbour selection, bidirectional links pruned to 2×M / M, greedy + beam search, metadata filters evaluated on collection, tombstones for deletion, `(score desc, id asc)` tie-break, `nyxo.ann_index.v1` persistence with strict graph validation and RNG continuation. It is a Rust API / benchmark-harness feature only — **not exposed through `nyx_ai.agents`** — with no SIMD kernel, no GPU path, no compaction/rebuild and no concurrent mutation. FAISS/hnswlib are not installed, so all five ANN rows are NYXO-only self-checks against NYXO's own exact `VectorIndex` (never wins/losses). The graph is built once untimed (`ann_build_ms` 287.44 ms) and search is single-threaded:

| Benchmark | Median ms [95% CI] | Throughput | Self-check / facts |
|---|---:|---|---|
| `agent.ann.cosine_2048x128_top10` | 0.0549 [0.0549, 0.0551] | 18,215 queries/s | 2,048 vectors, dim 128, M=16, ef_construction=200, ef_search=64, 32 queries; recall@10 = 1.0, error 0.0 ≤ 0.05 (PASS) |
| `agent.ann.cosine_2048x128_top10_filtered` | 0.0582 [0.0581, 0.0592] | 17,182 queries/s | 256 matching vectors; filtered recall@10 = 1.0, error 0.0 ≤ 0.05 (PASS) |
| `agent.ann.cosine_2048x128_batch32_top10` | 1.825 [1.821, 1.832] | 17,534 queries/s (57.24 µs/query) | 32 queries per iteration; recall@10 = 1.0, error 0.0 (PASS) |
| `agent.ann.persistence_save_load_128x128` | 5.87 [5.67, 6.075] | 170.35 roundtrips/s | 128 vectors, 262,587-byte file, `nyxo.ann_index.v1`, 0 mismatches (PASS); smaller index because `nyx_json` save+load dominates at 2,048 vectors |
| `agent.ann.incremental_update_2048x128` | 6.501 [6.163, 6.978] | 7,383.1 mutations/s | 48 mutations/iter; 2,064 live vectors before/after, 3,088 nodes, 1,024 tombstones, 0 errors (PASS) |

**Limits:** no external vector database adapters, no FAISS/hnswlib baseline, no hosted embedding service, ANN persistence is Rust-only, approximate recall is measured only against NYXO's own exact index on synthetic clustered data (32 queries), `nyx_json` dominates persistence at 2,048 vectors, and there is no concurrent mutation or compaction.

---

## 11. Data processing

**Scope (`nyx_data`, P9).** A dependency-light columnar engine (only dependency `nyx_json`), pure Rust, **single-threaded per operation**, exposed as a Rust API and through the benchmark harness only (no `nyx_ai` runtime binding yet). Storage: `Value` (`Null, Int, Float, Bool, Str`), `DataType`, and typed nullable columns — Int/Float/Bool `{values, valid}` and Str with a byte arena + `u32` offsets + validity bits. Operations: typed filter predicates (`Eq, Ne, Lt, Le, Gt, Ge, IsNull, IsNotNull`; nulls compare false); stable ascending/descending multi-key sort (nulls always last, -0.0/NaN canonicalisation, NaN after finite values); hash `group_by` (`Count, CountAll, Sum, Mean, Min, Max`; groups emitted sorted ascending, nulls last; Sum only Int/Float with all-null group = 0; Mean → Float; Count/CountAll → Int; all-null Mean/Min/Max = null); hash `join` (`Inner`, `Left`; identical key types required; null keys match null keys; output = left columns + right non-key columns; left order preserved; duplicate output names rejected); two-pass RFC 4180 CSV reader/writer with header validation, quotes, `""` escapes, embedded newlines, CRLF/LF/CR, BOM strip, blank-line skip, unquoted empty = null, quoted empty = `""`, quoted numeric/bool parsing, type inference Int → Float → Bool → Str with promotion, NaN/inf/-inf specials and line-numbered errors; flat-scalar JSONL reader; seeded Fisher-Yates splitmix64 train/test split. Tests: 18 `data_test.rs` integration tests + 7 deterministic P13 fuzz tests (`data_fuzz_security.rs`) + 1 doctest.

**Domain F — matched rows vs pandas 3.0.5 (5 rows, 2 wins, 2 losses, 1 close, geomean S = 1.023):**

| Benchmark | NYXO ms [95% CI] | pandas ms [95% CI] | S | p (Mann-Whitney) | Verdict |
|---|---:|---:|---:|---:|---|
| `data.csv.read_200k_rows` | 72.25 [70, 74.89] | 197.3 [191.6, 202.1] | 2.731 | 3.00e-06 | **win** |
| `data.filter_200k_rows` | 8.423 [7.95, 8.552] | 6.162 [5.857, 6.617] | 0.732 | <0.0001 | loss |
| `data.group_sum_200k_rows` | 21.51 [18.89, 22.71] | 40.09 [38.98, 43.39] | 1.864 | <0.0001 | **win** |
| `data.sort_200k_rows` | 74.44 [72.89, 75.79] | 73.28 [72.66, 75.99] | 0.984 | 0.5201 | close |
| `data.join_inner_200k_20k` | 10.57 [10.4, 10.72] | 3.237 [3.18, 3.316] | 0.306 | <0.0001 | loss |

**Workload and fairness notes.** Both harnesses generate the identical 200,000-row × 7-column CSV in memory (8,176,974 bytes; exact `csv_bytes` and FNV-1a 64 hash `19393221b43a1c3b` checked on both sides) and the identical 20,000-row in-memory lookup table, so no large fixture is committed. Parse/build of the input table is excluded from the filter/group/sort/join timings on both sides (read times include parsing). Table fingerprints are verified at 1e-9 relative + 1e-5 absolute floor for read/filter/sort/join and 1e-7 relative + 1e-6 floor for group-by (float64 summation order differs); row/column counts, column types, `csv_bytes`, `csv_fnv1a` and order-sensitive head/tail ids are checked for exact equality. NYXO rows are single-threaded; pandas 3.0.5 runs with its own defaults on the same host. The `data.sort_200k_rows` row has p = 0.5201 and S = 0.984 (within the 0.95–1.05 "close" band): it is reported as close, not a win or loss.

**Limits:** flat scalar columnar tables only (Int/Float/Bool/Str + nulls); no Parquet, ORC, Avro, Arrow IPC/FFI, SQL layer, out-of-core/streaming execution, multi-threaded operators, secondary index, datetime/decimal/list types, or window functions. Only these five workloads are benchmarked; Polars/PyArrow/DuckDB are not installed offline, so pandas is the only external data reference.

---

## 12. Compiler integration

### 12.1 Runtime tiers and native AOT

The frozen language pipeline keeps its tiered execution: Tier 0 tree-walker, Tier 1 bytecode VM with slot frames and guarded top-level loop promotion, Tier 2 integer specialization, Tier 3 x86-64 native JIT (hot integer functions/loops, W^X code cache, cooldown re-profiling, stats) and the native AOT compiler (typed SSA IR, optimisation pipeline, embedded C runtime and C codegen via clang/`NYXO_CC` or PATH compilers). `nyxo profile <file>` reports the selected tier and code-cache settings. Historical 0.1.0 canonical benchmark evidence at `bd7879d` is untouched; the AOT compiler's 18/18 ordinary canonical checksums were preserved by the AI work (ADR-0015).

**AI-aware compiler hooks:** an SSA scalar CSE pass (`local_cse_pass`) and an SSA-to-`nyx_aig` float-region planning pass (`NYXO_AI_PLAN=1`) treat tensor nodes as opaque barriers; planning is diagnostics-only and does not change codegen. Three `native_passes.rs` regression tests cover CSE/planning.

**AOT tensor compiler (`import nyx_ai` in `nyxo build --aot`).** A CPU-only `nyx_ai` tensor subset compiles natively: tensors, creation functions, elementwise operators/activations, views, reductions, softmax, matmul, concat/split and introspection, implemented with a boxed C runtime (`NxV`, `NxTensor*`, `nx_ai_call_fn`, `nx_ai_method_t`, `nx_ai_fused_f32`). It performs static shape/dtype validation, device and constant-branch folding (`cuda_available`/`gpu_available` fold to false/CPU), tensor-introspection folding and f32 elementwise fusion into a single C loop. `Var`/autograd, `nn`, `optim`, `losses`, `formats`, `agents`, `data` and `graph` are rejected by AOT and stay on the tiered runtime; there is no OpenCL backend in AOT. Four `p3_aot_*` regression tests and `examples/ai/09_aot_tensors.nyx` (1,903 bytes, CPU-only subset) cover this path.

**Host limitation:** no C compiler (`clang`, `gcc`, `cc`, `x86_64-w64-mingw32-clang`) is installed on PATH on the build host. Consequently the AOT success path (`nyxo build --aot`, `nyxo deploy --aot`) could not be exercised end-to-end locally; those commands fail explicitly with the backend's C-compiler lookup error, and the CLI tests accept either a verified AOT executable or that explicit failure with no partial bundle. The AOT tests that do not require a C compiler (static validation, folding, planning) pass.

### 12.2 `nyx_aig` graph IR and CPU optimiser

`nyx_aig` provides a tensor graph IR with shape/dtype inference, JSON serialisation and a stats-bearing executor. Optimisation passes: constant folding, algebraic simplification, common-subexpression elimination, elementwise fusion and dead-node elimination. It also performs static device/shape specialisation, kernel selection/caching over CPU implementations, memory planning, and executes via `CompiledGraph` / `run_graph`. Example `examples/ai/07_compiled_graph.nyx` demonstrates a graph shrinking from 17 to 11 nodes. Tests: 27 `aig_test.rs` tests. A CUDA device request fails explicitly. Until P10 the graph executor was CPU-only; `nyx_tensor::gpu` was a separate API.

### 12.3 P10 — explicit OpenCL execution of an f32 graph subset

P10 (`b05b13e`, ADR-0021) closes the "GPU not integrated into `nyx_aig`" gap without pretending the subset is a complete device backend:

- **Rust API (`crates/nyx_aig/src/gpu.rs`):** `GpuCompiledGraph::compile(&Graph)` validates the graph, applies **GPU-safe passes** (constant folding, algebraic simplification, CSE, dead-code elimination; **no elementwise fusion**, because fused expressions have no OpenCL kernel), validates again, and checks every live node against the supported subset. Unsupported ops/configurations fail at compile time with `AigError::UnsupportedOp("node <id> (<op>): ...")`; non-CPU device requests fail with `AigError::DeviceUnavailable`; there is **no silent CPU fallback**. `run(&GpuContext, &GpuStream, &[Tensor])` checks input count/shape/dtype, uploads f32 inputs and constants, executes each op through `GpuTensor` kernels, releases intermediates after their last consumer and downloads f32 outputs. `run_device(...)` accepts and returns `GpuTensor`s with no host transfers inside the call. Compiled graphs are reusable; `last_stats()` reports `GpuExecutionStats { nodes_executed, inputs_uploaded, constants_uploaded, outputs_downloaded, values_released }`. Convenience functions: `run_graph_gpu`, `check_gpu_supported`.
- **Supported subset (f32 only):** `Input`/`Const` f32; equal-shape `Binary` add/sub/mul (no broadcasting); `Unary` relu/sigmoid/tanh/silu/gelu (exact erf-based GELU matching CPU); scalar add/sub/mul; 2-D × 2-D `MatMul`; reduce-all sum/mean/max; last-axis `Softmax`/`LogSoftmax`; affine `LayerNorm` with 1-D `normalized_shape` equal to the last dimension.
- **Explicit compile-time rejections:** div/pow/max/min binary, neg/abs/sqrt/exp/log unaries, scalar div/pow, broadcasting, non-last-axis softmax, axis reductions, reduce-all min, reshape/transpose/permute/flatten/broadcast_to/concat, rms_norm, embedding, clip, fused elementwise nodes, non-float32 dtypes and `GpuTensor`-only device requests.
- **Language bridge (`crates/nyx_runtime/src/ai/graph.rs`):** `Graph.compile_gpu()` (compiles only, opens no device), `GpuCompiledGraph(graph)`, `GpuCompiledGraph.compile(graph)`, module helpers `graph.run_graph_gpu(graph, inputs)` and `graph.check_gpu_supported(graph)`; `GpuCompiledGraph` methods `open()` (lazy default OpenCL context), `is_open()`, `run(inputs)`, `last_stats()`, `inputs()`, `report()`, `stats()`, `graph()` / `to_json()`; `Graph.run_gpu(inputs)` compiles and runs in one call. Unsupported ops surface as `NotImplementedError`, device/runtime problems as `RuntimeError`, input mismatches as `ValueError`.
- **Tests:** `crates/nyx_aig/tests/gpu_graph_test.rs` (8 tests: real-GPU vs CPU on matmul+elementwise+softmax+reduce; LayerNorm+GELU+SiLU+sigmoid+tanh chain; log-softmax/scalar/reduce-mean/max; device-resident inputs/outputs; input count/shape/dtype errors and recovery; compile-time rejection of unsupported ops/dtypes/fusion/CUDA and no-fusion compile check); `crates/nyx_runtime/tests/gpu_graph_runtime.rs` (1 test: language-level GPU run vs CPU, reuse, helper/constructor/static paths, LayerNorm chain, bad-input recovery, explicit unsupported error); deterministic compile-time case `crates/nyx_runtime/tests/ai_cases/10_gpu_graph.nyx` + `.expected` (never opens a device, passes on any host). GPU execution tests use `open_or_skip` and skip explicitly if no OpenCL GPU is present.
- **No performance claim:** protocol 2.5 is unchanged by P10 and has no GPU graph benchmark row. On the reference GT 730, kernel-level GEMM and attention already lose to NYXO's CPU (Section 3), so GPU graph execution is not claimed to be faster; the value is explicit, verified, fail-loud GPU execution reachable from source.

**Compiler integration summary:** the AI stack is wired into the language in four ways: `nyx_ai` runtime bridge, `nyx_aig` explicit compiled graphs with a verified OpenCL subset, native-compiler AI-aware CSE/planning, and the AOT `nyx_ai` CPU tensor subset. Everything else fails explicitly; no unsupported op silently runs on the wrong device or tier.

---

## 13. Productivity and tooling

### 13.1 CLI

The 0.1.0 CLI (`run`, `profile`, `check`, `build`, `fmt`, `test`, `repl`, `version`, `help`) gained four real commands in P11 (`crates/nyx_runtime/src/tooling.rs`, `crates/nyxo_cli/src/main.rs`, ADR-0022):

| Command | Behaviour |
|---|---|
| `nyxo new <dir> [--name NAME]` | Creates `nyxo.json` (format `nyxo.project`, version 1), `main.nyx`, `tests/basic.nyx` + `tests/basic.expected`, `README.md`, `.gitignore` in a missing or empty directory. Name pattern `[a-z0-9][a-z0-9_-]{0,63}`; default derived from the directory name. Scaffolded project runs (`Hello, world!`, `sum 1..10 = 55`) and `nyxo test tests` passes. |
| `nyxo doctor [--json] [path]` | Reports tool version, OS/arch, CPU count/features/SIMD backend, JIT state/cache limit, OpenCL GPU probe (devices/vendor/driver/OpenCL C version/compute units/memory/compiler availability/reason), CUDA probe (`available: false` with driver facts), and native AOT C-compiler availability. With a path, validates a project (`nyxo.json` + entry) or a deployment bundle (`nyxo-deploy.json` via the same verifier as `verify`); invalid/unrecognised paths exit 1. Missing GPU/compiler is informational. `--json` prints compact JSON on stdout. |
| `nyxo deploy <path> [-o DIR] [--name NAME] [--aot]` | Builds a bundle from a project directory (entry from `nyxo.json`) or a single `.nyx`/`.py` file. Default output `dist/<name>`; non-empty existing output refused (no `--force`). Payload copied to `app/` preserving relative paths; hidden files/dirs, top-level `tests/`, `dist`, `.nyxo`, `.git`, `node_modules`, `target`, `nyxo-target`, `__pycache__`, `nyxo.json`, `nyxo-deploy.json` and top-level `README.md` excluded; symlinks rejected; every file's byte size and SHA-256 recorded in `nyxo-deploy.json` (format `nyxo.deploy`, version 1, plus name/entry/description/aot/nyxo_version/launchers/files/executable). `run.cmd` and `run.sh` launchers invoke `nyxo run app/<entry>` (or the native executable for `--aot`). `--aot` compiles via the typed-SSA backend to `app/<name>[.exe]`, or exits 1 with the backend error and clears the output (no partial bundle, no silent fallback). |
| `nyxo verify <dir>` | Re-reads `nyxo-deploy.json` and rejects malformed manifests, unsafe/duplicate/absolute/`..`/backslash/colon paths, missing files, truncation or size mismatch, SHA-256 mismatch, missing/unexpected executable, missing entry, non-regular files and any unlisted extra file under `app/`. Since P13, symlinks at `app`, payload, executable or any intermediate path component are rejected via `symlink_metadata`. Exits 1 on the first failure. |

`nyxo.json` is a JSON project manifest for this tooling subset — **not** the Phase 9 `nyxo.toml` package manager; there is no dependency resolution, lockfile, registry or publishing. SHA-256 checksums provide **integrity, not authenticity**: there is no signing or trusted-key verification, so a bundle whose manifest and files are both replaced would verify. A non-AOT bundle requires `nyxo` on `PATH` at run time; single-file deployment copies only that file (local imports are not resolved). Tests: 5 `tooling` unit tests (name derivation/validation, manifest round-trip and rejection, safe-relative path traversal, SHA-256 known vector) and 10 CLI integration tests in `crates/nyxo_cli/tests/tooling.rs` (scaffold+test+doctor; name rules/empty dir; project deploy+launchers+verify+doctor; nested resources/exclusions; single-file deploy/default output/tamper detection; `--aot` either builds a verified executable or fails explicitly with no partial bundle; invalid inputs/manifests/names/usage; doctor human/JSON and error paths; plus P13 manifest edge cases and symlink cases, which ran on Windows).

### 13.2 VS Code extension (P12)

`editors/vscode/` is the language-support extension (package version 0.1.0). P12 (`a46b698`, ADR-0023) kept the six existing commands (`runFile`, `stopExecution`, `selectRuntime`, `buildCli`, `openTerminal`, `checkFile`) and added five CLI-backed commands, for **11 commands total**:

| Command | Action |
|---|---|
| `nyxo.formatDocument` | Saves the file, runs `nyxo fmt <file>`, applies returned source as a `WorkspaceEdit` if changed, reports parse diagnostics on failure; also registered as the `.nyx` document formatting provider. |
| `nyxo.profileFile` | Runs `nyxo profile <file>` through the shared output-channel process runner (real stdout/stderr/exit code). |
| `nyxo.runTests` | Runs `nyxo test <dir>` from the workspace folder (or active file's directory) with new setting `nyxo.testDirectory` (default `tests`), reporting pass/failure. |
| `nyxo.deployBundle` | Picks the workspace project (`nyxo.json`) or active `.nyx` file and asks via Quick Pick for source bundle or native AOT bundle (`nyxo deploy <path>` / `--aot`); relies on the CLI's default output directory and non-empty-output refusal. |
| `nyxo.runDoctor` | Runs `nyxo doctor [workspace]` for environment diagnostics and project/bundle validation. |

Menu contributions add profile and format to the `.nyx` editor context menu (joining run/check); the editor/title Run button and command-palette entries for all 11 commands remain. Hovers/completions include the P10 GPU graph symbols (`graph.Graph`, `graph.GpuCompiledGraph`, `compile_gpu`, `run_gpu`, `run_graph_gpu`, `check_gpu_supported`, updated `graph` description); hover resolution resolves full dotted names such as `nyx_ai.graph.check_gpu_supported` before falling back to the last segment (a bug the smoke harness caught and fixed). Other P12 details: extension package stays 0.1.0; `.vscodeignore` excludes `test/**`; README updated; no new npm dependencies and no npm API additions beyond stable providers/menus.

**Verification (2026-12-28):** `tsc -p .` (TypeScript 5.9.3) exited 0; headless `node test/extension_smoke.js` (`npm run smoke`, with `NYXO_TEST_EXE` pointing at the P11 debug `nyxo.exe`) printed `extension smoke: OK (commands=11, CLI=...)` and exited 0. The stub harness loads compiled `out/extension.js` with a minimal `vscode` API stub and verifies registration of 11 commands/1 completion/1 hover/1 formatting provider, `from nyx_ai import` completions including `graph`, GPU graph hovers, format error/success paths, `runTests` against a scaffolded project through the real CLI (`test: 1 cases, 0 failures`), `deployBundle` creating `dist/demo/nyxo-deploy.json` accepted by `nyxo verify`, `runDoctor` output and `profileFile` output. `vsce package` (3.9.2, `--allow-missing-repository --allow-star-activation`) rebuilt `nyxo-language-support-0.1.0.vsix` (22,856 bytes, SHA-256 `3dde9e8c72d8c6e7fd2d282131ccd962e52df003d0e30d89f7dbadc98ffaf258`); the packaged `extension/out/extension.js` was checked for the new command ids. **No live VS Code desktop window or Electron extension host was available**, so Quick Pick focus, editor rendering and workspace-trust UI were not exercised interactively; no marketplace publishing, signing or installation on this host is claimed.

### 13.3 Examples, runtime cases and developer surface

Ten executable examples live in `examples/ai/` (`01_tensor_basics`, `02_autograd_gradcheck`, `03_neural_networks`, `04_transformer_lm`, `05_agents_tools`, `06_rag_vector_search`, `07_compiled_graph`, `08_interop_formats`, `09_aot_tensors`, `10_inference_quantization`), plus ten byte-exact AI runtime cases under `crates/nyx_runtime/tests/ai_cases/` with `.expected` files. The `nyx_ai` runtime API covers `Tensor`, `Var`, `nn`, `optim`, `losses`, `formats`, `graph` (including `GpuCompiledGraph`), `agents`, data helpers, tokenizer/training helpers and model load/save (documented in [`docs/ai/README.md`](README.md)). Limitations to keep in mind: `nyxo fmt` is a simple line printer (no configuration, import sorting or range formatting); `nyxo test` runs `.nyx` case pairs, not Cargo tests; there is no LSP/DAP server, inlay hints or semantic tokens; `deployBundle` has no output-path picker; `runTests` runs only the configured test directory; `nyx_media`, `nyx_data`, `gradcheck`, `AnnIndex` and `VectorIndex` persistence are not exposed through `nyx_ai` yet.

---

## 14. Security

### 14.1 P13 audit and hardening

The P13 audit (`5227626`, ADR-0024) was code-review driven over untrusted-input paths: JSON, CSV/JSONL, image/WAV/zlib decoders, HTTP response framing, URL/header construction, tool policy/audit redaction and deployment-bundle verification. All crates are safe Rust; no confirmed exploitable memory unsafety was found, but the audit found six classes of hardening gaps, including debug-build panics on hostile WAV metadata. No new dependencies or public API breaks were introduced; protocol 2.5 data is unchanged.

| Area | Gap found | Fix | Locked in by |
|---|---|---|---|
| HTTP transport (`nyx_agents/src/provider.rs`, `winhttp.rs`) | TCP transport forwarded caller `Host`, `Content-Length`, `Transfer-Encoding`, `Connection` (framing override); non-token header names and CR/LF/NUL values accepted; URLs with whitespace/control/userinfo/unbracketed IPv6/invalid ports/hostname junk accepted | Shared `validate_http_headers` and `is_reserved_request_header`; both WinHTTP and TCP validate headers; TCP never forwards transport-owned framing headers; `Host` always derived from parsed URL; `parse_http_url`/`parse_http_url_any` reject/normalise as above; fragments stripped, `?`-only query normalised to `/?...`, hostname charset restricted (IPv6 hex/`:`/`.`/`%`) | 10 `security_hardening_test.rs` tests incl. header injection, reserved headers, URL rejection |
| HTTP response parsing | `decode_chunked` overflowed on `size + 2` and did not require CRLF after chunk data; status codes outside 100–999 accepted | `data.len() < 2 \|\| size > data.len() - 2` before slicing; CRLF check after chunk data; three-digit status 100–999 required | Hostile chunked cases and seeded response-byte mutations |
| Tool policy/audit (`nyx_agents/src/tools.rs`) | `SandboxPolicy::allow_network` was not enforced: a Network tool attached to a sandbox with `allow_network=false` could run; redaction missed hyphen/dot/space keys (`api-key`, `X-API-Key`, `api.key`, `set-cookie`) and `passwd`/`pwd` forms | `allow_network=false` rejects Network-capability tools at registration/`set_policy` and denies at execution (`PermissionDenied`) when a sandbox is attached; `sensitive_key` normalises `-`/`.`/spaces to `_`, lowercases and adds `passwd`, `cookie`, `pwd`/`_pwd` (benign `query`, `computer`, `keyboard`, `monkey` survive) | `security_hardening_test.rs` network enforcement, redaction, sandbox traversal/symlink escape cases |
| Bundle verification (`nyx_runtime/src/tooling.rs`) | `verify_bundle` followed symlinks via `fs::read`; a symlinked file pointing outside with a matching hash, or a symlinked `app`, was not rejected | `check_bundle_file` walks every manifest path component with `symlink_metadata`, rejects symlinks at any component, requires real directories and a regular final file; `verify_bundle` requires `app` to be a real non-symlink directory; malformed paths, duplicates, bad SHA/length, unlisted files and executable/AOT mismatches rejected | `nyxo_cli/tests/tooling.rs` +2 tests (10 total); symlink cases ran on Windows (payload, unlisted, `app`, executable, nested dir) |
| Media metadata (`nyx_media/src/audio.rs`) | `encode_pcm16` overflowed `u16` `block_align` / `u32` `byte_rate` on hostile metadata (debug panic); `resample_linear` could compute an enormous allocation | Saturating multiplication for `byte_rate`/`block_align`; `resample_linear` finite/range guards, `MAX_RESAMPLE_FRAMES = 100_000_000`, `checked_mul` + `try_reserve_exact`, `MediaError::Format` on overflow/allocation failure | 6 `media_fuzz_security.rs` tests incl. hostile metadata and seeded WAV mutations |
| Deterministic fuzz-style regression suites | No fuzzing harness and no new dependencies allowed offline | 31 new `#[test]` functions using a fixed-seed xorshift PRNG and fixed corpora: `nyx_json` 6, `nyx_data` 7, `nyx_agents` 10, `nyx_media` 6, `nyxo_cli` +2 | `json_fuzz_security.rs`, `data_fuzz_security.rs`, `security_hardening_test.rs`, `media_fuzz_security.rs`, `tooling.rs` |

Test-count growth: 401 → **432** (31 new tests). JSON tests cover depth limits, malformed documents, exact integer/escape handling, large flat inputs, seeded byte mutations and random-alphabet strings with parse/stringify round trips for accepted values; data tests cover malformed CSV/JSONL, round trips, seeded mutations and nested-JSONL stack safety; agent tests cover policy, redaction, sandbox escapes, header injection, URL rejection, chunked framing, response-byte mutations, JSON Pointer edges, SSE chunk-boundary invariance, random SSE input and OpenAI delta splitting; media tests cover image headers/dimension limits, seeded PNG/BMP/PPM mutations with re-encode round trips, hostile WAV metadata, malformed WAV, seeded WAV mutations, zlib/raw inflate hostile streams and seeded mutations with output caps.

### 14.2 Existing security controls

Earlier phases contribute: WinHTTP HTTPS with OS trust-store validation, TLS 1.2/1.3, post-handshake security-flag rejection, no insecure flag, worker-thread deadline/cancellation, 16 MiB cap, cookies disabled and connection reuse; API keys read from environment at call time and never logged; provider retry policy never retries cancellation/other 4xx; typed tool arguments/schemas, run-correlated audit redaction, atomic `max_calls`/run budgets, approval callbacks, cancellation tokens and `ToolEvent` without arguments; sandbox root/writable confinement for built-in file tools via canonicalisation; bundle SHA-256 manifests; safe-Rust parsing throughout. P13 makes the sandbox `allow_network` flag real and closes the header/URL/symlink/overflow classes.

### 14.3 Residual risks and limits

- **No OS or container sandbox:** tool sandboxing is path-canonicalisation confinement plus logical policy checks; a malicious in-process tool can still do anything the host process can. P13 is not OS isolation.
- **Integrity, not signing:** `nyxo verify` detects accidental corruption and manifest/payload mismatch but not an attacker who rewrites both payload and manifest.
- **Bounded fuzzing:** the seeded PRNG corpora are deterministic and reproducible but bounded, not exhaustive and not coverage-guided; no external fuzzer (`cargo-fuzz`, AFL, libFuzzer) is available on stable offline Rust.
- **DoS-class panics:** in safe Rust, remaining panics or allocation aborts on hostile input would be denial-of-service classes, not memory corruption; `Vec` allocation inside panic-free parsers can still abort under extreme memory pressure. Media decoders enforce `MAX_IMAGE_PIXELS`/`MAX_RESAMPLE_FRAMES`, but no universal input-size budgeting exists across all parsers.
- **Scope gaps:** concurrency primitives and SHA-256 were not part of this audit beyond existing round-trip/known-vector tests; trailing bytes after zlib/HTTP bodies are tolerated by existing consumers; hosted-LLM and live VS Code behaviour remain untested on this host.

---

## 15. Hardware and environment

All protocol-2.5 measurements were taken on one Windows x86-64 host, offline, on 2026-12-28. Three independent runs per harness were pooled per-repetition (protocol-2.5 runs were produced interleaved within one window: NYXO run i then Python run i; protocol-2.3/2.4 used three NYXO runs then three Python runs).

| Item | Value |
|---|---|
| OS | Windows 10 Pro, version 10.0.19045, build 19045 (`Windows-10-10.0.19045-SP0`) |
| CPU | Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz — 4 cores, 8 logical CPUs (single socket, NUMA not probed) |
| RAM | 15.96 GiB visible |
| CPU ISA detected | SSE2, SSE4.1, SSE4.2, AVX = true; AVX2, FMA, NEON = false |
| NYXO CPU backend | `avx1-runtime` (AVX1 kernels + scalar fallback); no AVX2/FMA kernels exist |
| Effective threads | NYXO 8 (`NYXO_NUM_THREADS` unset); OpenBLAS/OMP 8 (`OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`) |
| GPU (used) | NVIDIA GeForce GT 730, platform NVIDIA CUDA, vendor NVIDIA Corporation, driver 391.35, device version OpenCL 1.1 CUDA, OpenCL C 1.1, 2 compute units, max clock 1400 MHz, max work group 1024, global memory 4,294,967,296 bytes (4 GiB), local memory 49,152 bytes, 64-bit addresses |
| Other OpenCL device | Intel(R) OpenCL platform (OpenCL 1.2, vendor Intel) exposes one CPU device (i7-3770); **excluded** by GPU-only discovery |
| CUDA | Not compiled into this build (`cuda_available=false`); CUDA driver 9.1 loaded and reports 1 device (GT 730, 4096 MiB, compute capability 2.1) |
| GPU execution gate | Every GPU row emitted only after `GpuContext::verify_execution()` passed; every row's output downloaded and compared with the native CPU result; `skipped_protocol_rows: []` |
| Rust toolchain | rustc 1.101.0 (4fe83d837 2026-12-22), LLVM 23.1.8; cargo 1.101.0 (6b5fa4792 2026-12-16); target `x86_64-pc-windows-gnu`; edition 2021; declared MSRV 1.75; release profile `lto="thin"`, `codegen-units=1`; `RUSTFLAGS` unset; no `.cargo/config.toml` changes beyond target-dir |
| Reference Python runtime | Host Python runtime 3.14.7 (runner `benchmarks/ai/python_baseline.py`, platform Windows-10-10.0.19045-SP0, AMD64, 8 logical CPUs) |
| NumPy / BLAS | NumPy 2.5.2; `scipy-openblas` 0.3.34.0.0; OpenBLAS 0.3.34.0.0 `USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`; 8 threads |
| ONNX Runtime | 1.30.0; providers listed: AzureExecutionProvider, CPUExecutionProvider; session uses only CPUExecutionProvider (`intra_op_num_threads=0`, `inter_op_num_threads=0`, defaults); hand-encoded CausalLM ONNX model 1,468,511 bytes, SHA-256 `a6e3fcf807cd0efa36df582b4c17b98b1ae9d572374549003aea308185256fed`; ONNX IR 7 / opset 17 |
| Data / media references | pandas 3.0.5; Pillow 12.3.0 (with NumPy 2.5.2 and Python `zlib` for media reference rows/fixtures); CPython `json` and pure-Python tokenizer byte-list round trip |
| Measurement policy | 3 independent runs per harness, per-repetition raw timings pooled; median with order-statistic 95% CI (exact binomial for n ≤ 1024); two-sided Mann-Whitney U (normal approx, tie/continuity corrected) and Welch t for every matched row; 0.95 ≤ S ≤ 1.05 flagged close; six domains never combined; `S = T_ref / T_NYXO = 1 / R_t`; outputs verified by fingerprint/numel/throughput-consistency checks before comparison |

**Not available on this host (causes explicit failures or NYXO-only rows):** CUDA compiler/toolkit and a supported CUDA GPU (GT 730 is compute capability 2.1 and no CUDA kernels are compiled); C compiler on PATH for native AOT (`clang`/`gcc`/`cc`/`x86_64-w64-mingw32-clang` absent); `cargo fmt`; hosted LLM API key; TLS on non-Windows fallback; VS Code desktop app and `@vscode/test-electron`; PyTorch, TensorFlow, JAX, PEFT, transformers, Hugging Face `tokenizers`/`safetensors`, `onnx`, FAISS, hnswlib, Polars, PyArrow, DuckDB; llama.cpp; `clinfo`. The offline build uses the vendored registry with only the four crates listed in Section 1.

---

## 16. Complete benchmark tables (protocol 2.5)

Protocol 2.5 (`benchmarks/ai/benchmark_protocol.json` and `AI_BENCHMARK_MANIFEST.json`) is authoritative. It defines **75 rows = 63 CPU rows (38 matched against a reference + 25 CPU NYXO-only) + 12 OpenCL GPU rows (NYXO-only)** across six domains, with no combined score. Every matched row compares equivalent workloads/inputs/dtypes on the reference host and verifies outputs before timing; NYXO-only rows carry `reference_available = false` and are never counted as wins or losses. Medians are pooled across 3 independent runs; brackets are 95% confidence intervals of the median (distribution-free order statistics, exact binomial for n ≤ 1024). `R_t = T_NYXO / T_ref`; `S = T_ref / T_NYXO = 1 / R_t` (S > 1 means NYXO faster). p-values are two-sided Mann-Whitney U (normal approximation, tie/continuity corrected); 0.95 ≤ S ≤ 1.05 is flagged close. `all_verified = true`, `manifest_ok = true`, fingerprint drift 0.0 for both harnesses, 38/38 matched rows verified, 14/14 self-checks PASS, no missing measured or reference rows.

### 16.1 Domain and category summary

| Domain | Matched | Wins | Non-wins (incl. close) | Close | NYXO-only CPU | GPU NYXO-only | Geomean S | Geomean R_t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A — numerical computing | 12 | 4 | 8 | 0 | 0 | 12 | 0.954 | 1.049 |
| B — machine-learning training | 0 | 0 | 0 | 0 | 9 | 0 | n/a | n/a |
| C — model inference | 13 | 2 | 11 | 0 | 3 | 0 | 0.485 | 2.064 |
| D — AI data infrastructure | 8 | 5 | 3 | 0 | 7 | 0 | 0.984 | 1.016 |
| E — agents/orchestration | 0 | 0 | 0 | 0 | 6 | 0 | n/a | n/a |
| F — data engineering | 5 | 2 | 3 | 1 | 0 | 0 | 1.023 | 0.977 |
| **Total** | **38** | **13** | **25** | **1** | **25** | **12** | — | — |

The single close row is `data.sort_200k_rows` (S = 0.984, p = 0.5201); it is included in Domain F's non-wins. The other 37 matched rows have p < 0.05.

| Category | Rows | Wins | Geomean S | Domain |
|---|---:|---:|---:|---|
| `tensor_cpu` | 8 | 3 | 0.928 | A |
| `quantized_kernel` | 3 | 0 | 0.723 | A |
| `attention_kernel` | 1 | 1 | 2.727 | A |
| `model_inference` | 13 | 2 | 0.485 | C |
| `tokenization` | 1 | 1 | 1.244 | D |
| `agent_runtime` | 1 | 1 | 2.324 | D |
| `vector_search` | 2 | 2 | 1.454 | D |
| `media_image` | 3 | 1 | 0.776 | D |
| `media_audio` | 1 | 0 | 0.307 | D |
| `data_processing` | 5 | 2 | 1.023 | F |

### 16.2 Matched reference rows (all 38)

#### 16.2.1 Domain A — numerical computing (12 matched rows)

References: NumPy 2.5.2 ndarray / OpenBLAS 0.3.34.0.0 SGEMM; weight-only quantized rows compare against SGEMM on pre-dequantized f32 weights (disclosed non-equal work); fused attention compares against a materialised NumPy/OpenBLAS causal GQA reference.

| Benchmark | Category | NYXO ms [95% CI] | Reference ms [95% CI] | R_t | S | p | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | tensor_cpu | 2.732 [2.592, 3.093] | 2.327 [2.077, 2.435] | 1.174 | 0.852 | <0.0001 | loss |
| `tensor.bmm.8x128x128_f32` | tensor_cpu | 0.7046 [0.6266, 0.7749] | 0.9979 [0.9835, 1.025] | 0.706 | 1.416 | <0.0001 | **win** |
| `tensor.softmax.256x1024_f32` | tensor_cpu | 2.993 [2.73, 3.109] | 3.27 [3.185, 3.321] | 0.915 | 1.093 | <0.0001 | **win** |
| `tensor.layernorm.256x512_f32` | tensor_cpu | 0.4672 [0.4625, 0.4792] | 0.5146 [0.5111, 0.5248] | 0.908 | 1.101 | 0.0003 | **win** |
| `tensor.embedding.8192x256_idx128x64_f32` | tensor_cpu | 2.617 [2.464, 2.673] | 2.309 [2.278, 2.327] | 1.134 | 0.882 | <0.0001 | loss |
| `tensor.attention.4x4x128x64_f32` | tensor_cpu | 6.008 [5.816, 6.148] | 5.628 [5.54, 5.673] | 1.068 | 0.937 | 0.0218 | loss |
| `tensor.mlp.128x512_2048_relu_f32` | tensor_cpu | 9.94 [9.517, 10.16] | 6.82 [6.649, 7.022] | 1.457 | 0.686 | <0.0001 | loss |
| `tensor.transformer_block.2x128x256_f32` | tensor_cpu | 14.01 [13.48, 14.23] | 9.343 [9.145, 9.751] | 1.499 | 0.667 | <0.0001 | loss |
| `quant.matmul.int8_per_channel.256x512x256` | quantized_kernel | 1.094 [1.003, 1.19] | 0.6396 [0.6251, 0.7082] | 1.711 | 0.584 | <0.0001 | loss |
| `quant.matmul.int8_affine_per_tensor.256x512x256` | quantized_kernel | 1.036 [1.004, 1.088] | 0.9255 [0.7943, 0.99] | 1.119 | 0.894 | 0.0001 | loss |
| `quant.matmul.int4_group32.256x512x256` | quantized_kernel | 1.282 [1.205, 1.315] | 0.926 [0.9051, 0.9522] | 1.384 | 0.723 | 8.00e-06 | loss |
| `attention.fused.causal_gqa.4x4x128x64_f32` | attention_kernel | 5.033 [4.604, 5.89] | 13.72 [13.2, 14.17] | 0.367 | 2.727 | <0.0001 | **win** |

#### 16.2.2 Domain C — model inference (13 matched rows)

Reference: ONNX Runtime 1.30.0 CPUExecutionProvider on the hand-encoded ONNX graph (IR 7, opset 17) from the exported seed-7 tiny CausalLM (295,552 parameters). All 13 rows verify logit fingerprints and 24 greedy token ids; GELU differs (A&S 7.1.26 approximation vs exact erf) within tolerance.

| Benchmark | NYXO ms [95% CI] | ONNX Runtime ms [95% CI] | R_t | S | p | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `model.forward.b1x32_f32` | 4.439 [4.407, 4.528] | 1.073 [1.026, 1.154] | 4.138 | 0.242 | <0.0001 | loss |
| `model.forward.b4x32_f32` | 13.19 [13.05, 13.3] | 3.172 [2.96, 3.266] | 4.158 | 0.240 | <0.0001 | loss |
| `model.kv_cache_decode.24steps_f32` | 34.58 [34.5, 34.73] | 15.98 [14.56, 17.06] | 2.163 | 0.462 | <0.0001 | loss |
| `model.generate.greedy_24tok_f32` | 39.37 [39.01, 39.86] | 15.78 [15.11, 16.75] | 2.495 | 0.401 | <0.0001 | loss |
| `model.prefill.t8_f32` | 2.306 [2.283, 2.349] | 0.775 [0.7308, 0.8598] | 2.976 | 0.336 | <0.0001 | loss |
| `model.prefill.t32_f32` | 4.46 [4.43, 4.503] | 1.549 [1.444, 1.678] | 2.879 | 0.347 | <0.0001 | loss |
| `model.prefill.t64_f32` | 7.709 [7.562, 7.938] | 2.081 [1.999, 2.131] | 3.705 | 0.270 | <0.0001 | loss |
| `model.decode_step.ctx8_f32` | 1.424 [1.415, 1.435] | 0.7125 [0.6913, 0.7188] | 1.999 | 0.500 | <0.0001 | loss |
| `model.decode_step.ctx32_f32` | 1.788 [1.769, 1.815] | 0.6736 [0.6475, 0.6976] | 2.655 | 0.377 | <0.0001 | loss |
| `model.decode_step.ctx60_f32` | 2.002 [1.975, 2.019] | 0.6845 [0.6548, 0.7196] | 2.925 | 0.342 | <0.0001 | loss |
| `model.engine.forward.b1x32_f32` | 1.613 [1.609, 1.625] | 1.379 [1.355, 1.412] | 1.170 | 0.855 | <0.0001 | loss |
| `model.engine.decode_step.ctx32_f32` | 0.356 [0.3431, 0.3607] | 0.7562 [0.6708, 0.7957] | 0.471 | 2.124 | <0.0001 | **win** |
| `model.engine.generate.greedy_24tok_f32` | 9.308 [9.231, 9.371] | 19.02 [17.81, 21.2] | 0.489 | 2.043 | <0.0001 | **win** |

#### 16.2.3 Domain D — AI data infrastructure (8 matched rows)

| Benchmark | Category | NYXO ms [95% CI] | Reference ms [95% CI] | R_t | S | p | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | tokenization | 3.338 [3.145, 3.481] | 4.152 [3.873, 4.399] | 0.804 | 1.244 | <0.0001 | **win** |
| `agent.json.stringify_parse_512records` | agent_runtime | 1.515 [1.505, 1.523] | 3.52 [3.384, 3.639] | 0.430 | 2.324 | <0.0001 | **win** |
| `agent.vector_index.cosine_2048x128_top10` | vector_search | 0.1069 [0.1061, 0.1077] | 0.2054 [0.2049, 0.2062] | 0.520 | 1.921 | <0.0001 | **win** |
| `agent.vector_index.cosine_2048x128_top10_filtered` | vector_search | 0.074 [0.0739, 0.0743] | 0.0814 [0.0809, 0.0817] | 0.909 | 1.100 | <0.0001 | **win** |
| `media.image.decode_png_1024x768` | media_image | 48.06 [47.88, 48.45] | 15.43 [14.4, 16.29] | 3.114 | 0.321 | <0.0001 | loss |
| `media.image.resize_1024x768_to_256x192` | media_image | 3.478 [3.467, 3.494] | 13.05 [12.73, 13.26] | 0.267 | 3.751 | <0.0001 | **win** |
| `media.image.encode_png_256x192` | media_image | 0.3951 [0.3879, 0.3956] | 0.1535 [0.1526, 0.1565] | 2.574 | 0.388 | <0.0001 | loss |
| `media.audio.logmel_10s_16k_80mel` | media_audio | 35.27 [34.98, 35.54] | 10.84 [10.76, 11] | 3.253 | 0.307 | <0.0001 | loss |

Disclosures for Domain D: the tokenizer reference is a pure-Python UTF-8 byte-list round trip (no Hugging Face tokenizers baseline installed); the JSON reference is CPython's C `json`; the vector rows use the same vectors/queries/filters in Python; the media references are Pillow/libpng (decode), a NumPy mirror of the documented bilinear formula (resize), NumPy + zlib stored blocks (encode) and NumPy float64 rfft/HTK mel (log-mel).

#### 16.2.4 Domain F — data engineering (5 matched rows)

Reference: pandas 3.0.5 on the same generated 200,000-row × 7-column CSV (8,176,974 bytes, FNV-1a 64 `19393221b43a1c3b`) and 20,000-row lookup table; table build excluded from filter/group/sort/join on both sides; NYXO single-threaded. Full conditions in Section 11.

| Benchmark | NYXO ms [95% CI] | pandas ms [95% CI] | R_t | S | p | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `data.csv.read_200k_rows` | 72.25 [70, 74.89] | 197.3 [191.6, 202.1] | 0.366 | 2.731 | 3.00e-06 | **win** |
| `data.filter_200k_rows` | 8.423 [7.95, 8.552] | 6.162 [5.857, 6.617] | 1.367 | 0.732 | <0.0001 | loss |
| `data.group_sum_200k_rows` | 21.51 [18.89, 22.71] | 40.09 [38.98, 43.39] | 0.536 | 1.864 | <0.0001 | **win** |
| `data.sort_200k_rows` | 74.44 [72.89, 75.79] | 73.28 [72.66, 75.99] | 1.016 | 0.984 | 0.5201 | close |
| `data.join_inner_200k_20k` | 10.57 [10.4, 10.72] | 3.237 [3.18, 3.316] | 3.265 | 0.306 | <0.0001 | loss |

### 16.3 CPU NYXO-only rows (all 25)

These rows have `reference_available = false`; they are **not wins or losses**. They cover Domain B training (9), Domain C quantized models and SSE decoding (3), Domain D RAG and ANN (7) and Domain E agent runtime/tool batches (6). Fourteen carry protocol-declared self-checks (`self_verified = true`); the remaining eleven are verified by output/state assertions recorded in the row details.

| Benchmark | Category | Median ms [95% CI] | Rate | Verification / key facts |
|---|---|---:|---|---|
| `model.quant.int8_per_channel.forward.b1x32` | model_inference | 1.73 [1.71, 1.755] | 18,500 tokens/s (577.3 forwards/s) | 762,368 weight bytes vs 1,444,352 f32 (1.895×); max logit diff 0.00964 ≤ 0.05; self-check PASS |
| `model.quant.int4_group32.forward.b1x32` | model_inference | 2.205 [2.191, 2.227] | 14,510 tokens/s (452.6 forwards/s) | 670,208 weight bytes vs 1,444,352 f32 (2.155×); max logit diff 0.14421 ≤ 0.5; self-check PASS |
| `mlp.train_step.b128_512_512_10_adamw_f32` | ml_train | 17.34 [17.09, 17.8] | 57.682 steps/s | 267,786 params; loss 1.974756 → 1.606676 (decreased) |
| `mlp.forward_backward.b128_512_512_10_f32` | ml_train | 8.325 [8.203, 8.446] | 120.12 steps/s | loss 2.302532 |
| `mlp.optimizer_step.adamw_512x512_f32` | ml_train | 8.778 [8.714, 8.848] | 113.92 steps/s | 267,786 params |
| `causal_lm.train_step.b1x32_f32` | ml_train | 26.54 [25.71, 27.92] | 37.684 steps/s | 295,552 params; loss 5.535269 → 1.02798 (decreased) |
| `gradcheck.mlp.b4x8_8_12_4_f64` | ml_train | 10.68 [10.42, 10.96] | 93.603 passes/s | 192/192 elements, 0 failed; max abs 3.3948e-9; max rel 1.3759e-5; self-check PASS |
| `gradcheck.causal_lm.b1x5_f64_sampled` | ml_train | 5.123 [5.054, 5.235] | 195.18 passes/s | 8/1,296 sampled (2 per input), 0 failed; max abs 3.1079e-10; max rel 5.4397e-7; self-check PASS |
| `causal_lm.lora_train_step.b1x32_f32` | ml_train | 18.99 [18.71, 19.42] | 52.671 steps/s | 322,176 params (26,624 LoRA, 12 modules, rank 8); loss 6.039048 → 4.313286 |
| `trainer.grad_accum.b7x8_accum3_f32` | ml_train | 5.957 [5.821, 6.129] | 167.86 trainer epochs/s | 2,224 params; 4 micro-batches, 2 optimizer steps; loss diff 0.0, grad-norm diff 2.7498e-8, weight diff 2.9802e-8; self-check PASS |
| `trainer.checkpoint_roundtrip.b1x8_f32` | ml_train | 19.12 [18.29, 19.83] | 52.293 roundtrips/s | weights diff 0.0, optimizer diff 0.0, dropout restored (4 sites); 3,552,383 bytes; self-check PASS |
| `agent.tool_dispatch.add_sequential` | agent_runtime | 0.0021 [0.0021, 0.0021] | 476,190 calls/s | result 42.0; 2,021 audit entries |
| `agent.tool_dispatch.add_concurrent_8threads` | agent_runtime | 7.905 [7.418, 8.247] | 1,012,000 calls/s | 8 threads, 8,000 calls/iter; 1.0227 µs wall/call |
| `agent.streaming.mock_text_315bytes` | agent_runtime | 0.0246 [0.0246, 0.0247] | 40,650 runs/s (1,097,561 events/s) | 315-byte mock stream, 27 events/run, output verified |
| `agent.workflow.parallel8_plus1` | agent_runtime | 0.893 [0.8844, 0.9071] | 1,119.9 workflows/s (10,328.8 steps/s) | 9 tool steps (8 parallel + 1), workflow verified |
| `agent.retriever.hashing256_search_top5` | rag | 0.0439 [0.0438, 0.0443] | 22,779 queries/s | 480 chunks; top doc `doc-004`, score 0.5781 |
| `agent.retriever.build_context_900chars` | rag | 0.0503 [0.0502, 0.0504] | 19,881 contexts/s | 624 chars from 5 sources |
| `agent.ann.cosine_2048x128_top10` | ann_search | 0.0549 [0.0549, 0.0551] | 18,215 queries/s | 2,048 vectors, dim 128, M=16, ef_construction=200, ef_search=64, 32 queries; build 287.44 ms; recall@10 1.0, error 0.0 ≤ 0.05; self-check PASS |
| `agent.ann.cosine_2048x128_top10_filtered` | ann_search | 0.0582 [0.0581, 0.0592] | 17,182 queries/s | 256 matching vectors; filtered recall@10 1.0, error 0.0 ≤ 0.05; self-check PASS |
| `agent.ann.cosine_2048x128_batch32_top10` | ann_search | 1.825 [1.821, 1.832] | 17,534 queries/s (57.24 µs/query) | 32 queries/iter; recall@10 1.0, error 0.0 ≤ 0.05; self-check PASS |
| `agent.ann.persistence_save_load_128x128` | ann_persistence | 5.87 [5.67, 6.075] | 170.35 roundtrips/s | 128 vectors, dim 128, 262,587-byte file, `nyxo.ann_index.v1`, 0 mismatches; self-check PASS |
| `agent.ann.incremental_update_2048x128` | ann_mutation | 6.501 [6.163, 6.978] | 7,383.1 mutations/s | 48 mutations/iter; 2,064 live vectors before/after, 3,088 nodes, 1,024 tombstones, 0 errors; self-check PASS |
| `agent.sse.decode_openai_stream_128deltas` | sse_stream | 0.4909 [0.4903, 0.4947] | 260,720 delta events/s | 21,946 input bytes in 97-byte chunks, 128 deltas / 130 events, 786 output bytes, 44.7 MB/s, 0 mismatches; self-check PASS |
| `agent.tool_batch.mock8_sleep2ms_sequential` | agent_parallel | 22.05 [21.76, 22.31] | 362.77 calls/s | 8 calls × 2 ms sleep, 1 worker; 0 mismatches; self-check PASS |
| `agent.tool_batch.mock8_sleep2ms_workers4` | agent_parallel | 5.948 [5.705, 6.014] | 1,344.9 calls/s | 8 calls × 2 ms sleep, 4 workers; 0 mismatches; self-check PASS |

### 16.4 OpenCL GPU rows (all 12, NYXO-only)

Device: NVIDIA GeForce GT 730 on the NVIDIA CUDA OpenCL platform (driver 391.35, OpenCL 1.1 CUDA, 2 compute units, 1400 MHz, 4 GiB global memory, 48 KiB local memory). All 12 rows are NYXO-only (`reference_available = false`, no external GPU framework exists on this host) and all carry `execution_verified = true` (each was emitted only after `GpuContext::verify_execution()` passed). The 8 kernel rows additionally carry `result_verified = true` against the native CPU result; the 2 transfer rows carry `roundtrip_exact = true`; the 2 startup rows are execution-gated only. Device times are OpenCL event profiling; "host e2e" is host wall time of enqueue → event completion. All 12 rows are in Domain A; none is a win or loss.

| Benchmark | Category | Device median ms [95% CI] | Host e2e median ms | Rate / derived | Verification / notes |
|---|---|---:|---:|---|---|
| `gpu.startup.open_context_cold` | gpu_startup | 312.9 [225.3, 417.8] | same (host wall) | 3.196 opens/s | First default open: context + queue + `clBuildProgram`; build median 23.5139 ms (8.4872–42.7581); 18 kernels, 13,220 bytes source; driver shader cache not cleared |
| `gpu.startup.open_context_warm` | gpu_startup | 422.3 [400.4, 429.7] | same (host wall) | 2.368 opens/s | Subsequent default opens in-process (n=15 pooled after one warmup); build median 6.1084 ms (4.5739–21.9475); warm pooled sample slower than cold — not a controlled cache-cold comparison |
| `gpu.transfer.h2d_4MB_f32` | gpu_transfer | 1.467 [1.45, 1.714] | 1.759 | 681.84 ops/s | 4 MiB blocking H2D, `roundtrip_exact = true` |
| `gpu.transfer.d2h_4MB_f32` | gpu_transfer | 1.700 [1.698, 1.706] | 2.134 | 588.17 ops/s | 4 MiB blocking D2H, `roundtrip_exact = true` |
| `gpu.elementwise.add_1M_f32` | gpu_kernel | 1.011 [1.010, 1.012] | 3.769 | 988.94 ops/s; 1.037 GFLOP/s | max abs diff 0.0 vs CPU (tol 1e-6); 12 MiB working set |
| `gpu.elementwise.silu_1M_f32` | gpu_kernel | 0.7773 [0.7770, 0.7782] | 3.844 | 1,286.5 ops/s | max abs diff 0.0 vs CPU (tol 1e-5); 8 MiB working set |
| `gpu.gemv.1024x1024_f32` | gpu_kernel | 0.4191 [0.4171, 0.5547] | 3.161 | 2,386.3 ops/s; 4.967 GFLOP/s | max abs diff 1.5e-5 vs CPU (tol 0.005); one 64-thread group per output row |
| `gpu.gemm.512x512_f32` | gpu_kernel | 9.241 [9.233, 9.270] | 12.3052 | 108.21 ops/s; 29.05 GFLOP/s | max abs diff 0.0 vs CPU (tol 0.005); inputs/buffers uploaded/created once (not timed) |
| `gpu.reduction.sum_1M_f32` | gpu_kernel | 3.052 [2.553, 3.417] | 3.052 (same full op) | 327.64 ops/s; 0.3418 GFLOP/s | max abs diff 0.0 vs CPU (tol 0.25); two-stage in-order kernels, host wall is the full op; last-stage kernel event median 0.006304 ms |
| `gpu.softmax.256x1024_f32` | gpu_kernel | 0.3025 [0.3017, 0.5774] | 3.2979 | 3,305.7 ops/s | max abs diff 0.0 vs CPU (tol 1e-5) |
| `gpu.layernorm.256x512_f32` | gpu_kernel | 0.2372 [0.2366, 0.2387] | 3.3091 | 4,216.4 ops/s | max abs diff 1e-6 vs CPU (tol 0.001) |
| `gpu.attention.4x4x128x64_f32` | gpu_kernel | 39.99 [39.99, 39.99] | 42.6586 | 25.004 ops/s; 1.678 GFLOP/s | max abs diff 0.0 vs CPU (tol 0.002); simple fused online-softmax kernel, not FlashAttention |

### 16.5 Protocol self-checks (14/14 PASS)

`self_check_failures = []`. These self-checks verify NYXO against its own f32/reference behaviour or exact round trips; they are not external comparisons.

| Benchmark | Domain | Metric | Bound | Measured | Result |
|---|---|---|---:|---:|---|
| `model.quant.int8_per_channel.forward.b1x32` | C | max abs logit diff vs f32 engine | 0.05 | 0.009640 | PASS |
| `model.quant.int4_group32.forward.b1x32` | C | max abs logit diff vs f32 engine | 0.5 | 0.144214 | PASS |
| `gradcheck.mlp.b4x8_8_12_4_f64` | B | max abs gradcheck error | 1e-5 | 3.3948e-9 | PASS |
| `gradcheck.causal_lm.b1x5_f64_sampled` | B | max abs gradcheck error | 1e-5 | 3.1079e-10 | PASS |
| `trainer.grad_accum.b7x8_accum3_f32` | B | max abs weight diff vs manual full-batch reference | 0.0002 | 2.9802e-8 | PASS |
| `trainer.checkpoint_roundtrip.b1x8_f32` | B | max abs weight diff after save+load | 0.0 | 0.0 | PASS |
| `agent.ann.cosine_2048x128_top10` | D | recall@10 error vs exact `VectorIndex` | 0.05 | 0.0 | PASS |
| `agent.ann.cosine_2048x128_top10_filtered` | D | filtered recall@10 error | 0.05 | 0.0 | PASS |
| `agent.ann.cosine_2048x128_batch32_top10` | D | recall@10 error | 0.05 | 0.0 | PASS |
| `agent.ann.persistence_save_load_128x128` | D | persistence mismatches vs `to_json()` | 0.0 | 0 | PASS |
| `agent.ann.incremental_update_2048x128` | D | mutation-state errors | 0.0 | 0 | PASS |
| `agent.sse.decode_openai_stream_128deltas` | C | SSE decode mismatches | 0.0 | 0 | PASS |
| `agent.tool_batch.mock8_sleep2ms_sequential` | E | tool-batch mismatches | 0.0 | 0 | PASS |
| `agent.tool_batch.mock8_sleep2ms_workers4` | E | tool-batch mismatches | 0.0 | 0 | PASS |

### 16.6 GPU vs NYXO CPU (informational, same workloads)

`S_cpu_over_gpu_kernel = T_CPU / T_GPU_kernel` and `S_cpu_over_gpu_e2e = T_CPU / T_GPU_e2e`; values **below 1 mean the CPU is faster**, values above 1 mean the GPU is faster. This is NYXO GPU versus NYXO CPU on the identical workload — not an external reference win/loss. CPU time is host wall time; GPU kernel time is OpenCL event time; GPU e2e is host enqueue-to-completion.

| Workload | GPU kernel ms | NYXO CPU ms | S CPU/GPU kernel | GPU kernel faster? | GPU e2e ms | S CPU/GPU e2e | GPU e2e faster? |
|---|---:|---:|---:|---|---:|---:|---|
| GEMM 512×512 f32 | 9.24088 | 2.73205 | 0.295648 | no (CPU 3.38× faster) | 12.3052 | 0.222024 | no |
| Softmax 256×1024 f32 | 0.302512 | 2.99295 | 9.893657 | yes (GPU 9.89× faster kernel) | 3.2979 | 0.907532 | no |
| LayerNorm 256×512 f32 | 0.237168 | 0.4672 | 1.969912 | yes (GPU 1.97× faster kernel) | 3.3091 | 0.141186 | no |
| Attention 4×4×128×64 f32 | 39.99288 | 6.00835 | 0.150235 | no (CPU 6.66× faster) | 42.6586 | 0.140847 | no |

The pattern is consistent with a 2-compute-unit GT 730: only the small bandwidth-bound softmax and LayerNorm kernels beat NYXO's 8-thread AVX1 CPU at kernel level, and none beats it end-to-end once launch and transfer overhead is included.

---

## 17. Raw references and reproducibility

### 17.1 Where the evidence lives

Protocol 2.5 is reproducible from the committed harness, static protocol, raw per-run outputs and generation scripts. No benchmark result in this report is hand-entered; every table is derived from the JSON artifacts below. Paths are repository-relative and the SHA-256 values were computed from the files as committed at `5227626`.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `benchmarks/ai/benchmark_protocol.json` | 165,805 | `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e` |
| `benchmarks/ai/AI_BENCHMARK_MANIFEST.json` | 1,138,339 | `dd7ed0ac79df9bd5df6752bf0fd088a8a3cd80a1b28c3f4114237d1be002201d` |
| `benchmarks/ai/RESULTS.md` | 35,603 | `6b128c08cc7984a582c2cb1ff1416139a5626a7e8706b36435a95dcbf6ae1d31` |
| `benchmarks/ai/results/comparison.json` | 185,578 | `329c5df4b4a5358dc923266735e28dee2196d89e0ce18d3b4c46c319ac395554` |
| `benchmarks/ai/results/comparison.md` | 33,413 | `89080e0147cadc5aad31b5450e1acbf32643481feb06cf83f485c08f13b2b7a0` |
| `benchmarks/ai/results/nyxo_ai_bench.json` | 455,833 | `87113bfd50a52e82af4be925edac0b675c8184719479c99a4b8d9768c546a987` |
| `benchmarks/ai/results/python_numpy_bench.json` | 148,442 | `57e8c565e27005b7c216788bd2011b3952bfe94291781cb2d9ca9b9e33a713e5` |
| `benchmarks/ai/results/model_export/model.safetensors` | 1,183,832 | `f273bf72f544c3ab051a54c60fbd7cd3fdc964b809123c528315e90e05ca6696` |
| `release/nyxo.exe` (frozen 0.1.0 binary, untouched) | 14,569,919 | `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13` |

Raw run files (three independent runs per harness; pooled per-repetition raw timings):

| Raw file | Bytes | SHA-256 |
|---|---:|---|
| `benchmarks/ai/results/raw/run1_nyxo.json` | 133,483 | `9f8662c6facd41b91b820edb433475acc1659d453f2e6750625114244b9353c3` |
| `benchmarks/ai/results/raw/run1_python.json` | 85,698 | `24f66bb404ca77385db54cba7ad2ec170d000c29ebb1c7f409962221d8fe1ab8` |
| `benchmarks/ai/results/raw/run2_nyxo.json` | 133,156 | `25edf69d7ede8f249605cd01b234a8b7cf53d7e901894583fea8f338a0f4a88e` |
| `benchmarks/ai/results/raw/run2_python.json` | 85,714 | `609c5103e1b20aea1c3806f62b00a26968bdc3c6d72440122e39a54924fa9cfe` |
| `benchmarks/ai/results/raw/run3_nyxo.json` | 133,214 | `2f945baaa1b5359c855283b000a5aa30cae47a89692cc35a5eb0083059ece646` |
| `benchmarks/ai/results/raw/run3_python.json` | 85,660 | `eaa3bbb603f14c7c38dcfcb73c97b8d468af2b704d4fe1d1e4ed2bf101ba7e49` |

Other committed reference artifacts: `benchmarks/ai/results/model_export/config.json` (17-tensor export, generated by `nyx_ai_bench --export-model`); `benchmarks/ai/results/onnx_crosscheck/` (exported MLP cross-check: `nyxo_mlp.onnx`, 638 bytes, SHA-256 `b089266466d8a9919a1a51cf9108e6703b5a6ee51659b035c057d06db602d180`, plus `input.bin`, `expected.bin`, `meta.json` and `result.json` from ONNX Runtime 1.30.0); `benchmarks/ai/python_baseline.py`; `benchmarks/ai/onnx_graph.py` (generates the hand-encoded 1,468,511-byte CausalLM ONNX graph in memory; its SHA-256 `a6e3fcf807cd0efa36df582b4c17b98b1ae9d572374549003aea308185256fed` is recorded in `comparison.json`); `benchmarks/ai/onnx_crosscheck.py`; `benchmarks/ai/compare_results.py`; `benchmarks/ai/interop_fixtures.py`; and `benchmarks/ai/media_fixtures.py`.

### 17.2 Reproduction commands (reference host)

```powershell
# NYXO harness (release, offline)
cargo build --release --offline -p nyx_ai_bench
# binary location follows .cargo/config.toml target-dir/triple, on this host:
# E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench.exe

# Refresh exported model + ONNX cross-check artifacts
& "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" --export-model benchmarks/ai/results/model_export
& "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" --export-onnx benchmarks/ai/results/onnx_crosscheck

$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '8'
$env:OMP_NUM_THREADS = '8'
Remove-Item Env:NYXO_NUM_THREADS -ErrorAction SilentlyContinue

# Three independent runs per harness, interleaved within one window
foreach ($i in 1..3) {
  & "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" `
      --out "benchmarks/ai/results/raw/run${i}_nyxo.json"
  python benchmarks/ai/python_baseline.py `
      --out "benchmarks/ai/results/raw/run${i}_python.json"
}

# Pool raw timings, verify outputs, write comparison tables and the manifest
python benchmarks/ai/compare_results.py
```

The Rust harness also supports `--only numeric`, `--only gpu`, `--only models`, `--only train`, `--only agents`, `--only media` and `--only data` for single-section runs. Reference dependencies on this host: host Python runtime 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0, ONNX Runtime 1.30.0, pandas 3.0.5 and Pillow 12.3.0. The release binary is built with rustc/cargo 1.101.0, LLVM 23.1.8, target `x86_64-pc-windows-gnu`, `lto = "thin"`, `codegen-units = 1`.

### 17.3 Metric definitions and statistical policy

- `T_NYXO` / `T_ref`: pooled median per-iteration wall time (ms) over per-repetition raw timings from the three runs, under identical workload, inputs, dtype, warmup and reps.
- `R_t = T_NYXO / T_ref`; `S = T_ref / T_NYXO = 1 / R_t` (S > 1 means NYXO is faster).
- 95% CI of the median: distribution-free order statistics (exact binomial for n ≤ 1024).
- Two-sided Mann-Whitney U (normal approximation, tie/continuity corrected) and Welch t are computed for every matched row; `0.95 ≤ S ≤ 1.05` is flagged close. All p-values quoted in this report are Mann-Whitney.
- Outputs are checked before timing is accepted: numel, dtype, 2–4 component fingerprints with row-specific tolerances, throughput consistency (`R_throughput` = 1/R_t) and row-specific checks. `all_verified = true`, `manifest_ok = true`, `nyxo_fingerprint_drift = 0.0`, `python_fingerprint_drift = 0.0`, zero unmatched Python rows, zero missing manifest rows, `skipped_protocol_rows = []`.
- Six domains are scored separately; no combined score is produced. NYXO-only rows are never wins or losses. GPU rows are NYXO-only and reported separately from host end-to-end time.

---

## 18. Verification, tests and test inventory

### 18.1 Test run and result

The full workspace suite was run offline on 2026-12-28 after P13:

```powershell
cargo test --offline --workspace
```

Result: **432 passed, 0 failed, 0 ignored** across the workspace's unit, integration and doc-test targets. P13 added 31 deterministic tests (401 → 432); no pre-existing tests were removed or weakened. The full P13 run log was inspected for `test result:` lines: 58 result lines summing to 432 passed, with zero failures and zero ignored tests.

### 18.2 Test inventory (AI additions and host checks)

| Suite | Count | Coverage |
|---|---:|---|
| `nyx_tensor` integration | 15 CPU + 10 GPU | Dtypes, views, broadcasting, kernels, errors, OpenCL execution/verification |
| `nyx_autograd` integration | 16 | 13 analytic autograd tests + 3 public `gradcheck` API tests |
| `nyx_nn` unit + integration | 16 + 81 | Quantization, attention/inference, layers, losses, optimizers, training, tokenizer, formats, interop, P5 training matrix |
| `nyx_json` integration | 10 | 4 edge tests + 6 P13 seeded fuzz/security tests |
| `nyx_media` integration | 16 | 10 media decode/encode/audio tests + 6 P13 fuzz/security tests |
| `nyx_data` integration + doctest | 25 + 1 | 18 columnar engine tests + 7 P13 fuzz/security tests + 1 doctest |
| `nyx_agents` unit + integration | 12 + 95 | ANN, provider, SSE, WinHTTP; `provider_tools` 18, `rag` 12, `agent_workflow` 19, `p6_transport` 21, `p6_ann` 5, `p6_agents` 10, P13 `security_hardening` 10 |
| `nyx_aig` integration | 35 | 27 graph optimizer/executor tests + 8 P10 GPU-graph tests |
| `nyx_runtime` GPU graph | 1 | Language-level `Graph.compile_gpu`/`run_gpu`/reuse/error path |
| `nyx_runtime` AI cases | 10 programs | Byte-exact `.nyx` programs including `10_gpu_graph.nyx` (compile-time rejection, no device open) |
| `nyx_runtime` tooling + `nyxo_cli` integration | 5 + 10 | Manifest validation, `new`/`doctor`/`deploy`/`verify`, tamper, `--aot` explicit failure, P13 symlink/manifest edges |
| Native AI passes | 7 | 3 CSE/planning tests + 4 AOT tensor compiler tests |
| Executable examples | 10 | `examples/ai/01`–`10`; `09_aot_tensors.nyx` runs under interpreter (AOT needs a host C compiler) |
| Benchmark rows | 75 NYXO rows | 63 CPU (38 matched + 25 NYXO-only) + 12 GPU; 38 reference rows; 14 protocol self-checks |
| Independent fixtures | 101 + 35 | 101 interop fixtures under `crates/nyx_nn/tests/fixtures/p4/`; 22 expected + 11 raw dumps + 2 benchmark media fixtures |

The extension checks are separate from Cargo: `tsc -p .` (TypeScript 5.9.3) exited 0; headless `node test/extension_smoke.js` printed `extension smoke: OK` and verified 11 command registrations, 1 completion provider, 1 hover provider, 1 formatting provider, CLI-backed test/deploy+verify/doctor/profile paths and GPU-graph hovers; `vsce package` produced `editors/vscode/nyxo-language-support-0.1.0.vsix` (22,856 bytes, SHA-256 `3dde9e8c72d8c6e7fd2d282131ccd962e52df003d0e30d89f7dbadc98ffaf258`) and the packaged extension file contains the new command ids. **No live VS Code desktop window or Electron extension host was available**, so these are headless/static/package checks only.

### 18.3 Benchmark and protocol verification

- 38/38 matched rows verified; 75/75 manifest entries accounted for; `unmatched_python_rows = []`; `manifest_missing_measured_rows = []`; `manifest_missing_reference_rows = []`; `manifest_skipped_gpu_rows = []`.
- 14/14 protocol self-checks PASS, `self_check_failures = []`.
- GPU execution gate: `gpu_execution.executed = true`, 12 rows, 1 usable OpenCL GPU, CPU OpenCL device excluded (Intel platform), `skipped_protocol_rows = []`; every kernel row verified against native CPU, transfer round trips exact, OpenCL events used for device timings.
- Historical evidence preserved: frozen baseline commit `bd7879d` and `release/nyxo.exe` hash `ac77afc6…` unchanged; historical Mission-2 report and protocol-2.3 artifacts remain in place and are superseded, not rewritten, by this report and protocol 2.5.

### 18.4 Baseline and regression preservation

`nyx_bigint` semantics, object identity, stdlib behaviour and the frozen 0.1.0 canonical language benchmarks were not changed. P1–P13 changed AI crates, additive runtime bridge modules, native pass additions, tooling, docs, VS Code extension and tests; existing non-AI tests remained in place. The 0.1.0 report, ADRs 0001–0010 and historical benchmark outputs remain at the baseline commit; Ordinary Python/NYXO programs that do not import `nyx_ai` never enter AI bridge code paths. P13's fuzz/security work was locked in by 31 new tests and left protocol-2.5 measurements unchanged.

---

## 19. Limitations

The following list is exhaustive for the claims made in this report; when a feature is absent or untested it is named here rather than implied.

### 19.1 Hardware, compiler and environment

- **No CUDA:** no CUDA kernels are compiled; `cuda_available = false`; CUDA device queries, transfers, graph compilation and execution raise explicit errors and never fall back to CPU. The installed CUDA driver 9.1 reports a compute-capability 2.1 GT 730, which would not be a supported modern CUDA target in any case; no CUDA compiler/toolkit (`nvcc`) exists on this host.
- **OpenCL limits:** only OpenCL 1.1 on a 2-compute-unit GeForce GT 730; no external GPU framework reference; no GPU CSG tuning claim. The 2-compute-unit GPU is slower than the 8-thread AVX1 CPU at kernel level for GEMM and attention.
- **CPU ISA:** the i7-3770 supports AVX but not AVX2/FMA; there are no AVX2, FMA, AVX-512 or NEON kernels.
- **Native AOT:** no C compiler (`clang`, `gcc`, `cc`, `x86_64-w64-mingw32-clang`) is in PATH on this host, so `nyxo build --aot` / `nyxo deploy --aot` success paths were not exercised end-to-end. Tests accept either a verified executable or the explicit compiler-lookup failure with no partial bundle; static validation, folding and planning tests pass.
- **Platform:** only Windows 10 x86-64 was benchmarked. Non-Windows HTTPS is not implemented by the built-in TCP transport; a TLS-capable transport must be injected. No macOS/Linux performance measurements exist.
- **Host-only measurements:** all protocol-2.5 timings come from one offline host on one date (2026-12-28); no multi-machine, thermal, virtualized or CI performance variance study was performed. The `open_context_warm` pooled sample was slower than cold because the driver shader cache was not controlled.

### 19.2 Benchmarks and comparisons

- **No combined score and no external baselines for many rows:** 38 matched rows cover only the listed workloads. Domains B (9 training rows) and E (6 agent rows) have zero external reference rows; 25 CPU rows and all 12 GPU rows are NYXO-only. NYXO-only self-checks validate internal correctness, not competitiveness.
- **Missing reference ecosystems offline:** PyTorch, TensorFlow, JAX, PEFT, Hugging Face `transformers`/`tokenizers`/`safetensors`, `onnx`, FAISS, hnswlib, Polars, PyArrow, DuckDB, llama.cpp, external agent frameworks, external GPU frameworks and C compilers are unavailable. The Python tokenizer reference is a pure-Python byte-list round trip, not Hugging Face tokenizers; the resize reference is a NumPy mirror of the documented formula, not Pillow's resizer. Agent-framework comparison therefore does not exist beyond NYXO's own six rows.
- **Tiny benchmark model:** all matched model rows and quantized model rows use the same 295,552-parameter randomly initialised CausalLM (seed 7) and 32-token sequences; results demonstrate numerical agreement, overhead and small-model timing only, not language quality, long-context behaviour or large-model scaling. The ONNX graph is hand-encoded (IR 7, opset 17) because PyTorch/transformers/onnx Python packages are absent; only ONNX Runtime's CPUExecutionProvider is used; GELU differs by approximation (A&S 7.1.26 vs exact erf) within tolerance.
- **Non-equal work disclosed:** quantized matmul rows compare NYXO's fused kernel (which dequantizes inside the timed call) with OpenBLAS SGEMM on pre-dequantized f32 weights; fused attention compares a single-pass online-softmax kernel with a materialised NumPy/OpenBLAS reference that builds the S×S score matrix. These are not equal-work comparisons and the losses/wins are reported with that caveat.
- **Wins/losses accepted:** 13/38 matched rows won; 24/38 lost and 1 was close (`data.sort_200k_rows`). Domain A geomean S = 0.954, C = 0.485, D = 0.984, F = 1.023; no combined score is claimed.
- **Data workload scope:** Domain F compares only five synthetic 200,000-row flat-table operations against pandas 3.0.5; NYXO is single-threaded; results do not generalize to all DataFrame workloads.

### 19.3 Numerical, ML and model stack

- **Dtypes:** F16/BF16 are storage formats computed in f32; no hardware half/bfloat16 compute kernels. F64 arithmetic exists in autograd and some kernels, but training is F32-only.
- **Autograd:** reverse-mode only; no higher-order gradients, no forward-mode, no GPU autograd, no quantized autograd. Finite-difference `gradcheck` is a public Rust API not wrapped in `nyx_ai`; it requires scalar output and F32/F64 leaf inputs, and its evidence covers one fully checked small MLP and one deterministic 8-of-1,296 sampled CausalLM check under fixed tolerances — not exhaustive graph/size coverage.
- **Training:** `Trainer::new` rejects non-F32 models; mixed precision/AMP, loss scaling, gradient checkpointing, distributed training, streaming map-style datasets, quantized training and activation quantization are not implemented. LoRA covers attention/MLP projections (no PEFT/QLoRA tooling); legacy checkpoints without `dropout_state` resume with a fresh dropout sequence. `Embedding(padding_idx=i)` accepts the argument but does not zero row `i` at construction. Training rows are single-host self-measurements with no PyTorch/JAX baseline.
- **Inference:** CPU only; no GPU inference, paged attention, FlashAttention, beam search, speculative decoding, KV-cache quantization, continuous batching or serving; model format support is validated subsets. No real production checkpoint (HF, GGUF or ONNX) was loaded offline. `CausalLM` and `CausalLMEngine` cover the tiny model architecture and documented configuration subset only.
- **Quantization:** weight-only for linear layers (embeddings, tied LM head and norms stay f32); INT8/INT4 per-tensor affine or per-channel/group-32 symmetric; no activation quantization, no integer GEMM, no quantized training. The INT4 quantized model was slower than INT8 on this host despite smaller weights.
- **Interop is structure/numerics validation, not production compatibility:** Safetensors has no production corpus and no Python `safetensors` cross-check; GGUF supports F32/F16/BF16/Q8_0 only (v2 rejected, other quant types rejected, no llama.cpp cross-check); NYXO's own ONNX executor supports a small fixed op set and cannot load the hand-encoded CausalLM graph; HF Llama subset rejects MoE, sliding window, RoPE scaling, QK-norm, other activations, sharded checkpoints and uses no tokenizer loading from checkpoints; BPE tokenizer JSON supports only `model.vocab`/`model.merges`/`added_tokens` with ByteLevel pre-tokenizer, no normalizer/post-processor, no `byte_fallback`, no SentencePiece/tiktoken.

### 19.4 Agents, RAG, multimodal and data

- **Agents:** no hosted LLM API call was ever executed (no key available); provider behavior, retries, rate limits, SSE and tools are tested against local HTTP/TLS servers and in-memory fixtures. There is no OS/container sandbox — sandbox policies are path-canonicalisation and logical capability/network checks, so a malicious in-process tool can still act with host-process privileges. Workflows are single-process/in-memory except save/load checkpoints; no distributed orchestration, durable queue or hosted provider matrix. No external agent framework comparison exists.
- **Vector/RAG:** no external embedding service, vector database adapter, FAISS/hnswlib baseline or hosted LLM generation evaluation. `HashingEmbedder` is a deterministic hashing embedder, not a trained semantic model. Exact `VectorIndex` persistence and `AnnIndex` are Rust APIs not exposed in `nyx_ai.agents`. ANN has no SIMD/GPU path, single-threaded search, no compaction/rebuild and no concurrent mutation; recall@10 is measured only against NYXO's own exact index on synthetic clustered data with 32 queries. JSON persistence dominates at 2,048 vectors (the persistence row uses 128 vectors for this reason).
- **Multimodal:** `nyx_media` is a Rust API with no `nyx_ai` runtime binding; single-threaded, no GPU. Supported codecs are PNG (non-interlaced 8-bit and 1/2/4/8-bit greyscale/palette), BMP 24/32-bit BI_RGB, PPM/PGM maxval 255, WAV PCM/float and basic DSP (FFT/STFT/log-mel/MFCC); JPEG, WebP, GIF, 16-bit PNG, Adam7, MP3, FLAC, Opus, A-law/mu-law/ADPCM are explicitly rejected. Three of four matched media rows lose; `resize` is a win against the documented NumPy mirror only.
- **Data:** `nyx_data` is a Rust API and benchmark-harness feature only, single-threaded; flat scalar nullable columns; no Parquet/ORC/Avro/Arrow/SQL/out-of-core/streaming, no datetime/decimal/list types, no secondary index/window functions; left/inner hash join only and identical key types required.

### 19.5 Compiler, tooling and security

- **P10 GPU graph execution:** explicit f32 subset only; broadcasting, division, pow, exp/log/sqrt/neg/abs, axis reductions, reshape/transpose/permute/concat, rms_norm, embedding, clip, fused elementwise nodes, non-f32 dtypes and CUDA are rejected at compile time. No GPU autograd, training, quantized kernel or elementwise fusion on GPU; no CPU fallback. **No GPU graph benchmark row exists in protocol 2.5**, so no speed claim is made; on the reference GPU kernel-level GEMM/attention already lose to NYXO CPU.
- **Runtime exposure gaps:** `nyx_media`, `nyx_data`, `nyx_autograd::gradcheck`, `AnnIndex`, `VectorIndex` persistence and several training/serving controls are Rust APIs/benchmark-harness features not reachable from `nyx_ai` source yet. AOT rejects `Var`/autograd, `nn`, `optim`, `losses`, `formats`, `agents`, `data` and `graph`, and has no OpenCL backend (`gpu_available()` folds to false).
- **CLI/deploy:** `nyxo new`, `doctor`, `deploy`, `verify` are a narrow subset — `nyxo.json` is not the planned `nyxo.toml` package manager; there is no dependency resolution, lockfile, registry, publishing or version solving. SHA-256 checksums provide **integrity, not authenticity** (no signing/trusted keys). `--aot` is not exercisable on this host. A non-AOT bundle requires `nyxo` on PATH; single-file deploy copies only that file and does not resolve local imports; deploy deliberately refuses non-empty output (no `--force`); hidden files/dirs and several named paths are excluded.
- **VS Code:** only tsc, a headless `vscode`-stub smoke harness and VSIX packaging were run; no live VS Code desktop window, Electron extension host, marketplace publishing, signing or installation was tested. No LSP/DAP server, inlay hints or semantic tokens; `nyxo fmt` is a simple line printer with no configuration/import sorting/range formatting; `nyxo test` runs `.nyx` case pairs rather than Cargo tests; `deployBundle` has no output-path picker and `runTests` only runs the configured directory.
- **Security hardening scope:** P13 was a code-review-driven audit, not a third-party penetration test or certification. The 31 seeded xorshift fuzz-style tests are deterministic and bounded, not coverage-guided or exhaustive; no external fuzzer (cargo-fuzz/AFL/libFuzzer) was run. Remaining panics/allocation aborts on hostile input are DoS-class (safe Rust, no memory corruption claimed); there is no universal input-size budget across parsers; trailing bytes after zlib/HTTP bodies are tolerated by existing consumers; concurrency primitives and SHA-256 were outside the P13 audit beyond existing round-trip/known-vector tests. No OS sandbox exists. Hosted-LLM and live VS Code behavior remain untested.

---

## 20. Next priorities

The priorities follow directly from the gaps above and are ordered by evidence impact, not by ease:

1. **Obtain a supported GPU and external GPU baseline, then make GPU execution worth using.** On a CUDA-capable device, implement and compile a real CUDA backend (or substantially vectorised/tiled OpenCL kernels) with an external reference (e.g. ONNX Runtime/PyTorch CUDA) on the same workloads. Add GPU graph benchmarks to the protocol before claiming any graph-execution speedup; optimise the 2-CU-host losses (GEMM, attention) and end-to-end launch/transfer overhead first.
2. **Install the missing reference frameworks on a benchmark host and rerun matched domains.** Add PyTorch/JAX training baselines (MLP, CausalLM, LoRA, grad-accum, checkpoint), Hugging Face `transformers`/`llama.cpp` inference reference on a real small checkpoint, FAISS/hnswlib ANN, Polars/DuckDB/PyArrow data, Hugging Face tokenizers, and at least one external agent framework with real/hosted LLMs. Keep NYXO-only rows until such baselines exist; report losses exactly.
3. **Close the largest measured CPU gaps with targeted engineering.** Module inference (S = 0.240–0.500 vs ONNX Runtime), quantized matmul (S = 0.584/0.894/0.723), data filter/join (0.732/0.306), PNG decode/encode and log-mel (0.321/0.388/0.307), and dense GEMM/MLP/transformer-block (0.852/0.686/0.667 vs OpenBLAS) are priorities. Fix overhead in the autograd-free module path, improve GEMM/quantized kernels and data hashing/joins, and add CPU SIMD beyond AVX1 where hardware allows.
4. **Deepen the ML stack with explicit feature boundaries.** Add BF16/FP16 or mixed-precision training only with correctness tests and no silent fallback; activation quantization and integer kernels; broader model-format import (real HF/GGUF/ONNX corpus, more GGUF quant types, wider ONNX ops, additional tokenizer normalizers); expose `gradcheck`, `nyx_media`, `nyx_data`, `AnnIndex` and `VectorIndex` persistence through `nyx_ai` with executable examples and runtime tests.
5. **Finish compiler and deployment paths on a host with a C compiler.** Run `nyxo build --aot` and `nyxo deploy --aot` end-to-end with clang in CI, validate native tensor AOT executables and add GPU-aware graph compilation/benchmarking only once GPU graph support is complete. Preserve compile-time rejection and no-silent-fallback guarantees.
6. **Scale data, media and vector components.** Add multi-threaded `nyx_data` operators, streaming/out-of-core execution, Arrow/Parquet and a basic SQL layer; add more image/audio codecs and SIMD/DSP fast paths to `nyx_media`; add SIMD ANN, concurrent mutation/compaction, larger-index persistence and vector-database adapters to `nyx_agents`.
7. **Harden agents and provider coverage with live tests where credentials exist.** Exercise OpenAI-compatible streaming/retries/rate limits against a hosted provider in an opt-in test, add policy/network enforcement across custom tools, durable workflow storage and stronger isolation guidance. Keep the documented fact that path policies are not an OS sandbox.
8. **Production-grade tooling and editor integration.** Add bundle signing/trust or explicitly position integrity as the boundary; consider lockfile/package manager work; add a live VS Code/Electron extension-host test suite, output-path picker, richer formatter or formatter config, and LSP/DAP diagnostics if productivity scope expands. Publish/package only with proper signing.
9. **Expand security assurance.** Add a cargo-fuzz/OSS-Fuzz-compatible harness on nightly in CI, per-format input budgets, cross-platform sanitizer runs, audit of concurrency/crypto paths, and an independent security review. Keep the deterministic seeded regressions as fast always-on guards.
10. **Cross-platform CI and reproducible performance gates.** Run Windows/Linux/macOS test matrices, benchmark on at least two hardware classes, record full environment provenance, track protocol versions with regression thresholds per domain, and rerun the 38 matched rows whenever kernels or compilers change so wins and losses remain trustworthy.

---

## Deliverables and commit chain

| Deliverable | Location / status |
|---|---|
| This final 20-topic report | `docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md` (committed on `main` as the direct child of `5227626`) |
| Byte-identical Desktop copy | `NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md` on the Desktop; verified by identical SHA-256 at delivery |
| Superseded Mission-2 report (historical, unchanged) | [`NYXO_AI_ECOSYSTEM_REPORT.md`](NYXO_AI_ECOSYSTEM_REPORT.md) (protocol 2.3, head `2ac4f75`) |
| Component/status docs | [`README.md`](README.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`STATUS.md`](STATUS.md), [`TRAINING.md`](TRAINING.md), [`INTEROP.md`](INTEROP.md), [`AGENTS_AND_RAG.md`](AGENTS_AND_RAG.md), [`BENCHMARKS.md`](BENCHMARKS.md) |
| Authoritative benchmark evidence | [`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md), [`benchmarks/ai/AI_BENCHMARK_MANIFEST.json`](../../benchmarks/ai/AI_BENCHMARK_MANIFEST.json), [`benchmarks/ai/benchmark_protocol.json`](../../benchmarks/ai/benchmark_protocol.json), [`benchmarks/ai/results/comparison.json`](../../benchmarks/ai/results/comparison.json), `benchmarks/ai/results/raw/` |
| ADRs 0001–0024 | [`docs/adr/README.md`](../adr/README.md); P10–P13 are ADR-0021–0024 |
| Frozen 0.1.0 baseline (untouched) | commit `bd7879d`; `release/nyxo.exe` SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13` |

Commit chain on `main` (all pushed to `origin/main`; milestone head before this report is `5227626`):

| Milestone | Commit(s) | Summary |
|---|---|---|
| Frozen baseline | `bd7879d` | 0.1.0 report, ADRs, CLI docs and release binary |
| Mission-1 AI stack | `d2c36e0`, `84f863f`, `ffd7ea2`, `280646d`, `78cfadd`, `e76a526`, `7d855cb`, `f93254b` | Tensor/autograd, JSON/nn, agents/RAG, `nyx_aig`, runtime bridge, native AI passes, 8 examples, ecosystem report and VS Code AI support |
| P1 | `280937d` | Thread pool, packed AVX1 GEMM, native f32 kernels |
| P2 | `8335acc` | Manifest-backed benchmark protocol, pooled raw timings, domains, CIs, training rows |
| P3 | `c23ea8b`, `9507830` | OpenCL 1.1 GPU backend with 18 kernels/12 GPU rows; AOT tensor compiler integration |
| P4 | `f66e750`, `db2afbf`, `7b36007` | Weight-only quantization, fused attention, inference engine, HF interop; protocol 2.1 with ONNX Runtime rows |
| P5 | `e368540`, `3530f49`, `b766538` | Public `gradcheck`, accumulation fix, exact dropout resume, F32-only trainer; protocol 2.2 |
| P6 | `f56f6a3`, `f7114a6`, `2ac4f75` | WinHTTP HTTPS, SSE streaming, typed tools/budgets/parallel batches, `VectorIndex` persistence, HNSW `AnnIndex`; protocol 2.3 |
| Mission-2 report | `1c45a00` | Final 22-section ecosystem report (protocol 2.3; superseded) |
| P7 | `b79d26e` | Fast JSON, tokenizer fast path, bounded-heap vector top-k, hybrid packed-panel quantized matmul |
| P8 | `918805e` | `nyx_media` image/audio preprocessing; protocol 2.4 |
| P9 | `a09dd11` | `nyx_data` columnar engine; protocol 2.5 Domain F vs pandas |
| P10 | `b05b13e` | Explicit OpenCL `GpuCompiledGraph`/`run_graph_gpu` and `nyx_ai.graph` GPU bridge (ADR-0021) |
| P11 | `01fdb6a` | `nyxo new`/`doctor`/`deploy`/`verify`, SHA-256 bundles (ADR-0022) |
| P12 | `a46b698` | VS Code extension 11 commands, formatting provider, GPU-graph hovers, smoke harness (ADR-0023) |
| P13 | `5227626` | Security hardening and 31 deterministic fuzz-style regression tests (ADR-0024) |
| Final report | this commit | `docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md` + byte-identical Desktop copy |
