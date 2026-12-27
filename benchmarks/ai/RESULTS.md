# NYXO AI Benchmark Results

Measured on 2026-12-27 from commit `7d855cb` plus the benchmark harness in this
directory. Three independent runs per harness were recorded and the median is
reported. Raw runs are in `results/raw/`, merged medians in
`results/nyxo_ai_bench.json` and `results/python_numpy_bench.json`, and the
verification/comparison output in `results/comparison.md` and
`results/comparison.json`.

## Environment

| Item | Value |
|---|---|
| Host OS / arch | Windows, x86_64 |
| Logical CPUs | 8 |
| CPU features detected by `nyx_tensor::cpu::detect_cpu` | SSE2, SSE4.1, SSE4.2, AVX; no AVX2, no FMA (backend `avx1-runtime`) |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench` (thin LTO, 1 codegen unit) |
| CUDA | `cuda_available=false`: "CUDA backend is not compiled into this build (no CUDA runtime linked)" |
| Python baseline | Python 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0 (OpenBLAS `DYNAMIC_ARCH Haswell MAX_THREADS=24`) |
| Python thread settings | `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` |
| NYXO thread settings | `nyx_tensor` uses `available_parallelism()` = 8 threads for large matmuls |

GPU benchmarks were not run: the CUDA backend is not compiled in this build and
no CUDA toolkit/NVCC is installed on this host. All numbers below are CPU
numbers and are never labelled as GPU results.

## Matched NYXO vs Python/NumPy comparisons

`NumPy/NYXO time` is `python_median_ms / nyxo_median_ms`. Values below 1.0
mean NumPy/OpenBLAS is faster; values above 1.0 would mean NYXO is faster.
Inputs, weights, float32 precision, shapes, warmup and iteration counts are
identical on both sides (see `harness/src/common.rs` and `python_baseline.py`).

| Benchmark | Shape | NYXO ms | NumPy ms | NumPy/NYXO time | Verification |
|---|---|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 512x512 @ 512x512 | 10.1384 | 2.1252 | 0.210 | PASS |
| `tensor.bmm.8x128x128_f32` | batch=8, 128x128 @ 128x128 | 15.0056 | 0.7578 | 0.050 | PASS |
| `tensor.softmax.256x1024_f32` | 256 rows x 1024 cols, axis=-1 | 14.2285 | 2.8784 | 0.202 | PASS |
| `tensor.layernorm.256x512_f32` | 256 rows x 512 cols, normalized_shape=[512] | 2.6484 | 1.0704 | 0.404 | PASS |
| `tensor.embedding.8192x256_idx128x64_f32` | table 8192x256, indices 128x64 | 30.5549 | 2.3580 | 0.077 | PASS |
| `tensor.attention.4x4x128x64_f32` | B=4, H=4, S=128, D=64 | 50.6139 | 5.7040 | 0.113 | PASS |
| `tensor.mlp.128x512_2048_relu_f32` | batch=128, 512->2048->512 | 49.0920 | 5.5580 | 0.113 | PASS |
| `tensor.transformer_block.2x128x256_f32` | B=2, S=128, D=256, H=4, Dh=64, FF=1024 | 69.2110 | 9.4589 | 0.137 | PASS |
| `tokenizer.byte_level_encode_decode_240k` | 240,000 bytes -> 240,000 tokens -> text | 366.3589 | 2.9161 | 0.008 | PASS |
| `agent.json.stringify_parse_512records` | 512 objects, 71,967 serialized bytes | 48.3595 | 2.7070 | 0.056 | PASS |
| `agent.vector_index.cosine_2048x128_top10` | 2048 vectors, dim 128, k=10, cosine, no filter | 1.2694 | 0.2049 | 0.161 | PASS |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 2048 vectors, dim 128, k=10, filter group=3 | 0.1945 | 0.0886 | 0.456 | PASS |

Summary:

- Tensor kernel rows: NYXO faster on **0/8**; geomean NumPy/NYXO time ratio
  **0.136** (NumPy/OpenBLAS is faster overall, by about 7.3x geometric mean).
- Tokenizer/JSON/vector rows: NYXO faster on **0/4**; geomean ratio **0.076**.
- All 12 matched rows pass output verification; NYXO and Python fingerprints
  (numel, first element, float64 sum, float64 abs-sum) agree within
  `2e-4 * max(1, |a|, |b|) + 1e-5`. Largest observed differences: softmax sum
  1.25e-6, layernorm abs-sum 3.69e-3 (of ~1,203), attention sum 6.88e-6, MLP
  sum 2.69e-3 (of ~662), transformer-block sum 7.09e-4 / abs-sum 8.04e-2.
- Fingerprints are deterministic across all three runs (0.0 absolute drift).
- Vector search top-1 matches: `doc-00001` (unfiltered), `doc-00011` (filtered).

### NYXO kernel rates (medians)

| Benchmark | Per-iteration | Derived rate |
|---|---:|---:|
| matmul 512x512 f32 | 10.1384 ms | 26.48 GFLOP/s |
| batched matmul 8x128x128 f32 | 15.0056 ms | 2.24 GFLOP/s |
| softmax 256x1024 f32 | 14.2285 ms | 70.28 ops/s |
| LayerNorm 256x512 f32 | 2.6484 ms | 377.59 ops/s |
| embedding gather 8192x256, idx 128x64 | 30.5549 ms | 32.73 ops/s |
| attention core B=4/H=4/S=128/D=64 | 50.6139 ms | 1.33 GFLOP/s |
| MLP 128x512->2048->512, ReLU | 49.0920 ms | 10.94 GFLOP/s |
| transformer block B=2/S=128/D=256/H=4/FF=1024 | 69.2110 ms | 6.30 GFLOP/s (436.2 MFLOP/iter) |
| byte-level encode+decode, 240,000 bytes | 366.3589 ms | 0.655 MB/s round trip, 655,095 tokens/s |
| JSON stringify+parse, 512 records / 71,967 bytes | 48.3595 ms | 1.49 MB/s round trip (20.7 round trips/s) |

These are losses against NumPy/OpenBLAS and CPython `json` and are reported as
such. `nyx_tensor` is dependency-free and currently uses a runtime-dispatched
AVX1 f32 kernel with scalar fallbacks, f64 scratch for softmax/normalization,
and per-element f64 conversions in some kernels; NumPy uses OpenBLAS
Haswell-tuned multithreaded kernels. The closest CPU kernel is LayerNorm (0.404).

## Model-level inference (NYXO-only)

`nyx_nn::CausalLM`: 295,552 parameters, 2 layers, hidden 128, intermediate 256,
4 query heads, 2 KV heads (GQA), head dim 32, vocab 512, max_seq_len 64, RoPE,
RMSNorm, GELU, tied embeddings, float32. Randomly initialized with seed 7; this
is a timing/verification benchmark, not a quality benchmark. Inference runs
under `nyx_autograd::with_no_grad`. No Python deep-learning framework
(PyTorch/transformers) is installed in the offline environment, so these rows
are not compared against Python.

| Benchmark | Shape | Median | Key metrics |
|---|---|---:|---|
| `model.forward.b1x32_f32` | B=1, S=32, vocab 512 | 20.20 ms | 1,584.2 tokens/s, 49.5 forwards/s, logits [1,32,512] |
| `model.forward.b4x32_f32` | B=4, S=32, vocab 512 | 61.96 ms | 2,065.8 tokens/s, 16.1 forwards/s, logits [4,32,512] |
| `model.prefill.t8_f32` | prompt T=8 | 9.28 ms | 862.0 tokens/s prefill |
| `model.prefill.t32_f32` | prompt T=32 | 19.22 ms | 1,665.2 tokens/s prefill |
| `model.prefill.t64_f32` | prompt T=64 | 33.56 ms | 1,906.8 tokens/s prefill |
| `model.decode_step.ctx8_f32` | context 8 + 1 decode step | 6.87 ms | 145.6 steps/s; KV cache 9,216 bytes |
| `model.decode_step.ctx32_f32` | context 32 + 1 decode step | 7.54 ms | 132.6 steps/s; KV cache 33,792 bytes |
| `model.decode_step.ctx60_f32` | context 60 + 1 decode step | 8.26 ms | 121.1 steps/s; KV cache 62,464 bytes |
| `model.kv_cache_decode.24steps_f32` | 4-token prefill + 24 single-token steps | 172.53 ms (decode) | 7.19 ms/token, 139.1 tokens/s; prefill avg 7.98 ms; final KV cache 28,672 bytes |
| `model.generate.greedy_24tok_f32` | prompt "the quick brown fox" (19 bytes), max_new_tokens=24 | 185.73 ms end-to-end | first-token latency 14.07 ms; decode 134.1 tokens/s; end-to-end 129.2 tokens/s; KV cache peak 43,008 bytes; generated 24 tokens (`finish_reason=length`) |

Observations:

- Prompt processing and generation are measured separately: prefill scaling is
  super-linear in T (9.28 ms at T=8, 19.22 ms at T=32, 33.56 ms at T=64),
  while per-token decode grows modestly with cached context (6.87 ms at ctx 8
  to 8.26 ms at ctx 60) because attention over the KV cache is recomputed each
  step without a fused attention kernel.
- Batch 4x32 reaches 2,066 tokens/s versus 1,584 tokens/s at 1x32 (about 1.30x
  throughput for 4x tokens), showing limited batch parallelism in the current
  eager kernel path.
- The greedy 24-token generation repeats token id 245 for every step because
  the model is randomly initialized; the logits/ids are deterministic and
  verified across runs, but the text is not meaningful language.
- Memory shown is the KV-cache byte count reported by the library plus the
  static parameter count; process RSS is not measured by this harness.

## Agent and RAG workloads (NYXO-only, in-process, no network)

| Benchmark | Median | Derived metrics |
|---|---:|---|
| `agent.json.stringify_parse_512records` | 48.36 ms | 1.49 MB/s round trip, 20.7 round trips/s |
| `agent.tool_dispatch.add_sequential` | 2.538 us/call | 393,980 calls/s (registry lookup, policy validation, closure call, audit) |
| `agent.tool_dispatch.add_concurrent_8threads` | 5.30 ms per 8,000-call batch | 1,508,267 calls/s wall (0.663 us/call), 8 scoped threads sharing one `Arc<ToolRegistry>` |
| `agent.streaming.mock_text_315bytes` | 14.9 us/run | 67,058 runs/s; 27 stream events per run (1.81M events/s) via `MockProvider`, no network |
| `agent.workflow.parallel8_plus1` | 0.5795 ms | 1,725.6 workflows/s; 8 parallel + 1 sequential tool steps (15.5k tool steps/s) |
| `agent.vector_index.cosine_2048x128_top10` | 1.269 ms | 787.8 queries/s (1,269 us/query), top `doc-00001`, score 1.0 |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.1945 ms | 5,141.2 queries/s (194.5 us/query), filter `group=3`, top `doc-00011` |
| `agent.retriever.hashing256_search_top5` | 0.277 ms | 3,610.0 queries/s; 96 docs -> 480 chunks; HashingEmbedder dim 256 + cosine search |
| `agent.retriever.build_context_900chars` | 0.295 ms | 3,388.8 contexts/s; 624-char context with sources, budget 900 |

Notes on agent measurements:

- The concurrent tool-dispatch row clears the registry audit log before each
  timed batch (outside the timed region) to keep audit size comparable to the
  sequential row; 8,000 calls per iteration across 8 threads.
- Streaming and workflow rows use in-process `MockProvider` and closure-backed
  tools; they measure agent/workflow orchestration overhead, not provider HTTP
  latency or real filesystem/network I/O.
- Python vector rows compute float64 dot/norm cosine over prebuilt NumPy arrays
  and return top-10 indices without metadata cloning or filtering by JSON
  metadata (filter row pre-masks rows outside the timed region). The NYXO
  vector index stores f32 vectors, scores in f64, clones JSON metadata per hit,
  and evaluates the JSON metadata filter per entry. The Python numbers are
  therefore a best-case lower bound for the filtered row.

## Verification summary

- `python benchmarks/ai/compare_results.py` exits 0: all 12 matched rows pass
  iteration-count, fingerprint, byte-count, round-trip, and top-1-id checks.
- `results/nyxo_ai_bench.json` contains 28 NYXO rows (9 numeric/tokenizer,
  10 model-inference, 9 agent/RAG/vector).
- Every NYXO numeric/model fingerprint is identical across the three runs
  (worst drift 0.0).

## Honest interpretation and known gaps

- NYXO's dependency-free tensor engine wins none of the 12 matched comparisons
  against NumPy/OpenBLAS, CPython `json`, or a pure-Python byte round trip. The
  losses are largest for tokenization (0.008), JSON (0.056), batched matmul
  (0.050), and embedding gather (0.077), and smallest for LayerNorm (0.404)
  and filtered vector search (0.456).
- There is no GPU execution to report: the CUDA backend is not compiled or
  tested here.
- There is no Python CausalLM baseline because no PyTorch/transformers package
  is available offline; model-level results are single-host NYXO measurements
  and should not be compared with GPU or PyTorch numbers from other setups.
- Iteration counts are deliberately small for the largest kernels (2 warmup +
  5-8 measured iterations) to keep the full suite runnable in about 20 seconds;
  three-run medians reduce scheduling noise but this is still a short
  microbenchmark, not a substitute for long-running production profiling.
- Process peak RSS, multi-process contention, sparse/quantized kernels, and
  larger context lengths (>64 tokens) are not measured by this harness.
