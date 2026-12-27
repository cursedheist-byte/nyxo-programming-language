# NYXO AI Benchmark Results (Mission 2)

Measured on 2026-12-27 for Mission 2 on top of commit `280937d`
(`perf(tensor): persistent thread pool, packed AVX1 GEMM and native f32 kernels`)
with the benchmark protocol/harness changes in this commit.

Three independent runs per harness were recorded in interleaved order
(NYXO, Python, NYXO, Python, NYXO, Python). Every measured iteration was timed
individually; the raw per-rep timings of all runs are pooled (n = 90 samples
for most rows). Raw runs are in `results/raw/run{1..3}_{nyxo,python}.json`,
pooled data in `results/nyxo_ai_bench.json` and
`results/python_numpy_bench.json`, verification/comparison output in
`results/comparison.md` and `results/comparison.json`, and the full protocol +
measured manifest in `AI_BENCHMARK_MANIFEST.json` (32 benchmark IDs).

## Environment

| Item | Value |
|---|---|
| Host OS / arch | Windows, x86_64 |
| Logical CPUs | 8 |
| CPU features detected by `nyx_tensor::cpu::detect_cpu` | SSE2, SSE4.1, SSE4.2, AVX; **no AVX2, no FMA** (runtime backend `avx1-runtime`) |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench` (thin LTO, 1 codegen unit), rustc 1.101.0 (4fe83d837 2026-12-22), cargo 1.101.0 |
| NYXO thread settings | `NYXO_NUM_THREADS` unset; `nyx_tensor::cpu::configured_threads()` = 8 |
| Python baseline | Python 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0 (`DYNAMIC_ARCH Haswell MAX_THREADS=24`) |
| Python thread settings | `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` |
| CUDA | `cuda_available=false`: "CUDA backend is not compiled into this build (no CUDA runtime linked)" |

GPU benchmarks were not run: no GPU backend is compiled, no CUDA toolkit is on
PATH, and the host GPU (NVIDIA GeForce GT 730, legacy Kepler) has not been
validated for compute. All numbers below are CPU numbers and are never labelled
GPU results.

Host load note: this benchmark window ran on a shared desktop with concurrent
background processes (Unity). Absolute times are therefore slower than quiet-host
development probes (for example matmul 512x512 was ~2.3 ms in a quiet window and
3.66 ms pooled here; NumPy moved from ~2.1 ms to 4.37 ms in the same window).
Both harnesses were run interleaved across the same window, every row carries a
distribution-free 95% CI computed from 90 pooled raw samples, and statistical
tests are reported so the reader can judge differences rather than relying on a
single number.

## Metric definitions (unambiguous)

- `T_NYXO`, `T_ref`: pooled median per-iteration wall time in milliseconds.
- `R_t = T_NYXO / T_ref`: time ratio. `R_t < 1` means NYXO is faster, `R_t > 1` slower.
- `S = T_ref / T_NYXO = 1 / R_t`: speedup of NYXO over the reference. `S > 1` NYXO faster.
- `R_throughput = P_NYXO / P_ref`: throughput ratio. `> 1` NYXO has higher throughput; it equals `1 / R_t` because both sides use reciprocal-time rates in the same unit.

Earlier Mission 1 tables used `NumPy/NYXO time` for `S`; this report always names
the ratio explicitly.

## Verification

- Both harnesses use identical deterministic inputs, float32 inputs/outputs,
  shapes, warmup and iteration counts (>= 30 reps per run on every matched row:
  30 for tensor/tokenizer, 60 for JSON, 400 for vector search).
- Tensor outputs are summarized as `(numel, first, sum, abs_sum)` with sums in
  float64 and must agree within `2e-4 * max(1, |a|, |b|) + 1e-5`.
  Observed largest differences: softmax sum 2.27e-5, layernorm abs-sum 5.21e-3
  (of ~1,203), attention abs-sum 1.83e-4, MLP sum 2.39e-3 (of ~662),
  transformer block sum 2.48e-3 / abs-sum 4.13e-2 (of ~808).
  All 12 matched rows PASS.
- Fingerprints are deterministic across all three runs (0.0 absolute drift on
  every fingerprinted row and both harnesses).
- Tokenizer round trip and 240,000-byte length verified on both sides; JSON
  serialized length 71,967 bytes and round-trip equality verified on both sides;
  vector top-1 ids match (`doc-00001` unfiltered, `doc-00011` filtered) with
  scores within 1e-5.
- Throughput consistency (`R_throughput == 1/R_t` within 1e-3) is checked as a
  PASS condition for every matched row.

## Per-domain summary (no combined score)

| Domain | Matched rows | NYXO wins | NYXO losses | Geomean S (matched) | Geomean R_t | NYXO-only rows (no ratio) |
|---|---:|---:|---:|---:|---:|---:|
| A numerical computing | 8 | 4 | 4 | 1.178 | 0.849 | 0 |
| B ML training | 0 | 0 | 0 | n/a | n/a | 4 |
| C model inference | 0 | 0 | 0 | n/a | n/a | 10 |
| D AI data infrastructure | 4 | 0 | 4 | 0.081 | 12.295 | 2 |
| E agents | 0 | 0 | 0 | n/a | n/a | 4 |

Domains are scored separately and never combined into one score. Wins/losses
count only rows with a reference implementation on this host; NYXO-only rows are
never reported as wins. Geomeans are computed inside one domain only.

## Domain A - matched NYXO vs NumPy/OpenBLAS

| Benchmark | NYXO ms [95% CI] | NumPy ms [95% CI] | R_t | S | R_throughput | p (Mann-Whitney) | p (Welch) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 3.662 [2.593, 4.477] | 4.371 [4.243, 4.955] | 0.838 | 1.194 | 1.194 | 0.0062 | 0.0005 | NYXO faster (significant) |
| `tensor.bmm.8x128x128_f32` | 0.4698 [0.4457, 0.4824] | 1.389 [1.353, 1.430] | 0.338 | 2.956 | 2.956 | <0.0001 | <0.0001 | NYXO faster (significant) |
| `tensor.softmax.256x1024_f32` | 4.170 [3.850, 4.362] | 3.953 [3.863, 4.135] | 1.055 | 0.948 | 0.948 | 0.9749 | 0.0763 | statistically indistinguishable |
| `tensor.layernorm.256x512_f32` | 0.6444 [0.5850, 0.7377] | 1.051 [1.027, 1.268] | 0.613 | 1.631 | 1.631 | <0.0001 | <0.0001 | NYXO faster (significant) |
| `tensor.embedding.8192x256_idx128x64_f32` | 3.216 [3.078, 3.385] | 2.700 [2.663, 2.787] | 1.191 | 0.840 | 0.840 | 0.0001 | 0.0340 | NumPy faster (significant) |
| `tensor.attention.4x4x128x64_f32` | 7.028 [6.817, 7.770] | 6.311 [6.176, 6.471] | 1.114 | 0.898 | 0.898 | 0.0055 | 0.0003 | NumPy faster (significant) |
| `tensor.mlp.128x512_2048_relu_f32` | 13.38 [11.99, 14.38] | 16.19 [11.97, 21.33] | 0.826 | 1.210 | 1.210 | 0.0012 | <0.0001 | NYXO faster (significant) |
| `tensor.transformer_block.2x128x256_f32` | 17.77 [16.39, 19.08] | 13.25 [12.47, 14.12] | 1.341 | 0.746 | 0.746 | <0.0001 | <0.0001 | NumPy faster (significant) |

- **Wins (4/8)**: matmul 512x512, batched matmul 8x128x128, LayerNorm 256x512,
  MLP 128x512->2048->512.
- **Losses (4/8)**: softmax 256x1024 (close: S = 0.948, Mann-Whitney p = 0.975,
  Welch p = 0.076 -> statistically indistinguishable), embedding gather,
  attention core, pre-norm transformer block.
- Geometric mean within domain A: `S = 1.178`, `R_t = 0.849` (median-based,
  pooled samples). This is a domain-level summary of the 8 matched rows, not a
  combined score with other domains.
- Derived NYXO kernel rates (median): matmul 59.2 GFLOP/s, batched matmul
  68.2 GFLOP/s, attention core 9.46 GFLOP/s, MLP 38.3 GFLOP/s, transformer block
  22.8 GFLOP/s, softmax 239.8 ops/s, LayerNorm 1,551.7 ops/s, embedding
  311.0 ops/s.
- Quiet-host development probes with the same kernels (not part of the pooled
  table, shown only to disclose host sensitivity): matmul ~2.25 ms, bmm
  ~0.30-0.45 ms, softmax ~2.1-2.6 ms, LayerNorm ~0.33-0.40 ms, embedding
  ~2.5-2.9 ms, attention ~4.9-6.0 ms, MLP ~7.9-9.0 ms, transformer block
  ~12.3-14.7 ms. The pooled table above is the authoritative interleaved
  NYXO-vs-NumPy result for this report.

## Domain D - matched NYXO vs Python reference

| Benchmark | NYXO ms [95% CI] | Ref ms [95% CI] | R_t | S | R_throughput | p (Mann-Whitney) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | 383.27 [374.49, 393.08] | 3.900 [3.795, 4.057] | 98.280 | 0.010 | 0.010 | <0.0001 | Python reference faster |
| `agent.json.stringify_parse_512records` | 50.24 [49.70, 51.14] | 2.881 [2.826, 2.979] | 17.438 | 0.057 | 0.057 | <0.0001 | CPython json faster |
| `agent.vector_index.cosine_2048x128_top10` | 1.360 [1.345, 1.391] | 0.2369 [0.2340, 0.2381] | 5.744 | 0.174 | 0.174 | <0.0001 | NumPy faster (lower bound) |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.2154 [0.2152, 0.2158] | 0.0928 [0.0927, 0.0929] | 2.321 | 0.431 | 0.431 | <0.0001 | NumPy faster (lower bound) |

- **Losses (4/4)**: NYXO is slower than the Python reference on all four
  matched domain D rows. Geometric mean within domain D: `S = 0.081`.
- The Python tokenizer row is a pure-Python UTF-8 byte-list round trip (no
  HuggingFace tokenizers/SentencePiece installed offline); the NYXO tokenizer
  is 98x slower and is reported as a loss.
- The Python JSON row uses CPython's C-accelerated stdlib `json`; NYXO's
  dependency-free `nyx_json` is 17.4x slower.
- Python vector rows use prebuilt float64 matrices and no JSON metadata;
  NYXO rows clone metadata per hit. Even so, NYXO is 2.3x-5.7x slower; the
  Python numbers are a lower bound for a metadata-aware implementation.

## Domains B, C, E and NYXO-only rows (no reference on this host)

PyTorch, TensorFlow, ONNX Runtime Python model runtimes, FAISS, hnswlib and
llama.cpp are not installed in this offline environment, so these rows are
single-host NYXO measurements and are **not** compared or counted as wins.

| Benchmark | Domain | NYXO ms [95% CI] | Key metrics |
|---|---|---:|---|
| `model.forward.b1x32_f32` | C | 6.294 [6.081, 6.725] | 5,084 tokens/s, 295,552 params |
| `model.forward.b4x32_f32` | C | 17.22 [15.56, 18.49] | 7,432 tokens/s |
| `model.prefill.t8_f32` | C | 2.933 [2.614, 3.109] | 2,728 tokens/s prefill |
| `model.prefill.t32_f32` | C | 5.747 [5.387, 6.205] | 5,568 tokens/s prefill |
| `model.prefill.t64_f32` | C | 8.747 [8.484, 9.207] | 7,317 tokens/s prefill |
| `model.decode_step.ctx8_f32` | C | 1.582 [1.481, 1.629] | 632 steps/s |
| `model.decode_step.ctx32_f32` | C | 1.935 [1.867, 2.178] | 517 steps/s |
| `model.decode_step.ctx60_f32` | C | 2.278 [2.219, 2.340] | 439 steps/s |
| `model.kv_cache_decode.24steps_f32` | C | 42.60 [37.93, 50.67] | 563 tokens/s decode, 1.604 ms/token, prefill avg 2.225 ms |
| `model.generate.greedy_24tok_f32` | C | 45.85 [43.69, 49.76] | 505 tokens/s e2e, TTFT avg 4.313 ms, decode 540 tokens/s, KV peak 43,008 B |
| `mlp.train_step.b128_512_512_10_adamw_f32` | B | 23.01 [22.06, 24.06] | 43.46 steps/s, loss 1.9748 -> 1.6067 |
| `mlp.forward_backward.b128_512_512_10_f32` | B | 11.77 [10.82, 13.17] | 84.96 steps/s, loss 2.3025 |
| `mlp.optimizer_step.adamw_512x512_f32` | B | 10.73 [10.33, 11.17] | 93.19 steps/s, 267,786 params |
| `causal_lm.train_step.b1x32_f32` | B | 32.13 [30.96, 34.23] | 31.13 steps/s, loss 5.5353 -> 1.0280 |
| `agent.tool_dispatch.add_sequential` | E | 0.0033 [0.0032, 0.0033] | 303,030 calls/s (3.3 us/call) |
| `agent.tool_dispatch.add_concurrent_8threads` | E | 8.404 [7.853, 9.003] | 951,905 calls/s (8,000 calls/rep) |
| `agent.streaming.mock_text_315bytes` | E | 0.0283 [0.0281, 0.0284] | 35,336 runs/s, 27 events/run |
| `agent.workflow.parallel8_plus1` | E | 0.8176 [0.8095, 0.8327] | 1,223 workflows/s (9 tool steps) |
| `agent.retriever.hashing256_search_top5` | D | 0.2830 [0.2807, 0.2858] | 3,534 queries/s, top_doc `doc-004` |
| `agent.retriever.build_context_900chars` | D | 0.3004 [0.2957, 0.3011] | 3,328 contexts/s, 624 chars |

Model configuration: `CausalLM`, 295,552 parameters, 2 layers, D=128, FF=256,
4 query heads / 2 KV heads, head dim 32, vocab 512, max_seq_len 64, RoPE,
RMSNorm, GELU, tied embeddings, f32, seed 7. Training rows use `nyx_autograd`
reverse-mode autograd and `nyx_nn::optim::AdamW`. Agent rows measure in-process
orchestration overhead (`MockProvider`) and exclude provider network latency.
All rows carry pooled raw timings, statistics and process memory in
`AI_BENCHMARK_MANIFEST.json`.

## Files

- `AI_BENCHMARK_MANIFEST.json` - 32 protocol entries merged with measured raw
  timings, statistics, checksums, memory, threads, compiler config and domain.
- `benchmark_protocol.json` - static protocol (IDs, domains, workloads, dims,
  dtype, precision, batch, algorithms, expected outputs, tolerances).
- `results/comparison.md`, `results/comparison.json` - generated comparison.
- `results/nyxo_ai_bench.json`, `results/python_numpy_bench.json` - pooled rows.
- `results/raw/run{1..3}_{nyxo,python}.json` - unmodified per-run records.

## Honest limitations

- No GPU execution and no GPU claims; CUDA is not compiled and the host GPU has
  no validated compute toolchain in this environment.
- No PyTorch/TensorFlow/FAISS/hnswlib/HF tokenizers/llama.cpp comparisons; rows
  without a reference are NYXO-only.
- Absolute timings are affected by concurrent desktop load; CIs and interleaved
  collection are reported instead of quiet-host best cases.
- Cold start, compilation time and loading time are not part of these warm
  per-iteration rows; GPU/CPU separation, domain separation and the no-combined-
  score policy are recorded in the manifest policies.
- The transformer block and attention losses, embedding gather loss, tokenizer
  and JSON losses, and vector search losses are real measured losses and must
  not be hidden behind the domain-A geomean.
