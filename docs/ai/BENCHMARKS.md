# AI benchmark methodology

The permanent suite is [`benchmarks/ai/`](../../benchmarks/ai/README.md).
Measured numbers for the reference host are in
[`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md); raw runs are
preserved in `benchmarks/ai/results/raw/`. This page documents the rules the
suite follows so results can be interpreted and reproduced honestly.

## Rules

1. **Measured on the real implementation.** The Rust harness
   (`nyx_ai_bench`, package `benchmarks/ai/harness`) links the workspace crates
   directly (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_json`,
   `nyx_aig`) in release mode (`thin` LTO, one codegen unit). It is not a
   simulation. The Python baseline uses NumPy/OpenBLAS and the standard
   library.
2. **Identical inputs and workloads.** Both harnesses use the same
   deterministic integer-only generator so f32 inputs and weights are
   bit-identical; shapes, dtypes (float32 compute), warmup steps and measured
   iteration counts match row by row.
3. **Three independent runs, median reported.** Each run is a fresh process.
   `compare_results.py` aggregates medians into
   `results/nyxo_ai_bench.json` and `results/python_numpy_bench.json` and keeps
   the raw runs. Per-benchmark drift across runs is computed and printed.
4. **Outputs are verified, not assumed.** Every row carries a fingerprint
   (`numel`, first element, float64 sum, float64 abs-sum) and extra semantic
   fields (serialized byte counts, round-trip text equality, top-1 ids/scores,
   token counts). `compare_results.py` requires iteration counts to match and
   compares fingerprints with tolerance
   `2e-4 * max(1, |a|, |b|) + 1e-5`. A timing row that fails verification makes
   the script exit non-zero. Rows are labelled PASS/FAIL in
   `results/comparison.md`.
5. **Fair comparison, clearly split.** The Python side sets
   `OPENBLAS_NUM_THREADS=8` and `OMP_NUM_THREADS=8` on an 8-logical-CPU host;
   the NYXO side uses `available_parallelism()` = 8 threads for large matmuls
   and runtime-selected AVX1 kernels. This compares NYXO's tensor engine to an
   established optimized CPU backend (OpenBLAS), not to "pure Python loops".
   For tokenization the Python side is a pure-Python UTF-8 byte round trip
   (no tokenizer library is installed); for JSON it is CPython's stdlib `json`
   (C-accelerated); for vector search it is NumPy float64 cosine/dot over
   prebuilt arrays. These asymmetries are stated in RESULTS.md and are
   unfavourable to NYXO where NYXO loses, and noted where Python does less work
   (e.g., metadata filtering).
6. **No GPU claims without a GPU run.** `cuda_available` is recorded in every
   results file. On the reference host it is `false` with the probe reason
   "CUDA backend is not compiled into this build (no CUDA runtime linked)".
   CPU rows are never labelled as GPU rows.
7. **No model-level Python baseline is invented.** PyTorch/transformers are not
   installed offline, so `model.*` rows are NYXO-only measurements of
   `nyx_nn::CausalLM` under `no_grad`. They are not compared to PyTorch numbers
   from other machines or sessions.
8. **Separate prompt processing from generation.** Model benchmarks report
   full forward at B=1/S=32 and B=4/S=32, prefill-only latency at T=8/32/64,
   a single decode step at cached context 8/32/60, a 4-token-prefill + 24-step
   KV-cache decode loop (decode time only), and greedy end-to-end generation
   with first-token latency, decode tokens/s and end-to-end tokens/s reported
   separately.
9. **Frozen 0.1.0 language benchmarks stay separate.** The canonical 18-suite
   language benchmark and its report (`benchmarks/NYXO_PERFORMANCE_REPORT.md`)
   are not modified by the AI suite. AI benchmark scripts do not feed into,
   alter, or overwrite those baselines.

## What is measured

- **Tensor kernels (f32 CPU):** matmul 512x512, batched matmul 8x128x128,
  softmax 256x1024, LayerNorm 256x512, embedding gather 8192x256 with
  128x64 indices, attention core B=4/H=4/S=128/D=64, MLP 128x512->2048->512
  with ReLU, full pre-norm transformer block B=2/S=128/D=256/H=4/FF=1024,
  byte-level tokenizer encode+decode over 240,000 bytes.
- **Model inference:** `CausalLM` with 295,552 parameters (2 layers, hidden
  128, FF 256, 4 query heads, 2 KV heads, head dim 32, vocab 512, max seq 64,
  RoPE, RMSNorm, GELU, tied embeddings, f32, seed 7). Forward B=1x32 and
  B=4x32, prefill T=8/32/64, decode step at context 8/32/60, 24-step KV-cache
  decode, greedy generation of 24 tokens from the 19-byte prompt
  `the quick brown fox`.
- **Agent/RAG workloads (in-process, no network):** JSON stringify+parse of 512
  nested objects (71,967 bytes), tool dispatch sequential and 8-thread
  concurrent with prebuilt arguments, streaming through `MockProvider`
  (315-byte mock text, 27 events), 9-step workflow with 8 parallel + 1
  sequential tool steps, `VectorIndex` cosine top-10 over 2048x128 with and
  without a metadata filter, `Retriever` search over 480 chunks and
  `build_context` with a 900-char budget.

## What is not measured

- GPU kernels (unavailable/uncompiled).
- PyTorch/transformers or other framework model latency.
- Process RSS / peak memory (only KV-cache bytes reported by the library and
  parameter counts are recorded); no allocator profiling.
- Long-context (>64 tokens) or large-vocabulary models.
- Mixed precision, quantised inference, sparse kernels, training throughput
  (training convergence is tested in unit tests/examples, not benchmarked as a
  permanent row), or multi-process contention.
- Cold-start/process-level latency of the `nyxo` CLI (the harness measures
  library-level operations).

## Reading the results

`NumPy/NYXO time` in `comparison.md` is `python_median_ms / nyxo_median_ms`;
values below 1.0 mean NumPy/OpenBLAS is faster. On the reference host NYXO wins
0 of 12 matched rows: the tensor-engine geomean is 0.136 and the
tokenizer/JSON/vector geomean is 0.076. The closest rows are LayerNorm (0.404)
and filtered vector search (0.456; Python filters outside the timed region and
does not clone metadata). These losses are reported as losses. They reflect
that `nyx_tensor` is dependency-free with AVX1-only runtime kernels and
per-element f64 conversion in several paths, while NumPy uses OpenBLAS
Haswell-tuned multithreaded assembly routines.

## Reproducing

See [`benchmarks/ai/README.md`](../../benchmarks/ai/README.md) for exact
PowerShell commands (release build, 3 runs per harness, `compare_results.py`).
The harness accepts `--only numeric|models|agents` and `--out <path>`.
`python_baseline.py` requires NumPy; no other Python package is needed.
