# benchmarks/ai

Permanent AI benchmark suite for NYXO's native AI stack (Mission 2, protocol
2.3: 66 protocol rows = 54 CPU/NYXO rows [29 matched + 25 NYXO-only] + 12 real
OpenCL GPU rows NYXO-only).

## Layout

- `harness/` - Rust benchmark binary (`nyx_ai_bench`) that links the workspace
  crates (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_json`,
  `nyx_aig`) directly. It has no external dependencies and never downloads
  data; inputs are generated deterministically. Every measured iteration is
  timed individually and emitted as `raw_timings_ms` together with a
  `statistics` block (median, mean, std, min, max, distribution-free 95% CI of
  the median) and Windows process memory. It also exports the deterministic
  benchmark checkpoint and the ONNX cross-check fixture:
  `--export-model <dir>`, `--export-onnx <dir>`.
- `python_baseline.py` - Python/NumPy (OpenBLAS) + ONNX Runtime baseline
  reproducing the same deterministic inputs, weights, float32 precision, shapes,
  warmup and per-rep counts for CPU kernels, quantized matmul, fused attention,
  the transformer block, byte-level tokenization, stdlib `json` and
  brute-force vector search, plus the ONNX Runtime model reference (forward,
  prefill, decode/KV-cache, greedy generation). `--only numeric,quant,
  attention,tokenizer,json,vector,models` selects sections.
- `onnx_graph.py` - hand-written protobuf encoder + independent Safetensors
  reader building a CausalLM ONNX graph (IR 7, opset 17: dynamic `[B,S]`
  `input_ids`, scalar `past_len`, per-layer `past_k_i`/`past_v_i` ->
  `logits`, `present_k_i`/`present_v_i`) from `results/model_export/`, and the
  `OnnxCausalLM` wrapper that executes it with ONNX Runtime 1.30.0
  (`CPUExecutionProvider`). Used for all `model.*` and `model.engine.*`
  matched rows; never used by NYXO itself.
- `benchmark_protocol.json` - static per-benchmark protocol (version 2.3, 66
  rows): ID, domain, workload, framework, backend, dims, dtype, precision,
  batch, algorithm, thread policy, warmup, reps, expected output, per-row
  tolerance/self_check and memory estimate.
- `compare_results.py` - merges three independent runs per harness by pooling
  all raw per-rep timings (`n = 3 x reps` per row: 90 typical, 1,200 for the
  400-rep ANN search rows, 360 for 120-rep rows), verifies numerical equivalence
  from the protocol row (fingerprint tolerance, generated token ids +
  `finish_reason`, top-1 ids, byte counts, throughput consistency, NYXO-only
  `self_check` bounds + `self_verified`), computes `R_t = T_NYXO / T_ref`,
  `S = T_ref / T_NYXO`, `R_throughput = P_NYXO / P_ref`, Mann-Whitney U and
  Welch tests, and writes:
  - `results/nyxo_ai_bench.json` and `results/python_numpy_bench.json` (pooled)
  - `results/comparison.md` and `results/comparison.json`
  - `AI_BENCHMARK_MANIFEST.json` (protocol + measured data + raw timings +
    statistics + checksums + memory + compiler/hardware/ONNX Runtime config;
    manifest 2.3, 66 IDs: 54 CPU/NYXO + 12 real GPU rows)
  It exits non-zero if any verification, self-check, missing-reference or
  manifest coverage check fails. All 14 protocol-declared self-checks (4 P5
  training, 2 quantized model, 8 P6) are enforced.
- `interop_fixtures.py` - generates the 101 independently produced format
  fixtures (valid + malformed) under `crates/nyx_nn/tests/fixtures/p4/` using
  only Python stdlib + NumPy, no NYXO code and no third-party format packages.
- `onnx_crosscheck.py` - executes the exported `onnx_crosscheck/nyxo_mlp.onnx`
  with ONNX Runtime and compares against NYXO expected output.
- `harness/src/gpu.rs` - real GPU (OpenCL 1.1, dynamically loaded runtime)
  benchmarks: cold/warm context + program build, H2D/D2H transfers, elementwise
  add/SiLU, GEMV, GEMM, reduction, softmax, LayerNorm and fused attention. Every
  GPU row requires `probe_opencl()` to discover a GPU device and
  `GpuContext::verify_execution()` to pass on the device; if not, the section
  prints the explicit reason and emits no GPU rows. Kernel/transfer headline is
  the OpenCL event profiling duration; host end-to-end wall time is recorded
  separately in `e2e_raw_timings_ms`/`e2e_statistics`; every output is downloaded
  and compared against the native CPU result.
- `results/` - measured outputs, `raw/run{1..3}_{nyxo,python}.json`,
  `model_export/{config.json,model.safetensors}` (exported seed-7 checkpoint,
  17 tensors, 1,183,832 bytes) and `onnx_crosscheck/` (exported ONNX MLP,
  638 bytes + inputs/expected).
- `RESULTS.md` - measured results, per-domain summaries (A-E, never combined),
  wins/losses, NYXO-only rows, environment, methodology and limitations.

## Metric definitions

- `T_NYXO`, `T_ref`: pooled median per-iteration wall time (ms).
- `R_t = T_NYXO / T_ref`: lower is better for NYXO (`< 1` NYXO faster).
- `S = T_ref / T_NYXO = 1 / R_t`: speedup of NYXO (`> 1` NYXO faster).
- `R_throughput = P_NYXO / P_ref`: `> 1` NYXO has higher throughput; checked
  against `1 / R_t` for every matched row.
- Close comparisons (`0.95 <= S <= 1.05`) and every matched row carry
  two-sided Mann-Whitney U (normal approximation, tie/continuity corrected) and
  Welch t-test p-values.

## Reproduce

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

# Three independent runs per harness (interleaving optional; these artifacts
# were produced with all NYXO runs then all Python runs in the same window)
foreach ($i in 1..3) {
  & "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" `
      --out "benchmarks/ai/results/raw/run${i}_nyxo.json"
  python benchmarks/ai/python_baseline.py `
      --out "benchmarks/ai/results/raw/run${i}_python.json"
}

# Pool raw timings, verify outputs, write comparison tables and the manifest
python benchmarks/ai/compare_results.py
```

Python requirements: NumPy for all rows; `onnxruntime` for the `models`
section (available as 1.30.0 on this host). Single-section runs of the Rust
harness are available with `--only numeric`, `--only gpu`, `--only models`,
`--only train` or `--only agents`.

## Sections and domains

Domains are reported separately and never combined into one score.

- **A numerical computing** (`numeric` section + Python baseline):
  - f32 matmul 512x512, batched matmul 8x128x128, softmax 256x1024, LayerNorm
    256x512, embedding gather 8192x256 with 128x64 indices, attention core
    B=4/H=4/S=128/D=64, MLP 128x512->2048->512, full pre-norm transformer block
    B=2/S=128/D=256/H=4/FF=1024 (8 matched rows);
  - quantized matmul (`quant.*`, 3 matched rows): 256x512 @ 512x256 + bias
    with INT8 per-channel symmetric (`int8_per_channel_sym`, 132,096 bytes,
    3.97x), INT8 per-tensor affine (`int8_per_tensor_affine`, 131,080 bytes,
    4.00x) and INT4 group-32 symmetric (`int4_group32_sym`, 81,920 bytes,
    6.40x) weight-only weights. NYXO's fused kernel dequantizes packed weights
    inside each timed call; the NumPy reference mirrors the quantization rules
    before timing and runs OpenBLAS SGEMM on the pre-dequantized f32 weight;
  - fused causal GQA attention (`attention.fused.causal_gqa.4x4x128x64_f32`,
    1 matched row): B=4, Hq=4, Hkv=2, S=128, D=64, causal, `start_pos=0`;
    NYXO single-pass online-softmax CPU kernel (not FlashAttention) vs
    materialised NumPy/OpenBLAS reference.
- **B ML training** (`train` section, NYXO-only): MLP full training step
  (zero_grad/forward/cross-entropy/backward/AdamW), MLP forward+backward,
  AdamW step only, small CausalLM training step; loss decrease verified. P5
  adds: `gradcheck.mlp.b4x8_8_12_4_f64` (public `nyx_autograd::gradcheck` over
  a f64 MLP, all 192 elements, self-check `gradcheck_max_abs_error <= 1e-5`);
  `gradcheck.causal_lm.b1x5_f64_sampled` (f64 CausalLM graph, 2 sampled
  elements on each of 4 parameter tensors = 8 of 1296); `causal_lm.lora_train_step.b1x32_f32`
  (LoRA rank 8 on 12 projections, adapters only, 30 steps, loss strictly
  decreases); `trainer.grad_accum.b7x8_accum3_f32` (4 micro-batches, accum=3,
  groups 3+1, weights/loss/grad-norm verified against manual full-batch-mean
  reference); `trainer.checkpoint_roundtrip.b1x8_f32` (dropout=0.1 model after
  3 optimizer steps; save+load roundtrip must restore weights, optimizer state
  and dropout seed/counter pairs exactly). The four self-checked rows carry
  protocol-declared bounds; the LoRA row checks loss inequality. All Domain-B
  rows are NYXO-only because PyTorch/PEFT are unavailable offline.
- **C model inference** (`models` section): `nyx_nn::CausalLM` (295,552
  parameters, 2 layers, D=128, 4 query heads, 2 KV heads, FF=256, vocab 512,
  max_seq_len 64, RoPE, RMSNorm, tied embeddings, seed 7) under `no_grad`:
  full forward B=1x32 and B=4x32; KV-cache decode (24 single-token steps after
  4-token prefill); greedy generation with first-token latency, decode tokens/s
  and end-to-end tokens/s; prompt prefill scaling T=8/32/64; single decode-step
  latency at cached context 8/32/60 — all 10 matched against ONNX Runtime
  1.30.0 CPU on the hand-encoded ONNX graph. `model.engine.*` adds 3 matched
  rows on the plain-tensor `CausalLMEngine` (forward B=1x32, decode-step ctx32,
  greedy 24 tokens) vs the same ORT reference. `model.quant.*` adds 2
  NYXO-only rows (INT8 per-channel, INT4 group-32 weight-only engines) verified
  by protocol-declared self-checks against the f32 engine (bounds 0.05 / 0.5).
  P6 adds 1 NYXO-only row `agent.sse.decode_openai_stream_128deltas`
  (`OpenAiStreamDecoder`/`SseParser` decoding a 128-delta stream in 97-byte
  chunks, exact content/event self-check, no network or external decoder).
- **D AI data infrastructure**: byte-level tokenizer encode+decode (240,000
  bytes), `nyx_json` stringify+parse round trip (512 nested objects, 71,967
  bytes), `VectorIndex` exact cosine search (2048x128, top-10, unfiltered and
  metadata-filtered), `Retriever` hashing-embedding search and context
  construction (96 docs -> 480 chunks, dim 256). P6 adds 5 NYXO-only HNSW rows
  over `nyx_agents::ann::AnnIndex` (2,048 clustered 128-d vectors, M=16,
  ef_construction=200, ef_search=64): unfiltered top-10, metadata-filtered
  top-10 (`group=3`, 256 matches), 32-query batch, JSON persistence roundtrip
  (`nyxo.ann_index.v1`, 128-vector index because `nyx_json` dominates at
  2,048 vectors) and incremental mutations (16 deletes + 16 inserts + 16
  upserts per rep). Recall@10 over 32 held-out queries is verified against
  NYXO's own exact `VectorIndex` (error <= 0.05); persistence and mutation
  accounting are exact self-checks. FAISS/hnswlib are not installed, so these
  rows are NYXO-only and never counted as wins or losses.
- **E agents** (`agents` section): `ToolRegistry` dispatch (single-threaded and
  8-thread concurrent), in-process streaming Agent via `MockProvider`, 9-step
  workflow with an 8-way parallel fan-out. P6 adds `agent.tool_batch.*`: 8 tool
  calls per `Agent::run` (each sleeps 2 ms) run sequentially (`max_parallel_tools=1`)
  or as two groups of 4 on scoped worker threads (`max_parallel_tools=4`), with
  results/records/events verified in input order; both are NYXO-only.
- **Real GPU** (`gpu` section, domain A separately reported): OpenCL context
  open + program build (cold/warm), 4 MiB H2D/D2H transfers, add 1M f32, SiLU
  1M f32, GEMV 1024x1024, GEMM 512x512, sum 1M f32, softmax 256x1024, LayerNorm
  256x512 and fused attention B=4/H=4/S=128/D=64. All GPU rows are NYXO-only
  (no reference GPU framework installed). `gpu_vs_cpu_nyxo` in the manifest and
  the generated `comparison.md` compare a GPU row to the identical NYXO CPU
  workload as an informational NYXO-internal table, never as an external win.

## Fairness notes

- Both harnesses use the same deterministic generator (exact binary fractions),
  float32 inputs/outputs, shapes, warmup and per-rep iteration counts. Outputs
  are summarized as `(numel, first, sum, abs_sum)` with sums in float64 and
  compared with the per-row protocol tolerance (default
  `2e-4 * max(1, |a|, |b|) + 1e-5`; model logits use the same numbers because
  NYXO's GELU uses the A&S 7.1.26 erf approximation vs ORT's exact erf; greedy
  rows compare exact `generated_token_ids` and `finish_reason`). All 29 matched
  rows pass and fingerprints are deterministic across the three runs.
- NumPy uses OpenBLAS 0.3.34 with `OPENBLAS_NUM_THREADS=8`; the dependency-free
  NYXO Rust engine uses runtime-selected AVX1 kernels (no AVX2/FMA on this
  host), scalar fallbacks and a persistent thread pool (`NYXO_NUM_THREADS`
  unset -> 8 threads on this host).
- Quantized matmul rows are not equal-work comparisons (fused dequantize per
  call vs pre-dequantized SGEMM); the fused attention row compares against a
  materialised reference and is not a FlashAttention claim. Both asymmetries
  are recorded in the protocol and comparison notes.
- Model rows use ONNX Runtime 1.30.0 CPUExecutionProvider on a graph
  hand-encoded by `onnx_graph.py` from NYXO's exported Safetensors checkpoint
  (PyTorch/transformers/`onnx` packages are not installed; the model's weights
  and greedy loop are identical). ONNX Runtime environment/providers/model
  SHA-256 are recorded in results and the manifest. Quantized model rows and
  training/agent/ANN/SSE/retriever rows are NYXO-only and never counted as wins.
- P6 ANN rows (no FAISS/hnswlib baseline on this host): single-threaded HNSW
  search on a deterministic clustered dataset; recall@10 is 1.000 for unfiltered
  and filtered queries on this synthetic data, but recall is self-checked against
  NYXO's own exact index, not an external ANN. The persistence row declares the
  smaller 128-vector index explicitly. The SSE row is in-memory decoding with no
  network or provider, and the tool-batch rows are sleep-bound scheduling tests
  (16 ms / 4 ms sleep floors), not CPU throughput claims.
- Domain-B P5 rows measure float64 or float32 as declared in each protocol
  row; the gradcheck rows are verified by explicit finite-difference
  tolerances (eps 1e-6, atol 1e-5, rtol 1e-4; max_abs_error <= 1e-5), the
  accumulation and checkpoint rows by equivalence/exactness self-checks
  declared in the protocol. Mixed-precision training is not implemented and
  no mixed-precision row exists.
- Python tokenization is a pure-Python UTF-8 byte-list round trip because no
  external tokenizer library is installed offline; Python JSON uses the CPython
  stdlib C `json` module.
- GPU execution is real OpenCL 1.1 on the discovered GPU device (NVIDIA
  GeForce GT 730 via the dynamically loaded OpenCL runtime; the OpenCL CPU
  device is explicitly excluded). CUDA is probed through the driver API but no
  CUDA kernels are compiled, so CUDA requests fail explicitly. Every GPU row is
  device-event-timed and verified against the native CPU kernel; host e2e time
  is reported separately. GPU numbers never appear in CPU rows and CPU results
  are never labelled as GPU.
- GPU rows with a `cpu_counterpart` (GEMM, softmax, LayerNorm, attention) are
  compared against the identically shaped NYXO CPU rows in `gpu_vs_cpu_nyxo`;
  this is an internal NYXO-GPU vs NYXO-CPU comparison, not a win/loss against
  an external framework.
