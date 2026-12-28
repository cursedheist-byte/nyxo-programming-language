# AI benchmark methodology

The permanent suite is [`benchmarks/ai/`](../../benchmarks/ai/README.md).
Measured numbers for the reference host are in
[`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md); raw runs are
preserved in `benchmarks/ai/results/raw_m3/` (Protocol 3.0) and
`benchmarks/ai/results/raw/` (historical Protocol 2.5). This page documents the
rules so results can be interpreted and reproduced honestly.

**Current static protocol: version 3.0 (Mission 3 — Operation Dominance)**,
`benchmark_protocol_m3.json` (SHA-256
`572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c`) and
`AI_BENCHMARK_PROTOCOL_3.md`. It defines 75 rows: **63 matched** against
executable external/manual references (38 original Protocol 2.5 workloads +
25 formerly NYXO-only CPU rows) + **12 real OpenCL GPU rows NYXO-ONLY**
(indices 54–65). Historical Protocol 2.5 files (`benchmark_protocol.json`,
`AI_BENCHMARK_MANIFEST.json`, `results/raw/run*`, `results/comparison.*`,
`docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md`) are byte-for-byte untouched;
the Protocol 2.5 rules below are preserved as a labelled historical section.

## Protocol 3.0 (Mission 3) — current rules

1. **Same real implementations, same inputs, same tolerances.** The Rust
   harness (`nyx_ai_bench`) links the workspace crates directly and is built in
   release mode (`opt-level=3`, `lto="thin"`, `codegen-units=1`). Workloads,
   dims, dtypes, precision and tolerances for the 38 original matched rows are
   carried over unchanged from Protocol 2.5; the 25 new rows add executable
   references for training, quantized model inference, retriever, agents,
   ANN, SSE and tool batches using the same deterministic inputs on both sides.
   No workload is reduced, no tolerance loosened, no reference altered.
2. **Attribution is explicit.** All NYXO rows execute native Rust code from this
   repository (no external BLAS/CUDA/ONNX Runtime/Python library inside NYXO
   rows). No integrated external libraries are used in the benchmark path.
   Reference-side direct external execution is NumPy 2.5.2/OpenBLAS 0.3.34,
   ONNX Runtime 1.30.0 CPUExecutionProvider, pandas 3.0.5, Pillow 12.3.0/zlib
   and CPython 3.14.7 stdlib. The 25 new matched rows use **manual independent
   NumPy/stdlib references** (`python_m3_training.py`, `python_m3_agents.py`),
   not PyTorch, TensorFlow, JAX, PEFT, FAISS, hnswlib, LangChain, LangGraph or
   llama.cpp (all absent offline; §11 of the protocol lists the missing
   environments).
3. **4-block ABBA campaign.** Four interleaved blocks run all three
   implementations as separate fresh processes: block 1 NYXO → Python original
   → Python M3; block 2 Python original → Python M3 → NYXO; block 3 and 4
   repeat the same order alternation (ABBA). `run_campaign_m3.py` records the
   harness SHA-256, every child exit code and every raw file SHA-256 in
   `results/raw_m3/campaign_run.json`. All four blocks are pooled; nothing is
   cherry-picked.
4. **Repetition policy.** ≥30 measured repetitions per run for every row where
   practical (rows with fewer in 2.5 were raised to 30 on both sides); pooled
   ≥120 samples per side for every matched row, satisfying the ≥101
   paired/interleaved requirement for close comparisons. The only exception is
   `gpu.startup.open_context_cold` (1 cold open/run, 4 pooled). Warm-up
   iterations are unmeasured per row and declared in the protocol.
5. **Timing and phase separation.** Per-rep monotonic wall clock
   (`Instant::now` / `perf_counter`, ns resolution, reported in ms). Every
   raw sample is stored. Model load (cold/warm), prefill, first-token latency,
   decode, end-to-end generation; training forward+loss, backward, optimizer
   step, full step and samples/s; GPU kernel/transfer event time vs host e2e
   and last-stage kernel event are collected and validated separately and are
   never used for headline classification.
6. **Statistics and strict classification.** Pooled median per side;
   `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO = 1 / R_t`,
   `R_throughput = P_NYXO / P_ref` (checked consistent with `1/R_t`).
   Two-thousand-resample seeded percentile bootstrap 95% CI for S (seed = first
   64 bits of SHA-256(row id)); two-sided tie/continuity-corrected Mann-Whitney
   U at α = 0.01 as primary test; Welch t-test diagnostic. **NYXO WIN** iff
   S > 1 AND CI low(S) > 1 AND p < 0.01; **NYXO LOSS** iff S < 1 AND CI
   high(S) < 1 AND p < 0.01; otherwise **STATISTICAL TIE**. `0.95 ≤ S ≤ 1.05`
   sets the close flag. GPU rows without an executable external GPU reference
   are **NYXO-ONLY** and are never counted as wins or losses. Every row's
   classification is one of NYXO WIN / NYXO LOSS / STATISTICAL TIE /
   NYXO-ONLY / INVALID / NOT YET TESTED.
7. **Independent validation and audit.** Each protocol row carries a validation
   object (output fingerprint tolerance and/or semantic checks, plus
   `self_check` where declared). `compare_results_m3.py` independently
   re-validates all raw files, cross-checks row sets, environment consistency,
   historical Protocol 2.5 immutability, campaign SHA-256s, throughput
   consistency, output equality and declared informational exclusions, and
   exits non-zero if any check fails. Official campaign result: **75/75 rows,
   785 checks, 0 failed**; outputs `results/comparison_m3.json`/`.md`,
   `results/methodology_audit_m3.json`, `mission3_manifest.json` and
   `MISSION_3_SCORECARD.md`. Output SHA-256s are recorded in the audit.
8. **Shadow / safe handling of historical artifacts.** Protocol 3.0 writes only
   new `*_m3` files. Protocol 2.5 scripts/artifacts are not rewritten; running
   the current campaign never writes to `results/raw/` or the historical
   manifest/protocol/report.
9. **No GPU claims without a GPU run; no CUDA claims.** OpenCL rows run only
   after `GpuContext::verify_execution()` passes and every result is verified
   against the CPU kernel. CUDA is uncompiled/unavailable on this host and is
   never claimed. No external GPU reference framework (CUDA, PyTorch, CuPy,
   pyopencl) or OpenCL SDK is installed, so the 12 GPU rows remain NYXO-ONLY.
10. **Reproduction (PowerShell, repo root).** `$env:PYTHONUTF8='1'`;
    `cargo build --release --offline -p nyx_ai_bench`;
    `python benchmarks/ai/run_campaign_m3.py --raw-dir benchmarks/ai/results/raw_m3`;
    `python benchmarks/ai/compare_results_m3.py`. Thread environments are set
    per child by the runner: NYXO gets 8 threads (`NYXO_NUM_THREADS` unset,
    `OPENBLAS/OMP/RUSTFLAGS/RAYON_NUM_THREADS` removed); Python gets
    `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` and the NYXO variables
    removed.

Official Protocol 3.0 outcome: **59 NYXO WIN / 1 NYXO LOSS / 3 STATISTICAL
TIE / 12 NYXO-ONLY** across 75 rows (63 matched: 59/1/3; old 38 rows: 36/0/2;
new 25 rows: 23/1/1). Domain geomeans (matched, verified): A 1.577 (12 rows
incl. 12 GPU NYXO-only), B 3.441 (9), C 5.421 (16), D 1.651 (15), E 2.029 (6),
F 2.128 (5). Non-wins: row 50 ANN incremental update LOSS (S = 0.0187);
ties row 3 LayerNorm (1.041), row 39 filtered VectorIndex (0.971), row 52
sequential tool batch (0.991). The shared-host block variance and missing
frameworks/hardware are disclosed in `docs/ai/NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md`,
`benchmarks/ai/results/comparison_m3.md` and `AI_BENCHMARK_PROTOCOL_3.md`.

## Rules (Protocol 2.5 historical, preserved)

1. **Measured on the real implementation.** The Rust harness
   (`nyx_ai_bench`, package `benchmarks/ai/harness`) links the workspace crates
   directly (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_json`,
   `nyx_aig`, `nyx_media`, `nyx_data`) in release mode (`thin` LTO, one codegen
   unit). It is not a simulation. External references are NumPy/OpenBLAS,
   Python stdlib, Pillow 12.3.0 + zlib (media rows), ONNX Runtime 1.30.0
   (CPUExecutionProvider) for the hand-encoded ONNX model graph, and pandas
   3.0.5 (data-engineering rows).
2. **Identical inputs and workloads.** Both harnesses use the same
   deterministic generator so f32 inputs and weights are bit-identical; shapes,
   dtypes (matched rows use float32 compute; float64 is used only for the
   finite-difference gradcheck rows), warmup steps and measured iteration
   counts match row by row. The ONNX Runtime model reference executes the same exported
   Safetensors checkpoint (`results/model_export/`, 295,552 parameters, seed 7),
   the same token id inputs and the same greedy loop.
3. **Three independent runs, median reported.** Each run is a fresh process.
   For protocol 2.5 the NYXO and Python runs were interleaved within the same
   window (NYXO run i, then Python run i) to reduce drift bias on this noisy
   shared host. `compare_results.py` pools every raw per-rep timing and writes
   `results/nyxo_ai_bench.json`, `results/python_numpy_bench.json`,
   `results/comparison.md/.json` and `AI_BENCHMARK_MANIFEST.json`. Per-benchmark
   drift across runs is checked and printed.
4. **Outputs are verified, not assumed.** Every row carries a fingerprint
   (`numel`, first element, float64 sum, float64 abs-sum) and/or semantic
   fields (generated token ids and `finish_reason`, top-1 ids/scores,
   byte counts, round-trip equality, weight bytes, compression ratio,
   `self_verified`). `compare_results.py` reads the pre-registered tolerance
   from each protocol row:
   - default f32 fingerprint tolerance: `2e-4 * max(1, |a|, |b|) + 1e-5`;
   - model logits vs ONNX Runtime: same `2e-4` relative + `1e-5` absolute floor
     (`numeric_fingerprint_vs_reference`), because NYXO's GELU uses the A&S
     7.1.26 erf approximation while ORT uses exact erf;
   - greedy generation rows: exact equality of the 24 `generated_token_ids` and
     of `finish_reason` (`exact_token_ids`);
   - media rows (protocol 2.4): PNG decode and bilinear resize vs Pillow / a
     NumPy mirror of the identical formula use `rel=0, abs=0` exact-byte
     fingerprints; log-mel uses `rel=1e-3, abs_floor=1e-2` (NYXO f32 radix-2
     FFT vs NumPy f64 rfft) and PNG encode uses `rel=1e-3, abs_floor=0` over
     emitted bytes (stored-block split boundaries may differ; both encoders
     emit valid PNGs of identical length on the fixture);
   - data engineering rows (protocol 2.5, `data.*`): table fingerprint
     `(numel, first, sum, abs_sum)` of row-major per-cell contributions (null=0,
     int/float=value, bool=1/0, string=sum of UTF-8 bytes) at
     `rel=1e-9 + abs_floor=1e-5` for read/filter/sort/join and
     `rel=1e-7 + abs_floor=1e-6` for group-by (float64 summation order differs);
     on top of that `rows`, `cols`, `out_rows`, `out_cols`, `column_types`,
     `csv_bytes`, `csv_fnv1a` and order-sensitive `head_ids`/`tail_ids` must
     match exactly on both sides;
   - NYXO-only rows use protocol-declared `self_check` entries validated by
     `compare_results.py` (metric bound plus `self_verified == true`; a failed
     self-check fails the run):
     - quantized model rows: `max_abs_diff_vs_f32_engine <= 0.05` (INT8
       per-channel) and `<= 0.5` (INT4 group-32);
     - `gradcheck.mlp.*` and `gradcheck.causal_lm.*`: `gradcheck_max_abs_error
       <= 1e-5` with `self_verified=true`, where the measured code is the public
       `nyx_autograd::gradcheck` pass (explicit f64 tolerances, zero failed
       elements; the CausalLM row checks 8 of 1296 sampled elements);
     - `trainer.grad_accum.*`: `max_abs_weight_diff_vs_reference <= 2e-4`
       (plus loss <= 1e-4 and grad norm <= 2e-3 inside the harness) against a
       manual full-batch-mean reference for a partial final accumulation group;
     - `trainer.checkpoint_roundtrip.*`: `checkpoint_weights_max_abs_diff == 0`
       with optimizer diff 0, dropout state restored and counters equal;
     - `causal_lm.lora_train_step.*`: `loss_last_measured <
       loss_first_measured` (inequality);
     - P6 ANN rows: `ann_recall_at_10_error <= 0.05` (unfiltered and batch),
       `ann_filtered_recall_at_10_error <= 0.05`, and
       `ann_persistence_mismatches == 0` / `ann_update_errors == 0`; every row
       also requires `ann_*_verified == true` / `self_verified == true`;
     - P6 SSE row: `sse_decode_mismatches == 0` with `self_verified == true`;
     - P6 tool-batch rows: `tool_batch_mismatches == 0` with
       `self_verified == true` for both sequential and 4-worker batches.
     Protocol 2.5 has the same 14 pre-registered self-check rows (4 P5
     training, 2 quantized model, 8 P6); all 14 PASS in the reference window.
   A row that fails verification makes the script exit non-zero. Rows are
   labelled PASS/FAIL in `results/comparison.md`.
5. **Fair comparison, clearly split.** The Python/NumPy side sets
   `OPENBLAS_NUM_THREADS=8` and `OMP_NUM_THREADS=8` on an 8-logical-CPU host;
   the NYXO side uses `available_parallelism()` = 8 threads on its persistent
   pool and runtime-selected AVX1 kernels. Asymmetries are disclosed:
   - Python tokenizer row is a pure-Python UTF-8 byte round trip because no
     external tokenizer library is installed;
   - Python JSON uses CPython's C-accelerated stdlib `json`;
   - Python vector search uses NumPy float64 cosine/dot over prebuilt arrays
     without metadata filtering while NYXO clones JSON metadata per hit;
   - quantized matmul rows: NYXO's fused packed-weight kernel dequantizes
     each full 16-column panel into panel-major f32 scratch and calls its AVX1
     4x16 GEMM microkernel inside every timed call, while the NumPy reference
     mirrors the exact quantization rules once before timing and then runs
     OpenBLAS SGEMM on the pre-dequantized f32 weight - this is **not** equal
     work and NYXO's losses are reported as measured;
   - media rows: NYXO `nyx_media` is pure dependency-free Rust, single-threaded
     per row; references are Pillow 12.3.0's bundled C PNG decoder (which does
     not verify PNG chunk CRCs on load, unlike NYXO), a NumPy vectorised mirror
     of NYXO's documented bilinear formula (same arithmetic, not Pillow's own
     filter), NumPy float64 rfft/HTK mel vs NYXO f32 radix-2 FFT/accumulation,
     and NumPy + zlib stored-block PNG encoding vs NYXO's stored-block encoder;
     losses (decode 0.321, log-mel 0.307, encode 0.388 against win resize
     3.751 in protocol 2.5) are reported honestly;
   - data engineering rows: both harnesses generate the identical 200,000-row
     CSV string in memory (8,176,974 bytes; exact `csv_bytes` and FNV-1a 64
     hash checked) and the identical 20,000-row in-memory lookup table, so no
     large fixture is committed. Parse/build of the input table is excluded
     from the filter/group/sort/join timings on both sides. NYXO `nyx_data` is
     dependency-free, single-threaded Rust; pandas 3.0.5 uses its C CSV
     tokenizer, Cython group-by and NumPy sort/merge. Losses (filter 0.732,
     sort 0.984 close with p = 0.5201, join 0.306) and wins (read 2.731,
     group-by 1.864; domain F geomean S = 1.023, 2/5) are reported as
     measured;
   - fused attention row: NYXO runs a single-pass CPU online-softmax GQA kernel
     (explicitly **not FlashAttention**) while the reference materialises the
     `S x S` score matrix and runs batched OpenBLAS GEMMs; the timing gap
     includes that algorithmic difference.
6. **No GPU claims without a GPU run.** `cuda_available` is `false` on this
   host (no CUDA kernels compiled); OpenCL GPU rows are emitted only when a
   real GPU device is discovered and `GpuContext::verify_execution()` passes.
   CPU rows are never labelled as GPU rows.
7. **External model reference only where it actually ran.** PyTorch and
   `transformers` are not installed offline, so ONNX Runtime 1.30.0 CPU is the
   external model reference. `benchmarks/ai/onnx_graph.py` hand-encodes the
   CausalLM ONNX graph (IR 7, opset 17) from the NYXO-exported Safetensors
   checkpoint because the `onnx` Python package is not installed. ORT's
   environment, providers and model SHA-256 are recorded in every results file
   and the manifest. No PyTorch numbers are invented or imported.
8. **Separate prompt processing from generation.** Model benchmarks report
   full forward at B=1/S=32 and B=4/S=32, prefill-only latency at T=8/32/64,
   a single decode step at cached context 8/32/60, a 4-token-prefill + 24-step
   KV-cache decode loop (decode time only), and greedy end-to-end generation
   with first-token latency, decode tokens/s and end-to-end tokens/s reported
   separately. `model.engine.*` rows measure the plain-tensor inference engine
   on the same workloads; `model.quant.*` rows measure INT8/INT4 weight-only
   engines (NYXO-only, self-checked).
9. **Frozen 0.1.0 language benchmarks stay separate.** The canonical 18-suite
   language benchmark and its report (`benchmarks/NYXO_PERFORMANCE_REPORT.md`)
   are not modified by the AI suite. AI benchmark scripts do not feed into,
   alter, or overwrite those baselines; the frozen 0.1.0 `release/nyxo.exe`
   is untouched.

## What is measured

- **Tensor kernels (f32 CPU):** matmul 512x512, batched matmul 8x128x128,
  softmax 256x1024, LayerNorm 256x512, embedding gather 8192x256 with
  128x64 indices, attention core B=4/H=4/S=128/D=64, MLP 128x512->2048->512
  with ReLU, full pre-norm transformer block B=2/S=128/D=256/H=4/FF=1024.
- **Quantized matmul (f32 activations, weight-only):** 256x512 @ 512x256 +
  bias with INT8 per-channel symmetric, INT8 per-tensor affine, and INT4
  group-32 symmetric packed weights (weight bytes 132,096 / 131,080 / 81,920
  vs 524,288 f32 bytes; 3.97x / 4.00x / 6.40x).
- **Fused causal GQA attention:** B=4, Hq=4, Hkv=2, S=128, D=64, causal,
  `start_pos=0`, compared against a materialised causal NumPy GQA reference.
- **Model inference:** `CausalLM` with 295,552 parameters (2 layers, hidden
  128, FF 256, 4 query heads, 2 KV heads, head dim 32, vocab 512, max seq 64,
  RoPE, RMSNorm, GELU, tied embeddings, f32, seed 7). Forward B=1x32 and
  B=4x32, prefill T=8/32/64, decode step at context 8/32/60, 24-step KV-cache
  decode, greedy generation of 24 tokens from the 19-byte prompt
  `the quick brown fox`; all 10 matched against ONNX Runtime 1.30.0.
  `model.engine.*` repeats forward, decode-step ctx32 and greedy generation on
  the plain-tensor `CausalLMEngine` (also matched vs ORT). `model.quant.*`
  runs INT8 per-channel and INT4 group-32 weight-only engines (NYXO-only,
  self-checked; weight bytes 762,368 = 1.895x and 670,208 = 2.155x vs
  1,444,352 f32 linear bytes; max abs logit diff 0.00964 and 0.14421).
- **Agent/RAG workloads (in-process, no network):** JSON stringify+parse of 512
  nested objects (71,967 bytes), tool dispatch sequential and 8-thread
  concurrent with prebuilt arguments, streaming through `MockProvider`
  (315-byte mock text, 27 events), 9-step workflow with 8 parallel + 1
  sequential tool steps, exact `VectorIndex` cosine top-10 over 2048x128 with
  and without a metadata filter, `Retriever` search over 480 chunks and
  `build_context` with a 900-char budget. P6 additions (all NYXO-only):
  - **ANN (5 rows):** deterministic HNSW build (`M=16`,
    `ef_construction=200`, `ef_search=64`) over 2,048 clustered dim-128 f32
    vectors (32 clusters x 64 noisy points, `det_f32` seed) with 32 held-out
    queries: single-query top-10 unfiltered and filtered (`group=3`, 256
    matching), `search_batch` of 32 queries, 128-vector `save`+`load`
    roundtrip (`nyxo.ann_index.v1`, reloaded `to_json()` identical), and 48
    incremental mutations (16 remove + 16 insert + 16 upsert) verifying live
    vector/node/tombstone accounting. Recall is computed against the exact
    `VectorIndex` on the same data; the build is untimed.
  - **SSE decode (1 row):** deterministic 128-delta OpenAI-style stream
    (21,946 bytes, 130 events) fed to `OpenAiStreamDecoder` in 97-byte chunks;
    checks 786 output bytes, finish reason, model and zero mismatches. No
    network/TLS involved.
  - **Tool batches (2 rows):** `Agent::run` with a MockProvider returning 8
    tool calls that each sleep 2 ms and double their integer argument, at
    `max_parallel_tools = 1` (sequential) and `4`; checks ordered results and
    zero mismatches. Sleep-bound scheduling measurement, not CPU throughput.
- **P6 runtime bridge:** `crates/nyx_runtime/tests/ai_cases/09_p6_agents.nyx`
  exercises the new runtime kwargs (`retry_*`, `rate_limit`, `limits()`,
  `max_parallel_tools`) and 8-call batches at 1 and 4 workers; the AI case
  corpus is 9 `.nyx` programs.
- **Training rows (domain B, NYXO-only):** MLP train step / forward+backward /
  AdamW, tiny CausalLM train step, plus P5 rows: public `gradcheck` over a f64
  2-layer MLP (192/192 elements), sampled `gradcheck` through a f64 CausalLM
  (8/1296 elements across 4 tensors), LoRA training step (adapters only,
  loss decrease verified), `Trainer` partial-group gradient accumulation
  (4 micro-batches, accum=3, equivalence to manual reference), and dropout
  checkpoint save+load roundtrip (weights, optimizer, dropout state).
- **Multimodal preprocessing (protocol 2.4, 4 matched rows):** 1024x768 RGB
  PNG decode (1,492,933-byte Pillow-generated dynamic-Huffman fixture),
  bilinear resize 1024x768 -> 256x192 on the pre-decoded image, 10 s 16 kHz
  mono PCM16 log-mel spectrogram (n_fft 512, hop 160, 80 HTK mel filters, 997
  frames) and 256x192 RGB PNG encode (stored-block zlib). Fixtures and
  reference fingerprints are committed under `benchmarks/ai/fixtures/` and
  generated by `benchmarks/ai/media_fixtures.py`; decode/encode exclude
  fixture file I/O from the timed region only where stated (decode reads
  in-memory bytes, encode takes a pre-decoded image).
- **P7 fast-path rows (protocol 2.4, same workloads as 2.3):** tokenizer
  byte-level round trip (240,000 bytes), JSON stringify+parse (512 records),
  exact vector top-10 (2,048x128, with/without filter) and the three hybrid
  packed-panel quantized matmul rows; all matched against their Python
  references.
- **Data engineering (protocol 2.5, Domain F, 5 matched rows vs pandas 3.0.5):**
  both harnesses generate the identical 200,000-row, 7-column CSV in memory
  (`id,cat,region,amount,qty,active,note`, 8,176,974 bytes, FNV-1a 64
  `19393221b43a1c3b`) and the identical 20,000-row lookup table (`id,bucket,weight`).
  Rows: `data.csv.read_200k_rows` (RFC 4180 typed parse; 1 warmup/5 reps),
  `data.filter_200k_rows` (`amount > 500.0 AND active == true`, 66,673 rows;
  2/15), `data.group_sum_200k_rows` (group by `cat` (8 groups), `sum(amount)`,
  `sum(qty)`, `count(note)`; 2/15), `data.sort_200k_rows` (`amount DESC, id
  ASC`, 200,000 rows; 2/10) and `data.join_inner_200k_20k` (inner join on `id`,
  20,000 rows x 9 columns; 2/10). NYXO uses `nyx_data::read_csv`, `filter_all`,
  `group_by`, `sort_by` and `join`; the Python side uses `pd.read_csv`,
  boolean masks, `groupby(...).agg`, `sort_values(..., kind="mergesort")` and
  `merge(...)`. Parse/build is excluded from the four derived-operation rows on
  both sides. Full table shape, column types, CSV byte length/hash and
  order-sensitive `head_ids`/`tail_ids` are verified exactly, in addition to
  the table fingerprint.
- **Real GPU rows (OpenCL 1.1, NYXO-only):** 12 rows (startup cold/warm, H2D/D2H
  4 MiB, add/SiLU 1M, GEMV, GEMM, sum, softmax, LayerNorm, fused attention).

  Addendum: `benchmarks/ai/README.md` lists the exact commands; the harness
  accepts `--only media` and `--only data` as well as the earlier section
  filters, and `python_baseline.py --only media` / `--only data` run the
  matching references.

## What is not measured

- PyTorch/transformers model latency (not installed); ONNX Runtime is CPU-only
  on this host. No external quantized runtime (ORT quantized ops, llama.cpp,
  PyTorch) was executed, so quantized model rows are NYXO-only self-checks.
- FAISS/hnswlib (not installed), so all five ANN rows are NYXO-only self-checks
  against NYXO's own exact index; no external SSE decoder or agent-framework
  streaming/tool-batch baseline exists either. ANN persistence is measured on
  a 128-vector index (a 2,048-vector JSON roundtrip costs about 10 s), ANN
  rows are single-threaded (batch search is sequential), and the tool-batch
  rows are sleep-scheduling tests.
- Hosted LLM API latency/throughput: no API key is available and no hosted
  request was executed; provider HTTP/SSE behaviour is tested against local
  servers and in-memory streams, not live inference services.
- Data engineering beyond the five `data.*` rows: Polars, PyArrow and DuckDB
  are not installed offline, so pandas 3.0.5 is the only external data
  reference; there are no Parquet/ORC/Arrow, streaming/out-of-core, multi-key
  group-by, multi-threaded or SQL rows, and the NYXO data operations are
  single-threaded. The CSV is generated in memory rather than read from disk,
  and filter/group/sort/join rows exclude input parsing on both sides.
- Quantized activations, integer-arithmetic GEMM kernels or quantized training.
- FlashAttention or other GPU attention kernels at model level (the OpenCL
  attention row is a separate NYXO-only kernel row, not a model integration).
- Real production models / long context (>64 tokens) / large vocabularies.
- Process RSS / peak memory (only KV-cache bytes, weight bytes and parameter
  counts are recorded); no allocator profiling.
- Mixed precision, sparse kernels, multi-process contention, or cold-start
  CLI latency (the harness measures library-level operations).

## Reading the results

`T_NYXO` and `T_ref` are pooled medians of all raw per-rep timings across the
three runs; `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO = 1 / R_t`,
`R_throughput = P_NYXO / P_ref`. Per-domain summaries are never combined into
one score. In protocol 2.5 on the reference host (75 rows; 13 wins / 25 losses
out of 38 matched rows):

- **Domain A (12 matched):** NYXO wins 4/12, geometric mean S = 0.954.
  Tensor rows: 3/8 wins (bmm 1.416, softmax 1.093, LayerNorm 1.101; losses:
  matmul 0.852, embedding 0.882, attention 0.937, MLP 0.686, transformer block
  0.667; tensor geomean S = 0.928). Quantized matmul: 0/3 wins, S = 0.584 (INT8
  per-channel, 1.0944 vs 0.6396 ms), 0.894 (INT8 affine, 1.0355 vs 0.9255 ms),
  0.723 (INT4 group-32, 1.2815 vs 0.9260 ms): the hybrid packed-panel kernel
  remains an honest loss against pre-dequantized OpenBLAS SGEMM. Fused
  attention: 1/1 win, S = 2.727 (5.0330 vs 13.7248 ms), against the
  materialised reference only (not a FlashAttention claim).
- **Domain B (ML training):** 9 NYXO-only rows (4 training steps + 5 P5
  gradcheck/LoRA/grad-accum/checkpoint rows), no external reference.
- **Domain C (13 matched vs ONNX Runtime 1.30.0):** NYXO wins 2/13, geometric
  mean S = 0.485. Module `CausalLM` rows lose 0/10 (S = 0.240..0.500).
  Plain-tensor engine: forward S = 0.855 (loss, 1.6135 vs 1.3795 ms),
  decode-step ctx32 S = 2.124 (win, 0.3560 vs 0.7562 ms), greedy generate
  S = 2.043 (win, 9.3077 vs 19.0201 ms). Three NYXO-only rows in Domain C: two
  quantized model rows (self-checked) and the SSE decode row.
- **Domain D (8 matched vs Python/Pillow/NumPy/zlib):** 5/8 wins, geometric
  mean S = 0.984 (wins: tokenizer 1.244, JSON 2.324, vector 1.921, filtered
  vector 1.100, media resize 3.751; losses: media PNG decode 0.321, media
  log-mel 0.307, media PNG encode 0.388); plus 7 NYXO-only rows (5 ANN + 2
  retriever).
- **Domain E (agents):** 6 NYXO-only rows (4 prior + 2 P6 tool-batch rows),
  no reference.
- **Domain F (5 matched vs pandas 3.0.5):** 2/5 wins, geometric mean
  S = 1.023. Wins: CSV read 2.731 (72.25 vs 197.32 ms), group-by 1.864
  (21.51 vs 40.09 ms). Losses: filter 0.732 (8.42 vs 6.16 ms), sort 0.984
  (74.44 vs 73.28 ms, flagged close, p = 0.5201), inner join 0.306 (10.57 vs
  3.24 ms).
- **GPU (12 rows):** NYXO-only, reported separately with `gpu_vs_cpu_nyxo`
  informational comparison (from this run: softmax 9.894x kernel, LayerNorm
  1.970x, GEMM 0.296x, attention 0.150x).

P6 NYXO-only highlights (never counted as wins/losses; protocol 2.5 pooled
values): ANN unfiltered top-10 0.0549 ms (18,215 q/s), filtered
0.0582 ms, batch32 1.8250 ms (17,534 q/s), persistence roundtrip 5.8701 ms
(0 mismatches), incremental 48 mutations 6.5014 ms (7,383 mutations/s);
SSE decode 0.4909 ms (260,719 deltas/s, 0 mismatches); tool batch sequential
22.0528 ms vs 4 workers 5.9482 ms (0 mismatches). ANN recall@10 is 1.000 on
all three recall self-checks and build time (287.439 ms median) is untimed.

These outcomes are reported as measured; the host is a noisy shared desktop
(three interleaved fresh-process runs per harness in one window) and
CIs/statistical tests are provided per row. All 38 matched rows are verified
(fingerprint or semantic checks PASS); 37 have Mann-Whitney U p < 0.05, and
`data.sort_200k_rows` (S = 0.984, p = 0.5201) is flagged close because
0.95 <= S <= 1.05 and is not statistically distinguishable from the pandas
reference.

## Reproducing

See [`benchmarks/ai/README.md`](../../benchmarks/ai/README.md) for exact
PowerShell commands (release build, 3 runs per harness, `compare_results.py`).
The harness accepts `--only numeric|gpu|models|train|agents|media|data`, `--out
<path>`, `--export-model <dir>` and `--export-onnx <dir>`. Python needs NumPy,
ONNX Runtime (models rows), Pillow (media rows) and pandas (data rows)
(`--only numeric,quant,attention,tokenizer,json,vector,models,media,data`,
default all); `onnx_graph.py` + `results/model_export/` provide the ORT
reference graph.
