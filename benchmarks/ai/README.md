# benchmarks/ai

Permanent AI benchmark suite for NYXO's native AI stack.

**Current campaign: Protocol 7.0 (Mission 7).** This frozen five-side campaign
re-measures the same 25 compiler/runtime/tensor/training rows inherited from
Protocol 5.0: 24 matched against the pinned executable manual CPython 3.14.7 /
NumPy 2.5.2 / OpenBLAS 0.3.34 reference generator `python_baseline_m5.py`
(fresh in each block) + 1 standalone-AOT row NYXO-ONLY. Four NYXO sides form a
2x2 control (new vs `bc0b1dc` baseline code x Protocol 7.0 vs Protocol 6.0
timing): `m7`, `oldmethod`, `m6_frozen`, `m7_baseline`. Official primary-side
scorecard (4 blocks x 30 reps/run, 20/20 steps exit 0, independent
comparator/auditor): **12 NYXO WIN / 3 NYXO LOSS / 9 STATISTICAL TIE /
1 NYXO-ONLY / 0 INVALID**; 25/25 rows valid, 332/332 row checks, 11/11 global
checks, 9/9 audit checks, `audit_ok=true`. Primary `m7` tier geomeans:
runtime 0.6957 (n=5), native 13.9620 (n=2), integrated 1.6670 (n=16),
end-to-end 0.4654 (n=1); domain geomeans G 1.6390 (n=7), B 0.4654 (n=1),
A 1.6670 (n=16); no pooled cross-tier headline and no GPU rows. Strict losses
remain interpreter `sum_loop` (S=0.3919), BigInt factorial-50 (0.2423) and the
CPU training step (0.4654); the AOT subprocess row is NYXO-ONLY (7.7329 ms).
The 2x2 controls attribute code vs timing effects separately (all internal
contrasts are never matched verdicts): total `m7`/`m6_frozen` 16 FASTER /
3 SLOWER / 6 NSD (geomean 2.2235); code effect under new timing 12/4/9
(1.4102); code effect under old timing 15/0/10 (1.5599); methodology effects
10/8/7 (1.4254) and 11/2/12 (1.5767). All 36 internal pair rows have
bit-identical fingerprints. Disclosures: the preserved `m6_frozen` binary
re-measured under this campaign as 2 WIN / 15 LOSS / 7 TIE + 1 NYXO-ONLY,
differing materially from the frozen historical Protocol 6.0 campaign
(6/12/6 + 1); shared-host contention (Unity, Wazi Code, Blender installer,
Chrome; no CPU pinning) produced severe block effects, and the methodology
contrast is anomalous on JIT rows. Current files:
`benchmark_protocol_m7.json` (SHA-256
`9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac`),
`AI_BENCHMARK_PROTOCOL_7.md`, `MISSION_7_SCORECARD.md`,
`mission7_manifest.json`, `results/comparison_m7.{json,md}`,
`results/methodology_audit_m7.json`, `results/raw_m7/`, `harness_m7/`,
`run_campaign_m7.py`, `compare_results_m7.py`, and the narrative
`docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`.

**Historical campaign: Protocol 6.0 (Project Eternity).** Frozen
pre-Protocol-7 campaign of the 25 rows after commit `0894692`: official
scorecard **6 NYXO WIN / 12 NYXO LOSS / 6 STATISTICAL TIE / 1 NYXO-ONLY /
0 INVALID**; 307/307 row checks, 9/9 global, 9/9 audit, `audit_ok=true`; the
two `mlp_relu` wins were caused by a disclosed bimodal Python reference
anomaly (0.6-39.3 ms samples) and are **not cited as NYXO performance wins**
(honest non-anomalous record 4/12/6). Files:
`benchmark_protocol_m6.json` (SHA-256
`30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79`),
`AI_BENCHMARK_PROTOCOL_6.md`, `MISSION_6_SCORECARD.md`,
`mission6_manifest.json`, `results/comparison_m6.{json,md}`,
`results/methodology_audit_m6.json`, `results/raw_m6/`,
`run_campaign_m6.py`, `compare_results_m6.py`, and the narrative
`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`. Protocols 2.5, 3.0, 4.0, 5.0
and 6.0 artifacts, raw data and reports remain byte-for-byte untouched.

**Frozen pre-optimization baseline: Protocol 5.0 (Mission 5 — Project
Omega).** 25 rows = 24 matched against executable manual CPython 3.14.7 /
NumPy 2.5.2 / OpenBLAS 0.3.34 references + 1 standalone-AOT row NYXO-ONLY.
Official scorecard: **5 NYXO WIN / 19 NYXO LOSS / 0 STATISTICAL TIE /
1 NYXO-ONLY / 0 INVALID**; 307/307 row checks, 9/9 global, 9/9 audit,
`audit_ok=true`. Files: `benchmark_protocol_m5.json`, `AI_BENCHMARK_PROTOCOL_5.md`,
`MISSION_5_SCORECARD.md`, `mission5_manifest.json`,
`results/comparison_m5.{json,md}`, `results/methodology_audit_m5.json`,
`results/raw_m5/`, and `docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md`.

**Historical campaign: Protocol 4.0 (Mission 4 — Project Apollo)** — 11 rows =
10 matched against executable manual NumPy 2.5.2 / OpenBLAS 0.3.34 float32
references + 1 NYXO-ONLY native AVI-encode row. Official scorecard: **3 NYXO
WIN / 4 NYXO LOSS / 3 STATISTICAL TIE / 1 NYXO-ONLY / 0 INVALID**; 125/125 row
checks, 7/7 global, 7/7 audit, `audit_ok=true`. Files:
`benchmark_protocol_m4.json`, `AI_BENCHMARK_PROTOCOL_4.md`,
`MISSION_4_SCORECARD.md`, `mission4_manifest.json`,
`results/comparison_m4.{json,md}`, `results/methodology_audit_m4.json`,
`results/raw_m4/`, and `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md`.

**Historical campaign: Protocol 3.0 (Mission 3 — Operation Dominance)** — 75
rows = **63 matched** against executable external/manual references (38
carried over from Protocol 2.5 + 25 newly matched) + **12 real OpenCL GPU rows
NYXO-only**. Official Protocol 3.0 scorecard (4 ABBA-interleaved blocks,
independent comparator/auditor): **59 NYXO WIN / 1 NYXO LOSS / 3 STATISTICAL
TIE / 12 NYXO-ONLY / 0 INVALID / 0 NOT YET TESTED**; 75/75 rows validated, 785
checks, 0 failed. Old 38 rows: 36 WIN / 0 LOSS / 2 TIE (all 24 original losses
now wins). New 25 rows: 23 WIN / 1 LOSS / 1 TIE. GPU 12 remain NYXO-only and
are never counted as wins.

- Historical Protocol 3.0 files (preserved byte-for-byte; superseded for new
  measurements by Protocol 6.0): `benchmark_protocol_m3.json` (SHA-256
  `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c`) and
  `AI_BENCHMARK_PROTOCOL_3.md`; outputs `MISSION_3_SCORECARD.md`,
  `mission3_manifest.json`, `results/comparison_m3.json`,
  `results/comparison_m3.md`, `results/methodology_audit_m3.json`,
  `results/raw_m3/`; narrative
  `docs/ai/NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md`.
- Historical Protocol 2.5 artifacts (`benchmark_protocol.json`,
  `AI_BENCHMARK_MANIFEST.json`, `results/raw/run*`,
  `results/nyxo_ai_bench.json`, `results/python_numpy_bench.json`,
  `results/comparison.json`, `results/comparison.md`, and
  `docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md`) remain byte-for-byte
  untouched; Protocol 2.5 measured results are preserved in the clearly
  labelled historical section of `RESULTS.md`.

Historical Protocol 2.5 summary (superseded for new measurements): 75
protocol rows = 63 CPU/NYXO rows [38 matched + 25 NYXO-only] + 12 real OpenCL
GPU rows NYXO-only; 13 wins / 25 losses over 38 matched rows. Protocol 2.4
added the P7 fast-path results (same workloads as 2.3, hybrid packed-panel
quantized matmul description) and four `media.*` multimodal preprocessing
rows; protocol 2.5 added domain F (`F_data_engineering`) with five `data.*`
rows comparing the dependency-free `nyx_data` columnar engine against pandas
3.0.5.

## Protocol 3.0 (Mission 3) summary

| Domain | Rows | Matched | WIN | LOSS | TIE | NYXO-ONLY | Geomean S (matched) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A numerical computing (incl. 12 GPU rows) | 24 | 12 | 11 | 0 | 1 | 12 | 1.577 |
| B ML training | 9 | 9 | 9 | 0 | 0 | 0 | 3.441 |
| C model inference | 16 | 16 | 16 | 0 | 0 | 0 | 5.421 |
| D AI data infrastructure | 15 | 15 | 13 | 1 | 1 | 0 | 1.651 |
| E agents orchestration | 6 | 6 | 5 | 0 | 1 | 0 | 2.029 |
| F data engineering | 5 | 5 | 5 | 0 | 0 | 0 | 2.128 |

Non-wins: `agent.ann.incremental_update_2048x128` **LOSS** (S = 0.0187);
statistical ties `tensor.layernorm.256x512_f32` (S = 1.041),
`agent.vector_index.cosine_2048x128_top10_filtered` (S = 0.971) and
`agent.tool_batch.mock8_sleep2ms_sequential` (S = 0.991). The 25 new matched
rows use manual independent NumPy/stdlib references (not PyTorch,
TensorFlow, JAX, PEFT, FAISS, hnswlib, LangGraph or LangChain, none of which
are installed offline); the original 38 rows keep NumPy/OpenBLAS, ONNX
Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0/zlib and CPython stdlib
references. All NYXO rows are native Rust; the benchmark path links no
external math or inference library.

The `benchmarks/ai/harness` binary is built and run exactly as before; the
Protocol 3.0 campaign additionally uses:
- `python_baseline_m3.py` — protocol-compliant runner for the 38 original
  Python/NumPy/ORT/pandas/Pillow reference rows (warmup/reps/phase fields).
- `python_m3_training.py` — manual independent NumPy references for the 9
  training rows and 2 quantized-model rows.
- `python_m3_agents.py` — manual independent NumPy/stdlib references for the
  14 retriever/agent/tool/ANN/SSE/tool-batch rows.
- `run_campaign_m3.py` — executes 4 ABBA-interleaved blocks (`nyxo`,
  `python`, `python_m3`), writes `results/raw_m3/block{1..4}_*.json` and
  `campaign_run.json`, and sets thread environments per child.
- `compare_results_m3.py` — independent comparator/auditor; validates all
  75 rows, computes pooled medians, seeded bootstrap 95% CIs for S and
  Mann-Whitney U / Welch diagnostics, applies the strict classification
  rules, and writes `comparison_m3.{json,md}`, `methodology_audit_m3.json`,
  `mission3_manifest.json` and `MISSION_3_SCORECARD.md`.

Re-run from the repository root (with `$env:PYTHONUTF8='1'`):

```powershell
cargo build --release --offline -p nyx_ai_bench
python benchmarks/ai/run_campaign_m3.py --raw-dir benchmarks/ai/results/raw_m3
python benchmarks/ai/compare_results_m3.py
```

Never run the harness or Python baselines without `--out` when reproducing
historical artifacts: Protocol 2.5 files must not be overwritten.

## Layout

- `harness/` - Rust benchmark binary (`nyx_ai_bench`) that links the workspace
  crates (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_json`,
  `nyx_aig`, `nyx_media`, `nyx_data`) directly. It has no external
  dependencies and never downloads data; inputs are generated deterministically
  or read from the committed fixtures (`fixtures/image/photo_1024x768.png`,
  `fixtures/audio/tone_10s_16k.wav`, generated by `media_fixtures.py`). The
  data-engineering section (`harness/src/data.rs`) generates its 200,000-row
  CSV and 20,000-row lookup table deterministically in memory on both sides,
  so no large fixture is committed. Every measured iteration is
  timed individually and emitted as `raw_timings_ms` together with a
  `statistics` block (median, mean, std, min, max, distribution-free 95% CI of
  the median) and Windows process memory. It also exports the deterministic
  benchmark checkpoint and the ONNX cross-check fixture:
  `--export-model <dir>`, `--export-onnx <dir>`.
- `python_baseline.py` - Python/NumPy (OpenBLAS) + ONNX Runtime + pandas
  baseline reproducing the same deterministic inputs, weights, float32
  precision, shapes, warmup and per-rep counts for CPU kernels, quantized
  matmul, fused attention, the transformer block, byte-level tokenization,
  stdlib `json` and brute-force vector search, media (Pillow PNG decode, NumPy
  mirror of the bilinear resize formula, NumPy float64 rfft/HTK log-mel, NumPy
  + zlib stored-block PNG encode), data engineering (pandas 3.0.5 `read_csv`,
  boolean-mask filter, `groupby(...).agg`, `sort_values`, `merge`), plus the
  ONNX Runtime model reference (forward, prefill, decode/KV-cache, greedy
  generation). `--only numeric,quant,attention,tokenizer,json,vector,models,
  media,data` selects sections.
- `onnx_graph.py` - hand-written protobuf encoder + independent Safetensors
  reader building a CausalLM ONNX graph (IR 7, opset 17: dynamic `[B,S]`
  `input_ids`, scalar `past_len`, per-layer `past_k_i`/`past_v_i` ->
  `logits`, `present_k_i`/`present_v_i`) from `results/model_export/`, and the
  `OnnxCausalLM` wrapper that executes it with ONNX Runtime 1.30.0
  (`CPUExecutionProvider`). Used for all `model.*` and `model.engine.*`
  matched rows; never used by NYXO itself.
- `benchmark_protocol_m7.json` / `AI_BENCHMARK_PROTOCOL_7.md` - current frozen
  Protocol 7.0 (Mission 7): 25 inherited `m5.*` rows, 24 matched against the
  pinned `python_baseline_m5.py` reference + 1 AOT row NYXO-ONLY, five-side
  2x2+reference design, disclosed timing-methodology revision, side
  contrasts/decomposition and host-contention disclosure. `harness_m7/` is
  the new timing harness; `run_campaign_m7.py` runs 20 steps into
  `results/raw_m7/`; `compare_results_m7.py` audits and writes
  `results/comparison_m7.{json,md}`, `results/methodology_audit_m7.json`,
  `mission7_manifest.json` and `MISSION_7_SCORECARD.md`.
- `benchmark_protocol_m6.json` / `AI_BENCHMARK_PROTOCOL_6.md` - historical
  frozen Protocol 6.0 (Project Eternity): 25 inherited `m5.*` rows, 24
  matched against the pinned `python_baseline_m5.py` reference + 1 AOT row
  NYXO-ONLY, strict classification, pair deltas, contamination/rerun
  disclosure. `run_campaign_m6.py` runs 4 ABBA blocks into `results/raw_m6/`;
  `compare_results_m6.py` audits and writes `results/comparison_m6.{json,md}`,
  `results/methodology_audit_m6.json`, `mission6_manifest.json` and
  `MISSION_6_SCORECARD.md`.
- `benchmark_protocol_m5.json` / `AI_BENCHMARK_PROTOCOL_5.md` - frozen
  Protocol 5.0 (Mission 5) pre-optimization baseline (25 rows, 5 WIN / 19 LOSS
  / 0 TIE + 1 NYXO-ONLY), with `harness/src/m5.rs`, `python_baseline_m5.py`,
  `run_campaign_m5.py`, `compare_results_m5.py`, `results/raw_m5/`,
  `MISSION_5_SCORECARD.md` and `results/comparison_m5.{json,md}`.
- `benchmark_protocol_m4.json` / `AI_BENCHMARK_PROTOCOL_4.md` - historical
  Protocol 4.0 (Mission 4), with `MISSION_4_SCORECARD.md`,
  `mission4_manifest.json`, `results/comparison_m4.{json,md}`,
  `results/methodology_audit_m4.json`, `results/raw_m4/` and
  `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md`.
- `benchmark_protocol.json` - static per-benchmark protocol (version 2.5, 75
  rows): ID, domain, workload, framework, backend, dims, dtype, precision,
  batch, algorithm, thread policy, warmup, reps, expected output, per-row
  tolerance/self_check and memory estimate.
- `compare_results.py` - merges three independent runs per harness by pooling
  all raw per-rep timings (`n = 3 x reps` per row: 90 typical, 1,200 for the
  400-rep ANN search rows, 360 for 120-rep rows, 30 for 10-rep rows, 15 for
  5-rep rows), verifies numerical equivalence from the protocol row
  (fingerprint tolerance, generated token ids + `finish_reason`, top-1 ids,
  byte counts, table shape/schema/CSV hash/head-tail ids, throughput
  consistency, NYXO-only `self_check` bounds + `self_verified`), computes
  `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO`, `R_throughput = P_NYXO / P_ref`,
  Mann-Whitney U and Welch tests, and writes:
  - `results/nyxo_ai_bench.json` and `results/python_numpy_bench.json` (pooled)
  - `results/comparison.md` and `results/comparison.json`
  - `AI_BENCHMARK_MANIFEST.json` (protocol + measured data + raw timings +
    statistics + checksums + memory + compiler/hardware/ONNX Runtime/pandas
    config; manifest 2.5, 75 IDs: 63 CPU/NYXO + 12 real GPU rows)
  It exits non-zero if any verification, self-check, missing-reference or
  manifest coverage check fails. All 14 protocol-declared self-checks (4 P5
  training, 2 quantized model, 8 P6) are enforced.
- `media_fixtures.py` - generates the P8 multimodal test fixtures, expected
  values and large benchmark fixtures with Pillow 12.3.0 + NumPy 2.5.2:
  `crates/nyx_media/tests/fixtures/{*.png,*.bmp,*.ppm,*.pgm,*.wav,*.raw,expected.json}`
  and `fixtures/{image,audio}/`.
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
- `RESULTS.md` - Protocol 3.0 results (historical, superseded for new
  measurements by Protocol 6.0; with per-domain summaries A-F, never combined,
  wins/losses/ties, NYXO-only rows, environment, methodology and limitations),
  followed by the preserved, clearly labelled historical protocol-2.5 results.
- `AI_BENCHMARK_PROTOCOL_3.md` and `benchmark_protocol_m3.json` - historical
  Protocol 3.0 specification and machine-readable 75-row protocol.
- `compare_results_m3.py`, `run_campaign_m3.py`, `python_baseline_m3.py`,
  `python_m3_training.py`, `python_m3_agents.py` - Protocol 3.0 campaign
  runner, manual independent references and independent comparator/auditor.
- `MISSION_3_SCORECARD.md` / `mission3_manifest.json` - official Protocol 3.0
  scorecard and 75-row manifest (all required fields, raw timings, pooled
  medians, CIs, p-values, classification).
- `results/raw_m3/` - 4 ABBA blocks (`block{1..4}_{nyxo,python,python_m3}.json`),
  `campaign_run.json` and per-step logs.
- `results/comparison_m3.json` / `comparison_m3.md` /
  `results/methodology_audit_m3.json` - protocol 3.0 comparison output and
  independent methodology audit (75/75 rows, 785 checks, 0 failed).

Items below describing which rows are matched or NYXO-only reflect the
historical Protocol 2.5 campaign; Protocol 3.0 promotes the 25 CPU NYXO-only
rows to matched external/manual comparisons and keeps only the 12 GPU rows
NYXO-only.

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

# Three independent runs per harness. The protocol-2.5 artifacts were
# produced interleaved within one window (NYXO run i, then Python run i;
# protocol 2.3/2.4 artifacts used three NYXO runs then three Python runs).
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
section (available as 1.30.0 on this host); `pandas` for the `data` section
(3.0.5 on this host); Pillow for the media fixtures. Single-section runs of
the Rust harness are available with `--only numeric`, `--only gpu`,
`--only models`, `--only train`, `--only agents`, `--only media` or
`--only data`.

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
- **F data engineering** (`data` section, protocol 2.5, 5 matched rows vs
  pandas 3.0.5): both harnesses generate the identical 200,000-row, 7-column
  CSV in memory (`id,cat,region,amount,qty,active,note`, 8,176,974 bytes,
  FNV-1a 64 `19393221b43a1c3b`) and the identical 20,000-row lookup table
  (`id,bucket,weight`). Rows: `data.csv.read_200k_rows` (RFC 4180 typed parse;
  1 warmup/5 reps), `data.filter_200k_rows` (`amount > 500.0 AND active ==
  true`, 66,673 rows; 2/15), `data.group_sum_200k_rows` (group by `cat`, 8
  groups, `sum(amount)`, `sum(qty)`, `count(note)`; 2/15),
  `data.sort_200k_rows` (`amount DESC, id ASC`, 200,000 rows; 2/10) and
  `data.join_inner_200k_20k` (inner join on `id`, 20,000 rows x 9 columns;
  2/10). NYXO uses `nyx_data` (single-threaded); Python uses `pd.read_csv`,
  boolean masks, `groupby(...).agg`, `sort_values(..., kind="mergesort")` and
  `merge(...)`. Parse/build is excluded from the four derived-operation rows
  on both sides. Every row checks the table fingerprint (rel 1e-9 + abs
  1e-5; group-by rel 1e-7 + abs 1e-6) plus exact `rows`, `cols`, `out_rows`,
  `out_cols`, `column_types`, `csv_bytes`, `csv_fnv1a` (read) and
  order-sensitive `head_ids`/`tail_ids`.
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
  rows compare exact `generated_token_ids` and `finish_reason`; media decode
  and resize require exact fingerprints, log-mel uses 1e-3 rel + 1e-2 abs and
  PNG encode uses 1e-3 rel; data rows use table fingerprints at 1e-9/1e-5
  (group-by 1e-7/1e-6) plus exact schema, shape, CSV hash and head/tail ids).
  All 38 matched rows pass and fingerprints are deterministic across the three
  runs. Protocol 2.5 losses are reported as measured: media PNG decode
  S = 0.321, log-mel 0.307, PNG encode 0.388 (resize win 3.751); data filter
  0.732, sort 0.984 (close, p = 0.5201), inner join 0.306 (CSV read win 2.731,
  group-by win 1.864).
- NumPy uses OpenBLAS 0.3.34 with `OPENBLAS_NUM_THREADS=8`; the dependency-free
  NYXO Rust engine uses runtime-selected AVX1 kernels (no AVX2/FMA on this
  host), scalar fallbacks and a persistent thread pool (`NYXO_NUM_THREADS`
  unset -> 8 threads on this host).
- Quantized matmul rows are not equal-work comparisons (fused dequantize per
  call vs pre-dequantized SGEMM); the fused attention row compares against a
  materialised reference and is not a FlashAttention claim. Both asymmetries
  are recorded in the protocol and comparison notes.
- Data-engineering rows compare NYXO `nyx_data` (dependency-free, pure Rust,
  single-threaded) against pandas 3.0.5 (C CSV tokenizer, Cython group-by,
  NumPy stable sort/argsort and hash merge) on identical in-memory inputs.
  Parse/build of the 200,000-row table is excluded from the filter, group-by,
  sort and join rows on both sides; the read row parses the identical
  8,176,974-byte CSV string from memory. Table fingerprints are verified with
  the per-row tolerances, and exact schema/shape/CSV-hash/head-tail-id checks
  are additional PASS conditions. Polars, PyArrow and DuckDB are not installed
  offline, so pandas is the only data-engine reference.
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
