# NYXO AI Benchmark Protocol 4.0 — Mission 4: AI-First Language Completion

Status: **frozen for the Mission 4 campaign** (`benchmark_protocol_m4.json`, protocol_version `4.0`, SHA-256 `559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40`).
Supersedes Protocol 3.0 for new Mission 4 measurements only. Protocol 2.5 and Protocol 3.0 files, raw data, manifests, scorecards and reports remain byte-for-byte untouched and authoritative for their own rows.

- Machine-readable protocol: `benchmarks/ai/benchmark_protocol_m4.json` (authoritative for every row's dims, tolerance, self-check and validation object).
- Historical protocol (must not change): `benchmarks/ai/benchmark_protocol.json` (Protocol 2.5, SHA-256 `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e`).
- Historical protocol (must not change): `benchmarks/ai/benchmark_protocol_m3.json` (Protocol 3.0, SHA-256 `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c`).
- Protocol 4.0 writes only new `*_m4` artifacts: `benchmarks/ai/results/raw_m4/` (8 block files, logs, `campaign_run.json`), `results/comparison_m4.json`, `results/comparison_m4.md`, `results/methodology_audit_m4.json`, `mission4_manifest.json`, `MISSION_4_SCORECARD.md` and this document. Protocol 2.5/3.0 tooling and outputs are neither imported for mutation nor rewritten.

## 1. Scope and row partition

11 new Mission 4 rows covering the new AI-first stdlib stack: BatchNorm1d, label-smoothed cross-entropy, multi-head and grouped-query attention, the pre-norm TransformerBlock, LoRA-adapted Linear and the native AVI video encoder.

| Domain | Rows | Matched | NYXO-only |
|---|---:|---:|---:|
| `A_numerical_computing` | 8 | 8 | 0 |
| `B_machine_learning_training` | 2 | 2 | 0 |
| `D_ai_data_infrastructure` | 1 | 0 | 1 (AVI encode) |
| **Total** | **11** | **10** | **1** |

| Tier | Rows | Purpose |
|---|---:|---|
| `native` | 2 | Direct call into a native NYXO kernel or codec with no autograd graph or module orchestration: `m4.native.batch_norm_forward` (matched) and `m4.video.avi_encode` (NYXO-only). |
| `integrated` | 7 | NYXO integrated AI stdlib path (`nyx_nn` layer/loss/attention/block/LoRA, autograd-aware where applicable): `m4.bn1d.forward_train`, `m4.ce.label_smoothing.forward`, `m4.ce.label_smoothing.backward`, `m4.mha.forward`, `m4.gqa.forward`, `m4.block.forward`, `m4.lora.linear_forward`. |
| `end-to-end` | 2 | Complete sequential training step (zero_grad → forward → loss → reverse-mode backward → optimizer step): `m4.bn1d.train_step`, `m4.block.train_step`. |
| direct (reference side only) | 10 | External execution of manual NumPy 2.5.2 float32 reference code on the same host. This is **not** a NYXO tier and its results are reported in a separate table, never credited to NYXO. |

Row-index map (authoritative order in `benchmark_protocol_m4.json`):

| Index | ID | Domain | Category | Tier | Reference |
|---:|---|---|---|---|---|
| 0 | `m4.native.batch_norm_forward.b128x64_f32` | A | ml_layers | native | manual NumPy `bn_forward_np` |
| 1 | `m4.bn1d.forward_train.b128x64_f32` | A | ml_layers | integrated | manual NumPy `bn_forward_np` |
| 2 | `m4.bn1d.train_step.b128x64_f32` | B | ml_train | end-to-end | manual NumPy `make_bn_step` |
| 3 | `m4.ce.label_smoothing.forward.b64x1000_f32` | A | ml_loss | integrated | manual NumPy `smoothed_ce_forward` |
| 4 | `m4.ce.label_smoothing.backward.b64x1000_f32` | A | ml_loss | integrated | manual NumPy `smoothed_ce_backward` |
| 5 | `m4.mha.forward.b2x64x256_h8_f32` | A | ml_layers | integrated | manual NumPy `attention_fwd` (kv_heads=8) |
| 6 | `m4.gqa.forward.b2x64x256_h8_kv2_f32` | A | ml_layers | integrated | manual NumPy `attention_fwd` (kv_heads=2) |
| 7 | `m4.block.forward.b2x32x128_h4_kv2_f32` | A | ml_layers | integrated | manual NumPy `block_fwd` |
| 8 | `m4.block.train_step.b2x32x128_h4_kv2_f32` | B | ml_train | end-to-end | manual NumPy `make_block_train_step` |
| 9 | `m4.lora.linear_forward.b64x256_to512_r8_f32` | A | ml_layers | integrated | manual NumPy `make_lora_forward` |
| 10 | `m4.video.avi_encode.4x320x240_rgb24` | D | media_video | native | **none** (NYXO-only) |

The exact per-row metadata (`workload`, `framework_nyxo`, `framework_reference`, `backend_reference`, `framework_reference_note`, `algorithm`, `dims`, `dtype`, `precision`, `batch`, `threads_nyxo`, `threads_reference`, `warmup`, `reps`, `expected_output`, `tolerance`, `memory_bytes_estimate`, `reference_available`, `reference_suite`, `reference_source`, `reference_attribution`, `validation`) lives in the JSON protocol and is copied into the 11-row manifest (`mission4_manifest.json`).

### Reference attribution and blocked external references

- **Native NYXO**: every NYXO row runs native Rust code from this repository (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_media`). No external BLAS, CUDA, ONNX Runtime, Python library or NumPy is called inside NYXO rows.
- **Integrated external libraries inside NYXO**: none in the benchmark path. The tier name refers to NYXO's own integrated AI stdlib layers, not external libraries.
- **Direct external reference (reference side only)**: NumPy 2.5.2 / OpenBLAS 0.3.34 through independent manual float32 reference implementations authored for this protocol in `benchmarks/ai/python_baseline_m4.py`. This is the strongest executable equivalent available offline on this host.
- Manual NumPy reference code is **never** described as PyTorch, TensorFlow, JAX, PEFT, OpenCV or ffmpeg results. The following are **not installed** on this host and no claim is made about them:

| Blocked external reference | Status | Affected rows |
|---|---|---|
| PyTorch | not installed (offline) | all layer/training rows (strongest DL framework equivalent unavailable) |
| TensorFlow, JAX | not installed | all layer/training rows |
| PEFT / Hugging Face transformers | not installed | `m4.lora.linear_forward`, fine-tuning equivalence |
| OpenCV / PyAV / ffmpeg / imageio-ffmpeg | not installed; no C/C++ compiler to build a codec wrapper | `m4.video.avi_encode` (therefore NYXO-ONLY) |
| CUDA toolkit / nvcc / usable CUDA GPU | not installed; GT 730 compute capability 2.1 unusable; CUDA not compiled into NYXO | no GPU rows in Protocol 4.0 |
| PyTorch-class end-to-end workflow baseline | not installed; manual NumPy workflow equivalents are not a drop-in four-line framework baseline | supplementary workflow timings are NYXO-only and outside matched classification |

No external-library performance is ever attributed to NYXO-native code.

## 2. Hardware and execution environment

Measured on one physical shared Windows workstation (no CPU pinning, no VM isolation; background load from the shared host cannot be removed):

| Field | Value |
|---|---|
| Host | single physical Windows workstation (shared; background load possible) |
| OS | Microsoft Windows 10 Pro 10.0.19045 (x86_64) |
| CPU | Intel Core i7-3770 @ 3.40 GHz, 4 cores / 8 logical CPUs |
| CPU ISA | SSE2, SSE4.1, SSE4.2, AVX = true; AVX2 = false; FMA = false; NEON = false |
| RAM | 17,133,076,480 bytes (≈15.96 GiB) |
| GPU (not used by Protocol 4.0 rows) | NVIDIA GeForce GT 730, capability 2.1, OpenCL 1.1 CUDA 9.1.84, 2 compute units, 4096 MiB global, 49,152 B local; **CUDA not available** (no CUDA kernels compiled into this build) |
| Target triple | `x86_64-pc-windows-gnu` |
| Cargo target dir | `E:\nyxo-target` (external target directory; no source effect) |

Both sides in every matched row run on the same host, OS, logical CPUs (8) and identical deterministic inputs within the same campaign block. No GPU rows are claimed in Protocol 4.0.

## 3. Software, backend and compiler configuration

| Component | Version / configuration |
|---|---|
| NYXO harness | `nyx_ai_bench` 0.1.0 (`benchmarks/ai/harness`), release build including `m4.rs` |
| Rust | `rustc 1.101.0 (4fe83d837, 2026-12-22)`, LLVM 23.1.8; `cargo 1.101.0 (6b5fa4792, 2026-12-16)` |
| Build profile | workspace release profile: `opt-level=3`, `lto="thin"`, `codegen-units=1`, `debug-assertions=false`, `overflow-checks=false`; `RUSTFLAGS` unset |
| NYXO CPU backend | native `nyx_tensor` kernels (runtime CPUID dispatch: AVX1 + scalar fallback on this host), persistent thread pool; no external BLAS/MKL/OpenBLAS linked |
| NYXO AI stdlib | `nyx_nn` BatchNorm1d, label-smoothed cross-entropy, MultiHeadAttention (MHA/GQA), TransformerBlock (RMSNorm + GQA + SwiGLU), LoRA Linear, SGD/AdamW; `nyx_autograd` reverse-mode tape; `nyx_media` AVI encoder/decoder |
| Python | CPython 3.14.7, no `-O` |
| NumPy / BLAS | NumPy 2.5.2; `scipy-openblas 0.3.34.0.0` (OpenBLAS 0.3.34.0.0, USE64BITINT, DYNAMIC_ARCH, NO_AFFINITY, Haswell, MAX_THREADS=24) |
| Other Python packages | onnxruntime 1.30.0, pandas 3.0.5, Pillow 12.3.0 (not used by the Protocol 4.0 m4 rows) |
| Absent offline | torch, tensorflow, jax, peft, transformers, onnx, faiss-cpu/gpu, hnswlib, langgraph, langchain, llama.cpp, cupy, pyopencl, scipy; OpenCV/PyAV/ffmpeg; no C/C++ compiler, CUDA toolkit or OpenCL SDK |

Reproduction commands (PowerShell, repo root):

```powershell
$env:CARGO_TARGET_DIR = 'E:\nyxo-target'
cargo build --release --offline -p nyx_ai_bench

$env:PYTHONUTF8 = '1'
python benchmarks\ai\run_campaign_m4.py --pause-between-blocks 2 --pause-between-steps 0.3
python benchmarks\ai\compare_results_m4.py
```

`run_campaign_m4.py` records the harness SHA-256 and byte size, every child exit code and the SHA-256 of every raw block file plus source hashes of the protocol, harness sources, Python reference and campaign runner in `benchmarks/ai/results/raw_m4/campaign_run.json`. `compare_results_m4.py` independently re-validates all raw files and exits non-zero if any global, per-row, classification or audit check fails.

## 4. Threading policy

- **NYXO**: `NYXO_NUM_THREADS` if set, otherwise logical CPUs (8 on this host). Matrix multiplies run on the `nyx_tensor` CPU thread pool with runtime AVX1/scalar dispatch; elementwise/reduction loops are serial or row-parallel as implemented. `NYXO_NUM_THREADS`, `RUSTFLAGS`, `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` are removed from the NYXO child process environment during the campaign.
- **Python reference**: `OPENBLAS_NUM_THREADS=8` and `OMP_NUM_THREADS=8` for every child; NumPy elementwise/reduction kernels are single-threaded, SGEMM uses OpenBLAS with 8 threads. `PYTHONUTF8=1` for every process. Bytecode caches are warmed before runs.
- Each row records `threads_nyxo` and `threads_reference` in the protocol and manifest (`null` for the NYXO-only AVI row's reference).

## 5. Timer, warm-up, repetitions and input generation

- **Clock**: monotonic wall clock, `std::time::Instant::now()` in Rust and `time.perf_counter()` in Python, per repetition; values stored in milliseconds rounded to 4 decimals.
- **Warm-up**: per-row warm-up declared in the protocol (3 unmeasured iterations for BatchNorm, CE, LoRA rows; 2 for attention/block rows and AVI; 3 or 2 warm-up training steps for the sequential training-step rows); warm-up is excluded from statistics.
- **Reps**: 30 measured repetitions per row per process; with 4 ABBA blocks this gives 120 pooled samples per side for every matched row (≥101 satisfied for close comparisons). Alternating process order is `block1: NYXO → Python`, `block2: Python → NYXO`, `block3: NYXO → Python`, `block4: Python → NYXO`, with pauses between steps (0.3 s) and blocks (2 s).
- **In-process scope**: NYXO rows time only the in-process workload region (no CLI startup, no dataset loading, no file I/O; the AVI row returns the encoded byte stream in memory). Python rows time the equivalent in-process NumPy workload.
- **Training-step scope**: for `m4.bn1d.train_step` and `m4.block.train_step` each measured sample is one complete sequential step (`zero_grad`, forward, loss, backward, optimizer update) after the declared warm-up steps; all 4 blocks start from identical deterministic initial parameters and data. `loss_first_measured` and `loss_last_measured` record the first and last measured step losses.
- **Deterministic inputs (row-wise decorrelated)**: `common.rs::det_f32` has period 2048 along the flat index. For the wider Mission 4 shapes that would repeat every 8th row of a `[256,256]` matrix and every 8th token of a `[2,64,256]` activation, collapsing attention heads. Protocol 4.0 therefore uses row-wise generation shared bit-for-bit by `m4.rs::det_m4` / `det_m4_scaled` and `python_baseline_m4.py::_det_rows`: for each row `r` along the last dimension (length `W`), values are `det_f32(seed + r*7919, W, scale)` plus an optional constant `add`, where 7919 is the 1000th prime. Seeds, scales and adds are declared in the harness and reference source, and every input matrix is identical on both sides.

## 6. Metrics and ratio definitions

- `T_NYXO` / `T_ref`: pooled median of the 120 per-rep wall times (ms) for the NYXO implementation and the direct NumPy reference.
- `R_t = T_NYXO / T_ref` (`< 1` means NYXO faster); `S = T_ref / T_NYXO` (`> 1` means NYXO faster). `S_exact` is unrounded.
- `rate = 1000 / median_ms` in `ops/s` (forward/backward/layer rows) or `steps/s` (training-step rows). AVI rate is `encoded_bytes / median_ms / 1000` in `MB/s (AVI output)` using `encoded_bytes = 921928` for the recorded input.
- `P_NYXO`, `P_ref`: throughputs in the row's `rate_unit`; `R_throughput = P_NYXO / P_ref`, which equals `S` for identical work definitions and is checked against `1/R_t` within 1e-3 relative.
- `gflops = flops_per_iter * rate / 1e9` where `flops_per_iter` is declared per row (AVI row has no FLOP model: `null`).
- `total_ms = sum(raw_timings_ms)`; `per_iter_ms` is the median raw sample; `statistics` includes n, median, mean, std, min, max, CI95 of the median via order statistics (`compare_results.py::describe_samples`, reused unchanged).
- Ratios and verdicts are computed per row and never pooled across tiers. No single cross-tier headline is produced.

## 7. Statistical methods and classification

- **Pooling**: 4 ABBA blocks × 30 reps = 120 per-rep samples per side per matched row; medians of pooled samples are the primary location statistic. Samples are never trimmed or winsorised.
- **Bootstrap CI for S**: 2,000 resamples per side with replacement, independent across sides; seed = first 64 bits of SHA-256(row id) interpreted big-endian as uint64 for `numpy.random.default_rng`; per-resample statistic `median(T_ref*) / median(T_NYXO*)`; 95% percentile CI by linear interpolation (`numpy.percentile(..., [2.5, 97.5], method="linear")`). This replicates Protocol 3.0's method exactly.
- **Mann-Whitney U**: two-sided, tie- and continuity-corrected normal approximation on pooled samples, via the untouched `compare_results.py::mann_whitney` helper (primary significance test, alpha = 0.01).
- **Welch t**: two-sided Welch statistic with normal-approximation p, via `compare_results.py::welch_test` (diagnostic only, reported alongside).
- **Strict classification precedence**:
  1. `NOT YET TESTED` — no measured data.
  2. `INVALID` — measured data exists but any validation/audit check fails.
  3. `NYXO-ONLY` — `reference_available=false` and NYXO-only self-check passes (never a win or loss).
  4. Matched rows with all checks passing:
     - `NYXO WIN` iff `S > 1.0` **and** bootstrap CI low(S) > 1.0 **and** Mann-Whitney p < 0.01;
     - `NYXO LOSS` iff `S < 1.0` **and** bootstrap CI high(S) < 1.0 **and** Mann-Whitney p < 0.01;
     - `STATISTICAL TIE` otherwise (including CI spanning 1.0 or p ≥ 0.01).
- Ties are never promoted to wins or losses. Summary tables list WIN / LOSS / TIE / NYXO-ONLY / INVALID / NOT YET TESTED separately per tier and per domain; geomean S is shown only as context for verified matched rows with its n, never as a cross-tier headline.
- `close_comparison` flag is set when `0.95 ≤ S ≤ 1.05`; such rows have 120 pooled reps per side (≥101 requirement).

## 8. Correctness policy and tolerances

Every matched row must pass output correctness checks before its timing is eligible for any WIN or LOSS classification; a failure forces `INVALID`. `compare_results_m4.py` independently enforces:

- **Numeric-fingerprint rows (0, 1, 3, 4, 5, 6, 7, 9)**: float64 reduction fingerprint `(numel, first, sum, abs_sum)`; `numel` exact per protocol; `|diff| ≤ 2e-4 * max(1, |nyxo|, |ref|) + 1e-5` on `first`, `sum`, `abs_sum`; fingerprints constant across all 4 blocks on both sides. Declared numeric extra `loss_value` (row 4) must match within 1e-4. No undeclared extras allowed.
- **Training-step rows (2, 8)**: no output fingerprint (stateful sequential steps, Protocol 3.0 precedent). `parameters` identical across blocks and sides and equal to protocol count (128 for BatchNorm1d, 147,712 for TransformerBlock); `loss_decreased == true` and `loss_last_measured < loss_first_measured` on both sides; `loss_first_measured` and `loss_last_measured` match across sides within 1e-4; deterministic extras constant across 4 blocks.
- **NYXO-only AVI row (10)**: `roundtrip_verified == true` (decode(encode(video)) reproduces all 4 frames, 320×240, RGB24, fps within 0.01); `encoded_bytes = 921928`; extras `{encoded_bytes: 921928, frames: 4, width: 320, height: 240, fps: 30.0, roundtrip_verified: true}`; deterministic byte fingerprint `numel=921928` constant across 4 blocks. Never classified WIN or LOSS.
- **Determinism and schema**: deterministic fields (`name`, `category`, `shape`, `dtype`, `warmup`, `iters`, `rate_unit`) identical across blocks and matched sides; non-timing extras deterministic across blocks.
- **Arithmetic audit**: 30 samples per block; all raw samples finite and positive; all numeric values finite; `total_ms`, `per_iter_ms`, `rate`, `statistics` recomputed from raw samples and matched; `flops_per_iter` constant and equal to the declared work model; `gflops` consistent; `rate_unit` equal across sides.
- **Campaign and immutability audit**: raw suite/protocol identifiers and row sets/order equal the protocol; 4 NYXO + 4 Python blocks; block-level source/harness/raw SHA-256 hashes in `campaign_run.json` match disk and current sources; Protocol 2.5 and Protocol 3.0 protocol SHA-256 hashes unchanged; all per-row classifications recomputed from metrics.

## 9. Campaign, validation and audit artifacts

- `benchmarks/ai/run_campaign_m4.py`: executes the 4 ABBA blocks sequentially (one process at a time, modest load), writing `benchmarks/ai/results/raw_m4/block{1..4}_nyxo.json`, `block{1..4}_python_m4.json`, `logs/` and `campaign_run.json`.
- `benchmarks/ai/compare_results_m4.py`: validates every raw row and audit invariant, computes pooled statistics, bootstrap CIs, Mann-Whitney/Welch tests and strict verdicts, then writes `results/comparison_m4.json`, `results/comparison_m4.md`, `mission4_manifest.json`, `MISSION_4_SCORECARD.md` and finally `results/methodology_audit_m4.json`. Exit status is non-zero on any validation, classification or audit failure. `methodology_audit_m4.json` records SHA-256 hashes of the protocol, all raw block files, campaign record, source files and the four generated artifacts (the audit file cannot hash itself).
- Tier and domain summaries are generated from the same in-memory validated data as the row tables; the direct reference side is tabulated separately.

## 10. Resolved Protocol 4.0 campaign summary

The frozen protocol campaign ran on 2026-12-29 (started 10:58:21 UTC, finished 10:58:39 UTC) with all 11 rows passing validation (125/125 row checks, 7/7 global checks, 7/7 protocol audit checks; `audit_ok=true`). Authoritative ledgers: `MISSION_4_SCORECARD.md`, `results/comparison_m4.json`, `mission4_manifest.json`, `results/methodology_audit_m4.json`.

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (matched verified, n) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| native | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.6736 (n=1) |
| integrated | 7 | 7 | 0 | 3 | 2 | 2 | 0 | 0.9450 (n=7) |
| end-to-end | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 0.5414 (n=2) |

| Row | Verdict | T_NYXO ms | T_ref ms | S | Bootstrap 95% CI S | MW p |
|---|---|---:|---:|---:|---|---:|
| 0 `m4.native.batch_norm_forward` | NYXO LOSS | 0.1838 | 0.1238 | 0.6736 | [0.667, 0.680] | <1e-4 |
| 1 `m4.bn1d.forward_train` | NYXO LOSS | 0.2301 | 0.1230 | 0.5347 | [0.532, 0.537] | <1e-4 |
| 2 `m4.bn1d.train_step` | NYXO LOSS | 0.6753 | 0.1944 | 0.2879 | [0.284, 0.291] | <1e-4 |
| 3 `m4.ce.label_smoothing.forward` | NYXO WIN | 0.9016 | 0.9131 | 1.0127 | [1.002, 1.028] | 0.0047 |
| 4 `m4.ce.label_smoothing.backward` | NYXO LOSS | 3.5310 | 1.6863 | 0.4776 | [0.471, 0.484] | <1e-4 |
| 5 `m4.mha.forward` | STATISTICAL TIE | 3.6466 | 3.6296 | 0.9954 | [0.980, 1.007] | 0.4621 |
| 6 `m4.gqa.forward` | NYXO WIN | 3.0606 | 3.6845 | 1.2038 | [1.173, 1.234] | <1e-4 |
| 7 `m4.block.forward` | NYXO WIN | 1.8678 | 4.5096 | 2.4144 | [1.225, 3.152] | 0.0032 |
| 8 `m4.block.train_step` | STATISTICAL TIE | 6.0422 | 6.1507 | 1.0180 | [1.001, 1.030] | 0.0194 |
| 9 `m4.lora.linear_forward` | STATISTICAL TIE | 0.7886 | 0.7096 | 0.8998 | [0.882, 0.944] | 0.0193 |
| 10 `m4.video.avi_encode` | NYXO-ONLY | 1.2667 | — | — | — | — |

Interpretation notes:

- Row 8 has `S > 1` and bootstrap CI low > 1, but Mann-Whitney p = 0.0194 ≥ 0.01, so it is a **STATISTICAL TIE** under the strict rule. Row 9 has S < 1 and CI high < 1, but p = 0.0193 ≥ 0.01, so it is also a **STATISTICAL TIE**.
- Row 7's point estimate (S = 2.41) is large, but the reference side exhibited host-load/thread-scheduling spikes (max 39.6 ms vs median 4.51 ms), producing a wide bootstrap CI [1.225, 3.152]. The strict rule is satisfied, and the row is reported as a WIN with that wide CI intact; no outlier trimming was performed.
- Row 10 is NYXO-ONLY because no external codec exists on this host; its 727.8 MB/s is encoded AVI bytes per second at T = 1.2667 ms (921,928 bytes), roundtrip-verified, and is never counted as a win or loss.
- These results are specific to this shared host, host load and campaign window; they carry no claim about other hardware, BLAS builds or GPU backends.

## 11. What changed from Protocol 3.0

- New focused 11-row protocol for Mission 4 AI stdlib and media capabilities; Protocol 3.0's 75 rows are not re-run or re-labelled and remain authoritative in their own artifacts.
- New tiers explicitly labelled `native` (2), `integrated` (7), `end-to-end` (2), with the direct NumPy reference side kept as a separate non-NYXO table; no cross-tier pooled score.
- Row-wise decorrelated deterministic inputs (`det_m4`) replacing flat `det_f32` indexing for the new Mission 4 shapes.
- Training-step rows retain Protocol 3.0's precedent (no fingerprint; parameter count, monotone loss decrease and cross-side first/last loss match within 1e-4).
- AVI row is self-checked (roundtrip + deterministic byte fingerprint) and NYXO-ONLY; no external codec reference exists offline.
- All other methodology elements are preserved unchanged: 30 reps × 4 ABBA blocks, 2,000-resample seeded bootstrap (same seed rule and percentile method), Mann-Whitney U at alpha = 0.01, strict ties-never-win classification, no outlier trimming, arithmetic/statistics recomputation and explicit validation failure → INVALID.

## 12. Limitations

- Hardware is a shared 2012-era 4-core/8-thread CPU (AVX1 only, no AVX2/FMA, no usable CUDA GPU); results reflect this host only.
- PyTorch, TensorFlow, JAX, PEFT, OpenCV/ffmpeg and other external frameworks are absent offline; the matched reference is manual NumPy float32 code authored for this protocol, and no comparison against those frameworks is claimed. PyTorch/Hugging Face PEFT would likely be stronger baselines for the LoRA and training rows.
- Integrated-tier NYXO rows include real stdlib call path work (shape validation, running-stat/autograd bookkeeping) while manual NumPy references implement equivalent forward math without those semantics; native and end-to-end rows provide the kernel-level and full-step context.
- Forward and training-step reference rows showed occasional large positive timing spikes under shared-host load (e.g. reference max 39.6 ms on row 7, 13.0 ms on row 6, 30.9 ms on row 8, 22.9 ms on row 9); medians and bootstrap CIs are reported untrimmed and reflect this variance.
- No external video codec exists, so AVI encode is a self-checked NYXO-only measurement and cannot be compared to a codec baseline.
- Whole-workflow examples A–F are supplementary NYXO end-to-end checks in `examples/ai/mission4/`, excluded from matched benchmark classification.
