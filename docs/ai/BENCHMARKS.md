# AI benchmark methodology

The permanent suite is [`benchmarks/ai/`](../../benchmarks/ai/README.md).
Current **Protocol 7.0 (Mission 7)** measured numbers for the reference host
are in `benchmarks/ai/results/comparison_m7.md` / `.json`,
`benchmarks/ai/MISSION_7_SCORECARD.md` and
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md`. Protocol 6.0 (Project Eternity) is
frozen history (`comparison_m6.md` / `.json`, `MISSION_6_SCORECARD.md`);
Protocol 5.0 remains the frozen pre-optimization baseline (`comparison_m5.md` /
`.json`, `MISSION_5_SCORECARD.md`); Protocol 4.0 numbers remain in
`benchmarks/ai/results/comparison_m4.md` / `.json` and
`benchmarks/ai/MISSION_4_SCORECARD.md`, and historical matched numbers are in
[`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md). Raw runs are
preserved in `benchmarks/ai/results/raw_m7/` (Protocol 7.0, current),
`benchmarks/ai/results/raw_m6/` (Protocol 6.0, historical),
`benchmarks/ai/results/raw_m5/` (Protocol 5.0, historical),
`benchmarks/ai/results/raw_m4/` (Protocol 4.0, historical),
`benchmarks/ai/results/raw_m3/` (Protocol 3.0, historical) and
`benchmarks/ai/results/raw/` (Protocol 2.5, historical). This page documents
the rules so results can be interpreted and reproduced honestly.

**Current static protocol: version 7.0 (Mission 7)**,
`benchmark_protocol_m7.json` (SHA-256
`9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac`, 151,537 B)
and `AI_BENCHMARK_PROTOCOL_7.md`. It re-measures the **25 workload rows
inherited unchanged** from Protocol 5.0: 24 matched against the pinned
**manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34** reference generator
`python_baseline_m5.py`, plus 1 standalone-AOT row NYXO-ONLY
(`m5.uir.scalar.sum_loop.aot`; `m5.` is a stable workload ID). Rows cover
scalar UIR interpreter/JIT/AOT, BigInt, cross-domain scalar/tensor, F64
elementwise unfused/fused, a real `nyx_nn`/`nyx_autograd` CPU training step, and
8 `nyx_aig` graphs run both on the legacy executor and through UIR (matmul,
softmax, LayerNorm, RMSNorm, MLP+ReLU, embedding, single-head attention, fused
elementwise). Protocol 7.0 adds a five-side 2x2 code-vs-timing design, a
disclosed timing-methodology revision (correctness checks moved out of the
timed closures in the four NYXO sides; the pinned Python reference is
unchanged and keeps its O(1) in-closure `assert`), and strict internal
contrasts. Primary `m7` scorecard: **12 NYXO WIN / 3 NYXO LOSS / 9 STATISTICAL
TIE / 1 NYXO-ONLY / 0 INVALID** across 24 matched rows; 25/25 rows valid,
332/332 row checks, 11/11 global checks, 9/9 protocol audit checks,
`audit_ok=true`. There are no GPU rows and no C++/Rust/ML-framework baselines
(not installed/not measured; see the limitations below). Protocol 6.0 and all
earlier files, raw data, manifests, comparison outputs and reports are
byte-for-byte untouched and are documented below as labelled historical
sections.

## Protocol 7.0 (Mission 7) - current rules

1. **Same rows, same real implementations, pinned reference.** The release
   harness `nyx_ai_bench_m7` (package `benchmarks/ai/harness_m7`, built with
   `opt-level=3`, `lto="thin"`, `codegen-units=1`) clones the Workload code of
   the frozen Protocol 6.0 harness but contains only subject call/launch inside
   the timed closures; an untimed probe runs correctness/finite/expected-value
   checks before timing and the final measured output is validated and
   fingerprint-compared after timing. The Python reference
   `python_baseline_m5.py` is byte-identical to previous protocols and keeps
   its O(1) `assert out.size == numel` inside the timed closure; this asymmetry
   is disclosed and quantified by the methodology contrasts. References are
   **manual Python/NumPy**, not PyTorch/TensorFlow/JAX.
2. **Five sides, 2x2 code-vs-timing control + reference.**
   - `m7`: new working-tree code + Protocol 7.0 timing (primary).
   - `oldmethod`: new code + frozen Protocol 6.0 harness source/timing.
   - `m6_frozen`: preserved Protocol 6.0 release binary
     (`nyx_ai_bench_m6.exe`, SHA-256 `8ad67a85...84636a5`) + old timing.
   - `m7_baseline`: pristine `bc0b1dc` source + Protocol 7.0 timing.
   - `python_m5`: fresh pinned reference each block.
   Tiers are reported separately (runtime 5, native 2, end-to-end 1 matched +
   1 NYXO-ONLY, integrated 16); no pooled cross-tier headline. The 9
   NYXO-internal pairs (`elem_chain` unfused/fused, 8 AIG legacy/UIR) remain
   supplementary timing deltas, never matched verdicts.
3. **Frozen protocol and 4-block ABBA campaign.** `run_campaign_m7.py` ran 4
   blocks x 5 sides = 20 steps (20/20 exit 0) in fresh processes, 30 measured
   reps/run per row and side, from
   `2026-12-29T21:02:02.576297+00:00` to `2026-12-29T21:05:06.727424+00:00`,
   writing `results/raw_m7/` and `campaign_run.json` (source hashes, binary
   hashes/mtimes, per-block host-process snapshots). Block orders were:
   block 1 `m7, oldmethod, m6_frozen, m7_baseline, python_m5`; block 2
   `python_m5, m7_baseline, m6_frozen, oldmethod, m7`; block 3 `m7,
   m7_baseline, m6_frozen, oldmethod, python_m5`; block 4 `python_m5,
   oldmethod, m6_frozen, m7_baseline, m7`.
4. **Statistics and strict classification.** 120 pooled samples per matched
   row/side (30 per block), no outlier trimming. `S = median(T_ref) /
   median(T_candidate)` (>1 candidate faster). Seeded 2,000-resample
   percentile bootstrap 95% CI for S (seed = first 64 bits of SHA-256
   big-endian of `"{rid}|{candidate}|{baseline}"`), two-sided Mann-Whitney U at
   alpha = 0.01 (Welch diagnostic), flags for close comparisons. Strict
   verdicts: FASTER iff S > 1, CI low > 1 and p < 0.01; SLOWER iff S < 1, CI
   high < 1 and p < 0.01; otherwise NO SIGNIFICANT DIFFERENCE; invalid rows
   rejected. Five strict contrast families for internal attribution only:
   `total` (`m7` vs `m6_frozen`), `code_new_method` (`m7` vs `m7_baseline`),
   `code_old_method` (`oldmethod` vs `m6_frozen`), `method_new_code` (`m7` vs
   `oldmethod`), `method_old_code` (`m7_baseline` vs `m6_frozen`). The
   multiplicative decomposition identity is checked within 1e-9 relative on
   all 25 rows; contrasts are never matched verdicts.
5. **Independent validation and audit.** `compare_results_m7.py` re-parses all
   20 raw files, recomputes statistics/verdicts/contrasts, checks fingerprints,
   JIT/AOT metadata, optimizer/memory counters, training loss/parameter count,
   pair parity, campaign source hashes (15 files), binary hashes and 46 pinned
   frozen-history hashes, and exits non-zero on failure. Official audit:
   **25/25 rows valid, 332/332 row checks, 11/11 global checks, 9/9 protocol
   audit checks, `audit_ok=true`**; outputs `results/comparison_m7.json` /
   `.md`, `results/methodology_audit_m7.json`, `mission7_manifest.json`,
   `MISSION_7_SCORECARD.md`.
6. **Shadow / safe handling of historical artifacts.** Protocol 7.0 writes only
   new `*_m7` files and `results/raw_m7/`; Protocols 2.5/3.0/4.0/5.0/6.0 files,
   raw data, manifests, comparisons, scorecards and reports are byte-identical
   (46 hashes re-verified), and frozen `release/nyxo.exe` was untouched.
7. **Contamination and discrepancy disclosure.** The host was a shared desktop
   with no pinning/isolation: per-block snapshots show Unity, Wazi Code, a
   Blender installer and Chrome present; block 1 ran far slower than blocks
   2-4. The preserved `m6_frozen` binary re-measured **2 WIN / 15 LOSS / 7 TIE
   + 1 NYXO-ONLY** (geomean 0.678350) versus the historical Protocol 6.0
   campaign's 6/12/6 + 1; this is a run/context effect, not a binary change.
   The JIT rows in `method_new_code` are slower under `m7` than `oldmethod`
   despite less in-closure validation, reported as an unresolved anomaly.
8. **What is not in Protocol 7.0.** No GPU rows (UIR is CPU-only; OpenCL is a
   separate inference-only graph/tensor path; CUDA not compiled/tested); no
   PyTorch/TensorFlow/JAX/PEFT/transformers/FAISS/hnswlib/Polars/PyArrow/DuckDB/
   llama.cpp/SciPy/CuPy/pyopencl installed; no C/C++ compiler on PATH and no
   C++/Rust DL baselines; no hosted LLM API key; no energy/GPU counters; no
   `nyxo.ai` four-line training row beyond the `nyx_nn` training step (still
   `lowered_to_uir=false`).
9. **Reproduction (PowerShell, repo root, `$env:PYTHONUTF8='1'`).**
   `$env:CARGO_TARGET_DIR='E:/nyxo-target'; cargo build --release --offline -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench -j 1`,
   then `python benchmarks/ai/run_campaign_m7.py`, then
   `python benchmarks/ai/compare_results_m7.py`. The runner expects the four
   release binaries at their documented paths (preserved `m6_frozen` and
   baseline builds included) and fails explicitly if hashes/paths are wrong;
   rerunning into frozen `results/raw_m7/` overwrites official evidence, so
   copy to a new versioned directory for new campaigns.

**Official Protocol 7.0 primary `m7` outcome:** 12 WIN / 3 LOSS / 9 TIE /
1 NYXO-ONLY / 0 INVALID across 24 matched rows. Tier geomeans (matched
verified): runtime 0.695734 (n=5, 1W/2L/2T), native 13.962046 (n=2, 2W),
end-to-end 0.465432 (n=1, 1L), integrated 1.666976 (n=16, 9W/0L/7T); domains
G 1.639034 (n=7), B 0.465432 (n=1), A 1.666976 (n=16). Winners: JIT
`sum_loop` S = 19.2669 (1.64855 vs 31.7625 ms); JIT `float_loop` S = 10.1178
(2.78255 vs 28.15325 ms); fused `elem_chain` S = 1.7672 (0.40935 vs 0.7234
ms); softmax 2.3899/2.1946; LayerNorm 5.4989/5.4842; RMSNorm 3.2926/3.2204;
attention 1.5661/1.2950; UIR fused_elementwise 1.3053. Losses: interpreter
`sum_loop` S = 0.391948 (70.76665 vs 27.73685 ms); BigInt factorial50
interpreter S = 0.242268 (0.0291 vs 0.00705 ms); CPU training step S = 0.465432
(0.23215 vs 0.10805 ms; loss decreased 0.4343302547931671 ->
0.3816714882850647; `lowered_to_uir=false`). AOT `sum_loop` NYXO-ONLY
7.7329 ms. Five contrasts: total 16F/3S/6NSD (geomean 2.223529); code effect
12F/4S/9NSD (1.410204, new timing) and 15F/0S/10NSD (1.559890, old timing);
methodology effect 10F/8S/7NSD (1.425439, new code) and 11F/2S/12NSD
(1.576743, old code). All 36 internal pair rows fingerprint-identical; on `m7`
fused `elem_chain` is 52.45% faster than unfused; AIG legacy->UIR faster on 4
(MLP -19.56%, softmax -5.96%, LayerNorm -5.53%, fused_elementwise -0.64%) and
slower on 4 (matmul +15.69%, embedding +40.73%, RMSNorm +1.86%, attention
+5.05%). See `results/comparison_m7.md` / `.json` for full per-row statistics,
block medians, CIs and five-side tables.

## Protocol 6.0 (Project Eternity) - historical rules

1. **Same real implementations, same rows, fresh pinned reference.** The
   release harness (`nyx_ai_bench`, built with `opt-level=3`, `lto="thin"`,
   `codegen-units=1`) links the workspace crates directly: `nyx_uir`
   interpreter/optimizer/strategy, the MASM+`ld` JIT and standalone AOT
   executable, `nyx_nn`/`nyx_autograd` for the training row, and `nyx_aig`
   legacy and UIR paths. The Protocol 5.0 `m5` harness workload code is
   unchanged; the reference is the pinned Protocol 5.0 generator
   `python_baseline_m5.py` executed fresh inside each Protocol 6.0 block
   (CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34). Raw reference blocks keep
   the `python_m5` filename suffix and `protocol: "5.0"` field by design;
   that is intentional pinning of the reference generator, not a protocol
   mismatch. It is **manual Python/NumPy**, not PyTorch/TensorFlow/JAX or any
   DL framework.
2. **Attribution is explicit and tiers are separate.** Tiers are reported
   individually, never pooled into a cross-tier headline: `runtime` (5
   matched: UIR interpreter/cross-domain/tensor), `native` (2 matched: UIR JIT
   rows), `end-to-end` (1 matched training + 1 NYXO-ONLY standalone AOT),
   `integrated` (16 matched: 8 AIG workloads x legacy/UIR). Domains are
   `G_unified_compiler_runtime` (8 rows, 7 matched + 1 NYXO-ONLY),
   `B_machine_learning_training` (1 row) and `A_numerical_computing` (16
   rows). NYXO rows execute workspace Rust/MASM code with no external math
   library linked. The 9 NYXO-internal pairs (`elem_chain` unfused/fused, 8 AIG
   legacy/UIR) are supplementary timing deltas, never counted as WIN/LOSS or
   as matched verdicts.
3. **Frozen protocol and 4-block ABBA campaign.** The protocol JSON SHA-256
   `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79` and
   all harness/baseline/runner/comparator source hashes are recorded in
   `results/raw_m6/campaign_run.json`; the comparator re-checks them.
   `run_campaign_m6.py` ran 4 ABBA blocks (block 1 NYXO -> Python, block 2
   Python -> NYXO, block 3 NYXO -> Python, block 4 Python -> NYXO) in fresh
   processes, 30 measured reps/run per matched row, from
   `2026-12-29T17:35:49.250805+00:00` to `2026-12-29T17:36:22.186469+00:00`,
   8/8 steps exit 0. Harness binary SHA-256:
   `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`
   (4,491,787 B); reference generator SHA-256:
   `e2165eab6666dbce92dfd5019ed3c02bf426decac571a5209d5b53e69c84c644`.
   The AOT row launches a fresh standalone executable for every measured rep
   (120 subprocess launches pooled).
4. **Repetition and samples.** 30 measured reps per block per side for every
   matched row with protocol-declared warmups; all 4 blocks pooled in campaign
   order = 120 samples/side for the 24 matched rows plus 120 NYXO-only AOT
   launches. No outlier trimming; shared-host spikes are retained and widen
   CIs. The harness and Python child get identical workload definitions and
   tolerances declared in the protocol.
5. **Statistics and strict classification.** Pooled median per side,
   `S = median(T_ref) / median(T_NYXO)`; seeded 2,000-resample percentile
   bootstrap 95% CI for S (seed = first 64 bits of SHA-256(row id) as u64,
   linear interpolation); two-sided tie/continuity-corrected normal-approximation
   Mann-Whitney U at alpha = 0.01 (Welch t diagnostic). **NYXO WIN** iff S > 1,
   CI low > 1 and p < 0.01; **NYXO LOSS** iff S < 1, CI high < 1 and p < 0.01;
   otherwise **STATISTICAL TIE** (ties are never wins). NYXO-ONLY rows are
   never wins or losses. `0.95 <= S <= 1.05` flags close comparisons.
6. **Independent validation and audit.** `compare_results_m6.py` re-parses all
   8 raw block files, recomputes medians/statistics/classifications, checks
   result values/fingerprints, JIT/AOT metadata, optimizer/fusion counters,
   training loss decrease and parameter count, pair parity, historical
   Protocol 2.5/3.0/4.0/5.0 protocol hashes and Protocol 5.0 artifacts, and
   exits non-zero on failure. Official audit: **25/25 rows valid, 307/307 row
   checks, 9/9 global checks, 9/9 protocol audit checks, `audit_ok=true`**;
   outputs `results/comparison_m6.json` / `.md`,
   `results/methodology_audit_m6.json`, `mission6_manifest.json`,
   `MISSION_6_SCORECARD.md`.
7. **Shadow / safe handling of historical artifacts.** Protocol 6.0 writes only
   new `*_m6` files and `results/raw_m6/`; Protocol 2.5, 3.0, 4.0 and 5.0
   files, raw data, manifests, comparisons, scorecards and reports are not
   rewritten, and frozen `release/nyxo.exe` was untouched. The Protocol 6.0
   frozen sources (`benchmark_protocol_m6.json`, `harness/src/m5.rs`,
   `harness/src/main.rs`, `harness/src/common.rs`, `python_baseline_m5.py`,
   `run_campaign_m6.py`, `compare_results_m6.py`) still match the hashes
   recorded at campaign time.
8. **Rerun and contamination disclosure.** One earlier complete Protocol 6.0
   campaign was executed and superseded before freezing: it showed the same
   reference-side MLP anomaly and concurrent desktop/browser load. The frozen
   `raw_m6/` directory is the second complete ABBA campaign, run with the same
   binaries and scripts after the reference MLP behavior had been manually
   probed; every row and verdict from the frozen campaign is reported without
   row-level selection. The pinned NumPy MLP reference produced bimodal
   timings (roughly 0.6 ms fast samples mixed with 15-30 ms slow samples),
   yielding reference medians of 5-32 ms vs 0.42-0.79 ms in Protocol 5.0. A
   manual post-campaign rerun showed the same pattern (`m5.aig_legacy.mlp_relu`
   12.2924 ms median, raw 0.60-38.657 ms; `m5.aig_uir.mlp_relu` 14.9736 ms
   median, raw 0.595-39.261 ms). This is a shared-host OpenBLAS
   thread-scheduling artifact, not a NYXO speedup; no changed NYXO code path
   participates in those MLP graph rows, so the two strict MLP "wins" are not
   cited as performance wins and the defensible reading remains the Protocol
   5.0 MLP loss. Several unchanged F32 AIG rows (including softmax and
   attention) and the training row also moved across campaigns from shared-host
   noise; only same-campaign interleaved verdicts and large repeated effects
   should be trusted. Cross-campaign deltas on touched rows are consistent in
   direction and magnitude but are not a controlled single-process A/B.
9. **What is not in Protocol 6.0.** No GPU rows (UIR is CPU-only; OpenCL is
   the separate f32 AIG/tensor inference path; CUDA is not compiled); no
   PyTorch/TensorFlow/JAX/PEFT/transformers/FAISS/hnswlib/Polars/PyArrow/DuckDB/
   llama.cpp/SciPy/CuPy/pyopencl installed; OpenCV 5.0.0, ffmpeg 9.0.1 and
   RapidOCR 1.2.3 are present on this host but were not used by any Protocol
   6.0 row; no C/C++ compiler and no C++/Rust baseline measurements; no hosted
   LLM API key; no energy/hardware counters; no end-to-end `nyxo.ai` four-line
   training row beyond the `nyx_nn` training step (the four-line workflow is
   not lowered to UIR and is reported as such).
10. **Reproduction (PowerShell, repo root, `$env:PYTHONUTF8='1'`).**
    `$env:CARGO_TARGET_DIR='E:/nyxo-target'; cargo build --release --offline -p nyx_ai_bench -j 1`,
    then `python benchmarks/ai/run_campaign_m6.py --harness E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe`,
    then `python benchmarks/ai/compare_results_m6.py`. The runner clears
    `NYXO_NUM_THREADS`/`RUSTFLAGS`/`RAYON_NUM_THREADS` for NYXO children and
    sets `OPENBLAS_NUM_THREADS=8`/`OMP_NUM_THREADS=8` for Python children.

**Official Protocol 6.0 outcome (all rows disclosed):** 6 WIN / 12 LOSS / 6
TIE / 1 NYXO-ONLY / 0 INVALID across 24 matched rows (the two strict MLP wins
are contaminated and not cited; honest non-anomalous record 4 WIN / 12 LOSS /
6 TIE). Tier geomeans (matched verified): runtime 0.548002 (n=5), native
14.278561 (n=2), end-to-end 1.062716 (n=1), integrated 0.718364 (n=16). Domain
geomeans: G unified compiler/runtime 1.390995 (n=7), B ML training 1.062716
(n=1), A numerical computing 0.718364 (n=16). Winners: JIT
`sum_loop` S = 17.4591 (1.13405 vs 19.7995 ms); JIT `float_loop` S = 11.6774
(1.67865 vs 19.6023 ms); cross-domain scalar/tensor S = 1.5591 (0.00635 vs
0.0099 ms); LayerNorm UIR S = 1.1629 (0.19525 vs 0.22705 ms); plus the two
contaminated `mlp_relu` rows (legacy S = 6.1770, UIR S = 3.6850) that are
**not cited**. Losses: scalar interpreter `sum_loop` S = 0.4064 (51.238 vs
20.82185 ms); BigInt factorial50 interpreter S = 0.2331 (0.0266 vs 0.0062 ms);
`elem_chain` unfused S = 0.4829 (1.6774 vs 0.8101 ms) and fused S = 0.6930
(1.2119 vs 0.8398 ms); AIG legacy/UIR matmul S = 0.6721/0.5867, RMSNorm
0.5312/0.4730, embedding 0.2100/0.1995, fused_elementwise 0.1678/0.2957.
Ties: training `linear_mse_step.b32x64_f32` S = 1.0627 (0.1156 vs 0.12285 ms,
4,160 params, loss 0.4343302547931671 -> 0.3816714882850647, exact match,
`lowered_to_uir=false`); softmax 1.0941/0.9395; legacy LayerNorm 1.1126;
attention 0.9461/0.8528. NYXO-ONLY standalone AOT `sum_loop`: 6.2666 ms, 9
instructions, stdout `20000100000` (Protocol 5.0: 5.8879 ms).

**Supplementary NYXO-internal pairs (never WIN/LOSS):** all 9 fingerprints are
bit-identical. `elem_chain` fused/unfused ratio 0.722487, **-27.75% faster**
with fusion (p = 0.0), reversed from Protocol 5.0's +35.69% slower. The
UIR/fused side is faster on 3 pairs (`fused_elementwise` -60.40%, `elem_chain`
-27.75%, `mlp_relu` -17.21%) and slower on the 6 AIG pairs matmul +46.62%,
LayerNorm +6.49%, RMSNorm +5.45%, embedding +3.92%, attention +2.53%, softmax
+0.53%. Full details:
`benchmarks/ai/MISSION_6_SCORECARD.md`,
`benchmarks/ai/results/comparison_m6.md`,
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md` and
`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`.

## Protocol 5.0 (Mission 5) - preserved historical rules

1. **Same real implementations, same inputs, same tolerances.** The release
   harness (`nyx_ai_bench`, built with `opt-level=3`, `lto="thin"`,
   `codegen-units=1`) links the workspace crates directly: `nyx_uir`
   interpreter/optimizer/strategy, the MASM+`ld` JIT and standalone AOT
   executable, `nyx_nn`/`nyx_autograd` for the training row, and `nyx_aig`
   legacy and UIR paths. The Python reference (`python_baseline_m5.py`)
   implements the same scalar, tensor, AIG and training semantics manually in
   CPython 3.14.7 / NumPy 2.5.2 (OpenBLAS 0.3.34); it is **manual
   Python/NumPy**, not PyTorch/TensorFlow/JAX or any DL framework.
2. **Attribution is explicit and tiers are separate.** Tiers are reported
   individually, never pooled into a cross-tier headline: `runtime` (5 matched:
   UIR interpreter/cross-domain/tensor), `native` (2 matched: UIR JIT rows),
   `end-to-end` (1 matched training + 1 NYXO-ONLY standalone AOT), `integrated`
   (16 matched: 8 AIG workloads x legacy/UIR). NYXO rows execute workspace
   Rust/MASM code with no external math library linked; references are direct
   manual Python/NumPy calls. The 9 NYXO-internal pairs (`elem_chain`
   unfused/fused, 8 AIG legacy/UIR) are supplementary timing deltas, never
   counted as WIN/LOSS or as matched verdicts.
3. **Frozen protocol and 4-block ABBA campaign.** The protocol JSON SHA-256
   `9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e` and
   all harness/baseline/runner source hashes are recorded in
   `results/raw_m5/campaign_run.json` before/with the run; the comparator
   re-checks them. `run_campaign_m5.py` ran 4 ABBA blocks (block 1 NYXO ->
   Python, block 2 Python -> NYXO, block 3 NYXO -> Python, block 4 Python ->
   NYXO) in fresh processes, 30 measured reps/run per matched row, from
   2026-12-29T15:59:38.740008Z to 16:00:10.499230Z. Harness binary SHA-256:
   `6d0e2c93e515e1acb9556f21f9f966e791a41409c2e7734fe4ff96246588f593`
   (4,450,553 B); all 8 steps exit 0. The AOT row launches a fresh standalone
   executable for every measured rep (120 subprocess launches pooled).
4. **Repetition and samples.** 30 measured reps per block per side for every
   matched row with protocol-declared warmups; all 4 blocks pooled in campaign
   order = 120 samples/side for the 24 matched rows plus 120 NYXO-only AOT
   launches. No outlier trimming; shared-host spikes are retained and widen
   CIs. The harness and Python child get identical workload definitions and
   tolerances declared in the protocol.
5. **Statistics and strict classification.** Pooled median per side,
   `S = median(T_ref) / median(T_NYXO)`; seeded 2,000-resample percentile
   bootstrap 95% CI for S (seed = first 64 bits of SHA-256(row id) as u64,
   linear interpolation); two-sided tie/continuity-corrected normal-approximation
   Mann-Whitney U at alpha = 0.01 (Welch t diagnostic). **NYXO WIN** iff S > 1,
   CI low > 1 and p < 0.01; **NYXO LOSS** iff S < 1, CI high < 1 and p < 0.01;
   otherwise **STATISTICAL TIE** (ties are never wins). NYXO-ONLY rows are
   never wins or losses. `0.95 <= S <= 1.05` flags close comparisons (>=101
   pooled reps/side are available for every matched row).
6. **Independent validation and audit.** `compare_results_m5.py` re-parses all
   8 raw block files, recomputes medians/statistics/classifications, checks
   result values/fingerprints, JIT/AOT metadata, optimizer/fusion counters,
   training loss decrease and parameter count, pair parity, historical
   Protocol 2.5/3.0/4.0 hashes and Protocol 4.0 artifacts, and exits non-zero
   on failure. Official audit: **25/25 rows valid, 307/307 row checks, 9/9
   global checks, 9/9 protocol audit checks, `audit_ok=true`**; outputs
   `results/comparison_m5.json` / `.md`, `results/methodology_audit_m5.json`,
   `mission5_manifest.json`, `MISSION_5_SCORECARD.md`.
7. **Shadow / safe handling of historical artifacts.** Protocol 5.0 writes only
   new `*_m5` files and `results/raw_m5/`; Protocol 2.5, 3.0 and 4.0 files, raw
   data, manifests, comparisons and reports are not rewritten, and frozen
   `release/nyxo.exe` was untouched. The frozen protocol sources
   (`benchmark_protocol_m5.json`, `harness/src/m5.rs`, `harness/src/main.rs`,
   `harness/src/common.rs`, `python_baseline_m5.py`, `run_campaign_m5.py`)
   still match the hashes recorded at campaign time.
8. **What is not in Protocol 5.0.** No GPU rows (UIR is CPU-only; OpenCL is the
   separate f32 AIG/tensor inference path; CUDA is not compiled); no
   PyTorch/TensorFlow/JAX/PEFT/transformers/FAISS/hnswlib/Polars/PyArrow/DuckDB/
   llama.cpp/SciPy/PyAV/CuPy/pyopencl installed; OpenCV 5.0.0 and ffmpeg
   9.0.1 are present but were not used by Protocol 5.0; no C/C++
   compiler and no C++/Rust baseline measurements; no hosted LLM API key; no
   energy/hardware counters; no end-to-end `nyxo.ai` four-line training row
   beyond the `nyx_nn` training step (the four-line workflow is not lowered to
   UIR and is reported as such).
9. **Reproduction (PowerShell, repo root, `$env:PYTHONUTF8='1'`).**
   `cargo build --release --offline -p nyx_ai_bench` (one Cargo job), then
   `python benchmarks/ai/run_campaign_m5.py --pause-between-blocks 2 --pause-between-steps 0.3`,
   then `python benchmarks/ai/compare_results_m5.py`. The runner clears
   `NYXO_NUM_THREADS`/`RUSTFLAGS`/`RAYON_NUM_THREADS` for NYXO children and sets
   `OPENBLAS_NUM_THREADS=8`/`OMP_NUM_THREADS=8` for Python children.

**Official Protocol 5.0 outcome (all rows disclosed):** 5 WIN / 19 LOSS / 0
TIE / 1 NYXO-ONLY / 0 INVALID. Tier geomeans (matched verified): runtime
0.2876 (n=5), native 14.3542 (n=2), end-to-end 0.6049 (n=1), integrated 0.4435
(n=16). Domain geomeans: G unified compiler/runtime 0.8789 (n=7), B ML
training 0.6049 (n=1), A numerical computing 0.4435 (n=16). Winners:
`m5.uir.scalar.sum_loop.jit` S = 16.8636 (1.03485 vs 17.45125 ms, CI
[16.434, 17.634], `jit_compiled=true`, `jit_native_calls=33`);
`m5.uir.scalar.float_loop.jit` S = 12.2183 (1.65245 vs 20.19005 ms, CI
[11.319, 12.847]); `m5.uir.cross_domain.scalar_tensor_mix` S = 1.1515 (0.0066
vs 0.0076 ms); `m5.aig_legacy.layernorm.64x256_f32` S = 1.1507 (0.1181 vs
0.1359 ms); `m5.aig_uir.layernorm.64x256_f32` S = 1.0668 (0.1191 vs 0.12705
ms). Losses: sum interpreter S = 0.2056 (84.1705 vs 17.30525 ms); BigInt
factorial50 interpreter S = 0.2173 (0.03405 vs 0.0074 ms); `elem_chain`
unfused S = 0.2287 (2.4134 vs 0.55195 ms); `elem_chain` fused S = 0.1671
(3.27475 vs 0.54735 ms); training `linear_mse_step.b32x64_f32` S = 0.6049
(0.1349 vs 0.0816 ms; 4,160 params; loss 0.4343302547931671 ->
0.3816714882850647; exact match with Python; `lowered_to_uir=false`); AIG
legacy/UIR pairs: matmul 0.6227/0.7321, softmax 0.7990/0.7067, rmsnorm
0.5597/0.5412, mlp_relu 0.3970/0.3612, embedding 0.1841/0.1703, attention
0.7286/0.6618, fused_elementwise 0.1094/0.0988. NYXO-ONLY AOT `sum_loop`:
5.8879 ms, 169.84 ops/s, 9 instructions, stdout `20000100000`.

**Supplementary NYXO-internal pairs (never WIN/LOSS):** `elem_chain` fusion
2.4134 -> 3.27475 ms, ratio 1.3569, **+35.69% slower** (p = 0.0), fingerprint
bit-identical - a disclosed regression, no speedup claimed. AIG legacy -> UIR:
matmul 0.69725 -> 0.6552 ms (-6.03% faster, p = 0.092041, not significant),
softmax +10.77% (p = 0.000554), layernorm +0.85% (p = 0.007954), rmsnorm
+3.79% (p = 0.003499), mlp_relu +15.02% (p = 1e-06), embedding +3.37%
(p = 0.155112), attention +8.16% (p = 0.0042), fused_elementwise +11.15%
(p = 0.000134). All pair fingerprints are bit-identical. Full details:
`benchmarks/ai/MISSION_5_SCORECARD.md`,
`benchmarks/ai/results/comparison_m5.md`, `docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md`.

## Protocol 4.0 (Mission 4) - historical rules

1. **Same real implementations, same inputs, same tolerances.** The Rust
   harness (`nyx_ai_bench`) links workspace crates directly and is built in
   release mode (`opt-level=3`, `lto="thin"`, `codegen-units=1`; workspace
   `Cargo.toml:24-26`). M4 workloads run the new `nyx_nn` components
   (`BatchNorm1d`, label-smoothed cross-entropy, `MultiHeadAttention`, GQA,
   `TransformerBlock`, LoRA `Linear`) and the new `nyx_media` AVI encoder. The
   Python reference (`python_baseline_m4.py`) implements the same float32
   operations manually in NumPy 2.5.2 / OpenBLAS 0.3.34; it is **manual NumPy**,
   not PyTorch, TensorFlow, JAX, PEFT, OpenCV or ffmpeg.
2. **Attribution is explicit and tiers are separate.** Rows are reported per
   tier and domain, never pooled into a cross-tier headline: `native` (2 rows:
   1 matched + 1 NYXO-ONLY), `integrated` (7 matched), `end-to-end` (2
   matched). NYXO rows execute native Rust with no external math library
   linked; references are direct manual NumPy calls.
3. **4-block ABBA campaign.** `run_campaign_m4.py --pause-between-blocks 2
   --pause-between-steps 0.3` ran blocks in ABBA order (block 1 N-P, block 2
   P-N, block 3 N-P, block 4 P-N), each in a fresh process, for 30 measured
   reps/run with 2–3 unmeasured warmups declared per row. The campaign ran
   2026-12-29T10:58:21.716114–10:58:39.779091 UTC and recorded harness SHA-256
   `2299be55…ae3c` and every raw block hash in `raw_m4/campaign_run.json`.
4. **Repetition and samples.** 30 measured reps per block per side for every
   matched row; all 4 blocks pooled in campaign order = 120 samples/side (10
   rows = 1,200 raw samples per side plus 120 NYXO AVI samples). No outlier
   trimming: large shared-host reference spikes in `m4.block.forward` (max
   39.5996 ms, mean 7.4613 ms) and `m4.gqa.forward`/`m4.block.train_step`/
   `m4.lora.linear_forward` (max 12.976 / 30.904 / 22.908 ms) are retained and
   show in widened CIs.
5. **Statistics and strict classification.** Pooled median per side;
   `S = median(T_ref*) / median(T_NYXO*)`; seeded percentile bootstrap 95% CI
   for S with 2,000 resamples per side per row, seed = first 64 bits of
   SHA-256(row id) as u64 (`numpy.random.default_rng`), linear-interpolated
   2.5%/97.5% percentiles. Two-sided tie- and continuity-corrected normal-
   approximation Mann-Whitney U is primary at α = 0.01; Welch t is diagnostic.
   **NYXO WIN** iff S > 1, CI low > 1 and p < 0.01; **NYXO LOSS** iff S < 1,
   CI high < 1 and p < 0.01; otherwise **STATISTICAL TIE** (even when a CI
   excludes 1, as in rows 8/9). `0.95 ≤ S ≤ 1.05` flags close comparisons
   (all matched rows have ≥101 pooled reps/side). NYXO-ONLY rows are never
   wins or losses.
6. **Independent validation and audit.** `compare_results_m4.py` (76,509 B,
   SHA-256 `c3ad3be2…37fac`) independently re-parses raw files, recomputes
   arithmetic/statistics, validates fingerprints, training-step loss decrease
   and parameter counts, AVI roundtrip/encoded_bytes/fps/fingerprint, checks
   historical Protocol 2.5/3.0 hashes unchanged, and exits non-zero on any
   failure. Official audit: **125/125 row checks, 7/7 global checks, 7/7
   protocol-audit checks, `audit_ok=true`**. Outputs:
   `results/comparison_m4.json` / `.md`, `results/methodology_audit_m4.json`,
   `mission4_manifest.json`, `MISSION_4_SCORECARD.md`.
7. **Shadow / safe handling of historical artifacts.** Protocol 4.0 writes only
   new `*_m4` files and `results/raw_m4/`; Protocol 2.5 and Protocol 3.0 files,
   raw data, manifests, comparisons and reports are not rewritten. Frozen
   `release/nyxo.exe` was untouched (rebuilt CLI is a separate target artifact).
8. **What is not in Protocol 4.0.** No GPU rows (CUDA not compiled; OpenCL is
   inference-only tensor/AIG backend, not in `nyxo.ai` device selection); no
   PyTorch/TensorFlow/JAX/PEFT/transformers/FAISS/hnswlib/Polars/PyArrow/DuckDB/
   llama.cpp/SciPy/OpenCV/PyAV/ffmpeg/CuPy/pyopencl installed; no C/C++ compiler
   (`native_aot` compiler=none) and no reference Rust DL framework; no hosted
   LLM API key; no energy/hardware performance counters; no per-operator profiler.
9. **Reproduction (PowerShell, repo root, `$env:PYTHONUTF8='1'`).** Build
   release harness (`cargo build --release --offline -p nyx_ai_bench`; one
   Cargo job at a time), then
   `python benchmarks/ai/run_campaign_m4.py --pause-between-blocks 2 --pause-between-steps 0.3`,
   then `python benchmarks/ai/compare_results_m4.py`. The runner sets
   `OPENBLAS_NUM_THREADS=8`/`OMP_NUM_THREADS=8` for Python children and leaves
   `RUSTFLAGS`/`NYXO_NUM_THREADS`/`RAYON_NUM_THREADS` unset for the harness.

Official Protocol 4.0 outcome: **3 NYXO WIN / 4 NYXO LOSS / 3 STATISTICAL TIE
/ 1 NYXO-ONLY / 0 INVALID**. Winners: `m4.ce.label_smoothing.forward` S =
1.0127 (CI [1.002, 1.028], p = 0.0047), `m4.gqa.forward` S = 1.2038, and
`m4.block.forward` S = 2.4144 (wide CI [1.225, 3.152] from untrimmed reference
spikes). Losses: `m4.native.batch_norm_forward` S = 0.6736,
`m4.bn1d.forward_train` S = 0.5347, `m4.bn1d.train_step` S = 0.2879,
`m4.ce.label_smoothing.backward` S = 0.4776. Ties: `m4.mha.forward` S = 0.9954,
`m4.block.train_step` S = 1.0180 (CI [1.001, 1.030], p = 0.0194 ≥ 0.01), and
`m4.lora.linear_forward` S = 0.8998 (CI [0.882, 0.944], p = 0.0193 ≥ 0.01).
NYXO-ONLY: `m4.video.avi_encode` 1.2667 ms, 727.8187 MB/s, 921,928 bytes,
roundtrip true, 8/8 checks. Tier geomeans (matched): native 0.6736 (n=1),
integrated 0.9450 (n=7: 3/2/2), end-to-end 0.5414 (n=2: 0/1/1); domain A
0.9059 (n=8: 3/3/2), B 0.5414 (n=2: 0/1/1), D NYXO-ONLY (AVI). Full details:
`benchmarks/ai/MISSION_4_SCORECARD.md`,
`benchmarks/ai/results/comparison_m4.md`, `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md`.

## Protocol 3.0 (Mission 3) — historical rules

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
- Protocol 4.0 comparisons against PyTorch, TensorFlow, JAX, PEFT or
  transformers: none are installed on this host; OpenCV 5.0.0 and ffmpeg 9.0.1
  are installed but were not used by Protocol 4.0, so M4 rows
  use manual NumPy 2.5.2/OpenBLAS 0.3.34 float32 references only; the AVI
  encode row is NYXO-ONLY. No C++ or Rust deep-learning framework reference is
  installed, no CUDA GPU row exists, and developer-productivity comparisons
  against other frameworks are qualitative/unmeasured (no fabricated
  competitor numbers).

## Reading the results

**Current Protocol 7.0 (Mission 7)** results are in
`benchmarks/ai/results/comparison_m7.md`, `MISSION_7_SCORECARD.md` and
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md`; historical Protocol 6.0 results are
in `comparison_m6.md` and `MISSION_6_SCORECARD.md`; the frozen Protocol 5.0
baseline is in `comparison_m5.md` and `MISSION_5_SCORECARD.md`.

**Historical Protocol 4.0 (Mission 4)** results are in
`benchmarks/ai/results/comparison_m4.md` and `MISSION_4_SCORECARD.md`: per-tier
tables (native/integrated/end-to-end) with 10 matched rows and 1 NYXO-ONLY AVI
row, S = median(T_ref*)/median(T_NYXO*), bootstrap 95% CIs, Mann-Whitney p,
per-row verdict and check counts. Read them per tier and per domain; no
cross-tier pooled score exists. Disclosed losses/ties and reference spikes are
listed above under Protocol 4.0 rules.

**Historical Protocol 3.0 (Mission 3):** 59 NYXO WIN / 1 NYXO LOSS / 3
STATISTICAL TIE / 12 NYXO-ONLY across 75 rows, preserved in
`results/comparison_m3.md` and detailed below in the Protocol 3.0 section.
Historical Protocol 2.5 figures follow.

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

Current Protocol 7.0 (repo root, `$env:PYTHONUTF8='1'`):

```powershell
$env:CARGO_TARGET_DIR = 'E:/nyxo-target'
cargo build --release --offline -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench -j 1
python benchmarks/ai/run_campaign_m7.py
python benchmarks/ai/compare_results_m7.py
```

`run_campaign_m7.py` needs the four release binaries documented in the
protocol (`m7` harness, `oldmethod`, preserved `m6_frozen` binary and
`m7_baseline` control build); it verifies hashes/paths and writes only new
`*_m7` outputs (`results/raw_m7/`, `comparison_m7.{json,md}`,
`methodology_audit_m7.json`, `mission7_manifest.json`,
`MISSION_7_SCORECARD.md`). Do not rerun into the frozen official outputs; use
a fresh versioned copy for new campaigns. It never overwrites Protocol
2.5/3.0/4.0/5.0/6.0 artifacts.

Historical Protocol 6.0 reproduction is
`python benchmarks/ai/run_campaign_m6.py --harness E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe`
then `python benchmarks/ai/compare_results_m6.py` (writes only `*_m6`
artifacts; do not rerun into the frozen outputs).

Historical Protocol 5.0 reproduction is
`python benchmarks/ai/run_campaign_m5.py --pause-between-blocks 2 --pause-between-steps 0.3`
then `python benchmarks/ai/compare_results_m5.py` (writes only `*_m5`
artifacts; do not rerun into the frozen outputs).
Historical Protocol 4.0 reproduction is
`python benchmarks/ai/run_campaign_m4.py --pause-between-blocks 2 --pause-between-steps 0.3`
then `python benchmarks/ai/compare_results_m4.py` (writes only `*_m4`
artifacts).
Historical Protocol 3.0 reproduction is
`python benchmarks/ai/run_campaign_m3.py --raw-dir benchmarks/ai/results/raw_m3`
followed by `python benchmarks/ai/compare_results_m3.py`.

See [`benchmarks/ai/README.md`](../../benchmarks/ai/README.md) for exact
PowerShell commands (release build, 3 runs per harness, `compare_results.py`).
The harness accepts `--only numeric|gpu|models|train|agents|media|data`, `--out
<path>`, `--export-model <dir>` and `--export-onnx <dir>`. Python needs NumPy,
ONNX Runtime (models rows), Pillow (media rows) and pandas (data rows)
(`--only numeric,quant,attention,tokenizer,json,vector,models,media,data`,
default all); `onnx_graph.py` + `results/model_export/` provide the ORT
reference graph.
