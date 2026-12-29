# AI component status matrix

Status is per component as of **Mission 7** (Protocol 7.0 / ADR-0029, building
on Project Eternity / Protocol 6.0 / ADR-0028, Mission 5 / Protocol 5.0 /
ADR-0027) on the
reference host (Windows 10 Pro x86_64 build 19045, Intel i7-3770 4 cores / 8
logical CPUs, AVX1 only, 17,133,076,480 B RAM, no CUDA toolkit, no usable CUDA
GPU, no C/C++ compiler, offline; MSVC `ml64`, GNU `ld` and the Rust GNU
toolchain MinGW-w64 CRT are available; real OpenCL 1.1 GPU inference-only
backend through the NVIDIA driver 391.35 on a GeForce GT 730; Python 3.14.7
with NumPy 2.5.2/OpenBLAS 0.3.34, ONNX Runtime 1.30.0, pandas 3.0.5,
Pillow 12.3.0, OpenCV 5.0.0, ffmpeg 9.0.1 and RapidOCR 1.2.3; PyTorch,
TensorFlow, JAX, PEFT, FAISS, hnswlib, llama.cpp and other external DL
frameworks are not installed). "Tested" means automated tests exist and pass;
"benchmarked" means measured results are in the current Protocol 7.0 artifacts
(or the labelled historical Protocol 6.0/5.0/4.0/3.0/2.5 artifacts);
"externally validated" means checked against an independent
implementation/tool, which is called out where it did not happen. Mission 7
unified the legacy and UIR fused-elementwise evaluators, added
runtime-dispatched AVX1/scalar `vecmath` and tensor row kernels, and freed a
five-side Protocol 7.0 campaign with a disclosed timing-methodology revision;
it does not rewrite the inherited AI subsystems or any frozen protocol.
Mission 5 added the `nyx_uir` crate and bridges from the legacy native
pipeline and `nyx_aig` into it, plus `nyx_runtime` unified/CLI commands.
Mission 4, Mission 3, Protocol 2.5 and Project Eternity figures kept below are
labelled historical and preserved for traceability.

Legend: **Implemented** = real working code with automated tests; **Partial**
= working subset with documented gaps; **Unavailable** = explicit error or not
compiled, never silently substituted.

## Current benchmark status (Protocol 7.0, Mission 7)

Official Protocol 7.0 campaign (`benchmarks/ai/results/raw_m7/`, 4 blocks x 5
sides = 20/20 steps exit 0, 30 measured reps/run, independent
comparator/auditor `compare_results_m7.py`): **25/25 rows valid, 332/332 row
checks, 11/11 global checks, 9/9 protocol audit checks, `audit_ok=true`,
0 INVALID**; 46 frozen-history hashes and 15 campaign source hashes re-verified.
The 25 rows are inherited unchanged: 24 matched against the pinned executable
**manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34** reference generator
plus 1 standalone-AOT row NYXO-ONLY. Five sides: primary `m7` (new code +
Protocol 7.0 timing), `oldmethod` (new code + Protocol 6.0 timing),
`m6_frozen` (preserved Protocol 6.0 binary + old timing), `m7_baseline`
(`bc0b1dc` source + Protocol 7.0 timing) and `python_m5` (unchanged reference,
including its O(1) in-closure assert). No cross-tier pooled headline and no GPU
row.

Primary `m7` strict scorecard: **12 WIN / 3 LOSS / 9 TIE**, plus 1 NYXO-ONLY
over 24 matched rows.

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (matched verified, n) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| runtime | 5 | 5 | 0 | 1 | 2 | 2 | 0 | 0.695734 (n=5) |
| native | 2 | 2 | 0 | 2 | 0 | 0 | 0 | 13.962046 (n=2) |
| end-to-end | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.465432 (n=1) |
| integrated | 16 | 16 | 0 | 9 | 0 | 7 | 0 | 1.666976 (n=16) |

Domain geomeans: G unified compiler/runtime 1.639034 (n=7, 3W/2L/2T + ONLY),
B ML training 0.465432 (n=1, L), A numerical computing 1.666976 (n=16,
9W/7T).

Winners (S = median T_ref / median T_NYXO): JIT `sum_loop` S = 19.2669
(1.64855 vs 31.7625 ms); JIT `float_loop` S = 10.1178 (2.78255 vs 28.15325 ms);
fused `elem_chain` S = 1.7672 (0.40935 vs 0.7234 ms); softmax 2.3899/2.1946;
LayerNorm 5.4989/5.4842; RMSNorm 3.2926/3.2204; attention 1.5661/1.2950;
UIR fused_elementwise 1.3053. Losses: interpreter `sum_loop` S = 0.391948
(70.76665 vs 27.73685 ms); BigInt factorial50 interpreter S = 0.242268
(0.0291 vs 0.00705 ms); CPU training step S = 0.465432 (0.23215 vs 0.10805 ms;
loss decreased 0.4343302547931671 -> 0.3816714882850647; `lowered_to_uir=false`).
Ties: cross-domain scalar/tensor 0.9955, unfused `elem_chain` 0.9758, matmul
legacy/UIR 0.6631/1.0230, legacy MLP 1.811, UIR MLP 0.5098, embedding
legacy/UIR 1.423/0.9425, legacy fused_elementwise 0.9531. NYXO-ONLY AOT
`sum_loop`: 7.7329 ms. All 36 internal pair rows are fingerprint-identical;
on `m7`, fused `elem_chain` is 52.45% faster than unfused and AIG legacy->UIR
is faster on 4 pairs (MLP -19.56%, softmax -5.96%, LayerNorm -5.53%,
fused_elementwise -0.64%) and slower on 4 (matmul +15.69%, embedding +40.73%,
RMSNorm +1.86%, attention +5.05%).

Five-side contrasts (attribution only, never matched verdicts): total
`m7`/`m6_frozen` 16 FASTER / 3 SLOWER / 6 NSD, geomean 2.223529; code effect on
new timing 12F/4S/9NSD, 1.410204; code effect on old timing 15F/0S/10NSD,
1.559890; methodology effect new code 10F/8S/7NSD, 1.425439; methodology
effect old code 11F/2S/12NSD, 1.576743; decomposition identity within 1e-9 on
all 25 rows. Disclosures: the preserved `m6_frozen` binary scored 2 WIN / 15
LOSS / 7 TIE + 1 NYXO-ONLY versus the historical Protocol 6.0 campaign's
6/12/6 + 1 (run/context effect); shared-host contention (Unity, Wazi Code,
Blender installer, Chrome; no CPU pinning) produced severe block effects; the
methodology contrast is anomalous on JIT scalar rows. Artifacts:
`benchmarks/ai/benchmark_protocol_m7.json` (SHA-256
`9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac`),
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md`,
`benchmarks/ai/MISSION_7_SCORECARD.md`,
`benchmarks/ai/results/comparison_m7.md`/`.json`,
`benchmarks/ai/mission7_manifest.json`,
`benchmarks/ai/results/methodology_audit_m7.json`,
`benchmarks/ai/harness_m7/`, `benchmarks/ai/run_campaign_m7.py`,
`benchmarks/ai/compare_results_m7.py`,
`docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`. Regression gate:
`cargo test --offline --workspace -j 1` exits 0 with **522 passed, 0 failed,
0 ignored** across 73 result lines; `cargo fmt --all -- --check` exits 0.

### Historical Protocol 6.0 (Project Eternity)

Official Protocol 6.0 campaign (`benchmarks/ai/results/raw_m6/`, 4 ABBA blocks
at 30 measured reps/run, 8/8 steps exit 0, independent comparator/auditor
`compare_results_m6.py`): **25/25 rows valid, 307/307 row checks, 9/9 global
checks, 9/9 protocol audit checks, `audit_ok=true`, 0 INVALID**. The 25 rows
are inherited unchanged from Protocol 5.0: 24 matched against the pinned
executable **manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34** reference
generator plus 1 standalone-AOT row NYXO-ONLY. Strict scorecard: **6 NYXO WIN /
12 NYXO LOSS / 6 STATISTICAL TIE**, plus 1 NYXO-ONLY (never a win/loss) over
24 matched rows. The two `mlp_relu` wins are caused by a disclosed bimodal
Python reference timing anomaly and are **not cited as NYXO wins**; excluding
them the honest non-anomalous record is 4 WIN / 12 LOSS / 6 TIE. No
cross-tier pooled headline is produced. The 9 NYXO-internal pairs (8 AIG
legacy-vs-UIR + `elem_chain` unfused-vs-fused) are supplementary timing deltas
only and never counted as WIN/LOSS.

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (matched verified, n) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| runtime | 5 | 5 | 0 | 1 | 4 | 0 | 0 | 0.5480 (n=5) |
| native | 2 | 2 | 0 | 2 | 0 | 0 | 0 | 14.2786 (n=2) |
| end-to-end | 2 | 1 | 1 | 0 | 0 | 1 | 0 | 1.0627 (n=1) |
| integrated | 16 | 16 | 0 | 3 | 8 | 5 | 0 | 0.7184 (n=16) |

Domain geomeans: G unified compiler/runtime 1.3910 (n=7), B ML training
1.0627 (n=1), A numerical computing 0.7184 (n=16).

Winners (S = median T_ref / median T_NYXO): JIT `sum_loop` S = 17.4591
(1.13405 vs 19.7995 ms); JIT `float_loop` S = 11.6774 (1.67865 vs 19.6023 ms);
cross-domain scalar/tensor S = 1.5591 (0.00635 vs 0.0099 ms); LayerNorm UIR
S = 1.1629 (0.19525 vs 0.22705 ms); plus two contaminated `mlp_relu` rows
(legacy S = 6.1770, UIR S = 3.6850) **not cited**. Losses: interpreter
`sum_loop` S = 0.4064 (51.238 vs 20.82185 ms); BigInt factorial50 interpreter
S = 0.2331 (0.0266 vs 0.0062 ms); `elem_chain` unfused S = 0.4829 (1.6774 vs
0.8101 ms) and fused S = 0.6930 (1.2119 vs 0.8398 ms); AIG legacy/UIR matmul
S = 0.6721/0.5867, RMSNorm 0.5312/0.4730, embedding 0.2100/0.1995,
fused_elementwise 0.1678/0.2957. Ties: training step S = 1.0627 (0.1156 vs
0.12285 ms; 4,160 params; loss 0.4343302547931671 -> 0.3816714882850647;
`lowered_to_uir=false`); softmax 1.0941/0.9395; legacy LayerNorm 1.1126;
attention 0.9461/0.8528. NYXO-ONLY AOT `sum_loop`: 6.2666 ms, 9 AOT
instructions, stdout `20000100000`. All 9 pair fingerprints are bit-identical.
`elem_chain` fusion is now **-27.75% faster** (ratio 0.722487, p = 0.0),
reversed from Protocol 5.0's +35.69% slower. UIR/fused is faster on 3 pairs
(`fused_elementwise` -60.40%, `elem_chain` -27.75%, `mlp_relu` -17.21%) and
slower on 6 (matmul +46.62%, LayerNorm +6.49%, RMSNorm +5.45%, embedding
+3.92%, attention +2.53%, softmax +0.53%).

Artifacts: protocol `benchmarks/ai/benchmark_protocol_m6.json` (SHA-256
`30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79`),
campaign `2026-12-29T17:35:49.250805Z` to `17:36:22.186469Z` with harness
SHA-256 `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`,
`benchmarks/ai/MISSION_6_SCORECARD.md`,
`benchmarks/ai/results/comparison_m6.md`/`.json`,
`benchmarks/ai/mission6_manifest.json`,
`benchmarks/ai/results/methodology_audit_m6.json`,
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md`,
`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`. Protocols 2.5/3.0/4.0/5.0 and
the frozen `release/nyxo.exe` are unchanged. Full contamination/rerun
disclosure (one earlier campaign superseded; Python MLP anomaly 0.6-39.3 ms
samples; unchanged rows moved by shared-host noise) is in the protocol and
final report.

## Protocol 5.0 benchmark status (Mission 5, preserved historical baseline)

Official Protocol 5.0 campaign (`benchmarks/ai/results/raw_m5/`, 4 ABBA blocks
at 30 measured reps/run, 8 raw blocks, independent comparator/auditor
`compare_results_m5.py`): **25/25 rows valid, 307/307 row checks, 9/9 global
checks, 9/9 protocol audit checks, `audit_ok=true`, 0 INVALID**. There are 24
matched rows against executable **manual CPython 3.14.7 / NumPy 2.5.2 /
OpenBLAS 0.3.34** references and 1 standalone-AOT row NYXO-ONLY. Strict
scorecard: **5 NYXO WIN / 19 NYXO LOSS / 0 STATISTICAL TIE**, plus 1 NYXO-ONLY
(never a win/loss). No cross-tier pooled headline is produced. The 9
NYXO-internal pairs (8 AIG legacy-vs-UIR + `elem_chain` unfused-vs-fused) are
supplementary timing deltas only and never counted as WIN/LOSS.

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (matched verified, n) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| runtime | 5 | 5 | 0 | 1 | 4 | 0 | 0 | 0.2876 (n=5) |
| native | 2 | 2 | 0 | 2 | 0 | 0 | 0 | 14.3542 (n=2) |
| end-to-end | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.6049 (n=1) |
| integrated | 16 | 16 | 0 | 2 | 14 | 0 | 0 | 0.4435 (n=16) |

Winners (S = median T_ref / median T_NYXO): `m5.uir.scalar.sum_loop.jit`
S = 16.8636 (1.03485 vs 17.45125 ms, CI [16.434, 17.634]); `m5.uir.scalar.
float_loop.jit` S = 12.2183 (1.65245 vs 20.19005 ms, CI [11.319, 12.847]);
`m5.uir.cross_domain.scalar_tensor_mix` S = 1.1515 (0.0066 vs 0.0076 ms);
`m5.aig_legacy.layernorm.64x256_f32` S = 1.1507 (0.1181 vs 0.1359 ms);
`m5.aig_uir.layernorm.64x256_f32` S = 1.0668 (0.1191 vs 0.12705 ms).

All losses disclosed: `m5.uir.scalar.sum_loop.interpreter` S = 0.2056 (84.1705
vs 17.30525 ms); `m5.uir.bigint.factorial50.interpreter` S = 0.2173 (0.03405
vs 0.0074 ms); `m5.uir.tensor.elem_chain.unfused` S = 0.2287 (2.4134 vs
0.55195 ms); `m5.uir.tensor.elem_chain.fused` S = 0.1671 (3.27475 vs 0.54735
ms); `m5.train.linear_mse_step.b32x64_f32` S = 0.6049 (0.1349 vs 0.0816 ms,
4,160 parameters, loss 0.4343302547931671 -> 0.3816714882850647, exact match
with Python, `lowered_to_uir=false`); and the 14 AIG rows: legacy/UIR matmul
S = 0.6227/0.7321, softmax 0.7990/0.7067, rmsnorm 0.5597/0.5412, mlp_relu
0.3970/0.3612, embedding 0.1841/0.1703, attention 0.7286/0.6618,
fused_elementwise 0.1094/0.0988. NYXO-ONLY AOT `sum_loop`: 5.8879 ms, 169.84
ops/s, 9 AOT instructions, stdout `20000100000`.

Supplementary pairs (never WIN/LOSS): `elem_chain` fusion is a disclosed
regression, 2.4134 -> 3.27475 ms (+35.69%, p = 0.0), fingerprint bit-identical.
AIG legacy -> UIR: matmul -6.03% (p = 0.092041, not significant), softmax
+10.77%, layernorm +0.85%, rmsnorm +3.79%, mlp_relu +15.02%, embedding +3.37%
(p = 0.155112), attention +8.16%, fused_elementwise +11.15%; all 8 pair
fingerprints bit-identical, 7 of 8 UIR runs slower.

Artifacts: protocol `benchmarks/ai/benchmark_protocol_m5.json` (SHA-256
`9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e`),
campaign 2026-12-29T15:59:38.740008Z to 16:00:10.499230Z with harness SHA-256
`6d0e2c93e515e1acb9556f21f9f966e791a41409c2e7734fe4ff96246588f593`,
`benchmarks/ai/MISSION_5_SCORECARD.md`,
`benchmarks/ai/results/comparison_m5.md`/`.json`,
`benchmarks/ai/mission5_manifest.json`,
`benchmarks/ai/results/methodology_audit_m5.json`,
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_5.md`,
`docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md`. Protocols 2.5/3.0/4.0 and the
frozen `release/nyxo.exe` are unchanged.

## Mission 5 additions (unified compiler/runtime, ADR-0027)

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| `nyx_uir` typed SSA, verifier, reference eval, SSA interpreter | Implemented | 16 `uir_core.rs` tests | 10,006 source lines; general values + tensors + metadata; verifies SSA/CFG/type/shape/effects/ownership/device; interpreter executes every supported op (`nyx_tensor` kernels for tensors) |
| Shared optimiser + memory plan (`opt.rs`) | Implemented | `uir_core.rs` opt/fusion/memory tests; Protocol 5.0 counters | Scalar CSE/folding/DCE/branch simplification; tensor folding/view simplification/device-transfer elimination; F64-only single-use fusion; liveness slot reuse with peak accounting; measured fusion regression disclosed |
| Standalone AOT (`asm_x64.rs`, `ml64` + GNU `ld` + MinGW CRT) | Implemented (scalar subset) | 2 `uir_backends.rs` AOT tests, `uir_pipeline.rs` AOT test, CLI AOT tests; Protocol 5.0 NYXO-ONLY row | No C compiler required; BigInt/tensors/containers/closures/exceptions/I/O beyond constant `Print` rejected explicitly; no interpreter fallback inside AOT; float-to-Int `cvttsd2si` difference disclosed |
| Tiered JIT (`jit.rs`) | Implemented (scalar subset) | `uir_backends.rs` JIT/guard/deopt/fallback tests; Protocol 5.0 two native rows WIN | Profiling, `hot_threshold`, optional argument guards + deopt/invalidate/reprofile, bounded cache, interpreter fallback; BigInt/tensor/container/closure/print functions ineligible |
| Strategy + coverage (`strategy.rs`, `nyx_runtime::unified`) | Implemented | `uir_backends.rs` strategy test; `nyxo_cli/tests/unified_cli.rs` 8 tests | Observable plans, overrides with recorded fallback, captured output/steps; CPU-only UIR, `Gpu` override falls back on CPU with note |
| Legacy IR -> UIR bridge + AOT backend selection | Implemented | `nyx_runtime/tests/uir_pipeline.rs` 6 tests | `NYXO_AOT_BACKEND=uir` or no C compiler selects UIR/MASM; C backend kept when available; unproven integer params become `BigInt` -> interpreter-only, truthfully reported |
| `nyx_aig` -> UIR bridge + backend switch | Implemented | `nyx_aig/tests/uir_bridge_test.rs` 4 tests, `uir_backend_env.rs` 1 test; Protocol 5.0 + 6.0 16 AIG rows + 8 pairs | All mapped AIG ops lower and match legacy bit-for-bit; `run_uir` explicit, `NYXO_AIG_BACKEND=uir\|unified` selects it, `run_legacy` explicit; Protocol 6.0: UIR faster on 2/8 workloads (`fused_elementwise`, `mlp_relu`) and slower on 6; Protocol 5.0 was slower on 7/8 |
| `nyxo coverage` / `nyxo strategy` CLI | Implemented | 8 `unified_cli.rs` tests; rebuilt release CLI probes | `--override auto\|interpreter\|jit\|tensor\|gpu\|aot`, `--run`, `--json`, `--specialize`, `--hot N`, `--no-native`, `-o`; AOT override compiles/runs a standalone executable |
| Protocol 5.0 | Implemented and audited | 25 rows (24 matched + 1 NYXO-ONLY), 307 checks, 0 failed, 4 ABBA blocks, `audit_ok=true` | 5 WIN / 19 LOSS / 0 TIE; all losses and pair regressions disclosed; historical protocols byte-identical |

Regression gate after Mission 5: `cargo check --offline --workspace` exits 0;
`cargo test --offline --workspace` exits 0 with **505 passed, 0 failed, 0
ignored** across 71 result lines (+41 over the Mission 4 464-test baseline: 22
`nyx_uir`, 5 `nyx_aig`, 6 `nyx_runtime`, 8 `nyxo_cli`); `cargo fmt --all --
--check` exits 0 (95 formatting-only tracked `.rs` files separated into a
`style:` commit); the rebuilt release CLI (20,341,880 B, SHA-256
`a5ed0badddccfe920a41b5ec9c1a8167913cce7916a2a408112e6d322a36e5b2`) passes
`coverage`, `strategy --override jit|aot|gpu --run` and `ai doctor --json`
probes; the 180-case corpus, 12 AI `.nyx` cases and Mission 4 examples remain
intact.

## Project Eternity additions (ADR-0028)

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Direct F64 tensor slice kernels (`nyx_tensor`) | Implemented | F64 slice/view assertions added to `random_determinism_and_misc_ops` (`tensor_tests.rs`); Protocol 6.0 tensor/training rows | Borrowed contiguous `as_f64_slice`/`as_f64_slice_mut`, direct F64 `scalar_op`/`unary_map`/`map_f64`; no dtype dispatch per element |
| Tiled vector-slot fused elementwise evaluator (`nyx_uir::eval`) | Implemented | `fused_evaluator_handles_borrowed_scalar_broadcast_and_f32_leaves` (`uir_core.rs`); Protocol 6.0 rows/pairs | Compiles supported expression trees to flat slot ops, evaluates tiles of 256 elements over at most 64 slots; falls back to recursive tree for unsupported forms |
| Broadcast-aware fusion cost check (`nyx_uir::opt`) | Implemented | `fusion_cost_model_skips_multi_dim_broadcast_but_keeps_scalar_broadcast` (`uir_core.rs`) | Declines fusion when any leaf requires multi-dimensional broadcasting; keeps same-shape/scalar-broadcast fusion |
| Reusable interpreter phi buffer (`nyx_uir::interp`) | Implemented | Existing loop/recursion tests exercise phi installation; Protocol 6.0 interpreter row | Replaces per-back-edge `HashMap<ValueId, Value>` allocation with reusable `Vec<Value>` + `prepare_phis`; interpreter `sum_loop` now 51.24 ms vs 84.17 ms in Protocol 5.0 (still loses to CPython at S = 0.4064) |
| Protocol 6.0 + final report + website | Implemented and verified | 25/25 rows, 307 checks, 9/9 global, 9/9 audit, `audit_ok=true`; 507 workspace tests; website static validator + headless Chromium QA + live byte-identity check | `docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`; `website/`; live at <https://cursedheist-byte.github.io/nyxo-programming-language/> from `gh-pages` (`has_pages=true`; 15/15 checked URLs HTTP 200 and byte-identical to local files; missing path custom 404 with `noindex,follow`). Website not republished for Protocol 7.0. |

## Mission 7 additions (ADR-0029)

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| `nyx_tensor::vecmath` runtime AVX1 + scalar kernels | Implemented | 5 module unit tests (ULP bounds, NaN/Inf/signed zero); `cargo test --workspace` 522 total | AVX1/SSE2/SSE4.x FP + 128-bit integer intrinsics only (no AVX2/FMA, no 256-bit integer ops); `is_x86_feature_detected!("avx")` dispatch with scalar fallback; Cody-Waite `exp`, `expm1`-based `tanh` (max 2 ULP dense probe), deterministic maxNum/minNum; F32<->F64 conversion |
| Unified fused-elementwise evaluator (`nyx_uir::eval`) | Implemented | 5 new `nyx_uir` edge tests; fused-vs-unfused bit-identical tests; Protocol 7.0 36 pair rows fingerprint-identical | Borrowed contiguous F32/F64 leaves, tiled F32 widening without whole-tensor copies, thread-local scratch, pre-materialization broadcast validation, direct outputs; legacy `nyx_aig::exec::eval_fused` delegates via `map_expr`; rmsnorm/silu etc. within documented ULP tolerance |
| F64 elementwise routing + tensor row kernels (`nyx_tensor`) | Implemented | `tests/simd_row_kernels.rs` 5 tests; F64 fused/unfused bit-identity test | F64 `exp`/`tanh`/`sigmoid`/`silu` tensor ops route through `vecmath`; AVX1+scalar F32 softmax/LayerNorm/RMSNorm row kernels; embedding borrows native index slices |
| Compiled AIG caching + borrowed interpreter operands (`nyx_aig`, `nyx_uir`) | Implemented | Existing bridge/backend tests; Protocol 7.0 `m7` 332/332 row checks | `CompiledGraph` snapshots/validates inputs at compile time, cached calls check cached specs/stats, fresh calls still validate; `execute_tensor_inst` takes `&[&Tensor]`; `Graph::validate_device` avoids per-call allocation |
| Protocol 7.0 five-side campaign | Implemented and audited | 25/25 rows, 332 checks, 11/11 global, 9/9 audit, `audit_ok=true`; 20/20 steps exit 0; 46 frozen-history + 15 source + 4 binary hashes verified | Primary `m7` 12 WIN / 3 LOSS / 9 TIE + 1 NYXO-ONLY; tiers runtime 0.695734, native 13.962046, integrated 1.666976, end-to-end 0.465432; contrasts total 16F/3S/6NSD (2.223529), code 12/4/9 & 15/0/10, method 10/8/7 & 11/2/12; disclosed contention, `m6_frozen` re-measurement discrepancy and JIT method anomaly |

Regression gate after Project Eternity: `cargo test --offline --workspace -j 1`
exits 0 with **507 passed, 0 failed, 0 ignored** across 71 result lines (+2
over the Mission 5 505-test baseline: the two new `nyx_uir` tests for the
tiled fused evaluator and broadcast-aware fusion cost model; F64 slice
assertions were added inside an existing `nyx_tensor` test and the phi buffer
is covered by existing loop/recursion tests); `cargo fmt --all -- --check` exits 0; release CLI
rebuilt at 20,386,398 B, SHA-256
`5b95b3d527b92aa38825ad5f2262845167f667f6783a37ae393dd42b5ba343ec`;
`nyx_ai_bench.exe` rebuilt at 4,491,787 B, SHA-256
`8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`;
Mission 4 examples A-F all pass with the rebuilt binary; four-line workflow
probe verified parameter updates, loss decrease, checkpoint reload, separate
process inference and tamper rejection.

## Protocol 4.0 benchmark status (Mission 4, preserved historical)

Official Protocol 4.0 campaign (`benchmarks/ai/results/raw_m4/`, 4 ABBA blocks
at 30 measured reps/run, independent comparator/auditor
`compare_results_m4.py`): **11/11 rows valid, 125/125 row checks, 7/7 global
checks, 7/7 audit checks, `audit_ok=true`, 0 INVALID**. There are 10 matched
rows against executable **manual NumPy 2.5.2 / OpenBLAS 0.3.34 float32**
references and 1 native AVI-encode row NYXO-ONLY. Strict scorecard: **3 NYXO
WIN / 4 NYXO LOSS / 3 STATISTICAL TIE**, plus 1 NYXO-ONLY (never a win/loss).
No cross-tier pooled headline is produced and no GPU row exists in Protocol
4.0.

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (matched verified, n) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| native | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.6736 (n=1) |
| integrated | 7 | 7 | 0 | 3 | 2 | 2 | 0 | 0.9450 (n=7) |
| end-to-end | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 0.5414 (n=2) |

Non-wins and wins (all disclosed; S = median T_ref / median T_NYXO):
**LOSS** `m4.native.batch_norm_forward` b128×64 S = 0.6736; **LOSS**
`m4.bn1d.forward_train` S = 0.5347; **LOSS** `m4.bn1d.train_step` S = 0.2879;
**LOSS** `m4.ce.label_smoothing.backward` S = 0.4776. **WIN**
`m4.ce.label_smoothing.forward` S = 1.0127 (CI [1.002, 1.028], p = 0.0047);
**WIN** `m4.gqa.forward` S = 1.2038; **WIN** `m4.block.forward` S = 2.4144
(wide CI [1.225, 3.152] due to untrimmed shared-host reference spikes).
**STATISTICAL TIE** `m4.mha.forward` S = 0.9954; `m4.block.train_step`
S = 1.0180 (CI low 1.001 > 1 but p = 0.0194 ≥ 0.01); `m4.lora.linear_forward`
S = 0.8998 (CI high 0.944 < 1 but p = 0.0193 ≥ 0.01). **NYXO-ONLY**
`m4.video.avi_encode` 4×320×240 RGB24: 1.2667 ms, 727.82 MB/s, 921,928 bytes,
round-trip verified, 8/8 checks. Full data:
`benchmarks/ai/MISSION_4_SCORECARD.md`,
`benchmarks/ai/results/comparison_m4.md`,
`benchmarks/ai/results/comparison_m4.json`,
`benchmarks/ai/mission4_manifest.json`,
`benchmarks/ai/results/methodology_audit_m4.json`,
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_4.md` and
`docs/ai/NYXO_MISSION_4_FINAL_REPORT.md`.

The matched references are manual NumPy float32 implementations, never
PyTorch/TensorFlow/JAX/PEFT/OpenCV/ffmpeg results. Protocol 2.5 and 3.0 files,
raw data, manifests and reports remain byte-identical and authoritative for
their own rows. GPU status: OpenCL 1.1 inference is real through
`nyx_tensor::gpu`/`nyx_aig::gpu`, but CUDA is not compiled and no GPU backend
is integrated into autograd/training or `nyxo.ai` device selection.

Regression gate after Mission 4 (`eea2d3f` + examples refresh):
`cargo check --offline --workspace` and `cargo test --offline --workspace`
exit 0 with **464 passed, 0 failed, 0 ignored** across 63 result lines (+32 over
the Mission 3 432-test baseline); `cargo fmt --check` remained blocked at Mission 4 because
`rustfmt`/`cargo-fmt.exe` was not installed for the GNU toolchain on this host
(rustfmt became available for Mission 5; `cargo fmt --all -- --check` now
passes).
The 180-case corpus, 12 AI `.nyx` cases and all six Mission 4 examples A–F
pass; the rebuilt release CLI reports `nyxo.ai`, doctor/devices/benchmark and
serialized checkpoint inference as recorded in the Mission 4 report. The
release CLI build (`cargo build --release --offline -p nyxo_cli`) exits 0 and
emits 79 `nyx_runtime` warnings (not cleaned up).

## Mission 3 baseline status (Protocol 3.0, preserved historical)

Official Protocol 3.0 campaign (`benchmarks/ai/results/raw_m3/`, 4 ABBA-interleaved
blocks, independent comparator/auditor `compare_results_m3.py`): **75/75 rows,
785 checks, 0 failed**; 63 matched rows against executable external/manual
references and 12 OpenCL GPU rows NYXO-ONLY. Matched scorecard: **59 NYXO WIN /
1 NYXO LOSS / 3 STATISTICAL TIE**. Old 38 Protocol 2.5 rows: **36 WIN / 0 LOSS
/ 2 TIE** (all 24 original losses are now wins; the baseline close row became a
win; two baseline wins became ties under the stricter CI+p<0.01 rule). New 25
rows: **23 WIN / 1 LOSS / 1 TIE**. GPU 12 remain NYXO-ONLY and are never
counted as wins.

| Domain | Rows | Matched | WIN | LOSS | TIE | NYXO-ONLY | Geomean S (matched) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A numerical computing (incl. 12 GPU rows) | 24 | 12 | 11 | 0 | 1 | 12 | 1.577 |
| B ML training | 9 | 9 | 9 | 0 | 0 | 0 | 3.441 |
| C model inference | 16 | 16 | 16 | 0 | 0 | 0 | 5.421 |
| D AI data infrastructure | 15 | 15 | 13 | 1 | 1 | 0 | 1.651 |
| E agents orchestration | 6 | 6 | 5 | 0 | 1 | 0 | 2.029 |
| F data engineering | 5 | 5 | 5 | 0 | 0 | 0 | 2.128 |

Non-wins: `agent.ann.incremental_update_2048x128` **loss** (S = 0.0187, HNSW
graph mutations vs flat NumPy updates); statistical ties
`tensor.layernorm.256x512_f32` (S = 1.041),
`agent.vector_index.cosine_2048x128_top10_filtered` (S = 0.971) and
`agent.tool_batch.mock8_sleep2ms_sequential` (S = 0.991). All 25 newly matched
CPU rows use manual independent NumPy/stdlib references (not PyTorch,
TensorFlow, JAX, PEFT, FAISS, hnswlib, LangGraph or LangChain); the original 38
rows keep NumPy/OpenBLAS, ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0/zlib
and CPython stdlib references. Full data:
`benchmarks/ai/MISSION_3_SCORECARD.md`, `benchmarks/ai/mission3_manifest.json`,
`benchmarks/ai/results/comparison_m3.md`,
`docs/ai/NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md`. Mission 3 regression gate:
`cargo test --offline --workspace` 432 passed (preserved baseline).

## Mission 4 additions (`nyxo.ai`, media runtime, CLI, VS Code)

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| `nyxo.ai` high-level stdlib (`crates/nyx_runtime/src/ai/nyxo/*`) | Implemented core | 16 `nyxo_api.rs` tests, 2 `mission4_examples.rs` tests, examples A–F | 64 direct names, 17 submodules (`tensor autograd nn optim losses data models inference agents vector train device graph formats vision audio video`); four-line workflow executes real forward/backward/optimizer steps; runs on interpreter/VM, not AOT; `nyxo ai check` is only a front-end parse check; custom `ai.Model` checkpoint save/load explicitly unsupported |
| `nyxo.ai.Dataset` / data bridge | Implemented subset | `dataset.rs` 1,621 lines; `csv_json_and_dataset_methods`, `image_folder_dataset_and_classifier`, `token_level_transformer_training_and_from_text_dataset` | Loads CSV/JSON/JSONL via `nyx_data`, arrays/tensors, text windows (`seq_len`/`stride`), image folders via `nyx_media`; split/shuffle/normalize/take/head/tail/batch/batches/to_dict; no streaming dataset, Parquet/Arrow/SQL or relational table surface in `nyxo.ai` |
| `nyxo.ai` training/checkpoints | Implemented core | `checkpoint_save_load_and_resume`, `early_stopping_and_schedules`, `label_smoothing_loss_spec_and_training`; examples A–F | `compile` (SGD/Adam/AdamW, 8 losses, metrics, constant/cosine/linear/step schedules), `fit` (validation, early stopping, grad clip/accum, checkpoint/resume), `evaluate`, `predict*`, `summary`; `nyxo.model.v1` (`NYXOMOD1`, hashes, safetensors) save/load; F32 CPU only; no AMP/GPU/distributed |
| `nyx_nn` M4 components | Implemented | `nyx_nn/tests/optim_losses_test.rs` (+1 test, 7 total), `nyxo_api.rs`; Protocol 4.0 rows 0–9 | `BatchNorm1d` (train/eval buffers, checkpoint), label-smoothed CE forward/backward, `MultiHeadAttention`, `GQA`, pre-norm `TransformerBlock` (RMSNorm+GQA+SwiGLU), LoRA `attach_lora`/`merge_lora` on `Linear`; unmerged adapters cannot be saved as `nyxo.model.v1` |
| Media runtime (`nyxo.ai.vision/audio/video`, `ai/nyxo/media.rs`) | Implemented subset | 4 `nyxo_media.rs` tests, 2 audio/image `nyxo_api.rs` tests, 4 `nyx_media/tests/video_test.rs` tests | Images PNG/BMP/PPM/PGM only; WAV audio only (features, resample, log-mel/MFCC); video uncompressed 24-bit AVI only (new `nyx_media/src/video.rs` 540 lines); `audio.transcribe`/`audio.speak` deliberately raise `NotImplementedError` (no ASR/TTS model); no JPEG/WebP/GIF/MP3/FLAC/video codecs |
| CLI `nyxo ai` (`crates/nyxo_cli/src/main.rs:659-1150`) | Implemented | 2 `nyxo_cli/tests/ai_cli.rs` tests; released binary probes recorded in report | `init`, `check`, `devices`, `doctor`, `benchmark`, `train`, `infer`; real `--json`/quick/full options where documented; `doctor` reports honest CPU/SIMD/JIT/OpenCL/CUDA/AOT/backend/format/media/limitations; rebuilt release binary 19,524,519 B, not the frozen `release/nyxo.exe` |
| VS Code AI support (`editors/vscode`) | Implemented; headless smoke only | `node editors/vscode/test/extension_smoke.js` → 16 commands, 5 `nyxo.ai*`; package.json 21 snippets incl. `nyxai4` | AI commands, completions, hovers, snippets and diagnostics; no live GUI session; shape/dtype diagnostics are syntax/pattern-based, not a type checker |
| Protocol 4.0 | Implemented and audited | 11 rows, 125 checks, 0 failed; 4 ABBA blocks; `audit_ok=true` | Historical benchmark evidence for Mission 4 only; Protocols 2.5/3.0/5.0/6.0 preserved separately; manual NumPy float32 references, 1 AVI NYXO-ONLY; no GPU rows, no PyTorch/TensorFlow/JAX/PEFT/C++ baselines (unavailable) |

The rows below describe the inherited stack and remain the state after Project
Eternity unless explicitly superseded in the tables above (notably `nyx_media`
and `nyx_data` have `nyxo.ai` training/media bindings, `nyx_nn` has the M4
components, the Mission 5 UIR crate/bridges/CLI are separate additions, and
Project Eternity changed only the `nyx_tensor` F64 slice kernels and
`nyx_uir` fused-elementwise/interpreter/optimiser paths; Mission 5 and Project
Eternity did not modify the tensor/autograd/nn/media/data/agents algorithms,
and `nyxo.ai`/training still do not lower to UIR).

## Core numerics and autograd

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Tensor storage, dtypes (F16/BF16/F32/F64/I8/I16/I32/I64/U8/U32/Bool) | Implemented | `nyx_tensor/tests/tensor_tests.rs` (15 tests), examples 01/08 | F16/BF16 are storage formats computed in f32; no hardware half kernels. `f16_to_f32` subnormal exponent bug fixed with tests |
| Shapes, strides, views (transpose/permute/slice/select/broadcast), contiguous materialisation | Implemented | tensor tests, benchmark fingerprints | Reshape of non-contiguous copies |
| Broadcasting binary ops, matmul, batched matmul, reductions, activations, softmax/log-softmax, norms, embedding, conv2d/pool2d | Implemented | tensor tests, benchmarks (12 matched domain-A rows PASS) | Native f32 paths for matmul/bmm/binary/scalar/softmax/log-softmax/LayerNorm/RMSNorm/activations/embedding/contiguous; reductions still f64; conv2d/pool2d still f64; Protocol 3.0 official rerun: domain A 11/12 wins, 1 tie (LayerNorm), geomean S = 1.577 (tensor 7/8 wins + 1 tie; quantized matmul 3/3 wins; fused attention 1/1). Historical Protocol 2.5 baseline was 4/12 wins, geomean S = 0.954 |
| CPU detection, AVX1 runtime dispatch, scalar fallback, aligned buffers, scratch pooling, persistent spin-then-park thread pool, packed-B tiled 4x16 GEMM microkernel, batch-parallel BMM | Implemented | `cpu.rs` tests, `detect_cpu()`/`configured_threads()` exposed | Only AVX1 path exists (no AVX2/AVX-512/NEON kernels); non-x86 uses scalar. Mission 3 additions: size/entry-capped packed-B cache (16 entries / 64 MiB cap), A-transposed packed GEMM entry, blocked f32 transpose/gather, fused f32 binary/scalar/relu kernels and scratch paths |
| GPU backend (OpenCL 1.1, `nyx_tensor::gpu`) | Implemented | `gpu_tests.rs` (10 tests), `examples/gpu_probe.rs`, 12 GPU benchmark rows verified vs CPU | Dynamically loaded OpenCL runtime (zero deps), runtime-compiled OpenCL C 1.1 kernels; GPU-only discovery (`CL_DEVICE_TYPE_GPU`; Intel CPU OpenCL device excluded); H2D/D2H, buffer pool, streams, events/profiling, typed errors, RAII cleanup, `verify_execution()` self-test; ops: add/sub/mul/scalars/ReLU/sigmoid/tanh/SiLU/GELU, GEMM, GEMV, sum/mean/max, softmax/log-softmax, LayerNorm, fused online-softmax attention (not FlashAttention). f32 contiguous buffers only; separate `GpuTensor` API, not a `Device` variant; not integrated into autograd/`nyx_nn`; since P10 `nyx_aig::gpu` executes an explicit f32 graph subset (ADR-0021); on GT 730 GEMM/attention are slower than NYXO CPU, softmax/LayerNorm faster at kernel level (ADR-0014) |
| CUDA backend | **Unavailable** | `probe_cuda()` reports driver 9.1 + 1 device (GT 730, cc 2.1) but `available=false`; runtime tests assert explicit error | No CUDA kernels compiled; ADR-0011 boundary unchanged |
| Autograd graph, grad accumulation, leaves, `zero_grad`, `no_grad`, `backward`, broadcasting unbroadcast | Implemented | `nyx_autograd/tests/autograd_tests.rs` (13 tests), example 02 | No higher-order gradients; `backward()` on non-scalar seeds ones |
| Gradients for arithmetic, powers, activations, reductions, softmax, reshape/transpose/views, norms, embedding, conv/pool | Implemented | autograd tests + finite differences (max diff ~8e-9 in example 02), `p5_training_test.rs` | |
| Public finite-difference gradient checker (`nyx_autograd::gradcheck`) | Implemented | `gradcheck_api_test.rs` (3 tests), `p5_training_test.rs` matrix, 2 Domain-B benchmark rows | `GradCheckConfig` presets f64 (eps 1e-6, atol 1e-5, rtol 1e-4) / f32 (1e-2, 2e-3, 2e-2), `max_elements_per_input` deterministic sampling, per-element criterion `\|a-n\| <= atol + rtol*max(\|a\|,\|n\|)`, original inputs restored, structured `GradCheckReport` (checked/total/failed, max errors, failures capped 32). Requires scalar output with `requires_grad` and F32/F64 floating leaf inputs; deterministic builders only |
| Mixed precision (AMP autocast, fp16/bf16 compute, loss scaling) | **Unavailable** | `p5_training_test.rs` asserts explicit rejection | Explicit `cast` only; `Trainer::new` rejects any model whose `ModelConfig.dtype != F32` with an explicit error; no mixed-precision row or claim |

## Neural networks, inference and transformers

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Linear, Embedding, LayerNorm, RmsNorm, activations, Dropout, Flatten, Conv2d, Pool2d, Rnn, Lstm, Sequential, Parameter, init | Implemented | `nyx_nn/tests/layers_test.rs`, example 03 | `Embedding(padding_idx)` does not zero the row at init |
| LoRA adapters on Linear / `CausalLM::apply_lora` | Partial | unit tests in `layers_test.rs`, finite-difference LoRA checks in `p5_training_test.rs`, `causal_lm.lora_train_step.b1x32_f32` benchmark | `apply_lora(rank, alpha, seed)` attaches adapters to attention + MLP projections (12 modules on the 2-layer GELU benchmark model: 26,624 adapter params of 322,176), freezes base parameters; `merge_lora()` folds back. No PEFT/QLoRA tooling |
| Optimisers SGD (momentum/Nesterov/weight decay), Adam, AdamW, grad clipping, LR schedules | Implemented | `optim_losses_test.rs`, examples 03/04 | No fused optimiser kernels |
| Losses MSE, cross-entropy, NLL, BCE, BCE-with-logits | Implemented | `optim_losses_test.rs` | |
| Tokenizer: byte-level, BPE training, encode/decode, special tokens, JSON save/load | Partial | `tokenizer_test.rs`, `p4_interop_test.rs`, example 04/08 | Reads/writes the Hugging Face `tokenizer.json` ByteLevel BPE subset (`model.vocab`, `model.merges`, `added_tokens`, `pre_tokenizer: ByteLevel`); dynamically added special tokens are persisted in `added_tokens`. Rejects non-null normalizer/post-processor, non-ByteLevel pre-tokenizer, `byte_fallback=true`, non-contiguous ids. No SentencePiece/tiktoken/full HF tokenizer features. Since P7: zero-merge byte-level encode takes a direct byte-to-id fast path (skips pre-tokenisation), the byte↔unicode table is cached once and inverted in O(1), decode buffers bytes without rebuilding a reverse HashMap per call. Protocol 3.0 official rerun row S = 1.205 (4.850 vs 5.844 ms, a win over the pure-Python byte-list reference; no HuggingFace tokenizers baseline exists on this host). Historical Protocol 2.5 pooled row S = 1.244 (3.3376 vs 4.1521 ms) |
| Datasets (`CausalLmDataset`), collation, shuffling, DataLoader, train/val split | Implemented | `train_test.rs` | In-memory slices; no streaming map-style datasets |
| Trainer: gradient accumulation, clipping, validation, metrics, checkpoints, resume, schedules, deterministic seeded shuffle | Implemented | `train_test.rs`, `p5_training_test.rs`, example 04, 2 Domain-B benchmark rows | Partial final accumulation group is scaled by its actual group length (fixed; verified against manual full-batch-mean reference: weights 2.98e-8, loss 0.0, grad norm 2.75e-8 in benchmark). Checkpoint = `model.safetensors`, `optimizer.safetensors`, `train_config.json`, `train_state.json` (includes `dropout_state` seed/counter pairs); resume restores weights, optimiser moments, counters and dropout sequence exactly (benchmark roundtrip: 0.0 weight/optimizer diff, dropout restored). Legacy checkpoints without `dropout_state` load with a fresh dropout sequence. F32 models only; non-F32 rejected at construction |
| Transformer: RoPE, MHA/GQA, causal mask, FFN (GELU/SiLU/SwiGLU), pre/post-norm, KV cache, `CausalLM` | Implemented | `transformer_test.rs`, generation test, benchmarks | CPU-only; no FlashAttention, no paged attention, max_seq_len bounded by config |
| Generation: greedy, temperature, top-k, top-p, repetition penalty, stop sequences, EOS, streaming callback | Implemented | `generation_test.rs`, example 04 | Greedy/streaming over an in-process model; no beam search |
| Attention kernels: `reference_attention` and `fused_attention` | Implemented | `p4_test.rs` (parity across shapes/GQA/causal/non-causal/start_pos, online-softmax semantics, invalid-input rejection), `10_inference_quantization.nyx`, benchmark row | `fused_attention` is a real single-pass online-softmax CPU kernel with GQA and causal bound (row-parallel); **explicitly NOT FlashAttention** (no GPU, tiling, vectorised exp or backward). f32 only |
| Weight-only quantization: INT8/INT4, per-tensor/per-channel/group-32, symmetric/affine, packed storage, fused `quantized_matmul` | Implemented | `p4_test.rs` (round-trip bounds and memory accounting for all 5 recipes, exact packed representations, matmul vs dequantized reference, bad inputs, constant/zero groups), `08_inference_quant.nyx`, 3 benchmark rows | Weight-only, f32 activations/accumulation; no activation quantization, no integer GEMM, no quantized training. Packed INT8 = 1 byte/weight + f32 scales (+ zero point); INT4 = 2 nibbles/byte + f32 group scales. Since P7 the fused kernel is hybrid: batches with `M >= 8`, `N >= 16`, `K >= 16` dequantise each full 16-column panel of the weight once into panel-major f32 scratch panels consumed by the AVX1 4x16 GEMM microkernels (16-row task bands on the persistent thread pool; no row-major f32 weight copy), while smaller batches / column tails accumulate directly from packed weights via the direct scalar path (thread-pool over rows or 8-column blocks). Protocol 2.5 baseline lost all three (S = 0.584 / 0.894 / 0.723 vs pre-dequantized OpenBLAS SGEMM); Protocol 3.0 official rerun wins 3/3 (S = 1.608 INT8 per-channel, 1.525 INT8 affine, 1.502 INT4 group-32) after caching packed panels per quantized weight (`QuantPackedCache`). The reference still runs OpenBLAS SGEMM on pre-dequantized weights (not equal work, disclosed); NYXO dequantizes from the packed cache inside each timed call |
| Plain-tensor inference engine `CausalLMEngine` / `QuantizedCausalLM` (`nyx_nn::infer`) | Implemented | `p4_test.rs` (f32 engine matches autograd `forward_tokens` across architecture variants, quantized engine accuracy/memory, cached decode, greedy generation vs manual loop, bad-input rejection), `08_inference_quant.nyx`, 5 benchmark rows | No autograd tape; f32 or weight-only quantized linear layers; `forward_tokens`, `prefill`/`forward_cached` with `InferKvCache`, `generate_greedy`, `from_pretrained`, `from_hf_pretrained`. Embeddings, tied LM head and norms stay f32. Mission 3: `CausalLM` keeps a weight-fingerprint-checked cached engine (`FastPathCache`, falls back on weight/config change); `FastF32Model` holds cached packed weight panels + reusable scratch. Protocol 3.0 official rerun: all 15 model/engine rows win vs ONNX Runtime (module rows S = 2.206–11.461; engine forward 2.545, decode 7.710, generate 10.407) |
| Model-level baseline vs ONNX Runtime | Implemented (external) | 13 matched `model.*` / `model.engine.*` rows vs ONNX Runtime 1.30.0 CPUExecutionProvider on a hand-encoded ONNX graph (IR 7, opset 17) built from the exported Safetensors checkpoint | Logits fingerprints match at 2e-4 relative + 1e-5 floor (NYXO GELU uses A&S 7.1.26 erf approximation vs ORT exact erf); 24 greedy token ids and `finish_reason=length` identical. Protocol 3.0 official rerun wins all 13 rows: module rows S = 2.206–11.461 (forward b1x32 4.608, b4x32 2.324, prefill t8/t32/t64 6.283/4.443/2.206, decode ctx8/ctx32/ctx60 9.748/7.098/6.222, kv-cache 24 steps 11.461, generate 9.591); engine rows forward 2.545, decode 7.710, generate 10.407. Historical Protocol 2.5 baseline was 2/13 wins (module 0/10, S = 0.240..0.500; engine forward 0.855 loss, decode 2.124 win, generate 2.043 win). Tiny random seed-7 model (295,552 params) for numerical/timing checks only |
| Quantized model weight-only engines (`model.quant.*`) | Implemented (matched vs manual NumPy reference) | 2 `model.quant.*` rows, protocol validation PASS | Protocol 3.0 matched rows vs a manual NumPy dequantize+SGEMM reference: S = 6.368 (INT8 per-channel) and 4.018 (INT4 group-32). Weight bytes 762,368 (1.895x vs f32 linear weights) / 670,208 (2.155x); max abs logit diff vs f32 engine 0.00964 (bound 0.05) / 0.14421 (bound 0.5). NYXO dequantizes from cached packed panels inside the timed forward while the Python reference pre-dequantizes once (unequal work disclosed); no ONNX Runtime quantized or llama.cpp comparison exists |
| PyTorch / transformers model baseline | **Unavailable** | — | Packages not installed offline; ONNX Runtime is the external model reference |

## Interoperability

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Safetensors read/write | Implemented + independent fixtures | `formats_test.rs`, `p4_interop_test.rs`, example 08 | Own round trip plus an independent valid fixture (F32/I64/F16/BOOL, metadata header) and 12 malformed fixtures produced by `benchmarks/ai/interop_fixtures.py` (stdlib + NumPy only). The exported benchmark checkpoint was consumed by an independent Python Safetensors reader / ONNX encoder; Python `safetensors` package not installed |
| GGUF v3 read/write | Partial | `formats_test.rs`, `p4_interop_test.rs`, example 08 | F32/F16/BF16 and Q8_0 read; F32/F16/BF16 write + Q8_0 quantizer; rejects other quant types explicitly. Independently produced valid fixtures cover metadata KV types, 64-byte alignment padding, F16/Q8_0 payloads; a v2 file is explicitly rejected, plus 14 malformed files; not cross-checked with llama.cpp/gguf Python |
| ONNX model read/write/execute | Partial (own executor) / externally validated graph | `formats_test.rs`, `p4_interop_test.rs`, `onnx_crosscheck.py`, `onnx_graph.py`, example 08 | Own executor supports `MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant` (F32/F64/I32/I64/Bool) and executes an independently encoded Gemm+Relu+Gemm+Sigmoid fixture plus 11 malformed files from raw protobuf wire encoding; the valid model is also executed by ONNX Runtime as a sanity check of the independent encoder. Separately, `onnx_graph.py` hand-encodes a CausalLM graph from the Safetensors checkpoint and ONNX Runtime 1.30.0 executes it for all 13 matched model rows; NYXO does NOT load that CausalLM ONNX graph (no dynamic shapes / Gather / Expand / trig ops in NYXO's ONNX reader) |
| Hugging Face-compatible assets (`nyx_nn::hf`) | Partial | `p4_test.rs`, `p4_interop_test.rs`, `10_inference_quantization.nyx` | Llama/Mistral-style `config.json`, strict state-dict name mapping, `save_hf`/`load_hf` (`config.json` + `model.safetensors`). Independent fixtures: valid Llama dir, F16 upcast dir, tied no-lm_head dir, tied-mismatch/missing/unexpected/non-float/sharded/malformed dirs + 18 malformed configs, expected logits/greedy ids from an independent NumPy forward pass. Rejects MoE, sliding window, RoPE scaling, QK-norm, other activations, sharded checkpoints; no tokenizer-in-checkpoint loading, no full HF architecture coverage |
| Tokenizer JSON | Partial (HF BPE subset) | `tokenizer_test.rs`, `p4_interop_test.rs`, example 08 | ByteLevel BPE subset with independent valid fixture (GPT-2 byte alphabet + 9 merges, expected encodings from an independent BPE implementation) and 15 malformed fixtures. Not full HF `tokenizer.json` |
| State-dict and checkpoint formats | Implemented | `formats_test.rs`, `train_test.rs` | `Parameter`/module `state_dict()`; `CausalLM.save/load` (NYXO names), `save_hf/load_hf` (HF Llama names); `Trainer` checkpoints contain `model.safetensors`, `optimizer.safetensors`, `train_config.json` and `train_state.json` (with `dropout_state` since P5) |

## Agents, workflows and RAG

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Messages, roles, tool calls, structured tool schemas (`validate_schema`), tool registry and typed args (`ToolArgs`) | Implemented | `nyx_agents/tests/provider_tools_test.rs`, `p6_agents_test.rs` | `ToolArgs` typed accessors produce consistent `AgentError::Validation` messages (`'k' is required`, `'k' must be a string`, ...); complements schema validation |
| Providers: `MockProvider`, `EchoProvider`, OpenAI-compatible chat-completions adapter (`OpenAIProvider`) with retry policy, sliding-window rate limit and SSE streaming | Implemented (mock/local-server tested; hosted API untested) | `p6_transport_test.rs` (21 tests, local HTTP/TLS servers), `p6_agents_test.rs`, `sse.rs` unit tests, example 05 | `ProviderRetryPolicy` defaults to one attempt; opt-in retries for 408/429/5xx/transport/timeout/transient honour `Retry-After`/`Retry-After-ms` (capped), never retry cancellation/other 4xx; `RateLimit` waits are interruptible; `OpenAiCompatibleProvider::stream` parses incremental SSE (`SseParser`/`OpenAiStreamDecoder`) with content deltas, usage and fragmented tool calls; API key read from env var at call time, never logged |
| HTTP transport: built-in `WinHttpTransport` (Windows default) and `TcpHttpTransport` (plain HTTP fallback) | Implemented (WinHTTP HTTPS verified live; non-Windows HTTPS unavailable) | `p6_transport_test.rs`, `security_hardening_test.rs` (P13), live evidence 2026-12-28 | WinHTTP loaded dynamically (`winhttp.dll`, zero new crates); `WINHTTP_FLAG_SECURE` + TLS 1.2/1.3 + post-handshake security-flag rejection; OS trust-store validation; no insecure knob. Worker thread owns the request; caller enforces total deadline/cancellation over a bounded channel and closes the request handle to unblock; errors classified TLS/resolve/connect/timeout/cancelled. Connection reuse, cookies disabled, 16 MiB cap, incremental UTF-8. P13 (ADR-0024): both transports share header validation (rejects empty/non-token names and CR/LF/NUL values), URL validation (no whitespace/control/userinfo/unbracketed IPv6/invalid ports; host charset `[A-Za-z0-9._-]` or hex IPv6; fragments stripped; `?`-only query normalised; `Host` derived from the URL); TCP never forwards caller `Host`/`Content-Length`/`Transfer-Encoding`/`Connection`; chunked decoding is overflow-safe and requires CRLF after chunk data; response status must be a three-digit code 100-999; seeded response-byte mutations never panic. Live: POST to `https://httpbin.org/post` HTTP 200; local self-signed/expired/wrong-host certs rejected (Windows error 12175); `https://example.com/` POST returned HTTP 405 (valid TLS). Non-Windows fallback is plain `http://` only; no proxy auth/client certs/HTTP2/redirects |
| Tool policies: capabilities, enable/disable, atomic `max_calls`/run budget, approval callback, timeout, retry, sandbox root/writable/network, run-correlated audit log with redaction, cancellation tokens, typed `ToolEvent`s | Implemented | provider_tools_test.rs, `p6_agents_test.rs`, `security_hardening_test.rs` (P13), example 05 | Budget check-and-reserve is one `Mutex<BudgetState>` critical section (safe under concurrency); `execute_deferred` returns the event for deterministic fan-in; `ToolEvent` carries no arguments. P13 (ADR-0024): `SandboxPolicy::allow_network` (default false) is enforced whenever a sandbox is attached - a Network-capability tool is rejected at registration/`set_policy` and denied at execution (`PermissionDenied`) when `allow_network=false`; with no sandbox the explicit Network capability grant applies. Audit redaction normalises `-`/`.`/spaces to `_` and masks `api_key`/`password`/`passwd`/`secret`/`token`/`authorization`/`credential`/`cookie`/`auth`/`key`/`pwd` forms (benign names such as `query`/`computer`/`keyboard`/`monkey` survive); sandboxing is path-canonicalisation confinement for built-in file tools, not an OS sandbox |
| Agent loop: multi-step, tool execution, structured errors, retries, step/tool/history limits, streaming events, memory recall, run reports, bounded parallel tool batches | Implemented | agent_workflow_test.rs, `p6_agents_test.rs`, `09_p6_agents.nyx`, example 05 | `AgentLimits::max_parallel_tools` (default 1 = sequential) bounds concurrent calls from one assistant message, capped by remaining `max_tool_calls`; scoped threads + input-ordered events/audit/results; fatal errors reported after batch events, rolling back conversation/records |
| Workflows: tool/set/template/conditional/parallel/retry/approval/checkpoint steps, output validation, resume from checkpoint | Implemented | agent_workflow_test.rs, example 05 | Parallel steps run on scoped threads; no distributed execution |
| Memory store with keyword/embedding recall | Implemented | `memory.rs` tests, example 05 | In-process, no persistence layer built in |
| Data: JSON/JSONL/CSV loading, streaming records, batching, preprocessing | Implemented | `rag_test.rs` | No network/database loaders |
| Chunking, `HashingEmbedder`, `VectorIndex` (cosine/dot/euclidean, metadata filters, top-k) with JSON persistence | Implemented | `rag_test.rs` (12 tests), `p6_ann_test.rs`, benchmark (2 matched rows) | Exact brute-force search; since P7 top-k uses a bounded worst-first heap (only `k` hits materialised, no full sort) and an AVX1 f64 dot kernel for `dim >= 16` (scalar tail preserved); tie-break `(score desc, id asc)` verified against brute-force reference in tests. `to_json`/`from_json`/`save`/`load` (`nyxo.vector_index.v1`, atomic writes, bit-exact f32 round-trip, strict validation) are Rust API only (not yet exposed through `nyx_ai.agents`). Protocol 3.0 official rerun: exact top-10 S = 1.325 win (0.2301 vs 0.30495 ms); filtered top-10 S = 0.971 statistical tie (0.1486 vs 0.1443 ms, CI 0.932–1.153, p = 0.46). Historical Protocol 2.5: S = 1.921 / 1.100; Protocol 2.3: 0.155 / 0.379 |
| JSON parser/serializer (`nyx_json`) | Implemented | `nyx_json/tests/json_edge_test.rs` (4 tests) + `json_fuzz_security.rs` (6 P13 fuzz-style tests), used across all crates | Since P7: bulk-copy string scanner (`string()` no longer re-validates the remaining slice per char), iterative escape/surrogate handling, integer fast path with overflow fallback to f64, direct `i64` writer, byte-wise escaping with bulk UTF-8 copies. Strict errors for control chars, lone surrogates, malformed numbers, trailing data and depth > 128. P13: seeded mutations/random strings never panic and every accepted value round-trips through `stringify`/`parse`. Protocol 3.0 official rerun JSON round-trip row S = 1.702 win (2.775 vs 4.724 ms); historical Protocol 2.5 was 2.324 (1.5146 vs 3.5200 ms), protocol 2.3 was 0.056 |
| Approximate index `AnnIndex` (from-scratch HNSW) | Implemented (matched vs manual exact NumPy reference: 4 wins / 1 loss) | `nyx_agents/src/ann.rs` unit tests (2), `p6_ann_test.rs` (5 tests), 5 Domain-D benchmark rows | Deterministic SplitMix64 levels, heuristic neighbour selection, bidirectional links pruned to `2*M`/`M`, greedy + beam search, metadata filters evaluated on collection, tombstones for deletion, `(score desc, id asc)` tie-break, `nyxo.ann_index.v1` persistence with strict graph validation and RNG continuation. Protocol 3.0 vs manual exact flat NumPy index (`NumpyExactAnn`/`DynamicFlatAnn`): wins unfiltered top-10 S = 3.228, filtered 2.509, batch32 1.783, persistence roundtrip 4.814; loss incremental updates row 50 S = 0.0187 (48 structural graph mutations with tombstones per batch vs O(1) flat array/dict updates; genuine workload difference disclosed). Rust API/benchmark harness only; no SIMD kernel, GPU, compaction/rebuild or concurrent mutation; FAISS/hnswlib absent |
| Retriever / context construction with char budget and source list | Implemented | `rag_test.rs`, benchmark | Uses exact `VectorIndex`; `AnnIndex` is a standalone API at this milestone. Protocol 3.0 matched vs manual NumPy reference: `agent.retriever.hashing256_search_top5` S = 4.258 win, `agent.retriever.build_context_900chars` S = 4.142 win |
| External vector DB adapters | **Unavailable** | — | Only in-crate `VectorIndex`/`AnnIndex`; the `Embedder` trait is the extension point |
| Real LLM-backed agent runs | **Untested** | — | No hosted LLM API key is available; no hosted provider request was executed. Transport HTTPS, retries, rate limiting and SSE streaming are verified against local servers/fixtures |

## Multimodal preprocessing (`nyx_media`, P8)

Dependency-free crate (only `nyx_tensor` + `std`), Rust API (no `nyx_ai`
runtime binding yet). Independent fixtures and reference fingerprints are
generated by `benchmarks/ai/media_fixtures.py` (Pillow 12.3.0 + NumPy 2.5.2).

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Image decode: PNG (8-bit truecolour/greyscale/alpha, 1/2/4/8-bit greyscale & palette, palette tRNS), BMP 24/32 BI_RGB, PPM/PGM maxval 255 | Implemented | `crates/nyx_media/tests/media_test.rs` (10 tests) with 12 committed fixtures + 8 exact raw dumps from Pillow; `zlib`/`inflate` unit checks in the same suite | Own DEFLATE decoder (stored/fixed/dynamic Huffman), CRC-32 on every PNG chunk, Adler-32 check, full scanline unfiltering (None/Sub/Up/Average/Paeth); explicit `MediaError::Unsupported` for 16-bit PNG, Adam7 interlace, JPEG/GIF/WebP, non-BI_RGB BMP, 16-bpp BMP, PPM maxval != 255; truncated/corrupt inputs rejected |
| Image encode: PNG (filter-0, stored-block zlib, CRC chunks), PPM/PGM | Implemented | encode/decode round-trip tests for RGB/RGBA/grey/palette PNG and PPM/PGM | PNG encoder is uncompressed-size efficient, not a competitive compressor; round-trip verified by NYXO and Pillow |
| Image ops: `resize_nearest`, `resize_bilinear`, `center_crop`, `to_rgb`, `to_grayscale`, `to_tensor` `[C,H,W]` in `[0,1]`, `to_tensor_normalized`, `patchify`, `images_to_tensor` | Implemented | exact-byte matches vs Pillow decode and NumPy mirror (`resize_23x17.raw`, `resize_nearest_13x10.raw`), tensor/patch/grayscale unit checks | Bilinear: half-pixel centres, clamp-to-edge, f32 weights, round half away from zero; grayscale Rec.601 fixed point `round(0.299R+0.587G+0.114B)`; patchify `[N,C,P,P]` requires exact divisibility; single-threaded |
| Audio decode/encode: WAV PCM 8/16/24/32-bit, IEEE float32/64, WAVE_FORMAT_EXTENSIBLE (PCM/float), `encode_pcm16`, `to_mono`, `resample_linear` | Implemented | 4 WAV fixtures decoded against Python `wave`/NumPy (24-bit stereo, float32, 8-bit, PCM16 round-trip bit-exact), extensible-wrapper test, malformed/truncated/unsupported-tag tests, `media_fuzz_security.rs` (6 P13 tests) | Rejects odd data chunk for block size, bad block align, A-law/mu-law/ADPCM and non-PCM/float extensible subformats explicitly; linear resampling only. P13 (ADR-0024): `encode_pcm16` saturates `byte_rate`/`block_align` on hostile decoded metadata; `resample_linear` guards non-finite/out-of-range output, caps at `MAX_RESAMPLE_FRAMES = 100_000_000`, uses `checked_mul` + `try_reserve_exact` and returns `MediaError::Format` instead of panicking/over-allocating |
| Audio features: radix-2 `fft`, symmetric `hann_window`, `stft_magnitude`, `mel_filterbank` (HTK), `log_mel_spectrogram`, orthonormal `dct_ii` (MFCC) | Implemented | FFT vs naive DFT, STFT shape/error tests, log-mel + MFCC fingerprints vs NumPy f64 reference (1e-3 relative tolerance), large 10 s fixture test | Shared module `audio.rs`/`lib.rs`; f32 arithmetic; no centre padding; power spectrum; `ln(max(E,1e-10))`; no inverse FFT / windowed-sinc resampler / CQT |
| Multimodal benchmark rows (Domain D) | Implemented (4 matched rows) | `benchmarks/ai/harness/src/media.rs`, `python_baseline.py`, fixtures under `benchmarks/ai/fixtures/{image,audio}/` | Protocol 3.0 official rerun wins 4/4: `media.image.decode_png_1024x768` S = 1.408 (20.128 vs 28.349 ms), `media.image.resize_1024x768_to_256x192` S = 4.375 (5.205 vs 22.771 ms), `media.audio.logmel_10s_16k_80mel` S = 3.486 (6.205 vs 21.630 ms), `media.image.encode_png_256x192` S = 1.422 (0.1736 vs 0.24685 ms). Historical Protocol 2.5 baseline: resize win 3.751; losses PNG decode 0.321, log-mel 0.307, PNG encode 0.388 |
| JPEG/WebP/GIF, 16-bit PNG, interlaced PNG, MP3/FLAC/Opus, audio filters beyond linear | **Unavailable** | Explicit `MediaError::Unsupported` / unknown-magic tests | Never approximated or silently substituted |

## Data engineering (`nyx_data`, P9)

Dependency-free columnar engine (only dependency: `nyx_json`), pure Rust,
Rust API + benchmark harness (no `nyx_ai` runtime binding yet). Mission 3 adds
a bounded persistent worker pool (`pool.rs`, honouring `NYXO_NUM_THREADS`) used
for large deterministic gathers in filter/join and typed column fast paths;
results stay bit-identical to the serial paths. Directories:
`crates/nyx_data` (`value.rs`, `column.rs`, `csv.rs`, `jsonl.rs`, `table.rs`,
`pool.rs`, `lib.rs`), 18 integration tests in `tests/data_test.rs`, 7
deterministic fuzz-style tests in `tests/data_fuzz_security.rs` (P13) plus 1
doc-test.

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| Columnar storage: `Value` (`Null,Int,Float,Bool,Str`), `DataType`, `Column` (`Int/Float/Bool {values, valid}`; `Str {data arena, offsets, valid}`) | Implemented | `data_test.rs` constructors/column/table tests | Nulls tracked with a validity `Vec<bool>`; strings in one byte arena with `u32` offsets per column; typed constructors `from_ints/from_opt_ints/from_floats/from_opt_floats/from_bools/from_opt_bools/from_strs/from_opt_strs`; `Table::get`/`column_at`/`schema_string` |
| Filtering (`filter`, `filter_all`, `CmpOp`: Eq/Ne/Lt/Le/Gt/Ge/IsNull/IsNotNull) | Implemented | `data_test.rs` filter tests | Nulls compare false in filters; typed comparisons without per-row `Value` allocation; preserves row order |
| Sorting (`sort_by`, asc/desc keys, stable) | Implemented | `data_test.rs` sort tests incl. NaNs and nulls | Nulls always last; -0.0/NaN key canonicalisation; NaN after finite values; stable multi-key sort + gather into new columnar table |
| Group-by (`group_by`, `AggOp`: Count/CountAll/Sum/Mean/Min/Max) | Implemented | `data_test.rs` group-by vs brute-force reference | Groups emitted sorted ascending by key (nulls last); output key columns then `sum_*`/`mean_*`/`min_*`/`max_*`/`count_*`/`count_all`; Sum only Int/Float (all-null group = 0), Mean -> Float, Min/Max keep type, Count/CountAll -> Int; all-null Mean/Min/Max = null; f64 sums |
| Join (`JoinType::Inner/Left`, hash join) | Implemented | `data_test.rs` join vs nested-loop reference, null-key and duplicate-name tests | Requires identical key column types; null keys match null keys; output = left columns + right non-key columns; left order preserved (matches per left row in right order); duplicate output names are an error |
| CSV reader (`read_csv`/`parse_csv`) and writer (`to_csv`) | Implemented | `data_test.rs` CSV/quote/embedded-newline/NaN/error tests | Two-pass RFC 4180 parser: quotes, `""` escapes, embedded commas/newlines, CRLF/LF/CR, BOM strip, blank-line skip, unquoted empty = null, quoted empty = `""`, quoted numeric/bool parsed by value; header required, non-empty and unique; type inference Int -> Float -> Bool -> Str with promotion (Int+Float = Float, otherwise Str); NaN/inf/-inf special floats; strict errors with line numbers. Writer quotes when needed and uses Rust `{:?}` for floats |
| JSONL reader (`read_jsonl`/`parse_jsonl`) | Implemented | `data_test.rs` JSONL tests | Flat scalar objects only (nested objects/arrays rejected); missing key -> null; Int+Float -> Float else Str coercion; field order is first-seen union across rows |
| Deterministic train/test split (`split`) | Implemented | `data_test.rs` split tests | Seeded Fisher-Yates (splitmix64), fraction in (0,1), train rows = `round(n * fraction)` |
| Benchmark rows (Domain F) | Implemented (5 matched rows vs pandas 3.0.5) | `benchmarks/ai/harness/src/data.rs`, `python_baseline.py`, `results/comparison_m3.md` | Protocol 3.0 official rerun wins 5/5: `data.csv.read_200k_rows` S = 3.053 (121.23 vs 370.08 ms; 200,000x7 CSV, 8,176,974 bytes, exact `csv_fnv1a` `19393221b43a1c3b`), `data.filter_200k_rows` S = 2.450 (4.63 vs 11.35 ms), `data.group_sum_200k_rows` S = 2.202 (29.79 vs 65.60 ms), `data.sort_200k_rows` S = 1.433 (104.96 vs 150.42 ms), `data.join_inner_200k_20k` S = 1.848 (2.98 vs 5.51 ms); domain F geomean S = 2.128 (5/5 wins). Historical Protocol 2.5 baseline: 2/5 wins, geomean S = 1.023 (filter 0.732, sort 0.984 close, join 0.306) |
| Parquet/ORC/Avro, Arrow IPC/FFI, out-of-core streaming, arbitrary parallel operators, SQL layer, datetime/decimal/list dtypes | **Unavailable** | — | Not implemented; no claims. Mission 3 adds a bounded persistent worker pool (`pool.rs`, `NYXO_NUM_THREADS`-respecting) that accelerates only large deterministic gathers in filter/join; pandas is the only external data reference (Polars/PyArrow/DuckDB are not installed offline) |

## Graph optimisation and compiler integration

| Component | Status | Tests / evidence | Notes |
|---|---|---|---|
| `nyx_aig` IR, shape/dtype inference, JSON serialisation, executor with stats | Implemented | `nyx_aig/tests/aig_test.rs` (27 tests), example 07 | |
| Optimiser: constant folding, simplify, CSE, elementwise fusion, dead elimination; static specialisation | Implemented | aig_test.rs, example 07 (17→11 nodes) | Scope: straight-line tensor graphs; no automatic loop/control-flow lowering |
| Kernel selection/cache, memory plan, `CompiledGraph` | Implemented | aig_test.rs, example 07 | Kernel plan chooses among CPU implementations only |
| Explicit OpenCL graph execution (`nyx_aig::gpu`, P10) | Implemented (f32 subset) | `gpu_graph_test.rs` (8 tests), `gpu_graph_runtime.rs` (1 test), `10_gpu_graph.nyx`, example 07 section 7 | `GpuCompiledGraph::compile` optimises with GPU-safe passes (no elementwise fusion), then rejects any live node outside the f32 subset with `AigError::UnsupportedOp` (no CPU fallback); `run`/`run_device` execute on a real `GpuContext`/`GpuStream` via `GpuTensor` kernels; supported: equal-shape add/sub/mul, relu/sigmoid/tanh/silu/gelu, scalar add/sub/mul, 2-D matmul, reduce-all sum/mean/max, last-axis softmax/log_softmax, affine LayerNorm with 1-D tail. Runtime bridge: `Graph.compile_gpu()`, `Graph.run_gpu()`, `GpuCompiledGraph`, `graph.run_graph_gpu`, `graph.check_gpu_supported`. CPU `CompiledGraph` remains default and keeps fusion. No performance claim vs CPU was benchmarked; no Protocol 3.0 GPU-graph benchmark row exists (all 12 GPU benchmark rows are raw OpenCL operations and NYXO-ONLY) |
| CPU↔GPU dispatch (general opacity) | **Unavailable** | `gpu_graph_test.rs` compile-time rejection tests | Only the explicit subset above is dispatched; other ops (div/exp/broadcast/reshape/transpose/concat/axis reductions/rms_norm/embedding/clip/fused elementwise), non-f32 dtypes and CUDA are rejected explicitly, never silently run on CPU |
| CLI tooling: `nyxo new`/`doctor`/`deploy`/`verify` (P11, ADR-0022) | Implemented (narrow subset) | 5 `tooling` unit tests + 10 CLI integration tests (`nyxo_cli/tests/tooling.rs`, +2 P13 manifest/symlink cases) | `nyxo.json` project manifest (not the `nyxo.toml` package manager), `doctor` human/JSON environment + project/bundle validation, deployment bundles with `app/` payload + launchers + SHA-256 manifest, `verify` integrity checks (no signing). `--aot` fails explicitly when no C compiler is on PATH. P13 (ADR-0024): `verify` rejects symlinked `app`/payload/executable/intermediate components (via `symlink_metadata`) and non-regular files, and rejects malformed paths, duplicate entries, bad SHA/byte fields and AOT/executable mismatches |
| VS Code extension CLI integration (P12, ADR-0023) | Implemented; headless smoke only | `npm run compile` (`tsc` 5.9.3), `npm run smoke` (11 commands registered, CLI-backed tests/deploy+verify/doctor/profile), `vsce package` 3.9.2 | New commands `formatDocument`, `profileFile`, `runTests`, `deployBundle`, `runDoctor`; GPU-graph hovers; no live VS Code window available on the build host; `.vsix` rebuilt in place |
| Security hardening and deterministic fuzz-style regressions (P13, ADR-0024) | Implemented | `security_hardening_test.rs` (10), `json_fuzz_security.rs` (6), `data_fuzz_security.rs` (7), `media_fuzz_security.rs` (6), `nyxo_cli/tests/tooling.rs` (+2); 432 workspace tests pass | Shared header/URL/framing validation for WinHTTP + TCP transports, `allow_network` enforcement with sandbox, normalised secret-key redaction, symlink-safe bundle verification, WAV metadata/resample guards; seeded xorshift PRNG only, no new dependencies, no benchmark/protocol change. Limits remain: no OS sandbox, integrity-not-signing, bounded (not exhaustive) fuzz corpora |
| Native SSA scalar CSE (`local_cse_pass`) + SSA→`nyx_aig` float-region planning (`NYXO_AI_PLAN=1`) | Implemented | 3 regression tests in `native_passes.rs` | Planning is diagnostics-only; codegen unchanged |
| AOT tensor compiler (`import nyx_ai` in `nyxo build --aot`) | Implemented | 4 `p3_aot_*` regression tests in `native_passes.rs`, `examples/ai/09_aot_tensors.nyx`, 24-case static-validation batch | Boxed `NxV`/`NxTensor*` C runtime (`nx_ai_call_fn`, `nx_ai_method_t`, `nx_ai_fused_f32`); static shape/dtype validation, `cuda_available`/`gpu_available` and CPU device folds, tensor introspection folding, f32 elementwise fusion into one C loop; no `Var`/`nn`/formats/agents, no OpenCL in AOT, no exceptions/slices; 18/18 ordinary AOT checksums unchanged |
| Unified `nyx_uir` IR, verifier, reference interpreter, optimiser, memory plan (M5) | Implemented | `nyx_uir/tests/uir_core.rs` (16 tests), 10,006 source lines | General values (Int/BigInt/Float/Complex/Str/Bytes/containers/objects/closures/exceptions/modules) + tensors with dtype/shape/layout/device/ownership/quantisation; scalar/tensor/cross-domain passes with measured `OptReport`; F64-only single-use fusion; liveness slot reuse |
| UIR AOT (`asm_x64`) + tiered JIT (`jit`) (M5) | Implemented (scalar subset) | `nyx_uir/tests/uir_backends.rs` (6 tests), `nyx_runtime/tests/uir_pipeline.rs` (6 tests), Protocol 5.0 rows | MASM `ml64` + GNU `ld` + MinGW CRT; zero C compiler needed; AOT has no interpreter fallback; JIT profiles, compiles hot functions to DLL, supports argument guards/deopt/invalidate/reprofile/cache/interpreter fallback; BigInt/tensors/containers/closures/IO ineligible with explicit reasons |
| Strategy/coverage + `nyxo coverage`/`nyxo strategy` (M5) | Implemented | `nyxo_cli/tests/unified_cli.rs` (8 tests), `nyx_runtime/src/unified.rs`, release CLI probes | Observable per-function plans, overrides with honest fallback notes, captured output/steps, standalone AOT run, JSON; `Gpu` override reports CPU fallback (UIR is CPU-only) |
| Legacy native IR -> UIR bridge and `nyx_aig` -> UIR bridge (M5) | Implemented | `nyx_runtime/tests/uir_pipeline.rs` (6), `nyx_aig/tests/uir_bridge_test.rs` (4), `uir_backend_env.rs` (1) | Legacy AOT uses UIR backend when `NYXO_AOT_BACKEND=uir` or no C compiler; AIG raises all live ops to UIR, `run_uir`/`NYXO_AIG_BACKEND=uir\|unified`, `run_legacy` explicit; all 9 Protocol 5.0 pairs bit-identical, UIR slower on 7/8 AIG rows |

## Benchmarks

| Component | Status | Evidence | Notes |
|---|---|---|---|
| Protocol 5.0 unified compiler/runtime/AIG/training campaign (M5) | Implemented and audited | 25 rows (24 matched + 1 NYXO-ONLY), 4 ABBA blocks, 30 reps/run, 307 checks, 0 failed, `audit_ok=true`; `benchmarks/ai/results/comparison_m5.*`, `mission5_manifest.json`, `MISSION_5_SCORECARD.md`, `results/raw_m5/` | 5 WIN / 19 LOSS / 0 TIE / 1 NYXO-ONLY / 0 INVALID; manual CPython/NumPy references; 9 supplementary pairs including fusion regression (+35.69%) and 7/8 slower AIG->UIR pairs; protocol SHA-256 `9b7fa427...` frozen before campaign |
| Permanent CPU benchmark harness (kernels, quantized matmul, fused attention, transformer block, model inference + engine, training/gradcheck/grad-accum/checkpoint steps, agents/RAG/vector, ANN, SSE, tool batches, media preprocessing, columnar data operations) | Implemented | `benchmarks/ai/harness` (incl. `m5.rs`), 63 CPU rows + 12 GPU rows (Protocol 3.0) and 25 M5 rows; Protocol 3.0: 4 ABBA blocks, ≥120 pooled samples/side for matched rows | Release build, offline; Protocol 3.0 outputs: `mission3_manifest.json` (75 entries), `benchmark_protocol_m3.json` (75 rows; 63 matched + 12 GPU NYXO-only), `MISSION_3_SCORECARD.md`. Historical Protocol 2.5 and 4.0 artifacts preserved untouched |
| Python/NumPy/OpenBLAS + Pillow + ONNX Runtime + pandas reference harness with identical inputs/output verification | Implemented | `benchmarks/ai/python_baseline.py`, `python_baseline_m3.py`, `python_m3_training.py`, `python_m3_agents.py`, `onnx_graph.py`; Protocol 3.0 75/75 rows PASS, 785 checks, 0 failed | 38 original matched rows: NumPy 2.5.2 + OpenBLAS 0.3.34 + Pillow 12.3.0 + zlib + pandas 3.0.5 + ONNX Runtime 1.30.0 CPUExecutionProvider. 25 new matched rows: manual independent NumPy/stdlib references (training, gradcheck, optimizer, checkpoints, quantized model, retriever, agent runtime, tool dispatch/batches, streaming, workflow, ANN, SSE) |
| GPU benchmarks (OpenCL) | Implemented (real device execution) | `harness/src/gpu.rs`, 12 rows, 4 blocks pooled; every row verified vs native CPU | Cold/warm context + program build, 4 MiB H2D/D2H, add/SiLU 1M, GEMV, GEMM 512x512, sum 1M, softmax, LayerNorm, fused attention; headline = OpenCL event profiling time, host e2e separate; device self-test required before any row; NYXO-ONLY (no GPU reference framework; no CUDA), never counted as wins/losses |
| NYXO vs NumPy/OpenBLAS/CPython/Pillow/ONNX Runtime/pandas on the reference host (6 separate domains, no combined score) | Protocol 3.0: 59 WIN / 1 LOSS / 3 TIE matched (59/1/3/0 over 63) + 12 NYXO-ONLY GPU; old 38 rows 36/0/2, new 25 rows 23/1/1 | `results/comparison_m3.md` / `comparison_m3.json` (protocol 3.0); `results/comparison.md` (historical protocol 2.5) | Protocol 3.0: A 24 rows (12 matched: 11 WIN, 1 TIE; 12 GPU NYXO-only; geomean S = 1.577), B 9 WIN (geomean 3.441), C 16 WIN (geomean 5.421), D 15 rows 13 WIN / 1 LOSS / 1 TIE (geomean 1.651), E 6 rows 5 WIN / 1 TIE (geomean 2.029), F 5 WIN (geomean 2.128). Remaining non-win: row 50 ANN incremental update LOSS S = 0.0187; ties rows 3 LayerNorm 1.041, 39 filtered VectorIndex 0.971, 52 sequential tool batch 0.991. Historical Protocol 2.5 baseline: 13/38 wins, 24 losses, 1 close |
| Pre-registered validation / self-checks (`self_check` in protocol) | Implemented | `compare_results_m3.py` validates every row's protocol validation object, all 785 checks across 75 rows PASS (0 failed) | Protocol 3.0 matched rows use reconstructed output fingerprints/semantic checks against references plus NYXO self-checks where declared; GPU rows verified vs CPU. Historical Protocol 2.5 `compare_results.py` validated 14 NYXO-only self-check rows, all PASS |

## Test inventory (AI additions)

| Suite | Count |
|---|---|
| `nyx_tensor` integration tests | 15 CPU + 10 GPU (`gpu_tests.rs`) `#[test]` functions |
| `nyx_autograd` integration tests | 16 (13 `autograd_tests.rs` + 3 `gradcheck_api_test.rs`) |
| `nyx_nn` unit tests (in-crate) | 16 (quant 10, attention/infer/other 6) |
| `nyx_nn` integration tests | 81 (50 existing + 18 `p4_test.rs` + 5 `p4_interop_test.rs` + 6 `p5_training_test.rs` + 2 added to `tokenizer_test.rs`) |
| `nyx_json` integration tests | 10 (4 `json_edge_test.rs` P7 + 6 `json_fuzz_security.rs` P13) |
| `nyx_media` integration tests | 16 (10 `media_test.rs` P8 + 6 `media_fuzz_security.rs` P13; PNG/BMP/PPM/WAV decode + ops + FFT/STFT/mel/MFCC + inflate boundaries + seeded mutations/hostile metadata) |
| `nyx_data` integration tests + doctest | 25 (18 `data_test.rs` P9 + 7 `data_fuzz_security.rs` P13; columns, filters, sort, group-by, join, CSV/JSONL, split, 4,000-row benchmark-shaped ops, seeded mutations) + 1 doctest |
| `nyx_agents` unit tests (in-crate) | 12 (2 ANN, 2 provider, 6 SSE, 2 WinHTTP) |
| `nyx_agents` integration tests | 95: `provider_tools_test` 18, `rag_test` 12, `agent_workflow_test` 19, `p6_transport_test` 21, `p6_ann_test` 5, `p6_agents_test` 10, `security_hardening_test` 10 (P13) |
| `nyx_aig` integration tests | 35 (27 `aig_test.rs` + 8 `gpu_graph_test.rs`) + 5 M5 (`uir_bridge_test.rs` 4, `uir_backend_env.rs` 1) |
| `nyx_uir` integration tests (M5) | 22 (16 `uir_core.rs` + 6 `uir_backends.rs`) |
| `nyx_runtime` UIR pipeline tests (M5) | 6 (`uir_pipeline.rs`) |
| `nyxo_cli` unified CLI tests (M5) | 8 (`unified_cli.rs`) |
| `nyx_runtime` AI cases (`.nyx`, byte-exact expected output) | 10 programs + harness test (`10_gpu_graph.nyx` added) |
| `nyx_runtime` GPU graph runtime integration test | 1 (`gpu_graph_runtime.rs`, skips explicitly if no OpenCL GPU) |
| `nyx_runtime` AI runtime unit tests in `src/ai/*` | included in crate test total |
| Native AI integration tests (`native_passes.rs`) | 7 (3 CSE/planning + 4 AOT tensor compiler) |
| Executable `.nyx` examples (`examples/ai/`) | 10 (09 runs under interpreter and AOT) |
| Benchmark harness rows (NYXO CPU + GPU) / matched reference rows (Protocol 3.0) | 63 + 12 / 63 (38 original + 25 new); 12 GPU remain NYXO-only |
| Independent interop fixtures (`crates/nyx_nn/tests/fixtures/p4/`) | 101 files generated by `benchmarks/ai/interop_fixtures.py` |
| Multimodal fixtures (`crates/nyx_media/tests/fixtures/` + `benchmarks/ai/fixtures/`) | 22 expected entries + 11 raw dumps + 2 benchmark fixtures generated by `benchmarks/ai/media_fixtures.py` |

Total workspace tests after P6: **340 passed, 0 failed, 0 ignored**
(`cargo test --offline --workspace`, 2026-12-28; 48 tests added over the P5
total of 292: 12 nyx_agents unit tests + 36 P6 integration tests); existing
non-AI tests remain in place and unchanged.

Total workspace tests after P7: **350 passed, 0 failed, 0 ignored**
(`cargo test --offline --workspace`, 2026-12-28; 10 tests added: 4 `nyx_json`
edge tests, 2 tokenizer fast-path/round-trip tests, 2 vector heap/reference
tests, 2 quantized packed-panel parity tests).

Total workspace tests after P8: **360 passed, 0 failed, 0 ignored**
(`cargo test --offline --workspace`, 2026-12-28; 10 `nyx_media` integration
tests added; 48 test suites).

Total workspace tests after P9: **379 passed, 0 failed, 0 ignored**
(`cargo test --offline --workspace`, 2026-12-28; 18 `nyx_data` integration
tests + 1 `nyx_data` doctest added; 51 test binaries/doc-test harnesses;
existing non-AI and AI tests unchanged).

Total workspace tests after P10: **388 passed, 0 failed, 0 ignored**
(`cargo test --offline --workspace`, 2026-12-28; 8 `nyx_aig` GPU graph tests +
1 `nyx_runtime` GPU graph runtime test added; 10th `ai_cases` program added
inside the existing corpus test; existing non-AI and AI tests unchanged).

Total workspace tests after P11 (CLI/deployment, ADR-0022): **401 passed,
0 failed, 0 ignored** (`cargo test --offline --workspace`, 2026-12-28; 5
`tooling` unit tests in `nyx_runtime` + 8 CLI integration tests in
`nyxo_cli/tests/tooling.rs` added; existing tests unchanged).

Total workspace tests after P12 (VS Code extension, ADR-0023): **401 passed,
0 failed, 0 ignored** (TypeScript/extensions changes only; no cargo tests
added).

Total workspace tests after P13 (security hardening, ADR-0024): **432 passed,
0 failed, 0 ignored** (`cargo test --offline --workspace`, 2026-12-28; 31
tests added: 6 `nyx_json` fuzz-style, 7 `nyx_data` fuzz-style, 6 `nyx_media`
fuzz-style, 10 `nyx_agents` security hardening, 2 `nyxo_cli` bundle
manifest/symlink integration tests; existing tests unchanged).

Total workspace tests after Mission 3 (Protocol 3.0, ADR-0025): **432 passed,
0 failed, 0 ignored** (`cargo test --offline --workspace`; regression gate
re-run on the Mission 3 tree, 432-test baseline preserved, no tests added or
removed). `cargo check --offline --workspace` exits 0. `cargo fmt --check`
could not run because `rustfmt`/`cargo-fmt.exe` is not installed for the GNU
toolchain on this host. The corpus (163 output + 17 error cases) and 10 AI
`.nyx` cases pass inside the suite; no separately named "20 differential
harnesses" target exists in the repository.

Total workspace tests after Mission 4 (Protocol 4.0, ADR-0026): **464 passed,
0 failed, 0 ignored** across 63 result lines (`cargo test --offline
--workspace`; +32 over the Mission 3 432-test baseline). Added tests: 16
`nyxo_api.rs`, 4 `nyxo_media.rs`, 2 `mission4_examples.rs`, 4
`nyx_media/tests/video_test.rs`, 2 `nyxo_cli/tests/ai_cli.rs`, 3 inline
`tooling` unit tests and 1 new `optim_losses_test` case (7 total). The 12 AI
`.nyx` cases (including `11_nyxo_four_line` and `12_nyxo_media`), the 180-case
corpus and the six Mission 4 examples A–F pass; `cargo check --offline
--workspace` exits 0; the release CLI build exits 0 with 79 `nyx_runtime`
warnings. `cargo fmt --check` was blocked at Mission 4 (rustfmt absent for the
GNU toolchain on this host).

Total workspace tests after Mission 5 (Protocol 5.0, ADR-0027): **505 passed,
0 failed, 0 ignored** across 71 result lines (`cargo test --offline
--workspace`; +41 over the Mission 4 464-test baseline). Added tests: 22
`nyx_uir` (16 `uir_core.rs` + 6 `uir_backends.rs`), 5 `nyx_aig` (4
`uir_bridge_test.rs` + 1 `uir_backend_env.rs`), 6 `nyx_runtime` UIR pipeline
(`uir_pipeline.rs`), 8 `nyxo_cli` unified CLI (`unified_cli.rs`). The 180-case
corpus, 12 AI `.nyx` cases and Mission 4 examples remain unchanged and pass;
`cargo check --offline --workspace` exits 0; `cargo fmt --all -- --check`
exits 0; the release CLI build exits 0 with 80 `nyx_runtime` warnings
(unrelated pre-existing warnings, not cleaned up). The rebuilt release CLI
(`E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe`, 20,341,880 B, SHA-256
`a5ed0badddccfe920a41b5ec9c1a8167913cce7916a2a408112e6d322a36e5b2`) passed
the `coverage` and `strategy` probes recorded in the Mission 5 final report;
the frozen `release/nyxo.exe` (14,569,919 B, SHA-256
`ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`) is
untouched.

Total workspace tests after Project Eternity (Protocol 6.0, ADR-0028):
**507 passed, 0 failed, 0 ignored** across 71 result lines
(`cargo test --offline --workspace -j 1`; +2 over the Mission 5 505-test
baseline: two new `nyx_uir` tests for the tiled fused evaluator and the
broadcast-aware fusion cost model). F64 slice assertions were added inside an
existing `nyx_tensor` test and the reusable phi buffer is exercised by existing
loop/recursion tests. The 180-case corpus, 12 AI `.nyx` cases and Mission 4 examples
(A-F, refreshed with the release binary) pass. `cargo fmt --all -- --check`
exits 0; release CLI and harness binaries are listed above; frozen
`release/nyxo.exe` remains untouched.

Total workspace tests after Mission 7 (Protocol 7.0, ADR-0029): **522 passed,
0 failed, 0 ignored** across 73 result lines (`cargo test --offline --workspace
-j 1`; +15 over the Project Eternity 507-test gate: 5 `vecmath` unit tests, 5
`nyx_tensor/tests/simd_row_kernels.rs` tests and 5 new `nyx_uir` fused
evaluator edge tests). `cargo fmt --all -- --check` exits 0; the release build
produces `nyxo.exe` 20,414,501 B (SHA-256
`be4cbcb5bccf1bd46b80add887bbdbdc645d7d66fa2e938b111e0a8f58f0a289`),
`nyx_ai_bench_m7.exe` 4,537,577 B (SHA-256
`d0ad90e0f0914f871abdde6cfe1a22dd585052321e108894058ff1852c956a14`) and
`nyx_ai_bench.exe` 4,518,746 B (SHA-256
`93149f896963136a12304e76634dfc6b4e6af8be4b1535ebba1cfa58f0c30cd6`) with 80
pre-existing `nyx_runtime` warnings and 0 errors; frozen `release/nyxo.exe`
remains untouched.
