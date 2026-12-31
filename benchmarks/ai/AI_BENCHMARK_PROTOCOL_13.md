# NYXO AI Benchmark Protocol 13.0 - Three-Way Paired Verification of Iteration 6 General x64 Graph-Colouring Register Allocation

Status: **executed and audited (2026-12-31 UTC; local 2027-01-01)** - the
campaign ran to completion with `audit_ok=true` (25/25 rows valid, 326/326 row
checks passed, 0 failed, 9/9 protocol-audit checks and 11/11 global checks
passed, 344/344 frozen-history hashes verified) and the results below are taken
from `compare_results_m13.py` output. The JSON specification remains
authoritative. This report records three important disclosures: (1) the host
was not quiet during the campaign, and although the Iteration 6 native rows
show large paired gains, 2 unchanged tensor rows have a frozen strict SLOWER
verdict and 4 unchanged tensor/training rows have a frozen strict FASTER verdict,
so those non-native contrast verdicts cannot be attributed to the Iteration 6
code changes; (2) `m5.aig_uir.matmul.256x256_f32` is a frozen strict LOSS
against the pinned Python reference on both NYXO sides; (3) a full workspace
test run during heavy host contention had four timing-sensitive failures in
`nyx_agents`, while the previously failing tests passed when re-run in
isolation (the final workspace verification is recorded in
`docs/NYXO_WORLD_LEADING_AI_OBJECTIVE.md`).

Machine-readable specification: [`benchmark_protocol_m13.json`](benchmark_protocol_m13.json)
(SHA-256 `8e30b98465171fe8f1afbb68a9873bba99e5d5a4a9cec37d728403ba7911f4e1`).
The JSON is authoritative if this narrative differs in wording.

Protocol 13.0 does **not** modify, re-run in place, or re-label any Protocol
2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0 or 12.0 artifact. All
historical protocol files, raw blocks, manifests, scorecards, reports, frozen
harness sources and frozen scripts stay byte-identical; 344 of their SHA-256
hashes (297 inherited from Protocol 12.0 plus the 47 Protocol 12.0 evidence
files) are pinned in the Protocol 13.0 JSON and re-verified by
`compare_results_m13.py` before any result is accepted.

## 1. Purpose and scope

Protocol 13.0 re-measures the inherited 25-row `m5.*` compiler / runtime /
tensor / training matrix after the Iteration 6 changes, with a paired
code-change contrast against the exact frozen Protocol 12.0 primary binary:

- **General native x64 graph-colouring register allocator.** In
  `crates/nyx_uir/src/asm_x64.rs`, the native MASM backend replaces its
  spill-everything scalar mapping with a general allocator for the supported
  Int/Bool/F64/F32/None scalar classes. It uses 7 callee-saved general-purpose
  registers (`rbx`, `rsi`, `rdi`, `r12`-`r15`) and 10 callee-saved XMM
  registers (`xmm6`-`xmm15`), computes exact CFG liveness with phi operands
  modelled as uses on incoming edges, builds same-class interference edges at
  each definition, phi destination, parameter and live-range boundary, and
  colours greedily in deterministic descending-degree order. Values that
  cannot be coloured remain in their dedicated stack slot, so register
  pressure changes speed, never semantics. All phi destinations and all
  parameters are kept in distinct registers, parallel-copy phi moves are
  handled explicitly, and each generated function saves/restores exactly the
  callee-saved registers it uses. The allocator is bounded
  (`MAX_REGALLOC_VALUES = 8192` values) and falls back to stack slots for
  larger functions or non-scalar value classes. The supported native subset
  is unchanged (BigInt, strings/containers/tensors/IO and float Mod are still
  rejected or fall back explicitly).
- **Native `RangeCond` step==0 fix.** The MASM lowering of `RangeCond` tested
  only the sign of the step and treated zero like a positive step. It now
  checks `test rdx, rdx; js negative; jz zero` before the forward comparison,
  returning false for step zero for every input, matching the interpreter and
  reference semantics.
- **Interpreter phi-copy coalescing termination fix.** In
  `crates/nyx_uir/src/interp.rs`, `coalesce_and_schedule` could oscillate
  forever when sinking parallel phi-swap copies (each copy's last use was the
  other copy). The per-block move-sinking loop now has a bounded budget
  (`n * (n + 1)` moves for `n` ops in the block), preserving the final schedule
  and all outputs while guaranteeing termination. This was found by the new
  parity suite and is a correctness fix, not a benchmark-specific rule.
- **New register-allocator parity suite.** `crates/nyx_uir/tests/uir_regalloc.rs`
  adds 6 tests (plus helpers) covering GPR register pressure and spills,
  XMM/F64 pressure and float phi moves, parallel-copy phi swap and 3-cycle
  rotation CFGs, live values across calls and recursion with callee-saved
  save/restore checks, scalar casts/ops/builtins/`RangeCond` (including
  step==0) across interpreter/JIT/AOT, and variadic print parity. Float
  results are compared bit-for-bit (`to_bits()`), and every test requires the
  native decision plus interpreter equality.
- **No tensor/AIG/autograd/optimizer changes.** No AIG/UIR optimizer pass,
  tensor kernel, fused evaluator, autograd rule or optimizer step was edited
  in Iteration 6. The only production files changed are
  `crates/nyx_uir/src/asm_x64.rs` and `crates/nyx_uir/src/interp.rs`; the
  workspace manifest adds the new `benchmarks/ai/harness_m13` member.

The campaign compares three sides on the same host, rows, shapes, dtypes and
algorithms:

- `m13`: current Iteration 6 code + Protocol 13.0 `harness_m13` timing
  (primary candidate);
- `m12_control`: the exact frozen Protocol 12.0 primary binary
  (`nyx_ai_bench_m12`, SHA-256
  `f7a4cf72b3f9640a36fb1c13022d792b5213fefd638b7efbf46090214bb38313`,
  11,262,539 bytes, frozen `harness_m12` timing, protocol 12.0 metadata),
  reused unchanged and **not rebuilt**, as the exact Iteration 5 control;
- `python_m5`: pinned unchanged `python_baseline_m5.py` manual CPython 3.14.7 /
  NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 reference (24 matched rows).

`harness_m13` differs from `harness_m12` only in metadata/comments: package
and binary `nyx_ai_bench_m13`, harness crate path `benchmarks/ai/harness_m13`,
protocol version `13.0`, timing-methodology text and header strings. The timed
region of every row, warm-up (3), measured reps (30) and correctness checks
outside the timed closures are unchanged. The `m13` vs `m12_control` contrast
therefore isolates the Iteration 6 code changes under identical timing
methodology. The Python reference is unmodified since Protocol 5.0.

## 2. Campaign design and provenance

- 8 blocks x 3 fresh processes per block = 24 child processes, ABBA order:
  - block 1: `m13 -> m12_control -> python_m5`
  - block 2: `python_m5 -> m12_control -> m13`
  - block 3: `m13 -> m12_control -> python_m5`
  - block 4: `python_m5 -> m12_control -> m13`
  - block 5: `m13 -> m12_control -> python_m5`
  - block 6: `python_m5 -> m12_control -> m13`
  - block 7: `m13 -> m12_control -> python_m5`
  - block 8: `python_m5 -> m12_control -> m13`
- 25 rows per NYXO run (`--only m5`) and 24 matched rows per Python run;
  8 blocks x 30 reps = 240 pooled per-rep samples per side per matched row
  (and 240 per NYXO side for the NYXO-only AOT row).
- Campaign window: 2026-12-31T20:54:27.963160+00:00 to
  2026-12-31T20:55:39.200030+00:00 (about 71 s).
- Raw files and logs: `benchmarks/ai/results/raw_m13/block{1..8}_{m13,m12_control,python_m5}.json`
  and `results/raw_m13/logs/` (24 logs), plus
  `results/raw_m13/campaign_run.json` with step commands, exit codes, elapsed
  times, SHA-256 of every output, source hashes (17 entries), binary hashes
  and host process snapshots.
- Environment: NYXO children run with `PYTHONUTF8=1` and
  `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS`,
  `RAYON_NUM_THREADS` removed; Python children run with `PYTHONUTF8=1`,
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`. Both NYXO binaries are
  release builds with `nyx_tensor_threads=8`; `m13` declares `harness_m13` /
  `nyx_ai_bench_m13` / protocol 13.0 and `m12_control` declares frozen
  `harness_m12` / `nyx_ai_bench_m12` / protocol 12.0.
- Binaries:
  - primary `E:/nyxo-target/scratch_objective/nyx_ai_bench_m13_frozen.exe`
    (SHA-256 `72a6fec8e202c32df5e91217e7b832790f345932a534c707d714850a04a08866`,
    11,298,891 bytes), pinned in the protocol as
    `compiler_config.primary_m13`; built from the Iteration 6 workspace on top
    of commit `11b9c86277802c6c993173d347b8e00bf23f2aa0` with
    `cargo build --release --offline -p nyx_ai_bench_m13`. A pre-campaign smoke
    run compared all 25 rows' non-timing values/fingerprints/extras with the
    frozen `m12_control` binary: 0 mismatches, and `m13` declared provenance
    `harness_m13` / `nyx_ai_bench_m13` / `13.0`.
  - control `E:/nyxo-target/scratch_objective/nyx_ai_bench_m12_frozen.exe`
    (SHA-256 `f7a4cf72b3f9640a36fb1c13022d792b5213fefd638b7efbf46090214bb38313`,
    11,262,539 bytes), pinned in the protocol as
    `compiler_config.control_m12_control`; this is the exact frozen Protocol
    12.0 primary binary, re-used byte-for-byte, not rebuilt.
- **Historical lost m11 disclosure (carried forward, untouched).** The original
  Protocol 11.0 `m11` binary was overwritten during Iteration 5 development
  builds and is unrecoverable; Protocol 12.0 used a disclosed source-equivalent
  clean rebuild of commit `6dbdac0` as its control. Protocol 13.0 does not rely
  on that rebuild: its control is the pinned exact Protocol 12.0 primary binary
  (`m12_control`). All Protocol 12.0 artifacts and the original lost-binary
  disclosure remain byte-identical in frozen history.

## 3. Validation and classification rules

`compare_results_m13.py` re-reads all 24 raw block files and
`campaign_run.json` and enforces:

- all 344 pinned frozen-history hashes match (Protocols 2.5-12.0 including
  every Protocol 12.0 protocol/harness/raw/comparison/audit/manifest/scorecard/
  report file); all historical protocol files are present and unchanged,
  including the new `historical_protocol_12_0_artifacts_present` global check;
- campaign manifest: `ok=true`, 8 blocks, 24 steps in declared ABBA order, all
  exit 0, written, SHA-256 matching raw files, current source hashes and
  distinct binary hashes for `m13` and `m12_control` matching the pins in the
  protocol (`primary_m13`, `control_m12_control`);
- per-side provenance: each NYXO raw file declares its own harness crate,
  package, protocol version and timing-methodology revision (`m13` ->
  `harness_m13` / `nyx_ai_bench_m13` / `13.0`, `m12_control` -> frozen
  `harness_m12` / `nyx_ai_bench_m12` / `12.0`); all 8 blocks per side declare
  identical environment, hardware, CPU/OpenCL facts and release profile;
- row sets and order match the protocol (25 NYXO rows, 24 Python rows), no
  duplicates; per-block arithmetic (`total_ms`, median `per_iter_ms`, `rate`,
  statistics) recomputed from raw samples; 30 finite positive samples per row;
- deterministic fields/extras are constant across blocks; metadata
  `required_equals`/`required_min`/`required_contains` hold on every side and
  block; MLP-ReLU optimizer metadata expectations are identical for `m13` and
  `m12_control` (graph 8 nodes / 1 fused group / 3 changes; UIR 8 values / 0
  fused regions / 0 fused elementwise ops / 2 rounds);
- scalar results match the Python reference exactly; fingerprints (numel,
  first/sum/abs_sum) agree with the reference within
  `2e-4*max(1,|a|,|b|)+1e-5`; legacy/UIR pair fingerprints are bit-identical
  on each side and unfused/fused `elem_chain` pair fingerprints agree within
  tolerance; training-step parameters/loss checks and NYXO-only AOT row
  checks pass;
- strict classification: matched WIN iff S > 1 with bootstrap 95% CI low > 1
  and Mann-Whitney p < 0.01; LOSS iff S < 1 with CI high < 1 and p < 0.01;
  otherwise STATISTICAL TIE; NYXO-ONLY is never a win/loss; any failed check
  is INVALID. The `m13` vs `m12_control` code contrast uses the same strict rule
  (FASTER/SLOWER/NO SIGNIFICANT DIFFERENCE) and is NYXO-internal attribution
  only. No cross-tier pooled headline is produced.

Row-check count is 326: 325 base checks plus one optional auxiliary
`close_comparison_min_101_pooled_reps` check emitted for
`m5.aig_legacy.matmul.256x256_f32` (its `m12_control` S vs reference is 1.0453,
inside the 0.95-1.05 close-comparison band); pooled counts are 240/240. Every
emitted check passed (0 failed), all 25 rows are valid, 11/11 global checks and
9/9 protocol-audit checks passed, and there are 0 on-disk hash mismatches.

## 4. Results

### 4.1 Primary side `m13` vs pinned Python reference

**23 WIN / 1 LOSS / 0 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 4.099121** (n=24, context only).

Tier geomeans: runtime **4.1974** (5W), native **37.3003** (2W), end-to-end
**2.2216** (1W + 1 NYXO-ONLY AOT), integrated **3.2079** (15W / 1L). Domain
geomeans: unified compiler/runtime 7.8351 (7W + 1 NYXO-ONLY), ML training
2.2216 (1W), numerical computing 3.2079 (15W / 1L).

The single strict LOSS is `m5.aig_uir.matmul.256x256_f32`: m13 median
0.86255 ms vs Python 0.64435 ms, S = 0.7470, CI [0.679, 0.792], p = 3.0e-06.
The control `m12_control` also records LOSS on the same row (0.81725 ms,
S = 0.7884). This is an unresolved NYXO weakness, not a new Iteration 6
regression: UIR matmul is slower than the legacy matmul row on both sides
(see Section 4.3 and the pair table in Section 4.4).

| # | Benchmark | Tier | m13 ms | ref ms | S (m13) | 95% CI | Class (m13) | m12_control ms | S (m12_control) | Class (m12_control) |
|---:|---|---|---:|---:|---:|---|---|---:|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | 1.75315 | 25.17285 | 14.3586 | [12.817, 15.890] | NYXO WIN | 1.90440 | 13.2183 | NYXO WIN |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | 0.41260 | 22.35655 | 54.1846 | [51.585, 59.365] | NYXO WIN | 1.43670 | 15.5610 | NYXO WIN |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | 6.18335 | - | - | - | NYXO-ONLY | 7.90770 | - | NYXO-ONLY |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00230 | 0.00555 | 2.4130 | [2.250, 3.677] | NYXO WIN | 0.00220 | 2.5227 | NYXO WIN |
| 4 | `m5.uir.scalar.float_loop.jit` | native | 0.89325 | 22.93620 | 25.6772 | [23.561, 34.508] | NYXO WIN | 2.01430 | 11.3867 | NYXO WIN |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00500 | 0.01670 | 3.3400 | [2.900, 3.434] | NYXO WIN | 0.00450 | 3.7111 | NYXO WIN |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | 0.25425 | 0.92435 | 3.6356 | [2.758, 3.963] | NYXO WIN | 0.29045 | 3.1825 | NYXO WIN |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | 0.25745 | 0.79725 | 3.0967 | [2.920, 3.487] | NYXO WIN | 0.28300 | 2.8171 | NYXO WIN |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.05055 | 0.11230 | 2.2216 | [2.091, 2.316] | NYXO WIN | 0.06620 | 1.6964 | NYXO WIN |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.48390 | 0.62020 | 1.2817 | [1.136, 1.470] | NYXO WIN | 0.59330 | 1.0453 | STATISTICAL TIE |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | 0.86255 | 0.64435 | 0.7470 | [0.679, 0.792] | NYXO LOSS | 0.81725 | 0.7884 | NYXO LOSS |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.06705 | 0.58100 | 8.6652 | [8.387, 9.664] | NYXO WIN | 0.06890 | 8.4325 | NYXO WIN |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | 0.06745 | 0.54760 | 8.1186 | [7.895, 9.068] | NYXO WIN | 0.06965 | 7.8622 | NYXO WIN |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.01360 | 0.21550 | 15.8456 | [14.986, 16.689] | NYXO WIN | 0.01330 | 16.2030 | NYXO WIN |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.01430 | 0.19630 | 13.7273 | [13.060, 14.176] | NYXO WIN | 0.01330 | 14.7594 | NYXO WIN |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.01210 | 0.08365 | 6.9132 | [6.602, 7.246] | NYXO WIN | 0.01135 | 7.3700 | NYXO WIN |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.01180 | 0.08310 | 7.0424 | [6.748, 7.190] | NYXO WIN | 0.01150 | 7.2261 | NYXO WIN |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.50910 | 0.64430 | 1.2656 | [1.167, 1.371] | NYXO WIN | 0.51980 | 1.2395 | NYXO WIN |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.47230 | 0.63515 | 1.3448 | [1.232, 1.446] | NYXO WIN | 0.48330 | 1.3142 | NYXO WIN |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.01210 | 0.02130 | 1.7603 | [1.721, 1.811] | NYXO WIN | 0.01220 | 1.7459 | NYXO WIN |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.01260 | 0.02120 | 1.6825 | [1.526, 1.797] | NYXO WIN | 0.01180 | 1.7966 | NYXO WIN |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.05790 | 0.20505 | 3.5415 | [3.369, 3.607] | NYXO WIN | 0.05350 | 3.8327 | NYXO WIN |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.05700 | 0.19090 | 3.3491 | [3.312, 3.464] | NYXO WIN | 0.05135 | 3.7176 | NYXO WIN |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.13900 | 0.24220 | 1.7424 | [1.644, 1.977] | NYXO WIN | 0.11260 | 2.1510 | NYXO WIN |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.13175 | 0.22300 | 1.6926 | [1.568, 1.846] | NYXO WIN | 0.13950 | 1.5986 | NYXO WIN |

**Interpretation caveat (important).** The absolute S values are
Protocol-13-campaign-specific and the host was loaded (Section 5). In
particular, the native `sum_loop.jit` S = 54.18 and `float_loop.jit` S = 25.68
combine the real Iteration 6 native speedup with noisy Python-side reference
samples (fresh block medians 17.74-34.05 ms and 18.31-48.73 ms respectively);
do not read them as clean absolute speedups. The paired contrast in
Section 4.3 is the attribution view. The legacy matmul row also flipped from a
strict WIN to a TIE on the control side under this campaign's fresh Python
samples, illustrating why cross-protocol absolute verdicts are not substituted.

### 4.2 Control side `m12_control` vs pinned Python reference

**22 WIN / 1 LOSS / 1 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 3.745474** (n=24).
Tier geomeans: runtime 4.0647 (5W), native 13.3112 (2W), end-to-end 1.6964
(1W + 1 NYXO-ONLY), integrated 3.2739 (14W / 1L / 1T). Domain geomeans:
unified compiler/runtime 5.7046 (7W + 1 NYXO-ONLY), ML training 1.6964 (1W),
numerical computing 3.2739 (14W / 1L / 1T).

This is the exact frozen Protocol 12.0 primary binary, not a rebuild. Its
Protocol 12.0 predecessor reported 24 WIN / 0 LOSS / 0 TIE + 1 NYXO-ONLY
against that campaign's fresh Python samples; here the same frozen binary
records LOSS on `m5.aig_uir.matmul.256x256_f32` (S = 0.7884) and TIE on
`m5.aig_legacy.matmul.256x256_f32` (S = 1.0453). Cross-protocol absolute
numbers are not substituted; its role is the paired baseline for the
Iteration 6 code contrast.

### 4.3 Iteration 6 code-change contrast `m13` vs `m12_control` (engineering attribution only)

This contrast is NYXO-internal attribution under identical timing
methodology (`S = T_m12_control / T_m13`, > 1 means m13 faster) and is never
counted as a matched win or loss against an external reference.

**7 FASTER / 2 SLOWER / 16 NO SIGNIFICANT DIFFERENCE / 0 INVALID**,
all-row geomean **S = 1.101259** (n=25).
Tier geomeans (internal): runtime 1.032657 (1F / 4NSD), native 2.802167
(2F), end-to-end 1.294141 (2F), integrated 0.979844 (2F / 2S / 12NSD).
Domain geomeans: unified compiler/runtime 1.361286 (4F / 4NSD), ML training
1.309594 (1F), numerical computing 0.979844 (2F / 2S / 12NSD).

**Attribution caution (important).** Only the three native/end-to-end rows on
code actually changed by Iteration 6 are attributable to the new allocator:
`m5.uir.scalar.sum_loop.jit`, `m5.uir.scalar.float_loop.jit` and
`m5.uir.scalar.sum_loop.aot`. The other four FASTER rows
(`elem_chain.fused`, `train.linear_mse_step`, `aig_legacy.matmul`,
`aig_uir.softmax`) and both SLOWER rows (`aig_uir.attention_single_head`,
`aig_legacy.fused_elementwise`) are unchanged tensor/training code paths, so
those frozen verdicts reflect measurement noise / host-load or binary-layout
effects rather than an Iteration 6 code-path change. They are nevertheless
reported as the frozen strict verdicts below and are not excused away.

FASTER rows:
- `m5.uir.scalar.sum_loop.jit`: 1.43670 -> 0.41260 ms, **S = 3.4821**,
  CI [3.373, 3.831], p = 0.00e+00. Every m13 block median (0.292-0.681 ms) is
  far below every control block median (1.127-1.763 ms).
- `m5.uir.scalar.sum_loop.aot`: 7.90770 -> 6.18335 ms, **S = 1.2789**,
  CI [1.116, 1.451], p = 0.00e+00 (end-to-end subprocess row, NYXO-ONLY).
- `m5.uir.scalar.float_loop.jit`: 2.01430 -> 0.89325 ms, **S = 2.2550**,
  CI [2.128, 2.967], p = 0.00e+00; m13 block medians 0.653-1.278 ms vs
  control 1.638-2.907 ms.
- Unchanged tensor/training paths with strict frozen FASTER verdicts (not
  attributed to Iteration 6 code): `m5.uir.tensor.elem_chain.fused`
  (0.28300 -> 0.25745 ms, S = 1.0992, CI [1.042, 1.315], p = 9.64e-04);
  `m5.train.linear_mse_step.b32x64_f32` (0.06620 -> 0.05055 ms, S = 1.3096,
  CI [1.095, 1.456], p = 4.00e-06); `m5.aig_legacy.matmul.256x256_f32`
  (0.59330 -> 0.48390 ms, S = 1.2261, CI [1.083, 1.393], p = 6.50e-05);
  `m5.aig_uir.softmax.64x512_f32` (0.06965 -> 0.06745 ms, S = 1.0326,
  CI [1.004, 1.169], p = 9.80e-05).

SLOWER rows (unresolved, unchanged tensor code paths):
- `m5.aig_legacy.fused_elementwise.64x256_f32`: 0.11260 -> 0.13900 ms,
  **S = 0.8101**, CI [0.773, 0.962], p = 0.00e+00. Its UIR sibling is NSD with
  the opposite point direction (0.13950 -> 0.13175 ms, S = 1.0588, CI
  [0.990, 1.168], p = 0.940).
- `m5.aig_uir.attention_single_head.64x64_f32`: 0.05135 -> 0.05700 ms,
  **S = 0.9009**, CI [0.883, 0.930], p = 2.65e-03. Its legacy sibling is NSD
  (0.05350 -> 0.05790 ms, S = 0.9240, CI [0.906, 0.954], p = 0.373).

**`m5.aig_uir.matmul.256x256_f32` remains a real cross-side weakness.** On
both sides UIR matmul is substantially slower than legacy matmul:
m13 legacy 0.48390 vs UIR 0.86255 ms (time ratio 1.7825, pair p = 0.0), and
control legacy 0.59330 vs UIR 0.81725 ms (time ratio 1.3775, p = 0.0). The
paired code contrast on UIR matmul is NSD (0.81725 -> 0.86255 ms, S = 0.9475,
CI [0.874, 1.034], p = 0.523), so this is not attributed to the register
allocator; it is an existing UIR-tensor-entry/GEMM weakness that Iteration 7
must address.

NSD rows include sum_loop interpreter (1.90440 -> 1.75315 ms, S = 1.0863,
CI [0.979, 1.257], p = 0.021), BigInt factorial (0.00220 -> 0.00230 ms,
S = 0.9565, CI [0.847, 1.467], p = 0.050), cross_domain (0.00450 -> 0.00500 ms,
S = 0.9000, CI [0.865, 0.939], p = 0.138), elem_chain unfused (0.29045 ->
0.25425 ms, S = 1.1424, CI [0.880, 1.209], p = 1.44e-04), UIR matmul
(S = 0.9475), softmax legacy (S = 1.0276), layernorm legacy/UIR
(S = 0.9779 / 0.9301), RMSNorm legacy/UIR (S = 0.9380 / 0.9746), MLP legacy/UIR
(S = 1.0210 / 1.0233), embedding legacy/UIR (S = 1.0083 / 0.9365), attention
legacy (S = 0.9240), and fused_elementwise UIR (S = 1.0588).

| # | Benchmark | Tier | m13 ms | m12_control ms | S m13/m12_control | 95% CI | MW p | Verdict |
|---:|---|---|---:|---:|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | 1.75315 | 1.90440 | 1.0863 | [0.979, 1.257] | 2.10e-02 | NO SIGNIFICANT DIFFERENCE |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | 0.41260 | 1.43670 | 3.4821 | [3.373, 3.831] | 0.00e+00 | FASTER |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | 6.18335 | 7.90770 | 1.2789 | [1.116, 1.451] | 0.00e+00 | FASTER |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00230 | 0.00220 | 0.9565 | [0.847, 1.467] | 4.96e-02 | NO SIGNIFICANT DIFFERENCE |
| 4 | `m5.uir.scalar.float_loop.jit` | native | 0.89325 | 2.01430 | 2.2550 | [2.128, 2.967] | 0.00e+00 | FASTER |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00500 | 0.00450 | 0.9000 | [0.865, 0.939] | 1.38e-01 | NO SIGNIFICANT DIFFERENCE |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | 0.25425 | 0.29045 | 1.1424 | [0.880, 1.209] | 1.44e-04 | NO SIGNIFICANT DIFFERENCE |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | 0.25745 | 0.28300 | 1.0992 | [1.042, 1.315] | 9.64e-04 | FASTER |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.05055 | 0.06620 | 1.3096 | [1.095, 1.456] | 4.00e-06 | FASTER |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.48390 | 0.59330 | 1.2261 | [1.083, 1.393] | 6.50e-05 | FASTER |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | 0.86255 | 0.81725 | 0.9475 | [0.874, 1.034] | 5.23e-01 | NO SIGNIFICANT DIFFERENCE |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.06705 | 0.06890 | 1.0276 | [1.004, 1.129] | 2.20e-02 | NO SIGNIFICANT DIFFERENCE |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | 0.06745 | 0.06965 | 1.0326 | [1.004, 1.169] | 9.80e-05 | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.01360 | 0.01330 | 0.9779 | [0.936, 1.031] | 7.06e-04 | NO SIGNIFICANT DIFFERENCE |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.01430 | 0.01330 | 0.9301 | [0.884, 0.957] | 2.54e-01 | NO SIGNIFICANT DIFFERENCE |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.01210 | 0.01135 | 0.9380 | [0.897, 0.983] | 8.88e-01 | NO SIGNIFICANT DIFFERENCE |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.01180 | 0.01150 | 0.9746 | [0.938, 1.004] | 9.67e-01 | NO SIGNIFICANT DIFFERENCE |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.50910 | 0.51980 | 1.0210 | [0.969, 1.089] | 1.21e-02 | NO SIGNIFICANT DIFFERENCE |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.47230 | 0.48330 | 1.0233 | [0.938, 1.105] | 5.13e-01 | NO SIGNIFICANT DIFFERENCE |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.01210 | 0.01220 | 1.0083 | [0.988, 1.034] | 7.03e-01 | NO SIGNIFICANT DIFFERENCE |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.01260 | 0.01180 | 0.9365 | [0.880, 1.000] | 5.80e-02 | NO SIGNIFICANT DIFFERENCE |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.05790 | 0.05350 | 0.9240 | [0.906, 0.954] | 3.73e-01 | NO SIGNIFICANT DIFFERENCE |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.05700 | 0.05135 | 0.9009 | [0.883, 0.930] | 2.65e-03 | SLOWER |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.13900 | 0.11260 | 0.8101 | [0.773, 0.962] | 0.00e+00 | SLOWER |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.13175 | 0.13950 | 1.0588 | [0.990, 1.168] | 9.40e-01 | NO SIGNIFICANT DIFFERENCE |

### 4.4 Legacy/UIR and fused/unfused pair deltas (supplementary, m13 side)

All 9 pairs have bit-identical legacy/UIR (or unfused/fused) fingerprints on
both sides; pair rows are stored per side in `comparison_m13.json`. On the m13
side UIR/fused is faster on 4 of 9 pairs by point estimate
(attention -1.6%, fused_elementwise -5.2%, MLP-ReLU -7.2%, RMSNorm -2.5%) and
slower on 5 of 9 (elem_chain +1.3%, embedding +4.1%, layernorm +5.1%, matmul
+78.2%, softmax +0.6%). These are internal pair deltas and never replace the
reference classification.

| Pair (m13 side) | Legacy/unfused ms | UIR/fused ms | Candidate/baseline time ratio | Delta | MW p | Fingerprints bit-identical |
|---|---:|---:|---:|---:|---:|---|
| `attention_single_head.64x64_f32` | 0.05790 | 0.05700 | 0.9845 | -1.6% | 0.4126 | true |
| `elem_chain` | 0.25425 | 0.25745 | 1.0126 | +1.3% | 0.2277 | true |
| `embedding.1024x64_idx32x8_f32` | 0.01210 | 0.01260 | 1.0413 | +4.1% | 0.0034 | true |
| `fused_elementwise.64x256_f32` | 0.13900 | 0.13175 | 0.9478 | -5.2% | 0.2809 | true |
| `layernorm.64x256_f32` | 0.01360 | 0.01430 | 1.0515 | +5.1% | 0.0010 | true |
| `matmul.256x256_f32` | 0.48390 | 0.86255 | 1.7825 | +78.2% | 0.0000 | true |
| `mlp_relu.32x256x512_f32` | 0.50910 | 0.47230 | 0.9277 | -7.2% | 0.1411 | true |
| `rmsnorm.64x256_f32` | 0.01210 | 0.01180 | 0.9752 | -2.5% | 0.0879 | true |
| `softmax.64x512_f32` | 0.06705 | 0.06745 | 1.0060 | +0.6% | 0.4565 | true |

## 5. Host-load and timing-noise disclosure (important)

The host was **not quiet** during the campaign, and this materially affected
small rows, Python-side baselines and some unchanged-path contrast verdicts:

- Host process snapshots before each block show persistent interactive load:
  Wazi Code 881.5 -> 893.1 CPU-seconds cumulative across blocks (+11.6 CPU-s),
  `opencode-cli` 219.3 -> 222.6 CPU-s (+3.3), Antcloud 159.6 -> 162.5 CPU-s
  (+2.9), Unity and Discord present; the first two block snapshots also list
  eight `UnityShaderCompiler` processes with ~507-537 CPU-s cumulative. No
  user process was killed and campaign processes were not re-prioritized or
  pinned.
- Block wall durations were 13.69 / 6.47 / 6.70 / 6.20 / 6.76 / 6.84 / 8.70 /
  8.13 s (~71 s total). Python child elapsed times were 6.52 / 3.05 / 2.89 /
  2.40 / 3.67 / 3.74 / 4.73 / 3.47 s; NYXO children took 0.83-1.87 s.
- Raw block excursions are large for sub-millisecond rows: Python
  sum_loop JIT block medians 24.63 / 17.74 / 24.53 / 18.61 / 27.45 / 19.54 /
  34.05 / 19.59 ms; Python float_loop JIT 48.73 / 21.21 / 21.37 / 18.31 /
  27.97 / 20.96 / 35.93 / 18.77 ms; Python UIR matmul 1.459 / 0.621 / 0.617 /
  0.319 / 0.386 / 0.658 / 0.922 / 0.908 ms. m13 UIR matmul block medians
  0.650 / 0.896 / 0.845 / 0.946 / 0.368 / 0.481 / 1.046 / 1.770 ms vs control
  1.050 / 0.598 / 0.788 / 0.924 / 0.727 / 0.848 / 0.756 / 1.455 ms. BigInt
  factorial block medians: m13 2.4 / 1.4 / 2.8 / 4.4 / 1.25 / 1.4 / 1.3 /
  4.45 us; control 3.5 / 1.25 / 2.2 / 2.0 / 1.6 / 1.5 / 4.7 / 2.7 us.
- The protocol-valid classification is unchanged: every row's correctness,
  fingerprint, training and AOT checks passed (326/326), strict thresholds
  were not weakened, and no benchmark-specific shortcuts were added. The three
  native/end-to-end Iteration 6 rows (`sum_loop.jit`, `float_loop.jit`,
  `sum_loop.aot`) show consistent per-block direction; the two frozen SLOWER
  and four unchanged-path FASTER tensor/training verdicts remain in the
  evidence and require clean-host re-measurement.
- **Consequence:** the m13-vs-Python and control-vs-Python absolute S values
  are valid only against this campaign's noisy fresh Python samples; the
  paired native contrast is reliable attribution, and a quiet-host campaign
  with more blocks remains required for sub-millisecond tensor/training rows.

## 6. What Iteration 6 demonstrated and what it did not

Demonstrated in protocol evidence:
- The general graph-colouring register allocator delivers large, consistent
  paired gains on the native JIT loop rows and the AOT end-to-end row:
  `sum_loop.jit` 1.43670 -> 0.41260 ms (**S = 3.4821**),
  `float_loop.jit` 2.01430 -> 0.89325 ms (**S = 2.2550**), and
  `sum_loop.aot` 7.90770 -> 6.18335 ms (**S = 1.2789**), all strict FASTER
  with every block in the same direction for the two JIT rows.
- All correctness, parity, fingerprint, training and AOT invariants hold:
  25/25 rows valid, 326/326 row checks, 11/11 global checks, 9/9 protocol
  checks, 344/344 frozen hashes, 0 on-disk hash mismatches, all 9 NYXO-internal
  pairs bit-identical on both sides, and 0 mismatches between m13 and frozen
  m12_control on all 25 rows' non-timing values in the pre-campaign smoke run.
- The allocator is a general compiler mechanism with documented value-class
  handling, stack-spill fallback, bounded work, callee-saved ABI handling and
  a 6-test parity suite; no benchmark-specific path was added.

Not demonstrated / unresolved:
- Two strict frozen SLOWER verdicts exist on unchanged tensor paths
  (`m5.aig_legacy.fused_elementwise.64x256_f32`, S = 0.8101, and
  `m5.aig_uir.attention_single_head.64x64_f32`, S = 0.9009), and four unchanged
  paths showed strict FASTER verdicts. They are timing-noise/layout-confounded
  rather than attributable to Iteration 6 code, but the frozen verdicts stand
  and a clean-host re-measurement is still required.
- `m5.aig_uir.matmul.256x256_f32` is a strict LOSS against pinned Python on
  both NYXO sides (m13 S = 0.7470; control S = 0.7884), and UIR matmul is
  1.78x slower than legacy matmul on m13. This is the clearest unresolved
  matched-row weakness.
- Low-S matched rows remain: legacy matmul ~1.28, elementwise chain ~3.1-3.6,
  training step ~2.22, embedding ~1.68-1.76, MLP ~1.27-1.34, fused_elementwise
  ~1.69-1.74 (all campaign-specific under load).
- Workspace tests: the full workspace run during heavy host contention had
  four timing-sensitive `nyx_agents` failures (see Objective record); no
  tolerance was changed. AOT is still NYXO-ONLY; native coverage is still the
  scalar subset; no CUDA kernels are compiled or verified locally; OpenCL is
  not integrated into UIR/autograd/training/`nyxo.ai`; no PyTorch/JAX/
  TensorFlow/Triton/PEFT/framework-class baseline is available. The
  world-leading objective remains far from met.

## 7. Iteration 7 priorities (from this evidence)

1. Fix the `m5.aig_uir.matmul.256x256_f32` strict loss and the large UIR-vs-
   legacy matmul gap: profile UIR tensor-entry dispatch, operand packing and
   GEMM path selection, remove wrapper overhead, and improve small-GEMM
   execution while preserving bit-exact UIR/legacy parity.
2. Resolve the unchanged-path tensor verdicts with clean paired measurement
   and real profiling: confirm whether `fused_elementwise` / `attention` /
   `elem_chain` / `training` regressions are host noise or wrapper/evaluator
   overhead; inspect UIR tensor-entry allocations and fused-evaluator setup
   overhead, add parity tests for any fix.
3. Attack the lowest-S matched rows: matmul legacy/UIR, training step,
   elementwise chain, embedding, fused_elementwise and MLP-ReLU. Reduce
   per-call dispatch/allocation overhead and expand general packed/small-GEMM
   and fused-evaluator improvements without changing output bits.
4. Continue native backend capability and performance work: broaden supported
   types/operations beyond the scalar subset, consider loop-aware allocation/
   coalescing and call/save overhead reductions, and keep interpreter/JIT/AOT
   parity tests at every layer.
5. Re-verify with a fresh quiet-host versioned Protocol 14.0 (or later), freeze
   all Protocol 13.0 artifacts in history, and keep all earlier frozen artifacts
   byte-identical.

## 8. Reproduction

```
python benchmarks/ai/compare_results_m13.py
```

The audit verifies all source hashes, all 344 frozen-history hashes, the
campaign manifest, environment/provenance consistency, raw sample arithmetic,
deterministic extras, optimizer metadata, scalar/fingerprint/training/AOT
checks, strict classification and the m13-vs-m12_control code contrast.
Expected final status: `audit_ok=true`, 25/25 rows valid, 326/326 row checks
passed, 11/11 global checks, 9/9 protocol-audit checks, 344/344 frozen hashes
verified, 0 on-disk hash mismatches. `run_campaign_m13.py` is frozen with this
evidence and requires the pinned binaries at their recorded paths; do not
rerun it over the frozen `results/raw_m13` directory. Comparison artifacts
from this run:

- `results/comparison_m13.json` (SHA-256 `6287dbff8ec7803dee1653bda26574533a98710e17b91616508b80f21243716d`)
- `results/comparison_m13.md` (`38c05f86e372f24e867498d524977efe4c83f8010fa6809090e941709ecb265b`)
- `results/methodology_audit_m13.json` (`943b2faca3f0718d1a9518cab3dc26538f9692b5365d61a3e725c388a9f93efc`; self-hash omitted inside the audit)
- `protocol13_manifest.json` (`9ae7afba5aa3add90176bb997d34f8e8895219dee4bac4d22b4303cdc0888a85`)
- `PROTOCOL_13_SCORECARD.md` (`d1f859458fcbe9414c3b0699b6ffcb60eda5fc4e14fd85a895003a8e4102e414`)

Campaign runner/script hashes: `run_campaign_m13.py`
`9eced61e861d0d1d912ebc06c7497493d24205dfcb7f2ff851e6a910ccdab44d`,
`compare_results_m13.py`
`8d4cb3227d2430d8e67c1e790934148beb9d0ce0c191217961801836546f33f9`,
`results/raw_m13/campaign_run.json`
`8c87ffbe055b3a7b83c7b3bc15dbbdf186b6fd770fb1a5d2cbb36f59729dcc2a`,
`benchmark_protocol_m13.json`
`8e30b98465171fe8f1afbb68a9873bba99e5d5a4a9cec37d728403ba7911f4e1`.
