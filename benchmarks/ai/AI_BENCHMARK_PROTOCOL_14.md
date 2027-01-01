# NYXO AI Benchmark Protocol 14.0 - Three-Way Paired Verification of Iteration 7 Pure-Region Scheduling, Fused Compare/Branch and Coalescing Codegen

Status: **executed and audited (2027-01-01 UTC; local 2027-01-01)** - the
campaign ran to completion with `audit_ok=true` (25/25 rows valid, 325/325 row
checks passed, 0 failed, 9/9 protocol-audit checks and 11/11 global checks
passed, 415/415 frozen-history hashes verified) and the results below are taken
from `compare_results_m14.py` output. The JSON specification remains
authoritative. This report records four important disclosures: (1) both NYXO
sides record 24 WIN / 0 LOSS / 0 TIE + 1 NYXO-ONLY against this campaign's fresh
Python reference samples, so the frozen Protocol 13.0 strict LOSS on
`m5.aig_uir.matmul.256x256_f32` (from a different campaign with different
Python reference samples and heavy host load) did not reproduce here; (2) the
host was much quieter than in Protocol 13.0 but not fully idle, and 4 unchanged
tensor/interpreter rows have frozen strict SLOWER contrast verdicts while 8
unchanged rows have frozen strict FASTER contrast verdicts, so those non-native
contrast verdicts cannot be attributed to Iteration 7 code changes; (3) the 3
code-changed native/end-to-end rows all show strict paired FASTER verdicts
(`sum_loop.jit` 2.92x, `float_loop.jit` 1.52x, `sum_loop.aot` 1.03x); (4)
native `Builtin::Min/Max` and out-of-range float-to-int cast parity gaps remain
open for Iteration 8 (not exercised by this benchmark matrix).

Machine-readable specification: [`benchmark_protocol_m14.json`](benchmark_protocol_m14.json)
(SHA-256 `db862767fa75f3e9c090d472408a1282897250cd2b9ec22b18913dfa3b984197`).
The JSON is authoritative if this narrative differs in wording.

Protocol 14.0 does **not** modify, re-run in place, or re-label any Protocol
2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0 or 13.0 artifact. All
historical protocol files, raw blocks, manifests, scorecards, reports, frozen
harness sources and frozen scripts stay byte-identical; 415 of their SHA-256
hashes (344 inherited from Protocol 13.0 plus the 71 Protocol 13.0 evidence
files) are pinned in the Protocol 14.0 JSON and re-verified by
`compare_results_m14.py` before any result is accepted.

## 1. Purpose and scope

Protocol 14.0 re-measures the inherited 25-row `m5.*` compiler / runtime /
tensor / training matrix after the Iteration 7 changes, with a paired
code-change contrast against the exact frozen Protocol 13.0 primary binary:

- **Deterministic pure-region scheduler.** In `crates/nyx_uir/src/asm_x64.rs`,
  each basic block's contiguous pure, non-trapping scalar operations are
  scheduled as a region with stable SSA producer/consumer ordering. Pure
  operations are constants (non-BigInt), copy/cast, unary, compare,
  non-trapping integer add/sub/mul/bitwise ops and checked float arithmetic;
  phi nodes, parameters, calls, builtins, division/floor-division/modulo/power,
  shifts, BigInt and all other operations are barriers. Priority favours
  values consumed by phi destinations, then values consumed outside the
  region, then reverse original order, so the schedule is deterministic and
  never moves trapping or side-effecting operations.
- **Fused compare/branch emission.** A single-use `Cmp` feeding `CondBr` is
  fused only when it is the last scheduled instruction of its block, its
  types fit Int/Bool, Float64/Float64 or Float32/Float32, and its operands are
  available after scheduling. Comparisons support register, memory and
  immediate operands (with at most one memory operand) and use NaN-correct
  `setcc`/jump sequences for all six compare ops; non-fused compares still use
  register/memory/immediate flag emission and `setcc`.
- **Coalescing-hinted register allocation over scheduled order.** CFG liveness
  and same-class interference are computed on the scheduled block order,
  excluding fused compare values. Coalescing hints prefer the same location
  for Copy/Cast/Un/Bin operands (left then right) and for phi incoming values
  and their phi destination. Greedy colouring uses the 7 callee-saved GPRs and
  10 callee-saved XMM registers, followed by up to 4 bounded safe recolour
  passes that only move a colour when another colour is free for every
  interfering neighbour; uncoloured values retain dedicated stack slots. The
  function saves/restores exactly the callee-saved registers it uses, and the
  value-count bound (`MAX_REGALLOC_VALUES = 8192`) falls back to stack slots
  for very large functions or non-scalar classes.
- **Destination-aware scalar/XMM codegen.** Constants (Int non-BigInt, Bool,
  Float64, Float32, None, Str) materialize directly into their allocated GPR,
  XMM or stack destination. Integer Add/Sub/Mul/BitAnd/BitOr/BitXor are
  destination-aware, use signed 32-bit immediate forms when legal, are
  alias-safe for Sub/Mul and fall back to stack slots. Float64/Float32
  Add/Sub/Mul/Div use the destination XMM, preserve the zero-divisor trap
  (`ucomisd/ucomiss` with NaN handling; NaN divisor does not trap), fall back
  to scratch/stack when needed, and the commutative right-hand-aliasing path
  loads the left operand into `xmm0` before operating with the right operand so
  SSE NaN-payload operand order stays bit-identical to the interpreter. Bool/
  Int casts use move fast paths; calls, call arguments, returns and branches
  emit directly to allocated locations with explicit edge-copy and
  fallthrough-aware branch layout.
- **New native codegen parity suite.** `crates/nyx_uir/tests/uir_codegen_parity.rs`
  adds 3 tests covering raw and optimized JIT, interpreter and AOT:
  `codegen_fused_cmp_immediates_phi_and_aot_match_parity` (all six fused
  compare ops over Int/Float64/Float32 special values including signed zero,
  infinities, subnormals, quiet and signalling NaN; both branch layouts;
  i32/i64 immediate boundaries; all six integer binary ops over boundary
  values; big-constant chains; phi edge layouts; native-vs-interpreter and AOT
  driver stdout), `codegen_float_div_traps_and_aliasing_match_parity` (signed
  zero traps vs NaN divisor non-traps, mixed aliasing functions, raw and
  optimized) and `codegen_float_arithmetic_bit_parity` (F64/F32 Add/Sub/Mul/
  Div over special values including distinct NaN payloads, SNaN, infinities
  and subnormals, chains forcing allocator alias paths, raw and optimized,
  bit-exact `to_bits()` against the interpreter and division-by-zero trap
  equality). `cargo test --offline -p nyx_uir` passes 81 tests; the full
  workspace run passes 635 tests / 0 failed / 0 ignored across 89 result lines
  (Iteration 6 baseline 632 + the 3 new tests).
- **No tensor/AIG/autograd/optimizer changes.** No AIG/UIR optimizer pass,
  tensor kernel, fused evaluator, autograd rule or optimizer step was edited
  in Iteration 7. The only production source changed is
  `crates/nyx_uir/src/asm_x64.rs`; the workspace manifest/lock add the
  `benchmarks/ai/harness_m14` member and package.

The campaign compares three sides on the same host, rows, shapes, dtypes and
algorithms:

- `m14`: current Iteration 7 code + Protocol 14.0 `harness_m14` timing
  (primary candidate);
- `m13_control`: the exact frozen Protocol 13.0 primary binary
  (`nyx_ai_bench_m13`, SHA-256
  `72a6fec8e202c32df5e91217e7b832790f345932a534c707d714850a04a08866`,
  11,298,891 bytes, frozen `harness_m13` timing, protocol 13.0 metadata),
  reused unchanged and **not rebuilt**, as the exact Iteration 6 control;
- `python_m5`: pinned unchanged `python_baseline_m5.py` manual CPython 3.14.7 /
  NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 reference (24 matched rows).

`harness_m14` differs from `harness_m13` only in metadata/comments: package
and binary `nyx_ai_bench_m14`, harness crate path `benchmarks/ai/harness_m14`,
protocol version `14.0`, timing-methodology text and header strings. The timed
region of every row, warm-up (3), measured reps (30) and correctness checks
outside the timed closures are unchanged. The `m14` vs `m13_control` contrast
therefore isolates the Iteration 7 code changes under identical timing
methodology. The Python reference is unmodified since Protocol 5.0.

## 2. Campaign design and provenance

- 8 blocks x 3 fresh processes per block = 24 child processes, ABBA order:
  - block 1: `m14 -> m13_control -> python_m5`
  - block 2: `python_m5 -> m13_control -> m14`
  - block 3: `m14 -> m13_control -> python_m5`
  - block 4: `python_m5 -> m13_control -> m14`
  - block 5: `m14 -> m13_control -> python_m5`
  - block 6: `python_m5 -> m13_control -> m14`
  - block 7: `m14 -> m13_control -> python_m5`
  - block 8: `python_m5 -> m13_control -> m14`
- 25 rows per NYXO run (`--only m5`) and 24 matched rows per Python run;
  8 blocks x 30 reps = 240 pooled per-rep samples per side per matched row
  (and 240 per NYXO side for the NYXO-only AOT row).
- Campaign window: 2027-01-01T00:00:49.434438+00:00 to
  2027-01-01T00:01:34.537664+00:00 (about 45.1 s including inter-block
  pauses).
- Raw files and logs: `benchmarks/ai/results/raw_m14/block{1..8}_{m14,m13_control,python_m5}.json`
  and `results/raw_m14/logs/` (24 logs), plus
  `results/raw_m14/campaign_run.json` with step commands, exit codes, elapsed
  times, SHA-256 of every output, source hashes (13 entries), binary hashes
  and host process snapshots.
- Environment: NYXO children run with `PYTHONUTF8=1` and
  `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS`,
  `RAYON_NUM_THREADS` removed; Python children run with `PYTHONUTF8=1`,
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`. Both NYXO binaries are
  release builds with `nyx_tensor_threads=8`; `m14` declares `harness_m14` /
  `nyx_ai_bench_m14` / protocol 14.0 and `m13_control` declares frozen
  `harness_m13` / `nyx_ai_bench_m13` / protocol 13.0.
- Binaries:
  - primary `E:/nyxo-target/scratch_objective/nyx_ai_bench_m14_frozen.exe`
    (SHA-256 `aa9dd04427b6a3a64d1b6790a7ab294e87d33b23615e8352998b51947951b6ea`,
    11,324,200 bytes), pinned in the protocol as
    `compiler_config.primary_m14`; built from the Iteration 7 workspace on top
    of commit `4f0a6364aa20b310d4005d52e008d2b5df03f3ea` with
    `cargo build --release --offline -p nyx_ai_bench_m14`. A pre-campaign
    smoke run compared all 25 rows' non-timing values/fingerprints/extras with
    the frozen `m13_control` binary: 0 mismatches (only timing-derived
    `gflops` and metadata `notes` text differed), and `m14` declared
    provenance `harness_m14` / `nyx_ai_bench_m14` / `14.0`.
  - control `E:/nyxo-target/scratch_objective/nyx_ai_bench_m13_frozen.exe`
    (SHA-256 `72a6fec8e202c32df5e91217e7b832790f345932a534c707d714850a04a08866`,
    11,298,891 bytes), pinned in the protocol as
    `compiler_config.control_m13_control`; this is the exact frozen Protocol
    13.0 primary binary, re-used byte-for-byte, not rebuilt.
- **Historical lost m11 disclosure (carried forward, untouched).** The original
  Protocol 11.0 `m11` binary was overwritten during Iteration 5 development
  builds and is unrecoverable; Protocol 12.0 used a disclosed source-equivalent
  clean rebuild of commit `6dbdac0` as its control. Protocols 13.0 and 14.0 do
  not rely on that rebuild: their controls are the pinned exact preceding
  primary binaries (`m12_control` in Protocol 13.0; `m13_control` in Protocol
  14.0). All earlier artifacts and the original lost-binary disclosure remain
  byte-identical in frozen history.

## 3. Validation and classification rules

`compare_results_m14.py` re-reads all 24 raw block files and
`campaign_run.json` and enforces:

- all 415 pinned frozen-history hashes match (Protocols 2.5-13.0 including
  every Protocol 13.0 protocol/harness/raw/comparison/audit/manifest/scorecard/
  report file); all historical protocol files are present and unchanged,
  including the new `historical_protocol_13_0_artifacts_present` global check;
- campaign manifest: `ok=true`, 8 blocks, 24 steps in declared ABBA order, all
  exit 0, written, SHA-256 matching raw files, current source hashes and
  distinct binary hashes for `m14` and `m13_control` matching the pins in the
  protocol (`primary_m14`, `control_m13_control`);
- per-side provenance: each NYXO raw file declares its own harness crate,
  package, protocol version and timing-methodology revision (`m14` ->
  `harness_m14` / `nyx_ai_bench_m14` / `14.0`, `m13_control` -> frozen
  `harness_m13` / `nyx_ai_bench_m13` / `13.0`); all 8 blocks per side declare
  identical environment, hardware, CPU/OpenCL facts and release profile;
- row sets and order match the protocol (25 NYXO rows, 24 Python rows), no
  duplicates; per-block arithmetic (`total_ms`, median `per_iter_ms`, `rate`,
  statistics) recomputed from raw samples; 30 finite positive samples per row;
- deterministic fields/extras are constant across blocks; metadata
  `required_equals`/`required_min`/`required_contains` hold on every side and
  block; MLP-ReLU optimizer metadata expectations are identical for `m14` and
  `m13_control` (graph 8 nodes / 1 fused group / 3 changes; UIR 8 values / 0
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
  is INVALID. The `m14` vs `m13_control` code contrast uses the same strict rule
  (FASTER/SLOWER/NO SIGNIFICANT DIFFERENCE) and is NYXO-internal attribution
  only. No cross-tier pooled headline is produced.

Row-check count is 325: the 325 base checks only; no optional auxiliary
`close_comparison_min_101_pooled_reps` check was emitted because no matched
row's S against the Python reference fell inside the 0.95-1.05 close-comparison
band (pooled counts are 240/240 wherever relevant). Every emitted check passed
(0 failed), all 25 rows are valid, 11/11 global checks and 9/9 protocol-audit
checks passed, and there are 0 on-disk hash mismatches.

## 4. Results

### 4.1 Primary side `m14` vs pinned Python reference

**24 WIN / 0 LOSS / 0 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 6.389370** (n=24, context only).

Tier geomeans: runtime **4.167237** (5W), native **86.223671** (2W),
end-to-end **2.066313** (1W + 1 NYXO-ONLY AOT), integrated **5.660196** (16W).
Domain geomeans: unified compiler/runtime 9.903412 (7W + 1 NYXO-ONLY), ML
training 2.066313 (1W), numerical computing 5.660196 (16W).

The lowest-S matched rows against this campaign's Python reference are
`m5.aig_uir.matmul.256x256_f32` (S = 1.5444), `m5.aig_legacy.matmul.256x256_f32`
(S = 1.5890), `m5.train.linear_mse_step.b32x64_f32` (S = 2.0663),
`m5.uir.cross_domain.scalar_tensor_mix` (S = 2.3793), legacy/UIR embedding
(S = 2.5686 / 2.5918), legacy/UIR MLP-ReLU (S = 2.9822 / 2.8459) and legacy/
UIR fused_elementwise (S = 3.0234 / 3.0000). No matched row is a strict LOSS
or TIE in this campaign.

| # | Benchmark | Tier | m14 ms | ref ms | S (m14) | 95% CI | Class (m14) | m13_control ms | S (m13_control) | Class (m13_control) |
|---:|---|---|---:|---:|---:|---|---|---:|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | 1.16070 | 16.43805 | 14.1622 | [13.727, 14.372] | NYXO WIN | 1.13130 | 14.5302 | NYXO WIN |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | 0.09955 | 15.74605 | 158.1723 | [152.310, 161.891] | NYXO WIN | 0.29065 | 54.1753 | NYXO WIN |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | 4.66915 | - | - | - | NYXO-ONLY | 4.82520 | - | NYXO-ONLY |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00130 | 0.00500 | 3.8462 | [2.692, 3.846] | NYXO WIN | 0.00130 | 3.8462 | NYXO WIN |
| 4 | `m5.uir.scalar.float_loop.jit` | native | 0.42855 | 20.14300 | 47.0027 | [46.018, 48.357] | NYXO WIN | 0.65120 | 30.9321 | NYXO WIN |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00290 | 0.00690 | 2.3793 | [2.258, 2.500] | NYXO WIN | 0.00320 | 2.1562 | NYXO WIN |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | 0.17140 | 0.52965 | 3.0901 | [3.058, 3.107] | NYXO WIN | 0.17170 | 3.0847 | NYXO WIN |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | 0.16810 | 0.52750 | 3.1380 | [3.119, 3.157] | NYXO WIN | 0.13535 | 3.8973 | NYXO WIN |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.03770 | 0.07790 | 2.0663 | [1.962, 2.219] | NYXO WIN | 0.03380 | 2.3047 | NYXO WIN |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.20270 | 0.32210 | 1.5890 | [1.547, 1.604] | NYXO WIN | 0.20130 | 1.6001 | NYXO WIN |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | 0.20205 | 0.31205 | 1.5444 | [1.533, 1.560] | NYXO WIN | 0.20020 | 1.5587 | NYXO WIN |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.01750 | 0.31490 | 17.9943 | [17.718, 18.123] | NYXO WIN | 0.02150 | 14.6465 | NYXO WIN |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | 0.01760 | 0.31065 | 17.6506 | [17.469, 17.925] | NYXO WIN | 0.02200 | 14.1205 | NYXO WIN |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.00520 | 0.12495 | 24.0288 | [23.271, 27.207] | NYXO WIN | 0.00550 | 22.7182 | NYXO WIN |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.00530 | 0.12455 | 23.5000 | [22.564, 26.404] | NYXO WIN | 0.00540 | 23.0648 | NYXO WIN |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.00460 | 0.05270 | 11.4565 | [11.191, 13.338] | NYXO WIN | 0.00460 | 11.4565 | NYXO WIN |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.00400 | 0.05345 | 13.3625 | [13.024, 13.400] | NYXO WIN | 0.00470 | 11.3723 | NYXO WIN |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.13785 | 0.41110 | 2.9822 | [2.570, 3.318] | NYXO WIN | 0.21000 | 1.9576 | NYXO WIN |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.14145 | 0.40255 | 2.8459 | [2.109, 3.208] | NYXO WIN | 0.21010 | 1.9160 | NYXO WIN |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.00510 | 0.01310 | 2.5686 | [2.519, 2.640] | NYXO WIN | 0.00500 | 2.6200 | NYXO WIN |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.00490 | 0.01270 | 2.5918 | [2.551, 2.612] | NYXO WIN | 0.00500 | 2.5400 | NYXO WIN |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.01865 | 0.12090 | 6.4826 | [5.162, 6.609] | NYXO WIN | 0.02540 | 4.7598 | NYXO WIN |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.02400 | 0.11900 | 4.9583 | [4.905, 5.030] | NYXO WIN | 0.02440 | 4.8770 | NYXO WIN |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.04915 | 0.14860 | 3.0234 | [2.969, 3.313] | NYXO WIN | 0.04945 | 3.0051 | NYXO WIN |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.04890 | 0.14670 | 3.0000 | [2.983, 3.182] | NYXO WIN | 0.04880 | 3.0061 | NYXO WIN |

**Interpretation caveat (important).** The absolute S values are
Protocol-14-campaign-specific and the host was shared (Section 5). In
particular, the native `sum_loop.jit` S = 158.17 and `float_loop.jit` S = 47.00
combine the real Iteration 7 native speedup with the Python reference medians
(15.75 ms and 20.14 ms respectively); do not read them as clean absolute
speedups. The paired contrast in Section 4.3 is the attribution view. The
frozen Protocol 13.0 primary binary (`m13_control`) now records 24 WIN / 0 LOSS
against fresh Python samples because Python matmul reference medians fell from
0.64435 / 0.62020 ms in Protocol 13.0 to 0.31205 / 0.32210 ms here, while the
frozen m13 binary itself ran UIR matmul at 0.20020 ms versus 0.86255 ms in
Protocol 13.0's loaded campaign. Cross-protocol absolute verdicts are not
substituted; the fresh paired contrast is the evidence for code attribution.

### 4.2 Control side `m13_control` vs pinned Python reference

**24 WIN / 0 LOSS / 0 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 5.630647** (n=24).
Tier geomeans: runtime 4.287422 (5W), native 40.936012 (2W), end-to-end
2.304734 (1W + 1 NYXO-ONLY), integrated 5.059401 (16W). Domain geomeans:
unified compiler/runtime 8.169027 (7W + 1 NYXO-ONLY), ML training 2.304734
(1W), numerical computing 5.059401 (16W).

This is the exact frozen Protocol 13.0 primary binary, not a rebuild. Its
Protocol 13.0 campaign reported 23 WIN / 1 LOSS / 0 TIE + 1 NYXO-ONLY with
`m5.aig_uir.matmul.256x256_f32` a strict LOSS (0.86255 ms vs Python 0.64435 ms,
S = 0.7470). Here the same binary ran that row at 0.20020 ms and Python's fresh
reference medians were 0.31205 ms (UIR) / 0.32210 ms (legacy): both matmul rows
are now strict WIN on both NYXO sides. The difference is consistent with the
heavy host contention recorded in Protocol 13.0 and with Python-side reference
drift (OpenBLAS matmul reference block medians were 0.319-1.459 ms in Protocol
13.0 versus 0.3068-0.476 ms here). The prior frozen verdict remains history;
cross-protocol absolute numbers are not substituted, and `m13_control`'s role
here is the paired baseline for the Iteration 7 contrast.

### 4.3 Iteration 7 code-change contrast `m14` vs `m13_control` (engineering attribution only)

This contrast is NYXO-internal attribution under identical timing
methodology (`S = T_m13_control / T_m14`, > 1 means m14 faster) and is never
counted as a matched win or loss against an external reference.

**11 FASTER / 4 SLOWER / 10 NO SIGNIFICANT DIFFERENCE / 0 INVALID**,
all-row geomean **S = 1.130511** (n=25).
Tier geomeans (internal): runtime 0.971968 (1F / 2S / 2NSD), native 2.106304
(2F), end-to-end 0.962557 (1F / 1NSD), integrated 1.118748 (7F / 2S / 7NSD).
Domain geomeans: unified compiler/runtime 1.188358 (4F / 2S / 2NSD), ML
training 0.896552 (1NSD), numerical computing 1.118748 (7F / 2S / 7NSD).

**Attribution caution (important).** Only the three native/end-to-end rows on
code actually changed by Iteration 7 are attributable to the new scheduler /
fused compare / coalescing allocator / destination-aware codegen:
`m5.uir.scalar.sum_loop.jit`, `m5.uir.scalar.float_loop.jit` and
`m5.uir.scalar.sum_loop.aot`. The other eight FASTER rows
(`cross_domain.scalar_tensor_mix`, `aig_uir.softmax`,
`aig_legacy.layernorm`, `aig_uir.rmsnorm`, `aig_legacy.mlp_relu`,
`aig_uir.mlp_relu`, `aig_uir.embedding`, `aig_legacy.attention_single_head`)
and all four SLOWER rows (`sum_loop.interpreter`, `elem_chain.fused`,
`aig_legacy.matmul`, `aig_uir.matmul`) are unchanged interpreter/tensor/
training code paths, so those frozen verdicts reflect residual measurement
noise, bimodal timing state or binary-layout effects rather than an Iteration
7 code-path change. They are nevertheless reported as the frozen strict
verdicts below and are not excused away.

FASTER rows attributable to Iteration 7 code:
- `m5.uir.scalar.sum_loop.jit`: 0.29065 -> 0.09955 ms, **S = 2.9196**,
  CI [2.891, 2.955], p = 0.00e+00. Every m14 block median
  (0.0958-0.10225 ms) is far below every control block median
  (0.27665-0.30235 ms); block geomean time ratio 0.3406.
- `m5.uir.scalar.float_loop.jit`: 0.65120 -> 0.42855 ms, **S = 1.5195**,
  CI [1.489, 1.533], p = 0.00e+00; m14 block medians 0.4232-0.4456 ms vs
  control 0.6341-0.66055 ms; block geomean time ratio 0.6675.
- `m5.uir.scalar.sum_loop.aot`: 4.82520 -> 4.66915 ms, **S = 1.0334**,
  CI [1.016, 1.049], p = 0.00e+00 (end-to-end subprocess row, NYXO-ONLY);
  block medians overlap (m14 4.4464-5.0449 ms vs control 4.69415-5.1282 ms)
  and block geomean time ratio is 0.9730, so the ~3.3% pooled gain is small
  and process-launch/subprocess dominated.

Unchanged-code paths with strict frozen FASTER verdicts (not attributed to
Iteration 7 code):
- `m5.uir.cross_domain.scalar_tensor_mix` (0.00320 -> 0.00290 ms,
  S = 1.1034, CI [1.065, 1.179], p = 0.00e+00);
- `m5.aig_uir.softmax.64x512_f32` (0.02200 -> 0.01760 ms, S = 1.2500,
  CI [1.237, 1.264], p = 6.10e-05);
- `m5.aig_legacy.layernorm.64x256_f32` (0.00550 -> 0.00520 ms, S = 1.0577,
  CI [1.037, 1.217], p = 0.00e+00);
- `m5.aig_uir.rmsnorm.64x256_f32` (0.00470 -> 0.00400 ms, S = 1.1750,
  CI [1.122, 1.175], p = 5.30e-05);
- `m5.aig_legacy.mlp_relu.32x256x512_f32` (0.21000 -> 0.13785 ms, S = 1.5234,
  CI [1.314, 1.694], p = 0.00e+00) and its UIR sibling (0.21010 -> 0.14145 ms,
  S = 1.4853, CI [1.107, 1.677], p = 0.00e+00);
- `m5.aig_uir.embedding.1024x64_idx32x8_f32` (0.00500 -> 0.00490 ms,
  S = 1.0204, CI [1.020, 1.020], p = 0.00e+00);
- `m5.aig_legacy.attention_single_head.64x64_f32` (0.02540 -> 0.01865 ms,
  S = 1.3619, CI [1.083, 1.388], p = 0.00e+00).

SLOWER rows (unresolved, unchanged paths):
- `m5.uir.scalar.sum_loop.interpreter`: 1.13130 -> 1.16070 ms, **S = 0.9747**,
  CI [0.965, 0.988], p = 0.00e+00. The interpreter is unchanged; the m14 block
  medians contain one outlier (1.8643 ms in block 3; other blocks
  1.1204-1.2098 ms) and block geomean ratio is 1.0799 in the opposite
  direction from the pooled median ratio, showing noise sensitivity in this
  microsecond row.
- `m5.uir.tensor.elem_chain.fused`: 0.13535 -> 0.16810 ms, **S = 0.8052**,
  CI [0.794, 0.853], p = 0.00e+00. Its unfused sibling is NSD
  (0.17170 -> 0.17140 ms, S = 1.0017, CI [0.992, 1.016], p = 0.409), so
  Iteration 7 did not touch this fused tensor evaluator. Block medians are
  bimodal on both sides (m14: 0.1296-0.13825 in 2 blocks and 0.16675-0.2688
  in 6; control: 0.13155-0.13335 in 4 and 0.1644-0.1709 in 4).
- `m5.aig_legacy.matmul.256x256_f32`: 0.20130 -> 0.20270 ms, **S = 0.9931**,
  CI [0.959, 0.998], p = 4.59e-04. Absolute difference is 1.4 us (-0.7%);
  m14 has a block-3 excursion (0.31205 ms) and block geomean ratio 1.0114
  points the opposite way. Tensor matmul kernels are unchanged by Iteration 7.
- `m5.aig_uir.matmul.256x256_f32`: 0.20020 -> 0.20205 ms, **S = 0.9908**,
  CI [0.986, 0.996], p = 0.00e+00. Absolute difference is 1.85 us (-0.9%);
  m14 has the same block-3 excursion (0.31195 ms) and block geomean ratio
  1.0729 points the opposite way. Tensor kernels are unchanged.

**`m5.aig_uir.matmul.256x256_f32` in this campaign.** Both sides are roughly
equal to their legacy siblings: m14 legacy 0.20270 vs UIR 0.20205 ms (pair
time ratio 0.9968, p = 0.190), control legacy 0.20130 vs UIR 0.20020 ms (ratio
0.9945, p = 4.1e-05); pair fingerprints are bit-identical on both sides. Both
rows are strict WIN against this campaign's Python reference (S = 1.5890 /
1.5444). Protocol 13.0's strict LOSS and 1.78x UIR/legacy gap did not
reproduce under the quieter host even for the same frozen m13 binary; that
prior verdict remains frozen history and is not erased, but this fresh paired
campaign provides no UIR matmul weakness evidence. Matmul remains among the
lowest-S matched rows and a real target for further kernel-level work.

NSD rows (10): BigInt factorial (0.0013 -> 0.0013 ms, S = 1.0, CI [0.923,
1.0], p = 0.0), `elem_chain.unfused` (S = 1.0017, p = 0.409), training step
(0.0338 -> 0.0377 ms, S = 0.8966, CI [0.854, 0.974], p = 0.114), legacy softmax
(0.0215 -> 0.0175 ms, S = 1.2286, CI [0.994, 1.240], p = 0.460), UIR layernorm
(0.0054 -> 0.0053 ms, S = 1.0189, CI [0.964, 1.128], p = 0.061), legacy
rmsnorm (S = 1.0, CI [0.979, 1.150], p = 0.151), legacy embedding (S = 0.9804,
CI [0.962, 1.000], p = 0.307), UIR attention (S = 1.0167, CI [1.004, 1.030],
p = 0.177), legacy fused_elementwise (S = 1.0061, CI [0.923, 1.100], p = 0.173)
and UIR fused_elementwise (S = 0.9980, CI [0.928, 1.053], p = 0.840).

| # | Benchmark | Tier | m14 ms | m13_control ms | S m14/m13_control | 95% CI | MW p | Verdict |
|---:|---|---|---:|---:|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | 1.16070 | 1.13130 | 0.9747 | [0.965, 0.988] | 0.00e+00 | SLOWER |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | 0.09955 | 0.29065 | 2.9196 | [2.891, 2.955] | 0.00e+00 | FASTER |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | 4.66915 | 4.82520 | 1.0334 | [1.016, 1.049] | 0.00e+00 | FASTER |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00130 | 0.00130 | 1.0000 | [0.923, 1.000] | 0.00e+00 | NO SIGNIFICANT DIFFERENCE |
| 4 | `m5.uir.scalar.float_loop.jit` | native | 0.42855 | 0.65120 | 1.5195 | [1.489, 1.533] | 0.00e+00 | FASTER |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00290 | 0.00320 | 1.1034 | [1.065, 1.179] | 0.00e+00 | FASTER |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | 0.17140 | 0.17170 | 1.0017 | [0.992, 1.016] | 4.09e-01 | NO SIGNIFICANT DIFFERENCE |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | 0.16810 | 0.13535 | 0.8052 | [0.794, 0.853] | 0.00e+00 | SLOWER |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.03770 | 0.03380 | 0.8966 | [0.854, 0.974] | 1.14e-01 | NO SIGNIFICANT DIFFERENCE |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.20270 | 0.20130 | 0.9931 | [0.959, 0.998] | 4.59e-04 | SLOWER |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | 0.20205 | 0.20020 | 0.9908 | [0.986, 0.996] | 0.00e+00 | SLOWER |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.01750 | 0.02150 | 1.2286 | [0.994, 1.240] | 4.60e-01 | NO SIGNIFICANT DIFFERENCE |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | 0.01760 | 0.02200 | 1.2500 | [1.237, 1.264] | 6.10e-05 | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.00520 | 0.00550 | 1.0577 | [1.037, 1.217] | 0.00e+00 | FASTER |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.00530 | 0.00540 | 1.0189 | [0.964, 1.128] | 6.10e-02 | NO SIGNIFICANT DIFFERENCE |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.00460 | 0.00460 | 1.0000 | [0.979, 1.150] | 1.51e-01 | NO SIGNIFICANT DIFFERENCE |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.00400 | 0.00470 | 1.1750 | [1.122, 1.175] | 5.30e-05 | FASTER |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.13785 | 0.21000 | 1.5234 | [1.314, 1.694] | 0.00e+00 | FASTER |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.14145 | 0.21010 | 1.4853 | [1.107, 1.677] | 0.00e+00 | FASTER |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.00510 | 0.00500 | 0.9804 | [0.962, 1.000] | 3.07e-01 | NO SIGNIFICANT DIFFERENCE |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.00490 | 0.00500 | 1.0204 | [1.020, 1.020] | 0.00e+00 | FASTER |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.01865 | 0.02540 | 1.3619 | [1.083, 1.388] | 0.00e+00 | FASTER |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.02400 | 0.02440 | 1.0167 | [1.004, 1.030] | 1.77e-01 | NO SIGNIFICANT DIFFERENCE |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.04915 | 0.04945 | 1.0061 | [0.923, 1.100] | 1.73e-01 | NO SIGNIFICANT DIFFERENCE |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.04890 | 0.04880 | 0.9980 | [0.928, 1.053] | 8.40e-01 | NO SIGNIFICANT DIFFERENCE |

### 4.4 Legacy/UIR and fused/unfused pair deltas (supplementary, m14 side)

All 9 pairs have bit-identical legacy/UIR (or unfused/fused) fingerprints on
both sides; pair rows are stored per side in `comparison_m14.json`. On the m14
side UIR/fused is faster on 5 of 9 pairs by point estimate (elem_chain -1.9%,
embedding -3.9%, fused_elementwise -0.5%, matmul -0.3%, RMSNorm -13.0%) and
slower on 4 of 9 (attention +28.7%, layernorm +1.9%, MLP-ReLU +2.6%, softmax
+0.6%). On the control side UIR/fused is faster or equal on 6 of 9 pairs
(attention -3.9%, elem_chain -21.2%, embedding 0.0%, fused_elementwise -1.3%,
layernorm -1.8%, matmul -0.5%) and slower on 3 (MLP-ReLU +0.05%, RMSNorm
+2.2%, softmax +2.3%). These are internal pair deltas and never replace the
reference classification.

| Pair (m14 side) | Legacy/unfused ms | UIR/fused ms | Candidate/baseline time ratio | Delta | MW p | Fingerprints bit-identical |
|---|---:|---:|---:|---:|---:|---|
| `attention_single_head.64x64_f32` | 0.01865 | 0.02400 | 1.2869 | +28.7% | 0.0085 | true |
| `elem_chain` | 0.17140 | 0.16810 | 0.9807 | -1.9% | 0.0000 | true |
| `embedding.1024x64_idx32x8_f32` | 0.00510 | 0.00490 | 0.9608 | -3.9% | 0.0137 | true |
| `fused_elementwise.64x256_f32` | 0.04915 | 0.04890 | 0.9949 | -0.5% | 0.3960 | true |
| `layernorm.64x256_f32` | 0.00520 | 0.00530 | 1.0192 | +1.9% | 0.0040 | true |
| `matmul.256x256_f32` | 0.20270 | 0.20205 | 0.9968 | -0.3% | 0.1902 | true |
| `mlp_relu.32x256x512_f32` | 0.13785 | 0.14145 | 1.0261 | +2.6% | 0.0381 | true |
| `rmsnorm.64x256_f32` | 0.00460 | 0.00400 | 0.8696 | -13.0% | 0.4522 | true |
| `softmax.64x512_f32` | 0.01750 | 0.01760 | 1.0057 | +0.6% | 0.8093 | true |

## 5. Host-load and timing-noise disclosure (important)

The host was **much quieter than during Protocol 13.0 but not fully idle**,
and residual noise still materially affects sub-millisecond rows and unchanged
median fusions/small rows:

- Host process snapshots before each block list the same top-10 processes on
  every block: Wazi Code (pid 11816), Discord (10844 and 11948), explorer
  (10644), svchost (4240), electron (9564), `opencode-cli` (14292), Antcloud
  (8720), Cloudflare WARP (2180) and audiodg (15388). Cumulative CPU changes
  from the block-1 snapshot to the block-8 snapshot were: Wazi Code
  1445.3125 -> 1445.875 CPU-s (+0.56), Discord 10844 186.078 -> 186.25 (+0.17),
  explorer and svchost flat, Discord 11948 73.016 -> 73.125 (+0.11), electron
  66.984 -> 70.297 (+3.31), `opencode-cli` 59.734 -> 61.016 (+1.28), Antcloud
  54.375 -> 54.594 (+0.22), Cloudflare WARP flat, audiodg 35.172 -> 35.953
  (+0.78). No `UnityShaderCompiler` processes appear in these top-10
  snapshots (unlike Protocol 13.0). No user process was killed and campaign
  processes were not pinned or re-prioritized.
- Block wall durations were 4.66 / 4.55 / 4.78 / 4.55 / 5.39 / 4.59 / 4.66 /
  4.66 s; the total campaign window was about 45.1 s. Python child elapsed
  times were 2.18 / 1.99 / 2.18 / 2.06 / 2.17 / 2.08 / 2.12 / 2.15 s; NYXO
  children took 0.67-0.99 s.
- Raw block excursions remain for small rows. Python `sum_loop.jit` reference
  block medians were 15.32 / 14.63 / 14.39 / 16.92 / 15.67 / 16.66 / 15.63 /
  15.45 ms (far steadier than Protocol 13.0's 17.74-34.05 ms); Python
  `float_loop.jit` 20.04 / 20.80 / 19.97 / 15.63 / 20.70 / 20.72 / 19.24 /
  21.09 ms; Python UIR matmul 0.476 / 0.31005 / 0.3068 / 0.3082 / 0.31205 /
  0.3142 / 0.3105 / 0.3097 ms (Protocol 13.0: 0.319-1.459 ms). m14 UIR matmul
  block medians were 0.2011 / 0.2176 / 0.31195 / 0.19835 / 0.2011 / 0.20125 /
  0.20315 / 0.1987 ms vs control 0.19895 / 0.19975 / 0.1996 / 0.2017 / 0.1995 /
  0.2015 / 0.19785 / 0.19795 ms; both m14 matmul rows and several other m14
  rows show a block-3/4 transient excursion that the pooled median absorbs.
- Bimodal block behaviour is visible on `elem_chain.fused`: m14 block medians
  0.16675 / 0.13825 / 0.2688 / 0.1686 / 0.1296 / 0.1671 / 0.1681 / 0.169 ms
  vs control 0.1709 / 0.1644 / 0.1687 / 0.13215 / 0.13325 / 0.13155 / 0.13335
  / 0.13305 ms; and on MLP-ReLU (m14 legacy blocks 0.12075-0.218 ms vs
  control 0.1247-0.21085 ms, overlapping ranges yet a strict pooled verdict).
  m14 `sum_loop.interpreter` has one block outlier (1.8643 ms vs 1.12-1.21 ms
  elsewhere). These distributions are why unchanged-path strict verdicts
  cannot be treated as code regressions or improvements.
- The protocol-valid classification is unchanged: every row's correctness,
  fingerprint, training and AOT checks passed (325/325), strict thresholds
  were not weakened, and no benchmark-specific shortcuts were added. The
  three native/end-to-end Iteration 7 rows show consistent per-block direction
  for the two JIT loops, and the AOT row is a smaller but strict pooled gain.
  The eight unchanged-path FASTER and four SLOWER contrast verdicts remain in
  the evidence and require further quiet-host/block-count confirmation.
- **Consequence:** the m14-vs-Python and control-vs-Python absolute S values
  are valid only against this campaign's fresh Python samples; the paired
  native contrast is reliable attribution, and further quiet-host campaigns
  with more blocks remain required for sub-millisecond tensor/training rows.

## 6. What Iteration 7 demonstrated and what it did not

Demonstrated in protocol evidence:
- The deterministic pure-region scheduler, fused compare/branch emission,
  coalescing-hinted register allocation and destination-aware scalar/XMM
  codegen deliver large, consistent paired gains on the native JIT loop rows
  and a small AOT end-to-end gain:
  `sum_loop.jit` 0.29065 -> 0.09955 ms (**S = 2.9196**, CI [2.891, 2.955]),
  `float_loop.jit` 0.65120 -> 0.42855 ms (**S = 1.5195**, CI [1.489, 1.533]),
  and `sum_loop.aot` 4.82520 -> 4.66915 ms (**S = 1.0334**, CI [1.016, 1.049]),
  all strict FASTER. The two JIT loop block distributions are fully separated
  between m14 and m13_control. The diagnostic pre-campaign pairs (~2.8x
  sum_loop.jit, ~1.5x float_loop.jit) are consistent with the protocol
  contrast and are not protocol evidence themselves.
- All correctness, parity, fingerprint, training and AOT invariants hold:
  25/25 rows valid, 325/325 row checks, 11/11 global checks, 9/9 protocol
  checks, 415/415 frozen hashes, 0 on-disk hash mismatches, all 9 NYXO-internal
  pairs bit-identical on both sides, and 0 mismatches between m14 and frozen
  m13_control on all 25 rows' non-timing values after skipping timing-derived
  `gflops` and metadata `notes` in the pre-campaign smoke run.
- Iteration 7's compiler work is a general native backend mechanism with
  documented barriers, SSA-producer ordering, stack-spill fallback, bounded
  recolour passes, NaN-correct compare/trap semantics, bit-identical SSE NaN
  payload ordering, and a 3-test raw+opt JIT/interpreter/AOT parity suite;
  workspace tests 635 passed / 0 failed / 0 ignored (89 result lines) and
  `nyx_uir` 81 passed. No benchmark-specific path was added.
- Under the quieter host, `m5.aig_uir.matmul.256x256_f32` is not slower than
  legacy matmul (0.20205 vs 0.20270 ms, pair ratio 0.9968, p = 0.190) and both
  matmul rows are strict WIN against the fresh Python reference (S = 1.5444 /
  1.5890). Protocol 13.0's frozen strict LOSS remains history; this campaign
  did not reproduce it even for the frozen m13 binary, consistent with
  Protocol 13.0's documented host contention and Python reference drift.

Not demonstrated / unresolved:
- Four frozen strict SLOWER contrast verdicts exist on unchanged paths:
  `sum_loop.interpreter` (S = 0.9747), `elem_chain.fused` (S = 0.8052),
  `aig_legacy.matmul` (S = 0.9931) and `aig_uir.matmul` (S = 0.9908), and
  eight unchanged paths show strict FASTER verdicts. They are residual
  timing-noise / bimodal-state / binary-layout confounded rather than
  attributable to Iteration 7 code, but the frozen verdicts stand and a
  cleaner repeated campaign is still required. The 19% fused-elementwise
  contrast on an unchanged evaluator is the largest unexplained point shift
  and must be investigated, not dismissed.
- Matmul remains the lowest-S matched row pair (S = 1.5890 / 1.5444) alongside
  training step (2.0663), cross_domain (2.3793), embedding (2.5686 / 2.5918),
  MLP-ReLU (2.8459 / 2.9822) and fused_elementwise (3.0000 / 3.0234); all are
  campaign-specific under a shared host and far from world-leading
  framework-class performance. The AOT gain is small (3.3%) and dominated by
  subprocess launch.
- Native backend parity gaps remain to be fixed in Iteration 8: native float
  `Builtin::Min/Max` currently lowers to SSE `minsd/maxsd/minss/maxss` whereas
  the interpreter uses Rust `f64::min/max`/`f32::min/max`, which differ on
  NaN operands, signed zero and equal-value selection; float-to-int `Cast` in
  native code maps NaN/out-of-range values to `i64::MIN` while the interpreter
  uses documented Rust `as`-cast semantics. These are not exercised by the
  benchmark matrix and were not altered in Iteration 7; they are tracked as
  Iteration 8 correctness work with parity tests.
- Native coverage is still the scalar subset (BigInt, strings/containers/
  tensors/IO and float Mod remain rejected or fall back explicitly); AOT is
  still NYXO-ONLY; no CUDA kernels are compiled or verified locally (GT 730
  cc 2.1 / driver 391.35 unusable for modern CUDA); OpenCL is not wired into
  UIR/autograd/training/`nyxo.ai`; no PyTorch/JAX/TensorFlow/Triton/PEFT/
  framework-class baseline is available in this environment; there is no GPU
  row; the licence status remains unresolved/inconsistent; the world-leading
  objective remains far from met.

## 7. Iteration 8 priorities (from this evidence)

1. Fix the native semantic parity gaps first: float `Builtin::Min/Max` NaN/
   signed-zero/equal-value behavior and float-to-int cast edge cases, with
   bit-exact raw+opt JIT/interpreter/AOT parity tests; then continue native
   codegen quality work (destination-aware unary/cast/non-fused compare and
   broader supported types/operations) without weakening fallbacks.
2. Resolve the unexplained unchanged-path contrast verdicts with repeated
   quiet-host measurement and profiling: investigate bimodal timing on
   `elem_chain.fused`, the block-3/4 spikes, the interpreter outlier and the
   unchanged-path strict verdicts; confirm whether any real wrapper/evaluator/
   allocator overhead exists and fix it with parity tests. No benchmark-
   specific paths.
3. Attack the lowest-S matched rows with real profiling and algorithmic/kernel
   work: matmul legacy/UIR (1.59 / 1.54), training step (2.07), embedding
   (~2.57), MLP-ReLU (~2.85-2.98), fused_elementwise (~3.0), elementwise chain
   (~3.1). Reduce per-call dispatch/plan/allocation and fused-evaluator setup
   overhead; improve general SIMD/packed GEMM and fused kernels while
   preserving bit-exact pair fingerprints and documented repeatability.
4. Continue tensor/AIG/autograd/kernel capability work across general shapes
   and dtypes; wire GPU paths only when a real usable device/toolchain is
   verified, and keep unavailable framework/GPU baselines clearly disclosed.
5. Re-verify with a fresh quiet-host versioned Protocol 15.0 (more ABBA blocks
   for sub-millisecond rows), freeze all Protocol 14.0 artifacts in history,
   keep every earlier frozen artifact byte-identical, and continue the loop.

## 8. Reproduction

```
python benchmarks/ai/compare_results_m14.py
```

The audit verifies all source hashes, all 415 frozen-history hashes, the
campaign manifest, environment/provenance consistency, raw sample arithmetic,
deterministic extras, optimizer metadata, scalar/fingerprint/training/AOT
checks, strict classification and the m14-vs-m13_control code contrast.
Expected final status: `audit_ok=true`, 25/25 rows valid, 325/325 row checks
passed, 11/11 global checks, 9/9 protocol-audit checks, 415/415 frozen hashes
verified, 0 on-disk hash mismatches. `run_campaign_m14.py` is frozen with this
evidence and requires the pinned binaries at their recorded paths; do not
rerun it over the frozen `results/raw_m14` directory. Comparison artifacts
from this run:

- `results/comparison_m14.json` (SHA-256 `6cf10856ff7846b426f90a5d7f321246631ed30f135fa33f25fdf82d9d130aa4`)
- `results/comparison_m14.md` (`d52d3a6ece1ef60024b8a5c36bfbe389075c73d9d25e221dab5842908463469c`)
- `results/methodology_audit_m14.json` (`c22f5f039c9b838bc66c6b65242391bae5f664b9fa75735924180d98fd9fc280`; self-hash omitted inside the audit)
- `protocol14_manifest.json` (`68081a77ebbde96a489929d59e405e96525fbf15f46007c188a5034861f212f7`)
- `PROTOCOL_14_SCORECARD.md` (`f176dd6ff06202e2da5408b52df78385c9e79d34fce3326db6a95cd6a2b72fe4`)

Campaign runner/script hashes: `run_campaign_m14.py`
`a6ccb2cb42e982932caa07a4b1e2558986a12cd053ae954998ea104d33458101`,
`compare_results_m14.py`
`73a5f89cb0122467bc1141d7b4e5ed266236da9b2c09adf9c0805c3fe4faf6ce`,
`results/raw_m14/campaign_run.json`
`ce11d311ee11a7f6d22e9882480631281138e477e62429b165fd59575343db1d`,
`benchmark_protocol_m14.json`
`db862767fa75f3e9c090d472408a1282897250cd2b9ec22b18913dfa3b984197`.
