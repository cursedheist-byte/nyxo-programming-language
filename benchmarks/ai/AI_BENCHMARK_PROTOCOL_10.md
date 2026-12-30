# NYXO AI Benchmark Protocol 10.0 - Three-Way Paired Verification of Iteration 3 F32 Evaluator, MatMulBias Fusion, F32 Activations and Aligned Buffer Pooling

Status: **executed and audited (2026-12-30)** - the campaign ran to completion
with `audit_ok=true` (25/25 rows valid, 326/326 row checks passed, 0 failed,
9/9 protocol-audit checks and 11/11 global checks passed) and the results
below are taken from `compare_results_m10.py` output. The JSON specification
remains authoritative.

Machine-readable specification: [`benchmark_protocol_m10.json`](benchmark_protocol_m10.json)
(SHA-256 `3db723f7981348d4180f391762f1b7929412de6fe0236037388ac6c376d51d3f`).
The JSON is authoritative if this narrative differs in wording.

Protocol 10.0 does **not** modify, re-run in place, or re-label any Protocol
2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 or 9.0 artifact. All historical protocol
files, raw blocks, manifests, scorecards, reports, frozen harness sources and
frozen scripts stay byte-identical; 203 of their SHA-256 hashes are pinned in
the Protocol 10.0 JSON (including the complete Protocol 9.0 release evidence)
and re-verified by `compare_results_m10.py` before any result is accepted.

## 1. Purpose and scope

Protocol 10.0 re-measures the inherited 25-row `m5.*` compiler / runtime /
tensor / training matrix after the Iteration 3 optimizations:

- **All-F32 fused elementwise evaluator.** When the output dtype is F32, every
  referenced operand tensor is F32, and the expression contains no
  `ElemExpr::Const`, the UIR fused evaluator compiles and executes the
  expression operation-by-operation in F32 using the same per-operation
  kernels (and scalar-tail twins) as the unfused `nyx_tensor` F32 operations.
  Every result is bit-identical to the unfused F32 tensor chain. Expressions
  with F64 operands/results, mixed dtypes or constants keep the f64
  once-rounded path. A pass program with up to 256 live slots
  (`F32_SLOTS_MAX`) handles ordinary expressions; larger expressions use a
  tree/tile F32 path with the same per-op kernels rather than silently falling
  back to f64. Unused extra arguments do not affect path selection.
- **Dtype-homogeneous UIR elementwise fusion.** `pass_fuse` now fuses F32
  regions as well as F64 regions (previously only F64), requires every inlined
  node/leaf to share the region dtype and carry no quantization, and leaves
  mixed-dtype chains unfused. Its cost model only inlines direct inputs whose
  shape equals the output shape or whose element count is 1 (no multi-dim or
  trailing-vector broadcast inlining), and skips regions with fewer than two
  internal operations.
- **Fused-evaluator code generation and dispatch.** Final passes and register
  passes are fused (`fuse_final_passes`), unary loops are 4x unrolled, and
  per-call stack/allocation work was reduced for short expressions.
- **General `MatMulBias` operation.** `nyx_tensor` provides
  `matmul_bias(a, b, bias)` with the exact semantics of
  `add(matmul(a, b), bias)` (bit-identical), including a CPU F32 2-D fast
  path with a fused bias epilogue and the generic fallback for other
  dtypes/layouts/ranks. AIG fuses a terminal `add(matmul, bias)` into a
  `MatMulBias` node during graph optimization; the AIG-to-UIR bridge and UIR
  `pass_fuse_matmul_bias` preserve the fused op when beneficial;
  `OptReport.matmul_bias_fused` records it. Raw MLP-ReLU lowers to two
  `MatMulBias` nodes plus one `Relu` instead of two `MatMul`, two `Add` and
  one `Relu`.
- **F32 activations, math and row kernels.** Runtime-dispatched AVX1 plus
  scalar twins implement F32 activation/binary/unary kernels (`vecmath`
  exp/tanh/sigmoid/gelu/silu/leaky-relu/relu/scale, F32 row max, exp/softmax
  row kernels, layer-norm and RMS-norm row kernels, F32 views). Pairwise
  polynomial evaluation and single-division sigmoid replaced earlier forms;
  measured ULP bounds are Tanh <= 4, Sigmoid <= 6, Exp <= 4, Silu <= 16, with
  Neg/Abs/Sqrt/Relu/Log/Gelu bit-identical; scalar tails produce bit-identical
  results to the AVX lanes (batch-size invariance).
- **Bounded reusable aligned buffer pool.** `nyx_tensor` adds an
  `AlignedVec` allocation pool (default 64 MiB budget, `NYXO_ALLOC_POOL_BYTES`
  override, at most 16 blocks per size class, `AllocPoolStats` instrumentation
  and safe wrappers around `uninit` storage) to remove repeated large
  allocations from per-call tensor paths without changing results.
- **Result-parity plumbing and tests.** `MatMulBias` is wired through AIG IR,
  serialization, optimization, legacy and shared evaluation plans, the
  AIG-to-UIR bridge, runtime AI graph lowering and expected graph dumps.
  Workspace tests at the time of the campaign: 598 passed, 0 failed, 0 ignored
  across 81 test-result lines (`cargo test --workspace --offline`).

The campaign compares three sides on the same host, rows, shapes, dtypes and
algorithms:

- `m10`: current Iteration 3 code + Protocol 10.0 `harness_m10` timing
  (primary);
- `m9_frozen`: preserved Protocol 9.0 release binary built at `bb05e7d` +
  frozen `harness_m9` timing (control);
- `python_m5`: pinned unchanged `python_baseline_m5.py` manual CPython 3.14.7
  / NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 reference (24 matched rows).

`harness_m10` runs the exact Protocol 7.0/8.0/9.0 timing code (warm-up 3, 30
measured reps, correctness/fingerprint checks outside the timed closures); its
only source changes are harness metadata (`nyx_ai_bench_m10`,
`protocol_version` 10.0, harness crate path, timing-methodology text) plus the
per-side optimizer metadata expectations for MLP-ReLU (see Section 3). The
`m10` vs `m9_frozen` contrast therefore isolates Iteration 3 code changes under
identical timing methodology. The Python reference is unmodified since
Protocol 5.0.

## 2. Campaign design and provenance

- 4 blocks, 3 fresh processes per block = 12 child processes, ABBA order:
  - block 1: `m10 -> m9_frozen -> python_m5`
  - block 2: `python_m5 -> m9_frozen -> m10`
  - block 3: `m10 -> m9_frozen -> python_m5`
  - block 4: `python_m5 -> m9_frozen -> m10`
- 25 rows per NYXO run (`--only m5`) and 24 matched rows per Python run;
  4 blocks x 30 reps = 120 pooled per-rep samples per side per matched row.
- Raw files and logs: `benchmarks/ai/results/raw_m10/block{1..4}_{m10,m9_frozen,python_m5}.json`
  and `results/raw_m10/logs/`, plus `results/raw_m10/campaign_run.json` with
  step commands, exit codes, elapsed times, SHA-256 of every output, source
  hashes, binary hashes and host process snapshots.
- Environment: NYXO children run with `PYTHONUTF8=1` and
  `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS`,
  `RAYON_NUM_THREADS` removed; Python child runs with `PYTHONUTF8=1`,
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`. Both NYXO binaries are
  release builds with `nyx_tensor_threads=8`; `m10` declares `harness_m10` /
  protocol 10.0 and `m9_frozen` declares frozen `harness_m9` / protocol 9.0.
- Preferred binaries: `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m10.exe`
  (SHA-256 `17cde7ba24b8b51f8fa8464ee01d5af0c7da8dac5fe13005917b3a7a42c38062`,
  10,986,281 bytes) and the preserved frozen
  `E:/nyxo-target/scratch_objective/nyx_ai_bench_m9_frozen_backup.exe`
  (SHA-256 `a817288b820449aaa2d9f83ea6e64362d9470740a5326167dd97e56973b00904`,
  5,143,371 bytes, matching the binary recorded in
  `results/raw_m9/campaign_run.json`). Both hashes are recorded in
  `results/raw_m10/campaign_run.json` and `protocol10_manifest.json`. The
  workspace `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m9.exe`
  file is byte-identical to the frozen backup (same SHA-256), so the control
  is reproducible from either path.

## 3. Validation and classification rules

`compare_results_m10.py` re-reads all 12 raw block files and
`campaign_run.json` and enforces:

- all 203 pinned frozen-history hashes match; Protocols
  2.5/3.0/4.0/5.0/6.0/7.0/8.0/9.0 protocol files and Protocol 6.0/7.0/8.0/9.0
  artifacts are unchanged and present;
- campaign manifest: `ok=true`, 4 blocks, 12 steps in declared ABBA order,
  all exit 0, written, SHA-256 matching raw files, current source hashes and
  distinct binary hashes for `m10` and `m9_frozen`;
- per-side provenance: each NYXO raw file must declare its own harness crate,
  protocol version and timing-methodology revision (`m10` -> `harness_m10` /
  `10.0`, `m9_frozen` -> `harness_m9` / `9.0`);
- row sets and order match the protocol (25 NYXO rows, 24 Python rows), no
  duplicates; per-block arithmetic (`total_ms`, median `per_iter_ms`, `rate`,
  `flops_per_iter`, `gflops`), sample counts (30), warm-up (3), finite
  positive samples and recomputed `describe_samples` statistics;
- deterministic fields/extras constant across blocks and across sides except
  for the explicitly versioned per-side optimizer-metadata contracts;
- scalar results exact against the Python reference; numeric fingerprints
  constant across blocks within each NYXO side, within tolerance
  `2e-4*max(1,|a|,|b|)+1e-5` against the reference on both NYXO sides and
  agreeing between `m10` and `m9_frozen` within the same tolerance (the
  Iteration 3 changes intentionally improve low-bit numerics: `elem_chain`
  F64 `sum`/`abs_sum` and `fused_elementwise` F32 values move in their last
  bits, as probed before the campaign); pair parity is bit-identical for
  `elem_chain` unfused/fused and all 8 AIG legacy/UIR pairs on each NYXO
  side; training parameter count `4160`, decreasing losses matching the
  reference within 1e-4; AOT self-check (`result_value=20000100000`,
  subprocess, instructions >= 1, no fingerprint); metadata contracts and
  throughput-ratio consistency.

Iteration 3 changed the optimizer output for the AIG MLP-ReLU graph in both
executors, so the protocol declares per-side expected optimizer metadata
(`required_equals_overrides`):

- `m5.aig_legacy.mlp_relu.32x256x512_f32`: `graph_nodes_after_opt` 8,
  `graph_fused_groups` 1, `graph_opt_total_changes` 3 on `m10`; 9, 1, 1 on
  `m9_frozen` (the terminal `add(matmul,bias)` fused into `MatMulBias`).
- `m5.aig_uir.mlp_relu.32x256x512_f32`: `graph_nodes_after_opt` 8,
  `graph_fused_groups` 1, `uir_values_after_opt` 8,
  `uir_fused_regions_created` 0, `uir_elementwise_ops_fused` 0,
  `uir_optimizer_rounds` 2 on `m10`; 9, 1, 10, 0, 0, 1 on `m9_frozen`.
- All other AIG rows keep the inherited optimizer metadata on both sides.

Against the pinned Python reference the strict Protocol 3.0/5.0/6.0/7.0/8.0/9.0
rules are unchanged:

- `NYXO WIN` iff `S > 1` and bootstrap 95% CI low(S) > 1 and Mann-Whitney
  `p < 0.01`;
- `NYXO LOSS` iff `S < 1` and bootstrap 95% CI high(S) < 1 and `p < 0.01`;
- `STATISTICAL TIE` otherwise (ties are never promoted to wins);
- `NYXO-ONLY` for rows with `reference_available=false` (never win/loss);
- `INVALID` if any validation/correctness check fails.

The Iteration 3 code-change contrast `m10_vs_m9_frozen` uses
`S = T_m9_frozen / T_m10` with the same seeded bootstrap and Mann-Whitney
threshold, reported as `FASTER` / `SLOWER` / `NO SIGNIFICANT DIFFERENCE`. It
and NYXO-internal pair timing deltas are engineering attribution only and are
never counted as matched verdicts.

## 4. Audited results

**Campaign execution and integrity (2026-12-30).** `run_campaign_m10.py` ran
the 12 sequential child processes (4 blocks x 3 sides) from
`2026-12-30T21:19:58Z` to `2026-12-30T21:20:24Z`; all 12 exited 0 and every raw
file hash matched `campaign_run.json` (`ok=true`). The measured `m10` binary
`E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m10.exe` had SHA-256
`17cde7ba24b8b51f8fa8464ee01d5af0c7da8dac5fe13005917b3a7a42c38062`
(10,986,281 bytes) and the frozen `m9_frozen` control had SHA-256
`a817288b820449aaa2d9f83ea6e64362d9470740a5326167dd97e56973b00904`
(5,143,371 bytes); the hashes differ and both were unchanged around the
campaign. `compare_results_m10.py` reported `audit_ok=true`: all 203 pinned
frozen-history hashes match, 9/9 protocol audit checks pass, 11/11 global
checks pass, all 25 rows verify (326/326 row checks, 0 failed), and there are
no on-disk hash mismatches. Artifacts: `results/raw_m10/`,
`results/comparison_m10.{json,md}`, `results/methodology_audit_m10.json`,
`protocol10_manifest.json`, `PROTOCOL_10_SCORECARD.md`.

**Primary verdicts (`m10` vs pinned Python manual NumPy reference).** 24 matched
rows: **24 NYXO WIN, 0 LOSS, 0 TIE**, 1 NYXO-ONLY, 0 INVALID; matched geomean
S = **3.756679** (n=24, reported for context only, not a cross-tier headline).
By tier: runtime 5/5 WIN geomean S=2.198993; native 2/2 WIN geomean
S=12.846671; end-to-end 1 WIN + 1 NYXO-ONLY (S=2.069010 for the matched row);
integrated 16/16 WIN geomean S=3.953003, all fingerprints validated and
legacy/UIR pair outputs bit-identical.

**Control (`m9_frozen` vs pinned Python manual NumPy reference).** 24 WIN,
0 LOSS, 0 TIE, 1 NYXO-ONLY; matched geomean S = 2.770335 (n=24). By tier:
runtime 1.689188, native 12.873165, end-to-end 1.590591, integrated 2.762746.

**Iteration 3 code-change contrast (`m10` vs `m9_frozen`, same timing
methodology, S = T_m9_frozen / T_m10 > 1 means m10 faster).** FASTER=17,
SLOWER=0, NO SIGNIFICANT DIFFERENCE=8, INVALID=0; all-row internal geomean
S = **1.338665** (n=25). Faster rows by tier: runtime 2, native 0,
end-to-end 1, integrated 14. NSD rows: interpreter sum loop (S=0.996), JIT
sum loop (S=0.994), AOT sum loop (S=0.982), BigInt factorial interpreter
(S=1.000), JIT float loop (S=1.002), cross-domain scalar/tensor mix (S=1.167,
95% CI [0.972, 1.194]), AIG legacy embedding (S=1.046) and AIG legacy
softmax (S=0.414, bimodal scheduling artifact discussed in Section 5; MW
p=0.152). This contrast is engineering attribution only and is not counted as
a matched verdict.

| Row | Tier | m10 ms | Python ms | S (m10) | m10 verdict | m10 vs m9_frozen | 95% CI S (m10/m9_frozen) |
|---|---|---:|---:|---:|---|---|---|
| `m5.uir.scalar.sum_loop.interpreter` | runtime | 10.17465 | 16.72675 | 1.6440 | NYXO WIN | NSD (0.996) | [0.987, 1.010] |
| `m5.uir.scalar.sum_loop.jit` | native | 1.01890 | 15.83505 | 15.5413 | NYXO WIN | NSD (0.994) | [0.979, 1.007] |
| `m5.uir.scalar.sum_loop.aot` | end-to-end | 5.88900 | - | - | NYXO-ONLY | NSD (0.982) | [0.959, 1.006] |
| `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00290 | 0.00440 | 1.5172 | NYXO WIN | NSD (1.000) | [0.983, 1.036] |
| `m5.uir.scalar.float_loop.jit` | native | 1.63790 | 17.39325 | 10.6192 | NYXO WIN | NSD (1.002) | [0.992, 1.008] |
| `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00360 | 0.00720 | 2.0000 | NYXO WIN | NSD (1.167) | [0.972, 1.194] |
| `m5.uir.tensor.elem_chain.unfused` | runtime | 0.17695 | 0.53235 | 3.0085 | NYXO WIN | FASTER (2.876) | [2.851, 2.922] |
| `m5.uir.tensor.elem_chain.fused` | runtime | 0.15690 | 0.53755 | 3.4261 | NYXO WIN | FASTER (1.119) | [1.106, 1.131] |
| `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.03840 | 0.07945 | 2.0690 | NYXO WIN | FASTER (1.301) | [1.175, 1.391] |
| `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.20335 | 0.39845 | 1.9594 | NYXO WIN | FASTER (1.018) | [1.010, 1.092] |
| `m5.aig_uir.matmul.256x256_f32` | integrated | 0.20470 | 0.37245 | 1.8195 | NYXO WIN | FASTER (1.012) | [1.006, 1.022] |
| `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.14580 | 0.31575 | 2.1656 | NYXO WIN | NSD (0.414) | [0.409, 0.421] |
| `m5.aig_uir.softmax.64x512_f32` | integrated | 0.01960 | 0.31640 | 16.1429 | NYXO WIN | FASTER (3.133) | [2.751, 3.237] |
| `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.00850 | 0.12345 | 14.5235 | NYXO WIN | FASTER (1.765) | [1.733, 1.765] |
| `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.00970 | 0.12635 | 13.0258 | NYXO WIN | FASTER (1.660) | [1.624, 1.713] |
| `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.00620 | 0.05350 | 8.6290 | NYXO WIN | FASTER (1.758) | [1.726, 1.790] |
| `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.00690 | 0.05340 | 7.7391 | NYXO WIN | FASTER (1.696) | [1.638, 1.725] |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.20920 | 0.42645 | 2.0385 | NYXO WIN | FASTER (1.043) | [1.026, 1.057] |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.20545 | 0.40475 | 1.9701 | NYXO WIN | FASTER (1.117) | [1.056, 1.219] |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.00540 | 0.01310 | 2.4259 | NYXO WIN | NSD (1.046) | [1.018, 1.075] |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.00600 | 0.01260 | 2.1000 | NYXO WIN | FASTER (1.067) | [1.049, 1.092] |
| `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.03710 | 0.12360 | 3.3315 | NYXO WIN | FASTER (2.024) | [2.013, 2.034] |
| `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.03840 | 0.12320 | 3.2083 | NYXO WIN | FASTER (1.982) | [1.966, 2.016] |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.04490 | 0.14360 | 3.1982 | NYXO WIN | FASTER (2.265) | [2.258, 3.189] |
| `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.04560 | 0.14720 | 3.2281 | NYXO WIN | FASTER (2.238) | [2.148, 2.254] |

**Key Iteration 3 deltas (from the m10 vs m9_frozen contrast and internal
pairs).** The fused elementwise rows confirm the all-F32 evaluator and
activation work: `fused_elementwise` moved from 0.10170 / 0.10205 ms on
`m9_frozen` to 0.04490 / 0.04560 ms on `m10` (2.265x legacy, 2.238x UIR;
m10 legacy/UIR fingerprints bit-identical). `elem_chain` unfused moved from
0.50895 ms to 0.17695 ms (2.876x) as the F32 elementwise operations now run
on the vectorized F32 kernels, while `elem_chain` fused moved 0.17550 ->
0.15690 ms (1.119x); the fused/unfused pair delta on `m10` is therefore
-11.3% (0.887 ratio) versus -65.5% on `m9_frozen`, because the unfused F32
chain is now close to the fused one. Training improved from 0.04995 to
0.03840 ms (1.301x). The AIG MLP-ReLU rows improved 1.043x (legacy,
0.21815 -> 0.20920 ms) and 1.117x (UIR, 0.22950 -> 0.20545 ms) with the new
`MatMulBias` fusion and counters (legacy nodes 9 -> 8, total changes 1 -> 3;
UIR values 10 -> 8, optimizer rounds 1 -> 2, zero elementwise regions).
Attention legacy/UIR improved 2.024x/1.982x (0.07510/0.07610 -> 0.03710/0.03840
ms), LayerNorm 1.765x/1.660x, RMSNorm 1.758x/1.696x, and UIR softmax 3.133x
(0.06140 -> 0.01960 ms), driven by the F32 row kernels and exp/softmax
vectorization. Matmul legacy/UIR show small 1.8%/1.2% gains; embedding UIR
1.067x and legacy NSD 1.046x; scalar/interpreter/JIT/AOT rows are unchanged
within noise, as expected for code paths not touched by Iteration 3.

**Remaining NYXO-internal gaps on `m10`.** On the pooled medians, UIR is
still slower than legacy (AIG->UIR wrapper overhead) on every microsecond AIG
row except MLP-ReLU: attention +3.5% (p=0), embedding +11.1% (p=5e-6),
LayerNorm +14.1%, matmul +0.7% (p=0.025), RMSNorm +11.3%, and
fused_elementwise +1.6% (p=1e-6), all with bit-identical fingerprints. On
softmax the pair ratio is 0.134 in favor of UIR, but the legacy row is
bimodal (Section 5), so this pair is not a reliable speed claim. MLP-ReLU UIR
is 1.8% faster than legacy (p=0.183, not significant). All legacy/UIR pairs
have bit-identical fingerprints.

**Artifacts and hash note.** The control is the preserved frozen backup
`nyx_ai_bench_m9_frozen_backup.exe`; its hash matches the binary recorded in
`results/raw_m9/campaign_run.json`. `AI_BENCHMARK_PROTOCOL_10.md` itself is a
narrative companion and is not part of the hashed campaign specification.

## 5. Limitations and honest interpretation

- The external reference is manual CPython/NumPy, not PyTorch/JAX/TensorFlow/
  CUDA; PyTorch, TensorFlow, JAX, Triton, PEFT and related frameworks are not
  installed and no framework-class comparison is claimed.
- The host is a shared Windows workstation with active interactive load
  (process snapshots in `campaign_run.json` show Unity, Wazi Code, Chrome,
  opencode-cli and other processes) and no CPU pinning/priority elevation;
  microsecond-scale AIG rows are noise sensitive and ABBA repetition plus
  nonparametric tests do not remove load noise.
- **Disclosed bimodality in the legacy softmax row.** `m5.aig_legacy.softmax.64x512_f32`
  is bimodal in these runs: individual reps on both sides cluster around two
  modes (roughly 0.018-0.019 ms when the shared persistent worker pool is
  warm/hot and roughly 0.14-0.20 ms when worker wake-up or host contention
  adds latency). Pooled medians are therefore dominated by how many blocks
  happened to land in each mode (`m10` fast in block 1, slow in blocks 2-4;
  `m9_frozen` fast in blocks 1, 3, 4 and slow in block 2), and the
  `m10_vs_m9_frozen` contrast is reported NSD because the Mann-Whitney test
  on the bimodal pooled samples is not significant (p=0.152) even though the
  median ratio is 0.414. The primary `m10 vs python_m5` verdict for this row
  is still a validated WIN (S=2.1656, 14/14 checks), but the row is not
  evidence of an Iteration 3 regression or speedup on its own. The root cause
  is the shared thread-pool dispatch (`parallel_rows_f32` uses all configured
  threads when `rows * row_len >= 32_768`, exactly the 64x512 softmax size)
  and its wake-up latency; this is recorded as the first Iteration 4 target.
- No GPU row exists in Protocol 10.0; CUDA is unavailable and the OpenCL 1.1
  F32 inference subset is not part of this campaign. No CUDA kernel was
  compiled or verified on this host.
- The pinned Python reference's internal `assert out.size == numel` constant
  overhead inside the timed callable on AIG rows is disclosed and unchanged
  since Protocol 5.0.
- Low-bit numeric changes relative to Protocol 9.0 are intentional and
  within the pre-declared tolerance (`elem_chain` F64 sum/abs_sum and
  `fused_elementwise` F32 fingerprints); within-side pair parity is
  bit-identical. Iteration 3 code changes are uncommitted at campaign time;
  source hashes of all campaign-relevant files are recorded in
  `results/raw_m10/campaign_run.json` and re-checked by the comparator.
- The `m10` release binary is 10,986,281 bytes versus 5,143,371 bytes for
  `m9_frozen`, reflecting the monomorphized F32 fused-evaluator kernel
  families and LTO build; binary size remains a tracked concern.

## 6. Reproduction

```powershell
$env:CARGO_TARGET_DIR='E:\nyxo-target'
cargo build --release --offline -p nyx_ai_bench_m10
$env:PYTHONUTF8='1'
python benchmarks\ai\run_campaign_m10.py --m10 'E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench_m10.exe' --m9-frozen 'E:\nyxo-target\scratch_objective\nyx_ai_bench_m9_frozen_backup.exe'
python benchmarks\ai\compare_results_m10.py
```

Do not run Protocol 9.0 or earlier frozen scripts in place. New iterations
must use new versioned protocol files, harness crates, raw directories and
output names while preserving all existing evidence.
