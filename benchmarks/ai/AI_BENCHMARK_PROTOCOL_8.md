# NYXO AI Benchmark Protocol 8.0 - Three-Way Paired Verification of Iteration 1 Runtime and Training Optimizations

Status: **new versioned protocol with audited post-campaign results (2026-12-30)**.
Machine-readable specification: [`benchmark_protocol_m8.json`](benchmark_protocol_m8.json)
(SHA-256 `2ed7428f067c6a3184cf002a332eb9feeb3f7b985ab970cdaa55ac158c854ba8`).
The JSON is authoritative if this narrative differs in wording.

Protocol 8.0 does **not** modify, re-run in place, or re-label any Protocol
2.5, 3.0, 4.0, 5.0, 6.0 or 7.0 artifact. All historical protocol files, raw
blocks, manifests, scorecards, reports, frozen harness sources and frozen
scripts stay byte-identical; 110 of their SHA-256 hashes are pinned in the
Protocol 8.0 JSON (including the complete Protocol 7.0 release evidence) and
re-verified by `compare_results_m8.py` before any result is accepted.

## 1. Purpose and scope

Protocol 8.0 re-measures the inherited 25-row `m5.*` compiler / runtime /
tensor / training matrix after the Iteration 1 optimizations:

- a pre-decoded compiled-plan UIR interpreter (`CompiledModule`,
  `FastOp` specialisations, phi-source move elision by compile-time liveness,
  borrowed arithmetic helpers, statically specialised float/int comparisons),
  BigInt `Cast Int->BigInt` + multiply fusion with in-place scalar multiply,
  and a typed-slot scalar executor with dynamic fallback on value-kind
  mismatch;
- CPU tensor/autograd improvements (direct F32 allocation/fill, F32 unary
  map, broadcast gather fast path, borrowed storage slices, dense-indexed
  autograd graph traversal with fast pointer-id hashing, dense gradient
  slots and dtype-specialized copies) and a fused SGD fast path with exact
  branch handling and bit-exact generic fallback.

The campaign compares three sides on the same host, rows, shapes, dtypes and
algorithms:

- `m8`: current Iteration 1 code + Protocol 8.0 `harness_m8` timing (primary);
- `m7_frozen`: preserved Protocol 7.0 release binary built at `9e9efa0` +
  frozen `harness_m7` timing (control);
- `python_m5`: pinned unchanged `python_baseline_m5.py` manual CPython 3.14.7 /
  NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 reference (24 matched rows).

`harness_m8` runs the exact Protocol 7.0 timing code (warm-up 3, 30 measured
reps, correctness/fingerprint checks outside the timed closures); its only
source changes are harness metadata (`nyx_ai_bench_m8`, `protocol_version`
8.0, harness crate path, timing-methodology text). The `m8` vs `m7_frozen`
contrast therefore isolates Iteration 1 code changes under identical timing
methodology. The Python reference is unmodified since Protocol 5.0.

## 2. Campaign design and provenance

- 4 blocks, 3 fresh processes per block = 12 child processes, ABBA order:
  - block 1: `m8 -> m7_frozen -> python_m5`
  - block 2: `python_m5 -> m7_frozen -> m8`
  - block 3: `m8 -> m7_frozen -> python_m5`
  - block 4: `python_m5 -> m7_frozen -> m8`
- 25 rows per NYXO run (`--only m5`) and 24 matched rows per Python run;
  4 blocks x 30 reps = 120 pooled per-rep samples per side per matched row.
- Raw files and logs: `benchmarks/ai/results/raw_m8/block{1..4}_{m8,m7_frozen,python_m5}.json`
  and `results/raw_m8/logs/`, plus `results/raw_m8/campaign_run.json` with
  step commands, exit codes, elapsed times, SHA-256 of every output, source
  hashes, binary hashes and host process snapshots.
- Environment: NYXO children run with `PYTHONUTF8=1` and
  `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS`,
  `RAYON_NUM_THREADS` removed; Python child runs with `PYTHONUTF8=1`,
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`. Both NYXO binaries are
  release builds with `nyx_tensor_threads=8`; `m8` declares `harness_m8` /
  protocol 8.0 and `m7_frozen` declares frozen `harness_m7` / protocol 7.0.
- Preferred binaries: `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m8.exe`
  (SHA-256 `a9b2e873615c1da52809e696ae2db8faa283efc9193f4b610872c243102b74dd`)
  and the preserved frozen `nyx_ai_bench_m7.exe`
  (SHA-256 `d0ad90e0f0914f871abdde6cfe1a22dd585052321e108894058ff1852c956a14`).

## 3. Validation and classification rules

`compare_results_m8.py` re-reads all 12 raw block files and `campaign_run.json`
and enforces:

- all pinned frozen-history hashes match; Protocols 2.5/3.0/4.0/5.0/6.0/7.0
  protocol files are unchanged; Protocol 6.0/7.0 artifacts are present;
- campaign manifest: `ok=true`, 4 blocks, 12 steps in declared ABBA order,
  all exit 0, written, SHA-256 matching raw files, current source hashes and
  distinct binary hashes for `m8` and `m7_frozen`;
- row sets and order match the protocol (25 NYXO rows, 24 Python rows), no
  duplicates; per-block arithmetic (`total_ms`, median `per_iter_ms`, `rate`,
  `flops_per_iter`, `gflops`), sample counts (30), warm-up (3), finite
  positive samples and recomputed `describe_samples` statistics;
- deterministic fields/extras constant across blocks and sides; scalar
  results exact against the Python reference; numeric fingerprints constant
  across blocks, within tolerance `2e-4*max(1,|a|,|b|)+1e-5` against the
  reference on both NYXO sides and agreeing between `m8` and `m7_frozen`;
  pair parity bit-identical for `elem_chain` unfused/fused and all 8 AIG
  legacy/UIR pairs on both NYXO sides; training parameter count `4160`,
  decreasing losses matching the reference within 1e-4; AOT self-check
  (`result_value=20000100000`, subprocess, instructions >= 1, no fingerprint);
  metadata contracts and throughput-ratio consistency.

Against the pinned Python reference the strict Protocol 3.0/5.0/6.0/7.0 rules
are unchanged:

- `NYXO WIN` iff `S > 1` and bootstrap 95% CI low(S) > 1 and Mann-Whitney
  `p < 0.01`;
- `NYXO LOSS` iff `S < 1` and bootstrap 95% CI high(S) < 1 and `p < 0.01`;
- `STATISTICAL TIE` otherwise (ties are never promoted to wins);
- `NYXO-ONLY` for rows with `reference_available=false` (never win/loss);
- `INVALID` if any validation/correctness check fails.

The Iteration 1 code-change contrast `m8_vs_m7_frozen` uses
`S = T_m7_frozen / T_m8` with the same seeded bootstrap and Mann-Whitney
threshold, reported as `FASTER` / `SLOWER` / `NO SIGNIFICANT DIFFERENCE`.
It and NYXO-internal pair timing deltas are engineering attribution only and
are never counted as matched verdicts.

## 4. Audited results

Generated by `compare_results_m8.py`:
`results/comparison_m8.json` (SHA-256
`45661f7ecd0c51fb615cf23c35eea9b8dbaa77e714ad01864b14aa44b6a6f2ab`),
`results/comparison_m8.md`, `results/methodology_audit_m8.json`,
`protocol8_manifest.json`, `PROTOCOL_8_SCORECARD.md`.

Audit: **25/25 rows valid, 326/326 row checks passed, 11/11 global checks,
9/9 protocol audit checks, `audit_ok=true`, 0 INVALID**, 110 frozen-history
hashes verified.

Primary `m8` vs pinned manual CPython/NumPy: **20 WIN / 3 LOSS / 1 TIE +
1 NYXO-ONLY / 0 INVALID** (context geomean S 1.840234 over 24 verified
matched rows; reported per tier only):

- runtime tier: 5/5 WIN, geomean S 1.622476 (n=5): sum_loop interpreter
  S=1.5328 (fixed from Protocol 7.0 LOSS 0.391948), factorial-50 interpreter
  S=1.7258 (fixed from Protocol 7.0 LOSS 0.242268);
- native tier: 2/2 WIN, geomean S 14.279308 (n=2): sum_loop JIT S=17.0523,
  float loop JIT S=11.9573;
- end-to-end tier: training step LOSS S=0.831263 (0.0966 ms vs 0.0803 ms;
  improved from Protocol 7.0's 0.465432 but still slower than the reference),
  AOT row NYXO-ONLY (median 6.3328 ms, checks pass);
- integrated tier: 13 WIN / 2 LOSS / 1 TIE, geomean S 1.557065 (n=16):
  elem_chain unfused S=1.0744, fused S=2.5505; legacy/UIR matmul 1.4187 /
  1.2368; softmax 1.6346 / 3.6440; layernorm 5.3878 / 4.7643; rmsnorm 3.1000
  / 3.3529; legacy MLP TIE S=0.3786 (CI [0.350, 1.139], p=0.0174); UIR MLP
  LOSS S=0.3384; legacy embedding WIN 1.1137; UIR embedding LOSS S=0.7751;
  attention 1.6045 / 1.4787; fused_elementwise 1.2878 / 1.2667.

Control `m7_frozen` vs the same Python samples: 17 WIN / 4 LOSS / 3 TIE +
1 NYXO-ONLY; geomean S 1.665785 (n=24). This control re-measurement differs
from the historical Protocol 7.0 verdicts (12/3/9+1) because it ran against
fresh Python samples on the same shared, noisy host; historical numbers are
never substituted for fresh blocks. The code-change contrast `m8` vs
`m7_frozen` is 8 FASTER / 6 SLOWER / 11 NO SIGNIFICANT DIFFERENCE, geomean S
1.098477 (n=25): clear FASTER on sum_loop interpreter (S=3.8616), factorial-50
(S=5.8387), training step (S=1.2070), legacy matmul (1.1181), UIR softmax
(2.3197), legacy fused_elementwise (1.4451); SLOWER on UIR matmul (0.6357),
UIR layernorm (0.6787), legacy rmsnorm (0.7343), UIR embedding (0.5503), UIR
attention (0.8719), AOT launch (0.9587); the remaining rows are ties.

## 5. Limitations and honest interpretation

- The external reference is manual CPython/NumPy, not PyTorch/JAX/TensorFlow/
  CUDA; PyTorch, TensorFlow, JAX, Triton, PEFT and related frameworks are not
  installed and no framework-class comparison is claimed.
- The host is a shared Windows workstation with no CPU pinning/priority
  elevation; microsecond-scale AIG rows are noise-sensitive and ABBA
  repetition/nonparametric tests do not remove load noise.
- No GPU row exists in Protocol 8.0; CUDA is unavailable and the OpenCL 1.1
  F32 inference subset is not part of this campaign.
- Remaining verified losses are real engineering targets for the next
  iteration: the CPU training step, AIG UIR MLP-ReLU (myriad small GEMMs /
  relu chain), and AIG UIR embedding; the UIR vs legacy gaps on several AIG
  rows point at remaining UIR dispatch/interpreter overhead.
- Protocol 8.0 ran before the Iteration 1 commit; source hashes are recorded
  in `results/raw_m8/campaign_run.json` and re-checked by the comparator.

## 6. Reproduction

```powershell
$env:PYTHONUTF8='1'
python benchmarks\ai\run_campaign_m8.py --raw-dir benchmarks\ai\results\raw_m8
python benchmarks\ai\compare_results_m8.py
```

Do not run Protocol 7.0 or earlier frozen scripts in place. New iterations
must use new versioned protocol files, harness crates, raw directories and
output names while preserving all existing evidence.
