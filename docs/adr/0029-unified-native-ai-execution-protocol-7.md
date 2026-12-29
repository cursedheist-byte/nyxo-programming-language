# ADR-0029: Unified native AI execution kernels and Protocol 7.0

- **Status:** Accepted (implementation record). Unifies the AIG fused-elementwise
  evaluator with the shared UIR evaluator, adds runtime-dispatched AVX1/scalar
  `vecmath` and tensor row kernels, and adds a new frozen five-side Protocol 7.0
  campaign with a stated timing-methodology revision. Does not modify ADR-0028's
  architecture, any frozen Protocol 2.5/3.0/4.0/5.0/6.0 artifact, or the frozen
  `release/nyxo.exe`.
- **Date:** 2026-12-30
- **Deciders:** NYXO program (Mission 7)
- **Related:** [ADR-0011](0011-ai-hardware-backend.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md),
  [ADR-0025](0025-ai-performance-mission-3-protocol-3.md),
  [ADR-0026](0026-high-level-ai-workflow-mission-4-protocol-4.md),
  [ADR-0027](0027-unified-compiler-runtime-mission-5-protocol-5.md),
  [ADR-0028](0028-project-eternity-optimizations-protocol-6.md).

## Context

At `bc0b1dc` the measured path still had two separate fused-elementwise
evaluators (`nyx_aig::exec::eval_fused` and `nyx_uir::eval::eval_fused`), both
scalar, both copying/converting whole tensors per call. The UIR interpreter
cloned `Tensor` structs per operand and re-validated whole graphs on every
`CompiledGraph::run_uir` call. Tensor softmax, LayerNorm, RMSNorm, embedding and
F64 elementwise math ran scalar loops. Protocol 6.0 also timed correctness
checks inside the measured closures, and its reference `python_baseline_m5.py`
keeps an O(1) `assert` inside its timed closure.

## Decision

1. **One fused-elementwise evaluator.** `nyx_uir::eval::eval_fused` is the
   shared evaluator for both UIR and legacy AIG `FusedElementwise` (via
   `map_expr`). It borrows contiguous F64/F32 leaves, converts F32 in
   256-element tiles through `vecmath::f32_to_f64`, reuses thread-local scratch,
   validates broadcast compatibility before materializing fallback leaves, and
   writes F32/F64 outputs directly. `ElemExpr` semantics stay "evaluated in
   f64, rounded once to the output dtype"; vector `exp`/`tanh`/`sigmoid` are
   within a few ULP of libm and fused vs unfused F64 chains are bit-identical.
2. **Runtime-dispatched AVX1 + scalar `vecmath`.** New `nyx_tensor::vecmath`
   uses only AVX1/SSE2/SSE4.x FP and 128-bit integer intrinsics (no AVX2/FMA,
   no 256-bit integer ops; host is Ivy Bridge, AVX1 only), gated by
   `is_x86_feature_detected!("avx")`, with scalar fallbacks and deterministic
   IEEE maxNum/minNum signed-zero/NaN handling. It backs the shared evaluator,
   F64 elementwise tensor math (`exp`, `tanh`, `sigmoid`, `silu`) and AVX1 row
   kernels for F32 softmax/LayerNorm/RMSNorm; embedding borrows native index
   slices.
3. **Compiled AIG caching without skipping validation.** `CompiledGraph`
   snapshots and validates inputs at compile time; per-call cached execution
   checks cached specs/stats, while fresh `run_graph_via_uir*` still validates.
   `execute_tensor_inst` takes borrowed `&[&Tensor]`.
4. **Protocol 7.0 five-side 2x2 + reference design.** A new versioned campaign
   (`benchmarks/ai/benchmark_protocol_m7.json`, `harness_m7/`,
   `run_campaign_m7.py`, `compare_results_m7.py`) re-measures the same 25 rows:
   `m7` (new code + timing revision), `oldmethod` (new code + Protocol 6.0
   timing), `m6_frozen` (preserved Protocol 6.0 binary + old timing),
   `m7_baseline` (`bc0b1dc` source + new timing) and `python_m5` (pinned
   reference, unchanged in-closure assert). Correctness checks are untimed in
   the four NYXO sides; the revision's effect is quantified by the five strict
   contrast families (`total`, `code_new_method`, `code_old_method`,
   `method_new_code`, `method_old_code`), never pooled into headline verdicts.
   Strict verdicts use seeded percentile-bootstrap CIs plus two-sided
   Mann-Whitney U p < 0.01; all 15 source hashes, 46 frozen-history hashes and
   4 release-binary hashes are re-verified.

## Consequences

- Measured primary `m7`: **12 WIN / 3 LOSS / 9 TIE / 1 NYXO-ONLY / 0 INVALID**
  (25/25 rows, 332 checks, 11/11 global, 9/9 audit, `audit_ok=true`).
  Tier geomeans: runtime 0.695734 (n=5, 1W/2L/2T), native 13.962046 (n=2,
  2W), integrated 1.666976 (n=16, 9W/0L/7T), end-to-end 0.465432 (n=1, 1L);
  domains G 1.639034 (n=7), B 0.465432 (n=1), A 1.666976 (n=16). No pooled
  cross-tier headline; no GPU row. Strict losses remain interpreter `sum_loop`
  (S=0.391948), BigInt factorial-50 (S=0.242268) and the CPU training step
  (S=0.465432, `lowered_to_uir=false`).
- Attribution: `total` 16F/3S/6NSD (geomean 2.223529); code effect under new
  timing 12F/4S/9NSD (1.410204); code effect under old timing 15F/0S/10NSD
  (1.559890); methodology effect on new code 10F/8S/7NSD (1.425439); on old
  code 11F/2S/12NSD (1.576743). All 36 internal pair rows have bit-identical
  fingerprints; on `m7` fused `elem_chain` is 52.45% faster than unfused.
- Disclosed limits: shared-host contention (Unity, Wazi Code, Blender
  installer, Chrome; no pinning) produced severe block effects; the preserved
  `m6_frozen` binary re-measured 2 WIN / 15 LOSS / 7 TIE + 1 NYXO-ONLY, which
  differs from the historical Protocol 6.0 campaign and is disclosed as a
  run/context effect; the method contrast is anomalous on JIT scalar rows (m7
  slower than oldmethod); `nyxo.ai`/training still do not lower to UIR; CUDA is
  not compiled/tested and OpenCL remains inference-only; no PyTorch/TF/JAX/PEFT
  comparison exists offline. Protocol 7.0 supersedes Protocol 6.0 for new
  measurements only; Protocols 2.5/3.0/4.0/5.0/6.0 remain byte-identical.

## Alternatives considered

- Reusing the Protocol 6.0 runner/harness: rejected because its sources are
  hash-pinned by frozen artifacts and its in-closure validation would confound
  code changes with harness overhead.
- Reporting a single pooled cross-tier speedup: rejected as scientifically
  invalid across distinct workload tiers and explicit protocol policy.
- Claiming CUDA/GPU training: rejected; no CUDA compiler/usable GPU exists and
  OpenCL is not wired into UIR/autograd/training.

## Revisit criteria

Re-assess when a CUDA toolkit and modern GPU are available, when PyTorch/JAX/TF
references can be installed for independent comparisons, when `nyxo.ai`
training lowers to UIR, and when the shared-host contention can be eliminated
(pinned/isolated measurement host) to resolve the methodology anomaly.
