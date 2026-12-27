# ADR-0013: AI graph optimisation boundary and benchmark policy

- **Status:** Accepted (implementation record).
- **Date:** 2026-12-27
- **Deciders:** NYXO AI and compiler programs
- **Related:** [ADR-0009](0009-tiered-execution-implementation.md), [ADR-0010](0010-native-compiler-backend.md), [ADR-0011](0011-ai-hardware-backend.md), [ADR-0012](0012-native-ai-stack.md).

## Context

Two risks follow from adding AI features to a language that already has a
native compiler and frozen performance claims:

1. **Semantic drift.** Optimising tensor/float code inside the compiler could
   change the output of ordinary `.nyx` programs or invalidate the 18-suite AOT
   evidence. Container values, membership tests, dynamic types and signed zero
   are easy to mishandle in a CSE pass.
2. **Unfair or unverifiable claims.** AI benchmarks are easy to inflate by
   comparing against pure-Python loops, changing inputs/precision between
   harnesses, skipping output verification, or reporting CPU timings as GPU
   timings. Model-level claims are especially fragile when no reference
   framework is installed.

## Decision

### Graph optimisation boundary

1. **`nyx_aig` is the explicit AI graph layer.** Tensor graphs can be built,
   optimised (constant folding, algebraic simplification, CSE, elementwise
   fusion, dead-node elimination), planned (kernel selection/cache, liveness-
   based buffer reuse), specialised for known input shapes and executed with
   per-node stats. These passes operate only on explicitly constructed
   `nyx_aig::Graph` values (including graphs created from NYXO via
   `nyx_ai.graph`).

2. **Compiler integration is analysis-only and semantics-preserving.**
   - `local_cse_pass` in the native compiler merges duplicate immutable scalar
     SSA operations within a basic block. It never merges containers,
     `in`/`not in` tests, or `Unknown`/`Any` values, and only merges float
     constants that are bitwise identical. Ordinary outputs are unchanged.
   - Straight-line pure-float SSA regions may be lowered to a shadow
     `nyx_aig::Graph` for optimisation/planning diagnostics (`NYXO_AI_PLAN=1`
     prints the plan). **Code generation continues to consume the original
     SSA**; the plan is not used to rewrite emitted code. This keeps the
     freeze on the native compiler's verified output intact while providing the
     data needed for a future lowering decision.
   - Any future change that lets AI plans rewrite codegen must be a new ADR
     with differential verification against the 18-suite AOT checksums.

3. **Ordinary execution is guarded by existing tests.** Adding the bridge or
   passes must not change the 180-case corpus, the 20 differential harnesses,
   the tier equivalence tests or the AOT benchmark outputs. Failures are fixed
   rather than absorbed by updating expected outputs.

### Benchmark policy

1. **Permanent, reproducible harness.** `benchmarks/ai/` contains a release
   Rust harness (`nyx_ai_bench`) that links the workspace crates directly, a
   Python/NumPy baseline, and `compare_results.py` which merges three fresh
   runs by median into committed JSON/Markdown with raw runs preserved.

2. **Matched workloads and verified outputs.** Baseline rows use identical
   deterministic inputs/weights, f32 compute, shapes, warmup and iteration
   counts as the NYXO rows. Outputs are compared by fingerprint
   (`numel`, first, f64 sum, f64 abs-sum) with tolerance
   `2e-4 * max(1, |a|, |b|) + 1e-5`, plus byte counts, round-trip checks and
   top-1 ids. A row that fails verification fails the comparison script.
   Thread counts and environment are recorded in every results file.

3. **Honest labelling and scope.** `cuda_available` and the probe reason are
   recorded; CPU results are never labelled GPU. Model-level (`CausalLM`) rows
   are NYXO-only because PyTorch/transformers are not installed, and are not
   compared to external framework numbers. Prompt processing (prefill) and
   generation (decode step, first-token latency, decode tokens/s) are reported
   separately. Losses are reported as losses (the tensor engine loses 12/12
   matched rows on the reference host).

4. **Frozen evidence stays frozen.** `benchmarks/NYXO_PERFORMANCE_REPORT.md`,
   `benchmarks/results/` and `release/nyxo.exe`/`release/checksums.txt` are not
   rebuilt or rewritten by AI work. AI benchmarks are additional evidence, not
   a replacement for the 0.1.0 baseline.

## Consequences

- Positive: AI work cannot silently change language semantics or benchmark
  claims; every measured AI number has raw data and an output check; the
  boundary for future "optimise codegen with AI plans" work is explicit.
- Negative: the native compiler does not actually benefit from `nyx_aig`
  optimisation yet (diagnostics only), and NYXO programs must build an explicit
  `nyx_ai.graph` to get graph fusion/planning. Benchmark coverage is limited to
  CPU, a 64-token context, small models and in-process agent workloads.
- Revisit criteria: a CUDA backend (new benchmarks required, ADR-0011);
  availability of PyTorch/transformers for model-level baselines; a decision to
  lower AI plans into native codegen (new ADR + differential checks).
