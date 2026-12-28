# ADR-0017: Training engine hardening — public finite-difference gradcheck, accumulation fix, exact dropout resume and explicit F32-only training

- **Status:** Accepted (implementation record). Extends ADR-0012 (native AI
  stack) and ADR-0013 (benchmark policy); benchmark protocol 2.2. Does not
  claim mixed-precision/AMP training, fused optimisers or distributed training.
- **Date:** 2026-12-28
- **Deciders:** NYXO native AI stack / training engine program
- **Related:** [ADR-0011](0011-ai-hardware-backend.md),
  [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0016](0016-inference-quantization-interop.md).

## Context

Before this change the training stack (`nyx_autograd`, `nyx_nn::optim`,
`nyx_nn::train`, `nyx_nn::transformer`) could train small models, but four
things were not acceptable for a "training engine" claim:

1. Finite-difference gradient checks existed only as ad-hoc code in tests and
   example 02 (`02_autograd_gradcheck.nyx`); there was no public, reusable
   checker with explicit dtype-aware tolerances, sampling and a structured
   report.
2. `Trainer` gradient accumulation divided every micro-batch by the configured
   `grad_accum_steps`, not by the actual number of micro-batches in the final
   partial group. A step over the last partial group was therefore
   under-scaled by `group_len / grad_accum_steps`, silently changing the
   update. The existing tests only used a number of micro-batches divisible by
   `grad_accum_steps`.
3. `Trainer::save_checkpoint` persisted weights, optimiser state and trainer
   counters, but not the per-site dropout seed/counter state. A resumed model
   with `dropout > 0` restarted the mask sequence from counter 0, so
   checkpointed resume was not exact even though weights/optimiser state were.
4. Mixed precision/AMP (fp16/bf16 compute, autocast, loss scaling) was absent.
   `Trainer::new` accepted any `ModelConfig.dtype`, leaving users to discover
   at runtime that autograd training is float32-only (gradients for F16/BF16
   storage are computed in f32 and there is no loss scaling or autocast).

The mission requires: public finite-difference gradient verification with
explicit tolerances; verified fixes for training correctness and checkpoint
resume; honest treatment of mixed precision (implement only what is verified);
and tests, benchmarks and documentation that never fabricate external
comparisons.

## Decision

### 1. Public finite-difference checker (`nyx_autograd::gradcheck`)

New module `crates/nyx_autograd/src/gradcheck.rs`, exported as
`nyx_autograd::gradcheck`:

- `GradCheckConfig { eps, atol, rtol, max_elements_per_input }` with
  `f64_default()` (`eps = 1e-6`, `atol = 1e-5`, `rtol = 1e-4`),
  `f32_default()` (`eps = 1e-2`, `atol = 2e-3`, `rtol = 2e-2`),
  `for_dtype(DType)` (F32/F64 only; other dtypes are an explicit
  `AutogradError::Invalid`) and `validate()` (positive finite `eps`,
  non-negative finite `atol`/`rtol`, positive sample count when set).
- `gradcheck(build, inputs, &config) -> VResult<GradCheckReport>` where
  `build: Fn(&[Var]) -> VResult<Var>` rebuilds the scalar objective from the
  supplied variables. Requirements are explicit errors, never silent skips:
  the output must be a scalar with `requires_grad() == true`; every input must
  be a floating-point leaf with `requires_grad == true` and a known dtype
  preset (F32/F64).
- Analytic gradients come from one reverse-mode `backward()`. Numeric
  gradients are central differences
  `(f(x + eps) - f(x - eps)) / (2 * eps)` under `with_no_grad`, perturbing one
  element at a time. Every element passes iff
  `|analytic - numeric| <= atol + rtol * max(|analytic|, |numeric|)`.
- `max_elements_per_input = Some(n)` checks `n` evenly spread, deterministic
  flat indices per input instead of every element; the report always states
  `total_elements` and `checked_elements`.
- Perturbed input data is restored unconditionally (also on error) and the
  inputs' accumulated gradients are cleared after the check.
- `GradCheckReport` reports `passed`, `output_value`, `inputs` (per-input
  dtype/shape/checked/total/failed/max errors), `total_elements`,
  `checked_elements`, `failed_elements`, `max_abs_error`, `max_rel_error`,
  `worst`, and up to 32 failing elements, plus `summary()` and
  `into_result()`. `max_rel_error` uses denominator
  `max(|analytic|, |numeric|, 1e-12)`.
- The builder must be deterministic and free of stateful stochastic modules
  (for example dropout disabled or seeded); the doc comment states this
  limitation rather than pretending gradcheck can control module state.

### 2. `Trainer` gradient accumulation fix

In `crates/nyx_nn/src/train.rs`, for a group starting at micro-batch `bi`:

- `group_len = accum.min(n_batches - bi).max(1)`;
- each micro-batch loss is scaled by `1.0 / group_len as f64`;
- the optimiser step boundary is `accum_count == group_len || is_last`.

A full group of `accum` micro-batches is still a mean over `accum` batches; a
final partial group of `k < accum` micro-batches is now a mean over exactly
`k` batches. `tests/p5_training_test.rs::trainer_grad_accum_partial_final_group_matches_manual_reference`
verifies the result against a manual two-step full-batch-mean reference on the
same model/data/seed (optimizer steps = 2 for 4 micro-batches with `accum = 3`,
weights/loss/grad-norm match inside disclosed tolerances).

### 3. Exact dropout resume state

- `Dropout` exposes `seed()`, `counter()`, `set_seed()` and `set_counter()`;
  `MultiHeadAttention` exposes `dropout_seed()`, `dropout_counter()`,
  `set_dropout_seed()` and `set_dropout_counter()`. The per-forward mask seed
  derivation is unchanged (`module_seed + counter * 0x9E3779B97F4A7C15`,
  counter increments once per training forward when `p > 0`).
- `CausalLM::dropout_counters()`, `dropout_state() -> Vec<(u64, u64)>`
  (`(seed, counter)` per site, two per block: attention dropout and MLP
  dropout) and `restore_dropout_state(&[(u64, u64)])` snapshot and restore the
  state in a stable order.
- `TrainState` gains `dropout_state: Vec<DropoutMaskState { seed, counter }>`,
  serialised in `train_state.json` as
  `"dropout_state": [{"seed": "<decimal>", "counter": "<decimal>"}, ...]`
  (u64 values as decimal strings to avoid JSON integer precision loss; the
  parser also accepts non-negative JSON integers). A missing field is accepted
  and yields an empty list for legacy checkpoints.
- `Trainer::save_checkpoint` (via `save_checkpoint_inner`) captures
  `model.dropout_state()` into the state before writing; `load_checkpoint`
  restores it into the model whenever the saved list is non-empty. A
  checkpoint written by this version resumes with identical masks; a legacy
  checkpoint without `dropout_state` still loads but resumes dropout with a
  fresh mask sequence, which is documented in the module docs and
  `docs/ai/TRAINING.md`.
- Checkpoint contents: `model.safetensors`, `optimizer.safetensors`,
  `train_config.json`, `train_state.json`.

### 4. Mixed precision is explicitly unavailable

- `Trainer::new` now rejects `model.config.dtype != DType::F32` with
  `NnError::Invalid("Trainer supports F32 models only; got ... (mixed-precision
  training is not implemented or verified)")`.
- No AMP autocast, loss scaling, fp16/bf16 compute kernels or mixed-precision
  rows are claimed. `Tensor::cast` remains an explicit user operation, and
  F16/BF16 remain storage formats computed in f32 (ADR-0012). F64 autograd and
  F64 `CausalLM` continue to work for gradient verification (gradcheck) but
  `Trainer` is F32-only.

### 5. Tests and benchmark protocol 2.2

New tests:

- `crates/nyx_autograd/tests/gradcheck_api_test.rs` (3 tests): passing check
  and report contents, detection of a deliberately wrong analytic gradient
  with failure details, config/dtype/input validation errors.
- `crates/nyx_nn/tests/p5_training_test.rs` (6 tests): finite-difference
  verification across arithmetic/broadcast/matmul/softmax/reductions/views,
  norms, conv2d/pool2d, embedding/concat/dropout, modules (Linear, LoRA,
  LayerNorm, RmsNorm, Embedding, Conv2d, Pool2d), all losses, CausalLM f64
  (two architectures), LoRA CausalLM f64, sampled CausalLM f32; accumulation
  partial-group equivalence; dropout checkpoint resume equality; non-F32
  `Trainer::new` rejection.

Benchmark protocol 2.2 (`benchmarks/ai/benchmark_protocol.json`, manifest 2.2)
adds five Domain-B NYXO-only rows (PyTorch/PEFT are not installed on the
reference host, so they carry `reference_available=false` and are never
counted as wins/losses):

| Row | What is measured | Pre-registered self-check |
|---|---|---|
| `gradcheck.mlp.b4x8_8_12_4_f64` | Public `gradcheck` pass over a f64 Linear(8->12)+GELU+Linear(12->4)+MSE MLP, all 192 elements checked | `gradcheck_max_abs_error <= 1e-5` and `self_verified=true` (zero failures, 192/192 checked) |
| `gradcheck.causal_lm.b1x5_f64_sampled` | `gradcheck` through a full f64 CausalLM (RoPE/GQA/RMSNorm/SwiGLU/tied head/cross-entropy), 2 sampled elements on each of 4 tensors (8 of 1296) | `gradcheck_max_abs_error <= 1e-5` and `self_verified=true` |
| `causal_lm.lora_train_step.b1x32_f32` | LoRA (`apply_lora(rank=8, alpha=16)`) training step with only adapters trainable, 30 sequential steps | `loss_last_measured < loss_first_measured` (inequality) |
| `trainer.grad_accum.b7x8_accum3_f32` | One `Trainer::train` epoch over 4 micro-batches with `accum=3` (groups 3+1) | weights <= 2e-4, loss <= 1e-4, grad norm <= 2e-3 vs manual full-batch-mean reference; `self_verified=true` |
| `trainer.checkpoint_roundtrip.b1x8_f32` | Dropout-enabled CausalLM save+load roundtrip after 3 optimiser steps | weights diff 0.0, optimizer diff 0.0, dropout state restored, counters equal; `self_verified=true` |

`compare_results.py` now honours a protocol-supplied `self_check.method`
description (other rows keep the default f32-engine wording), records the new
detail/structural fields in the manifest, and bumps manifest/protocol version
to 2.2. Protocol 2.2 has 58 rows = 46 CPU rows (29 matched + 17 NYXO-only) +
12 GPU NYXO-only rows.

### 6. Measured protocol 2.2 results (reference host, 3 pooled runs)

This window re-measured all rows (all three NYXO runs then all three Python
runs, same shared host); the protocol 2.2 numbers supersede the protocol 2.1
window reported in ADR-0016 for current documentation, while the ADR-0016
record stays as history:

- **All 29 matched rows PASS** (12 Domain A, 13 Domain C, 4 Domain D);
  fingerprint drift across runs 0.0; all 6 protocol self-checks PASS.
- Domain A: 6/12 wins, geomean S = 0.598 (tensor 5/8, quantized matmul 0/3,
  fused attention 1/1).
- Domain B: 0 matched, 9 NYXO-only rows (4 prior training rows + 5 P5 rows).
- Domain C: 2/13 wins, geomean S = 0.297; 2 NYXO-only quantized model rows.
- Domain D: 0/4 wins, geomean S = 0.075; 2 NYXO-only retriever rows.
- Domain E: 0 matched, 4 NYXO-only rows.
- GPU: 12 NYXO-only rows, all output-verified.
- P5 row highlights (NYXO-only, not wins): `gradcheck.mlp` median 10.92 ms
  (91.5 passes/s, max_abs_error 3.39e-9); `gradcheck.causal_lm` sampled
  5.28 ms (189.5 passes/s, max_abs_error 3.11e-10); LoRA train step 18.76 ms
  (53.3 steps/s, loss 6.039 -> 4.313 over 30 steps, 26,624 adapter params);
  `trainer.grad_accum` 5.84 ms/epoch (weights diff 2.98e-8 vs reference);
  checkpoint roundtrip 19.01 ms (52.6 roundtrips/s, 3,552,383 bytes, diff 0.0).

## Consequences

- Gradients are verifiable through a public, documented API with explicit
  per-dtype tolerances and machine-readable reports; tests and the harness use
  the same code path users call.
- `trainer.grad_accum` and checkpoint resume now behave as documented; both
  are verified by equivalence tests and protocol self-checks.
- Full gradcheck over a parameter costs `2 * checked_elements` extra forward
  passes; `max_elements_per_input` provides deterministic sampling for larger
  graphs (the CausalLM row checks 8 of 1296 elements, disclosed).
- `Trainer` rejects non-F32 models up front instead of failing later or
  silently mis-training; mixed precision remains honestly unavailable.
- Domain B remains NYXO-only on this host; no PyTorch comparison is fabricated.
- Legacy checkpoints without `dropout_state` load but cannot replay the exact
  dropout mask sequence; the limitation is explicit.

## Alternatives considered

1. **Use PyTorch `autograd.gradcheck` as the reference.** Rejected: PyTorch is
   not installed offline and adding it would break the zero-dependency/offline
   policy; the public Rust checker is the product feature being tested.
2. **Check only a random subset of elements by default.** Rejected: default is
   every element; sampling is explicit (`max_elements_per_input`) and reported
   (`checked_elements` / `total_elements`) so a sampled pass cannot be confused
   with a full check.
3. **Persist dropout counters inside the model safetensors metadata.**
   Rejected: counters are trainer/runtime state and belong in
   `train_state.json`; keeping model weights clean avoids coupling weight
   interchange to training state.
4. **Accept F16/BF16 in `Trainer` by casting to F32 internally.** Rejected:
   that would mix storage and compute semantics without verification; explicit
   rejection is the honest boundary until real mixed-precision support with
   tests exists.
5. **Report Domain B rows as benchmark wins.** Rejected: policy (ADR-0013)
   forbids counting NYXO-only rows as wins/losses; they are reported as
   self-checked NYXO-only measurements.

## Revisit criteria

- Revisit mixed-precision support when fp16/bf16 compute and loss scaling can
  be implemented and verified against finite differences without hidden f32
  upcasts.
- Revisit Domain B external comparison if PyTorch or another training framework
  is installed on the reference host (rows would gain a reference counterpart
  and leave the NYXO-only set).
- Revisit gradcheck sampling limits if full checks of larger graphs become
  cheap enough to run in CI.
- Revisit legacy checkpoint behaviour if exact resume is required for old
  checkpoints (would need a migration/version marker).

## References

- `crates/nyx_autograd/src/gradcheck.rs`,
  `crates/nyx_autograd/tests/gradcheck_api_test.rs`
- `crates/nyx_nn/src/{train.rs,layers.rs,transformer.rs}`,
  `crates/nyx_nn/tests/p5_training_test.rs`
- `benchmarks/ai/harness/src/train.rs`,
  `benchmarks/ai/benchmark_protocol.json` (protocol 2.2),
  `benchmarks/ai/compare_results.py`, `benchmarks/ai/RESULTS.md`
- `docs/ai/{TRAINING,STATUS,BENCHMARKS,ARCHITECTURE}.md`
- ADR-0012, ADR-0013, ADR-0016.
