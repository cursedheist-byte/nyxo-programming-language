# Training and fine-tuning

NYXO's training stack is native Rust (`nyx_nn` + `nyx_autograd`) and is
exercised from NYXO source in `examples/ai/03_neural_networks.nyx`,
`examples/ai/04_transformer_lm.nyx` and `examples/ai/02_autograd_gradcheck.nyx`.
`Trainer` trains **float32 models only** on CPU; float64 autograd and
`CausalLM` are supported for finite-difference gradient verification. Non-F32
models are rejected explicitly by `Trainer::new` (see Mixed precision below).

## High-level training with `nyxo.ai` (Mission 4)

```python
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(2, 16), ai.GELU(), ai.Dense(16, 3)])
model.compile(optimizer=ai.AdamW(lr=0.03), loss=ai.CrossEntropy(label_smoothing=0.02), metrics=["accuracy"])
data = ai.Dataset.from_csv("train.csv", target="label", normalize=True)
history = model.fit(data, epochs=80, batch_size=8, verbose=False, seed=7)
```

This executes real forward/backward/optimizer parameter updates on CPU through
the interpreter/VM (tier 3). `Dataset` loads CSV/JSON/JSONL, arrays/tensors,
image folders and text windows; `compile` accepts SGD/Adam/AdamW, eight losses
(including label-smoothed cross-entropy and Huber), metrics and constant/
cosine/linear/step schedules; `fit` supports validation splits, early stopping,
gradient clipping/accumulation, checkpoints and resume; `evaluate`, `predict`,
`predict_classes`, `predict_proba` and `summary` complete the loop.
`model.save(path)` / `ai.load_model(path)` use the `nyxo.model.v1` container
(magic `NYXOMOD1`, SHA-256 checked) and reload a compiled model for inference.
Saving unmerged LoRA adapters raises `NotImplementedError` (call `merge_lora()`
first or use `state_dict()`), and custom `ai.Model` checkpoint save/load is
explicitly unsupported. `nyxo.ai` is not supported by native AOT. Examples
A–F in `examples/ai/mission4/` exercise classification, regression, image
classification, a tiny transformer LM, LoRA fine-tuning and inference.

## What works

| Piece | Details |
|---|---|
| Optimisers | `SGD` (momentum, dampening, weight decay, Nesterov), `Adam`, `AdamW`; state dicts serialise to JSON / Safetensors for checkpoints |
| Gradient utilities | `clip_grad_norm`, `clip_grad_value`, `set_requires_grad`, `trainable` |
| Gradient verification | Public `nyx_autograd::gradcheck` (Rust API, `gradcheck` module): `GradCheckConfig` with `eps`, `atol`, `rtol`, `max_elements_per_input`; presets `f64_default()` (1e-6 / 1e-5 / 1e-4), `f32_default()` (1e-2 / 2e-3 / 2e-2), `for_dtype(F32\|F64)`; central differences under `no_grad`, per-element criterion `\|analytic - numeric\| <= atol + rtol * max(\|analytic\|, \|numeric\|)`, unconditional restore of original inputs, structured `GradCheckReport` (`passed`, per-input counts, `max_abs_error`, `max_rel_error`, failures capped at 32, `summary()`, `into_result()`). F32/F64 floating leaf inputs only; deterministic builders (no stateful stochastic modules) |
| LR schedules | `Constant`, `WarmupConstant`, `Cosine` (warmup + cosine decay to `min_lr_ratio`), `Step` (gamma every N steps), `Linear` (warmup + linear decay) |
| Losses | `mse_loss`, `l1_loss`, `cross_entropy_loss` (logits, ignore index), **Mission 4 `cross_entropy_loss_smoothed` (label smoothing, validated 0 ≤ ε < 0.5)**, `nll_loss`, `binary_cross_entropy_loss`, `bce_with_logits_loss`; reductions `mean`/`sum`/`none` |
| Layers (M4) | `BatchNorm1d` (`BatchNorm1d::new`, train/eval running stats, buffers saved in checkpoints), `MultiHeadAttention`, grouped-query attention and `TransformerBlock` training paths, `Linear::attach_lora`/`merge_lora` |
| Datasets | `CausalLmDataset` built from token ids with a fixed window length; `collate_windows`, `DataLoader` (batch size, shuffle with seed, drop_last), `split_tokens(tokens, seq_len, val_fraction, seed)` (deterministic train/val split) |
| Trainer | `Trainer::new(model, TrainConfig)`; `TrainConfig` has `base_lr`, `weight_decay`, `max_grad_norm`, `grad_accum_steps`, `schedule`, `total_steps`, `log_every`, `checkpoint_every_steps`, plus batch/epoch fields; serialises via `to_json`/`from_json`. **Gradient accumulation** scales each micro-batch group by its actual group length (`min(grad_accum_steps, remaining micro-batches)`), so a final partial group is a true mean over its micro-batches (fixed and verified in ADR-0017) |
| Metrics | per-batch loss/accuracy/grad norm/lr, per-epoch train/val loss & accuracy, perplexity helpers, tokens/s and samples/s, history |
| Checkpoint/resume | `Trainer::save_checkpoint(dir)` / `Trainer::load_checkpoint(dir)` write `model.safetensors`, `optimizer.safetensors`, `train_config.json` and `train_state.json` (counters + `dropout_state` seed/counter pairs as decimal strings); resume continues epoch/step/tokens counters, optimiser state and the per-site dropout mask sequence exactly. Legacy checkpoints without `dropout_state` load with a fresh dropout sequence |
| Determinism | seeded initialisers, seeded shuffling, seeded dropout masks with persisted `(seed, counter)` state; CPU kernels are deterministic for identical shapes/thread counts (matmul reductions are split across a fixed number of threads) |
| LoRA | `CausalLM::apply_lora(rank, alpha, seed)` attaches adapters to 4 attention projections + 2 (GELU MLP) or 3 (SwiGLU MLP) feed-forward projections per block, freezes embeddings/norms/LM head, and leaves adapters trainable; `merge_lora()` folds adapters back into the base weights; `tests/p5_training_test.rs` verifies LoRA gradients by finite differences. Mission 4 exposes `Linear::attach_lora`/`merge_lora` and `layer.attach_lora`/`merge_lora` from `nyxo.ai`; unmerged adapters cannot be saved as `nyxo.model.v1` (explicit `NotImplementedError`); example E fine-tunes only the 72 adapter parameters and verifies the frozen base hidden layer is unchanged |

## Typical training loop (NYXO)

```python
from nyx_ai import Tensor, Var, nn, optim, losses

model = nn.Sequential([nn.Linear(1, 16, seed=1), nn.ReLU(), nn.Linear(16, 1, seed=2)])
opt = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.001)
x = Var(Tensor([[float(i)] for i in range(16)]))
y = Var(Tensor([[2.0 * float(i) + 1.0] for i in range(16)]))
for step in range(200):
    opt.zero_grad()
    loss = losses.mse_loss(model(x), y)
    loss.backward()
    opt.step()
```

For a language model, example 04 builds a BPE tokenizer, splits tokens into
train/val `CausalLmDataset`s, trains a `CausalLM` (`nn.Trainer(model, cfg)`,
`trainer.train(train_ds, val_ds)`), saves a checkpoint, resumes from it,
generates greedily and with sampling, and verifies that KV-cached decoding
matches full forward propagation and that logits survive save/load.

## Gradient verification (Rust API)

```rust
use nyx_autograd::gradcheck::{gradcheck, GradCheckConfig};
use nyx_autograd::ops as A;

let cfg = GradCheckConfig::f64_default(); // eps=1e-6, atol=1e-5, rtol=1e-4
let report = gradcheck(
    |vars| {
        // rebuild the scalar objective from `vars` using nyx_autograd::ops / nyx_nn modules
        let squared = vars[0].mul(&vars[0])?;
        A::mean_all(&squared)
    },
    &inputs, // floating leaf Vars with requires_grad = true
    &cfg,
)?;
assert!(report.passed, "{}", report.summary());
```

- The closure must be deterministic and free of stateful stochastic modules
  (disable dropout or fix seeds before building the graph).
- The output must be a scalar with `requires_grad() == true`.
- `max_elements_per_input = Some(n)` deterministically checks `n` evenly
  spread elements per input; the report records `checked_elements` and
  `total_elements` so sampled checks are never confused with full ones.
- Analytic gradients come from `Var::backward`; numeric gradients are central
  differences `(f(x+eps) - f(x-eps)) / (2*eps)` under `no_grad`. Original input
  data is restored and input gradients cleared after the check.
- `GradCheckConfig::f32_default()` uses wider tolerances (1e-2 / 2e-3 / 2e-2)
  because float32 finite differences are inherently noisy; this is explicit,
  not a hidden relaxation.

The test matrix in `crates/nyx_nn/tests/p5_training_test.rs` checks arithmetic,
broadcasting, matmul, softmax, reductions, views, norms, conv2d/pool2d,
embedding/concat/dropout, `Linear`/`LoRA`/`LayerNorm`/`RmsNorm`/`Embedding`/
`Conv2d`/`Pool2d`, all losses, `CausalLM` in float64 (two architectures), LoRA
`CausalLM`, and a sampled float32 `CausalLM`.

## Mixed precision

**Unavailable — explicitly rejected.** `Trainer::new` returns
`NnError::Invalid("Trainer supports F32 models only; got ... (mixed-precision
training is not implemented or verified)")` for any model whose
`ModelConfig.dtype` is not `DType::F32`. There is no autocast, loss scaling,
fp16/bf16 compute path or mixed-precision benchmark row. `Tensor::cast` remains
an explicit user operation; F16/BF16 tensors are storage formats computed in
f32 (ADR-0012).

## Fine-tuning (LoRA)

`CausalLM.apply_lora(rank, alpha, seed)` attaches low-rank adapters to the
attention/MLP linear layers (`LoraParts` on `Linear`, also available directly
on `nn.Linear`). `set_lora_requires`/`trainable` let a caller freeze base
weights and optimise only adapters; `merge_lora()` folds the adapters back
into the base weights for inference. For a GELU-MLP `CausalLM` with 2 blocks,
`apply_lora` returns 12 modules (4 attention + 2 MLP per block). This is a small
inference/fine-tuning mechanism, not a PEFT implementation.

**Not implemented:** QLoRA, quantised training, checkpoint sharding, mixed
precision/AMP, gradient checkpointing, activation offloading, distributed or
data-parallel training, fused optimiser kernels, or a data-parallel sampler.
Quantisation exists as weight-only INT8/INT4 inference (ADR-0016) and GGUF
Q8_0 (de)quantisation helpers for storage/interchange, not as a training mode.

## Interoperability notes for checkpoints

- `CausalLM.save(dir)` writes config and weights into a directory using
  Safetensors; `CausalLM.load(dir)` validates shapes/dtypes before loading.
- `Trainer` checkpoints contain `model.safetensors`,
  `optimizer.safetensors`, `train_config.json` and `train_state.json`. The
  trainer state includes `dropout_state: [{"seed": "...", "counter": "..."}]`
  (decimal u64 strings; missing in legacy checkpoints = fresh mask sequence).
- `Trainer::load_checkpoint` restores weights, optimiser state, counters and
  (when present) dropout state, then resumes from the next epoch/step.
- There is no Hugging Face `from_pretrained` loader for `ModelConfig`; configs
  are NYXO's own validated JSON. HF Llama-subset checkpoint interop is for
  inference (`CausalLM::save_hf/load_hf`, `CausalLMEngine::from_hf_pretrained`).

## Where it is tested

- `crates/nyx_autograd/tests/autograd_tests.rs` (13 tests) and
  `gradcheck_api_test.rs` (3 tests) - autograd, finite-difference API,
  structured failures, validation errors.
- `crates/nyx_nn/tests/optim_losses_test.rs` (7 tests, incl. Mission 4
  BatchNorm1d / label-smoothed cross-entropy / MHA/GQA/block cases) - optimiser
  maths, schedules, clipping, losses vs hand-computed references.
- `crates/nyx_runtime/tests/nyxo_api.rs` (16), `nyxo_media.rs` (4) and
  `mission4_examples.rs` (2) - the Mission 4 `nyxo.ai` bridge, training,
  checkpoints, media bindings and examples; `crates/nyx_runtime/tests/
  ai_cases/{11_nyxo_four_line,12_nyxo_media}.nyx` run byte-exactly.
- `examples/ai/mission4/` A–F (release binary, four-line workflow, regression,
  image classification, transformer LM, LoRA fine-tune, inference) with
  recorded results in `examples/ai/mission4/results/`.
- `crates/nyx_nn/tests/train_test.rs` - datasets, loader, deterministic
  shuffling, training convergence on synthetic tasks, checkpoint/resume.
- `crates/nyx_nn/tests/p5_training_test.rs` (6 tests) - finite-difference
  matrix across ops/modules/CausalLM/LoRA, partial-group accumulation
  equivalence, dropout resume equality, non-F32 Trainer rejection.
- `crates/nyx_nn/tests/transformer_test.rs` and `generation_test.rs` - model,
  KV cache, sampling controls, save/load.
- `examples/ai/03_neural_networks.nyx` (MSE 279.0 -> 0.0038 on the 1-D fit,
  accuracy 1.0 on the classification split) and `04_transformer_lm.nyx`.
- Benchmarks (Domain B, NYXO-only, re-measured in protocol 2.3):
  `gradcheck.mlp.b4x8_8_12_4_f64`, `gradcheck.causal_lm.b1x5_f64_sampled`,
  `causal_lm.lora_train_step.b1x32_f32`, `trainer.grad_accum.b7x8_accum3_f32`,
  `trainer.checkpoint_roundtrip.b1x8_f32` plus the four pre-existing MLP /
  CausalLM training-step rows. See ADR-0017 and `benchmarks/ai/RESULTS.md`.
