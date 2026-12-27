# Training and fine-tuning

NYXO's training stack is native Rust (`nyx_nn` + `nyx_autograd`) and is
exercised from NYXO source in `examples/ai/03_neural_networks.nyx` and
`examples/ai/04_transformer_lm.nyx`. It is float32 end to end on CPU.

## What works

| Piece | Details |
|---|---|
| Optimisers | `SGD` (momentum, dampening, weight decay, Nesterov), `Adam`, `AdamW`; state dicts serialise to JSON |
| Gradient utilities | `clip_grad_norm`, `clip_grad_value`, `set_requires_grad`, `trainable` |
| LR schedules | `Constant`, `WarmupConstant`, `Cosine` (warmup + cosine decay to `min_lr_ratio`), `Step` (gamma every N steps), `Linear` (warmup + linear decay) |
| Losses | `mse_loss`, `l1_loss`, `cross_entropy_loss` (logits, ignore index), `nll_loss`, `binary_cross_entropy_loss`, `bce_with_logits_loss`; reductions `mean`/`sum`/`none` |
| Datasets | `CausalLmDataset` built from token ids with a fixed window length; `collate_windows`, `DataLoader` (batch size, shuffle with seed, drop_last), `split_tokens(tokens, seq_len, val_fraction, seed)` (deterministic train/val split) |
| Trainer | `Trainer::new(model, TrainConfig)`; `TrainConfig` has `base_lr`, `weight_decay`, `max_grad_norm`, `grad_accum_steps`, `schedule`, `total_steps`, `log_every`, `checkpoint_every_steps`, plus batch/epoch fields; serialises via `to_json`/`from_json` |
| Metrics | per-batch loss/accuracy/grad norm/lr, per-epoch train/val loss & accuracy, perplexity helpers, tokens/s and samples/s, history |
| Checkpoint/resume | `Trainer::save_checkpoint(dir)` / `Trainer::load_checkpoint(dir)` store trainer state + config JSON and model weights in Safetensors; resume continues epoch/step counters and optimiser state |
| Determinism | seeded initialisers, seeded shuffling, seeded dropout masks; CPU kernels are deterministic for identical shapes/thread counts (matmul reductions are split across a fixed number of threads) |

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

## Fine-tuning (LoRA)

`CausalLM.apply_lora(rank, alpha, seed)` attaches low-rank adapters to the
attention/MLP linear layers (`LoraParts` on `Linear`, also available directly
on `nn.Linear`). `set_lora_requires`/`trainable` let a caller freeze base
weights and optimise only adapters; `merge_lora()` folds the adapters back
into the base weights for inference. This is a small inference/fine-tuning
mechanism, not a PEFT implementation.

**Not implemented:** QLoRA, quantised training, checkpoint sharding, mixed
precision/AMP, gradient checkpointing, activation offloading, distributed or
data-parallel training, fused optimiser kernels, or a data-parallel sampler.
Quantisation exists only as GGUF Q8_0 (de)quantisation helpers for
storage/interchange, not as a training mode.

## Interoperability notes for checkpoints

- `CausalLM.save(dir)` writes config and weights into a directory using
  Safetensors; `CausalLM.load(dir)` validates shapes/dtypes before loading.
- `Trainer` checkpoints use the same model container plus `trainer.json`.
- There is no Hugging Face `from_pretrained` loader; configs are NYXO's own
  validated `ModelConfig` JSON shape.

## Where it is tested

- `crates/nyx_nn/tests/optim_losses_test.rs` - optimiser maths, schedules,
  clipping, losses vs hand-computed references.
- `crates/nyx_nn/tests/train_test.rs` - datasets, loader, deterministic
  shuffling, training convergence on synthetic tasks, checkpoint/resume.
- `crates/nyx_nn/tests/transformer_test.rs` and `generation_test.rs` - model,
  KV cache, sampling controls, save/load.
- `examples/ai/03_neural_networks.nyx` (MSE 279.0 -> 0.0038 on the 1-D fit,
  accuracy 1.0 on the classification split) and `04_transformer_lm.nyx`.
