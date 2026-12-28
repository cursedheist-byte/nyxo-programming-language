//! Training and evaluation loops for causal language models with gradient
//! accumulation, gradient clipping, learning-rate schedules, metrics and
//! resumable checkpoints.
//!
//! Training is deterministic (fixed batch order, fixed arithmetic) for a given
//! seed and configuration.  With dropout enabled, each site's seed and mask
//! counter are stored in `train_state.json` (`dropout_state`) and restored on
//! checkpoint resume, so a resumed run draws the same masks as an uninterrupted
//! run.  Legacy checkpoints without `dropout_state` resume with a fresh mask
//! sequence.

use std::fs;
use std::path::Path;
use std::time::Instant;

use nyx_autograd::{with_no_grad, Var};
use nyx_json::Json;
use nyx_tensor::Tensor;

use crate::data::{Batch, DataLoader};
use crate::formats::safetensors;
use crate::layers::Module;
use crate::losses;
use crate::optim::{clip_grad_norm, AdamW, LrSchedule, Optimizer};
use crate::tokenizer::Tokenizer;
use crate::transformer::CausalLM;
use crate::{NnError, Result};

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub base_lr: f64,
    pub weight_decay: f64,
    /// Global gradient-norm clip; `None` disables clipping.
    pub max_grad_norm: Option<f64>,
    pub grad_accum_steps: usize,
    pub schedule: LrSchedule,
    /// Total optimizer steps for schedule decay; `0` uses a long default based
    /// on the first training call (set in `train` when zero).
    pub total_steps: u64,
    pub log_every: usize,
    /// Save a mid-epoch snapshot to `<checkpoint_dir>/step-<optimizer_step>`
    /// every N optimizer steps (`0` disables).  End-of-epoch checkpoints are
    /// written to `<checkpoint_dir>` itself and are never overwritten by a
    /// mid-epoch snapshot.
    pub checkpoint_every_steps: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            base_lr: 3e-4,
            weight_decay: 0.01,
            max_grad_norm: Some(1.0),
            grad_accum_steps: 1,
            schedule: LrSchedule::Constant,
            total_steps: 0,
            log_every: 10,
            checkpoint_every_steps: 0,
        }
    }
}

fn schedule_to_json(s: &LrSchedule) -> Json {
    let mut o = Json::obj();
    match *s {
        LrSchedule::Constant => {
            o.set("kind", Json::str("constant"));
        }
        LrSchedule::WarmupConstant { warmup_steps } => {
            o.set("kind", Json::str("warmup_constant"));
            o.set("warmup_steps", Json::int(warmup_steps as i64));
        }
        LrSchedule::Cosine {
            warmup_steps,
            total_steps,
            min_lr_ratio,
        } => {
            o.set("kind", Json::str("cosine"));
            o.set("warmup_steps", Json::int(warmup_steps as i64));
            o.set("total_steps", Json::int(total_steps as i64));
            o.set("min_lr_ratio", Json::float(min_lr_ratio));
        }
        LrSchedule::Step { step_size, gamma } => {
            o.set("kind", Json::str("step"));
            o.set("step_size", Json::int(step_size as i64));
            o.set("gamma", Json::float(gamma));
        }
        LrSchedule::Linear {
            warmup_steps,
            total_steps,
        } => {
            o.set("kind", Json::str("linear"));
            o.set("warmup_steps", Json::int(warmup_steps as i64));
            o.set("total_steps", Json::int(total_steps as i64));
        }
    }
    o
}

fn schedule_from_json(j: &Json) -> Result<LrSchedule> {
    let kind = j
        .get("kind")
        .and_then(|v| v.as_str())
        .ok_or_else(|| NnError::Format("train config schedule missing 'kind'".to_string()))?;
    let u = |k: &str| -> Result<u64> {
        j.get(k)
            .and_then(|v| v.as_i64())
            .filter(|v| *v >= 0)
            .map(|v| v as u64)
            .ok_or_else(|| NnError::Format(format!("schedule '{}' missing '{}'", kind, k)))
    };
    let f = |k: &str, d: f64| -> f64 { j.get(k).and_then(|v| v.as_f64()).unwrap_or(d) };
    Ok(match kind {
        "constant" => LrSchedule::Constant,
        "warmup_constant" => LrSchedule::WarmupConstant {
            warmup_steps: u("warmup_steps")?,
        },
        "cosine" => LrSchedule::Cosine {
            warmup_steps: u("warmup_steps")?,
            total_steps: u("total_steps")?,
            min_lr_ratio: f("min_lr_ratio", 0.1),
        },
        "step" => LrSchedule::Step {
            step_size: u("step_size")?,
            gamma: f("gamma", 0.1),
        },
        "linear" => LrSchedule::Linear {
            warmup_steps: u("warmup_steps")?,
            total_steps: u("total_steps")?,
        },
        other => {
            return Err(NnError::Format(format!(
                "unknown learning-rate schedule '{}'",
                other
            )))
        }
    })
}

impl TrainConfig {
    pub fn validate(&self) -> Result<()> {
        if !(self.base_lr >= 0.0 && self.base_lr.is_finite()) {
            return Err(NnError::Invalid(format!(
                "invalid base_lr {}",
                self.base_lr
            )));
        }
        if !(self.weight_decay >= 0.0 && self.weight_decay.is_finite()) {
            return Err(NnError::Invalid(format!(
                "invalid weight_decay {}",
                self.weight_decay
            )));
        }
        if self.grad_accum_steps == 0 {
            return Err(NnError::Invalid(
                "grad_accum_steps must be positive".to_string(),
            ));
        }
        if let Some(m) = self.max_grad_norm {
            if !(m > 0.0 && m.is_finite()) {
                return Err(NnError::Invalid(format!("invalid max_grad_norm {}", m)));
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("base_lr", Json::float(self.base_lr));
        o.set("weight_decay", Json::float(self.weight_decay));
        o.set(
            "max_grad_norm",
            match self.max_grad_norm {
                Some(m) => Json::float(m),
                None => Json::Null,
            },
        );
        o.set("grad_accum_steps", Json::int(self.grad_accum_steps as i64));
        o.set("schedule", schedule_to_json(&self.schedule));
        o.set("total_steps", Json::int(self.total_steps as i64));
        o.set("log_every", Json::int(self.log_every as i64));
        o.set(
            "checkpoint_every_steps",
            Json::int(self.checkpoint_every_steps as i64),
        );
        o
    }

    pub fn from_json(j: &Json) -> Result<TrainConfig> {
        let req_f = |k: &str| -> Result<f64> {
            j.get(k)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| NnError::Format(format!("train config missing '{}'", k)))
        };
        let req_u = |k: &str| -> Result<u64> {
            j.get(k)
                .and_then(|v| v.as_i64())
                .filter(|v| *v >= 0)
                .map(|v| v as u64)
                .ok_or_else(|| NnError::Format(format!("train config missing '{}'", k)))
        };
        let schedule = match j.get("schedule") {
            Some(s) => schedule_from_json(s)?,
            None => LrSchedule::Constant,
        };
        let max_grad_norm = match j.get("max_grad_norm") {
            Some(Json::Null) | None => None,
            Some(v) => Some(v.as_f64().ok_or_else(|| {
                NnError::Format("max_grad_norm must be a number or null".to_string())
            })?),
        };
        let cfg = TrainConfig {
            base_lr: req_f("base_lr")?,
            weight_decay: req_f("weight_decay")?,
            max_grad_norm,
            grad_accum_steps: req_u("grad_accum_steps")? as usize,
            schedule,
            total_steps: j
                .get("total_steps")
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                .max(0) as u64,
            log_every: j
                .get("log_every")
                .and_then(|v| v.as_i64())
                .unwrap_or(10)
                .max(0) as usize,
            checkpoint_every_steps: j
                .get("checkpoint_every_steps")
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                .max(0) as u64,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
pub struct BatchMetrics {
    pub loss: f64,
    pub accuracy: f64,
    pub grad_norm: f64,
    pub lr: f64,
}

#[derive(Clone, Debug)]
pub struct EpochMetrics {
    pub epoch: u64,
    pub train_loss: f64,
    pub train_accuracy: f64,
    pub val_loss: Option<f64>,
    pub val_accuracy: Option<f64>,
    pub grad_norm: f64,
    pub lr: f64,
    pub optimizer_steps: u64,
    pub tokens: u64,
    pub samples: u64,
    pub optimizer_steps_this_epoch: u64,
    pub seconds: f64,
    pub tokens_per_sec: f64,
    pub samples_per_sec: f64,
}

impl EpochMetrics {
    pub fn perplexity(&self) -> f64 {
        losses::perplexity(self.train_loss)
    }
    pub fn val_perplexity(&self) -> Option<f64> {
        self.val_loss.map(losses::perplexity)
    }
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("epoch", Json::int(self.epoch as i64));
        o.set("train_loss", Json::float(self.train_loss));
        o.set("train_accuracy", Json::float(self.train_accuracy));
        o.set(
            "val_loss",
            self.val_loss.map(Json::float).unwrap_or(Json::Null),
        );
        o.set(
            "val_accuracy",
            self.val_accuracy.map(Json::float).unwrap_or(Json::Null),
        );
        o.set("grad_norm", Json::float(self.grad_norm));
        o.set("lr", Json::float(self.lr));
        o.set("optimizer_steps", Json::int(self.optimizer_steps as i64));
        o.set("tokens", Json::int(self.tokens as i64));
        o.set("samples", Json::int(self.samples as i64));
        o.set(
            "optimizer_steps_this_epoch",
            Json::int(self.optimizer_steps_this_epoch as i64),
        );
        o.set("seconds", Json::float(self.seconds));
        o.set("tokens_per_sec", Json::float(self.tokens_per_sec));
        o.set("samples_per_sec", Json::float(self.samples_per_sec));
        o
    }
}

#[derive(Clone, Debug)]
pub struct EvalMetrics {
    pub mean_loss: f64,
    pub accuracy: f64,
    pub tokens: u64,
    pub batches: usize,
}

impl EvalMetrics {
    pub fn perplexity(&self) -> f64 {
        losses::perplexity(self.mean_loss)
    }
}

/// Checkpointed stochastic state of one dropout site: the module seed and the
/// number of masks already drawn.  Both are persisted because model loading
/// reconstructs modules without the original construction seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DropoutMaskState {
    pub seed: u64,
    pub counter: u64,
}

#[derive(Clone, Debug, Default)]
pub struct TrainState {
    /// Next epoch to run (epochs fully completed).
    pub epoch: u64,
    /// Batches already consumed in the current epoch (for mid-epoch resume).
    pub batches_done_in_epoch: usize,
    pub tokens_seen: u64,
    pub samples_seen: u64,
    pub best_val_loss: Option<f64>,
    pub history: Vec<EpochMetrics>,
    /// Partial-epoch accumulators saved by mid-epoch checkpoints so a resumed
    /// epoch reports the same aggregate metrics as an uninterrupted run.
    pub epoch_loss_sum: f64,
    pub epoch_acc_sum: f64,
    pub epoch_tokens: u64,
    pub epoch_samples: u64,
    pub epoch_steps: u64,
    /// Stochastic dropout seeds and mask counters captured at checkpoint time.
    /// Empty in legacy checkpoints written before dropout persistence existed.
    pub dropout_state: Vec<DropoutMaskState>,
}

impl TrainState {
    fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("epoch", Json::int(self.epoch as i64));
        o.set(
            "batches_done_in_epoch",
            Json::int(self.batches_done_in_epoch as i64),
        );
        o.set("tokens_seen", Json::int(self.tokens_seen as i64));
        o.set("samples_seen", Json::int(self.samples_seen as i64));
        o.set(
            "best_val_loss",
            self.best_val_loss.map(Json::float).unwrap_or(Json::Null),
        );
        o.set(
            "history",
            Json::Array(self.history.iter().map(|h| h.to_json()).collect()),
        );
        o.set("epoch_loss_sum", Json::float(self.epoch_loss_sum));
        o.set("epoch_acc_sum", Json::float(self.epoch_acc_sum));
        o.set("epoch_tokens", Json::int(self.epoch_tokens as i64));
        o.set("epoch_samples", Json::int(self.epoch_samples as i64));
        o.set("epoch_steps", Json::int(self.epoch_steps as i64));
        o.set(
            "dropout_state",
            Json::Array(
                self.dropout_state
                    .iter()
                    .map(|s| {
                        let mut item = Json::obj();
                        // Seeds span the full u64 range; decimal strings keep
                        // every bit through JSON's signed integer model.
                        item.set("seed", Json::str(s.seed.to_string()));
                        item.set("counter", Json::str(s.counter.to_string()));
                        item
                    })
                    .collect(),
            ),
        );
        o
    }

    fn from_json(j: &Json) -> Result<TrainState> {
        let u = |k: &str| -> u64 { j.get(k).and_then(|v| v.as_i64()).unwrap_or(0).max(0) as u64 };
        let best_val_loss = match j.get("best_val_loss") {
            Some(Json::Null) | None => None,
            Some(v) => v.as_f64(),
        };
        let mut history = Vec::new();
        if let Some(Json::Array(items)) = j.get("history") {
            for h in items {
                let f = |k: &str| h.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let opt_f = |k: &str| match h.get(k) {
                    Some(Json::Null) | None => None,
                    Some(v) => v.as_f64(),
                };
                let iu = |k: &str| -> u64 {
                    h.get(k).and_then(|v| v.as_i64()).unwrap_or(0).max(0) as u64
                };
                history.push(EpochMetrics {
                    epoch: iu("epoch"),
                    train_loss: f("train_loss"),
                    train_accuracy: f("train_accuracy"),
                    val_loss: opt_f("val_loss"),
                    val_accuracy: opt_f("val_accuracy"),
                    grad_norm: f("grad_norm"),
                    lr: f("lr"),
                    optimizer_steps: iu("optimizer_steps"),
                    tokens: iu("tokens"),
                    samples: iu("samples"),
                    optimizer_steps_this_epoch: iu("optimizer_steps_this_epoch"),
                    seconds: f("seconds"),
                    tokens_per_sec: f("tokens_per_sec"),
                    samples_per_sec: f("samples_per_sec"),
                });
            }
        }
        let partial_tokens = u("epoch_tokens");
        let partial_samples = u("epoch_samples");
        let partial_steps = u("epoch_steps");
        let partial_loss = j
            .get("epoch_loss_sum")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let partial_acc = j
            .get("epoch_acc_sum")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if !partial_loss.is_finite() || !partial_acc.is_finite() {
            return Err(NnError::Format(
                "train state partial-epoch accumulators must be finite".to_string(),
            ));
        }
        let mut dropout_state = Vec::new();
        if let Some(Json::Array(items)) = j.get("dropout_state") {
            let parse_u64 = |item: &Json, key: &str, idx: usize| -> Result<u64> {
                let bad = || {
                    NnError::Format(format!(
                        "train state dropout_state[{}].{} must be an unsigned 64-bit integer",
                        idx, key
                    ))
                };
                match item.get(key) {
                    Some(Json::Str(s)) => s.parse::<u64>().map_err(|_| bad()),
                    Some(Json::Int(v)) if *v >= 0 => Ok(*v as u64),
                    _ => Err(bad()),
                }
            };
            for (i, item) in items.iter().enumerate() {
                if !matches!(item, Json::Object(_)) {
                    return Err(NnError::Format(format!(
                        "train state dropout_state[{}] must be an object",
                        i
                    )));
                }
                dropout_state.push(DropoutMaskState {
                    seed: parse_u64(item, "seed", i)?,
                    counter: parse_u64(item, "counter", i)?,
                });
            }
        }
        Ok(TrainState {
            epoch: u("epoch"),
            batches_done_in_epoch: u("batches_done_in_epoch") as usize,
            tokens_seen: u("tokens_seen"),
            samples_seen: u("samples_seen"),
            best_val_loss,
            history,
            epoch_loss_sum: partial_loss,
            epoch_acc_sum: partial_acc,
            epoch_tokens: partial_tokens,
            epoch_samples: partial_samples,
            epoch_steps: partial_steps,
            dropout_state,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct TrainSummary {
    pub epochs_run: u64,
    pub optimizer_steps: u64,
    pub tokens_seen: u64,
    pub samples_seen: u64,
    pub best_val_loss: Option<f64>,
    pub history: Vec<EpochMetrics>,
}

/// Owns a causal LM, its optimizer and resumable training state.
pub struct Trainer {
    pub model: CausalLM,
    pub optimizer: AdamW,
    pub config: TrainConfig,
    pub state: TrainState,
}

impl Trainer {
    pub fn new(model: CausalLM, config: TrainConfig) -> Result<Trainer> {
        config.validate()?;
        // Training is float32 compute + float32 master weights.  Half/bfloat16
        // parameters are supported for inference/storage only; mixed-precision
        // training is not implemented and therefore explicitly rejected rather
        // than silently claimed.
        if model.config.dtype != nyx_tensor::DType::F32 {
            return Err(NnError::Invalid(format!(
                "Trainer supports F32 models only; got {} (mixed-precision training is not implemented or verified)",
                model.config.dtype.name()
            )));
        }
        let params = crate::optim::trainable(&model.parameters());
        if params.is_empty() {
            return Err(NnError::Invalid(
                "model has no trainable parameters (all frozen)".to_string(),
            ));
        }
        let optimizer = AdamW::with_options(
            params,
            config.base_lr,
            0.9,
            0.999,
            1e-8,
            config.weight_decay,
            true,
            "adamw",
        )?;
        Ok(Trainer {
            model,
            optimizer,
            config,
            state: TrainState::default(),
        })
    }

    /// Forward a batch and return `(loss [scalar], accuracy)`.
    fn batch_loss(&self, batch: &Batch) -> Result<(Var, f64)> {
        let logits = self.model.forward_tokens(&batch.input_ids)?; // [B,T,V]
        let b = batch.input_ids.shape()[0];
        let t = batch.input_ids.shape()[1];
        let v = logits.shape()[2];
        if v != self.model.config.vocab_size {
            return Err(NnError::Shape(format!(
                "model produced {} classes but vocab_size is {}",
                v, self.model.config.vocab_size
            )));
        }
        let flat_logits = logits.reshape(&[b * t, v])?;
        let flat_targets = batch.targets.contiguous().reshape(&[b * t])?;
        let loss = losses::cross_entropy_loss(&flat_logits, &flat_targets, None, "mean")?;
        let acc = losses::accuracy(&flat_logits.data(), &flat_targets)?;
        Ok((loss, acc))
    }

    /// Forward only, under no-grad, returning `(mean loss, accuracy)`.
    fn eval_accuracy_loss(&mut self, batch: &Batch) -> Result<(f64, f64, usize)> {
        let (loss, acc) = with_no_grad(|| -> Result<(f64, f64)> {
            let (l, a) = self.batch_loss(batch)?;
            Ok((l.item_f64()?, a))
        })?;
        Ok((loss, acc, batch.input_ids.numel()))
    }

    /// Evaluate on `loader` (up to `max_batches` if given).  Switches the model
    /// to eval mode for the duration and restores training mode afterwards.
    pub fn evaluate(
        &mut self,
        loader: &DataLoader,
        max_batches: Option<usize>,
        epoch: u64,
    ) -> Result<EvalMetrics> {
        self.model.set_training_all(false);
        let res = (|| -> Result<EvalMetrics> {
            let n = loader.num_batches();
            let limit = max_batches.map_or(n, |m| m.min(n));
            if limit == 0 {
                return Err(NnError::Invalid(
                    "evaluation loader produced zero batches".to_string(),
                ));
            }
            let mut loss_sum = 0.0f64;
            let mut acc_sum = 0.0f64;
            let mut tokens = 0u64;
            for bi in 0..limit {
                let Some(batch) = loader.batch_at(epoch, bi)? else {
                    break;
                };
                let (loss, acc, ntok) = self.eval_accuracy_loss(&batch)?;
                loss_sum += loss * ntok as f64;
                acc_sum += acc * ntok as f64;
                tokens += ntok as u64;
            }
            if tokens == 0 {
                return Err(NnError::Invalid(
                    "evaluation consumed zero tokens".to_string(),
                ));
            }
            Ok(EvalMetrics {
                mean_loss: loss_sum / tokens as f64,
                accuracy: acc_sum / tokens as f64,
                tokens,
                batches: limit,
            })
        })();
        self.model.set_training_all(true);
        res
    }

    fn save_checkpoint_inner(&self, dir: &Path, tokenizer: Option<&Tokenizer>) -> Result<()> {
        fs::create_dir_all(dir)?;
        self.model.save(dir)?;
        fs::write(
            dir.join("train_config.json"),
            self.config.to_json().stringify(),
        )?;
        // Capture the live stochastic dropout seeds and mask counters together
        // with the durable trainer state so dropout resume is exact.
        let mut state = self.state.clone();
        state.dropout_state = self
            .model
            .dropout_state()
            .into_iter()
            .map(|(seed, counter)| DropoutMaskState { seed, counter })
            .collect();
        fs::write(dir.join("train_state.json"), state.to_json().stringify())?;
        safetensors::save_file(
            dir.join("optimizer.safetensors"),
            &self.optimizer.state_dict(),
        )?;
        if let Some(tok) = tokenizer {
            tok.save(dir.join("tokenizer.json"))?;
        }
        Ok(())
    }

    /// Save a complete resumable checkpoint (model weights, optimizer moments
    /// and step, trainer config and state, optional tokenizer).
    pub fn save_checkpoint(
        &self,
        dir: impl AsRef<Path>,
        tokenizer: Option<&Tokenizer>,
    ) -> Result<()> {
        self.save_checkpoint_inner(dir.as_ref(), tokenizer)
    }

    /// Restore a trainer saved by [`Trainer::save_checkpoint`].  Model config,
    /// tensor shapes/dtypes, optimizer state keys and parameter counts are all
    /// validated; any mismatch is an error.
    pub fn load_checkpoint(dir: impl AsRef<Path>) -> Result<Trainer> {
        let dir = dir.as_ref();
        let model = CausalLM::load(dir)?;
        let cfg_text = fs::read_to_string(dir.join("train_config.json"))?;
        let config = TrainConfig::from_json(&Json::parse(&cfg_text)?)?;
        let state_text = fs::read_to_string(dir.join("train_state.json"))?;
        let state = TrainState::from_json(&Json::parse(&state_text)?)?;
        let opt_tensors = safetensors::load_file(dir.join("optimizer.safetensors"))?;
        let mut trainer = Trainer::new(model, config)?;
        trainer.optimizer.load_state_dict(&opt_tensors)?;
        if !state.dropout_state.is_empty() {
            let pairs: Vec<(u64, u64)> = state
                .dropout_state
                .iter()
                .map(|s| (s.seed, s.counter))
                .collect();
            trainer.model.restore_dropout_state(&pairs)?;
        }
        trainer.state = state;
        Ok(trainer)
    }

    /// Train for `epochs` additional epochs starting from the current state.
    ///
    /// * `train_loader` supplies deterministic batches (shuffling is a pure
    ///   function of epoch and seed).
    /// * `val_loader`, when present, is evaluated at the end of every epoch.
    /// * `checkpoint_dir`, when present, receives a checkpoint after every
    ///   epoch and additionally every `checkpoint_every_steps` optimizer steps.
    /// * `on_epoch` is invoked with metrics after each epoch (progress hook).
    pub fn train<F>(
        &mut self,
        train_loader: &DataLoader,
        val_loader: Option<&DataLoader>,
        epochs: u64,
        checkpoint_dir: Option<&Path>,
        tokenizer: Option<&Tokenizer>,
        mut on_epoch: F,
    ) -> Result<TrainSummary>
    where
        F: FnMut(&EpochMetrics),
    {
        self.config.validate()?;
        let n_batches = train_loader.num_batches();
        if n_batches == 0 {
            return Err(NnError::Invalid(
                "training loader produced zero batches".to_string(),
            ));
        }
        let accum = self.config.grad_accum_steps;
        let steps_per_epoch = (n_batches + accum - 1) / accum;
        // Resolve total_steps for schedules that decay (0 => plan for the
        // requested epochs from the current optimizer step).
        if self.config.total_steps == 0 {
            match &mut self.config.schedule {
                LrSchedule::Cosine { total_steps, .. } | LrSchedule::Linear { total_steps, .. }
                    if *total_steps == 0 =>
                {
                    *total_steps = self.optimizer.step_count() + epochs * steps_per_epoch as u64;
                }
                _ => {}
            }
        }
        let end_epoch = self.state.epoch + epochs;
        let mut ran = 0u64;
        self.model.set_training_all(true);
        while self.state.epoch < end_epoch {
            let epoch = self.state.epoch;
            let epoch_start = Instant::now();
            let start_batch = self.state.batches_done_in_epoch.min(n_batches);
            let params = self.optimizer.params.clone();
            let mut accum_count = 0usize;
            // Number of micro-batches in the current accumulation group.  The
            // final group of an epoch may be shorter than
            // `grad_accum_steps`; scaling by the actual group length keeps
            // its gradient an unbiased mean instead of shrinking it.
            let mut group_len = accum;
            // Resume partial-epoch aggregates from the saved state so a
            // mid-epoch checkpoint produces the same epoch metrics as an
            // uninterrupted run.
            let mut loss_sum = self.state.epoch_loss_sum;
            let mut acc_sum = self.state.epoch_acc_sum;
            let mut tokens_epoch = self.state.epoch_tokens;
            let mut samples_epoch = self.state.epoch_samples;
            let mut steps_epoch = self.state.epoch_steps;
            let mut last_grad_norm = 0.0f64;
            let mut last_lr = self.optimizer.learning_rate();
            for bi in start_batch..n_batches {
                let Some(batch) = train_loader.batch_at(epoch, bi)? else {
                    break;
                };
                if accum_count == 0 {
                    self.optimizer.zero_grad();
                    group_len = accum.min(n_batches - bi).max(1);
                }
                let scale = 1.0 / group_len as f64;
                let (loss_var, acc) = self.batch_loss(&batch)?;
                let loss_val = loss_var.item_f64()?;
                if !loss_val.is_finite() {
                    return Err(NnError::Invalid(format!(
                        "non-finite training loss {} at epoch {} batch {}",
                        loss_val, epoch, bi
                    )));
                }
                let scaled = loss_var.mul_scalar(scale)?;
                scaled.backward()?;
                let ntok = batch.input_ids.numel();
                loss_sum += loss_val * ntok as f64;
                acc_sum += acc * ntok as f64;
                tokens_epoch += ntok as u64;
                samples_epoch += batch.batch_size() as u64;
                accum_count += 1;
                // Keep the persisted-able state in sync after every batch so
                // mid-epoch checkpoints capture all progress in the epoch.
                self.state.batches_done_in_epoch = bi + 1;
                self.state.tokens_seen += ntok as u64;
                self.state.samples_seen += batch.batch_size() as u64;
                self.state.epoch_loss_sum = loss_sum;
                self.state.epoch_acc_sum = acc_sum;
                self.state.epoch_tokens = tokens_epoch;
                self.state.epoch_samples = samples_epoch;
                let is_last = bi + 1 == n_batches;
                if accum_count == group_len || is_last {
                    let lr = self
                        .config
                        .schedule
                        .lr_at(self.config.base_lr, self.optimizer.step_count());
                    self.optimizer.set_learning_rate(lr);
                    let gnorm = match self.config.max_grad_norm {
                        Some(max_n) => {
                            let n = clip_grad_norm(&params, max_n)?;
                            if !n.is_finite() {
                                return Err(NnError::Invalid(format!(
                                    "non-finite gradient norm {} at epoch {} batch {}",
                                    n, epoch, bi
                                )));
                            }
                            n
                        }
                        None => 0.0,
                    };
                    self.optimizer.step();
                    steps_epoch += 1;
                    self.state.epoch_steps = steps_epoch;
                    last_grad_norm = gnorm;
                    last_lr = lr;
                    accum_count = 0;
                    let step_now = self.optimizer.step_count();
                    if let (Some(dir), true) = (
                        checkpoint_dir,
                        self.config.checkpoint_every_steps > 0
                            && step_now % self.config.checkpoint_every_steps == 0,
                    ) {
                        // Mid-epoch snapshots live in `step-<N>` subdirectories
                        // so that later snapshots and the end-of-epoch
                        // checkpoint in `dir` never destroy a resumable
                        // mid-epoch state.  Snapshots are only taken at
                        // optimizer-step boundaries (accum_count == 0), so
                        // resuming always starts a fresh accumulation group.
                        let snap = dir.join(format!("step-{}", step_now));
                        self.save_checkpoint_inner(&snap, tokenizer)?;
                    }
                }
                if self.config.log_every > 0 && (bi + 1) % self.config.log_every == 0 {
                    eprintln!(
                        "[train] epoch {} batch {}/{} loss {:.6} acc {:.4}",
                        epoch,
                        bi + 1,
                        n_batches,
                        loss_val,
                        acc
                    );
                }
            }
            if accum_count != 0 {
                return Err(NnError::Invalid(
                    "internal: unfinished gradient accumulation after epoch".to_string(),
                ));
            }
            let (val_loss, val_acc) = match val_loader {
                Some(vl) => {
                    let m = self.evaluate(vl, None, 0)?;
                    (Some(m.mean_loss), Some(m.accuracy))
                }
                None => (None, None),
            };
            if let Some(vl) = val_loss {
                self.state.best_val_loss = Some(match self.state.best_val_loss {
                    Some(b) if b <= vl => b,
                    _ => vl,
                });
            }
            let secs = epoch_start.elapsed().as_secs_f64();
            let mean_loss = if tokens_epoch > 0 {
                loss_sum / tokens_epoch as f64
            } else {
                0.0
            };
            let mean_acc = if tokens_epoch > 0 {
                acc_sum / tokens_epoch as f64
            } else {
                0.0
            };
            let metrics = EpochMetrics {
                epoch,
                train_loss: mean_loss,
                train_accuracy: mean_acc,
                val_loss,
                val_accuracy: val_acc,
                grad_norm: last_grad_norm,
                lr: last_lr,
                optimizer_steps: self.optimizer.step_count(),
                tokens: tokens_epoch,
                samples: samples_epoch,
                optimizer_steps_this_epoch: steps_epoch,
                seconds: secs,
                tokens_per_sec: if secs > 0.0 {
                    tokens_epoch as f64 / secs
                } else {
                    0.0
                },
                samples_per_sec: if secs > 0.0 {
                    samples_epoch as f64 / secs
                } else {
                    0.0
                },
            };
            self.state.history.push(metrics.clone());
            self.state.epoch = epoch + 1;
            self.state.batches_done_in_epoch = 0;
            self.state.epoch_loss_sum = 0.0;
            self.state.epoch_acc_sum = 0.0;
            self.state.epoch_tokens = 0;
            self.state.epoch_samples = 0;
            self.state.epoch_steps = 0;
            if let Some(dir) = checkpoint_dir {
                self.save_checkpoint_inner(dir, tokenizer)?;
            }
            on_epoch(&metrics);
            ran += 1;
        }
        Ok(TrainSummary {
            epochs_run: ran,
            optimizer_steps: self.optimizer.step_count(),
            tokens_seen: self.state.tokens_seen,
            samples_seen: self.state.samples_seen,
            best_val_loss: self.state.best_val_loss,
            history: self.state.history.clone(),
        })
    }
}

/// Helper: mean of a tensor's elements as f64, panicking never (returns error
/// on empty/non-float).
pub fn tensor_mean(t: &Tensor) -> Result<f64> {
    if t.numel() == 0 {
        return Err(NnError::Invalid("mean of empty tensor".to_string()));
    }
    Ok(t.contiguous().to_vec_f64().iter().sum::<f64>() / t.numel() as f64)
}
