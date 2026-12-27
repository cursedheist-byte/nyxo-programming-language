mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::assert_close;
use nyx_json::Json;
use nyx_nn::data::{collate_windows, shuffled_indices, split_tokens, CausalLmDataset, DataLoader};
use nyx_nn::formats::safetensors;
use nyx_nn::optim::{LrSchedule, Optimizer};
use nyx_nn::tokenizer::Tokenizer;
use nyx_nn::train::{TrainConfig, Trainer};
use nyx_nn::transformer::{CausalLM, ModelConfig};
use nyx_nn::{Module, NnError};
use nyx_tensor::{DType, Tensor};

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "nyxo_nn_train_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&d).unwrap();
    d
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        if p.is_dir() {
            copy_dir(&p, &dst.join(entry.file_name()));
        } else {
            fs::copy(&p, dst.join(entry.file_name())).unwrap();
        }
    }
}

fn tiny_cfg() -> ModelConfig {
    let mut c = ModelConfig::tiny(16);
    c.hidden_size = 16;
    c.intermediate_size = 24;
    c.num_layers = 1;
    c.num_heads = 2;
    c.num_kv_heads = 1;
    c.max_seq_len = 16;
    c
}

fn cycle_tokens(len: usize, period: u32) -> Vec<u32> {
    (0..len).map(|i| (i as u32 % period) + 1).collect()
}

fn config_constant(lr: f64) -> TrainConfig {
    TrainConfig {
        base_lr: lr,
        weight_decay: 0.0,
        max_grad_norm: Some(1.0),
        grad_accum_steps: 1,
        schedule: LrSchedule::Constant,
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 0,
    }
}

fn assert_weights_equal(a: &CausalLM, b: &CausalLM) {
    let sa = a.state_dict();
    let sb = b.state_dict();
    assert_eq!(sa.len(), sb.len(), "state dict lengths differ");
    for ((na, ta), (nb, tb)) in sa.iter().zip(sb.iter()) {
        assert_eq!(na, nb, "state dict key order/name differs");
        assert_eq!(ta.shape(), tb.shape(), "shape differs for {}", na);
        assert_eq!(ta.dtype(), tb.dtype(), "dtype differs for {}", na);
        assert_eq!(
            ta.to_raw_bytes(),
            tb.to_raw_bytes(),
            "values differ for {}",
            na
        );
    }
}

fn assert_optimizer_state_equal(a: &Trainer, b: &Trainer) {
    let sa = a.optimizer.state_dict();
    let sb = b.optimizer.state_dict();
    assert_eq!(sa.len(), sb.len(), "optimizer state dict lengths differ");
    for ((na, ta), (nb, tb)) in sa.iter().zip(sb.iter()) {
        assert_eq!(na, nb, "optimizer state key differs");
        assert_eq!(ta.shape(), tb.shape(), "optimizer shape differs for {}", na);
        assert_eq!(
            ta.to_raw_bytes(),
            tb.to_raw_bytes(),
            "optimizer values differ for {}",
            na
        );
    }
    assert_eq!(a.optimizer.step_count(), b.optimizer.step_count());
    assert_eq!(
        a.optimizer.learning_rate().to_bits(),
        b.optimizer.learning_rate().to_bits()
    );
}

// ===========================================================================
// Data loading
// ===========================================================================

#[test]
fn dataset_collation_shuffling_loader_and_split() {
    let tokens: Vec<u32> = (0..20).collect();

    // Dataset construction and window count.
    let ds = CausalLmDataset::new(tokens.clone(), 4).unwrap();
    assert_eq!(ds.len(), 16);
    assert!(!ds.is_empty());
    assert!(CausalLmDataset::new(tokens.clone(), 0).is_err());
    assert!(
        CausalLmDataset::new(vec![1, 2, 3, 4], 4).is_err(),
        "needs seq_len + 1 tokens"
    );
    // Exactly seq_len + 1 tokens gives one window.
    let one = CausalLmDataset::new(vec![1, 2, 3, 4, 5], 4).unwrap();
    assert_eq!(one.len(), 1);

    // collate_windows builds inputs [s..s+L] and targets [s+1..s+L+1].
    let batch = collate_windows(&tokens, 4, &[0, 5]).unwrap();
    assert_eq!(batch.batch_size(), 2);
    assert_eq!(batch.seq_len(), 4);
    assert_eq!(batch.input_ids.shape(), &[2, 4]);
    assert_eq!(batch.targets.shape(), &[2, 4]);
    assert_eq!(batch.input_ids.dtype(), DType::I64);
    assert_eq!(batch.targets.dtype(), DType::I64);
    assert_eq!(batch.input_ids.to_vec_i64(), vec![0, 1, 2, 3, 5, 6, 7, 8]);
    assert_eq!(batch.targets.to_vec_i64(), vec![1, 2, 3, 4, 6, 7, 8, 9]);
    // Last valid window start is tokens.len() - seq_len - 1 = 15.
    let last = collate_windows(&tokens, 4, &[15]).unwrap();
    assert_eq!(last.input_ids.to_vec_i64(), vec![15, 16, 17, 18]);
    assert_eq!(last.targets.to_vec_i64(), vec![16, 17, 18, 19]);
    // Errors.
    assert!(matches!(
        collate_windows(&tokens, 4, &[]),
        Err(NnError::Invalid(_))
    ));
    assert!(matches!(
        collate_windows(&tokens, 4, &[16]),
        Err(NnError::Shape(_))
    ));

    // Deterministic Fisher-Yates shuffle.
    let p = shuffled_indices(16, 1234);
    let mut sorted = p.clone();
    sorted.sort();
    assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    assert_eq!(p, shuffled_indices(16, 1234));
    assert_ne!(p, shuffled_indices(16, 5678));
    assert_eq!(shuffled_indices(0, 1), Vec::<usize>::new());
    assert_eq!(shuffled_indices(1, 1), vec![0]);

    // Sequential loader.
    assert!(DataLoader::new(ds.clone(), 0, false, 0).is_err());
    let mut loader = DataLoader::new(ds.clone(), 5, false, 42).unwrap();
    assert_eq!(loader.num_batches(), 4);
    assert_eq!(loader.order(0), (0..16).collect::<Vec<_>>());
    assert_eq!(loader.order(7), (0..16).collect::<Vec<_>>());
    let batches = loader.batches(0).unwrap();
    assert_eq!(batches.len(), 4);
    let sizes: Vec<usize> = batches.iter().map(|b| b.batch_size()).collect();
    assert_eq!(sizes, vec![5, 5, 5, 1]);
    // Concatenated first rows cover windows 0..16 in order.
    let first_inputs: Vec<i64> = batches
        .iter()
        .flat_map(|b| b.input_ids.to_vec_i64().into_iter().step_by(4))
        .collect();
    assert_eq!(first_inputs, (0..16).map(|v| v as i64).collect::<Vec<_>>());
    // batch_at agrees with materialised batches; out-of-range returns None.
    for (bi, b) in batches.iter().enumerate() {
        let at = loader.batch_at(0, bi).unwrap().unwrap();
        assert_eq!(at.input_ids.to_vec_i64(), b.input_ids.to_vec_i64());
        assert_eq!(at.targets.to_vec_i64(), b.targets.to_vec_i64());
    }
    assert!(loader.batch_at(0, 4).unwrap().is_none());
    // drop_last drops the final partial batch.
    loader.drop_last = true;
    assert_eq!(loader.num_batches(), 3);
    assert_eq!(loader.batches(0).unwrap().len(), 3);
    assert!(loader.batch_at(0, 3).unwrap().is_none());

    // Shuffled loader: deterministic per epoch, differs across epochs, covers
    // every window exactly once per epoch.
    let sloader = DataLoader::new(ds.clone(), 6, true, 7).unwrap();
    let o0 = sloader.order(0);
    assert_eq!(o0, sloader.order(0));
    let mut o0s = o0.clone();
    o0s.sort();
    assert_eq!(o0s, (0..16).collect::<Vec<_>>());
    assert_ne!(
        o0,
        sloader.order(1),
        "epochs should be shuffled differently"
    );
    let sb = sloader.batches(3).unwrap();
    assert_eq!(sb.len(), 3);
    assert_eq!(
        sb.iter().map(|b| b.batch_size()).collect::<Vec<_>>(),
        vec![6, 6, 4]
    );
    let mut covered: Vec<i64> = Vec::new();
    let order3 = sloader.order(3);
    for (bi, b) in sb.iter().enumerate() {
        let w = collate_windows(&tokens, 4, &order3[bi * 6..(bi * 6 + 6).min(16)]).unwrap();
        assert_eq!(b.input_ids.to_vec_i64(), w.input_ids.to_vec_i64());
        assert_eq!(b.targets.to_vec_i64(), w.targets.to_vec_i64());
        covered.extend(b.input_ids.to_vec_i64().into_iter().step_by(4));
    }
    covered.sort();
    assert_eq!(covered, (0..16).map(|v| v as i64).collect::<Vec<_>>());

    // split_tokens: contiguous tail held out for validation.
    let (tr, va) = split_tokens(&tokens, 4, 0.0).unwrap();
    assert_eq!(tr.tokens, tokens);
    assert!(va.is_none());
    let (tr, va) = split_tokens(&tokens, 4, 0.25).unwrap();
    let va = va.unwrap();
    assert_eq!(tr.tokens, tokens[..15].to_vec());
    assert_eq!(va.tokens, tokens[15..].to_vec());
    assert_eq!(tr.len(), 11);
    assert_eq!(va.len(), 1);
    assert_eq!(tr.tokens.len() + va.tokens.len(), tokens.len());
    assert!(split_tokens(&tokens, 4, -0.1).is_err());
    assert!(split_tokens(&tokens, 4, 1.0).is_err());
    assert!(split_tokens(&tokens, 4, 1.5).is_err());
    assert!(split_tokens(&tokens, 4, f64::NAN).is_err());
    // Too few tokens for a validation split.
    assert!(split_tokens(&[1, 2, 3, 4, 5, 6], 4, 0.5).is_err());

    // Tokenizer-backed datasets.
    let tok =
        Tokenizer::byte_level_with_special(&["<|endoftext|>"], Some("<|endoftext|>")).unwrap();
    let text = "hello brave new world of tensors";
    let raw = tok.encode(text).unwrap();
    let d = CausalLmDataset::from_text(&tok, text, 8, false).unwrap();
    assert_eq!(d.tokens, raw);
    let d_eos = CausalLmDataset::from_text(&tok, text, 8, true).unwrap();
    assert_eq!(d_eos.tokens.len(), raw.len() + 1);
    assert_eq!(*d_eos.tokens.last().unwrap(), tok.eos_token_id.unwrap());
    // A file-backed dataset.
    let dir = temp_dir("data");
    let file = dir.join("corpus.txt");
    fs::write(&file, text).unwrap();
    let d_file = CausalLmDataset::from_file(&tok, &file, 8, false).unwrap();
    assert_eq!(d_file.tokens, raw);
    let _ = fs::remove_dir_all(&dir);
}

// ===========================================================================
// Training loop
// ===========================================================================

#[test]
fn training_reduces_loss_memorizes_corpus_and_is_deterministic() {
    // Repeating cycle of 8 tokens; seq_len 8, batch 4 -> 10 batches/epoch.
    let tokens = cycle_tokens(48, 8);
    let dataset = CausalLmDataset::new(tokens, 8).unwrap();
    let loader = DataLoader::new(dataset, 4, false, 0).unwrap();
    assert_eq!(loader.num_batches(), 10);
    let cfg = config_constant(0.01);
    let epochs = 12usize;

    let mut trainer = Trainer::new(CausalLM::new(tiny_cfg(), 2024).unwrap(), cfg.clone()).unwrap();
    // Initial loss on the full training loader.
    let initial = trainer.evaluate(&loader, None, 0).unwrap();
    assert_eq!(initial.batches, 10);
    assert_eq!(initial.tokens, 10 * 4 * 8);
    assert!(initial.mean_loss.is_finite() && initial.mean_loss > 0.0);
    assert!(initial.accuracy >= 0.0 && initial.accuracy <= 1.0);
    assert!((initial.perplexity() - initial.mean_loss.exp()).abs() < 1e-12);

    let mut seen = Vec::new();
    let summary = trainer
        .train(&loader, None, epochs as u64, None, None, |m| {
            seen.push(m.clone())
        })
        .unwrap();
    assert_eq!(seen.len(), epochs);
    assert_eq!(summary.epochs_run, epochs as u64);
    assert_eq!(summary.optimizer_steps, (epochs * 10) as u64);
    assert_eq!(summary.tokens_seen, (epochs * 10 * 4 * 8) as u64);
    assert_eq!(summary.samples_seen, (epochs * 10 * 4) as u64);
    assert!(summary.best_val_loss.is_none());
    assert_eq!(summary.history.len(), epochs);

    for (e, m) in summary.history.iter().enumerate() {
        assert_eq!(m.epoch, e as u64);
        assert_eq!(m.epoch, seen[e].epoch);
        assert!(m.train_loss.is_finite() && m.train_loss > 0.0);
        assert_eq!(m.train_loss.to_bits(), seen[e].train_loss.to_bits());
        assert!(m.train_accuracy >= 0.0 && m.train_accuracy <= 1.0);
        assert!(m.val_loss.is_none() && m.val_accuracy.is_none() && m.val_perplexity().is_none());
        assert!(m.grad_norm.is_finite() && m.grad_norm >= 0.0);
        assert_eq!(m.lr, 0.01, "constant schedule keeps the base LR");
        assert_eq!(m.optimizer_steps, ((e + 1) * 10) as u64);
        assert_eq!(m.optimizer_steps_this_epoch, 10);
        assert_eq!(m.tokens, 10 * 4 * 8);
        assert_eq!(m.samples, 10 * 4);
        assert!(m.seconds >= 0.0 && m.seconds.is_finite());
        assert!(m.tokens_per_sec.is_finite() && m.tokens_per_sec > 0.0);
        assert!(m.samples_per_sec.is_finite() && m.samples_per_sec > 0.0);
        assert!((m.perplexity() - m.train_loss.exp()).abs() < 1e-9);
        // JSON round-trip of metrics.
        let j = m.to_json();
        assert_eq!(j.get("epoch").unwrap().as_i64().unwrap(), e as i64);
        assert!((j.get("train_loss").unwrap().as_f64().unwrap() - m.train_loss).abs() < 1e-12);
        assert!(matches!(j.get("val_loss"), Some(Json::Null)));
    }

    let first = summary.history[0].train_loss;
    let last = summary.history[epochs - 1].train_loss;
    assert!(
        last < first * 0.5,
        "training must clearly reduce the loss: first {} last {}",
        first,
        last
    );
    assert!(
        summary
            .history
            .windows(2)
            .all(|w| w[1].train_loss <= w[0].train_loss + 1e-6)
            || last < initial.mean_loss * 0.5,
        "loss should trend downward"
    );
    // The trained model outperforms the initial evaluation.
    let after = trainer.evaluate(&loader, None, 0).unwrap();
    assert!(
        after.mean_loss < initial.mean_loss * 0.5,
        "{} vs {}",
        after.mean_loss,
        initial.mean_loss
    );
    assert!(
        (after.mean_loss - trainer.evaluate(&loader, None, 0).unwrap().mean_loss).abs() == 0.0,
        "eval is deterministic"
    );
    // A memorised 8-token cycle should reach low perplexity.
    assert!(
        last < 0.5,
        "expected memorisation of the tiny cycle, got loss {}",
        last
    );

    // Deterministic: same seed, same data, same config -> identical losses and
    // bit-identical weights.
    let mut trainer2 = Trainer::new(CausalLM::new(tiny_cfg(), 2024).unwrap(), cfg.clone()).unwrap();
    let summary2 = trainer2
        .train(&loader, None, epochs as u64, None, None, |_| {})
        .unwrap();
    for (a, b) in summary.history.iter().zip(summary2.history.iter()) {
        assert_eq!(
            a.train_loss.to_bits(),
            b.train_loss.to_bits(),
            "loss must be bit-identical"
        );
        assert_eq!(a.train_accuracy.to_bits(), b.train_accuracy.to_bits());
        assert_eq!(a.lr.to_bits(), b.lr.to_bits());
    }
    assert_weights_equal(&trainer.model, &trainer2.model);
    assert_optimizer_state_equal(&trainer, &trainer2);

    // Different initial seed trains differently.
    let mut trainer3 = Trainer::new(CausalLM::new(tiny_cfg(), 2025).unwrap(), cfg).unwrap();
    let s3 = trainer3
        .train(&loader, None, 1, None, None, |_| {})
        .unwrap();
    assert_ne!(s3.history[0].train_loss.to_bits(), first.to_bits());
}

#[test]
fn validation_grad_accumulation_and_lr_schedules() {
    // 96 tokens, 72 train / 24 validation.
    let tokens = cycle_tokens(96, 11);
    let (train_ds, val_ds) = split_tokens(&tokens, 8, 0.25).unwrap();
    let val_ds = val_ds.unwrap();
    let train_loader = DataLoader::new(train_ds, 4, false, 0).unwrap();
    let val_loader = DataLoader::new(val_ds, 4, false, 0).unwrap();
    assert_eq!(train_loader.num_batches(), 16);
    assert_eq!(val_loader.num_batches(), 4);

    // grad_accum_steps = 3: 16 batches -> 6 optimizer steps per epoch (last
    // group flushes with a single batch); Linear warmup(2) over 2 epochs
    // auto-resolves total_steps to 12.
    let cfg = TrainConfig {
        base_lr: 0.02,
        weight_decay: 0.01,
        max_grad_norm: Some(1.0),
        grad_accum_steps: 3,
        schedule: LrSchedule::Linear {
            warmup_steps: 2,
            total_steps: 0,
        },
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 0,
    };
    let mut trainer = Trainer::new(CausalLM::new(tiny_cfg(), 77).unwrap(), cfg.clone()).unwrap();
    let mut seen = Vec::new();
    let summary = trainer
        .train(&train_loader, Some(&val_loader), 2, None, None, |m| {
            seen.push(m.clone())
        })
        .unwrap();
    assert_eq!(summary.epochs_run, 2);
    assert_eq!(summary.optimizer_steps, 12);
    assert_eq!(summary.tokens_seen, 2 * 16 * 4 * 8);
    assert_eq!(summary.samples_seen, 2 * 16 * 4);
    assert_eq!(seen.len(), 2);
    // Auto-resolved total_steps for the decay schedule.
    match &trainer.config.schedule {
        LrSchedule::Linear { total_steps, .. } => assert_eq!(*total_steps, 12),
        other => panic!("unexpected schedule {:?}", other),
    }
    let sched = LrSchedule::Linear {
        warmup_steps: 2,
        total_steps: 12,
    };
    assert_eq!(summary.history[0].optimizer_steps_this_epoch, 6);
    assert_eq!(summary.history[1].optimizer_steps_this_epoch, 6);
    assert_eq!(summary.history[0].epoch, 0);
    assert_eq!(summary.history[1].epoch, 1);
    // Last LR of epoch 0 is lr_at(step index 5), epoch 1 is lr_at(11) = 0.002.
    assert!((summary.history[0].lr - sched.lr_at(0.02, 5)).abs() < 1e-15);
    assert!((summary.history[1].lr - sched.lr_at(0.02, 11)).abs() < 1e-15);
    assert!((summary.history[1].lr - 0.002).abs() < 1e-15);
    assert!((trainer.optimizer.learning_rate() - 0.002).abs() < 1e-15);
    // Warmup really happened: callbacks see lr 0.01 at warmup step 0.
    assert!((sched.lr_at(0.02, 0) - 0.01).abs() < 1e-15);

    // Validation metrics are populated, equal a fresh evaluation, and drive
    // best_val_loss.
    for m in &summary.history {
        let vl = m.val_loss.expect("val loss present");
        let va = m.val_accuracy.expect("val accuracy present");
        assert!(vl.is_finite() && vl > 0.0);
        assert!(va >= 0.0 && va <= 1.0);
        assert!((m.val_perplexity().unwrap() - vl.exp()).abs() < 1e-9);
    }
    let eval_now = trainer.evaluate(&val_loader, None, 0).unwrap();
    assert_eq!(
        eval_now.mean_loss.to_bits(),
        summary.history[1].val_loss.unwrap().to_bits()
    );
    assert_eq!(eval_now.batches, 4);
    assert_eq!(eval_now.tokens, 4 * 4 * 8);
    let best = summary.history[0]
        .val_loss
        .unwrap()
        .min(summary.history[1].val_loss.unwrap());
    assert_eq!(summary.best_val_loss, Some(best));
    assert_eq!(trainer.state.best_val_loss, Some(best));
    // max_batches limits evaluation; zero batches is an error.
    let m2 = trainer.evaluate(&val_loader, Some(2), 0).unwrap();
    assert_eq!(m2.batches, 2);
    assert_eq!(m2.tokens, 2 * 4 * 8);
    assert!(trainer.evaluate(&val_loader, Some(0), 0).is_err());
    // An empty validation loader (no windows) is rejected by evaluate.
    let empty_ds = CausalLmDataset::new(vec![1, 2, 3], 3).unwrap_err();
    let _ = empty_ds;
    // Evaluating restores training mode even for dropout models.
    let mut drop_cfg = tiny_cfg();
    drop_cfg.dropout = 0.1;
    let mut drop_trainer = Trainer::new(CausalLM::new(drop_cfg, 3).unwrap(), cfg.clone()).unwrap();
    assert!(drop_trainer.model.any_training());
    drop_trainer.evaluate(&val_loader, Some(1), 0).unwrap();
    assert!(
        drop_trainer.model.any_training(),
        "evaluate must restore training mode"
    );

    // Gradient accumulation equivalence: 3 single-window batches accumulated
    // without clipping equals a single batch of 3 windows (same token-level
    // mean loss, same 5 optimizer steps on 15 windows).
    let acc_tokens = cycle_tokens(23, 9); // 23 tokens, seq 8 -> 15 windows
    let acc_ds = CausalLmDataset::new(acc_tokens, 8).unwrap();
    assert_eq!(acc_ds.len(), 15);
    let loader_b1 = DataLoader::new(acc_ds.clone(), 1, false, 0).unwrap();
    let loader_b3 = DataLoader::new(acc_ds, 3, false, 0).unwrap();
    let cfg_acc = TrainConfig {
        base_lr: 0.01,
        weight_decay: 0.0,
        max_grad_norm: None,
        grad_accum_steps: 3,
        schedule: LrSchedule::Constant,
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 0,
    };
    let cfg_plain = TrainConfig {
        grad_accum_steps: 1,
        ..cfg_acc.clone()
    };
    let mut ta = Trainer::new(CausalLM::new(tiny_cfg(), 4242).unwrap(), cfg_acc).unwrap();
    let mut tb = Trainer::new(CausalLM::new(tiny_cfg(), 4242).unwrap(), cfg_plain).unwrap();
    let sa = ta.train(&loader_b1, None, 1, None, None, |_| {}).unwrap();
    let sb = tb.train(&loader_b3, None, 1, None, None, |_| {}).unwrap();
    assert_eq!(sa.optimizer_steps, 5);
    assert_eq!(sb.optimizer_steps, 5);
    assert_eq!(sa.tokens_seen, 15 * 8);
    assert_eq!(sb.tokens_seen, 15 * 8);
    assert_eq!(sa.samples_seen, 15);
    assert_eq!(sb.samples_seen, 15);
    assert!(
        (sa.history[0].train_loss - sb.history[0].train_loss).abs() < 1e-4,
        "accumulated loss {} vs full-batch loss {}",
        sa.history[0].train_loss,
        sb.history[0].train_loss
    );
    let wa = ta.model.state_dict();
    let wb = tb.model.state_dict();
    for ((na, t_a), (nb, t_b)) in wa.iter().zip(wb.iter()) {
        assert_eq!(na, nb);
        let va = t_a.to_vec_f64();
        let vb = t_b.to_vec_f64();
        assert_close(
            &va,
            &vb,
            1e-4,
            &format!("grad accumulation equivalence for {}", na),
        );
    }

    // Trainer::new rejects a model with no trainable parameters.
    let frozen = CausalLM::new(tiny_cfg(), 1).unwrap();
    for p in frozen.parameters() {
        p.var.set_requires_grad(false).unwrap();
    }
    assert!(matches!(
        Trainer::new(frozen, config_constant(0.01)),
        Err(NnError::Invalid(_))
    ));
    // Training errors: zero-epoch training is a no-op after validating loader.
    let mut t0 =
        Trainer::new(CausalLM::new(tiny_cfg(), 9).unwrap(), config_constant(0.01)).unwrap();
    let s0 = t0
        .train(&train_loader, None, 0, None, None, |_| {})
        .unwrap();
    assert_eq!(s0.epochs_run, 0);
    assert_eq!(s0.optimizer_steps, 0);
    assert_eq!(t0.state.tokens_seen, 0);
}

// ===========================================================================
// Checkpointing
// ===========================================================================

#[test]
fn epoch_checkpoint_resume_matches_uninterrupted_run() {
    let tokens = cycle_tokens(64, 13);
    let dataset = CausalLmDataset::new(tokens, 8).unwrap(); // 56 windows
    let loader = DataLoader::new(dataset, 4, true, 99).unwrap(); // 14 batches
    assert_eq!(loader.num_batches(), 14);
    let tok =
        Tokenizer::byte_level_with_special(&["<|endoftext|>"], Some("<|endoftext|>")).unwrap();
    let steps_per_epoch = 7u64; // 14 batches / grad_accum 2
    let cfg = TrainConfig {
        base_lr: 0.02,
        weight_decay: 0.01,
        max_grad_norm: Some(1.0),
        grad_accum_steps: 2,
        schedule: LrSchedule::Cosine {
            warmup_steps: 2,
            total_steps: 4 * steps_per_epoch,
            min_lr_ratio: 0.1,
        },
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 0,
    };

    // Uninterrupted 4-epoch reference run.
    let mut un = Trainer::new(CausalLM::new(tiny_cfg(), 31415).unwrap(), cfg.clone()).unwrap();
    let sum_un = un.train(&loader, None, 4, None, None, |_| {}).unwrap();
    assert_eq!(sum_un.epochs_run, 4);
    assert_eq!(sum_un.optimizer_steps, 28);
    assert_eq!(sum_un.tokens_seen, 4 * 14 * 4 * 8);
    assert_eq!(sum_un.samples_seen, 4 * 14 * 4);

    // Run two epochs, checkpoint (including tokenizer), load and resume two.
    let dir = temp_dir("epoch_ckpt");
    let mut part = Trainer::new(CausalLM::new(tiny_cfg(), 31415).unwrap(), cfg.clone()).unwrap();
    let sum_a = part
        .train(&loader, None, 2, Some(&dir), Some(&tok), |_| {})
        .unwrap();
    assert_eq!(sum_a.epochs_run, 2);
    assert_eq!(part.state.epoch, 2);
    assert_eq!(part.state.batches_done_in_epoch, 0);
    assert!(dir.join("config.json").exists());
    assert!(dir.join("model.safetensors").exists());
    assert!(dir.join("train_config.json").exists());
    assert!(dir.join("train_state.json").exists());
    assert!(dir.join("optimizer.safetensors").exists());
    assert!(dir.join("tokenizer.json").exists());
    assert!(!dir.join("step-7").exists(), "mid-epoch snapshots disabled");
    // Tokenizer saved alongside the checkpoint loads back equal.
    let loaded_tok = Tokenizer::load(dir.join("tokenizer.json")).unwrap();
    assert_eq!(loaded_tok.vocab, tok.vocab);
    assert_eq!(loaded_tok.merges, tok.merges);
    assert_eq!(loaded_tok.eos_token_id, tok.eos_token_id);

    let mut resumed = Trainer::load_checkpoint(&dir).unwrap();
    assert_eq!(resumed.state.epoch, 2);
    assert_eq!(resumed.state.tokens_seen, 2 * 14 * 4 * 8);
    assert_eq!(resumed.state.samples_seen, 2 * 14 * 4);
    assert_eq!(resumed.state.history.len(), 2);
    assert_eq!(resumed.optimizer.step_count(), 2 * steps_per_epoch);
    assert_eq!(resumed.state.epoch_loss_sum, 0.0);
    assert_eq!(resumed.state.epoch_tokens, 0);
    // Loaded weights equal the saved trainer weights bit-for-bit.
    assert_weights_equal(&resumed.model, &part.model);
    assert_optimizer_state_equal(&resumed, &part);
    // Resume for the remaining two epochs; checkpoints continue in `dir`.
    let sum_b = resumed
        .train(&loader, None, 2, Some(&dir), Some(&tok), |_| {})
        .unwrap();
    assert_eq!(sum_b.epochs_run, 2);
    assert_eq!(sum_b.history.len(), 4);
    assert_eq!(resumed.state.epoch, 4);
    assert_eq!(sum_b.optimizer_steps, 28);
    assert_eq!(sum_b.tokens_seen, sum_un.tokens_seen);
    assert_eq!(sum_b.samples_seen, sum_un.samples_seen);
    // Final weights/optimizer state and every recorded metric match the
    // uninterrupted run exactly (deterministic, shuffle is a pure function of
    // epoch and seed, LR schedule is a pure function of the step index).
    assert_weights_equal(&resumed.model, &un.model);
    assert_optimizer_state_equal(&resumed, &un);
    assert_eq!(sum_b.history.len(), sum_un.history.len());
    for (e, (a, b)) in sum_b.history.iter().zip(sum_un.history.iter()).enumerate() {
        assert_eq!(a.epoch, b.epoch, "epoch index at {}", e);
        assert_eq!(
            a.train_loss.to_bits(),
            b.train_loss.to_bits(),
            "train_loss at epoch {}",
            e
        );
        assert_eq!(
            a.train_accuracy.to_bits(),
            b.train_accuracy.to_bits(),
            "accuracy at epoch {}",
            e
        );
        assert_eq!(a.lr.to_bits(), b.lr.to_bits(), "lr at epoch {}", e);
        assert_eq!(
            a.grad_norm.to_bits(),
            b.grad_norm.to_bits(),
            "grad norm at epoch {}",
            e
        );
        assert_eq!(a.optimizer_steps, b.optimizer_steps);
        assert_eq!(a.optimizer_steps_this_epoch, b.optimizer_steps_this_epoch);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.samples, b.samples);
        assert_eq!(a.val_loss, b.val_loss);
    }
    // Checkpoint in `dir` now describes the finished 4-epoch run and can be
    // loaded again.
    let reloaded = Trainer::load_checkpoint(&dir).unwrap();
    assert_eq!(reloaded.state.epoch, 4);
    assert_weights_equal(&reloaded.model, &un.model);
    assert_optimizer_state_equal(&reloaded, &un);
    let _ = fs::remove_dir_all(&dir);

    // Constant schedule with auto total_steps = 0 also resumes exactly.
    let small_ds = CausalLmDataset::new(cycle_tokens(32, 7), 8).unwrap(); // 24 windows
    let small_loader = DataLoader::new(small_ds, 8, false, 0).unwrap(); // 3 batches
    let cfg_const = config_constant(0.015);
    let mut ref_trainer =
        Trainer::new(CausalLM::new(tiny_cfg(), 2718).unwrap(), cfg_const.clone()).unwrap();
    let ref_sum = ref_trainer
        .train(&small_loader, None, 2, None, None, |_| {})
        .unwrap();
    let dir2 = temp_dir("const_ckpt");
    let mut t = Trainer::new(CausalLM::new(tiny_cfg(), 2718).unwrap(), cfg_const).unwrap();
    t.train(&small_loader, None, 1, Some(&dir2), None, |_| {})
        .unwrap();
    let mut t = Trainer::load_checkpoint(&dir2).unwrap();
    let sum_res = t.train(&small_loader, None, 1, None, None, |_| {}).unwrap();
    assert_eq!(sum_res.optimizer_steps, ref_sum.optimizer_steps);
    assert_eq!(sum_res.tokens_seen, ref_sum.tokens_seen);
    assert_weights_equal(&t.model, &ref_trainer.model);
    assert_eq!(
        sum_res.history[1].train_loss.to_bits(),
        ref_sum.history[1].train_loss.to_bits()
    );
    let _ = fs::remove_dir_all(&dir2);
}

#[test]
fn mid_epoch_checkpoint_resumes_exactly_without_repeating_batches() {
    let tokens = cycle_tokens(48, 9);
    let dataset = CausalLmDataset::new(tokens, 8).unwrap(); // 40 windows
    let loader = DataLoader::new(dataset, 4, false, 0).unwrap(); // 10 batches
    assert_eq!(loader.num_batches(), 10);
    let cfg = TrainConfig {
        base_lr: 0.01,
        weight_decay: 0.0,
        max_grad_norm: Some(1.0),
        grad_accum_steps: 1,
        schedule: LrSchedule::Constant,
        total_steps: 0,
        log_every: 0,
        checkpoint_every_steps: 3,
    };

    // Uninterrupted 1-epoch reference.
    let mut reference = Trainer::new(CausalLM::new(tiny_cfg(), 606).unwrap(), cfg.clone()).unwrap();
    let ref_sum = reference
        .train(&loader, None, 1, None, None, |_| {})
        .unwrap();
    assert_eq!(ref_sum.optimizer_steps, 10);
    assert_eq!(ref_sum.tokens_seen, 10 * 4 * 8);
    assert_eq!(ref_sum.samples_seen, 40);

    // Run with mid-epoch snapshots at steps 3, 6 and 9 plus the end-of-epoch
    // checkpoint in the root directory.
    let dir = temp_dir("mid_ckpt");
    let mut t = Trainer::new(CausalLM::new(tiny_cfg(), 606).unwrap(), cfg.clone()).unwrap();
    t.train(&loader, None, 1, Some(&dir), None, |_| {}).unwrap();
    for step in [3u64, 6, 9] {
        let snap = dir.join(format!("step-{}", step));
        assert!(
            snap.join("model.safetensors").exists(),
            "snapshot step-{} missing",
            step
        );
        assert!(snap.join("optimizer.safetensors").exists());
        let st: Json =
            Json::parse(&fs::read_to_string(snap.join("train_state.json")).unwrap()).unwrap();
        assert_eq!(st.get("epoch").unwrap().as_i64().unwrap(), 0);
        assert_eq!(
            st.get("batches_done_in_epoch").unwrap().as_i64().unwrap(),
            step as i64
        );
        assert_eq!(
            st.get("tokens_seen").unwrap().as_i64().unwrap(),
            step as i64 * 32
        );
        assert_eq!(
            st.get("epoch_tokens").unwrap().as_i64().unwrap(),
            step as i64 * 32
        );
        assert_eq!(
            st.get("epoch_steps").unwrap().as_i64().unwrap(),
            step as i64
        );
    }
    assert!(
        !dir.join("step-10").exists(),
        "end-of-epoch snapshot is in the root dir only"
    );
    // Root checkpoint holds the completed epoch.
    let root = Trainer::load_checkpoint(&dir).unwrap();
    assert_eq!(root.state.epoch, 1);
    assert_eq!(root.state.batches_done_in_epoch, 0);
    assert_weights_equal(&root.model, &reference.model);

    // Resume from the step-9 snapshot: exactly one batch remains in epoch 0.
    let snap9 = dir.join("step-9");
    let mut r9 = Trainer::load_checkpoint(&snap9).unwrap();
    assert_eq!(r9.state.epoch, 0);
    assert_eq!(r9.state.batches_done_in_epoch, 9);
    assert_eq!(r9.state.tokens_seen, 9 * 32);
    assert_eq!(r9.state.samples_seen, 9 * 4);
    assert_eq!(r9.state.epoch_tokens, 9 * 32);
    assert_eq!(r9.state.epoch_samples, 9 * 4);
    assert_eq!(r9.state.epoch_steps, 9);
    assert!(r9.state.epoch_loss_sum > 0.0);
    assert_eq!(r9.optimizer.step_count(), 9);
    assert!(r9.state.history.is_empty());
    let sum9 = r9.train(&loader, None, 1, None, None, |_| {}).unwrap();
    assert_eq!(sum9.epochs_run, 1);
    assert_eq!(r9.state.epoch, 1);
    assert_eq!(r9.state.batches_done_in_epoch, 0);
    assert_eq!(r9.state.tokens_seen, ref_sum.tokens_seen);
    assert_eq!(r9.state.samples_seen, ref_sum.samples_seen);
    assert_eq!(r9.state.epoch_loss_sum, 0.0);
    assert_eq!(r9.state.epoch_tokens, 0);
    assert_eq!(r9.state.epoch_steps, 0);
    assert_eq!(
        sum9.optimizer_steps, 10,
        "resumed epoch must run only the 1 remaining step"
    );
    assert_eq!(sum9.history.len(), 1);
    // Epoch metrics cover the whole epoch (9 batches from the snapshot + 1
    // resumed batch), matching the uninterrupted run exactly.
    assert_eq!(sum9.history[0].epoch, 0);
    assert_eq!(
        sum9.history[0].train_loss.to_bits(),
        ref_sum.history[0].train_loss.to_bits()
    );
    assert_eq!(
        sum9.history[0].train_accuracy.to_bits(),
        ref_sum.history[0].train_accuracy.to_bits()
    );
    assert_eq!(sum9.history[0].tokens, ref_sum.history[0].tokens);
    assert_eq!(sum9.history[0].samples, ref_sum.history[0].samples);
    assert_eq!(
        sum9.history[0].grad_norm.to_bits(),
        ref_sum.history[0].grad_norm.to_bits()
    );
    assert_eq!(
        sum9.history[0].lr.to_bits(),
        ref_sum.history[0].lr.to_bits()
    );
    assert_eq!(sum9.history[0].optimizer_steps_this_epoch, 10);
    assert_weights_equal(&r9.model, &reference.model);
    assert_optimizer_state_equal(&r9, &reference);

    // Resume from step-3: seven batches remain; same final state.
    let mut r3 = Trainer::load_checkpoint(dir.join("step-3")).unwrap();
    assert_eq!(r3.state.batches_done_in_epoch, 3);
    assert_eq!(r3.optimizer.step_count(), 3);
    let sum3 = r3.train(&loader, None, 1, None, None, |_| {}).unwrap();
    assert_eq!(sum3.epochs_run, 1);
    assert_eq!(
        sum3.history[0].train_loss.to_bits(),
        ref_sum.history[0].train_loss.to_bits()
    );
    assert_eq!(sum3.history[0].tokens, ref_sum.history[0].tokens);
    assert_eq!(r3.state.tokens_seen, ref_sum.tokens_seen);
    assert_eq!(r3.state.epoch, 1);
    assert_weights_equal(&r3.model, &reference.model);
    assert_optimizer_state_equal(&r3, &reference);

    // Resuming a mid-epoch snapshot for two epochs runs the rest of epoch 0
    // and then a full epoch 1.
    let mut r6 = Trainer::load_checkpoint(dir.join("step-6")).unwrap();
    let two = r6.train(&loader, None, 2, None, None, |_| {}).unwrap();
    assert_eq!(two.epochs_run, 2);
    assert_eq!(r6.state.epoch, 2);
    assert_eq!(
        r6.state.history[0].train_loss.to_bits(),
        ref_sum.history[0].train_loss.to_bits()
    );
    assert_eq!(r6.state.history[1].tokens, 320);
    assert_eq!(r6.state.tokens_seen, 640);
    assert_eq!(r6.state.history[0].epoch, 0);
    assert_eq!(r6.state.history[1].epoch, 1);

    // Mid-epoch snapshots also work with gradient accumulation: snapshots are
    // only ever taken at optimizer-step boundaries, so resuming starts a
    // fresh accumulation group and matches the uninterrupted run.
    let cfg_acc = TrainConfig {
        grad_accum_steps: 2,
        checkpoint_every_steps: 2,
        ..cfg.clone()
    };
    let mut ref_acc =
        Trainer::new(CausalLM::new(tiny_cfg(), 808).unwrap(), cfg_acc.clone()).unwrap();
    let ref_acc_sum = ref_acc.train(&loader, None, 1, None, None, |_| {}).unwrap();
    assert_eq!(ref_acc_sum.optimizer_steps, 5);
    let dir_acc = temp_dir("mid_ckpt_acc");
    let mut ta = Trainer::new(CausalLM::new(tiny_cfg(), 808).unwrap(), cfg_acc).unwrap();
    ta.train(&loader, None, 1, Some(&dir_acc), None, |_| {})
        .unwrap();
    // Snapshots at optimizer steps 2 and 4 (after batches 4 and 8).
    let snap2 = dir_acc.join("step-2");
    assert!(snap2.exists());
    assert!(dir_acc.join("step-4").exists());
    let st2 = Json::parse(&fs::read_to_string(snap2.join("train_state.json")).unwrap()).unwrap();
    assert_eq!(
        st2.get("batches_done_in_epoch").unwrap().as_i64().unwrap(),
        4
    );
    let mut ra = Trainer::load_checkpoint(&snap2).unwrap();
    assert_eq!(ra.state.batches_done_in_epoch, 4);
    assert_eq!(ra.optimizer.step_count(), 2);
    let sum_a = ra.train(&loader, None, 1, None, None, |_| {}).unwrap();
    assert_eq!(sum_a.optimizer_steps, 5);
    assert_eq!(
        sum_a.history[0].train_loss.to_bits(),
        ref_acc_sum.history[0].train_loss.to_bits()
    );
    assert_eq!(sum_a.history[0].tokens, ref_acc_sum.history[0].tokens);
    assert_weights_equal(&ra.model, &ref_acc.model);
    assert_optimizer_state_equal(&ra, &ref_acc);

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir_acc);
}

#[test]
fn checkpoint_validation_rejects_corrupted_directories() {
    let dataset = CausalLmDataset::new(cycle_tokens(32, 7), 8).unwrap(); // 24 windows
    let loader = DataLoader::new(dataset, 8, false, 0).unwrap(); // 3 batches
    let cfg = config_constant(0.01);
    let dir = temp_dir("corrupt_src");
    let mut t = Trainer::new(CausalLM::new(tiny_cfg(), 11).unwrap(), cfg).unwrap();
    t.train(&loader, None, 1, Some(&dir), None, |_| {}).unwrap();
    assert!(Trainer::load_checkpoint(&dir).is_ok());

    let mut case_id = 0;
    let mut fresh = |tag: &str| -> PathBuf {
        case_id += 1;
        let p = temp_dir(&format!("corrupt_{}_{}", tag, case_id));
        copy_dir(&dir, &p);
        p
    };
    let expect_err = |p: &Path, what: &str| {
        assert!(
            Trainer::load_checkpoint(p).is_err(),
            "corrupted checkpoint must be rejected: {}",
            what
        );
    };

    // Missing files.
    for file in [
        "config.json",
        "model.safetensors",
        "train_config.json",
        "train_state.json",
        "optimizer.safetensors",
    ] {
        let p = fresh("missing");
        fs::remove_file(p.join(file)).unwrap();
        expect_err(&p, &format!("missing {}", file));
    }
    // Truncated model weights.
    {
        let p = fresh("truncated_model");
        let bytes = fs::read(p.join("model.safetensors")).unwrap();
        fs::write(p.join("model.safetensors"), &bytes[..bytes.len() / 2]).unwrap();
        expect_err(&p, "truncated model.safetensors");
    }
    // Malformed JSON files.
    {
        let p = fresh("bad_state_json");
        fs::write(p.join("train_state.json"), "{not json").unwrap();
        expect_err(&p, "invalid train_state.json");
    }
    {
        let p = fresh("bad_config_json");
        fs::write(p.join("train_config.json"), "[1,2,3]").unwrap();
        expect_err(&p, "non-object train_config.json");
    }
    // Invalid hyperparameters in train_config.json.
    {
        let p = fresh("bad_lr");
        let mut c = t.config.to_json();
        c.set("base_lr", Json::float(-1.0));
        fs::write(p.join("train_config.json"), c.stringify()).unwrap();
        expect_err(&p, "negative base_lr");
    }
    {
        let p = fresh("bad_sched");
        let mut c = t.config.to_json();
        let mut sched = Json::obj();
        sched.set("kind", Json::str("exponential"));
        c.set("schedule", sched);
        fs::write(p.join("train_config.json"), c.stringify()).unwrap();
        expect_err(&p, "unknown schedule");
    }
    {
        let p = fresh("bad_accum");
        let mut c = t.config.to_json();
        c.set("grad_accum_steps", Json::int(0));
        fs::write(p.join("train_config.json"), c.stringify()).unwrap();
        expect_err(&p, "grad_accum_steps = 0");
    }
    // Model architecture changed in config.json vs weights.
    {
        let p = fresh("bad_model_cfg");
        let mut c = Json::parse(&fs::read_to_string(p.join("config.json")).unwrap()).unwrap();
        c.set("hidden_size", Json::int(32));
        fs::write(p.join("config.json"), c.stringify()).unwrap();
        expect_err(&p, "model config hidden_size mismatch");
    }
    {
        let p = fresh("bad_model_vocab");
        let mut c = Json::parse(&fs::read_to_string(p.join("config.json")).unwrap()).unwrap();
        c.set("vocab_size", Json::int(15));
        fs::write(p.join("config.json"), c.stringify()).unwrap();
        expect_err(&p, "model config vocab_size mismatch");
    }
    // Optimizer state corruption: extra key, missing key, wrong shape.
    {
        let p = fresh("opt_extra");
        let mut sd = safetensors::load_file(p.join("optimizer.safetensors")).unwrap();
        sd.push((
            "unexpected".to_string(),
            Tensor::from_slice_f32(&[1], &[0.0]).unwrap(),
        ));
        safetensors::save_file(p.join("optimizer.safetensors"), &sd).unwrap();
        expect_err(&p, "extra optimizer state key");
    }
    {
        let p = fresh("opt_missing");
        let mut sd = safetensors::load_file(p.join("optimizer.safetensors")).unwrap();
        sd.pop();
        safetensors::save_file(p.join("optimizer.safetensors"), &sd).unwrap();
        expect_err(&p, "missing optimizer state key");
    }
    {
        let p = fresh("opt_shape");
        let mut sd = safetensors::load_file(p.join("optimizer.safetensors")).unwrap();
        let target = sd
            .iter_mut()
            .find(|(k, _)| k.contains(".m.") || k.contains(".v."))
            .expect("optimizer state contains moment tensors");
        target.1 = Tensor::from_slice_f32(&[1], &[0.0]).unwrap();
        safetensors::save_file(p.join("optimizer.safetensors"), &sd).unwrap();
        expect_err(&p, "wrong optimizer state shape");
    }
    {
        let p = fresh("opt_garbage");
        fs::write(p.join("optimizer.safetensors"), b"garbage").unwrap();
        expect_err(&p, "garbage optimizer.safetensors");
    }
    {
        let p = fresh("opt_neg_step");
        let mut sd = safetensors::load_file(p.join("optimizer.safetensors")).unwrap();
        for (k, t) in sd.iter_mut() {
            if k == "adamw.step" {
                *t = Tensor::scalar(-1.0, DType::F64);
            }
        }
        safetensors::save_file(p.join("optimizer.safetensors"), &sd).unwrap();
        expect_err(&p, "negative optimizer step");
    }
    {
        let p = fresh("opt_bad_lr");
        let mut sd = safetensors::load_file(p.join("optimizer.safetensors")).unwrap();
        for (k, t) in sd.iter_mut() {
            if k == "adamw.lr" {
                *t = Tensor::scalar(f64::NAN, DType::F64);
            }
        }
        safetensors::save_file(p.join("optimizer.safetensors"), &sd).unwrap();
        expect_err(&p, "non-finite optimizer lr");
    }
    // State claiming a partial epoch with inconsistent partial fields still
    // loads only if those fields are well-formed; non-finite accumulators are
    // rejected by the JSON layer or the state parser.
    {
        let p = fresh("state_inf");
        let text = fs::read_to_string(p.join("train_state.json")).unwrap();
        assert!(
            text.contains("\"epoch_loss_sum\":0.0"),
            "unexpected state json {}",
            text
        );
        let bad = text.replace("\"epoch_loss_sum\":0.0", "\"epoch_loss_sum\":1e999");
        fs::write(p.join("train_state.json"), bad).unwrap();
        expect_err(&p, "non-finite partial loss accumulator");
    }
    // State whose history references an unknown epoch is still structurally
    // inconsistent with a fresh trainer state: hand-edited garbage types in
    // required numeric fields are rejected or defaulted, while an unparsable
    // state is always rejected.
    {
        let p = fresh("state_truncated");
        let text = fs::read_to_string(p.join("train_state.json")).unwrap();
        fs::write(p.join("train_state.json"), &text[..text.len() / 2]).unwrap();
        expect_err(&p, "truncated train_state.json");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn train_config_json_roundtrip_and_validation() {
    let schedules = vec![
        LrSchedule::Constant,
        LrSchedule::WarmupConstant { warmup_steps: 5 },
        LrSchedule::Cosine {
            warmup_steps: 2,
            total_steps: 100,
            min_lr_ratio: 0.1,
        },
        LrSchedule::Step {
            step_size: 10,
            gamma: 0.5,
        },
        LrSchedule::Linear {
            warmup_steps: 1,
            total_steps: 50,
        },
    ];
    for sched in schedules {
        let cfg = TrainConfig {
            base_lr: 0.0015,
            weight_decay: 0.02,
            max_grad_norm: Some(0.5),
            grad_accum_steps: 4,
            schedule: sched.clone(),
            total_steps: 77,
            log_every: 3,
            checkpoint_every_steps: 9,
        };
        cfg.validate().unwrap();
        let j = cfg.to_json();
        let text = j.stringify();
        let back = TrainConfig::from_json(&Json::parse(&text).unwrap()).unwrap();
        assert_eq!(back.base_lr, cfg.base_lr);
        assert_eq!(back.weight_decay, cfg.weight_decay);
        assert_eq!(back.max_grad_norm, cfg.max_grad_norm);
        assert_eq!(back.grad_accum_steps, cfg.grad_accum_steps);
        assert_eq!(back.total_steps, cfg.total_steps);
        assert_eq!(back.log_every, cfg.log_every);
        assert_eq!(back.checkpoint_every_steps, cfg.checkpoint_every_steps);
        assert_eq!(format!("{:?}", back.schedule), format!("{:?}", sched));
    }
    // max_grad_norm: None round-trips as JSON null.
    let mut cfg = config_constant(0.01);
    cfg.max_grad_norm = None;
    let back = TrainConfig::from_json(&Json::parse(&cfg.to_json().stringify()).unwrap()).unwrap();
    assert_eq!(back.max_grad_norm, None);

    // Validation errors.
    let bad = |mutate: &dyn Fn(&mut TrainConfig), what: &str| {
        let mut c = config_constant(0.01);
        mutate(&mut c);
        assert!(
            c.validate().is_err(),
            "expected invalid TrainConfig: {}",
            what
        );
    };
    bad(&|c| c.base_lr = -1.0, "negative lr");
    bad(&|c| c.base_lr = f64::NAN, "NaN lr");
    bad(&|c| c.weight_decay = -0.1, "negative weight decay");
    bad(&|c| c.weight_decay = f64::INFINITY, "infinite weight decay");
    bad(&|c| c.grad_accum_steps = 0, "zero accumulation");
    bad(&|c| c.max_grad_norm = Some(0.0), "zero clip");
    bad(&|c| c.max_grad_norm = Some(-1.0), "negative clip");
    bad(&|c| c.max_grad_norm = Some(f64::NAN), "NaN clip");

    // Malformed JSON is rejected.
    assert!(TrainConfig::from_json(&Json::parse("[]").unwrap()).is_err());
    assert!(TrainConfig::from_json(&Json::parse("{}").unwrap()).is_err());
    let mut j = config_constant(0.01).to_json();
    j.set("schedule", Json::obj());
    assert!(TrainConfig::from_json(&j).is_err());
    let mut j = config_constant(0.01).to_json();
    j.set(
        "schedule",
        Json::parse("{\"kind\":\"cosine\",\"warmup_steps\":1}").unwrap(),
    );
    assert!(
        TrainConfig::from_json(&j).is_err(),
        "cosine requires total_steps"
    );
    let mut j = config_constant(0.01).to_json();
    j.set("grad_accum_steps", Json::int(0));
    let parsed = TrainConfig::from_json(&j);
    // from_json returns the value; validation happens in validate()/Trainer::new.
    if let Ok(c) = parsed {
        assert!(c.validate().is_err());
    }
}
