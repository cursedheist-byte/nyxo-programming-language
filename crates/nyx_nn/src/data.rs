//! Datasets, causal-LM windowing, deterministic shuffling and batching.

use std::fs;
use std::path::Path;

use nyx_tensor::{Rng, Tensor};

use crate::tokenizer::Tokenizer;
use crate::{NnError, Result};

/// A batch of next-token prediction examples.
#[derive(Clone, Debug)]
pub struct Batch {
    /// `[B, T]` Int64 token ids.
    pub input_ids: Tensor,
    /// `[B, T]` Int64 targets (input shifted left by one position).
    pub targets: Tensor,
}

impl Batch {
    pub fn batch_size(&self) -> usize {
        self.input_ids.shape()[0]
    }
    pub fn seq_len(&self) -> usize {
        self.input_ids.shape()[1]
    }
}

/// Contiguous token stream split into fixed-length causal-LM windows.
///
/// Window `i` uses `tokens[i .. i+seq_len]` as input and
/// `tokens[i+1 .. i+seq_len+1]` as target.
#[derive(Clone, Debug)]
pub struct CausalLmDataset {
    pub tokens: Vec<u32>,
    pub seq_len: usize,
}

impl CausalLmDataset {
    pub fn new(tokens: Vec<u32>, seq_len: usize) -> Result<CausalLmDataset> {
        if seq_len == 0 {
            return Err(NnError::Invalid("seq_len must be positive".to_string()));
        }
        if tokens.len() < seq_len + 1 {
            return Err(NnError::Invalid(format!(
                "dataset needs at least {} tokens for seq_len {}, got {}",
                seq_len + 1,
                seq_len,
                tokens.len()
            )));
        }
        Ok(CausalLmDataset { tokens, seq_len })
    }

    /// Tokenise `text` and build windows.  If `add_eos` and the tokenizer has
    /// an EOS id, it is appended once at the end of the text.
    pub fn from_text(
        tokenizer: &Tokenizer,
        text: &str,
        seq_len: usize,
        add_eos: bool,
    ) -> Result<CausalLmDataset> {
        let mut ids = tokenizer.encode(text)?;
        if add_eos {
            if let Some(e) = tokenizer.eos_token_id {
                ids.push(e);
            }
        }
        Self::new(ids, seq_len)
    }

    pub fn from_file(
        tokenizer: &Tokenizer,
        path: impl AsRef<Path>,
        seq_len: usize,
        add_eos: bool,
    ) -> Result<CausalLmDataset> {
        let text = fs::read_to_string(path.as_ref())?;
        Self::from_text(tokenizer, &text, seq_len, add_eos)
    }

    pub fn len(&self) -> usize {
        self.tokens.len().saturating_sub(self.seq_len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Build a batch from window start indices.
pub fn collate_windows(tokens: &[u32], seq_len: usize, starts: &[usize]) -> Result<Batch> {
    if starts.is_empty() {
        return Err(NnError::Invalid(
            "cannot collate an empty batch".to_string(),
        ));
    }
    let b = starts.len();
    let mut inputs = Vec::with_capacity(b * seq_len);
    let mut targets = Vec::with_capacity(b * seq_len);
    for &s in starts {
        if s + seq_len >= tokens.len() {
            return Err(NnError::IndexOutOfBoundsErr(format!(
                "window start {} with seq_len {} exceeds token count {}",
                s,
                seq_len,
                tokens.len()
            )));
        }
        inputs.extend(tokens[s..s + seq_len].iter().map(|&v| v as i64));
        targets.extend(tokens[s + 1..s + seq_len + 1].iter().map(|&v| v as i64));
    }
    Ok(Batch {
        input_ids: Tensor::from_slice_i64(&[b, seq_len], &inputs)?,
        targets: Tensor::from_slice_i64(&[b, seq_len], &targets)?,
    })
}

/// Deterministic Fisher-Yates shuffle of `0..n` driven by a SplitMix64 seed.
pub fn shuffled_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(seed);
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    idx
}

/// Epoch-aware batching plan over a [`CausalLmDataset`].
#[derive(Clone, Debug)]
pub struct DataLoader {
    pub dataset: CausalLmDataset,
    pub batch_size: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub drop_last: bool,
}

impl DataLoader {
    pub fn new(
        dataset: CausalLmDataset,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
    ) -> Result<DataLoader> {
        if batch_size == 0 {
            return Err(NnError::Invalid("batch_size must be positive".to_string()));
        }
        Ok(DataLoader {
            dataset,
            batch_size,
            shuffle,
            seed,
            drop_last: false,
        })
    }

    /// Ordered window starts for `epoch` (shuffled deterministically).
    pub fn order(&self, epoch: u64) -> Vec<usize> {
        let n = self.dataset.len();
        if self.shuffle {
            let seed = self
                .seed
                .wrapping_add(epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            shuffled_indices(n, seed)
        } else {
            (0..n).collect()
        }
    }

    /// Number of batches in one epoch.
    pub fn num_batches(&self) -> usize {
        let n = self.dataset.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            (n + self.batch_size - 1) / self.batch_size
        }
    }

    /// Materialise all batches for `epoch`.
    pub fn batches(&self, epoch: u64) -> Result<Vec<Batch>> {
        let order = self.order(epoch);
        let mut out = Vec::with_capacity(self.num_batches());
        for chunk in order.chunks(self.batch_size) {
            if self.drop_last && chunk.len() < self.batch_size {
                break;
            }
            out.push(collate_windows(
                &self.dataset.tokens,
                self.dataset.seq_len,
                chunk,
            )?);
        }
        Ok(out)
    }

    /// One batch by index within `epoch` (without materialising the rest).
    pub fn batch_at(&self, epoch: u64, batch_idx: usize) -> Result<Option<Batch>> {
        let order = self.order(epoch);
        let start = batch_idx * self.batch_size;
        if start >= order.len() {
            return Ok(None);
        }
        let end = (start + self.batch_size).min(order.len());
        let chunk = &order[start..end];
        if self.drop_last && chunk.len() < self.batch_size {
            return Ok(None);
        }
        Ok(Some(collate_windows(
            &self.dataset.tokens,
            self.dataset.seq_len,
            chunk,
        )?))
    }
}

/// Split token ids into train and validation datasets by taking a contiguous
/// tail of the token stream for validation.
pub fn split_tokens(
    tokens: &[u32],
    seq_len: usize,
    val_fraction: f64,
) -> Result<(CausalLmDataset, Option<CausalLmDataset>)> {
    if !(0.0..1.0).contains(&val_fraction) {
        return Err(NnError::Invalid(format!(
            "val_fraction must be in [0, 1), got {}",
            val_fraction
        )));
    }
    let train = CausalLmDataset::new(tokens.to_vec(), seq_len)?;
    if val_fraction == 0.0 {
        return Ok((train, None));
    }
    let val_len = ((tokens.len() as f64) * val_fraction).round() as usize;
    let val_len = val_len.max(seq_len + 1);
    if val_len >= tokens.len() {
        return Err(NnError::Invalid(format!(
            "not enough tokens ({}) for a validation split with seq_len {}",
            tokens.len(),
            seq_len
        )));
    }
    let split = tokens.len() - val_len;
    // The validation windows start at `split`; its window 0 target needs
    // tokens[split..], so start the validation dataset there.
    let tr = CausalLmDataset::new(tokens[..split].to_vec(), seq_len)?;
    let va = CausalLmDataset::new(tokens[split..].to_vec(), seq_len)?;
    Ok((tr, Some(va)))
}

impl NnError {
    #[allow(non_snake_case)]
    fn IndexOutOfBoundsErr(msg: String) -> NnError {
        NnError::Shape(msg)
    }
}
