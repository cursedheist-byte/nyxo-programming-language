//! Text embedding interfaces and a deterministic dependency-free embedder.
//!
//! [`HashingEmbedder`] implements the signed hashing trick (feature hashing)
//! over word unigrams and bigrams.  It is not a semantic neural embedding
//! model, but it is deterministic across runs and platforms, requires no
//! model files, and gives useful lexical retrieval for RAG tests and
//! benchmarks.  Any real embedding model can be plugged in by implementing
//! [`Embedder`].

use crate::{AgentError, Result};

pub trait Embedder: Send + Sync {
    fn name(&self) -> &str;
    fn dim(&self) -> usize;
    fn embed(&self, text: &str) -> Vec<f32>;
    fn embed_batch(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// SplitMix64 finalizer for avalanche.
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Extract alphanumeric word tokens, optionally lowercased.
pub fn tokenize_words(text: &str, lowercase: bool) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if lowercase {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            } else {
                cur.push(ch);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

#[derive(Clone, Debug)]
pub struct HashingEmbedder {
    dim: usize,
    lowercase: bool,
    max_ngram: usize,
    bigram_weight: f32,
}

impl HashingEmbedder {
    pub fn new(dim: usize) -> Result<HashingEmbedder> {
        if dim == 0 || dim > 1 << 20 {
            return Err(AgentError::Invalid(format!(
                "embedding dimension must be in 1..=1048576, got {}",
                dim
            )));
        }
        Ok(HashingEmbedder {
            dim,
            lowercase: true,
            max_ngram: 2,
            bigram_weight: 0.5,
        })
    }

    pub fn with_lowercase(mut self, lowercase: bool) -> HashingEmbedder {
        self.lowercase = lowercase;
        self
    }

    pub fn with_max_ngram(mut self, max_ngram: usize) -> Result<HashingEmbedder> {
        if max_ngram == 0 || max_ngram > 3 {
            return Err(AgentError::Invalid(format!(
                "max_ngram must be in 1..=3, got {}",
                max_ngram
            )));
        }
        self.max_ngram = max_ngram;
        Ok(self)
    }

    pub fn with_bigram_weight(mut self, w: f32) -> Result<HashingEmbedder> {
        if !w.is_finite() {
            return Err(AgentError::Invalid(
                "bigram_weight must be finite".to_string(),
            ));
        }
        self.bigram_weight = w;
        Ok(self)
    }

    fn add_feature(acc: &mut [f64], feature: &str, weight: f64) {
        let h = mix64(fnv1a_64(feature.as_bytes()));
        let idx = (h % acc.len() as u64) as usize;
        let sign = if (h >> 63) & 1 == 1 { -1.0 } else { 1.0 };
        acc[idx] += sign * weight;
    }
}

impl Embedder for HashingEmbedder {
    fn name(&self) -> &str {
        "hashing"
    }
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let words = tokenize_words(text, self.lowercase);
        let mut acc = vec![0.0f64; self.dim];
        for w in &words {
            Self::add_feature(&mut acc, w, 1.0);
        }
        if self.max_ngram >= 2 {
            for pair in words.windows(2) {
                let mut feat = String::with_capacity(pair[0].len() + pair[1].len() + 1);
                feat.push_str(&pair[0]);
                feat.push(' ');
                feat.push_str(&pair[1]);
                Self::add_feature(&mut acc, &feat, self.bigram_weight as f64);
            }
        }
        if self.max_ngram >= 3 {
            let w = (self.bigram_weight as f64) * 0.5;
            for tri in words.windows(3) {
                let feat = format!("{} {} {}", tri[0], tri[1], tri[2]);
                Self::add_feature(&mut acc, &feat, w);
            }
        }
        let norm = acc.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            for x in acc.iter_mut() {
                *x /= norm;
            }
        }
        acc.into_iter().map(|x| x as f32).collect()
    }
}
