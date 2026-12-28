//! Byte-level BPE tokenizer.
//!
//! The vocabulary starts from the 256 byte symbols of the standard GPT-2
//! byte-to-unicode table, adds special tokens, and learns BPE merges over a
//! deterministic whitespace-aware pre-tokenisation.  `save`/`load` use the
//! Hugging Face `tokenizer.json` BPE layout (`model.vocab`, `model.merges`,
//! `added_tokens`, `pre_tokenizer: ByteLevel`) restricted to that documented
//! subset; files using other model types or normalizers are rejected with an
//! explicit error rather than silently mis-tokenised.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use nyx_json::Json;

use crate::{NnError, Result};

/// Standard GPT-2 byte-to-unicode table: index is a byte value 0..=255.
pub fn bytes_to_unicode_table() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1..=0xAC {
        bs.push(b);
    }
    for b in 0xAE..=0xFF {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (i, &b) in bs.iter().enumerate() {
        table[b as usize] = char::from_u32(cs[i]).unwrap();
    }
    table
}

fn cached_unicode_table() -> &'static [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    TABLE.get_or_init(bytes_to_unicode_table)
}

/// Inverse of the GPT-2 byte-to-unicode map, computed in O(1) without a
/// HashMap.  Byte codes 0..=32, 127..=160 and 173 are mapped to U+0100..U+0143
/// in that order; the remaining bytes map to the same code point.
#[inline]
pub fn unicode_to_byte(c: char) -> Option<u8> {
    let v = c as u32;
    match v {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => Some(v as u8),
        0x100..=0x143 => {
            let n = (v - 0x100) as u8;
            if n < 33 {
                Some(n)
            } else if n < 67 {
                Some(127 + (n - 33))
            } else {
                Some(173)
            }
        }
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct SpecialToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Tokenizer {
    /// id -> token string (for byte-level BPE these are unicode-mapped strings)
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: Vec<(String, String)>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub added_tokens: Vec<SpecialToken>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
    pub model_type: String,
}

impl Tokenizer {
    fn table() -> [char; 256] {
        *cached_unicode_table()
    }

    fn table_ref() -> &'static [char; 256] {
        cached_unicode_table()
    }

    /// Base byte token id for every byte value 0..=255, or `None` when the
    /// vocabulary does not contain all 256 single-character byte tokens.
    fn byte_token_ids(&self) -> Option<[u32; 256]> {
        let table = Self::table_ref();
        let mut ids = [0u32; 256];
        let mut buf = [0u8; 4];
        for b in 0..256 {
            let s: &str = table[b].encode_utf8(&mut buf);
            match self.token_to_id.get(s) {
                Some(&id) => ids[b] = id,
                None => return None,
            }
        }
        Some(ids)
    }

    /// Byte-level tokenizer with the 256 base byte symbols and no merges.
    pub fn byte_level() -> Tokenizer {
        let mut t = Tokenizer {
            model_type: "BPE".to_string(),
            ..Default::default()
        };
        let table = Self::table();
        for &c in table.iter() {
            let s = c.to_string();
            let id = t.vocab.len() as u32;
            t.token_to_id.insert(s.clone(), id);
            t.vocab.push(s);
        }
        t
    }

    /// Byte-level tokenizer plus special tokens (e.g. `["<|endoftext|>"]`).
    pub fn byte_level_with_special(specials: &[&str], eos: Option<&str>) -> Result<Tokenizer> {
        let mut t = Self::byte_level();
        t.add_special_tokens(specials)?;
        if let Some(e) = eos {
            t.eos_token_id = Some(t.token_id(e).ok_or_else(|| {
                NnError::Tokenizer(format!("eos token '{}' is not in the vocabulary", e))
            })?);
        }
        Ok(t)
    }

    /// Add special tokens as new ids at the end of the vocabulary.
    pub fn add_special_tokens(&mut self, specials: &[&str]) -> Result<()> {
        for &s in specials {
            if s.is_empty() {
                return Err(NnError::Tokenizer(
                    "special token cannot be empty".to_string(),
                ));
            }
            if let Some(&existing) = self.token_to_id.get(s) {
                if !self.added_tokens.iter().any(|a| a.id == existing) {
                    self.added_tokens.push(SpecialToken {
                        id: existing,
                        content: s.to_string(),
                        special: true,
                    });
                    self.added_tokens.sort_by_key(|a| a.id);
                }
                continue;
            }
            let id = self.vocab.len() as u32;
            self.token_to_id.insert(s.to_string(), id);
            self.vocab.push(s.to_string());
            self.added_tokens.push(SpecialToken {
                id,
                content: s.to_string(),
                special: true,
            });
        }
        Ok(())
    }

    /// Build from an explicit vocabulary and merges (e.g. loaded from a file).
    pub fn from_vocab_merges(
        vocab: Vec<String>,
        merges: Vec<(String, String)>,
    ) -> Result<Tokenizer> {
        if vocab.len() < 256 {
            return Err(NnError::Tokenizer(format!(
                "byte-level BPE vocabulary must contain at least the 256 byte tokens, got {}",
                vocab.len()
            )));
        }
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            if token_to_id.insert(tok.clone(), i as u32).is_some() {
                return Err(NnError::Tokenizer(format!(
                    "duplicate token '{}' in vocabulary",
                    tok
                )));
            }
        }
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (i, (a, b)) in merges.iter().enumerate() {
            if !token_to_id.contains_key(a) || !token_to_id.contains_key(b) {
                return Err(NnError::Tokenizer(format!(
                    "merge #{} references unknown token ('{}', '{}')",
                    i, a, b
                )));
            }
            let combined = format!("{}{}", a, b);
            if !token_to_id.contains_key(&combined) {
                return Err(NnError::Tokenizer(format!(
                    "merge #{} result '{}' is missing from the vocabulary",
                    i, combined
                )));
            }
            if merge_ranks.insert((a.clone(), b.clone()), i).is_some() {
                return Err(NnError::Tokenizer(format!(
                    "duplicate merge ('{}', '{}')",
                    a, b
                )));
            }
        }
        let mut t = Tokenizer {
            vocab,
            token_to_id,
            merges,
            merge_ranks,
            added_tokens: Vec::new(),
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
            unk_token_id: None,
            model_type: "BPE".to_string(),
        };
        // Any token outside the 256 base byte symbols that is not produced by a
        // merge is treated as an added/special token when reading back.
        let table = Self::table();
        let base: std::collections::HashSet<String> = table.iter().map(|c| c.to_string()).collect();
        let mut produced: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (a, b) in &t.merges {
            produced.insert(format!("{}{}", a, b));
        }
        for (i, tok) in t.vocab.iter().enumerate() {
            if !base.contains(tok) && !produced.contains(tok) {
                t.added_tokens.push(SpecialToken {
                    id: i as u32,
                    content: tok.clone(),
                    special: true,
                });
            }
        }
        Ok(t)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(|s| s.as_str())
    }

    fn is_special_id(&self, id: u32) -> bool {
        self.added_tokens.iter().any(|a| a.id == id)
    }

    /// Pre-tokenise into chunks: each word (with an optional single leading
    /// space), digit run, punctuation run, contraction, or whitespace run.
    pub fn pretokenize(text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut pieces = Vec::new();
        let mut i = 0usize;
        let is_letter = |c: char| c.is_alphabetic();
        let is_digit = |c: char| c.is_numeric();
        let is_punct = |c: char| !c.is_alphanumeric() && !c.is_whitespace() && c != '\'';
        while i < n {
            // Contractions: 's 't 're 've 'm 'll 'd (lowercase, GPT-2 style).
            if chars[i] == '\'' && i + 1 < n {
                let rest: String = chars[i + 1..(i + 4).min(n)]
                    .iter()
                    .collect::<String>()
                    .to_lowercase();
                let mut matched = 0usize;
                for suf in ["re", "ve", "ll", "s", "t", "m", "d"] {
                    if rest.starts_with(suf) {
                        matched = suf.len();
                        break;
                    }
                }
                if matched > 0 {
                    let end = i + 1 + matched;
                    pieces.push(chars[i..end].iter().collect());
                    i = end;
                    continue;
                }
            }
            let mut j = i;
            let mut has_space = false;
            if chars[j] == ' ' {
                has_space = true;
                j += 1;
            }
            if j < n && !chars[j].is_whitespace() {
                let start = i;
                if is_letter(chars[j]) {
                    j += 1;
                    while j < n && is_letter(chars[j]) {
                        j += 1;
                    }
                } else if is_digit(chars[j]) {
                    j += 1;
                    while j < n && is_digit(chars[j]) {
                        j += 1;
                    }
                } else {
                    // punctuation run (or lone apostrophe not matching a contraction)
                    j += 1;
                    while j < n && is_punct(chars[j]) {
                        j += 1;
                    }
                }
                let _ = has_space;
                pieces.push(chars[start..j].iter().collect());
                i = j;
            } else {
                // whitespace run (including a space not followed by a word char)
                let start = i;
                while i < n && chars[i].is_whitespace() {
                    i += 1;
                }
                pieces.push(chars[start..i].iter().collect());
            }
        }
        pieces
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        let table = Self::table_ref();
        let mut syms: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| table[b as usize].to_string())
            .collect();
        // Apply BPE merges greedily by lowest rank.
        loop {
            if syms.len() < 2 {
                break;
            }
            let mut best: Option<(usize, usize)> = None;
            for i in 0..syms.len() - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(syms[i].clone(), syms[i + 1].clone()))
                {
                    if best.map_or(true, |(_, br)| rank < br) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((pos, _)) = best else {
                break;
            };
            let merged = format!("{}{}", syms[pos], syms[pos + 1]);
            syms.splice(pos..pos + 2, std::iter::once(merged));
        }
        for s in syms {
            match self.token_to_id.get(&s) {
                Some(&id) => out.push(id),
                None => {
                    // Fall back to byte tokens for each unicode char.
                    let mut buf = [0u8; 4];
                    for c in s.chars() {
                        if let Some(b) = unicode_to_byte(c) {
                            let byte_tok: &str = table[b as usize].encode_utf8(&mut buf);
                            let id = *self.token_to_id.get(byte_tok).ok_or_else(|| {
                                NnError::Tokenizer(format!(
                                    "base byte token for 0x{:02x} missing from vocabulary",
                                    b
                                ))
                            })?;
                            out.push(id);
                        } else {
                            return Err(NnError::Tokenizer(format!("cannot encode token '{}'", s)));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        // With no BPE merges every byte is its own base token, so
        // pre-tokenisation is an identity on the concatenated token stream.
        // Skipping it avoids per-piece `String` allocation and char decoding.
        if self.merges.is_empty() {
            if let Some(byte_ids) = self.byte_token_ids() {
                out.reserve(text.len());
                for &b in text.as_bytes() {
                    out.push(byte_ids[b as usize]);
                }
                return Ok(());
            }
        }
        for piece in Self::pretokenize(text) {
            self.encode_piece(&piece, out)?;
        }
        Ok(())
    }

    /// Encode text, recognising added/special tokens by exact match anywhere in
    /// the string.  Added tokens are never split by BPE.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if self.added_tokens.is_empty() {
            let mut out = Vec::new();
            self.encode_plain(text, &mut out)?;
            return Ok(out);
        }
        let mut specials: Vec<&SpecialToken> = self.added_tokens.iter().collect();
        specials.sort_by(|a, b| b.content.len().cmp(&a.content.len()));
        let mut out = Vec::new();
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        while pos < text.len() {
            let mut next: Option<(usize, &SpecialToken)> = None;
            for sp in &specials {
                if let Some(rel) = text[pos..].find(&sp.content) {
                    let at = pos + rel;
                    let is_better = match next {
                        None => true,
                        Some((best_at, best_sp)) => {
                            at < best_at
                                || (at == best_at && sp.content.len() > best_sp.content.len())
                        }
                    };
                    if is_better {
                        next = Some((at, sp));
                    }
                }
            }
            match next {
                Some((at, sp)) => {
                    if at > pos {
                        debug_assert!(text.is_char_boundary(at) && text.is_char_boundary(pos));
                        self.encode_plain(&text[pos..at], &mut out)?;
                    }
                    out.push(sp.id);
                    pos = at + sp.content.len();
                }
                None => {
                    self.encode_plain(&text[pos..], &mut out)?;
                    pos = text.len();
                }
            }
        }
        let _ = bytes;
        Ok(out)
    }

    /// Encode with optional BOS prepended and EOS appended.
    pub fn encode_with_special(
        &self,
        text: &str,
        add_bos: bool,
        add_eos: bool,
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_bos {
            let b = self
                .bos_token_id
                .ok_or_else(|| NnError::Tokenizer("tokenizer has no BOS token".to_string()))?;
            ids.push(b);
        }
        ids.extend(self.encode(text)?);
        if add_eos {
            let e = self
                .eos_token_id
                .ok_or_else(|| NnError::Tokenizer("tokenizer has no EOS token".to_string()))?;
            ids.push(e);
        }
        Ok(ids)
    }

    /// Decode token ids back to text.  Invalid UTF-8 sequences (e.g. a partial
    /// multi-byte token at the end of a truncated generation) are replaced with
    /// U+FFFD, matching standard byte-level decoders.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        fn flush(pending: &mut Vec<u8>, out: &mut String) {
            if !pending.is_empty() {
                match std::str::from_utf8(pending) {
                    Ok(s) => out.push_str(s),
                    Err(_) => out.push_str(&String::from_utf8_lossy(pending)),
                }
                pending.clear();
            }
        }
        let has_added = !self.added_tokens.is_empty();
        let mut out = String::with_capacity(ids.len());
        let mut pending: Vec<u8> = Vec::with_capacity(ids.len());
        for &id in ids {
            let tok = self
                .id_to_token(id)
                .ok_or_else(|| NnError::Tokenizer(format!("token id {} is out of range", id)))?;
            if has_added && self.is_special_id(id) {
                flush(&mut pending, &mut out);
                out.push_str(tok);
                continue;
            }
            let start = pending.len();
            let mut all_mapped = true;
            if tok.is_ascii() {
                for &b in tok.as_bytes() {
                    match unicode_to_byte(b as char) {
                        Some(v) => pending.push(v),
                        None => {
                            all_mapped = false;
                            break;
                        }
                    }
                }
            } else {
                for c in tok.chars() {
                    match unicode_to_byte(c) {
                        Some(v) => pending.push(v),
                        None => {
                            all_mapped = false;
                            break;
                        }
                    }
                }
            }
            if !all_mapped {
                // A token that is not fully byte-covered (e.g. a literal
                // special token) is emitted verbatim; discard partial bytes.
                pending.truncate(start);
                flush(&mut pending, &mut out);
                out.push_str(tok);
            }
        }
        flush(&mut pending, &mut out);
        Ok(out)
    }

    /// Train a byte-level BPE tokenizer from texts.
    ///
    /// `vocab_size` is the final vocabulary size including the 256 byte tokens
    /// and `specials`.  Training is deterministic: ties in pair frequency are
    /// broken by the lexicographically smallest pair.
    pub fn train_bpe(texts: &[String], vocab_size: usize, specials: &[&str]) -> Result<Tokenizer> {
        let mut t = Tokenizer::byte_level();
        t.add_special_tokens(specials)?;
        let base = t.vocab.len();
        if vocab_size < base {
            return Err(NnError::Tokenizer(format!(
                "vocab_size {} is smaller than the {} base + special tokens",
                vocab_size, base
            )));
        }
        let max_merges = vocab_size - base;

        // Count pre-tokenised pieces.
        let mut word_counts: HashMap<Vec<u32>, usize> = HashMap::new();
        for text in texts {
            for piece in Self::pretokenize(text) {
                let ids: Vec<u32> = piece
                    .as_bytes()
                    .iter()
                    .map(|&b| b as u32) // base ids are byte-value order 0..=255
                    .collect();
                if !ids.is_empty() {
                    *word_counts.entry(ids).or_insert(0) += 1;
                }
            }
        }
        // Note: base byte symbol for byte b has id b because the table is
        // inserted in byte order 0..=255 by `byte_level()`.
        let mut words: Vec<(Vec<u32>, usize)> = word_counts.into_iter().collect();
        // Deterministic ordering independent of HashMap iteration order.
        words.sort_by(|a, b| a.0.cmp(&b.0));

        for _ in 0..max_merges {
            // Count adjacent pairs across all words weighted by word frequency.
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (ids, freq) in &words {
                for w in ids.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *freq;
                }
            }
            // Pick the most frequent pair (>= 2), ties broken deterministically.
            let mut best_pair: Option<(u32, u32)> = None;
            let mut best_count = 0usize;
            let mut candidates: Vec<((u32, u32), usize)> = pair_counts.into_iter().collect();
            candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (pair, count) in candidates {
                if count < 2 {
                    break;
                }
                let a_str = t.vocab[pair.0 as usize].clone();
                let b_str = t.vocab[pair.1 as usize].clone();
                let merged = format!("{}{}", a_str, b_str);
                if t.token_to_id.contains_key(&merged) || merged.chars().any(|c| c == '\0') {
                    continue;
                }
                best_pair = Some(pair);
                best_count = count;
                break;
            }
            let Some((pa, pb)) = best_pair else {
                break;
            };
            let _ = best_count;
            let a_str = t.vocab[pa as usize].clone();
            let b_str = t.vocab[pb as usize].clone();
            let merged_str = format!("{}{}", a_str, b_str);
            let new_id = t.vocab.len() as u32;
            t.vocab.push(merged_str.clone());
            t.token_to_id.insert(merged_str, new_id);
            t.merges.push((a_str, b_str));
            // Apply the new merge to every word (all occurrences, left to right).
            for (ids, _freq) in words.iter_mut() {
                let mut i = 0;
                while i + 1 < ids.len() {
                    if ids[i] == pa && ids[i + 1] == pb {
                        ids[i] = new_id;
                        ids.remove(i + 1);
                    } else {
                        i += 1;
                    }
                }
            }
        }
        // Rebuild ranks from merges.
        t.merge_ranks.clear();
        for (i, pair) in t.merges.iter().enumerate() {
            t.merge_ranks.insert(pair.clone(), i);
        }
        Ok(t)
    }

    /// Serialize to the Hugging Face `tokenizer.json` BPE subset.
    pub fn to_json(&self) -> Json {
        let mut vocab = Json::obj();
        for (i, tok) in self.vocab.iter().enumerate() {
            vocab.set(tok.clone(), Json::int(i as i64));
        }
        let merges: Vec<Json> = self
            .merges
            .iter()
            .map(|(a, b)| Json::str(format!("{} {}", a, b)))
            .collect();
        let mut model = Json::obj();
        model.set("type", Json::str("BPE"));
        model.set("vocab", vocab);
        model.set("merges", Json::Array(merges));
        model.set("unk_token", Json::Null);

        let mut added = Vec::new();
        for sp in &self.added_tokens {
            let mut o = Json::obj();
            o.set("id", Json::int(sp.id as i64));
            o.set("content", Json::str(sp.content.clone()));
            o.set("special", Json::Bool(sp.special));
            o.set("single_word", Json::Bool(false));
            o.set("lstrip", Json::Bool(false));
            o.set("rstrip", Json::Bool(false));
            o.set("normalized", Json::Bool(false));
            added.push(o);
        }

        let mut pre = Json::obj();
        pre.set("type", Json::str("ByteLevel"));
        pre.set("add_prefix_space", Json::Bool(false));
        pre.set("trim_offsets", Json::Bool(true));

        let mut root = Json::obj();
        root.set("version", Json::str("1.0"));
        root.set("truncation", Json::Null);
        root.set("padding", Json::Null);
        root.set("added_tokens", Json::Array(added));
        root.set("normalizer", Json::Null);
        root.set("pre_tokenizer", pre);
        root.set("post_processor", Json::Null);
        root.set("decoder", {
            let mut d = Json::obj();
            d.set("type", Json::str("ByteLevel"));
            d.set("add_prefix_space", Json::Bool(false));
            d.set("trim_offsets", Json::Bool(true));
            d
        });
        root.set("model", model);
        if let Some(e) = self.eos_token_id {
            root.set("nyxo_eos_token_id", Json::int(e as i64));
        }
        if let Some(b) = self.bos_token_id {
            root.set("nyxo_bos_token_id", Json::int(b as i64));
        }
        if let Some(p) = self.pad_token_id {
            root.set("nyxo_pad_token_id", Json::int(p as i64));
        }
        root
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        fs::write(path.as_ref(), self.to_json().stringify())?;
        Ok(())
    }

    /// Load a tokenizer saved by `save` (HF `tokenizer.json` BPE subset).
    pub fn load(path: impl AsRef<Path>) -> Result<Tokenizer> {
        let text = fs::read_to_string(path.as_ref())?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Tokenizer> {
        let root = Json::parse(text)?;
        let version = root
            .get("version")
            .and_then(|v| v.as_str())
            .ok_or_else(|| NnError::Format("tokenizer.json missing 'version'".to_string()))?;
        if !version.starts_with("1.") {
            return Err(NnError::Format(format!(
                "unsupported tokenizer.json version '{}'",
                version
            )));
        }
        for key in ["normalizer", "post_processor"] {
            if let Some(v) = root.get(key) {
                if !v.is_null() {
                    return Err(NnError::Format(format!(
                        "tokenizer.json '{}' is not supported by the NYXO BPE subset reader (only null is accepted)",
                        key
                    )));
                }
            }
        }
        if let Some(pre) = root.get("pre_tokenizer") {
            if !pre.is_null() {
                let ty = pre.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if ty != "ByteLevel" {
                    return Err(NnError::Format(format!(
                        "unsupported pre_tokenizer type '{}' (only ByteLevel is supported)",
                        ty
                    )));
                }
            }
        }
        let model = root
            .get("model")
            .ok_or_else(|| NnError::Format("tokenizer.json missing 'model'".to_string()))?;
        let ty = model.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ty != "BPE" {
            return Err(NnError::Format(format!(
                "unsupported tokenizer model type '{}' (only BPE is implemented)",
                ty
            )));
        }
        if let Some(v) = model.get("byte_fallback") {
            if v.as_bool() == Some(true) {
                return Err(NnError::Format(
                    "BPE byte_fallback=true is not supported by the NYXO tokenizer".to_string(),
                ));
            }
        }
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                NnError::Format("tokenizer.json model.vocab must be an object".to_string())
            })?;
        let mut pairs: Vec<(u32, String)> = Vec::with_capacity(vocab_obj.len());
        for (tok, id) in vocab_obj {
            let id = id
                .as_i64()
                .ok_or_else(|| NnError::Format(format!("non-integer id for token '{}'", tok)))?;
            if id < 0 || id > u32::MAX as i64 {
                return Err(NnError::Format(format!("token id {} out of range", id)));
            }
            pairs.push((id as u32, tok.clone()));
        }
        pairs.sort_by_key(|p| p.0);
        for (i, (id, _)) in pairs.iter().enumerate() {
            if *id as usize != i {
                return Err(NnError::Format(format!(
                    "vocabulary ids must be contiguous 0..N; missing id {}",
                    i
                )));
            }
        }
        let vocab: Vec<String> = pairs.into_iter().map(|(_, tok)| tok).collect();
        let mut merges = Vec::new();
        if let Some(arr) = model.get("merges").and_then(|v| v.as_array()) {
            for m in arr {
                let s = m.as_str().ok_or_else(|| {
                    NnError::Format("every BPE merge must be a string".to_string())
                })?;
                let (a, b) = s.split_once(' ').ok_or_else(|| {
                    NnError::Format(format!("malformed merge '{}' (expected 'a b')", s))
                })?;
                if b.contains(' ') {
                    return Err(NnError::Format(format!(
                        "merge '{}' has more than two parts",
                        s
                    )));
                }
                merges.push((a.to_string(), b.to_string()));
            }
        }
        let mut t = Tokenizer::from_vocab_merges(vocab, merges)?;
        t.added_tokens.clear();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for a in added {
                let id = a
                    .get("id")
                    .and_then(|v| v.as_i64())
                    .ok_or_else(|| NnError::Format("added token missing integer id".to_string()))?;
                let content = a
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| NnError::Format("added token missing content".to_string()))?;
                if id < 0 || id as usize >= t.vocab.len() {
                    return Err(NnError::Format(format!(
                        "added token '{}' id {} is out of range",
                        content, id
                    )));
                }
                if t.vocab[id as usize] != content {
                    return Err(NnError::Format(format!(
                        "added token id {} is '{}' in vocab but '{}' in added_tokens",
                        id, t.vocab[id as usize], content
                    )));
                }
                let special = a.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
                t.added_tokens.push(SpecialToken {
                    id: id as u32,
                    content: content.to_string(),
                    special,
                });
            }
        }
        t.eos_token_id = root
            .get("nyxo_eos_token_id")
            .and_then(|v| v.as_i64())
            .map(|v| v as u32)
            .or_else(|| {
                t.added_tokens
                    .iter()
                    .find(|a| a.content.contains("eos") || a.content.contains("endoftext"))
                    .map(|a| a.id)
            });
        t.bos_token_id = root
            .get("nyxo_bos_token_id")
            .and_then(|v| v.as_i64())
            .map(|v| v as u32)
            .or_else(|| {
                t.added_tokens
                    .iter()
                    .find(|a| a.content.contains("bos") || a.content.contains("startoftext"))
                    .map(|a| a.id)
            });
        t.pad_token_id = root
            .get("nyxo_pad_token_id")
            .and_then(|v| v.as_i64())
            .map(|v| v as u32)
            .or_else(|| {
                t.added_tokens
                    .iter()
                    .find(|a| a.content.contains("pad"))
                    .map(|a| a.id)
            });
        t.unk_token_id = t
            .added_tokens
            .iter()
            .find(|a| a.content.contains("unk"))
            .map(|a| a.id);
        Ok(t)
    }
}
