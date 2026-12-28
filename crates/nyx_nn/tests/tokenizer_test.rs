use std::fs;
use std::path::PathBuf;

use nyx_json::Json;
use nyx_nn::tokenizer::Tokenizer;
use nyx_nn::NnError;

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "nyxo_nn_tok_{}_{}_{}",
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

#[test]
fn byte_level_roundtrips_ascii_unicode_and_empty() {
    let tok = Tokenizer::byte_level();
    assert_eq!(tok.vocab_size(), 256);
    assert!(tok.encode("").unwrap().is_empty());
    assert_eq!(tok.decode(&[]).unwrap(), "");
    for text in [
        "Hello, world!",
        "  multiple   spaces\n\ttabs\r\n",
        "Unicode: café — naïve 日本語 🚀",
        "contractions: don't it's we're they'll I've",
        "digits 1234567890 and punctuation !?.,;:()[]{}",
        "mixed 🚀🚀 emoji and ascii",
    ] {
        let ids = tok.encode(text).unwrap();
        let back = tok.decode(&ids).unwrap();
        assert_eq!(back, text, "round-trip failed for {:?}", text);
    }
    // Every byte token id equals the byte value.
    let ids = tok.encode("A").unwrap();
    assert_eq!(ids, vec![65]);
    let ids = tok.encode("é").unwrap();
    assert_eq!(ids.len(), 2, "UTF-8 'é' is two byte tokens");
    assert_eq!(tok.decode(&ids).unwrap(), "é");
    // Unknown id is an error.
    assert!(tok.decode(&[9999]).is_err());
}

#[test]
fn special_tokens_are_atomic_and_roundtrip() {
    let tok =
        Tokenizer::byte_level_with_special(&["<|endoftext|>", "<|pad|>"], Some("<|endoftext|>"))
            .unwrap();
    assert_eq!(tok.vocab_size(), 258);
    let eos = tok.eos_token_id.unwrap();
    assert_eq!(eos, 256);
    assert_eq!(tok.token_id("<|endoftext|>"), Some(256));
    let text = "hi<|endoftext|>there<|pad|>";
    let ids = tok.encode(text).unwrap();
    assert!(ids.contains(&256));
    assert!(ids.contains(&257));
    assert_eq!(ids.iter().filter(|&&i| i == 256).count(), 1);
    assert_eq!(tok.decode(&ids).unwrap(), text);
    // encode_with_special adds BOS/EOS on demand and errors when absent.
    let with_special = tok.encode_with_special("abc", false, true).unwrap();
    assert_eq!(*with_special.last().unwrap(), eos);
    assert!(tok.encode_with_special("abc", true, false).is_err());
    // Special token names are not split even when adjacent to text.
    let only_special = tok.encode("<|endoftext|>").unwrap();
    assert_eq!(only_special, vec![256]);
    // Unknown eos is rejected.
    assert!(Tokenizer::byte_level_with_special(&["<|x|>"], Some("<|nope|>")).is_err());
    // Added tokens never duplicate existing ids.
    let mut dup = tok.clone();
    dup.add_special_tokens(&["<|endoftext|>"]).unwrap();
    assert_eq!(dup.vocab_size(), 258);
    assert!(dup.add_special_tokens(&[""]).is_err());
}

#[test]
fn train_bpe_compresses_deterministically_and_roundtrips() {
    let corpus: Vec<String> = vec![
        "the quick brown fox jumps over the lazy dog. the quick brown fox is quick.".to_string(),
        "the lazy dog sleeps while the quick brown fox runs through the forest.".to_string(),
        "a quick brown dog jumps over a lazy fox; the dog and the fox are friends.".to_string(),
        "the quick brown fox and the lazy brown dog run through the green forest together."
            .to_string(),
        "quick quick brown brown fox fox jumps jumps over over the the lazy lazy dog dog."
            .to_string(),
        "training training tensors tensors graphs graphs tokens tokens models models.".to_string(),
        "the tensor graph flows through layers and the layers flow through the tensor graph."
            .to_string(),
        "tokens tokens tensors tensors layers layers models models weights weights graphs."
            .to_string(),
    ];
    let base = Tokenizer::byte_level();
    let base_len: usize = corpus.iter().map(|t| base.encode(t).unwrap().len()).sum();

    let tok = Tokenizer::train_bpe(&corpus, 330, &[]).unwrap();
    // The target is reached on this corpus; at most `vocab_size` otherwise.
    assert_eq!(tok.vocab_size(), 330);
    assert_eq!(tok.merges.len(), 74);
    let bpe_len: usize = corpus.iter().map(|t| tok.encode(t).unwrap().len()).sum();
    assert!(
        bpe_len < base_len,
        "BPE should compress the corpus: {} vs {}",
        bpe_len,
        base_len
    );
    for text in &corpus {
        let ids = tok.encode(text).unwrap();
        assert_eq!(&tok.decode(&ids).unwrap(), text, "BPE round-trip");
    }
    // Deterministic across runs.
    let tok2 = Tokenizer::train_bpe(&corpus, 330, &[]).unwrap();
    assert_eq!(tok.merges, tok2.merges);
    assert_eq!(tok.vocab, tok2.vocab);
    // Requesting more merges than the corpus can supply stops early and never
    // exceeds the requested vocabulary size.
    let tok_cap = Tokenizer::train_bpe(&corpus, 2000, &[]).unwrap();
    assert!(tok_cap.vocab_size() <= 2000);
    assert!(tok_cap.vocab_size() >= 330);
    assert_eq!(tok_cap.merges.len(), tok_cap.vocab_size() - 256);
    for text in &corpus {
        let ids = tok_cap.encode(text).unwrap();
        assert_eq!(
            &tok_cap.decode(&ids).unwrap(),
            text,
            "capped BPE round-trip"
        );
    }

    // Specials count against the target vocabulary.
    let tok_s = Tokenizer::train_bpe(&corpus, 300, &["<|endoftext|>"]).unwrap();
    assert_eq!(tok_s.vocab_size(), 300);
    assert_eq!(tok_s.token_id("<|endoftext|>"), Some(256));
    let ids = tok_s.encode("<|endoftext|>the").unwrap();
    assert_eq!(ids[0], 256);
    assert_eq!(tok_s.decode(&ids).unwrap(), "<|endoftext|>the");

    // Vocabulary smaller than the 256 byte tokens (plus specials) is rejected.
    assert!(matches!(
        Tokenizer::train_bpe(&corpus, 200, &[]),
        Err(NnError::Tokenizer(_))
    ));
    assert!(matches!(
        Tokenizer::train_bpe(&corpus, 256, &["<|endoftext|>"]),
        Err(NnError::Tokenizer(_))
    ));
    // A corpus with no repeated pairs stops creating merges gracefully.
    let tiny = vec!["ab".to_string()];
    let tok_tiny = Tokenizer::train_bpe(&tiny, 300, &[]).unwrap();
    assert_eq!(
        tok_tiny.vocab_size(),
        256,
        "single occurrence pairs (count 1) are not merged"
    );
}

#[test]
fn save_and_load_roundtrip_preserves_behaviour() {
    let corpus = vec![
        "nyxo learns to speak in tokens. nyxo builds tensors and graphs.".to_string(),
        "the tensor flows through the graph and the graph flows back.".to_string(),
    ];
    let tok = Tokenizer::train_bpe(&corpus, 290, &["<|endoftext|>"]).unwrap();
    let dir = temp_dir("save");
    let path = dir.join("tokenizer.json");
    tok.save(&path).unwrap();
    let loaded = Tokenizer::load(&path).unwrap();
    assert_eq!(loaded.vocab, tok.vocab);
    assert_eq!(loaded.merges, tok.merges);
    assert_eq!(loaded.added_tokens.len(), tok.added_tokens.len());
    for text in [
        "nyxo learns tensors<|endoftext|>",
        "unseen text: café 日本語",
        "<|endoftext|>",
    ] {
        assert_eq!(loaded.encode(text).unwrap(), tok.encode(text).unwrap());
    }
    let ids = tok.encode("nyxo learns").unwrap();
    assert_eq!(loaded.decode(&ids).unwrap(), tok.decode(&ids).unwrap());
    // The saved document is valid JSON with the expected HF subset shape.
    let json = Json::parse(&fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(json.get("version").and_then(|v| v.as_str()), Some("1.0"));
    assert_eq!(
        json.get("model")
            .and_then(|m| m.get("type"))
            .and_then(|v| v.as_str()),
        Some("BPE")
    );
    let added = json.get("added_tokens").and_then(|v| v.as_array()).unwrap();
    assert_eq!(added.len(), 1);
    assert_eq!(
        added[0].get("content").and_then(|v| v.as_str()),
        Some("<|endoftext|>")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_or_unsupported_tokenizer_json_is_rejected() {
    let tok =
        Tokenizer::byte_level_with_special(&["<|endoftext|>"], Some("<|endoftext|>")).unwrap();
    let base = tok.to_json().stringify();
    // Sanity: the untouched document loads.
    Tokenizer::from_json_str(&base).unwrap();

    let expect_err = |doc: String, what: &str| match Tokenizer::from_json_str(&doc) {
        Ok(_) => panic!("expected tokenizer.json rejection: {}", what),
        Err(_) => {}
    };
    expect_err("not json".to_string(), "invalid JSON");
    expect_err(base.replace("\"1.0\"", "\"2.0\""), "unsupported version");
    // WordPiece model type (e.g. BERT) is not supported.
    {
        let mut root = Json::parse(&base).unwrap();
        let mut model = Json::obj();
        model.set("type", Json::str("WordPiece"));
        model.set("vocab", Json::obj());
        root.set("model", model);
        expect_err(root.stringify(), "WordPiece model");
    }
    // Non-null normalizer / post_processor are rejected.
    {
        let mut root = Json::parse(&base).unwrap();
        let mut n = Json::obj();
        n.set("type", Json::str("NFKC"));
        root.set("normalizer", n);
        expect_err(root.stringify(), "normalizer");
    }
    {
        let mut root = Json::parse(&base).unwrap();
        let mut pp = Json::obj();
        pp.set("type", Json::str("TemplateProcessing"));
        root.set("post_processor", pp);
        expect_err(root.stringify(), "post_processor");
    }
    // Unsupported pre-tokenizer.
    {
        let mut root = Json::parse(&base).unwrap();
        let mut pre = Json::obj();
        pre.set("type", Json::str("Metaspace"));
        root.set("pre_tokenizer", pre);
        expect_err(root.stringify(), "Metaspace pre_tokenizer");
    }
    // Vocabulary ids with a gap.
    {
        let mut root = Json::parse(&base).unwrap();
        let model = root.get_mut("model").unwrap();
        let vocab = model.get_mut("vocab").unwrap();
        // Change the id of the first token to 9999 so id 0 is missing.
        let first_key = vocab.as_object().unwrap()[0].0.clone();
        vocab.set(first_key, Json::int(9999));
        expect_err(root.stringify(), "non-contiguous vocab ids");
    }
    // added_tokens content inconsistent with vocab.
    {
        let mut root = Json::parse(&base).unwrap();
        let mut added = root
            .get("added_tokens")
            .unwrap()
            .as_array()
            .unwrap()
            .to_vec();
        added[0].set("content", Json::str("<|wrong|>"));
        root.set("added_tokens", Json::Array(added));
        expect_err(root.stringify(), "added token mismatch");
    }
    // Malformed merge entry.
    {
        let mut root = Json::parse(&base).unwrap();
        let model = root.get_mut("model").unwrap();
        model.set("merges", Json::Array(vec![Json::str("onlyone")]));
        expect_err(root.stringify(), "malformed merge");
    }
    // BPE byte_fallback=true is explicitly unsupported.
    {
        let mut root = Json::parse(&base).unwrap();
        let model = root.get_mut("model").unwrap();
        model.set("byte_fallback", Json::Bool(true));
        expect_err(root.stringify(), "byte_fallback");
    }
}

#[test]
fn byte_table_inverse_and_fast_byte_paths() {
    use nyx_nn::tokenizer::{bytes_to_unicode_table, unicode_to_byte};
    let table = bytes_to_unicode_table();
    for (b, &c) in table.iter().enumerate() {
        assert_eq!(unicode_to_byte(c), Some(b as u8), "byte {}", b);
    }
    // Characters outside the GPT-2 byte alphabet (including literal spaces,
    // DEL and the multi-byte block above U+0143) are not byte symbols.
    for c in [
        ' ', '\u{7f}', '\u{80}', '\u{a0}', '\u{ad}', '\u{144}', '€', '日', '🚀',
    ] {
        assert_eq!(unicode_to_byte(c), None, "char {:?}", c);
    }
    // The inverse maps exactly the 256 table code points over the full range.
    let mut mapped = 0;
    for v in 0u32..=0x3000 {
        if let Some(ch) = char::from_u32(v) {
            if let Some(b) = unicode_to_byte(ch) {
                assert_eq!(table[b as usize], ch);
                mapped += 1;
            }
        }
    }
    assert_eq!(mapped, 256);

    let tok = Tokenizer::byte_level();
    // Without merges the fast path maps the UTF-8 bytes of the input directly
    // to ids 0..=255, even for the long multi-byte GPT-2 symbol string.
    let mut all_symbols = String::new();
    for &c in table.iter() {
        all_symbols.push(c);
    }
    let want_ids: Vec<u32> = all_symbols.as_bytes().iter().map(|&b| b as u32).collect();
    assert_eq!(tok.encode(&all_symbols).unwrap(), want_ids);
    // Decoding every byte id in order runs the byte accumulator through UTF-8
    // validation and matches lossy decoding of the raw byte sequence.
    let ids: Vec<u32> = (0u32..256).collect();
    let raw: Vec<u8> = (0..=255u8).collect();
    assert_eq!(
        tok.decode(&ids).unwrap(),
        String::from_utf8_lossy(&raw).into_owned()
    );

    // Multi-byte UTF-8 sequences split across byte tokens decode correctly,
    // while malformed prefixes become U+FFFD without panicking.
    assert_eq!(tok.decode(&[0xC3, 0xA9]).unwrap(), "é");
    assert_eq!(tok.decode(&[0xE2, 0x82, 0xAC]).unwrap(), "€");
    assert_eq!(tok.decode(&[0xF0, 0x9F, 0x9A, 0x80]).unwrap(), "🚀");
    assert_eq!(tok.decode(&[0xC3]).unwrap(), "\u{FFFD}");
    assert_eq!(tok.decode(&[0xC3, b'A' as u32]).unwrap(), "\u{FFFD}A");
    assert_eq!(
        tok.decode(&[b'A' as u32, 0xE2, 0x82]).unwrap(),
        "A\u{FFFD}"
    );
    assert_eq!(
        tok.decode(&[0xE2, 0x82, b'B' as u32]).unwrap(),
        String::from_utf8_lossy(&[0xE2, 0x82, b'B'])
    );

    // Byte tokens are mapped through the vocabulary, not assumed to equal the
    // byte value: a permuted vocabulary still encodes and decodes correctly.
    let mut perm = tok.clone();
    perm.vocab.reverse();
    perm.token_to_id.clear();
    for (id, t) in perm.vocab.iter().enumerate() {
        perm.token_to_id.insert(t.clone(), id as u32);
    }
    let text = "Aé🚀z";
    let ids = perm.encode(text).unwrap();
    let want: Vec<u32> = text.as_bytes().iter().map(|&b| 255 - b as u32).collect();
    assert_eq!(ids, want);
    assert_eq!(perm.decode(&ids).unwrap(), text);

    // A vocabulary missing a base byte token falls back to the slow path and
    // reports an explicit error instead of emitting a wrong id.
    let mut broken = tok.clone();
    broken.token_to_id.remove("A");
    assert!(matches!(broken.encode("A"), Err(NnError::Tokenizer(_))));
    assert_eq!(broken.encode("B").unwrap(), vec![66]);
    assert_eq!(broken.decode(&[66]).unwrap(), "B");
}

#[test]
fn specials_and_bpe_mix_with_byte_fast_paths() {
    // Special tokens are split out before the byte fast path, including at the
    // start/end and when adjacent to multi-byte UTF-8.
    let tok = Tokenizer::byte_level_with_special(&["<|endoftext|>"], Some("<|endoftext|>"))
        .unwrap();
    assert_eq!(
        tok.encode("a<|endoftext|>b").unwrap(),
        vec![97, 256, 98]
    );
    for text in [
        "",
        "<|endoftext|>",
        "<|endoftext|>x",
        "x<|endoftext|>",
        "<|endoftext|><|endoftext|>",
        "é<|endoftext|>🚀<|endoftext|>end",
        "no specials here",
    ] {
        let ids = tok.encode(text).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), text, "text {:?}", text);
    }

    // Trained BPE merges take the general path; unknown text still falls back
    // to byte tokens and round-trips through decode.
    let mut corpus = Vec::new();
    for _ in 0..2 {
        corpus.extend([
            "the quick brown fox jumps over the lazy dog. the quick brown fox.".to_string(),
            "the lazy dog sleeps while the quick brown fox runs.".to_string(),
            "tokens tensors layers models weights graphs.".to_string(),
        ]);
    }
    let bpe = Tokenizer::train_bpe(&corpus, 300, &["<|endoftext|>"]).unwrap();
    assert!(!bpe.merges.is_empty());
    for text in [
        "the quick brown fox",
        "the quick brown fox<|endoftext|>",
        "café 日本語 🚀",
        "",
        "  \n\t ",
        "<|endoftext|>x",
        "entirely unknown words zebra quintuplet",
        "don't stop; punctuation!?",
    ] {
        let ids = bpe.encode(text).unwrap();
        assert_eq!(bpe.decode(&ids).unwrap(), text, "text {:?}", text);
    }
    // Special ids are atomic even inside the BPE tokenizer.
    let ids = bpe.encode("the<|endoftext|>quick").unwrap();
    assert!(ids.contains(&256));
    assert_eq!(ids.iter().filter(|&&i| i == 256).count(), 1);
    // Out-of-range token ids are still rejected.
    assert!(bpe.decode(&[bpe.vocab_size() as u32]).is_err());
}
