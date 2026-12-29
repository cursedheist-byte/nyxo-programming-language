//! P13 security hardening: deterministic fuzz-style regression tests for the
//! JSON parser and serializer. No external crates or randomness sources are
//! used so every failure is reproducible from the seeded PRNG.

use nyx_json::Json;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const SEEDS: &[&str] = &[
    r#"{"a":1,"b":[true,false,null,"text"],"c":{"nested":-12.5e+3}}"#,
    r#"[0,-1,9223372036854775807,-9223372036854775808,1e308,1e-308]"#,
    "\"line\\nbreak \\u00e9 \\ud83d\\ude00 \\/\"",
    "{\"dup\":1,\"dup\":2,\"\":\"empty key\",\"tab\\tkey\":\"\\u0001\\u001f\"}",
    "{\"escaped\\u0041\":[{\"x\":[[[]]]},{\"y\":{\"z\":0.0}}],\"s\":\"\\b\\f\\r\\n\"}",
];

const ALPHABET: &[u8] = b"{}[]\",:\\/0123456789.eE+-_tfnrslua \n\r\t\x00\x1f\x7f";
const UNICODE_BITS: &[&str] = &[
    "\"\\ud800\"",
    "\"\\udc00\"",
    "\"\\ud83d\\ude00\"",
    "\"é\"",
    "\"中\"",
    "\"😀\"",
    "\"\\u0000\"",
    "\"\\u001f\"",
    "\"\\uffff\"",
    "\"line\nraw\"",
];

fn check_value_bounded(v: &Json, budget: &mut usize) {
    assert!(*budget > 0, "value tree unexpectedly large");
    *budget -= 1;
    match v {
        Json::Array(items) => {
            for item in items {
                check_value_bounded(item, budget);
            }
        }
        Json::Object(entries) => {
            for (k, val) in entries {
                assert!(*budget > 0);
                *budget -= 1;
                let _ = k.len();
                check_value_bounded(val, budget);
            }
        }
        _ => {}
    }
}

fn assert_roundtrips(v: &Json) {
    let text = v.stringify();
    let reparsed = Json::parse(&text)
        .unwrap_or_else(|e| panic!("stringify output failed to parse: {} in {}", e, text));
    assert_eq!(&reparsed, v, "roundtrip mismatch for {}", text);
    let mut budget = 1_000_000usize;
    check_value_bounded(v, &mut budget);
}

#[test]
fn depth_limit_blocks_stack_exhaustion() {
    let ok = format!("{}{}", "[".repeat(128), "]".repeat(128));
    let parsed = Json::parse(&ok).expect("128 levels are allowed");
    assert_eq!(parsed.stringify(), ok);

    let too_deep = format!("{}{}", "[".repeat(129), "]".repeat(129));
    let err = Json::parse(&too_deep).unwrap_err();
    assert!(err.to_string().contains("depth"), "{}", err);

    // Object nesting shares the same counter.
    let deep_obj = format!(
        "{}{}",
        "{\"a\":".repeat(129),
        format!("1{}", "}".repeat(129))
    );
    let err = Json::parse(&deep_obj).unwrap_err();
    assert!(err.to_string().contains("depth"), "{}", err);

    // Pathological inputs fail after ~128 frames instead of recursing.
    for input in [
        "[".repeat(200_000),
        "{\"a\":".repeat(100_000),
        format!("{}{}", "[".repeat(100_000), "]".repeat(100_000)),
    ] {
        assert!(Json::parse(&input).is_err());
    }
}

#[test]
fn malformed_documents_are_rejected() {
    let bad = [
        "",
        "   ",
        "tru",
        "nul",
        "NaN",
        "Infinity",
        "-Infinity",
        "+1",
        "01",
        "-01",
        "1.",
        ".5",
        "1e",
        "1e+",
        "1e999999",
        "-1e999999",
        "[1,]",
        "[,1]",
        "[1 2]",
        "{\"a\":}",
        "{\"a\":1,}",
        "{a:1}",
        "{\"a\" 1}",
        "{1:2}",
        "'x'",
        "\"\\x41\"",
        "\"\\u12\"",
        "\"\\uZZZZ\"",
        "\"\\ud800\"",
        "\"\\udc00\"",
        "\"\\ud800\\u0041\"",
        "\"\\ud800x\"",
        "\"a\nb\"",
        "\"a\tb\"",
        "\"a\u{0}b\"",
        "\"unterminated",
        "[1] [2]",
        "{\"a\":1}x",
        "null null",
        "\"\\\"",
    ];
    for input in bad {
        assert!(
            Json::parse(input).is_err(),
            "malformed input accepted: {:?}",
            input
        );
    }
    // Sanity: the same shapes are accepted when valid.
    for good in [
        "null",
        "true",
        "false",
        "0",
        "-0",
        "1e-308",
        "1.5e+3",
        "[]",
        "{}",
        "\"\\u0000\\ud83d\\ude00\"",
        "[1,2,3]",
        "{\"a\":1}",
    ] {
        assert!(
            Json::parse(good).is_ok(),
            "valid input rejected: {:?}",
            good
        );
    }
}

#[test]
fn integers_floats_and_escapes_are_exact() {
    assert_eq!(Json::parse("0").unwrap(), Json::Int(0));
    assert_eq!(
        Json::parse("9223372036854775807").unwrap(),
        Json::Int(i64::MAX)
    );
    assert_eq!(
        Json::parse("-9223372036854775808").unwrap(),
        Json::Int(i64::MIN)
    );
    // Beyond i64: falls back to f64 when finite.
    assert!(matches!(
        Json::parse("9223372036854775808").unwrap(),
        Json::Float(_)
    ));
    assert!(Json::parse("1e309").is_err());
    assert!(Json::parse("-1e309").is_err());

    // Duplicate escaped/unescaped keys collide; last value wins.
    let dup = Json::parse("{\"a\":1,\"\\u0061\":2,\"b\":3,\"a\":4}").unwrap();
    assert_eq!(dup.get("a"), Some(&Json::Int(4)));
    assert_eq!(dup.stringify(), "{\"a\":4,\"b\":3}");

    // Stringify must escape every control character and reparse identically.
    let ctrl: String = (0u8..=0x1f).map(|b| b as char).collect();
    let mut o = Json::obj();
    o.set("ctrl", Json::Str(ctrl.clone()));
    o.set("nul", Json::Str("a\u{0}b".to_string()));
    o.set("emoji", Json::Str("😀é中".to_string()));
    assert_roundtrips(&o);
    let text = o.stringify();
    assert!(
        !text.bytes().any(|b| b < 0x20),
        "raw control byte in stringify output: {:?}",
        text
    );
    let back = Json::parse(&text).unwrap();
    assert_eq!(
        back.get("ctrl").and_then(|v| v.as_str()),
        Some(ctrl.as_str())
    );
    assert_eq!(back.get("nul").and_then(|v| v.as_str()), Some("a\u{0}b"));
    assert_eq!(back.get("emoji").and_then(|v| v.as_str()), Some("😀é中"));
}

#[test]
fn large_flat_inputs_parse_without_blowing_up() {
    let long_str = format!("\"{}\"", "a".repeat(1_000_000));
    let v = Json::parse(&long_str).unwrap();
    assert_eq!(v.as_str().map(|s| s.len()), Some(1_000_000));

    let mut arr = String::from("[");
    for i in 0..50_000 {
        if i > 0 {
            arr.push(',');
        }
        arr.push_str("12345");
    }
    arr.push(']');
    let v = Json::parse(&arr).unwrap();
    assert_eq!(v.as_array().map(|a| a.len()), Some(50_000));

    let long_num = format!("1{}", "0".repeat(5000));
    assert!(Json::parse(&long_num).is_err(), "1e5000 overflows f64");

    let long_fraction = format!("0.{}1", "0".repeat(5000));
    let v = Json::parse(&long_fraction).unwrap();
    assert!(matches!(v, Json::Float(_)));
}

#[test]
fn seeded_mutations_never_panic_and_roundtrip_when_accepted() {
    let mut rng = Rng::new(0x5eed_1234_abcd_ef01);
    for iter in 0..4_000 {
        let seed = SEEDS[rng.below(SEEDS.len())];
        let mut bytes = seed.as_bytes().to_vec();
        let mutations = 1 + rng.below(8);
        for _ in 0..mutations {
            match rng.below(6) {
                0 => {
                    if !bytes.is_empty() {
                        let i = rng.below(bytes.len());
                        bytes[i] = ALPHABET[rng.below(ALPHABET.len())];
                    }
                }
                1 => {
                    let i = rng.below(bytes.len() + 1);
                    bytes.insert(i, ALPHABET[rng.below(ALPHABET.len())]);
                }
                2 => {
                    if !bytes.is_empty() {
                        let i = rng.below(bytes.len());
                        bytes.remove(i);
                    }
                }
                3 => {
                    let i = rng.below(bytes.len() + 1);
                    bytes.extend_from_slice(UNICODE_BITS[rng.below(UNICODE_BITS.len())].as_bytes());
                    if bytes.len() > 4096 {
                        bytes.truncate(4096);
                    }
                    let _ = i;
                }
                4 => {
                    let n = rng.below(bytes.len() + 1);
                    bytes.truncate(n);
                }
                _ => {
                    if !bytes.is_empty() {
                        let i = rng.below(bytes.len());
                        let j = (i + rng.below(16)).min(bytes.len());
                        let rev: Vec<u8> = bytes[i..j].iter().rev().copied().collect();
                        bytes[i..j].copy_from_slice(&rev);
                    }
                }
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        match Json::parse(&text) {
            Ok(v) => {
                assert_roundtrips(&v);
                let _ = v.get("a");
                let _ = v.as_i64();
                let _ = v.as_f64();
                let _ = v.as_array();
                let _ = v.as_object();
            }
            Err(e) => {
                assert!(!e.to_string().is_empty(), "iteration {}", iter);
            }
        }
    }
}

#[test]
fn random_alphabet_strings_never_panic() {
    let mut rng = Rng::new(0x0bad_c0de_dead_beef);
    let mut accepted = 0usize;
    for _ in 0..4_000 {
        let len = rng.below(80);
        let mut s = String::new();
        for _ in 0..len {
            if rng.below(12) == 0 {
                s.push_str(UNICODE_BITS[rng.below(UNICODE_BITS.len())]);
            } else {
                let b = ALPHABET[rng.below(ALPHABET.len())];
                s.push(b as char);
            }
        }
        if let Ok(v) = Json::parse(&s) {
            accepted += 1;
            assert_roundtrips(&v);
        }
    }
    // The generator must actually exercise accepted documents too.
    assert!(accepted > 20, "accepted only {} of 4000", accepted);
}
