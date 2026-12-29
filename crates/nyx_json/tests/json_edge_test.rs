//! Regression tests for the fast JSON scanner/serializer paths: UTF-8 runs,
//! escapes, surrogate pairs, number classification and error rejection.

use nyx_json::Json;

#[test]
fn long_and_unicode_strings_parse_and_roundtrip() {
    // Long unescaped runs exercise the bulk-copy scanner in both directions.
    let long = format!(
        "{}{}{}",
        "a".repeat(5000),
        "é日本語🚀—naïve",
        "z".repeat(5000)
    );
    let doc = format!(
        "{{\"long\":{},\"short\":\"ok\"}}",
        Json::Str(long.clone()).stringify()
    );
    let parsed = Json::parse(&doc).unwrap();
    assert_eq!(
        parsed.get("long").and_then(|v| v.as_str()),
        Some(long.as_str())
    );
    assert_eq!(parsed.get("short").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(parsed.stringify(), doc);

    // Concatenation of every printable run with escaped characters between.
    let mixed = format!("ab\"cd\\ef\ngh\tij\u{01}kl\u{1f}é🚀mn{}", "x".repeat(4096));
    let text = Json::Str(mixed.clone()).stringify();
    assert_eq!(Json::parse(&text).unwrap().as_str(), Some(mixed.as_str()));
}

#[test]
fn string_escape_decoding_and_encoding() {
    // All simple escapes, a BMP escape, NUL/control escapes and a surrogate pair.
    let doc = r#""\"\\\/\b\f\n\r\t\u0000\u001f\u00e9\ud83d\ude80""#;
    let v = Json::parse(doc).unwrap();
    assert_eq!(v.as_str(), Some("\"\\/\u{08}\u{0c}\n\r\t\u{0}\u{1f}é🚀"));
    // Re-encoding escapes quotes, backslashes and control characters with
    // lowercase \u00xx, while leaving non-ASCII UTF-8 untouched.
    let re = Json::Str("\u{0}\u{1f}\"\\\n\r\t\u{08}\u{0c}é🚀".to_string()).stringify();
    assert_eq!(re, r#""\u0000\u001f\"\\\n\r\t\b\fé🚀""#);
    assert_eq!(
        Json::parse(&re).unwrap().as_str(),
        Some("\u{0}\u{1f}\"\\\n\r\t\u{08}\u{0c}é🚀")
    );
    // Lone surrogates and a high surrogate followed by a non-low escape fail.
    for bad in [
        r#""\ud83d""#,
        r#""\ude80""#,
        r#""\ud83d\u0041""#,
        r#""\ud83d\ud83d""#,
        r#""\ud83dx""#,
        r#""\x""#,
        r#""\u12""#,
        r#""\u12g4""#,
        r#""abc"#,
        r#""abc\"#,
        r#""abc\""#,
        r#""abc\\"#,
    ] {
        assert!(Json::parse(bad).is_err(), "expected error for {}", bad);
    }
    // A properly closed string with an escaped backslash is valid.
    assert_eq!(Json::parse(r#""abc\\""#).unwrap().as_str(), Some("abc\\"));
    // Raw control characters inside strings are rejected.
    assert!(Json::parse("\"line\nbreak\"").is_err());
    assert!(Json::parse("\"tab\there\"").is_err());
    assert!(Json::parse("\"nul\u{0}here\"").is_err());
}

#[test]
fn number_classification_and_serialization() {
    assert_eq!(Json::parse("0").unwrap(), Json::Int(0));
    assert_eq!(Json::parse("-0").unwrap(), Json::Int(0));
    assert_eq!(Json::parse("42").unwrap(), Json::Int(42));
    assert_eq!(Json::parse("-1234567890").unwrap(), Json::Int(-1234567890));
    assert_eq!(
        Json::parse("-9223372036854775808").unwrap(),
        Json::Int(i64::MIN)
    );
    assert_eq!(
        Json::parse("9223372036854775807").unwrap(),
        Json::Int(i64::MAX)
    );
    // Out-of-i64 integers fall back to finite f64 like the original parser.
    match Json::parse("9223372036854775808").unwrap() {
        Json::Float(x) => assert!((x - 9_223_372_036_854_775_808.0).abs() < 1.0),
        other => panic!("expected float, got {:?}", other),
    }
    match Json::parse("-9223372036854775809").unwrap() {
        Json::Float(x) => assert!((x + 9_223_372_036_854_775_808.0).abs() < 1.0),
        other => panic!("expected float, got {:?}", other),
    }
    match Json::parse("123456789012345678901234567890").unwrap() {
        Json::Float(x) => assert!((x - 1.2345678901234568e29).abs() / x < 1e-12),
        other => panic!("expected float, got {:?}", other),
    }
    assert_eq!(Json::parse("1.5").unwrap(), Json::Float(1.5));
    assert_eq!(Json::parse("-0.25").unwrap(), Json::Float(-0.25));
    assert_eq!(Json::parse("1e3").unwrap(), Json::Float(1000.0));
    assert_eq!(Json::parse("1E-2").unwrap(), Json::Float(0.01));
    assert_eq!(Json::parse("2.5e+2").unwrap(), Json::Float(250.0));
    match Json::parse("-0.0").unwrap() {
        Json::Float(x) => assert!(x == 0.0 && x.is_sign_negative()),
        other => panic!("expected float -0.0, got {:?}", other),
    }

    // Invalid numbers and malformed documents.
    for bad in [
        "",
        " ",
        "-",
        "+1",
        ".5",
        "1.",
        "1e",
        "1e+",
        "1e-",
        "-a",
        "00",
        "01",
        "1..2",
        "--1",
        "1e999",
        "-1e999",
        "NaN",
        "Infinity",
        "tru",
        "True",
        "nul",
        "falsey",
        "1 2",
        "[1,]",
        "[1 2]",
        "{a:1}",
        "{\"a\" 1}",
        "{\"a\":}",
        "{\"a\":1,}",
        "\"x\" y",
        "[",
        "{",
    ] {
        assert!(
            Json::parse(bad).is_err(),
            "expected parse error for {:?}",
            bad
        );
    }

    // Serialization of integers, floats and non-finite values.
    assert_eq!(Json::Int(0).stringify(), "0");
    assert_eq!(Json::Int(-1).stringify(), "-1");
    assert_eq!(Json::Int(i64::MAX).stringify(), "9223372036854775807");
    assert_eq!(Json::Int(i64::MIN).stringify(), "-9223372036854775808");
    assert_eq!(Json::Float(1.0).stringify(), "1.0");
    assert_eq!(Json::Float(-2.5).stringify(), "-2.5");
    let neg_zero = Json::Float(-0.0).stringify();
    assert!(neg_zero.starts_with('-') && neg_zero.ends_with('0'));
    let big = Json::Float(1e300).stringify();
    assert!(big.ends_with(".0"), "got {}", big);
    assert_eq!(Json::parse(&big).unwrap(), Json::Float(1e300));
    assert_eq!(Json::Float(f64::NAN).stringify(), "null");
    assert_eq!(Json::Float(f64::INFINITY).stringify(), "null");
    assert_eq!(Json::Float(f64::NEG_INFINITY).stringify(), "null");
    // A float with no decimal point in its Display form gains ".0".
    let e20 = Json::Float(1e20).stringify();
    assert!(e20.ends_with(".0"), "got {}", e20);
    assert_eq!(Json::parse(&e20).unwrap(), Json::Float(1e20));
}

#[test]
fn objects_arrays_whitespace_duplicates_and_depth() {
    assert_eq!(Json::parse(" \t\r\nnull\n").unwrap(), Json::Null);
    assert_eq!(Json::parse("true").unwrap(), Json::Bool(true));
    assert_eq!(Json::parse("false").unwrap(), Json::Bool(false));
    assert_eq!(Json::parse("{}").unwrap(), Json::Object(vec![]));
    assert_eq!(Json::parse("[]").unwrap(), Json::Array(vec![]));
    let doc = " \t\r\n{ \"a\" : [ 1 , 2 , { \"b\" : null } ] , \"c\" : -3.5 }\n";
    let parsed = Json::parse(doc).unwrap();
    assert_eq!(parsed.stringify(), "{\"a\":[1,2,{\"b\":null}],\"c\":-3.5}");
    // Duplicate keys: last value wins, first position is preserved.
    let dup = Json::parse("{\"a\":1,\"b\":2,\"a\":3,\"c\":4,\"b\":5}").unwrap();
    assert_eq!(dup.stringify(), "{\"a\":3,\"b\":5,\"c\":4}");
    assert_eq!(dup.get("a"), Some(&Json::Int(3)));

    // Nesting depth limit: 128 levels parse, 129 fail.
    let ok = format!("{}{}", "[".repeat(128), "]".repeat(128));
    assert!(Json::parse(&ok).is_ok());
    let too_deep = format!("{}{}", "[".repeat(129), "]".repeat(129));
    assert!(Json::parse(&too_deep).is_err());
    let obj_ok = format!("{}1{}", "{\"a\":".repeat(127), "}".repeat(127));
    assert!(Json::parse(&obj_ok).is_ok());
    let obj_too_deep = format!("{}1{}", "{\"a\":".repeat(128), "}".repeat(128));
    assert!(Json::parse(&obj_too_deep).is_err());
}
