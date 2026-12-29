//! P13 security hardening: deterministic fuzz-style regression tests for the
//! CSV and JSONL readers. Seeded xorshift PRNG only (no external crates).

use nyx_data::{read_csv, read_jsonl};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(if seed == 0 {
            0x2545_f491_4f6c_dd1d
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

const CSV_SEEDS: &[&str] = &[
    "a,b,c\n1,2.5,true\n3,,\"x,y\"\n",
    "name,note\n\"Ada\",\"line1\nline2\"\n\"Bob\",\"say \"\"hi\"\"\"\n",
    "x\r\ny\r\n1\r\n2\r\n",
    "\u{feff}flag,val\ntrue,-7\nfalse,1e3\n",
    "s\n\"\"\n\" a \"\nNaN\n",
];

const CSV_CHARS: &[u8] = b"ab,12\"\r\n\t .-+eE\x00\x1f\x7f";

#[test]
fn csv_malformed_inputs_are_rejected_or_bounded() {
    let bad = [
        "a,b\n\"unclosed,1\n",
        "a,b\n\"x\"junk,1\n",
        ",\n1,2\n",
        "a,a\n1,2\n",
        "a,b\n1\n",
        "a,b\n1,2,3\n",
        "\"a\"b,c\n1,2\n",
        "a,b\n\"x\"\"y,1\n", // unclosed quote after escaped quote
    ];
    for input in bad {
        assert!(
            read_csv(input).is_err(),
            "malformed CSV accepted: {:?}",
            input
        );
    }
    // Empty input / header only are handled explicitly.
    assert!(read_csv("").is_err());
    let t = read_csv("a,b\n").unwrap();
    assert_eq!(t.num_rows(), 0);
    assert_eq!(t.num_columns(), 2);

    // Valid tricky shapes still parse.
    let t = read_csv("a,b\n\"x,y\",\"he said \"\"hi\"\"\"\n\"\",\"multi\nline\"\n").unwrap();
    assert_eq!(t.num_rows(), 2);
    assert_eq!(t.num_columns(), 2);
    let encoded = t.to_csv();
    assert!(
        read_csv(&encoded).is_ok(),
        "to_csv output did not reparse: {:?}",
        encoded
    );
}

#[test]
fn csv_roundtrip_of_safe_table_is_stable() {
    let src = "id,name,score,ok\n1,\"Ada, A.\",2.5,true\n2,\"line\nbreak\",-3,false\n3,,0,\n";
    let t1 = read_csv(src).unwrap();
    let csv1 = t1.to_csv();
    let t2 = read_csv(&csv1).unwrap();
    let csv2 = t2.to_csv();
    assert_eq!(csv1, csv2);
    assert_eq!(t1.to_jsonl().unwrap(), t2.to_jsonl().unwrap());
}

#[test]
fn seeded_csv_mutations_never_panic() {
    let mut rng = Rng::new(0xc5f0_0000_1234_5678u64);
    let mut ok_count = 0usize;
    for _ in 0..4_000 {
        let mut bytes = CSV_SEEDS[rng.below(CSV_SEEDS.len())].as_bytes().to_vec();
        for _ in 0..(1 + rng.below(6)) {
            match rng.below(5) {
                0 if !bytes.is_empty() => {
                    let i = rng.below(bytes.len());
                    bytes[i] = CSV_CHARS[rng.below(CSV_CHARS.len())];
                }
                1 => {
                    let i = rng.below(bytes.len() + 1);
                    bytes.insert(i, CSV_CHARS[rng.below(CSV_CHARS.len())]);
                }
                2 if !bytes.is_empty() => {
                    let i = rng.below(bytes.len());
                    bytes.remove(i);
                }
                3 => {
                    let n = rng.below(bytes.len() + 1);
                    bytes.truncate(n);
                }
                _ => {
                    if !bytes.is_empty() {
                        let i = rng.below(bytes.len());
                        bytes[i] = rng.next() as u8;
                    }
                }
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if let Ok(t) = read_csv(&text) {
            ok_count += 1;
            assert!(t.num_rows() <= text.len() + 1);
            assert!(t.num_columns() <= text.len() + 1);
            let out = t.to_csv();
            assert!(read_csv(&out).is_ok(), "roundtrip failed for {:?}", text);
            // Row/column accessors must stay in bounds.
            if t.num_rows() > 0 && t.num_columns() > 0 {
                let _ = t.get(0, &t.column_names()[0]);
                let _ = t.get(t.num_rows() - 1, &t.column_names()[t.num_columns() - 1]);
            }
        }
    }
    assert!(
        ok_count > 100,
        "parser accepted only {} mutated inputs",
        ok_count
    );
}

#[test]
fn random_csv_strings_never_panic() {
    let mut rng = Rng::new(0x1357_9bdf_2468_ace0);
    for _ in 0..3_000 {
        let len = rng.below(120);
        let mut s = String::new();
        for _ in 0..len {
            match rng.below(10) {
                0 => s.push(char::from_u32(rng.next() as u32 % 0x110000).unwrap_or('?')),
                _ => s.push(CSV_CHARS[rng.below(CSV_CHARS.len())] as char),
            }
        }
        if let Ok(t) = read_csv(&s) {
            let _ = t.num_rows();
            let _ = t.to_csv();
        }
    }
}

#[test]
fn jsonl_rejects_non_objects_nested_values_and_bad_json() {
    let bad = [
        "[1,2]\n",
        "1\n",
        "\"text\"\n",
        "null\n",
        "true\n",
        "{\"a\":[1]}\n",
        "{\"a\":{\"b\":1}}\n",
        "{\"a\":1\n",
        "{\"a\":1} trailing\n",
        "{\"a\":1}\nnot json\n",
        "{\"a\":1}\n[2]\n",
    ];
    for input in bad {
        assert!(
            read_jsonl(input).is_err(),
            "malformed JSONL accepted: {:?}",
            input
        );
    }
    // Empty / blank input yields an empty table.
    let empty = read_jsonl("\n \n\n").unwrap();
    assert_eq!(empty.num_rows(), 0);
    assert_eq!(empty.num_columns(), 0);

    // Unions of keys, missing values become null, scalars roundtrip.
    let t = read_jsonl("{\"a\":1,\"b\":\"x\"}\n{\"b\":\"y\",\"c\":true}\n{\"a\":null}\n").unwrap();
    assert_eq!(t.num_rows(), 3);
    assert_eq!(t.num_columns(), 3);
    let out = t.to_jsonl().unwrap();
    let t2 = read_jsonl(&out).unwrap();
    assert_eq!(t2.to_jsonl().unwrap(), out);
}

#[test]
fn seeded_jsonl_mutations_never_panic() {
    let mut rng = Rng::new(0xfeed_face_cafe_beef);
    let seeds: &[&str] = &[
        "{\"a\":1,\"b\":\"x\"}\n{\"b\":\"y\",\"c\":true}\n",
        "{\"s\":\"\\u00e9\\ud83d\\ude00\",\"n\":-1.5e2,\"z\":null}\n",
        "{\"\":0}\n",
        "[1]\n",
    ];
    let chars = b"{}[]\",:0123456789.eE+-_tfnrslua \n\\\x00";
    let mut ok_count = 0usize;
    for _ in 0..4_000 {
        let mut bytes = seeds[rng.below(seeds.len())].as_bytes().to_vec();
        for _ in 0..(1 + rng.below(6)) {
            match rng.below(4) {
                0 if !bytes.is_empty() => {
                    let i = rng.below(bytes.len());
                    bytes[i] = chars[rng.below(chars.len())];
                }
                1 => {
                    let i = rng.below(bytes.len() + 1);
                    bytes.insert(i, chars[rng.below(chars.len())]);
                }
                2 if !bytes.is_empty() => {
                    let i = rng.below(bytes.len());
                    bytes.remove(i);
                }
                _ => {
                    let n = rng.below(bytes.len() + 1);
                    bytes.truncate(n);
                }
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if let Ok(t) = read_jsonl(&text) {
            ok_count += 1;
            assert!(t.num_rows() <= text.lines().count() + 1);
            let out = t.to_jsonl().unwrap();
            let t2 = read_jsonl(&out).expect("to_jsonl output must reparse");
            assert_eq!(t2.to_jsonl().unwrap(), out);
        }
    }
    assert!(
        ok_count > 50,
        "accepted only {} mutated JSONL inputs",
        ok_count
    );
}

#[test]
fn deeply_nested_jsonl_line_is_rejected_without_stack_overflow() {
    let line = format!("{{\"a\":{}{}}}", "[".repeat(5_000), "]".repeat(5_000));
    assert!(read_jsonl(&line).is_err());
    let line2 = format!(
        "{}{}",
        "{\"a\":".repeat(5_000),
        format!("1{}", "}".repeat(5_000))
    );
    assert!(read_jsonl(&line2).is_err());
}
