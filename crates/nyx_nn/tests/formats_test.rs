mod common;

use std::fs;
use std::path::PathBuf;

use common::assert_close;
use nyx_json::Json;
use nyx_nn::formats::gguf::{dequantize_q8_0, quantize_q8_0, GgufFile, GgufValue, GGUF_MAGIC};
use nyx_nn::formats::onnx::{OnnxAttr, OnnxModel, OnnxNode};
use nyx_nn::formats::safetensors;
use nyx_nn::{NnError, Result};
use nyx_tensor::{DType, Tensor};

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "nyxo_nn_fmt_{}_{}_{}",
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

fn assert_close_rel(actual: &[f64], expected: &[f64], rel: f64, abs: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{}: length", what);
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let tol = abs + rel * e.abs().max(a.abs());
        assert!(
            (a - e).abs() <= tol,
            "{}: index {} actual {} expected {} (tol {})",
            what,
            i,
            a,
            e,
            tol
        );
    }
}

// ===========================================================================
// Safetensors
// ===========================================================================

fn all_dtype_tensors() -> Vec<(String, Tensor)> {
    vec![
        (
            "f64".to_string(),
            Tensor::from_slice_f64(&[2, 3], &[0.1, -2.5, 3.25, 1.0e10, -0.0, 42.0]).unwrap(),
        ),
        (
            "f32".to_string(),
            Tensor::from_slice_with_dtype(
                &[3, 2],
                &[0.1, -2.5, 3.25, 1.0e5, 0.0, -42.0],
                DType::F32,
            )
            .unwrap(),
        ),
        (
            "f16".to_string(),
            Tensor::from_slice_with_dtype(&[4], &[0.5, -1.25, 2.0, 0.0], DType::F16).unwrap(),
        ),
        (
            "bf16".to_string(),
            Tensor::from_slice_with_dtype(&[2, 2], &[0.5, -1.25, 2.0, 10.0], DType::BF16).unwrap(),
        ),
        (
            "i64".to_string(),
            Tensor::from_slice_i64(&[2, 2], &[i64::MIN, -7, 0, i64::MAX]).unwrap(),
        ),
        (
            "i32".to_string(),
            Tensor::from_slice_with_dtype(&[3], &[-100.0, 0.0, 4.0], DType::I32).unwrap(),
        ),
        (
            "i16".to_string(),
            Tensor::from_slice_with_dtype(&[4], &[-32768.0, -1.0, 7.0, 32767.0], DType::I16)
                .unwrap(),
        ),
        (
            "i8".to_string(),
            Tensor::from_slice_with_dtype(&[5], &[-128.0, -1.0, 0.0, 1.0, 127.0], DType::I8)
                .unwrap(),
        ),
        (
            "u8".to_string(),
            Tensor::from_slice_with_dtype(&[6], &[0.0, 1.0, 127.0, 128.0, 254.0, 255.0], DType::U8)
                .unwrap(),
        ),
        (
            "u32".to_string(),
            Tensor::from_slice_with_dtype(&[2], &[0.0, 4_000_000_000.0], DType::U32).unwrap(),
        ),
        (
            "bool".to_string(),
            Tensor::from_slice_bool(&[2, 3], &[true, false, false, true, true, false]).unwrap(),
        ),
    ]
}

#[test]
fn safetensors_roundtrips_all_dtypes_layout_and_files() {
    let tensors = all_dtype_tensors();
    let bytes = safetensors::to_bytes(&tensors).unwrap();

    // Layout: [u64 LE header_len][JSON header][data], with 8-byte aligned data.
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    assert_eq!(
        (8 + header_len) % 8,
        0,
        "data buffer must be 8-byte aligned"
    );
    let header_text = std::str::from_utf8(&bytes[8..8 + header_len]).unwrap();
    let header = Json::parse(header_text).unwrap();
    let obj = header.as_object().unwrap();
    assert_eq!(obj.len(), 11);
    for (name, t) in &tensors {
        let entry = header.get(name).expect("header entry");
        assert_eq!(entry.get("dtype").unwrap().as_str().unwrap(), {
            match t.dtype() {
                DType::F64 => "F64",
                DType::F32 => "F32",
                DType::F16 => "F16",
                DType::BF16 => "BF16",
                DType::I64 => "I64",
                DType::I32 => "I32",
                DType::I16 => "I16",
                DType::I8 => "I8",
                DType::U8 => "U8",
                DType::U32 => "U32",
                DType::Bool => "BOOL",
            }
        });
        let offsets = entry.get("data_offsets").unwrap().as_array().unwrap();
        let b = offsets[0].as_i64().unwrap() as usize;
        let e = offsets[1].as_i64().unwrap() as usize;
        assert_eq!(e - b, t.to_raw_bytes().len());
        assert_eq!(
            &bytes[8 + header_len + b..8 + header_len + e],
            &t.to_raw_bytes()[..]
        );
    }
    // The header is padded with spaces after the JSON object.
    assert!(header_text.trim_end().ends_with('}'));

    let back = safetensors::from_bytes(&bytes).unwrap();
    assert_eq!(back.len(), tensors.len());
    // Output preserves the sorted header order.
    let names: Vec<&str> = back.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec!["bf16", "bool", "f16", "f32", "f64", "i16", "i32", "i64", "i8", "u32", "u8"]
    );
    for (name, original) in &tensors {
        let (_, got) = back.iter().find(|(n, _)| n == name).unwrap();
        assert_eq!(got.dtype(), original.dtype(), "dtype of {}", name);
        assert_eq!(got.shape(), original.shape(), "shape of {}", name);
        assert_eq!(
            got.to_raw_bytes(),
            original.to_raw_bytes(),
            "bytes of {}",
            name
        );
        if original.dtype().is_float() {
            assert_eq!(
                got.to_vec_f64(),
                original.to_vec_f64(),
                "values of {}",
                name
            );
        } else if original.dtype().is_int() {
            assert_eq!(
                got.to_vec_i64(),
                original.to_vec_i64(),
                "values of {}",
                name
            );
        } else {
            assert_eq!(
                got.to_vec_bool(),
                original.to_vec_bool(),
                "values of {}",
                name
            );
        }
    }

    // Deterministic serialization regardless of input order.
    let mut reversed = tensors.clone();
    reversed.reverse();
    assert_eq!(safetensors::to_bytes(&reversed).unwrap(), bytes);

    // Non-contiguous (transposed) view is written in logical contiguous order.
    let base = Tensor::from_slice_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let transposed = base.transpose(0, 1).unwrap();
    assert!(!transposed.is_contiguous());
    let view_bytes = safetensors::to_bytes(&[("t".to_string(), transposed.clone())]).unwrap();
    let view_back = safetensors::from_bytes(&view_bytes).unwrap();
    assert_eq!(view_back[0].1.shape(), &[3, 2]);
    assert_eq!(
        view_back[0].1.to_vec_f64(),
        transposed.contiguous().to_vec_f64()
    );
    assert_eq!(
        view_back[0].1.to_vec_f64(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    // Scalar (0-d) tensor and empty tensor set.
    let scalar = Tensor::from_slice_f64(&[], &[3.5]).unwrap();
    let sc_back = safetensors::from_bytes(
        &safetensors::to_bytes(&[("s".to_string(), scalar.clone())]).unwrap(),
    )
    .unwrap();
    assert_eq!(sc_back[0].1.shape(), &[] as &[usize]);
    assert_eq!(sc_back[0].1.to_vec_f64(), vec![3.5]);
    let empty_bytes = safetensors::to_bytes(&[]).unwrap();
    assert_eq!(
        (8 + u64::from_le_bytes(empty_bytes[..8].try_into().unwrap()) as usize) % 8,
        0
    );
    assert!(safetensors::from_bytes(&empty_bytes).unwrap().is_empty());

    // File API.
    let dir = temp_dir("st");
    let path = dir.join("weights.safetensors");
    safetensors::save_file(&path, &tensors).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes);
    let loaded = safetensors::load_file(&path).unwrap();
    assert_eq!(loaded.len(), tensors.len());
    let _ = fs::remove_dir_all(&dir);
}

fn raw_safetensors(header_json: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(header_json.as_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn safetensors_rejects_malformed_and_hostile_inputs() {
    let err = |bytes: &[u8], what: &str| {
        let res = safetensors::from_bytes(bytes);
        assert!(res.is_err(), "expected error: {}", what);
    };
    err(&[], "empty input");
    err(&[0u8; 4], "shorter than header length");
    // Header length beyond 100 MiB safety limit.
    let mut huge = (200u64 * 1024 * 1024).to_le_bytes().to_vec();
    huge.extend_from_slice(&[0u8; 16]);
    err(&huge, "header length over safety limit");
    // Header length beyond the file.
    let mut beyond = 64u64.to_le_bytes().to_vec();
    beyond.extend_from_slice(b"{}");
    err(&beyond, "header longer than file");
    // Invalid UTF-8 header.
    err(
        &raw_safetensors_bytes(&[0xff, 0xfe], &[]),
        "invalid UTF-8 header",
    );
    // Header is valid JSON but not an object.
    err(&raw_safetensors("[1,2,3]", &[]), "non-object header");
    err(&raw_safetensors("not json", &[]), "invalid JSON header");

    // Per-entry validation.
    let one = |entry: &str, data: &[u8]| raw_safetensors(&format!("{{\"w\":{}}}", entry), data);
    err(
        &one("{\"shape\":[1],\"data_offsets\":[0,4]}", &[0u8; 4]),
        "missing dtype",
    );
    err(
        &one(
            "{\"dtype\":\"F8\",\"shape\":[1],\"data_offsets\":[0,4]}",
            &[0u8; 4],
        ),
        "unsupported dtype",
    );
    err(
        &one("{\"dtype\":\"F32\",\"data_offsets\":[0,4]}", &[0u8; 4]),
        "missing shape",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}",
            &[0u8; 4],
        ),
        "negative dim",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[\"x\"],\"data_offsets\":[0,4]}",
            &[0u8; 4],
        ),
        "non-integer dim",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,4]}",
            &[0u8; 4],
        ),
        "shape overflow",
    );
    err(
        &one("{\"dtype\":\"F32\",\"shape\":[1]}", &[0u8; 4]),
        "missing offsets",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4,8]}",
            &[0u8; 8],
        ),
        "three offsets",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-4,0]}",
            &[0u8; 4],
        ),
        "negative offset",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,0]}",
            &[0u8; 4],
        ),
        "reversed offsets",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}",
            &[0u8; 8],
        ),
        "byte size mismatch",
    );
    err(
        &one(
            "{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}",
            &[0u8; 4],
        ),
        "data out of bounds",
    );
    err(
        &raw_safetensors(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[2,6]}}",
            &[0u8; 8],
        ),
        "overlapping data ranges",
    );
    err(
        &one(
            "{\"dtype\":\"BOOL\",\"shape\":[1],\"data_offsets\":[0,1]}",
            &[2u8],
        ),
        "invalid bool byte",
    );
    err(
        &raw_safetensors("{\"__metadata__\":[1]}", &[]),
        "__metadata__ not an object",
    );
    err(
        &raw_safetensors("{\"__metadata__\":{\"k\":1}}", &[]),
        "__metadata__ non-string value",
    );
    // Valid __metadata__ is skipped.
    let ok = raw_safetensors(
        "{\"__metadata__\":{\"format\":\"pt\"},\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        &1.5f32.to_le_bytes(),
    );
    let parsed = safetensors::from_bytes(&ok).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].0, "w");
    assert_eq!(parsed[0].1.to_vec_f32(), vec![1.5]);
    // Empty header object is legal.
    assert!(safetensors::from_bytes(&raw_safetensors("{}", &[]))
        .unwrap()
        .is_empty());

    // Writer validation: names.
    let t = Tensor::zeros(&[1], DType::F32);
    assert!(safetensors::to_bytes(&[("".to_string(), t.clone())]).is_err());
    assert!(safetensors::to_bytes(&[("__metadata__".to_string(), t.clone())]).is_err());
    assert!(safetensors::to_bytes(&[
        ("dup".to_string(), t.clone()),
        ("dup".to_string(), t.clone()),
    ])
    .is_err());
}

fn raw_safetensors_bytes(header_bytes: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(data);
    out
}

// ===========================================================================
// GGUF
// ===========================================================================

fn raw_gguf(
    version: u32,
    kv: &[(&str, u32, Vec<u8>)],
    tensors: &[(&str, &[u64], u32, u64)],
    payload: &[u8],
    align: usize,
) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    h.extend_from_slice(&version.to_le_bytes());
    h.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    h.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, ty, body) in kv {
        h.extend_from_slice(&(k.len() as u64).to_le_bytes());
        h.extend_from_slice(k.as_bytes());
        h.extend_from_slice(&ty.to_le_bytes());
        h.extend_from_slice(body);
    }
    for (name, dims, ty, off) in tensors {
        h.extend_from_slice(&(name.len() as u64).to_le_bytes());
        h.extend_from_slice(name.as_bytes());
        h.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            h.extend_from_slice(&d.to_le_bytes());
        }
        h.extend_from_slice(&ty.to_le_bytes());
        h.extend_from_slice(&off.to_le_bytes());
    }
    let data_start = (h.len() + align - 1) / align * align;
    h.resize(data_start, 0);
    h.extend_from_slice(payload);
    h
}

fn gguf_string_bytes(s: &str) -> Vec<u8> {
    let mut v = (s.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(s.as_bytes());
    v
}

#[test]
fn gguf_metadata_tensors_layout_and_file_roundtrip() {
    let mut g = GgufFile::new();
    g.set_meta(
        "general.architecture",
        GgufValue::Str("nyxo-test".to_string()),
    );
    g.set_meta("u8", GgufValue::U8(200));
    g.set_meta("i8", GgufValue::I8(-5));
    g.set_meta("u16", GgufValue::U16(65_000));
    g.set_meta("i16", GgufValue::I16(-1234));
    g.set_meta("u32", GgufValue::U32(4_000_000_000));
    g.set_meta("i32", GgufValue::I32(-99_999));
    g.set_meta("f32", GgufValue::F32(0.1));
    g.set_meta("t", GgufValue::Bool(true));
    g.set_meta("f", GgufValue::Bool(false));
    g.set_meta("unicode", GgufValue::Str("héllo ✓ 世界".to_string()));
    g.set_meta("u64", GgufValue::U64(u64::MAX));
    g.set_meta("i64", GgufValue::I64(i64::MIN));
    g.set_meta("f64", GgufValue::F64(-1.5e300));
    g.set_meta(
        "arr_u32",
        GgufValue::Array(vec![
            GgufValue::U32(1),
            GgufValue::U32(2),
            GgufValue::U32(3),
        ]),
    );
    g.set_meta(
        "arr_str",
        GgufValue::Array(vec![
            GgufValue::Str("a".to_string()),
            GgufValue::Str("b".to_string()),
        ]),
    );
    g.set_meta("arr_empty", GgufValue::Array(vec![]));
    // set_meta on an existing key replaces the value in place.
    g.set_meta("u8", GgufValue::U8(42));
    assert_eq!(g.metadata.len(), 17);
    assert_eq!(g.get_meta("u8"), Some(&GgufValue::U8(42)));
    assert_eq!(g.get_meta("missing"), None);

    g.tensors.push((
        "a".to_string(),
        Tensor::from_slice_f32(
            &[3, 4],
            &(0..12).map(|i| i as f32 * 0.25 - 1.0).collect::<Vec<_>>(),
        )
        .unwrap(),
    ));
    g.tensors.push((
        "b".to_string(),
        Tensor::from_slice_with_dtype(
            &[4, 2],
            &[0.5, -1.25, 2.0, 0.0, 8.5, -0.75, 3.0, 1.5],
            DType::F16,
        )
        .unwrap(),
    ));
    g.tensors.push((
        "c".to_string(),
        Tensor::from_slice_with_dtype(&[2, 3], &[0.5, -1.25, 2.0, 10.0, -4.0, 0.125], DType::BF16)
            .unwrap(),
    ));
    g.tensors.push((
        "d".to_string(),
        Tensor::from_slice_f64(&[2, 2], &[0.1, -2.5, 1.0e100, 42.0]).unwrap(),
    ));

    let bytes = g.to_bytes().unwrap();
    // Header basics.
    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 4);
    assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 17);

    let back = GgufFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        back.metadata, g.metadata,
        "metadata must round-trip exactly"
    );
    assert_eq!(back.tensors.len(), g.tensors.len());
    for (name, orig) in &g.tensors {
        let got = back.get_tensor(name).expect("tensor present");
        assert_eq!(got.shape(), orig.shape(), "shape of {}", name);
    }
    // F32 and F64 are stored with the same dtype and are bit-identical.
    for name in ["a", "d"] {
        let got = back.get_tensor(name).unwrap();
        let orig = g.get_tensor(name).unwrap();
        assert_eq!(got.dtype(), orig.dtype(), "dtype of {}", name);
        assert_eq!(got.to_raw_bytes(), orig.to_raw_bytes(), "bytes of {}", name);
    }
    assert_eq!(
        back.get_tensor("a").unwrap().to_vec_f32(),
        g.get_tensor("a").unwrap().to_vec_f32()
    );
    assert_eq!(
        back.get_tensor("d").unwrap().to_vec_f64(),
        g.get_tensor("d").unwrap().to_vec_f64()
    );
    // Half-precision GGML tensors are decoded to F32 on read (documented
    // upcast); the values agree within the source format's precision.
    for (name, rel) in [("b", 1.0e-3), ("c", 1.0e-2)] {
        let got = back.get_tensor(name).unwrap();
        let orig = g.get_tensor(name).unwrap();
        assert_eq!(got.dtype(), DType::F32, "{} is upcast to F32", name);
        assert_close_rel(
            &got.to_vec_f64(),
            &orig.to_vec_f64(),
            rel,
            1e-6,
            &format!("{} values within storage precision", name),
        );
    }
    assert!(bytes.len() >= 32 * 4);

    // File API.
    let dir = temp_dir("gguf");
    let path = dir.join("model.gguf");
    g.save(&path).unwrap();
    let loaded = GgufFile::load(&path).unwrap();
    assert_eq!(loaded.metadata.len(), 17);
    assert_eq!(loaded.tensors.len(), 4);
    let _ = fs::remove_dir_all(&dir);

    // Empty metadata/tensor file round-trips.
    let empty = GgufFile::new();
    let empty_bytes = empty.to_bytes().unwrap();
    let empty_back = GgufFile::from_bytes(&empty_bytes).unwrap();
    assert!(empty_back.metadata.is_empty() && empty_back.tensors.is_empty());

    // Writer validation.
    let mut bad = GgufFile::new();
    bad.tensors
        .push(("".to_string(), Tensor::zeros(&[2], DType::F32)));
    assert!(bad.to_bytes().is_err());
    let mut bad = GgufFile::new();
    bad.tensors
        .push(("x".to_string(), Tensor::zeros(&[2], DType::F32)));
    bad.tensors
        .push(("x".to_string(), Tensor::zeros(&[2], DType::F32)));
    assert!(bad.to_bytes().is_err());
    let mut bad = GgufFile::new();
    bad.set_meta("dup", GgufValue::U32(1));
    bad.metadata.push(("dup".to_string(), GgufValue::U32(2)));
    assert!(bad.to_bytes().is_err());
    let mut bad = GgufFile::new();
    bad.set_meta("", GgufValue::U32(1));
    assert!(bad.to_bytes().is_err());
    // Integer/bool tensors are not representable by the writer.
    for dt in [DType::I32, DType::I64, DType::Bool, DType::U8] {
        let mut bad = GgufFile::new();
        bad.tensors.push(("x".to_string(), Tensor::zeros(&[2], dt)));
        assert!(
            bad.to_bytes().is_err(),
            "dtype {} must be rejected by writer",
            dt.name()
        );
    }
    // Scalars (0-d) and > 8 dims are rejected by the writer.
    let mut bad = GgufFile::new();
    bad.tensors.push((
        "s".to_string(),
        Tensor::from_slice_f32(&[], &[1.0]).unwrap(),
    ));
    assert!(bad.to_bytes().is_err());
    let mut bad = GgufFile::new();
    bad.tensors.push((
        "nine".to_string(),
        Tensor::zeros(&[1, 1, 1, 1, 1, 1, 1, 1, 1], DType::F32),
    ));
    assert!(bad.to_bytes().is_err());
    // Mixed-type and nested metadata arrays are rejected by the writer.
    let mut bad = GgufFile::new();
    bad.set_meta(
        "mixed",
        GgufValue::Array(vec![GgufValue::U32(1), GgufValue::U64(2)]),
    );
    assert!(bad.to_bytes().is_err());
    let mut bad = GgufFile::new();
    bad.set_meta(
        "nested",
        GgufValue::Array(vec![GgufValue::Array(vec![GgufValue::U32(1)])]),
    );
    assert!(bad.to_bytes().is_err());
}

#[test]
fn gguf_wire_layout_dim_reversal_alignment_and_q8_0_reading() {
    // Hand-check the GGML dimension order: shape [2, 3] must be written as
    // dims (3, 2) because GGML stores the fastest-varying dimension first.
    let mut g = GgufFile::new();
    let data: Vec<f32> = (1..=6).map(|i| i as f32).collect();
    g.tensors.push((
        "t".to_string(),
        Tensor::from_slice_f32(&[2, 3], &data).unwrap(),
    ));
    let bytes = g.to_bytes().unwrap();
    // Fixed header layout with no metadata:
    // 0..4 magic, 4..8 version, 8..16 tensor count, 16..24 kv count,
    // 24..32 name length, 32..33 name "t", 33..37 ndims, 37..53 dims, 53..57 type, 57..65 offset.
    assert_eq!(u64::from_le_bytes(bytes[24..32].try_into().unwrap()), 1);
    assert_eq!(&bytes[32..33], b"t");
    assert_eq!(u32::from_le_bytes(bytes[33..37].try_into().unwrap()), 2);
    assert_eq!(
        u64::from_le_bytes(bytes[37..45].try_into().unwrap()),
        3,
        "ne[0] is the last shape dim"
    );
    assert_eq!(
        u64::from_le_bytes(bytes[45..53].try_into().unwrap()),
        2,
        "ne[1] is the first shape dim"
    );
    assert_eq!(
        u32::from_le_bytes(bytes[53..57].try_into().unwrap()),
        0,
        "F32 type id"
    );
    assert_eq!(
        u64::from_le_bytes(bytes[57..65].try_into().unwrap()),
        0,
        "first offset is 0"
    );
    // Header is 65 bytes; data starts at align_up(65, 32) = 96, the 24-byte
    // payload is padded to a multiple of 32 -> 128 total.
    assert_eq!(bytes.len(), 96 + 32);
    assert_eq!(&bytes[96..100], &1.0f32.to_le_bytes());
    assert_eq!(&bytes[116..120], &6.0f32.to_le_bytes());
    let back = GgufFile::from_bytes(&bytes).unwrap();
    assert_eq!(back.get_tensor("t").unwrap().shape(), &[2, 3]);
    assert_eq!(back.get_tensor("t").unwrap().to_vec_f32(), data);

    // Custom alignment 64: header data section and each tensor offset are
    // multiples of 64.
    let mut g = GgufFile::new();
    g.set_meta("general.alignment", GgufValue::U32(64));
    let first = Tensor::from_slice_f32(&[2], &[1234.5, -77.25]).unwrap();
    let second = Tensor::from_slice_f32(&[1], &[7.25]).unwrap(); // 0x40E80000
    g.tensors.push(("first".to_string(), first.clone()));
    g.tensors.push(("second".to_string(), second.clone()));
    let bytes = g.to_bytes().unwrap();
    let needle = 7.25f32.to_le_bytes();
    let pos = bytes
        .windows(4)
        .position(|w| w == needle)
        .expect("second tensor payload present");
    assert_eq!(
        pos % 64,
        0,
        "tensor payload must be aligned to 64, found at {}",
        pos
    );
    let first_pos = bytes
        .windows(4)
        .position(|w| w == 1234.5f32.to_le_bytes())
        .unwrap();
    assert_eq!(first_pos % 64, 0);
    // 8 bytes of payload padded to 64 bytes between the two tensors.
    assert_eq!(pos - first_pos, 64);
    let back = GgufFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        back.get_tensor("first").unwrap().to_vec_f32(),
        first.to_vec_f32()
    );
    assert_eq!(
        back.get_tensor("second").unwrap().to_vec_f32(),
        second.to_vec_f32()
    );

    // Invalid alignment metadata is rejected by both writer and reader.
    for bad in [
        GgufValue::U32(0),
        GgufValue::U32(3),
        GgufValue::U32(48),
        GgufValue::U64(2 * 1024 * 1024),
        GgufValue::Str("64".to_string()),
    ] {
        let mut g = GgufFile::new();
        g.set_meta("general.alignment", bad);
        g.tensors.push((
            "x".to_string(),
            Tensor::from_slice_f32(&[1], &[1.0]).unwrap(),
        ));
        let res = g.to_bytes();
        assert!(
            res.is_err(),
            "writer must reject invalid alignment metadata"
        );
    }
    // Reader rejects alignment 3 in the wire format.
    let bad_align = raw_gguf(
        3,
        &[("general.alignment", 4, 3u32.to_le_bytes().to_vec())],
        &[("x", &[1], 0, 0)],
        &1.0f32.to_le_bytes(),
        32,
    );
    assert!(GgufFile::from_bytes(&bad_align).is_err());
    let bad_align_ty = raw_gguf(
        3,
        &[("general.alignment", 8, gguf_string_bytes("64"))],
        &[("x", &[1], 0, 0)],
        &1.0f32.to_le_bytes(),
        32,
    );
    assert!(GgufFile::from_bytes(&bad_align_ty).is_err());

    // Q8_0 reader path: hand-built file containing a Q8_0 tensor of 32 values.
    let vals: Vec<f32> = (0..32).map(|i| ((i as f32) - 16.0) * 0.37).collect();
    let src = Tensor::from_slice_f32(&[32], &vals).unwrap();
    let qbytes = quantize_q8_0(&src).unwrap();
    assert_eq!(qbytes.len(), 34);
    let qgguf = raw_gguf(3, &[], &[("q", &[32], 8, 0)], &qbytes, 32);
    let qfile = GgufFile::from_bytes(&qgguf).unwrap();
    let qt = qfile.get_tensor("q").unwrap();
    assert_eq!(qt.shape(), &[32]);
    assert_eq!(qt.dtype(), DType::F32);
    let dq = dequantize_q8_0(&qbytes, &[32]).unwrap();
    assert_eq!(qt.to_vec_f32(), dq.to_vec_f32());
    let amax = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    for (got, orig) in qt.to_vec_f32().iter().zip(vals.iter()) {
        assert!(
            (got - orig).abs() <= amax * 0.01 + 1e-4,
            "Q8_0 error too large: {} vs {}",
            got,
            orig
        );
    }
    // add_quantized_q8_0 writes a readable F32 tensor with the same values.
    let mut g = GgufFile::new();
    g.add_quantized_q8_0("w", &src).unwrap();
    let back = GgufFile::from_bytes(&g.to_bytes().unwrap()).unwrap();
    assert_eq!(back.get_tensor("w").unwrap().to_vec_f32(), dq.to_vec_f32());
}

#[test]
fn gguf_rejects_malformed_and_hostile_files() {
    let mut g = GgufFile::new();
    g.tensors.push((
        "x".to_string(),
        Tensor::from_slice_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap(),
    ));
    let valid = g.to_bytes().unwrap();
    let err = |bytes: &[u8], what: &str| {
        let res = GgufFile::from_bytes(bytes);
        assert!(res.is_err(), "expected GGUF error: {}", what);
        assert!(
            matches!(res.unwrap_err(), NnError::Format(_)),
            "{}: expected Format error",
            what
        );
    };
    err(&[], "empty input");
    err(&valid[..10], "short header");
    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 0xff;
    err(&bad_magic, "bad magic");
    for v in [0u32, 1, 4, 999] {
        let mut b = valid.clone();
        b[4..8].copy_from_slice(&v.to_le_bytes());
        err(&b, &format!("unsupported version {}", v));
    }
    // GGUF v2 is accepted.
    let v2 = raw_gguf(
        2,
        &[],
        &[("x", &[2], 0, 0)],
        &[1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat(),
        32,
    );
    assert!(GgufFile::from_bytes(&v2).is_ok());

    // Implausible counts.
    let mut huge = valid[..24].to_vec();
    huge[8..16].copy_from_slice(&2_000_000u64.to_le_bytes());
    err(&huge, "tensor count too large");
    let mut huge_kv = valid[..24].to_vec();
    huge_kv[16..24].copy_from_slice(&2_000_000u64.to_le_bytes());
    err(&huge_kv, "metadata count too large");

    // Truncated payload: the 16-byte payload sits at 96..112 (data start
    // align_up(65, 32) = 96), so a file cut to 111 bytes loses data even
    // though padding bytes after the payload are optional.
    assert_eq!(valid.len(), 128);
    err(&valid[..111], "truncated tensor data");
    // Truncated before the data section begins: header only.
    let header_only = raw_gguf(3, &[], &[("x", &[2], 0, 0)], &[], 32);
    err(&header_only, "file ends before data section");

    // Unsupported quantised GGML type (Q4_0 = 2).
    let q4 = raw_gguf(3, &[], &[("x", &[32], 2, 0)], &[0u8; 18], 32);
    err(&q4, "unsupported GGML type Q4_0");
    // Q8_0 with element count not divisible by 32.
    let q8_bad = raw_gguf(3, &[], &[("x", &[16], 8, 0)], &[0u8; 34], 32);
    err(&q8_bad, "Q8_0 block size mismatch");
    // Unknown GGML type id.
    let unknown = raw_gguf(3, &[], &[("x", &[4], 99, 0)], &[0u8; 16], 32);
    err(&unknown, "unknown GGML type");

    // Zero or too many dimensions.
    let zero_dims = raw_gguf(3, &[], &[("x", &[], 0, 0)], &[0u8; 4], 32);
    // The hand builder writes ndims = dims.len() = 0 -> invalid.
    err(&zero_dims, "zero dimensions");
    let nine_dims = raw_gguf(
        3,
        &[],
        &[("x", &[1, 1, 1, 1, 1, 1, 1, 1, 1], 0, 0)],
        &[0u8; 4],
        32,
    );
    err(&nine_dims, "nine dimensions");

    // Unaligned second tensor offset.
    let unaligned = raw_gguf(
        3,
        &[],
        &[("a", &[1], 0, 0), ("b", &[1], 0, 4)],
        &[0u8; 64],
        32,
    );
    err(&unaligned, "unaligned tensor offset");
    // Overlapping tensor ranges.
    let overlap = raw_gguf(
        3,
        &[],
        &[("a", &[2], 0, 0), ("b", &[2], 0, 0)],
        &[0u8; 64],
        32,
    );
    err(&overlap, "overlapping tensors");
    // Duplicate tensor names.
    let dup_t = raw_gguf(
        3,
        &[],
        &[("a", &[1], 0, 0), ("a", &[1], 0, 32)],
        &[0u8; 64],
        32,
    );
    err(&dup_t, "duplicate tensor names");
    // Duplicate metadata key.
    let dup_kv = raw_gguf(
        3,
        &[
            ("a", 6, 0.0f32.to_le_bytes().to_vec()),
            ("a", 6, 1.0f32.to_le_bytes().to_vec()),
        ],
        &[("x", &[1], 0, 0)],
        &[0u8; 32],
        32,
    );
    err(&dup_kv, "duplicate metadata key");
    // Unknown metadata value type.
    let bad_meta_ty = raw_gguf(
        3,
        &[("a", 77, vec![])],
        &[("x", &[1], 0, 0)],
        &[0u8; 32],
        32,
    );
    err(&bad_meta_ty, "unknown metadata type");
    // Invalid bool byte.
    let bad_bool = raw_gguf(
        3,
        &[("a", 7, vec![2u8])],
        &[("x", &[1], 0, 0)],
        &[0u8; 32],
        32,
    );
    err(&bad_bool, "invalid bool metadata byte");
    // Nested array metadata.
    let mut nested_body = 9u32.to_le_bytes().to_vec();
    nested_body.extend_from_slice(&1u64.to_le_bytes());
    nested_body.extend_from_slice(&4u32.to_le_bytes());
    nested_body.extend_from_slice(&7u32.to_le_bytes());
    let nested = raw_gguf(
        3,
        &[("a", 9, nested_body)],
        &[("x", &[1], 0, 0)],
        &[0u8; 32],
        32,
    );
    err(&nested, "nested metadata array");
    // Invalid UTF-8 in a metadata string.
    let bad_utf8 = raw_gguf(
        3,
        &[("a", 8, vec![1, 0, 0, 0, 0, 0, 0, 0, 0xff])],
        &[("x", &[1], 0, 0)],
        &[0u8; 32],
        32,
    );
    err(&bad_utf8, "invalid UTF-8 string");

    // Q8_0 helpers validate their inputs.
    let odd = Tensor::from_slice_f32(&[31], &vec![0.5f32; 31]).unwrap();
    assert!(quantize_q8_0(&odd).is_err());
    assert!(dequantize_q8_0(&[0u8; 34], &[31]).is_err());
    assert!(
        dequantize_q8_0(&[0u8; 10], &[32]).is_err(),
        "truncated Q8_0 payload"
    );
    // All-zero block dequantises to zeros without NaN.
    let zeros = dequantize_q8_0(
        &quantize_q8_0(&Tensor::zeros(&[32], DType::F32)).unwrap(),
        &[32],
    )
    .unwrap();
    assert!(zeros.to_vec_f32().iter().all(|&v| v == 0.0));
}

// ===========================================================================
// ONNX
// ===========================================================================

fn run_graph(
    inputs: Vec<(&str, Vec<i64>)>,
    outputs: Vec<(&str, Vec<i64>)>,
    initializers: Vec<(&str, Tensor)>,
    nodes: Vec<OnnxNode>,
    feeds: &[(&str, Tensor)],
) -> Result<Vec<(String, Tensor)>> {
    let model = OnnxModel {
        ir_version: 7,
        opset_version: 17,
        producer: "nyxo-test".to_string(),
        graph_name: "g".to_string(),
        inputs: inputs
            .into_iter()
            .map(|(n, s)| (n.to_string(), Some(s)))
            .collect(),
        outputs: outputs
            .into_iter()
            .map(|(n, s)| (n.to_string(), Some(s)))
            .collect(),
        initializers: initializers
            .into_iter()
            .map(|(n, t)| (n.to_string(), t))
            .collect(),
        nodes,
    };
    let bytes = model.to_bytes()?;
    let reloaded = OnnxModel::from_bytes(&bytes)?;
    let owned: Vec<(String, Tensor)> = feeds
        .iter()
        .map(|(n, t)| (n.to_string(), t.clone()))
        .collect();
    let direct = model.execute(&owned)?;
    let round = reloaded.execute(&owned)?;
    assert_eq!(direct.len(), round.len());
    for ((na, ta), (nb, tb)) in direct.iter().zip(round.iter()) {
        assert_eq!(na, nb);
        assert_eq!(ta.shape(), tb.shape());
        assert_close(
            &ta.contiguous().to_vec_f64(),
            &tb.contiguous().to_vec_f64(),
            0.0,
            "serialize/parse/direct execution must agree bit-exactly",
        );
    }
    Ok(direct)
}

fn matmul_ref(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0;
            for p in 0..k {
                s += a[i * k + p] * b[p * n + j];
            }
            out[i * n + j] = s;
        }
    }
    out
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn onnx_mlp_export_import_execute_matches_manual_reference() {
    let w1 = Tensor::from_slice_f32(
        &[4, 3],
        &[
            0.2, -0.1, 0.3, //
            0.4, 0.5, -0.2, //
            -0.3, 0.2, 0.1, //
            0.6, -0.4, 0.25,
        ],
    )
    .unwrap();
    let b1 = Tensor::from_slice_f32(&[4], &[0.1, -0.2, 0.05, 0.3]).unwrap();
    let w2 =
        Tensor::from_slice_f32(&[2, 4], &[0.5, -0.25, 0.75, 0.1, -0.6, 0.3, 0.2, -0.15]).unwrap();
    let model = OnnxModel::mlp(
        "input",
        3,
        &[(w1.clone(), Some(b1.clone())), (w2.clone(), None)],
        &["Relu"],
    )
    .unwrap();
    assert_eq!(model.ir_version, 7);
    assert_eq!(model.opset_version, 17);
    assert_eq!(model.inputs, vec![("input".to_string(), Some(vec![-1, 3]))]);
    assert_eq!(
        model.outputs,
        vec![("output".to_string(), Some(vec![-1, 2]))]
    );
    let ops: Vec<&str> = model.nodes.iter().map(|n| n.op_type.as_str()).collect();
    assert_eq!(ops, vec!["Gemm", "Relu", "Gemm"]);
    let init_names: Vec<&str> = model.initializers.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        init_names,
        vec!["layer0.weight", "layer0.bias", "layer1.weight"]
    );
    model.validate().unwrap();

    // Save/load through a file.
    let dir = temp_dir("onnx");
    let path = dir.join("model.onnx");
    model.save(&path).unwrap();
    let loaded = OnnxModel::load(&path).unwrap();
    assert_eq!(loaded.nodes.len(), 3);
    assert_eq!(loaded.graph_name, "nyxo_mlp");
    let _ = fs::remove_dir_all(&dir);

    let w1v: Vec<f64> = w1.to_vec_f64();
    let b1v: Vec<f64> = b1.to_vec_f64();
    let w2v: Vec<f64> = w2.to_vec_f64();
    let w1t = transpose2(&w1v, 4, 3); // [3,4]
    let w2t = transpose2(&w2v, 2, 4); // [4,2]
    let w2t_expected = {
        // y = h @ w2^T where h is [B,4]: equivalent to h [B,4] * w2t [4,2]
        let mut m = vec![0.0; 4 * 2];
        for p in 0..4 {
            for j in 0..2 {
                m[p * 2 + j] = w2v[j * 4 + p];
            }
        }
        m
    };
    let _ = w2t;
    for batch in [1usize, 2, 5] {
        let xv: Vec<f64> = (0..batch * 3).map(|i| ((i as f64) * 0.37).sin()).collect();
        let x = Tensor::from_slice_with_dtype(&[batch, 3], &xv, DType::F32).unwrap();
        let out = loaded.execute(&[("input".to_string(), x.clone())]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "output");
        assert_eq!(out[0].1.shape(), &[batch, 2]);
        // Manual reference: relu(x @ w1^T + b1) @ w2^T in f64 using the
        // exact F32 values that were stored as initializers (w1v etc.).
        let x32: Vec<f64> = x.to_vec_f32().iter().map(|&v| v as f64).collect();
        let mm1 = matmul_ref(&x32, &w1t, batch, 3, 4);
        let mut h = vec![0.0; batch * 4];
        for i in 0..batch {
            for j in 0..4 {
                h[i * 4 + j] = (mm1[i * 4 + j] + b1v[j]).max(0.0);
            }
        }
        let mm2 = matmul_ref(&h, &w2t_expected, batch, 4, 2);
        assert_close(&out[0].1.to_vec_f64(), &mm2, 1e-4, "onnx mlp vs manual");

        // And against the tensor engine's own Linear-style math.
        let t = nyx_tensor::ops::matmul(&x, &w1.t().unwrap()).unwrap();
        let t = nyx_tensor::ops::add(&t, &b1).unwrap();
        let t = nyx_tensor::nn_ops::relu(&t).unwrap();
        let t = nyx_tensor::ops::matmul(&t, &w2.t().unwrap()).unwrap();
        assert_close(
            &out[0].1.to_vec_f64(),
            &t.to_vec_f64(),
            1e-4,
            "onnx mlp vs tensor ops",
        );
    }

    // Deeper model with no biases and mixed activations.
    let l1 = Tensor::from_slice_f32(&[3, 2], &[0.1, 0.2, -0.3, 0.4, 0.5, -0.6]).unwrap();
    let l2 = Tensor::from_slice_f32(&[2, 3], &[0.2, -0.1, 0.3, 0.4, 0.5, -0.2]).unwrap();
    let deep = OnnxModel::mlp(
        "x",
        2,
        &[(l1.clone(), None), (l2.clone(), None)],
        &["Tanh", "Sigmoid"],
    )
    .unwrap();
    let ops: Vec<&str> = deep.nodes.iter().map(|n| n.op_type.as_str()).collect();
    assert_eq!(ops, vec!["Gemm", "Tanh", "Gemm", "Sigmoid"]);
    let xv = vec![0.5, -1.0];
    let out = deep
        .execute(&[(
            "x".to_string(),
            Tensor::from_slice_f32(&[1, 2], &xv).unwrap(),
        )])
        .unwrap();
    let x32: Vec<f64> = xv.iter().map(|&v| v as f32 as f64).collect();
    let l1v = l1.to_vec_f64();
    let l2v = l2.to_vec_f64();
    let h0 = matmul_ref(&x32, &transpose2(&l1v, 3, 2), 1, 2, 3);
    let h1: Vec<f64> = h0.iter().map(|&v| v.tanh()).collect();
    let h2 = matmul_ref(&h1, &transpose2(&l2v, 2, 3), 1, 3, 2);
    let h3: Vec<f64> = h2.iter().map(|&v| sigmoid(v)).collect();
    assert_close(&out[0].1.to_vec_f64(), &h3, 1e-5, "onnx deep mlp");

    // Builder validation errors.
    assert!(OnnxModel::mlp("x", 3, &[], &[]).is_err());
    assert!(OnnxModel::mlp("x", 3, &[(Tensor::zeros(&[4], DType::F32), None)], &[]).is_err());
    assert!(OnnxModel::mlp("x", 3, &[(Tensor::zeros(&[4, 5], DType::F32), None)], &[]).is_err());
    assert!(OnnxModel::mlp(
        "x",
        3,
        &[(w1.clone(), Some(Tensor::zeros(&[3], DType::F32)))],
        &[]
    )
    .is_err());
    assert!(OnnxModel::mlp("x", 3, &[(w1.clone(), Some(b1.clone()))], &["Swish"]).is_err());
}

fn transpose2(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    out
}

#[test]
fn onnx_elementwise_unary_and_softmax_ops() {
    let x = Tensor::from_slice_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = Tensor::from_slice_f32(&[2, 2], &[2.0, 0.5, 1.5, -2.0]).unwrap();
    let xv = x.to_vec_f64();
    let yv = y.to_vec_f64();
    let cases: Vec<(&str, Vec<f64>)> = vec![
        ("Add", xv.iter().zip(&yv).map(|(a, b)| a + b).collect()),
        ("Sub", xv.iter().zip(&yv).map(|(a, b)| a - b).collect()),
        ("Mul", xv.iter().zip(&yv).map(|(a, b)| a * b).collect()),
        ("Div", xv.iter().zip(&yv).map(|(a, b)| a / b).collect()),
    ];
    for (op, expected) in cases {
        let out = run_graph(
            vec![("x", vec![2, 2])],
            vec![("out", vec![2, 2])],
            vec![("y", y.clone())],
            vec![OnnxNode::new(op, "n", &["x", "y"], &["out"])],
            &[("x", x.clone())],
        )
        .unwrap();
        assert_close(&out[0].1.to_vec_f64(), &expected, 1e-6, op);
    }

    // Broadcasting inside Add: [2,2] + [2] (row bias).
    let bias = Tensor::from_slice_f32(&[2], &[10.0, 20.0]).unwrap();
    let out = run_graph(
        vec![("x", vec![2, 2])],
        vec![("out", vec![2, 2])],
        vec![("b", bias)],
        vec![OnnxNode::new("Add", "n", &["x", "b"], &["out"])],
        &[("x", x.clone())],
    )
    .unwrap();
    assert_close(
        &out[0].1.to_vec_f64(),
        &[11.0, 22.0, 13.0, 24.0],
        1e-6,
        "Add broadcast",
    );

    // Unary ops.
    let ux = Tensor::from_slice_f32(&[5], &[-1.0, 0.0, 1.0, 2.0, -3.0]).unwrap();
    let u = ux.to_vec_f64();
    let unary: Vec<(&str, Vec<f64>)> = vec![
        ("Relu", u.iter().map(|&v| v.max(0.0)).collect()),
        ("Sigmoid", u.iter().map(|&v| sigmoid(v)).collect()),
        ("Tanh", u.iter().map(|&v| v.tanh()).collect()),
    ];
    for (op, expected) in unary {
        let out = run_graph(
            vec![("x", vec![5])],
            vec![("out", vec![5])],
            vec![],
            vec![OnnxNode::new(op, "n", &["x"], &["out"])],
            &[("x", ux.clone())],
        )
        .unwrap();
        assert_close(&out[0].1.to_vec_f64(), &expected, 1e-6, op);
    }

    // Softmax along the default axis (-1) and along axis 0.
    let sx = Tensor::from_slice_f32(&[2, 3], &[1.0, 2.0, 3.0, -1.0, 0.0, 1.5]).unwrap();
    let softmax_rows = |data: &[f64], cols: usize| -> Vec<f64> {
        let mut out = vec![0.0; data.len()];
        for r in 0..data.len() / cols {
            let row = &data[r * cols..(r + 1) * cols];
            let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|v| (v - m).exp()).collect();
            let s: f64 = exps.iter().sum();
            for c in 0..cols {
                out[r * cols + c] = exps[c] / s;
            }
        }
        out
    };
    let sv = sx.to_vec_f64();
    for (node, expected) in [
        (
            OnnxNode::new("Softmax", "sm", &["x"], &["out"]),
            softmax_rows(&sv, 3),
        ),
        (
            OnnxNode::new("Softmax", "sm", &["x"], &["out"]).attr("axis", OnnxAttr::Int(0)),
            softmax_rows(&transpose2(&sv, 2, 3), 2)
                .into_iter()
                .enumerate()
                .fold(vec![0.0; 6], |mut acc, (i, v)| {
                    // Index i is in transposed layout [col][row] -> original [row][col].
                    let col = i / 2;
                    let row = i % 2;
                    acc[row * 3 + col] = v;
                    acc
                }),
        ),
    ] {
        let out = run_graph(
            vec![("x", vec![2, 3])],
            vec![("out", vec![2, 3])],
            vec![],
            vec![node],
            &[("x", sx.clone())],
        )
        .unwrap();
        assert_close(&out[0].1.to_vec_f64(), &expected, 1e-6, "Softmax");
    }
}

#[test]
fn onnx_reshape_transpose_and_constant_ops() {
    // Reshape with a Constant int64 shape [-1, 4] on 12 elements -> [3, 4].
    let x =
        Tensor::from_slice_f32(&[2, 6], &(0..12).map(|i| i as f32).collect::<Vec<_>>()).unwrap();
    let shape_const = Tensor::from_slice_i64(&[2], &[-1, 4]).unwrap();
    let out = run_graph(
        vec![("x", vec![2, 6])],
        vec![("out", vec![3, 4])],
        vec![],
        vec![
            OnnxNode::new("Constant", "shape", &[], &["shape"])
                .attr("value", OnnxAttr::Tensor(shape_const)),
            OnnxNode::new("Reshape", "reshape", &["x", "shape"], &["out"]),
        ],
        &[("x", x.clone())],
    )
    .unwrap();
    assert_eq!(out[0].1.shape(), &[3, 4]);
    assert_eq!(out[0].1.to_vec_f64(), x.to_vec_f64());

    // Constant value_ints shape [2] -> reshape [12] to [2, 6] via value_ints.
    let flat =
        Tensor::from_slice_f32(&[12], &(0..12).map(|i| i as f32).collect::<Vec<_>>()).unwrap();
    let out = run_graph(
        vec![("x", vec![12])],
        vec![("out", vec![2, 6])],
        vec![],
        vec![
            OnnxNode::new("Constant", "shape", &[], &["shape"])
                .attr("value_ints", OnnxAttr::Ints(vec![2, 6])),
            OnnxNode::new("Reshape", "reshape", &["x", "shape"], &["out"]),
        ],
        &[("x", flat.clone())],
    )
    .unwrap();
    assert_eq!(out[0].1.shape(), &[2, 6]);
    assert_eq!(out[0].1.to_vec_f64(), flat.to_vec_f64());

    // Reshape dim 0 copies the corresponding input dim when allowzero = 0.
    let out = run_graph(
        vec![("x", vec![2, 6])],
        vec![("out", vec![2, 6])],
        vec![],
        vec![
            OnnxNode::new("Constant", "shape", &[], &["shape"])
                .attr("value_ints", OnnxAttr::Ints(vec![0, 6])),
            OnnxNode::new("Reshape", "reshape", &["x", "shape"], &["out"]),
        ],
        &[("x", x.clone())],
    )
    .unwrap();
    assert_eq!(out[0].1.shape(), &[2, 6]);

    // Reshape error paths.
    let reshape_err = |shape_vals: Vec<i64>| -> Result<Vec<(String, Tensor)>> {
        run_graph(
            vec![("x", vec![12])],
            vec![("out", vec![4])],
            vec![],
            vec![
                OnnxNode::new("Constant", "shape", &[], &["shape"])
                    .attr("value_ints", OnnxAttr::Ints(shape_vals)),
                OnnxNode::new("Reshape", "reshape", &["x", "shape"], &["out"]),
            ],
            &[("x", flat.clone())],
        )
    };
    assert!(
        reshape_err(vec![-1, 5]).is_err(),
        "cannot infer -1 for 12 elements"
    );
    assert!(reshape_err(vec![3, 5]).is_err(), "12 != 15 elements");
    assert!(reshape_err(vec![-1, -1]).is_err(), "two inferred dims");
    assert!(reshape_err(vec![2, 0]).is_err(), "0 dim beyond input rank");
    assert!(reshape_err(vec![-2, 6]).is_err(), "unknown negative dim");
    // Float shape input is rejected.
    let float_shape = run_graph(
        vec![("x", vec![12])],
        vec![("out", vec![4])],
        vec![("shape", Tensor::from_slice_f32(&[2], &[-1.0, 3.0]).unwrap())],
        vec![OnnxNode::new(
            "Reshape",
            "reshape",
            &["x", "shape"],
            &["out"],
        )],
        &[("x", flat.clone())],
    );
    assert!(float_shape.is_err());

    // Transpose with explicit perm [2,0,1] on [2,2,3].
    let t3 =
        Tensor::from_slice_f32(&[2, 2, 3], &(0..12).map(|i| i as f32).collect::<Vec<_>>()).unwrap();
    let tv = t3.to_vec_f64();
    let idx = |i: usize, j: usize, k: usize| i * 6 + j * 3 + k;
    // perm [2,0,1]: out[k, i, j] = in[i, j, k], output shape [3,2,2].
    let mut expected = vec![0.0; 12];
    for k in 0..3 {
        for i in 0..2 {
            for j in 0..2 {
                expected[k * 4 + i * 2 + j] = tv[idx(i, j, k)];
            }
        }
    }
    let out = run_graph(
        vec![("x", vec![2, 2, 3])],
        vec![("out", vec![3, 2, 2])],
        vec![],
        vec![OnnxNode::new("Transpose", "tr", &["x"], &["out"])
            .attr("perm", OnnxAttr::Ints(vec![2, 0, 1]))],
        &[("x", t3.clone())],
    )
    .unwrap();
    assert_eq!(out[0].1.shape(), &[3, 2, 2]);
    assert_close(&out[0].1.to_vec_f64(), &expected, 0.0, "Transpose perm");

    // Transpose without perm reverses all axes: out[k, j, i] = in[i, j, k].
    let mut expected_rev = vec![0.0; 12];
    for k in 0..3 {
        for j in 0..2 {
            for i in 0..2 {
                expected_rev[k * 4 + j * 2 + i] = tv[idx(i, j, k)];
            }
        }
    }
    let out = run_graph(
        vec![("x", vec![2, 2, 3])],
        vec![("out", vec![3, 2, 2])],
        vec![],
        vec![OnnxNode::new("Transpose", "tr", &["x"], &["out"])],
        &[("x", t3.clone())],
    )
    .unwrap();
    assert_eq!(out[0].1.shape(), &[3, 2, 2]);
    assert_close(
        &out[0].1.to_vec_f64(),
        &expected_rev,
        0.0,
        "Transpose default",
    );

    // Transpose runtime errors: wrong perm length / out-of-range entry.
    let bad_len = run_graph(
        vec![("x", vec![2, 2, 3])],
        vec![("out", vec![3, 2, 2])],
        vec![],
        vec![OnnxNode::new("Transpose", "tr", &["x"], &["out"])
            .attr("perm", OnnxAttr::Ints(vec![0, 1]))],
        &[("x", t3.clone())],
    );
    assert!(bad_len.is_err());
    let bad_entry = run_graph(
        vec![("x", vec![2, 2, 3])],
        vec![("out", vec![3, 2, 2])],
        vec![],
        vec![OnnxNode::new("Transpose", "tr", &["x"], &["out"])
            .attr("perm", OnnxAttr::Ints(vec![0, 1, 5]))],
        &[("x", t3.clone())],
    );
    assert!(bad_entry.is_err());

    // Constant variants: value tensor, value_float, value_int.
    let scalar_f =
        OnnxNode::new("Constant", "c", &[], &["c"]).attr("value_float", OnnxAttr::Float(2.5));
    let out = run_graph(
        vec![("x", vec![2])],
        vec![("out", vec![2])],
        vec![],
        vec![scalar_f, OnnxNode::new("Add", "add", &["x", "c"], &["out"])],
        &[("x", Tensor::from_slice_f32(&[2], &[1.0, -1.0]).unwrap())],
    )
    .unwrap();
    assert_close(
        &out[0].1.to_vec_f64(),
        &[3.5, 1.5],
        1e-6,
        "Constant value_float",
    );

    let scalar_i = OnnxNode::new("Constant", "c", &[], &["c"]).attr("value_int", OnnxAttr::Int(7));
    let out = run_graph(
        vec![("x", vec![2])],
        vec![("out", vec![2])],
        vec![],
        vec![scalar_i, OnnxNode::new("Add", "add", &["x", "c"], &["out"])],
        &[("x", Tensor::from_slice_f32(&[2], &[1.0, -1.0]).unwrap())],
    )
    .unwrap();
    assert_close(
        &out[0].1.to_vec_f64(),
        &[8.0, 6.0],
        1e-6,
        "Constant value_int",
    );

    let vec_f = OnnxNode::new("Constant", "c", &[], &["c"])
        .attr("value_floats", OnnxAttr::Floats(vec![1.0, 2.0]));
    let out = run_graph(
        vec![("x", vec![2])],
        vec![("out", vec![2])],
        vec![],
        vec![vec_f, OnnxNode::new("Add", "add", &["x", "c"], &["out"])],
        &[("x", Tensor::from_slice_f32(&[2], &[10.0, 20.0]).unwrap())],
    )
    .unwrap();
    assert_close(
        &out[0].1.to_vec_f64(),
        &[11.0, 22.0],
        1e-6,
        "Constant value_floats",
    );

    // Constant tensor containing F64 values is preserved as F64.
    let c64 = Tensor::from_slice_f64(&[2], &[0.1, 0.2]).unwrap();
    let out = run_graph(
        vec![("x", vec![2])],
        vec![("out", vec![2])],
        vec![],
        vec![
            OnnxNode::new("Constant", "c", &[], &["c"])
                .attr("value", OnnxAttr::Tensor(c64.clone())),
            OnnxNode::new("Add", "add", &["x", "c"], &["out"]),
        ],
        &[("x", Tensor::from_slice_f64(&[2], &[1.0, 2.0]).unwrap())],
    )
    .unwrap();
    assert_eq!(out[0].1.dtype(), DType::F64);
    assert_eq!(out[0].1.to_vec_f64(), vec![1.1, 2.2]);

    // Constant without a value attribute fails at execution.
    let no_val = run_graph(
        vec![("x", vec![2])],
        vec![("out", vec![2])],
        vec![],
        vec![
            OnnxNode::new("Constant", "c", &[], &["c"]),
            OnnxNode::new("Add", "add", &["x", "c"], &["out"]),
        ],
        &[("x", Tensor::from_slice_f32(&[2], &[1.0, 2.0]).unwrap())],
    );
    assert!(no_val.is_err());
}

#[test]
fn onnx_validation_and_malformed_inputs() {
    let base = || OnnxModel {
        ir_version: 7,
        opset_version: 17,
        producer: "test".to_string(),
        graph_name: "g".to_string(),
        inputs: vec![("x".to_string(), Some(vec![-1, 2]))],
        outputs: vec![("out".to_string(), Some(vec![-1, 2]))],
        initializers: vec![("c".to_string(), Tensor::zeros(&[2], DType::F32))],
        nodes: vec![OnnxNode::new("Add", "add", &["x", "c"], &["out"])],
    };
    base().validate().unwrap();

    // Unsupported operator.
    let mut m = base();
    m.nodes = vec![OnnxNode::new("Conv", "conv", &["x", "c"], &["out"])];
    assert!(matches!(m.validate(), Err(NnError::Format(_))));
    // Unsupported attribute.
    let mut m = base();
    m.nodes = vec![OnnxNode::new("Relu", "r", &["x"], &["out"]).attr("alpha", OnnxAttr::Int(1))];
    assert!(m.validate().is_err());
    m.nodes =
        vec![OnnxNode::new("Relu", "r", &["x"], &["out"]).attr("value", OnnxAttr::Float(0.0))];
    assert!(m.validate().is_err());
    // Opset bounds (13..=21).
    for (opset, ok) in [(12, false), (13, true), (21, true), (22, false)] {
        let mut m = base();
        m.opset_version = opset;
        assert_eq!(m.validate().is_ok(), ok, "opset {}", opset);
        assert_eq!(m.to_bytes().is_ok(), ok, "opset {} to_bytes", opset);
    }
    // Undefined input.
    let mut m = base();
    m.nodes = vec![OnnxNode::new("Add", "add", &["x", "missing"], &["out"])];
    assert!(m.validate().is_err());
    // Duplicate output producer.
    let mut m = base();
    m.nodes.push(OnnxNode::new("Relu", "r", &["x"], &["out"]));
    assert!(m.validate().is_err());
    // Graph output not produced.
    let mut m = base();
    m.outputs.push(("ghost".to_string(), None));
    assert!(m.validate().is_err());
    // Duplicate initializer / graph input names; initializer colliding with input.
    let mut m = base();
    m.initializers
        .push(("c".to_string(), Tensor::zeros(&[2], DType::F32)));
    assert!(m.validate().is_err());
    let mut m = base();
    m.inputs.push(("x".to_string(), None));
    assert!(m.validate().is_err());
    // An initializer listed with the same name as a graph input is accepted
    // (legacy ONNX exports do this); the feed value wins at execution time.
    let mut m = base();
    m.initializers.push((
        "x".to_string(),
        Tensor::from_slice_f32(&[2], &[1.0, 1.0]).unwrap(),
    ));
    let fed = Tensor::from_slice_f32(&[1, 2], &[5.0, 6.0]).unwrap();
    let out = m.execute(&[("x".to_string(), fed)]).unwrap();
    assert_eq!(out[0].1.to_vec_f64(), vec![5.0, 6.0]);
    // Arity errors.
    let arity = |nodes: Vec<OnnxNode>| -> Result<()> {
        let mut m = base();
        m.nodes = nodes;
        m.validate()
    };
    assert!(arity(vec![OnnxNode::new("Add", "a", &["x"], &["out"])]).is_err());
    assert!(arity(vec![OnnxNode::new("Relu", "r", &["x", "c"], &["out"])]).is_err());
    assert!(arity(vec![OnnxNode::new("Gemm", "g", &["x"], &["out"])]).is_err());
    assert!(arity(vec![OnnxNode::new(
        "Gemm",
        "g",
        &["x", "c", "c", "c"],
        &["out"]
    )])
    .is_err());
    assert!(arity(vec![OnnxNode::new("Relu", "r", &["x"], &[])]).is_err());
    assert!(arity(vec![OnnxNode::new("Relu", "r", &["x"], &["out", "extra"])]).is_err());
    assert!(arity(vec![OnnxNode::new("Relu", "r", &["x"], &[""])]).is_err());
    // Unknown attribute on an otherwise valid node.
    let mut m = base();
    m.nodes
        .push(OnnxNode::new("Softmax", "s", &["x"], &["out"]).attr("axis", OnnxAttr::Float(1.0)));
    assert!(m
        .execute(&[("x".to_string(), Tensor::zeros(&[1, 2], DType::F32))])
        .is_err());

    // Execution feed validation.
    let m = base();
    let x = Tensor::zeros(&[1, 2], DType::F32);
    // Missing feed.
    assert!(m.execute(&[]).is_err());
    // Unknown feed name.
    assert!(m
        .execute(&[("x".to_string(), x.clone()), ("y".to_string(), x.clone())])
        .is_err());
    // Shape mismatch inside Add.
    let wrong = Tensor::zeros(&[1, 3], DType::F32);
    assert!(matches!(
        m.execute(&[("x".to_string(), wrong)]),
        Err(NnError::Shape(_)) | Err(NnError::Invalid(_))
    ));

    // Serialized bytes and malformed protobuf.
    let bytes = base().to_bytes().unwrap();
    assert_eq!(bytes[0], 0x08, "first field is ir_version varint");
    assert_eq!(bytes[1], 7);
    let mut bad_ir = bytes.clone();
    bad_ir[1] = 2; // ir_version 2 is below the supported 3..=10 range.
    assert!(OnnxModel::from_bytes(&bad_ir).is_err());
    let mut too_new = bytes.clone();
    too_new[1] = 11;
    assert!(OnnxModel::from_bytes(&too_new).is_err());
    // Evolving varint encoding of a larger IR value still works.
    let mut m = base();
    m.ir_version = 10;
    assert!(OnnxModel::from_bytes(&m.to_bytes().unwrap()).is_ok());
    // Missing graph (only ir_version field).
    assert!(OnnxModel::from_bytes(&[0x08, 7]).is_err());
    // Empty, garbage, truncated.
    assert!(OnnxModel::from_bytes(&[]).is_err());
    assert!(OnnxModel::from_bytes(&[0xff, 0xff, 0xff, 0xff]).is_err());
    assert!(OnnxModel::from_bytes(&[0x08]).is_err());
    assert!(OnnxModel::from_bytes(&bytes[..bytes.len() / 2]).is_err());
    assert!(OnnxModel::from_bytes(&bytes[..20]).is_err());
    // Trailing unknown fields are tolerated in protobuf, but a wrong wire type
    // for a known field must be an error.
    let mut bad_wire = bytes.clone();
    // Field 1 (ir_version) encoded with length-delimited wire type instead of varint.
    bad_wire[0] = 0x0a;
    assert!(OnnxModel::from_bytes(&bad_wire).is_err());
}
