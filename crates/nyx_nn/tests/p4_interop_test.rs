//! P4 interoperability tests driven by fixtures generated *independently* of
//! NYXO by `benchmarks/ai/interop_fixtures.py` (Python stdlib + NumPy only).
//!
//! The fixtures live in `crates/nyx_nn/tests/fixtures/p4/` and cover valid and
//! malformed Safetensors, GGUF, ONNX, HF `tokenizer.json`, HF `config.json` and
//! Hugging Face Llama-style checkpoint directories.  Expected values come from
//! `expected.json` files written by the Python generator; the tiny Llama logits
//! and greedy tokens come from an independent NumPy float32 forward pass.

use std::fs;
use std::path::{Path, PathBuf};

use nyx_json::Json;
use nyx_nn::formats::gguf::{GgufFile, GgufValue};
use nyx_nn::formats::onnx::OnnxModel;
use nyx_nn::formats::safetensors;
use nyx_nn::hf::{hf_to_nyxo_state_dict, nyxo_to_hf_state_dict};
use nyx_nn::tokenizer::Tokenizer;
use nyx_nn::transformer::{CausalLM, ModelConfig};
use nyx_nn::Module;
use nyx_tensor::{DType, Tensor};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/p4")
}

fn load_expected(dir: &str) -> Json {
    let path = fixtures().join(dir).join("expected.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "cannot read {}: {} (run benchmarks/ai/interop_fixtures.py)",
            path.display(),
            e
        )
    });
    Json::parse(&text).unwrap()
}

fn as_f64_any(v: &Json) -> Option<f64> {
    v.as_f64().or_else(|| v.as_i64().map(|i| i as f64))
}

fn f64_list(j: &Json) -> Vec<f64> {
    j.as_array()
        .unwrap()
        .iter()
        .map(|v| as_f64_any(v).unwrap())
        .collect()
}

fn i64_list(j: &Json) -> Vec<i64> {
    j.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect()
}

fn strings(j: &Json) -> Vec<String> {
    j.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f64], atol: f64, rtol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{}: length mismatch", what);
    let mut max_err = 0.0f64;
    let mut worst = 0usize;
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let a = *a as f64;
        let err = (a - e).abs();
        let tol = atol + rtol * e.abs().max(a.abs());
        if err / tol > max_err {
            max_err = err / tol;
            worst = i;
        }
        assert!(
            err <= tol,
            "{}: index {} actual {} expected {} err {} > tol {}",
            what,
            i,
            a,
            e,
            err,
            tol
        );
    }
    let _ = (max_err, worst);
}

fn expect_err<T>(res: nyx_nn::Result<T>, what: &str) -> String {
    match res {
        Ok(_) => panic!("{}: expected an error, got Ok", what),
        Err(e) => e.to_string(),
    }
}

// ===========================================================================
// Safetensors
// ===========================================================================

#[test]
fn safetensors_independent_fixtures_and_malformed() {
    let exp = load_expected("safetensors");
    let dir = fixtures().join("safetensors");
    let bytes = fs::read(dir.join(exp.get("valid_file").unwrap().as_str().unwrap())).unwrap();
    // The independent writer aligns the data section to 8 bytes.
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    assert_eq!((8 + hlen) % 8, 0);
    let parsed = safetensors::from_bytes(&bytes).unwrap();
    let names: Vec<&str> = parsed.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["a", "b", "c"], "header order preserved");
    let tensors = exp.get("tensors").unwrap();
    for (name, got) in &parsed {
        let e = tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing expected tensor {}", name));
        let shape: Vec<usize> = i64_list(e.get("shape").unwrap())
            .into_iter()
            .map(|v| v as usize)
            .collect();
        assert_eq!(got.shape(), shape.as_slice(), "shape of {}", name);
        let dtype = e.get("dtype").unwrap().as_str().unwrap();
        match dtype {
            "F32" => {
                assert_eq!(got.dtype(), DType::F32);
                let expected: Vec<f64> = f64_list(e.get("values").unwrap())
                    .into_iter()
                    .map(|v| v as f32 as f64)
                    .collect();
                let actual: Vec<f64> = got.to_vec_f32().into_iter().map(|v| v as f64).collect();
                assert_eq!(actual, expected, "bytes-exact F32 values of {}", name);
            }
            "I64" => {
                assert_eq!(got.dtype(), DType::I64);
                assert_eq!(got.to_vec_i64(), i64_list(e.get("values").unwrap()));
            }
            "F16" => {
                assert_eq!(got.dtype(), DType::F16);
                let expected: Vec<f32> = f64_list(e.get("values").unwrap())
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                assert_eq!(got.to_vec_f32(), expected, "F16 values of {}", name);
            }
            other => panic!("unexpected dtype in expected.json: {}", other),
        }
    }
    // Metadata from the independent writer is accepted (skipped as non-tensors).
    for bad in strings(exp.get("malformed").unwrap()) {
        let bytes = fs::read(dir.join("malformed").join(&bad)).unwrap();
        let msg = expect_err(safetensors::from_bytes(&bytes), &bad);
        assert!(
            !msg.is_empty(),
            "{}: error message should not be empty",
            bad
        );
    }
}

// ===========================================================================
// GGUF
// ===========================================================================

#[test]
fn gguf_independent_fixtures_metadata_tensors_and_malformed() {
    let exp = load_expected("gguf");
    let dir = fixtures().join("gguf");
    let bytes = fs::read(dir.join(exp.get("valid_file").unwrap().as_str().unwrap())).unwrap();
    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    let g = GgufFile::from_bytes(&bytes).unwrap();
    let meta = exp.get("metadata").unwrap();
    let meta_obj = meta.as_object().unwrap();
    assert_eq!(g.metadata.len(), meta_obj.len());
    for (key, spec) in meta_obj {
        let got = g
            .get_meta(key)
            .unwrap_or_else(|| panic!("metadata key '{}' missing", key));
        let ty = spec.get("type").unwrap().as_str().unwrap();
        let val = spec.get("value").unwrap();
        match ty {
            "str" => assert_eq!(
                got,
                &GgufValue::Str(val.as_str().unwrap().to_string()),
                "{}",
                key
            ),
            "u32" => assert_eq!(
                got,
                &GgufValue::U32(val.as_i64().unwrap() as u32),
                "{}",
                key
            ),
            "i32" => assert_eq!(
                got,
                &GgufValue::I32(val.as_i64().unwrap() as i32),
                "{}",
                key
            ),
            "f32" => match got {
                GgufValue::F32(v) => assert_eq!(*v, val.as_f64().unwrap() as f32, "{}", key),
                other => panic!("{}: expected F32, got {:?}", key, other),
            },
            "bool" => assert_eq!(got, &GgufValue::Bool(val.as_bool().unwrap()), "{}", key),
            "u64" => {
                let v: u64 = val.as_str().unwrap().parse().unwrap();
                assert_eq!(got, &GgufValue::U64(v), "{}", key);
            }
            "i64" => {
                let v: i64 = val.as_str().unwrap().parse().unwrap();
                assert_eq!(got, &GgufValue::I64(v), "{}", key);
            }
            "f64" => match got {
                GgufValue::F64(v) => assert_eq!(*v, val.as_f64().unwrap(), "{}", key),
                other => panic!("{}: expected F64, got {:?}", key, other),
            },
            "array" => {
                let arr = val.as_array().unwrap();
                match got {
                    GgufValue::Array(items) => {
                        assert_eq!(items.len(), arr.len(), "{}: array length", key);
                        for (it, ev) in items.iter().zip(arr.iter()) {
                            match it {
                                GgufValue::U32(v) => assert_eq!(*v as i64, ev.as_i64().unwrap()),
                                GgufValue::Str(s) => {
                                    assert_eq!(s.as_str(), ev.as_str().unwrap())
                                }
                                other => panic!("{}: unexpected array item {:?}", key, other),
                            }
                        }
                    }
                    other => panic!("{}: expected array, got {:?}", key, other),
                }
            }
            other => panic!("unknown expected metadata type {}", other),
        }
    }

    let tensors = exp.get("tensors").unwrap();
    for (name, spec) in tensors.as_object().unwrap() {
        let got = g
            .get_tensor(&name)
            .unwrap_or_else(|| panic!("tensor {} missing", name));
        let shape: Vec<usize> = i64_list(spec.get("shape").unwrap())
            .into_iter()
            .map(|v| v as usize)
            .collect();
        assert_eq!(got.shape(), shape.as_slice(), "shape of {}", name);
        assert_eq!(got.dtype(), DType::F32, "{} decoded to F32", name);
        let expected = f64_list(spec.get("values").unwrap());
        // Exact for this fixture: all values are exactly representable.
        assert_eq!(
            got.to_vec_f32()
                .iter()
                .map(|&v| v as f64)
                .collect::<Vec<_>>(),
            expected,
            "values of {}",
            name
        );
    }

    // GGUF v2 accepted.
    let v2 = GgufFile::from_bytes(
        &fs::read(dir.join(exp.get("v2_file").unwrap().as_str().unwrap())).unwrap(),
    )
    .unwrap();
    let vt = exp.get("v2_tensor").unwrap();
    let got = v2
        .get_tensor(vt.get("name").unwrap().as_str().unwrap())
        .unwrap();
    let shape: Vec<usize> = i64_list(vt.get("shape").unwrap())
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(got.shape(), shape.as_slice());
    assert_eq!(
        got.to_vec_f32()
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
        f64_list(vt.get("values").unwrap())
    );

    // Custom alignment 64: the second payload sits on a 64-byte boundary.
    let a64 = fs::read(dir.join(exp.get("align64_file").unwrap().as_str().unwrap())).unwrap();
    let aexp = exp.get("align64").unwrap();
    let second = f64_list(aexp.get("second").unwrap())[0] as f32;
    let needle = second.to_le_bytes();
    let pos = a64
        .windows(4)
        .position(|w| w == needle)
        .expect("second payload present");
    assert_eq!(
        pos % aexp.get("alignment").unwrap().as_i64().unwrap() as usize,
        0,
        "second tensor payload must be aligned to 64 bytes"
    );
    let g64 = GgufFile::from_bytes(&a64).unwrap();
    assert_eq!(g64.get_tensor("second").unwrap().to_vec_f32(), vec![second]);
    assert_eq!(
        g64.get_tensor("first").unwrap().to_vec_f32(),
        f64_list(aexp.get("first").unwrap())
            .into_iter()
            .map(|v| v as f32)
            .collect::<Vec<_>>()
    );

    for bad in strings(exp.get("malformed").unwrap()) {
        let bytes = fs::read(dir.join("malformed").join(&bad)).unwrap();
        let res = GgufFile::from_bytes(&bytes);
        let msg = expect_err(res, &bad);
        assert!(!msg.is_empty(), "{}: empty error", bad);
    }
}

// ===========================================================================
// ONNX
// ===========================================================================

#[test]
fn onnx_independent_fixture_executes_and_matches_and_malformed() {
    let exp = load_expected("onnx");
    let dir = fixtures().join("onnx");
    let model =
        OnnxModel::load(dir.join(exp.get("valid_file").unwrap().as_str().unwrap())).unwrap();
    assert_eq!(
        model.producer,
        exp.get("expected_producer").unwrap().as_str().unwrap()
    );
    assert_eq!(
        model.opset_version,
        exp.get("expected_opset").unwrap().as_i64().unwrap()
    );
    assert_eq!(
        model.ir_version,
        exp.get("expected_ir_version").unwrap().as_i64().unwrap()
    );
    let ops: Vec<&str> = model.nodes.iter().map(|n| n.op_type.as_str()).collect();
    let expected_ops: Vec<String> = strings(exp.get("expected_nodes").unwrap());
    assert_eq!(
        ops,
        expected_ops.iter().map(|s| s.as_str()).collect::<Vec<_>>()
    );
    assert_eq!(model.inputs.len(), 1);
    assert_eq!(
        model.inputs[0].0,
        exp.get("input_name").unwrap().as_str().unwrap()
    );
    // Symbolic "batch" dimension decodes as -1; second dim is static 3.
    assert_eq!(model.inputs[0].1, Some(vec![-1, 3]));
    assert_eq!(
        model.outputs[0].0,
        exp.get("output_name").unwrap().as_str().unwrap()
    );
    let out_shape: Vec<i64> = i64_list(exp.get("output_shape").unwrap());
    assert_eq!(model.outputs[0].1, Some(out_shape.clone()));
    assert_eq!(model.initializers.len(), 4);

    let input_shape: Vec<usize> = i64_list(exp.get("input_shape").unwrap())
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let x_vals: Vec<f64> = exp
        .get("input")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| as_f64_any(v).unwrap())
        })
        .collect();
    let x = Tensor::from_slice_with_dtype(&input_shape, &x_vals, DType::F32).unwrap();
    let outs = model
        .execute(&[(
            exp.get("input_name").unwrap().as_str().unwrap().to_string(),
            x,
        )])
        .unwrap();
    assert_eq!(outs.len(), 1);
    let got = outs[0].1.to_vec_f32();
    let expected_shape: Vec<usize> = out_shape.into_iter().map(|v| v as usize).collect();
    assert_eq!(outs[0].1.shape(), expected_shape.as_slice());
    let exp_flat: Vec<f64> = exp
        .get("expected_output")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
        .collect();
    assert_close(
        &got,
        &exp_flat,
        2e-5,
        2e-5,
        "ONNX MLP output vs independent NumPy reference",
    );

    for bad in strings(exp.get("malformed").unwrap()) {
        let path = dir.join("malformed").join(&bad);
        let res = OnnxModel::load(&path);
        let msg = expect_err(res, &bad);
        assert!(!msg.is_empty(), "{}: empty error", bad);
    }
}

// ===========================================================================
// Tokenizer
// ===========================================================================

#[test]
fn tokenizer_independent_fixture_and_malformed() {
    let exp = load_expected("tokenizer");
    let dir = fixtures().join("tokenizer");
    let tok = Tokenizer::load(dir.join(exp.get("valid_file").unwrap().as_str().unwrap())).unwrap();
    assert_eq!(
        tok.vocab_size(),
        exp.get("vocab_size").unwrap().as_i64().unwrap() as usize
    );
    let eos = exp.get("eos_token_id").unwrap().as_i64().unwrap() as u32;
    assert_eq!(tok.eos_token_id, Some(eos));
    assert_eq!(tok.bos_token_id, None);
    assert_eq!(tok.pad_token_id, None);
    let ids = exp.get("token_ids").unwrap();
    for (name, spec) in ids.as_object().unwrap() {
        assert_eq!(
            tok.token_id(&name),
            Some(spec.as_i64().unwrap() as u32),
            "token id of '{}'",
            name
        );
        assert_eq!(
            tok.id_to_token(spec.as_i64().unwrap() as u32),
            Some(name.as_str())
        );
    }
    let split: Vec<String> = strings(exp.get("split_hello_world").unwrap());
    assert_eq!(Tokenizer::pretokenize("hello world"), split);

    let cases = exp.get("cases").unwrap().as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let text = case.get("text").unwrap().as_str().unwrap();
        let expected_ids: Vec<u32> = i64_list(case.get("ids").unwrap())
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let got = tok
            .encode(text)
            .unwrap_or_else(|e| panic!("encode '{}': {}", text, e));
        assert_eq!(got, expected_ids, "encode('{}')", text);
        let decoded = tok.decode(&got).unwrap();
        assert_eq!(
            decoded,
            case.get("decoded").unwrap().as_str().unwrap(),
            "decode('{}')",
            text
        );
        // encode_with_special with EOS appended.
        let with_eos = tok.encode_with_special(text, false, true).unwrap();
        let mut want = expected_ids.clone();
        want.push(eos);
        assert_eq!(with_eos, want, "encode_with_special('{}')", text);
        // Round-trip through to_json / from_json_str.
        let re = Tokenizer::from_json_str(&tok.to_json().stringify()).unwrap();
        assert_eq!(re.encode(text).unwrap(), expected_ids);
        assert_eq!(re.eos_token_id, Some(eos));
    }

    for bad in strings(exp.get("malformed").unwrap()) {
        let text = fs::read_to_string(dir.join("malformed").join(&bad)).unwrap_or_else(|_| {
            // invalid_json.json may contain bytes; fall back to lossy read.
            String::from_utf8_lossy(&fs::read(dir.join("malformed").join(&bad)).unwrap())
                .to_string()
        });
        let res = Tokenizer::from_json_str(&text);
        let msg = expect_err(res, &bad);
        assert!(!msg.is_empty(), "{}: empty error", bad);
    }
}

// ===========================================================================
// Hugging Face config + checkpoint
// ===========================================================================

fn logits(model: &CausalLM, ids: &[i64]) -> Vec<f32> {
    let toks = Tensor::from_slice_i64(&[1, ids.len()], ids).unwrap();
    model
        .forward_tokens(&toks)
        .unwrap()
        .data()
        .contiguous()
        .to_vec_f32()
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn hf_config_and_checkpoint_interoperability() {
    let exp = load_expected("hf");
    let dir = fixtures().join("hf");

    // ---- config parsing and defaults ----
    let parse_cfg = |file: &str| -> ModelConfig {
        let j = Json::parse(&fs::read_to_string(dir.join(file)).unwrap()).unwrap();
        ModelConfig::from_hf_json(&j).unwrap_or_else(|e| panic!("{}: {}", file, e))
    };
    let valid_cfg = parse_cfg(exp.get("valid_config").unwrap().as_str().unwrap());
    let p = exp.get("valid_config_parsed").unwrap();
    assert_eq!(
        valid_cfg.vocab_size,
        p.get("vocab_size").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(
        valid_cfg.hidden_size,
        p.get("hidden_size").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(
        valid_cfg.intermediate_size,
        p.get("intermediate_size").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(
        valid_cfg.num_layers,
        p.get("num_layers").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(
        valid_cfg.num_heads,
        p.get("num_heads").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(
        valid_cfg.num_kv_heads,
        p.get("num_kv_heads").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(
        valid_cfg.max_seq_len,
        p.get("max_seq_len").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(
        valid_cfg.rope_theta,
        p.get("rope_theta").unwrap().as_f64().unwrap()
    );
    assert_eq!(valid_cfg.eps, p.get("eps").unwrap().as_f64().unwrap());
    assert!(valid_cfg.rms_norm && valid_cfg.use_rope && valid_cfg.tie_embeddings);
    assert!(!valid_cfg.bias);
    assert_eq!(valid_cfg.activation, "silu");
    assert_eq!(valid_cfg.dtype, DType::F32);

    let min_exp = exp.get("minimal_config").unwrap();
    let minimal = ModelConfig::from_hf_json(
        &Json::parse(
            &fs::read_to_string(dir.join(min_exp.get("file").unwrap().as_str().unwrap())).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let mp = min_exp.get("parsed").unwrap();
    assert_eq!(
        minimal.num_kv_heads,
        mp.get("num_kv_heads").unwrap().as_i64().unwrap() as usize
    );
    assert_eq!(minimal.eps, mp.get("eps").unwrap().as_f64().unwrap());
    assert_eq!(
        minimal.rope_theta,
        mp.get("rope_theta").unwrap().as_f64().unwrap()
    );
    assert_eq!(
        minimal.max_seq_len,
        mp.get("max_seq_len").unwrap().as_i64().unwrap() as usize
    );
    assert!(!minimal.tie_embeddings);
    assert_eq!(minimal.dtype, DType::F32);

    let mistral = parse_cfg(exp.get("mistral_config_file").unwrap().as_str().unwrap());
    assert_eq!(mistral.num_kv_heads, 2);
    let extra = parse_cfg(exp.get("extra_keys_config_file").unwrap().as_str().unwrap());
    assert_eq!(extra.hidden_size, 32);

    // to_hf_json emits the HF Llama keys and round-trips through from_hf_json.
    let hf_json = valid_cfg.to_hf_json().unwrap();
    assert_eq!(
        hf_json.get("architectures").unwrap().as_array().unwrap()[0]
            .as_str()
            .unwrap(),
        "LlamaForCausalLM"
    );
    assert_eq!(
        hf_json.get("model_type").unwrap().as_str().unwrap(),
        "llama"
    );
    assert_eq!(hf_json.get("hidden_act").unwrap().as_str().unwrap(), "silu");
    assert_eq!(
        hf_json.get("torch_dtype").unwrap().as_str().unwrap(),
        "float32"
    );
    assert_eq!(
        hf_json
            .get("tie_word_embeddings")
            .unwrap()
            .as_bool()
            .unwrap(),
        true
    );
    let back = ModelConfig::from_hf_json(&hf_json).unwrap();
    assert_eq!(back.vocab_size, valid_cfg.vocab_size);
    assert_eq!(back.num_kv_heads, valid_cfg.num_kv_heads);
    assert_eq!(back.eps, valid_cfg.eps);
    assert_eq!(back.tie_embeddings, valid_cfg.tie_embeddings);
    assert_eq!(back.bias, valid_cfg.bias);
    // GELU models cannot be represented as HF Llama configs.
    let mut gelu = valid_cfg.clone();
    gelu.activation = "gelu".to_string();
    let msg = expect_err(gelu.to_hf_json(), "to_hf_json gelu");
    assert!(msg.contains("cannot be represented"), "{}", msg);
    let mut no_rope = valid_cfg.clone();
    no_rope.use_rope = false;
    assert!(no_rope.to_hf_json().is_err());

    // ---- malformed configs ----
    let malformed = exp.get("malformed_configs").unwrap();
    for (name, spec) in malformed.as_object().unwrap() {
        let j =
            Json::parse(&fs::read_to_string(dir.join("malformed").join(&name)).unwrap()).unwrap();
        let msg = expect_err(ModelConfig::from_hf_json(&j), &name);
        let needle = spec.as_str().unwrap().to_lowercase();
        assert!(
            msg.to_lowercase().contains(&needle),
            "{}: error '{}' should contain '{}'",
            name,
            msg,
            needle
        );
    }
    let non_obj =
        Json::parse(&fs::read_to_string(dir.join("malformed/non_object_root.json")).unwrap())
            .unwrap();
    let msg = expect_err(ModelConfig::from_hf_json(&non_obj), "non_object_root.json");
    assert!(msg.contains(exp.get("non_object_root_error").unwrap().as_str().unwrap()));

    // ---- checkpoint: reference logits and greedy tokens ----
    let fwd = exp.get("forward").unwrap();
    let atol = fwd.get("atol").unwrap().as_f64().unwrap();
    let rtol = fwd.get("rtol").unwrap().as_f64().unwrap();
    let full_ids = i64_list(fwd.get("full_ids").unwrap());
    let prompt_ids: Vec<u32> = i64_list(fwd.get("prompt_ids").unwrap())
        .into_iter()
        .map(|v| v as u32)
        .collect();

    let valid_dir = dir.join(exp.get("valid_dir").unwrap().as_str().unwrap());
    let model =
        CausalLM::load_hf(&valid_dir).unwrap_or_else(|e| panic!("load_hf valid_dir: {}", e));
    let full_logits = logits(&model, &full_ids);
    let exp_shape: Vec<usize> = i64_list(fwd.get("full_logits_shape").unwrap())
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(full_logits.len(), exp_shape.iter().product::<usize>());
    assert_close(
        &full_logits,
        &f64_list(fwd.get("full_logits").unwrap()),
        atol,
        rtol,
        "HF valid_dir full forward logits vs independent NumPy",
    );

    // Cached prefill logits must match the full forward at the last position.
    let mut cache = nyx_nn::transformer::KvCache::new(model.config.num_layers);
    let prefill = model.forward_cached(&prompt_ids, &mut cache).unwrap();
    assert_eq!(prefill.shape(), &[1, 1, model.config.vocab_size]);
    assert_eq!(cache.seq_len, prompt_ids.len());
    let prefill_logits = prefill.to_vec_f32();
    let prompt_last: Vec<f64> = {
        let all = f64_list(fwd.get("prompt_logits").unwrap());
        let v = model.config.vocab_size;
        all[all.len() - v..].to_vec()
    };
    assert_close(
        &prefill_logits,
        &prompt_last,
        atol,
        rtol,
        "HF prompt prefill logits",
    );
    assert_eq!(
        argmax(&prefill_logits),
        fwd.get("prompt_last_argmax").unwrap().as_i64().unwrap() as u32
    );

    // Greedy loop through forward_cached matches the independent reference.
    let greedy_ref: Vec<u32> = i64_list(fwd.get("greedy_new_tokens").unwrap())
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let mut last_logits = prefill_logits;
    let mut got_greedy = Vec::new();
    for step in 0..greedy_ref.len() {
        let next = argmax(&last_logits);
        got_greedy.push(next);
        if step + 1 < greedy_ref.len() {
            let out = model.forward_cached(&[next], &mut cache).unwrap();
            assert_eq!(out.shape(), &[1, 1, model.config.vocab_size]);
            last_logits = out.to_vec_f32();
        }
    }
    assert_eq!(got_greedy, greedy_ref, "greedy tokens vs independent NumPy");
    // The cache now holds prompt + (greedy-1) tokens; feed the final token to
    // compare the next-token logits after all greedy tokens.
    let out = model
        .forward_cached(&[*greedy_ref.last().unwrap()], &mut cache)
        .unwrap();
    assert_eq!(cache.seq_len, prompt_ids.len() + greedy_ref.len());
    assert_close(
        &out.to_vec_f32(),
        &f64_list(fwd.get("logits_after_greedy_last").unwrap()),
        atol,
        rtol,
        "HF logits after greedy tokens",
    );
    assert!(cache.memory_bytes() > 0);
    // Resetting the cache returns it to empty.
    let mut cache_tmp = cache.clone();
    cache_tmp.reset();
    assert_eq!(cache_tmp.seq_len, 0);
    assert_eq!(cache_tmp.memory_bytes(), 0);

    // F16 checkpoint is upcast to F32 and matches the F16-rounded reference.
    let f16_dir = dir.join(exp.get("valid_f16_dir").unwrap().as_str().unwrap());
    let f16_model =
        CausalLM::load_hf(&f16_dir).unwrap_or_else(|e| panic!("load_hf valid_f16_dir: {}", e));
    assert_eq!(f16_model.config.dtype, DType::F32);
    for p in f16_model.parameters() {
        assert_eq!(
            p.var.data().dtype(),
            DType::F32,
            "loaded F16 checkpoint runs in F32"
        );
    }
    let f16_exp = exp.get("forward_f16").unwrap();
    assert_close(
        &logits(&f16_model, &i64_list(f16_exp.get("full_ids").unwrap())),
        &f64_list(f16_exp.get("full_logits").unwrap()),
        atol,
        rtol,
        "HF F16-upcast checkpoint logits vs independent NumPy",
    );

    // Tied checkpoint omitting lm_head.weight is accepted and equal to valid.
    let no_head_dir = dir.join(exp.get("valid_no_lm_head_dir").unwrap().as_str().unwrap());
    let no_head = CausalLM::load_hf(&no_head_dir).unwrap();
    let no_head_logits = logits(&no_head, &full_ids);
    assert_eq!(
        no_head_logits, full_logits,
        "omitted tied lm_head loads identically"
    );

    // Malformed checkpoint directories.
    let dirs = exp.get("malformed_dirs").unwrap();
    for (name, spec) in dirs.as_object().unwrap() {
        let msg = expect_err(CausalLM::load_hf(dir.join(&name)), &name);
        let needle = spec.as_str().unwrap();
        assert!(
            msg.contains(needle),
            "{}: error '{}' should contain '{}'",
            name,
            msg,
            needle
        );
    }

    // ---- state-dict name mapping round-trip + save_hf / load_hf ----
    let nyxo_sd = model.state_dict();
    let hf_sd = nyxo_to_hf_state_dict(&model.config, &nyxo_sd).unwrap();
    assert!(hf_sd.iter().any(|(n, _)| n == "model.embed_tokens.weight"));
    assert!(hf_sd
        .iter()
        .any(|(n, _)| n == "model.layers.1.mlp.down_proj.weight"));
    assert!(hf_sd.iter().any(|(n, _)| n == "model.norm.weight"));
    // Tied model has no lm_head entry in HF output.
    assert!(!hf_sd.iter().any(|(n, _)| n == "lm_head.weight"));
    let back_sd = hf_to_nyxo_state_dict(&model.config, &hf_sd).unwrap();
    assert_eq!(back_sd.len(), nyxo_sd.len());
    for (a, b) in back_sd.iter().zip(nyxo_sd.iter()) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.shape(), b.1.shape());
        assert_eq!(a.1.to_vec_f32(), b.1.to_vec_f32());
    }

    // Untied model: save_hf emits lm_head.weight; extra/missing tensors rejected.
    let untied_cfg = ModelConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 48,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        max_seq_len: 32,
        rope_theta: 10000.0,
        rms_norm: true,
        use_rope: true,
        tie_embeddings: false,
        dropout: 0.0,
        eps: 1e-5,
        bias: false,
        activation: "silu".to_string(),
        dtype: DType::F32,
    };
    let untied = CausalLM::new(untied_cfg.clone(), 11).unwrap();
    let tmp = std::env::temp_dir().join(format!("nyxo_p4_hf_export_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    untied.save_hf(&tmp).unwrap();
    let cfg_saved = Json::parse(&fs::read_to_string(tmp.join("config.json")).unwrap()).unwrap();
    assert_eq!(
        cfg_saved.get("model_type").unwrap().as_str().unwrap(),
        "llama"
    );
    let saved_tensors = safetensors::load_file(tmp.join("model.safetensors")).unwrap();
    assert!(
        saved_tensors.iter().any(|(n, _)| n == "lm_head.weight"),
        "untied HF export must include lm_head.weight"
    );
    assert!(
        saved_tensors.iter().all(|(n, _)| !n.starts_with("blocks.")),
        "HF export must not leak NYXO tensor names"
    );
    let reloaded = CausalLM::load_hf(&tmp).unwrap();
    assert_eq!(reloaded.config.tie_embeddings, false);
    let ids = [3i64, 9, 27, 44, 1, 60];
    let a = logits(&untied, &ids);
    let b = logits(&reloaded, &ids);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert!(
            (x - y).abs() <= 1e-5,
            "save_hf/load_hf logits differ: {} vs {}",
            x,
            y
        );
    }
    let _ = fs::remove_dir_all(&tmp);

    // Extra tensor in an otherwise valid HF directory is rejected.
    let mut bad_sd = hf_sd.clone();
    bad_sd.push((
        "model.extra.weight".to_string(),
        Tensor::zeros(&[2], DType::F32),
    ));
    let msg = expect_err(
        hf_to_nyxo_state_dict(&model.config, &bad_sd),
        "extra HF tensor",
    );
    assert!(msg.contains("unexpected tensor"), "{}", msg);
    // Missing tensor rejected.
    let mut missing_sd = hf_sd.clone();
    missing_sd.retain(|(n, _)| n != "model.norm.weight");
    let msg = expect_err(
        hf_to_nyxo_state_dict(&model.config, &missing_sd),
        "missing HF tensor",
    );
    assert!(msg.contains("missing tensor"), "{}", msg);
    // Non-NYXO tensor in nyxo_to_hf_state_dict rejected.
    let mut nyxo_extra = nyxo_sd.clone();
    nyxo_extra.push((
        "mystery.weight".to_string(),
        Tensor::zeros(&[1], DType::F32),
    ));
    let msg = expect_err(
        nyxo_to_hf_state_dict(&model.config, &nyxo_extra),
        "extra NYXO tensor",
    );
    assert!(msg.contains("no Hugging Face Llama mapping"), "{}", msg);
}
