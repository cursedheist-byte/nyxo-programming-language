//! Export helpers used by external interoperability and cross-runtime checks.
//!
//! `export_model` writes the deterministic benchmark CausalLM using the NYXO
//! checkpoint format (`config.json` + `model.safetensors`).  Python/NumPy and
//! ONNX Runtime load the exported weights to act as independent references.
//!
//! `export_onnx` writes an ONNX MLP produced by the dependency-free NYXO ONNX
//! writer together with its input and NYXO-computed output so
//! `onnx_crosscheck.py` can verify that ONNX Runtime agrees.

use std::fs;
use std::path::Path;

use nyx_json::Json;
use nyx_nn::formats::onnx::OnnxModel;
use nyx_nn::transformer::CausalLM;
use nyx_tensor::{DType, Tensor};

use crate::common::{det_tensor, fingerprint};
use crate::models::model_config;

pub fn export_model(dir: &str) -> Result<(), String> {
    let cfg = model_config();
    let model = CausalLM::new(cfg, 7).map_err(|e| e.to_string())?;
    model.save(Path::new(dir)).map_err(|e| e.to_string())?;
    println!(
        "exported benchmark model ({} parameters) to {}",
        model.num_parameters(),
        dir
    );
    Ok(())
}

fn save_f32_bin(path: &Path, t: &Tensor) -> Result<(), String> {
    fs::write(path, t.contiguous().to_raw_bytes()).map_err(|e| format!("{}: {}", path.display(), e))
}

pub fn export_onnx(dir: &str) -> Result<(), String> {
    let e = |err: nyx_tensor::TensorError| err.to_string();
    let norm = |err: nyx_nn::NnError| err.to_string();
    let dir = Path::new(dir);
    fs::create_dir_all(dir).map_err(|e| format!("{}: {}", dir.display(), e))?;

    let w1 = det_tensor(&[3, 4], 301, 0.5, DType::F32)?;
    let b1 = det_tensor(&[3], 302, 0.25, DType::F32)?;
    let w2 = det_tensor(&[6, 3], 303, 0.5, DType::F32)?;
    let b2 = det_tensor(&[6], 304, 0.25, DType::F32)?;
    let model = OnnxModel::mlp(
        "input",
        4,
        &[(w1, Some(b1)), (w2, Some(b2))],
        &["Relu", "Sigmoid"],
    )
    .map_err(norm)?;
    let bytes = model.to_bytes().map_err(norm)?;
    fs::write(dir.join("nyxo_mlp.onnx"), bytes).map_err(|e| e.to_string())?;

    let x = det_tensor(&[8, 4], 305, 0.75, DType::F32)?;
    let out = model
        .execute(&[("input".to_string(), x.clone())])
        .map_err(norm)?;
    let (out_name, out_tensor) = out
        .into_iter()
        .next()
        .ok_or_else(|| "ONNX MLP returned no outputs".to_string())?;
    if out_name != "output" {
        return Err(format!("unexpected ONNX output name '{}'", out_name));
    }
    save_f32_bin(&dir.join("input.bin"), &x)?;
    save_f32_bin(&dir.join("expected.bin"), &out_tensor)?;

    let mut meta = Json::obj();
    meta.set("model", Json::str("nyxo_mlp.onnx"));
    meta.set("input_name", Json::str("input"));
    meta.set("input_shape", Json::Array(vec![Json::int(8), Json::int(4)]));
    meta.set("input_file", Json::str("input.bin"));
    meta.set("output_name", Json::str("output"));
    meta.set(
        "output_shape",
        Json::Array(vec![Json::int(8), Json::int(6)]),
    );
    meta.set("expected_file", Json::str("expected.bin"));
    let fp = fingerprint(&out_tensor);
    let mut fpo = Json::obj();
    fpo.set("numel", Json::int(fp.numel as i64));
    fpo.set("first", Json::float(fp.first));
    fpo.set("sum", Json::float(fp.sum));
    fpo.set("abs_sum", Json::float(fp.abs_sum));
    meta.set("expected_fingerprint", fpo);
    meta.set(
        "producer",
        Json::str("nyx_nn::formats::onnx::OnnxModel::mlp (dependency-free writer)"),
    );
    fs::write(dir.join("meta.json"), meta.stringify()).map_err(|e| e.to_string())?;
    let _ = e;
    println!(
        "exported NYXO ONNX MLP and expected output to {}",
        dir.display()
    );
    Ok(())
}
