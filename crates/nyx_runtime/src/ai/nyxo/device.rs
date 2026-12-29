//! `nyxo.ai.device`: honest device discovery and selection.
//!
//! Tensor / autograd / training execution in this build runs on the CPU.
//! `device.best()` therefore returns `"cpu"` and `model.to("cuda")` raises
//! instead of silently running on the CPU while claiming GPU placement.
//! CUDA and OpenCL probes are still exposed (and OpenCL inference remains
//! reachable through `nyx_ai.graph.compile_gpu` / `gpu_self_test`).

use super::super::tensor;
use super::super::{as_string, dict_of, kwarg};
use crate::interp::Interp;
use crate::value::{NyxError, Value};

fn reject_unknown(
    kwargs: &[(String, Value)],
    allowed: &[&str],
    fname: &str,
) -> Result<(), NyxError> {
    for (k, _) in kwargs {
        if !allowed.contains(&k.as_str()) {
            return Err(NyxError::type_error(format!(
                "{}() got an unexpected keyword argument '{}'",
                fname, k
            )));
        }
    }
    Ok(())
}

/// Devices on which the tensor / training stack can actually execute.
pub fn available_devices() -> Vec<String> {
    vec!["cpu".to_string()]
}

fn cuda_usable() -> bool {
    // A CUDA device being detected by the driver does not mean this build can
    // run tensor work on it: there are no compiled CUDA kernels in the native
    // tensor engine.  Report the truth.
    false
}

/// One device visible to the runtime, in plain Rust form for CLI/tooling output.
#[derive(Clone, Debug)]
pub struct DeviceRecord {
    pub name: String,
    pub kind: String,
    pub index: usize,
    pub device_name: Option<String>,
    pub total_memory_bytes: Option<u64>,
    pub detected: bool,
    pub usable_for_training: bool,
    pub reason: String,
}

/// Every device the runtime can see, whether or not this build can execute on
/// it.  `usable_for_training` is the honest answer for tensor/training work.
pub fn device_records() -> Vec<DeviceRecord> {
    let cuda = nyx_tensor::cpu::probe_cuda();
    let opencl = nyx_tensor::gpu::probe_opencl();
    let mut out = Vec::new();
    out.push(DeviceRecord {
        name: "cpu".to_string(),
        kind: "cpu".to_string(),
        index: 0,
        device_name: None,
        total_memory_bytes: None,
        detected: true,
        usable_for_training: true,
        reason: "native tensor engine (CPU)".to_string(),
    });
    for d in &cuda.devices {
        out.push(DeviceRecord {
            name: format!("cuda:{}", d.index),
            kind: "cuda".to_string(),
            index: d.index,
            device_name: Some(d.name.clone()),
            total_memory_bytes: Some(d.total_memory_bytes),
            detected: true,
            usable_for_training: cuda_usable(),
            reason: if cuda_usable() {
                "CUDA kernels available".to_string()
            } else {
                "detected via driver but this build has no compiled CUDA tensor kernels; \
                 use 'cpu' (OpenCL inference is available via nyx_ai.graph.compile_gpu)"
                    .to_string()
            },
        });
    }
    for (i, d) in opencl.devices.iter().enumerate() {
        out.push(DeviceRecord {
            name: format!("opencl:{}", i),
            kind: "opencl".to_string(),
            index: i,
            device_name: Some(d.name.clone()),
            total_memory_bytes: Some(d.global_memory_bytes),
            detected: true,
            usable_for_training: false,
            reason: "OpenCL is a separate static-shape float32 inference backend (nyx_ai.graph.\
                     compile_gpu), not a tensor/training device"
                .to_string(),
        });
    }
    out
}

/// JSON array describing every device (backs `nyxo ai devices --json`).
pub fn devices_json() -> nyx_json::Json {
    nyx_json::Json::Array(
        device_records()
            .into_iter()
            .map(|d| {
                nyx_json::Json::Object(vec![
                    ("name".into(), nyx_json::Json::str(d.name)),
                    ("type".into(), nyx_json::Json::str(d.kind)),
                    ("index".into(), nyx_json::Json::int(d.index as i64)),
                    (
                        "device_name".into(),
                        match d.device_name {
                            Some(s) => nyx_json::Json::str(s),
                            None => nyx_json::Json::Null,
                        },
                    ),
                    (
                        "total_memory_bytes".into(),
                        match d.total_memory_bytes {
                            Some(n) => nyx_json::Json::int(n as i64),
                            None => nyx_json::Json::Null,
                        },
                    ),
                    ("detected".into(), nyx_json::Json::Bool(d.detected)),
                    (
                        "usable_for_training".into(),
                        nyx_json::Json::Bool(d.usable_for_training),
                    ),
                    ("reason".into(), nyx_json::Json::str(d.reason)),
                ])
            })
            .collect(),
    )
}

/// Human-readable lines describing every detected device.
pub fn devices_text() -> String {
    let recs = device_records();
    let mut out = String::from("device    type    index  training  detected  details\n");
    for d in &recs {
        let mut details = d.reason.clone();
        if let Some(n) = &d.device_name {
            details = format!(
                "{}; memory={} MB; {}",
                n,
                d.total_memory_bytes.unwrap_or(0) / (1024 * 1024),
                d.reason
            );
        }
        out.push_str(&format!(
            "{:<9} {:<7} {:<6} {:<9} {:<9} {}\n",
            d.name,
            d.kind,
            d.index,
            if d.usable_for_training { "yes" } else { "no" },
            if d.detected { "yes" } else { "no" },
            details
        ));
    }
    out.push_str("\nusable training devices: ");
    let usable: Vec<&str> = recs
        .iter()
        .filter(|d| d.usable_for_training)
        .map(|d| d.name.as_str())
        .collect();
    out.push_str(&usable.join(", "));
    out.push_str(" (best: cpu)\n");
    out
}

fn all_devices_dict() -> Value {
    let items: Vec<Value> = device_records()
        .into_iter()
        .map(|d| {
            let mut pairs: Vec<(&str, Value)> = vec![
                ("name", Value::str(&d.name)),
                ("type", Value::str(&d.kind)),
                ("index", Value::Int(d.index as i64)),
            ];
            if let Some(dn) = &d.device_name {
                pairs.push(("device_name", Value::str(dn)));
            }
            if let Some(m) = d.total_memory_bytes {
                pairs.push(("total_memory_bytes", Value::Int(m as i64)));
            }
            pairs.push(("detected", Value::Bool(d.detected)));
            pairs.push(("usable_for_training", Value::Bool(d.usable_for_training)));
            pairs.push(("reason", Value::str(&d.reason)));
            dict_of(pairs)
        })
        .collect();
    Value::list(items)
}

fn is_available(name: &str) -> bool {
    let d = name.trim();
    if d == "cpu" {
        return true;
    }
    false
}

/// Module-level functions exposed as `nyxo.ai.device.*`.
pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let res: Result<Value, NyxError> =
        match name {
            "device_best" => (|| {
                reject_unknown(kwargs, &[], "best")?;
                Ok(Value::str("cpu"))
            })(),
            "device_list" | "device_available" => (|| {
                reject_unknown(kwargs, &[], "devices")?;
                Ok(Value::list(
                    available_devices().iter().map(|s| Value::str(s)).collect(),
                ))
            })(),
            "device_count" => (|| {
                reject_unknown(kwargs, &[], "count")?;
                Ok(Value::Int(available_devices().len() as i64))
            })(),
            "device_all" => (|| {
                reject_unknown(kwargs, &[], "all")?;
                Ok(all_devices_dict())
            })(),
            "device_is_available" => (|| {
                reject_unknown(kwargs, &[], "is_available")?;
                let v = args
                    .first()
                    .or_else(|| kwarg(kwargs, "name"))
                    .ok_or_else(|| {
                        NyxError::type_error("is_available() missing required argument: 'name'")
                    })?;
                let s = as_string(v, "name")?;
                Ok(Value::Bool(is_available(&s)))
            })(),
            "device_info" => tensor::call_fn("device_info", args, kwargs, interp)
                .unwrap_or_else(|| Ok(dict_of(vec![]))),
            "device_cuda_available" => Ok(Value::Bool(false)),
            "device_opencl_available" => Ok(Value::Bool(nyx_tensor::gpu::probe_opencl().available)),
            "device_gpu_available" => Ok(Value::Bool(nyx_tensor::gpu::probe_opencl().available)),
            "device_cpu_info" => tensor::call_fn("cpu_info", args, kwargs, interp)
                .unwrap_or_else(|| Ok(dict_of(vec![]))),
            "device_cuda_info" => tensor::call_fn("cuda_info", args, kwargs, interp)
                .unwrap_or_else(|| Ok(dict_of(vec![]))),
            "device_gpu_info" => tensor::call_fn("gpu_info", args, kwargs, interp)
                .unwrap_or_else(|| Ok(dict_of(vec![]))),
            "device_gpu_self_test" => tensor::call_fn("gpu_self_test", args, kwargs, interp)
                .unwrap_or_else(|| Ok(dict_of(vec![]))),
            "device_self_test" => tensor::call_fn("gpu_self_test", args, kwargs, interp)
                .unwrap_or_else(|| Ok(dict_of(vec![]))),
            _ => return None,
        };
    Some(res)
}

/// Module registration entries for the `nyxo.ai` `device` submodule.
pub fn items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("best", "device_best"),
        ("best_device", "device_best"),
        ("list", "device_list"),
        ("devices", "device_list"),
        ("available", "device_list"),
        ("count", "device_count"),
        ("all", "device_all"),
        ("is_available", "device_is_available"),
        ("info", "device_info"),
        ("cpu_info", "device_cpu_info"),
        ("cuda_info", "device_cuda_info"),
        ("cuda_available", "device_cuda_available"),
        ("gpu_info", "device_gpu_info"),
        ("gpu_available", "device_gpu_available"),
        ("opencl_available", "device_opencl_available"),
        ("gpu_self_test", "device_gpu_self_test"),
        ("self_test", "device_self_test"),
    ]
}
