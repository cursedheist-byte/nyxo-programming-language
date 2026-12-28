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

fn all_devices_dict() -> Value {
    let cuda = nyx_tensor::cpu::probe_cuda();
    let opencl = nyx_tensor::gpu::probe_opencl();
    let mut items: Vec<Value> = Vec::new();
    items.push(dict_of(vec![
        ("name", Value::str("cpu")),
        ("type", Value::str("cpu")),
        ("index", Value::Int(0)),
        ("detected", Value::Bool(true)),
        ("usable_for_training", Value::Bool(true)),
        ("reason", Value::str("native tensor engine (CPU)")),
    ]));
    for d in &cuda.devices {
        items.push(dict_of(vec![
            ("name", Value::str(&format!("cuda:{}", d.index))),
            ("type", Value::str("cuda")),
            ("index", Value::Int(d.index as i64)),
            ("device_name", Value::str(&d.name)),
            ("total_memory_bytes", Value::Int(d.total_memory_bytes as i64)),
            ("detected", Value::Bool(true)),
            ("usable_for_training", Value::Bool(cuda_usable())),
            (
                "reason",
                Value::str(if cuda_usable() {
                    "CUDA kernels available"
                } else {
                    "detected via driver but this build has no compiled CUDA tensor kernels; \
                     use 'cpu' (OpenCL inference is available via nyx_ai.graph.compile_gpu)"
                }),
            ),
        ]));
    }
    for (i, d) in opencl.devices.iter().enumerate() {
        items.push(dict_of(vec![
            ("name", Value::str(&format!("opencl:{}", i))),
            ("type", Value::str("opencl")),
            ("index", Value::Int(i as i64)),
            ("device_name", Value::str(&d.name)),
            ("detected", Value::Bool(true)),
            ("usable_for_training", Value::Bool(false)),
            (
                "reason",
                Value::str(
                    "OpenCL is a separate static-shape float32 inference backend (nyx_ai.graph.\
                     compile_gpu), not a tensor/training device",
                ),
            ),
        ]));
    }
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
    let res: Result<Value, NyxError> = match name {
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
