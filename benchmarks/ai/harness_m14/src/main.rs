//! NYXO AI benchmark harness, Protocol 14.0 revision (`harness_m14`).
//!
//! This crate is a versioned copy of the frozen Protocol 7.0 harness
//! (`benchmarks/ai/harness_m7`, never modified).  Row names keep the `m5.*`
//! family prefix so results stay directly comparable with Protocol 6.0/7.0 and
//! with the unchanged pinned Python reference generator
//! (`benchmarks/ai/python_baseline_m5.py`).  Protocol 14.0 keeps the Protocol 7.0
//! timing methodology unchanged: subject correctness checks (result extraction,
//! expected-value comparison, finiteness, shape and fingerprint checks) are
//! performed before and after timing instead of inside the timed closures.
//!
//! Usage (from the repository root):
//!   cargo run --release --offline -p nyx_ai_bench -- --out benchmarks/ai/results/nyxo_ai_bench.json
//!
//! Sections: `numeric` (CPU tensor kernels, transformer block, tokenizer),
//! `gpu` (real OpenCL GPU startup/compilation, transfers and kernels, only
//! when a GPU executes the self-test), `models` (small CausalLM
//! forward/decode/generation), `train` (MLP/CausalLM steps, AdamW),
//! `agents` (JSON, tool dispatch, workflows, streaming, vector search, RAG),
//! `media` (PNG/WAV preprocessing), `data` (columnar CSV parse, filter,
//! group-by, sort and join) and `m4` (Mission 4 integrated layers + native
//! AVI video encode) and `m5` (Mission 5 unified UIR scalar/AIG/training rows).

mod agents;
mod common;
mod data;
mod export;
mod gpu;
mod m4;
mod m5;
mod media;
mod models;
mod numeric;
mod train;

use std::time::{SystemTime, UNIX_EPOCH};

use nyx_json::Json;
use nyx_tensor::cpu::{detect_cpu, probe_cuda};
use nyx_tensor::gpu::probe_opencl;

use crate::common::{write_results, BenchRow};

fn opencl_devices_json() -> Json {
    let p = probe_opencl();
    let devices: Vec<Json> = p
        .devices
        .iter()
        .map(|d| {
            let mut o = Json::obj();
            o.set("index", Json::int(d.index as i64));
            o.set("name", Json::str(&d.name));
            o.set("platform", Json::str(&d.platform_name));
            o.set("vendor", Json::str(&d.vendor));
            o.set("driver_version", Json::str(&d.driver_version));
            o.set("device_version", Json::str(&d.device_version));
            o.set("opencl_c_version", Json::str(&d.opencl_c_version));
            o.set("compute_units", Json::int(d.compute_units as i64));
            o.set("max_clock_mhz", Json::int(d.max_clock_mhz as i64));
            o.set(
                "max_work_group_size",
                Json::int(d.max_work_group_size as i64),
            );
            o.set("address_bits", Json::int(d.address_bits as i64));
            o.set(
                "global_memory_bytes",
                Json::int(d.global_memory_bytes as i64),
            );
            o.set("local_memory_bytes", Json::int(d.local_memory_bytes as i64));
            o
        })
        .collect();
    Json::Array(devices)
}

fn opencl_platforms_json() -> Json {
    let p = probe_opencl();
    Json::Array(
        p.platforms
            .iter()
            .map(|pl| {
                let mut o = Json::obj();
                o.set("index", Json::int(pl.index as i64));
                o.set("name", Json::str(&pl.name));
                o.set("vendor", Json::str(&pl.vendor));
                o.set("version", Json::str(&pl.version));
                o.set("gpu_devices", Json::int(pl.devices_gpu as i64));
                o.set("cpu_devices", Json::int(pl.devices_cpu as i64));
                o
            })
            .collect(),
    )
}

fn thread_env(name: &str) -> Json {
    match std::env::var(name) {
        Ok(v) => Json::str(v),
        Err(_) => Json::Null,
    }
}

fn environment_json() -> Json {
    let cpu = detect_cpu();
    let cuda = probe_cuda();
    let mut env = Json::obj();
    env.set("os", Json::str(std::env::consts::OS));
    env.set("arch", Json::str(std::env::consts::ARCH));
    env.set("cpu_architecture", Json::str(cpu.architecture));
    env.set("logical_cpus", Json::int(cpu.logical_cpus as i64));
    env.set("simd_backend", Json::str(cpu.simd_backend));
    env.set("cpu_sse2", Json::Bool(cpu.features.sse2));
    env.set("cpu_sse4_1", Json::Bool(cpu.features.sse4_1));
    env.set("cpu_sse4_2", Json::Bool(cpu.features.sse4_2));
    env.set("cpu_avx", Json::Bool(cpu.features.avx));
    env.set("cpu_avx2", Json::Bool(cpu.features.avx2));
    env.set("cpu_fma", Json::Bool(cpu.features.fma));
    env.set("cpu_neon", Json::Bool(cpu.features.neon));
    env.set("cuda_available", Json::Bool(cuda.available));
    env.set("cuda_reason", Json::str(cuda.reason));
    env.set("cuda_devices", Json::int(cuda.devices.len() as i64));
    env.set("cuda_driver_loaded", Json::Bool(cuda.driver_loaded));
    env.set(
        "cuda_driver_version",
        match cuda.driver_version {
            Some(v) => Json::int(v as i64),
            None => Json::Null,
        },
    );
    let opencl = probe_opencl();
    env.set("gpu_backend", Json::str("opencl"));
    env.set("opencl_available", Json::Bool(opencl.available));
    env.set("opencl_reason", Json::str(opencl.reason.clone()));
    env.set("opencl_devices", opencl_devices_json());
    env.set("opencl_platforms", opencl_platforms_json());
    env.set(
        "opencl_excluded_cpu_devices",
        Json::Array(
            opencl
                .excluded_cpu_devices
                .iter()
                .map(|s| Json::str(s))
                .collect(),
        ),
    );
    env.set(
        "build_profile",
        Json::str(if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }),
    );
    env.set(
        "target_pointer_width",
        Json::int(std::mem::size_of::<usize>() as i64 * 8),
    );
    env.set(
        "openblas_num_threads_env",
        thread_env("OPENBLAS_NUM_THREADS"),
    );
    env.set("omp_num_threads_env", thread_env("OMP_NUM_THREADS"));
    env.set("rayon_num_threads_env", thread_env("RAYON_NUM_THREADS"));
    env.set("nyx_num_threads_env", thread_env("NYXO_NUM_THREADS"));
    env.set(
        "nyx_tensor_threads",
        Json::int(nyx_tensor::cpu::configured_threads() as i64),
    );
    env.set("rustflags_env", thread_env("RUSTFLAGS"));
    env.set(
        "cargo_profile",
        Json::str(if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }),
    );
    env.set(
        "cargo_profile_settings",
        Json::str("release: lto=\"thin\", codegen-units=1 (workspace Cargo.toml)"),
    );
    let rustc = std::process::Command::new("rustc").arg("-Vv").output();
    match rustc {
        Ok(out) if out.status.success() => {
            env.set(
                "rustc_version",
                Json::str(String::from_utf8_lossy(&out.stdout).trim().to_string()),
            );
        }
        _ => env.set("rustc_version", Json::Null),
    }
    let cargo = std::process::Command::new("cargo").arg("-V").output();
    match cargo {
        Ok(out) if out.status.success() => {
            env.set(
                "cargo_version",
                Json::str(String::from_utf8_lossy(&out.stdout).trim().to_string()),
            );
        }
        _ => env.set("cargo_version", Json::Null),
    }
    if let Some(m) = crate::common::process_memory() {
        env.set(
            "process_working_set_bytes_at_start",
            Json::int(m.working_set as i64),
        );
    }
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    env.set("unix_time_utc", Json::int(secs as i64));
    env.set("harness_package", Json::str(env!("CARGO_PKG_NAME")));
    env.set("harness_version", Json::str(env!("CARGO_PKG_VERSION")));
    env.set("harness_crate", Json::str("benchmarks/ai/harness_m14"));
    env.set("row_family", Json::str("m5"));
    env.set("protocol_version", Json::str("14.0"));
    env.set(
        "timing_methodology_revision",
        Json::str(
            "Protocol 14.0 (identical timing methodology to Protocol 7.0/8.0/9.0/10.0/11.0/12.0/13.0): the timed region of every m5 row is only the subject call/launch; \
             result extraction, expected-value/finiteness/shape checks and fingerprints are \
             done before and after timing; per-rep raw timings are kept",
        ),
    );
    env
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out_path = "benchmarks/ai/results/nyxo_ai_bench.json".to_string();
    let mut only: Option<Vec<String>> = None;
    let mut export_model: Option<String> = None;
    let mut export_onnx: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                if i < args.len() {
                    out_path = args[i].clone();
                }
            }
            "--only" => {
                i += 1;
                if i < args.len() {
                    only = Some(args[i].split(',').map(|s| s.trim().to_string()).collect());
                }
            }
            "--export-model" => {
                i += 1;
                if i < args.len() {
                    export_model = Some(args[i].clone());
                }
            }
            "--export-onnx" => {
                i += 1;
                if i < args.len() {
                    export_onnx = Some(args[i].clone());
                }
            }
            other => {
                eprintln!("unknown argument: {}", other);
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if let Some(dir) = export_model {
        if let Err(e) = export::export_model(&dir) {
            eprintln!("model export failed: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(dir) = export_onnx {
        if let Err(e) = export::export_onnx(&dir) {
            eprintln!("ONNX export failed: {}", e);
            std::process::exit(1);
        }
        return;
    }
    let want = |name: &str| match &only {
        None => true,
        Some(list) => list.iter().any(|s| s == name),
    };

    let env = environment_json();
    let cpu = detect_cpu();
    let cuda = probe_cuda();
    println!("== NYXO AI benchmark harness (Protocol 14.0, harness_m14) ==");
    println!(
        "host: {} {} | cpu: {} logical, backend {}, avx={} avx2={} fma={}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        cpu.logical_cpus,
        cpu.simd_backend,
        cpu.features.avx,
        cpu.features.avx2,
        cpu.features.fma
    );
    println!(
        "profile: {}",
        if cfg!(debug_assertions) {
            "debug (timings not representative)"
        } else {
            "release"
        }
    );
    println!(
        "cuda: available={} reason={} devices={}",
        cuda.available,
        cuda.reason,
        cuda.devices.len()
    );
    let opencl = probe_opencl();
    println!(
        "opencl gpu: available={} reason={}",
        opencl.available, opencl.reason
    );
    for d in &opencl.devices {
        println!(
            "  gpu[{}]: {} | platform {} | driver {} | {} | {} compute units | {} MiB global | {} KiB local",
            d.index, d.name, d.platform_name, d.driver_version, d.device_version,
            d.compute_units, d.global_memory_bytes / (1024 * 1024), d.local_memory_bytes / 1024
        );
    }
    if !opencl.available {
        println!("note: the GPU section will be skipped (explicit reason above); CPU rows are never labelled GPU.");
    }
    if !cuda.available {
        println!(
            "note: CUDA backend is not compiled into this build; CUDA requests fail explicitly."
        );
    }
    println!();

    let mut rows: Vec<BenchRow> = Vec::new();
    let mut sections: Vec<(&str, Result<Vec<BenchRow>, String>)> = Vec::new();
    if want("numeric") {
        println!("-- numeric (CPU tensor kernels) --");
        sections.push(("numeric", numeric::run_numeric()));
    }
    if want("gpu") {
        println!();
        println!("-- gpu (real OpenCL GPU startup, transfers, kernels) --");
        sections.push(("gpu", gpu::run_gpu()));
    }
    if want("models") {
        println!();
        println!("-- models (small CausalLM inference) --");
        sections.push(("models", models::run_models()));
    }
    if want("train") {
        println!();
        println!("-- train (MLP / CausalLM training steps, AdamW) --");
        sections.push(("train", train::run_train()));
    }
    if want("agents") {
        println!();
        println!("-- agents (JSON, tools, workflows, RAG, vector search) --");
        sections.push(("agents", agents::run_agents()));
    }
    if want("media") {
        println!();
        println!("-- media (PNG decode/encode, bilinear resize, log-mel spectrogram) --");
        sections.push(("media", media::run_media()));
    }
    if want("data") {
        println!();
        println!("-- data (columnar CSV parse, filter, group-by, sort, inner join) --");
        sections.push(("data", data::run_data()));
    }
    if want("m4") {
        println!();
        println!("-- m4 (Mission 4 integrated layers + native AVI encode) --");
        sections.push(("m4", m4::run_m4()));
    }
    if want("m5") {
        println!();
        println!("-- m5 rows (Protocol 14.0 timing, same as Protocol 7.0: correctness checks outside timed closures) --");
        sections.push(("m5", m5::run_m5()));
    }

    let mut failed = false;
    for (name, result) in sections {
        match result {
            Ok(mut r) => rows.append(&mut r),
            Err(e) => {
                eprintln!("section '{}' FAILED: {}", name, e);
                failed = true;
            }
        }
    }
    if failed {
        eprintln!("benchmark harness failed; no results written");
        std::process::exit(1);
    }

    match write_results(&out_path, &env, &rows) {
        Ok(()) => println!("\nwrote {} benchmark rows to {}", rows.len(), out_path),
        Err(e) => {
            eprintln!("failed to write results: {}", e);
            std::process::exit(1);
        }
    }
}
