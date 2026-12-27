//! Permanent NYXO AI benchmark harness.
//!
//! Usage (from the repository root):
//!   cargo run --release --offline -p nyx_ai_bench -- --out benchmarks/ai/results/nyxo_ai_bench.json
//!
//! Sections: `numeric` (CPU tensor kernels, transformer block, tokenizer),
//! `models` (small CausalLM forward/decode/generation) and `agents`
//! (JSON, tool dispatch, workflows, streaming, vector search, RAG).

mod agents;
mod common;
mod models;
mod numeric;
mod train;

use std::time::{SystemTime, UNIX_EPOCH};

use nyx_json::Json;
use nyx_tensor::cpu::{detect_cpu, probe_cuda};

use crate::common::{write_results, BenchRow};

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
    env
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out_path = "benchmarks/ai/results/nyxo_ai_bench.json".to_string();
    let mut only: Option<Vec<String>> = None;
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
            other => {
                eprintln!("unknown argument: {}", other);
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let want = |name: &str| match &only {
        None => true,
        Some(list) => list.iter().any(|s| s == name),
    };

    let env = environment_json();
    let cpu = detect_cpu();
    let cuda = probe_cuda();
    println!("== NYXO AI benchmark harness ==");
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
    if !cuda.available {
        println!("note: GPU benchmarks are skipped on this host/build; CPU results are never labelled GPU.");
    }
    println!();

    let mut rows: Vec<BenchRow> = Vec::new();
    let mut sections: Vec<(&str, Result<Vec<BenchRow>, String>)> = Vec::new();
    if want("numeric") {
        println!("-- numeric (CPU tensor kernels) --");
        sections.push(("numeric", numeric::run_numeric()));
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
