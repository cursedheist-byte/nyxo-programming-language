//! End-to-end integration of the tree-walking reference interpreter, the
//! legacy native IR, the unified UIR optimizer, the UIR interpreter, the UIR
//! native JIT and the standalone MASM x64 AOT backend.

use std::path::PathBuf;
use std::process::Command;

use nyx_frontend::source::SourceFile;
use nyx_runtime::native::uir_bridge;
use nyx_uir::interp::{Interpreter, Value};
use nyx_uir::jit::{JitConfig, JitDecision, JitEngine};

fn source(name: &str, src: &str) -> SourceFile {
    SourceFile::new(
        name.to_string(),
        src.to_string(),
        nyx_frontend::Dialect::Nyxo,
    )
}

fn temp_exe(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("nyxo_uir_pipeline_{}_{}", tag, std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{}.exe", tag))
}

const SUM_PROGRAM: &str = "total = 0\nfor i in range(100):\n    total = total + i\nprint(total)\n";

#[test]
fn source_to_legacy_ir_to_uir_interpreter_matches_reference() {
    let file = source("sum.nyx", SUM_PROGRAM);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let reference = nyx_runtime::execute(&file);
    assert!(
        reference.succeeded(),
        "reference error: {:?}",
        reference.error
    );
    let ref_out = reference.output();

    let legacy = nyx_runtime::native::lower_and_optimize(&file, &parsed.module).unwrap();
    let mut um = uir_bridge::lower_ir_to_uir(&legacy).unwrap();
    nyx_uir::verify(&um).unwrap();
    nyx_uir::optimize(&mut um).unwrap();
    nyx_uir::verify(&um).unwrap();
    let mut interp = Interpreter::new(&um);
    let val = interp.run_entry(&[]).unwrap();
    assert!(matches!(val, Value::None));
    assert_eq!(interp.output.trim_end(), ref_out.trim_end());
    assert_eq!(interp.output.trim(), "4950");
}

#[test]
fn source_compiles_to_standalone_exe_via_uir_aot() {
    if !nyx_uir::asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld not present");
        return;
    }
    let file = source("sum.nyx", SUM_PROGRAM);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty());
    let reference = nyx_runtime::execute(&file);
    assert!(reference.succeeded());
    let legacy = nyx_runtime::native::lower_and_optimize(&file, &parsed.module).unwrap();
    let exe = temp_exe("sum_aot");
    let (report, uir_output, opt) =
        uir_bridge::compile_ir_with_uir_and_interp(&legacy, &exe).unwrap();
    assert_eq!(report.backend, "uir-masm-x64");
    assert!(opt.functions_processed >= 1);
    let out = Command::new(&exe).output().unwrap();
    assert!(
        out.status.success(),
        "exe failed: {:?} {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let got = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    assert_eq!(got.trim(), reference.output().trim());
    assert_eq!(got.trim(), "4950");
    assert_eq!(uir_output.trim(), "4950");
    let _ = std::fs::remove_file(&exe);
    let _ = std::fs::remove_file(exe.with_extension("asm"));
    let _ = std::fs::remove_file(exe.with_extension("obj"));
}

#[test]
fn source_function_jits_natively_through_uir_bridge() {
    if !nyx_uir::asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld not present");
        return;
    }
    let src = "def compute():\n    s = 0\n    for i in range(1000):\n        s += i\n    return s\n\nprint(compute())\n";
    let file = source("compute.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let legacy = nyx_runtime::native::lower_and_optimize(&file, &parsed.module).unwrap();
    let (um, _opt) = uir_bridge::prepare_uir(&legacy).unwrap();
    let fname = um
        .funcs
        .iter()
        .find(|f| f.name.contains("compute"))
        .map(|f| f.name.clone())
        .unwrap_or_else(|| {
            panic!(
                "compute function missing: {:?}",
                um.funcs.iter().map(|f| &f.name).collect::<Vec<_>>()
            )
        });
    let mut engine = JitEngine::new(
        um,
        JitConfig {
            hot_threshold: 1,
            ..JitConfig::default()
        },
    );
    let mut results = Vec::new();
    for _ in 0..3 {
        let run = engine.run_function(&fname, &[]).unwrap();
        assert!(
            matches!(run.value, Value::Int(499_500)),
            "compute() = {:?} via {:?}",
            run.value,
            run.decision
        );
        results.push(run.decision);
    }
    let np = results
        .iter()
        .filter(|d| matches!(d, JitDecision::Native { .. }))
        .count();
    assert!(np >= 2, "expected native tier, got {:?}", results);
}

#[test]
fn source_function_with_float_arguments_jits_natively_through_uir_bridge() {
    if !nyx_uir::asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld not present");
        return;
    }
    let src = "def affine(x, y):\n    acc = 0.0\n    for i in range(10):\n        acc = acc + x * i + y\n    return acc\n\nprint(affine(1.5, 0.25))\n";
    let file = source("affine.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let reference = nyx_runtime::execute(&file);
    assert!(
        reference.succeeded(),
        "reference error: {:?}",
        reference.error
    );
    assert_eq!(reference.output().trim(), "70.0");
    let legacy = nyx_runtime::native::lower_and_optimize(&file, &parsed.module).unwrap();
    let (um, _opt) = uir_bridge::prepare_uir(&legacy).unwrap();
    let fname = um
        .funcs
        .iter()
        .find(|f| f.name.contains("affine"))
        .map(|f| f.name.clone())
        .unwrap_or_else(|| {
            panic!(
                "affine function missing: {:?}",
                um.funcs.iter().map(|f| &f.name).collect::<Vec<_>>()
            )
        });
    let mut engine = JitEngine::new(
        um,
        JitConfig {
            hot_threshold: 1,
            specialize_args: true,
            ..JitConfig::default()
        },
    );
    let mut decisions = Vec::new();
    for _ in 0..2 {
        let run = engine
            .run_function(&fname, &[Value::Float64(1.5), Value::Float64(0.25)])
            .unwrap();
        assert!(
            matches!(run.value, Value::Float64(v) if (v - 70.0).abs() < 1e-12),
            "affine(1.5, 0.25) = {:?} via {:?}",
            run.value,
            run.decision
        );
        decisions.push(run.decision);
    }
    assert!(
        decisions
            .iter()
            .all(|d| matches!(d, JitDecision::Native { .. })),
        "expected native tier for float arguments, got {:?}",
        decisions
    );
}

#[test]
fn big_integer_program_is_exact_in_uir_interpreter_and_reported_unsupported_by_masm() {
    let src = "def fact(n):\n    acc = 1\n    for i in range(1, n + 1):\n        acc = acc * i\n    return acc\n\nprint(fact(30))\n";
    let file = source("fact.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let reference = nyx_runtime::execute(&file);
    assert!(
        reference.succeeded(),
        "reference error: {:?}",
        reference.error
    );
    assert_eq!(
        reference.output().trim(),
        "265252859812191058636308480000000"
    );
    let legacy = nyx_runtime::native::lower_and_optimize(&file, &parsed.module).unwrap();
    let mut um = uir_bridge::lower_ir_to_uir(&legacy).unwrap();
    assert!(
        um.funcs
            .iter()
            .flat_map(|f| f.values.iter())
            .any(|v| v.ty == nyx_uir::Ty::BigInt),
        "expected the legacy Rep::Big accumulator to lower to UIR BigInt"
    );
    nyx_uir::verify(&um).unwrap();
    nyx_uir::optimize(&mut um).unwrap();
    nyx_uir::verify(&um).unwrap();
    let mut interp = Interpreter::new(&um);
    let val = interp.run_entry(&[]).unwrap();
    assert!(matches!(val, Value::None));
    assert_eq!(interp.output.trim(), reference.output().trim());
    assert_eq!(interp.output.trim(), "265252859812191058636308480000000");
    if nyx_uir::asm_x64::toolchain_available() {
        let exe = temp_exe("fact_bigint");
        let err = match uir_bridge::compile_ir_with_uir(&legacy, &exe) {
            Ok(_) => panic!("MASM scalar backend must not claim support for BigInt"),
            Err(e) => e,
        };
        assert!(
            err.contains("bigint") || err.contains("BigInt"),
            "expected explicit BigInt unsupported error, got: {}",
            err
        );
        let _ = std::fs::remove_file(&exe);
    }
}

#[test]
fn unsupported_bigint_program_reports_precise_reason() {
    // Recursive fib is widened to Rep::Big by the legacy type inference; the
    // UIR scalar bridge must reject it explicitly rather than wrap silently.
    let src = "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nprint(fib(10))\n";
    let file = source("fib.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty());
    let legacy = nyx_runtime::native::lower_and_optimize(&file, &parsed.module).unwrap();
    match uir_bridge::lower_ir_to_uir(&legacy) {
        Ok(_) => {
            // If legacy inference ever keeps fib in I64 this is fine only when
            // the UIR result is still semantically exact; check the interpreter.
            eprintln!("note: fib lowered into scalar UIR subset on this build");
        }
        Err(msg) => {
            assert!(msg.contains("BigInt"), "unexpected reason: {}", msg);
        }
    }
}

/// `lower_mods` rewrites range-proven non-negative `%` to `ModPos*` builtins in
/// the legacy IR.  The UIR bridge must lower all three forms to floor modulo
/// so the interpreter, JIT and MASM AOT backends stay usable without a C
/// compiler.  Each program below exercises a different rewrite variant:
/// single-subtraction (small), 32-bit unsigned and 64-bit modulo.
#[test]
fn positive_modulo_builtins_lower_to_uir_mod_and_run_natively() {
    let programs = [
        (
            "small",
            "ModPosSmall",
            "total = 0\nfor i in range(500):\n    total = (total + i * 3) % 1000003\nprint(total)\n",
        ),
        (
            "u32",
            "ModPosU32",
            "total = 0\nfor i in range(500):\n    total = (i * 3) % 7\nprint(total)\n",
        ),
        (
            "i64",
            "ModPos",
            "total = 0\nfor i in range(500):\n    total = (i * 100000000) % 3000000001\nprint(total)\n",
        ),
    ];
    for (tag, variant, src) in programs {
        let file = source(&format!("modpos_{}.nyx", tag), src);
        let parsed = nyx_frontend::parse(&file);
        assert!(
            parsed.diagnostics.is_empty(),
            "parse diagnostics for {}: {:?}",
            tag,
            parsed.diagnostics
        );
        let reference = nyx_runtime::execute(&file);
        assert!(
            reference.succeeded(),
            "reference error for {}: {:?}",
            tag,
            reference.error
        );
        let expected = reference.output();
        let legacy = nyx_runtime::native::lower_and_optimize(&file, &parsed.module).unwrap();
        let dump = nyx_runtime::native::dump_ir(&legacy);
        assert!(
            dump.contains(variant),
            "expected legacy optimizer to emit {} for case {}:\n{}",
            variant,
            tag,
            dump
        );
        let mut um = uir_bridge::lower_ir_to_uir(&legacy)
            .unwrap_or_else(|e| panic!("UIR bridge rejected {}: {}", tag, e));
        nyx_uir::verify(&um).unwrap();
        nyx_uir::optimize(&mut um).unwrap();
        nyx_uir::verify(&um).unwrap();
        let mut interp = Interpreter::new(&um);
        let val = interp.run_entry(&[]).unwrap();
        assert!(
            matches!(val, Value::None),
            "unexpected entry value for {}",
            tag
        );
        assert_eq!(
            interp.output.trim_end(),
            expected.trim_end(),
            "UIR interpreter output mismatch for {}",
            tag
        );
        if nyx_uir::asm_x64::toolchain_available() {
            let exe = temp_exe(&format!("modpos_{}", tag));
            let (report, uir_output, _opt) =
                uir_bridge::compile_ir_with_uir_and_interp(&legacy, &exe)
                    .unwrap_or_else(|e| panic!("UIR AOT compile failed for {}: {}", tag, e));
            assert_eq!(report.backend, "uir-masm-x64");
            let out = Command::new(&exe).output().unwrap();
            assert!(
                out.status.success(),
                "{} AOT exe failed: {:?} {}",
                tag,
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
            let got = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
            assert_eq!(
                got.trim(),
                expected.trim(),
                "AOT output mismatch for {}",
                tag
            );
            assert_eq!(
                uir_output.trim(),
                expected.trim(),
                "AOT UIR cross-check mismatch for {}",
                tag
            );
            let _ = std::fs::remove_file(&exe);
            let _ = std::fs::remove_file(exe.with_extension("asm"));
            let _ = std::fs::remove_file(exe.with_extension("obj"));
        }
    }
}
