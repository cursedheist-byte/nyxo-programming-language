//! Mission 5 row family (originally Protocol 5.0), measured under
//! Protocol 7.0 timing methodology retained unchanged in `harness_m10`.
//!
//! Protocol 7.0 timing revision, retained by Protocol 10.0: the timed
//! region of every row is only the subject engine call or process launch.
//! Result extraction, expected-value comparison, finiteness/shape checks and
//! fingerprint computation are done by untimed probe calls before timing and
//! by post-timing validation of the final measured output.  Protocol 6.0
//! (`benchmarks/ai/harness`, frozen) ran several of those checks inside the
//! timed closures; those files are not modified.
//!
//! Rows cover the unified execution architecture:
//!
//! * scalar UIR programs executed by the reference interpreter, the tiered
//!   x86-64 JIT and a standalone MASM/AOT executable (AOT is timed as a
//!   complete subprocess launch);
//! * BigInt exact arithmetic through the UIR interpreter (`factorial(50)`)
//!   which is explicitly ineligible for the native scalar subset;
//! * a cross-domain UIR program mixing scalar, tensor and reduction
//!   instructions through the automatic strategy engine;
//! * an F64 elementwise chain executed before and after shared-optimizer
//!   fusion (6 separate tensor ops vs one FusedElementwise region);
//! * AIG graphs executed through both the legacy `nyx_aig` executor and the
//!   AIG → UIR → shared optimizer → UIR interpreter pipeline on identical
//!   inputs and kernels, producing paired legacy/UIR rows;
//! * one integrated `nyx_nn` + `nyx_autograd` training step (disclosed as not
//!   lowered to UIR in Mission 5).
//!
//! All rows run on CPU only.  No GPU row is emitted because UIR tensor
//! execution is CPU-resident; OpenCL graph execution lives in the separate
//! legacy `nyx_aig` GPU path and is not part of the unified UIR pipeline.

use std::time::Instant;

use nyx_aig::{CompiledGraph, ElemBinary, ElemExpr, ElemUnary, Graph, Op, ScalarOp as AigScalarOp};
use nyx_autograd::Var;
use nyx_json::Json;
use nyx_nn::layers::{Linear, Module as NnModule};
use nyx_nn::losses::mse_loss;
use nyx_nn::optim::{Optimizer, Sgd};
use nyx_tensor::{DType, Tensor};
use nyx_uir::interp::Value;
use nyx_uir::ir::*;
use nyx_uir::opt::OptReport;
use nyx_uir::strategy::{StrategyConfig, StrategyEngine, StrategyOverride};
use nyx_uir::{optimize, verify};

use crate::common::*;

const REPS: usize = 30;
const WARMUP: usize = 3;

fn e<D: std::fmt::Display>(err: D) -> String {
    err.to_string()
}

/// Time `warmup` unmeasured and `reps` measured calls of `f` and return the
/// timing plus the last measured output.  The timed region is exactly the
/// single `f()` call: elapsed time is read immediately when `f()` returns,
/// before the output is stored, inspected or dropped.  All correctness
/// checks are the caller's responsibility and run outside the timed loop.
fn time_last<T>(
    warmup: usize,
    reps: usize,
    mut f: impl FnMut() -> Result<T, String>,
) -> Result<(Timing, T), String> {
    for _ in 0..warmup {
        let warm = f()?;
        std::hint::black_box(&warm);
    }
    let mut raw = Vec::with_capacity(reps);
    let mut last: Option<T> = None;
    for _ in 0..reps {
        let t0 = Instant::now();
        let out = f()?;
        raw.push(t0.elapsed().as_secs_f64() * 1000.0);
        last = Some(out);
    }
    let last = last.ok_or_else(|| "time_last requires at least one measured rep".to_string())?;
    Ok((Timing::from_raw(raw), last))
}

/// Compare two finite-output fingerprints for equality.
fn same_fingerprint(a: &Fingerprint, b: &Fingerprint) -> bool {
    a.numel == b.numel && a.first == b.first && a.sum == b.sum && a.abs_sum == b.abs_sum
}

fn finalize(mut module: Module) -> Result<Module, String> {
    module.refresh_metadata();
    verify(&module).map_err(|err| format!("verify: {}", err))?;
    optimize(&mut module).map_err(|err| format!("optimize: {}", err))?;
    verify(&module).map_err(|err| format!("verify after optimize: {}", err))?;
    Ok(module)
}

fn int_const(f: &mut Function, b: BlockId, n: i64) -> ValueId {
    f.emit(b, Inst::Const(Const::Int(n)), Ty::Int)
}

fn f64_const(f: &mut Function, b: BlockId, x: f64) -> ValueId {
    f.emit(b, Inst::Const(Const::Float64(x)), Ty::Float64)
}

// ---------------------------------------------------------------------------
// Scalar UIR programs
// ---------------------------------------------------------------------------

/// `sum_{i=0..=N} i` as a zero-argument scalar `main() -> Int`.
fn sum_loop_module(n: i64) -> Module {
    let mut m = Module::new("m5_sum_loop");
    let mut f = Function::new("main", &[], Ty::Int);
    let n_v = int_const(&mut f, 0, n);
    let zero = int_const(&mut f, 0, 0);
    let one = int_const(&mut f, 0, 1);
    let c0 = f.emit(
        0,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: one,
            rhs: n_v,
        },
        Ty::Bool,
    );
    let loop_b = f.add_block("loop");
    let exit_b = f.add_block("exit");
    f.set_term(
        0,
        Term::CondBr {
            cond: c0,
            then_block: loop_b,
            else_block: exit_b,
        },
    );
    let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let s_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let next_i = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: i_phi,
            rhs: one,
        },
        Ty::Int,
    );
    let next_s = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s_phi,
            rhs: i_phi,
        },
        Ty::Int,
    );
    let cond = f.emit(
        loop_b,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: next_i,
            rhs: n_v,
        },
        Ty::Bool,
    );
    f.set_term(
        loop_b,
        Term::CondBr {
            cond,
            then_block: loop_b,
            else_block: exit_b,
        },
    );
    f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one), (loop_b, next_i)]);
    f.values[s_phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
    let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
    f.values[res as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
    f.set_term(exit_b, Term::Return(Some(res)));
    m.add_function(f);
    m.entry = Some("main".into());
    m
}

/// `for _ in 0..iters { x = x * 1.0001 + 0.5 }` returning `Float64`.
fn float_loop_module(iters: i64) -> Module {
    let mut m = Module::new("m5_float_loop");
    let mut f = Function::new("main", &[], Ty::Float64);
    let iters_v = int_const(&mut f, 0, iters);
    let one_i = int_const(&mut f, 0, 1);
    let x0 = f64_const(&mut f, 0, 0.0);
    let k = f64_const(&mut f, 0, 1.0001);
    let add = f64_const(&mut f, 0, 0.5);
    let c0 = f.emit(
        0,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: one_i,
            rhs: iters_v,
        },
        Ty::Bool,
    );
    let loop_b = f.add_block("loop");
    let exit_b = f.add_block("exit");
    f.set_term(
        0,
        Term::CondBr {
            cond: c0,
            then_block: loop_b,
            else_block: exit_b,
        },
    );
    let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let x_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Float64);
    let next_i = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: i_phi,
            rhs: one_i,
        },
        Ty::Int,
    );
    let prod = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Mul,
            lhs: x_phi,
            rhs: k,
        },
        Ty::Float64,
    );
    let next_x = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: prod,
            rhs: add,
        },
        Ty::Float64,
    );
    let cond = f.emit(
        loop_b,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: next_i,
            rhs: iters_v,
        },
        Ty::Bool,
    );
    f.set_term(
        loop_b,
        Term::CondBr {
            cond,
            then_block: loop_b,
            else_block: exit_b,
        },
    );
    f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
    f.values[x_phi as usize].inst = Inst::Phi(vec![(0, x0), (loop_b, next_x)]);
    let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::Float64);
    f.values[res as usize].inst = Inst::Phi(vec![(0, x0), (loop_b, next_x)]);
    f.set_term(exit_b, Term::Return(Some(res)));
    m.add_function(f);
    m.entry = Some("main".into());
    m
}

/// Exact factorial `n!` with `BigInt` accumulator.
fn bigint_factorial_module(n: i64) -> Module {
    let mut m = Module::new("m5_bigint_factorial");
    let mut f = Function::new("main", &[], Ty::BigInt);
    let n_v = int_const(&mut f, 0, n);
    let one_i = int_const(&mut f, 0, 1);
    let one_big = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
    let c0 = f.emit(
        0,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: one_i,
            rhs: n_v,
        },
        Ty::Bool,
    );
    let loop_b = f.add_block("loop");
    let exit_b = f.add_block("exit");
    f.set_term(
        0,
        Term::CondBr {
            cond: c0,
            then_block: loop_b,
            else_block: exit_b,
        },
    );
    let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let acc_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
    let i_big = f.emit(
        loop_b,
        Inst::Cast {
            value: i_phi,
            to: Ty::BigInt,
        },
        Ty::BigInt,
    );
    let next_acc = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Mul,
            lhs: acc_phi,
            rhs: i_big,
        },
        Ty::BigInt,
    );
    let next_i = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: i_phi,
            rhs: one_i,
        },
        Ty::Int,
    );
    let cond = f.emit(
        loop_b,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: next_i,
            rhs: n_v,
        },
        Ty::Bool,
    );
    f.set_term(
        loop_b,
        Term::CondBr {
            cond,
            then_block: loop_b,
            else_block: exit_b,
        },
    );
    f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
    f.values[acc_phi as usize].inst = Inst::Phi(vec![(0, one_big), (loop_b, next_acc)]);
    let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::BigInt);
    f.values[res as usize].inst = Inst::Phi(vec![(0, one_big), (loop_b, next_acc)]);
    f.set_term(exit_b, Term::Return(Some(res)));
    m.add_function(f);
    m.entry = Some("main".into());
    m
}

/// Scalar + tensor + reduction cross-domain program:
/// `32 * x + float(n)` via a `[4,4]` Splat, TensorScalar mul and Reduce sum.
fn cross_domain_module() -> Module {
    let mut m = Module::new("m5_cross_domain");
    let mut f = Function::new("main", &[("x", Ty::Float64), ("n", Ty::Int)], Ty::Float64);
    let x = f.params[0];
    let n = f.params[1];
    let tty = Ty::Tensor(TensorTy::owned(DType::F64, vec![4, 4], UDevice::Cpu));
    let t = f.emit(
        0,
        Inst::Splat {
            value: x,
            dtype: DType::F64,
            shape: vec![4, 4],
        },
        tty.clone(),
    );
    let scaled = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: t,
            scalar: 2.0,
        },
        tty,
    );
    let reduced_ty = Ty::Tensor(TensorTy::owned(DType::F64, vec![], UDevice::Cpu));
    let total = f.emit(
        0,
        Inst::Reduce {
            op: ReduceOp::Sum,
            value: scaled,
            axis: None,
            keepdim: false,
        },
        reduced_ty,
    );
    let s = f.emit(0, Inst::TensorToScalar { value: total }, Ty::Float64);
    let n_f = f.emit(
        0,
        Inst::Cast {
            value: n,
            to: Ty::Float64,
        },
        Ty::Float64,
    );
    let out = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s,
            rhs: n_f,
        },
        Ty::Float64,
    );
    f.set_term(0, Term::Return(Some(out)));
    m.add_function(f);
    m.entry = Some("main".into());
    m
}

/// Six-op F64 elementwise chain on a [64,256] tensor:
/// `1.25 * sigmoid(0.5 * tanh(x) + 0.75) + 0.1`.
/// Running the verified module unoptimized executes six separate tensor
/// instructions; the shared optimizer fuses the same chain into one
/// `FusedElementwise` expression (F64, single-use chain).
fn elem_chain_module() -> Module {
    let mut m = Module::new("m5_elem_chain");
    let out_ty = Ty::Tensor(TensorTy::owned(DType::F64, vec![64, 256], UDevice::Cpu));
    let param_ty = Ty::Tensor(TensorTy::param(DType::F64, vec![64, 256], UDevice::Cpu));
    let mut f = Function::new("main", &[("x", param_ty)], out_ty.clone());
    let x = f.params[0];
    let t1 = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Tanh,
            value: x,
        },
        out_ty.clone(),
    );
    let t2 = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: t1,
            scalar: 0.5,
        },
        out_ty.clone(),
    );
    let t3 = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Add,
            value: t2,
            scalar: 0.75,
        },
        out_ty.clone(),
    );
    let t4 = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Sigmoid,
            value: t3,
        },
        out_ty.clone(),
    );
    let t5 = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: t4,
            scalar: 1.25,
        },
        out_ty.clone(),
    );
    let t6 = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Add,
            value: t5,
            scalar: 0.1,
        },
        out_ty,
    );
    f.set_term(0, Term::Return(Some(t6)));
    m.add_function(f);
    m.entry = Some("main".into());
    m
}

fn make_engine(module: &Module, preferred: StrategyOverride) -> StrategyEngine {
    let mut cfg = StrategyConfig::default();
    cfg.preferred = preferred;
    StrategyEngine::new(module.clone(), cfg)
}

fn value_int(v: &Value) -> Result<i64, String> {
    match v {
        Value::Int(x) => Ok(*x),
        other => Err(format!("expected Int, got {}", other.type_name())),
    }
}

fn value_f64(v: &Value) -> Result<f64, String> {
    match v {
        Value::Float64(x) => Ok(*x),
        other => Err(format!("expected Float64, got {}", other.type_name())),
    }
}

fn value_bigint_decimal(v: &Value) -> Result<String, String> {
    match v {
        Value::BigInt(x) => Ok(x.to_string()),
        other => Err(format!("expected BigInt, got {}", other.type_name())),
    }
}

fn value_tensor(v: Value) -> Result<Tensor, String> {
    match v {
        Value::Tensor(t) => Ok(t),
        other => Err(format!("expected Tensor, got {}", other.type_name())),
    }
}

// ---------------------------------------------------------------------------
// Scalar benchmark rows
// ---------------------------------------------------------------------------

fn scalar_sum_row_interpreter(module: &Module, n: i64, expected: i64) -> Result<BenchRow, String> {
    let mut eng = make_engine(module, StrategyOverride::Interpreter);
    let name = "m5.uir.scalar.sum_loop.interpreter";
    // Correctness check before timing (untimed probe).
    let probe = eng.run_function("main", &[]).map_err(e)?;
    let probe_val = value_int(&probe.value)?;
    if probe_val != expected {
        return Err(format!(
            "{}: pre-timing got {} expected {}",
            name, probe_val, expected
        ));
    }
    let (timing, last) = time_last(WARMUP, REPS, || {
        let run = eng.run_function("main", &[]).map_err(e)?;
        Ok(run.value)
    })?;
    // Post-timing validation of the final measured output.
    let got = value_int(&last)?;
    if got != expected {
        return Err(format!(
            "{}: post-timing got {} expected {}",
            name, got, expected
        ));
    }
    let rate = 1000.0 / timing.median_ms;
    let extra = vec![
        ("result_value".to_string(), Json::int(expected)),
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_uir::strategy Interpreter (reference SSA interpreter)"),
        ),
        ("loop_n".to_string(), Json::int(n)),
    ];
    Ok(row_from_timing(
        name,
        "uir_scalar",
        "n=200000",
        "int64",
        WARMUP,
        timing,
        rate,
        "ops/s",
        None,
        None,
        extra,
        "zero-argument UIR main() computes sum(0..=200000) in 64-bit wrapping Int on the reference interpreter; result exact",
    ))
}

fn scalar_sum_row_jit(module: &Module, n: i64, expected: i64) -> Result<BenchRow, String> {
    let mut eng = make_engine(module, StrategyOverride::Jit);
    let name = "m5.uir.scalar.sum_loop.jit";
    for _ in 0..WARMUP {
        let run = eng.run_function("main", &[]).map_err(e)?;
        let got = value_int(&run.value)?;
        if got != expected {
            return Err(format!(
                "{}: warmup got {} expected {}",
                name, got, expected
            ));
        }
    }
    if !eng.jit_engine().is_compiled("main") {
        return Err(format!("{}: JIT did not compile main during warmup", name));
    }
    let (timing, last) = time_last(0, REPS, || {
        let run = eng.run_function("main", &[]).map_err(e)?;
        Ok(run.value)
    })?;
    let got = value_int(&last)?;
    if got != expected {
        return Err(format!(
            "{}: post-timing got {} expected {}",
            name, got, expected
        ));
    }
    let profile = eng
        .jit_engine()
        .profile("main")
        .ok_or_else(|| format!("{}: missing JIT profile", name))?;
    if profile.native == 0 {
        return Err(format!("{}: no native JIT executions recorded", name));
    }
    let extra = vec![
        ("result_value".to_string(), Json::int(expected)),
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_uir::jit native x86-64 DLL tier (hot_threshold=1)"),
        ),
        ("jit_compiled".to_string(), Json::Bool(true)),
        (
            "jit_native_calls".to_string(),
            Json::int(profile.native as i64),
        ),
        ("loop_n".to_string(), Json::int(n)),
    ];
    let rate = 1000.0 / timing.median_ms;
    Ok(row_from_timing(
        name,
        "uir_scalar",
        "n=200000",
        "int64",
        WARMUP,
        timing,
        rate,
        "ops/s",
        None,
        None,
        extra,
        "same UIR module and shared optimizer as the interpreter row; hot main compiled to x86-64 via MASM+ld DLL and invoked natively; JIT compilation happens in warm-up and is excluded",
    ))
}

fn scalar_sum_row_aot(module: &Module, n: i64, expected: i64) -> Result<BenchRow, String> {
    let name = "m5.uir.scalar.sum_loop.aot";
    let eng = make_engine(module, StrategyOverride::Aot);
    let dir = std::env::temp_dir().join(format!("nyxo_m5_aot_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(e)?;
    let exe = dir.join("sum_loop.exe");
    let report = eng.compile_aot(&exe).map_err(e)?;
    let launch = || -> Result<std::process::Output, String> {
        std::process::Command::new(&exe)
            .output()
            .map_err(|err| format!("launch {}: {}", exe.display(), err))
    };
    let parse_output = |out: &std::process::Output| -> Result<i64, String> {
        if !out.status.success() {
            return Err(format!(
                "{}: AOT executable exited {:?}: {}",
                name,
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
        text.parse::<i64>()
            .map_err(|err| format!("{}: bad AOT stdout {:?}: {}", name, text, err))
    };
    // Correctness check before timing (untimed probe launch).
    let probe_out = launch()?;
    let probe_val = parse_output(&probe_out)?;
    if probe_val != expected {
        return Err(format!(
            "{}: pre-timing got {} expected {}",
            name, probe_val, expected
        ));
    }
    let (timing, last_out) = time_last(WARMUP, REPS, || launch())?;
    let got = parse_output(&last_out)?;
    if got != expected {
        return Err(format!(
            "{}: post-timing got {} expected {}",
            name, got, expected
        ));
    }
    let _ = std::fs::remove_dir_all(&dir);
    let extra = vec![
        ("result_value".to_string(), Json::int(expected)),
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_uir::asm_x64 standalone MASM executable (subprocess e2e)"),
        ),
        ("aot_subprocess".to_string(), Json::Bool(true)),
        (
            "aot_instructions".to_string(),
            Json::int(report.instructions as i64),
        ),
        (
            "aot_entry_printed_result".to_string(),
            Json::Bool(report.entry_printed_result),
        ),
        ("loop_n".to_string(), Json::int(n)),
    ];
    let rate = 1000.0 / timing.median_ms;
    Ok(row_from_timing(
        name,
        "uir_scalar",
        "n=200000",
        "int64",
        WARMUP,
        timing,
        rate,
        "ops/s",
        None,
        None,
        extra,
        "same UIR module compiled once to a standalone MASM/COFF executable; each measured sample is a complete process launch (CreateProcess + CRT + main + stdout), excluded compile; stdout must equal the expected integer",
    ))
}

fn scalar_bigint_row() -> Result<BenchRow, String> {
    let name = "m5.uir.bigint.factorial50.interpreter";
    let module = finalize(bigint_factorial_module(50))?;
    let expected = "30414093201713378043612608166064768844377641568960512000000000000";
    let mut eng = make_engine(&module, StrategyOverride::Interpreter);
    // Correctness check before timing (untimed probe).
    let probe = eng.run_function("main", &[]).map_err(e)?;
    let probe_dec = value_bigint_decimal(&probe.value)?;
    if probe_dec != expected {
        return Err(format!(
            "{}: pre-timing got {} expected {}",
            name, probe_dec, expected
        ));
    }
    let (timing, last) = time_last(WARMUP, REPS, || {
        let run = eng.run_function("main", &[]).map_err(e)?;
        Ok(run.value)
    })?;
    // Post-timing validation of the final measured output.
    let got = value_bigint_decimal(&last)?;
    if got != expected {
        return Err(format!(
            "{}: post-timing got {} expected {}",
            name, got, expected
        ));
    }
    let rate = 1000.0 / timing.median_ms;
    let extra = vec![
        ("result_decimal".to_string(), Json::str(expected)),
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_uir::strategy Interpreter (BigInt via num-bigint; JIT/AOT ineligible)"),
        ),
        ("loop_n".to_string(), Json::int(50)),
        ("native_subset".to_string(), Json::Bool(false)),
    ];
    Ok(row_from_timing(
        name,
        "uir_scalar",
        "n=50",
        "bigint",
        WARMUP,
        timing,
        rate,
        "ops/s",
        None,
        None,
        extra,
        "exact 50! computed with arbitrary-precision BigInt in the reference UIR interpreter; the MASM AOT/JIT scalar subset explicitly rejects BigInt, so no native row is claimed",
    ))
}

fn scalar_float_loop_row() -> Result<BenchRow, String> {
    let name = "m5.uir.scalar.float_loop.jit";
    let iters = 200_000i64;
    let module = finalize(float_loop_module(iters))?;
    let mut eng = make_engine(&module, StrategyOverride::Jit);
    let mut expected: Option<f64> = None;
    for _ in 0..WARMUP {
        let run = eng.run_function("main", &[]).map_err(e)?;
        expected = Some(value_f64(&run.value)?);
    }
    let expected = expected.ok_or_else(|| format!("{}: no warmup result", name))?;
    if !expected.is_finite() {
        return Err(format!("{}: non-finite result {}", name, expected));
    }
    if !eng.jit_engine().is_compiled("main") {
        return Err(format!("{}: JIT did not compile main during warmup", name));
    }
    let (timing, last) = time_last(0, REPS, || {
        let run = eng.run_function("main", &[]).map_err(e)?;
        Ok(run.value)
    })?;
    let got = value_f64(&last)?;
    if got.to_bits() != expected.to_bits() {
        return Err(format!(
            "{}: post-timing got {:.17e} expected {:.17e}",
            name, got, expected
        ));
    }
    let profile = eng
        .jit_engine()
        .profile("main")
        .ok_or_else(|| format!("{}: missing JIT profile", name))?;
    if profile.native == 0 {
        return Err(format!("{}: no native JIT executions recorded", name));
    }
    let rate = 1000.0 / timing.median_ms;
    let extra = vec![
        ("result_value".to_string(), Json::float(expected)),
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_uir::jit native x86-64 DLL tier (Float64 loop)"),
        ),
        ("jit_compiled".to_string(), Json::Bool(true)),
        (
            "jit_native_calls".to_string(),
            Json::int(profile.native as i64),
        ),
        ("loop_iters".to_string(), Json::int(iters)),
    ];
    Ok(row_from_timing(
        name,
        "uir_scalar",
        "iters=200000",
        "float64",
        WARMUP,
        timing,
        rate,
        "ops/s",
        None,
        None,
        extra,
        "zero-argument Float64 loop x = x*1.0001 + 0.5 for 200000 iterations compiled by the tiered UIR JIT; bit-exact compared with the Python float64 reference loop",
    ))
}

// ---------------------------------------------------------------------------
// Cross-domain and training rows
// ---------------------------------------------------------------------------

fn cross_domain_row() -> Result<BenchRow, String> {
    let name = "m5.uir.cross_domain.scalar_tensor_mix";
    let module = finalize(cross_domain_module())?;
    let mut eng = make_engine(&module, StrategyOverride::Auto);
    let planned = eng
        .plan
        .function("main")
        .ok_or_else(|| format!("{}: missing plan for main", name))?
        .kind
        .name()
        .to_string();
    if planned != "tensor-interpreter" {
        return Err(format!(
            "{}: expected tensor-interpreter plan, got {}",
            name, planned
        ));
    }
    let args = [Value::Float64(1.5), Value::Int(7)];
    let expected = 32.0 * 1.5 + 7.0;
    let mut actual = String::new();
    for _ in 0..WARMUP {
        let run = eng.run_function("main", &args).map_err(e)?;
        let got = value_f64(&run.value)?;
        if (got - expected).abs() > 1e-12 {
            return Err(format!("{}: got {} expected {}", name, got, expected));
        }
        actual = run.strategy.name().to_string();
    }
    let (timing, last) = time_last(0, REPS, || {
        let run = eng.run_function("main", &args).map_err(e)?;
        Ok(run.value)
    })?;
    let got = value_f64(&last)?;
    if (got - expected).abs() > 1e-12 {
        return Err(format!(
            "{}: post-timing got {} expected {}",
            name, got, expected
        ));
    }
    let rate = 1000.0 / timing.median_ms;
    let extra = vec![
        ("result_value".to_string(), Json::float(expected)),
        ("planned_strategy".to_string(), Json::str(planned)),
        ("actual_strategy".to_string(), Json::str(actual)),
        (
            "program".to_string(),
            Json::str("Splat f64[4,4] -> TensorScalar Mul 2.0 -> Reduce Sum -> TensorToScalar -> Add Cast(n Int->f64)"),
        ),
        ("nyxo_engine".to_string(), Json::str("nyx_uir strategy engine / tensor interpreter (CPU)")),
    ];
    Ok(row_from_timing(
        name,
        "uir_cross_domain",
        "scalar f64 + tensor[4,4] f64 reduce + int",
        "mixed float64/int64",
        WARMUP,
        timing,
        rate,
        "ops/s",
        None,
        None,
        extra,
        "one verified/optimized UIR module mixes scalar float, tensor Splat/TensorScalar/Reduce and an Int->Float cast; automatic strategy selects tensor-interpreter and executes entirely on CPU; matched against a manual NumPy float64 equivalent",
    ))
}

fn elem_chain_row(
    module: &Module,
    optimized: bool,
    opt: Option<&OptReport>,
) -> Result<BenchRow, String> {
    let name = if optimized {
        "m5.uir.tensor.elem_chain.fused"
    } else {
        "m5.uir.tensor.elem_chain.unfused"
    };
    let mut eng = make_engine(module, StrategyOverride::Auto);
    let planned = eng
        .plan
        .function("main")
        .ok_or_else(|| format!("{}: missing plan for main", name))?
        .kind
        .name()
        .to_string();
    if planned != "tensor-interpreter" {
        return Err(format!(
            "{}: expected tensor-interpreter plan, got {}",
            name, planned
        ));
    }
    let input = det_tensor(&[64, 256], 620, 2.0, DType::F64)?;
    let args = [Value::Tensor(input)];
    // Untimed probe: strategy, shape, finiteness and fingerprint before timing.
    let probe = eng.run_function("main", &args).map_err(e)?;
    let actual = probe.strategy.name().to_string();
    let probe_tensor = value_tensor(probe.value)?;
    if probe_tensor.shape() != [64, 256] {
        return Err(format!(
            "{}: pre-timing bad output shape {:?}",
            name,
            probe_tensor.shape()
        ));
    }
    for v in probe_tensor.to_vec_f64() {
        if !v.is_finite() {
            return Err(format!("{}: pre-timing non-finite output", name));
        }
    }
    let probe_fp = fingerprint(&probe_tensor);
    let (timing, last) = time_last(WARMUP, REPS, || {
        let run = eng.run_function("main", &args).map_err(e)?;
        Ok(run.value)
    })?;
    // Post-timing validation of the final measured output.
    let out = value_tensor(last)?;
    if out.shape() != [64, 256] {
        return Err(format!(
            "{}: post-timing bad output shape {:?}",
            name,
            out.shape()
        ));
    }
    for v in out.to_vec_f64() {
        if !v.is_finite() {
            return Err(format!("{}: post-timing non-finite output", name));
        }
    }
    if actual != planned {
        return Err(format!("{}: plan {} but actual {}", name, planned, actual));
    }
    let fp = fingerprint(&out);
    if !same_fingerprint(&fp, &probe_fp) {
        return Err(format!(
            "{}: measured output fingerprint differs from pre-timing probe",
            name
        ));
    }
    let mut extra = vec![
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_uir strategy engine / tensor interpreter (CPU, FusedElementwise)"),
        ),
        ("planned_strategy".to_string(), Json::str(planned.clone())),
        ("actual_strategy".to_string(), Json::str(actual)),
        ("optimizer_applied".to_string(), Json::Bool(optimized)),
        (
            "program".to_string(),
            Json::str("64x256 f64: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1"),
        ),
    ];
    if let Some(rep) = opt {
        extra.extend([
            (
                "fused_regions_created".to_string(),
                Json::int(rep.fused_regions_created as i64),
            ),
            (
                "elementwise_ops_fused".to_string(),
                Json::int(rep.elementwise_ops_fused as i64),
            ),
            (
                "optimizer_rounds".to_string(),
                Json::int(rep.optimizer_rounds as i64),
            ),
            (
                "memory_slots_reused".to_string(),
                Json::int(rep.memory_slots_reused as i64),
            ),
            (
                "memory_peak_bytes".to_string(),
                Json::int(rep.memory_peak_bytes as i64),
            ),
            (
                "memory_naive_bytes".to_string(),
                Json::int(rep.memory_naive_bytes as i64),
            ),
        ]);
    } else {
        extra.extend([
            ("fused_regions_created".to_string(), Json::int(0)),
            ("elementwise_ops_fused".to_string(), Json::int(0)),
            ("optimizer_rounds".to_string(), Json::int(0)),
        ]);
    }
    let rate = 1000.0 / timing.median_ms;
    let notes = if optimized {
        "verified UIR module after the shared optimizer fused the 6-op F64 chain into one FusedElementwise region; tensor interpreter executes the fused region on CPU; matched against manual NumPy float64 chain; compilation/optimization excluded by warm-up"
    } else {
        "identical verified UIR module without optimizer pass (no fusion): tensor interpreter executes six separate elementwise tensor instructions on CPU; matched against manual NumPy float64 chain; warm-up excluded"
    };
    Ok(row_from_timing(
        name,
        "uir_tensor_fusion",
        "64x256 f64 6-op chain: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1",
        "float64",
        WARMUP,
        timing,
        rate,
        "ops/s",
        None,
        Some(fp),
        extra,
        notes,
    ))
}

fn training_row() -> Result<BenchRow, String> {
    let name = "m5.train.linear_mse_step.b32x64_f32";
    // Deterministic explicit weights so the Python manual NumPy reference
    // reproduces the identical initial model (seeds 701/702), data (703) and
    // target (704).
    let w = det_tensor(&[64, 64], 701, 0.125, DType::F32)?;
    let b = det_tensor(&[64], 702, 0.1, DType::F32)?;
    let lin = Linear::from_tensors(w, Some(b)).map_err(e)?;
    let params = lin.parameters();
    let param_count: usize = params.iter().map(|p| p.numel()).sum();
    let mut opt = Sgd::new(params, 0.05).map_err(e)?;
    let x = Var::new(det_tensor(&[32, 64], 703, 0.5, DType::F32)?, false);
    let target = Var::new(det_tensor(&[32, 64], 704, 0.5, DType::F32)?, false);
    let mut step = || -> Result<f64, String> {
        opt.zero_grad();
        let y = lin.forward(&x).map_err(e)?;
        let loss = mse_loss(&y, &target, "mean").map_err(e)?;
        let val = loss.item_f64().map_err(e)?;
        loss.backward().map_err(e)?;
        opt.step();
        Ok(val)
    };
    for _ in 0..WARMUP {
        let _ = step()?;
    }
    let mut raw = Vec::with_capacity(REPS);
    let mut first: Option<f64> = None;
    let mut last = 0.0f64;
    for _ in 0..REPS {
        let t0 = Instant::now();
        let val = step()?;
        raw.push(t0.elapsed().as_secs_f64() * 1000.0);
        if first.is_none() {
            first = Some(val);
        }
        last = val;
    }
    let first = first.ok_or_else(|| format!("{}: no loss recorded", name))?;
    if !first.is_finite() || !last.is_finite() {
        return Err(format!("{}: non-finite loss {} -> {}", name, first, last));
    }
    if !(last < first) {
        return Err(format!(
            "{}: loss did not decrease ({} -> {})",
            name, first, last
        ));
    }
    let timing = Timing::from_raw(raw);
    let rate = 1000.0 / timing.median_ms;
    let extra = vec![
        ("parameters".to_string(), Json::int(param_count as i64)),
        ("loss_first_measured".to_string(), Json::float(first)),
        ("loss_last_measured".to_string(), Json::float(last)),
        ("loss_decreased".to_string(), Json::Bool(true)),
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_nn::Linear + nyx_nn::losses::mse_loss + nyx_autograd + Sgd"),
        ),
        ("lowered_to_uir".to_string(), Json::Bool(false)),
    ];
    Ok(row_from_timing(
        name,
        "training_workflow",
        "batch=32, in=64, out=64, MSE, SGD lr=0.05",
        "float32",
        WARMUP,
        timing,
        rate,
        "steps/s",
        None,
        None,
        extra,
        "complete sequential training step (zero_grad, Linear forward, MSE loss, reverse-mode backward, SGD update) using nyx_nn + nyx_autograd with explicit det_tensor weights (seeds 701/702) so the manual NumPy reference matches; autograd/training is NOT lowered to UIR in Mission 5 and is disclosed as an integrated workflow row, not a UIR-pipeline row",
    ))
}

// ---------------------------------------------------------------------------
// AIG → UIR / legacy paired rows
// ---------------------------------------------------------------------------

struct AigFixture {
    key: &'static str,
    shape: &'static str,
    category: &'static str,
    note: &'static str,
    graph: Graph,
    inputs: Vec<Tensor>,
    flops: Option<f64>,
}

fn f32_input(shape: &[usize], seed: u64, scale: f32) -> Result<Tensor, String> {
    det_tensor(shape, seed, scale, DType::F32)
}

fn finish_graph(mut g: Graph, out: nyx_aig::NodeId) -> Result<Graph, String> {
    g.set_outputs(&[out]).map_err(e)?;
    Ok(g)
}

fn build_aig_fixtures() -> Result<Vec<AigFixture>, String> {
    let mut out = Vec::new();

    // 1. 256x256 f32 matmul.
    {
        let mut g = Graph::new();
        let a = g.input("a", &[256, 256], DType::F32).map_err(e)?;
        let b = g.input("b", &[256, 256], DType::F32).map_err(e)?;
        let y = g.matmul(a, b).map_err(e)?;
        out.push(AigFixture {
            key: "matmul.256x256_f32",
            shape: "256x256 @ 256x256",
            category: "aig_matmul",
            note: "2-D f32 matmul routed through the same nyx_tensor GEMM kernel in both executors",
            graph: finish_graph(g, y)?,
            inputs: vec![
                f32_input(&[256, 256], 601, 0.5)?,
                f32_input(&[256, 256], 602, 0.5)?,
            ],
            flops: Some(2.0 * 256.0 * 256.0 * 256.0),
        });
    }

    // 2. Row-wise softmax [64,512].
    {
        let mut g = Graph::new();
        let x = g.input("x", &[64, 512], DType::F32).map_err(e)?;
        let y = g.softmax(x, 1).map_err(e)?;
        out.push(AigFixture {
            key: "softmax.64x512_f32",
            shape: "rows=64, cols=512, axis=1",
            category: "aig_softmax",
            note: "row-wise Softmax axis=1; legacy kernel vs AIG->UIR interpreter",
            graph: finish_graph(g, y)?,
            inputs: vec![f32_input(&[64, 512], 603, 2.0)?],
            flops: Some(5.0 * 64.0 * 512.0),
        });
    }

    // 3. LayerNorm [64,256] with affine weight/bias.
    {
        let mut g = Graph::new();
        let x = g.input("x", &[64, 256], DType::F32).map_err(e)?;
        let w = g.input("w", &[256], DType::F32).map_err(e)?;
        let b = g.input("b", &[256], DType::F32).map_err(e)?;
        let y = g.layer_norm(x, Some(w), Some(b), &[256], 1e-5).map_err(e)?;
        out.push(AigFixture {
            key: "layernorm.64x256_f32",
            shape: "rows=64, cols=256, eps=1e-5",
            category: "aig_norm",
            note: "LayerNorm over last dim=256 with affine weight/bias and eps=1e-5",
            graph: finish_graph(g, y)?,
            inputs: vec![
                f32_input(&[64, 256], 604, 1.0)?,
                det_scaled_tensor(&[256], 605, 0.25, 1.0, DType::F32)?,
                f32_input(&[256], 606, 0.1)?,
            ],
            flops: Some(6.0 * 64.0 * 256.0),
        });
    }

    // 4. RmsNorm [64,256] with affine weight.
    {
        let mut g = Graph::new();
        let x = g.input("x", &[64, 256], DType::F32).map_err(e)?;
        let w = g.input("w", &[256], DType::F32).map_err(e)?;
        let y = g.rms_norm(x, Some(w), &[256], 1e-5).map_err(e)?;
        out.push(AigFixture {
            key: "rmsnorm.64x256_f32",
            shape: "rows=64, cols=256, eps=1e-5",
            category: "aig_norm",
            note: "RMSNorm over last dim=256 with affine weight and eps=1e-5",
            graph: finish_graph(g, y)?,
            inputs: vec![
                f32_input(&[64, 256], 607, 1.0)?,
                det_scaled_tensor(&[256], 608, 0.25, 1.0, DType::F32)?,
            ],
            flops: Some(5.0 * 64.0 * 256.0),
        });
    }

    // 5. MLP: [32,256] -> Linear(256,512) -> ReLU -> Linear(512,256).
    {
        let mut g = Graph::new();
        let x = g.input("x", &[32, 256], DType::F32).map_err(e)?;
        let w1 = g.input("w1", &[256, 512], DType::F32).map_err(e)?;
        let b1 = g.input("b1", &[512], DType::F32).map_err(e)?;
        let w2 = g.input("w2", &[512, 256], DType::F32).map_err(e)?;
        let b2 = g.input("b2", &[256], DType::F32).map_err(e)?;
        let h = g.matmul(x, w1).map_err(e)?;
        let h = g.add_op(h, b1).map_err(e)?;
        let h = g.unary(ElemUnary::Relu, h).map_err(e)?;
        let y = g.matmul(h, w2).map_err(e)?;
        let y = g.add_op(y, b2).map_err(e)?;
        out.push(AigFixture {
            key: "mlp_relu.32x256x512_f32",
            shape: "32x256 -> 512 -> 256, ReLU",
            category: "aig_mlp",
            note: "two Linear layers with broadcast bias and ReLU; AIG optimizer may fuse elementwise epilogues",
            graph: finish_graph(g, y)?,
            inputs: vec![
                f32_input(&[32, 256], 609, 0.5)?,
                f32_input(&[256, 512], 610, 0.125)?,
                f32_input(&[512], 611, 0.1)?,
                f32_input(&[512, 256], 612, 0.125)?,
                f32_input(&[256], 613, 0.1)?,
            ],
            flops: Some(2.0 * 32.0 * 256.0 * 512.0 + 2.0 * 32.0 * 512.0 * 256.0),
        });
    }

    // 6. Embedding table lookup: weight [1024,64], idx [32,8].
    {
        let mut g = Graph::new();
        let w = g.input("w", &[1024, 64], DType::F32).map_err(e)?;
        let idx = g.input("idx", &[32, 8], DType::I64).map_err(e)?;
        let y = g.embedding(w, idx).map_err(e)?;
        out.push(AigFixture {
            key: "embedding.1024x64_idx32x8_f32",
            shape: "vocab=1024, dim=64, idx=32x8",
            category: "aig_embedding",
            note: "embedding gather from [1024,64] table with 2-D int64 indices [32,8]",
            graph: finish_graph(g, y)?,
            inputs: vec![f32_input(&[1024, 64], 614, 0.5)?, det_indices(32, 8, 1024)],
            flops: None,
        });
    }

    // 7. Single-head self-attention: softmax(Q K^T * 0.125) V.
    {
        let mut g = Graph::new();
        let q = g.input("q", &[64, 64], DType::F32).map_err(e)?;
        let k = g.input("k", &[64, 64], DType::F32).map_err(e)?;
        let v = g.input("v", &[64, 64], DType::F32).map_err(e)?;
        let kt = g.transpose(k, 0, 1).map_err(e)?;
        let scores = g.matmul(q, kt).map_err(e)?;
        let scaled = g.scalar(AigScalarOp::Mul, scores, 0.125).map_err(e)?;
        let probs = g.softmax(scaled, 1).map_err(e)?;
        let y = g.matmul(probs, v).map_err(e)?;
        out.push(AigFixture {
            key: "attention_single_head.64x64_f32",
            shape: "seq=64, dim=64, single head, scale=0.125",
            category: "aig_attention",
            note: "single-head self-attention composed of Transpose, MatMul, scalar scale, Softmax and MatMul",
            graph: finish_graph(g, y)?,
            inputs: vec![
                f32_input(&[64, 64], 615, 0.5)?,
                f32_input(&[64, 64], 616, 0.5)?,
                f32_input(&[64, 64], 617, 0.5)?,
            ],
            flops: Some(2.0 * 2.0 * 64.0 * 64.0 * 64.0 + 5.0 * 64.0 * 64.0),
        });
    }

    // 8. Fused elementwise expression tanh(x) + 0.5*y.
    {
        let mut g = Graph::new();
        let x = g.input("x", &[64, 256], DType::F32).map_err(e)?;
        let y = g.input("y", &[64, 256], DType::F32).map_err(e)?;
        let expr = ElemExpr::Binary(
            ElemBinary::Add,
            Box::new(ElemExpr::Unary(
                ElemUnary::Tanh,
                Box::new(ElemExpr::Input(0)),
            )),
            Box::new(ElemExpr::Scalar(
                AigScalarOp::Mul,
                0.5,
                Box::new(ElemExpr::Input(1)),
            )),
        );
        let z = g.add(Op::FusedElem(expr), &[x, y]).map_err(e)?;
        out.push(AigFixture {
            key: "fused_elementwise.64x256_f32",
            shape: "64x256 tanh(x)+0.5*y",
            category: "aig_elementwise",
            note: "explicit fused elementwise expression tanh(x)+0.5*y; legacy fused kernel vs UIR FusedElementwise",
            graph: finish_graph(g, z)?,
            inputs: vec![
                f32_input(&[64, 256], 618, 0.5)?,
                f32_input(&[64, 256], 619, 0.5)?,
            ],
            flops: Some(4.0 * 64.0 * 256.0),
        });
    }

    Ok(out)
}

fn finite_tensor(t: &Tensor, what: &str) -> Result<(), String> {
    for v in t.to_vec_f64() {
        if !v.is_finite() {
            return Err(format!("{} produced a non-finite value", what));
        }
    }
    Ok(())
}

fn run_aig_pair(fx: &AigFixture) -> Result<Vec<BenchRow>, String> {
    let legacy_name = format!("m5.aig_legacy.{}", fx.key);
    let uir_name = format!("m5.aig_uir.{}", fx.key);
    let inputs = fx.inputs.clone();

    let mut legacy = CompiledGraph::compile(&fx.graph).map_err(e)?;
    let mut uir = CompiledGraph::compile(&fx.graph).map_err(e)?;
    let legacy_meta = legacy.report.clone();
    let (uir_module, uir_opt) = nyx_aig::compile_graph_to_uir(&fx.graph).map_err(e)?;
    let uir_values_after: usize = uir_module.funcs.iter().map(|f| f.values.len()).sum();

    // Legacy executor row.  Correctness validation is outside the timed
    // closure: an untimed probe runs first, then the timed closure is only
    // `legacy.run_legacy(&inputs)`, and the final measured output is
    // validated after timing.
    let probe_legacy = legacy.run_legacy(&inputs).map_err(e)?;
    if probe_legacy.len() != 1 {
        return Err(format!(
            "{}: pre-timing expected 1 output, got {}",
            legacy_name,
            probe_legacy.len()
        ));
    }
    finite_tensor(&probe_legacy[0], &format!("{} (pre-timing)", legacy_name))?;
    let probe_legacy_fp = fingerprint(&probe_legacy[0]);
    let (legacy_timing, legacy_outs) =
        time_last(WARMUP, REPS, || legacy.run_legacy(&inputs).map_err(e))?;
    if legacy_outs.len() != 1 {
        return Err(format!(
            "{}: post-timing expected 1 output, got {}",
            legacy_name,
            legacy_outs.len()
        ));
    }
    finite_tensor(&legacy_outs[0], &format!("{} (post-timing)", legacy_name))?;
    let legacy_fp = fingerprint(&legacy_outs[0]);
    if !same_fingerprint(&legacy_fp, &probe_legacy_fp) {
        return Err(format!(
            "{}: measured output fingerprint differs from pre-timing probe",
            legacy_name
        ));
    }
    let legacy_extra = vec![
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_aig legacy executor (CompiledGraph::run_legacy)"),
        ),
        (
            "graph_nodes_after_opt".to_string(),
            Json::int(legacy_meta.nodes_after as i64),
        ),
        (
            "graph_fused_groups".to_string(),
            Json::int(legacy_meta.fused_groups as i64),
        ),
        (
            "graph_opt_total_changes".to_string(),
            Json::int(legacy_meta.total_changes() as i64),
        ),
    ];
    let legacy_rate = 1000.0 / legacy_timing.median_ms;
    let legacy_row = row_from_timing(
        &legacy_name,
        fx.category,
        fx.shape,
        "float32",
        WARMUP,
        legacy_timing,
        legacy_rate,
        "ops/s",
        fx.flops,
        Some(legacy_fp.clone()),
        legacy_extra,
        &format!(
            "{}; legacy nyx_aig executor explicit path on compiled/optimized graph (CPU, same inputs as Python manual NumPy reference); Protocol 10.0/7.0 timed region is only the CompiledGraph::run_legacy call (validation/fingerprint outside timing)",
            fx.note
        ),
    );

    // UIR pipeline row.  Validation is outside the timed closure.
    let probe_uir = uir.run_uir(&inputs).map_err(e)?;
    if probe_uir.len() != 1 {
        return Err(format!(
            "{}: pre-timing expected 1 output, got {}",
            uir_name,
            probe_uir.len()
        ));
    }
    finite_tensor(&probe_uir[0], &format!("{} (pre-timing)", uir_name))?;
    let probe_uir_fp = fingerprint(&probe_uir[0]);
    let (uir_timing, uir_outs) = time_last(WARMUP, REPS, || uir.run_uir(&inputs).map_err(e))?;
    if uir_outs.len() != 1 {
        return Err(format!(
            "{}: post-timing expected 1 output, got {}",
            uir_name,
            uir_outs.len()
        ));
    }
    finite_tensor(&uir_outs[0], &format!("{} (post-timing)", uir_name))?;
    let uir_fp = fingerprint(&uir_outs[0]);
    if !same_fingerprint(&uir_fp, &probe_uir_fp) {
        return Err(format!(
            "{}: measured output fingerprint differs from pre-timing probe",
            uir_name
        ));
    }
    if !same_fingerprint(&legacy_fp, &uir_fp) {
        return Err(format!(
            "{}: legacy and AIG->UIR output fingerprints differ (legacy {:?}, uir {:?})",
            fx.key, legacy_fp, uir_fp
        ));
    }
    let uir_extra = vec![
        (
            "nyxo_engine".to_string(),
            Json::str("nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)"),
        ),
        ("graph_nodes_after_opt".to_string(), Json::int(legacy_meta.nodes_after as i64)),
        ("graph_fused_groups".to_string(), Json::int(legacy_meta.fused_groups as i64)),
        ("uir_values_after_opt".to_string(), Json::int(uir_values_after as i64)),
        ("uir_fused_regions_created".to_string(), Json::int(uir_opt.fused_regions_created as i64)),
        ("uir_elementwise_ops_fused".to_string(), Json::int(uir_opt.elementwise_ops_fused as i64)),
        ("uir_optimizer_rounds".to_string(), Json::int(uir_opt.optimizer_rounds as i64)),
    ];
    let uir_rate = 1000.0 / uir_timing.median_ms;
    let uir_row = row_from_timing(
        &uir_name,
        fx.category,
        fx.shape,
        "float32",
        WARMUP,
        uir_timing,
        uir_rate,
        "ops/s",
        fx.flops,
        Some(uir_fp),
        uir_extra,
        &format!(
            "{}; AIG graph lowered once to verified/optimized UIR (nyx_aig::compile_graph_to_uir) and executed via cached UIR module with tensor kernels delegating to nyx_tensor (CPU); compilation/lowering excluded by warm-up; Protocol 10.0/7.0 timed region is only the CompiledGraph::run_uir call (validation/fingerprint outside timing)",
            fx.note
        ),
    );

    Ok(vec![legacy_row, uir_row])
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub fn run_m5() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();

    // Scalar UIR rows.
    let n = 200_000i64;
    let sum_expected = n * (n + 1) / 2;
    let sum_module = finalize(sum_loop_module(n))?;
    let r = scalar_sum_row_interpreter(&sum_module, n, sum_expected)?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);
    let r = scalar_sum_row_jit(&sum_module, n, sum_expected)?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);
    let r = scalar_sum_row_aot(&sum_module, n, sum_expected)?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);
    let r = scalar_bigint_row()?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);
    let r = scalar_float_loop_row()?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);

    // Cross-domain row.
    let r = cross_domain_row()?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);

    // Shared optimizer F64 elementwise fusion pair (unfused vs fused).
    let mut chain = elem_chain_module();
    chain.refresh_metadata();
    verify(&chain).map_err(|err| format!("verify elem_chain: {}", err))?;
    let r = elem_chain_row(&chain, false, None)?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);
    let mut fused_chain = chain.clone();
    let opt = optimize(&mut fused_chain).map_err(|err| format!("optimize elem_chain: {}", err))?;
    verify(&fused_chain).map_err(|err| format!("verify fused elem_chain: {}", err))?;
    if opt.fused_regions_created == 0 || opt.elementwise_ops_fused == 0 {
        return Err(format!(
            "elem_chain: optimizer did not fuse elementwise chain: {:?}",
            opt
        ));
    }
    let r = elem_chain_row(&fused_chain, true, Some(&opt))?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);

    // Training workflow row.
    let r = training_row()?;
    println!(
        "{:<52} {:>9.4} ms  {:>10.1} {}",
        r.name, r.per_iter_ms, r.rate, r.rate_unit
    );
    rows.push(r);

    // AIG legacy/UIR paired rows.
    for fx in build_aig_fixtures()? {
        for r in run_aig_pair(&fx)? {
            println!(
                "{:<62} {:>9.4} ms  {:>10.1} {}",
                r.name, r.per_iter_ms, r.rate, r.rate_unit
            );
            rows.push(r);
        }
    }

    Ok(rows)
}
