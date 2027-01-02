//! Backend tests: standalone MASM x64 AOT, native JIT tiers and the automatic
//! execution-strategy controller.  Toolchain-dependent tests skip with an
//! explicit notice when `ml64`/`ld` are unavailable.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use nyx_tensor::{DType, Tensor};
use nyx_uir::asm_x64;
use nyx_uir::interp::{Interpreter, Value};
use nyx_uir::ir::*;
use nyx_uir::jit::{JitConfig, JitDecision, JitEngine};
use nyx_uir::opt::optimize;
use nyx_uir::strategy::{StrategyConfig, StrategyEngine, StrategyKind, StrategyOverride};
use nyx_uir::verify;

static NEXT: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("nyx_uir_{}_{}_{}", tag, std::process::id(), n));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn finish(module: &mut Module) {
    module.refresh_metadata();
}

fn int_const(f: &mut Function, b: BlockId, n: i64) -> ValueId {
    f.emit(b, Inst::Const(Const::Int(n)), Ty::Int)
}

fn emit_sum_loop_into(
    f: &mut Function,
    n: ValueId,
    entry: BlockId,
    zero: ValueId,
    one: ValueId,
) -> ValueId {
    let c0 = f.emit(
        entry,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: one,
            rhs: n,
        },
        Ty::Bool,
    );
    let loop_b = f.add_block("loop");
    let exit_b = f.add_block("exit");
    f.set_term(
        entry,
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
            rhs: n,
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
    f.values[i_phi as usize].inst = Inst::Phi(vec![(entry, one), (loop_b, next_i)]);
    f.values[s_phi as usize].inst = Inst::Phi(vec![(entry, zero), (loop_b, next_s)]);
    let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
    f.values[res as usize].inst = Inst::Phi(vec![(entry, zero), (loop_b, next_s)]);
    f.set_term(exit_b, Term::Return(Some(res)));
    res
}

fn build_aot_program() -> Module {
    let mut m = Module::new("aot_sum");
    // fib(n) recursive
    let mut fib = Function::new("fib", &[("n", Ty::Int)], Ty::Int);
    let n = fib.params[0];
    let two = int_const(&mut fib, 0, 2);
    let one = int_const(&mut fib, 0, 1);
    let base = fib.emit(
        0,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: n,
            rhs: two,
        },
        Ty::Bool,
    );
    let rec = fib.add_block("rec");
    let base_b = fib.add_block("base");
    fib.set_term(
        0,
        Term::CondBr {
            cond: base,
            then_block: base_b,
            else_block: rec,
        },
    );
    fib.set_term(base_b, Term::Return(Some(n)));
    let n1 = fib.emit(
        rec,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n,
            rhs: one,
        },
        Ty::Int,
    );
    let n2 = fib.emit(
        rec,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n,
            rhs: two,
        },
        Ty::Int,
    );
    let f1 = fib.emit(
        rec,
        Inst::Call {
            callee: "fib".into(),
            args: vec![n1],
        },
        Ty::Int,
    );
    let f2 = fib.emit(
        rec,
        Inst::Call {
            callee: "fib".into(),
            args: vec![n2],
        },
        Ty::Int,
    );
    let sum = fib.emit(
        rec,
        Inst::Bin {
            op: BinOp::Add,
            lhs: f1,
            rhs: f2,
        },
        Ty::Int,
    );
    fib.set_term(rec, Term::Return(Some(sum)));
    m.add_function(fib);

    let mut main = Function::new("main", &[], Ty::Int);
    let ten = int_const(&mut main, 0, 10);
    let fib10 = main.emit(
        0,
        Inst::Call {
            callee: "fib".into(),
            args: vec![ten],
        },
        Ty::Int,
    );
    let s = main.emit(0, Inst::Const(Const::Str("sum:".into())), Ty::Str);
    main.emit(
        0,
        Inst::Builtin {
            op: Builtin::Print,
            args: vec![s, fib10],
        },
        Ty::None,
    );
    let zero = int_const(&mut main, 0, 0);
    let one = int_const(&mut main, 0, 1);
    let n10 = int_const(&mut main, 0, 10);
    // `emit_sum_loop_into` sets the entry terminator and returns from exit.
    let _total = emit_sum_loop_into(&mut main, n10, 0, zero, one);
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn masm_emit_covers_scalar_loop_and_recursion() {
    let m = build_aot_program();
    verify(&m).unwrap();
    let (src, report) = asm_x64::emit_masm(&m).unwrap();
    assert_eq!(report.backend, "uir-masm-x64");
    assert_eq!(report.functions, vec!["fib", "main"]);
    assert!(src.contains("uir_fn_0 PROC"));
    assert!(src.contains("call uir_fn_0"));
    assert!(src.contains("mainCRTStartup") || src.contains("main PROC"));
    assert!(src.contains("uir_fmt_i64"));
}

#[test]
fn masm_aot_executes_when_toolchain_present() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let mut m = build_aot_program();
    optimize(&mut m).unwrap();
    verify(&m).unwrap();
    let dir = temp_dir("aot");
    let exe = dir.join("aot_sum.exe");
    let report = asm_x64::compile_module(&m, &exe).unwrap();
    assert!(report.assembly_bytes > 1000);
    let out = Command::new(&exe).output().unwrap();
    assert!(
        out.status.success(),
        "exe failed: status={:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("sum: 55"), "stdout={:?}", text);
    assert!(text.contains("55"), "stdout={:?}", text);

    // Compare with the reference interpreter on the same optimized module.
    let mut interp = Interpreter::new(&m);
    interp.echo = false;
    let result = interp.run_entry(&[]).unwrap();
    assert!(
        matches!(result, Value::Int(55)),
        "interp result={:?}",
        result
    );
    assert!(
        interp.output.contains("sum: 55"),
        "interp={:?}",
        interp.output
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn build_sum_fn(opt: bool) -> Module {
    let mut m = Module::new("sum_fn");
    let mut f = Function::new("sum", &[("n", Ty::Int)], Ty::Int);
    let n = f.params[0];
    let zero = int_const(&mut f, 0, 0);
    let one = int_const(&mut f, 0, 1);
    emit_sum_loop_into(&mut f, n, 0, zero, one);
    m.add_function(f);
    m.entry = Some("sum".into());
    finish(&mut m);
    if opt {
        optimize(&mut m).unwrap();
        verify(&m).unwrap();
    }
    m
}

fn build_fib_bin(opt: bool) -> Module {
    let mut m = Module::new("fib_bin");
    let mut fib = Function::new("fib", &[("n", Ty::Int)], Ty::Int);
    let n = fib.params[0];
    let two = int_const(&mut fib, 0, 2);
    let one = int_const(&mut fib, 0, 1);
    let base = fib.emit(
        0,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: n,
            rhs: two,
        },
        Ty::Bool,
    );
    let rec = fib.add_block("rec");
    let base_b = fib.add_block("base");
    fib.set_term(
        0,
        Term::CondBr {
            cond: base,
            then_block: base_b,
            else_block: rec,
        },
    );
    fib.set_term(base_b, Term::Return(Some(n)));
    let n1 = fib.emit(
        rec,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n,
            rhs: one,
        },
        Ty::Int,
    );
    let n2 = fib.emit(
        rec,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n,
            rhs: two,
        },
        Ty::Int,
    );
    let f1 = fib.emit(
        rec,
        Inst::Call {
            callee: "fib".into(),
            args: vec![n1],
        },
        Ty::Int,
    );
    let f2 = fib.emit(
        rec,
        Inst::Call {
            callee: "fib".into(),
            args: vec![n2],
        },
        Ty::Int,
    );
    let sum = fib.emit(
        rec,
        Inst::Bin {
            op: BinOp::Add,
            lhs: f1,
            rhs: f2,
        },
        Ty::Int,
    );
    fib.set_term(rec, Term::Return(Some(sum)));
    m.add_function(fib);
    m.entry = Some("fib".into());
    finish(&mut m);
    if opt {
        optimize(&mut m).unwrap();
        verify(&m).unwrap();
    }
    m
}

#[test]
fn jit_tiers_loop_and_recursion_with_interpreted_fallback() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: JIT needs ml64 + ld");
        return;
    }
    // Loop function: calls 1..3 interpreted, call 4 compiles + executes native.
    let m = build_sum_fn(true);
    let cfg = JitConfig {
        hot_threshold: 3,
        ..JitConfig::default()
    };
    let mut engine = JitEngine::new(m.clone(), cfg.clone());
    let mut saw_native = false;
    let mut saw_compile = false;
    for n in [0i64, 1, 5, 10, 37, 100, 1000] {
        let run = engine.run_function("sum", &[Value::Int(n)]).unwrap();
        assert!(
            matches!(run.value, Value::Int(v) if v == n * (n + 1) / 2),
            "n={n} got {:?}",
            run.value
        );
        if let JitDecision::Native {
            compiled_this_call, ..
        } = &run.decision
        {
            saw_native = true;
            if *compiled_this_call {
                saw_compile = true;
            }
        }
    }
    assert!(saw_compile, "expected one compilation on the hot call");
    assert!(saw_native, "expected native tier executions");
    let p = engine.profile("sum").unwrap();
    // hot_threshold=3: two calls stay interpreted, call 3 compiles and runs
    // natively, calls 4..7 hit the cache.
    assert_eq!(
        p.interpreted, 2,
        "calls below the threshold stay interpreted"
    );
    assert_eq!(p.native, 5);
    assert_eq!(engine.stats().compilations, 1);
    assert!(engine.is_compiled("sum"));
    assert!(!p.unsupported_reason.is_some());
    engine.invalidate_all();
    assert!(!engine.is_compiled("sum"));

    // Recursive function under JIT (shared DLL contains both call paths).
    let fib = build_fib_bin(true);
    let mut jit = JitEngine::new(
        fib.clone(),
        JitConfig {
            hot_threshold: 2,
            ..JitConfig::default()
        },
    );
    for (n, want) in [(0i64, 0i64), (1, 1), (10, 55), (15, 610), (20, 6765)] {
        let run = jit.run_function("fib", &[Value::Int(n)]).unwrap();
        assert!(
            matches!(run.value, Value::Int(v) if v == want),
            "fib({n}) got {:?} via {:?}",
            run.value,
            run.decision
        );
    }
    assert!(jit.profile("fib").unwrap().native >= 4);
    assert_eq!(jit.stats().compilations, 1);
}

#[test]
fn jit_value_guards_deopt_and_reprofile() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: JIT needs ml64 + ld");
        return;
    }
    let m = build_sum_fn(false);
    let mut engine = JitEngine::new(
        m,
        JitConfig {
            hot_threshold: 2,
            specialize_args: true,
            ..JitConfig::default()
        },
    );
    let r1 = engine.run_function("sum", &[Value::Int(10)]).unwrap();
    assert!(matches!(r1.decision, JitDecision::Interpreted));
    let r2 = engine.run_function("sum", &[Value::Int(10)]).unwrap();
    assert!(matches!(
        r2.decision,
        JitDecision::Native {
            compiled_this_call: true,
            ..
        }
    ));
    let r3 = engine.run_function("sum", &[Value::Int(10)]).unwrap();
    assert!(matches!(
        r3.decision,
        JitDecision::Native {
            compiled_this_call: false,
            ..
        }
    ));
    assert!(engine.is_compiled("sum"));
    // A different argument fails the guard: deopt, interpret, invalidate.
    let r4 = engine.run_function("sum", &[Value::Int(20)]).unwrap();
    assert!(matches!(r4.value, Value::Int(210)));
    assert!(matches!(r4.decision, JitDecision::Deopt { .. }));
    let p = engine.profile("sum").unwrap();
    assert_eq!(p.deopts, 1);
    assert_eq!(p.guard_mismatches, 1);
    assert!(!engine.is_compiled("sum"));
    // Reprofiling epoch: next call compiles for the new signature.
    let r5 = engine.run_function("sum", &[Value::Int(20)]).unwrap();
    assert!(matches!(r5.value, Value::Int(210)));
    let r6 = engine.run_function("sum", &[Value::Int(20)]).unwrap();
    assert!(matches!(r6.decision, JitDecision::Native { .. }));
    assert!(engine.is_compiled("sum"));
    engine.invalidate_function("sum");
    assert!(!engine.is_compiled("sum"));
}

#[test]
fn jit_rejects_io_functions_and_falls_back() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: JIT needs ml64 + ld");
        return;
    }
    let m = build_aot_program();
    let mut engine = JitEngine::new(
        m,
        JitConfig {
            hot_threshold: 2,
            ..JitConfig::default()
        },
    );
    let r1 = engine.run_function("fib", &[Value::Int(10)]).unwrap();
    assert!(matches!(r1.value, Value::Int(55)));
    assert!(matches!(r1.decision, JitDecision::Interpreted));
    let r2 = engine.run_function("fib", &[Value::Int(10)]).unwrap();
    assert!(matches!(r2.value, Value::Int(55)));
    // `main` uses Print but is unreachable from `fib`, so the DLL only contains
    // fib/fib and must compile natively without linking printf.
    assert!(
        matches!(r2.decision, JitDecision::Native { .. }),
        "expected fib to JIT, got {:?}",
        r2.decision
    );

    // A function that itself uses print is rejected with a recorded reason and
    // stays in the interpreter.
    let mut p = build_aot_program();
    p.entry = Some("main".into());
    p.refresh_metadata();
    let mut io = JitEngine::new(
        p,
        JitConfig {
            hot_threshold: 2,
            ..JitConfig::default()
        },
    );
    let a = io.run_function("main", &[]).unwrap();
    assert!(matches!(a.decision, JitDecision::Interpreted));
    let b = io.run_function("main", &[]).unwrap();
    match &b.decision {
        JitDecision::Fallback { reason } => {
            assert!(
                reason.contains("print") || reason.contains("string constants"),
                "reason={}",
                reason
            );
        }
        other => panic!("expected fallback, got {:?}", other),
    }
    let recorded = io
        .profile("main")
        .unwrap()
        .unsupported_reason
        .clone()
        .unwrap();
    assert!(
        recorded.contains("print") || recorded.contains("string constants"),
        "recorded={}",
        recorded
    );
}

fn build_tensor_module() -> Module {
    let mut m = Module::new("tensor_plan");
    let mut f = Function::new(
        "forward",
        &[],
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let a = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_with_dtype(&[2], &[1.0, 2.0], DType::F64).unwrap()),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let b = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_with_dtype(&[2], &[3.0, 4.0], DType::F64).unwrap()),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let c = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: a,
            rhs: b,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    f.set_term(0, Term::Return(Some(c)));
    m.add_function(f);
    m.entry = Some("forward".into());
    finish(&mut m);
    m
}

#[test]
fn strategy_plan_is_observable_and_overrides_fall_back_honestly() {
    let fib = build_fib_bin(true);
    let engine = StrategyEngine::new(
        fib,
        StrategyConfig {
            native_enabled: true,
            ..StrategyConfig::default()
        },
    );
    let plan = engine.plan.clone();
    assert_eq!(plan.function("fib").unwrap().kind, StrategyKind::JitTiered);
    assert!(plan.function("fib").unwrap().jit_eligible);
    assert!(plan.explain().contains("jit-tiered"));

    // Tensor function plans to tensor-interpreter; explicit GPU request must
    // expose the CPU fallback rather than claim GPU execution.
    let tmod = build_tensor_module();
    let mut tengine = StrategyEngine::new(
        tmod,
        StrategyConfig {
            preferred: StrategyOverride::Gpu,
            hot_threshold: 2,
            ..StrategyConfig::default()
        },
    );
    let tplan = tengine.plan.clone();
    let fp = tplan.function("forward").unwrap();
    assert_eq!(fp.kind, StrategyKind::TensorInterpreter);
    assert_eq!(fp.tensor_ops, 3);
    // A plain elementwise tensor add has no heavy GPU-candidate kernel in the
    // UIR classifier; the override still records the honest CPU fallback.
    assert!(fp.gpu_candidates.is_empty());
    assert!(fp.notes.iter().any(|n| n.contains("falling back to CPU")));
    let run = tengine.run_function("forward", &[]).unwrap();
    assert!(matches!(run.value, Value::Tensor(_)));
    assert!(run.notes.iter().any(|n| n.contains("GPU")));

    // A MatMul function is classified as GPU-candidate but UIR still executes
    // it on the CPU and says so explicitly.
    let mut mmod = Module::new("matmul_plan");
    let mut mf = Function::new(
        "gemm",
        &[],
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    let ma = mf.emit(
        0,
        Inst::TensorConst(
            Tensor::from_slice_with_dtype(&[2, 2], &[1.0, 2.0, 3.0, 4.0], DType::F64).unwrap(),
        ),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    let mb = mf.emit(
        0,
        Inst::TensorConst(
            Tensor::from_slice_with_dtype(&[2, 2], &[5.0, 6.0, 7.0, 8.0], DType::F64).unwrap(),
        ),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    let mc = mf.emit(
        0,
        Inst::MatMul { lhs: ma, rhs: mb },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    mf.set_term(0, Term::Return(Some(mc)));
    mmod.add_function(mf);
    mmod.entry = Some("gemm".into());
    finish(&mut mmod);
    let mut meng = StrategyEngine::new(
        mmod,
        StrategyConfig {
            preferred: StrategyOverride::Gpu,
            ..StrategyConfig::default()
        },
    );
    let mp = meng.plan.function("gemm").unwrap();
    assert_eq!(mp.gpu_candidates, vec!["matmul".to_string()]);
    assert!(mp.notes.iter().any(|n| n.contains("falling back to CPU")));
    let mrun = meng.run_function("gemm", &[]).unwrap();
    match mrun.value {
        Value::Tensor(t) => {
            let want = [19.0, 22.0, 43.0, 50.0];
            let got = t.to_vec_f64();
            for (g, w) in got.iter().zip(want.iter()) {
                assert!(
                    (g - w).abs() < 1e-12,
                    "matmul mismatch: {:?} vs {:?}",
                    got,
                    want
                );
            }
        }
        other => panic!("expected tensor, got {:?}", other),
    }

    // Explicit interpreter override never enters native code even when hot.
    let sum = build_sum_fn(true);
    if asm_x64::toolchain_available() {
        let mut ieng = StrategyEngine::new(
            sum.clone(),
            StrategyConfig {
                preferred: StrategyOverride::Interpreter,
                hot_threshold: 1,
                ..StrategyConfig::default()
            },
        );
        for n in 0..4 {
            let r = ieng.run_function("sum", &[Value::Int(n)]).unwrap();
            assert!(matches!(r.decision, JitDecision::Interpreted));
            assert_eq!(r.strategy, StrategyKind::Interpreter);
        }
        let jeng = StrategyEngine::new(
            sum.clone(),
            StrategyConfig {
                preferred: StrategyOverride::Jit,
                hot_threshold: 16,
                ..StrategyConfig::default()
            },
        );
        let mut jeng = jeng;
        let r = jeng.run_function("sum", &[Value::Int(12)]).unwrap();
        assert!(matches!(r.value, Value::Int(78)));
        assert!(
            matches!(r.decision, JitDecision::Native { .. }),
            "explicit JIT override compiles immediately: {:?}",
            r.decision
        );
        assert_eq!(r.strategy, StrategyKind::JitTiered);
    }

    // AOT selection for zero-argument scalar entry and actual standalone build.
    let mut aot = build_aot_program();
    optimize(&mut aot).unwrap();
    verify(&aot).unwrap();
    let aengine = StrategyEngine::new(
        aot,
        StrategyConfig {
            preferred: StrategyOverride::Aot,
            ..StrategyConfig::default()
        },
    );
    // main is outside the in-process JIT subset (it prints) but the standalone
    // AOT backend supports print, so it is selected for AOT and can compile.
    assert!(aengine.aot_selected("main"));
    assert!(aengine.plan.function("fib").unwrap().kind != StrategyKind::AotCompiled);
    if asm_x64::toolchain_available() {
        let dir = temp_dir("strategy_aot");
        let exe = dir.join("main.exe");
        let report = aengine.compile_aot(&exe).unwrap();
        assert_eq!(report.backend, "uir-masm-x64");
        let out = Command::new(&exe).output().unwrap();
        assert!(String::from_utf8_lossy(&out.stdout).contains("sum: 55"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A clean zero-argument scalar entry is selected for AOT; a parameterised
    // helper in the same module keeps its ordinary strategy.
    let mut clean = Module::new("aot_clean");
    let mut answer = Function::new("answer", &[], Ty::Int);
    let forty_two = int_const(&mut answer, 0, 42);
    answer.set_term(0, Term::Return(Some(forty_two)));
    clean.add_function(answer);
    let mut helper = Function::new("add_one", &[("x", Ty::Int)], Ty::Int);
    let x = helper.params[0];
    let one = int_const(&mut helper, 0, 1);
    let x1 = helper.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: x,
            rhs: one,
        },
        Ty::Int,
    );
    helper.set_term(0, Term::Return(Some(x1)));
    clean.add_function(helper);
    clean.entry = Some("answer".into());
    finish(&mut clean);
    let cengine = StrategyEngine::new(
        clean,
        StrategyConfig {
            preferred: StrategyOverride::Aot,
            ..StrategyConfig::default()
        },
    );
    assert!(cengine.aot_selected("answer"));
    assert_eq!(
        cengine.plan.function("answer").unwrap().kind,
        StrategyKind::AotCompiled
    );
    assert!(!cengine.aot_selected("add_one"));
}

#[test]
fn matmul_bias_is_gpu_candidate_with_honest_cpu_fallback() {
    let f64_2x2 = Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu));
    let f64_bias = Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu));
    let mut m = Module::new("mmb_plan");
    let mut f = Function::new("mmb", &[], f64_2x2.clone());
    let a = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap()),
        f64_2x2.clone(),
    );
    let b = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2, 2], &[5.0, 6.0, 7.0, 8.0]).unwrap()),
        f64_2x2.clone(),
    );
    let bias = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2], &[0.5, -0.5]).unwrap()),
        f64_bias,
    );
    let y = f.emit(
        0,
        Inst::MatMulBias {
            lhs: a,
            rhs: b,
            bias,
        },
        f64_2x2,
    );
    f.set_term(0, Term::Return(Some(y)));
    m.add_function(f);
    m.entry = Some("mmb".into());
    finish(&mut m);
    verify(&m).unwrap();

    let mut engine = StrategyEngine::new(
        m,
        StrategyConfig {
            preferred: StrategyOverride::Gpu,
            ..StrategyConfig::default()
        },
    );
    let plan = engine.plan.function("mmb").unwrap();
    assert_eq!(plan.gpu_candidates, vec!["matmul_bias".to_string()]);
    assert!(plan.notes.iter().any(|n| n.contains("falling back to CPU")));
    let run = engine.run_function("mmb", &[]).unwrap();
    match run.value {
        Value::Tensor(t) => {
            // [1,2;3,4] @ [5,6;7,8] = [19,22;43,50], plus bias [0.5,-0.5].
            let want = [19.5, 21.5, 43.5, 49.5];
            let got = t.to_vec_f64();
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w).abs() < 1e-12, "got {:?} want {:?}", got, want);
            }
        }
        other => panic!("expected tensor, got {:?}", other),
    }
}

fn mmba_backend_module(name: &str) -> Module {
    let out_ty = Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu));
    let mut m = Module::new(name);
    let mut f = Function::new("mmba", &[], out_ty.clone());
    let a = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2, 2], &[1.0, -2.0, 3.0, -4.0]).unwrap()),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    let b = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2, 2], &[5.0, 6.0, 7.0, 8.0]).unwrap()),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    let bias = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2], &[10.0, 10.5]).unwrap()),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let y = f.emit(
        0,
        Inst::MatMulBiasAct {
            lhs: a,
            rhs: b,
            bias,
            act: TensorUnaryOp::Relu,
        },
        out_ty,
    );
    f.set_term(0, Term::Return(Some(y)));
    m.add_function(f);
    m.entry = Some("mmba".into());
    finish(&mut m);
    m
}

#[test]
fn matmul_bias_act_is_gpu_candidate_with_honest_cpu_fallback() {
    let want = [1.0, 0.5, 0.0, 0.0];
    let m = mmba_backend_module("mmba_plan");
    verify(&m).unwrap();
    let mut engine = StrategyEngine::new(
        m,
        StrategyConfig {
            preferred: StrategyOverride::Gpu,
            ..StrategyConfig::default()
        },
    );
    let plan = engine.plan.function("mmba").unwrap();
    assert_eq!(plan.gpu_candidates, vec!["matmul_bias_act".to_string()]);
    assert!(plan.notes.iter().any(|n| n.contains("falling back to CPU")));
    let run = engine.run_function("mmba", &[]).unwrap();
    match run.value {
        Value::Tensor(t) => {
            let got = t.to_vec_f64();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w).abs() < 1e-12, "got {:?} want {:?}", got, want);
            }
            let direct = nyx_tensor::matmul_bias_act(
                &Tensor::from_slice_f64(&[2, 2], &[1.0, -2.0, 3.0, -4.0]).unwrap(),
                &Tensor::from_slice_f64(&[2, 2], &[5.0, 6.0, 7.0, 8.0]).unwrap(),
                &Tensor::from_slice_f64(&[2], &[10.0, 10.5]).unwrap(),
                nyx_tensor::F32UnaryOp::Relu,
            )
            .unwrap();
            assert_eq!(t.to_raw_bytes(), direct.to_raw_bytes());
        }
        other => panic!("expected tensor, got {:?}", other),
    }
}

#[test]
fn matmul_bias_act_jit_and_masm_backends_fall_back_honestly() {
    // JIT rejects the tensor op with a recorded reason and keeps interpreting.
    if asm_x64::toolchain_available() {
        let m = mmba_backend_module("mmba_jit");
        let mut engine = JitEngine::new(
            m,
            JitConfig {
                hot_threshold: 2,
                ..JitConfig::default()
            },
        );
        let r1 = engine.run_function("mmba", &[]).unwrap();
        assert!(matches!(r1.decision, JitDecision::Interpreted));
        assert!(matches!(r1.value, Value::Tensor(_)));
        let r2 = engine.run_function("mmba", &[]).unwrap();
        match &r2.decision {
            JitDecision::Fallback { reason } => {
                assert!(
                    reason.contains("return type")
                        && reason.contains("tensor")
                        && reason.contains("outside the native JIT subset"),
                    "reason={}",
                    reason
                );
            }
            other => panic!("expected fallback, got {:?}", other),
        }
        match r2.value {
            Value::Tensor(t) => {
                let got = t.to_vec_f64();
                for (g, w) in got.iter().zip([1.0, 0.5, 0.0, 0.0].iter()) {
                    assert!((g - w).abs() < 1e-12, "got {:?}", got);
                }
            }
            other => panic!("expected tensor, got {:?}", other),
        }
        let recorded = engine
            .profile("mmba")
            .unwrap()
            .unsupported_reason
            .clone()
            .unwrap();
        assert!(
            recorded.contains("return type")
                && recorded.contains("tensor")
                && recorded.contains("outside the native JIT subset"),
            "recorded={}",
            recorded
        );
        assert!(!engine.is_compiled("mmba"));
    } else {
        eprintln!("skipping: JIT needs ml64 + ld");
    }

    // AOT MASM lowering rejects the tensor op explicitly (no silent scalar
    // codegen): the caller must fall back to the interpreter.
    let m = mmba_backend_module("mmba_masm");
    let err = asm_x64::emit_masm(&m).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("tensor") && msg.contains("native MASM backend") && msg.contains("mmba"),
        "unexpected MASM error: {}",
        msg
    );
}
