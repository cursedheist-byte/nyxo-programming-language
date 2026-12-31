//! Register-allocator and native-backend parity tests for the scalar MASM
//! x64 backend: graph-colouring allocation, spilling under pressure,
//! callee-saved GPR/XMM preservation across calls, phi parallel-copy cycles,
//! scalar casts/builtins, and printed output.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use nyx_uir::asm_x64;
use nyx_uir::interp::{Interpreter, Value};
use nyx_uir::ir::*;
use nyx_uir::jit::{JitConfig, JitDecision, JitEngine};
use nyx_uir::opt::optimize;
use nyx_uir::verify;

static NEXT: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("nyx_uir_{}_{}", tag, n));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn finish(m: &mut Module) {
    m.refresh_metadata();
}

fn int_const(f: &mut Function, b: BlockId, n: i64) -> ValueId {
    f.emit(b, Inst::Const(Const::Int(n)), Ty::Int)
}

fn f64_const(f: &mut Function, b: BlockId, x: f64) -> ValueId {
    f.emit(b, Inst::Const(Const::Float64(x)), Ty::Float64)
}

fn f32_const(f: &mut Function, b: BlockId, x: f32) -> ValueId {
    f.emit(b, Inst::Const(Const::Float32(x)), Ty::Float32)
}

fn bin(f: &mut Function, b: BlockId, op: BinOp, lhs: ValueId, rhs: ValueId, ty: Ty) -> ValueId {
    f.emit(b, Inst::Bin { op, lhs, rhs }, ty)
}

fn cast(f: &mut Function, b: BlockId, value: ValueId, to: Ty) -> ValueId {
    f.emit(
        b,
        Inst::Cast {
            value,
            to: to.clone(),
        },
        to,
    )
}

fn call(f: &mut Function, b: BlockId, callee: &str, args: Vec<ValueId>, ty: Ty) -> ValueId {
    f.emit(
        b,
        Inst::Call {
            callee: callee.into(),
            args,
        },
        ty,
    )
}

fn add_acc(f: &mut Function, b: BlockId, acc: ValueId, v: ValueId) -> ValueId {
    bin(f, b, BinOp::Add, acc, v, Ty::Int)
}

fn interp_call(m: &Module, name: &str, args: &[Value]) -> Value {
    let mut interp = Interpreter::new(m);
    interp.call(name, args).unwrap()
}

fn jit_engine(m: &Module, dir: &Path) -> JitEngine {
    JitEngine::new(
        m.clone(),
        JitConfig {
            hot_threshold: 1,
            max_cache_entries: 4,
            native_enabled: true,
            specialize_args: false,
            cache_dir: Some(dir.to_path_buf()),
        },
    )
}

fn run_native(jit: &mut JitEngine, name: &str, args: &[Value]) -> Value {
    let run = jit.run_function(name, args).unwrap();
    match &run.decision {
        JitDecision::Native { .. } => {}
        other => panic!(
            "expected native execution for '{name}', got {other:?} (value {:?})",
            run.value
        ),
    }
    run.value
}

fn run_aot(m: &Module, dir: &Path) -> String {
    let exe = dir.join("program.exe");
    asm_x64::compile_module(m, &exe).unwrap();
    let out = Command::new(&exe).output().unwrap();
    assert!(
        out.status.success(),
        "exe failed: status={:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .replace("\r\n", "\n")
        .trim()
        .to_string()
}

fn assert_same_value(got: &Value, want: &Value, ctx: &str) {
    match (got, want) {
        (Value::Int(a), Value::Int(b)) => assert_eq!(a, b, "{ctx}"),
        (Value::Bool(a), Value::Bool(b)) => assert_eq!(a, b, "{ctx}"),
        (Value::Float64(a), Value::Float64(b)) => {
            assert_eq!(a.to_bits(), b.to_bits(), "{ctx}: {a:?} vs {b:?}")
        }
        (Value::Float32(a), Value::Float32(b)) => {
            assert_eq!(a.to_bits(), b.to_bits(), "{ctx}: {a:?} vs {b:?}")
        }
        (Value::None, Value::None) => {}
        _ => panic!("{ctx}: got {got:?}, want {want:?}"),
    }
}

fn assert_gpr_saved(src: &str, regs: &[&str]) {
    for reg in regs {
        assert!(
            src.contains(&format!("], {reg}\n")),
            "expected prologue save of callee-saved register {reg}"
        );
        assert!(
            src.contains(&format!("  mov {reg}, QWORD PTR [rbp - ")),
            "expected epilogue restore of callee-saved register {reg}"
        );
    }
}

fn assert_xmm_saved(src: &str, regs: &[&str]) {
    for reg in regs {
        assert!(
            src.contains(&format!("], {reg}\n")),
            "expected prologue save of callee-saved register {reg}"
        );
        assert!(
            src.contains(&format!("  movups {reg}, XMMWORD PTR [rbp - ")),
            "expected epilogue restore of callee-saved register {reg}"
        );
    }
}

const ALL_GPRS: [&str; 7] = ["rbx", "rsi", "rdi", "r12", "r13", "r14", "r15"];
const ALL_XMMS: [&str; 10] = [
    "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
];

// ---------------------------------------------------------------------------
// GPR pressure: 13 simultaneously live integer values over a 7-register pool.
// ---------------------------------------------------------------------------

fn build_gpr_pressure() -> Module {
    let mut m = Module::new("gpr_pressure");
    let mut f = Function::new("pressure", &[("n", Ty::Int)], Ty::Int);
    let n = f.params[0];
    let mut vals = Vec::new();
    for k in 0..12i64 {
        let c = int_const(&mut f, 0, k);
        vals.push(bin(&mut f, 0, BinOp::Add, n, c, Ty::Int));
    }
    let mut acc = vals[0];
    for &v in &vals[1..] {
        acc = bin(&mut f, 0, BinOp::Add, acc, v, Ty::Int);
    }
    f.set_term(0, Term::Return(Some(acc)));
    m.add_function(f);

    let mut main = Function::new("main", &[], Ty::Int);
    let c7 = int_const(&mut main, 0, 7);
    let r = call(&mut main, 0, "pressure", vec![c7], Ty::Int);
    main.set_term(0, Term::Return(Some(r)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn regalloc_gpr_pressure_spills_and_matches_interpreter_jit_and_aot() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_gpr_pressure();
    verify(&m).unwrap();

    let mut interp = Interpreter::new(&m);
    let entry = interp.run_entry(&[]).unwrap();
    assert!(matches!(entry, Value::Int(150)), "entry={entry:?}");

    let (src, _) = asm_x64::emit_masm(&m).unwrap();
    assert_gpr_saved(&src, &ALL_GPRS);
    assert!(
        src.contains("  mov rax, QWORD PTR [rbp - "),
        "expected register spills to be reloaded from stack slots"
    );

    let dir = temp_dir("gpr_pressure");
    {
        let mut jit = jit_engine(&m, &dir);
        for &n in &[5i64, 7, -3, 0] {
            let want = interp_call(&m, "pressure", &[Value::Int(n)]);
            let got = run_native(&mut jit, "pressure", &[Value::Int(n)]);
            assert_same_value(&got, &want, &format!("pressure({n})"));
        }
    }
    let out = run_aot(&m, &dir);
    assert_eq!(out, "150");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// XMM pressure (F64 and F32) and a Float64 phi loop.
// ---------------------------------------------------------------------------

fn build_xmm_pressure() -> Module {
    let mut m = Module::new("xmm_pressure");

    let mut f = Function::new("fpressure", &[("x", Ty::Float64)], Ty::Float64);
    let x = f.params[0];
    let mut vals = Vec::new();
    for k in 0..14i64 {
        let c = f64_const(&mut f, 0, k as f64 * 0.25);
        vals.push(bin(&mut f, 0, BinOp::Add, x, c, Ty::Float64));
    }
    let mut acc = vals[0];
    for &v in &vals[1..] {
        acc = bin(&mut f, 0, BinOp::Add, acc, v, Ty::Float64);
    }
    f.set_term(0, Term::Return(Some(acc)));
    m.add_function(f);

    let mut g = Function::new("f32pressure", &[("x", Ty::Float32)], Ty::Float32);
    let x32 = g.params[0];
    let mut vals32 = Vec::new();
    for k in 0..12i64 {
        let c = f32_const(&mut g, 0, k as f32 * 0.25);
        vals32.push(bin(&mut g, 0, BinOp::Add, x32, c, Ty::Float32));
    }
    let mut acc32 = vals32[0];
    for &v in &vals32[1..] {
        acc32 = bin(&mut g, 0, BinOp::Add, acc32, v, Ty::Float32);
    }
    g.set_term(0, Term::Return(Some(acc32)));
    m.add_function(g);

    let mut h = Function::new(
        "fsum_loop",
        &[("n", Ty::Int), ("x", Ty::Float64)],
        Ty::Float64,
    );
    let n = h.params[0];
    let xv = h.params[1];
    let zero_i = int_const(&mut h, 0, 0);
    let one_i = int_const(&mut h, 0, 1);
    let zero_f = f64_const(&mut h, 0, 0.0);
    let header = h.add_block("header");
    let body = h.add_block("body");
    let exit = h.add_block("exit");
    h.set_term(0, Term::Br(header));
    let i_phi = h.emit(header, Inst::Phi(vec![]), Ty::Int);
    let s_phi = h.emit(header, Inst::Phi(vec![]), Ty::Float64);
    let cond = h.emit(
        header,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: i_phi,
            rhs: n,
        },
        Ty::Bool,
    );
    h.set_term(
        header,
        Term::CondBr {
            cond,
            then_block: body,
            else_block: exit,
        },
    );
    let next_i = bin(&mut h, body, BinOp::Add, i_phi, one_i, Ty::Int);
    let next_s = bin(&mut h, body, BinOp::Add, s_phi, xv, Ty::Float64);
    h.set_term(body, Term::Br(header));
    h.values[i_phi as usize].inst = Inst::Phi(vec![(0, zero_i), (body, next_i)]);
    h.values[s_phi as usize].inst = Inst::Phi(vec![(0, zero_f), (body, next_s)]);
    h.set_term(exit, Term::Return(Some(s_phi)));
    m.add_function(h);

    let mut main = Function::new("main", &[], Ty::Int);
    let z = int_const(&mut main, 0, 0);
    main.set_term(0, Term::Return(Some(z)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn regalloc_xmm_pressure_spills_and_float_phi_parity() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_xmm_pressure();
    verify(&m).unwrap();
    let (src, _) = asm_x64::emit_masm(&m).unwrap();
    assert_xmm_saved(&src, &ALL_XMMS);
    assert!(src.contains("movss "), "expected F32 moves in MASM output");
    assert!(
        src.contains("addsd "),
        "expected F64 arithmetic in MASM output"
    );

    let dir = temp_dir("xmm_pressure");
    {
        let mut jit = jit_engine(&m, &dir);
        for &x in &[1.25f64, -3.5, 0.1] {
            let want = interp_call(&m, "fpressure", &[Value::Float64(x)]);
            let got = run_native(&mut jit, "fpressure", &[Value::Float64(x)]);
            assert_same_value(&got, &want, &format!("fpressure({x})"));
        }
        for &x in &[1.25f32, -3.5, 0.1] {
            let want = interp_call(&m, "f32pressure", &[Value::Float32(x)]);
            let got = run_native(&mut jit, "f32pressure", &[Value::Float32(x)]);
            assert_same_value(&got, &want, &format!("f32pressure({x})"));
        }
        for &(n, x) in &[(0i64, 0.1f64), (1, 0.1), (7, -2.3), (50, 0.125)] {
            let args = [Value::Int(n), Value::Float64(x)];
            let want = interp_call(&m, "fsum_loop", &args);
            let got = run_native(&mut jit, "fsum_loop", &args);
            assert_same_value(&got, &want, &format!("fsum_loop({n}, {x})"));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Phi parallel-copy cycles: two-value swap and three-value rotation.
// ---------------------------------------------------------------------------

fn build_swap_fn() -> Function {
    let mut f = Function::new("swap", &[("n", Ty::Int)], Ty::Int);
    let n = f.params[0];
    let zero = int_const(&mut f, 0, 0);
    let one = int_const(&mut f, 0, 1);
    let two = int_const(&mut f, 0, 2);
    let ten = int_const(&mut f, 0, 10);
    let header = f.add_block("header");
    let body = f.add_block("body");
    let exit = f.add_block("exit");
    f.set_term(0, Term::Br(header));
    let i_phi = f.emit(header, Inst::Phi(vec![]), Ty::Int);
    let a_phi = f.emit(header, Inst::Phi(vec![]), Ty::Int);
    let b_phi = f.emit(header, Inst::Phi(vec![]), Ty::Int);
    let cond = f.emit(
        header,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: i_phi,
            rhs: n,
        },
        Ty::Bool,
    );
    f.set_term(
        header,
        Term::CondBr {
            cond,
            then_block: body,
            else_block: exit,
        },
    );
    let next_a = f.emit(body, Inst::Copy(b_phi), Ty::Int);
    let next_b = f.emit(body, Inst::Copy(a_phi), Ty::Int);
    let next_i = bin(&mut f, body, BinOp::Add, i_phi, one, Ty::Int);
    f.set_term(body, Term::Br(header));
    f.values[i_phi as usize].inst = Inst::Phi(vec![(0, zero), (body, next_i)]);
    f.values[a_phi as usize].inst = Inst::Phi(vec![(0, one), (body, next_a)]);
    f.values[b_phi as usize].inst = Inst::Phi(vec![(0, two), (body, next_b)]);
    let t = bin(&mut f, exit, BinOp::Mul, a_phi, ten, Ty::Int);
    let res = bin(&mut f, exit, BinOp::Add, t, b_phi, Ty::Int);
    f.set_term(exit, Term::Return(Some(res)));
    f
}

fn build_rotate3_fn() -> Function {
    let mut f = Function::new("rotate3", &[("n", Ty::Int)], Ty::Int);
    let n = f.params[0];
    let zero = int_const(&mut f, 0, 0);
    let one = int_const(&mut f, 0, 1);
    let two = int_const(&mut f, 0, 2);
    let three = int_const(&mut f, 0, 3);
    let ten = int_const(&mut f, 0, 10);
    let hundred = int_const(&mut f, 0, 100);
    let header = f.add_block("header");
    let body = f.add_block("body");
    let exit = f.add_block("exit");
    f.set_term(0, Term::Br(header));
    let i_phi = f.emit(header, Inst::Phi(vec![]), Ty::Int);
    let a_phi = f.emit(header, Inst::Phi(vec![]), Ty::Int);
    let b_phi = f.emit(header, Inst::Phi(vec![]), Ty::Int);
    let c_phi = f.emit(header, Inst::Phi(vec![]), Ty::Int);
    let cond = f.emit(
        header,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: i_phi,
            rhs: n,
        },
        Ty::Bool,
    );
    f.set_term(
        header,
        Term::CondBr {
            cond,
            then_block: body,
            else_block: exit,
        },
    );
    let next_a = f.emit(body, Inst::Copy(b_phi), Ty::Int);
    let next_b = f.emit(body, Inst::Copy(c_phi), Ty::Int);
    let next_c = f.emit(body, Inst::Copy(a_phi), Ty::Int);
    let next_i = bin(&mut f, body, BinOp::Add, i_phi, one, Ty::Int);
    f.set_term(body, Term::Br(header));
    f.values[i_phi as usize].inst = Inst::Phi(vec![(0, zero), (body, next_i)]);
    f.values[a_phi as usize].inst = Inst::Phi(vec![(0, one), (body, next_a)]);
    f.values[b_phi as usize].inst = Inst::Phi(vec![(0, two), (body, next_b)]);
    f.values[c_phi as usize].inst = Inst::Phi(vec![(0, three), (body, next_c)]);
    let t0 = bin(&mut f, exit, BinOp::Mul, a_phi, hundred, Ty::Int);
    let t1 = bin(&mut f, exit, BinOp::Mul, b_phi, ten, Ty::Int);
    let t2 = bin(&mut f, exit, BinOp::Add, t0, t1, Ty::Int);
    let res = bin(&mut f, exit, BinOp::Add, t2, c_phi, Ty::Int);
    f.set_term(exit, Term::Return(Some(res)));
    f
}

fn build_phi_cycles_module() -> Module {
    let mut m = Module::new("phi_cycles");
    m.add_function(build_swap_fn());
    m.add_function(build_rotate3_fn());
    let mut main = Function::new("main", &[], Ty::Int);
    let c5 = int_const(&mut main, 0, 5);
    let s5 = call(&mut main, 0, "swap", vec![c5], Ty::Int);
    let c4 = int_const(&mut main, 0, 4);
    let r4 = call(&mut main, 0, "rotate3", vec![c4], Ty::Int);
    let c1000 = int_const(&mut main, 0, 1000);
    let hi = bin(&mut main, 0, BinOp::Mul, s5, c1000, Ty::Int);
    let res = bin(&mut main, 0, BinOp::Add, hi, r4, Ty::Int);
    main.set_term(0, Term::Return(Some(res)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn regalloc_phi_swap_cycles_match_interpreter_jit_and_aot() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_phi_cycles_module();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let entry = interp.run_entry(&[]).unwrap();
    assert!(matches!(entry, Value::Int(21231)), "entry={entry:?}");

    let dir = temp_dir("phi_cycles");
    {
        let mut jit = jit_engine(&m, &dir);
        for &n in &[0i64, 1, 2, 3, 5, 8, 17] {
            let want = interp_call(&m, "swap", &[Value::Int(n)]);
            let got = run_native(&mut jit, "swap", &[Value::Int(n)]);
            assert_same_value(&got, &want, &format!("swap({n})"));
        }
        for &n in &[0i64, 1, 2, 3, 4, 7, 11] {
            let want = interp_call(&m, "rotate3", &[Value::Int(n)]);
            let got = run_native(&mut jit, "rotate3", &[Value::Int(n)]);
            assert_same_value(&got, &want, &format!("rotate3({n})"));
        }
    }
    let out = run_aot(&m, &dir);
    assert_eq!(out, "21231");
    let _ = std::fs::remove_dir_all(&dir);

    // The optimizer rewrites phis too; verify the optimized module matches.
    let mut opt = m.clone();
    optimize(&mut opt).unwrap();
    verify(&opt).unwrap();
    let mut interp = Interpreter::new(&opt);
    let want_entry = interp.run_entry(&[]).unwrap();
    let dir = temp_dir("phi_cycles_opt");
    {
        let mut jit = jit_engine(&opt, &dir);
        for &n in &[0i64, 1, 2, 5, 9] {
            let want = interp_call(&opt, "swap", &[Value::Int(n)]);
            let got = run_native(&mut jit, "swap", &[Value::Int(n)]);
            assert_same_value(&got, &want, &format!("opt swap({n})"));
        }
    }
    let out = run_aot(&opt, &dir);
    let want_int = match want_entry {
        Value::Int(v) => v.to_string(),
        other => panic!("unexpected entry value {other:?}"),
    };
    assert_eq!(out, want_int);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Nested calls: callee-saved GPR/XMM state across calls, 16-argument calls,
// and Float64 recursion.
// ---------------------------------------------------------------------------

fn build_heavy_fn() -> Function {
    let mut f = Function::new("heavy", &[("m", Ty::Int)], Ty::Float64);
    let m = f.params[0];
    let b = 0;
    let fm = cast(&mut f, b, m, Ty::Float64);
    let mut fvals = Vec::new();
    for k in 0..12i64 {
        let c = f64_const(&mut f, b, k as f64 * 0.25);
        fvals.push(bin(&mut f, b, BinOp::Add, fm, c, Ty::Float64));
    }
    let mut facc = fvals[0];
    for &v in &fvals[1..] {
        facc = bin(&mut f, b, BinOp::Add, facc, v, Ty::Float64);
    }
    let mut ivals = Vec::new();
    for k in 0..9i64 {
        let c = int_const(&mut f, b, k);
        ivals.push(bin(&mut f, b, BinOp::Add, m, c, Ty::Int));
    }
    let mut iacc = ivals[0];
    for &v in &ivals[1..] {
        iacc = bin(&mut f, b, BinOp::Add, iacc, v, Ty::Int);
    }
    let iacc_f = cast(&mut f, b, iacc, Ty::Float64);
    let half = f64_const(&mut f, b, 0.5);
    let scaled = bin(&mut f, b, BinOp::Mul, iacc_f, half, Ty::Float64);
    let res = bin(&mut f, b, BinOp::Add, facc, scaled, Ty::Float64);
    f.set_term(b, Term::Return(Some(res)));
    f
}

fn build_mix_fn() -> Function {
    let mut f = Function::new("mix", &[("n", Ty::Int), ("x", Ty::Float64)], Ty::Float64);
    let n = f.params[0];
    let x = f.params[1];
    let b = 0;
    let c25 = f64_const(&mut f, b, 2.5);
    let c025 = f64_const(&mut f, b, 0.25);
    let c3 = int_const(&mut f, b, 3);
    let a = bin(&mut f, b, BinOp::Mul, x, c25, Ty::Float64);
    let bv = bin(&mut f, b, BinOp::Add, x, c025, Ty::Float64);
    let k = bin(&mut f, b, BinOp::Add, n, c3, Ty::Int);
    let h = call(&mut f, b, "heavy", vec![k], Ty::Float64);
    let t = bin(&mut f, b, BinOp::Add, a, h, Ty::Float64);
    let s = bin(&mut f, b, BinOp::Mul, bv, t, Ty::Float64);
    let kf = cast(&mut f, b, k, Ty::Float64);
    let res = bin(&mut f, b, BinOp::Add, s, kf, Ty::Float64);
    f.set_term(b, Term::Return(Some(res)));
    f
}

fn build_many_fn() -> Function {
    let mut params: Vec<(&str, Ty)> = Vec::new();
    let names_i = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];
    let names_f = ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7"];
    for name in names_i {
        params.push((name, Ty::Int));
    }
    for name in names_f {
        params.push((name, Ty::Float64));
    }
    let mut f = Function::new("many", &params, Ty::Float64);
    let b = 0;
    let mut acc = f64_const(&mut f, b, 0.0);
    for i in 0..8 {
        let p = f.params[i];
        let pf = cast(&mut f, b, p, Ty::Float64);
        acc = bin(&mut f, b, BinOp::Add, acc, pf, Ty::Float64);
    }
    for i in 8..16 {
        let p = f.params[i];
        acc = bin(&mut f, b, BinOp::Add, acc, p, Ty::Float64);
    }
    f.set_term(b, Term::Return(Some(acc)));
    f
}

fn build_many_caller_fn() -> Function {
    let mut f = Function::new(
        "many_caller",
        &[("n", Ty::Int), ("x", Ty::Float64)],
        Ty::Int,
    );
    let n = f.params[0];
    let x = f.params[1];
    let b = 0;
    let mut args = Vec::new();
    for k in 0..8i64 {
        let c = int_const(&mut f, b, k);
        args.push(bin(&mut f, b, BinOp::Add, n, c, Ty::Int));
    }
    for k in 0..8i64 {
        let c = f64_const(&mut f, b, k as f64 * 0.5);
        args.push(bin(&mut f, b, BinOp::Add, x, c, Ty::Float64));
    }
    let r = call(&mut f, b, "many", args, Ty::Float64);
    let ri = cast(&mut f, b, r, Ty::Int);
    f.set_term(b, Term::Return(Some(ri)));
    f
}

fn build_frec_fn() -> Function {
    let mut f = Function::new(
        "frec",
        &[("base", Ty::Float64), ("n", Ty::Int)],
        Ty::Float64,
    );
    let base = f.params[0];
    let n = f.params[1];
    let b = 0;
    let zero = int_const(&mut f, b, 0);
    let one_i = int_const(&mut f, b, 1);
    let one_f = f64_const(&mut f, b, 1.0);
    let cond = f.emit(
        b,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: n,
            rhs: zero,
        },
        Ty::Bool,
    );
    let base_b = f.add_block("base");
    let rec_b = f.add_block("rec");
    f.set_term(
        b,
        Term::CondBr {
            cond,
            then_block: base_b,
            else_block: rec_b,
        },
    );
    f.set_term(base_b, Term::Return(Some(one_f)));
    let nm1 = bin(&mut f, rec_b, BinOp::Sub, n, one_i, Ty::Int);
    let sub = call(&mut f, rec_b, "frec", vec![base, nm1], Ty::Float64);
    let res = bin(&mut f, rec_b, BinOp::Mul, base, sub, Ty::Float64);
    f.set_term(rec_b, Term::Return(Some(res)));
    f
}

fn build_calls_module() -> Module {
    let mut m = Module::new("call_preserve");
    m.add_function(build_heavy_fn());
    m.add_function(build_mix_fn());
    m.add_function(build_many_fn());
    m.add_function(build_many_caller_fn());
    m.add_function(build_frec_fn());

    let mut main = Function::new("main", &[], Ty::Int);
    let b = 0;
    let c5 = int_const(&mut main, b, 5);
    let x125 = f64_const(&mut main, b, 1.25);
    let mix_v = call(&mut main, b, "mix", vec![c5, x125], Ty::Float64);
    let mix_i = cast(&mut main, b, mix_v, Ty::Int);
    let c2 = int_const(&mut main, b, 2);
    let x15 = f64_const(&mut main, b, 1.5);
    let mc = call(&mut main, b, "many_caller", vec![c2, x15], Ty::Int);
    let f15 = f64_const(&mut main, b, 1.5);
    let c3 = int_const(&mut main, b, 3);
    let fr = call(&mut main, b, "frec", vec![f15, c3], Ty::Float64);
    let fri = cast(&mut main, b, fr, Ty::Int);
    let t = bin(&mut main, b, BinOp::Add, mix_i, mc, Ty::Int);
    let res = bin(&mut main, b, BinOp::Add, t, fri, Ty::Int);
    main.set_term(b, Term::Return(Some(res)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn regalloc_calls_preserve_live_state_and_match_parity() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_calls_module();
    verify(&m).unwrap();

    let mut interp = Interpreter::new(&m);
    let entry = interp.run_entry(&[]).unwrap();
    let want_entry = match entry {
        Value::Int(v) => v,
        other => panic!("unexpected entry value {other:?}"),
    };

    let (src, _) = asm_x64::emit_masm(&m).unwrap();
    assert_gpr_saved(&src, &ALL_GPRS);
    assert_xmm_saved(&src, &ALL_XMMS);

    let dir = temp_dir("call_preserve");
    {
        let mut jit = jit_engine(&m, &dir);
        for &(n, x) in &[(5i64, 1.25f64), (-2, -3.75), (0, 0.5), (17, 2.0)] {
            let args = [Value::Int(n), Value::Float64(x)];
            let want = interp_call(&m, "mix", &args);
            let got = run_native(&mut jit, "mix", &args);
            assert_same_value(&got, &want, &format!("mix({n}, {x})"));
        }
        for &(n, x) in &[(2i64, 1.5f64), (0, 0.0), (-4, 2.25)] {
            let args = [Value::Int(n), Value::Float64(x)];
            let want = interp_call(&m, "many_caller", &args);
            let got = run_native(&mut jit, "many_caller", &args);
            assert_same_value(&got, &want, &format!("many_caller({n}, {x})"));
        }
        for &(base, n) in &[(1.5f64, 5i64), (2.0, 10), (-0.5, 3), (1.25, 0), (1.25, 1)] {
            let args = [Value::Float64(base), Value::Int(n)];
            let want = interp_call(&m, "frec", &args);
            let got = run_native(&mut jit, "frec", &args);
            assert_same_value(&got, &want, &format!("frec({base}, {n})"));
        }
    }
    let out = run_aot(&m, &dir);
    assert_eq!(out, want_entry.to_string());
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Scalar operations, casts, builtins and RangeCond parity.
// ---------------------------------------------------------------------------

fn build_opmix_fn() -> Function {
    let mut f = Function::new("opmix", &[("n", Ty::Int), ("x", Ty::Float64)], Ty::Int);
    let n = f.params[0];
    let x = f.params[1];
    let b = 0;
    let mut acc = int_const(&mut f, b, 0);
    let c1 = int_const(&mut f, b, 1);
    let c2 = int_const(&mut f, b, 2);
    let c3 = int_const(&mut f, b, 3);
    let c7 = int_const(&mut f, b, 7);
    let neg_one = int_const(&mut f, b, -1);

    for op in [UnOp::Neg, UnOp::Pos, UnOp::Invert] {
        let v = f.emit(b, Inst::Un { op, value: n }, Ty::Int);
        acc = add_acc(&mut f, b, acc, v);
    }
    for (op, rhs) in [
        (BinOp::Add, c3),
        (BinOp::Sub, c7),
        (BinOp::Mul, c3),
        (BinOp::Div, c3),
        (BinOp::FloorDiv, c3),
        (BinOp::Mod, c3),
        (BinOp::Pow, c2),
        (BinOp::Shl, c1),
        (BinOp::Shr, c1),
        (BinOp::BitAnd, c7),
        (BinOp::BitOr, c2),
        (BinOp::BitXor, c3),
    ] {
        let v = bin(&mut f, b, op, n, rhs, Ty::Int);
        acc = add_acc(&mut f, b, acc, v);
    }

    // i64::MIN / -1 and i64::MIN % -1: Div/FloorDiv yield MIN, Mod yields 0.
    // XOR-ing the three results cancels to zero when all three agree.
    let i64min = int_const(&mut f, b, i64::MIN);
    for op in [BinOp::Div, BinOp::FloorDiv, BinOp::Mod] {
        let v = bin(&mut f, b, op, i64min, neg_one, Ty::Int);
        acc = bin(&mut f, b, BinOp::BitXor, acc, v, Ty::Int);
    }

    for op in [
        CmpOp::Eq,
        CmpOp::NotEq,
        CmpOp::Lt,
        CmpOp::LtE,
        CmpOp::Gt,
        CmpOp::GtE,
    ] {
        let c = f.emit(
            b,
            Inst::Cmp {
                op,
                lhs: n,
                rhs: c3,
            },
            Ty::Bool,
        );
        let ci = cast(&mut f, b, c, Ty::Int);
        acc = add_acc(&mut f, b, acc, ci);
    }

    let lt = f.emit(
        b,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: n,
            rhs: c3,
        },
        Ty::Bool,
    );
    let not_lt = f.emit(
        b,
        Inst::Un {
            op: UnOp::Not,
            value: lt,
        },
        Ty::Bool,
    );
    let not_i = cast(&mut f, b, not_lt, Ty::Int);
    acc = add_acc(&mut f, b, acc, not_i);
    let zero_i = int_const(&mut f, b, 0);
    let five_i = int_const(&mut f, b, 5);
    let zero_b = cast(&mut f, b, zero_i, Ty::Bool);
    let five_b = cast(&mut f, b, five_i, Ty::Bool);
    for bv in [zero_b, five_b] {
        let iv = cast(&mut f, b, bv, Ty::Int);
        acc = add_acc(&mut f, b, acc, iv);
    }

    let half = f64_const(&mut f, b, 0.5);
    let two_f = f64_const(&mut f, b, 2.0);
    let neg15 = f64_const(&mut f, b, -1.5);
    let zero_f = f64_const(&mut f, b, 0.0);
    let x_plus = bin(&mut f, b, BinOp::Add, x, half, Ty::Float64);
    let x_mul = bin(&mut f, b, BinOp::Mul, x, two_f, Ty::Float64);
    let x_sub = bin(&mut f, b, BinOp::Sub, x, neg15, Ty::Float64);
    let x_div = bin(&mut f, b, BinOp::Div, x, half, Ty::Float64);
    let x_neg = f.emit(
        b,
        Inst::Un {
            op: UnOp::Neg,
            value: x_plus,
        },
        Ty::Float64,
    );
    let x_pos = f.emit(
        b,
        Inst::Un {
            op: UnOp::Pos,
            value: x_sub,
        },
        Ty::Float64,
    );
    for fv in [x_plus, x_mul, x_sub, x_div, x_neg, x_pos] {
        let scaled = bin(&mut f, b, BinOp::Mul, fv, two_f, Ty::Float64);
        let iv = cast(&mut f, b, scaled, Ty::Int);
        acc = add_acc(&mut f, b, acc, iv);
    }
    for op in [
        CmpOp::Eq,
        CmpOp::NotEq,
        CmpOp::Lt,
        CmpOp::LtE,
        CmpOp::Gt,
        CmpOp::GtE,
    ] {
        let c = f.emit(
            b,
            Inst::Cmp {
                op,
                lhs: x,
                rhs: two_f,
            },
            Ty::Bool,
        );
        let ci = cast(&mut f, b, c, Ty::Int);
        acc = add_acc(&mut f, b, acc, ci);
    }

    let abs_n = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Abs,
            args: vec![n],
        },
        Ty::Int,
    );
    let min_n = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Min,
            args: vec![n, c3],
        },
        Ty::Int,
    );
    let max_n = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Max,
            args: vec![n, c3],
        },
        Ty::Int,
    );
    for v in [abs_n, min_n, max_n] {
        acc = add_acc(&mut f, b, acc, v);
    }
    let abs_x = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Abs,
            args: vec![x],
        },
        Ty::Float64,
    );
    let min_x = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Min,
            args: vec![x, two_f],
        },
        Ty::Float64,
    );
    let max_x = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Max,
            args: vec![x, neg15],
        },
        Ty::Float64,
    );
    for fv in [abs_x, min_x, max_x] {
        let scaled = bin(&mut f, b, BinOp::Mul, fv, two_f, Ty::Float64);
        let iv = cast(&mut f, b, scaled, Ty::Int);
        acc = add_acc(&mut f, b, acc, iv);
    }
    let q25 = f64_const(&mut f, b, 0.25);
    let x_sq = bin(&mut f, b, BinOp::Mul, x, x, Ty::Float64);
    let x_sq_in = bin(&mut f, b, BinOp::Add, x_sq, q25, Ty::Float64);
    let sq = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Sqrt,
            args: vec![x_sq_in],
        },
        Ty::Float64,
    );
    let thousand = f64_const(&mut f, b, 1000.0);
    let sq_scaled = bin(&mut f, b, BinOp::Mul, sq, thousand, Ty::Float64);
    let sq_i = cast(&mut f, b, sq_scaled, Ty::Int);
    acc = add_acc(&mut f, b, acc, sq_i);

    let n_f = cast(&mut f, b, n, Ty::Float64);
    let n_f_half = bin(&mut f, b, BinOp::Mul, n_f, half, Ty::Float64);
    let c0125 = f64_const(&mut f, b, 0.125);
    let n_f_mix = bin(&mut f, b, BinOp::Add, n_f_half, c0125, Ty::Float64);
    let n_back = cast(&mut f, b, n_f_mix, Ty::Int);
    acc = add_acc(&mut f, b, acc, n_back);
    let neg125 = f64_const(&mut f, b, -1.25);
    let x_neg125 = bin(&mut f, b, BinOp::Mul, x, neg125, Ty::Float64);
    let x_trunc = cast(&mut f, b, x_neg125, Ty::Int);
    acc = add_acc(&mut f, b, acc, x_trunc);
    let x_bool = cast(&mut f, b, x, Ty::Bool);
    let x_bool_i = cast(&mut f, b, x_bool, Ty::Int);
    acc = add_acc(&mut f, b, acc, x_bool_i);
    let z_bool = cast(&mut f, b, zero_f, Ty::Bool);
    let z_bool_i = cast(&mut f, b, z_bool, Ty::Int);
    acc = add_acc(&mut f, b, acc, z_bool_i);
    let x_f32 = cast(&mut f, b, x, Ty::Float32);
    let x_back = cast(&mut f, b, x_f32, Ty::Float64);
    let round_cmp = f.emit(
        b,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: x_back,
            rhs: x_plus,
        },
        Ty::Bool,
    );
    let round_i = cast(&mut f, b, round_cmp, Ty::Int);
    acc = add_acc(&mut f, b, acc, round_i);
    let f32_trunc = cast(&mut f, b, x_f32, Ty::Int);
    acc = add_acc(&mut f, b, acc, f32_trunc);
    let f32_bool = cast(&mut f, b, x_f32, Ty::Bool);
    let f32_bool_i = cast(&mut f, b, f32_bool, Ty::Int);
    acc = add_acc(&mut f, b, acc, f32_bool_i);

    let ten_i = int_const(&mut f, b, 10);
    let neg_ten = int_const(&mut f, b, -10);
    let step_zero = int_const(&mut f, b, 0);
    for (a, bound, step) in [(n, ten_i, c1), (n, neg_ten, neg_one), (n, c3, step_zero)] {
        let rc = f.emit(
            b,
            Inst::Builtin {
                op: Builtin::RangeCond,
                args: vec![a, bound, step],
            },
            Ty::Bool,
        );
        let rci = cast(&mut f, b, rc, Ty::Int);
        acc = add_acc(&mut f, b, acc, rci);
    }

    let floor = int_const(&mut f, b, -1000);
    let assert_cond = f.emit(
        b,
        Inst::Cmp {
            op: CmpOp::Gt,
            lhs: n,
            rhs: floor,
        },
        Ty::Bool,
    );
    let _ = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Assert,
            args: vec![assert_cond],
        },
        Ty::None,
    );
    f.set_term(b, Term::Return(Some(acc)));
    f
}

fn build_float_ops_fn() -> Function {
    let mut f = Function::new("float_ops", &[("x", Ty::Float64)], Ty::Float64);
    let x = f.params[0];
    let b = 0;
    let half = f64_const(&mut f, b, 0.5);
    let two = f64_const(&mut f, b, 2.0);
    let neg15 = f64_const(&mut f, b, -1.5);
    let three = f64_const(&mut f, b, 3.0);
    let neg25 = f64_const(&mut f, b, -2.5);
    let q25 = f64_const(&mut f, b, 0.25);
    let t = f64_const(&mut f, b, 0.125);
    let xp = bin(&mut f, b, BinOp::Add, x, half, Ty::Float64);
    let xm = bin(&mut f, b, BinOp::Mul, x, two, Ty::Float64);
    let xs = bin(&mut f, b, BinOp::Sub, x, neg15, Ty::Float64);
    let xd = bin(&mut f, b, BinOp::Div, xp, half, Ty::Float64);
    let neg = f.emit(
        b,
        Inst::Un {
            op: UnOp::Neg,
            value: xs,
        },
        Ty::Float64,
    );
    let pos = f.emit(
        b,
        Inst::Un {
            op: UnOp::Pos,
            value: xm,
        },
        Ty::Float64,
    );
    let absn = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Abs,
            args: vec![neg],
        },
        Ty::Float64,
    );
    let mn = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Min,
            args: vec![absn, three],
        },
        Ty::Float64,
    );
    let mx = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Max,
            args: vec![mn, neg25],
        },
        Ty::Float64,
    );
    let mx_sq = bin(&mut f, b, BinOp::Mul, mx, mx, Ty::Float64);
    let sq_in = bin(&mut f, b, BinOp::Add, mx_sq, q25, Ty::Float64);
    let sq = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Sqrt,
            args: vec![sq_in],
        },
        Ty::Float64,
    );
    let xf = cast(&mut f, b, x, Ty::Float32);
    let xb = cast(&mut f, b, xf, Ty::Float64);
    let a = bin(&mut f, b, BinOp::Add, sq, xb, Ty::Float64);
    let b2 = bin(&mut f, b, BinOp::Add, xd, pos, Ty::Float64);
    let c = bin(&mut f, b, BinOp::Sub, a, b2, Ty::Float64);
    let d = bin(&mut f, b, BinOp::Add, c, xp, Ty::Float64);
    let e = bin(&mut f, b, BinOp::Mul, d, t, Ty::Float64);
    let res = bin(&mut f, b, BinOp::Add, e, xs, Ty::Float64);
    f.set_term(b, Term::Return(Some(res)));
    f
}

fn build_f32_ops_fn() -> Function {
    let mut f = Function::new(
        "f32_ops",
        &[("a", Ty::Float32), ("b", Ty::Float32)],
        Ty::Float32,
    );
    let a = f.params[0];
    let bpar = f.params[1];
    let b = 0;
    let half = f32_const(&mut f, b, 0.5);
    let two = f32_const(&mut f, b, 2.0);
    let neg = f.emit(
        b,
        Inst::Un {
            op: UnOp::Neg,
            value: a,
        },
        Ty::Float32,
    );
    let pos = f.emit(
        b,
        Inst::Un {
            op: UnOp::Pos,
            value: bpar,
        },
        Ty::Float32,
    );
    let add = bin(&mut f, b, BinOp::Add, a, pos, Ty::Float32);
    let sub = bin(&mut f, b, BinOp::Sub, add, half, Ty::Float32);
    let mul = bin(&mut f, b, BinOp::Mul, sub, two, Ty::Float32);
    let div = bin(&mut f, b, BinOp::Div, mul, bpar, Ty::Float32);
    let absn = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Abs,
            args: vec![neg],
        },
        Ty::Float32,
    );
    let mn = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Min,
            args: vec![div, absn],
        },
        Ty::Float32,
    );
    let mx = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Max,
            args: vec![mn, a],
        },
        Ty::Float32,
    );
    let sq_in = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Abs,
            args: vec![mx],
        },
        Ty::Float32,
    );
    let sq = f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Sqrt,
            args: vec![sq_in],
        },
        Ty::Float32,
    );
    let cmp = f.emit(
        b,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: a,
            rhs: bpar,
        },
        Ty::Bool,
    );
    let ci = cast(&mut f, b, cmp, Ty::Int);
    let cf = cast(&mut f, b, ci, Ty::Float32);
    let res = bin(&mut f, b, BinOp::Add, sq, cf, Ty::Float32);
    f.set_term(b, Term::Return(Some(res)));
    f
}

fn build_ops_module() -> Module {
    let mut m = Module::new("ops_parity");
    m.add_function(build_opmix_fn());
    m.add_function(build_float_ops_fn());
    m.add_function(build_f32_ops_fn());

    let mut main = Function::new("main", &[], Ty::Int);
    let b = 0;
    let n7 = int_const(&mut main, b, 7);
    let x275 = f64_const(&mut main, b, 2.75);
    let a = call(&mut main, b, "opmix", vec![n7, x275], Ty::Int);
    let bf = call(&mut main, b, "float_ops", vec![x275], Ty::Float64);
    let bi = cast(&mut main, b, bf, Ty::Int);
    let c125 = f32_const(&mut main, b, 1.25);
    let c25 = f32_const(&mut main, b, 2.5);
    let cf = call(&mut main, b, "f32_ops", vec![c125, c25], Ty::Float32);
    let ci = cast(&mut main, b, cf, Ty::Int);
    let t = bin(&mut main, b, BinOp::Add, a, bi, Ty::Int);
    let res = bin(&mut main, b, BinOp::Add, t, ci, Ty::Int);
    main.set_term(b, Term::Return(Some(res)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn regalloc_ops_casts_builtins_and_rangecond_match_parity() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_ops_module();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let entry = interp.run_entry(&[]).unwrap();
    let want_entry = match entry {
        Value::Int(v) => v,
        other => panic!("unexpected entry value {other:?}"),
    };

    let dir = temp_dir("ops_parity");
    {
        let mut jit = jit_engine(&m, &dir);
        for &(n, x) in &[(7i64, 2.75f64), (-7, -1.5), (0, 3.0), (-1, 0.1)] {
            let args = [Value::Int(n), Value::Float64(x)];
            let want = interp_call(&m, "opmix", &args);
            let got = run_native(&mut jit, "opmix", &args);
            assert_same_value(&got, &want, &format!("opmix({n}, {x})"));
        }
        for &x in &[2.75f64, -1.5, 0.1, 0.0, -3.0] {
            let want = interp_call(&m, "float_ops", &[Value::Float64(x)]);
            let got = run_native(&mut jit, "float_ops", &[Value::Float64(x)]);
            assert_same_value(&got, &want, &format!("float_ops({x})"));
        }
        for &(a, b) in &[(1.25f32, 2.5f32), (-3.5, 0.5), (0.1, 4.0), (2.0, -1.25)] {
            let args = [Value::Float32(a), Value::Float32(b)];
            let want = interp_call(&m, "f32_ops", &args);
            let got = run_native(&mut jit, "f32_ops", &args);
            assert_same_value(&got, &want, &format!("f32_ops({a}, {b})"));
        }
    }
    let out = run_aot(&m, &dir);
    assert_eq!(out, want_entry.to_string());
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Print builtin: varargs ABI and live values across printf calls.
// ---------------------------------------------------------------------------

fn build_print_module() -> Module {
    let mut m = Module::new("print_parity");
    let mut f = Function::new("main", &[], Ty::Int);
    let b = 0;
    let s1 = f.emit(b, Inst::Const(Const::Str("v=".into())), Ty::Str);
    let s2 = f.emit(b, Inst::Const(Const::Str("ok=".into())), Ty::Str);
    let three = int_const(&mut f, b, 3);
    let four = int_const(&mut f, b, 4);
    let sum = bin(&mut f, b, BinOp::Add, three, four, Ty::Int);
    let product = bin(&mut f, b, BinOp::Mul, three, four, Ty::Int);
    let tru = f.emit(b, Inst::Const(Const::Bool(true)), Ty::Bool);
    let fals = f.emit(b, Inst::Const(Const::Bool(false)), Ty::Bool);
    let f64v = f64_const(&mut f, b, 2.5);
    let f32v = f32_const(&mut f, b, 0.5);
    let none = f.emit(b, Inst::Const(Const::None), Ty::None);
    f.emit(
        b,
        Inst::Builtin {
            op: Builtin::Print,
            args: vec![s1, sum, s2, tru, fals, f64v, f32v, none],
        },
        Ty::None,
    );
    // `sum` and `product` stay live across the printf calls.
    let scaled = bin(&mut f, b, BinOp::Mul, sum, product, Ty::Int);
    let minus5 = int_const(&mut f, b, -5);
    let res = bin(&mut f, b, BinOp::Add, scaled, minus5, Ty::Int);
    f.set_term(b, Term::Return(Some(res)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn regalloc_print_varargs_and_live_values_match_interpreter() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_print_module();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let res = interp.run_entry(&[]).unwrap();
    assert!(matches!(res, Value::Int(79)), "result={res:?}");
    assert_eq!(interp.output, "v= 7 ok= True False 2.5 0.5 None");

    let dir = temp_dir("print_parity");
    let out = run_aot(&m, &dir);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 2, "output={out:?}");
    assert_eq!(lines[0], interp.output);
    assert_eq!(lines[1], "79");
    let _ = std::fs::remove_dir_all(&dir);
}
