//! Parity tests for the scalar code-generation improvements in the MASM x64
//! backend: scheduled pure regions, graph-colouring coalescing hints, fused
//! compare-and-branch lowering (integer, F64, F32, including NaN/Inf/signed
//! zero), destination-aware integer/float binary operations and immediate
//! operands, branch fallthrough with phi edge copies, and float division traps.
//!
//! Every test compares the native JIT result with the reference interpreter
//! (and, where an independent expected value is available, with that value),
//! and runs the whole module through the coordinated optimizer as well.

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
    let dir = std::env::temp_dir().join(format!("nyx_uir_cg_{}_{}", tag, n));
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

fn interp_call(m: &Module, name: &str, args: &[Value]) -> Value {
    let mut interp = Interpreter::new(m);
    interp.call(name, args).unwrap()
}

fn jit_engine(m: &Module, dir: &Path) -> JitEngine {
    JitEngine::new(
        m.clone(),
        JitConfig {
            hot_threshold: 1,
            max_cache_entries: 128,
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

// ---------------------------------------------------------------------------
// Module builders
// ---------------------------------------------------------------------------

fn cmp_fn_name(prefix: &str, op: CmpOp) -> String {
    format!("cmp_{}_{}", prefix, op.name())
}

fn build_cmp_branch_fn(name: &str, ty: Ty, op: CmpOp, false_fallthrough: bool) -> Function {
    let mut f = Function::new(name, &[("a", ty.clone()), ("b", ty.clone())], Ty::Int);
    let a = f.params[0];
    let b = f.params[1];
    let b1 = f.add_block("b1");
    let b2 = f.add_block("b2");
    let (then_b, else_b) = if false_fallthrough {
        (b2, b1)
    } else {
        (b1, b2)
    };
    let cond = f.emit(0, Inst::Cmp { op, lhs: a, rhs: b }, Ty::Bool);
    f.set_term(
        0,
        Term::CondBr {
            cond,
            then_block: then_b,
            else_block: else_b,
        },
    );
    let one = int_const(&mut f, then_b, 1);
    f.set_term(then_b, Term::Return(Some(one)));
    let zero = int_const(&mut f, else_b, 0);
    f.set_term(else_b, Term::Return(Some(zero)));
    f
}

fn build_cmp_imm_fn(name: &str, op: CmpOp, rhs: i64, false_fallthrough: bool) -> Function {
    let mut f = Function::new(name, &[("x", Ty::Int)], Ty::Int);
    let x = f.params[0];
    let b1 = f.add_block("b1");
    let b2 = f.add_block("b2");
    let (then_b, else_b) = if false_fallthrough {
        (b2, b1)
    } else {
        (b1, b2)
    };
    let c = int_const(&mut f, 0, rhs);
    let cond = f.emit(0, Inst::Cmp { op, lhs: x, rhs: c }, Ty::Bool);
    f.set_term(
        0,
        Term::CondBr {
            cond,
            then_block: then_b,
            else_block: else_b,
        },
    );
    let one = int_const(&mut f, then_b, 1);
    f.set_term(then_b, Term::Return(Some(one)));
    let zero = int_const(&mut f, else_b, 0);
    f.set_term(else_b, Term::Return(Some(zero)));
    f
}

fn build_int_bin_fn(name: &str, op: BinOp) -> Function {
    let mut f = Function::new(name, &[("a", Ty::Int), ("b", Ty::Int)], Ty::Int);
    let a = f.params[0];
    let b = f.params[1];
    let v = bin(&mut f, 0, op, a, b, Ty::Int);
    f.set_term(0, Term::Return(Some(v)));
    f
}

fn combine_ints(f: &mut Function, b: BlockId, vals: &[ValueId], start: ValueId) -> ValueId {
    let mut acc = start;
    for (i, &v) in vals.iter().enumerate() {
        let op = if i % 2 == 0 {
            BinOp::Add
        } else {
            BinOp::BitXor
        };
        acc = bin(f, b, op, acc, v, Ty::Int);
    }
    acc
}

/// Exercises every int binary form against small signed-32-bit immediates,
/// including i32::MIN / i32::MAX sign-extension boundaries, in both operand
/// orders, plus unary operations and a destination that can alias an operand.
fn build_int_imm_chain_fn() -> Function {
    let mut f = Function::new("int_imm_chain", &[("x", Ty::Int)], Ty::Int);
    let x = f.params[0];
    let b = 0;
    let i32min = int_const(&mut f, b, i32::MIN as i64);
    let i32max = int_const(&mut f, b, i32::MAX as i64);
    let neg1 = int_const(&mut f, b, -1);
    let add_r = bin(&mut f, b, BinOp::Add, x, i32min, Ty::Int);
    let sub_l = bin(&mut f, b, BinOp::Sub, i32max, x, Ty::Int);
    let sub_r = bin(&mut f, b, BinOp::Sub, x, i32max, Ty::Int);
    let mul_r = bin(&mut f, b, BinOp::Mul, x, neg1, Ty::Int);
    let add_l = bin(&mut f, b, BinOp::Add, i32min, x, Ty::Int);
    let mul_l = bin(&mut f, b, BinOp::Mul, i32max, x, Ty::Int);
    let and_r = bin(&mut f, b, BinOp::BitAnd, x, i32min, Ty::Int);
    let or_r = bin(&mut f, b, BinOp::BitOr, x, i32max, Ty::Int);
    let xor_l = bin(&mut f, b, BinOp::BitXor, neg1, x, Ty::Int);
    let and_l = bin(&mut f, b, BinOp::BitAnd, i32max, x, Ty::Int);
    let inv = f.emit(
        b,
        Inst::Un {
            op: UnOp::Invert,
            value: x,
        },
        Ty::Int,
    );
    let neg = f.emit(
        b,
        Inst::Un {
            op: UnOp::Neg,
            value: x,
        },
        Ty::Int,
    );
    let vals = [
        add_r, sub_l, sub_r, mul_r, add_l, mul_l, and_r, or_r, xor_l, and_l, inv, neg,
    ];
    let start = int_const(&mut f, b, 0x5A5A_5A5A);
    let acc = combine_ints(&mut f, b, &vals, start);
    f.set_term(b, Term::Return(Some(acc)));
    f
}

/// Constants outside signed 32-bit range must be materialised rather than
/// folded into x86 imm32 operands; arithmetic still wraps modulo 2^64.
fn build_int_big_const_chain_fn() -> Function {
    let mut f = Function::new("int_big_const_chain", &[("x", Ty::Int)], Ty::Int);
    let x = f.params[0];
    let b = 0;
    let max = int_const(&mut f, b, i64::MAX);
    let min = int_const(&mut f, b, i64::MIN);
    let over = int_const(&mut f, b, i64::from(i32::MAX) + 1);
    let under = int_const(&mut f, b, i64::from(i32::MIN) - 1);
    let v1 = bin(&mut f, b, BinOp::Add, x, max, Ty::Int);
    let v2 = bin(&mut f, b, BinOp::Sub, x, min, Ty::Int);
    let v3 = bin(&mut f, b, BinOp::Mul, x, over, Ty::Int);
    let v4 = bin(&mut f, b, BinOp::Sub, over, x, Ty::Int);
    let v5 = bin(&mut f, b, BinOp::BitAnd, x, min, Ty::Int);
    let v6 = bin(&mut f, b, BinOp::BitOr, under, x, Ty::Int);
    let v7 = bin(&mut f, b, BinOp::BitXor, x, max, Ty::Int);
    let vals = [v1, v2, v3, v4, v5, v6, v7];
    let start = int_const(&mut f, b, -7);
    let acc = combine_ints(&mut f, b, &vals, start);
    f.set_term(b, Term::Return(Some(acc)));
    f
}

/// A branch whose then/else edge targets a block with two phis.  The two
/// variants swap the target order so one exercises the false-fallthrough
/// layout and the other places the phi copies on the other edge.
fn build_phi_edge_fn(name: &str, else_merge: bool) -> Function {
    let mut f = Function::new(name, &[("a", Ty::Int), ("b", Ty::Int)], Ty::Int);
    let a = f.params[0];
    let b = f.params[1];
    let entry = 0;
    let merge = f.add_block("merge");
    let other = f.add_block("other");
    let cond = f.emit(
        entry,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: a,
            rhs: b,
        },
        Ty::Bool,
    );
    let (then_block, else_block) = if else_merge {
        (other, merge)
    } else {
        (merge, other)
    };
    f.set_term(
        entry,
        Term::CondBr {
            cond,
            then_block,
            else_block,
        },
    );
    let one = int_const(&mut f, other, 1);
    let two = int_const(&mut f, other, 2);
    let a_plus = bin(&mut f, other, BinOp::Add, a, one, Ty::Int);
    let b_minus = bin(&mut f, other, BinOp::Sub, b, two, Ty::Int);
    f.set_term(other, Term::Br(merge));
    let p1 = f.emit(merge, Inst::Phi(vec![]), Ty::Int);
    let p2 = f.emit(merge, Inst::Phi(vec![]), Ty::Int);
    f.values[p1 as usize].inst = Inst::Phi(vec![(entry, a), (other, a_plus)]);
    f.values[p2 as usize].inst = Inst::Phi(vec![(entry, b), (other, b_minus)]);
    let hundred = int_const(&mut f, merge, 100);
    let t = bin(&mut f, merge, BinOp::Mul, p1, hundred, Ty::Int);
    let res = bin(&mut f, merge, BinOp::Add, t, p2, Ty::Int);
    f.set_term(merge, Term::Return(Some(res)));
    f
}

const IMM_CASES: [(&str, CmpOp, i64); 8] = [
    ("imm_lt_i32min", CmpOp::Lt, i32::MIN as i64),
    ("imm_le_i32max", CmpOp::LtE, i32::MAX as i64),
    ("imm_eq_i32min", CmpOp::Eq, i32::MIN as i64),
    ("imm_ne_neg1", CmpOp::NotEq, -1),
    ("imm_gt_i32max", CmpOp::Gt, i32::MAX as i64),
    ("imm_ge_one", CmpOp::GtE, 1),
    ("imm_lt_i64max", CmpOp::Lt, i64::MAX),
    ("imm_gt_i64min", CmpOp::Gt, i64::MIN),
];

const INT_BIN_OPS: [BinOp; 6] = [
    BinOp::Add,
    BinOp::Sub,
    BinOp::Mul,
    BinOp::BitAnd,
    BinOp::BitOr,
    BinOp::BitXor,
];

const CMP_OPS: [CmpOp; 6] = [
    CmpOp::Eq,
    CmpOp::NotEq,
    CmpOp::Lt,
    CmpOp::LtE,
    CmpOp::Gt,
    CmpOp::GtE,
];

fn add_to_acc(
    f: &mut Function,
    b: BlockId,
    acc: ValueId,
    callee: &str,
    args: Vec<ValueId>,
) -> ValueId {
    let r = call(f, b, callee, args, Ty::Int);
    bin(f, b, BinOp::Add, acc, r, Ty::Int)
}

fn build_codegen_module() -> Module {
    let mut m = Module::new("codegen_parity");
    for (i, &op) in CMP_OPS.iter().enumerate() {
        let ff = i % 2 == 1;
        m.add_function(build_cmp_branch_fn(&cmp_fn_name("i", op), Ty::Int, op, ff));
        m.add_function(build_cmp_branch_fn(
            &cmp_fn_name("f64", op),
            Ty::Float64,
            op,
            ff,
        ));
        m.add_function(build_cmp_branch_fn(
            &cmp_fn_name("f32", op),
            Ty::Float32,
            op,
            ff,
        ));
    }
    for (i, &(name, op, rhs)) in IMM_CASES.iter().enumerate() {
        m.add_function(build_cmp_imm_fn(name, op, rhs, i % 2 == 1));
    }
    for &op in &INT_BIN_OPS {
        m.add_function(build_int_bin_fn(&format!("ibin_{}", op.name()), op));
    }
    m.add_function(build_int_imm_chain_fn());
    m.add_function(build_int_big_const_chain_fn());
    m.add_function(build_phi_edge_fn("phi_then_merge", false));
    m.add_function(build_phi_edge_fn("phi_else_merge", true));

    // Deterministic whole-module AOT driver.  Helper functions take parameters
    // so the optimizer cannot fold away their bodies.
    let mut main = Function::new("main", &[], Ty::Int);
    let b = 0;
    let mut acc = int_const(&mut main, b, 0);
    for &op in &CMP_OPS {
        let i7 = int_const(&mut main, b, 7);
        let i3 = int_const(&mut main, b, 3);
        acc = add_to_acc(&mut main, b, acc, &cmp_fn_name("i", op), vec![i7, i3]);
        let f1 = f64_const(&mut main, b, 1.5);
        let f2 = f64_const(&mut main, b, 2.5);
        acc = add_to_acc(&mut main, b, acc, &cmp_fn_name("f64", op), vec![f1, f2]);
        let g1 = f32_const(&mut main, b, 1.5);
        let g2 = f32_const(&mut main, b, 2.5);
        acc = add_to_acc(&mut main, b, acc, &cmp_fn_name("f32", op), vec![g1, g2]);
    }
    for &(name, _, _) in &IMM_CASES {
        let x = int_const(&mut main, b, -7);
        acc = add_to_acc(&mut main, b, acc, name, vec![x]);
    }
    for &op in &INT_BIN_OPS {
        let a = int_const(&mut main, b, -123_456_789_012);
        let c = int_const(&mut main, b, 987_654_321);
        acc = add_to_acc(
            &mut main,
            b,
            acc,
            &format!("ibin_{}", op.name()),
            vec![a, c],
        );
    }
    let x = int_const(&mut main, b, 123_456_789);
    acc = add_to_acc(&mut main, b, acc, "int_imm_chain", vec![x]);
    let x2 = int_const(&mut main, b, -123_456_789);
    acc = add_to_acc(&mut main, b, acc, "int_big_const_chain", vec![x2]);
    let p1 = int_const(&mut main, b, 3);
    let p2 = int_const(&mut main, b, 7);
    acc = add_to_acc(&mut main, b, acc, "phi_then_merge", vec![p1, p2]);
    let p3 = int_const(&mut main, b, 3);
    let p4 = int_const(&mut main, b, 7);
    acc = add_to_acc(&mut main, b, acc, "phi_else_merge", vec![p3, p4]);
    let p5 = int_const(&mut main, b, 9);
    let p6 = int_const(&mut main, b, 2);
    acc = add_to_acc(&mut main, b, acc, "phi_then_merge", vec![p5, p6]);
    let p7 = int_const(&mut main, b, 9);
    let p8 = int_const(&mut main, b, 2);
    acc = add_to_acc(&mut main, b, acc, "phi_else_merge", vec![p7, p8]);
    main.set_term(b, Term::Return(Some(acc)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

fn build_div_module() -> Module {
    let mut m = Module::new("float_div_parity");

    let mut f64_fn = Function::new(
        "fdiv64",
        &[("a", Ty::Float64), ("b", Ty::Float64)],
        Ty::Float64,
    );
    let a = f64_fn.params[0];
    let b = f64_fn.params[1];
    let q = bin(&mut f64_fn, 0, BinOp::Div, a, b, Ty::Float64);
    f64_fn.set_term(0, Term::Return(Some(q)));
    m.add_function(f64_fn);

    let mut f32_fn = Function::new(
        "fdiv32",
        &[("a", Ty::Float32), ("b", Ty::Float32)],
        Ty::Float32,
    );
    let a = f32_fn.params[0];
    let b = f32_fn.params[1];
    let q = bin(&mut f32_fn, 0, BinOp::Div, a, b, Ty::Float32);
    f32_fn.set_term(0, Term::Return(Some(q)));
    m.add_function(f32_fn);

    // Non-commutative destination aliasing probes: the result is combined with
    // both operands after the division so the allocator has to keep them live
    // or spill them rather than clobbering a source.
    let mut mix = Function::new(
        "fdiv_mix",
        &[("a", Ty::Float64), ("b", Ty::Float64), ("c", Ty::Float64)],
        Ty::Float64,
    );
    let ma = mix.params[0];
    let mb = mix.params[1];
    let mc = mix.params[2];
    let q = bin(&mut mix, 0, BinOp::Div, ma, mb, Ty::Float64);
    let s = bin(&mut mix, 0, BinOp::Sub, q, mc, Ty::Float64);
    let r = bin(&mut mix, 0, BinOp::Mul, s, mb, Ty::Float64);
    mix.set_term(0, Term::Return(Some(r)));
    m.add_function(mix);

    let mut main = Function::new("main", &[], Ty::Int);
    let zero = int_const(&mut main, 0, 0);
    main.set_term(0, Term::Return(Some(zero)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

fn expect_cmp(op: CmpOp, ord: std::cmp::Ordering) -> i64 {
    let b = match op {
        CmpOp::Eq => ord == std::cmp::Ordering::Equal,
        CmpOp::NotEq => ord != std::cmp::Ordering::Equal,
        CmpOp::Lt => ord == std::cmp::Ordering::Less,
        CmpOp::LtE => ord != std::cmp::Ordering::Greater,
        CmpOp::Gt => ord == std::cmp::Ordering::Greater,
        CmpOp::GtE => ord != std::cmp::Ordering::Less,
    };
    if b {
        1
    } else {
        0
    }
}

fn expect_f64(op: CmpOp, a: f64, b: f64) -> i64 {
    let r = match op {
        CmpOp::Eq => a == b,
        CmpOp::NotEq => a != b,
        CmpOp::Lt => a < b,
        CmpOp::LtE => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::GtE => a >= b,
    };
    if r {
        1
    } else {
        0
    }
}

fn expect_f32(op: CmpOp, a: f32, b: f32) -> i64 {
    let r = match op {
        CmpOp::Eq => a == b,
        CmpOp::NotEq => a != b,
        CmpOp::Lt => a < b,
        CmpOp::LtE => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::GtE => a >= b,
    };
    if r {
        1
    } else {
        0
    }
}

fn check_native_interp(
    m: &Module,
    jit: &mut JitEngine,
    name: &str,
    args: &[Value],
    expected: Option<Value>,
    ctx: &str,
) {
    let want = interp_call(m, name, args);
    if let Some(exp) = expected {
        assert_same_value(&want, &exp, &format!("{ctx} interpreter"));
    }
    let got = run_native(jit, name, args);
    assert_same_value(&got, &want, ctx);
}

fn run_codegen_suite(m: &Module, label: &str) {
    let dir = temp_dir(label);
    let mut interp = Interpreter::new(m);
    let entry = interp.run_entry(&[]).unwrap();
    let expected_entry = match entry {
        Value::Int(v) => v,
        other => panic!("unexpected entry value {other:?}"),
    };
    {
        let mut jit = jit_engine(m, &dir);

        let ints = [
            i64::MIN,
            i64::MIN + 1,
            i64::from(i32::MIN) - 1,
            i64::from(i32::MIN),
            i64::from(i32::MAX),
            i64::from(i32::MAX) + 1,
            i64::MAX - 1,
            i64::MAX,
            -2,
            -1,
            0,
            1,
            2,
        ];
        for &op in &CMP_OPS {
            let name = cmp_fn_name("i", op);
            for &a in &ints {
                for &b in &ints {
                    let args = [Value::Int(a), Value::Int(b)];
                    let ctx = format!("{label} {name}({a}, {b})");
                    check_native_interp(
                        m,
                        &mut jit,
                        &name,
                        &args,
                        Some(Value::Int(expect_cmp(op, a.cmp(&b)))),
                        &ctx,
                    );
                }
            }
        }

        let f64s = [
            0.0f64,
            -0.0f64,
            1.0,
            -1.0,
            0.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::NAN,
            -f64::NAN,
        ];
        for &op in &CMP_OPS {
            let name = cmp_fn_name("f64", op);
            for &a in &f64s {
                for &b in &f64s {
                    let args = [Value::Float64(a), Value::Float64(b)];
                    let ctx = format!(
                        "{label} {name}({:#018x}, {:#018x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                    check_native_interp(
                        m,
                        &mut jit,
                        &name,
                        &args,
                        Some(Value::Int(expect_f64(op, a, b))),
                        &ctx,
                    );
                }
            }
        }

        let f32s = [
            0.0f32,
            -0.0f32,
            1.0,
            -1.0,
            0.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            f32::NAN,
            -f32::NAN,
        ];
        for &op in &CMP_OPS {
            let name = cmp_fn_name("f32", op);
            for &a in &f32s {
                for &b in &f32s {
                    let args = [Value::Float32(a), Value::Float32(b)];
                    let ctx = format!(
                        "{label} {name}({:#010x}, {:#010x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                    check_native_interp(
                        m,
                        &mut jit,
                        &name,
                        &args,
                        Some(Value::Int(expect_f32(op, a, b))),
                        &ctx,
                    );
                }
            }
        }

        let imm_xs = [
            i64::MIN,
            i64::MAX,
            -2_147_483_649,
            -2_147_483_648,
            -2_147_483_647,
            -2,
            -1,
            0,
            1,
            2_147_483_646,
            2_147_483_647,
            2_147_483_648,
        ];
        for &(name, op, rhs) in &IMM_CASES {
            for &x in &imm_xs {
                let args = [Value::Int(x)];
                let ctx = format!("{label} {name}({x}) rhs={rhs}");
                let expected = Value::Int(expect_cmp(op, x.cmp(&rhs)));
                check_native_interp(m, &mut jit, name, &args, Some(expected), &ctx);
            }
        }

        let bin_vals = [
            0i64,
            1,
            -1,
            2,
            -2,
            i64::from(i32::MIN),
            i64::from(i32::MAX),
            i64::MIN,
            i64::MAX,
            1_234_567_890_123,
            -9_876_543_210_987,
        ];
        for &op in &INT_BIN_OPS {
            let name = format!("ibin_{}", op.name());
            for &a in &bin_vals {
                for &b in &bin_vals {
                    let args = [Value::Int(a), Value::Int(b)];
                    let expected = match op {
                        BinOp::Add => a.wrapping_add(b),
                        BinOp::Sub => a.wrapping_sub(b),
                        BinOp::Mul => a.wrapping_mul(b),
                        BinOp::BitAnd => a & b,
                        BinOp::BitOr => a | b,
                        BinOp::BitXor => a ^ b,
                        _ => unreachable!(),
                    };
                    let ctx = format!("{label} {name}({a}, {b})");
                    check_native_interp(
                        m,
                        &mut jit,
                        &name,
                        &args,
                        Some(Value::Int(expected)),
                        &ctx,
                    );
                }
            }
        }

        for name in ["int_imm_chain", "int_big_const_chain"] {
            for &x in &imm_xs {
                let args = [Value::Int(x)];
                let ctx = format!("{label} {name}({x})");
                check_native_interp(m, &mut jit, name, &args, None, &ctx);
            }
        }

        let phi_pairs = [
            (-5i64, -1i64),
            (0, 0),
            (1, 3),
            (3, 7),
            (9, 2),
            (-100, 100),
            (i64::from(i32::MAX), i64::from(i32::MIN)),
        ];
        for name in ["phi_then_merge", "phi_else_merge"] {
            for &(a, b) in &phi_pairs {
                let args = [Value::Int(a), Value::Int(b)];
                let base = if name == "phi_then_merge" {
                    a < b
                } else {
                    !(a < b)
                };
                let expected = if base {
                    a.wrapping_mul(100).wrapping_add(b)
                } else {
                    (a.wrapping_add(1))
                        .wrapping_mul(100)
                        .wrapping_add(b.wrapping_sub(2))
                };
                let ctx = format!("{label} {name}({a}, {b})");
                check_native_interp(m, &mut jit, name, &args, Some(Value::Int(expected)), &ctx);
            }
        }
    }
    let out = run_aot(m, &dir);
    assert_eq!(out, expected_entry.to_string(), "{label} AOT entry output");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn codegen_fused_cmp_immediates_phi_and_aot_match_parity() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_codegen_module();
    verify(&m).unwrap();
    run_codegen_suite(&m, "raw");

    let mut opt = m.clone();
    optimize(&mut opt).unwrap();
    verify(&opt).unwrap();
    run_codegen_suite(&opt, "opt");
}

#[test]
fn codegen_float_div_traps_and_aliasing_match_parity() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_div_module();
    verify(&m).unwrap();
    let mut opt = m.clone();
    optimize(&mut opt).unwrap();
    verify(&opt).unwrap();

    for (label, module) in [("raw", &m), ("opt", &opt)] {
        let dir = temp_dir(&format!("fdiv_{label}"));
        let mut jit = jit_engine(module, &dir);
        let f64_vals = [
            0.0f64,
            -0.0,
            0.5,
            -2.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &a in &[1.0f64, -3.5, 0.0, f64::NAN, f64::INFINITY] {
            for &b in &f64_vals {
                let args = [Value::Float64(a), Value::Float64(b)];
                let interp_res = {
                    let mut i = Interpreter::new(module);
                    i.call("fdiv64", &args)
                };
                if b == 0.0 {
                    let err = interp_res.expect_err("interpreter must reject zero divisor");
                    assert!(
                        err.message.contains("float division by zero"),
                        "{label} unexpected interpreter message: {err:?}"
                    );
                    let jerr = jit
                        .run_function("fdiv64", &args)
                        .expect_err("JIT must report zero-divisor trap");
                    assert!(
                        jerr.message.contains("float division by zero"),
                        "{label} unexpected JIT trap message: {jerr:?}"
                    );
                } else {
                    let want = interp_res.unwrap();
                    let got = run_native(&mut jit, "fdiv64", &args);
                    assert_same_value(&got, &want, &format!("{label} fdiv64({a:?},{b:?})"));
                }
            }
        }

        let f32_vals = [0.0f32, -0.0, 0.5, -2.5, f32::INFINITY, f32::NAN];
        for &a in &[1.0f32, -3.5, 0.0, f32::NAN, f32::NEG_INFINITY] {
            for &b in &f32_vals {
                let args = [Value::Float32(a), Value::Float32(b)];
                let interp_res = {
                    let mut i = Interpreter::new(module);
                    i.call("fdiv32", &args)
                };
                if b == 0.0 {
                    let err = interp_res.expect_err("interpreter must reject zero divisor");
                    assert!(
                        err.message.contains("float division by zero"),
                        "{label} unexpected interpreter message: {err:?}"
                    );
                    let jerr = jit
                        .run_function("fdiv32", &args)
                        .expect_err("JIT must report zero-divisor trap");
                    assert!(
                        jerr.message.contains("float division by zero"),
                        "{label} unexpected JIT trap message: {jerr:?}"
                    );
                } else {
                    let want = interp_res.unwrap();
                    let got = run_native(&mut jit, "fdiv32", &args);
                    assert_same_value(&got, &want, &format!("{label} fdiv32({a:?},{b:?})"));
                }
            }
        }

        for &(a, b, c) in &[
            (1.5f64, 0.5, 0.25),
            (-3.5, 2.0, 1.0),
            (7.0, -0.25, -1.5),
            (0.0, 0.5, 0.5),
        ] {
            let args = [Value::Float64(a), Value::Float64(b), Value::Float64(c)];
            let want = interp_call(module, "fdiv_mix", &args);
            let got = run_native(&mut jit, "fdiv_mix", &args);
            assert_same_value(&got, &want, &format!("{label} fdiv_mix({a},{b},{c})"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn build_float_ops_module() -> Module {
    let mut m = Module::new("float_ops_parity");
    let pairs: [(BinOp, BinOp); 6] = [
        (BinOp::Add, BinOp::Mul),
        (BinOp::Mul, BinOp::Add),
        (BinOp::Sub, BinOp::Div),
        (BinOp::Div, BinOp::Sub),
        (BinOp::Add, BinOp::Sub),
        (BinOp::Mul, BinOp::Div),
    ];
    for is64 in [true, false] {
        let ty = if is64 { Ty::Float64 } else { Ty::Float32 };
        let prefix = if is64 { "f64" } else { "f32" };
        for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div] {
            let mut f = Function::new(
                &format!("{prefix}_{}", op.name()),
                &[("a", ty.clone()), ("b", ty.clone())],
                ty.clone(),
            );
            let a = f.params[0];
            let b = f.params[1];
            let r = bin(&mut f, 0, op, a, b, ty.clone());
            f.set_term(0, Term::Return(Some(r)));
            m.add_function(f);
        }
        for (i, &(op1, op2)) in pairs.iter().enumerate() {
            let mut f = Function::new(
                &format!("{prefix}_chain{i}"),
                &[("a", ty.clone()), ("b", ty.clone())],
                ty.clone(),
            );
            let a = f.params[0];
            let b = f.params[1];
            let t = bin(&mut f, 0, op1, a, b, ty.clone());
            let r = bin(&mut f, 0, op2, t, b, ty.clone());
            f.set_term(0, Term::Return(Some(r)));
            m.add_function(f);
        }
    }
    let mut main = Function::new("main", &[], Ty::Int);
    let zero = int_const(&mut main, 0, 0);
    main.set_term(0, Term::Return(Some(zero)));
    m.add_function(main);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

fn float_test_values64() -> Vec<f64> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -2.5,
        1e300,
        -1e-300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0x7ff8_0000_0000_0002),
        f64::from_bits(0xfff8_0000_0000_0003),
        f64::from_bits(0x7ff0_0000_0000_0001),
    ]
}

fn float_test_values32() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -2.5,
        1e30,
        -1e-30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0x7fc0_0002),
        f32::from_bits(0xffc0_0003),
        f32::from_bits(0x7f80_0001),
    ]
}

#[test]
fn codegen_float_arithmetic_bit_parity() {
    if !asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld toolchain not available on this host");
        return;
    }
    let m = build_float_ops_module();
    verify(&m).unwrap();
    let mut opt = m.clone();
    optimize(&mut opt).unwrap();
    verify(&opt).unwrap();

    let v64 = float_test_values64();
    let v32 = float_test_values32();
    let bin_ops = [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div];
    for (label, module) in [("raw", &m), ("opt", &opt)] {
        let dir = temp_dir(&format!("fops_{label}"));
        let mut jit = jit_engine(module, &dir);
        for &op in &bin_ops {
            let name = format!("f64_{}", op.name());
            for &a in &v64 {
                for &b in &v64 {
                    let args = [Value::Float64(a), Value::Float64(b)];
                    let ctx = format!(
                        "{label} {name}({:#018x}, {:#018x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                    let interp_res = {
                        let mut i = Interpreter::new(module);
                        i.call(&name, &args)
                    };
                    if op == BinOp::Div && b == 0.0 {
                        assert!(
                            interp_res.is_err(),
                            "{ctx}: interpreter must reject zero divisor"
                        );
                        let err = jit.run_function(&name, &args).expect_err(&ctx);
                        assert!(
                            err.message.contains("float division by zero"),
                            "{ctx}: unexpected JIT trap {err:?}"
                        );
                    } else {
                        let want = interp_res.unwrap();
                        let got = run_native(&mut jit, &name, &args);
                        assert_same_value(&got, &want, &ctx);
                    }
                }
            }
            let name = format!("f32_{}", op.name());
            for &a in &v32 {
                for &b in &v32 {
                    let args = [Value::Float32(a), Value::Float32(b)];
                    let ctx = format!(
                        "{label} {name}({:#010x}, {:#010x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                    let interp_res = {
                        let mut i = Interpreter::new(module);
                        i.call(&name, &args)
                    };
                    if op == BinOp::Div && b == 0.0 {
                        assert!(
                            interp_res.is_err(),
                            "{ctx}: interpreter must reject zero divisor"
                        );
                        let err = jit.run_function(&name, &args).expect_err(&ctx);
                        assert!(
                            err.message.contains("float division by zero"),
                            "{ctx}: unexpected JIT trap {err:?}"
                        );
                    } else {
                        let want = interp_res.unwrap();
                        let got = run_native(&mut jit, &name, &args);
                        assert_same_value(&got, &want, &ctx);
                    }
                }
            }
        }
        let v64c = [
            0.0f64,
            -0.0,
            1.5,
            -2.25,
            f64::INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0002),
        ];
        let v32c = [
            0.0f32,
            -0.0,
            1.5,
            -2.25,
            f32::INFINITY,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0x7fc0_0002),
        ];
        for i in 0..6 {
            let name = format!("f64_chain{i}");
            for &a in &v64c {
                for &b in &v64c {
                    let args = [Value::Float64(a), Value::Float64(b)];
                    let ctx = format!(
                        "{label} {name}({:#018x}, {:#018x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                    let interp_res = {
                        let mut it = Interpreter::new(module);
                        it.call(&name, &args)
                    };
                    if let Ok(want) = interp_res {
                        let got = run_native(&mut jit, &name, &args);
                        assert_same_value(&got, &want, &ctx);
                    } else {
                        assert!(
                            jit.run_function(&name, &args).is_err(),
                            "{ctx}: interpreter trapped but JIT succeeded"
                        );
                    }
                }
            }
            let name = format!("f32_chain{i}");
            for &a in &v32c {
                for &b in &v32c {
                    let args = [Value::Float32(a), Value::Float32(b)];
                    let ctx = format!(
                        "{label} {name}({:#010x}, {:#010x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                    let interp_res = {
                        let mut it = Interpreter::new(module);
                        it.call(&name, &args)
                    };
                    if let Ok(want) = interp_res {
                        let got = run_native(&mut jit, &name, &args);
                        assert_same_value(&got, &want, &ctx);
                    } else {
                        assert!(
                            jit.run_function(&name, &args).is_err(),
                            "{ctx}: interpreter trapped but JIT succeeded"
                        );
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
