use nyx_tensor::{DType, Tensor};
use nyx_uir::interp::{Interpreter, Value};
use nyx_uir::ir::*;
use nyx_uir::opt::optimize;
use nyx_uir::{verify, ErrorKind};

fn finish(module: &mut Module) {
    module.refresh_metadata();
}

// ---------------------------------------------------------------------------
// Scalar CFG / loop / recursion
// ---------------------------------------------------------------------------

fn build_sum_loop() -> Module {
    let mut m = Module::new("sum_loop");
    let mut f = Function::new("main", &[("n", Ty::Int)], Ty::Int);
    let n = f.params[0];
    let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let c0 = f.emit(
        0,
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
    f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one), (loop_b, next_i)]);
    f.values[s_phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
    let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
    f.values[res as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
    f.set_term(exit_b, Term::Return(Some(res)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

fn build_fib() -> Module {
    let mut m = Module::new("fib_mod");
    let mut f = Function::new("fib", &[("n", Ty::Int)], Ty::Int);
    let n = f.params[0];
    let two = f.emit(0, Inst::Const(Const::Int(2)), Ty::Int);
    let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let base = f.emit(
        0,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: n,
            rhs: two,
        },
        Ty::Bool,
    );
    let rec = f.add_block("rec");
    let base_b = f.add_block("base");
    f.set_term(
        0,
        Term::CondBr {
            cond: base,
            then_block: base_b,
            else_block: rec,
        },
    );
    f.set_term(base_b, Term::Return(Some(n)));
    let n1 = f.emit(
        rec,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n,
            rhs: one,
        },
        Ty::Int,
    );
    let n2 = f.emit(
        rec,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n,
            rhs: two,
        },
        Ty::Int,
    );
    let f1 = f.emit(
        rec,
        Inst::Call {
            callee: "fib".into(),
            args: vec![n1],
        },
        Ty::Int,
    );
    let f2 = f.emit(
        rec,
        Inst::Call {
            callee: "fib".into(),
            args: vec![n2],
        },
        Ty::Int,
    );
    let sum = f.emit(
        rec,
        Inst::Bin {
            op: BinOp::Add,
            lhs: f1,
            rhs: f2,
        },
        Ty::Int,
    );
    f.set_term(rec, Term::Return(Some(sum)));
    m.add_function(f);
    m.entry = Some("fib".into());
    finish(&mut m);
    m
}

#[test]
fn loop_interpreter_and_optimizer_preserve_semantics() {
    let mut m = build_sum_loop();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    for n in [0i64, 1, 2, 10, 100] {
        let out = interp.run_entry(&[Value::Int(n)]).unwrap();
        assert!(
            matches!(out, Value::Int(v) if v == n * (n + 1) / 2),
            "n={n} got {out:?}"
        );
    }
    let report = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert_eq!(report.functions_processed, 1);
    assert!(report.optimizer_rounds >= 1);
    let mut interp = Interpreter::new(&m);
    for n in [0i64, 1, 5, 37] {
        let out = interp.run_entry(&[Value::Int(n)]).unwrap();
        assert!(matches!(out, Value::Int(v) if v == n * (n + 1) / 2));
    }
}

#[test]
fn recursive_fib_interpreter_and_optimizer() {
    let mut m = build_fib();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    for (n, want) in [(0i64, 0i64), (1, 1), (2, 1), (10, 55), (15, 610)] {
        let out = interp.run_entry(&[Value::Int(n)]).unwrap();
        assert!(
            matches!(out, Value::Int(v) if v == want),
            "fib({n}) = {out:?}"
        );
    }
    optimize(&mut m).unwrap();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    assert!(matches!(
        interp.run_entry(&[Value::Int(12)]).unwrap(),
        Value::Int(144)
    ));
}

#[test]
fn scalar_opt_folds_cse_and_dce() {
    let mut m = Module::new("scalar_opt");
    let mut f = Function::new("main", &[("x", Ty::Int)], Ty::Int);
    let x = f.params[0];
    let c2 = f.emit(0, Inst::Const(Const::Int(2)), Ty::Int);
    let c3 = f.emit(0, Inst::Const(Const::Int(3)), Ty::Int);
    let a = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: c2,
            rhs: c3,
        },
        Ty::Int,
    );
    let c4 = f.emit(0, Inst::Const(Const::Int(4)), Ty::Int);
    let b = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Mul,
            lhs: a,
            rhs: c4,
        },
        Ty::Int,
    );
    let u1 = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: x,
            rhs: b,
        },
        Ty::Int,
    );
    let u2 = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: x,
            rhs: b,
        },
        Ty::Int,
    );
    let dead = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: c4,
            rhs: c4,
        },
        Ty::Int,
    );
    let sum = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: u1,
            rhs: u2,
        },
        Ty::Int,
    );
    let z = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    let res = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: sum,
            rhs: z,
        },
        Ty::Int,
    );
    // strength reduction: x * 8 -> x << 3
    let c8 = f.emit(0, Inst::Const(Const::Int(8)), Ty::Int);
    let sh = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Mul,
            lhs: x,
            rhs: c8,
        },
        Ty::Int,
    );
    let _ = dead;
    let out = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: res,
            rhs: sh,
        },
        Ty::Int,
    );
    f.set_term(0, Term::Return(Some(out)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let before = Interpreter::new(&m).run_entry(&[Value::Int(5)]).unwrap();
    let report = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    let after = Interpreter::new(&m).run_entry(&[Value::Int(5)]).unwrap();
    assert_eq!(before.display_str(), after.display_str());
    assert!(report.constant_folds >= 3, "{report:?}");
    assert!(report.strength_reductions >= 1, "{report:?}");
    assert!(report.cse_eliminated >= 1, "{report:?}");
    assert!(report.dead_code_eliminated >= 1, "{report:?}");
    assert!(report.algebraic_simplifications >= 1, "{report:?}");
    let f = &m.funcs[0];
    assert!(f
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::Bin { op: BinOp::Shl, .. })));
}

#[test]
fn branch_simplification_prunes_unreachable_and_phi_edges() {
    let mut m = Module::new("branch_opt");
    let mut f = Function::new("main", &[("flag", Ty::Bool)], Ty::Int);
    let flag = f.params[0];
    let t = f.emit(0, Inst::Const(Const::Bool(true)), Ty::Bool);
    let _e = f.emit(0, Inst::Const(Const::Int(2)), Ty::Int);
    // entry uses constant true so the flag parameter path is dead.
    let _ = flag;
    let yes = f.add_block("yes");
    let no = f.add_block("no");
    let merge = f.add_block("merge");
    f.set_term(
        0,
        Term::CondBr {
            cond: t,
            then_block: yes,
            else_block: no,
        },
    );
    let c1 = f.emit(yes, Inst::Const(Const::Int(11)), Ty::Int);
    f.set_term(yes, Term::Br(merge));
    let c2 = f.emit(no, Inst::Const(Const::Int(22)), Ty::Int);
    f.set_term(no, Term::Br(merge));
    let phi = f.emit(merge, Inst::Const(Const::Int(0)), Ty::Int);
    f.values[phi as usize].inst = Inst::Phi(vec![(yes, c1), (no, c2)]);
    f.set_term(merge, Term::Return(Some(phi)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let before = Interpreter::new(&m)
        .run_entry(&[Value::Bool(false)])
        .unwrap();
    assert_eq!(before.display_str(), "11");
    let report = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert!(report.branches_simplified >= 1, "{report:?}");
    assert!(report.unreachable_blocks_removed >= 1, "{report:?}");
    // entry -> yes -> merge; the `no` block is gone.
    assert_eq!(m.funcs[0].blocks.len(), 3);
    let after = Interpreter::new(&m)
        .run_entry(&[Value::Bool(false)])
        .unwrap();
    assert_eq!(after.display_str(), "11");
}

// ---------------------------------------------------------------------------
// Verifier negative tests
// ---------------------------------------------------------------------------

#[test]
fn verifier_rejects_invalid_ir() {
    // stale effects metadata
    let mut m = build_sum_loop();
    m.funcs[0].effects.io = true;
    let e = verify(&m).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Verify);
    assert!(e.message.contains("stale effect"), "{}", e.message);

    // missing return / incompatible return type
    let mut m = Module::new("bad_ret");
    let mut f = Function::new("main", &[], Ty::Int);
    let b = f.emit(0, Inst::Const(Const::Bool(true)), Ty::Bool);
    f.set_term(0, Term::Return(Some(b)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("Return value"), "{}", e.message);

    // non-dominating use (use in entry of a value defined in another block)
    let mut m = Module::new("no_dom");
    let mut f = Function::new("main", &[], Ty::Int);
    let other = f.add_block("other");
    let k = f.emit(other, Inst::Const(Const::Int(1)), Ty::Int);
    let c = f.emit(0, Inst::Const(Const::Bool(true)), Ty::Bool);
    let dead = f.add_block("dead");
    f.set_term(
        0,
        Term::CondBr {
            cond: c,
            then_block: other,
            else_block: dead,
        },
    );
    f.set_term(other, Term::Br(dead));
    f.set_term(dead, Term::Return(Some(k)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(
        e.message.contains("dominate") || e.message.contains("must not have predecessors"),
        "{}",
        e.message
    );

    // missing phi predecessor entry
    let mut m = Module::new("bad_phi");
    let mut f = Function::new("main", &[], Ty::Int);
    let c = f.emit(0, Inst::Const(Const::Bool(true)), Ty::Bool);
    let a = f.add_block("a");
    let b = f.add_block("b");
    let merge = f.add_block("m");
    f.set_term(
        0,
        Term::CondBr {
            cond: c,
            then_block: a,
            else_block: b,
        },
    );
    f.set_term(a, Term::Br(merge));
    f.set_term(b, Term::Br(merge));
    let one = f.emit(a, Inst::Const(Const::Int(1)), Ty::Int);
    let phi = f.emit(merge, Inst::Phi(vec![(a, one)]), Ty::Int);
    f.set_term(merge, Term::Return(Some(phi)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("missing incoming"), "{}", e.message);

    // type mismatch in binary op (int + bool)
    let mut m = Module::new("bad_types");
    let mut f = Function::new("main", &[], Ty::Int);
    let i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let b = f.emit(0, Inst::Const(Const::Bool(true)), Ty::Bool);
    let add = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: i,
            rhs: b,
        },
        Ty::Int,
    );
    f.set_term(0, Term::Return(Some(add)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("operand types differ"), "{}", e.message);

    // wrong declared result type (declared Float64 but Add int yields Int)
    let mut m = Module::new("bad_decl");
    let mut f = Function::new("main", &[], Ty::Float64);
    let i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let add = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: i,
            rhs: i,
        },
        Ty::Float64,
    );
    f.set_term(0, Term::Return(Some(add)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("declared type"), "{}", e.message);

    // unreachable block
    let mut m = Module::new("unreach");
    let mut f = Function::new("main", &[], Ty::Int);
    let z = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    f.set_term(0, Term::Return(Some(z)));
    let orphan = f.add_block("orphan");
    let v = f.emit(orphan, Inst::Const(Const::Int(1)), Ty::Int);
    f.set_term(orphan, Term::Return(Some(v)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("unreachable"), "{}", e.message);

    // branch to missing block
    let mut m = Module::new("bad_br");
    let mut f = Function::new("main", &[], Ty::Int);
    f.set_term(0, Term::Br(7));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("missing bb"), "{}", e.message);
}

#[test]
fn verifier_enforces_device_ownership_and_free_rules() {
    let cpu_t = TensorTy::param(DType::F64, vec![2], UDevice::Cpu);
    // mixed devices require explicit DeviceTransfer
    let mut m = Module::new("dev_mismatch");
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(cpu_t.clone())),
            ("b", Ty::Tensor(cpu_t.clone())),
        ],
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let a = f.params[0];
    let b = f.params[1];
    let moved = f.emit(
        0,
        Inst::DeviceTransfer {
            value: b,
            to: UDevice::Cuda(0),
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cuda(0))),
    );
    let sum = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: a,
            rhs: moved,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    f.set_term(0, Term::Return(Some(sum)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("different devices"), "{}", e.message);

    // Free of a borrowed parameter is rejected
    let mut m = Module::new("free_borrowed");
    let mut f = Function::new("main", &[("a", Ty::Tensor(cpu_t.clone()))], Ty::None);
    let a = f.params[0];
    let fr = f.emit(0, Inst::Free(a), Ty::None);
    let _ = fr;
    f.set_term(0, Term::Return(None));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("owned tensor"), "{}", e.message);

    // use-after-free of an owned tensor
    let mut m = Module::new("uaf");
    let mut f = Function::new(
        "main",
        &[("a", Ty::Tensor(cpu_t.clone()))],
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let a = f.params[0];
    let t = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: a,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let _fr = f.emit(0, Inst::Free(t), Ty::None);
    let t2 = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: t,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    f.set_term(0, Term::Return(Some(t2)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let e = verify(&m).unwrap_err();
    assert!(e.message.contains("use-after-free"), "{}", e.message);
}

// ---------------------------------------------------------------------------
// BigInt, containers, closures, strings
// ---------------------------------------------------------------------------

#[test]
fn bigint_container_and_closure_support() {
    let mut m = Module::new("lang");
    // bigint mul
    let mut big = Function::new(
        "big_mul",
        &[("a", Ty::BigInt), ("b", Ty::BigInt)],
        Ty::BigInt,
    );
    let a = big.params[0];
    let b = big.params[1];
    let p = big.emit(
        0,
        Inst::Bin {
            op: BinOp::Mul,
            lhs: a,
            rhs: b,
        },
        Ty::BigInt,
    );
    big.set_term(0, Term::Return(Some(p)));
    m.add_function(big);

    // helper for closure
    let mut helper = Function::new("inc", &[("x", Ty::Int)], Ty::Int);
    let x = helper.params[0];
    let one = helper.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let y = helper.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: x,
            rhs: one,
        },
        Ty::Int,
    );
    helper.set_term(0, Term::Return(Some(y)));
    m.add_function(helper);

    // containers + closure in main
    let mut f = Function::new("main", &[], Ty::Int);
    let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let two = f.emit(0, Inst::Const(Const::Int(2)), Ty::Int);
    let three = f.emit(0, Inst::Const(Const::Int(3)), Ty::Int);
    let list = f.emit(
        0,
        Inst::MakeList(vec![one, two, three]),
        Ty::List(Box::new(Ty::Int)),
    );
    let idx0 = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    let idx2 = f.emit(0, Inst::Const(Const::Int(2)), Ty::Int);
    let v0 = f.emit(
        0,
        Inst::GetItem {
            obj: list,
            key: idx0,
        },
        Ty::Int,
    );
    let v2 = f.emit(
        0,
        Inst::GetItem {
            obj: list,
            key: idx2,
        },
        Ty::Int,
    );
    let _set = f.emit(
        0,
        Inst::SetItem {
            obj: list,
            key: idx0,
            value: two,
        },
        Ty::None,
    );
    let v0b = f.emit(
        0,
        Inst::GetItem {
            obj: list,
            key: idx0,
        },
        Ty::Int,
    );
    let d = f.emit(
        0,
        Inst::MakeDict(vec![(one, two), (three, one)]),
        Ty::Dict(Box::new(Ty::Int), Box::new(Ty::Int)),
    );
    let dv = f.emit(0, Inst::GetItem { obj: d, key: three }, Ty::Int);
    let set = f.emit(
        0,
        Inst::MakeSet(vec![one, two, one]),
        Ty::Set(Box::new(Ty::Int)),
    );
    let setlen = f.emit(
        0,
        Inst::Builtin {
            op: Builtin::Len,
            args: vec![set],
        },
        Ty::Int,
    );
    let closure = f.emit(
        0,
        Inst::MakeClosure {
            func: "inc".into(),
            captures: vec![],
        },
        Ty::Closure(FuncSig {
            params: vec![Ty::Int],
            ret: Box::new(Ty::Int),
        }),
    );
    let inc = f.emit(
        0,
        Inst::CallValue {
            callee: closure,
            args: vec![two],
        },
        Ty::Int,
    );
    let s1 = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: v0b,
            rhs: v2,
        },
        Ty::Int,
    );
    let s2 = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s1,
            rhs: dv,
        },
        Ty::Int,
    );
    let s3 = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s2,
            rhs: setlen,
        },
        Ty::Int,
    );
    let s4 = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s3,
            rhs: inc,
        },
        Ty::Int,
    );
    let _ = v0;
    f.set_term(0, Term::Return(Some(s4)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let report = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    let _ = report;
    let mut interp = Interpreter::new(&m);
    // (2 + 3) + 1 + 2 (set len) + 3 (inc(2)) = 11
    let out = interp.run_entry(&[]).unwrap();
    assert_eq!(out.display_str(), "11", "out={out:?}");

    let big_out = interp
        .call(
            "big_mul",
            &[
                Value::BigInt("12345678901234567890".parse().unwrap()),
                Value::BigInt("98765432109876543210".parse().unwrap()),
            ],
        )
        .unwrap();
    assert_eq!(
        big_out.display_str(),
        "1219326311370217952237463801111263526900"
    );
}

// ---------------------------------------------------------------------------
// Tensor domain
// ---------------------------------------------------------------------------

fn const_f64(shape: &[usize], vals: &[f64]) -> Tensor {
    Tensor::from_slice_with_dtype(shape, vals, DType::F64).unwrap()
}

#[test]
fn tensor_fusion_matches_reference_and_folds_constants() {
    let mut m = Module::new("tensor_pipe");
    let ta = TensorTy::param(DType::F64, vec![2, 2], UDevice::Cpu);
    let tb = TensorTy::param(DType::F64, vec![2, 2], UDevice::Cpu);
    let out_ty = Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu));
    let mut f = Function::new(
        "main",
        &[("a", Ty::Tensor(ta)), ("b", Ty::Tensor(tb))],
        out_ty.clone(),
    );
    let a = f.params[0];
    let b = f.params[1];
    let mul = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Mul,
            lhs: a,
            rhs: b,
        },
        out_ty.clone(),
    );
    let add = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Add,
            value: mul,
            scalar: 1.0,
        },
        out_ty.clone(),
    );
    let clamp = f.emit(
        0,
        Inst::Clamp {
            value: add,
            min: 0.25,
            max: 8.0,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(clamp)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    // rebuild with a second function referring only to its own subgraph
    let mut m2 = Module::new("const_fold");
    let mut g = Function::new("main", &[], Ty::Float64);
    let a = g.emit(
        0,
        Inst::TensorConst(const_f64(&[2], &[1.0, 2.0])),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let b = g.emit(
        0,
        Inst::TensorConst(const_f64(&[2], &[10.0, 20.0])),
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let s = g.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: a,
            rhs: b,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2], UDevice::Cpu)),
    );
    let r = g.emit(
        0,
        Inst::Reduce {
            op: ReduceOp::Sum,
            value: s,
            axis: None,
            keepdim: false,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![], UDevice::Cpu)),
    );
    let sc = g.emit(0, Inst::TensorToScalar { value: r }, Ty::Float64);
    g.set_term(0, Term::Return(Some(sc)));
    m2.add_function(g);
    m2.entry = Some("main".into());
    finish(&mut m2);

    verify(&m2).unwrap();
    let before = Interpreter::new(&m2).run_entry(&[]).unwrap();
    assert_eq!(before.display_str(), "33");
    let rep = optimize(&mut m2).unwrap();
    verify(&m2).unwrap();
    assert!(rep.tensor_constant_folds >= 2, "{rep:?}");
    let after = Interpreter::new(&m2).run_entry(&[]).unwrap();
    assert_eq!(after.display_str(), "33");

    // tensor pipeline with fusion (no const folding because params are inputs)
    verify(&m).unwrap();
    let av = const_f64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let bv = const_f64(&[2, 2], &[5.0, 0.5, 2.0, 1.0]);
    let expected = {
        let mul = nyx_tensor::mul(&av, &bv).unwrap();
        let add = nyx_tensor::add_scalar(&mul, 1.0).unwrap();
        nyx_tensor::clamp(&add, 0.25, 8.0).unwrap()
    };
    let out_before = Interpreter::new(&m)
        .run_entry(&[Value::Tensor(av.clone()), Value::Tensor(bv.clone())])
        .unwrap();
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert!(rep.fused_regions_created >= 1, "{rep:?}");
    assert!(rep.elementwise_ops_fused >= 2, "{rep:?}");
    let out_after = Interpreter::new(&m)
        .run_entry(&[Value::Tensor(av), Value::Tensor(bv)])
        .unwrap();
    let (Value::Tensor(tb), Value::Tensor(ta)) = (out_before, out_after) else {
        panic!("expected tensors");
    };
    assert_eq!(
        tb.to_vec_f64()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        expected
            .to_vec_f64()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        tb.to_vec_f64()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        ta.to_vec_f64()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn fused_evaluator_handles_borrowed_scalar_broadcast_and_f32_leaves() {
    use nyx_uir::eval::eval_fused;
    let x = Tensor::from_slice_f64(&[2, 3], &[-1.5, -0.25, 0.0, 0.5, 1.25, 2.0]).unwrap();
    let s = Tensor::from_slice_f64(&[1], &[0.375]).unwrap();
    let f32_leaf =
        Tensor::from_slice_with_dtype(&[2, 3], &[0.5, -1.0, 0.25, 0.75, 1.0, -0.5], DType::F32)
            .unwrap();
    // (tanh(x) * s + 0.5) + f32_leaf, clamped to [-1, 1.5].
    let expr = ElemExpr::Clamp(
        Box::new(ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(ElemExpr::Bin(
                TensorBinOp::Add,
                Box::new(ElemExpr::Bin(
                    TensorBinOp::Mul,
                    Box::new(ElemExpr::Unary(
                        TensorUnaryOp::Tanh,
                        Box::new(ElemExpr::Input(0)),
                    )),
                    Box::new(ElemExpr::Input(1)),
                )),
                Box::new(ElemExpr::Const(0.5)),
            )),
            Box::new(ElemExpr::Input(2)),
        )),
        -1.0,
        1.5,
    );
    let out = eval_fused(
        &expr,
        &[x.clone(), s.clone(), f32_leaf.clone()],
        &[2, 3],
        DType::F64,
    )
    .unwrap();
    let got = out.as_f64_slice().expect("contiguous F64 output");
    let f32_vals: Vec<f64> = f32_leaf.to_vec_f64();
    for i in 0..6 {
        let expected = ((x.to_vec_f64()[i].tanh() * 0.375 + 0.5) + f32_vals[i])
            .max(-1.0)
            .min(1.5);
        // All arithmetic and the f32 widening are exact IEEE operations; the
        // only approximation is the fused evaluator's vectorized f64 tanh,
        // which this crate documents as accurate to a few ulp (the AVX1 and
        // scalar `nyx_tensor::vecmath` paths have their own ULP tests).
        let tol = 4.0 * f64::EPSILON * expected.abs().max(1.0);
        assert!(
            (got[i] - expected).abs() <= tol,
            "element {i}: got {got:?} expected {expected:?}"
        );
    }
}

#[test]
fn fused_evaluator_broadcast_batches_cover_every_op() {
    use nyx_uir::eval::eval_fused;
    use nyx_uir::types::{apply_elem_bin, apply_elem_scalar, apply_elem_unary};
    // a: [2,1,2] and b: [1,3,1] broadcast to [2,3,2].
    let a = Tensor::from_slice_f64(&[2, 1, 2], &[0.25, 4.0, 1.5, 2.25]).unwrap();
    let b = Tensor::from_slice_f64(&[1, 3, 1], &[0.5, 2.0, 1.5]).unwrap();
    let av = [0.25f64, 4.0, 1.5, 2.25];
    let bv = [0.5f64, 2.0, 1.5];
    let out_shape = [2usize, 3, 2];
    let n = 12usize;
    let mut expanded_a = Vec::with_capacity(n);
    let mut expanded_b = Vec::with_capacity(n);
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..2 {
                expanded_a.push(av[i * 2 + k]);
                expanded_b.push(bv[j]);
            }
        }
    }
    let close = |got: f64, want: f64, what: &str| {
        let tol = 1.0e-12 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol || (got.is_nan() && want.is_nan()),
            "{what}: got {got:?} want {want:?}"
        );
    };
    for out_dtype in [DType::F64, DType::F32] {
        for &op in &[
            TensorUnaryOp::Neg,
            TensorUnaryOp::Abs,
            TensorUnaryOp::Sqrt,
            TensorUnaryOp::Exp,
            TensorUnaryOp::Log,
            TensorUnaryOp::Tanh,
            TensorUnaryOp::Sigmoid,
            TensorUnaryOp::Relu,
            TensorUnaryOp::Gelu,
            TensorUnaryOp::Silu,
        ] {
            let expr = ElemExpr::Unary(op, Box::new(ElemExpr::Input(0)));
            let out = eval_fused(&expr, &[a.clone()], &out_shape, out_dtype).unwrap();
            assert_eq!(out.shape(), &out_shape);
            assert_eq!(out.dtype(), out_dtype);
            let got = out.to_vec_f64();
            for i in 0..n {
                let want = apply_elem_unary(op, expanded_a[i]);
                let want = if out_dtype == DType::F32 {
                    want as f32 as f64
                } else {
                    want
                };
                close(got[i], want, &format!("unary {op:?} {out_dtype:?}"));
            }
        }
        for &op in &[
            TensorBinOp::Add,
            TensorBinOp::Sub,
            TensorBinOp::Mul,
            TensorBinOp::Div,
            TensorBinOp::Pow,
            TensorBinOp::Max,
            TensorBinOp::Min,
        ] {
            let expr = ElemExpr::Bin(
                op,
                Box::new(ElemExpr::Input(0)),
                Box::new(ElemExpr::Input(1)),
            );
            let out = eval_fused(&expr, &[a.clone(), b.clone()], &out_shape, out_dtype).unwrap();
            assert_eq!(out.shape(), &out_shape);
            let got = out.to_vec_f64();
            for i in 0..n {
                let want = apply_elem_bin(op, expanded_a[i], expanded_b[i]);
                let want = if out_dtype == DType::F32 {
                    want as f32 as f64
                } else {
                    want
                };
                close(got[i], want, &format!("binary {op:?} {out_dtype:?}"));
            }
        }
        for &op in &[
            TensorScalarOp::Add,
            TensorScalarOp::Sub,
            TensorScalarOp::Mul,
            TensorScalarOp::Div,
            TensorScalarOp::Pow,
        ] {
            let expr = ElemExpr::Scalar(op, 1.5, Box::new(ElemExpr::Input(0)));
            let out = eval_fused(&expr, &[b.clone()], &out_shape, out_dtype).unwrap();
            assert_eq!(out.shape(), &out_shape);
            let got = out.to_vec_f64();
            for i in 0..n {
                let want = apply_elem_scalar(&op, expanded_b[i], 1.5);
                let want = if out_dtype == DType::F32 {
                    want as f32 as f64
                } else {
                    want
                };
                close(got[i], want, &format!("scalar {op:?} {out_dtype:?}"));
            }
        }
    }
    // Clamp with broadcasting, plus constants.
    let expr = ElemExpr::Clamp(
        Box::new(ElemExpr::Bin(
            TensorBinOp::Mul,
            Box::new(ElemExpr::Input(0)),
            Box::new(ElemExpr::Input(1)),
        )),
        0.5,
        4.0,
    );
    let out = eval_fused(&expr, &[a.clone(), b.clone()], &out_shape, DType::F64).unwrap();
    let got = out.to_vec_f64();
    for i in 0..n {
        let want = (expanded_a[i] * expanded_b[i]).max(0.5).min(4.0);
        assert_eq!(got[i], want, "clamp element {i}");
    }
}

#[test]
fn fused_evaluator_rejects_incompatible_broadcasts() {
    use nyx_uir::eval::eval_fused;
    let x = Tensor::from_slice_f64(&[2, 4], &[0.0; 8]).unwrap();
    let expr = ElemExpr::Unary(TensorUnaryOp::Neg, Box::new(ElemExpr::Input(0)));
    let err = eval_fused(&expr, &[x.clone()], &[2, 3], DType::F64).unwrap_err();
    assert!(
        err.to_string().contains("cannot broadcast"),
        "unexpected error: {err}"
    );
    // More input dimensions than the output shape is also rejected.
    let y = Tensor::from_slice_f64(&[2, 2, 2], &[0.0; 8]).unwrap();
    let err = eval_fused(&expr, &[y], &[2, 2], DType::F64).unwrap_err();
    assert!(
        err.to_string().contains("cannot broadcast"),
        "unexpected error: {err}"
    );
}

#[test]
fn fused_evaluator_handles_noncontiguous_and_offset_inputs() {
    use nyx_uir::eval::eval_fused;
    let base = Tensor::from_slice_f64(&[4, 3], &[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.])
        .unwrap();
    // Transposed view [3,4] with swapped strides.
    let t = base.transpose(0, 1).unwrap();
    assert_eq!(t.shape(), &[3, 4]);
    let expr = ElemExpr::Scalar(TensorScalarOp::Add, 100.0, Box::new(ElemExpr::Input(0)));
    let out = eval_fused(&expr, &[t.clone()], &[3, 4], DType::F64).unwrap();
    let expect: Vec<f64> = t.to_vec_f64().iter().map(|v| v + 100.0).collect();
    assert_eq!(out.to_vec_f64(), expect);
    // Sliced view with nonzero offset [2,2].
    let s = base.slice(&[(1, 3), (1, 3)]).unwrap();
    assert_eq!(s.shape(), &[2, 2]);
    let expr = ElemExpr::Unary(TensorUnaryOp::Sqrt, Box::new(ElemExpr::Input(0)));
    let out = eval_fused(&expr, &[s.clone()], &[2, 2], DType::F64).unwrap();
    let expect: Vec<f64> = s.to_vec_f64().iter().map(|v| v.sqrt()).collect();
    assert_eq!(out.to_vec_f64(), expect);
    // Non-contiguous F32 view with an F32 output.
    let f32_base = Tensor::from_slice_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let ft = f32_base.transpose(0, 1).unwrap();
    let expr = ElemExpr::Unary(TensorUnaryOp::Abs, Box::new(ElemExpr::Input(0)));
    let out = eval_fused(&expr, &[ft.clone()], &[3, 2], DType::F32).unwrap();
    assert_eq!(out.to_vec_f32(), ft.to_vec_f32());
}

#[test]
fn fused_evaluator_edge_values_and_deep_tree_fallback() {
    use nyx_uir::eval::eval_fused;
    // Empty output shape.
    let empty = Tensor::zeros(&[0, 3], DType::F64);
    let expr = ElemExpr::Unary(TensorUnaryOp::Exp, Box::new(ElemExpr::Input(0)));
    let out = eval_fused(&expr, &[empty], &[0, 3], DType::F64).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);

    // NaN/Inf propagation through the vector path.
    let special = Tensor::from_slice_f64(
        &[8],
        &[
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0e-300,
        ],
    )
    .unwrap();
    let out = eval_fused(
        &ElemExpr::Scalar(TensorScalarOp::Mul, 2.0, Box::new(ElemExpr::Input(0))),
        &[special.clone()],
        &[8],
        DType::F64,
    )
    .unwrap();
    let got = out.to_vec_f64();
    assert!(got[0].is_nan());
    assert_eq!(got[1], f64::INFINITY);
    assert_eq!(got[2], f64::NEG_INFINITY);
    assert_eq!(got[4].to_bits(), (-0.0f64).to_bits());
    assert_eq!(got[5], 2.0);

    // A chain deeper than FUSED_STACK_MAX (64) exercises the recursive tree
    // fallback, with a broadcast input so the strided tree path is covered.
    let row = Tensor::from_slice_f64(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let mut expr = ElemExpr::Input(0);
    for _ in 0..70 {
        expr = ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(expr),
            Box::new(ElemExpr::Input(1)),
        );
    }
    let out = eval_fused(&expr, &[row.clone(), row], &[2, 4], DType::F64).unwrap();
    let got = out.to_vec_f64();
    for r in 0..2 {
        for c in 0..4 {
            assert_eq!(got[r * 4 + c], 71.0 * (c as f64 + 1.0));
        }
    }
}

#[test]
fn fusion_cost_model_skips_multi_dim_broadcast_but_keeps_scalar_broadcast() {
    let elem_ty =
        |shape: &[usize]| Ty::Tensor(TensorTy::owned(DType::F64, shape.to_vec(), UDevice::Cpu));
    // x:[2,3] * 2.0 + row:[3] -> broadcast leaf blocks fusion.
    let mut m = Module::new("broadcast_nofuse");
    let mut f = Function::new(
        "main",
        &[("x", elem_ty(&[2, 3])), ("row", elem_ty(&[3]))],
        elem_ty(&[2, 3]),
    );
    let (x, row) = (f.params[0], f.params[1]);
    let scaled = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: x,
            scalar: 2.0,
        },
        elem_ty(&[2, 3]),
    );
    let added = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: scaled,
            rhs: row,
        },
        elem_ty(&[2, 3]),
    );
    f.set_term(0, Term::Return(Some(added)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert_eq!(rep.fused_regions_created, 0, "{rep:?}");
    let xt = Tensor::from_slice_f64(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let rt = Tensor::from_slice_f64(&[3], &[10.0, 20.0, 30.0]).unwrap();
    let Value::Tensor(out) = Interpreter::new(&m)
        .run_entry(&[Value::Tensor(xt), Value::Tensor(rt)])
        .unwrap()
    else {
        panic!("expected tensor");
    };
    assert_eq!(out.to_vec_f64(), vec![12.0, 24.0, 36.0, 18.0, 30.0, 42.0]);

    // x:[2,3] * 2.0 + s:[1] -> scalar broadcast still fuses.
    let mut m2 = Module::new("scalar_fuse");
    let mut f2 = Function::new(
        "main",
        &[("x", elem_ty(&[2, 3])), ("s", elem_ty(&[1]))],
        elem_ty(&[2, 3]),
    );
    let (x, s) = (f2.params[0], f2.params[1]);
    let scaled = f2.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: x,
            scalar: 2.0,
        },
        elem_ty(&[2, 3]),
    );
    let added = f2.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: scaled,
            rhs: s,
        },
        elem_ty(&[2, 3]),
    );
    f2.set_term(0, Term::Return(Some(added)));
    m2.add_function(f2);
    m2.entry = Some("main".into());
    finish(&mut m2);
    verify(&m2).unwrap();
    let rep2 = optimize(&mut m2).unwrap();
    verify(&m2).unwrap();
    assert_eq!(rep2.fused_regions_created, 1, "{rep2:?}");
    let xt = Tensor::from_slice_f64(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let st = Tensor::from_slice_f64(&[1], &[0.5]).unwrap();
    let Value::Tensor(out) = Interpreter::new(&m2)
        .run_entry(&[Value::Tensor(xt), Value::Tensor(st)])
        .unwrap()
    else {
        panic!("expected tensor");
    };
    assert_eq!(out.to_vec_f64(), vec![2.5, 4.5, 6.5, 8.5, 10.5, 12.5]);
}

#[test]
fn f32_elementwise_fuses_and_matches_unfused_rounding() {
    // Chain covering unary, binary, scalar, clamp, direct and scalar-broadcast
    // leaves.  Every scalar payload (0.1, 0.2) is deliberately not exact in
    // f32, so the fused and unfused paths must both cast at the same points.
    let build = || {
        let mut m = Module::new("f32_fuse");
        let t = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
        let s = TensorTy::param(DType::F32, vec![1], UDevice::Cpu);
        let out_ty = Ty::Tensor(TensorTy::owned(DType::F32, vec![2, 3], UDevice::Cpu));
        let mut f = Function::new(
            "main",
            &[
                ("a", Ty::Tensor(t.clone())),
                ("b", Ty::Tensor(t)),
                ("s", Ty::Tensor(s)),
            ],
            out_ty.clone(),
        );
        let (a, b, s) = (f.params[0], f.params[1], f.params[2]);
        let t1 = f.emit(
            0,
            Inst::TensorUnary {
                op: TensorUnaryOp::Tanh,
                value: a,
            },
            out_ty.clone(),
        );
        let t2 = f.emit(
            0,
            Inst::TensorScalar {
                op: TensorScalarOp::Mul,
                value: t1,
                scalar: 0.1,
            },
            out_ty.clone(),
        );
        let t3 = f.emit(
            0,
            Inst::TensorBin {
                op: TensorBinOp::Add,
                lhs: t2,
                rhs: b,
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
                op: TensorScalarOp::Add,
                value: t4,
                scalar: 0.2,
            },
            out_ty.clone(),
        );
        let t6 = f.emit(
            0,
            Inst::TensorBin {
                op: TensorBinOp::Add,
                lhs: t5,
                rhs: s,
            },
            out_ty.clone(),
        );
        let t7 = f.emit(
            0,
            Inst::Clamp {
                value: t6,
                min: -0.9,
                max: 0.9,
            },
            out_ty.clone(),
        );
        f.set_term(0, Term::Return(Some(t7)));
        m.add_function(f);
        m.entry = Some("main".into());
        finish(&mut m);
        verify(&m).unwrap();
        m
    };
    let unfused = build();
    let mut fused = build();
    let rep = optimize(&mut fused).unwrap();
    verify(&mut fused).unwrap();
    assert_eq!(rep.fused_regions_created, 1, "{rep:?}");
    assert_eq!(rep.elementwise_ops_fused, 6, "{rep:?}");
    // The fused value replaced the final instruction in place.
    assert!(
        fused.funcs[0]
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|v| matches!(
                fused.funcs[0].values[*v as usize].inst,
                Inst::FusedElementwise { .. }
            )),
        "expected an Inst::FusedElementwise value"
    );

    let a = Tensor::from_slice_f32(&[2, 3], &[-2.0, -0.25, 0.0, 0.5, 1.25, 4.0]).unwrap();
    let b =
        Tensor::from_slice_f32(&[2, 3], &[f32::NAN, f32::INFINITY, -1.0, 0.75, -0.0, 2.0]).unwrap();
    let s = Tensor::from_slice_f32(&[1], &[-0.3]).unwrap();
    let run = |m: &Module| -> Vec<f32> {
        let Value::Tensor(out) = Interpreter::new(m)
            .run_entry(&[
                Value::Tensor(a.clone()),
                Value::Tensor(b.clone()),
                Value::Tensor(s.clone()),
            ])
            .unwrap()
        else {
            panic!("expected tensor");
        };
        out.to_vec_f32()
    };
    let want = run(&unfused);
    let got = run(&fused);
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "fused F32 element {i}: {g:?} vs {w:?}"
        );
    }
}

#[test]
fn f32_fusion_requires_dtype_homogeneous_leaves() {
    // F64 root chain whose sibling operand is an F32 tensor: the expression
    // promotes to F64, and the F32 leaf must prevent fusion rather than being
    // silently widened inside an F64-only fused region.
    let mut m = Module::new("f32_f64_nofuse");
    let x64_ty = TensorTy::param(DType::F64, vec![4], UDevice::Cpu);
    let y32_ty = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let out_ty = Ty::Tensor(TensorTy::owned(DType::F64, vec![4], UDevice::Cpu));
    let mut f = Function::new(
        "main",
        &[("x", Ty::Tensor(x64_ty)), ("y", Ty::Tensor(y32_ty))],
        out_ty.clone(),
    );
    let (x, y) = (f.params[0], f.params[1]);
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: x,
            rhs: y,
        },
        out_ty.clone(),
    );
    let relu = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(relu)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let before = m.clone();
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert_eq!(rep.fused_regions_created, 0, "{rep:?}");
    assert_eq!(rep.elementwise_ops_fused, 0, "{rep:?}");
    let x = Tensor::from_slice_f64(&[4], &[-1.5, 0.25, 2.0, -0.0]).unwrap();
    let y = Tensor::from_slice_f32(&[4], &[0.5, -0.75, 1.0, 0.125]).unwrap();
    let args = || vec![Value::Tensor(x.clone()), Value::Tensor(y.clone())];
    let Value::Tensor(want) = Interpreter::new(&before).run_entry(&args()).unwrap() else {
        panic!("expected tensor");
    };
    let Value::Tensor(got) = Interpreter::new(&m).run_entry(&args()).unwrap() else {
        panic!("expected tensor");
    };
    for (i, (g, w)) in got
        .to_vec_f64()
        .iter()
        .zip(want.to_vec_f64().iter())
        .enumerate()
    {
        assert_eq!(g.to_bits(), w.to_bits(), "mixed-dtype element {i}");
    }
}

#[test]
fn views_device_transfer_and_memory_plan() {
    let mut m = Module::new("views");
    let t = TensorTy::param(DType::F64, vec![2, 2], UDevice::Cpu);
    let a_ty = Ty::Tensor(t);
    let flat_ty = Ty::Tensor(TensorTy {
        dtype: DType::F64,
        shape: vec![4],
        layout: TensorLayout::contiguous(&[4]),
        device: UDevice::Cpu,
        ownership: Ownership::View,
        quant: None,
    });
    let mut f = Function::new("main", &[("a", a_ty.clone())], a_ty.clone());
    let a = f.params[0];
    let r = f.emit(
        0,
        Inst::Reshape {
            value: a,
            shape: vec![2, 2],
        },
        a_ty.clone(),
    );
    let _tr = f.emit(
        0,
        Inst::Transpose {
            value: r,
            dim0: 1,
            dim1: 1,
        },
        a_ty.clone(),
    );
    let _b = f.emit(
        0,
        Inst::Broadcast {
            value: a,
            shape: vec![2, 2],
        },
        a_ty.clone(),
    );
    let _dt = f.emit(
        0,
        Inst::DeviceTransfer {
            value: a,
            to: UDevice::Cpu,
        },
        a_ty.clone(),
    );
    let _p = f.emit(
        0,
        Inst::Permute {
            value: a,
            axes: vec![0, 1],
        },
        a_ty.clone(),
    );
    let _fl = f.emit(0, Inst::Flatten { value: a }, flat_ty);
    f.set_term(0, Term::Return(Some(a)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert!(rep.view_simplifications >= 4, "{rep:?}");
    assert!(rep.device_transfers_eliminated >= 1, "{rep:?}");
    // all no-op views dead after simplification, so no tensor allocations.
    assert_eq!(rep.memory_allocatable_values, 0, "{rep:?}");
}

#[test]
fn memory_plan_reuses_slots_for_disjoint_lifetimes() {
    let mut m = Module::new("memplan");
    let mut f = Function::new("main", &[("x", Ty::Float64)], Ty::Float64);
    let x = f.params[0];
    let t1 = f.emit(
        0,
        Inst::Splat {
            value: x,
            dtype: DType::F64,
            shape: vec![1],
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![1], UDevice::Cpu)),
    );
    let s1 = f.emit(0, Inst::TensorToScalar { value: t1 }, Ty::Float64);
    let three = f.emit(0, Inst::Const(Const::Float64(3.0)), Ty::Float64);
    let t2 = f.emit(
        0,
        Inst::Splat {
            value: three,
            dtype: DType::F64,
            shape: vec![1],
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![1], UDevice::Cpu)),
    );
    let s2 = f.emit(0, Inst::TensorToScalar { value: t2 }, Ty::Float64);
    let sum = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s1,
            rhs: s2,
        },
        Ty::Float64,
    );
    f.set_term(0, Term::Return(Some(sum)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    let plan = m.funcs[0].memory.as_ref().unwrap();
    assert_eq!(plan.allocatable_values, 2, "{plan:?} report={rep:?}");
    assert_eq!(plan.slots.len(), 1, "slots should be reused: {plan:?}");
    assert_eq!(plan.peak_bytes, 8);
    assert_eq!(plan.naive_bytes, 16);
    assert_eq!(rep.memory_slots_reused, 1);
    let out = Interpreter::new(&m)
        .run_entry(&[Value::Float64(2.0)])
        .unwrap();
    assert!(matches!(out, Value::Float64(v) if (v - 5.0).abs() < 1e-12));
}

#[test]
fn cross_domain_scalar_tensor_roundtrip_and_quantize() {
    let mut m = Module::new("cross");
    let mut f = Function::new("main", &[("x", Ty::Float64)], Ty::Float64);
    let x = f.params[0];
    let t = f.emit(
        0,
        Inst::Splat {
            value: x,
            dtype: DType::F64,
            shape: vec![2, 2],
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    let scaled = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: t,
            scalar: 2.0,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![2, 2], UDevice::Cpu)),
    );
    let total = f.emit(
        0,
        Inst::Reduce {
            op: ReduceOp::Sum,
            value: scaled,
            axis: None,
            keepdim: false,
        },
        Ty::Tensor(TensorTy::owned(DType::F64, vec![], UDevice::Cpu)),
    );
    let s = f.emit(0, Inst::TensorToScalar { value: total }, Ty::Float64);
    let one = f.emit(0, Inst::Const(Const::Float64(1.0)), Ty::Float64);
    let out = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s,
            rhs: one,
        },
        Ty::Float64,
    );
    f.set_term(0, Term::Return(Some(out)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    optimize(&mut m).unwrap();
    verify(&m).unwrap();
    let out = Interpreter::new(&m)
        .run_entry(&[Value::Float64(1.5)])
        .unwrap();
    assert!(
        matches!(out, Value::Float64(v) if (v - 13.0).abs() < 1e-12),
        "{out:?}"
    );

    // Quantize -> Dequantize with explicit quantisation metadata.
    let qm = QuantSpec {
        bits: 8,
        scheme: QuantScheme::PerTensor,
        scale: 0.5,
        zero_point: 0,
    };
    let mut m = Module::new("quant");
    let pt = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let qt = Ty::Tensor(TensorTy {
        dtype: DType::I8,
        shape: vec![4],
        layout: TensorLayout::contiguous(&[4]),
        device: UDevice::Cpu,
        ownership: Ownership::Owned,
        quant: Some(qm.clone()),
    });
    let mut f = Function::new(
        "main",
        &[("a", Ty::Tensor(pt))],
        Ty::Tensor(TensorTy::owned(DType::F32, vec![4], UDevice::Cpu)),
    );
    let a = f.params[0];
    let q = f.emit(
        0,
        Inst::Quantize {
            value: a,
            dtype: DType::I8,
            quant: qm,
        },
        qt,
    );
    let dq = f.emit(
        0,
        Inst::Dequantize {
            value: q,
            dtype: DType::F32,
        },
        Ty::Tensor(TensorTy::owned(DType::F32, vec![4], UDevice::Cpu)),
    );
    f.set_term(0, Term::Return(Some(dq)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert_eq!(rep.fused_regions_created, 0);
    let input = Tensor::from_slice_with_dtype(&[4], &[-1.2, -0.2, 0.74, 5.0], DType::F32).unwrap();
    let out = Interpreter::new(&m)
        .run_entry(&[Value::Tensor(input)])
        .unwrap();
    let Value::Tensor(out) = out else { panic!() };
    let vals = out.to_vec_f64();
    // scale 0.5, zero point 0, clamp [-128,127]
    assert!((vals[0] - (-1.0)).abs() < 1e-6, "{vals:?}");
    assert!((vals[1] - 0.0).abs() < 1e-6, "{vals:?}");
    assert!((vals[2] - 0.5).abs() < 1e-6, "{vals:?}");
    assert!((vals[3] - 5.0).abs() < 1e-6, "{vals:?}");
}

#[test]
fn scalar_builtin_print_output() {
    let mut m = Module::new("print");
    let mut f = Function::new("main", &[], Ty::None);
    let s = f.emit(0, Inst::Const(Const::Str("hello omega".into())), Ty::Str);
    let _ = f.emit(
        0,
        Inst::Builtin {
            op: Builtin::Print,
            args: vec![s],
        },
        Ty::None,
    );
    f.set_term(0, Term::Return(None));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    optimize(&mut m).unwrap();
    let mut interp = Interpreter::new(&m);
    interp.run_entry(&[]).unwrap();
    assert_eq!(interp.output, "hello omega");
}

#[test]
fn concat_inference_sums_every_operand_shape() {
    let mut m = Module::new("concat");
    let tt =
        |shape: &[usize]| Ty::Tensor(TensorTy::owned(DType::F32, shape.to_vec(), UDevice::Cpu));
    let mut f = Function::new(
        "main",
        &[("a", tt(&[2, 3])), ("b", tt(&[2, 3]))],
        tt(&[4, 3]),
    );
    let a = f.params[0];
    let b = f.params[1];
    let c0 = f.emit(
        0,
        Inst::Concat {
            inputs: vec![a, b],
            axis: 0,
        },
        tt(&[4, 3]),
    );
    f.set_term(0, Term::Return(Some(c0)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    // A second function exercises inference on axis 1 without a precomputed
    // declared type (infer through the verifier on a deliberately wrong type).
    let mut bad = m.clone();
    let wrong = bad.func_mut("main").unwrap();
    let c0v = wrong.blocks[0].insts[0];
    wrong.values[c0v as usize].ty = tt(&[2, 3]);
    let e = verify(&bad).unwrap_err();
    assert!(
        e.message.contains("declared type") || e.message.contains("inferrs"),
        "{}",
        e.message
    );

    // Alignment check: declared [4,3] matches the inferred shape and the
    // interpreter emits all rows in order.
    let ta = Tensor::from_slice_with_dtype(&[2, 3], &[1., 2., 3., 4., 5., 6.], DType::F32).unwrap();
    let tb =
        Tensor::from_slice_with_dtype(&[2, 3], &[7., 8., 9., 10., 11., 12.], DType::F32).unwrap();
    let out = Interpreter::new(&m)
        .run_entry(&[Value::Tensor(ta), Value::Tensor(tb)])
        .unwrap();
    let Value::Tensor(t) = out else {
        panic!("expected tensor")
    };
    assert_eq!(t.shape(), &[4, 3]);
    assert_eq!(
        t.to_vec_f64().iter().map(|x| *x as i32).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    );
}

#[test]
fn flatten_of_multi_dimensional_tensor_survives_optimizer() {
    let mut m = Module::new("flatten_opt");
    let tt =
        |shape: &[usize]| Ty::Tensor(TensorTy::owned(DType::F64, shape.to_vec(), UDevice::Cpu));
    let view6 = Ty::Tensor(TensorTy {
        dtype: DType::F64,
        shape: vec![6],
        layout: TensorLayout::contiguous(&[6]),
        device: UDevice::Cpu,
        ownership: Ownership::View,
        quant: None,
    });
    let mut f = Function::new("main", &[("x", tt(&[2, 3]))], view6.clone());
    let x = f.params[0];
    let flat = f.emit(0, Inst::Flatten { value: x }, view6);
    f.set_term(0, Term::Return(Some(flat)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let report = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert!(m.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::Flatten { .. })));
    let x = Tensor::from_slice_f64(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let out = Interpreter::new(&m).run_entry(&[Value::Tensor(x)]).unwrap();
    let Value::Tensor(t) = out else {
        panic!("expected tensor")
    };
    assert_eq!(t.shape(), &[6]);
    assert_eq!(t.to_vec_f64(), vec![1., 2., 3., 4., 5., 6.]);
    let _ = report.view_simplifications;
}

#[test]
fn flatten_of_one_dimensional_tensor_is_identity() {
    let mut m = Module::new("flatten_1d_opt");
    let tt =
        |shape: &[usize]| Ty::Tensor(TensorTy::owned(DType::F64, shape.to_vec(), UDevice::Cpu));
    let mut f = Function::new("main", &[("x", tt(&[6]))], tt(&[6]));
    let x = f.params[0];
    let flat = f.emit(0, Inst::Flatten { value: x }, tt(&[6]));
    f.set_term(0, Term::Return(Some(flat)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let report = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert!(report.view_simplifications >= 1, "{report:?}");
    // Return now refers to the parameter directly and the flatten value is dead.
    assert!(
        matches!(m.funcs[0].blocks[0].term, Term::Return(Some(v)) if v == m.funcs[0].params[0])
    );
}

#[test]
fn fused_and_unfused_f64_elementwise_math_are_bit_identical() {
    use nyx_tensor::{add_scalar, mul_scalar, sigmoid, tanh};
    use nyx_uir::eval::eval_fused;
    use nyx_uir::types::{ElemExpr, TensorScalarOp, TensorUnaryOp};

    fn bit_eq(a: &[f64], b: &[f64], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{what}: element {i}: {x:?} vs {y:?}"
            );
        }
    }

    // Shapes cover full 256-element tiles, a final partial tile and a
    // sub-vector tensor; the last few elements of each tensor are scalar
    // tails of the vector kernels.
    for &shape in &[&[64usize, 256][..], &[7, 253][..], &[2, 5][..]] {
        let n: usize = shape.iter().product();
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut vals = Vec::with_capacity(n);
        let specials = [
            -25.0, -5.5, -1.0, -0.5, -0.005, -1.0e-9, 0.0, 1.0e-9, 0.005, 0.5, 1.0, 5.5, 25.0,
        ];
        for i in 0..n {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            vals.push(if i < specials.len() {
                specials[i]
            } else {
                (u * 2.0 - 1.0) * 8.0
            });
        }
        let x = Tensor::from_slice_f64(shape, &vals).unwrap();

        // Unfused chain: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1.
        let h = tanh(&x).unwrap();
        let h = mul_scalar(&h, 0.5).unwrap();
        let h = add_scalar(&h, 0.75).unwrap();
        let s = sigmoid(&h).unwrap();
        let y = mul_scalar(&s, 1.25).unwrap();
        let unfused = add_scalar(&y, 0.1).unwrap();

        let expr = ElemExpr::Scalar(
            TensorScalarOp::Add,
            0.1,
            Box::new(ElemExpr::Scalar(
                TensorScalarOp::Mul,
                1.25,
                Box::new(ElemExpr::Unary(
                    TensorUnaryOp::Sigmoid,
                    Box::new(ElemExpr::Scalar(
                        TensorScalarOp::Add,
                        0.75,
                        Box::new(ElemExpr::Scalar(
                            TensorScalarOp::Mul,
                            0.5,
                            Box::new(ElemExpr::Unary(
                                TensorUnaryOp::Tanh,
                                Box::new(ElemExpr::Input(0)),
                            )),
                        )),
                    )),
                )),
            )),
        );
        let fused = eval_fused(&expr, &[x.clone()], shape, DType::F64).unwrap();
        bit_eq(
            &unfused.to_vec_f64(),
            &fused.to_vec_f64(),
            &format!("shape {shape:?}"),
        );

        // Direct scalar exp/sigmoid/tanh/silu tensor ops must match the
        // evaluator's vector unary kernels on every vector chunk and tail.
        for (op, tensor_op) in [
            (
                TensorUnaryOp::Exp,
                nyx_tensor::exp as fn(&Tensor) -> nyx_tensor::Result<Tensor>,
            ),
            (
                TensorUnaryOp::Sigmoid,
                sigmoid as fn(&Tensor) -> nyx_tensor::Result<Tensor>,
            ),
            (
                TensorUnaryOp::Tanh,
                tanh as fn(&Tensor) -> nyx_tensor::Result<Tensor>,
            ),
            (
                TensorUnaryOp::Silu,
                nyx_tensor::silu as fn(&Tensor) -> nyx_tensor::Result<Tensor>,
            ),
        ] {
            let direct = tensor_op(&x).unwrap();
            let via_fused = eval_fused(
                &ElemExpr::Unary(op, Box::new(ElemExpr::Input(0))),
                &[x.clone()],
                shape,
                DType::F64,
            )
            .unwrap();
            bit_eq(
                &direct.to_vec_f64(),
                &via_fused.to_vec_f64(),
                &format!("{op:?} {shape:?}"),
            );
        }
    }
}

fn lcg_test_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (s >> 40) as u32 & 0x00ff_ffff;
        out.push(bits as f32 / 8_388_608.0 - 1.0);
    }
    out
}

#[test]
fn fused_evaluator_periodic_broadcast_matches_expanded_direct_tiles() {
    use nyx_tensor::ops as T;
    use nyx_tensor::Tensor;
    use nyx_uir::eval::eval_fused;
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    // Shapes chosen to cover: aligned full tiles, a tile that wraps mid-vector
    // (period 400), many wraps per tile (period 3), trailing-unit prefixes and
    // missing leading dims.
    let cases: &[(&[usize], &[usize])] = &[
        (&[32, 512], &[512]),
        (&[17, 300], &[300]),
        (&[2, 400], &[400]),
        (&[5, 3], &[3]),
        (&[1000, 3], &[3]),
        (&[4, 2, 3], &[3]),
        (&[2, 3, 5], &[1, 3, 5]),
        (&[3, 2, 3], &[2, 3]),
    ];
    for (out_shape, bias_shape) in cases {
        let out_n: usize = out_shape.iter().product();
        let bias_n: usize = bias_shape.iter().product();
        for out_dtype in [DType::F64, DType::F32] {
            for leaf_dtype in [DType::F64, DType::F32] {
                let make = |shape: &[usize], seed: u64| -> Tensor {
                    let n: usize = shape.iter().product();
                    let vals = lcg_test_f32(n, seed);
                    if leaf_dtype == DType::F32 {
                        Tensor::from_slice_f32(shape, &vals).unwrap()
                    } else {
                        // Keep F64 values distinct from f32 widenings so the
                        // two leaf dtypes follow different conversion paths.
                        let wide: Vec<f64> = vals.iter().map(|&v| v as f64 * 1.00000001).collect();
                        Tensor::from_slice_f64(shape, &wide).unwrap()
                    }
                };
                let x = make(out_shape, 11);
                let bias = make(bias_shape, 12);
                let expanded = bias.broadcast_to(out_shape).unwrap();
                assert_eq!(expanded.shape(), *out_shape);

                // relu(x + bias) * 0.5 - 0.25 covers binary, unary and scalar
                // ops with exact manual f64 reference values.
                let expr = ElemExpr::Scalar(
                    TensorScalarOp::Sub,
                    0.25,
                    Box::new(ElemExpr::Scalar(
                        TensorScalarOp::Mul,
                        0.5,
                        Box::new(ElemExpr::Unary(
                            TensorUnaryOp::Relu,
                            Box::new(ElemExpr::Bin(
                                TensorBinOp::Add,
                                Box::new(ElemExpr::Input(0)),
                                Box::new(ElemExpr::Input(1)),
                            )),
                        )),
                    )),
                );
                let periodic =
                    eval_fused(&expr, &[x.clone(), bias.clone()], out_shape, out_dtype).unwrap();
                let direct =
                    eval_fused(&expr, &[x.clone(), expanded.clone()], out_shape, out_dtype)
                        .unwrap();
                assert_eq!(periodic.shape(), *out_shape);
                assert_eq!(periodic.dtype(), out_dtype);
                assert_eq!(direct.shape(), *out_shape);
                let got = periodic.to_vec_f64();
                let want = direct.to_vec_f64();
                for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "periodic mismatch shape {:?} bias {:?} out {:?} leaf {:?} at {i}: {g:?} vs {w:?}",
                        out_shape,
                        bias_shape,
                        out_dtype,
                        leaf_dtype
                    );
                }
                // Independent scalar reference in the documented f64-eval
                // order, rounded once to the output dtype.
                let xv = x.to_vec_f64();
                let bv = bias.to_vec_f64();
                let bn = bias_n;
                for i in 0..out_n {
                    let sum = xv[i] + bv[i % bn];
                    let r = if sum > 0.0 { sum } else { 0.0 };
                    let v = r * 0.5 - 0.25;
                    let rv = if out_dtype == DType::F32 {
                        v as f32 as f64
                    } else {
                        v
                    };
                    assert_eq!(
                        got[i].to_bits(),
                        rv.to_bits(),
                        "manual ref mismatch shape {:?} bias {:?} at {i}",
                        out_shape,
                        bias_shape
                    );
                }
                // Also exercise the tiled vector kernels for exp/tanh with
                // two periodic leaves.
                let expr2 = ElemExpr::Clamp(
                    Box::new(ElemExpr::Bin(
                        TensorBinOp::Add,
                        Box::new(ElemExpr::Unary(
                            TensorUnaryOp::Tanh,
                            Box::new(ElemExpr::Input(0)),
                        )),
                        Box::new(ElemExpr::Unary(
                            TensorUnaryOp::Exp,
                            Box::new(ElemExpr::Input(1)),
                        )),
                    )),
                    -2.0,
                    2.0,
                );
                let periodic2 =
                    eval_fused(&expr2, &[bias.clone(), x.clone()], out_shape, out_dtype).unwrap();
                let direct2 =
                    eval_fused(&expr2, &[expanded.clone(), x.clone()], out_shape, out_dtype)
                        .unwrap();
                let g2 = periodic2.to_vec_f64();
                let w2 = direct2.to_vec_f64();
                for (i, (g, w)) in g2.iter().zip(w2.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "transcendental mismatch shape {:?} bias {:?} at {i}: {g:?} vs {w:?}",
                        out_shape,
                        bias_shape
                    );
                }
                let _ = T::add(&x, &bias).unwrap();
            }
        }
    }
}

#[test]
fn fused_evaluator_periodic_broadcast_deep_tree_fallback_and_scalars() {
    use nyx_tensor::Tensor;
    use nyx_uir::eval::eval_fused;
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp};

    let out_shape = [5usize, 7];
    let x = Tensor::from_slice_f64(
        &out_shape,
        &lcg_test_f32(35, 31)
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let bias = Tensor::from_slice_f64(&[7], &[-0.5, -0.25, 0.0, 0.125, 0.375, 0.5, 1.0]).unwrap();
    let expanded = bias.broadcast_to(&out_shape).unwrap();
    // Build a chain deeper than the vector-slot stack so the evaluator takes
    // the general tape/tree fallback, still with a periodic leaf.
    let mut expr = ElemExpr::Input(0);
    for _ in 0..70 {
        expr = ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(expr),
            Box::new(ElemExpr::Input(1)),
        );
    }
    let periodic = eval_fused(&expr, &[x.clone(), bias.clone()], &out_shape, DType::F64).unwrap();
    let direct = eval_fused(
        &expr,
        &[x.clone(), expanded.clone()],
        &out_shape,
        DType::F64,
    )
    .unwrap();
    let xv = x.to_vec_f64();
    let bv = bias.to_vec_f64();
    let pv = periodic.to_vec_f64();
    let dv = direct.to_vec_f64();
    for i in 0..35 {
        let mut want = xv[i];
        for _ in 0..70 {
            want += bv[i % 7];
        }
        let gp = pv[i];
        let gd = dv[i];
        assert_eq!(gp.to_bits(), gd.to_bits(), "deep tree element {i}");
        assert_eq!(gp.to_bits(), want.to_bits(), "left-to-right add {i}");
    }

    // Periodic leaf with F32 storage, F32 output and NaN/Inf/-0.0 edge values
    // propagated through the tiled path exactly like the expanded leaf.
    let special = Tensor::from_slice_f32(&[4], &[f32::NAN, f32::INFINITY, -0.0, 1.0e-30]).unwrap();
    let xs = Tensor::from_slice_f32(
        &[3, 4],
        &[
            1.0, 2.0, 3.0, 4.0, -1.0, 0.5, -0.0, 0.0, 1.0e-20, -1.0e-20, 7.0, -7.0,
        ],
    )
    .unwrap();
    let expr = ElemExpr::Bin(
        TensorBinOp::Mul,
        Box::new(ElemExpr::Input(0)),
        Box::new(ElemExpr::Input(1)),
    );
    let periodic = eval_fused(&expr, &[xs.clone(), special.clone()], &[3, 4], DType::F32).unwrap();
    let expanded = special.broadcast_to(&[3, 4]).unwrap();
    let direct = eval_fused(&expr, &[xs.clone(), expanded], &[3, 4], DType::F32).unwrap();
    let gp = periodic.to_vec_f32();
    let gd = direct.to_vec_f32();
    for (i, (a, b)) in gp.iter().zip(gd.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "special F32 element {i}: {a} vs {b}"
        );
    }
    assert!(gp[0].is_nan());
    assert_eq!(gp[1].to_bits(), (2.0f32 * f32::INFINITY).to_bits());
    assert_eq!(gp[2].to_bits(), (-0.0f32).to_bits());

    // 0-D scalar leaf mixed with a periodic row broadcast and a direct leaf.
    let scalar = Tensor::scalar(2.5, DType::F64);
    let direct_x = x.clone();
    let expr = ElemExpr::Scalar(
        TensorScalarOp::Add,
        1.25,
        Box::new(ElemExpr::Bin(
            TensorBinOp::Mul,
            Box::new(ElemExpr::Bin(
                TensorBinOp::Add,
                Box::new(ElemExpr::Input(0)),
                Box::new(ElemExpr::Input(1)),
            )),
            Box::new(ElemExpr::Input(2)),
        )),
    );
    let periodic = eval_fused(
        &expr,
        &[direct_x.clone(), bias.clone(), scalar.clone()],
        &out_shape,
        DType::F64,
    )
    .unwrap();
    let expanded = bias.broadcast_to(&out_shape).unwrap();
    let direct = eval_fused(
        &expr,
        &[direct_x.clone(), expanded, scalar],
        &out_shape,
        DType::F64,
    )
    .unwrap();
    let pv = periodic.to_vec_f64();
    let dv = direct.to_vec_f64();
    for (i, (a, b)) in pv.iter().zip(dv.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "mixed leaves element {i}");
    }
    let xv = direct_x.to_vec_f64();
    let bv = bias.to_vec_f64();
    for i in 0..35 {
        let want = (xv[i] + bv[i % 7]) * 2.5 + 1.25;
        assert_eq!(pv[i].to_bits(), want.to_bits(), "mixed manual element {i}");
    }
}

#[test]
fn compiled_fused_pass_program_covers_every_op_with_tails() {
    use nyx_tensor::vecmath::{
        binary_scalar_f64, clamp_scalar_f64, scalar_scalar_f64, unary_scalar_f64, MathBinary,
        MathScalar, MathUnary,
    };
    use nyx_tensor::Tensor;
    use nyx_uir::eval::{
        eval_clamp, eval_fused_compiled_refs, eval_tensor_bin, eval_tensor_scalar,
        eval_tensor_unary, CompiledFusedExpr,
    };
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    // 37 elements = nine full four-lane vectors plus a one-lane scalar tail.
    let n = 37usize;
    let xa: Vec<f64> = (0..n).map(|i| (i as f64 - 17.5) / 6.0).collect();
    let positive: Vec<f64> = (0..n).map(|i| 0.25 + (i % 11) as f64 * 0.375).collect();
    let x_f32: Vec<f32> = xa.iter().map(|&v| v as f32).collect();
    let positive_f32: Vec<f32> = positive.iter().map(|&v| v as f32).collect();

    let unary_math = |op: TensorUnaryOp| match op {
        TensorUnaryOp::Neg => MathUnary::Neg,
        TensorUnaryOp::Abs => MathUnary::Abs,
        TensorUnaryOp::Sqrt => MathUnary::Sqrt,
        TensorUnaryOp::Exp => MathUnary::Exp,
        TensorUnaryOp::Log => MathUnary::Log,
        TensorUnaryOp::Tanh => MathUnary::Tanh,
        TensorUnaryOp::Sigmoid => MathUnary::Sigmoid,
        TensorUnaryOp::Relu => MathUnary::Relu,
        TensorUnaryOp::Gelu => MathUnary::Gelu,
        TensorUnaryOp::Silu => MathUnary::Silu,
    };
    let binary_math = |op: TensorBinOp| match op {
        TensorBinOp::Add => MathBinary::Add,
        TensorBinOp::Sub => MathBinary::Sub,
        TensorBinOp::Mul => MathBinary::Mul,
        TensorBinOp::Div => MathBinary::Div,
        TensorBinOp::Pow => MathBinary::Pow,
        TensorBinOp::Max => MathBinary::Max,
        TensorBinOp::Min => MathBinary::Min,
    };
    let scalar_math = |op: TensorScalarOp| match op {
        TensorScalarOp::Add => MathScalar::Add,
        TensorScalarOp::Sub => MathScalar::Sub,
        TensorScalarOp::Mul => MathScalar::Mul,
        TensorScalarOp::Div => MathScalar::Div,
        TensorScalarOp::Pow => MathScalar::Pow,
    };

    for input_f32 in [false, true] {
        let x = if input_f32 {
            Tensor::from_slice_f32(&[n], &x_f32).unwrap()
        } else {
            Tensor::from_slice_f64(&[n], &xa).unwrap()
        };
        let pos = if input_f32 {
            Tensor::from_slice_f32(&[n], &positive_f32).unwrap()
        } else {
            Tensor::from_slice_f64(&[n], &positive).unwrap()
        };
        let xv: Vec<f64> = if input_f32 {
            x_f32.iter().map(|&v| v as f64).collect()
        } else {
            xa.clone()
        };
        let pv: Vec<f64> = if input_f32 {
            positive_f32.iter().map(|&v| v as f64).collect()
        } else {
            positive.clone()
        };

        // Reference comparison: `max_ulp == 0` demands bit equality; the
        // transcendental AVX kernels are polynomial approximations documented
        // and tested to within a few ulp of libm (see `vecmath` unit tests).
        // When all operands are F32 and the output is F32, the fused evaluator
        // takes the all-F32 path, which must be bit-identical to the unfused
        // F32 tensor chain (the operation-by-operation reference computed from
        // the same public kernels).  All other cases (F64 operands or output)
        // take the f64-internal path and are compared against the scalar f64
        // reference.
        let check = |expr: &ElemExpr,
                     args: &[&Tensor],
                     expect: &[f64],
                     max_ulp: u64,
                     unfused_f32: Option<&Tensor>| {
            let compiled = CompiledFusedExpr::compile(expr);
            assert!(
                compiled.has_tiled_program(),
                "expression must tile: {expr:?}"
            );
            for out_dtype in [DType::F64, DType::F32] {
                // Evaluate the same compiled plan twice to exercise scratch
                // reuse and confirm no state leaks between calls.
                for _ in 0..2 {
                    let out = eval_fused_compiled_refs(&compiled, args, &[n], out_dtype).unwrap();
                    assert_eq!(out.shape(), &[n]);
                    assert_eq!(out.dtype(), out_dtype);
                    if input_f32 && out_dtype == DType::F32 {
                        let want = unfused_f32.expect("F32 reference").to_vec_f32();
                        let got = out.to_vec_f32();
                        assert_eq!(got.len(), want.len());
                        for (i, (g, e)) in got.iter().zip(want.iter()).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                e.to_bits(),
                                "F32 fused/unfused mismatch element {i}: {g:?} vs {e:?} for {expr:?}"
                            );
                        }
                        continue;
                    }
                    for (i, (g, e)) in out.to_vec_f64().iter().zip(expect.iter()).enumerate() {
                        if max_ulp == 0 {
                            let want = if out_dtype == DType::F32 {
                                *e as f32 as f64
                            } else {
                                *e
                            };
                            assert_eq!(
                                g.to_bits(),
                                want.to_bits(),
                                "input_f32={input_f32} out={out_dtype:?} element {i}: {g:?} vs {want:?} for {expr:?}"
                            );
                        } else if out_dtype == DType::F32 {
                            let got_f32 = *g as f32;
                            let want_f32 = *e as f32;
                            let dist = (got_f32.to_bits() as i64 - want_f32.to_bits() as i64).abs();
                            assert!(
                                dist <= 1,
                                "input_f32={input_f32} F32 element {i}: {got_f32:?} vs {want_f32:?} for {expr:?}"
                            );
                        } else {
                            let gb = g.to_bits() as i64;
                            let eb = e.to_bits() as i64;
                            let dist = (gb - eb).abs();
                            assert!(
                                dist <= max_ulp as i64,
                                "input_f32={input_f32} F64 element {i}: {g:?} vs {e:?} ({dist} ulp) for {expr:?}"
                            );
                        }
                    }
                }
            }
        };

        for op in [
            TensorUnaryOp::Neg,
            TensorUnaryOp::Abs,
            TensorUnaryOp::Sqrt,
            TensorUnaryOp::Exp,
            TensorUnaryOp::Log,
            TensorUnaryOp::Tanh,
            TensorUnaryOp::Sigmoid,
            TensorUnaryOp::Relu,
            TensorUnaryOp::Gelu,
            TensorUnaryOp::Silu,
        ] {
            // Sqrt/Log require positive inputs; the other ops use the mixed
            // sign tensor so both branches (e.g. Relu) are exercised.
            let (input, values) = match op {
                TensorUnaryOp::Sqrt | TensorUnaryOp::Log => (&pos, &pv),
                _ => (&x, &xv),
            };
            let expect: Vec<f64> = values
                .iter()
                .map(|&v| unary_scalar_f64(unary_math(op), v))
                .collect();
            // Same tolerances as the `vecmath` AVX-vs-libm unit test; exact
            // IEEE operations and scalar-lane fallbacks must match bitwise.
            let max_ulp = match op {
                TensorUnaryOp::Exp => 4,
                TensorUnaryOp::Tanh => 4,
                TensorUnaryOp::Sigmoid => 6,
                TensorUnaryOp::Silu => 16,
                _ => 0,
            };
            let expr = ElemExpr::Unary(op, Box::new(ElemExpr::Input(0)));
            let unfused = if input_f32 {
                Some(eval_tensor_unary(op, input).unwrap())
            } else {
                None
            };
            check(&expr, &[input], &expect, max_ulp, unfused.as_ref());
        }

        for op in [
            TensorBinOp::Add,
            TensorBinOp::Sub,
            TensorBinOp::Mul,
            TensorBinOp::Div,
            TensorBinOp::Pow,
            TensorBinOp::Max,
            TensorBinOp::Min,
        ] {
            // Pow uses a positive base with the mixed-sign tensor as exponent;
            // the other ops combine the mixed-sign tensor with `pos`.
            let (lhs, rhs, lv, rv) = match op {
                TensorBinOp::Pow => (&pos, &x, &pv, &xv),
                _ => (&x, &pos, &xv, &pv),
            };
            let expect: Vec<f64> = lv
                .iter()
                .zip(rv.iter())
                .map(|(&a, &b)| binary_scalar_f64(binary_math(op), a, b))
                .collect();
            let expr = ElemExpr::Bin(
                op,
                Box::new(ElemExpr::Input(0)),
                Box::new(ElemExpr::Input(1)),
            );
            let unfused = if input_f32 {
                Some(eval_tensor_bin(op, lhs, rhs).unwrap())
            } else {
                None
            };
            check(&expr, &[lhs, rhs], &expect, 0, unfused.as_ref());
        }

        for op in [
            TensorScalarOp::Add,
            TensorScalarOp::Sub,
            TensorScalarOp::Mul,
            TensorScalarOp::Div,
            TensorScalarOp::Pow,
        ] {
            let s = 1.5;
            let (input, values) = match op {
                TensorScalarOp::Pow => (&pos, &pv),
                _ => (&x, &xv),
            };
            let expect: Vec<f64> = values
                .iter()
                .map(|&v| scalar_scalar_f64(scalar_math(op), v, s))
                .collect();
            let expr = ElemExpr::Scalar(op, s, Box::new(ElemExpr::Input(0)));
            let unfused = if input_f32 {
                Some(eval_tensor_scalar(op, input, s).unwrap())
            } else {
                None
            };
            check(&expr, &[input], &expect, 0, unfused.as_ref());
        }

        let (lo, hi) = (-1.25, 1.75);
        let expect: Vec<f64> = xv.iter().map(|&v| clamp_scalar_f64(v, lo, hi)).collect();
        let expr = ElemExpr::Clamp(Box::new(ElemExpr::Input(0)), lo, hi);
        let unfused = if input_f32 {
            Some(eval_clamp(&x, lo, hi).unwrap())
        } else {
            None
        };
        check(&expr, &[&x], &expect, 0, unfused.as_ref());
    }
}

#[test]
fn compiled_fused_plan_is_reusable_across_shapes_leaf_kinds_and_rounding() {
    use nyx_tensor::Tensor;
    use nyx_uir::eval::{eval_fused, eval_fused_compiled_refs, CompiledFusedExpr};
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    // relu(x + bias) compiled once, evaluated against direct, scalar,
    // wrapped-periodic, non-contiguous and offset leaves of several shapes.
    let expr = ElemExpr::Unary(
        TensorUnaryOp::Relu,
        Box::new(ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(ElemExpr::Input(0)),
            Box::new(ElemExpr::Input(1)),
        )),
    );
    let compiled = CompiledFusedExpr::compile(&expr);
    assert!(compiled.has_tiled_program());
    assert_eq!(compiled.op_count(), 2);

    let check_relu_add = |out_shape: &[usize], x: &Tensor, bias: &Tensor, out_dtype: DType| {
        let n: usize = out_shape.iter().product();
        let out = eval_fused_compiled_refs(&compiled, &[x, bias], out_shape, out_dtype).unwrap();
        assert_eq!(out.shape(), out_shape);
        assert_eq!(out.dtype(), out_dtype);
        let xv = x.to_vec_f64();
        let bv = bias.to_vec_f64();
        let got = out.to_vec_f64();
        assert_eq!(got.len(), n);
        for i in 0..n {
            let s = xv[i] + bv[i % bv.len()];
            let r = if s > 0.0 { s } else { 0.0 };
            let want = if out_dtype == DType::F32 {
                r as f32 as f64
            } else {
                r
            };
            assert_eq!(
                got[i].to_bits(),
                want.to_bits(),
                "shape {out_shape:?} dtype {out_dtype:?} element {i}"
            );
        }
    };

    // Periodic leaf whose period (37) does not divide the tile: the tile wraps
    // and materialises the bias into scratch.  259 = 64 vectors + 3 tail.
    let x = Tensor::from_slice_f64(
        &[7, 37],
        &lcg_test_f32(259, 71)
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let bias37 = Tensor::from_slice_f64(
        &[37],
        &lcg_test_f32(37, 72)
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for out_dtype in [DType::F64, DType::F32] {
        check_relu_add(&[7, 37], &x, &bias37, out_dtype);
    }

    // Periodic leaf whose period (512) divides the tile length: borrowed
    // directly for each tile.
    let row = 2usize;
    let cols = 512usize;
    let wide = Tensor::from_slice_f64(
        &[row, cols],
        &lcg_test_f32(row * cols, 73)
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let bias512 = Tensor::from_slice_f32(&[cols], &lcg_test_f32(cols, 74)).unwrap();
    check_relu_add(&[row, cols], &wide, &bias512, DType::F32);

    // 1110 = 1024 + 86: a full tile plus a 21-vector + 2-lane tail tile, both
    // wrapping the period-37 bias.
    let many = Tensor::from_slice_f32(&[30, 37], &lcg_test_f32(30 * 37, 75)).unwrap();
    let bias37_f32 = Tensor::from_slice_f32(&[37], &lcg_test_f32(37, 76)).unwrap();
    check_relu_add(&[30, 37], &many, &bias37_f32, DType::F32);

    // Scalar broadcast leaf.
    let scalar_bias = Tensor::scalar(-0.25, DType::F64);
    check_relu_add(&[7, 37], &x, &scalar_bias, DType::F64);

    // Non-contiguous transposed leaf and offset slice leaf.
    let base = Tensor::from_slice_f64(&[4, 3], &[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.])
        .unwrap();
    let transposed = base.transpose(0, 1).unwrap();
    let bias4 = bias37.slice(&[(0, 4)]).unwrap();
    check_relu_add(&[3, 4], &transposed, &bias4, DType::F64);
    let sliced = base.slice(&[(1, 3), (1, 3)]).unwrap();
    let dot = Tensor::from_slice_f64(&[1], &[0.5]).unwrap();
    check_relu_add(&[2, 2], &sliced, &dot, DType::F64);

    // Single-element output takes the tiled fallback path (n < 4); empty
    // output returns zeros without touching leaves.
    let one = Tensor::from_slice_f64(&[1], &[-0.5]).unwrap();
    let two = Tensor::from_slice_f64(&[1], &[0.75]).unwrap();
    check_relu_add(&[1], &one, &two, DType::F64);
    let empty = Tensor::zeros(&[0, 3], DType::F64);
    let empty_bias = Tensor::zeros(&[3], DType::F64);
    let out =
        eval_fused_compiled_refs(&compiled, &[&empty, &empty_bias], &[0, 3], DType::F64).unwrap();
    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);

    // A 2-D periodic broadcast over the final axis follows the same path.
    let t3 = Tensor::from_slice_f64(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let scalar2 = Tensor::from_slice_f64(&[1], &[0.25]).unwrap();
    let a = eval_fused(&expr, &[t3.clone(), scalar2.clone()], &[4], DType::F64).unwrap();
    let b = eval_fused_compiled_refs(&compiled, &[&t3, &scalar2], &[4], DType::F64).unwrap();
    assert_eq!(a.to_vec_f64(), b.to_vec_f64());

    // F32 output must round once at the end, not after every operation:
    // 3.0e38 + 1.0e38 overflows f32 but not f64, and subtracting 1.0e38 in
    // f64 recovers the original value.  Per-op f32 rounding would yield inf.
    assert_eq!(3.0e38f32 + 1.0e38f32, f32::INFINITY);
    let big = Tensor::from_slice_f32(&[6], &[3.0e38, -3.0e38, 2.5e38, 1.0, 1.0, 1.0]).unwrap();
    let overflow_expr = ElemExpr::Bin(
        TensorBinOp::Sub,
        Box::new(ElemExpr::Scalar(
            TensorScalarOp::Add,
            1.0e38,
            Box::new(ElemExpr::Input(0)),
        )),
        Box::new(ElemExpr::Const(1.0e38)),
    );
    let plan = CompiledFusedExpr::compile(&overflow_expr);
    assert!(plan.has_tiled_program());
    let out = eval_fused_compiled_refs(&plan, &[&big], &[6], DType::F32).unwrap();
    let got = out.to_vec_f32();
    for (i, &want) in [3.0e38f32, -3.0e38f32, 2.5e38f32].iter().enumerate() {
        assert!(got[i].is_finite(), "element {i} overflowed: {}", got[i]);
        assert_eq!(got[i].to_bits(), want.to_bits(), "element {i}");
    }
}

#[test]
fn compiled_fused_edge_values_match_scalar_semantics_on_tails() {
    use nyx_tensor::vecmath::{
        binary_scalar_f64, clamp_scalar_f64, unary_scalar_f64, MathBinary, MathUnary,
    };
    use nyx_tensor::Tensor;
    use nyx_uir::eval::{eval_fused_compiled_refs, CompiledFusedExpr};
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorUnaryOp};

    // 7 elements: one full vector, one partial vector and three scalar tail
    // lanes carrying NaN, infinities and signed zeros.
    let a_vals = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        -2.5,
        3.75,
    ];
    let b_vals = [1.0, 0.0, 2.5, 0.0, -0.0, f64::NAN, -1.25];
    let a = Tensor::from_slice_f64(&[7], &a_vals).unwrap();
    let b = Tensor::from_slice_f64(&[7], &b_vals).unwrap();
    // Map NaNs to a comparable marker only where both scalar reference and
    // vector path must agree on NaN-ness; finite and infinite bits compared
    // exactly.
    let same = |x: f64, y: f64| (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits();

    for op in [
        TensorBinOp::Add,
        TensorBinOp::Sub,
        TensorBinOp::Mul,
        TensorBinOp::Div,
        TensorBinOp::Max,
        TensorBinOp::Min,
    ] {
        let math = match op {
            TensorBinOp::Add => MathBinary::Add,
            TensorBinOp::Sub => MathBinary::Sub,
            TensorBinOp::Mul => MathBinary::Mul,
            TensorBinOp::Div => MathBinary::Div,
            TensorBinOp::Max => MathBinary::Max,
            TensorBinOp::Min => MathBinary::Min,
            _ => unreachable!(),
        };
        let expr = ElemExpr::Bin(
            op,
            Box::new(ElemExpr::Input(0)),
            Box::new(ElemExpr::Input(1)),
        );
        let compiled = CompiledFusedExpr::compile(&expr);
        // F64 output keeps the unrounded f64 result.
        let out = eval_fused_compiled_refs(&compiled, &[&a, &b], &[7], DType::F64).unwrap();
        let got = out.to_vec_f64();
        for i in 0..7 {
            let want = binary_scalar_f64(math, a_vals[i], b_vals[i]);
            assert!(
                same(got[i], want),
                "{op:?} lane {i}: got {got:?} ({:x}) want {want:?} ({:x})",
                got[i].to_bits(),
                want.to_bits()
            );
        }
    }

    for op in [
        TensorUnaryOp::Neg,
        TensorUnaryOp::Abs,
        TensorUnaryOp::Relu,
        TensorUnaryOp::Exp,
        TensorUnaryOp::Tanh,
        TensorUnaryOp::Sigmoid,
        TensorUnaryOp::Silu,
        TensorUnaryOp::Gelu,
    ] {
        let math = match op {
            TensorUnaryOp::Neg => MathUnary::Neg,
            TensorUnaryOp::Abs => MathUnary::Abs,
            TensorUnaryOp::Relu => MathUnary::Relu,
            TensorUnaryOp::Exp => MathUnary::Exp,
            TensorUnaryOp::Tanh => MathUnary::Tanh,
            TensorUnaryOp::Sigmoid => MathUnary::Sigmoid,
            TensorUnaryOp::Silu => MathUnary::Silu,
            TensorUnaryOp::Gelu => MathUnary::Gelu,
            _ => unreachable!(),
        };
        let expr = ElemExpr::Unary(op, Box::new(ElemExpr::Input(0)));
        let compiled = CompiledFusedExpr::compile(&expr);
        let out = eval_fused_compiled_refs(&compiled, &[&a], &[7], DType::F64).unwrap();
        let got = out.to_vec_f64();
        for i in 0..7 {
            let want = unary_scalar_f64(math, a_vals[i]);
            assert!(
                same(got[i], want),
                "{op:?} lane {i}: got {got:?} ({:x}) want {want:?} ({:x})",
                got[i].to_bits(),
                want.to_bits()
            );
        }
    }

    // Clamp with NaN bounds and NaN inputs must match the scalar reference
    // bit for bit on both the vector body and the scalar tail.
    for (lo, hi) in [(-1.0, 1.0), (f64::NAN, 2.0), (-2.0, f64::NAN), (2.0, -2.0)] {
        let expr = ElemExpr::Clamp(Box::new(ElemExpr::Input(0)), lo, hi);
        let compiled = CompiledFusedExpr::compile(&expr);
        let out = eval_fused_compiled_refs(&compiled, &[&a], &[7], DType::F64).unwrap();
        let got = out.to_vec_f64();
        for i in 0..7 {
            let want = clamp_scalar_f64(a_vals[i], lo, hi);
            assert!(
                same(got[i], want),
                "Clamp({lo}, {hi}) lane {i}: got {got:?} want {want:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// MatMulBias UIR plumbing: fusion, folding, strategy classification, errors
// ---------------------------------------------------------------------------

fn tensor_ty(dtype: DType, shape: &[usize]) -> Ty {
    Ty::Tensor(TensorTy::owned(dtype, shape.to_vec(), UDevice::Cpu))
}

#[test]
fn matmul_bias_uir_fusion_rules_and_interpreter_parity() {
    // --- F64 add(matmul(a, b), bias) fuses into Inst::MatMulBias ----------
    let out_ty = tensor_ty(DType::F64, &[2, 4]);
    let mut m = Module::new("mmb_f64");
    let ta = TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F64, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("c", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, c) = (f.params[0], f.params[1], f.params[2]);
    let mm = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mm,
            rhs: c,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(add)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();

    let av = Tensor::from_slice_f64(&[2, 3], &[1.0, -2.0, 0.5, 0.25, 3.0, -1.5]).unwrap();
    let bv = Tensor::from_slice_f64(
        &[3, 4],
        &[
            0.5, -0.25, 1.0, 2.0, -1.5, 0.75, 0.5, -0.5, 0.25, 1.5, -0.75, 0.125,
        ],
    )
    .unwrap();
    let cv = Tensor::from_slice_f64(&[4], &[0.05, -0.1, 0.2, 0.3]).unwrap();
    let args = || {
        vec![
            Value::Tensor(av.clone()),
            Value::Tensor(bv.clone()),
            Value::Tensor(cv.clone()),
        ]
    };
    let Value::Tensor(before_t) = Interpreter::new(&m).run_entry(&args()).unwrap() else {
        panic!("expected tensor");
    };
    let want = nyx_tensor::matmul_bias(&av, &bv, &cv).unwrap();
    assert_eq!(before_t.to_raw_bytes(), want.to_raw_bytes());

    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert_eq!(rep.matmul_bias_fused, 1, "{:?}", rep);
    assert_eq!(rep.fused_regions_created, 0, "{:?}", rep);
    let vals = &m.funcs[0].values;
    assert!(
        vals.iter()
            .any(|v| matches!(v.inst, Inst::MatMulBias { .. })),
        "expected Inst::MatMulBias after optimization"
    );
    assert!(
        !vals
            .iter()
            .any(|v| matches!(v.inst, Inst::MatMul { .. } | Inst::TensorBin { .. })),
        "fused MatMul/TensorBin should be removed"
    );
    let Value::Tensor(after_t) = Interpreter::new(&m).run_entry(&args()).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(after_t.to_raw_bytes(), want.to_raw_bytes());
    let rep2 = optimize(&mut m).unwrap();
    assert_eq!(rep2.matmul_bias_fused, 0, "{:?}", rep2);

    // --- F32 module also fuses (pass_fuse only touches F64) -----------------
    let out32 = tensor_ty(DType::F32, &[2, 4]);
    let mut m32 = Module::new("mmb_f32");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("c", Ty::Tensor(tc)),
        ],
        out32.clone(),
    );
    let (a, b, c) = (f.params[0], f.params[1], f.params[2]);
    let mm = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out32.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mm,
            rhs: c,
        },
        out32.clone(),
    );
    f.set_term(0, Term::Return(Some(add)));
    m32.add_function(f);
    m32.entry = Some("main".into());
    finish(&mut m32);
    verify(&m32).unwrap();
    let a32 = Tensor::from_slice_f32(&[2, 3], &[1.0, -2.0, 0.5, 0.25, 3.0, -1.5]).unwrap();
    let b32 = Tensor::from_slice_f32(
        &[3, 4],
        &[
            0.5, -0.25, 1.0, 2.0, -1.5, 0.75, 0.5, -0.5, 0.25, 1.5, -0.75, 0.125,
        ],
    )
    .unwrap();
    let c32 = Tensor::from_slice_f32(&[4], &[0.05, -0.1, 0.2, 0.3]).unwrap();
    let args32 = || {
        vec![
            Value::Tensor(a32.clone()),
            Value::Tensor(b32.clone()),
            Value::Tensor(c32.clone()),
        ]
    };
    let Value::Tensor(before32) = Interpreter::new(&m32).run_entry(&args32()).unwrap() else {
        panic!("expected tensor");
    };
    let rep32 = optimize(&mut m32).unwrap();
    verify(&m32).unwrap();
    assert_eq!(rep32.matmul_bias_fused, 1, "{:?}", rep32);
    assert!(m32.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBias { .. })));
    let Value::Tensor(after32) = Interpreter::new(&m32).run_entry(&args32()).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(before32.to_raw_bytes(), after32.to_raw_bytes());
    let want32 = nyx_tensor::matmul_bias(&a32, &b32, &c32).unwrap();
    assert_eq!(after32.to_raw_bytes(), want32.to_raw_bytes());

    // --- Same-shape bias add+relu chain: elementwise fusion runs first ------
    let mut mc = Module::new("mmb_chain_fused");
    let ta = TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F64, vec![2, 4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("c", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, c) = (f.params[0], f.params[1], f.params[2]);
    let mm = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mm,
            rhs: c,
        },
        out_ty.clone(),
    );
    let relu = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(relu)));
    mc.add_function(f);
    mc.entry = Some("main".into());
    finish(&mut mc);
    verify(&mc).unwrap();
    let c_chain =
        Tensor::from_slice_f64(&[2, 4], &[0.05, -0.1, 0.2, 0.3, -0.2, 0.4, 0.1, -0.05]).unwrap();
    let chain_args = || {
        vec![
            Value::Tensor(av.clone()),
            Value::Tensor(bv.clone()),
            Value::Tensor(c_chain.clone()),
        ]
    };
    let Value::Tensor(before_chain) = Interpreter::new(&mc).run_entry(&chain_args()).unwrap()
    else {
        panic!("expected tensor");
    };
    let manual = nyx_tensor::relu(
        &nyx_tensor::add(&nyx_tensor::matmul(&av, &bv).unwrap(), &c_chain).unwrap(),
    )
    .unwrap();
    assert_eq!(before_chain.to_raw_bytes(), manual.to_raw_bytes());
    let repc = optimize(&mut mc).unwrap();
    verify(&mc).unwrap();
    assert_eq!(repc.matmul_bias_fused, 0, "{:?}", repc);
    assert_eq!(repc.matmul_bias_act_fused, 1, "{:?}", repc);
    assert!(mc.funcs[0].values.iter().any(|v| matches!(
        v.inst,
        Inst::MatMulBiasAct {
            act: TensorUnaryOp::Relu,
            ..
        }
    )));
    assert!(!mc.funcs[0].values.iter().any(|v| matches!(
        v.inst,
        Inst::FusedElementwise { .. } | Inst::MatMulBias { .. }
    )));
    let Value::Tensor(ct) = Interpreter::new(&mc).run_entry(&chain_args()).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(ct.to_raw_bytes(), manual.to_raw_bytes());

    // --- Broadcast bias add followed by relu: pass_fuse's cost model skips
    // the multi-dimensional broadcast leaf, so the add fuses into MatMulBias
    // and then the unary relu fuses into MatMulBiasAct.
    let mut mb = Module::new("mmb_chain_broadcast");
    let ta = TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F64, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("c", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, c) = (f.params[0], f.params[1], f.params[2]);
    let mm = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mm,
            rhs: c,
        },
        out_ty.clone(),
    );
    let relu = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(relu)));
    mb.add_function(f);
    mb.entry = Some("main".into());
    finish(&mut mb);
    verify(&mb).unwrap();
    let Value::Tensor(before_b) = Interpreter::new(&mb).run_entry(&args()).unwrap() else {
        panic!("expected tensor");
    };
    let manual_b =
        nyx_tensor::relu(&nyx_tensor::add(&nyx_tensor::matmul(&av, &bv).unwrap(), &cv).unwrap())
            .unwrap();
    assert_eq!(before_b.to_raw_bytes(), manual_b.to_raw_bytes());
    let repb = optimize(&mut mb).unwrap();
    verify(&mb).unwrap();
    assert_eq!(repb.matmul_bias_fused, 1, "{:?}", repb);
    assert_eq!(repb.matmul_bias_act_fused, 1, "{:?}", repb);
    assert_eq!(repb.fused_regions_created, 0, "{:?}", repb);
    assert!(mb.funcs[0].values.iter().any(|v| matches!(
        v.inst,
        Inst::MatMulBiasAct {
            act: TensorUnaryOp::Relu,
            ..
        }
    )));
    assert!(!mb.funcs[0].values.iter().any(|v| matches!(
        v.inst,
        Inst::MatMulBias { .. } | Inst::TensorUnary { .. } | Inst::FusedElementwise { .. }
    )));
    let Value::Tensor(bt) = Interpreter::new(&mb).run_entry(&args()).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(bt.to_raw_bytes(), manual_b.to_raw_bytes());

    // --- Swapped add(bias, matmul) is not fused -----------------------------
    let mut ms = Module::new("mmb_swapped");
    let ta = TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F64, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("c", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, c) = (f.params[0], f.params[1], f.params[2]);
    let mm = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: c,
            rhs: mm,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(add)));
    ms.add_function(f);
    ms.entry = Some("main".into());
    finish(&mut ms);
    verify(&ms).unwrap();
    let reps = optimize(&mut ms).unwrap();
    verify(&ms).unwrap();
    assert_eq!(reps.matmul_bias_fused, 0, "{:?}", reps);
    assert!(ms.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMul { .. })));
    assert!(ms.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::TensorBin { .. })));
    let Value::Tensor(st) = Interpreter::new(&ms).run_entry(&args()).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(st.to_raw_bytes(), want.to_raw_bytes());

    // --- Multi-use matmul is not fused --------------------------------------
    let tuple_ty = Ty::Tuple(vec![out_ty.clone(), out_ty.clone()]);
    let mut mu = Module::new("mmb_multiuse");
    let ta = TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F64, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("c", Ty::Tensor(tc)),
        ],
        tuple_ty.clone(),
    );
    let (a, b, c) = (f.params[0], f.params[1], f.params[2]);
    let mm = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mm,
            rhs: c,
        },
        out_ty.clone(),
    );
    let scaled = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: mm,
            scalar: 2.0,
        },
        out_ty.clone(),
    );
    let tup = f.emit(0, Inst::MakeTuple(vec![add, scaled]), tuple_ty);
    f.set_term(0, Term::Return(Some(tup)));
    mu.add_function(f);
    mu.entry = Some("main".into());
    finish(&mut mu);
    verify(&mu).unwrap();
    let repu = optimize(&mut mu).unwrap();
    verify(&mut mu).unwrap();
    assert_eq!(repu.matmul_bias_fused, 0, "{:?}", repu);
    assert!(mu.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMul { .. })));
    let Value::Tuple(outs) = Interpreter::new(&mu).run_entry(&args()).unwrap() else {
        panic!("expected tuple");
    };
    let Value::Tensor(first) = &outs[0] else {
        panic!("expected tensor");
    };
    assert_eq!(first.to_raw_bytes(), want.to_raw_bytes());
}

#[test]
fn matmul_bias_uir_folds_constants_and_reports_type_errors() {
    // --- Constant folding of Inst::MatMulBias -------------------------------
    let out_ty = tensor_ty(DType::F64, &[2, 2]);
    let mut m = Module::new("mmb_const");
    let mut f = Function::new("main", &[], out_ty.clone());
    let a = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap()),
        tensor_ty(DType::F64, &[2, 2]),
    );
    let b = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2, 2], &[0.5, -1.0, 2.0, 0.25]).unwrap()),
        tensor_ty(DType::F64, &[2, 2]),
    );
    let bias = f.emit(
        0,
        Inst::TensorConst(Tensor::from_slice_f64(&[2], &[0.1, -0.2]).unwrap()),
        tensor_ty(DType::F64, &[2]),
    );
    let y = f.emit(
        0,
        Inst::MatMulBias {
            lhs: a,
            rhs: b,
            bias,
        },
        out_ty,
    );
    f.set_term(0, Term::Return(Some(y)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let Value::Tensor(before) = Interpreter::new(&m).run_entry(&[]).unwrap() else {
        panic!("expected tensor");
    };
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert!(rep.tensor_constant_folds >= 1, "{:?}", rep);
    assert_eq!(rep.matmul_bias_fused, 0, "{:?}", rep);
    let Value::Tensor(after) = Interpreter::new(&m).run_entry(&[]).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());

    // --- Inner dimension mismatch ------------------------------------------
    let mut bad = Module::new("mmb_bad_k");
    let mut f = Function::new(
        "main",
        &[
            (
                "a",
                Ty::Tensor(TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu)),
            ),
            (
                "b",
                Ty::Tensor(TensorTy::param(DType::F64, vec![2, 4], UDevice::Cpu)),
            ),
            (
                "c",
                Ty::Tensor(TensorTy::param(DType::F64, vec![4], UDevice::Cpu)),
            ),
        ],
        tensor_ty(DType::F64, &[2, 4]),
    );
    let y = f.emit(
        0,
        Inst::MatMulBias {
            lhs: f.params[0],
            rhs: f.params[1],
            bias: f.params[2],
        },
        tensor_ty(DType::F64, &[2, 4]),
    );
    f.set_term(0, Term::Return(Some(y)));
    bad.add_function(f);
    bad.entry = Some("main".into());
    finish(&mut bad);
    let e = verify(&bad).unwrap_err();
    assert!(
        e.message.contains("MatMulBias") && e.message.contains("inner dimension mismatch"),
        "{}",
        e.message
    );

    // --- Bias not broadcastable to the matmul result ------------------------
    let mut bad = Module::new("mmb_bad_bias");
    let mut f = Function::new(
        "main",
        &[
            (
                "a",
                Ty::Tensor(TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu)),
            ),
            (
                "b",
                Ty::Tensor(TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu)),
            ),
            (
                "c",
                Ty::Tensor(TensorTy::param(DType::F64, vec![3], UDevice::Cpu)),
            ),
        ],
        tensor_ty(DType::F64, &[2, 4]),
    );
    let y = f.emit(
        0,
        Inst::MatMulBias {
            lhs: f.params[0],
            rhs: f.params[1],
            bias: f.params[2],
        },
        tensor_ty(DType::F64, &[2, 4]),
    );
    f.set_term(0, Term::Return(Some(y)));
    bad.add_function(f);
    bad.entry = Some("main".into());
    finish(&mut bad);
    let e = verify(&bad).unwrap_err();
    assert!(
        e.message.to_lowercase().contains("broadcast"),
        "{}",
        e.message
    );

    // --- Non-tensor operand --------------------------------------------------
    let mut bad = Module::new("mmb_bad_operand");
    let mut f = Function::new(
        "main",
        &[
            ("x", Ty::Int),
            (
                "b",
                Ty::Tensor(TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu)),
            ),
            (
                "c",
                Ty::Tensor(TensorTy::param(DType::F64, vec![4], UDevice::Cpu)),
            ),
        ],
        tensor_ty(DType::F64, &[2, 4]),
    );
    let y = f.emit(
        0,
        Inst::MatMulBias {
            lhs: f.params[0],
            rhs: f.params[1],
            bias: f.params[2],
        },
        tensor_ty(DType::F64, &[2, 4]),
    );
    f.set_term(0, Term::Return(Some(y)));
    bad.add_function(f);
    bad.entry = Some("main".into());
    finish(&mut bad);
    let e = verify(&bad).unwrap_err();
    assert!(e.message.contains("MatMulBias"), "{}", e.message);
}

// ---------------------------------------------------------------------------
// All-F32 fused evaluator: bit parity with the unfused F32 tensor chain
// ---------------------------------------------------------------------------

fn assert_f32_bits_eq(label: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.dtype(), DType::F32, "{label}: result dtype");
    assert_eq!(want.dtype(), DType::F32, "{label}: reference dtype");
    assert_eq!(got.shape(), want.shape(), "{label}: result shape");
    let g = got.to_vec_f32();
    let w = want.to_vec_f32();
    assert_eq!(g.len(), w.len(), "{label}: length");
    for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label} element {i}: {a:?} ({:08x}) vs {b:?} ({:08x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

#[test]
fn fused_f32_operators_match_unfused_chain_across_lengths_and_tails() {
    use nyx_uir::eval::{
        eval_clamp, eval_fused, eval_tensor_bin, eval_tensor_scalar, eval_tensor_unary,
    };
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    // Every prefix length covers: empty vector body + scalar-only tail (1..7),
    // exact vector multiples (8, 16, 64, 1024), partial vectors (9, 17, 65,
    // 1025) and a second tile with a non-multiple tail (2051).
    let lengths = [
        1usize, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1023, 1024, 1025, 2051,
    ];
    let unary_ops = [
        TensorUnaryOp::Neg,
        TensorUnaryOp::Abs,
        TensorUnaryOp::Sqrt,
        TensorUnaryOp::Exp,
        TensorUnaryOp::Log,
        TensorUnaryOp::Tanh,
        TensorUnaryOp::Sigmoid,
        TensorUnaryOp::Relu,
        TensorUnaryOp::Gelu,
        TensorUnaryOp::Silu,
    ];
    let binary_ops = [
        TensorBinOp::Add,
        TensorBinOp::Sub,
        TensorBinOp::Mul,
        TensorBinOp::Div,
        TensorBinOp::Pow,
        TensorBinOp::Max,
        TensorBinOp::Min,
    ];
    let scalar_ops = [
        TensorScalarOp::Add,
        TensorScalarOp::Sub,
        TensorScalarOp::Mul,
        TensorScalarOp::Div,
        TensorScalarOp::Pow,
    ];

    for n in lengths {
        let xv = lcg_test_f32(n, 300 + n as u64);
        let posv: Vec<f32> = xv.iter().map(|v| 0.125 + v.abs() * 1.5).collect();
        let expv: Vec<f32> = xv.iter().map(|v| v * 2.0).collect();
        let x = Tensor::from_slice_f32(&[n], &xv).unwrap();
        let pos = Tensor::from_slice_f32(&[n], &posv).unwrap();
        let ex = Tensor::from_slice_f32(&[n], &expv).unwrap();

        for &op in &unary_ops {
            let input = match op {
                TensorUnaryOp::Sqrt | TensorUnaryOp::Log => &pos,
                _ => &x,
            };
            let expr = ElemExpr::Unary(op, Box::new(ElemExpr::Input(0)));
            let got = eval_fused(&expr, &[input.clone()], &[n], DType::F32).unwrap();
            let want = eval_tensor_unary(op, input).unwrap();
            assert_f32_bits_eq(&format!("unary {op:?} n={n}"), &got, &want);
        }

        for &op in &binary_ops {
            let expr = ElemExpr::Bin(
                op,
                Box::new(ElemExpr::Input(0)),
                Box::new(ElemExpr::Input(1)),
            );
            let (lhs, rhs) = match op {
                TensorBinOp::Pow => (&pos, &ex),
                _ => (&x, &pos),
            };
            let got = eval_fused(&expr, &[lhs.clone(), rhs.clone()], &[n], DType::F32).unwrap();
            let want = eval_tensor_bin(op, lhs, rhs).unwrap();
            assert_f32_bits_eq(&format!("binary {op:?} n={n}"), &got, &want);
        }

        // Use a scalar payload (0.3) that is not exactly representable in f32:
        // both the fused and unfused paths must cast it to f32 identically.
        let s = 0.3f64;
        for &op in &scalar_ops {
            let input = match op {
                TensorScalarOp::Pow => &pos,
                _ => &x,
            };
            let expr = ElemExpr::Scalar(op, s, Box::new(ElemExpr::Input(0)));
            let got = eval_fused(&expr, &[input.clone()], &[n], DType::F32).unwrap();
            let want = eval_tensor_scalar(op, input, s).unwrap();
            assert_f32_bits_eq(&format!("scalar {op:?} n={n}"), &got, &want);
        }

        for (lo, hi) in [(-0.1f64, 0.3f64), (-1.25, 1.75)] {
            let expr = ElemExpr::Clamp(Box::new(ElemExpr::Input(0)), lo, hi);
            let got = eval_fused(&expr, &[x.clone()], &[n], DType::F32).unwrap();
            let want = eval_clamp(&x, lo, hi).unwrap();
            assert_f32_bits_eq(&format!("clamp [{lo}, {hi}] n={n}"), &got, &want);
        }
    }
}

#[test]
fn fused_f32_chains_and_broadcasts_match_unfused_tensor_chain() {
    use nyx_uir::eval::{eval_fused, eval_tensor_bin, eval_tensor_scalar, eval_tensor_unary};
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    // The Protocol 9 `fused_elementwise` shape: tanh(x) + 0.5 * y.
    let blend = ElemExpr::Bin(
        TensorBinOp::Add,
        Box::new(ElemExpr::Unary(
            TensorUnaryOp::Tanh,
            Box::new(ElemExpr::Input(0)),
        )),
        Box::new(ElemExpr::Scalar(
            TensorScalarOp::Mul,
            0.5,
            Box::new(ElemExpr::Input(1)),
        )),
    );
    for (shape, seed) in [
        (&[64usize, 256][..], 1u64),
        (&[7, 37][..], 2),
        (&[1031][..], 3),
        (&[3, 1000][..], 4),
    ] {
        let n: usize = shape.iter().product();
        let x = Tensor::from_slice_f32(shape, &lcg_test_f32(n, seed)).unwrap();
        let y = Tensor::from_slice_f32(shape, &lcg_test_f32(n, seed + 100)).unwrap();
        let got = eval_fused(&blend, &[x.clone(), y.clone()], shape, DType::F32).unwrap();
        let want = eval_tensor_bin(
            TensorBinOp::Add,
            &eval_tensor_unary(TensorUnaryOp::Tanh, &x).unwrap(),
            &eval_tensor_scalar(TensorScalarOp::Mul, &y, 0.5).unwrap(),
        )
        .unwrap();
        assert_f32_bits_eq(&format!("tanh(x)+0.5*y {shape:?}"), &got, &want);
    }

    // relu(x + bias) with every broadcast classification: direct, scalar,
    // aligned periodic, wrapping periodic, missing leading dims and strided
    // multi-dimensional broadcasts on either operand.
    let relu_add = ElemExpr::Unary(
        TensorUnaryOp::Relu,
        Box::new(ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(ElemExpr::Input(0)),
            Box::new(ElemExpr::Input(1)),
        )),
    );
    let cases: &[(&[usize], &[usize], &[usize])] = &[
        (&[32, 512], &[512], &[32, 512]),
        (&[17, 37], &[37], &[17, 37]),
        (&[5, 3], &[3], &[5, 3]),
        (&[3, 4], &[1], &[3, 4]),
        (&[2, 3, 4], &[3, 4], &[2, 3, 4]),
        (&[5, 1, 7], &[5, 3, 7], &[5, 3, 7]),
        (&[5, 3, 7], &[5, 1, 7], &[5, 3, 7]),
        (&[5, 3, 7], &[1, 3, 1], &[5, 3, 7]),
        (&[5, 1, 7], &[3, 7], &[5, 3, 7]),
    ];
    for (idx, (x_shape, rhs_shape, out_shape)) in cases.iter().enumerate() {
        let x_n: usize = x_shape.iter().product();
        let rhs_n: usize = rhs_shape.iter().product();
        let x = Tensor::from_slice_f32(x_shape, &lcg_test_f32(x_n, 50 + idx as u64)).unwrap();
        let b = Tensor::from_slice_f32(rhs_shape, &lcg_test_f32(rhs_n, 80 + idx as u64)).unwrap();
        let got = eval_fused(&relu_add, &[x.clone(), b.clone()], out_shape, DType::F32).unwrap();
        let want_add = eval_tensor_bin(TensorBinOp::Add, &x, &b).unwrap();
        assert_eq!(want_add.shape(), *out_shape);
        let want = eval_tensor_unary(TensorUnaryOp::Relu, &want_add).unwrap();
        assert_f32_bits_eq(&format!("relu(x+bias) case {idx}"), &got, &want);
    }

    // Non-contiguous (transposed) leaves plus an offset slice periodic leaf:
    // (tanh(x) * sigmoid(y)) + bias.
    let base_x = Tensor::from_slice_f32(&[6, 4], &lcg_test_f32(24, 7)).unwrap();
    let x = base_x.transpose(0, 1).unwrap(); // [4, 6], non-contiguous
    let base_y = Tensor::from_slice_f32(&[6, 4], &lcg_test_f32(24, 8)).unwrap();
    let y = base_y.transpose(0, 1).unwrap(); // [4, 6], non-contiguous
    let bias_full = Tensor::from_slice_f32(&[8], &lcg_test_f32(8, 9)).unwrap();
    let bias = bias_full.slice(&[(2, 8)]).unwrap(); // [6], offset view
    let view_expr = ElemExpr::Bin(
        TensorBinOp::Add,
        Box::new(ElemExpr::Bin(
            TensorBinOp::Mul,
            Box::new(ElemExpr::Unary(
                TensorUnaryOp::Tanh,
                Box::new(ElemExpr::Input(0)),
            )),
            Box::new(ElemExpr::Unary(
                TensorUnaryOp::Sigmoid,
                Box::new(ElemExpr::Input(1)),
            )),
        )),
        Box::new(ElemExpr::Input(2)),
    );
    let got = eval_fused(
        &view_expr,
        &[x.clone(), y.clone(), bias.clone()],
        &[4, 6],
        DType::F32,
    )
    .unwrap();
    let want = eval_tensor_bin(
        TensorBinOp::Add,
        &eval_tensor_bin(
            TensorBinOp::Mul,
            &eval_tensor_unary(TensorUnaryOp::Tanh, &x).unwrap(),
            &eval_tensor_unary(TensorUnaryOp::Sigmoid, &y).unwrap(),
        )
        .unwrap(),
        &bias,
    )
    .unwrap();
    assert_f32_bits_eq("view/bias chain", &got, &want);
}

#[test]
fn fused_f32_edge_values_match_unfused_kernels_bit_for_bit() {
    use nyx_uir::eval::{
        eval_clamp, eval_fused, eval_tensor_bin, eval_tensor_scalar, eval_tensor_unary,
    };
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    // Edge values repeated past one 1024-element tile so both the vector bodies
    // and the scalar tail lanes see NaN, infinities, signed zeros, subnormals
    // and near-overflow magnitudes.
    let base = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -3.5,
        2.25,
        f32::from_bits(1),
        -f32::from_bits(1),
        3.0e38,
        -3.0e38,
        1.0e-30,
        -1.0e-30,
    ];
    let n = 1037usize; // 1024 + 13
    let vals: Vec<f32> = (0..n).map(|i| base[i % base.len()]).collect();
    let ys: Vec<f32> = (0..n).map(|i| base[(i * 3 + 1) % base.len()]).collect();
    let x = Tensor::from_slice_f32(&[n], &vals).unwrap();
    let y = Tensor::from_slice_f32(&[n], &ys).unwrap();

    for op in [
        TensorUnaryOp::Neg,
        TensorUnaryOp::Abs,
        TensorUnaryOp::Sqrt,
        TensorUnaryOp::Exp,
        TensorUnaryOp::Log,
        TensorUnaryOp::Tanh,
        TensorUnaryOp::Sigmoid,
        TensorUnaryOp::Relu,
        TensorUnaryOp::Gelu,
        TensorUnaryOp::Silu,
    ] {
        let expr = ElemExpr::Unary(op, Box::new(ElemExpr::Input(0)));
        let got = eval_fused(&expr, &[x.clone()], &[n], DType::F32).unwrap();
        let want = eval_tensor_unary(op, &x).unwrap();
        assert_f32_bits_eq(&format!("edge unary {op:?}"), &got, &want);
    }

    for op in [
        TensorBinOp::Add,
        TensorBinOp::Sub,
        TensorBinOp::Mul,
        TensorBinOp::Div,
        TensorBinOp::Pow,
        TensorBinOp::Max,
        TensorBinOp::Min,
    ] {
        let expr = ElemExpr::Bin(
            op,
            Box::new(ElemExpr::Input(0)),
            Box::new(ElemExpr::Input(1)),
        );
        let got = eval_fused(&expr, &[x.clone(), y.clone()], &[n], DType::F32).unwrap();
        let want = eval_tensor_bin(op, &x, &y).unwrap();
        assert_f32_bits_eq(&format!("edge binary {op:?}"), &got, &want);
    }

    for s in [0.5f64, -0.1f64, 1.0e38f64] {
        for op in [
            TensorScalarOp::Add,
            TensorScalarOp::Sub,
            TensorScalarOp::Mul,
            TensorScalarOp::Div,
            TensorScalarOp::Pow,
        ] {
            let expr = ElemExpr::Scalar(op, s, Box::new(ElemExpr::Input(0)));
            let got = eval_fused(&expr, &[x.clone()], &[n], DType::F32).unwrap();
            let want = eval_tensor_scalar(op, &x, s).unwrap();
            assert_f32_bits_eq(&format!("edge scalar {op:?} s={s}"), &got, &want);
        }
    }

    for (lo, hi) in [
        (-1.0f64, 1.0f64),
        (f64::NAN, 1.0),
        (-1.0, f64::NAN),
        (2.0, -2.0),
    ] {
        let expr = ElemExpr::Clamp(Box::new(ElemExpr::Input(0)), lo, hi);
        let got = eval_fused(&expr, &[x.clone()], &[n], DType::F32).unwrap();
        let want = eval_clamp(&x, lo, hi).unwrap();
        assert_f32_bits_eq(&format!("edge clamp [{lo}, {hi}]"), &got, &want);
    }

    let chain = ElemExpr::Unary(
        TensorUnaryOp::Relu,
        Box::new(ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(ElemExpr::Unary(
                TensorUnaryOp::Tanh,
                Box::new(ElemExpr::Input(0)),
            )),
            Box::new(ElemExpr::Scalar(
                TensorScalarOp::Mul,
                0.5,
                Box::new(ElemExpr::Input(1)),
            )),
        )),
    );
    let got = eval_fused(&chain, &[x.clone(), y.clone()], &[n], DType::F32).unwrap();
    let want = eval_tensor_unary(
        TensorUnaryOp::Relu,
        &eval_tensor_bin(
            TensorBinOp::Add,
            &eval_tensor_unary(TensorUnaryOp::Tanh, &x).unwrap(),
            &eval_tensor_scalar(TensorScalarOp::Mul, &y, 0.5).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_f32_bits_eq("edge chain", &got, &want);

    // Broadcast leaves carrying NaN/Inf/signed-zero edges must match the
    // unfused broadcast tensor chain bit-for-bit: a wrapping periodic bias
    // across the 1024-element tile boundary, a strided 3-D broadcast and a
    // rank-9 strided broadcast (heap index path).
    let relu_add = ElemExpr::Unary(
        TensorUnaryOp::Relu,
        Box::new(ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(ElemExpr::Input(0)),
            Box::new(ElemExpr::Input(1)),
        )),
    );
    let check_add = |label: &str, x: &Tensor, b: &Tensor, out_shape: &[usize]| {
        let got = eval_fused(&relu_add, &[x.clone(), b.clone()], out_shape, DType::F32).unwrap();
        let want_add = eval_tensor_bin(TensorBinOp::Add, x, b).unwrap();
        let want = eval_tensor_unary(TensorUnaryOp::Relu, &want_add).unwrap();
        assert_f32_bits_eq(label, &got, &want);
    };

    let periodic_vals: Vec<f32> = (0..37).map(|i| base[(i * 5 + 2) % base.len()]).collect();
    let periodic = Tensor::from_slice_f32(&[37], &periodic_vals).unwrap();
    // 29 rows x 37 cols = 1073 elements exceeds one 1024-element tile; the
    // second tile starts at flat=1024 (offset 25 in the 37-element period)
    // and wraps around the period end inside that tile.
    let xp_vals: Vec<f32> = (0..1073).map(|i| base[(i * 3 + 1) % base.len()]).collect();
    let xp = Tensor::from_slice_f32(&[29, 37], &xp_vals).unwrap();
    check_add("edge periodic broadcast", &xp, &periodic, &[29, 37]);

    let x3 = Tensor::from_slice_f32(&[3, 5, 7], &vals[..105]).unwrap();
    let b3 = Tensor::from_slice_f32(&[1, 5, 1], &periodic_vals[..5]).unwrap();
    check_add("edge strided rank-3 broadcast", &x3, &b3, &[3, 5, 7]);

    let out9 = [2usize; 9];
    let b9_shape = [2usize, 1, 2, 1, 2, 1, 2, 1, 2];
    let x9_vals: Vec<f32> = (0..512).map(|i| base[i % base.len()]).collect();
    let b9_vals: Vec<f32> = (0..32).map(|i| base[(i * 7 + 3) % base.len()]).collect();
    let x9 = Tensor::from_slice_f32(&out9, &x9_vals).unwrap();
    let b9 = Tensor::from_slice_f32(&b9_shape, &b9_vals).unwrap();
    check_add("edge strided rank-9 broadcast", &x9, &b9, &out9);
}

#[test]
fn fused_f32_plan_respects_dtype_and_const_paths() {
    use nyx_uir::eval::{
        eval_fused, eval_fused_compiled_refs, eval_tensor_bin, eval_tensor_scalar,
        eval_tensor_unary, CompiledFusedExpr,
    };
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    let n = 37usize;
    let x32 = Tensor::from_slice_f32(&[n], &lcg_test_f32(n, 21)).unwrap();
    let y32 = Tensor::from_slice_f32(&[n], &lcg_test_f32(n, 22)).unwrap();
    let x64 = Tensor::from_slice_f64(
        &[n],
        &x32.to_vec_f32()
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let y64 = Tensor::from_slice_f64(
        &[n],
        &y32.to_vec_f32()
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>(),
    )
    .unwrap();

    // tanh(x + y): all-F32 path for F32 args/out; f64-internal path for F64
    // out, F64 args, or mixed args.
    let expr = ElemExpr::Unary(
        TensorUnaryOp::Tanh,
        Box::new(ElemExpr::Bin(
            TensorBinOp::Add,
            Box::new(ElemExpr::Input(0)),
            Box::new(ElemExpr::Input(1)),
        )),
    );
    let plan = CompiledFusedExpr::compile(&expr);
    assert!(plan.has_tiled_program());

    let got32 = eval_fused_compiled_refs(&plan, &[&x32, &y32], &[n], DType::F32).unwrap();
    let want32 = eval_tensor_unary(
        TensorUnaryOp::Tanh,
        &eval_tensor_bin(TensorBinOp::Add, &x32, &y32).unwrap(),
    )
    .unwrap();
    assert_f32_bits_eq("all-F32 plan", &got32, &want32);

    // An unused non-F32 extra argument must not divert the all-F32 plan to
    // the f64 single-rounding path.
    let got_extra = eval_fused_compiled_refs(&plan, &[&x32, &y32, &x64], &[n], DType::F32).unwrap();
    assert_f32_bits_eq("unused non-F32 argument", &got_extra, &want32);

    let got64 = eval_fused_compiled_refs(&plan, &[&x32, &y32], &[n], DType::F64).unwrap();
    let want64 = eval_tensor_unary(
        TensorUnaryOp::Tanh,
        &eval_tensor_bin(TensorBinOp::Add, &x64, &y64).unwrap(),
    )
    .unwrap();
    let got64v = got64.to_vec_f64();
    let want64v = want64.to_vec_f64();
    for (i, (g, w)) in got64v.iter().zip(want64v.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "F64 output element {i}");
    }

    let got_mixed64 = eval_fused_compiled_refs(&plan, &[&x32, &y64], &[n], DType::F64).unwrap();
    let want_mixed64 = eval_tensor_unary(
        TensorUnaryOp::Tanh,
        &eval_tensor_bin(TensorBinOp::Add, &x32, &y64).unwrap(),
    )
    .unwrap();
    for (i, (g, w)) in got_mixed64
        .to_vec_f64()
        .iter()
        .zip(want_mixed64.to_vec_f64().iter())
        .enumerate()
    {
        assert_eq!(g.to_bits(), w.to_bits(), "mixed F64 output element {i}");
    }
    let got_mixed32 = eval_fused_compiled_refs(&plan, &[&x32, &y64], &[n], DType::F32).unwrap();
    let want_mixed32 = want_mixed64.cast(DType::F32);
    assert_f32_bits_eq("mixed F32 output", &got_mixed32, &want_mixed32);

    // An embedded ElemExpr::Const forces the f64 single-round path: x + 1e38
    // in f64 followed by -1e38 recovers the original near-overflow f32 values,
    // whereas the all-F32 per-op chain overflows to +inf on the first add.
    let big_vals = [3.0e38f32, -3.0e38f32, 2.5e38f32, 1.0f32];
    let big = Tensor::from_slice_f32(&[4], &big_vals).unwrap();
    let big64 = Tensor::from_slice_f64(
        &[4],
        &big_vals.iter().map(|&v| v as f64).collect::<Vec<_>>(),
    )
    .unwrap();
    let with_const = ElemExpr::Bin(
        TensorBinOp::Sub,
        Box::new(ElemExpr::Scalar(
            TensorScalarOp::Add,
            1.0e38,
            Box::new(ElemExpr::Input(0)),
        )),
        Box::new(ElemExpr::Const(1.0e38)),
    );
    let got_const_f32 = eval_fused(&with_const, &[big.clone()], &[4], DType::F32).unwrap();
    let got_const_f64 = eval_fused(&with_const, &[big64], &[4], DType::F32).unwrap();
    for i in 0..4 {
        assert!(
            got_const_f32.to_vec_f32()[i].is_finite(),
            "Const expression must use the f64 single-round path (element {i})"
        );
        assert_eq!(
            got_const_f32.to_vec_f32()[i].to_bits(),
            got_const_f64.to_vec_f32()[i].to_bits(),
            "Const F32/F64 leaf parity element {i}"
        );
    }
    assert_eq!(got_const_f32.to_vec_f32()[0].to_bits(), 3.0e38f32.to_bits());

    let all_f32 = ElemExpr::Scalar(
        TensorScalarOp::Add,
        -1.0e38,
        Box::new(ElemExpr::Scalar(
            TensorScalarOp::Add,
            1.0e38,
            Box::new(ElemExpr::Input(0)),
        )),
    );
    let got_f32 = eval_fused(&all_f32, &[big.clone()], &[4], DType::F32).unwrap();
    let want_f32 = eval_tensor_scalar(
        TensorScalarOp::Add,
        &eval_tensor_scalar(TensorScalarOp::Add, &big, 1.0e38).unwrap(),
        -1.0e38,
    )
    .unwrap();
    assert_f32_bits_eq("all-F32 overflow chain", &got_f32, &want_f32);
    assert!(got_f32.to_vec_f32()[0].is_infinite());
}

#[test]
fn fused_f32_bin_unary_chains_match_unfused_edge_values_and_tails() {
    use nyx_uir::eval::{eval_fused, eval_tensor_bin, eval_tensor_unary};
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorUnaryOp};

    let base = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -3.5,
        2.25,
        f32::from_bits(1),
        -f32::from_bits(1),
        3.0e38,
        -3.0e38,
        1.0e-30,
        -1.0e-30,
        0.25,
        -0.25,
        5.0,
    ];
    let bins = [
        TensorBinOp::Add,
        TensorBinOp::Sub,
        TensorBinOp::Mul,
        TensorBinOp::Div,
    ];
    let unaries = [
        TensorUnaryOp::Neg,
        TensorUnaryOp::Abs,
        TensorUnaryOp::Sqrt,
        TensorUnaryOp::Exp,
        TensorUnaryOp::Log,
        TensorUnaryOp::Tanh,
        TensorUnaryOp::Sigmoid,
        TensorUnaryOp::Relu,
        TensorUnaryOp::Gelu,
        TensorUnaryOp::Silu,
    ];
    for &n in &[1usize, 7, 8, 9, 65, 1037] {
        let av: Vec<f32> = (0..n).map(|i| base[i % base.len()]).collect();
        let bv: Vec<f32> = (0..n).map(|i| base[(i * 5 + 1) % base.len()]).collect();
        let x = Tensor::from_slice_f32(&[n], &av).unwrap();
        let y = Tensor::from_slice_f32(&[n], &bv).unwrap();
        for &bin in &bins {
            let mid = eval_tensor_bin(bin, &x, &y).unwrap();
            for &unary in &unaries {
                let expr = ElemExpr::Unary(
                    unary,
                    Box::new(ElemExpr::Bin(
                        bin,
                        Box::new(ElemExpr::Input(0)),
                        Box::new(ElemExpr::Input(1)),
                    )),
                );
                let got = eval_fused(&expr, &[x.clone(), y.clone()], &[n], DType::F32).unwrap();
                let want = eval_tensor_unary(unary, &mid).unwrap();
                assert_f32_bits_eq(
                    &format!("edge bin={bin:?} unary={unary:?} n={n}"),
                    &got,
                    &want,
                );
            }
        }
    }

    // Periodic broadcast leaf (row bias) with a tile that wraps the period.
    let rows = 5usize;
    let cols = 37usize;
    let av: Vec<f32> = (0..rows * cols).map(|i| base[i % base.len()]).collect();
    let bv: Vec<f32> = (0..cols).map(|i| base[(i * 3 + 2) % base.len()]).collect();
    let x = Tensor::from_slice_f32(&[rows, cols], &av).unwrap();
    let b = Tensor::from_slice_f32(&[cols], &bv).unwrap();
    for &bin in &bins {
        for &unary in &unaries {
            let expr = ElemExpr::Unary(
                unary,
                Box::new(ElemExpr::Bin(
                    bin,
                    Box::new(ElemExpr::Input(0)),
                    Box::new(ElemExpr::Input(1)),
                )),
            );
            let got =
                eval_fused(&expr, &[x.clone(), b.clone()], &[rows, cols], DType::F32).unwrap();
            let want = eval_tensor_unary(unary, &eval_tensor_bin(bin, &x, &b).unwrap()).unwrap();
            assert_f32_bits_eq(
                &format!("periodic bin={bin:?} unary={unary:?}"),
                &got,
                &want,
            );
        }
    }
}

#[test]
fn fused_f32_final_pass_variants_match_unfused_edge_values_and_broadcasts() {
    use nyx_uir::eval::{
        eval_clamp, eval_fused, eval_tensor_bin, eval_tensor_scalar, eval_tensor_unary,
    };
    use nyx_uir::types::{ElemExpr, TensorBinOp, TensorScalarOp, TensorUnaryOp};

    let base = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -3.5,
        2.25,
        f32::from_bits(1),
        -f32::from_bits(1),
        3.0e38,
        -3.0e38,
        1.0e-30,
        -1.0e-30,
        0.25,
        -0.25,
        5.0,
    ];
    let bins = [
        TensorBinOp::Add,
        TensorBinOp::Sub,
        TensorBinOp::Mul,
        TensorBinOp::Div,
        TensorBinOp::Pow,
        TensorBinOp::Max,
        TensorBinOp::Min,
    ];
    let scalar_ops = [
        TensorScalarOp::Add,
        TensorScalarOp::Sub,
        TensorScalarOp::Mul,
        TensorScalarOp::Div,
        TensorScalarOp::Pow,
    ];
    let unaries = [
        TensorUnaryOp::Neg,
        TensorUnaryOp::Abs,
        TensorUnaryOp::Sqrt,
        TensorUnaryOp::Exp,
        TensorUnaryOp::Log,
        TensorUnaryOp::Tanh,
        TensorUnaryOp::Sigmoid,
        TensorUnaryOp::Relu,
        TensorUnaryOp::Gelu,
        TensorUnaryOp::Silu,
    ];
    let scalars = [0.0f64, -0.0, 0.5, -0.5, 2.0, -1.5, f64::INFINITY, f64::NAN];

    // `Scalar(Bin(x, y), s)` and `Clamp(Bin(x, y), lo, hi)` exercise the
    // BinLeafLeafScalarToOut and BinLeafLeafClampToOut fused final passes.
    for &n in &[1usize, 7, 8, 9, 65, 1037] {
        let av: Vec<f32> = (0..n).map(|i| base[i % base.len()]).collect();
        let bv: Vec<f32> = (0..n).map(|i| base[(i * 5 + 1) % base.len()]).collect();
        let x = Tensor::from_slice_f32(&[n], &av).unwrap();
        let y = Tensor::from_slice_f32(&[n], &bv).unwrap();
        for &bin in &bins {
            let mid = eval_tensor_bin(bin, &x, &y).unwrap();
            for &scalar in &scalar_ops {
                for &s in &scalars {
                    let expr = ElemExpr::Scalar(
                        scalar,
                        s,
                        Box::new(ElemExpr::Bin(
                            bin,
                            Box::new(ElemExpr::Input(0)),
                            Box::new(ElemExpr::Input(1)),
                        )),
                    );
                    let got = eval_fused(&expr, &[x.clone(), y.clone()], &[n], DType::F32).unwrap();
                    let want = eval_tensor_scalar(scalar, &mid, s).unwrap();
                    assert_f32_bits_eq(
                        &format!("bin-scalar bin={bin:?} scalar={scalar:?} s={s} n={n}"),
                        &got,
                        &want,
                    );
                }
            }
            for &(lo, hi) in &[
                (-0.75f64, 0.75f64),
                (-1.25, 1.75),
                (-0.0, 0.0),
                (0.0, -0.0),
                (f64::NAN, 1.0),
                (-1.0, f64::NAN),
                (f64::NAN, f64::NAN),
                (f64::NEG_INFINITY, f64::INFINITY),
            ] {
                let expr = ElemExpr::Clamp(
                    Box::new(ElemExpr::Bin(
                        bin,
                        Box::new(ElemExpr::Input(0)),
                        Box::new(ElemExpr::Input(1)),
                    )),
                    lo,
                    hi,
                );
                let got = eval_fused(&expr, &[x.clone(), y.clone()], &[n], DType::F32).unwrap();
                let want = eval_clamp(&mid, lo, hi).unwrap();
                assert_f32_bits_eq(
                    &format!("bin-clamp bin={bin:?} lo={lo} hi={hi} n={n}"),
                    &got,
                    &want,
                );
            }
        }
    }

    // `second(first(x))` exercises UnaryLeafUnaryToOut for every operator pair.
    for &n in &[1usize, 7, 8, 9, 65, 1037] {
        let av: Vec<f32> = (0..n).map(|i| base[(i * 3 + 2) % base.len()]).collect();
        let x = Tensor::from_slice_f32(&[n], &av).unwrap();
        for &first in &unaries {
            let mid = eval_tensor_unary(first, &x).unwrap();
            for &second in &unaries {
                let expr = ElemExpr::Unary(
                    second,
                    Box::new(ElemExpr::Unary(first, Box::new(ElemExpr::Input(0)))),
                );
                let got = eval_fused(&expr, &[x.clone()], &[n], DType::F32).unwrap();
                let want = eval_tensor_unary(second, &mid).unwrap();
                assert_f32_bits_eq(
                    &format!("unary-unary first={first:?} second={second:?} n={n}"),
                    &got,
                    &want,
                );
            }
        }
    }

    // `bin(slot, scalar(leaf, s))` exercises BinSlotScalarLeafToOut with
    // direct, scalar, periodic and strided broadcast leaves on either side.
    let broadcast_cases: &[(&[usize], &[usize], &[usize])] = &[
        (&[64, 256], &[64, 256], &[64, 256]),
        (&[5, 37], &[37], &[5, 37]),
        (&[37], &[5, 37], &[5, 37]),
        (&[2, 3, 4], &[1], &[2, 3, 4]),
        (&[5, 1, 7], &[5, 3, 7], &[5, 3, 7]),
        (&[5, 3, 7], &[1, 3, 1], &[5, 3, 7]),
    ];
    for (idx, (x_shape, y_shape, out_shape)) in broadcast_cases.iter().enumerate() {
        let xn: usize = x_shape.iter().product();
        let yn: usize = y_shape.iter().product();
        let xv: Vec<f32> = (0..xn).map(|i| base[(i + idx) % base.len()]).collect();
        let yv: Vec<f32> = (0..yn)
            .map(|i| base[(i * 7 + idx * 3 + 1) % base.len()])
            .collect();
        let x = Tensor::from_slice_f32(x_shape, &xv).unwrap();
        let y = Tensor::from_slice_f32(y_shape, &yv).unwrap();
        let lhs = eval_tensor_unary(TensorUnaryOp::Tanh, &x).unwrap();
        for &bin in &bins {
            for &scalar in &scalar_ops {
                for &s in &scalars {
                    let expr = ElemExpr::Bin(
                        bin,
                        Box::new(ElemExpr::Unary(
                            TensorUnaryOp::Tanh,
                            Box::new(ElemExpr::Input(0)),
                        )),
                        Box::new(ElemExpr::Scalar(scalar, s, Box::new(ElemExpr::Input(1)))),
                    );
                    let got =
                        eval_fused(&expr, &[x.clone(), y.clone()], out_shape, DType::F32).unwrap();
                    let rhs = eval_tensor_scalar(scalar, &y, s).unwrap();
                    let want = eval_tensor_bin(bin, &lhs, &rhs).unwrap();
                    assert_f32_bits_eq(
                        &format!("slot-scalar-leaf case={idx} bin={bin:?} scalar={scalar:?} s={s}"),
                        &got,
                        &want,
                    );
                }
            }
        }
    }

    // Earlier slot-producing binary pass followed by fused scalar-leaf root:
    // `bin(x + y, scalar(z, s))`.
    let x = Tensor::from_slice_f32(&[7, 11], &lcg_test_f32(77, 40)).unwrap();
    let y = Tensor::from_slice_f32(&[7, 11], &lcg_test_f32(77, 41)).unwrap();
    let z = Tensor::from_slice_f32(&[11], &lcg_test_f32(11, 42)).unwrap();
    let sum = eval_tensor_bin(TensorBinOp::Add, &x, &y).unwrap();
    for &bin in &bins {
        for &scalar in &scalar_ops {
            for &s in &[0.5f64, -2.0] {
                let expr = ElemExpr::Bin(
                    bin,
                    Box::new(ElemExpr::Bin(
                        TensorBinOp::Add,
                        Box::new(ElemExpr::Input(0)),
                        Box::new(ElemExpr::Input(1)),
                    )),
                    Box::new(ElemExpr::Scalar(scalar, s, Box::new(ElemExpr::Input(2)))),
                );
                let got = eval_fused(
                    &expr,
                    &[x.clone(), y.clone(), z.clone()],
                    &[7, 11],
                    DType::F32,
                )
                .unwrap();
                let rhs = eval_tensor_scalar(scalar, &z, s).unwrap();
                let want = eval_tensor_bin(bin, &sum, &rhs).unwrap();
                assert_f32_bits_eq(
                    &format!("bin-slot-scalar-leaf bin={bin:?} scalar={scalar:?} s={s}"),
                    &got,
                    &want,
                );
            }
        }
    }

    // Broadcast leaf inside fused unary pair and fused binary-clamp.
    let rows = 5usize;
    let cols = 37usize;
    let xv: Vec<f32> = (0..rows * cols).map(|i| base[i % base.len()]).collect();
    let bv: Vec<f32> = (0..cols).map(|i| base[(i * 3 + 2) % base.len()]).collect();
    let x = Tensor::from_slice_f32(&[rows, cols], &xv).unwrap();
    let b = Tensor::from_slice_f32(&[cols], &bv).unwrap();
    for &first in &unaries {
        let mid_b = eval_tensor_unary(first, &b).unwrap();
        for &second in &unaries {
            let expr = ElemExpr::Unary(
                second,
                Box::new(ElemExpr::Unary(first, Box::new(ElemExpr::Input(0)))),
            );
            let got_b = eval_fused(&expr, &[b.clone()], &[rows, cols], DType::F32).unwrap();
            let want_b = eval_tensor_unary(second, &mid_b).unwrap();
            let wb = want_b.to_vec_f32();
            let mut expanded = Vec::with_capacity(rows * cols);
            for _ in 0..rows {
                expanded.extend_from_slice(&wb);
            }
            let want = Tensor::from_slice_f32(&[rows, cols], &expanded).unwrap();
            assert_f32_bits_eq(
                &format!("periodic-broadcast unary-unary first={first:?} second={second:?}"),
                &got_b,
                &want,
            );
        }
    }
    for &first in &unaries {
        for &second in &unaries {
            let expr = ElemExpr::Unary(
                second,
                Box::new(ElemExpr::Unary(first, Box::new(ElemExpr::Input(0)))),
            );
            let got = eval_fused(&expr, &[x.clone()], &[rows, cols], DType::F32).unwrap();
            let mid = eval_tensor_unary(first, &x).unwrap();
            let want = eval_tensor_unary(second, &mid).unwrap();
            assert_f32_bits_eq(
                &format!("direct unary-unary first={first:?} second={second:?}"),
                &got,
                &want,
            );
        }
    }
    for &bin in &bins {
        let mid = eval_tensor_bin(bin, &x, &b).unwrap();
        for &(lo, hi) in &[(-0.75f64, 0.75f64), (-1.25, 1.75)] {
            let expr = ElemExpr::Clamp(
                Box::new(ElemExpr::Bin(
                    bin,
                    Box::new(ElemExpr::Input(0)),
                    Box::new(ElemExpr::Input(1)),
                )),
                lo,
                hi,
            );
            let got =
                eval_fused(&expr, &[x.clone(), b.clone()], &[rows, cols], DType::F32).unwrap();
            let want = eval_clamp(&mid, lo, hi).unwrap();
            assert_f32_bits_eq(
                &format!("periodic bin-clamp bin={bin:?} lo={lo} hi={hi}"),
                &got,
                &want,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// SoftmaxScaled UIR plumbing: fusion, folding, classifier, parity and rules
// ---------------------------------------------------------------------------

fn build_softmax_scaled_chain(
    name: &str,
    dtype: DType,
    shape: &[usize],
    axis: usize,
    scale: f64,
    op: TensorScalarOp,
) -> Module {
    let mul_dtype = if dtype.is_float() {
        dtype
    } else if op == TensorScalarOp::Div {
        DType::F64
    } else {
        dtype
    };
    let out_dtype = if mul_dtype.is_float() {
        mul_dtype
    } else {
        DType::F32
    };
    let in_ty = tensor_ty(dtype, shape);
    let mul_ty = tensor_ty(mul_dtype, shape);
    let out_ty = tensor_ty(out_dtype, shape);
    let mut m = Module::new(name);
    let mut f = Function::new("main", &[("x", in_ty)], out_ty.clone());
    let x = f.params[0];
    let s = f.emit(
        0,
        Inst::TensorScalar {
            op,
            value: x,
            scalar: scale,
        },
        mul_ty,
    );
    let y = f.emit(0, Inst::Softmax { value: s, axis }, out_ty);
    f.set_term(0, Term::Return(Some(y)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    m
}

fn run_softmax_scaled_entry(m: &Module, x: &Tensor) -> Tensor {
    match Interpreter::new(m)
        .run_entry(&[Value::Tensor(x.clone())])
        .unwrap()
    {
        Value::Tensor(t) => t,
        other => panic!("expected tensor result, got {}", other.display_str()),
    }
}

#[test]
fn softmax_scaled_uir_fusion_rules_and_interpreter_parity() {
    // --- Single-use scalar multiply feeding softmax fuses -------------------
    let mut m =
        build_softmax_scaled_chain("ss_f32", DType::F32, &[2, 4], 1, 0.125, TensorScalarOp::Mul);
    let x = Tensor::from_slice_f32(&[2, 4], &[0.0, -0.5, 1.25, 3.5, -2.0, 0.25, 100.0, -100.0])
        .unwrap();
    let before = run_softmax_scaled_entry(&m, &x);
    let scaled = nyx_tensor::scalar_op(&x, 0.125, nyx_tensor::BinaryOp::Mul).unwrap();
    let want = nyx_tensor::softmax(&scaled, 1).unwrap();
    assert_eq!(before.to_raw_bytes(), want.to_raw_bytes());
    let rep = optimize(&mut m).unwrap();
    verify(&m).unwrap();
    assert_eq!(rep.softmax_scaled_fused, 1, "{:?}", rep);
    assert_eq!(rep.fused_regions_created, 0, "{:?}", rep);
    let vals = &m.funcs[0].values;
    assert!(vals.iter().any(|v| matches!(
        v.inst,
        Inst::SoftmaxScaled { axis: 1, scale, .. }
            if scale.to_bits() == 0.125f64.to_bits()
    )));
    assert!(
        !vals
            .iter()
            .any(|v| matches!(v.inst, Inst::TensorScalar { .. } | Inst::Softmax { .. })),
        "fused scalar multiply and Softmax should be gone"
    );
    let after = run_softmax_scaled_entry(&m, &x);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());
    let rep2 = optimize(&mut m).unwrap();
    assert_eq!(rep2.softmax_scaled_fused, 0, "{:?}", rep2);

    // --- Dtype / axis parity plus direct tensor kernel reference ------------
    let cases: Vec<(DType, Vec<usize>, usize, f64)> = vec![
        (DType::F32, vec![3, 4], 0, -2.5),
        (DType::F32, vec![2, 37], 1, 0.75),
        (DType::F64, vec![2, 4], 1, 0.5),
        (DType::F64, vec![2, 3, 4], 1, -0.75),
        (DType::I64, vec![2, 4], 1, 2.0),
        (DType::I64, vec![3, 4], 0, 0.5),
    ];
    for (idx, (dtype, shape, axis, scale)) in cases.into_iter().enumerate() {
        let n: usize = shape.iter().product();
        let input = match dtype {
            DType::F32 => {
                let v: Vec<f32> = (0..n)
                    .map(|i| ((i * 37 % 29) as f32 - 14.0) * 0.37)
                    .collect();
                Tensor::from_slice_f32(&shape, &v).unwrap()
            }
            DType::F64 => {
                let v: Vec<f64> = (0..n)
                    .map(|i| ((i * 37 % 29) as f64 - 14.0) * 0.37)
                    .collect();
                Tensor::from_slice_f64(&shape, &v).unwrap()
            }
            DType::I64 => {
                let v: Vec<i64> = (0..n).map(|i| (i as i64 * 7 % 17) - 8).collect();
                Tensor::from_slice_i64(&shape, &v).unwrap()
            }
            other => panic!("unexpected dtype {other:?}"),
        };
        let mut m =
            build_softmax_scaled_chain("ss_case", dtype, &shape, axis, scale, TensorScalarOp::Mul);
        let before = run_softmax_scaled_entry(&m, &input);
        let direct = nyx_tensor::softmax_scaled(&input, scale, axis as isize).unwrap();
        assert_eq!(before.to_raw_bytes(), direct.to_raw_bytes(), "case {idx}");
        let rep = optimize(&mut m).unwrap();
        verify(&m).unwrap();
        assert_eq!(rep.softmax_scaled_fused, 1, "case {idx}: {:?}", rep);
        assert!(m.funcs[0].values.iter().any(|v| matches!(
            v.inst,
            Inst::SoftmaxScaled { axis: a, scale: s, .. }
                if a == axis && s.to_bits() == scale.to_bits()
        )));
        assert!(m.funcs[0]
            .values
            .iter()
            .all(|v| !matches!(v.inst, Inst::Softmax { .. } | Inst::TensorScalar { .. })));
        let after = run_softmax_scaled_entry(&m, &input);
        assert_eq!(before.to_raw_bytes(), after.to_raw_bytes(), "case {idx}");
        assert_eq!(after.dtype(), direct.dtype(), "case {idx}");
    }

    // --- Edge values and scales on the F32 fast path and F64 fallback -------
    let edge_f32 = Tensor::from_slice_f32(
        &[2, 5],
        &[
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            3.0e38,
            f32::from_bits(0x7fa0_1234),
            -1.0e-38,
            0.0,
            -4.0,
            1.0e-44,
        ],
    )
    .unwrap();
    for &scale in &[
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        0.125,
        -2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1e-40,
        3.4e38,
    ] {
        let mut m = build_softmax_scaled_chain(
            "ss_edge_f32",
            DType::F32,
            &[2, 5],
            1,
            scale,
            TensorScalarOp::Mul,
        );
        let before = run_softmax_scaled_entry(&m, &edge_f32);
        let direct = nyx_tensor::softmax_scaled(&edge_f32, scale, 1).unwrap();
        assert_eq!(
            before.to_raw_bytes(),
            direct.to_raw_bytes(),
            "scale {scale}"
        );
        let rep = optimize(&mut m).unwrap();
        verify(&m).unwrap();
        assert_eq!(rep.softmax_scaled_fused, 1, "scale {scale}: {:?}", rep);
        assert!(m.funcs[0].values.iter().any(|v| matches!(
            v.inst,
            Inst::SoftmaxScaled { axis: 1, scale: s, .. } if s.to_bits() == scale.to_bits()
        )));
        let after = run_softmax_scaled_entry(&m, &edge_f32);
        assert_eq!(before.to_raw_bytes(), after.to_raw_bytes(), "scale {scale}");
    }
    let edge_f64 = Tensor::from_slice_f64(
        &[2, 5],
        &[
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            1.0e300,
            f64::from_bits(0x7ff8_1234_5678_9abc),
            -1.0,
            0.0,
            -2.5,
            1.0e-300,
        ],
    )
    .unwrap();
    for &scale in &[
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        let mut m = build_softmax_scaled_chain(
            "ss_edge_f64",
            DType::F64,
            &[2, 5],
            1,
            scale,
            TensorScalarOp::Mul,
        );
        let before = run_softmax_scaled_entry(&m, &edge_f64);
        let direct = nyx_tensor::softmax_scaled(&edge_f64, scale, 1).unwrap();
        assert_eq!(
            before.to_raw_bytes(),
            direct.to_raw_bytes(),
            "scale {scale}"
        );
        let rep = optimize(&mut m).unwrap();
        verify(&m).unwrap();
        assert_eq!(rep.softmax_scaled_fused, 1, "scale {scale}: {:?}", rep);
        let after = run_softmax_scaled_entry(&m, &edge_f64);
        assert_eq!(before.to_raw_bytes(), after.to_raw_bytes(), "scale {scale}");
    }

    // --- Non-contiguous transpose feeding the fused last-axis op ------------
    let mut mt = Module::new("ss_transpose");
    let in_ty = tensor_ty(DType::F32, &[4, 3]);
    let tr_ty = Ty::Tensor(TensorTy {
        dtype: DType::F32,
        shape: vec![3, 4],
        layout: TensorLayout {
            strides: vec![1, 3],
            offset: 0,
        },
        device: UDevice::Cpu,
        ownership: Ownership::View,
        quant: None,
    });
    let out_ty = tensor_ty(DType::F32, &[3, 4]);
    let mut f = Function::new("main", &[("x", in_ty)], out_ty.clone());
    let x = f.params[0];
    let t = f.emit(
        0,
        Inst::Transpose {
            value: x,
            dim0: 0,
            dim1: 1,
        },
        tr_ty.clone(),
    );
    let sc = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: t,
            scalar: 0.125,
        },
        out_ty.clone(),
    );
    let y = f.emit(0, Inst::Softmax { value: sc, axis: 1 }, out_ty.clone());
    f.set_term(0, Term::Return(Some(y)));
    mt.add_function(f);
    mt.entry = Some("main".into());
    finish(&mut mt);
    verify(&mt).unwrap();
    let base = Tensor::from_slice_f32(&[4, 3], &lcg_test_f32(12, 88)).unwrap();
    let before = run_softmax_scaled_entry(&mt, &base);
    let rep = optimize(&mut mt).unwrap();
    verify(&mt).unwrap();
    assert_eq!(rep.softmax_scaled_fused, 1, "{:?}", rep);
    let after = run_softmax_scaled_entry(&mt, &base);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());
    let transposed = base.transpose(0, 1).unwrap();
    let direct = nyx_tensor::softmax_scaled(&transposed, 0.125, 1).unwrap();
    assert_eq!(after.to_raw_bytes(), direct.to_raw_bytes());

    // --- Constant folding of a direct SoftmaxScaled --------------------------
    let src = Tensor::from_slice_f32(&[2, 4], &lcg_test_f32(8, 301)).unwrap();
    let out_ty = tensor_ty(DType::F32, &[2, 4]);
    let mut mc = Module::new("ss_const_fold");
    let mut f = Function::new("main", &[], out_ty.clone());
    let c = f.emit(0, Inst::TensorConst(src.clone()), out_ty.clone());
    let y = f.emit(
        0,
        Inst::SoftmaxScaled {
            value: c,
            axis: 1,
            scale: 0.125,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(y)));
    mc.add_function(f);
    mc.entry = Some("main".into());
    finish(&mut mc);
    verify(&mc).unwrap();
    let Value::Tensor(before) = Interpreter::new(&mc).run_entry(&[]).unwrap() else {
        panic!("expected tensor");
    };
    let want = nyx_tensor::softmax_scaled(&src, 0.125, 1).unwrap();
    assert_eq!(before.to_raw_bytes(), want.to_raw_bytes());
    let rep = optimize(&mut mc).unwrap();
    verify(&mut mc).unwrap();
    assert!(rep.tensor_constant_folds >= 1, "{:?}", rep);
    assert!(mc.funcs[0]
        .values
        .iter()
        .all(|v| !matches!(v.inst, Inst::SoftmaxScaled { .. })));
    let Value::Tensor(after) = Interpreter::new(&mc).run_entry(&[]).unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());

    // --- Rule: fan-out scalar multiply is not fused --------------------------
    let ty = tensor_ty(DType::F32, &[2, 4]);
    let mut mf = Module::new("ss_fanout");
    let mut f = Function::new(
        "main",
        &[(
            "x",
            Ty::Tensor(TensorTy::param(DType::F32, vec![2, 4], UDevice::Cpu)),
        )],
        ty.clone(),
    );
    let x = f.params[0];
    let s = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: x,
            scalar: 0.5,
        },
        ty.clone(),
    );
    let y = f.emit(0, Inst::Softmax { value: s, axis: 1 }, ty.clone());
    let z = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: s,
            rhs: y,
        },
        ty.clone(),
    );
    f.set_term(0, Term::Return(Some(z)));
    mf.add_function(f);
    mf.entry = Some("main".into());
    finish(&mut mf);
    verify(&mf).unwrap();
    let xin = Tensor::from_slice_f32(&[2, 4], &lcg_test_f32(8, 201)).unwrap();
    let before = run_softmax_scaled_entry(&mf, &xin);
    let rep = optimize(&mut mf).unwrap();
    verify(&mut mf).unwrap();
    assert_eq!(rep.softmax_scaled_fused, 0, "{:?}", rep);
    assert!(mf.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::Softmax { axis: 1, .. })));
    assert!(mf.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::TensorScalar { .. })));
    let after = run_softmax_scaled_entry(&mf, &xin);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());

    // --- Rule: scalar multiply returned by the function is not fused ---------
    let mut mr = Module::new("ss_returned_mul");
    let mut f = Function::new(
        "main",
        &[(
            "x",
            Ty::Tensor(TensorTy::param(DType::F32, vec![2, 4], UDevice::Cpu)),
        )],
        ty.clone(),
    );
    let x = f.params[0];
    let s = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: x,
            scalar: 0.5,
        },
        ty.clone(),
    );
    let _y = f.emit(0, Inst::Softmax { value: s, axis: 1 }, ty.clone());
    f.set_term(0, Term::Return(Some(s)));
    mr.add_function(f);
    mr.entry = Some("main".into());
    finish(&mut mr);
    verify(&mr).unwrap();
    let before = run_softmax_scaled_entry(&mr, &xin);
    let rep = optimize(&mut mr).unwrap();
    verify(&mr).unwrap();
    assert_eq!(rep.softmax_scaled_fused, 0, "{:?}", rep);
    assert!(mr.funcs[0]
        .values
        .iter()
        .all(|v| !matches!(v.inst, Inst::SoftmaxScaled { .. } | Inst::Softmax { .. })));
    let after = run_softmax_scaled_entry(&mr, &xin);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());

    // --- Rule: non-Mul scalar operations are not fused ------------------------
    for (i, op) in [
        TensorScalarOp::Add,
        TensorScalarOp::Sub,
        TensorScalarOp::Div,
        TensorScalarOp::Pow,
    ]
    .into_iter()
    .enumerate()
    {
        let mut m = build_softmax_scaled_chain("ss_op", DType::F32, &[2, 4], 1, 0.5, op);
        let xin_op = Tensor::from_slice_f32(&[2, 4], &lcg_test_f32(8, 210 + i as u64)).unwrap();
        let before = run_softmax_scaled_entry(&m, &xin_op);
        let rep = optimize(&mut m).unwrap();
        verify(&m).unwrap();
        assert_eq!(rep.softmax_scaled_fused, 0, "op {op:?}: {:?}", rep);
        assert!(m.funcs[0]
            .values
            .iter()
            .any(|v| matches!(v.inst, Inst::Softmax { .. })));
        assert!(m.funcs[0]
            .values
            .iter()
            .all(|v| !matches!(v.inst, Inst::SoftmaxScaled { .. })));
        let after = run_softmax_scaled_entry(&m, &xin_op);
        assert_eq!(before.to_raw_bytes(), after.to_raw_bytes(), "op {op:?}");
    }

    // --- Rule: multiplication after softmax is not fused ----------------------
    let mut ms = Module::new("ss_swapped");
    let mut f = Function::new(
        "main",
        &[(
            "x",
            Ty::Tensor(TensorTy::param(DType::F32, vec![2, 4], UDevice::Cpu)),
        )],
        ty.clone(),
    );
    let x = f.params[0];
    let sm = f.emit(0, Inst::Softmax { value: x, axis: 1 }, ty.clone());
    let out = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: sm,
            scalar: 0.5,
        },
        ty.clone(),
    );
    f.set_term(0, Term::Return(Some(out)));
    ms.add_function(f);
    ms.entry = Some("main".into());
    finish(&mut ms);
    verify(&ms).unwrap();
    let before = run_softmax_scaled_entry(&ms, &xin);
    let rep = optimize(&mut ms).unwrap();
    verify(&ms).unwrap();
    assert_eq!(rep.softmax_scaled_fused, 0, "{:?}", rep);
    assert!(ms.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::Softmax { .. })));
    assert!(ms.funcs[0]
        .values
        .iter()
        .all(|v| !matches!(v.inst, Inst::SoftmaxScaled { .. })));
    let after = run_softmax_scaled_entry(&ms, &xin);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());

    // --- Rule: scalar multiply and softmax in different blocks ----------------
    let mut mb = Module::new("ss_cross_block");
    let mut f = Function::new(
        "main",
        &[
            (
                "x",
                Ty::Tensor(TensorTy::param(DType::F32, vec![2, 4], UDevice::Cpu)),
            ),
            ("flag", Ty::Bool),
        ],
        ty.clone(),
    );
    let x = f.params[0];
    let flag = f.params[1];
    let s = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: x,
            scalar: 0.5,
        },
        ty.clone(),
    );
    let then_b = f.add_block("then");
    let else_b = f.add_block("else");
    f.set_term(
        0,
        Term::CondBr {
            cond: flag,
            then_block: then_b,
            else_block: else_b,
        },
    );
    let y = f.emit(then_b, Inst::Softmax { value: s, axis: 1 }, ty.clone());
    f.set_term(then_b, Term::Return(Some(y)));
    let ex = f.emit(else_b, Inst::Softmax { value: x, axis: 1 }, ty.clone());
    f.set_term(else_b, Term::Return(Some(ex)));
    mb.add_function(f);
    mb.entry = Some("main".into());
    finish(&mut mb);
    verify(&mb).unwrap();
    let run_bool = |m: &Module, b: bool| -> Tensor {
        match Interpreter::new(m)
            .run_entry(&[Value::Tensor(xin.clone()), Value::Bool(b)])
            .unwrap()
        {
            Value::Tensor(t) => t,
            other => panic!("expected tensor, got {}", other.display_str()),
        }
    };
    let before_t = run_bool(&mb, true);
    let before_f = run_bool(&mb, false);
    let rep = optimize(&mut mb).unwrap();
    verify(&mut mb).unwrap();
    assert_eq!(rep.softmax_scaled_fused, 0, "{:?}", rep);
    assert!(mb.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::Softmax { .. })));
    assert!(mb.funcs[0]
        .values
        .iter()
        .all(|v| !matches!(v.inst, Inst::SoftmaxScaled { .. })));
    assert_eq!(before_t.to_raw_bytes(), run_bool(&mb, true).to_raw_bytes());
    assert_eq!(before_f.to_raw_bytes(), run_bool(&mb, false).to_raw_bytes());

    // --- Type error: out-of-range SoftmaxScaled axis --------------------------
    let mut mbad = Module::new("ss_bad_axis");
    let mut f = Function::new(
        "main",
        &[(
            "x",
            Ty::Tensor(TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu)),
        )],
        tensor_ty(DType::F32, &[2, 3]),
    );
    let y = f.emit(
        0,
        Inst::SoftmaxScaled {
            value: f.params[0],
            axis: 2,
            scale: 0.5,
        },
        tensor_ty(DType::F32, &[2, 3]),
    );
    f.set_term(0, Term::Return(Some(y)));
    mbad.add_function(f);
    mbad.entry = Some("main".into());
    finish(&mut mbad);
    let e = verify(&mbad).unwrap_err();
    assert!(
        e.message.contains("axis 2 out of range") && e.message.contains("softmax"),
        "{}",
        e.message
    );
}

// ---------------------------------------------------------------------------
// MatMulBiasAct UIR plumbing: fusion, folding, parity and skip rules
// ---------------------------------------------------------------------------

fn all_tensor_unary_ops() -> [TensorUnaryOp; 10] {
    [
        TensorUnaryOp::Neg,
        TensorUnaryOp::Abs,
        TensorUnaryOp::Sqrt,
        TensorUnaryOp::Exp,
        TensorUnaryOp::Log,
        TensorUnaryOp::Tanh,
        TensorUnaryOp::Sigmoid,
        TensorUnaryOp::Relu,
        TensorUnaryOp::Gelu,
        TensorUnaryOp::Silu,
    ]
}

fn mmba_f32_cpu_unary(act: TensorUnaryOp) -> nyx_tensor::F32UnaryOp {
    match act {
        TensorUnaryOp::Neg => nyx_tensor::F32UnaryOp::Neg,
        TensorUnaryOp::Abs => nyx_tensor::F32UnaryOp::Abs,
        TensorUnaryOp::Sqrt => nyx_tensor::F32UnaryOp::Sqrt,
        TensorUnaryOp::Exp => nyx_tensor::F32UnaryOp::Exp,
        TensorUnaryOp::Log => nyx_tensor::F32UnaryOp::Log,
        TensorUnaryOp::Tanh => nyx_tensor::F32UnaryOp::Tanh,
        TensorUnaryOp::Sigmoid => nyx_tensor::F32UnaryOp::Sigmoid,
        TensorUnaryOp::Relu => nyx_tensor::F32UnaryOp::Relu,
        TensorUnaryOp::Gelu => nyx_tensor::F32UnaryOp::Gelu,
        TensorUnaryOp::Silu => nyx_tensor::F32UnaryOp::Silu,
    }
}

fn mmba_seeded(shape: &[usize], seed: u64, dtype: DType) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f64) / ((1u64 << 31) as f64);
        data.push(u * 2.0 - 1.0);
    }
    match dtype {
        DType::F64 => Tensor::from_slice_f64(shape, &data).unwrap(),
        DType::F32 => {
            let f: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Tensor::from_slice_f32(shape, &f).unwrap()
        }
        _ => panic!("mmba_seeded only supports F32/F64"),
    }
}

fn mmba_run(m: &Module, a: &Tensor, b: &Tensor, bias: &Tensor) -> Tensor {
    let args = vec![
        Value::Tensor(a.clone()),
        Value::Tensor(b.clone()),
        Value::Tensor(bias.clone()),
    ];
    match Interpreter::new(m).run_entry(&args).unwrap() {
        Value::Tensor(t) => t,
        _ => panic!("expected tensor"),
    }
}

fn mmba_tuple_tensors(v: Value) -> Vec<Tensor> {
    match v {
        Value::Tuple(items) => items
            .into_iter()
            .map(|x| match x {
                Value::Tensor(t) => t,
                _ => panic!("expected tensor in tuple"),
            })
            .collect(),
        _ => panic!("expected tuple"),
    }
}

fn mmba_chain_module(
    name: &str,
    dtype: DType,
    a_shape: &[usize],
    b_shape: &[usize],
    bias_shape: &[usize],
    out_shape: &[usize],
    act: TensorUnaryOp,
    via_matmul_bias: bool,
) -> Module {
    let out_ty = tensor_ty(dtype, out_shape);
    let ta = TensorTy::param(dtype, a_shape.to_vec(), UDevice::Cpu);
    let tb = TensorTy::param(dtype, b_shape.to_vec(), UDevice::Cpu);
    let tc = TensorTy::param(dtype, bias_shape.to_vec(), UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let y = if via_matmul_bias {
        let mb = f.emit(
            0,
            Inst::MatMulBias {
                lhs: a,
                rhs: b,
                bias,
            },
            out_ty.clone(),
        );
        f.emit(0, Inst::TensorUnary { op: act, value: mb }, out_ty.clone())
    } else {
        let mm = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
        let add = f.emit(
            0,
            Inst::TensorBin {
                op: TensorBinOp::Add,
                lhs: mm,
                rhs: bias,
            },
            out_ty.clone(),
        );
        f.emit(
            0,
            Inst::TensorUnary {
                op: act,
                value: add,
            },
            out_ty.clone(),
        )
    };
    f.set_term(0, Term::Return(Some(y)));
    let mut m = Module::new(name);
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn matmul_bias_act_uir_fusion_rules_and_interpreter_parity() {
    // --- All acts, F32/F64, raw add chain and unary over MatMulBias --------
    for dtype in [DType::F32, DType::F64] {
        for act in all_tensor_unary_ops() {
            for via_mb in [false, true] {
                let mut m =
                    mmba_chain_module("mmba", dtype, &[2, 3], &[3, 4], &[4], &[2, 4], act, via_mb);
                verify(&m).unwrap();
                let av = mmba_seeded(&[2, 3], 201, dtype);
                let bv = mmba_seeded(&[3, 4], 202, dtype);
                let cv = mmba_seeded(&[4], 203, dtype);
                let before = mmba_run(&m, &av, &bv, &cv);
                let want =
                    nyx_tensor::matmul_bias_act(&av, &bv, &cv, mmba_f32_cpu_unary(act)).unwrap();
                assert_eq!(
                    before.to_raw_bytes(),
                    want.to_raw_bytes(),
                    "unfused interpreter mismatch {:?} {:?} via_mb={}",
                    dtype,
                    act,
                    via_mb
                );
                let rep = optimize(&mut m).unwrap();
                verify(&m).unwrap();
                assert_eq!(
                    rep.matmul_bias_act_fused, 1,
                    "{:?} {:?} via_mb={} {:?}",
                    dtype, act, via_mb, rep
                );
                if via_mb {
                    assert_eq!(rep.matmul_bias_fused, 0, "{:?}", rep);
                } else {
                    assert_eq!(rep.matmul_bias_fused, 1, "{:?}", rep);
                    assert_eq!(rep.fused_regions_created, 0, "{:?}", rep);
                }
                let vals = &m.funcs[0].values;
                assert!(
                    vals.iter().any(|v| matches!(
                        v.inst,
                        Inst::MatMulBiasAct { act: a, .. } if a == act
                    )),
                    "expected Inst::MatMulBiasAct {:?} {:?}",
                    dtype,
                    act
                );
                assert!(
                    !vals.iter().any(|v| matches!(
                        v.inst,
                        Inst::MatMul { .. }
                            | Inst::MatMulBias { .. }
                            | Inst::TensorBin { .. }
                            | Inst::TensorUnary { .. }
                            | Inst::FusedElementwise { .. }
                    )),
                    "old chain should be removed for {:?} {:?} via_mb={}",
                    dtype,
                    act,
                    via_mb
                );
                let after = mmba_run(&m, &av, &bv, &cv);
                assert_eq!(
                    before.to_raw_bytes(),
                    after.to_raw_bytes(),
                    "fused interpreter mismatch {:?} {:?} via_mb={}",
                    dtype,
                    act,
                    via_mb
                );
                let rep2 = optimize(&mut m).unwrap();
                assert_eq!(rep2.matmul_bias_act_fused, 0, "{:?}", rep2);
                assert_eq!(
                    mmba_run(&m, &av, &bv, &cv).to_raw_bytes(),
                    after.to_raw_bytes()
                );
            }
        }
    }

    // --- Same-shape add + unary goes through FusedElementwise then fuses ---
    for act in all_tensor_unary_ops() {
        let mut m = mmba_chain_module(
            "mmba_fused",
            DType::F32,
            &[2, 3],
            &[3, 4],
            &[2, 4],
            &[2, 4],
            act,
            false,
        );
        verify(&m).unwrap();
        let av = mmba_seeded(&[2, 3], 211, DType::F32);
        let bv = mmba_seeded(&[3, 4], 212, DType::F32);
        let cv = mmba_seeded(&[2, 4], 213, DType::F32);
        let before = mmba_run(&m, &av, &bv, &cv);
        let want = nyx_tensor::matmul_bias_act(&av, &bv, &cv, mmba_f32_cpu_unary(act)).unwrap();
        assert_eq!(before.to_raw_bytes(), want.to_raw_bytes());
        let rep = optimize(&mut m).unwrap();
        verify(&m).unwrap();
        assert!(rep.fused_regions_created >= 1, "{:?} {:?}", act, rep);
        assert_eq!(rep.matmul_bias_fused, 0, "{:?} {:?}", act, rep);
        assert_eq!(rep.matmul_bias_act_fused, 1, "{:?} {:?}", act, rep);
        let vals = &m.funcs[0].values;
        assert!(vals.iter().any(|v| matches!(
            v.inst,
            Inst::MatMulBiasAct { act: a, .. } if a == act
        )));
        assert!(!vals.iter().any(|v| matches!(
            v.inst,
            Inst::MatMul { .. }
                | Inst::MatMulBias { .. }
                | Inst::TensorBin { .. }
                | Inst::TensorUnary { .. }
                | Inst::FusedElementwise { .. }
        )));
        let after = mmba_run(&m, &av, &bv, &cv);
        assert_eq!(before.to_raw_bytes(), after.to_raw_bytes(), "{:?}", act);
    }

    // --- Mixed F32 operands with F64 bias promote to F64 and fuse -----------
    let mut mm = Module::new("mmba_mixed");
    let out32 = tensor_ty(DType::F32, &[2, 4]);
    let out64 = tensor_ty(DType::F64, &[2, 4]);
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F64, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        out64.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out32);
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mat,
            rhs: bias,
        },
        out64.clone(),
    );
    let y = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Tanh,
            value: add,
        },
        out64,
    );
    f.set_term(0, Term::Return(Some(y)));
    mm.add_function(f);
    mm.entry = Some("main".into());
    finish(&mut mm);
    verify(&mm).unwrap();
    let av = mmba_seeded(&[2, 3], 221, DType::F32);
    let bv = mmba_seeded(&[3, 4], 222, DType::F32);
    let cv = mmba_seeded(&[4], 223, DType::F64);
    let before = mmba_run(&mm, &av, &bv, &cv);
    let rep = optimize(&mut mm).unwrap();
    verify(&mm).unwrap();
    assert_eq!(rep.matmul_bias_fused, 1, "{:?}", rep);
    assert_eq!(rep.matmul_bias_act_fused, 1, "{:?}", rep);
    assert!(mm.funcs[0].values.iter().any(|v| matches!(
        v.inst,
        Inst::MatMulBiasAct {
            act: TensorUnaryOp::Tanh,
            ..
        }
    )));
    let after = mmba_run(&mm, &av, &bv, &cv);
    assert_eq!(after.dtype(), DType::F64);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());
    let want = nyx_tensor::matmul_bias_act(&av, &bv, &cv, nyx_tensor::F32UnaryOp::Tanh).unwrap();
    assert_eq!(after.to_raw_bytes(), want.to_raw_bytes());

    // --- Constant folding of Inst::MatMulBiasAct ----------------------------
    for dtype in [DType::F32, DType::F64] {
        for act in all_tensor_unary_ops() {
            let out_ty = tensor_ty(dtype, &[2, 4]);
            let mut m = Module::new("mmba_const");
            let mut f = Function::new("main", &[], out_ty.clone());
            let av = mmba_seeded(&[2, 3], 231, dtype);
            let bv = mmba_seeded(&[3, 4], 232, dtype);
            let cv = mmba_seeded(&[4], 233, dtype);
            let a = f.emit(0, Inst::TensorConst(av.clone()), tensor_ty(dtype, &[2, 3]));
            let b = f.emit(0, Inst::TensorConst(bv.clone()), tensor_ty(dtype, &[3, 4]));
            let bias = f.emit(0, Inst::TensorConst(cv.clone()), tensor_ty(dtype, &[4]));
            let y = f.emit(
                0,
                Inst::MatMulBiasAct {
                    lhs: a,
                    rhs: b,
                    bias,
                    act,
                },
                out_ty,
            );
            f.set_term(0, Term::Return(Some(y)));
            m.add_function(f);
            m.entry = Some("main".into());
            finish(&mut m);
            verify(&m).unwrap();
            let Value::Tensor(before) = Interpreter::new(&m).run_entry(&[]).unwrap() else {
                panic!("expected tensor");
            };
            let rep = optimize(&mut m).unwrap();
            verify(&m).unwrap();
            assert!(
                rep.tensor_constant_folds >= 1,
                "{:?} {:?} {:?}",
                dtype,
                act,
                rep
            );
            assert_eq!(rep.matmul_bias_act_fused, 0, "{:?}", rep);
            let Value::Tensor(after) = Interpreter::new(&m).run_entry(&[]).unwrap() else {
                panic!("expected tensor");
            };
            assert_eq!(
                before.to_raw_bytes(),
                after.to_raw_bytes(),
                "{:?} {:?}",
                dtype,
                act
            );
            let want = nyx_tensor::matmul_bias_act(&av, &bv, &cv, mmba_f32_cpu_unary(act)).unwrap();
            assert_eq!(after.to_raw_bytes(), want.to_raw_bytes());
            let rep2 = optimize(&mut m).unwrap();
            assert_eq!(rep2.tensor_constant_folds, 0, "{:?}", rep2);
        }
    }

    // --- Swapped add(bias, matmul) is not fused ------------------------------
    let mut msw = Module::new("mmba_swapped");
    let out_ty = tensor_ty(DType::F32, &[2, 4]);
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: bias,
            rhs: mat,
        },
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(y)));
    msw.add_function(f);
    msw.entry = Some("main".into());
    finish(&mut msw);
    verify(&msw).unwrap();
    let av = mmba_seeded(&[2, 3], 241, DType::F32);
    let bv = mmba_seeded(&[3, 4], 242, DType::F32);
    let cv = mmba_seeded(&[4], 243, DType::F32);
    let before = mmba_run(&msw, &av, &bv, &cv);
    let repsw = optimize(&mut msw).unwrap();
    verify(&msw).unwrap();
    assert_eq!(repsw.matmul_bias_act_fused, 0, "{:?}", repsw);
    assert_eq!(repsw.matmul_bias_fused, 0, "{:?}", repsw);
    assert!(!msw.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBiasAct { .. })));
    let after = mmba_run(&msw, &av, &bv, &cv);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());

    // --- Multi-use matmul is not fused ---------------------------------------
    let tuple_ty = Ty::Tuple(vec![out_ty.clone(), out_ty.clone()]);
    let mut mmu = Module::new("mmba_multi_matmul");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        tuple_ty.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mat,
            rhs: bias,
        },
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    let scaled = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: mat,
            scalar: 2.0,
        },
        out_ty.clone(),
    );
    let tup = f.emit(0, Inst::MakeTuple(vec![y, scaled]), tuple_ty.clone());
    f.set_term(0, Term::Return(Some(tup)));
    mmu.add_function(f);
    mmu.entry = Some("main".into());
    finish(&mut mmu);
    verify(&mmu).unwrap();
    let before = mmba_tuple_tensors(
        Interpreter::new(&mmu)
            .run_entry(&[
                Value::Tensor(av.clone()),
                Value::Tensor(bv.clone()),
                Value::Tensor(cv.clone()),
            ])
            .unwrap(),
    );
    let repu = optimize(&mut mmu).unwrap();
    verify(&mmu).unwrap();
    assert_eq!(repu.matmul_bias_act_fused, 0, "{:?}", repu);
    assert!(!mmu.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBiasAct { .. })));
    let after = mmba_tuple_tensors(
        Interpreter::new(&mmu)
            .run_entry(&[
                Value::Tensor(av.clone()),
                Value::Tensor(bv.clone()),
                Value::Tensor(cv.clone()),
            ])
            .unwrap(),
    );
    for (x, z) in before.iter().zip(after.iter()) {
        assert_eq!(x.to_raw_bytes(), z.to_raw_bytes());
    }

    // --- Multi-use add is not fused ------------------------------------------
    let mut mad = Module::new("mmba_multi_add");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        tuple_ty.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mat,
            rhs: bias,
        },
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    let scaled_add = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: add,
            scalar: 2.0,
        },
        out_ty.clone(),
    );
    let tup = f.emit(0, Inst::MakeTuple(vec![y, scaled_add]), tuple_ty.clone());
    f.set_term(0, Term::Return(Some(tup)));
    mad.add_function(f);
    mad.entry = Some("main".into());
    finish(&mut mad);
    verify(&mad).unwrap();
    let before = mmba_tuple_tensors(
        Interpreter::new(&mad)
            .run_entry(&[
                Value::Tensor(av.clone()),
                Value::Tensor(bv.clone()),
                Value::Tensor(cv.clone()),
            ])
            .unwrap(),
    );
    let repa = optimize(&mut mad).unwrap();
    verify(&mad).unwrap();
    assert_eq!(repa.matmul_bias_act_fused, 0, "{:?}", repa);
    assert!(!mad.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBiasAct { .. })));
    let after = mmba_tuple_tensors(
        Interpreter::new(&mad)
            .run_entry(&[
                Value::Tensor(av.clone()),
                Value::Tensor(bv.clone()),
                Value::Tensor(cv.clone()),
            ])
            .unwrap(),
    );
    for (x, z) in before.iter().zip(after.iter()) {
        assert_eq!(x.to_raw_bytes(), z.to_raw_bytes());
    }

    // --- Matmul itself returned as output is not fused ----------------------
    let mut mo = Module::new("mmba_matmul_output");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        tuple_ty.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mat,
            rhs: bias,
        },
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    let tup = f.emit(0, Inst::MakeTuple(vec![mat, y]), tuple_ty.clone());
    f.set_term(0, Term::Return(Some(tup)));
    mo.add_function(f);
    mo.entry = Some("main".into());
    finish(&mut mo);
    verify(&mo).unwrap();
    let before = mmba_tuple_tensors(
        Interpreter::new(&mo)
            .run_entry(&[
                Value::Tensor(av.clone()),
                Value::Tensor(bv.clone()),
                Value::Tensor(cv.clone()),
            ])
            .unwrap(),
    );
    let repo = optimize(&mut mo).unwrap();
    verify(&mo).unwrap();
    assert_eq!(repo.matmul_bias_act_fused, 0, "{:?}", repo);
    assert!(!mo.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBiasAct { .. })));
    let after = mmba_tuple_tensors(
        Interpreter::new(&mo)
            .run_entry(&[
                Value::Tensor(av.clone()),
                Value::Tensor(bv.clone()),
                Value::Tensor(cv.clone()),
            ])
            .unwrap(),
    );
    for (x, z) in before.iter().zip(after.iter()) {
        assert_eq!(x.to_raw_bytes(), z.to_raw_bytes());
    }

    // --- Matmul and add in a different block than the unary -----------------
    let mut mcb = Module::new("mmba_cross_block");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mat,
            rhs: bias,
        },
        out_ty.clone(),
    );
    let next = f.add_block("next");
    f.set_term(0, Term::Br(next));
    let y = f.emit(
        next,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add,
        },
        out_ty.clone(),
    );
    f.set_term(next, Term::Return(Some(y)));
    mcb.add_function(f);
    mcb.entry = Some("main".into());
    finish(&mut mcb);
    verify(&mcb).unwrap();
    let before = mmba_run(&mcb, &av, &bv, &cv);
    let repcb = optimize(&mut mcb).unwrap();
    verify(&mcb).unwrap();
    assert_eq!(repcb.matmul_bias_act_fused, 0, "{:?}", repcb);
    assert!(!mcb.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBiasAct { .. })));
    let after = mmba_run(&mcb, &av, &bv, &cv);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());

    // --- Bias fan-out is allowed: two layers sharing one bias both fuse -----
    let mut mbf = Module::new("mmba_bias_fanout");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tb2 = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("b2", Ty::Tensor(tb2)),
            ("bias", Ty::Tensor(tc)),
        ],
        tuple_ty.clone(),
    );
    let (a, b, b2) = (f.params[0], f.params[1], f.params[2]);
    let bias = f.params[3];
    let mat1 = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let add1 = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mat1,
            rhs: bias,
        },
        out_ty.clone(),
    );
    let y1 = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: add1,
        },
        out_ty.clone(),
    );
    let mat2 = f.emit(0, Inst::MatMul { lhs: a, rhs: b2 }, out_ty.clone());
    let add2 = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Add,
            lhs: mat2,
            rhs: bias,
        },
        out_ty.clone(),
    );
    let y2 = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Tanh,
            value: add2,
        },
        out_ty.clone(),
    );
    let tup = f.emit(0, Inst::MakeTuple(vec![y1, y2]), tuple_ty.clone());
    f.set_term(0, Term::Return(Some(tup)));
    mbf.add_function(f);
    mbf.entry = Some("main".into());
    finish(&mut mbf);
    verify(&mbf).unwrap();
    let b2v = mmba_seeded(&[3, 4], 244, DType::F32);
    let args_b = || {
        vec![
            Value::Tensor(av.clone()),
            Value::Tensor(bv.clone()),
            Value::Tensor(b2v.clone()),
            Value::Tensor(cv.clone()),
        ]
    };
    let before = mmba_tuple_tensors(Interpreter::new(&mbf).run_entry(&args_b()).unwrap());
    let repbf = optimize(&mut mbf).unwrap();
    verify(&mbf).unwrap();
    assert_eq!(repbf.matmul_bias_act_fused, 2, "{:?}", repbf);
    assert_eq!(repbf.matmul_bias_fused, 2, "{:?}", repbf);
    assert_eq!(
        mbf.funcs[0]
            .values
            .iter()
            .filter(|v| matches!(v.inst, Inst::MatMulBiasAct { .. }))
            .count(),
        2
    );
    let after = mmba_tuple_tensors(Interpreter::new(&mbf).run_entry(&args_b()).unwrap());
    for (x, z) in before.iter().zip(after.iter()) {
        assert_eq!(x.to_raw_bytes(), z.to_raw_bytes());
    }
    let w1 = nyx_tensor::matmul_bias_act(&av, &bv, &cv, nyx_tensor::F32UnaryOp::Relu).unwrap();
    let w2 = nyx_tensor::matmul_bias_act(&av, &b2v, &cv, nyx_tensor::F32UnaryOp::Tanh).unwrap();
    assert_eq!(after[0].to_raw_bytes(), w1.to_raw_bytes());
    assert_eq!(after[1].to_raw_bytes(), w2.to_raw_bytes());

    // --- Unary over MatMul alone and over Sub are not fused -----------------
    let mut mnm = Module::new("mmba_unary_matmul");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[("a", Ty::Tensor(ta)), ("b", Ty::Tensor(tb))],
        out_ty.clone(),
    );
    let (a, b) = (f.params[0], f.params[1]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let y = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: mat,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(y)));
    mnm.add_function(f);
    mnm.entry = Some("main".into());
    finish(&mut mnm);
    verify(&mnm).unwrap();
    let Value::Tensor(before_val) = Interpreter::new(&mnm)
        .run_entry(&[Value::Tensor(av.clone()), Value::Tensor(bv.clone())])
        .unwrap()
    else {
        panic!("expected tensor");
    };
    let repnm = optimize(&mut mnm).unwrap();
    verify(&mnm).unwrap();
    assert_eq!(repnm.matmul_bias_act_fused, 0, "{:?}", repnm);
    assert!(!mnm.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBiasAct { .. })));
    let Value::Tensor(after_val) = Interpreter::new(&mnm)
        .run_entry(&[Value::Tensor(av.clone()), Value::Tensor(bv.clone())])
        .unwrap()
    else {
        panic!("expected tensor");
    };
    assert_eq!(before_val.to_raw_bytes(), after_val.to_raw_bytes());

    let mut msub = Module::new("mmba_unary_sub");
    let ta = TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu);
    let tb = TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu);
    let tc = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let mut f = Function::new(
        "main",
        &[
            ("a", Ty::Tensor(ta)),
            ("b", Ty::Tensor(tb)),
            ("bias", Ty::Tensor(tc)),
        ],
        out_ty.clone(),
    );
    let (a, b, bias) = (f.params[0], f.params[1], f.params[2]);
    let mat = f.emit(0, Inst::MatMul { lhs: a, rhs: b }, out_ty.clone());
    let sub = f.emit(
        0,
        Inst::TensorBin {
            op: TensorBinOp::Sub,
            lhs: mat,
            rhs: bias,
        },
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::TensorUnary {
            op: TensorUnaryOp::Relu,
            value: sub,
        },
        out_ty.clone(),
    );
    f.set_term(0, Term::Return(Some(y)));
    msub.add_function(f);
    msub.entry = Some("main".into());
    finish(&mut msub);
    verify(&msub).unwrap();
    let before = mmba_run(&msub, &av, &bv, &cv);
    let repsub = optimize(&mut msub).unwrap();
    verify(&msub).unwrap();
    assert_eq!(repsub.matmul_bias_act_fused, 0, "{:?}", repsub);
    assert!(!msub.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, Inst::MatMulBiasAct { .. })));
    let after = mmba_run(&msub, &av, &bv, &cv);
    assert_eq!(before.to_raw_bytes(), after.to_raw_bytes());
}

#[test]
fn matmul_bias_act_uir_verify_rejects_invalid_shapes_and_types() {
    // Inner dimension mismatch.
    let mut bad = Module::new("mmba_bad_k");
    let out_ty = tensor_ty(DType::F64, &[2, 4]);
    let mut f = Function::new(
        "main",
        &[
            (
                "a",
                Ty::Tensor(TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu)),
            ),
            (
                "b",
                Ty::Tensor(TensorTy::param(DType::F64, vec![2, 4], UDevice::Cpu)),
            ),
            (
                "c",
                Ty::Tensor(TensorTy::param(DType::F64, vec![4], UDevice::Cpu)),
            ),
        ],
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::MatMulBiasAct {
            lhs: f.params[0],
            rhs: f.params[1],
            bias: f.params[2],
            act: TensorUnaryOp::Relu,
        },
        out_ty,
    );
    f.set_term(0, Term::Return(Some(y)));
    bad.add_function(f);
    bad.entry = Some("main".into());
    finish(&mut bad);
    let e = verify(&bad).unwrap_err();
    assert!(
        e.message.contains("MatMulBiasAct") && e.message.contains("inner dimension mismatch"),
        "{}",
        e.message
    );

    // Bias not broadcastable to the matmul result.
    let mut bad = Module::new("mmba_bad_bias");
    let out_ty = tensor_ty(DType::F64, &[2, 4]);
    let mut f = Function::new(
        "main",
        &[
            (
                "a",
                Ty::Tensor(TensorTy::param(DType::F64, vec![2, 3], UDevice::Cpu)),
            ),
            (
                "b",
                Ty::Tensor(TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu)),
            ),
            (
                "c",
                Ty::Tensor(TensorTy::param(DType::F64, vec![3], UDevice::Cpu)),
            ),
        ],
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::MatMulBiasAct {
            lhs: f.params[0],
            rhs: f.params[1],
            bias: f.params[2],
            act: TensorUnaryOp::Gelu,
        },
        out_ty,
    );
    f.set_term(0, Term::Return(Some(y)));
    bad.add_function(f);
    bad.entry = Some("main".into());
    finish(&mut bad);
    let e = verify(&bad).unwrap_err();
    assert!(
        e.message.to_lowercase().contains("broadcast"),
        "{}",
        e.message
    );

    // Non-tensor operand.
    let mut bad = Module::new("mmba_bad_operand");
    let out_ty = tensor_ty(DType::F64, &[2, 4]);
    let mut f = Function::new(
        "main",
        &[
            ("x", Ty::Int),
            (
                "b",
                Ty::Tensor(TensorTy::param(DType::F64, vec![3, 4], UDevice::Cpu)),
            ),
            (
                "c",
                Ty::Tensor(TensorTy::param(DType::F64, vec![4], UDevice::Cpu)),
            ),
        ],
        out_ty.clone(),
    );
    let y = f.emit(
        0,
        Inst::MatMulBiasAct {
            lhs: f.params[0],
            rhs: f.params[1],
            bias: f.params[2],
            act: TensorUnaryOp::Relu,
        },
        out_ty,
    );
    f.set_term(0, Term::Return(Some(y)));
    bad.add_function(f);
    bad.entry = Some("main".into());
    finish(&mut bad);
    let e = verify(&bad).unwrap_err();
    assert!(e.message.contains("MatMulBiasAct"), "{}", e.message);

    // Declared output dtype does not match inference.
    let mut bad = Module::new("mmba_bad_dtype");
    let mut f = Function::new(
        "main",
        &[
            (
                "a",
                Ty::Tensor(TensorTy::param(DType::F32, vec![2, 3], UDevice::Cpu)),
            ),
            (
                "b",
                Ty::Tensor(TensorTy::param(DType::F32, vec![3, 4], UDevice::Cpu)),
            ),
            (
                "c",
                Ty::Tensor(TensorTy::param(DType::F32, vec![4], UDevice::Cpu)),
            ),
        ],
        tensor_ty(DType::F64, &[2, 4]),
    );
    let y = f.emit(
        0,
        Inst::MatMulBiasAct {
            lhs: f.params[0],
            rhs: f.params[1],
            bias: f.params[2],
            act: TensorUnaryOp::Relu,
        },
        tensor_ty(DType::F64, &[2, 4]),
    );
    f.set_term(0, Term::Return(Some(y)));
    bad.add_function(f);
    bad.entry = Some("main".into());
    finish(&mut bad);
    let e = verify(&bad).unwrap_err();
    assert!(!e.message.is_empty());
}
