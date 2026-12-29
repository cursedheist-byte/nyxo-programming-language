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
        assert_eq!(got[i].to_bits(), expected.to_bits(), "element {i}");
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
fn f32_elementwise_is_not_fused_to_preserve_rounding() {
    let mut m = Module::new("f32_nofuse");
    let t = TensorTy::param(DType::F32, vec![4], UDevice::Cpu);
    let out_ty = Ty::Tensor(TensorTy::owned(DType::F32, vec![4], UDevice::Cpu));
    let mut f = Function::new("main", &[("a", Ty::Tensor(t))], out_ty.clone());
    let a = f.params[0];
    let mul = f.emit(
        0,
        Inst::TensorScalar {
            op: TensorScalarOp::Mul,
            value: a,
            scalar: 3.0,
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
    f.set_term(0, Term::Return(Some(add)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let rep = optimize(&mut m).unwrap();
    assert_eq!(rep.fused_regions_created, 0, "{rep:?}");
    verify(&m).unwrap();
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
