//! Tests for the pre-decoded execution plan used by the reference
//! interpreter: scalar loops, cross-phi copies, BigInt arithmetic (including
//! floor-modulo), casts, recursion, tensor free accounting and error parity.

use num_traits::Zero;
use nyx_tensor::{DType, Tensor};
use nyx_uir::interp::{eval_bigint_bin, Interpreter, Value};
use nyx_uir::ir::*;
use nyx_uir::verify;

fn finish(module: &mut Module) {
    module.refresh_metadata();
}

type BigInt = num_bigint::BigInt;

fn big(s: &str) -> BigInt {
    s.parse().unwrap()
}

fn build_sum_loop() -> Module {
    let mut m = Module::new("plan_sum_loop");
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

#[test]
fn plan_executes_scalar_loop_with_exact_step_count() {
    let m = build_sum_loop();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let out = interp.run_entry(&[Value::Int(200_000)]).unwrap();
    assert!(matches!(out, Value::Int(v) if v == 20_000_100_000));
    // Entry block once, loop body once per iteration, exit block once.
    assert_eq!(interp.steps, 200_002);
    // Repeated calls reuse the compiled plan and produce identical results.
    let out2 = interp.run_entry(&[Value::Int(10)]).unwrap();
    assert!(matches!(out2, Value::Int(55)));
    assert_eq!(interp.steps, 200_002 + 12);
}

fn build_swap_loop() -> Module {
    let mut m = Module::new("plan_swap_loop");
    let mut f = Function::new("main", &[], Ty::Int);
    let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let five = f.emit(0, Inst::Const(Const::Int(5)), Ty::Int);
    let ten = f.emit(0, Inst::Const(Const::Int(10)), Ty::Int);
    let loop_b = f.add_block("loop");
    let exit_b = f.add_block("exit");
    f.set_term(0, Term::Br(loop_b));
    let a_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let b_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let n_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let next_n = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n_phi,
            rhs: one,
        },
        Ty::Int,
    );
    let cond = f.emit(
        loop_b,
        Inst::Cmp {
            op: CmpOp::Gt,
            lhs: next_n,
            rhs: zero,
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
    // Direct cross-phi back-edge: a <- b and b <- a must be installed
    // simultaneously, otherwise both become the same old value.
    f.values[a_phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, b_phi)]);
    f.values[b_phi as usize].inst = Inst::Phi(vec![(0, one), (loop_b, a_phi)]);
    f.values[n_phi as usize].inst = Inst::Phi(vec![(0, five), (loop_b, next_n)]);

    let a_out = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
    let b_out = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
    f.values[a_out as usize].inst = Inst::Phi(vec![(loop_b, a_phi)]);
    f.values[b_out as usize].inst = Inst::Phi(vec![(loop_b, b_phi)]);
    let scaled = f.emit(
        exit_b,
        Inst::Bin {
            op: BinOp::Mul,
            lhs: a_out,
            rhs: ten,
        },
        Ty::Int,
    );
    let res = f.emit(
        exit_b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: scaled,
            rhs: b_out,
        },
        Ty::Int,
    );
    f.set_term(exit_b, Term::Return(Some(res)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    m
}

#[test]
fn plan_installs_cross_referencing_phis_simultaneously() {
    let m = build_swap_loop();
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let out = interp.run_entry(&[]).unwrap();
    // Four swaps restore (a, b) = (0, 1); a broken sequential copy yields 11.
    assert!(
        matches!(out, Value::Int(1)),
        "cross-phi swap produced {out:?}"
    );
}

#[test]
fn plan_reports_missing_phi_incoming_value() {
    let mut m = Module::new("plan_missing_phi");
    let mut f = Function::new("main", &[], Ty::Int);
    let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    let b = f.add_block("b");
    f.set_term(0, Term::Br(b));
    let phi = f.emit(b, Inst::Phi(vec![]), Ty::Int);
    // No incoming edge from block 0.
    f.values[phi as usize].inst = Inst::Phi(vec![]);
    f.set_term(b, Term::Return(Some(phi)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let mut interp = Interpreter::new(&m);
    let err = interp.run_entry(&[]).unwrap_err();
    assert!(
        err.message.contains("phi missing predecessor entry"),
        "unexpected error: {}",
        err.message
    );
    // Ensure the unused constant is not optimised out of the test fixture.
    let _ = zero;
}

#[test]
fn bigint_floor_modulo_and_floor_division_match_python_semantics() {
    let cases = [
        ("7", "3", "1", "2"),
        ("-7", "3", "2", "-3"),
        ("7", "-3", "-2", "-3"),
        ("-7", "-3", "-1", "2"),
        ("-6", "3", "0", "-2"),
        ("6", "-3", "0", "-2"),
        ("-6", "-3", "0", "2"),
    ];
    for (x, y, rem, quot) in cases {
        let a = big(x);
        let b = big(y);
        let m = eval_bigint_bin(BinOp::Mod, a.clone(), b.clone()).unwrap();
        assert_eq!(m, big(rem), "{x} mod {y}");
        let q = eval_bigint_bin(BinOp::FloorDiv, a.clone(), b.clone()).unwrap();
        assert_eq!(q, big(quot), "{x} // {y}");
        // Truncating division keeps the sign of the dividend.
        let d = eval_bigint_bin(BinOp::Div, a.clone(), b.clone()).unwrap();
        let truncated = big(x) / big(y);
        assert_eq!(d, truncated, "{x} / {y}");
        // Reconstruct: a == q * b + r.
        let rebuilt = &q * &b + &m;
        assert_eq!(rebuilt, a, "reconstruct {x} = q*{y}+r");
    }
    let big_cases = [
        (
            BinOp::Add,
            "123456789012345678901234567890",
            "987654321098765432109876543210",
        ),
        (
            BinOp::Sub,
            "123456789012345678901234567890",
            "987654321098765432109876543210",
        ),
        (
            BinOp::Mul,
            "-123456789012345678901234567890",
            "987654321098765432109876543210",
        ),
        (BinOp::Div, "-123456789012345678901234567890", "1234567890"),
        (
            BinOp::FloorDiv,
            "-123456789012345678901234567890",
            "1234567890",
        ),
        (BinOp::Mod, "-123456789012345678901234567890", "1234567890"),
        (BinOp::Pow, "3", "100"),
        (BinOp::Shl, "1", "200"),
        (BinOp::Shr, "-12345678901234567890", "7"),
        (
            BinOp::BitAnd,
            "123456789012345678901234567890",
            "987654321098765432109876543210",
        ),
        (
            BinOp::BitOr,
            "123456789012345678901234567890",
            "987654321098765432109876543210",
        ),
        (
            BinOp::BitXor,
            "123456789012345678901234567890",
            "987654321098765432109876543210",
        ),
    ];
    for (op, x, y) in big_cases {
        let got = eval_bigint_bin(op, big(x), big(y)).unwrap();
        let expect = match op {
            BinOp::Add => big(x) + big(y),
            BinOp::Sub => big(x) - big(y),
            BinOp::Mul => big(x) * big(y),
            BinOp::Div => big(x) / big(y),
            BinOp::FloorDiv => {
                let q = big(x) / big(y);
                let r = big(x) % big(y);
                if !r.is_zero() && ((r < BigInt::zero()) != (big(y) < BigInt::zero())) {
                    q - 1
                } else {
                    q
                }
            }
            BinOp::Mod => {
                let q = {
                    let q = big(x) / big(y);
                    let r = big(x) % big(y);
                    if !r.is_zero() && ((r < BigInt::zero()) != (big(y) < BigInt::zero())) {
                        q - 1
                    } else {
                        q
                    }
                };
                big(x) - q * big(y)
            }
            BinOp::Pow => big(x).pow(100),
            BinOp::Shl => big(x) << 200usize,
            BinOp::Shr => big(x) >> 7usize,
            BinOp::BitAnd => big(x) & big(y),
            BinOp::BitOr => big(x) | big(y),
            BinOp::BitXor => big(x) ^ big(y),
        };
        assert_eq!(got, expect, "{op:?} {x} {y}");
    }
    // Error contracts remain explicit.
    assert!(eval_bigint_bin(BinOp::Mod, big("1"), big("0")).is_err());
    assert!(eval_bigint_bin(BinOp::FloorDiv, big("1"), big("0")).is_err());
    assert!(eval_bigint_bin(BinOp::Div, big("1"), big("0")).is_err());
    assert!(eval_bigint_bin(BinOp::Pow, big("2"), big("-1")).is_err());
    assert!(eval_bigint_bin(BinOp::Shl, big("1"), big("-1")).is_err());
    assert!(eval_bigint_bin(BinOp::Shr, big("1"), big("-1")).is_err());
}

#[test]
fn plan_executes_bigint_module_ops_casts_and_unary() {
    let mut m = Module::new("plan_bigint_mod");

    let mut f = Function::new(
        "big_mod",
        &[("a", Ty::BigInt), ("b", Ty::BigInt)],
        Ty::BigInt,
    );
    let a = f.params[0];
    let b = f.params[1];
    let r = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Mod,
            lhs: a,
            rhs: b,
        },
        Ty::BigInt,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    let mut f = Function::new(
        "big_div",
        &[("a", Ty::BigInt), ("b", Ty::BigInt)],
        Ty::BigInt,
    );
    let a = f.params[0];
    let b = f.params[1];
    let r = f.emit(
        0,
        Inst::Bin {
            op: BinOp::FloorDiv,
            lhs: a,
            rhs: b,
        },
        Ty::BigInt,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    let mut f = Function::new("big_neg", &[("a", Ty::BigInt)], Ty::BigInt);
    let a = f.params[0];
    let r = f.emit(
        0,
        Inst::Un {
            op: UnOp::Neg,
            value: a,
        },
        Ty::BigInt,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    let mut f = Function::new("big_invert", &[("a", Ty::BigInt)], Ty::BigInt);
    let a = f.params[0];
    let r = f.emit(
        0,
        Inst::Un {
            op: UnOp::Invert,
            value: a,
        },
        Ty::BigInt,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    let mut f = Function::new("big_pos", &[("a", Ty::BigInt)], Ty::BigInt);
    let a = f.params[0];
    let r = f.emit(
        0,
        Inst::Un {
            op: UnOp::Pos,
            value: a,
        },
        Ty::BigInt,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    let mut f = Function::new("int_big_roundtrip", &[("x", Ty::Int)], Ty::Int);
    let x = f.params[0];
    let b1 = f.emit(
        0,
        Inst::Cast {
            value: x,
            to: Ty::BigInt,
        },
        Ty::BigInt,
    );
    let fl = f.emit(
        0,
        Inst::Cast {
            value: b1,
            to: Ty::Float64,
        },
        Ty::Float64,
    );
    let i = f.emit(
        0,
        Inst::Cast {
            value: fl,
            to: Ty::Int,
        },
        Ty::Int,
    );
    f.set_term(0, Term::Return(Some(i)));
    m.add_function(f);

    let mut f = Function::new("big_truthy", &[("a", Ty::BigInt)], Ty::Bool);
    let a = f.params[0];
    let r = f.emit(
        0,
        Inst::Cast {
            value: a,
            to: Ty::Bool,
        },
        Ty::Bool,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    let mut f = Function::new("big_to_bool_cast", &[("x", Ty::Int)], Ty::Bool);
    let x = f.params[0];
    let b1 = f.emit(
        0,
        Inst::Cast {
            value: x,
            to: Ty::BigInt,
        },
        Ty::BigInt,
    );
    let r = f.emit(
        0,
        Inst::Cast {
            value: b1,
            to: Ty::Bool,
        },
        Ty::Bool,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    let mut f = Function::new("big_cmp", &[("a", Ty::BigInt), ("b", Ty::BigInt)], Ty::Bool);
    let a = f.params[0];
    let b = f.params[1];
    let r = f.emit(
        0,
        Inst::Cmp {
            op: CmpOp::Lt,
            lhs: a,
            rhs: b,
        },
        Ty::Bool,
    );
    f.set_term(0, Term::Return(Some(r)));
    m.add_function(f);

    finish(&mut m);
    verify(&m).unwrap();

    let mut interp = Interpreter::new(&m);
    let out = interp
        .call(
            "big_mod",
            &[Value::BigInt(big("-7")), Value::BigInt(big("3"))],
        )
        .unwrap();
    assert!(
        matches!(out, Value::BigInt(ref v) if *v == big("2")),
        "got {out:?}"
    );
    let out = interp
        .call(
            "big_div",
            &[Value::BigInt(big("-7")), Value::BigInt(big("3"))],
        )
        .unwrap();
    assert!(
        matches!(out, Value::BigInt(ref v) if *v == big("-3")),
        "got {out:?}"
    );
    let out = interp
        .call("big_neg", &[Value::BigInt(big("12345678901234567890"))])
        .unwrap();
    assert!(matches!(out, Value::BigInt(ref v) if *v == big("-12345678901234567890")));
    let out = interp
        .call("big_invert", &[Value::BigInt(big("5"))])
        .unwrap();
    assert!(matches!(out, Value::BigInt(ref v) if *v == big("-6")));
    let out = interp.call("big_pos", &[Value::BigInt(big("-9"))]).unwrap();
    assert!(matches!(out, Value::BigInt(ref v) if *v == big("-9")));

    for x in [0i64, 7, -7, 1_000_000] {
        let out = interp.call("int_big_roundtrip", &[Value::Int(x)]).unwrap();
        assert!(matches!(out, Value::Int(v) if v == x), "x={x} got {out:?}");
        let out = interp.call("big_to_bool_cast", &[Value::Int(x)]).unwrap();
        assert!(matches!(out, Value::Bool(b) if b == (x != 0)));
    }
    let out = interp
        .call("big_truthy", &[Value::BigInt(big("0"))])
        .unwrap();
    assert!(matches!(out, Value::Bool(false)));
    let out = interp
        .call("big_truthy", &[Value::BigInt(big("-5"))])
        .unwrap();
    assert!(matches!(out, Value::Bool(true)));
    let out = interp
        .call(
            "big_cmp",
            &[
                Value::BigInt(big("10")),
                Value::BigInt(big("1000000000000000000000")),
            ],
        )
        .unwrap();
    assert!(matches!(out, Value::Bool(true)));
}

#[test]
fn plan_handles_recursion_and_host_calls() {
    let mut m = Module::new("plan_fib");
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

    // Host-call fallback through the `Slow` instruction path.
    let mut h = Function::new("call_host", &[("x", Ty::Int)], Ty::Int);
    let x = h.params[0];
    let y = h.emit(
        0,
        Inst::Call {
            callee: "host_double".into(),
            args: vec![x],
        },
        Ty::Int,
    );
    h.set_term(0, Term::Return(Some(y)));
    m.add_function(h);

    m.entry = Some("fib".into());
    finish(&mut m);
    // The module also declares an external host helper, which the verifier
    // intentionally rejects; the interpreter resolves it via `host_calls`.

    let mut interp = Interpreter::new(&m);
    assert!(matches!(
        interp.call("fib", &[Value::Int(10)]).unwrap(),
        Value::Int(55)
    ));
    interp
        .host_calls
        .insert("host_double".to_string(), |args: &[Value]| {
            match args.first() {
                Some(Value::Int(x)) => Ok(Value::Int(x * 2)),
                _ => Ok(Value::None),
            }
        });
    let out = interp.call("call_host", &[Value::Int(21)]).unwrap();
    assert!(matches!(out, Value::Int(42)));
    // Wrong arity errors keep the reference message.
    let err = interp.call("fib", &[]).unwrap_err();
    assert!(
        err.message.contains("expects 1 argument(s), got 0"),
        "unexpected error: {}",
        err.message
    );
    let err = interp.call("missing", &[]).unwrap_err();
    assert!(
        err.message.contains("undefined function 'missing'"),
        "{}",
        err.message
    );
}

#[test]
fn plan_reports_reference_error_messages() {
    // Division by zero through the fast binary op.
    let mut m = Module::new("plan_div_zero");
    let mut f = Function::new("main", &[], Ty::Int);
    let a = f.emit(0, Inst::Const(Const::Int(7)), Ty::Int);
    let z = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    let d = f.emit(
        0,
        Inst::Bin {
            op: BinOp::Div,
            lhs: a,
            rhs: z,
        },
        Ty::Int,
    );
    f.set_term(0, Term::Return(Some(d)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let mut interp = Interpreter::new(&m);
    let err = interp.run_entry(&[]).unwrap_err();
    assert!(
        err.message.contains("integer division by zero"),
        "{}",
        err.message
    );

    // Throwing a string value.
    let mut m = Module::new("plan_throw");
    let mut f = Function::new("main", &[], Ty::Int);
    let s = f.emit(0, Inst::Const(Const::Str("boom".into())), Ty::Str);
    f.set_term(0, Term::Throw(s));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let mut interp = Interpreter::new(&m);
    let err = interp.run_entry(&[]).unwrap_err();
    assert!(
        err.message.contains("uncaught exception: boom"),
        "{}",
        err.message
    );

    // Non-boolean condition in CondBr.
    let mut m = Module::new("plan_bad_cond");
    let mut f = Function::new("main", &[], Ty::Int);
    let c = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let t = f.add_block("t");
    let e = f.add_block("e");
    let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    f.set_term(
        0,
        Term::CondBr {
            cond: c,
            then_block: t,
            else_block: e,
        },
    );
    f.set_term(t, Term::Return(Some(zero)));
    f.set_term(e, Term::Return(Some(zero)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let mut interp = Interpreter::new(&m);
    let err = interp.run_entry(&[]).unwrap_err();
    assert!(err.message.contains("expected bool"), "{}", err.message);

    // Invalid BigInt literal fails at execution time, never panics when the
    // interpreter builds its plan.
    let mut m = Module::new("plan_bad_bigint");
    let mut f = Function::new("main", &[], Ty::BigInt);
    let b = f.emit(
        0,
        Inst::Const(Const::BigInt("not-a-number".into())),
        Ty::BigInt,
    );
    f.set_term(0, Term::Return(Some(b)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let mut interp = Interpreter::new(&m);
    assert!(interp.run_entry(&[]).is_err());
}

#[test]
fn plan_tracks_tensor_free_accounting_and_use_after_free() {
    let mut m = Module::new("plan_free_tensor");
    let mut f = Function::new("main", &[], Ty::None);
    let t = f.emit(
        0,
        Inst::TensorConst(Tensor::zeros(&[2, 2], DType::F32)),
        Ty::Tensor(TensorTy::owned(DType::F32, vec![2, 2], UDevice::Cpu)),
    );
    let _fr = f.emit(0, Inst::Free(t), Ty::None);
    f.set_term(0, Term::Return(None));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let out = interp.run_entry(&[]).unwrap();
    assert!(matches!(out, Value::None));
    assert_eq!(interp.tensors_allocated, 1);
    assert_eq!(interp.tensors_freed, 1);
    // Running again reuses the plan and counts independently per call.
    interp.run_entry(&[]).unwrap();
    assert_eq!(interp.tensors_allocated, 2);
    assert_eq!(interp.tensors_freed, 2);

    // Freeing a non-tensor changes neither counter and clears the slot.
    let mut m = Module::new("plan_free_int");
    let mut f = Function::new("main", &[], Ty::None);
    let x = f.emit(0, Inst::Const(Const::Int(3)), Ty::Int);
    let _fr = f.emit(0, Inst::Free(x), Ty::None);
    f.set_term(0, Term::Return(None));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let mut interp = Interpreter::new(&m);
    interp.run_entry(&[]).unwrap();
    assert_eq!(interp.tensors_allocated, 0);
    assert_eq!(interp.tensors_freed, 0);

    // Reading a freed value is a runtime error with the reference wording.
    let mut m = Module::new("plan_uaf");
    let mut f = Function::new("main", &[], Ty::Int);
    let x = f.emit(0, Inst::Const(Const::Int(3)), Ty::Int);
    let _fr = f.emit(0, Inst::Free(x), Ty::None);
    let y = f.emit(0, Inst::Copy(x), Ty::Int);
    f.set_term(0, Term::Return(Some(y)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    let mut interp = Interpreter::new(&m);
    let err = interp.run_entry(&[]).unwrap_err();
    assert!(
        err.message.contains("read of undefined value"),
        "{}",
        err.message
    );
}

#[test]
fn plan_phi_move_respects_direct_uses_and_shared_sources() {
    // B computes `s`; T has a phi copying `s` and also reads `s` directly.
    // The copy must clone (or otherwise preserve `s`) because the value is
    // live after the edge.
    let mut m = Module::new("plan_phi_live_direct");
    let mut f = Function::new("main", &[], Ty::Int);
    let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let b = f.add_block("b");
    let t = f.add_block("t");
    f.set_term(0, Term::Br(b));
    let s = f.emit(
        b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: one,
            rhs: one,
        },
        Ty::Int,
    );
    f.set_term(b, Term::Br(t));
    let p = f.emit(t, Inst::Phi(vec![]), Ty::Int);
    f.values[p as usize].inst = Inst::Phi(vec![(b, s)]);
    let direct = f.emit(
        t,
        Inst::Bin {
            op: BinOp::Add,
            lhs: s,
            rhs: one,
        },
        Ty::Int,
    );
    let total = f.emit(
        t,
        Inst::Bin {
            op: BinOp::Add,
            lhs: p,
            rhs: direct,
        },
        Ty::Int,
    );
    f.set_term(t, Term::Return(Some(total)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let out = interp.run_entry(&[]).unwrap();
    assert!(matches!(out, Value::Int(5)), "got {out:?}");

    // Two phis read the same source on one edge: the first copy must clone,
    // only the last copy may move.
    let mut m = Module::new("plan_phi_shared_source");
    let mut f = Function::new("main", &[], Ty::Int);
    let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let three = f.emit(0, Inst::Const(Const::Int(3)), Ty::Int);
    let b = f.add_block("b");
    let t = f.add_block("t");
    f.set_term(0, Term::Br(b));
    let s = f.emit(
        b,
        Inst::Bin {
            op: BinOp::Add,
            lhs: one,
            rhs: three,
        },
        Ty::Int,
    );
    f.set_term(b, Term::Br(t));
    let p = f.emit(t, Inst::Phi(vec![]), Ty::Int);
    let q = f.emit(t, Inst::Phi(vec![]), Ty::Int);
    f.values[p as usize].inst = Inst::Phi(vec![(b, s)]);
    f.values[q as usize].inst = Inst::Phi(vec![(b, s)]);
    let total = f.emit(
        t,
        Inst::Bin {
            op: BinOp::Add,
            lhs: p,
            rhs: q,
        },
        Ty::Int,
    );
    f.set_term(t, Term::Return(Some(total)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let out = interp.run_entry(&[]).unwrap();
    assert!(matches!(out, Value::Int(8)), "got {out:?}");
}

#[test]
fn plan_phi_moves_preserve_bigint_loop_and_simultaneous_swap() {
    // Factorial 50! exercises loop-carried BigInt phi moves for 50 iterations.
    let mut m = Module::new("plan_fact_move");
    let mut f = Function::new("main", &[], Ty::BigInt);
    let n = f.emit(0, Inst::Const(Const::Int(50)), Ty::Int);
    let one_i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let one_big = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
    let c0 = f.emit(
        0,
        Inst::Cmp {
            op: CmpOp::LtE,
            lhs: one_i,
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
    f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
    f.values[acc_phi as usize].inst = Inst::Phi(vec![(0, one_big), (loop_b, next_acc)]);
    let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::BigInt);
    f.values[res as usize].inst = Inst::Phi(vec![(0, one_big), (loop_b, next_acc)]);
    f.set_term(exit_b, Term::Return(Some(res)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let out = interp.run_entry(&[]).unwrap();
    let Value::BigInt(v) = out else {
        panic!("expected BigInt, got {out:?}");
    };
    assert_eq!(
        v.to_string(),
        "30414093201713378043612608166064768844377641568960512000000000000"
    );

    // Simultaneous BigInt rotation: (a, b) <- (b, a*b) over six iterations.
    let mut m = Module::new("plan_bigint_simultaneous");
    let mut f = Function::new("main", &[], Ty::BigInt);
    let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
    let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
    let six = f.emit(0, Inst::Const(Const::Int(6)), Ty::Int);
    let a0 = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
    let b0 = f.emit(0, Inst::Const(Const::BigInt("2".into())), Ty::BigInt);
    let loop_b = f.add_block("loop");
    let exit_b = f.add_block("exit");
    f.set_term(0, Term::Br(loop_b));
    let a_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
    let b_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
    let n_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
    let prod = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Mul,
            lhs: a_phi,
            rhs: b_phi,
        },
        Ty::BigInt,
    );
    let next_n = f.emit(
        loop_b,
        Inst::Bin {
            op: BinOp::Sub,
            lhs: n_phi,
            rhs: one,
        },
        Ty::Int,
    );
    let cond = f.emit(
        loop_b,
        Inst::Cmp {
            op: CmpOp::Gt,
            lhs: next_n,
            rhs: zero,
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
    // New a = old b, new b = old a * old b; old a and old b are both still
    // read by the product and the cross-copy, so simultaneous buffering and
    // mixed clone/move decisions must both be correct.
    f.values[a_phi as usize].inst = Inst::Phi(vec![(0, a0), (loop_b, b_phi)]);
    f.values[b_phi as usize].inst = Inst::Phi(vec![(0, b0), (loop_b, prod)]);
    f.values[n_phi as usize].inst = Inst::Phi(vec![(0, six), (loop_b, next_n)]);
    f.set_term(exit_b, Term::Return(Some(b_phi)));
    m.add_function(f);
    m.entry = Some("main".into());
    finish(&mut m);
    verify(&m).unwrap();
    let mut interp = Interpreter::new(&m);
    let out = interp.run_entry(&[]).unwrap();
    let Value::BigInt(v) = out else {
        panic!("expected BigInt, got {out:?}");
    };
    // After five back-edge rotations the b sequence is 2, 2, 4, 8, 32, 256.
    assert_eq!(v.to_string(), "256");
}
