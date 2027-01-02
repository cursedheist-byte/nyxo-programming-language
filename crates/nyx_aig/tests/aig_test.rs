use nyx_aig::*;
use nyx_json::Json;
use nyx_tensor::{allclose, detect_cpu, DType, Device, Tensor};

fn f32t(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_slice_f32(shape, data).unwrap()
}
fn f64t(shape: &[usize], data: &[f64]) -> Tensor {
    Tensor::from_slice_f64(shape, data).unwrap()
}
fn i64t(shape: &[usize], data: &[i64]) -> Tensor {
    Tensor::from_slice_i64(shape, data).unwrap()
}
fn scalar_f32(v: f32) -> Tensor {
    Tensor::scalar(v as f64, DType::F32)
}
fn scalar_f64(v: f64) -> Tensor {
    Tensor::scalar(v, DType::F64)
}

fn assert_close(a: &Tensor, b: &Tensor, rtol: f64, atol: f64) {
    assert_eq!(a.shape(), b.shape(), "shape mismatch");
    assert_eq!(a.dtype(), b.dtype(), "dtype mismatch");
    let (ok, diff) = allclose(a, b, rtol, atol).unwrap();
    assert!(
        ok,
        "tensors differ: max abs diff {}\nleft:  {:?}\nright: {:?}",
        diff,
        a.to_vec_f64(),
        b.to_vec_f64()
    );
}

fn assert_bit_equal(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    assert_eq!(a.to_raw_bytes(), b.to_raw_bytes(), "raw bytes differ");
}

/// A small dense matrix with deterministic pseudo-random values.
fn seeded(shape: &[usize], seed: u64) -> Tensor {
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
        data.push((u * 2.0 - 1.0) as f32);
    }
    Tensor::from_slice_f32(shape, &data).unwrap()
}

// ---------------------------------------------------------------------------
// IR, shape inference and validation
// ---------------------------------------------------------------------------

#[test]
fn shape_and_dtype_inference_matches_tensor_semantics() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let y = g.input("y", &[3], DType::F32).unwrap();
    let add = g.add_op(x, y).unwrap();
    assert_eq!(g.node(add).unwrap().shape, vec![2, 3]);
    assert_eq!(g.node(add).unwrap().dtype, DType::F32);

    let w = g.constant(seeded(&[3, 4], 7));
    let mm = g.matmul(x, w).unwrap();
    assert_eq!(g.node(mm).unwrap().shape, vec![2, 4]);

    // 1-D x 1-D -> scalar, 2-D x 1-D -> 1-D, batched broadcast.
    let v = g.input("v", &[4], DType::F32).unwrap();
    let mv = g.matmul(mm, v).unwrap();
    assert_eq!(g.node(mv).unwrap().shape, vec![2]);
    let d = g.matmul(v, v).unwrap();
    assert_eq!(g.node(d).unwrap().shape, Vec::<usize>::new());
    let a3 = g.input("a3", &[2, 2, 3], DType::F32).unwrap();
    let b2 = g.input("b2", &[3, 5], DType::F32).unwrap();
    let bmm = g.matmul(a3, b2).unwrap();
    assert_eq!(g.node(bmm).unwrap().shape, vec![2, 2, 5]);

    // Dtype promotion rules.
    let xi = g.input("xi", &[2], DType::I64).unwrap();
    let div = g.div_op(xi, xi).unwrap();
    assert_eq!(g.node(div).unwrap().dtype, DType::F64);
    let pow = g.binary(ElemBinary::Pow, xi, xi).unwrap();
    assert_eq!(g.node(pow).unwrap().dtype, DType::F64);
    let add_i = g.add_op(xi, xi).unwrap();
    assert_eq!(g.node(add_i).unwrap().dtype, DType::I64);
    let xf64 = g.input("xf64", &[1], DType::F64).unwrap();
    let mixed = g.add_op(add, xf64).unwrap();
    assert_eq!(g.node(mixed).unwrap().dtype, DType::F64);
    assert_eq!(g.node(mixed).unwrap().shape, vec![2, 3]);

    // Reductions.
    let r = g.reduce(ReduceOp::Sum, x, 1, true).unwrap();
    assert_eq!(g.node(r).unwrap().shape, vec![2, 1]);
    let r2 = g.reduce(ReduceOp::Mean, x, 0, false).unwrap();
    assert_eq!(g.node(r2).unwrap().shape, vec![3]);
    let ra = g.reduce_all(ReduceOp::Sum, x).unwrap();
    assert_eq!(g.node(ra).unwrap().shape, Vec::<usize>::new());
    let rai = g.reduce_all(ReduceOp::Max, xi).unwrap();
    assert_eq!(g.node(rai).unwrap().dtype, DType::F64);

    // Normalisation validates the input tail.
    let wl = g.input("wl", &[3], DType::F32).unwrap();
    let bl = g.input("bl", &[3], DType::F32).unwrap();
    let ln = g.layer_norm(x, Some(wl), Some(bl), &[3], 1e-5).unwrap();
    assert_eq!(g.node(ln).unwrap().shape, vec![2, 3]);
    assert!(g.layer_norm(x, None, None, &[2], 1e-5).is_err());
    assert!(g.layer_norm(x, None, None, &[3], f64::NAN).is_err());
    assert!(g.layer_norm(x, None, None, &[3], -1.0).is_err());

    let rms = g.rms_norm(x, Some(wl), &[3], 1e-6).unwrap();
    assert_eq!(g.node(rms).unwrap().shape, vec![2, 3]);

    // Embedding.
    let emb_w = g.input("emb_w", &[10, 4], DType::F32).unwrap();
    let ids = g.input("ids", &[2, 2], DType::I64).unwrap();
    let emb = g.embedding(emb_w, ids).unwrap();
    assert_eq!(g.node(emb).unwrap().shape, vec![2, 2, 4]);
    assert_eq!(g.node(emb).unwrap().dtype, DType::F32);

    // Shape ops.
    let rs = g.reshape(x, &[3, 2]).unwrap();
    assert_eq!(g.node(rs).unwrap().shape, vec![3, 2]);
    let tr = g.transpose(x, 0, 1).unwrap();
    assert_eq!(g.node(tr).unwrap().shape, vec![3, 2]);
    let pm = g.permute(a3, &[2, 0, 1]).unwrap();
    assert_eq!(g.node(pm).unwrap().shape, vec![3, 2, 2]);
    let fl = g.flatten(a3).unwrap();
    assert_eq!(g.node(fl).unwrap().shape, vec![12]);
    let bc = g.broadcast_to(y, &[2, 3]).unwrap();
    assert_eq!(g.node(bc).unwrap().shape, vec![2, 3]);
    let cc = g.concat(&[x, x], 0).unwrap();
    assert_eq!(g.node(cc).unwrap().shape, vec![4, 3]);

    // Softmax keeps shape and promotes integers to F32.
    let sm = g.softmax(xi, 0).unwrap();
    assert_eq!(g.node(sm).unwrap().dtype, DType::F32);
    assert_eq!(g.node(sm).unwrap().shape, vec![2]);

    // Error cases.
    assert!(g.matmul(x, v).is_err(), "inner dims 3 vs 4 must fail");
    assert!(g.reshape(x, &[4, 2]).is_err());
    assert!(g.broadcast_to(x, &[3, 2]).is_err());
    assert!(g.reshape(x, &[2, 3]).is_ok());
    assert!(matches!(
        g.input("x", &[1], DType::F32),
        Err(AigError::Invalid(_))
    ));
    assert!(g.transpose(x, 0, 5).is_err());
    assert!(g.permute(x, &[0, 0]).is_err());
    assert!(g.concat(&[x, a3], 0).is_err());
    assert!(g.reduce(ReduceOp::Sum, x, 4, false).is_err());
    let s0 = g.input("s0", &[], DType::F32).unwrap();
    assert!(g.softmax(s0, 0).is_err());
    assert!(g.add(Op::ReduceAll(ReduceOp::Sum), &[999]).is_err());
    assert!(g.add(Op::Input { name: "raw".into() }, &[]).is_err());
    // Embedding weight must be at least 2-D.
    let w1 = g.input("w1d", &[4], DType::F32).unwrap();
    assert!(g.embedding(w1, ids).is_err());
}

#[test]
fn validate_detects_tampering_and_requires_outputs() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F32).unwrap();
    let two = g.constant(scalar_f32(2.0));
    let y = g.mul_op(x, two).unwrap();
    assert!(g.validate().is_err(), "no outputs yet");
    g.set_outputs(&[y]).unwrap();
    g.validate().unwrap();

    // Tampered stored shape is detected.
    let mut bad = g.clone();
    bad.node_mut(y).unwrap().shape = vec![4];
    assert!(matches!(bad.validate(), Err(AigError::Invalid(_))));

    // Out-of-order edge is detected.
    let mut bad2 = g.clone();
    bad2.node_mut(x).unwrap().inputs = vec![y];
    assert!(bad2.validate().is_err());

    // Missing output id.
    let mut bad3 = g.clone();
    bad3.outputs = vec![999];
    assert!(bad3.validate().is_err());
    assert!(matches!(g.set_outputs(&[]), Err(AigError::Invalid(_))));

    // Graph Display mentions nodes and outputs.
    let text = format!("{}", g);
    assert!(text.contains("mul") && text.contains("Graph"));
}

// ---------------------------------------------------------------------------
// Execution against direct tensor composition
// ---------------------------------------------------------------------------

#[test]
fn execution_matches_direct_tensor_composition() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.constant(seeded(&[3, 4], 11));
    let b = g.constant(f32t(&[4], &[0.1, -0.2, 0.3, -0.4]));
    let mm = g.matmul(x, w).unwrap();
    let biased = g.add_op(mm, b).unwrap();
    let act = g.unary(ElemUnary::Gelu, biased).unwrap();
    let sm = g.softmax(act, 1).unwrap();
    let row = g.reduce(ReduceOp::Sum, sm, 1, true).unwrap();
    let norm = g.layer_norm(act, None, None, &[4], 1e-5).unwrap();
    let tr = g.transpose(act, 0, 1).unwrap();
    let flat = g.flatten(tr).unwrap();
    g.set_outputs(&[sm, row, norm, flat]).unwrap();

    let xv = f32t(&[2, 3], &[0.5, -1.0, 2.0, 1.5, 0.25, -0.75]);
    let outs = run_graph(&g, &[xv.clone()]).unwrap();

    // Reference with nyx_tensor directly.
    let mm_ref = nyx_tensor::matmul(&xv, &seeded(&[3, 4], 11)).unwrap();
    let bias_ref = f32t(&[4], &[0.1, -0.2, 0.3, -0.4]);
    let biased_ref = nyx_tensor::add(&mm_ref, &bias_ref).unwrap();
    let act_ref = nyx_tensor::gelu(&biased_ref, false).unwrap();
    let sm_ref = nyx_tensor::softmax(&act_ref, 1).unwrap();
    let row_ref = nyx_tensor::sum_axis(&sm_ref, 1, true).unwrap();
    let norm_ref = nyx_tensor::layer_norm(&act_ref, &[4], None, None, 1e-5).unwrap();
    let tr_ref = act_ref.transpose(0, 1).unwrap();
    let flat_ref = tr_ref.reshape(&[8]).unwrap();

    assert_eq!(outs.len(), 4);
    assert_bit_equal(&outs[0], &sm_ref);
    assert_bit_equal(&outs[1], &row_ref);
    assert_bit_equal(&outs[2], &norm_ref);
    assert_bit_equal(&outs[3], &flat_ref);
    // Softmax rows sum to one.
    for v in outs[1].to_vec_f64() {
        assert!((v - 1.0).abs() < 1e-5);
    }
}

#[test]
fn execution_input_validation_is_explicit() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F32).unwrap();
    let y = g.unary(ElemUnary::Relu, x).unwrap();
    g.set_outputs(&[y]).unwrap();

    // Wrong count.
    match run_graph(&g, &[]) {
        Err(AigError::InputMismatch(m)) => assert!(m.contains("expects 1 input")),
        other => panic!("unexpected {:?}", other),
    }
    // Wrong shape.
    let bad_shape = f32t(&[4], &[1.0, 2.0, 3.0, 4.0]);
    match run_graph(&g, &[bad_shape]) {
        Err(AigError::InputMismatch(m)) => assert!(m.contains("'x'") && m.contains("[2, 2]")),
        other => panic!("unexpected {:?}", other),
    }
    // Wrong dtype.
    let bad_dtype = f64t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    match run_graph(&g, &[bad_dtype]) {
        Err(AigError::InputMismatch(m)) => {
            assert!(
                m.contains(DType::F32.name()) && m.contains(DType::F64.name()),
                "{}",
                m
            )
        }
        other => panic!("unexpected {:?}", other),
    }
    // Correct input works and missing input node executed directly errors.
    let ok = f32t(&[2, 2], &[-1.0, 2.0, -3.0, 4.0]);
    let outs = run_graph(&g, &[ok]).unwrap();
    assert_eq!(outs[0].to_vec_f64(), vec![0.0, 2.0, 0.0, 4.0]);
    assert!(matches!(
        run_node(&Op::Input { name: "x".into() }, &[], &[2, 2], DType::F32),
        Err(AigError::MissingInput(_))
    ));
}

// ---------------------------------------------------------------------------
// Constant folding and simplification
// ---------------------------------------------------------------------------

#[test]
fn constant_folding_evaluates_constant_subgraphs() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let a = g.constant(f32t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let b = g.constant(f32t(&[2, 3], &[0.5, -1.0, 2.0, 0.25, 1.5, -2.0]));
    let sum = g.add_op(a, b).unwrap();
    let sq = g.scalar(ScalarOp::Mul, sum, 2.0).unwrap();
    let y = g.mul_op(x, sq).unwrap();
    let bt = g.transpose(b, 0, 1).unwrap();
    let all_const = g.matmul(a, bt).unwrap();
    g.set_outputs(&[y, all_const]).unwrap();

    let before = run_graph(&g, &[f32t(&[2, 3], &[1.0; 6])]).unwrap();
    let mut g2 = g.clone();
    let folded = fold_constants(&mut g2);
    // sum, sq, transpose(b), matmul all fold.
    assert!(folded >= 4, "folded {}", folded);
    assert!(matches!(g2.node(sq).unwrap().op, Op::Const(_)));
    assert!(matches!(g2.node(all_const).unwrap().op, Op::Const(_)));
    assert!(g2.node(sq).unwrap().inputs.is_empty());
    assert!(matches!(
        g2.node(y).unwrap().op,
        Op::Binary(ElemBinary::Mul)
    ));
    let after = run_graph(&g2, &[f32t(&[2, 3], &[1.0; 6])]).unwrap();
    // Non-fused arithmetic folds identically: compare bit patterns.
    for (b, a) in before.iter().zip(after.iter()) {
        assert_bit_equal(b, a);
    }
    // The folded constant holds the exact expected values: (a+b)*2.
    let folded_sq = match &g2.node(sq).unwrap().op {
        Op::Const(t) => t.clone(),
        _ => unreachable!(),
    };
    assert_eq!(folded_sq.to_vec_f64(), vec![3.0, 2.0, 10.0, 8.5, 13.0, 8.0]);
    // The all-constant output is fully materialised.
    if let Op::Const(t) = &g2.node(all_const).unwrap().op {
        let expected = nyx_tensor::matmul(
            &f32t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            &f32t(&[3, 2], &[0.5, 0.25, -1.0, 1.5, 2.0, -2.0]),
        )
        .unwrap();
        assert_bit_equal(t, &expected);
    } else {
        panic!("all-constant matmul did not fold");
    }
}

#[test]
fn constant_only_graph_folds_to_single_constant() {
    let mut g = Graph::new();
    let a = g.constant(i64t(&[2, 2], &[1, 2, 3, 4]));
    let b = g.constant(i64t(&[2, 2], &[10, 20, 30, 40]));
    let c = g.add_op(a, b).unwrap();
    let d = g.reduce(ReduceOp::Sum, c, 0, false).unwrap();
    g.set_outputs(&[d]).unwrap();
    let report = optimize(&mut g);
    assert!(report.passes.folded >= 2);
    assert_eq!(g.len(), 1);
    assert!(matches!(g.node(d).unwrap().op, Op::Const(_)));
    let outs = run_graph(&g, &[]).unwrap();
    assert_eq!(outs[0].to_vec_i64(), vec![44, 66]);
    assert_eq!(outs[0].dtype(), DType::I64);
}

#[test]
fn algebraic_simplification_applies_exact_identities() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F32).unwrap();
    let z = g.constant(scalar_f32(0.0));
    let one = g.constant(scalar_f32(1.0));
    let add0 = g.add_op(x, z).unwrap();
    let sub0 = g.binary(ElemBinary::Sub, add0, z).unwrap();
    let mul1 = g.binary(ElemBinary::Mul, one, sub0).unwrap();
    let div1 = g.div_op(mul1, one).unwrap();
    let pow1 = g.binary(ElemBinary::Pow, div1, one).unwrap();
    let rs = g.reshape(pow1, &[2, 2]).unwrap();
    let tr_id = g.transpose(rs, 1, 1).unwrap();
    let tr_once = g.transpose(tr_id, 0, 1).unwrap();
    let tr2 = g.transpose(tr_once, 1, 0).unwrap();
    let perm_id = g.permute(tr2, &[0, 1]).unwrap();
    let perm_swap = g.permute(perm_id, &[1, 0]).unwrap();
    let perm_compose = g.permute(perm_swap, &[1, 0]).unwrap();
    let perm_flat = g.reshape(perm_compose, &[4]).unwrap();
    let fl = g.flatten(perm_flat).unwrap();
    let bc = g.broadcast_to(fl, &[4]).unwrap();
    let cat = g.concat(&[bc], 0).unwrap();
    let s0 = g.scalar(ScalarOp::Add, cat, 0.0).unwrap();
    let s1 = g.scalar(ScalarOp::Mul, s0, 1.0).unwrap();
    g.set_outputs(&[s1]).unwrap();

    let before = run_graph(&g, &[f32t(&[2, 2], &[1.5, -2.0, 3.25, 4.0])]).unwrap();
    assert!(g.len() > 10);
    let report = optimize(&mut g);
    g.validate().unwrap();
    let after = run_graph(&g, &[f32t(&[2, 2], &[1.5, -2.0, 3.25, 4.0])]).unwrap();
    assert_bit_equal(&before[0], &after[0]);
    assert!(report.passes.simplified >= 10, "report: {:?}", report);
    assert!(report.nodes_after <= 2, "graph: {}", g);
    // Everything cancels except the final reshape from [2, 2] to [4].
    let out_id = g.outputs()[0];
    let out_node = g.node(out_id).unwrap();
    assert!(matches!(out_node.op, Op::Reshape(_)), "graph: {}", g);
    assert_eq!(out_node.shape, vec![4]);
    assert_eq!(out_node.inputs, vec![x]);
}

#[test]
fn simplification_preserves_nan_and_dtype_semantics() {
    // x * 0 is NOT simplified: NaN * 0 must stay NaN.
    let mut g = Graph::new();
    let x = g.input("x", &[2], DType::F32).unwrap();
    let z = g.constant(scalar_f32(0.0));
    let m = g.mul_op(x, z).unwrap();
    g.set_outputs(&[m]).unwrap();
    let mut opt = g.clone();
    let rep = optimize(&mut opt);
    assert_eq!(rep.passes.simplified, 0);
    let nan_input = f32t(&[2], &[f32::NAN, 1.0]);
    let before = run_graph(&g, &[nan_input.clone()]).unwrap();
    let after = run_graph(&opt, &[nan_input]).unwrap();
    assert!(before[0].to_vec_f64()[0].is_nan());
    assert!(after[0].to_vec_f64()[0].is_nan());
    assert_eq!(after[0].to_vec_f64()[1], 0.0);

    // x ** 0 folds to ones even for NaN / infinity inputs.
    let mut g2 = Graph::new();
    let x2 = g2.input("x", &[3], DType::F32).unwrap();
    let zero = g2.constant(scalar_f32(0.0));
    let p = g2.binary(ElemBinary::Pow, x2, zero).unwrap();
    g2.set_outputs(&[p]).unwrap();
    let rep = optimize(&mut g2);
    assert!(rep.passes.folded >= 1 || rep.passes.simplified >= 1);
    assert!(matches!(g2.node(p).unwrap().op, Op::Const(_)));
    // The unused input was eliminated along with x ** 0.
    assert!(g2.input_ids().is_empty());
    let outs = run_graph(&g2, &[]).unwrap();
    assert_eq!(outs[0].to_vec_f64(), vec![1.0, 1.0, 1.0]);

    // x + 0 (F64) on an F32 input changes the dtype to F64 and must not be
    // redirected to the F32 input.
    let mut g3 = Graph::new();
    let x3 = g3.input("x", &[2], DType::F32).unwrap();
    let z64 = g3.constant(scalar_f64(0.0));
    let a = g3.add_op(x3, z64).unwrap();
    g3.set_outputs(&[a]).unwrap();
    let rep = optimize(&mut g3);
    assert_eq!(rep.passes.simplified, 0);
    assert_eq!(g3.node(a).unwrap().dtype, DType::F64);
    let outs = run_graph(&g3, &[f32t(&[2], &[1.5, -2.5])]).unwrap();
    assert_eq!(outs[0].dtype(), DType::F64);
    assert_eq!(outs[0].to_vec_f64(), vec![1.5, -2.5]);
}

// ---------------------------------------------------------------------------
// CSE, fusion, DCE and the full pipeline
// ---------------------------------------------------------------------------

#[test]
fn cse_merges_identical_pure_subexpressions() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F64).unwrap();
    let w = g.constant(seeded(&[3, 3], 3).cast(DType::F64));
    let m1 = g.matmul(x, w).unwrap();
    let m2 = g.matmul(x, w).unwrap();
    let a1 = g.unary(ElemUnary::Relu, m1).unwrap();
    let a2 = g.unary(ElemUnary::Relu, m2).unwrap();
    let sum = g.add_op(a1, a2).unwrap();
    g.set_outputs(&[sum]).unwrap();

    let before = run_graph(&g, &[f64t(&[2, 3], &[1.0, -1.0, 0.5, 2.0, 0.25, -0.75])]).unwrap();
    let c = cse(&mut g);
    assert_eq!(c, 2, "duplicate matmul and relu are merged");
    g.validate().unwrap();
    let after = run_graph(&g, &[f64t(&[2, 3], &[1.0, -1.0, 0.5, 2.0, 0.25, -0.75])]).unwrap();
    assert_bit_equal(&before[0], &after[0]);
    // The sum now consumes the same node twice.
    let inputs = &g.node(sum).unwrap().inputs;
    assert_eq!(inputs[0], inputs[1]);

    // Constant nodes are never merged by CSE, distinct ops are kept.
    let mut g2 = Graph::new();
    let x2 = g2.input("x", &[2], DType::F32).unwrap();
    let k1 = g2.constant(scalar_f32(2.0));
    let k2 = g2.constant(scalar_f32(2.0));
    let a = g2.mul_op(x2, k1).unwrap();
    let b = g2.mul_op(x2, k2).unwrap();
    let s = g2.add_op(a, b).unwrap();
    g2.set_outputs(&[s]).unwrap();
    assert_eq!(cse(&mut g2), 0);
}

#[test]
fn elementwise_fusion_merges_single_use_chains() {
    let mut g = Graph::new();
    let x = g.input("x", &[4, 8], DType::F32).unwrap();
    let w = g.constant(seeded(&[8, 6], 5));
    let b = g.constant(seeded(&[6], 6));
    let c = g.constant(seeded(&[6], 8));
    let mm = g.matmul(x, w).unwrap();
    let a = g.add_op(mm, b).unwrap();
    let r = g.unary(ElemUnary::Relu, a).unwrap();
    let m = g.mul_op(r, c).unwrap();
    let s = g.unary(ElemUnary::Tanh, m).unwrap();
    let y = g.scalar(ScalarOp::Add, s, 1.0).unwrap();
    let z = g.unary(ElemUnary::Sigmoid, y).unwrap();
    g.set_outputs(&[z]).unwrap();

    let xv = seeded(&[4, 8], 42);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    assert_eq!(g.len(), 11);

    let mut g2 = g.clone();
    let removed = fuse_elementwise(&mut g2);
    assert_eq!(removed, 5, "a, r, m, s, y are absorbed into z");
    g2.validate().unwrap();
    // x, w, b, c, mm and the fused output z remain.
    assert_eq!(g2.len(), 6);
    let z_node = g2.node(z).unwrap();
    assert!(matches!(z_node.op, Op::FusedElem(_)));
    assert_eq!(z_node.inputs, vec![mm, b, c]);

    // The rest of the pipeline keeps the fused node intact.
    let report = optimize(&mut g2);
    g2.validate().unwrap();
    assert_eq!(report.fused_groups, 1);
    assert_eq!(report.passes.fused, 0, "already fused");
    let after = run_graph(&g2, &[xv.clone()]).unwrap();
    assert_close(&before[0], &after[0], 1e-4, 1e-5);

    // Cross-check against direct nyx_tensor composition.
    let mm_ref = nyx_tensor::matmul(&xv, &seeded(&[8, 6], 5)).unwrap();
    let a_ref = nyx_tensor::add(&mm_ref, &seeded(&[6], 6)).unwrap();
    let r_ref = nyx_tensor::relu(&a_ref).unwrap();
    let m_ref = nyx_tensor::mul(&r_ref, &seeded(&[6], 8)).unwrap();
    let s_ref = nyx_tensor::tanh(&m_ref).unwrap();
    let y_ref = nyx_tensor::add_scalar(&s_ref, 1.0).unwrap();
    let z_ref = nyx_tensor::sigmoid(&y_ref).unwrap();
    assert_close(&after[0], &z_ref, 1e-4, 1e-5);
}

#[test]
fn fusion_respects_fan_out_and_outputs() {
    // Fan-out: h is used twice by mul, so it must stay materialised.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let b = g.constant(seeded(&[3], 21));
    let a = g.add_op(x, b).unwrap();
    let h = g.unary(ElemUnary::Relu, a).unwrap();
    let y = g.mul_op(h, h).unwrap();
    g.set_outputs(&[y]).unwrap();
    let mut g2 = g.clone();
    let removed = fuse_elementwise(&mut g2);
    assert_eq!(
        removed, 1,
        "add is absorbed into h; h is not absorbed into mul"
    );
    g2.validate().unwrap();
    assert!(matches!(g2.node(h).unwrap().op, Op::FusedElem(_)));
    assert!(matches!(
        g2.node(y).unwrap().op,
        Op::Binary(ElemBinary::Mul)
    ));
    assert_eq!(g2.node(y).unwrap().inputs, vec![h, h]);
    let xv = seeded(&[2, 3], 99);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    let after = run_graph(&g2, &[xv]).unwrap();
    assert_close(&before[0], &after[0], 1e-5, 1e-6);

    // A node that is also a graph output is not absorbed into its consumer.
    let mut g3 = Graph::new();
    let x3 = g3.input("x", &[3], DType::F32).unwrap();
    let r = g3.unary(ElemUnary::Sigmoid, x3).unwrap();
    let y3 = g3.unary(ElemUnary::Tanh, r).unwrap();
    g3.set_outputs(&[r, y3]).unwrap();
    let mut g4 = g3.clone();
    assert_eq!(fuse_elementwise(&mut g4), 0);
    assert!(matches!(
        g4.node(r).unwrap().op,
        Op::Unary(ElemUnary::Sigmoid)
    ));
    g4.validate().unwrap();

    // Non-floating elementwise chains are not fused.
    let mut gi = Graph::new();
    let xi = gi.input("x", &[3], DType::I64).unwrap();
    let one = gi.constant(i64t(&[], &[1]));
    let a1 = gi.add_op(xi, one).unwrap();
    let a2 = gi.add_op(a1, one).unwrap();
    gi.set_outputs(&[a2]).unwrap();
    assert_eq!(fuse_elementwise(&mut gi), 0);
}

#[test]
fn fusion_supports_broadcasting_and_clip() {
    let mut g = Graph::new();
    let _x = g.input("x", &[2, 3], DType::F64).unwrap();
    let scale = g.input("scale", &[2, 1], DType::F64).unwrap();
    let bias = g.constant(f64t(&[3], &[0.25, -0.5, 1.0]));
    let cat = g.constant(seeded(&[2, 3], 17).cast(DType::F64)); // second leaf
    let m = g.mul_op(cat, scale).unwrap();
    let a = g.add_op(m, bias).unwrap();
    let clipped = g.clip(a, -0.75, 0.75).unwrap();
    let y = g.unary(ElemUnary::Silu, clipped).unwrap();
    g.set_outputs(&[y]).unwrap();

    let xv = seeded(&[2, 3], 31).cast(DType::F64);
    let sv = f64t(&[2, 1], &[1.5, -0.5]);
    let before = run_graph(&g, &[xv.clone(), sv.clone()]).unwrap();

    let mut g2 = g.clone();
    let removed = fuse_elementwise(&mut g2);
    assert!(removed >= 3, "removed {}", removed);
    g2.validate().unwrap();
    let y_node = g2.node(y).unwrap();
    assert!(matches!(y_node.op, Op::FusedElem(_)));
    // Leaf shapes differ: [2,3] scale [2,1] bias [3].
    let leaf_shapes: Vec<Vec<usize>> = y_node
        .inputs
        .iter()
        .map(|&i| g2.node(i).unwrap().shape.clone())
        .collect();
    assert!(leaf_shapes.contains(&vec![2, 1]));
    assert!(leaf_shapes.contains(&vec![3]));
    let after = run_graph(&g2, &[xv.clone(), sv.clone()]).unwrap();
    assert_close(&before[0], &after[0], 1e-12, 1e-12);

    // Reference via nyx_tensor.
    let cat_ref = seeded(&[2, 3], 17).cast(DType::F64);
    let m_ref = nyx_tensor::mul(&cat_ref, &sv).unwrap();
    let a_ref = nyx_tensor::add(&m_ref, &f64t(&[3], &[0.25, -0.5, 1.0])).unwrap();
    let c_ref = nyx_tensor::clamp(&a_ref, -0.75, 0.75).unwrap();
    let y_ref = nyx_tensor::silu(&c_ref).unwrap();
    assert_close(&after[0], &y_ref, 1e-12, 1e-12);
}

#[test]
fn fused_runs_to_fixed_point_and_is_idempotent() {
    let mut g = Graph::new();
    let x = g.input("x", &[4, 8], DType::F32).unwrap();
    let w = g.constant(seeded(&[8, 8], 1));
    let b = g.constant(seeded(&[8], 2));
    let mm = g.matmul(x, w).unwrap();
    let a = g.add_op(mm, b).unwrap();
    let r = g.unary(ElemUnary::Relu, a).unwrap();
    let sq = g.unary(ElemUnary::Sqrt, r).unwrap();
    let s = g.mul_op(sq, r).unwrap();
    let t = g.scalar(ScalarOp::Mul, s, 0.5).unwrap();
    g.set_outputs(&[t]).unwrap();

    let xv = seeded(&[4, 8], 77);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    let rep1 = optimize(&mut g);
    g.validate().unwrap();
    assert!(rep1.fused_groups == 1);
    assert!(rep1.nodes_after < rep1.nodes_before);
    let snap = g.clone();
    let rep2 = optimize(&mut g);
    assert_eq!(
        rep2.total_changes(),
        0,
        "second optimize must be a no-op: {:?}",
        rep2
    );
    assert_eq!(graph_to_json(&snap), graph_to_json(&g));
    let after = run_graph(&g, &[xv]).unwrap();
    assert_close(&before[0], &after[0], 1e-4, 1e-5);
}

#[test]
fn dead_code_elimination_removes_unused_branches() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F32).unwrap();
    let dead_a = g.unary(ElemUnary::Relu, x).unwrap();
    let _dead_b = g.scalar(ScalarOp::Mul, dead_a, 3.0).unwrap();
    let live = g.unary(ElemUnary::Neg, x).unwrap();
    let y = g.unary(ElemUnary::Exp, x).unwrap(); // not used
    let _ = y;
    let xy = g.unary(ElemUnary::Neg, live).unwrap();
    g.set_outputs(&[xy]).unwrap();
    let removed = eliminate_dead(&mut g);
    assert_eq!(removed, 3, "dead_a, dead_b and exp(x) are removed");
    g.validate().unwrap();
    let outs = run_graph(&g, &[f32t(&[2, 2], &[1.0, -2.0, 3.0, -4.0])]).unwrap();
    assert_eq!(outs[0].to_vec_f64(), vec![1.0, -2.0, 3.0, -4.0]);
    // x is still live.
    assert!(g.node(x).is_some());
}

#[test]
fn optimize_mlp_end_to_end() {
    for dtype in [DType::F32, DType::F64] {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 4], dtype).unwrap();
        let w1 = g.constant(seeded(&[4, 5], 10).cast(dtype));
        let b1 = g.constant(seeded(&[5], 11).cast(dtype));
        let w2 = g.constant(seeded(&[5, 3], 12).cast(dtype));
        let b2 = g.constant(seeded(&[3], 13).cast(dtype));
        let relu_x = g.unary(ElemUnary::Relu, x).unwrap();
        let dead = g.mul_op(relu_x, x).unwrap();
        let mm1 = g.matmul(x, w1).unwrap();
        let a1 = g.add_op(mm1, b1).unwrap();
        let h1 = g.unary(ElemUnary::Gelu, a1).unwrap();
        let mm2 = g.matmul(h1, w2).unwrap();
        let a2 = g.add_op(mm2, b2).unwrap();
        let out = g.softmax(a2, 1).unwrap();
        g.set_outputs(&[out]).unwrap();
        let _ = dead;

        let xv = seeded(&[2, 4], 20).cast(dtype).clone();
        let before = run_graph(&g, &[xv.clone()]).unwrap();
        let report = optimize(&mut g);
        g.validate().unwrap();
        let after = run_graph(&g, &[xv.clone()]).unwrap();
        let (ok, diff) = allclose(&before[0], &after[0], 1e-4, 1e-5).unwrap();
        assert!(ok, "{:?} MLP differs by {}", dtype, diff);
        assert!(report.passes.dead >= 1, "dead branch removed: {:?}", report);
        assert!(
            g.live_ids()
                .iter()
                .all(|&id| match &g.node(id).unwrap().op {
                    Op::Unary(ElemUnary::Relu) => false,
                    _ => true,
                }),
            "dead relu branch survived: {}",
            g
        );
        assert_eq!(report.passes.matmul_bias_fused, 1, "{:?}", report);
        assert_eq!(report.passes.matmul_bias_act_fused, 1, "{:?}", report);
        assert_eq!(report.fused_groups, 0, "{:?}", report);
        assert!(report.nodes_after < report.nodes_before);
        // Softmax rows sum to 1.
        let row_sums = nyx_tensor::sum_axis(&after[0], 1, false).unwrap();
        for s in row_sums.to_vec_f64() {
            assert!((s - 1.0).abs() < 1e-5);
        }
    }
}

#[test]
fn numerical_stability_survives_optimization() {
    // Large logits: softmax/log_softmax subtract the max and must not overflow.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 4], DType::F32).unwrap();
    let sm = g.softmax(x, 1).unwrap();
    let lsm = g.log_softmax(x, 1).unwrap();
    let ln = g.layer_norm(x, None, None, &[4], 1e-5).unwrap();
    let rms = g.rms_norm(x, None, &[4], 1e-5).unwrap();
    g.set_outputs(&[sm, lsm, ln, rms]).unwrap();
    let mut g2 = g.clone();
    optimize(&mut g2);
    g2.validate().unwrap();
    let xv = f32t(
        &[2, 4],
        &[
            1000.0, 1001.0, 999.0, 1000.5, -1000.0, -1001.0, -999.0, -1000.5,
        ],
    );
    let outs = run_graph(&g2, &[xv.clone()]).unwrap();
    for v in outs[0].to_vec_f64() {
        assert!(v.is_finite(), "softmax overflow: {}", v);
    }
    for v in outs[1].to_vec_f64() {
        assert!(v.is_finite(), "log_softmax overflow: {}", v);
    }
    for v in outs[2].to_vec_f64() {
        assert!(v.is_finite(), "layer_norm overflow: {}", v);
    }
    let rms_vals = outs[3].to_vec_f64();
    let mean_sq = rms_vals.iter().map(|v| v * v).sum::<f64>() / rms_vals.len() as f64;
    assert!(
        (mean_sq.sqrt() - 1.0).abs() < 1e-3,
        "rms_norm output RMS: {}",
        mean_sq.sqrt()
    );
    // softmax matches direct nyx_tensor exactly (no fusion across softmax).
    let sm_ref = nyx_tensor::softmax(&xv, 1).unwrap();
    assert_bit_equal(&outs[0], &sm_ref);

    // Fused activation chain stays stable at extreme magnitudes.
    let mut g3 = Graph::new();
    let x3 = g3.input("x", &[4], DType::F32).unwrap();
    let a = g3.unary(ElemUnary::Sigmoid, x3).unwrap();
    let b = g3.mul_op(a, x3).unwrap(); // silu-like
    let c = g3.unary(ElemUnary::Gelu, b).unwrap();
    let d = g3.unary(ElemUnary::Tanh, c).unwrap();
    g3.set_outputs(&[d]).unwrap();
    let mut g4 = g3.clone();
    let rep = optimize(&mut g4);
    assert_eq!(rep.fused_groups, 1);
    g4.validate().unwrap();
    let extreme = f32t(&[4], &[-1.0e30, -50.0, 50.0, 1.0e30]);
    let before = run_graph(&g3, &[extreme.clone()]).unwrap();
    let after = run_graph(&g4, &[extreme]).unwrap();
    for v in after[0].to_vec_f64() {
        assert!(v.is_finite(), "fused chain produced {}", v);
    }
    assert_close(&before[0], &after[0], 1e-5, 1e-6);
}

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------

#[test]
fn cuda_request_fails_explicitly() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F32).unwrap();
    let y = g.unary(ElemUnary::Relu, x).unwrap();
    g.set_outputs(&[y]).unwrap();

    let mut gc = g.clone();
    gc.set_device(Device::Cuda(0));
    assert!(gc.validate_device().is_err());
    let probe = nyx_tensor::probe_cuda();
    let err = run_graph(&gc, &[f32t(&[2, 2], &[1.0; 4])]).unwrap_err();
    match err {
        AigError::DeviceUnavailable(msg) => {
            assert!(msg.contains("cuda:0"), "{}", msg);
            if !probe.available {
                assert!(
                    msg.contains(&probe.reason) || msg.contains("no CUDA"),
                    "{}",
                    msg
                );
            }
        }
        other => panic!("expected DeviceUnavailable, got {:?}", other),
    }
    // Compiling for CUDA fails instead of silently falling back to CPU.
    assert!(matches!(
        CompiledGraph::compile(&gc),
        Err(AigError::DeviceUnavailable(_))
    ));
    // The CPU graph still runs.
    let ok = CompiledGraph::compile(&g).unwrap();
    assert!(ok.is_cpu_only());
    assert!(matches!(
        CompiledGraph::compile(&g),
        Ok(c) if c.graph.node(y).unwrap().device == Device::Cpu
    ));
}

// ---------------------------------------------------------------------------
// Memory planning and executor liveness
// ---------------------------------------------------------------------------

fn relu_chain(len: usize, shape: &[usize], outputs: &[usize]) -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", shape, DType::F32).unwrap();
    let mut cur = x;
    let mut ids = Vec::new();
    for _ in 0..len {
        cur = g.unary(ElemUnary::Relu, cur).unwrap();
        ids.push(cur);
    }
    let outs: Vec<usize> = outputs
        .iter()
        .map(|&k| if k == 0 { x } else { ids[k - 1] })
        .collect();
    g.set_outputs(&outs).unwrap();
    g
}

#[test]
fn memory_plan_reuses_dead_slots() {
    let g = relu_chain(20, &[64, 64], &[20]);
    let plan = plan_memory(&g).unwrap();
    let buf = 64 * 64 * 4;
    assert_eq!(plan.intermediate_bytes, 20 * buf);
    assert_eq!(plan.naive_bytes, 20 * buf);
    // Only two concurrent buffers are ever needed for a linear chain: the
    // current value and the next output (the predecessor is still read while
    // its successor is computed).
    assert_eq!(plan.peak_bytes, 2 * buf, "plan: {:?}", plan);
    assert_eq!(plan.reused_buffers, 18);
    assert_eq!(plan.slots.len(), 2);
    assert_eq!(plan.node_slot[0], None, "inputs are caller-owned");
    assert!(plan.slots.iter().all(|s| !s.constant));
    assert_eq!(
        plan.slots.iter().map(|s| s.assigned.len()).sum::<usize>(),
        20
    );
    assert!(plan.slots[0].assigned.contains(&1));
    // Each node's assigned slot is large enough.
    for id in g.live_ids() {
        if let Some(slot) = plan.node_slot[id] {
            assert!(plan.slots[slot].bytes >= buf);
        }
    }

    // Live stats from the executor agree with the plan: values are released
    // after their last consumer and peak liveness equals the planned slots.
    let mut ex = Executor::new();
    let xv = f32t(&[64, 64], &vec![0.5f32; 64 * 64]);
    let outs = ex.run(&g, &[xv]).unwrap();
    assert_eq!(outs.len(), 1);
    assert_eq!(ex.stats.nodes_executed, 20);
    assert_eq!(
        ex.stats.values_released, 20,
        "input + 19 intermediates released"
    );
    assert_eq!(ex.stats.intermediate_bytes, 20 * buf);
    assert_eq!(ex.stats.peak_live_bytes, 2 * buf);
}

#[test]
fn memory_plan_keeps_outputs_and_constants_pinned() {
    // Two outputs must never share a slot.
    let g = relu_chain(5, &[8, 8], &[4, 5]);
    let plan = plan_memory(&g).unwrap();
    let buf = 8 * 8 * 4;
    let s4 = plan.node_slot[4].unwrap();
    let s5 = plan.node_slot[5].unwrap();
    assert_ne!(s4, s5);
    // Two slots suffice even with both outputs pinned: {v1, v3, v5} and
    // {v2, v4}.  v3 reuses v1's slot, v4 reuses v2's slot (v2 died at v3),
    // and v5 reuses v3's slot (v3 died at v4).
    assert_eq!(plan.slots.len(), 2);
    assert_eq!(plan.peak_bytes, 2 * buf);
    assert_eq!(plan.reused_buffers, 3, "v3, v4 and v5 all reuse slots");

    // Constants are pinned in static slots and never reused.
    let mut g2 = Graph::new();
    let x = g2.input("x", &[8, 8], DType::F32).unwrap();
    let c1 = g2.constant(f32t(&[8, 8], &vec![2.0; 64]));
    let c2 = g2.constant(f32t(&[8, 8], &vec![3.0; 64]));
    let m1 = g2.mul_op(x, c1).unwrap();
    let m2 = g2.mul_op(m1, c2).unwrap();
    let out = g2.unary(ElemUnary::Relu, m2).unwrap();
    g2.set_outputs(&[out]).unwrap();
    let plan2 = plan_memory(&g2).unwrap();
    let sc1 = plan2.node_slot[c1].unwrap();
    let sc2 = plan2.node_slot[c2].unwrap();
    assert_ne!(sc1, sc2);
    assert!(plan2.slots[sc1].constant && plan2.slots[sc2].constant);
    assert_eq!(plan2.slots[sc1].assigned, vec![c1]);
    // Every dynamic slot only contains non-constant nodes.
    for s in plan2.slots.iter().filter(|s| !s.constant) {
        assert!(s.assigned.iter().all(|&id| id != c1 && id != c2 && id != x));
    }
    assert_eq!(plan2.naive_bytes, 5 * buf);
    assert_eq!(plan2.intermediate_bytes, 3 * buf);
    assert_eq!(
        plan2.peak_bytes,
        plan2.slots.iter().map(|s| s.bytes).sum::<usize>()
    );
    // All slots together fit in the intermediate bytes + constants.
    assert!(plan2.peak_bytes < plan2.naive_bytes);
}

// ---------------------------------------------------------------------------
// Kernel selection and cache
// ---------------------------------------------------------------------------

#[test]
fn kernel_selection_reflects_cpu_features_and_op_class() {
    let cpu = detect_cpu();
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.constant(seeded(&[3, 4], 1));
    let mm = g.matmul(x, w).unwrap();
    let sm = g.softmax(mm, 1).unwrap();
    g.set_outputs(&[sm]).unwrap();

    let key = select_kernel(&g, mm, &cpu).unwrap();
    assert_eq!(key.dtype, DType::F32);
    assert_eq!(key.lhs_dtype, Some(DType::F32));
    assert_eq!(key.rhs_dtype, Some(DType::F32));
    assert_eq!(key.shape, vec![2, 4]);
    if cpu.features.avx {
        assert_eq!(key.class, KernelClass::MatMulF32Avx);
        assert_eq!(key.variant, "avx1-dot+scratch-pool+threads");
    } else {
        assert_eq!(key.class, KernelClass::MatMulF32Scalar);
        assert_eq!(key.variant, "scalar-dot+scratch-pool");
    }
    assert_eq!(
        select_kernel(&g, sm, &cpu).unwrap().class,
        KernelClass::Softmax
    );
    assert!(select_kernel(&g, x, &cpu).is_none());
    assert!(select_kernel(&g, w, &cpu).is_none());

    // F64 2-D matmul selects the f64 kernel.
    let mut g64 = Graph::new();
    let a = g64.input("a", &[2, 2], DType::F64).unwrap();
    let b = g64.input("b", &[2, 2], DType::F64).unwrap();
    let m = g64.matmul(a, b).unwrap();
    g64.set_outputs(&[m]).unwrap();
    assert_eq!(
        select_kernel(&g64, m, &cpu).unwrap().class,
        KernelClass::MatMulF64
    );

    // Batched F32 matmul takes the generic batched path.
    let mut gb = Graph::new();
    let a3 = gb.input("a", &[2, 3, 3], DType::F32).unwrap();
    let b3 = gb.input("b", &[2, 3, 3], DType::F32).unwrap();
    let m3 = gb.matmul(a3, b3).unwrap();
    gb.set_outputs(&[m3]).unwrap();
    let k3 = select_kernel(&gb, m3, &cpu).unwrap();
    assert_eq!(k3.class, KernelClass::MatMulGeneric);
    assert_eq!(k3.variant, "generic-batched-f64acc");

    // Mixed precision F32 x F64 falls back to the generic kernel.
    let mut gm = Graph::new();
    let af = gm.input("a", &[2, 2], DType::F32).unwrap();
    let bf = gm.input("b", &[2, 2], DType::F64).unwrap();
    let mf = gm.matmul(af, bf).unwrap();
    gm.set_outputs(&[mf]).unwrap();
    let kf = select_kernel(&gm, mf, &cpu).unwrap();
    assert_eq!(kf.class, KernelClass::MatMulGeneric);
    assert_eq!(kf.dtype, DType::F64);
    assert_eq!(kf.lhs_dtype, Some(DType::F32));
    assert_eq!(kf.rhs_dtype, Some(DType::F64));
}

#[test]
fn compiled_graph_runs_optimizes_and_caches_kernels() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let b = g.constant(seeded(&[4], 4));
    let w = g.constant(seeded(&[3, 4], 5));
    let mm = g.matmul(x, w).unwrap();
    let a = g.add_op(mm, b).unwrap();
    let r = g.unary(ElemUnary::Relu, a).unwrap();
    let sm = g.softmax(r, 1).unwrap();
    let out = g.unary(ElemUnary::Tanh, sm).unwrap();
    g.set_outputs(&[out]).unwrap();
    let _ = out;

    let mut c = CompiledGraph::compile(&g).unwrap();
    c.validate().unwrap();
    assert_eq!(c.report.passes.matmul_bias_fused, 0);
    assert_eq!(c.report.passes.matmul_bias_act_fused, 1);
    assert_eq!(c.report.fused_groups, 0);
    assert_eq!(c.inputs.len(), 1);
    assert_eq!(c.inputs[0].name, "x");
    assert_eq!(c.inputs[0].shape, vec![2, 3]);
    assert_eq!(c.inputs[0].dtype, DType::F32);
    // Kernel plan has one entry per executable (non-input, non-constant) node.
    let expected_exec = c
        .graph
        .live_ids()
        .into_iter()
        .filter(|&id| {
            !matches!(
                c.graph.node(id).unwrap().op,
                Op::Input { .. } | Op::Const(_)
            )
        })
        .count();
    assert_eq!(c.kernel_plan.len(), expected_exec);
    let classes = c.kernel_plan.class_counts();
    assert!(
        classes.contains_key(&KernelClass::MatMulBiasActF32Avx)
            || classes.contains_key(&KernelClass::MatMulBiasActGeneric)
            || classes.contains_key(&KernelClass::MatMulBiasActF64),
        "{:?}",
        classes
    );
    assert!(classes.contains_key(&KernelClass::Softmax));
    assert!(classes.contains_key(&KernelClass::ElementwiseGeneric));

    // First run: every kernel key is a miss; second run: every key hits.
    let xv = seeded(&[2, 3], 8);
    let outs1 = c.run(&[xv.clone()]).unwrap();
    let n = c.kernel_plan.len();
    assert_eq!(c.cache.misses(), n);
    assert_eq!(c.cache.hits(), 0);
    assert_eq!(c.cache.len(), n);
    let outs2 = c.run(&[xv.clone()]).unwrap();
    assert_eq!(c.cache.hits(), n);
    assert_eq!(c.cache.misses(), n);
    assert_bit_equal(&outs1[0], &outs2[0]);
    for k in c.kernel_plan.selected.iter().map(|s| &s.key) {
        assert_eq!(c.cache.uses_of(k), 2);
    }
    let stats = c.last_stats().unwrap();
    assert_eq!(stats.fused_nodes, 0);
    assert_eq!(stats.nodes_executed, n);
    assert!(stats.values_released >= 1);

    // Named feed works and reports unknown / missing inputs.
    let outs3 = c.run_named(&[("x", xv.clone())]).unwrap();
    assert_bit_equal(&outs1[0], &outs3[0]);
    assert!(matches!(c.run_named(&[]), Err(AigError::MissingInput(n)) if n == "x"));
    assert!(matches!(
        c.run_named(&[("x", xv.clone()), ("y", xv.clone())]),
        Err(AigError::InputMismatch(_))
    ));

    // Compare against the unoptimized reference.
    let reference = run_graph(&g, &[xv]).unwrap();
    assert_close(&outs1[0], &reference[0], 1e-5, 1e-6);

    // Clearing the cache resets counters.
    c.cache.clear();
    assert_eq!(c.cache.len(), 0);
    assert_eq!(c.cache.hits(), 0);
}

#[test]
fn kernel_key_and_plan_details() {
    let cpu = detect_cpu();
    let mut g = Graph::new();
    let x = g.input("x", &[4], DType::F32).unwrap();
    let r = g.unary(ElemUnary::Relu, x).unwrap();
    let e = g.unary(ElemUnary::Exp, r).unwrap();
    g.set_outputs(&[e]).unwrap();
    let mut g2 = g.clone();
    optimize(&mut g2);
    g2.validate().unwrap();
    let plan = KernelPlan::build(&g2, &cpu);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan.selected[0].key.class, KernelClass::FusedElementwise);
    assert_eq!(plan.selected[0].key.shape, vec![4]);
    assert!(plan.selected[0].implementation.contains("eval_fused"));
    assert!(plan.selected[0].key.label().contains("fused"));

    // Cache hit/miss accounting.
    let mut cache = KernelCache::new();
    assert!(cache.is_empty());
    let key = plan.selected[0].key.clone();
    assert!(!cache.lookup(&key));
    assert!(cache.lookup(&key));
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.uses_of(&key), 2);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.keys().len(), 1);
}

// ---------------------------------------------------------------------------
// Static specialization
// ---------------------------------------------------------------------------

#[test]
fn specialize_binds_inputs_and_folds_completely() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F32).unwrap();
    let y = g.input("y", &[2, 2], DType::F32).unwrap();
    let w = g.constant(f32t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]));
    let mm = g.matmul(x, w).unwrap();
    let add = g.add_op(mm, y).unwrap();
    let full = g.softmax(add, 1).unwrap();
    g.set_outputs(&[full]).unwrap();

    let xv = f32t(&[2, 2], &[0.5, -0.5, 1.0, 2.0]);
    let yv = f32t(&[2, 2], &[0.25, 0.75, -1.0, 0.0]);
    let expected = run_graph(&g, &[xv.clone(), yv.clone()]).unwrap();

    // Partial specialization: x is bound, y remains an input.
    let partial = specialize(&g, &[("x", xv.clone())]).unwrap();
    partial.validate().unwrap();
    assert_eq!(partial.input_ids().len(), 1);
    let outs = run_graph(&partial, &[yv.clone()]).unwrap();
    assert_close(&outs[0], &expected[0], 1e-6, 1e-7);

    // Full specialization: everything folds to a single constant output.
    let bound = specialize(&g, &[("x", xv.clone()), ("y", yv.clone())]).unwrap();
    bound.validate().unwrap();
    assert!(bound.input_ids().is_empty());
    assert_eq!(bound.len(), 1, "graph: {}", bound);
    assert!(matches!(
        bound.node(bound.outputs()[0]).unwrap().op,
        Op::Const(_)
    ));
    let outs = run_graph(&bound, &[]).unwrap();
    assert_close(&outs[0], &expected[0], 1e-6, 1e-7);

    // Errors.
    assert!(matches!(
        specialize(&g, &[("nope", xv.clone())]),
        Err(AigError::MissingInput(_))
    ));
    assert!(matches!(
        specialize(&g, &[("x", f32t(&[4], &[1.0, 2.0, 3.0, 4.0]))]),
        Err(AigError::InputMismatch(_))
    ));
    assert!(matches!(
        specialize(&g, &[("x", f64t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]))]),
        Err(AigError::InputMismatch(_))
    ));
}

#[test]
fn permutation_composition_and_identity_elimination() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3, 4], DType::F64).unwrap();
    // Identity permutation disappears.
    let id = g.permute(x, &[0, 1, 2]).unwrap();
    // [2,0,1] then [1,2,0] composes to identity and disappears.
    let p1 = g.permute(x, &[2, 0, 1]).unwrap();
    let back = g.permute(p1, &[1, 2, 0]).unwrap();
    // Non-identity composition: permute([2,0,1]) then [1,0,2] -> [0,2,1].
    let q1 = g.permute(x, &[2, 0, 1]).unwrap();
    let composed = g.permute(q1, &[1, 0, 2]).unwrap();
    g.set_outputs(&[id, back, composed]).unwrap();

    let data: Vec<f64> = (0..24).map(|v| v as f64 * 0.5 - 3.0).collect();
    let xv = f64t(&[2, 3, 4], &data);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    let report = optimize(&mut g);
    g.validate().unwrap();
    let after = run_graph(&g, &[xv.clone()]).unwrap();
    assert_eq!(before.len(), 3);
    for (b, a) in before.iter().zip(after.iter()) {
        assert_bit_equal(b, a);
    }
    assert!(report.passes.simplified >= 2, "{:?}", report);

    // Reference: outputs are x, x and permute(x, [0,2,1]).
    let ref_composed = xv.permute(&[0, 2, 1]).unwrap();
    assert_bit_equal(&after[0], &xv);
    assert_bit_equal(&after[1], &xv);
    assert_bit_equal(&after[2], &ref_composed);
    // Node count: x, q1 ([2,0,1]), composed (p1 is dead and removed).
    assert!(g.len() <= 4, "{}", g);
    assert_eq!(g.outputs().len(), 3);
    assert_eq!(g.node(g.outputs()[2]).unwrap().shape, vec![2, 4, 3]);
    let out2 = g.outputs()[2];
    match &g.node(out2).unwrap().op {
        Op::Permute(axes) => assert_eq!(axes, &vec![0, 2, 1]),
        other => panic!("expected composed permute, got {:?}", other),
    }
}

#[test]
fn optimizes_transformer_block_subgraph() {
    let cpu = detect_cpu();
    let d = 8usize;
    let h = 2usize;
    let dh = d / h;
    let t = 4usize;
    let ff = 16usize;

    let mut g = Graph::new();
    let x = g.input("x", &[t, d], DType::F32).unwrap();
    let wq = g.constant(seeded(&[d, d], 101));
    let wk = g.constant(seeded(&[d, d], 102));
    let wv = g.constant(seeded(&[d, d], 103));
    let wo = g.constant(seeded(&[d, d], 104));
    let w_rms = g.constant(f32t(&[d], &[1.0, 0.9, 1.1, 0.95, 1.05, 0.85, 1.15, 1.0]));
    let w1 = g.constant(seeded(&[d, ff], 105));
    let b1 = g.constant(seeded(&[ff], 106));
    let w2 = g.constant(seeded(&[ff, d], 107));
    let b2 = g.constant(seeded(&[d], 108));

    // Dead branch (should be removed).
    let dead_relu = g.unary(ElemUnary::Relu, x).unwrap();
    let _dead = g.scalar(ScalarOp::Add, dead_relu, 2.0).unwrap();

    // Q, K, V projections with multi-head reshape/permute.
    let mk_head = |g: &mut Graph, proj: NodeId| -> NodeId {
        let r = g.reshape(proj, &[t, h, dh]).unwrap();
        g.permute(r, &[1, 0, 2]).unwrap()
    };
    let q = g.matmul(x, wq).unwrap();
    let k = g.matmul(x, wk).unwrap();
    let v = g.matmul(x, wv).unwrap();
    let qh = mk_head(&mut g, q);
    let kh = mk_head(&mut g, k);
    let vh = mk_head(&mut g, v);
    let kt = g.transpose(kh, 1, 2).unwrap();
    let scores = g.matmul(qh, kt).unwrap();
    let scale = g.constant(scalar_f32(1.0 / (dh as f32).sqrt()));
    let scaled = g.mul_op(scores, scale).unwrap();
    let attn = g.softmax(scaled, 2).unwrap();
    let ctx = g.matmul(attn, vh).unwrap();
    let ctx_t = g.permute(ctx, &[1, 0, 2]).unwrap();
    let ctx_flat = g.reshape(ctx_t, &[t, d]).unwrap();
    let out = g.matmul(ctx_flat, wo).unwrap();
    let h1 = g.add_op(x, out).unwrap();
    let norm = g.rms_norm(h1, Some(w_rms), &[d], 1e-6).unwrap();

    // MLP with bias + GELU (fusible chain).
    let m1 = g.matmul(norm, w1).unwrap();
    let z1 = g.add_op(m1, b1).unwrap();
    let a1 = g.unary(ElemUnary::Gelu, z1).unwrap();
    let m2 = g.matmul(a1, w2).unwrap();
    let z2 = g.add_op(m2, b2).unwrap();
    let h2 = g.add_op(h1, z2).unwrap();
    let logits = g.rms_norm(h2, Some(w_rms), &[d], 1e-6).unwrap();
    let logits = g.reshape(logits, &[t, d]).unwrap();
    g.set_outputs(&[logits]).unwrap();

    let xv = seeded(&[t, d], 202);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    let rep_before = g.clone();
    assert!(g.len() > 25);

    let mut c = CompiledGraph::compile(&g).unwrap();
    c.validate().unwrap();
    assert!(c.report.nodes_after < c.report.nodes_before);
    assert!(c.report.fused_groups >= 1, "{:?}", c.report);
    assert!(c.report.passes.dead >= 1, "{:?}", c.report);
    assert!(c.cpu.simd_backend == cpu.simd_backend);
    let classes = c.kernel_plan.class_counts();
    assert!(classes.contains_key(&KernelClass::Softmax));
    assert!(classes.contains_key(&KernelClass::Normalization));
    assert!(
        classes.contains_key(&KernelClass::MatMulF32Avx)
            || classes.contains_key(&KernelClass::MatMulF32Scalar)
    );
    assert!(
        classes.contains_key(&KernelClass::MatMulGeneric),
        "batched attention matmul uses generic kernel"
    );

    let after = c.run(&[xv.clone()]).unwrap();
    let (ok, diff) = allclose(&before[0], &after[0], 1e-4, 1e-5).unwrap();
    assert!(ok, "optimized transformer block differs by {}", diff);
    // The function of the graph is deterministic and finite.
    for v in after[0].to_vec_f64() {
        assert!(v.is_finite());
    }

    // Unoptimized graph agrees with the optimized one within float tolerance.
    let reference = run_graph(&rep_before, &[xv]).unwrap();
    let (ok, diff) = allclose(&reference[0], &after[0], 1e-4, 1e-5).unwrap();
    assert!(ok, "reference differs by {}", diff);

    // Compile is deterministic in node count and fused structure.
    let c2 = CompiledGraph::compile(&rep_before).unwrap();
    assert_eq!(c2.report.nodes_after, c.report.nodes_after);
    assert_eq!(c2.report.fused_groups, c.report.fused_groups);
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------

#[test]
fn json_roundtrip_is_exact_for_all_dtypes_and_ops() {
    // Constants of every dtype, including values that cannot survive f64.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let big_i64 = g.constant(i64t(&[2], &[9_007_199_254_740_993, -42]));
    let f64c = g.constant(f64t(&[2], &[0.1, -0.0]));
    let f16c = g.constant(Tensor::from_slice_with_dtype(&[2], &[1.5, -2.25], DType::F16).unwrap());
    let bf16c =
        g.constant(Tensor::from_slice_with_dtype(&[2], &[3.5, 0.125], DType::BF16).unwrap());
    let boolc = g.constant(Tensor::from_slice_bool(&[2], &[true, false]).unwrap());
    let nan_c = g.constant(Tensor::scalar(f64::NAN, DType::F32));
    let w = g.constant(seeded(&[3, 4], 9));
    let bias = g.constant(seeded(&[4], 10));
    let lnw = g.constant(seeded(&[4], 12));
    let lnb = g.constant(seeded(&[4], 13));
    let rms_w = g.constant(seeded(&[4], 14));
    let emb_w = g.constant(seeded(&[6, 4], 15));
    let idx = g.constant(i64t(&[2], &[1, 5]));
    let out_c = g.constant(seeded(&[1, 4], 16));

    let mm = g.matmul(x, w).unwrap();
    let biased = g.add_op(mm, bias).unwrap();
    let act = g.unary(ElemUnary::Gelu, biased).unwrap();
    let scaled = g.scalar(ScalarOp::Mul, act, 0.5).unwrap();
    let clipped = g.clip(scaled, -2.0, 2.0).unwrap();
    let ln = g
        .layer_norm(clipped, Some(lnw), Some(lnb), &[4], 1e-5)
        .unwrap();
    let rms = g.rms_norm(ln, Some(rms_w), &[4], 1e-6).unwrap();
    let sm = g.softmax(rms, 1).unwrap();
    let lsm = g.log_softmax(rms, 1).unwrap();
    let emb = g.embedding(emb_w, idx).unwrap();
    let emb_t = g.transpose(emb, 0, 1).unwrap();
    let emb_p = g.permute(emb_t, &[1, 0]).unwrap();
    let emb_flat = g.flatten(emb_p).unwrap();
    let rs = g.reshape(emb_flat, &[2, 4]).unwrap();
    let one_half = g.constant(scalar_f32(1.5));
    let bc = g.broadcast_to(one_half, &[2, 4]).unwrap();
    let cat = g.concat(&[rs, bc, out_c], 0).unwrap();
    let rmax = g.reduce(ReduceOp::Max, cat, 1, false).unwrap();
    let rmean = g.reduce_all(ReduceOp::Mean, cat).unwrap();
    let negb = g.binary(ElemBinary::Max, big_i64, big_i64).unwrap();
    g.set_outputs(&[
        cat, rmax, rmean, sm, lsm, negb, f64c, f16c, bf16c, boolc, nan_c, emb, act,
    ])
    .unwrap();

    let xv = seeded(&[2, 3], 33);
    let mut c = CompiledGraph::compile(&g).unwrap();
    c.validate().unwrap();
    let before = c.run(&[xv.clone()]).unwrap();

    let json = graph_to_json(&c.graph);
    let text = json.stringify();
    let parsed = Json::parse(&text).unwrap();
    let g2 = graph_from_json(&parsed).unwrap();
    g2.validate().unwrap();

    // Structure is equivalent: same number of live nodes and outputs.  Dead
    // holes are compacted so ids are remapped, but each output keeps its op,
    // shape and dtype.
    assert_eq!(g2.len(), c.graph.len());
    assert_eq!(g2.outputs().len(), c.graph.outputs().len());
    for (&old, &new) in c.graph.outputs().iter().zip(g2.outputs().iter()) {
        let a = c.graph.node(old).unwrap();
        let b = g2.node(new).unwrap();
        assert_eq!(a.op.op_name(), b.op.op_name());
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.dtype, b.dtype);
    }

    let after = run_graph(&g2, &[xv]).unwrap();
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(after.iter()) {
        assert_bit_equal(a, b);
    }
    // Non-contiguous / special values survive exactly.
    let negb_out = &after[5];
    assert_eq!(negb_out.dtype(), DType::I64);
    assert_eq!(negb_out.to_vec_i64(), vec![9_007_199_254_740_993, -42]);
    assert_eq!(
        after[6].to_raw_bytes(),
        f64t(&[2], &[0.1, -0.0]).to_raw_bytes()
    );
    assert_eq!(
        after[7].to_raw_bytes(),
        Tensor::from_slice_with_dtype(&[2], &[1.5, -2.25], DType::F16)
            .unwrap()
            .to_raw_bytes()
    );
    assert_eq!(after[8].dtype(), DType::BF16);
    assert_eq!(after[9].dtype(), DType::Bool);
    assert_eq!(after[9].to_vec_bool(), vec![true, false]);
    assert!(after[10].to_vec_f64()[0].is_nan());

    // Roundtrip through a second serialization is JSON-identical.
    assert_eq!(graph_to_json(&g2), json);

    // A graph that was optimized with fusion (FusedElem expression) also
    // survives, including non-finite scalar parameters.
    let mut gf = Graph::new();
    let xf = gf.input("x", &[2, 3], DType::F32).unwrap();
    let bf = gf.constant(seeded(&[3], 44));
    let a = gf.add_op(xf, bf).unwrap();
    let relu_a = gf.unary(ElemUnary::Relu, a).unwrap();
    let c1 = gf.clip(relu_a, -1.0, 1.0).unwrap();
    let s1 = gf.scalar(ScalarOp::Pow, c1, 1.5).unwrap();
    let e1 = gf.unary(ElemUnary::Gelu, s1).unwrap();
    gf.set_outputs(&[e1]).unwrap();
    let mut cf = CompiledGraph::compile(&gf).unwrap();
    assert!(cf.report.fused_groups >= 1);
    let fj = graph_to_json(&cf.graph);
    let gf2 = graph_from_json(&Json::parse(&fj.stringify()).unwrap()).unwrap();
    let xfv = seeded(&[2, 3], 55);
    let o1 = cf.run(&[xfv.clone()]).unwrap();
    let o2 = run_graph(&gf2, &[xfv]).unwrap();
    assert_bit_equal(&o1[0], &o2[0]);
    assert_eq!(graph_to_json(&gf2), fj);

    // Graph with dead-node holes compacts ids on serialization.
    let mut gd = Graph::new();
    let xd = gd.input("x", &[2], DType::F32).unwrap();
    let dead = gd.unary(ElemUnary::Relu, xd).unwrap();
    let live = gd.unary(ElemUnary::Neg, xd).unwrap();
    gd.set_outputs(&[live]).unwrap();
    let _ = dead;
    eliminate_dead(&mut gd);
    let jd = graph_to_json(&gd);
    let gd2 = graph_from_json(&Json::parse(&jd.stringify()).unwrap()).unwrap();
    assert_eq!(gd2.len(), 2);
    assert_eq!(gd2.outputs(), &[1]);
    let outs = run_graph(&gd2, &[f32t(&[2], &[1.0, -3.0])]).unwrap();
    assert_eq!(outs[0].to_vec_f64(), vec![-1.0, 3.0]);
}

#[test]
fn json_deserialization_rejects_corrupt_graphs() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.constant(seeded(&[3, 4], 1));
    let mm = g.matmul(x, w).unwrap();
    let r = g.unary(ElemUnary::Relu, mm).unwrap();
    g.set_outputs(&[r]).unwrap();
    let base = graph_to_json(&g);

    // Control: unchanged parses.
    graph_from_json(&base).unwrap();

    let expect_err = |j: &Json, what: &str| {
        let e = match graph_from_json(j) {
            Ok(g) => panic!("{}: expected an error, but parsed: {}", what, g),
            Err(e) => e,
        };
        assert!(
            matches!(
                e,
                AigError::Invalid(_) | AigError::Shape(_) | AigError::Tensor(_)
            ),
            "{}: unexpected error {:?}",
            what,
            e
        );
    };
    let with_nodes = |mut f: Box<dyn FnMut(&mut Vec<Json>)>| -> Json {
        let mut j = base.clone();
        if let Some(Json::Array(arr)) = j.get_mut("nodes") {
            f(arr);
        }
        j
    };

    // Unknown op.
    let mut j = base.clone();
    if let Some(Json::Array(nodes)) = j.get_mut("nodes") {
        if let Json::Object(entries) = &mut nodes[3] {
            for (k, v) in entries.iter_mut() {
                if k == "op" {
                    *v = Json::str("bogus_op");
                }
            }
        }
    }
    expect_err(&j, "unknown op");

    // Version / format mismatch.
    let mut j = base.clone();
    j.set("version", Json::int(2));
    expect_err(&j, "version");
    let mut j = base.clone();
    j.set("format", Json::str("other"));
    expect_err(&j, "format");

    // Missing outputs.
    let mut j = base.clone();
    if let Json::Object(entries) = &mut j {
        entries.retain(|(k, _)| k != "outputs");
    }
    expect_err(&j, "missing outputs");

    // Tampered stored shape on a computed node.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[3] {
            for (k, v) in entries.iter_mut() {
                if k == "shape" {
                    *v = Json::arr(vec![Json::int(2), Json::int(5)]);
                }
            }
        }
    }));
    expect_err(&j, "wrong stored shape");

    // Tampered stored dtype.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[3] {
            for (k, v) in entries.iter_mut() {
                if k == "dtype" {
                    *v = Json::str("f64");
                }
            }
        }
    }));
    expect_err(&j, "wrong stored dtype");

    // Node 1 is the constant tensor (node 0 is the input, node 2 matmul).
    // Raw byte out of range.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[1] {
            for (k, v) in entries.iter_mut() {
                if k == "raw" {
                    *v = Json::arr(vec![Json::int(999)]);
                }
            }
        }
    }));
    expect_err(&j, "raw byte");

    // Raw byte count inconsistent with shape.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[1] {
            for (k, v) in entries.iter_mut() {
                if k == "raw" {
                    *v = Json::arr(vec![Json::int(0)]);
                }
            }
        }
    }));
    expect_err(&j, "raw length");

    // Constant shape tampered so it no longer matches its raw byte count.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[1] {
            for (k, v) in entries.iter_mut() {
                if k == "shape" {
                    *v = Json::arr(vec![Json::int(2), Json::int(2)]);
                }
            }
        }
    }));
    expect_err(&j, "const shape");

    // Input edge that references a later node.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[3] {
            for (k, v) in entries.iter_mut() {
                if k == "inputs" {
                    *v = Json::arr(vec![Json::int(4)]);
                }
            }
        }
    }));
    expect_err(&j, "forward edge");

    // Node ids not contiguous.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[2] {
            for (k, v) in entries.iter_mut() {
                if k == "id" {
                    *v = Json::int(9);
                }
            }
        }
    }));
    expect_err(&j, "bad id");

    // Invalid device string.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[0] {
            for (k, v) in entries.iter_mut() {
                if k == "device" {
                    *v = Json::str("tpu:0");
                }
            }
        }
    }));
    expect_err(&j, "bad device");

    // Unknown FusedElem op.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[3] {
            for (k, v) in entries.iter_mut() {
                if k == "op" {
                    *v = Json::str("fused");
                }
            }
            entries.push((
                "expr".to_string(),
                Json::parse(r#"{"op":"frobnicate","a":{"op":"input","index":0}}"#).unwrap(),
            ));
        }
    }));
    expect_err(&j, "unknown fused op");

    // Fused expression referencing a non-existent input index.
    let j = with_nodes(Box::new(|nodes| {
        if let Json::Object(entries) = &mut nodes[3] {
            for (k, v) in entries.iter_mut() {
                if k == "op" {
                    *v = Json::str("fused");
                }
            }
            entries.push((
                "expr".to_string(),
                Json::parse(r#"{"op":"relu","a":{"op":"input","index":3}}"#).unwrap(),
            ));
        }
    }));
    expect_err(&j, "fused input index out of range");
}

// ---------------------------------------------------------------------------
// Fused MatMulBias: inference, fusion, kernel plan, backends, JSON
// ---------------------------------------------------------------------------

fn seeded_dtype(shape: &[usize], seed: u64, dtype: DType) -> Tensor {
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
        _ => panic!("seeded_dtype only supports F32/F64"),
    }
}

fn matmul_bias_ref_pair(
    dtype: DType,
    a_shape: &[usize],
    b_shape: &[usize],
    bias_shape: &[usize],
) -> (Graph, Graph) {
    let mut gm = Graph::new();
    let a = gm.input("a", a_shape, dtype).unwrap();
    let b = gm.input("b", b_shape, dtype).unwrap();
    let bias = gm.input("bias", bias_shape, dtype).unwrap();
    let y = gm.matmul_bias(a, b, bias).unwrap();
    gm.set_outputs(&[y]).unwrap();
    gm.validate().unwrap();

    let mut gu = Graph::new();
    let ua = gu.input("a", a_shape, dtype).unwrap();
    let ub = gu.input("b", b_shape, dtype).unwrap();
    let ubias = gu.input("bias", bias_shape, dtype).unwrap();
    let um = gu.matmul(ua, ub).unwrap();
    let uy = gu.add_op(um, ubias).unwrap();
    gu.set_outputs(&[uy]).unwrap();
    gu.validate().unwrap();
    (gm, gu)
}

#[test]
fn matmul_bias_inference_execution_and_errors() {
    // Core 2-D x 2-D shapes with [n] and [1, n] broadcast biases.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.input("w", &[3, 4], DType::F32).unwrap();
    let b = g.input("b", &[4], DType::F32).unwrap();
    let y = g.matmul_bias(x, w, b).unwrap();
    let node = g.node(y).unwrap();
    assert_eq!(node.shape, vec![2, 4]);
    assert_eq!(node.dtype, DType::F32);
    assert_eq!(node.inputs, vec![x, w, b]);
    assert_eq!(node.op.op_name(), "matmul_bias");
    assert_eq!(node.op.category(), OpCategory::MatMulBias);
    let st = g.stats();
    assert_eq!(st.matmul_biases, 1);
    assert_eq!(st.matmuls, 0);
    assert_eq!(st.elementwise, 0);

    let b2 = g.input("b2", &[1, 4], DType::F32).unwrap();
    let y2 = g.matmul_bias(x, w, b2).unwrap();
    assert_eq!(g.node(y2).unwrap().shape, vec![2, 4]);

    // F64, mixed dtype promotion, batched broadcast, 1-D contraction.
    let mut g64 = Graph::new();
    let a64 = g64.input("a", &[2, 3], DType::F64).unwrap();
    let w64 = g64.constant(seeded_dtype(&[3, 4], 41, DType::F64));
    let b64 = g64.constant(seeded_dtype(&[4], 42, DType::F64));
    let y64 = g64.matmul_bias(a64, w64, b64).unwrap();
    assert_eq!(g64.node(y64).unwrap().shape, vec![2, 4]);
    assert_eq!(g64.node(y64).unwrap().dtype, DType::F64);

    let mut gmix = Graph::new();
    let am = gmix.input("a", &[2, 3], DType::F32).unwrap();
    let wm = gmix.input("w", &[3, 4], DType::F32).unwrap();
    let bm = gmix.input("b", &[4], DType::F64).unwrap();
    let ym = gmix.matmul_bias(am, wm, bm).unwrap();
    assert_eq!(gmix.node(ym).unwrap().shape, vec![2, 4]);
    assert_eq!(gmix.node(ym).unwrap().dtype, DType::F64);

    let mut gb = Graph::new();
    let a3 = gb.input("a", &[2, 2, 3], DType::F32).unwrap();
    let b3 = gb.input("b", &[3, 5], DType::F32).unwrap();
    let bias5 = gb.input("bias", &[5], DType::F32).unwrap();
    let yb = gb.matmul_bias(a3, b3, bias5).unwrap();
    assert_eq!(gb.node(yb).unwrap().shape, vec![2, 2, 5]);

    let mut gv = Graph::new();
    let v = gv.input("v", &[4], DType::F32).unwrap();
    let sb = gv.constant(scalar_f32(2.25));
    let yv = gv.matmul_bias(v, v, sb).unwrap();
    assert_eq!(gv.node(yv).unwrap().shape, Vec::<usize>::new());
    assert_eq!(gv.node(yv).unwrap().dtype, DType::F32);

    // Errors: inner-dimension mismatch, unbroadcastable bias, wrong arity.
    let mut ge = Graph::new();
    let ex = ge.input("x", &[2, 3], DType::F32).unwrap();
    let ew = ge.input("w", &[3, 4], DType::F32).unwrap();
    let eb = ge.input("b", &[4], DType::F32).unwrap();
    let bad_k = ge.input("bad_k", &[2, 4], DType::F32).unwrap();
    let bad_b = ge.input("bad_b", &[3], DType::F32).unwrap();
    assert!(ge.matmul_bias(ex, bad_k, eb).is_err());
    assert!(ge.matmul_bias(ex, ew, bad_b).is_err());
    assert!(ge.add(Op::MatMulBias, &[ex, ew]).is_err());
    assert!(ge.matmul_bias(ex, ew, eb).is_ok());

    // Direct execution matches an unfused matmul + add graph bit for bit
    // across the fused f32 epilogue path, broadcast bias, f64, and batched.
    let cases: [(DType, Vec<usize>, Vec<usize>, Vec<usize>, u64); 5] = [
        (DType::F32, vec![2, 3], vec![3, 4], vec![4], 100),
        (DType::F32, vec![2, 3], vec![3, 4], vec![1, 4], 110),
        (DType::F64, vec![2, 3], vec![3, 4], vec![4], 120),
        (DType::F32, vec![2, 2, 3], vec![3, 4], vec![4], 130),
        (DType::F32, vec![4], vec![4], vec![], 140),
    ];
    for (dtype, a_shape, b_shape, bias_shape, seed) in &cases {
        let (gm, gu) = matmul_bias_ref_pair(*dtype, a_shape, b_shape, bias_shape);
        let av = if a_shape.is_empty() {
            Tensor::scalar(1.5, *dtype)
        } else {
            seeded_dtype(a_shape, *seed, *dtype)
        };
        let bv = if b_shape.is_empty() {
            Tensor::scalar(-0.5, *dtype)
        } else {
            seeded_dtype(b_shape, *seed + 1, *dtype)
        };
        let cv = if bias_shape.is_empty() {
            Tensor::scalar(2.25, *dtype)
        } else {
            seeded_dtype(bias_shape, *seed + 2, *dtype)
        };
        let inputs = [av, bv, cv];
        let got = run_graph(&gm, &inputs).unwrap();
        let want = run_graph(&gu, &inputs).unwrap();
        assert_eq!(got[0].shape(), want[0].shape());
        assert_eq!(got[0].dtype(), want[0].dtype());
        assert_bit_equal(&got[0], &want[0]);
    }

    // Mixed F32 x F32 with F64 bias promotes to F64 and matches unfused.
    let mut gm = Graph::new();
    let ma = gm.input("a", &[2, 3], DType::F32).unwrap();
    let mb = gm.input("b", &[3, 4], DType::F32).unwrap();
    let mc = gm.input("bias", &[4], DType::F64).unwrap();
    let my = gm.matmul_bias(ma, mb, mc).unwrap();
    gm.set_outputs(&[my]).unwrap();
    let mut gu = Graph::new();
    let ua = gu.input("a", &[2, 3], DType::F32).unwrap();
    let ub = gu.input("b", &[3, 4], DType::F32).unwrap();
    let uc = gu.input("bias", &[4], DType::F64).unwrap();
    let um = gu.matmul(ua, ub).unwrap();
    let uy = gu.add_op(um, uc).unwrap();
    gu.set_outputs(&[uy]).unwrap();
    let ins = [
        seeded_dtype(&[2, 3], 150, DType::F32),
        seeded_dtype(&[3, 4], 151, DType::F32),
        seeded_dtype(&[4], 152, DType::F64),
    ];
    let got = run_graph(&gm, &ins).unwrap();
    let want = run_graph(&gu, &ins).unwrap();
    assert_eq!(got[0].dtype(), DType::F64);
    assert_bit_equal(&got[0], &want[0]);
}

#[test]
fn matmul_bias_fusion_rules_and_mlp_order() {
    // Terminal add(matmul, bias) fuses into MatMulBias and stays bit-exact.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.constant(seeded(&[3, 4], 5));
    let b = g.constant(seeded(&[4], 6));
    let mm = g.matmul(x, w).unwrap();
    let y = g.add_op(mm, b).unwrap();
    g.set_outputs(&[y]).unwrap();
    let xv = seeded(&[2, 3], 7);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    let rep = optimize(&mut g);
    assert_eq!(rep.passes.matmul_bias_fused, 1, "{:?}", rep);
    assert_eq!(rep.fused_groups, 0, "{:?}", rep);
    assert!(matches!(g.node(y).unwrap().op, Op::MatMulBias));
    assert_eq!(g.node(y).unwrap().inputs, vec![x, w, b]);
    assert_eq!(g.stats().matmul_biases, 1);
    assert_eq!(g.stats().matmuls, 0);
    assert_eq!(g.stats().elementwise, 0);
    let after = run_graph(&g, &[xv.clone()]).unwrap();
    assert_bit_equal(&before[0], &after[0]);
    let rep2 = optimize(&mut g);
    assert_eq!(rep2.passes.matmul_bias_fused, 0, "{:?}", rep2);

    // Swapped add(bias, matmul) is not fused (addition order preserved).
    let mut gs = Graph::new();
    let sx = gs.input("x", &[2, 3], DType::F32).unwrap();
    let sw = gs.constant(seeded(&[3, 4], 5));
    let sb = gs.constant(seeded(&[4], 6));
    let smm = gs.matmul(sx, sw).unwrap();
    let sy = gs.add_op(sb, smm).unwrap();
    gs.set_outputs(&[sy]).unwrap();
    let s_before = run_graph(&gs, &[xv.clone()]).unwrap();
    let srep = optimize(&mut gs);
    assert_eq!(srep.passes.matmul_bias_fused, 0, "{:?}", srep);
    assert_eq!(gs.stats().matmul_biases, 0);
    assert!(matches!(
        gs.node(sy).unwrap().op,
        Op::Binary(ElemBinary::Add)
    ));
    let s_after = run_graph(&gs, &[xv.clone()]).unwrap();
    assert_bit_equal(&s_before[0], &s_after[0]);

    // Duplicate operand add(matmul, matmul) is not fused.
    let mut gd = Graph::new();
    let dx = gd.input("x", &[2, 3], DType::F32).unwrap();
    let dw = gd.constant(seeded(&[3, 4], 5));
    let dmm = gd.matmul(dx, dw).unwrap();
    let dy = gd.add_op(dmm, dmm).unwrap();
    gd.set_outputs(&[dy]).unwrap();
    let d_before = run_graph(&gd, &[xv.clone()]).unwrap();
    let drep = optimize(&mut gd);
    assert_eq!(drep.passes.matmul_bias_fused, 0, "{:?}", drep);
    assert_eq!(gd.stats().matmul_biases, 0);
    let d_after = run_graph(&gd, &[xv.clone()]).unwrap();
    assert_bit_equal(&d_before[0], &d_after[0]);

    // A matmul with another consumer (fan-out) is not fused.
    let mut gf = Graph::new();
    let fx = gf.input("x", &[2, 3], DType::F32).unwrap();
    let fw = gf.constant(seeded(&[3, 4], 5));
    let fb = gf.constant(seeded(&[4], 6));
    let fmm = gf.matmul(fx, fw).unwrap();
    let fy = gf.add_op(fmm, fb).unwrap();
    let fz = gf.scalar(ScalarOp::Mul, fmm, 2.0).unwrap();
    gf.set_outputs(&[fy, fz]).unwrap();
    let f_before = run_graph(&gf, &[xv.clone()]).unwrap();
    let frep = optimize(&mut gf);
    assert_eq!(frep.passes.matmul_bias_fused, 0, "{:?}", frep);
    assert_eq!(gf.stats().matmul_biases, 0);
    let f_after = run_graph(&gf, &[xv.clone()]).unwrap();
    for (a, b) in f_before.iter().zip(f_after.iter()) {
        assert_close(a, b, 1e-5, 1e-6);
    }

    // A matmul that is itself a graph output is not fused.
    let mut go = Graph::new();
    let ox = go.input("x", &[2, 3], DType::F32).unwrap();
    let ow = go.constant(seeded(&[3, 4], 5));
    let ob = go.constant(seeded(&[4], 6));
    let omm = go.matmul(ox, ow).unwrap();
    let oy = go.add_op(omm, ob).unwrap();
    go.set_outputs(&[omm, oy]).unwrap();
    let o_before = run_graph(&go, &[xv.clone()]).unwrap();
    let orep = optimize(&mut go);
    assert_eq!(orep.passes.matmul_bias_fused, 0, "{:?}", orep);
    assert_eq!(go.stats().matmul_biases, 0);
    let o_after = run_graph(&go, &[xv.clone()]).unwrap();
    for (a, b) in o_before.iter().zip(o_after.iter()) {
        assert_bit_equal(a, b);
    }

    // Elementwise fusion runs first and produces one FusedElem group; the
    // single-use matmul feeding its add+relu expression is then folded into
    // MatMulBiasAct, consuming the group.
    let mut ge = Graph::new();
    let ex = ge.input("x", &[2, 3], DType::F32).unwrap();
    let ew = ge.constant(seeded(&[3, 4], 5));
    let eb = ge.constant(seeded(&[4], 6));
    let emm = ge.matmul(ex, ew).unwrap();
    let eadd = ge.add_op(emm, eb).unwrap();
    let erelu = ge.unary(ElemUnary::Relu, eadd).unwrap();
    ge.set_outputs(&[erelu]).unwrap();
    let e_before = run_graph(&ge, &[xv.clone()]).unwrap();
    let erep = optimize(&mut ge);
    assert_eq!(erep.passes.matmul_bias_fused, 0, "{:?}", erep);
    assert_eq!(erep.passes.matmul_bias_act_fused, 1, "{:?}", erep);
    assert_eq!(erep.passes.fused, 1, "{:?}", erep);
    assert_eq!(erep.fused_groups, 0, "{:?}", erep);
    assert!(matches!(
        ge.node(erelu).unwrap().op,
        Op::MatMulBiasAct {
            act: ElemUnary::Relu
        }
    ));
    assert_eq!(ge.node(erelu).unwrap().inputs, vec![ex, ew, eb]);
    assert_eq!(ge.stats().fused, 0);
    assert_eq!(ge.stats().matmul_biases, 1);
    assert_eq!(ge.stats().matmuls, 0);
    let e_after = run_graph(&ge, &[xv.clone()]).unwrap();
    assert_bit_equal(&e_before[0], &e_after[0]);

    // Two-layer MLP: first add+relu becomes MatMulBiasAct(Relu), terminal bias
    // add becomes MatMulBias; results are bit-identical to the unfused graph.
    let mut g = Graph::new();
    let x = g.input("x", &[4, 8], DType::F32).unwrap();
    let w1 = g.constant(seeded(&[8, 12], 21));
    let b1 = g.constant(seeded(&[12], 22));
    let w2 = g.constant(seeded(&[12, 6], 23));
    let b2 = g.constant(seeded(&[6], 24));
    let mm1 = g.matmul(x, w1).unwrap();
    let a1 = g.add_op(mm1, b1).unwrap();
    let h = g.unary(ElemUnary::Relu, a1).unwrap();
    let mm2 = g.matmul(h, w2).unwrap();
    let y = g.add_op(mm2, b2).unwrap();
    g.set_outputs(&[y]).unwrap();
    let xv = seeded(&[4, 8], 25);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    let rep = optimize(&mut g);
    assert_eq!(rep.passes.matmul_bias_fused, 1, "{:?}", rep);
    assert_eq!(rep.passes.matmul_bias_act_fused, 1, "{:?}", rep);
    assert_eq!(rep.passes.fused, 1, "{:?}", rep);
    assert_eq!(rep.fused_groups, 0, "{:?}", rep);
    let st = g.stats();
    assert_eq!(st.matmul_biases, 2);
    assert_eq!(st.fused, 0);
    assert_eq!(st.matmuls, 0);
    assert!(matches!(
        g.node(h).unwrap().op,
        Op::MatMulBiasAct {
            act: ElemUnary::Relu
        }
    ));
    assert!(matches!(g.node(y).unwrap().op, Op::MatMulBias));
    let after = run_graph(&g, &[xv.clone()]).unwrap();
    assert_bit_equal(&before[0], &after[0]);
}

#[test]
fn matmul_bias_kernel_plan_backends_and_json() {
    let cpu = detect_cpu();

    // F32 2-D selects the fused epilogue kernel on AVX hosts.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.constant(seeded(&[3, 4], 11));
    let b = g.constant(seeded(&[4], 12));
    let y = g.matmul_bias(x, w, b).unwrap();
    g.set_outputs(&[y]).unwrap();
    let key = select_kernel(&g, y, &cpu).unwrap();
    assert_eq!(key.dtype, DType::F32);
    assert_eq!(key.lhs_dtype, Some(DType::F32));
    assert_eq!(key.rhs_dtype, Some(DType::F32));
    assert_eq!(key.shape, vec![2, 4]);
    if cpu.features.avx {
        assert_eq!(key.class, KernelClass::MatMulBiasF32Avx);
        assert_eq!(key.variant, "avx1-gemm+epilogue-bias");
    } else {
        assert_eq!(key.class, KernelClass::MatMulBiasGeneric);
        assert_eq!(key.variant, "generic-fallback-matmul+add");
    }

    // F64 2-D and batched F32 select their documented fallback classes.
    let mut g64 = Graph::new();
    let a64 = g64.input("a", &[2, 2], DType::F64).unwrap();
    let b64 = g64.input("b", &[2, 2], DType::F64).unwrap();
    let bias64 = g64.input("bias", &[2], DType::F64).unwrap();
    let y64 = g64.matmul_bias(a64, b64, bias64).unwrap();
    g64.set_outputs(&[y64]).unwrap();
    let k64 = select_kernel(&g64, y64, &cpu).unwrap();
    assert_eq!(k64.class, KernelClass::MatMulBiasF64);
    assert_eq!(k64.variant, "f64-fallback-matmul+add");

    let mut gb = Graph::new();
    let a3 = gb.input("a", &[2, 2, 3], DType::F32).unwrap();
    let b3 = gb.input("b", &[3, 4], DType::F32).unwrap();
    let bias = gb.input("bias", &[4], DType::F32).unwrap();
    let yb = gb.matmul_bias(a3, b3, bias).unwrap();
    gb.set_outputs(&[yb]).unwrap();
    let kb = select_kernel(&gb, yb, &cpu).unwrap();
    assert_eq!(kb.class, KernelClass::MatMulBiasGeneric);
    assert_eq!(kb.variant, "generic-fallback-matmul+add");

    // CompiledGraph optimizes an unfused matmul + add into MatMulBias;
    // legacy and UIR backends agree bit for bit and share cache statistics.
    let mut gu = Graph::new();
    let ux = gu.input("x", &[2, 3], DType::F32).unwrap();
    let uw = gu.constant(seeded(&[3, 4], 11));
    let ub = gu.constant(seeded(&[4], 12));
    let umm = gu.matmul(ux, uw).unwrap();
    let uy = gu.add_op(umm, ub).unwrap();
    gu.set_outputs(&[uy]).unwrap();
    let xv = seeded(&[2, 3], 13);
    let reference = run_graph(&gu, &[xv.clone()]).unwrap();

    let mut c = CompiledGraph::compile(&gu).unwrap();
    c.validate().unwrap();
    assert_eq!(c.report.passes.matmul_bias_fused, 1);
    assert_eq!(c.graph.stats().matmul_biases, 1);
    let classes = c.kernel_plan.class_counts();
    assert!(
        classes.contains_key(&KernelClass::MatMulBiasF32Avx)
            || classes.contains_key(&KernelClass::MatMulBiasGeneric)
            || classes.contains_key(&KernelClass::MatMulBiasF64),
        "{:?}",
        classes
    );
    assert_eq!(c.kernel_plan.len(), 1);
    let outs_legacy = c.run_legacy(&[xv.clone()]).unwrap();
    assert_bit_equal(&outs_legacy[0], &reference[0]);
    let stats_legacy = c.last_stats().unwrap().clone();
    let misses = c.cache.misses();
    let hits = c.cache.hits();
    let outs_uir = c.run_uir(&[xv.clone()]).unwrap();
    assert_bit_equal(&outs_legacy[0], &outs_uir[0]);
    assert_eq!(stats_legacy, *c.last_stats().unwrap());
    assert_eq!(c.cache.misses(), misses);
    assert_eq!(c.cache.hits(), hits + c.kernel_plan.len());
    let outs_again = c.run_legacy(&[xv.clone()]).unwrap();
    assert_bit_equal(&outs_legacy[0], &outs_again[0]);
    assert_eq!(c.cache.misses(), misses);

    // UIR module lowered from the compiled graph carries Inst::MatMulBias.
    let (module, opt) = compile_graph_to_uir(&c.graph).unwrap();
    nyx_uir::verify(&module).unwrap();
    assert!(
        module.funcs[0]
            .values
            .iter()
            .any(|v| matches!(v.inst, nyx_uir::Inst::MatMulBias { .. })),
        "expected MatMulBias in lowered UIR"
    );
    assert_eq!(opt.functions_processed, 1);

    // JSON roundtrip preserves MatMulBias nodes and exact execution.
    let j = graph_to_json(&c.graph);
    let text = j.stringify();
    assert!(text.contains("\"matmul_bias\""), "{}", text);
    let g2 = graph_from_json(&j).unwrap();
    g2.validate().unwrap();
    assert_eq!(g2.stats().matmul_biases, 1);
    let out2 = run_graph(&g2, &[xv.clone()]).unwrap();
    assert_bit_equal(&outs_legacy[0], &out2[0]);
    assert_eq!(graph_to_json(&g2), j);
}

#[test]
fn softmax_scaled_fusion_rules_and_bit_exact_parity() {
    // --- Single-use scalar multiply feeding softmax fuses -------------------
    let mut g = Graph::new();
    let x = g.input("x", &[2, 4], DType::F32).unwrap();
    let s = g.scalar(ScalarOp::Mul, x, 0.125).unwrap();
    let y = g.softmax(s, 1).unwrap();
    g.set_outputs(&[y]).unwrap();
    g.validate().unwrap();
    let xv = seeded(&[2, 4], 91);
    let before = run_graph(&g, &[xv.clone()]).unwrap();

    let mut gu = Graph::new();
    let ux = gu.input("x", &[2, 4], DType::F32).unwrap();
    let us = gu.scalar(ScalarOp::Mul, ux, 0.125).unwrap();
    let uy = gu.softmax(us, 1).unwrap();
    gu.set_outputs(&[uy]).unwrap();
    let rep = optimize(&mut gu);
    assert_eq!(rep.passes.softmax_scaled_fused, 1, "{:?}", rep);
    assert_eq!(rep.fused_groups, 0, "{:?}", rep);
    assert!(rep.total_changes() >= 1, "{:?}", rep);
    assert!(matches!(
        gu.node(uy).unwrap().op,
        Op::SoftmaxScaled { axis: 1, scale } if scale.to_bits() == 0.125f64.to_bits()
    ));
    assert_eq!(gu.node(uy).unwrap().inputs, vec![ux]);
    assert_eq!(gu.stats().softmax, 1);
    assert_eq!(gu.stats().elementwise, 0);
    gu.validate().unwrap();
    let after = run_graph(&gu, &[xv.clone()]).unwrap();
    assert_bit_equal(&before[0], &after[0]);
    let rep2 = optimize(&mut gu);
    assert_eq!(rep2.passes.softmax_scaled_fused, 0, "{:?}", rep2);

    // Op equality uses bit-exact scale identity, so 0.0 != -0.0.
    assert_ne!(
        Op::SoftmaxScaled {
            axis: 1,
            scale: 0.0
        },
        Op::SoftmaxScaled {
            axis: 1,
            scale: -0.0
        }
    );

    // JSON roundtrip preserves SoftmaxScaled and exact execution.
    let j = graph_to_json(&gu);
    let text = j.stringify();
    assert!(text.contains("\"softmax_scaled\""), "{}", text);
    let g2 = graph_from_json(&j).unwrap();
    g2.validate().unwrap();
    assert!(matches!(
        g2.node(g2.outputs()[0]).unwrap().op,
        Op::SoftmaxScaled { axis: 1, scale } if scale.to_bits() == 0.125f64.to_bits()
    ));
    let out2 = run_graph(&g2, &[xv.clone()]).unwrap();
    assert_bit_equal(&after[0], &out2[0]);
    assert_eq!(graph_to_json(&g2), j);

    // CompiledGraph legacy + UIR dispatch, kernel class, and OpenCL rejection.
    let mut c = CompiledGraph::compile(&g).unwrap();
    c.validate().unwrap();
    assert_eq!(c.report.passes.softmax_scaled_fused, 1);
    assert!(matches!(
        c.graph.node(c.graph.outputs()[0]).unwrap().op,
        Op::SoftmaxScaled { axis: 1, scale } if scale.to_bits() == 0.125f64.to_bits()
    ));
    let legacy = c.run_legacy(&[xv.clone()]).unwrap();
    assert_bit_equal(&before[0], &legacy[0]);
    let uir = c.run_uir(&[xv.clone()]).unwrap();
    assert_bit_equal(&before[0], &uir[0]);
    let (module, opt) = compile_graph_to_uir(&c.graph).unwrap();
    nyx_uir::verify(&module).unwrap();
    assert!(module.funcs[0]
        .values
        .iter()
        .any(|v| matches!(v.inst, nyx_uir::Inst::SoftmaxScaled { .. })));
    assert_eq!(opt.functions_processed, 1);
    let cpu = detect_cpu();
    let key = select_kernel(&c.graph, c.graph.outputs()[0], &cpu).unwrap();
    assert_eq!(key.class, KernelClass::Softmax);
    assert!(matches!(
        check_gpu_supported(&c.graph),
        Err(AigError::UnsupportedOp(msg)) if msg.contains("softmax_scaled")
    ));
    // Different input values across repeated compiled runs stay bit-exact.
    let xv2 = seeded(&[2, 4], 92);
    let ref2 = run_graph(&g, &[xv2.clone()]).unwrap();
    assert_bit_equal(&ref2[0], &c.run_legacy(&[xv2.clone()]).unwrap()[0]);
    assert_bit_equal(&ref2[0], &c.run_uir(&[xv2.clone()]).unwrap()[0]);

    // --- Dtype / axis / non-multiple-of-vector widths parity ----------------
    let cases: Vec<(DType, Vec<usize>, usize, f64, Tensor)> = vec![
        (
            DType::F32,
            vec![3, 4],
            0,
            -2.5,
            seeded_dtype(&[3, 4], 101, DType::F32),
        ),
        (
            DType::F64,
            vec![2, 4],
            1,
            0.5,
            seeded_dtype(&[2, 4], 102, DType::F64),
        ),
        (
            DType::F64,
            vec![2, 3, 4],
            1,
            -0.75,
            seeded_dtype(&[2, 3, 4], 103, DType::F64),
        ),
        (
            DType::I64,
            vec![2, 4],
            1,
            2.0,
            i64t(&[2, 4], &[1, -2, 3, 4, 5, 6, -7, 8]),
        ),
        (
            DType::I64,
            vec![3, 4],
            0,
            0.5,
            i64t(&[3, 4], &[1, 2, 3, 4, -5, -6, 7, 8, 9, -10, 11, 12]),
        ),
        (
            DType::F32,
            vec![2, 37],
            1,
            0.75,
            seeded_dtype(&[2, 37], 104, DType::F32),
        ),
    ];
    for (idx, (dtype, shape, axis, scale, input)) in cases.into_iter().enumerate() {
        let mut g = Graph::new();
        let x = g.input("x", &shape, dtype).unwrap();
        let s = g.scalar(ScalarOp::Mul, x, scale).unwrap();
        let y = g.softmax(s, axis).unwrap();
        g.set_outputs(&[y]).unwrap();
        g.validate().unwrap();
        let before = run_graph(&g, &[input.clone()]).unwrap();
        let rep = optimize(&mut g);
        assert_eq!(rep.passes.softmax_scaled_fused, 1, "case {idx}: {:?}", rep);
        assert!(matches!(
            g.node(y).unwrap().op,
            Op::SoftmaxScaled { axis: a, .. } if a == axis
        ));
        g.validate().unwrap();
        let after = run_graph(&g, &[input.clone()]).unwrap();
        assert_eq!(after[0].shape(), before[0].shape(), "case {idx}");
        assert_eq!(after[0].dtype(), before[0].dtype(), "case {idx}");
        assert_bit_equal(&before[0], &after[0]);
    }

    // Edge values and scales on the contiguous F32 fast path.
    let edge_f32 = f32t(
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
    );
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
        let mut g = Graph::new();
        let x = g.input("x", &[2, 5], DType::F32).unwrap();
        let s = g.scalar(ScalarOp::Mul, x, scale).unwrap();
        let y = g.softmax(s, 1).unwrap();
        g.set_outputs(&[y]).unwrap();
        let before = run_graph(&g, &[edge_f32.clone()]).unwrap();
        let rep = optimize(&mut g);
        if scale.to_bits() == 1.0f64.to_bits() {
            // `x * 1` is simplified to `x` before scaled-softmax fusion.
            assert_eq!(
                rep.passes.softmax_scaled_fused, 0,
                "scale {scale}: {:?}",
                rep
            );
            assert!(matches!(g.node(y).unwrap().op, Op::Softmax { axis: 1 }));
        } else {
            assert_eq!(
                rep.passes.softmax_scaled_fused, 1,
                "scale {scale}: {:?}",
                rep
            );
            assert!(matches!(
                g.node(y).unwrap().op,
                Op::SoftmaxScaled { axis: 1, scale: got } if got.to_bits() == scale.to_bits()
            ));
        }
        let after = run_graph(&g, &[edge_f32.clone()]).unwrap();
        assert_bit_equal(&before[0], &after[0]);
    }

    // Edge values and scales on the F64 fallback path.
    let edge_f64 = f64t(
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
    );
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
        let mut g = Graph::new();
        let x = g.input("x", &[2, 5], DType::F64).unwrap();
        let s = g.scalar(ScalarOp::Mul, x, scale).unwrap();
        let y = g.softmax(s, 1).unwrap();
        g.set_outputs(&[y]).unwrap();
        let before = run_graph(&g, &[edge_f64.clone()]).unwrap();
        let rep = optimize(&mut g);
        let expect_fused = if scale.to_bits() == 1.0f64.to_bits() {
            0
        } else {
            1
        };
        assert_eq!(
            rep.passes.softmax_scaled_fused, expect_fused,
            "scale {scale}: {:?}",
            rep
        );
        let after = run_graph(&g, &[edge_f64.clone()]).unwrap();
        assert_bit_equal(&before[0], &after[0]);
    }

    // Non-contiguous view (transpose) feeding the fused last-axis path.
    let mut gt = Graph::new();
    let xt = gt.input("x", &[4, 3], DType::F32).unwrap();
    let tr = gt.transpose(xt, 0, 1).unwrap();
    let sm = gt.scalar(ScalarOp::Mul, tr, 0.125).unwrap();
    let yt = gt.softmax(sm, 1).unwrap();
    gt.set_outputs(&[yt]).unwrap();
    let xv_trans = seeded(&[4, 3], 123);
    let before = run_graph(&gt, &[xv_trans.clone()]).unwrap();
    let rep = optimize(&mut gt);
    assert_eq!(rep.passes.softmax_scaled_fused, 1, "{:?}", rep);
    assert!(matches!(gt.node(yt).unwrap().op, Op::SoftmaxScaled { .. }));
    let after = run_graph(&gt, &[xv_trans.clone()]).unwrap();
    assert_bit_equal(&before[0], &after[0]);

    // Constant input folds SoftmaxScaled to a constant bit-exactly.
    let mut gc = Graph::new();
    let cc = gc.constant(seeded(&[2, 4], 125));
    let yc = gc.softmax_scaled(cc, 1, 0.125).unwrap();
    gc.set_outputs(&[yc]).unwrap();
    let before = run_graph(&gc, &[]).unwrap();
    let rep = optimize(&mut gc);
    assert!(rep.passes.folded >= 1, "{:?}", rep);
    assert!(matches!(gc.node(yc).unwrap().op, Op::Const(_)));
    let after = run_graph(&gc, &[]).unwrap();
    assert_bit_equal(&before[0], &after[0]);

    // --- Fusion rules --------------------------------------------------------
    // Fan-out: scalar multiply used by softmax and another op is not fused.
    let mut gf = Graph::new();
    let fx = gf.input("x", &[2, 4], DType::F32).unwrap();
    let fs = gf.scalar(ScalarOp::Mul, fx, 0.5).unwrap();
    let fy = gf.softmax(fs, 1).unwrap();
    let fz = gf.mul_op(fs, fy).unwrap();
    gf.set_outputs(&[fz]).unwrap();
    let fxiv = seeded(&[2, 4], 130);
    let fbefore = run_graph(&gf, &[fxiv.clone()]).unwrap();
    let frep = optimize(&mut gf);
    assert_eq!(frep.passes.softmax_scaled_fused, 0, "{:?}", frep);
    assert!(matches!(gf.node(fy).unwrap().op, Op::Softmax { axis: 1 }));
    let fafter = run_graph(&gf, &[fxiv.clone()]).unwrap();
    assert_bit_equal(&fbefore[0], &fafter[0]);

    // Scalar multiply that is itself a graph output is not fused.
    let mut go = Graph::new();
    let ox = go.input("x", &[2, 4], DType::F32).unwrap();
    let os = go.scalar(ScalarOp::Mul, ox, 0.5).unwrap();
    let oy = go.softmax(os, 1).unwrap();
    go.set_outputs(&[oy, os]).unwrap();
    let obefore = run_graph(&go, &[fxiv.clone()]).unwrap();
    let orep = optimize(&mut go);
    assert_eq!(orep.passes.softmax_scaled_fused, 0, "{:?}", orep);
    assert!(matches!(go.node(oy).unwrap().op, Op::Softmax { axis: 1 }));
    let oafter = run_graph(&go, &[fxiv.clone()]).unwrap();
    for (a, b) in obefore.iter().zip(oafter.iter()) {
        assert_bit_equal(a, b);
    }

    // Other scalar operations feeding softmax are not fused.
    for (i, op) in [ScalarOp::Add, ScalarOp::Sub, ScalarOp::Div]
        .into_iter()
        .enumerate()
    {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 4], DType::F32).unwrap();
        let s = g.scalar(op, x, 0.5).unwrap();
        let y = g.softmax(s, 1).unwrap();
        g.set_outputs(&[y]).unwrap();
        let xv = seeded(&[2, 4], 140 + i as u64);
        let before = run_graph(&g, &[xv.clone()]).unwrap();
        let rep = optimize(&mut g);
        assert_eq!(rep.passes.softmax_scaled_fused, 0, "{:?}", rep);
        assert!(matches!(g.node(y).unwrap().op, Op::Softmax { axis: 1 }));
        let after = run_graph(&g, &[xv]).unwrap();
        assert_bit_equal(&before[0], &after[0]);
    }

    // Multiplication after softmax is not fused.
    let mut gsw = Graph::new();
    let swx = gsw.input("x", &[2, 4], DType::F32).unwrap();
    let swsm = gsw.softmax(swx, 1).unwrap();
    let swy = gsw.scalar(ScalarOp::Mul, swsm, 0.5).unwrap();
    gsw.set_outputs(&[swy]).unwrap();
    let sw_before = run_graph(&gsw, &[fxiv.clone()]).unwrap();
    let sw_rep = optimize(&mut gsw);
    assert_eq!(sw_rep.passes.softmax_scaled_fused, 0, "{:?}", sw_rep);
    assert!(matches!(
        gsw.node(swy).unwrap().op,
        Op::Scalar(ScalarOp::Mul, _)
    ));
    let sw_after = run_graph(&gsw, &[fxiv.clone()]).unwrap();
    assert_bit_equal(&sw_before[0], &sw_after[0]);

    // Inference rejects out-of-range axes and promotes integer inputs to F32.
    let mut gi = Graph::new();
    let ix = gi.input("x", &[2, 3], DType::F32).unwrap();
    assert!(gi.softmax_scaled(ix, 2, 0.5).is_err());
    let xi = gi.input("i", &[2, 3], DType::I64).unwrap();
    let si = gi.softmax_scaled(xi, 1, 0.5).unwrap();
    assert_eq!(gi.node(si).unwrap().dtype, DType::F32);
    let x64 = gi.input("f", &[2, 3], DType::F64).unwrap();
    let s64 = gi.softmax_scaled(x64, 1, 0.5).unwrap();
    assert_eq!(gi.node(s64).unwrap().dtype, DType::F64);
}

// ---------------------------------------------------------------------------
// MatMulBiasAct: inference, bit-exact parity, fusion rules, planning, JSON
// ---------------------------------------------------------------------------

fn all_elem_unary() -> [ElemUnary; 10] {
    [
        ElemUnary::Neg,
        ElemUnary::Abs,
        ElemUnary::Sqrt,
        ElemUnary::Exp,
        ElemUnary::Log,
        ElemUnary::Tanh,
        ElemUnary::Sigmoid,
        ElemUnary::Relu,
        ElemUnary::Gelu,
        ElemUnary::Silu,
    ]
}

fn f32_unary_kind(act: ElemUnary) -> nyx_tensor::F32UnaryOp {
    match act {
        ElemUnary::Neg => nyx_tensor::F32UnaryOp::Neg,
        ElemUnary::Abs => nyx_tensor::F32UnaryOp::Abs,
        ElemUnary::Sqrt => nyx_tensor::F32UnaryOp::Sqrt,
        ElemUnary::Exp => nyx_tensor::F32UnaryOp::Exp,
        ElemUnary::Log => nyx_tensor::F32UnaryOp::Log,
        ElemUnary::Tanh => nyx_tensor::F32UnaryOp::Tanh,
        ElemUnary::Sigmoid => nyx_tensor::F32UnaryOp::Sigmoid,
        ElemUnary::Relu => nyx_tensor::F32UnaryOp::Relu,
        ElemUnary::Gelu => nyx_tensor::F32UnaryOp::Gelu,
        ElemUnary::Silu => nyx_tensor::F32UnaryOp::Silu,
    }
}

fn any_matmul_bias_act(g: &Graph) -> bool {
    g.live_ids()
        .into_iter()
        .any(|id| matches!(g.node(id).unwrap().op, Op::MatMulBiasAct { .. }))
}

fn matmul_bias_act_pair(
    dtype: DType,
    a_shape: &[usize],
    b_shape: &[usize],
    bias_shape: &[usize],
    act: ElemUnary,
) -> (Graph, Graph) {
    let mut gm = Graph::new();
    let a = gm.input("a", a_shape, dtype).unwrap();
    let b = gm.input("b", b_shape, dtype).unwrap();
    let bias = gm.input("bias", bias_shape, dtype).unwrap();
    let y = gm.matmul_bias_act(a, b, bias, act).unwrap();
    gm.set_outputs(&[y]).unwrap();
    gm.validate().unwrap();

    let mut gu = Graph::new();
    let ua = gu.input("a", a_shape, dtype).unwrap();
    let ub = gu.input("b", b_shape, dtype).unwrap();
    let ubias = gu.input("bias", bias_shape, dtype).unwrap();
    let umm = gu.matmul_bias(ua, ub, ubias).unwrap();
    let uy = gu.unary(act, umm).unwrap();
    gu.set_outputs(&[uy]).unwrap();
    gu.validate().unwrap();
    (gm, gu)
}

#[test]
fn matmul_bias_act_inference_execution_and_errors() {
    // Builder node metadata for every unary act.
    for act in all_elem_unary() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3], DType::F32).unwrap();
        let w = g.input("w", &[3, 4], DType::F32).unwrap();
        let b = g.input("b", &[4], DType::F32).unwrap();
        let y = g.matmul_bias_act(x, w, b, act).unwrap();
        let node = g.node(y).unwrap();
        assert_eq!(node.shape, vec![2, 4]);
        assert_eq!(node.dtype, DType::F32);
        assert_eq!(node.inputs, vec![x, w, b]);
        assert_eq!(node.op.op_name(), "matmul_bias_act");
        assert_eq!(node.op.category(), OpCategory::MatMulBias);
        assert!(matches!(node.op, Op::MatMulBiasAct { act: a } if a == act));
        let st = g.stats();
        assert_eq!(st.matmul_biases, 1);
        assert_eq!(st.matmuls, 0);
        assert_eq!(st.elementwise, 0);
    }

    // Broadcast bias, F64, mixed dtype promotion, batched and 1-D contraction.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.input("w", &[3, 4], DType::F32).unwrap();
    let b2 = g.input("b2", &[1, 4], DType::F32).unwrap();
    let y2 = g.matmul_bias_act(x, w, b2, ElemUnary::Relu).unwrap();
    assert_eq!(g.node(y2).unwrap().shape, vec![2, 4]);

    let mut g64 = Graph::new();
    let a64 = g64.input("a", &[2, 3], DType::F64).unwrap();
    let w64 = g64.constant(seeded_dtype(&[3, 4], 41, DType::F64));
    let b64 = g64.constant(seeded_dtype(&[4], 42, DType::F64));
    let y64 = g64.matmul_bias_act(a64, w64, b64, ElemUnary::Gelu).unwrap();
    assert_eq!(g64.node(y64).unwrap().shape, vec![2, 4]);
    assert_eq!(g64.node(y64).unwrap().dtype, DType::F64);

    let mut gmix = Graph::new();
    let am = gmix.input("a", &[2, 3], DType::F32).unwrap();
    let wm = gmix.input("w", &[3, 4], DType::F32).unwrap();
    let bm = gmix.input("b", &[4], DType::F64).unwrap();
    let ym = gmix.matmul_bias_act(am, wm, bm, ElemUnary::Tanh).unwrap();
    assert_eq!(gmix.node(ym).unwrap().shape, vec![2, 4]);
    assert_eq!(gmix.node(ym).unwrap().dtype, DType::F64);

    let mut gb = Graph::new();
    let a3 = gb.input("a", &[2, 2, 3], DType::F32).unwrap();
    let b3 = gb.input("b", &[3, 5], DType::F32).unwrap();
    let bias5 = gb.input("bias", &[5], DType::F32).unwrap();
    let yb = gb
        .matmul_bias_act(a3, b3, bias5, ElemUnary::Sigmoid)
        .unwrap();
    assert_eq!(gb.node(yb).unwrap().shape, vec![2, 2, 5]);

    let mut gv = Graph::new();
    let v = gv.input("v", &[4], DType::F32).unwrap();
    let sb = gv.constant(scalar_f32(2.25));
    let yv = gv.matmul_bias_act(v, v, sb, ElemUnary::Silu).unwrap();
    assert_eq!(gv.node(yv).unwrap().shape, Vec::<usize>::new());
    assert_eq!(gv.node(yv).unwrap().dtype, DType::F32);

    // Errors: inner-dimension mismatch, unbroadcastable bias, wrong arity.
    let mut ge = Graph::new();
    let ex = ge.input("x", &[2, 3], DType::F32).unwrap();
    let ew = ge.input("w", &[3, 4], DType::F32).unwrap();
    let eb = ge.input("b", &[4], DType::F32).unwrap();
    let bad_k = ge.input("bad_k", &[2, 4], DType::F32).unwrap();
    let bad_b = ge.input("bad_b", &[3], DType::F32).unwrap();
    assert!(ge.matmul_bias_act(ex, bad_k, eb, ElemUnary::Relu).is_err());
    assert!(ge.matmul_bias_act(ex, ew, bad_b, ElemUnary::Relu).is_err());
    assert!(ge
        .add(
            Op::MatMulBiasAct {
                act: ElemUnary::Relu
            },
            &[ex, ew]
        )
        .is_err());
    assert!(ge
        .add(
            Op::MatMulBiasAct {
                act: ElemUnary::Relu
            },
            &[ex, ew, eb, ex]
        )
        .is_err());
    assert!(ge.matmul_bias_act(ex, ew, eb, ElemUnary::Relu).is_ok());

    // Bit-exact parity with act(matmul_bias(a, b, bias)) across every act,
    // both dtypes, broadcast bias, batched and 1-D contraction.
    let cases: [(DType, Vec<usize>, Vec<usize>, Vec<usize>, u64); 5] = [
        (DType::F32, vec![2, 3], vec![3, 4], vec![4], 100),
        (DType::F32, vec![2, 3], vec![3, 4], vec![1, 4], 110),
        (DType::F64, vec![2, 3], vec![3, 4], vec![4], 120),
        (DType::F32, vec![2, 2, 3], vec![3, 4], vec![4], 130),
        (DType::F32, vec![4], vec![4], vec![], 140),
    ];
    for act in all_elem_unary() {
        for (dtype, a_shape, b_shape, bias_shape, seed) in &cases {
            let (gm, gu) = matmul_bias_act_pair(*dtype, a_shape, b_shape, bias_shape, act);
            let av = if a_shape.is_empty() {
                Tensor::scalar(1.5, *dtype)
            } else {
                seeded_dtype(a_shape, *seed, *dtype)
            };
            let bv = if b_shape.is_empty() {
                Tensor::scalar(-0.5, *dtype)
            } else {
                seeded_dtype(b_shape, *seed + 1, *dtype)
            };
            let cv = if bias_shape.is_empty() {
                Tensor::scalar(2.25, *dtype)
            } else {
                seeded_dtype(bias_shape, *seed + 2, *dtype)
            };
            let inputs = [av.clone(), bv.clone(), cv.clone()];
            let got = run_graph(&gm, &inputs).unwrap();
            let want = run_graph(&gu, &inputs).unwrap();
            assert_eq!(got[0].shape(), want[0].shape());
            assert_eq!(got[0].dtype(), want[0].dtype());
            assert_bit_equal(&got[0], &want[0]);
            if *dtype == DType::F32 {
                let direct =
                    nyx_tensor::matmul_bias_act(&av, &bv, &cv, f32_unary_kind(act)).unwrap();
                assert_eq!(
                    got[0].to_raw_bytes(),
                    direct.to_raw_bytes(),
                    "direct tensor mismatch for {:?} {:?}",
                    act,
                    (a_shape, b_shape, bias_shape)
                );
            }
        }
    }

    // Mixed F32 x F32 with F64 bias promotes to F64 and matches unfused.
    let mut gm = Graph::new();
    let ma = gm.input("a", &[2, 3], DType::F32).unwrap();
    let mb = gm.input("b", &[3, 4], DType::F32).unwrap();
    let mc = gm.input("bias", &[4], DType::F64).unwrap();
    let my = gm.matmul_bias_act(ma, mb, mc, ElemUnary::Relu).unwrap();
    gm.set_outputs(&[my]).unwrap();
    let mut gu = Graph::new();
    let ua = gu.input("a", &[2, 3], DType::F32).unwrap();
    let ub = gu.input("b", &[3, 4], DType::F32).unwrap();
    let uc = gu.input("bias", &[4], DType::F64).unwrap();
    let um = gu.matmul(ua, ub).unwrap();
    let up = gu.add_op(um, uc).unwrap();
    let uy = gu.unary(ElemUnary::Relu, up).unwrap();
    gu.set_outputs(&[uy]).unwrap();
    let ins = [
        seeded_dtype(&[2, 3], 150, DType::F32),
        seeded_dtype(&[3, 4], 151, DType::F32),
        seeded_dtype(&[4], 152, DType::F64),
    ];
    let got = run_graph(&gm, &ins).unwrap();
    let want = run_graph(&gu, &ins).unwrap();
    assert_eq!(got[0].dtype(), DType::F64);
    assert_bit_equal(&got[0], &want[0]);

    // Edge values (NaN, infinities, signed zeros) stay bit-identical between
    // the fused epilogue and the standalone activation for every act.
    let a_edge = Tensor::from_slice_f32(
        &[2, 3],
        &[
            f32::NAN,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0e-30,
            7.5,
        ],
    )
    .unwrap();
    let b_edge = Tensor::from_slice_f32(
        &[3, 4],
        &[
            1.0,
            -1.0,
            0.0,
            0.5,
            f32::INFINITY,
            2.0,
            -3.0,
            0.0,
            -0.0,
            1.0e-20,
            1.0,
            -1.0,
        ],
    )
    .unwrap();
    let c_edge = Tensor::from_slice_f32(&[4], &[f32::NAN, -0.0, 0.0, f32::NEG_INFINITY]).unwrap();
    for act in all_elem_unary() {
        let (gm, gu) = matmul_bias_act_pair(DType::F32, &[2, 3], &[3, 4], &[4], act);
        let inputs = [a_edge.clone(), b_edge.clone(), c_edge.clone()];
        let got = run_graph(&gm, &inputs).unwrap();
        let want = run_graph(&gu, &inputs).unwrap();
        assert_eq!(
            got[0].to_raw_bytes(),
            want[0].to_raw_bytes(),
            "edge parity failed for {:?}",
            act
        );
    }
}

#[test]
fn matmul_bias_act_fusion_rules_and_mlp_order() {
    // A builder-created MatMulBiasAct is stable under optimization.
    let mut gd = Graph::new();
    let dx = gd.input("x", &[2, 3], DType::F32).unwrap();
    let dw = gd.constant(seeded(&[3, 4], 5));
    let db = gd.constant(seeded(&[4], 6));
    let dy = gd.matmul_bias_act(dx, dw, db, ElemUnary::Silu).unwrap();
    gd.set_outputs(&[dy]).unwrap();
    let dxv = seeded(&[2, 3], 7);
    let d_before = run_graph(&gd, &[dxv.clone()]).unwrap();
    let drep = optimize(&mut gd);
    assert_eq!(drep.passes.matmul_bias_act_fused, 0, "{:?}", drep);
    assert!(matches!(
        gd.node(dy).unwrap().op,
        Op::MatMulBiasAct {
            act: ElemUnary::Silu
        }
    ));
    let d_after = run_graph(&gd, &[dxv.clone()]).unwrap();
    assert_bit_equal(&d_before[0], &d_after[0]);

    // Raw Unary(act, MatMulBias) fuses for every act and is bit-exact.
    for act in all_elem_unary() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3], DType::F32).unwrap();
        let w = g.constant(seeded(&[3, 4], 5));
        let b = g.constant(seeded(&[4], 6));
        let mm = g.matmul_bias(x, w, b).unwrap();
        let y = g.unary(act, mm).unwrap();
        g.set_outputs(&[y]).unwrap();
        let xv = seeded(&[2, 3], 7);
        let before = run_graph(&g, &[xv.clone()]).unwrap();
        let rep = optimize(&mut g);
        assert_eq!(rep.passes.matmul_bias_act_fused, 1, "{:?} {:?}", act, rep);
        assert_eq!(rep.passes.matmul_bias_fused, 0, "{:?} {:?}", act, rep);
        assert_eq!(rep.passes.fused, 0, "{:?} {:?}", act, rep);
        assert!(matches!(g.node(y).unwrap().op, Op::MatMulBiasAct { act: a } if a == act));
        assert_eq!(g.node(y).unwrap().inputs, vec![x, w, b]);
        let after = run_graph(&g, &[xv.clone()]).unwrap();
        assert_bit_equal(&before[0], &after[0]);
        let rep2 = optimize(&mut g);
        assert_eq!(rep2.passes.matmul_bias_act_fused, 0, "{:?}", rep2);
    }

    // Raw unary over add(matmul, bias) handled directly by the pass.
    for act in all_elem_unary() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3], DType::F32).unwrap();
        let w = g.constant(seeded(&[3, 4], 5));
        let b = g.constant(seeded(&[4], 6));
        let mm = g.matmul(x, w).unwrap();
        let add = g.add_op(mm, b).unwrap();
        let y = g.unary(act, add).unwrap();
        g.set_outputs(&[y]).unwrap();
        let xv = seeded(&[2, 3], 7);
        let before = run_graph(&g, &[xv.clone()]).unwrap();
        assert_eq!(fuse_matmul_bias_act(&mut g), 1, "{:?}", act);
        assert!(matches!(g.node(y).unwrap().op, Op::MatMulBiasAct { act: a } if a == act));
        assert_eq!(g.node(y).unwrap().inputs, vec![x, w, b]);
        eliminate_dead(&mut g);
        g.validate().unwrap();
        let after = run_graph(&g, &[xv.clone()]).unwrap();
        assert_bit_equal(&before[0], &after[0]);
    }

    // Fused-elementwise chain act(add(matmul, bias)) through optimize: all acts
    // take the FusedElem path and end as MatMulBiasAct with bit-exact output.
    for act in all_elem_unary() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3], DType::F32).unwrap();
        let w = g.constant(seeded(&[3, 4], 5));
        let b = g.constant(seeded(&[4], 6));
        let mm = g.matmul(x, w).unwrap();
        let add = g.add_op(mm, b).unwrap();
        let y = g.unary(act, add).unwrap();
        g.set_outputs(&[y]).unwrap();
        let xv = seeded(&[2, 3], 7);
        let before = run_graph(&g, &[xv.clone()]).unwrap();
        let rep = optimize(&mut g);
        assert_eq!(rep.passes.matmul_bias_act_fused, 1, "{:?} {:?}", act, rep);
        assert_eq!(rep.passes.matmul_bias_fused, 0, "{:?} {:?}", act, rep);
        assert_eq!(rep.passes.fused, 1, "{:?} {:?}", act, rep);
        assert_eq!(rep.fused_groups, 0, "{:?} {:?}", act, rep);
        assert!(matches!(g.node(y).unwrap().op, Op::MatMulBiasAct { act: a } if a == act));
        assert_eq!(g.node(y).unwrap().inputs, vec![x, w, b]);
        let st = g.stats();
        assert_eq!(st.matmul_biases, 1);
        assert_eq!(st.fused, 0);
        assert_eq!(st.matmuls, 0);
        let after = run_graph(&g, &[xv.clone()]).unwrap();
        assert_bit_equal(&before[0], &after[0]);
        let rep2 = optimize(&mut g);
        assert_eq!(rep2.passes.matmul_bias_act_fused, 0, "{:?}", rep2);
    }

    // Same-shape bias chain also fuses from the FusedElem pattern.
    let mut gs = Graph::new();
    let sx = gs.input("x", &[2, 4], DType::F64).unwrap();
    let sw = gs.constant(seeded_dtype(&[4, 4], 15, DType::F64));
    let sb = gs.constant(seeded_dtype(&[2, 4], 16, DType::F64));
    let smm = gs.matmul(sx, sw).unwrap();
    let sadd = gs.add_op(smm, sb).unwrap();
    let sy = gs.unary(ElemUnary::Tanh, sadd).unwrap();
    gs.set_outputs(&[sy]).unwrap();
    let sxv = seeded_dtype(&[2, 4], 17, DType::F64);
    let s_before = run_graph(&gs, &[sxv.clone()]).unwrap();
    let srep = optimize(&mut gs);
    assert_eq!(srep.passes.matmul_bias_act_fused, 1, "{:?}", srep);
    assert_eq!(srep.passes.matmul_bias_fused, 0, "{:?}", srep);
    assert!(matches!(
        gs.node(sy).unwrap().op,
        Op::MatMulBiasAct {
            act: ElemUnary::Tanh
        }
    ));
    let s_after = run_graph(&gs, &[sxv]).unwrap();
    assert_bit_equal(&s_before[0], &s_after[0]);

    // Skip: matmul with another consumer (fan-out).
    let mut gf = Graph::new();
    let fx = gf.input("x", &[2, 3], DType::F32).unwrap();
    let fw = gf.constant(seeded(&[3, 4], 5));
    let fb = gf.constant(seeded(&[4], 6));
    let fmm = gf.matmul(fx, fw).unwrap();
    let fadd = gf.add_op(fmm, fb).unwrap();
    let fy = gf.unary(ElemUnary::Relu, fadd).unwrap();
    let fz = gf.scalar(ScalarOp::Mul, fmm, 2.0).unwrap();
    gf.set_outputs(&[fy, fz]).unwrap();
    let f_before = run_graph(&gf, &[dxv.clone()]).unwrap();
    let frep = optimize(&mut gf);
    assert_eq!(frep.passes.matmul_bias_act_fused, 0, "{:?}", frep);
    assert!(!any_matmul_bias_act(&gf));
    let f_after = run_graph(&gf, &[dxv.clone()]).unwrap();
    for (a, b) in f_before.iter().zip(f_after.iter()) {
        assert_bit_equal(a, b);
    }

    // Skip: add with another consumer (fan-out).
    let mut ga = Graph::new();
    let ax = ga.input("x", &[2, 3], DType::F32).unwrap();
    let aw = ga.constant(seeded(&[3, 4], 5));
    let ab = ga.constant(seeded(&[4], 6));
    let amm = ga.matmul(ax, aw).unwrap();
    let aadd = ga.add_op(amm, ab).unwrap();
    let ay = ga.unary(ElemUnary::Relu, aadd).unwrap();
    let az = ga.scalar(ScalarOp::Mul, aadd, 2.0).unwrap();
    ga.set_outputs(&[ay, az]).unwrap();
    let a_before = run_graph(&ga, &[dxv.clone()]).unwrap();
    let arep = optimize(&mut ga);
    assert_eq!(arep.passes.matmul_bias_act_fused, 0, "{:?}", arep);
    assert!(!any_matmul_bias_act(&ga));
    let a_after = run_graph(&ga, &[dxv.clone()]).unwrap();
    for (a, b) in a_before.iter().zip(a_after.iter()) {
        assert_bit_equal(a, b);
    }

    // Skip: matmul itself is also a graph output.
    let mut go = Graph::new();
    let ox = go.input("x", &[2, 3], DType::F32).unwrap();
    let ow = go.constant(seeded(&[3, 4], 5));
    let ob = go.constant(seeded(&[4], 6));
    let omm = go.matmul(ox, ow).unwrap();
    let oadd = go.add_op(omm, ob).unwrap();
    let oy = go.unary(ElemUnary::Relu, oadd).unwrap();
    go.set_outputs(&[omm, oy]).unwrap();
    let o_before = run_graph(&go, &[dxv.clone()]).unwrap();
    let orep = optimize(&mut go);
    assert_eq!(orep.passes.matmul_bias_act_fused, 0, "{:?}", orep);
    assert!(!any_matmul_bias_act(&go));
    let o_after = run_graph(&go, &[dxv.clone()]).unwrap();
    for (a, b) in o_before.iter().zip(o_after.iter()) {
        assert_bit_equal(a, b);
    }

    // Skip: reversed add(bias, matmul) operand order.
    let mut gr = Graph::new();
    let rx = gr.input("x", &[2, 3], DType::F32).unwrap();
    let rw = gr.constant(seeded(&[3, 4], 5));
    let rb = gr.constant(seeded(&[4], 6));
    let rmm = gr.matmul(rx, rw).unwrap();
    let radd = gr.add_op(rb, rmm).unwrap();
    let ry = gr.unary(ElemUnary::Relu, radd).unwrap();
    gr.set_outputs(&[ry]).unwrap();
    let r_before = run_graph(&gr, &[dxv.clone()]).unwrap();
    let rrep = optimize(&mut gr);
    assert_eq!(rrep.passes.matmul_bias_act_fused, 0, "{:?}", rrep);
    assert!(!any_matmul_bias_act(&gr));
    let r_after = run_graph(&gr, &[dxv.clone()]).unwrap();
    assert_bit_equal(&r_before[0], &r_after[0]);

    // Skip: unary over matmul without a bias, and non-add binary inner.
    let mut gn = Graph::new();
    let nx = gn.input("x", &[2, 3], DType::F32).unwrap();
    let nw = gn.constant(seeded(&[3, 4], 5));
    let nmm = gn.matmul(nx, nw).unwrap();
    let ny = gn.unary(ElemUnary::Relu, nmm).unwrap();
    gn.set_outputs(&[ny]).unwrap();
    let n_before = run_graph(&gn, &[dxv.clone()]).unwrap();
    let nrep = optimize(&mut gn);
    assert_eq!(nrep.passes.matmul_bias_act_fused, 0, "{:?}", nrep);
    assert!(!any_matmul_bias_act(&gn));
    let n_after = run_graph(&gn, &[dxv.clone()]).unwrap();
    assert_bit_equal(&n_before[0], &n_after[0]);

    let mut gsub = Graph::new();
    let ux = gsub.input("x", &[2, 3], DType::F32).unwrap();
    let uw = gsub.constant(seeded(&[3, 4], 5));
    let ub = gsub.constant(seeded(&[4], 6));
    let umm = gsub.matmul(ux, uw).unwrap();
    let usub = gsub.sub_op(umm, ub).unwrap();
    let uy = gsub.unary(ElemUnary::Relu, usub).unwrap();
    gsub.set_outputs(&[uy]).unwrap();
    let u_before = run_graph(&gsub, &[dxv.clone()]).unwrap();
    let urep = optimize(&mut gsub);
    assert_eq!(urep.passes.matmul_bias_act_fused, 0, "{:?}", urep);
    assert!(!any_matmul_bias_act(&gsub));
    let u_after = run_graph(&gsub, &[dxv.clone()]).unwrap();
    assert_bit_equal(&u_before[0], &u_after[0]);

    // Bias fan-out is allowed: two layers sharing one bias both fuse.
    let mut gb = Graph::new();
    let bx = gb.input("x", &[2, 3], DType::F32).unwrap();
    let bw1 = gb.constant(seeded(&[3, 4], 5));
    let bw2 = gb.constant(seeded(&[3, 4], 9));
    let bb = gb.constant(seeded(&[4], 6));
    let bmm1 = gb.matmul(bx, bw1).unwrap();
    let badd1 = gb.add_op(bmm1, bb).unwrap();
    let by1 = gb.unary(ElemUnary::Relu, badd1).unwrap();
    let bmm2 = gb.matmul(bx, bw2).unwrap();
    let badd2 = gb.add_op(bmm2, bb).unwrap();
    let by2 = gb.unary(ElemUnary::Tanh, badd2).unwrap();
    gb.set_outputs(&[by1, by2]).unwrap();
    let b_before = run_graph(&gb, &[dxv.clone()]).unwrap();
    let brep = optimize(&mut gb);
    assert_eq!(brep.passes.matmul_bias_act_fused, 2, "{:?}", brep);
    assert_eq!(gb.stats().matmul_biases, 2);
    let b_after = run_graph(&gb, &[dxv.clone()]).unwrap();
    for (a, b) in b_before.iter().zip(b_after.iter()) {
        assert_bit_equal(a, b);
    }

    // Two-layer MLP with two distinct activations: both layers fuse into
    // MatMulBiasAct, zero elementwise/fused nodes remain, outputs bit-exact.
    let mut g = Graph::new();
    let x = g.input("x", &[4, 8], DType::F32).unwrap();
    let w1 = g.constant(seeded(&[8, 12], 21));
    let b1 = g.constant(seeded(&[12], 22));
    let w2 = g.constant(seeded(&[12, 6], 23));
    let b2 = g.constant(seeded(&[6], 24));
    let mm1 = g.matmul(x, w1).unwrap();
    let a1 = g.add_op(mm1, b1).unwrap();
    let h = g.unary(ElemUnary::Gelu, a1).unwrap();
    let mm2 = g.matmul(h, w2).unwrap();
    let a2 = g.add_op(mm2, b2).unwrap();
    let y = g.unary(ElemUnary::Tanh, a2).unwrap();
    g.set_outputs(&[y]).unwrap();
    let xv = seeded(&[4, 8], 25);
    let before = run_graph(&g, &[xv.clone()]).unwrap();
    let rep = optimize(&mut g);
    assert_eq!(rep.passes.matmul_bias_fused, 0, "{:?}", rep);
    assert_eq!(rep.passes.matmul_bias_act_fused, 2, "{:?}", rep);
    assert_eq!(rep.passes.fused, 2, "{:?}", rep);
    assert_eq!(rep.fused_groups, 0, "{:?}", rep);
    let st = g.stats();
    assert_eq!(st.matmul_biases, 2);
    assert_eq!(st.fused, 0);
    assert_eq!(st.matmuls, 0);
    assert_eq!(st.elementwise, 0);
    assert!(matches!(
        g.node(h).unwrap().op,
        Op::MatMulBiasAct {
            act: ElemUnary::Gelu
        }
    ));
    assert!(matches!(
        g.node(y).unwrap().op,
        Op::MatMulBiasAct {
            act: ElemUnary::Tanh
        }
    ));
    let after = run_graph(&g, &[xv]).unwrap();
    assert_bit_equal(&before[0], &after[0]);
}

#[test]
fn matmul_bias_act_serialization_roundtrip_and_errors() {
    for act in all_elem_unary() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3], DType::F32).unwrap();
        let w = g.constant(seeded(&[3, 4], 31));
        let b = g.constant(seeded(&[4], 32));
        let y = g.matmul_bias_act(x, w, b, act).unwrap();
        g.set_outputs(&[y]).unwrap();
        let j = graph_to_json(&g);
        let text = j.stringify();
        assert!(
            text.contains("\"matmul_bias_act\""),
            "missing op name in {}",
            text
        );
        assert!(
            text.contains(act.name()),
            "missing activation name in {}",
            text
        );
        let g2 = graph_from_json(&j).unwrap();
        g2.validate().unwrap();
        assert!(matches!(g2.node(y).unwrap().op, Op::MatMulBiasAct { act: a } if a == act));
        assert_eq!(graph_to_json(&g2), j);
        let xv = seeded(&[2, 3], 33);
        let o1 = run_graph(&g, &[xv.clone()]).unwrap();
        let o2 = run_graph(&g2, &[xv]).unwrap();
        assert_bit_equal(&o1[0], &o2[0]);

        // Unknown activation name fails parsing with the exact error.
        let mut bad = j.clone();
        if let Some(Json::Array(nodes)) = bad.get_mut("nodes") {
            for node in nodes.iter_mut() {
                if let Json::Object(entries) = node {
                    let is_op = entries.iter().any(|(k, v)| {
                        k == "op" && matches!(v, Json::Str(s) if s == "matmul_bias_act")
                    });
                    if is_op {
                        for (k, v) in entries.iter_mut() {
                            if k == "act" {
                                *v = Json::str("bogus");
                            }
                        }
                    }
                }
            }
        }
        let err = graph_from_json(&bad).unwrap_err();
        assert!(
            err.to_string()
                .contains("unknown matmul_bias_act activation 'bogus'"),
            "unexpected error: {}",
            err
        );
    }
}

#[test]
fn matmul_bias_act_kernel_plan_backends_and_uir_lowering() {
    let cpu = detect_cpu();

    // Direct F32 2-D selects the fused epilogue kernel on AVX hosts.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.constant(seeded(&[3, 4], 11));
    let b = g.constant(seeded(&[4], 12));
    let y = g.matmul_bias_act(x, w, b, ElemUnary::Relu).unwrap();
    g.set_outputs(&[y]).unwrap();
    let key = select_kernel(&g, y, &cpu).unwrap();
    assert_eq!(key.dtype, DType::F32);
    assert_eq!(key.lhs_dtype, Some(DType::F32));
    assert_eq!(key.rhs_dtype, Some(DType::F32));
    assert_eq!(key.shape, vec![2, 4]);
    if cpu.features.avx {
        assert_eq!(key.class, KernelClass::MatMulBiasActF32Avx);
        assert_eq!(key.variant, "avx1-gemm+epilogue-bias-act");
    } else {
        assert_eq!(key.class, KernelClass::MatMulBiasActGeneric);
        assert_eq!(key.variant, "generic-fallback-matmul+bias+act");
    }
    let plan = KernelPlan::build(&g, &cpu);
    let sel = plan.selected.iter().find(|s| s.node == y).unwrap();
    assert!(
        sel.implementation.contains("matmul_bias_act")
            && sel.implementation.contains("activation epilogue"),
        "{}",
        sel.implementation
    );

    // F64 2-D, batched F32 and mixed-dtype bias select their fallback classes.
    let mut g64 = Graph::new();
    let a64 = g64.input("a", &[2, 2], DType::F64).unwrap();
    let b64 = g64.input("b", &[2, 2], DType::F64).unwrap();
    let bias64 = g64.input("bias", &[2], DType::F64).unwrap();
    let y64 = g64
        .matmul_bias_act(a64, b64, bias64, ElemUnary::Sigmoid)
        .unwrap();
    g64.set_outputs(&[y64]).unwrap();
    let k64 = select_kernel(&g64, y64, &cpu).unwrap();
    assert_eq!(k64.class, KernelClass::MatMulBiasActF64);
    assert_eq!(k64.variant, "f64-fallback-matmul+bias+act");
    let p64 = KernelPlan::build(&g64, &cpu);
    assert!(p64.selected[0].implementation.contains("matmul_bias_act"));

    let mut gb = Graph::new();
    let a3 = gb.input("a", &[2, 2, 3], DType::F32).unwrap();
    let b3 = gb.input("b", &[3, 4], DType::F32).unwrap();
    let bias = gb.input("bias", &[4], DType::F32).unwrap();
    let yb = gb.matmul_bias_act(a3, b3, bias, ElemUnary::Gelu).unwrap();
    gb.set_outputs(&[yb]).unwrap();
    let kb = select_kernel(&gb, yb, &cpu).unwrap();
    assert_eq!(kb.class, KernelClass::MatMulBiasActGeneric);
    assert_eq!(kb.variant, "generic-fallback-matmul+bias+act");

    let mut gmix = Graph::new();
    let am = gmix.input("a", &[2, 3], DType::F32).unwrap();
    let wm = gmix.input("w", &[3, 4], DType::F32).unwrap();
    let bm = gmix.input("bias", &[4], DType::F64).unwrap();
    let ym = gmix.matmul_bias_act(am, wm, bm, ElemUnary::Relu).unwrap();
    gmix.set_outputs(&[ym]).unwrap();
    let km = select_kernel(&gmix, ym, &cpu).unwrap();
    assert_eq!(km.dtype, DType::F64);
    assert_eq!(km.lhs_dtype, Some(DType::F32));
    assert_eq!(km.rhs_dtype, Some(DType::F32));
    assert_eq!(km.class, KernelClass::MatMulBiasActGeneric);
    assert_eq!(km.variant, "generic-fallback-matmul+bias+act");

    // CompiledGraph optimizes act(add(matmul, bias)) into MatMulBiasAct;
    // legacy and UIR backends agree bit for bit with direct execution.
    let mut gu = Graph::new();
    let ux = gu.input("x", &[2, 3], DType::F32).unwrap();
    let uw = gu.constant(seeded(&[3, 4], 11));
    let ub = gu.constant(seeded(&[4], 12));
    let um = gu.matmul(ux, uw).unwrap();
    let ua = gu.add_op(um, ub).unwrap();
    let uy = gu.unary(ElemUnary::Relu, ua).unwrap();
    gu.set_outputs(&[uy]).unwrap();
    let xv = seeded(&[2, 3], 13);
    let reference = run_graph(&gu, &[xv.clone()]).unwrap();

    let mut c = CompiledGraph::compile(&gu).unwrap();
    c.validate().unwrap();
    assert_eq!(c.report.passes.matmul_bias_act_fused, 1);
    assert_eq!(c.report.passes.matmul_bias_fused, 0);
    assert_eq!(c.graph.stats().matmul_biases, 1);
    assert_eq!(c.graph.stats().matmuls, 0);
    let classes = c.kernel_plan.class_counts();
    assert!(
        classes.contains_key(&KernelClass::MatMulBiasActF32Avx)
            || classes.contains_key(&KernelClass::MatMulBiasActGeneric),
        "{:?}",
        classes
    );
    assert_eq!(c.kernel_plan.len(), 1);
    let outs_legacy = c.run_legacy(&[xv.clone()]).unwrap();
    assert_bit_equal(&outs_legacy[0], &reference[0]);
    let stats_legacy = c.last_stats().unwrap().clone();
    let misses = c.cache.misses();
    let hits = c.cache.hits();
    let outs_uir = c.run_uir(&[xv.clone()]).unwrap();
    assert_bit_equal(&outs_legacy[0], &outs_uir[0]);
    assert_eq!(stats_legacy, *c.last_stats().unwrap());
    assert_eq!(c.cache.misses(), misses);
    assert_eq!(c.cache.hits(), hits + c.kernel_plan.len());
    let outs_again = c.run_legacy(&[xv.clone()]).unwrap();
    assert_bit_equal(&outs_legacy[0], &outs_again[0]);
    assert_eq!(c.cache.misses(), misses);

    // UIR lowered from the compiled graph carries Inst::MatMulBiasAct.
    let (module, opt) = compile_graph_to_uir(&c.graph).unwrap();
    nyx_uir::verify(&module).unwrap();
    assert!(
        module.funcs[0].values.iter().any(|v| matches!(
            v.inst,
            nyx_uir::Inst::MatMulBiasAct {
                act: nyx_uir::TensorUnaryOp::Relu,
                ..
            }
        )),
        "expected MatMulBiasAct in lowered UIR"
    );
    assert_eq!(opt.functions_processed, 1);
}
