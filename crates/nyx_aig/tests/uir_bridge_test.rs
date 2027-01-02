//! Regression tests for the AIG → UIR bridge: every AIG operation must lower
//! to verified UIR, survive the shared optimizer and execute through the UIR
//! interpreter with the same results as the legacy AIG executor.

use nyx_aig::*;
use nyx_tensor::{allclose, DType, Device, Tensor};

fn f64t(shape: &[usize], data: &[f64]) -> Tensor {
    Tensor::from_slice_f64(shape, data).unwrap()
}

fn i64t(shape: &[usize], data: &[i64]) -> Tensor {
    Tensor::from_slice_i64(shape, data).unwrap()
}

fn seeded_f64(shape: &[usize], seed: u64) -> Tensor {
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
    Tensor::from_slice_f64(shape, &data).unwrap()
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

fn assert_outputs_close(legacy: &[Tensor], via_uir: &[Tensor], rtol: f64, atol: f64) {
    assert_eq!(legacy.len(), via_uir.len(), "output count mismatch");
    for (i, (a, b)) in legacy.iter().zip(via_uir.iter()).enumerate() {
        assert_eq!(a.shape(), b.shape(), "output {i} shape mismatch");
        assert_eq!(a.dtype(), b.dtype(), "output {i} dtype mismatch");
        let (ok, diff) = allclose(a, b, rtol, atol).unwrap();
        assert!(
            ok,
            "output {i} differs: max abs diff {}\nlegacy: {:?}\nuir:    {:?}",
            diff,
            a.to_vec_f64(),
            b.to_vec_f64()
        );
    }
}

struct AllOpsFixture {
    graph: Graph,
    inputs: Vec<Tensor>,
    output_names: Vec<&'static str>,
}

/// Build one graph containing every AIG operation.
fn all_ops_graph() -> AllOpsFixture {
    let mut g = Graph::new();
    let mut names: Vec<&'static str> = Vec::new();
    macro_rules! out {
        ($g:ident, $id:expr, $name:expr $(,)?) => {{
            let id = $id;
            $g.set_name(id, $name).unwrap();
            names.push($name);
            id
        }};
    }

    let x = g.input("x", &[2, 3], DType::F64).unwrap();
    let y = g.input("y", &[2, 3], DType::F64).unwrap();
    let w3 = g.input("w3", &[3], DType::F64).unwrap();
    let b3 = g.input("b3", &[3], DType::F64).unwrap();
    let emb_w = g.input("emb_w", &[5, 3], DType::F64).unwrap();
    let idx = g.input("idx", &[2, 2], DType::I64).unwrap();
    let w32 = g.input("w32", &[3, 2], DType::F64).unwrap();
    let a3 = g.input("a3", &[2, 2, 3], DType::F64).unwrap();
    let b3d = g.input("b3d", &[2, 3, 2], DType::F64).unwrap();

    // Positive operand chains for sqrt/log/div/pow.
    let one = g.scalar(ScalarOp::Add, x, 1.0).unwrap();
    let px = g.unary(ElemUnary::Abs, one).unwrap();
    let py = g.unary(ElemUnary::Abs, y).unwrap();
    let pyy = g.scalar(ScalarOp::Add, py, 0.5).unwrap();
    let small_y = g.scalar(ScalarOp::Mul, y, 0.25).unwrap();
    let expo = g.scalar(ScalarOp::Add, py, 0.25).unwrap();

    // Binary ops.
    let bin_add = out!(g, g.add_op(x, y).unwrap(), "binary_add");
    let bin_sub = out!(g, g.sub_op(x, y).unwrap(), "binary_sub");
    let bin_mul = out!(g, g.mul_op(x, y).unwrap(), "binary_mul");
    let bin_div = out!(g, g.div_op(px, pyy).unwrap(), "binary_div");
    let bin_pow = out!(
        g,
        g.binary(ElemBinary::Pow, px, expo).unwrap(),
        "binary_pow"
    );
    let bin_max = out!(g, g.binary(ElemBinary::Max, x, y).unwrap(), "binary_max");
    let bin_min = out!(g, g.binary(ElemBinary::Min, x, y).unwrap(), "binary_min");

    // Unary ops.
    let un_neg = out!(g, g.unary(ElemUnary::Neg, x).unwrap(), "unary_neg");
    let un_abs = out!(g, g.unary(ElemUnary::Abs, x).unwrap(), "unary_abs");
    let un_sqrt = out!(g, g.unary(ElemUnary::Sqrt, px).unwrap(), "unary_sqrt");
    let un_exp = out!(g, g.unary(ElemUnary::Exp, small_y).unwrap(), "unary_exp");
    let un_log = out!(g, g.unary(ElemUnary::Log, px).unwrap(), "unary_log");
    let un_tanh = out!(g, g.unary(ElemUnary::Tanh, x).unwrap(), "unary_tanh");
    let un_sigmoid = out!(g, g.unary(ElemUnary::Sigmoid, x).unwrap(), "unary_sigmoid");
    let un_relu = out!(g, g.unary(ElemUnary::Relu, x).unwrap(), "unary_relu");
    let un_gelu = out!(g, g.unary(ElemUnary::Gelu, x).unwrap(), "unary_gelu");
    let un_silu = out!(g, g.unary(ElemUnary::Silu, x).unwrap(), "unary_silu");

    // Tensor-scalar ops.
    let sc_add = out!(g, g.scalar(ScalarOp::Add, x, 1.25).unwrap(), "scalar_add");
    let sc_sub = out!(g, g.scalar(ScalarOp::Sub, x, 0.75).unwrap(), "scalar_sub");
    let sc_mul = out!(g, g.scalar(ScalarOp::Mul, x, 2.5).unwrap(), "scalar_mul");
    let sc_div = out!(g, g.scalar(ScalarOp::Div, px, 2.0).unwrap(), "scalar_div");
    let sc_pow = out!(g, g.scalar(ScalarOp::Pow, px, 1.5).unwrap(), "scalar_pow");

    // Clip.
    let clip = out!(g, g.clip(x, -0.5, 0.5).unwrap(), "clip");

    // Fused elementwise expression over two broadcast inputs.
    let expr = ElemExpr::Clip(
        Box::new(ElemExpr::Binary(
            ElemBinary::Add,
            Box::new(ElemExpr::Unary(
                ElemUnary::Tanh,
                Box::new(ElemExpr::Input(0)),
            )),
            Box::new(ElemExpr::Scalar(
                ScalarOp::Mul,
                0.5,
                Box::new(ElemExpr::Binary(
                    ElemBinary::Mul,
                    Box::new(ElemExpr::Input(1)),
                    Box::new(ElemExpr::Const(2.0)),
                )),
            )),
        )),
        -1.0,
        1.0,
    );
    let fused = g.add(Op::FusedElem(expr), &[x, y]).unwrap();
    let fused = out!(g, fused, "fused_elem");

    // Constant tensor operand.
    let konst = g.constant(f64t(&[2, 3], &[0.5, -0.5, 1.0, -1.0, 0.25, -0.25]));
    let with_const = out!(g, g.add_op(x, konst).unwrap(), "const_add");

    // MatMul (2-D and batched 3-D).
    let mm = out!(g, g.matmul(x, w32).unwrap(), "matmul_2d");
    let mm_b = out!(g, g.matmul(a3, b3d).unwrap(), "matmul_batched");

    // Shape views.
    let rsh = out!(g, g.reshape(x, &[3, 2]).unwrap(), "reshape");
    let tr = out!(g, g.transpose(x, 0, 1).unwrap(), "transpose");
    let perm = out!(g, g.permute(a3, &[2, 0, 1]).unwrap(), "permute");
    let flat = out!(g, g.flatten(x).unwrap(), "flatten");
    let bcast = out!(g, g.broadcast_to(x, &[2, 2, 3]).unwrap(), "broadcast");
    let cat0 = out!(g, g.concat(&[x, y], 0).unwrap(), "concat_axis0");
    let cat1 = out!(g, g.concat(&[x, y], 1).unwrap(), "concat_axis1");

    // Reductions (axis with/without keepdim, all-axes).
    let r_sum = out!(
        g,
        g.reduce(ReduceOp::Sum, x, 1, true).unwrap(),
        "reduce_sum_keep"
    );
    let r_mean = out!(
        g,
        g.reduce(ReduceOp::Mean, x, 1, false).unwrap(),
        "reduce_mean"
    );
    let r_max = out!(
        g,
        g.reduce(ReduceOp::Max, x, 0, true).unwrap(),
        "reduce_max"
    );
    let r_min = out!(
        g,
        g.reduce(ReduceOp::Min, x, 0, false).unwrap(),
        "reduce_min"
    );
    let ra_sum = out!(g, g.reduce_all(ReduceOp::Sum, x).unwrap(), "reduce_all_sum");
    let ra_mean = out!(
        g,
        g.reduce_all(ReduceOp::Mean, x).unwrap(),
        "reduce_all_mean"
    );
    let ra_max = out!(g, g.reduce_all(ReduceOp::Max, x).unwrap(), "reduce_all_max");
    let ra_min = out!(g, g.reduce_all(ReduceOp::Min, x).unwrap(), "reduce_all_min");

    // Softmax family.
    let sm = out!(g, g.softmax(x, 1).unwrap(), "softmax");
    let lsm = out!(g, g.log_softmax(x, 1).unwrap(), "log_softmax");

    // Normalisation.
    let ln = out!(
        g,
        g.layer_norm(x, Some(w3), Some(b3), &[3], 1e-5).unwrap(),
        "layer_norm_wb",
    );
    let ln_plain = out!(
        g,
        g.layer_norm(x, None, None, &[3], 1e-5).unwrap(),
        "layer_norm_plain",
    );
    let ln_w = out!(
        g,
        g.layer_norm(x, Some(w3), None, &[3], 1e-5).unwrap(),
        "layer_norm_w",
    );
    let rms = out!(
        g,
        g.rms_norm(x, Some(w3), &[3], 1e-5).unwrap(),
        "rms_norm_w",
    );
    let rms_plain = out!(
        g,
        g.rms_norm(x, None, &[3], 1e-5).unwrap(),
        "rms_norm_plain",
    );

    // Embedding.
    let emb = out!(g, g.embedding(emb_w, idx).unwrap(), "embedding");

    // Half of the outputs exercise the single-output return path; the full
    // set exercises the tuple return path.
    let outputs = vec![
        bin_add, bin_sub, bin_mul, bin_div, bin_pow, bin_max, bin_min, un_neg, un_abs, un_sqrt,
        un_exp, un_log, un_tanh, un_sigmoid, un_relu, un_gelu, un_silu, sc_add, sc_sub, sc_mul,
        sc_div, sc_pow, clip, fused, with_const, mm, mm_b, rsh, tr, perm, flat, bcast, cat0, cat1,
        r_sum, r_mean, r_max, r_min, ra_sum, ra_mean, ra_max, ra_min, sm, lsm, ln, ln_plain, ln_w,
        rms, rms_plain, emb,
    ];
    g.set_outputs(&outputs).unwrap();

    let inputs = vec![
        seeded_f64(&[2, 3], 1),
        seeded_f64(&[2, 3], 2),
        f64t(&[3], &[1.25, 0.75, 1.5]),
        f64t(&[3], &[0.1, -0.2, 0.3]),
        seeded_f64(&[5, 3], 3),
        i64t(&[2, 2], &[0, 4, 2, 1]),
        seeded_f64(&[3, 2], 4),
        seeded_f64(&[2, 2, 3], 5),
        seeded_f64(&[2, 3, 2], 6),
    ];
    AllOpsFixture {
        graph: g,
        inputs,
        output_names: names,
    }
}

#[test]
fn all_aig_ops_lower_to_verified_uir_and_match_legacy() {
    let fixture = all_ops_graph();
    let g = &fixture.graph;
    g.validate().unwrap();

    // Raw lowering must verify and preserve every live node.
    let module = graph_to_uir(g).unwrap();
    assert_eq!(module.entry.as_deref(), Some("main"));
    assert_eq!(module.funcs.len(), 1);
    nyx_uir::verify(&module).unwrap();
    let live_ops = g
        .live_ids()
        .into_iter()
        .filter(|&id| !matches!(g.node(id).unwrap().op, Op::Input { .. }))
        .count();
    let non_param_values = module.funcs[0]
        .values
        .iter()
        .filter(|v| !matches!(v.inst, nyx_uir::Inst::Param(_, _)))
        .count();
    assert_eq!(
        live_ops + 1, // +1 for the MakeTuple returning all outputs
        non_param_values,
        "every non-input AIG node must map to exactly one UIR instruction"
    );

    // Legacy reference.
    let legacy = run_graph(g, &fixture.inputs).unwrap();
    assert_eq!(legacy.len(), fixture.output_names.len());

    // UIR pipeline with report.
    let report = run_graph_via_uir_with_report(g, &fixture.inputs).unwrap();
    assert_eq!(report.outputs.len(), legacy.len());
    assert_eq!(report.opt.functions_processed, 1);
    assert!(report.values_after > 0);
    nyx_uir::verify(&report.module).unwrap();
    assert_outputs_close(&legacy, &report.outputs, 1e-9, 1e-12);

    // Named regression checks on tricky outputs.
    for (name, out) in fixture.output_names.iter().zip(report.outputs.iter()) {
        match *name {
            "softmax" => {
                let v = out.to_vec_f64();
                for row in v.chunks(3) {
                    let s: f64 = row.iter().sum();
                    assert!((s - 1.0).abs() < 1e-12, "softmax row sum {s}");
                }
            }
            "layer_norm_wb" | "layer_norm_plain" | "layer_norm_w" | "rms_norm_w"
            | "rms_norm_plain" => {
                assert!(out.to_vec_f64().iter().all(|x| x.is_finite()), "{name}");
            }
            "embedding" => assert_eq!(out.shape(), &[2, 2, 3]),
            "matmul_batched" => assert_eq!(out.shape(), &[2, 2, 2]),
            _ => {}
        }
    }
}

#[test]
fn aig_optimized_graph_executes_through_uir_and_compiled_graph_matches() {
    let fixture = all_ops_graph();
    let mut g = fixture.graph.clone();
    let aig_report = optimize(&mut g);
    assert!(
        aig_report.total_changes() > 0,
        "AIG optimizer should change the graph"
    );
    let legacy = run_graph(&g, &fixture.inputs).unwrap();

    let (module, opt_report) = compile_graph_to_uir(&g).unwrap();
    nyx_uir::verify(&module).unwrap();
    assert_eq!(opt_report.functions_processed, 1);
    let via_uir = run_graph_via_uir(&g, &fixture.inputs).unwrap();
    assert_outputs_close(&legacy, &via_uir, 1e-9, 1e-12);

    // CompiledGraph::run (legacy) vs CompiledGraph::run_uir.
    let mut compiled = CompiledGraph::compile(&fixture.graph).unwrap();
    let outs_legacy = compiled.run(&fixture.inputs).unwrap();
    let stats_legacy = compiled.last_stats().unwrap().clone();
    let hits_legacy = compiled.cache.hits();
    let misses_legacy = compiled.cache.misses();
    let outs_uir = compiled.run_uir(&fixture.inputs).unwrap();
    let stats_uir = compiled.last_stats().unwrap().clone();
    assert_outputs_close(&outs_legacy, &outs_uir, 1e-9, 1e-12);
    assert_eq!(stats_legacy, stats_uir, "stats must match on both backends");
    assert!(compiled.cache.hits() > hits_legacy);
    assert_eq!(compiled.cache.misses(), misses_legacy);
    // Named feed still works after switching backends.
    let named = compiled
        .run_named(&[
            ("x", fixture.inputs[0].clone()),
            ("y", fixture.inputs[1].clone()),
            ("w3", fixture.inputs[2].clone()),
            ("b3", fixture.inputs[3].clone()),
            ("emb_w", fixture.inputs[4].clone()),
            ("idx", fixture.inputs[5].clone()),
            ("w32", fixture.inputs[6].clone()),
            ("a3", fixture.inputs[7].clone()),
            ("b3d", fixture.inputs[8].clone()),
        ])
        .unwrap();
    assert_outputs_close(&outs_legacy, &named, 1e-9, 1e-12);
}

#[test]
fn aig_uir_bridge_preserves_input_validation_and_device_errors() {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F64).unwrap();
    let sum = g.reduce_all(ReduceOp::Sum, x).unwrap();
    g.set_outputs(&[sum]).unwrap();

    let good = f64t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);

    // Wrong input count.
    let err = run_graph_via_uir(&g, &[]).unwrap_err();
    assert!(
        matches!(&err, AigError::InputMismatch(m) if m.contains("expects 1 input")),
        "got {:?}",
        err
    );
    let err = run_graph_via_uir(&g, &[good.clone(), good.clone()]).unwrap_err();
    assert!(
        matches!(&err, AigError::InputMismatch(m) if m.contains("got 2")),
        "got {:?}",
        err
    );

    // Wrong shape.
    let wrong_shape = f64t(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let err = run_graph_via_uir(&g, &[wrong_shape]).unwrap_err();
    assert!(
        matches!(&err, AigError::InputMismatch(m) if m.contains("expects shape [2, 2]")),
        "got {:?}",
        err
    );

    // Wrong dtype.
    let wrong_dtype = Tensor::from_slice_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let err = run_graph_via_uir(&g, &[wrong_dtype]).unwrap_err();
    assert!(
        matches!(&err, AigError::InputMismatch(m) if m.contains("dtype float64")),
        "got {:?}",
        err
    );

    // Valid input still works after all the failures.
    let outs = run_graph_via_uir(&g, &[good]).unwrap();
    assert_eq!(outs.len(), 1);
    assert!(
        outs[0].shape().is_empty(),
        "reduction-all yields a scalar tensor"
    );
    assert!((outs[0].to_vec_f64()[0] - 10.0).abs() < 1e-12);

    // CUDA-targeted graphs keep reporting DeviceUnavailable.
    let mut cuda_graph = g.clone();
    cuda_graph.set_device(Device::Cuda(0));
    let err = run_graph_via_uir(&cuda_graph, &[f64t(&[2, 2], &[1.0, 2.0, 3.0, 4.0])]).unwrap_err();
    assert!(
        matches!(err, AigError::DeviceUnavailable(_)),
        "got {:?}",
        err
    );

    // A graph whose isolated leaf is removed from the outputs still validates;
    // referencing a missing input node must be an error, not a panic.
    let mut broken = Graph::new();
    let bx = broken.input("bx", &[2, 2], DType::F64).unwrap();
    let bsum = broken.reduce_all(ReduceOp::Sum, bx).unwrap();
    broken.set_outputs(&[bsum]).unwrap();
    let err = run_graph_via_uir(&broken, &[]).unwrap_err();
    assert!(matches!(err, AigError::InputMismatch(_)), "got {:?}", err);
}

#[test]
fn f32_graph_with_single_and_multiple_outputs_roundtrips() {
    // Single output path (non-tuple return).
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.input("w", &[3, 2], DType::F32).unwrap();
    let add = g.add_op(x, x).unwrap();
    let mm = g.matmul(add, w).unwrap();
    let sm = g.softmax(mm, 1).unwrap();
    g.set_outputs(&[sm]).unwrap();
    let take_f32 = |shape: &[usize], seed: u64| -> Tensor {
        let t = seeded_f64(shape, seed);
        let vals: Vec<f32> = t.to_vec_f64().iter().map(|v| *v as f32).collect();
        Tensor::from_slice_f32(shape, &vals).unwrap()
    };
    let inputs = vec![take_f32(&[2, 3], 21), take_f32(&[3, 2], 22)];
    let legacy = run_graph(&g, &inputs).unwrap();
    let module = graph_to_uir(&g).unwrap();
    nyx_uir::verify(&module).unwrap();
    let f = &module.funcs[0];
    assert!(matches!(f.ret_ty, nyx_uir::Ty::Tensor(_)));
    let via_uir = run_graph_via_uir(&g, &inputs).unwrap();
    assert_close(&legacy[0], &via_uir[0], 1e-5, 1e-6);

    // Multi-output path (tuple return).
    let mut g2 = Graph::new();
    let x = g2.input("x", &[2, 3], DType::F32).unwrap();
    let add = g2.add_op(x, x).unwrap();
    let relu = g2.unary(ElemUnary::Relu, x).unwrap();
    let red = g2.reduce_all(ReduceOp::Sum, x).unwrap();
    g2.set_outputs(&[add, relu, red]).unwrap();
    let inputs2 = vec![take_f32(&[2, 3], 23)];
    let legacy2 = run_graph(&g2, &inputs2).unwrap();
    let module2 = graph_to_uir(&g2).unwrap();
    nyx_uir::verify(&module2).unwrap();
    assert!(matches!(module2.funcs[0].ret_ty, nyx_uir::Ty::Tuple(_)));
    let via_uir2 = run_graph_via_uir(&g2, &inputs2).unwrap();
    assert_outputs_close(&legacy2, &via_uir2, 1e-5, 1e-6);
}

#[test]
fn matmul_bias_lowers_and_matches_legacy_on_both_backends() {
    let take = |shape: &[usize], seed: u64, dtype: DType| -> Tensor {
        let t = seeded_f64(shape, seed);
        match dtype {
            DType::F32 => {
                let vals: Vec<f32> = t.to_vec_f64().iter().map(|v| *v as f32).collect();
                Tensor::from_slice_f32(shape, &vals).unwrap()
            }
            DType::F64 => t,
            _ => panic!("unsupported test dtype"),
        }
    };
    for dtype in [DType::F32, DType::F64] {
        // Direct MatMulBias graph: raw lowering emits Inst::MatMulBias and
        // the UIR pipeline matches the legacy executor bit for bit.
        let mut g = Graph::new();
        let x = g.input("x", &[3, 4], dtype).unwrap();
        let w = g.input("w", &[4, 5], dtype).unwrap();
        let b = g.input("b", &[5], dtype).unwrap();
        let y = g.matmul_bias(x, w, b).unwrap();
        g.set_outputs(&[y]).unwrap();
        let (module, _) = compile_graph_to_uir(&g).unwrap();
        nyx_uir::verify(&module).unwrap();
        assert!(
            module.funcs[0]
                .values
                .iter()
                .any(|v| matches!(v.inst, nyx_uir::Inst::MatMulBias { .. })),
            "MatMulBias must lower to Inst::MatMulBias ({:?})",
            dtype
        );
        let inputs = vec![
            take(&[3, 4], 71, dtype),
            take(&[4, 5], 72, dtype),
            take(&[5], 73, dtype),
        ];
        let legacy = run_graph(&g, &inputs).unwrap();
        let via_uir = run_graph_via_uir(&g, &inputs).unwrap();
        assert_eq!(legacy[0].shape(), via_uir[0].shape());
        assert_eq!(legacy[0].dtype(), via_uir[0].dtype());
        assert_eq!(
            legacy[0].to_raw_bytes(),
            via_uir[0].to_raw_bytes(),
            "MatMulBias legacy/UIR mismatch for {:?}",
            dtype
        );

        // Compiled unfused graph is optimized to MatMulBias; both backends
        // agree bit for bit with the direct MatMulBias output.
        let mut gu = Graph::new();
        let ux = gu.input("x", &[3, 4], dtype).unwrap();
        let uw = gu.input("w", &[4, 5], dtype).unwrap();
        let ub = gu.input("b", &[5], dtype).unwrap();
        let um = gu.matmul(ux, uw).unwrap();
        let uy = gu.add_op(um, ub).unwrap();
        gu.set_outputs(&[uy]).unwrap();
        let mut compiled = CompiledGraph::compile(&gu).unwrap();
        assert_eq!(compiled.report.passes.matmul_bias_fused, 1);
        assert_eq!(compiled.graph.stats().matmul_biases, 1);
        let l = compiled.run_legacy(&inputs).unwrap();
        let u = compiled.run_uir(&inputs).unwrap();
        assert_eq!(l[0].to_raw_bytes(), legacy[0].to_raw_bytes());
        assert_eq!(u[0].to_raw_bytes(), legacy[0].to_raw_bytes());
    }
}

#[test]
fn matmul_bias_act_lowers_and_matches_legacy_on_both_backends() {
    let take = |shape: &[usize], seed: u64, dtype: DType| -> Tensor {
        let t = seeded_f64(shape, seed);
        match dtype {
            DType::F32 => {
                let vals: Vec<f32> = t.to_vec_f64().iter().map(|v| *v as f32).collect();
                Tensor::from_slice_f32(shape, &vals).unwrap()
            }
            DType::F64 => t,
            _ => panic!("unsupported test dtype"),
        }
    };
    let uir_act = |a: ElemUnary| match a {
        ElemUnary::Neg => nyx_uir::TensorUnaryOp::Neg,
        ElemUnary::Abs => nyx_uir::TensorUnaryOp::Abs,
        ElemUnary::Sqrt => nyx_uir::TensorUnaryOp::Sqrt,
        ElemUnary::Exp => nyx_uir::TensorUnaryOp::Exp,
        ElemUnary::Log => nyx_uir::TensorUnaryOp::Log,
        ElemUnary::Tanh => nyx_uir::TensorUnaryOp::Tanh,
        ElemUnary::Sigmoid => nyx_uir::TensorUnaryOp::Sigmoid,
        ElemUnary::Relu => nyx_uir::TensorUnaryOp::Relu,
        ElemUnary::Gelu => nyx_uir::TensorUnaryOp::Gelu,
        ElemUnary::Silu => nyx_uir::TensorUnaryOp::Silu,
    };
    let all_acts = [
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
    ];
    for dtype in [DType::F32, DType::F64] {
        for act in all_acts {
            // Direct MatMulBiasAct graph: raw lowering emits
            // Inst::MatMulBiasAct and both backends match bit for bit.
            let mut g = Graph::new();
            let x = g.input("x", &[3, 4], dtype).unwrap();
            let w = g.input("w", &[4, 5], dtype).unwrap();
            let b = g.input("b", &[5], dtype).unwrap();
            let y = g.matmul_bias_act(x, w, b, act).unwrap();
            g.set_outputs(&[y]).unwrap();
            let raw = graph_to_uir(&g).unwrap();
            nyx_uir::verify(&raw).unwrap();
            let want_act = uir_act(act);
            assert!(
                raw.funcs[0].values.iter().any(|v| matches!(
                    v.inst,
                    nyx_uir::Inst::MatMulBiasAct { act: a, .. } if a == want_act
                )),
                "MatMulBiasAct must lower to Inst::MatMulBiasAct ({:?} {:?})",
                dtype,
                act
            );
            let (module, _) = compile_graph_to_uir(&g).unwrap();
            nyx_uir::verify(&module).unwrap();
            assert!(
                module.funcs[0].values.iter().any(|v| matches!(
                    v.inst,
                    nyx_uir::Inst::MatMulBiasAct { act: a, .. } if a == want_act
                )),
                "optimized UIR must preserve Inst::MatMulBiasAct ({:?} {:?})",
                dtype,
                act
            );
            let inputs = vec![
                take(&[3, 4], 71, dtype),
                take(&[4, 5], 72, dtype),
                take(&[5], 73, dtype),
            ];
            let legacy = run_graph(&g, &inputs).unwrap();
            let via_uir = run_graph_via_uir(&g, &inputs).unwrap();
            assert_eq!(legacy[0].shape(), via_uir[0].shape());
            assert_eq!(legacy[0].dtype(), via_uir[0].dtype());
            assert_eq!(
                legacy[0].to_raw_bytes(),
                via_uir[0].to_raw_bytes(),
                "MatMulBiasAct legacy/UIR mismatch for {:?} {:?}",
                dtype,
                act
            );
            let direct = nyx_tensor::matmul_bias_act(
                &inputs[0],
                &inputs[1],
                &inputs[2],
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
                },
            )
            .unwrap();
            assert_eq!(
                legacy[0].to_raw_bytes(),
                direct.to_raw_bytes(),
                "MatMulBiasAct tensor reference mismatch for {:?} {:?}",
                dtype,
                act
            );

            // Compiled unfused graph optimizes into MatMulBiasAct; both
            // backends agree bit for bit with the direct node.
            let mut gu = Graph::new();
            let ux = gu.input("x", &[3, 4], dtype).unwrap();
            let uw = gu.input("w", &[4, 5], dtype).unwrap();
            let ub = gu.input("b", &[5], dtype).unwrap();
            let um = gu.matmul(ux, uw).unwrap();
            let ua = gu.add_op(um, ub).unwrap();
            let uy = gu.unary(act, ua).unwrap();
            gu.set_outputs(&[uy]).unwrap();
            let mut compiled = CompiledGraph::compile(&gu).unwrap();
            assert_eq!(
                compiled.report.passes.matmul_bias_act_fused, 1,
                "{:?} {:?}",
                dtype, act
            );
            assert_eq!(compiled.graph.stats().matmul_biases, 1);
            assert_eq!(compiled.graph.stats().matmuls, 0);
            let l = compiled.run_legacy(&inputs).unwrap();
            let u = compiled.run_uir(&inputs).unwrap();
            assert_eq!(
                l[0].to_raw_bytes(),
                legacy[0].to_raw_bytes(),
                "compiled legacy mismatch for {:?} {:?}",
                dtype,
                act
            );
            assert_eq!(
                u[0].to_raw_bytes(),
                legacy[0].to_raw_bytes(),
                "compiled UIR mismatch for {:?} {:?}",
                dtype,
                act
            );
        }
    }

    // Broadcast [1, n] bias, same-shape bias, batched matmul and 1-D
    // contraction all lower and stay bit-exact across backends.
    let shapes: [(&[usize], &[usize], &[usize], ElemUnary); 4] = [
        (&[3, 4], &[4, 5], &[1, 5], ElemUnary::Relu),
        (&[3, 4], &[4, 5], &[3, 5], ElemUnary::Gelu),
        (&[2, 3, 4], &[4, 5], &[5], ElemUnary::Tanh),
        (&[4], &[4], &[], ElemUnary::Sigmoid),
    ];
    for (a_shape, b_shape, bias_shape, act) in shapes {
        let mut g = Graph::new();
        let x = g.input("x", a_shape, DType::F32).unwrap();
        let w = g.input("w", b_shape, DType::F32).unwrap();
        let b = g.input("b", bias_shape, DType::F32).unwrap();
        let y = g.matmul_bias_act(x, w, b, act).unwrap();
        g.set_outputs(&[y]).unwrap();
        let raw = graph_to_uir(&g).unwrap();
        nyx_uir::verify(&raw).unwrap();
        assert!(
            raw.funcs[0].values.iter().any(|v| matches!(
                v.inst,
                nyx_uir::Inst::MatMulBiasAct { act: a, .. } if a == uir_act(act)
            )),
            "lowering lost MatMulBiasAct for {:?}",
            (a_shape, b_shape, bias_shape, act)
        );
        let mut inputs = vec![take(a_shape, 91, DType::F32), take(b_shape, 92, DType::F32)];
        inputs.push(if bias_shape.is_empty() {
            Tensor::scalar(2.25, DType::F32)
        } else {
            take(bias_shape, 93, DType::F32)
        });
        let legacy = run_graph(&g, &inputs).unwrap();
        let via_uir = run_graph_via_uir(&g, &inputs).unwrap();
        assert_eq!(
            legacy[0].to_raw_bytes(),
            via_uir[0].to_raw_bytes(),
            "shape-case legacy/UIR mismatch for {:?}",
            (a_shape, b_shape, bias_shape, act)
        );
    }
}
