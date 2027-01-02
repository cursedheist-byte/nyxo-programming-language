//! Regression tests for the prepared legacy execution plan and cached UIR
//! module used by `CompiledGraph`: parity with the reference executor and the
//! UIR backend, identical validation errors and statistics, repeated runs, and
//! invalidation when the public `graph` field is mutated after compilation.

use nyx_aig::{
    run_graph_via_uir, AigError, CompiledGraph, ElemBinary, ElemExpr, ElemUnary, Executor, Graph,
    Op, ReduceOp, ScalarOp,
};
use nyx_tensor::{DType, Device, Tensor};

fn f32t(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_slice_f32(shape, data).unwrap()
}

fn close(a: &Tensor, b: &Tensor, tol: f32) {
    assert_eq!(a.shape(), b.shape(), "shape mismatch");
    assert_eq!(a.dtype(), b.dtype(), "dtype mismatch");
    let av = a.to_vec_f64();
    let bv = b.to_vec_f64();
    for (i, (x, y)) in av.iter().zip(bv.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tol as f64,
            "element {i}: {x} vs {y} (tol {tol})"
        );
    }
}

fn two_output_graph() -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", &[4, 3], DType::F32).unwrap();
    let w = g.constant(f32t(&[3, 2], &[0.5, -0.25, 0.75, 0.125, -0.5, 0.375]));
    let b = g.constant(f32t(&[2], &[0.1, -0.2]));
    let mm = g.matmul(x, w).unwrap();
    let add = g.add_op(mm, b).unwrap();
    let relu = g.unary(ElemUnary::Relu, add).unwrap();
    let scaled = g.scalar(ScalarOp::Mul, relu, 0.5).unwrap();
    let sum = g.reduce_all(ReduceOp::Sum, scaled).unwrap();
    g.set_outputs(&[scaled, sum]).unwrap();
    g
}

#[test]
fn prepared_legacy_and_uir_match_reference_errors_and_stats() {
    let g = two_output_graph();
    let xv = f32t(
        &[4, 3],
        &[
            1.0, -2.0, 0.5, 0.25, 3.0, -1.5, 0.0, 0.75, -0.5, 2.0, 1.5, 0.25,
        ],
    );

    // Unoptimized reference values.
    let mut ref_ex = Executor::new();
    let reference = ref_ex.run(&g, &[xv.clone()]).unwrap();

    let mut c = CompiledGraph::compile(&g).unwrap();
    // Reference executor on the optimized graph: exact stats/error reference
    // for the compiled plan.
    let mut opt_ex = Executor::new();
    let opt_reference = opt_ex.run(&c.graph, &[xv.clone()]).unwrap();
    let reference_stats = opt_ex.stats.clone();
    for (a, b) in opt_reference.iter().zip(reference.iter()) {
        close(a, b, 1e-5);
    }
    for _ in 0..3 {
        let lp = c.run_legacy(&[xv.clone()]).unwrap();
        assert_eq!(lp.len(), opt_reference.len());
        for (a, b) in lp.iter().zip(opt_reference.iter()) {
            close(a, b, 1e-5);
        }
        assert_eq!(c.last_stats().unwrap(), &reference_stats);

        let up = c.run_uir(&[xv.clone()]).unwrap();
        for (a, b) in up.iter().zip(opt_reference.iter()) {
            close(a, b, 1e-5);
        }
        assert_eq!(c.last_stats().unwrap(), &reference_stats);

        // Direct UIR lowering agrees as well.
        let direct = run_graph_via_uir(&g, &[xv.clone()]).unwrap();
        for (a, b) in direct.iter().zip(up.iter()) {
            close(a, b, 1e-6);
        }
    }

    // Repeated runs hit the kernel cache after the first.
    let n = c.kernel_plan.len();
    assert!(c.cache.hits() >= n * 5);
    assert_eq!(c.cache.misses(), n);

    // Error taxonomy/messages are identical across the reference executor and
    // both compiled backends.
    let wrong_shape = f32t(&[3, 4], &[0.0; 12]);
    let wrong_dtype = Tensor::from_slice_f64(&[4, 3], &[0.0; 12]).unwrap();
    for (bad, label) in [
        (vec![], "count"),
        (vec![xv.clone(), xv.clone()], "extra"),
        (vec![wrong_shape], "shape"),
        (vec![wrong_dtype], "dtype"),
    ] {
        let e_ref = opt_ex.run(&c.graph, &bad).unwrap_err();
        assert!(
            matches!(e_ref, AigError::InputMismatch(_)),
            "{label}: {e_ref:?}"
        );
        let e_legacy = c.run_legacy(&bad).unwrap_err();
        assert_eq!(e_legacy, e_ref, "{label}: legacy error differs");
        let e_uir = c.run_uir(&bad).unwrap_err();
        assert_eq!(e_uir, e_ref, "{label}: UIR error differs");
    }

    // Input count mismatch message lists the declared names.
    let e = c.run_legacy(&[]).unwrap_err();
    match e {
        AigError::InputMismatch(m) => {
            assert!(m.contains("expects 1 input(s)"), "{m}");
            assert!(m.contains("[\"x\"]"), "{m}");
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn compiled_graph_rebuilds_plans_after_public_graph_mutation() {
    // x -> relu -> out, optimized into a single fused node.
    let mut g = Graph::new();
    let x = g.input("x", &[3], DType::F64).unwrap();
    let r = g.unary(ElemUnary::Relu, x).unwrap();
    g.set_outputs(&[r]).unwrap();
    let xv = Tensor::from_slice_f64(&[3], &[-1.0, 2.0, -3.0]).unwrap();

    let mut c = CompiledGraph::compile(&g).unwrap();
    let before = c.run_legacy(&[xv.clone()]).unwrap();
    assert_eq!(before[0].to_vec_f64(), vec![0.0, 2.0, 0.0]);
    let before_uir = c.run_uir(&[xv.clone()]).unwrap();
    assert_eq!(before_uir[0].to_vec_f64(), vec![0.0, 2.0, 0.0]);

    // Mutate the optimized output node from fused relu to fused neg.
    let out_id = c.graph.outputs()[0];
    c.graph.node_mut(out_id).unwrap().op = Op::FusedElem(ElemExpr::Unary(
        ElemUnary::Neg,
        Box::new(ElemExpr::Input(0)),
    ));
    let after_legacy = c.run_legacy(&[xv.clone()]).unwrap();
    assert_eq!(after_legacy[0].to_vec_f64(), vec![1.0, -2.0, 3.0]);
    let after_uir = c.run_uir(&[xv.clone()]).unwrap();
    assert_eq!(after_uir[0].to_vec_f64(), vec![1.0, -2.0, 3.0]);

    // Replace the fused expression with a binary one mixing a constant.
    c.graph.node_mut(out_id).unwrap().op = Op::FusedElem(ElemExpr::Binary(
        ElemBinary::Add,
        Box::new(ElemExpr::Input(0)),
        Box::new(ElemExpr::Const(10.0)),
    ));
    let add_legacy = c.run_legacy(&[xv.clone()]).unwrap();
    assert_eq!(add_legacy[0].to_vec_f64(), vec![9.0, 12.0, 7.0]);
    let add_uir = c.run_uir(&[xv.clone()]).unwrap();
    assert_eq!(add_uir[0].to_vec_f64(), vec![9.0, 12.0, 7.0]);
}

#[test]
fn prepared_plan_run_named_and_input_refresh() {
    // Two named inputs: x - y.
    let mut g = Graph::new();
    let x = g.input("x", &[2], DType::F64).unwrap();
    let y = g.input("y", &[2], DType::F64).unwrap();
    let sub = g.binary(nyx_aig::ElemBinary::Sub, x, y).unwrap();
    g.set_outputs(&[sub]).unwrap();
    let xv = Tensor::from_slice_f64(&[2], &[10.0, 20.0]).unwrap();
    let yv = Tensor::from_slice_f64(&[2], &[1.0, 5.0]).unwrap();

    let mut c = CompiledGraph::compile(&g).unwrap();
    let feed_rev = [("y", yv.clone()), ("x", xv.clone())];
    for _ in 0..3 {
        let out = c.run_named(&feed_rev).unwrap();
        assert_eq!(out[0].to_vec_f64(), vec![9.0, 15.0]);
        let out_legacy = c.run_legacy(&[xv.clone(), yv.clone()]).unwrap();
        assert_eq!(out_legacy[0].to_vec_f64(), vec![9.0, 15.0]);
    }
    assert!(matches!(c.run_named(&[]), Err(AigError::MissingInput(n)) if n == "x"));
    assert!(matches!(
        c.run_named(&[("x", xv.clone()), ("y", yv.clone()), ("q", xv.clone())]),
        Err(AigError::InputMismatch(_))
    ));

    // Rename the second input in the public `graph`.  Cached input specs must
    // refresh so named execution uses the new name.
    let mut renamed = false;
    for slot in c.graph.nodes.iter_mut().flatten() {
        if let Op::Input { name } = &mut slot.op {
            if name == "y" {
                *name = "z".to_string();
                renamed = true;
            }
        }
    }
    assert!(renamed, "input node 'y' not found");
    assert!(matches!(
        c.run_named(&[("x", xv.clone()), ("y", yv.clone())]),
        Err(AigError::MissingInput(n)) if n == "z"
    ));
    let out = c
        .run_named(&[("z", yv.clone()), ("x", xv.clone())])
        .unwrap();
    assert_eq!(out[0].to_vec_f64(), vec![9.0, 15.0]);
    let out_uir = c
        .run_named(&[("x", xv.clone()), ("z", yv.clone())])
        .unwrap();
    assert_eq!(out_uir[0].to_vec_f64(), vec![9.0, 15.0]);
    assert_eq!(
        c.inputs.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
        vec!["x", "z"]
    );
}

#[test]
fn compiled_graph_detects_in_place_constant_mutation() {
    // x + c, with c a constant tensor.
    let mut g = Graph::new();
    let x = g.input("x", &[2], DType::F64).unwrap();
    let c = g.constant(Tensor::from_slice_f64(&[2], &[1.0, 2.0]).unwrap());
    let add = g.add_op(x, c).unwrap();
    g.set_outputs(&[add]).unwrap();
    let xv = Tensor::from_slice_f64(&[2], &[10.0, 20.0]).unwrap();

    let mut cg = CompiledGraph::compile(&g).unwrap();
    let y0 = cg.run_legacy(&[xv.clone()]).unwrap();
    assert_eq!(y0[0].to_vec_f64(), vec![11.0, 22.0]);
    let u0 = cg.run_uir(&[xv.clone()]).unwrap();
    assert_eq!(u0[0].to_vec_f64(), vec![11.0, 22.0]);

    // Mutate the constant tensor in place through the public graph field.
    // `Tensor::set_f64` uses copy-on-write, so the constant's storage identity
    // changes and cached plans/modules must be rebuilt.
    let mut changed = false;
    for slot in cg.graph.nodes.iter_mut().flatten() {
        if let Op::Const(t) = &mut slot.op {
            t.set_f64(&[0], 5.0).unwrap();
            changed = true;
        }
    }
    assert!(changed, "constant node not found");
    let y1 = cg.run_legacy(&[xv.clone()]).unwrap();
    assert_eq!(y1[0].to_vec_f64(), vec![15.0, 22.0]);
    let u1 = cg.run_uir(&[xv.clone()]).unwrap();
    assert_eq!(u1[0].to_vec_f64(), vec![15.0, 22.0]);
}

#[test]
fn prepared_plan_error_clears_slots_and_recovers() {
    // x -> sum_all (s) -> neg (out).  After the first run the prepared plan
    // has cached slots; force a runtime failure in the last node after the
    // reduction node produced an intermediate, then verify recovery and stats.
    let mut g = Graph::new();
    let x = g.input("x", &[2], DType::F64).unwrap();
    let s = g.reduce_all(ReduceOp::Sum, x).unwrap();
    let out = g.unary(ElemUnary::Neg, s).unwrap();
    g.set_outputs(&[out]).unwrap();
    let xv = Tensor::from_slice_f64(&[2], &[10.0, -20.0]).unwrap();
    let mut c = CompiledGraph::compile(&g).unwrap();
    let good0 = c.run_legacy(&[xv.clone()]).unwrap();
    assert_eq!(good0[0].to_vec_f64(), vec![10.0]);
    let stats_good = c.last_stats().unwrap().clone();

    let out_id = c.graph.outputs()[0];
    let x_id = c.graph.input_ids()[0];
    let sum_id = c
        .graph
        .live_ids()
        .into_iter()
        .find(|&id| {
            id != x_id
                && id != out_id
                && matches!(c.graph.node(id).unwrap().op, Op::ReduceAll(ReduceOp::Sum))
        })
        .expect("compiled graph must retain the reduction node");

    // Replace the scalar output node with a broadcast add: the reduction node
    // still executes and fills its slot, then the output node produces a
    // [2]-shaped tensor and fails the graph's inferred scalar shape check.
    {
        let node = c.graph.node_mut(out_id).unwrap();
        node.op = Op::Binary(ElemBinary::Add);
        node.inputs = vec![sum_id, x_id];
    }
    let err = c.run_legacy(&[xv.clone()]).unwrap_err();
    match err {
        AigError::Invalid(msg) => {
            assert!(msg.contains("kernel for add produced shape"), "{msg}");
        }
        other => panic!("unexpected error {other:?}"),
    }
    // A second failing run behaves the same (no stale slots leak through).
    let err2 = c.run_legacy(&[xv.clone()]).unwrap_err();
    match err2 {
        AigError::Invalid(msg) => {
            assert!(msg.contains("kernel for add produced shape"), "{msg}");
        }
        other => panic!("unexpected error {other:?}"),
    }

    // Restore the original node; the next runs must match the reference and
    // restore the same statistics.
    {
        let node = c.graph.node_mut(out_id).unwrap();
        node.op = Op::Unary(ElemUnary::Neg);
        node.inputs = vec![sum_id];
    }
    for _ in 0..3 {
        let good = c.run_legacy(&[xv.clone()]).unwrap();
        assert_eq!(good[0].to_vec_f64(), vec![10.0]);
        assert_eq!(c.last_stats().unwrap(), &stats_good);
    }
    // The UIR path after the same error/mutation cycle also recovers.
    let good_uir = c.run_uir(&[xv.clone()]).unwrap();
    assert_eq!(good_uir[0].to_vec_f64(), vec![10.0]);
}

#[test]
fn prepared_plan_returned_outputs_are_independent_of_slots() {
    let g = two_output_graph();
    let xv = f32t(
        &[4, 3],
        &[
            1.0, -2.0, 0.5, 0.25, 3.0, -1.5, 0.0, 0.75, -0.5, 2.0, 1.5, 0.25,
        ],
    );
    let mut ref_ex = Executor::new();
    let reference = ref_ex.run(&g, &[xv.clone()]).unwrap();
    let mut c = CompiledGraph::compile(&g).unwrap();
    let out1 = c.run_legacy(&[xv.clone()]).unwrap();
    for (a, b) in out1.iter().zip(reference.iter()) {
        close(a, b, 1e-5);
    }
    // Mutate the returned intermediate output in place; the next run must
    // build fresh values rather than reuse storage from the previous output.
    let mut first = out1[0].clone();
    {
        let s = first.as_f32_slice_mut().unwrap();
        for v in s.iter_mut() {
            *v = 1234.0;
        }
    }
    let out2 = c.run_legacy(&[xv.clone()]).unwrap();
    for (a, b) in out2.iter().zip(reference.iter()) {
        close(a, b, 1e-5);
    }
    // Distinct calls do not alias each other's intermediate storage.
    assert!(!out2[0].shares_storage_with(&first));
}

#[test]
fn prepared_plan_revalidates_device_after_graph_mutation() {
    let mut g = Graph::new();
    let x = g.input("x", &[2], DType::F64).unwrap();
    let y = g.unary(ElemUnary::Neg, x).unwrap();
    g.set_outputs(&[y]).unwrap();
    let xv = Tensor::from_slice_f64(&[2], &[3.0, -4.0]).unwrap();
    let mut c = CompiledGraph::compile(&g).unwrap();
    assert_eq!(
        c.run_legacy(&[xv.clone()]).unwrap()[0].to_vec_f64(),
        vec![-3.0, 4.0]
    );
    assert_eq!(
        c.run_uir(&[xv.clone()]).unwrap()[0].to_vec_f64(),
        vec![-3.0, 4.0]
    );

    // Device mutation changes the graph fingerprint and must bypass the
    // cached validation result.
    c.graph.set_device(Device::Cuda(0));
    let e = c.run_legacy(&[xv.clone()]).unwrap_err();
    match e {
        AigError::DeviceUnavailable(msg) => assert!(msg.contains("cuda:0"), "{msg}"),
        other => panic!("unexpected error {other:?}"),
    }
    let e_uir = c.run_uir(&[xv.clone()]).unwrap_err();
    assert!(matches!(e_uir, AigError::DeviceUnavailable(_)), "{e_uir:?}");

    // Restoring CPU clears the error and cached plans still execute correctly.
    c.graph.set_device(Device::Cpu);
    assert_eq!(
        c.run_legacy(&[xv.clone()]).unwrap()[0].to_vec_f64(),
        vec![-3.0, 4.0]
    );
    assert_eq!(
        c.run_uir(&[xv.clone()]).unwrap()[0].to_vec_f64(),
        vec![-3.0, 4.0]
    );
}
