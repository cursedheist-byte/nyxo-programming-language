//! Single-test integration binary: verifies the `NYXO_AIG_BACKEND=uir` switch
//! routes both `run_graph` and `CompiledGraph::run` through the unified UIR
//! pipeline.  Kept in its own test binary so mutating the process environment
//! cannot race with other tests.

use nyx_aig::*;
use nyx_tensor::{allclose, DType, Tensor};

#[test]
fn env_switch_routes_graph_execution_through_uir() {
    let prev = std::env::var("NYXO_AIG_BACKEND").ok();
    std::env::set_var("NYXO_AIG_BACKEND", "uir");
    assert!(uir_backend_requested());

    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F64).unwrap();
    let y = g.input("y", &[3], DType::F64).unwrap();
    let add = g.add_op(x, y).unwrap();
    let sm = g.softmax(add, 1).unwrap();
    let red = g.reduce_all(ReduceOp::Mean, sm).unwrap();
    g.set_outputs(&[sm, red]).unwrap();
    g.validate().unwrap();

    let inputs = vec![
        Tensor::from_slice_f64(&[2, 3], &[0.5, -0.25, 1.0, 0.1, 0.2, 0.3]).unwrap(),
        Tensor::from_slice_f64(&[3], &[0.2, -0.1, 0.4]).unwrap(),
    ];

    // Reference via explicit legacy executor (which does not consult the env).
    let mut ex = Executor::new();
    let reference = ex.run(&g, &inputs).unwrap();

    let direct = run_graph(&g, &inputs).unwrap();
    for (a, b) in reference.iter().zip(direct.iter()) {
        let (ok, diff) = allclose(a, b, 1e-12, 1e-12).unwrap();
        assert!(ok, "run_graph env path differs by {diff}");
    }

    let mut c = CompiledGraph::compile(&g).unwrap();
    let outs = c.run(&inputs).unwrap();
    for (a, b) in reference.iter().zip(outs.iter()) {
        let (ok, diff) = allclose(a, b, 1e-12, 1e-12).unwrap();
        assert!(ok, "CompiledGraph env path differs by {diff}");
    }
    assert_eq!(c.last_stats().unwrap().nodes_executed, 3);
    assert_eq!(c.cache.misses(), c.kernel_plan.len());

    // Non-UIR values keep the legacy path.
    std::env::set_var("NYXO_AIG_BACKEND", "legacy");
    assert!(!uir_backend_requested());
    let legacy_outs = run_graph(&g, &inputs).unwrap();
    for (a, b) in reference.iter().zip(legacy_outs.iter()) {
        assert_eq!(a.to_raw_bytes(), b.to_raw_bytes());
    }

    match prev {
        Some(v) => std::env::set_var("NYXO_AIG_BACKEND", v),
        None => std::env::remove_var("NYXO_AIG_BACKEND"),
    }
}
