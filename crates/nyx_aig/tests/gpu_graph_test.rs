//! OpenCL execution tests for `nyx_aig::GpuCompiledGraph` / `run_graph_gpu`.
//!
//! When no usable OpenCL GPU is present the execution tests print the reason
//! and return without pretending the GPU ran; the compile-time rejection
//! tests run unconditionally.

use nyx_aig::*;
use nyx_tensor::gpu::{probe_opencl, GpuContext, GpuError};
use nyx_tensor::{allclose, DType, Device, Tensor};

fn open_or_skip(test: &str) -> Option<GpuContext> {
    let probe = probe_opencl();
    if !probe.available {
        eprintln!("[{}] skipping GPU graph test: {}", test, probe.reason);
        return None;
    }
    match GpuContext::open_default() {
        Ok(ctx) => Some(ctx),
        Err(GpuError::Unavailable(reason)) => {
            eprintln!("[{}] skipping GPU graph test: {}", test, reason);
            None
        }
        Err(e) => panic!("[{}] GPU context open failed unexpectedly: {}", test, e),
    }
}

fn f32t(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_slice_f32(shape, data).unwrap()
}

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
    f32t(shape, &data)
}

fn assert_close(a: &Tensor, b: &Tensor, rtol: f64, atol: f64, what: &str) {
    assert_eq!(a.shape(), b.shape(), "{}: shape mismatch", what);
    assert_eq!(a.dtype(), b.dtype(), "{}: dtype mismatch", what);
    if a.numel() == 0 {
        return;
    }
    let (ok, diff) = allclose(a, b, rtol, atol).unwrap();
    assert!(
        ok,
        "{}: tensors differ by {} (rtol {}, atol {})\ngpu:  {:?}\ncpu:  {:?}",
        what,
        diff,
        rtol,
        atol,
        a.to_vec_f64(),
        b.to_vec_f64()
    );
}

#[test]
fn gpu_compiled_graph_matches_cpu_on_matmul_elementwise_softmax_reduce() {
    let Some(ctx) =
        open_or_skip("gpu_compiled_graph_matches_cpu_on_matmul_elementwise_softmax_reduce")
    else {
        return;
    };
    let stream = ctx.default_stream();
    let mut g = Graph::new();
    let x = g.input("x", &[4, 8], DType::F32).unwrap();
    let w = g.constant(seeded(&[8, 5], 11));
    let bias = g.constant(seeded(&[4, 5], 23));
    let mm = g.matmul(x, w).unwrap();
    let add = g.binary(ElemBinary::Add, mm, bias).unwrap();
    let scaled = g.add(Op::Scalar(ScalarOp::Mul, 0.5), &[add]).unwrap();
    let act = g.add(Op::Unary(ElemUnary::Relu), &[scaled]).unwrap();
    let probs = g.softmax(act, 1).unwrap();
    let total = g.reduce_all(ReduceOp::Sum, probs).unwrap();
    g.set_outputs(&[probs, total]).unwrap();

    let input = seeded(&[4, 8], 7);
    let cpu = run_graph(&g, &[input.clone()]).unwrap();

    let mut compiled = GpuCompiledGraph::compile(&g).unwrap();
    assert_eq!(compiled.inputs.len(), 1);
    assert_eq!(compiled.inputs[0].name, "x");
    assert_eq!(compiled.graph.outputs().len(), 2);
    let gpu = compiled.run(&ctx, stream, &[input]).unwrap();
    assert_eq!(gpu.len(), 2);
    assert_eq!(gpu[0].shape(), &[4, 5]);
    assert_eq!(gpu[1].shape(), &[] as &[usize]);
    assert_eq!(gpu[0].dtype(), DType::F32);
    assert_close(&gpu[0], &cpu[0], 2e-4, 2e-4, "softmax output");
    assert_close(&gpu[1], &cpu[1], 2e-4, 2e-4, "sum output");
    // Softmax rows sum to 1 within tolerance.
    let row_sums = nyx_tensor::sum_axis(&gpu[0], 1, false)
        .unwrap()
        .to_vec_f64();
    for (i, s) in row_sums.iter().enumerate() {
        assert!((s - 1.0).abs() < 1e-4, "row {} sum = {}", i, s);
    }

    let st = compiled.last_stats().unwrap();
    assert_eq!(st.nodes_executed, 6, "matmul/add/scale/relu/softmax/reduce");
    assert_eq!(st.inputs_uploaded, 1);
    assert_eq!(st.constants_uploaded, 2);
    assert_eq!(st.outputs_downloaded, 2);
    // Intermediate buffers with a single last consumer are released early.
    assert!(st.values_released >= 3, "released {}", st.values_released);

    // A compiled graph is reusable across calls.
    let input2 = seeded(&[4, 8], 99);
    let cpu2 = run_graph(&g, &[input2.clone()]).unwrap();
    let gpu2 = compiled.run(&ctx, stream, &[input2]).unwrap();
    assert_close(&gpu2[0], &cpu2[0], 2e-4, 2e-4, "softmax second call");
}

#[test]
fn gpu_graph_helper_runs_layernorm_gelu_silu_chain() {
    let Some(ctx) = open_or_skip("gpu_graph_helper_runs_layernorm_gelu_silu_chain") else {
        return;
    };
    let stream = ctx.default_stream();
    let mut g = Graph::new();
    let x = g.input("x", &[3, 8], DType::F32).unwrap();
    let w = g.constant(seeded(&[8], 31));
    let b = g.constant(seeded(&[8], 37));
    let ln = g.layer_norm(x, Some(w), Some(b), &[8], 1e-5).unwrap();
    let gelu = g.add(Op::Unary(ElemUnary::Gelu), &[ln]).unwrap();
    let silu = g.add(Op::Unary(ElemUnary::Silu), &[gelu]).unwrap();
    let sig = g.add(Op::Unary(ElemUnary::Sigmoid), &[silu]).unwrap();
    let th = g.add(Op::Unary(ElemUnary::Tanh), &[sig]).unwrap();
    g.set_outputs(&[th]).unwrap();

    let input = seeded(&[3, 8], 41);
    let cpu = run_graph(&g, &[input.clone()]).unwrap();
    let gpu = run_graph_gpu(&g, &ctx, stream, &[input]).unwrap();
    assert_eq!(gpu[0].shape(), &[3, 8]);
    assert_close(&gpu[0], &cpu[0], 2e-3, 2e-4, "layernorm+activations");
}

#[test]
fn gpu_graph_log_softmax_scalar_sub_and_mean_max_reductions() {
    let Some(ctx) = open_or_skip("gpu_graph_log_softmax_scalar_sub_and_mean_max_reductions") else {
        return;
    };
    let stream = ctx.default_stream();
    let mut g = Graph::new();
    let x = g.input("x", &[4, 6], DType::F32).unwrap();
    let ls = g.log_softmax(x, 1).unwrap();
    let sub = g.add(Op::Scalar(ScalarOp::Sub, 0.25), &[ls]).unwrap();
    let add = g.add(Op::Scalar(ScalarOp::Add, 1.5), &[sub]).unwrap();
    let mean = g.reduce_all(ReduceOp::Mean, add).unwrap();
    let max = g.reduce_all(ReduceOp::Max, add).unwrap();
    g.set_outputs(&[mean, max]).unwrap();

    let input = seeded(&[4, 6], 53);
    let cpu = run_graph(&g, &[input.clone()]).unwrap();
    let gpu = run_graph_gpu(&g, &ctx, stream, &[input]).unwrap();
    assert_eq!(gpu.len(), 2);
    assert_eq!(gpu[0].shape(), &[] as &[usize]);
    assert_close(&gpu[0], &cpu[0], 1e-4, 1e-4, "mean");
    assert_close(&gpu[1], &cpu[1], 1e-4, 1e-4, "max");
}

#[test]
fn gpu_device_resident_inputs_and_outputs() {
    let Some(ctx) = open_or_skip("gpu_device_resident_inputs_and_outputs") else {
        return;
    };
    let stream = ctx.default_stream();
    let mut g = Graph::new();
    let a = g.input("a", &[2, 4], DType::F32).unwrap();
    let b = g.input("b", &[4, 3], DType::F32).unwrap();
    let mm = g.matmul(a, b).unwrap();
    let y = g.add(Op::Binary(ElemBinary::Mul), &[mm, mm]).unwrap();
    g.set_outputs(&[y]).unwrap();

    let mut compiled = GpuCompiledGraph::compile(&g).unwrap();
    assert_eq!(compiled.inputs[0].name, "a");
    assert_eq!(compiled.inputs[1].name, "b");
    let ha = seeded(&[2, 4], 61);
    let hb = seeded(&[4, 3], 67);
    let ga = ctx.upload_tensor(&ha, stream).unwrap();
    let gb = ctx.upload_tensor(&hb, stream).unwrap();
    let outs = compiled.run_device(&ctx, stream, vec![ga, gb]).unwrap();
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].shape(), &[2, 3]);
    let host = ctx.download_tensor(&outs[0], stream).unwrap();
    let cpu = run_graph(&g, &[ha, hb]).unwrap();
    assert_close(&host, &cpu[0], 1e-4, 2e-4, "device-resident matmul*2");
    let st = compiled.last_stats().unwrap();
    assert_eq!(st.inputs_uploaded, 0, "no host uploads inside run_device");
    assert_eq!(st.outputs_downloaded, 0);
    assert_eq!(st.nodes_executed, 2);
}

#[test]
fn gpu_input_count_shape_and_dtype_errors() {
    let Some(ctx) = open_or_skip("gpu_input_count_shape_and_dtype_errors") else {
        return;
    };
    let stream = ctx.default_stream();
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2], DType::F32).unwrap();
    let y = g.add(Op::Unary(ElemUnary::Relu), &[x]).unwrap();
    g.set_outputs(&[y]).unwrap();
    let mut compiled = GpuCompiledGraph::compile(&g).unwrap();

    let ok = seeded(&[2, 2], 71);
    let err = compiled.run(&ctx, stream, &[]).unwrap_err();
    assert!(matches!(err, AigError::InputMismatch(_)), "{:?}", err);
    let wrong_shape = seeded(&[4, 1], 73);
    let err = compiled.run(&ctx, stream, &[wrong_shape]).unwrap_err();
    assert!(matches!(err, AigError::InputMismatch(_)), "{:?}", err);
    let f64_input = Tensor::from_slice_f64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let err = compiled.run(&ctx, stream, &[f64_input]).unwrap_err();
    assert!(matches!(err, AigError::InputMismatch(_)), "{:?}", err);
    // The failures above never leave the executor in a broken state.
    let out = compiled.run(&ctx, stream, &[ok]).unwrap();
    assert_eq!(out[0].shape(), &[2, 2]);
}

fn expect_unsupported(g: &Graph, needles: &[&str]) {
    match GpuCompiledGraph::compile(g) {
        Err(AigError::UnsupportedOp(msg)) => {
            for n in needles {
                assert!(
                    msg.contains(n),
                    "expected UnsupportedOp message to contain {:?}, got {:?}",
                    n,
                    msg
                );
            }
        }
        other => panic!(
            "expected UnsupportedOp containing {:?}, got {:?}",
            needles, other
        ),
    }
}

#[test]
fn gpu_unsupported_ops_fail_explicitly_at_compile() {
    // Binary div (no OpenCL kernel).
    let mut g = Graph::new();
    let x = g.input("x", &[4], DType::F32).unwrap();
    let y = g.input("y", &[4], DType::F32).unwrap();
    let z = g.binary(ElemBinary::Div, x, y).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["binary", "div", "no OpenCL kernel"]);

    // Unsupported unary (exp).
    let mut g = Graph::new();
    let x = g.input("x", &[4], DType::F32).unwrap();
    let z = g.add(Op::Unary(ElemUnary::Exp), &[x]).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["unary", "exp"]);

    // Unsupported scalar op (div).
    let mut g = Graph::new();
    let x = g.input("x", &[4], DType::F32).unwrap();
    let z = g.add(Op::Scalar(ScalarOp::Div, 2.0), &[x]).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["scalar", "div"]);

    // Broadcasting binary add is rejected (GPU kernels need equal shapes).
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let b = g.constant(seeded(&[3], 3));
    let z = g.binary(ElemBinary::Add, x, b).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["equal shapes", "no broadcasting"]);

    // Softmax on a non-last axis.
    let mut g = Graph::new();
    let x = g.input("x", &[3, 4], DType::F32).unwrap();
    let z = g.softmax(x, 0).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["last axis"]);

    // Axis reduction (only reduce_all is supported).
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let z = g
        .add(
            Op::Reduce {
                op: ReduceOp::Sum,
                axis: 1,
                keepdim: false,
            },
            &[x],
        )
        .unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["axis reduction", "sum"]);

    // Reduce-all min is unsupported.
    let mut g = Graph::new();
    let x = g.input("x", &[4], DType::F32).unwrap();
    let z = g.reduce_all(ReduceOp::Min, x).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["reduce-all", "min"]);

    // Reshape is a view op with no OpenCL kernel.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let z = g.reshape(x, &[3, 2]).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["reshape"]);

    // RmsNorm / embedding have no OpenCL kernel.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 4], DType::F32).unwrap();
    let w = g.constant(seeded(&[4], 5));
    let z = g.rms_norm(x, Some(w), &[4], 1e-5).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["rms_norm"]);

    // Fused MatMulBias has no OpenCL kernel yet and is rejected explicitly.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3], DType::F32).unwrap();
    let w = g.constant(seeded(&[3, 4], 7));
    let b = g.constant(seeded(&[4], 8));
    let z = g.matmul_bias(x, w, b).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["matmul_bias", "no OpenCL kernel"]);

    // Fused MatMulBiasAct has no OpenCL kernel yet and is rejected explicitly
    // for every activation, never silently unfused.
    for act in [
        ElemUnary::Relu,
        ElemUnary::Gelu,
        ElemUnary::Tanh,
        ElemUnary::Sigmoid,
        ElemUnary::Silu,
    ] {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3], DType::F32).unwrap();
        let w = g.constant(seeded(&[3, 4], 7));
        let b = g.constant(seeded(&[4], 8));
        let z = g.matmul_bias_act(x, w, b, act).unwrap();
        g.set_outputs(&[z]).unwrap();
        expect_unsupported(&g, &["matmul_bias_act", "no OpenCL kernel"]);
    }

    // Non-float32 graphs are rejected explicitly.
    let mut g = Graph::new();
    let x = g.input("x", &[4], DType::F64).unwrap();
    let z = g.add(Op::Unary(ElemUnary::Relu), &[x]).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["float32 only", "float64"]);

    // Fused elementwise nodes are CPU-only; the GPU compiler never fuses.
    let mut g = Graph::new();
    let x = g.input("x", &[8], DType::F32).unwrap();
    let a = g.add(Op::Unary(ElemUnary::Relu), &[x]).unwrap();
    let b = g.add(Op::Unary(ElemUnary::Sigmoid), &[a]).unwrap();
    g.set_outputs(&[b]).unwrap();
    assert!(
        fuse_elementwise(&mut g) > 0,
        "expected a fused elementwise node"
    );
    expect_unsupported(&g, &["fused elementwise", "CPU-only"]);
    // The same graph compiles for the GPU when left unfused.
    let mut unfused = Graph::new();
    let x = unfused.input("x", &[8], DType::F32).unwrap();
    let a = unfused.add(Op::Unary(ElemUnary::Relu), &[x]).unwrap();
    let b = unfused.add(Op::Unary(ElemUnary::Sigmoid), &[a]).unwrap();
    unfused.set_outputs(&[b]).unwrap();
    let compiled = GpuCompiledGraph::compile(&unfused).unwrap();
    assert_eq!(compiled.folded, 0, "factory should not fuse");
}

#[test]
fn gpu_layer_norm_requires_affine_params_and_1d_tail() {
    // LayerNorm without weight/bias is rejected (OpenCL kernel is affine).
    let mut g = Graph::new();
    let x = g.input("x", &[2, 4], DType::F32).unwrap();
    let z = g.layer_norm(x, None, None, &[4], 1e-5).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["layer_norm", "x, weight, bias"]);

    // Multi-dimensional normalized_shape is rejected.
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3, 4], DType::F32).unwrap();
    let w = g.constant(seeded(&[12], 7));
    let b = g.constant(seeded(&[12], 9));
    let z = g.layer_norm(x, Some(w), Some(b), &[3, 4], 1e-5).unwrap();
    g.set_outputs(&[z]).unwrap();
    expect_unsupported(&g, &["1-D normalized_shape"]);
}

#[test]
fn gpu_cuda_requested_graph_is_rejected_as_device_unavailable() {
    let mut g = Graph::new();
    let x = g.input("x", &[4], DType::F32).unwrap();
    let z = g.add(Op::Unary(ElemUnary::Relu), &[x]).unwrap();
    g.set_outputs(&[z]).unwrap();
    g.set_device(Device::Cuda(0));
    match GpuCompiledGraph::compile(&g) {
        Err(AigError::DeviceUnavailable(msg)) => {
            assert!(msg.contains("Cuda(0)"), "unexpected message: {}", msg);
        }
        other => panic!("expected DeviceUnavailable, got {:?}", other),
    }
    // check_gpu_supported reports the same without compiling.
    assert!(matches!(
        check_gpu_supported(&g),
        Err(AigError::DeviceUnavailable(_))
    ));
}
