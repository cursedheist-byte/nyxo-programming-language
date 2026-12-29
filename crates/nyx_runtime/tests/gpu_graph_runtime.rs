//! Language-level execution of `nyx_ai.graph` GPU subset through the runtime.
//!
//! Skips (with the explicit probe/open reason) when no usable OpenCL GPU is
//! present. On a real GPU the graph runs on the device through
//! `GpuCompiledGraph` / `run_graph_gpu` and is compared against the CPU path;
//! unsupported graphs raise `NotImplementedError` before any device is opened.

use nyx_tensor::gpu::{probe_opencl, GpuContext};

fn execute(source: &'static str) -> (bool, String, String) {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let exec = nyx_runtime::project::execute_source(source, "<gpu_graph_runtime>");
            let describe = match &exec.error {
                Some(e) => format!("{}: {}", e.class, e.message),
                None => String::new(),
            };
            (exec.succeeded(), exec.output(), describe)
        })
        .expect("interpreter thread starts")
        .join()
        .expect("interpreter thread finishes")
}

#[test]
fn gpu_graph_execution_matches_cpu_through_runtime() {
    let probe = probe_opencl();
    if !probe.available {
        eprintln!("[gpu_graph_runtime] skipping: {}", probe.reason);
        return;
    }
    if let Err(e) = GpuContext::open_default() {
        eprintln!(
            "[gpu_graph_runtime] skipping: OpenCL context open failed: {}",
            e
        );
        return;
    }

    let source = r#"
from nyx_ai import Tensor, graph as G, gpu_available

g = G.Graph()
x = g.input("x", [2, 4], "float32")
w = g.constant(Tensor([[0.2, -0.1, 0.5], [0.4, 0.3, -0.2], [-0.6, 0.7, 0.1], [0.8, -0.5, 0.25]]))
b = g.constant(Tensor([[0.1, 0.0, -0.1], [0.05, -0.05, 0.02]]))
mm = g.matmul(x, w)
h = g.relu(g.add(mm, b))
p = g.softmax(h, -1)
s = g.reduce_all("sum", p)
g.set_outputs([p, s])

xin = Tensor([[1.0, -2.0, 0.5, 0.25], [-0.5, 1.5, -1.0, 2.0]])
cpu = G.run_graph(g, [xin])
print("probe:", gpu_available())

# Compiled GPU graph, reusable across calls.
cg = g.compile_gpu()
out = cg.run([xin])
print("run close:", out[0].allclose(cpu[0], 2e-4, 2e-4), out[1].allclose(cpu[1], 2e-4, 2e-4))
st = cg.last_stats()
print("stats:", st["nodes_executed"], st["inputs_uploaded"], st["constants_uploaded"], st["outputs_downloaded"], st["values_released"] >= 2)
xin2 = Tensor([[0.1, 0.2, -0.3, 0.4], [1.0, 0.0, -1.0, 0.5]])
cpu2 = G.run_graph(g, [xin2])
out2 = cg.run([xin2])
print("second close:", out2[0].allclose(cpu2[0], 2e-4, 2e-4), out2[1].allclose(cpu2[1], 2e-4, 2e-4))

# Module-level helper and explicit constructor.
h1 = G.run_graph_gpu(g, [xin])
print("helper close:", h1[0].allclose(cpu[0], 2e-4, 2e-4), h1[1].allclose(cpu[1], 2e-4, 2e-4))
cg2 = G.GpuCompiledGraph(g)
out3 = cg2.run([xin])
print("ctor close:", out3[0].allclose(cpu[0], 2e-4, 2e-4))
cg3 = G.GpuCompiledGraph.compile(g)
out4 = cg3.run([xin])
print("static close:", out4[1].allclose(cpu[1], 2e-4, 2e-4))

# Layernorm + exact GELU + SiLU chain (affine weight/bias, 1-D tail).
ln = G.Graph()
lx = ln.input("x", [2, 4], "float32")
lw = ln.constant(Tensor([1.0, 0.5, 1.5, 0.75]))
lb = ln.constant(Tensor([0.0, 0.1, -0.1, 0.2]))
ly = ln.silu(ln.gelu(ln.layer_norm(lx, lw, lb, [4], 1e-5)))
ln.set_outputs([ly])
lcpu = G.run_graph(ln, [xin])[0]
lgpu = G.run_graph_gpu(ln, [xin])[0]
print("layernorm chain close:", lgpu.allclose(lcpu, 3e-3, 3e-4))

# Input validation errors are explicit and leave the compiled graph usable.
try:
    cg.run([Tensor([[1.0, 2.0]])])
    print("bad input: no error")
except Exception as e:
    print("bad input:", type(e).__name__)
ok = cg.run([xin])
print("recovered:", ok[0].allclose(cpu[0], 2e-4, 2e-4))

# Unsupported op fails at compile time with NotImplementedError.
bad = G.Graph()
bx = bad.input("x", [2], "float32")
by = bad.input("y", [2], "float32")
bad.set_outputs([bad.div(bx, by)])
try:
    bad.compile_gpu()
    print("unsupported: no error")
except Exception as e:
    print("unsupported:", type(e).__name__, "div" in str(e))
"#;

    let (ok, out, describe) = execute(source);
    assert!(
        ok,
        "runtime execution failed: {}\noutput:\n{}",
        describe, out
    );
    let norm = out.replace("\r\n", "\n");
    let lines: Vec<&str> = norm
        .lines()
        .map(|l| l.trim_end())
        .filter(|l| !l.is_empty())
        .collect();
    let expected = [
        "probe: True",
        "run close: True True",
        "stats: 5 1 2 2 True",
        "second close: True True",
        "helper close: True True",
        "ctor close: True",
        "static close: True",
        "layernorm chain close: True",
        "bad input: ValueError",
        "recovered: True",
        "unsupported: NotImplementedError True",
    ];
    assert_eq!(lines, expected, "unexpected runtime output:\n{}", norm);
}
