//! AI graph intermediate representation, optimization passes, memory planning,
//! kernel selection and execution for NYXO.
//!
//! The crate is dependency-free apart from the workspace's own `nyx_tensor`
//! and `nyx_json` crates.  It provides:
//!
//! * a static-shape, static-dtype tensor graph IR ([`Graph`]);
//! * shape and dtype propagation ([`Graph::validate`]);
//! * optimization passes: constant folding, algebraic simplification, common
//!   subexpression elimination, elementwise kernel fusion and dead code
//!   elimination ([`optimize`]);
//! * static specialization of inputs ([`specialize`]);
//! * liveness based memory planning with buffer slot reuse ([`plan_memory`]);
//! * CPU kernel selection, feature gating and a persistent kernel cache
//!   ([`KernelCache`], [`CompiledGraph`]);
//! * an interpreter ([`run_graph`]) whose per-node semantics call the same
//!   kernels as the unfused tensor engine, so numerical differences are
//!   limited to floating-point rounding inside fused chains;
//! * optional OpenCL execution of the float32 kernel subset
//!   ([`GpuCompiledGraph`], [`run_graph_gpu`]) with explicit
//!   [`AigError::UnsupportedOp`] errors for ops without an OpenCL kernel;
//! * exact JSON serialization of graphs ([`graph_to_json`], [`graph_from_json`]).
//!
//! CPU execution is the default. Assigning a CUDA device to a graph makes
//! CPU execution fail with [`AigError::DeviceUnavailable`]; a CPU result is
//! never reported as a GPU result. GPU execution is an explicit separate
//! entry point ([`run_graph_gpu`]) on a real [`nyx_tensor::gpu::GpuContext`],
//! and never falls back to the CPU for unsupported ops.

use std::fmt;

pub mod exec;
pub mod gpu;
pub mod ir;
pub mod opt;
pub mod plan;
pub mod serialize;
pub mod uir_bridge;

pub use exec::{run_graph, run_node, ExecutionStats, Executor};
pub use gpu::{check_gpu_supported, run_graph_gpu, GpuCompiledGraph, GpuExecutionStats};
pub use ir::{
    ElemBinary, ElemExpr, ElemUnary, Graph, GraphStats, Node, NodeId, Op, OpCategory, ReduceOp,
    ScalarOp,
};
pub use opt::{
    cse, eliminate_dead, fold_constants, fuse_elementwise, fuse_matmul_bias, fuse_matmul_bias_act,
    fuse_softmax_scaled, optimize, simplify, specialize, OptReport, PassReport,
};
pub use plan::{
    plan_memory, select_kernel, BufferSlot, CompiledGraph, InputSpec, KernelCache, KernelClass,
    KernelKey, KernelPlan, MemoryPlan, SelectedKernel,
};
pub use serialize::{graph_from_json, graph_to_json};
pub use uir_bridge::{
    compile_graph_to_uir, graph_to_uir, run_graph_via_uir, run_graph_via_uir_with_report,
    uir_backend_requested, UirRunReport,
};

/// Error type for graph construction, optimization and execution.
#[derive(Debug, Clone, PartialEq)]
pub enum AigError {
    Shape(String),
    Type(String),
    Invalid(String),
    Tensor(String),
    Json(String),
    DeviceUnavailable(String),
    MissingInput(String),
    InputMismatch(String),
    /// An op (or op configuration) has no OpenCL kernel in the GPU executor.
    UnsupportedOp(String),
    /// An error reported by the OpenCL runtime.
    Gpu(String),
}

impl fmt::Display for AigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AigError::Shape(m) => write!(f, "shape error: {}", m),
            AigError::Type(m) => write!(f, "type error: {}", m),
            AigError::Invalid(m) => write!(f, "invalid graph: {}", m),
            AigError::Tensor(m) => write!(f, "tensor error: {}", m),
            AigError::Json(m) => write!(f, "json error: {}", m),
            AigError::DeviceUnavailable(m) => write!(f, "device unavailable: {}", m),
            AigError::MissingInput(m) => write!(f, "missing input: {}", m),
            AigError::InputMismatch(m) => write!(f, "input mismatch: {}", m),
            AigError::UnsupportedOp(m) => write!(f, "unsupported GPU op: {}", m),
            AigError::Gpu(m) => write!(f, "GPU error: {}", m),
        }
    }
}

impl std::error::Error for AigError {}

impl From<nyx_tensor::TensorError> for AigError {
    fn from(e: nyx_tensor::TensorError) -> Self {
        match e {
            nyx_tensor::TensorError::ShapeMismatch(m) => AigError::Shape(m),
            nyx_tensor::TensorError::InvalidArgument(m) => AigError::Invalid(m),
            other => AigError::Tensor(other.to_string()),
        }
    }
}

impl From<nyx_json::JsonError> for AigError {
    fn from(e: nyx_json::JsonError) -> Self {
        AigError::Json(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, AigError>;
