//! Memory planning, CPU kernel selection and the kernel cache.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::Arc;

use nyx_tensor::{CpuInfo, DType, Device, Tensor};

use crate::exec::{ExecutionStats, Executor, PreparedLegacyPlan};
use crate::ir::{Graph, NodeId, Op, OpCategory};
use crate::opt::{optimize, OptReport};
use crate::{AigError, Result};

// ---------------------------------------------------------------------------
// Kernel selection and cache
// ---------------------------------------------------------------------------

/// Kernel family selected for a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelClass {
    ElementwiseGeneric,
    FusedElementwise,
    MatMulF32Avx,
    MatMulF32Scalar,
    MatMulF64,
    MatMulGeneric,
    MatMulBiasF32Avx,
    MatMulBiasF64,
    MatMulBiasGeneric,
    MatMulBiasActF32Avx,
    MatMulBiasActF64,
    MatMulBiasActGeneric,
    ShapeView,
    Concat,
    Reduce,
    ReduceAll,
    Softmax,
    Normalization,
    Embedding,
}

impl KernelClass {
    pub fn name(self) -> &'static str {
        match self {
            KernelClass::ElementwiseGeneric => "cpu.elementwise.generic",
            KernelClass::FusedElementwise => "cpu.elementwise.fused",
            KernelClass::MatMulF32Avx => "cpu.matmul.f32.avx1",
            KernelClass::MatMulF32Scalar => "cpu.matmul.f32.scalar",
            KernelClass::MatMulF64 => "cpu.matmul.f64.scalar",
            KernelClass::MatMulGeneric => "cpu.matmul.generic",
            KernelClass::MatMulBiasF32Avx => "cpu.matmul_bias.f32.avx1",
            KernelClass::MatMulBiasF64 => "cpu.matmul_bias.f64.scalar",
            KernelClass::MatMulBiasGeneric => "cpu.matmul_bias.generic",
            KernelClass::MatMulBiasActF32Avx => "cpu.matmul_bias_act.f32.avx1",
            KernelClass::MatMulBiasActF64 => "cpu.matmul_bias_act.f64.scalar",
            KernelClass::MatMulBiasActGeneric => "cpu.matmul_bias_act.generic",
            KernelClass::ShapeView => "cpu.shape.view-or-copy",
            KernelClass::Concat => "cpu.concat.copy",
            KernelClass::Reduce => "cpu.reduce.axis",
            KernelClass::ReduceAll => "cpu.reduce.all",
            KernelClass::Softmax => "cpu.softmax.stable",
            KernelClass::Normalization => "cpu.norm.f64stats",
            KernelClass::Embedding => "cpu.embedding.gather",
        }
    }
}

/// Cache key for a selected kernel: class, operand/output dtypes, output
/// shape and implementation variant.  Two nodes with the same key dispatch
/// to the same compiled kernel path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelKey {
    pub class: KernelClass,
    pub dtype: DType,
    pub lhs_dtype: Option<DType>,
    pub rhs_dtype: Option<DType>,
    pub shape: Vec<usize>,
    pub variant: &'static str,
}

impl KernelKey {
    pub fn label(&self) -> String {
        format!("{}:{:?}:{:?}", self.class.name(), self.shape, self.dtype)
    }
}

/// One kernel-plan entry for a live node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedKernel {
    pub node: NodeId,
    pub key: KernelKey,
    pub implementation: &'static str,
}

/// Select the CPU kernel for one node.  Returns `None` for input and constant
/// nodes, which execute without a kernel call.
pub fn select_kernel(graph: &Graph, id: NodeId, cpu: &CpuInfo) -> Option<KernelKey> {
    let node = graph.node(id)?;
    let class = match node.op.category() {
        OpCategory::Input | OpCategory::Const => return None,
        OpCategory::Elementwise => KernelClass::ElementwiseGeneric,
        OpCategory::FusedElementwise => KernelClass::FusedElementwise,
        OpCategory::MatMul => {
            let a = graph.node(node.inputs[0]).unwrap();
            let b = graph.node(node.inputs[1]).unwrap();
            let two_d_compatible = a.shape.len() <= 2 && b.shape.len() <= 2;
            if node.dtype == DType::F32
                && a.dtype == DType::F32
                && b.dtype == DType::F32
                && two_d_compatible
            {
                if cpu.features.avx {
                    KernelClass::MatMulF32Avx
                } else {
                    KernelClass::MatMulF32Scalar
                }
            } else if node.dtype == DType::F64
                && a.dtype == DType::F64
                && b.dtype == DType::F64
                && two_d_compatible
            {
                KernelClass::MatMulF64
            } else {
                KernelClass::MatMulGeneric
            }
        }
        OpCategory::MatMulBias => {
            let a = graph.node(node.inputs[0]).unwrap();
            let b = graph.node(node.inputs[1]).unwrap();
            let bias = graph.node(node.inputs[2]).unwrap();
            let two_d = a.shape.len() == 2
                && b.shape.len() == 2
                && (bias.shape.len() == 1 || bias.shape.len() == 2);
            let is_act = matches!(node.op, Op::MatMulBiasAct { .. });
            if node.dtype == DType::F32
                && a.dtype == DType::F32
                && b.dtype == DType::F32
                && bias.dtype == DType::F32
                && two_d
            {
                if cpu.features.avx {
                    if is_act {
                        KernelClass::MatMulBiasActF32Avx
                    } else {
                        KernelClass::MatMulBiasF32Avx
                    }
                } else if is_act {
                    KernelClass::MatMulBiasActGeneric
                } else {
                    KernelClass::MatMulBiasGeneric
                }
            } else if node.dtype == DType::F64
                && a.dtype == DType::F64
                && b.dtype == DType::F64
                && bias.dtype == DType::F64
                && two_d
            {
                if is_act {
                    KernelClass::MatMulBiasActF64
                } else {
                    KernelClass::MatMulBiasF64
                }
            } else if is_act {
                KernelClass::MatMulBiasActGeneric
            } else {
                KernelClass::MatMulBiasGeneric
            }
        }
        OpCategory::Shape => KernelClass::ShapeView,
        OpCategory::Concat => KernelClass::Concat,
        OpCategory::Reduce => match node.op {
            Op::ReduceAll(_) => KernelClass::ReduceAll,
            _ => KernelClass::Reduce,
        },
        OpCategory::Softmax => KernelClass::Softmax,
        OpCategory::Normalization => KernelClass::Normalization,
        OpCategory::Embedding => KernelClass::Embedding,
    };
    let (lhs_dtype, rhs_dtype, variant) = match node.op.category() {
        OpCategory::MatMul => {
            let a = graph.node(node.inputs[0]).unwrap();
            let b = graph.node(node.inputs[1]).unwrap();
            let variant = match class {
                KernelClass::MatMulF32Avx => "avx1-dot+scratch-pool+threads",
                KernelClass::MatMulF32Scalar => "scalar-dot+scratch-pool",
                KernelClass::MatMulF64 => "f64-dot+scratch-pool",
                _ => "generic-batched-f64acc",
            };
            (Some(a.dtype), Some(b.dtype), variant)
        }
        OpCategory::MatMulBias => {
            let a = graph.node(node.inputs[0]).unwrap();
            let b = graph.node(node.inputs[1]).unwrap();
            let variant = match class {
                KernelClass::MatMulBiasF32Avx => "avx1-gemm+epilogue-bias",
                KernelClass::MatMulBiasF64 => "f64-fallback-matmul+add",
                KernelClass::MatMulBiasActF32Avx => "avx1-gemm+epilogue-bias-act",
                KernelClass::MatMulBiasActF64 => "f64-fallback-matmul+bias+act",
                KernelClass::MatMulBiasActGeneric => "generic-fallback-matmul+bias+act",
                _ => "generic-fallback-matmul+add",
            };
            (Some(a.dtype), Some(b.dtype), variant)
        }
        _ => (None, None, "cpu-generic"),
    };
    Some(KernelKey {
        class,
        dtype: node.dtype,
        lhs_dtype,
        rhs_dtype,
        shape: node.shape.clone(),
        variant,
    })
}

fn implementation_of(class: KernelClass) -> &'static str {
    match class {
        KernelClass::ElementwiseGeneric => "nyx_tensor::ops/unary_map (f64 math, broadcast)",
        KernelClass::FusedElementwise => {
            "nyx_uir::eval::eval_fused (shared single-pass f64 expression, AVX1/scalar tile kernels)"
        }
        KernelClass::MatMulF32Avx => {
            "nyx_tensor::ops::matmul -> cpu::dot_f32 (runtime AVX1, thread pool, scratch pool)"
        }
        KernelClass::MatMulF32Scalar => {
            "nyx_tensor::ops::matmul -> cpu::dot_f32_scalar (scalar fallback, scratch pool)"
        }
        KernelClass::MatMulF64 => "nyx_tensor::ops::matmul (f64 scalar 2-D dot)",
        KernelClass::MatMulGeneric => "nyx_tensor::ops::matmul (batched/generic f64 accumulation)",
        KernelClass::MatMulBiasF32Avx => {
            "nyx_tensor::ops::matmul_bias -> cpu::gemm_f32*_bias (fused per-column bias epilogue, AVX1/scalar)"
        }
        KernelClass::MatMulBiasF64 => "nyx_tensor::ops::matmul_bias (f64 matmul + broadcast add fallback)",
        KernelClass::MatMulBiasGeneric => {
            "nyx_tensor::ops::matmul_bias (matmul + broadcast add fallback for non-fused layouts/dtypes/ranks)"
        }
        KernelClass::MatMulBiasActF32Avx => {
            "nyx_tensor::ops::matmul_bias_act -> cpu::gemm_f32*_bias (fused per-column bias + activation epilogue, AVX1/scalar)"
        }
        KernelClass::MatMulBiasActF64 => {
            "nyx_tensor::ops::matmul_bias_act (f64 matmul + broadcast add + activation fallback)"
        }
        KernelClass::MatMulBiasActGeneric => {
            "nyx_tensor::ops::matmul_bias_act (fallback matmul + broadcast add + activation for non-fused layouts/dtypes/ranks)"
        }
        KernelClass::ShapeView => {
            "nyx_tensor::Tensor view ops (reshape/transpose/permute/broadcast)"
        }
        KernelClass::Concat => "nyx_tensor::concat",
        KernelClass::Reduce => "nyx_tensor::sum_axis/mean_axis/max_axis/min_axis",
        KernelClass::ReduceAll => "nyx_tensor::sum_all/mean_all/max_all/min_all",
        KernelClass::Softmax => {
            "nyx_tensor::softmax/log_softmax/softmax_scaled (max-subtracted row kernels)"
        }
        KernelClass::Normalization => "nyx_tensor::layer_norm/rms_norm (f64 statistics)",
        KernelClass::Embedding => "nyx_tensor::embedding (row gather)",
    }
}

/// Kernel dispatch plan for every executable node of a graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelPlan {
    pub selected: Vec<SelectedKernel>,
}

impl KernelPlan {
    pub fn build(graph: &Graph, cpu: &CpuInfo) -> KernelPlan {
        let mut selected = Vec::new();
        for id in graph.live_ids() {
            if let Some(key) = select_kernel(graph, id, cpu) {
                let implementation = implementation_of(key.class);
                selected.push(SelectedKernel {
                    node: id,
                    key,
                    implementation,
                });
            }
        }
        KernelPlan { selected }
    }

    pub fn len(&self) -> usize {
        self.selected.len()
    }

    pub fn is_empty(&self) -> bool {
        self.selected.is_empty()
    }

    pub fn class_counts(&self) -> HashMap<KernelClass, usize> {
        let mut counts = HashMap::new();
        for s in &self.selected {
            *counts.entry(s.key.class).or_insert(0) += 1;
        }
        counts
    }
}

/// Small deterministic non-cryptographic hasher for structural graph
/// fingerprints and kernel-cache keys.  SipHash's collision resistance buys
/// little for internal, caller-built graph structures and costs measurable
/// time on every compiled-graph invocation.
#[derive(Clone, Default)]
struct FastHasher {
    hash: u64,
}

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

impl FastHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.hash = (self.hash.rotate_left(5) ^ v).wrapping_mul(FAST_HASH_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_le_bytes(c.try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(FAST_HASH_K);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            let v = u64::from_le_bytes(buf) ^ ((rem.len() as u64) << 56);
            h = (h.rotate_left(5) ^ v).wrapping_mul(FAST_HASH_K);
        }
        self.hash = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_i8(&mut self, i: i8) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_i16(&mut self, i: i16) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_isize(&mut self, i: isize) {
        self.mix(i as u64);
    }
}

/// Persistent cache of kernel selections shared across graph runs.
///
/// The cache does not compile machine code at runtime; it memoises the
/// selected kernel variant and its usage count for each `(class, dtype,
/// shape, variant)` key so repeated compilation/execution of identical
/// shapes avoids re-selecting, and it drives the runtime dispatch table.
#[derive(Clone, Debug, Default)]
pub struct KernelCache {
    uses: HashMap<KernelKey, usize, BuildHasherDefault<FastHasher>>,
    order: Vec<KernelKey>,
    hits: usize,
    misses: usize,
}

impl KernelCache {
    pub fn new() -> KernelCache {
        KernelCache::default()
    }

    /// Register a key.  Returns `true` when it was already cached (a hit).
    pub fn lookup(&mut self, key: &KernelKey) -> bool {
        if let Some(count) = self.uses.get_mut(key) {
            *count += 1;
            self.hits += 1;
            true
        } else {
            self.uses.insert(key.clone(), 1);
            self.order.push(key.clone());
            self.misses += 1;
            false
        }
    }

    pub fn hits(&self) -> usize {
        self.hits
    }

    pub fn misses(&self) -> usize {
        self.misses
    }

    pub fn len(&self) -> usize {
        self.uses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.uses.is_empty()
    }

    pub fn uses_of(&self, key: &KernelKey) -> usize {
        self.uses.get(key).copied().unwrap_or(0)
    }

    pub fn keys(&self) -> &[KernelKey] {
        &self.order
    }

    pub fn clear(&mut self) {
        self.uses.clear();
        self.order.clear();
        self.hits = 0;
        self.misses = 0;
    }
}

// ---------------------------------------------------------------------------
// Memory planning
// ---------------------------------------------------------------------------

/// One planned buffer slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferSlot {
    pub id: usize,
    /// Slot size in bytes (the largest tensor assigned to the slot).
    pub bytes: usize,
    /// True for pinned constant buffers.
    pub constant: bool,
    /// Nodes whose output is stored in this slot, in assignment order.
    pub assigned: Vec<NodeId>,
}

/// Static memory plan with liveness-based slot reuse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub slots: Vec<BufferSlot>,
    /// Slot assigned to each node (`None` for inputs, which are caller-owned).
    pub node_slot: Vec<Option<usize>>,
    /// Sum of all slot sizes: the planned peak working set.
    pub peak_bytes: usize,
    /// Sum of all non-input buffers if nothing were reused or released.
    pub naive_bytes: usize,
    /// Bytes of non-input, non-constant buffers.
    pub intermediate_bytes: usize,
    /// Number of intermediate buffers assigned to a previously used slot.
    pub reused_buffers: usize,
}

fn tensor_bytes(shape: &[usize], dtype: DType) -> usize {
    shape.iter().product::<usize>() * dtype.itemsize()
}

/// Compute a liveness-based memory plan for `graph`.
///
/// Constants are pinned into static slots.  Intermediate buffers are assigned
/// to the smallest free slot that fits once the previous occupant's last use
/// has passed (the executing node itself still reads its inputs, so a slot
/// freed by node `k` becomes available at node `k + 1`).  Graph outputs stay
/// live until the end.  Inputs are caller-owned and need no slot.
pub fn plan_memory(graph: &Graph) -> Result<MemoryPlan> {
    let nnodes = graph.nodes.len();
    let mut last_use = vec![0usize; nnodes];
    for id in graph.live_ids() {
        let node = graph.node(id).unwrap();
        for &src in &node.inputs {
            if id > last_use[src] {
                last_use[src] = id;
            }
        }
    }
    for &o in graph.outputs() {
        last_use[o] = usize::MAX;
    }

    let mut slots: Vec<BufferSlot> = Vec::new();
    let mut node_slot: Vec<Option<usize>> = vec![None; nnodes];
    let mut naive_bytes = 0usize;
    let mut intermediate_bytes = 0usize;
    let mut reused_buffers = 0usize;

    // Pinned constant slots first.
    for id in graph.live_ids() {
        let node = graph.node(id).unwrap();
        match node.op {
            Op::Input { .. } => {}
            Op::Const(_) => {
                let bytes = tensor_bytes(&node.shape, node.dtype);
                naive_bytes += bytes;
                let slot_id = slots.len();
                slots.push(BufferSlot {
                    id: slot_id,
                    bytes,
                    constant: true,
                    assigned: vec![id],
                });
                node_slot[id] = Some(slot_id);
            }
            _ => {
                naive_bytes += tensor_bytes(&node.shape, node.dtype);
                intermediate_bytes += tensor_bytes(&node.shape, node.dtype);
            }
        }
    }

    // (slot_id, last_use_of_current_occupant) for dynamic slots in use.
    let mut active: Vec<(usize, usize)> = Vec::new();
    let mut free: Vec<usize> = Vec::new();

    for id in graph.live_ids() {
        let node = graph.node(id).unwrap();
        if matches!(node.op, Op::Input { .. } | Op::Const(_)) {
            continue;
        }
        // Release dynamic slots whose last consumer ran before this node.
        let mut still_active = Vec::with_capacity(active.len());
        for (slot_id, lu) in active.drain(..) {
            if lu < id {
                free.push(slot_id);
            } else {
                still_active.push((slot_id, lu));
            }
        }
        active = still_active;
        // Best fit: smallest free slot that is large enough.
        let bytes = tensor_bytes(&node.shape, node.dtype);
        let mut best: Option<(usize, usize)> = None; // (position in free, slot_id)
        for (pos, &slot_id) in free.iter().enumerate() {
            if slots[slot_id].bytes >= bytes {
                match best {
                    Some((_, bsid)) if slots[bsid].bytes <= slots[slot_id].bytes => {}
                    _ => best = Some((pos, slot_id)),
                }
            }
        }
        let slot_id = match best {
            Some((pos, slot_id)) => {
                free.swap_remove(pos);
                reused_buffers += 1;
                slot_id
            }
            None => {
                let slot_id = slots.len();
                slots.push(BufferSlot {
                    id: slot_id,
                    bytes,
                    constant: false,
                    assigned: Vec::new(),
                });
                slot_id
            }
        };
        slots[slot_id].assigned.push(id);
        node_slot[id] = Some(slot_id);
        active.push((slot_id, last_use[id]));
    }

    let peak_bytes = slots.iter().map(|s| s.bytes).sum();
    Ok(MemoryPlan {
        slots,
        node_slot,
        peak_bytes,
        naive_bytes,
        intermediate_bytes,
        reused_buffers,
    })
}

// ---------------------------------------------------------------------------
// Compiled graph
// ---------------------------------------------------------------------------

/// Declared signature of one graph input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// A graph compiled for CPU execution: optimized, memory-planned and with a
/// kernel dispatch plan and cache.
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    pub graph: Graph,
    pub report: OptReport,
    pub cpu: CpuInfo,
    pub memory: MemoryPlan,
    pub kernel_plan: KernelPlan,
    pub cache: KernelCache,
    pub inputs: Vec<InputSpec>,
    last_stats: Option<ExecutionStats>,
    /// Execution statistics of this compiled graph, computed once at compile
    /// time (the UIR path reports the same counters as the legacy executor).
    exec_stats: ExecutionStats,
    /// Lazily lowered/optimized UIR module for this compiled graph (reused by
    /// `run_uir` and the `NYXO_AIG_BACKEND=uir` path; cleared if compilation
    /// fails and populated on first successful invocation).
    uir_module: Option<nyx_uir::Module>,
    /// Pre-decoded execution plan for `uir_module`, built once alongside the
    /// module so repeated UIR runs do not recompile it on every invocation.
    uir_compiled: Option<Arc<nyx_uir::interp::CompiledModule>>,
    /// Graph fingerprint for which `uir_module`/`uir_compiled` were built.
    uir_fingerprint: Option<u64>,
    /// Precomputed legacy execution metadata (liveness/release lists, input
    /// specs, lowered fused expressions).  Rebuilt if the public `graph`
    /// field is mutated so cached metadata can never go stale.
    legacy_plan: Option<PreparedLegacyPlan>,
    /// Fingerprint for which `graph.validate_device()` last succeeded.  An
    /// unchanged graph cannot change device validity, so the per-call node walk
    /// is skipped while the fingerprint still matches; any mutation (including
    /// a device change) produces a new fingerprint and forces revalidation.
    validated_fingerprint: Option<u64>,
    /// Reusable per-node output storage for legacy execution.  `Tensor` owns
    /// its buffers, so the vector can outlive a call; entries are cleared
    /// before every run and after it returns or errors.
    legacy_slots: Vec<Option<Tensor>>,
}

/// Structural fingerprint of a graph's execution-relevant contents: node
/// presence, ops (including fused expressions and constant buffer identity),
/// operands, shapes, dtypes, devices and outputs.  Used to validate cached
/// per-graph execution plans and lowered modules against the public mutable
/// `CompiledGraph::graph` field.
pub(crate) fn graph_fingerprint(graph: &Graph) -> u64 {
    let mut h = FastHasher::default();
    0x9e37_79b9_7f4a_7c15u64.hash(&mut h);
    graph.nodes.len().hash(&mut h);
    graph.outputs.hash(&mut h);
    for slot in &graph.nodes {
        match slot {
            None => 0u8.hash(&mut h),
            Some(node) => {
                1u8.hash(&mut h);
                node.op.hash(&mut h);
                node.inputs.hash(&mut h);
                node.shape.hash(&mut h);
                node.dtype.hash(&mut h);
                node.device.hash(&mut h);
                if let Op::Const(t) = &node.op {
                    // `Op::Const` hashes only its discriminant; include the
                    // tensor's layout and buffer identity so replacing or
                    // copy-on-write-mutating a constant invalidates plans.
                    t.storage_identity().hash(&mut h);
                    t.storage_offset().hash(&mut h);
                    t.shape().hash(&mut h);
                    t.strides().hash(&mut h);
                    t.dtype().hash(&mut h);
                    t.device().hash(&mut h);
                }
            }
        }
    }
    h.finish()
}

impl CompiledGraph {
    /// Validate, optimize, plan and compile `graph`.
    pub fn compile(graph: &Graph) -> Result<CompiledGraph> {
        graph.validate_device()?;
        graph.validate()?;
        let mut g = graph.clone();
        let report = optimize(&mut g);
        // Guarantee that no pass violated shape/dtype inference.
        g.validate()?;
        let cpu = nyx_tensor::detect_cpu();
        let memory = plan_memory(&g)?;
        let kernel_plan = KernelPlan::build(&g, &cpu);
        let inputs = g
            .input_ids()
            .into_iter()
            .map(|id| {
                let n = g.node(id).unwrap();
                let name = match &n.op {
                    Op::Input { name } => name.clone(),
                    _ => String::new(),
                };
                InputSpec {
                    name,
                    shape: n.shape.clone(),
                    dtype: n.dtype,
                }
            })
            .collect();
        let exec_stats = graph_exec_stats(&g);
        let fingerprint = graph_fingerprint(&g);
        let legacy_plan = PreparedLegacyPlan::build(&g, fingerprint);
        Ok(CompiledGraph {
            graph: g,
            report,
            cpu,
            memory,
            kernel_plan,
            cache: KernelCache::new(),
            inputs,
            last_stats: None,
            exec_stats,
            uir_module: None,
            uir_compiled: None,
            uir_fingerprint: None,
            legacy_plan: Some(legacy_plan),
            validated_fingerprint: None,
            legacy_slots: Vec::new(),
        })
    }

    /// Run the compiled graph.  Inputs are given in declaration order.
    ///
    /// With `NYXO_AIG_BACKEND=uir` the graph is executed through the unified
    /// UIR pipeline (verifier, shared optimizer, UIR interpreter); otherwise
    /// the legacy AIG executor runs.  Kernel-cache statistics, `last_stats`
    /// and error semantics are identical on both paths.
    pub fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let use_uir = crate::uir_bridge::uir_backend_requested();
        self.run_backend(inputs, use_uir)
    }

    /// Run the compiled graph explicitly through the legacy AIG executor,
    /// ignoring `NYXO_AIG_BACKEND`.  This is the explicit counterpart of
    /// `run_uir` used for backend-parity tests and benchmarks.
    pub fn run_legacy(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.run_backend(inputs, false)
    }

    /// Run the compiled graph explicitly through the unified UIR pipeline
    /// (AIG → UIR → verifier → shared optimizer → UIR interpreter).
    pub fn run_uir(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.run_backend(inputs, true)
    }

    /// Validate cached execution plans against the current contents of the
    /// public `graph` field; rebuild them (and the public `inputs` signature)
    /// if the caller mutated the graph.  Returns the current fingerprint.
    fn sync_cached_plan(&mut self) -> u64 {
        let fp = graph_fingerprint(&self.graph);
        let fresh = self
            .legacy_plan
            .as_ref()
            .map_or(false, |p| p.fingerprint == fp);
        if !fresh {
            self.exec_stats = graph_exec_stats(&self.graph);
            let plan = PreparedLegacyPlan::build(&self.graph, fp);
            self.inputs = plan.input_specs.clone();
            self.legacy_plan = Some(plan);
        }
        fp
    }

    fn run_backend(&mut self, inputs: &[Tensor], use_uir: bool) -> Result<Vec<Tensor>> {
        let fp = self.sync_cached_plan();
        if self.validated_fingerprint != Some(fp) {
            self.graph.validate_device()?;
            self.validated_fingerprint = Some(fp);
        }
        for sel in &self.kernel_plan.selected {
            self.cache.lookup(&sel.key);
        }
        if use_uir {
            if self.uir_module.is_none() || self.uir_fingerprint != Some(fp) {
                let (module, _opt) = crate::uir_bridge::compile_graph_to_uir(&self.graph)?;
                let compiled = Arc::new(nyx_uir::interp::CompiledModule::compile(&module));
                self.uir_module = Some(module);
                self.uir_compiled = Some(compiled);
                self.uir_fingerprint = Some(fp);
            }
            let plan = self.legacy_plan.as_ref().unwrap();
            let outputs = crate::uir_bridge::run_module_via_uir_compiled(
                self.uir_module.as_ref().unwrap(),
                self.uir_compiled.as_ref().unwrap(),
                &self.graph,
                &plan.input_specs,
                inputs,
            )?;
            self.last_stats = Some(self.exec_stats.clone());
            return Ok(outputs);
        }
        let mut ex = Executor::new();
        let result = {
            let plan = self.legacy_plan.as_ref().unwrap();
            ex.run_prepared_with_slots(&self.graph, plan, inputs, &mut self.legacy_slots)
        };
        // Drop any retained intermediates (including after an error) while
        // keeping the vector's capacity for the next call.
        self.legacy_slots.clear();
        let outs = result?;
        self.last_stats = Some(ex.stats);
        Ok(outs)
    }

    /// Run the compiled graph with inputs supplied by name.
    pub fn run_named(&mut self, feed: &[(&str, Tensor)]) -> Result<Vec<Tensor>> {
        // Keep named lookup in sync if the public `graph` field was mutated.
        self.sync_cached_plan();
        let mut ordered: Vec<Tensor> = Vec::with_capacity(self.inputs.len());
        for spec in &self.inputs {
            let found = feed.iter().find(|(n, _)| *n == spec.name);
            match found {
                Some((_, t)) => ordered.push(t.clone()),
                None => return Err(AigError::MissingInput(spec.name.clone())),
            }
        }
        if let Some((extra, _)) = feed
            .iter()
            .find(|(n, _)| !self.inputs.iter().any(|s| s.name == *n))
        {
            return Err(AigError::InputMismatch(format!(
                "unknown input '{}'",
                extra
            )));
        }
        self.run(&ordered)
    }

    /// Stats of the most recent [`CompiledGraph::run`].
    pub fn last_stats(&self) -> Option<&ExecutionStats> {
        self.last_stats.as_ref()
    }

    /// Verify the compiled graph still has valid shapes and devices.
    pub fn validate(&self) -> Result<()> {
        self.graph.validate_device()?;
        self.graph.validate()
    }

    /// True when the compiled graph targets the CPU (the only backend in this
    /// build).
    pub fn is_cpu_only(&self) -> bool {
        self.graph
            .live_ids()
            .into_iter()
            .all(|id| self.graph.node(id).unwrap().device == Device::Cpu)
    }
}

/// Compute the same execution statistics the legacy [`Executor`] reports
/// without running kernels; used when graph execution is delegated to UIR.
pub(crate) fn graph_exec_stats(graph: &Graph) -> ExecutionStats {
    let mut stats = ExecutionStats::default();
    let live = graph.live_ids();
    let nnodes = graph.nodes.len();
    let mut last_use = vec![0usize; nnodes];
    for &id in &live {
        let node = graph.node(id).unwrap();
        for &src in &node.inputs {
            if id > last_use[src] {
                last_use[src] = id;
            }
        }
    }
    for &o in graph.outputs() {
        last_use[o] = usize::MAX;
    }
    let mut is_output = vec![false; nnodes];
    for &o in graph.outputs() {
        is_output[o] = true;
    }
    let mut released = vec![false; nnodes];
    let mut live_bytes: usize = 0;
    for &id in &live {
        let node = graph.node(id).unwrap();
        match &node.op {
            Op::Input { .. } | Op::Const(_) => {}
            op => {
                let bytes = node.shape.iter().product::<usize>() * node.dtype.itemsize();
                stats.nodes_executed += 1;
                stats.intermediate_bytes += bytes;
                if matches!(op, Op::FusedElem(_)) {
                    stats.fused_nodes += 1;
                }
                live_bytes += bytes;
                if live_bytes > stats.peak_live_bytes {
                    stats.peak_live_bytes = live_bytes;
                }
                for &src in &node.inputs {
                    if last_use[src] == id && !is_output[src] && !released[src] {
                        let sn = graph.node(src).unwrap();
                        if !matches!(sn.op, Op::Const(_)) {
                            released[src] = true;
                            stats.values_released += 1;
                            if !matches!(sn.op, Op::Input { .. }) {
                                let sb = sn.shape.iter().product::<usize>() * sn.dtype.itemsize();
                                live_bytes = live_bytes.saturating_sub(sb);
                            }
                        }
                    }
                }
            }
        }
    }
    stats
}
