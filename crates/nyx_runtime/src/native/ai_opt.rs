//! AI-aware SSA passes and the numeric-region bridge to `nyx_aig`.
//!
//! `nyx_aig` is the tensor dataflow graph IR behind `nyx_ai.graph`.  This
//! module connects it to the native SSA compiler in two ways that never change
//! the meaning of an ordinary NYXO program:
//!
//! * [`local_cse_pass`] removes duplicate scalar expressions inside a basic
//!   block, the same redundancy elimination `nyx_aig::opt::cse` performs for
//!   elementwise tensor graphs.  Only instructions whose operands *and* result
//!   are immutable built-in scalars (int, float, bool, str, None) are merged:
//!   container-producing operations such as `list + list` allocate fresh
//!   objects in Python and must never be shared, and comparisons or `not` on
//!   user objects can run arbitrary dunder methods and are left alone.
//! * [`extract_float_region`] and [`plan_module_regions`] lower straight-line
//!   floating-point arithmetic regions from SSA into an equivalent
//!   `nyx_aig::ir::Graph`, so the AI graph optimizer (constant folding,
//!   simplification, CSE, elementwise fusion), the memory planner and the
//!   kernel selector can analyse them.  This is a planning/diagnostic bridge:
//!   code generation keeps the original SSA, and the tests prove that the
//!   optimized graph evaluates to the same values as the native function.

use std::collections::{HashMap, HashSet};

use nyx_aig::ir::{ElemBinary, ElemUnary, Graph as AigGraph, NodeId};
use nyx_aig::opt as aig_opt;
use nyx_aig::plan::{plan_memory, KernelPlan};
use nyx_tensor::{cpu, DType, Tensor};

use super::ir::*;
use super::opt::remap_uses;

/// Aggregate result of the AI-aware SSA passes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiPassReport {
    /// Scalar instructions replaced by an earlier equivalent in the same block.
    pub cse_reused: usize,
    /// Straight-line float regions lowered to `nyx_aig`.
    pub regions: usize,
    /// Graph nodes before `nyx_aig::opt::optimize` (sum over regions).
    pub nodes_before: usize,
    /// Graph nodes after `nyx_aig::opt::optimize` (sum over regions).
    pub nodes_after: usize,
    /// Elementwise groups fused by the AI graph optimizer (sum over regions).
    pub fused_groups: usize,
}

// ---------------------------------------------------------------------------
// Local CSE for immutable scalar SSA values
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Hash)]
enum ScalarKey {
    ConstInt(i64),
    ConstBigInt(String),
    ConstFloat(u64),
    ConstBool(bool),
    ConstStr(String),
    ConstNone,
    Bin(BinOp, ValueId, ValueId),
    Un(UnOp, ValueId),
    Cmp(CmpOp, ValueId, ValueId),
}

/// Literal constants are immutable scalars: identical literals share one SSA
/// value, which also exposes duplicate expressions that differ only in the
/// identity of their constant operands (`a * b + 3` written twice).
fn const_key(kind: &InstKind) -> Option<ScalarKey> {
    match kind {
        InstKind::ConstInt(i) => Some(ScalarKey::ConstInt(*i)),
        InstKind::ConstBigInt(s) => Some(ScalarKey::ConstBigInt(s.clone())),
        InstKind::ConstFloat(x) => Some(ScalarKey::ConstFloat(x.to_bits())),
        InstKind::ConstBool(b) => Some(ScalarKey::ConstBool(*b)),
        InstKind::ConstStr(s) => Some(ScalarKey::ConstStr(s.clone())),
        InstKind::ConstNone => Some(ScalarKey::ConstNone),
        _ => None,
    }
}

fn immutable_scalar(t: &Ty) -> bool {
    matches!(t, Ty::Bool | Ty::Int | Ty::Float | Ty::Str | Ty::None)
}

fn resolve_use(subst: &HashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    let mut hops = 0usize;
    while let Some(&next) = subst.get(&v) {
        if next == v || hops > 64 {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

fn scalar_key(
    f: &Func,
    v: ValueId,
    kind: &InstKind,
    subst: &HashMap<ValueId, ValueId>,
) -> Option<ScalarKey> {
    if !immutable_scalar(&f.values.get(v)?.ty) {
        return None;
    }
    let operand_ok = |id: ValueId| {
        f.values
            .get(id)
            .map(|info| immutable_scalar(&info.ty))
            .unwrap_or(false)
    };
    match kind {
        InstKind::Bin { op, a, b } => {
            if operand_ok(*a) && operand_ok(*b) {
                Some(ScalarKey::Bin(
                    *op,
                    resolve_use(subst, *a),
                    resolve_use(subst, *b),
                ))
            } else {
                None
            }
        }
        InstKind::Un { op, a } => {
            if operand_ok(*a) {
                Some(ScalarKey::Un(*op, resolve_use(subst, *a)))
            } else {
                None
            }
        }
        InstKind::Cmp { op, a, b } => {
            // `in` / `not in` may call `__contains__` on a container and are
            // never treated as pure scalar expressions.
            if matches!(op, CmpOp::In | CmpOp::NotIn) {
                return None;
            }
            if operand_ok(*a) && operand_ok(*b) && immutable_scalar(&f.values[*a].ty) {
                Some(ScalarKey::Cmp(
                    *op,
                    resolve_use(subst, *a),
                    resolve_use(subst, *b),
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn local_cse_func(f: &mut Func) -> usize {
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    let nblocks = f.blocks.len();
    for bi in 0..nblocks {
        let insts = f.blocks[bi].insts.clone();
        let mut seen: HashMap<ScalarKey, ValueId> = HashMap::new();
        let mut dead: HashSet<ValueId> = HashSet::new();
        for v in insts {
            let kind = match f.insts.get(&v) {
                Some(k) => k.clone(),
                None => continue,
            };
            let key = match const_key(&kind) {
                Some(k) => k,
                None => match scalar_key(f, v, &kind, &subst) {
                    Some(k) => k,
                    None => continue,
                },
            };
            if let Some(&first) = seen.get(&key) {
                // `first` is defined earlier in the same block, so it
                // dominates every use of `v` (SSA dominance).
                subst.insert(v, first);
                dead.insert(v);
            } else {
                seen.insert(key, v);
            }
        }
        if !dead.is_empty() {
            f.blocks[bi].insts.retain(|v| !dead.contains(v));
        }
    }
    let reused = subst.len();
    if reused == 0 {
        return 0;
    }
    for inst in f.insts.values_mut() {
        remap_uses(inst, &mut |x| resolve_use(&subst, x));
    }
    for blk in &mut f.blocks {
        match &mut blk.term {
            Term::Branch { cond, .. } => *cond = resolve_use(&subst, *cond),
            Term::Return(Some(rv)) => *rv = resolve_use(&subst, *rv),
            Term::Goto(_) | Term::Return(None) | Term::Unreachable => {}
        }
    }
    reused
}

/// Run scalar local CSE over every function of the module and return the
/// number of replaced instructions.  Called by `optimize_and_assign` right
/// after constant folding; dead duplicates are removed by the later DCE pass.
pub fn local_cse_pass(module: &mut IrModule) -> usize {
    let mut total = 0;
    for f in &mut module.funcs {
        total += local_cse_func(f);
    }
    total
}

// ---------------------------------------------------------------------------
// Floating-point region extraction into nyx_aig
// ---------------------------------------------------------------------------

/// A straight-line floating-point SSA region lowered to an equivalent
/// `nyx_aig` graph.  `inputs` lists graph inputs in graph input order; each
/// entry is `(graph_input_name, ssa_param_value)`.
#[derive(Clone, Debug)]
pub struct FloatRegion {
    pub root: ValueId,
    pub inputs: Vec<(String, ValueId)>,
    pub graph: AigGraph,
}

const MAX_REGION_DEPTH: usize = 512;

fn elem_binary(op: BinOp) -> Option<ElemBinary> {
    match op {
        BinOp::Add => Some(ElemBinary::Add),
        BinOp::Sub => Some(ElemBinary::Sub),
        BinOp::Mul => Some(ElemBinary::Mul),
        BinOp::Div => Some(ElemBinary::Div),
        BinOp::Pow => Some(ElemBinary::Pow),
        // Floor division and modulo round differently from anything in the
        // graph IR; leave those regions to native code generation.
        BinOp::FloorDiv
        | BinOp::Mod
        | BinOp::LShift
        | BinOp::RShift
        | BinOp::BitOr
        | BinOp::BitXor
        | BinOp::BitAnd => None,
    }
}

struct RegionBuilder<'a> {
    f: &'a Func,
    graph: AigGraph,
    memo: HashMap<ValueId, NodeId>,
    inputs: Vec<(String, ValueId)>,
    depth_budget: usize,
}

impl<'a> RegionBuilder<'a> {
    fn param_index(&self, v: ValueId) -> Option<usize> {
        self.f.param_values.iter().position(|&p| p == v)
    }

    fn lower(&mut self, v: ValueId) -> Option<NodeId> {
        if let Some(&n) = self.memo.get(&v) {
            return Some(n);
        }
        if self.depth_budget == 0 {
            return None;
        }
        self.depth_budget -= 1;
        let info = self.f.values.get(v)?;
        if info.ty != Ty::Float {
            self.depth_budget += 1;
            return None;
        }
        // Function parameters become graph inputs (F64 scalars).
        if let Some(pi) = self.param_index(v) {
            let base = self
                .f
                .param_names
                .get(pi)
                .cloned()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("arg{}", pi));
            let mut name = base.clone();
            let mut suffix = 1usize;
            while self.inputs.iter().any(|(n, _)| *n == name) {
                name = format!("{}_{}", base, suffix);
                suffix += 1;
            }
            let node = self.graph.input(&name, &[], DType::F64).ok()?;
            self.inputs.push((name, v));
            self.memo.insert(v, node);
            self.depth_budget += 1;
            return Some(node);
        }
        let kind = self.f.insts.get(&v)?.clone();
        let node = match kind {
            InstKind::ConstFloat(c) => self.graph.constant(Tensor::scalar(c, DType::F64)),
            InstKind::ConstInt(i) => {
                // A mixed int literal inside a float expression: Python
                // converts it to the nearest f64, which `i as f64` matches.
                self.graph.constant(Tensor::scalar(i as f64, DType::F64))
            }
            InstKind::Copy(src) => {
                let n = self.lower(src)?;
                self.memo.insert(v, n);
                self.depth_budget += 1;
                return Some(n);
            }
            InstKind::Bin { op, a, b } => {
                let eop = elem_binary(op)?;
                let na = self.lower(a)?;
                let nb = self.lower(b)?;
                self.graph.binary(eop, na, nb).ok()?
            }
            InstKind::Un { op: UnOp::Neg, a } => {
                let na = self.lower(a)?;
                self.graph.unary(ElemUnary::Neg, na).ok()?
            }
            InstKind::Un { op: UnOp::Pos, a } => {
                let n = self.lower(a)?;
                self.memo.insert(v, n);
                self.depth_budget += 1;
                return Some(n);
            }
            _ => {
                self.depth_budget += 1;
                return None;
            }
        };
        self.memo.insert(v, node);
        self.depth_budget += 1;
        Some(node)
    }
}

/// Lower the straight-line floating-point cone of `root` into a `nyx_aig`
/// graph computing the same scalar `f64` value.  Returns `None` when the cone
/// contains anything other than float parameters, numeric constants and
/// add/sub/mul/div/pow/neg (loops via phi nodes, calls, floor division, ...).
pub fn extract_float_region(f: &Func, root: ValueId) -> Option<FloatRegion> {
    if f.values.get(root)?.ty != Ty::Float {
        return None;
    }
    let mut b = RegionBuilder {
        f,
        graph: AigGraph::new(),
        memo: HashMap::new(),
        inputs: Vec::new(),
        depth_budget: MAX_REGION_DEPTH,
    };
    let out = b.lower(root)?;
    b.graph.set_outputs(&[out]).ok()?;
    Some(FloatRegion {
        root,
        inputs: b.inputs,
        graph: b.graph,
    })
}

/// Planning summary for one straight-line float region after the AI graph
/// optimizer, memory planner and kernel selector have run on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionPlan {
    pub func: String,
    pub root: ValueId,
    pub inputs: usize,
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub folded: usize,
    pub simplified: usize,
    pub cse: usize,
    pub fused_groups: usize,
    pub peak_bytes: usize,
    pub naive_bytes: usize,
    pub kernels: Vec<String>,
}

fn is_float_region_op(f: &Func, v: ValueId) -> bool {
    if f.values.get(v).map(|i| &i.ty) != Some(&Ty::Float) {
        return false;
    }
    match f.insts.get(&v) {
        Some(InstKind::Bin { op, .. }) => elem_binary(*op).is_some(),
        Some(InstKind::Un { op, .. }) => matches!(op, UnOp::Neg | UnOp::Pos),
        Some(InstKind::Copy(_)) => true,
        _ => false,
    }
}

/// Find the region roots of one function: float arithmetic definitions that no
/// other float-region operation consumes.
pub fn region_roots(f: &Func) -> Vec<ValueId> {
    let mut consumed: HashSet<ValueId> = HashSet::new();
    for (&v, kind) in &f.insts {
        if !is_float_region_op(f, v) {
            continue;
        }
        match kind {
            InstKind::Bin { a, b, .. } | InstKind::Cmp { a, b, .. } => {
                consumed.insert(*a);
                consumed.insert(*b);
            }
            InstKind::Un { a, .. } | InstKind::Copy(a) => {
                consumed.insert(*a);
            }
            _ => {}
        }
    }
    let mut roots: Vec<ValueId> = f
        .insts
        .keys()
        .copied()
        .filter(|&v| is_float_region_op(f, v) && !consumed.contains(&v))
        .collect();
    roots.sort_unstable();
    roots
}

fn plan_region(func: &str, region: FloatRegion) -> RegionPlan {
    let mut graph = region.graph;
    let report = aig_opt::optimize(&mut graph);
    let memory = plan_memory(&graph).ok();
    let kernel_plan = KernelPlan::build(&graph, &cpu::detect_cpu());
    let kernels: Vec<String> = kernel_plan.selected.iter().map(|s| s.key.label()).collect();
    RegionPlan {
        func: func.to_string(),
        root: region.root,
        inputs: region.inputs.len(),
        nodes_before: report.nodes_before,
        nodes_after: report.nodes_after,
        folded: report.passes.folded,
        simplified: report.passes.simplified,
        cse: report.passes.cse,
        fused_groups: report.fused_groups,
        peak_bytes: memory.as_ref().map(|m| m.peak_bytes).unwrap_or(0),
        naive_bytes: memory.as_ref().map(|m| m.naive_bytes).unwrap_or(0),
        kernels,
    }
}

/// Plan every straight-line float region of one function.
pub fn plan_function_regions(f: &Func) -> Vec<RegionPlan> {
    region_roots(f)
        .into_iter()
        .filter_map(|root| extract_float_region(f, root))
        .map(|region| plan_region(&f.name, region))
        .collect()
}

/// Plan every straight-line float region in the module and aggregate the
/// results.  Used by the `NYXO_AI_PLAN` diagnostic and by the compiler tests.
pub fn plan_module_regions(module: &IrModule) -> (AiPassReport, Vec<RegionPlan>) {
    let mut report = AiPassReport::default();
    let mut plans = Vec::new();
    for f in &module.funcs {
        for plan in plan_function_regions(f) {
            report.regions += 1;
            report.nodes_before += plan.nodes_before;
            report.nodes_after += plan.nodes_after;
            report.fused_groups += plan.fused_groups;
            plans.push(plan);
        }
    }
    (report, plans)
}
