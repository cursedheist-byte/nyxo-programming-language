//! Optimization passes over the AI graph IR.
//!
//! Every pass preserves the numerical result of the graph up to the rounding
//! behaviour documented on the pass:
//!
//! * constant folding evaluates constant subgraphs with the same kernels the
//!   interpreter uses, so folded results are bit-identical;
//! * algebraic simplification only applies identities that hold for every
//!   value including NaN and infinities (`+0`, `-0`, `*1`, `/1`, `^1`, `^0`,
//!   identity shape ops) and preserves shape and dtype.  The only observable
//!   difference is that `x + 0.0` on `-0.0` produces `+0.0` in IEEE
//!   arithmetic whereas the simplified graph returns `-0.0` (same numeric
//!   value, different zero sign); `x * 0`, `x - x`, `x / x` and
//!   `x ** 0`-style rewrites that would change NaN or infinity behaviour are
//!   never applied except for `x ** 0`, which is exactly `1.0` for every
//!   IEEE-754 value;
//! * CSE merges structurally identical pure operations;
//! * matmul-bias fusion rewrites `add(matmul(a, b), bias)` whose matmul has a
//!   single use into one [`Op::MatMulBias`] node, which is bit-identical to
//!   the unfused composition and lets the CPU GEMM add a per-column f32 bias
//!   in the microkernel epilogue;
//! * elementwise fusion merges single-use floating-point elementwise chains
//!   into one [`Op::FusedElem`] node.  The shared evaluator runs all-F32
//!   expressions (all operands and result F32, no embedded `Const`) in F32
//!   with the same per-op kernels as the unfused F32 chain, making them
//!   bit-identical; F64, mixed-dtype and constant-bearing expressions
//!   evaluate in `f64` and round once to the output dtype;
//! * dead code elimination removes nodes that do not reach a graph output.

use std::collections::HashMap;

use nyx_tensor::{DType, Device, Tensor};

use crate::exec;
use crate::ir::{ElemBinary, ElemExpr, Graph, NodeId, Op};
use crate::{AigError, Result};

/// Per-pass change counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassReport {
    pub folded: usize,
    pub simplified: usize,
    pub cse: usize,
    pub matmul_bias_fused: usize,
    pub fused: usize,
    pub dead: usize,
}

/// Summary of an [`optimize`] run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OptReport {
    pub iterations: usize,
    pub passes: PassReport,
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub fused_groups: usize,
}

impl OptReport {
    pub fn total_changes(&self) -> usize {
        self.passes.folded
            + self.passes.simplified
            + self.passes.cse
            + self.passes.matmul_bias_fused
            + self.passes.fused
            + self.passes.dead
    }
}

fn resolve(redirect: &[Option<NodeId>], mut id: NodeId) -> NodeId {
    while let Some(next) = redirect[id] {
        id = next;
    }
    id
}

/// Rewrite every input and output through `redirect` and remove redirected
/// nodes.  The caller must only redirect a node to a node with an identical
/// value, shape and dtype.
fn apply_redirects(graph: &mut Graph, redirect: &[Option<NodeId>]) {
    let n = graph.nodes.len();
    for id in 0..n {
        if redirect[id].is_some() {
            continue;
        }
        if let Some(node) = graph.nodes[id].as_mut() {
            for inp in node.inputs.iter_mut() {
                *inp = resolve(redirect, *inp);
            }
        }
    }
    for o in graph.outputs.iter_mut() {
        *o = resolve(redirect, *o);
    }
    for (id, r) in redirect.iter().enumerate() {
        if r.is_some() {
            graph.nodes[id] = None;
        }
    }
}

fn const_node<'a>(graph: &'a Graph, id: NodeId) -> Option<&'a Tensor> {
    match &graph.node(id)?.op {
        Op::Const(t) => Some(t),
        _ => None,
    }
}

/// If `id` is a constant scalar tensor and `pred` holds for its value, return
/// true.  The node must be a `Const` node (not a computed expression).
fn const_scalar_is(graph: &Graph, id: NodeId, pred: impl Fn(f64) -> bool) -> bool {
    match const_node(graph, id) {
        Some(t) if t.numel() == 1 => match t.item_f64() {
            Ok(v) => pred(v),
            Err(_) => false,
        },
        _ => false,
    }
}

fn const_scalar_dtype(graph: &Graph, id: NodeId) -> Option<DType> {
    const_node(graph, id).map(|t| t.dtype())
}

/// Fold every node whose inputs are all constants.
pub fn fold_constants(graph: &mut Graph) -> usize {
    let mut folded = 0;
    for id in graph.live_ids() {
        let node = match graph.node(id) {
            Some(n) => n,
            None => continue,
        };
        if matches!(node.op, Op::Input { .. } | Op::Const(_)) {
            continue;
        }
        if node.inputs.is_empty() || node.device != Device::Cpu {
            continue;
        }
        let mut args = Vec::with_capacity(node.inputs.len());
        let mut all_const = true;
        for &src in &node.inputs {
            match const_node(graph, src) {
                Some(t) => args.push(t.clone()),
                None => {
                    all_const = false;
                    break;
                }
            }
        }
        if !all_const {
            continue;
        }
        let op = node.op.clone();
        let shape = node.shape.clone();
        let dtype = node.dtype;
        match exec::execute(&op, &args, &shape, dtype) {
            Ok(t) => {
                let node = graph.node_mut(id).unwrap();
                node.op = Op::Const(t);
                node.inputs.clear();
                folded += 1;
            }
            // Leave nodes that fail at runtime (e.g. out-of-range embedding
            // indices) in place so execution reports the same error.
            Err(_) => {}
        }
    }
    folded
}

/// Algebraic simplification with exact identities only.
pub fn simplify(graph: &mut Graph) -> usize {
    let n = graph.nodes.len();
    let mut redirect: Vec<Option<NodeId>> = vec![None; n];
    let mut simplified = 0usize;

    for id in graph.live_ids() {
        // Resolve inputs through earlier rewrites first.
        {
            let node = graph.node_mut(id).unwrap();
            for inp in node.inputs.iter_mut() {
                *inp = resolve(&redirect, *inp);
            }
        }
        let node = graph.node(id).unwrap();
        let inputs = node.inputs.clone();
        let shape = node.shape.clone();
        let dtype = node.dtype;

        let mut alias: Option<NodeId> = None;
        let mut replaced_with_const: Option<Tensor> = None;

        match &node.op {
            Op::Binary(b) if inputs.len() == 2 => {
                let (a, b_id) = (inputs[0], inputs[1]);
                let a_shape = graph.node(a).unwrap().shape.clone();
                let a_dtype = graph.node(a).unwrap().dtype;
                let b_shape = graph.node(b_id).unwrap().shape.clone();
                let b_dtype = graph.node(b_id).unwrap().dtype;
                let same_as_a = shape == a_shape && dtype == a_dtype;
                let same_as_b = shape == b_shape && dtype == b_dtype;
                match b {
                    ElemBinary::Add => {
                        if const_scalar_is(graph, b_id, |v| v == 0.0)
                            && const_scalar_dtype(graph, b_id) == Some(a_dtype)
                            && same_as_a
                        {
                            alias = Some(a);
                        } else if const_scalar_is(graph, a, |v| v == 0.0)
                            && const_scalar_dtype(graph, a) == Some(b_dtype)
                            && same_as_b
                        {
                            alias = Some(b_id);
                        }
                    }
                    ElemBinary::Sub => {
                        if const_scalar_is(graph, b_id, |v| v == 0.0)
                            && const_scalar_dtype(graph, b_id) == Some(a_dtype)
                            && same_as_a
                        {
                            alias = Some(a);
                        }
                    }
                    ElemBinary::Mul => {
                        if const_scalar_is(graph, b_id, |v| v == 1.0)
                            && const_scalar_dtype(graph, b_id) == Some(a_dtype)
                            && same_as_a
                        {
                            alias = Some(a);
                        } else if const_scalar_is(graph, a, |v| v == 1.0)
                            && const_scalar_dtype(graph, a) == Some(b_dtype)
                            && same_as_b
                        {
                            alias = Some(b_id);
                        }
                    }
                    ElemBinary::Div => {
                        if const_scalar_is(graph, b_id, |v| v == 1.0)
                            && const_scalar_dtype(graph, b_id) == Some(a_dtype)
                            && same_as_a
                        {
                            alias = Some(a);
                        }
                    }
                    ElemBinary::Pow => {
                        if const_scalar_is(graph, b_id, |v| v == 1.0)
                            && const_scalar_dtype(graph, b_id) == Some(a_dtype)
                            && same_as_a
                        {
                            alias = Some(a);
                        } else if const_scalar_is(graph, b_id, |v| v == 0.0) {
                            // x ** 0 is exactly 1.0 for every IEEE-754 value
                            // including NaN and infinities.
                            replaced_with_const = Some(Tensor::ones(&shape, dtype));
                        }
                    }
                    _ => {}
                }
            }
            Op::Scalar(sop, s) => {
                let a = inputs[0];
                let a_shape = graph.node(a).unwrap().shape.clone();
                let a_dtype = graph.node(a).unwrap().dtype;
                let same = shape == a_shape && dtype == a_dtype;
                let identity = match sop {
                    crate::ir::ScalarOp::Add | crate::ir::ScalarOp::Sub => *s == 0.0,
                    crate::ir::ScalarOp::Mul | crate::ir::ScalarOp::Div => *s == 1.0,
                    crate::ir::ScalarOp::Pow => *s == 1.0,
                };
                if identity && same {
                    alias = Some(a);
                }
            }
            Op::Reshape(target) => {
                let a = inputs[0];
                if *target == graph.node(a).unwrap().shape {
                    alias = Some(a);
                } else if let Op::Reshape(_) = &graph.node(a).unwrap().op {
                    let origin = graph.node(a).unwrap().inputs[0];
                    // Flatten nested reshapes: the inner target shape does
                    // not affect values or memory order.
                    let node = graph.node_mut(id).unwrap();
                    node.inputs = vec![origin];
                    simplified += 1;
                }
            }
            Op::Transpose(d0, d1) => {
                let a = inputs[0];
                if d0 == d1 {
                    alias = Some(a);
                } else if let Op::Transpose(p0, p1) = &graph.node(a).unwrap().op {
                    if (p0 == d0 && p1 == d1) || (p0 == d1 && p1 == d0) {
                        alias = Some(graph.node(a).unwrap().inputs[0]);
                    }
                }
            }
            Op::Permute(axes) => {
                let a = inputs[0];
                let rank = graph.node(a).unwrap().shape.len();
                if axes.len() == rank && axes.iter().enumerate().all(|(i, &ax)| i == ax) {
                    alias = Some(a);
                } else if let Op::Permute(inner_axes) = &graph.node(a).unwrap().op {
                    let origin = graph.node(a).unwrap().inputs[0];
                    let composed: Vec<usize> = axes.iter().map(|&ax| inner_axes[ax]).collect();
                    if composed.iter().enumerate().all(|(i, &ax)| i == ax) {
                        alias = Some(origin);
                    } else {
                        let node = graph.node_mut(id).unwrap();
                        node.op = Op::Permute(composed);
                        node.inputs = vec![origin];
                        simplified += 1;
                    }
                }
            }
            Op::Flatten => {
                let a = inputs[0];
                let a_node = graph.node(a).unwrap();
                if a_node.shape.len() == 1 {
                    alias = Some(a);
                } else if matches!(a_node.op, Op::Flatten) {
                    let origin = a_node.inputs[0];
                    let node = graph.node_mut(id).unwrap();
                    node.inputs = vec![origin];
                    simplified += 1;
                }
            }
            Op::BroadcastTo(target) => {
                let a = inputs[0];
                if *target == graph.node(a).unwrap().shape {
                    alias = Some(a);
                }
            }
            Op::Concat { .. } if inputs.len() == 1 => {
                alias = Some(inputs[0]);
            }
            _ => {}
        }

        if let Some(t) = replaced_with_const {
            let node = graph.node_mut(id).unwrap();
            node.op = Op::Const(t);
            node.inputs.clear();
            simplified += 1;
        } else if let Some(target) = alias {
            redirect[id] = Some(target);
            simplified += 1;
        }
    }

    apply_redirects(graph, &redirect);
    simplified
}

/// Common subexpression elimination over pure (non-input, non-constant) ops.
pub fn cse(graph: &mut Graph) -> usize {
    let n = graph.nodes.len();
    let mut redirect: Vec<Option<NodeId>> = vec![None; n];
    let mut table: HashMap<(Op, Vec<NodeId>), NodeId> = HashMap::new();
    let mut eliminated = 0usize;

    for id in graph.live_ids() {
        let inputs: Vec<NodeId> = graph
            .node(id)
            .unwrap()
            .inputs
            .iter()
            .map(|&s| resolve(&redirect, s))
            .collect();
        let op = graph.node(id).unwrap().op.clone();
        if matches!(op, Op::Input { .. } | Op::Const(_)) {
            continue;
        }
        let key = (op, inputs.clone());
        if let Some(&canon) = table.get(&key) {
            redirect[id] = Some(canon);
            eliminated += 1;
            continue;
        }
        table.insert(key, id);
        graph.node_mut(id).unwrap().inputs = inputs;
    }

    apply_redirects(graph, &redirect);
    eliminated
}

// ---------------------------------------------------------------------------
// Elementwise fusion
// ---------------------------------------------------------------------------

fn expr_to_node_ids(e: &ElemExpr, inputs: &[NodeId]) -> ElemExpr {
    match e {
        ElemExpr::Input(i) => ElemExpr::Input(inputs[*i]),
        ElemExpr::Const(v) => ElemExpr::Const(*v),
        ElemExpr::Binary(op, a, b) => ElemExpr::Binary(
            *op,
            Box::new(expr_to_node_ids(a, inputs)),
            Box::new(expr_to_node_ids(b, inputs)),
        ),
        ElemExpr::Unary(op, a) => ElemExpr::Unary(*op, Box::new(expr_to_node_ids(a, inputs))),
        ElemExpr::Scalar(op, s, a) => {
            ElemExpr::Scalar(*op, *s, Box::new(expr_to_node_ids(a, inputs)))
        }
        ElemExpr::Clip(a, lo, hi) => {
            ElemExpr::Clip(Box::new(expr_to_node_ids(a, inputs)), *lo, *hi)
        }
    }
}

fn substitute(
    e: ElemExpr,
    exprs: &[Option<ElemExpr>],
    eligible: &[bool],
    absorbed: &mut [bool],
) -> ElemExpr {
    match e {
        ElemExpr::Input(id) => {
            if eligible[id] {
                absorbed[id] = true;
                exprs[id].clone().expect("eligible node has an expression")
            } else {
                ElemExpr::Input(id)
            }
        }
        ElemExpr::Const(v) => ElemExpr::Const(v),
        ElemExpr::Binary(op, a, b) => ElemExpr::Binary(
            op,
            Box::new(substitute(*a, exprs, eligible, absorbed)),
            Box::new(substitute(*b, exprs, eligible, absorbed)),
        ),
        ElemExpr::Unary(op, a) => {
            ElemExpr::Unary(op, Box::new(substitute(*a, exprs, eligible, absorbed)))
        }
        ElemExpr::Scalar(op, s, a) => {
            ElemExpr::Scalar(op, s, Box::new(substitute(*a, exprs, eligible, absorbed)))
        }
        ElemExpr::Clip(a, lo, hi) => {
            ElemExpr::Clip(Box::new(substitute(*a, exprs, eligible, absorbed)), lo, hi)
        }
    }
}

fn collect_leaf_ids(e: &ElemExpr, out: &mut Vec<NodeId>) {
    match e {
        ElemExpr::Input(id) => {
            if !out.contains(id) {
                out.push(*id);
            }
        }
        ElemExpr::Const(_) => {}
        ElemExpr::Binary(_, a, b) => {
            collect_leaf_ids(a, out);
            collect_leaf_ids(b, out);
        }
        ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clip(a, _, _) => {
            collect_leaf_ids(a, out)
        }
    }
}

fn remap_leaves(e: &ElemExpr, leaves: &[NodeId]) -> ElemExpr {
    match e {
        ElemExpr::Input(id) => {
            let pos = leaves
                .iter()
                .position(|x| x == id)
                .expect("leaf id must be present in leaf list");
            ElemExpr::Input(pos)
        }
        ElemExpr::Const(v) => ElemExpr::Const(*v),
        ElemExpr::Binary(op, a, b) => ElemExpr::Binary(
            *op,
            Box::new(remap_leaves(a, leaves)),
            Box::new(remap_leaves(b, leaves)),
        ),
        ElemExpr::Unary(op, a) => ElemExpr::Unary(*op, Box::new(remap_leaves(a, leaves))),
        ElemExpr::Scalar(op, s, a) => ElemExpr::Scalar(*op, *s, Box::new(remap_leaves(a, leaves))),
        ElemExpr::Clip(a, lo, hi) => ElemExpr::Clip(Box::new(remap_leaves(a, leaves)), *lo, *hi),
    }
}

/// Fuse `add(matmul(a, b), bias)` into [`Op::MatMulBias`] when the matmul
/// result has exactly one use (the add) and is not itself a graph output.
/// Only the `matmul + bias` operand order is rewritten so the kernel performs
/// the same `matmul_result + bias` addition as the original graph.  Meaning is
/// preserved bit-for-bit for every rank, dtype and broadcastable bias shape;
/// only per-column f32 biases take the fused GEMM-epilogue fast path.
/// Returns the number of add nodes rewritten.
pub fn fuse_matmul_bias(graph: &mut Graph) -> usize {
    let n = graph.nodes.len();
    if n == 0 {
        return 0;
    }
    let mut uses = vec![0usize; n];
    for id in graph.live_ids() {
        for &src in &graph.node(id).unwrap().inputs {
            if src < n {
                uses[src] += 1;
            }
        }
    }
    let mut is_output = vec![false; n];
    for &o in graph.outputs() {
        if o < n {
            is_output[o] = true;
        }
    }
    let mut fused = 0usize;
    for id in graph.live_ids() {
        let (op, lhs, rhs) = {
            let node = graph.node(id).unwrap();
            match (&node.op, node.inputs.as_slice()) {
                (Op::Binary(ElemBinary::Add), [l, r]) => (true, *l, *r),
                _ => (false, 0, 0),
            }
        };
        if !op || lhs == rhs || lhs >= n || rhs >= n {
            continue;
        }
        if uses[lhs] != 1 || is_output[lhs] {
            continue;
        }
        let (ma, mb) = {
            let mat = match graph.node(lhs) {
                Some(m) => m,
                None => continue,
            };
            match (&mat.op, mat.inputs.as_slice()) {
                (Op::MatMul, [a, b]) => (*a, *b),
                _ => continue,
            }
        };
        if ma >= id || mb >= id || rhs >= id {
            continue;
        }
        let node = graph.node_mut(id).unwrap();
        node.op = Op::MatMulBias;
        node.inputs = vec![ma, mb, rhs];
        fused += 1;
    }
    fused
}

/// Fuse chains of single-use floating-point elementwise operations into one
/// [`Op::FusedElem`] node.  Returns the number of nodes eliminated.
///
/// Fusion does not change numeric results relative to the unfused chain under
/// the shared evaluator contract: all-F32 expressions are evaluated
/// operation-by-operation in F32 with the unfused kernels (bit-identical),
/// while F64, mixed-dtype and `Const`-bearing expressions evaluate in F64 and
/// round once to the output dtype.
pub fn fuse_elementwise(graph: &mut Graph) -> usize {
    let n = graph.nodes.len();
    let mut uses = vec![0usize; n];
    for id in graph.live_ids() {
        for &src in &graph.node(id).unwrap().inputs {
            uses[src] += 1;
        }
    }
    let mut is_output = vec![false; n];
    for &o in graph.outputs() {
        is_output[o] = true;
    }

    let mut exprs: Vec<Option<ElemExpr>> = vec![None; n];
    let mut eligible = vec![false; n];
    let mut absorbed = vec![false; n];
    let mut rewrites: Vec<(NodeId, ElemExpr, Vec<NodeId>)> = Vec::new();

    for id in graph.live_ids() {
        let (op, inputs, dtype) = {
            let node = graph.node(id).unwrap();
            (node.op.clone(), node.inputs.clone(), node.dtype)
        };
        if !op.is_fusible_elementwise() || !dtype.is_float() {
            continue;
        }
        let own = match &op {
            Op::Binary(b) => ElemExpr::Binary(
                *b,
                Box::new(ElemExpr::Input(inputs[0])),
                Box::new(ElemExpr::Input(inputs[1])),
            ),
            Op::Unary(u) => ElemExpr::Unary(*u, Box::new(ElemExpr::Input(inputs[0]))),
            Op::Scalar(sop, s) => ElemExpr::Scalar(*sop, *s, Box::new(ElemExpr::Input(inputs[0]))),
            Op::Clip { min, max } => {
                ElemExpr::Clip(Box::new(ElemExpr::Input(inputs[0])), *min, *max)
            }
            Op::FusedElem(e) => expr_to_node_ids(e, &inputs),
            _ => continue,
        };
        let expr = substitute(own, &exprs, &eligible, &mut absorbed);
        exprs[id] = Some(expr.clone());
        eligible[id] = !is_output[id] && uses[id] == 1;

        if expr.op_count() >= 2 {
            let mut leaves: Vec<NodeId> = Vec::new();
            collect_leaf_ids(&expr, &mut leaves);
            let canonical = remap_leaves(&expr, &leaves);
            let unchanged = match &op {
                Op::FusedElem(existing) => *existing == canonical && inputs == leaves,
                _ => false,
            };
            if !unchanged {
                rewrites.push((id, canonical, leaves));
            }
        }
    }

    if rewrites.is_empty() {
        return 0;
    }
    for (id, expr, leaves) in rewrites {
        let node = graph.node_mut(id).unwrap();
        node.op = Op::FusedElem(expr);
        node.inputs = leaves;
    }
    let mut removed = 0usize;
    for id in 0..n {
        if absorbed[id] && graph.nodes[id].is_some() {
            graph.nodes[id] = None;
            removed += 1;
        }
    }
    removed
}

/// Remove every node that does not contribute to a graph output.
pub fn eliminate_dead(graph: &mut Graph) -> usize {
    let n = graph.nodes.len();
    let mut live = vec![false; n];
    let mut stack: Vec<NodeId> = graph.outputs.clone();
    while let Some(id) = stack.pop() {
        if id >= n || live[id] || graph.nodes[id].is_none() {
            continue;
        }
        live[id] = true;
        for &src in &graph.nodes[id].as_ref().unwrap().inputs {
            stack.push(src);
        }
    }
    let mut removed = 0usize;
    for (i, node) in graph.nodes.iter_mut().enumerate() {
        if node.is_some() && !live[i] {
            *node = None;
            removed += 1;
        }
    }
    graph.outputs.retain(|&o| o < n && live[o]);
    removed
}

/// Run all optimization passes to a fixed point (bounded by 8 rounds).
pub fn optimize(graph: &mut Graph) -> OptReport {
    let nodes_before = graph.len();
    let mut report = OptReport {
        nodes_before,
        ..OptReport::default()
    };
    if graph.outputs.is_empty() {
        report.nodes_after = graph.len();
        return report;
    }
    for _ in 0..8 {
        let folded = fold_constants(graph);
        let simplified = simplify(graph);
        let folded2 = if simplified > 0 {
            fold_constants(graph)
        } else {
            0
        };
        let cse_count = cse(graph);
        // Elementwise chains are fused first so `add(matmul, bias)` that is
        // part of a longer elementwise chain (e.g. `add + relu`) stays inside
        // one fused expression; remaining terminal bias adds are then folded
        // into the GEMM epilogue as `MatMulBias`.
        let fused = fuse_elementwise(graph);
        let matmul_bias_fused = fuse_matmul_bias(graph);
        let dead = eliminate_dead(graph);
        report.passes.folded += folded + folded2;
        report.passes.simplified += simplified;
        report.passes.cse += cse_count;
        report.passes.matmul_bias_fused += matmul_bias_fused;
        report.passes.fused += fused;
        report.passes.dead += dead;
        report.iterations += 1;
        if folded + folded2 + simplified + cse_count + matmul_bias_fused + fused + dead == 0 {
            break;
        }
    }
    report.nodes_after = graph.len();
    report.fused_groups = graph
        .nodes
        .iter()
        .flatten()
        .filter(|node| matches!(node.op, Op::FusedElem(_)))
        .count();
    report
}

/// Static specialization: bind graph inputs to concrete constant tensors and
/// re-optimize, which folds everything that depends only on the bound inputs.
pub fn specialize(graph: &Graph, feed: &[(&str, Tensor)]) -> Result<Graph> {
    let mut g = graph.clone();
    for (name, tensor) in feed {
        let id = g
            .live_ids()
            .into_iter()
            .find(|&id| matches!(&g.node(id).unwrap().op, Op::Input { name: n } if n == name))
            .ok_or_else(|| AigError::MissingInput(name.to_string()))?;
        {
            let node = g.node(id).unwrap();
            if node.shape != tensor.shape() || node.dtype != tensor.dtype() {
                return Err(AigError::InputMismatch(format!(
                    "specialization input '{}' expects shape {:?} dtype {}, got shape {:?} dtype {}",
                    name,
                    node.shape,
                    node.dtype,
                    tensor.shape(),
                    tensor.dtype()
                )));
            }
            if tensor.device() != Device::Cpu {
                return Err(AigError::DeviceUnavailable(format!(
                    "specialization input '{}' lives on {}; only CPU inputs are supported",
                    name,
                    tensor.device().name()
                )));
            }
        }
        let node = g.node_mut(id).unwrap();
        node.op = Op::Const(tensor.clone());
        node.inputs.clear();
    }
    optimize(&mut g);
    Ok(g)
}
