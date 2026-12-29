//! Tensor-aware optimisation pass for AOT-compiled `nyx_ai` programs.
//!
//! The AOT compiler boxes `nyx_ai` values as dynamic runtime values (`Ty::Any`)
//! so tensor programs keep working without changing the language's ordinary
//! semantics.  This pass recovers enough static information about those boxed
//! values to:
//!
//! * specialise the device queries (`cuda_available()` / `gpu_available()` are
//!   always false in the AOT runtime) and fold constant device branches;
//! * fold `.cpu()` / `.to_device("cpu")` / `.to("cpu")` to the receiver;
//! * reject statically-known CUDA device requests at compile time (nothing is
//!   silently moved to the CPU);
//! * fold tensor introspection (`.ndim`/`.numel`/`.dtype`/`.device` and the
//!   `ndim()`/`dim()`/`numel()`/`size(dim)` methods) for tensors with a known
//!   static shape;
//! * validate shapes, dimensions, dtypes and matmul/dot/normalisation
//!   invariants that are statically known;
//! * fuse chains of elementwise f32 operations into a single `AiFused`
//!   instruction, which the C runtime executes in one pass with no
//!   intermediate tensor allocations.
//!
//! Fusion is deliberately conservative.  It only combines operations whose
//! floating-point semantics are bit-for-bit identical to the eager runtime:
//! scalar `maximum`/`minimum` and reflected scalar `div`/`pow` stay eager
//! because their eager implementations accumulate in double precision.

use std::collections::HashMap;

use nyx_tensor::DType;

use super::ir::*;

const MAX_DIMS: usize = 16;
const MAX_FUSED_INPUTS: usize = 64;
const MAX_FUSED_STACK: usize = 64;

/// Aggregate counters for one run of the tensor-aware pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorOptReport {
    pub gpu_queries_folded: usize,
    pub branches_folded: usize,
    pub copies_folded: usize,
    pub introspections_folded: usize,
    pub fused_regions: usize,
    pub fused_nodes: usize,
}

/// Run all tensor-aware transformations on a module until a fixed point.
pub fn optimize_module(module: &mut IrModule) -> Result<TensorOptReport, String> {
    let mut total = TensorOptReport::default();
    for _round in 0..32 {
        let mut changed = false;
        let mut round_report = TensorOptReport::default();
        for f in &mut module.funcs {
            let mut r = TensorOptReport::default();
            let fname = f.name.clone();
            if optimize_func(f, &mut r).map_err(|e| format!("in function '{}': {}", fname, e))? {
                changed = true;
            }
            total.gpu_queries_folded += r.gpu_queries_folded;
            total.branches_folded += r.branches_folded;
            total.copies_folded += r.copies_folded;
            total.introspections_folded += r.introspections_folded;
            total.fused_regions += r.fused_regions;
            total.fused_nodes += r.fused_nodes;
            round_report.gpu_queries_folded += r.gpu_queries_folded;
            round_report.branches_folded += r.branches_folded;
            round_report.copies_folded += r.copies_folded;
            round_report.introspections_folded += r.introspections_folded;
            round_report.fused_regions += r.fused_regions;
            round_report.fused_nodes += r.fused_nodes;
        }
        let _ = round_report;
        if !changed {
            break;
        }
        super::opt::fold_pass(module);
    }
    Ok(total)
}

fn optimize_func(f: &mut Func, report: &mut TensorOptReport) -> Result<bool, String> {
    for _round in 0..64 {
        let uses = compute_uses(f);
        let analysis = analyze_func(f, &uses);
        if pass_a_device(f, &analysis, report)? {
            return Ok(true);
        }
        if pass_b_introspection(f, &analysis, report) {
            return Ok(true);
        }
        validate_func(f, &analysis, &uses)?;
        if pass_d_fusion(f, &analysis, &uses, report) {
            return Ok(true);
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------------
// Abstract value domain
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum AVal {
    Bot,
    NotTensor,
    Tensor {
        shape: Option<Vec<i64>>,
        dtype: Option<DType>,
    },
    Top,
}

impl AVal {
    fn tensor(shape: Option<Vec<i64>>, dtype: Option<DType>) -> AVal {
        AVal::Tensor { shape, dtype }
    }

    fn is_tensor(&self) -> bool {
        matches!(self, AVal::Tensor { .. })
    }

    fn join(&self, other: &AVal) -> AVal {
        use AVal::*;
        match (self, other) {
            (Bot, x) | (x, Bot) => x.clone(),
            (Top, _) | (_, Top) => Top,
            (NotTensor, NotTensor) => NotTensor,
            (NotTensor, Tensor { .. }) | (Tensor { .. }, NotTensor) => Top,
            (
                Tensor {
                    shape: s1,
                    dtype: d1,
                },
                Tensor {
                    shape: s2,
                    dtype: d2,
                },
            ) => {
                let shape = match (s1, s2) {
                    (Some(a), Some(b)) if a == b => Some(a.clone()),
                    _ => None,
                };
                let dtype = match (d1, d2) {
                    (Some(a), Some(b)) if a == b => Some(*a),
                    _ => None,
                };
                Tensor { shape, dtype }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct UseSite {
    block: usize,
    user: Option<ValueId>,
}

#[derive(Clone, Debug, Default)]
struct UseInfo {
    counts: HashMap<ValueId, usize>,
    sole: HashMap<ValueId, UseSite>,
}

impl UseInfo {
    fn count(&self, v: ValueId) -> usize {
        self.counts.get(&v).copied().unwrap_or(0)
    }
    fn add(&mut self, v: ValueId, site: UseSite) {
        let c = self.counts.entry(v).or_insert(0);
        *c += 1;
        if *c == 1 {
            self.sole.insert(v, site);
        } else {
            self.sole.remove(&v);
        }
    }
}

fn collect_operands(kind: &InstKind, out: &mut Vec<ValueId>) {
    let mut k = kind.clone();
    let mut add = |x: ValueId| {
        out.push(x);
        x
    };
    super::opt::remap_uses(&mut k, &mut add);
}

fn compute_uses(f: &Func) -> UseInfo {
    let mut uses = UseInfo::default();
    for (bi, blk) in f.blocks.iter().enumerate() {
        for v in &blk.insts {
            if let Some(kind) = f.insts.get(v) {
                let mut ops = Vec::new();
                collect_operands(kind, &mut ops);
                for op in ops {
                    uses.add(
                        op,
                        UseSite {
                            block: bi,
                            user: Some(*v),
                        },
                    );
                }
            }
        }
        match &blk.term {
            Term::Branch { cond, .. } => uses.add(
                *cond,
                UseSite {
                    block: bi,
                    user: None,
                },
            ),
            Term::Return(Some(rv)) => uses.add(
                *rv,
                UseSite {
                    block: bi,
                    user: None,
                },
            ),
            _ => {}
        }
    }
    uses
}

// ---------------------------------------------------------------------------
// Constant and shape helpers
// ---------------------------------------------------------------------------

fn resolve_copy(f: &Func, mut v: ValueId) -> ValueId {
    for _ in 0..64 {
        match f.insts.get(&v) {
            Some(InstKind::Copy(src)) => v = *src,
            _ => return v,
        }
    }
    v
}

fn const_i64(f: &Func, v: ValueId) -> Option<i64> {
    match f.insts.get(&resolve_copy(f, v))? {
        InstKind::ConstInt(i) => Some(*i),
        InstKind::ConstBool(b) => Some(if *b { 1 } else { 0 }),
        InstKind::ConstFloat(x) => {
            if x.is_finite()
                && x.fract() == 0.0
                && *x >= (i64::MIN as f64)
                && *x <= (i64::MAX as f64)
            {
                Some(*x as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn const_number(f: &Func, v: ValueId) -> Option<f64> {
    match f.insts.get(&resolve_copy(f, v))? {
        InstKind::ConstFloat(x) => Some(*x),
        InstKind::ConstInt(i) => Some(*i as f64),
        InstKind::ConstBool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn const_bool(f: &Func, v: ValueId) -> Option<bool> {
    match f.insts.get(&resolve_copy(f, v))? {
        InstKind::ConstBool(b) => Some(*b),
        InstKind::Truthy { val } => const_bool(f, *val),
        _ => None,
    }
}

fn const_str(f: &Func, v: ValueId) -> Option<String> {
    match f.insts.get(&resolve_copy(f, v))? {
        InstKind::ConstStr(s) => Some(s.clone()),
        _ => None,
    }
}

fn const_none(f: &Func, v: ValueId) -> bool {
    matches!(f.insts.get(&resolve_copy(f, v)), Some(InstKind::ConstNone))
}

fn const_vtype_name(f: &Func, v: ValueId) -> Option<&'static str> {
    match f.insts.get(&resolve_copy(f, v))? {
        InstKind::ConstNone => Some("NoneType"),
        InstKind::ConstBool(_) => Some("bool"),
        InstKind::ConstInt(_) => Some("int"),
        InstKind::ConstFloat(_) => Some("float"),
        InstKind::ConstStr(_) => Some("str"),
        InstKind::MakeList { .. } => Some("list"),
        _ => None,
    }
}

fn shape_str(shape: &[i64]) -> String {
    let mut s = String::from("[");
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&d.to_string());
    }
    s.push(']');
    s
}

fn shape_numel(shape: &[i64]) -> Option<i64> {
    let mut n: i64 = 1;
    for &d in shape {
        if d < 0 {
            return None;
        }
        n = n.checked_mul(d)?;
    }
    Some(n)
}

fn broadcast_shape2(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    let n = a.len().max(b.len());
    let mut out = vec![0i64; n];
    for d in 0..n {
        let da = if d < n - a.len() {
            1
        } else {
            a[d - (n - a.len())]
        };
        let db = if d < n - b.len() {
            1
        } else {
            b[d - (n - b.len())]
        };
        out[d] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return None;
        };
    }
    Some(out)
}

fn can_broadcast_to(src: &[i64], target: &[i64]) -> bool {
    match broadcast_shape2(src, target) {
        Some(out) => out == target,
        None => false,
    }
}

fn is_float_dt(dt: DType) -> bool {
    matches!(dt, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
}

fn float_out(dt: DType) -> DType {
    if is_float_dt(dt) {
        dt
    } else {
        DType::F32
    }
}

/// Numeric dtype code used by the C runtime's promotion rules.
fn dtype_code(dt: DType) -> u8 {
    match dt {
        DType::Bool => 0,
        DType::U8 => 1,
        DType::I8 => 2,
        DType::I16 => 3,
        DType::U32 => 4,
        DType::I32 => 5,
        DType::I64 => 6,
        DType::BF16 => 7,
        DType::F16 => 8,
        DType::F32 => 9,
        DType::F64 => 10,
    }
}

/// Mirrors `nxt_promote_dtype` from the C runtime exactly.
fn promote_dtype(a: DType, b: DType) -> DType {
    if a == b {
        return a;
    }
    let af = is_float_dt(a);
    let bf = is_float_dt(b);
    if matches!(a, DType::F16 | DType::BF16) && !bf {
        return DType::F32;
    }
    if matches!(b, DType::F16 | DType::BF16) && !af {
        return DType::F32;
    }
    if af && bf {
        if a == DType::F64 || b == DType::F64 {
            return DType::F64;
        }
        if a == DType::F32 || b == DType::F32 {
            return DType::F32;
        }
        if a == DType::F16 || b == DType::F16 {
            return DType::F16;
        }
        return DType::BF16;
    }
    if !af && !bf {
        if a == DType::Bool {
            return b;
        }
        if b == DType::Bool {
            return a;
        }
        return if dtype_code(a) > dtype_code(b) { a } else { b };
    }
    if af {
        a
    } else {
        b
    }
}

fn binary_dtype(op: FusedOp, da: DType, db: DType) -> DType {
    match op {
        FusedOp::Div if !is_float_dt(da) && !is_float_dt(db) => DType::F64,
        FusedOp::Pow if is_float_dt(da) || is_float_dt(db) => promote_dtype(da, db),
        FusedOp::Pow => DType::F64,
        _ => promote_dtype(da, db),
    }
}

fn make_list(f: &Func, v: ValueId) -> Option<(ValueId, Vec<ValueId>)> {
    let mut cur = v;
    for _ in 0..64 {
        match f.insts.get(&cur)? {
            InstKind::Copy(src) => cur = *src,
            InstKind::MakeList { elems } => return Some((cur, elems.clone())),
            _ => return None,
        }
    }
    None
}

fn static_dims_from_list(f: &Func, uses: &UseInfo, v: ValueId) -> Option<Vec<i64>> {
    let (id, elems) = make_list(f, v)?;
    if uses.count(id) != 1 {
        return None;
    }
    if elems.len() > MAX_DIMS {
        return None;
    }
    let mut dims = Vec::with_capacity(elems.len());
    for e in elems {
        let d = const_i64(f, e)?;
        if d < 0 {
            return None;
        }
        dims.push(d);
    }
    Some(dims)
}

/// A shape argument that is either a list/tuple literal or a single dimension.
fn static_shape_value(f: &Func, uses: &UseInfo, v: ValueId) -> Option<Vec<i64>> {
    if make_list(f, v).is_some() {
        return static_dims_from_list(f, uses, v);
    }
    let d = const_i64(f, v)?;
    if d < 0 {
        return None;
    }
    Some(vec![d])
}

fn shape_arg_from_fn(
    f: &Func,
    uses: &UseInfo,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> Option<Vec<i64>> {
    if !args.is_empty() {
        if args.len() == 1 && make_list(f, args[0]).is_some() {
            return static_dims_from_list(f, uses, args[0]);
        }
        if args.len() > MAX_DIMS {
            return None;
        }
        let mut dims = Vec::with_capacity(args.len());
        for &a in args {
            let d = const_i64(f, a)?;
            if d < 0 {
                return None;
            }
            dims.push(d);
        }
        return Some(dims);
    }
    let sv = kw(kwargs, "shape")?;
    static_shape_value(f, uses, sv)
}

fn kw<'a>(kwargs: &'a [(String, ValueId)], name: &str) -> Option<ValueId> {
    kwargs.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
}

fn fopt(args: &[ValueId], kwargs: &[(String, ValueId)], pos: usize, name: &str) -> Option<ValueId> {
    if pos < args.len() {
        Some(args[pos])
    } else {
        kw(kwargs, name)
    }
}

fn arg0(args: &[ValueId], kwargs: &[(String, ValueId)]) -> Option<ValueId> {
    if !args.is_empty() {
        Some(args[0])
    } else {
        kw(kwargs, "x")
            .or_else(|| kw(kwargs, "input"))
            .or_else(|| kw(kwargs, "a"))
            .or_else(|| kw(kwargs, "data"))
    }
}

fn mopt(
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
    pos1: usize,
    name: &str,
) -> Option<ValueId> {
    if pos1 >= 1 && pos1 - 1 < args.len() {
        Some(args[pos1 - 1])
    } else {
        kw(kwargs, name)
    }
}

/// Mirrors `nxt_as_dtype`: only constant strings can be validated statically.
fn static_dtype(f: &Func, v: ValueId) -> Result<Option<DType>, String> {
    if const_none(f, v) {
        return Ok(None);
    }
    if let Some(s) = const_str(f, v) {
        return match DType::from_name(&s) {
            Some(dt) => Ok(Some(dt)),
            None => Err(format!("unknown dtype '{}'", s)),
        };
    }
    Ok(None)
}

fn dtype_or_none(f: &Func, v: Option<ValueId>) -> Option<DType> {
    let v = v?;
    if const_none(f, v) {
        return None;
    }
    let s = const_str(f, v)?;
    DType::from_name(&s)
}

/// Result shape of `nxt_matmul`, with the runtime's error messages.
fn matmul_shape(a: &[i64], b: &[i64]) -> Result<Vec<i64>, String> {
    if a.is_empty() || b.is_empty() {
        return Err("matmul requires at least 1-D operands; use '*' for scalars".to_string());
    }
    let a1d = a.len() == 1;
    let b1d = b.len() == 1;
    let a2: Vec<i64> = if a1d { vec![1, a[0]] } else { a.to_vec() };
    let b2: Vec<i64> = if b1d { vec![b[0], 1] } else { b.to_vec() };
    let and = a2.len();
    let bnd = b2.len();
    let m = a2[and - 2];
    let k = a2[and - 1];
    let kb = b2[bnd - 2];
    let n = b2[bnd - 1];
    if k != kb {
        return Err(format!(
            "matmul dimension mismatch: {} and {} (inner dimensions {} and {})",
            shape_str(a),
            shape_str(b),
            k,
            kb
        ));
    }
    let abd = and - 2;
    let bbd = bnd - 2;
    let batch = match broadcast_shape2(&a2[..abd], &b2[..bbd]) {
        Some(b) => b,
        None => {
            return Err(format!(
                "shape error: operands could not be broadcast together with shapes {} and {}",
                shape_str(&a2[..abd]),
                shape_str(&b2[..bbd])
            ))
        }
    };
    let mut out = batch;
    if !a1d {
        out.push(m);
    }
    if !b1d {
        out.push(n);
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DimsSpec {
    /// Fully known dimensions (may contain -1 for inference).
    Static(Vec<i64>),
    /// The argument has more than `MAX_DIMS` dimensions (the count matches
    /// the rank reported by the runtime error).
    RankTooLarge(usize),
    /// Not statically known.
    Dynamic,
}

fn parse_dims_container(f: &Func, uses: &UseInfo, v: ValueId) -> DimsSpec {
    if let Some((id, elems)) = make_list(f, v) {
        if uses.count(id) != 1 {
            return DimsSpec::Dynamic;
        }
        if elems.len() > MAX_DIMS {
            return DimsSpec::RankTooLarge(elems.len());
        }
        let mut out = Vec::with_capacity(elems.len());
        for e in elems {
            match const_i64(f, e) {
                Some(d) => out.push(d),
                None => return DimsSpec::Dynamic,
            }
        }
        DimsSpec::Static(out)
    } else {
        match const_i64(f, v) {
            Some(d) => DimsSpec::Static(vec![d]),
            None => DimsSpec::Dynamic,
        }
    }
}

/// Mirrors `nxt_parse_reshape_dims` for method-call positional arguments
/// (`method_args` excludes the receiver).
fn reshape_dims_spec(
    f: &Func,
    uses: &UseInfo,
    method_args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> DimsSpec {
    if !method_args.is_empty() {
        let mut dims = match parse_dims_container(f, uses, method_args[0]) {
            DimsSpec::Static(d) => d,
            DimsSpec::RankTooLarge(n) => return DimsSpec::RankTooLarge(n + method_args.len() - 1),
            DimsSpec::Dynamic => return DimsSpec::Dynamic,
        };
        for &a in &method_args[1..] {
            match const_i64(f, a) {
                Some(d) => dims.push(d),
                None => return DimsSpec::Dynamic,
            }
        }
        if dims.len() > MAX_DIMS {
            return DimsSpec::RankTooLarge(dims.len());
        }
        return DimsSpec::Static(dims);
    }
    if let Some(sv) = kw(kwargs, "shape") {
        return parse_dims_container(f, uses, sv);
    }
    DimsSpec::Static(vec![])
}

/// Mirrors `nxt_resolve_shape`: resolves `-1` and checks element counts.
fn resolve_shape_static(dims: &[i64], numel: i64) -> Result<Vec<i64>, String> {
    let mut infer: Option<usize> = None;
    let mut known: u64 = 1;
    for (i, &d) in dims.iter().enumerate() {
        if d == -1 {
            if infer.is_some() {
                return Err("only one dimension can be -1".to_string());
            }
            infer = Some(i);
        } else if d < 0 {
            return Err(format!("invalid dimension {}", d));
        } else {
            let du = d as u64;
            if du != 0 && known > u64::MAX / du {
                return Err("shape overflow".to_string());
            }
            known = known.wrapping_mul(du);
        }
    }
    let mut out: Vec<i64> = dims.iter().map(|&d| if d < 0 { 0 } else { d }).collect();
    if let Some(ix) = infer {
        if known == 0 || (numel as u64) % known != 0 {
            return Err(format!(
                "shape error: cannot infer -1 in shape {} for {} elements",
                shape_str(dims),
                numel
            ));
        }
        out[ix] = (numel as u64 / known) as i64;
    } else if known != numel as u64 {
        return Err(format!(
            "shape error: cannot reshape {} elements into shape {}",
            numel,
            shape_str(dims)
        ));
    }
    Ok(out)
}

fn parse_dim_value(f: &Func, v: Option<ValueId>) -> Option<Option<i64>> {
    let v = v?;
    if const_none(f, v) {
        return Some(None);
    }
    Some(Some(const_i64(f, v)?))
}

// ---------------------------------------------------------------------------
// Dataflow analysis
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct FuncAnalysis {
    vals: Vec<AVal>,
    reachable: Vec<bool>,
}

fn succs_taken(f: &Func, b: BlockId) -> Vec<BlockId> {
    match &f.blocks[b].term {
        Term::Goto(t) => vec![*t],
        Term::Branch {
            cond,
            then_b,
            else_b,
        } => match const_bool(f, *cond) {
            Some(true) => vec![*then_b],
            Some(false) => vec![*else_b],
            None => vec![*then_b, *else_b],
        },
        _ => Vec::new(),
    }
}

fn edge_taken(f: &Func, pred: BlockId, target: BlockId) -> bool {
    match &f.blocks[pred].term {
        Term::Goto(t) => *t == target,
        Term::Branch {
            cond,
            then_b,
            else_b,
        } => match const_bool(f, *cond) {
            Some(true) => *then_b == target,
            Some(false) => *else_b == target,
            None => *then_b == target || *else_b == target,
        },
        _ => false,
    }
}

fn analyze_func(f: &Func, uses: &UseInfo) -> FuncAnalysis {
    let nb = f.blocks.len();
    let nv = f.values.len();
    let mut reachable = vec![false; nb];
    if nb > 0 {
        let mut stack = vec![f.entry];
        while let Some(b) = stack.pop() {
            if b >= nb || reachable[b] {
                continue;
            }
            reachable[b] = true;
            for s in succs_taken(f, b) {
                if s < nb {
                    stack.push(s);
                }
            }
        }
    }
    let mut vals = vec![AVal::Bot; nv];
    for v in 0..nv {
        if !matches!(f.values[v].ty, Ty::Any) {
            vals[v] = AVal::NotTensor;
        }
    }
    for &p in &f.param_values {
        if p < nv && matches!(f.values[p].ty, Ty::Any) {
            vals[p] = AVal::Top;
        }
    }
    let mut converged = false;
    for _iter in 0..512 {
        let mut changed = false;
        for (bi, blk) in f.blocks.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            for &v in &blk.insts {
                let kind = match f.insts.get(&v) {
                    Some(k) => k,
                    None => continue,
                };
                let new_val = match kind {
                    InstKind::Phi(ops) => {
                        let mut acc = AVal::Bot;
                        for (pred, val) in ops {
                            if *pred < nb && reachable[*pred] && edge_taken(f, *pred, bi) {
                                if let Some(x) = vals.get(*val) {
                                    acc = acc.join(x);
                                }
                            }
                        }
                        acc
                    }
                    _ => transfer(f, uses, &vals, v, kind),
                };
                let joined = vals[v].join(&new_val);
                if joined != vals[v] {
                    vals[v] = joined;
                    changed = true;
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        for v in 0..nv {
            if matches!(f.values[v].ty, Ty::Any) {
                vals[v] = AVal::Top;
            }
        }
    }
    FuncAnalysis { vals, reachable }
}

fn scalar_like(f: &Func, v: ValueId) -> bool {
    matches!(f.values[v].ty, Ty::Int | Ty::Bool | Ty::Float) || const_number(f, v).is_some()
}

fn binary_fact(f: &Func, vals: &[AVal], a: ValueId, b: ValueId, op: FusedOp) -> AVal {
    let av = match vals.get(a) {
        Some(x) => x,
        None => return AVal::Top,
    };
    let bv = match vals.get(b) {
        Some(x) => x,
        None => return AVal::Top,
    };
    match (av, bv) {
        (AVal::Bot, _) | (_, AVal::Bot) => AVal::Bot,
        (AVal::Top, _) | (_, AVal::Top) => AVal::Top,
        (AVal::NotTensor, AVal::NotTensor) => AVal::NotTensor,
        (
            AVal::Tensor {
                shape: sa,
                dtype: da,
            },
            AVal::Tensor {
                shape: sb,
                dtype: db,
            },
        ) => {
            let shape = match (sa, sb) {
                (Some(x), Some(y)) => broadcast_shape2(x, y),
                _ => None,
            };
            let dtype = match (da, db) {
                (Some(x), Some(y)) => Some(binary_dtype(op, *x, *y)),
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        (AVal::Tensor { shape, dtype }, AVal::NotTensor) if scalar_like(f, b) => {
            let out_dt = dtype.map(|dt| {
                if is_float_dt(dt) {
                    dt
                } else if op == FusedOp::Div {
                    DType::F64
                } else {
                    dt
                }
            });
            AVal::Tensor {
                shape: shape.clone(),
                dtype: out_dt,
            }
        }
        (AVal::NotTensor, AVal::Tensor { shape, dtype }) if scalar_like(f, a) => {
            let out_dt = dtype.map(|dt| {
                if op == FusedOp::Div || op == FusedOp::Pow {
                    if is_float_dt(dt) {
                        dt
                    } else {
                        DType::F64
                    }
                } else {
                    dt
                }
            });
            AVal::Tensor {
                shape: shape.clone(),
                dtype: out_dt,
            }
        }
        _ => AVal::Top,
    }
}

fn unary_fact(vals: &[AVal], x: ValueId, out_dtype: fn(DType) -> DType) -> AVal {
    match vals.get(x) {
        Some(v) => apply_unary_val(v, out_dtype),
        None => AVal::Top,
    }
}

fn apply_unary_val(v: &AVal, out_dtype: fn(DType) -> DType) -> AVal {
    match v {
        AVal::Bot => AVal::Bot,
        AVal::Top | AVal::NotTensor => AVal::Top,
        AVal::Tensor { shape, dtype } => AVal::Tensor {
            shape: shape.clone(),
            dtype: dtype.map(out_dtype),
        },
    }
}

fn same_dtype(dt: DType) -> DType {
    dt
}

fn sqrt_dtype(dt: DType) -> DType {
    if is_float_dt(dt) {
        dt
    } else {
        DType::F64
    }
}

fn promote_fact(vals: &[AVal], x: ValueId, shape_fn: fn(DType) -> DType) -> AVal {
    unary_fact(vals, x, shape_fn)
}

fn transfer(f: &Func, uses: &UseInfo, vals: &[AVal], v: ValueId, kind: &InstKind) -> AVal {
    if let InstKind::Copy(src) = kind {
        return vals.get(*src).cloned().unwrap_or(AVal::NotTensor);
    }
    if !matches!(f.values[v].ty, Ty::Any) {
        return AVal::NotTensor;
    }
    match kind {
        InstKind::AiCall { name, args, kwargs } => ai_call_aval(f, uses, vals, name, args, kwargs),
        InstKind::AiMethod {
            obj,
            name,
            args,
            kwargs,
        } => method_aval(f, uses, vals, *obj, name, args, kwargs, v),
        InstKind::MethodCall { obj, method, args } => {
            method_aval(f, uses, vals, *obj, method, args, &[], v)
        }
        InstKind::AiFused { out_shape, .. } => AVal::Tensor {
            shape: Some(out_shape.clone()),
            dtype: Some(DType::F32),
        },
        InstKind::GetAttr { obj, name } => match vals.get(*obj) {
            Some(AVal::Tensor { shape, dtype }) => match name.as_str() {
                "T" => {
                    let new_shape = match shape {
                        Some(s) if s.len() == 2 => Some(vec![s[1], s[0]]),
                        _ => None,
                    };
                    AVal::Tensor {
                        shape: new_shape,
                        dtype: *dtype,
                    }
                }
                "shape" | "strides" | "dtype" | "device" | "ndim" | "numel" | "size_total"
                | "is_contiguous" | "requires_grad" | "grad" | "is_leaf" => AVal::NotTensor,
                _ => AVal::Top,
            },
            Some(AVal::Top) | Some(AVal::Bot) => AVal::Top,
            Some(AVal::NotTensor) => AVal::NotTensor,
            None => AVal::Top,
        },
        InstKind::GetItem { obj, key } => match vals.get(*obj) {
            Some(AVal::Tensor { shape, dtype }) => {
                let new_shape = match (shape, const_i64(f, *key)) {
                    (Some(s), Some(_ix)) if !s.is_empty() => Some(s[1..].to_vec()),
                    _ => None,
                };
                AVal::Tensor {
                    shape: new_shape,
                    dtype: *dtype,
                }
            }
            Some(AVal::Top) | Some(AVal::Bot) => AVal::Top,
            _ => AVal::Top,
        },
        InstKind::Bin { op, a, b } => {
            let fop = match op {
                BinOp::Add => FusedOp::Add,
                BinOp::Sub => FusedOp::Sub,
                BinOp::Mul => FusedOp::Mul,
                BinOp::Div => FusedOp::Div,
                BinOp::Pow => FusedOp::Pow,
                _ => return AVal::Top,
            };
            binary_fact(f, vals, *a, *b, fop)
        }
        InstKind::Un { op, a } => match op {
            UnOp::Neg => unary_fact(vals, *a, same_dtype),
            UnOp::Pos => vals.get(*a).cloned().unwrap_or(AVal::Bot),
            UnOp::Not | UnOp::Invert => AVal::NotTensor,
        },
        InstKind::Builtin {
            kind: Builtin::Abs,
            args,
        } => {
            if args.len() == 1 {
                match vals.get(args[0]) {
                    Some(AVal::Tensor { .. }) => unary_fact(vals, args[0], same_dtype),
                    Some(AVal::Top) | Some(AVal::Bot) => AVal::Top,
                    _ => AVal::NotTensor,
                }
            } else {
                AVal::Top
            }
        }
        InstKind::MakeList { .. }
        | InstKind::MakeDict { .. }
        | InstKind::MakeSet { .. }
        | InstKind::MakeObject { .. }
        | InstKind::ConstInt(_)
        | InstKind::ConstBigInt(_)
        | InstKind::ConstFloat(_)
        | InstKind::ConstBool(_)
        | InstKind::ConstStr(_)
        | InstKind::ConstNone => AVal::NotTensor,
        _ => AVal::Top,
    }
}

fn softmax_dtype(dt: DType) -> DType {
    float_out(dt)
}

fn cast_out_fact(vals: &[AVal], x: ValueId, dtype: Option<DType>) -> AVal {
    match vals.get(x) {
        Some(AVal::Tensor { shape, .. }) => AVal::Tensor {
            shape: shape.clone(),
            dtype,
        },
        Some(AVal::Top) | Some(AVal::Bot) => AVal::Top,
        _ => AVal::NotTensor,
    }
}

fn same_shape_fact(vals: &[AVal], x: ValueId, out_dtype: fn(DType) -> DType) -> AVal {
    match vals.get(x) {
        Some(AVal::Tensor { shape, dtype }) => AVal::Tensor {
            shape: shape.clone(),
            dtype: dtype.map(out_dtype),
        },
        Some(AVal::Top) | Some(AVal::Bot) => AVal::Top,
        _ => AVal::Top,
    }
}

fn identity_dtype(dt: DType) -> DType {
    dt
}

fn i64_dtype(_dt: DType) -> DType {
    DType::I64
}

fn bool_dtype(_dt: DType) -> DType {
    DType::Bool
}

fn reduction_out_dtype(name: &str, dtype: Option<DType>) -> Option<DType> {
    if name == "argmax" || name == "argmin" {
        Some(DType::I64)
    } else if name == "norm" {
        dtype.map(|dt| if is_float_dt(dt) { dt } else { DType::I64 })
    } else {
        match (name, dtype) {
            ("sum", Some(dt)) if !is_float_dt(dt) => Some(DType::I64),
            ("mean", Some(dt)) if is_float_dt(dt) => Some(dt),
            ("mean", Some(_)) => Some(DType::F64),
            (_, Some(dt)) => Some(dt),
            (_, None) => None,
        }
    }
}

/// `dim`: `None` = dynamic axis, `Some(None)` = reduce all elements,
/// `Some(Some(d))` = reduce along axis `d` (unnormalised).
fn reduce_aval(x: &AVal, name: &str, dim: Option<Option<i64>>, keepdim: Option<bool>) -> AVal {
    let (shape, dtype) = match x {
        AVal::Tensor { shape, dtype } => (shape, dtype),
        AVal::Bot => return AVal::Bot,
        _ => return AVal::Top,
    };
    let out_dt = reduction_out_dtype(name, *dtype);
    let d = match dim {
        None => {
            return AVal::Tensor {
                shape: None,
                dtype: out_dt,
            }
        }
        Some(None) => {
            return AVal::Tensor {
                shape: Some(vec![]),
                dtype: out_dt,
            }
        }
        Some(Some(d)) => d,
    };
    let is_arg = name == "argmax" || name == "argmin";
    let shape_out = match shape {
        Some(s) => {
            let nd = s.len() as i64;
            let mut n = d;
            if n < 0 {
                n += nd;
            }
            if n < 0 || n >= nd {
                None
            } else if is_arg {
                let mut out = Vec::new();
                for (i, &sd) in s.iter().enumerate() {
                    if i != n as usize {
                        out.push(sd);
                    }
                }
                Some(out)
            } else if keepdim == Some(true) {
                let mut out = s.clone();
                out[n as usize] = 1;
                Some(out)
            } else if keepdim == Some(false) {
                let mut out = Vec::new();
                for (i, &sd) in s.iter().enumerate() {
                    if i != n as usize {
                        out.push(sd);
                    }
                }
                Some(out)
            } else {
                None
            }
        }
        None => None,
    };
    AVal::Tensor {
        shape: shape_out,
        dtype: out_dt,
    }
}

fn reduction_fact(
    f: &Func,
    vals: &[AVal],
    x: ValueId,
    name: &str,
    dim_v: Option<ValueId>,
    keepdim: Option<bool>,
) -> AVal {
    let xv = match vals.get(x) {
        Some(v) => v,
        None => return AVal::Top,
    };
    let dim = match dim_v {
        None => Some(None),
        Some(v) => {
            if const_none(f, v) {
                Some(None)
            } else if let Some(d) = const_i64(f, v) {
                Some(Some(d))
            } else {
                None
            }
        }
    };
    reduce_aval(xv, name, dim, keepdim)
}

fn bool_fact(f: &Func, v: ValueId) -> Option<bool> {
    const_bool(f, v)
}

/// `nxt_parse_dim(c, pos, has_default, deflt)` in fn-space where `args[0]`
/// is the receiver (`args[pos]` is the positional for method position `pos`).
fn parse_dim_fn(
    f: &Func,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
    pos: usize,
    default: Option<i64>,
) -> Option<Option<i64>> {
    if let Some(v) = fopt(args, kwargs, pos, "dim") {
        if !const_none(f, v) {
            return Some(Some(const_i64(f, v)?));
        }
    }
    if let Some(v) = kw(kwargs, "axis") {
        if !const_none(f, v) {
            return Some(Some(const_i64(f, v)?));
        }
    }
    Some(default)
}

/// `nxt_parse_keepdim(c, 2)` in fn-space where `args[0]` is the receiver:
/// kwargs `keepdim`/`keepdims`, then the second positional method argument
/// (`args[2]`).  `None` means the flag is dynamic.
fn parse_keepdim(f: &Func, args: &[ValueId], kwargs: &[(String, ValueId)]) -> Option<bool> {
    if let Some(v) = kw(kwargs, "keepdim") {
        return bool_fact(f, v);
    }
    if let Some(v) = kw(kwargs, "keepdims") {
        return bool_fact(f, v);
    }
    if args.len() >= 3 {
        let v = args[2];
        if const_none(f, v) {
            return Some(false);
        }
        return bool_fact(f, v);
    }
    Some(false)
}

// ---------------------------------------------------------------------------
// Literal tensors and constant-argument checks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LitClass {
    Int,
    Float,
}

impl LitClass {
    fn join(self, other: LitClass) -> LitClass {
        match (self, other) {
            (LitClass::Int, LitClass::Int) => LitClass::Int,
            _ => LitClass::Float,
        }
    }
    fn dtype(self) -> DType {
        match self {
            LitClass::Int => DType::I64,
            LitClass::Float => DType::F32,
        }
    }
}

/// Static shape and element class of a fully constant nested numeric literal.
fn lit_fact(f: &Func, uses: &UseInfo, v: ValueId) -> Option<(Vec<i64>, LitClass)> {
    match f.insts.get(&resolve_copy(f, v))? {
        InstKind::ConstBool(_) | InstKind::ConstInt(_) => Some((vec![], LitClass::Int)),
        InstKind::ConstFloat(_) => Some((vec![], LitClass::Float)),
        InstKind::MakeList { .. } => {
            let (id, elems) = make_list(f, v)?;
            if uses.count(id) != 1 {
                return None;
            }
            let mut sub_shape: Option<Vec<i64>> = None;
            let mut class: Option<LitClass> = None;
            for e in elems {
                let (esh, ecls) = lit_fact(f, uses, e)?;
                match &sub_shape {
                    None => sub_shape = Some(esh),
                    Some(sh) => {
                        if *sh != esh {
                            return None;
                        }
                    }
                }
                class = Some(match class {
                    None => ecls,
                    Some(c) => c.join(ecls),
                });
            }
            let mut shape = vec![0i64];
            match sub_shape {
                None => {
                    // Empty list: pure integer tensor of shape [0].
                    class = Some(LitClass::Int);
                }
                Some(sh) => shape.extend_from_slice(&sh),
            }
            if shape.len() > MAX_DIMS {
                return None;
            }
            shape[0] = match f.insts.get(&id) {
                Some(InstKind::MakeList { elems }) => elems.len() as i64,
                _ => return None,
            };
            Some((shape, class.unwrap_or(LitClass::Int)))
        }
        _ => None,
    }
}

/// Explicit dtype argument (`None`/absent returns `None`; an invalid or
/// dynamic dtype also yields `None` because the dtype is not known).
fn explicit_dtype_fact(f: &Func, v: Option<ValueId>) -> Option<DType> {
    let v = v?;
    if const_none(f, v) {
        return None;
    }
    const_str(f, v).and_then(|s| DType::from_name(&s))
}

fn dtype_kw_fact(f: &Func, kwargs: &[(String, ValueId)], default: Option<DType>) -> Option<DType> {
    match kw(kwargs, "dtype") {
        Some(v) => {
            if const_none(f, v) {
                default
            } else {
                explicit_dtype_fact(f, Some(v))
            }
        }
        None => default,
    }
}

/// Convert a value the way `nxt_value_to_tensor` / `nxt_require_tensor_like`
/// do when it is statically known.
fn as_tensor_operand(f: &Func, uses: &UseInfo, vals: &[AVal], v: Option<ValueId>) -> AVal {
    let v = match v {
        Some(x) => x,
        None => return AVal::Top,
    };
    match vals.get(v) {
        Some(AVal::Tensor { shape, dtype }) => AVal::Tensor {
            shape: shape.clone(),
            dtype: *dtype,
        },
        Some(AVal::Top) | Some(AVal::Bot) => AVal::Top,
        Some(AVal::NotTensor) => match lit_fact(f, uses, v) {
            Some((shape, class)) => AVal::Tensor {
                shape: Some(shape),
                dtype: Some(class.dtype()),
            },
            None => AVal::Top,
        },
        None => AVal::Top,
    }
}

/// `nxt_as_i64`-style check for constant arguments.
fn int_check(f: &Func, v: ValueId, what: &str) -> Result<Option<i64>, String> {
    if let Some(i) = const_i64(f, v) {
        return Ok(Some(i));
    }
    if let Some(tn) = const_vtype_name(f, v) {
        return Err(format!("{} must be an integer, got '{}'", what, tn));
    }
    Ok(None)
}

/// `nxt_as_usize`-style check for constant arguments.
fn usize_check(f: &Func, v: ValueId, what: &str) -> Result<Option<i64>, String> {
    match int_check(f, v, what)? {
        Some(i) if i < 0 => Err(format!("{} must be non-negative, got {}", what, i)),
        other => Ok(other),
    }
}

/// `nxt_as_bool`-style check for constant arguments.
fn bool_check(f: &Func, v: ValueId, what: &str) -> Result<Option<bool>, String> {
    if let Some(b) = const_bool(f, v) {
        return Ok(Some(b));
    }
    if let Some(tn) = const_vtype_name(f, v) {
        return Err(format!("{} must be a bool, got '{}'", what, tn));
    }
    Ok(None)
}

/// `nxt_as_str`-style check for constant arguments.
fn str_check(f: &Func, v: ValueId, what: &str) -> Result<Option<String>, String> {
    if let Some(s) = const_str(f, v) {
        return Ok(Some(s));
    }
    if let Some(tn) = const_vtype_name(f, v) {
        return Err(format!("{} must be a string, got '{}'", what, tn));
    }
    Ok(None)
}

/// `nxt_as_f64`-style check for constant arguments.
fn number_check(f: &Func, v: ValueId, what: &str) -> Result<Option<f64>, String> {
    if let Some(x) = const_number(f, v) {
        return Ok(Some(x));
    }
    if let Some(tn) = const_vtype_name(f, v) {
        return Err(format!("{} must be a number, got '{}'", what, tn));
    }
    Ok(None)
}

/// Mirrors `nxt_as_dtype` for constant arguments.
fn dtype_check(f: &Func, v: ValueId) -> Result<Option<DType>, String> {
    if const_none(f, v) {
        return Ok(None);
    }
    if let Some(s) = const_str(f, v) {
        return match DType::from_name(&s) {
            Some(dt) => Ok(Some(dt)),
            None => Err(format!("unknown dtype '{}'", s)),
        };
    }
    match const_vtype_name(f, v) {
        Some(tn) => Err(format!("dtype must be a string, got '{}'", tn)),
        None => Ok(None),
    }
}

/// Result of statically analysing an `int or pair` argument (`nxt_as_pair`).
#[derive(Clone, Debug)]
enum PairCheck {
    Val(i64, i64),
    Invalid(String),
    Unknown,
}

fn pair_check(f: &Func, v: ValueId, what: &str) -> PairCheck {
    if let Some((_, elems)) = make_list(f, v) {
        match elems.len() {
            1 => match usize_check(f, elems[0], what) {
                Ok(Some(x)) => PairCheck::Val(x, x),
                Ok(None) => PairCheck::Unknown,
                Err(e) => PairCheck::Invalid(e),
            },
            2 => {
                let a = usize_check(f, elems[0], what);
                let b = usize_check(f, elems[1], what);
                match (a, b) {
                    (Ok(Some(x)), Ok(Some(y))) => PairCheck::Val(x, y),
                    (Err(e), _) | (_, Err(e)) => PairCheck::Invalid(e),
                    _ => PairCheck::Unknown,
                }
            }
            _ => PairCheck::Invalid(format!("{} must be an int or a pair", what)),
        }
    } else {
        match f.insts.get(&resolve_copy(f, v)) {
            Some(InstKind::ConstInt(i)) => {
                if *i >= 0 {
                    PairCheck::Val(*i, *i)
                } else {
                    PairCheck::Invalid(format!("{} must be an int or a pair, got 'int'", what))
                }
            }
            Some(InstKind::ConstBigInt(_)) => {
                PairCheck::Invalid(format!("{} must be an int or a pair, got 'int'", what))
            }
            _ => match const_vtype_name(f, v) {
                Some(tn) => {
                    PairCheck::Invalid(format!("{} must be an int or a pair, got '{}'", what, tn))
                }
                None => PairCheck::Unknown,
            },
        }
    }
}

fn pair_opt_check(
    f: &Func,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
    pos: usize,
    name: &str,
    default: (i64, i64),
) -> PairCheck {
    match fopt(args, kwargs, pos, name) {
        Some(v) if !const_none(f, v) => pair_check(f, v, name),
        _ => PairCheck::Val(default.0, default.1),
    }
}

/// Static runtime value-type name (`nxt_vtype_name`) when it can be proven.
fn static_vtype(f: &Func, v: ValueId) -> Option<&'static str> {
    if let Some(tn) = const_vtype_name(f, v) {
        return Some(tn);
    }
    match f.values.get(v)?.ty {
        Ty::Any | Ty::Unknown | Ty::Undef => None,
        Ty::None => Some("NoneType"),
        Ty::Bool => Some("bool"),
        Ty::Int => Some("int"),
        Ty::Float => Some("float"),
        Ty::Str => Some("str"),
        Ty::List(_) => Some("list"),
        Ty::Dict(..) => Some("dict"),
        Ty::Set(_) => Some("set"),
        Ty::Tuple(_) => Some("tuple"),
        Ty::Object(_) => Some("object"),
        Ty::File => Some("file"),
    }
}

/// Whether a value is definitely a list, definitely not a list, or unknown.
fn is_list_like(f: &Func, v: ValueId) -> Option<bool> {
    if make_list(f, v).is_some() {
        return Some(true);
    }
    if let Some(tn) = const_vtype_name(f, v) {
        return Some(tn == "list");
    }
    match f.values.get(v)?.ty {
        Ty::List(_) => Some(true),
        Ty::Any | Ty::Unknown | Ty::Undef => None,
        _ => Some(false),
    }
}

/// Validation + static result of `nxt_as_shape(v, what)`.
fn check_as_shape(
    f: &Func,
    uses: &UseInfo,
    v: ValueId,
    what: &str,
) -> Result<Option<Vec<i64>>, String> {
    if let Some((id, elems)) = make_list(f, v) {
        if elems.len() > MAX_DIMS {
            return Err(format!(
                "tensor rank {} exceeds the maximum of {}",
                elems.len(),
                MAX_DIMS
            ));
        }
        let mut dims = Vec::with_capacity(elems.len());
        let mut all = true;
        for e in elems {
            match usize_check(f, e, what)? {
                Some(d) => dims.push(d),
                None => all = false,
            }
        }
        if !all || uses.count(id) != 1 {
            return Ok(None);
        }
        return Ok(Some(dims));
    }
    match f.insts.get(&resolve_copy(f, v)) {
        Some(InstKind::ConstInt(i)) => {
            if *i >= 0 {
                Ok(Some(vec![*i]))
            } else {
                Err(format!(
                    "{} must be a list or tuple of integers, got 'int'",
                    what
                ))
            }
        }
        _ => match const_vtype_name(f, v) {
            Some(tn) => Err(format!(
                "{} must be a list or tuple of integers, got '{}'",
                what, tn
            )),
            None => Ok(None),
        },
    }
}

/// `nxt_shape_arg` for `zeros`/`ones`/`randn`/`rand`.
fn check_shape_arg_fn(
    f: &Func,
    uses: &UseInfo,
    fname: &str,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> Result<Option<Vec<i64>>, String> {
    if !args.is_empty() {
        if args.len() == 1 && make_list(f, args[0]).is_some() {
            return check_as_shape(f, uses, args[0], "shape");
        }
        if args.len() > MAX_DIMS {
            return Err(format!(
                "tensor rank {} exceeds the maximum of {}",
                args.len(),
                MAX_DIMS
            ));
        }
        let mut dims = Vec::with_capacity(args.len());
        let mut all = true;
        for &a in args {
            match usize_check(f, a, "shape")? {
                Some(d) => dims.push(d),
                None => all = false,
            }
        }
        if all {
            Ok(Some(dims))
        } else {
            Ok(None)
        }
    } else {
        match kw(kwargs, "shape") {
            None => Err(format!("{}() missing required argument: 'shape'", fname)),
            Some(v) => check_as_shape(f, uses, v, "shape"),
        }
    }
}

/// Shape parsing of `full()` (mirrors `nx_ai_call_fn`); also returns the fill
/// value expression when it can be identified.
fn full_shape_and_fill(
    f: &Func,
    uses: &UseInfo,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> Result<(Option<Vec<i64>>, Option<ValueId>), String> {
    let n = args.len();
    let first_list = if n >= 1 {
        is_list_like(f, args[0])
    } else {
        Some(false)
    };
    if first_list == Some(true) && n >= 2 {
        return Ok((check_as_shape(f, uses, args[0], "shape")?, Some(args[1])));
    }
    if n >= 2 && first_list.is_none() {
        return Ok((None, None));
    }
    if let Some(fv) = kw(kwargs, "fill_value").or_else(|| kw(kwargs, "value")) {
        // nxt_shape_arg path
        let shape = if !args.is_empty() {
            if args.len() == 1 && make_list(f, args[0]).is_some() {
                check_as_shape(f, uses, args[0], "shape")?
            } else if args.len() == 1 && is_list_like(f, args[0]) == Some(true) {
                None
            } else if args.len() > MAX_DIMS {
                return Err(format!(
                    "tensor rank {} exceeds the maximum of {}",
                    args.len(),
                    MAX_DIMS
                ));
            } else {
                let mut dims = Vec::new();
                let mut all = true;
                for &a in args {
                    match usize_check(f, a, "shape")? {
                        Some(d) => dims.push(d),
                        None => all = false,
                    }
                }
                if all {
                    Some(dims)
                } else {
                    None
                }
            }
        } else {
            match kw(kwargs, "shape") {
                None => return Err("full() missing required argument: 'shape'".to_string()),
                Some(v) => check_as_shape(f, uses, v, "shape")?,
            }
        };
        return Ok((shape, Some(fv)));
    }
    if n >= 2 {
        let fill = args[n - 1];
        let cnt = n - 1;
        if cnt == 1 && first_list == Some(true) {
            return Ok((check_as_shape(f, uses, args[0], "shape")?, Some(fill)));
        }
        if cnt > MAX_DIMS {
            return Err(format!(
                "tensor rank {} exceeds the maximum of {}",
                cnt, MAX_DIMS
            ));
        }
        let mut dims = Vec::new();
        let mut all = true;
        for &a in &args[..cnt] {
            match usize_check(f, a, "shape")? {
                Some(d) => dims.push(d),
                None => all = false,
            }
        }
        return Ok((if all { Some(dims) } else { None }, Some(fill)));
    }
    Err("full() expects a shape and a fill value".to_string())
}

fn arange_len(start: f64, end: f64, step: f64) -> Option<i64> {
    if !start.is_finite() || !end.is_finite() || !step.is_finite() {
        return None;
    }
    if step == 0.0 || step.is_nan() {
        return None;
    }
    let nf = ((end - start) / step).ceil();
    let n = if nf > 0.0 {
        if nf > 1.0e7 {
            return None;
        }
        nf as i64
    } else {
        0
    };
    let mut x = start;
    let mut count: i64 = 0;
    for _ in 0..n {
        if (step > 0.0 && x >= end) || (step < 0.0 && x <= end) {
            break;
        }
        count += 1;
        x += step;
    }
    Some(count)
}

fn conv_operand(f: &Func, uses: &UseInfo, vals: &[AVal], v: Option<ValueId>) -> AVal {
    as_tensor_operand(f, uses, vals, v)
}

fn shape_of(v: &AVal) -> Option<Vec<i64>> {
    match v {
        AVal::Tensor { shape, .. } => shape.clone(),
        _ => None,
    }
}

fn dtype_of(v: &AVal) -> Option<DType> {
    match v {
        AVal::Tensor { dtype, .. } => *dtype,
        _ => None,
    }
}

fn tensor_with_same_shape_as(v: &AVal, out_dtype: fn(DType) -> DType) -> AVal {
    apply_unary_val(v, out_dtype)
}

fn parse_axes_from_list(f: &Func, v: ValueId) -> Result<Option<Vec<i64>>, String> {
    let (_, elems) = match make_list(f, v) {
        Some(x) => x,
        None => {
            return match const_vtype_name(f, v) {
                Some(tn) if tn != "list" => {
                    Err(format!("axes must be a list of integers, got '{}'", tn))
                }
                Some(_) => Ok(None),
                None => Ok(None),
            }
        }
    };
    let mut out = Vec::with_capacity(elems.len());
    let mut all = true;
    for e in elems {
        match usize_check(f, e, "axes")? {
            Some(a) => out.push(a),
            None => all = false,
        }
    }
    if all {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

fn dims_spec_of_method_args(
    f: &Func,
    uses: &UseInfo,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> DimsSpec {
    // `args` are method-space arguments (receiver excluded).
    reshape_dims_spec(f, uses, args, kwargs)
}

fn eval_tensor_call(
    f: &Func,
    uses: &UseInfo,
    vals: &[AVal],
    name: &str,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
    is_method: bool,
) -> AVal {
    let n = args.len();
    match name {
        "tensor" | "Tensor" => {
            let data = fopt(args, kwargs, 0, "data");
            let dt_v = fopt(args, kwargs, 1, "dtype");
            let override_dt = match dt_v {
                Some(v) if !const_none(f, v) => dtype_or_none(f, Some(v)),
                _ => None,
            };
            if let Some(dv) = data {
                if let Some(AVal::Tensor { shape, dtype }) = vals.get(dv) {
                    return AVal::Tensor {
                        shape: shape.clone(),
                        dtype: override_dt.or(*dtype),
                    };
                }
                if let Some((shape, class)) = lit_fact(f, uses, dv) {
                    return AVal::Tensor {
                        shape: Some(shape),
                        dtype: Some(override_dt.unwrap_or_else(|| class.dtype())),
                    };
                }
                match static_vtype(f, dv) {
                    Some("int") => {
                        return AVal::Tensor {
                            shape: Some(vec![]),
                            dtype: Some(override_dt.unwrap_or(DType::I64)),
                        }
                    }
                    Some("float") => {
                        return AVal::Tensor {
                            shape: Some(vec![]),
                            dtype: Some(override_dt.unwrap_or(DType::F32)),
                        }
                    }
                    Some("bool") => {
                        return AVal::Tensor {
                            shape: Some(vec![]),
                            dtype: Some(override_dt.unwrap_or(DType::I64)),
                        }
                    }
                    _ => {}
                }
            }
            AVal::Tensor {
                shape: None,
                dtype: override_dt,
            }
        }
        "zeros" | "ones" | "randn" | "rand" => {
            let shape = check_shape_arg_fn(f, uses, name, args, kwargs)
                .ok()
                .flatten();
            let dtype = dtype_kw_fact(f, kwargs, Some(DType::F32));
            AVal::Tensor { shape, dtype }
        }
        "full" => {
            let (shape, fill) = match full_shape_and_fill(f, uses, args, kwargs) {
                Ok(x) => x,
                Err(_) => (None, None),
            };
            let _ = fill;
            let dtype = dtype_kw_fact(f, kwargs, Some(DType::F32));
            AVal::Tensor { shape, dtype }
        }
        "zeros_like" | "ones_like" | "full_like" => {
            let xv = arg0(args, kwargs);
            let x = conv_operand(f, uses, vals, xv);
            let shape = shape_of(&x);
            let dt = match kw(kwargs, "dtype") {
                Some(v) if !const_none(f, v) => dtype_or_none(f, Some(v)),
                _ => dtype_of(&x),
            };
            AVal::Tensor { shape, dtype: dt }
        }
        "arange" => {
            let mut start_v: Option<ValueId> = None;
            let end_v: Option<ValueId>;
            let mut step_v: Option<ValueId> = None;
            if n > 0 || kw(kwargs, "start").is_some() {
                start_v = fopt(args, kwargs, 0, "start");
                end_v = fopt(args, kwargs, 1, "end");
                step_v = fopt(args, kwargs, 2, "step");
            } else {
                end_v = kw(kwargs, "end");
                step_v = fopt(args, kwargs, 1, "step");
            }
            let end_v = match end_v {
                Some(v) => v,
                None => {
                    return AVal::Tensor {
                        shape: None,
                        dtype: None,
                    }
                }
            };
            let step_val: Option<ValueId> = match step_v {
                Some(v) if !const_none(f, v) => Some(v),
                _ => kw(kwargs, "step"),
            };
            // Default dtype: F32 when any raw argument is a float, else I64.
            let any_float: Option<bool> = {
                let fv = |v: Option<ValueId>| -> Option<bool> {
                    match v {
                        None => Some(false),
                        Some(v) => match static_vtype(f, v) {
                            Some("float") => Some(true),
                            Some(_) => Some(false),
                            None => None,
                        },
                    }
                };
                match (fv(start_v), fv(Some(end_v)), fv(step_val)) {
                    (Some(a), Some(b), Some(c)) => Some(a || b || c),
                    _ => None,
                }
            };
            let dtype = match kw(kwargs, "dtype") {
                Some(v) if !const_none(f, v) => dtype_or_none(f, Some(v)),
                _ => any_float.map(|b| if b { DType::F32 } else { DType::I64 }),
            };
            let start = match start_v {
                Some(v) => match const_number(f, v) {
                    Some(x) => x,
                    None => return AVal::Tensor { shape: None, dtype },
                },
                None => 0.0,
            };
            let end = match const_number(f, end_v) {
                Some(x) => x,
                None => return AVal::Tensor { shape: None, dtype },
            };
            let step = match step_val {
                Some(v) => match const_number(f, v) {
                    Some(x) => x,
                    None => return AVal::Tensor { shape: None, dtype },
                },
                None => 1.0,
            };
            let shape = arange_len(start, end, step).map(|len| vec![len]);
            AVal::Tensor { shape, dtype }
        }
        "eye" => {
            let nv = fopt(args, kwargs, 0, "n");
            let mv = fopt(args, kwargs, 1, "m");
            let dtype = dtype_kw_fact(f, kwargs, Some(DType::F32));
            let nn = nv.and_then(|v| usize_check(f, v, "n").ok().flatten());
            let mm = match mv {
                Some(v) if !const_none(f, v) => match usize_check(f, v, "m") {
                    Ok(Some(m)) => Some(Some(m)),
                    Ok(None) => None,
                    Err(_) => return AVal::Tensor { shape: None, dtype },
                },
                _ => None,
            };
            let shape = match (nn, mm) {
                (Some(nn), Some(m)) => Some(vec![nn, m.unwrap_or(nn)]),
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "manual_seed" | "set_default_seed" | "default_seed" => AVal::NotTensor,
        "add" | "sub" | "mul" | "div" | "pow" | "maximum" | "minimum" => {
            let op = match name {
                "add" => FusedOp::Add,
                "sub" => FusedOp::Sub,
                "mul" => FusedOp::Mul,
                "div" => FusedOp::Div,
                "pow" => FusedOp::Pow,
                "maximum" => FusedOp::Max,
                _ => FusedOp::Min,
            };
            if is_method {
                match args.get(1).copied() {
                    Some(o) => binary_fact(f, vals, args[0], o, op),
                    None => AVal::Top,
                }
            } else {
                match (fopt(args, kwargs, 0, "a"), fopt(args, kwargs, 1, "b")) {
                    (Some(a), Some(b)) => binary_fact(f, vals, a, b, op),
                    _ => AVal::Top,
                }
            }
        }
        "matmul" => {
            let (a, b) = if is_method {
                (Some(args[0]), args.get(1).copied())
            } else {
                (fopt(args, kwargs, 0, "a"), fopt(args, kwargs, 1, "b"))
            };
            let (a, b) = match (a, b) {
                (Some(a), Some(b)) => (a, b),
                _ => return AVal::Top,
            };
            let av = match vals.get(a) {
                Some(AVal::Tensor { shape, dtype }) => (shape.clone(), *dtype),
                Some(AVal::Top) | Some(AVal::Bot) | None => return AVal::Top,
                Some(AVal::NotTensor) => return AVal::Top,
            };
            let bv = match vals.get(b) {
                Some(AVal::Tensor { shape, dtype }) => (shape.clone(), *dtype),
                Some(AVal::Top) | Some(AVal::Bot) | None => return AVal::Top,
                Some(AVal::NotTensor) => return AVal::Top,
            };
            let dtype = match (av.1, bv.1) {
                (Some(da), Some(db)) => {
                    let p = promote_dtype(da, db);
                    Some(if p == DType::Bool { DType::I64 } else { p })
                }
                _ => None,
            };
            let shape = match (av.0, bv.0) {
                (Some(sa), Some(sb)) => matmul_shape(&sa, &sb).ok(),
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "dot" => {
            let (a, b) = if is_method {
                (Some(args[0]), args.get(1).copied())
            } else {
                (fopt(args, kwargs, 0, "a"), fopt(args, kwargs, 1, "b"))
            };
            let av = conv_operand(f, uses, vals, a);
            let bv = conv_operand(f, uses, vals, b);
            if matches!(av, AVal::Top | AVal::Bot) || matches!(bv, AVal::Top | AVal::Bot) {
                return AVal::Top;
            }
            let dtype = match (dtype_of(&av), dtype_of(&bv)) {
                (Some(da), Some(db)) => {
                    let p = promote_dtype(da, db);
                    Some(if p == DType::Bool { DType::I64 } else { p })
                }
                _ => None,
            };
            let shape = match (shape_of(&av), shape_of(&bv)) {
                (Some(sa), Some(sb)) => {
                    if sa.len() == 1 && sb.len() == 1 && sa[0] == sb[0] {
                        Some(vec![])
                    } else {
                        None
                    }
                }
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "neg" | "abs" | "sqrt" | "exp" | "log" | "relu" | "sigmoid" | "tanh" | "silu" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            let out_dt: fn(DType) -> DType = match name {
                "sqrt" => sqrt_dtype,
                "sigmoid" | "tanh" | "silu" => float_out,
                _ => same_dtype,
            };
            apply_unary_val(&xv, out_dt)
        }
        "leaky_relu" | "gelu" | "gelu_tanh" | "clamp" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            apply_unary_val(&xv, float_out_or_same(name))
        }
        "reshape" | "view" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            let dtype = dtype_of(&xv);
            let shape = match shape_of(&xv).and_then(|s| shape_numel(&s).map(|nn| (s, nn))) {
                Some((_, numel)) => {
                    let margs: &[ValueId] = if is_method {
                        &args[1..]
                    } else if args.len() > 1 {
                        &args[1..]
                    } else {
                        &[]
                    };
                    match dims_spec_of_method_args(f, uses, margs, kwargs) {
                        DimsSpec::Static(dims) => resolve_shape_static(&dims, numel).ok(),
                        _ => None,
                    }
                }
                None => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "transpose" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            let dtype = dtype_of(&xv);
            let (d0, d1) = if is_method {
                (
                    args.get(1).and_then(|v| const_i64(f, *v)),
                    args.get(2).and_then(|v| const_i64(f, *v)),
                )
            } else {
                let a = fopt(args, kwargs, 1, "dim0").or_else(|| kw(kwargs, "d0"));
                let b = fopt(args, kwargs, 2, "dim1").or_else(|| kw(kwargs, "d1"));
                (
                    a.and_then(|v| const_i64(f, v)),
                    b.and_then(|v| const_i64(f, v)),
                )
            };
            let shape = match (shape_of(&xv), d0, d1) {
                (Some(mut s), Some(a), Some(b)) => {
                    let nd = s.len() as i64;
                    let na = if a < 0 { a + nd } else { a };
                    let nb = if b < 0 { b + nd } else { b };
                    if na >= 0 && na < nd && nb >= 0 && nb < nd {
                        s.swap(na as usize, nb as usize);
                        Some(s)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "t" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let shape = match shape_of(&xv) {
                Some(s) if s.len() == 2 => Some(vec![s[1], s[0]]),
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "T" => AVal::Top,
        "permute" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            let dtype = dtype_of(&xv);
            let mut axes: Option<Vec<i64>> = None;
            let mut dyn_axes = false;
            if is_method {
                match args.get(1) {
                    Some(&v) => {
                        if make_list(f, v).is_some() {
                            match parse_axes_from_list(f, v) {
                                Ok(Some(a)) => axes = Some(a),
                                _ => dyn_axes = true,
                            }
                        } else {
                            dyn_axes = true;
                        }
                    }
                    None => dyn_axes = true,
                }
            } else if args.len() == 2 {
                let v = args[1];
                if make_list(f, v).is_some() {
                    match parse_axes_from_list(f, v) {
                        Ok(Some(a)) => axes = Some(a),
                        _ => dyn_axes = true,
                    }
                } else {
                    dyn_axes = true;
                }
            } else if let Some(v) = kw(kwargs, "axes").or_else(|| kw(kwargs, "dims")) {
                if make_list(f, v).is_some() {
                    match parse_axes_from_list(f, v) {
                        Ok(Some(a)) => axes = Some(a),
                        _ => {}
                    }
                }
            } else if args.len() > 2 {
                let mut list = Vec::new();
                let mut ok = true;
                for &a in &args[1..] {
                    match usize_check(f, a, "axes") {
                        Ok(Some(x)) => list.push(x),
                        _ => ok = false,
                    }
                }
                if ok {
                    axes = Some(list);
                }
            }
            let _ = dyn_axes;
            let shape = match (shape_of(&xv), axes) {
                (Some(s), Some(axes)) if s.len() == axes.len() => {
                    let mut seen = vec![false; s.len()];
                    let mut good = true;
                    let mut out = Vec::with_capacity(s.len());
                    for &a in &axes {
                        if a < 0 || a as usize >= s.len() || seen[a as usize] {
                            good = false;
                            break;
                        }
                        seen[a as usize] = true;
                        out.push(s[a as usize]);
                    }
                    if good {
                        Some(out)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "flatten" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let shape = match shape_of(&xv) {
                Some(s) if s.is_empty() => Some(vec![1]),
                Some(s) => {
                    let nd = s.len() as i64;
                    let start_kw = kw(kwargs, "start_dim");
                    let end_kw = kw(kwargs, "end_dim");
                    let start = match start_kw {
                        Some(v) if !const_none(f, v) => const_i64(f, v),
                        _ => parse_dim_fn(f, args, kwargs, 1, Some(0)).flatten(),
                    };
                    let end = match end_kw {
                        Some(v) if !const_none(f, v) => const_i64(f, v),
                        _ => parse_dim_fn(f, args, kwargs, 2, Some(-1)).flatten(),
                    };
                    match (start, end) {
                        (Some(a), Some(b)) => {
                            let na = if a < 0 { a + nd } else { a };
                            let nb = if b < 0 { b + nd } else { b };
                            if na < 0 || na >= nd || nb < 0 || nb >= nd || na > nb {
                                None
                            } else {
                                let mut out = Vec::new();
                                for i in 0..na as usize {
                                    out.push(s[i]);
                                }
                                let mut prod: i64 = 1;
                                let mut ok = true;
                                for i in na as usize..=nb as usize {
                                    match prod.checked_mul(s[i]) {
                                        Some(p) => prod = p,
                                        None => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok {
                                    out.push(prod);
                                    for i in nb as usize + 1..s.len() {
                                        out.push(s[i]);
                                    }
                                    Some(out)
                                } else {
                                    None
                                }
                            }
                        }
                        _ => None,
                    }
                }
                None => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "squeeze" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let shape = match shape_of(&xv) {
                Some(s) => {
                    let parsed = if is_method {
                        if let Some(v) = args.get(1) {
                            if const_none(f, *v) {
                                Some(None)
                            } else {
                                const_i64(f, *v).map(Some)
                            }
                        } else if let Some(v) = kw(kwargs, "dim") {
                            if const_none(f, v) {
                                Some(None)
                            } else {
                                const_i64(f, v).map(Some)
                            }
                        } else if let Some(v) = kw(kwargs, "axis") {
                            if const_none(f, v) {
                                Some(None)
                            } else {
                                const_i64(f, v).map(Some)
                            }
                        } else {
                            Some(None)
                        }
                    } else {
                        parse_dim_fn(f, args, kwargs, 1, None)
                    };
                    match parsed {
                        None => None,
                        Some(None) => Some(s.into_iter().filter(|&d| d != 1).collect()),
                        Some(Some(d)) => {
                            let nd = s.len() as i64;
                            let n = if d < 0 { d + nd } else { d };
                            if n < 0 || n >= nd {
                                None
                            } else if s[n as usize] == 1 {
                                let mut out = s.clone();
                                out.remove(n as usize);
                                Some(out)
                            } else {
                                Some(s)
                            }
                        }
                    }
                }
                None => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "unsqueeze" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let dv = if is_method {
                args.get(1).copied()
            } else {
                fopt(args, kwargs, 1, "dim")
            };
            let shape = match (shape_of(&xv), dv.and_then(|v| const_i64(f, v))) {
                (Some(s), Some(d)) => {
                    let nd = s.len() as i64 + 1;
                    let n = if d < 0 { d + nd } else { d };
                    if n < 0 || n >= nd {
                        None
                    } else {
                        let mut out = s.clone();
                        out.insert(n as usize, 1);
                        Some(out)
                    }
                }
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "broadcast_to" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let target_v = args.get(1).copied();
            let shape = match (shape_of(&xv), target_v) {
                (Some(s), Some(tv)) => match check_as_shape(f, uses, tv, "shape") {
                    Ok(Some(target)) => {
                        if can_broadcast_to(&s, &target) {
                            Some(target)
                        } else {
                            None
                        }
                    }
                    _ => None,
                },
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "slice" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let shape = match (shape_of(&xv), args.get(1).copied()) {
                (Some(s), Some(rv)) => match slice_shape_static(f, uses, &s, rv) {
                    Ok(Some(out)) => Some(out),
                    _ => None,
                },
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "narrow" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let shape = match (
                shape_of(&xv),
                args.get(1).and_then(|v| const_i64(f, *v)),
                args.get(2).and_then(|v| const_i64(f, *v)),
                args.get(3).and_then(|v| const_i64(f, *v)),
            ) {
                (Some(mut s), Some(d), Some(st), Some(len)) => {
                    let nd = s.len() as i64;
                    let n = if d < 0 { d + nd } else { d };
                    if n < 0
                        || n >= nd
                        || st < 0
                        || len < 0
                        || st
                            .checked_add(len)
                            .map(|e| e <= s[n as usize])
                            .unwrap_or(false)
                            == false
                    {
                        None
                    } else {
                        s[n as usize] = len;
                        Some(s)
                    }
                }
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "select" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv);
            let shape = match (
                shape_of(&xv),
                args.get(1).and_then(|v| const_i64(f, *v)),
                args.get(2).and_then(|v| const_i64(f, *v)),
            ) {
                (Some(s), Some(d), Some(ix)) => {
                    let nd = s.len() as i64;
                    let n = if d < 0 { d + nd } else { d };
                    if n < 0 || n >= nd {
                        None
                    } else {
                        let len = s[n as usize];
                        let i = if ix < 0 { ix + len } else { ix };
                        if i < 0 || i >= len {
                            None
                        } else {
                            let mut out = s.clone();
                            out.remove(n as usize);
                            Some(out)
                        }
                    }
                }
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "contiguous" | "clone" | "copy" | "detach" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            match &xv {
                AVal::Tensor { .. } | AVal::Top | AVal::Bot => xv,
                AVal::NotTensor => AVal::Top,
            }
        }
        "cast" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            let dv = if is_method {
                args.get(1).copied()
            } else {
                fopt(args, kwargs, 1, "dtype")
            };
            let dt = dv.and_then(|v| dtype_or_none(f, Some(v)));
            let shape = shape_of(&xv);
            AVal::Tensor { shape, dtype: dt }
        }
        "to" => {
            if !is_method {
                return AVal::Top;
            }
            let recv = vals.get(args[0]).cloned().unwrap_or(AVal::Top);
            let target = args.get(1).copied();
            match target.and_then(|v| const_str(f, v)) {
                Some(s) => {
                    if let Some(dt) = DType::from_name(&s) {
                        let shape = shape_of(&recv);
                        if let Some(&dev) = args.get(2) {
                            // device parse leaves the cast, errors are handled by Pass A
                            let _ = dev;
                        }
                        AVal::Tensor {
                            shape,
                            dtype: Some(dt),
                        }
                    } else {
                        let lower = s.to_ascii_lowercase();
                        if lower == "cpu" {
                            recv
                        } else {
                            AVal::Top
                        }
                    }
                }
                None => AVal::Top,
            }
        }
        "to_device" => {
            let recv_v = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let recv = match recv_v {
                Some(v) if is_method => vals.get(v).cloned().unwrap_or(AVal::Top),
                Some(v) => conv_operand(f, uses, vals, Some(v)),
                None => AVal::Top,
            };
            recv
        }
        "float" | "double" | "half" | "bfloat16" | "long" | "int" | "bool" => {
            if !is_method {
                return AVal::Top;
            }
            let recv = vals.get(args[0]).cloned().unwrap_or(AVal::Top);
            let dt = match name {
                "float" => DType::F32,
                "double" => DType::F64,
                "half" => DType::F16,
                "bfloat16" => DType::BF16,
                "long" => DType::I64,
                "int" => DType::I32,
                _ => DType::Bool,
            };
            AVal::Tensor {
                shape: shape_of(&recv),
                dtype: Some(dt),
            }
        }
        "cpu" => {
            if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                AVal::Top
            }
        }
        "cuda" => AVal::Top,
        "item" | "tolist" | "numel" | "dim" | "ndim" | "is_contiguous" | "size" | "is_leaf"
        | "op" | "zero_grad" | "retain_grad" | "backward" | "backward_from"
        | "set_requires_grad" | "requires_grad_" | "set_data" | "accumulate_grad" | "set_grad"
        | "__repr__" | "__str__" | "__len__" | "__bool__" | "__iter__" => AVal::NotTensor,
        "fill" | "fill_" => {
            if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                AVal::Top
            }
        }
        "eq" | "equal" | "ne" | "lt" | "le" | "gt" | "ge" => {
            if is_method {
                let recv = vals.get(args[0]).cloned().unwrap_or(AVal::Top);
                let other = conv_operand(f, uses, vals, args.get(1).copied());
                compare_fact(&recv, &other)
            } else {
                let a = fopt(args, kwargs, 0, "a");
                let b = fopt(args, kwargs, 1, "b");
                let av = conv_operand(f, uses, vals, a);
                let bv = conv_operand(f, uses, vals, b);
                compare_fact(&av, &bv)
            }
        }
        "allclose" | "max_abs_diff" | "dot_flat" => AVal::NotTensor,
        "norm" | "argmax" | "argmin" | "sum" | "mean" | "max" | "min" => {
            let x = if is_method {
                Some(args[0])
            } else {
                arg0(args, kwargs)
            };
            let xv = conv_operand(f, uses, vals, x);
            if matches!(xv, AVal::Top | AVal::Bot | AVal::NotTensor) {
                return AVal::Top;
            }
            if name == "norm" {
                return reduce_aval(&xv, "norm", Some(None), Some(false));
            }
            let dim_default = if name == "argmax" || name == "argmin" {
                None
            } else {
                None
            };
            let parsed = parse_dim_fn(f, args, kwargs, 1, dim_default);
            let dim: Option<Option<i64>> = match parsed {
                None => None,
                Some(None) => Some(None),
                Some(Some(d)) => Some(Some(d)),
            };
            let keepdim = if name == "argmax" || name == "argmin" {
                Some(false)
            } else {
                parse_keepdim(f, args, kwargs)
            };
            reduce_aval(&xv, name, dim, keepdim)
        }
        "softmax" | "log_softmax" => {
            let xv = if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                conv_operand(f, uses, vals, arg0(args, kwargs))
            };
            let dtype = dtype_of(&xv).map(float_out);
            let shape = match shape_of(&xv) {
                Some(s) => match parse_dim_fn(f, args, kwargs, 1, Some(-1)) {
                    Some(Some(mut d)) => {
                        let nd = s.len() as i64;
                        if d < 0 {
                            d += nd;
                        }
                        if d < 0 || d >= nd {
                            None
                        } else {
                            Some(s)
                        }
                    }
                    _ => None,
                },
                None => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "split" => AVal::NotTensor,
        "concat" | "cat" | "stack" => eval_concat_stack(f, uses, vals, name, args, kwargs),
        "embedding" => {
            let wv = fopt(args, kwargs, 0, "weight").or_else(|| kw(kwargs, "weight"));
            let iv = fopt(args, kwargs, 1, "indices").or_else(|| kw(kwargs, "indices"));
            let w = conv_operand(f, uses, vals, wv);
            let idx = conv_operand(f, uses, vals, iv);
            if matches!(w, AVal::Top | AVal::Bot) || matches!(idx, AVal::Top | AVal::Bot) {
                return AVal::Top;
            }
            let wshape = shape_of(&w);
            let ishape = shape_of(&idx);
            let dtype = dtype_of(&w);
            let shape = match (wshape, ishape) {
                (Some(ws), Some(is)) if ws.len() >= 2 => {
                    let mut out = is;
                    out.extend_from_slice(&ws[1..]);
                    if out.len() > MAX_DIMS {
                        None
                    } else {
                        Some(out)
                    }
                }
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        "layer_norm" | "rms_norm" | "batch_norm" => {
            let xv = fopt(args, kwargs, 0, "input");
            let x = conv_operand(f, uses, vals, xv);
            let shape = shape_of(&x);
            let dtype = dtype_of(&x).map(float_out);
            AVal::Tensor { shape, dtype }
        }
        "conv2d" => eval_conv2d(f, uses, vals, args, kwargs),
        "pool2d" => eval_pool2d(f, uses, vals, args, kwargs),
        "dropout" => {
            let xv = arg0(args, kwargs);
            let x = conv_operand(f, uses, vals, xv);
            match &x {
                AVal::Tensor { .. } | AVal::Top | AVal::Bot => x,
                AVal::NotTensor => AVal::Top,
            }
        }
        "cuda_available" | "gpu_available" | "cuda_info" | "gpu_info" | "gpu_self_test"
        | "cpu_info" | "device_info" | "memory_stats" | "reset_memory_stats" | "dtypes"
        | "devices" => AVal::NotTensor,
        "no_grad"
        | "is_grad_enabled"
        | "autograd_nll_loss"
        | "autograd_cross_entropy"
        | "nll_loss"
        | "cross_entropy"
        | "var"
        | "Var" => AVal::Top,
        "__getitem__" => {
            if is_method {
                let recv = vals.get(args[0]).cloned().unwrap_or(AVal::Top);
                match recv {
                    AVal::Tensor { shape, dtype } => {
                        let new_shape = match (shape, args.get(1)) {
                            (Some(s), Some(&k)) if const_i64(f, k).is_some() && !s.is_empty() => {
                                Some(s[1..].to_vec())
                            }
                            _ => None,
                        };
                        AVal::Tensor {
                            shape: new_shape,
                            dtype,
                        }
                    }
                    _ => AVal::Top,
                }
            } else {
                AVal::Top
            }
        }
        "__neg__" => {
            if is_method {
                let recv = vals.get(args[0]).cloned().unwrap_or(AVal::Top);
                apply_unary_val(&recv, same_dtype)
            } else {
                AVal::Top
            }
        }
        "__pos__" => {
            if is_method {
                vals.get(args[0]).cloned().unwrap_or(AVal::Top)
            } else {
                AVal::Top
            }
        }
        "__abs__" => {
            if is_method {
                let recv = vals.get(args[0]).cloned().unwrap_or(AVal::Top);
                apply_unary_val(&recv, same_dtype)
            } else {
                AVal::Top
            }
        }
        "__add__" | "__sub__" | "__mul__" | "__truediv__" | "__pow__" => {
            if !is_method {
                return AVal::Top;
            }
            let op = match name {
                "__add__" => FusedOp::Add,
                "__sub__" => FusedOp::Sub,
                "__mul__" => FusedOp::Mul,
                "__truediv__" => FusedOp::Div,
                _ => FusedOp::Pow,
            };
            let other = args.get(1).copied();
            match other {
                Some(o) => binary_fact(f, vals, args[0], o, op),
                None => AVal::Top,
            }
        }
        "__radd__" | "__rsub__" | "__rmul__" | "__rtruediv__" | "__rpow__" => {
            if !is_method {
                return AVal::Top;
            }
            let op = match name {
                "__radd__" => FusedOp::Add,
                "__rsub__" => FusedOp::Sub,
                "__rmul__" => FusedOp::Mul,
                "__rtruediv__" => FusedOp::Div,
                _ => FusedOp::Pow,
            };
            let other = args.get(1).copied();
            match other {
                Some(o) => binary_fact(f, vals, o, args[0], op),
                None => AVal::Top,
            }
        }
        "__matmul__" | "__rmatmul__" => {
            if !is_method {
                return AVal::Top;
            }
            let other = args.get(1).copied();
            let (a, b) = if name == "__matmul__" {
                (Some(args[0]), other)
            } else {
                (other, Some(args[0]))
            };
            let (a, b) = match (a, b) {
                (Some(a), Some(b)) => (a, b),
                _ => return AVal::Top,
            };
            let av = match vals.get(a) {
                Some(AVal::Tensor { shape, dtype }) => (shape.clone(), *dtype),
                _ => return AVal::Top,
            };
            let bv = match vals.get(b) {
                Some(AVal::Tensor { shape, dtype }) => (shape.clone(), *dtype),
                _ => return AVal::Top,
            };
            let dtype = match (av.1, bv.1) {
                (Some(da), Some(db)) => {
                    let p = promote_dtype(da, db);
                    Some(if p == DType::Bool { DType::I64 } else { p })
                }
                _ => None,
            };
            let shape = match (av.0, bv.0) {
                (Some(sa), Some(sb)) => matmul_shape(&sa, &sb).ok(),
                _ => None,
            };
            AVal::Tensor { shape, dtype }
        }
        _ => AVal::Top,
    }
}

fn float_out_or_same(name: &str) -> fn(DType) -> DType {
    match name {
        "clamp" => same_dtype,
        _ => float_out,
    }
}

fn compare_fact(a: &AVal, b: &AVal) -> AVal {
    match (a, b) {
        (AVal::Bot, _) | (_, AVal::Bot) => return AVal::Bot,
        (AVal::Top, _) | (_, AVal::Top) => return AVal::Top,
        (AVal::NotTensor, _) | (_, AVal::NotTensor) => return AVal::Top,
        _ => {}
    }
    let (sa, sb) = (shape_of(a), shape_of(b));
    let shape = match (sa, sb) {
        (Some(x), Some(y)) => broadcast_shape2(&x, &y),
        _ => None,
    };
    AVal::Tensor {
        shape,
        dtype: Some(DType::Bool),
    }
}

fn slice_shape_static(
    f: &Func,
    uses: &UseInfo,
    shape: &[i64],
    ranges_v: ValueId,
) -> Result<Option<Vec<i64>>, String> {
    let (id, outer) = match make_list(f, ranges_v) {
        Some(x) => x,
        None => {
            return match const_vtype_name(f, ranges_v) {
                Some(tn) if tn != "list" => {
                    Err("ranges must be a list of [start, end] pairs".to_string())
                }
                _ => Ok(None),
            }
        }
    };
    if uses.count(id) != 1 {
        return Ok(None);
    }
    if outer.len() > MAX_DIMS {
        return Err(format!(
            "tensor rank {} exceeds the maximum of {}",
            outer.len(),
            MAX_DIMS
        ));
    }
    let mut out = Vec::with_capacity(outer.len());
    let mut all = true;
    for item in &outer {
        let (_, pair) = match make_list(f, *item) {
            Some(p) => p,
            None => {
                if const_vtype_name(f, *item).is_some() {
                    return Err("each range must be a [start, end] pair".to_string());
                }
                all = false;
                continue;
            }
        };
        if pair.len() != 2 {
            return Err("each range must have exactly two elements".to_string());
        }
        let s = usize_check(f, pair[0], "range start")?;
        let e = usize_check(f, pair[1], "range end")?;
        match (s, e) {
            (Some(s), Some(e)) => out.push((s, e)),
            _ => all = false,
        }
    }
    if outer.len() != shape.len() {
        return Err(format!(
            "invalid argument: slice needs {} ranges, got {}",
            shape.len(),
            outer.len()
        ));
    }
    if !all {
        return Ok(None);
    }
    let mut res = Vec::with_capacity(shape.len());
    for (d, &(s, e)) in out.iter().enumerate() {
        let dim = shape[d];
        let ss = if s > dim { dim } else { s };
        let mut ee = if e > dim { dim } else { e };
        if ee < ss {
            ee = ss;
        }
        res.push(ee - ss);
    }
    Ok(Some(res))
}

fn eval_concat_stack(
    f: &Func,
    uses: &UseInfo,
    vals: &[AVal],
    name: &str,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> AVal {
    let is_stack = name == "stack";
    if args.is_empty() {
        return AVal::Tensor {
            shape: None,
            dtype: None,
        };
    }
    let dim_v = kw(kwargs, "dim").or_else(|| kw(kwargs, "axis"));
    let mut has_dim = dim_v.is_some();
    let mut dim_v = dim_v;
    let mut items: Vec<ValueId> = Vec::new();
    let mut decided = true;
    let first = args[0];
    if let Some((_, elems)) = make_list(f, first) {
        let mut all_tensors = !elems.is_empty();
        let mut unknown = false;
        for &e in &elems {
            match vals.get(e) {
                Some(AVal::Tensor { .. }) => {}
                Some(_) => {
                    all_tensors = false;
                    break;
                }
                None => {
                    unknown = true;
                    all_tensors = false;
                    break;
                }
            }
        }
        if unknown {
            decided = false;
        } else if all_tensors {
            items = elems;
            if !has_dim && args.len() >= 2 {
                dim_v = Some(args[1]);
                has_dim = true;
            }
        } else {
            items = args.to_vec();
        }
    } else {
        // If the first argument could be a runtime list value, the branch is
        // not statically decidable.
        if is_list_like(f, first) == Some(true) {
            decided = false;
        } else {
            items = args.to_vec();
            if !has_dim && items.len() >= 2 {
                let last = *items.last().unwrap();
                let last_scalar = static_vtype(f, last)
                    .map(|t| matches!(t, "int" | "float" | "bool"))
                    .unwrap_or(false);
                let prior_tensors = items[..items.len() - 1]
                    .iter()
                    .all(|&x| matches!(vals.get(x), Some(AVal::Tensor { .. })));
                if last_scalar && prior_tensors {
                    dim_v = Some(last);
                    has_dim = true;
                    items.pop();
                }
            }
        }
    }
    if !decided || items.is_empty() {
        return AVal::Tensor {
            shape: None,
            dtype: None,
        };
    }
    let axis: Option<i64> = if has_dim {
        match dim_v {
            Some(v) if !const_none(f, v) => match const_i64(f, v) {
                Some(d) => Some(d),
                None => {
                    return AVal::Tensor {
                        shape: None,
                        dtype: None,
                    }
                }
            },
            _ => Some(0),
        }
    } else {
        Some(0)
    };
    let axis = match axis {
        Some(a) => a,
        None => {
            return AVal::Tensor {
                shape: None,
                dtype: None,
            }
        }
    };
    let mut tvals: Vec<AVal> = Vec::with_capacity(items.len());
    for &it in &items {
        tvals.push(conv_operand(f, uses, vals, Some(it)));
    }
    let mut all_known = true;
    let mut dts: Vec<DType> = Vec::new();
    let mut shapes: Vec<Vec<i64>> = Vec::new();
    for tv in &tvals {
        match tv {
            AVal::Tensor {
                shape: Some(s),
                dtype,
            } => {
                shapes.push(s.clone());
                match dtype {
                    Some(d) => dts.push(*d),
                    None => all_known = false,
                }
            }
            _ => all_known = false,
        }
    }
    let dtype = if dts.len() == tvals.len() && !tvals.is_empty() {
        let mut acc = dts[0];
        for &d in &dts[1..] {
            acc = promote_dtype(acc, d);
        }
        if is_stack && acc == DType::Bool {
            Some(acc)
        } else {
            Some(acc)
        }
    } else {
        None
    };
    if !all_known {
        return AVal::Tensor { shape: None, dtype };
    }
    let shape = if is_stack {
        let first = &shapes[0];
        if shapes.iter().any(|s| s != first) {
            None
        } else {
            let out_ndim = first.len() as i64 + 1;
            let mut ax = axis;
            if ax < 0 {
                ax += out_ndim;
            }
            if ax < 0 || ax >= out_ndim {
                None
            } else {
                let mut out = first.clone();
                out.insert(ax as usize, shapes.len() as i64);
                Some(out)
            }
        }
    } else {
        let first = &shapes[0];
        if first.is_empty() {
            None
        } else {
            let nd = first.len() as i64;
            let mut ax = axis;
            if ax < 0 {
                ax += nd;
            }
            if ax < 0 || ax >= nd {
                None
            } else if shapes.iter().any(|s| s.len() != first.len()) {
                None
            } else if shapes.iter().any(|s| {
                s.iter()
                    .enumerate()
                    .any(|(i, &d)| i != ax as usize && d != first[i])
            }) {
                None
            } else {
                let mut out = first.clone();
                let mut sum: i64 = 0;
                let mut ok = true;
                for s in &shapes {
                    match sum.checked_add(s[ax as usize]) {
                        Some(x) => sum = x,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    out[ax as usize] = sum;
                    Some(out)
                } else {
                    None
                }
            }
        }
    };
    AVal::Tensor { shape, dtype }
}

fn eval_conv2d(
    f: &Func,
    uses: &UseInfo,
    vals: &[AVal],
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> AVal {
    let x = conv_operand(f, uses, vals, fopt(args, kwargs, 0, "input"));
    let w = conv_operand(f, uses, vals, fopt(args, kwargs, 1, "weight"));
    let dtype = match (dtype_of(&x), dtype_of(&w)) {
        (Some(dx), Some(dw)) => Some(promote_dtype(dx, dw)),
        _ => None,
    };
    let stride = pair_opt_check(f, args, kwargs, 3, "stride", (1, 1));
    let padding = pair_opt_check(f, args, kwargs, 4, "padding", (0, 0));
    let dilation = pair_opt_check(f, args, kwargs, 5, "dilation", (1, 1));
    let groups = match fopt(args, kwargs, 6, "groups") {
        Some(v) if !const_none(f, v) => match usize_check(f, v, "groups") {
            Ok(Some(g)) => Some(g),
            _ => None,
        },
        _ => Some(1),
    };
    let shape = match (
        shape_of(&x),
        shape_of(&w),
        stride,
        padding,
        dilation,
        groups,
    ) {
        (
            Some(xs),
            Some(ws),
            PairCheck::Val(sh, sw),
            PairCheck::Val(ph, pw),
            PairCheck::Val(dh, dw),
            Some(g),
        ) => {
            if xs.len() != 4 || ws.len() != 4 || g <= 0 {
                None
            } else {
                let (n, cin, ih, iw) = (xs[0], xs[1], xs[2], xs[3]);
                let (cout, wcin, kh, kw) = (ws[0], ws[1], ws[2], ws[3]);
                if cin % g != 0 || cout % g != 0 || wcin != cin / g {
                    None
                } else {
                    let oh = conv_out_dim(ih, kh, sh, ph, dh);
                    let ow = conv_out_dim(iw, kw, sw, pw, dw);
                    match (oh, ow) {
                        (Some(oh), Some(ow)) => Some(vec![n, cout, oh, ow]),
                        _ => None,
                    }
                }
            }
        }
        _ => None,
    };
    AVal::Tensor { shape, dtype }
}

fn conv_out_dim(size: i64, k: i64, stride: i64, pad: i64, dil: i64) -> Option<i64> {
    if stride <= 0 {
        return None;
    }
    let eff = dil
        .checked_mul(if k > 0 { k - 1 } else { 0 })?
        .checked_add(1)?;
    let padded = size.checked_add(2i64.checked_mul(pad)?)?;
    if padded < eff {
        return None;
    }
    Some((padded - eff) / stride + 1)
}

fn eval_pool2d(
    f: &Func,
    uses: &UseInfo,
    vals: &[AVal],
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> AVal {
    let x = conv_operand(f, uses, vals, fopt(args, kwargs, 0, "input"));
    let dtype = dtype_of(&x).map(float_out);
    let kernel = match fopt(args, kwargs, 1, "kernel_size") {
        Some(v) if !const_none(f, v) => pair_check(f, v, "kernel_size"),
        _ => PairCheck::Unknown,
    };
    let stride = pair_opt_check(f, args, kwargs, 2, "stride", (0, 0));
    let stride = match stride {
        PairCheck::Val(0, 0) => match kernel {
            PairCheck::Val(kh, kw) => PairCheck::Val(kh, kw),
            _ => PairCheck::Unknown,
        },
        other => other,
    };
    let padding = pair_opt_check(f, args, kwargs, 3, "padding", (0, 0));
    let shape = match (shape_of(&x), kernel, stride, padding) {
        (Some(xs), PairCheck::Val(kh, kw), PairCheck::Val(sh, sw), PairCheck::Val(ph, pw)) => {
            if xs.len() != 4 {
                None
            } else if kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 {
                None
            } else {
                let oh = pool_out_dim(xs[2], kh, sh, ph);
                let ow = pool_out_dim(xs[3], kw, sw, pw);
                match (oh, ow) {
                    (Some(oh), Some(ow)) => Some(vec![xs[0], xs[1], oh, ow]),
                    _ => None,
                }
            }
        }
        _ => None,
    };
    AVal::Tensor { shape, dtype }
}

fn pool_out_dim(size: i64, k: i64, stride: i64, pad: i64) -> Option<i64> {
    if k <= 0 || stride <= 0 || pad < 0 {
        return None;
    }
    let padded = size.checked_add(2 * pad)?;
    if padded < k {
        return None;
    }
    Some((padded - k) / stride + 1)
}

fn ai_call_aval(
    f: &Func,
    uses: &UseInfo,
    vals: &[AVal],
    name: &str,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
) -> AVal {
    eval_tensor_call(f, uses, vals, name, args, kwargs, false)
}

fn method_aval(
    f: &Func,
    uses: &UseInfo,
    vals: &[AVal],
    obj: ValueId,
    name: &str,
    args: &[ValueId],
    kwargs: &[(String, ValueId)],
    _v: ValueId,
) -> AVal {
    match vals.get(obj) {
        Some(AVal::Tensor { .. }) => {
            let mut full = Vec::with_capacity(args.len() + 1);
            full.push(obj);
            full.extend_from_slice(args);
            eval_tensor_call(f, uses, vals, name, &full, kwargs, true)
        }
        _ => AVal::Top,
    }
}

// ---------------------------------------------------------------------------
// Device specialisation and constant branch elimination (Pass A)
// ---------------------------------------------------------------------------

/// Returns `Err` when `v` is statically known to be an invalid device string.
/// Dynamic values and `"cpu"` are accepted.
fn device_check(f: &Func, v: ValueId) -> Result<(), String> {
    if let Some(s) = const_str(f, v) {
        let lower = s.to_ascii_lowercase();
        if lower == "cpu" {
            return Ok(());
        }
        if lower == "cuda" || lower.starts_with("cuda:") {
            return Err(
                "unsupported device: CUDA backend is not compiled into this build (AOT native runtime runs on CPU; no CUDA kernels)"
                    .to_string(),
            );
        }
        return Err(format!(
            "invalid argument: unknown device '{}' (expected cpu, cuda or cuda:N)",
            lower
        ));
    }
    if let Some(tn) = const_vtype_name(f, v) {
        return Err(format!("device must be a string, got '{}'", tn));
    }
    Ok(())
}

fn method_inst_parts<'a>(
    kind: &'a InstKind,
    vals: &[AVal],
) -> Option<(
    ValueId,
    &'a str,
    &'a [ValueId],
    &'a [(String, ValueId)],
    bool,
)> {
    match kind {
        InstKind::AiMethod {
            obj,
            name,
            args,
            kwargs,
        } => Some((
            *obj,
            name.as_str(),
            args.as_slice(),
            kwargs.as_slice(),
            true,
        )),
        InstKind::MethodCall { obj, method, args } => {
            if !matches!(vals.get(*obj), Some(AVal::Tensor { .. })) {
                return None;
            }
            Some((*obj, method.as_str(), args.as_slice(), &[], false))
        }
        _ => None,
    }
}

fn pass_a_device(
    f: &mut Func,
    analysis: &FuncAnalysis,
    report: &mut TensorOptReport,
) -> Result<bool, String> {
    let nb = f.blocks.len();
    let mut changed = false;

    // 1. `cuda_available()` / `gpu_available()` are always false in the AOT
    //    runtime (there is no GPU backend in the generated native programs).
    for bi in 0..nb {
        if !analysis.reachable[bi] {
            continue;
        }
        let insts = f.blocks[bi].insts.clone();
        for v in insts {
            if !matches!(f.values[v].ty, Ty::Any) {
                continue;
            }
            let is_query = matches!(
                f.insts.get(&v),
                Some(InstKind::AiCall { name, .. })
                    if name == "cuda_available" || name == "gpu_available"
            );
            if is_query {
                f.set_inst(v, InstKind::ConstBool(false));
                f.values[v].ty = Ty::Bool;
                report.gpu_queries_folded += 1;
                changed = true;
            }
        }
    }

    // 2. Device no-ops: `.cpu()`, `.to_device("cpu")`, `.to("cpu")` and
    //    `ai.to_device(x, "cpu")` become copies of the receiver.
    for bi in 0..nb {
        if !analysis.reachable[bi] {
            continue;
        }
        let insts = f.blocks[bi].insts.clone();
        for v in insts {
            if !matches!(f.values[v].ty, Ty::Any) {
                continue;
            }
            let kind = match f.insts.get(&v) {
                Some(k) => k.clone(),
                None => continue,
            };
            match &kind {
                InstKind::AiMethod { .. } | InstKind::MethodCall { .. } => {
                    if let Some((obj, name, args, kwargs, is_ai)) =
                        method_inst_parts(&kind, &analysis.vals)
                    {
                        let mut fold = false;
                        match name {
                            "cpu" => fold = true,
                            "to_device" => {
                                // positional-only at runtime
                                if let Some(&dv) = args.first() {
                                    if let Some(s) = const_str(f, dv) {
                                        if s.eq_ignore_ascii_case("cpu") {
                                            fold = true;
                                        }
                                    }
                                }
                            }
                            "to" => {
                                if let Some(&dv) = args.first() {
                                    if let Some(s) = const_str(f, dv) {
                                        if DType::from_name(&s).is_none()
                                            && s.eq_ignore_ascii_case("cpu")
                                        {
                                            fold = true;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                        let _ = (kwargs, is_ai);
                        if fold {
                            f.set_inst(v, InstKind::Copy(obj));
                            report.copies_folded += 1;
                            changed = true;
                        }
                    }
                }
                InstKind::AiCall { name, args, kwargs } if name == "to_device" => {
                    let recv = arg0(args, kwargs);
                    let dev = fopt(args, kwargs, 1, "device");
                    if let (Some(r), Some(d)) = (recv, dev) {
                        if matches!(analysis.vals.get(r), Some(AVal::Tensor { .. })) {
                            if let Some(s) = const_str(f, d) {
                                if s.eq_ignore_ascii_case("cpu") {
                                    f.set_inst(v, InstKind::Copy(r));
                                    report.copies_folded += 1;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Fold branches whose condition is now a compile-time constant.
    for bi in 0..nb {
        if !analysis.reachable[bi] {
            continue;
        }
        if let Term::Branch {
            cond,
            then_b,
            else_b,
        } = f.blocks[bi].term.clone()
        {
            if let Some(b) = const_bool(f, cond) {
                f.blocks[bi].term = Term::Goto(if b { then_b } else { else_b });
                report.branches_folded += 1;
                changed = true;
            }
        }
    }

    if changed {
        // Re-run dataflow with the updated CFG before reporting device
        // errors, so dead branches guarded by `cuda_available()` are not
        // diagnosed.
        return Ok(true);
    }

    // 4. Compile-time device errors on reachable code.
    for bi in 0..nb {
        if !analysis.reachable[bi] {
            continue;
        }
        let insts = f.blocks[bi].insts.clone();
        for v in insts {
            if !matches!(f.values[v].ty, Ty::Any) {
                continue;
            }
            let kind = match f.insts.get(&v) {
                Some(k) => k.clone(),
                None => continue,
            };
            match &kind {
                InstKind::AiMethod { .. } | InstKind::MethodCall { .. } => {
                    if let Some((_obj, name, args, _kwargs, _is_ai)) =
                        method_inst_parts(&kind, &analysis.vals)
                    {
                        match name {
                            "cuda" => {
                                let idx = match args.first() {
                                    Some(&a) if !const_none(f, a) => {
                                        match usize_check(f, a, "device index")? {
                                            Some(i) => i,
                                            None => continue,
                                        }
                                    }
                                    _ => 0,
                                };
                                return Err(format!(
                                    "unsupported device: cuda:{} requested, but this build has no CUDA backend; nothing was moved silently to the CPU",
                                    idx
                                ));
                            }
                            "to_device" => {
                                if let Some(&dv) = args.first() {
                                    device_check(f, dv)?;
                                } else {
                                    return Err(
                                        "to_device() missing argument 'to_device'".to_string()
                                    );
                                }
                            }
                            "to" => {
                                if let Some(&tv) = args.first() {
                                    if let Some(s) = const_str(f, tv) {
                                        if DType::from_name(&s).is_some() {
                                            if let Some(&dev) = args.get(1) {
                                                device_check(f, dev)?;
                                            }
                                        } else {
                                            device_check(f, tv)?;
                                        }
                                    } else if let Some(tn) = const_vtype_name(f, tv) {
                                        return Err(format!(
                                            "to() expects a dtype or device string, got '{}'",
                                            tn
                                        ));
                                    }
                                } else {
                                    return Err("to() missing argument 'to'".to_string());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                InstKind::AiCall { name, args, kwargs } => match name.as_str() {
                    "var" | "Var" => {
                        return Err(format!(
                            "{}() is not supported in AOT-compiled nyx_ai code (autograd is interpreter-only)",
                            name
                        ));
                    }
                    "to_device" => {
                        let xv = arg0(args, kwargs);
                        if let Some(r) = xv {
                            if matches!(analysis.vals.get(r), Some(AVal::Tensor { .. })) {
                                match fopt(args, kwargs, 1, "device") {
                                    Some(dv) => device_check(f, dv)?,
                                    None => {
                                        return Err(
                                            "to_device() missing required argument: 'device'"
                                                .to_string(),
                                        )
                                    }
                                }
                            }
                        }
                    }
                    "tensor" | "Tensor" | "zeros" | "ones" | "randn" | "rand" | "full"
                    | "zeros_like" | "ones_like" | "full_like" => {
                        if let Some(dv) = kw(kwargs, "device") {
                            if !const_none(f, dv) {
                                device_check(f, dv)?;
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------------
// Introspection folding (Pass B)
// ---------------------------------------------------------------------------

fn const_str_inst(s: &str) -> InstKind {
    InstKind::ConstStr(s.to_string())
}

fn fold_int(f: &mut Func, v: ValueId, n: i64) -> bool {
    f.set_inst(v, InstKind::ConstInt(n));
    f.values[v].ty = Ty::Int;
    true
}

fn fold_str(f: &mut Func, v: ValueId, s: String) -> bool {
    f.set_inst(v, InstKind::ConstStr(s));
    f.values[v].ty = Ty::Str;
    true
}

fn pass_b_introspection(
    f: &mut Func,
    analysis: &FuncAnalysis,
    report: &mut TensorOptReport,
) -> bool {
    let nb = f.blocks.len();
    let mut changed = false;
    for bi in 0..nb {
        if !analysis.reachable[bi] {
            continue;
        }
        let insts = f.blocks[bi].insts.clone();
        for v in insts {
            if !matches!(f.values[v].ty, Ty::Any) {
                continue;
            }
            let kind = match f.insts.get(&v) {
                Some(k) => k.clone(),
                None => continue,
            };
            match &kind {
                InstKind::GetAttr { obj, name } => {
                    let (shape, dtype) = match analysis.vals.get(*obj) {
                        Some(AVal::Tensor { shape, dtype }) => (shape.clone(), *dtype),
                        _ => continue,
                    };
                    match name.as_str() {
                        "ndim" => {
                            if let Some(s) = shape {
                                if fold_int(f, v, s.len() as i64) {
                                    report.introspections_folded += 1;
                                    changed = true;
                                }
                            }
                        }
                        "numel" | "size_total" => {
                            if let Some(s) = shape {
                                if let Some(n) = shape_numel(&s) {
                                    if fold_int(f, v, n) {
                                        report.introspections_folded += 1;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        "dtype" => {
                            if let Some(dt) = dtype {
                                if fold_str(f, v, dt.name().to_string()) {
                                    report.introspections_folded += 1;
                                    changed = true;
                                }
                            }
                        }
                        "device" => {
                            if fold_str(f, v, "cpu".to_string()) {
                                report.introspections_folded += 1;
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                InstKind::AiMethod { .. } | InstKind::MethodCall { .. } => {
                    let (obj, name, args, kwargs, is_ai) = match &kind {
                        InstKind::AiMethod {
                            obj,
                            name,
                            args,
                            kwargs,
                        } => (
                            *obj,
                            name.as_str(),
                            args.as_slice(),
                            kwargs.as_slice(),
                            true,
                        ),
                        InstKind::MethodCall { obj, method, args } => {
                            (*obj, method.as_str(), args.as_slice(), &[][..], false)
                        }
                        _ => continue,
                    };
                    let _ = is_ai;
                    if !kwargs.is_empty() {
                        continue;
                    }
                    let (shape, _dtype) = match analysis.vals.get(obj) {
                        Some(AVal::Tensor { shape, dtype }) => (shape.clone(), *dtype),
                        _ => continue,
                    };
                    let shape = match shape {
                        Some(s) => s,
                        None => continue,
                    };
                    match name {
                        "numel" | "size_total" => {
                            if args.is_empty() {
                                if let Some(n) = shape_numel(&shape) {
                                    if fold_int(f, v, n) {
                                        report.introspections_folded += 1;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        "dim" | "ndim" => {
                            if args.is_empty() {
                                if fold_int(f, v, shape.len() as i64) {
                                    report.introspections_folded += 1;
                                    changed = true;
                                }
                            }
                        }
                        "size" => {
                            if args.len() == 1 && !const_none(f, args[0]) {
                                if let Some(d) = const_i64(f, args[0]) {
                                    let nd = shape.len() as i64;
                                    let n = if d < 0 { d + nd } else { d };
                                    if n >= 0 && n < nd {
                                        if fold_int(f, v, shape[n as usize]) {
                                            report.introspections_folded += 1;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Static validation (Pass C)
// ---------------------------------------------------------------------------

struct Validator<'a> {
    f: &'a Func,
    uses: &'a UseInfo,
    vals: &'a [AVal],
}

fn validate_func(f: &Func, analysis: &FuncAnalysis, uses: &UseInfo) -> Result<(), String> {
    let v = Validator {
        f,
        uses,
        vals: &analysis.vals,
    };
    for bi in 0..f.blocks.len() {
        if !analysis.reachable[bi] {
            continue;
        }
        for &id in &f.blocks[bi].insts {
            let kind = match f.insts.get(&id) {
                Some(k) => k.clone(),
                None => continue,
            };
            match &kind {
                InstKind::AiCall { name, args, kwargs } => {
                    v.validate_ai_call(name, args, kwargs)?
                }
                InstKind::AiMethod {
                    obj,
                    name,
                    args,
                    kwargs,
                } => {
                    let av = v.aval(*obj);
                    if matches!(av, AVal::Tensor { .. }) {
                        let mut full = Vec::with_capacity(args.len() + 1);
                        full.push(*obj);
                        full.extend_from_slice(args);
                        v.validate_method_inner(&av, name, &full, kwargs)?;
                    } else if !kwargs.is_empty() {
                        if let Some(tn) = v.vtype(*obj) {
                            if tn != "Tensor" {
                                return Err(format!(
                                    "method '{}' got unexpected keyword arguments on a '{}' receiver",
                                    name, tn
                                ));
                            }
                        }
                    }
                }
                InstKind::MethodCall { obj, method, args } => {
                    let av = v.aval(*obj);
                    if matches!(av, AVal::Tensor { .. }) {
                        let mut full = Vec::with_capacity(args.len() + 1);
                        full.push(*obj);
                        full.extend_from_slice(args);
                        v.validate_method_inner(&av, method, &full, &[])?;
                    }
                }
                InstKind::Bin { op, a, b } => {
                    v.validate_bin_inst(id, *op, *a, *b)?;
                }
                InstKind::Un { op, a } => {
                    v.validate_un_inst(id, *op, *a)?;
                }
                InstKind::Builtin {
                    kind: Builtin::Abs,
                    args,
                } => {
                    if matches!(f.values[id].ty, Ty::Any) && args.len() == 1 {
                        if let Some(tn) = v.vtype(args[0]) {
                            if !matches!(tn, "Tensor" | "bool" | "int" | "float") {
                                return Err(format!("bad operand type for abs(): '{}'", tn));
                            }
                        }
                    }
                }
                InstKind::GetAttr { obj, name } => {
                    if matches!(f.values[id].ty, Ty::Any) {
                        v.validate_getattr(*obj, name)?;
                    }
                }
                InstKind::GetItem { obj, key } => {
                    let av = v.aval(*obj);
                    if let AVal::Tensor { shape, .. } = av {
                        v.validate_getitem_key(shape.as_deref(), *key)?;
                    }
                }
                InstKind::SetItem { obj, .. } => {
                    if matches!(v.aval(*obj), AVal::Tensor { .. }) {
                        return Err("tensors do not support item assignment".to_string());
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

impl<'a> Validator<'a> {
    fn aval(&self, v: ValueId) -> AVal {
        self.vals.get(v).cloned().unwrap_or(AVal::Top)
    }

    fn vtype(&self, v: ValueId) -> Option<&'static str> {
        match self.vals.get(v) {
            Some(AVal::Tensor { .. }) => Some("Tensor"),
            Some(AVal::Top) | Some(AVal::Bot) | None => None,
            Some(AVal::NotTensor) => static_vtype(self.f, v),
        }
    }

    fn is_tensor(&self, v: ValueId) -> bool {
        matches!(self.vals.get(v), Some(AVal::Tensor { .. }))
    }

    fn val_shape(&self, v: ValueId) -> Option<Vec<i64>> {
        shape_of(&self.aval(v))
    }

    fn val_dtype(&self, v: ValueId) -> Option<DType> {
        dtype_of(&self.aval(v))
    }

    /// Runtime scalar classification: Some(true) = scalar, Some(false) =
    /// definitely non-scalar, None = unknown.
    fn scalar_class(&self, v: ValueId) -> Option<bool> {
        match self.vals.get(v) {
            Some(AVal::Tensor { .. }) => Some(false),
            Some(AVal::Top) | Some(AVal::Bot) | None => None,
            Some(AVal::NotTensor) => {
                if const_number(self.f, v).is_some() {
                    return Some(true);
                }
                match static_vtype(self.f, v) {
                    Some("bool") | Some("int") | Some("float") => Some(true),
                    Some(_) => Some(false),
                    None => None,
                }
            }
        }
    }

    /// Whether a value is statically a list/tuple (VK_LIST at runtime).
    fn is_list_val(&self, v: ValueId) -> Option<bool> {
        if make_list(self.f, v).is_some() {
            return Some(true);
        }
        match self.vtype(v) {
            Some("list") | Some("tuple") => Some(true),
            Some(_) => Some(false),
            None => None,
        }
    }

    fn literal_tensor_check(
        &self,
        v: ValueId,
        depth: usize,
        dims: &mut Vec<i64>,
    ) -> Result<bool, String> {
        if let Some((_, elems)) = make_list(self.f, v) {
            let n = elems.len() as i64;
            if dims.len() == depth {
                dims.push(n);
            } else if dims[depth] != n {
                return Err(format!(
                    "ragged nested sequence: expected {} elements at depth {}, got {}",
                    dims[depth], depth, n
                ));
            }
            for e in elems {
                if !self.literal_tensor_check(e, depth + 1, dims)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        match self.vtype(v) {
            Some("int") | Some("bool") | Some("float") => {
                if dims.len() > depth {
                    return Err("ragged nested sequence: scalar mixed with sequence".to_string());
                }
                Ok(true)
            }
            Some("list") | Some("tuple") => Ok(false),
            Some(tn) => Err(format!("cannot convert '{}' to a tensor", tn)),
            None => Ok(false),
        }
    }

    fn value_to_tensor(&self, v: ValueId) -> Result<(), String> {
        match self.vals.get(v) {
            Some(AVal::Tensor { .. }) | Some(AVal::Top) | Some(AVal::Bot) | None => Ok(()),
            Some(AVal::NotTensor) => match self.vtype(v) {
                Some("bool") | Some("int") | Some("float") => Ok(()),
                Some("list") | Some("tuple") => {
                    let mut dims = Vec::new();
                    self.literal_tensor_check(v, 0, &mut dims)?;
                    Ok(())
                }
                Some(tn) => Err(format!(
                    "expected a tensor, variable, number or nested list, got '{}'",
                    tn
                )),
                None => Ok(()),
            },
        }
    }

    fn require_tensor_like(&self, v: ValueId, what: &str) -> Result<(), String> {
        match self.vals.get(v) {
            Some(AVal::Tensor { .. }) | Some(AVal::Top) | Some(AVal::Bot) | None => Ok(()),
            Some(AVal::NotTensor) => match self.vtype(v) {
                Some("bool") | Some("int") | Some("float") => Ok(()),
                Some("list") | Some("tuple") => {
                    let mut dims = Vec::new();
                    self.literal_tensor_check(v, 0, &mut dims)?;
                    Ok(())
                }
                Some(tn) => Err(format!(
                    "{} must be a Tensor, Var, number or nested list, got '{}'",
                    what, tn
                )),
                None => Ok(()),
            },
        }
    }

    fn number_v(&self, v: ValueId, what: &str) -> Result<Option<f64>, String> {
        if let Some(x) = const_number(self.f, v) {
            return Ok(Some(x));
        }
        if let Some(tn) = self.vtype(v) {
            if matches!(tn, "bool" | "int" | "float") {
                return Ok(None);
            }
            return Err(format!("{} must be a number, got '{}'", what, tn));
        }
        Ok(None)
    }

    fn int_v(&self, v: ValueId, what: &str) -> Result<Option<i64>, String> {
        if let Some(i) = const_i64(self.f, v) {
            return Ok(Some(i));
        }
        if let Some(tn) = const_vtype_name(self.f, v) {
            return Err(format!("{} must be an integer, got '{}'", what, tn));
        }
        if let Some(tn) = static_vtype(self.f, v) {
            if matches!(tn, "int" | "bool" | "float") {
                return Ok(None);
            }
            return Err(format!("{} must be an integer, got '{}'", what, tn));
        }
        Ok(None)
    }

    fn usize_v(&self, v: ValueId, what: &str) -> Result<Option<i64>, String> {
        match self.int_v(v, what)? {
            Some(i) if i < 0 => Err(format!("{} must be non-negative, got {}", what, i)),
            other => Ok(other),
        }
    }

    fn bool_v(&self, v: ValueId, what: &str) -> Result<Option<bool>, String> {
        if let Some(b) = const_bool(self.f, v) {
            return Ok(Some(b));
        }
        if let Some(tn) = self.vtype(v) {
            if tn == "bool" {
                return Ok(None);
            }
            return Err(format!("{} must be a bool, got '{}'", what, tn));
        }
        Ok(None)
    }

    fn dtype_strict(&self, v: ValueId) -> Result<Option<DType>, String> {
        if let Some(s) = const_str(self.f, v) {
            return match DType::from_name(&s) {
                Some(dt) => Ok(Some(dt)),
                None => Err(format!("unknown dtype '{}'", s)),
            };
        }
        if let Some(tn) = self.vtype(v) {
            if tn == "str" {
                return Ok(None);
            }
            return Err(format!("dtype must be a string, got '{}'", tn));
        }
        Ok(None)
    }

    fn kw_dtype(
        &self,
        kwargs: &[(String, ValueId)],
        default: Option<DType>,
    ) -> Result<Option<DType>, String> {
        match kw(kwargs, "dtype") {
            None => Ok(default),
            Some(v) if const_none(self.f, v) => Ok(default),
            Some(v) => match self.dtype_strict(v)? {
                Some(dt) => Ok(Some(dt)),
                None => Ok(None),
            },
        }
    }

    fn as_shape(&self, v: ValueId, what: &str) -> Result<Option<Vec<i64>>, String> {
        if let Some((_, elems)) = make_list(self.f, v) {
            if elems.len() > MAX_DIMS {
                return Err(format!(
                    "tensor rank {} exceeds the maximum of {}",
                    elems.len(),
                    MAX_DIMS
                ));
            }
            let mut dims = Vec::with_capacity(elems.len());
            let mut all = true;
            for e in elems {
                match self.usize_v(e, what)? {
                    Some(x) => dims.push(x),
                    None => all = false,
                }
            }
            return Ok(if all { Some(dims) } else { None });
        }
        match self.f.insts.get(&resolve_copy(self.f, v)) {
            Some(InstKind::ConstInt(i)) => {
                if *i >= 0 {
                    return Ok(Some(vec![*i]));
                }
                return Err(format!(
                    "{} must be a list or tuple of integers, got 'int'",
                    what
                ));
            }
            Some(InstKind::ConstBigInt(_)) => {
                return Err(format!(
                    "{} must be a list or tuple of integers, got 'int'",
                    what
                ));
            }
            _ => {}
        }
        if let Some(tn) = self.vtype(v) {
            if tn == "list" || tn == "tuple" {
                return Ok(None);
            }
            if tn == "int" {
                // A non-constant int is accepted at runtime as a 1-D shape.
                return Ok(None);
            }
            return Err(format!(
                "{} must be a list or tuple of integers, got '{}'",
                what, tn
            ));
        }
        Ok(None)
    }

    fn shape_from_args(
        &self,
        args: &[ValueId],
        start: usize,
        what: &str,
    ) -> Result<Option<Vec<i64>>, String> {
        if start > args.len() {
            return Ok(None);
        }
        let count = args.len() - start;
        if count == 1 {
            match self.is_list_val(args[start]) {
                Some(true) => return self.as_shape(args[start], what),
                None => return Ok(None),
                Some(false) => {}
            }
        }
        if count > MAX_DIMS {
            return Err(format!(
                "tensor rank {} exceeds the maximum of {}",
                count, MAX_DIMS
            ));
        }
        let mut dims = Vec::with_capacity(count);
        let mut all = true;
        for &a in &args[start..] {
            match self.usize_v(a, what)? {
                Some(x) => dims.push(x),
                None => all = false,
            }
        }
        Ok(if all { Some(dims) } else { None })
    }

    fn shape_arg_fn(
        &self,
        fname: &str,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
    ) -> Result<Option<Vec<i64>>, String> {
        if !args.is_empty() {
            return self.shape_from_args(args, 0, "shape");
        }
        match kw(kwargs, "shape") {
            None => Err(format!("{}() missing required argument: 'shape'", fname)),
            Some(v) => self.as_shape(v, "shape"),
        }
    }

    fn usize_list_v(&self, v: ValueId, what: &str) -> Result<Option<Vec<i64>>, String> {
        if let Some((_, elems)) = make_list(self.f, v) {
            let mut out = Vec::with_capacity(elems.len());
            let mut all = true;
            for e in elems {
                match self.usize_v(e, what)? {
                    Some(x) => out.push(x),
                    None => all = false,
                }
            }
            return Ok(if all { Some(out) } else { None });
        }
        match self.is_list_val(v) {
            Some(true) => Ok(None),
            Some(false) => {
                let tn = self.vtype(v).unwrap_or("object");
                Err(format!("{} must be a list of integers, got '{}'", what, tn))
            }
            None => Ok(None),
        }
    }

    fn arg0_v(
        &self,
        fname: &str,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
    ) -> Result<ValueId, String> {
        arg0(args, kwargs).ok_or_else(|| format!("{}() missing required argument", fname))
    }

    fn fneed_v(
        &self,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
        pos: usize,
        name: &str,
        fname: &str,
    ) -> Result<ValueId, String> {
        fopt(args, kwargs, pos, name)
            .ok_or_else(|| format!("{}() missing required argument: '{}'", fname, name))
    }

    fn method_arg(&self, full: &[ValueId], pos: usize, what: &str) -> Result<ValueId, String> {
        if pos >= 1 && pos < full.len() {
            Ok(full[pos])
        } else {
            Err(format!("{}() missing argument '{}'", what, what))
        }
    }

    fn opt_present(
        &self,
        full: &[ValueId],
        kwargs: &[(String, ValueId)],
        pos: usize,
        name: &str,
    ) -> Option<ValueId> {
        if pos < full.len() {
            Some(full[pos])
        } else {
            kw(kwargs, name)
        }
    }

    /// `nxt_parse_dim` in method-call space (full[0] is the receiver).
    fn parse_dim_opt(
        &self,
        full: &[ValueId],
        kwargs: &[(String, ValueId)],
        pos: usize,
    ) -> Result<(bool, Option<i64>), String> {
        let mut found = self.opt_present(full, kwargs, pos, "dim");
        if found.is_none() {
            found = kw(kwargs, "axis");
        }
        match found {
            None => Ok((false, None)),
            Some(v) if const_none(self.f, v) => Ok((false, None)),
            Some(v) => {
                let d = self.int_v(v, "dim")?;
                Ok((true, d))
            }
        }
    }

    fn parse_keepdim_checked(
        &self,
        full: &[ValueId],
        kwargs: &[(String, ValueId)],
    ) -> Result<Option<bool>, String> {
        if let Some(v) = kw(kwargs, "keepdim") {
            return self.bool_v(v, "keepdim");
        }
        if let Some(v) = kw(kwargs, "keepdims") {
            return self.bool_v(v, "keepdim");
        }
        if full.len() > 2 {
            let v = full[2];
            if !const_none(self.f, v) {
                return self.bool_v(v, "keepdim");
            }
        }
        Ok(Some(false))
    }

    fn norm_dim_check(&self, shape: &[i64], dim: i64) -> Result<i64, String> {
        let nd = shape.len() as i64;
        let d = if dim < 0 { dim + nd } else { dim };
        if d < 0 || d >= nd {
            Err(format!(
                "dimension {} out of range for a {}-D tensor",
                dim,
                shape.len()
            ))
        } else {
            Ok(d)
        }
    }

    fn norm_index_check(&self, raw: i64, len: i64, what: &str) -> Result<i64, String> {
        let i = if raw < 0 { raw + len } else { raw };
        if i < 0 || i >= len {
            Err(format!(
                "{} index {} out of range for size {}",
                what, raw, len
            ))
        } else {
            Ok(i)
        }
    }

    fn check_broadcast(&self, a: &[i64], b: &[i64]) -> Result<(), String> {
        if broadcast_shape2(a, b).is_none() {
            return Err(format!(
                "shape error: operands could not be broadcast together with shapes {} and {}",
                shape_str(a),
                shape_str(b)
            ));
        }
        Ok(())
    }

    fn validate_bin_values(&self, op: u8, a: ValueId, b: ValueId) -> Result<(), String> {
        let sa = self.scalar_class(a);
        let sb = self.scalar_class(b);
        if sa.is_none() || sb.is_none() {
            return Ok(());
        }
        let sa = sa.unwrap();
        let sb = sb.unwrap();
        if sa && sb {
            if op == 3 {
                if let Some(y) = const_number(self.f, b) {
                    if y == 0.0 {
                        return Err("division by zero".to_string());
                    }
                }
            }
            return Ok(());
        }
        if sa && !sb {
            if self.is_tensor(b) {
                return Ok(());
            }
            if self.scalar_class(b) == Some(false) {
                return self.value_to_tensor(b);
            }
            return Ok(());
        }
        if !sa && sb {
            if self.is_tensor(a) {
                return Ok(());
            }
            if self.scalar_class(a) == Some(false) {
                return self.value_to_tensor(a);
            }
            return Ok(());
        }
        // Neither operand is scalar: both must be tensors.
        if self.is_tensor(a) {
            if !self.is_tensor(b) {
                if let Some(tn) = self.vtype(b) {
                    return Err(format!("expected a tensor or number, got '{}'", tn));
                }
                return Ok(());
            }
            if let (Some(sa), Some(sb)) = (self.val_shape(a), self.val_shape(b)) {
                self.check_broadcast(&sa, &sb)?;
            }
            return Ok(());
        }
        if let Some(tn) = self.vtype(a) {
            if tn != "Tensor" {
                return Err(format!("expected a tensor or number, got '{}'", tn));
            }
        }
        if !self.is_tensor(b) {
            if self.scalar_class(b) == Some(false) {
                if let Some(tn) = self.vtype(b) {
                    return Err(format!("expected a tensor or number, got '{}'", tn));
                }
            }
        }
        Ok(())
    }

    fn validate_strict_matmul(&self, a: ValueId, b: ValueId) -> Result<(), String> {
        for v in [a, b] {
            if self.is_tensor(v) {
                continue;
            }
            if let Some(tn) = self.vtype(v) {
                if tn != "Tensor" {
                    return Err(format!("matmul expects tensors, got '{}'", tn));
                }
            }
        }
        if let (Some(sa), Some(sb)) = (self.val_shape(a), self.val_shape(b)) {
            matmul_shape(&sa, &sb)?;
        }
        Ok(())
    }

    fn converted_shape(&self, v: ValueId) -> Option<Vec<i64>> {
        match as_tensor_operand(self.f, self.uses, self.vals, Some(v)) {
            AVal::Tensor { shape, .. } => shape,
            _ => None,
        }
    }

    fn validate_dot_values(&self, a_shape: Option<Vec<i64>>, b: ValueId) -> Result<(), String> {
        let b_shape = self.converted_shape(b);
        if let (Some(sa), Some(sb)) = (a_shape, b_shape) {
            if sa.len() != 1 || sb.len() != 1 {
                return Err(format!(
                    "dot expects two 1-D tensors, got {} and {}",
                    shape_str(&sa),
                    shape_str(&sb)
                ));
            }
            if sa[0] != sb[0] {
                return Err(format!("dot length mismatch: {} vs {}", sa[0], sb[0]));
            }
        }
        Ok(())
    }

    fn validate_bin_inst(
        &self,
        id: ValueId,
        op: BinOp,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), String> {
        if !matches!(self.f.values[id].ty, Ty::Any) && !self.is_tensor(a) && !self.is_tensor(b) {
            return Ok(());
        }
        let code = match op {
            BinOp::Add => 0u8,
            BinOp::Sub => 1,
            BinOp::Mul => 2,
            BinOp::Div => 3,
            BinOp::Pow => 6,
            _ => return Err("unsupported tensor operator".to_string()),
        };
        let sa = self.scalar_class(a);
        let sb = self.scalar_class(b);
        if sa.is_none() || sb.is_none() {
            return Ok(());
        }
        let sa = sa.unwrap();
        let sb = sb.unwrap();
        if sa && sb {
            if code == 3 {
                if let Some(y) = const_number(self.f, b) {
                    if y == 0.0 {
                        return Err("division by zero".to_string());
                    }
                }
            }
            return Ok(());
        }
        // `nxv_bin` also handles str+str and list/str repetition without a
        // tensor; only validate tensor arithmetic when a tensor can occur.
        if matches!(self.vals.get(a), Some(AVal::NotTensor))
            && matches!(self.vals.get(b), Some(AVal::NotTensor))
        {
            return Ok(());
        }
        let a_ok = self.is_tensor(a) || sa;
        let b_ok = self.is_tensor(b) || sb;
        if !a_ok {
            let tn = self.vtype(a).unwrap_or("object");
            return Err(format!("expected a tensor or number, got '{}'", tn));
        }
        if !b_ok {
            let tn = self.vtype(b).unwrap_or("object");
            return Err(format!("expected a tensor or number, got '{}'", tn));
        }
        if self.is_tensor(a) && self.is_tensor(b) {
            if let (Some(sa), Some(sb)) = (self.val_shape(a), self.val_shape(b)) {
                self.check_broadcast(&sa, &sb)?;
            }
        }
        Ok(())
    }

    fn validate_un_inst(&self, id: ValueId, op: UnOp, a: ValueId) -> Result<(), String> {
        if !matches!(self.f.values[id].ty, Ty::Any) {
            return Ok(());
        }
        if let UnOp::Neg = op {
            if self.is_tensor(a) {
                return Ok(());
            }
            if let Some(tn) = self.vtype(a) {
                if !matches!(tn, "bool" | "int" | "float") {
                    return Err("unsupported dynamic binary operation".to_string());
                }
            }
        }
        Ok(())
    }

    fn validate_getattr(&self, obj: ValueId, name: &str) -> Result<(), String> {
        match self.aval(obj) {
            AVal::Tensor { shape, .. } => {
                let known = matches!(
                    name,
                    "shape"
                        | "dtype"
                        | "device"
                        | "ndim"
                        | "numel"
                        | "size_total"
                        | "strides"
                        | "is_contiguous"
                        | "requires_grad"
                        | "grad"
                        | "is_leaf"
                        | "T"
                );
                if !known {
                    return Err(format!("'Tensor' object has no attribute '{}'", name));
                }
                if name == "T" {
                    if let Some(s) = shape {
                        if s.len() != 2 {
                            return Err(format!(
                                "T requires a 2-D tensor, got shape {}",
                                shape_str(&s)
                            ));
                        }
                    }
                }
                Ok(())
            }
            AVal::NotTensor => {
                if let Some(tn) = self.vtype(obj) {
                    if tn != "Tensor" {
                        return Err(format!("'{}' object has no attribute '{}'", tn, name));
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn norm_dim_ndim(&self, ndim: i64, dim: i64) -> Result<i64, String> {
        let d = if dim < 0 { dim + ndim } else { dim };
        if d < 0 || d >= ndim {
            Err(format!(
                "dimension {} out of range for a {}-D tensor",
                dim, ndim
            ))
        } else {
            Ok(d)
        }
    }

    fn str_v(&self, v: ValueId, what: &str) -> Result<Option<String>, String> {
        if let Some(s) = const_str(self.f, v) {
            return Ok(Some(s));
        }
        if let Some(tn) = self.vtype(v) {
            if tn == "str" {
                return Ok(None);
            }
            return Err(format!("{} must be a string, got '{}'", what, tn));
        }
        Ok(None)
    }

    fn pair_check(&self, v: ValueId, what: &str) -> PairCheck {
        if let Some((_, elems)) = make_list(self.f, v) {
            return match elems.len() {
                1 => match self.usize_v(elems[0], what) {
                    Ok(Some(x)) => PairCheck::Val(x, x),
                    Ok(None) => PairCheck::Unknown,
                    Err(e) => PairCheck::Invalid(e),
                },
                2 => {
                    let a = self.usize_v(elems[0], what);
                    let b = self.usize_v(elems[1], what);
                    match (a, b) {
                        (Ok(Some(x)), Ok(Some(y))) => PairCheck::Val(x, y),
                        (Err(e), _) | (_, Err(e)) => PairCheck::Invalid(e),
                        _ => PairCheck::Unknown,
                    }
                }
                _ => PairCheck::Invalid(format!("{} must be an int or a pair", what)),
            };
        }
        match self.f.insts.get(&resolve_copy(self.f, v)) {
            Some(InstKind::ConstInt(i)) => {
                if *i >= 0 {
                    PairCheck::Val(*i, *i)
                } else {
                    PairCheck::Invalid(format!("{} must be an int or a pair, got 'int'", what))
                }
            }
            Some(InstKind::ConstBigInt(_)) => {
                PairCheck::Invalid(format!("{} must be an int or a pair, got 'int'", what))
            }
            _ => match self.vtype(v) {
                Some("int") | Some("list") | Some("tuple") => PairCheck::Unknown,
                Some(tn) => {
                    PairCheck::Invalid(format!("{} must be an int or a pair, got '{}'", what, tn))
                }
                None => PairCheck::Unknown,
            },
        }
    }

    fn pair_v(&self, v: ValueId, what: &str) -> Result<Option<(i64, i64)>, String> {
        match self.pair_check(v, what) {
            PairCheck::Val(a, b) => Ok(Some((a, b))),
            PairCheck::Invalid(e) => Err(e),
            PairCheck::Unknown => Ok(None),
        }
    }

    fn pair_opt_v(
        &self,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
        pos: usize,
        name: &str,
        default: (i64, i64),
    ) -> Result<Option<(i64, i64)>, String> {
        match fopt(args, kwargs, pos, name) {
            Some(v) if !const_none(self.f, v) => self.pair_v(v, name),
            _ => Ok(Some(default)),
        }
    }

    fn parse_ranges_v(&self, v: ValueId) -> Result<Option<usize>, String> {
        if let Some((_, elems)) = make_list(self.f, v) {
            if elems.len() > MAX_DIMS {
                return Err(format!(
                    "tensor rank {} exceeds the maximum of {}",
                    elems.len(),
                    MAX_DIMS
                ));
            }
            for &item in &elems {
                if let Some((_, pair)) = make_list(self.f, item) {
                    if pair.len() != 2 {
                        return Err("each range must have exactly two elements".to_string());
                    }
                    self.int_v(pair[0], "range start")?;
                    self.int_v(pair[1], "range end")?;
                } else {
                    match self.is_list_val(item) {
                        Some(false) => {
                            return Err("each range must be a [start, end] pair".to_string())
                        }
                        Some(true) | None => return Ok(None),
                    }
                }
            }
            return Ok(Some(elems.len()));
        }
        match self.is_list_val(v) {
            Some(false) => Err("ranges must be a list of [start, end] pairs".to_string()),
            Some(true) | None => Ok(None),
        }
    }

    fn reshape_check(
        &self,
        recv_shape: Option<&[i64]>,
        full: &[ValueId],
        kwargs: &[(String, ValueId)],
    ) -> Result<(), String> {
        let args = &full[1..];
        let mut dims: Option<Vec<i64>> = None;
        let mut all = true;
        let mut total: Option<usize> = None;
        if !args.is_empty() {
            let first_elems = make_list(self.f, args[0]).map(|(_, e)| e);
            if let Some(elems) = first_elems {
                for &e in &elems {
                    self.int_v(e, "shape")?;
                }
                total = Some(elems.len() + args.len() - 1);
                let mut ds = Vec::new();
                for &e in &elems {
                    match const_i64(self.f, e) {
                        Some(d) => ds.push(d),
                        None => all = false,
                    }
                }
                for &a in &args[1..] {
                    match self.int_v(a, "shape")? {
                        Some(d) if all => ds.push(d),
                        _ => all = false,
                    }
                }
                if all {
                    dims = Some(ds);
                }
            } else if self.is_list_val(args[0]) == Some(true) {
                // A non-literal list variable: valid at runtime, dims unknown.
                all = false;
                for &a in &args[1..] {
                    self.int_v(a, "shape")?;
                }
            } else {
                self.int_v(args[0], "shape")?;
                if let Some(d) = const_i64(self.f, args[0]) {
                    let mut ds = vec![d];
                    let mut ok = true;
                    for &a in &args[1..] {
                        match self.int_v(a, "shape")? {
                            Some(x) => ds.push(x),
                            None => ok = false,
                        }
                    }
                    if ok {
                        dims = Some(ds);
                    } else {
                        all = false;
                    }
                } else {
                    all = false;
                    for &a in &args[1..] {
                        self.int_v(a, "shape")?;
                    }
                }
                total = Some(args.len());
            }
        } else if let Some(sv) = kw(kwargs, "shape") {
            if let Some((_, elems)) = make_list(self.f, sv) {
                for &e in &elems {
                    self.int_v(e, "shape")?;
                }
                total = Some(elems.len());
                let mut ds = Vec::new();
                for &e in &elems {
                    match const_i64(self.f, e) {
                        Some(d) => ds.push(d),
                        None => all = false,
                    }
                }
                if all {
                    dims = Some(ds);
                }
            } else if self.is_list_val(sv) == Some(true) {
                all = false;
            } else {
                match self.int_v(sv, "shape")? {
                    Some(d) => {
                        dims = Some(vec![d]);
                        total = Some(1);
                    }
                    None => {
                        all = false;
                    }
                }
            }
        } else {
            dims = Some(Vec::new());
            total = Some(0);
        }
        if let Some(n) = total {
            if n > MAX_DIMS {
                return Err(format!(
                    "tensor rank {} exceeds the maximum of {}",
                    n, MAX_DIMS
                ));
            }
        }
        if let Some(ds) = dims {
            let numel = recv_shape.and_then(shape_numel);
            match numel {
                Some(n) => {
                    resolve_shape_static(&ds, n)?;
                }
                None => {
                    let mut infer = false;
                    let mut known: u64 = 1;
                    for &d in &ds {
                        if d == -1 {
                            if infer {
                                return Err("only one dimension can be -1".to_string());
                            }
                            infer = true;
                        } else if d < 0 {
                            return Err(format!("invalid dimension {}", d));
                        } else {
                            let du = d as u64;
                            if du != 0 && known > u64::MAX / du {
                                return Err("shape overflow".to_string());
                            }
                            known = known.wrapping_mul(du);
                        }
                    }
                    let _ = known;
                }
            }
        }
        Ok(())
    }

    fn validate_getitem_list(
        &self,
        shape: Option<&[i64]>,
        elems: &[ValueId],
    ) -> Result<(), String> {
        let mut cur: Option<Vec<i64>> = shape.map(|s| s.to_vec());
        let mut dim: usize = 0;
        for &item in elems {
            if const_none(self.f, item) {
                dim += 1;
                continue;
            }
            if let Some((_, pair)) = make_list(self.f, item) {
                if let Some(c) = cur.as_ref() {
                    if dim >= c.len() {
                        return Err("too many indices for tensor".to_string());
                    }
                }
                if pair.len() != 2 {
                    return Err("slice indices must be a [start, end] pair".to_string());
                }
                let lo = self.int_v(pair[0], "slice start")?;
                let hi = self.int_v(pair[1], "slice end")?;
                if let Some(c) = cur.as_mut() {
                    match (lo, hi) {
                        (Some(lo0), Some(hi0)) => {
                            let sz = c[dim];
                            let lo = if lo0 < 0 { lo0.wrapping_add(sz) } else { lo0 };
                            let hi = if hi0 < 0 { hi0.wrapping_add(sz) } else { hi0 };
                            let s = if lo < 0 {
                                0
                            } else if lo > sz {
                                sz
                            } else {
                                lo
                            };
                            let e = if hi < s {
                                s
                            } else if hi > sz {
                                sz
                            } else {
                                hi
                            };
                            if e > s {
                                c[dim] = e - s;
                            }
                        }
                        _ => cur = None,
                    }
                }
                dim += 1;
                continue;
            }
            let rid = resolve_copy(self.f, item);
            match self.f.insts.get(&rid) {
                Some(InstKind::ConstInt(i)) => {
                    if let Some(c) = cur.as_ref() {
                        if dim >= c.len() {
                            return Err("too many indices for tensor".to_string());
                        }
                        let sz = c[dim];
                        self.norm_index_check(*i, sz, "tensor")?;
                    }
                    if let Some(c) = cur.as_mut() {
                        c.remove(dim);
                    }
                }
                Some(InstKind::ConstBigInt(_)) => {
                    if let Some(c) = cur.as_ref() {
                        if dim >= c.len() {
                            return Err("too many indices for tensor".to_string());
                        }
                    }
                    if let Some(c) = cur.as_mut() {
                        c.remove(dim);
                    }
                }
                Some(InstKind::ConstBool(b)) => {
                    let ix = if *b { 1 } else { 0 };
                    if let Some(c) = cur.as_ref() {
                        if dim >= c.len() {
                            return Err("too many indices for tensor".to_string());
                        }
                        if ix >= c[dim] {
                            return Err("boolean index out of range".to_string());
                        }
                    }
                    if let Some(c) = cur.as_mut() {
                        c.remove(dim);
                    }
                }
                Some(InstKind::ConstFloat(_)) => {
                    return Err("unsupported tensor index type 'float'".to_string())
                }
                Some(InstKind::ConstStr(_)) => {
                    return Err("unsupported tensor index type 'str'".to_string())
                }
                Some(InstKind::ConstNone) => {
                    dim += 1;
                }
                _ => match self.vtype(item) {
                    Some("NoneType") => {
                        dim += 1;
                    }
                    Some("int") => {
                        if let Some(c) = cur.as_ref() {
                            if dim >= c.len() {
                                return Err("too many indices for tensor".to_string());
                            }
                        }
                        if let Some(c) = cur.as_mut() {
                            c.remove(dim);
                        }
                    }
                    Some("bool") => {
                        if let Some(c) = cur.as_ref() {
                            if dim >= c.len() {
                                return Err("too many indices for tensor".to_string());
                            }
                            if c[dim] == 0 {
                                return Err("boolean index out of range".to_string());
                            }
                        }
                        if let Some(c) = cur.as_mut() {
                            c.remove(dim);
                        }
                    }
                    Some("list") | Some("tuple") => {
                        if let Some(c) = cur.as_ref() {
                            if dim >= c.len() {
                                return Err("too many indices for tensor".to_string());
                            }
                        }
                        cur = None;
                        dim += 1;
                    }
                    Some(tn) => return Err(format!("unsupported tensor index type '{}'", tn)),
                    None => return Ok(()),
                },
            }
        }
        Ok(())
    }

    fn validate_getitem_key(&self, shape: Option<&[i64]>, key: ValueId) -> Result<(), String> {
        if let Some((_, elems)) = make_list(self.f, key) {
            return self.validate_getitem_list(shape, &elems);
        }
        let rid = resolve_copy(self.f, key);
        match self.f.insts.get(&rid) {
            Some(InstKind::ConstInt(i)) => {
                if let Some(sh) = shape {
                    if sh.is_empty() {
                        return Err("cannot index a 0-D tensor".to_string());
                    }
                    self.norm_index_check(*i, sh[0], "tensor")?;
                }
                return Ok(());
            }
            Some(InstKind::ConstBigInt(_)) => {
                if let Some(sh) = shape {
                    if sh.is_empty() {
                        return Err("cannot index a 0-D tensor".to_string());
                    }
                }
                return Ok(());
            }
            Some(InstKind::ConstBool(b)) => {
                let ix = if *b { 1 } else { 0 };
                if let Some(sh) = shape {
                    if sh.is_empty() || ix >= sh[0] {
                        return Err("boolean index out of range".to_string());
                    }
                }
                return Ok(());
            }
            Some(InstKind::ConstFloat(_)) => {
                return Err("unsupported tensor index type 'float'".to_string())
            }
            Some(InstKind::ConstStr(_)) => {
                return Err("unsupported tensor index type 'str'".to_string())
            }
            Some(InstKind::ConstNone) => {
                return Err("unsupported tensor index type 'NoneType'".to_string())
            }
            _ => {}
        }
        match self.vtype(key) {
            Some("int") => {
                if let Some(sh) = shape {
                    if sh.is_empty() {
                        return Err("cannot index a 0-D tensor".to_string());
                    }
                }
                Ok(())
            }
            Some("bool") => {
                if let Some(sh) = shape {
                    if sh.is_empty() || sh[0] == 0 {
                        return Err("boolean index out of range".to_string());
                    }
                }
                Ok(())
            }
            Some("list") | Some("tuple") => Ok(()),
            Some(tn) => Err(format!("unsupported tensor index type '{}'", tn)),
            None => Ok(()),
        }
    }

    fn converted_recv(&self, xv: ValueId) -> Result<AVal, String> {
        if let Some(AVal::Tensor { .. }) = self.vals.get(xv) {
            return Ok(self.aval(xv));
        }
        self.value_to_tensor(xv)?;
        let av = as_tensor_operand(self.f, self.uses, self.vals, Some(xv));
        Ok(match av {
            AVal::Tensor { .. } => av,
            _ => AVal::Tensor {
                shape: None,
                dtype: None,
            },
        })
    }

    fn validate_matmul_recv(
        &self,
        recv: &AVal,
        other: ValueId,
        reflected: bool,
    ) -> Result<(), String> {
        if !self.is_tensor(other) {
            if let Some(tn) = self.vtype(other) {
                if tn != "Tensor" {
                    return Err(format!("matmul expects tensors, got '{}'", tn));
                }
            }
        }
        let sa = shape_of(recv);
        let sb = if self.is_tensor(other) {
            self.val_shape(other)
        } else {
            None
        };
        if let (Some(a), Some(b)) = (sa, sb) {
            if reflected {
                matmul_shape(&b, &a)?;
            } else {
                matmul_shape(&a, &b)?;
            }
        }
        Ok(())
    }

    fn validate_method_inner(
        &self,
        recv: &AVal,
        name: &str,
        full: &[ValueId],
        kwargs: &[(String, ValueId)],
    ) -> Result<(), String> {
        let shape = shape_of(recv);
        let rs = shape.as_deref();
        match name {
            "__repr__" | "__str__" | "__len__" | "__bool__" => return Ok(()),
            "__iter__" => {
                if let Some(sh) = rs {
                    if sh.is_empty() {
                        return Err("cannot iterate over a 0-D tensor".to_string());
                    }
                }
                return Ok(());
            }
            "__getitem__" => {
                let arg = self.method_arg(full, 1, "__getitem__")?;
                return self.validate_getitem_key(rs, arg);
            }
            "__eq__" | "__ne__" => {
                self.method_arg(full, 1, name)?;
                return Ok(());
            }
            "__lt__" | "__le__" | "__gt__" | "__ge__" => {
                let arg = self.method_arg(full, 1, name)?;
                if !self.is_tensor(arg) {
                    if let Some(tn) = self.vtype(arg) {
                        if tn != "Tensor" {
                            return Err("comparison requires a tensor".to_string());
                        }
                    }
                }
                let bad = |s: &Option<Vec<i64>>| {
                    s.as_ref()
                        .and_then(|x| shape_numel(x))
                        .map_or(false, |n| n != 1)
                };
                if bad(&shape) {
                    return Err("ordering tensors with '<' requires scalar (one-element) tensors; use lt/le/gt/ge for elementwise comparison".to_string());
                }
                if self.is_tensor(arg) {
                    if bad(&self.val_shape(arg)) {
                        return Err("ordering tensors with '<' requires scalar (one-element) tensors; use lt/le/gt/ge for elementwise comparison".to_string());
                    }
                }
                return Ok(());
            }
            "__neg__" | "__pos__" | "__abs__" => return Ok(()),
            "__add__" | "__radd__" | "__sub__" | "__rsub__" | "__mul__" | "__rmul__"
            | "__truediv__" | "__rtruediv__" | "__pow__" | "__rpow__" => {
                let (code, reflected, label) = match name {
                    "__add__" => (0u8, false, "add"),
                    "__radd__" => (0u8, true, "add"),
                    "__sub__" => (1u8, false, "sub"),
                    "__rsub__" => (1u8, true, "sub"),
                    "__mul__" => (2u8, false, "mul"),
                    "__rmul__" => (2u8, true, "mul"),
                    "__truediv__" => (3u8, false, "div"),
                    "__rtruediv__" => (3u8, true, "div"),
                    "__pow__" => (4u8, false, "pow"),
                    _ => (4u8, true, "pow"),
                };
                let arg = self.method_arg(full, 1, label)?;
                if reflected {
                    return self.validate_bin_values(code, arg, full[0]);
                }
                return self.validate_bin_values(code, full[0], arg);
            }
            "__matmul__" | "__rmatmul__" => {
                let arg = self.method_arg(full, 1, "matmul")?;
                return self.validate_matmul_recv(recv, arg, name == "__rmatmul__");
            }
            "reshape" | "view" => return self.reshape_check(rs, full, kwargs),
            "transpose" => {
                let a0 = self.method_arg(full, 1, "transpose")?;
                let d0 = self.int_v(a0, "dim0")?;
                if let (Some(sh), Some(d)) = (rs, d0) {
                    self.norm_dim_check(sh, d)?;
                }
                let a1 = self.method_arg(full, 2, "transpose")?;
                let d1 = self.int_v(a1, "dim1")?;
                if let (Some(sh), Some(d)) = (rs, d1) {
                    self.norm_dim_check(sh, d)?;
                }
                return Ok(());
            }
            "t" => {
                if let Some(sh) = rs {
                    if sh.len() != 2 {
                        return Err(format!(
                            "T requires a 2-D tensor, got shape {}",
                            shape_str(sh)
                        ));
                    }
                }
                return Ok(());
            }
            "permute" => {
                let arg = self.method_arg(full, 1, "permute")?;
                let axes = self.usize_list_v(arg, "axes")?;
                if let (Some(sh), Some(ax)) = (rs, axes) {
                    if ax.len() != sh.len() {
                        return Err(format!(
                            "permute needs {} axes, got {}",
                            sh.len(),
                            ax.len()
                        ));
                    }
                    let mut seen = vec![false; sh.len()];
                    for &a in &ax {
                        if a < 0 || a as usize >= sh.len() || seen[a as usize] {
                            return Err(format!(
                                "invalid permutation {} for rank {}",
                                shape_str(&ax),
                                sh.len()
                            ));
                        }
                        seen[a as usize] = true;
                    }
                }
                return Ok(());
            }
            "flatten" => {
                if let Some(sh) = rs {
                    if sh.is_empty() {
                        return Ok(());
                    }
                }
                let (has_s, raw_s) = match kw(kwargs, "start_dim") {
                    Some(v) if !const_none(self.f, v) => (true, self.int_v(v, "start_dim")?),
                    _ => self.parse_dim_opt(full, kwargs, 1)?,
                };
                let start = match rs {
                    Some(sh) => {
                        if has_s {
                            match raw_s {
                                Some(d) => Some(self.norm_dim_check(sh, d)?),
                                None => None,
                            }
                        } else {
                            Some(0)
                        }
                    }
                    None => None,
                };
                let (has_e, raw_e) = match kw(kwargs, "end_dim") {
                    Some(v) if !const_none(self.f, v) => (true, self.int_v(v, "end_dim")?),
                    _ => self.parse_dim_opt(full, kwargs, 2)?,
                };
                let end = match rs {
                    Some(sh) => {
                        if has_e {
                            match raw_e {
                                Some(d) => Some(self.norm_dim_check(sh, d)?),
                                None => None,
                            }
                        } else {
                            Some(self.norm_dim_check(sh, -1)?)
                        }
                    }
                    None => None,
                };
                if let (Some(s), Some(e)) = (start, end) {
                    if s > e {
                        return Err(
                            "flatten start dimension must not exceed end dimension".to_string()
                        );
                    }
                }
                return Ok(());
            }
            "slice" => {
                let arg = self.method_arg(full, 1, "slice")?;
                let nr = self.parse_ranges_v(arg)?;
                if let (Some(sh), Some(n)) = (rs, nr) {
                    if n != sh.len() {
                        return Err(format!(
                            "invalid argument: slice needs {} ranges, got {}",
                            sh.len(),
                            n
                        ));
                    }
                }
                return Ok(());
            }
            "narrow" => {
                let d_raw = self.int_v(self.method_arg(full, 1, "narrow")?, "dim")?;
                let dim = match (rs, d_raw) {
                    (Some(sh), Some(d)) => Some(self.norm_dim_check(sh, d)?),
                    _ => None,
                };
                let start = self.usize_v(self.method_arg(full, 2, "narrow")?, "start")?;
                let len = self.usize_v(self.method_arg(full, 3, "narrow")?, "length")?;
                if let (Some(sh), Some(d), Some(st), Some(ln)) = (rs, dim, start, len) {
                    let sz = sh[d as usize];
                    if st.checked_add(ln).map_or(true, |e| e > sz) {
                        return Err(format!(
                            "narrow(dim={}, start={}, len={}) out of range for shape {}",
                            d,
                            st,
                            ln,
                            shape_str(sh)
                        ));
                    }
                }
                return Ok(());
            }
            "select" => {
                let d_raw = self.int_v(self.method_arg(full, 1, "select")?, "dim")?;
                let dim = match (rs, d_raw) {
                    (Some(sh), Some(d)) => Some(self.norm_dim_check(sh, d)?),
                    _ => None,
                };
                let ix = self.int_v(self.method_arg(full, 2, "select")?, "index")?;
                if let (Some(sh), Some(d), Some(raw)) = (rs, dim, ix) {
                    self.norm_index_check(raw, sh[d as usize], "select")?;
                }
                return Ok(());
            }
            "unsqueeze" => {
                let d_raw = self.int_v(self.method_arg(full, 1, "unsqueeze")?, "dim")?;
                if let (Some(sh), Some(d)) = (rs, d_raw) {
                    self.norm_dim_ndim(sh.len() as i64 + 1, d)?;
                }
                return Ok(());
            }
            "squeeze" => {
                let (has, raw) = self.parse_dim_opt(full, kwargs, 1)?;
                if has {
                    if let (Some(sh), Some(d)) = (rs, raw) {
                        self.norm_dim_check(sh, d)?;
                    }
                }
                return Ok(());
            }
            "broadcast_to" => {
                let arg = self.method_arg(full, 1, "broadcast_to")?;
                let target = self.as_shape(arg, "shape")?;
                if let (Some(sh), Some(t)) = (rs, target) {
                    match broadcast_shape2(sh, &t) {
                        None => {
                            return Err(format!(
                                "shape error: operands could not be broadcast together with shapes {} and {}",
                                shape_str(sh),
                                shape_str(&t)
                            ))
                        }
                        Some(out) => {
                            if out.len() != t.len() || out != t {
                                return Err(format!(
                                    "shape error: cannot broadcast shape {} to {}",
                                    shape_str(sh),
                                    shape_str(&t)
                                ));
                            }
                        }
                    }
                    if t.len() < sh.len() {
                        return Err(format!(
                            "shape error: cannot broadcast shape {} to lower-rank {}",
                            shape_str(sh),
                            shape_str(&t)
                        ));
                    }
                }
                return Ok(());
            }
            "contiguous" | "clone" | "copy" | "detach" => return Ok(()),
            "cast" => {
                let arg = self.method_arg(full, 1, "cast")?;
                self.dtype_strict(arg)?;
                return Ok(());
            }
            "to" => {
                let arg = self.method_arg(full, 1, "to")?;
                if let Some(s) = const_str(self.f, arg) {
                    if DType::from_name(&s).is_some() {
                        if let Some(dev) = full.get(2) {
                            device_check(self.f, *dev)?;
                        }
                        return Ok(());
                    }
                    device_check(self.f, arg)?;
                    return Ok(());
                }
                if let Some(tn) = self.vtype(arg) {
                    if tn != "str" {
                        return Err(format!(
                            "to() expects a dtype or device string, got '{}'",
                            tn
                        ));
                    }
                }
                return Ok(());
            }
            "float" | "double" | "half" | "bfloat16" | "long" | "int" | "bool" | "cpu" => {
                return Ok(())
            }
            "cuda" => {
                let mut idx: Option<i64> = Some(0);
                if full.len() >= 2 && !const_none(self.f, full[1]) {
                    idx = self.usize_v(full[1], "device index")?;
                }
                if let Some(i) = idx {
                    return Err(format!(
                        "unsupported device: cuda:{} requested, but this build has no CUDA backend; nothing was moved silently to the CPU",
                        i
                    ));
                }
                return Ok(());
            }
            "to_device" => {
                let arg = self.method_arg(full, 1, "to_device")?;
                device_check(self.f, arg)?;
                return Ok(());
            }
            "item" => {
                if let Some(sh) = rs {
                    if let Some(n) = shape_numel(sh) {
                        if n != 1 {
                            return Err(format!(
                                "item() requires a single-element tensor, got {} elements",
                                n
                            ));
                        }
                    }
                }
                return Ok(());
            }
            "tolist" => return Ok(()),
            "fill" | "fill_" => {
                let arg = self.method_arg(full, 1, name)?;
                self.number_v(arg, "value")?;
                return Ok(());
            }
            "numel" | "dim" | "ndim" | "is_contiguous" | "is_leaf" | "op" => return Ok(()),
            "size" => {
                if full.len() >= 2 && !const_none(self.f, full[1]) {
                    let d = self.int_v(full[1], "dim")?;
                    if let (Some(sh), Some(raw)) = (rs, d) {
                        self.norm_dim_check(sh, raw)?;
                    }
                }
                return Ok(());
            }
            "backward" => {
                return Err("Tensor is a plain data tensor and does not track gradients; wrap it in a Var (nyx_ai.var(...) or nyx_ai.tensor(..., requires_grad=True))".to_string())
            }
            "backward_from" => return Err("backward_from requires a Var".to_string()),
            "zero_grad" | "retain_grad" => return Ok(()),
            "set_requires_grad" => return Err("set_requires_grad requires a Var".to_string()),
            "requires_grad_" => {
                return Err("requires_grad_ requires autograd (Var), which is not available in the AOT runtime".to_string())
            }
            "set_data" => return Err("set_data requires a Var".to_string()),
            "accumulate_grad" => return Err("accumulate_grad requires a Var".to_string()),
            "set_grad" => return Err("set_grad requires a Var".to_string()),
            "add" | "sub" | "mul" | "div" | "pow" | "maximum" | "minimum" => {
                let code = match name {
                    "add" => 0u8,
                    "sub" => 1,
                    "mul" => 2,
                    "div" => 3,
                    "pow" => 4,
                    "maximum" => 5,
                    _ => 6,
                };
                let arg = self.method_arg(full, 1, name)?;
                return self.validate_bin_values(code, full[0], arg);
            }
            "matmul" => {
                let arg = self.method_arg(full, 1, "matmul")?;
                return self.validate_matmul_recv(recv, arg, false);
            }
            "dot" => {
                let arg = self.method_arg(full, 1, "dot")?;
                self.value_to_tensor(arg)?;
                return self.validate_dot_values(shape.clone(), arg);
            }
            "eq" | "equal" | "ne" | "lt" | "le" | "gt" | "ge" => {
                let arg = self.method_arg(full, 1, name)?;
                self.value_to_tensor(arg)?;
                if let (Some(sa), Some(sb)) = (shape.clone(), self.converted_shape(arg)) {
                    self.check_broadcast(&sa, &sb)?;
                }
                return Ok(());
            }
            "allclose" => {
                let arg = self.method_arg(full, 1, "allclose")?;
                self.value_to_tensor(arg)?;
                if let Some(v) = self.opt_present(full, kwargs, 2, "rtol") {
                    self.number_v(v, "rtol")?;
                }
                if let Some(v) = self.opt_present(full, kwargs, 3, "atol") {
                    self.number_v(v, "atol")?;
                }
                if let (Some(sa), Some(sb)) = (shape.clone(), self.converted_shape(arg)) {
                    self.check_broadcast(&sa, &sb)?;
                }
                return Ok(());
            }
            "max_abs_diff" => {
                let arg = self.method_arg(full, 1, "max_abs_diff")?;
                self.value_to_tensor(arg)?;
                if let (Some(sa), Some(sb)) = (shape.clone(), self.converted_shape(arg)) {
                    self.check_broadcast(&sa, &sb)?;
                }
                return Ok(());
            }
            "norm" => return Ok(()),
            "argmax" | "argmin" => {
                let (has, raw) = self.parse_dim_opt(full, kwargs, 1)?;
                if has {
                    if let (Some(sh), Some(d)) = (rs, raw) {
                        self.norm_dim_check(sh, d)?;
                    }
                }
                return Ok(());
            }
            "sum" | "mean" | "max" | "min" => {
                let (has, raw) = self.parse_dim_opt(full, kwargs, 1)?;
                self.parse_keepdim_checked(full, kwargs)?;
                if has {
                    if let (Some(sh), Some(d)) = (rs, raw) {
                        self.norm_dim_check(sh, d)?;
                    }
                }
                return Ok(());
            }
            "neg" | "abs" | "sqrt" | "exp" | "log" | "relu" | "sigmoid" | "tanh"
            | "silu" | "gelu" | "gelu_tanh" => return Ok(()),
            "leaky_relu" => {
                if let Some(v) = self.opt_present(full, kwargs, 1, "negative_slope") {
                    self.number_v(v, "negative_slope")?;
                }
                return Ok(());
            }
            "clamp" => {
                if let Some(v) = full.get(1).copied().or_else(|| kw(kwargs, "min")) {
                    if !const_none(self.f, v) {
                        self.number_v(v, "min")?;
                    }
                }
                if let Some(v) = full.get(2).copied().or_else(|| kw(kwargs, "max")) {
                    if !const_none(self.f, v) {
                        self.number_v(v, "max")?;
                    }
                }
                return Ok(());
            }
            "softmax" | "log_softmax" => {
                let (has, raw) = self.parse_dim_opt(full, kwargs, 1)?;
                let dim_val = if !has {
                    Some(-1)
                } else {
                    raw
                };
                if let (Some(sh), Some(mut d)) = (rs, dim_val) {
                    let nd = sh.len() as i64;
                    if d < 0 {
                        d += nd;
                    }
                    if d < 0 || d >= nd {
                        return Err(format!("dim {} out of range", d));
                    }
                }
                return Ok(());
            }
            "split" => {
                let spec = self.method_arg(full, 1, "split")?;
                let (has, raw) = self.parse_dim_opt(full, kwargs, 2)?;
                let dim = match rs {
                    Some(sh) => {
                        if has {
                            match raw {
                                Some(d) => Some(self.norm_dim_check(sh, d)?),
                                None => None,
                            }
                        } else {
                            Some(self.norm_dim_check(sh, 0)?)
                        }
                    }
                    None => None,
                };
                let dim_len = match (rs, dim) {
                    (Some(sh), Some(d)) => Some(sh[d as usize]),
                    _ => None,
                };
                if let Some((_, elems)) = make_list(self.f, spec) {
                    let mut all = true;
                    let mut total: i64 = 0;
                    for e in elems {
                        match self.usize_v(e, "split sizes")? {
                            Some(x) => {
                                total = total.wrapping_add(x);
                            }
                            None => all = false,
                        }
                    }
                    if all {
                        if let Some(dl) = dim_len {
                            if total != dl {
                                return Err(format!(
                                    "split sizes sum to {} but dimension has size {}",
                                    total, dl
                                ));
                            }
                        }
                    }
                    return Ok(());
                }
                let rid = resolve_copy(self.f, spec);
                if let Some(InstKind::ConstInt(n)) = self.f.insts.get(&rid) {
                    let n = *n;
                    if n <= 0 {
                        return Err("split size must be positive".to_string());
                    }
                    if let Some(dl) = dim_len {
                        if dl % n != 0 {
                            return Err(format!(
                                "dimension of size {} cannot be split into {} equal chunks",
                                dl, n
                            ));
                        }
                    }
                    return Ok(());
                }
                if let Some(InstKind::ConstBigInt(_)) = self.f.insts.get(&rid) {
                    return Ok(());
                }
                match self.vtype(spec) {
                    Some("int") | Some("list") | Some("tuple") | None => return Ok(()),
                    Some(tn) => {
                        return Err(format!(
                            "split expects an int or list of sizes, got '{}'",
                            tn
                        ))
                    }
                }
            }
            _ => {}
        }
        Err(format!("native tensor has no method '{}'", name))
    }

    fn converted_dtype(&self, v: ValueId) -> Option<DType> {
        match self.vals.get(v) {
            Some(AVal::Tensor { dtype, .. }) => *dtype,
            _ => dtype_of(&as_tensor_operand(self.f, self.uses, self.vals, Some(v))),
        }
    }

    fn validate_concat_stack(
        &self,
        name: &str,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
    ) -> Result<(), String> {
        let is_stack = name == "stack";
        let disp = if is_stack { "stack" } else { "concat" };
        let mut has_dim = false;
        let mut dim_raw: Option<ValueId> = None;
        if let Some(v) = kw(kwargs, "dim") {
            has_dim = true;
            dim_raw = Some(v);
        } else if let Some(v) = kw(kwargs, "axis") {
            has_dim = true;
            dim_raw = Some(v);
        }
        if args.is_empty() {
            return Err(format!("{}() requires at least one tensor", disp));
        }
        let first = args[0];
        let mut items: Vec<ValueId>;
        let mut allow_extract = false;
        match self.is_list_val(first) {
            Some(true) => {
                if let Some((_, elems)) = make_list(self.f, first) {
                    if !elems.is_empty() && elems.iter().all(|&e| self.is_tensor(e)) {
                        items = elems;
                        if !has_dim && args.len() >= 2 {
                            dim_raw = Some(args[1]);
                            has_dim = true;
                        }
                    } else if elems.is_empty()
                        || elems
                            .iter()
                            .any(|&e| matches!(self.vals.get(e), Some(AVal::NotTensor)))
                    {
                        items = args.to_vec();
                    } else {
                        if has_dim {
                            if let Some(v) = dim_raw {
                                if !const_none(self.f, v) {
                                    self.int_v(v, "dim")?;
                                }
                            }
                        }
                        return Ok(());
                    }
                } else {
                    if has_dim {
                        if let Some(v) = dim_raw {
                            if !const_none(self.f, v) {
                                self.int_v(v, "dim")?;
                            }
                        }
                    }
                    return Ok(());
                }
            }
            Some(false) => {
                items = args.to_vec();
                allow_extract = true;
            }
            None => {
                if has_dim {
                    if let Some(v) = dim_raw {
                        if !const_none(self.f, v) {
                            self.int_v(v, "dim")?;
                        }
                    }
                }
                return Ok(());
            }
        }
        let mut nitems = items.len();
        if allow_extract && !has_dim && nitems >= 2 {
            let last = items[nitems - 1];
            let sc = self.scalar_class(last);
            let all_prior = items[..nitems - 1].iter().all(|&e| self.is_tensor(e));
            match (sc, all_prior) {
                (Some(true), true) => {
                    dim_raw = Some(last);
                    has_dim = true;
                    nitems -= 1;
                }
                (None, true) => return Ok(()),
                _ => {}
            }
        }
        if nitems == 0 {
            return Err(format!("{}() requires at least one tensor", disp));
        }
        let mut axis: Option<i64> = Some(0);
        if has_dim {
            if let Some(v) = dim_raw {
                if !const_none(self.f, v) {
                    axis = self.int_v(v, "dim")?;
                }
            }
        }
        for &it in &items[..nitems] {
            self.value_to_tensor(it)?;
        }
        if let Some(ax_raw) = axis {
            let shapes: Option<Vec<Vec<i64>>> = items[..nitems]
                .iter()
                .map(|&it| self.converted_shape(it))
                .collect();
            if let Some(shapes) = shapes {
                if is_stack {
                    let out_ndim = shapes[0].len() + 1;
                    let ax = if ax_raw < 0 {
                        ax_raw + out_ndim as i64
                    } else {
                        ax_raw
                    };
                    if ax < 0 || ax >= out_ndim as i64 {
                        return Err(format!(
                            "stack axis {} out of range for output rank {}",
                            ax_raw, out_ndim
                        ));
                    }
                    let mut expanded: Vec<Vec<i64>> = Vec::new();
                    for s in &shapes {
                        if ax > s.len() as i64 {
                            return Err(format!(
                                "unsqueeze dim {} out of range for rank {}",
                                ax,
                                s.len()
                            ));
                        }
                        let mut e = s.clone();
                        e.insert(ax as usize, 1);
                        expanded.push(e);
                    }
                    let first = &expanded[0];
                    for cur in expanded.iter().skip(1) {
                        if cur.len() != first.len() {
                            return Err(format!(
                                "concat rank mismatch: {} vs {}",
                                shape_str(first),
                                shape_str(cur)
                            ));
                        }
                        for d in 0..first.len() {
                            if d != ax as usize && cur[d] != first[d] {
                                return Err(format!(
                                    "concat shapes {} and {} differ outside axis {}",
                                    shape_str(first),
                                    shape_str(cur),
                                    ax
                                ));
                            }
                        }
                    }
                } else {
                    let ndim = shapes[0].len();
                    if ndim == 0 {
                        return Err("concat cannot join scalars; use stack".to_string());
                    }
                    let ax = if ax_raw < 0 {
                        ax_raw + ndim as i64
                    } else {
                        ax_raw
                    };
                    if ax < 0 || ax >= ndim as i64 {
                        return Err(format!(
                            "concat axis {} out of range for rank {}",
                            ax_raw, ndim
                        ));
                    }
                    let first = &shapes[0];
                    for cur in shapes.iter().skip(1) {
                        if cur.len() != first.len() {
                            return Err(format!(
                                "concat rank mismatch: {} vs {}",
                                shape_str(first),
                                shape_str(cur)
                            ));
                        }
                        for d in 0..first.len() {
                            if d != ax as usize && cur[d] != first[d] {
                                return Err(format!(
                                    "concat shapes {} and {} differ outside axis {}",
                                    shape_str(first),
                                    shape_str(cur),
                                    ax
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_embedding_indices(&self, v: ValueId, vocab: i64) -> Result<bool, String> {
        if let Some((_, elems)) = make_list(self.f, v) {
            for e in elems {
                if !self.validate_embedding_indices(e, vocab)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let rid = resolve_copy(self.f, v);
        let id = match self.f.insts.get(&rid) {
            Some(InstKind::ConstInt(i)) => Some(*i),
            Some(InstKind::ConstBool(b)) => Some(if *b { 1 } else { 0 }),
            Some(InstKind::ConstFloat(x)) => {
                if x.is_finite() && *x >= (i64::MIN as f64) && *x <= (i64::MAX as f64) {
                    Some(*x as i64)
                } else {
                    return Ok(false);
                }
            }
            Some(InstKind::ConstBigInt(_)) => return Ok(false),
            _ => {
                match self.vtype(v) {
                    Some("int") | Some("bool") | Some("float") => return Ok(false),
                    _ => {}
                }
                return Ok(false);
            }
        };
        match id {
            Some(i) => {
                if i < 0 || i >= vocab {
                    return Err(format!(
                        "embedding index {} out of range for vocab size {}",
                        i, vocab
                    ));
                }
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn validate_ai_call(
        &self,
        name: &str,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
    ) -> Result<(), String> {
        match name {
            "tensor" | "Tensor" => {
                let data = self.fneed_v(args, kwargs, 0, "data", "Tensor")?;
                if let Some(dv) = fopt(args, kwargs, 1, "dtype") {
                    if !const_none(self.f, dv) {
                        self.dtype_strict(dv)?;
                    }
                }
                self.value_to_tensor(data)?;
                if let Some(dev) = kw(kwargs, "device") {
                    if !const_none(self.f, dev) {
                        device_check(self.f, dev)?;
                    }
                }
                if let Some(rg) = kw(kwargs, "requires_grad") {
                    if self.bool_v(rg, "requires_grad")? == Some(true) {
                        return Err("requires_grad=True is not supported in AOT-compiled nyx_ai code (autograd is interpreter-only)".to_string());
                    }
                }
                Ok(())
            }
            "var" | "Var" => Err(format!(
                "{}() is not supported in AOT-compiled nyx_ai code (autograd is interpreter-only)",
                name
            )),
            "zeros" | "ones" | "randn" | "rand" => {
                self.shape_arg_fn(name, args, kwargs)?;
                let dt = self.kw_dtype(kwargs, Some(DType::F32))?;
                if name == "randn" || name == "rand" {
                    if let Some(sv) = kw(kwargs, "seed") {
                        if !const_none(self.f, sv) {
                            self.usize_v(sv, "seed")?;
                        }
                    }
                    if let Some(dt) = dt {
                        if !is_float_dt(dt) {
                            return Err(format!("{} requires a floating-point dtype", name));
                        }
                    }
                }
                if let Some(dev) = kw(kwargs, "device") {
                    if !const_none(self.f, dev) {
                        device_check(self.f, dev)?;
                    }
                }
                Ok(())
            }
            "full" => {
                let first_list = if !args.is_empty() {
                    self.is_list_val(args[0])
                } else {
                    Some(false)
                };
                if first_list == Some(true) && args.len() >= 2 {
                    self.as_shape(args[0], "shape")?;
                    self.number_v(args[1], "fill_value")?;
                } else if first_list.is_none() && args.len() >= 2 {
                    return Ok(());
                } else if let Some(fv) = kw(kwargs, "fill_value").or_else(|| kw(kwargs, "value")) {
                    self.shape_arg_fn("full", args, kwargs)?;
                    self.number_v(fv, "fill_value")?;
                } else if args.len() >= 2 {
                    let fill = args[args.len() - 1];
                    self.number_v(fill, "fill_value")?;
                    let cnt = args.len() - 1;
                    if cnt == 1 && first_list == Some(true) {
                        self.as_shape(args[0], "shape")?;
                    } else {
                        if cnt > MAX_DIMS {
                            return Err(format!(
                                "tensor rank {} exceeds the maximum of {}",
                                cnt, MAX_DIMS
                            ));
                        }
                        for &a in &args[..cnt] {
                            self.usize_v(a, "shape")?;
                        }
                    }
                } else {
                    return Err("full() expects a shape and a fill value".to_string());
                }
                self.kw_dtype(kwargs, Some(DType::F32))?;
                if let Some(dev) = kw(kwargs, "device") {
                    if !const_none(self.f, dev) {
                        device_check(self.f, dev)?;
                    }
                }
                Ok(())
            }
            "zeros_like" | "ones_like" | "full_like" => {
                let xv = self.arg0_v(name, args, kwargs)?;
                self.require_tensor_like(xv, "input")?;
                let def_dt = self.converted_dtype(xv);
                self.kw_dtype(kwargs, def_dt)?;
                if name == "full_like" {
                    if let Some(v) = fopt(args, kwargs, 1, "fill_value") {
                        if !const_none(self.f, v) {
                            self.number_v(v, "fill_value")?;
                        }
                    }
                }
                if let Some(dev) = kw(kwargs, "device") {
                    if !const_none(self.f, dev) {
                        device_check(self.f, dev)?;
                    }
                }
                Ok(())
            }
            "arange" => {
                let mut step_src: Option<ValueId> = None;
                if args.is_empty() && kw(kwargs, "start").is_none() {
                    if let Some(sv) = kw(kwargs, "start") {
                        self.number_v(sv, "start")?;
                    }
                    let end = kw(kwargs, "end")
                        .ok_or_else(|| "arange() missing required argument: 'end'".to_string())?;
                    self.number_v(end, "end")?;
                    step_src = kw(kwargs, "step");
                } else {
                    let start = if !args.is_empty() {
                        args[0]
                    } else {
                        kw(kwargs, "start").unwrap()
                    };
                    self.number_v(start, "start")?;
                    let end = if args.len() > 1 {
                        args[1]
                    } else {
                        kw(kwargs, "end").ok_or_else(|| {
                            "arange() missing required argument: 'end'".to_string()
                        })?
                    };
                    self.number_v(end, "end")?;
                    let raw_step = if args.len() > 2 {
                        Some(args[2])
                    } else {
                        kw(kwargs, "step")
                    };
                    step_src = match raw_step {
                        Some(v) if !const_none(self.f, v) => Some(v),
                        _ => kw(kwargs, "step"),
                    };
                }
                let mut step_const: Option<f64> = None;
                if let Some(sv) = step_src {
                    step_const = self.number_v(sv, "step")?;
                }
                self.kw_dtype(kwargs, None)?;
                if let Some(st) = step_const {
                    if st == 0.0 || st.is_nan() {
                        return Err("arange step must be non-zero".to_string());
                    }
                }
                Ok(())
            }
            "eye" => {
                let nv = self.fneed_v(args, kwargs, 0, "n", "eye")?;
                self.usize_v(nv, "n")?;
                if let Some(mv) = fopt(args, kwargs, 1, "m") {
                    if !const_none(self.f, mv) {
                        self.usize_v(mv, "m")?;
                    }
                }
                self.kw_dtype(kwargs, Some(DType::F32))?;
                Ok(())
            }
            "manual_seed" | "set_default_seed" => {
                let sv = self.fneed_v(args, kwargs, 0, "seed", name)?;
                self.usize_v(sv, "seed")?;
                Ok(())
            }
            "default_seed" => Ok(()),
            "add" | "sub" | "mul" | "div" | "pow" | "maximum" | "minimum" => {
                let a = self.fneed_v(args, kwargs, 0, "a", name)?;
                let b = self.fneed_v(args, kwargs, 1, "b", name)?;
                let code = match name {
                    "add" => 0u8,
                    "sub" => 1,
                    "mul" => 2,
                    "div" => 3,
                    "pow" => 4,
                    "maximum" => 5,
                    _ => 6,
                };
                self.validate_bin_values(code, a, b)
            }
            "matmul" => {
                let a = self.fneed_v(args, kwargs, 0, "a", "matmul")?;
                let b = self.fneed_v(args, kwargs, 1, "b", "matmul")?;
                self.validate_strict_matmul(a, b)
            }
            "dot" => {
                let a = self.fneed_v(args, kwargs, 0, "a", "dot")?;
                let b = self.fneed_v(args, kwargs, 1, "b", "dot")?;
                self.require_tensor_like(a, "a")?;
                self.require_tensor_like(b, "b")?;
                self.validate_dot_values(self.converted_shape(a), b)
            }
            "neg" | "abs" | "sqrt" | "exp" | "log" | "relu" | "sigmoid" | "tanh" | "silu" => {
                let xv = self.arg0_v(name, args, kwargs)?;
                self.require_tensor_like(xv, name)
            }
            "leaky_relu" => {
                let xv = self.arg0_v("leaky_relu", args, kwargs)?;
                if let Some(sv) = fopt(args, kwargs, 1, "negative_slope") {
                    self.number_v(sv, "negative_slope")?;
                }
                self.require_tensor_like(xv, "leaky_relu")
            }
            "gelu" => {
                let xv = self.arg0_v("gelu", args, kwargs)?;
                if let Some(av) = fopt(args, kwargs, 1, "approximate") {
                    if !const_none(self.f, av) {
                        if const_bool(self.f, av).is_none() && const_str(self.f, av).is_none() {
                            if let Some(tn) = self.vtype(av) {
                                if tn != "bool" && tn != "str" {
                                    return Err(format!(
                                        "approximate must be a bool, got '{}'",
                                        tn
                                    ));
                                }
                            }
                        }
                    }
                }
                self.require_tensor_like(xv, "gelu")
            }
            "softmax" | "log_softmax" | "clamp" | "argmax" | "argmin" | "reshape" | "flatten"
            | "squeeze" | "broadcast_to" | "slice" | "narrow" | "select" | "split"
            | "contiguous" | "clone" | "sum" | "mean" | "max" | "min" => {
                let xv = self.arg0_v(name, args, kwargs)?;
                let recv_av = self.converted_recv(xv)?;
                let mut full = Vec::with_capacity(args.len().max(1));
                full.push(xv);
                if !args.is_empty() {
                    full.extend_from_slice(&args[1..]);
                }
                self.validate_method_inner(&recv_av, name, &full, kwargs)
            }
            "cast" => {
                let xv = self.arg0_v("cast", args, kwargs)?;
                self.converted_recv(xv)?;
                let dv = fopt(args, kwargs, 1, "dtype")
                    .ok_or_else(|| "cast() missing required argument: 'dtype'".to_string())?;
                self.dtype_strict(dv)?;
                Ok(())
            }
            "transpose" => {
                let xv = self.arg0_v("transpose", args, kwargs)?;
                let recv_av = self.converted_recv(xv)?;
                let d0 = fopt(args, kwargs, 1, "dim0")
                    .or_else(|| kw(kwargs, "d0"))
                    .ok_or_else(|| "transpose() missing required argument: 'dim0'".to_string())?;
                let d1 = fopt(args, kwargs, 2, "dim1")
                    .or_else(|| kw(kwargs, "d1"))
                    .ok_or_else(|| "transpose() missing required argument: 'dim1'".to_string())?;
                let sh = shape_of(&recv_av);
                let r0 = self.int_v(d0, "dim0")?;
                if let (Some(sh), Some(raw)) = (sh.as_deref(), r0) {
                    self.norm_dim_check(sh, raw)?;
                }
                let r1 = self.int_v(d1, "dim1")?;
                if let (Some(sh), Some(raw)) = (sh.as_deref(), r1) {
                    self.norm_dim_check(sh, raw)?;
                }
                Ok(())
            }
            "permute" => {
                let xv = self.arg0_v("permute", args, kwargs)?;
                let recv_av = self.converted_recv(xv)?;
                let axes = if args.len() == 2 {
                    self.usize_list_v(args[1], "axes")?
                } else if let Some(kv) = kw(kwargs, "axes").or_else(|| kw(kwargs, "dims")) {
                    self.usize_list_v(kv, "axes")?
                } else {
                    let mut out = Vec::new();
                    let mut all = true;
                    for &a in args.iter().skip(1) {
                        match self.usize_v(a, "axes")? {
                            Some(x) => out.push(x),
                            None => all = false,
                        }
                    }
                    if all {
                        Some(out)
                    } else {
                        None
                    }
                };
                if let (Some(sh), Some(ax)) = (shape_of(&recv_av), axes) {
                    if ax.len() != sh.len() {
                        return Err(format!("permute needs {} axes, got {}", sh.len(), ax.len()));
                    }
                    let mut seen = vec![false; sh.len()];
                    for &a in &ax {
                        if a < 0 || a as usize >= sh.len() || seen[a as usize] {
                            return Err(format!(
                                "invalid permutation {} for rank {}",
                                shape_str(&ax),
                                sh.len()
                            ));
                        }
                        seen[a as usize] = true;
                    }
                }
                Ok(())
            }
            "unsqueeze" => {
                let xv = self.arg0_v("unsqueeze", args, kwargs)?;
                let recv_av = self.converted_recv(xv)?;
                let dv = self.fneed_v(args, kwargs, 1, "dim", "unsqueeze")?;
                let raw = self.int_v(dv, "dim")?;
                if let (Some(sh), Some(d)) = (shape_of(&recv_av), raw) {
                    self.norm_dim_ndim(sh.len() as i64 + 1, d)?;
                }
                Ok(())
            }
            "t" => {
                let xv = self.arg0_v("t", args, kwargs)?;
                let recv_av = self.converted_recv(xv)?;
                if let Some(sh) = shape_of(&recv_av) {
                    if sh.len() != 2 {
                        return Err(format!(
                            "T requires a 2-D tensor, got shape {}",
                            shape_str(&sh)
                        ));
                    }
                }
                Ok(())
            }
            "to_device" => {
                let xv = self.arg0_v("to_device", args, kwargs)?;
                self.converted_recv(xv)?;
                let dv = self.fneed_v(args, kwargs, 1, "device", "to_device")?;
                device_check(self.f, dv)
            }
            "concat" | "cat" | "stack" => self.validate_concat_stack(name, args, kwargs),
            "embedding" => {
                let wv = self.fneed_v(args, kwargs, 0, "weight", "embedding")?;
                let iv = self.fneed_v(args, kwargs, 1, "indices", "embedding")?;
                self.value_to_tensor(iv)?;
                self.require_tensor_like(wv, "weight")?;
                if let Some(ws) = self.converted_shape(wv) {
                    if ws.len() < 2 {
                        return Err(format!(
                            "embedding weight must be at least 2-D, got {}",
                            shape_str(&ws)
                        ));
                    }
                    if let Some(is) = self.converted_shape(iv) {
                        let outnd = is.len() + ws.len() - 1;
                        if outnd > MAX_DIMS {
                            return Err(format!(
                                "tensor rank {} exceeds the maximum of {}",
                                outnd, MAX_DIMS
                            ));
                        }
                    }
                    let _ = self.validate_embedding_indices(iv, ws[0])?;
                }
                Ok(())
            }
            "layer_norm" => {
                let xv = self.fneed_v(args, kwargs, 0, "input", "layer_norm")?;
                let nsv = self.fneed_v(args, kwargs, 1, "normalized_shape", "layer_norm")?;
                let ns = self.as_shape(nsv, "normalized_shape")?;
                if let Some(ev) = fopt(args, kwargs, 4, "eps") {
                    if !const_none(self.f, ev) {
                        self.number_v(ev, "eps")?;
                    }
                }
                let wv = fopt(args, kwargs, 2, "weight").filter(|&v| !const_none(self.f, v));
                let bv = fopt(args, kwargs, 3, "bias").filter(|&v| !const_none(self.f, v));
                self.require_tensor_like(xv, "input")?;
                if let Some(v) = wv {
                    self.require_tensor_like(v, "weight")?;
                }
                if let Some(v) = bv {
                    self.require_tensor_like(v, "bias")?;
                }
                let xs = self.converted_shape(xv);
                if let (Some(sh), Some(ns)) = (xs.as_ref(), ns.as_ref()) {
                    if ns.is_empty() || ns.len() > sh.len() {
                        return Err(format!(
                            "layer_norm normalized_shape {} incompatible with input {}",
                            shape_str(ns),
                            shape_str(sh)
                        ));
                    }
                    let lead = sh.len() - ns.len();
                    if sh[lead..] != ns[..] {
                        return Err(format!(
                            "layer_norm input tail {} does not match normalized_shape {}",
                            shape_str(&sh[lead..]),
                            shape_str(ns)
                        ));
                    }
                    let mut group: i64 = 1;
                    for &d in ns {
                        group = group.wrapping_mul(d);
                    }
                    if group == 0 {
                        return Err("layer_norm over zero-sized dimension".to_string());
                    }
                    let zero_numel = shape_numel(sh).map_or(false, |n| n == 0);
                    let dt = self.converted_dtype(xv);
                    let skip_wb = zero_numel && (dt.is_none() || dt == Some(DType::F32));
                    if !skip_wb {
                        if let Some(v) = wv {
                            if let Some(wn) =
                                self.converted_shape(v).as_deref().and_then(shape_numel)
                            {
                                if wn != group {
                                    return Err(format!(
                                        "layer_norm weight has {} elements, expected {}",
                                        wn, group
                                    ));
                                }
                            }
                        }
                        if let Some(v) = bv {
                            if let Some(bn) =
                                self.converted_shape(v).as_deref().and_then(shape_numel)
                            {
                                if bn != group {
                                    return Err(format!(
                                        "layer_norm bias has {} elements, expected {}",
                                        bn, group
                                    ));
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            "rms_norm" => {
                let xv = self.fneed_v(args, kwargs, 0, "input", "rms_norm")?;
                let nsv = self.fneed_v(args, kwargs, 1, "normalized_shape", "rms_norm")?;
                let ns = self.as_shape(nsv, "normalized_shape")?;
                if let Some(ev) = fopt(args, kwargs, 3, "eps") {
                    if !const_none(self.f, ev) {
                        self.number_v(ev, "eps")?;
                    }
                }
                let wv = fopt(args, kwargs, 2, "weight").filter(|&v| !const_none(self.f, v));
                self.require_tensor_like(xv, "input")?;
                if let Some(v) = wv {
                    self.require_tensor_like(v, "weight")?;
                }
                let xs = self.converted_shape(xv);
                if let (Some(sh), Some(ns)) = (xs.as_ref(), ns.as_ref()) {
                    if ns.is_empty() || ns.len() > sh.len() {
                        return Err(format!(
                            "rms_norm normalized_shape {} incompatible with input {}",
                            shape_str(ns),
                            shape_str(sh)
                        ));
                    }
                    let lead = sh.len() - ns.len();
                    if sh[lead..] != ns[..] {
                        return Err(format!(
                            "rms_norm input tail {} does not match {}",
                            shape_str(&sh[lead..]),
                            shape_str(ns)
                        ));
                    }
                    let mut group: i64 = 1;
                    for &d in ns {
                        group = group.wrapping_mul(d);
                    }
                    if group == 0 {
                        return Err("rms_norm over zero-sized dimension".to_string());
                    }
                    let zero_numel = shape_numel(sh).map_or(false, |n| n == 0);
                    let dt = self.converted_dtype(xv);
                    let skip_w = zero_numel && (dt.is_none() || dt == Some(DType::F32));
                    if !skip_w {
                        if let Some(v) = wv {
                            if let Some(wn) =
                                self.converted_shape(v).as_deref().and_then(shape_numel)
                            {
                                if wn != group {
                                    return Err(format!(
                                        "rms_norm weight has {} elements, expected {}",
                                        wn, group
                                    ));
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            "batch_norm" => {
                let xv = self.fneed_v(args, kwargs, 0, "input", "batch_norm")?;
                let wv = fopt(args, kwargs, 1, "weight").filter(|&v| !const_none(self.f, v));
                let bv = fopt(args, kwargs, 2, "bias").filter(|&v| !const_none(self.f, v));
                let rmv = fopt(args, kwargs, 3, "running_mean").filter(|&v| !const_none(self.f, v));
                let rvv = fopt(args, kwargs, 4, "running_var").filter(|&v| !const_none(self.f, v));
                let mut training: Option<bool> = None;
                if let Some(tv) = fopt(args, kwargs, 5, "training") {
                    if !const_none(self.f, tv) {
                        training = self.bool_v(tv, "training")?;
                    }
                }
                if let Some(mv) = fopt(args, kwargs, 6, "momentum") {
                    if !const_none(self.f, mv) {
                        self.number_v(mv, "momentum")?;
                    }
                }
                if let Some(ev) = fopt(args, kwargs, 7, "eps") {
                    if !const_none(self.f, ev) {
                        self.number_v(ev, "eps")?;
                    }
                }
                if let Some(v) = rmv {
                    self.require_tensor_like(v, "running_mean")?;
                }
                if let Some(v) = rvv {
                    self.require_tensor_like(v, "running_var")?;
                }
                self.require_tensor_like(xv, "input")?;
                if let Some(v) = wv {
                    self.require_tensor_like(v, "weight")?;
                }
                if let Some(v) = bv {
                    self.require_tensor_like(v, "bias")?;
                }
                if let Some(sh) = self.converted_shape(xv) {
                    if sh.len() < 2 {
                        return Err("batch_norm expects at least 2-D input [N, C, ...]".to_string());
                    }
                    let c = sh[1];
                    let mut spatial: i64 = 1;
                    for &d in &sh[2..] {
                        spatial = spatial.wrapping_mul(d);
                    }
                    if sh[0].wrapping_mul(spatial) == 0 {
                        return Err("batch_norm over empty batch".to_string());
                    }
                    if training == Some(false) {
                        let rm = rmv
                            .ok_or_else(|| "batch_norm eval mode needs running_mean".to_string())?;
                        let rv = rvv
                            .ok_or_else(|| "batch_norm eval mode needs running_var".to_string())?;
                        let rmn = self.converted_shape(rm).as_deref().and_then(shape_numel);
                        let rvn = self.converted_shape(rv).as_deref().and_then(shape_numel);
                        if let (Some(a), Some(b)) = (rmn, rvn) {
                            if a != c || b != c {
                                return Err(format!(
                                    "batch_norm running stats length {} / {} != channels {}",
                                    a, b, c
                                ));
                            }
                        }
                    }
                    if training != Some(false) {
                        if let Some(w) = wv {
                            if let Some(wn) =
                                self.converted_shape(w).as_deref().and_then(shape_numel)
                            {
                                if wn != c {
                                    return Err(format!(
                                        "batch_norm weight length {} != channels {}",
                                        wn, c
                                    ));
                                }
                            }
                        }
                        if let Some(b) = bv {
                            if let Some(bn) =
                                self.converted_shape(b).as_deref().and_then(shape_numel)
                            {
                                if bn != c {
                                    return Err(format!(
                                        "batch_norm bias length {} != channels {}",
                                        bn, c
                                    ));
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            "conv2d" => {
                let xv = self.fneed_v(args, kwargs, 0, "input", "conv2d")?;
                let wv = self.fneed_v(args, kwargs, 1, "weight", "conv2d")?;
                let bv = fopt(args, kwargs, 2, "bias").filter(|&v| !const_none(self.f, v));
                let stride = self.pair_opt_v(args, kwargs, 3, "stride", (1, 1))?;
                let padding = self.pair_opt_v(args, kwargs, 4, "padding", (0, 0))?;
                let dilation = self.pair_opt_v(args, kwargs, 5, "dilation", (1, 1))?;
                let mut groups: Option<i64> = Some(1);
                if let Some(gv) = fopt(args, kwargs, 6, "groups") {
                    if !const_none(self.f, gv) {
                        groups = self.usize_v(gv, "groups")?;
                    }
                }
                self.require_tensor_like(xv, "input")?;
                self.require_tensor_like(wv, "weight")?;
                if let Some(v) = bv {
                    self.require_tensor_like(v, "bias")?;
                }
                let xs = self.converted_shape(xv);
                let ws = self.converted_shape(wv);
                if let (Some(xs), Some(ws)) = (xs.as_ref(), ws.as_ref()) {
                    if xs.len() != 4 || ws.len() != 4 {
                        return Err(format!(
                            "conv2d expects 4-D input and weight, got {} and {}",
                            shape_str(xs),
                            shape_str(ws)
                        ));
                    }
                    let (cin, h, w) = (xs[1], xs[2], xs[3]);
                    let (cout, cin_g, kh, kw_) = (ws[0], ws[1], ws[2], ws[3]);
                    if let Some(g) = groups {
                        let bad = if g == 0 {
                            true
                        } else {
                            cin % g != 0 || cout % g != 0 || cin_g != cin / g
                        };
                        if bad {
                            return Err(format!(
                                "conv2d channels: input C={}, weight C={}, groups={} are incompatible",
                                cin, cin_g, g
                            ));
                        }
                    }
                    let fit_err = || {
                        format!(
                            "conv2d kernel {}x{} does not fit input {}x{} with padding ({}, {})",
                            kh,
                            kw_,
                            h,
                            w,
                            padding.map(|p| p.0).unwrap_or(0),
                            padding.map(|p| p.1).unwrap_or(0)
                        )
                    };
                    if let Some((sh, sw)) = stride {
                        if sh == 0 {
                            return Err("division by zero".to_string());
                        }
                        if let (Some((ph, pw)), Some((dh, dw))) = (padding, dilation) {
                            let eff_h = dh
                                .wrapping_mul(if kh > 0 { kh - 1 } else { 0 })
                                .wrapping_add(1);
                            if h.wrapping_add(2i64.wrapping_mul(ph)) < eff_h {
                                return Err(fit_err());
                            }
                            if sw == 0 {
                                return Err("division by zero".to_string());
                            }
                            let eff_w = dw
                                .wrapping_mul(if kw_ > 0 { kw_ - 1 } else { 0 })
                                .wrapping_add(1);
                            if w.wrapping_add(2i64.wrapping_mul(pw)) < eff_w {
                                return Err(fit_err());
                            }
                        }
                    }
                    if let Some(v) = bv {
                        if let Some(bn) = self.converted_shape(v).as_deref().and_then(shape_numel) {
                            if bn != cout {
                                return Err(format!(
                                    "conv2d bias length {} != output channels {}",
                                    bn, cout
                                ));
                            }
                        }
                    }
                }
                Ok(())
            }
            "pool2d" => {
                let xv = self.fneed_v(args, kwargs, 0, "input", "pool2d")?;
                let kv = self.fneed_v(args, kwargs, 1, "kernel_size", "pool2d")?;
                let kern = self.pair_v(kv, "kernel_size")?;
                let stride = match fopt(args, kwargs, 2, "stride") {
                    Some(v) if !const_none(self.f, v) => self.pair_v(v, "stride")?,
                    _ => kern,
                };
                let padding = self.pair_opt_v(args, kwargs, 3, "padding", (0, 0))?;
                if let Some(mv) = kw(kwargs, "mode").or_else(|| kw(kwargs, "type")) {
                    if let Some(s) = const_str(self.f, mv) {
                        let lower = s.to_ascii_lowercase();
                        if lower != "max" && lower != "avg" && lower != "average" {
                            return Err(format!(
                                "pool2d mode must be 'max' or 'avg', got '{}'",
                                lower
                            ));
                        }
                    } else if let Some(tn) = self.vtype(mv) {
                        if tn != "str" {
                            self.bool_v(mv, "is_max")?;
                        }
                    }
                } else if let Some(mv) = kw(kwargs, "is_max") {
                    self.bool_v(mv, "is_max")?;
                }
                self.require_tensor_like(xv, "input")?;
                if let (Some(sh), Some((kh, kw_)), Some((shh, sww)), Some((ph, pw))) =
                    (self.converted_shape(xv), kern, stride, padding)
                {
                    if sh.len() != 4 {
                        return Err(format!(
                            "pool2d expects 4-D NCHW input, got {}",
                            shape_str(&sh)
                        ));
                    }
                    if kh == 0 || kw_ == 0 || shh == 0 || sww == 0 {
                        return Err("pool2d kernel and stride must be positive".to_string());
                    }
                    let (h, w) = (sh[2], sh[3]);
                    if h.wrapping_add(2i64.wrapping_mul(ph)) < kh
                        || w.wrapping_add(2i64.wrapping_mul(pw)) < kw_
                    {
                        return Err("pool2d kernel larger than padded input".to_string());
                    }
                }
                Ok(())
            }
            "dropout" => {
                let xv = self.arg0_v("dropout", args, kwargs)?;
                let mut pval: Option<f64> = None;
                if let Some(v) = fopt(args, kwargs, 1, "p") {
                    if !const_none(self.f, v) {
                        pval = self.number_v(v, "p")?;
                    }
                }
                if let Some(v) = fopt(args, kwargs, 2, "training") {
                    if !const_none(self.f, v) {
                        self.bool_v(v, "training")?;
                    }
                }
                if let Some(v) = fopt(args, kwargs, 3, "seed") {
                    if !const_none(self.f, v) {
                        self.usize_v(v, "seed")?;
                    }
                }
                self.require_tensor_like(xv, "dropout")?;
                if let Some(dt) = self.converted_dtype(xv) {
                    if !is_float_dt(dt) {
                        return Err("dropout requires a floating-point tensor".to_string());
                    }
                }
                if let Some(p) = pval {
                    if !(p >= 0.0 && p < 1.0) {
                        return Err(format!("dropout probability must be in [0, 1), got {}", p));
                    }
                }
                Ok(())
            }
            "equal" | "ne" | "lt" | "le" | "gt" | "ge" => {
                let a = self.fneed_v(args, kwargs, 0, "a", name)?;
                let b = self.fneed_v(args, kwargs, 1, "b", name)?;
                self.require_tensor_like(a, "a")?;
                self.require_tensor_like(b, "b")?;
                if let (Some(sa), Some(sb)) = (self.converted_shape(a), self.converted_shape(b)) {
                    self.check_broadcast(&sa, &sb)?;
                }
                Ok(())
            }
            "allclose" => {
                let a = self.fneed_v(args, kwargs, 0, "a", "allclose")?;
                let b = self.fneed_v(args, kwargs, 1, "b", "allclose")?;
                self.require_tensor_like(a, "a")?;
                self.require_tensor_like(b, "b")?;
                if let Some(v) = fopt(args, kwargs, 2, "rtol") {
                    self.number_v(v, "rtol")?;
                }
                if let Some(v) = fopt(args, kwargs, 3, "atol") {
                    self.number_v(v, "atol")?;
                }
                if let (Some(sa), Some(sb)) = (self.converted_shape(a), self.converted_shape(b)) {
                    self.check_broadcast(&sa, &sb)?;
                }
                Ok(())
            }
            "max_abs_diff" | "dot_flat" => {
                let a = self.fneed_v(args, kwargs, 0, "a", name)?;
                let b = self.fneed_v(args, kwargs, 1, "b", name)?;
                self.require_tensor_like(a, "a")?;
                self.require_tensor_like(b, "b")?;
                if let (Some(sa), Some(sb)) = (self.converted_shape(a), self.converted_shape(b)) {
                    self.check_broadcast(&sa, &sb)?;
                }
                Ok(())
            }
            "cuda_available" | "gpu_available" | "cuda_info" | "gpu_info" | "gpu_self_test"
            | "cpu_info" | "device_info" | "memory_stats" | "reset_memory_stats" | "dtypes"
            | "devices" => Ok(()),
            "no_grad"
            | "is_grad_enabled"
            | "autograd_nll_loss"
            | "autograd_cross_entropy"
            | "nll_loss"
            | "cross_entropy" => Err(format!(
                "{}() is not supported in AOT-compiled nyx_ai code (autograd is interpreter-only)",
                name
            )),
            _ => Err(format!("nyx_ai has no function '{}'", name)),
        }
    }
}

// ---------------------------------------------------------------------------
// Elementwise f32 fusion (Pass D)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum FuseBin {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
}

impl FuseBin {
    fn op(self) -> FusedOp {
        match self {
            FuseBin::Add => FusedOp::Add,
            FuseBin::Sub => FusedOp::Sub,
            FuseBin::Mul => FusedOp::Mul,
            FuseBin::Div => FusedOp::Div,
            FuseBin::Pow => FusedOp::Pow,
            FuseBin::Max => FusedOp::Max,
            FuseBin::Min => FusedOp::Min,
        }
    }

    fn from_binop(op: BinOp) -> Option<FuseBin> {
        match op {
            BinOp::Add => Some(FuseBin::Add),
            BinOp::Sub => Some(FuseBin::Sub),
            BinOp::Mul => Some(FuseBin::Mul),
            BinOp::Div => Some(FuseBin::Div),
            BinOp::Pow => Some(FuseBin::Pow),
            _ => None,
        }
    }
}

/// Evaluate a scalar expression made only of constants, mirroring the eager
/// scalar arithmetic of the AOT runtime (which accumulates in `double`).
fn const_num(f: &Func, v: ValueId) -> Option<f64> {
    fn go(f: &Func, v: ValueId, depth: usize) -> Option<f64> {
        if depth > 32 {
            return None;
        }
        match f.insts.get(&resolve_copy(f, v))? {
            InstKind::ConstFloat(x) => Some(*x),
            InstKind::ConstInt(i) => Some(*i as f64),
            InstKind::ConstBool(b) => Some(if *b { 1.0 } else { 0.0 }),
            InstKind::Un { op: UnOp::Neg, a } => Some(-go(f, *a, depth + 1)?),
            InstKind::Un { op: UnOp::Pos, a } => go(f, *a, depth + 1),
            InstKind::Bin { op, a, b } => {
                let x = go(f, *a, depth + 1)?;
                let y = go(f, *b, depth + 1)?;
                // `pow` is deliberately not folded here: matching the C
                // `pow` bit-for-bit from Rust is not guaranteed.
                Some(match op {
                    BinOp::Add => x + y,
                    BinOp::Sub => x - y,
                    BinOp::Mul => x * y,
                    BinOp::Div => x / y,
                    _ => return None,
                })
            }
            _ => None,
        }
    }
    go(f, v, 0)
}

fn gelu_const_mode(f: &Func, v: Option<ValueId>) -> Option<bool> {
    match v {
        None => Some(false),
        Some(x) if const_none(f, x) => Some(false),
        Some(x) => match f.insts.get(&resolve_copy(f, x))? {
            InstKind::ConstBool(b) => Some(*b),
            InstKind::ConstStr(s) => Some(s == "tanh"),
            _ => None,
        },
    }
}

fn const_bound(f: &Func, v: Option<ValueId>, default: f64) -> Option<f64> {
    match v {
        None => Some(default),
        Some(x) if const_none(f, x) => Some(default),
        Some(x) => const_num(f, x),
    }
}

struct FuseBuilder<'a> {
    f: &'a Func,
    analysis: &'a FuncAnalysis,
    uses: &'a UseInfo,
    block: usize,
    positions: HashMap<ValueId, usize>,
    root_shape: Vec<i64>,
    inputs: Vec<(ValueId, Vec<i64>)>,
    ops: Vec<FusedOp>,
    inlined: Vec<ValueId>,
    stack: usize,
    failed: bool,
}

impl<'a> FuseBuilder<'a> {
    fn fail(&mut self) {
        self.failed = true;
    }

    fn is_tensor(&self, v: ValueId) -> bool {
        matches!(self.analysis.vals.get(v), Some(AVal::Tensor { .. }))
    }

    fn tensor_f32_shape(&self, v: ValueId) -> Option<Vec<i64>> {
        match self.analysis.vals.get(v) {
            Some(AVal::Tensor {
                shape: Some(s),
                dtype: Some(DType::F32),
            }) => Some(s.clone()),
            _ => None,
        }
    }

    fn emit_op(&mut self, op: FusedOp, pops: usize) {
        if self.failed {
            return;
        }
        if self.stack < pops {
            self.fail();
            return;
        }
        let next = self.stack - pops + 1;
        if next > MAX_FUSED_STACK || self.ops.len() >= 8192 {
            self.fail();
            return;
        }
        self.stack = next;
        self.ops.push(op);
    }

    fn emit_const(&mut self, c: f64) {
        if self.failed {
            return;
        }
        if self.stack + 1 > MAX_FUSED_STACK || self.ops.len() >= 8192 {
            self.fail();
            return;
        }
        self.ops.push(FusedOp::Const(c));
        self.stack += 1;
    }

    fn emit_tensor_leaf(&mut self, v: ValueId, shape: &[i64]) {
        if self.failed {
            return;
        }
        if !can_broadcast_to(shape, &self.root_shape) {
            self.fail();
            return;
        }
        let idx = match self.inputs.iter().position(|(x, _)| *x == v) {
            Some(i) => i,
            None => {
                if self.inputs.len() >= MAX_FUSED_INPUTS {
                    self.fail();
                    return;
                }
                self.inputs.push((v, shape.to_vec()));
                self.inputs.len() - 1
            }
        };
        if self.stack + 1 > MAX_FUSED_STACK || self.ops.len() >= 8192 {
            self.fail();
            return;
        }
        self.ops.push(FusedOp::Input(idx as u32));
        self.stack += 1;
    }

    fn emit_operand(&mut self, child: ValueId, parent: ValueId, cur_pos: usize) {
        if self.failed {
            return;
        }
        let shape = match self.tensor_f32_shape(child) {
            Some(s) => s,
            None => {
                self.fail();
                return;
            }
        };
        let can_inline = child != parent
            && self.uses.count(child) == 1
            && matches!(
                self.uses.sole.get(&child),
                Some(site) if site.block == self.block && site.user == Some(parent)
            )
            && self.positions.get(&child).map_or(false, |&p| p < cur_pos);
        if can_inline {
            let save_ops = self.ops.len();
            let save_inputs = self.inputs.len();
            let save_inlined = self.inlined.len();
            let save_stack = self.stack;
            let save_failed = self.failed;
            self.emit_tensor(child, cur_pos);
            if !self.failed {
                self.inlined.push(child);
                return;
            }
            self.ops.truncate(save_ops);
            self.inputs.truncate(save_inputs);
            self.inlined.truncate(save_inlined);
            self.stack = save_stack;
            self.failed = save_failed;
        }
        self.emit_tensor_leaf(child, &shape);
    }

    fn emit_binary(
        &mut self,
        parent: ValueId,
        bf: FuseBin,
        a: ValueId,
        b: ValueId,
        cur_pos: usize,
    ) {
        if self.failed {
            return;
        }
        let ta = self.is_tensor(a);
        let tb = self.is_tensor(b);
        if ta && tb {
            self.emit_operand(a, parent, cur_pos);
            self.emit_operand(b, parent, cur_pos);
            self.emit_op(bf.op(), 2);
        } else if ta && !tb {
            if matches!(bf, FuseBin::Max | FuseBin::Min) {
                self.fail();
                return;
            }
            let c = match const_num(self.f, b) {
                Some(c) => c,
                None => {
                    self.fail();
                    return;
                }
            };
            self.emit_operand(a, parent, cur_pos);
            self.emit_const(c);
            self.emit_op(bf.op(), 2);
        } else if !ta && tb {
            let c = match const_num(self.f, a) {
                Some(c) => c,
                None => {
                    self.fail();
                    return;
                }
            };
            match bf {
                FuseBin::Add | FuseBin::Mul => {
                    self.emit_const(c);
                    self.emit_operand(b, parent, cur_pos);
                    self.emit_op(bf.op(), 2);
                }
                FuseBin::Sub => {
                    self.emit_operand(b, parent, cur_pos);
                    self.emit_op(FusedOp::Neg, 1);
                    self.emit_const(c);
                    self.emit_op(FusedOp::Add, 2);
                }
                _ => self.fail(),
            }
        } else {
            self.fail();
        }
    }

    fn emit_unary_named(&mut self, parent: ValueId, name: &str, x: ValueId, cur_pos: usize) {
        if self.failed {
            return;
        }
        let op = match name {
            "neg" => FusedOp::Neg,
            "abs" => FusedOp::Abs,
            "sqrt" => {
                self.fail();
                return;
            }
            "exp" => FusedOp::Exp,
            "log" => FusedOp::Log,
            "relu" => FusedOp::Relu,
            "sigmoid" => FusedOp::Sigmoid,
            "tanh" => FusedOp::Tanh,
            "silu" => FusedOp::Silu,
            _ => {
                self.fail();
                return;
            }
        };
        if !self.is_tensor(x) {
            self.fail();
            return;
        }
        self.emit_operand(x, parent, cur_pos);
        self.emit_op(op, 1);
    }

    fn emit_leaky_relu(
        &mut self,
        parent: ValueId,
        x: ValueId,
        slope_v: Option<ValueId>,
        cur_pos: usize,
    ) {
        let slope = match slope_v {
            None => 0.01,
            Some(v) => match const_num(self.f, v) {
                Some(s) => s,
                None => {
                    self.fail();
                    return;
                }
            },
        };
        if !self.is_tensor(x) {
            self.fail();
            return;
        }
        self.emit_operand(x, parent, cur_pos);
        self.emit_op(FusedOp::LeakyRelu(slope), 1);
    }

    fn emit_gelu(
        &mut self,
        parent: ValueId,
        x: ValueId,
        approx_v: Option<ValueId>,
        cur_pos: usize,
    ) {
        let tanh_mode = match gelu_const_mode(self.f, approx_v) {
            Some(m) => m,
            None => {
                self.fail();
                return;
            }
        };
        if !self.is_tensor(x) {
            self.fail();
            return;
        }
        self.emit_operand(x, parent, cur_pos);
        self.emit_op(
            if tanh_mode {
                FusedOp::GeluTanh
            } else {
                FusedOp::Gelu
            },
            1,
        );
    }

    fn emit_clamp(
        &mut self,
        parent: ValueId,
        x: ValueId,
        lo_v: Option<ValueId>,
        hi_v: Option<ValueId>,
        cur_pos: usize,
    ) {
        let lo = match const_bound(self.f, lo_v, f64::NEG_INFINITY) {
            Some(v) => v,
            None => {
                self.fail();
                return;
            }
        };
        let hi = match const_bound(self.f, hi_v, f64::INFINITY) {
            Some(v) => v,
            None => {
                self.fail();
                return;
            }
        };
        if !self.is_tensor(x) {
            self.fail();
            return;
        }
        self.emit_operand(x, parent, cur_pos);
        self.emit_op(FusedOp::Clamp(lo, hi), 1);
    }

    fn emit_ai_call(
        &mut self,
        parent: ValueId,
        name: &str,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
        cur_pos: usize,
    ) {
        match name {
            "add" | "sub" | "mul" | "div" | "pow" | "maximum" | "minimum" => {
                let bf = match name {
                    "add" => FuseBin::Add,
                    "sub" => FuseBin::Sub,
                    "mul" => FuseBin::Mul,
                    "div" => FuseBin::Div,
                    "pow" => FuseBin::Pow,
                    "maximum" => FuseBin::Max,
                    _ => FuseBin::Min,
                };
                let (a, b) = match (fopt(args, kwargs, 0, "a"), fopt(args, kwargs, 1, "b")) {
                    (Some(a), Some(b)) => (a, b),
                    _ => {
                        self.fail();
                        return;
                    }
                };
                self.emit_binary(parent, bf, a, b, cur_pos);
            }
            "neg" | "abs" | "sqrt" | "exp" | "log" | "relu" | "sigmoid" | "tanh" | "silu" => {
                let x = match arg0(args, kwargs) {
                    Some(x) => x,
                    None => {
                        self.fail();
                        return;
                    }
                };
                self.emit_unary_named(parent, name, x, cur_pos);
            }
            "leaky_relu" => {
                let x = match arg0(args, kwargs) {
                    Some(x) => x,
                    None => {
                        self.fail();
                        return;
                    }
                };
                let sv = fopt(args, kwargs, 1, "negative_slope");
                self.emit_leaky_relu(parent, x, sv, cur_pos);
            }
            "gelu" => {
                let x = match arg0(args, kwargs) {
                    Some(x) => x,
                    None => {
                        self.fail();
                        return;
                    }
                };
                let av = fopt(args, kwargs, 1, "approximate");
                self.emit_gelu(parent, x, av, cur_pos);
            }
            "clamp" => {
                let x = match arg0(args, kwargs) {
                    Some(x) => x,
                    None => {
                        self.fail();
                        return;
                    }
                };
                let lo = fopt(args, kwargs, 1, "min");
                let hi = fopt(args, kwargs, 2, "max");
                self.emit_clamp(parent, x, lo, hi, cur_pos);
            }
            _ => self.fail(),
        }
    }

    fn emit_method(
        &mut self,
        parent: ValueId,
        obj: ValueId,
        name: &str,
        args: &[ValueId],
        kwargs: &[(String, ValueId)],
        cur_pos: usize,
    ) {
        if !self.is_tensor(obj) {
            self.fail();
            return;
        }
        match name {
            "add" | "sub" | "mul" | "div" | "pow" | "maximum" | "minimum" => {
                let bf = match name {
                    "add" => FuseBin::Add,
                    "sub" => FuseBin::Sub,
                    "mul" => FuseBin::Mul,
                    "div" => FuseBin::Div,
                    "pow" => FuseBin::Pow,
                    "maximum" => FuseBin::Max,
                    _ => FuseBin::Min,
                };
                let other = match args.first() {
                    Some(&v) => v,
                    None => {
                        self.fail();
                        return;
                    }
                };
                self.emit_binary(parent, bf, obj, other, cur_pos);
            }
            "__add__" | "__sub__" | "__mul__" | "__truediv__" | "__pow__" | "__radd__"
            | "__rsub__" | "__rmul__" | "__rtruediv__" | "__rpow__" => {
                let other = match args.first() {
                    Some(&v) => v,
                    None => {
                        self.fail();
                        return;
                    }
                };
                let (bf, reflected) = match name {
                    "__add__" => (FuseBin::Add, false),
                    "__sub__" => (FuseBin::Sub, false),
                    "__mul__" => (FuseBin::Mul, false),
                    "__truediv__" => (FuseBin::Div, false),
                    "__rpow__" => (FuseBin::Pow, true),
                    "__pow__" => (FuseBin::Pow, false),
                    "__radd__" => (FuseBin::Add, true),
                    "__rsub__" => (FuseBin::Sub, true),
                    "__rmul__" => (FuseBin::Mul, true),
                    _ => (FuseBin::Div, true),
                };
                if reflected {
                    self.emit_binary(parent, bf, other, obj, cur_pos);
                } else {
                    self.emit_binary(parent, bf, obj, other, cur_pos);
                }
            }
            "__neg__" | "neg" => self.emit_unary_named(parent, "neg", obj, cur_pos),
            "__abs__" | "abs" => self.emit_unary_named(parent, "abs", obj, cur_pos),
            "sqrt" | "exp" | "log" | "relu" | "sigmoid" | "tanh" | "silu" => {
                self.emit_unary_named(parent, name, obj, cur_pos)
            }
            "leaky_relu" => {
                let sv = args
                    .first()
                    .copied()
                    .or_else(|| kw(kwargs, "negative_slope"));
                self.emit_leaky_relu(parent, obj, sv, cur_pos);
            }
            "gelu" => {
                let av = args.first().copied().or_else(|| kw(kwargs, "approximate"));
                self.emit_gelu(parent, obj, av, cur_pos);
            }
            "gelu_tanh" => {
                self.emit_operand(obj, parent, cur_pos);
                self.emit_op(FusedOp::GeluTanh, 1);
            }
            "clamp" => {
                let lo = args.get(0).copied().or_else(|| kw(kwargs, "min"));
                let hi = args.get(1).copied().or_else(|| kw(kwargs, "max"));
                self.emit_clamp(parent, obj, lo, hi, cur_pos);
            }
            _ => self.fail(),
        }
    }

    fn emit_tensor(&mut self, v: ValueId, cur_pos: usize) {
        if self.failed {
            return;
        }
        let kind = match self.f.insts.get(&v) {
            Some(k) => k.clone(),
            None => {
                self.fail();
                return;
            }
        };
        match kind {
            InstKind::Bin { op, a, b } => match FuseBin::from_binop(op) {
                Some(bf) => self.emit_binary(v, bf, a, b, cur_pos),
                None => self.fail(),
            },
            InstKind::Un { op: UnOp::Neg, a } => {
                if !self.is_tensor(a) {
                    self.fail();
                    return;
                }
                // `-x` on a boxed value compiles to `nxv_neg(x)`, which for
                // a tensor is `nxt_neg` (bitwise sign flip, including -0.0).
                self.emit_operand(a, v, cur_pos);
                self.emit_op(FusedOp::Neg, 1);
            }
            InstKind::Builtin {
                kind: Builtin::Abs,
                args,
            } => {
                if args.len() != 1 || !self.is_tensor(args[0]) {
                    self.fail();
                    return;
                }
                self.emit_operand(args[0], v, cur_pos);
                self.emit_op(FusedOp::Abs, 1);
            }
            InstKind::AiCall { name, args, kwargs } => {
                self.emit_ai_call(v, &name, &args, &kwargs, cur_pos)
            }
            InstKind::AiMethod {
                obj,
                name,
                args,
                kwargs,
            } => self.emit_method(v, obj, &name, &args, &kwargs, cur_pos),
            InstKind::MethodCall { obj, method, args } => {
                self.emit_method(v, obj, &method, &args, &[], cur_pos)
            }
            _ => self.fail(),
        }
    }
}

fn try_build_fusion(
    f: &Func,
    analysis: &FuncAnalysis,
    uses: &UseInfo,
    block: usize,
    positions: &HashMap<ValueId, usize>,
    root: ValueId,
) -> Option<(Vec<i64>, Vec<ValueId>, Vec<FusedOp>, Vec<ValueId>)> {
    let root_shape = match analysis.vals.get(root) {
        Some(AVal::Tensor {
            shape: Some(s),
            dtype: Some(DType::F32),
        }) => s.clone(),
        _ => return None,
    };
    let root_pos = *positions.get(&root)?;
    let mut b = FuseBuilder {
        f,
        analysis,
        uses,
        block,
        positions: positions.clone(),
        root_shape,
        inputs: Vec::new(),
        ops: Vec::new(),
        inlined: Vec::new(),
        stack: 0,
        failed: false,
    };
    b.emit_tensor(root, root_pos);
    if b.failed || b.stack != 1 || b.ops.is_empty() {
        return None;
    }
    let shape = b.root_shape;
    let inputs = b.inputs.into_iter().map(|(v, _)| v).collect();
    Some((shape, inputs, b.ops, b.inlined))
}

fn pass_d_fusion(
    f: &mut Func,
    analysis: &FuncAnalysis,
    uses: &UseInfo,
    report: &mut TensorOptReport,
) -> bool {
    let nb = f.blocks.len();
    let mut changed = false;
    for bi in (0..nb).rev() {
        if !analysis.reachable[bi] {
            continue;
        }
        let insts = f.blocks[bi].insts.clone();
        let mut positions: HashMap<ValueId, usize> = HashMap::new();
        for (i, v) in insts.iter().enumerate() {
            positions.insert(*v, i);
        }
        let mut removed: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
        for &root in insts.iter().rev() {
            if removed.contains(&root) {
                continue;
            }
            let built = try_build_fusion(f, analysis, uses, bi, &positions, root);
            let (out_shape, inputs, ops, inlined) = match built {
                Some(x) => x,
                None => continue,
            };
            let n_nodes = 1 + inlined.len();
            f.set_inst(
                root,
                InstKind::AiFused {
                    out_shape,
                    inputs,
                    ops,
                },
            );
            for c in &inlined {
                f.insts.remove(c);
                removed.insert(*c);
            }
            f.blocks[bi].insts.retain(|x| !removed.contains(x));
            report.fused_regions += 1;
            report.fused_nodes += n_nodes;
            changed = true;
        }
    }
    changed
}
