//! Loop unrolling passes for small innermost loops.
//!
//! Two variants share the same eligibility analysis:
//!
//! * Generic unrolling replicates a simple loop `FACTOR` times.  Each copy
//!   re-checks the loop condition before executing its cloned body; a false
//!   condition branches to the original exit block with the current values
//!   supplied to the exit phis.  The transformed CFG behaves identically for
//!   every trip count (including zero and non-multiples of the factor).
//!
//! * Modulo-period unrolling targets loops whose body computes
//!   `(j + inv) % C` for an induction variable `j` stepping by a constant and a
//!   small positive constant modulus `C`.  The loop is unrolled by the period
//!   `P = C / gcd(|step|, C)`; the `P` remainders at a block start are
//!   loop-invariant (after `P` iterations `j` advances by a multiple of `C`),
//!   so they are computed once in the preheader from the initial dividend and
//!   each cloned body uses its table entry.  Every iteration's addition still
//!   executes in order; only the division is hoisted out of the loop.

use std::collections::{HashMap, HashSet};

use super::ir::*;
use super::opt::remap_uses;

const FACTOR: usize = 4;
const MAX_BODY_INSTS: usize = 16;

fn is_pure_cond_inst(k: &InstKind) -> bool {
    matches!(
        k,
        InstKind::ConstInt(_)
            | InstKind::ConstBigInt(_)
            | InstKind::ConstFloat(_)
            | InstKind::ConstBool(_)
            | InstKind::ConstStr(_)
            | InstKind::ConstNone
            | InstKind::Undef
            | InstKind::Copy(_)
            | InstKind::Bin { .. }
            | InstKind::Un { .. }
            | InstKind::Cmp { .. }
            | InstKind::Truthy { .. }
            | InstKind::LoadGlobal { .. }
            | InstKind::Builtin {
                kind: Builtin::RangeCond
                    | Builtin::ModPos
                    | Builtin::ModPosSmall
                    | Builtin::ModPosU32
                    | Builtin::AbsNum
                    | Builtin::Len
                    | Builtin::StrBytesLen,
                ..
            }
    )
}

fn operands_of(f: &Func, v: ValueId, out: &mut Vec<ValueId>) {
    if let Some(k) = f.insts.get(&v) {
        let mut k = k.clone();
        remap_uses(&mut k, &mut |x| {
            out.push(x);
            x
        });
    }
}

fn term_operands(t: &Term) -> Vec<ValueId> {
    match t {
        Term::Branch { cond, .. } => vec![*cond],
        Term::Return(Some(v)) => vec![*v],
        _ => Vec::new(),
    }
}

struct Shape {
    h: BlockId,
    x: BlockId,
    c: BlockId,
    cb: BlockId,
    b: BlockId,
    pre: BlockId,
    nonphi: Vec<ValueId>,
    cond_insts: Vec<ValueId>,
    body_insts: Vec<ValueId>,
    /// (phi, initial value from preheader, backedge value from latch)
    phis: Vec<(ValueId, ValueId, ValueId)>,
    cond: ValueId,
}

fn analyze_loop(f: &Func, li: usize) -> Option<Shape> {
    let m = f.loops.get(li)?;
    if m.barrier || !matches!(m.kind, LoopKind::While | LoopKind::Range) {
        return None;
    }
    let h = m.header;
    let x = m.exit;
    let c = m.cond_block;
    if h >= f.blocks.len() || x >= f.blocks.len() || c >= f.blocks.len() {
        return None;
    }
    let nonphi: Vec<ValueId> = f.blocks[h]
        .insts
        .iter()
        .copied()
        .filter(|v| !matches!(f.insts.get(v), Some(InstKind::Phi(_))))
        .collect();
    let cb = if c == h { h } else { c };
    let cond_insts: Vec<ValueId> = if c == h {
        nonphi.clone()
    } else {
        if f.blocks[h].term != Term::Goto(c) {
            return None;
        }
        f.blocks[c].insts.clone()
    };
    for &v in &cond_insts {
        match f.insts.get(&v) {
            Some(k) if is_pure_cond_inst(k) => {}
            _ => return None,
        }
    }
    let (cond, then_b, else_b) = match &f.blocks[cb].term {
        Term::Branch {
            cond,
            then_b,
            else_b,
        } => (*cond, *then_b, *else_b),
        _ => return None,
    };
    if else_b != x {
        return None;
    }
    let b = then_b;
    if b == h || b == cb || b == x {
        return None;
    }
    if f.blocks[b].term != Term::Goto(h) {
        return None;
    }
    let cond_defs: HashSet<ValueId> = cond_insts.iter().copied().collect();
    if !cond_defs.contains(&cond) {
        return None;
    }
    let body_insts = f.blocks[b].insts.clone();
    if body_insts.is_empty() {
        return None;
    }
    if body_insts
        .iter()
        .any(|v| matches!(f.insts.get(v), Some(InstKind::Phi(_)) | None))
    {
        return None;
    }
    // CFG shape: unique preheader and unique latch.
    let preds = f.preds();
    if preds[h].len() != 2 || !preds[h].contains(&b) {
        return None;
    }
    let pre = *preds[h].iter().find(|p| **p != b).unwrap();
    if pre == b {
        return None;
    }
    if preds[b] != vec![cb] {
        return None;
    }
    if c != h && preds[c] != vec![h] {
        return None;
    }
    // Header phis must take exactly one value from the preheader and one from
    // the single latch block.
    let phi_vals: Vec<ValueId> = f.blocks[h]
        .insts
        .iter()
        .copied()
        .filter(|v| matches!(f.insts.get(v), Some(InstKind::Phi(_))))
        .collect();
    if phi_vals.is_empty() {
        return None;
    }
    let mut phis: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
    for &pv in &phi_vals {
        let ops = match f.insts.get(&pv) {
            Some(InstKind::Phi(ops)) => ops.clone(),
            _ => return None,
        };
        if ops.len() != 2 {
            return None;
        }
        let mut back: Option<ValueId> = None;
        let mut init: Option<ValueId> = None;
        for (pb, ov) in &ops {
            if *pb == b {
                if back.is_some() {
                    return None;
                }
                back = Some(*ov);
            } else if *pb == pre {
                if init.is_some() {
                    return None;
                }
                init = Some(*ov);
            } else {
                return None;
            }
        }
        match (init, back) {
            (Some(i), Some(bk)) => phis.push((pv, i, bk)),
            _ => return None,
        }
    }
    // Loop-defined values must not be used outside the loop, except as the
    // incoming operand of exit-block phis from the condition block.
    let mut loop_defs: HashSet<ValueId> = HashSet::new();
    for &pv in &phi_vals {
        loop_defs.insert(pv);
    }
    for v in nonphi.iter().chain(cond_insts.iter()).chain(body_insts.iter()) {
        loop_defs.insert(*v);
    }
    for (bi, blk) in f.blocks.iter().enumerate() {
        if bi == h || bi == c || bi == b {
            continue;
        }
        for &v in &blk.insts {
            if bi == x {
                if let Some(InstKind::Phi(ops)) = f.insts.get(&v) {
                    if !ops.iter().any(|(pb, _)| *pb == cb) {
                        return None;
                    }
                    for (pb, ov) in ops {
                        if *pb != cb && loop_defs.contains(ov) {
                            return None;
                        }
                    }
                    continue;
                }
            }
            let mut uses = Vec::new();
            operands_of(f, v, &mut uses);
            if uses.iter().any(|u| loop_defs.contains(u)) {
                return None;
            }
        }
        if term_operands(&blk.term)
            .iter()
            .any(|u| loop_defs.contains(u))
        {
            return None;
        }
    }
    Some(Shape {
        h,
        x,
        c,
        cb,
        b,
        pre,
        nonphi,
        cond_insts,
        body_insts,
        phis,
        cond,
    })
}

fn clone_into(
    f: &mut Func,
    blk: BlockId,
    orig: ValueId,
    map: &mut HashMap<ValueId, ValueId>,
) -> ValueId {
    let mut k = match f.insts.get(&orig) {
        Some(k) => k.clone(),
        None => InstKind::Undef,
    };
    remap_uses(&mut k, &mut |x| *map.get(&x).unwrap_or(&x));
    let nv = f.new_value(f.values[orig].ty.clone());
    f.values[nv].rep = f.values[orig].rep.clone();
    f.values[nv].debug_name = f.values[orig].debug_name.clone();
    f.insts.insert(nv, k);
    f.blocks[blk].insts.push(nv);
    map.insert(orig, nv);
    nv
}

/// Unrolling is restricted to loop bodies built from scalar arithmetic and
/// typed list accesses.  Calls, field updates, container helpers with
/// side-effecting runtime calls, and wide bigint/vector operations expand
/// poorly when replicated and are left rolled.
fn body_inst_unrollable(f: &Func, v: ValueId) -> bool {
    if matches!(f.values[v].rep, Rep::U256) {
        return false;
    }
    match f.insts.get(&v) {
        Some(
            InstKind::ConstInt(_)
            | InstKind::ConstBigInt(_)
            | InstKind::ConstFloat(_)
            | InstKind::ConstBool(_)
            | InstKind::ConstStr(_)
            | InstKind::ConstNone
            | InstKind::Undef
            | InstKind::Copy(_)
            | InstKind::Bin { .. }
            | InstKind::Un { .. }
            | InstKind::Cmp { .. }
            | InstKind::Truthy { .. },
        ) => true,
        Some(InstKind::Builtin { kind, .. }) => matches!(
            kind,
            Builtin::ModPos
                | Builtin::ModPosSmall
                | Builtin::ModPosU32
                | Builtin::AbsNum
                | Builtin::Len
                | Builtin::StrBytesLen
                | Builtin::RangeCond
        ),
        Some(InstKind::GetItem { obj, .. })
        | Some(InstKind::SetItem { obj, .. })
        | Some(InstKind::GetItemUnchecked { obj, .. })
        | Some(InstKind::SetItemUnchecked { obj, .. }) => {
            matches!(f.values[*obj].rep, Rep::List(_))
        }
        _ => false,
    }
}

fn unroll_one(f: &mut Func, li: usize) -> bool {
    let sh = match analyze_loop(f, li) {
        Some(s) => s,
        None => return false,
    };
    if sh.nonphi.len() + sh.cond_insts.len() + sh.body_insts.len() > MAX_BODY_INSTS {
        return false;
    }
    if sh
        .body_insts
        .iter()
        .any(|v| !body_inst_unrollable(f, *v))
    {
        return false;
    }
    let Shape {
        h,
        x,
        c,
        cb,
        b,
        nonphi,
        body_insts,
        phis,
        cond,
        ..
    } = sh;
    // Copy 0 is the original header/condition/body; clones for iterations
    // 1..FACTOR-1 are emitted into fresh blocks.
    let mut state: HashMap<ValueId, ValueId> = phis
        .iter()
        .map(|(pv, _, back)| (*pv, *back))
        .collect();
    let mut prev_body = b;
    for _ in 1..FACTOR {
        let cblk = f.new_block("unroll_cond");
        let mut map: HashMap<ValueId, ValueId> = state.clone();
        for &v in &nonphi {
            clone_into(f, cblk, v, &mut map);
        }
        let cond_defs: Vec<ValueId> = if c != h {
            f.blocks[c].insts.clone()
        } else {
            Vec::new()
        };
        for v in cond_defs {
            clone_into(f, cblk, v, &mut map);
        }
        let cond_new = match map.get(&cond) {
            Some(v) => *v,
            None => return false,
        };
        let bblk = f.new_block("unroll_body");
        let mut bmap = map.clone();
        for &v in &body_insts {
            clone_into(f, bblk, v, &mut bmap);
        }
        f.blocks[cblk].term = Term::Branch {
            cond: cond_new,
            then_b: bblk,
            else_b: x,
        };
        // Add exit edges from this cloned condition to the exit block phis.
        let x_phis: Vec<ValueId> = f.blocks[x]
            .insts
            .iter()
            .copied()
            .filter(|v| matches!(f.insts.get(v), Some(InstKind::Phi(_))))
            .collect();
        for xv in x_phis {
            let orig_val = match f.insts.get(&xv) {
                Some(InstKind::Phi(ops)) => ops
                    .iter()
                    .find(|(pb, _)| *pb == cb)
                    .map(|(_, v)| *v),
                _ => None,
            };
            if let Some(val) = orig_val {
                let new_val = *map.get(&val).unwrap_or(&val);
                if let Some(InstKind::Phi(ops)) = f.insts.get_mut(&xv) {
                    ops.push((cblk, new_val));
                }
            }
        }
        f.blocks[prev_body].term = Term::Goto(cblk);
        state = phis
            .iter()
            .map(|(pv, _, back)| {
                let nv = *bmap.get(back).unwrap_or(back);
                (*pv, nv)
            })
            .collect();
        prev_body = bblk;
    }
    f.blocks[prev_body].term = Term::Goto(h);
    for (pv, _, _) in &phis {
        if let Some(InstKind::Phi(ops)) = f.insts.get_mut(pv) {
            for (pb, ov) in ops.iter_mut() {
                if *pb == b {
                    *pb = prev_body;
                    *ov = state[pv];
                }
            }
        }
    }
    true
}

/// Fast counted-loop unrolling.
///
/// Recognises a loop with a single integer induction phi, a single monotone
/// comparison `< <= > >=` against a loop-invariant bound, and a body whose
/// latch computes `phi + delta` for a loop-invariant `delta`.  It adds a
/// "fast" loop in front of the original loop: before each block of `FACTOR`
/// iterations it checks the condition at the current induction value and at
/// the last value of the block.  Because the induction values form a linear
/// progression and a relational comparison against a fixed bound is convex
/// on an interval, both checks holding implies every intermediate iteration
/// is also in range.  The block then executes `FACTOR` unchecked copies of
/// the body.  When a full block does not fit, control falls into the original
/// rolled loop, which handles the remaining 0..FACTOR-1 iterations exactly.
///
/// Every original store/operation is still executed in order; the pass only
/// removes redundant per-iteration condition branches from full blocks.
fn unroll_counted_one(
    f: &mut Func,
    li: usize,
    factor: usize,
    delta_range: Option<super::range::Rng>,
) -> bool {
    if factor < 2 {
        return false;
    }
    let sh = match analyze_loop(f, li) {
        Some(s) => s,
        None => return false,
    };
    if !sh.nonphi.is_empty() || sh.cond_insts.len() != 1 || sh.phis.len() != 1 {
        return false;
    }
    if sh.body_insts.len() > MAX_BODY_INSTS {
        return false;
    }
    if sh
        .body_insts
        .iter()
        .any(|v| !body_inst_unrollable(f, *v))
    {
        return false;
    }
    let (pv, init, back) = sh.phis[0];
    if !matches!(f.values[pv].rep, Rep::I64) || !matches!(f.values[init].rep, Rep::I64) {
        return false;
    }
    let cond_v = sh.cond_insts[0];
    if sh.cond != cond_v {
        return false;
    }
    let (cmp_op, ca, cb) = match f.insts.get(&cond_v) {
        Some(InstKind::Cmp { op, a, b }) => (*op, *a, *b),
        _ => return false,
    };
    if !matches!(cmp_op, CmpOp::Lt | CmpOp::LtE | CmpOp::Gt | CmpOp::GtE) {
        return false;
    }
    let (other, phi_is_a) = if ca == pv {
        (cb, true)
    } else if cb == pv {
        (ca, false)
    } else {
        return false;
    };
    // Loop-defined values: phi, condition instructions, body instructions.
    let mut loop_defs: HashSet<ValueId> = HashSet::new();
    for v in sh
        .cond_insts
        .iter()
        .chain(sh.body_insts.iter())
        .chain(sh.phis.iter().map(|(p, _, _)| p))
    {
        loop_defs.insert(*v);
    }
    if loop_defs.contains(&other) || !matches!(f.values[other].rep, Rep::I64) {
        return false;
    }
    // The latch value must be the final body instruction and compute
    // `phi + delta` with a loop-invariant delta.
    if sh.body_insts.last().copied() != Some(back) {
        return false;
    }
    let delta = match f.insts.get(&back) {
        Some(InstKind::Bin {
            op: BinOp::Add,
            a,
            b,
        }) => {
            let d = if *a == pv {
                *b
            } else if *b == pv {
                *a
            } else {
                return false;
            };
            if loop_defs.contains(&d) || !matches!(f.values[d].rep, Rep::I64) {
                return false;
            }
            d
        }
        _ => return false,
    };
    if !matches!(f.values[back].rep, Rep::I64) {
        return false;
    }
    // The body may use the phi and values defined inside the body, plus
    // loop-invariant values, but not the condition block's values or the
    // latch value (which is defined last).
    for &v in &sh.body_insts {
        if v == back {
            continue;
        }
        let mut uses = Vec::new();
        operands_of(f, v, &mut uses);
        if uses.iter().any(|u| sh.cond_insts.contains(u)) {
            return false;
        }
    }
    // Any body instruction relying on a cond-block value would be invalid
    // above; also reject if the comparison uses a copy chain referencing the
    // phi indirectly (only direct phi comparisons are handled).
    let Shape {
        h,
        x,
        c,
        b,
        pre,
        body_insts,
        ..
    } = sh;
    // Unique preheader edge must be a plain goto to the header, and the
    // condition block must branch to body or exit exactly as analysed.
    if f.blocks[pre].term != Term::Goto(h) {
        return false;
    }
    if f.blocks[c].term
        != (Term::Branch {
            cond: cond_v,
            then_b: b,
            else_b: x,
        })
    {
        return false;
    }

    let bool_ty = f.values[cond_v].ty.clone();
    let bool_rep = f.values[cond_v].rep.clone();

    // Fast loop header with its own copy of the induction phi.  The latch
    // operand is appended after the fast body has been cloned.
    let fh = f.new_block("fast_hdr");
    let f_phi = f.new_value(f.values[pv].ty.clone());
    f.values[f_phi].rep = f.values[pv].rep.clone();
    f.values[f_phi].debug_name = f.values[pv].debug_name.clone();
    f.insts
        .insert(f_phi, InstKind::Phi(vec![(pre, init)]));
    f.blocks[fh].insts.push(f_phi);
    f.blocks[pre].term = Term::Goto(fh);

    // Condition/fast-check block.
    let fc = f.new_block("fast_cond");

    // Precompute `delta * k` once per fast-loop check (loop-invariant, so
    // the C backend hoists it) and derive each lane's induction value as a
    // single add from `f_phi`.  This keeps the loop-carried recurrence to
    // one addition per block instead of a chain of `factor` additions.
    let mut lane: Vec<ValueId> = vec![f_phi];
    for k in 1..=factor {
        let kconst = f.new_value(Ty::Int);
        f.values[kconst].rep = Rep::I64;
        f.insts.insert(kconst, InstKind::ConstInt(k as i64));
        f.blocks[fc].insts.push(kconst);
        let scaled = f.new_value(Ty::Int);
        f.values[scaled].rep = Rep::I64;
        f.insts.insert(
            scaled,
            InstKind::Bin {
                op: BinOp::Mul,
                a: delta,
                b: kconst,
            },
        );
        f.blocks[fc].insts.push(scaled);
        let lane_k = f.new_value(Ty::Int);
        f.values[lane_k].rep = Rep::I64;
        f.insts.insert(
            lane_k,
            InstKind::Bin {
                op: BinOp::Add,
                a: f_phi,
                b: scaled,
            },
        );
        f.blocks[fc].insts.push(lane_k);
        lane.push(lane_k);
    }
    // Determine which endpoint(s) of the block must be checked.  The set of
    // induction values satisfying a relational comparison against a fixed
    // bound is a prefix or suffix of the linear progression.  When range
    // analysis proves the sign of `delta` only the most restrictive endpoint
    // needs checking (a single compare per block, like a counted loop).  If
    // the sign is unknown, both endpoints are checked and combined; this is
    // still sufficient because the comparison is convex on the interval
    // between them.
    let small_true = match (phi_is_a, cmp_op) {
        (true, CmpOp::Lt | CmpOp::LtE) => true,
        (true, CmpOp::Gt | CmpOp::GtE) => false,
        (false, CmpOp::Gt | CmpOp::GtE) => true,
        (false, CmpOp::Lt | CmpOp::LtE) => false,
        _ => return false,
    };
    let cmp_at = |f: &mut Func, iv: ValueId| -> ValueId {
        let c = f.new_value(bool_ty.clone());
        f.values[c].rep = bool_rep.clone();
        let (a, b) = if phi_is_a { (iv, other) } else { (other, iv) };
        f.insts.insert(
            c,
            InstKind::Cmp {
                op: cmp_op,
                a,
                b,
            },
        );
        f.blocks[fc].insts.push(c);
        c
    };
    let single_idx = match delta_range {
        Some(r) if r.lo >= 0 => Some(if small_true { factor - 1 } else { 0 }),
        Some(r) if r.hi <= 0 => Some(if small_true { 0 } else { factor - 1 }),
        _ => None,
    };
    let check_cond = match single_idx {
        Some(idx) => cmp_at(f, lane[idx]),
        None => {
            let c0 = cmp_at(f, f_phi);
            let cl = cmp_at(f, lane[factor - 1]);
            let both = f.new_value(Ty::Bool);
            f.values[both].rep = Rep::Bool;
            f.insts.insert(
                both,
                InstKind::Bin {
                    op: BinOp::BitAnd,
                    a: c0,
                    b: cl,
                },
            );
            f.blocks[fc].insts.push(both);
            both
        }
    };

    f.blocks[fh].term = Term::Goto(fc);
    let te = f.new_block("fast_tail");
    f.blocks[fc].term = Term::Branch {
        cond: check_cond,
        then_b: 0,
        else_b: te,
    };

    // Clone the body `factor` times without intermediate checks.  The latch
    // instruction is omitted from each clone: the next lane's induction value
    // is the precomputed `f_phi + k*delta`, which is semantically identical
    // and leaves one induction addition in the loop-carried recurrence.
    let mut prev_blk = fc;
    let last_next = lane[factor];
    for k in 0..factor {
        let fb = f.new_block("fast_body");
        let mut map: HashMap<ValueId, ValueId> = HashMap::new();
        map.insert(pv, lane[k]);
        for &v in &body_insts {
            if v == back {
                continue;
            }
            clone_into(f, fb, v, &mut map);
        }
        if k == 0 {
            if let Term::Branch { then_b, .. } = &mut f.blocks[fc].term {
                *then_b = fb;
            }
        } else {
            f.blocks[prev_blk].term = Term::Goto(fb);
        }
        if k + 1 == factor {
            f.blocks[fb].term = Term::Goto(fh);
        }
        prev_blk = fb;
    }
    // Add the fast phi's latch operand now that the final value exists.
    if let Some(InstKind::Phi(ops)) = f.insts.get_mut(&f_phi) {
        ops.push((prev_blk, last_next));
    } else {
        return false;
    }
    // Tail entry passes the current fast induction value into the original
    // loop header.
    f.blocks[te].term = Term::Goto(h);
    if let Some(InstKind::Phi(ops)) = f.insts.get_mut(&pv) {
        let mut saw_back = false;
        for entry in ops.iter_mut() {
            if entry.0 == pre {
                entry.0 = te;
                entry.1 = f_phi;
            } else if entry.0 == b {
                saw_back = true;
            }
        }
        if !saw_back {
            return false;
        }
    } else {
        return false;
    }
    true
}

/// Run generic loop unrolling on eligible innermost loops.
pub fn unroll_loops(module: &mut IrModule, ranges: &super::range::ModuleRanges) {
    for (fi, f) in module.funcs.iter_mut().enumerate() {
        let n = f.loops.len();
        for li in 0..n {
            // Look up the current delta range lazily from the pre-unroll
            // analysis; new values created by unrolling have no range entry.
            let delta_range = |f: &Func| -> Option<super::range::Rng> {
                let sh = analyze_loop(f, li)?;
                let (pv, _, back) = *sh.phis.first()?;
                let d = match f.insts.get(&back) {
                    Some(InstKind::Bin {
                        op: BinOp::Add,
                        a,
                        b,
                    }) if *a == pv => *b,
                    Some(InstKind::Bin {
                        op: BinOp::Add,
                        a,
                        b,
                    }) if *b == pv => *a,
                    _ => return None,
                };
                ranges
                    .per_func
                    .get(fi)
                    .and_then(|fr| fr.get(d))
                    .copied()
                    .flatten()
            };
            let dr = delta_range(f);
            let ok = unroll_counted_one(f, li, FACTOR, dr);
            let ok2 = if ok { false } else { unroll_one(f, li) };
            if (ok || ok2) && std::env::var("NYXO_DEBUG_UNROLL").is_ok() {
                eprintln!(
                    "unroll: loop {} in {} ({})",
                    li,
                    f.name,
                    if ok { "counted" } else { "generic" }
                );
            }
        }
    }
}
