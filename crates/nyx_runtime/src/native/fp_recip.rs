//! Exact ordered floating-point reciprocal-sum loop specialisation.
//!
//! Recognises a counted `Range` loop with unit positive step of the shape
//!
//! ```text
//! s = s_init
//! x = x_init
//! for i in i_init .. end:          (i += 1)
//!     s = s + 1.0 / (x + i)
//!     x = x + step                 (step is a compile-time float constant)
//! ```
//!
//! and guards it with a runtime precheck.  When the precheck proves that the
//! scalar loop's floating-point operations are all exact and that every
//! denominator is a half-integer with `0 < |d| < 2^24`, a vectorised helper
//! computes the bit-identical IEEE-754 quotients without hardware division
//! and accumulates them in the original order.  Otherwise control falls back
//! to the untouched original loop, so non-matching or inexact inputs retain
//! full scalar semantics.  The accumulator is the only loop value allowed to
//! be live after the loop; `x` and `i` must be dead.

use std::collections::HashSet;

use super::ir::*;
use super::opt::remap_uses;

struct Matched {
    h: BlockId,
    exit: BlockId,
    body: BlockId,
    pre: BlockId,
    end: ValueId,
    iv_init: ValueId,
    s_init: ValueId,
    x_init: ValueId,
    step_f: f64,
}

fn phi_ops(f: &Func, v: ValueId) -> Option<Vec<(BlockId, ValueId)>> {
    match f.insts.get(&v) {
        Some(InstKind::Phi(ops)) => Some(ops.clone()),
        _ => None,
    }
}

fn phi_entries(
    ops: &[(BlockId, ValueId)],
    latch: BlockId,
    pre: BlockId,
) -> Option<(ValueId, ValueId)> {
    let mut init = None;
    let mut back = None;
    for (b, v) in ops {
        if *b == latch {
            if back.is_some() {
                return None;
            }
            back = Some(*v);
        } else if *b == pre {
            if init.is_some() {
                return None;
            }
            init = Some(*v);
        } else {
            return None;
        }
    }
    Some((init?, back?))
}

fn is_const_float(f: &Func, v: ValueId) -> Option<f64> {
    match f.insts.get(&v) {
        Some(InstKind::ConstFloat(c)) => Some(*c),
        _ => None,
    }
}

fn is_const_int(f: &Func, v: ValueId, want: i64) -> bool {
    matches!(f.insts.get(&v), Some(InstKind::ConstInt(c)) if *c == want)
}

fn add_operands(f: &Func, v: ValueId) -> Option<(ValueId, ValueId)> {
    match f.insts.get(&v) {
        Some(InstKind::Bin {
            op: BinOp::Add,
            a,
            b,
        }) => Some((*a, *b)),
        _ => None,
    }
}

fn analyze(f: &Func, li: usize) -> Option<Matched> {
    let meta = f.loops.get(li)?;
    if meta.barrier || meta.kind != LoopKind::Range {
        return None;
    }
    let (start, end, step, iv) = meta.range_iv?;
    if !is_const_int(f, step, 1) {
        return None;
    }
    let h = meta.header;
    let exit = meta.exit;
    let c = meta.cond_block;
    if h >= f.blocks.len() || exit >= f.blocks.len() || c != h {
        return None;
    }
    if !matches!(f.values[iv].rep, Rep::I64) {
        return None;
    }
    if !matches!(f.values[iv].ty, Ty::Int) {
        return None;
    }

    // Header: phis followed by the single loop-condition comparison.
    let mut header_phis: Vec<ValueId> = Vec::new();
    let mut header_other: Vec<ValueId> = Vec::new();
    for &v in &f.blocks[h].insts {
        if matches!(f.insts.get(&v), Some(InstKind::Phi(_))) {
            header_phis.push(v);
        } else {
            header_other.push(v);
        }
    }
    if header_phis.len() != 3 || header_other.len() != 1 {
        return None;
    }
    let cond_v = header_other[0];
    let (cond, then_b, else_b) = match &f.blocks[h].term {
        Term::Branch {
            cond,
            then_b,
            else_b,
        } => (*cond, *then_b, *else_b),
        _ => return None,
    };
    if cond != cond_v || else_b != exit {
        return None;
    }
    let (cmp_a, cmp_b) = match f.insts.get(&cond_v) {
        Some(InstKind::Cmp {
            op: CmpOp::Lt,
            a,
            b,
        }) => (*a, *b),
        _ => return None,
    };
    if cmp_a != iv || cmp_b != end {
        return None;
    }
    if then_b == h || then_b == exit {
        return None;
    }
    let body = then_b;
    if f.blocks[body].term != Term::Goto(h) {
        return None;
    }
    if body == c || body == h || body == exit {
        return None;
    }
    if f.blocks[body]
        .insts
        .iter()
        .any(|v| matches!(f.insts.get(v), Some(InstKind::Phi(_)) | None))
    {
        return None;
    }

    // Unique preheader outside the loop and unique latch into the header.
    let preds = f.preds();
    if preds[h].len() != 2 || !preds[h].contains(&body) {
        return None;
    }
    let pre = *preds[h].iter().find(|p| **p != body)?;
    if pre == body || pre == exit {
        return None;
    }
    if f.blocks[pre].term != Term::Goto(h) {
        return None;
    }

    // Identify the induction, accumulator and float recurrence phis.
    let mut iv_phi = None;
    let mut phi_inits: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
    for &pv in &header_phis {
        let ops = phi_ops(f, pv)?;
        if ops.len() != 2 {
            return None;
        }
        let (init, back) = phi_entries(&ops, body, pre)?;
        if pv == iv {
            iv_phi = Some((pv, init, back));
        } else if matches!(f.values[pv].rep, Rep::Float) {
            phi_inits.push((pv, init, back));
        } else {
            return None;
        }
    }
    let (_ivp, iv_init, back_iv) = iv_phi?;
    if iv_init != start {
        return None;
    }
    if phi_inits.len() != 2 {
        return None;
    }

    // Match the body computations; every body instruction must belong to the
    // recognised pattern (constants, denominator add, divide, accumulator add,
    // recurrence adds).
    let (mut a1, mut a2) = add_operands(f, back_iv)?;
    if is_const_int(f, a1, 1) {
        std::mem::swap(&mut a1, &mut a2);
    }
    if a1 != iv || !is_const_int(f, a2, 1) {
        return None;
    }

    let mut cand: Option<(ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, f64)> = None;
    for &(sp, s_init, back_s) in &phi_inits {
        let (sx, sy) = add_operands(f, back_s)?;
        let (q, s_operand) = if sx == sp {
            (sy, sx)
        } else if sy == sp {
            (sx, sy)
        } else {
            continue;
        };
        // q must be 1.0 / d with d = x_phi + iv (either operand order).
        let (num, den) = match f.insts.get(&q) {
            Some(InstKind::Bin {
                op: BinOp::Div,
                a,
                b,
            }) => (*a, *b),
            _ => continue,
        };
        if is_const_float(f, num) != Some(1.0) {
            continue;
        }
        let (da, db) = match add_operands(f, den) {
            Some(x) => x,
            None => continue,
        };
        let xp = if da == iv {
            db
        } else if db == iv {
            da
        } else {
            continue;
        };
        if !matches!(f.values[xp].rep, Rep::Float) {
            continue;
        }
        let Some((_, x_init, back_x)) = phi_inits.iter().copied().find(|(p, _, _)| *p == xp) else {
            continue;
        };
        let (xa, xb) = match add_operands(f, back_x) {
            Some(x) => x,
            None => continue,
        };
        let (xstep_val, step_f) = if xa == xp {
            match is_const_float(f, xb) {
                Some(c) => (xb, c),
                None => continue,
            }
        } else if xb == xp {
            match is_const_float(f, xa) {
                Some(c) => (xa, c),
                None => continue,
            }
        } else {
            continue;
        };
        if !matches!(f.values[q].rep, Rep::Float)
            || !matches!(f.values[den].rep, Rep::Float)
            || !matches!(f.values[sp].rep, Rep::Float)
        {
            continue;
        }
        // Ensure x step const value is marked; num/step may be defined inside
        // the body or hoisted outside it.
        cand = Some((sp, s_init, xp, x_init, num, xstep_val, step_f));
        break;
    }
    let (s_phi, s_init, x_phi, x_init, num_v, xstep_v, step_f) = cand?;

    // Every instruction in the body must be one of the matched values:
    // back_iv, back_s, back_x, den, q, plus the numerator/step constants if
    // they were materialised inside the loop.
    let mut body_expected: HashSet<ValueId> = HashSet::new();
    body_expected.insert(back_iv);
    body_expected.insert(num_v);
    body_expected.insert(xstep_v);
    for &(_, _, back) in &phi_inits {
        body_expected.insert(back);
    }
    // Recover den and q via the matched accumulator backedge.
    let back_s = phi_inits
        .iter()
        .find(|(p, _, _)| *p == s_phi)
        .map(|(_, _, b)| *b)?;
    body_expected.insert(back_s);
    let (sx, sy) = add_operands(f, back_s)?;
    let q = if sx == s_phi { sy } else { sx };
    body_expected.insert(q);
    let den = match f.insts.get(&q) {
        Some(InstKind::Bin {
            op: BinOp::Div, b, ..
        }) => *b,
        _ => return None,
    };
    body_expected.insert(den);
    // Verify the exact body instruction membership.
    for &v in &f.blocks[body].insts {
        if !body_expected.contains(&v) {
            return None;
        }
    }
    // All matched non-constant instructions must actually live in the body.
    for &v in &[back_iv, back_s] {
        if !f.blocks[body].insts.contains(&v) {
            return None;
        }
    }
    if !f.blocks[body].insts.contains(&den) || !f.blocks[body].insts.contains(&q) {
        return None;
    }
    // SSA leak check: loop-defined values may only escape through exit phis
    // that receive the accumulator from the header edge.
    let mut loop_defs: HashSet<ValueId> = HashSet::new();
    for &v in &f.blocks[h].insts {
        loop_defs.insert(v);
    }
    for &v in &f.blocks[body].insts {
        loop_defs.insert(v);
    }
    for (bi, blk) in f.blocks.iter().enumerate() {
        if bi == h || bi == body {
            continue;
        }
        if bi == exit {
            for &v in &blk.insts {
                if let Some(InstKind::Phi(ops)) = f.insts.get(&v) {
                    let mut from_h = 0;
                    for (pb, ov) in ops {
                        if *pb == h {
                            from_h += 1;
                            if *ov != s_phi {
                                return None;
                            }
                        } else if loop_defs.contains(ov) {
                            return None;
                        }
                    }
                    if from_h != 1 {
                        return None;
                    }
                    continue;
                }
                let mut uses = Vec::new();
                if let Some(k) = f.insts.get(&v) {
                    let mut kk = k.clone();
                    remap_uses(&mut kk, &mut |x| {
                        uses.push(x);
                        x
                    });
                }
                if uses.iter().any(|u| loop_defs.contains(u)) {
                    return None;
                }
            }
        } else {
            for &v in &blk.insts {
                if let Some(k) = f.insts.get(&v) {
                    let mut uses = Vec::new();
                    let mut kk = k.clone();
                    remap_uses(&mut kk, &mut |x| {
                        uses.push(x);
                        x
                    });
                    if uses.iter().any(|u| loop_defs.contains(u)) {
                        return None;
                    }
                }
            }
        }
        let term_uses: Vec<ValueId> = match &blk.term {
            Term::Branch { cond, .. } => vec![*cond],
            Term::Return(Some(v)) => vec![*v],
            _ => Vec::new(),
        };
        if term_uses.iter().any(|u| loop_defs.contains(u)) {
            return None;
        }
    }

    Some(Matched {
        h,
        exit,
        body,
        pre,
        end,
        iv_init,
        s_init,
        x_init,
        step_f,
    })
}

fn apply(f: &mut Func, m: &Matched) {
    let guard = f.new_block("recip_guard");
    let fast = f.new_block("recip_fast");

    // The original preheader edge now targets the guard block, so rename the
    // incoming block for every header phi on that edge.
    for &pv in &f.blocks[m.h].insts.clone() {
        if let Some(InstKind::Phi(ops)) = f.inst_mut(pv) {
            for (pb, _) in ops.iter_mut() {
                if *pb == m.pre {
                    *pb = guard;
                }
            }
        }
    }

    let step_v = f.new_value(Ty::Float);
    f.values[step_v].rep = Rep::Float;
    f.set_inst(step_v, InstKind::ConstFloat(m.step_f));
    f.blocks[guard].insts.push(step_v);

    let ok_v = f.new_value(Ty::Bool);
    f.values[ok_v].rep = Rep::Bool;
    f.set_inst(
        ok_v,
        InstKind::Builtin {
            kind: Builtin::RecipApOk,
            args: vec![m.x_init, step_v, m.iv_init, m.end],
        },
    );
    f.blocks[guard].insts.push(ok_v);
    f.blocks[guard].term = Term::Branch {
        cond: ok_v,
        then_b: fast,
        else_b: m.h,
    };

    let s_new = f.new_value(Ty::Float);
    f.values[s_new].rep = Rep::Float;
    f.set_inst(
        s_new,
        InstKind::Builtin {
            kind: Builtin::RecipApSum,
            args: vec![m.s_init, m.x_init, step_v, m.iv_init, m.end],
        },
    );
    f.blocks[fast].insts.push(s_new);
    f.blocks[fast].term = Term::Goto(m.exit);

    // Every exit phi receives the accumulator from the header edge; route the
    // fast path's value through the same phis.
    let exit_phis: Vec<ValueId> = f.blocks[m.exit]
        .insts
        .iter()
        .copied()
        .filter(|v| matches!(f.insts.get(v), Some(InstKind::Phi(_))))
        .collect();
    for pv in exit_phis {
        if let Some(InstKind::Phi(ops)) = f.inst_mut(pv) {
            ops.push((fast, s_new));
        }
    }

    f.blocks[m.pre].term = Term::Goto(guard);
}

/// Apply the guarded reciprocal-sum specialisation to every eligible loop.
pub fn optimize_recip_loops(module: &mut IrModule) {
    if std::env::var("NYXO_NO_FP_RECIP").is_ok() {
        return;
    }
    for f in &mut module.funcs {
        for li in 0..f.loops.len() {
            if let Some(m) = analyze(f, li) {
                if std::env::var("NYXO_DEBUG_FP").is_ok() {
                    eprintln!("fp_recip: specialised loop {} in {}", li, f.name);
                }
                apply(f, &m);
            }
        }
    }
}
