//! Verifier for unified SSA IR.
//!
//! Checks: module/function names, SSA single definition and operand bounds,
//! CFG validity and reachability, entry-block rules, phi placement and
//! predecessor coverage, dominance, instruction type/shape/dtype inference,
//! call signatures, ownership (consuming `Free`, no use-after-free or double
//! free), device agreement across tensor operands, metadata assumptions and
//! the cached effect summary.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::ir::*;
use crate::types::infer_inst_type;
use crate::{Result, UirError};

pub fn verify(module: &Module) -> Result<()> {
    let mut names: HashSet<&str> = HashSet::new();
    for f in &module.funcs {
        if !names.insert(&f.name) {
            return Err(UirError::verify(format!(
                "duplicate function name '{}'",
                f.name
            )));
        }
    }
    if let Some(entry) = &module.entry {
        if module.func_index(entry).is_none() {
            return Err(UirError::verify(format!(
                "module entry '{}' is not defined",
                entry
            )));
        }
    }
    for i in 0..module.funcs.len() {
        verify_function(module, i)?;
    }
    Ok(())
}

pub fn verify_function(module: &Module, fidx: usize) -> Result<()> {
    let func = module
        .funcs
        .get(fidx)
        .ok_or_else(|| UirError::verify(format!("function index {} out of range", fidx)))?;
    let ctx = format!("fn '{}'", func.name);
    let nvalues = func.values.len();
    let nblocks = func.blocks.len();
    if nblocks == 0 {
        return Err(UirError::verify(format!("{}: no blocks", ctx)));
    }

    // ---- parameters and value/block consistency ----
    let mut param_index: HashMap<ValueId, u32> = HashMap::new();
    for (i, p) in func.params.iter().enumerate() {
        if (*p as usize) >= nvalues {
            return Err(UirError::verify(format!(
                "{}: parameter {} references missing v{}",
                ctx, i, p
            )));
        }
        if param_index.insert(*p, i as u32).is_some() {
            return Err(UirError::verify(format!(
                "{}: parameter v{} listed twice",
                ctx, p
            )));
        }
        match &func.values[*p as usize].inst {
            Inst::Param(idx, _) if *idx as usize == i => {}
            other => {
                return Err(UirError::verify(format!(
                    "{}: params[{}] = v{} is not Param({}), found {}",
                    ctx,
                    i,
                    p,
                    i,
                    other.op_name()
                )))
            }
        }
        if func.values[*p as usize].block.is_some() {
            return Err(UirError::verify(format!(
                "{}: parameter v{} must not belong to a block",
                ctx, p
            )));
        }
    }

    let mut seen_pos: Vec<Option<(BlockId, usize)>> = vec![None; nvalues];
    for (bi, b) in func.blocks.iter().enumerate() {
        let bi = bi as BlockId;
        for (idx, v) in b.insts.iter().enumerate() {
            let vi = *v as usize;
            if vi >= nvalues {
                return Err(UirError::verify(format!(
                    "{}: bb{} references missing value v{}",
                    ctx, bi, v
                )));
            }
            if seen_pos[vi].is_some() {
                return Err(UirError::verify(format!(
                    "{}: v{} defined more than once (SSA violation)",
                    ctx, v
                )));
            }
            seen_pos[vi] = Some((bi, idx));
            if func.values[vi].block != Some(bi) {
                return Err(UirError::verify(format!(
                    "{}: v{} is listed in bb{} but its defining block is {:?}",
                    ctx, v, bi, func.values[vi].block
                )));
            }
            if matches!(func.values[vi].inst, Inst::Param(_, _)) {
                return Err(UirError::verify(format!(
                    "{}: v{} is a Param instruction listed in bb{}",
                    ctx, v, bi
                )));
            }
        }
    }
    for (vi, val) in func.values.iter().enumerate() {
        if matches!(val.inst, Inst::Param(_, _)) {
            if !param_index.contains_key(&(vi as ValueId)) {
                return Err(UirError::verify(format!(
                    "{}: v{} has a Param instruction but is not in the parameter list",
                    ctx, vi
                )));
            }
            continue;
        }
        if seen_pos[vi].is_none() {
            return Err(UirError::verify(format!(
                "{}: v{} is not defined by any block or parameter list",
                ctx, vi
            )));
        }
        match val.block {
            Some(b) if (b as usize) < nblocks => {}
            other => {
                return Err(UirError::verify(format!(
                    "{}: v{} has invalid defining block {:?}",
                    ctx, vi, other
                )))
            }
        }
    }

    // ---- CFG ----
    let mut succs: Vec<Vec<BlockId>> = Vec::with_capacity(nblocks);
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); nblocks];
    for (bi, b) in func.blocks.iter().enumerate() {
        let bi = bi as BlockId;
        let ss = b.term.successors();
        let mut uniq = Vec::new();
        for s in ss {
            if (s as usize) >= nblocks {
                return Err(UirError::verify(format!(
                    "{}: bb{} terminator targets missing bb{}",
                    ctx, bi, s
                )));
            }
            if s == 0 {
                return Err(UirError::verify(format!(
                    "{}: entry block bb0 must not have predecessors (bb{} -> bb0)",
                    ctx, bi
                )));
            }
            if !uniq.contains(&s) {
                uniq.push(s);
            }
        }
        for &s in &uniq {
            preds[s as usize].push(bi);
        }
        succs.push(uniq);
    }
    // Reachability.
    let mut reachable = vec![false; nblocks];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0 as BlockId);
    while let Some(b) = q.pop_front() {
        for &s in &succs[b as usize] {
            if !reachable[s as usize] {
                reachable[s as usize] = true;
                q.push_back(s);
            }
        }
    }
    for (bi, r) in reachable.iter().enumerate() {
        if !*r {
            return Err(UirError::verify(format!(
                "{}: CFG block bb{} is unreachable from entry",
                ctx, bi
            )));
        }
    }

    // Dominators (all blocks are reachable).
    let mut dom: Vec<HashSet<BlockId>> = vec![(0..nblocks as BlockId).collect(); nblocks];
    dom[0] = [0u32].into_iter().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..nblocks {
            let mut new_dom: Option<HashSet<BlockId>> = None;
            for &p in &preds[b] {
                let inter: HashSet<BlockId> =
                    dom[p as usize].intersection(&dom[b]).copied().collect();
                new_dom = Some(match new_dom {
                    None => inter,
                    Some(acc) => acc.intersection(&inter).copied().collect(),
                });
            }
            let mut nd = new_dom.unwrap_or_default();
            nd.insert(b as BlockId);
            if nd != dom[b] {
                dom[b] = nd;
                changed = true;
            }
        }
    }
    let dominates = |a: BlockId, b: BlockId| dom[b as usize].contains(&a);

    // ---- instruction/term checking ----
    let mut frees: HashMap<ValueId, (BlockId, usize)> = HashMap::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        let bi = bi as BlockId;
        // Phi prefix rule.
        let mut seen_non_phi = false;
        for (idx, v) in b.insts.iter().enumerate() {
            let val = &func.values[*v as usize];
            let is_phi = matches!(val.inst, Inst::Phi(_));
            if is_phi && seen_non_phi {
                return Err(UirError::verify(format!(
                    "{}: phi v{} in bb{} appears after a non-phi instruction",
                    ctx, v, bi
                )));
            }
            if !is_phi {
                seen_non_phi = true;
            }
            // Bounds of all operands.
            let declared = &val.ty;
            let inferred = infer_inst_type(module, func, &val.inst)
                .map_err(|e| UirError::verify(format!("{}: v{}: {}", ctx, v, e.message)))?;
            if &inferred != declared {
                return Err(UirError::verify(format!(
                    "{}: v{} declared type {} but instruction inferrs {}",
                    ctx, v, declared, inferred
                )));
            }
            let check_use = |u: ValueId,
                             is_phi_operand: bool,
                             pred: Option<BlockId>|
             -> Result<()> {
                let ui = u as usize;
                if ui >= nvalues {
                    return Err(UirError::verify(format!(
                        "{}: v{} in bb{} uses missing value v{}",
                        ctx, v, bi, u
                    )));
                }
                let Some((db, didx)) = seen_pos[ui] else {
                    // Parameter (verified above).
                    return Ok(());
                };
                if is_phi_operand {
                    let pred = pred.unwrap();
                    if !dominates(db, pred) {
                        return Err(UirError::verify(format!(
                            "{}: phi v{} in bb{} reads v{} from bb{} which does not dominate predecessor bb{}",
                            ctx, v, bi, u, db, pred
                        )));
                    }
                } else if db == bi {
                    if didx >= idx {
                        return Err(UirError::verify(format!(
                            "{}: v{} in bb{} uses v{} defined later (SSA dominance violation)",
                            ctx, v, bi, u
                        )));
                    }
                } else if !dominates(db, bi) {
                    return Err(UirError::verify(format!(
                        "{}: v{} in bb{} uses v{} from bb{} which does not dominate bb{}",
                        ctx, v, bi, u, db, bi
                    )));
                }
                Ok(())
            };

            match &val.inst {
                Inst::Phi(incoming) => {
                    let mut by_pred: HashMap<BlockId, ValueId> = HashMap::new();
                    for (pred, u) in incoming {
                        if (*pred as usize) >= nblocks {
                            return Err(UirError::verify(format!(
                                "{}: phi v{} has incoming from missing bb{}",
                                ctx, v, pred
                            )));
                        }
                        if !preds[bi as usize].contains(pred) {
                            return Err(UirError::verify(format!(
                                "{}: phi v{} in bb{} has incoming from bb{} which is not a predecessor",
                                ctx, v, bi, pred
                            )));
                        }
                        if by_pred.insert(*pred, *u).is_some() {
                            return Err(UirError::verify(format!(
                                "{}: phi v{} has duplicate incoming entry for bb{}",
                                ctx, v, pred
                            )));
                        }
                        check_use(*u, true, Some(*pred))?;
                    }
                    for p in &preds[bi as usize] {
                        if !by_pred.contains_key(p) {
                            return Err(UirError::verify(format!(
                                "{}: phi v{} in bb{} is missing incoming entry for predecessor bb{}",
                                ctx, v, bi, p
                            )));
                        }
                    }
                }
                other => {
                    let mut uses = Vec::new();
                    other.for_each_use(&mut |u| uses.push(u));
                    for u in uses {
                        check_use(u, false, None)?;
                    }
                    if let Inst::Free(operand) = other {
                        if frees.insert(*operand, (bi, idx)).is_some() {
                            return Err(UirError::verify(format!(
                                "{}: v{} has more than one Free (double free)",
                                ctx, operand
                            )));
                        }
                    }
                }
            }
        }
        // Terminator checks.
        match &b.term {
            Term::Br(_) | Term::Unreachable => {}
            Term::CondBr {
                cond,
                then_block: _,
                else_block: _,
            } => {
                let c = term_value_type(func, *cond, &ctx, "CondBr condition")?;
                if c != &Ty::Bool {
                    return Err(UirError::verify(format!(
                        "{}: CondBr condition v{} has type {}, expected bool",
                        ctx, cond, c
                    )));
                }
            }
            Term::Return(opt) => match opt {
                Some(v) => {
                    let t = term_value_type(func, *v, &ctx, "Return value")?;
                    if t != &func.ret_ty {
                        return Err(UirError::verify(format!(
                            "{}: Return value v{} has type {} but function returns {}",
                            ctx, v, t, func.ret_ty
                        )));
                    }
                }
                None => {
                    if func.ret_ty != Ty::None {
                        return Err(UirError::verify(format!(
                            "{}: bare Return requires return type None, declared {}",
                            ctx, func.ret_ty
                        )));
                    }
                }
            },
            Term::Throw(v) => {
                let t = term_value_type(func, *v, &ctx, "Throw value")?;
                if !matches!(t, Ty::Exception | Ty::Str | Ty::Any) {
                    return Err(UirError::verify(format!(
                        "{}: Throw operand v{} has non-exception type {}",
                        ctx, v, t
                    )));
                }
            }
        }
        // Terminator operands must obey the same SSA dominance rules as
        // instruction operands.
        let mut term_uses: Vec<ValueId> = Vec::new();
        b.term.for_each_use(&mut |u| term_uses.push(u));
        for u in term_uses {
            let ui = u as usize;
            if ui >= nvalues {
                return Err(UirError::verify(format!(
                    "{}: bb{} terminator uses missing value v{}",
                    ctx, bi, u
                )));
            }
            if let Some((db, _)) = seen_pos[ui] {
                if db != bi && !dominates(db, bi) {
                    return Err(UirError::verify(format!(
                        "{}: bb{} terminator uses v{} from bb{} which does not dominate bb{}",
                        ctx, bi, u, db, bi
                    )));
                }
            }
        }
    }

    // ---- ownership: no use-after-free ----
    let inst_uses = |v: ValueId, target: ValueId| -> bool {
        let mut bad = false;
        func.values[v as usize].inst.for_each_use(&mut |u| {
            if u == target {
                bad = true;
            }
        });
        bad
    };
    let term_uses = |b: BlockId, target: ValueId| -> bool {
        let mut bad = false;
        func.blocks[b as usize].term.for_each_use(&mut |u| {
            if u == target {
                bad = true;
            }
        });
        bad
    };
    for (fv, (fb, fidx)) in &frees {
        let (fv, fb, fidx) = (*fv, *fb, *fidx);
        // Same block after the Free.
        let b = &func.blocks[fb as usize];
        for (_idx, v) in b.insts.iter().enumerate().skip(fidx + 1) {
            if inst_uses(*v, fv) {
                return Err(UirError::verify(format!(
                    "{}: use-after-free of v{} in bb{} v{}",
                    ctx, fv, fb, v
                )));
            }
        }
        if term_uses(fb, fv) {
            return Err(UirError::verify(format!(
                "{}: use-after-free of v{} in bb{} terminator",
                ctx, fv, fb
            )));
        }
        // Any block reachable from a successor of fb.
        let mut seen = vec![false; nblocks];
        let mut dq = VecDeque::new();
        for &s in &succs[fb as usize] {
            if !seen[s as usize] {
                seen[s as usize] = true;
                dq.push_back(s);
            }
        }
        let mut cyclic_self = false;
        while let Some(rb) = dq.pop_front() {
            if rb == fb {
                cyclic_self = true;
                continue;
            }
            let rb_block = &func.blocks[rb as usize];
            for v in &rb_block.insts {
                if inst_uses(*v, fv) {
                    return Err(UirError::verify(format!(
                        "{}: use-after-free of v{} in bb{} v{}",
                        ctx, fv, rb, v
                    )));
                }
            }
            if term_uses(rb, fv) {
                return Err(UirError::verify(format!(
                    "{}: use-after-free of v{} in bb{} terminator",
                    ctx, fv, rb
                )));
            }
            for &s in &succs[rb as usize] {
                if !seen[s as usize] {
                    seen[s as usize] = true;
                    dq.push_back(s);
                }
            }
        }
        if cyclic_self {
            // fb can be re-entered after the Free; any use of the freed value
            // in fb on a later iteration is invalid.
            for (idx, v) in b.insts.iter().enumerate() {
                if idx == fidx {
                    continue;
                }
                if inst_uses(*v, fv) {
                    return Err(UirError::verify(format!(
                        "{}: v{} freed in a loop is used again in bb{} v{}",
                        ctx, fv, fb, v
                    )));
                }
            }
            if term_uses(fb, fv) {
                return Err(UirError::verify(format!(
                    "{}: v{} freed in a loop is used again in bb{} terminator",
                    ctx, fv, fb
                )));
            }
        }
    }

    // ---- metadata assumptions ----
    for a in &func.assumptions {
        match a {
            Assumption::IntRange { value, min, max } => {
                if *value as usize >= nvalues {
                    return Err(UirError::verify(format!(
                        "{}: assumption references missing v{}",
                        ctx, value
                    )));
                }
                if func.values[*value as usize].ty != Ty::Int {
                    return Err(UirError::verify(format!(
                        "{}: IntRange assumption on non-int v{}",
                        ctx, value
                    )));
                }
                if min > max {
                    return Err(UirError::verify(format!(
                        "{}: IntRange assumption has min > max",
                        ctx
                    )));
                }
            }
            Assumption::Device { value, device } => {
                match func.values.get(*value as usize).map(|v| &v.ty) {
                    Some(Ty::Tensor(t)) => {
                        if t.device != *device {
                            return Err(UirError::verify(format!(
                                "{}: Device assumption {} contradicts v{} device {}",
                                ctx, device, value, t.device
                            )));
                        }
                    }
                    _ => {
                        return Err(UirError::verify(format!(
                            "{}: Device assumption on non-tensor v{}",
                            ctx, value
                        )))
                    }
                }
            }
            Assumption::Aligned { value, bytes } => {
                if !matches!(
                    func.values.get(*value as usize).map(|v| &v.ty),
                    Some(Ty::Tensor(_))
                ) {
                    return Err(UirError::verify(format!(
                        "{}: Aligned assumption on non-tensor v{}",
                        ctx, value
                    )));
                }
                if *bytes == 0 || !bytes.is_power_of_two() {
                    return Err(UirError::verify(format!(
                        "{}: Aligned assumption byte count {} is not a power of two",
                        ctx, bytes
                    )));
                }
            }
            Assumption::PureFunction { name } => {
                if module.func_index(name).is_none() {
                    return Err(UirError::verify(format!(
                        "{}: PureFunction assumption references undefined '{}'",
                        ctx, name
                    )));
                }
            }
        }
    }

    // ---- cached effects metadata ----
    let expected = func.compute_effects();
    if func.effects != expected {
        return Err(UirError::verify(format!(
            "{}: stale effect metadata (cached {:?}, computed {:?}); call refresh_effects()",
            ctx, func.effects, expected
        )));
    }

    Ok(())
}

fn term_value_type<'a>(func: &'a Function, v: ValueId, ctx: &str, what: &str) -> Result<&'a Ty> {
    func.values
        .get(v as usize)
        .map(|x| &x.ty)
        .ok_or_else(|| UirError::verify(format!("{}: {} references missing v{}", ctx, what, v)))
}
