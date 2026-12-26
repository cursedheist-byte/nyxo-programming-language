//! Optimisation passes for the native AOT IR.

use std::collections::{HashMap, HashSet};

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use super::ir::*;
use super::types::default_rep_for_ty;

// ---------------------------------------------------------------------------
// Constant folding / algebraic simplification / copy propagation
// ---------------------------------------------------------------------------

fn const_bigint(f: &Func, v: ValueId) -> Option<BigInt> {
    match f.insts.get(&v)? {
        InstKind::ConstInt(i) => Some(BigInt::from(*i)),
        InstKind::ConstBigInt(s) => s.parse::<BigInt>().ok(),
        InstKind::Copy(src) => const_bigint(f, *src),
        _ => None,
    }
}

fn const_int(f: &Func, v: ValueId) -> Option<i64> {
    match f.insts.get(&v)? {
        InstKind::ConstInt(i) => Some(*i),
        InstKind::Copy(src) => const_int(f, *src),
        _ => None,
    }
}

fn is_int_value(f: &Func, v: ValueId) -> bool {
    matches!(f.values[v].ty, Ty::Int | Ty::Bool)
}

fn big_to_inst(b: BigInt) -> InstKind {
    match b.to_i64() {
        Some(i) => InstKind::ConstInt(i),
        None => InstKind::ConstBigInt(b.to_string()),
    }
}

fn eval_big_bin(op: BinOp, a: &BigInt, b: &BigInt) -> Option<BigInt> {
    match op {
        BinOp::Add => Some(a + b),
        BinOp::Sub => Some(a - b),
        BinOp::Mul => Some(a * b),
        BinOp::FloorDiv => {
            if b.is_zero() {
                None
            } else {
                // Python floor division
                let (q, r) = (a / b, a % b);
                if !r.is_zero() && ((r < BigInt::zero()) != (b < &BigInt::zero())) {
                    Some(q - 1)
                } else {
                    Some(q)
                }
            }
        }
        BinOp::Mod => {
            if b.is_zero() {
                None
            } else {
                let r = a % b;
                if !r.is_zero() && ((r < BigInt::zero()) != (b < &BigInt::zero())) {
                    Some(r + b)
                } else {
                    Some(r)
                }
            }
        }
        BinOp::LShift => {
            let sh = b.to_i64()?;
            if !(0..=4096).contains(&sh) {
                return None;
            }
            Some(a << (sh as usize))
        }
        BinOp::RShift => {
            let sh = b.to_i64()?;
            if !(0..=4096).contains(&sh) {
                return None;
            }
            // Python right shift is arithmetic floor shift.
            Some(a >> (sh as usize))
        }
        BinOp::BitAnd => Some(a & b),
        BinOp::BitOr => Some(a | b),
        BinOp::BitXor => Some(a ^ b),
        BinOp::Pow => {
            let e = b.to_i64()?;
            if (0..=128).contains(&e) {
                Some(a.pow(e as u32))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn fold_func(f: &mut Func) {
    let nvals = f.values.len();
    for v in 0..nvals {
        let kind = match f.insts.get(&v) {
            Some(k) => k.clone(),
            None => continue,
        };
        let new_kind: Option<InstKind> = match &kind {
            InstKind::Bin { op, a, b } => fold_bin(f, *op, *a, *b),
            InstKind::Un { op, a } => fold_un(f, *op, *a, v),
            InstKind::Cmp { op, a, b } => fold_cmp(f, *op, *a, *b),
            InstKind::Truthy { val } => {
                if matches!(f.values[*val].ty, Ty::Bool) {
                    Some(InstKind::Copy(*val))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(k) = new_kind {
            f.insts.insert(v, k);
        }
    }
    // Propagate copies transitively.
    let mut resolve: Vec<ValueId> = (0..nvals).collect();
    fn find(resolve: &mut Vec<ValueId>, mut v: ValueId) -> ValueId {
        while resolve[v] != v {
            let n = resolve[v];
            resolve[v] = resolve[resolve[n]];
            v = resolve[v];
        }
        v
    }
    for v in 0..nvals {
        if let Some(InstKind::Copy(src)) = f.insts.get(&v).cloned() {
            let r = find(&mut resolve, src);
            resolve[v] = r;
        }
    }
    if resolve.iter().enumerate().any(|(i, r)| i != *r) {
        for inst in f.insts.values_mut() {
            remap_uses(inst, &mut |x| find(&mut resolve, x));
        }
        for blk in &mut f.blocks {
            if let Term::Branch { cond, .. } = &mut blk.term {
                *cond = find(&mut resolve, *cond);
            }
            if let Term::Return(Some(rv)) = &mut blk.term {
                *rv = find(&mut resolve, *rv);
            }
        }
    }
}

fn replace_uses(inst: &mut InstKind, old: ValueId, new: ValueId) {
    let mut f = |x: ValueId| if x == old { new } else { x };
    remap_uses(inst, &mut f);
}

fn remap_uses<F: FnMut(ValueId) -> ValueId>(inst: &mut InstKind, f: &mut F) {
    match inst {
        InstKind::Phi(ops) => {
            for (_, v) in ops.iter_mut() {
                *v = f(*v);
            }
        }
        InstKind::Bin { a, b, .. } | InstKind::Cmp { a, b, .. } => {
            *a = f(*a);
            *b = f(*b);
        }
        InstKind::Un { a, .. } | InstKind::Truthy { val: a } | InstKind::Copy(a) => {
            *a = f(*a);
        }
        InstKind::LoadGlobal { .. } | InstKind::ConstInt(_) | InstKind::ConstBigInt(_)
        | InstKind::ConstFloat(_) | InstKind::ConstBool(_) | InstKind::ConstStr(_)
        | InstKind::ConstNone | InstKind::Undef => {}
        InstKind::StoreGlobal { val, .. } => *val = f(*val),
        InstKind::Call { args, .. } | InstKind::Builtin { args, .. } => {
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        InstKind::MethodCall { obj, args, .. } => {
            *obj = f(*obj);
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        InstKind::MakeList { elems } | InstKind::MakeSet { elems } => {
            for e in elems.iter_mut() {
                *e = f(*e);
            }
        }
        InstKind::MakeDict { pairs } => {
            for (k, v) in pairs.iter_mut() {
                *k = f(*k);
                *v = f(*v);
            }
        }
        InstKind::MakeObject { args, .. } => {
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        InstKind::GetAttr { obj, .. } => *obj = f(*obj),
        InstKind::SetAttr { obj, val, .. } => {
            *obj = f(*obj);
            *val = f(*val);
        }
        InstKind::GetItem { obj, key } => {
            *obj = f(*obj);
            *key = f(*key);
        }
        InstKind::SetItem { obj, key, val } => {
            *obj = f(*obj);
            *key = f(*key);
            *val = f(*val);
        }
        InstKind::DelItem { obj, key } => {
            *obj = f(*obj);
            *key = f(*key);
        }
        InstKind::BigMulLow { a, b, .. } => {
            *a = f(*a);
            *b = f(*b);
        }
        InstKind::BigAddLow { a, b, .. } => {
            *a = f(*a);
            *b = f(*b);
        }
        InstKind::BigMulSmallAddLow { a, add, .. } => {
            *a = f(*a);
            *add = f(*add);
        }
    }
}

fn fold_bin(f: &Func, op: BinOp, a: ValueId, b: ValueId) -> Option<InstKind> {
    let ta = f.values[a].ty.clone();
    let tb = f.values[b].ty.clone();
    // String constant folding
    if let (InstKind::ConstStr(sa), InstKind::ConstStr(sb)) =
        (f.insts.get(&a)?, f.insts.get(&b)?)
    {
        if op == BinOp::Add {
            return Some(InstKind::ConstStr(format!("{}{}", sa, sb)));
        }
    }
    // Algebraic identities for numeric types
    let ca = const_int(f, a);
    let cb = const_int(f, b);
    if let Some(ca) = ca {
        match (op, ca) {
            (BinOp::Add, 0) => return Some(InstKind::Copy(b)),
            (BinOp::Mul, 1) => return Some(InstKind::Copy(b)),
            (BinOp::Mul, 0) if !matches!(tb, Ty::Float | Ty::Any) => {
                return Some(InstKind::ConstInt(0))
            }
            (BinOp::BitOr, 0) | (BinOp::BitXor, 0) => return Some(InstKind::Copy(b)),
            (BinOp::LShift, 0) | (BinOp::RShift, 0) => return Some(InstKind::Copy(b)),
            _ => {}
        }
    }
    if let Some(cb) = cb {
        match (op, cb) {
            (BinOp::Add, 0) => return Some(InstKind::Copy(a)),
            (BinOp::Sub, 0) => return Some(InstKind::Copy(a)),
            (BinOp::Mul, 1) => return Some(InstKind::Copy(a)),
            (BinOp::Mul, 0) if !matches!(ta, Ty::Float | Ty::Any) => {
                return Some(InstKind::ConstInt(0))
            }
            (BinOp::BitOr, 0) | (BinOp::BitXor, 0) => return Some(InstKind::Copy(a)),
            (BinOp::LShift, 0) | (BinOp::RShift, 0) => return Some(InstKind::Copy(a)),
            _ => {}
        }
    }
    // Integer constant folding (promotes beyond i64 into BigInt literals).
    if matches!(ta, Ty::Int | Ty::Bool) && matches!(tb, Ty::Int | Ty::Bool) {
        if let (Some(ba), Some(bb)) = (const_bigint(f, a), const_bigint(f, b)) {
            if let Some(r) = eval_big_bin(op, &ba, &bb) {
                return Some(big_to_inst(r));
            }
        }
    }
    // Float constant folding
    if let (Some(fa), Some(fb)) = (const_float(f, a), const_float(f, b)) {
        let r = match op {
            BinOp::Add => Some(fa + fb),
            BinOp::Sub => Some(fa - fb),
            BinOp::Mul => Some(fa * fb),
            BinOp::Div => Some(fa / fb),
            BinOp::FloorDiv => Some((fa / fb).floor()),
            BinOp::Mod => {
                let r = fa % fb;
                Some(if r != 0.0 && ((r < 0.0) != (fb < 0.0)) {
                    r + fb
                } else {
                    r
                })
            }
            _ => None,
        };
        if let Some(r) = r {
            return Some(InstKind::ConstFloat(r));
        }
    }
    None
}

fn const_float(f: &Func, v: ValueId) -> Option<f64> {
    match f.insts.get(&v)? {
        InstKind::ConstFloat(x) => Some(*x),
        InstKind::ConstInt(i) => Some(*i as f64),
        InstKind::Copy(src) => const_float(f, *src),
        _ => None,
    }
}

fn fold_un(f: &Func, op: UnOp, a: ValueId, _v: ValueId) -> Option<InstKind> {
    match op {
        UnOp::Pos => Some(InstKind::Copy(a)),
        UnOp::Neg => {
            if let Some(b) = const_bigint(f, a) {
                return Some(big_to_inst(-b));
            }
            if let Some(x) = const_float(f, a) {
                return Some(InstKind::ConstFloat(-x));
            }
            None
        }
        UnOp::Not => {
            if let Some(c) = match f.insts.get(&a)? {
                InstKind::ConstBool(c) => Some(*c),
                _ => None,
            } {
                return Some(InstKind::ConstBool(!c));
            }
            if let Some(InstKind::Un {
                op: UnOp::Not,
                a: inner,
            }) = f.insts.get(&a)
            {
                return Some(InstKind::Copy(*inner));
            }
            None
        }
        UnOp::Invert => {
            if let Some(b) = const_bigint(f, a) {
                return Some(big_to_inst(!b));
            }
            None
        }
    }
}

fn fold_cmp(f: &Func, op: CmpOp, a: ValueId, b: ValueId) -> Option<InstKind> {
    if let (Some(ca), Some(cb)) = (const_bigint(f, a), const_bigint(f, b)) {
        if matches!(f.values[a].ty, Ty::Int | Ty::Bool)
            && matches!(f.values[b].ty, Ty::Int | Ty::Bool)
        {
            let r = match op {
                CmpOp::Eq | CmpOp::Is => ca == cb,
                CmpOp::NotEq | CmpOp::IsNot => ca != cb,
                CmpOp::Lt => ca < cb,
                CmpOp::LtE => ca <= cb,
                CmpOp::Gt => ca > cb,
                CmpOp::GtE => ca >= cb,
                _ => return None,
            };
            return Some(InstKind::ConstBool(r));
        }
    }
    if let (Some(fa), Some(fb)) = (const_float(f, a), const_float(f, b)) {
        if matches!(f.values[a].ty, Ty::Float) && matches!(f.values[b].ty, Ty::Float) {
            let r = match op {
                CmpOp::Eq => fa == fb,
                CmpOp::NotEq => fa != fb,
                CmpOp::Lt => fa < fb,
                CmpOp::LtE => fa <= fb,
                CmpOp::Gt => fa > fb,
                CmpOp::GtE => fa >= fb,
                _ => return None,
            };
            return Some(InstKind::ConstBool(r));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Devirtualisation + inlining
// ---------------------------------------------------------------------------

fn devirt_methods(module: &mut IrModule) {
    let class_methods: HashMap<(String, String), String> = module
        .classes
        .iter()
        .flat_map(|c| {
            c.methods
                .iter()
                .map(move |(m, ir)| ((c.name.clone(), m.clone()), ir.clone()))
        })
        .collect();
    for f in &mut module.funcs {
        let nvals = f.values.len();
        for v in 0..nvals {
            let newk = match f.insts.get(&v) {
                Some(InstKind::MethodCall { obj, method, args }) => {
                    if let Ty::Object(c) = f.values[*obj].ty.clone() {
                        if let Some(ir) = class_methods.get(&(c.clone(), method.clone())) {
                            let mut all = vec![*obj];
                            all.extend(args.iter().cloned());
                            Some(InstKind::Call {
                                func: ir.clone(),
                                args: all,
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(k) = newk {
                f.insts.insert(v, k);
            }
        }
    }
}

/// Inline single-block callees (e.g. small methods and pure helpers).  Multi-
/// block functions are left as calls and are inlined by the C compiler.
fn inline_small(module: &mut IrModule) {
    let funcs: HashMap<String, Func> = module
        .funcs
        .iter()
        .map(|f| (f.name.clone(), f.clone()))
        .collect();
    for f in &mut module.funcs {
        if f.name == "__main__" {
            // still inline in main
        }
        let nvals = f.values.len();
        for v in 0..nvals {
            let (fname, args) = match f.insts.get(&v) {
                Some(InstKind::Call { func, args }) => (func.clone(), args.clone()),
                _ => continue,
            };
            if fname == f.name {
                continue;
            }
            let callee = match funcs.get(&fname) {
                Some(c) => c,
                None => continue,
            };
            if callee.is_main || callee.blocks.len() != 1 || !callee.loops.is_empty() {
                continue;
            }
            if callee.param_values.len() != args.len() {
                continue;
            }
            if callee.values.len() > 60 {
                continue;
            }
            // Callee must not call itself.
            let self_rec = callee
                .insts
                .values()
                .any(|k| matches!(k, InstKind::Call { func, .. } if *func == fname));
            if self_rec {
                continue;
            }
            let retv = match &callee.blocks[0].term {
                Term::Return(Some(rv)) => *rv,
                _ => continue,
            };
            // Find where the call instruction sits in its block.
            let mut loc: Option<(BlockId, usize)> = None;
            'find: for (bi, blk) in f.blocks.iter().enumerate() {
                for (ii, val) in blk.insts.iter().enumerate() {
                    if *val == v {
                        loc = Some((bi, ii));
                        break 'find;
                    }
                }
            }
            let (bi, ii) = match loc {
                Some(x) => x,
                None => continue,
            };
            // Clone callee values into caller.
            let mut map: HashMap<ValueId, ValueId> = HashMap::new();
            for (i, pv) in callee.param_values.iter().enumerate() {
                map.insert(*pv, args[i]);
            }
            let mut insert_at = ii + 1;
            let mut ordered: Vec<ValueId> = Vec::new();
            for blk in &callee.blocks {
                for cv in &blk.insts {
                    ordered.push(*cv);
                }
            }
            for cv in ordered {
                let ck = match callee.insts.get(&cv) {
                    Some(k) => k.clone(),
                    None => continue,
                };
                if matches!(ck, InstKind::Phi(_) | InstKind::Undef) {
                    // Undef becomes a zero constant-ish placeholder: reuse arg-less Undef
                    let nv = f.new_value(callee.values[cv].ty.clone());
                    f.insts.insert(nv, InstKind::Undef);
                    map.insert(cv, nv);
                    f.blocks[bi].insts.insert(insert_at, nv);
                    insert_at += 1;
                    continue;
                }
                let mut nk = ck.clone();
                remap_uses(&mut nk, &mut |x| *map.get(&x).unwrap_or(&x));
                let nv = f.new_value(callee.values[cv].ty.clone());
                f.values[nv].debug_name = callee.values[cv].debug_name.clone();
                f.insts.insert(nv, nk);
                f.blocks[bi].insts.insert(insert_at, nv);
                insert_at += 1;
                map.insert(cv, nv);
            }
            let ret_mapped = *map.get(&retv).unwrap_or(&retv);
            f.insts.insert(v, InstKind::Copy(ret_mapped));
        }
    }
    // Inlining is repeated by the driver until fixpoint.
}

pub fn inline_pass(module: &mut IrModule) {
    for _ in 0..8 {
        let before: usize = module.funcs.iter().map(|f| f.values.len()).fold(0usize, |a, b| a + b);
        inline_small(module);
        let after: usize = module.funcs.iter().map(|f| f.values.len()).fold(0usize, |a, b| a + b);
        if after == before {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Dead code elimination
// ---------------------------------------------------------------------------

fn has_side_effect(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::Call { .. }
            | InstKind::MethodCall { .. }
            | InstKind::Builtin { .. }
            | InstKind::StoreGlobal { .. }
            | InstKind::SetAttr { .. }
            | InstKind::SetItem { .. }
            | InstKind::DelItem { .. }
            | InstKind::MakeObject { .. }
    )
}

fn collect_operands(kind: &InstKind, out: &mut Vec<ValueId>) {
    let mut f = |x: ValueId| {
        out.push(x);
        x
    };
    let mut k = kind.clone();
    remap_uses(&mut k, &mut f);
    match &k {
        InstKind::Phi(ops) => {
            // operand values collected above
            let _ = ops;
        }
        _ => {}
    }
}

fn dce_func(f: &mut Func) {
    let mut live: HashSet<ValueId> = HashSet::new();
    let mut work: Vec<ValueId> = Vec::new();
    // Roots: side-effecting instructions, terminators, phis at blocks that
    // contain live instructions (approximate: mark all phis of blocks that are
    // reachable from entry, then iterate).
    for blk in &f.blocks {
        match &blk.term {
            Term::Branch { cond, .. } => work.push(*cond),
            Term::Return(Some(rv)) => work.push(*rv),
            _ => {}
        }
        for v in &blk.insts {
            if let Some(k) = f.insts.get(v) {
                if has_side_effect(k) {
                    // Builtin::RangeCond and other pure builtins are not side
                    // effects; restrict side-effecting builtins.
                    let eff = match k {
                        InstKind::Builtin { kind, .. } => matches!(
                            kind,
                            Builtin::Print
                                | Builtin::Raise
                                | Builtin::OsRemove
                                | Builtin::ListAppend
                                | Builtin::Open
                        ),
                        _ => true,
                    };
                    if eff {
                        work.push(*v);
                    }
                }
            }
        }
    }
    while let Some(v) = work.pop() {
        if !live.insert(v) {
            continue;
        }
        if let Some(k) = f.insts.get(&v) {
            let mut ops = Vec::new();
            collect_operands(k, &mut ops);
            for o in ops {
                work.push(o);
            }
        }
    }
    // Keep phis whose value is live; also keep phi operands from all preds by
    // keeping operand definitions when their phi is live (collected above).
    let mut phi_live: HashSet<ValueId> = HashSet::new();
    for blk in &f.blocks {
        for v in &blk.insts {
            if live.contains(v) {
                if let Some(InstKind::Phi(ops)) = f.insts.get(v) {
                    for (_, o) in ops {
                        work.push(*o);
                    }
                }
            }
        }
    }
    while let Some(v) = work.pop() {
        if !live.insert(v) {
            continue;
        }
        if let Some(k) = f.insts.get(&v) {
            let mut ops = Vec::new();
            collect_operands(k, &mut ops);
            for o in ops {
                work.push(o);
            }
        }
    }
    let _ = &mut phi_live;
    for blk in &mut f.blocks {
        blk.insts.retain(|v| live.contains(v));
    }
}

pub fn dce_pass(module: &mut IrModule) {
    for f in &mut module.funcs {
        dce_func(f);
    }
}

/// Constant folding + algebraic simplification + DCE for all functions.
pub fn fold_pass(module: &mut IrModule) {
    for _ in 0..4 {
        for f in &mut module.funcs {
            fold_func(f);
        }
        // Re-run once more after copies introduced new constants.
    }
    dce_pass(module);
}

/// Give every value a default representation from its inferred type.  Range
/// analysis and other passes refine integer and container representations.
pub fn assign_default_reps(module: &mut IrModule) {
    for f in &mut module.funcs {
        let tys: Vec<Ty> = f.values.iter().map(|v| v.ty.clone()).collect();
        for (i, t) in tys.iter().enumerate() {
            f.values[i].rep = default_rep_for_ty(t);
        }
        for i in 0..f.param_values.len() {
            f.param_tys[i] = tys[f.param_values[i]].clone();
        }
        f.ret_ty = f.ret_ty.clone();
        f.ret_rep = default_rep_for_ty(&f.ret_ty);
    }
    for c in &mut module.classes {
        for (name, ty) in &c.fields {
            let r = default_rep_for_ty(ty);
            c.field_rep.insert(name.clone(), r);
        }
    }
    for g in &mut module.globals {
        g.rep = default_rep_for_ty(&g.ty);
    }
}

fn container_elem_rep(t: &Ty, list_int_i64: bool) -> Rep {
    match t {
        Ty::Int => {
            if list_int_i64 {
                Rep::I64
            } else {
                Rep::Big
            }
        }
        Ty::Float => Rep::Float,
        Ty::Bool => Rep::Bool,
        Ty::Str => Rep::Str,
        Ty::List(e) => Rep::List(Box::new(container_elem_rep(e, list_int_i64))),
        Ty::Dict(_, _) => Rep::Dict(Box::new(Rep::Big), Box::new(Rep::Big)),
        Ty::Set(_) => Rep::Set(Box::new(Rep::Big)),
        Ty::Object(c) => Rep::Object(c.clone()),
        Ty::File => Rep::File,
        _ => Rep::Any,
    }
}

fn rep_for_ty(t: &Ty, list_int_i64: bool) -> Rep {
    match t {
        Ty::Int => Rep::Big,
        Ty::Bool => Rep::Bool,
        Ty::Float => Rep::Float,
        Ty::Str => Rep::Str,
        Ty::File => Rep::File,
        Ty::None => Rep::None,
        Ty::List(e) => Rep::List(Box::new(container_elem_rep(e, list_int_i64))),
        Ty::Dict(_, _) => Rep::Dict(Box::new(Rep::Big), Box::new(Rep::Big)),
        Ty::Set(_) => Rep::Set(Box::new(Rep::Big)),
        Ty::Tuple(_) => Rep::List(Box::new(Rep::Any)),
        Ty::Object(c) => Rep::Object(c.clone()),
        Ty::Unknown | Ty::Undef | Ty::Any => Rep::Any,
    }
}

pub fn assign_reps(module: &mut IrModule, ranges: &super::range::ModuleRanges) {
    let list_int_i64 = matches!(ranges.list_int, super::range::SumRange::Range(r) if r.fits_i64());
    for gi in 0..module.globals.len() {
        let ty = module.globals[gi].ty.clone();
        module.globals[gi].rep = rep_for_ty(&ty, list_int_i64);
    }
    for fi in 0..module.funcs.len() {
        let ret_range = ranges.ret_per_func.get(fi).copied();
        let ret_ty = module.funcs[fi].ret_ty.clone();
        let f = &mut module.funcs[fi];
        let n = f.values.len();
        for v in 0..n {
            let ty = f.values[v].ty.clone();
            let mut rep = rep_for_ty(&ty, list_int_i64);
            if matches!(ty, Ty::Int) {
                let fits = ranges
                    .per_func
                    .get(fi)
                    .and_then(|vr| vr.get(v).copied().flatten())
                    .map(|r| r.fits_i64())
                    .unwrap_or(false);
                rep = if fits { Rep::I64 } else { Rep::Big };
            }
            f.values[v].rep = rep;
        }
        f.param_tys = f
            .param_values
            .iter()
            .map(|p| f.values[*p].ty.clone())
            .collect();
        f.ret_rep = if matches!(ret_ty, Ty::Int) {
            let fits = ret_range
                .and_then(|s| s.opt())
                .map(|r| r.fits_i64())
                .unwrap_or(false);
            if f.is_main {
                Rep::None
            } else if fits {
                Rep::I64
            } else {
                Rep::Big
            }
        } else if f.is_main {
            Rep::None
        } else {
            rep_for_ty(&ret_ty, list_int_i64)
        };
    }
    for ci in 0..module.classes.len() {
        let fields = module.classes[ci].fields.clone();
        let mut frep = HashMap::new();
        for (fi, (name, ty)) in fields.iter().enumerate() {
            let mut rep = rep_for_ty(ty, list_int_i64);
            if matches!(ty, Ty::Int) {
                let fits = ranges
                    .fields
                    .get(&(ci, fi))
                    .copied()
                    .and_then(|s| s.opt())
                    .map(|r| r.fits_i64())
                    .unwrap_or(false);
                rep = if fits { Rep::I64 } else { Rep::Big };
            }
            frep.insert(name.clone(), rep);
        }
        module.classes[ci].field_rep = frep;
    }
}

/// After representations are assigned, specialise iteration helpers:
/// string iteration compares the byte offset against the *byte* length, while
/// `len(s)` elsewhere keeps codepoint semantics.  List iteration keeps the
/// codepoint `Len` builtin for `StrBytesLen` only on string iterables.
fn fix_iter_builtins(module: &mut IrModule) {
    for f in &mut module.funcs {
        let mut changes: Vec<(ValueId, InstKind)> = Vec::new();
        for meta in &f.loops {
            let it = match meta.iterable {
                Some(v) => v,
                None => continue,
            };
            let is_str = matches!(f.values[it].rep, Rep::Str);
            // Find the condition comparison in the loop condition block and
            // rewrite its bound if it is `Len(iterable)`.
            let cond_vals: Vec<ValueId> = f
                .blocks
                .get(meta.cond_block)
                .map(|b| b.insts.clone())
                .unwrap_or_default();
            for cv in cond_vals {
                let bound = match f.insts.get(&cv) {
                    Some(InstKind::Cmp { op: CmpOp::Lt, b, .. }) => Some(*b),
                    Some(InstKind::Cmp { op: CmpOp::LtE, b, .. }) => Some(*b),
                    _ => None,
                };
                let bound = match bound {
                    Some(b) => b,
                    None => continue,
                };
                if let Some(InstKind::Builtin { kind: Builtin::Len, args }) = f.insts.get(&bound) {
                    if args.len() == 1 && args[0] == it && is_str {
                        changes.push((
                            bound,
                            InstKind::Builtin {
                                kind: Builtin::StrBytesLen,
                                args: args.clone(),
                            },
                        ));
                    }
                }
            }
        }
        for (v, k) in changes {
            f.insts.insert(v, k);
        }
    }
}

/// Run optimisation passes that must precede range analysis, then analyse
/// ranges and assign representations.
pub fn optimize_and_assign(module: &mut IrModule) {
    devirt_methods(module);
    inline_pass(module);
    fold_pass(module);
    let ranges = super::range::analyze_module(module);
    assign_reps(module, &ranges);
    fix_iter_builtins(module);
}
