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

pub(crate) fn remap_uses<F: FnMut(ValueId) -> ValueId>(inst: &mut InstKind, f: &mut F) {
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
        InstKind::AiCall { args, kwargs, .. } => {
            for a in args.iter_mut() {
                *a = f(*a);
            }
            for (_, v) in kwargs.iter_mut() {
                *v = f(*v);
            }
        }
        InstKind::AiMethod { obj, args, kwargs, .. } => {
            *obj = f(*obj);
            for a in args.iter_mut() {
                *a = f(*a);
            }
            for (_, v) in kwargs.iter_mut() {
                *v = f(*v);
            }
        }
        InstKind::AiFused { inputs, .. } => {
            for x in inputs.iter_mut() {
                *x = f(*x);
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
        InstKind::GetItem { obj, key } | InstKind::GetItemUnchecked { obj, key } => {
            *obj = f(*obj);
            *key = f(*key);
        }
        InstKind::SetItem { obj, key, val } | InstKind::SetItemUnchecked { obj, key, val } => {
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
        InstKind::BigMulAddLow { a, b, add, .. } => {
            *a = f(*a);
            *b = f(*b);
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
    // Algebraic identities for numeric types.  `Ty::Any` values may be
    // tensors, where `+ 0` / `* 1` etc. are elementwise operations with
    // rounding/normalisation semantics (and `| 0`, `<< 0` are type errors), so
    // identities only apply to statically known numeric operands.
    let ca = const_int(f, a);
    let cb = const_int(f, b);
    if !matches!(ta, Ty::Any) && !matches!(tb, Ty::Any) {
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
            | InstKind::AiCall { .. }
            | InstKind::AiMethod { .. }
            | InstKind::AiFused { .. }
            | InstKind::Builtin { .. }
            | InstKind::StoreGlobal { .. }
            | InstKind::SetAttr { .. }
            | InstKind::SetItem { .. }
            | InstKind::SetItemUnchecked { .. }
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
                                | Builtin::StrSplitCount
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

#[derive(Clone)]
struct RepMap {
    list_int: Rep,
}

impl RepMap {
    /// Representation for a value nested inside a container whose integer
    /// element representation is `int_rep`.
    fn elem(&self, t: &Ty, int_rep: &Rep) -> Rep {
        match t {
            Ty::Int => int_rep.clone(),
            Ty::Float => Rep::Float,
            Ty::Bool => Rep::Bool,
            Ty::Str => Rep::Str,
            Ty::List(e) => Rep::List(Box::new(self.elem(e, &self.list_int))),
            Ty::Dict(k, v) => Rep::Dict(
                Box::new(self.elem(k, &Rep::Big)),
                Box::new(self.elem(v, &Rep::Big)),
            ),
            Ty::Set(_) => Rep::Set(Box::new(Rep::Big)),
            Ty::Object(c) => Rep::Object(c.clone()),
            Ty::File => Rep::File,
            Ty::None => Rep::None,
            Ty::Tuple(_) => Rep::List(Box::new(Rep::Any)),
            _ => Rep::Any,
        }
    }

    fn ty(&self, t: &Ty) -> Rep {
        match t {
            Ty::Int => Rep::Big,
            Ty::Bool => Rep::Bool,
            Ty::Float => Rep::Float,
            Ty::Str => Rep::Str,
            Ty::File => Rep::File,
            Ty::None => Rep::None,
            Ty::List(e) => Rep::List(Box::new(self.elem(e, &self.list_int))),
            Ty::Dict(k, v) => Rep::Dict(
                Box::new(self.elem(k, &Rep::Big)),
                Box::new(self.elem(v, &Rep::Big)),
            ),
            Ty::Set(_) => Rep::Set(Box::new(Rep::Big)),
            Ty::Tuple(_) => Rep::List(Box::new(Rep::Any)),
            Ty::Object(c) => Rep::Object(c.clone()),
            Ty::Unknown | Ty::Undef | Ty::Any => Rep::Any,
        }
    }
}

pub fn assign_reps(module: &mut IrModule, ranges: &super::range::ModuleRanges) {
    // Element storage width for typed `list[int]` containers.  The module-wide
    // summary is sound only after range analysis has ruled out untracked or
    // dynamically-typed stores; when it proves every element fits in a signed
    // byte we store one byte per element, falling back to 64-bit storage and
    // then arbitrary precision as the proven range widens.
    let list_int_elem = match ranges.list_int {
        super::range::SumRange::Range(r) if r.lo >= i8::MIN as i128 && r.hi <= i8::MAX as i128 => {
            Rep::I8
        }
        super::range::SumRange::Range(r) if r.fits_i64() => Rep::I64,
        _ => Rep::Big,
    };
    let rmap = RepMap {
        list_int: list_int_elem,
    };
    for gi in 0..module.globals.len() {
        let ty = module.globals[gi].ty.clone();
        module.globals[gi].rep = rmap.ty(&ty);
    }
    for fi in 0..module.funcs.len() {
        let ret_range = ranges.ret_per_func.get(fi).copied();
        let ret_ty = module.funcs[fi].ret_ty.clone();
        let f = &mut module.funcs[fi];
        let n = f.values.len();
        for v in 0..n {
            let ty = f.values[v].ty.clone();
            let mut rep = rmap.ty(&ty);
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
            rmap.ty(&ret_ty)
        };
    }
    for ci in 0..module.classes.len() {
        let fields = module.classes[ci].fields.clone();
        let mut frep = HashMap::new();
        for (fi, (name, ty)) in fields.iter().enumerate() {
            let mut rep = rmap.ty(ty);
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

/// Replace `a % b` with the positive-modulus form when range analysis proves
/// `a >= 0` and `b > 0`.  The positive form lowers to an unsigned remainder
/// (plain C `%` on non-negative operands), which the C compiler turns into a
/// multiply-shift sequence instead of a branchy signed division helper.
fn lower_mods(module: &mut IrModule, ranges: &super::range::ModuleRanges) {
    for (fi, f) in module.funcs.iter_mut().enumerate() {
        let vr = match ranges.per_func.get(fi) {
            Some(v) => v,
            None => continue,
        };
        let mut changes: Vec<(ValueId, InstKind)> = Vec::new();
        let nvals = f.values.len();
        for v in 0..nvals {
            let (a, b) = match f.insts.get(&v) {
                Some(InstKind::Bin { op: BinOp::Mod, a, b }) => (*a, *b),
                _ => continue,
            };
            let ra = match vr.get(a).copied().flatten() {
                Some(r) => r,
                None => continue,
            };
            let rb = match vr.get(b).copied().flatten() {
                Some(r) => r,
                None => continue,
            };
            if ra.lo >= 0 && rb.lo > 0 {
                // When the dividend is proven below twice the modulus, the
                // remainder is a single conditional subtraction instead of a
                // generic multiply-shift division sequence.
                let small = rb.lo == rb.hi && ra.hi < rb.lo.saturating_mul(2);
                // When both operands fit unsigned 32 bits, the remainder is
                // exact in 32-bit unsigned arithmetic; this lets the C backend
                // use narrower magic-multiply / SIMD-friendly sequences.
                let u32_fit = !small
                    && ra.hi <= u32::MAX as i128
                    && rb.hi <= u32::MAX as i128;
                changes.push((
                    v,
                    InstKind::Builtin {
                        kind: if small {
                            Builtin::ModPosSmall
                        } else if u32_fit {
                            Builtin::ModPosU32
                        } else {
                            Builtin::ModPos
                        },
                        args: vec![a, b],
                    },
                ));
            }
        }
        for (v, k) in changes {
            f.insts.insert(v, k);
        }
    }
}

/// Replace the direction-aware `range` condition with a plain comparison when
/// range analysis proves the step's sign.  This removes a select and a
/// redundant comparison from every counted loop iteration.
fn fold_range_conds(module: &mut IrModule, ranges: &super::range::ModuleRanges) {
    for (fi, f) in module.funcs.iter_mut().enumerate() {
        let vr = match ranges.per_func.get(fi) {
            Some(v) => v,
            None => continue,
        };
        let mut changes: Vec<(ValueId, InstKind)> = Vec::new();
        for v in 0..f.values.len() {
            let (iv, end, step) = match f.insts.get(&v) {
                Some(InstKind::Builtin {
                    kind: Builtin::RangeCond,
                    args,
                }) if args.len() == 3 => (args[0], args[1], args[2]),
                _ => continue,
            };
            let sr = match vr.get(step).copied().flatten() {
                Some(r) => r,
                None => continue,
            };
            let op = if sr.lo > 0 {
                CmpOp::Lt
            } else if sr.hi < 0 {
                CmpOp::Gt
            } else {
                continue;
            };
            changes.push((v, InstKind::Cmp { op, a: iv, b: end }));
        }
        for (v, k) in changes {
            f.insts.insert(v, k);
        }
    }
}

/// Identify `(small_mul + add) & mask` patterns: returns `(base, small)` when
/// `v` is `base * const` or `const * base`.
fn as_small_mul(f: &Func, v: ValueId) -> Option<(ValueId, i64)> {
    match f.insts.get(&v)? {
        InstKind::Bin { op: BinOp::Mul, a, b } => {
            if let Some(c) = const_int(f, *b) {
                if matches!(f.values[*a].ty, Ty::Int) {
                    return Some((*a, c));
                }
            }
            if let Some(c) = const_int(f, *a) {
                if matches!(f.values[*b].ty, Ty::Int) {
                    return Some((*b, c));
                }
            }
            None
        }
        _ => None,
    }
}

/// Fuse big-integer `& (2^bits - 1)` masks into low-width arithmetic
/// instructions (`BigMulLow`, `BigAddLow`, `BigMulSmallAddLow`,
/// `BigMulAddLow`) so the runtime only computes and allocates the low limbs.
fn is_nonneg_i64(f: &Func, ranges: &super::range::ModuleRanges, fi: usize, v: ValueId) -> bool {
    if let Some(c) = const_int(f, v) {
        return c >= 0;
    }
    if let Some(Some(r)) = ranges.per_func.get(fi).and_then(|fr| fr.get(v as usize)) {
        return r.lo >= 0 && r.hi <= i64::MAX as i128;
    }
    false
}

fn fuse_bigint(module: &mut IrModule, ranges: &super::range::ModuleRanges) {
    for (fi, f) in module.funcs.iter_mut().enumerate() {
        let mut changes: Vec<(ValueId, InstKind)> = Vec::new();
        let nvals = f.values.len();
        for v in 0..nvals {
            if !matches!(f.values[v].rep, Rep::Big) {
                continue;
            }
            let (inner, maskv) = match f.insts.get(&v) {
                Some(InstKind::Bin {
                    op: BinOp::BitAnd,
                    a,
                    b,
                }) => (*a, *b),
                _ => continue,
            };
            let mask = match const_bigint(f, maskv) {
                Some(m) => m,
                None => continue,
            };
            if mask <= BigInt::zero() {
                continue;
            }
            let mp1 = &mask + BigInt::from(1);
            if !(&mp1 & (&mp1 - BigInt::from(1))).is_zero() {
                continue;
            }
            let bits64 = mp1.bits().saturating_sub(1);
            if bits64 == 0 || bits64 > 4096 {
                continue;
            }
            let bits = bits64 as u32;
            let inner_kind = match f.insts.get(&inner) {
                Some(InstKind::Bin { op, a, b }) => (*op, *a, *b),
                _ => continue,
            };
            match inner_kind {
                (BinOp::Mul, x, y) => {
                    changes.push((
                        v,
                        InstKind::BigMulLow {
                            a: x,
                            b: y,
                            bits,
                            square: x == y,
                        },
                    ));
                }
                (BinOp::Add, x, y) => {
                    if let Some((base, small)) = as_small_mul(f, x) {
                        changes.push((
                            v,
                            InstKind::BigMulSmallAddLow {
                                a: base,
                                small,
                                add: y,
                                bits,
                                add_small: is_nonneg_i64(f, ranges, fi, y),
                            },
                        ));
                    } else if let Some((base, small)) = as_small_mul(f, y) {
                        changes.push((
                            v,
                            InstKind::BigMulSmallAddLow {
                                a: base,
                                small,
                                add: x,
                                bits,
                                add_small: is_nonneg_i64(f, ranges, fi, x),
                            },
                        ));
                    } else if let Some(InstKind::Bin {
                        op: BinOp::Mul,
                        a: mx,
                        b: my,
                    }) = f.insts.get(&x).cloned()
                    {
                        changes.push((
                            v,
                            InstKind::BigMulAddLow {
                                a: mx,
                                b: my,
                                add: y,
                                bits,
                                square: mx == my,
                                add_small: is_nonneg_i64(f, ranges, fi, y),
                            },
                        ));
                    } else if let Some(InstKind::Bin {
                        op: BinOp::Mul,
                        a: mx,
                        b: my,
                    }) = f.insts.get(&y).cloned()
                    {
                        changes.push((
                            v,
                            InstKind::BigMulAddLow {
                                a: mx,
                                b: my,
                                add: x,
                                bits,
                                square: mx == my,
                                add_small: is_nonneg_i64(f, ranges, fi, x),
                            },
                        ));
                    } else {
                        changes.push((v, InstKind::BigAddLow { a: x, b: y, bits }));
                    }
                }
                _ => {}
            }
        }
        for (v, k) in changes {
            f.insts.insert(v, k);
        }
    }
}

fn collect_uses(f: &Func) -> HashMap<ValueId, usize> {
    let mut counts: HashMap<ValueId, usize> = HashMap::new();
    for k in f.insts.values() {
        let mut ops = Vec::new();
        collect_operands(k, &mut ops);
        for o in ops {
            *counts.entry(o).or_insert(0) += 1;
        }
    }
    for blk in &f.blocks {
        match &blk.term {
            Term::Branch { cond, .. } => *counts.entry(*cond).or_insert(0) += 1,
            Term::Return(Some(rv)) => *counts.entry(*rv).or_insert(0) += 1,
            _ => {}
        }
    }
    counts
}

/// Producer/consumer fusion: `len(s.split(sep))` counts the separators
/// directly instead of materialising the list of substring views.  Fusion is
/// only applied when the split result has no other uses; otherwise the list is
/// materialised anyway and `len(list)` is an O(1) field read, so replacing it
/// with a second separator scan would duplicate work.
fn fuse_split_len(module: &mut IrModule) {
    for f in &mut module.funcs {
        let uses = collect_uses(f);
        let mut repl: Vec<(ValueId, ValueId, ValueId, ValueId)> = Vec::new();
        for v in 0..f.values.len() {
            let args = match f.insts.get(&v) {
                Some(InstKind::Builtin {
                    kind: Builtin::Len,
                    args,
                }) if args.len() == 1 => args.clone(),
                _ => continue,
            };
            let sv = args[0];
            if uses.get(&sv).copied().unwrap_or(0) != 1 {
                continue;
            }
            if let Some(InstKind::MethodCall {
                obj,
                method,
                args: sargs,
            }) = f.insts.get(&sv)
            {
                if method == "split"
                    && sargs.len() == 1
                    && matches!(f.values[*obj].rep, Rep::Str)
                {
                    repl.push((v, sv, *obj, sargs[0]));
                }
            }
        }
        if repl.is_empty() {
            continue;
        }
        for (lenv, _sv, obj, sep) in &repl {
            f.insts.insert(
                *lenv,
                InstKind::Builtin {
                    kind: Builtin::StrSplitCount,
                    args: vec![*obj, *sep],
                },
            );
        }
        let mut dead: HashSet<ValueId> = HashSet::new();
        for (_, sv, _, _) in &repl {
            dead.insert(*sv);
        }
        if !dead.is_empty() {
            for blk in &mut f.blocks {
                blk.insts.retain(|x| !dead.contains(x));
            }
            for dv in &dead {
                f.insts.remove(dv);
            }
        }
    }
}

/// Fuse `ch == "x"` / `ch != "x"` where `ch` is a character view produced by
/// string iteration and `"x"` is a one-byte ASCII literal.  Comparing the
/// leading byte at the character's byte offset is exact for UTF-8 (multi-byte
/// sequences start with a byte >= 0x80) and avoids materialising a view and
/// interning a one-byte string on every iteration.  The helper keeps the
/// original out-of-range panic behaviour.
fn fuse_char_cmp(module: &mut IrModule) {
    for f in &mut module.funcs {
        let n = f.values.len();
        let mut changes: Vec<(ValueId, InstKind)> = Vec::new();
        for v in 0..n {
            let (op, a, b) = match f.insts.get(&v) {
                Some(InstKind::Cmp { op, a, b })
                    if matches!(op, CmpOp::Eq | CmpOp::NotEq) =>
                {
                    (*op, *a, *b)
                }
                _ => continue,
            };
            for (char_val, lit_val) in [(a, b), (b, a)] {
                let is_ascii = match f.insts.get(&lit_val) {
                    Some(InstKind::ConstStr(s)) => s.len() == 1 && s.as_bytes()[0] < 0x80,
                    _ => false,
                };
                if !is_ascii {
                    continue;
                }
                let (sarg, off) = match f.insts.get(&char_val) {
                    Some(InstKind::Builtin {
                        kind: Builtin::StrCharAt,
                        args,
                    }) if args.len() == 2 => (args[0], args[1]),
                    _ => continue,
                };
                if !matches!(f.values[sarg].rep, Rep::Str) {
                    continue;
                }
                changes.push((
                    v,
                    InstKind::Builtin {
                        kind: Builtin::StrCharCmpAscii(op == CmpOp::NotEq),
                        args: vec![sarg, off, lit_val],
                    },
                ));
                break;
            }
        }
        for (v, k) in changes {
            f.insts.insert(v, k);
        }
    }
}

/// Mark pure, single-argument, self-recursive integer functions as eligible
/// for the code generator's memoisation wrapper.
fn mark_memo(module: &mut IrModule) {
    for f in &mut module.funcs {
        if f.is_main || f.is_method || !f.global_refs.is_empty() {
            continue;
        }
        if f.param_values.len() != 1 {
            continue;
        }
        let pv = f.param_values[0];
        if !matches!(f.values[pv].ty, Ty::Int) || !matches!(f.ret_ty, Ty::Int) {
            continue;
        }
        if !matches!(f.values[pv].rep, Rep::I64 | Rep::Big)
            || !matches!(f.ret_rep, Rep::I64 | Rep::Big)
        {
            continue;
        }
        let mut self_calls = 0usize;
        let mut ok = true;
        for k in f.insts.values() {
            let allowed = match k {
                InstKind::Phi(_)
                | InstKind::ConstInt(_)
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
                | InstKind::BigMulLow { .. }
                | InstKind::BigAddLow { .. }
                | InstKind::BigMulSmallAddLow { .. }
                | InstKind::BigMulAddLow { .. } => true,
                InstKind::Call { func, .. } => {
                    if *func == f.name {
                        self_calls += 1;
                        true
                    } else {
                        false
                    }
                }
                InstKind::Builtin { kind, .. } => {
                    matches!(
                        kind,
                        Builtin::ModPos
                            | Builtin::ModPosSmall
                            | Builtin::ModPosU32
                            | Builtin::AbsNum
                    )
                }
                _ => false,
            };
            if !allowed {
                ok = false;
                break;
            }
        }
        if ok && self_calls > 0 {
            f.memo = true;
        }
    }
}

fn const_in_u256(f: &Func, v: ValueId) -> bool {
    if let Some(c) = const_int(f, v) {
        return c >= 0;
    }
    if let Some(b) = const_bigint(f, v) {
        return b >= BigInt::zero() && b.bits() <= 256;
    }
    false
}

/// Representation selection for bounded big integers: fused low-width ops
/// (masked to <= 256 bits) and loop-carried phi values built only from them
/// are promoted from heap `NxInt` to a register-sized 256-bit unsigned value.
/// Only values whose every use is a fused low op, a phi edge or a copy are
/// promoted, so no other lowering path ever observes the new representation.
fn promote_u256(module: &mut IrModule) {
    for f in &mut module.funcs {
        let nvals = f.values.len();
        let mut safe = vec![true; nvals];
        let mut used = vec![false; nvals];
        let live_insts: Vec<&InstKind> = f
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|v| f.insts.get(v))
            .collect();
        for k in live_insts {
            match k {
                InstKind::Phi(ops) => {
                    for (_, src) in ops {
                        used[*src as usize] = true;
                    }
                }
                InstKind::Copy(src) => {
                    used[*src as usize] = true;
                }
                InstKind::BigMulLow { a, b, .. } => {
                    used[*a as usize] = true;
                    used[*b as usize] = true;
                }
                InstKind::BigAddLow { a, b, .. } => {
                    used[*a as usize] = true;
                    used[*b as usize] = true;
                }
                InstKind::BigMulSmallAddLow { a, add, .. } => {
                    used[*a as usize] = true;
                    used[*add as usize] = true;
                }
                InstKind::BigMulAddLow { a, b, add, .. } => {
                    used[*a as usize] = true;
                    used[*b as usize] = true;
                    used[*add as usize] = true;
                }
                _ => {
                    let mut ops = Vec::new();
                    collect_operands(k, &mut ops);
                    for o in ops {
                        used[o as usize] = true;
                        safe[o as usize] = false;
                    }
                }
            }
        }
        for blk in &f.blocks {
            match &blk.term {
                Term::Branch { cond, .. } => {
                    used[*cond as usize] = true;
                    safe[*cond as usize] = false;
                }
                Term::Return(Some(rv)) => {
                    used[*rv as usize] = true;
                    safe[*rv as usize] = false;
                }
                _ => {}
            }
        }
        let mut u256 = vec![false; nvals];
        for v in 0..nvals {
            if !matches!(f.values[v].rep, Rep::Big) {
                continue;
            }
            let bits = match f.insts.get(&v) {
                Some(InstKind::BigMulLow { bits, .. })
                | Some(InstKind::BigAddLow { bits, .. })
                | Some(InstKind::BigMulSmallAddLow { bits, .. })
                | Some(InstKind::BigMulAddLow { bits, .. }) => *bits,
                _ => continue,
            };
            if bits <= 256 && used[v] && safe[v] {
                u256[v] = true;
            }
        }
        loop {
            let mut changed = false;
            for v in 0..nvals {
                if u256[v] || !used[v] || !safe[v] {
                    continue;
                }
                if !matches!(f.values[v].ty, Ty::Int) || !matches!(f.values[v].rep, Rep::Big) {
                    continue;
                }
                let ops = match f.insts.get(&v) {
                    Some(InstKind::Phi(ops)) => ops.clone(),
                    _ => continue,
                };
                if ops.is_empty() {
                    continue;
                }
                let all_ok = ops
                    .iter()
                    .all(|(_, src)| u256[*src as usize] || const_in_u256(f, *src));
                if all_ok {
                    u256[v] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for v in 0..nvals {
            if u256[v] {
                f.values[v].rep = Rep::U256;
            }
        }
    }
}

/// Run optimisation passes that must precede range analysis, then analyse
/// ranges and assign representations.
pub fn optimize_and_assign(module: &mut IrModule) -> Result<(), String> {
    devirt_methods(module);
    inline_pass(module);
    fold_pass(module);
    // Tensor-aware specialisation/fusion for boxed `nyx_ai` values.  Runs
    // before scalar CSE so fused regions are opaque to it.
    super::tensor_opt::optimize_module(module)?;
    // AI-aware pass hook: exact scalar CSE (the SSA counterpart of the
    // nyx_aig elementwise CSE) always runs; float regions can additionally be
    // lowered into nyx_aig for kernel/memory planning when NYXO_AI_PLAN is set.
    let ai_cse = super::ai_opt::local_cse_pass(module);
    if std::env::var("NYXO_AI_PLAN").is_ok() {
        let (mut report, plans) = super::ai_opt::plan_module_regions(module);
        report.cse_reused = ai_cse;
        eprintln!(
            "== ai plan: cse_reused={} regions={} float nodes {} -> {} fused_groups={}",
            report.cse_reused,
            report.regions,
            report.nodes_before,
            report.nodes_after,
            report.fused_groups
        );
        for p in &plans {
            eprintln!(
                "  region {} v{} inputs={} nodes {} -> {} fused={} fold={} simp={} cse={} peak_bytes={} naive_bytes={} kernels={:?}",
                p.func,
                p.root,
                p.inputs,
                p.nodes_before,
                p.nodes_after,
                p.fused_groups,
                p.folded,
                p.simplified,
                p.cse,
                p.peak_bytes,
                p.naive_bytes,
                p.kernels
            );
        }
    }
    let ranges = super::range::analyze_module(module);
    if std::env::var("NYXO_DEBUG_RANGES").is_ok() {
        for (fi, f) in module.funcs.iter().enumerate() {
            eprintln!("== func {} ==", f.name);
            for (v, info) in f.values.iter().enumerate() {
                let r = ranges.per_func.get(fi).and_then(|fr| fr.get(v)).copied().flatten();
                eprintln!("  v{} ty={:?} range={:?} inst={:?}", v, info.ty, r, f.insts.get(&v));
            }
            for (li, m) in f.loops.iter().enumerate() {
                eprintln!("  loop{} header={} exit={} trips={:?} range_iv={:?}", li, m.header, m.exit, m.trip_count, m.range_iv);
            }
            for (bi, blk) in f.blocks.iter().enumerate() {
                for v in &blk.insts {
                    match f.insts.get(v) {
                        Some(InstKind::GetItem { obj, key }) | Some(InstKind::SetItem { obj, key, .. }) => {
                            let br = ranges.block_vals.get(fi).and_then(|bv| bv.get(bi)).and_then(|m| m.get(key)).copied();
                            let vr = ranges.per_func.get(fi).and_then(|fr| fr.get(*key)).copied().flatten();
                            eprintln!("  bb{} v{} item obj=v{} key=v{} block_key_range={:?} val_range={:?}", bi, v, obj, key, br, vr);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    assign_reps(module, &ranges);
    lower_mods(module, &ranges);
    fold_range_conds(module, &ranges);
    super::bce::eliminate_bounds_checks(module, &ranges);
    fuse_bigint(module, &ranges);
    fuse_split_len(module);
    fuse_char_cmp(module);
    dce_pass(module);
    promote_u256(module);
    fix_iter_builtins(module);
    super::fp_recip::optimize_recip_loops(module);
    if std::env::var("NYXO_NO_UNROLL").is_err() {
        super::unroll::unroll_loops(module, &ranges);
    }
    mark_memo(module);
    Ok(())
}
