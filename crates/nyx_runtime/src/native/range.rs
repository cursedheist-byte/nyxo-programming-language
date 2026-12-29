//! Range and representation analysis for the native AOT compiler.
//!
//! A path-sensitive interval analysis proves that integers fit in `i64`
//! (including overflow checks for loop accumulators via closed-form trip
//! counts) and upgrades those values to `Rep::I64`.  Everything unproven uses
//! the exact hybrid `NxInt` runtime value, so the analysis only affects speed,
//! never correctness.  It also summarises the value ranges stored in integer
//! lists/dicts/sets/fields so typed container fast paths can be selected.

use std::collections::{HashMap, HashSet};

use super::ir::*;

pub const WIDE: i128 = 1i128 << 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng {
    pub lo: i128,
    pub hi: i128,
}

impl Rng {
    pub fn new(lo: i128, hi: i128) -> Option<Rng> {
        if lo > hi || lo < -WIDE || hi > WIDE {
            None
        } else {
            Some(Rng { lo, hi })
        }
    }
    pub fn point(v: i128) -> Option<Rng> {
        Rng::new(v, v)
    }
    pub fn fits_i64(&self) -> bool {
        self.lo >= i64::MIN as i128 && self.hi <= i64::MAX as i128
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumRange {
    Bottom,
    Range(Rng),
    Top,
}

impl SumRange {
    pub fn opt(self) -> Option<Rng> {
        match self {
            SumRange::Range(r) => Some(r),
            _ => None,
        }
    }
    pub fn hull(self, other: SumRange) -> SumRange {
        match (self, other) {
            (SumRange::Top, _) | (_, SumRange::Top) => SumRange::Top,
            (SumRange::Bottom, x) | (x, SumRange::Bottom) => x,
            (SumRange::Range(a), SumRange::Range(b)) => {
                match Rng::new(a.lo.min(b.lo), a.hi.max(b.hi)) {
                    Some(r) => SumRange::Range(r),
                    None => SumRange::Top,
                }
            }
        }
    }
    pub fn from_opt(r: Option<Rng>) -> SumRange {
        match r {
            Some(r) => SumRange::Range(r),
            None => SumRange::Top,
        }
    }
}

fn r_hull(a: Rng, b: Rng) -> Option<Rng> {
    Rng::new(a.lo.min(b.lo), a.hi.max(b.hi))
}
fn r_add(a: Rng, b: Rng) -> Option<Rng> {
    Rng::new(a.lo.checked_add(b.lo)?, a.hi.checked_add(b.hi)?)
}
fn r_sub(a: Rng, b: Rng) -> Option<Rng> {
    Rng::new(a.lo.checked_sub(b.hi)?, a.hi.checked_sub(b.lo)?)
}
fn r_mul(a: Rng, b: Rng) -> Option<Rng> {
    let c = [
        a.lo.checked_mul(b.lo)?,
        a.lo.checked_mul(b.hi)?,
        a.hi.checked_mul(b.lo)?,
        a.hi.checked_mul(b.hi)?,
    ];
    Rng::new(*c.iter().min().unwrap(), *c.iter().max().unwrap())
}
fn r_neg(a: Rng) -> Option<Rng> {
    Rng::new(a.hi.checked_neg()?, a.lo.checked_neg()?)
}
fn r_floordiv(a: Rng, b: Rng) -> Option<Rng> {
    if b.lo <= 0 && b.hi >= 0 {
        return None;
    }
    let f = |x: i128, y: i128| -> i128 { x.div_euclid(y) };
    let c = [f(a.lo, b.lo), f(a.lo, b.hi), f(a.hi, b.lo), f(a.hi, b.hi)];
    Rng::new(*c.iter().min().unwrap(), *c.iter().max().unwrap())
}
fn r_mod_bound(b: Rng) -> Option<Rng> {
    if b.lo > 0 {
        Rng::new(0, b.hi - 1)
    } else if b.hi < 0 {
        Rng::new(b.lo + 1, 0)
    } else {
        None
    }
}
fn isqrt128(n: i128) -> i128 {
    if n <= 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as i128 + 1;
    while x > 0 && x * x > n {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    x
}

pub fn const_int(f: &Func, v: ValueId) -> Option<i64> {
    match f.insts.get(&v)? {
        InstKind::ConstInt(i) => Some(*i),
        InstKind::Copy(a) => const_int(f, *a),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Val(ValueId),
    Field(usize, usize),
    ListInt,
    DictKey,
    DictVal,
    SetInt,
}

impl Key {
    fn is_summary(&self) -> bool {
        !matches!(self, Key::Val(_))
    }
}

type Env = HashMap<Key, Rng>;

fn is_list_int_ty(t: &Ty) -> bool {
    matches!(t, Ty::List(e) if matches!(**e, Ty::Int))
}
fn is_dict_int_ty(t: &Ty) -> bool {
    matches!(t, Ty::Dict(k, v) if matches!(**k, Ty::Int) && matches!(**v, Ty::Int))
}
fn is_set_int_ty(t: &Ty) -> bool {
    matches!(t, Ty::Set(e) if matches!(**e, Ty::Int))
}

pub fn field_ids(module: &IrModule) -> HashMap<(String, String), (usize, usize)> {
    let mut m = HashMap::new();
    for (ci, c) in module.classes.iter().enumerate() {
        for (fi, (name, _)) in c.fields.iter().enumerate() {
            m.insert((c.name.clone(), name.clone()), (ci, fi));
        }
    }
    m
}

struct Ctx<'a> {
    module: &'a IrModule,
    field_ids: HashMap<(String, String), (usize, usize)>,
    trips: Vec<Vec<Option<i64>>>,
    ret_ranges: HashMap<String, Option<Rng>>,
    summary_seed: Env,
    summary_top: HashSet<Key>,
    all_summary_keys: HashSet<Key>,
}

fn bin_op_range(op: BinOp, ra: Option<Rng>, rb: Option<Rng>) -> Option<Rng> {
    match op {
        BinOp::Mod => {
            let rb = rb?;
            if let Some(bound) = r_mod_bound(rb) {
                if let Some(ra) = ra {
                    if rb.lo > 0 && ra.lo >= 0 && ra.hi < rb.lo {
                        return Some(ra);
                    }
                    if rb.hi < 0 && ra.hi <= 0 && ra.lo > rb.hi {
                        return Some(ra);
                    }
                }
                Some(bound)
            } else {
                None
            }
        }
        _ => {
            let ra = ra?;
            let rb = rb?;
            match op {
                BinOp::Add => r_add(ra, rb),
                BinOp::Sub => r_sub(ra, rb),
                BinOp::Mul => r_mul(ra, rb),
                BinOp::FloorDiv => r_floordiv(ra, rb),
                BinOp::Pow => {
                    if rb.lo == rb.hi {
                        let e = rb.lo;
                        if e == 0 {
                            Rng::point(1)
                        } else if e == 1 {
                            Some(ra)
                        } else if e > 0 && e <= 8 && ra.lo >= 0 {
                            let mut acc = Rng::point(1)?;
                            for _ in 0..e {
                                acc = r_mul(acc, ra)?;
                            }
                            Some(acc)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                BinOp::LShift => {
                    if rb.lo != rb.hi || rb.lo < 0 || rb.hi > 62 {
                        return None;
                    }
                    let m = 1i128.checked_shl(rb.hi as u32)?;
                    r_mul(
                        Rng {
                            lo: ra.lo.min(0),
                            hi: ra.hi.max(0),
                        },
                        Rng::point(m)?,
                    )
                }
                BinOp::RShift => {
                    if rb.lo < 0 || rb.hi > 62 {
                        return None;
                    }
                    Rng::new(ra.lo >> (rb.hi as u32), ra.hi >> (rb.lo as u32))
                }
                BinOp::BitAnd => {
                    if ra.lo >= 0 && rb.lo >= 0 {
                        Rng::new(0, ra.hi.min(rb.hi))
                    } else {
                        None
                    }
                }
                BinOp::BitOr | BinOp::BitXor => {
                    if ra.lo >= 0 && rb.lo >= 0 {
                        let m = ra.hi.max(rb.hi);
                        let mut k = 0u32;
                        while k < 100 && (1i128 << k) <= m {
                            k += 1;
                        }
                        Rng::new(0, (1i128 << k) - 1)
                    } else {
                        None
                    }
                }
                BinOp::Div | BinOp::Mod => None,
            }
        }
    }
}

fn eval_deep(f: &Func, env: &Env, v: ValueId, depth: u32) -> Option<Rng> {
    if let Some(r) = env.get(&Key::Val(v)) {
        return Some(*r);
    }
    if depth > 24 {
        return None;
    }
    match f.insts.get(&v)? {
        InstKind::ConstInt(c) => Rng::point(*c as i128),
        InstKind::ConstBool(b) => Rng::point(if *b { 1 } else { 0 }),
        InstKind::Copy(a) => eval_deep(f, env, *a, depth + 1),
        InstKind::Bin { op, a, b } => {
            let ra = eval_deep(f, env, *a, depth + 1);
            let rb = eval_deep(f, env, *b, depth + 1);
            bin_op_range(*op, ra, rb)
        }
        InstKind::Un { op, a } => {
            let ra = eval_deep(f, env, *a, depth + 1)?;
            match op {
                UnOp::Neg => r_neg(ra),
                UnOp::Pos => Some(ra),
                UnOp::Invert => Rng::new(
                    ra.hi.checked_neg()?.checked_sub(1)?,
                    ra.lo.checked_neg()?.checked_sub(1)?,
                ),
                UnOp::Not => None,
            }
        }
        _ => None,
    }
}

fn eval_val(f: &Func, env: &Env, v: ValueId) -> Option<Rng> {
    eval_deep(f, env, v, 0)
}

fn refine_cond(f: &Func, env: &mut Env, cond: ValueId, want_true: bool) {
    let kind = match f.insts.get(&cond) {
        Some(k) => k.clone(),
        None => return,
    };
    let InstKind::Cmp { op, a, b } = kind else {
        // Refine the induction variable on the taken/not-taken edge of a
        // counted range-loop condition `(step > 0) ? iv < end : iv > end`.
        if let InstKind::Builtin {
            kind: Builtin::RangeCond,
            args,
        } = &kind
        {
            if args.len() == 3 {
                let (iv, end, step) = (args[0], args[1], args[2]);
                if let (Some(sr), Some(er)) = (eval_val(f, env, step), eval_val(f, env, end)) {
                    if er.lo == er.hi && (sr.lo > 0 || sr.hi < 0) {
                        let rel = if sr.lo > 0 {
                            if want_true {
                                CmpOp::Lt
                            } else {
                                CmpOp::GtE
                            }
                        } else if want_true {
                            CmpOp::Gt
                        } else {
                            CmpOp::LtE
                        };
                        if let Some(cur) = eval_val(f, env, iv) {
                            let nr = match rel {
                                CmpOp::Lt => Rng::new(cur.lo, cur.hi.min(er.hi - 1)),
                                CmpOp::LtE => Rng::new(cur.lo, cur.hi.min(er.hi)),
                                CmpOp::Gt => Rng::new(cur.lo.max(er.lo + 1), cur.hi),
                                CmpOp::GtE => Rng::new(cur.lo.max(er.lo), cur.hi),
                                _ => None,
                            };
                            if let Some(nr) = nr {
                                env.insert(Key::Val(iv), nr);
                            }
                        }
                    }
                }
            }
        }
        // Truthy refinement for `if x:` when x is a direct value.
        if let InstKind::Truthy { val } = kind {
            if want_true {
                if let Some(r) = eval_val(f, env, val) {
                    if r.lo == 0 && r.hi >= 1 {
                        env.insert(Key::Val(val), Rng { lo: 1, hi: r.hi });
                    }
                }
            } else if let Some(r) = eval_val(f, env, val) {
                if r.lo >= 0 {
                    env.insert(Key::Val(val), Rng { lo: 0, hi: 0 });
                }
            }
        }
        return;
    };
    let invert = |op: CmpOp| match op {
        CmpOp::Lt => CmpOp::GtE,
        CmpOp::LtE => CmpOp::Gt,
        CmpOp::Gt => CmpOp::LtE,
        CmpOp::GtE => CmpOp::Lt,
        CmpOp::Eq => CmpOp::NotEq,
        CmpOp::NotEq => CmpOp::Eq,
        x => x,
    };
    let swap = |op: CmpOp| match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::LtE => CmpOp::GtE,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::GtE => CmpOp::LtE,
        x => x,
    };
    let rel = if want_true { op } else { invert(op) };
    let ra = eval_val(f, env, a);
    let rb = eval_val(f, env, b);
    let refine_var = |env: &mut Env, var: ValueId, rel: CmpOp, k: Rng| {
        let Some(cur) = eval_val(f, env, var) else {
            return;
        };
        let nr = match rel {
            CmpOp::Lt => Rng::new(cur.lo, cur.hi.min(k.hi - 1)),
            CmpOp::LtE => Rng::new(cur.lo, cur.hi.min(k.hi)),
            CmpOp::Gt => Rng::new(cur.lo.max(k.lo + 1), cur.hi),
            CmpOp::GtE => Rng::new(cur.lo.max(k.lo), cur.hi),
            CmpOp::Eq => Rng::new(cur.lo.max(k.lo), cur.hi.min(k.hi)),
            _ => None,
        };
        if let Some(nr) = nr {
            env.insert(Key::Val(var), nr);
        }
    };
    // x * x <= K  /  x * x < K  (and mirrored relational forms).
    let square_refine = |env: &mut Env, mul_v: ValueId, k: Rng, le: bool| {
        if let Some(InstKind::Bin {
            op: BinOp::Mul,
            a: x,
            b: y,
        }) = f.insts.get(&mul_v)
        {
            if x == y {
                let bound = if le { k.hi } else { k.hi - 1 };
                if bound >= 0 {
                    let r = isqrt128(bound);
                    let cur = eval_val(f, env, *x);
                    let lo = cur.map(|c| c.lo.max(-r)).unwrap_or(-r);
                    let hi = cur.map(|c| c.hi.min(r)).unwrap_or(r);
                    if let Some(nr) = Rng::new(lo, hi) {
                        env.insert(Key::Val(*x), nr);
                    }
                }
            }
        }
    };
    if matches!(rel, CmpOp::Lt | CmpOp::LtE) {
        if let Some(kr) = rb {
            if kr.lo == kr.hi {
                square_refine(env, a, kr, rel == CmpOp::LtE);
            }
        }
    } else if matches!(rel, CmpOp::Gt | CmpOp::GtE) {
        if let Some(kr) = ra {
            if kr.lo == kr.hi {
                square_refine(env, b, kr, rel == CmpOp::GtE);
            }
        }
    }
    if let (Some(ra), Some(rb)) = (ra, rb) {
        if ra.lo == ra.hi {
            refine_var(env, b, swap(rel), ra);
        } else if rb.lo == rb.hi {
            refine_var(env, a, rel, rb);
        }
    }
}

fn merge_envs(envs: &[&Env], summary_top: &HashSet<Key>) -> Env {
    let mut out: Env = HashMap::new();
    if envs.is_empty() {
        return out;
    }
    let mut keys: HashSet<Key> = HashSet::new();
    for e in envs {
        for k in e.keys() {
            keys.insert(*k);
        }
    }
    for k in keys {
        if summary_top.contains(&k) {
            continue;
        }
        if k.is_summary() {
            let mut acc: Option<Rng> = None;
            for e in envs {
                if let Some(r) = e.get(&k) {
                    acc = match acc {
                        None => Some(*r),
                        Some(a) => match r_hull(a, *r) {
                            Some(u) => Some(u),
                            None => {
                                acc = None;
                                break;
                            }
                        },
                    };
                }
            }
            if let Some(a) = acc {
                out.insert(k, a);
            }
        } else {
            let mut acc: Option<Rng> = None;
            let mut ok = true;
            for e in envs {
                match e.get(&k) {
                    Some(r) => {
                        acc = match acc {
                            None => Some(*r),
                            Some(a) => match r_hull(a, *r) {
                                Some(u) => Some(u),
                                None => {
                                    ok = false;
                                    break;
                                }
                            },
                        }
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if let Some(a) = acc {
                    out.insert(k, a);
                }
            }
        }
    }
    out
}

fn reachable(f: &Func, from: BlockId, avoid: BlockId) -> HashSet<BlockId> {
    let mut seen = HashSet::new();
    let mut stack = vec![from];
    while let Some(b) = stack.pop() {
        if b == avoid || !seen.insert(b) {
            continue;
        }
        for s in f.succs(b) {
            stack.push(s);
        }
    }
    seen
}

fn loop_trip_count(f: &Func, meta: &LoopMeta) -> Option<i64> {
    let (start, end, step, _iv) = meta.range_iv?;
    let s = const_int(f, start)? as i128;
    let e = const_int(f, end)? as i128;
    let st = const_int(f, step)? as i128;
    if st == 0 {
        return None;
    }
    let n = if st > 0 {
        if e > s {
            (e - s + st - 1) / st
        } else {
            0
        }
    } else if s > e {
        let ast = -st;
        (s - e + ast - 1) / ast
    } else {
        0
    };
    i64::try_from(n).ok().filter(|n| *n >= 0)
}

fn update_summary(f: &Func, env: &mut Env, key: Key, val: Option<Rng>, summary_top: &HashSet<Key>) {
    if summary_top.contains(&key) {
        return;
    }
    match val {
        Some(r) => {
            let n = match env.get(&key) {
                Some(old) => r_hull(*old, r),
                None => Some(r),
            };
            match n {
                Some(u) => {
                    env.insert(key, u);
                }
                None => {
                    env.remove(&key);
                }
            }
        }
        None => {
            // Unknown value stored: mark summary top for this path by removing
            // and (in the caller) treating missing on a store as top via poison.
            env.remove(&key);
        }
    }
}

/// A summary key that has seen an unknown store in this function.  Such keys
/// force the module summary to Top.
fn mark_unknown_store(f: &Func, env: &mut Env, key: Key) -> bool {
    let _ = f;
    env.remove(&key);
    false
}

fn uses_phi(
    f: &Func,
    x: ValueId,
    phi: ValueId,
    visiting: &mut HashSet<ValueId>,
    depth: u32,
) -> bool {
    if x == phi {
        return true;
    }
    if depth > 64 || !visiting.insert(x) {
        return false;
    }
    let res = match f.insts.get(&x) {
        Some(InstKind::Phi(ops)) => ops
            .iter()
            .any(|(_, o)| uses_phi(f, *o, phi, visiting, depth + 1)),
        Some(InstKind::Bin { a, b, .. }) | Some(InstKind::Cmp { a, b, .. }) => {
            uses_phi(f, *a, phi, visiting, depth + 1) || uses_phi(f, *b, phi, visiting, depth + 1)
        }
        Some(InstKind::Un { a, .. })
        | Some(InstKind::Truthy { val: a })
        | Some(InstKind::Copy(a)) => uses_phi(f, *a, phi, visiting, depth + 1),
        Some(InstKind::Builtin { args, .. }) | Some(InstKind::Call { args, .. }) => args
            .iter()
            .any(|a| uses_phi(f, *a, phi, visiting, depth + 1)),
        Some(InstKind::MethodCall { obj, args, .. }) => {
            uses_phi(f, *obj, phi, visiting, depth + 1)
                || args
                    .iter()
                    .any(|a| uses_phi(f, *a, phi, visiting, depth + 1))
        }
        Some(InstKind::AiCall { args, kwargs, .. }) => args
            .iter()
            .chain(kwargs.iter().map(|(_, v2)| v2))
            .any(|a| uses_phi(f, *a, phi, visiting, depth + 1)),
        Some(InstKind::AiMethod {
            obj, args, kwargs, ..
        }) => {
            uses_phi(f, *obj, phi, visiting, depth + 1)
                || args
                    .iter()
                    .chain(kwargs.iter().map(|(_, v2)| v2))
                    .any(|a| uses_phi(f, *a, phi, visiting, depth + 1))
        }
        Some(InstKind::AiFused { inputs, .. }) => inputs
            .iter()
            .any(|a| uses_phi(f, *a, phi, visiting, depth + 1)),
        Some(InstKind::GetItem { obj, key: k })
        | Some(InstKind::GetItemUnchecked { obj, key: k }) => {
            uses_phi(f, *obj, phi, visiting, depth + 1) || uses_phi(f, *k, phi, visiting, depth + 1)
        }
        Some(InstKind::GetAttr { obj, .. }) => uses_phi(f, *obj, phi, visiting, depth + 1),
        Some(InstKind::SetAttr { obj, val, .. }) => {
            uses_phi(f, *obj, phi, visiting, depth + 1)
                || uses_phi(f, *val, phi, visiting, depth + 1)
        }
        _ => false,
    };
    visiting.remove(&x);
    res
}

struct Lin {
    dep: bool,
    range: Option<Rng>,
    delta: Option<Rng>,
}

fn eval_linear(f: &Func, env: &Env, x: ValueId, phi: ValueId, x_rng: Rng, depth: u32) -> Lin {
    if x == phi {
        return Lin {
            dep: true,
            range: Some(x_rng),
            delta: Rng::point(0),
        };
    }
    // A nested range-loop header phi that (transitively) depends on the target
    // phi: model its exit value as `init + trips * delta` instead of recursing
    // through its own backedge (which would hit the depth limit).
    if let Some(meta) = f
        .loops
        .iter()
        .find(|m| m.range_iv.is_some() && m.phis.iter().any(|(_, pv)| *pv == x))
    {
        if let (Some(n), Some(InstKind::Phi(ops))) = (meta.trip_count, f.insts.get(&x).cloned()) {
            let init = ops
                .iter()
                .find(|(p, _)| *p < meta.header)
                .map(|(_, o)| *o)
                .or_else(|| meta.init.get(&x).copied());
            let backs: Vec<ValueId> = ops
                .iter()
                .filter(|(p, _)| *p >= meta.header)
                .map(|(_, o)| *o)
                .collect();
            if let (Some(init), false) = (init, backs.is_empty()) {
                let li = eval_linear(f, env, init, phi, x_rng, depth + 1);
                let own_rng = eval_val(f, env, x).or(li.range);
                let inner_phi_rng = own_rng.unwrap_or(x_rng);
                let mut dsum: Option<Rng> = Some(Rng { lo: 0, hi: 0 });
                for b in &backs {
                    let lb = eval_linear(f, env, *b, x, inner_phi_rng, depth + 1);
                    if !lb.dep {
                        // Backedge independent of the inner phi (should not
                        // happen for a loop phi); cannot linearise.
                        dsum = None;
                        break;
                    }
                    match (dsum, lb.delta) {
                        (Some(acc), Some(d)) => dsum = r_add(acc, d),
                        _ => {
                            dsum = None;
                            break;
                        }
                    }
                }
                if li.dep {
                    let delta = match (li.delta, dsum, Rng::point(n as i128)) {
                        (Some(d0), Some(di), Some(nn)) => r_mul(nn, di).and_then(|x| r_add(d0, x)),
                        _ => None,
                    };
                    return Lin {
                        dep: true,
                        range: own_rng,
                        delta,
                    };
                } else {
                    return Lin {
                        dep: false,
                        range: own_rng.or(li.range),
                        delta: None,
                    };
                }
            }
        }
    }
    let mut visiting = HashSet::new();
    if depth > 32 || !uses_phi(f, x, phi, &mut visiting, 0) {
        return Lin {
            dep: false,
            range: eval_val(f, env, x),
            delta: None,
        };
    }
    let Some(kind) = f.insts.get(&x).cloned() else {
        return Lin {
            dep: true,
            range: None,
            delta: None,
        };
    };
    match kind {
        InstKind::Copy(a) => eval_linear(f, env, a, phi, x_rng, depth + 1),
        InstKind::Bin { op, a, b } => {
            let la = eval_linear(f, env, a, phi, x_rng, depth + 1);
            let lb = eval_linear(f, env, b, phi, x_rng, depth + 1);
            match op {
                BinOp::Add => {
                    let range = match (la.range, lb.range) {
                        (Some(ra), Some(rb)) => r_add(ra, rb),
                        _ => None,
                    };
                    match (la.dep, lb.dep) {
                        (false, false) => Lin {
                            dep: false,
                            range,
                            delta: None,
                        },
                        (true, false) => {
                            let delta = match (la.delta, lb.range) {
                                (Some(d), Some(rb)) => r_add(d, rb),
                                _ => None,
                            };
                            Lin {
                                dep: true,
                                range,
                                delta,
                            }
                        }
                        (false, true) => {
                            let delta = match (la.range, lb.delta) {
                                (Some(ra), Some(d)) => r_add(ra, d),
                                _ => None,
                            };
                            Lin {
                                dep: true,
                                range,
                                delta,
                            }
                        }
                        (true, true) => Lin {
                            dep: true,
                            range,
                            delta: None,
                        },
                    }
                }
                BinOp::Sub => {
                    let range = match (la.range, lb.range) {
                        (Some(ra), Some(rb)) => r_sub(ra, rb),
                        _ => None,
                    };
                    if la.dep && !lb.dep {
                        let delta = match (la.delta, lb.range) {
                            (Some(d), Some(rb)) => r_sub(d, rb),
                            _ => None,
                        };
                        Lin {
                            dep: true,
                            range,
                            delta,
                        }
                    } else if !la.dep && !lb.dep {
                        Lin {
                            dep: false,
                            range,
                            delta: None,
                        }
                    } else {
                        Lin {
                            dep: true,
                            range,
                            delta: None,
                        }
                    }
                }
                BinOp::Mod => {
                    let range = lb.range.and_then(r_mod_bound);
                    Lin {
                        dep: false,
                        range,
                        delta: None,
                    }
                }
                _ => Lin {
                    dep: true,
                    range: eval_val(f, env, x),
                    delta: None,
                },
            }
        }
        InstKind::Phi(ops) => {
            let mut range: Option<Rng> = None;
            let mut any_dep = false;
            let mut any_missing = false;
            let mut delta: Option<Rng> = None;
            let mut delta_bad = false;
            for (_, op) in &ops {
                let l = eval_linear(f, env, *op, phi, x_rng, depth + 1);
                if l.dep {
                    any_dep = true;
                    match l.delta {
                        Some(d) => {
                            delta = Some(match delta {
                                None => d,
                                Some(cur) => match r_hull(cur, d) {
                                    Some(u) => u,
                                    None => {
                                        delta_bad = true;
                                        cur
                                    }
                                },
                            });
                        }
                        None => delta_bad = true,
                    }
                } else if let Some(r) = l.range {
                    // value - phi(x) lies in r - x_rng
                    if let Some(d) = r_sub(r, x_rng) {
                        delta = Some(match delta {
                            None => d,
                            Some(cur) => match r_hull(cur, d) {
                                Some(u) => u,
                                None => {
                                    delta_bad = true;
                                    cur
                                }
                            },
                        });
                    } else {
                        delta_bad = true;
                    }
                }
                match (range, l.range) {
                    (None, r) => range = r,
                    (Some(a), Some(b)) => range = r_hull(a, b),
                    (Some(_), None) => any_missing = true,
                }
            }
            if any_missing || range.is_none() {
                range = None;
            }
            if any_dep {
                Lin {
                    dep: true,
                    range,
                    delta: if delta_bad { None } else { delta },
                }
            } else {
                Lin {
                    dep: false,
                    range,
                    delta: None,
                }
            }
        }
        _ => Lin {
            dep: true,
            range: eval_val(f, env, x),
            delta: None,
        },
    }
}

fn bin_range(f: &Func, env: &Env, op: BinOp, a: ValueId, b: ValueId) -> Option<Rng> {
    let ra = eval_val(f, env, a);
    let rb = eval_val(f, env, b);
    bin_op_range(op, ra, rb)
}

fn inst_range(ctx: &Ctx, f: &Func, v: ValueId, env: &Env) -> Option<Rng> {
    let ev = |x: ValueId| eval_val(f, env, x);
    match f.insts.get(&v)? {
        InstKind::ConstInt(c) => Rng::point(*c as i128),
        InstKind::ConstBool(b) => Rng::point(if *b { 1 } else { 0 }),
        InstKind::Copy(a) => ev(*a),
        InstKind::Undef
        | InstKind::ConstBigInt(_)
        | InstKind::ConstNone
        | InstKind::ConstStr(_)
        | InstKind::ConstFloat(_)
        | InstKind::LoadGlobal { .. } => None,
        InstKind::Bin { op, a, b } => bin_range(f, env, *op, *a, *b),
        InstKind::Un { op, a } => {
            let ra = ev(*a)?;
            match op {
                UnOp::Neg => r_neg(ra),
                UnOp::Pos => Some(ra),
                UnOp::Invert => Rng::new(
                    ra.hi.checked_neg()?.checked_sub(1)?,
                    ra.lo.checked_neg()?.checked_sub(1)?,
                ),
                UnOp::Not => None,
            }
        }
        InstKind::Cmp { .. } | InstKind::Truthy { .. } => None,
        InstKind::Builtin { kind, args } => match kind {
            Builtin::Len | Builtin::StrBytesLen | Builtin::StrNext | Builtin::StrSplitCount => {
                Rng::new(0, i64::MAX as i128)
            }
            Builtin::Ord => Rng::new(0, 0x10FFFF),
            Builtin::IntCast => {
                let a = *args.first()?;
                match f.values[a].ty {
                    Ty::Int => ev(a),
                    Ty::Bool => Rng::new(0, 1),
                    _ => None,
                }
            }
            Builtin::Abs | Builtin::AbsNum => {
                let a = *args.first()?;
                if !matches!(f.values[a].ty, Ty::Int) {
                    return None;
                }
                let ra = ev(a)?;
                if ra.lo >= 0 {
                    Some(ra)
                } else if ra.hi <= 0 {
                    r_neg(ra)
                } else {
                    Rng::new(0, (-ra.lo).max(ra.hi))
                }
            }
            Builtin::Min | Builtin::Max => {
                let a = *args.first()?;
                if is_list_int_ty(&f.values[a].ty) {
                    env.get(&Key::ListInt).copied()
                } else {
                    None
                }
            }
            Builtin::Sum => None,
            Builtin::ModPos | Builtin::ModPosSmall | Builtin::ModPosU32 => {
                let m = args.get(1).and_then(|x| ev(*x));
                m.and_then(r_mod_bound)
            }
            _ => None,
        },
        InstKind::Call { func, .. } => ctx.ret_ranges.get(func).copied().flatten(),
        InstKind::GetItem { obj, .. } => {
            let ot = &f.values[*obj].ty;
            if is_list_int_ty(ot) {
                env.get(&Key::ListInt).copied()
            } else if is_dict_int_ty(ot) {
                env.get(&Key::DictVal).copied()
            } else {
                None
            }
        }
        InstKind::MethodCall { obj, method, .. } => {
            let ot = &f.values[*obj].ty;
            if is_list_int_ty(ot) && method == "pop" {
                env.get(&Key::ListInt).copied()
            } else {
                None
            }
        }
        InstKind::GetAttr { obj, name } => {
            if let Ty::Object(cname) = &f.values[*obj].ty {
                if let Some(&(ci, fi)) = ctx.field_ids.get(&(cname.clone(), name.clone())) {
                    if matches!(f.values[*obj].ty, Ty::Object(_)) {
                        return env.get(&Key::Field(ci, fi)).copied();
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Whether a store/append through a value of type `t` could write an integer
/// into a statically typed `list[int]` object (dynamic or element-erased list).
fn list_ty_may_alias_int_list(t: &Ty) -> bool {
    match t {
        Ty::Any | Ty::Unknown | Ty::Undef => true,
        Ty::List(e) => !is_list_int_ty(t) && !is_concrete_non_int_ty(e),
        _ => false,
    }
}

fn is_concrete_non_int_ty(t: &Ty) -> bool {
    matches!(
        t,
        Ty::Float
            | Ty::Bool
            | Ty::Str
            | Ty::List(_)
            | Ty::Dict(..)
            | Ty::Set(_)
            | Ty::Object(_)
            | Ty::File
            | Ty::None
            | Ty::Tuple(_)
    )
}

fn store_updates(
    ctx: &Ctx,
    f: &Func,
    v: ValueId,
    kind: &InstKind,
    env: &mut Env,
    unknown: &mut HashSet<Key>,
) {
    let upd = |env: &mut Env, key: Key, val: Option<Rng>, unknown: &mut HashSet<Key>| {
        if ctx.summary_top.contains(&key) || unknown.contains(&key) {
            return;
        }
        match val {
            Some(r) => {
                let n = match env.get(&key) {
                    Some(old) => r_hull(*old, r),
                    None => Some(r),
                };
                match n {
                    Some(u) => {
                        env.insert(key, u);
                    }
                    None => {
                        env.remove(&key);
                        unknown.insert(key);
                    }
                }
            }
            None => {
                env.remove(&key);
                unknown.insert(key);
            }
        }
    };
    match kind {
        InstKind::MakeList { elems } if is_list_int_ty(&f.values[v].ty) => {
            for e in elems {
                let r = eval_val(f, env, *e);
                upd(env, Key::ListInt, r, unknown);
            }
        }
        InstKind::MakeDict { pairs } if is_dict_int_ty(&f.values[v].ty) => {
            for (k, val) in pairs {
                let kr = eval_val(f, env, *k);
                let vr = eval_val(f, env, *val);
                upd(env, Key::DictKey, kr, unknown);
                upd(env, Key::DictVal, vr, unknown);
            }
        }
        InstKind::MakeSet { elems } if is_set_int_ty(&f.values[v].ty) => {
            for e in elems {
                let r = eval_val(f, env, *e);
                upd(env, Key::SetInt, r, unknown);
            }
        }
        InstKind::SetItem { obj, key, val } => {
            let ot = &f.values[*obj].ty;
            if is_list_int_ty(ot) {
                let r = eval_val(f, env, *val);
                upd(env, Key::ListInt, r, unknown);
            } else if is_dict_int_ty(ot) {
                let kr = eval_val(f, env, *key);
                let vr = eval_val(f, env, *val);
                upd(env, Key::DictKey, kr, unknown);
                upd(env, Key::DictVal, vr, unknown);
            } else if list_ty_may_alias_int_list(ot) {
                // A dynamically-typed or element-erased list store could alias
                // any `list[int]` value and introduce an untracked element.
                env.remove(&Key::ListInt);
                unknown.insert(Key::ListInt);
            }
        }
        InstKind::Builtin {
            kind: Builtin::ListAppend,
            args,
        } if args.len() == 2 => {
            if is_list_int_ty(&f.values[args[0]].ty) {
                let r = eval_val(f, env, args[1]);
                upd(env, Key::ListInt, r, unknown);
            } else if list_ty_may_alias_int_list(&f.values[args[0]].ty) {
                env.remove(&Key::ListInt);
                unknown.insert(Key::ListInt);
            }
        }
        InstKind::Builtin {
            kind: Builtin::ListRepeat,
            args,
        } if args.len() >= 1 => {
            // Result list repeats the source list; its elements are covered by
            // the source's summary (nothing new to add).
            let _ = args;
        }
        InstKind::Builtin {
            kind: Builtin::Range,
            ..
        } => {
            // `range()` materialises integer lists from bounds that are not
            // part of the `ListInt` store summary; a later `extend` could
            // otherwise smuggle untracked values into a tracked list.
            env.remove(&Key::ListInt);
            unknown.insert(Key::ListInt);
        }
        InstKind::Builtin {
            kind: Builtin::Sorted,
            args,
        } => {
            // `sorted(list[int])` only permutes tracked elements.  Sorting any
            // other source (set, dynamic list, ...) may introduce integer
            // values absent from the `ListInt` store summary.
            let src_is_i64_list = args
                .first()
                .map(|a| is_list_int_ty(&f.values[*a].ty))
                .unwrap_or(false);
            if !src_is_i64_list {
                env.remove(&Key::ListInt);
                unknown.insert(Key::ListInt);
            }
        }
        InstKind::MethodCall { obj, method, args } => {
            let ot = &f.values[*obj].ty;
            if is_list_int_ty(ot) {
                match method.as_str() {
                    "append" => {
                        let r = args.first().and_then(|a| eval_val(f, env, *a));
                        upd(env, Key::ListInt, r, unknown);
                    }
                    "insert" => {
                        let r = args.get(1).and_then(|a| eval_val(f, env, *a));
                        upd(env, Key::ListInt, r, unknown);
                    }
                    "extend" => {
                        if let Some(a) = args.first() {
                            if is_list_int_ty(&f.values[*a].ty) {
                                let r = env.get(&Key::ListInt).copied();
                                upd(env, Key::ListInt, r, unknown);
                            } else {
                                unknown.insert(Key::ListInt);
                                env.remove(&Key::ListInt);
                            }
                        }
                    }
                    _ => {}
                }
            } else if is_set_int_ty(ot) && method == "add" {
                let r = args.first().and_then(|a| eval_val(f, env, *a));
                upd(env, Key::SetInt, r, unknown);
            } else if list_ty_may_alias_int_list(ot)
                && matches!(
                    method.as_str(),
                    "append"
                        | "insert"
                        | "extend"
                        | "sort"
                        | "reverse"
                        | "clear"
                        | "pop"
                        | "remove"
                        | "update"
                )
            {
                // Dynamic / erased list mutation: cannot attribute the new
                // element range to the global `ListInt` summary.
                env.remove(&Key::ListInt);
                unknown.insert(Key::ListInt);
            }
            // A method that returns a freshly materialised list of ints from
            // some other container (e.g. `dict.values()`, `dict.keys()`) is an
            // untracked source for `ListInt`.
            if is_list_int_ty(&f.values[v].ty)
                && !(is_list_int_ty(ot) && matches!(method.as_str(), "copy" | "sorted"))
            {
                env.remove(&Key::ListInt);
                unknown.insert(Key::ListInt);
            }
        }
        InstKind::SetAttr { obj, name, val } => {
            if let Ty::Object(cname) = &f.values[*obj].ty {
                if let Some(&(ci, fi)) = ctx.field_ids.get(&(cname.clone(), name.clone())) {
                    let r = eval_val(f, env, *val);
                    upd(env, Key::Field(ci, fi), r, unknown);
                }
            }
        }
        _ => {}
    }
}

struct FuncAnalysis {
    val_ranges: Vec<Option<Rng>>,
    /// Refined value ranges at the entry of each block (from the final
    /// converged environment).  Used by later passes (bounds-check
    /// elimination) that need path-refined ranges at instruction sites.
    block_vals: Vec<HashMap<ValueId, Rng>>,
    ret: SumRange,
    out_sums: HashMap<Key, SumRange>,
    failed: bool,
    loops: Vec<Option<i64>>,
}

fn analyze_func(ctx: &Ctx, fi: usize, param_ranges: &[Option<Rng>]) -> FuncAnalysis {
    let f = &ctx.module.funcs[fi];
    let nvals = f.values.len();
    let nblocks = f.blocks.len();
    let mut failed = false;
    let mut header_loop: HashMap<BlockId, usize> = HashMap::new();
    for (li, m) in f.loops.iter().enumerate() {
        header_loop.insert(m.header, li);
    }
    let trips = &ctx.trips[fi];
    let mut summary_seed: Env = HashMap::new();
    for (li, m) in f.loops.iter().enumerate() {
        let _ = (li, m);
    }
    // Seed entry env with parameter ranges and module summaries.
    let mut entry_env: Env = HashMap::new();
    for (i, pv) in f.param_values.iter().enumerate() {
        if let Some(Some(r)) = param_ranges.get(i) {
            entry_env.insert(Key::Val(*pv), *r);
        }
    }
    let _ = &mut summary_seed;
    // Collect summary seeds from module: pass through ctx.summary_seed_env.
    for (k, r) in &ctx.summary_seed {
        entry_env.insert(*k, *r);
    }
    let preds = f.preds();
    let mut block_in: Vec<Env> = vec![HashMap::new(); nblocks];
    let mut edge_out: Vec<Vec<(BlockId, Env)>> = vec![Vec::new(); nblocks];
    let mut val_ranges: Vec<Option<Rng>> = vec![None; nvals];
    let mut ret = SumRange::Bottom;
    let mut unknown_stores: HashSet<Key> = HashSet::new();
    let mut converged = false;
    let mut poisoned: HashSet<ValueId> = HashSet::new();
    let max_rounds = 2400usize;
    let mut attempt = 0usize;
    'attempts: loop {
        block_in = vec![HashMap::new(); nblocks];
        edge_out = vec![Vec::new(); nblocks];
        val_ranges = vec![None; nvals];
        ret = SumRange::Bottom;
        unknown_stores.clear();
        converged = false;
        let mut last_moving: Vec<ValueId> = Vec::new();
        for round in 0..max_rounds {
            let old_in = block_in.clone();
            let old_edges = edge_out.clone();
            for b in 0..nblocks {
                // Gather incoming edges from predecessors.
                let mut incoming: Vec<(BlockId, Env)> = Vec::new();
                for p in &preds[b] {
                    for (succ, e) in &edge_out[*p] {
                        if *succ == b {
                            incoming.push((*p, e.clone()));
                        }
                    }
                }
                let is_entry = b == f.entry;
                let mut env: Env = if is_entry {
                    entry_env.clone()
                } else if let Some(&li) = header_loop.get(&b) {
                    let meta = &f.loops[li];
                    let pre: Vec<(BlockId, Env)> = incoming
                        .iter()
                        .filter(|(p, _)| {
                            *p < b || reachable(f, b, meta.exit).contains(p) == false && *p < b
                        })
                        .filter(|(p, _)| *p < b)
                        .cloned()
                        .collect();
                    let latches: Vec<(BlockId, Env)> =
                        incoming.iter().filter(|(p, _)| *p >= b).cloned().collect();
                    let pre_refs: Vec<&Env> = if pre.is_empty() {
                        vec![&entry_env]
                    } else {
                        pre.iter().map(|(_, e)| e).collect()
                    };
                    let pre_merged = merge_envs(&pre_refs, &ctx.summary_top);
                    let latch_refs: Vec<&Env> = latches.iter().map(|(_, e)| e).collect();
                    let latch_merged = merge_envs(&latch_refs, &ctx.summary_top);
                    let mut env: Env = pre_merged.clone();
                    // Summary keys: hull pre and latch.
                    let mut skeys: HashSet<Key> = HashSet::new();
                    for k in pre_merged.keys().chain(latch_merged.keys()) {
                        if k.is_summary() {
                            skeys.insert(*k);
                        }
                    }
                    for k in skeys {
                        let mut acc: Option<Rng> = None;
                        for src in [&pre_merged, &latch_merged] {
                            if let Some(r) = src.get(&k) {
                                acc = match acc {
                                    None => Some(*r),
                                    Some(a) => match r_hull(a, *r) {
                                        Some(u) => Some(u),
                                        None => {
                                            acc = None;
                                            break;
                                        }
                                    },
                                };
                            }
                        }
                        match acc {
                            Some(r) => {
                                env.insert(k, r);
                            }
                            None => {
                                env.remove(&k);
                            }
                        }
                    }
                    // Header phis.
                    for v in &f.blocks[b].insts {
                        let ops = match f.insts.get(v) {
                            Some(InstKind::Phi(ops)) => ops.clone(),
                            _ => continue,
                        };
                        if poisoned.contains(v) {
                            env.remove(&Key::Val(*v));
                            continue;
                        }
                        let mut init_r: Option<Rng> = None;
                        let mut back_ops: Vec<(BlockId, ValueId, Env)> = Vec::new();
                        for (pred, op) in &ops {
                            if *pred < b {
                                init_r = eval_val(f, &pre_merged, *op)
                                    .or_else(|| eval_val(f, &entry_env, *op));
                                if init_r.is_none() {
                                    init_r = match f.insts.get(op) {
                                        Some(InstKind::ConstInt(c)) => Rng::point(*c as i128),
                                        _ => None,
                                    };
                                }
                            } else {
                                let e = latches
                                    .iter()
                                    .find(|(p, _)| *p == *pred)
                                    .map(|(_, e)| e.clone())
                                    .unwrap_or_else(|| latch_merged.clone());
                                back_ops.push((*pred, *op, e));
                            }
                        }
                        if init_r.is_none() {
                            if let Some(iv) = meta.init.get(v) {
                                init_r = eval_val(f, &pre_merged, *iv).or_else(|| {
                                    match f.insts.get(iv) {
                                        Some(InstKind::ConstInt(c)) => Rng::point(*c as i128),
                                        _ => None,
                                    }
                                });
                            }
                        }
                        let init_rng = match init_r {
                            Some(r) => r,
                            None => {
                                // Try current previous-round environment for phi init
                                // from preheader edge; unknown stays unknown.
                                env.remove(&Key::Val(*v));
                                continue;
                            }
                        };
                        let mut result: Option<Rng> = None;
                        if !back_ops.is_empty() {
                            let mut back_ranges: Vec<Option<Rng>> = Vec::new();
                            let mut all_some = true;
                            for (_, op, e) in &back_ops {
                                let r = eval_val(f, e, *op);
                                if r.is_none() {
                                    all_some = false;
                                }
                                back_ranges.push(r);
                            }
                            let mut accelerated = false;
                            if let Some(n) = trips[li] {
                                let cur_phi_rng =
                                    env.get(&Key::Val(*v)).copied().unwrap_or(init_rng);
                                let mut d_lo: Option<i128> = None;
                                let mut d_hi: Option<i128> = None;
                                let mut all_lin = true;
                                for (_, op, e) in &back_ops {
                                    let lin = eval_linear(f, e, *op, *v, cur_phi_rng, 0);
                                    match (lin.dep, lin.delta) {
                                        (true, Some(d)) => {
                                            d_lo = Some(d_lo.map(|x| x.min(d.lo)).unwrap_or(d.lo));
                                            d_hi = Some(d_hi.map(|x| x.max(d.hi)).unwrap_or(d.hi));
                                        }
                                        _ => {
                                            all_lin = false;
                                            break;
                                        }
                                    }
                                }
                                if all_lin {
                                    let n = n as i128;
                                    let lo = init_rng.lo + n * d_lo.unwrap_or(0).min(0);
                                    let hi = init_rng.hi + n * d_hi.unwrap_or(0).max(0);
                                    let acc_lo = init_rng.lo.min(lo);
                                    let acc_hi = init_rng.hi.max(hi);
                                    match Rng::new(acc_lo, acc_hi) {
                                        Some(r) => {
                                            result = Some(r);
                                            accelerated = true;
                                        }
                                        None => {
                                            result = None;
                                            accelerated = true;
                                        }
                                    }
                                }
                            }
                            if !accelerated {
                                if all_some {
                                    let mut acc = init_rng;
                                    let mut ok = true;
                                    for br in back_ranges.iter().flatten() {
                                        match r_hull(acc, *br) {
                                            Some(u) => acc = u,
                                            None => {
                                                ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    if ok {
                                        result = Some(acc);
                                    }
                                }
                            }
                        } else {
                            result = Some(init_rng);
                        }
                        match result {
                            Some(r) => {
                                env.insert(Key::Val(*v), r);
                            }
                            None => {
                                // Bootstrap the ascending iteration: in the first two
                                // rounds keep the initial value (and then the previous
                                // round's estimate) so backedge dependencies on other
                                // loops' environments can be established.  From round 2
                                // onwards an unproven phi is dropped.
                                if round < 2 {
                                    if let Some(prev) =
                                        old_in.get(b).and_then(|e| e.get(&Key::Val(*v)))
                                    {
                                        env.insert(Key::Val(*v), *prev);
                                    } else {
                                        env.insert(Key::Val(*v), init_rng);
                                    }
                                } else {
                                    env.remove(&Key::Val(*v));
                                }
                            }
                        }
                    }
                    env
                } else {
                    let refs: Vec<&Env> = incoming.iter().map(|(_, e)| e).collect();
                    let mut env = merge_envs(&refs, &ctx.summary_top);
                    // Non-header phis.
                    for v in &f.blocks[b].insts {
                        if let Some(InstKind::Phi(ops)) = f.insts.get(v) {
                            let mut acc: Option<Rng> = None;
                            let mut ok = !ops.is_empty();
                            for (pred, op) in ops {
                                let e = incoming.iter().find(|(p, _)| p == pred).map(|(_, e)| e);
                                let r = e.and_then(|e| eval_val(f, e, *op));
                                match (acc, r) {
                                    (None, Some(r)) => acc = Some(r),
                                    (Some(a), Some(r)) => match r_hull(a, r) {
                                        Some(u) => acc = Some(u),
                                        None => {
                                            ok = false;
                                            break;
                                        }
                                    },
                                    (_, None) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                if let Some(r) = acc {
                                    env.insert(Key::Val(*v), r);
                                }
                            } else {
                                env.remove(&Key::Val(*v));
                            }
                        }
                    }
                    env
                };
                if is_entry {
                    // Entry block phis are not expected; params already seeded.
                }
                block_in[b] = env.clone();
                // Simulate instructions.
                let insts = f.blocks[b].insts.clone();
                for v in &insts {
                    let kind = match f.insts.get(v) {
                        Some(k) => k.clone(),
                        None => continue,
                    };
                    if matches!(kind, InstKind::Phi(_)) {
                        val_ranges[*v] = env.get(&Key::Val(*v)).copied();
                        continue;
                    }
                    let r = inst_range(ctx, f, *v, &env);
                    store_updates(ctx, f, *v, &kind, &mut env, &mut unknown_stores);
                    match r {
                        Some(r) => {
                            env.insert(Key::Val(*v), r);
                            val_ranges[*v] = Some(r);
                        }
                        None => {
                            env.remove(&Key::Val(*v));
                            val_ranges[*v] = None;
                        }
                    }
                }
                // Terminator edges with branch refinement.
                let mut outs: Vec<(BlockId, Env)> = Vec::new();
                match &f.blocks[b].term {
                    Term::Goto(t) => {
                        outs.push((*t, env.clone()));
                    }
                    Term::Branch {
                        cond,
                        then_b,
                        else_b,
                    } => {
                        let mut et = env.clone();
                        refine_cond(f, &mut et, *cond, true);
                        let mut ee = env.clone();
                        refine_cond(f, &mut ee, *cond, false);
                        outs.push((*then_b, et));
                        outs.push((*else_b, ee));
                    }
                    Term::Return(Some(rv)) => {
                        let rr = SumRange::from_opt(eval_val(f, &env, *rv));
                        ret = ret.hull(rr);
                    }
                    _ => {}
                }
                edge_out[b] = outs;
            }
            let stable = block_in == old_in && edge_out == old_edges;
            if stable {
                converged = true;
                break;
            }
            // Record loop-header phis whose range is still moving after this round.
            last_moving.clear();
            for (b, blk) in f.blocks.iter().enumerate() {
                if !header_loop.contains_key(&b) {
                    continue;
                }
                for v in &blk.insts {
                    if matches!(f.insts.get(v), Some(InstKind::Phi(_)))
                        && old_in.get(b).and_then(|e| e.get(&Key::Val(*v)))
                            != block_in.get(b).and_then(|e| e.get(&Key::Val(*v)))
                    {
                        last_moving.push(*v);
                    }
                }
            }
        }
        if converged {
            break 'attempts;
        }
        // Non-convergent (e.g. an accumulator bounded only by a dynamic loop
        // length): force the still-moving header phis to unknown and re-run so
        // the rest of the function can still be analysed precisely.
        let mut newly_poisoned = 0usize;
        for v in &last_moving {
            if poisoned.insert(*v) {
                newly_poisoned += 1;
            }
        }
        attempt += 1;
        if newly_poisoned == 0 || attempt > 8 {
            failed = true;
            break 'attempts;
        }
    }
    if std::env::var("NYXO_RANGE_DEBUG").is_ok() {
        eprintln!(
            "  func {} converged={} failed={} poisoned={:?}",
            ctx.module.funcs[fi].name, converged, failed, poisoned
        );
    }
    // Recompute return summary from final state if not failed: the last round
    // already recorded it, but `ret` accumulates hulls across rounds, fine.
    let mut out_sums: HashMap<Key, SumRange> = HashMap::new();
    if failed {
        for k in ctx.all_summary_keys.iter() {
            out_sums.insert(*k, SumRange::Top);
        }
        val_ranges.iter_mut().for_each(|r| *r = None);
        ret = SumRange::Top;
    } else {
        // Harvest summary keys from all block-out environments.
        for outs in &edge_out {
            for (_, env) in outs {
                for (k, r) in env {
                    if k.is_summary() {
                        out_sums
                            .entry(*k)
                            .and_modify(|e| *e = e.hull(SumRange::Range(*r)))
                            .or_insert(SumRange::Range(*r));
                    }
                }
            }
        }
        for k in &unknown_stores {
            out_sums.insert(*k, SumRange::Top);
        }
        for k in &ctx.summary_top {
            if ctx.all_summary_keys.contains(k) {
                out_sums.insert(*k, SumRange::Top);
            }
        }
    }
    let mut block_vals: Vec<HashMap<ValueId, Rng>> = vec![HashMap::new(); nblocks];
    if !failed {
        for (b, env) in block_in.iter().enumerate() {
            for (k, r) in env {
                if let Key::Val(v) = k {
                    block_vals[b].insert(*v, *r);
                }
            }
        }
    }
    FuncAnalysis {
        val_ranges,
        block_vals,
        ret,
        out_sums,
        failed,
        loops: trips.clone(),
    }
}

/// Complete range analysis result for a module.
pub struct ModuleRanges {
    pub per_func: Vec<Vec<Option<Rng>>>,
    /// Per function, per block: refined value ranges from the block-entry
    /// environment of the converged range analysis.
    pub block_vals: Vec<Vec<HashMap<ValueId, Rng>>>,
    pub list_int: SumRange,
    pub dict_key: SumRange,
    pub dict_val: SumRange,
    pub set_int: SumRange,
    pub fields: HashMap<(usize, usize), SumRange>,
    pub ret_per_func: Vec<SumRange>,
    pub failed: bool,
}

pub fn analyze_module(module: &mut IrModule) -> ModuleRanges {
    let fids = field_ids(module);
    let mut all_summary_keys: HashSet<Key> = HashSet::new();
    for k in [Key::ListInt, Key::DictKey, Key::DictVal, Key::SetInt] {
        all_summary_keys.insert(k);
    }
    let mut field_keys: Vec<(Key, (usize, usize))> = Vec::new();
    for c in &module.classes {
        for (fi, (name, _)) in c.fields.iter().enumerate() {
            if let Some(&(ci, fj)) = fids.get(&(c.name.clone(), name.clone())) {
                let k = Key::Field(ci, fj);
                all_summary_keys.insert(k);
                field_keys.push((k, (ci, fi)));
            }
        }
    }
    let _ = field_keys;
    // Trip counts for each function's loops.
    let trips: Vec<Vec<Option<i64>>> = module
        .funcs
        .iter()
        .map(|f| f.loops.iter().map(|m| loop_trip_count(f, m)).collect())
        .collect();
    // Make trip counts visible to eval_linear during the analysis itself.
    for (fi, f) in module.funcs.iter_mut().enumerate() {
        for (li, m) in f.loops.iter_mut().enumerate() {
            m.trip_count = trips[fi][li];
        }
    }
    let nfuncs = module.funcs.len();
    let mut param_ranges: Vec<Vec<SumRange>> = module
        .funcs
        .iter()
        .map(|f| vec![SumRange::Bottom; f.param_values.len()])
        .collect();
    let mut ret_ranges: HashMap<String, SumRange> = HashMap::new();
    let mut module_sums: HashMap<Key, SumRange> = HashMap::new();
    for k in &all_summary_keys {
        module_sums.insert(*k, SumRange::Bottom);
    }
    let mut last_vals: Vec<Vec<Option<Rng>>> = vec![Vec::new(); nfuncs];
    let mut last_block_vals: Vec<Vec<HashMap<ValueId, Rng>>> = vec![Vec::new(); nfuncs];
    let mut failed_any = false;
    for _round in 0..14 {
        // Build summary seed/top from module_sums.
        let mut seed: Env = HashMap::new();
        let mut top: HashSet<Key> = HashSet::new();
        for (k, v) in &module_sums {
            match v {
                SumRange::Range(r) => {
                    seed.insert(*k, *r);
                }
                SumRange::Top => {
                    top.insert(*k);
                }
                SumRange::Bottom => {}
            }
        }
        let ret_opt: HashMap<String, Option<Rng>> = module
            .funcs
            .iter()
            .map(|f| {
                let r = ret_ranges
                    .get(&f.name)
                    .copied()
                    .unwrap_or(SumRange::Bottom)
                    .opt();
                (f.name.clone(), r)
            })
            .collect();
        let ctx = Ctx {
            module,
            field_ids: fids.clone(),
            trips: trips.clone(),
            ret_ranges: ret_opt,
            summary_top: top.clone(),
            summary_seed: seed.clone(),
            all_summary_keys: all_summary_keys.clone(),
        };
        let mut results: Vec<FuncAnalysis> = Vec::new();
        for fi in 0..nfuncs {
            let pr: Vec<Option<Rng>> = param_ranges[fi].iter().map(|s| s.opt()).collect();
            results.push(analyze_func(&ctx, fi, &pr));
        }
        // Collect new module summaries, return ranges, and call-site args.
        let mut new_sums: HashMap<Key, SumRange> = module_sums.clone();
        for r in &results {
            if r.failed {
                failed_any = true;
                for k in &all_summary_keys {
                    new_sums.insert(*k, SumRange::Top);
                }
            }
            for (k, v) in &r.out_sums {
                let e = new_sums.entry(*k).or_insert(SumRange::Bottom);
                *e = e.hull(*v);
            }
        }
        let mut new_ret: HashMap<String, SumRange> = ret_ranges.clone();
        for (fi, r) in results.iter().enumerate() {
            let name = &module.funcs[fi].name;
            let e = new_ret.entry(name.clone()).or_insert(SumRange::Bottom);
            *e = e.hull(r.ret);
        }
        // Propagate call-site argument ranges into callee parameters.
        let name_to_idx: HashMap<String, usize> = module
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i))
            .collect();
        let mut new_params = param_ranges.clone();
        for fi in 0..nfuncs {
            let f = &module.funcs[fi];
            let vals = &results[fi].val_ranges;
            for v in 0..f.values.len() {
                match f.insts.get(&v) {
                    Some(InstKind::Call { func, args }) => {
                        if let Some(&ci) = name_to_idx.get(func) {
                            let nparams = module.funcs[ci].param_values.len();
                            for j in 0..nparams.min(args.len()) {
                                let ar = vals
                                    .get(args[j])
                                    .copied()
                                    .flatten()
                                    .map(SumRange::Range)
                                    .unwrap_or(SumRange::Top);
                                let e = &mut new_params[ci][j];
                                *e = e.hull(ar);
                            }
                        }
                    }
                    Some(InstKind::MakeObject { class, args }) => {
                        if let Some(init) = module
                            .classes
                            .iter()
                            .find(|c| &c.name == class)
                            .and_then(|c| c.init.clone())
                        {
                            if let Some(&ci) = name_to_idx.get(&init) {
                                for (j, a) in args.iter().enumerate() {
                                    let pj = j + 1;
                                    if pj < new_params[ci].len() {
                                        let ar = vals
                                            .get(*a)
                                            .copied()
                                            .flatten()
                                            .map(SumRange::Range)
                                            .unwrap_or(SumRange::Top);
                                        let e = &mut new_params[ci][pj];
                                        *e = e.hull(ar);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for fi in 0..nfuncs {
            last_vals[fi] = results[fi].val_ranges.clone();
            last_block_vals[fi] = results[fi].block_vals.clone();
        }
        let changed =
            new_sums != module_sums || new_ret != ret_ranges || new_params != param_ranges;
        module_sums = new_sums;
        ret_ranges = new_ret;
        param_ranges = new_params;
        if !changed {
            break;
        }
    }
    let mut fields: HashMap<(usize, usize), SumRange> = HashMap::new();
    for c in &module.classes {
        for (name, _) in &c.fields {
            if let Some(&(ci, fi)) = fids.get(&(c.name.clone(), name.clone())) {
                fields.insert(
                    (ci, fi),
                    module_sums
                        .get(&Key::Field(ci, fi))
                        .copied()
                        .unwrap_or(SumRange::Bottom),
                );
            }
        }
    }
    // Record trip counts into loop metadata.
    for (fi, f) in module.funcs.iter_mut().enumerate() {
        for (li, m) in f.loops.iter_mut().enumerate() {
            m.trip_count = trips[fi][li];
        }
    }
    let ret_per_func: Vec<SumRange> = module
        .funcs
        .iter()
        .map(|f| ret_ranges.get(&f.name).copied().unwrap_or(SumRange::Bottom))
        .collect();
    ModuleRanges {
        per_func: last_vals,
        block_vals: last_block_vals,
        list_int: module_sums
            .get(&Key::ListInt)
            .copied()
            .unwrap_or(SumRange::Bottom),
        dict_key: module_sums
            .get(&Key::DictKey)
            .copied()
            .unwrap_or(SumRange::Bottom),
        dict_val: module_sums
            .get(&Key::DictVal)
            .copied()
            .unwrap_or(SumRange::Bottom),
        set_int: module_sums
            .get(&Key::SetInt)
            .copied()
            .unwrap_or(SumRange::Bottom),
        fields,
        ret_per_func,
        failed: failed_any,
    }
}
