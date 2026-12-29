//! Static list-length analysis and bounds-check elimination.
//!
//! Tracks allocation-site list objects through the SSA CFG with a small
//! abstract state (length interval, element-length hull and element container
//! membership) and summarises counted loops via per-iteration deltas.  A
//! `GetItem`/`SetItem` is lowered to its unchecked form only when the index
//! range (from path-refined range analysis) is proven non-negative and
//! strictly below the list's proven minimum length, and no alias or unknown
//! mutation can invalidate that fact.

use std::collections::{HashMap, HashSet, VecDeque};

use super::ir::*;
use super::range::{const_int, ModuleRanges, Rng};

const MAX_DEPTH: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Loc {
    Site(ValueId),
    Elem(Box<Loc>),
}

fn r_hull(a: Rng, b: Rng) -> Rng {
    Rng {
        lo: a.lo.min(b.lo),
        hi: a.hi.max(b.hi),
    }
}

fn r_scale(a: Rng, n: i128) -> Option<Rng> {
    let x = a.lo.checked_mul(n)?;
    let y = a.hi.checked_mul(n)?;
    Rng::new(x.min(y), y.max(y))
}

fn depth(l: &Loc) -> usize {
    match l {
        Loc::Site(_) => 0,
        Loc::Elem(i) => 1 + depth(i),
    }
}

fn elem_loc(l: &Loc) -> Option<Loc> {
    if depth(l) < MAX_DEPTH {
        Some(Loc::Elem(Box::new(l.clone())))
    } else {
        None
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Pts {
    locs: HashSet<Loc>,
    unknown: bool,
}

impl Pts {
    fn merge(&mut self, other: &Pts) -> bool {
        let mut changed = false;
        for l in &other.locs {
            if self.locs.insert(l.clone()) {
                changed = true;
            }
        }
        if other.unknown && !self.unknown {
            self.unknown = true;
            changed = true;
        }
        changed
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Sym {
    Const(Rng),
    Affine(Loc, Rng),
}

#[derive(Clone, Debug, PartialEq)]
enum ElemF {
    Empty,
    Rng(Rng),
}

#[derive(Clone, Debug, Default, PartialEq)]
struct State {
    len: HashMap<Loc, Sym>,
    elem: HashMap<Loc, ElemF>,
    member: HashMap<Loc, HashSet<Loc>>,
}

fn join_sym(a: &Sym, b: &Sym) -> Option<Sym> {
    match (a, b) {
        (Sym::Const(x), Sym::Const(y)) => Some(Sym::Const(r_hull(*x, *y))),
        (Sym::Affine(l1, x), Sym::Affine(l2, y)) if l1 == l2 => {
            Some(Sym::Affine(l1.clone(), r_hull(*x, *y)))
        }
        _ => None,
    }
}

fn join_elem(a: &ElemF, b: &ElemF) -> ElemF {
    match (a, b) {
        (ElemF::Empty, x) | (x, ElemF::Empty) => x.clone(),
        (ElemF::Rng(x), ElemF::Rng(y)) => ElemF::Rng(r_hull(*x, *y)),
    }
}

fn join_state(a: &State, b: &State) -> State {
    let mut out = State::default();
    for (k, va) in &a.len {
        if let Some(vb) = b.len.get(k) {
            if let Some(v) = join_sym(va, vb) {
                out.len.insert(k.clone(), v);
            }
        }
    }
    for (k, va) in &a.elem {
        if let Some(vb) = b.elem.get(k) {
            out.elem.insert(k.clone(), join_elem(va, vb));
        }
    }
    for (k, set) in a.member.iter().chain(b.member.iter()) {
        out.member
            .entry(k.clone())
            .or_default()
            .extend(set.iter().cloned());
    }
    out
}

#[derive(Clone, Debug)]
enum SiteInfo {
    MakeList(Vec<ValueId>),
    Repeat { src: ValueId, count: ValueId },
    Copy { obj: ValueId },
}

#[derive(Clone, Debug)]
struct LoopInfo {
    header: BlockId,
    exit: BlockId,
    cond: BlockId,
    trips: Option<i64>,
    blocks: HashSet<BlockId>,
    parent: Option<usize>,
    early_exit: bool,
}

enum LenOp {
    Add(i64),
    Clear,
    Top,
}

fn build_loops(f: &Func) -> Vec<LoopInfo> {
    let preds = f.preds();
    let nb = f.blocks.len();
    let all: HashSet<BlockId> = (0..nb).collect();
    let mut dom: Vec<HashSet<BlockId>> = vec![all.clone(); nb];
    dom[f.entry] = HashSet::from([f.entry]);
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..nb {
            if b == f.entry || preds[b].is_empty() {
                continue;
            }
            let mut it = preds[b].iter();
            let mut new = match it.next() {
                Some(p) => dom[*p].clone(),
                None => continue,
            };
            for p in it {
                new.retain(|x| dom[*p].contains(x));
            }
            new.insert(b);
            if new != dom[b] {
                dom[b] = new;
                changed = true;
            }
        }
    }
    let mut loops: Vec<LoopInfo> = Vec::new();
    for m in f.loops.iter() {
        let header = m.header;
        let exit = m.exit;
        let cond = m.cond_block;
        let mut blocks: HashSet<BlockId> = HashSet::new();
        blocks.insert(header);
        for p in &preds[header] {
            if *p == header || !dom[*p].contains(&header) {
                continue;
            }
            let mut st = vec![*p];
            while let Some(x) = st.pop() {
                if x == header || !blocks.insert(x) {
                    continue;
                }
                for q in &preds[x] {
                    st.push(*q);
                }
            }
        }
        let mut early = false;
        for b in &blocks {
            let allowed = *b == header || *b == cond;
            match &f.blocks[*b].term {
                Term::Goto(t) => {
                    if !blocks.contains(t) && !(allowed && *t == exit) {
                        early = true;
                    }
                }
                Term::Branch { then_b, else_b, .. } => {
                    for t in [*then_b, *else_b] {
                        if !blocks.contains(&t) && !(allowed && t == exit) {
                            early = true;
                        }
                    }
                }
                Term::Return(_) => {
                    if !allowed {
                        early = true;
                    }
                }
                Term::Unreachable => {}
            }
        }
        loops.push(LoopInfo {
            header,
            exit,
            cond,
            trips: m.trip_count,
            blocks,
            parent: None,
            early_exit: early,
        });
    }
    for i in 0..loops.len() {
        let h = loops[i].header;
        let mut best: Option<usize> = None;
        for j in 0..loops.len() {
            if i == j || !loops[j].blocks.contains(&h) {
                continue;
            }
            if best
                .map(|b| loops[j].blocks.len() < loops[b].blocks.len())
                .unwrap_or(true)
            {
                best = Some(j);
            }
        }
        loops[i].parent = best;
    }
    loops
}

struct Bce<'a> {
    f: &'a Func,
    fi: usize,
    ranges: &'a ModuleRanges,
    pts: Vec<Pts>,
    site_info: HashMap<ValueId, SiteInfo>,
    escaped: HashSet<Loc>,
    stores: HashMap<Loc, HashSet<Loc>>,
    shares: HashMap<Loc, HashSet<Loc>>,
    loops: Vec<LoopInfo>,
    header_loop: HashMap<BlockId, usize>,
    block_entry: Vec<Option<State>>,
}

fn is_list_val(f: &Func, v: ValueId) -> bool {
    matches!(f.values[v].rep, Rep::List(_))
}

fn compute_pts(f: &Func, site_info: &HashMap<ValueId, SiteInfo>) -> Vec<Pts> {
    let n = f.values.len();
    let mut pts = vec![Pts::default(); n];
    for v in 0..n {
        if is_list_val(f, v) && !f.insts.contains_key(&v) {
            pts[v].unknown = true;
        }
    }
    loop {
        let mut changed = false;
        for v in 0..n {
            if !is_list_val(f, v) {
                continue;
            }
            let inst = match f.insts.get(&v) {
                Some(i) => i,
                None => continue,
            };
            let mut p = Pts::default();
            match inst {
                InstKind::MakeList { .. } => {
                    p.locs.insert(Loc::Site(v));
                }
                InstKind::Copy(a) => {
                    if is_list_val(f, *a) {
                        p.merge(&pts[*a]);
                    } else {
                        p.unknown = true;
                    }
                }
                InstKind::Phi(ops) => {
                    for (_, op) in ops {
                        if is_list_val(f, *op) {
                            p.merge(&pts[*op]);
                        } else {
                            p.unknown = true;
                        }
                    }
                }
                InstKind::Bin { op: BinOp::Mul, .. } if site_info.contains_key(&v) => {
                    p.locs.insert(Loc::Site(v));
                }
                InstKind::Builtin {
                    kind: Builtin::ListRepeat,
                    ..
                } if site_info.contains_key(&v) => {
                    p.locs.insert(Loc::Site(v));
                }
                InstKind::MethodCall { method, .. }
                    if method == "copy" && site_info.contains_key(&v) =>
                {
                    p.locs.insert(Loc::Site(v));
                }
                InstKind::GetItem { obj, .. } => {
                    let po = &pts[*obj];
                    if po.unknown || po.locs.is_empty() {
                        p.unknown = true;
                    }
                    for l in &po.locs {
                        match elem_loc(l) {
                            Some(e) => {
                                p.locs.insert(e);
                            }
                            None => {
                                p.unknown = true;
                            }
                        }
                    }
                }
                _ => {
                    p.unknown = true;
                }
            }
            if p != pts[v] {
                pts[v] = p;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    pts
}

fn compute_escape(
    f: &Func,
    pts: &[Pts],
    site_info: &HashMap<ValueId, SiteInfo>,
) -> (
    HashSet<Loc>,
    HashMap<Loc, HashSet<Loc>>,
    HashMap<Loc, HashSet<Loc>>,
) {
    let mut stores: HashMap<Loc, HashSet<Loc>> = HashMap::new();
    let mut shares: HashMap<Loc, HashSet<Loc>> = HashMap::new();
    let mut raw: HashSet<Loc> = HashSet::new();
    let mut add_store = |c: &Loc, val: ValueId, stores: &mut HashMap<Loc, HashSet<Loc>>| {
        for l in &pts[val].locs {
            stores.entry(c.clone()).or_default().insert(l.clone());
        }
    };
    for blk in &f.blocks {
        for v in &blk.insts {
            let inst = match f.insts.get(v) {
                Some(i) => i,
                None => continue,
            };
            match inst {
                InstKind::MakeList { elems } => {
                    if site_info.contains_key(v) {
                        let c = Loc::Site(*v);
                        for e in elems {
                            if is_list_val(f, *e) {
                                add_store(&c, *e, &mut stores);
                            }
                        }
                    } else {
                        for e in elems {
                            for l in &pts[*e].locs {
                                raw.insert(l.clone());
                            }
                        }
                    }
                }
                InstKind::Bin {
                    op: BinOp::Mul,
                    a,
                    b,
                } => {
                    if let Some(SiteInfo::Repeat { src, .. }) = site_info.get(v) {
                        let c = Loc::Site(*v);
                        for l in &pts[*src].locs {
                            shares.entry(c.clone()).or_default().insert(l.clone());
                        }
                    } else {
                        for x in [a, b] {
                            for l in &pts[*x].locs {
                                raw.insert(l.clone());
                            }
                        }
                    }
                }
                InstKind::Bin { a, b, .. } => {
                    for x in [a, b] {
                        for l in &pts[*x].locs {
                            raw.insert(l.clone());
                        }
                    }
                }
                InstKind::Builtin { kind, args } => match kind {
                    Builtin::ListRepeat => {
                        if let Some(SiteInfo::Repeat { src, .. }) = site_info.get(v) {
                            let c = Loc::Site(*v);
                            for l in &pts[*src].locs {
                                shares.entry(c.clone()).or_default().insert(l.clone());
                            }
                        } else {
                            for a in args {
                                for l in &pts[*a].locs {
                                    raw.insert(l.clone());
                                }
                            }
                        }
                    }
                    Builtin::Len => {}
                    Builtin::ListAppend => {
                        if args.len() >= 2 {
                            let cpts = &pts[args[0]];
                            if !cpts.locs.is_empty() && cpts.unknown {
                                for l in &pts[args[1]].locs {
                                    raw.insert(l.clone());
                                }
                            }
                            for c in &cpts.locs {
                                add_store(c, args[1], &mut stores);
                            }
                            if cpts.locs.is_empty() {
                                for l in &pts[args[1]].locs {
                                    raw.insert(l.clone());
                                }
                            }
                        }
                    }
                    Builtin::Print
                    | Builtin::Sum
                    | Builtin::Min
                    | Builtin::Max
                    | Builtin::Contains
                    | Builtin::StrJoin
                    | Builtin::StrFormat
                    | Builtin::Repr
                    | Builtin::BoolCast
                    | Builtin::StrCast => {}
                    _ => {
                        for a in args {
                            for l in &pts[*a].locs {
                                raw.insert(l.clone());
                            }
                        }
                    }
                },
                InstKind::MethodCall { obj, method, args } => {
                    if is_list_val(f, *obj) {
                        match method.as_str() {
                            "append" => {
                                if let Some(a0) = args.first() {
                                    let cpts = &pts[*obj];
                                    if cpts.unknown {
                                        for l in &pts[*a0].locs {
                                            raw.insert(l.clone());
                                        }
                                    }
                                    for c in &cpts.locs {
                                        add_store(c, *a0, &mut stores);
                                    }
                                }
                            }
                            "copy" => {
                                if let Some(SiteInfo::Copy { obj: o }) = site_info.get(v) {
                                    let c = Loc::Site(*v);
                                    for l in &pts[*o].locs {
                                        shares.entry(c.clone()).or_default().insert(l.clone());
                                    }
                                } else {
                                    for l in &pts[*obj].locs {
                                        raw.insert(l.clone());
                                    }
                                }
                            }
                            "sort" | "reverse" | "clear" | "index" | "count" => {}
                            _ => {
                                for l in &pts[*obj].locs {
                                    raw.insert(l.clone());
                                }
                                for a in args {
                                    for l in &pts[*a].locs {
                                        raw.insert(l.clone());
                                    }
                                }
                            }
                        }
                    } else {
                        for l in &pts[*obj].locs {
                            raw.insert(l.clone());
                        }
                        for a in args {
                            for l in &pts[*a].locs {
                                raw.insert(l.clone());
                            }
                        }
                    }
                }
                InstKind::SetItem { obj, key: _, val } => {
                    if is_list_val(f, *val) {
                        let cpts = &pts[*obj];
                        if !is_list_val(f, *obj) || cpts.unknown || cpts.locs.is_empty() {
                            for l in &pts[*val].locs {
                                raw.insert(l.clone());
                            }
                        }
                        for c in &cpts.locs {
                            add_store(c, *val, &mut stores);
                        }
                    }
                }
                InstKind::DelItem { obj, .. } => {
                    for l in &pts[*obj].locs {
                        raw.insert(l.clone());
                    }
                }
                InstKind::GetItem { .. }
                | InstKind::GetAttr { .. }
                | InstKind::Copy(_)
                | InstKind::Phi(_)
                | InstKind::Cmp { .. }
                | InstKind::Truthy { .. }
                | InstKind::ConstInt(_)
                | InstKind::ConstBigInt(_)
                | InstKind::ConstFloat(_)
                | InstKind::ConstBool(_)
                | InstKind::ConstStr(_)
                | InstKind::ConstNone
                | InstKind::Undef
                | InstKind::LoadGlobal { .. }
                | InstKind::BigMulLow { .. }
                | InstKind::BigAddLow { .. }
                | InstKind::BigMulSmallAddLow { .. }
                | InstKind::BigMulAddLow { .. } => {}
                InstKind::Call { args, .. }
                | InstKind::MakeObject { args, .. }
                | InstKind::MakeSet { elems: args } => {
                    for a in args {
                        for l in &pts[*a].locs {
                            raw.insert(l.clone());
                        }
                    }
                }
                InstKind::StoreGlobal { val, .. } | InstKind::SetAttr { val, .. } => {
                    for l in &pts[*val].locs {
                        raw.insert(l.clone());
                    }
                }
                InstKind::MakeDict { pairs } => {
                    for (k, v2) in pairs {
                        for x in [k, v2] {
                            for l in &pts[*x].locs {
                                raw.insert(l.clone());
                            }
                        }
                    }
                }
                InstKind::AiCall { args, kwargs, .. } => {
                    for x in args.iter().chain(kwargs.iter().map(|(_, v2)| v2)) {
                        for l in &pts[*x].locs {
                            raw.insert(l.clone());
                        }
                    }
                }
                InstKind::AiMethod {
                    obj, args, kwargs, ..
                } => {
                    for x in std::iter::once(obj)
                        .chain(args.iter())
                        .chain(kwargs.iter().map(|(_, v2)| v2))
                    {
                        for l in &pts[*x].locs {
                            raw.insert(l.clone());
                        }
                    }
                }
                InstKind::AiFused { inputs, .. } => {
                    for x in inputs {
                        for l in &pts[*x].locs {
                            raw.insert(l.clone());
                        }
                    }
                }
                InstKind::Un { a, .. } => {
                    for l in &pts[*a].locs {
                        raw.insert(l.clone());
                    }
                }
                InstKind::SetItemUnchecked { .. } | InstKind::GetItemUnchecked { .. } => {}
            }
        }
        if let Term::Return(Some(rv)) = &blk.term {
            if is_list_val(f, *rv) {
                for l in &pts[*rv].locs {
                    raw.insert(l.clone());
                }
            }
        }
    }
    // Propagate escape through containers and shared-element relations.
    let mut escaped: HashSet<Loc> = HashSet::new();
    let mut work: Vec<Loc> = raw.into_iter().collect();
    while let Some(loc) = work.pop() {
        if !escaped.insert(loc.clone()) {
            continue;
        }
        match &loc {
            Loc::Site(_) => {
                if let Some(xs) = stores.get(&loc) {
                    for x in xs {
                        work.push(x.clone());
                    }
                }
                if let Some(xs) = shares.get(&loc) {
                    for x in xs {
                        work.push(x.clone());
                    }
                }
                if let Some(el) = elem_loc(&loc) {
                    work.push(el);
                }
            }
            Loc::Elem(inner) => {
                if let Some(xs) = stores.get(inner.as_ref()) {
                    for x in xs {
                        work.push(x.clone());
                    }
                }
                if let Some(xs) = shares.get(inner.as_ref()) {
                    for x in xs {
                        work.push(x.clone());
                    }
                }
                if let Some(el2) = elem_loc(&loc) {
                    work.push(el2);
                }
            }
        }
    }
    (escaped, stores, shares)
}

impl<'a> Bce<'a> {
    fn new(f: &'a Func, fi: usize, ranges: &'a ModuleRanges) -> Bce<'a> {
        let mut site_info = HashMap::new();
        for blk in &f.blocks {
            for v in &blk.insts {
                if !is_list_val(f, *v) {
                    continue;
                }
                match f.insts.get(v) {
                    Some(InstKind::MakeList { elems }) => {
                        site_info.insert(*v, SiteInfo::MakeList(elems.clone()));
                    }
                    Some(InstKind::Bin {
                        op: BinOp::Mul,
                        a,
                        b,
                    }) => {
                        let al = is_list_val(f, *a);
                        let bl = is_list_val(f, *b);
                        if al && !bl {
                            site_info.insert(*v, SiteInfo::Repeat { src: *a, count: *b });
                        } else if bl && !al {
                            site_info.insert(*v, SiteInfo::Repeat { src: *b, count: *a });
                        }
                    }
                    Some(InstKind::Builtin {
                        kind: Builtin::ListRepeat,
                        args,
                    }) => {
                        if args.len() >= 2 && is_list_val(f, args[0]) {
                            site_info.insert(
                                *v,
                                SiteInfo::Repeat {
                                    src: args[0],
                                    count: args[1],
                                },
                            );
                        }
                    }
                    Some(InstKind::MethodCall { obj, method, args })
                        if method == "copy" && args.is_empty() =>
                    {
                        site_info.insert(*v, SiteInfo::Copy { obj: *obj });
                    }
                    _ => {}
                }
            }
        }
        let pts = compute_pts(f, &site_info);
        let (escaped, stores, shares) = compute_escape(f, &pts, &site_info);
        let loops = build_loops(f);
        let mut header_loop = HashMap::new();
        for (li, l) in loops.iter().enumerate() {
            header_loop.insert(l.header, li);
        }
        let nblocks = f.blocks.len();
        Bce {
            f,
            fi,
            ranges,
            pts,
            site_info,
            escaped,
            stores,
            shares,
            loops,
            header_loop,
            block_entry: vec![None; nblocks],
        }
    }

    fn len_of_loc(&self, st: &State, l: &Loc) -> Option<Sym> {
        if self.escaped.contains(l) {
            return None;
        }
        match l {
            Loc::Site(_) => st.len.get(l).cloned(),
            Loc::Elem(inner) => {
                if self.escaped.contains(inner.as_ref()) {
                    return None;
                }
                match st.elem.get(inner.as_ref()) {
                    Some(ElemF::Rng(r)) => Some(Sym::Const(*r)),
                    _ => None,
                }
            }
        }
    }

    fn len_of_value(&self, st: &State, v: ValueId) -> Option<Sym> {
        if !is_list_val(self.f, v) {
            return None;
        }
        let p = &self.pts[v];
        if p.unknown || p.locs.is_empty() {
            return None;
        }
        let mut acc: Option<Sym> = None;
        for l in &p.locs {
            let s = self.len_of_loc(st, l)?;
            acc = Some(match acc {
                None => s,
                Some(a) => join_sym(&a, &s)?,
            });
        }
        acc
    }

    fn value_all_empty_elem(&self, st: &State, v: ValueId) -> bool {
        let p = &self.pts[v];
        if p.unknown || p.locs.is_empty() {
            return false;
        }
        for l in &p.locs {
            if self.escaped.contains(l) {
                return false;
            }
            match st.elem.get(l) {
                Some(ElemF::Empty) => {}
                _ => return false,
            }
        }
        true
    }

    fn update_elem_len(&self, st: &mut State, c: &Loc, val: ValueId) {
        if self.escaped.contains(c) {
            return;
        }
        if let Loc::Elem(inner) = c {
            if self.escaped.contains(inner.as_ref()) {
                return;
            }
        }
        let r_opt: Option<Rng> = match self.len_of_value(st, val) {
            Some(Sym::Const(r)) => Some(r),
            _ => None,
        };
        if let Some(cur) = st.elem.get(c).cloned() {
            match r_opt {
                None => {
                    st.elem.remove(c);
                }
                Some(r) => {
                    let nv = match cur {
                        ElemF::Empty => ElemF::Rng(r),
                        ElemF::Rng(a) => ElemF::Rng(r_hull(a, r)),
                    };
                    st.elem.insert(c.clone(), nv);
                }
            }
        }
        for x in &self.pts[val].locs {
            st.member.entry(x.clone()).or_default().insert(c.clone());
        }
    }

    fn mutate_len(&self, st: &mut State, l: &Loc, op: LenOp) {
        match l {
            Loc::Site(_) => {
                if self.escaped.contains(l) {
                    return;
                }
                if let Some(cs) = st.member.get(l).cloned() {
                    for c in cs {
                        if !self.escaped.contains(&c) {
                            st.elem.remove(&c);
                        }
                    }
                }
                match op {
                    LenOp::Add(d) => {
                        if let Some(s) = st.len.get(l).cloned() {
                            let ns = match s {
                                Sym::Const(r) => {
                                    Rng::new(r.lo + d as i128, r.hi + d as i128).map(Sym::Const)
                                }
                                Sym::Affine(base, rd) => {
                                    Rng::new(rd.lo + d as i128, rd.hi + d as i128)
                                        .map(|x| Sym::Affine(base, x))
                                }
                            };
                            match ns {
                                Some(v) => {
                                    st.len.insert(l.clone(), v);
                                }
                                None => {
                                    st.len.remove(l);
                                }
                            }
                        }
                    }
                    LenOp::Clear => {
                        st.len.insert(l.clone(), Sym::Const(Rng { lo: 0, hi: 0 }));
                        st.elem.insert(l.clone(), ElemF::Empty);
                    }
                    LenOp::Top => {
                        st.len.remove(l);
                        st.elem.remove(l);
                    }
                }
            }
            Loc::Elem(_) => {
                if self.escaped.contains(l) {
                    return;
                }
                st.elem.clear();
            }
        }
    }

    fn do_append(&self, st: &mut State, c: &Loc, val: ValueId) {
        if self.escaped.contains(c) {
            return;
        }
        if let Loc::Elem(inner) = c {
            if self.escaped.contains(inner.as_ref()) {
                return;
            }
        }
        self.mutate_len(st, c, LenOp::Add(1));
        if is_list_val(self.f, val) {
            self.update_elem_len(st, c, val);
        }
    }

    fn step_repeat(&self, st: &mut State, dst: ValueId, src: ValueId, count: ValueId) {
        let l = Loc::Site(dst);
        if self.escaped.contains(&l) {
            return;
        }
        st.member.remove(&l);
        let n = const_int(self.f, count);
        let src_len = self.len_of_value(st, src);
        let new_len: Option<Sym> = match (src_len, n) {
            (Some(Sym::Const(r)), Some(n)) => {
                if n <= 0 {
                    Some(Sym::Const(Rng { lo: 0, hi: 0 }))
                } else {
                    r_scale(r, n as i128).map(Sym::Const)
                }
            }
            _ => None,
        };
        match new_len {
            Some(s) => {
                st.len.insert(l.clone(), s);
            }
            None => {
                st.len.remove(&l);
            }
        }
        if self.value_all_empty_elem(st, src) {
            st.elem.insert(l.clone(), ElemF::Empty);
        } else {
            st.elem.remove(&l);
        }
    }

    fn step_copy(&self, st: &mut State, dst: ValueId, obj: ValueId) {
        let l = Loc::Site(dst);
        if self.escaped.contains(&l) {
            return;
        }
        st.member.remove(&l);
        match self.len_of_value(st, obj) {
            Some(s) => {
                st.len.insert(l.clone(), s);
            }
            None => {
                st.len.remove(&l);
            }
        }
        if self.value_all_empty_elem(st, obj) {
            st.elem.insert(l.clone(), ElemF::Empty);
        } else {
            st.elem.remove(&l);
        }
    }

    fn step(&self, st: &mut State, v: ValueId) {
        let inst = match self.f.insts.get(&v) {
            Some(i) => i.clone(),
            None => return,
        };
        match inst {
            InstKind::MakeList { elems } => {
                if let Some(SiteInfo::MakeList(_)) = self.site_info.get(&v) {
                    let l = Loc::Site(v);
                    if self.escaped.contains(&l) {
                        return;
                    }
                    st.member.remove(&l);
                    st.len.insert(l.clone(), Sym::Const(Rng { lo: 0, hi: 0 }));
                    st.elem.insert(l.clone(), ElemF::Empty);
                    for e in elems {
                        self.do_append(st, &l, e);
                    }
                }
            }
            InstKind::Bin { op: BinOp::Mul, .. }
            | InstKind::Builtin {
                kind: Builtin::ListRepeat,
                ..
            } => {
                if let Some(SiteInfo::Repeat { src, count }) = self.site_info.get(&v).cloned() {
                    self.step_repeat(st, v, src, count);
                }
            }
            InstKind::MethodCall { obj, method, args } => {
                if method == "copy" {
                    if let Some(SiteInfo::Copy { obj: o }) = self.site_info.get(&v).cloned() {
                        self.step_copy(st, v, o);
                    }
                    return;
                }
                if is_list_val(self.f, obj) {
                    let locs: Vec<Loc> = self.pts[obj].locs.iter().cloned().collect();
                    match method.as_str() {
                        "append" => {
                            if let Some(a0) = args.first() {
                                for c in &locs {
                                    self.do_append(st, c, *a0);
                                }
                            }
                        }
                        "clear" => {
                            for c in &locs {
                                self.mutate_len(st, c, LenOp::Clear);
                            }
                        }
                        "sort" | "reverse" => {}
                        _ => {
                            for c in &locs {
                                self.mutate_len(st, c, LenOp::Top);
                            }
                        }
                    }
                }
            }
            InstKind::Builtin {
                kind: Builtin::ListAppend,
                args,
            } => {
                if args.len() >= 2 {
                    let locs: Vec<Loc> = self.pts[args[0]].locs.iter().cloned().collect();
                    for c in &locs {
                        self.do_append(st, c, args[1]);
                    }
                }
            }
            InstKind::SetItem { obj, val, .. } => {
                let locs: Vec<Loc> = self.pts[obj].locs.iter().cloned().collect();
                if is_list_val(self.f, val) {
                    for c in &locs {
                        self.update_elem_len(st, c, val);
                    }
                } else {
                    // Storing a non-list element may overwrite a tracked list
                    // element, so drop any element-length summary for the
                    // container.  The container's own length is unchanged.
                    for c in &locs {
                        if !self.escaped.contains(c) {
                            st.elem.remove(c);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn top_state(&self, entry: &State) -> State {
        State {
            len: HashMap::new(),
            elem: HashMap::new(),
            member: entry.member.clone(),
        }
    }

    fn apply_loop_summary(
        &self,
        info: &LoopInfo,
        entry: &State,
        _body_entry: &State,
        end: &State,
    ) -> State {
        let mut out = State::default();
        let early = info.early_exit;
        let trips = info.trips;
        for (l, actual) in &entry.len {
            let endv = match end.len.get(l) {
                Some(s) => s,
                None => continue,
            };
            match endv {
                Sym::Affine(base, d) if base == l => {
                    if d.lo == 0 && d.hi == 0 {
                        out.len.insert(l.clone(), actual.clone());
                    } else if !early {
                        if let Some(n) = trips {
                            if n >= 0 {
                                if let Some(total) = r_scale(*d, n as i128) {
                                    let added = match actual {
                                        Sym::Const(r) => Rng::new(r.lo + total.lo, r.hi + total.hi)
                                            .map(Sym::Const),
                                        Sym::Affine(b, rd) => {
                                            Rng::new(rd.lo + total.lo, rd.hi + total.hi)
                                                .map(|x| Sym::Affine(b.clone(), x))
                                        }
                                    };
                                    if let Some(v) = added {
                                        out.len.insert(l.clone(), v);
                                    }
                                }
                            }
                        }
                    }
                }
                Sym::Const(r) => {
                    if !early {
                        if let Some(n) = trips {
                            if n >= 1 {
                                out.len.insert(l.clone(), Sym::Const(*r));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for (l, endv) in &end.len {
            if entry.len.contains_key(l) || early {
                continue;
            }
            if let Some(n) = trips {
                if n >= 1 {
                    if let Sym::Const(r) = endv {
                        out.len.insert(l.clone(), Sym::Const(*r));
                    }
                }
            }
        }
        for (l, a) in &entry.elem {
            if let Some(b) = end.elem.get(l) {
                out.elem.insert(l.clone(), join_elem(a, b));
            }
        }
        for (l, b) in &end.elem {
            if entry.len.contains_key(l) || entry.elem.contains_key(l) || early {
                continue;
            }
            if let Some(n) = trips {
                if n >= 1 {
                    out.elem.insert(l.clone(), b.clone());
                }
            }
        }
        for (k, set) in entry.member.iter().chain(end.member.iter()) {
            out.member
                .entry(k.clone())
                .or_default()
                .extend(set.iter().cloned());
        }
        out
    }

    fn run_loop(&self, li: usize, entry: &State) -> State {
        let info = &self.loops[li];
        if info.trips == Some(0) {
            return entry.clone();
        }
        let mut body_entry = entry.clone();
        for l in entry.len.keys() {
            body_entry
                .len
                .insert(l.clone(), Sym::Affine(l.clone(), Rng { lo: 0, hi: 0 }));
        }
        let mut states: HashMap<BlockId, State> = HashMap::new();
        let mut queue: VecDeque<BlockId> = VecDeque::new();
        states.insert(info.header, body_entry.clone());
        queue.push_back(info.header);
        let mut body_end: Option<State> = None;
        let mut guard = 0usize;
        while let Some(b) = queue.pop_front() {
            guard += 1;
            if guard > 50_000 {
                return self.top_state(entry);
            }
            let mut st = match states.get(&b) {
                Some(s) => s.clone(),
                None => continue,
            };
            for v in &self.f.blocks[b].insts {
                self.step(&mut st, *v);
            }
            let succs: Vec<BlockId> = match &self.f.blocks[b].term {
                Term::Goto(t) => vec![*t],
                Term::Branch { then_b, else_b, .. } => vec![*then_b, *else_b],
                _ => Vec::new(),
            };
            for succ in succs {
                if succ == info.header {
                    body_end = Some(match body_end.take() {
                        None => st.clone(),
                        Some(old) => join_state(&old, &st),
                    });
                    continue;
                }
                if !info.blocks.contains(&succ) {
                    continue;
                }
                if let Some(&ci) = self.header_loop.get(&succ) {
                    if ci != li {
                        let cexit = self.run_loop(ci, &st);
                        let target = self.loops[ci].exit;
                        if target == info.header {
                            body_end = Some(match body_end.take() {
                                None => cexit,
                                Some(old) => join_state(&old, &cexit),
                            });
                        } else if info.blocks.contains(&target) {
                            let merged = match states.get(&target) {
                                Some(old) => join_state(old, &cexit),
                                None => cexit,
                            };
                            if states.get(&target) != Some(&merged) {
                                states.insert(target, merged);
                                queue.push_back(target);
                            }
                        }
                        continue;
                    }
                }
                let merged = match states.get(&succ) {
                    Some(old) => join_state(old, &st),
                    None => st.clone(),
                };
                if states.get(&succ) != Some(&merged) {
                    states.insert(succ, merged);
                    queue.push_back(succ);
                }
            }
        }
        let end = match body_end {
            Some(e) => e,
            None => return self.top_state(entry),
        };
        self.apply_loop_summary(info, entry, &body_entry, &end)
    }

    fn merge_local(
        &self,
        map: &mut HashMap<BlockId, State>,
        queue: &mut VecDeque<BlockId>,
        b: BlockId,
        st: State,
    ) {
        let merged = match map.get(&b) {
            Some(old) => join_state(old, &st),
            None => st,
        };
        if map.get(&b) != Some(&merged) {
            map.insert(b, merged);
            queue.push_back(b);
        }
    }

    fn solve_loop_facts(&mut self, li: usize, raw_entry: &State) -> State {
        let (header, trips) = {
            let info = &self.loops[li];
            (info.header, info.trips)
        };
        let exit_state = self.run_loop(li, raw_entry);
        let header_facts = join_state(raw_entry, &exit_state);
        self.block_entry[header] = Some(header_facts.clone());
        if trips == Some(0) {
            return exit_state;
        }
        let info_blocks = self.loops[li].blocks.clone();
        let mut local: HashMap<BlockId, State> = HashMap::new();
        local.insert(header, header_facts);
        let mut queue: VecDeque<BlockId> = VecDeque::new();
        queue.push_back(header);
        let mut guard = 0usize;
        while let Some(b) = queue.pop_front() {
            guard += 1;
            if guard > 50_000 {
                break;
            }
            let mut st = match local.get(&b) {
                Some(s) => s.clone(),
                None => continue,
            };
            for v in &self.f.blocks[b].insts {
                self.step(&mut st, *v);
            }
            let succs: Vec<BlockId> = match &self.f.blocks[b].term {
                Term::Goto(t) => vec![*t],
                Term::Branch { then_b, else_b, .. } => vec![*then_b, *else_b],
                _ => Vec::new(),
            };
            for succ in succs {
                if succ == header || !info_blocks.contains(&succ) {
                    continue;
                }
                if let Some(&ci) = self.header_loop.get(&succ) {
                    if ci != li {
                        let child_exit = self.loops[ci].exit;
                        let cexit = self.solve_loop_facts(ci, &st);
                        if child_exit != header && info_blocks.contains(&child_exit) {
                            self.merge_local(&mut local, &mut queue, child_exit, cexit);
                        }
                        continue;
                    }
                }
                self.merge_local(&mut local, &mut queue, succ, st.clone());
            }
        }
        if std::env::var("NYXO_DEBUG_BCE").is_ok() {
            eprintln!(
                "  slf li={} local keys={:?} exit={}",
                li,
                local.keys().collect::<Vec<_>>(),
                info_blocks.len()
            );
        }
        for (b, st) in local {
            self.block_entry[b] = Some(st);
        }
        exit_state
    }

    fn merge_global(&mut self, b: BlockId, st: State, queue: &mut VecDeque<BlockId>) {
        let merged = match &self.block_entry[b] {
            Some(old) => join_state(old, &st),
            None => st,
        };
        if self.block_entry[b].as_ref() != Some(&merged) {
            self.block_entry[b] = Some(merged);
            queue.push_back(b);
        }
    }

    fn solve_function(&mut self) {
        let mut queue: VecDeque<BlockId> = VecDeque::new();
        self.block_entry[self.f.entry] = Some(State::default());
        queue.push_back(self.f.entry);
        let mut guard = 0usize;
        while let Some(b) = queue.pop_front() {
            guard += 1;
            if guard > 100_000 {
                break;
            }
            let st = match self.block_entry[b].clone() {
                Some(s) => s,
                None => continue,
            };
            if std::env::var("NYXO_DEBUG_BCE").is_ok() {
                eprintln!("  global pop bb{} guard={}", b, guard);
            }
            if let Some(&li) = self.header_loop.get(&b) {
                if self.loops[li].parent.is_none() {
                    let exit_state = self.solve_loop_facts(li, &st);
                    let target = self.loops[li].exit;
                    self.merge_global(target, exit_state, &mut queue);
                }
                continue;
            }
            let mut out = st;
            for v in &self.f.blocks[b].insts {
                self.step(&mut out, *v);
            }
            let succs: Vec<BlockId> = match &self.f.blocks[b].term {
                Term::Goto(t) => vec![*t],
                Term::Branch { then_b, else_b, .. } => vec![*then_b, *else_b],
                _ => Vec::new(),
            };
            for succ in succs {
                self.merge_global(succ, out.clone(), &mut queue);
            }
        }
    }

    fn key_range(&self, bi: usize, key: ValueId) -> Option<Rng> {
        if let Some(m) = self.ranges.block_vals.get(self.fi).and_then(|v| v.get(bi)) {
            if let Some(r) = m.get(&key) {
                return Some(*r);
            }
        }
        self.ranges
            .per_func
            .get(self.fi)
            .and_then(|v| v.get(key))
            .copied()
            .flatten()
    }

    fn check_unchecked(&self, bi: usize, st: &State, obj: ValueId, key: ValueId) -> bool {
        if !matches!(self.f.values[obj].rep, Rep::List(_)) {
            return false;
        }
        if !matches!(self.f.values[key].rep, Rep::I64 | Rep::I32) {
            return false;
        }
        let kr = match self.key_range(bi, key) {
            Some(r) => r,
            None => return false,
        };
        if kr.lo < 0 || kr.hi > i64::MAX as i128 {
            return false;
        }
        let p = &self.pts[obj];
        if p.unknown || p.locs.is_empty() {
            return false;
        }
        let mut hull: Option<Rng> = None;
        for l in &p.locs {
            let r = match self.len_of_loc(st, l) {
                Some(Sym::Const(r)) => r,
                _ => return false,
            };
            hull = Some(match hull {
                None => r,
                Some(h) => r_hull(h, r),
            });
        }
        let h = match hull {
            Some(h) => h,
            None => return false,
        };
        h.lo >= kr.hi + 1
    }

    fn run(mut self) -> Vec<(ValueId, InstKind)> {
        self.solve_function();
        if std::env::var("NYXO_DEBUG_BCE").is_ok() {
            for (i, l) in self.loops.iter().enumerate() {
                eprintln!(
                    "loop{} header={} exit={} cond={} trips={:?} parent={:?} early={} blocks={:?}",
                    i, l.header, l.exit, l.cond, l.trips, l.parent, l.early_exit, l.blocks
                );
            }
            for (b, e) in self.block_entry.iter().enumerate() {
                eprintln!(
                    "entry bb{} = {:?}",
                    b,
                    e.as_ref().map(|s| (&s.len, &s.elem))
                );
            }
        }
        let mut rewrites = Vec::new();
        for (bi, blk) in self.f.blocks.iter().enumerate() {
            let mut st = match &self.block_entry[bi] {
                Some(s) => s.clone(),
                None => continue,
            };
            for v in &blk.insts {
                if std::env::var("NYXO_DEBUG_BCE").is_ok() {
                    if let Some(InstKind::GetItem { obj, key })
                    | Some(InstKind::SetItem { obj, key, .. }) = self.f.insts.get(v)
                    {
                        eprintln!(
                            "  bb{} v{} obj=v{} pts={:?} key=v{} kr={:?} checked={}",
                            bi,
                            v,
                            obj,
                            self.pts[*obj],
                            key,
                            self.key_range(bi, *key),
                            self.check_unchecked(bi, &st, *obj, *key)
                        );
                        if self.block_entry[bi].is_none() {
                            eprintln!("    (block entry is None)");
                        }
                    }
                }
                match self.f.insts.get(v) {
                    Some(InstKind::GetItem { obj, key }) => {
                        if self.check_unchecked(bi, &st, *obj, *key) {
                            rewrites.push((
                                *v,
                                InstKind::GetItemUnchecked {
                                    obj: *obj,
                                    key: *key,
                                },
                            ));
                        }
                    }
                    Some(InstKind::SetItem { obj, key, val }) => {
                        if self.check_unchecked(bi, &st, *obj, *key) {
                            rewrites.push((
                                *v,
                                InstKind::SetItemUnchecked {
                                    obj: *obj,
                                    key: *key,
                                    val: *val,
                                },
                            ));
                        }
                    }
                    _ => {}
                }
                self.step(&mut st, *v);
            }
        }
        rewrites
    }
}

/// Eliminate statically provable list bounds checks in every function.
pub fn eliminate_bounds_checks(module: &mut IrModule, ranges: &ModuleRanges) {
    for fi in 0..module.funcs.len() {
        let rewrites = {
            let f = &module.funcs[fi];
            let bce = Bce::new(f, fi, ranges);
            bce.run()
        };
        if !rewrites.is_empty() {
            if std::env::var("NYXO_DEBUG_BCE").is_ok() {
                eprintln!(
                    "bce: {} rewrites in {}",
                    rewrites.len(),
                    module.funcs[fi].name
                );
            }
            let f = &mut module.funcs[fi];
            for (v, k) in rewrites {
                f.insts.insert(v, k);
            }
        }
    }
}
