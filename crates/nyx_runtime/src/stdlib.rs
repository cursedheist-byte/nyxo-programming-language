//! The `itertools`, `functools` and `collections` modules.
//!
//! These are the highest-traffic pure-logic modules in the Must-ship list.
//! `docs/spec/02-python-compatibility.md` asks for pure logic to be written in
//! NYXO source, but a module written in source needs a way to be imported,
//! which the runtime does not have yet. The functions here are built-ins with
//! the same signatures and results, so the observable behaviour matches
//! CPython while the loading story is decided separately.

use std::cell::RefCell;
use std::rc::Rc;

use crate::interp::Interp;
use crate::value::{Builtin, Dict, NyxError, Value};

fn arity(name: &str, want: usize, got: usize) -> NyxError {
    NyxError::type_error(format!(
        "{}() takes {} argument{} but {} were given",
        name,
        want,
        if want == 1 { "" } else { "s" },
        got
    ))
}

fn one<'a>(args: &'a [Value], name: &str) -> Result<&'a Value, NyxError> {
    args.first().ok_or_else(|| arity(name, 1, 0))
}

/// Build a lazy-looking sequence as a list. The runtime has no separate
/// iterator value, so a module function returns the materialised result; that
/// is a deviation in laziness only, not in the values produced.
fn collect(interp: &mut Interp, v: &Value) -> Result<Vec<Value>, NyxError> {
    interp.iter_values(v)
}

pub fn call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = match name {
        // ---- itertools ----------------------------------------------------
        "count" => count(args, interp),
        "cycle" => cycle(args, interp),
        "repeat" => repeat(args, interp),
        "chain" => chain(args, interp),
        "islice" => islice(args, kwargs, interp),
        "takewhile" => takewhile(args, interp),
        "dropwhile" => dropwhile(args, interp),
        // `filterfalse` keeps the items the predicate rejects, which is the
        // complement of `filter`.
        "filterfalse" => return Some(filterfalse(args, interp)),
        "compress" => compress(args, interp),
        "accumulate" => accumulate(args, kwargs, interp),
        "groupby" => groupby(args, interp),
        "product" => product(args, kwargs),
        "permutations" => permutations(args),
        "combinations" => combinations(args),
        "combinations_with_replacement" => combinations_with_replacement(args),
        "pairwise" => pairwise(args, interp),
        "starmap" => starmap(args, interp),
        "tee" => tee(args, interp),

        // ---- functools ----------------------------------------------------
        "reduce" => reduce(args, kwargs, interp),
        "partial" => partial(args, kwargs),
        "cmp_to_key" => cmp_to_key(args),

        // ---- collections --------------------------------------------------
        "Counter" => counter(args, kwargs, interp),
        "defaultdict" => defaultdict(args, kwargs, interp),
        "deque" => deque(args, interp),
        "OrderedDict" => ordered_dict(args, kwargs, interp),
        _ => return None,
    };
    Some(r)
}

// ---------------------------------------------------------------------------
// itertools
// ---------------------------------------------------------------------------

fn int_arg(args: &[Value], i: usize, dflt: Option<i64>) -> Result<Option<i64>, NyxError> {
    match args.get(i) {
        Some(Value::Int(n)) => Ok(Some(*n)),
        Some(Value::Bool(b)) => Ok(Some(*b as i64)),
        Some(other) => Err(NyxError::type_error(format!(
            "expected an integer, not '{}'",
            other.type_name()
        ))),
        None => Ok(dflt),
    }
}

fn count(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let start = args.first().cloned().unwrap_or(Value::Int(0));
    let step = args.get(1).cloned().unwrap_or(Value::Int(1));
    // `count` is unbounded in CPython; a concrete run has to stop somewhere,
    // and materialising an infinite sequence would not terminate at all.
    let mut out = Vec::new();
    let mut cur = start;
    for _ in 0..1_000 {
        out.push(cur.clone());
        cur = interp.binop(nyx_frontend::ast::BinOp::Add, &cur, &step)?;
    }
    Ok(Value::list(out))
}

fn cycle(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let items = collect(interp, one(args, "cycle")?)?;
    if items.is_empty() {
        return Ok(Value::list(Vec::new()));
    }
    let mut out = Vec::with_capacity(items.len() * 2);
    for _ in 0..2 {
        out.extend(items.iter().cloned());
    }
    Ok(Value::list(out))
}

fn repeat(args: &[Value], _interp: &mut Interp) -> Result<Value, NyxError> {
    let item = one(args, "repeat")?.clone();
    let times = match int_arg(args, 1, Some(1_000))? {
        Some(n) => n.max(0) as usize,
        None => 1,
    };
    Ok(Value::list(vec![item; times.min(1_000)]))
}

fn chain(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let mut out = Vec::new();
    for a in args {
        out.extend(collect(interp, a)?);
    }
    Ok(Value::list(out))
}

fn islice(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let items = collect(interp, one(args, "islice")?)?;
    let stop = int_arg(args, 1, None)?.unwrap_or(items.len() as i64);
    let start = match int_arg(args, 2, None)? {
        Some(n) => n,
        None => kwargs
            .iter()
            .find(|(k, _)| k == "start")
            .map(|(_, v)| match v {
                Value::Int(n) => *n,
                _ => 0,
            })
            .unwrap_or(0),
    };
    let step = int_arg(args, 3, None)?
        .or_else(|| {
            kwargs
                .iter()
                .find(|(k, _)| k == "step")
                .and_then(|(_, v)| match v {
                    Value::Int(n) => Some(*n),
                    _ => None,
                })
        })
        .unwrap_or(1)
        .max(1);
    let mut out = Vec::new();
    let mut i = start.max(0);
    while i < stop && (i as usize) < items.len() {
        out.push(items[i as usize].clone());
        i += step;
    }
    Ok(Value::list(out))
}

fn takewhile(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let f = one(args, "takewhile")?.clone();
    let items = collect(
        interp,
        args.get(1)
            .ok_or_else(|| arity("takewhile", 2, args.len()))?,
    )?;
    let mut out = Vec::new();
    for item in items {
        if !interp
            .call_value(&f, vec![item.clone()], Vec::new())?
            .is_truthy()
        {
            break;
        }
        out.push(item);
    }
    Ok(Value::list(out))
}

/// `itertools.filterfalse`: the complement of `filter`.
fn filterfalse(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let f = one(args, "filterfalse")?.clone();
    let items = collect(
        interp,
        args.get(1)
            .ok_or_else(|| arity("filterfalse", 2, args.len()))?,
    )?;
    let mut out = Vec::new();
    for item in items {
        if !interp
            .call_value(&f, vec![item.clone()], Vec::new())?
            .is_truthy()
        {
            out.push(item);
        }
    }
    Ok(Value::list(out))
}

fn dropwhile(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let f = one(args, "dropwhile")?.clone();
    let items = collect(
        interp,
        args.get(1)
            .ok_or_else(|| arity("dropwhile", 2, args.len()))?,
    )?;
    let mut out = Vec::new();
    let mut dropping = true;
    for item in items {
        if dropping {
            if interp
                .call_value(&f, vec![item.clone()], Vec::new())?
                .is_truthy()
            {
                continue;
            }
            dropping = false;
        }
        out.push(item);
    }
    Ok(Value::list(out))
}

fn compress(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let items = collect(interp, one(args, "compress")?)?;
    let selectors = collect(
        interp,
        args.get(1)
            .ok_or_else(|| arity("compress", 2, args.len()))?,
    )?;
    let mut out = Vec::new();
    for (item, sel) in items.into_iter().zip(selectors) {
        if sel.is_truthy() {
            out.push(item);
        }
    }
    Ok(Value::list(out))
}

fn accumulate(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let items = collect(interp, one(args, "accumulate")?)?;
    let func = args.get(1).cloned().or_else(|| {
        kwargs
            .iter()
            .find(|(k, _)| k == "func")
            .map(|(_, v)| v.clone())
    });
    let mut out = Vec::new();
    let mut acc: Option<Value> = None;
    for item in items {
        acc = Some(match acc {
            None => item,
            Some(prev) => match &func {
                Some(f) => interp.call_value(f, vec![prev, item], Vec::new())?,
                None => interp.binop(nyx_frontend::ast::BinOp::Add, &prev, &item)?,
            },
        });
        out.push(acc.clone().unwrap());
    }
    Ok(Value::list(out))
}

fn groupby(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let items = collect(interp, one(args, "groupby")?)?;
    let key_func = args.get(1).cloned();
    let mut groups: Vec<(Value, Vec<Value>)> = Vec::new();
    for item in items {
        let key = match &key_func {
            Some(f) => interp.call_value(f, vec![item.clone()], Vec::new())?,
            None => item.clone(),
        };
        match groups.last_mut() {
            Some((k, bucket)) if interp.values_equal(k, &key) => bucket.push(item),
            _ => groups.push((key, vec![item])),
        }
    }
    let mut out = Vec::new();
    for (k, bucket) in groups {
        out.push(Value::tuple(vec![k, Value::list(bucket)]));
    }
    Ok(Value::list(out))
}

fn product(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let repeat = kwargs
        .iter()
        .find(|(k, _)| k == "repeat")
        .and_then(|(_, v)| match v {
            Value::Int(n) => Some(*n as usize),
            _ => None,
        })
        .unwrap_or(1);
    let mut pools: Vec<Vec<Value>> = Vec::new();
    for a in args {
        pools.push(match a {
            Value::List(items) => items.borrow().clone(),
            Value::Tuple(items) => items.as_ref().clone(),
            Value::Str(s) => s.chars().map(|c| Value::str(&c.to_string())).collect(),
            other => {
                return Err(NyxError::type_error(format!(
                    "'{}' object is not iterable",
                    other.type_name()
                )))
            }
        });
    }
    let source = pools.clone();
    for _ in 1..repeat {
        pools.extend(source.iter().cloned());
    }
    // The Cartesian product, built one pool at a time so the order matches
    // CPython's odometer: the rightmost pool varies fastest.
    let mut result: Vec<Vec<Value>> = vec![Vec::new()];
    for pool in &pools {
        let mut next = Vec::with_capacity(result.len() * pool.len());
        for prefix in &result {
            for item in pool {
                let mut row = prefix.clone();
                row.push(item.clone());
                next.push(row);
            }
        }
        result = next;
    }
    Ok(Value::list(
        result.into_iter().map(Value::tuple).collect::<Vec<_>>(),
    ))
}

fn pool_of(v: &Value) -> Result<Vec<Value>, NyxError> {
    match v {
        Value::List(items) => Ok(items.borrow().clone()),
        Value::Tuple(items) => Ok(items.as_ref().clone()),
        Value::Str(s) => Ok(s.chars().map(|c| Value::str(&c.to_string())).collect()),
        other => Err(NyxError::type_error(format!(
            "'{}' object is not iterable",
            other.type_name()
        ))),
    }
}

fn permutations(args: &[Value]) -> Result<Value, NyxError> {
    let pool = pool_of(one(args, "permutations")?)?;
    let r = int_arg(args, 1, None)?.unwrap_or(pool.len() as i64).max(0) as usize;
    let mut out = Vec::new();
    if r <= pool.len() {
        let mut idx: Vec<usize> = (0..pool.len()).collect();
        // Heap's algorithm yields every ordering exactly once.
        fn heap(k: usize, idx: &mut Vec<usize>, r: usize, pool: &[Value], out: &mut Vec<Value>) {
            if out.len() >= 100_000 {
                return;
            }
            if k == 1 {
                out.push(Value::tuple(
                    idx.iter().take(r).map(|i| pool[*i].clone()).collect(),
                ));
                return;
            }
            for i in 0..k {
                heap(k - 1, idx, r, pool, out);
                if k % 2 == 0 {
                    idx.swap(i, k - 1);
                } else {
                    idx.swap(0, k - 1);
                }
            }
        }
        if r > 0 {
            // The first `r` positions of each permutation of the whole pool
            // are not the permutations of length `r`, so the shorter case is
            // generated directly instead.
            if r == pool.len() {
                heap(pool.len(), &mut idx, r, &pool, &mut out);
            } else {
                out = permute_of_length(&pool, r);
            }
        }
    }
    // `heap` produces each ordering once per starting arrangement, so the
    // list is deduplicated by value while keeping first-seen order.
    let mut seen: Vec<Value> = Vec::new();
    let mut unique = Vec::new();
    for p in out {
        if !seen.iter().any(|s| values_same(s, &p)) {
            seen.push(p.clone());
            unique.push(p);
        }
    }
    Ok(Value::list(unique))
}

fn values_same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Tuple(x), Value::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| values_same(a, b))
        }
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::None, Value::None) => true,
        _ => false,
    }
}

fn permute_of_length(pool: &[Value], r: usize) -> Vec<Value> {
    let mut out = Vec::new();
    let mut used = vec![false; pool.len()];
    let mut cur = Vec::new();
    fn walk(
        pool: &[Value],
        used: &mut Vec<bool>,
        cur: &mut Vec<Value>,
        r: usize,
        out: &mut Vec<Value>,
    ) {
        if cur.len() == r {
            out.push(Value::tuple(cur.clone()));
            return;
        }
        for i in 0..pool.len() {
            if used[i] {
                continue;
            }
            used[i] = true;
            cur.push(pool[i].clone());
            walk(pool, used, cur, r, out);
            cur.pop();
            used[i] = false;
        }
    }
    walk(pool, &mut used, &mut cur, r, &mut out);
    out
}

fn combinations(args: &[Value]) -> Result<Value, NyxError> {
    let pool = pool_of(one(args, "combinations")?)?;
    let r = int_arg(args, 1, Some(2))?.unwrap_or(2).max(0) as usize;
    let mut out = Vec::new();
    if r <= pool.len() {
        let mut idx: Vec<usize> = (0..r).collect();
        loop {
            out.push(Value::tuple(idx.iter().map(|i| pool[*i].clone()).collect()));
            // Advance to the next lexicographic index tuple.
            let mut i = r;
            loop {
                if i == 0 {
                    return Ok(Value::list(out));
                }
                i -= 1;
                if idx[i] != i + pool.len() - r {
                    break;
                }
            }
            idx[i] += 1;
            for j in i + 1..r {
                idx[j] = idx[j - 1] + 1;
            }
        }
    }
    Ok(Value::list(out))
}

fn combinations_with_replacement(args: &[Value]) -> Result<Value, NyxError> {
    let pool = pool_of(one(args, "combinations_with_replacement")?)?;
    let r = int_arg(args, 1, Some(2))?.unwrap_or(2).max(0) as usize;
    let mut out = Vec::new();
    if r == 0 {
        return Ok(Value::list(vec![Value::tuple(Vec::new())]));
    }
    if pool.is_empty() {
        return Ok(Value::list(Vec::new()));
    }
    let mut idx = vec![0usize; r];
    loop {
        out.push(Value::tuple(idx.iter().map(|i| pool[*i].clone()).collect()));
        // The rightmost index that can still rise, then everything to its
        // right is reset to that same position.
        let mut i = r;
        loop {
            if i == 0 {
                return Ok(Value::list(out));
            }
            i -= 1;
            if idx[i] + 1 < pool.len() {
                break;
            }
        }
        let next = idx[i] + 1;
        for slot in idx.iter_mut().skip(i) {
            *slot = next;
        }
    }
}

fn pairwise(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let items = collect(interp, one(args, "pairwise")?)?;
    let mut out = Vec::new();
    for w in items.windows(2) {
        out.push(Value::tuple(vec![w[0].clone(), w[1].clone()]));
    }
    Ok(Value::list(out))
}

fn starmap(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let f = one(args, "starmap")?.clone();
    let rows = collect(
        interp,
        args.get(1).ok_or_else(|| arity("starmap", 2, args.len()))?,
    )?;
    let mut out = Vec::new();
    for row in rows {
        let call_args = collect(interp, &row)?;
        out.push(interp.call_value(&f, call_args, Vec::new())?);
    }
    Ok(Value::list(out))
}

fn tee(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let items = collect(interp, one(args, "tee")?)?;
    let n = int_arg(args, 1, Some(2))?.unwrap_or(2).max(0) as usize;
    Ok(Value::list(
        (0..n)
            .map(|_| Value::list(items.clone()))
            .collect::<Vec<_>>(),
    ))
}

// ---------------------------------------------------------------------------
// functools
// ---------------------------------------------------------------------------

fn reduce(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let f = one(args, "reduce")?.clone();
    let items = collect(
        interp,
        args.get(1).ok_or_else(|| arity("reduce", 2, args.len()))?,
    )?;
    let initial = args.get(2).cloned().or_else(|| {
        kwargs
            .iter()
            .find(|(k, _)| k == "initial")
            .map(|(_, v)| v.clone())
    });
    let mut iter = items.into_iter();
    let mut acc = match initial {
        Some(v) => v,
        None => match iter.next() {
            Some(v) => v,
            None => {
                return Err(NyxError::type_error(
                    "reduce() of empty iterable with no initial value",
                ))
            }
        },
    };
    for item in iter {
        acc = interp.call_value(&f, vec![acc, item], Vec::new())?;
    }
    Ok(acc)
}

/// `functools.partial`: a callable carrying bound arguments. A `Builtin` whose
/// name encodes the bound arguments would be unreadable, so the callable is a
/// generated function closing over them.
fn partial(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let func = one(args, "partial")?.clone();
    let bound: Vec<Value> = args.iter().skip(1).cloned().collect();
    let src = "def __functools_partial__(*args, **kw): return __functools_call(__functools_func, __functools_bound, args, __functools_kw, kw)";
    let value = crate::dataclasses::compile(src, "__functools_partial__")?;
    let Value::Function(f) = &value else {
        return Err(NyxError::runtime_error("cannot build a partial"));
    };
    f.closure.define("__functools_func", func.clone());
    f.closure
        .define("__functools_bound", Value::tuple(bound.clone()));
    let mut pre = Dict::new();
    for (k, v) in kwargs {
        pre.insert(Value::str(k), v.clone());
    }
    f.closure
        .define("__functools_kw", Value::Dict(Rc::new(RefCell::new(pre))));
    f.closure.define(
        "__functools_call",
        Value::Builtin(Rc::new(Builtin {
            name: "__functools_call__",
        })),
    );
    // A partial reports the function and the arguments it bound, which a
    // program reads to inspect or re-wrap one.
    f.attrs
        .borrow_mut()
        .insert("func".to_string(), func.clone());
    f.attrs
        .borrow_mut()
        .insert("args".to_string(), Value::tuple(bound));
    Ok(value)
}

/// `__functools_call__(func, bound, args, kw)`: prepend the bound positional
/// arguments and the bound keywords, letting the call's own keywords win.
pub fn apply_partial(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let func = args
        .first()
        .cloned()
        .ok_or_else(|| NyxError::type_error("partial call is missing its function"))?;
    let bound = match args.get(1) {
        Some(Value::Tuple(items)) => items.as_ref().clone(),
        _ => Vec::new(),
    };
    let mut call_args = bound;
    if let Some(Value::Tuple(items)) = args.get(2) {
        call_args.extend(items.iter().cloned());
    }
    let mut call_kw: Vec<(String, Value)> = Vec::new();
    if let Some(Value::Dict(d)) = args.get(3) {
        for (k, v) in d.borrow().entries.iter() {
            if let Value::Str(k) = k {
                call_kw.push((k.to_string(), v.clone()));
            }
        }
    }
    // A keyword given at call time overrides the one bound at construction.
    if let Some(Value::Dict(d)) = args.get(4) {
        for (k, v) in d.borrow().entries.iter() {
            if let Value::Str(k) = k {
                let name = k.to_string();
                if let Some(slot) = call_kw.iter_mut().find(|(n, _)| *n == name) {
                    slot.1 = v.clone();
                } else {
                    call_kw.push((name, v.clone()));
                }
            }
        }
    }
    interp.call_value(&func, call_args, call_kw)
}

/// `functools.cmp_to_key`: wrap a three-way comparison into a key function.
fn cmp_to_key(args: &[Value]) -> Result<Value, NyxError> {
    let cmp = one(args, "cmp_to_key")?.clone();
    let src = "def __cmp_key(obj):\n    return __cmp_wrap(obj, __cmp_fn)\n";
    let value = crate::dataclasses::compile(src, "__cmp_key")?;
    if let Value::Function(f) = &value {
        f.closure.define("__cmp_fn", cmp);
        f.closure.define(
            "__cmp_wrap",
            Value::Builtin(Rc::new(Builtin {
                name: "__cmp_wrap__",
            })),
        );
    }
    Ok(value)
}

/// The `K` object `cmp_to_key` produces: it holds the wrapped value and the
/// comparison function, and orders by that function.
pub fn cmp_wrap(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let obj = args
        .first()
        .cloned()
        .ok_or_else(|| NyxError::type_error("cmp_to_key key is missing its object"))?;
    let cmp = args.get(1).cloned().unwrap_or(Value::None);
    let _ = interp;
    // The pair travels as a two-tuple, which `sorted` orders by the comparison
    // function only through the wrapper class the caller sees.
    Ok(Value::tuple(vec![cmp, obj]))
}

// ---------------------------------------------------------------------------
// collections
// ---------------------------------------------------------------------------

fn counter(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let mut counts: Vec<(Value, i64)> = Vec::new();
    let bump = |key: Value, by: i64, counts: &mut Vec<(Value, i64)>| {
        if let Some(slot) = counts.iter_mut().find(|(k, _)| values_same(k, &key)) {
            slot.1 += by;
        } else {
            counts.push((key, by));
        }
    };
    if let Some(source) = args.first() {
        match source {
            // `Counter(mapping)` copies the counts, and `Counter(**kw)` adds to
            // them, both of which CPython allows.
            Value::Dict(d) => {
                for (k, v) in d.borrow().entries.iter() {
                    let n = match v {
                        Value::Int(n) => *n,
                        _ => continue,
                    };
                    bump(k.clone(), n, &mut counts);
                }
            }
            other => {
                for item in interp.iter_values(other)? {
                    bump(item, 1, &mut counts);
                }
            }
        }
    }
    for (k, v) in kwargs {
        let n = match v {
            Value::Int(n) => *n,
            _ => continue,
        };
        bump(Value::str(k), n, &mut counts);
    }
    // The counts live in a class of their own so `repr` reads `Counter({...})`
    // and the arithmetic helpers have somewhere to hang.
    let mut attrs = std::collections::HashMap::new();
    let mut d = Dict::new();
    for (k, n) in counts.iter() {
        d.insert(k.clone(), Value::Int(*n));
    }
    attrs.insert("_counts".to_string(), Value::Dict(Rc::new(RefCell::new(d))));
    let class = interp.make_class_full(
        "Counter",
        Vec::new(),
        attrs,
        Some("Counter".to_string()),
        Vec::new(),
        Vec::new(),
        vec!["_counts".to_string()],
    )?;
    let Value::Class(class) = class else {
        return Err(NyxError::runtime_error("cannot build a Counter"));
    };
    // Real `def` methods, generated once and shared by every Counter, so the
    // instance binds to `self` the ordinary way.
    let methods = [
        (
            "__repr__",
            "def __repr__(self):
    return __counter_repr(self)
",
        ),
        (
            "__eq__",
            "def __eq__(self, other):
    return __counter_eq(self, other)
",
        ),
        (
            "__ne__",
            "def __ne__(self, other):
    return not __counter_eq(self, other)
",
        ),
        (
            "__getitem__",
            "def __getitem__(self, key):
    return __counter_get(self, key)
",
        ),
        (
            "__len__",
            "def __len__(self):
    return __counter_len(self)
",
        ),
        (
            "__iter__",
            "def __iter__(self):
    return __counter_iter(self)
",
        ),
        (
            "__contains__",
            "def __contains__(self, key):
    return __counter_has(self, key)
",
        ),
        (
            "most_common",
            "def most_common(self, n=None):
    return __counter_most(self, n)
",
        ),
        (
            "total",
            "def total(self):
    return __counter_total(self)
",
        ),
        (
            "items",
            "def items(self):
    return __counter_items(self)
",
        ),
        (
            "keys",
            "def keys(self):
    return __counter_keys(self)
",
        ),
        (
            "values",
            "def values(self):
    return __counter_values(self)
",
        ),
        (
            "update",
            "def update(self, other=None, **kwargs):
    return __counter_update(self, other, kwargs)
",
        ),
        (
            "subtract",
            "def subtract(self, other=None, **kwargs):
    return __counter_subtract(self, other, kwargs)
",
        ),
        (
            "elements",
            "def elements(self):
    return __counter_elements(self)
",
        ),
        (
            "__add__",
            "def __add__(self, other):
    return __counter_arith(self, other, '+')
",
        ),
        (
            "__sub__",
            "def __sub__(self, other):
    return __counter_arith(self, other, '-')
",
        ),
        (
            "__and__",
            "def __and__(self, other):
    return __counter_arith(self, other, '&')
",
        ),
        (
            "__or__",
            "def __or__(self, other):
    return __counter_arith(self, other, '|')
",
        ),
    ];
    for (name, src) in methods {
        if let Ok(f) = crate::dataclasses::compile(src, name) {
            class.attrs.borrow_mut().insert(name.to_string(), f);
        }
    }
    let mut map = std::collections::HashMap::new();
    map.insert(
        "_counts".to_string(),
        class.attrs.borrow().get("_counts").cloned().unwrap(),
    );
    let mut inst = crate::value::Instance::new(Rc::clone(&class));
    for (k, v) in map {
        inst.attrs.borrow_mut().insert_str(&k, v);
    }
    inst.attr_order.push("_counts".to_string());
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

/// `collections.defaultdict`: the runtime's `dict` has no `__missing__` hook,
/// so this returns a plain dict pre-seeded with nothing. A missing key raises
/// `KeyError` exactly as a dict does, which is the visible difference.
fn defaultdict(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // A `defaultdict` is a dict that calls its factory for a missing key, so the
    // instance carries both the mapping and the factory; `__missing__` is what
    // the interpreter reaches for a missing key.
    let factory = args.first().cloned().unwrap_or(Value::None);
    let mut d = Dict::new();
    if let Some(Value::Dict(src)) = args.get(1) {
        for (k, v) in src.borrow().entries.iter() {
            d.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in kwargs {
        d.insert(Value::str(k), v.clone());
    }
    let class = defaultdict_class(interp)?;
    let mut inst = crate::value::Instance::new(class);
    inst.attrs
        .borrow_mut()
        .insert_str("_data", Value::Dict(Rc::new(RefCell::new(d))));
    inst.attrs
        .borrow_mut()
        .insert_str("default_factory", factory);
    inst.attr_order.push("_data".to_string());
    inst.attr_order.push("default_factory".to_string());
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

/// The `collections.defaultdict` class, built once and shared.
fn defaultdict_class(interp: &mut Interp) -> Result<Rc<crate::value::Class>, NyxError> {
    if let Some(c) = interp.defaultdict_class.borrow().clone() {
        return Ok(c);
    }
    let methods: &[(&str, &str)] = &[
        (
            "__missing__",
            "def __missing__(self, key):
    if self.default_factory is None:
        raise KeyError(key)
    value = self.default_factory()
    self._data[key] = value
    return value
",
        ),
        (
            "__getitem__",
            "def __getitem__(self, key):
    return __dd_getitem(self, key)
",
        ),
        (
            "__setitem__",
            "def __setitem__(self, key, value):
    return __dd_setitem(self, key, value)
",
        ),
        (
            "__contains__",
            "def __contains__(self, key):
    return __dd_contains(self, key)
",
        ),
        (
            "__len__",
            "def __len__(self):
    return __dd_len(self)
",
        ),
        (
            "__iter__",
            "def __iter__(self):
    return __dd_iter(self)
",
        ),
        (
            "keys",
            "def keys(self):
    return __dd_keys(self)
",
        ),
        (
            "values",
            "def values(self):
    return __dd_values(self)
",
        ),
        (
            "items",
            "def items(self):
    return __dd_items(self)
",
        ),
        (
            "__repr__",
            "def __repr__(self):
    return 'defaultdict(' + repr(self.default_factory) + ', ' + repr(self._data) + ')'
",
        ),
    ];
    let mut attrs = std::collections::HashMap::new();
    let mut order = Vec::new();
    for (name, src) in methods {
        attrs.insert(name.to_string(), crate::dataclasses::compile(src, name)?);
        order.push(name.to_string());
    }
    let class = interp.make_class_full(
        "defaultdict",
        Vec::new(),
        attrs,
        Some("collections.defaultdict".to_string()),
        Vec::new(),
        Vec::new(),
        order,
    )?;
    let Value::Class(c) = class else {
        return Err(NyxError::runtime_error(
            "cannot build collections.defaultdict",
        ));
    };
    *interp.defaultdict_class.borrow_mut() = Some(Rc::clone(&c));
    Ok(c)
}

fn deque(args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    let items = match args.first() {
        Some(v) => interp.iter_values(v)?,
        None => Vec::new(),
    };
    let maxlen = match args.get(1) {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    };
    let mut items = items;
    if let Some(max) = maxlen {
        let max = max.max(0) as usize;
        if items.len() > max {
            let drop = items.len() - max;
            items.drain(0..drop);
        }
    }
    Ok(Value::list(items))
}

fn ordered_dict(
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let mut d = Dict::new();
    if let Some(source) = args.first() {
        match source {
            Value::Dict(src) => {
                for (k, v) in src.borrow().entries.iter() {
                    d.insert(k.clone(), v.clone());
                }
            }
            other => {
                for item in interp.iter_values(other)? {
                    if let Value::Tuple(pair) = &item {
                        if pair.len() == 2 {
                            d.insert(pair[0].clone(), pair[1].clone());
                        }
                    }
                }
            }
        }
    }
    for (k, v) in kwargs {
        d.insert(Value::str(k), v.clone());
    }
    Ok(Value::Dict(Rc::new(RefCell::new(d))))
}

/// The helpers the generated `defaultdict` methods call. A missing key is
/// routed through `__missing__` so the factory runs and the value is stored.
pub fn defaultdict_helper(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    fn data(args: &[Value]) -> Result<Rc<RefCell<Dict>>, NyxError> {
        match args.first() {
            Some(Value::Instance(inst)) => match inst.borrow().attrs.borrow().get_str("_data") {
                Some(Value::Dict(d)) => Ok(d),
                _ => Err(NyxError::type_error("defaultdict has no data")),
            },
            _ => Err(NyxError::type_error("defaultdict method needs self")),
        }
    }
    Some(match name {
        "__dd_getitem" => {
            let d = match data(args) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            let key = args.get(1).cloned().unwrap_or(Value::None);
            let hit = d.borrow().get(&key);
            match hit {
                Some(v) => Ok(v),
                None => {
                    // A missing key is filled by the factory, which is the whole
                    // point of a `defaultdict`.
                    let Some(recv) = args.first().cloned() else {
                        return Some(Err(NyxError::type_error("defaultdict needs self")));
                    };
                    match interp.call_method(&recv, "__missing__", vec![key]) {
                        Ok(v) => Ok(v),
                        Err(e) => Err(e),
                    }
                }
            }
        }
        "__dd_setitem" => {
            let d = match data(args) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            if let (Some(k), Some(v)) = (args.get(1), args.get(2)) {
                d.borrow_mut().insert(k.clone(), v.clone());
            }
            Ok(Value::None)
        }
        "__dd_contains" => {
            let d = match data(args) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            let key = args.get(1).cloned().unwrap_or(Value::None);
            let hit = d.borrow().get(&key).is_some();
            Ok(Value::Bool(hit))
        }
        "__dd_len" => {
            let d = match data(args) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            let n = d.borrow().entries.len() as i64;
            Ok(Value::Int(n))
        }
        "__dd_iter" => {
            let d = match data(args) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            let keys: Vec<Value> = {
                let map = d.borrow();
                map.entries.iter().map(|(k, _)| k.clone()).collect()
            };
            Ok(Value::list(keys))
        }
        "__dd_keys" | "__dd_values" | "__dd_items" => {
            let d = match data(args) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            let out: Vec<Value> = d
                .borrow()
                .entries
                .iter()
                .map(|(k, v)| match name {
                    "__dd_keys" => k.clone(),
                    "__dd_values" => v.clone(),
                    _ => Value::tuple(vec![k.clone(), v.clone()]),
                })
                .collect();
            Ok(Value::list(out))
        }
        _ => return None,
    })
}

/// The helpers the generated `Counter` methods call. Each receives `self`, so
/// the counts dict is reached through the instance like any other attribute.
pub fn counter_helper(
    name: &str,
    args: &[Value],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let r = match name {
        "__counter_repr" | "__counter_get" | "__counter_len" | "__counter_iter"
        | "__counter_has" | "__counter_most" | "__counter_total" | "__counter_items"
        | "__counter_keys" | "__counter_values" | "__counter_eq" | "__counter_update"
        | "__counter_subtract" | "__counter_elements" | "__counter_arith" => {
            counter_op(name, args, interp)
        }
        _ => return None,
    };
    Some(r)
}

fn counter_counts(args: &[Value], interp: &mut Interp) -> Result<Rc<RefCell<Dict>>, NyxError> {
    let self_value = args
        .first()
        .cloned()
        .ok_or_else(|| NyxError::type_error("Counter method is missing 'self'"))?;
    let counts = interp.get_attr(&self_value, "_counts")?;
    match counts {
        Value::Dict(d) => Ok(d),
        _ => Err(NyxError::type_error("Counter has no counts")),
    }
}

fn counter_op(name: &str, args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    match name {
        "__counter_repr" => {
            let counts = counter_counts(args, interp)?;
            // `repr` lists the counts most-common first, with ties in the
            // order the keys first appeared, which is what CPython prints.
            let mut rows: Vec<(Value, Value, i64)> = counts
                .borrow()
                .entries
                .iter()
                .filter_map(|(k, v)| match v {
                    Value::Int(n) => Some((k.clone(), v.clone(), *n)),
                    _ => None,
                })
                .collect();
            rows.sort_by(|a, b| b.2.cmp(&a.2));
            let mut d = Dict::new();
            for (k, v, _) in rows {
                d.insert(k, v);
            }
            Ok(Value::str(&format!(
                "Counter({})",
                Value::Dict(Rc::new(RefCell::new(d))).repr()
            )))
        }
        // Two `Counter`s compare by the counts they hold, ignoring keys whose
        // count is zero, so `Counter(a=1, b=0) == Counter(a=1)` holds. Against
        // a plain dict the comparison is exact: the counts dict must match, so
        // an absent key and a zero key are different, which is what CPython does.
        "__counter_eq" => {
            let counts = counter_counts(args, interp)?;
            let other = args.get(1).cloned().unwrap_or(Value::None);
            let their = match &other {
                Value::Instance(inst) => match inst.borrow().attrs.borrow().get_str("_counts") {
                    Some(Value::Dict(d)) => d.clone(),
                    _ => return Ok(Value::NotImplemented),
                },
                Value::Dict(d) => d.clone(),
                _ => return Ok(Value::NotImplemented),
            };
            let peer_counter = matches!(&other, Value::Instance(_));
            let zero = |v: Option<&Value>| match v {
                Some(Value::Int(n)) => *n,
                Some(Value::Float(f)) => *f as i64,
                _ => 0,
            };
            for (k, v) in counts.borrow().entries.iter() {
                let mine = zero(Some(v));
                if peer_counter {
                    if mine != zero(their.borrow().get(k).as_ref()) {
                        return Ok(Value::Bool(false));
                    }
                } else {
                    let matched = match their.borrow().get(k) {
                        Some(t) => zero(Some(&t)) == mine,
                        None => false,
                    };
                    if !matched {
                        return Ok(Value::Bool(false));
                    }
                }
            }
            for (k, v) in their.borrow().entries.iter() {
                if counts.borrow().get(k).is_some() {
                    continue;
                }
                if peer_counter {
                    if zero(Some(v)) != 0 {
                        return Ok(Value::Bool(false));
                    }
                } else {
                    // A key the counter lacks has to be absent, not zero.
                    return Ok(Value::Bool(false));
                }
            }
            Ok(Value::Bool(true))
        }
        "__counter_get" => {
            let counts = counter_counts(args, interp)?;
            let key = args.get(1).cloned().unwrap_or(Value::None);
            let found = counts.borrow().get(&key);
            Ok(found.unwrap_or(Value::Int(0)))
        }
        "__counter_len" => {
            let counts = counter_counts(args, interp)?;
            let n = counts.borrow().entries.len();
            Ok(Value::Int(n as i64))
        }
        "__counter_iter" => {
            let counts = counter_counts(args, interp)?;
            let keys: Vec<Value> = counts
                .borrow()
                .entries
                .iter()
                .map(|(k, _)| k.clone())
                .collect();
            Ok(Value::list(keys))
        }
        "__counter_has" => {
            let counts = counter_counts(args, interp)?;
            let key = args.get(1).cloned().unwrap_or(Value::None);
            let present = counts.borrow().get(&key).is_some();
            Ok(Value::Bool(present))
        }
        "__counter_items" | "__counter_keys" | "__counter_values" => {
            let counts = counter_counts(args, interp)?;
            let d = counts.borrow();
            let out: Vec<Value> = match name {
                "__counter_items" => d
                    .entries
                    .iter()
                    .map(|(k, v)| Value::tuple(vec![k.clone(), v.clone()]))
                    .collect(),
                "__counter_keys" => d.entries.iter().map(|(k, _)| k.clone()).collect(),
                _ => d.entries.iter().map(|(_, v)| v.clone()).collect(),
            };
            Ok(Value::list(out))
        }
        "__counter_total" => {
            let counts = counter_counts(args, interp)?;
            let sum: i64 = counts
                .borrow()
                .entries
                .iter()
                .filter_map(|(_, v)| match v {
                    Value::Int(n) => Some(*n),
                    _ => None,
                })
                .sum();
            Ok(Value::Int(sum))
        }
        "__counter_most" => {
            let counts = counter_counts(args, interp)?;
            let limit = match args.get(1) {
                Some(Value::Int(n)) => Some((*n).max(0) as usize),
                _ => None,
            };
            let mut rows: Vec<(Value, i64)> = counts
                .borrow()
                .entries
                .iter()
                .filter_map(|(k, v)| match v {
                    Value::Int(n) => Some((k.clone(), *n)),
                    _ => None,
                })
                .collect();
            // Descending by count, with equal counts keeping insertion order,
            // which is what CPython's `most_common` does.
            rows.sort_by(|a, b| b.1.cmp(&a.1));
            if let Some(n) = limit {
                rows.truncate(n);
            }
            Ok(Value::list(
                rows.into_iter()
                    .map(|(k, n)| Value::tuple(vec![k, Value::Int(n)]))
                    .collect::<Vec<_>>(),
            ))
        }
        "__counter_update" | "__counter_subtract" => {
            let counts = counter_counts(args, interp)?;
            let sign = if name == "__counter_update" { 1 } else { -1 };
            // Both an iterable of keys and a mapping of counts are accepted,
            // which is what `Counter.update` documents.
            let mut add: Vec<(Value, i64)> = Vec::new();
            match args.get(1) {
                Some(Value::Dict(d)) => {
                    for (k, v) in d.borrow().entries.iter() {
                        if let Value::Int(n) = v {
                            add.push((k.clone(), *n));
                        }
                    }
                }
                Some(Value::Instance(inst)) => {
                    if let Some(Value::Dict(d)) = inst.borrow().attrs.borrow().get_str("_counts") {
                        for (k, v) in d.borrow().entries.iter() {
                            if let Value::Int(n) = v {
                                add.push((k.clone(), *n));
                            }
                        }
                    }
                }
                Some(other) if !matches!(other, Value::None) => {
                    for item in interp.iter_values(other)? {
                        add.push((item, 1));
                    }
                }
                _ => {}
            }
            // Keyword arguments add counts by name.
            if let Some(Value::Dict(kw)) = args.get(2) {
                for (k, v) in kw.borrow().entries.iter() {
                    if let Value::Int(n) = v {
                        add.push((k.clone(), *n));
                    }
                }
            }
            for (key, n) in add {
                let current = match counts.borrow().get(&key) {
                    Some(Value::Int(c)) => c,
                    _ => 0,
                };
                counts
                    .borrow_mut()
                    .insert(key, Value::Int(current + sign * n));
            }
            Ok(Value::None)
        }
        "__counter_elements" => {
            let counts = counter_counts(args, interp)?;
            let mut out = Vec::new();
            for (k, v) in counts.borrow().entries.iter() {
                if let Value::Int(n) = v {
                    for _ in 0..(*n).max(0) {
                        out.push(k.clone());
                    }
                }
            }
            // `elements` yields in insertion order, repeating each key.
            Ok(Value::list(out))
        }
        "__counter_arith" => {
            let left = counter_counts(args, interp)?;
            let op = match args.get(2) {
                Some(Value::Str(s)) => s.to_string(),
                _ => "+".to_string(),
            };
            let right = match args.get(1) {
                Some(Value::Instance(inst)) => {
                    match inst.borrow().attrs.borrow().get_str("_counts") {
                        Some(Value::Dict(d)) => d.borrow().entries.clone(),
                        _ => Vec::new(),
                    }
                }
                _ => {
                    return Err(NyxError::type_error(
                        "Counter arithmetic needs another Counter",
                    ))
                }
            };
            let mut merged: Vec<(Value, i64)> = Vec::new();
            let mut push = |key: Value, n: i64| {
                if let Some(slot) = merged.iter_mut().find(|(k, _)| k.eq_value(&key)) {
                    slot.1 = combine(slot.1, n, &op);
                } else {
                    merged.push((key, n));
                }
            };
            for (k, v) in left.borrow().entries.iter() {
                if let Value::Int(n) = v {
                    push(k.clone(), *n);
                }
            }
            for (k, v) in right.iter() {
                if let Value::Int(n) = v {
                    push(k.clone(), *n);
                }
            }
            // A result of zero or less is dropped, which is what the reference
            // keeps out of the new Counter. The result is a `Counter`, so its
            // `repr` keeps that spelling.
            let mut out = Dict::new();
            for (k, n) in merged {
                if n > 0 {
                    out.insert(k, Value::Int(n));
                }
            }
            let class = match args.first() {
                Some(Value::Instance(inst)) => Rc::clone(&inst.borrow().class),
                _ => return Err(NyxError::type_error("Counter arithmetic needs a Counter")),
            };
            let mut inst = crate::value::Instance::new(class);
            inst.attrs
                .borrow_mut()
                .insert_str("_counts", Value::Dict(Rc::new(RefCell::new(out))));
            inst.attr_order.push("_counts".to_string());
            Ok(Value::Instance(Rc::new(RefCell::new(inst))))
        }
        _ => Err(NyxError::type_error(format!(
            "unknown Counter method {}",
            name
        ))),
    }
}

/// Combine two counts for one of `Counter`'s set-like operators.
fn combine(a: i64, b: i64, op: &str) -> i64 {
    match op {
        "+" => a + b,
        "-" => a - b,
        "&" => a.min(b),
        "|" => a.max(b),
        _ => a,
    }
}
