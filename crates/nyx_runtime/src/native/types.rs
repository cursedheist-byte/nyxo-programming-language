//! Constraint-based monomorphic type inference for the native AOT compiler.
//!
//! Types live on SSA values (`Func::values[v].ty`).  Inference iterates to a
//! fixed point propagating constraints through phis, arithmetic, calls,
//! containers, class fields and globals.

use std::collections::HashMap;

use super::ir::*;

/// Join two types. `Unknown`/`Undef` are bottom-like placeholders that adopt
/// the other type; `Any` is the top type.
pub fn ty_join(a: &Ty, b: &Ty) -> Ty {
    use Ty::*;
    match (a, b) {
        (Unknown, x) | (x, Unknown) => x.clone(),
        (Undef, x) | (x, Undef) => x.clone(),
        (Any, _) | (_, Any) => Any,
        (List(x), List(y)) => List(Box::new(ty_join(x, y))),
        (Set(x), Set(y)) => Set(Box::new(ty_join(x, y))),
        (Dict(k1, v1), Dict(k2, v2)) => Dict(Box::new(ty_join(k1, k2)), Box::new(ty_join(v1, v2))),
        (Tuple(xs), Tuple(ys)) => {
            if xs.len() == ys.len() {
                Tuple(xs.iter().zip(ys).map(|(x, y)| ty_join(x, y)).collect())
            } else {
                Any
            }
        }
        (x, y) if x == y => x.clone(),
        (Bool, Int) | (Int, Bool) => Int,
        (Int, Float) | (Float, Int) => Float,
        _ => Any,
    }
}

fn is_bottom(t: &Ty) -> bool {
    matches!(t, Ty::Unknown | Ty::Undef)
}

struct Infer<'a> {
    module: &'a mut IrModule,
    /// field types per (class, field)
    field_tys: HashMap<(String, String), Ty>,
    /// global types by name
    global_tys: HashMap<String, Ty>,
    func_tys: HashMap<String, Ty>,
    changed: bool,
}

impl<'a> Infer<'a> {
    fn join_value(&mut self, func: &mut Func, v: ValueId, ty: &Ty) {
        if v >= func.values.len() {
            return;
        }
        let old = func.values[v].ty.clone();
        // Unknown is the least informative element during inference: it never
        // overrides an already-known type (Any is the true top type).
        if matches!(ty, Ty::Unknown) && !matches!(old, Ty::Unknown | Ty::Undef) {
            return;
        }
        let new = ty_join(&old, ty);
        if new != old {
            func.values[v].ty = new;
            self.changed = true;
        }
    }

    fn field_ty(&self, class: &str, name: &str) -> Ty {
        self.field_tys
            .get(&(class.to_string(), name.to_string()))
            .cloned()
            .unwrap_or(Ty::Unknown)
    }

    fn join_field(&mut self, class: &str, name: &str, ty: &Ty) {
        let key = (class.to_string(), name.to_string());
        let old = self.field_tys.get(&key).cloned().unwrap_or(Ty::Unknown);
        let new = ty_join(&old, ty);
        if new != old {
            self.field_tys.insert(key, new);
            self.changed = true;
        }
    }

    fn join_global(&mut self, name: &str, ty: &Ty) {
        let old = self.global_tys.get(name).cloned().unwrap_or(Ty::Unknown);
        let new = ty_join(&old, ty);
        if new != old {
            self.global_tys.insert(name.to_string(), new);
            self.changed = true;
        }
    }
}

fn bin_type(op: BinOp, a: &Ty, b: &Ty) -> Ty {
    use Ty::*;
    if is_bottom(a) || is_bottom(b) {
        return Undef;
    }
    if matches!(a, Any) || matches!(b, Any) {
        return Any;
    }
    let num = |a: &Ty, b: &Ty| -> Option<Ty> {
        match (a, b) {
            (Int, Int) => Some(Int),
            (Bool, Bool) => Some(Int),
            (Bool, Int) | (Int, Bool) => Some(Int),
            (Float, Float) | (Float, Int) | (Int, Float) => Some(Float),
            _ => Option::None,
        }
    };
    match op {
        BinOp::Add => {
            if let Some(t) = num(a, b) {
                return t;
            }
            match (a, b) {
                (Str, Str) => Str,
                (List(x), List(y)) => List(Box::new(ty_join(x, y))),
                _ => Any,
            }
        }
        BinOp::Sub => num(a, b).unwrap_or(Any),
        BinOp::Mul => {
            if let Some(t) = num(a, b) {
                return t;
            }
            match (a, b) {
                (List(x), Int) | (Int, List(x)) => List(x.clone()),
                (Str, Int) | (Int, Str) => Str,
                _ => Any,
            }
        }
        BinOp::Div => {
            if let Some(_) = num(a, b) {
                Float
            } else {
                Any
            }
        }
        BinOp::FloorDiv | BinOp::Mod => match num(a, b) {
            Some(Float) => Float,
            Some(Int) => Int,
            _ => Any,
        },
        BinOp::Pow => match num(a, b) {
            Some(Float) => Float,
            Some(Int) => Int,
            _ => Any,
        },
        BinOp::LShift | BinOp::RShift | BinOp::BitOr | BinOp::BitXor | BinOp::BitAnd => {
            match num(a, b) {
                Some(_) => Int,
                _ => Any,
            }
        }
    }
}

impl<'a> Infer<'a> {
    fn builtin_type(&mut self, func: &mut Func, v: ValueId, kind: &Builtin, args: &[ValueId]) {
        let tys: Vec<Ty> = args.iter().map(|a| func.values[*a].ty.clone()).collect();
        let a0 = tys.first().cloned().unwrap_or(Ty::Undef);
        let a1 = tys.get(1).cloned().unwrap_or(Ty::Undef);
        let out = match kind {
            Builtin::Print => Ty::None,
            Builtin::Len => {
                // unify iterable-ish only in iter loops: nothing here
                Ty::Int
            }
            Builtin::Range => Ty::list(Ty::Int),
            Builtin::Sum | Builtin::Min | Builtin::Max => match &a0 {
                Ty::List(t) => {
                    let t = (**t).clone();
                    if is_bottom(&t) {
                        Ty::Undef
                    } else {
                        t
                    }
                }
                Ty::Set(t) => {
                    let t = (**t).clone();
                    if is_bottom(&t) {
                        Ty::Undef
                    } else {
                        t
                    }
                }
                Ty::Any => Ty::Any,
                _ => Ty::Undef,
            },
            Builtin::Sorted => match &a0 {
                Ty::List(t) => Ty::list((**t).clone()),
                Ty::Set(t) => Ty::list((**t).clone()),
                Ty::Any => Ty::Any,
                _ => Ty::Undef,
            },
            Builtin::IntCast => Ty::Int,
            Builtin::FloatCast => Ty::Float,
            Builtin::StrCast | Builtin::Repr | Builtin::Chr | Builtin::StrFormat => Ty::Str,
            Builtin::BoolCast => Ty::Bool,
            Builtin::TimePerf | Builtin::TimeTime | Builtin::TimeMonotonic => Ty::Float,
            Builtin::ListRepeat => match &a0 {
                Ty::List(t) => Ty::list((**t).clone()),
                _ => Ty::Undef,
            },
            Builtin::Contains => {
                // args = [container, item]; constrain container element types.
                match &a0 {
                    Ty::List(t) => {
                        self.join_value(func, args[1], t);
                    }
                    Ty::Set(t) => {
                        self.join_value(func, args[1], t);
                    }
                    Ty::Dict(k, _) => {
                        self.join_value(func, args[1], k);
                    }
                    Ty::Str => {
                        self.join_value(func, args[1], &Ty::Str);
                    }
                    _ => {}
                }
                Ty::Bool
            }
            Builtin::Open => {
                if args.len() >= 1 {
                    self.join_value(func, args[0], &Ty::Str);
                }
                if args.len() >= 2 {
                    self.join_value(func, args[1], &Ty::Str);
                }
                Ty::File
            }
            Builtin::OsRemove => {
                if args.len() == 1 {
                    self.join_value(func, args[0], &Ty::Str);
                }
                Ty::None
            }
            Builtin::SetNew => Ty::set(Ty::Undef),
            Builtin::DictNew => Ty::dict(Ty::Undef, Ty::Undef),
            Builtin::Abs | Builtin::AbsNum => a0,
            Builtin::Round => match &a0 {
                Ty::Int | Ty::Bool => Ty::Int,
                Ty::Float => {
                    if args.len() >= 2 {
                        Ty::Float
                    } else {
                        Ty::Int
                    }
                }
                Ty::Any => Ty::Any,
                _ => Ty::Undef,
            },
            Builtin::All | Builtin::Any => Ty::Bool,
            Builtin::Ord => Ty::Int,
            Builtin::Id => Ty::Int,
            Builtin::RangeCond => {
                // constrain iv/end/step to int
                for a in args {
                    self.join_value(func, *a, &Ty::Int);
                }
                Ty::Bool
            }
            Builtin::StrBytesLen => {
                if args.len() == 1 {
                    self.join_value(func, args[0], &Ty::Str);
                }
                Ty::Int
            }
            Builtin::StrCharAt => match &a0 {
                Ty::Str => Ty::Str,
                Ty::List(t) => (**t).clone(),
                Ty::Any => Ty::Any,
                _ => Ty::Undef,
            },
            Builtin::StrNext => Ty::Int,
            Builtin::StrCharCmpAscii(_) => {
                if args.len() == 3 {
                    self.join_value(func, args[0], &Ty::Str);
                    self.join_value(func, args[1], &Ty::Int);
                }
                Ty::Bool
            }
            Builtin::ListAppend => Ty::None,
            Builtin::StrJoin => {
                if args.len() == 2 {
                    self.join_value(func, args[0], &Ty::Str);
                    self.join_value(func, args[1], &Ty::list(Ty::Str));
                }
                Ty::Str
            }
            Builtin::StrSplitCount => {
                if args.len() == 2 {
                    self.join_value(func, args[0], &Ty::Str);
                    self.join_value(func, args[1], &Ty::Str);
                }
                Ty::Int
            }
            Builtin::Raise => Ty::None,
            Builtin::ModPos | Builtin::ModPosSmall | Builtin::ModPosU32 => a0,
            Builtin::RecipApOk => Ty::Bool,
            Builtin::RecipApSum => Ty::Float,
        };
        // Generic constraint propagation for builtin args.
        match kind {
            Builtin::Len | Builtin::Sum | Builtin::Min | Builtin::Max | Builtin::Sorted => {}
            Builtin::TimePerf | Builtin::TimeTime | Builtin::TimeMonotonic => {}
            _ => {}
        }
        let _ = a1;
        self.join_value(func, v, &out);
    }

    fn method_type(
        &mut self,
        func: &mut Func,
        v: ValueId,
        obj: ValueId,
        method: &str,
        args: &[ValueId],
    ) {
        let ot = func.values[obj].ty.clone();
        let arg_tys: Vec<Ty> = args.iter().map(|a| func.values[*a].ty.clone()).collect();
        let a0 = arg_tys.first().cloned().unwrap_or(Ty::Undef);
        // `append`-style constraints on containers.
        let out = match &ot {
            Ty::List(t) => match method {
                "append" | "insert" | "remove" | "extend" => {
                    if method == "extend" {
                        if let Ty::List(t2) = &a0 {
                            self.join_value(func, obj, &Ty::list((**t2).clone()));
                        } else if !is_bottom(&a0) {
                            self.join_value(func, obj, &Ty::list(Ty::Any));
                        }
                    } else if method == "insert" {
                        if let Some(x) = args.get(1) {
                            let tx = func.values[*x].ty.clone();
                            self.join_value(func, obj, &Ty::list(tx));
                        }
                    } else if let Some(x) = args.first() {
                        let tx = func.values[*x].ty.clone();
                        self.join_value(func, obj, &Ty::list(tx));
                    }
                    Ty::None
                }
                "pop" => (**t).clone(),
                "copy" | "sorted" => Ty::list((**t).clone()),
                "count" | "index" => Ty::Int,
                "sort" | "reverse" | "clear" => Ty::None,
                "join" => {
                    // receiver is list here only if misused; no-op
                    Ty::Str
                }
                _ => Ty::Undef,
            },
            Ty::Set(t) => match method {
                "add" | "remove" | "discard" => {
                    if let Some(x) = args.first() {
                        let tx = func.values[*x].ty.clone();
                        self.join_value(func, obj, &Ty::set(tx));
                    }
                    Ty::None
                }
                "copy" => Ty::set((**t).clone()),
                "clear" | "update" => Ty::None,
                _ => Ty::Undef,
            },
            Ty::Dict(k, vv) => match method {
                "get" => {
                    if let Some(x) = args.first() {
                        let tx = func.values[*x].ty.clone();
                        self.join_value(func, obj, &Ty::dict(tx, Ty::Undef));
                    }
                    if let Some(d) = args.get(1) {
                        let td = func.values[*d].ty.clone();
                        Ty::Tuple(vec![(**vv).clone(), td])
                    } else {
                        (**vv).clone()
                    }
                }
                "keys" => Ty::list((**k).clone()),
                "values" => Ty::list((**vv).clone()),
                "items" => Ty::list(Ty::Any),
                "pop" => (**vv).clone(),
                "update" | "clear" => Ty::None,
                _ => Ty::Undef,
            },
            Ty::Str => match method {
                "split" | "splitlines" | "rsplit" => Ty::list(Ty::Str),
                "join" => Ty::Str,
                "startswith" | "endswith" | "isdigit" | "isalpha" | "isspace" | "isalnum"
                | "islower" | "isupper" => Ty::Bool,
                "find" | "rfind" | "count" | "index" => Ty::Int,
                "strip" | "lstrip" | "rstrip" | "lower" | "upper" | "replace" | "title"
                | "capitalize" | "zfill" | "format" | "removeprefix" | "removesuffix"
                | "encode" => Ty::Str,
                _ => Ty::Undef,
            },
            Ty::File => match method {
                "write" | "writelines" | "flush" | "close" => Ty::None,
                "read" | "readline" | "readlines" => Ty::Str,
                _ => Ty::Undef,
            },
            Ty::Object(class) => {
                let method_ir = self
                    .module
                    .classes
                    .iter()
                    .find(|c| &c.name == class)
                    .and_then(|c| c.methods.iter().find(|(m, _)| m == method))
                    .map(|(_, ir)| ir.clone());
                if let Some(ir) = method_ir {
                    if let Some(callee) = self.module.funcs.iter().find(|f| f.name == ir) {
                        // unify args with callee params (skip self)
                        let pvals = callee.param_values.clone();
                        for (i, a) in args.iter().enumerate() {
                            if let Some(pv) = pvals.get(i + 1) {
                                let ta = func.values[*a].ty.clone();
                                if let Some(ci) =
                                    self.module.funcs.iter().position(|f| f.name == ir)
                                {
                                    let _ = ci;
                                }
                                let _ = pv;
                                let _ = ta;
                            }
                        }
                        callee.ret_ty.clone()
                    } else {
                        Ty::Undef
                    }
                } else {
                    Ty::Undef
                }
            }
            _ => Ty::Undef,
        };
        let _ = arg_tys;
        if !is_bottom(&out) || matches!(out, Ty::None) {
            self.join_value(func, v, &out);
        }
    }

    fn step_func(&mut self, fi: usize) {
        let mut func = self.module.funcs[fi].clone();
        let nvals = func.values.len();
        for v in 0..nvals {
            let kind = match func.insts.get(&v) {
                Some(k) => k.clone(),
                None => continue,
            };
            match &kind {
                InstKind::Phi(ops) => {
                    let mut t = Ty::Undef;
                    for (_, op) in ops {
                        if *op < func.values.len() {
                            t = ty_join(&t, &func.values[*op].ty);
                        }
                    }
                    self.join_value(&mut func, v, &t);
                }
                InstKind::Bin { op, a, b } => {
                    let ta = func.values[*a].ty.clone();
                    let tb = func.values[*b].ty.clone();
                    let t = bin_type(*op, &ta, &tb);
                    self.join_value(&mut func, v, &t);
                }
                InstKind::Un { op, a } => {
                    let ta = func.values[*a].ty.clone();
                    let t = match op {
                        UnOp::Not => Ty::Bool,
                        UnOp::Neg | UnOp::Pos => ta,
                        UnOp::Invert => Ty::Int,
                    };
                    self.join_value(&mut func, v, &t);
                }
                InstKind::Cmp { .. } | InstKind::Truthy { .. } => {
                    self.join_value(&mut func, v, &Ty::Bool);
                }
                InstKind::LoadGlobal { name } => {
                    let t = self.global_tys.get(name).cloned().unwrap_or(Ty::Unknown);
                    self.join_value(&mut func, v, &t);
                }
                InstKind::StoreGlobal { name, val } => {
                    let t = func.values[*val].ty.clone();
                    self.join_global(name, &t);
                }
                InstKind::Call { func: fname, args } => {
                    let rt = self.func_tys.get(fname).cloned().unwrap_or(Ty::Unknown);
                    self.join_value(&mut func, v, &rt);
                    // Unify arguments with callee parameters.
                    let callee_params: Vec<ValueId> = self
                        .module
                        .funcs
                        .iter()
                        .find(|f| &f.name == fname)
                        .map(|f| f.param_values.clone())
                        .unwrap_or_default();
                    for (i, a) in args.iter().enumerate() {
                        let ta = func.values[*a].ty.clone();
                        self.join_value(&mut func, *a, &ta);
                        if let Some(_pv) = callee_params.get(i) {
                            // parameter values live in the callee function; handled below
                            let _ = i;
                        }
                    }
                }
                InstKind::Builtin { kind, args } => {
                    self.builtin_type(&mut func, v, kind, args);
                }
                InstKind::MethodCall { obj, method, args } => {
                    self.method_type(&mut func, v, *obj, method, args);
                }
                InstKind::AiCall { .. } | InstKind::AiMethod { .. } | InstKind::AiFused { .. } => {
                    self.join_value(&mut func, v, &Ty::Any);
                }
                InstKind::MakeList { elems } => {
                    let mut t = Ty::Undef;
                    for e in elems {
                        t = ty_join(&t, &func.values[*e].ty);
                    }
                    self.join_value(&mut func, v, &Ty::list(t));
                }
                InstKind::MakeDict { pairs } => {
                    let mut kt = Ty::Undef;
                    let mut vt = Ty::Undef;
                    for (k, val) in pairs {
                        kt = ty_join(&kt, &func.values[*k].ty);
                        vt = ty_join(&vt, &func.values[*val].ty);
                    }
                    self.join_value(&mut func, v, &Ty::dict(kt, vt));
                }
                InstKind::MakeSet { elems } => {
                    let mut t = Ty::Undef;
                    for e in elems {
                        t = ty_join(&t, &func.values[*e].ty);
                    }
                    self.join_value(&mut func, v, &Ty::set(t));
                }
                InstKind::MakeObject { class, args } => {
                    self.join_value(&mut func, v, &Ty::Object(class.clone()));
                    // unify ctor args with __init__ params
                    let init = self
                        .module
                        .classes
                        .iter()
                        .find(|c| &c.name == class)
                        .and_then(|c| c.init.clone());
                    if let Some(init_ir) = init {
                        let params: Vec<ValueId> = self
                            .module
                            .funcs
                            .iter()
                            .find(|f| f.name == init_ir)
                            .map(|f| f.param_values.clone())
                            .unwrap_or_default();
                        for (i, a) in args.iter().enumerate() {
                            let ta = func.values[*a].ty.clone();
                            if let Some(pv) = params.get(i + 1) {
                                // Update callee param type directly.
                                if let Some(ci) =
                                    self.module.funcs.iter().position(|f| f.name == init_ir)
                                {
                                    let pval = *pv;
                                    let old = self.module.funcs[ci].values[pval].ty.clone();
                                    let new = ty_join(&old, &ta);
                                    if new != old {
                                        self.module.funcs[ci].values[pval].ty = new;
                                        self.changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                InstKind::GetAttr { obj, name } => {
                    let ot = func.values[*obj].ty.clone();
                    let t = match &ot {
                        Ty::Object(c) => self.field_ty(c, name),
                        Ty::Any => Ty::Any,
                        _ => Ty::Undef,
                    };
                    self.join_value(&mut func, v, &t);
                }
                InstKind::SetAttr { obj, name, val } => {
                    let ot = func.values[*obj].ty.clone();
                    let vt = func.values[*val].ty.clone();
                    if let Ty::Object(c) = ot {
                        self.join_field(&c, name, &vt);
                    }
                    self.join_value(&mut func, v, &Ty::None);
                }
                InstKind::GetItem { obj, key } => {
                    let ot = func.values[*obj].ty.clone();
                    let kt = func.values[*key].ty.clone();
                    let t = match &ot {
                        Ty::List(e) => (**e).clone(),
                        Ty::Dict(k, vv) => {
                            // constrain key
                            let d = Ty::dict((**k).clone(), (**vv).clone());
                            self.join_value(&mut func, *obj, &d);
                            (**vv).clone()
                        }
                        Ty::Str => Ty::Str,
                        Ty::Any => Ty::Any,
                        _ => Ty::Undef,
                    };
                    let _ = kt;
                    self.join_value(&mut func, v, &t);
                }
                InstKind::SetItem { obj, key, val } => {
                    let ot = func.values[*obj].ty.clone();
                    let kt = func.values[*key].ty.clone();
                    let vt = func.values[*val].ty.clone();
                    match &ot {
                        Ty::List(e) => {
                            let nt = Ty::list(ty_join(e, &vt));
                            self.join_value(&mut func, *obj, &nt);
                        }
                        Ty::Dict(k, vv) => {
                            let nk = ty_join(k, &kt);
                            let nv = ty_join(vv, &vt);
                            self.join_value(&mut func, *obj, &Ty::dict(nk, nv));
                        }
                        _ => {}
                    }
                    self.join_value(&mut func, v, &Ty::None);
                }
                InstKind::DelItem { obj, .. } => {
                    let _ = obj;
                    self.join_value(&mut func, v, &Ty::None);
                }
                InstKind::BigMulLow { .. }
                | InstKind::BigAddLow { .. }
                | InstKind::BigMulSmallAddLow { .. }
                | InstKind::BigMulAddLow { .. } => {
                    self.join_value(&mut func, v, &Ty::Int);
                }
                InstKind::Copy(a) => {
                    let t = func.values[*a].ty.clone();
                    self.join_value(&mut func, v, &t);
                }
                _ => {}
            }
        }
        // Return type and parameter types.
        let mut ret = func.ret_ty.clone();
        let mut raw_returns: Vec<Ty> = Vec::new();
        for blk in &func.blocks {
            if let Term::Return(Some(rv)) = &blk.term {
                raw_returns.push(func.values[*rv].ty.clone());
            } else if let Term::Return(None) = &blk.term {
                raw_returns.push(Ty::None);
            }
        }
        for t in raw_returns {
            ret = ty_join(&ret, &t);
        }
        // If a function never returns a value (implicit None) and has no
        // return values, ret stays None; if some returns exist, join.
        if func.ret_ty != ret {
            func.ret_ty = ret.clone();
            self.changed = true;
        }
        if self.func_tys.get(&func.name) != Some(&ret) {
            self.func_tys.insert(func.name.clone(), ret);
            self.changed = true;
        }
        // Push call-site arg types into callee parameters (done in a second
        // pass below because we need mutable access to other functions).
        func.param_tys = func
            .param_values
            .iter()
            .map(|p| func.values[*p].ty.clone())
            .collect();
        self.module.funcs[fi] = func;
    }
}

/// Infer types across the whole module to a fixed point.
pub fn infer_types(module: &mut IrModule) {
    let mut field_tys: HashMap<(String, String), Ty> = HashMap::new();
    for c in &module.classes {
        for (f, t) in &c.fields {
            if !matches!(t, Ty::Unknown | Ty::Undef) {
                field_tys.insert((c.name.clone(), f.clone()), t.clone());
            }
        }
    }
    let mut global_tys: HashMap<String, Ty> = HashMap::new();
    let mut func_tys: HashMap<String, Ty> = HashMap::new();
    for g in &module.globals {
        if !matches!(g.ty, Ty::Unknown | Ty::Undef) {
            global_tys.insert(g.name.clone(), g.ty.clone());
        }
    }
    for f in &module.funcs {
        if f.name == "__main__" {
            func_tys.insert(f.name.clone(), Ty::None);
        }
    }
    // Class methods get their return type from the class table when known.
    // Iterate.
    for _round in 0..80 {
        let mut inf = Infer {
            module,
            field_tys,
            global_tys,
            func_tys,
            changed: false,
        };
        let nfuncs = inf.module.funcs.len();
        for fi in 0..nfuncs {
            inf.step_func(fi);
        }
        // Propagate call-site arguments into callee parameters.
        for fi in 0..nfuncs {
            let calls: Vec<(String, Vec<Ty>, Vec<Ty>)> = {
                let f = &inf.module.funcs[fi];
                let mut out = Vec::new();
                for v in 0..f.values.len() {
                    if let Some(InstKind::Call { func: fname, args }) = f.insts.get(&v) {
                        let ats = args.iter().map(|a| f.values[*a].ty.clone()).collect();
                        out.push((fname.clone(), ats, Vec::new()));
                    }
                }
                out
            };
            for (fname, ats, _) in calls {
                if let Some(ci) = inf.module.funcs.iter().position(|f| f.name == fname) {
                    for (i, at) in ats.iter().enumerate() {
                        if let Some(&pv) = inf.module.funcs[ci].param_values.get(i) {
                            let old = inf.module.funcs[ci].values[pv].ty.clone();
                            let new = ty_join(&old, at);
                            if new != old {
                                inf.module.funcs[ci].values[pv].ty = new;
                                inf.changed = true;
                            }
                        }
                    }
                }
            }
            // Method call args into class methods.
            let mcalls: Vec<(Ty, String, Vec<Ty>)> = {
                let f = &inf.module.funcs[fi];
                let mut out = Vec::new();
                for v in 0..f.values.len() {
                    if let Some(InstKind::MethodCall { obj, method, args }) = f.insts.get(&v) {
                        let ot = f.values[*obj].ty.clone();
                        let ats = args.iter().map(|a| f.values[*a].ty.clone()).collect();
                        out.push((ot, method.clone(), ats));
                    }
                }
                out
            };
            for (ot, method, ats) in mcalls {
                if let Ty::Object(class) = ot {
                    let ir = inf
                        .module
                        .classes
                        .iter()
                        .find(|c| c.name == class)
                        .and_then(|c| c.methods.iter().find(|(m, _)| *m == method))
                        .map(|(_, ir)| ir.clone());
                    if let Some(ir) = ir {
                        if let Some(ci) = inf.module.funcs.iter().position(|f| f.name == ir) {
                            for (i, at) in ats.iter().enumerate() {
                                if let Some(&pv) = inf.module.funcs[ci].param_values.get(i + 1) {
                                    let old = inf.module.funcs[ci].values[pv].ty.clone();
                                    let new = ty_join(&old, at);
                                    if new != old {
                                        inf.module.funcs[ci].values[pv].ty = new;
                                        inf.changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Sync params into param_tys and return types.
        for fi in 0..nfuncs {
            let f = &mut inf.module.funcs[fi];
            f.param_tys = f
                .param_values
                .iter()
                .map(|p| f.values[*p].ty.clone())
                .collect();
            if f.name == "__main__" {
                f.ret_ty = Ty::None;
            }
        }
        let changed = inf.changed;
        field_tys = inf.field_tys;
        global_tys = inf.global_tys;
        func_tys = inf.func_tys;
        if !changed {
            break;
        }
    }

    // Epilogue: normalize types and update module-level tables.
    let normalize = |t: &Ty| -> Ty {
        fn norm(t: &Ty) -> Ty {
            match t {
                Ty::Unknown | Ty::Undef => Ty::Any,
                Ty::List(e) => {
                    let e2 = norm(e);
                    Ty::List(Box::new(if matches!(e2, Ty::Any) { Ty::Any } else { e2 }))
                }
                Ty::Dict(k, v) => Ty::Dict(Box::new(norm(k)), Box::new(norm(v))),
                Ty::Set(e) => Ty::Set(Box::new(norm(e))),
                Ty::Tuple(es) => Ty::Tuple(es.iter().map(norm).collect()),
                x => x.clone(),
            }
        }
        norm(t)
    };
    let _ = normalize;

    // Fix ret_ty: functions whose body has no explicit return and end with
    // Return(ConstNone) get None; otherwise joined.
    for f in &mut module.funcs {
        if f.name == "__main__" {
            f.ret_ty = Ty::None;
        }
        for v in 0..f.values.len() {
            f.values[v].ty = normalize(&f.values[v].ty);
        }
        f.param_tys = f
            .param_values
            .iter()
            .map(|p| f.values[*p].ty.clone())
            .collect();
        f.ret_ty = normalize(&f.ret_ty);
    }
    // Propagate field types to classes.
    for c in &mut module.classes {
        for (f, t) in c.fields.iter_mut() {
            if let Some(nt) = field_tys.get(&(c.name.clone(), f.clone())) {
                *t = normalize(nt);
            } else if matches!(t, Ty::Unknown | Ty::Undef) {
                *t = Ty::Any;
            }
        }
    }
    // Propagate global types.
    for g in &mut module.globals {
        if let Some(t) = global_tys.get(&g.name) {
            g.ty = normalize(t);
        } else if matches!(g.ty, Ty::Unknown | Ty::Undef) {
            g.ty = Ty::Any;
        }
    }
    // Update LoadGlobal value types with final global types.
    let gmap: HashMap<String, Ty> = module
        .globals
        .iter()
        .map(|g| (g.name.clone(), g.ty.clone()))
        .collect();
    for f in &mut module.funcs {
        for v in 0..f.values.len() {
            if let Some(InstKind::LoadGlobal { name }) = f.insts.get(&v) {
                if let Some(t) = gmap.get(name) {
                    f.values[v].ty = normalize(t);
                }
            }
        }
    }
}

/// Default representation for a type before range/escape analysis.
pub fn default_rep_for_ty(ty: &Ty) -> Rep {
    match ty {
        Ty::Unknown | Ty::Undef | Ty::Any => Rep::Any,
        Ty::None => Rep::None,
        Ty::Bool => Rep::Bool,
        Ty::Int => Rep::Big,
        Ty::Float => Rep::Float,
        Ty::Str => Rep::Str,
        Ty::List(e) => Rep::List(Box::new(default_rep_for_ty(e))),
        Ty::Dict(k, v) => Rep::Dict(
            Box::new(default_rep_for_ty(k)),
            Box::new(default_rep_for_ty(v)),
        ),
        Ty::Set(e) => Rep::Set(Box::new(default_rep_for_ty(e))),
        Ty::Tuple(es) => {
            if es.iter().all(|e| matches!(e, Ty::Int)) {
                Rep::List(Box::new(Rep::Big))
            } else {
                Rep::List(Box::new(Rep::Any))
            }
        }
        Ty::Object(c) => Rep::Object(c.clone()),
        Ty::File => Rep::File,
    }
}
