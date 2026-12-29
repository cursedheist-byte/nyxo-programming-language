//! AST -> typed SSA IR lowering.
//!
//! Variables become SSA values threaded through phi nodes at control-flow
//! merges and loop headers.  The lowering is deliberately structured: every
//! loop records a `LoopMeta` entry (header, exit, phis, trip-count metadata)
//! that later range and optimisation passes use.

use std::collections::{HashMap, HashSet};

use nyx_frontend::ast::*;
use nyx_frontend::ast::{BinOp as AstBinOp, CmpOp as AstCmpOp};
use nyx_frontend::source::{SourceFile, Span};

use super::ir::*;
use super::ir::{BinOp, CmpOp};

#[derive(Clone)]
struct LoopCtx {
    header: BlockId,
    exit: BlockId,
    cond_block: BlockId,
    kind: LoopKind,
    /// User-variable phis in the header, indexed by variable name.
    header_phis: HashMap<String, ValueId>,
    /// Exit phis for modified user variables.
    exit_phis: HashMap<String, ValueId>,
    /// Internal induction/index phis (not user variables).
    iv_phi: Option<ValueId>,
    idx_phi: Option<ValueId>,
    step: Option<ValueId>,
    /// Loop metadata index in func.loops.
    meta_idx: usize,
    /// Value of the loop variable at the top of the body (iv_phi or element).
    target_name: String,
    is_iter: bool,
}

#[derive(Clone)]
pub struct LowerCtx {
    pub func_names: HashSet<String>,
    pub class_names: HashSet<String>,
    pub globals: HashSet<String>,
    /// Module aliases in scope at top level (e.g. time, os).
    pub modules: HashMap<String, String>,
    /// `from time import perf_counter` style aliases.
    pub time_aliases: HashMap<String, Builtin>,
    pub os_aliases: HashMap<String, String>,
    pub class_fields: HashMap<String, Vec<String>>,
    pub class_methods: HashMap<String, Vec<String>>,
    /// Names bound to the `nyx_ai` module (`import nyx_ai [as x]`).
    pub ai_modules: HashSet<String>,
    /// Names bound to supported `nyx_ai` tensor functions, mapped to their
    /// runtime dispatch name (e.g. `bmm` -> `matmul`).
    pub ai_aliases: HashMap<String, String>,
    /// Names bound to the `nyx_ai.Tensor` class (`from nyx_ai import Tensor`).
    pub ai_classes: HashMap<String, String>,
}

pub struct Lowerer<'a> {
    file: &'a SourceFile,
    ctx: LowerCtx,
    func: Func,
    cur: Option<BlockId>,
    defs: HashMap<String, ValueId>,
    loops: Vec<LoopCtx>,
    gensym: usize,
    errors: Vec<String>,
}

fn sp() -> Span {
    Span { start: 0, end: 0 }
}

fn line_of(file: &SourceFile, span: Span) -> usize {
    let end = (span.start as usize).min(file.text.len());
    file.text.as_bytes()[..end]
        .iter()
        .filter(|b| **b == b'\n')
        .count()
        + 1
}

pub fn cname(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out
}

/// Names assigned by a statement or nested statements (excluding function and
/// class bodies, which introduce separate scopes).
pub fn collect_assigned_stmt(s: &Stmt, out: &mut HashSet<String>) {
    match &s.kind {
        StmtKind::Assign { targets, .. } => {
            for t in targets {
                collect_target_names(t, out);
            }
        }
        StmtKind::AugAssign { target, .. } => collect_target_names(target, out),
        StmtKind::AnnAssign { target, value, .. } => {
            if value.is_some() {
                collect_target_names(target, out)
            }
        }
        StmtKind::If { body, orelse, .. } => {
            for x in body {
                collect_assigned_stmt(x, out);
            }
            for x in orelse {
                collect_assigned_stmt(x, out);
            }
        }
        StmtKind::While { body, orelse, .. } | StmtKind::For { body, orelse, .. } => {
            for x in body {
                collect_assigned_stmt(x, out);
            }
            for x in orelse {
                collect_assigned_stmt(x, out);
            }
        }
        StmtKind::Try {
            body,
            handlers,
            orelse,
            finally,
        } => {
            for x in body {
                collect_assigned_stmt(x, out);
            }
            for h in handlers {
                if let Some(n) = &h.name {
                    out.insert(n.clone());
                }
                for x in &h.body {
                    collect_assigned_stmt(x, out);
                }
            }
            for x in orelse {
                collect_assigned_stmt(x, out);
            }
            for x in finally {
                collect_assigned_stmt(x, out);
            }
        }
        StmtKind::With { items, body, .. } => {
            for it in items {
                if let Some(t) = &it.target {
                    collect_target_names(t, out);
                }
            }
            for x in body {
                collect_assigned_stmt(x, out);
            }
        }
        StmtKind::Match { cases, .. } => {
            for c in cases {
                for x in &c.body {
                    collect_assigned_stmt(x, out);
                }
            }
        }
        StmtKind::Decorated(d) => collect_assigned_stmt(&d.stmt, out),
        _ => {}
    }
}

pub fn collect_target_names(t: &Expr, out: &mut HashSet<String>) {
    match &t.kind {
        ExprKind::Name(n) => {
            out.insert(n.clone());
        }
        ExprKind::Tuple(items) | ExprKind::List(items) => {
            for e in items {
                collect_target_names(e, out);
            }
        }
        ExprKind::Starred(e) => collect_target_names(e, out),
        _ => {}
    }
}

pub fn assigned_names(stmts: &[Stmt]) -> HashSet<String> {
    let mut out = HashSet::new();
    for s in stmts {
        collect_assigned_stmt(s, &mut out);
    }
    out
}

fn collect_used_names_expr(e: &Expr, out: &mut HashSet<String>) {
    match &e.kind {
        ExprKind::Name(n) => {
            out.insert(n.clone());
        }
        ExprKind::BinOp(_, a, b) => {
            collect_used_names_expr(a, out);
            collect_used_names_expr(b, out);
        }
        ExprKind::UnaryOp(_, a) => collect_used_names_expr(a, out),
        ExprKind::BoolOp(_, xs) => xs.iter().for_each(|x| collect_used_names_expr(x, out)),
        ExprKind::Compare(a, ops) => {
            collect_used_names_expr(a, out);
            for (_, b) in ops {
                collect_used_names_expr(b, out);
            }
        }
        ExprKind::Call { func, args, .. } => {
            collect_used_names_expr(func, out);
            for a in args {
                collect_used_names_expr(&a.value, out);
            }
        }
        ExprKind::Attribute(o, _) => collect_used_names_expr(o, out),
        ExprKind::Subscript(o, k) => {
            collect_used_names_expr(o, out);
            collect_used_names_expr(k, out);
        }
        ExprKind::Slice { lower, upper, step } => {
            for x in [lower, upper, step].into_iter().flatten() {
                collect_used_names_expr(x, out);
            }
        }
        ExprKind::Lambda(params, body) => {
            let mut inner = HashSet::new();
            for p in params {
                inner.insert(p.name.clone());
            }
            let mut used = HashSet::new();
            collect_used_names_expr(body, &mut used);
            for u in used {
                if !inner.contains(&u) {
                    out.insert(u);
                }
            }
        }
        ExprKind::IfExp(c, a, b) => {
            collect_used_names_expr(c, out);
            collect_used_names_expr(a, out);
            collect_used_names_expr(b, out);
        }
        ExprKind::ListComp(elt, comps)
        | ExprKind::SetComp(elt, comps)
        | ExprKind::GeneratorExp(elt, comps) => {
            let mut bound = HashSet::new();
            let mut used = HashSet::new();
            collect_used_names_expr(elt, &mut used);
            for c in comps {
                collect_used_names_expr(&c.iter, &mut used);
                for cond in &c.conditions {
                    collect_used_names_expr(cond, &mut used);
                }
                collect_target_names(&c.target, &mut bound);
            }
            for u in used {
                if !bound.contains(&u) {
                    out.insert(u);
                }
            }
        }
        ExprKind::DictComp(k, v, comps) => {
            let mut bound = HashSet::new();
            let mut used = HashSet::new();
            collect_used_names_expr(k, &mut used);
            collect_used_names_expr(v, &mut used);
            for c in comps {
                collect_used_names_expr(&c.iter, &mut used);
                for cond in &c.conditions {
                    collect_used_names_expr(cond, &mut used);
                }
                collect_target_names(&c.target, &mut bound);
            }
            for u in used {
                if !bound.contains(&u) {
                    out.insert(u);
                }
            }
        }
        ExprKind::Tuple(xs) | ExprKind::List(xs) | ExprKind::Set(xs) => {
            xs.iter().for_each(|x| collect_used_names_expr(x, out));
        }
        ExprKind::Dict(pairs) => {
            for (k, v) in pairs {
                if let Some(k) = k {
                    collect_used_names_expr(k, out);
                }
                collect_used_names_expr(v, out);
            }
        }
        ExprKind::FString(parts) => {
            for p in parts {
                if let Some(v) = &p.value {
                    collect_used_names_expr(v, out);
                }
            }
        }
        ExprKind::Starred(x) => collect_used_names_expr(x, out),
        ExprKind::NamedExpr(_, x) | ExprKind::Await(x) => collect_used_names_expr(x, out),
        ExprKind::Yield { value, .. } => {
            if let Some(v) = value {
                collect_used_names_expr(v, out);
            }
        }
        _ => {}
    }
}

fn collect_used_names_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Expr(e) | StmtKind::Return(Some(e)) => collect_used_names_expr(e, out),
            StmtKind::Assign { targets, value } => {
                collect_used_names_expr(value, out);
                for t in targets {
                    if !matches!(t.kind, ExprKind::Name(_)) {
                        collect_used_names_expr(t, out);
                    }
                }
            }
            StmtKind::AugAssign { target, value, .. } => {
                collect_used_names_expr(target, out);
                collect_used_names_expr(value, out);
            }
            StmtKind::AnnAssign { value, .. } => {
                if let Some(v) = value {
                    collect_used_names_expr(v, out);
                }
            }
            StmtKind::If { cond, body, orelse } => {
                collect_used_names_expr(cond, out);
                collect_used_names_stmts(body, out);
                collect_used_names_stmts(orelse, out);
            }
            StmtKind::While { cond, body, orelse } => {
                collect_used_names_expr(cond, out);
                collect_used_names_stmts(body, out);
                collect_used_names_stmts(orelse, out);
            }
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                ..
            } => {
                collect_used_names_expr(iter, out);
                if !matches!(target.kind, ExprKind::Name(_)) {
                    collect_used_names_expr(target, out);
                }
                collect_used_names_stmts(body, out);
                collect_used_names_stmts(orelse, out);
            }
            StmtKind::Del(xs) => xs.iter().for_each(|x| collect_used_names_expr(x, out)),
            StmtKind::Raise { exc, cause } => {
                if let Some(x) = exc {
                    collect_used_names_expr(x, out);
                }
                if let Some(x) = cause {
                    collect_used_names_expr(x, out);
                }
            }
            StmtKind::Assert { test, msg } => {
                collect_used_names_expr(test, out);
                if let Some(x) = msg {
                    collect_used_names_expr(x, out);
                }
            }
            StmtKind::Try {
                body,
                handlers,
                orelse,
                finally,
            } => {
                collect_used_names_stmts(body, out);
                for h in handlers {
                    if let Some(t) = &h.ty {
                        collect_used_names_expr(t, out);
                    }
                    collect_used_names_stmts(&h.body, out);
                }
                collect_used_names_stmts(orelse, out);
                collect_used_names_stmts(finally, out);
            }
            StmtKind::With { items, body, .. } => {
                for it in items {
                    collect_used_names_expr(&it.context, out);
                }
                collect_used_names_stmts(body, out);
            }
            _ => {}
        }
    }
}

fn parse_time_builtin(name: &str) -> Option<Builtin> {
    match name {
        "perf_counter" | "monotonic" | "process_time" => Some(Builtin::TimePerf),
        "time" => Some(Builtin::TimeTime),
        _ => None,
    }
}

/// Runtime dispatch name for a `nyx_ai` root symbol supported by AOT.
/// Returns `None` for classes, autograd symbols and unsupported modules.
fn ai_fn_dispatch(public: &str) -> Option<String> {
    if public == "Tensor" || public == "Var" {
        return None;
    }
    for (p, d) in crate::ai::tensor::api_items() {
        if p == public && !d.starts_with('@') {
            return Some(d.to_string());
        }
    }
    // Deterministic RNG controls backed by the native runtime's SplitMix64
    // state.  They are listed under autograd items in the interpreter but do
    // not depend on the autograd engine.
    if matches!(public, "manual_seed" | "default_seed" | "set_default_seed") {
        return Some(public.to_string());
    }
    None
}

/// Runtime dispatch name for a `Tensor.<static>` method supported by AOT.
fn ai_static_dispatch(public: &str) -> Option<String> {
    for (p, d) in crate::ai::tensor::static_methods("Tensor") {
        if p == public {
            return Some(d.to_string());
        }
    }
    None
}

/// True for `nyx_ai` root symbols that belong to the interpreter-only
/// autograd API.
fn ai_is_autograd_only(public: &str) -> bool {
    matches!(
        public,
        "Var" | "var" | "no_grad" | "is_grad_enabled" | "nll_loss" | "cross_entropy"
    )
}

/// True when `public` names a known `nyx_ai` symbol outside the AOT tensor
/// subset (nn, optim, losses, formats, agents, data or graph).
fn ai_is_other_module_symbol(public: &str) -> bool {
    let groups: [Vec<(&'static str, &'static str)>; 7] = [
        crate::ai::nn::nn_items(),
        crate::ai::nn::optim_items(),
        crate::ai::nn::losses_items(),
        crate::ai::nn::formats_items(),
        crate::ai::agents::api_items(),
        crate::ai::agents::data_items(),
        crate::ai::graph::api_items(),
    ];
    groups
        .iter()
        .any(|items| items.iter().any(|(p, _)| *p == public))
}

/// Error message for a `nyx_ai` symbol that AOT cannot compile.
fn ai_unsupported_msg(public: &str) -> String {
    if ai_is_autograd_only(public) {
        format!(
            "nyx_ai.{} is not supported by native AOT (autograd is interpreter-only)",
            public
        )
    } else if ai_is_other_module_symbol(public) {
        format!(
            "nyx_ai.{} is not supported by native AOT (only the nyx_ai tensor API is available in AOT-compiled code)",
            public
        )
    } else {
        format!("nyx_ai has no symbol '{}'", public)
    }
}

/// Bind `from nyx_ai import public [as local]` into `ctx`.
fn bind_nyx_ai_from(ctx: &mut LowerCtx, public: &str, local: &str) -> Result<(), String> {
    if public == "*" {
        return Err(
            "from nyx_ai import * is not supported by native AOT; import names explicitly"
                .to_string(),
        );
    }
    if public == "Tensor" {
        ctx.ai_classes
            .insert(local.to_string(), "Tensor".to_string());
        return Ok(());
    }
    if let Some(d) = ai_fn_dispatch(public) {
        ctx.ai_aliases.insert(local.to_string(), d);
        return Ok(());
    }
    Err(ai_unsupported_msg(public))
}

/// Make top-level `import` / `from ... import` bindings visible to every
/// function, method and to main, so module-level imports behave like Python
/// module globals.  Unsupported imports are left for the main-body lowering
/// to diagnose at their original statement.
fn prescan_top_imports(
    file: &SourceFile,
    module: &Module,
    ctx: &mut LowerCtx,
) -> Result<(), String> {
    for s in &module.body {
        let line = line_of(file, s.span);
        match &s.kind {
            StmtKind::Import(names) => {
                for (m, alias) in names {
                    let local = alias
                        .clone()
                        .unwrap_or_else(|| m.split('.').next().unwrap_or(m).to_string());
                    if m == "time" || m == "os" {
                        ctx.modules.insert(local, m.clone());
                    } else if m == "nyx_ai" {
                        ctx.ai_modules.insert(local);
                    }
                }
            }
            StmtKind::ImportFrom {
                module: m,
                names,
                level: 0,
            } => {
                for (nm, alias) in names {
                    let local = alias.clone().unwrap_or_else(|| nm.clone());
                    if m == "time" {
                        if let Some(b) = parse_time_builtin(nm) {
                            ctx.time_aliases.insert(local, b);
                        }
                    } else if m == "os" && nm == "remove" {
                        ctx.os_aliases.insert(local, "remove".to_string());
                    } else if m == "nyx_ai" {
                        bind_nyx_ai_from(ctx, nm, &local)
                            .map_err(|e| format!("line {}: {}", line, e))?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn param_default_name(p: &Param) -> bool {
    matches!(
        p.kind,
        ParamKind::Normal | ParamKind::PositionalOnly | ParamKind::KeywordOnly
    )
}

impl<'a> Lowerer<'a> {
    fn new(file: &'a SourceFile, ctx: LowerCtx, func: Func) -> Self {
        Lowerer {
            file,
            ctx,
            func,
            cur: None,
            defs: HashMap::new(),
            loops: Vec::new(),
            gensym: 0,
            errors: Vec::new(),
        }
    }

    fn err(&mut self, span: Span, msg: &str) {
        self.errors
            .push(format!("line {}: {}", line_of(self.file, span), msg));
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.gensym += 1;
        format!("__{}{}", prefix, self.gensym)
    }

    fn emit(&mut self, kind: InstKind) -> ValueId {
        let b = self.cur.expect("emit in terminated block");
        let v = self.func.add_inst(b, kind);
        // For expression results, mark ty Undef; literals already set by add_inst.
        v
    }

    fn emit_named(&mut self, kind: InstKind, name: &str) -> ValueId {
        let v = self.emit(kind);
        self.func.values[v].debug_name = Some(name.to_string());
        v
    }

    fn new_block(&mut self, label: &str) -> BlockId {
        self.func.new_block(label)
    }

    fn goto(&mut self, target: BlockId) {
        let b = self.cur.expect("goto in terminated block");
        self.func.blocks[b].term = Term::Goto(target);
        self.cur = None;
    }

    fn set_term(&mut self, term: Term) {
        let b = self.cur.expect("term in terminated block");
        self.func.blocks[b].term = term;
        self.cur = None;
    }

    fn add_phi_operand(&mut self, phi: ValueId, pred: BlockId, val: ValueId) {
        match self.func.insts.get_mut(&phi) {
            Some(InstKind::Phi(ops)) => ops.push((pred, val)),
            _ => panic!("add_phi_operand on non-phi"),
        }
    }

    fn new_phi(&mut self, block: BlockId) -> ValueId {
        self.func.add_inst(block, InstKind::Phi(Vec::new()))
    }

    fn undef(&mut self) -> ValueId {
        self.emit(InstKind::Undef)
    }

    fn get_def(&mut self, name: &str, span: Span) -> Option<ValueId> {
        if self.ctx.globals.contains(name) {
            let v = self.emit(InstKind::LoadGlobal {
                name: name.to_string(),
            });
            self.func.values[v].debug_name = Some(name.to_string());
            return Some(v);
        }
        if let Some(v) = self.defs.get(name) {
            return Some(*v);
        }
        None
    }

    fn set_def(&mut self, name: &str, val: ValueId) {
        if self.ctx.globals.contains(name) {
            self.emit(InstKind::StoreGlobal {
                name: name.to_string(),
                val,
            });
        } else {
            self.defs.insert(name.to_string(), val);
        }
    }

    fn finish(mut self) -> Result<Func, String> {
        if self.errors.is_empty() {
            Ok(self.func)
        } else {
            Err(self.errors.join("\n"))
        }
    }

    // ------------------------------------------------------------------
    // Statements
    // ------------------------------------------------------------------

    fn lower_stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if self.cur.is_none() {
                break;
            }
            self.lower_stmt(s);
        }
    }

    fn lower_stmt(&mut self, s: &Stmt) {
        if self.cur.is_none() {
            return;
        }
        match &s.kind {
            StmtKind::Pass => {}
            StmtKind::Expr(e) => {
                // Literal docstrings are no-ops.
                if !matches!(e.kind, ExprKind::Str(_)) {
                    let _ = self.lower_expr(e);
                }
            }
            StmtKind::Assign { targets, value } => {
                let v = self.lower_expr(value);
                for t in targets {
                    self.assign_target(t, v, s.span);
                }
            }
            StmtKind::AnnAssign { target, value, .. } => {
                if let Some(v) = value {
                    let val = self.lower_expr(v);
                    self.assign_target(target, val, s.span);
                }
            }
            StmtKind::AugAssign { target, op, value } => {
                self.lower_augassign(target, *op, value, s.span);
            }
            StmtKind::If { cond, body, orelse } => {
                let c = self.lower_cond(cond);
                self.lower_if(c, body, orelse);
            }
            StmtKind::While { cond, body, orelse } => {
                if !orelse.is_empty() {
                    self.err(s.span, "while/else is not supported by native AOT");
                    return;
                }
                self.lower_while(cond, body);
            }
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async,
            } => {
                if *is_async {
                    self.err(s.span, "async for is not supported by native AOT");
                    return;
                }
                if !orelse.is_empty() {
                    self.err(s.span, "for/else is not supported by native AOT");
                    return;
                }
                self.lower_for(target, iter, body, s.span);
            }
            StmtKind::FunctionDef { .. } => {
                // Nested functions are not part of the AOT subset.
                self.err(
                    s.span,
                    "nested function definitions are not supported by native AOT",
                );
            }
            StmtKind::ClassDef { .. } => {
                self.err(
                    s.span,
                    "nested class definitions are not supported by native AOT",
                );
            }
            StmtKind::Return(v) => {
                let val = match v {
                    Some(e) => self.lower_expr(e),
                    None => self.emit(InstKind::ConstNone),
                };
                self.set_term(Term::Return(Some(val)));
            }
            StmtKind::Break => {
                if self.loops.is_empty() {
                    self.err(s.span, "break outside loop");
                    return;
                }
                let b = self.cur.unwrap();
                let lc = self.loops.last().unwrap().clone();
                // Exit phi operands from this break block.
                let names: Vec<String> = lc.exit_phis.keys().cloned().collect();
                let mut vals = HashMap::new();
                for n in names {
                    let v = match self.get_def(&n, s.span) {
                        Some(v) => v,
                        None => self.undef(),
                    };
                    vals.insert(n.clone(), v);
                }
                let phi = lc.exit_phis.clone();
                for (n, v) in vals {
                    if let Some(&p) = phi.get(&n) {
                        self.add_phi_operand(p, b, v);
                    }
                }
                self.func.blocks[b].term = Term::Goto(lc.exit);
                self.cur = None;
            }
            StmtKind::Continue => {
                if self.loops.is_empty() {
                    self.err(s.span, "continue outside loop");
                    return;
                }
                let b = self.cur.unwrap();
                let lc = self.loops.last().unwrap().clone();
                let mut ops: Vec<(ValueId, ValueId)> = Vec::new();
                // Header user-variable phis.
                for (name, phi) in &lc.header_phis {
                    let v = if lc.is_iter && *name == lc.target_name {
                        self.defs.get(name).copied().unwrap_or_else(|| self.undef())
                    } else {
                        self.get_def(name, s.span).unwrap_or_else(|| self.undef())
                    };
                    ops.push((*phi, v));
                }
                // Internal induction/index phi.
                if let Some(iv) = lc.iv_phi {
                    let step = lc.step.expect("range step");
                    let nxt = self.emit(InstKind::Bin {
                        op: BinOp::Add,
                        a: iv,
                        b: step,
                    });
                    ops.push((iv, nxt));
                }
                if let Some(ix) = lc.idx_phi {
                    let one = self.emit(InstKind::ConstInt(1));
                    let nxt = self.emit(InstKind::Bin {
                        op: BinOp::Add,
                        a: ix,
                        b: one,
                    });
                    ops.push((ix, nxt));
                }
                for (phi, v) in ops {
                    self.add_phi_operand(phi, b, v);
                }
                self.func.blocks[b].term = Term::Goto(lc.header);
                self.cur = None;
            }
            StmtKind::Del(targets) => {
                for t in targets {
                    self.lower_del(t, s.span);
                }
            }
            StmtKind::Import(names) => {
                for (module, alias) in names {
                    let local = alias
                        .clone()
                        .unwrap_or_else(|| module.split('.').next().unwrap_or(module).to_string());
                    if module == "time" || module == "os" {
                        self.ctx.modules.insert(local, module.clone());
                    } else if module == "nyx_ai" {
                        self.ctx.ai_modules.insert(local);
                    } else if module.starts_with("nyx_ai.") {
                        self.err(
                            s.span,
                            &format!(
                                "import '{}' is not supported by native AOT (only the nyx_ai root tensor API is available in AOT-compiled code)",
                                module
                            ),
                        );
                    } else {
                        self.err(
                            s.span,
                            &format!("import '{}' is not supported by native AOT", module),
                        );
                    }
                }
            }
            StmtKind::ImportFrom {
                module,
                names,
                level,
            } => {
                if *level != 0 {
                    self.err(s.span, "relative imports are not supported by native AOT");
                    return;
                }
                for (name, alias) in names {
                    let local = alias.clone().unwrap_or_else(|| name.clone());
                    if module == "nyx_ai" {
                        if let Err(msg) = bind_nyx_ai_from(&mut self.ctx, name, &local) {
                            self.err(s.span, &msg);
                        }
                    } else if module.starts_with("nyx_ai.") {
                        self.err(
                            s.span,
                            &format!(
                                "from {} import {} is not supported by native AOT (only the nyx_ai root tensor API is available in AOT-compiled code)",
                                module, name
                            ),
                        );
                    } else if module == "time" {
                        if let Some(b) = parse_time_builtin(name) {
                            self.ctx.time_aliases.insert(local, b);
                        } else {
                            self.err(
                                s.span,
                                &format!("time.{} is not supported by native AOT", name),
                            );
                        }
                    } else if module == "os" && name == "remove" {
                        self.ctx.os_aliases.insert(local, "remove".to_string());
                    } else {
                        self.err(
                            s.span,
                            &format!(
                                "from {} import {} is not supported by native AOT",
                                module, name
                            ),
                        );
                    }
                }
            }
            StmtKind::Global(names) => {
                for n in names {
                    self.ctx.globals.insert(n.clone());
                    self.defs.remove(n);
                }
            }
            StmtKind::Nonlocal(_) => {
                self.err(s.span, "nonlocal is not supported by native AOT");
            }
            StmtKind::Assert { test, msg } => {
                let c = self.lower_cond(test);
                let ok_b = self.new_block("assert_ok");
                let fail_b = self.new_block("assert_fail");
                self.set_term(Term::Branch {
                    cond: c,
                    then_b: ok_b,
                    else_b: fail_b,
                });
                self.cur = Some(fail_b);
                let m = match msg {
                    Some(e) => {
                        let s = self.lower_expr(e);
                        self.emit(InstKind::Builtin {
                            kind: Builtin::StrCast,
                            args: vec![s],
                        })
                    }
                    None => self.emit(InstKind::ConstStr("assertion failed".to_string())),
                };
                self.emit(InstKind::Builtin {
                    kind: Builtin::Raise,
                    args: vec![m],
                });
                self.set_term(Term::Unreachable);
                self.cur = Some(ok_b);
            }
            _ => {
                self.err(s.span, "this statement is not supported by native AOT");
            }
        }
    }

    fn lower_cond(&mut self, e: &Expr) -> ValueId {
        let v = self.lower_expr(e);
        // Reuse bool operands directly; otherwise emit Truthy.
        if matches!(self.func.ty(v), Ty::Bool) {
            v
        } else if matches!(
            self.func.inst_opt(v),
            Some(InstKind::Cmp { .. } | InstKind::Truthy { .. } | InstKind::ConstBool(_))
        ) {
            v
        } else {
            self.emit(InstKind::Truthy { val: v })
        }
    }

    fn assign_target(&mut self, t: &Expr, v: ValueId, span: Span) {
        match &t.kind {
            ExprKind::Name(n) => {
                self.set_def(n, v);
            }
            ExprKind::Subscript(obj, key) => {
                let o = self.lower_expr(obj);
                let k = self.lower_expr(key);
                self.emit(InstKind::SetItem {
                    obj: o,
                    key: k,
                    val: v,
                });
            }
            ExprKind::Attribute(obj, name) => {
                let o = self.lower_expr(obj);
                self.emit(InstKind::SetAttr {
                    obj: o,
                    name: name.clone(),
                    val: v,
                });
            }
            ExprKind::Tuple(items) | ExprKind::List(items) => {
                // Unpack a list/tuple value by index.
                for (i, item) in items.iter().enumerate() {
                    let idx = self.emit(InstKind::ConstInt(i as i64));
                    let val = self.emit(InstKind::GetItem { obj: v, key: idx });
                    self.assign_target(item, val, span);
                }
            }
            _ => self.err(span, "unsupported assignment target in native AOT"),
        }
    }

    fn lower_augassign(&mut self, target: &Expr, op: AstBinOp, value: &Expr, span: Span) {
        if matches!(op, AstBinOp::MatMul) {
            // `a @= b` is `a = a @ b` (nyx_ai matmul on tensors).
            match &target.kind {
                ExprKind::Name(n) => {
                    let old = self.get_def(n, span).unwrap_or_else(|| self.undef());
                    let rhs = self.lower_expr(value);
                    let res = self.emit(InstKind::AiCall {
                        name: "matmul".to_string(),
                        args: vec![old, rhs],
                        kwargs: Vec::new(),
                    });
                    self.set_def(n, res);
                }
                ExprKind::Subscript(obj, key) => {
                    let o = self.lower_expr(obj);
                    let k = self.lower_expr(key);
                    let old = self.emit(InstKind::GetItem { obj: o, key: k });
                    let rhs = self.lower_expr(value);
                    let res = self.emit(InstKind::AiCall {
                        name: "matmul".to_string(),
                        args: vec![old, rhs],
                        kwargs: Vec::new(),
                    });
                    self.emit(InstKind::SetItem {
                        obj: o,
                        key: k,
                        val: res,
                    });
                }
                ExprKind::Attribute(obj, name) => {
                    let o = self.lower_expr(obj);
                    let old = self.emit(InstKind::GetAttr {
                        obj: o,
                        name: name.clone(),
                    });
                    let rhs = self.lower_expr(value);
                    let res = self.emit(InstKind::AiCall {
                        name: "matmul".to_string(),
                        args: vec![old, rhs],
                        kwargs: Vec::new(),
                    });
                    self.emit(InstKind::SetAttr {
                        obj: o,
                        name: name.clone(),
                        val: res,
                    });
                }
                _ => self.err(span, "unsupported augmented assignment target"),
            }
            return;
        }
        let ir_op = match op {
            AstBinOp::Add => BinOp::Add,
            AstBinOp::Sub => BinOp::Sub,
            AstBinOp::Mul => BinOp::Mul,
            AstBinOp::Div => BinOp::Div,
            AstBinOp::FloorDiv => BinOp::FloorDiv,
            AstBinOp::Mod => BinOp::Mod,
            AstBinOp::Pow => BinOp::Pow,
            AstBinOp::LShift => BinOp::LShift,
            AstBinOp::RShift => BinOp::RShift,
            AstBinOp::BitOr => BinOp::BitOr,
            AstBinOp::BitXor => BinOp::BitXor,
            AstBinOp::BitAnd => BinOp::BitAnd,
            AstBinOp::MatMul => unreachable!(),
        };
        match &target.kind {
            ExprKind::Name(n) => {
                let old = self.get_def(n, span).unwrap_or_else(|| self.undef());
                let rhs = self.lower_expr(value);
                let res = self.emit(InstKind::Bin {
                    op: ir_op,
                    a: old,
                    b: rhs,
                });
                self.set_def(n, res);
            }
            ExprKind::Subscript(obj, key) => {
                let o = self.lower_expr(obj);
                let k = self.lower_expr(key);
                let old = self.emit(InstKind::GetItem { obj: o, key: k });
                let rhs = self.lower_expr(value);
                let res = self.emit(InstKind::Bin {
                    op: ir_op,
                    a: old,
                    b: rhs,
                });
                self.emit(InstKind::SetItem {
                    obj: o,
                    key: k,
                    val: res,
                });
            }
            ExprKind::Attribute(obj, name) => {
                let o = self.lower_expr(obj);
                let old = self.emit(InstKind::GetAttr {
                    obj: o,
                    name: name.clone(),
                });
                let rhs = self.lower_expr(value);
                let res = self.emit(InstKind::Bin {
                    op: ir_op,
                    a: old,
                    b: rhs,
                });
                self.emit(InstKind::SetAttr {
                    obj: o,
                    name: name.clone(),
                    val: res,
                });
            }
            _ => self.err(span, "unsupported augmented assignment target"),
        }
    }

    fn lower_del(&mut self, t: &Expr, span: Span) {
        match &t.kind {
            ExprKind::Subscript(obj, key) => {
                let o = self.lower_expr(obj);
                let k = self.lower_expr(key);
                self.emit(InstKind::DelItem { obj: o, key: k });
            }
            _ => self.err(span, "only `del container[key]` is supported by native AOT"),
        }
    }

    // ------------------------------------------------------------------
    // Structured control flow
    // ------------------------------------------------------------------

    fn lower_if(&mut self, cond: ValueId, body: &[Stmt], orelse: &[Stmt]) {
        let then_b = self.new_block("then");
        let else_b = self.new_block("else");
        let merge_b = self.new_block("merge");
        self.set_term(Term::Branch {
            cond,
            then_b,
            else_b,
        });
        let base_defs = self.defs.clone();

        self.cur = Some(then_b);
        self.defs = base_defs.clone();
        self.lower_stmts(body);
        let then_live = self.cur;
        let then_defs = self.defs.clone();

        self.cur = Some(else_b);
        self.defs = base_defs.clone();
        self.lower_stmts(orelse);
        let else_live = self.cur;
        let else_defs = self.defs.clone();

        if let Some(tb) = then_live {
            self.cur = Some(tb);
            self.goto(merge_b);
        }
        if let Some(eb) = else_live {
            self.cur = Some(eb);
            self.goto(merge_b);
        }

        // Build merged defs / phis.
        self.cur = Some(merge_b);
        match (then_live, else_live) {
            (None, None) => {
                self.defs = then_defs;
            }
            (Some(tb), None) => {
                self.defs = then_defs;
                let _ = tb;
            }
            (None, Some(_)) => {
                self.defs = else_defs;
            }
            (Some(tb), Some(eb)) => {
                let mut merged = base_defs.clone();
                let mut names: Vec<String> =
                    then_defs.keys().chain(else_defs.keys()).cloned().collect();
                names.sort();
                names.dedup();
                for n in names {
                    let tv = then_defs.get(&n).copied();
                    let ev = else_defs.get(&n).copied();
                    match (tv, ev) {
                        (Some(a), Some(b)) if a == b => {
                            merged.insert(n, a);
                        }
                        (Some(a), Some(b)) => {
                            let phi = self.new_phi(merge_b);
                            self.add_phi_operand(phi, tb, a);
                            self.add_phi_operand(phi, eb, b);
                            merged.insert(n, phi);
                        }
                        (Some(a), None) => {
                            // Variable assigned only in then; else path needs undef.
                            let u = self.func.add_inst(else_b, InstKind::Undef);
                            // Insert before terminator conceptually; value is SSA and
                            // defined in else_b which dominates edge else->merge.
                            let phi = self.new_phi(merge_b);
                            self.add_phi_operand(phi, tb, a);
                            self.add_phi_operand(phi, eb, u);
                            merged.insert(n, phi);
                        }
                        (None, Some(b)) => {
                            let u = self.func.add_inst(then_b, InstKind::Undef);
                            let phi = self.new_phi(merge_b);
                            self.add_phi_operand(phi, tb, u);
                            self.add_phi_operand(phi, eb, b);
                            merged.insert(n, phi);
                        }
                        (None, None) => {}
                    }
                }
                self.defs = merged;
            }
        }
    }

    fn create_exit_phis(
        &mut self,
        exit: BlockId,
        vars: &[String],
        normal_pred: BlockId,
        header_phis: &HashMap<String, ValueId>,
    ) -> HashMap<String, ValueId> {
        let mut exit_phis = HashMap::new();
        for n in vars {
            let phi = self.new_phi(exit);
            if let Some(&hv) = header_phis.get(n) {
                self.add_phi_operand(phi, normal_pred, hv);
            } else {
                // e.g. an internal var not in header phis: use undef
                let u = self.func.add_inst(exit, InstKind::Undef);
                // An undef defined in exit itself isn't a valid operand from pred;
                // create it in pred instead.
                // (Not reached for user vars which always have header phis.)
                let _ = u;
                let u2 = self.func.add_inst(normal_pred, InstKind::Undef);
                self.add_phi_operand(phi, normal_pred, u2);
            }
            exit_phis.insert(n.clone(), phi);
        }
        exit_phis
    }

    fn init_loop_vars(
        &mut self,
        header: BlockId,
        vars: &HashSet<String>,
        span: Span,
    ) -> (HashMap<String, ValueId>, HashMap<ValueId, ValueId>) {
        let mut names: Vec<String> = vars.iter().cloned().collect();
        names.sort();
        let mut phis = HashMap::new();
        let mut init = HashMap::new();
        for n in names {
            let phi = self.new_phi(header);
            let init_v = if self.ctx.globals.contains(&n) {
                self.emit(InstKind::LoadGlobal { name: n.clone() })
            } else if let Some(v) = self.defs.get(&n) {
                *v
            } else {
                // Placeholder undefined value defined in the preheader block.
                // It will be unified by type inference with real values.
                let pred = self.cur.expect("preheader live");
                self.func.add_inst(pred, InstKind::Undef)
            };
            init.insert(phi, init_v);
            phis.insert(n.clone(), phi);
        }
        let _ = span;
        (phis, init)
    }

    fn lower_while(&mut self, cond: &Expr, body: &[Stmt]) {
        let preheader = self.cur.unwrap();
        let outer_defs = self.defs.clone();
        let assigned = assigned_names(body);
        let mut vars: Vec<String> = assigned.iter().cloned().collect();
        vars.sort();

        let header = self.new_block("while_hdr");
        let cond_b = self.new_block("while_cond");
        let body_b = self.new_block("while_body");
        let exit = self.new_block("while_exit");

        self.goto(header);
        // Reset current for header value creation (phis are instructions in header).
        let (header_phis, init) = {
            // init values must be defined in preheader (before goto), so build
            // phis directly while `cur` still points at preheader for undefs.
            self.cur = Some(preheader);
            let (hp, mut init) = self.init_loop_vars(header, &assigned, sp());
            // Fix: init_loop_vars puts phis in header via new_phi, and creates
            // undefs in preheader via self.func.add_inst(pred, ..). Good.
            self.cur = None;
            // Add init operands to header phis.
            for (n, phi) in &hp {
                let iv = *init.get(phi).unwrap();
                self.add_phi_operand(*phi, preheader, iv);
                let _ = n;
            }
            (hp, init)
        };
        // Header jumps to condition block.
        self.func.blocks[header].term = Term::Goto(cond_b);

        // Condition block evaluates cond using header phi values.
        self.cur = Some(cond_b);
        self.defs = outer_defs.clone();
        self.defs.extend(header_phis.clone());
        let c = self.lower_cond(cond);
        self.set_term(Term::Branch {
            cond: c,
            then_b: body_b,
            else_b: exit,
        });

        // Exit phis.
        let exit_phis = self.create_exit_phis(exit, &vars, cond_b, &header_phis);
        // Normal exit edge cond_b->exit carries header phi values (already added).

        // Register loop metadata.
        let meta_idx = self.func.loops.len();
        self.func.loops.push(LoopMeta {
            header,
            exit,
            parent: None,
            kind: LoopKind::While,
            phis: header_phis.iter().map(|(n, v)| (n.clone(), *v)).collect(),
            init,
            backedge: HashMap::new(),
            range_iv: None,
            cond_block: cond_b,
            iterable: None,
            blocks: Vec::new(),
            barrier: false,
            trip_count: None,
        });

        self.loops.push(LoopCtx {
            header,
            exit,
            cond_block: cond_b,
            kind: LoopKind::While,
            header_phis: header_phis.clone(),
            exit_phis: exit_phis.clone(),
            iv_phi: None,
            idx_phi: None,
            step: None,
            meta_idx,
            target_name: String::new(),
            is_iter: false,
        });

        // Body.
        self.cur = Some(body_b);
        self.defs = outer_defs.clone();
        self.defs.extend(header_phis.clone());
        self.lower_stmts(body);
        if let Some(b) = self.cur {
            // Normal fallthrough backedge.
            let mut ops: Vec<(ValueId, ValueId)> = Vec::new();
            let mut back_map: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
            for (name, phi) in &header_phis {
                let v = self.get_def(name, sp()).unwrap_or_else(|| self.undef());
                ops.push((*phi, v));
                back_map.entry(*phi).or_default().push(v);
            }
            for (phi, v) in ops {
                self.add_phi_operand(phi, b, v);
            }
            self.func.loops[meta_idx].backedge = back_map;
            self.func.blocks[b].term = Term::Goto(header);
            self.cur = None;
        }
        // Record backedge blocks discovered from phi operands later in analysis.
        let _ = &self.func.loops[meta_idx].backedge;
        self.loops.pop();

        // After loop, defs come from exit phis (if any break/normal edges).
        self.cur = Some(exit);
        let mut d = outer_defs;
        for (n, phi) in &exit_phis {
            d.insert(n.clone(), *phi);
        }
        self.defs = d;
    }

    fn lower_for(&mut self, target: &Expr, iter: &Expr, body: &[Stmt], span: Span) {
        let var_name = match &target.kind {
            ExprKind::Name(n) => n.clone(),
            _ => {
                self.err(span, "only a simple name is supported as a for-loop target");
                return;
            }
        };
        // range(...) is lowered to an induction loop.
        if let ExprKind::Call { func, args, .. } = &iter.kind {
            if let ExprKind::Name(fname) = &func.kind {
                if fname == "range" {
                    if args
                        .iter()
                        .any(|a| a.starred || a.double_starred || a.name.is_some())
                    {
                        self.err(span, "keyword/starred range arguments are not supported");
                        return;
                    }
                    if args.is_empty() || args.len() > 3 {
                        self.err(span, "range() expects 1 to 3 arguments");
                        return;
                    }
                    let mut vals = Vec::new();
                    for a in args {
                        vals.push(self.lower_expr(&a.value));
                    }
                    let (start, end, step) = match vals.len() {
                        1 => {
                            let z = self.emit(InstKind::ConstInt(0));
                            let one = self.emit(InstKind::ConstInt(1));
                            (z, vals[0], one)
                        }
                        2 => {
                            let one = self.emit(InstKind::ConstInt(1));
                            (vals[0], vals[1], one)
                        }
                        _ => (vals[0], vals[1], vals[2]),
                    };
                    self.lower_range_loop(&var_name, start, end, step, body);
                    return;
                }
            }
        }
        // List and string iteration.
        let it = self.lower_expr(iter);
        self.lower_iter_loop(&var_name, it, body);
    }

    fn lower_range_loop(
        &mut self,
        var_name: &str,
        start: ValueId,
        end: ValueId,
        step: ValueId,
        body: &[Stmt],
    ) {
        let preheader = self.cur.unwrap();
        let outer_defs = self.defs.clone();
        let mut assigned = assigned_names(body);
        assigned.insert(var_name.to_string());
        let mut vars: Vec<String> = assigned.iter().cloned().collect();
        vars.sort();

        let header = self.new_block("for_hdr");
        let body_b = self.new_block("for_body");
        let exit = self.new_block("for_exit");

        // Create iv phi in header and init operand from preheader.
        let iv_phi = self.new_phi(header);
        self.add_phi_operand(iv_phi, preheader, start);

        // User variable phis (including the loop target).
        let mut header_phis = HashMap::new();
        let mut init_map = HashMap::new();
        init_map.insert(iv_phi, start);
        for n in &vars {
            let phi = self.new_phi(header);
            // Init from current def, or a typed undef placed in preheader.
            let init_v = if self.ctx.globals.contains(n) {
                self.cur = Some(preheader);
                let v = self.emit(InstKind::LoadGlobal { name: n.clone() });
                v
            } else if let Some(v) = self.defs.get(n) {
                *v
            } else {
                self.func.add_inst(preheader, InstKind::Undef)
            };
            self.add_phi_operand(phi, preheader, init_v);
            init_map.insert(phi, init_v);
            header_phis.insert(n.clone(), phi);
        }

        // Preheader falls through into the loop header.
        self.func.blocks[preheader].term = Term::Goto(header);

        // Condition in header.
        self.cur = Some(header);
        self.defs = outer_defs.clone();
        self.defs.extend(header_phis.clone());
        let cond = self.emit(InstKind::Builtin {
            kind: Builtin::RangeCond,
            args: vec![iv_phi, end, step],
        });
        self.set_term(Term::Branch {
            cond,
            then_b: body_b,
            else_b: exit,
        });

        // Exit phis.
        let exit_phis = self.create_exit_phis(exit, &vars, header, &header_phis);

        let meta_idx = self.func.loops.len();
        self.func.loops.push(LoopMeta {
            header,
            exit,
            parent: None,
            kind: LoopKind::Range,
            phis: header_phis.iter().map(|(n, v)| (n.clone(), *v)).collect(),
            init: init_map,
            backedge: HashMap::new(),
            range_iv: Some((start, end, step, iv_phi)),
            cond_block: header,
            iterable: None,
            blocks: Vec::new(),
            barrier: false,
            trip_count: None,
        });

        self.loops.push(LoopCtx {
            header,
            exit,
            cond_block: header,
            kind: LoopKind::Range,
            header_phis: header_phis.clone(),
            exit_phis: exit_phis.clone(),
            iv_phi: Some(iv_phi),
            idx_phi: None,
            step: Some(step),
            meta_idx,
            target_name: var_name.to_string(),
            is_iter: false,
        });

        // Body: loop target takes the induction value at the start of the body.
        self.cur = Some(body_b);
        self.defs = outer_defs.clone();
        self.defs.extend(header_phis.clone());
        self.defs.insert(var_name.to_string(), iv_phi);
        // Also record current defs back into header? No: header_phis for target
        // carries previous body value only for loop exit.
        self.lower_stmts(body);
        if let Some(b) = self.cur {
            let mut ops: Vec<(ValueId, ValueId)> = Vec::new();
            let mut back: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
            for (name, phi) in &header_phis {
                let v = self.get_def(name, sp()).unwrap_or_else(|| self.undef());
                ops.push((*phi, v));
                back.entry(*phi).or_default().push(v);
            }
            let nxt = self.emit(InstKind::Bin {
                op: BinOp::Add,
                a: iv_phi,
                b: step,
            });
            ops.push((iv_phi, nxt));
            back.entry(iv_phi).or_default().push(nxt);
            for (phi, v) in ops {
                self.add_phi_operand(phi, b, v);
            }
            self.func.loops[meta_idx].backedge = back;
            self.func.blocks[b].term = Term::Goto(header);
            self.cur = None;
        }
        // Collect other backedges from continue statements: derived from phi
        // operands during analysis (we keep the map for direct latches only).
        self.loops.pop();

        self.cur = Some(exit);
        let mut d = outer_defs;
        for (n, phi) in &exit_phis {
            d.insert(n.clone(), *phi);
        }
        self.defs = d;
    }

    fn lower_iter_loop(&mut self, var_name: &str, iterable: ValueId, body: &[Stmt]) {
        let preheader = self.cur.unwrap();
        let outer_defs = self.defs.clone();
        let mut assigned = assigned_names(body);
        assigned.insert(var_name.to_string());
        let mut vars: Vec<String> = assigned.iter().cloned().collect();
        vars.sort();

        let header = self.new_block("iter_hdr");
        let body_b = self.new_block("iter_body");
        let exit = self.new_block("iter_exit");

        // Determine iteration bounds. We emit both Len and StrBytesLen lazily
        // based on type; use a dedicated helper selection in codegen: Len works
        // for list; for strings the byte length builtin is used.  The iterable's
        // inferred type is not known yet, so emit a special generic `Len` for
        // list and `StrBytesLen` only if AST was a str expression?  Use GetItem
        // style iteration with a runtime helper `IterLen` chosen in codegen by rep.
        let zero = self.emit(InstKind::ConstInt(0));
        let lenv = self.emit(InstKind::Builtin {
            kind: Builtin::Len,
            args: vec![iterable],
        });
        // For strings, Len must mean byte length here. We encode that by using a
        // separate builtin selected in the optimisation pass based on rep (see
        // `fix_str_iteration_lens`).
        let idx_phi = self.new_phi(header);
        self.add_phi_operand(idx_phi, preheader, zero);

        let mut header_phis = HashMap::new();
        let mut init_map = HashMap::new();
        init_map.insert(idx_phi, zero);
        for n in &vars {
            let phi = self.new_phi(header);
            let init_v = if self.ctx.globals.contains(n) {
                self.cur = Some(preheader);
                self.emit(InstKind::LoadGlobal { name: n.clone() })
            } else if let Some(v) = self.defs.get(n) {
                *v
            } else {
                self.func.add_inst(preheader, InstKind::Undef)
            };
            self.add_phi_operand(phi, preheader, init_v);
            init_map.insert(phi, init_v);
            header_phis.insert(n.clone(), phi);
        }

        // Preheader falls through into the loop header.
        self.func.blocks[preheader].term = Term::Goto(header);

        // Condition: idx < len (or byte length for str; codegen/rep pass
        // converts the Len builtin to StrBytesLen when its argument is a Str).
        self.cur = Some(header);
        let cond = self.emit(InstKind::Cmp {
            op: CmpOp::Lt,
            a: idx_phi,
            b: lenv,
        });
        self.set_term(Term::Branch {
            cond,
            then_b: body_b,
            else_b: exit,
        });

        let exit_phis = self.create_exit_phis(exit, &vars, header, &header_phis);

        let meta_idx = self.func.loops.len();
        self.func.loops.push(LoopMeta {
            header,
            exit,
            parent: None,
            kind: LoopKind::ListIter, // updated to StrIter based on iterable rep
            phis: header_phis.iter().map(|(n, v)| (n.clone(), *v)).collect(),
            init: init_map,
            backedge: HashMap::new(),
            range_iv: None,
            cond_block: header,
            iterable: Some(iterable),
            blocks: Vec::new(),
            barrier: false,
            trip_count: None,
        });

        self.loops.push(LoopCtx {
            header,
            exit,
            cond_block: header,
            kind: LoopKind::ListIter,
            header_phis: header_phis.clone(),
            exit_phis: exit_phis.clone(),
            iv_phi: None,
            idx_phi: Some(idx_phi),
            step: None,
            meta_idx,
            target_name: var_name.to_string(),
            is_iter: true,
        });

        // Body: element value at the top of each iteration.
        self.cur = Some(body_b);
        self.defs = outer_defs.clone();
        self.defs.extend(header_phis.clone());
        // `ElemAt` is encoded as GetItem; for strings the rep pass / codegen
        // interprets GetItem on Str as a codepoint view at byte index. We need
        // a distinct builtin for stride: use GetItem (codegen handles str) and
        // a next-offset computation at the latch.
        let elem = self.emit(InstKind::Builtin {
            kind: Builtin::StrCharAt,
            args: vec![iterable, idx_phi],
        });
        // The optimization pass rewrites StrCharAt -> GetItem for lists.
        self.defs.insert(var_name.to_string(), elem);
        self.lower_stmts(body);
        if let Some(b) = self.cur {
            let mut ops: Vec<(ValueId, ValueId)> = Vec::new();
            let mut back: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
            for (name, phi) in &header_phis {
                // For the loop target, pass the element/body value; for others
                // current defs.
                let v = if name == var_name {
                    self.defs.get(name).copied().unwrap_or(elem)
                } else {
                    self.get_def(name, sp()).unwrap_or_else(|| self.undef())
                };
                ops.push((*phi, v));
                back.entry(*phi).or_default().push(v);
            }
            // Advance index: +1 for lists, next codepoint for strings.  The
            // codegen interprets `StrNext` on a non-str as +1 (the rep pass
            // rewrites it), so we emit StrNext here.
            let nxt = self.emit(InstKind::Builtin {
                kind: Builtin::StrNext,
                args: vec![iterable, idx_phi],
            });
            ops.push((idx_phi, nxt));
            back.entry(idx_phi).or_default().push(nxt);
            for (phi, v) in ops {
                self.add_phi_operand(phi, b, v);
            }
            self.func.loops[meta_idx].backedge = back;
            self.func.blocks[b].term = Term::Goto(header);
            self.cur = None;
        }
        self.loops.pop();

        self.cur = Some(exit);
        let mut d = outer_defs;
        for (n, phi) in &exit_phis {
            d.insert(n.clone(), *phi);
        }
        self.defs = d;
    }

    // ------------------------------------------------------------------
    // Expressions
    // ------------------------------------------------------------------

    fn lower_expr(&mut self, e: &Expr) -> ValueId {
        match &e.kind {
            ExprKind::Name(n) => {
                if let Some(v) = self.get_def(n, e.span) {
                    return v;
                }
                // Builtin constants are literals, but guard anyway.
                match n.as_str() {
                    "True" => return self.emit(InstKind::ConstBool(true)),
                    "False" => return self.emit(InstKind::ConstBool(false)),
                    "None" => return self.emit(InstKind::ConstNone),
                    _ => {}
                }
                if self.ctx.func_names.contains(n) || self.ctx.class_names.contains(n) {
                    self.err(
                        e.span,
                        &format!(
                            "using function/class '{}' as a value is not supported by native AOT",
                            n
                        ),
                    );
                } else if self.ctx.ai_aliases.contains_key(n) || self.ctx.ai_classes.contains_key(n)
                {
                    self.err(
                        e.span,
                        &format!(
                            "nyx_ai symbol '{}' used as a value is not supported by native AOT (call it directly)",
                            n
                        ),
                    );
                } else if self.ctx.modules.contains_key(n) || self.ctx.ai_modules.contains(n) {
                    self.err(
                        e.span,
                        &format!(
                            "module '{}' used as a value is not supported by native AOT",
                            n
                        ),
                    );
                } else {
                    self.err(
                        e.span,
                        &format!(
                            "name '{}' is not defined before use (or not supported by native AOT)",
                            n
                        ),
                    );
                }
                self.emit(InstKind::Undef)
            }
            ExprKind::Int(IntLit::Small(v)) => self.emit(InstKind::ConstInt(*v)),
            ExprKind::Int(IntLit::Large(s)) => {
                // Large literal text may still fit i64.
                if let Ok(v) = s.parse::<i64>() {
                    self.emit(InstKind::ConstInt(v))
                } else {
                    self.emit(InstKind::ConstBigInt(s.clone()))
                }
            }
            ExprKind::Float(f) => self.emit(InstKind::ConstFloat(*f)),
            ExprKind::Bool(b) => self.emit(InstKind::ConstBool(*b)),
            ExprKind::Str(s) => self.emit(InstKind::ConstStr(s.clone())),
            ExprKind::None => self.emit(InstKind::ConstNone),
            ExprKind::Ellipsis => {
                self.err(e.span, "Ellipsis is not supported by native AOT");
                self.emit(InstKind::ConstNone)
            }
            ExprKind::BinOp(op, a, b) => {
                if matches!(op, AstBinOp::MatMul) {
                    // `@` is nyx_ai matmul (tensor batched/2-D matrix product).
                    let av = self.lower_expr(a);
                    let bv = self.lower_expr(b);
                    return self.emit(InstKind::AiCall {
                        name: "matmul".to_string(),
                        args: vec![av, bv],
                        kwargs: Vec::new(),
                    });
                }
                let ir_op = match op {
                    AstBinOp::Add => BinOp::Add,
                    AstBinOp::Sub => BinOp::Sub,
                    AstBinOp::Mul => BinOp::Mul,
                    AstBinOp::Div => BinOp::Div,
                    AstBinOp::FloorDiv => BinOp::FloorDiv,
                    AstBinOp::Mod => BinOp::Mod,
                    AstBinOp::Pow => BinOp::Pow,
                    AstBinOp::LShift => BinOp::LShift,
                    AstBinOp::RShift => BinOp::RShift,
                    AstBinOp::BitOr => BinOp::BitOr,
                    AstBinOp::BitXor => BinOp::BitXor,
                    AstBinOp::BitAnd => BinOp::BitAnd,
                    AstBinOp::MatMul => unreachable!(),
                };
                let av = self.lower_expr(a);
                let bv = self.lower_expr(b);
                self.emit(InstKind::Bin {
                    op: ir_op,
                    a: av,
                    b: bv,
                })
            }
            ExprKind::UnaryOp(op, a) => {
                let ir_op = match op {
                    UnaryOp::Neg => UnOp::Neg,
                    UnaryOp::Pos => UnOp::Pos,
                    UnaryOp::Not => UnOp::Not,
                    UnaryOp::Invert => UnOp::Invert,
                };
                let av = self.lower_expr(a);
                self.emit(InstKind::Un { op: ir_op, a: av })
            }
            ExprKind::BoolOp(kind, items) => self.lower_boolop(*kind, items),
            ExprKind::Compare(left, ops) => self.lower_compare(left, ops, e.span),
            ExprKind::Call { func, args, .. } => self.lower_call(func, args, e.span),
            ExprKind::Attribute(obj, name) => {
                if let ExprKind::Name(mname) = &obj.kind {
                    if self.ctx.ai_modules.contains(mname) && !self.defs.contains_key(mname) {
                        self.err(
                            e.span,
                            &format!(
                                "nyx_ai.{} used as a value is not supported by native AOT (call it directly or import it with `from nyx_ai import ...`)",
                                name
                            ),
                        );
                        return self.emit(InstKind::Undef);
                    }
                }
                if let Some(cls) = self.ai_class_of_expr(obj) {
                    self.err(
                        e.span,
                        &format!(
                            "static method '{}.{}' used as a value is not supported by native AOT",
                            cls, name
                        ),
                    );
                    return self.emit(InstKind::Undef);
                }
                let o = self.lower_expr(obj);
                self.emit(InstKind::GetAttr {
                    obj: o,
                    name: name.clone(),
                })
            }
            ExprKind::Subscript(obj, key) => {
                let o = self.lower_expr(obj);
                let k = self.lower_expr(key);
                self.emit(InstKind::GetItem { obj: o, key: k })
            }
            ExprKind::IfExp(c, a, b) => {
                let cv = self.lower_cond(c);
                let then_b = self.new_block("ifexp_then");
                let else_b = self.new_block("ifexp_else");
                let merge_b = self.new_block("ifexp_merge");
                self.set_term(Term::Branch {
                    cond: cv,
                    then_b,
                    else_b,
                });
                self.cur = Some(then_b);
                let av = self.lower_expr(a);
                let tb = self.cur.unwrap();
                self.goto(merge_b);
                self.cur = Some(else_b);
                let bv = self.lower_expr(b);
                let eb = self.cur.unwrap();
                self.goto(merge_b);
                self.cur = Some(merge_b);
                let phi = self.new_phi(merge_b);
                self.add_phi_operand(phi, tb, av);
                self.add_phi_operand(phi, eb, bv);
                phi
            }
            ExprKind::List(items) => {
                let mut vals = Vec::new();
                for it in items {
                    vals.push(self.lower_expr(it));
                }
                self.emit(InstKind::MakeList { elems: vals })
            }
            ExprKind::Set(items) => {
                let mut vals = Vec::new();
                for it in items {
                    vals.push(self.lower_expr(it));
                }
                self.emit(InstKind::MakeSet { elems: vals })
            }
            ExprKind::Dict(pairs) => {
                let mut vals = Vec::new();
                for (k, v) in pairs {
                    if let Some(k) = k {
                        let kv = self.lower_expr(k);
                        let vv = self.lower_expr(v);
                        vals.push((kv, vv));
                    } else {
                        self.err(e.span, "dict unpacking (**) is not supported by native AOT");
                    }
                }
                self.emit(InstKind::MakeDict { pairs: vals })
            }
            ExprKind::ListComp(elt, comps) => self.lower_list_comp(elt, comps, e.span),
            ExprKind::GeneratorExp(elt, comps) => {
                // Materialise eagerly as a list; AOT has no generator frames.
                self.lower_list_comp(elt, comps, e.span)
            }
            ExprKind::SetComp(_, _) => {
                self.err(e.span, "set comprehensions are not supported by native AOT");
                self.emit(InstKind::Undef)
            }
            ExprKind::DictComp(_, _, _) => {
                self.err(
                    e.span,
                    "dict comprehensions are not supported by native AOT",
                );
                self.emit(InstKind::Undef)
            }
            ExprKind::Tuple(items) => {
                // Represent tuples as lists in the AOT subset (documented); they
                // are mostly used for small immutable records in tests.
                let mut vals = Vec::new();
                for it in items {
                    vals.push(self.lower_expr(it));
                }
                self.emit(InstKind::MakeList { elems: vals })
            }
            ExprKind::Lambda(_, _) => {
                self.err(e.span, "lambda is not supported by native AOT");
                self.emit(InstKind::Undef)
            }
            ExprKind::FString(parts) => {
                let mut acc: Option<ValueId> = None;
                for p in parts {
                    let piece = if let Some(t) = &p.text {
                        self.emit(InstKind::ConstStr(t.clone()))
                    } else if let Some(v) = &p.value {
                        let val = self.lower_expr(v);
                        let meth = match p.conversion {
                            Some('r') => Builtin::Repr,
                            _ => Builtin::StrCast,
                        };
                        self.emit(InstKind::Builtin {
                            kind: meth,
                            args: vec![val],
                        })
                    } else {
                        continue;
                    };
                    acc = Some(match acc {
                        None => piece,
                        Some(a) => self.emit(InstKind::Bin {
                            op: BinOp::Add,
                            a,
                            b: piece,
                        }),
                    });
                }
                acc.unwrap_or_else(|| self.emit(InstKind::ConstStr(String::new())))
            }
            ExprKind::NamedExpr(name, v) => {
                let val = self.lower_expr(v);
                self.set_def(name, val);
                val
            }
            ExprKind::Starred(_) => {
                self.err(
                    e.span,
                    "starred expressions are not supported by native AOT",
                );
                self.emit(InstKind::Undef)
            }
            ExprKind::Await(_) | ExprKind::Yield { .. } => {
                self.err(e.span, "async/await/yield are not supported by native AOT");
                self.emit(InstKind::Undef)
            }
            ExprKind::Slice { .. } => {
                self.err(e.span, "slicing is not supported by native AOT yet");
                self.emit(InstKind::Undef)
            }
            ExprKind::Complex(_, _) => {
                self.err(e.span, "complex numbers are not supported by native AOT");
                self.emit(InstKind::Undef)
            }
            ExprKind::Bytes(_) => {
                self.err(e.span, "bytes are not supported by native AOT");
                self.emit(InstKind::Undef)
            }
        }
    }

    fn lower_boolop(&mut self, kind: BoolOpKind, items: &[Expr]) -> ValueId {
        if items.len() == 1 {
            return self.lower_expr(&items[0]);
        }
        let first = self.lower_expr(&items[0]);
        let cond = self.emit(InstKind::Truthy { val: first });
        let short_b = self.new_block("bool_short");
        let eval_b = self.new_block("bool_eval");
        let merge_b = self.new_block("bool_merge");
        let (then_b, else_b) = match kind {
            BoolOpKind::And => (eval_b, short_b),
            BoolOpKind::Or => (short_b, eval_b),
        };
        self.set_term(Term::Branch {
            cond,
            then_b,
            else_b,
        });
        self.cur = Some(eval_b);
        let rest = self.lower_boolop(kind, &items[1..]);
        let eb = self.cur.unwrap();
        self.goto(merge_b);
        self.cur = Some(short_b);
        // short value is `first`; valid since first dominates both blocks.
        let sb = short_b;
        self.goto(merge_b);
        self.cur = Some(merge_b);
        let phi = self.new_phi(merge_b);
        self.add_phi_operand(phi, eb, rest);
        self.add_phi_operand(phi, sb, first);
        phi
    }

    fn lower_compare(&mut self, left: &Expr, ops: &[(AstCmpOp, Expr)], span: Span) -> ValueId {
        if ops.len() == 1 {
            let (op, right) = &ops[0];
            let a = self.lower_expr(left);
            let b = self.lower_expr(right);
            return self.lower_one_cmp(*op, a, b, span);
        }
        // Chained comparison: evaluate operands once, short-circuit.
        let mut operands = vec![self.lower_expr(left)];
        for (_, r) in ops {
            operands.push(self.lower_expr(r));
        }
        // Build right-to-left conjunction.
        let mut guard: Option<ValueId> = None;
        let mut res: Option<ValueId> = None;
        for i in (0..ops.len()).rev() {
            let c = self.lower_one_cmp(ops[i].0, operands[i], operands[i + 1], span);
            let this = match guard {
                None => c,
                Some(g) => {
                    // g && c via short-circuit blocks
                    let eval_b = self.new_block("cmp_eval");
                    let false_b = self.new_block("cmp_false");
                    let merge_b = self.new_block("cmp_merge");
                    self.set_term(Term::Branch {
                        cond: g,
                        then_b: eval_b,
                        else_b: false_b,
                    });
                    // false_b needs a false constant; create before terminator? It's fine in block.
                    self.cur = Some(eval_b);
                    let c2 = c;
                    self.goto(merge_b);
                    self.cur = Some(false_b);
                    let f = self.emit(InstKind::ConstBool(false));
                    self.goto(merge_b);
                    self.cur = Some(merge_b);
                    let phi = self.new_phi(merge_b);
                    self.add_phi_operand(phi, eval_b, c2);
                    self.add_phi_operand(phi, false_b, f);
                    phi
                }
            };
            guard = Some(this);
            res = Some(this);
        }
        res.unwrap()
    }

    fn lower_one_cmp(&mut self, op: AstCmpOp, a: ValueId, b: ValueId, span: Span) -> ValueId {
        match op {
            AstCmpOp::In => self.emit(InstKind::Builtin {
                kind: Builtin::Contains,
                args: vec![b, a],
            }),
            AstCmpOp::NotIn => {
                let v = self.emit(InstKind::Builtin {
                    kind: Builtin::Contains,
                    args: vec![b, a],
                });
                self.emit(InstKind::Un {
                    op: UnOp::Not,
                    a: v,
                })
            }
            AstCmpOp::Eq
            | AstCmpOp::NotEq
            | AstCmpOp::Lt
            | AstCmpOp::LtE
            | AstCmpOp::Gt
            | AstCmpOp::GtE
            | AstCmpOp::Is
            | AstCmpOp::IsNot => {
                let ir_op = match op {
                    AstCmpOp::Eq => CmpOp::Eq,
                    AstCmpOp::NotEq => CmpOp::NotEq,
                    AstCmpOp::Lt => CmpOp::Lt,
                    AstCmpOp::LtE => CmpOp::LtE,
                    AstCmpOp::Gt => CmpOp::Gt,
                    AstCmpOp::GtE => CmpOp::GtE,
                    AstCmpOp::Is => CmpOp::Is,
                    AstCmpOp::IsNot => CmpOp::IsNot,
                    _ => unreachable!(),
                };
                let _ = span;
                self.emit(InstKind::Cmp { op: ir_op, a, b })
            }
        }
    }

    fn lower_list_comp(&mut self, elt: &Expr, comps: &[Comprehension], span: Span) -> ValueId {
        if comps.is_empty() {
            self.err(span, "empty comprehension");
            return self.emit(InstKind::Undef);
        }
        // Save target names' previous defs to restore after the comprehension.
        let mut saved: Vec<(String, Option<ValueId>)> = Vec::new();
        let mut bound = HashSet::new();
        for c in comps {
            collect_target_names(&c.target, &mut bound);
        }
        for n in &bound {
            saved.push((n.clone(), self.defs.get(n).copied()));
        }
        let tmp = self.fresh("lc");
        let make_list = Expr {
            id: 0,
            span,
            kind: ExprKind::List(Vec::new()),
        };
        let assign = Stmt {
            id: 0,
            span,
            kind: StmtKind::Assign {
                targets: vec![Expr {
                    id: 0,
                    span,
                    kind: ExprKind::Name(tmp.clone()),
                }],
                value: make_list,
            },
        };
        let append = Expr {
            id: 0,
            span,
            kind: ExprKind::Call {
                func: Box::new(Expr {
                    id: 0,
                    span,
                    kind: ExprKind::Attribute(
                        Box::new(Expr {
                            id: 0,
                            span,
                            kind: ExprKind::Name(tmp.clone()),
                        }),
                        "append".to_string(),
                    ),
                }),
                args: vec![Arg {
                    value: elt.clone(),
                    name: None,
                    starred: false,
                    double_starred: false,
                }],
                capability: false,
            },
        };
        let mut body: Vec<Stmt> = vec![Stmt {
            id: 0,
            span,
            kind: StmtKind::Expr(append),
        }];
        for c in comps.iter().rev() {
            for cond in c.conditions.iter().rev() {
                body = vec![Stmt {
                    id: 0,
                    span,
                    kind: StmtKind::If {
                        cond: cond.clone(),
                        body,
                        orelse: Vec::new(),
                    },
                }];
            }
            body = vec![Stmt {
                id: 0,
                span,
                kind: StmtKind::For {
                    target: c.target.clone(),
                    iter: (*c.iter).clone(),
                    body,
                    orelse: Vec::new(),
                    is_async: false,
                },
            }];
        }
        self.lower_stmt(&assign);
        if self.cur.is_some() {
            for s in &body {
                self.lower_stmt(s);
            }
        }
        let res = self.get_def(&tmp, span).unwrap_or_else(|| self.undef());
        self.defs.remove(&tmp);
        for (n, old) in saved {
            match old {
                Some(v) => {
                    self.defs.insert(n, v);
                }
                None => {
                    self.defs.remove(&n);
                }
            }
        }
        res
    }

    /// Lower call arguments into positional and keyword values (left-to-right).
    /// Starred arguments are rejected by the caller.
    fn lower_call_args(&mut self, args: &[Arg]) -> (Vec<ValueId>, Vec<(String, ValueId)>) {
        let mut pos = Vec::new();
        let mut kw = Vec::new();
        for a in args {
            let v = self.lower_expr(&a.value);
            match &a.name {
                Some(k) => kw.push((k.clone(), v)),
                None => pos.push(v),
            }
        }
        (pos, kw)
    }

    fn emit_ai_call(&mut self, dispatch: &str, args: &[Arg]) -> ValueId {
        let (pos, kw) = self.lower_call_args(args);
        self.emit(InstKind::AiCall {
            name: dispatch.to_string(),
            args: pos,
            kwargs: kw,
        })
    }

    /// If `e` names the `nyx_ai.Tensor` class, return `Some("Tensor")`.
    fn ai_class_of_expr(&self, e: &Expr) -> Option<String> {
        match &e.kind {
            ExprKind::Name(n) => {
                if self.defs.contains_key(n) {
                    return None;
                }
                self.ctx.ai_classes.get(n).cloned()
            }
            ExprKind::Attribute(obj, attr) => {
                if attr == "Tensor" {
                    if let ExprKind::Name(m) = &obj.kind {
                        if self.ctx.ai_modules.contains(m) && !self.defs.contains_key(m) {
                            return Some("Tensor".to_string());
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn lower_call(&mut self, func: &Expr, args: &[Arg], span: Span) -> ValueId {
        if args.iter().any(|a| a.starred || a.double_starred) {
            self.err(
                span,
                "keyword/starred arguments are not supported by native AOT",
            );
            return self.emit(InstKind::Undef);
        }
        let has_kwargs = args.iter().any(|a| a.name.is_some());
        match &func.kind {
            ExprKind::Name(name) => {
                // nyx_ai symbols imported with `from nyx_ai import ...` are
                // shadowed by local definitions of the same name.
                if !self.defs.contains_key(name) {
                    if let Some(dispatch) = self.ctx.ai_aliases.get(name).cloned() {
                        return self.emit_ai_call(&dispatch, args);
                    }
                    if let Some(cls) = self.ctx.ai_classes.get(name).cloned() {
                        if cls == "Tensor" {
                            // `Tensor(...)` is the tensor constructor.
                            return self.emit_ai_call("Tensor", args);
                        }
                        self.err(span, &ai_unsupported_msg(&cls));
                        return self.emit(InstKind::Undef);
                    }
                }
                // time/os aliases imported with from-import
                if let Some(b) = self.ctx.time_aliases.get(name).cloned() {
                    if has_kwargs {
                        self.err(
                            span,
                            "keyword/starred arguments are not supported by native AOT",
                        );
                        return self.emit(InstKind::Undef);
                    }
                    if !args.is_empty() {
                        self.err(span, "time functions take no arguments");
                    }
                    return self.emit(InstKind::Builtin {
                        kind: b,
                        args: Vec::new(),
                    });
                }
                if self.ctx.os_aliases.contains_key(name) && name == "remove" {
                    if has_kwargs {
                        self.err(
                            span,
                            "keyword/starred arguments are not supported by native AOT",
                        );
                        return self.emit(InstKind::Undef);
                    }
                    if args.len() != 1 {
                        self.err(span, "os.remove takes one argument");
                    }
                    let a = args
                        .first()
                        .map(|a| self.lower_expr(&a.value))
                        .unwrap_or_else(|| self.emit(InstKind::ConstNone));
                    self.emit(InstKind::Builtin {
                        kind: Builtin::OsRemove,
                        args: vec![a],
                    });
                    return self.emit(InstKind::ConstNone);
                }
                // Builtins
                let builtin = match name.as_str() {
                    "print" => Some(Builtin::Print),
                    "len" => Some(Builtin::Len),
                    "sum" => Some(Builtin::Sum),
                    "min" => Some(Builtin::Min),
                    "max" => Some(Builtin::Max),
                    "sorted" => Some(Builtin::Sorted),
                    "int" => Some(Builtin::IntCast),
                    "float" => Some(Builtin::FloatCast),
                    "str" => Some(Builtin::StrCast),
                    "bool" => Some(Builtin::BoolCast),
                    "abs" => Some(Builtin::Abs),
                    "round" => Some(Builtin::Round),
                    "all" => Some(Builtin::All),
                    "any" => Some(Builtin::Any),
                    "repr" => Some(Builtin::Repr),
                    "id" => Some(Builtin::Id),
                    "ord" => Some(Builtin::Ord),
                    "chr" => Some(Builtin::Chr),
                    "range" => Some(Builtin::Range),
                    "set" => Some(Builtin::SetNew),
                    "dict" => Some(Builtin::DictNew),
                    "open" => Some(Builtin::Open),
                    _ => None,
                };
                if let Some(b) = builtin {
                    if has_kwargs {
                        self.err(
                            span,
                            "keyword/starred arguments are not supported by native AOT",
                        );
                        return self.emit(InstKind::Undef);
                    }
                    match b {
                        Builtin::Round if args.is_empty() || args.len() > 2 => {
                            self.err(span, "round() takes one or two arguments");
                            return self.emit(InstKind::Undef);
                        }
                        Builtin::All | Builtin::Any if args.len() != 1 => {
                            self.err(span, &format!("{}() takes exactly one argument", name));
                            return self.emit(InstKind::Undef);
                        }
                        _ => {}
                    }
                    let mut vals = Vec::new();
                    for a in args {
                        vals.push(self.lower_expr(&a.value));
                    }
                    return self.emit(InstKind::Builtin {
                        kind: b,
                        args: vals,
                    });
                }
                if self.ctx.class_names.contains(name) {
                    if has_kwargs {
                        self.err(
                            span,
                            "keyword/starred arguments are not supported by native AOT",
                        );
                        return self.emit(InstKind::Undef);
                    }
                    let mut vals = Vec::new();
                    for a in args {
                        vals.push(self.lower_expr(&a.value));
                    }
                    return self.emit(InstKind::MakeObject {
                        class: name.clone(),
                        args: vals,
                    });
                }
                // User function call.
                let exists = self.ctx.func_names.contains(name);
                if !exists {
                    self.err(
                        span,
                        &format!(
                            "call to '{}' is not supported by native AOT (unknown function)",
                            name
                        ),
                    );
                    return self.emit(InstKind::Undef);
                }
                if has_kwargs {
                    self.err(
                        span,
                        "keyword/starred arguments are not supported by native AOT",
                    );
                    return self.emit(InstKind::Undef);
                }
                let mut vals = Vec::new();
                for a in args {
                    vals.push(self.lower_expr(&a.value));
                }
                self.emit(InstKind::Call {
                    func: format!("__fn_{}", cname(name)),
                    args: vals,
                })
            }
            ExprKind::Attribute(obj, attr) => {
                // nyx_ai module calls: ai.zeros(...), ai.Tensor(...), ai.bmm(...)
                if let ExprKind::Name(mname) = &obj.kind {
                    if self.ctx.ai_modules.contains(mname) && !self.defs.contains_key(mname) {
                        if attr == "Tensor" {
                            return self.emit_ai_call("Tensor", args);
                        }
                        if let Some(dispatch) = ai_fn_dispatch(attr) {
                            return self.emit_ai_call(&dispatch, args);
                        }
                        self.err(span, &ai_unsupported_msg(attr));
                        return self.emit(InstKind::Undef);
                    }
                }
                // Static constructors: Tensor.zeros(...), Tensor.arange(...),
                // ai.Tensor.ones(...).
                if let Some(cls) = self.ai_class_of_expr(obj) {
                    if cls == "Tensor" {
                        if let Some(dispatch) = ai_static_dispatch(attr) {
                            return self.emit_ai_call(&dispatch, args);
                        }
                    }
                    self.err(
                        span,
                        &format!(
                            "static method '{}.{}' is not supported by native AOT",
                            cls, attr
                        ),
                    );
                    return self.emit(InstKind::Undef);
                }
                // Module calls: time.perf_counter(), os.remove(...)
                if let ExprKind::Name(mname) = &obj.kind {
                    if let Some(module) = self.ctx.modules.get(mname).cloned() {
                        if has_kwargs {
                            self.err(
                                span,
                                "keyword/starred arguments are not supported by native AOT",
                            );
                            return self.emit(InstKind::Undef);
                        }
                        if module == "time" {
                            if let Some(b) = parse_time_builtin(attr) {
                                if !args.is_empty() {
                                    self.err(span, "time functions take no arguments");
                                }
                                return self.emit(InstKind::Builtin {
                                    kind: b,
                                    args: Vec::new(),
                                });
                            }
                            self.err(
                                span,
                                &format!("time.{} is not supported by native AOT", attr),
                            );
                            return self.emit(InstKind::Undef);
                        }
                        if module == "os" && attr == "remove" {
                            if args.len() != 1 {
                                self.err(span, "os.remove() takes one argument");
                            }
                            let a = args
                                .first()
                                .map(|a| self.lower_expr(&a.value))
                                .unwrap_or_else(|| self.emit(InstKind::ConstNone));
                            self.emit(InstKind::Builtin {
                                kind: Builtin::OsRemove,
                                args: vec![a],
                            });
                            return self.emit(InstKind::ConstNone);
                        }
                        self.err(
                            span,
                            &format!("{}.{} is not supported by native AOT", module, attr),
                        );
                        return self.emit(InstKind::Undef);
                    }
                }
                let o = self.lower_expr(obj);
                let (vals, kw) = self.lower_call_args(args);
                // `sep.join(parts)`: receiver is separator, arg is list.
                if attr == "join" {
                    if has_kwargs {
                        self.err(
                            span,
                            "keyword/starred arguments are not supported by native AOT",
                        );
                        return self.emit(InstKind::Undef);
                    }
                    if vals.len() != 1 {
                        self.err(span, "str.join() takes one argument");
                    }
                    let empty = self.emit(InstKind::ConstStr(String::new()));
                    let sep = o;
                    let parts = vals.first().copied().unwrap_or(empty);
                    return self.emit(InstKind::Builtin {
                        kind: Builtin::StrJoin,
                        args: vec![sep, parts],
                    });
                }
                if has_kwargs {
                    // Keyword arguments are only meaningful on nyx_ai tensors;
                    // the runtime helper forwards other receivers to the
                    // existing method table (which rejects keywords).
                    return self.emit(InstKind::AiMethod {
                        obj: o,
                        name: attr.clone(),
                        args: vals,
                        kwargs: kw,
                    });
                }
                self.emit(InstKind::MethodCall {
                    obj: o,
                    method: attr.clone(),
                    args: vals,
                })
            }
            _ => {
                self.err(
                    span,
                    "only direct function and method calls are supported by native AOT",
                );
                self.emit(InstKind::Undef)
            }
        }
    }
}

/// Build the lowerer context and lower a whole parsed module.
pub fn lower_module(file: &SourceFile, module: &Module) -> Result<IrModule, String> {
    // Collect top-level declarations.
    let mut func_names = HashSet::new();
    let mut class_names = HashSet::new();
    let mut top_assigned = HashSet::new();
    let mut top_functions: Vec<(&Stmt, &str, &[Param], &[Stmt])> = Vec::new();
    let mut class_defs: Vec<&Stmt> = Vec::new();
    let mut top_used_in_functions = HashSet::new();

    fn func_stmt_info(s: &Stmt) -> Option<(&str, &[Param], &[Stmt])> {
        if let StmtKind::FunctionDef {
            name, params, body, ..
        } = &s.kind
        {
            Some((name.as_str(), params.as_slice(), body.as_slice()))
        } else {
            None
        }
    }

    for s in &module.body {
        match &s.kind {
            StmtKind::FunctionDef { name, .. } => {
                func_names.insert(name.clone());
            }
            StmtKind::ClassDef { name, .. } => {
                class_names.insert(name.clone());
            }
            _ => {
                collect_assigned_stmt(s, &mut top_assigned);
            }
        }
    }
    for s in &module.body {
        if let StmtKind::FunctionDef {
            name, params, body, ..
        } = &s.kind
        {
            top_functions.push((s, name.as_str(), params.as_slice(), body.as_slice()));
            let mut locals: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
            for n in assigned_names(body) {
                locals.insert(n);
            }
            // Names declared global are not local.
            let mut used = HashSet::new();
            collect_used_names_stmts(body, &mut used);
            for u in used {
                if !locals.contains(&u) {
                    top_used_in_functions.insert(u);
                }
            }
        }
        if matches!(s.kind, StmtKind::ClassDef { .. }) {
            class_defs.push(s);
        }
    }
    // A name assigned at top level that is referenced from a function is a
    // module global (excluding function and class names).
    let mut globals: HashSet<String> = top_assigned
        .iter()
        .filter(|n| top_used_in_functions.contains(*n))
        .cloned()
        .collect();
    globals.retain(|n| !func_names.contains(n) && !class_names.contains(n));

    // Class field/method table.
    let mut class_fields: HashMap<String, Vec<String>> = HashMap::new();
    let mut class_methods: HashMap<String, Vec<String>> = HashMap::new();
    let mut class_infos: Vec<ClassInfo> = Vec::new();
    for s in &class_defs {
        if let StmtKind::ClassDef {
            name,
            body,
            bases,
            decorators,
            ..
        } = &s.kind
        {
            if !bases.is_empty() || !decorators.is_empty() {
                return Err(format!(
                    "line {}: class '{}': inheritance/decorators are not supported by native AOT",
                    line_of(file, s.span),
                    name
                ));
            }
            let mut fields = Vec::new();
            let mut methods = Vec::new();
            for m in body {
                if let StmtKind::FunctionDef {
                    name: mname,
                    params: mparams,
                    body: mbody,
                    decorators: mdec,
                    is_async,
                    ..
                } = &m.kind
                {
                    if *is_async || !mdec.is_empty() {
                        return Err(format!(
                            "line {}: method '{}' uses async/decorators, not supported by native AOT",
                            line_of(file, m.span),
                            mname
                        ));
                    }
                    if !mparams.iter().any(|p| p.name == "self") {
                        return Err(format!(
                            "line {}: method '{}' must take a self parameter",
                            line_of(file, m.span),
                            mname
                        ));
                    }
                    let ir = format!("{}__{}", name, mname);
                    func_names.insert(ir.clone());
                    methods.push((mname.clone(), ir));
                    // Collect self.field assignments in the method body.
                    fn walk_self_attrs(stmts: &[Stmt], cls: &str, out: &mut Vec<String>) {
                        for s in stmts {
                            match &s.kind {
                                StmtKind::Assign { targets, .. } => {
                                    for t in targets {
                                        if let ExprKind::Attribute(o, attr) = &t.kind {
                                            if matches!(&o.kind, ExprKind::Name(n) if n == "self")
                                                && !out.contains(attr)
                                            {
                                                out.push(attr.clone());
                                            }
                                        }
                                    }
                                }
                                StmtKind::AugAssign { target, .. } => {
                                    if let ExprKind::Attribute(o, attr) = &target.kind {
                                        if matches!(&o.kind, ExprKind::Name(n) if n == "self")
                                            && !out.contains(attr)
                                        {
                                            out.push(attr.clone());
                                        }
                                    }
                                }
                                StmtKind::If { body, orelse, .. } => {
                                    walk_self_attrs(body, cls, out);
                                    walk_self_attrs(orelse, cls, out);
                                }
                                StmtKind::While { body, orelse, .. }
                                | StmtKind::For { body, orelse, .. } => {
                                    walk_self_attrs(body, cls, out);
                                    walk_self_attrs(orelse, cls, out);
                                }
                                _ => {}
                            }
                        }
                    }
                    walk_self_attrs(mbody, name.as_str(), &mut fields);
                } else if !matches!(
                    m.kind,
                    StmtKind::Pass
                        | StmtKind::Expr(Expr {
                            kind: ExprKind::Str(_),
                            ..
                        })
                ) {
                    return Err(format!(
                        "line {}: class body statements other than methods are not supported by native AOT",
                        line_of(file, m.span)
                    ));
                }
            }
            let init = methods
                .iter()
                .find(|(n, _)| n == "__init__")
                .map(|(_, ir)| ir.clone());
            class_fields.insert(name.clone(), fields.clone());
            class_methods.insert(
                name.clone(),
                methods.iter().map(|(n, _)| n.clone()).collect(),
            );
            class_infos.push(ClassInfo {
                name: name.clone(),
                fields: fields.iter().map(|f| (f.clone(), Ty::Unknown)).collect(),
                methods,
                init,
                field_rep: HashMap::new(),
            });
        }
    }

    let mut base_ctx = LowerCtx {
        func_names,
        class_names,
        globals: globals.clone(),
        modules: HashMap::new(),
        time_aliases: HashMap::new(),
        os_aliases: HashMap::new(),
        class_fields,
        class_methods,
        ai_modules: HashSet::new(),
        ai_aliases: HashMap::new(),
        ai_classes: HashMap::new(),
    };
    prescan_top_imports(file, module, &mut base_ctx)?;

    let mut funcs: Vec<Func> = Vec::new();

    // Lower top-level functions.
    for (stmt, name, params, body) in &top_functions {
        if params.iter().any(|p| !param_default_name(p)) {
            return Err(format!(
                "line {}: function '{}': *args/**kwargs parameters are not supported by native AOT",
                line_of(file, stmt.span),
                name
            ));
        }
        if params.iter().any(|p| p.default.is_some()) {
            return Err(format!(
                "line {}: function '{}': default arguments are not supported by native AOT",
                line_of(file, stmt.span),
                name
            ));
        }
        let irname = format!("__fn_{}", cname(name));
        let mut f = Func::new(&irname, &format!("nyxo_fn_{}", cname(name)));
        f.source_name = Some(name.to_string());
        let entry = f.new_block("entry");
        f.entry = entry;
        // Create parameter values.
        for p in *params {
            let v = f.new_value(Ty::Undef);
            f.values[v].debug_name = Some(p.name.clone());
            f.param_names.push(p.name.clone());
            f.param_values.push(v);
            f.param_tys.push(Ty::Undef);
        }
        let ctx = LowerCtx {
            func_names: base_ctx.func_names.clone(),
            class_names: base_ctx.class_names.clone(),
            globals: base_ctx.globals.clone(),
            modules: base_ctx.modules.clone(),
            time_aliases: base_ctx.time_aliases.clone(),
            os_aliases: base_ctx.os_aliases.clone(),
            class_fields: base_ctx.class_fields.clone(),
            class_methods: base_ctx.class_methods.clone(),
            ai_modules: base_ctx.ai_modules.clone(),
            ai_aliases: base_ctx.ai_aliases.clone(),
            ai_classes: base_ctx.ai_classes.clone(),
        };
        let mut l = Lowerer::new(file, ctx, f);
        l.cur = Some(entry);
        for (i, p) in params.iter().enumerate() {
            l.defs.insert(p.name.clone(), i);
        }
        l.lower_stmts(body);
        if l.cur.is_some() {
            let n = l.emit(InstKind::ConstNone);
            l.set_term(Term::Return(Some(n)));
        }
        let mut lowered = l.finish()?;
        lowered.param_values = (0..params.len()).collect();
        funcs.push(lowered);
    }

    // Lower methods.
    for s in &class_defs {
        if let StmtKind::ClassDef { name, body, .. } = &s.kind {
            for m in body {
                if let StmtKind::FunctionDef {
                    name: mname,
                    params,
                    body: mbody,
                    ..
                } = &m.kind
                {
                    if params
                        .iter()
                        .any(|p| !param_default_name(p) || p.default.is_some())
                    {
                        return Err(format!(
                            "line {}: method '{}.{}' uses unsupported parameter forms",
                            line_of(file, m.span),
                            name,
                            mname
                        ));
                    }
                    let irname = format!("{}__{}", name, mname);
                    let cnm = format!("nyxo_{}__{}", cname(name), cname(mname));
                    let mut f = Func::new(&irname, &cnm);
                    f.source_name = Some(mname.clone());
                    f.is_method = true;
                    f.class_name = Some(name.clone());
                    let entry = f.new_block("entry");
                    f.entry = entry;
                    for p in params {
                        let v = f.new_value(Ty::Undef);
                        f.values[v].debug_name = Some(p.name.clone());
                        f.param_names.push(p.name.clone());
                        f.param_values.push(v);
                        f.param_tys.push(Ty::Undef);
                    }
                    let ctx = LowerCtx {
                        func_names: base_ctx.func_names.clone(),
                        class_names: base_ctx.class_names.clone(),
                        globals: base_ctx.globals.clone(),
                        modules: base_ctx.modules.clone(),
                        time_aliases: base_ctx.time_aliases.clone(),
                        os_aliases: base_ctx.os_aliases.clone(),
                        class_fields: base_ctx.class_fields.clone(),
                        class_methods: base_ctx.class_methods.clone(),
                        ai_modules: base_ctx.ai_modules.clone(),
                        ai_aliases: base_ctx.ai_aliases.clone(),
                        ai_classes: base_ctx.ai_classes.clone(),
                    };
                    let mut l = Lowerer::new(file, ctx, f);
                    l.cur = Some(entry);
                    for (i, p) in params.iter().enumerate() {
                        l.defs.insert(p.name.clone(), i);
                    }
                    if !params.is_empty() {
                        let selfv = 0usize;
                        if let Some(ty) = l.func.values.get_mut(selfv) {
                            ty.ty = Ty::Object(name.clone());
                        }
                    }
                    l.lower_stmts(mbody);
                    if l.cur.is_some() {
                        let n = l.emit(InstKind::ConstNone);
                        l.set_term(Term::Return(Some(n)));
                    }
                    let lowered = l.finish()?;
                    funcs.push(lowered);
                }
            }
        }
    }

    // Lower main.
    let mut mainf = Func::new("__main__", "nyxo_main");
    mainf.is_main = true;
    let entry = mainf.new_block("entry");
    mainf.entry = entry;
    // Top-level imports were pre-scanned into `base_ctx`; start main with the
    // same bindings so module imports are visible everywhere, then let the
    // import statements lower (idempotently) in source order.
    let main_ctx = LowerCtx {
        func_names: base_ctx.func_names.clone(),
        class_names: base_ctx.class_names.clone(),
        globals: base_ctx.globals.clone(),
        modules: base_ctx.modules.clone(),
        time_aliases: base_ctx.time_aliases.clone(),
        os_aliases: base_ctx.os_aliases.clone(),
        class_fields: base_ctx.class_fields.clone(),
        class_methods: base_ctx.class_methods.clone(),
        ai_modules: base_ctx.ai_modules.clone(),
        ai_aliases: base_ctx.ai_aliases.clone(),
        ai_classes: base_ctx.ai_classes.clone(),
    };
    let mut ml = Lowerer::new(file, main_ctx, mainf);
    ml.cur = Some(entry);
    for s in &module.body {
        if ml.cur.is_none() {
            break;
        }
        match &s.kind {
            StmtKind::FunctionDef { .. } | StmtKind::ClassDef { .. } => {}
            _ => ml.lower_stmt(s),
        }
    }
    if ml.cur.is_some() {
        let n = ml.emit(InstKind::ConstNone);
        ml.set_term(Term::Return(Some(n)));
    }
    let main_lowered = ml.finish()?;
    funcs.push(main_lowered);

    // Fill in module alias info into all functions by re-scanning? Module
    // aliases are resolved during lowering; functions that use time/os without
    // a local import need visibility. (Benchmarks only use imports at top
    // level before defining functions that do not use time/os.) For direct
    // calls inside functions, we would need pre-scan; documented limitation.

    let mut class_infos_final = class_infos;
    // Fill in field types from object class info; type inference will unify
    // them later.
    for c in &mut class_infos_final {
        if let Some(fields) = base_ctx.class_fields.get(&c.name) {
            c.fields = fields.iter().map(|f| (f.clone(), Ty::Undef)).collect();
        }
    }

    let mut globals_info: Vec<GlobalInfo> = globals
        .iter()
        .map(|g| GlobalInfo {
            name: g.clone(),
            ty: Ty::Undef,
            rep: Rep::Undef,
        })
        .collect();
    globals_info.sort_by(|a, b| a.name.cmp(&b.name));

    Ok(IrModule {
        funcs,
        classes: class_infos_final,
        globals: globals_info,
    })
}
