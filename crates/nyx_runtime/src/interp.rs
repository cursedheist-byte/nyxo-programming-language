//! Tree-walking evaluator for the bootstrap language (Tier 0 reference).

use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

use nyx_frontend::ast::*;
use nyx_frontend::source::{SourceFile, Span};

use crate::builtins;
use crate::value::*;

/// Names pre-bound in the global scope of every program.
pub const BUILTIN_NAMES: &[&str] = &[
    "print",
    "len",
    "str",
    "repr",
    "int",
    "float",
    "bool",
    "abs",
    "min",
    "max",
    "sum",
    "range",
    "enumerate",
    "zip",
    "sorted",
    "reversed",
    "list",
    "tuple",
    "dict",
    "set",
    "type",
    "isinstance",
    "hasattr",
    "getattr",
    "setattr",
    "delattr",
    "callable",
    "id",
    "hash",
    "ord",
    "chr",
    "round",
    "any",
    "all",
    "map",
    "filter",
    "input",
    "divmod",
    "pow",
    "issubclass",
    "format",
    "hex",
    "oct",
    "bin",
    "property",
    "staticmethod",
    "classmethod",
    "super",
    "ValueError",
    "TypeError",
    "RuntimeError",
    "ZeroDivisionError",
    "IndexError",
    "KeyError",
    "AttributeError",
    "NameError",
    "NotImplementedError",
    "OverflowError",
    "RecursionError",
    "ImportError",
    "StopIteration",
    "SystemExit",
    "Exception",
    "BaseException",
    "ArithmeticError",
    "AssertionError",
    "EOFError",
    "FloatingPointError",
    "LookupError",
    "OSError",
    "UnicodeError",
];

pub enum Control {
    Normal,
    Return(Value),
    Break,
    Continue,
}

pub type Exec = Result<Control, NyxError>;

pub struct Interp {
    pub globals: Env,
    pub file: SourceFile,
    /// Everything the program has written to standard output so far.
    pub stdout: Vec<u8>,
    pub call_depth: usize,
    pub max_depth: usize,
    pub steps: u64,
    pub step_limit: u64,
    /// The class and receiver of every method call currently on the stack;
    /// zero-argument `super()` reads the innermost entry.
    pub active_method: Vec<(Rc<Class>, Value)>,
    /// The exception instance each active `except` handler is processing;
    /// `raise` inside a handler records it as `__context__`.
    pub handling: Vec<Value>,
}

impl Interp {
    pub fn new(file: SourceFile) -> Interp {
        let globals = Env::root();
        for name in BUILTIN_NAMES {
            globals.define(name, crate::builtins::builtin(name));
        }
        Interp {
            globals: globals.clone(),
            file,
            stdout: Vec::new(),
            call_depth: 0,
            max_depth: 900,
            steps: 0,
            step_limit: 200_000_000,
            active_method: Vec::new(),
            handling: Vec::new(),
        }
    }

    pub fn line_col(&self, span: Span) -> (u32, u32) {
        let pos = self.file.position(span.start);
        (pos.line, pos.column)
    }

    /// Execute a module body that the caller has already parsed.
    pub fn run_body(&mut self, body: &[Stmt]) -> Result<(), NyxError> {
        let env = self.globals.clone();
        self.exec_block(body, &env)?;
        Ok(())
    }

    pub fn exec_block(&mut self, body: &[Stmt], env: &Env) -> Exec {
        for stmt in body {
            self.steps += 1;
            if self.steps > self.step_limit {
                return Err(NyxError::runtime_error("step limit exceeded; possible infinite loop"));
            }
            match self.exec_stmt(stmt, env)? {
                Control::Normal => continue,
                other => return Ok(other),
            }
        }
        Ok(Control::Normal)
    }

    pub fn exec_stmt(&mut self, stmt: &Stmt, env: &Env) -> Exec {
        match &stmt.kind {
            StmtKind::Expr(e) => {
                self.eval(e, env)?;
                Ok(Control::Normal)
            }
            StmtKind::Assign { targets, value } => {
                let v = self.eval(value, env)?;
                for t in targets {
                    self.assign(t, v.clone(), env)?;
                }
                Ok(Control::Normal)
            }
            StmtKind::AugAssign { target, op, value } => {
                let current = self.eval(target, env)?;
                let rhs = self.eval(value, env)?;
                let result = self.binop(*op, &current, &rhs)?;
                self.assign(target, result, env)?;
                Ok(Control::Normal)
            }
            StmtKind::AnnAssign { target, value, .. } => {
                if let Some(v) = value {
                    let v = self.eval(v, env)?;
                    self.assign(target, v, env)?;
                }
                Ok(Control::Normal)
            }
            StmtKind::If { cond, body, orelse } => {
                let c = self.eval(cond, env)?;
                if c.is_truthy() {
                    self.exec_block(body, env)
                } else {
                    self.exec_block(orelse, env)
                }
            }
            StmtKind::While { cond, body, orelse } => {
                let mut broken = false;
                loop {
                    let c = self.eval(cond, env)?;
                    if !c.is_truthy() {
                        break;
                    }
                    self.steps += 1;
                    if self.steps > self.step_limit {
                        return Err(NyxError::runtime_error("step limit exceeded; possible infinite loop"));
                    }
                    match self.exec_block(body, env)? {
                        Control::Normal => {}
                        Control::Break => {
                            broken = true;
                            break;
                        }
                        Control::Continue => continue,
                        Control::Return(v) => return Ok(Control::Return(v)),
                    }
                }
                let _ = broken;
                self.exec_block(orelse, env)
            }
            StmtKind::For { target, iter, body, orelse } => {
                let it = self.eval(iter, env)?;
                let items = self.iter_values(&it)?;
                let mut broke = false;
                for item in items {
                    self.assign(target, item, env)?;
                    self.steps += 1;
                    if self.steps > self.step_limit {
                        return Err(NyxError::runtime_error("step limit exceeded; possible infinite loop"));
                    }
                    match self.exec_block(body, env)? {
                        Control::Normal => {}
                        Control::Break => {
                            broke = true;
                            break;
                        }
                        Control::Continue => continue,
                        Control::Return(v) => return Ok(Control::Return(v)),
                    }
                }
                // `else` runs only when the loop was not cut short by `break`.
                if broke {
                    Ok(Control::Normal)
                } else {
                    self.exec_block(orelse, env)
                }
            }
            StmtKind::FunctionDef { name, params, body, decorators, returns: _, is_async } => {
                let mut defaults = Vec::new();
                for p in params {
                    let d = match &p.default {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    defaults.push(d);
                }
                let doc = extract_docstring(body);
                let func = Rc::new(Function {
                    name: name.clone(),
                    params: params.clone(),
                    body: body.clone(),
                    closure: env.clone(),
                    defaults,
                    is_async: *is_async,
                    doc,
                });
                let mut value = Value::Function(func);
                for deco in decorators.iter().rev() {
                    let dv = self.eval(deco, env)?;
                    value = self.call_value(&dv, vec![value], Vec::new())?;
                }
                env.define(name, value);
                Ok(Control::Normal)
            }
            StmtKind::ClassDef { name, bases, body, decorators } => {
                let mut base_values = Vec::new();
                for b in bases {
                    base_values.push(self.eval(b, env)?);
                }
                let class_env = Env::child(env);
                let class = Rc::new(Class {
                    name: name.clone(),
                    bases: base_values,
                    attrs: RefCell::new(std::collections::HashMap::new()),
                });
                class_env.define("__name__", Value::str(name));
                for s in body {
                    if let StmtKind::FunctionDef { .. } = &s.kind {
                        self.exec_stmt(s, &class_env)?;
                    } else if let StmtKind::Pass = &s.kind {
                    } else {
                        self.exec_stmt(s, &class_env)?;
                    }
                }
                for (k, v) in class_env.0.borrow().vars.iter() {
                    if k == "__name__" {
                        continue;
                    }
                    class.attrs.borrow_mut().insert(k.clone(), v.clone());
                }
                let mut value = Value::Class(class);
                for deco in decorators.iter().rev() {
                    let dv = self.eval(deco, env)?;
                    value = self.call_value(&dv, vec![value], Vec::new())?;
                }
                env.define(name, value);
                Ok(Control::Normal)
            }
            StmtKind::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(e, env)?,
                    None => Value::None,
                };
                Ok(Control::Return(v))
            }
            StmtKind::Break => Ok(Control::Break),
            StmtKind::Continue => Ok(Control::Continue),
            StmtKind::Pass => Ok(Control::Normal),
            StmtKind::Global(names) => {
                for n in names {
                    env.declare_global(n);
                }
                Ok(Control::Normal)
            }
            StmtKind::Nonlocal(names) => {
                for n in names {
                    env.declare_nonlocal(n);
                }
                Ok(Control::Normal)
            }
            StmtKind::Del(targets) => {
                for t in targets {
                    match &t.kind {
                        ExprKind::Name(n) => {
                            env.0.borrow_mut().vars.remove(n);
                        }
                        ExprKind::Subscript(obj, idx) => {
                            let o = self.eval(obj, env)?;
                            if let ExprKind::Slice { lower, upper, step } = &idx.kind {
                                let lo = match lower {
                                    Some(e) => Some(self.eval(e, env)?),
                                    None => None,
                                };
                                let hi = match upper {
                                    Some(e) => Some(self.eval(e, env)?),
                                    None => None,
                                };
                                let st = match step {
                                    Some(e) => Some(self.eval(e, env)?),
                                    None => None,
                                };
                                self.slice_delete(&o, lo, hi, st)?;
                            } else {
                                let i = self.eval(idx, env)?;
                                self.del_item(&o, &i)?;
                            }
                        }
                        ExprKind::Attribute(obj, name) => {
                            let o = self.eval(obj, env)?;
                            match &o {
                                Value::Instance(inst) => {
                                    let class = Rc::clone(&inst.borrow().class);
                                    if let Some(Value::Property(p)) = self.class_lookup(&class, name) {
                                        match &p.fdel {
                                            Some(deleter) => {
                                                self.call_value(
                                                    deleter,
                                                    vec![o.clone()],
                                                    Vec::new(),
                                                )?;
                                            }
                                            None => {
                                                return Err(NyxError::attribute_error(format!(
                                                    "property '{}' of '{}' object has no deleter",
                                                    name, class.name
                                                )))
                                            }
                                        }
                                    } else if inst.borrow_mut().attrs.remove(name).is_none() {
                                        return Err(NyxError::attribute_error(format!(
                                            "'{}' object has no attribute '{}'",
                                            class.name, name
                                        )));
                                    }
                                }
                                Value::Class(class) => {
                                    class.attrs.borrow_mut().remove(name);
                                }
                                other => {
                                    return Err(NyxError::attribute_error(format!(
                                        "'{}' object has no attribute '{}'",
                                        other.type_name(),
                                        name
                                    )))
                                }
                            }
                        }
                        _ => {
                            return Err(NyxError::runtime_error("invalid del target"));
                        }
                    }
                }
                Ok(Control::Normal)
            }
            StmtKind::Import(names) => {
                for (module, alias) in names {
                    let name = alias.clone().unwrap_or_else(|| module.split('.').next().unwrap_or(module).to_string());
                    let v = builtins::import_module(module, self)?;
                    env.define(&name, v);
                }
                Ok(Control::Normal)
            }
            StmtKind::ImportFrom { module, names, level: _ } => {
                let m = builtins::import_module(module, self)?;
                for (name, alias) in names {
                    if name == "*" {
                        continue;
                    }
                    let v = self.get_attr(&m, name)?;
                    env.define(alias.as_deref().unwrap_or(name), v);
                }
                Ok(Control::Normal)
            }
            StmtKind::Raise { exc, cause } => self.exec_raise(exc, cause, env),
            StmtKind::Try { body, handlers, orelse, finally } => {
                self.exec_try(body, handlers, orelse, finally, env)
            }
            StmtKind::With { items, body, is_async: _ } => self.exec_with(items, body, env),
            StmtKind::Match { subject, cases } => {
                let value = self.eval(subject, env)?;
                for case in cases {
                    let mut binds: Vec<(String, Value)> = Vec::new();
                    if !self.pattern_matches(&case.pattern, &value, &mut binds, env)? {
                        continue;
                    }
                    for (name, bound) in binds {
                        env.set(&name, bound);
                    }
                    if let Some(guard) = &case.guard {
                        if !self.eval(guard, env)?.is_truthy() {
                            continue;
                        }
                    }
                    return self.exec_block(&case.body, env);
                }
                Ok(Control::Normal)
            }
            StmtKind::Assert { test, msg } => {
                let v = self.eval(test, env)?;
                if v.is_truthy() {
                    return Ok(Control::Normal);
                }
                let message = match msg {
                    Some(m) => {
                        let mv = self.eval(m, env)?;
                        mv.to_display()
                    }
                    None => String::new(),
                };
                Err(NyxError::new("AssertionError", message))
            }
            StmtKind::Train { model, config } => {
                let _ = model;
                if let Some(c) = config {
                    let _ = self.eval(c, env)?;
                }
                Err(NyxError::new(
                    "NotImplementedError",
                    "train statements require the AI engine, which is not implemented yet",
                ))
            }
            StmtKind::Decorated(d) => {
                let deco = self.eval(&d.decorator, env)?;
                let target = match &d.stmt.kind {
                    StmtKind::FunctionDef { name, .. } => name.clone(),
                    StmtKind::ClassDef { name, .. } => name.clone(),
                    _ => {
                        self.exec_stmt(&d.stmt, env)?;
                        return Ok(Control::Normal);
                    }
                };
                self.exec_stmt(&d.stmt, env)?;
                if let Some(v) = env.get(&target) {
                    let applied = self.call_value(&deco, vec![v], Vec::new())?;
                    env.define(&target, applied);
                }
                Ok(Control::Normal)
            }
            StmtKind::AsyncDirective(inner) => self.exec_stmt(inner, env),
        }
    }
}

pub fn extract_docstring(body: &[Stmt]) -> Option<String> {
    if let Some(first) = body.first() {
        if let StmtKind::Expr(Expr { kind: ExprKind::Str(s), .. }) = &first.kind {
            return Some(s.clone());
        }
    }
    None
}
impl Interp {
    pub fn eval(&mut self, e: &Expr, env: &Env) -> Result<Value, NyxError> {
        self.steps += 1;
        if self.steps > self.step_limit {
            return Err(NyxError::runtime_error("step limit exceeded; possible infinite loop"));
        }
        match &e.kind {
            ExprKind::Name(name) => env.get(name).ok_or_else(|| {
                NyxError::name_error(format!("name '{}' is not defined", name))
            }),
            ExprKind::Int(i) => Ok(Value::Int(*i)),
            ExprKind::Float(f) => Ok(Value::Float(*f)),
            ExprKind::Str(s) => Ok(Value::str(s)),
            ExprKind::Bool(b) => Ok(Value::Bool(*b)),
            ExprKind::None => Ok(Value::None),
            ExprKind::Ellipsis => Ok(Value::Ellipsis),
            ExprKind::Bytes(_) => Err(NyxError::new(
                "NotImplementedError",
                "bytes literals are not implemented yet",
            )),
            ExprKind::FString(parts) => {
                let mut out = String::new();
                for part in parts {
                    match (&part.value, &part.text) {
                        (Some(expr), _) => {
                            let mut v = self.eval(expr, env)?;
                            if let Some(conv) = part.conversion {
                                v = match conv {
                                    'r' => Value::str(&builtins::repr_value(self, &v)?),
                                    's' => Value::str(&v.to_display()),
                                    'a' => Value::str(&builtins::repr_value(self, &v)?),
                                    _ => v,
                                };
                            }
                            let spec = part.spec.as_deref().unwrap_or("");
                            out.push_str(&self.format_spec(&v, spec)?);
                        }
                        (None, Some(text)) => out.push_str(text),
                        (None, None) => {}
                    }
                }
                Ok(Value::str(&out))
            }
            ExprKind::Tuple(items) => {
                let mut out = Vec::new();
                for item in items {
                    if let ExprKind::Starred(inner) = &item.kind {
                        let v = self.eval(inner, env)?;
                        out.extend(self.iter_values(&v)?);
                    } else {
                        out.push(self.eval(item, env)?);
                    }
                }
                Ok(Value::tuple(out))
            }
            ExprKind::List(items) => {
                let mut out = Vec::new();
                for item in items {
                    if let ExprKind::Starred(inner) = &item.kind {
                        let v = self.eval(inner, env)?;
                        out.extend(self.iter_values(&v)?);
                    } else {
                        out.push(self.eval(item, env)?);
                    }
                }
                Ok(Value::list(out))
            }
            ExprKind::Set(items) => {
                let mut out: Vec<Value> = Vec::new();
                for item in items {
                    let v = self.eval(item, env)?;
                    if !out.iter().any(|x| x.eq_value(&v)) {
                        out.push(v);
                    }
                }
                Ok(Value::set(out))
            }
            ExprKind::Dict(entries) => {
                let mut d = Dict::new();
                for (key, value) in entries {
                    match key {
                        Some(k) => {
                            let kv = self.eval(k, env)?;
                            let vv = self.eval(value, env)?;
                            d.insert(kv, vv);
                        }
                        None => {
                            let vv = self.eval(value, env)?;
                            if let Value::Dict(other) = vv {
                                for (k, v) in other.borrow().entries.iter() {
                                    d.insert(k.clone(), v.clone());
                                }
                            } else {
                                return Err(NyxError::type_error(
                                    "a dict unpacking target must be a mapping",
                                ));
                            }
                        }
                    }
                }
                Ok(Value::Dict(Rc::new(RefCell::new(d))))
            }
            ExprKind::BinOp(op, left, right) => {
                let l = self.eval(left, env)?;
                let r = self.eval(right, env)?;
                self.binop(*op, &l, &r)
            }
            ExprKind::UnaryOp(op, inner) => {
                let v = self.eval(inner, env)?;
                match op {
                    UnaryOp::Not => Ok(Value::Bool(!v.is_truthy())),
                    UnaryOp::Neg => match v {
                        Value::Int(i) => Ok(Value::Int(i.wrapping_neg())),
                        Value::Float(f) => Ok(Value::Float(-f)),
                        Value::Bool(b) => Ok(Value::Int(-(b as i64))),
                        _ => Err(NyxError::type_error(format!(
                            "bad operand type for unary -: '{}'",
                            v.type_name()
                        ))),
                    },
                    UnaryOp::Pos => match v {
                        Value::Int(_) | Value::Float(_) | Value::Bool(_) => Ok(v),
                        _ => Err(NyxError::type_error(format!(
                            "bad operand type for unary +: '{}'",
                            v.type_name()
                        ))),
                    },
                    UnaryOp::Invert => match v {
                        Value::Int(i) => Ok(Value::Int(!i)),
                        Value::Bool(b) => Ok(Value::Int(!(b as i64))),
                        _ => Err(NyxError::type_error(format!(
                            "bad operand type for unary ~: '{}'",
                            v.type_name()
                        ))),
                    },
                }
            }
            ExprKind::BoolOp(kind, items) => {
                let mut last = Value::None;
                for item in items {
                    last = self.eval(item, env)?;
                    match kind {
                        BoolOpKind::And => {
                            if !last.is_truthy() {
                                return Ok(last);
                            }
                        }
                        BoolOpKind::Or => {
                            if last.is_truthy() {
                                return Ok(last);
                            }
                        }
                    }
                }
                Ok(last)
            }
            ExprKind::Compare(left, ops) => {
                let mut l = self.eval(left, env)?;
                for (op, right_expr) in ops {
                    let r = self.eval(right_expr, env)?;
                    let ok = self.compare(*op, &l, &r)?;
                    if !ok {
                        return Ok(Value::Bool(false));
                    }
                    l = r;
                }
                Ok(Value::Bool(true))
            }
            ExprKind::Call { func, args, capability } => {
                let f = self.eval(func, env)?;
                let mut pos = Vec::new();
                let mut kw: Vec<(String, Value)> = Vec::new();
                let mut star_args: Vec<Value> = Vec::new();
                let mut star_kw: Vec<(String, Value)> = Vec::new();
                for arg in args {
                    if arg.double_starred {
                        let v = self.eval(&arg.value, env)?;
                        if let Value::Dict(d) = v {
                            for (k, val) in d.borrow().entries.iter() {
                                match k {
                                    Value::Str(s) => star_kw.push((s.to_string(), val.clone())),
                                    _ => {
                                        return Err(NyxError::type_error(
                                            "keywords must be strings",
                                        ))
                                    }
                                }
                            }
                        } else {
                            return Err(NyxError::type_error(
                                "argument after ** must be a mapping",
                            ));
                        }
                    } else if arg.starred {
                        let v = self.eval(&arg.value, env)?;
                        star_args.extend(self.iter_values(&v)?);
                    } else {
                        let v = self.eval(&arg.value, env)?;
                        match &arg.name {
                            Some(n) => kw.push((n.clone(), v)),
                            None => pos.push(v),
                        }
                    }
                }
                pos.extend(star_args);
                kw.extend(star_kw);
                let result = self.call_value(&f, pos, kw);
                match result {
                    Ok(v) => Ok(v),
                    Err(mut err) => {
                        let (line, column) = self.line_col(e.span);
                        err.trace.push(Frame {
                            function: self.describe_callable(&f),
                            span: e.span,
                            line,
                            column,
                        });
                        let _ = capability;
                        Err(err)
                    }
                }
            }
            ExprKind::Attribute(obj, name) => {
                let v = self.eval(obj, env)?;
                self.get_attr(&v, name)
            }
            ExprKind::Subscript(obj, index) => {
                let o = self.eval(obj, env)?;
                match &index.kind {
                    ExprKind::Slice { lower, upper, step } => {
                        let lo = match lower {
                            Some(e) => Some(self.eval(e, env)?),
                            None => None,
                        };
                        let hi = match upper {
                            Some(e) => Some(self.eval(e, env)?),
                            None => None,
                        };
                        let st = match step {
                            Some(e) => Some(self.eval(e, env)?),
                            None => None,
                        };
                        self.slice_value(&o, lo, hi, st)
                    }
                    _ => {
                        let i = self.eval(index, env)?;
                        self.index_get(&o, &i)
                    }
                }
            }
            ExprKind::Slice { .. } => Err(NyxError::runtime_error("slice used outside a subscript")),
            ExprKind::Lambda(params, body) => {
                let mut defaults = Vec::new();
                for p in params {
                    let d = match &p.default {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    defaults.push(d);
                }
                Ok(Value::Function(Rc::new(Function {
                    name: "<lambda>".to_string(),
                    params: params.clone(),
                    body: vec![Stmt {
                        id: 0,
                        span: body.span,
                        kind: StmtKind::Return(Some((**body).clone())),
                    }],
                    closure: env.clone(),
                    defaults,
                    is_async: false,
                    doc: None,
                })))
            }
            ExprKind::IfExp(cond, then, orelse) => {
                let c = self.eval(cond, env)?;
                if c.is_truthy() {
                    self.eval(then, env)
                } else {
                    self.eval(orelse, env)
                }
            }
            ExprKind::ListComp(expr, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut out = Vec::with_capacity(scopes.len());
                for scope in scopes {
                    out.push(self.eval(expr, &scope)?);
                }
                Ok(Value::list(out))
            }
            ExprKind::SetComp(expr, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut out: Vec<Value> = Vec::new();
                for scope in scopes {
                    let v = self.eval(expr, &scope)?;
                    if !out.iter().any(|x| x.eq_value(&v)) {
                        out.push(v);
                    }
                }
                Ok(Value::set(out))
            }
            ExprKind::GeneratorExp(expr, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut out = Vec::with_capacity(scopes.len());
                for scope in scopes {
                    out.push(self.eval(expr, &scope)?);
                }
                Ok(Value::list(out))
            }
            ExprKind::DictComp(key, value, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut d = Dict::new();
                for scope in scopes {
                    let k = self.eval(key, &scope)?;
                    let v = self.eval(value, &scope)?;
                    d.insert(k, v);
                }
                Ok(Value::Dict(Rc::new(RefCell::new(d))))
            }
            ExprKind::Starred(inner) => self.eval(inner, env),
            ExprKind::NamedExpr(name, value) => {
                let v = self.eval(value, env)?;
                env.set_local(name, v.clone());
                Ok(v)
            }
            ExprKind::Await(inner) => {
                let v = self.eval(inner, env)?;
                Ok(v)
            }
        }
    }

    fn comprehension_envs(
        &mut self,
        comps: &[Comprehension],
        index: usize,
        env: &Env,
        out: &mut Vec<Env>,
    ) -> Result<(), NyxError> {
        if index >= comps.len() {
            out.push(env.snapshot());
            return Ok(());
        }
        let comp = &comps[index];
        let iterable = self.eval(&comp.iter, env)?;
        let items = self.iter_values(&iterable)?;
        let inner = Env::child(env);
        for item in items {
            self.assign(&comp.target, item, &inner)?;
            let mut ok = true;
            for cond in &comp.conditions {
                let c = self.eval(cond, &inner)?;
                if !c.is_truthy() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            self.comprehension_envs(comps, index + 1, &inner, out)?;
        }
        Ok(())
    }

    pub fn assign(&mut self, target: &Expr, value: Value, env: &Env) -> Result<(), NyxError> {
        match &target.kind {
            ExprKind::Name(name) => {
                env.set(name, value);
                Ok(())
            }
            ExprKind::Attribute(obj, name) => {
                let o = self.eval(obj, env)?;
                self.set_attr(&o, name, value)
            }
            ExprKind::Subscript(obj, index) => {
                let o = self.eval(obj, env)?;
                if let ExprKind::Slice { lower, upper, step } = &index.kind {
                    let lo = match lower {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    let hi = match upper {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    let st = match step {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    return self.slice_assign(&o, lo, hi, st, value);
                }
                let i = self.eval(index, env)?;
                self.index_set(&o, &i, value)
            }
            ExprKind::Tuple(items) | ExprKind::List(items) => {
                let values = self.iter_values(&value)?;
                let star_pos = items
                    .iter()
                    .position(|i| matches!(i.kind, ExprKind::Starred(_)));
                match star_pos {
                    Some(pos) => {
                        let after = items.len() - pos - 1;
                        if values.len() < items.len() - 1 {
                            return Err(NyxError::value_error(format!(
                                "not enough values to unpack (expected at least {}, got {})",
                                items.len() - 1,
                                values.len()
                            )));
                        }
                        for i in 0..pos {
                            self.assign(&items[i], values[i].clone(), env)?;
                        }
                        let rest: Vec<Value> = values[pos..values.len() - after].to_vec();
                        if let ExprKind::Starred(inner) = &items[pos].kind {
                            self.assign(inner, Value::list(rest), env)?;
                        }
                        for k in 0..after {
                            self.assign(&items[pos + 1 + k], values[values.len() - after + k].clone(), env)?;
                        }
                    }
                    None => {
                        if values.len() != items.len() {
                            return Err(NyxError::value_error(format!(
                                "cannot unpack {} values into {} targets",
                                values.len(),
                                items.len()
                            )));
                        }
                        for (t, v) in items.iter().zip(values.into_iter()) {
                            self.assign(t, v, env)?;
                        }
                    }
                }
                Ok(())
            }
            ExprKind::Starred(inner) => self.assign(inner, value, env),
            _ => Err(NyxError::runtime_error("cannot assign to this expression")),
        }
    }

    pub fn del_item(&mut self, obj: &Value, index: &Value) -> Result<(), NyxError> {
        if let Value::Instance(_) = obj {
            if let Ok(method) = self.get_attr(obj, "__delitem__") {
                self.call_value(&method, vec![index.clone()], Vec::new())?;
                return Ok(());
            }
        }
        match obj {
            Value::List(items) => {
                let i = self.normalize_index(index, items.borrow().len())?;
                items.borrow_mut().remove(i);
                Ok(())
            }
            Value::Dict(d) => {
                if d.borrow_mut().remove(index).is_some() {
                    Ok(())
                } else {
                    Err(NyxError::key_error_with(
                        index.clone(),
                        builtins::repr_value(self, index)?,
                    ))
                }
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object does not support item deletion",
                obj.type_name()
            ))),
        }
    }
}
impl Interp {
    /// Set algebra for `| & - ^`; results keep a deterministic order.
    fn union_of(&mut self, op: &BinOp, l: &Value, r: &Value) -> Result<Vec<Value>, NyxError> {
        let items = |v: &Value| -> Vec<Value> {
            match v {
                Value::Set(s) => s.borrow().clone(),
                _ => Vec::new(),
            }
        };
        let (left, right) = (items(l), items(r));
        let has = |set: &[Value], v: &Value| set.iter().any(|x| x.eq_value(v));
        let mut out: Vec<Value> = Vec::new();
        let push = |v: &Value, out: &mut Vec<Value>| {
            if !out.iter().any(|x| x.eq_value(v)) {
                out.push(v.clone());
            }
        };
        match op {
            BinOp::BitOr => {
                for v in left.iter().chain(right.iter()) {
                    push(v, &mut out);
                }
            }
            BinOp::BitAnd => {
                for v in left.iter() {
                    if has(&right, v) {
                        push(v, &mut out);
                    }
                }
            }
            BinOp::BitXor => {
                for v in left.iter() {
                    if !has(&right, v) {
                        push(v, &mut out);
                    }
                }
                for v in right.iter() {
                    if !has(&left, v) {
                        push(v, &mut out);
                    }
                }
            }
            _ => {
                for v in left.iter() {
                    if !has(&right, v) {
                        push(v, &mut out);
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn call_value(
        &mut self,
        f: &Value,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        match f {
            Value::Function(func) => self.call_function(func, args, kw),
            Value::Builtin(b) => builtins::call_builtin(b.name, args, kw, self),
            Value::BoundBuiltin(receiver, name) => {
                let mut bound = Vec::with_capacity(args.len() + 1);
                bound.push((**receiver).clone());
                bound.extend(args);
                builtins::call_builtin(name, bound, kw, self)
            }
            Value::BoundMethodOf(recv, name, start) => {
                for candidate in self.mro(start) {
                    let found = candidate.attrs.borrow().get(name).cloned();
                    let Some(attr) = found else { continue };
                    match attr {
                        Value::Function(func) => {
                            let mut bound = Vec::with_capacity(args.len() + 1);
                            bound.push((**recv).clone());
                            bound.extend(args);
                            self.active_method.push((Rc::clone(&candidate), (**recv).clone()));
                            let result = self.call_function(&func, bound, kw);
                            self.active_method.pop();
                            return result;
                        }
                        Value::ClassMethod(f) => {
                            let mut bound = vec![Value::Class(Rc::clone(&candidate))];
                            bound.extend(args);
                            return self.call_function(&f, bound, kw);
                        }
                        other => return self.bind_member(&candidate, recv, other, name),
                    }
                }
                Err(NyxError::attribute_error(format!(
                    "'super' object has no attribute '{}'",
                    name
                )))
            }
            Value::BoundMethod(recv, name) => {
                let receiver_class = match &**recv {
                    Value::Instance(inst) => Some(Rc::clone(&inst.borrow().class)),
                    Value::Class(c) => Some(Rc::clone(c)),
                    _ => None,
                };
                if let Some(class) = receiver_class {
                    if let Some(Value::ClassMethod(f)) = self.class_lookup(&class, name) {
                        let mut bound = Vec::with_capacity(args.len() + 1);
                        bound.push(Value::Class(Rc::clone(&class)));
                        bound.extend(args);
                        return self.call_function(&f, bound, kw);
                    }
                    if let Some(Value::Function(func)) = self.class_lookup(&class, name) {
                        // The owner is the class that actually defines this
                        // function, not merely the first class with that name,
                        // so `super()` inside an inherited method resolves
                        // from the right place in the MRO.
                        let owner = self
                            .mro(&class)
                            .into_iter()
                            .find(|c| {
                                matches!(
                                    c.attrs.borrow().get(name),
                                    Some(Value::Function(g)) if Rc::ptr_eq(g, &func)
                                )
                            })
                            .unwrap_or_else(|| Rc::clone(&class));
                        let mut bound = Vec::with_capacity(args.len() + 1);
                        bound.push((**recv).clone());
                        bound.extend(args);
                        self.active_method.push((owner, (**recv).clone()));
                        let result = self.call_function(&func, bound, kw);
                        self.active_method.pop();
                        return result;
                    }
                }
                builtins::call_method(recv, name, args, kw, self)
            }
            Value::Class(class) => {
                let inst = Rc::new(RefCell::new(Instance {
                    class: Rc::clone(class),
                    attrs: std::collections::HashMap::new(),
                }));
                let value = Value::Instance(inst);
                if self.class_lookup(class, "__init__").is_some() {
                    let bound = Value::BoundMethod(Box::new(value.clone()), "__init__".to_string());
                    self.call_value(&bound, args, kw)?;
                } else if inherits_builtin_exception(class) {
                    // `Exception("why")` keeps its arguments without defining
                    // `__init__`, exactly like CPython's exception classes.
                    if let Value::Instance(inst) = &value {
                        inst.borrow_mut()
                            .attrs
                            .insert("args".to_string(), Value::tuple(args));
                    }
                } else if !args.is_empty() {
                    return Err(NyxError::type_error(format!(
                        "{}() takes no arguments",
                        class.name
                    )));
                }
                Ok(value)
            }
            Value::Instance(_) => {
                let callable = self.get_attr(f, "__call__");
                match callable {
                    Ok(c) => self.call_value(&c, args, kw),
                    Err(_) => Err(NyxError::type_error(format!(
                        "'{}' object is not callable",
                        f.type_name()
                    ))),
                }
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object is not callable",
                f.type_name()
            ))),
        }
    }

    fn class_lookup(&self, class: &Rc<Class>, name: &str) -> Option<Value> {
        for owner in self.mro(class) {
            if let Some(v) = owner.attrs.borrow().get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    /// Method resolution order: the class, then its bases depth first with
    /// duplicates removed. This is not C3 linearisation, which is recorded as
    /// a deviation; it agrees with CPython for every diamond-free hierarchy.
    pub fn mro(&self, class: &Rc<Class>) -> Vec<Rc<Class>> {
        let mut out: Vec<Rc<Class>> = Vec::new();
        self.collect_mro(class, &mut out);
        out
    }

    fn collect_mro(&self, class: &Rc<Class>, out: &mut Vec<Rc<Class>>) {
        if out.iter().any(|c| Rc::ptr_eq(c, class)) {
            return;
        }
        out.push(Rc::clone(class));
        for base in class.bases.iter() {
            if let Value::Class(b) = base {
                self.collect_mro(b, out);
            }
        }
    }

    /// Turn a class attribute into the value an instance sees: functions bind
    /// to the instance, `staticmethod` stays plain, `classmethod` binds to the
    /// class, and `property` runs its getter.
    fn bind_member(
        &mut self,
        owner: &Rc<Class>,
        receiver: &Value,
        attr: Value,
        name: &str,
    ) -> Result<Value, NyxError> {
        let _ = owner;
        match attr {
            Value::Function(_) => Ok(Value::BoundMethod(Box::new(receiver.clone()), name.to_string())),
            Value::StaticMethod(f) => Ok(Value::Function(f)),
            Value::ClassMethod(f) => {
                let _ = f;
                let bound = match receiver {
                    Value::Instance(inst) => Value::Class(Rc::clone(&inst.borrow().class)),
                    other => other.clone(),
                };
                Ok(Value::BoundMethod(Box::new(bound), name.to_string()))
            }
            Value::Property(p) => match &p.fget {
                Some(getter) => self.call_value(getter, vec![receiver.clone()], Vec::new()),
                None => Err(NyxError::attribute_error(format!(
                    "unreadable attribute '{}'",
                    name
                ))),
            },
            other => Ok(other),
        }
    }

    fn call_function(
        &mut self,
        func: &Rc<Function>,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        if self.call_depth >= self.max_depth {
            return Err(NyxError::new(
                "RecursionError",
                "maximum recursion depth exceeded",
            ));
        }
        self.call_depth += 1;
        let env = Env::child(&func.closure);
        let result = (|| -> Result<Value, NyxError> {
            self.bind_params(func, args, kw, &env)?;
            match self.exec_block(&func.body, &env)? {
                Control::Return(v) => Ok(v),
                _ => Ok(Value::None),
            }
        })();
        self.call_depth -= 1;
        result
    }

    fn bind_params(
        &mut self,
        func: &Rc<Function>,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
        env: &Env,
    ) -> Result<(), NyxError> {
        let mut pos_index = 0usize;
        let mut kw = kw;
        let mut varargs: Option<Vec<Value>> = None;
        let mut kwargs: Option<Vec<(String, Value)>> = None;
        for (i, p) in func.params.iter().enumerate() {
            match p.kind {
                ParamKind::VarArgs => {
                    varargs = Some(args[pos_index..].to_vec());
                    pos_index = args.len();
                }
                ParamKind::KwArgs => {
                    kwargs = Some(kw.clone());
                    kw.clear();
                }
                ParamKind::KeywordOnly => {
                    if let Some(pos) = kw.iter().position(|(n, _)| n == &p.name) {
                        let (_, v) = kw.remove(pos);
                        env.set_local(&p.name, v);
                    } else if let Some(default) = &func.defaults[i] {
                        env.set_local(&p.name, default.clone());
                    } else {
                        return Err(NyxError::type_error(format!(
                            "{}() missing required keyword-only argument: '{}'",
                            func.name, p.name
                        )));
                    }
                }
                ParamKind::Normal | ParamKind::PositionalOnly => {
                    if pos_index < args.len() {
                        env.set_local(&p.name, args[pos_index].clone());
                        pos_index += 1;
                    } else if let Some(pos) = kw.iter().position(|(n, _)| n == &p.name) {
                        if p.kind == ParamKind::PositionalOnly {
                            return Err(NyxError::type_error(format!(
                                "{}() got some positional-only arguments passed as keyword arguments: '{}'",
                                func.name, p.name
                            )));
                        }
                        let (_, v) = kw.remove(pos);
                        env.set_local(&p.name, v);
                    } else if let Some(default) = &func.defaults[i] {
                        env.set_local(&p.name, default.clone());
                    } else {
                        return Err(NyxError::type_error(format!(
                            "{}() missing required argument: '{}'",
                            func.name, p.name
                        )));
                    }
                }
            }
        }
        if pos_index < args.len() && varargs.is_none() {
            return Err(NyxError::type_error(format!(
                "{}() takes {} positional arguments but {} were given",
                func.name,
                pos_index,
                args.len()
            )));
        }
        if !kw.is_empty() && kwargs.is_none() {
            let names: Vec<String> = kw.iter().map(|(n, _)| n.clone()).collect();
            return Err(NyxError::type_error(format!(
                "{}() got an unexpected keyword argument '{}'",
                func.name,
                names.join("', '")
            )));
        }
        if let Some(rest) = varargs {
            if let Some(p) = func.params.iter().find(|p| p.kind == ParamKind::VarArgs) {
                env.set_local(&p.name, Value::tuple(rest));
            }
        }
        if let Some(rest) = kwargs {
            if let Some(p) = func.params.iter().find(|p| p.kind == ParamKind::KwArgs) {
                let mut d = Dict::new();
                for (k, v) in rest {
                    d.insert(Value::str(&k), v);
                }
                env.set_local(&p.name, Value::Dict(Rc::new(RefCell::new(d))));
            }
        }
        Ok(())
    }

    pub fn describe_callable(&self, f: &Value) -> String {
        match f {
            Value::Function(func) => func.name.clone(),
            Value::Builtin(b) => b.name.to_string(),
            Value::BoundMethod(_, name) => name.clone(),
            Value::Class(c) => c.name.clone(),
            _ => f.type_name().to_string(),
        }
    }

    /// Does `subject` match `pattern`? Bindings are collected into `binds` and
    /// committed by the caller only when the whole pattern (and its guard)
    /// succeeds, so a failed case never leaves partial bindings behind.
    fn pattern_matches(
        &mut self,
        pattern: &Pattern,
        subject: &Value,
        binds: &mut Vec<(String, Value)>,
        env: &Env,
    ) -> Result<bool, NyxError> {
        match pattern {
            Pattern::Wildcard => Ok(true),
            Pattern::Capture(name) => {
                binds.push((name.clone(), subject.clone()));
                Ok(true)
            }
            Pattern::As(inner, name) => {
                if !self.pattern_matches(inner, subject, binds, env)? {
                    return Ok(false);
                }
                binds.push((name.clone(), subject.clone()));
                Ok(true)
            }
            Pattern::Literal(e) | Pattern::Value(e) => {
                let expected = self.eval(e, env)?;
                Ok(values_equal(&expected, subject))
            }
            Pattern::Or(alternatives) => {
                for alternative in alternatives {
                    let mut trial = Vec::new();
                    if self.pattern_matches(alternative, subject, &mut trial, env)? {
                        binds.extend(trial);
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Pattern::Sequence { items, star, star_index } => {
                let elements = match subject {
                    Value::List(items) => items.borrow().clone(),
                    Value::Tuple(items) => items.as_ref().clone(),
                    // CPython matches sequences only against sequences; a
                    // string or range never matches a sequence pattern.
                    _ => return Ok(false),
                };
                let fixed = items.len();
                match star {
                    None => {
                        if elements.len() != fixed {
                            return Ok(false);
                        }
                        for (pat, value) in items.iter().zip(elements.iter()) {
                            if !self.pattern_matches(pat, value, binds, env)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    Some(star_pat) => {
                        if elements.len() < fixed {
                            return Ok(false);
                        }
                        let tail = elements.len() - fixed;
                        for (index, pat) in items.iter().enumerate() {
                            let value = if index < *star_index {
                                &elements[index]
                            } else {
                                &elements[index + tail]
                            };
                            if !self.pattern_matches(pat, value, binds, env)? {
                                return Ok(false);
                            }
                        }
                        let middle = elements[*star_index..*star_index + tail].to_vec();
                        self.pattern_matches(star_pat, &Value::list(middle), binds, env)
                    }
                }
            }
            Pattern::Mapping { items, rest } => {
                let dict = match subject {
                    Value::Dict(d) => d.borrow().clone(),
                    _ => return Ok(false),
                };
                let mut used: Vec<Value> = Vec::new();
                for (key_expr, pat) in items {
                    let key = self.eval(key_expr, env)?;
                    if !dict.contains(&key) {
                        return Ok(false);
                    }
                    let value = dict.get(&key).unwrap_or(Value::None);
                    if !self.pattern_matches(pat, &value, binds, env)? {
                        return Ok(false);
                    }
                    used.push(key);
                }
                if let Some(name) = rest {
                    let mut remainder = Dict::new();
                    for (k, v) in dict.entries.iter() {
                        if !used.iter().any(|u| values_equal(u, k)) {
                            remainder.insert(k.clone(), v.clone());
                        }
                    }
                    binds.push((name.clone(), Value::Dict(Rc::new(RefCell::new(remainder)))));
                }
                Ok(true)
            }
            Pattern::Class { cls, positional, keyword } => {
                // Built-in type names such as `str()` or `int()` are bound to
                // built-in functions here, not type objects, so they are tested
                // by value kind before the user-class path.
                if let ExprKind::Name(name) = &cls.kind {
                    if let Some(matched) = builtin_type_matches(name, subject) {
                        if !matched {
                            return Ok(false);
                        }
                        if !positional.is_empty() {
                            return Err(NyxError::type_error(format!(
                                "{}() accepts 0 positional sub-patterns ({} given)",
                                name,
                                positional.len()
                            )));
                        }
                        for (attr, pat) in keyword {
                            let value = self.get_attr(subject, attr)?;
                            if !self.pattern_matches(pat, &value, binds, env)? {
                                return Ok(false);
                            }
                        }
                        return Ok(true);
                    }
                }
                let class_value = self.eval(cls, env)?;
                let class = match &class_value {
                    Value::Class(c) => Rc::clone(c),
                    _ => {
                        return Err(NyxError::type_error(format!(
                            "called match pattern must be a type, not '{}'",
                            class_value.type_name()
                        )))
                    }
                };
                let instance = match subject {
                    Value::Instance(inst) => Rc::clone(inst),
                    _ => return Ok(false),
                };
                let subject_class = Rc::clone(&instance.borrow().class);
                if !class_is_subclass(&subject_class, &class) {
                    return Ok(false);
                }
                let match_args = match self.class_lookup(&class, "__match_args__") {
                    Some(Value::Tuple(names)) => names.as_ref().clone(),
                    Some(Value::List(names)) => names.borrow().clone(),
                    _ => Vec::new(),
                };
                if !positional.is_empty() && match_args.is_empty() {
                    return Err(NyxError::type_error(format!(
                        "{}() accepts 0 positional sub-patterns ({} given)",
                        class.name,
                        positional.len()
                    )));
                }
                if positional.len() > match_args.len() {
                    return Err(NyxError::type_error(format!(
                        "{}() accepts {} positional sub-patterns ({} given)",
                        class.name,
                        match_args.len(),
                        positional.len()
                    )));
                }
                for (pat, arg_name) in positional.iter().zip(match_args.iter()) {
                    let arg_name = match arg_name {
                        Value::Str(s) => s.to_string(),
                        _ => continue,
                    };
                    let value = self.get_attr(subject, &arg_name)?;
                    if !self.pattern_matches(pat, &value, binds, env)? {
                        return Ok(false);
                    }
                }
                for (name, pat) in keyword {
                    let value = self.get_attr(subject, name)?;
                    if !self.pattern_matches(pat, &value, binds, env)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    pub fn get_attr(&mut self, value: &Value, name: &str) -> Result<Value, NyxError> {
        match value {
            Value::Instance(inst) => {
                // `x.__class__` is the class object itself, not an attribute.
                if name == "__class__" {
                    return Ok(Value::Class(Rc::clone(&inst.borrow().class)));
                }
                let attr = inst.borrow().attrs.get(name).cloned();
                if let Some(v) = attr {
                    return Ok(v);
                }
                // `BaseException` always defines these, even when a subclass
                // `__init__` never calls `super().__init__()`.
                if inst.borrow().inherits_exception() {
                    match name {
                        "__cause__" | "__context__" | "__traceback__" => return Ok(Value::None),
                        "__suppress_context__" => return Ok(Value::Bool(false)),
                        _ => {}
                    }
                }
                let class = Rc::clone(&inst.borrow().class);
                let mut owner = None;
                for candidate in self.mro(&class) {
                    if candidate.attrs.borrow().contains_key(name) {
                        owner = Some(candidate);
                        break;
                    }
                }
                if let Some(owner) = owner {
                    let attr = self.class_lookup(&class, name).unwrap_or(Value::None);
                    return self.bind_member(&owner, value, attr, name);
                }
                // `__getattr__` is the last resort, called only when normal
                // lookup fails; it is looked up on the class, never on the
                // instance, exactly as CPython does.
                if let Some(hook) = self.class_lookup(&class, "__getattr__") {
                    let callable = self.bind_member(&class, value, hook, "__getattr__")?;
                    return self.call_value(&callable, vec![Value::str(name)], Vec::new());
                }
                Err(NyxError::attribute_error(format!(
                    "'{}' object has no attribute '{}'",
                    class.name, name
                )))
            }
            // Functions carry the metadata CPython exposes, at least the name
            // decorators and tracebacks need.
            Value::Function(f) => match name {
                "__name__" => Ok(Value::str(&f.name)),
                "__doc__" => Ok(Value::None),
                _ => Err(NyxError::attribute_error(format!(
                    "'function' object has no attribute '{}'",
                    name
                ))),
            },
            Value::Class(class) => {
                if name == "__name__" {
                    return Ok(Value::str(&class.name));
                }
                if name == "__bases__" {
                    return Ok(Value::tuple(class.bases.clone()));
                }
                if let Some(v) = self.class_lookup(class, name) {
                    // `C.method` returns the plain function; static and class
                    // methods resolve the same way they do through an instance.
                    return match v {
                        Value::StaticMethod(f) => Ok(Value::Function(f)),
                        Value::ClassMethod(f) => {
                            let _ = f;
                            Ok(Value::BoundMethod(Box::new(value.clone()), name.to_string()))
                        }
                        other => Ok(other),
                    };
                }
                Err(NyxError::attribute_error(format!(
                    "type object '{}' has no attribute '{}'",
                    class.name, name
                )))
            }
            Value::Super(sup) => {
                let start = match &sup.instance {
                    Value::Instance(inst) => Rc::clone(&inst.borrow().class),
                    Value::Class(c) => Rc::clone(c),
                    _ => Rc::clone(&sup.class),
                };
                let order = self.mro(&start);
                let after = order
                    .iter()
                    .position(|c| Rc::ptr_eq(c, &sup.class))
                    .map(|i| i + 1)
                    .unwrap_or(0);
                // Built-in exception classes are bound to `Value::Builtin`, not
                // to class objects, so they never appear in the MRO; the base
                // list has to be walked instead.
                let reaches_builtin_exception = order
                    .iter()
                    .skip(after)
                    .any(|c| is_builtin_exception_name(&c.name) || inherits_builtin_exception(c));
                for candidate in order.into_iter().skip(after) {
                    let found = candidate.attrs.borrow().get(name).cloned();
                    if let Some(attr) = found {
                        if matches!(attr, Value::Function(_)) {
                            // Lookup must restart at `candidate`, not at the
                            // receiver's own class, or `super()` would call the
                            // overriding method again.
                            return Ok(Value::BoundMethodOf(
                                Box::new(sup.instance.clone()),
                                name.to_string(),
                                candidate,
                            ));
                        }
                        return self.bind_member(&candidate, &sup.instance, attr, name);
                    }
                }
                // The chain ends at a built-in exception class, which has real
                // attributes in CPython but no class object here.
                // The class the `super()` was taken from is itself part of the
                // check: `class E(Exception)` has no class-level base at all.
                if is_builtin_exception_name(&sup.class.name)
                    || inherits_builtin_exception(&sup.class)
                    || reaches_builtin_exception
                {
                    if name == "__init__" {
                        return Ok(Value::BoundBuiltin(
                            Box::new(sup.instance.clone()),
                            "__exception_init__".to_string(),
                        ));
                    }
                }
                Err(NyxError::attribute_error(format!(
                    "'super' object has no attribute '{}'",
                    name
                )))
            }
                        Value::Dict(d) if d.borrow().contains(&Value::str("__nyx_module__")) => {
                let found = d.borrow().get(&Value::str(name));
                match found {
                    Some(v) => Ok(v),
                    None => Err(NyxError::attribute_error(format!(
                        "module has no attribute '{}'",
                        name
                    ))),
                }
            }
            // `range` bounds are attributes, not methods.
            Value::Range(start, stop, step) => match name {
                "start" => Ok(Value::Int(*start)),
                "stop" => Ok(Value::Int(*stop)),
                "step" => Ok(Value::Int(*step)),
                _ => Err(NyxError::attribute_error(format!(
                    "'range' object has no attribute '{}'",
                    name
                ))),
            },
            _ => {
                if builtins::has_method(value, name) {
                    return Ok(Value::BoundMethod(Box::new(value.clone()), name.to_string()));
                }
                Err(NyxError::attribute_error(format!(
                    "'{}' object has no attribute '{}'",
                    value.type_name(),
                    name
                )))
            }
        }
    }

    pub fn set_attr(&mut self, obj: &Value, name: &str, value: Value) -> Result<(), NyxError> {
        match obj {
            Value::Instance(inst) => {
                // A property with a setter takes over assignment; every other
                // attribute lands in the instance dict.
                let class = Rc::clone(&inst.borrow().class);
                if let Some(Value::Property(p)) = self.class_lookup(&class, name) {
                    return match &p.fset {
                        Some(setter) => {
                            self.call_value(setter, vec![obj.clone(), value], Vec::new())?;
                            Ok(())
                        }
                        None => Err(NyxError::attribute_error(format!(
                            "property '{}' of '{}' object has no setter",
                            name,
                            inst.borrow().class.name
                        ))),
                    };
                }
                inst.borrow_mut().attrs.insert(name.to_string(), value);
                Ok(())
            }
            Value::Class(class) => {
                class.attrs.borrow_mut().insert(name.to_string(), value);
                Ok(())
            }
            _ => Err(NyxError::attribute_error(format!(
                "'{}' object has no attribute '{}'",
                obj.type_name(),
                name
            ))),
        }
    }

    /// Deletes an instance or class attribute, as `delattr` and `del obj.x` do.
    pub fn del_attr(&mut self, obj: &Value, name: &str) -> Result<(), NyxError> {
        match obj {
            Value::Instance(inst) => {
                let class = Rc::clone(&inst.borrow().class);
                if let Some(Value::Property(p)) = self.class_lookup(&class, name) {
                    return match &p.fdel {
                        Some(deleter) => {
                            self.call_value(deleter, vec![obj.clone()], Vec::new())?;
                            Ok(())
                        }
                        None => Err(NyxError::attribute_error(format!(
                            "property '{}' of '{}' object has no deleter",
                            name, class.name
                        ))),
                    };
                }
                if inst.borrow_mut().attrs.remove(name).is_some() {
                    Ok(())
                } else {
                    Err(NyxError::attribute_error(format!(
                        "'{}' object has no attribute '{}'",
                        class.name, name
                    )))
                }
            }
            Value::Class(class) => {
                if class.attrs.borrow_mut().remove(name).is_some() {
                    Ok(())
                } else {
                    Err(NyxError::attribute_error(format!(
                        "type object '{}' has no attribute '{}'",
                        class.name, name
                    )))
                }
            }
            _ => Err(NyxError::attribute_error(format!(
                "'{}' object has no attribute '{}'",
                obj.type_name(),
                name
            ))),
        }
    }

    pub fn call_method(
        &mut self,
        recv: &Value,
        name: &str,
        args: Vec<Value>,
    ) -> Result<Value, NyxError> {
        match recv {
            Value::Instance(_) => {
                let f = self.get_attr(recv, name)?;
                self.call_value(&f, args, Vec::new())
            }
            _ => builtins::call_method(recv, name, args, Vec::new(), self),
        }
    }
}
impl Interp {
    /// Executes a `with` statement.
    ///
    /// Every manager is entered in order and exited in reverse order. `__exit__`
    /// receives the exception that escaped the body (or three `None`s), and a
    /// truthy result suppresses it. Contexts are remembered rather than
    /// re-evaluated, so `with open(x) as f` registers one manager per item.
    pub fn exec_with(
        &mut self,
        items: &[nyx_frontend::ast::WithItem],
        body: &[Stmt],
        env: &Env,
    ) -> Result<Control, NyxError> {
        let mut entered: Vec<Value> = Vec::new();
        let mut failure: Option<NyxError> = None;
        for item in items {
            let ctx = match self.eval(&item.context, env) {
                Ok(ctx) => ctx,
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            };
            match self.call_method(&ctx, "__enter__", Vec::new()) {
                Ok(value) => {
                    entered.push(ctx);
                    if let Some(t) = &item.target {
                        if let Err(e) = self.assign(t, value, env) {
                            failure = Some(e);
                            break;
                        }
                    }
                }
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        let mut result = match failure {
            Some(e) => Err(e),
            None => self.exec_block(body, env),
        };
        for ctx in entered.into_iter().rev() {
            let (ty, value) = match &result {
                Ok(_) => (Value::None, Value::None),
                Err(e) => match &e.instance {
                    Some(Value::Instance(inst)) => {
                        let class = Value::Class(Rc::clone(&inst.borrow().class));
                        (class, Value::Instance(Rc::clone(inst)))
                    }
                    Some(other) => (Value::str(&e.class), other.clone()),
                    None => (Value::str(&e.class), Value::str(&e.message)),
                },
            };
            match self.call_method(&ctx, "__exit__", vec![ty, value, Value::None]) {
                Ok(suppressed) => {
                    if result.is_err() && suppressed.is_truthy() {
                        result = Ok(Control::Normal);
                    }
                }
                Err(exit_error) => {
                    if result.is_err() {
                        result = Err(exit_error);
                    }
                }
            }
        }
        result
    }

    pub fn iter_values(&mut self, v: &Value) -> Result<Vec<Value>, NyxError> {
        match v {
            Value::List(items) => Ok(items.borrow().clone()),
            Value::Tuple(items) => Ok(items.as_ref().clone()),
            Value::Set(items) => Ok(items.borrow().clone()),
            Value::Dict(d) => Ok(d.borrow().entries.iter().map(|(k, _)| k.clone()).collect()),
            Value::Range(start, stop, step) => {
                let n = range_len(*start, *stop, *step);
                if n > 50_000_000 {
                    return Err(NyxError::runtime_error("range is too large to materialise"));
                }
                let mut out = Vec::with_capacity(n as usize);
                let mut cur = *start;
                if *step > 0 {
                    while cur < *stop {
                        out.push(Value::Int(cur));
                        cur += *step;
                    }
                } else if *step < 0 {
                    while cur > *stop {
                        out.push(Value::Int(cur));
                        cur += *step;
                    }
                }
                Ok(out)
            }
            Value::Str(s) => Ok(s.chars().map(|c| Value::str(&c.to_string())).collect()),
            // A class that defines `__iter__` but no `__next__` is not an
            // iterator itself, so `for`/`list()`/unpacking ask `__iter__` for
            // the iterator first. This keeps iterables that return a separate
            // iterator object working.
            Value::Instance(_)
                if self.get_attr(v, "__next__").is_err()
                    && self.get_attr(v, "__iter__").is_ok() =>
            {
                let method = self.get_attr(v, "__iter__")?;
                let iterator = self.call_value(&method, Vec::new(), Vec::new())?;
                if is_identical(&iterator, v) {
                    return Err(NyxError::type_error(format!(
                        "'{}' object is not iterable",
                        v.type_name()
                    )));
                }
                self.iter_values(&iterator)
            }
            // A user object that implements the iterator protocol is drained
            // here: `__iter__` first (when present) and then `__next__` until
            // it raises `StopIteration`.
            Value::Instance(_) => {
                let mut cursor = v.clone();
                if self.get_attr(&cursor, "__iter__").is_ok() {
                    let method = self.get_attr(&cursor, "__iter__")?;
                    cursor = self.call_value(&method, Vec::new(), Vec::new())?;
                }
                if self.get_attr(&cursor, "__next__").is_err() {
                    // CPython's fallback for objects that only define
                    // `__getitem__`: call it with 0, 1, 2, ... until it raises
                    // `IndexError`. This is how `list(v)` works for a class
                    // that behaves like a sequence.
                    let Ok(getitem) = self.get_attr(&cursor, "__getitem__") else {
                        return Err(NyxError::type_error(format!(
                            "'{}' object is not iterable",
                            v.type_name()
                        )));
                    };
                    let mut out: Vec<Value> = Vec::new();
                    let mut index: i64 = 0;
                    loop {
                        match self.call_value(&getitem, vec![Value::Int(index)], Vec::new()) {
                            Ok(item) => {
                                out.push(item);
                                if out.len() > 50_000_000 {
                                    return Err(NyxError::runtime_error(
                                        "iterator is too large to materialise",
                                    ));
                                }
                            }
                            Err(e) if e.class == "IndexError" => break,
                            Err(e) => return Err(e),
                        }
                        index += 1;
                        self.steps += 1;
                        if self.steps > self.step_limit {
                            return Err(NyxError::runtime_error(
                                "step limit exceeded; possible infinite loop",
                            ));
                        }
                    }
                    return Ok(out);
                }
                let mut out: Vec<Value> = Vec::new();
                loop {
                    let next = self.get_attr(&cursor, "__next__")?;
                    match self.call_value(&next, Vec::new(), Vec::new()) {
                        Ok(item) => {
                            out.push(item);
                            if out.len() > 50_000_000 {
                                return Err(NyxError::runtime_error(
                                    "iterator is too large to materialise",
                                ));
                            }
                        }
                        Err(e) if e.class == "StopIteration" => break,
                        Err(e) => return Err(e),
                    }
                    self.steps += 1;
                    if self.steps > self.step_limit {
                        return Err(NyxError::runtime_error(
                            "step limit exceeded; possible infinite loop",
                        ));
                    }
                }
                Ok(out)
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object is not iterable",
                v.type_name()
            ))),
        }
    }

    fn normalize_index(&self, index: &Value, len: usize) -> Result<usize, NyxError> {
        let raw = match index {
            Value::Int(i) => *i,
            Value::Bool(b) => *b as i64,
            _ => {
                return Err(NyxError::type_error(format!(
                    "indices must be integers, not '{}'",
                    index.type_name()
                )))
            }
        };
        let n = len as i64;
        let mut i = raw;
        if i < 0 {
            i += n;
        }
        if i < 0 || i >= n {
            return Err(NyxError::index_error("list index out of range"));
        }
        Ok(i as usize)
    }

    pub fn index_get(&mut self, obj: &Value, index: &Value) -> Result<Value, NyxError> {
        if let Value::Instance(_) = obj {
            if let Ok(method) = self.get_attr(obj, "__getitem__") {
                return self.call_value(&method, vec![index.clone()], Vec::new());
            }
        }
        match obj {
            Value::List(items) => {
                let items = items.borrow();
                let i = self.normalize_index(index, items.len())?;
                Ok(items[i].clone())
            }
            Value::Tuple(items) => {
                let i = self.normalize_index(index, items.len())?;
                Ok(items[i].clone())
            }
            Value::Str(s) => {
                let chars: Vec<char> = s.chars().collect();
                let i = self.normalize_index(index, chars.len())?;
                Ok(Value::str(&chars[i].to_string()))
            }
            // `range(0, 10, 2)[3]` indexes the sequence without building it.
            Value::Range(start, stop, step) => {
                let len = range_len(*start, *stop, *step);
                let index = match index {
                    Value::Bool(b) => *b as i64,
                    Value::Int(i) => *i,
                    other => {
                        return Err(NyxError::type_error(format!(
                            "range indices must be integers, not '{}'",
                            other.type_name()
                        )))
                    }
                };
                let idx = if index < 0 { index + len } else { index };
                if idx < 0 || idx >= len {
                    return Err(NyxError::index_error("range object index out of range"));
                }
                Ok(Value::Int(*start + idx * *step))
            }
            Value::Dict(d) => {
                let d = d.borrow();
                match d.get(index) {
                    Some(v) => Ok(v),
                    None => Err(NyxError::key_error_with(
                        index.clone(),
                        builtins::repr_value(self, index)?,
                    )),
                }
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object is not subscriptable",
                obj.type_name()
            ))),
        }
    }

    pub fn index_set(&mut self, obj: &Value, index: &Value, value: Value) -> Result<(), NyxError> {
        if let Value::Instance(_) = obj {
            if let Ok(method) = self.get_attr(obj, "__setitem__") {
                self.call_value(&method, vec![index.clone(), value], Vec::new())?;
                return Ok(());
            }
        }
        match obj {
            Value::List(items) => {
                let len = items.borrow().len();
                let i = self.normalize_index(index, len)?;
                items.borrow_mut()[i] = value;
                Ok(())
            }
            Value::Dict(d) => {
                d.borrow_mut().insert_checked(index.clone(), value)?;
                Ok(())
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object does not support item assignment",
                obj.type_name()
            ))),
        }
    }

    pub fn slice_value(
        &mut self,
        obj: &Value,
        lower: Option<Value>,
        upper: Option<Value>,
        step: Option<Value>,
    ) -> Result<Value, NyxError> {
        let step_raw = step.clone();
        let step = match step {
            Some(Value::Int(i)) => {
                if i == 0 {
                    return Err(NyxError::value_error("slice step cannot be zero"));
                }
                i
            }
            Some(v) => {
                return Err(NyxError::type_error(format!(
                    "slice indices must be integers, not '{}'",
                    v.type_name()
                )))
            }
            None => 1,
        };
        let as_int = |v: &Value| -> Result<i64, NyxError> {
            match v {
                Value::Int(i) => Ok(*i),
                Value::Bool(b) => Ok(*b as i64),
                _ => Err(NyxError::type_error("slice indices must be integers")),
            }
        };
        let (items, is_str, is_tuple) = match obj {
            Value::List(items) => (items.borrow().clone(), false, false),
            Value::Tuple(items) => (items.as_ref().clone(), false, true),
            Value::Str(s) => {
                let chars: Vec<Value> = s.chars().map(|c| Value::str(&c.to_string())).collect();
                (chars, true, false)
            }
            // The items are only used for the length and the non-range path;
            // a range slice is rebuilt from its bounds below.
            Value::Range(a, b, st) => {
                let len = range_len(*a, *b, *st) as usize;
                (vec![Value::None; len], false, false)
            }
            _ => {
                return Err(NyxError::type_error(format!(
                    "'{}' object is not subscriptable",
                    obj.type_name()
                )))
            }
        };
        let seq: Vec<Value> = match obj {
            Value::Str(s) => s.chars().map(|c| Value::str(&c.to_string())).collect(),
            _ => items.clone(),
        };
        let n = seq.len() as i64;
        let lo_raw = match &lower {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    0
                } else {
                    n - 1
                }
            }
        };
        let hi_raw = match &upper {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    n
                } else {
                    -n - 1
                }
            }
        };
        let clamp = |mut i: i64, low: i64, high: i64| -> i64 {
            if i < 0 {
                i += n;
            }
            if i < low {
                i = low;
            }
            if i > high {
                i = high;
            }
            i
        };
        let mut out: Vec<Value> = Vec::new();
        if let Some(v) = self.slice_range(obj, &lower, &upper, &step_raw) {
            return Ok(v);
        }
        if step > 0 {
            let start = clamp(lo_raw, 0, n);
            let stop = clamp(hi_raw, 0, n);
            {
                let mut i = start;
                while i < stop {
                    out.push(seq[i as usize].clone());
                    i += step;
                }
            }
        } else {
            let mut start = if lo_raw < 0 { lo_raw + n } else { lo_raw };
            if start >= n {
                start = n - 1;
            }
            let mut stop = if hi_raw < 0 { hi_raw + n } else { hi_raw };
            if stop < -1 {
                stop = -1;
            }
            {
                let mut i = start;
                while i > stop {
                    if i >= 0 && i < n {
                        out.push(seq[i as usize].clone());
                    }
                    i += step;
                }
            }
        }
        if is_str {
            let joined: String = out.iter().map(|v| v.to_display()).collect();
            return Ok(Value::str(&joined));
        }
        if is_tuple {
            return Ok(Value::tuple(out));
        }
        Ok(Value::list(out))
    }
    /// `range(a, b, s)[lo:hi:k]` as the equivalent range, or `None` when `obj`
    /// is not a range. A range slice never materialises its items.
    fn slice_range(
        &self,
        obj: &Value,
        lower: &Option<Value>,
        upper: &Option<Value>,
        step: &Option<Value>,
    ) -> Option<Value> {
        let Value::Range(start, stop, range_step) = obj else {
            return None;
        };
        // Destructure to plain integers; the arithmetic below is signed and
        // must not mix `i64` with `&i64`.
        let (range_start, range_step) = (*start, *range_step);
        let len = range_len(range_start, *stop, range_step);
        let (lo, hi, stride) = self.slice_bounds(len, lower, upper, step).ok()?;
        // CPython maps the adjusted indices back through the original range:
        // `range(a, b, s)[i:j:k]` is `range(a + i*s, a + j*s, s*k)`, so
        // `range(10)[::2]` is `range(0, 10, 2)` and `range(10)[1:8:3]` is
        // `range(1, 8, 3)`. Items are never materialised.
        let new_start = range_start + lo * range_step;
        let new_stop = range_start + hi * range_step;
        Some(Value::Range(new_start, new_stop, range_step * stride))
    }

    /// Normalised `(start, stop, step)` for a slice over a sequence of `n` items.
    fn slice_bounds(
        &self,
        n: i64,
        lower: &Option<Value>,
        upper: &Option<Value>,
        step: &Option<Value>,
    ) -> Result<(i64, i64, i64), NyxError> {
        let as_int = |v: &Value| -> Result<i64, NyxError> {
            match v {
                Value::Int(i) => Ok(*i),
                Value::Bool(b) => Ok(*b as i64),
                _ => Err(NyxError::type_error("slice indices must be integers")),
            }
        };
        let step = match step {
            Some(v) => {
                let s = as_int(v)?;
                if s == 0 {
                    return Err(NyxError::value_error("slice step cannot be zero"));
                }
                s
            }
            None => 1,
        };
        let clamp = |mut i: i64, low: i64, high: i64| -> i64 {
            if i < 0 {
                i += n;
            }
            i.max(low).min(high)
        };
        let lo_raw = match lower {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    0
                } else {
                    n - 1
                }
            }
        };
        let hi_raw = match upper {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    n
                } else {
                    -n - 1
                }
            }
        };
        if step > 0 {
            Ok((clamp(lo_raw, 0, n), clamp(hi_raw, 0, n), step))
        } else {
            let mut start = if lo_raw < 0 { lo_raw + n } else { lo_raw };
            if start >= n {
                start = n - 1;
            }
            let mut stop = if hi_raw < 0 { hi_raw + n } else { hi_raw };
            if stop < -1 {
                stop = -1;
            }
            Ok((start, stop, step))
        }
    }

    /// Indices touched by a slice, in slice order.
    fn slice_targets(
        &self,
        n: usize,
        lower: &Option<Value>,
        upper: &Option<Value>,
        step: &Option<Value>,
    ) -> Result<Vec<usize>, NyxError> {
        let (start, stop, step) = self.slice_bounds(n as i64, lower, upper, step)?;
        let mut out = Vec::new();
        let mut i = start;
        if step > 0 {
            while i < stop {
                if i >= 0 && (i as usize) < n {
                    out.push(i as usize);
                }
                i += step;
            }
        } else {
            while i > stop {
                if i >= 0 && (i as usize) < n {
                    out.push(i as usize);
                }
                i += step;
            }
        }
        Ok(out)
    }

    /// `seq[a:b] = value` and `seq[a:b:c] = value` for lists.
    pub fn slice_assign(
        &mut self,
        obj: &Value,
        lower: Option<Value>,
        upper: Option<Value>,
        step: Option<Value>,
        value: Value,
    ) -> Result<(), NyxError> {
        let items = match obj {
            Value::List(items) => items,
            _ => {
                return Err(NyxError::type_error(format!(
                    "'{}' object does not support slice assignment",
                    obj.type_name()
                )))
            }
        };
        let n = items.borrow().len();
        let replacement = self.iter_values(&value)?;
        let (_, _, step_value) = self.slice_bounds(n as i64, &lower, &upper, &step)?;
        if step_value == 1 {
            let (start, stop, _) = self.slice_bounds(n as i64, &lower, &upper, &None)?;
            let start = start as usize;
            let stop = (stop as usize).max(start);
            items.borrow_mut().splice(start..stop, replacement);
            return Ok(());
        }
        let targets = self.slice_targets(n, &lower, &upper, &step)?;
        if targets.len() != replacement.len() {
            return Err(NyxError::value_error(format!(
                "attempt to assign sequence of size {} to extended slice of size {}",
                replacement.len(),
                targets.len()
            )));
        }
        let mut list = items.borrow_mut();
        for (index, new_value) in targets.iter().zip(replacement.into_iter()) {
            list[*index] = new_value;
        }
        Ok(())
    }

    /// `del seq[a:b]` and `del seq[a:b:c]` for lists.
    pub fn slice_delete(
        &mut self,
        obj: &Value,
        lower: Option<Value>,
        upper: Option<Value>,
        step: Option<Value>,
    ) -> Result<(), NyxError> {
        let items = match obj {
            Value::List(items) => items,
            _ => {
                return Err(NyxError::type_error(format!(
                    "'{}' object does not support item deletion",
                    obj.type_name()
                )))
            }
        };
        let n = items.borrow().len();
        let mut targets = self.slice_targets(n, &lower, &upper, &step)?;
        targets.sort_unstable();
        let mut list = items.borrow_mut();
        for index in targets.into_iter().rev() {
            list.remove(index);
        }
        Ok(())
    }

    /// Operator overloading: `__add__` on the left operand, then the reflected
    /// `__radd__` on the right operand.
    fn operator_dunder(&mut self, op: &BinOp, l: &Value, r: &Value) -> Option<Result<Value, NyxError>> {
        if !matches!(l, Value::Instance(_)) && !matches!(r, Value::Instance(_)) {
            return None;
        }
        let (forward, reflected) = match op {
            BinOp::Add => ("__add__", "__radd__"),
            BinOp::Sub => ("__sub__", "__rsub__"),
            BinOp::Mul => ("__mul__", "__rmul__"),
            BinOp::Div => ("__truediv__", "__rtruediv__"),
            BinOp::FloorDiv => ("__floordiv__", "__rfloordiv__"),
            BinOp::Mod => ("__mod__", "__rmod__"),
            BinOp::Pow => ("__pow__", "__rpow__"),
            BinOp::BitAnd => ("__and__", "__rand__"),
            BinOp::BitOr => ("__or__", "__ror__"),
            BinOp::BitXor => ("__xor__", "__rxor__"),
            BinOp::LShift => ("__lshift__", "__rlshift__"),
            BinOp::RShift => ("__rshift__", "__rrshift__"),
            BinOp::MatMul => ("__matmul__", "__rmatmul__"),
        };
        if let Ok(method) = self.get_attr(l, forward) {
            return Some(self.call_value(&method, vec![r.clone()], Vec::new()));
        }
        if let Ok(method) = self.get_attr(r, reflected) {
            return Some(self.call_value(&method, vec![l.clone()], Vec::new()));
        }
        None
    }

    pub fn binop(&mut self, op: BinOp, l: &Value, r: &Value) -> Result<Value, NyxError> {
        // PEP 584 dict union: `a | b | c` never needs the dict dunders on an
        // instance, so it is handled before operator overloading is consulted.
        if let (BinOp::BitOr, Value::Dict(a), Value::Dict(b)) = (&op, l, r) {
            let mut merged = Dict::new();
            for (k, v) in a.borrow().entries.iter() {
                merged.insert_checked(k.clone(), v.clone())?;
            }
            for (k, v) in b.borrow().entries.iter() {
                merged.insert_checked(k.clone(), v.clone())?;
            }
            return Ok(Value::Dict(Rc::new(RefCell::new(merged))));
        }
        if let Some(result) = self.operator_dunder(&op, l, r) {
            return result;
        }
        match op {
            BinOp::Add => match (l, r) {
                (Value::Int(a), Value::Int(b)) => match a.checked_add(*b) {
                    Some(v) => Ok(Value::Int(v)),
                    None => Err(NyxError::new("OverflowError", "integer overflow")),
                },
                (Value::Str(a), Value::Str(b)) => {
                    let mut s = String::with_capacity(a.len() + b.len());
                    s.push_str(a);
                    s.push_str(b);
                    Ok(Value::str(&s))
                }
                (Value::List(a), Value::List(b)) => {
                    let mut v = a.borrow().clone();
                    v.extend(b.borrow().iter().cloned());
                    Ok(Value::list(v))
                }
                (Value::Tuple(a), Value::Tuple(b)) => {
                    let mut v = a.as_ref().clone();
                    v.extend(b.iter().cloned());
                    Ok(Value::tuple(v))
                }
                // CPython has a dedicated message for the string case.
                (Value::Str(_), other) => Err(NyxError::type_error(format!(
                    "can only concatenate str (not \"{}\") to str",
                    other.type_name()
                ))),
                _ => numeric(op, l, r),
            },
            BinOp::Mod => {
                if let (Value::Str(fmt), other) = (l, r) {
                    let values = match other {
                        Value::Tuple(items) => items.as_ref().clone(),
                        single => vec![single.clone()],
                    };
                    return Ok(Value::str(&percent_format(fmt, &values)?));
                }
                numeric(op, l, r)
            }
            BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::FloorDiv | BinOp::Pow => {
                if let (Value::Set(a), Value::Set(b)) = (l, r) {
                    let _ = (a, b);
                    return Ok(Value::set(self.union_of(&op, l, r)?));
                }
                if let BinOp::Mul = op {
                    if let (Value::Str(s), Value::Int(n)) = (l, r) {
                        return Ok(Value::str(&s.repeat((*n).max(0) as usize)));
                    }
                    if let (Value::Int(n), Value::Str(s)) = (l, r) {
                        return Ok(Value::str(&s.repeat((*n).max(0) as usize)));
                    }
                    // Sequence repetition is symmetric: `[1] * 2` and `2 * [1]`.
                    let repeat = |l: &Value, r: &Value| -> Option<(Vec<Value>, i64, bool)> {
                        let (seq, n, is_tuple) = match (l, r) {
                            (Value::List(items), Value::Int(n)) => {
                                (items.borrow().clone(), *n, false)
                            }
                            (Value::Int(n), Value::List(items)) => {
                                (items.borrow().clone(), *n, false)
                            }
                            (Value::Tuple(items), Value::Int(n)) => {
                                (items.as_ref().clone(), *n, true)
                            }
                            (Value::Int(n), Value::Tuple(items)) => {
                                (items.as_ref().clone(), *n, true)
                            }
                            _ => return None,
                        };
                        Some((seq, n, is_tuple))
                    };
                    if let Some((base, n, is_tuple)) = repeat(l, r) {
                        let mut out = Vec::new();
                        for _ in 0..n.max(0) {
                            out.extend(base.iter().cloned());
                        }
                        return Ok(if is_tuple { Value::tuple(out) } else { Value::list(out) });
                    }
                }
                numeric(op, l, r)
            }
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::LShift | BinOp::RShift => {
                if let (Value::Set(_), Value::Set(_)) = (l, r) {
                    if matches!(op, BinOp::LShift | BinOp::RShift) {
                        return Err(NyxError::type_error(format!(
                            "unsupported operand type(s) for {}: 'set' and 'set'",
                            op_symbol(op)
                        )));
                    }
                    return Ok(Value::set(self.union_of(&op, l, r)?));
                }
                let a = as_int(l)?;
                let b = as_int(r)?;
                Ok(Value::Int(match op {
                    BinOp::BitAnd => a & b,
                    BinOp::BitOr => a | b,
                    BinOp::BitXor => a ^ b,
                    BinOp::LShift => {
                        if b < 0 {
                            return Err(NyxError::value_error("negative shift count"));
                        }
                        if b >= 64 {
                            0
                        } else {
                            a.wrapping_shl(b as u32)
                        }
                    }
                    BinOp::RShift => {
                        if b < 0 {
                            return Err(NyxError::value_error("negative shift count"));
                        }
                        if b >= 64 {
                            if a < 0 { -1 } else { 0 }
                        } else {
                            a >> b
                        }
                    }
                    _ => unreachable!(),
                }))
            }
            BinOp::MatMul => Err(NyxError::new(
                "NotImplementedError",
                "the @ operator requires the numeric stack, which is not implemented yet",
            )),
        }
    }

    pub fn compare(&mut self, op: CmpOp, l: &Value, r: &Value) -> Result<bool, NyxError> {
        // Rich comparison methods win over structural equality, as in CPython.
        let dunder = match op {
            CmpOp::Eq => Some("__eq__"),
            CmpOp::NotEq => Some("__ne__"),
            CmpOp::Lt => Some("__lt__"),
            CmpOp::LtE => Some("__le__"),
            CmpOp::Gt => Some("__gt__"),
            CmpOp::GtE => Some("__ge__"),
            _ => None,
        };
        if let (Some(name), Value::Instance(_)) = (dunder, l) {
            if let Ok(method) = self.get_attr(l, name) {
                let result = self.call_value(&method, vec![r.clone()], Vec::new())?;
                return Ok(result.is_truthy());
            }
        }
        match op {
            CmpOp::Eq => Ok(l.eq_value(r)),
            CmpOp::NotEq => Ok(!l.eq_value(r)),
            CmpOp::Is => Ok(is_identical(l, r)),
            CmpOp::IsNot => Ok(!is_identical(l, r)),
            CmpOp::In => self.contains(r, l),
            CmpOp::NotIn => Ok(!self.contains(r, l)?),
            CmpOp::Lt | CmpOp::LtE | CmpOp::Gt | CmpOp::GtE => {
                // Sets compare by subset/superset, not by element order.
                if let (Value::Set(a), Value::Set(b)) = (l, r) {
                    let a = a.borrow();
                    let b = b.borrow();
                    let subset = a.iter().all(|x| b.iter().any(|y| x.eq_value(y)));
                    let superset = b.iter().all(|y| a.iter().any(|x| x.eq_value(y)));
                    return Ok(match op {
                        CmpOp::Lt => a.len() < b.len() && subset,
                        CmpOp::LtE => subset,
                        CmpOp::Gt => a.len() > b.len() && superset,
                        CmpOp::GtE => superset,
                        _ => unreachable!(),
                    });
                }
                let ord = cmp_values(l, r).ok_or_else(|| {
                    NyxError::type_error(format!(
                        "'<' not supported between instances of '{}' and '{}'",
                        l.type_name(),
                        r.type_name()
                    ))
                })?;
                Ok(match op {
                    CmpOp::Lt => ord == Ordering::Less,
                    CmpOp::LtE => ord != Ordering::Greater,
                    CmpOp::Gt => ord == Ordering::Greater,
                    CmpOp::GtE => ord != Ordering::Less,
                    _ => unreachable!(),
                })
            }
        }
    }

    pub fn contains(&mut self, container: &Value, item: &Value) -> Result<bool, NyxError> {
        if let Value::Instance(_) = container {
            if let Ok(method) = self.get_attr(container, "__contains__") {
                let result = self.call_value(&method, vec![item.clone()], Vec::new())?;
                return Ok(result.is_truthy());
            }
            // Fall back to iteration, like CPython's `in` without `__contains__`.
            let items = self.iter_values(container)?;
            return Ok(items.iter().any(|v| v.eq_value(item)));
        }
        match container {
            Value::Str(s) => match item {
                Value::Str(needle) => Ok(s.contains(&**needle)),
                _ => Err(NyxError::type_error("'in <string>' requires string as left operand")),
            },
            Value::List(items) => Ok(items.borrow().iter().any(|v| v.eq_value(item))),
            Value::Tuple(items) => Ok(items.iter().any(|v| v.eq_value(item))),
            Value::Set(items) => Ok(items.borrow().iter().any(|v| v.eq_value(item))),
            Value::Dict(d) => Ok(d.borrow().contains(item)),
            Value::Range(start, stop, step) => match item {
                Value::Int(i) => {
                    if *step > 0 {
                        Ok(*i >= *start && *i < *stop && (*i - *start) % *step == 0)
                    } else {
                        Ok(*i <= *start && *i > *stop && (*start - *i) % (-*step) == 0)
                    }
                }
                _ => Ok(false),
            },
            _ => Err(NyxError::type_error(format!(
                "argument of type '{}' is not iterable",
                container.type_name()
            ))),
        }
    }

    pub fn format_spec(&mut self, v: &Value, spec: &str) -> Result<String, NyxError> {
        builtins::format_with_spec(v, spec)
    }

    fn handler_matches(&mut self, h: &ExceptHandler, err: &NyxError) -> Result<bool, NyxError> {
        let ty = match &h.ty {
            None => return Ok(true),
            Some(t) => t,
        };
        // `except` matches the raised class and all of its ancestors, including
        // the built-in hierarchy (`except ArithmeticError` catches
        // ZeroDivisionError) and any user class descended from it.
        let matches = |name: &str| -> bool {
            name == err.class
                || err.chain.iter().any(|c| c == name)
                || builtin_name_is_subclass(&err.class, name)
        };
        let name = match &ty.kind {
            ExprKind::Name(n) => n.clone(),
            ExprKind::Attribute(_, n) => n.clone(),
            ExprKind::Tuple(items) => {
                for item in items {
                    if let ExprKind::Name(n) = &item.kind {
                        if matches(n) {
                            return Ok(true);
                        }
                    }
                }
                return Ok(false);
            }
            _ => return Ok(true),
        };
        Ok(matches(&name))
    }

    /// `raise ...`, kept out of `exec_stmt` so the giant statement match keeps
    /// a small stack frame: this interpreter is a recursive evaluator, and
    /// every Python call nests several Rust frames.
    #[inline(never)]
    fn exec_raise(&mut self, exc: &Option<Expr>, cause: &Option<Expr>, env: &Env) -> Exec {
        let cause_value = match cause {
            Some(c) => {
                let v = self.eval(c, env)?;
                if !matches!(&v, Value::None) && !is_exception_value(&v) {
                    return Err(NyxError::type_error(
                        "exception causes must derive from BaseException",
                    ));
                }
                Some(v)
            }
            None => None,
        };
        match exc {
            Some(e) => {
                let v = self.eval(e, env)?;
                self.set_exception_chain(&v, cause_value.as_ref());
                Err(self.value_to_error(&v))
            }
            // A bare `raise` re-raises the exception the innermost `except`
            // handler is processing.
            None => match self.handling.last().cloned() {
                Some(active) => Err(self.value_to_error(&active)),
                None => Err(NyxError::runtime_error("No active exception to reraise")),
            },
        }
    }

    /// `try`/`except`/`else`/`finally`, kept out of `exec_stmt` for the same
    /// stack-frame reason as `exec_raise`.
    #[inline(never)]
    fn exec_try(
        &mut self,
        body: &[Stmt],
        handlers: &[ExceptHandler],
        orelse: &[Stmt],
        finally: &[Stmt],
        env: &Env,
    ) -> Exec {
        let first = self.exec_block(body, env);
        let mut result = match first {
            Ok(Control::Normal) => self.exec_block(orelse, env),
            Ok(other) => Ok(other),
            Err(e) => {
                let mut handled = None;
                for h in handlers {
                    if self.handler_matches(h, &e)? {
                        let caught = self.error_to_value(&e);
                        if let Some(name) = &h.name {
                            env.define(name, caught.clone());
                        }
                        self.handling.push(caught);
                        handled = Some(self.exec_block(&h.body, env));
                        self.handling.pop();
                        break;
                    }
                }
                match handled {
                    Some(r) => r,
                    None => Err(e),
                }
            }
        };
        let fin = self.exec_block(finally, env);
        if let Ok(Control::Return(v)) = fin {
            result = Ok(Control::Return(v));
        } else if let Err(e) = fin {
            return Err(e);
        }
        result
    }

    /// Record CPython's exception chaining: a `raise` inside an `except` block
    /// keeps the handled exception as `__context__`, while
    /// `raise ... from ...` sets `__cause__` (and `from None` suppresses the
    /// context display).
    fn set_exception_chain(&self, value: &Value, cause: Option<&Value>) {
        let Value::Instance(inst) = value else {
            return;
        };
        let mut inst = inst.borrow_mut();
        match cause {
            Some(c) => {
                inst.attrs.insert("__cause__".to_string(), c.clone());
                inst.attrs
                    .insert("__suppress_context__".to_string(), Value::Bool(true));
            }
            None => {
                if let Some(ctx) = self.handling.last() {
                    inst.attrs.insert("__context__".to_string(), ctx.clone());
                }
            }
        }
    }

    fn value_to_error(&mut self, v: &Value) -> NyxError {
        match v {
            // `raise ValueError` (the class itself) carries no message.
            Value::Builtin(b) if crate::value::BUILTIN_EXCEPTIONS.contains(&b.name) => {
                NyxError::new(b.name, "")
            }
            Value::Class(c) if inherits_builtin_exception(c) => NyxError::new(&c.name, ""),
            Value::Instance(inst) => {
                let (class, args, chain) = {
                    let inst = inst.borrow();
                    let mut chain = Vec::new();
                    collect_class_names(&inst.class, &mut chain);
                    (
                        inst.class.name.clone(),
                        inst.attrs.get("args").cloned(),
                        chain,
                    )
                };
                let mut err = NyxError::new(&class, exception_message(args));
                err.chain = chain;
                err.instance = Some(v.clone());
                err
            }
            Value::Str(s) => NyxError::new("RuntimeError", s.to_string()),
            _ => NyxError::new("RuntimeError", v.to_display()),
        }
    }

    fn error_to_value(&mut self, e: &NyxError) -> Value {
        // A raised user exception keeps its identity, so `except E as x` binds
        // the object CPython would bind (attributes and all).
        if let Some(value) = &e.instance {
            return value.clone();
        }
        // Built-in exceptions become real objects too: `e.args`, `str(e)`,
        // `repr(e)` and `type(e).__name__` all behave as in CPython, and a
        // later `raise e` still re-raises the same class.
        let class = builtin_exception_class(&e.class);
        let args = if let Some(args) = &e.args {
            args.clone()
        } else if e.message.is_empty() {
            Value::tuple(Vec::new())
        } else {
            Value::tuple(vec![Value::str(&e.message)])
        };
        class
            .attrs
            .borrow_mut()
            .insert("args".to_string(), args.clone());
        let mut attrs = std::collections::HashMap::new();
        attrs.insert("args".to_string(), args);
        Value::Instance(Rc::new(RefCell::new(Instance { class, attrs })))
    }
}

/// `%` formatting for strings: `"%s-%d" % ("x", 3)`. A deliberately small,
/// well-defined subset; unsupported conversions are an error, not a guess.
fn percent_format(fmt: &str, values: &[Value]) -> Result<String, NyxError> {
    let mut out = String::new();
    let mut used = 0usize;
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut spec = String::new();
        loop {
            match chars.next() {
                Some(next) => {
                    spec.push(next);
                    if next.is_alphabetic() || next == '%' {
                        break;
                    }
                }
                None => return Err(NyxError::value_error("incomplete format specifier")),
            }
        }
        let conversion = spec.chars().last().unwrap_or('s');
        if conversion == '%' {
            out.push('%');
            continue;
        }
        let value = values.get(used).ok_or_else(|| {
            NyxError::type_error("not enough arguments for format string".to_string())
        })?;
        used += 1;
        let flags = spec.get(..spec.len() - 1).unwrap_or("").to_string();
        let conversion = if conversion == 'r' || conversion == 'a' { 's' } else { conversion };
        let numeric = !matches!(conversion, 's');
        let mut body = match conversion {
            's' => value.to_display(),
            'd' | 'i' => match value {
                Value::Int(_) | Value::Bool(_) => as_int(value)?.to_string(),
                _ => {
                    return Err(NyxError::type_error(format!(
                        "%{} format: a real number is required, not {}",
                        conversion,
                        value.type_name()
                    )))
                }
            },
            'f' | 'e' | 'E' => {
                let number = as_float(value)?;
                let precision = flags
                    .split('.')
                    .nth(1)
                    .and_then(|p| p.parse::<usize>().ok())
                    .unwrap_or(6);
                match conversion {
                    'f' => format!("{:.*}", precision, number),
                    'E' => format!("{:.*E}", precision, number),
                    _ => format!("{:.*e}", precision, number),
                }
            }
            'x' | 'X' | 'o' => {
                let n = as_int(value)?;
                match conversion {
                    'x' => format!("{:x}", n),
                    'X' => format!("{:X}", n),
                    _ => format!("{:o}", n),
                }
            }
            other => {
                return Err(NyxError::value_error(format!(
                    "unsupported format character '{}'",
                    other
                )))
            }
        };
        // `%+d` and `% d` force a sign on a non-negative number.
        if numeric && !body.starts_with('-') {
            if flags.contains('+') {
                body.insert(0, '+');
            } else if flags.contains(' ') {
                body.insert(0, ' ');
            }
        }
        let width = flags
            .trim_start_matches(['-', '0', '+', ' '])
            .split('.')
            .next()
            .and_then(|w| w.parse::<usize>().ok());
        let padded = match width {
            Some(w) if body.chars().count() < w => {
                let pad = w - body.chars().count();
                let fill = if flags.contains('0') && !flags.contains('-') { '0' } else { ' ' };
                if flags.contains('-') {
                    format!("{}{}", body, fill.to_string().repeat(pad))
                } else if fill == '0' {
                    // Zero padding follows the sign: `%+05d` is `+0005`.
                    let (sign, rest) = match body.chars().next() {
                        Some(c @ ('+' | '-' | ' ')) => {
                            (c.to_string(), body[c.len_utf8()..].to_string())
                        }
                        _ => (String::new(), body.clone()),
                    };
                    format!("{}{}{}", sign, fill.to_string().repeat(pad), rest)
                } else {
                    format!("{}{}", fill.to_string().repeat(pad), body)
                }
            }
            _ => body,
        };
        out.push_str(&padded);
    }
    if used < values.len() {
        return Err(NyxError::type_error(
            "not all arguments converted during string formatting".to_string(),
        ));
    }
    Ok(out)
}
pub fn as_int(v: &Value) -> Result<i64, NyxError> {
    match v {
        Value::Int(i) => Ok(*i),
        Value::Bool(b) => Ok(*b as i64),
        _ => Err(NyxError::type_error(format!(
            "'{}' object cannot be interpreted as an integer",
            v.type_name()
        ))),
    }
}

pub fn as_float(v: &Value) -> Result<f64, NyxError> {
    match v {
        Value::Int(i) => Ok(*i as f64),
        Value::Float(f) => Ok(*f),
        Value::Bool(b) => Ok(*b as i64 as f64),
        _ => Err(NyxError::type_error(format!(
            "must be real number, not {}",
            v.type_name()
        ))),
    }
}

pub fn is_number(v: &Value) -> bool {
    matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_))
}

pub fn is_identical(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::None, Value::None) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Range(x1, x2, x3), Value::Range(y1, y2, y3)) => x1 == y1 && x2 == y2 && x3 == y3,
        (Value::Function(x), Value::Function(y)) => Rc::ptr_eq(x, y),
        (Value::Builtin(x), Value::Builtin(y)) => x.name == y.name,
        (Value::Class(x), Value::Class(y)) => Rc::ptr_eq(x, y),
        (Value::Instance(x), Value::Instance(y)) => Rc::ptr_eq(x, y),
        (Value::Tuple(x), Value::Tuple(y)) => Rc::ptr_eq(x, y),
        _ => a.eq_value(b),
    }
}

pub fn cmp_values(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some(x.cmp(y)),
        (Value::Float(x), Value::Float(y)) => x.partial_cmp(y),
        (Value::Int(x), Value::Float(y)) => (*x as f64).partial_cmp(y),
        (Value::Float(x), Value::Int(y)) => x.partial_cmp(&(*y as f64)),
        (Value::Bool(x), Value::Bool(y)) => Some(x.cmp(y)),
        (Value::Str(x), Value::Str(y)) => Some(x.cmp(y)),
        (Value::List(x), Value::List(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            seq_cmp(&x, &y)
        }
        (Value::Tuple(x), Value::Tuple(y)) => seq_cmp(x, y),
        _ => None,
    }
}

fn seq_cmp(a: &[Value], b: &[Value]) -> Option<Ordering> {
    for (x, y) in a.iter().zip(b.iter()) {
        match cmp_values(x, y)? {
            Ordering::Equal => continue,
            other => return Some(other),
        }
    }
    Some(a.len().cmp(&b.len()))
}

pub fn numeric(op: BinOp, l: &Value, r: &Value) -> Result<Value, NyxError> {
    if !is_number(l) || !is_number(r) {
        return Err(NyxError::type_error(format!(
            "unsupported operand type(s) for {}: '{}' and '{}'",
            op_symbol(op),
            l.type_name(),
            r.type_name()
        )));
    }
    let both_int =
        matches!(l, Value::Int(_) | Value::Bool(_)) && matches!(r, Value::Int(_) | Value::Bool(_));
    if both_int {
        let a = as_int(l)?;
        let b = as_int(r)?;
        return match op {
            BinOp::Add => a
                .checked_add(b)
                .map(Value::Int)
                .ok_or_else(|| NyxError::new("OverflowError", "integer overflow")),
            BinOp::Sub => a
                .checked_sub(b)
                .map(Value::Int)
                .ok_or_else(|| NyxError::new("OverflowError", "integer overflow")),
            BinOp::Mul => a
                .checked_mul(b)
                .map(Value::Int)
                .ok_or_else(|| NyxError::new("OverflowError", "integer overflow")),
            BinOp::Div => {
                if b == 0 {
                    Err(NyxError::zero_division())
                } else {
                    Ok(Value::Float(a as f64 / b as f64))
                }
            }
            BinOp::FloorDiv | BinOp::Mod => {
                if b == 0 {
                    return Err(NyxError::zero_division());
                }
                // Python rounds towards minus infinity and the remainder takes
                // the sign of the divisor, which is not what `div_euclid` and
                // `rem_euclid` do for a negative divisor. Widening to i128 also
                // catches the one overflowing quotient, i64::MIN // -1.
                let (wide_a, wide_b) = (a as i128, b as i128);
                let mut rem = wide_a.rem_euclid(wide_b.abs());
                if wide_b < 0 && rem != 0 {
                    rem -= wide_b.abs();
                }
                let value = if matches!(op, BinOp::Mod) {
                    rem
                } else {
                    (wide_a - rem) / wide_b
                };
                i64::try_from(value)
                    .map(Value::Int)
                    .map_err(|_| NyxError::new("OverflowError", "integer overflow"))
            }
            BinOp::Pow => {
                if b < 0 {
                    Ok(Value::Float((a as f64).powi(b as i32)))
                } else if b > u32::MAX as i64 {
                    Err(NyxError::new("OverflowError", "integer overflow"))
                } else {
                    a.checked_pow(b as u32)
                        .map(Value::Int)
                        .ok_or_else(|| NyxError::new("OverflowError", "integer overflow"))
                }
            }
            _ => Err(NyxError::runtime_error("unsupported integer operator")),
        };
    }
    let a = as_float(l)?;
    let b = as_float(r)?;
    match op {
        BinOp::Add => Ok(Value::Float(a + b)),
        BinOp::Sub => Ok(Value::Float(a - b)),
        BinOp::Mul => Ok(Value::Float(a * b)),
        BinOp::Div => {
            if b == 0.0 {
                Err(NyxError::zero_division())
            } else {
                Ok(Value::Float(a / b))
            }
        }
        BinOp::FloorDiv => {
            if b == 0.0 {
                Err(NyxError::zero_division())
            } else {
                Ok(Value::Float((a / b).floor()))
            }
        }
        BinOp::Mod => {
            if b == 0.0 {
                Err(NyxError::zero_division())
            } else {
                Ok(Value::Float(a - b * (a / b).floor()))
            }
        }
        BinOp::Pow => Ok(Value::Float(a.powf(b))),
        _ => Err(NyxError::runtime_error("unsupported float operator")),
    }
}

pub fn op_symbol(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::FloorDiv => "//",
        BinOp::Mod => "%",
        BinOp::Pow => "**",
        BinOp::MatMul => "@",
        BinOp::BitAnd => "&",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::LShift => "<<",
        BinOp::RShift => ">>",
    }
}

pub fn range_len(start: i64, stop: i64, step: i64) -> i64 {
    if step > 0 {
        if stop > start {
            (stop - start + step - 1) / step
        } else {
            0
        }
    } else if step < 0 {
        if start > stop {
            (start - stop - step - 1) / (-step)
        } else {
            0
        }
    } else {
        0
    }
}
fn exception_message(args: Option<Value>) -> String {
    match args {
        Some(Value::Tuple(items)) => match items.len() {
            0 => String::new(),
            1 => items[0].to_display(),
            _ => items.iter().map(|v| v.to_display()).collect::<Vec<_>>().join(", "),
        },
        Some(other) => other.to_display(),
        None => String::new(),
    }
}

/// Equality used by structural patterns: `==` semantics for scalars and
/// element-wise for containers.
fn values_equal(a: &Value, b: &Value) -> bool {
    a.eq_value(b)
}

/// Match a built-in type pattern such as `str()`, `int()` or `object()`.
/// Returns `None` when `name` is not a built-in type name.
fn builtin_type_matches(name: &str, subject: &Value) -> Option<bool> {
    let matched = match name {
        "object" => true,
        "str" => matches!(subject, Value::Str(_)),
        // `bool` is a subclass of `int` in CPython.
        "int" => matches!(subject, Value::Int(_) | Value::Bool(_)),
        "bool" => matches!(subject, Value::Bool(_)),
        "float" => matches!(subject, Value::Float(_)),
        "list" => matches!(subject, Value::List(_)),
        "tuple" => matches!(subject, Value::Tuple(_)),
        "dict" => matches!(subject, Value::Dict(_)),
        "set" => matches!(subject, Value::Set(_)),
        "range" => matches!(subject, Value::Range(..)),
        "type" => matches!(subject, Value::Class(_)),
        _ => return None,
    };
    Some(matched)
}

/// Is `class` equal to, or derived from, `target`?
/// Names of the built-in exception classes this tier ships.
fn is_builtin_exception_name(name: &str) -> bool {
    crate::value::BUILTIN_EXCEPTIONS.contains(&name)
}

/// True when the value can be raised: an exception instance, class or the
/// built-in exception name.
fn is_exception_value(v: &Value) -> bool {
    match v {
        Value::Instance(i) => i.borrow().inherits_exception(),
        Value::Builtin(b) => crate::value::BUILTIN_EXCEPTIONS.contains(&b.name),
        Value::Class(c) => inherits_builtin_exception(c),
        _ => false,
    }
}

/// Base-class names of `class`, innermost first, including built-in bases.
pub fn collect_class_names_public(class: &Rc<Class>, out: &mut Vec<String>) {
    collect_class_names(class, out)
}

fn collect_class_names(class: &Rc<Class>, out: &mut Vec<String>) {
    for base in &class.bases {
        match base {
            Value::Class(c) => {
                out.push(c.name.clone());
                collect_class_names(c, out);
            }
            Value::Builtin(b) => out.push(b.name.to_string()),
            _ => {}
        }
    }
}

/// True when the class (or one of its bases) inherits a built-in exception.
fn inherits_builtin_exception(class: &Rc<Class>) -> bool {
    for base in &class.bases {
        match base {
            Value::Builtin(b) => {
                if is_builtin_exception_name(b.name) {
                    return true;
                }
            }
            Value::Class(c) => {
                if is_builtin_exception_name(&c.name) || inherits_builtin_exception(c) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub fn class_is_subclass(class: &Rc<Class>, target: &Rc<Class>) -> bool {
    // Synthetic built-in classes are recreated on demand, so identity alone is
    // not enough: compare their names, but only for built-in exceptions, so two
    // unrelated user classes that happen to share a name stay distinct.
    if Rc::ptr_eq(class, target)
        || (class.name == target.name && is_builtin_exception_name(&class.name))
    {
        return true;
    }
    // A synthetic built-in exception class keeps its ancestors as names.
    let builtin_bases = class.attrs.borrow().get("__nyx_builtin_base__").cloned();
    if let Some(Value::List(names)) = builtin_bases {
        let hit = names
            .borrow()
            .iter()
            .any(|n| matches!(n, Value::Str(s) if &**s == target.name));
        if hit {
            return true;
        }
    }
    for base in &class.bases {
        match base {
            Value::Class(b) if class_is_subclass(b, target) => return true,
            // `class E(ValueError)` stores the base as a built-in name, so a
            // synthetic class stands in for the built-in hierarchy.
            Value::Builtin(b) => {
                if builtin_name_is_subclass(b.name, &target.name) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Parent of each built-in exception, as in CPython's hierarchy.
pub fn builtin_exception_base(name: &str) -> Option<&'static str> {
    Some(match name {
        "BaseException" => return None,
        "Exception" => "BaseException",
        "SystemExit" => "BaseException",
        "StopIteration" | "ArithmeticError" | "LookupError" | "RuntimeError"
        | "AttributeError" | "NameError" | "UnicodeError" | "TypeError"
        | "ValueError" | "AssertionError" | "NotImplementedError" | "ImportError"
        | "OSError" => "Exception",
        "ZeroDivisionError" | "OverflowError" | "FloatingPointError" => "ArithmeticError",
        "IndexError" | "KeyError" => "LookupError",
        "RecursionError" => "RuntimeError",
        _ => "Exception",
    })
}

/// A stand-in class for a built-in exception name, used so `isinstance` and
/// `issubclass` can walk the built-in hierarchy. The ancestors are recorded in
/// `__nyx_builtin_base__` because a built-in class cannot be a `Value::Class`
/// base.
pub fn builtin_exception_class(name: &str) -> Rc<Class> {
    let class = Class {
        name: name.to_string(),
        bases: Vec::new(),
        attrs: RefCell::new(std::collections::HashMap::new()),
    };
    let mut bases = Vec::new();
    let mut current = name;
    while let Some(parent) = builtin_exception_base(current) {
        bases.push(Value::str(parent));
        current = parent;
    }
    class
        .attrs
        .borrow_mut()
        .insert("__nyx_builtin_base__".to_string(), Value::list(bases));
    Rc::new(class)
}

/// True when `sub` names the same built-in exception as, or a subclass of, `name`.
pub fn builtin_name_is_subclass(sub: &str, name: &str) -> bool {
    name == "BaseException"
        || class_is_subclass(&builtin_exception_class(sub), &builtin_exception_class(name))
}

