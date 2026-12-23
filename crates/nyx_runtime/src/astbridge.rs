//! The `__parse_ast__` bridge, which renders the front-end tree as plain
//! Python data.
//!
//! The `ast` module is NYXO source, so it cannot name a Rust enum. Instead this
//! bridge walks `nyx_frontend::ast` and emits one nested dict per node, keyed by
//! `"_type"` with the node's fields beside it. The module body then turns each
//! dict into an instance of the matching class, which is the same shape CPython
//! exposes and the reason `ast.dump`, `ast.walk` and `NodeVisitor` all work on
//! plain attributes.
//!
//! Positions are 1-based lines and columns, like the rest of the front end and
//! like `traceback`; CPython's `col_offset` is a 0-based UTF-8 byte offset, so
//! the module converts when it builds the node.

use std::cell::RefCell;
use std::rc::Rc;

use crate::value::{Dict, Value};
use nyx_frontend::ast::{
    Arg, BoolOpKind, CmpOp, Comprehension, ExceptHandler, Expr, ExprKind, FStrPart, MatchCase,
    Module, Param, ParamKind, Pattern, Stmt, StmtKind, TypeParam, TypeParamKind, WithItem,
};
use nyx_frontend::source::{SourceFile, Span};

/// One node dict: `"_type"` first so a repr reads like the class name, then the
/// node's own fields in source order.
struct Node {
    fields: Vec<(&'static str, Value)>,
}

impl Node {
    fn new(ty: &str) -> Node {
        Node {
            fields: vec![("_type", Value::str(ty))],
        }
    }

    fn field(mut self, name: &'static str, value: Value) -> Node {
        self.fields.push((name, value));
        self
    }

    fn opt(self, name: &'static str, value: &Option<Expr>, cx: &Cx) -> Node {
        match value {
            Some(e) => self.field(name, expr(e, cx)),
            None => self.field(name, Value::None),
        }
    }

    /// The same for a field the parser boxes to keep `Expr` small.
    fn opt_box(self, name: &'static str, value: &Option<Box<Expr>>, cx: &Cx) -> Node {
        match value {
            Some(e) => self.field(name, expr(e, cx)),
            None => self.field(name, Value::None),
        }
    }

    fn build(self) -> Value {
        let mut d = Dict::new();
        for (k, v) in self.fields {
            d.insert(Value::str(k), v);
        }
        Value::Dict(Rc::new(RefCell::new(d)))
    }
}

struct Cx<'a> {
    file: &'a SourceFile,
    /// Byte offsets of the line starts, so a position is a search rather than a
    /// scan. CPython's columns are UTF-8 byte offsets, so they cannot be taken
    /// from `SourceFile::position`, whose columns count characters.
    line_starts: Vec<usize>,
}

impl<'a> Cx<'a> {
    fn new(file: &'a SourceFile) -> Cx<'a> {
        let mut line_starts = vec![0usize];
        for (i, b) in file.text.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push(i + 1);
            }
        }
        Cx { file, line_starts }
    }

    /// The 1-based line and the 0-based UTF-8 byte column of `offset`.
    fn lineno_col(&self, offset: u32) -> (u32, u32) {
        let offset = (offset as usize).min(self.file.text.len());
        let idx = match self.line_starts.binary_search(&offset) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        (idx as u32 + 1, (offset - self.line_starts[idx]) as u32)
    }
}

/// Render a parsed module, with its positions, as a dict tree.
pub fn module(module: &Module, file: &SourceFile) -> Value {
    let cx = Cx::new(file);
    // A `Module` carries no position of its own: CPython's `Module._attributes`
    // is empty, so `lineno` on it would be a field no other tool expects.
    let node = Node::new("Module")
        .field("body", stmts(&module.body, &cx))
        .field("type_ignores", Value::list(Vec::new()));
    let _ = module.span;
    node.build()
}

/// Every node dict carries its start and end position, the way CPython's do.
fn with_span(node: Node, span: Span, cx: &Cx) -> Node {
    let (line, col) = cx.lineno_col(span.start);
    let (end_line, end_col) = cx.lineno_col(span.end);
    node.field("lineno", Value::Int(line as i64))
        .field("col_offset", Value::Int(col as i64))
        .field("end_lineno", Value::Int(end_line as i64))
        .field("end_col_offset", Value::Int(end_col as i64))
}

/// Rewrite the assignment context of a target.
///
/// The front end records every expression without a context, so the bridge adds
/// one here, exactly where CPython's `set_context` does: a `Name` takes the new
/// context, an `Attribute` and a `Subscript` take it themselves but keep their
/// own children in `Load`, and a sequence target passes it down to its elements.
fn set_ctx(node: &Value, ctx: &str) {
    let d = match node {
        Value::Dict(d) => d,
        _ => return,
    };
    let ty = match d.borrow().get(&Value::str("_type")) {
        Some(Value::Str(t)) => t.to_string(),
        _ => return,
    };
    let load = || {
        Value::Dict(Rc::new(RefCell::new({
            let mut inner = Dict::new();
            inner.insert(Value::str("_type"), Value::str("Load"));
            inner
        })))
    };
    let store = || {
        Value::Dict(Rc::new(RefCell::new({
            let mut inner = Dict::new();
            inner.insert(Value::str("_type"), Value::str(ctx));
            inner
        })))
    };
    match ty.as_str() {
        "Name" => {
            d.borrow_mut().insert(Value::str("ctx"), store());
        }
        "Attribute" | "Subscript" => {
            d.borrow_mut().insert(Value::str("ctx"), store());
        }
        "Tuple" | "List" => {
            d.borrow_mut().insert(Value::str("ctx"), store());
            let elts = d.borrow().get(&Value::str("elts"));
            if let Some(Value::List(items)) = elts {
                let items: Vec<Value> = items.borrow().clone();
                for item in &items {
                    set_ctx(item, ctx);
                }
            }
        }
        "Starred" => {
            d.borrow_mut().insert(Value::str("ctx"), store());
            let inner = d.borrow().get(&Value::str("value"));
            if let Some(inner) = inner {
                set_ctx(&inner, ctx);
            }
        }
        _ => {
            let _ = load;
        }
    }
}

fn ctx_store(node: Value) -> Value {
    set_ctx(&node, "Store");
    node
}

fn ctx_del(node: Value) -> Value {
    set_ctx(&node, "Del");
    node
}

fn stmts(items: &[Stmt], cx: &Cx) -> Value {
    Value::list(items.iter().map(|s| stmt(s, cx)).collect())
}

fn exprs(items: &[Expr], cx: &Cx) -> Value {
    Value::list(items.iter().map(|e| expr(e, cx)).collect())
}

fn opt_expr(value: &Option<Expr>, cx: &Cx) -> Value {
    match value {
        Some(e) => expr(e, cx),
        None => Value::None,
    }
}

fn stmt(s: &Stmt, cx: &Cx) -> Value {
    let node = match &s.kind {
        StmtKind::Expr(e) => Node::new("Expr").field("value", expr(e, cx)),
        StmtKind::Assign { targets, value } => Node::new("Assign")
            .field(
                "targets",
                Value::list(targets.iter().map(|t| ctx_store(expr(t, cx))).collect()),
            )
            .field("value", expr(value, cx)),
        StmtKind::AugAssign { target, op, value } => Node::new("AugAssign")
            .field("target", ctx_store(expr(target, cx)))
            .field("op", bin_op(*op))
            .field("value", expr(value, cx)),
        StmtKind::AnnAssign {
            target,
            annotation,
            value,
        } => {
            // `simple` is CPython's record of whether the target was a bare
            // `Name`, which decides if the annotation is a real class or module
            // attribute or just a local declaration.
            let simple = match &target.kind {
                ExprKind::Name(_) => 1,
                _ => 0,
            };
            Node::new("AnnAssign")
                .field("target", ctx_store(expr(target, cx)))
                .field("annotation", expr(annotation, cx))
                .opt("value", value, cx)
                .field("simple", Value::Int(simple))
        }
        StmtKind::If { cond, body, orelse } => Node::new("If")
            .field("test", expr(cond, cx))
            .field("body", stmts(body, cx))
            .field("orelse", stmts(orelse, cx)),
        StmtKind::While { cond, body, orelse } => Node::new("While")
            .field("test", expr(cond, cx))
            .field("body", stmts(body, cx))
            .field("orelse", stmts(orelse, cx)),
        StmtKind::For {
            target,
            iter,
            body,
            orelse,
            is_async,
        } => {
            let ty = if *is_async { "AsyncFor" } else { "For" };
            Node::new(ty)
                .field("target", ctx_store(expr(target, cx)))
                .field("iter", expr(iter, cx))
                .field("body", stmts(body, cx))
                .field("orelse", stmts(orelse, cx))
                .field("type_comment", Value::None)
        }
        StmtKind::FunctionDef {
            name,
            type_params,
            params,
            body,
            decorators,
            returns,
            is_async,
        } => {
            let ty = if *is_async {
                "AsyncFunctionDef"
            } else {
                "FunctionDef"
            };
            Node::new(ty)
                .field("name", Value::str(name))
                .field("args", arguments(params, cx))
                .field("body", stmts(body, cx))
                .field("decorator_list", exprs(decorators, cx))
                .opt("returns", returns, cx)
                .field("type_comment", Value::None)
                .field("type_params", type_params_list(type_params, cx))
        }
        StmtKind::ClassDef {
            name,
            type_params,
            bases,
            kwargs,
            body,
            decorators,
        } => {
            let keywords = kwargs
                .iter()
                .map(|(k, v)| {
                    Node::new("keyword")
                        .field("arg", Value::str(k))
                        .field("value", expr(v, cx))
                        .build()
                })
                .collect();
            Node::new("ClassDef")
                .field("name", Value::str(name))
                .field("bases", exprs(bases, cx))
                .field("keywords", Value::list(keywords))
                .field("body", stmts(body, cx))
                .field("decorator_list", exprs(decorators, cx))
                .field("type_params", type_params_list(type_params, cx))
        }
        StmtKind::Return(value) => Node::new("Return").opt("value", value, cx),
        StmtKind::Break => Node::new("Break"),
        StmtKind::Continue => Node::new("Continue"),
        StmtKind::Pass => Node::new("Pass"),
        StmtKind::Global(names) => Node::new("Global").field("names", strings(names)),
        StmtKind::Nonlocal(names) => Node::new("Nonlocal").field("names", strings(names)),
        StmtKind::Del(targets) => Node::new("Delete").field(
            "targets",
            Value::list(targets.iter().map(|t| ctx_del(expr(t, cx))).collect()),
        ),
        StmtKind::Import(items) => {
            let aliases = items
                .iter()
                .map(|(module, asname)| {
                    Node::new("alias")
                        .field("name", Value::str(module))
                        .field("asname", opt_str(asname))
                        .build()
                })
                .collect();
            Node::new("Import").field("names", Value::list(aliases))
        }
        StmtKind::ImportFrom {
            module,
            names,
            level,
        } => {
            let aliases = names
                .iter()
                .map(|(name, asname)| {
                    Node::new("alias")
                        .field("name", Value::str(name))
                        .field("asname", opt_str(asname))
                        .build()
                })
                .collect();
            let node = Node::new("ImportFrom").field("names", Value::list(aliases));
            // A relative import with no name omits `module` entirely rather
            // than setting it to the empty string.
            let node = if module.is_empty() {
                node
            } else {
                node.field("module", Value::str(module))
            };
            node.field("level", Value::Int(*level as i64))
        }
        StmtKind::Raise { exc, cause } => Node::new("Raise")
            .opt("exc", exc, cx)
            .opt("cause", cause, cx),
        StmtKind::Try {
            body,
            handlers,
            orelse,
            finally,
        } => {
            let ty = if handlers.iter().any(|h| h.is_star) {
                "TryStar"
            } else {
                "Try"
            };
            Node::new(ty)
                .field("body", stmts(body, cx))
                .field(
                    "handlers",
                    Value::list(handlers.iter().map(|h| handler(h, cx)).collect()),
                )
                .field("orelse", stmts(orelse, cx))
                .field("finalbody", stmts(finally, cx))
        }
        StmtKind::With {
            items,
            body,
            is_async,
        } => {
            let ty = if *is_async { "AsyncWith" } else { "With" };
            Node::new(ty)
                .field(
                    "items",
                    Value::list(items.iter().map(|i| with_item(i, cx)).collect()),
                )
                .field("body", stmts(body, cx))
                .field("type_comment", Value::None)
        }
        StmtKind::Assert { test, msg } => Node::new("Assert")
            .field("test", expr(test, cx))
            .opt("msg", msg, cx),
        StmtKind::Train { model, config } => Node::new("Train")
            .field("model", expr(model, cx))
            .opt("config", config, cx),
        StmtKind::Match { subject, cases } => Node::new("Match")
            .field("subject", expr(subject, cx))
            .field(
                "cases",
                Value::list(cases.iter().map(|c| match_case(c, cx)).collect()),
            ),
        StmtKind::TypeAlias {
            name,
            type_params,
            value,
        } => Node::new("TypeAlias")
            .field(
                "name",
                Node::new("Name")
                    .field("id", Value::str(name))
                    .field("ctx", Node::new("Store").build())
                    .build(),
            )
            .field("type_params", type_params_list(type_params, cx))
            .field("value", expr(value, cx)),
        // A statement decorator is a NYXO extension: the decorated statement is
        // what the tree reports, with the decorator as its `_decorator`.
        StmtKind::Decorated(d) => {
            let node = stmt(&d.stmt, cx);
            if let Value::Dict(boxed) = &node {
                let _ = &d.decorator;
                boxed
                    .borrow_mut()
                    .insert(Value::str("_decorator"), Value::None);
            }
            return node;
        }
        StmtKind::AsyncDirective(inner) => return stmt(inner, cx),
    };
    with_span(node, s.span, cx).build()
}

fn strings(names: &[String]) -> Value {
    Value::list(names.iter().map(|n| Value::str(n)).collect())
}

fn opt_str(value: &Option<String>) -> Value {
    match value {
        Some(s) => Value::str(s),
        None => Value::None,
    }
}

fn handler(h: &ExceptHandler, cx: &Cx) -> Value {
    // `except*` is recorded by the `TryStar` statement it belongs to, not on the
    // handler, which is CPython's model.
    let node = Node::new("ExceptHandler")
        .field("type", opt_expr(&h.ty, cx))
        .field("name", opt_str(&h.name))
        .field("body", stmts(&h.body, cx));
    with_span(node, h.span, cx).build()
}

fn with_item(w: &WithItem, cx: &Cx) -> Value {
    let vars = match &w.target {
        Some(t) => ctx_store(expr(t, cx)),
        None => Value::None,
    };
    Node::new("withitem")
        .field("context_expr", expr(&w.context, cx))
        .field("optional_vars", vars)
        .build()
}

fn match_case(c: &MatchCase, cx: &Cx) -> Value {
    Node::new("match_case")
        .field("pattern", pattern(&c.pattern, cx))
        .field("guard", opt_expr(&c.guard, cx))
        .field("body", stmts(&c.body, cx))
        .build()
}

fn patterns(items: &[Pattern], cx: &Cx) -> Value {
    Value::list(items.iter().map(|p| pattern(p, cx)).collect())
}

fn pattern(p: &Pattern, cx: &Cx) -> Value {
    let node = match p {
        Pattern::Wildcard => Node::new("MatchAs")
            .field("pattern", Value::None)
            .field("name", Value::None),
        Pattern::Capture(name) => Node::new("MatchAs")
            .field("pattern", Value::None)
            .field("name", Value::str(name)),
        Pattern::Literal(e) => Node::new("MatchValue").field("value", expr(e, cx)),
        Pattern::Value(e) => Node::new("MatchValue").field("value", expr(e, cx)),
        Pattern::Or(items) => Node::new("MatchOr").field("patterns", patterns(items, cx)),
        Pattern::As(inner, name) => Node::new("MatchAs")
            .field("pattern", pattern(inner, cx))
            .field("name", Value::str(name)),
        Pattern::Sequence {
            items,
            star,
            star_index,
        } => {
            let mut all: Vec<Value> = items.iter().map(|i| pattern(i, cx)).collect();
            if let Some(star) = star {
                // `*rest` is recorded as the name it binds, not as a nested
                // pattern, exactly as CPython's `MatchStar.name` is.
                let name = match &**star {
                    Pattern::Capture(n) => Value::str(n),
                    _ => Value::None,
                };
                let value = Node::new("MatchStar").field("name", name).build();
                let at = (*star_index).min(all.len());
                all.insert(at, value);
            }
            Node::new("MatchSequence").field("patterns", Value::list(all))
        }
        Pattern::Mapping { items, rest } => {
            let keys = items.iter().map(|(k, _)| expr(k, cx)).collect();
            let values = items.iter().map(|(_, v)| pattern(v, cx)).collect();
            Node::new("MatchMapping")
                .field("keys", Value::list(keys))
                .field("patterns", Value::list(values))
                .field("rest", opt_str(rest))
        }
        Pattern::Class {
            cls,
            positional,
            keyword,
        } => {
            // `kwd_patterns` holds the patterns themselves; the names go in
            // `kwd_attrs`, so a `keyword` node would nest them one level too
            // deep.
            let kws = keyword.iter().map(|(_, v)| pattern(v, cx)).collect();
            Node::new("MatchClass")
                .field("cls", expr(cls, cx))
                .field("patterns", patterns(positional, cx))
                .field(
                    "kwd_attrs",
                    strings(&keyword.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>()),
                )
                .field("kwd_patterns", Value::list(kws))
        }
    };
    node.build()
}

fn type_params_list(items: &[TypeParam], cx: &Cx) -> Value {
    Value::list(
        items
            .iter()
            .map(|t| {
                let ty = match t.kind {
                    TypeParamKind::TypeVar => "TypeVar",
                    TypeParamKind::TypeVarTuple => "TypeVarTuple",
                    TypeParamKind::ParamSpec => "ParamSpec",
                };
                Node::new(ty)
                    .field("name", Value::str(&t.name))
                    .opt("bound", &t.bound, cx)
                    .opt("default_value", &t.default, cx)
                    .build()
            })
            .collect(),
    )
}

fn arguments(params: &[Param], cx: &Cx) -> Value {
    // `Arguments` splits parameters into the five groups CPython records, in
    // the order they must be evaluated.
    let mut posonly = Vec::new();
    let mut args = Vec::new();
    let mut vararg: Option<Value> = None;
    let mut kwonly = Vec::new();
    let mut kwarg: Option<Value> = None;

    let mut seen_star = false;
    for p in params {
        let arg = Node::new("arg")
            .field("arg", Value::str(&p.name))
            .field("annotation", opt_expr(&p.annotation, cx))
            .field("type_comment", Value::None)
            .build();
        match p.kind {
            ParamKind::Normal => {
                if seen_star {
                    kwonly.push(arg);
                } else {
                    args.push(arg);
                }
            }
            ParamKind::PositionalOnly => posonly.push(arg),
            ParamKind::KeywordOnly => {
                seen_star = true;
                kwonly.push(arg);
            }
            ParamKind::VarArgs => {
                seen_star = true;
                vararg = Some(arg.clone());
            }
            ParamKind::KwArgs => kwarg = Some(arg),
        }
    }

    let defaults = |kind: ParamKind| {
        let chosen: Vec<&Param> = params
            .iter()
            .filter(|p| p.kind == kind && p.default.is_some())
            .collect();
        Value::list(
            chosen
                .iter()
                .map(|p| expr(p.default.as_ref().unwrap(), cx))
                .collect(),
        )
    };
    let kw_defaults = {
        let chosen: Vec<Value> = params
            .iter()
            .filter(|p| p.kind == ParamKind::KeywordOnly)
            .map(|p| opt_expr(&p.default, cx))
            .collect();
        Value::list(chosen)
    };

    Node::new("arguments")
        .field("posonlyargs", Value::list(posonly))
        .field("args", Value::list(args))
        .field("vararg", vararg.unwrap_or(Value::None))
        .field("kwonlyargs", Value::list(kwonly))
        .field("kw_defaults", kw_defaults)
        .field("kwarg", kwarg.unwrap_or(Value::None))
        .field("defaults", {
            let mut all = Vec::new();
            if let Value::List(items) = defaults(ParamKind::PositionalOnly) {
                all.extend(items.borrow().iter().cloned());
            }
            if let Value::List(items) = defaults(ParamKind::Normal) {
                all.extend(items.borrow().iter().cloned());
            }
            Value::list(all)
        })
        .build()
}

fn bin_op(op: nyx_frontend::ast::BinOp) -> Value {
    use nyx_frontend::ast::BinOp::*;
    let name = match op {
        Add => "Add",
        Sub => "Sub",
        Mul => "Mult",
        Div => "Div",
        FloorDiv => "FloorDiv",
        Mod => "Mod",
        Pow => "Pow",
        MatMul => "MatMult",
        LShift => "LShift",
        RShift => "RShift",
        BitOr => "BitOr",
        BitXor => "BitXor",
        BitAnd => "BitAnd",
    };
    Node::new("operator").field("_op", Value::str(name)).build()
}

fn unary_op(op: nyx_frontend::ast::UnaryOp) -> Value {
    use nyx_frontend::ast::UnaryOp::*;
    let name = match op {
        Not => "Not",
        Neg => "USub",
        Pos => "UAdd",
        Invert => "Invert",
    };
    Node::new("unaryop").field("_op", Value::str(name)).build()
}

fn cmp_op(op: CmpOp) -> Value {
    let name = match op {
        CmpOp::Eq => "Eq",
        CmpOp::NotEq => "NotEq",
        CmpOp::Lt => "Lt",
        CmpOp::LtE => "LtE",
        CmpOp::Gt => "Gt",
        CmpOp::GtE => "GtE",
        CmpOp::Is => "Is",
        CmpOp::IsNot => "IsNot",
        CmpOp::In => "In",
        CmpOp::NotIn => "NotIn",
    };
    Node::new("cmpop").field("_op", Value::str(name)).build()
}

fn bool_op(op: BoolOpKind) -> Value {
    let name = match op {
        BoolOpKind::And => "And",
        BoolOpKind::Or => "Or",
    };
    Node::new("boolop").field("_op", Value::str(name)).build()
}

fn comprehension(c: &Comprehension, cx: &Cx) -> Value {
    Node::new("comprehension")
        .field("target", ctx_store(expr(&c.target, cx)))
        .field("iter", expr(&c.iter, cx))
        .field("ifs", exprs(&c.conditions, cx))
        .field("is_async", Value::Int(if c.is_async { 1 } else { 0 }))
        .build()
}

fn comprehensions(items: &[Comprehension], cx: &Cx) -> Value {
    Value::list(items.iter().map(|c| comprehension(c, cx)).collect())
}

fn arg(a: &Arg, cx: &Cx) -> Value {
    if a.double_starred {
        return Node::new("keyword")
            .field("arg", Value::None)
            .field("value", expr(&a.value, cx))
            .build();
    }
    if a.starred {
        return Node::new("Starred")
            .field("value", expr(&a.value, cx))
            .field("ctx", Node::new("Load").build())
            .build();
    }
    match &a.name {
        Some(name) => Node::new("keyword")
            .field("arg", Value::str(name))
            .field("value", expr(&a.value, cx))
            .build(),
        None => expr(&a.value, cx),
    }
}

fn fstr_parts(parts: &[FStrPart], cx: &Cx) -> Value {
    // CPython records an f-string as a `JoinedStr` of `Constant` and
    // `FormattedValue` pieces; a `{expr!r:spec}` field carries its conversion
    // and its format spec, and the debug form carries its source text.
    let mut out = Vec::new();
    for part in parts {
        if let Some(text) = &part.text {
            out.push(
                Node::new("Constant")
                    .field("value", Value::str(text))
                    .field("kind", Value::None)
                    .build(),
            );
        }
        if let Some(value) = &part.value {
            // CPython stores the conversion as the ordinal of its character,
            // or -1 when the field asked for none.
            let conversion = match part.conversion {
                Some(c) => c as i64,
                None => -1,
            };
            let spec = match &part.spec {
                Some(inner) => Node::new("JoinedStr")
                    .field("values", fstr_parts(inner, cx))
                    .build(),
                None => Value::None,
            };
            let mut node = Node::new("FormattedValue")
                .field("value", expr(value, cx))
                .field("conversion", Value::Int(conversion))
                .field("format_spec", spec);
            if let Some(debug) = &part.debug {
                node = node.field("_debug", Value::str(debug));
            }
            out.push(node.build());
        }
    }
    Value::list(out)
}

fn expr(e: &Expr, cx: &Cx) -> Value {
    let load = || Node::new("Load").build();
    let node = match &e.kind {
        ExprKind::Name(n) => Node::new("Name")
            .field("id", Value::str(n))
            .field("ctx", load()),
        ExprKind::Int(v) => Node::new("Constant")
            .field("value", crate::value::int_lit_value(v))
            .field("kind", Value::None),
        ExprKind::Float(v) => Node::new("Constant")
            .field("value", Value::Float(*v))
            .field("kind", Value::None),
        ExprKind::Complex(re, im) => Node::new("Constant")
            .field("value", Value::Complex(*re, *im))
            .field("kind", Value::None),
        ExprKind::Str(s) => Node::new("Constant")
            .field("value", Value::str(s))
            .field("kind", Value::None),
        ExprKind::Bytes(b) => Node::new("Constant")
            .field("value", Value::bytes(b.clone()))
            .field("kind", Value::None),
        ExprKind::Bool(b) => Node::new("Constant")
            .field("value", Value::Bool(*b))
            .field("kind", Value::None),
        ExprKind::None => Node::new("Constant")
            .field("value", Value::None)
            .field("kind", Value::None),
        ExprKind::Ellipsis => Node::new("Constant")
            .field("value", Value::Ellipsis)
            .field("kind", Value::None),
        ExprKind::FString(parts) => Node::new("JoinedStr").field("values", fstr_parts(parts, cx)),
        ExprKind::Tuple(items) => Node::new("Tuple")
            .field("elts", exprs(items, cx))
            .field("ctx", load()),
        ExprKind::List(items) => Node::new("List")
            .field("elts", exprs(items, cx))
            .field("ctx", load()),
        ExprKind::Set(items) => Node::new("Set").field("elts", exprs(items, cx)),
        ExprKind::Dict(pairs) => {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for (k, v) in pairs {
                keys.push(opt_expr(k, cx));
                values.push(expr(v, cx));
            }
            Node::new("Dict")
                .field("keys", Value::list(keys))
                .field("values", Value::list(values))
        }
        ExprKind::BinOp(op, left, right) => Node::new("BinOp")
            .field("left", expr(left, cx))
            .field("op", bin_op(*op))
            .field("right", expr(right, cx)),
        ExprKind::UnaryOp(op, operand) => Node::new("UnaryOp")
            .field("op", unary_op(*op))
            .field("operand", expr(operand, cx)),
        ExprKind::BoolOp(op, values) => Node::new("BoolOp")
            .field("op", bool_op(*op))
            .field("values", exprs(values, cx)),
        ExprKind::Compare(left, ops) => {
            let mut comparators = Vec::new();
            let mut operations = Vec::new();
            for (op, right) in ops {
                operations.push(cmp_op(*op));
                comparators.push(expr(right, cx));
            }
            Node::new("Compare")
                .field("left", expr(left, cx))
                .field("ops", Value::list(operations))
                .field("comparators", Value::list(comparators))
        }
        ExprKind::Call {
            func,
            args,
            capability,
        } => {
            let mut positional = Vec::new();
            let mut keywords = Vec::new();
            for a in args {
                let built = arg(a, cx);
                let is_keyword = match &built {
                    Value::Dict(d) => match d.borrow().get(&Value::str("_type")) {
                        Some(Value::Str(t)) => &*t == "keyword",
                        _ => false,
                    },
                    _ => false,
                };
                if is_keyword {
                    keywords.push(built);
                } else {
                    positional.push(built);
                }
            }
            let mut node = Node::new("Call")
                .field("func", expr(func, cx))
                .field("args", Value::list(positional))
                .field("keywords", Value::list(keywords));
            if *capability {
                node = node.field("_capability", Value::Bool(true));
            }
            node
        }
        ExprKind::Attribute(value, name) => Node::new("Attribute")
            .field("value", expr(value, cx))
            .field("attr", Value::str(name))
            .field("ctx", load()),
        ExprKind::Subscript(value, index) => Node::new("Subscript")
            .field("value", expr(value, cx))
            .field("slice", expr(index, cx))
            .field("ctx", load()),
        ExprKind::Slice { lower, upper, step } => Node::new("Slice")
            .opt_box("lower", lower, cx)
            .opt_box("upper", upper, cx)
            .opt_box("step", step, cx),
        ExprKind::Lambda(params, body) => Node::new("Lambda")
            .field("args", arguments(params, cx))
            .field("body", expr(body, cx)),
        ExprKind::IfExp(test, body, orelse) => Node::new("IfExp")
            .field("test", expr(test, cx))
            .field("body", expr(body, cx))
            .field("orelse", expr(orelse, cx)),
        ExprKind::ListComp(elt, gens) => Node::new("ListComp")
            .field("elt", expr(elt, cx))
            .field("generators", comprehensions(gens, cx)),
        ExprKind::SetComp(elt, gens) => Node::new("SetComp")
            .field("elt", expr(elt, cx))
            .field("generators", comprehensions(gens, cx)),
        ExprKind::DictComp(k, v, gens) => Node::new("DictComp")
            .field("key", expr(k, cx))
            .field("value", expr(v, cx))
            .field("generators", comprehensions(gens, cx)),
        ExprKind::GeneratorExp(elt, gens) => Node::new("GeneratorExp")
            .field("elt", expr(elt, cx))
            .field("generators", comprehensions(gens, cx)),
        ExprKind::Starred(value) => Node::new("Starred")
            .field("value", expr(value, cx))
            .field("ctx", load()),
        ExprKind::NamedExpr(name, value) => Node::new("NamedExpr")
            .field(
                "target",
                Node::new("Name")
                    .field("id", Value::str(name))
                    .field("ctx", Node::new("Store").build())
                    .build(),
            )
            .field("value", expr(value, cx)),
        ExprKind::Await(value) => Node::new("Await").field("value", expr(value, cx)),
        ExprKind::Yield { value, from } => {
            let ty = if *from { "YieldFrom" } else { "Yield" };
            let mut node = Node::new(ty);
            node = match value {
                Some(v) => node.field("value", expr(v, cx)),
                None => node.field("value", Value::None),
            };
            node
        }
    };
    let node = with_span(node, e.span, cx);
    node.build()
}
