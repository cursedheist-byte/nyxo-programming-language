use nyx_frontend::ast::*;
use nyx_frontend::lexer::{lex, LexOutput};
use nyx_frontend::source::{Dialect, SourceFile, Span};
use nyx_frontend::token::{TokKind, Token};
use nyx_frontend::{parse, Diagnostic};

pub fn format_source(text: &str, name: &str) -> Result<String, String> {
    let file = SourceFile::new(name.to_string(), text.to_string(), Dialect::Nyxo);
    let parsed = parse(&file);
    if !parsed.diagnostics.is_empty() {
        return Err(format!(
            "parse diagnostics:\n{}",
            render_diags(&parsed.diagnostics, &file)
        ));
    }
    let lx = lex(&file);
    let mut f = Fmt::new(&file, &lx);
    for s in &parsed.module.body {
        f.emit(s, 0);
    }
    // Standalone comments after the last statement still belong in the output.
    while let Some(c) = f.pending.pop() {
        f.push_line(c);
    }
    // Trailing comments that no statement contained.
    if let Some(last) = f.lines.last_mut() {
        for (_, t) in f.trailing.drain(..) {
            *last = format!("{}  # {}", last, t);
        }
    }
    Ok(f.finish())
}

fn render_diags(diags: &[Diagnostic], file: &SourceFile) -> String {
    diags.iter()
        .map(|d| d.render(file))
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_standalone(file: &SourceFile, offset: usize) -> bool {
    let text = &file.text;
    let mut ls = offset;
    while ls > 0 && text.as_bytes()[ls - 1] != b'\n' {
        ls -= 1;
    }
    text.as_bytes()[ls..offset]
        .iter()
        .all(|b| b.is_ascii_whitespace())
}

fn binop_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::FloorDiv => "//",
        BinOp::Mod => "%",
        BinOp::MatMul => "@",
        BinOp::Pow => "**",
        BinOp::LShift => "<<",
        BinOp::RShift => ">>",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::BitAnd => "&",
    }
}

fn cmp_str(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "==",
        CmpOp::NotEq => "!=",
        CmpOp::Lt => "<",
        CmpOp::LtE => "<=",
        CmpOp::Gt => ">",
        CmpOp::GtE => ">=",
        CmpOp::Is => "is",
        CmpOp::IsNot => "is not",
        CmpOp::In => "in",
        CmpOp::NotIn => "not in",
    }
}

struct Fmt {
    file: SourceFile,
    lines: Vec<String>,
    pending: Vec<String>,
    trailing: Vec<(usize, String)>,
}

impl Fmt {
    fn new(file: &SourceFile, lx: &LexOutput) -> Self {
        let mut trailing = Vec::new();
        let mut pending = Vec::new();
        for t in &lx.tokens {
            if let TokKind::Comment = t.kind {
                let txt = t.text(file).trim_end().to_string();
                if is_standalone(file, t.span.start as usize) {
                    pending.push(txt);
                } else {
                    trailing.push((t.span.start as usize, txt));
                }
            }
        }
        Fmt {
            file: file.clone(),
            lines: Vec::new(),
            pending,
            trailing,
        }
    }

    fn ind(&self, depth: usize) -> String {
        "    ".repeat(depth)
    }

    fn push_line(&mut self, line: String) {
        self.lines.push(line);
    }

    fn src(&self, span: Span) -> String {
        self.file.slice(span).to_string()
    }

    fn expr_str(&self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Name(_)
            | ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Complex(_, _)
            | ExprKind::Str(_)
            | ExprKind::Bytes(_)
            | ExprKind::Bool(_)
            | ExprKind::None
            | ExprKind::Ellipsis
            | ExprKind::FString(_) => self.src(e.span),
            ExprKind::Tuple(elems) => {
                if elems.is_empty() {
                    "()".to_string()
                } else if elems.len() == 1 {
                    format!("{},)", self.expr_str(&elems[0]))
                } else {
                    let parts: Vec<String> = elems.iter().map(|x| self.expr_str(x)).collect();
                    format!("({})", parts.join(", "))
                }
            }
            ExprKind::List(elems) => {
                let parts: Vec<String> = elems.iter().map(|x| self.expr_str(x)).collect();
                format!("[{}]", parts.join(", "))
            }
            ExprKind::Set(elems) => {
                let parts: Vec<String> = elems.iter().map(|x| self.expr_str(x)).collect();
                format!("{{{}}}", parts.join(", "))
            }
            ExprKind::Dict(pairs) => {
                let parts: Vec<String> = pairs
                    .iter()
                    .map(|(k, v)| match k {
                        Some(k) => format!("{}: {}", self.expr_str(k), self.expr_str(v)),
                        None => format!("**{}", self.expr_str(v)),
                    })
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            ExprKind::BinOp(op, l, r) => {
                format!("{} {} {}", self.expr_str(l), binop_str(*op), self.expr_str(r))
            }
            ExprKind::UnaryOp(op, e) => match op {
                UnaryOp::Not => format!("not {}", self.expr_str(e)),
                UnaryOp::Neg => format!("-{}", self.expr_str(e)),
                UnaryOp::Pos => format!("+{}", self.expr_str(e)),
                UnaryOp::Invert => format!("~{}", self.expr_str(e)),
            },
            ExprKind::BoolOp(kind, items) => {
                let join = if *kind == BoolOpKind::And { " and " } else { " or " };
                let parts: Vec<String> = items.iter().map(|x| self.expr_str(x)).collect();
                parts.join(join).to_string()
            }
            ExprKind::Compare(l, ops) => {
                let mut s = self.expr_str(l);
                for (op, r) in ops {
                    s.push_str(&format!(" {} {}", cmp_str(*op), self.expr_str(r)));
                }
                s
            }
            ExprKind::Call { func, args } => {
                let f = self.expr_str(func);
                let parts: Vec<String> = args.iter().map(|a| self.arg_str(a)).collect();
                format!("{}({})", f, parts.join(", "))
            }
            ExprKind::Attribute(o, name) => format!("{}.{}", self.expr_str(o), name),
            ExprKind::Subscript(o, i) => format!("{}[{}]", self.expr_str(o), self.expr_str(i)),
            ExprKind::Slice { lower, upper, step } => {
                let mut s = "[".to_string();
                if let Some(l) = lower {
                    s.push_str(&self.expr_str(l));
                }
                s.push(':');
                if let Some(u) = upper {
                    s.push_str(&self.expr_str(u));
                }
                if let Some(st) = step {
                    s.push(':');
                    s.push_str(&self.expr_str(st));
                }
                s.push(']');
                s
            }
            ExprKind::Lambda(params, body) => {
                let ps: Vec<String> = params.iter().map(|p| self.param_str(p)).collect();
                format!("lambda {} : {}", ps.join(", "), self.expr_str(body))
            }
            ExprKind::IfExp(c, t, e) => {
                format!("{} if {} else {}", self.expr_str(t), self.expr_str(c), self.expr_str(e))
            }
            ExprKind::ListComp(target, iter, conds, is_async) => {
                let mut s = format!("[{}", self.expr_str(target));
                if *is_async {
                    s.push_str(" async for ");
                } else {
                    s.push_str(" for ");
                }
                s.push_str(&self.expr_str(iter));
                for c in conds {
                    s.push_str(&format!(" if {}", self.expr_str(c)));
                }
                s.push(']');
                s
            }
            ExprKind::SetComp(target, iter, conds, is_async) => {
                let mut s = format!("{{{}", self.expr_str(target));
                if *is_async {
                    s.push_str(" async for ");
                } else {
                    s.push_str(" for ");
                }
                s.push_str(&self.expr_str(iter));
                for c in conds {
                    s.push_str(&format!(" if {}", self.expr_str(c)));
                }
                s.push('}');
                s
            }
            ExprKind::DictComp(k, v, comps) => {
                let mut s = format!("{{{}: {}", self.expr_str(k), self.expr_str(v));
                for c in comps {
                    s.push_str(&format!(" for {}", self.expr_str(&c.target)));
                    s.push_str(&self.expr_str(c.iter));
                    for cond in &c.conditions {
                        s.push_str(&format!(" if {}", self.expr_str(cond)));
                    }
                }
                s.push('}');
                s
            }
            ExprKind::GeneratorExp(target, iter, conds, is_async) => {
                let mut s = format!("({})", self.expr_str(target));
                if *is_async {
                    s.push_str(" async for ");
                } else {
                    s.push_str(" for ");
                }
                s.push_str(&self.expr_str(iter));
                for c in conds {
                    s.push_str(&format!(" if {}", self.expr_str(c)));
                }
                s.push(')');
                s
            }
            ExprKind::Starred(e) => format!("*{}", self.expr_str(e)),
            ExprKind::NamedExpr(n, v) => format!("{} := {}", n, self.expr_str(v)),
            ExprKind::Await(e) => format!("await {}", self.expr_str(e)),
            ExprKind::Yield { value, from } => {
                if *from {
                    format!("yield from {}", self.expr_str(value.as_ref().expect("from has a value")))
                } else if let Some(v) = value {
                    format!("yield {}", self.expr_str(v))
                } else {
                    "yield".to_string()
                }
            }
        }
    }

    fn arg_str(&self, a: &Arg) -> String {
        if a.double_starred {
            format!("**{}", self.expr_str(&a.value))
        } else if a.starred {
            format!("*{}", self.expr_str(&a.value))
        } else if let Some(n) = &a.name {
            format!("{}={}", n, self.expr_str(&a.value))
        } else {
            self.expr_str(&a.value)
        }
    }

    fn param_str(&self, p: &Param) -> String {
        let mut s = String::new();
        match p.kind {
            ParamKind::VarArgs => s.push('*'),
            ParamKind::KwArgs => s.push('*'),
            ParamKind::KeywordOnly | ParamKind::Normal | ParamKind::PositionalOnly => {}
        }
        if !p.name.is_empty() {
            s.push_str(&p.name);
        }
        if let Some(a) = &p.annotation {
            s.push_str(&format!(": {}", self.expr_str(a)));
        }
        if let Some(d) = &p.default {
            s.push_str(&format!(" = {}", self.expr_str(d)));
        }
        s
    }

    fn type_params_str(&self, tps: &[TypeParam]) -> String {
        let parts: Vec<String> = tps
            .iter()
            .map(|t| {
                let mut s = String::new();
                match t.kind {
                    TypeParamKind::ParamSpec => s.push_str("**"),
                    TypeParamKind::TypeVarTuple => s.push('*'),
                    TypeParamKind::TypeVar => {}
                }
                s.push_str(&t.name);
                if let Some(b) = &t.bound {
                    s.push_str(&format!(" : {}", self.expr_str(b)));
                }
                if let Some(d) = &t.default {
                    s.push_str(&format!(" = {}", self.expr_str(d)));
                }
                s
            })
            .collect();
        format!("[{}]", parts.join(", "))
    }

    fn pattern_str(&self, p: &Pattern) -> String {
        match p {
            Pattern::Wildcard => "_".to_string(),
            Pattern::Capture(n) => n.clone(),
            Pattern::Literal(e) => self.expr_str(e),
            Pattern::Value(e) => self.expr_str(e),
            Pattern::Or(alts) => alts
                .iter()
                .map(|a| self.pattern_str(a))
                .collect::<Vec<_>>()
                .join(" | "),
            Pattern::As(inner, n) => format!("{} as {}", self.pattern_str(inner), n),
            Pattern::Sequence { items, star, .. } => {
                let parts: Vec<String> = items.iter().map(|i| self.pattern_str(i)).collect();
                let mut s = format!("[{}]", parts.join(", "));
                if let Some(star) = star {
                    s.push_str(&format!(", *{}", self.pattern_str(star)));
                }
                s.push(']');
                s
            }
            Pattern::Mapping { items, rest } => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|(k, p)| format!("{}: {}", self.expr_str(k), self.pattern_str(p)))
                    .collect();
                let mut s = format!("{{{}}}", parts.join(", "));
                if let Some(r) = rest {
                    s.push_str(&format!(", **{}", r));
                }
                s.push('}');
                s
            }
            Pattern::Class { cls, positional, keyword } => {
                let pos: Vec<String> = positional.iter().map(|p| self.pattern_str(p)).collect();
                let kw: Vec<String> = keyword
                    .iter()
                    .map(|(n, p)| format!("{}: {}", n, self.pattern_str(p)))
                    .collect();
                format!("{}({})", self.expr_str(cls), [&pos, &kw].concat().join(", "))
            }
        }
    }

    fn emit(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(c) = self.pending.pop() {
            out.push(format!("{}{}", self.ind(depth), c));
        }
        let mut lines = self.stmt_lines(s, depth);
        let span = s.span;
        let mut rest = Vec::new();
        let mut consumed: Vec<String> = Vec::new();
        for (off, t) in self.trailing.drain(..) {
            if off >= span.start && off < span.end {
                consumed.push(t);
            } else {
                rest.push((off, t));
            }
        }
        if let Some(last) = lines.last_mut() {
            for t in consumed {
                *last = format!("{}  # {}", last, t);
            }
        }
        out.extend(lines);
        for r in rest {
            self.trailing.push(r);
        }
        out
    }

    fn emit_body(&mut self, body: &[Stmt], depth: usize) -> Vec<String> {
        let mut out = Vec::new();
        for s in body {
            out.extend(self.emit(s, depth));
        }
        out
    }

    fn stmt_lines(&self, s: &Stmt, depth: usize) -> Vec<String> {
        let ind = self.ind(depth);
        match &s.kind {
            StmtKind::Expr(e) => vec![format!("{}{}", ind, self.expr_str(e))],
            StmtKind::Assign { targets, value } => {
                let ts: Vec<String> = targets.iter().map(|t| self.expr_str(t)).collect();
                vec![format!("{} {} = {}", ind, ts.join(", "), self.expr_str(value))]
            }
            StmtKind::AugAssign { target, op, value } => vec![format!(
                "{} {} {} {}",
                ind,
                self.expr_str(target),
                binop_str(*op),
                self.expr_str(value)
            )],
            StmtKind::AnnAssign { target, annotation, value } => {
                let mut line = format!("{}: {}", self.expr_str(target), self.expr_str(annotation));
                if let Some(v) = value {
                    line = format!("{} = {}", line, self.expr_str(v));
                }
                vec![format!("{}{}", ind, line)]
            }
            StmtKind::Return(v) => {
                if let Some(v) = v {
                    vec![format!("{}return {}", ind, self.expr_str(v))]
                } else {
                    vec![format!("{}return", ind)]
                }
            }
            StmtKind::Break => vec![format!("{}break", ind)],
            StmtKind::Continue => vec![format!("{}continue", ind)],
            StmtKind::Pass => vec![format!("{}pass", ind)],
            StmtKind::Global(names) => vec![format!("{}global {}", ind, names.join(", "))],
            StmtKind::Nonlocal(names) => vec![format!("{}nonlocal {}", ind, names.join(", "))],
            StmtKind::Del(targets) => {
                let ts: Vec<String> = targets.iter().map(|t| self.expr_str(t)).collect();
                vec![format!("{}del {}", ind, ts.join(", "))]
            }
            StmtKind::Import(names) => {
                let parts: Vec<String> = names
                    .iter()
                    .map(|(m, a)| match a {
                        Some(x) => format!("{} as {}", m, x),
                        None => m.clone(),
                    })
                    .collect();
                vec![format!("{}import {}", ind, parts.join(", "))]
            }
            StmtKind::ImportFrom {
                module,
                names,
                level,
            } => {
                let prefix = ".".repeat(*level);
                let parts: Vec<String> = names
                    .iter()
                    .map(|(n, a)| match a {
                        Some(x) => format!("{} as {}", n, x),
                        None => n.clone(),
                    })
                    .collect();
                vec![format!("{}from {}{}: import {}", ind, prefix, module, parts.join(", "))]
            }
            StmtKind::Raise { exc, cause } => {
                let mut s = format!("{}raise", ind);
                if let Some(e) = exc {
                    s.push_str(&format!(" {}", self.expr_str(e)));
                }
                if let Some(c) = cause {
                    s.push_str(&format!(" from {}", self.expr_str(c)));
                }
                vec![s]
            }
            StmtKind::Assert { test, msg } => {
                let mut s = format!("{}assert {}", ind, self.expr_str(test));
                if let Some(m) = msg {
                    s.push_str(&format!(" {}", self.expr_str(m)));
                }
                vec![s]
            }
            StmtKind::Train { model, config } => {
                let mut s = format!("{}train {}", ind, self.expr_str(model));
                if let Some(c) = config {
                    s.push_str(&format!(" with {}", self.expr_str(c)));
                }
                vec![s]
            }
            StmtKind::TypeAlias { name, type_params, value } => {
                let tp = if type_params.is_empty() {
                    String::new()
                } else {
                    format!(" {}", self.type_params_str(type_params))
                };
                vec![format!("{}type {}{}: {}", ind, name, tp, self.expr_str(value))]
            }
            StmtKind::If { .. } => self.if_lines(s, depth, "if"),
            StmtKind::While { .. } => self.while_lines(s, depth),
            StmtKind::For { .. } => self.for_lines(s, depth),
            StmtKind::FunctionDef { .. } => self.funcdef_lines(s, depth),
            StmtKind::ClassDef { .. } => self.classdef_lines(s, depth),
            StmtKind::Try { .. } => self.try_lines(s, depth),
            StmtKind::With { .. } => self.with_lines(s, depth),
            StmtKind::Match { .. } => self.match_lines(s, depth),
            StmtKind::Decorated(d) => {
                let d = &**d;
                let mut out = vec![format!("{}{}", ind, self.expr_str(&d.decorator))];
                out.extend(self.stmt_lines(&d.stmt, depth));
                out
            }
            StmtKind::AsyncDirective(s) => self.stmt_lines(&**s, depth),
        }
    }

    fn emit_body2(&mut self, body: &[Stmt], depth: usize) -> Vec<String> {
        let mut out = Vec::new();
        for s in body {
            out.extend(self.emit(s, depth));
        }
        out
    }

    fn if_lines(&mut self, s: &Stmt, depth: usize, kw: &str) -> Vec<String> {
        let StmtKind::If { cond, body, orelse } = &s.kind else {
            return Vec::new();
        };
        let mut out = vec![format!(
            "{}{} {}:",
            self.ind(depth),
            kw,
            self.expr_str(cond)
        )];
        out.extend(self.emit_body2(body, depth + 1));
        if !orelse.is_empty() {
            if matches!(orelse[0].kind, StmtKind::If { .. }) {
                out.extend(self.if_lines(&orelse[0], depth, "elif"));
            } else {
                out.push(format!("{}else:", self.ind(depth)));
                out.extend(self.emit_body2(orelse, depth + 1));
            }
        }
        out
    }

    fn while_lines(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let StmtKind::While { cond, body, orelse } = &s.kind else {
            return Vec::new();
        };
        let mut out = vec![format!(
            "{}while {}:",
            self.ind(depth),
            self.expr_str(cond)
        )];
        out.extend(self.emit_body2(body, depth + 1));
        if !orelse.is_empty() {
            out.push(format!("{}else:", self.ind(depth)));
            out.extend(self.emit_body2(orelse, depth + 1));
        }
        out
    }

    fn for_lines(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let StmtKind::For { target, iter, body, orelse, .. } = &s.kind else {
            return Vec::new();
        };
        let mut out = vec![format!(
            "{}for {} in {}:",
            self.ind(depth),
            self.expr_str(target),
            self.expr_str(iter)
        )];
        out.extend(self.emit_body2(body, depth + 1));
        if !orelse.is_empty() {
            out.push(format!("{}else:", self.ind(depth)));
            out.extend(self.emit_body2(orelse, depth + 1));
        }
        out
    }

    fn funcdef_lines(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let StmtKind::FunctionDef {
            name,
            type_params,
            params,
            body,
            decorators,
            returns,
            is_async,
            ..
        } = &s.kind
        else {
            return Vec::new();
        };
        let ind = self.ind(depth);
        let mut out = Vec::new();
        for d in decorators {
            out.push(format!("{}{}", ind, self.expr_str(d)));
        }
        let mut head = String::new();
        if *is_async {
            head.push_str("async ");
        }
        head.push_str("def ");
        head.push_str(name);
        if !type_params.is_empty() {
            head.push(' ');
            head.push_str(&self.type_params_str(type_params));
        }
        if !params.is_empty() {
            head.push('(');
            let ps: Vec<String> = params.iter().map(|p| self.param_str(p)).collect();
            head.push_str(&ps.join(", "));
            head.push(')');
        }
        if let Some(r) = returns {
            head.push_str(" -> ");
            head.push_str(&self.expr_str(r));
        }
        out.push(format!("{}{}:", ind, head));
        out.extend(self.emit_body2(body, depth + 1));
        out
    }

    fn classdef_lines(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let StmtKind::ClassDef {
            name,
            type_params,
            bases,
            kwargs,
            body,
            ..
        } = &s.kind
        else {
            return Vec::new();
        };
        let ind = self.ind(depth);
        let mut head = format!("class {}", name);
        if !type_params.is_empty() {
            head.push(' ');
            head.push_str(&self.type_params_str(type_params));
        }
        if !bases.is_empty() || !kwargs.is_empty() {
            head.push('(');
            let mut parts: Vec<String> = bases.iter().map(|b| self.expr_str(b)).collect();
            for (n, e) in kwargs {
                parts.push(format!("{}={}", n, self.expr_str(e)));
            }
            head.push_str(&parts.join(", "));
            head.push(')');
        }
        let mut out = vec![format!("{}{}:", ind, head)];
        out.extend(self.emit_body2(body, depth + 1));
        out
    }

    fn try_lines(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let StmtKind::Try {
            body,
            handlers,
            orelse,
            finally,
            ..
        } = &s.kind
        else {
            return Vec::new();
        };
        let ind = self.ind(depth);
        let mut out = vec![format!("{}try:", ind)];
        out.extend(self.emit_body2(body, depth + 1));
        for h in handlers {
            let mut head = format!("{}except", ind);
            if let Some(t) = &h.ty {
                head.push_str(&format!(" {}", self.expr_str(t)));
            }
            if let Some(n) = &h.name {
                head.push_str(&format!(" as {}", n));
            }
            head.push(':');
            out.push(head);
            out.extend(self.emit_body2(&h.body, depth + 1));
        }
        if !orelse.is_empty() {
            out.push(format!("{}else:", ind));
            out.extend(self.emit_body2(orelse, depth + 1));
        }
        if !finally.is_empty() {
            out.push(format!("{}finally:", ind));
            out.extend(self.emit_body2(finally, depth + 1));
        }
        out
    }

    fn with_lines(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let StmtKind::With { items, body, .. } = &s.kind else {
            return Vec::new();
        };
        let ind = self.ind(depth);
        let mut parts: Vec<String> = Vec::new();
        for w in items {
            let mut p = self.expr_str(&w.context);
            if let Some(t) = &w.target {
                p.push_str(&format!(" as {}", self.expr_str(t)));
            }
            parts.push(p);
        }
        let mut out = vec![format!("{}with {}:", ind, parts.join(", "))];
        out.extend(self.emit_body2(body, depth + 1));
        out
    }

    fn match_lines(&mut self, s: &Stmt, depth: usize) -> Vec<String> {
        let StmtKind::Match { subject, cases, .. } = &s.kind else {
            return Vec::new();
        };
        let ind = self.ind(depth);
        let mut out = vec![format!("{}match {}:", ind, self.expr_str(subject))];
        for c in cases {
            let mut head = format!("{}case {}", ind, self.pattern_str(&c.pattern));
            if let Some(g) = &c.guard {
                head.push_str(&format!(" if {}", self.expr_str(g)));
            }
            head.push(':');
            out.push(head);
            out.extend(self.emit_body2(&c.body, depth + 1));
        }
        out
    }

    fn finish(mut self) -> String {
        // Drop leading blank lines, collapse blank-line runs to one, and
        // remove trailing whitespace on every line.
        let mut lines: Vec<String> = Vec::new();
        for l in self.lines {
            if l.trim().is_empty() {
                if lines.last().map(|x| x.trim().is_empty()).unwrap_or(false) {
                    continue;
                }
                lines.push(String::new());
            } else {
                lines.push(l.trim_end().to_string());
            }
        }
        while lines.last().map(|x| x.trim().is_empty()).unwrap_or(false) {
            lines.pop();
        }
        if lines.is_empty() {
            return String::new();
        }
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }
}