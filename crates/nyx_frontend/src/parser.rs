//! Recursive-descent parser with a Pratt expression core (spec `01` ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â§4).
//!
//! Recovery follows docs/resolution/parser-recovery-rules.md: after a malformed
//! construct the parser synchronizes at the next statement boundary and continues,
//! so one bad line does not hide the rest of the file.

use crate::ast::*;
use crate::diagnostic::Diagnostic;
use crate::lexer::{lex, BS, DQUOTE, NL, SQUOTE, TAB};
use crate::source::{Dialect, SourceFile, Span};
use crate::token::{is_keyword, StrFlags, TokKind, Token};

pub struct ParseOutput {
    pub module: Module,
    pub diagnostics: Vec<Diagnostic>,
}

pub fn parse_file(file: &SourceFile) -> ParseOutput {
    let out = lex(file);
    let mut p = Parser::new(file, out.tokens, file.dialect);
    p.diagnostics.extend(out.diagnostics);
    let module = p.parse_module();
    ParseOutput {
        module,
        diagnostics: p.diagnostics,
    }
}

/// Parse a single expression from text that starts at `base` in `original`.
/// Used for f-string replacement fields, where the bytes are already in the file.
pub fn parse_expression_fragment(
    original: &SourceFile,
    start: usize,
    end: usize,
) -> (Option<Expr>, Vec<Diagnostic>) {
    let expr_text = match original.text.get(start..end) {
        Some(t) => t,
        None => return (None, Vec::new()),
    };
    let mut padded = String::with_capacity(start + expr_text.len() + 2);
    for _ in 0..start {
        padded.push(' ');
    }
    padded.push_str(expr_text);
    padded.push(NL as char);
    let file = SourceFile::new(original.path.clone(), padded, original.dialect);
    let out = lex(&file);
    let mut p = Parser::new(&file, out.tokens, original.dialect);
    while p.at(TokKind::Indent) {
        p.advance();
    }
    let e = p.parse_expression();
    while p.at(TokKind::Newline) || p.at(TokKind::Dedent) || p.at(TokKind::Nl) {
        p.advance();
    }
    (e, p.diagnostics)
}

pub struct Parser<'a> {
    file: &'a SourceFile,
    toks: Vec<Token>,
    pos: usize,
    pub diagnostics: Vec<Diagnostic>,
    next_id: u32,
    depth: usize,
    dialect: Dialect,
    /// Statements after a ; on the same line, returned one at a time by the
    /// next calls to parse_statement.  = 1; b = 2 is two statements.
    pending: Vec<Stmt>,
    /// One entry per open suite: whether it is inline (`if x: a = 1`) or an
    /// indented block. Only matters for `type` aliases, whose value expression
    /// must not consume the `else` that belongs to the suite around them.
    open_suites: Vec<SuiteKind>,
    /// Set by `parse_block` while it parses an inline suite.
    inline_suite: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SuiteKind {
    Block,
    Inline,
}

const MAX_DEPTH: usize = 200;

/// The decimal text of a digit string written in `radix`.
///
/// A base-prefixed literal has no length limit in CPython, so a hexadecimal
/// value wider than a machine word has to be converted exactly. The arithmetic
/// here is little-endian base `10^9`, which is enough for any literal a source
/// file can contain.
fn radix_to_decimal(digits: &str, radix: u32) -> String {
    const BASE: u64 = 1_000_000_000;
    let mut limbs: Vec<u64> = vec![0];
    for ch in digits.chars() {
        let digit = ch.to_digit(radix).expect("caller validated the digits") as u64;
        let mut carry = digit;
        for limb in limbs.iter_mut() {
            let value = *limb * radix as u64 + carry;
            *limb = value % BASE;
            carry = value / BASE;
        }
        while carry > 0 {
            limbs.push(carry % BASE);
            carry /= BASE;
        }
    }
    let mut out = String::new();
    for (i, limb) in limbs.iter().rev().enumerate() {
        if i == 0 {
            out.push_str(&limb.to_string());
        } else {
            out.push_str(&format!("{limb:09}"));
        }
    }
    out
}

impl<'a> Parser<'a> {
    pub fn new(file: &'a SourceFile, toks: Vec<Token>, dialect: Dialect) -> Parser<'a> {
        let filtered: Vec<Token> = toks
            .into_iter()
            .filter(|t| t.kind != TokKind::Comment && t.kind != TokKind::Nl)
            .collect();
        Parser {
            file,
            toks: filtered,
            pos: 0,
            diagnostics: Vec::new(),
            next_id: 1,
            depth: 0,
            dialect,
            pending: Vec::new(),
            open_suites: Vec::new(),
            inline_suite: false,
        }
    }

    fn id(&mut self) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn eof(&self) -> bool {
        self.pos >= self.toks.len()
    }

    fn cur(&self) -> Option<&Token> {
        self.toks.get(self.pos)
    }

    fn nth(&self, n: usize) -> Option<&Token> {
        self.toks.get(self.pos + n)
    }

    fn kind(&self) -> Option<TokKind> {
        self.cur().map(|t| t.kind)
    }

    fn at(&self, k: TokKind) -> bool {
        matches!(self.kind(), Some(x) if x == k)
    }

    fn text_at(&self, n: usize) -> &'a str {
        match self.nth(n) {
            Some(t) => self.file.slice(t.span),
            None => "",
        }
    }

    fn cur_text(&self) -> &'a str {
        self.text_at(0)
    }

    fn at_op(&self, op: &str) -> bool {
        matches!(self.kind(), Some(TokKind::Op)) && self.cur_text() == op
    }

    fn at_name(&self, name: &str) -> bool {
        matches!(self.kind(), Some(TokKind::Name)) && self.cur_text() == name
    }

    fn span(&self) -> Span {
        self.cur().map(|t| t.span).unwrap_or_else(|| {
            let end = self.file.text.len() as u32;
            Span { start: end, end }
        })
    }

    fn prev_end(&self) -> Span {
        if self.pos == 0 {
            return self.span();
        }
        self.toks[self.pos - 1].span
    }

    fn advance(&mut self) -> Option<Token> {
        let t = self.toks.get(self.pos).copied();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, k: TokKind) -> bool {
        if self.at(k) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn eat_op(&mut self, op: &str) -> bool {
        if self.at_op(op) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn eat_name(&mut self, name: &str) -> bool {
        if self.at_name(name) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn error(&mut self, code: &str, msg: impl Into<String>, span: Span) {
        if self.diagnostics.len() < 100 {
            self.diagnostics.push(Diagnostic::error(code, msg, span));
        }
    }

    fn describe(&self, tok: Option<&Token>) -> String {
        match tok {
            None => "end of file".to_string(),
            Some(t) => {
                let text = self.file.slice(t.span);
                match t.kind {
                    TokKind::Newline => "end of line".to_string(),
                    TokKind::Indent => "an indented block".to_string(),
                    TokKind::Dedent => "end of block".to_string(),
                    TokKind::EndMarker => "end of file".to_string(),
                    TokKind::Str { .. } => "a string literal".to_string(),
                    TokKind::Number => format!("the number {}", text),
                    TokKind::Name => format!("the name {}", text),
                    TokKind::Op => format!("the operator or bracket {}", text),
                    TokKind::Comment => "a comment".to_string(),
                    TokKind::Nl => "a blank line".to_string(),
                }
            }
        }
    }

    fn unexpected(&mut self) -> Span {
        let tok = self.cur().copied();
        let span = self.span();
        let d = self.describe(tok.as_ref());
        self.error("NYX1201", format!("unexpected {}", d), span);
        if !self.eof() {
            self.advance();
        }
        span
    }

    fn expect_op(&mut self, op: &str, context: &str) -> bool {
        if self.eat_op(op) {
            return true;
        }
        let span = self.span();
        let got = self.describe(self.cur());
        let d = self
            .diagnostics
            .iter()
            .any(|x| x.code == "NYX1202" && x.primary_span() == span);
        if !d {
            self.error(
                "NYX1202",
                format!("expected {} {}, found {}", op, context, got),
                span,
            );
        }
        false
    }

    fn expect_newline(&mut self) {
        if self.eat(TokKind::Newline) || self.at(TokKind::EndMarker) {
            return;
        }
        let span = self.span();
        let got = self.describe(self.cur());
        self.error(
            "NYX1202",
            format!("expected end of line, found {}", got),
            span,
        );
        self.sync_stmt();
    }

    fn sync_stmt(&mut self) {
        let mut guard = 0;
        while !self.eof() {
            guard += 1;
            if guard > 100_000 {
                return;
            }
            if self.at(TokKind::Newline) {
                self.advance();
                return;
            }
            if self.at(TokKind::Dedent) || self.at(TokKind::EndMarker) {
                return;
            }
            self.advance();
        }
    }

    pub fn parse_module(&mut self) -> Module {
        let mut body = Vec::new();
        let start = self.span();
        let mut guard = 0usize;
        while !self.pending.is_empty() || (!self.eof() && !self.at(TokKind::EndMarker)) {
            guard += 1;
            if guard > 5_000_000 {
                self.error("NYX1090", "parser made no progress", self.span());
                break;
            }
            if self.eat(TokKind::Newline) {
                continue;
            }
            if self.at(TokKind::Indent) || self.at(TokKind::Dedent) {
                self.advance();
                continue;
            }
            let before = self.pos;
            if let Some(s) = self.parse_statement() {
                body.push(s);
            } else if self.pos == before {
                self.advance();
            }
        }
        Module {
            body,
            span: Span::new(start.start as usize, self.file.text.len()),
        }
    }

    fn parse_statement(&mut self) -> Option<Stmt> {
        // Later statements of a  = 1; b = 2 line were queued by the first.
        if !self.pending.is_empty() {
            return Some(self.pending.remove(0));
        }
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            let span = self.span();
            self.error("NYX1090", "code nested too deeply", span);
            self.sync_stmt();
            return None;
        }
        let r = self.parse_statement_inner();
        self.depth -= 1;
        r
    }

    fn parse_statement_inner(&mut self) -> Option<Stmt> {
        if self.at_op("@") {
            return self.parse_decorated();
        }
        if self.at_name("async") {
            let next_is_def = matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Name))
                && self.text_at(1) == "def";
            if next_is_def {
                self.advance();
                return self.parse_funcdef(true, Vec::new());
            }
        }
        if self.at_name("def") {
            return self.parse_funcdef(false, Vec::new());
        }
        if self.at_name("class") {
            return self.parse_classdef(Vec::new());
        }
        if self.at_name("if") {
            return self.parse_if();
        }
        if self.at_name("while") {
            return self.parse_while();
        }
        if self.at_name("for") {
            return self.parse_for(false);
        }
        if self.at_name("try") {
            return self.parse_try();
        }
        if self.at_name("with") {
            return self.parse_with(false);
        }
        if self.at_name("async") {
            let n1 = self.text_at(1);
            if n1 == "for" {
                self.advance();
                return self.parse_for(true);
            }
            if n1 == "with" {
                self.advance();
                return self.parse_with(true);
            }
        }
        if self.at_name("train") && self.dialect == Dialect::Nyxo {
            if matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Name))
                && !is_keyword(self.text_at(1))
            {
                return self.parse_train();
            }
        }
        // `match` is a soft keyword: it starts a statement only when the line
        // ends in a colon that opens a `case` block.
        if self.at_name("match") && self.match_statement_ahead() {
            return self.parse_match();
        }
        // `type` is a soft keyword too: `type Alias = ...` and
        // `type Alias[T] = ...` are statements, `type(x)` is still a call.
        if self.at_name("type") && self.type_alias_ahead() {
            return self.parse_type_alias();
        }
        self.parse_simple_statement()
    }

    /// Is `type` here the PEP 695 statement keyword rather than a name?
    ///
    /// The statement form is `type NAME` followed by `[` or `=`.
    fn type_alias_ahead(&self) -> bool {
        if !matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Name)) {
            return false;
        }
        let name = self.text_at(1);
        if is_keyword(name) || name == "_" {
            return false;
        }
        match self.nth(2) {
            Some(t) => match t.kind {
                TokKind::Op => matches!(self.text_at(2), "[" | "="),
                _ => false,
            },
            None => false,
        }
    }

    fn parse_type_alias(&mut self) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let name = self.cur_text().to_string();
        self.advance();
        let type_params = if self.at_op("[") {
            self.parse_type_param_list()?
        } else {
            Vec::new()
        };
        if !self.expect_op("=", "after the type alias name") {
            self.sync_stmt();
            return None;
        }
        self.open_suites.push(SuiteKind::Inline);
        let value = match self.parse_expression() {
            Some(e) => e,
            None => {
                self.open_suites.pop();
                let span = self.span();
                self.error("NYX1216", "expected a type alias value", span);
                self.sync_stmt();
                return None;
            }
        };
        self.open_suites.pop();
        if self.at_op("=") {
            let span = self.span();
            self.error(
                "NYX1217",
                "type alias value cannot be a chained assignment",
                span,
            );
        }
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Stmt {
            id,
            span,
            kind: StmtKind::TypeAlias {
                name,
                type_params,
                value,
            },
        })
    }

    /// `[ T, *Ts, **P ]`, the PEP 695 type parameter list.
    fn parse_type_param_list(&mut self) -> Option<Vec<TypeParam>> {
        let open = self.prev_end();
        self.advance();
        let mut params: Vec<TypeParam> = Vec::new();
        let mut saw_any = false;
        loop {
            while self.eat(TokKind::Newline) {}
            if self.at_op("]") {
                let close = self.prev_end();
                if !saw_any {
                    self.error(
                        "NYX1215",
                        "type parameter list cannot be empty",
                        Span::new(open.start as usize, close.end as usize),
                    );
                }
                self.advance();
                break;
            }
            if self.eof() {
                self.error("NYX1202", "expected ]", self.span());
                self.sync_stmt();
                return None;
            }
            let kind = if self.eat_op("**") {
                TypeParamKind::ParamSpec
            } else if self.eat_op("*") {
                TypeParamKind::TypeVarTuple
            } else {
                TypeParamKind::TypeVar
            };
            saw_any = true;
            // CPython also accepts a bare expression here (`type A[int] = int`),
            // binding it as the parameter's name; accept it without the check.
            if !matches!(self.kind(), Some(TokKind::Name)) {
                if kind != TypeParamKind::TypeVar {
                    let span = self.span();
                    self.error("NYX1215", "expected a type parameter name", span);
                    self.sync_stmt();
                    return None;
                }
                self.parse_expression();
                if !self.eat_op(",") {
                    while self.eat(TokKind::Newline) {}
                    if !self.at_op("]") {
                        self.error("NYX1202", "expected ]", self.span());
                        self.sync_stmt();
                        return None;
                    }
                }
                continue;
            }
            let name_span = self.span();
            let pname = self.cur_text().to_string();
            self.advance();
            let duplicate = params.iter().any(|p| p.name == pname);
            if duplicate {
                self.error(
                    "NYX1215",
                    format!("duplicate type parameter '{}'", pname),
                    name_span,
                );
            }
            let bound = if self.eat_op(":") {
                self.parse_bound_expr()
            } else {
                None
            };
            let default = if self.eat_op("=") {
                self.parse_bound_expr()
            } else {
                None
            };
            // `_` cannot name a type variable; CPython accepts it and builds an
            // unnamed parameter, so it is dropped the way it is for a class.
            if pname != "_" {
                params.push(TypeParam {
                    name: pname,
                    kind,
                    bound,
                    default,
                });
            }
            if !self.eat_op(",") {
                while self.eat(TokKind::Newline) {}
                if !self.at_op("]") {
                    self.error("NYX1202", "expected ]", self.span());
                    self.sync_stmt();
                    return None;
                }
            }
        }
        Some(params)
    }

    /// A type parameter bound or default (`T: int | str`), which stops at the
    /// `,` that separates parameters and at the `]` that closes the list.
    fn parse_bound_expr(&mut self) -> Option<Expr> {
        if self.at_yield() {
            let span = self.span();
            self.error(
                "NYX1219",
                "invalid syntax: a yield expression cannot be a type bound",
                span,
            );
            self.advance();
            return None;
        }
        self.parse_expression()
    }

    fn parse_decorator_list(&mut self) -> (Vec<Expr>, Span) {
        let start = self.span();
        let mut decos = Vec::new();
        while self.at_op("@") {
            self.advance();
            let e = match self.parse_named_expression() {
                Some(e) => e,
                None => break,
            };
            decos.push(e);
            self.expect_newline();
        }
        (
            decos,
            Span::new(start.start as usize, self.prev_end().end as usize),
        )
    }

    fn parse_decorated(&mut self) -> Option<Stmt> {
        let (decos, deco_span) = self.parse_decorator_list();
        if decos.is_empty() {
            return None;
        }
        let is_async_directive = decos.len() == 1
            && matches!(&decos[0].kind, ExprKind::Name(n) if n == "async")
            && self.dialect == Dialect::Nyxo
            && self.at_name("def");
        if is_async_directive {
            let inner = self.parse_funcdef(false, Vec::new())?;
            let span = deco_span.to(inner.span);
            let id = self.id();
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::AsyncDirective(Box::new(inner)),
            });
        }
        if self.at_name("def") {
            return self.parse_funcdef(false, decos);
        }
        if self.at_name("class") {
            return self.parse_classdef(decos);
        }
        if self.at_name("async") && self.text_at(1) == "def" {
            self.advance();
            return self.parse_funcdef(true, decos);
        }
        // A statement decorator: valid only in the nyxo dialect, exactly one.
        if self.dialect == Dialect::Python {
            let d = self.error(
                "NYX1001",
                "statement decorators require the nyxo dialect",
                deco_span,
            );
            let _ = d;
        }
        if decos.len() > 1 {
            self.error(
                "NYX1005",
                "a statement may carry exactly one decorator",
                deco_span,
            );
        }
        let decorator = decos.into_iter().next()?;
        let inner = self.parse_statement_inner()?;
        if self.at_op(";") {
            self.error(
                "NYX1002",
                "a decorated statement must be the only statement on its line",
                self.span(),
            );
            self.sync_stmt();
        }
        let span = deco_span.to(inner.span);
        let id = self.id();
        Some(Stmt {
            id,
            span,
            kind: StmtKind::Decorated(Box::new(DecoratedStmt {
                decorator,
                stmt: Box::new(inner),
            })),
        })
    }

    fn parse_train(&mut self) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let model = self.parse_atom()?;
        let mut config = None;
        if self.at_name("with") {
            self.advance();
            config = self.parse_named_expression();
        }
        self.expect_newline();
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Stmt {
            id,
            span,
            kind: StmtKind::Train { model, config },
        })
    }

    /// Look ahead past `match SUBJECT :` to decide whether this is a `match`
    /// statement rather than an expression statement using `match` as a name.
    fn match_statement_ahead(&self) -> bool {
        let mut depth = 0i32;
        let mut i = 1usize;
        loop {
            let tok = match self.nth(i) {
                Some(t) => t,
                None => return false,
            };
            match tok.kind {
                TokKind::Newline | TokKind::EndMarker => return false,
                TokKind::Op => match self.text_at(i) {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => depth -= 1,
                    ":" if depth == 0 => {
                        return matches!(self.nth(i + 1).map(|t| t.kind), Some(TokKind::Newline));
                    }
                    "=" | "." | "," | "+" | "-" | "*" | "/" | "%" if depth == 0 => {
                        return false;
                    }
                    _ => {}
                },
                _ => {}
            }
            i += 1;
        }
    }

    fn parse_match(&mut self) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let subject = self.parse_expression_list()?;
        let mut cases: Vec<MatchCase> = Vec::new();
        let mut unreachable_from: Option<String> = None;
        if !self.expect_op(":", "after the match subject") {
            self.sync_stmt();
            return None;
        }
        self.expect_newline();
        if !self.eat(TokKind::Indent) {
            let span = self.span();
            self.error("NYX1202", "expected an indented block", span);
            return None;
        }
        while !self.eof() && !self.at(TokKind::Dedent) && !self.at(TokKind::EndMarker) {
            if self.eat(TokKind::Newline) {
                continue;
            }
            if !self.at_name("case") {
                let span = self.span();
                self.error(
                    "NYX1001",
                    "expected a case clause inside a match block",
                    span,
                );
                self.sync_stmt();
                self.eat(TokKind::Newline);
                continue;
            }
            let case_span = self.span();
            self.advance();
            if let Some(reason) = &unreachable_from {
                self.error(
                    "NYX1214",
                    format!("this case can never run: {}", reason),
                    case_span,
                );
            }
            let pattern = match self.parse_pattern() {
                Some(p) => p,
                None => {
                    self.sync_stmt();
                    continue;
                }
            };
            self.check_pattern(&pattern, case_span);
            let mut guard = None;
            if self.eat_name("if") {
                guard = self.parse_named_expression();
            }
            // A guard can fail, so a guarded case never makes later ones dead.
            if guard.is_none() && unreachable_from.is_none() && pattern_is_irrefutable(&pattern) {
                unreachable_from = Some("an earlier case always matches".to_string());
            }
            let body = self.parse_block();
            cases.push(MatchCase {
                pattern,
                guard,
                body,
            });
        }
        self.eat(TokKind::Dedent);
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Stmt {
            id,
            span,
            kind: StmtKind::Match { subject, cases },
        })
    }

    /// Static checks CPython performs on a pattern before it is ever run: the
    /// names a pattern binds must be unique, and every alternative of an OR
    /// pattern must bind the same set of names.
    fn check_pattern(&mut self, pattern: &Pattern, span: Span) {
        if let Err((code, message)) = pattern_bindings(pattern) {
            self.error(code, message, span);
        }
    }
    fn parse_pattern(&mut self) -> Option<Pattern> {
        let pattern = self.parse_or_pattern()?;
        if self.eat_name("as") {
            let span = self.span();
            let name = self.cur_text().to_string();
            if !matches!(self.kind(), Some(TokKind::Name)) || is_keyword(&name) || name == "_" {
                self.error("NYX1201", "expected a name after 'as'", span);
                return Some(pattern);
            }
            self.advance();
            return Some(Pattern::As(Box::new(pattern), name));
        }
        Some(pattern)
    }

    fn parse_or_pattern(&mut self) -> Option<Pattern> {
        let first = self.parse_closed_pattern()?;
        if !self.at_op("|") {
            return Some(first);
        }
        let mut alternatives = vec![first];
        while self.eat_op("|") {
            match self.parse_closed_pattern() {
                Some(p) => alternatives.push(p),
                None => break,
            }
        }
        Some(Pattern::Or(alternatives))
    }

    fn parse_closed_pattern(&mut self) -> Option<Pattern> {
        if self.at_op("[") {
            return self.parse_sequence_pattern("[", "]");
        }
        if self.at_op("(") {
            return self.parse_sequence_pattern("(", ")");
        }
        if self.at_op("{") {
            return self.parse_mapping_pattern();
        }
        let start = self.span();
        if self.at_op("-") {
            self.advance();
            let inner = self.parse_atom()?;
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Pattern::Literal(Expr {
                id,
                span,
                kind: ExprKind::UnaryOp(UnaryOp::Neg, Box::new(inner)),
            }));
        }
        match self.kind() {
            Some(TokKind::Number) | Some(TokKind::Str { .. }) => {
                let atom = self.parse_atom()?;
                return Some(Pattern::Literal(atom));
            }
            _ => {}
        }
        if self.at_op("...") {
            let atom = self.parse_atom()?;
            return Some(Pattern::Literal(atom));
        }
        if !matches!(self.kind(), Some(TokKind::Name)) {
            self.unexpected();
            return None;
        }
        let name = self.cur_text().to_string();
        self.advance();
        match name.as_str() {
            "True" | "False" | "None" => {
                let kind = match name.as_str() {
                    "True" => ExprKind::Bool(true),
                    "False" => ExprKind::Bool(false),
                    _ => ExprKind::None,
                };
                let id = self.id();
                return Some(Pattern::Literal(Expr {
                    id,
                    span: start,
                    kind,
                }));
            }
            "_" => return Some(Pattern::Wildcard),
            _ => {}
        }
        if is_keyword(&name) {
            self.error(
                "NYX1201",
                format!("cannot use the keyword {} as a pattern", name),
                start,
            );
            return None;
        }
        // A dotted name is either a value pattern or a class pattern.
        let mut dotted = Expr {
            id: self.id(),
            span: start,
            kind: ExprKind::Name(name.clone()),
        };
        let mut is_dotted = false;
        while self.at_op(".") && matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Name)) {
            self.advance();
            let attr_span = self.span();
            let attr = self.cur_text().to_string();
            self.advance();
            let span = dotted.span.to(attr_span);
            let id = self.id();
            dotted = Expr {
                id,
                span,
                kind: ExprKind::Attribute(Box::new(dotted), attr),
            };
            is_dotted = true;
        }
        if self.at_op("(") {
            return self.parse_class_pattern(dotted);
        }
        if is_dotted {
            return Some(Pattern::Value(dotted));
        }
        Some(Pattern::Capture(name))
    }

    fn parse_sequence_pattern(&mut self, open: &str, close: &str) -> Option<Pattern> {
        self.advance();
        let mut items = Vec::new();
        let mut star: Option<Box<Pattern>> = None;
        let mut star_index = 0usize;
        loop {
            while self.eat(TokKind::Newline) {}
            if self.at_op(close) {
                self.advance();
                break;
            }
            if self.eof() {
                self.error("NYX1202", format!("expected {}", close), self.span());
                break;
            }
            if self.at_op("*") {
                self.advance();
                let inner = self.parse_closed_pattern()?;
                star_index = items.len();
                star = Some(Box::new(inner));
            } else {
                match self.parse_pattern() {
                    Some(p) => items.push(p),
                    None => {
                        self.sync_stmt();
                        break;
                    }
                }
            }
            if !self.eat_op(",") {
                while self.eat(TokKind::Newline) {}
                if !self.at_op(close) {
                    self.error("NYX1202", format!("expected {}", close), self.span());
                    break;
                }
            }
        }
        let _ = open;
        Some(Pattern::Sequence {
            items,
            star,
            star_index,
        })
    }

    fn parse_mapping_pattern(&mut self) -> Option<Pattern> {
        self.advance();
        let mut items: Vec<(Expr, Pattern)> = Vec::new();
        let mut rest = None;
        loop {
            while self.eat(TokKind::Newline) {}
            if self.eat_op("}") {
                break;
            }
            if self.eof() {
                self.error("NYX1202", "expected }", self.span());
                break;
            }
            if self.at_op("**") {
                self.advance();
                let span = self.span();
                let name = self.cur_text().to_string();
                if !matches!(self.kind(), Some(TokKind::Name)) || is_keyword(&name) {
                    self.error("NYX1201", "expected a name after **", span);
                    break;
                }
                self.advance();
                if name != "_" {
                    rest = Some(name);
                }
            } else {
                let key = match self.kind() {
                    Some(TokKind::Number) | Some(TokKind::Str { .. }) => self.parse_atom()?,
                    _ => {
                        let kstart = self.span();
                        let name = self.cur_text().to_string();
                        if !matches!(self.kind(), Some(TokKind::Name)) {
                            self.unexpected();
                            break;
                        }
                        self.advance();
                        let mut dotted = Expr {
                            id: self.id(),
                            span: kstart,
                            kind: ExprKind::Name(name),
                        };
                        while self.at_op(".")
                            && matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Name))
                        {
                            self.advance();
                            let attr_span = self.span();
                            let attr = self.cur_text().to_string();
                            self.advance();
                            let span = dotted.span.to(attr_span);
                            let id = self.id();
                            dotted = Expr {
                                id,
                                span,
                                kind: ExprKind::Attribute(Box::new(dotted), attr),
                            };
                        }
                        dotted
                    }
                };
                if !self.expect_op(":", "after a mapping pattern key") {
                    break;
                }
                let value = self.parse_pattern()?;
                items.push((key, value));
            }
            if !self.eat_op(",") {
                while self.eat(TokKind::Newline) {}
                if !self.at_op("}") {
                    self.error("NYX1202", "expected }", self.span());
                    break;
                }
            }
        }
        Some(Pattern::Mapping { items, rest })
    }

    fn parse_class_pattern(&mut self, cls: Expr) -> Option<Pattern> {
        self.advance();
        let mut positional = Vec::new();
        let mut keyword: Vec<(String, Pattern)> = Vec::new();
        loop {
            while self.eat(TokKind::Newline) {}
            if self.eat_op(")") {
                break;
            }
            if self.eof() {
                self.error("NYX1202", "expected )", self.span());
                break;
            }
            // `name=pattern` is a keyword sub-pattern wherever it appears, but
            // CPython requires every positional one to come first, because a
            // class's `__match_args__` addresses them by position.
            let is_keyword = matches!(self.kind(), Some(TokKind::Name))
                && self.text_at(1) == "="
                && !is_keyword(self.cur_text());
            if is_keyword {
                let name = self.cur_text().to_string();
                self.advance();
                self.advance();
                let p = self.parse_pattern()?;
                keyword.push((name, p));
            } else {
                if !keyword.is_empty() {
                    self.error(
                        "NYX1202",
                        "positional patterns follow keyword patterns",
                        self.span(),
                    );
                    return None;
                }
                let p = self.parse_pattern()?;
                positional.push(p);
            }
            if !self.eat_op(",") {
                while self.eat(TokKind::Newline) {}
                if !self.at_op(")") {
                    self.error("NYX1202", "expected )", self.span());
                    break;
                }
            }
        }
        Some(Pattern::Class {
            cls,
            positional,
            keyword,
        })
    }
    /// Parse every `;`-separated statement on one logical line. The caller
    /// owns them all: `parse_simple_statement` queues the extras, and an
    /// inline suite (`if x: a = 1; b = 2`) keeps them all in its body.
    fn parse_simple_statements(&mut self) -> Vec<Stmt> {
        let mut stmts = match self.parse_simple_statement_one() {
            Some(stmt) => vec![stmt],
            None => return Vec::new(),
        };
        while self.eat_op(";") {
            if self.at(TokKind::Newline) || self.at(TokKind::EndMarker) {
                break;
            }
            match self.parse_simple_statement_one() {
                Some(s) => stmts.push(s),
                None => break,
            }
        }
        self.expect_newline();
        stmts
    }

    /// Parse one or more `;`-separated simple statements, returning the first.
    fn parse_simple_statement(&mut self) -> Option<Stmt> {
        let mut iter = self.parse_simple_statements().into_iter();
        // The caller receives the first statement; the rest follow on the
        // next calls, so a semicolon line executes every statement.
        let first = iter.next();
        self.pending.extend(iter);
        first
    }

    fn parse_simple_statement_one(&mut self) -> Option<Stmt> {
        let start = self.span();
        if self.at_name("return") {
            self.advance();
            let value =
                if self.at(TokKind::Newline) || self.at(TokKind::EndMarker) || self.at_op(";") {
                    None
                } else {
                    self.parse_expression_list()
                };
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Return(value),
            });
        }
        if self.at_name("break") {
            self.advance();
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Break,
            });
        }
        if self.at_name("continue") {
            self.advance();
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Continue,
            });
        }
        if self.at_name("pass") {
            self.advance();
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Pass,
            });
        }
        if self.at_name("global") || self.at_name("nonlocal") {
            let is_global = self.cur_text() == "global";
            self.advance();
            let mut names = Vec::new();
            loop {
                if self.at(TokKind::Name) {
                    names.push(self.cur_text().to_string());
                    self.advance();
                } else {
                    break;
                }
                if !self.eat_op(",") {
                    break;
                }
            }
            let id = self.id();
            let span = start.to(self.prev_end());
            let kind = if is_global {
                StmtKind::Global(names)
            } else {
                StmtKind::Nonlocal(names)
            };
            return Some(Stmt { id, span, kind });
        }
        if self.at_name("del") {
            self.advance();
            let mut targets = Vec::new();
            loop {
                match self.parse_expression() {
                    Some(e) => targets.push(e),
                    None => break,
                }
                if !self.eat_op(",") {
                    break;
                }
            }
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Del(targets),
            });
        }
        if self.at_name("import") {
            self.advance();
            let mut names = Vec::new();
            loop {
                let mut module = String::new();
                if !self.at(TokKind::Name) {
                    let span = self.span();
                    self.error("NYX1201", "expected a module name after import", span);
                    break;
                }
                module.push_str(self.cur_text());
                self.advance();
                while self.at_op(".") {
                    self.advance();
                    if self.at(TokKind::Name) {
                        module.push('.');
                        module.push_str(self.cur_text());
                        self.advance();
                    } else {
                        break;
                    }
                }
                let mut alias = None;
                if self.at_name("as") {
                    self.advance();
                    if self.at(TokKind::Name) {
                        alias = Some(self.cur_text().to_string());
                        self.advance();
                    }
                }
                names.push((module, alias));
                if !self.eat_op(",") {
                    break;
                }
            }
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Import(names),
            });
        }
        if self.at_name("from") {
            self.advance();
            let mut level = 0usize;
            while self.at_op(".") {
                level += 1;
                self.advance();
            }
            let mut module = String::new();
            // A bare `from . import x` has no module name, and `import` is a
            // name token, so it must not be taken for one.
            while self.at(TokKind::Name) && !self.at_name("import") {
                module.push_str(self.cur_text());
                self.advance();
                if self.at_op(".") {
                    self.advance();
                    module.push('.');
                } else {
                    break;
                }
            }
            let mut names = Vec::new();
            if !self.eat_name("import") {
                let span = self.span();
                self.error("NYX1202", "expected import after the module name", span);
                self.sync_stmt();
                return None;
            }
            if self.at_op("*") {
                self.advance();
                names.push(("*".to_string(), None));
            } else if self.at_op("(") {
                self.advance();
                loop {
                    if self.eat(TokKind::Newline) {
                        continue;
                    }
                    if self.at_op(")") {
                        break;
                    }
                    if self.at(TokKind::Name) {
                        let n = self.cur_text().to_string();
                        self.advance();
                        let mut a = None;
                        if self.at_name("as") {
                            self.advance();
                            if self.at(TokKind::Name) {
                                a = Some(self.cur_text().to_string());
                                self.advance();
                            }
                        }
                        names.push((n, a));
                        self.eat_op(",");
                    } else {
                        self.advance();
                    }
                }
                self.eat_op(")");
            } else {
                loop {
                    if self.at(TokKind::Name) {
                        let n = self.cur_text().to_string();
                        self.advance();
                        let mut a = None;
                        if self.at_name("as") {
                            self.advance();
                            if self.at(TokKind::Name) {
                                a = Some(self.cur_text().to_string());
                                self.advance();
                            }
                        }
                        names.push((n, a));
                    }
                    if !self.eat_op(",") {
                        break;
                    }
                }
            }
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::ImportFrom {
                    module,
                    names,
                    level,
                },
            });
        }
        if self.at_name("raise") {
            self.advance();
            let mut exc = None;
            let mut cause = None;
            if !self.at(TokKind::Newline) && !self.at(TokKind::EndMarker) {
                exc = self.parse_expression();
                if self.at_name("from") {
                    self.advance();
                    cause = self.parse_expression();
                }
            }
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Raise { exc, cause },
            });
        }
        if self.at_name("assert") {
            self.advance();
            let test = self.parse_expression()?;
            let mut msg = None;
            if self.eat_op(",") {
                msg = self.parse_expression();
            }
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Assert { test, msg },
            });
        }
        self.parse_expr_statement()
    }

    fn parse_expr_statement(&mut self) -> Option<Stmt> {
        let start = self.span();
        if self.at_yield() {
            if let Some(stmt) = self.parse_yield_statement(start) {
                return Some(stmt);
            }
        }
        let first = self.parse_expression_list()?;
        if self.at_op(":") {
            self.advance();
            let annotation = self.parse_single_expression()?;
            let mut value = None;
            if self.eat_op("=") {
                value = self.parse_assign_rhs();
            } else if self.at_op(",") {
                let span = self.span();
                self.error("NYX1209", "annotated assignment takes one target", span);
            }
            let id = self.id();
            let span = start.to(self.prev_end());
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::AnnAssign {
                    target: first,
                    annotation,
                    value,
                },
            });
        }
        if let Some((op, op_span)) = self.peek_augassign() {
            self.advance();
            let value = self.parse_expression_list()?;
            self.check_target(&first);
            let id = self.id();
            let span = start.to(self.prev_end());
            let _ = op_span;
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::AugAssign {
                    target: first,
                    op,
                    value,
                },
            });
        }
        if self.at_op("=") {
            let mut targets = vec![first];
            while self.at_op("=") {
                self.advance();
                let e = self.parse_assign_rhs()?;
                targets.push(e);
            }
            for t in targets.iter().take(targets.len().saturating_sub(1)) {
                self.check_target(t);
            }
            let value = targets.pop()?;
            let id = self.id();
            let span = start.to(value.span);
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Assign { targets, value },
            });
        }
        let id = self.id();
        let span = start.to(first.span);
        Some(Stmt {
            id,
            span,
            kind: StmtKind::Expr(first),
        })
    }

    /// A statement that starts with `yield`: `yield`, `yield v`, `yield a, b`,
    /// `yield from it`, or `yield v = target` (the value sent into the
    /// generator). Returns `None` when the line is not a valid yield statement,
    /// leaving the ordinary expression path to report the syntax error.
    fn parse_yield_statement(&mut self, start: Span) -> Option<Stmt> {
        let first = self.parse_yield_expr(true)?;
        if self.at_op("=") {
            let mut targets = vec![first];
            while self.at_op("=") {
                self.advance();
                targets.push(self.parse_assign_rhs()?);
            }
            for t in targets.iter().take(targets.len().saturating_sub(1)) {
                self.check_target(t);
            }
            let value = targets.pop()?;
            let id = self.id();
            let span = start.to(value.span);
            return Some(Stmt {
                id,
                span,
                kind: StmtKind::Assign { targets, value },
            });
        }
        let id = self.id();
        let span = start.to(first.span);
        Some(Stmt {
            id,
            span,
            kind: StmtKind::Expr(first),
        })
    }

    fn check_target(&mut self, e: &Expr) {
        let ok = matches!(
            e.kind,
            ExprKind::Name(_)
                | ExprKind::Attribute(_, _)
                | ExprKind::Subscript(_, _)
                | ExprKind::Tuple(_)
                | ExprKind::List(_)
                | ExprKind::Starred(_)
        );
        if !ok {
            self.error("NYX1206", "cannot assign to this expression", e.span);
        }
    }

    fn peek_augassign(&self) -> Option<(BinOp, Span)> {
        const OPS: [(&str, BinOp); 13] = [
            ("+=", BinOp::Add),
            ("-=", BinOp::Sub),
            ("*=", BinOp::Mul),
            ("/=", BinOp::Div),
            ("//=", BinOp::FloorDiv),
            ("%=", BinOp::Mod),
            ("**=", BinOp::Pow),
            ("&=", BinOp::BitAnd),
            ("|=", BinOp::BitOr),
            ("^=", BinOp::BitXor),
            (">>=", BinOp::RShift),
            ("<<=", BinOp::LShift),
            ("@=", BinOp::MatMul),
        ];
        if !matches!(self.kind(), Some(TokKind::Op)) {
            return None;
        }
        let t = self.cur_text();
        for (op, bin) in OPS.iter() {
            if t == *op {
                return Some((*bin, self.span()));
            }
        }
        None
    }
    fn parse_block(&mut self) -> Vec<Stmt> {
        let mut body = Vec::new();
        if !self.expect_op(":", "after the header") {
            self.sync_stmt();
            return body;
        }
        if self.eat(TokKind::Newline) {
            self.open_suites.push(SuiteKind::Block);
            if !self.eat(TokKind::Indent) {
                let span = self.span();
                self.error("NYX1202", "expected an indented block", span);
                return body;
            }
            while !self.pending.is_empty()
                || (!self.eof() && !self.at(TokKind::Dedent) && !self.at(TokKind::EndMarker))
            {
                if self.eat(TokKind::Newline) {
                    continue;
                }
                let before = self.pos;
                if let Some(s) = self.parse_statement() {
                    body.push(s);
                } else if self.pos == before {
                    self.advance();
                }
            }
            self.eat(TokKind::Dedent);
            self.open_suites.pop();
        } else {
            // An inline suite ends with its line, so the `SuiteKind::Inline`
            // marker has to be withdrawn before anything else is parsed;
            // otherwise a following `else:`/`elif` on its own line still sees
            // an inline suite and is rejected.
            let depth = self.open_suites.len();
            self.open_suites.push(SuiteKind::Inline);
            let saved = self.inline_suite;
            self.inline_suite = true;
            body.extend(self.parse_simple_statements());
            self.inline_suite = saved;
            self.open_suites.truncate(depth);
        }
        body
    }

    fn parse_if(&mut self) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let cond = self.parse_named_expression()?;
        let body = self.parse_block();
        let mut orelse = Vec::new();
        if self.at_name("elif") {
            let s = self.parse_if()?;
            orelse.push(s);
        } else if self.clause_keyword("else") {
            self.advance();
            orelse = self.parse_block();
        }
        let id = self.id();
        let span = start.to(self.prev_end());
        Some(Stmt {
            id,
            span,
            kind: StmtKind::If { cond, body, orelse },
        })
    }

    /// Is `name` here a clause keyword (`else`, `elif`) of the enclosing suite
    /// rather than a bare name in a nested inline type-alias body?
    fn clause_keyword(&self, name: &str) -> bool {
        if !self.at_name(name) {
            return false;
        }
        matches!(
            *self.open_suites.last().unwrap_or(&SuiteKind::Block),
            SuiteKind::Block
        )
    }

    fn parse_while(&mut self) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let cond = self.parse_named_expression()?;
        let body = self.parse_block();
        let mut orelse = Vec::new();
        if self.clause_keyword("else") {
            self.advance();
            orelse = self.parse_block();
        }
        let id = self.id();
        let span = start.to(self.prev_end());
        Some(Stmt {
            id,
            span,
            kind: StmtKind::While { cond, body, orelse },
        })
    }

    fn parse_for(&mut self, is_async: bool) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let target = self.parse_target_list()?;
        if !self.eat_name("in") {
            let span = self.span();
            self.error("NYX1202", "expected in after the for target", span);
        }
        let iter = self.parse_expression_list()?;
        let body = self.parse_block();
        let mut orelse = Vec::new();
        if self.at_name("else") {
            self.advance();
            orelse = self.parse_block();
        }
        let id = self.id();
        let span = start.to(self.prev_end());
        Some(Stmt {
            id,
            span,
            kind: StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async,
            },
        })
    }

    fn parse_target_list(&mut self) -> Option<Expr> {
        let first = self.parse_unary_target()?;
        if !self.at_op(",") {
            return Some(first);
        }
        let start = first.span;
        let mut items = vec![first];
        while self.eat_op(",") {
            if self.at_name("in") {
                break;
            }
            match self.parse_unary_target() {
                Some(e) => items.push(e),
                None => break,
            }
        }
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Tuple(items),
        })
    }

    fn parse_unary_target(&mut self) -> Option<Expr> {
        let start = self.span();
        if self.at_op("*") {
            self.advance();
            let inner = self.parse_unary_target()?;
            let span = start.to(inner.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Starred(Box::new(inner)),
            });
        }
        if self.at_op("(") || self.at_op("[") {
            let close = if self.at_op("(") { ")" } else { "]" };
            self.advance();
            let mut items = Vec::new();
            while !self.at_op(close) && !self.eof() {
                match self.parse_unary_target() {
                    Some(e) => items.push(e),
                    None => break,
                }
                if !self.eat_op(",") {
                    break;
                }
            }
            self.expect_op(close, "to close the target");
            let span = start.to(self.prev_end());
            let id = self.id();
            let kind = if close == ")" {
                ExprKind::Tuple(items)
            } else {
                ExprKind::List(items)
            };
            return Some(Expr { id, span, kind });
        }
        let e = self.parse_postfix()?;
        Some(e)
    }

    fn parse_try(&mut self) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let body = self.parse_block();
        let mut handlers = Vec::new();
        let mut orelse = Vec::new();
        let mut finally = Vec::new();
        while self.at_name("except") {
            let hstart = self.span();
            self.advance();
            let is_star = self.eat_op("*");
            let mut ty = None;
            let mut name = None;
            if !self.at_op(":") {
                ty = self.parse_expression();
                if self.at_name("as") {
                    self.advance();
                    if self.at(TokKind::Name) {
                        name = Some(self.cur_text().to_string());
                        self.advance();
                    }
                }
            }
            let hbody = self.parse_block();
            let hspan = hstart.to(self.prev_end());
            handlers.push(ExceptHandler {
                ty,
                name,
                body: hbody,
                span: hspan,
                is_star,
            });
        }
        if self.at_name("else") {
            self.advance();
            orelse = self.parse_block();
        }
        if self.at_name("finally") {
            self.advance();
            finally = self.parse_block();
        }
        if handlers.is_empty() && finally.is_empty() {
            let span = self.prev_end();
            self.error(
                "NYX1201",
                "a try block needs at least one except or a finally block",
                span,
            );
        }
        let id = self.id();
        let span = start.to(self.prev_end());
        Some(Stmt {
            id,
            span,
            kind: StmtKind::Try {
                body,
                handlers,
                orelse,
                finally,
            },
        })
    }

    fn parse_with(&mut self, is_async: bool) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        // PEP 617 allows the manager list to be parenthesised:
        //     with (open(a) as f, open(b) as g):
        // The parentheses are ambiguous with an ordinary expression used as a
        // single manager, and the grammar settles it: the parentheses belong to
        // the statement when the group's `)` is immediately followed by `:`.
        let parenthesised = self.at_op("(") && self.paren_group_is_manager_list();
        if parenthesised {
            self.advance();
        }
        let mut items = Vec::new();
        loop {
            let context = if parenthesised {
                self.parse_named_expression()?
            } else {
                self.parse_expression()?
            };
            let mut target = None;
            if self.at_name("as") {
                self.advance();
                target = self.parse_unary_target();
            }
            items.push(WithItem { context, target });
            if !self.eat_op(",") {
                break;
            }
            // A trailing comma before the closing parenthesis is allowed:
            // `with (a as f,):` is one manager, not a syntax error.
            if parenthesised && self.at_op(")") {
                break;
            }
        }
        if parenthesised && !self.eat_op(")") {
            let span = self.span();
            self.error("NYX1202", "expected ) to close the manager list", span);
            return None;
        }
        let body = self.parse_block();
        let id = self.id();
        let span = start.to(self.prev_end());
        Some(Stmt {
            id,
            span,
            kind: StmtKind::With {
                items,
                body,
                is_async,
            },
        })
    }

    /// Whether the parenthesis group starting at the cursor is a parenthesised
    /// manager list rather than one parenthesised expression.
    ///
    /// The grammar (docs/spec/01-lexical-and-grammar.md) allows
    /// `with (item, item, ...):`, where the parentheses belong to the statement.
    /// That reading applies exactly when the group's closing parenthesis is the
    /// last token before the `:` of the `with` line: `with (a, b):` is two
    /// managers, while `with (a, b), c:` and `with (a).b:` use the parentheses
    /// inside a larger expression and stay one manager each. An `as` inside the
    /// group is not what decides it — CPython treats `with (a, b):` as two
    /// managers even with no `as` at all.
    fn paren_group_is_manager_list(&self) -> bool {
        debug_assert!(self.at_op("("));
        let mut depth = 0usize;
        let mut i = self.pos;
        while let Some(tok) = self.toks.get(i) {
            let text = self.file.slice(tok.span);
            match tok.kind {
                TokKind::Op => match text {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => {
                        depth -= 1;
                        if depth == 0 {
                            // The group is a manager list when nothing but the
                            // statement's `:` follows it.
                            return matches!(
                                self.toks
                                    .get(i + 1)
                                    .map(|t| (t.kind, self.file.slice(t.span))),
                                Some((TokKind::Op, ":"))
                            );
                        }
                    }
                    _ => {}
                },
                // A logical line end before the group closes means the text is
                // malformed; leave it to the normal parse to report.
                TokKind::Newline | TokKind::EndMarker => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn parse_funcdef(&mut self, is_async: bool, decorators: Vec<Expr>) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let name = if self.at(TokKind::Name) {
            let n = self.cur_text().to_string();
            self.advance();
            n
        } else {
            let span = self.span();
            self.error("NYX1201", "expected a function name after def", span);
            return None;
        };
        let type_params = if self.at_op("[") {
            self.parse_type_param_list()?
        } else {
            Vec::new()
        };
        let params = if self.at_op("(") {
            self.parse_params()
        } else {
            let span = self.span();
            self.error("NYX1202", "expected ( after the function name", span);
            Vec::new()
        };
        let mut returns = None;
        // `->` lexes as one operator, so the return annotation is a single token.
        if self.at_op("->") {
            self.advance();
            returns = self.parse_expression();
        }
        let body = self.parse_block();
        let id = self.id();
        let span = start.to(self.prev_end());
        Some(Stmt {
            id,
            span,
            kind: StmtKind::FunctionDef {
                name,
                type_params,
                params,
                body,
                decorators,
                returns,
                is_async,
            },
        })
    }

    fn parse_params(&mut self) -> Vec<Param> {
        let mut params = Vec::new();
        if !self.eat_op("(") {
            return params;
        }
        let mut seen_star = false;
        let mut kwargs_seen = false;
        while !self.at_op(")") && !self.eof() && !self.at(TokKind::Newline) {
            let pstart = self.span();
            if self.at_op("/") {
                self.advance();
                for p in params.iter_mut() {
                    if p.kind == ParamKind::Normal {
                        p.kind = ParamKind::PositionalOnly;
                    }
                }
                self.eat_op(",");
                continue;
            }
            let mut kind = if seen_star {
                ParamKind::KeywordOnly
            } else {
                ParamKind::Normal
            };
            if self.at_op("*") {
                self.advance();
                if self.at(TokKind::Name) {
                    kind = ParamKind::VarArgs;
                    seen_star = true;
                } else {
                    // A bare `*` marks every following parameter keyword-only.
                    seen_star = true;
                    self.eat_op(",");
                    continue;
                }
            } else if self.at_op("**") {
                self.advance();
                kind = ParamKind::KwArgs;
                kwargs_seen = true;
            }
            if !self.at(TokKind::Name) {
                let span = self.span();
                self.error("NYX1201", "expected a parameter name", span);
                break;
            }
            let name = self.cur_text().to_string();
            self.advance();
            // `x: T` — the annotation is parsed and dropped; this tier does not
            // check types, and PEP 649 deferred annotations are not in force, so
            // nothing later needs the expression.
            let annotation = if self.eat_op(":") {
                self.parse_single_expression()
            } else {
                None
            };
            let mut default = None;
            if self.eat_op("=") {
                default = self.parse_single_expression();
            }
            let span = pstart.to(self.prev_end());
            params.push(Param {
                name,
                annotation,
                default,
                kind,
                span,
            });
            if kwargs_seen {
                if !self.eat_op(",") {
                    break;
                }
                continue;
            }
            if !self.eat_op(",") {
                break;
            }
        }
        self.expect_op(")", "to close the parameter list");
        params
    }

    fn parse_classdef(&mut self, decorators: Vec<Expr>) -> Option<Stmt> {
        let start = self.span();
        self.advance();
        let name = if self.at(TokKind::Name) {
            let n = self.cur_text().to_string();
            self.advance();
            n
        } else {
            let span = self.span();
            self.error("NYX1201", "expected a class name", span);
            return None;
        };
        let type_params = if self.at_op("[") {
            self.parse_type_param_list()?
        } else {
            Vec::new()
        };
        let mut bases = Vec::new();
        let mut kwargs = Vec::new();
        if self.at_op("(") {
            self.advance();
            while !self.at_op(")") && !self.eof() {
                // `class C(Base, metaclass=M, **kw)` — a bare name followed by
                // `=` is a keyword argument, everything else is a base.
                let name_start = self.span();
                let keyword = if self.at(TokKind::Name)
                    && matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Op))
                    && self.text_at(1) == "="
                {
                    let n = self.cur_text().to_string();
                    self.advance();
                    self.advance();
                    match self.parse_expression() {
                        Some(e) => Some((n, e)),
                        None => None,
                    }
                } else {
                    let _ = name_start;
                    None
                };
                match keyword {
                    Some((n, e)) => kwargs.push((n, e)),
                    None => {
                        if let Some(e) = self.parse_expression() {
                            bases.push(e);
                        }
                    }
                }
                if !self.eat_op(",") {
                    break;
                }
            }
            self.expect_op(")", "to close the base list");
        }
        let body = self.parse_block();
        let id = self.id();
        let span = start.to(self.prev_end());
        Some(Stmt {
            id,
            span,
            kind: StmtKind::ClassDef {
                name,
                type_params,
                bases,
                kwargs,
                body,
                decorators,
            },
        })
    }
    // ---- expressions -------------------------------------------------

    /// The right-hand side of `=`: `a = yield v` is legal Python, while
    /// `a = yield v, w` is not (`yield` swallows the whole item list).
    fn parse_assign_rhs(&mut self) -> Option<Expr> {
        self.parse_expression_list()
    }

    pub fn at_yield(&self) -> bool {
        self.at_name("yield")
    }

    /// Is the token at offset `n` a name that would turn `yield` into a binary
    /// operand (Python 2's `yield x`, or the operator keywords)? When it is,
    /// CPython parses `yield` as a floating generator expression and reports a
    /// `SyntaxError` at the name: `print(yield)` and `f(yield + 1)`.
    fn yield_followed_by_operand(&self, n: usize) -> bool {
        if !matches!(self.nth(n).map(|t| t.kind), Some(TokKind::Name)) {
            return false;
        }
        matches!(
            self.text_at(n),
            "and" | "or" | "not" | "in" | "is" | "if" | "else" | "for"
        ) || (self.text_at(n) == "async" && self.text_at(n + 1) == "for")
    }

    /// If a floating `yield` here would be followed by an unexpected operand,
    /// emit CPython's diagnostic and consume the name. Returns true when it did.
    fn report_yield_operand(&mut self) -> bool {
        if !self.yield_followed_by_operand(1) {
            return false;
        }
        let span = self.nth(1).map(|t| t.span).unwrap_or_else(|| self.span());
        let name = self.text_at(1).to_string();
        self.error(
            "NYX1219",
            format!("invalid syntax: '{}' after a yield expression", name),
            span,
        );
        self.advance();
        true
    }

    /// `'yield' [yield_arg]` with `yield_arg: 'from' test | testlist`.
    ///
    /// `item_list` is true in statement position, where `yield 1, 2` yields the
    /// tuple `(1, 2)`; the `yield from` operand is always a single `test`.
    fn parse_yield_expr(&mut self, item_list: bool) -> Option<Expr> {
        let start = self.span();
        self.advance();
        if self.at_name("from") {
            self.advance();
            let value = self.parse_expression()?;
            let span = start.to(value.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Yield {
                    value: Some(Box::new(value)),
                    from: true,
                },
            });
        }
        let value = if self.at(TokKind::Newline)
            || self.at(TokKind::EndMarker)
            || self.at_op(";")
            || self.at_op(")")
            || self.at_op("]")
            || self.at_op("}")
            || self.at_op(",")
            || self.at_op(":")
            || self.at_op("=")
        {
            None
        } else if item_list {
            self.parse_expression_list()
        } else {
            self.parse_expression()
        };
        let end = match &value {
            Some(v) => start.to(v.span),
            None => start,
        };
        let id = self.id();
        Some(Expr {
            id,
            span: end,
            kind: ExprKind::Yield {
                value: value.map(Box::new),
                from: false,
            },
        })
    }

    pub fn parse_expression_list(&mut self) -> Option<Expr> {
        let first = self.parse_expression()?;
        if !self.at_op(",") {
            return Some(first);
        }
        let start = first.span;
        let mut items = vec![first];
        while self.eat_op(",") {
            if self.at(TokKind::Newline)
                || self.at(TokKind::EndMarker)
                || self.at_op(")")
                || self.at_op("]")
                || self.at_op("}")
                || self.at_op(":")
                || self.at_op("=")
            {
                break;
            }
            if self.at_op("*") {
                let s = self.span();
                self.advance();
                let inner = self.parse_expression()?;
                let span = s.to(inner.span);
                let id = self.id();
                items.push(Expr {
                    id,
                    span,
                    kind: ExprKind::Starred(Box::new(inner)),
                });
                continue;
            }
            match self.parse_expression() {
                Some(e) => items.push(e),
                None => break,
            }
        }
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Tuple(items),
        })
    }

    pub fn parse_named_expression(&mut self) -> Option<Expr> {
        if self.at(TokKind::Name) && self.text_at(1) == ":=" {
            let start = self.span();
            let name = self.cur_text().to_string();
            self.advance();
            self.advance();
            let value = self.parse_single_expression()?;
            let span = start.to(value.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::NamedExpr(name, Box::new(value)),
            });
        }
        self.parse_expression()
    }

    /// A single `test`, where `yield` must be parenthesised: annotations,
    /// parameter defaults and the right-hand side of `:=`.
    fn parse_single_expression(&mut self) -> Option<Expr> {
        if self.at_yield() {
            let span = self.span();
            self.error(
                "NYX1219",
                "invalid syntax: a yield expression must be parenthesized here",
                span,
            );
        }
        self.parse_expression()
    }

    pub fn parse_expression(&mut self) -> Option<Expr> {
        if self.at_name("lambda") {
            return self.parse_lambda();
        }
        // `yield` as an expression operand (`v = yield`, `v = yield x`,
        // `[yield]`). Its operand is a single `test` here, so `x = yield a, b`
        // stays a syntax error exactly as in CPython; the trailing comma is
        // handled by `parse_expression_list`, which is how `x = yield a, b`
        // reports an error and how `(yield a, b)` works.
        if self.at_yield() {
            return self.parse_yield_expr(false);
        }
        let e = self.parse_or()?;
        if self.at_name("if") {
            self.advance();
            let cond = self.parse_or()?;
            if !self.eat_name("else") {
                let span = self.span();
                self.error("NYX1202", "expected else in a conditional expression", span);
                return Some(e);
            }
            let orelse = self.parse_expression()?;
            let span = e.span.to(orelse.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::IfExp(Box::new(cond), Box::new(e), Box::new(orelse)),
            });
        }
        Some(e)
    }

    fn parse_lambda(&mut self) -> Option<Expr> {
        let start = self.span();
        self.advance();
        let mut params = Vec::new();
        while !self.at_op(":") && !self.eof() {
            let pstart = self.span();
            let mut kind = ParamKind::Normal;
            if self.at_op("*") {
                self.advance();
                kind = ParamKind::VarArgs;
            } else if self.at_op("**") {
                self.advance();
                kind = ParamKind::KwArgs;
            }
            if !self.at(TokKind::Name) {
                break;
            }
            let name = self.cur_text().to_string();
            self.advance();
            // A lambda parameter takes no annotation in Python.
            let mut default = None;
            if self.eat_op("=") {
                default = self.parse_single_expression();
            }
            let span = pstart.to(self.prev_end());
            params.push(Param {
                name,
                annotation: None,
                default,
                kind,
                span,
            });
            if !self.eat_op(",") {
                break;
            }
        }
        self.expect_op(":", "after lambda parameters");
        let body = self.parse_expression()?;
        let span = start.to(body.span);
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Lambda(params, Box::new(body)),
        })
    }

    fn parse_or(&mut self) -> Option<Expr> {
        let first = self.parse_and()?;
        let mut items = vec![first.clone()];
        let mut matched = false;
        while self.at_name("or") {
            matched = true;
            self.advance();
            items.push(self.parse_and()?);
        }
        let _ = first;
        if !matched {
            return items.pop();
        }
        let span = items.first()?.span.to(items.last()?.span);
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::BoolOp(BoolOpKind::Or, items),
        })
    }

    fn parse_and(&mut self) -> Option<Expr> {
        let first = self.parse_not()?;
        let mut items = vec![first];
        while self.at_name("and") {
            self.advance();
            items.push(self.parse_not()?);
        }
        if items.len() == 1 {
            return items.pop();
        }
        let span = items.first()?.span.to(items.last()?.span);
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::BoolOp(BoolOpKind::And, items),
        })
    }

    fn parse_not(&mut self) -> Option<Expr> {
        if self.at_name("not") {
            let start = self.span();
            self.advance();
            let inner = self.parse_not()?;
            let span = start.to(inner.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::UnaryOp(UnaryOp::Not, Box::new(inner)),
            });
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Option<Expr> {
        let first = self.parse_bitor()?;
        let mut ops: Vec<(CmpOp, Expr)> = Vec::new();
        loop {
            let op = if self.at_op("==") {
                Some(CmpOp::Eq)
            } else if self.at_op("!=") {
                Some(CmpOp::NotEq)
            } else if self.at_op("<") {
                Some(CmpOp::Lt)
            } else if self.at_op("<=") {
                Some(CmpOp::LtE)
            } else if self.at_op(">") {
                Some(CmpOp::Gt)
            } else if self.at_op(">=") {
                Some(CmpOp::GtE)
            } else if self.at_name("in") {
                Some(CmpOp::In)
            } else if self.at_name("is") {
                if self.text_at(1) == "not" {
                    self.advance();
                    self.advance();
                    let right = self.parse_bitor()?;
                    ops.push((CmpOp::IsNot, right));
                    continue;
                }
                Some(CmpOp::Is)
            } else if self.at_name("not") && self.text_at(1) == "in" {
                self.advance();
                self.advance();
                let right = self.parse_bitor()?;
                ops.push((CmpOp::NotIn, right));
                continue;
            } else {
                None
            };
            match op {
                Some(op) => {
                    self.advance();
                    let right = self.parse_bitor()?;
                    ops.push((op, right));
                }
                None => break,
            }
        }
        if ops.is_empty() {
            return Some(first);
        }
        let span = first.span.to(ops.last()?.1.span);
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Compare(Box::new(first), ops),
        })
    }

    fn binop_level(
        &mut self,
        table: &[(&str, BinOp)],
        next: fn(&mut Self) -> Option<Expr>,
    ) -> Option<Expr> {
        let mut left = next(self)?;
        loop {
            let mut matched = None;
            if matches!(self.kind(), Some(TokKind::Op)) {
                let t = self.cur_text();
                for (op, bin) in table.iter() {
                    if t == *op {
                        matched = Some(*bin);
                        break;
                    }
                }
            }
            let op = match matched {
                Some(op) => op,
                None => break,
            };
            self.advance();
            let right = match next(self) {
                Some(r) => r,
                None => break,
            };
            let span = left.span.to(right.span);
            let id = self.id();
            left = Expr {
                id,
                span,
                kind: ExprKind::BinOp(op, Box::new(left), Box::new(right)),
            };
        }
        Some(left)
    }

    fn parse_bitor(&mut self) -> Option<Expr> {
        self.binop_level(&[("|", BinOp::BitOr)], |p| p.parse_bitxor())
    }

    fn parse_bitxor(&mut self) -> Option<Expr> {
        self.binop_level(&[("^", BinOp::BitXor)], |p| p.parse_bitand())
    }

    fn parse_bitand(&mut self) -> Option<Expr> {
        self.binop_level(&[("&", BinOp::BitAnd)], |p| p.parse_shift())
    }

    fn parse_shift(&mut self) -> Option<Expr> {
        self.binop_level(&[("<<", BinOp::LShift), (">>", BinOp::RShift)], |p| {
            p.parse_arith()
        })
    }

    fn parse_arith(&mut self) -> Option<Expr> {
        self.binop_level(&[("+", BinOp::Add), ("-", BinOp::Sub)], |p| p.parse_term())
    }

    fn parse_term(&mut self) -> Option<Expr> {
        self.binop_level(
            &[
                ("*", BinOp::Mul),
                ("/", BinOp::Div),
                ("//", BinOp::FloorDiv),
                ("%", BinOp::Mod),
                ("@", BinOp::MatMul),
            ],
            |p| p.parse_factor(),
        )
    }

    fn parse_factor(&mut self) -> Option<Expr> {
        let start = self.span();
        if self.at_op("+") {
            self.advance();
            let inner = self.parse_factor()?;
            let span = start.to(inner.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::UnaryOp(UnaryOp::Pos, Box::new(inner)),
            });
        }
        if self.at_op("-") {
            self.advance();
            let inner = self.parse_factor()?;
            let span = start.to(inner.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::UnaryOp(UnaryOp::Neg, Box::new(inner)),
            });
        }
        if self.at_op("~") {
            self.advance();
            let inner = self.parse_factor()?;
            let span = start.to(inner.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::UnaryOp(UnaryOp::Invert, Box::new(inner)),
            });
        }
        if self.at_name("await") {
            self.advance();
            let inner = self.parse_factor()?;
            let span = start.to(inner.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Await(Box::new(inner)),
            });
        }
        self.parse_power()
    }

    fn parse_power(&mut self) -> Option<Expr> {
        let base = self.parse_postfix()?;
        if self.at_op("**") {
            self.advance();
            let exp = self.parse_factor()?;
            let span = base.span.to(exp.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::BinOp(BinOp::Pow, Box::new(base), Box::new(exp)),
            });
        }
        Some(base)
    }
    fn parse_postfix(&mut self) -> Option<Expr> {
        let mut e = self.parse_atom()?;
        loop {
            if self.at_op(".") {
                self.advance();
                if self.at(TokKind::Name) {
                    let name = self.cur_text().to_string();
                    let end = self.span();
                    self.advance();
                    let span = e.span.to(end);
                    let id = self.id();
                    e = Expr {
                        id,
                        span,
                        kind: ExprKind::Attribute(Box::new(e), name),
                    };
                } else {
                    let span = self.span();
                    self.error("NYX1201", "expected an attribute name after .", span);
                    break;
                }
            } else if self.at_op("(") {
                let args = self.parse_call_args();
                let span = e.span.to(self.prev_end());
                let id = self.id();
                e = Expr {
                    id,
                    span,
                    kind: ExprKind::Call {
                        func: Box::new(e),
                        args,
                        capability: false,
                    },
                };
            } else if self.at_op("[") {
                self.advance();
                let index = self.parse_subscript_index();
                self.expect_op("]", "to close the subscript");
                let span = e.span.to(self.prev_end());
                let id = self.id();
                match index {
                    Some(i) => {
                        e = Expr {
                            id,
                            span,
                            kind: ExprKind::Subscript(Box::new(e), Box::new(i)),
                        };
                    }
                    None => return Some(e),
                }
            } else {
                break;
            }
        }
        Some(e)
    }

    fn parse_subscript_index(&mut self) -> Option<Expr> {
        let start = self.span();
        let first = self.parse_index_item();
        // `a[i, j]` is a single subscript with a tuple index, which is how
        // `dict[str, int]` and `Alias[int, str]` are spelled. An item may be a
        // slice, so `a[1:2, :]` is a tuple of two slices.
        if !self.at_op(",") {
            return first;
        }
        let mut items: Vec<Expr> = Vec::new();
        if let Some(f) = first {
            items.push(f);
        }
        while self.eat_op(",") {
            if self.at_op("]") {
                break;
            }
            match self.parse_index_item() {
                Some(e) => items.push(e),
                None => break,
            }
        }
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Tuple(items),
        })
    }

    /// One element of a subscript: either a bare expression or a slice.
    fn parse_index_item(&mut self) -> Option<Expr> {
        let start = self.span();
        let mut lower = None;
        let mut upper = None;
        let mut step = None;
        let mut is_slice = false;
        if !self.at_op(":") {
            lower = self.parse_expression();
        }
        if self.at_op(":") {
            is_slice = true;
            self.advance();
            if !self.at_op(":") && !self.at_op("]") && !self.at_op(",") {
                upper = self.parse_expression();
            }
            if self.at_op(":") {
                self.advance();
                if !self.at_op("]") && !self.at_op(",") {
                    step = self.parse_expression();
                }
            }
        }
        if !is_slice {
            return lower;
        }
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Slice {
                lower: lower.map(Box::new),
                upper: upper.map(Box::new),
                step: step.map(Box::new),
            },
        })
    }

    fn parse_call_args(&mut self) -> Vec<Arg> {
        let mut args = Vec::new();
        if !self.eat_op("(") {
            return args;
        }
        while !self.at_op(")") && !self.eof() && !self.at(TokKind::Newline) {
            if self.at_op("**") {
                self.advance();
                if let Some(e) = self.parse_expression() {
                    args.push(Arg {
                        value: e,
                        name: None,
                        starred: false,
                        double_starred: true,
                    });
                }
            } else if self.at_op("*") {
                self.advance();
                if let Some(e) = self.parse_expression() {
                    args.push(Arg {
                        value: e,
                        name: None,
                        starred: true,
                        double_starred: false,
                    });
                }
            } else if self.at(TokKind::Name) && self.text_at(1) == "=" {
                let name = self.cur_text().to_string();
                self.advance();
                self.advance();
                if self.at_yield() {
                    let span = self.span();
                    self.error(
                        "NYX1219",
                        "invalid syntax: a yield expression must be parenthesized here",
                        span,
                    );
                }
                if let Some(e) = self.parse_expression() {
                    args.push(Arg {
                        value: e,
                        name: Some(name),
                        starred: false,
                        double_starred: false,
                    });
                }
            } else {
                if self.at_yield() && self.yield_followed_by_operand(1) {
                    self.report_yield_operand();
                    args.push(Arg {
                        value: Expr {
                            id: self.id(),
                            span: self.prev_end(),
                            kind: ExprKind::None,
                        },
                        name: None,
                        starred: false,
                        double_starred: false,
                    });
                } else {
                    match self.parse_expression() {
                        Some(e) => {
                            // `f(x for x in y)`: a generator expression is the only
                            // argument and takes the place of the closing paren.
                            if self.at_name("for")
                                || (self.at_name("async") && self.text_at(1) == "for")
                            {
                                let comps = self.parse_comprehensions();
                                let span = e.span.to(self.prev_end());
                                self.expect_op(")", "to close the generator expression");
                                let id = self.id();
                                args.push(Arg {
                                    value: Expr {
                                        id,
                                        span,
                                        kind: ExprKind::GeneratorExp(Box::new(e), comps),
                                    },
                                    name: None,
                                    starred: false,
                                    double_starred: false,
                                });
                                return args;
                            }
                            args.push(Arg {
                                value: e,
                                name: None,
                                starred: false,
                                double_starred: false,
                            })
                        }
                        None => break,
                    }
                }
            }
            if !self.eat_op(",") {
                break;
            }
        }
        self.expect_op(")", "to close the argument list");
        args
    }

    fn parse_atom(&mut self) -> Option<Expr> {
        let start = self.span();
        if self.eof() {
            return None;
        }
        let kind = self.kind()?;
        match kind {
            TokKind::Name => {
                let text = self.cur_text();
                if text == "call" && self.dialect == Dialect::Nyxo {
                    if let Some(e) = self.try_capability_call() {
                        return Some(e);
                    }
                }
                let name = text.to_string();
                self.advance();
                match name.as_str() {
                    "True" => {
                        let id = self.id();
                        return Some(Expr {
                            id,
                            span: start,
                            kind: ExprKind::Bool(true),
                        });
                    }
                    "False" => {
                        let id = self.id();
                        return Some(Expr {
                            id,
                            span: start,
                            kind: ExprKind::Bool(false),
                        });
                    }
                    "None" => {
                        let id = self.id();
                        return Some(Expr {
                            id,
                            span: start,
                            kind: ExprKind::None,
                        });
                    }
                    _ => {}
                }
                if name == "yield" {
                    // This is CPython's "cannot use assignment expressions
                    // with a yield expression" case: `(x := yield)`.
                    self.error(
                        "NYX1219",
                        "invalid syntax: 'yield' is only allowed as a standalone \
                         yield expression or on the right of an assignment, or \
                         parenthesized",
                        start,
                    );
                } else if is_keyword(&name) {
                    self.error(
                        "NYX1201",
                        format!("cannot use the keyword {} as an expression", name),
                        start,
                    );
                }
                let id = self.id();
                Some(Expr {
                    id,
                    span: start,
                    kind: ExprKind::Name(name),
                })
            }
            TokKind::Number => {
                let text = self.cur_text().to_string();
                self.advance();
                self.make_number(&text, start)
            }
            TokKind::Str { flags } => self.parse_string_group(flags, start),
            TokKind::Op => {
                if self.at_op("(") {
                    return self.parse_paren();
                }
                if self.at_op("[") {
                    return self.parse_list_display();
                }
                if self.at_op("{") {
                    return self.parse_brace_display();
                }
                if self.at_op("...") {
                    self.advance();
                    let id = self.id();
                    return Some(Expr {
                        id,
                        span: start,
                        kind: ExprKind::Ellipsis,
                    });
                }
                self.unexpected();
                None
            }
            _ => {
                self.unexpected();
                None
            }
        }
    }

    fn try_capability_call(&mut self) -> Option<Expr> {
        if !matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Name)) {
            return None;
        }
        let start = self.span();
        self.advance();
        let mut func = {
            let s = self.span();
            let n = self.cur_text().to_string();
            self.advance();
            let id = self.id();
            Expr {
                id,
                span: s,
                kind: ExprKind::Name(n),
            }
        };
        while self.at_op(".") && matches!(self.nth(1).map(|t| t.kind), Some(TokKind::Name)) {
            self.advance();
            let s = self.span();
            let n = self.cur_text().to_string();
            self.advance();
            let span = func.span.to(s);
            let id = self.id();
            func = Expr {
                id,
                span,
                kind: ExprKind::Attribute(Box::new(func), n),
            };
        }
        if !self.at_op("(") {
            return None;
        }
        let args = self.parse_call_args();
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Call {
                func: Box::new(func),
                args,
                capability: true,
            },
        })
    }
    fn parse_paren(&mut self) -> Option<Expr> {
        let start = self.span();
        self.advance();
        if self.eat_op(")") {
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Tuple(Vec::new()),
            });
        }
        // `(yield)` and `(yield v)` are parenthesised atoms; `(yield 1, 2)`
        // yields a tuple, while `(yield from it)` delegates.
        let first = if self.at_yield() {
            self.parse_yield_expr(true)?
        } else {
            self.parse_star_or_expr()?
        };
        if self.at_name("for") || (self.at_name("async") && self.text_at(1) == "for") {
            let comps = self.parse_comprehensions();
            self.expect_op(")", "to close the generator expression");
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::GeneratorExp(Box::new(first), comps),
            });
        }
        if self.at_op(",") {
            let mut items = vec![first];
            while self.eat_op(",") {
                if self.at_op(")") {
                    break;
                }
                let next = if self.at_yield() {
                    self.parse_yield_expr(true)
                } else {
                    self.parse_star_or_expr()
                };
                match next {
                    Some(e) => items.push(e),
                    None => break,
                }
            }
            self.expect_op(")", "to close the tuple");
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Tuple(items),
            });
        }
        self.expect_op(")", "to close the parenthesised expression");
        Some(first)
    }

    fn parse_star_or_expr(&mut self) -> Option<Expr> {
        if self.at_op("*") {
            let start = self.span();
            self.advance();
            let inner = self.parse_expression()?;
            let span = start.to(inner.span);
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Starred(Box::new(inner)),
            });
        }
        self.parse_named_expression()
    }

    fn parse_list_display(&mut self) -> Option<Expr> {
        let start = self.span();
        self.advance();
        if self.eat_op("]") {
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::List(Vec::new()),
            });
        }
        let first = self.parse_star_or_expr()?;
        if self.at_name("for") || (self.at_name("async") && self.text_at(1) == "for") {
            let comps = self.parse_comprehensions();
            self.expect_op("]", "to close the list comprehension");
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::ListComp(Box::new(first), comps),
            });
        }
        let mut items = vec![first];
        while self.eat_op(",") {
            if self.at_op("]") {
                break;
            }
            match self.parse_star_or_expr() {
                Some(e) => items.push(e),
                None => break,
            }
        }
        self.expect_op("]", "to close the list");
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::List(items),
        })
    }

    fn parse_brace_display(&mut self) -> Option<Expr> {
        let start = self.span();
        self.advance();
        if self.eat_op("}") {
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Dict(Vec::new()),
            });
        }
        if self.at_op("**") {
            self.advance();
            let first = self.parse_expression()?;
            let mut entries = vec![(None, first)];
            while self.eat_op(",") {
                if self.at_op("}") {
                    break;
                }
                if self.eat_op("**") {
                    if let Some(e) = self.parse_expression() {
                        entries.push((None, e));
                    }
                } else if let (Some(k), true) = (self.parse_expression(), true) {
                    if self.expect_op(":", "between a key and its value") {
                        if let Some(v) = self.parse_expression() {
                            entries.push((Some(k), v));
                        }
                    }
                }
            }
            self.expect_op("}", "to close the dict");
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Dict(entries),
            });
        }
        let key = self.parse_star_or_expr()?;
        if self.at_op(":") {
            self.advance();
            let value = self.parse_expression()?;
            if self.at_name("for") || (self.at_name("async") && self.text_at(1) == "for") {
                let comps = self.parse_comprehensions();
                self.expect_op("}", "to close the dict comprehension");
                let span = start.to(self.prev_end());
                let id = self.id();
                return Some(Expr {
                    id,
                    span,
                    kind: ExprKind::DictComp(Box::new(key), Box::new(value), comps),
                });
            }
            let mut entries = vec![(Some(key), value)];
            while self.eat_op(",") {
                if self.at_op("}") {
                    break;
                }
                if self.eat_op("**") {
                    if let Some(e) = self.parse_expression() {
                        entries.push((None, e));
                    }
                    continue;
                }
                let k = match self.parse_expression() {
                    Some(k) => k,
                    None => break,
                };
                if self.expect_op(":", "between a key and its value") {
                    if let Some(v) = self.parse_expression() {
                        entries.push((Some(k), v));
                    }
                }
            }
            self.expect_op("}", "to close the dict");
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Dict(entries),
            });
        }
        if self.at_name("for") || (self.at_name("async") && self.text_at(1) == "for") {
            let comps = self.parse_comprehensions();
            self.expect_op("}", "to close the set comprehension");
            let span = start.to(self.prev_end());
            let id = self.id();
            return Some(Expr {
                id,
                span,
                kind: ExprKind::SetComp(Box::new(key), comps),
            });
        }
        let mut items = vec![key];
        while self.eat_op(",") {
            if self.at_op("}") {
                break;
            }
            match self.parse_star_or_expr() {
                Some(e) => items.push(e),
                None => break,
            }
        }
        self.expect_op("}", "to close the set");
        let span = start.to(self.prev_end());
        let id = self.id();
        Some(Expr {
            id,
            span,
            kind: ExprKind::Set(items),
        })
    }

    fn parse_comprehensions(&mut self) -> Vec<Comprehension> {
        let mut comps = Vec::new();
        loop {
            let mut is_async = false;
            if self.at_name("async") && self.text_at(1) == "for" {
                is_async = true;
                self.advance();
            }
            if !self.at_name("for") {
                break;
            }
            self.advance();
            let target = match self.parse_target_list() {
                Some(t) => t,
                None => break,
            };
            if !self.eat_name("in") {
                let span = self.span();
                self.error("NYX1202", "expected in in a comprehension", span);
                break;
            }
            let iter = match self.parse_or() {
                Some(i) => i,
                None => break,
            };
            let mut conditions = Vec::new();
            while self.at_name("if") {
                self.advance();
                if let Some(c) = self.parse_or() {
                    conditions.push(c);
                }
            }
            comps.push(Comprehension {
                target,
                iter: Box::new(iter),
                conditions,
                is_async,
            });
        }
        comps
    }
    fn make_number(&mut self, text: &str, span: Span) -> Option<Expr> {
        let cleaned: String = text.chars().filter(|c| *c != '_').collect();
        let id = self.id();
        if cleaned.len() > 1 && cleaned.as_bytes()[0] == b'0' {
            let second = cleaned.as_bytes()[1];
            let radix = match second {
                b'x' | b'X' => Some(16u32),
                b'o' | b'O' => Some(8u32),
                b'b' | b'B' => Some(2u32),
                _ => None,
            };
            if let Some(radix) = radix {
                let digits = &cleaned[2..];
                if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
                    self.error("NYX1205", format!("invalid base-{} literal", radix), span);
                    return Some(Expr {
                        id,
                        span,
                        kind: ExprKind::Int(IntLit::Small(0)),
                    });
                }
                // A base-prefixed literal has no sign and no length limit in
                // CPython, so an over-long digit string is still a valid
                // literal rather than an error. It travels as decimal text and
                // the runtime builds the arbitrary-precision value.
                let value = match i64::from_str_radix(digits, radix) {
                    Ok(v) => IntLit::Small(v),
                    Err(_) => IntLit::Large(radix_to_decimal(digits, radix)),
                };
                return Some(Expr {
                    id,
                    span,
                    kind: ExprKind::Int(value),
                });
            }
        }
        if cleaned.ends_with('j') || cleaned.ends_with('J') {
            // An imaginary literal is a `complex` whose real part is zero, so
            // the imaginary component parses exactly like a float.
            let digits = &cleaned[..cleaned.len() - 1];
            let body = if digits.is_empty() { "1" } else { digits };
            return match body.parse::<f64>() {
                Ok(v) => Some(Expr {
                    id,
                    span,
                    kind: ExprKind::Complex(0.0, v),
                }),
                Err(_) => {
                    self.error("NYX1211", "invalid imaginary literal", span);
                    Some(Expr {
                        id,
                        span,
                        kind: ExprKind::Complex(0.0, 0.0),
                    })
                }
            };
        }
        let is_float = cleaned.contains('.') || cleaned.contains('e') || cleaned.contains('E');
        if is_float {
            return match cleaned.parse::<f64>() {
                Ok(v) => Some(Expr {
                    id,
                    span,
                    kind: ExprKind::Float(v),
                }),
                Err(_) => {
                    self.error("NYX1205", "malformed floating point literal", span);
                    Some(Expr {
                        id,
                        span,
                        kind: ExprKind::Float(0.0),
                    })
                }
            };
        }
        // A decimal literal outside the machine word is a value, not an
        // error: Python integers are arbitrary precision, so `10 ** 30`
        // written out in full is valid and travels as decimal text. Text that
        // is not a number at all is still rejected.
        if !cleaned.chars().all(|c| c.is_ascii_digit()) {
            self.error("NYX1205", "malformed integer literal", span);
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Int(IntLit::Small(0)),
            });
        }
        match cleaned.parse::<i64>() {
            Ok(v) => Some(Expr {
                id,
                span,
                kind: ExprKind::Int(IntLit::Small(v)),
            }),
            Err(_) => {
                let trimmed = cleaned.trim_start_matches('0');
                let text = if trimmed.is_empty() { "0" } else { trimmed };
                Some(Expr {
                    id,
                    span,
                    kind: ExprKind::Int(IntLit::Large(text.to_string())),
                })
            }
        }
    }

    fn parse_string_group(&mut self, first_flags: StrFlags, start: Span) -> Option<Expr> {
        let mut toks: Vec<(Token, StrFlags)> = Vec::new();
        while let Some(t) = self.cur().copied() {
            match t.kind {
                TokKind::Str { flags } => {
                    toks.push((t, flags));
                    self.advance();
                }
                _ => break,
            }
        }
        if toks.is_empty() {
            return None;
        }
        let any_f = toks.iter().any(|(_, f)| f.fstring) || first_flags.fstring;
        let span = start.to(self.prev_end());
        let id = self.id();
        if !any_f {
            let mut text = String::new();
            let mut bytes: Vec<u8> = Vec::new();
            let mut decoded_parts: Vec<(bool, bool, String)> = Vec::new();
            for (t, f) in toks.iter() {
                let (bs, be) = self.literal_body(t.span, *f);
                let body = self.file.text.get(bs..be).unwrap_or("").to_string();
                decoded_parts.push((f.bytes, f.raw, body));
            }
            let is_bytes = decoded_parts.iter().any(|(b, _, _)| *b);
            if is_bytes {
                for (is_b, raw, body) in &decoded_parts {
                    if *is_b {
                        bytes.extend_from_slice(&decode_bytes_escapes(body, *raw));
                    } else {
                        // A mixed bytes/str group is a syntax error in CPython;
                        // keep the non-bytes part as UTF-8 so the parser stays
                        // permissive rather than dropping it.
                        bytes.extend_from_slice(decode_escapes(body, *raw).as_bytes());
                    }
                }
                return Some(Expr {
                    id,
                    span,
                    kind: ExprKind::Bytes(bytes),
                });
            }
            for (_, raw, body) in &decoded_parts {
                text.push_str(&decode_escapes(body, *raw));
            }
            return Some(Expr {
                id,
                span,
                kind: ExprKind::Str(text),
            });
        }
        let mut parts: Vec<FStrPart> = Vec::new();
        for (t, f) in toks.iter() {
            let (bs, be) = self.literal_body(t.span, *f);
            if !f.fstring {
                let body = self.file.text.get(bs..be).unwrap_or("").to_string();
                parts.push(FStrPart {
                    text: Some(decode_escapes(&body, f.raw)),
                    value: None,
                    spec: None,
                    conversion: None,
                    debug: None,
                });
            } else {
                let mut sub = self.parse_fstring_parts(bs, be, f.raw);
                parts.append(&mut sub);
            }
        }
        Some(Expr {
            id,
            span,
            kind: ExprKind::FString(parts),
        })
    }

    fn literal_body(&self, span: Span, _flags: StrFlags) -> (usize, usize) {
        let s = self.file.slice(span);
        let b = s.as_bytes();
        let mut i = 0usize;
        while i < b.len() && b[i].is_ascii_alphabetic() {
            i += 1;
        }
        if i >= b.len() {
            return (span.start as usize, span.end as usize);
        }
        let q = b[i];
        let qlen = if i + 2 < b.len() && b[i + 1] == q && b[i + 2] == q {
            3
        } else {
            1
        };
        let start = span.start as usize + i + qlen;
        let end = (span.end as usize).saturating_sub(qlen);
        (start, end)
    }

    fn parse_fstring_parts(
        &mut self,
        body_start: usize,
        body_end: usize,
        raw: bool,
    ) -> Vec<FStrPart> {
        let text = self.file.text.as_bytes();
        let mut parts = Vec::new();
        let mut lit_start = body_start;
        let mut i = body_start;
        let mut literal = String::new();
        while i < body_end {
            let c = text[i];
            if c == b'{' {
                if i + 1 < body_end && text[i + 1] == b'{' {
                    literal.push('{');
                    i += 2;
                    lit_start = i;
                    continue;
                }
                if !literal.is_empty() {
                    parts.push(FStrPart {
                        text: Some(std::mem::take(&mut literal)),
                        value: None,
                        spec: None,
                        conversion: None,
                        debug: None,
                    });
                }
                let _ = lit_start;
                let field_start = i + 1;
                let mut j = field_start;
                let mut depth = 0usize;
                let mut expr_end = field_start;
                let mut spec_start = None;
                let mut conversion = None;
                while j < body_end {
                    let ch = text[j];
                    if ch == b'{' {
                        depth += 1;
                        j += 1;
                        continue;
                    }
                    if ch == b'}' {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                        j += 1;
                        continue;
                    }
                    if depth == 0 && ch == SQUOTE || depth == 0 && ch == DQUOTE {
                        j += 1;
                        while j < body_end {
                            if text[j] == BS {
                                j += 2;
                                continue;
                            }
                            if text[j] == ch {
                                j += 1;
                                break;
                            }
                            j += 1;
                        }
                        continue;
                    }
                    if depth == 0 && ch == b'!' {
                        expr_end = j;
                        if j + 1 < body_end {
                            conversion = Some(text[j + 1] as char);
                            j += 2;
                        }
                        continue;
                    }
                    if depth == 0 && ch == b':' && spec_start.is_none() {
                        if expr_end == field_start {
                            expr_end = j;
                        }
                        spec_start = Some(j + 1);
                        j += 1;
                        continue;
                    }
                    j += 1;
                }
                if expr_end == field_start {
                    expr_end = j;
                }
                // `f"{expr=}"` is the self-documenting form, and the `=` may
                // have whitespace around it. It is the trailing `=` that is
                // not part of `==`, `!=`, `<=` or `>=`, which stays inside the
                // expression.
                let trailing_eq = {
                    let raw = &text[field_start..expr_end];
                    let trimmed = raw
                        .iter()
                        .rposition(|c| !c.is_ascii_whitespace())
                        .map(|p| &raw[..=p]);
                    match trimmed {
                        Some(t) if t.last() == Some(&b'=') => {
                            let before = t.len().checked_sub(2).map(|i| t[i]);
                            match before {
                                Some(b'=') | Some(b'!') | Some(b'<') | Some(b'>') => None,
                                _ => Some(field_start + t.len() - 1),
                            }
                        }
                        _ => None,
                    }
                };
                // A format spec is an f-string body in its own right: it may
                // hold nested replacement fields such as `{w}` in
                // `f"{x:>{w}}"`, so it is parsed by the same routine instead of
                // being kept as flat text.
                let spec = spec_start.map(|s| {
                    let end = j.min(body_end);
                    self.parse_fstring_parts(s, end, raw)
                });
                // In `f"{expr=}"` the `=` ends the expression and everything
                // from the left brace to it is the printed prefix, so the
                // expression is re-parsed with a shorter span.
                // The printed prefix is the whole raw field text: the
                // expression source, the `=` and any whitespace after it, so
                // `f"{x = }"` renders `x = 42` and `f"{x =}"` renders `x =42`.
                let debug_prefix = trailing_eq
                    .map(|_| String::from_utf8_lossy(&text[field_start..expr_end]).to_string());
                let parse_end = trailing_eq.map(|eq_at| eq_at).unwrap_or(expr_end);
                let (expr, diags) = parse_expression_fragment(self.file, field_start, parse_end);
                for d in diags {
                    if self.diagnostics.len() < 100 {
                        self.diagnostics.push(d);
                    }
                }
                let debug = debug_prefix;
                let conversion = if debug.is_some() && conversion.is_none() {
                    Some('r')
                } else {
                    conversion
                };
                parts.push(FStrPart {
                    text: None,
                    value: expr.map(Box::new),
                    spec,
                    conversion,
                    debug,
                });
                i = if j < body_end { j + 1 } else { j };
                lit_start = i;
                continue;
            }
            if c == b'}' && i + 1 < body_end && text[i + 1] == b'}' {
                literal.push('}');
                i += 2;
                lit_start = i;
                continue;
            }
            let ch = self.file.text[i..].chars().next().unwrap_or(' ');
            literal.push(ch);
            i += ch.len_utf8();
            lit_start = i;
        }
        let _ = raw;
        if !literal.is_empty() {
            parts.push(FStrPart {
                text: Some(literal),
                value: None,
                spec: None,
                conversion: None,
                debug: None,
            });
        }
        parts
    }
}

/// Decode Python string escapes. Unknown escapes keep their backslash and the
/// character, matching CPython's behaviour for non-raw strings.
pub fn decode_escapes(body: &str, raw: bool) -> String {
    if raw {
        return body.to_string();
    }
    let b = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c != BS {
            let ch = body[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        i += 1;
        if i >= b.len() {
            out.push(BS as char);
            break;
        }
        let e = b[i];
        let mapped = match e {
            b'n' => Some(NL as char),
            b't' => Some(TAB as char),
            b'r' => Some(13 as char),
            b'a' => Some(7 as char),
            b'b' => Some(8 as char),
            b'f' => Some(12 as char),
            b'v' => Some(11 as char),
            b'0' => Some(0 as char),
            b'\\' => Some(92 as char),
            b'\'' => Some(SQUOTE as char),
            b'"' => Some(DQUOTE as char),
            b'x' => {
                if i + 2 < b.len() {
                    let hex = &body[i + 1..i + 3];
                    match u32::from_str_radix(hex, 16) {
                        Ok(v) => {
                            i += 2;
                            char::from_u32(v)
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                }
            }
            b'u' => {
                if i + 4 < b.len() {
                    let hex = &body[i + 1..i + 5];
                    match u32::from_str_radix(hex, 16) {
                        Ok(v) => {
                            i += 4;
                            char::from_u32(v)
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                }
            }
            b'U' => {
                if i + 8 < b.len() {
                    let hex = &body[i + 1..i + 9];
                    match u32::from_str_radix(hex, 16) {
                        Ok(v) => {
                            i += 8;
                            char::from_u32(v)
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                }
            }
            b'1'..=b'7' => {
                let mut val = 0u32;
                let mut k = 0;
                while k < 3 && i + k < b.len() && (b'0'..=b'7').contains(&b[i + k]) {
                    val = val * 8 + (b[i + k] - b'0') as u32;
                    k += 1;
                }
                i += k - 1;
                char::from_u32(val)
            }
            _ => None,
        };
        match mapped {
            Some(ch) => out.push(ch),
            None => {
                out.push(BS as char);
                let ch = body[i..].chars().next().unwrap_or(' ');
                out.push(ch);
                if ch.len_utf8() > 1 {
                    i += ch.len_utf8() - 1;
                }
            }
        }
        i += 1;
    }
    out
}

/// Decode Python byte-string escapes to raw bytes. `\xNN` and octal escapes
/// yield exactly one byte (unlike `str`, where they yield a code point that is
/// then UTF-8 encoded), while ordinary non-ASCII source characters keep their
/// UTF-8 bytes.
pub fn decode_bytes_escapes(body: &str, raw: bool) -> Vec<u8> {
    if raw {
        return body.as_bytes().to_vec();
    }
    let b = body.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c != BS {
            let ch = body[i..].chars().next().unwrap_or(' ');
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            i += ch.len_utf8();
            continue;
        }
        i += 1;
        if i >= b.len() {
            out.push(BS);
            break;
        }
        let e = b[i];
        let mapped: Option<u8> = match e {
            b'n' => Some(NL),
            b't' => Some(TAB),
            b'r' => Some(13),
            b'a' => Some(7),
            b'b' => Some(8),
            b'f' => Some(12),
            b'v' => Some(11),
            b'\\' => Some(92),
            b'\'' => Some(SQUOTE),
            b'"' => Some(DQUOTE),
            b'x' => {
                if i + 2 < b.len() {
                    match u8::from_str_radix(&body[i + 1..i + 3], 16) {
                        Ok(v) => {
                            i += 2;
                            Some(v)
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                }
            }
            b'0'..=b'7' => {
                let mut val = 0u32;
                let mut k = 0;
                while k < 3 && i + k < b.len() && (b'0'..=b'7').contains(&b[i + k]) {
                    val = val * 8 + (b[i + k] - b'0') as u32;
                    k += 1;
                }
                i += k - 1;
                Some((val & 0xff) as u8)
            }
            _ => None,
        };
        match mapped {
            Some(byte) => out.push(byte),
            None => {
                out.push(BS);
                let ch = body[i..].chars().next().unwrap_or(' ');
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                if ch.len_utf8() > 1 {
                    i += ch.len_utf8() - 1;
                }
            }
        }
        i += 1;
    }
    out
}

/// Collect the names a pattern binds, rejecting a name bound twice.
///
/// Alternative patterns are handled by `Pattern::Or`: every alternative must
/// bind exactly the same names, otherwise the branches would disagree about
/// which variables exist after the match.
fn pattern_bindings(pattern: &Pattern) -> Result<Vec<String>, (&'static str, String)> {
    let mut names: Vec<String> = Vec::new();
    collect_bindings(pattern, &mut names)?;
    Ok(names)
}

fn collect_bindings(
    pattern: &Pattern,
    names: &mut Vec<String>,
) -> Result<(), (&'static str, String)> {
    match pattern {
        Pattern::Wildcard | Pattern::Literal(_) | Pattern::Value(_) => Ok(()),
        Pattern::Capture(name) => push_binding(names, name),
        Pattern::As(inner, name) => {
            collect_bindings(inner, names)?;
            push_binding(names, name)
        }
        Pattern::Or(alternatives) => {
            let mut reference: Option<Vec<String>> = None;
            for alternative in alternatives {
                let mut local = Vec::new();
                collect_bindings(alternative, &mut local)?;
                match &reference {
                    None => reference = Some(local),
                    Some(expected) => {
                        if expected.len() != local.len()
                            || expected.iter().any(|name| !local.iter().any(|l| l == name))
                        {
                            return Err((
                                "NYX1213",
                                "alternative patterns bind different names".to_string(),
                            ));
                        }
                    }
                }
            }
            if let Some(found) = reference {
                for name in found {
                    push_binding(names, &name)?;
                }
            }
            Ok(())
        }
        Pattern::Sequence { items, star, .. } => {
            for item in items {
                collect_bindings(item, names)?;
            }
            if let Some(star) = star {
                collect_bindings(star, names)?;
            }
            Ok(())
        }
        Pattern::Mapping { items, rest } => {
            for (_, value) in items {
                collect_bindings(value, names)?;
            }
            if let Some(name) = rest {
                push_binding(names, name)?;
            }
            Ok(())
        }
        Pattern::Class {
            positional,
            keyword,
            ..
        } => {
            for item in positional {
                collect_bindings(item, names)?;
            }
            for (_, value) in keyword {
                collect_bindings(value, names)?;
            }
            Ok(())
        }
    }
}

fn push_binding(names: &mut Vec<String>, name: &str) -> Result<(), (&'static str, String)> {
    if names.iter().any(|n| n == name) {
        return Err((
            "NYX1212",
            format!("multiple assignments to name '{}' in pattern", name),
        ));
    }
    names.push(name.to_string());
    Ok(())
}

/// A pattern that can never fail makes every case below it dead code.
fn pattern_is_irrefutable(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Wildcard | Pattern::Capture(_) => true,
        Pattern::As(inner, _) => pattern_is_irrefutable(inner),
        Pattern::Or(alternatives) => alternatives.iter().any(pattern_is_irrefutable),
        _ => false,
    }
}
