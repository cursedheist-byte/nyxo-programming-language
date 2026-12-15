//! The NYXO lexer (spec 01, sections 2 to 4).
//!
//! Output is a token stream plus diagnostics. The lexer never panics: malformed
//! input produces a diagnostic and lexing continues (spec 01, section 7.1).

use crate::diagnostic::Diagnostic;
use crate::source::{SourceFile, Span};
use crate::token::{StrFlags, TokKind, Token};

pub const MAX_TOKENS: usize = 10_000_000;
pub const MAX_NESTING: usize = 200;
const MAX_DIAGS: usize = 100;

/// Newline byte.
pub const NL: u8 = 10;
/// Horizontal tab.
pub const TAB: u8 = 9;
/// Backslash.
pub const BS: u8 = 92;
/// Single quote.
pub const SQUOTE: u8 = 39;
/// Double quote.
pub const DQUOTE: u8 = 34;
/// Hash.
pub const HASH: u8 = 35;

pub struct LexOutput {
    pub tokens: Vec<Token>,
    pub diagnostics: Vec<Diagnostic>,
}

pub fn lex(file: &SourceFile) -> LexOutput {
    let mut lx = Lexer {
        src: &file.text,
        b: file.text.as_bytes(),
        pos: 0,
        tokens: Vec::new(),
        diags: Vec::new(),
        indents: vec![0],
        brackets: 0,
        at_line_start: true,
        line_has_token: false,
        stopped: false,
    };
    lx.run();
    LexOutput {
        tokens: lx.tokens,
        diagnostics: lx.diags,
    }
}

pub fn is_ident_start(c: char) -> bool {
    c == '_' || c.is_alphabetic() || (c as u32) >= 0x80
}

pub fn is_ident_continue(c: char) -> bool {
    c == '_' || c.is_alphanumeric() || (c as u32) >= 0x80
}

struct Lexer<'a> {
    src: &'a str,
    b: &'a [u8],
    pos: usize,
    tokens: Vec<Token>,
    diags: Vec<Diagnostic>,
    indents: Vec<usize>,
    brackets: usize,
    at_line_start: bool,
    line_has_token: bool,
    stopped: bool,
}

impl<'a> Lexer<'a> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }

    fn peek_at(&self, n: usize) -> Option<u8> {
        self.b.get(self.pos + n).copied()
    }

    fn peek_char(&self) -> Option<char> {
        self.src.get(self.pos..).and_then(|s| s.chars().next())
    }

    fn at_eof(&self) -> bool {
        self.pos >= self.b.len()
    }

    fn push(&mut self, kind: TokKind, start: usize, end: usize) {
        if self.tokens.len() >= MAX_TOKENS {
            if !self.stopped {
                self.stopped = true;
                let d = Diagnostic::error(
                    "NYX1091",
                    "too many tokens in one file",
                    Span::new(start, end),
                );
                self.diags.push(d);
            }
            return;
        }
        self.tokens.push(Token {
            kind,
            span: Span::new(start, end),
        });
    }

    fn error(&mut self, code: &str, msg: impl Into<String>, span: Span) -> Diagnostic {
        let d = Diagnostic::error(code, msg, span);
        if self.diags.len() < MAX_DIAGS {
            self.diags.push(d.clone());
        }
        d
    }

    fn run(&mut self) {
        loop {
            if self.stopped {
                break;
            }
            if self.at_line_start {
                if !self.line_start() {
                    break;
                }
                continue;
            }
            let c = match self.peek() {
                Some(c) => c,
                None => break,
            };
            if c == NL {
                self.pos += 1;
                let end = self.pos;
                if self.brackets > 0 {
                    self.push(TokKind::Nl, end - 1, end);
                } else if self.line_has_token {
                    self.push(TokKind::Newline, end - 1, end);
                    self.line_has_token = false;
                } else {
                    self.push(TokKind::Nl, end - 1, end);
                }
                self.at_line_start = true;
            } else if c == b' ' || c == TAB || c == 0x0c {
                self.pos += 1;
            } else if c == HASH {
                self.comment();
            } else if c == BS {
                if self.peek_at(1) == Some(NL) {
                    self.pos += 2;
                } else {
                    let start = self.pos;
                    self.pos += 1;
                    let span = Span::new(start, self.pos);
                    let d = self
                        .error(
                            "NYX1204",
                            "unexpected character after a line continuation",
                            span,
                        )
                        .with_help(
                            "a backslash continues a line only immediately before a newline",
                        );
                    let _ = d;
                }
            } else if c == SQUOTE || c == DQUOTE {
                let s = self.pos;
                self.string(None, Span::new(s, s));
            } else if c.is_ascii_digit() {
                self.number();
            } else {
                let ch = match self.peek_char() {
                    Some(ch) => ch,
                    None => break,
                };
                if is_ident_start(ch) {
                    if !self.try_prefixed_string() {
                        self.name();
                    }
                } else {
                    self.operator();
                }
            }
        }
        self.finish();
    }

    fn finish(&mut self) {
        if self.line_has_token {
            let p = self.pos;
            self.push(TokKind::Newline, p, p);
            self.line_has_token = false;
        }
        while self.indents.len() > 1 {
            self.indents.pop();
            let p = self.pos;
            self.push(TokKind::Dedent, p, p);
        }
        let p = self.pos;
        self.push(TokKind::EndMarker, p, p);
    }

    fn comment(&mut self) {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c == NL {
                break;
            }
            self.pos += 1;
        }
        self.push(TokKind::Comment, start, self.pos);
    }
    /// Handle indentation and blank/comment-only lines. Returns false at end of input.
    fn line_start(&mut self) -> bool {
        // Inside brackets a newline is implicit line joining, so leading
        // whitespace is insignificant and must not open or close an indented
        // block. Only the physical newline is emitted, as `Nl`.
        if self.brackets > 0 {
            self.at_line_start = false;
            let mut blank = true;
            while let Some(c) = self.peek() {
                if c == b' ' || c == TAB || c == 0x0c {
                    self.pos += 1;
                } else if c == HASH {
                    self.comment();
                } else if c == NL {
                    self.pos += 1;
                } else {
                    blank = false;
                    break;
                }
            }
            if blank && self.at_eof() {
                return false;
            }
            return true;
        }
        loop {
            self.at_line_start = false;
            let mut col = 0usize;
            let mut saw_space = false;
            let mut saw_tab = false;
            while let Some(c) = self.peek() {
                if c == b' ' {
                    col += 1;
                    saw_space = true;
                    self.pos += 1;
                } else if c == TAB {
                    col = (col / 8 + 1) * 8;
                    saw_tab = true;
                    self.pos += 1;
                } else if c == 0x0c {
                    col = 0;
                    self.pos += 1;
                } else {
                    break;
                }
            }
            match self.peek() {
                None => return false,
                Some(HASH) => {
                    self.comment();
                    if self.peek() == Some(NL) {
                        self.pos += 1;
                    }
                    let p = self.pos;
                    self.push(TokKind::Nl, p, p);
                    self.at_line_start = true;
                    if self.at_eof() {
                        return false;
                    }
                    continue;
                }
                Some(c) if c == NL => {
                    let s = self.pos;
                    self.pos += 1;
                    self.push(TokKind::Nl, s, self.pos);
                    self.at_line_start = true;
                    if self.at_eof() {
                        return false;
                    }
                    continue;
                }
                Some(_) => {
                    let cur = match self.indents.last() {
                        Some(v) => *v,
                        None => 0,
                    };
                    if col > cur {
                        if saw_space && saw_tab && self.indents.contains(&col) {
                            let span = Span::new(0, self.pos);
                            let _ = self
                                .error(
                                    "NYX1010",
                                    "inconsistent use of tabs and spaces in indentation",
                                    span,
                                )
                                .with_help("use spaces only, or tabs only, for the whole block");
                        }
                        self.indents.push(col);
                        let s = self.pos;
                        self.push(TokKind::Indent, s, s);
                    } else if col < cur {
                        while self.indents.len() > 1 && *self.indents.last().unwrap() > col {
                            self.indents.pop();
                            let s = self.pos;
                            self.push(TokKind::Dedent, s, s);
                        }
                        let top = *self.indents.last().unwrap();
                        if top != col {
                            let span = Span::new(0, self.pos);
                            let _ = self.error(
                                "NYX1010",
                                "unindent does not match any outer indentation level",
                                span,
                            );
                            self.indents.push(col);
                        }
                    }
                    return true;
                }
            }
        }
    }

    fn name(&mut self) {
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if is_ident_continue(ch) {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        self.push(TokKind::Name, start, self.pos);
        self.line_has_token = true;
    }

    fn number(&mut self) {
        let start = self.pos;
        let mut is_float = false;
        if self.peek() == Some(b'0') {
            if let Some(c) = self.peek_at(1) {
                let low = c.to_ascii_lowercase();
                if low == b'x' || low == b'o' || low == b'b' {
                    self.pos += 2;
                    while let Some(c) = self.peek() {
                        if c.is_ascii_alphanumeric() || c == b'_' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if self.peek() == Some(b'j') {
                        self.pos += 1;
                    }
                    self.finish_number(start);
                    return;
                }
            }
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') && self.peek_at(1).map(|c| c.is_ascii_digit()).unwrap_or(false)
        {
            is_float = true;
            self.pos += 1;
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() || c == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let mut _exp = false;
        if let Some(c) = self.peek() {
            if c == b'e' || c == b'E' {
                let mut n = 1;
                if matches!(self.peek_at(1), Some(b'+') | Some(b'-')) {
                    n = 2;
                }
                if self.peek_at(n).map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    is_float = true;
                    _exp = true;
                    self.pos += n;
                    while let Some(c) = self.peek() {
                        if c.is_ascii_digit() || c == b'_' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        let _ = is_float;
        if self.peek() == Some(b'j') || self.peek() == Some(b'J') {
            self.pos += 1;
        }
        self.finish_number(start);
    }

    fn finish_number(&mut self, start: usize) {
        self.push(TokKind::Number, start, self.pos);
        self.line_has_token = true;
    }
    fn bump(&mut self) {
        match self.peek_char() {
            Some(ch) => self.pos += ch.len_utf8(),
            None => self.pos += 1,
        }
    }

    fn try_prefixed_string(&mut self) -> bool {
        let start = self.pos;
        let mut prefix = String::new();
        let mut i = 0;
        while i < 2 {
            match self.b.get(self.pos + i) {
                Some(&c) if c.is_ascii_alphabetic() => {
                    prefix.push(c as char);
                    i += 1;
                }
                _ => break,
            }
        }
        if prefix.is_empty() {
            return false;
        }
        match self.b.get(self.pos + prefix.len()) {
            Some(&q) if q == SQUOTE || q == DQUOTE => {}
            _ => return false,
        }
        let flags = match parse_str_prefix(&prefix) {
            Some(f) => f,
            None => return false,
        };
        self.pos += prefix.len();
        let s = Span::new(start, self.pos);
        self.string(Some(flags), s);
        true
    }

    fn string(&mut self, prefix: Option<StrFlags>, start: Span) {
        let mut flags = prefix.unwrap_or_else(StrFlags::plain);
        let quote = match self.peek() {
            Some(c) => c,
            None => return,
        };
        let triple = self.peek_at(1) == Some(quote) && self.peek_at(2) == Some(quote);
        flags.triple = triple;
        self.pos += if triple { 3 } else { 1 };
        let mut braces: usize = 0;
        loop {
            let c = match self.peek() {
                Some(c) => c,
                None => break,
            };
            if c == NL {
                if triple {
                    self.pos += 1;
                    continue;
                }
                break;
            }
            if c == BS {
                if self.peek_at(1) == Some(NL) {
                    self.pos += 2;
                    continue;
                }
                if !flags.raw {
                    self.pos += 1;
                    self.bump();
                    continue;
                }
                self.pos += 2;
                continue;
            }
            if flags.fstring {
                if braces == 0 {
                    if c == b'{' {
                        if self.peek_at(1) == Some(b'{') {
                            self.pos += 2;
                            continue;
                        }
                        braces = 1;
                        self.pos += 1;
                        continue;
                    }
                } else if c == b'{' {
                    braces += 1;
                    self.pos += 1;
                    continue;
                } else if c == b'}' {
                    braces -= 1;
                    self.pos += 1;
                    continue;
                } else if (c == SQUOTE || c == DQUOTE) && braces > 0 {
                    self.skip_nested_string();
                    continue;
                }
                let _ = braces;
            }
            if c == quote {
                if triple {
                    if self.peek_at(1) == Some(quote) && self.peek_at(2) == Some(quote) {
                        self.pos += 3;
                        self.emit_string_checked(flags, start.start as usize);
                        return;
                    }
                    self.pos += 1;
                    continue;
                }
                self.pos += 1;
                self.emit_string_checked(flags, start.start as usize);
                return;
            }
            self.bump();
        }
        let span = Span::new(start.start as usize, self.pos);
        let d = self
            .error("NYX1203", "unterminated string literal", span)
            .with_help("add the closing quote before the end of the line");
        let _ = d;
        self.emit_string(flags, start.start as usize);
    }

    fn emit_string(&mut self, flags: StrFlags, start: usize) {
        self.push(TokKind::Str { flags }, start, self.pos);
        self.line_has_token = true;
    }

    /// Emits a string token, first rejecting a non-ASCII character in a
    /// `bytes` literal. CPython refuses `b"é"` at parse time because a bytes
    /// literal is a sequence of byte values, not text.
    fn emit_string_checked(&mut self, flags: StrFlags, start: usize) {
        if flags.bytes {
            let end = self.pos;
            if let Some(offset) = self.src[start..end]
                .char_indices()
                .find(|(_, c)| !c.is_ascii())
                .map(|(i, _)| i)
            {
                let span = Span::new(start + offset, end);
                let _ = self.error(
                    "NYX1215",
                    "bytes can only contain ASCII literal characters",
                    span,
                );
            }
        }
        self.emit_string(flags, start);
    }

    fn skip_nested_string(&mut self) {
        let quote = match self.peek() {
            Some(c) => c,
            None => return,
        };
        let triple = self.peek_at(1) == Some(quote) && self.peek_at(2) == Some(quote);
        self.pos += if triple { 3 } else { 1 };
        let mut guard = 0usize;
        loop {
            guard += 1;
            if guard > 1_000_000 {
                return;
            }
            let c = match self.peek() {
                Some(c) => c,
                None => return,
            };
            if c == NL && !triple {
                return;
            }
            if c == BS {
                self.pos += 2;
                continue;
            }
            if c == quote {
                if triple {
                    if self.peek_at(1) == Some(quote) && self.peek_at(2) == Some(quote) {
                        self.pos += 3;
                        return;
                    }
                    self.pos += 1;
                    continue;
                }
                self.pos += 1;
                return;
            }
            self.bump();
        }
    }

    fn operator(&mut self) {
        const OPS3: [&str; 5] = ["...", "**=", "//=", ">>=", "<<="];
        const OPS2: [&str; 19] = [
            "**", "//", ">>", "<<", "<=", ">=", "==", "!=", "->", ":=", "+=", "-=", "*=", "/=",
            "%=", "&=", "|=", "^=", "@=",
        ];
        const OPS1: [&str; 25] = [
            "+", "-", "*", "/", "%", "@", "&", "|", "^", "~", "<", ">", "(", ")", "[", "]", "{",
            "}", ",", ":", ".", ";", "=", "!", "?",
        ];
        let start = self.pos;
        let rest = &self.src[self.pos..];
        let mut matched: Option<&str> = None;
        for op in OPS3.iter() {
            if rest.starts_with(op) {
                matched = Some(op);
                break;
            }
        }
        if matched.is_none() {
            for op in OPS2.iter() {
                if rest.starts_with(op) {
                    matched = Some(op);
                    break;
                }
            }
        }
        if matched.is_none() {
            for op in OPS1.iter() {
                if rest.starts_with(op) {
                    matched = Some(op);
                    break;
                }
            }
        }
        let op = match matched {
            Some(op) => op,
            None => {
                self.bump();
                let span = Span::new(start, self.pos);
                let code = "NYX1204";
                let _ = self.error(code, "invalid character in source", span);
                return;
            }
        };
        if op == "!" || op == "?" {
            self.pos += 1;
            let span = Span::new(start, self.pos);
            let _ = self.error("NYX1204", format!("unexpected character {}", op), span);
            return;
        }
        match op {
            "(" | "[" | "{" => {
                self.brackets += 1;
                if self.brackets > MAX_NESTING {
                    let span = Span::new(start, start + 1);
                    let _ = self
                        .error("NYX1090", "nesting too deep", span)
                        .with_help("the parser limit is 200 nested brackets");
                }
            }
            ")" | "]" | "}" => {
                self.brackets = self.brackets.saturating_sub(1);
            }
            _ => {}
        }
        self.pos += op.len();
        self.push(TokKind::Op, start, self.pos);
        self.line_has_token = true;
    }
}

/// Parse a string prefix letter sequence, case-insensitively.
pub fn parse_str_prefix(prefix: &str) -> Option<StrFlags> {
    let low = prefix.to_ascii_lowercase();
    let mut f = StrFlags::plain();
    match low.as_str() {
        "r" => f.raw = true,
        "b" => f.bytes = true,
        "u" => {}
        "f" => f.fstring = true,
        "rb" | "br" => {
            f.raw = true;
            f.bytes = true;
        }
        "fr" | "rf" => {
            f.raw = true;
            f.fstring = true;
        }
        _ => return None,
    }
    Some(f)
}
