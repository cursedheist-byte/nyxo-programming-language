//! Token kinds for the NYXO lexer (spec `01` §3).

use crate::source::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrFlags {
    pub raw: bool,
    pub bytes: bool,
    pub fstring: bool,
    pub triple: bool,
}

impl StrFlags {
    pub fn plain() -> StrFlags {
        StrFlags {
            raw: false,
            bytes: false,
            fstring: false,
            triple: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokKind {
    Name,
    Number,
    Str {
        flags: StrFlags,
    },
    Op,
    /// End of a logical line.
    Newline,
    /// A blank line or a comment-only line; not a logical line end.
    Nl,
    Indent,
    Dedent,
    Comment,
    EndMarker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub kind: TokKind,
    pub span: Span,
}

impl Token {
    pub fn text<'a>(&self, src: &'a str) -> &'a str {
        src.get(self.span.start as usize..self.span.end as usize)
            .unwrap_or("")
    }

    pub fn is_op(&self, src: &str, op: &str) -> bool {
        self.kind == TokKind::Op && self.text(src) == op
    }

    pub fn is_name(&self, src: &str, name: &str) -> bool {
        self.kind == TokKind::Name && self.text(src) == name
    }
}

/// The statement keywords of CPython 3.13.
pub const KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

/// Soft keywords, which are names outside their statement context.
pub const SOFT_KEYWORDS: &[&str] = &["match", "case", "type", "_"];

pub fn is_keyword(s: &str) -> bool {
    KEYWORDS.contains(&s)
}
