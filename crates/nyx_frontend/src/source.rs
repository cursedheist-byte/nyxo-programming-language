//! Source files, byte spans and the line table (spec `01` §6).

use std::fmt;

/// Half-open byte range in the file, `start` inclusive and `end` exclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Span {
        Span {
            start: start as u32,
            end: end as u32,
        }
    }

    pub fn len(&self) -> usize {
        (self.end - self.start) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    pub fn contains(&self, other: Span) -> bool {
        other.start >= self.start && other.end <= self.end
    }

    /// Smallest span covering both inputs.
    pub fn to(self, other: Span) -> Span {
        Span {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.start, self.end)
    }
}

/// The source dialect (spec `08` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// Strict CPython 3.13 semantics (`.py`).
    Python,
    /// The superset dialect (`.nyx`).
    Nyxo,
}

impl Dialect {
    pub fn from_path(path: &str) -> Option<Dialect> {
        if path.ends_with(".py") {
            Some(Dialect::Python)
        } else if path.ends_with(".nyx") {
            Some(Dialect::Nyxo)
        } else {
            None
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Dialect::Python => "python",
            Dialect::Nyxo => "nyxo",
        }
    }
}

/// A decoded source file with the line table used to turn byte offsets into positions.
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub path: String,
    pub text: String,
    pub dialect: Dialect,
    line_starts: Vec<u32>,
}

/// Rewrite every line terminator as a single newline.
///
/// A carriage return that is part of a terminator has no meaning to the
/// language, so it is dropped; the common already-normalised case is returned
/// without copying.
fn normalize_newlines(text: String) -> String {
    if !text.as_bytes().contains(&b'\r') {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    /// 1-based line.
    pub line: u32,
    /// 1-based column in characters (not bytes), as a terminal shows it.
    pub column: u32,
}

impl SourceFile {
    pub fn new(path: impl Into<String>, text: String, dialect: Dialect) -> SourceFile {
        // Terminators are normalised to a bare newline before anything else
        // looks at the text. CPython accepts a CRLF pair and a lone carriage
        // return as line endings, and a file written on Windows has the former;
        // leaving the carriage returns in place would hand the lexer a
        // character it has no rule for, so every line of such a file would be
        // rejected.
        let text = normalize_newlines(text);
        let mut line_starts = vec![0u32];
        for (i, b) in text.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push((i + 1) as u32);
            }
        }
        SourceFile {
            path: path.into(),
            text,
            dialect,
            line_starts,
        }
    }

    /// Decode bytes as UTF-8, stripping a leading byte-order mark.
    pub fn decode(_path: &str, bytes: &[u8]) -> Result<String, String> {
        let body = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            &bytes[3..]
        } else {
            bytes
        };
        String::from_utf8(body.to_vec()).map_err(|e| {
            let at = e.utf8_error().valid_up_to();
            format!("invalid UTF-8 at byte {}", at)
        })
    }

    pub fn slice(&self, span: Span) -> &str {
        let s = span.start as usize;
        let e = (span.end as usize).min(self.text.len());
        if s > e {
            return "";
        }
        match self.text.get(s..e) {
            Some(t) => t,
            None => "",
        }
    }

    /// Line index (0-based) containing a byte offset.
    fn line_index(&self, offset: u32) -> usize {
        match self.line_starts.binary_search(&offset) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        }
    }

    pub fn position(&self, offset: u32) -> Position {
        let idx = self.line_index(offset);
        let start = self.line_starts[idx] as usize;
        let mut col = 1u32;
        for ch in self.text[start..((offset as usize).min(self.text.len()))].chars() {
            col += 1;
            let _ = ch;
        }
        Position {
            line: idx as u32 + 1,
            column: col,
        }
    }

    /// The 1-based line's text, without its trailing newline.
    pub fn line_text(&self, line: u32) -> &str {
        let idx = (line as usize).saturating_sub(1);
        if idx >= self.line_starts.len() {
            return "";
        }
        let start = self.line_starts[idx] as usize;
        let end = self
            .line_starts
            .get(idx + 1)
            .map(|e| *e as usize)
            .unwrap_or(self.text.len());
        let raw = self.text.get(start..end).unwrap_or("");
        raw.trim_end_matches(['\n', '\r'])
    }

    pub fn line_count(&self) -> u32 {
        self.line_starts.len() as u32
    }
}
