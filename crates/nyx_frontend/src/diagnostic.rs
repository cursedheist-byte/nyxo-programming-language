//! Diagnostics (spec `01` §7).

use crate::source::{SourceFile, Span};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
        }
    }
}

/// Where a diagnostic points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabelKind {
    Primary,
    Secondary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub kind: LabelKind,
    pub span: Span,
    pub message: Option<String>,
}

/// One reported problem. Codes are stable once shipped (spec `01` §7.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: String,
    pub severity: Severity,
    pub message: String,
    pub labels: Vec<Label>,
    pub notes: Vec<String>,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn error(code: &str, message: impl Into<String>, span: Span) -> Diagnostic {
        Diagnostic {
            code: code.to_string(),
            severity: Severity::Error,
            message: message.into(),
            labels: vec![Label {
                kind: LabelKind::Primary,
                span,
                message: None,
            }],
            notes: Vec::new(),
            help: None,
        }
    }

    pub fn warning(code: &str, message: impl Into<String>, span: Span) -> Diagnostic {
        let mut d = Diagnostic::error(code, message, span);
        d.severity = Severity::Warning;
        d
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Diagnostic {
        self.notes.push(note.into());
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Diagnostic {
        self.help = Some(help.into());
        self
    }

    pub fn with_secondary(mut self, span: Span, message: impl Into<String>) -> Diagnostic {
        self.labels.push(Label {
            kind: LabelKind::Secondary,
            span,
            message: Some(message.into()),
        });
        self
    }

    pub fn primary_span(&self) -> Span {
        self.labels.first().map(|l| l.span).unwrap_or_default()
    }

    /// Human-readable rendering in the rustc style used by spec `01` §7.3.
    pub fn render(&self, file: &SourceFile) -> String {
        let span = self.primary_span();
        let pos = file.position(span.start);
        let line = file.line_text(pos.line);
        let n = pos.line.to_string();
        let pad = " ".repeat(n.len());
        let mut out = String::new();
        out.push_str(&format!(
            "{}[{}]: {}\n{}→ {}:{}:{}\n{}│\n{} | {}\n{}│ {}^\n",
            self.severity.as_str(),
            self.code,
            self.message,
            pad,
            file.path,
            pos.line,
            pos.column,
            pad,
            n,
            line,
            pad,
            " ".repeat((pos.column as usize).saturating_sub(1)),
        ));
        for note in &self.notes {
            out.push_str(&format!("{}{}= note: {}\n", pad, pad, note));
        }
        if let Some(help) = &self.help {
            out.push_str(&format!("{}{}= help: {}\n", pad, pad, help));
        }
        out
    }

    /// Machine-readable form for LSP and CI (spec `01` §6).
    pub fn to_json(&self) -> String {
        format!(
            "{{\"code\":{},\"severity\":{},\"message\":{},\"span\":[{},{}]}}",
            json_string(&self.code),
            json_string(self.severity.as_str()),
            json_string(&self.message),
            self.primary_span().start,
            self.primary_span().end
        )
    }
}

/// Minimal JSON string escaping for diagnostics.
pub fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}[{}]: {}",
            self.severity.as_str(),
            self.code,
            self.message
        )
    }
}
