//! RFC 4180 CSV reader/writer with schema inference and typed columns.
//!
//! Reading is two-pass: a first pass scans records, validates the shape and
//! infers one type per column (`Int`, `Float`, `Bool`, `Str`); a second pass
//! materialises typed columns.  Unquoted empty fields are null; quoted empty
//! fields are empty strings; quoted numeric/bool fields are parsed by value.
//! Quoted fields with `""` escapes are always strings.  Completely blank
//! lines are skipped.  A leading UTF-8 BOM is ignored.  Embedded commas,
//! quotes (`""`) and newlines inside quoted fields are supported.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::Path;

use crate::column::Column;
use crate::table::Table;
use crate::value::{DataType, Value};
use crate::{DataError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldKind {
    Empty,
    Int,
    Float,
    Bool,
    Str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColKind {
    Null,
    Int,
    Float,
    Bool,
    Str,
}

impl ColKind {
    fn data_type(self) -> DataType {
        match self {
            ColKind::Null | ColKind::Str => DataType::Str,
            ColKind::Int => DataType::Int,
            ColKind::Float => DataType::Float,
            ColKind::Bool => DataType::Bool,
        }
    }

    fn merge(self, f: FieldKind) -> ColKind {
        match (self, f) {
            (c, FieldKind::Empty) => c,
            (ColKind::Null, FieldKind::Int) => ColKind::Int,
            (ColKind::Null, FieldKind::Float) => ColKind::Float,
            (ColKind::Null, FieldKind::Bool) => ColKind::Bool,
            (ColKind::Null, FieldKind::Str) => ColKind::Str,
            (ColKind::Int, FieldKind::Int) => ColKind::Int,
            (ColKind::Int, FieldKind::Float)
            | (ColKind::Float, FieldKind::Int)
            | (ColKind::Float, FieldKind::Float) => ColKind::Float,
            (ColKind::Bool, FieldKind::Bool) => ColKind::Bool,
            _ => ColKind::Str,
        }
    }
}

struct RawField<'a> {
    /// Raw field content between quotes (still containing `""` escapes when
    /// `escaped` is true) or the raw unquoted text.
    content: &'a str,
    quoted: bool,
    escaped: bool,
}

fn raw_text<'a>(f: &RawField<'a>) -> Cow<'a, str> {
    if f.quoted && f.escaped {
        Cow::Owned(f.content.replace("\"\"", "\""))
    } else {
        Cow::Borrowed(f.content)
    }
}

struct Scanner<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Scanner<'a> {
    fn new(text: &'a str) -> Scanner<'a> {
        let pos = if text.as_bytes().starts_with(&[0xEF, 0xBB, 0xBF]) {
            3
        } else {
            0
        };
        Scanner {
            text,
            bytes: text.as_bytes(),
            pos,
            line: 1,
        }
    }

    fn csv_err<T>(&self, message: impl Into<String>) -> Result<T> {
        Err(DataError::Csv {
            line: self.line,
            message: message.into(),
        })
    }

    /// Parse the next non-blank record.  Returns `false` at end of input.
    fn next_record(&mut self, out: &mut Vec<RawField<'a>>) -> Result<bool> {
        out.clear();
        // Skip blank lines (LF, CRLF or bare CR).
        loop {
            if self.pos >= self.bytes.len() {
                return Ok(false);
            }
            let b = self.bytes[self.pos];
            if b == b'\n' {
                self.pos += 1;
                self.line += 1;
            } else if b == b'\r' {
                self.pos += 1;
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'\n' {
                    self.pos += 1;
                }
                self.line += 1;
            } else {
                break;
            }
        }
        let text = self.text;
        let bytes = self.bytes;
        loop {
            if self.pos < bytes.len() && bytes[self.pos] == b'"' {
                // Quoted field.
                self.pos += 1;
                let start = self.pos;
                let mut escaped = false;
                loop {
                    if self.pos >= bytes.len() {
                        return self.csv_err("unclosed quoted field");
                    }
                    match bytes[self.pos] {
                        b'"' => {
                            if self.pos + 1 < bytes.len() && bytes[self.pos + 1] == b'"' {
                                escaped = true;
                                self.pos += 2;
                            } else {
                                let end = self.pos;
                                self.pos += 1;
                                out.push(RawField {
                                    content: &text[start..end],
                                    quoted: true,
                                    escaped,
                                });
                                break;
                            }
                        }
                        b'\n' => {
                            self.line += 1;
                            self.pos += 1;
                        }
                        b'\r' => self.pos += 1,
                        _ => self.pos += 1,
                    }
                }
                if self.pos >= bytes.len() {
                    return Ok(true);
                }
                match bytes[self.pos] {
                    b',' => {
                        self.pos += 1;
                        continue;
                    }
                    b'\n' => {
                        self.pos += 1;
                        self.line += 1;
                        return Ok(true);
                    }
                    b'\r' => {
                        self.pos += 1;
                        if self.pos < bytes.len() && bytes[self.pos] == b'\n' {
                            self.pos += 1;
                        }
                        self.line += 1;
                        return Ok(true);
                    }
                    _ => return self.csv_err("unexpected character after closing quote"),
                }
            } else {
                // Unquoted field: runs to comma / newline / EOF.
                let start = self.pos;
                while self.pos < bytes.len() {
                    let b = bytes[self.pos];
                    if b == b',' || b == b'\n' || b == b'\r' {
                        break;
                    }
                    self.pos += 1;
                }
                out.push(RawField {
                    content: &text[start..self.pos],
                    quoted: false,
                    escaped: false,
                });
                if self.pos >= bytes.len() {
                    return Ok(true);
                }
                match bytes[self.pos] {
                    b',' => {
                        self.pos += 1;
                        continue;
                    }
                    b'\n' => {
                        self.pos += 1;
                        self.line += 1;
                        return Ok(true);
                    }
                    b'\r' => {
                        self.pos += 1;
                        if self.pos < bytes.len() && bytes[self.pos] == b'\n' {
                            self.pos += 1;
                        }
                        self.line += 1;
                        return Ok(true);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// Fast signed 64-bit decimal parser (optional leading `+`/`-`).
fn parse_i64_field(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let (neg, digits) = match b[0] {
        b'-' => (true, &b[1..]),
        b'+' => (false, &b[1..]),
        _ => (false, b),
    };
    if digits.is_empty() {
        return None;
    }
    let limit: u64 = if neg {
        (i64::MAX as u64) + 1
    } else {
        i64::MAX as u64
    };
    let mut acc: u64 = 0;
    for &c in digits {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((c - b'0') as u64)?;
        if acc > limit {
            return None;
        }
    }
    if neg {
        if acc == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else {
            Some(-(acc as i64))
        }
    } else {
        Some(acc as i64)
    }
}

fn is_special_float(s: &str) -> bool {
    matches!(
        s,
        "NaN" | "nan" | "NAN" | "inf" | "-inf" | "+inf" | "infinity" | "-infinity" | "+infinity"
    )
}

/// Syntactic float check: `[+-]? (digits [. digits?] | . digits) ([eE] [+-]? digits)?`
/// with at least one digit.  Range/overflow is checked when the value is
/// actually parsed.
fn looks_like_float(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let mut digits = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return false;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let mut exp_digits = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            exp_digits += 1;
        }
        if exp_digits == 0 {
            return false;
        }
    }
    i == b.len()
}

fn classify_field(s: &str) -> FieldKind {
    if parse_i64_field(s).is_some() {
        return FieldKind::Int;
    }
    if s == "true" || s == "false" {
        return FieldKind::Bool;
    }
    if is_special_float(s) || looks_like_float(s) {
        return FieldKind::Float;
    }
    FieldKind::Str
}

fn parse_f64_field(s: &str) -> Option<f64> {
    match s {
        "NaN" | "nan" | "NAN" => return Some(f64::NAN),
        "inf" | "+inf" | "infinity" | "+infinity" => return Some(f64::INFINITY),
        "-inf" | "-infinity" => return Some(f64::NEG_INFINITY),
        _ => {}
    }
    match s.parse::<f64>() {
        Ok(x) if x.is_finite() => Some(x),
        _ => None,
    }
}

fn push_typed(col: &mut Column, s: &str, line: usize) -> Result<()> {
    match col {
        Column::Int { values, valid } => {
            let v = parse_i64_field(s).ok_or_else(|| DataError::Csv {
                line,
                message: format!("invalid integer field {:?}", s),
            })?;
            values.push(v);
            valid.push(true);
            Ok(())
        }
        Column::Float { values, valid } => {
            let v = parse_f64_field(s).ok_or_else(|| DataError::Csv {
                line,
                message: format!("invalid float field {:?}", s),
            })?;
            values.push(v);
            valid.push(true);
            Ok(())
        }
        Column::Bool { values, valid } => {
            let b = match s {
                "true" => true,
                "false" => false,
                _ => {
                    return Err(DataError::Csv {
                        line,
                        message: format!("invalid boolean field {:?}", s),
                    })
                }
            };
            values.push(b);
            valid.push(true);
            Ok(())
        }
        Column::Str { .. } => col.push_str(s),
    }
}

fn infer_schema(text: &str) -> Result<(Vec<String>, Vec<ColKind>, usize)> {
    let mut scanner = Scanner::new(text);
    let mut fields: Vec<RawField<'_>> = Vec::new();
    let header_line = scanner.line;
    if !scanner.next_record(&mut fields)? {
        return Err(DataError::Csv {
            line: header_line,
            message: "empty CSV input (missing header row)".to_string(),
        });
    }
    let mut names: Vec<String> = Vec::with_capacity(fields.len());
    for f in &fields {
        let name = raw_text(f).into_owned();
        if name.is_empty() {
            return Err(DataError::Csv {
                line: header_line,
                message: "empty column name in header".to_string(),
            });
        }
        if names.iter().any(|n| *n == name) {
            return Err(DataError::Csv {
                line: header_line,
                message: format!("duplicate column name {:?} in header", name),
            });
        }
        names.push(name);
    }
    let ncols = names.len();
    let mut kinds = vec![ColKind::Null; ncols];
    let mut rows = 0usize;
    loop {
        let record_line = scanner.line;
        if !scanner.next_record(&mut fields)? {
            break;
        }
        if fields.len() != ncols {
            return Err(DataError::Csv {
                line: record_line,
                message: format!(
                    "expected {} fields (header has {} columns), found {}",
                    ncols,
                    ncols,
                    fields.len()
                ),
            });
        }
        for (c, f) in fields.iter().enumerate() {
            let kind = if !f.quoted && f.content.is_empty() {
                FieldKind::Empty
            } else if f.quoted && (f.escaped || f.content.is_empty()) {
                FieldKind::Str
            } else {
                classify_field(f.content)
            };
            kinds[c] = kinds[c].merge(kind);
        }
        rows += 1;
    }
    Ok((names, kinds, rows))
}

/// Parse RFC 4180 CSV text into a typed [`Table`].
pub fn read_csv(text: &str) -> Result<Table> {
    let (names, kinds, rows) = infer_schema(text)?;
    let mut cols: Vec<Column> = kinds
        .iter()
        .map(|k| Column::with_capacity(k.data_type(), rows))
        .collect();
    let mut scanner = Scanner::new(text);
    let mut fields: Vec<RawField<'_>> = Vec::new();
    scanner.next_record(&mut fields)?; // header
    let mut built = 0usize;
    loop {
        let record_line = scanner.line;
        if !scanner.next_record(&mut fields)? {
            break;
        }
        if fields.len() != cols.len() {
            return Err(DataError::Csv {
                line: record_line,
                message: format!(
                    "expected {} fields (header has {} columns), found {}",
                    cols.len(),
                    cols.len(),
                    fields.len()
                ),
            });
        }
        for (c, f) in fields.iter().enumerate() {
            if !f.quoted && f.content.is_empty() {
                cols[c].push_null();
            } else if f.quoted && f.escaped {
                let s = f.content.replace("\"\"", "\"");
                push_typed(&mut cols[c], &s, record_line)?;
            } else {
                push_typed(&mut cols[c], f.content, record_line)?;
            }
        }
        built += 1;
    }
    debug_assert_eq!(built, rows);
    Table::new(names, cols)
}

/// Read and parse a UTF-8 CSV file.
pub fn read_csv_file(path: impl AsRef<Path>) -> Result<Table> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|e| DataError::Io(format!("cannot read '{}': {}", path.display(), e)))?;
    read_csv(&text)
}

fn write_csv_str(out: &mut String, s: &str) {
    let needs_quote = s
        .bytes()
        .any(|b| b == b',' || b == b'"' || b == b'\n' || b == b'\r')
        || s.starts_with(' ')
        || s.ends_with(' ');
    if !needs_quote {
        out.push_str(s);
        return;
    }
    out.push('"');
    for ch in s.chars() {
        if ch == '"' {
            out.push('"');
        }
        out.push(ch);
    }
    out.push('"');
}

impl Table {
    /// Serialize the table as RFC 4180 CSV (header row, `\n` line endings,
    /// minimal quoting, nulls as empty fields, floats in round-trip
    /// shortest form).
    pub fn to_csv(&self) -> String {
        let mut out = String::new();
        for (i, name) in self.column_names().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_csv_str(&mut out, name);
        }
        out.push('\n');
        let rows = self.num_rows();
        for r in 0..rows {
            for c in 0..self.num_columns() {
                if c > 0 {
                    out.push(',');
                }
                let col = self.column_at(c);
                if !col.is_valid(r) {
                    continue;
                }
                match col {
                    Column::Int { values, .. } => {
                        let _ = write!(out, "{}", values[r]);
                    }
                    Column::Float { values, .. } => {
                        let _ = write!(out, "{:?}", values[r]);
                    }
                    Column::Bool { values, .. } => {
                        out.push_str(if values[r] { "true" } else { "false" });
                    }
                    Column::Str { .. } => write_csv_str(&mut out, col.str_at(r)),
                }
            }
            out.push('\n');
        }
        out
    }

    /// Write [`Table::to_csv`] to a file.
    pub fn write_csv_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_csv())
            .map_err(|e| DataError::Io(format!("cannot write '{}': {}", path.display(), e)))
    }
}

/// Convert a [`Value`] into its CSV cell representation (null -> empty).
pub fn value_to_csv_cell(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Int(i) => i.to_string(),
        Value::Float(x) => format!("{:?}", x),
        Value::Bool(b) => b.to_string(),
        Value::Str(s) => s.clone(),
    }
}
