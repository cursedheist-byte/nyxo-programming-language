//! Newline-delimited JSON (JSONL) tabular reader/writer.
//!
//! Each non-empty line must be a JSON object.  Only flat scalar values
//! (`null`, booleans, integers, floats, strings) are supported; nested arrays
//! or objects are rejected explicitly.  Missing keys and JSON null both
//! become null cells, and the column set is the union of keys across records
//! in first-seen order.

use std::path::Path;

use nyx_json::Json;

use crate::table::Table;
use crate::value::Value;
use crate::{DataError, Result};

fn json_scalar(v: &Json, line: usize, column: &str) -> Result<Value> {
    match v {
        Json::Null => Ok(Value::Null),
        Json::Bool(b) => Ok(Value::Bool(*b)),
        Json::Int(i) => Ok(Value::Int(*i)),
        Json::Float(x) => Ok(Value::Float(*x)),
        Json::Str(s) => Ok(Value::Str(s.clone())),
        Json::Array(_) | Json::Object(_) => Err(DataError::Json(format!(
            "line {}: column '{}' has a nested array/object value; only flat scalars are supported in tabular JSONL",
            line, column
        ))),
    }
}

/// Parse newline-delimited JSON objects into a typed [`Table`].
pub fn read_jsonl(text: &str) -> Result<Table> {
    let mut names: Vec<String> = Vec::new();
    let mut row_maps: Vec<Vec<(String, Value)>> = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let json = Json::parse(line)
            .map_err(|e| DataError::Json(format!("line {}: {}", line_no, e)))?;
        let entries = match json {
            Json::Object(entries) => entries,
            _ => {
                return Err(DataError::Json(format!(
                    "line {}: expected a JSON object",
                    line_no
                )))
            }
        };
        let mut row: Vec<(String, Value)> = Vec::with_capacity(entries.len());
        for (k, v) in &entries {
            if !names.iter().any(|n| n == k) {
                names.push(k.clone());
            }
            row.push((k.clone(), json_scalar(v, line_no, k)?));
        }
        row_maps.push(row);
    }
    let mut rows: Vec<Vec<Value>> = Vec::with_capacity(row_maps.len());
    for map in &row_maps {
        let mut r = Vec::with_capacity(names.len());
        for name in &names {
            match map.iter().find(|(k, _)| k == name) {
                Some((_, v)) => r.push(v.clone()),
                None => r.push(Value::Null),
            }
        }
        rows.push(r);
    }
    if names.is_empty() {
        return Table::new(Vec::new(), Vec::new());
    }
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    Table::from_rows(&name_refs, &rows)
}

/// Read and parse a UTF-8 JSONL file.
pub fn read_jsonl_file(path: impl AsRef<Path>) -> Result<Table> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|e| DataError::Io(format!("cannot read '{}': {}", path.display(), e)))?;
    read_jsonl(&text)
}

impl Table {
    /// One row as a JSON object (columns in order; non-finite floats and
    /// nulls serialize as `null`).
    pub fn row_to_json(&self, row: usize) -> Result<Json> {
        if row >= self.num_rows() {
            return Err(DataError::Index(format!(
                "row index {} out of bounds for {} rows",
                row,
                self.num_rows()
            )));
        }
        let mut entries: Vec<(String, Json)> = Vec::with_capacity(self.num_columns());
        for (i, name) in self.column_names().iter().enumerate() {
            let v = match self.column_at(i).get(row) {
                Value::Null => Json::Null,
                Value::Int(x) => Json::Int(x),
                Value::Float(x) => Json::float(x),
                Value::Bool(b) => Json::Bool(b),
                Value::Str(s) => Json::Str(s),
            };
            entries.push((name.clone(), v));
        }
        Ok(Json::Object(entries))
    }

    /// All rows as a JSON array of objects.
    pub fn to_json(&self) -> Result<Json> {
        let mut rows = Vec::with_capacity(self.num_rows());
        for r in 0..self.num_rows() {
            rows.push(self.row_to_json(r)?);
        }
        Ok(Json::Array(rows))
    }

    /// Serialize one JSON object per row, each terminated by `\n`.
    pub fn to_jsonl(&self) -> Result<String> {
        let mut out = String::new();
        for r in 0..self.num_rows() {
            let obj = self.row_to_json(r)?;
            out.push_str(&obj.stringify());
            out.push('\n');
        }
        Ok(out)
    }

    /// Write [`Table::to_jsonl`] to a file.
    pub fn write_jsonl_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let text = self.to_jsonl()?;
        std::fs::write(path, text)
            .map_err(|e| DataError::Io(format!("cannot write '{}': {}", path.display(), e)))
    }
}
