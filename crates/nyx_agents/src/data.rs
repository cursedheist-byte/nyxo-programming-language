//! Dataset loading for RAG pipelines: JSON/JSONL/CSV files, in-memory
//! parsing, streaming JSONL batches and document batching.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use nyx_json::Json;

use crate::{AgentError, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Document {
    pub id: String,
    pub text: String,
    /// Always a JSON object (possibly empty).
    pub metadata: Json,
}

impl Document {
    pub fn new(id: impl Into<String>, text: impl Into<String>) -> Document {
        Document {
            id: id.into(),
            text: text.into(),
            metadata: Json::obj(),
        }
    }

    pub fn with_metadata(mut self, metadata: Json) -> Document {
        self.metadata = match metadata {
            Json::Object(_) => metadata,
            Json::Null => Json::obj(),
            other => {
                let mut o = Json::obj();
                o.set("value", other);
                o
            }
        };
        self
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("id", Json::str(self.id.clone()));
        o.set("text", Json::str(self.text.clone()));
        o.set("metadata", self.metadata.clone());
        o
    }

    pub fn from_json(j: &Json) -> Result<Document> {
        let obj = j
            .as_object()
            .ok_or_else(|| AgentError::Invalid("document must be a JSON object".to_string()))?;
        let text = obj
            .iter()
            .find(|(k, _)| k == "text")
            .and_then(|(_, v)| v.as_str())
            .ok_or_else(|| {
                AgentError::Invalid("document is missing string field 'text'".to_string())
            })?
            .to_string();
        let id = obj
            .iter()
            .find(|(k, _)| k == "id")
            .and_then(|(_, v)| v.as_str())
            .map(|s| s.to_string());
        let metadata = match obj.iter().find(|(k, _)| k == "metadata") {
            Some((_, Json::Object(_))) => j.get("metadata").unwrap().clone(),
            None | Some((_, Json::Null)) => Json::obj(),
            Some(_) => {
                return Err(AgentError::Invalid(
                    "document 'metadata' must be a JSON object".to_string(),
                ))
            }
        };
        Ok(Document {
            id: id.unwrap_or_default(),
            text,
            metadata,
        })
    }

    /// Parse a document and assign a generated id when none was supplied.
    pub fn from_json_with_default_id(j: &Json, default_id: impl Into<String>) -> Result<Document> {
        let mut d = Document::from_json(j)?;
        if d.id.is_empty() {
            d.id = default_id.into();
        }
        Ok(d)
    }
}

/// Parse a JSON array of document objects (or a single document object).
pub fn documents_from_json(json: &Json) -> Result<Vec<Document>> {
    match json {
        Json::Array(items) => items
            .iter()
            .enumerate()
            .map(|(i, v)| Document::from_json_with_default_id(v, format!("doc-{}", i)))
            .collect(),
        Json::Object(_) => Ok(vec![Document::from_json_with_default_id(json, "doc-0")?]),
        _ => Err(AgentError::Invalid(
            "documents JSON must be an array of objects or a single object".to_string(),
        )),
    }
}

pub fn load_json_file(path: impl AsRef<Path>) -> Result<Vec<Document>> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| AgentError::Io(format!("cannot read '{}': {}", path.as_ref().display(), e)))?;
    let json = Json::parse(&text)?;
    documents_from_json(&json)
}

/// Parse newline-delimited JSON documents.  Blank lines are skipped.
pub fn parse_jsonl(text: &str) -> Result<Vec<Document>> {
    let mut out = Vec::new();
    let mut doc_index = 0usize;
    for (ln, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let json =
            Json::parse(t).map_err(|e| AgentError::Json(format!("line {}: {}", ln + 1, e)))?;
        let doc = Document::from_json_with_default_id(&json, format!("doc-{}", doc_index))
            .map_err(|e| AgentError::Invalid(format!("line {}: {}", ln + 1, e)))?;
        out.push(doc);
        doc_index += 1;
    }
    Ok(out)
}

pub fn load_jsonl_file(path: impl AsRef<Path>) -> Result<Vec<Document>> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| AgentError::Io(format!("cannot read '{}': {}", path.as_ref().display(), e)))?;
    parse_jsonl(&text)
}

/// Streaming JSONL reader that yields documents in fixed-size batches.
pub struct DocumentStream {
    reader: BufReader<File>,
    line_no: usize,
    doc_index: usize,
    done: bool,
}

impl DocumentStream {
    pub fn open(path: impl AsRef<Path>) -> Result<DocumentStream> {
        let file = File::open(path.as_ref()).map_err(|e| {
            AgentError::Io(format!("cannot open '{}': {}", path.as_ref().display(), e))
        })?;
        Ok(DocumentStream {
            reader: BufReader::new(file),
            line_no: 0,
            doc_index: 0,
            done: false,
        })
    }

    pub fn lines_read(&self) -> usize {
        self.line_no
    }

    /// Read up to `batch_size` documents.  Returns `Ok(None)` at end of file.
    pub fn next_batch(&mut self, batch_size: usize) -> Result<Option<Vec<Document>>> {
        if batch_size == 0 {
            return Err(AgentError::Invalid(
                "batch_size must be positive".to_string(),
            ));
        }
        if self.done {
            return Ok(None);
        }
        let mut batch = Vec::with_capacity(batch_size);
        let mut line = String::new();
        while batch.len() < batch_size {
            line.clear();
            let n = self.reader.read_line(&mut line).map_err(|e| {
                AgentError::Io(format!("read error after line {}: {}", self.line_no, e))
            })?;
            if n == 0 {
                self.done = true;
                break;
            }
            self.line_no += 1;
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let json = Json::parse(t)
                .map_err(|e| AgentError::Json(format!("line {}: {}", self.line_no, e)))?;
            let doc = Document::from_json_with_default_id(&json, format!("doc-{}", self.doc_index))
                .map_err(|e| AgentError::Invalid(format!("line {}: {}", self.line_no, e)))?;
            batch.push(doc);
            self.doc_index += 1;
        }
        if batch.is_empty() {
            Ok(None)
        } else {
            Ok(Some(batch))
        }
    }
}

/// Split documents into consecutive batches of at most `batch_size`.
pub fn batch_documents(docs: &[Document], batch_size: usize) -> Result<Vec<Vec<Document>>> {
    if batch_size == 0 {
        return Err(AgentError::Invalid(
            "batch_size must be positive".to_string(),
        ));
    }
    Ok(docs.chunks(batch_size).map(|c| c.to_vec()).collect())
}

// ---------------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------------

/// RFC 4180-style CSV parser (quoted fields, escaped quotes, embedded commas
/// and newlines, CRLF or LF record separators).
pub fn parse_csv_records(text: &str) -> Result<Vec<Vec<String>>> {
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut record: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut chars = text.chars().peekable();
    let mut field_was_quoted = false;
    let mut in_quotes = false;
    let mut line = 1usize;
    let mut any_field = false;

    let push_record = |records: &mut Vec<Vec<String>>,
                       record: &mut Vec<String>,
                       field: &mut String,
                       any_field: &mut bool| {
        record.push(std::mem::take(field));
        // Skip completely blank lines.
        if !(record.len() == 1 && record[0].is_empty()) {
            records.push(std::mem::take(record));
        } else {
            record.clear();
        }
        *any_field = false;
    };

    while let Some(c) = chars.next() {
        if in_quotes {
            match c {
                '"' => {
                    if chars.peek() == Some(&'"') {
                        chars.next();
                        field.push('"');
                    } else {
                        in_quotes = false;
                    }
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    line += 1;
                    field.push('\n');
                }
                '\n' => {
                    line += 1;
                    field.push('\n');
                }
                other => field.push(other),
            }
            continue;
        }
        match c {
            '"' if field.is_empty() && !field_was_quoted => {
                in_quotes = true;
                field_was_quoted = true;
                any_field = true;
            }
            '"' => {
                return Err(AgentError::Invalid(format!(
                    "CSV line {}: unexpected quote inside unquoted field",
                    line
                )));
            }
            ',' => {
                record.push(std::mem::take(&mut field));
                field_was_quoted = false;
                any_field = true;
            }
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                line += 1;
                push_record(&mut records, &mut record, &mut field, &mut any_field);
                field_was_quoted = false;
            }
            '\n' => {
                line += 1;
                push_record(&mut records, &mut record, &mut field, &mut any_field);
                field_was_quoted = false;
            }
            other => {
                if field_was_quoted {
                    return Err(AgentError::Invalid(format!(
                        "CSV line {}: unexpected character after closing quote",
                        line
                    )));
                }
                field.push(other);
                any_field = true;
            }
        }
    }
    if in_quotes {
        return Err(AgentError::Invalid(format!(
            "CSV line {}: unterminated quoted field",
            line
        )));
    }
    if !field.is_empty() || !record.is_empty() || any_field || field_was_quoted {
        push_record(&mut records, &mut record, &mut field, &mut any_field);
    }
    Ok(records)
}

/// Parse CSV text into documents using the `text` column and optional `id`
/// column.  Every other column becomes a string metadata field.
pub fn parse_csv(text: &str) -> Result<Vec<Document>> {
    parse_csv_with(text, "text", Some("id"))
}

/// Parse CSV text into documents with an explicit text column and optional id
/// column (an id column that is absent falls back to generated ids).
pub fn parse_csv_with(
    text: &str,
    text_column: &str,
    id_column: Option<&str>,
) -> Result<Vec<Document>> {
    let records = parse_csv_records(text)?;
    let header = records.first().ok_or_else(|| {
        AgentError::Invalid("CSV input is empty (missing header row)".to_string())
    })?;
    let mut seen = Vec::new();
    for (i, h) in header.iter().enumerate() {
        if h.trim().is_empty() {
            return Err(AgentError::Invalid(format!(
                "CSV header column {} is empty",
                i + 1
            )));
        }
        if seen.iter().any(|s: &String| s == h) {
            return Err(AgentError::Invalid(format!(
                "CSV header contains duplicate column '{}'",
                h
            )));
        }
        seen.push(h.clone());
    }
    let text_idx = header
        .iter()
        .position(|h| h == text_column)
        .ok_or_else(|| {
            AgentError::Invalid(format!(
                "CSV header has no text column '{}' (columns: {})",
                text_column,
                header.join(", ")
            ))
        })?;
    let id_idx = match id_column {
        Some(col) => header.iter().position(|h| h == col),
        None => None,
    };
    let mut docs = Vec::new();
    for (ri, rec) in records.iter().enumerate().skip(1) {
        if rec.len() != header.len() {
            return Err(AgentError::Invalid(format!(
                "CSV record {} has {} fields but header has {}",
                ri,
                rec.len(),
                header.len()
            )));
        }
        let text = rec[text_idx].clone();
        let id = match id_idx {
            Some(i) if !rec[i].is_empty() => rec[i].clone(),
            _ => format!("doc-{}", ri - 1),
        };
        let mut meta = Json::obj();
        for (i, h) in header.iter().enumerate() {
            if i == text_idx || Some(i) == id_idx {
                continue;
            }
            meta.set(h.clone(), Json::str(rec[i].clone()));
        }
        docs.push(Document {
            id,
            text,
            metadata: meta,
        });
    }
    Ok(docs)
}

pub fn load_csv_file(path: impl AsRef<Path>) -> Result<Vec<Document>> {
    load_csv_file_with(path, "text", Some("id"))
}

pub fn load_csv_file_with(
    path: impl AsRef<Path>,
    text_column: &str,
    id_column: Option<&str>,
) -> Result<Vec<Document>> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| AgentError::Io(format!("cannot read '{}': {}", path.as_ref().display(), e)))?;
    parse_csv_with(&text, text_column, id_column)
}

/// Collapse runs of whitespace to single spaces and trim.
pub fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Simple deterministic text preprocessing: Unicode-aware lowercasing and
/// whitespace normalisation.
pub fn preprocess_text(text: &str, lowercase: bool) -> String {
    let base = if lowercase {
        text.to_lowercase()
    } else {
        text.to_string()
    };
    normalize_whitespace(&base)
}
