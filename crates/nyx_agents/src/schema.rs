//! A small, deterministic JSON-Schema (draft-07 subset) validator used to
//! type-check tool arguments, workflow outputs and structured agent outputs.
//!
//! Supported keywords: `type` (string or array), `enum`, `const`,
//! `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`/`multipleOf`,
//! `minLength`/`maxLength`, `items` (single schema or tuple), `minItems`,
//! `maxItems`, `uniqueItems`, `properties`, `required`, `additionalProperties`
//! (bool or schema), `minProperties`, `maxProperties`, `allOf`, `anyOf`,
//! `oneOf`, `not` and boolean schemas.  Unknown keywords (for example
//! `description`, `title`, `default`, `format`) are ignored as the JSON Schema
//! specification requires.

use nyx_json::Json;

use crate::{AgentError, Result};

/// Structural JSON equality where `Int(n)` and `Float(n.0)` compare equal.
pub fn json_eq(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Null, Json::Null) => true,
        (Json::Bool(x), Json::Bool(y)) => x == y,
        (Json::Str(x), Json::Str(y)) => x == y,
        (Json::Int(x), Json::Int(y)) => x == y,
        (Json::Int(x), Json::Float(y)) | (Json::Float(y), Json::Int(x)) => (*x as f64) == *y,
        (Json::Float(x), Json::Float(y)) => x == y,
        (Json::Array(x), Json::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| json_eq(p, q))
        }
        (Json::Object(x), Json::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.iter().any(|(k2, v2)| k == k2 && json_eq(v, v2)))
        }
        _ => false,
    }
}

pub fn json_type_name(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "boolean",
        Json::Int(_) => "integer",
        Json::Float(_) => "number",
        Json::Str(_) => "string",
        Json::Array(_) => "array",
        Json::Object(_) => "object",
    }
}

/// Returns true if `value` satisfies JSON-Schema `type` name.
fn matches_type(value: &Json, ty: &str) -> bool {
    match ty {
        "object" => matches!(value, Json::Object(_)),
        "array" => matches!(value, Json::Array(_)),
        "string" => matches!(value, Json::Str(_)),
        "boolean" => matches!(value, Json::Bool(_)),
        "null" => matches!(value, Json::Null),
        "number" => matches!(value, Json::Int(_) | Json::Float(_)),
        "integer" => match value {
            Json::Int(_) => true,
            Json::Float(f) => f.is_finite() && f.fract() == 0.0,
            _ => false,
        },
        _ => false,
    }
}

fn num(v: &Json) -> Option<f64> {
    v.as_f64()
}

fn err(path: &str, msg: impl AsRef<str>) -> AgentError {
    AgentError::Validation(format!("at '{}': {}", path, msg.as_ref()))
}

/// Validate `value` against `schema`.  Returns [`AgentError::Validation`] with
/// the JSON path of the first violation.
pub fn validate_schema(schema: &Json, value: &Json, path: &str) -> Result<()> {
    match schema {
        Json::Bool(true) => return Ok(()),
        Json::Bool(false) => return Err(err(path, "schema rejects every value")),
        Json::Object(_) => {}
        _ => {
            return Err(AgentError::Schema(format!(
                "schema at '{}' must be an object or boolean",
                path
            )))
        }
    }
    if let Some(t) = schema.get("type") {
        let ok = match t {
            Json::Str(s) => matches_type(value, s),
            Json::Array(items) => {
                let mut any = false;
                for it in items {
                    let name = it.as_str().ok_or_else(|| {
                        AgentError::Schema(format!("'type' entries at '{}' must be strings", path))
                    })?;
                    if matches_type(value, name) {
                        any = true;
                        break;
                    }
                }
                any
            }
            _ => {
                return Err(AgentError::Schema(format!(
                    "'type' at '{}' must be a string or array of strings",
                    path
                )))
            }
        };
        if !ok {
            let expected = match t {
                Json::Str(s) => s.clone(),
                Json::Array(items) => items
                    .iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join("|"),
                _ => String::new(),
            };
            return Err(err(
                path,
                format!("expected type {}, got {}", expected, json_type_name(value)),
            ));
        }
    }

    if let Some(Json::Array(allowed)) = schema.get("enum") {
        if !allowed.iter().any(|a| json_eq(a, value)) {
            return Err(err(path, "value is not one of the allowed enum values"));
        }
    }
    if let Some(c) = schema.get("const") {
        if !json_eq(c, value) {
            return Err(err(
                path,
                format!("expected constant value {}", c.stringify()),
            ));
        }
    }

    // Numeric constraints.
    if let Some(v) = num(value) {
        if let Some(m) = schema.get("minimum").and_then(num) {
            if v < m {
                return Err(err(path, format!("value {} is below minimum {}", v, m)));
            }
        }
        if let Some(m) = schema.get("maximum").and_then(num) {
            if v > m {
                return Err(err(path, format!("value {} exceeds maximum {}", v, m)));
            }
        }
        if let Some(m) = schema.get("exclusiveMinimum").and_then(num) {
            if v <= m {
                return Err(err(path, format!("value {} must be greater than {}", v, m)));
            }
        }
        if let Some(m) = schema.get("exclusiveMaximum").and_then(num) {
            if v >= m {
                return Err(err(path, format!("value {} must be less than {}", v, m)));
            }
        }
        if let Some(m) = schema.get("multipleOf").and_then(num) {
            if !(m > 0.0) {
                return Err(AgentError::Schema(format!(
                    "'multipleOf' at '{}' must be positive",
                    path
                )));
            }
            let q = v / m;
            if !q.is_finite() || (q - q.round()).abs() > 1e-9 * q.abs().max(1.0) {
                return Err(err(path, format!("value {} is not a multiple of {}", v, m)));
            }
        }
    }

    // String constraints.
    if let Json::Str(s) = value {
        let len = s.chars().count();
        if let Some(m) = schema.get("minLength").and_then(|v| v.as_i64()) {
            if len < m.max(0) as usize {
                return Err(err(
                    path,
                    format!("string length {} is below minLength {}", len, m),
                ));
            }
        }
        if let Some(m) = schema.get("maxLength").and_then(|v| v.as_i64()) {
            if len > m.max(0) as usize {
                return Err(err(
                    path,
                    format!("string length {} exceeds maxLength {}", len, m),
                ));
            }
        }
    }

    // Array constraints.
    if let Json::Array(items) = value {
        if let Some(m) = schema.get("minItems").and_then(|v| v.as_i64()) {
            if items.len() < m.max(0) as usize {
                return Err(err(
                    path,
                    format!("array has {} items, fewer than minItems {}", items.len(), m),
                ));
            }
        }
        if let Some(m) = schema.get("maxItems").and_then(|v| v.as_i64()) {
            if items.len() > m.max(0) as usize {
                return Err(err(
                    path,
                    format!("array has {} items, more than maxItems {}", items.len(), m),
                ));
            }
        }
        if schema.get("uniqueItems").and_then(|v| v.as_bool()) == Some(true) {
            for i in 0..items.len() {
                for j in (i + 1)..items.len() {
                    if json_eq(&items[i], &items[j]) {
                        return Err(err(
                            path,
                            format!("array items {} and {} are duplicates", i, j),
                        ));
                    }
                }
            }
        }
        if let Some(item_schema) = schema.get("items") {
            match item_schema {
                Json::Array(tuple) => {
                    for (i, item) in items.iter().enumerate() {
                        if let Some(s) = tuple.get(i) {
                            validate_schema(s, item, &format!("{}[{}]", path, i))?;
                        } else if let Some(extra) = schema.get("additionalItems") {
                            if extra.as_bool() == Some(false) {
                                return Err(err(
                                    &format!("{}[{}]", path, i),
                                    "additional array items are not allowed",
                                ));
                            }
                            validate_schema(extra, item, &format!("{}[{}]", path, i))?;
                        }
                    }
                }
                s => {
                    for (i, item) in items.iter().enumerate() {
                        validate_schema(s, item, &format!("{}[{}]", path, i))?;
                    }
                }
            }
        }
    }

    // Object constraints.
    if let Json::Object(entries) = value {
        if let Some(m) = schema.get("minProperties").and_then(|v| v.as_i64()) {
            if entries.len() < m.max(0) as usize {
                return Err(err(
                    path,
                    format!(
                        "object has {} properties, fewer than minProperties {}",
                        entries.len(),
                        m
                    ),
                ));
            }
        }
        if let Some(m) = schema.get("maxProperties").and_then(|v| v.as_i64()) {
            if entries.len() > m.max(0) as usize {
                return Err(err(
                    path,
                    format!(
                        "object has {} properties, more than maxProperties {}",
                        entries.len(),
                        m
                    ),
                ));
            }
        }
        if let Some(Json::Array(req)) = schema.get("required") {
            for r in req {
                if let Some(name) = r.as_str() {
                    if !entries.iter().any(|(k, _)| k == name) {
                        return Err(err(path, format!("missing required property '{}'", name)));
                    }
                }
            }
        }
        let props = schema.get("properties").and_then(|p| p.as_object());
        let additional = schema.get("additionalProperties");
        for (k, v) in entries {
            let child = format!("{}.{}", path, k);
            if let Some((_, prop_schema)) = props.and_then(|ps| ps.iter().find(|(pk, _)| pk == k)) {
                validate_schema(prop_schema, v, &child)?;
            } else if let Some(extra) = additional {
                match extra {
                    Json::Bool(false) => {
                        return Err(err(
                            path,
                            format!("additional property '{}' is not allowed", k),
                        ))
                    }
                    Json::Bool(true) => {}
                    s => validate_schema(s, v, &child)?,
                }
            }
        }
    }

    // Combinators.
    if let Some(Json::Array(all)) = schema.get("allOf") {
        for (i, s) in all.iter().enumerate() {
            validate_schema(s, value, path)
                .map_err(|e| AgentError::Validation(format!("allOf[{}]: {}", i, e)))?;
        }
    }
    if let Some(Json::Array(any)) = schema.get("anyOf") {
        let mut last_err = None;
        let mut ok = false;
        for s in any {
            match validate_schema(s, value, path) {
                Ok(()) => {
                    ok = true;
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        if !ok {
            return Err(err(
                path,
                format!(
                    "value does not match any anyOf branch ({})",
                    last_err.map(|e| e.to_string()).unwrap_or_default()
                ),
            ));
        }
    }
    if let Some(Json::Array(one)) = schema.get("oneOf") {
        let mut matches = 0usize;
        for s in one {
            if validate_schema(s, value, path).is_ok() {
                matches += 1;
            }
        }
        if matches != 1 {
            return Err(err(
                path,
                format!(
                    "value must match exactly one oneOf branch, matched {}",
                    matches
                ),
            ));
        }
    }
    if let Some(not) = schema.get("not") {
        if validate_schema(not, value, path).is_ok() {
            return Err(err(path, "value must not match the 'not' schema"));
        }
    }

    Ok(())
}

/// Validate tool arguments: the root must be an object and every constraint in
/// `schema` must hold.  Returns `Err(AgentError::Validation)` on failure.
pub fn validate_arguments(schema: &Json, value: &Json) -> Result<()> {
    if !matches!(value, Json::Object(_)) {
        return Err(AgentError::Validation(format!(
            "tool arguments must be a JSON object, got {}",
            json_type_name(value)
        )));
    }
    validate_schema(schema, value, "$")
}

/// Convenience constructors for building JSON schemas in Rust code.
pub fn object_schema(properties: Vec<(&str, Json)>, required: &[&str]) -> Json {
    let mut o = Json::obj();
    o.set("type", Json::str("object"));
    let mut props = Json::obj();
    for (name, schema) in properties {
        props.set(name, schema);
    }
    o.set("properties", props);
    o.set(
        "required",
        Json::Array(required.iter().map(|r| Json::str(*r)).collect()),
    );
    o.set("additionalProperties", Json::Bool(false));
    o
}

pub fn simple_schema(ty: &str) -> Json {
    let mut o = Json::obj();
    o.set("type", Json::str(ty));
    o
}
