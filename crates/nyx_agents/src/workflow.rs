//! Deterministic multi-step workflows with sequential, parallel, conditional,
//! retry and human-approval steps, output validation, checkpoints and resume.
//!
//! A workflow is a list of named top-level [`Step`]s.  Each step reads the
//! shared variable object (`{{name}}` or `{{name.path[0]}}` templates) and
//! writes its result under its own name (or `save_as`).  Declarative steps can
//! be built in Rust or parsed from JSON with [`Workflow::from_json`].
//!
//! Checkpoint semantics: the context (variables, logs, next top-level step
//! index) is written to disk after every completed top-level step.  Compound
//! top-level steps (`Sequence`, `Parallel`, `Conditional`, `Retry`) are atomic
//! checkpoint units: when one of them fails, resuming re-executes that whole
//! compound step but none of the steps completed before it.  A checkpoint
//! written at the end carries `"completed": true`; resuming such a checkpoint
//! returns the stored result without executing anything.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nyx_json::Json;

use crate::schema::{json_eq, validate_schema};
use crate::tools::{
    redact_json, ApprovalHandler, ApprovalRequest, CallContext, CancellationToken, ToolRegistry,
};
use crate::{AgentError, Result};

pub const CHECKPOINT_VERSION: i64 = 1;

// ---------------------------------------------------------------------------
// Template rendering and path lookup
// ---------------------------------------------------------------------------

fn parse_path_segment(seg: &str) -> Result<(String, Vec<usize>)> {
    let seg = seg.trim();
    if seg.is_empty() {
        return Err(AgentError::Validation(
            "empty path segment in template".to_string(),
        ));
    }
    let mut name = String::new();
    let mut indices = Vec::new();
    if let Some(bracket) = seg.find('[') {
        name.push_str(&seg[..bracket]);
        let mut rest = &seg[bracket..];
        while !rest.is_empty() {
            if !rest.starts_with('[') {
                return Err(AgentError::Validation(format!(
                    "malformed path segment '{}'",
                    seg
                )));
            }
            let close = rest.find(']').ok_or_else(|| {
                AgentError::Validation(format!("malformed path segment '{}'", seg))
            })?;
            let idx_str = &rest[1..close];
            let idx: usize = idx_str.parse().map_err(|_| {
                AgentError::Validation(format!(
                    "invalid array index '{}' in path '{}'",
                    idx_str, seg
                ))
            })?;
            indices.push(idx);
            rest = &rest[close + 1..];
        }
    } else {
        name.push_str(seg);
    }
    if name.is_empty() {
        return Err(AgentError::Validation(format!(
            "path segment '{}' has no field name",
            seg
        )));
    }
    Ok((name, indices))
}

/// Look up a dotted path (`a.b[0].c`) in a JSON value.
pub fn lookup_path<'a>(root: &'a Json, path: &str) -> Result<Option<&'a Json>> {
    let path = path.trim();
    if path.is_empty() {
        return Err(AgentError::Validation("empty variable path".to_string()));
    }
    let mut cur = root;
    for raw in path.split('.') {
        let (name, indices) = parse_path_segment(raw)?;
        cur = match cur.get(&name) {
            Some(v) => v,
            None => return Ok(None),
        };
        for idx in indices {
            cur = match cur {
                Json::Array(items) => match items.get(idx) {
                    Some(v) => v,
                    None => return Ok(None),
                },
                _ => return Ok(None),
            };
        }
    }
    Ok(Some(cur))
}

fn lookup_required<'a>(root: &'a Json, path: &str) -> Result<&'a Json> {
    lookup_path(root, path)?.ok_or_else(|| {
        AgentError::Validation(format!(
            "template variable '{}' is not defined",
            path.trim()
        ))
    })
}

/// Split a template into literal text and `{{ path }}` expressions.
fn template_parts(template: &str) -> Result<Vec<TemplatePart<'_>>> {
    let mut parts = Vec::new();
    let mut rest = template;
    loop {
        match rest.find("{{") {
            None => {
                if !rest.is_empty() {
                    parts.push(TemplatePart::Literal(rest));
                }
                break;
            }
            Some(start) => {
                if start > 0 {
                    parts.push(TemplatePart::Literal(&rest[..start]));
                }
                let after = &rest[start + 2..];
                let end = after.find("}}").ok_or_else(|| {
                    AgentError::Validation("unterminated '{{' in template".to_string())
                })?;
                parts.push(TemplatePart::Expr(after[..end].trim()));
                rest = &after[end + 2..];
            }
        }
    }
    Ok(parts)
}

enum TemplatePart<'a> {
    Literal(&'a str),
    Expr(&'a str),
}

/// Render a template string.  `{{ path }}` is replaced with the string form of
/// the referenced value (strings inserted verbatim, other JSON values in their
/// JSON encoding).
pub fn render_template(template: &str, vars: &Json) -> Result<String> {
    let mut out = String::new();
    for part in template_parts(template)? {
        match part {
            TemplatePart::Literal(s) => out.push_str(s),
            TemplatePart::Expr(expr) => {
                let v = lookup_required(vars, expr)?;
                match v {
                    Json::Str(s) => out.push_str(s),
                    other => out.push_str(&other.stringify()),
                }
            }
        }
    }
    Ok(out)
}

/// Render a JSON value recursively.  A string that consists solely of a single
/// `{{ path }}` expression is replaced by the referenced JSON value itself
/// (preserving numbers, booleans, arrays and objects); other strings are
/// interpolated with [`render_template`].
pub fn render_json(value: &Json, vars: &Json) -> Result<Json> {
    match value {
        Json::Str(s) => {
            let parts = template_parts(s)?;
            if parts.len() == 1 {
                if let TemplatePart::Expr(expr) = &parts[0] {
                    return Ok(lookup_required(vars, expr)?.clone());
                }
            }
            let mut out = String::new();
            for part in parts {
                match part {
                    TemplatePart::Literal(t) => out.push_str(t),
                    TemplatePart::Expr(expr) => {
                        let v = lookup_required(vars, expr)?;
                        match v {
                            Json::Str(x) => out.push_str(x),
                            other => out.push_str(&other.stringify()),
                        }
                    }
                }
            }
            Ok(Json::Str(out))
        }
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(render_json(item, vars)?);
            }
            Ok(Json::Array(out))
        }
        Json::Object(entries) => {
            let mut out = Json::obj();
            for (k, v) in entries {
                out.set(k.clone(), render_json(v, vars)?);
            }
            Ok(out)
        }
        other => Ok(other.clone()),
    }
}

// ---------------------------------------------------------------------------
// Conditions
// ---------------------------------------------------------------------------

pub fn is_truthy(v: &Json) -> bool {
    match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Int(i) => *i != 0,
        Json::Float(f) => *f != 0.0 && !f.is_nan(),
        Json::Str(s) => !s.is_empty(),
        Json::Array(a) => !a.is_empty(),
        Json::Object(o) => !o.is_empty(),
    }
}

/// Evaluate a JSON condition against the workflow variables.
///
/// Forms: `{"truthy": <json-or-template>}`, `{"equals": [a, b]}`,
/// `{"compare": {"op": "gt"|"gte"|"lt"|"lte", "left": a, "right": b}}`,
/// `{"exists": "path"}`, `{"and": [...]}`, `{"or": [...]}`, `{"not": cond}`.
pub fn evaluate_condition(cond: &Json, vars: &Json) -> Result<bool> {
    let entries = cond
        .as_object()
        .ok_or_else(|| AgentError::Validation("condition must be a JSON object".to_string()))?;
    if entries.len() != 1 {
        return Err(AgentError::Validation(
            "condition object must have exactly one key".to_string(),
        ));
    }
    let (key, arg) = &entries[0];
    match key.as_str() {
        "truthy" => Ok(is_truthy(&render_json(arg, vars)?)),
        "equals" | "not_equals" => {
            let pair = arg.as_array().ok_or_else(|| {
                AgentError::Validation(format!("'{}' expects a two-element array", key))
            })?;
            if pair.len() != 2 {
                return Err(AgentError::Validation(format!(
                    "'{}' expects exactly two operands",
                    key
                )));
            }
            let a = render_json(&pair[0], vars)?;
            let b = render_json(&pair[1], vars)?;
            let eq = json_eq(&a, &b);
            Ok(if key == "equals" { eq } else { !eq })
        }
        "compare" => {
            let op = arg
                .get("op")
                .and_then(|v| v.as_str())
                .ok_or_else(|| AgentError::Validation("compare.op must be a string".to_string()))?;
            let left = render_json(
                arg.get("left").ok_or_else(|| {
                    AgentError::Validation("compare.left is required".to_string())
                })?,
                vars,
            )?;
            let right = render_json(
                arg.get("right").ok_or_else(|| {
                    AgentError::Validation("compare.right is required".to_string())
                })?,
                vars,
            )?;
            let ord = match (&left, &right) {
                (Json::Str(a), Json::Str(b)) => a.cmp(b),
                _ => match (left.as_f64(), right.as_f64()) {
                    (Some(a), Some(b)) => a.partial_cmp(&b).ok_or_else(|| {
                        AgentError::Validation("cannot compare NaN in condition".to_string())
                    })?,
                    _ => {
                        return Err(AgentError::Validation(format!(
                            "cannot compare {} with {}",
                            left.stringify(),
                            right.stringify()
                        )))
                    }
                },
            };
            use std::cmp::Ordering::*;
            Ok(match op {
                "gt" => ord == Greater,
                "gte" => ord != Less,
                "lt" => ord == Less,
                "lte" => ord != Greater,
                "eq" => ord == Equal,
                "ne" => ord != Equal,
                other => {
                    return Err(AgentError::Validation(format!(
                        "unknown comparison operator '{}'",
                        other
                    )))
                }
            })
        }
        "exists" => {
            let path = arg.as_str().ok_or_else(|| {
                AgentError::Validation("exists expects a path string".to_string())
            })?;
            Ok(lookup_path(vars, path)?.is_some())
        }
        "and" | "or" => {
            let items = arg.as_array().ok_or_else(|| {
                AgentError::Validation(format!("'{}' expects an array of conditions", key))
            })?;
            if items.is_empty() {
                return Err(AgentError::Validation(format!(
                    "'{}' requires at least one condition",
                    key
                )));
            }
            if key == "and" {
                for c in items {
                    if !evaluate_condition(c, vars)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            } else {
                for c in items {
                    if evaluate_condition(c, vars)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
        "not" => Ok(!evaluate_condition(arg, vars)?),
        other => Err(AgentError::Validation(format!(
            "unknown condition operator '{}'",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Steps
// ---------------------------------------------------------------------------

pub type StepFn = Arc<dyn Fn(&Json) -> Result<Json> + Send + Sync>;

#[derive(Clone)]
pub enum StepKind {
    /// Call a registered tool; arguments are rendered against the variables.
    Tool {
        tool: String,
        arguments: Json,
        save_as: Option<String>,
    },
    /// Render a JSON value and store it.
    Set {
        value: Json,
        save_as: Option<String>,
    },
    /// Render a string template and store the resulting string.
    Template {
        template: String,
        save_as: Option<String>,
    },
    /// Run `then_steps` or `else_steps` based on a condition.
    Conditional {
        condition: Json,
        then_steps: Vec<Step>,
        else_steps: Vec<Step>,
    },
    /// Run nested steps in order.
    Sequence { steps: Vec<Step> },
    /// Run nested steps concurrently on separate copies of the variables and
    /// merge the results (branches must not write conflicting values to the
    /// same variable).
    Parallel { steps: Vec<Step> },
    /// Retry nested steps up to `max_attempts` times on transient errors
    /// (including [`AgentError::RetryExhausted`] raised by nested retries).
    Retry {
        steps: Vec<Step>,
        max_attempts: usize,
        backoff_ms: u64,
    },
    /// Ask a human approval handler; the boolean decision is stored.
    HumanApproval {
        prompt: String,
        save_as: Option<String>,
    },
    /// Render a value and validate it against a JSON schema.
    ValidateOutput {
        value: Json,
        schema: Json,
        save_as: Option<String>,
    },
    /// Rust closure step (not serializable to JSON workflow definitions).
    Function(StepFn),
    /// Always fails with the rendered message.
    Fail { message: String },
}

impl std::fmt::Debug for StepKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepKind::Tool {
                tool,
                arguments,
                save_as,
            } => f
                .debug_struct("Tool")
                .field("tool", tool)
                .field("arguments", arguments)
                .field("save_as", save_as)
                .finish(),
            StepKind::Set { value, save_as } => f
                .debug_struct("Set")
                .field("value", value)
                .field("save_as", save_as)
                .finish(),
            StepKind::Template { template, save_as } => f
                .debug_struct("Template")
                .field("template", template)
                .field("save_as", save_as)
                .finish(),
            StepKind::Conditional {
                condition,
                then_steps,
                else_steps,
            } => f
                .debug_struct("Conditional")
                .field("condition", condition)
                .field("then_steps", then_steps)
                .field("else_steps", else_steps)
                .finish(),
            StepKind::Sequence { steps } => {
                f.debug_struct("Sequence").field("steps", steps).finish()
            }
            StepKind::Parallel { steps } => {
                f.debug_struct("Parallel").field("steps", steps).finish()
            }
            StepKind::Retry {
                steps,
                max_attempts,
                backoff_ms,
            } => f
                .debug_struct("Retry")
                .field("steps", steps)
                .field("max_attempts", max_attempts)
                .field("backoff_ms", backoff_ms)
                .finish(),
            StepKind::HumanApproval { prompt, save_as } => f
                .debug_struct("HumanApproval")
                .field("prompt", prompt)
                .field("save_as", save_as)
                .finish(),
            StepKind::ValidateOutput {
                value,
                schema,
                save_as,
            } => f
                .debug_struct("ValidateOutput")
                .field("value", value)
                .field("schema", schema)
                .field("save_as", save_as)
                .finish(),
            StepKind::Function(_) => f.write_str("Function(<closure>)"),
            StepKind::Fail { message } => f.debug_struct("Fail").field("message", message).finish(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Step {
    pub name: String,
    pub kind: StepKind,
}

impl Step {
    pub fn new(name: impl Into<String>, kind: StepKind) -> Step {
        Step {
            name: name.into(),
            kind,
        }
    }
    pub fn set(name: impl Into<String>, value: Json) -> Step {
        Step::new(
            name,
            StepKind::Set {
                value,
                save_as: None,
            },
        )
    }
    pub fn template(name: impl Into<String>, template: impl Into<String>) -> Step {
        Step::new(
            name,
            StepKind::Template {
                template: template.into(),
                save_as: None,
            },
        )
    }
    pub fn tool(name: impl Into<String>, tool: impl Into<String>, arguments: Json) -> Step {
        Step::new(
            name,
            StepKind::Tool {
                tool: tool.into(),
                arguments,
                save_as: None,
            },
        )
    }
    pub fn sequence(name: impl Into<String>, steps: Vec<Step>) -> Step {
        Step::new(name, StepKind::Sequence { steps })
    }
    pub fn parallel(name: impl Into<String>, steps: Vec<Step>) -> Step {
        Step::new(name, StepKind::Parallel { steps })
    }
    pub fn conditional(
        name: impl Into<String>,
        condition: Json,
        then_steps: Vec<Step>,
        else_steps: Vec<Step>,
    ) -> Step {
        Step::new(
            name,
            StepKind::Conditional {
                condition,
                then_steps,
                else_steps,
            },
        )
    }
    pub fn retry(
        name: impl Into<String>,
        steps: Vec<Step>,
        max_attempts: usize,
        backoff_ms: u64,
    ) -> Step {
        Step::new(
            name,
            StepKind::Retry {
                steps,
                max_attempts,
                backoff_ms,
            },
        )
    }
    pub fn approval(name: impl Into<String>, prompt: impl Into<String>) -> Step {
        Step::new(
            name,
            StepKind::HumanApproval {
                prompt: prompt.into(),
                save_as: None,
            },
        )
    }
    pub fn validate(name: impl Into<String>, value: Json, schema: Json) -> Step {
        Step::new(
            name,
            StepKind::ValidateOutput {
                value,
                schema,
                save_as: None,
            },
        )
    }
    pub fn function<F>(name: impl Into<String>, f: F) -> Step
    where
        F: Fn(&Json) -> Result<Json> + Send + Sync + 'static,
    {
        Step::new(name, StepKind::Function(Arc::new(f)))
    }
    pub fn fail(name: impl Into<String>, message: impl Into<String>) -> Step {
        Step::new(
            name,
            StepKind::Fail {
                message: message.into(),
            },
        )
    }

    /// Parse a declarative step (Tool/Set/Template/Conditional/Sequence/
    /// Parallel/Retry/HumanApproval/ValidateOutput/Fail) from JSON.
    pub fn from_json(j: &Json) -> Result<Step> {
        let name = j
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| AgentError::Invalid("workflow step is missing 'name'".to_string()))?
            .to_string();
        let ty = j.get("type").and_then(|v| v.as_str()).ok_or_else(|| {
            AgentError::Invalid(format!("workflow step '{}' is missing 'type'", name))
        })?;
        let save_as = j
            .get("save_as")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let nested = |key: &str| -> Result<Vec<Step>> {
            match j.get(key) {
                None | Some(Json::Null) => Ok(Vec::new()),
                Some(Json::Array(items)) => items.iter().map(Step::from_json).collect(),
                Some(_) => Err(AgentError::Invalid(format!(
                    "step '{}': '{}' must be an array of steps",
                    name, key
                ))),
            }
        };
        let kind = match ty {
            "tool" => StepKind::Tool {
                tool: j
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        AgentError::Invalid(format!("step '{}': tool step needs 'tool'", name))
                    })?
                    .to_string(),
                arguments: j.get("arguments").cloned().unwrap_or_else(Json::obj),
                save_as,
            },
            "set" => StepKind::Set {
                value: j.get("value").cloned().unwrap_or(Json::Null),
                save_as,
            },
            "template" => StepKind::Template {
                template: j
                    .get("template")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        AgentError::Invalid(format!(
                            "step '{}': template step needs string 'template'",
                            name
                        ))
                    })?
                    .to_string(),
                save_as,
            },
            "conditional" => StepKind::Conditional {
                condition: j.get("condition").cloned().ok_or_else(|| {
                    AgentError::Invalid(format!("step '{}': conditional needs 'condition'", name))
                })?,
                then_steps: nested("then")?,
                else_steps: nested("else")?,
            },
            "sequence" => StepKind::Sequence {
                steps: nested("steps")?,
            },
            "parallel" => StepKind::Parallel {
                steps: nested("steps")?,
            },
            "retry" => {
                let max_attempts =
                    j.get("max_attempts")
                        .and_then(|v| v.as_i64())
                        .ok_or_else(|| {
                            AgentError::Invalid(format!(
                                "step '{}': retry step needs integer 'max_attempts'",
                                name
                            ))
                        })?;
                if max_attempts < 1 {
                    return Err(AgentError::Invalid(format!(
                        "step '{}': max_attempts must be at least 1",
                        name
                    )));
                }
                let backoff_ms = j.get("backoff_ms").and_then(|v| v.as_i64()).unwrap_or(0);
                if backoff_ms < 0 {
                    return Err(AgentError::Invalid(format!(
                        "step '{}': backoff_ms must not be negative",
                        name
                    )));
                }
                StepKind::Retry {
                    steps: nested("steps")?,
                    max_attempts: max_attempts as usize,
                    backoff_ms: backoff_ms as u64,
                }
            }
            "human_approval" => StepKind::HumanApproval {
                prompt: j
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Approve this step?")
                    .to_string(),
                save_as,
            },
            "validate_output" => StepKind::ValidateOutput {
                value: j.get("value").cloned().unwrap_or(Json::Null),
                schema: j.get("schema").cloned().ok_or_else(|| {
                    AgentError::Invalid(format!("step '{}': validate_output needs 'schema'", name))
                })?,
                save_as,
            },
            "fail" => StepKind::Fail {
                message: j
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("workflow failed")
                    .to_string(),
            },
            other => {
                return Err(AgentError::Invalid(format!(
                    "step '{}': unknown step type '{}'",
                    name, other
                )))
            }
        };
        Ok(Step { name, kind })
    }

    /// Serialize a declarative step.  Returns an error for `Function` steps.
    pub fn to_json(&self) -> Result<Json> {
        let mut o = Json::obj();
        o.set("name", Json::str(self.name.clone()));
        let nested = |steps: &[Step]| -> Result<Json> {
            let mut out = Vec::with_capacity(steps.len());
            for s in steps {
                out.push(s.to_json()?);
            }
            Ok(Json::Array(out))
        };
        let save_as = |o: &mut Json, s: &Option<String>| {
            if let Some(s) = s {
                o.set("save_as", Json::str(s.clone()));
            }
        };
        match &self.kind {
            StepKind::Tool {
                tool,
                arguments,
                save_as: sa,
            } => {
                o.set("type", Json::str("tool"));
                o.set("tool", Json::str(tool.clone()));
                o.set("arguments", arguments.clone());
                save_as(&mut o, sa);
            }
            StepKind::Set { value, save_as: sa } => {
                o.set("type", Json::str("set"));
                o.set("value", value.clone());
                save_as(&mut o, sa);
            }
            StepKind::Template {
                template,
                save_as: sa,
            } => {
                o.set("type", Json::str("template"));
                o.set("template", Json::str(template.clone()));
                save_as(&mut o, sa);
            }
            StepKind::Conditional {
                condition,
                then_steps,
                else_steps,
            } => {
                o.set("type", Json::str("conditional"));
                o.set("condition", condition.clone());
                o.set("then", nested(then_steps)?);
                o.set("else", nested(else_steps)?);
            }
            StepKind::Sequence { steps } => {
                o.set("type", Json::str("sequence"));
                o.set("steps", nested(steps)?);
            }
            StepKind::Parallel { steps } => {
                o.set("type", Json::str("parallel"));
                o.set("steps", nested(steps)?);
            }
            StepKind::Retry {
                steps,
                max_attempts,
                backoff_ms,
            } => {
                o.set("type", Json::str("retry"));
                o.set("steps", nested(steps)?);
                o.set("max_attempts", Json::int(*max_attempts as i64));
                o.set("backoff_ms", Json::int(*backoff_ms as i64));
            }
            StepKind::HumanApproval {
                prompt,
                save_as: sa,
            } => {
                o.set("type", Json::str("human_approval"));
                o.set("prompt", Json::str(prompt.clone()));
                save_as(&mut o, sa);
            }
            StepKind::ValidateOutput {
                value,
                schema,
                save_as: sa,
            } => {
                o.set("type", Json::str("validate_output"));
                o.set("value", value.clone());
                o.set("schema", schema.clone());
                save_as(&mut o, sa);
            }
            StepKind::Function(_) => {
                return Err(AgentError::Invalid(format!(
                    "step '{}' is a Rust function and cannot be serialized",
                    self.name
                )))
            }
            StepKind::Fail { message } => {
                o.set("type", Json::str("fail"));
                o.set("message", Json::str(message.clone()));
            }
        }
        Ok(o)
    }
}

// ---------------------------------------------------------------------------
// Workflow definition, context, log and checkpoint
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Workflow {
    pub name: String,
    pub steps: Vec<Step>,
    /// Optional JSON schema the final variable object must satisfy.
    pub output_schema: Option<Json>,
}

impl Workflow {
    pub fn new(name: impl Into<String>, steps: Vec<Step>) -> Workflow {
        Workflow {
            name: name.into(),
            steps,
            output_schema: None,
        }
    }
    pub fn with_output_schema(mut self, schema: Json) -> Workflow {
        self.output_schema = Some(schema);
        self
    }
    pub fn from_json(j: &Json) -> Result<Workflow> {
        let obj = j.as_object().ok_or_else(|| {
            AgentError::Invalid("workflow definition must be a JSON object".to_string())
        })?;
        let _ = obj;
        let name = j
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("workflow")
            .to_string();
        let items = j.get("steps").and_then(|v| v.as_array()).ok_or_else(|| {
            AgentError::Invalid("workflow definition is missing 'steps' array".to_string())
        })?;
        let mut steps = Vec::with_capacity(items.len());
        for item in items {
            steps.push(Step::from_json(item)?);
        }
        let output_schema = j.get("output_schema").cloned();
        Ok(Workflow {
            name,
            steps,
            output_schema,
        })
    }
    pub fn to_json(&self) -> Result<Json> {
        let mut o = Json::obj();
        o.set("name", Json::str(self.name.clone()));
        let mut steps = Vec::with_capacity(self.steps.len());
        for s in &self.steps {
            steps.push(s.to_json()?);
        }
        o.set("steps", Json::Array(steps));
        if let Some(s) = &self.output_schema {
            o.set("output_schema", s.clone());
        }
        Ok(o)
    }
    pub fn from_json_str(s: &str) -> Result<Workflow> {
        Workflow::from_json(&Json::parse(s)?)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepLog {
    pub step: String,
    pub attempt: usize,
    pub ok: bool,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

impl StepLog {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("step", Json::str(self.step.clone()));
        o.set("attempt", Json::int(self.attempt as i64));
        o.set("ok", Json::Bool(self.ok));
        o.set("elapsed_ms", Json::float(self.elapsed_ms));
        o.set(
            "error",
            self.error.clone().map(Json::str).unwrap_or(Json::Null),
        );
        o
    }
    pub fn from_json(j: &Json) -> Result<StepLog> {
        let step = j
            .get("step")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Invalid("step log entry missing 'step'".to_string()))?
            .to_string();
        let attempt = j
            .get("attempt")
            .and_then(|v| v.as_i64())
            .unwrap_or(1)
            .max(1) as usize;
        let ok = j.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let elapsed_ms = j.get("elapsed_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let error = j
            .get("error")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        Ok(StepLog {
            step,
            attempt,
            ok,
            elapsed_ms,
            error,
        })
    }
}

/// Mutable state threaded through workflow step execution.
#[derive(Clone, Debug)]
pub struct WorkflowContext {
    pub vars: Json,
    pub log: Vec<StepLog>,
}

impl WorkflowContext {
    pub fn new(initial_vars: Json) -> Result<WorkflowContext> {
        let vars = match initial_vars {
            Json::Object(_) => initial_vars,
            Json::Null => Json::obj(),
            _ => {
                return Err(AgentError::Invalid(
                    "workflow initial variables must be a JSON object".to_string(),
                ))
            }
        };
        Ok(WorkflowContext {
            vars,
            log: Vec::new(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct WorkflowResult {
    pub vars: Json,
    pub log: Vec<StepLog>,
    pub completed: bool,
    /// Number of top-level steps executed during this call (0 when resuming
    /// an already-completed checkpoint).
    pub steps_executed: usize,
}

/// Checkpoint written after every completed top-level step.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub workflow: String,
    /// Index of the next top-level step to execute (`steps.len()` when done).
    pub next_step: usize,
    pub completed: bool,
    pub vars: Json,
    pub log: Vec<StepLog>,
}

impl Checkpoint {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("version", Json::int(CHECKPOINT_VERSION));
        o.set("workflow", Json::str(self.workflow.clone()));
        o.set("next_step", Json::int(self.next_step as i64));
        o.set("completed", Json::Bool(self.completed));
        o.set("vars", self.vars.clone());
        o.set(
            "log",
            Json::Array(self.log.iter().map(|l| l.to_json()).collect()),
        );
        o
    }

    pub fn from_json(j: &Json) -> Result<Checkpoint> {
        if j.as_object().is_none() {
            return Err(AgentError::Invalid(
                "checkpoint must be a JSON object".to_string(),
            ));
        }
        let version = j.get("version").and_then(|v| v.as_i64()).ok_or_else(|| {
            AgentError::Invalid("checkpoint is missing integer 'version'".to_string())
        })?;
        if version != CHECKPOINT_VERSION {
            return Err(AgentError::Invalid(format!(
                "unsupported checkpoint version {} (expected {})",
                version, CHECKPOINT_VERSION
            )));
        }
        let workflow = j
            .get("workflow")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let next_step = j
            .get("next_step")
            .and_then(|v| v.as_i64())
            .filter(|n| *n >= 0)
            .ok_or_else(|| {
                AgentError::Invalid(
                    "checkpoint is missing non-negative integer 'next_step'".to_string(),
                )
            })? as usize;
        let completed = j
            .get("completed")
            .and_then(|v| v.as_bool())
            .ok_or_else(|| {
                AgentError::Invalid("checkpoint is missing boolean 'completed'".to_string())
            })?;
        let vars = match j.get("vars") {
            Some(v @ Json::Object(_)) => v.clone(),
            _ => {
                return Err(AgentError::Invalid(
                    "checkpoint 'vars' must be a JSON object".to_string(),
                ))
            }
        };
        let mut log = Vec::new();
        if let Some(items) = j.get("log") {
            let arr = items.as_array().ok_or_else(|| {
                AgentError::Invalid("checkpoint 'log' must be an array".to_string())
            })?;
            for item in arr {
                log.push(StepLog::from_json(item)?);
            }
        }
        Ok(Checkpoint {
            workflow,
            next_step,
            completed,
            vars,
            log,
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Checkpoint> {
        let text = fs::read_to_string(path.as_ref()).map_err(|e| {
            AgentError::Io(format!(
                "cannot read checkpoint '{}': {}",
                path.as_ref().display(),
                e
            ))
        })?;
        let json = Json::parse(&text)
            .map_err(|e| AgentError::Invalid(format!("checkpoint is not valid JSON: {}", e)))?;
        Checkpoint::from_json(&json)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        write_json_atomic(path.as_ref(), &self.to_json())
    }
}

fn write_json_atomic(path: &Path, json: &Json) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                AgentError::Io(format!("cannot create '{}': {}", parent.display(), e))
            })?;
        }
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, json.stringify())
        .map_err(|e| AgentError::Io(format!("cannot write '{}': {}", tmp.display(), e)))?;
    fs::rename(&tmp, path)
        .map_err(|e| AgentError::Io(format!("cannot replace '{}': {}", path.display(), e)))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

fn var_name<'a>(step: &'a Step, save_as: &'a Option<String>) -> &'a str {
    save_as.as_deref().unwrap_or(&step.name)
}

struct Executor<'a> {
    tools: &'a ToolRegistry,
    approval: Option<&'a ApprovalHandler>,
    ctx: &'a CallContext,
    /// Maximum recursion depth for nested steps (protects against absurdly
    /// deep JSON definitions).
    depth: usize,
}

impl<'a> Executor<'a> {
    fn exec_steps(&self, steps: &[Step], wctx: &mut WorkflowContext, attempt: usize) -> Result<()> {
        if self.depth > 64 {
            return Err(AgentError::Invalid(
                "workflow nesting exceeds 64 levels".to_string(),
            ));
        }
        for step in steps {
            self.exec_step(step, wctx, attempt)?;
        }
        Ok(())
    }

    fn nested(&self) -> Executor<'_> {
        Executor {
            tools: self.tools,
            approval: self.approval,
            ctx: self.ctx,
            depth: self.depth + 1,
        }
    }

    fn log_step(
        &self,
        wctx: &mut WorkflowContext,
        step: &str,
        attempt: usize,
        start: Instant,
        result: &Result<()>,
    ) {
        wctx.log.push(StepLog {
            step: step.to_string(),
            attempt,
            ok: result.is_ok(),
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            error: result.as_ref().err().map(|e| e.to_string()),
        });
    }

    fn exec_step(&self, step: &Step, wctx: &mut WorkflowContext, attempt: usize) -> Result<()> {
        self.ctx.check()?;
        let start = Instant::now();
        let result = self.exec_step_inner(step, wctx, attempt);
        self.log_step(wctx, &step.name, attempt, start, &result);
        result
    }

    fn exec_step_inner(
        &self,
        step: &Step,
        wctx: &mut WorkflowContext,
        attempt: usize,
    ) -> Result<()> {
        match &step.kind {
            StepKind::Tool {
                tool,
                arguments,
                save_as,
            } => {
                let rendered = render_json(arguments, &wctx.vars)?;
                let output = self.tools.execute(tool, &rendered, self.ctx)?;
                wctx.vars.set(var_name(step, save_as), output);
                Ok(())
            }
            StepKind::Set { value, save_as } => {
                let rendered = render_json(value, &wctx.vars)?;
                wctx.vars.set(var_name(step, save_as), rendered);
                Ok(())
            }
            StepKind::Template { template, save_as } => {
                let rendered = render_template(template, &wctx.vars)?;
                wctx.vars.set(var_name(step, save_as), Json::Str(rendered));
                Ok(())
            }
            StepKind::Conditional {
                condition,
                then_steps,
                else_steps,
            } => {
                let branch = if evaluate_condition(condition, &wctx.vars)? {
                    then_steps
                } else {
                    else_steps
                };
                self.nested().exec_steps(branch, wctx, attempt)
            }
            StepKind::Sequence { steps } => self.nested().exec_steps(steps, wctx, attempt),
            StepKind::Parallel { steps } => self.exec_parallel(steps, wctx, attempt),
            StepKind::Retry {
                steps,
                max_attempts,
                backoff_ms,
            } => {
                if *max_attempts == 0 {
                    return Err(AgentError::Invalid(format!(
                        "retry step '{}' has max_attempts = 0",
                        step.name
                    )));
                }
                let mut attempt = 0usize;
                loop {
                    attempt += 1;
                    // Each attempt starts from the variables as they were when
                    // the retry step began so partial writes are not leaked.
                    let mut trial = wctx.clone();
                    match self.nested().exec_steps(steps, &mut trial, attempt) {
                        Ok(()) => {
                            wctx.vars = trial.vars;
                            let new_logs = trial.log.split_off(wctx.log.len());
                            wctx.log.extend(new_logs);
                            return Ok(());
                        }
                        Err(e) => {
                            let new_logs = trial.log.split_off(wctx.log.len());
                            wctx.log.extend(new_logs);
                            let retryable = matches!(
                                e,
                                AgentError::Transient(_)
                                    | AgentError::Timeout(_)
                                    | AgentError::Transport(_)
                                    | AgentError::RetryExhausted(_)
                                    | AgentError::ProviderHttp { .. }
                            );
                            if !retryable {
                                // Non-retryable failures (validation, approval
                                // denial, cancellation, ...) surface as-is.
                                return Err(e);
                            }
                            if attempt >= *max_attempts {
                                return Err(AgentError::RetryExhausted(format!(
                                    "step '{}' failed after {} attempt(s): {}",
                                    step.name, attempt, e
                                )));
                            }
                            if *backoff_ms > 0 {
                                std::thread::sleep(Duration::from_millis(*backoff_ms));
                            }
                        }
                    }
                }
            }
            StepKind::HumanApproval { prompt, save_as } => {
                let rendered_prompt = render_template(prompt, &wctx.vars)?;
                let request = ApprovalRequest {
                    tool: format!("workflow:{}", step.name),
                    description: rendered_prompt,
                    arguments: redact_json(&wctx.vars),
                };
                let approved = match self.approval {
                    Some(handler) => handler(&request),
                    None => false,
                };
                if !approved {
                    return Err(AgentError::ApprovalDenied(format!(
                        "human approval for step '{}' was denied",
                        step.name
                    )));
                }
                wctx.vars.set(var_name(step, save_as), Json::Bool(true));
                Ok(())
            }
            StepKind::ValidateOutput {
                value,
                schema,
                save_as,
            } => {
                let rendered = render_json(value, &wctx.vars)?;
                validate_schema(schema, &rendered, "$")?;
                if save_as.is_some() {
                    wctx.vars.set(var_name(step, save_as), rendered);
                }
                Ok(())
            }
            StepKind::Function(f) => {
                let output = f(&wctx.vars)?;
                wctx.vars.set(&step.name, output);
                Ok(())
            }
            StepKind::Fail { message } => {
                let rendered = render_template(message, &wctx.vars)?;
                Err(AgentError::Invalid(format!(
                    "workflow step '{}': {}",
                    step.name, rendered
                )))
            }
        }
    }

    fn exec_parallel(
        &self,
        steps: &[Step],
        wctx: &mut WorkflowContext,
        attempt: usize,
    ) -> Result<()> {
        if steps.is_empty() {
            return Ok(());
        }
        let base = wctx.vars.clone();
        let results: Vec<(&Step, Result<WorkflowContext>)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(steps.len());
            for step in steps {
                let base = base.clone();
                let mut child = WorkflowContext {
                    vars: base,
                    log: Vec::new(),
                };
                let child_ctx = self.ctx.child(None);
                let tools = self.tools;
                let approval = self.approval;
                let depth = self.depth + 1;
                handles.push(scope.spawn(move || {
                    let ex = Executor {
                        tools,
                        approval,
                        ctx: &child_ctx,
                        depth,
                    };
                    let res = ex.exec_step(step, &mut child, attempt);
                    res.map(|()| child)
                }));
            }
            handles
                .into_iter()
                .zip(steps.iter())
                .map(|(h, step)| match h.join() {
                    Ok(res) => (step, res),
                    Err(_) => (
                        step,
                        Err(AgentError::Invalid(format!(
                            "parallel workflow branch '{}' panicked",
                            step.name
                        ))),
                    ),
                })
                .collect()
        });

        // If any branch failed, surface the first failure in declaration order.
        // Logs and successful variable writes from all branches are retained
        // only when every branch succeeds (all-or-nothing merge).
        let mut merged = base.clone();
        let mut all_logs: Vec<StepLog> = Vec::new();
        let mut written: HashMap<String, Json> = HashMap::new();
        let mut failure: Option<AgentError> = None;
        for (step, res) in results {
            match res {
                Ok(child) => {
                    all_logs.extend(child.log);
                    if let Json::Object(entries) = &child.vars {
                        for (k, v) in entries {
                            let original = base.get(k);
                            let unchanged = original.map_or(false, |o| json_eq(o, v));
                            if unchanged {
                                continue;
                            }
                            if let Some(prev) = written.get(k) {
                                if !json_eq(prev, v) {
                                    if failure.is_none() {
                                        failure = Some(AgentError::Invalid(format!(
                                            "parallel step '{}': branches wrote conflicting values to variable '{}'",
                                            step.name, k
                                        )));
                                    }
                                }
                            } else {
                                written.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
                Err(e) => {
                    if let Some(child_log_step) = Some(step.name.clone()) {
                        all_logs.push(StepLog {
                            step: child_log_step,
                            attempt,
                            ok: false,
                            elapsed_ms: 0.0,
                            error: Some(e.to_string()),
                        });
                    }
                    if failure.is_none() {
                        failure = Some(e);
                    }
                }
            }
        }
        if let Some(e) = failure {
            return Err(e);
        }
        // Merge in sorted key order so the resulting variable object is
        // deterministic regardless of HashMap iteration order or branch
        // completion timing.
        let mut keys: Vec<String> = written.keys().cloned().collect();
        keys.sort();
        for k in keys {
            if let Some(v) = written.remove(&k) {
                merged.set(k, v);
            }
        }
        wctx.vars = merged;
        wctx.log.extend(all_logs);
        Ok(())
    }
}

enum Progress<'a> {
    /// Execute from `start` to the end (or until failure), checkpointing after
    /// each successful top-level step.
    Run,
    /// Resume from a saved checkpoint.
    Resume(&'a Checkpoint),
}

/// Durable workflow runner.
pub struct WorkflowRunner {
    pub workflow: Workflow,
    pub tools: Arc<ToolRegistry>,
    pub approval: Option<ApprovalHandler>,
    pub cancel: CancellationToken,
    pub deadline: Option<Instant>,
    pub checkpoint_path: Option<PathBuf>,
    /// Optional observer called after each top-level step and on failure.
    pub on_step: Option<Arc<dyn Fn(&StepLog) + Send + Sync>>,
}

impl WorkflowRunner {
    pub fn new(workflow: Workflow, tools: Arc<ToolRegistry>) -> WorkflowRunner {
        WorkflowRunner {
            workflow,
            tools,
            approval: None,
            cancel: CancellationToken::new(),
            deadline: None,
            checkpoint_path: None,
            on_step: None,
        }
    }
    pub fn with_approval(mut self, handler: ApprovalHandler) -> WorkflowRunner {
        self.approval = Some(handler);
        self
    }
    pub fn with_checkpoint(mut self, path: impl Into<PathBuf>) -> WorkflowRunner {
        self.checkpoint_path = Some(path.into());
        self
    }
    pub fn with_cancel(mut self, cancel: CancellationToken) -> WorkflowRunner {
        self.cancel = cancel;
        self
    }
    pub fn with_deadline(mut self, deadline: Option<Instant>) -> WorkflowRunner {
        self.deadline = deadline;
        self
    }
    pub fn with_observer(
        mut self,
        observer: Arc<dyn Fn(&StepLog) + Send + Sync>,
    ) -> WorkflowRunner {
        self.on_step = Some(observer);
        self
    }

    fn save_checkpoint(&self, ckpt: &Checkpoint) -> Result<()> {
        match &self.checkpoint_path {
            Some(path) => ckpt.save(path),
            None => Ok(()),
        }
    }

    /// Execute the workflow from the beginning.  `initial_vars` must be a JSON
    /// object (or `Json::Null` for an empty object).
    pub fn run(&self, initial_vars: Json) -> Result<WorkflowResult> {
        let wctx = WorkflowContext::new(initial_vars)?;
        self.drive(wctx, 0, Progress::Run)
    }

    /// Resume from `checkpoint_path` (must be configured).
    pub fn resume(&self) -> Result<WorkflowResult> {
        let path = self.checkpoint_path.as_ref().ok_or_else(|| {
            AgentError::Invalid("cannot resume: no checkpoint_path is configured".to_string())
        })?;
        let ckpt = Checkpoint::load(path)?;
        self.resume_from(&ckpt)
    }

    /// Resume from an in-memory checkpoint.
    pub fn resume_from(&self, ckpt: &Checkpoint) -> Result<WorkflowResult> {
        if !ckpt.workflow.is_empty()
            && !self.workflow.name.is_empty()
            && ckpt.workflow != self.workflow.name
        {
            return Err(AgentError::Invalid(format!(
                "checkpoint belongs to workflow '{}' but runner executes '{}'",
                ckpt.workflow, self.workflow.name
            )));
        }
        if ckpt.next_step > self.workflow.steps.len() {
            return Err(AgentError::Invalid(format!(
                "checkpoint next_step {} exceeds workflow length {}",
                ckpt.next_step,
                self.workflow.steps.len()
            )));
        }
        let wctx = WorkflowContext {
            vars: ckpt.vars.clone(),
            log: ckpt.log.clone(),
        };
        if ckpt.completed {
            return Ok(WorkflowResult {
                vars: ckpt.vars.clone(),
                log: ckpt.log.clone(),
                completed: true,
                steps_executed: 0,
            });
        }
        self.drive(wctx, ckpt.next_step, Progress::Resume(ckpt))
    }

    fn emit(&self, log: &StepLog) {
        if let Some(observer) = &self.on_step {
            observer(log);
        }
    }

    fn finalize(
        &self,
        wctx: WorkflowContext,
        ckpt: &mut Checkpoint,
        executed: usize,
    ) -> Result<WorkflowResult> {
        if let Some(schema) = &self.workflow.output_schema {
            validate_schema(schema, &wctx.vars, "$")?;
        }
        ckpt.next_step = self.workflow.steps.len();
        ckpt.completed = true;
        ckpt.vars = wctx.vars.clone();
        ckpt.log = wctx.log.clone();
        self.save_checkpoint(ckpt)?;
        Ok(WorkflowResult {
            vars: wctx.vars,
            log: wctx.log,
            completed: true,
            steps_executed: executed,
        })
    }

    fn drive(
        &self,
        mut wctx: WorkflowContext,
        start: usize,
        progress: Progress<'_>,
    ) -> Result<WorkflowResult> {
        let ctx = CallContext::with_deadline(self.cancel.clone(), self.deadline);
        let mut ckpt = match &progress {
            Progress::Run => Checkpoint {
                workflow: self.workflow.name.clone(),
                next_step: 0,
                completed: false,
                vars: wctx.vars.clone(),
                log: wctx.log.clone(),
            },
            Progress::Resume(c) => (*c).clone(),
        };
        for s in &self.workflow.steps {
            if s.name.is_empty() {
                return Err(AgentError::Invalid(
                    "workflow step has an empty name".to_string(),
                ));
            }
        }
        let ex = Executor {
            tools: &self.tools,
            approval: self.approval.as_ref(),
            ctx: &ctx,
            depth: 0,
        };
        let mut executed = 0usize;
        let total = self.workflow.steps.len();
        for idx in start..total {
            let step = &self.workflow.steps[idx];
            let res = ex.exec_step(step, &mut wctx, 1);
            let step_log = wctx.log.last().cloned().unwrap_or(StepLog {
                step: step.name.clone(),
                attempt: 1,
                ok: res.is_ok(),
                elapsed_ms: 0.0,
                error: res.as_ref().err().map(|e| e.to_string()),
            });
            self.emit(&step_log);
            match res {
                Ok(()) => {
                    executed += 1;
                    ckpt.next_step = idx + 1;
                    ckpt.vars = wctx.vars.clone();
                    ckpt.log = wctx.log.clone();
                    // Persist progress after every top-level step.  A
                    // checkpoint write failure aborts the run (otherwise the
                    // caller could not rely on resume semantics).
                    self.save_checkpoint(&ckpt)?;
                }
                Err(e) => {
                    // The checkpoint keeps the variables from before the
                    // failed top-level step (compound steps are atomic
                    // checkpoint units) but records the failed attempt in the
                    // log for operators.
                    ckpt.log = wctx.log.clone();
                    if let Some(path) = &self.checkpoint_path {
                        let _ = ckpt.save(path);
                    }
                    return Err(e);
                }
            }
        }
        self.finalize(wctx, &mut ckpt, executed)
    }
}
