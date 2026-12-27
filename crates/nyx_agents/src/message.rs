//! Structured chat messages and tool calls shared by providers and agents.

use nyx_json::Json;

use crate::{AgentError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }

    pub fn parse(s: &str) -> Result<Role> {
        match s {
            "system" | "developer" => Ok(Role::System),
            "user" => Ok(Role::User),
            "assistant" => Ok(Role::Assistant),
            "tool" | "function" => Ok(Role::Tool),
            other => Err(AgentError::Invalid(format!(
                "unknown message role '{}'",
                other
            ))),
        }
    }
}

/// A tool invocation requested by a model.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Json,
}

impl ToolCall {
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Json) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    /// OpenAI wire representation: `{"id": ..., "type": "function", "function": {"name": ..., "arguments": "<json string>"}}`.
    pub fn to_openai_json(&self) -> Json {
        let mut func = Json::obj();
        func.set("name", Json::str(self.name.clone()));
        func.set("arguments", Json::str(self.arguments.stringify()));
        let mut o = Json::obj();
        o.set("id", Json::str(self.id.clone()));
        o.set("type", Json::str("function"));
        o.set("function", func);
        o
    }

    /// Parse an OpenAI wire tool call.  `arguments` is a JSON-encoded string
    /// (empty/whitespace decodes to `{}`); a non-string object is also accepted.
    pub fn from_openai_json(j: &Json) -> Result<ToolCall> {
        let id = j
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Provider("tool call is missing 'id'".to_string()))?
            .to_string();
        let func = j
            .get("function")
            .ok_or_else(|| AgentError::Provider("tool call is missing 'function'".to_string()))?;
        let name = func
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                AgentError::Provider("tool call is missing 'function.name'".to_string())
            })?
            .to_string();
        let arguments = match func.get("arguments") {
            None | Some(Json::Null) => Json::obj(),
            Some(Json::Str(s)) => {
                if s.trim().is_empty() {
                    Json::obj()
                } else {
                    Json::parse(s).map_err(|e| {
                        AgentError::Provider(format!(
                            "tool call '{}' has invalid JSON arguments: {}",
                            name, e
                        ))
                    })?
                }
            }
            Some(other) => other.clone(),
        };
        Ok(ToolCall {
            id,
            name,
            arguments,
        })
    }

    /// Portable representation used for agent state and audit logs.
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("id", Json::str(self.id.clone()));
        o.set("name", Json::str(self.name.clone()));
        o.set("arguments", self.arguments.clone());
        o
    }

    pub fn from_json(j: &Json) -> Result<ToolCall> {
        let id = j
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Invalid("tool call missing 'id'".to_string()))?
            .to_string();
        let name = j
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Invalid("tool call missing 'name'".to_string()))?
            .to_string();
        let arguments = j.get("arguments").cloned().unwrap_or_else(Json::obj);
        Ok(ToolCall {
            id,
            name,
            arguments,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    /// Text content.  `None` is allowed for assistant messages that only carry
    /// tool calls and for tool results represented as structured JSON.
    pub content: Option<String>,
    /// Tool name for `Role::Tool` messages.
    pub name: Option<String>,
    /// Tool calls requested by an assistant message.
    pub tool_calls: Vec<ToolCall>,
    /// Identifier of the tool call this message answers (`Role::Tool`).
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Message {
        Message {
            role: Role::System,
            content: Some(content.into()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Message {
        Message {
            role: Role::User,
            content: Some(content.into()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Message {
        Message {
            role: Role::Assistant,
            content: Some(content.into()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant_tool_calls(content: Option<String>, tool_calls: Vec<ToolCall>) -> Message {
        Message {
            role: Role::Assistant,
            content,
            name: None,
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Message {
        Message {
            role: Role::Tool,
            content: Some(content.into()),
            name: Some(name.into()),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    pub fn text(&self) -> &str {
        self.content.as_deref().unwrap_or("")
    }

    /// OpenAI-compatible chat message JSON.
    pub fn to_openai_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("role", Json::str(self.role.as_str()));
        match self.role {
            Role::Tool => {
                if let Some(id) = &self.tool_call_id {
                    o.set("tool_call_id", Json::str(id.clone()));
                }
                if let Some(name) = &self.name {
                    o.set("name", Json::str(name.clone()));
                }
                o.set("content", Json::str(self.text().to_string()));
            }
            Role::Assistant => {
                match &self.content {
                    Some(c) => o.set("content", Json::str(c.clone())),
                    None if !self.tool_calls.is_empty() => o.set("content", Json::Null),
                    None => o.set("content", Json::str("")),
                }
                if !self.tool_calls.is_empty() {
                    o.set(
                        "tool_calls",
                        Json::Array(self.tool_calls.iter().map(|c| c.to_openai_json()).collect()),
                    );
                }
            }
            Role::System | Role::User => {
                o.set("content", Json::str(self.text().to_string()));
            }
        }
        o
    }

    /// Parse either OpenAI wire JSON (tool calls with string arguments) or the
    /// portable agent-state JSON (tool calls with structured arguments).
    pub fn from_openai_json(j: &Json) -> Result<Message> {
        let role_str = j
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Provider("message is missing 'role'".to_string()))?;
        let role = Role::parse(role_str)
            .map_err(|e| AgentError::Provider(format!("invalid message role: {}", e)))?;
        let content = match j.get("content") {
            None | Some(Json::Null) => None,
            Some(Json::Str(s)) => Some(s.clone()),
            // Some OpenAI-compatible servers return content parts; concatenate
            // text parts and ignore non-text parts.
            Some(Json::Array(parts)) => {
                let mut text = String::new();
                for p in parts {
                    match p {
                        Json::Str(s) => text.push_str(s),
                        Json::Object(_) => {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                text.push_str(t);
                            }
                        }
                        _ => {}
                    }
                }
                Some(text)
            }
            Some(other) => Some(other.stringify()),
        };
        let mut tool_calls = Vec::new();
        if let Some(Json::Array(items)) = j.get("tool_calls") {
            for item in items {
                tool_calls.push(ToolCall::from_openai_json(item)?);
            }
        }
        let name = j
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let tool_call_id = j
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        if role == Role::Tool && tool_call_id.is_none() && content.is_none() {
            return Err(AgentError::Provider(
                "tool message must carry 'tool_call_id' or 'content'".to_string(),
            ));
        }
        Ok(Message {
            role,
            content,
            name,
            tool_calls,
            tool_call_id,
        })
    }

    /// Portable representation used for agent state checkpoints.
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("role", Json::str(self.role.as_str()));
        match &self.content {
            Some(c) => o.set("content", Json::str(c.clone())),
            None => o.set("content", Json::Null),
        }
        if let Some(n) = &self.name {
            o.set("name", Json::str(n.clone()));
        }
        if let Some(id) = &self.tool_call_id {
            o.set("tool_call_id", Json::str(id.clone()));
        }
        if !self.tool_calls.is_empty() {
            o.set(
                "tool_calls",
                Json::Array(self.tool_calls.iter().map(|c| c.to_json()).collect()),
            );
        }
        o
    }

    pub fn from_json(j: &Json) -> Result<Message> {
        let role = Role::parse(
            j.get("role")
                .and_then(|v| v.as_str())
                .ok_or_else(|| AgentError::Invalid("message missing 'role'".to_string()))?,
        )?;
        let content = match j.get("content") {
            None | Some(Json::Null) => None,
            Some(Json::Str(s)) => Some(s.clone()),
            Some(other) => Some(other.stringify()),
        };
        let name = j
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let tool_call_id = j
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let mut tool_calls = Vec::new();
        if let Some(Json::Array(items)) = j.get("tool_calls") {
            for item in items {
                tool_calls.push(ToolCall::from_json(item)?);
            }
        }
        Ok(Message {
            role,
            content,
            name,
            tool_calls,
            tool_call_id,
        })
    }
}
