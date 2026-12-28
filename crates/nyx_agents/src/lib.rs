//! Agent, tool-calling, workflow and retrieval-augmented generation (RAG)
//! infrastructure for NYXO's native AI stack.
//!
//! Everything in this crate is dependency-free (only the workspace `nyx_json`
//! and `nyx_tensor` crates).  Network access is abstracted behind
//! [`provider::HttpTransport`] so providers can be tested offline and so no
//! credentials are ever hardcoded or logged.

use std::fmt;

pub mod agent;
pub mod ann;
pub mod chunk;
pub mod data;
pub mod embed;
pub mod memory;
pub mod message;
pub mod provider;
pub mod retriever;
pub mod schema;
pub mod sse;
pub mod tools;
pub mod vector;
#[cfg(windows)]
pub mod winhttp;
pub mod workflow;

pub use message::{Message, Role, ToolCall};

#[derive(Debug, Clone, PartialEq)]
pub enum AgentError {
    Json(String),
    Io(String),
    Invalid(String),
    Provider(String),
    /// HTTP status and a redacted, truncated body excerpt.
    ProviderHttp {
        status: u16,
        message: String,
    },
    Transport(String),
    Timeout(String),
    Cancelled(String),
    ToolNotFound(String),
    PermissionDenied(String),
    ApprovalDenied(String),
    Validation(String),
    Schema(String),
    /// A transient failure that may succeed when retried.
    Transient(String),
    RetryExhausted(String),
    BudgetExceeded(String),
    NotFound(String),
    Vector(String),
}

pub type Result<T> = std::result::Result<T, AgentError>;

impl AgentError {
    /// Errors that a retry loop may sensibly retry.
    pub fn is_transient(&self) -> bool {
        match self {
            AgentError::Transient(_) | AgentError::Transport(_) | AgentError::Timeout(_) => true,
            AgentError::ProviderHttp { status, .. } => {
                *status == 408 || *status == 429 || *status >= 500
            }
            _ => false,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            AgentError::Json(_) => "json",
            AgentError::Io(_) => "io",
            AgentError::Invalid(_) => "invalid",
            AgentError::Provider(_) => "provider",
            AgentError::ProviderHttp { .. } => "provider_http",
            AgentError::Transport(_) => "transport",
            AgentError::Timeout(_) => "timeout",
            AgentError::Cancelled(_) => "cancelled",
            AgentError::ToolNotFound(_) => "tool_not_found",
            AgentError::PermissionDenied(_) => "permission_denied",
            AgentError::ApprovalDenied(_) => "approval_denied",
            AgentError::Validation(_) => "validation",
            AgentError::Schema(_) => "schema",
            AgentError::Transient(_) => "transient",
            AgentError::RetryExhausted(_) => "retry_exhausted",
            AgentError::BudgetExceeded(_) => "budget_exceeded",
            AgentError::NotFound(_) => "not_found",
            AgentError::Vector(_) => "vector",
        }
    }
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AgentError::Json(m) => write!(f, "json error: {}", m),
            AgentError::Io(m) => write!(f, "io error: {}", m),
            AgentError::Invalid(m) => write!(f, "invalid argument: {}", m),
            AgentError::Provider(m) => write!(f, "provider error: {}", m),
            AgentError::ProviderHttp { status, message } => {
                write!(f, "provider HTTP {}: {}", status, message)
            }
            AgentError::Transport(m) => write!(f, "transport error: {}", m),
            AgentError::Timeout(m) => write!(f, "timeout: {}", m),
            AgentError::Cancelled(m) => write!(f, "cancelled: {}", m),
            AgentError::ToolNotFound(m) => write!(f, "tool not found: {}", m),
            AgentError::PermissionDenied(m) => write!(f, "permission denied: {}", m),
            AgentError::ApprovalDenied(m) => write!(f, "approval denied: {}", m),
            AgentError::Validation(m) => write!(f, "validation error: {}", m),
            AgentError::Schema(m) => write!(f, "schema error: {}", m),
            AgentError::Transient(m) => write!(f, "transient error: {}", m),
            AgentError::RetryExhausted(m) => write!(f, "retry exhausted: {}", m),
            AgentError::BudgetExceeded(m) => write!(f, "budget exceeded: {}", m),
            AgentError::NotFound(m) => write!(f, "not found: {}", m),
            AgentError::Vector(m) => write!(f, "vector error: {}", m),
        }
    }
}

impl std::error::Error for AgentError {}

impl From<nyx_json::JsonError> for AgentError {
    fn from(e: nyx_json::JsonError) -> Self {
        AgentError::Json(e.to_string())
    }
}

impl From<std::io::Error> for AgentError {
    fn from(e: std::io::Error) -> Self {
        AgentError::Io(e.to_string())
    }
}

impl From<nyx_tensor::TensorError> for AgentError {
    fn from(e: nyx_tensor::TensorError) -> Self {
        AgentError::Vector(e.to_string())
    }
}
