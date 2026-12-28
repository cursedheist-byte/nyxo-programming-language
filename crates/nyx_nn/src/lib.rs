//! Neural-network building blocks, training utilities, tokenizers, transformer
//! language models and model serialization for NYXO's native AI stack.

use std::fmt;

pub mod attention;
pub mod data;
pub mod formats;
pub mod generate;
pub mod hf;
pub mod infer;
pub mod init;
pub mod layers;
pub mod losses;
pub mod optim;
pub mod quant;
pub mod tokenizer;
pub mod train;
pub mod transformer;

pub use layers::{Module, Parameter};
pub use transformer::{CausalLM, ModelConfig};

#[derive(Debug, Clone)]
pub enum NnError {
    Tensor(String),
    Autograd(String),
    Json(String),
    Io(String),
    Invalid(String),
    Shape(String),
    Format(String),
    Tokenizer(String),
    NotFound(String),
}

pub type Result<T> = std::result::Result<T, NnError>;

impl fmt::Display for NnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NnError::Tensor(m) => write!(f, "tensor error: {}", m),
            NnError::Autograd(m) => write!(f, "autograd error: {}", m),
            NnError::Json(m) => write!(f, "json error: {}", m),
            NnError::Io(m) => write!(f, "io error: {}", m),
            NnError::Invalid(m) => write!(f, "invalid argument: {}", m),
            NnError::Shape(m) => write!(f, "shape mismatch: {}", m),
            NnError::Format(m) => write!(f, "format error: {}", m),
            NnError::Tokenizer(m) => write!(f, "tokenizer error: {}", m),
            NnError::NotFound(m) => write!(f, "not found: {}", m),
        }
    }
}

impl std::error::Error for NnError {}

impl From<nyx_tensor::TensorError> for NnError {
    fn from(e: nyx_tensor::TensorError) -> Self {
        match e {
            nyx_tensor::TensorError::ShapeMismatch(m) => NnError::Shape(m),
            other => NnError::Tensor(other.to_string()),
        }
    }
}

impl From<nyx_autograd::AutogradError> for NnError {
    fn from(e: nyx_autograd::AutogradError) -> Self {
        match e {
            nyx_autograd::AutogradError::Shape(m) => NnError::Shape(m),
            nyx_autograd::AutogradError::Tensor(t) => NnError::from(t),
            other => NnError::Autograd(other.to_string()),
        }
    }
}

impl From<nyx_json::JsonError> for NnError {
    fn from(e: nyx_json::JsonError) -> Self {
        NnError::Json(e.to_string())
    }
}

impl From<std::io::Error> for NnError {
    fn from(e: std::io::Error) -> Self {
        NnError::Io(e.to_string())
    }
}
