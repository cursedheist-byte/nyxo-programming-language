//! NYXO Unified Intermediate Representation (UIR).
//!
//! UIR is the single typed SSA representation shared by the native AOT
//! pipeline, the tensor/AI graph optimizer and the execution engines added in
//! Mission 5 (Project Omega).  It deliberately keeps *language* values
//! (integers, BigInt, floats, strings, containers, closures, exceptions,
//! modules) and *tensor* values (dtype, shape, layout, device, ownership,
//! quantisation) in one typed module so that conversion and scheduling
//! decisions can be made across both domains.
//!
//! Modules:
//! * [`ir`]: data model and builder helpers.
//! * [`types`]: type/shape inference and validation used by the verifier and
//!   the optimizer.
//! * [`verify`]: SSA, CFG, dominance, type, shape, ownership and device rules.
//! * [`eval`]: reference semantics for scalar and tensor instructions.
//! * [`opt`]: coordinated scalar/tensor/cross-domain optimization pipeline.
//! * [`interp`]: UIR interpreter (reference execution for every supported op).
//! * [`jit`]: x86-64 SSA JIT with guards, deoptimisation and code cache.
//! * [`strategy`]: automatic execution-strategy selection (interpret/JIT/AOT).
//! * [`asm_x64`]: standalone MASM-syntax x86-64 AOT backend.

pub mod asm_x64;
pub mod eval;
pub mod interp;
pub mod ir;
pub mod jit;
pub mod opt;
pub mod strategy;
pub mod types;
pub mod verify;

use std::fmt;

pub use ir::*;
pub use opt::{optimize, OptReport};
pub use verify::{verify, verify_function};

/// Error category.  Kept coarse so callers (CLI, runtime, tests) can classify
/// failures without parsing messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// IR failed verification (SSA/CFG/type/shape/dominance/ownership/device).
    Verify,
    /// Type inference rejected an operation.
    Type,
    /// Runtime failure while interpreting a well-typed module.
    Runtime,
    /// Operation is valid IR but not implemented by a particular engine.
    Unsupported,
    /// Backend / toolchain failure.
    Backend,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UirError {
    pub kind: ErrorKind,
    pub message: String,
}

impl UirError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> UirError {
        UirError {
            kind,
            message: message.into(),
        }
    }
    pub fn verify(message: impl Into<String>) -> UirError {
        UirError::new(ErrorKind::Verify, message)
    }
    pub fn ty(message: impl Into<String>) -> UirError {
        UirError::new(ErrorKind::Type, message)
    }
    pub fn runtime(message: impl Into<String>) -> UirError {
        UirError::new(ErrorKind::Runtime, message)
    }
    pub fn unsupported(message: impl Into<String>) -> UirError {
        UirError::new(ErrorKind::Unsupported, message)
    }
    pub fn backend(message: impl Into<String>) -> UirError {
        UirError::new(ErrorKind::Backend, message)
    }
}

impl fmt::Display for UirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tag = match self.kind {
            ErrorKind::Verify => "verify error",
            ErrorKind::Type => "type error",
            ErrorKind::Runtime => "runtime error",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::Backend => "backend error",
        };
        write!(f, "{}: {}", tag, self.message)
    }
}

impl std::error::Error for UirError {}

pub type Result<T> = std::result::Result<T, UirError>;

/// Convert an `nyx_tensor` error into a UIR runtime error.
pub(crate) fn terr(e: nyx_tensor::TensorError) -> UirError {
    UirError::runtime(e.to_string())
}
