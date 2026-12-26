//! Tier 1: bytecode compiler, verifier and stack VM.
//!
//! Filled in by the tiered-execution work; the struct is declared here so the
//! function object can cache a compiled chunk.

use crate::value::Value;

#[derive(Clone, Debug, Default)]
pub struct Chunk {
    pub code: Vec<u8>,
    pub constants: Vec<Value>,
}
