//! Tier 3: native JIT for the numeric subset of the bytecode.
//!
//! Filled in by the tiered-execution work; the struct is declared here so the
//! function object can cache compiled native code.

pub struct JitFunction {
    pub name: String,
}
