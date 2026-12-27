//! Model-format interoperability with explicit, validated subsets.
//!
//! * [`safetensors`] — full tensor container for the dtypes NYXO supports
//!   (read/write).
//! * [`gguf`] — GGUF v3 container: string/integer/float/bool/array metadata and
//!   tensor payloads in F32, F16 and (read-only) Q8_0. Other GGML quantisation
//!   types are rejected with a clear error rather than misread.
//! * [`onnx`] — protobuf ONNX model with a validated operator subset
//!   (MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape,
//!   Transpose, Constant) and F32/F64/I64 tensors.

pub mod gguf;
pub mod onnx;
pub mod safetensors;
