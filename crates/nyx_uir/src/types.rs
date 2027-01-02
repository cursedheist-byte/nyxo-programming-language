//! Unified type system and type/shape inference for UIR.

use std::fmt;

use nyx_tensor::{promote_dtype, DType};

use crate::ir::{Function, Inst, Module, ValueId};
use crate::{Result, UirError};

/// Execution device tracked by the unified type system.  `nyx_tensor` only
/// distinguishes CPU and CUDA; OpenCL is tracked here as a scheduling target
/// and materialised through the `nyx_aig` OpenCL engine where available.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UDevice {
    Cpu,
    Cuda(u32),
    OpenCl(u32),
}

impl UDevice {
    pub fn name(self) -> String {
        match self {
            UDevice::Cpu => "cpu".to_string(),
            UDevice::Cuda(i) => format!("cuda:{}", i),
            UDevice::OpenCl(i) => format!("opencl:{}", i),
        }
    }
    pub fn parse(s: &str) -> Option<UDevice> {
        let s = s.to_ascii_lowercase();
        if s == "cpu" {
            Some(UDevice::Cpu)
        } else if let Some(r) = s.strip_prefix("cuda") {
            let idx = r.strip_prefix(':').unwrap_or("0").parse().ok()?;
            Some(UDevice::Cuda(idx))
        } else if let Some(r) = s.strip_prefix("opencl") {
            let idx = r.strip_prefix(':').unwrap_or("0").parse().ok()?;
            Some(UDevice::OpenCl(idx))
        } else {
            None
        }
    }
    pub fn is_cpu(self) -> bool {
        matches!(self, UDevice::Cpu)
    }
}

impl fmt::Display for UDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

pub fn udevice_from_tensor(d: nyx_tensor::Device) -> UDevice {
    match d {
        nyx_tensor::Device::Cpu => UDevice::Cpu,
        nyx_tensor::Device::Cuda(i) => UDevice::Cuda(i as u32),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorLayout {
    pub strides: Vec<usize>,
    pub offset: usize,
}

impl TensorLayout {
    pub fn contiguous(shape: &[usize]) -> TensorLayout {
        TensorLayout {
            strides: nyx_tensor::contiguous_strides(shape),
            offset: 0,
        }
    }
}

/// Storage ownership of a tensor SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ownership {
    /// Freshly allocated buffer owned by this value.
    Owned,
    /// Strided view sharing a basis buffer; never freed directly.
    View,
    /// Caller-owned parameter / borrowed handle.  Never freed.
    Borrowed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantScheme {
    PerTensor,
    PerChannel,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuantSpec {
    pub bits: u8,
    pub scheme: QuantScheme,
    pub scale: f64,
    pub zero_point: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorTy {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub layout: TensorLayout,
    pub device: UDevice,
    pub ownership: Ownership,
    pub quant: Option<QuantSpec>,
}

impl TensorTy {
    pub fn owned(dtype: DType, shape: Vec<usize>, device: UDevice) -> TensorTy {
        let layout = TensorLayout::contiguous(&shape);
        TensorTy {
            dtype,
            shape,
            layout,
            device,
            ownership: Ownership::Owned,
            quant: None,
        }
    }
    pub fn param(dtype: DType, shape: Vec<usize>, device: UDevice) -> TensorTy {
        let mut t = TensorTy::owned(dtype, shape, device);
        t.ownership = Ownership::Borrowed;
        t
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn byte_size(&self) -> usize {
        self.numel().saturating_mul(self.dtype.itemsize())
    }
    pub fn is_quantized(&self) -> bool {
        self.quant.is_some()
    }
    pub fn with_contiguous_owned(&self, dtype: DType, shape: Vec<usize>) -> TensorTy {
        TensorTy::owned(dtype, shape, self.device)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FuncSig {
    pub params: Vec<Ty>,
    pub ret: Box<Ty>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    None,
    Bool,
    Int,
    BigInt,
    Float32,
    Float64,
    Complex,
    Str,
    Bytes,
    List(Box<Ty>),
    Tuple(Vec<Ty>),
    Dict(Box<Ty>, Box<Ty>),
    Set(Box<Ty>),
    Object(String),
    Function(FuncSig),
    Closure(FuncSig),
    Exception,
    Module(String),
    Tensor(TensorTy),
    Any,
}

impl Ty {
    pub fn is_scalar(&self) -> bool {
        matches!(
            self,
            Ty::None | Ty::Bool | Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64 | Ty::Str
        )
    }
    pub fn is_numeric(&self) -> bool {
        matches!(
            self,
            Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64 | Ty::Complex
        )
    }
    pub fn is_int(&self) -> bool {
        matches!(self, Ty::Int | Ty::BigInt)
    }
    pub fn is_float(&self) -> bool {
        matches!(self, Ty::Float32 | Ty::Float64)
    }
    pub fn tensor(&self) -> Option<&TensorTy> {
        match self {
            Ty::Tensor(t) => Some(t),
            _ => None,
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::None => write!(f, "None"),
            Ty::Bool => write!(f, "bool"),
            Ty::Int => write!(f, "int"),
            Ty::BigInt => write!(f, "bigint"),
            Ty::Float32 => write!(f, "float32"),
            Ty::Float64 => write!(f, "float64"),
            Ty::Complex => write!(f, "complex"),
            Ty::Str => write!(f, "str"),
            Ty::Bytes => write!(f, "bytes"),
            Ty::List(t) => write!(f, "list[{}]", t),
            Ty::Tuple(ts) => {
                write!(f, "(")?;
                for (i, t) in ts.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", t)?;
                }
                write!(f, ")")
            }
            Ty::Dict(k, v) => write!(f, "dict[{}, {}]", k, v),
            Ty::Set(t) => write!(f, "set[{}]", t),
            Ty::Object(c) => write!(f, "object[{}]", c),
            Ty::Function(s) => write!(f, "fn{} -> {}", s.params.len(), s.ret),
            Ty::Closure(s) => write!(f, "closure{} -> {}", s.params.len(), s.ret),
            Ty::Exception => write!(f, "exception"),
            Ty::Module(m) => write!(f, "module[{}]", m),
            Ty::Tensor(t) => {
                let q = if t.quant.is_some() { " quant" } else { "" };
                let own = match t.ownership {
                    Ownership::Owned => "owned",
                    Ownership::View => "view",
                    Ownership::Borrowed => "borrowed",
                };
                write!(
                    f,
                    "tensor<{}:{:?}:{}:{}{}>",
                    t.dtype.name(),
                    t.shape,
                    t.device,
                    own,
                    q
                )
            }
            Ty::Any => write!(f, "Any"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Shl,
    Shr,
    BitAnd,
    BitOr,
    BitXor,
}

impl BinOp {
    pub fn name(self) -> &'static str {
        match self {
            BinOp::Add => "add",
            BinOp::Sub => "sub",
            BinOp::Mul => "mul",
            BinOp::Div => "div",
            BinOp::FloorDiv => "floordiv",
            BinOp::Mod => "mod",
            BinOp::Pow => "pow",
            BinOp::Shl => "shl",
            BinOp::Shr => "shr",
            BinOp::BitAnd => "and",
            BinOp::BitOr => "or",
            BinOp::BitXor => "xor",
        }
    }
    pub fn is_bitwise(self) -> bool {
        matches!(
            self,
            BinOp::Shl | BinOp::Shr | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
        )
    }
    pub fn may_trap(self) -> bool {
        matches!(self, BinOp::Div | BinOp::FloorDiv | BinOp::Mod | BinOp::Pow)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Pos,
    Not,
    Invert,
}

impl UnOp {
    pub fn name(self) -> &'static str {
        match self {
            UnOp::Neg => "neg",
            UnOp::Pos => "pos",
            UnOp::Not => "not",
            UnOp::Invert => "invert",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    NotEq,
    Lt,
    LtE,
    Gt,
    GtE,
}

impl CmpOp {
    pub fn name(self) -> &'static str {
        match self {
            CmpOp::Eq => "eq",
            CmpOp::NotEq => "ne",
            CmpOp::Lt => "lt",
            CmpOp::LtE => "le",
            CmpOp::Gt => "gt",
            CmpOp::GtE => "ge",
        }
    }
    pub fn is_ordering(self) -> bool {
        !matches!(self, CmpOp::Eq | CmpOp::NotEq)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Builtin {
    Print,
    Len,
    ToStr,
    Abs,
    Min,
    Max,
    Sqrt,
    RangeCond,
    Assert,
}

impl Builtin {
    pub fn name(self) -> &'static str {
        match self {
            Builtin::Print => "print",
            Builtin::Len => "len",
            Builtin::ToStr => "str",
            Builtin::Abs => "abs",
            Builtin::Min => "min",
            Builtin::Max => "max",
            Builtin::Sqrt => "sqrt",
            Builtin::RangeCond => "range_cond",
            Builtin::Assert => "assert",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
}

impl TensorBinOp {
    pub fn name(self) -> &'static str {
        match self {
            TensorBinOp::Add => "add",
            TensorBinOp::Sub => "sub",
            TensorBinOp::Mul => "mul",
            TensorBinOp::Div => "div",
            TensorBinOp::Pow => "pow",
            TensorBinOp::Max => "max",
            TensorBinOp::Min => "min",
        }
    }
    pub fn to_tensor(self) -> nyx_tensor::BinaryOp {
        match self {
            TensorBinOp::Add => nyx_tensor::BinaryOp::Add,
            TensorBinOp::Sub => nyx_tensor::BinaryOp::Sub,
            TensorBinOp::Mul => nyx_tensor::BinaryOp::Mul,
            TensorBinOp::Div => nyx_tensor::BinaryOp::Div,
            TensorBinOp::Pow => nyx_tensor::BinaryOp::Pow,
            TensorBinOp::Max => nyx_tensor::BinaryOp::Max,
            TensorBinOp::Min => nyx_tensor::BinaryOp::Min,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorUnaryOp {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Tanh,
    Sigmoid,
    Relu,
    Gelu,
    Silu,
}

impl TensorUnaryOp {
    pub fn name(self) -> &'static str {
        match self {
            TensorUnaryOp::Neg => "neg",
            TensorUnaryOp::Abs => "abs",
            TensorUnaryOp::Sqrt => "sqrt",
            TensorUnaryOp::Exp => "exp",
            TensorUnaryOp::Log => "log",
            TensorUnaryOp::Tanh => "tanh",
            TensorUnaryOp::Sigmoid => "sigmoid",
            TensorUnaryOp::Relu => "relu",
            TensorUnaryOp::Gelu => "gelu",
            TensorUnaryOp::Silu => "silu",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorScalarOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

impl TensorScalarOp {
    pub fn name(self) -> &'static str {
        match self {
            TensorScalarOp::Add => "add",
            TensorScalarOp::Sub => "sub",
            TensorScalarOp::Mul => "mul",
            TensorScalarOp::Div => "div",
            TensorScalarOp::Pow => "pow",
        }
    }
    pub fn to_tensor(self) -> nyx_tensor::BinaryOp {
        match self {
            TensorScalarOp::Add => nyx_tensor::BinaryOp::Add,
            TensorScalarOp::Sub => nyx_tensor::BinaryOp::Sub,
            TensorScalarOp::Mul => nyx_tensor::BinaryOp::Mul,
            TensorScalarOp::Div => nyx_tensor::BinaryOp::Div,
            TensorScalarOp::Pow => nyx_tensor::BinaryOp::Pow,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

impl ReduceOp {
    pub fn name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "sum",
            ReduceOp::Mean => "mean",
            ReduceOp::Max => "max",
            ReduceOp::Min => "min",
        }
    }
}

/// Scalar constant payload.  `Float32` keeps its precision rather than being
/// widened silently.
#[derive(Clone, Debug, PartialEq)]
pub enum Const {
    None,
    Bool(bool),
    Int(i64),
    BigInt(String),
    Float32(f32),
    Float64(f64),
    Complex(f64, f64),
    Str(String),
    Bytes(Vec<u8>),
}

impl Const {
    pub fn ty(&self) -> Ty {
        match self {
            Const::None => Ty::None,
            Const::Bool(_) => Ty::Bool,
            Const::Int(_) => Ty::Int,
            Const::BigInt(_) => Ty::BigInt,
            Const::Float32(_) => Ty::Float32,
            Const::Float64(_) => Ty::Float64,
            Const::Complex(_, _) => Ty::Complex,
            Const::Str(_) => Ty::Str,
            Const::Bytes(_) => Ty::Bytes,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Const::Int(i) => Some(*i as f64),
            Const::Float32(x) => Some(*x as f64),
            Const::Float64(x) => Some(*x),
            Const::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Const::Int(i) => Some(*i),
            Const::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }
    pub fn truthy(&self) -> Option<bool> {
        Some(match self {
            Const::None => false,
            Const::Bool(b) => *b,
            Const::Int(i) => *i != 0,
            Const::BigInt(s) => s.trim_start_matches('-').trim_start_matches('0') != "",
            Const::Float32(x) => *x != 0.0,
            Const::Float64(x) => *x != 0.0,
            Const::Complex(r, i) => *r != 0.0 || *i != 0.0,
            Const::Str(s) => !s.is_empty(),
            Const::Bytes(b) => !b.is_empty(),
        })
    }
}

impl fmt::Display for Const {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Const::None => write!(f, "None"),
            Const::Bool(b) => write!(f, "{}", if *b { "True" } else { "False" }),
            Const::Int(i) => write!(f, "{}", i),
            Const::BigInt(s) => write!(f, "{}", s),
            Const::Float32(x) => write!(f, "{:?}f32", x),
            Const::Float64(x) => write!(f, "{:?}", x),
            Const::Complex(r, i) => write!(f, "{}+{}j", r, i),
            Const::Str(s) => write!(f, "{:?}", s),
            Const::Bytes(b) => write!(f, "bytes[{}]", b.len()),
        }
    }
}

/// Fused elementwise expression.  Leaf inputs are broadcast to the fused
/// node's output shape.
///
/// Evaluation has two precisely documented numeric cases:
///
/// * **All-F32:** when every operand tensor is `F32`, the output dtype is
///   `F32`, and the expression contains no [`ElemExpr::Const`], each operation
///   runs in F32 with the same per-operation kernels and scalar tail twins as
///   the corresponding unfused `nyx_tensor` F32 operator.  The result is
///   bit-identical to the unfused F32 tensor chain (intermediates round to F32
///   after every operation, exactly as the unfused chain materialises them).
/// * **All other cases:** F64 operands/results, mixed dtypes, or any
///   expression containing [`ElemExpr::Const`] (the optimizer never emits
///   embedded constants, but hand-built modules may) evaluates every
///   operation in F64 and rounds once to the output dtype.
///
/// The scalar helpers below (`ElemExpr::eval`, `apply_elem_*`) are the F64
/// scalar reference definitions used by tests and tree fallbacks; they do not
/// model the per-op F32 rounding case.
#[derive(Clone, Debug, PartialEq)]
pub enum ElemExpr {
    Input(u32),
    Const(f64),
    Bin(TensorBinOp, Box<ElemExpr>, Box<ElemExpr>),
    Unary(TensorUnaryOp, Box<ElemExpr>),
    Scalar(TensorScalarOp, f64, Box<ElemExpr>),
    Clamp(Box<ElemExpr>, f64, f64),
}

impl ElemExpr {
    pub fn op_count(&self) -> usize {
        match self {
            ElemExpr::Input(_) | ElemExpr::Const(_) => 0,
            ElemExpr::Bin(_, a, b) => 1 + a.op_count() + b.op_count(),
            ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clamp(a, _, _) => {
                1 + a.op_count()
            }
        }
    }
    pub fn validate_inputs(&self, n_inputs: usize) -> Result<()> {
        match self {
            ElemExpr::Input(i) => {
                if (*i as usize) < n_inputs {
                    Ok(())
                } else {
                    Err(UirError::ty(format!(
                        "fused expression references input {} but node has {} input(s)",
                        i, n_inputs
                    )))
                }
            }
            ElemExpr::Const(_) => Ok(()),
            ElemExpr::Bin(_, a, b) => {
                a.validate_inputs(n_inputs)?;
                b.validate_inputs(n_inputs)
            }
            ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clamp(a, _, _) => {
                a.validate_inputs(n_inputs)
            }
        }
    }
    pub fn used_inputs(&self, out: &mut Vec<u32>) {
        match self {
            ElemExpr::Input(i) => {
                if !out.contains(i) {
                    out.push(*i);
                }
            }
            ElemExpr::Const(_) => {}
            ElemExpr::Bin(_, a, b) => {
                a.used_inputs(out);
                b.used_inputs(out);
            }
            ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clamp(a, _, _) => {
                a.used_inputs(out)
            }
        }
    }
    pub fn dtype(&self, dtypes: &[DType]) -> DType {
        match self {
            ElemExpr::Input(i) => dtypes.get(*i as usize).copied().unwrap_or(DType::F64),
            ElemExpr::Const(_) => DType::F64,
            ElemExpr::Bin(op, a, b) => {
                let da = a.dtype(dtypes);
                let db = b.dtype(dtypes);
                match op {
                    TensorBinOp::Div | TensorBinOp::Pow if !da.is_float() && !db.is_float() => {
                        DType::F64
                    }
                    _ => promote_dtype(da, db),
                }
            }
            ElemExpr::Unary(op, a) => unary_dtype(*op, a.dtype(dtypes)),
            ElemExpr::Scalar(op, _, a) => scalar_dtype(*op, a.dtype(dtypes)),
            ElemExpr::Clamp(a, _, _) => a.dtype(dtypes),
        }
    }
    pub fn eval(&self, args: &[Vec<f64>], offsets: &[usize]) -> f64 {
        match self {
            ElemExpr::Input(i) => args[*i as usize][offsets[*i as usize]],
            ElemExpr::Const(v) => *v,
            ElemExpr::Bin(op, a, b) => {
                apply_elem_bin(*op, a.eval(args, offsets), b.eval(args, offsets))
            }
            ElemExpr::Unary(op, a) => apply_elem_unary(*op, a.eval(args, offsets)),
            ElemExpr::Scalar(op, s, a) => apply_elem_scalar(op, a.eval(args, offsets), *s),
            ElemExpr::Clamp(a, lo, hi) => a.eval(args, offsets).max(*lo).min(*hi),
        }
    }
}

#[inline]
pub fn stable_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn apply_elem_unary(op: TensorUnaryOp, x: f64) -> f64 {
    match op {
        TensorUnaryOp::Neg => -x,
        TensorUnaryOp::Abs => x.abs(),
        TensorUnaryOp::Sqrt => x.sqrt(),
        TensorUnaryOp::Exp => x.exp(),
        TensorUnaryOp::Log => x.ln(),
        TensorUnaryOp::Tanh => x.tanh(),
        TensorUnaryOp::Sigmoid => stable_sigmoid(x),
        TensorUnaryOp::Relu => {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        TensorUnaryOp::Gelu => {
            0.5 * x * (1.0 + nyx_tensor::erf_approx(x / std::f64::consts::SQRT_2))
        }
        TensorUnaryOp::Silu => x * stable_sigmoid(x),
    }
}

#[inline]
pub fn apply_elem_bin(op: TensorBinOp, x: f64, y: f64) -> f64 {
    match op {
        TensorBinOp::Add => x + y,
        TensorBinOp::Sub => x - y,
        TensorBinOp::Mul => x * y,
        TensorBinOp::Div => x / y,
        TensorBinOp::Pow => x.powf(y),
        TensorBinOp::Max => x.max(y),
        TensorBinOp::Min => x.min(y),
    }
}

#[inline]
pub fn apply_elem_scalar(op: &TensorScalarOp, x: f64, s: f64) -> f64 {
    match op {
        TensorScalarOp::Add => x + s,
        TensorScalarOp::Sub => x - s,
        TensorScalarOp::Mul => x * s,
        TensorScalarOp::Div => x / s,
        TensorScalarOp::Pow => x.powf(s),
    }
}

// ---------------------------------------------------------------------------
// Dtype helpers mirrored from nyx_aig / nyx_tensor semantics
// ---------------------------------------------------------------------------

pub fn unary_dtype(op: TensorUnaryOp, d: DType) -> DType {
    match op {
        TensorUnaryOp::Neg
        | TensorUnaryOp::Abs
        | TensorUnaryOp::Relu
        | TensorUnaryOp::Exp
        | TensorUnaryOp::Log => d,
        TensorUnaryOp::Sqrt => {
            if d.is_float() {
                d
            } else {
                DType::F64
            }
        }
        TensorUnaryOp::Tanh
        | TensorUnaryOp::Sigmoid
        | TensorUnaryOp::Gelu
        | TensorUnaryOp::Silu => {
            if d.is_float() {
                d
            } else {
                DType::F32
            }
        }
    }
}

pub fn scalar_dtype(op: TensorScalarOp, d: DType) -> DType {
    if d.is_float() {
        d
    } else if op == TensorScalarOp::Div {
        DType::F64
    } else {
        d
    }
}

pub fn scalar_from_dtype(d: DType) -> Ty {
    match d {
        DType::F16 | DType::BF16 | DType::F32 | DType::F64 => Ty::Float64,
        DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::U8 | DType::U32 => Ty::Int,
        DType::Bool => Ty::Bool,
    }
}

/// Infer the matmul result shape and dtype shared by `MatMul` and
/// `MatMulBias`.
fn infer_matmul_shape_dtype(a: &TensorTy, b: &TensorTy, what: &str) -> Result<(Vec<usize>, DType)> {
    if a.shape.is_empty() || b.shape.is_empty() {
        return Err(UirError::ty(format!(
            "{what} requires at least 1-D operands"
        )));
    }
    let a_nd = a.shape.len();
    let b_nd = b.shape.len();
    let k = a.shape[a_nd - 1];
    let kb = if b_nd == 1 {
        b.shape[0]
    } else {
        b.shape[b_nd - 2]
    };
    if k != kb {
        return Err(UirError::ty(format!(
            "{what} inner dimension mismatch: {:?} vs {:?}",
            a.shape, b.shape
        )));
    }
    let a_batch: &[usize] = if a_nd <= 2 { &[] } else { &a.shape[..a_nd - 2] };
    let b_batch: &[usize] = if b_nd <= 2 { &[] } else { &b.shape[..b_nd - 2] };
    let mut out =
        nyx_tensor::broadcast_shape(a_batch, b_batch).map_err(|e| UirError::ty(e.to_string()))?;
    if a_nd != 1 {
        out.push(a.shape[a_nd - 2]);
    }
    if b_nd != 1 {
        out.push(b.shape[b_nd - 1]);
    }
    let p = promote_dtype(a.dtype, b.dtype);
    let dtype = if p == DType::Bool { DType::I64 } else { p };
    Ok((out, dtype))
}

pub fn broadcast_many(shapes: &[Vec<usize>]) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::new();
    for s in shapes {
        out = nyx_tensor::broadcast_shape(&out, s).map_err(|e| UirError::ty(e.to_string()))?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

fn vty(func: &Function, v: ValueId) -> Result<&Ty> {
    func.values
        .get(v as usize)
        .map(|x| &x.ty)
        .ok_or_else(|| UirError::ty(format!("operand v{} does not exist", v)))
}

fn expect_tensor<'a>(func: &'a Function, v: ValueId, what: &str) -> Result<&'a TensorTy> {
    match vty(func, v)? {
        Ty::Tensor(t) => Ok(t),
        other => Err(UirError::ty(format!(
            "{} expects a tensor operand, got {} for v{}",
            what, other, v
        ))),
    }
}

fn expect_unquantized(t: &TensorTy, what: &str) -> Result<()> {
    if t.is_quantized() {
        Err(UirError::ty(format!(
            "{} requires a non-quantized tensor; insert Dequantize first",
            what
        )))
    } else {
        Ok(())
    }
}

fn expect_same_device(a: &TensorTy, b: &TensorTy, what: &str) -> Result<()> {
    if a.device != b.device {
        Err(UirError::ty(format!(
            "{} operands live on different devices ({} vs {}); insert DeviceTransfer",
            what, a.device, b.device
        )))
    } else {
        Ok(())
    }
}

fn check_tail(name: &str, shape: &[usize], normalized: &[usize]) -> Result<usize> {
    if normalized.is_empty() || normalized.len() > shape.len() {
        return Err(UirError::ty(format!(
            "{} normalized_shape {:?} is incompatible with input shape {:?}",
            name, normalized, shape
        )));
    }
    let lead = shape.len() - normalized.len();
    if shape[lead..] != *normalized {
        return Err(UirError::ty(format!(
            "{} input tail {:?} does not match normalized_shape {:?}",
            name,
            &shape[lead..],
            normalized
        )));
    }
    Ok(normalized.iter().product())
}

/// Infer and check the result type of `inst` in `func` inside `module`.
/// Every type, shape, dtype, device and ownership rule lives here so the
/// verifier and the optimizer share exactly one source of truth.
pub fn infer_inst_type(module: &Module, func: &Function, inst: &Inst) -> Result<Ty> {
    match inst {
        Inst::Param(i, _) => func
            .params
            .get(*i as usize)
            .map(|v| vty(func, *v).cloned())
            .ok_or_else(|| UirError::ty(format!("Param({}) has no matching parameter slot", i)))?,
        Inst::Const(c) => Ok(c.ty()),
        Inst::Copy(v) => Ok(vty(func, *v)?.clone()),
        Inst::Cast { value, to } => {
            let from = vty(func, *value)?;
            let allowed = |t: &Ty| {
                matches!(
                    t,
                    Ty::Bool | Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64
                )
            };
            if !allowed(from) || !allowed(to) {
                return Err(UirError::ty(format!(
                    "invalid cast from {} to {} (only numeric/bool scalar casts are allowed)",
                    from, to
                )));
            }
            Ok(to.clone())
        }
        Inst::Bin { op, lhs, rhs } => {
            let a = vty(func, *lhs)?;
            let b = vty(func, *rhs)?;
            if a != b {
                return Err(UirError::ty(format!(
                    "binary '{}' operand types differ: {} vs {} (insert Cast)",
                    op.name(),
                    a,
                    b
                )));
            }
            match (op, a) {
                (BinOp::Add, Ty::Str | Ty::List(_) | Ty::Tuple(_)) => Ok(a.clone()),
                (_op, Ty::BigInt) => Ok(a.clone()),
                (op, Ty::Int) | (op, Ty::Float32) | (op, Ty::Float64) => {
                    if op.is_bitwise() && !matches!(a, Ty::Int) {
                        Err(UirError::ty(format!(
                            "bitwise '{}' requires int operands, got {}",
                            op.name(),
                            a
                        )))
                    } else {
                        Ok(a.clone())
                    }
                }
                _ => Err(UirError::ty(format!(
                    "binary '{}' is not defined for {}",
                    op.name(),
                    a
                ))),
            }
        }
        Inst::Un { op, value } => {
            let t = vty(func, *value)?;
            let ok = match op {
                UnOp::Neg | UnOp::Pos => {
                    matches!(t, Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64)
                }
                UnOp::Not => matches!(t, Ty::Bool),
                UnOp::Invert => matches!(t, Ty::Int | Ty::BigInt),
            };
            if ok {
                Ok(t.clone())
            } else {
                Err(UirError::ty(format!(
                    "unary '{}' is not defined for {}",
                    op.name(),
                    t
                )))
            }
        }
        Inst::Cmp { op, lhs, rhs } => {
            let a = vty(func, *lhs)?;
            let b = vty(func, *rhs)?;
            if a != b {
                return Err(UirError::ty(format!(
                    "comparison '{}' operand types differ: {} vs {}",
                    op.name(),
                    a,
                    b
                )));
            }
            if op.is_ordering() {
                let ord_ok = matches!(
                    a,
                    Ty::Int | Ty::Float32 | Ty::Float64 | Ty::Str | Ty::Bytes | Ty::BigInt
                );
                if !ord_ok {
                    return Err(UirError::ty(format!(
                        "ordered comparison '{}' is not defined for {}",
                        op.name(),
                        a
                    )));
                }
            }
            Ok(Ty::Bool)
        }
        Inst::Phi(incoming) => {
            if incoming.is_empty() {
                return Err(UirError::ty("phi needs at least one incoming value"));
            }
            let first = vty(func, incoming[0].1)?;
            for (_, v) in &incoming[1..] {
                let t = vty(func, *v)?;
                if t != first {
                    return Err(UirError::ty(format!(
                        "phi incoming values have inconsistent types {} and {}",
                        first, t
                    )));
                }
            }
            Ok(first.clone())
        }
        Inst::Call { callee, args } => {
            let idx = module
                .func_index(callee)
                .ok_or_else(|| UirError::ty(format!("call to undefined function '{}'", callee)))?;
            let sig = module.signature(idx)?;
            check_args(func, args, &sig.params, &format!("call to '{}'", callee))?;
            Ok((*sig.ret).clone())
        }
        Inst::CallValue { callee, args } => {
            let sig = match vty(func, *callee)? {
                Ty::Function(s) | Ty::Closure(s) => s.clone(),
                other => {
                    return Err(UirError::ty(format!(
                        "CallValue target has non-callable type {}",
                        other
                    )))
                }
            };
            check_args(func, args, &sig.params, "indirect call")?;
            Ok((*sig.ret).clone())
        }
        Inst::Builtin { op, args } => infer_builtin(func, *op, args),
        Inst::MakeList(elems) => {
            let elem = unify_elems(func, elems, "list")?;
            Ok(Ty::List(Box::new(elem)))
        }
        Inst::MakeTuple(elems) => {
            let mut ts = Vec::with_capacity(elems.len());
            for v in elems {
                ts.push(vty(func, *v)?.clone());
            }
            Ok(Ty::Tuple(ts))
        }
        Inst::MakeDict(pairs) => {
            let mut k: Option<Ty> = None;
            let mut val: Option<Ty> = None;
            for (kv, vv) in pairs {
                let kt = vty(func, *kv)?.clone();
                let vt = vty(func, *vv)?.clone();
                if let Some(prev) = &k {
                    if *prev != kt {
                        return Err(UirError::ty("dict keys have inconsistent types"));
                    }
                } else {
                    k = Some(kt);
                }
                if let Some(prev) = &val {
                    if *prev != vt {
                        return Err(UirError::ty("dict values have inconsistent types"));
                    }
                } else {
                    val = Some(vt);
                }
            }
            Ok(Ty::Dict(
                Box::new(k.unwrap_or(Ty::Any)),
                Box::new(val.unwrap_or(Ty::Any)),
            ))
        }
        Inst::MakeSet(elems) => {
            let elem = unify_elems(func, elems, "set")?;
            Ok(Ty::Set(Box::new(elem)))
        }
        Inst::MakeClosure { func: name, .. } => {
            let idx = module.func_index(name).ok_or_else(|| {
                UirError::ty(format!(
                    "MakeClosure references undefined function '{}'",
                    name
                ))
            })?;
            Ok(Ty::Closure(module.signature(idx)?))
        }
        Inst::MakeObject { class, .. } => Ok(Ty::Object(class.clone())),
        Inst::GetAttr { obj, .. } => {
            let _ = vty(func, *obj)?;
            Ok(Ty::Any)
        }
        Inst::SetAttr { obj, value, .. } => {
            let _ = vty(func, *obj)?;
            let _ = vty(func, *value)?;
            Ok(Ty::None)
        }
        Inst::GetItem { obj, key } => {
            let o = vty(func, *obj)?;
            let k = vty(func, *key)?;
            match o {
                Ty::List(t) => {
                    require_ty(k, &Ty::Int, "list index")?;
                    Ok((**t).clone())
                }
                Ty::Tuple(_ts) => {
                    require_ty(k, &Ty::Int, "tuple index")?;
                    Ok(Ty::Any)
                }
                Ty::Str => {
                    require_ty(k, &Ty::Int, "str index")?;
                    Ok(Ty::Str)
                }
                Ty::Bytes => {
                    require_ty(k, &Ty::Int, "bytes index")?;
                    Ok(Ty::Int)
                }
                Ty::Dict(kt, vt) => {
                    if **kt != Ty::Any && **kt != *k {
                        return Err(UirError::ty(format!(
                            "dict key type {} does not match index type {}",
                            kt, k
                        )));
                    }
                    Ok((**vt).clone())
                }
                other => Err(UirError::ty(format!(
                    "cannot index value of type {}",
                    other
                ))),
            }
        }
        Inst::SetItem { obj, key, value } => {
            let o = vty(func, *obj)?;
            let k = vty(func, *key)?;
            let v = vty(func, *value)?;
            match o {
                Ty::List(t) => {
                    require_ty(k, &Ty::Int, "list index")?;
                    if **t != Ty::Any && **t != *v {
                        return Err(UirError::ty(format!("cannot store {} into list[{}]", v, t)));
                    }
                }
                Ty::Dict(kt, vt) => {
                    if **kt != Ty::Any && **kt != *k {
                        return Err(UirError::ty("dict key type mismatch"));
                    }
                    if **vt != Ty::Any && **vt != *v {
                        return Err(UirError::ty("dict value type mismatch"));
                    }
                }
                other => {
                    return Err(UirError::ty(format!(
                        "item assignment is not defined for {}",
                        other
                    )))
                }
            }
            Ok(Ty::None)
        }
        Inst::Free(value) => {
            let t = expect_tensor(func, *value, "free")?;
            if t.ownership != Ownership::Owned {
                return Err(UirError::ty(format!(
                    "Free requires an owned tensor, v{} is {:?}",
                    value, t.ownership
                )));
            }
            Ok(Ty::None)
        }
        Inst::TensorConst(t) => {
            let tt = TensorTy {
                dtype: t.dtype(),
                shape: t.shape().to_vec(),
                layout: TensorLayout {
                    strides: t.strides().to_vec(),
                    offset: t.storage_offset(),
                },
                device: udevice_from_tensor(t.device()),
                ownership: Ownership::Owned,
                quant: None,
            };
            Ok(Ty::Tensor(tt))
        }
        Inst::Splat {
            value,
            dtype,
            shape,
        } => {
            let vt = vty(func, *value)?;
            if !matches!(
                vt,
                Ty::Int | Ty::Bool | Ty::Float32 | Ty::Float64 | Ty::BigInt
            ) {
                return Err(UirError::ty(format!(
                    "Splat scalar must be numeric or bool, got {}",
                    vt
                )));
            }
            Ok(Ty::Tensor(TensorTy::owned(
                *dtype,
                shape.clone(),
                UDevice::Cpu,
            )))
        }
        Inst::MakeTensor {
            dtype,
            shape,
            elems,
        } => {
            let want: usize = shape.iter().product();
            if elems.len() != want {
                return Err(UirError::ty(format!(
                    "MakeTensor shape {:?} needs {} elements, got {}",
                    shape,
                    want,
                    elems.len()
                )));
            }
            for v in elems {
                let t = vty(func, *v)?;
                if !matches!(t, Ty::Int | Ty::Bool | Ty::Float32 | Ty::Float64) {
                    return Err(UirError::ty(format!(
                        "MakeTensor elements must be scalar numeric, got {}",
                        t
                    )));
                }
            }
            Ok(Ty::Tensor(TensorTy::owned(
                *dtype,
                shape.clone(),
                UDevice::Cpu,
            )))
        }
        Inst::TensorToScalar { value } => {
            let t = expect_tensor(func, *value, "TensorToScalar")?;
            if t.numel() != 1 {
                return Err(UirError::ty(format!(
                    "TensorToScalar requires a 1-element tensor, got shape {:?}",
                    t.shape
                )));
            }
            expect_unquantized(t, "TensorToScalar")?;
            Ok(scalar_from_dtype(t.dtype))
        }
        Inst::TensorBin { op, lhs, rhs } => {
            let a = expect_tensor(func, *lhs, "TensorBin")?;
            let b = expect_tensor(func, *rhs, "TensorBin")?;
            expect_same_device(a, b, "TensorBin")?;
            expect_unquantized(a, "TensorBin")?;
            expect_unquantized(b, "TensorBin")?;
            let shape = nyx_tensor::broadcast_shape(&a.shape, &b.shape)
                .map_err(|e| UirError::ty(e.to_string()))?;
            let dtype = match op {
                TensorBinOp::Div | TensorBinOp::Pow
                    if !a.dtype.is_float() && !b.dtype.is_float() =>
                {
                    DType::F64
                }
                _ => promote_dtype(a.dtype, b.dtype),
            };
            Ok(Ty::Tensor(TensorTy::owned(dtype, shape, a.device)))
        }
        Inst::TensorUnary { op, value } => {
            let a = expect_tensor(func, *value, "TensorUnary")?;
            expect_unquantized(a, "TensorUnary")?;
            let dtype = unary_dtype(*op, a.dtype);
            Ok(Ty::Tensor(TensorTy::owned(
                dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::TensorScalar { op, value, .. } => {
            let a = expect_tensor(func, *value, "TensorScalar")?;
            expect_unquantized(a, "TensorScalar")?;
            let dtype = scalar_dtype(*op, a.dtype);
            Ok(Ty::Tensor(TensorTy::owned(
                dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::Clamp { value, min, max } => {
            if !min.is_finite() || !max.is_finite() || min > max {
                return Err(UirError::ty(format!(
                    "Clamp bounds must be finite with min <= max, got [{}, {}]",
                    min, max
                )));
            }
            let a = expect_tensor(func, *value, "Clamp")?;
            expect_unquantized(a, "Clamp")?;
            Ok(Ty::Tensor(TensorTy::owned(
                a.dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::FusedElementwise {
            inputs,
            expr,
            out_shape,
            out_dtype,
        } => {
            if inputs.is_empty() {
                return Err(UirError::ty("FusedElementwise requires at least one input"));
            }
            let mut tys = Vec::with_capacity(inputs.len());
            for v in inputs {
                tys.push(expect_tensor(func, *v, "FusedElementwise")?.clone());
            }
            for t in &tys[1..] {
                expect_same_device(&tys[0], t, "FusedElementwise")?;
            }
            for t in &tys {
                expect_unquantized(t, "FusedElementwise")?;
            }
            expr.validate_inputs(inputs.len())?;
            let shapes: Vec<Vec<usize>> = tys.iter().map(|t| t.shape.clone()).collect();
            let inferred_shape = broadcast_many(&shapes)?;
            if &inferred_shape != out_shape {
                return Err(UirError::ty(format!(
                    "FusedElementwise declares out_shape {:?} but broadcast shape is {:?}",
                    out_shape, inferred_shape
                )));
            }
            let dtypes: Vec<DType> = tys.iter().map(|t| t.dtype).collect();
            let inferred_dtype = expr.dtype(&dtypes);
            if inferred_dtype != *out_dtype {
                return Err(UirError::ty(format!(
                    "FusedElementwise declares dtype {} but expression produces {}",
                    out_dtype, inferred_dtype
                )));
            }
            Ok(Ty::Tensor(TensorTy::owned(
                *out_dtype,
                out_shape.clone(),
                tys[0].device,
            )))
        }
        Inst::MatMul { lhs, rhs } => {
            let a = expect_tensor(func, *lhs, "MatMul")?;
            let b = expect_tensor(func, *rhs, "MatMul")?;
            expect_same_device(a, b, "MatMul")?;
            expect_unquantized(a, "MatMul")?;
            expect_unquantized(b, "MatMul")?;
            let (out, dtype) = infer_matmul_shape_dtype(a, b, "MatMul")?;
            Ok(Ty::Tensor(TensorTy::owned(dtype, out, a.device)))
        }
        Inst::MatMulBias { lhs, rhs, bias } => {
            let a = expect_tensor(func, *lhs, "MatMulBias")?;
            let b = expect_tensor(func, *rhs, "MatMulBias")?;
            let bias = expect_tensor(func, *bias, "MatMulBias")?;
            expect_same_device(a, b, "MatMulBias")?;
            expect_same_device(a, bias, "MatMulBias")?;
            expect_unquantized(a, "MatMulBias")?;
            expect_unquantized(b, "MatMulBias")?;
            expect_unquantized(bias, "MatMulBias")?;
            let (mshape, mdtype) = infer_matmul_shape_dtype(a, b, "MatMulBias")?;
            let shape = nyx_tensor::broadcast_shape(&mshape, &bias.shape)
                .map_err(|e| UirError::ty(e.to_string()))?;
            let dtype = promote_dtype(mdtype, bias.dtype);
            Ok(Ty::Tensor(TensorTy::owned(dtype, shape, a.device)))
        }
        Inst::MatMulBiasAct {
            lhs,
            rhs,
            bias,
            act,
        } => {
            let a = expect_tensor(func, *lhs, "MatMulBiasAct")?;
            let b = expect_tensor(func, *rhs, "MatMulBiasAct")?;
            let bias = expect_tensor(func, *bias, "MatMulBiasAct")?;
            expect_same_device(a, b, "MatMulBiasAct")?;
            expect_same_device(a, bias, "MatMulBiasAct")?;
            expect_unquantized(a, "MatMulBiasAct")?;
            expect_unquantized(b, "MatMulBiasAct")?;
            expect_unquantized(bias, "MatMulBiasAct")?;
            let (mshape, mdtype) = infer_matmul_shape_dtype(a, b, "MatMulBiasAct")?;
            let shape = nyx_tensor::broadcast_shape(&mshape, &bias.shape)
                .map_err(|e| UirError::ty(e.to_string()))?;
            let bias_dtype = promote_dtype(mdtype, bias.dtype);
            let dtype = unary_dtype(*act, bias_dtype);
            Ok(Ty::Tensor(TensorTy::owned(dtype, shape, a.device)))
        }
        Inst::Reshape { value, shape } => {
            let a = expect_tensor(func, *value, "Reshape")?;
            let numel = a.numel();
            let want: usize = shape.iter().product();
            if numel != want {
                return Err(UirError::ty(format!(
                    "Reshape {:?} ({} elements) to {:?} ({} elements)",
                    a.shape, numel, shape, want
                )));
            }
            if &a.shape == shape {
                Ok(Ty::Tensor(a.clone()))
            } else {
                let mut t = TensorTy {
                    dtype: a.dtype,
                    shape: shape.clone(),
                    layout: TensorLayout::contiguous(shape),
                    device: a.device,
                    ownership: Ownership::View,
                    quant: a.quant.clone(),
                };
                t.layout.offset = 0;
                Ok(Ty::Tensor(t))
            }
        }
        Inst::Transpose { value, dim0, dim1 } => {
            let a = expect_tensor(func, *value, "Transpose")?;
            let ndim = a.shape.len();
            if *dim0 >= ndim || *dim1 >= ndim {
                return Err(UirError::ty(format!(
                    "Transpose dimensions ({}, {}) out of range for rank {}",
                    dim0, dim1, ndim
                )));
            }
            if dim0 == dim1 {
                return Ok(Ty::Tensor(a.clone()));
            }
            let mut shape = a.shape.clone();
            shape.swap(*dim0, *dim1);
            let mut layout = a.layout.clone();
            if layout.strides.len() == ndim {
                layout.strides.swap(*dim0, *dim1);
            } else {
                layout = TensorLayout::contiguous(&shape);
            }
            Ok(Ty::Tensor(TensorTy {
                dtype: a.dtype,
                shape,
                layout,
                device: a.device,
                ownership: Ownership::View,
                quant: a.quant.clone(),
            }))
        }
        Inst::Permute { value, axes } => {
            let a = expect_tensor(func, *value, "Permute")?;
            let ndim = a.shape.len();
            if axes.len() != ndim {
                return Err(UirError::ty(format!(
                    "Permute expects {} axes, got {}",
                    ndim,
                    axes.len()
                )));
            }
            let mut seen = vec![false; ndim];
            let mut shape = Vec::with_capacity(ndim);
            for &ax in axes {
                if ax >= ndim || seen[ax] {
                    return Err(UirError::ty(format!(
                        "invalid Permute axes {:?} for rank {}",
                        axes, ndim
                    )));
                }
                seen[ax] = true;
                shape.push(a.shape[ax]);
            }
            let identity = axes.iter().enumerate().all(|(i, &ax)| i == ax);
            if identity {
                return Ok(Ty::Tensor(a.clone()));
            }
            let mut layout = TensorLayout::contiguous(&shape);
            if a.layout.strides.len() == ndim {
                layout.strides = axes.iter().map(|&ax| a.layout.strides[ax]).collect();
                layout.offset = a.layout.offset;
            }
            Ok(Ty::Tensor(TensorTy {
                dtype: a.dtype,
                shape,
                layout,
                device: a.device,
                ownership: Ownership::View,
                quant: a.quant.clone(),
            }))
        }
        Inst::Flatten { value } => {
            let a = expect_tensor(func, *value, "Flatten")?;
            let n = a.numel();
            if a.shape == vec![n] {
                Ok(Ty::Tensor(a.clone()))
            } else {
                Ok(Ty::Tensor(TensorTy {
                    dtype: a.dtype,
                    shape: vec![n],
                    layout: TensorLayout::contiguous(&[n]),
                    device: a.device,
                    ownership: Ownership::View,
                    quant: a.quant.clone(),
                }))
            }
        }
        Inst::Broadcast { value, shape } => {
            let a = expect_tensor(func, *value, "Broadcast")?;
            let got = nyx_tensor::broadcast_shape(&a.shape, shape)
                .map_err(|e| UirError::ty(e.to_string()))?;
            if &got != shape {
                return Err(UirError::ty(format!(
                    "cannot broadcast {:?} to {:?}",
                    a.shape, shape
                )));
            }
            if &a.shape == shape {
                return Ok(Ty::Tensor(a.clone()));
            }
            let lead = shape.len().saturating_sub(a.shape.len());
            let mut strides = vec![0usize; shape.len()];
            for d in 0..a.shape.len() {
                let od = lead + d;
                if a.shape[d] == shape[od] {
                    strides[od] = a.layout.strides.get(d).copied().unwrap_or(0);
                } else if a.shape[d] == 1 {
                    strides[od] = 0;
                }
            }
            Ok(Ty::Tensor(TensorTy {
                dtype: a.dtype,
                shape: shape.clone(),
                layout: TensorLayout {
                    strides,
                    offset: a.layout.offset,
                },
                device: a.device,
                ownership: Ownership::View,
                quant: a.quant.clone(),
            }))
        }
        Inst::Concat { inputs, axis } => {
            if inputs.is_empty() {
                return Err(UirError::ty("Concat requires at least one input"));
            }
            let first = expect_tensor(func, inputs[0], "Concat")?.clone();
            expect_unquantized(&first, "Concat")?;
            let ndim = first.shape.len();
            if ndim == 0 {
                return Err(UirError::ty("Concat cannot join scalars"));
            }
            if *axis >= ndim {
                return Err(UirError::ty(format!(
                    "Concat axis {} out of range for rank {}",
                    axis, ndim
                )));
            }
            let mut shape = first.shape.clone();
            let mut dtype = first.dtype;
            for &v in &inputs[1..] {
                let t = expect_tensor(func, v, "Concat")?;
                expect_same_device(&first, t, "Concat")?;
                expect_unquantized(t, "Concat")?;
                if t.shape.len() != ndim {
                    return Err(UirError::ty(format!(
                        "Concat rank mismatch: {:?} vs {:?}",
                        first.shape, t.shape
                    )));
                }
                for d in 0..ndim {
                    if d != *axis && t.shape[d] != first.shape[d] {
                        return Err(UirError::ty(format!(
                            "Concat shapes {:?} and {:?} differ outside axis {}",
                            first.shape, t.shape, axis
                        )));
                    }
                }
                shape[*axis] += t.shape[*axis];
                dtype = promote_dtype(dtype, t.dtype);
            }
            Ok(Ty::Tensor(TensorTy::owned(dtype, shape, first.device)))
        }
        Inst::Reduce {
            op,
            value,
            axis,
            keepdim,
        } => {
            let a = expect_tensor(func, *value, "Reduce")?;
            expect_unquantized(a, "Reduce")?;
            let (shape, dtype) = match axis {
                Some(axis) => {
                    if *axis >= a.shape.len() {
                        return Err(UirError::ty(format!(
                            "Reduce axis {} out of range for rank {}",
                            axis,
                            a.shape.len()
                        )));
                    }
                    let mut shape = Vec::with_capacity(a.shape.len());
                    for (d, &s) in a.shape.iter().enumerate() {
                        if d == *axis {
                            if *keepdim {
                                shape.push(1);
                            }
                        } else {
                            shape.push(s);
                        }
                    }
                    let dtype = match op {
                        ReduceOp::Sum => {
                            if a.dtype.is_float() {
                                a.dtype
                            } else {
                                DType::I64
                            }
                        }
                        ReduceOp::Mean => {
                            if a.dtype.is_float() {
                                a.dtype
                            } else {
                                DType::F64
                            }
                        }
                        ReduceOp::Max | ReduceOp::Min => a.dtype,
                    };
                    (shape, dtype)
                }
                None => {
                    let dtype = match op {
                        ReduceOp::Sum => {
                            if a.dtype.is_float() {
                                a.dtype
                            } else {
                                DType::I64
                            }
                        }
                        ReduceOp::Mean => {
                            if a.dtype.is_float() {
                                a.dtype
                            } else {
                                DType::F64
                            }
                        }
                        ReduceOp::Max | ReduceOp::Min => {
                            if a.dtype.is_float() {
                                a.dtype
                            } else {
                                DType::F64
                            }
                        }
                    };
                    (Vec::new(), dtype)
                }
            };
            Ok(Ty::Tensor(TensorTy::owned(dtype, shape, a.device)))
        }
        Inst::Softmax { value, axis }
        | Inst::SoftmaxScaled { value, axis, .. }
        | Inst::LogSoftmax { value, axis } => {
            let a = expect_tensor(func, *value, "softmax")?;
            expect_unquantized(a, "softmax")?;
            if a.shape.is_empty() || *axis >= a.shape.len() {
                return Err(UirError::ty(format!(
                    "softmax axis {} out of range for rank {}",
                    axis,
                    a.shape.len()
                )));
            }
            let dtype = if a.dtype.is_float() {
                a.dtype
            } else {
                DType::F32
            };
            Ok(Ty::Tensor(TensorTy::owned(
                dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::LayerNorm {
            value,
            weight,
            bias,
            normalized_shape,
            eps,
        } => {
            let a = expect_tensor(func, *value, "LayerNorm")?;
            expect_unquantized(a, "LayerNorm")?;
            if !eps.is_finite() || *eps < 0.0 {
                return Err(UirError::ty(format!(
                    "LayerNorm eps must be finite and non-negative, got {}",
                    eps
                )));
            }
            let group = check_tail("LayerNorm", &a.shape, normalized_shape)?;
            for (label, extra) in [("weight", weight), ("bias", bias)] {
                if let Some(v) = extra {
                    let t = expect_tensor(func, *v, "LayerNorm")?;
                    expect_same_device(a, t, "LayerNorm")?;
                    expect_unquantized(t, "LayerNorm")?;
                    if t.numel() != group {
                        return Err(UirError::ty(format!(
                            "LayerNorm {} has {} elements, expected {}",
                            label,
                            t.numel(),
                            group
                        )));
                    }
                }
            }
            let dtype = if a.dtype.is_float() {
                a.dtype
            } else {
                DType::F32
            };
            Ok(Ty::Tensor(TensorTy::owned(
                dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::RmsNorm {
            value,
            weight,
            normalized_shape,
            eps,
        } => {
            let a = expect_tensor(func, *value, "RmsNorm")?;
            expect_unquantized(a, "RmsNorm")?;
            if !eps.is_finite() || *eps < 0.0 {
                return Err(UirError::ty(format!(
                    "RmsNorm eps must be finite and non-negative, got {}",
                    eps
                )));
            }
            let group = check_tail("RmsNorm", &a.shape, normalized_shape)?;
            if let Some(v) = weight {
                let t = expect_tensor(func, *v, "RmsNorm")?;
                expect_same_device(a, t, "RmsNorm")?;
                expect_unquantized(t, "RmsNorm")?;
                if t.numel() != group {
                    return Err(UirError::ty(format!(
                        "RmsNorm weight has {} elements, expected {}",
                        t.numel(),
                        group
                    )));
                }
            }
            let dtype = if a.dtype.is_float() {
                a.dtype
            } else {
                DType::F32
            };
            Ok(Ty::Tensor(TensorTy::owned(
                dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::Embedding { weight, indices } => {
            let w = expect_tensor(func, *weight, "Embedding")?;
            let idx = expect_tensor(func, *indices, "Embedding")?;
            expect_same_device(w, idx, "Embedding")?;
            expect_unquantized(w, "Embedding")?;
            if w.shape.len() < 2 {
                return Err(UirError::ty(format!(
                    "Embedding weight must be at least 2-D, got {:?}",
                    w.shape
                )));
            }
            if !idx.dtype.is_int() {
                return Err(UirError::ty(format!(
                    "Embedding indices must have an integer dtype, got {}",
                    idx.dtype
                )));
            }
            let mut shape = idx.shape.clone();
            shape.extend_from_slice(&w.shape[1..]);
            Ok(Ty::Tensor(TensorTy::owned(w.dtype, shape, w.device)))
        }
        Inst::TensorCast { value, dtype } => {
            let a = expect_tensor(func, *value, "TensorCast")?;
            expect_unquantized(a, "TensorCast")?;
            Ok(Ty::Tensor(TensorTy::owned(
                *dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::Quantize {
            value,
            dtype,
            quant,
        } => {
            let a = expect_tensor(func, *value, "Quantize")?;
            expect_unquantized(a, "Quantize")?;
            if !a.dtype.is_float() {
                return Err(UirError::ty(format!(
                    "Quantize input must be floating point, got {}",
                    a.dtype
                )));
            }
            if !dtype.is_int() {
                return Err(UirError::ty(format!(
                    "Quantize target dtype must be integer, got {}",
                    dtype
                )));
            }
            if quant.bits == 0
                || quant.bits > 16
                || !(quant.scale > 0.0)
                || !quant.scale.is_finite()
            {
                return Err(UirError::ty(format!(
                    "invalid quantisation spec bits={} scale={}",
                    quant.bits, quant.scale
                )));
            }
            let mut t = TensorTy::owned(*dtype, a.shape.clone(), a.device);
            t.quant = Some(quant.clone());
            Ok(Ty::Tensor(t))
        }
        Inst::Dequantize { value, dtype } => {
            let a = expect_tensor(func, *value, "Dequantize")?;
            if !a.is_quantized() {
                return Err(UirError::ty("Dequantize expects a quantized tensor"));
            }
            if !dtype.is_float() {
                return Err(UirError::ty(format!(
                    "Dequantize target must be floating point, got {}",
                    dtype
                )));
            }
            Ok(Ty::Tensor(TensorTy::owned(
                *dtype,
                a.shape.clone(),
                a.device,
            )))
        }
        Inst::DeviceTransfer { value, to } => {
            let a = expect_tensor(func, *value, "DeviceTransfer")?;
            if a.device == *to {
                Ok(Ty::Tensor(a.clone()))
            } else {
                let mut t = TensorTy::owned(a.dtype, a.shape.clone(), *to);
                t.quant = a.quant.clone();
                Ok(Ty::Tensor(t))
            }
        }
    }
}

fn require_ty(got: &Ty, want: &Ty, what: &str) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(UirError::ty(format!(
            "{} expects {}, got {}",
            what, want, got
        )))
    }
}

fn unify_elems(func: &Function, elems: &[ValueId], what: &str) -> Result<Ty> {
    if elems.is_empty() {
        return Ok(Ty::Any);
    }
    let first = vty(func, elems[0])?.clone();
    for v in &elems[1..] {
        let t = vty(func, *v)?;
        if *t != first {
            return Err(UirError::ty(format!(
                "{} elements have inconsistent types {} and {}",
                what, first, t
            )));
        }
    }
    Ok(first)
}

fn check_args(func: &Function, args: &[ValueId], params: &[Ty], what: &str) -> Result<()> {
    if args.len() != params.len() {
        return Err(UirError::ty(format!(
            "{} expects {} argument(s), got {}",
            what,
            params.len(),
            args.len()
        )));
    }
    for (i, (a, p)) in args.iter().zip(params.iter()).enumerate() {
        let at = vty(func, *a)?;
        if at != p {
            return Err(UirError::ty(format!(
                "{} argument {} has type {}, expected {}",
                what, i, at, p
            )));
        }
    }
    Ok(())
}

fn infer_builtin(func: &Function, op: Builtin, args: &[ValueId]) -> Result<Ty> {
    match op {
        Builtin::Print => Ok(Ty::None),
        Builtin::Len => {
            if args.len() != 1 {
                return Err(UirError::ty("len expects one argument"));
            }
            let t = vty(func, args[0])?;
            match t {
                Ty::Str | Ty::Bytes | Ty::List(_) | Ty::Tuple(_) | Ty::Dict(_, _) | Ty::Set(_) => {
                    Ok(Ty::Int)
                }
                other => Err(UirError::ty(format!("len is not defined for {}", other))),
            }
        }
        Builtin::ToStr => {
            if args.len() != 1 {
                return Err(UirError::ty("str() expects one argument"));
            }
            let _ = vty(func, args[0])?;
            Ok(Ty::Str)
        }
        Builtin::Abs => {
            if args.len() != 1 {
                return Err(UirError::ty("abs() expects one argument"));
            }
            let t = vty(func, args[0])?;
            if matches!(t, Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64) {
                Ok(t.clone())
            } else {
                Err(UirError::ty(format!("abs is not defined for {}", t)))
            }
        }
        Builtin::Min | Builtin::Max => {
            if args.len() != 2 {
                return Err(UirError::ty(format!("{} expects two arguments", op.name())));
            }
            let a = vty(func, args[0])?;
            let b = vty(func, args[1])?;
            if a != b || !matches!(a, Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64) {
                return Err(UirError::ty(format!(
                    "{} expects two equal numeric types, got {} and {}",
                    op.name(),
                    a,
                    b
                )));
            }
            Ok(a.clone())
        }
        Builtin::Sqrt => {
            if args.len() != 1 {
                return Err(UirError::ty("sqrt() expects one argument"));
            }
            let t = vty(func, args[0])?;
            if matches!(t, Ty::Float32 | Ty::Float64) {
                Ok(t.clone())
            } else {
                Err(UirError::ty(format!("sqrt is not defined for {}", t)))
            }
        }
        Builtin::RangeCond => {
            if args.len() != 3 {
                return Err(UirError::ty("range_cond expects (iv, end, step)"));
            }
            for a in args {
                require_ty(vty(func, *a)?, &Ty::Int, "range_cond")?;
            }
            Ok(Ty::Bool)
        }
        Builtin::Assert => {
            if args.is_empty() || args.len() > 2 {
                return Err(UirError::ty(
                    "assert expects a condition and optional message",
                ));
            }
            require_ty(vty(func, args[0])?, &Ty::Bool, "assert condition")?;
            if let Some(m) = args.get(1) {
                require_ty(vty(func, *m)?, &Ty::Str, "assert message")?;
            }
            Ok(Ty::None)
        }
    }
}
