//! Reference interpreter for unified SSA IR.
//!
//! Executes the whole supported value domain (scalars, BigInt, complex,
//! strings, bytes, lists, tuples, dicts, sets, objects, closures, exceptions,
//! modules/imports via host calls, and tensors) directly from UIR.  Tensor
//! kernels delegate to `nyx_tensor` so behaviour matches the AI graph runtime.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};
use nyx_tensor::{DType, Tensor};

use crate::eval::{
    dequantize_with_spec, eval_cast, eval_fused_compiled_refs, execute_tensor_inst, floor_div_i64,
    floor_mod_i64, parse_bigint, quantize_tensor, CompiledFusedExpr,
};
use crate::ir::*;
use crate::{terr, Result, UirError};

#[derive(Clone, Debug)]
pub struct Object {
    pub class: String,
    pub fields: HashMap<String, Value>,
}

/// Runtime value of the UIR interpreter.
#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    BigInt(BigInt),
    Float32(f32),
    Float64(f64),
    Complex(f64, f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Vec<Value>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    Set(Rc<RefCell<Vec<Value>>>),
    Object(Rc<RefCell<Object>>),
    Closure { func: String, captures: Vec<Value> },
    Exception(String),
    Tensor(Tensor),
}

impl Value {
    pub fn from_const(c: &Const) -> Result<Value> {
        Ok(match c {
            Const::None => Value::None,
            Const::Bool(b) => Value::Bool(*b),
            Const::Int(i) => Value::Int(*i),
            Const::BigInt(s) => Value::BigInt(parse_bigint(s)?),
            Const::Float32(x) => Value::Float32(*x),
            Const::Float64(x) => Value::Float64(*x),
            Const::Complex(r, i) => Value::Complex(*r, *i),
            Const::Str(s) => Value::Str(s.clone()),
            Const::Bytes(b) => Value::Bytes(b.clone()),
        })
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "None",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::BigInt(_) => "bigint",
            Value::Float32(_) => "float32",
            Value::Float64(_) => "float64",
            Value::Complex(_, _) => "complex",
            Value::Str(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Dict(_) => "dict",
            Value::Set(_) => "set",
            Value::Object(_) => "object",
            Value::Closure { .. } => "closure",
            Value::Exception(_) => "exception",
            Value::Tensor(_) => "tensor",
        }
    }

    pub fn as_f64(&self) -> Result<f64> {
        match self {
            Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            Value::Int(i) => Ok(*i as f64),
            Value::BigInt(b) => Ok(b.to_f64().unwrap_or(f64::NAN)),
            Value::Float32(x) => Ok(*x as f64),
            Value::Float64(x) => Ok(*x),
            other => Err(UirError::runtime(format!(
                "expected numeric value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_i64(&self) -> Result<i64> {
        match self {
            Value::Bool(b) => Ok(*b as i64),
            Value::Int(i) => Ok(*i),
            Value::BigInt(b) => Ok(bigint_to_i64(b)),
            Value::Float32(x) => Ok(*x as i64),
            Value::Float64(x) => Ok(*x as i64),
            other => Err(UirError::runtime(format!(
                "expected integer value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_bool(&self) -> Result<bool> {
        match self {
            Value::Bool(b) => Ok(*b),
            other => Err(UirError::runtime(format!(
                "expected bool value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_str(&self) -> Result<&str> {
        match self {
            Value::Str(s) => Ok(s),
            other => Err(UirError::runtime(format!(
                "expected str value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn as_tensor(&self) -> Result<&Tensor> {
        match self {
            Value::Tensor(t) => Ok(t),
            other => Err(UirError::runtime(format!(
                "expected tensor value, got {}",
                other.type_name()
            ))),
        }
    }

    pub fn display_str(&self) -> String {
        match self {
            Value::None => "None".to_string(),
            Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Value::Int(i) => i.to_string(),
            Value::BigInt(b) => b.to_string(),
            Value::Float32(x) => format!("{}", x),
            Value::Float64(x) => format!("{}", x),
            Value::Complex(r, i) => format!("({}+{}j)", r, i),
            Value::Str(s) => s.clone(),
            Value::Bytes(b) => format!("b{:?}", b),
            Value::List(l) => {
                let items: Vec<String> = l.borrow().iter().map(|v| v.repr_str()).collect();
                format!("[{}]", items.join(", "))
            }
            Value::Tuple(t) => {
                let items: Vec<String> = t.iter().map(|v| v.repr_str()).collect();
                if items.len() == 1 {
                    format!("({},)", items[0])
                } else {
                    format!("({})", items.join(", "))
                }
            }
            Value::Dict(d) => {
                let items: Vec<String> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.repr_str(), v.repr_str()))
                    .collect();
                format!("{{{}}}", items.join(", "))
            }
            Value::Set(s) => {
                let items: Vec<String> = s.borrow().iter().map(|v| v.repr_str()).collect();
                if items.is_empty() {
                    "set()".to_string()
                } else {
                    format!("{{{}}}", items.join(", "))
                }
            }
            Value::Object(o) => {
                let o = o.borrow();
                let mut keys: Vec<&String> = o.fields.keys().collect();
                keys.sort();
                let items: Vec<String> = keys
                    .iter()
                    .map(|k| format!("{}={}", k, o.fields[*k].repr_str()))
                    .collect();
                format!("{}({})", o.class, items.join(", "))
            }
            Value::Closure { func, .. } => format!("<closure {}>", func),
            Value::Exception(m) => format!("Exception({})", m),
            Value::Tensor(t) => format!("Tensor{:?}:{}", t.shape(), t.dtype().name()),
        }
    }

    fn repr_str(&self) -> String {
        match self {
            Value::Str(s) => format!("{:?}", s),
            other => other.display_str(),
        }
    }
}

/// Compare two runtime values for equality (used by `==`, dict keys, sets).
pub fn val_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::None, Value::None) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::BigInt(x), Value::BigInt(y)) => x == y,
        (Value::Float32(x), Value::Float64(y)) => (*x as f64) == *y,
        (Value::Float64(x), Value::Float32(y)) => *x == (*y as f64),
        (Value::Float32(x), Value::Float32(y)) => x == y,
        (Value::Float64(x), Value::Float64(y)) => x == y,
        (Value::Complex(a, b), Value::Complex(c, d)) => a == c && b == d,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Bytes(x), Value::Bytes(y)) => x == y,
        (Value::List(x), Value::List(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| val_eq(a, b))
        }
        (Value::Tuple(x), Value::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| val_eq(a, b))
        }
        (Value::Dict(x), Value::Dict(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            x.len() == y.len()
                && x.iter().all(|(k, v)| {
                    y.iter()
                        .find(|(k2, _)| val_eq(k, k2))
                        .map(|(_, v2)| val_eq(v, v2))
                        .unwrap_or(false)
                })
        }
        (Value::Set(x), Value::Set(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            x.len() == y.len() && x.iter().all(|v| y.iter().any(|w| val_eq(v, w)))
        }
        (Value::Exception(x), Value::Exception(y)) => x == y,
        _ => false,
    }
}

fn bigint_to_i64(b: &BigInt) -> i64 {
    if let Some(v) = b.to_i64() {
        return v;
    }
    let modulus = BigInt::from(1u128) << 64;
    let mut m: BigInt = b % &modulus;
    if m.is_negative() {
        m += &modulus;
    }
    m.to_u64().unwrap_or(0) as i64
}

/// Pre-parsed constant stored in a compiled plan.
#[derive(Clone, Debug)]
enum PreConst {
    Value(Value),
    BadBigInt(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CastKind {
    Bool,
    Int,
    BigInt,
    Float32,
    Float64,
}

/// One pre-decoded instruction of the fast scalar interpreter.  Anything
/// outside the scalar/aggregate fast path (calls, builtins, tensors, objects)
/// is kept as `Slow` and delegated to the reference instruction executor.
#[derive(Clone, Copy, Debug)]
enum FastOp {
    Const {
        dst: u32,
        k: u32,
    },
    ConstInt {
        dst: u32,
        value: i64,
    },
    ConstBool {
        dst: u32,
        value: bool,
    },
    ConstFloat64 {
        dst: u32,
        value: f64,
    },
    ConstFloat32 {
        dst: u32,
        value: f32,
    },
    Copy {
        dst: u32,
        src: u32,
    },
    Cast {
        dst: u32,
        src: u32,
        to: CastKind,
    },
    CastIntBig {
        dst: u32,
        src: u32,
    },
    Bin {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    /// Statically `Int` operands: inline unboxed integer fast path with the
    /// generic evaluator as a fallback for unverified/mismatched modules.
    BinInt {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    BinFloat64 {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    BinFloat32 {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    BinBig {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    /// Fused `BigInt * (Int as BigInt)` from an adjacent `Cast Int -> BigInt`
    /// whose only use is this multiply.  The intermediate BigInt allocation is
    /// eliminated and, when the BigInt operand is dead after the multiply, its
    /// already-allocated digit buffer is reused by the scalar multiply.
    BigMulInt {
        dst: u32,
        big: u32,
        int: u32,
        big_first: bool,
        take_big: bool,
    },
    Un {
        dst: u32,
        op: UnOp,
        src: u32,
    },
    Cmp {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpInt {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpFloat64 {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpFloat32 {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpBig {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    Free {
        dst: u32,
        src: u32,
    },
    Slow {
        dst: u32,
        vid: u32,
    },
}

#[derive(Clone, Copy, Debug)]
enum FastTerm {
    Br {
        target: u32,
        edge: u32,
    },
    CondBr {
        cond: u32,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    Return(Option<u32>),
    Throw(u32),
    Unreachable,
}

/// One phi assignment performed on a control-flow edge.
#[derive(Clone, Copy, Debug)]
struct PhiCopy {
    dst: u32,
    /// `u32::MAX` marks a missing incoming entry, which is reported at run
    /// time exactly like the reference interpreter.
    src: u32,
    /// The source slot's value is dead after this copy, so the edge can move
    /// the value instead of cloning it (avoids BigInt/Tensor refcount churn
    /// on loop-carried values).
    move_src: bool,
}

/// Phi assignments performed on one control-flow edge.
#[derive(Clone, Debug, Default)]
struct PhiEdge {
    copies: Vec<PhiCopy>,
    simultaneous: bool,
    from: u32,
    to: u32,
}

/// Compact fixed-size bitset over SSA value slots, used by the compile-time
/// liveness pass that decides which phi copies may move instead of clone.
#[derive(Clone, PartialEq, Eq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(nbits: usize) -> BitSet {
        BitSet {
            words: vec![0; (nbits + 63) / 64],
        }
    }

    #[inline]
    fn insert(&mut self, bit: u32) {
        let b = bit as usize;
        self.words[b >> 6] |= 1u64 << (b & 63);
    }

    #[inline]
    fn contains(&self, bit: u32) -> bool {
        let b = bit as usize;
        (self.words[b >> 6] >> (b & 63)) & 1 != 0
    }

    #[inline]
    fn union_with(&mut self, other: &BitSet) {
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            *a |= *b;
        }
    }

    #[inline]
    fn union_into(&mut self, src: &BitSet, minus: &BitSet) {
        for ((a, s), m) in self
            .words
            .iter_mut()
            .zip(src.words.iter())
            .zip(minus.words.iter())
        {
            *a |= *s & !*m;
        }
    }
}

#[derive(Clone, Debug)]
struct CompiledBlock {
    entry_has_phis: bool,
    ops: Vec<FastOp>,
    term: FastTerm,
}

/// Scalar register bank a typed SSA value lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bank {
    Int,
    Bool,
    Big,
    F64,
    F32,
}

#[inline]
fn bank_of(ty: &Ty) -> Option<Bank> {
    match ty {
        Ty::Int => Some(Bank::Int),
        Ty::Bool => Some(Bank::Bool),
        Ty::BigInt => Some(Bank::Big),
        Ty::Float64 => Some(Bank::F64),
        Ty::Float32 => Some(Bank::F32),
        _ => None,
    }
}

/// Register location of one typed SSA value.
#[derive(Clone, Copy, Debug)]
struct TReg {
    bank: Bank,
    idx: u32,
}

/// One operation of the verified typed-register executor.  Unlike `FastOp`,
/// which indexes a tagged 32-byte-per-slot `TVal` array, these operations
/// address five unboxed register banks directly; operand kinds are guaranteed
/// by the verifier so the hot loop performs no tag tests or drop glue checks.
#[derive(Clone, Copy, Debug)]
enum TOp {
    ConstInt {
        dst: u32,
        value: i64,
    },
    ConstBool {
        dst: u32,
        value: bool,
    },
    ConstF64 {
        dst: u32,
        value: f64,
    },
    ConstF32 {
        dst: u32,
        value: f32,
    },
    ConstBig {
        dst: u32,
        k: u32,
    },
    CopyInt {
        dst: u32,
        src: u32,
    },
    CopyBool {
        dst: u32,
        src: u32,
    },
    CopyF64 {
        dst: u32,
        src: u32,
    },
    CopyF32 {
        dst: u32,
        src: u32,
    },
    CopyBig {
        dst: u32,
        src: u32,
    },
    IntAdd {
        dst: u32,
        lhs: u32,
        rhs: u32,
    },
    IntAddImm {
        dst: u32,
        lhs: u32,
        rhs: i64,
    },
    IntSub {
        dst: u32,
        lhs: u32,
        rhs: u32,
    },
    IntSubImm {
        dst: u32,
        lhs: u32,
        rhs: i64,
    },
    IntMul {
        dst: u32,
        lhs: u32,
        rhs: u32,
    },
    IntMulImm {
        dst: u32,
        lhs: u32,
        rhs: i64,
    },
    IntBin {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    F64Bin {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    F32Bin {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    CmpInt {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpIntImm {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: i64,
    },
    CmpF64 {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpF32 {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    CmpBig {
        dst: u32,
        op: CmpOp,
        lhs: u32,
        rhs: u32,
    },
    UnInt {
        dst: u32,
        op: UnOp,
        src: u32,
    },
    UnBool {
        dst: u32,
        op: UnOp,
        src: u32,
    },
    UnF64 {
        dst: u32,
        op: UnOp,
        src: u32,
    },
    UnF32 {
        dst: u32,
        op: UnOp,
        src: u32,
    },
    UnBig {
        dst: u32,
        op: UnOp,
        src: u32,
    },
    BigMulInt {
        dst: u32,
        big: u32,
        int: u32,
        take_big: bool,
    },
    BigBin {
        dst: u32,
        op: BinOp,
        lhs: u32,
        rhs: u32,
    },
    CastIntBig {
        dst: u32,
        src: u32,
    },
    Cast {
        dst: u32,
        src: u32,
        from: Bank,
        to: Bank,
    },
    // Flat control-flow and fused loop instructions.  These only appear in a
    // `FastTypedFunction`'s linear code array, never in raw blocks.
    Jump {
        target: u32,
        edge: u32,
    },
    BranchBool {
        cond: u32,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    BranchInt {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    BranchIntImm {
        op: CmpOp,
        lhs: u32,
        rhs: i64,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    BranchF64 {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    BranchF32 {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    BranchBig {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    /// `dst = ints[lhs] + add`, then branch on `dst <op> rhs`.  Fuses the
    /// induction-variable increment and loop test of scalar loops.
    AddImmBranchIntImm {
        dst: u32,
        lhs: u32,
        add: i64,
        op: CmpOp,
        rhs: i64,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    /// `dst = ints[lhs] + add`, then branch on `dst <op> ints[rhs]`.
    AddImmBranchInt {
        dst: u32,
        lhs: u32,
        add: i64,
        op: CmpOp,
        rhs: u32,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    /// `acc = ints[acc_lhs] + ints[acc_rhs]` followed by the increment and
    /// immediate loop test of [`TOp::AddImmBranchIntImm`].  Fuses an integer
    /// accumulator update with a counted loop's induction step and test.
    IntAddAddImmBranchIntImm {
        acc_dst: u32,
        acc_lhs: u32,
        acc_rhs: u32,
        iv_dst: u32,
        iv_lhs: u32,
        add: i64,
        op: CmpOp,
        limit: i64,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    /// Register-limit form of [`TOp::IntAddAddImmBranchIntImm`].
    IntAddAddImmBranchInt {
        acc_dst: u32,
        acc_lhs: u32,
        acc_rhs: u32,
        iv_dst: u32,
        iv_lhs: u32,
        add: i64,
        op: CmpOp,
        limit: u32,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    /// `BigInt *= int` followed by the increment and immediate loop test of
    /// [`TOp::AddImmBranchIntImm`], fusing a BigInt accumulation step with the
    /// counted loop that drives it.
    BigMulIntAddImmBranchIntImm {
        dst: u32,
        big: u32,
        int: u32,
        take_big: bool,
        iv_dst: u32,
        iv_lhs: u32,
        add: i64,
        op: CmpOp,
        limit: i64,
        then_pc: u32,
        then_edge: u32,
        else_pc: u32,
        else_edge: u32,
    },
    ReturnInt(u32),
    ReturnBool(u32),
    ReturnBig(u32),
    ReturnF64(u32),
    ReturnF32(u32),
}

/// Edge index sentinel for a control transfer whose outgoing edge has no phi
/// copies, letting the executor skip the edge lookup entirely.
const NO_EDGE: u32 = u32::MAX;

/// Block terminator of the verified typed-register executor.  Comparison and
/// branch are fused when the comparison result is dead after the branch,
/// which removes a boolean slot write/read pair from loop control flow.
#[derive(Clone, Copy, Debug)]
enum TTerm {
    Jump {
        target: u32,
        edge: u32,
    },
    BranchBool {
        cond: u32,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    BranchInt {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    BranchIntImm {
        op: CmpOp,
        lhs: u32,
        rhs: i64,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    BranchF64 {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    BranchF32 {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    BranchBig {
        op: CmpOp,
        lhs: u32,
        rhs: u32,
        then_block: u32,
        then_edge: u32,
        else_block: u32,
        else_edge: u32,
    },
    ReturnInt(u32),
    ReturnBool(u32),
    ReturnBig(u32),
    ReturnF64(u32),
    ReturnF32(u32),
}

/// One register-to-register phi copy on a control-flow edge.
#[derive(Clone, Copy, Debug)]
enum TCopy {
    Int { dst: u32, src: u32 },
    Bool { dst: u32, src: u32 },
    F64 { dst: u32, src: u32 },
    F32 { dst: u32, src: u32 },
    BigMove { dst: u32, src: u32 },
    BigClone { dst: u32, src: u32 },
}

#[derive(Clone, Debug, Default)]
struct TEdge {
    copies: Vec<TCopy>,
}

/// Block of the intermediate typed-register program, lowered into the flat
/// `code` array once register coalescing, scheduling and superinstruction
/// fusion have run.
#[derive(Clone, Debug)]
struct TBlock {
    ops: Vec<TOp>,
    term: TTerm,
}

/// Verified typed-register program.  Only constructed when the module
/// function passes `verify_function`, so register kinds, phi coverage and
/// operand dominance hold statically.  Unverified modules keep using the
/// checked `TVal` executor, which can fall back to the dynamic interpreter.
#[derive(Clone, Debug)]
struct FastTypedFunction {
    ints: usize,
    bools: usize,
    bigs: usize,
    f64s: usize,
    f32s: usize,
    param_regs: Vec<TReg>,
    /// Linear instruction stream: each block's ops are followed by its branch,
    /// jump or return; branch targets are instruction indices, not block ids.
    code: Vec<TOp>,
    edges: Vec<TEdge>,
    big_consts: Vec<BigInt>,
}

/// Reusable per-thread register banks for `FastTypedFunction`.  BigInt slots
/// are cleared after every run so cached capacity never retains values.
#[derive(Default)]
struct FastScratch {
    ints: Vec<i64>,
    bools: Vec<u8>,
    f64s: Vec<f64>,
    f32s: Vec<f32>,
    bigs: Vec<Option<BigInt>>,
}

impl FastScratch {
    fn prepare(&mut self, f: &FastTypedFunction) {
        self.ints.resize(f.ints, 0);
        self.bools.resize(f.bools, 0);
        self.f64s.resize(f.f64s, 0.0);
        self.f32s.resize(f.f32s, 0.0);
        if self.bigs.len() < f.bigs {
            self.bigs.resize_with(f.bigs, || None);
        }
        for b in &mut self.bigs {
            *b = None;
        }
    }

    fn clear_bigs(&mut self) {
        for b in &mut self.bigs {
            *b = None;
        }
    }
}

thread_local! {
    static FAST_TYPED_SCRATCH: RefCell<FastScratch> =
        RefCell::new(FastScratch::default());
}

#[derive(Clone, Debug)]
struct CompiledFunction {
    consts: Vec<PreConst>,
    blocks: Vec<CompiledBlock>,
    edges: Vec<PhiEdge>,
    /// Precompiled fused-elementwise plans indexed by value id.  Reusing the
    /// plan across calls avoids rebuilding the vector-slot program and tape on
    /// every execution of a fused node.
    fused: Vec<Option<CompiledFusedExpr>>,
    /// True when every operation and terminator in this function is a pure
    /// scalar plan op that the compact typed-slot executor supports.  Such
    /// functions never re-enter the interpreter or touch tensors/host calls,
    /// so they run on a smaller register file with direct Int/Bool/Float/BigInt
    /// slots instead of the 80-byte public `Value` enum.
    typed: bool,
    /// Verified typed-register program used by the hot path of `run_typed`.
    /// Present only when module verification succeeded for this function.
    fast_typed: Option<FastTypedFunction>,
    /// Pre-decoded single-block tensor pipeline used by
    /// [`Interpreter::run_entry_tensors`].  It executes AIG-lowered graphs
    /// directly on borrowed input tensors: no `Value` argument vector, no
    /// input `Tensor` header clones, no 80-byte per-value slot array and no
    /// tuple of cloned output headers.
    tensor_entry: Option<TensorPlan>,
    nslots: usize,
}

/// Output contract of a compiled tensor-only entry function.
#[derive(Clone, Debug)]
enum TensorOutputPlan {
    None,
    Single(u32),
    /// Elements of the final `MakeTuple`, in return order.  Incoming values
    /// may repeat; extraction clones every occurrence except the last.
    Tuple(Vec<u32>),
}

/// Pre-decoded operand list of one tensor kernel step.
#[derive(Clone, Debug)]
enum TensorPlanOperands {
    Unary(u32),
    Binary(u32, u32),
    Ternary(u32, u32, u32),
    LayerNorm {
        value: u32,
        weight: Option<u32>,
        bias: Option<u32>,
    },
    RmsNorm {
        value: u32,
        weight: Option<u32>,
    },
    /// `FusedElementwise` / `Concat` keep their declared input order; other
    /// tensor kernels use `Inst::uses()` order (the same order as `exec_inst`).
    Many(Vec<u32>),
}

/// One executable step of a compiled tensor-only entry function.
#[derive(Clone, Debug)]
enum TensorPlanOp {
    /// `TensorConst` clones the stored module tensor and counts one allocated
    /// tensor, matching `exec_inst`.
    Const { dst: u32, value: Tensor },
    Kernel {
        dst: u32,
        /// Value id of this instruction; indexes `CompiledFunction::fused`
        /// so fused-elementwise steps reuse the precompiled F32/F64 plan.
        vid: u32,
        inst: Inst,
        out_shape: Vec<usize>,
        out_dtype: DType,
        operands: TensorPlanOperands,
    },
}

/// A single-block, straight-line tensor plan with only tensor parameters and a
/// tensor / tensor-tuple / none return.  Anything outside that shape falls
/// back to the fully general interpreter path.
#[derive(Clone, Debug)]
struct TensorPlan {
    ops: Vec<TensorPlanOp>,
    output: TensorOutputPlan,
    nslots: usize,
}

/// Slot storage for the tensor fast path.  Input tensors are represented as
/// borrowed indices instead of cloned `Value::Tensor` headers; produced
/// tensors are owned and moved into the output at return.
#[derive(Debug)]
enum TensorSlot {
    Empty,
    Borrowed(usize),
    Owned(Tensor),
}

impl TensorSlot {
    #[inline]
    fn tensor<'a>(&'a self, inputs: &'a [Tensor], v: u32) -> Result<&'a Tensor> {
        match self {
            TensorSlot::Owned(t) => Ok(t),
            TensorSlot::Borrowed(i) => inputs.get(*i).ok_or_else(|| undefined_value(v)),
            TensorSlot::Empty => Err(undefined_value(v)),
        }
    }
}

#[inline]
fn tensor_slot_ref<'a>(
    slots: &'a [TensorSlot],
    inputs: &'a [Tensor],
    v: u32,
) -> Result<&'a Tensor> {
    match slots.get(v as usize) {
        Some(slot) => slot.tensor(inputs, v),
        None => Err(undefined_value(v)),
    }
}

#[derive(Default)]
struct TensorPlanCounters {
    steps: u64,
    allocated: u64,
}

thread_local! {
    /// Reusable slot vector for tensor-entry runs.  Entries are cleared and
    /// dropped before the vector is returned, so no tensor data or references
    /// outlive a call.
    static TENSOR_ENTRY_SLOTS: RefCell<Vec<TensorSlot>> = RefCell::new(Vec::new());
}

/// Compile the fast tensor-entry plan when `func` has exactly the shape emitted
/// by the AIG -> UIR bridge after optimization: one block, tensor parameters,
/// only tensor-const/kernel instructions, and one tensor (or tuple-of-tensors)
/// result (or none).
fn compile_tensor_entry(func: &Function) -> Option<TensorPlan> {
    if func.blocks.len() != 1 {
        return None;
    }
    let block = &func.blocks[0];
    if !leading_phis(func, 0).is_empty() {
        return None;
    }
    if !func.params.iter().all(|p| {
        matches!(
            func.values.get(*p as usize).map(|v| &v.ty),
            Some(Ty::Tensor(_))
        )
    }) {
        return None;
    }
    let tuple_vid = match &block.term {
        Term::Return(None) => {
            if !matches!(func.ret_ty, Ty::None) {
                return None;
            }
            None
        }
        Term::Return(Some(v)) => match func.values.get(*v as usize).map(|val| &val.ty) {
            Some(Ty::Tensor(_)) => None,
            Some(Ty::Tuple(tys))
                if !tys.is_empty() && tys.iter().all(|t| matches!(t, Ty::Tensor(_))) =>
            {
                // Multi-output AIG graphs return `MakeTuple(outputs)` as the
                // final instruction of the block.
                if block.insts.last().copied() != Some(*v) {
                    return None;
                }
                match &func.values[*v as usize].inst {
                    Inst::MakeTuple(elems) if elems.len() == tys.len() => Some(*v),
                    _ => return None,
                }
            }
            _ => return None,
        },
        _ => return None,
    };
    let output = match &block.term {
        Term::Return(None) => TensorOutputPlan::None,
        Term::Return(Some(v)) => {
            if tuple_vid.is_some() {
                match &func.values[*v as usize].inst {
                    Inst::MakeTuple(elems) => TensorOutputPlan::Tuple(elems.clone()),
                    _ => return None,
                }
            } else {
                TensorOutputPlan::Single(*v)
            }
        }
        _ => return None,
    };
    let mut ops = Vec::with_capacity(block.insts.len());
    for &v in &block.insts {
        if Some(v) == tuple_vid {
            continue;
        }
        let val = func.values.get(v as usize)?;
        let (out_shape, out_dtype) = match &val.ty {
            Ty::Tensor(tt) => (tt.shape.clone(), tt.dtype),
            _ => return None,
        };
        match &val.inst {
            Inst::TensorConst(t) => ops.push(TensorPlanOp::Const {
                dst: v,
                value: t.clone(),
            }),
            other if is_tensor_inst(other) => {
                let operands = match other {
                    Inst::TensorUnary { value, .. }
                    | Inst::TensorScalar { value, .. }
                    | Inst::Clamp { value, .. }
                    | Inst::Reshape { value, .. }
                    | Inst::Transpose { value, .. }
                    | Inst::Permute { value, .. }
                    | Inst::Flatten { value, .. }
                    | Inst::Broadcast { value, .. }
                    | Inst::Reduce { value, .. }
                    | Inst::Softmax { value, .. }
                    | Inst::SoftmaxScaled { value, .. }
                    | Inst::LogSoftmax { value, .. } => TensorPlanOperands::Unary(*value),
                    Inst::TensorBin { lhs, rhs, .. } | Inst::MatMul { lhs, rhs } => {
                        TensorPlanOperands::Binary(*lhs, *rhs)
                    }
                    Inst::MatMulBias { lhs, rhs, bias }
                    | Inst::MatMulBiasAct { lhs, rhs, bias, .. } => {
                        TensorPlanOperands::Ternary(*lhs, *rhs, *bias)
                    }
                    Inst::Embedding { weight, indices } => {
                        TensorPlanOperands::Binary(*weight, *indices)
                    }
                    Inst::LayerNorm {
                        value,
                        weight,
                        bias,
                        ..
                    } => TensorPlanOperands::LayerNorm {
                        value: *value,
                        weight: *weight,
                        bias: *bias,
                    },
                    Inst::RmsNorm { value, weight, .. } => TensorPlanOperands::RmsNorm {
                        value: *value,
                        weight: *weight,
                    },
                    Inst::FusedElementwise { inputs, .. } | Inst::Concat { inputs, .. } => {
                        TensorPlanOperands::Many(inputs.clone())
                    }
                    _ => return None,
                };
                ops.push(TensorPlanOp::Kernel {
                    dst: v,
                    vid: v,
                    inst: other.clone(),
                    out_shape,
                    out_dtype,
                    operands,
                });
            }
            _ => return None,
        }
    }
    Some(TensorPlan {
        ops,
        output,
        nslots: func.values.len(),
    })
}

#[inline]
fn take_tensor_output(slots: &mut [TensorSlot], inputs: &[Tensor], v: u32) -> Result<Tensor> {
    match slots.get_mut(v as usize) {
        Some(slot) => match std::mem::replace(slot, TensorSlot::Empty) {
            TensorSlot::Owned(t) => Ok(t),
            TensorSlot::Borrowed(i) => inputs.get(i).cloned().ok_or_else(|| undefined_value(v)),
            TensorSlot::Empty => Err(undefined_value(v)),
        },
        None => Err(undefined_value(v)),
    }
}

/// Execute one compiled tensor plan into a `Value` (`Tensor`, tuple of
/// tensors, or `None`).  `slots` is reused scratch storage; counters are
/// updated exactly where the general interpreter updates them so an error
/// leaves the same observable statistics.
#[inline]
fn eval_plan_kernel(
    inst: &Inst,
    vid: u32,
    fused: &[Option<CompiledFusedExpr>],
    tensors: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    if matches!(inst, Inst::FusedElementwise { .. }) {
        if let Some(compiled) = fused.get(vid as usize).and_then(|f| f.as_ref()) {
            return eval_fused_compiled_refs(compiled, tensors, out_shape, out_dtype);
        }
    }
    execute_tensor_inst(inst, tensors, out_shape, out_dtype)
}

fn run_tensor_plan(
    plan: &TensorPlan,
    func: &Function,
    fused: &[Option<CompiledFusedExpr>],
    inputs: &[Tensor],
    slots: &mut Vec<TensorSlot>,
    counters: &mut TensorPlanCounters,
) -> Result<Value> {
    slots.clear();
    slots.resize_with(plan.nslots, || TensorSlot::Empty);
    for (i, &p) in func.params.iter().enumerate() {
        let Some(slot) = slots.get_mut(p as usize) else {
            return Err(UirError::runtime("tensor plan parameter slot out of range"));
        };
        *slot = TensorSlot::Borrowed(i);
    }
    // The entry block is the only block executed, exactly as in `call_depth`.
    counters.steps += 1;
    for op in &plan.ops {
        match op {
            TensorPlanOp::Const { dst, value } => {
                let Some(slot) = slots.get_mut(*dst as usize) else {
                    return Err(UirError::runtime("tensor plan destination out of range"));
                };
                *slot = TensorSlot::Owned(value.clone());
                counters.allocated += 1;
            }
            TensorPlanOp::Kernel {
                dst,
                vid,
                inst,
                out_shape,
                out_dtype,
                operands,
            } => {
                let out = match operands {
                    TensorPlanOperands::Unary(a) => {
                        let a = tensor_slot_ref(slots, inputs, *a)?;
                        eval_plan_kernel(inst, *vid, fused, &[a], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::Binary(a, b) => {
                        let a = tensor_slot_ref(slots, inputs, *a)?;
                        let b = tensor_slot_ref(slots, inputs, *b)?;
                        eval_plan_kernel(inst, *vid, fused, &[a, b], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::Ternary(a, b, c) => {
                        let a = tensor_slot_ref(slots, inputs, *a)?;
                        let b = tensor_slot_ref(slots, inputs, *b)?;
                        let c = tensor_slot_ref(slots, inputs, *c)?;
                        eval_plan_kernel(inst, *vid, fused, &[a, b, c], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::LayerNorm {
                        value,
                        weight,
                        bias,
                    } => {
                        let a = tensor_slot_ref(slots, inputs, *value)?;
                        let mut args: [&Tensor; 3] = [a; 3];
                        let mut n = 1usize;
                        if let Some(w) = weight {
                            args[n] = tensor_slot_ref(slots, inputs, *w)?;
                            n += 1;
                        }
                        if let Some(b) = bias {
                            args[n] = tensor_slot_ref(slots, inputs, *b)?;
                            n += 1;
                        }
                        eval_plan_kernel(inst, *vid, fused, &args[..n], out_shape, *out_dtype)?
                    }
                    TensorPlanOperands::RmsNorm { value, weight } => {
                        let a = tensor_slot_ref(slots, inputs, *value)?;
                        if let Some(w) = weight {
                            let wt = tensor_slot_ref(slots, inputs, *w)?;
                            eval_plan_kernel(inst, *vid, fused, &[a, wt], out_shape, *out_dtype)?
                        } else {
                            eval_plan_kernel(inst, *vid, fused, &[a], out_shape, *out_dtype)?
                        }
                    }
                    TensorPlanOperands::Many(ids) => {
                        if ids.is_empty() {
                            eval_plan_kernel(inst, *vid, fused, &[], out_shape, *out_dtype)?
                        } else if ids.len() <= 4 {
                            let first = tensor_slot_ref(slots, inputs, ids[0])?;
                            let mut args: [&Tensor; 4] = [first; 4];
                            for (k, &id) in ids.iter().enumerate().skip(1) {
                                args[k] = tensor_slot_ref(slots, inputs, id)?;
                            }
                            eval_plan_kernel(
                                inst,
                                *vid,
                                fused,
                                &args[..ids.len()],
                                out_shape,
                                *out_dtype,
                            )?
                        } else {
                            let mut args: Vec<&Tensor> = Vec::with_capacity(ids.len());
                            for &id in ids {
                                args.push(tensor_slot_ref(slots, inputs, id)?);
                            }
                            eval_plan_kernel(inst, *vid, fused, &args, out_shape, *out_dtype)?
                        }
                    }
                };
                let Some(slot) = slots.get_mut(*dst as usize) else {
                    return Err(UirError::runtime("tensor plan destination out of range"));
                };
                *slot = TensorSlot::Owned(out);
                counters.allocated += 1;
            }
        }
    }
    match &plan.output {
        TensorOutputPlan::None => Ok(Value::None),
        TensorOutputPlan::Single(v) => Ok(Value::Tensor(take_tensor_output(slots, inputs, *v)?)),
        TensorOutputPlan::Tuple(elems) => {
            let mut items = Vec::with_capacity(elems.len());
            for (i, &v) in elems.iter().enumerate() {
                let is_last = !elems[i + 1..].contains(&v);
                let t = if is_last {
                    take_tensor_output(slots, inputs, v)?
                } else {
                    tensor_slot_ref(slots, inputs, v)?.clone()
                };
                items.push(Value::Tensor(t));
            }
            Ok(Value::Tuple(items))
        }
    }
}

#[inline]
fn is_scalar_ty(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::Bool | Ty::Int | Ty::BigInt | Ty::Float32 | Ty::Float64
    )
}

fn op_supports_typed(op: &FastOp) -> bool {
    matches!(
        op,
        FastOp::Const { .. }
            | FastOp::ConstInt { .. }
            | FastOp::ConstBool { .. }
            | FastOp::ConstFloat64 { .. }
            | FastOp::ConstFloat32 { .. }
            | FastOp::Copy { .. }
            | FastOp::Cast { .. }
            | FastOp::CastIntBig { .. }
            | FastOp::BinInt { .. }
            | FastOp::BinFloat64 { .. }
            | FastOp::BinFloat32 { .. }
            | FastOp::BinBig { .. }
            | FastOp::BigMulInt { .. }
            | FastOp::Un { .. }
            | FastOp::CmpInt { .. }
            | FastOp::CmpFloat64 { .. }
            | FastOp::CmpFloat32 { .. }
            | FastOp::CmpBig { .. }
    )
}

/// A pre-decoded execution plan for every function in a module.  Building the
/// plan once removes per-instruction IR matching, repeated constant parsing
/// (BigInt literals), per-block phi scans and per-edge incoming-list searches
/// from the interpreter hot loop.
#[derive(Clone, Debug)]
pub struct CompiledModule {
    functions: Vec<CompiledFunction>,
    /// Index of the module entry function, resolved once at compile time.
    entry: Option<usize>,
}

fn leading_phis(func: &Function, block: BlockId) -> Vec<ValueId> {
    let mut out = Vec::new();
    for &v in &func.blocks[block as usize].insts {
        if matches!(func.values[v as usize].inst, Inst::Phi(_)) {
            out.push(v);
        } else {
            break;
        }
    }
    out
}

fn build_edge(func: &Function, from: BlockId, target: BlockId) -> PhiEdge {
    let phis = leading_phis(func, target);
    let mut copies = Vec::with_capacity(phis.len());
    for v in phis {
        match &func.values[v as usize].inst {
            Inst::Phi(incoming) => {
                let src = incoming
                    .iter()
                    .find(|(p, _)| *p == from)
                    .map(|(_, u)| *u)
                    .unwrap_or(u32::MAX);
                copies.push(PhiCopy {
                    dst: v,
                    src,
                    move_src: false,
                });
            }
            _ => unreachable!("leading_phis only returns phi values"),
        }
    }
    // In-place phi installation is equivalent to simultaneous installation
    // unless one phi destination is another phi's source on the same edge.
    let mut simultaneous = false;
    'outer: for i in 0..copies.len() {
        for j in 0..copies.len() {
            if i != j && copies[i].dst == copies[j].src {
                simultaneous = true;
                break 'outer;
            }
        }
    }
    PhiEdge {
        copies,
        simultaneous,
        from,
        to: target,
    }
}

/// Mark phi copies whose source value is dead after the edge, allowing the
/// interpreter to move instead of clone it.  The liveness analysis models
/// leading phis as edge uses (at the predecessor terminator) and edge writes
/// (defined at the successor entry); non-leading phis are ignored because the
/// fast interpreter never executes them.
fn mark_phi_moves(func: &Function, edges: &mut [PhiEdge]) {
    let nb = func.blocks.len();
    let nvals = func.values.len();
    let mut uses: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    let mut defs: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    let mut succs: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (bi, block) in func.blocks.iter().enumerate() {
        let mut defined = BitSet::new(nvals);
        if bi == 0 {
            for &p in &func.params {
                defined.insert(p);
                defs[bi].insert(p);
            }
        }
        for &v in &leading_phis(func, bi as BlockId) {
            defined.insert(v);
            defs[bi].insert(v);
        }
        for &v in &block.insts {
            let inst = &func.values[v as usize].inst;
            if matches!(inst, Inst::Phi(_)) {
                continue;
            }
            inst.for_each_use(&mut |u| {
                if !defined.contains(u) {
                    uses[bi].insert(u);
                }
            });
            if let Inst::Free(u) = inst {
                // `Free` reads `u`, then kills the slot.
                defined.insert(*u);
                defs[bi].insert(*u);
            }
            defined.insert(v);
            defs[bi].insert(v);
        }
        match &block.term {
            Term::CondBr {
                cond,
                then_block,
                else_block,
            } => {
                if !defined.contains(*cond) {
                    uses[bi].insert(*cond);
                }
                succs[bi].push(*then_block);
                succs[bi].push(*else_block);
            }
            Term::Return(Some(v)) | Term::Throw(v) => {
                if !defined.contains(*v) {
                    uses[bi].insert(*v);
                }
            }
            Term::Br(target) => succs[bi].push(*target),
            _ => {}
        }
        for e in edges.iter() {
            if e.from == bi as u32 {
                if !succs[bi].contains(&e.to) {
                    succs[bi].push(e.to);
                }
                for c in &e.copies {
                    if c.src != u32::MAX && !defined.contains(c.src) {
                        uses[bi].insert(c.src);
                    }
                }
            }
        }
    }
    let mut live_in: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    let mut live_out: Vec<BitSet> = (0..nb).map(|_| BitSet::new(nvals)).collect();
    loop {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let mut out = BitSet::new(nvals);
            for &s in &succs[bi] {
                out.union_with(&live_in[s as usize]);
            }
            let mut inp = uses[bi].clone();
            inp.union_into(&out, &defs[bi]);
            if out != live_out[bi] || inp != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = inp;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for edge in edges.iter_mut() {
        let target_live = &live_in[edge.to as usize];
        for i in 0..edge.copies.len() {
            let src = edge.copies[i].src;
            if src == u32::MAX || target_live.contains(src) {
                continue;
            }
            // If several copies read the same source slot, only the last copy
            // may move it; the earlier ones still need to clone it.
            let is_last_reader = !edge.copies[i + 1..].iter().any(|c| c.src == src);
            if is_last_reader {
                edge.copies[i].move_src = true;
            }
        }
    }
}

fn compile_cast_kind(to: &Ty) -> Option<CastKind> {
    match to {
        Ty::Bool => Some(CastKind::Bool),
        Ty::Int => Some(CastKind::Int),
        Ty::BigInt => Some(CastKind::BigInt),
        Ty::Float32 => Some(CastKind::Float32),
        Ty::Float64 => Some(CastKind::Float64),
        _ => None,
    }
}

fn compile_bin(func: &Function, dst: u32, op: BinOp, lhs: u32, rhs: u32) -> FastOp {
    match (&func.values[lhs as usize].ty, &func.values[rhs as usize].ty) {
        (Ty::Int, Ty::Int) => FastOp::BinInt { dst, op, lhs, rhs },
        (Ty::Float64, Ty::Float64) => FastOp::BinFloat64 { dst, op, lhs, rhs },
        (Ty::Float32, Ty::Float32) => FastOp::BinFloat32 { dst, op, lhs, rhs },
        (Ty::BigInt, Ty::BigInt) => FastOp::BinBig { dst, op, lhs, rhs },
        _ => FastOp::Bin { dst, op, lhs, rhs },
    }
}

fn compile_cmp(func: &Function, dst: u32, op: CmpOp, lhs: u32, rhs: u32) -> FastOp {
    match (&func.values[lhs as usize].ty, &func.values[rhs as usize].ty) {
        (Ty::Int, Ty::Int) => FastOp::CmpInt { dst, op, lhs, rhs },
        (Ty::Float64, Ty::Float64) => FastOp::CmpFloat64 { dst, op, lhs, rhs },
        (Ty::Float32, Ty::Float32) => FastOp::CmpFloat32 { dst, op, lhs, rhs },
        (Ty::BigInt, Ty::BigInt) => FastOp::CmpBig { dst, op, lhs, rhs },
        _ => FastOp::Cmp { dst, op, lhs, rhs },
    }
}

#[derive(Clone, Copy)]
struct BigMulFuse {
    int: u32,
    big: u32,
    big_first: bool,
    take_big: bool,
}

fn value_use_counts(func: &Function) -> Vec<u32> {
    let mut uses = vec![0u32; func.values.len()];
    let mut bump = |u: ValueId| {
        if let Some(slot) = uses.get_mut(u as usize) {
            *slot += 1;
        }
    };
    for block in &func.blocks {
        for &v in &block.insts {
            func.values[v as usize].inst.for_each_use(&mut |u| bump(u));
        }
        block.term.for_each_use(&mut bump);
    }
    uses
}

/// Find `Cast Int -> BigInt` instructions immediately followed by a
/// `BigInt * BigInt` multiply where the cast result has no other use.  The
/// pair lowers to one plan operation that multiplies by the integer scalar
/// directly, removing an intermediate heap-allocated BigInt per iteration.
fn find_bigmul_int_fusions(func: &Function, uses: &[u32]) -> (Vec<Option<BigMulFuse>>, Vec<bool>) {
    let n = func.values.len();
    let mut fused_into: Vec<Option<BigMulFuse>> = vec![None; n];
    let mut skip: Vec<bool> = vec![false; n];
    for (bi, block) in func.blocks.iter().enumerate() {
        let block_id = bi as BlockId;
        let entry_phis = leading_phis(func, block_id);
        let mut non_phi = Vec::with_capacity(block.insts.len());
        for &v in &block.insts {
            if !matches!(func.values[v as usize].inst, Inst::Phi(_)) {
                non_phi.push(v);
            }
        }
        for pair in non_phi.windows(2) {
            let c = pair[0];
            let b = pair[1];
            let int_src = match &func.values[c as usize].inst {
                Inst::Cast { value, to }
                    if matches!(to, Ty::BigInt)
                        && matches!(func.values[*value as usize].ty, Ty::Int) =>
                {
                    *value
                }
                _ => continue,
            };
            if uses.get(c as usize).copied().unwrap_or(0) != 1 {
                continue;
            }
            let (big, big_first) = match &func.values[b as usize].inst {
                Inst::Bin {
                    op: BinOp::Mul,
                    lhs,
                    rhs,
                } if *lhs == c || *rhs == c => {
                    if *lhs == c {
                        (*rhs, true)
                    } else {
                        (*lhs, false)
                    }
                }
                _ => continue,
            };
            if !matches!(func.values[big as usize].ty, Ty::BigInt)
                || !matches!(func.values[b as usize].ty, Ty::BigInt)
            {
                continue;
            }
            let defined_in_block_before = if entry_phis.contains(&big) {
                true
            } else {
                !matches!(func.values[big as usize].inst, Inst::Phi(_))
                    && func.values[big as usize].block == Some(block_id)
                    && block
                        .insts
                        .iter()
                        .position(|x| *x == b)
                        .is_some_and(|pos| block.insts[..pos].contains(&big))
            };
            let take_big =
                uses.get(big as usize).copied().unwrap_or(0) == 1 && defined_in_block_before;
            skip[c as usize] = true;
            fused_into[b as usize] = Some(BigMulFuse {
                int: int_src,
                big,
                big_first,
                take_big,
            });
        }
    }
    (fused_into, skip)
}

fn flip_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::LtE => CmpOp::GtE,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::GtE => CmpOp::LtE,
        other => other,
    }
}

fn compile_tir_op(
    fop: FastOp,
    regs: &[TReg],
    int_const: &[Option<i64>],
    consts: &[PreConst],
    big_consts: &mut Vec<BigInt>,
) -> Option<TOp> {
    let reg = |v: u32| -> Option<TReg> { regs.get(v as usize).copied() };
    let bank = |v: u32, b: Bank| -> Option<u32> {
        let r = reg(v)?;
        (r.bank == b).then_some(r.idx)
    };
    let op = match fop {
        FastOp::Const { dst, k } => {
            let d = bank(dst, Bank::Big)?;
            match consts.get(k as usize) {
                Some(PreConst::Value(Value::BigInt(b))) => {
                    big_consts.push(b.clone());
                    TOp::ConstBig {
                        dst: d,
                        k: (big_consts.len() - 1) as u32,
                    }
                }
                _ => return None,
            }
        }
        FastOp::ConstInt { dst, value } => TOp::ConstInt {
            dst: bank(dst, Bank::Int)?,
            value,
        },
        FastOp::ConstBool { dst, value } => TOp::ConstBool {
            dst: bank(dst, Bank::Bool)?,
            value,
        },
        FastOp::ConstFloat64 { dst, value } => TOp::ConstF64 {
            dst: bank(dst, Bank::F64)?,
            value,
        },
        FastOp::ConstFloat32 { dst, value } => TOp::ConstF32 {
            dst: bank(dst, Bank::F32)?,
            value,
        },
        FastOp::Copy { dst, src } => {
            let s = reg(src)?;
            let d = reg(dst)?;
            if s.bank != d.bank {
                return None;
            }
            match d.bank {
                Bank::Int => TOp::CopyInt {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::Bool => TOp::CopyBool {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::F64 => TOp::CopyF64 {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::F32 => TOp::CopyF32 {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::Big => TOp::CopyBig {
                    dst: d.idx,
                    src: s.idx,
                },
            }
        }
        FastOp::Cast { dst, src, to } => {
            let s = reg(src)?;
            let d = reg(dst)?;
            let want = match to {
                CastKind::Bool => Bank::Bool,
                CastKind::Int => Bank::Int,
                CastKind::BigInt => Bank::Big,
                CastKind::Float32 => Bank::F32,
                CastKind::Float64 => Bank::F64,
            };
            if d.bank != want {
                return None;
            }
            TOp::Cast {
                dst: d.idx,
                src: s.idx,
                from: s.bank,
                to: d.bank,
            }
        }
        FastOp::CastIntBig { dst, src } => TOp::CastIntBig {
            dst: bank(dst, Bank::Big)?,
            src: bank(src, Bank::Int)?,
        },
        FastOp::BinInt { dst, op, lhs, rhs } => {
            let d = bank(dst, Bank::Int)?;
            let l = bank(lhs, Bank::Int)?;
            let r = bank(rhs, Bank::Int)?;
            let lc = int_const.get(lhs as usize).copied().flatten();
            let rc = int_const.get(rhs as usize).copied().flatten();
            match op {
                BinOp::Add => {
                    if let Some(k) = rc {
                        TOp::IntAddImm {
                            dst: d,
                            lhs: l,
                            rhs: k,
                        }
                    } else if let Some(k) = lc {
                        TOp::IntAddImm {
                            dst: d,
                            lhs: r,
                            rhs: k,
                        }
                    } else {
                        TOp::IntAdd {
                            dst: d,
                            lhs: l,
                            rhs: r,
                        }
                    }
                }
                BinOp::Sub => {
                    if let Some(k) = rc {
                        TOp::IntSubImm {
                            dst: d,
                            lhs: l,
                            rhs: k,
                        }
                    } else {
                        TOp::IntSub {
                            dst: d,
                            lhs: l,
                            rhs: r,
                        }
                    }
                }
                BinOp::Mul => {
                    if let Some(k) = rc {
                        TOp::IntMulImm {
                            dst: d,
                            lhs: l,
                            rhs: k,
                        }
                    } else if let Some(k) = lc {
                        TOp::IntMulImm {
                            dst: d,
                            lhs: r,
                            rhs: k,
                        }
                    } else {
                        TOp::IntMul {
                            dst: d,
                            lhs: l,
                            rhs: r,
                        }
                    }
                }
                _ => TOp::IntBin {
                    dst: d,
                    op,
                    lhs: l,
                    rhs: r,
                },
            }
        }
        FastOp::BinFloat64 { dst, op, lhs, rhs } => TOp::F64Bin {
            dst: bank(dst, Bank::F64)?,
            op,
            lhs: bank(lhs, Bank::F64)?,
            rhs: bank(rhs, Bank::F64)?,
        },
        FastOp::BinFloat32 { dst, op, lhs, rhs } => TOp::F32Bin {
            dst: bank(dst, Bank::F32)?,
            op,
            lhs: bank(lhs, Bank::F32)?,
            rhs: bank(rhs, Bank::F32)?,
        },
        FastOp::BinBig { dst, op, lhs, rhs } => TOp::BigBin {
            dst: bank(dst, Bank::Big)?,
            op,
            lhs: bank(lhs, Bank::Big)?,
            rhs: bank(rhs, Bank::Big)?,
        },
        FastOp::BigMulInt {
            dst,
            big,
            int,
            big_first: _,
            take_big,
        } => TOp::BigMulInt {
            dst: bank(dst, Bank::Big)?,
            big: bank(big, Bank::Big)?,
            int: bank(int, Bank::Int)?,
            take_big,
        },
        FastOp::Un { dst, op, src } => {
            let s = reg(src)?;
            let d = reg(dst)?;
            if s.bank != d.bank {
                return None;
            }
            match d.bank {
                Bank::Int => TOp::UnInt {
                    dst: d.idx,
                    op,
                    src: s.idx,
                },
                Bank::Bool => TOp::UnBool {
                    dst: d.idx,
                    op,
                    src: s.idx,
                },
                Bank::F64 => TOp::UnF64 {
                    dst: d.idx,
                    op,
                    src: s.idx,
                },
                Bank::F32 => TOp::UnF32 {
                    dst: d.idx,
                    op,
                    src: s.idx,
                },
                Bank::Big => TOp::UnBig {
                    dst: d.idx,
                    op,
                    src: s.idx,
                },
            }
        }
        FastOp::CmpInt { dst, op, lhs, rhs } => {
            let d = bank(dst, Bank::Bool)?;
            let l = bank(lhs, Bank::Int)?;
            let r = bank(rhs, Bank::Int)?;
            if let Some(k) = int_const.get(rhs as usize).copied().flatten() {
                TOp::CmpIntImm {
                    dst: d,
                    op,
                    lhs: l,
                    rhs: k,
                }
            } else if let Some(k) = int_const.get(lhs as usize).copied().flatten() {
                TOp::CmpIntImm {
                    dst: d,
                    op: flip_cmp(op),
                    lhs: r,
                    rhs: k,
                }
            } else {
                TOp::CmpInt {
                    dst: d,
                    op,
                    lhs: l,
                    rhs: r,
                }
            }
        }
        FastOp::CmpFloat64 { dst, op, lhs, rhs } => TOp::CmpF64 {
            dst: bank(dst, Bank::Bool)?,
            op,
            lhs: bank(lhs, Bank::F64)?,
            rhs: bank(rhs, Bank::F64)?,
        },
        FastOp::CmpFloat32 { dst, op, lhs, rhs } => TOp::CmpF32 {
            dst: bank(dst, Bank::Bool)?,
            op,
            lhs: bank(lhs, Bank::F32)?,
            rhs: bank(rhs, Bank::F32)?,
        },
        FastOp::CmpBig { dst, op, lhs, rhs } => TOp::CmpBig {
            dst: bank(dst, Bank::Bool)?,
            op,
            lhs: bank(lhs, Bank::Big)?,
            rhs: bank(rhs, Bank::Big)?,
        },
        _ => return None,
    };
    Some(op)
}

fn ent_index(base: &[usize; 5], bank: Bank, idx: u32) -> usize {
    base[bank as usize] + idx as usize
}

fn iface_add(m: &mut [u64], words: usize, a: usize, b: usize) {
    if a == b {
        return;
    }
    m[a * words + (b >> 6)] |= 1u64 << (b & 63);
    m[b * words + (a >> 6)] |= 1u64 << (a & 63);
}

fn iface_get(m: &[u64], words: usize, a: usize, b: usize) -> bool {
    (m[a * words + (b >> 6)] >> (b & 63)) & 1 != 0
}

fn bs_set(bits: &mut [u64], i: usize) {
    bits[i >> 6] |= 1u64 << (i & 63);
}

fn bs_clear(bits: &mut [u64], i: usize) {
    bits[i >> 6] &= !(1u64 << (i & 63));
}

fn bs_get(bits: &[u64], i: usize) -> bool {
    (bits[i >> 6] >> (i & 63)) & 1 != 0
}

fn bs_or_into(dst: &mut [u64], src: &[u64]) {
    for (a, b) in dst.iter_mut().zip(src.iter()) {
        *a |= *b;
    }
}

fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn tcopy_dst_ent(c: &TCopy, base: &[usize; 5]) -> usize {
    match *c {
        TCopy::Int { dst, .. } => ent_index(base, Bank::Int, dst),
        TCopy::Bool { dst, .. } => ent_index(base, Bank::Bool, dst),
        TCopy::F64 { dst, .. } => ent_index(base, Bank::F64, dst),
        TCopy::F32 { dst, .. } => ent_index(base, Bank::F32, dst),
        TCopy::BigMove { dst, .. } | TCopy::BigClone { dst, .. } => ent_index(base, Bank::Big, dst),
    }
}

fn tcopy_src_ent(c: &TCopy, base: &[usize; 5]) -> usize {
    match *c {
        TCopy::Int { src, .. } => ent_index(base, Bank::Int, src),
        TCopy::Bool { src, .. } => ent_index(base, Bank::Bool, src),
        TCopy::F64 { src, .. } => ent_index(base, Bank::F64, src),
        TCopy::F32 { src, .. } => ent_index(base, Bank::F32, src),
        TCopy::BigMove { src, .. } | TCopy::BigClone { src, .. } => ent_index(base, Bank::Big, src),
    }
}

/// Result of one data op: `(dst, reads, nreads)` in global entity indices.
fn op_regs(op: &TOp, base: &[usize; 5]) -> (Option<usize>, [usize; 2], usize) {
    let e = |b: Bank, i: u32| ent_index(base, b, i);
    match *op {
        TOp::ConstInt { dst, .. } => (Some(e(Bank::Int, dst)), [0; 2], 0),
        TOp::ConstBool { dst, .. } => (Some(e(Bank::Bool, dst)), [0; 2], 0),
        TOp::ConstF64 { dst, .. } => (Some(e(Bank::F64, dst)), [0; 2], 0),
        TOp::ConstF32 { dst, .. } => (Some(e(Bank::F32, dst)), [0; 2], 0),
        TOp::ConstBig { dst, .. } => (Some(e(Bank::Big, dst)), [0; 2], 0),
        TOp::CopyInt { dst, src } => (Some(e(Bank::Int, dst)), [e(Bank::Int, src), 0], 1),
        TOp::CopyBool { dst, src } => (Some(e(Bank::Bool, dst)), [e(Bank::Bool, src), 0], 1),
        TOp::CopyF64 { dst, src } => (Some(e(Bank::F64, dst)), [e(Bank::F64, src), 0], 1),
        TOp::CopyF32 { dst, src } => (Some(e(Bank::F32, dst)), [e(Bank::F32, src), 0], 1),
        TOp::CopyBig { dst, src } => (Some(e(Bank::Big, dst)), [e(Bank::Big, src), 0], 1),
        TOp::IntAdd { dst, lhs, rhs }
        | TOp::IntSub { dst, lhs, rhs }
        | TOp::IntMul { dst, lhs, rhs } => (
            Some(e(Bank::Int, dst)),
            [e(Bank::Int, lhs), e(Bank::Int, rhs)],
            2,
        ),
        TOp::IntAddImm { dst, lhs, .. }
        | TOp::IntSubImm { dst, lhs, .. }
        | TOp::IntMulImm { dst, lhs, .. } => (Some(e(Bank::Int, dst)), [e(Bank::Int, lhs), 0], 1),
        TOp::IntBin { dst, lhs, rhs, .. } => (
            Some(e(Bank::Int, dst)),
            [e(Bank::Int, lhs), e(Bank::Int, rhs)],
            2,
        ),
        TOp::F64Bin { dst, lhs, rhs, .. } => (
            Some(e(Bank::F64, dst)),
            [e(Bank::F64, lhs), e(Bank::F64, rhs)],
            2,
        ),
        TOp::F32Bin { dst, lhs, rhs, .. } => (
            Some(e(Bank::F32, dst)),
            [e(Bank::F32, lhs), e(Bank::F32, rhs)],
            2,
        ),
        TOp::CmpInt { dst, lhs, rhs, .. } => (
            Some(e(Bank::Bool, dst)),
            [e(Bank::Int, lhs), e(Bank::Int, rhs)],
            2,
        ),
        TOp::CmpIntImm { dst, lhs, .. } => (Some(e(Bank::Bool, dst)), [e(Bank::Int, lhs), 0], 1),
        TOp::CmpF64 { dst, lhs, rhs, .. } => (
            Some(e(Bank::Bool, dst)),
            [e(Bank::F64, lhs), e(Bank::F64, rhs)],
            2,
        ),
        TOp::CmpF32 { dst, lhs, rhs, .. } => (
            Some(e(Bank::Bool, dst)),
            [e(Bank::F32, lhs), e(Bank::F32, rhs)],
            2,
        ),
        TOp::CmpBig { dst, lhs, rhs, .. } => (
            Some(e(Bank::Bool, dst)),
            [e(Bank::Big, lhs), e(Bank::Big, rhs)],
            2,
        ),
        TOp::UnInt { dst, src, .. } => (Some(e(Bank::Int, dst)), [e(Bank::Int, src), 0], 1),
        TOp::UnBool { dst, src, .. } => (Some(e(Bank::Bool, dst)), [e(Bank::Bool, src), 0], 1),
        TOp::UnF64 { dst, src, .. } => (Some(e(Bank::F64, dst)), [e(Bank::F64, src), 0], 1),
        TOp::UnF32 { dst, src, .. } => (Some(e(Bank::F32, dst)), [e(Bank::F32, src), 0], 1),
        TOp::UnBig { dst, src, .. } => (Some(e(Bank::Big, dst)), [e(Bank::Big, src), 0], 1),
        TOp::BigMulInt { dst, big, int, .. } => (
            Some(e(Bank::Big, dst)),
            [e(Bank::Big, big), e(Bank::Int, int)],
            2,
        ),
        TOp::BigBin { dst, lhs, rhs, .. } => (
            Some(e(Bank::Big, dst)),
            [e(Bank::Big, lhs), e(Bank::Big, rhs)],
            2,
        ),
        TOp::CastIntBig { dst, src } => (Some(e(Bank::Big, dst)), [e(Bank::Int, src), 0], 1),
        TOp::Cast { dst, src, from, to } => (Some(e(to, dst)), [e(from, src), 0], 1),
        _ => (None, [0; 2], 0),
    }
}

/// Ops that are pure, total (cannot raise a runtime error) and side-effect
/// free, so block-local scheduling may reorder them freely.
fn op_is_reorder_pure(op: &TOp) -> bool {
    match op {
        TOp::ConstInt { .. }
        | TOp::ConstBool { .. }
        | TOp::ConstF64 { .. }
        | TOp::ConstF32 { .. }
        | TOp::ConstBig { .. }
        | TOp::CopyInt { .. }
        | TOp::CopyBool { .. }
        | TOp::CopyF64 { .. }
        | TOp::CopyF32 { .. }
        | TOp::CopyBig { .. }
        | TOp::IntAdd { .. }
        | TOp::IntAddImm { .. }
        | TOp::IntSub { .. }
        | TOp::IntSubImm { .. }
        | TOp::IntMul { .. }
        | TOp::IntMulImm { .. }
        | TOp::CmpInt { .. }
        | TOp::CmpIntImm { .. }
        | TOp::CmpF64 { .. }
        | TOp::CmpF32 { .. }
        | TOp::CmpBig { .. }
        | TOp::BigMulInt { .. } => true,
        TOp::UnInt { op, .. } => matches!(op, UnOp::Neg | UnOp::Pos | UnOp::Invert),
        TOp::UnBool { op, .. } => matches!(op, UnOp::Not),
        TOp::UnF64 { op, .. } | TOp::UnF32 { op, .. } => matches!(op, UnOp::Neg | UnOp::Pos),
        TOp::F64Bin { op, .. } | TOp::F32Bin { op, .. } => {
            matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
        }
        _ => false,
    }
}

fn term_reads_ent(term: &TTerm, base: &[usize; 5]) -> Vec<usize> {
    let e = |b: Bank, i: u32| ent_index(base, b, i);
    match *term {
        TTerm::Jump { .. } => Vec::new(),
        TTerm::BranchBool { cond, .. } => vec![e(Bank::Bool, cond)],
        TTerm::BranchInt { lhs, rhs, .. } => vec![e(Bank::Int, lhs), e(Bank::Int, rhs)],
        TTerm::BranchIntImm { lhs, .. } => vec![e(Bank::Int, lhs)],
        TTerm::BranchF64 { lhs, rhs, .. } => vec![e(Bank::F64, lhs), e(Bank::F64, rhs)],
        TTerm::BranchF32 { lhs, rhs, .. } => vec![e(Bank::F32, lhs), e(Bank::F32, rhs)],
        TTerm::BranchBig { lhs, rhs, .. } => vec![e(Bank::Big, lhs), e(Bank::Big, rhs)],
        TTerm::ReturnInt(i) => vec![e(Bank::Int, i)],
        TTerm::ReturnBool(i) => vec![e(Bank::Bool, i)],
        TTerm::ReturnBig(i) => vec![e(Bank::Big, i)],
        TTerm::ReturnF64(i) => vec![e(Bank::F64, i)],
        TTerm::ReturnF32(i) => vec![e(Bank::F32, i)],
    }
}

fn term_succs(term: &TTerm) -> Vec<(u32, u32)> {
    match *term {
        TTerm::Jump { target, edge } => vec![(target, edge)],
        TTerm::BranchBool {
            then_block,
            then_edge,
            else_block,
            else_edge,
            ..
        }
        | TTerm::BranchInt {
            then_block,
            then_edge,
            else_block,
            else_edge,
            ..
        }
        | TTerm::BranchIntImm {
            then_block,
            then_edge,
            else_block,
            else_edge,
            ..
        }
        | TTerm::BranchF64 {
            then_block,
            then_edge,
            else_block,
            else_edge,
            ..
        }
        | TTerm::BranchF32 {
            then_block,
            then_edge,
            else_block,
            else_edge,
            ..
        }
        | TTerm::BranchBig {
            then_block,
            then_edge,
            else_block,
            else_edge,
            ..
        } => vec![(then_block, then_edge), (else_block, else_edge)],
        _ => Vec::new(),
    }
}

fn remap_op(op: TOp, remap: &[u32], base: &[usize; 5]) -> TOp {
    let m = |b: Bank, i: u32| remap[ent_index(base, b, i)];
    match op {
        TOp::ConstInt { dst, value } => TOp::ConstInt {
            dst: m(Bank::Int, dst),
            value,
        },
        TOp::ConstBool { dst, value } => TOp::ConstBool {
            dst: m(Bank::Bool, dst),
            value,
        },
        TOp::ConstF64 { dst, value } => TOp::ConstF64 {
            dst: m(Bank::F64, dst),
            value,
        },
        TOp::ConstF32 { dst, value } => TOp::ConstF32 {
            dst: m(Bank::F32, dst),
            value,
        },
        TOp::ConstBig { dst, k } => TOp::ConstBig {
            dst: m(Bank::Big, dst),
            k,
        },
        TOp::CopyInt { dst, src } => TOp::CopyInt {
            dst: m(Bank::Int, dst),
            src: m(Bank::Int, src),
        },
        TOp::CopyBool { dst, src } => TOp::CopyBool {
            dst: m(Bank::Bool, dst),
            src: m(Bank::Bool, src),
        },
        TOp::CopyF64 { dst, src } => TOp::CopyF64 {
            dst: m(Bank::F64, dst),
            src: m(Bank::F64, src),
        },
        TOp::CopyF32 { dst, src } => TOp::CopyF32 {
            dst: m(Bank::F32, dst),
            src: m(Bank::F32, src),
        },
        TOp::CopyBig { dst, src } => TOp::CopyBig {
            dst: m(Bank::Big, dst),
            src: m(Bank::Big, src),
        },
        TOp::IntAdd { dst, lhs, rhs } => TOp::IntAdd {
            dst: m(Bank::Int, dst),
            lhs: m(Bank::Int, lhs),
            rhs: m(Bank::Int, rhs),
        },
        TOp::IntAddImm { dst, lhs, rhs } => TOp::IntAddImm {
            dst: m(Bank::Int, dst),
            lhs: m(Bank::Int, lhs),
            rhs,
        },
        TOp::IntSub { dst, lhs, rhs } => TOp::IntSub {
            dst: m(Bank::Int, dst),
            lhs: m(Bank::Int, lhs),
            rhs: m(Bank::Int, rhs),
        },
        TOp::IntSubImm { dst, lhs, rhs } => TOp::IntSubImm {
            dst: m(Bank::Int, dst),
            lhs: m(Bank::Int, lhs),
            rhs,
        },
        TOp::IntMul { dst, lhs, rhs } => TOp::IntMul {
            dst: m(Bank::Int, dst),
            lhs: m(Bank::Int, lhs),
            rhs: m(Bank::Int, rhs),
        },
        TOp::IntMulImm { dst, lhs, rhs } => TOp::IntMulImm {
            dst: m(Bank::Int, dst),
            lhs: m(Bank::Int, lhs),
            rhs,
        },
        TOp::IntBin { dst, op, lhs, rhs } => TOp::IntBin {
            dst: m(Bank::Int, dst),
            op,
            lhs: m(Bank::Int, lhs),
            rhs: m(Bank::Int, rhs),
        },
        TOp::F64Bin { dst, op, lhs, rhs } => TOp::F64Bin {
            dst: m(Bank::F64, dst),
            op,
            lhs: m(Bank::F64, lhs),
            rhs: m(Bank::F64, rhs),
        },
        TOp::F32Bin { dst, op, lhs, rhs } => TOp::F32Bin {
            dst: m(Bank::F32, dst),
            op,
            lhs: m(Bank::F32, lhs),
            rhs: m(Bank::F32, rhs),
        },
        TOp::CmpInt { dst, op, lhs, rhs } => TOp::CmpInt {
            dst: m(Bank::Bool, dst),
            op,
            lhs: m(Bank::Int, lhs),
            rhs: m(Bank::Int, rhs),
        },
        TOp::CmpIntImm { dst, op, lhs, rhs } => TOp::CmpIntImm {
            dst: m(Bank::Bool, dst),
            op,
            lhs: m(Bank::Int, lhs),
            rhs,
        },
        TOp::CmpF64 { dst, op, lhs, rhs } => TOp::CmpF64 {
            dst: m(Bank::Bool, dst),
            op,
            lhs: m(Bank::F64, lhs),
            rhs: m(Bank::F64, rhs),
        },
        TOp::CmpF32 { dst, op, lhs, rhs } => TOp::CmpF32 {
            dst: m(Bank::Bool, dst),
            op,
            lhs: m(Bank::F32, lhs),
            rhs: m(Bank::F32, rhs),
        },
        TOp::CmpBig { dst, op, lhs, rhs } => TOp::CmpBig {
            dst: m(Bank::Bool, dst),
            op,
            lhs: m(Bank::Big, lhs),
            rhs: m(Bank::Big, rhs),
        },
        TOp::UnInt { dst, op, src } => TOp::UnInt {
            dst: m(Bank::Int, dst),
            op,
            src: m(Bank::Int, src),
        },
        TOp::UnBool { dst, op, src } => TOp::UnBool {
            dst: m(Bank::Bool, dst),
            op,
            src: m(Bank::Bool, src),
        },
        TOp::UnF64 { dst, op, src } => TOp::UnF64 {
            dst: m(Bank::F64, dst),
            op,
            src: m(Bank::F64, src),
        },
        TOp::UnF32 { dst, op, src } => TOp::UnF32 {
            dst: m(Bank::F32, dst),
            op,
            src: m(Bank::F32, src),
        },
        TOp::UnBig { dst, op, src } => TOp::UnBig {
            dst: m(Bank::Big, dst),
            op,
            src: m(Bank::Big, src),
        },
        TOp::BigMulInt {
            dst,
            big,
            int,
            take_big,
        } => {
            let dst2 = m(Bank::Big, dst);
            let big2 = m(Bank::Big, big);
            TOp::BigMulInt {
                dst: dst2,
                big: big2,
                int: m(Bank::Int, int),
                take_big: take_big || dst2 == big2,
            }
        }
        TOp::BigBin { dst, op, lhs, rhs } => TOp::BigBin {
            dst: m(Bank::Big, dst),
            op,
            lhs: m(Bank::Big, lhs),
            rhs: m(Bank::Big, rhs),
        },
        TOp::CastIntBig { dst, src } => TOp::CastIntBig {
            dst: m(Bank::Big, dst),
            src: m(Bank::Int, src),
        },
        TOp::Cast { dst, src, from, to } => TOp::Cast {
            dst: m(to, dst),
            src: m(from, src),
            from,
            to,
        },
        other => other,
    }
}

fn remap_term(term: TTerm, remap: &[u32], base: &[usize; 5]) -> TTerm {
    let m = |b: Bank, i: u32| remap[ent_index(base, b, i)];
    match term {
        TTerm::Jump { target, edge } => TTerm::Jump { target, edge },
        TTerm::BranchBool {
            cond,
            then_block,
            then_edge,
            else_block,
            else_edge,
        } => TTerm::BranchBool {
            cond: m(Bank::Bool, cond),
            then_block,
            then_edge,
            else_block,
            else_edge,
        },
        TTerm::BranchInt {
            op,
            lhs,
            rhs,
            then_block,
            then_edge,
            else_block,
            else_edge,
        } => TTerm::BranchInt {
            op,
            lhs: m(Bank::Int, lhs),
            rhs: m(Bank::Int, rhs),
            then_block,
            then_edge,
            else_block,
            else_edge,
        },
        TTerm::BranchIntImm {
            op,
            lhs,
            rhs,
            then_block,
            then_edge,
            else_block,
            else_edge,
        } => TTerm::BranchIntImm {
            op,
            lhs: m(Bank::Int, lhs),
            rhs,
            then_block,
            then_edge,
            else_block,
            else_edge,
        },
        TTerm::BranchF64 {
            op,
            lhs,
            rhs,
            then_block,
            then_edge,
            else_block,
            else_edge,
        } => TTerm::BranchF64 {
            op,
            lhs: m(Bank::F64, lhs),
            rhs: m(Bank::F64, rhs),
            then_block,
            then_edge,
            else_block,
            else_edge,
        },
        TTerm::BranchF32 {
            op,
            lhs,
            rhs,
            then_block,
            then_edge,
            else_block,
            else_edge,
        } => TTerm::BranchF32 {
            op,
            lhs: m(Bank::F32, lhs),
            rhs: m(Bank::F32, rhs),
            then_block,
            then_edge,
            else_block,
            else_edge,
        },
        TTerm::BranchBig {
            op,
            lhs,
            rhs,
            then_block,
            then_edge,
            else_block,
            else_edge,
        } => TTerm::BranchBig {
            op,
            lhs: m(Bank::Big, lhs),
            rhs: m(Bank::Big, rhs),
            then_block,
            then_edge,
            else_block,
            else_edge,
        },
        TTerm::ReturnInt(i) => TTerm::ReturnInt(m(Bank::Int, i)),
        TTerm::ReturnBool(i) => TTerm::ReturnBool(m(Bank::Bool, i)),
        TTerm::ReturnBig(i) => TTerm::ReturnBig(m(Bank::Big, i)),
        TTerm::ReturnF64(i) => TTerm::ReturnF64(m(Bank::F64, i)),
        TTerm::ReturnF32(i) => TTerm::ReturnF32(m(Bank::F32, i)),
    }
}

fn remap_tcopy(c: TCopy, dst: u32, src: u32) -> TCopy {
    match c {
        TCopy::Int { .. } => TCopy::Int { dst, src },
        TCopy::Bool { .. } => TCopy::Bool { dst, src },
        TCopy::F64 { .. } => TCopy::F64 { dst, src },
        TCopy::F32 { .. } => TCopy::F32 { dst, src },
        TCopy::BigMove { .. } => TCopy::BigMove { dst, src },
        TCopy::BigClone { .. } => TCopy::BigClone { dst, src },
    }
}

/// Schedule phi-source definitions after the last use of the phi they feed
/// (so the copy can be coalesced), then coalesce non-interfering phi copies
/// with SSA liveness and interference.  Returns the compacted register counts.
fn coalesce_and_schedule(
    blocks: &mut [TBlock],
    edges: &mut [TEdge],
    counts: &[usize; 5],
    param_regs: &mut [TReg],
) -> [usize; 5] {
    let n: usize = counts.iter().sum();
    if n == 0 || n > 4096 {
        return *counts;
    }
    let base = [
        0,
        counts[0],
        counts[0] + counts[1],
        counts[0] + counts[1] + counts[2],
        counts[0] + counts[1] + counts[2] + counts[3],
    ];
    let bcount = blocks.len();
    let mut out_edges: Vec<Vec<u32>> = vec![Vec::new(); bcount];
    for (bi, b) in blocks.iter().enumerate() {
        for (_, edge) in term_succs(&b.term) {
            out_edges[bi].push(edge);
        }
    }

    // 1) Targeted sinking of phi-source definitions.
    for bi in 0..bcount {
        // Reordering parallel-phi copies can swap two definitions back and
        // forth forever (e.g. a two-value swap cycle where each copy's last
        // use is the other copy).  Sinking is only a coalescing aid, so bound
        // the total moves per block and keep the final schedule.
        let mut moves = 0usize;
        let max_moves = blocks[bi]
            .ops
            .len()
            .saturating_mul(blocks[bi].ops.len().saturating_add(1));
        loop {
            if moves >= max_moves {
                break;
            }
            let mut moved = false;
            let candidates: Vec<(usize, usize)> = out_edges[bi]
                .iter()
                .flat_map(|&e| edges[e as usize].copies.iter())
                .map(|c| (tcopy_dst_ent(c, &base), tcopy_src_ent(c, &base)))
                .collect();
            for (d, v) in candidates {
                let Some(p) = blocks[bi]
                    .ops
                    .iter()
                    .position(|op| op_regs(op, &base).0 == Some(v))
                else {
                    continue;
                };
                let mut last_use: Option<usize> = None;
                for (qi, op) in blocks[bi].ops.iter().enumerate() {
                    if qi == p {
                        continue;
                    }
                    let (_, reads, nr) = op_regs(op, &base);
                    if (0..nr).any(|k| reads[k] == d) {
                        last_use = Some(qi);
                    }
                }
                let Some(u) = last_use else { continue };
                if u <= p {
                    continue;
                }
                if !op_is_reorder_pure(&blocks[bi].ops[p]) {
                    continue;
                }
                let mut ok = true;
                for k in (p + 1)..=u {
                    let op = &blocks[bi].ops[k];
                    if !op_is_reorder_pure(op) {
                        ok = false;
                        break;
                    }
                    let (_, reads, nr) = op_regs(op, &base);
                    if (0..nr).any(|j| reads[j] == v) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let op = blocks[bi].ops.remove(p);
                blocks[bi].ops.insert(u, op);
                moved = true;
                moves += 1;
                break;
            }
            if !moved {
                break;
            }
        }
    }

    // 2) Liveness over entities.
    let words = (n + 63) / 64;
    let mut succs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); bcount];
    let mut phi_defs: Vec<Vec<usize>> = vec![Vec::new(); bcount];
    let mut edge_srcs: Vec<Vec<usize>> = vec![Vec::new(); edges.len()];
    let mut edge_target: Vec<Option<usize>> = vec![None; edges.len()];
    for bi in 0..bcount {
        for (t, e) in term_succs(&blocks[bi].term) {
            succs[bi].push((t as usize, e as usize));
            edge_target[e as usize] = Some(t as usize);
        }
    }
    for e in 0..edges.len() {
        for c in &edges[e].copies {
            edge_srcs[e].push(tcopy_src_ent(c, &base));
            if let Some(t) = edge_target[e] {
                let d = tcopy_dst_ent(c, &base);
                if !phi_defs[t].contains(&d) {
                    phi_defs[t].push(d);
                }
            }
        }
    }
    let mut block_use: Vec<Vec<u64>> = vec![vec![0u64; words]; bcount];
    let mut block_def: Vec<Vec<u64>> = vec![vec![0u64; words]; bcount];
    for bi in 0..bcount {
        let mut defined = vec![0u64; words];
        for &d in &phi_defs[bi] {
            bs_set(&mut defined, d);
        }
        let mut used = vec![0u64; words];
        for op in &blocks[bi].ops {
            let (dst, reads, nr) = op_regs(op, &base);
            for k in 0..nr {
                let r = reads[k];
                if !bs_get(&defined, r) {
                    bs_set(&mut used, r);
                }
            }
            if let Some(d) = dst {
                bs_set(&mut defined, d);
            }
        }
        for r in term_reads_ent(&blocks[bi].term, &base) {
            if !bs_get(&defined, r) {
                bs_set(&mut used, r);
            }
        }
        block_use[bi] = used;
        let mut defs = vec![0u64; words];
        for &d in &phi_defs[bi] {
            bs_set(&mut defs, d);
        }
        for op in &blocks[bi].ops {
            if let Some(d) = op_regs(op, &base).0 {
                bs_set(&mut defs, d);
            }
        }
        block_def[bi] = defs;
    }
    let mut live_in: Vec<Vec<u64>> = vec![vec![0u64; words]; bcount];
    let mut live_out: Vec<Vec<u64>> = vec![vec![0u64; words]; bcount];
    loop {
        let mut changed = false;
        for bi in (0..bcount).rev() {
            let mut out = vec![0u64; words];
            for &(s, e) in &succs[bi] {
                bs_or_into(&mut out, &live_in[s]);
                for &src in &edge_srcs[e] {
                    bs_set(&mut out, src);
                }
            }
            let mut inn = block_use[bi].clone();
            for w in 0..n {
                if bs_get(&out, w) && !bs_get(&block_def[bi], w) {
                    bs_set(&mut inn, w);
                }
            }
            if inn != live_in[bi] || out != live_out[bi] {
                live_in[bi] = inn;
                live_out[bi] = out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 3) Interference matrix.
    let mut interf = vec![0u64; n * words];
    for bi in 0..bcount {
        let mut live = live_out[bi].clone();
        for r in term_reads_ent(&blocks[bi].term, &base) {
            bs_set(&mut live, r);
        }
        for op in blocks[bi].ops.iter().rev() {
            let (dst, reads, nr) = op_regs(op, &base);
            if let Some(d) = dst {
                for w in 0..n {
                    if bs_get(&live, w) {
                        iface_add(&mut interf, words, d, w);
                    }
                }
                bs_clear(&mut live, d);
            }
            for k in 0..nr {
                bs_set(&mut live, reads[k]);
            }
        }
    }
    for bi in 0..bcount {
        let defs = &phi_defs[bi];
        for i in 0..defs.len() {
            for j in (i + 1)..defs.len() {
                iface_add(&mut interf, words, defs[i], defs[j]);
            }
        }
        for &d in defs {
            for w in 0..n {
                if bs_get(&live_in[bi], w) {
                    iface_add(&mut interf, words, d, w);
                }
            }
        }
    }
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for e in 0..edges.len() {
        let pairs: Vec<(usize, usize)> = edges[e]
            .copies
            .iter()
            .map(|c| (tcopy_dst_ent(c, &base), tcopy_src_ent(c, &base)))
            .collect();
        for i in 0..pairs.len() {
            for j in 0..pairs.len() {
                if i != j {
                    iface_add(&mut interf, words, pairs[i].0, pairs[j].1);
                }
            }
        }
        candidates.extend(pairs);
    }

    // 4) Greedy copy coalescing.
    let mut parent: Vec<usize> = (0..n).collect();
    for (d, s) in candidates {
        let ra = find_root(&mut parent, d);
        let rb = find_root(&mut parent, s);
        if ra == rb {
            continue;
        }
        let ga: Vec<usize> = (0..n)
            .filter(|&x| find_root(&mut parent, x) == ra)
            .collect();
        let gb: Vec<usize> = (0..n)
            .filter(|&x| find_root(&mut parent, x) == rb)
            .collect();
        let mut ok = true;
        'check: for &x in &ga {
            for &y in &gb {
                if iface_get(&interf, words, x, y) {
                    ok = false;
                    break 'check;
                }
            }
        }
        if ok {
            parent[rb] = ra;
        }
    }

    // 5) Compact register numbering and rewrite.
    let bank_of_ent = |e: usize| -> usize {
        if e < base[1] {
            0
        } else if e < base[2] {
            1
        } else if e < base[3] {
            2
        } else if e < base[4] {
            3
        } else {
            4
        }
    };
    let mut next_for_root = vec![u32::MAX; n];
    let mut remap = vec![0u32; n];
    let mut new_counts = [0usize; 5];
    for e in 0..n {
        let r = find_root(&mut parent, e);
        if next_for_root[r] == u32::MAX {
            let b = bank_of_ent(e);
            next_for_root[r] = new_counts[b] as u32;
            new_counts[b] += 1;
        }
        remap[e] = next_for_root[r];
    }
    for b in blocks.iter_mut() {
        let mut newops = Vec::with_capacity(b.ops.len());
        for &op in &b.ops {
            let nop = remap_op(op, &remap, &base);
            let noop = match nop {
                TOp::CopyInt { dst, src }
                | TOp::CopyBool { dst, src }
                | TOp::CopyF64 { dst, src }
                | TOp::CopyF32 { dst, src }
                | TOp::CopyBig { dst, src } => dst == src,
                TOp::Cast { dst, src, from, to } => dst == src && from == to,
                _ => false,
            };
            if !noop {
                newops.push(nop);
            }
        }
        b.ops = newops;
        b.term = remap_term(b.term, &remap, &base);
    }
    for edge in edges.iter_mut() {
        let mut newcopies = Vec::with_capacity(edge.copies.len());
        for &c in &edge.copies {
            let d = remap[tcopy_dst_ent(&c, &base)];
            let s = remap[tcopy_src_ent(&c, &base)];
            if d != s {
                newcopies.push(remap_tcopy(c, d, s));
            }
        }
        edge.copies = newcopies;
    }
    for p in param_regs.iter_mut() {
        let old = ent_index(&base, p.bank, p.idx);
        p.idx = remap[old];
    }
    new_counts
}

fn compile_fast_typed(
    func: &Function,
    blocks: &[CompiledBlock],
    edges: &[PhiEdge],
    consts: &[PreConst],
    uses: &[u32],
) -> Option<FastTypedFunction> {
    let mut counts = [0usize; 5];
    let mut regs = Vec::with_capacity(func.values.len());
    for v in &func.values {
        let bank = bank_of(&v.ty)?;
        let idx = counts[bank as usize] as u32;
        counts[bank as usize] += 1;
        regs.push(TReg { bank, idx });
    }
    let reg = |v: u32| -> Option<TReg> { regs.get(v as usize).copied() };
    let n = func.values.len();
    let mut int_const: Vec<Option<i64>> = vec![None; n];
    for (v, val) in func.values.iter().enumerate() {
        if let Inst::Const(Const::Int(i)) = &val.inst {
            int_const[v] = Some(*i);
        }
    }
    let mut tedges = Vec::with_capacity(edges.len());
    for e in edges {
        // Simultaneous copies need a temporary holding all source values.
        // Those edges are rare, so they stay on the checked TVal executor.
        if e.simultaneous {
            return None;
        }
        let mut copies = Vec::with_capacity(e.copies.len());
        for c in &e.copies {
            if c.src == u32::MAX {
                return None;
            }
            let s = reg(c.src)?;
            let d = reg(c.dst)?;
            if s.bank != d.bank {
                return None;
            }
            if s.idx == d.idx {
                continue;
            }
            copies.push(match d.bank {
                Bank::Int => TCopy::Int {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::Bool => TCopy::Bool {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::F64 => TCopy::F64 {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::F32 => TCopy::F32 {
                    dst: d.idx,
                    src: s.idx,
                },
                Bank::Big => {
                    if c.move_src {
                        TCopy::BigMove {
                            dst: d.idx,
                            src: s.idx,
                        }
                    } else {
                        TCopy::BigClone {
                            dst: d.idx,
                            src: s.idx,
                        }
                    }
                }
            });
        }
        tedges.push(TEdge { copies });
    }

    let mut big_consts: Vec<BigInt> = Vec::new();
    let mut raw_blocks: Vec<TBlock> = Vec::with_capacity(blocks.len());
    for cb in blocks.iter() {
        let mut fused_cmp_idx: Option<usize> = None;
        let term: TTerm = match cb.term {
            FastTerm::Br { target, edge } => TTerm::Jump { target, edge },
            FastTerm::CondBr {
                cond,
                then_block,
                then_edge,
                else_block,
                else_edge,
            } => {
                let mut fused: Option<TTerm> = None;
                if uses.get(cond as usize).copied().unwrap_or(0) == 1 {
                    for (oi, &fop) in cb.ops.iter().enumerate() {
                        let dst = match fop {
                            FastOp::CmpInt { dst, .. }
                            | FastOp::CmpFloat64 { dst, .. }
                            | FastOp::CmpFloat32 { dst, .. }
                            | FastOp::CmpBig { dst, .. } => dst,
                            _ => continue,
                        };
                        if dst != cond {
                            continue;
                        }
                        let candidate = match fop {
                            FastOp::CmpInt { op, lhs, rhs, .. } => {
                                let l = reg(lhs)?;
                                let r = reg(rhs)?;
                                if l.bank != Bank::Int || r.bank != Bank::Int {
                                    return None;
                                }
                                if let Some(k) = int_const.get(rhs as usize).copied().flatten() {
                                    TTerm::BranchIntImm {
                                        op,
                                        lhs: l.idx,
                                        rhs: k,
                                        then_block,
                                        then_edge,
                                        else_block,
                                        else_edge,
                                    }
                                } else if let Some(k) =
                                    int_const.get(lhs as usize).copied().flatten()
                                {
                                    TTerm::BranchIntImm {
                                        op: flip_cmp(op),
                                        lhs: r.idx,
                                        rhs: k,
                                        then_block,
                                        then_edge,
                                        else_block,
                                        else_edge,
                                    }
                                } else {
                                    TTerm::BranchInt {
                                        op,
                                        lhs: l.idx,
                                        rhs: r.idx,
                                        then_block,
                                        then_edge,
                                        else_block,
                                        else_edge,
                                    }
                                }
                            }
                            FastOp::CmpFloat64 { op, lhs, rhs, .. } => {
                                let l = reg(lhs)?;
                                let r = reg(rhs)?;
                                if l.bank != Bank::F64 || r.bank != Bank::F64 {
                                    return None;
                                }
                                TTerm::BranchF64 {
                                    op,
                                    lhs: l.idx,
                                    rhs: r.idx,
                                    then_block,
                                    then_edge,
                                    else_block,
                                    else_edge,
                                }
                            }
                            FastOp::CmpFloat32 { op, lhs, rhs, .. } => {
                                let l = reg(lhs)?;
                                let r = reg(rhs)?;
                                if l.bank != Bank::F32 || r.bank != Bank::F32 {
                                    return None;
                                }
                                TTerm::BranchF32 {
                                    op,
                                    lhs: l.idx,
                                    rhs: r.idx,
                                    then_block,
                                    then_edge,
                                    else_block,
                                    else_edge,
                                }
                            }
                            FastOp::CmpBig { op, lhs, rhs, .. } => {
                                let l = reg(lhs)?;
                                let r = reg(rhs)?;
                                if l.bank != Bank::Big || r.bank != Bank::Big {
                                    return None;
                                }
                                TTerm::BranchBig {
                                    op,
                                    lhs: l.idx,
                                    rhs: r.idx,
                                    then_block,
                                    then_edge,
                                    else_block,
                                    else_edge,
                                }
                            }
                            _ => unreachable!(),
                        };
                        fused_cmp_idx = Some(oi);
                        fused = Some(candidate);
                        break;
                    }
                }
                match fused {
                    Some(t) => t,
                    None => {
                        let c = reg(cond)?;
                        if c.bank != Bank::Bool {
                            return None;
                        }
                        TTerm::BranchBool {
                            cond: c.idx,
                            then_block,
                            then_edge,
                            else_block,
                            else_edge,
                        }
                    }
                }
            }
            FastTerm::Return(Some(v)) => {
                let r = reg(v)?;
                match r.bank {
                    Bank::Int => TTerm::ReturnInt(r.idx),
                    Bank::Bool => TTerm::ReturnBool(r.idx),
                    Bank::Big => TTerm::ReturnBig(r.idx),
                    Bank::F64 => TTerm::ReturnF64(r.idx),
                    Bank::F32 => TTerm::ReturnF32(r.idx),
                }
            }
            _ => return None,
        };
        let mut ops = Vec::with_capacity(cb.ops.len());
        for (oi, &fop) in cb.ops.iter().enumerate() {
            if Some(oi) == fused_cmp_idx {
                continue;
            }
            ops.push(compile_tir_op(
                fop,
                &regs,
                &int_const,
                consts,
                &mut big_consts,
            )?);
        }
        raw_blocks.push(TBlock { ops, term });
    }
    let mut param_regs = func
        .params
        .iter()
        .map(|p| reg(*p))
        .collect::<Option<Vec<_>>>()?;
    let counts = coalesce_and_schedule(&mut raw_blocks, &mut tedges, &counts, &mut param_regs);

    // Lower to a flat instruction stream: register coalescing has usually
    // emptied the loop back edges, and an increment feeding the branch is
    // folded into a single compare-and-branch superinstruction.
    let bcount = raw_blocks.len();
    let mut fuse = vec![false; bcount];
    for bi in 0..bcount {
        if let Some(&TOp::IntAddImm { dst, .. }) = raw_blocks[bi].ops.last() {
            fuse[bi] = match raw_blocks[bi].term {
                TTerm::BranchIntImm { lhs, .. } | TTerm::BranchInt { lhs, .. } => lhs == dst,
                _ => false,
            };
        }
    }
    // A block ending in `acc op= x; iv += k; branch(iv)` fuses one step further
    // into a single loop-step superinstruction.  The second-to-last op still
    // executes before the increment and branch, in program order.
    let mut triple = vec![false; bcount];
    for bi in 0..bcount {
        if !fuse[bi] {
            continue;
        }
        let len = raw_blocks[bi].ops.len();
        if len < 2 {
            continue;
        }
        let prev = &raw_blocks[bi].ops[len - 2];
        triple[bi] = match raw_blocks[bi].term {
            TTerm::BranchIntImm { .. } => {
                matches!(prev, TOp::IntAdd { .. } | TOp::BigMulInt { .. })
            }
            TTerm::BranchInt { .. } => matches!(prev, TOp::IntAdd { .. }),
            _ => false,
        };
    }
    let edge_code = |e: u32| -> u32 {
        if tedges[e as usize].copies.is_empty() {
            NO_EDGE
        } else {
            e
        }
    };
    let mut block_pc = vec![0u32; bcount];
    let mut total = 0usize;
    for bi in 0..bcount {
        block_pc[bi] = total as u32;
        let n_ops = raw_blocks[bi].ops.len() - usize::from(fuse[bi]) - usize::from(triple[bi]);
        let emit_term = match raw_blocks[bi].term {
            TTerm::Jump { target, edge } => {
                !(bi + 1 < bcount
                    && target as usize == bi + 1
                    && tedges[edge as usize].copies.is_empty())
            }
            _ => true,
        };
        total += n_ops + usize::from(emit_term);
    }
    let mut code: Vec<TOp> = Vec::with_capacity(total);
    for bi in 0..bcount {
        let b = &raw_blocks[bi];
        let n_ops = b.ops.len() - usize::from(fuse[bi]) - usize::from(triple[bi]);
        code.extend_from_slice(&b.ops[..n_ops]);
        let tpc = |blk: u32| block_pc[blk as usize];
        match b.term {
            TTerm::Jump { target, edge } => {
                if bi + 1 < bcount
                    && target as usize == bi + 1
                    && tedges[edge as usize].copies.is_empty()
                {
                    // Fall through to the next block.
                } else {
                    code.push(TOp::Jump {
                        target: tpc(target),
                        edge: edge_code(edge),
                    });
                }
            }
            TTerm::BranchBool {
                cond,
                then_block,
                then_edge,
                else_block,
                else_edge,
            } => code.push(TOp::BranchBool {
                cond,
                then_pc: tpc(then_block),
                then_edge: edge_code(then_edge),
                else_pc: tpc(else_block),
                else_edge: edge_code(else_edge),
            }),
            TTerm::BranchInt {
                op,
                lhs,
                rhs,
                then_block,
                then_edge,
                else_block,
                else_edge,
            } => {
                if fuse[bi] {
                    let TOp::IntAddImm {
                        dst,
                        lhs: add_lhs,
                        rhs: add,
                    } = b.ops[n_ops + usize::from(triple[bi])]
                    else {
                        unreachable!("fused block must end in IntAddImm")
                    };
                    if triple[bi] {
                        let TOp::IntAdd {
                            dst: acc_dst,
                            lhs: acc_lhs,
                            rhs: acc_rhs,
                        } = b.ops[n_ops]
                        else {
                            unreachable!("triple-fused block must precede IntAddImm with IntAdd")
                        };
                        code.push(TOp::IntAddAddImmBranchInt {
                            acc_dst,
                            acc_lhs,
                            acc_rhs,
                            iv_dst: dst,
                            iv_lhs: add_lhs,
                            add,
                            op,
                            limit: rhs,
                            then_pc: tpc(then_block),
                            then_edge: edge_code(then_edge),
                            else_pc: tpc(else_block),
                            else_edge: edge_code(else_edge),
                        });
                    } else {
                        code.push(TOp::AddImmBranchInt {
                            dst,
                            lhs: add_lhs,
                            add,
                            op,
                            rhs,
                            then_pc: tpc(then_block),
                            then_edge: edge_code(then_edge),
                            else_pc: tpc(else_block),
                            else_edge: edge_code(else_edge),
                        });
                    }
                } else {
                    code.push(TOp::BranchInt {
                        op,
                        lhs,
                        rhs,
                        then_pc: tpc(then_block),
                        then_edge: edge_code(then_edge),
                        else_pc: tpc(else_block),
                        else_edge: edge_code(else_edge),
                    });
                }
            }
            TTerm::BranchIntImm {
                op,
                lhs,
                rhs,
                then_block,
                then_edge,
                else_block,
                else_edge,
            } => {
                if fuse[bi] {
                    let TOp::IntAddImm {
                        dst,
                        lhs: add_lhs,
                        rhs: add,
                    } = b.ops[n_ops + usize::from(triple[bi])]
                    else {
                        unreachable!("fused block must end in IntAddImm")
                    };
                    if triple[bi] {
                        match b.ops[n_ops] {
                            TOp::IntAdd {
                                dst: acc_dst,
                                lhs: acc_lhs,
                                rhs: acc_rhs,
                            } => code.push(TOp::IntAddAddImmBranchIntImm {
                                acc_dst,
                                acc_lhs,
                                acc_rhs,
                                iv_dst: dst,
                                iv_lhs: add_lhs,
                                add,
                                op,
                                limit: rhs,
                                then_pc: tpc(then_block),
                                then_edge: edge_code(then_edge),
                                else_pc: tpc(else_block),
                                else_edge: edge_code(else_edge),
                            }),
                            TOp::BigMulInt {
                                dst: big_dst,
                                big,
                                int,
                                take_big,
                            } => code.push(TOp::BigMulIntAddImmBranchIntImm {
                                dst: big_dst,
                                big,
                                int,
                                take_big,
                                iv_dst: dst,
                                iv_lhs: add_lhs,
                                add,
                                op,
                                limit: rhs,
                                then_pc: tpc(then_block),
                                then_edge: edge_code(then_edge),
                                else_pc: tpc(else_block),
                                else_edge: edge_code(else_edge),
                            }),
                            _ => unreachable!(
                                "triple-fused block must precede IntAddImm with IntAdd or BigMulInt"
                            ),
                        }
                    } else {
                        code.push(TOp::AddImmBranchIntImm {
                            dst,
                            lhs: add_lhs,
                            add,
                            op,
                            rhs,
                            then_pc: tpc(then_block),
                            then_edge: edge_code(then_edge),
                            else_pc: tpc(else_block),
                            else_edge: edge_code(else_edge),
                        });
                    }
                } else {
                    code.push(TOp::BranchIntImm {
                        op,
                        lhs,
                        rhs,
                        then_pc: tpc(then_block),
                        then_edge: edge_code(then_edge),
                        else_pc: tpc(else_block),
                        else_edge: edge_code(else_edge),
                    });
                }
            }
            TTerm::BranchF64 {
                op,
                lhs,
                rhs,
                then_block,
                then_edge,
                else_block,
                else_edge,
            } => code.push(TOp::BranchF64 {
                op,
                lhs,
                rhs,
                then_pc: tpc(then_block),
                then_edge: edge_code(then_edge),
                else_pc: tpc(else_block),
                else_edge: edge_code(else_edge),
            }),
            TTerm::BranchF32 {
                op,
                lhs,
                rhs,
                then_block,
                then_edge,
                else_block,
                else_edge,
            } => code.push(TOp::BranchF32 {
                op,
                lhs,
                rhs,
                then_pc: tpc(then_block),
                then_edge: edge_code(then_edge),
                else_pc: tpc(else_block),
                else_edge: edge_code(else_edge),
            }),
            TTerm::BranchBig {
                op,
                lhs,
                rhs,
                then_block,
                then_edge,
                else_block,
                else_edge,
            } => code.push(TOp::BranchBig {
                op,
                lhs,
                rhs,
                then_pc: tpc(then_block),
                then_edge: edge_code(then_edge),
                else_pc: tpc(else_block),
                else_edge: edge_code(else_edge),
            }),
            TTerm::ReturnInt(i) => code.push(TOp::ReturnInt(i)),
            TTerm::ReturnBool(i) => code.push(TOp::ReturnBool(i)),
            TTerm::ReturnBig(i) => code.push(TOp::ReturnBig(i)),
            TTerm::ReturnF64(i) => code.push(TOp::ReturnF64(i)),
            TTerm::ReturnF32(i) => code.push(TOp::ReturnF32(i)),
        }
    }
    debug_assert_eq!(code.len(), total);
    Some(FastTypedFunction {
        ints: counts[0],
        bools: counts[1],
        bigs: counts[2],
        f64s: counts[3],
        f32s: counts[4],
        param_regs,
        code,
        edges: tedges,
        big_consts,
    })
}

fn compile_function(module: &Module, idx: usize) -> CompiledFunction {
    let func = &module.funcs[idx];
    let mut consts: Vec<PreConst> = Vec::new();
    let mut blocks: Vec<CompiledBlock> = Vec::with_capacity(func.blocks.len());
    let mut edges: Vec<PhiEdge> = Vec::new();
    let uses = value_use_counts(func);
    let (fused_bigmul, skip_op) = find_bigmul_int_fusions(func, &uses);
    for (bi, block) in func.blocks.iter().enumerate() {
        let mut ops = Vec::with_capacity(block.insts.len());
        for &v in &block.insts {
            let val = &func.values[v as usize];
            let dst = v;
            if matches!(val.inst, Inst::Phi(_)) {
                continue;
            }
            if skip_op.get(v as usize).copied().unwrap_or(false) {
                continue;
            }
            let op = match &val.inst {
                Inst::Const(c) => match c {
                    Const::Int(i) => FastOp::ConstInt { dst, value: *i },
                    Const::Bool(b) => FastOp::ConstBool { dst, value: *b },
                    Const::Float64(x) => FastOp::ConstFloat64 { dst, value: *x },
                    Const::Float32(x) => FastOp::ConstFloat32 { dst, value: *x },
                    other => {
                        let k = consts.len() as u32;
                        consts.push(match other {
                            Const::BigInt(s) => match parse_bigint(s) {
                                Ok(b) => PreConst::Value(Value::BigInt(b)),
                                Err(_) => PreConst::BadBigInt(s.clone()),
                            },
                            other => PreConst::Value(
                                Value::from_const(other)
                                    .expect("non-bigint constants are infallible"),
                            ),
                        });
                        FastOp::Const { dst, k }
                    }
                },
                Inst::Copy(src) => FastOp::Copy { dst, src: *src },
                Inst::Cast { value, to } => {
                    if matches!(to, Ty::BigInt)
                        && matches!(func.values[*value as usize].ty, Ty::Int)
                    {
                        FastOp::CastIntBig { dst, src: *value }
                    } else {
                        match compile_cast_kind(to) {
                            Some(kind) => FastOp::Cast {
                                dst,
                                src: *value,
                                to: kind,
                            },
                            None => FastOp::Slow { dst, vid: v },
                        }
                    }
                }
                Inst::Bin { op, lhs, rhs } => match fused_bigmul.get(v as usize).and_then(|f| *f) {
                    Some(f) => FastOp::BigMulInt {
                        dst,
                        big: f.big,
                        int: f.int,
                        big_first: f.big_first,
                        take_big: f.take_big,
                    },
                    None => compile_bin(func, dst, *op, *lhs, *rhs),
                },
                Inst::Un { op, value } => FastOp::Un {
                    dst,
                    op: *op,
                    src: *value,
                },
                Inst::Cmp { op, lhs, rhs } => compile_cmp(func, dst, *op, *lhs, *rhs),
                Inst::Free(u) => FastOp::Free { dst, src: *u },
                _ => FastOp::Slow { dst, vid: v },
            };
            ops.push(op);
        }
        let from = bi as BlockId;
        let term = match &block.term {
            Term::Br(target) => {
                let edge = edges.len() as u32;
                edges.push(build_edge(func, from, *target));
                FastTerm::Br {
                    target: *target,
                    edge,
                }
            }
            Term::CondBr {
                cond,
                then_block,
                else_block,
            } => {
                let then_edge = edges.len() as u32;
                edges.push(build_edge(func, from, *then_block));
                let else_edge = edges.len() as u32;
                edges.push(build_edge(func, from, *else_block));
                FastTerm::CondBr {
                    cond: *cond,
                    then_block: *then_block,
                    then_edge,
                    else_block: *else_block,
                    else_edge,
                }
            }
            Term::Return(v) => FastTerm::Return(*v),
            Term::Throw(v) => FastTerm::Throw(*v),
            Term::Unreachable => FastTerm::Unreachable,
        };
        blocks.push(CompiledBlock {
            entry_has_phis: !leading_phis(func, from).is_empty(),
            ops,
            term,
        });
    }
    mark_phi_moves(func, &mut edges);
    // The compact typed-slot executor is used only for verified functions
    // whose every value, parameter and return has a scalar machine type and
    // whose operations are all handled directly by that executor.  The module
    // verification result is applied in `CompiledModule::compile`.
    let mut typed = is_scalar_ty(&func.ret_ty)
        && func
            .params
            .iter()
            .all(|p| is_scalar_ty(&func.values[*p as usize].ty))
        && func.values.iter().all(|v| is_scalar_ty(&v.ty));
    if typed {
        'eligibility: for b in &blocks {
            if !matches!(
                b.term,
                FastTerm::Br { .. } | FastTerm::CondBr { .. } | FastTerm::Return(Some(_))
            ) {
                typed = false;
                break;
            }
            for op in &b.ops {
                if !op_supports_typed(op) {
                    typed = false;
                    break 'eligibility;
                }
                if let FastOp::Const { k, .. } = op {
                    if !matches!(consts[*k as usize], PreConst::Value(Value::BigInt(_))) {
                        typed = false;
                        break 'eligibility;
                    }
                }
            }
        }
    }
    let fused: Vec<Option<CompiledFusedExpr>> = func
        .values
        .iter()
        .map(|v| match &v.inst {
            Inst::FusedElementwise { expr, .. } => Some(CompiledFusedExpr::compile(expr)),
            _ => None,
        })
        .collect();
    let fast_typed = if typed && crate::verify::verify_function(module, idx).is_ok() {
        compile_fast_typed(func, &blocks, &edges, &consts, &uses)
    } else {
        None
    };
    CompiledFunction {
        consts,
        blocks,
        edges,
        fused,
        typed,
        fast_typed,
        tensor_entry: compile_tensor_entry(func),
        nslots: func.values.len(),
    }
}

impl CompiledModule {
    /// Pre-decode every function in `module` into a reusable execution plan.
    /// Compilation is pure: callers may keep the returned plan in an `Arc` and
    /// share it across repeated interpreter runs of the same module.
    pub fn compile(module: &Module) -> CompiledModule {
        // Typed eligibility is structural.  The typed executor dynamically
        // verifies value kinds at every statically-typed operation and restarts
        // on the reference executor before committing any observable state if
        // an unverified module violates its declared scalar types, so no
        // whole-module verification pass is needed at plan build time.
        CompiledModule {
            functions: module
                .funcs
                .iter()
                .enumerate()
                .map(|(idx, _)| compile_function(module, idx))
                .collect(),
            entry: module.entry_func(),
        }
    }

    /// Index of the entry function selected when this module was compiled.
    pub fn entry_index(&self) -> Option<usize> {
        self.entry
    }
}

#[inline]
fn slot_ref(slots: &[Option<Value>], v: u32) -> Result<&Value> {
    if let Some(Some(x)) = slots.get(v as usize) {
        Ok(x)
    } else {
        Err(undefined_value(v))
    }
}

#[cold]
fn undefined_value(v: u32) -> UirError {
    UirError::runtime(format!("read of undefined value v{}", v))
}

fn apply_edge(edge: &PhiEdge, slots: &mut [Option<Value>], buf: &mut Vec<Value>) -> Result<()> {
    if edge.copies.is_empty() {
        return Ok(());
    }
    if edge.simultaneous {
        buf.clear();
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                match std::mem::replace(&mut slots[c.src as usize], None) {
                    Some(v) => buf.push(v),
                    None => return Err(undefined_value(c.src)),
                }
            } else {
                buf.push(slot_ref(slots, c.src)?.clone());
            }
        }
        for (i, c) in edge.copies.iter().enumerate() {
            slots[c.dst as usize] = Some(std::mem::replace(&mut buf[i], Value::None));
        }
        buf.clear();
    } else {
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                match std::mem::replace(&mut slots[c.src as usize], None) {
                    Some(v) => slots[c.dst as usize] = Some(v),
                    None => return Err(undefined_value(c.src)),
                }
            } else {
                let v = slot_ref(slots, c.src)?.clone();
                slots[c.dst as usize] = Some(v);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Compact typed-slot executor for verified scalar functions.
// ---------------------------------------------------------------------------

/// Scalar runtime value used by the typed-slot executor.  `BigInt` is the
/// largest variant (32 bytes), so a slot is roughly half the size of the
/// public 80-byte `Value` enum and carries no heap payload for machine scalars.
#[derive(Clone, Debug)]
enum TVal {
    Unset,
    Int(i64),
    Bool(bool),
    BigInt(BigInt),
    F64(f64),
    F32(f32),
}

#[inline]
fn tval_type_name(v: &TVal) -> &'static str {
    match v {
        TVal::Unset => "unset",
        TVal::Int(_) => "int",
        TVal::Bool(_) => "bool",
        TVal::BigInt(_) => "bigint",
        TVal::F64(_) => "float64",
        TVal::F32(_) => "float32",
    }
}

#[inline]
fn tslot_ref(slots: &[TVal], v: u32) -> Result<&TVal> {
    match slots.get(v as usize) {
        Some(TVal::Unset) | None => Err(undefined_value(v)),
        Some(x) => Ok(x),
    }
}

#[inline]
fn tslot_clone(slots: &[TVal], v: u32) -> Result<TVal> {
    Ok(tslot_ref(slots, v)?.clone())
}

#[inline]
fn tslot_take(slots: &mut [TVal], v: u32) -> Result<TVal> {
    match slots.get_mut(v as usize) {
        Some(s) if !matches!(s, TVal::Unset) => Ok(std::mem::replace(s, TVal::Unset)),
        _ => Err(undefined_value(v)),
    }
}

fn apply_edge_typed(edge: &PhiEdge, slots: &mut [TVal], buf: &mut Vec<TVal>) -> Result<()> {
    if edge.copies.is_empty() {
        return Ok(());
    }
    if edge.simultaneous {
        buf.clear();
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                buf.push(tslot_take(slots, c.src)?);
            } else {
                buf.push(tslot_ref(slots, c.src)?.clone());
            }
        }
        for (i, c) in edge.copies.iter().enumerate() {
            slots[c.dst as usize] = std::mem::replace(&mut buf[i], TVal::Unset);
        }
        buf.clear();
    } else {
        for c in &edge.copies {
            if c.src == u32::MAX {
                return Err(UirError::runtime("phi missing predecessor entry"));
            }
            if c.move_src {
                let v = tslot_take(slots, c.src)?;
                slots[c.dst as usize] = v;
            } else {
                let v = tslot_ref(slots, c.src)?.clone();
                slots[c.dst as usize] = v;
            }
        }
    }
    Ok(())
}

#[inline]
fn typed_big_slot(bigs: &[Option<BigInt>], idx: u32) -> Result<&BigInt> {
    match bigs.get(idx as usize).and_then(|b| b.as_ref()) {
        Some(b) => Ok(b),
        None => Err(UirError::runtime("typed bigint slot is uninitialized")),
    }
}

fn apply_typed_edge(edge: &TEdge, s: &mut FastScratch) -> Result<()> {
    for c in &edge.copies {
        match *c {
            TCopy::Int { dst, src } => {
                let v = s.ints[src as usize];
                s.ints[dst as usize] = v;
            }
            TCopy::Bool { dst, src } => {
                let v = s.bools[src as usize];
                s.bools[dst as usize] = v;
            }
            TCopy::F64 { dst, src } => {
                let v = s.f64s[src as usize];
                s.f64s[dst as usize] = v;
            }
            TCopy::F32 { dst, src } => {
                let v = s.f32s[src as usize];
                s.f32s[dst as usize] = v;
            }
            TCopy::BigMove { dst, src } => {
                let v = match s.bigs[src as usize].take() {
                    Some(b) => b,
                    None => return Err(UirError::runtime("typed bigint slot is uninitialized")),
                };
                s.bigs[dst as usize] = Some(v);
            }
            TCopy::BigClone { dst, src } => {
                let v = match &s.bigs[src as usize] {
                    Some(b) => b.clone(),
                    None => return Err(UirError::runtime("typed bigint slot is uninitialized")),
                };
                s.bigs[dst as usize] = Some(v);
            }
        }
    }
    Ok(())
}

/// Apply a verified scalar cast with the same conversion semantics as
/// `tval_cast`.  Verified modules restrict casts to the five scalar banks.
fn exec_typed_cast(s: &mut FastScratch, dst: u32, src: u32, from: Bank, to: Bank) -> Result<()> {
    match (from, to) {
        (Bank::Bool, Bank::Bool) => {
            let v = s.bools[src as usize];
            s.bools[dst as usize] = v;
        }
        (Bank::Bool, Bank::Int) => {
            let v = i64::from(s.bools[src as usize] != 0);
            s.ints[dst as usize] = v;
        }
        (Bank::Bool, Bank::Big) => {
            let v = BigInt::from(s.bools[src as usize] != 0);
            s.bigs[dst as usize] = Some(v);
        }
        (Bank::Bool, Bank::F64) => {
            let v = if s.bools[src as usize] != 0 { 1.0 } else { 0.0 };
            s.f64s[dst as usize] = v;
        }
        (Bank::Bool, Bank::F32) => {
            let v = if s.bools[src as usize] != 0 { 1.0 } else { 0.0 };
            s.f32s[dst as usize] = v;
        }
        (Bank::Int, Bank::Bool) => {
            let v = (s.ints[src as usize] != 0) as u8;
            s.bools[dst as usize] = v;
        }
        (Bank::Int, Bank::Int) => {
            let v = s.ints[src as usize];
            s.ints[dst as usize] = v;
        }
        (Bank::Int, Bank::Big) => {
            let v = BigInt::from(s.ints[src as usize]);
            s.bigs[dst as usize] = Some(v);
        }
        (Bank::Int, Bank::F64) => {
            let v = s.ints[src as usize] as f64;
            s.f64s[dst as usize] = v;
        }
        (Bank::Int, Bank::F32) => {
            let v = s.ints[src as usize] as f32;
            s.f32s[dst as usize] = v;
        }
        (Bank::Big, Bank::Bool) => {
            let v = !typed_big_slot(&s.bigs, src)?.is_zero();
            s.bools[dst as usize] = v as u8;
        }
        (Bank::Big, Bank::Int) => {
            let v = bigint_to_i64(typed_big_slot(&s.bigs, src)?);
            s.ints[dst as usize] = v;
        }
        (Bank::Big, Bank::Big) => {
            let v = typed_big_slot(&s.bigs, src)?.clone();
            s.bigs[dst as usize] = Some(v);
        }
        (Bank::Big, Bank::F64) => {
            let v = typed_big_slot(&s.bigs, src)?.to_f64().unwrap_or(f64::NAN);
            s.f64s[dst as usize] = v;
        }
        (Bank::Big, Bank::F32) => {
            let v = typed_big_slot(&s.bigs, src)?.to_f64().unwrap_or(f64::NAN) as f32;
            s.f32s[dst as usize] = v;
        }
        (Bank::F64, Bank::Bool) => {
            let v = s.f64s[src as usize] != 0.0;
            s.bools[dst as usize] = v as u8;
        }
        (Bank::F64, Bank::Int) => {
            let v = s.f64s[src as usize] as i64;
            s.ints[dst as usize] = v;
        }
        (Bank::F64, Bank::Big) => {
            let v = BigInt::from(s.f64s[src as usize] as i64);
            s.bigs[dst as usize] = Some(v);
        }
        (Bank::F64, Bank::F64) => {
            let v = s.f64s[src as usize];
            s.f64s[dst as usize] = v;
        }
        (Bank::F64, Bank::F32) => {
            let v = s.f64s[src as usize] as f32;
            s.f32s[dst as usize] = v;
        }
        (Bank::F32, Bank::Bool) => {
            let v = s.f32s[src as usize] != 0.0;
            s.bools[dst as usize] = v as u8;
        }
        (Bank::F32, Bank::Int) => {
            let v = s.f32s[src as usize] as i64;
            s.ints[dst as usize] = v;
        }
        (Bank::F32, Bank::Big) => {
            let v = BigInt::from(s.f32s[src as usize] as i64);
            s.bigs[dst as usize] = Some(v);
        }
        (Bank::F32, Bank::F64) => {
            let v = s.f32s[src as usize] as f64;
            s.f64s[dst as usize] = v;
        }
        (Bank::F32, Bank::F32) => {
            let v = s.f32s[src as usize];
            s.f32s[dst as usize] = v;
        }
    }
    Ok(())
}

fn tval_cast(v: &TVal, to: CastKind) -> Result<TVal> {
    Ok(match to {
        CastKind::Bool => TVal::Bool(match v {
            TVal::Bool(b) => *b,
            TVal::Int(i) => *i != 0,
            TVal::BigInt(b) => !b.is_zero(),
            TVal::F32(x) => *x != 0.0,
            TVal::F64(x) => *x != 0.0,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::Int => TVal::Int(match v {
            TVal::Bool(b) => *b as i64,
            TVal::Int(i) => *i,
            TVal::BigInt(b) => bigint_to_i64(b),
            TVal::F32(x) => *x as i64,
            TVal::F64(x) => *x as i64,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::BigInt => TVal::BigInt(match v {
            TVal::Bool(b) => BigInt::from(*b as i64),
            TVal::Int(i) => BigInt::from(*i),
            TVal::BigInt(b) => b.clone(),
            TVal::F32(x) => BigInt::from(*x as i64),
            TVal::F64(x) => BigInt::from(*x as i64),
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::Float64 => TVal::F64(match v {
            TVal::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            TVal::Int(i) => *i as f64,
            TVal::BigInt(b) => b.to_f64().unwrap_or(f64::NAN),
            TVal::F32(x) => *x as f64,
            TVal::F64(x) => *x,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
        CastKind::Float32 => TVal::F32(match v {
            TVal::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            TVal::Int(i) => *i as f32,
            TVal::BigInt(b) => b.to_f64().unwrap_or(f64::NAN) as f32,
            TVal::F32(x) => *x,
            TVal::F64(x) => *x as f32,
            TVal::Unset => {
                return Err(UirError::runtime("cannot cast uninitialized typed value"));
            }
        }),
    })
}

fn tval_un(op: UnOp, a: &TVal) -> Result<TVal> {
    match (op, a) {
        (UnOp::Neg, TVal::Int(x)) => Ok(TVal::Int(x.wrapping_neg())),
        (UnOp::Pos, TVal::Int(x)) => Ok(TVal::Int(*x)),
        (UnOp::Neg, TVal::F32(x)) => Ok(TVal::F32(-*x)),
        (UnOp::Pos, TVal::F32(x)) => Ok(TVal::F32(*x)),
        (UnOp::Neg, TVal::F64(x)) => Ok(TVal::F64(-*x)),
        (UnOp::Pos, TVal::F64(x)) => Ok(TVal::F64(*x)),
        (UnOp::Not, TVal::Bool(b)) => Ok(TVal::Bool(!*b)),
        (UnOp::Invert, TVal::Int(x)) => Ok(TVal::Int(!*x)),
        (UnOp::Neg, TVal::BigInt(b)) => Ok(TVal::BigInt(-b)),
        (UnOp::Pos, TVal::BigInt(b)) => Ok(TVal::BigInt(b.clone())),
        (UnOp::Invert, TVal::BigInt(b)) => {
            let neg = -b;
            Ok(TVal::BigInt(neg - 1))
        }
        (op, v) => Err(UirError::runtime(format!(
            "unary '{}' not defined for {}",
            op.name(),
            tval_type_name(v)
        ))),
    }
}

#[inline]
fn tval_eq(a: &TVal, b: &TVal) -> bool {
    match (a, b) {
        (TVal::Bool(x), TVal::Bool(y)) => x == y,
        (TVal::Int(x), TVal::Int(y)) => x == y,
        (TVal::BigInt(x), TVal::BigInt(y)) => x == y,
        (TVal::F32(x), TVal::F32(y)) => x == y,
        (TVal::F64(x), TVal::F64(y)) => x == y,
        (TVal::F32(x), TVal::F64(y)) => (*x as f64) == *y,
        (TVal::F64(x), TVal::F32(y)) => *x == (*y as f64),
        _ => false,
    }
}

fn tval_cmp(op: CmpOp, a: &TVal, b: &TVal) -> Result<bool> {
    if matches!(op, CmpOp::Eq | CmpOp::NotEq) {
        let eq = tval_eq(a, b);
        return Ok(if op == CmpOp::Eq { eq } else { !eq });
    }
    let ord = match (a, b) {
        (TVal::Int(x), TVal::Int(y)) => x.partial_cmp(y),
        (TVal::BigInt(x), TVal::BigInt(y)) => x.partial_cmp(y),
        (TVal::F32(x), TVal::F32(y)) => x.partial_cmp(y),
        (TVal::F64(x), TVal::F64(y)) => x.partial_cmp(y),
        (TVal::Bool(x), TVal::Bool(y)) => x.partial_cmp(y),
        (x, y) => {
            return Err(UirError::runtime(format!(
                "ordered comparison not defined for {} and {}",
                tval_type_name(x),
                tval_type_name(y)
            )))
        }
    };
    Ok(match op {
        CmpOp::Lt => matches!(ord, Some(std::cmp::Ordering::Less)),
        CmpOp::LtE => matches!(
            ord,
            Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
        ),
        CmpOp::Gt => matches!(ord, Some(std::cmp::Ordering::Greater)),
        CmpOp::GtE => matches!(
            ord,
            Some(std::cmp::Ordering::Greater) | Some(std::cmp::Ordering::Equal)
        ),
        _ => false,
    })
}

#[inline]
fn tval_to_value(v: TVal) -> Result<Value> {
    Ok(match v {
        TVal::Int(i) => Value::Int(i),
        TVal::Bool(b) => Value::Bool(b),
        TVal::BigInt(b) => Value::BigInt(b),
        TVal::F64(x) => Value::Float64(x),
        TVal::F32(x) => Value::Float32(x),
        TVal::Unset => return Err(UirError::runtime("typed return value is uninitialized")),
    })
}

/// Runtime argument kind check for the verified scalar signature.  Only exact
/// bank matches are admitted; anything else falls back to the dynamic
/// reference executor before any observable state changes.
#[inline]
fn fast_typed_args_match(func: &Function, prog: &FastTypedFunction, args: &[Value]) -> bool {
    if args.len() != func.params.len() || args.len() != prog.param_regs.len() {
        return false;
    }
    for (p, a) in func.params.iter().zip(args.iter()) {
        let ty = &func.values[*p as usize].ty;
        let ok = matches!(
            (ty, a),
            (Ty::Int, Value::Int(_))
                | (Ty::Bool, Value::Bool(_))
                | (Ty::BigInt, Value::BigInt(_))
                | (Ty::Float64, Value::Float64(_))
                | (Ty::Float32, Value::Float32(_))
        );
        if !ok {
            return false;
        }
    }
    true
}

fn run_fast_typed_checked(
    prog: &FastTypedFunction,
    args: &[Value],
    steps: &mut u64,
) -> Result<Value> {
    FAST_TYPED_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(prog);
        for (a, r) in args.iter().zip(prog.param_regs.iter()) {
            match (r.bank, a) {
                (Bank::Int, Value::Int(i)) => scratch.ints[r.idx as usize] = *i,
                (Bank::Bool, Value::Bool(b)) => scratch.bools[r.idx as usize] = *b as u8,
                (Bank::Big, Value::BigInt(b)) => {
                    scratch.bigs[r.idx as usize] = Some(b.clone());
                }
                (Bank::F64, Value::Float64(x)) => scratch.f64s[r.idx as usize] = *x,
                (Bank::F32, Value::Float32(x)) => scratch.f32s[r.idx as usize] = *x,
                _ => unreachable!("argument kinds validated by caller"),
            }
        }
        let result = run_fast_typed_core(prog, &mut scratch, steps);
        scratch.clear_bigs();
        result
    })
}

/// Fast path for verified scalar functions with a compact typed program.
/// Returns `None` when the general executor must run (non-typed function,
/// non-fast-typed lowering, or argument kinds that mismatch the verified
/// scalar signature).  Errors for argument-count and entry-phi malformed
/// plans match the general `call_depth` path verbatim.
pub(crate) fn try_run_fast_typed(
    module: &Module,
    compiled: &CompiledModule,
    idx: usize,
    args: &[Value],
    steps: &mut u64,
) -> Option<Result<Value>> {
    let func = &module.funcs[idx];
    if args.len() != func.params.len() {
        return Some(Err(UirError::runtime(format!(
            "function '{}' expects {} argument(s), got {}",
            func.name,
            func.params.len(),
            args.len()
        ))));
    }
    let plan = compiled.functions.get(idx)?;
    if plan
        .blocks
        .first()
        .map(|b| b.entry_has_phis)
        .unwrap_or(false)
    {
        return Some(Err(UirError::runtime("missing phi incoming value")));
    }
    if !plan.typed {
        return None;
    }
    let prog = plan.fast_typed.as_ref()?;
    if !fast_typed_args_match(func, prog, args) {
        return None;
    }
    Some(run_fast_typed_checked(prog, args, steps))
}

fn run_fast_typed_core(
    prog: &FastTypedFunction,
    s: &mut FastScratch,
    steps: &mut u64,
) -> Result<Value> {
    let code = &prog.code[..];
    let mut pc: usize = 0;
    // Completed block count; on an op error the in-flight block is added
    // as +1 so step accounting stays identical to the reference executor
    // (which counts a block before executing its first instruction).
    let mut done: u64 = 0;
    macro_rules! try_op {
        ($e:expr) => {
            match $e {
                Ok(v) => v,
                Err(err) => {
                    *steps += done + 1;
                    return Err(err);
                }
            }
        };
    }
    macro_rules! apply_edge {
        ($edge:expr) => {
            if $edge != NO_EDGE {
                if let Err(err) = apply_typed_edge(&prog.edges[$edge as usize], s) {
                    *steps += done;
                    return Err(err);
                }
            }
        };
    }
    loop {
        let op = code[pc];
        pc += 1;
        match op {
            TOp::ConstInt { dst, value } => s.ints[dst as usize] = value,
            TOp::ConstBool { dst, value } => s.bools[dst as usize] = value as u8,
            TOp::ConstF64 { dst, value } => s.f64s[dst as usize] = value,
            TOp::ConstF32 { dst, value } => s.f32s[dst as usize] = value,
            TOp::ConstBig { dst, k } => {
                s.bigs[dst as usize] = Some(prog.big_consts[k as usize].clone());
            }
            TOp::CopyInt { dst, src } => {
                let v = s.ints[src as usize];
                s.ints[dst as usize] = v;
            }
            TOp::CopyBool { dst, src } => {
                let v = s.bools[src as usize];
                s.bools[dst as usize] = v;
            }
            TOp::CopyF64 { dst, src } => {
                let v = s.f64s[src as usize];
                s.f64s[dst as usize] = v;
            }
            TOp::CopyF32 { dst, src } => {
                let v = s.f32s[src as usize];
                s.f32s[dst as usize] = v;
            }
            TOp::CopyBig { dst, src } => {
                let v = match &s.bigs[src as usize] {
                    Some(b) => b.clone(),
                    None => try_op!(Err(UirError::runtime("typed bigint slot is uninitialized"))),
                };
                s.bigs[dst as usize] = Some(v);
            }
            TOp::IntAdd { dst, lhs, rhs } => {
                let v = s.ints[lhs as usize].wrapping_add(s.ints[rhs as usize]);
                s.ints[dst as usize] = v;
            }
            TOp::IntAddImm { dst, lhs, rhs } => {
                let v = s.ints[lhs as usize].wrapping_add(rhs);
                s.ints[dst as usize] = v;
            }
            TOp::IntSub { dst, lhs, rhs } => {
                let v = s.ints[lhs as usize].wrapping_sub(s.ints[rhs as usize]);
                s.ints[dst as usize] = v;
            }
            TOp::IntSubImm { dst, lhs, rhs } => {
                let v = s.ints[lhs as usize].wrapping_sub(rhs);
                s.ints[dst as usize] = v;
            }
            TOp::IntMul { dst, lhs, rhs } => {
                let v = s.ints[lhs as usize].wrapping_mul(s.ints[rhs as usize]);
                s.ints[dst as usize] = v;
            }
            TOp::IntMulImm { dst, lhs, rhs } => {
                let v = s.ints[lhs as usize].wrapping_mul(rhs);
                s.ints[dst as usize] = v;
            }
            TOp::IntBin { dst, op, lhs, rhs } => {
                let x = s.ints[lhs as usize];
                let y = s.ints[rhs as usize];
                let v = try_op!(eval_int_bin(op, x, y));
                s.ints[dst as usize] = v;
            }
            TOp::F64Bin { dst, op, lhs, rhs } => {
                let x = s.f64s[lhs as usize];
                let y = s.f64s[rhs as usize];
                let v = try_op!(eval_float_pair(op, x, y));
                s.f64s[dst as usize] = v;
            }
            TOp::F32Bin { dst, op, lhs, rhs } => {
                let x = s.f32s[lhs as usize];
                let y = s.f32s[rhs as usize];
                let v = try_op!(eval_float32_bin(op, x, y));
                s.f32s[dst as usize] = v;
            }
            TOp::CmpInt { dst, op, lhs, rhs } => {
                let r = eval_int_cmp(op, s.ints[lhs as usize], s.ints[rhs as usize]);
                s.bools[dst as usize] = r as u8;
            }
            TOp::CmpIntImm { dst, op, lhs, rhs } => {
                let r = eval_int_cmp(op, s.ints[lhs as usize], rhs);
                s.bools[dst as usize] = r as u8;
            }
            TOp::CmpF64 { dst, op, lhs, rhs } => {
                let r = eval_float64_cmp(op, s.f64s[lhs as usize], s.f64s[rhs as usize]);
                s.bools[dst as usize] = r as u8;
            }
            TOp::CmpF32 { dst, op, lhs, rhs } => {
                let r = eval_float32_cmp(op, s.f32s[lhs as usize], s.f32s[rhs as usize]);
                s.bools[dst as usize] = r as u8;
            }
            TOp::CmpBig { dst, op, lhs, rhs } => {
                let r = try_op!((|| {
                    let x = typed_big_slot(&s.bigs, lhs)?;
                    let y = typed_big_slot(&s.bigs, rhs)?;
                    Ok::<bool, UirError>(eval_bigint_cmp(op, x, y))
                })());
                s.bools[dst as usize] = r as u8;
            }
            TOp::UnInt { dst, op, src } => {
                let x = s.ints[src as usize];
                let v = try_op!(match op {
                    UnOp::Neg => Ok(x.wrapping_neg()),
                    UnOp::Pos => Ok(x),
                    UnOp::Invert => Ok(!x),
                    other => Err(UirError::runtime(format!(
                        "unary '{}' not defined for int",
                        other.name()
                    ))),
                });
                s.ints[dst as usize] = v;
            }
            TOp::UnBool { dst, op, src } => {
                let x = s.bools[src as usize] != 0;
                let v = try_op!(match op {
                    UnOp::Not => Ok(!x),
                    other => Err(UirError::runtime(format!(
                        "unary '{}' not defined for bool",
                        other.name()
                    ))),
                });
                s.bools[dst as usize] = v as u8;
            }
            TOp::UnF64 { dst, op, src } => {
                let x = s.f64s[src as usize];
                let v = try_op!(match op {
                    UnOp::Neg => Ok(-x),
                    UnOp::Pos => Ok(x),
                    other => Err(UirError::runtime(format!(
                        "unary '{}' not defined for float64",
                        other.name()
                    ))),
                });
                s.f64s[dst as usize] = v;
            }
            TOp::UnF32 { dst, op, src } => {
                let x = s.f32s[src as usize];
                let v = try_op!(match op {
                    UnOp::Neg => Ok(-x),
                    UnOp::Pos => Ok(x),
                    other => Err(UirError::runtime(format!(
                        "unary '{}' not defined for float32",
                        other.name()
                    ))),
                });
                s.f32s[dst as usize] = v;
            }
            TOp::UnBig { dst, op, src } => {
                let v = try_op!((|| {
                    let x = typed_big_slot(&s.bigs, src)?;
                    Ok::<BigInt, UirError>(match op {
                        UnOp::Neg => -x,
                        UnOp::Pos => x.clone(),
                        UnOp::Invert => {
                            let neg = -x;
                            neg - 1
                        }
                        other => {
                            return Err(UirError::runtime(format!(
                                "unary '{}' not defined for bigint",
                                other.name()
                            )))
                        }
                    })
                })());
                s.bigs[dst as usize] = Some(v);
            }
            TOp::BigMulInt {
                dst,
                big,
                int,
                take_big,
            } => {
                let small = s.ints[int as usize];
                let mut b = if take_big {
                    match s.bigs[big as usize].take() {
                        Some(b) => b,
                        None => {
                            try_op!(Err(UirError::runtime("typed bigint slot is uninitialized")))
                        }
                    }
                } else {
                    match &s.bigs[big as usize] {
                        Some(b) => b.clone(),
                        None => {
                            try_op!(Err(UirError::runtime("typed bigint slot is uninitialized")))
                        }
                    }
                };
                b *= small;
                s.bigs[dst as usize] = Some(b);
            }
            TOp::BigBin { dst, op, lhs, rhs } => {
                let v = try_op!((|| {
                    let x = typed_big_slot(&s.bigs, lhs)?;
                    let y = typed_big_slot(&s.bigs, rhs)?;
                    eval_bigint_bin_ref(op, x, y)
                })());
                s.bigs[dst as usize] = Some(v);
            }
            TOp::CastIntBig { dst, src } => {
                let v = BigInt::from(s.ints[src as usize]);
                s.bigs[dst as usize] = Some(v);
            }
            TOp::Cast { dst, src, from, to } => {
                try_op!(exec_typed_cast(s, dst, src, from, to));
            }
            TOp::Jump { target, edge } => {
                done += 1;
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::BranchBool {
                cond,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                done += 1;
                let (target, edge) = if s.bools[cond as usize] != 0 {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::BranchInt {
                op,
                lhs,
                rhs,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                done += 1;
                let c = eval_int_cmp(op, s.ints[lhs as usize], s.ints[rhs as usize]);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::BranchIntImm {
                op,
                lhs,
                rhs,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                done += 1;
                let c = eval_int_cmp(op, s.ints[lhs as usize], rhs);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::BranchF64 {
                op,
                lhs,
                rhs,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                done += 1;
                let c = eval_float64_cmp(op, s.f64s[lhs as usize], s.f64s[rhs as usize]);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::BranchF32 {
                op,
                lhs,
                rhs,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                done += 1;
                let c = eval_float32_cmp(op, s.f32s[lhs as usize], s.f32s[rhs as usize]);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::BranchBig {
                op,
                lhs,
                rhs,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                done += 1;
                let c = match (|| {
                    let x = typed_big_slot(&s.bigs, lhs)?;
                    let y = typed_big_slot(&s.bigs, rhs)?;
                    Ok::<bool, UirError>(eval_bigint_cmp(op, x, y))
                })() {
                    Ok(c) => c,
                    Err(err) => {
                        *steps += done;
                        return Err(err);
                    }
                };
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::AddImmBranchIntImm {
                dst,
                lhs,
                add,
                op,
                rhs,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                let v = s.ints[lhs as usize].wrapping_add(add);
                s.ints[dst as usize] = v;
                done += 1;
                let c = eval_int_cmp(op, v, rhs);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::AddImmBranchInt {
                dst,
                lhs,
                add,
                op,
                rhs,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                let v = s.ints[lhs as usize].wrapping_add(add);
                s.ints[dst as usize] = v;
                done += 1;
                let c = eval_int_cmp(op, v, s.ints[rhs as usize]);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::IntAddAddImmBranchIntImm {
                acc_dst,
                acc_lhs,
                acc_rhs,
                iv_dst,
                iv_lhs,
                add,
                op,
                limit,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                // Program order matters when registers alias: the
                // accumulator update commits before the increment reads
                // its source, exactly like the two unfused ops.
                let acc = s.ints[acc_lhs as usize].wrapping_add(s.ints[acc_rhs as usize]);
                s.ints[acc_dst as usize] = acc;
                let v = s.ints[iv_lhs as usize].wrapping_add(add);
                s.ints[iv_dst as usize] = v;
                done += 1;
                let c = eval_int_cmp(op, v, limit);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::IntAddAddImmBranchInt {
                acc_dst,
                acc_lhs,
                acc_rhs,
                iv_dst,
                iv_lhs,
                add,
                op,
                limit,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                let acc = s.ints[acc_lhs as usize].wrapping_add(s.ints[acc_rhs as usize]);
                s.ints[acc_dst as usize] = acc;
                let v = s.ints[iv_lhs as usize].wrapping_add(add);
                s.ints[iv_dst as usize] = v;
                done += 1;
                let c = eval_int_cmp(op, v, s.ints[limit as usize]);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::BigMulIntAddImmBranchIntImm {
                dst,
                big,
                int,
                take_big,
                iv_dst,
                iv_lhs,
                add,
                op,
                limit,
                then_pc,
                then_edge,
                else_pc,
                else_edge,
            } => {
                let small = s.ints[int as usize];
                let mut b = if take_big {
                    match s.bigs[big as usize].take() {
                        Some(b) => b,
                        None => {
                            try_op!(Err(UirError::runtime("typed bigint slot is uninitialized")))
                        }
                    }
                } else {
                    match &s.bigs[big as usize] {
                        Some(b) => b.clone(),
                        None => {
                            try_op!(Err(UirError::runtime("typed bigint slot is uninitialized")))
                        }
                    }
                };
                b *= small;
                s.bigs[dst as usize] = Some(b);
                let v = s.ints[iv_lhs as usize].wrapping_add(add);
                s.ints[iv_dst as usize] = v;
                done += 1;
                let c = eval_int_cmp(op, v, limit);
                let (target, edge) = if c {
                    (then_pc, then_edge)
                } else {
                    (else_pc, else_edge)
                };
                apply_edge!(edge);
                pc = target as usize;
            }
            TOp::ReturnInt(idx) => {
                done += 1;
                *steps += done;
                return Ok(Value::Int(s.ints[idx as usize]));
            }
            TOp::ReturnBool(idx) => {
                done += 1;
                *steps += done;
                return Ok(Value::Bool(s.bools[idx as usize] != 0));
            }
            TOp::ReturnBig(idx) => {
                done += 1;
                *steps += done;
                return match s.bigs[idx as usize].take() {
                    Some(b) => Ok(Value::BigInt(b)),
                    None => Err(UirError::runtime("typed bigint slot is uninitialized")),
                };
            }
            TOp::ReturnF64(idx) => {
                done += 1;
                *steps += done;
                return Ok(Value::Float64(s.f64s[idx as usize]));
            }
            TOp::ReturnF32(idx) => {
                done += 1;
                *steps += done;
                return Ok(Value::Float32(s.f32s[idx as usize]));
            }
        }
    }
}
thread_local! {
    /// Reusable dynamic-frame slot vectors for the reference executor.  A
    /// vector is borrowed for one active frame and returned cleared on exit
    /// (including error unwinding), so repeated calls and recursion reuse heap
    /// capacity across invocations without sharing live values.
    static FRAME_SLOT_POOL: RefCell<Vec<Vec<Option<Value>>>> = RefCell::new(Vec::new());
}

const FRAME_SLOT_POOL_MAX: usize = 64;

/// RAII owner for one execution frame's value slots.  Derefs to the slot
/// vector used by the fast-op loop and returns cleared capacity to the
/// thread-local pool on drop.
struct FrameSlots {
    slots: Vec<Option<Value>>,
}

impl FrameSlots {
    fn new(len: usize) -> FrameSlots {
        let mut slots = FRAME_SLOT_POOL
            .with(|pool| pool.borrow_mut().pop())
            .unwrap_or_default();
        slots.clear();
        slots.resize(len, None);
        FrameSlots { slots }
    }
}

impl std::ops::Deref for FrameSlots {
    type Target = Vec<Option<Value>>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.slots
    }
}

impl std::ops::DerefMut for FrameSlots {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slots
    }
}

impl Drop for FrameSlots {
    fn drop(&mut self) {
        self.slots.clear();
        FRAME_SLOT_POOL.with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() < FRAME_SLOT_POOL_MAX {
                pool.push(std::mem::take(&mut self.slots));
            }
        });
    }
}

enum CallArgs<'a> {
    Owned(Vec<Value>),
    Borrowed(&'a [Value]),
}

/// Reference UIR interpreter.
pub struct Interpreter<'a> {
    pub module: &'a Module,
    pub max_depth: usize,
    pub steps: u64,
    pub output: String,
    pub echo: bool,
    pub tensors_allocated: u64,
    pub tensors_freed: u64,
    /// Optional host callback used by `Call` when the callee is not a UIR
    /// function (external/module helper imports).
    pub host_calls: HashMap<String, fn(&[Value]) -> Result<Value>>,
    compiled: Arc<CompiledModule>,
}

impl<'a> Interpreter<'a> {
    pub fn new(module: &'a Module) -> Interpreter<'a> {
        let compiled = Arc::new(CompiledModule::compile(module));
        Interpreter::with_compiled(module, compiled)
    }

    /// Build an interpreter that reuses a previously compiled plan.
    pub fn with_compiled(module: &'a Module, compiled: Arc<CompiledModule>) -> Interpreter<'a> {
        Interpreter {
            module,
            max_depth: 10_000,
            steps: 0,
            output: String::new(),
            echo: false,
            tensors_allocated: 0,
            tensors_freed: 0,
            host_calls: HashMap::new(),
            compiled,
        }
    }

    pub fn run_entry(&mut self, args: &[Value]) -> Result<Value> {
        let idx = self.entry_index()?;
        self.call_index(idx, args)
    }

    /// Entry-point execution that takes ownership of `args`, moving them into
    /// parameter slots instead of cloning (saves a Tensor struct clone and
    /// shape/strides `Vec` allocations per tensor argument on the AIG path).
    pub fn run_entry_owned(&mut self, args: Vec<Value>) -> Result<Value> {
        let idx = self.entry_index()?;
        if let Some(outcome) =
            try_run_fast_typed(self.module, &self.compiled, idx, &args, &mut self.steps)
        {
            return outcome;
        }
        self.call_depth(idx, args, 0)
    }

    /// Entry-point execution for tensor arguments.
    ///
    /// When the module's entry function is a single-block tensor pipeline
    /// (the shape produced by lowering an AIG graph), inputs are borrowed
    /// directly from `args` for the whole call, produced tensors move into
    /// the result, and slot storage is reused from a thread-local scratch
    /// vector.  Step and tensor-allocation counters match
    /// [`Interpreter::run_entry_owned`] exactly.  Other entry functions fall
    /// back to the general interpreter after cloning the inputs into values,
    /// so this is a drop-in optimization for callers that already have
    /// `Tensor`s.
    pub fn run_entry_tensors(&mut self, args: &[Tensor]) -> Result<Value> {
        let idx = self.entry_index()?;
        let func = &self.module.funcs[idx];
        if args.len() != func.params.len() {
            return Err(UirError::runtime(format!(
                "function '{}' expects {} argument(s), got {}",
                func.name,
                func.params.len(),
                args.len()
            )));
        }
        let Some(compiled_func) = self.compiled.functions.get(idx) else {
            let vals: Vec<Value> = args.iter().cloned().map(Value::Tensor).collect();
            return self.call_depth(idx, vals, 0);
        };
        let Some(plan) = compiled_func.tensor_entry.as_ref() else {
            let vals: Vec<Value> = args.iter().cloned().map(Value::Tensor).collect();
            return self.call_depth(idx, vals, 0);
        };
        let mut slots = TENSOR_ENTRY_SLOTS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        let mut counters = TensorPlanCounters::default();
        let result = run_tensor_plan(
            plan,
            func,
            &compiled_func.fused,
            args,
            &mut slots,
            &mut counters,
        );
        self.steps += counters.steps;
        self.tensors_allocated += counters.allocated;
        // Drop all scratch entries (including intermediate owned tensors)
        // before returning the empty-capacity vector to the thread-local slot.
        slots.clear();
        TENSOR_ENTRY_SLOTS.with(|cell| *cell.borrow_mut() = slots);
        result
    }

    #[inline]
    fn entry_index(&self) -> Result<usize> {
        self.compiled
            .entry
            .or_else(|| self.module.entry_func())
            .ok_or_else(|| UirError::runtime("module has no entry function"))
    }

    pub fn call(&mut self, name: &str, args: &[Value]) -> Result<Value> {
        match self.module.func_index(name) {
            Some(idx) => self.call_index(idx, args),
            None => {
                if let Some(f) = self.host_calls.get(name).copied() {
                    f(args)
                } else {
                    Err(UirError::runtime(format!(
                        "call to undefined function '{}'",
                        name
                    )))
                }
            }
        }
    }

    pub fn call_index(&mut self, idx: usize, args: &[Value]) -> Result<Value> {
        if let Some(outcome) =
            try_run_fast_typed(self.module, &self.compiled, idx, args, &mut self.steps)
        {
            return outcome;
        }
        self.call_depth_borrowed(idx, args, 0)
    }

    /// Call a function whose fast-typed scalar path the caller already
    /// evaluated and rejected (avoids repeating the probe on the tiering path).
    pub(crate) fn call_index_after_fast_typed(
        &mut self,
        idx: usize,
        args: &[Value],
    ) -> Result<Value> {
        self.call_depth_borrowed(idx, args, 0)
    }

    fn call_depth_borrowed(&mut self, idx: usize, args: &[Value], depth: usize) -> Result<Value> {
        self.call_depth_args(idx, CallArgs::Borrowed(args), depth)
    }

    fn call_depth(&mut self, idx: usize, args: Vec<Value>, depth: usize) -> Result<Value> {
        self.call_depth_args(idx, CallArgs::Owned(args), depth)
    }

    fn call_depth_args(&mut self, idx: usize, args: CallArgs<'_>, depth: usize) -> Result<Value> {
        if depth > self.max_depth {
            return Err(UirError::runtime("recursion depth limit exceeded"));
        }
        let module = self.module;
        let func = &module.funcs[idx];
        let arg_slice: &[Value] = match &args {
            CallArgs::Owned(values) => values,
            CallArgs::Borrowed(values) => values,
        };
        if arg_slice.len() != func.params.len() {
            return Err(UirError::runtime(format!(
                "function '{}' expects {} argument(s), got {}",
                func.name,
                func.params.len(),
                arg_slice.len()
            )));
        }
        let compiled = Arc::clone(&self.compiled);
        let plan = &compiled.functions[idx];
        if plan
            .blocks
            .first()
            .map(|b| b.entry_has_phis)
            .unwrap_or(false)
        {
            return Err(UirError::runtime("missing phi incoming value"));
        }
        if plan.typed {
            if let Some(outcome) = self.run_typed(func, plan, arg_slice) {
                return outcome;
            }
            // Argument types did not match the verified scalar signature; fall
            // through to the fully dynamic executor for reference semantics.
        }
        let mut slots = FrameSlots::new(func.values.len());
        match args {
            CallArgs::Owned(values) => {
                for (p, a) in func.params.iter().zip(values) {
                    slots[*p as usize] = Some(a);
                }
            }
            CallArgs::Borrowed(values) => {
                for (p, a) in func.params.iter().zip(values.iter()) {
                    slots[*p as usize] = Some(a.clone());
                }
            }
        }
        let mut block: usize = 0;
        let mut phi_buf: Vec<Value> = Vec::new();
        loop {
            self.steps += 1;
            let pb = &plan.blocks[block];
            for op in &pb.ops {
                match *op {
                    FastOp::Const { dst, k } => {
                        let v = match &plan.consts[k as usize] {
                            PreConst::Value(v) => v.clone(),
                            PreConst::BadBigInt(s) => Value::BigInt(parse_bigint(s)?),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::ConstInt { dst, value } => {
                        slots[dst as usize] = Some(Value::Int(value));
                    }
                    FastOp::ConstBool { dst, value } => {
                        slots[dst as usize] = Some(Value::Bool(value));
                    }
                    FastOp::ConstFloat64 { dst, value } => {
                        slots[dst as usize] = Some(Value::Float64(value));
                    }
                    FastOp::ConstFloat32 { dst, value } => {
                        slots[dst as usize] = Some(Value::Float32(value));
                    }
                    FastOp::Copy { dst, src } => {
                        let v = slot_ref(&slots, src)?.clone();
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Cast { dst, src, to } => {
                        let v = {
                            let s = slot_ref(&slots, src)?;
                            cast_ref(s, to)?
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::CastIntBig { dst, src } => {
                        let v = match slots.get(src as usize).and_then(|s| s.as_ref()) {
                            Some(Value::Int(i)) => Value::BigInt(BigInt::from(*i)),
                            Some(other) => cast_ref(other, CastKind::BigInt)?,
                            None => return Err(undefined_value(src)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Bin { dst, op, lhs, rhs } => {
                        let v = {
                            let a = slot_ref(&slots, lhs)?;
                            let b = slot_ref(&slots, rhs)?;
                            eval_bin_ref(op, a, b)?
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinInt { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Int(x)), Some(Value::Int(y))) => {
                                Value::Int(eval_int_bin(op, *x, *y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinFloat64 { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float64(x)), Some(Value::Float64(y))) => {
                                Value::Float64(eval_float_pair(op, *x, *y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinFloat32 { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float32(x)), Some(Value::Float32(y))) => {
                                Value::Float32(eval_float32_bin(op, *x, *y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BinBig { dst, op, lhs, rhs } => {
                        let v = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::BigInt(x)), Some(Value::BigInt(y))) => {
                                Value::BigInt(eval_bigint_bin_ref(op, x, y)?)
                            }
                            (Some(a), Some(b)) => eval_bin_ref(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::BigMulInt {
                        dst,
                        big,
                        int,
                        big_first,
                        take_big,
                    } => {
                        let small = match slots.get(int as usize).and_then(|s| s.as_ref()) {
                            Some(Value::Int(i)) => *i,
                            Some(other) => {
                                // Preserve the reference error/fallback semantics for
                                // unverified modules where the source is not an Int.
                                let casted = cast_ref(other, CastKind::BigInt)?;
                                let big_val = slot_ref(&slots, big)?;
                                let v = if big_first {
                                    eval_bin_ref(BinOp::Mul, big_val, &casted)?
                                } else {
                                    eval_bin_ref(BinOp::Mul, &casted, big_val)?
                                };
                                slots[dst as usize] = Some(v);
                                continue;
                            }
                            None => return Err(undefined_value(int)),
                        };
                        let v = if take_big {
                            match slots.get_mut(big as usize).and_then(|s| s.take()) {
                                Some(Value::BigInt(mut b)) => {
                                    // In-place scalar multiply reuses the
                                    // accumulator's digit allocation instead of
                                    // allocating a fresh BigInt every step.
                                    b *= small;
                                    Value::BigInt(b)
                                }
                                Some(other) => {
                                    slots[big as usize] = Some(other);
                                    let casted = Value::BigInt(BigInt::from(small));
                                    let big_val = slot_ref(&slots, big)?;
                                    let v = if big_first {
                                        eval_bin_ref(BinOp::Mul, big_val, &casted)?
                                    } else {
                                        eval_bin_ref(BinOp::Mul, &casted, big_val)?
                                    };
                                    slots[dst as usize] = Some(v);
                                    continue;
                                }
                                None => return Err(undefined_value(big)),
                            }
                        } else {
                            match slots.get(big as usize).and_then(|s| s.as_ref()) {
                                Some(Value::BigInt(b)) => {
                                    let mut owned = b.clone();
                                    owned *= small;
                                    Value::BigInt(owned)
                                }
                                Some(other) => {
                                    let casted = Value::BigInt(BigInt::from(small));
                                    let v = if big_first {
                                        eval_bin_ref(BinOp::Mul, other, &casted)?
                                    } else {
                                        eval_bin_ref(BinOp::Mul, &casted, other)?
                                    };
                                    slots[dst as usize] = Some(v);
                                    continue;
                                }
                                None => return Err(undefined_value(big)),
                            }
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Un { dst, op, src } => {
                        let v = {
                            let a = slot_ref(&slots, src)?;
                            eval_un_ref(op, a)?
                        };
                        slots[dst as usize] = Some(v);
                    }
                    FastOp::Cmp { dst, op, lhs, rhs } => {
                        let r = {
                            let a = slot_ref(&slots, lhs)?;
                            let b = slot_ref(&slots, rhs)?;
                            eval_value_cmp(op, a, b)?
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpInt { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Int(x)), Some(Value::Int(y))) => eval_int_cmp(op, *x, *y),
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpFloat64 { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float64(x)), Some(Value::Float64(y))) => {
                                eval_float64_cmp(op, *x, *y)
                            }
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpFloat32 { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::Float32(x)), Some(Value::Float32(y))) => {
                                eval_float32_cmp(op, *x, *y)
                            }
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::CmpBig { dst, op, lhs, rhs } => {
                        let r = match (
                            slots.get(lhs as usize).and_then(|s| s.as_ref()),
                            slots.get(rhs as usize).and_then(|s| s.as_ref()),
                        ) {
                            (Some(Value::BigInt(x)), Some(Value::BigInt(y))) => {
                                eval_bigint_cmp(op, x, y)
                            }
                            (Some(a), Some(b)) => eval_value_cmp(op, a, b)?,
                            (None, _) => return Err(undefined_value(lhs)),
                            (_, None) => return Err(undefined_value(rhs)),
                        };
                        slots[dst as usize] = Some(Value::Bool(r));
                    }
                    FastOp::Free { dst, src } => {
                        if let Some(Value::Tensor(_)) =
                            slots.get(src as usize).and_then(|x| x.as_ref())
                        {
                            self.tensors_freed += 1;
                        }
                        slots[src as usize] = None;
                        slots[dst as usize] = Some(Value::None);
                    }
                    FastOp::Slow { dst, vid } => {
                        let inst = &func.values[vid as usize].inst;
                        let compiled_fused =
                            plan.fused.get(vid as usize).and_then(|plan| plan.as_ref());
                        let out =
                            self.exec_inst(func, &mut slots, inst, depth, vid, compiled_fused)?;
                        slots[dst as usize] = Some(out);
                    }
                }
            }
            match pb.term {
                FastTerm::Br { target, edge } => {
                    apply_edge(&plan.edges[edge as usize], &mut slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::CondBr {
                    cond,
                    then_block,
                    then_edge,
                    else_block,
                    else_edge,
                } => {
                    let c = slot_ref(&slots, cond)?.as_bool()?;
                    let (target, edge) = if c {
                        (then_block, then_edge)
                    } else {
                        (else_block, else_edge)
                    };
                    apply_edge(&plan.edges[edge as usize], &mut slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::Return(opt) => {
                    return match opt {
                        Some(v) => match slots.get_mut(v as usize).and_then(|s| s.take()) {
                            Some(val) => Ok(val),
                            None => Err(undefined_value(v)),
                        },
                        None => Ok(Value::None),
                    };
                }
                FastTerm::Throw(v) => {
                    let val = slot_ref(&slots, v)?;
                    return Err(UirError::runtime(format!(
                        "uncaught exception: {}",
                        val.display_str()
                    )));
                }
                FastTerm::Unreachable => {
                    return Err(UirError::runtime(format!(
                        "reached unreachable terminator in bb{}",
                        block
                    )))
                }
            }
        }
    }

    /// Execute a verified scalar function on unboxed register banks.  Runtime
    /// argument kinds are validated up front; a mismatch returns `None`
    /// before `steps` or any scratch register is modified, preserving the
    /// reference-executor replay contract.
    fn run_fast_typed(
        &mut self,
        func: &Function,
        prog: &FastTypedFunction,
        args: &[Value],
    ) -> Option<Result<Value>> {
        if !fast_typed_args_match(func, prog, args) {
            return None;
        }
        Some(run_fast_typed_checked(prog, args, &mut self.steps))
    }

    /// Execute a verified scalar function on compact typed slots.  Returns
    /// `None` only when the supplied runtime argument types do not match the
    /// verified signature, in which case the caller falls back to the dynamic
    /// executor before touching `steps` or any observable state.
    fn run_typed(
        &mut self,
        func: &Function,
        plan: &CompiledFunction,
        args: &[Value],
    ) -> Option<Result<Value>> {
        if let Some(prog) = &plan.fast_typed {
            return self.run_fast_typed(func, prog, args);
        }
        let mut slots = vec![TVal::Unset; plan.nslots];
        for (p, a) in func.params.iter().zip(args.iter()) {
            let tv = match (&func.values[*p as usize].ty, a) {
                (Ty::Int, Value::Int(i)) => TVal::Int(*i),
                (Ty::Bool, Value::Bool(b)) => TVal::Bool(*b),
                (Ty::BigInt, Value::BigInt(b)) => TVal::BigInt(b.clone()),
                (Ty::Float64, Value::Float64(x)) => TVal::F64(*x),
                (Ty::Float32, Value::Float32(x)) => TVal::F32(*x),
                _ => return None,
            };
            slots[*p as usize] = tv;
        }
        let saved_steps = self.steps;
        match self.run_typed_core(plan, &mut slots) {
            Ok(Some(v)) => Some(Ok(v)),
            Ok(None) => {
                // Typed functions are side-effect-free scalar code, so a
                // kind-mismatch fallback replays cleanly on the reference
                // executor with the original step count.
                self.steps = saved_steps;
                None
            }
            Err(e) => Some(Err(e)),
        }
    }

    /// Returns `Ok(None)` when a runtime value kind does not match the
    /// statically-specialized operation, signalling a clean replay on the
    /// fully dynamic reference executor.
    fn run_typed_core(
        &mut self,
        plan: &CompiledFunction,
        slots: &mut [TVal],
    ) -> Result<Option<Value>> {
        let mut block: usize = 0;
        let mut phi_buf: Vec<TVal> = Vec::new();
        loop {
            self.steps += 1;
            let pb = &plan.blocks[block];
            for op in &pb.ops {
                match *op {
                    FastOp::Const { dst, k } => {
                        let v = match &plan.consts[k as usize] {
                            PreConst::Value(Value::BigInt(b)) => TVal::BigInt(b.clone()),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::ConstInt { dst, value } => slots[dst as usize] = TVal::Int(value),
                    FastOp::ConstBool { dst, value } => slots[dst as usize] = TVal::Bool(value),
                    FastOp::ConstFloat64 { dst, value } => slots[dst as usize] = TVal::F64(value),
                    FastOp::ConstFloat32 { dst, value } => slots[dst as usize] = TVal::F32(value),
                    FastOp::Copy { dst, src } => {
                        slots[dst as usize] = tslot_clone(slots, src)?;
                    }
                    FastOp::Cast { dst, src, to } => {
                        let v = {
                            let s = tslot_ref(slots, src)?;
                            tval_cast(s, to)?
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::CastIntBig { dst, src } => {
                        let v = match tslot_ref(slots, src)? {
                            TVal::Int(i) => TVal::BigInt(BigInt::from(*i)),
                            other => tval_cast(other, CastKind::BigInt)?,
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinInt { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::Int(x), TVal::Int(y)) => TVal::Int(eval_int_bin(op, *x, *y)?),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinFloat64 { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F64(x), TVal::F64(y)) => TVal::F64(eval_float_pair(op, *x, *y)?),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinFloat32 { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F32(x), TVal::F32(y)) => {
                                TVal::F32(eval_float32_bin(op, *x, *y)?)
                            }
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BinBig { dst, op, lhs, rhs } => {
                        let v = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::BigInt(x), TVal::BigInt(y)) => {
                                TVal::BigInt(eval_bigint_bin_ref(op, x, y)?)
                            }
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::BigMulInt {
                        dst,
                        big,
                        int,
                        big_first: _,
                        take_big,
                    } => {
                        let small = match tslot_ref(slots, int)? {
                            TVal::Int(i) => *i,
                            _ => return Ok(None),
                        };
                        let mut b = if take_big {
                            match tslot_take(slots, big)? {
                                TVal::BigInt(b) => b,
                                _ => return Ok(None),
                            }
                        } else {
                            match tslot_ref(slots, big)? {
                                TVal::BigInt(b) => b.clone(),
                                _ => return Ok(None),
                            }
                        };
                        b *= small;
                        slots[dst as usize] = TVal::BigInt(b);
                    }
                    FastOp::Un { dst, op, src } => {
                        let v = {
                            let a = tslot_ref(slots, src)?;
                            tval_un(op, a)?
                        };
                        slots[dst as usize] = v;
                    }
                    FastOp::CmpInt { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::Int(x), TVal::Int(y)) => eval_int_cmp(op, *x, *y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::CmpFloat64 { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F64(x), TVal::F64(y)) => eval_float64_cmp(op, *x, *y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::CmpFloat32 { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::F32(x), TVal::F32(y)) => eval_float32_cmp(op, *x, *y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::CmpBig { dst, op, lhs, rhs } => {
                        let r = match (tslot_ref(slots, lhs)?, tslot_ref(slots, rhs)?) {
                            (TVal::BigInt(x), TVal::BigInt(y)) => eval_bigint_cmp(op, x, y),
                            _ => return Ok(None),
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::Cmp { dst, op, lhs, rhs } => {
                        let r = {
                            let a = tslot_ref(slots, lhs)?;
                            let b = tslot_ref(slots, rhs)?;
                            tval_cmp(op, a, b)?
                        };
                        slots[dst as usize] = TVal::Bool(r);
                    }
                    FastOp::Bin { .. } | FastOp::Free { .. } | FastOp::Slow { .. } => {
                        return Ok(None);
                    }
                }
            }
            match pb.term {
                FastTerm::Br { target, edge } => {
                    apply_edge_typed(&plan.edges[edge as usize], slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::CondBr {
                    cond,
                    then_block,
                    then_edge,
                    else_block,
                    else_edge,
                } => {
                    let c = match tslot_ref(slots, cond)? {
                        TVal::Bool(b) => *b,
                        other => {
                            return Err(UirError::runtime(format!(
                                "expected bool value, got {}",
                                tval_type_name(other)
                            )))
                        }
                    };
                    let (target, edge) = if c {
                        (then_block, then_edge)
                    } else {
                        (else_block, else_edge)
                    };
                    apply_edge_typed(&plan.edges[edge as usize], slots, &mut phi_buf)?;
                    block = target as usize;
                }
                FastTerm::Return(opt) => {
                    let out = match opt {
                        Some(v) => tval_to_value(tslot_take(slots, v)?)?,
                        None => Value::None,
                    };
                    return Ok(Some(out));
                }
                FastTerm::Throw(v) => {
                    let val = tslot_ref(slots, v)?;
                    return Err(UirError::runtime(format!(
                        "uncaught exception: {}",
                        tval_type_name(val)
                    )));
                }
                FastTerm::Unreachable => {
                    return Err(UirError::runtime(format!(
                        "reached unreachable terminator in bb{}",
                        block
                    )))
                }
            }
        }
    }

    fn alloc_tensor(&mut self, t: Tensor) -> Value {
        self.tensors_allocated += 1;
        Value::Tensor(t)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_inst(
        &mut self,
        func: &Function,
        env: &mut [Option<Value>],
        inst: &Inst,
        depth: usize,
        cur: ValueId,
        compiled_fused: Option<&CompiledFusedExpr>,
    ) -> Result<Value> {
        let get = |v: ValueId| -> Result<Value> { Ok(get_env(env, v)?.clone()) };
        match inst {
            Inst::Param(_, _) | Inst::Phi(_) | Inst::Free(_) => {
                Err(UirError::runtime("instruction handled by frame loop"))
            }
            Inst::Const(c) => Value::from_const(c),
            Inst::Copy(v) => get(*v),
            Inst::Cast { value, to } => cast_value(get(*value)?, to),
            Inst::Bin { op, lhs, rhs } => {
                let a = get(*lhs)?;
                let b = get(*rhs)?;
                eval_value_bin(*op, a, b)
            }
            Inst::Un { op, value } => {
                let a = get(*value)?;
                eval_value_un(*op, a)
            }
            Inst::Cmp { op, lhs, rhs } => {
                let a = get(*lhs)?;
                let b = get(*rhs)?;
                eval_value_cmp(*op, &a, &b).map(Value::Bool)
            }
            Inst::Call { callee, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                if let Some(cb) = self.host_calls.get(callee).copied() {
                    if self.module.func_index(callee).is_none() {
                        return cb(&vals);
                    }
                }
                match self.module.func_index(callee) {
                    Some(idx) => self.call_depth(idx, vals, depth + 1),
                    None => Err(UirError::runtime(format!(
                        "call to undefined function '{}'",
                        callee
                    ))),
                }
            }
            Inst::CallValue { callee, args } => {
                let c = get(*callee)?;
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                match c {
                    Value::Closure { func, .. } => match self.module.func_index(&func) {
                        Some(idx) => self.call_depth(idx, vals, depth + 1),
                        None => Err(UirError::runtime(format!(
                            "closure references undefined function '{}'",
                            func
                        ))),
                    },
                    other => Err(UirError::runtime(format!(
                        "value of type {} is not callable",
                        other.type_name()
                    ))),
                }
            }
            Inst::Builtin { op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                self.eval_builtin(*op, &vals)
            }
            Inst::MakeList(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(get(*e)?);
                }
                Ok(Value::List(Rc::new(RefCell::new(out))))
            }
            Inst::MakeTuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(get(*e)?);
                }
                Ok(Value::Tuple(out))
            }
            Inst::MakeDict(pairs) => {
                let mut out: Vec<(Value, Value)> = Vec::with_capacity(pairs.len());
                for (k, v) in pairs {
                    let kv = get(*k)?;
                    let vv = get(*v)?;
                    if let Some(slot) = out.iter_mut().find(|(ek, _)| val_eq(ek, &kv)) {
                        slot.1 = vv;
                    } else {
                        out.push((kv, vv));
                    }
                }
                Ok(Value::Dict(Rc::new(RefCell::new(out))))
            }
            Inst::MakeSet(elems) => {
                let mut out: Vec<Value> = Vec::new();
                for e in elems {
                    let v = get(*e)?;
                    if !out.iter().any(|w| val_eq(w, &v)) {
                        out.push(v);
                    }
                }
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            Inst::MakeClosure {
                func: name,
                captures,
            } => {
                let mut caps = Vec::with_capacity(captures.len());
                for c in captures {
                    caps.push(get(*c)?);
                }
                Ok(Value::Closure {
                    func: name.clone(),
                    captures: caps,
                })
            }
            Inst::MakeObject { class, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get(*a)?);
                }
                let mut fields = HashMap::new();
                fields.insert("__args__".to_string(), Value::Tuple(vals));
                Ok(Value::Object(Rc::new(RefCell::new(Object {
                    class: class.clone(),
                    fields,
                }))))
            }
            Inst::GetAttr { obj, name } => {
                let o = get(*obj)?;
                match o {
                    Value::Object(o) => {
                        let ob = o.borrow();
                        ob.fields.get(name).cloned().ok_or_else(|| {
                            UirError::runtime(format!(
                                "object of class '{}' has no attribute '{}'",
                                ob.class, name
                            ))
                        })
                    }
                    Value::Tensor(t) => match name.as_str() {
                        "shape" => Ok(Value::Tensor(
                            Tensor::from_slice_i64(
                                &[t.ndim()],
                                &t.shape().iter().map(|x| *x as i64).collect::<Vec<_>>(),
                            )
                            .map_err(terr)?,
                        )),
                        _ => Err(UirError::runtime(format!(
                            "tensor has no attribute '{}'",
                            name
                        ))),
                    },
                    other => Err(UirError::runtime(format!(
                        "cannot read attribute '{}' of {}",
                        name,
                        other.type_name()
                    ))),
                }
            }
            Inst::SetAttr { obj, name, value } => {
                let o = get(*obj)?;
                let v = get(*value)?;
                match o {
                    Value::Object(o) => {
                        o.borrow_mut().fields.insert(name.clone(), v);
                        Ok(Value::None)
                    }
                    other => Err(UirError::runtime(format!(
                        "cannot set attribute '{}' on {}",
                        name,
                        other.type_name()
                    ))),
                }
            }
            Inst::GetItem { obj, key } => {
                let o = get(*obj)?;
                let k = get(*key)?;
                get_item(&o, &k)
            }
            Inst::SetItem { obj, key, value } => {
                let o = get(*obj)?;
                let k = get(*key)?;
                let v = get(*value)?;
                set_item(&o, &k, v)
            }
            Inst::TensorConst(t) => Ok(self.alloc_tensor(t.clone())),
            Inst::Splat {
                value,
                dtype,
                shape,
            } => {
                let x = get(*value)?.as_f64()?;
                Ok(self.alloc_tensor(Tensor::full(shape, x, *dtype)))
            }
            Inst::MakeTensor {
                dtype,
                shape,
                elems,
            } => {
                let mut vals = Vec::with_capacity(elems.len());
                for e in elems {
                    vals.push(get(*e)?.as_f64()?);
                }
                let t = Tensor::from_slice_with_dtype(shape, &vals, *dtype).map_err(terr)?;
                Ok(self.alloc_tensor(t))
            }
            Inst::TensorToScalar { value } => {
                let t = get_env(env, *value)?.as_tensor()?;
                // The first logical element of any non-empty view lives at its
                // storage offset, so read it directly without materialising a
                // Vec<f64> just to take `.first()`.
                let x = t.first_f64().unwrap_or(0.0);
                Ok(match &func.values[cur as usize].ty {
                    Ty::Float32 => Value::Float32(x as f32),
                    Ty::Float64 => Value::Float64(x),
                    Ty::Bool => Value::Bool(x != 0.0),
                    Ty::Int => Value::Int(x as i64),
                    _ => scalar_from_float(x, t.dtype()),
                })
            }
            Inst::DeviceTransfer { value, to } => {
                let t = get(*value)?;
                let t = t.as_tensor()?;
                match to {
                    UDevice::Cpu => Ok(Value::Tensor(
                        t.to_device(nyx_tensor::Device::Cpu).map_err(terr)?,
                    )),
                    other => Err(UirError::unsupported(format!(
                        "UIR interpreter cannot transfer tensors to {} (CPU only)",
                        other
                    ))),
                }
            }
            // Remaining tensor instructions share the kernel dispatcher.
            other if is_tensor_inst(other) => {
                // Borrow tensor operands directly from the frame environment:
                // no Value clones, no Tensor struct (shape/strides Vec) clones
                // and no per-instruction operand-vector allocation for the
                // common one/two/three-operand shapes.
                let (out_shape, out_dtype) = match &func.values[cur as usize].ty {
                    Ty::Tensor(tt) => (&tt.shape[..], tt.dtype),
                    other => {
                        return Err(UirError::runtime(format!(
                            "tensor instruction declared non-tensor type {}",
                            other
                        )))
                    }
                };
                let t = match other {
                    Inst::TensorUnary { value, .. }
                    | Inst::TensorScalar { value, .. }
                    | Inst::Clamp { value, .. }
                    | Inst::Reshape { value, .. }
                    | Inst::Transpose { value, .. }
                    | Inst::Permute { value, .. }
                    | Inst::Flatten { value, .. }
                    | Inst::Broadcast { value, .. }
                    | Inst::Reduce { value, .. }
                    | Inst::Softmax { value, .. }
                    | Inst::SoftmaxScaled { value, .. }
                    | Inst::LogSoftmax { value, .. } => {
                        let a = get_env(env, *value)?.as_tensor()?;
                        execute_tensor_inst(other, &[a], out_shape, out_dtype)?
                    }
                    Inst::TensorBin { lhs, rhs, .. } | Inst::MatMul { lhs, rhs } => {
                        let a = get_env(env, *lhs)?.as_tensor()?;
                        let b = get_env(env, *rhs)?.as_tensor()?;
                        execute_tensor_inst(other, &[a, b], out_shape, out_dtype)?
                    }
                    Inst::MatMulBias { lhs, rhs, bias }
                    | Inst::MatMulBiasAct { lhs, rhs, bias, .. } => {
                        let a = get_env(env, *lhs)?.as_tensor()?;
                        let b = get_env(env, *rhs)?.as_tensor()?;
                        let c = get_env(env, *bias)?.as_tensor()?;
                        execute_tensor_inst(other, &[a, b, c], out_shape, out_dtype)?
                    }
                    Inst::Embedding { weight, indices } => {
                        let a = get_env(env, *weight)?.as_tensor()?;
                        let b = get_env(env, *indices)?.as_tensor()?;
                        execute_tensor_inst(other, &[a, b], out_shape, out_dtype)?
                    }
                    Inst::LayerNorm {
                        value,
                        weight,
                        bias,
                        ..
                    } => {
                        let a = get_env(env, *value)?.as_tensor()?;
                        match (weight, bias) {
                            (Some(w), Some(b)) => {
                                let wt = get_env(env, *w)?.as_tensor()?;
                                let bt = get_env(env, *b)?.as_tensor()?;
                                execute_tensor_inst(other, &[a, wt, bt], out_shape, out_dtype)?
                            }
                            (Some(w), None) => {
                                let wt = get_env(env, *w)?.as_tensor()?;
                                execute_tensor_inst(other, &[a, wt], out_shape, out_dtype)?
                            }
                            (None, Some(b)) => {
                                let bt = get_env(env, *b)?.as_tensor()?;
                                execute_tensor_inst(other, &[a, bt], out_shape, out_dtype)?
                            }
                            (None, None) => execute_tensor_inst(other, &[a], out_shape, out_dtype)?,
                        }
                    }
                    Inst::RmsNorm { value, weight, .. } => {
                        let a = get_env(env, *value)?.as_tensor()?;
                        if let Some(w) = weight {
                            let wt = get_env(env, *w)?.as_tensor()?;
                            execute_tensor_inst(other, &[a, wt], out_shape, out_dtype)?
                        } else {
                            execute_tensor_inst(other, &[a], out_shape, out_dtype)?
                        }
                    }
                    Inst::FusedElementwise { inputs, .. } => {
                        // The common arities fit a stack array, avoiding a heap
                        // allocation for the operand slice on every fused op.
                        macro_rules! eval_fused_slice {
                            ($tensors:expr) => {{
                                let tensors: &[&Tensor] = $tensors;
                                match compiled_fused {
                                    Some(compiled) => eval_fused_compiled_refs(
                                        compiled, tensors, out_shape, out_dtype,
                                    )?,
                                    None => {
                                        execute_tensor_inst(other, tensors, out_shape, out_dtype)?
                                    }
                                }
                            }};
                        }
                        if inputs.is_empty() {
                            eval_fused_slice!(&[])
                        } else if inputs.len() <= 4 {
                            let first = get_env(env, inputs[0])?.as_tensor()?;
                            let mut arr: [&Tensor; 4] = [first; 4];
                            for (k, i) in inputs.iter().enumerate().skip(1) {
                                arr[k] = get_env(env, *i)?.as_tensor()?;
                            }
                            eval_fused_slice!(&arr[..inputs.len()])
                        } else {
                            let mut tensors: Vec<&Tensor> = Vec::with_capacity(inputs.len());
                            for i in inputs {
                                tensors.push(get_env(env, *i)?.as_tensor()?);
                            }
                            eval_fused_slice!(&tensors)
                        }
                    }
                    Inst::Concat { inputs, .. } => {
                        let mut tensors: Vec<&Tensor> = Vec::with_capacity(inputs.len());
                        for i in inputs {
                            tensors.push(get_env(env, *i)?.as_tensor()?);
                        }
                        execute_tensor_inst(other, &tensors, out_shape, out_dtype)?
                    }
                    _ => {
                        let uses = other.uses();
                        let mut tensors: Vec<&Tensor> = Vec::with_capacity(uses.len());
                        for u in uses {
                            tensors.push(get_env(env, u)?.as_tensor()?);
                        }
                        execute_tensor_inst(other, &tensors, out_shape, out_dtype)?
                    }
                };
                Ok(self.alloc_tensor(t))
            }
            Inst::Quantize {
                value,
                dtype,
                quant,
            } => {
                let t = get(*value)?;
                let t = t.as_tensor()?;
                let q = quantize_tensor(t, *dtype, quant)?;
                Ok(self.alloc_tensor(q))
            }
            Inst::Dequantize { value, dtype } => {
                let spec = match &func.values[*value as usize].ty {
                    Ty::Tensor(tt) => tt.quant.clone().ok_or_else(|| {
                        UirError::runtime("Dequantize operand type lacks quantisation spec")
                    })?,
                    other => {
                        return Err(UirError::runtime(format!(
                            "Dequantize operand has non-tensor type {}",
                            other
                        )))
                    }
                };
                let t = get(*value)?;
                let t = t.as_tensor()?;
                let q = dequantize_with_spec(t, &spec, *dtype)?;
                Ok(self.alloc_tensor(q))
            }
            Inst::TensorCast { value, dtype } => {
                let t = get(*value)?;
                let t = t.as_tensor()?;
                Ok(self.alloc_tensor(t.cast(*dtype)))
            }
            _ => Err(UirError::runtime("unimplemented instruction")),
        }
    }

    fn eval_builtin(&mut self, op: Builtin, vals: &[Value]) -> Result<Value> {
        match op {
            Builtin::Print => {
                let mut parts = Vec::with_capacity(vals.len());
                for v in vals {
                    parts.push(v.display_str());
                }
                let line = parts.join(" ");
                if self.echo {
                    println!("{}", line);
                }
                if !self.output.is_empty() {
                    self.output.push('\n');
                }
                self.output.push_str(&line);
                Ok(Value::None)
            }
            Builtin::Len => match vals.first() {
                Some(Value::Str(s)) => Ok(Value::Int(s.chars().count() as i64)),
                Some(Value::Bytes(b)) => Ok(Value::Int(b.len() as i64)),
                Some(Value::List(l)) => Ok(Value::Int(l.borrow().len() as i64)),
                Some(Value::Tuple(t)) => Ok(Value::Int(t.len() as i64)),
                Some(Value::Dict(d)) => Ok(Value::Int(d.borrow().len() as i64)),
                Some(Value::Set(s)) => Ok(Value::Int(s.borrow().len() as i64)),
                Some(other) => Err(UirError::runtime(format!(
                    "len() not defined for {}",
                    other.type_name()
                ))),
                None => Err(UirError::runtime("len() expects one argument")),
            },
            Builtin::ToStr => {
                let v = vals
                    .first()
                    .ok_or_else(|| UirError::runtime("str() expects one argument"))?;
                Ok(Value::Str(v.display_str()))
            }
            Builtin::Abs => {
                let v = vals
                    .first()
                    .ok_or_else(|| UirError::runtime("abs() expects one argument"))?;
                match v {
                    Value::Int(i) => Ok(Value::Int(i.wrapping_abs())),
                    Value::BigInt(b) => Ok(Value::BigInt(b.abs())),
                    Value::Float32(x) => Ok(Value::Float32(x.abs())),
                    Value::Float64(x) => Ok(Value::Float64(x.abs())),
                    other => Err(UirError::runtime(format!(
                        "abs() not defined for {}",
                        other.type_name()
                    ))),
                }
            }
            Builtin::Min | Builtin::Max => {
                if vals.len() != 2 {
                    return Err(UirError::runtime(format!(
                        "{}() expects two arguments",
                        op.name()
                    )));
                }
                let want_min = matches!(op, Builtin::Min);
                match (&vals[0], &vals[1]) {
                    (Value::Int(a), Value::Int(b)) => Ok(Value::Int(if want_min {
                        (*a).min(*b)
                    } else {
                        (*a).max(*b)
                    })),
                    (Value::Float32(a), Value::Float32(b)) => {
                        Ok(Value::Float32(if want_min { a.min(*b) } else { a.max(*b) }))
                    }
                    (Value::Float64(a), Value::Float64(b)) => {
                        Ok(Value::Float64(if want_min { a.min(*b) } else { a.max(*b) }))
                    }
                    (Value::BigInt(a), Value::BigInt(b)) => Ok(Value::BigInt(if want_min {
                        if a <= b {
                            a.clone()
                        } else {
                            b.clone()
                        }
                    } else if a >= b {
                        a.clone()
                    } else {
                        b.clone()
                    })),
                    _ => Err(UirError::runtime(format!(
                        "{}() requires two equal numeric types",
                        op.name()
                    ))),
                }
            }
            Builtin::Sqrt => match vals.first() {
                Some(Value::Float32(x)) => Ok(Value::Float32(x.sqrt())),
                Some(Value::Float64(x)) => Ok(Value::Float64(x.sqrt())),
                _ => Err(UirError::runtime("sqrt() requires a float")),
            },
            Builtin::RangeCond => {
                if vals.len() != 3 {
                    return Err(UirError::runtime("range_cond expects 3 arguments"));
                }
                let iv = vals[0].as_i64()?;
                let end = vals[1].as_i64()?;
                let step = vals[2].as_i64()?;
                Ok(Value::Bool(if step > 0 {
                    iv < end
                } else if step < 0 {
                    iv > end
                } else {
                    false
                }))
            }
            Builtin::Assert => {
                let cond = vals
                    .first()
                    .ok_or_else(|| UirError::runtime("assert expects a condition"))?
                    .as_bool()?;
                if cond {
                    Ok(Value::None)
                } else {
                    let msg = vals
                        .get(1)
                        .map(|v| v.display_str())
                        .unwrap_or_else(|| "assertion failed".to_string());
                    Err(UirError::runtime(format!("assertion failed: {}", msg)))
                }
            }
        }
    }
}

fn scalar_from_float(x: f64, d: DType) -> Value {
    match d {
        DType::F16 | DType::BF16 | DType::F32 => Value::Float32(x as f32),
        DType::F64 => Value::Float64(x),
        DType::Bool => Value::Bool(x != 0.0),
        _ => Value::Int(x as i64),
    }
}

pub fn is_tensor_inst(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::TensorBin { .. }
            | Inst::TensorUnary { .. }
            | Inst::TensorScalar { .. }
            | Inst::Clamp { .. }
            | Inst::FusedElementwise { .. }
            | Inst::MatMul { .. }
            | Inst::MatMulBias { .. }
            | Inst::MatMulBiasAct { .. }
            | Inst::Reshape { .. }
            | Inst::Transpose { .. }
            | Inst::Permute { .. }
            | Inst::Flatten { .. }
            | Inst::Broadcast { .. }
            | Inst::Concat { .. }
            | Inst::Reduce { .. }
            | Inst::Softmax { .. }
            | Inst::SoftmaxScaled { .. }
            | Inst::LogSoftmax { .. }
            | Inst::LayerNorm { .. }
            | Inst::RmsNorm { .. }
            | Inst::Embedding { .. }
    )
}

pub fn get_env(env: &[Option<Value>], v: ValueId) -> Result<&Value> {
    env.get(v as usize)
        .and_then(|x| x.as_ref())
        .ok_or_else(|| UirError::runtime(format!("read of undefined value v{}", v)))
}

fn get_item(obj: &Value, key: &Value) -> Result<Value> {
    match obj {
        Value::List(l) => {
            let l = l.borrow();
            let i = key.as_i64()?;
            let idx = normalize_index(i, l.len())?;
            Ok(l[idx].clone())
        }
        Value::Tuple(t) => {
            let i = key.as_i64()?;
            let idx = normalize_index(i, t.len())?;
            Ok(t[idx].clone())
        }
        Value::Str(s) => {
            let i = key.as_i64()?;
            let chars: Vec<char> = s.chars().collect();
            let idx = normalize_index(i, chars.len())?;
            Ok(Value::Str(chars[idx].to_string()))
        }
        Value::Bytes(b) => {
            let i = key.as_i64()?;
            let idx = normalize_index(i, b.len())?;
            Ok(Value::Int(b[idx] as i64))
        }
        Value::Dict(d) => {
            let d = d.borrow();
            d.iter()
                .find(|(k, _)| val_eq(k, key))
                .map(|(_, v)| v.clone())
                .ok_or_else(|| UirError::runtime("dict key not found"))
        }
        other => Err(UirError::runtime(format!(
            "cannot index value of type {}",
            other.type_name()
        ))),
    }
}

fn normalize_index(i: i64, len: usize) -> Result<usize> {
    let idx = if i < 0 { i + len as i64 } else { i };
    if idx < 0 || (idx as usize) >= len {
        Err(UirError::runtime(format!(
            "index {} out of range for length {}",
            i, len
        )))
    } else {
        Ok(idx as usize)
    }
}

fn set_item(obj: &Value, key: &Value, v: Value) -> Result<Value> {
    match obj {
        Value::List(l) => {
            let i = key.as_i64()?;
            let mut l = l.borrow_mut();
            let len = l.len();
            let idx = normalize_index(i, len)?;
            l[idx] = v;
            Ok(Value::None)
        }
        Value::Dict(d) => {
            let mut d = d.borrow_mut();
            if let Some(slot) = d.iter_mut().find(|(k, _)| val_eq(k, key)) {
                slot.1 = v;
            } else {
                d.push((key.clone(), v));
            }
            Ok(Value::None)
        }
        other => Err(UirError::runtime(format!(
            "item assignment not supported for {}",
            other.type_name()
        ))),
    }
}

pub fn cast_value(v: Value, to: &Ty) -> Result<Value> {
    cast_ref_ty(&v, to)
}

fn cast_ref(v: &Value, to: CastKind) -> Result<Value> {
    let ty = match to {
        CastKind::Bool => Ty::Bool,
        CastKind::Int => Ty::Int,
        CastKind::BigInt => Ty::BigInt,
        CastKind::Float32 => Ty::Float32,
        CastKind::Float64 => Ty::Float64,
    };
    cast_ref_ty(v, &ty)
}

fn cast_ref_ty(v: &Value, to: &Ty) -> Result<Value> {
    if matches!(v, Value::BigInt(_)) || matches!(to, Ty::BigInt) {
        return cast_bigint_ref(v, to);
    }
    let c = match v {
        Value::None => Const::None,
        Value::Bool(b) => Const::Bool(*b),
        Value::Int(i) => Const::Int(*i),
        Value::Float32(x) => Const::Float32(*x),
        Value::Float64(x) => Const::Float64(*x),
        other => {
            return Err(UirError::runtime(format!(
                "cannot cast {} value",
                other.type_name()
            )))
        }
    };
    let from = match v {
        Value::None => Ty::None,
        Value::Bool(_) => Ty::Bool,
        Value::Int(_) => Ty::Int,
        Value::Float32(_) => Ty::Float32,
        Value::Float64(_) => Ty::Float64,
        _ => Ty::Any,
    };
    let out = eval_cast(&from, to, &c)?;
    Value::from_const(&out)
}

fn cast_bigint_ref(v: &Value, to: &Ty) -> Result<Value> {
    match to {
        Ty::BigInt => {
            let b = match v {
                Value::BigInt(b) => b.clone(),
                Value::Bool(b) => BigInt::from(*b as i64),
                Value::Int(i) => BigInt::from(*i),
                Value::Float32(x) => BigInt::from(*x as i64),
                Value::Float64(x) => BigInt::from(*x as i64),
                other => {
                    return Err(UirError::runtime(format!(
                        "cannot cast {} to bigint",
                        other.type_name()
                    )))
                }
            };
            Ok(Value::BigInt(b))
        }
        Ty::Int => Ok(Value::Int(match v {
            Value::BigInt(b) => bigint_to_i64(b),
            Value::Int(i) => *i,
            Value::Bool(b) => *b as i64,
            Value::Float32(x) => *x as i64,
            Value::Float64(x) => *x as i64,
            other => {
                return Err(UirError::runtime(format!(
                    "cannot cast {} to int",
                    other.type_name()
                )))
            }
        })),
        Ty::Float64 => Ok(Value::Float64(match v {
            Value::BigInt(b) => b.to_f64().unwrap_or(f64::NAN),
            other => other.as_f64()?,
        })),
        Ty::Float32 => Ok(Value::Float32(match v {
            Value::BigInt(b) => b.to_f64().unwrap_or(f64::NAN) as f32,
            other => other.as_f64()? as f32,
        })),
        Ty::Bool => Ok(Value::Bool(match v {
            Value::BigInt(b) => !b.is_zero(),
            other => other.as_i64()? != 0,
        })),
        other => Err(UirError::unsupported(format!(
            "cast to {} is not implemented",
            other
        ))),
    }
}

pub fn eval_value_bin(op: BinOp, a: Value, b: Value) -> Result<Value> {
    eval_bin_ref(op, &a, &b)
}

/// Binary operation on borrowed operands: the hot path of the interpreter
/// never clones operands just to feed an arithmetic operator.
fn eval_int_bin(op: BinOp, x: i64, y: i64) -> Result<i64> {
    Ok(match op {
        BinOp::Add => x.wrapping_add(y),
        BinOp::Sub => x.wrapping_sub(y),
        BinOp::Mul => x.wrapping_mul(y),
        BinOp::Div => {
            if y == 0 {
                return Err(UirError::runtime("integer division by zero"));
            }
            x.wrapping_div(y)
        }
        BinOp::FloorDiv => {
            if y == 0 {
                return Err(UirError::runtime("integer floor division by zero"));
            }
            floor_div_i64(x, y)
        }
        BinOp::Mod => {
            if y == 0 {
                return Err(UirError::runtime("integer modulo by zero"));
            }
            floor_mod_i64(x, y)
        }
        BinOp::Pow => {
            if y < 0 {
                return Err(UirError::runtime("negative exponent for integer power"));
            }
            let mut base = x;
            let mut exp = y as u64;
            let mut acc: i64 = 1;
            while exp > 0 {
                if exp & 1 == 1 {
                    acc = acc.wrapping_mul(base);
                }
                base = base.wrapping_mul(base);
                exp >>= 1;
            }
            acc
        }
        BinOp::Shl => {
            if !(0..64).contains(&y) {
                return Err(UirError::runtime("shift count out of range 0..64"));
            }
            x.wrapping_shl(y as u32)
        }
        BinOp::Shr => {
            if !(0..64).contains(&y) {
                return Err(UirError::runtime("shift count out of range 0..64"));
            }
            x >> (y as u32)
        }
        BinOp::BitAnd => x & y,
        BinOp::BitOr => x | y,
        BinOp::BitXor => x ^ y,
    })
}

fn eval_float32_bin(op: BinOp, x: f32, y: f32) -> Result<f32> {
    Ok(match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => {
            if y == 0.0 {
                return Err(UirError::runtime("float division by zero"));
            }
            x / y
        }
        _ => eval_float_pair(op, x as f64, y as f64)? as f32,
    })
}

fn eval_bin_ref(op: BinOp, a: &Value, b: &Value) -> Result<Value> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(Value::Int(eval_int_bin(op, *x, *y)?)),
        (Value::Float64(x), Value::Float64(y)) => Ok(Value::Float64(eval_float_pair(op, *x, *y)?)),
        (Value::Float32(x), Value::Float32(y)) => Ok(Value::Float32(eval_float32_bin(op, *x, *y)?)),
        (Value::Str(x), Value::Str(y)) if op == BinOp::Add => {
            let mut s = String::with_capacity(x.len() + y.len());
            s.push_str(x);
            s.push_str(y);
            Ok(Value::Str(s))
        }
        (Value::List(x), Value::List(y)) if op == BinOp::Add => {
            let mut out = x.borrow().clone();
            out.extend(y.borrow().iter().cloned());
            Ok(Value::List(Rc::new(RefCell::new(out))))
        }
        (Value::Tuple(x), Value::Tuple(y)) if op == BinOp::Add => {
            let mut out = x.clone();
            out.extend(y.iter().cloned());
            Ok(Value::Tuple(out))
        }
        (Value::BigInt(x), Value::BigInt(y)) => eval_bigint_bin_ref(op, x, y).map(Value::BigInt),
        _ => Err(UirError::runtime(format!(
            "binary '{}' is not defined for {} and {}",
            op.name(),
            a.type_name(),
            b.type_name()
        ))),
    }
}

fn eval_float_pair(op: BinOp, x: f64, y: f64) -> Result<f64> {
    Ok(match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => {
            if y == 0.0 {
                return Err(UirError::runtime("float division by zero"));
            }
            x / y
        }
        BinOp::FloorDiv => {
            if y == 0.0 {
                return Err(UirError::runtime("float floor division by zero"));
            }
            (x / y).floor()
        }
        BinOp::Mod => {
            if y == 0.0 {
                return Err(UirError::runtime("float modulo by zero"));
            }
            let r = x - (x / y).floor() * y;
            if r == 0.0 {
                0.0
            } else {
                r
            }
        }
        BinOp::Pow => x.powf(y),
        _ => return Err(UirError::runtime("bitwise operation on float")),
    })
}

pub fn eval_bigint_bin(op: BinOp, x: BigInt, y: BigInt) -> Result<BigInt> {
    eval_bigint_bin_ref(op, &x, &y)
}

fn eval_bigint_bin_ref(op: BinOp, x: &BigInt, y: &BigInt) -> Result<BigInt> {
    Ok(match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => {
            if y.is_zero() {
                return Err(UirError::runtime("bigint division by zero"));
            }
            x / y
        }
        BinOp::FloorDiv => {
            if y.is_zero() {
                return Err(UirError::runtime("bigint floor division by zero"));
            }
            floor_div_big_ref(x, y)
        }
        BinOp::Mod => {
            if y.is_zero() {
                return Err(UirError::runtime("bigint modulo by zero"));
            }
            let q = floor_div_big_ref(x, y);
            let rem = x - &q * y;
            rem
        }
        BinOp::Pow => {
            if y.is_negative() {
                return Err(UirError::runtime("negative exponent for bigint power"));
            }
            let exp = y
                .to_u32()
                .ok_or_else(|| UirError::runtime("bigint exponent too large"))?;
            x.pow(exp)
        }
        BinOp::Shl => {
            if y.is_negative() {
                return Err(UirError::runtime("negative shift count"));
            }
            let s = y
                .to_usize()
                .ok_or_else(|| UirError::runtime("shift count too large"))?;
            x << s
        }
        BinOp::Shr => {
            if y.is_negative() {
                return Err(UirError::runtime("negative shift count"));
            }
            let s = y
                .to_usize()
                .ok_or_else(|| UirError::runtime("shift count too large"))?;
            x >> s
        }
        BinOp::BitAnd => x & y,
        BinOp::BitOr => x | y,
        BinOp::BitXor => x ^ y,
    })
}

fn floor_div_big_ref(x: &BigInt, y: &BigInt) -> BigInt {
    let q = x / y;
    let r = x % y;
    if !r.is_zero() && (r.is_negative() != y.is_negative()) {
        q - 1
    } else {
        q
    }
}

fn eval_value_un(op: UnOp, a: Value) -> Result<Value> {
    eval_un_ref(op, &a)
}

fn eval_un_ref(op: UnOp, a: &Value) -> Result<Value> {
    match (op, a) {
        (UnOp::Neg, Value::Int(x)) => Ok(Value::Int(x.wrapping_neg())),
        (UnOp::Pos, Value::Int(x)) => Ok(Value::Int(*x)),
        (UnOp::Neg, Value::Float32(x)) => Ok(Value::Float32(-*x)),
        (UnOp::Pos, Value::Float32(x)) => Ok(Value::Float32(*x)),
        (UnOp::Neg, Value::Float64(x)) => Ok(Value::Float64(-*x)),
        (UnOp::Pos, Value::Float64(x)) => Ok(Value::Float64(*x)),
        (UnOp::Not, Value::Bool(b)) => Ok(Value::Bool(!*b)),
        (UnOp::Invert, Value::Int(x)) => Ok(Value::Int(!*x)),
        (UnOp::Neg, Value::BigInt(b)) => Ok(Value::BigInt(-b)),
        (UnOp::Pos, Value::BigInt(b)) => Ok(Value::BigInt(b.clone())),
        (UnOp::Invert, Value::BigInt(b)) => {
            let neg = -b;
            Ok(Value::BigInt(neg - 1))
        }
        (op, v) => Err(UirError::runtime(format!(
            "unary '{}' not defined for {}",
            op.name(),
            v.type_name()
        ))),
    }
}

fn eval_value_cmp(op: CmpOp, a: &Value, b: &Value) -> Result<bool> {
    if matches!(op, CmpOp::Eq | CmpOp::NotEq) {
        let eq = val_eq(a, b);
        return Ok(if op == CmpOp::Eq { eq } else { !eq });
    }
    let ord = match (a, b) {
        (Value::Int(x), Value::Int(y)) => x.partial_cmp(y),
        (Value::BigInt(x), Value::BigInt(y)) => x.partial_cmp(y),
        (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y),
        (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y),
        (Value::Str(x), Value::Str(y)) => x.partial_cmp(y),
        (Value::Bytes(x), Value::Bytes(y)) => x.partial_cmp(y),
        (Value::Bool(x), Value::Bool(y)) => x.partial_cmp(y),
        _ => {
            return Err(UirError::runtime(format!(
                "ordered comparison not defined for {} and {}",
                a.type_name(),
                b.type_name()
            )))
        }
    };
    Ok(match op {
        CmpOp::Lt => matches!(ord, Some(std::cmp::Ordering::Less)),
        CmpOp::LtE => matches!(
            ord,
            Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
        ),
        CmpOp::Gt => matches!(ord, Some(std::cmp::Ordering::Greater)),
        CmpOp::GtE => matches!(
            ord,
            Some(std::cmp::Ordering::Greater) | Some(std::cmp::Ordering::Equal)
        ),
        _ => false,
    })
}

fn eval_int_cmp(op: CmpOp, x: i64, y: i64) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

fn eval_float64_cmp(op: CmpOp, x: f64, y: f64) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

fn eval_float32_cmp(op: CmpOp, x: f32, y: f32) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

fn eval_bigint_cmp(op: CmpOp, x: &BigInt, y: &BigInt) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::NotEq => x != y,
        CmpOp::Lt => x < y,
        CmpOp::LtE => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::GtE => x >= y,
    }
}

/// Convenience: constant-fold helper for tests.
pub fn const_value(c: &Const) -> Result<Value> {
    Value::from_const(c)
}

#[cfg(test)]
mod plan_move_tests {
    use super::*;

    fn factorial_like() -> Module {
        let mut m = Module::new("move_factorial");
        let mut f = Function::new("main", &[], Ty::BigInt);
        let n = f.emit(0, Inst::Const(Const::Int(6)), Ty::Int);
        let one_i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let one_b = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: one_i,
                rhs: n,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let acc_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
        let i_big = f.emit(
            loop_b,
            Inst::Cast {
                value: i_phi,
                to: Ty::BigInt,
            },
            Ty::BigInt,
        );
        let next_acc = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Mul,
                lhs: acc_phi,
                rhs: i_big,
            },
            Ty::BigInt,
        );
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one_i,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: n,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
        f.values[acc_phi as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::BigInt);
        f.values[res as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        m
    }

    #[test]
    fn loop_carried_bigint_phi_copies_move_dead_sources() {
        let m = factorial_like();
        let plan = CompiledModule::compile(&m);
        let cf = &plan.functions[0];
        assert!(cf.typed, "pure scalar factorial plan uses typed executor");
        // Cast+multiply fusion removes the per-iteration temporary BigInt and
        // reuses the dead accumulator buffer in place.
        assert_eq!(cf.blocks[1].ops.len(), 3);
        assert!(cf.blocks[1]
            .ops
            .iter()
            .any(|op| matches!(op, FastOp::BigMulInt { take_big: true, .. })));
        assert!(!cf.blocks[1]
            .ops
            .iter()
            .any(|op| matches!(op, FastOp::CastIntBig { .. })));
        // Loop block has back-edge and exit-edge; find edges from block 1.
        let back = cf
            .edges
            .iter()
            .find(|e| e.from == 1 && e.to == 1)
            .expect("back edge");
        assert_eq!(back.copies.len(), 2);
        // next_i and next_acc are dead after the back edge => moved.
        assert!(back.copies.iter().all(|c| c.move_src));
        let exit = cf
            .edges
            .iter()
            .find(|e| e.from == 1 && e.to == 2)
            .expect("exit edge");
        assert_eq!(exit.copies.len(), 1);
        assert!(exit.copies[0].move_src);
        // Entry -> loop copies i from `one_i`, which is still read inside the
        // loop body, so that copy must clone; `one_b` is only needed on the
        // entry->exit edge taken on the other control path, so it moves.
        let entry = cf
            .edges
            .iter()
            .find(|e| e.from == 0 && e.to == 1)
            .expect("entry edge");
        assert_eq!(entry.copies.len(), 2);
        let i_copy = entry.copies.iter().find(|c| c.dst == 4).unwrap();
        assert!(!i_copy.move_src, "one_i is live in loop => clone");
        let acc_copy = entry.copies.iter().find(|c| c.dst == 5).unwrap();
        assert!(acc_copy.move_src, "one_b is dead after edge => move");
    }

    #[test]
    fn bigmul_fusion_keeps_live_accumulator_and_is_correct() {
        // Same loop as factorial_like, plus an extra read of the accumulator
        // after the multiply: fusion must still happen but must clone the
        // accumulator rather than take it.
        let mut m = Module::new("move_factorial_live_acc");
        let mut f = Function::new("main", &[], Ty::BigInt);
        let n = f.emit(0, Inst::Const(Const::Int(6)), Ty::Int);
        let one_i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let one_b = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: one_i,
                rhs: n,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let acc_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
        let i_big = f.emit(
            loop_b,
            Inst::Cast {
                value: i_phi,
                to: Ty::BigInt,
            },
            Ty::BigInt,
        );
        let next_acc = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Mul,
                lhs: acc_phi,
                rhs: i_big,
            },
            Ty::BigInt,
        );
        let _live = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: acc_phi,
                rhs: acc_phi,
            },
            Ty::BigInt,
        );
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one_i,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: n,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
        f.values[acc_phi as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::BigInt);
        f.values[res as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        let cf = &plan.functions[0];
        assert!(cf.blocks[1].ops.iter().any(|op| matches!(
            op,
            FastOp::BigMulInt {
                take_big: false,
                ..
            }
        )));
        let mut interp = Interpreter::new(&m);
        let out = interp.run_entry(&[]).unwrap();
        let Value::BigInt(v) = out else {
            panic!("expected BigInt, got {out:?}");
        };
        assert_eq!(v.to_string(), "720");
    }

    #[test]
    fn typed_executor_replays_on_dynamic_type_mismatch() {
        // Unverified module whose declared scalar types lie about a cast
        // result.  The typed executor must detect the runtime kind mismatch
        // and replay on the dynamic executor without double-counting steps or
        // changing reference semantics.
        let mut m = Module::new("typed_fallback");
        let mut f = Function::new("f", &[("x", Ty::Int)], Ty::Int);
        let x = f.params[0];
        let casted = f.emit(
            0,
            Inst::Cast {
                value: x,
                to: Ty::Float64,
            },
            Ty::Int,
        );
        let doubled = f.emit(
            0,
            Inst::Bin {
                op: BinOp::Add,
                lhs: casted,
                rhs: casted,
            },
            Ty::Int,
        );
        f.set_term(0, Term::Return(Some(doubled)));
        m.add_function(f);
        m.entry = Some("f".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        assert!(plan.functions[0].typed, "structurally scalar plan is typed");

        let mut interp = Interpreter::new(&m);
        let out = interp.call("f", &[Value::Int(2)]).unwrap();
        match out {
            Value::Float64(v) => assert_eq!(v, 4.0),
            other => panic!("expected dynamic Float64 result, got {other:?}"),
        }
        assert_eq!(interp.steps, 1, "fallback must not double-count blocks");

        // Argument kind mismatch is rejected by typed entry and replayed on
        // the dynamic executor as well (Float64 cast is identity -> 3.0).
        let mut interp = Interpreter::new(&m);
        let out = interp.call("f", &[Value::Float64(1.5)]).unwrap();
        match out {
            Value::Float64(v) => assert_eq!(v, 3.0),
            other => panic!("expected dynamic Float64 result, got {other:?}"),
        }
        assert_eq!(interp.steps, 1);
    }
}

#[cfg(test)]
mod fast_typed_tests {
    use super::*;
    use crate::verify::verify;

    fn big(s: &str) -> BigInt {
        s.parse().unwrap()
    }

    fn value_same(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Float64(x), Value::Float64(y)) => x.to_bits() == y.to_bits(),
            (Value::Float32(x), Value::Float32(y)) => x.to_bits() == y.to_bits(),
            _ => format!("{:?}", a) == format!("{:?}", b),
        }
    }

    fn finish(m: &mut Module) {
        m.refresh_metadata();
        verify(m).unwrap();
    }

    /// Run `calls` on the verified fast-register plan and on a clone whose
    /// `fast_typed` field is cleared (checked TVal executor), asserting exact
    /// value bits, errors and step counts after every call.
    fn assert_parity(m: &Module, calls: &[(&str, Vec<Value>)], expect_fast: bool) {
        let fast_plan = Arc::new(CompiledModule::compile(m));
        if expect_fast {
            for f in &m.funcs {
                let idx = m.func_index(&f.name).unwrap();
                assert!(
                    fast_plan.functions[idx].fast_typed.is_some(),
                    "function '{}' should compile to the verified register plan",
                    f.name
                );
            }
        }
        let mut slow_plan = (*fast_plan).clone();
        for f in &mut slow_plan.functions {
            f.fast_typed = None;
        }
        let mut fast = Interpreter::with_compiled(m, Arc::clone(&fast_plan));
        let mut slow = Interpreter::with_compiled(m, Arc::new(slow_plan));
        for (name, args) in calls {
            let idx = m.func_index(name).unwrap();
            let a = fast.call_index(idx, args);
            let b = slow.call_index(idx, args);
            match (&a, &b) {
                (Ok(x), Ok(y)) => assert!(
                    value_same(x, y),
                    "{} mismatch on {:?}: fast={:?} slow={:?}",
                    name,
                    args,
                    x,
                    y
                ),
                (Err(x), Err(y)) => assert_eq!(
                    format!("{:?}", x),
                    format!("{:?}", y),
                    "{} error mismatch on {:?}",
                    name,
                    args
                ),
                _ => panic!(
                    "{} ok/err mismatch on {:?}: fast={:?} slow={:?}",
                    name, args, a, b
                ),
            }
            assert_eq!(
                fast.steps, slow.steps,
                "{} step count mismatch on {:?}",
                name, args
            );
        }
    }

    fn int_ops_module() -> Module {
        let mut m = Module::new("fast_int_ops");
        let mut f = Function::new("int_ops", &[("a", Ty::Int), ("b", Ty::Int)], Ty::Int);
        let a = f.params[0];
        let b = f.params[1];
        let mut acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Neg,
                value: a,
            },
            Ty::Int,
        );
        acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Pos,
                value: acc,
            },
            Ty::Int,
        );
        acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Invert,
                value: acc,
            },
            Ty::Int,
        );
        for op in [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::Div,
            BinOp::FloorDiv,
            BinOp::Mod,
            BinOp::Pow,
            BinOp::Shl,
            BinOp::Shr,
            BinOp::BitAnd,
            BinOp::BitOr,
            BinOp::BitXor,
        ] {
            acc = f.emit(
                0,
                Inst::Bin {
                    op,
                    lhs: acc,
                    rhs: b,
                },
                Ty::Int,
            );
        }
        // Comparison parity, converted to ints and mixed into the checksum.
        let mut add_cmp = |op: CmpOp, lhs: ValueId, rhs: ValueId, acc: ValueId| {
            let c = f.emit(0, Inst::Cmp { op, lhs, rhs }, Ty::Bool);
            let i = f.emit(
                0,
                Inst::Cast {
                    value: c,
                    to: Ty::Int,
                },
                Ty::Int,
            );
            f.emit(
                0,
                Inst::Bin {
                    op: BinOp::Add,
                    lhs: acc,
                    rhs: i,
                },
                Ty::Int,
            )
        };
        let c = add_cmp(CmpOp::Lt, a, b, acc);
        let c = add_cmp(CmpOp::LtE, a, b, c);
        let c = add_cmp(CmpOp::Gt, a, b, c);
        let c = add_cmp(CmpOp::GtE, a, b, c);
        let c = add_cmp(CmpOp::Eq, a, b, c);
        acc = add_cmp(CmpOp::NotEq, a, b, c);
        f.set_term(0, Term::Return(Some(acc)));
        m.add_function(f);
        m.entry = Some("int_ops".into());
        finish(&mut m);
        m
    }

    fn float_ops_module(name: &str, ty: Ty) -> Module {
        let mut m = Module::new(name);
        let mut f = Function::new(name, &[("x", ty.clone()), ("y", ty.clone())], ty.clone());
        let x = f.params[0];
        let y = f.params[1];
        let mut acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Neg,
                value: x,
            },
            ty.clone(),
        );
        acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Pos,
                value: acc,
            },
            ty.clone(),
        );
        for op in [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::Div,
            BinOp::FloorDiv,
            BinOp::Mod,
            BinOp::Pow,
        ] {
            acc = f.emit(
                0,
                Inst::Bin {
                    op,
                    lhs: acc,
                    rhs: y,
                },
                ty.clone(),
            );
        }
        f.set_term(0, Term::Return(Some(acc)));
        m.add_function(f);
        m.entry = Some(name.into());
        finish(&mut m);
        m
    }

    fn bigint_ops_module() -> Module {
        let mut m = Module::new("fast_bigint_ops");
        let mut f = Function::new(
            "big_ops",
            &[("a", Ty::BigInt), ("b", Ty::BigInt)],
            Ty::BigInt,
        );
        let a = f.params[0];
        let b = f.params[1];
        let mut acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Neg,
                value: a,
            },
            Ty::BigInt,
        );
        acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Pos,
                value: acc,
            },
            Ty::BigInt,
        );
        acc = f.emit(
            0,
            Inst::Un {
                op: UnOp::Invert,
                value: acc,
            },
            Ty::BigInt,
        );
        for op in [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::Div,
            BinOp::FloorDiv,
            BinOp::Mod,
            BinOp::Pow,
            BinOp::Shl,
            BinOp::Shr,
            BinOp::BitAnd,
            BinOp::BitOr,
            BinOp::BitXor,
        ] {
            acc = f.emit(
                0,
                Inst::Bin {
                    op,
                    lhs: acc,
                    rhs: b,
                },
                Ty::BigInt,
            );
        }
        f.set_term(0, Term::Return(Some(acc)));
        m.add_function(f);
        m.entry = Some("big_ops".into());
        finish(&mut m);
        m
    }

    #[test]
    fn fast_typed_executor_matches_checked_executor_on_all_banks_and_errors() {
        let m = int_ops_module();
        assert_parity(
            &m,
            &[
                ("int_ops", vec![Value::Int(7), Value::Int(3)]),
                ("int_ops", vec![Value::Int(-9), Value::Int(2)]),
                ("int_ops", vec![Value::Int(7), Value::Int(0)]),
                ("int_ops", vec![Value::Int(7), Value::Int(-1)]),
                ("int_ops", vec![Value::Int(7), Value::Int(3)]),
            ],
            true,
        );

        let mf64 = float_ops_module("f64_ops", Ty::Float64);
        assert_parity(
            &mf64,
            &[
                ("f64_ops", vec![Value::Float64(2.5), Value::Float64(1.5)]),
                ("f64_ops", vec![Value::Float64(-3.25), Value::Float64(0.5)]),
                ("f64_ops", vec![Value::Float64(1.0), Value::Float64(0.0)]),
                ("f64_ops", vec![Value::Float64(0.5), Value::Float64(1.0)]),
            ],
            true,
        );
        let mf32 = float_ops_module("f32_ops", Ty::Float32);
        assert_parity(
            &mf32,
            &[
                ("f32_ops", vec![Value::Float32(2.5), Value::Float32(1.5)]),
                ("f32_ops", vec![Value::Float32(-3.25), Value::Float32(0.5)]),
                ("f32_ops", vec![Value::Float32(1.0), Value::Float32(0.0)]),
            ],
            true,
        );

        let mb = bigint_ops_module();
        assert_parity(
            &mb,
            &[
                (
                    "big_ops",
                    vec![
                        Value::BigInt(big("123456789012345678901234567890")),
                        Value::BigInt(big("7")),
                    ],
                ),
                (
                    "big_ops",
                    vec![
                        Value::BigInt(big("-12345678901234567890")),
                        Value::BigInt(big("3")),
                    ],
                ),
                (
                    "big_ops",
                    vec![Value::BigInt(big("10")), Value::BigInt(big("0"))],
                ),
                (
                    "big_ops",
                    vec![Value::BigInt(big("10")), Value::BigInt(big("-1"))],
                ),
            ],
            true,
        );
    }

    fn cast_module(from: Ty, to: Ty) -> Module {
        let mut m = Module::new("fast_cast");
        let mut f = Function::new("cast", &[("x", from.clone())], to.clone());
        let x = f.params[0];
        let y = f.emit(
            0,
            Inst::Cast {
                value: x,
                to: to.clone(),
            },
            to.clone(),
        );
        f.set_term(0, Term::Return(Some(y)));
        m.add_function(f);
        m.entry = Some("cast".into());
        finish(&mut m);
        m
    }

    #[test]
    fn fast_typed_casts_match_reference_for_every_scalar_pair() {
        let cases: Vec<(Ty, Vec<Value>)> = vec![
            (Ty::Bool, vec![Value::Bool(true), Value::Bool(false)]),
            (
                Ty::Int,
                vec![Value::Int(-12345), Value::Int(0), Value::Int(1)],
            ),
            (
                Ty::BigInt,
                vec![
                    Value::BigInt(big("123456789012345678901234567890")),
                    Value::BigInt(big("-99999999999999999999999")),
                ],
            ),
            (
                Ty::Float64,
                vec![Value::Float64(-3.75), Value::Float64(0.0)],
            ),
            (
                Ty::Float32,
                vec![Value::Float32(2.25), Value::Float32(-0.5)],
            ),
        ];
        let tys = [Ty::Bool, Ty::Int, Ty::BigInt, Ty::Float32, Ty::Float64];
        for from in &tys {
            for to in &tys {
                let m = cast_module(from.clone(), to.clone());
                let samples = &cases.iter().find(|(t, _)| t == from).unwrap().1;
                let calls: Vec<(&str, Vec<Value>)> =
                    samples.iter().map(|v| ("cast", vec![v.clone()])).collect();
                assert_parity(&m, &calls, true);
            }
        }
    }

    fn branch_module(name: &str, ty: Ty) -> Module {
        let mut m = Module::new(name);
        let mut f = Function::new(name, &[("x", ty.clone())], ty.clone());
        let x = f.params[0];
        let cmp = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::Lt,
                lhs: x,
                rhs: x,
            },
            Ty::Bool,
        );
        let then_b = f.add_block("then");
        let else_b = f.add_block("else");
        f.set_term(
            0,
            Term::CondBr {
                cond: cmp,
                then_block: then_b,
                else_block: else_b,
            },
        );
        let one = match ty {
            Ty::Int => f.emit(then_b, Inst::Const(Const::Int(1)), ty.clone()),
            Ty::BigInt => f.emit(then_b, Inst::Const(Const::BigInt("1".into())), ty.clone()),
            Ty::Float64 => f.emit(then_b, Inst::Const(Const::Float64(1.0)), ty.clone()),
            Ty::Float32 => f.emit(then_b, Inst::Const(Const::Float32(1.0)), ty.clone()),
            _ => unreachable!(),
        };
        f.set_term(then_b, Term::Return(Some(one)));
        let zero = match ty {
            Ty::Int => f.emit(else_b, Inst::Const(Const::Int(0)), ty.clone()),
            Ty::BigInt => f.emit(else_b, Inst::Const(Const::BigInt("0".into())), ty.clone()),
            Ty::Float64 => f.emit(else_b, Inst::Const(Const::Float64(0.0)), ty.clone()),
            Ty::Float32 => f.emit(else_b, Inst::Const(Const::Float32(0.0)), ty.clone()),
            _ => unreachable!(),
        };
        f.set_term(else_b, Term::Return(Some(zero)));
        m.add_function(f);
        m.entry = Some(name.into());
        finish(&mut m);
        m
    }

    #[test]
    fn fast_typed_branch_and_constant_compare_forms_match_reference() {
        let cases: Vec<(Ty, Vec<Value>)> = vec![
            (Ty::Int, vec![Value::Int(3), Value::Int(-2)]),
            (Ty::BigInt, vec![Value::BigInt(big("12345678901234567890"))]),
            (Ty::Float64, vec![Value::Float64(1.5)]),
            (Ty::Float32, vec![Value::Float32(-1.5)]),
        ];
        for (ty, vals) in cases {
            let m = branch_module("br", ty);
            let calls: Vec<(&str, Vec<Value>)> =
                vals.iter().map(|v| ("br", vec![v.clone()])).collect();
            assert_parity(&m, &calls, true);
        }

        // Comparison against a constant on the left-hand side exercises the
        // flipped comparison lowering (both as a value and fused into a branch).
        let mut m = Module::new("const_lhs");
        for (name, branch) in [("cmp_value", false), ("cmp_branch", true)] {
            let mut f = Function::new(name, &[("x", Ty::Int)], Ty::Bool);
            let x = f.params[0];
            let five = f.emit(0, Inst::Const(Const::Int(5)), Ty::Int);
            let c = f.emit(
                0,
                Inst::Cmp {
                    op: CmpOp::Lt,
                    lhs: five,
                    rhs: x,
                },
                Ty::Bool,
            );
            if !branch {
                f.set_term(0, Term::Return(Some(c)));
            } else {
                let t = f.add_block("t");
                let e = f.add_block("e");
                f.set_term(
                    0,
                    Term::CondBr {
                        cond: c,
                        then_block: t,
                        else_block: e,
                    },
                );
                let bt = f.emit(t, Inst::Const(Const::Bool(true)), Ty::Bool);
                f.set_term(t, Term::Return(Some(bt)));
                let be = f.emit(e, Inst::Const(Const::Bool(false)), Ty::Bool);
                f.set_term(e, Term::Return(Some(be)));
            }
            m.add_function(f);
        }
        m.entry = Some("cmp_value".into());
        finish(&mut m);
        let mut calls = Vec::new();
        for name in ["cmp_value", "cmp_branch"] {
            for x in [-2, 5, 9] {
                calls.push((name, vec![Value::Int(x)]));
            }
        }
        assert_parity(&m, &calls, true);
    }

    fn loop_module(name: &str, ty: Ty) -> Module {
        let mut m = Module::new(name);
        let mut f = Function::new(name, &[], ty.clone());
        let (zero, one, limit) = match ty {
            Ty::Int => (
                f.emit(0, Inst::Const(Const::Int(0)), ty.clone()),
                f.emit(0, Inst::Const(Const::Int(1)), ty.clone()),
                f.emit(0, Inst::Const(Const::Int(20)), ty.clone()),
            ),
            Ty::BigInt => (
                f.emit(0, Inst::Const(Const::BigInt("0".into())), ty.clone()),
                f.emit(0, Inst::Const(Const::BigInt("1".into())), ty.clone()),
                f.emit(0, Inst::Const(Const::BigInt("12".into())), ty.clone()),
            ),
            Ty::Float64 => (
                f.emit(0, Inst::Const(Const::Float64(0.0)), ty.clone()),
                f.emit(0, Inst::Const(Const::Float64(1.0)), ty.clone()),
                f.emit(0, Inst::Const(Const::Float64(25.0)), ty.clone()),
            ),
            Ty::Float32 => (
                f.emit(0, Inst::Const(Const::Float32(0.0)), ty.clone()),
                f.emit(0, Inst::Const(Const::Float32(1.0)), ty.clone()),
                f.emit(0, Inst::Const(Const::Float32(25.0)), ty.clone()),
            ),
            _ => unreachable!(),
        };
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::Lt,
                lhs: zero,
                rhs: limit,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let phi = f.emit(loop_b, Inst::Phi(vec![]), ty.clone());
        let next = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: phi,
                rhs: one,
            },
            ty.clone(),
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::Lt,
                lhs: next,
                rhs: limit,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), ty.clone());
        f.values[res as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some(name.into());
        finish(&mut m);
        m
    }

    #[test]
    fn fast_typed_loop_edges_and_scratch_cleanup_match_reference() {
        for (ty, name) in [
            (Ty::Int, "loop_i64"),
            (Ty::BigInt, "loop_big"),
            (Ty::Float64, "loop_f64"),
            (Ty::Float32, "loop_f32"),
        ] {
            let m = loop_module(name, ty);
            // Repeat calls so cached thread-local BigInt slots would expose
            // stale values if they were not cleared between runs.
            assert_parity(&m, &[(name, vec![]), (name, vec![]), (name, vec![])], true);
        }
    }

    #[test]
    fn fast_typed_argument_mismatch_falls_back_to_dynamic_reference() {
        let m = int_ops_module();
        assert_parity(
            &m,
            &[
                ("int_ops", vec![Value::Float64(1.5), Value::Int(3)]),
                ("int_ops", vec![Value::Int(7), Value::Int(3)]),
                ("int_ops", vec![Value::Int(7)]),
            ],
            true,
        );
    }

    fn factorial_module(n: i64) -> Module {
        let mut m = Module::new("fast_fact");
        let mut f = Function::new("main", &[], Ty::BigInt);
        let n_v = f.emit(0, Inst::Const(Const::Int(n)), Ty::Int);
        let one_i = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let one_b = f.emit(0, Inst::Const(Const::BigInt("1".into())), Ty::BigInt);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: one_i,
                rhs: n_v,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let acc_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::BigInt);
        let i_big = f.emit(
            loop_b,
            Inst::Cast {
                value: i_phi,
                to: Ty::BigInt,
            },
            Ty::BigInt,
        );
        let next_acc = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Mul,
                lhs: acc_phi,
                rhs: i_big,
            },
            Ty::BigInt,
        );
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one_i,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: n_v,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one_i), (loop_b, next_i)]);
        f.values[acc_phi as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::BigInt);
        f.values[res as usize].inst = Inst::Phi(vec![(0, one_b), (loop_b, next_acc)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        finish(&mut m);
        m
    }

    fn sum_module(n: i64) -> Module {
        let mut m = Module::new("fast_sum");
        let mut f = Function::new("main", &[], Ty::Int);
        let n_v = f.emit(0, Inst::Const(Const::Int(n)), Ty::Int);
        let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
        let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: one,
                rhs: n_v,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let s_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one,
            },
            Ty::Int,
        );
        let next_s = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: s_phi,
                rhs: i_phi,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: n_v,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one), (loop_b, next_i)]);
        f.values[s_phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
        f.values[res as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        finish(&mut m);
        m
    }

    #[test]
    fn fast_typed_presence_and_bigint_fusions() {
        let m = factorial_module(50);
        let plan = Arc::new(CompiledModule::compile(&m));
        let prog = plan.functions[0]
            .fast_typed
            .as_ref()
            .expect("verified scalar factorial must use the register plan");
        // Coalesced loop registers collapse the back-edge copies and fuse the
        // in-place BigInt multiply, induction increment and loop test into one
        // loop-step superinstruction.
        assert!(prog
            .code
            .iter()
            .any(|op| matches!(op, TOp::BigMulIntAddImmBranchIntImm { take_big: true, .. })));
        assert!(prog
            .code
            .iter()
            .all(|op| !matches!(op, TOp::AddImmBranchIntImm { .. } | TOp::BigMulInt { .. })));
        assert!(prog.edges.iter().all(|e| e.copies.len() <= 2));
        let mut interp = Interpreter::with_compiled(&m, Arc::clone(&plan));
        let out = interp.run_entry(&[]).unwrap();
        let Value::BigInt(v) = out else {
            panic!("expected bigint");
        };
        assert_eq!(
            v,
            big("30414093201713378043612608166064768844377641568960512000000000000")
        );

        let sum = sum_module(200_000);
        let plan = CompiledModule::compile(&sum);
        let prog = plan.functions[0]
            .fast_typed
            .as_ref()
            .expect("verified sum loop must use the register plan");
        // The whole loop body is a single fused accumulator/increment/branch op
        // reached directly from the entry constants.
        assert!(prog
            .code
            .iter()
            .any(|op| matches!(op, TOp::IntAddAddImmBranchIntImm { .. })));
        assert!(prog
            .code
            .iter()
            .all(|op| !matches!(op, TOp::IntAdd { .. } | TOp::AddImmBranchIntImm { .. })));
        let loop_ops = prog
            .code
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    TOp::IntAddAddImmBranchIntImm { then_pc, else_pc, .. }
                        if *then_pc < *else_pc
                )
            })
            .count();
        assert_eq!(loop_ops, 1);
        let mut interp = Interpreter::new(&sum);
        let out = interp.run_entry(&[]).unwrap();
        assert!(matches!(out, Value::Int(v) if v == 20_000_100_000));
        assert_eq!(interp.steps, 200_002);
    }

    #[test]
    fn fast_typed_coalesced_loops_and_midloop_errors_match_checked_executor() {
        for n in [0i64, 1, 7, 25] {
            let m = factorial_module(n);
            assert_parity(&m, &[("main", vec![]), ("main", vec![])], true);
        }
        for n in [0i64, 1, 2, 1000] {
            let m = sum_module(n);
            assert_parity(&m, &[("main", vec![]), ("main", vec![])], true);
        }

        // Error raised inside a loop body: the flat executor must count the
        // in-flight block exactly like the reference block-at-a-time executor.
        let mut m = Module::new("fast_loop_err");
        let mut f = Function::new("main", &[("a", Ty::Int)], Ty::Int);
        let a = f.params[0];
        let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
        let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let limit = f.emit(0, Inst::Const(Const::Int(20)), Ty::Int);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: zero,
                rhs: a,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let s_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one,
            },
            Ty::Int,
        );
        let denom = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Sub,
                lhs: next_i,
                rhs: a,
            },
            Ty::Int,
        );
        let quot = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Div,
                lhs: limit,
                rhs: denom,
            },
            Ty::Int,
        );
        let next_s = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: s_phi,
                rhs: quot,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: limit,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_i)]);
        f.values[s_phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
        f.values[res as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        finish(&mut m);
        assert_parity(
            &m,
            &[
                ("main", vec![Value::Int(10)]),
                ("main", vec![Value::Int(5)]),
                ("main", vec![Value::Float64(1.0)]),
            ],
            true,
        );
    }

    #[test]
    fn fast_typed_direct_entry_error_ordering_and_owned_entry() {
        let sum = sum_module(1000);
        let compiled = Arc::new(CompiledModule::compile(&sum));
        let idx = sum.func_index("main").unwrap();

        let mut steps = 0u64;
        let out = try_run_fast_typed(&sum, &compiled, idx, &[], &mut steps)
            .expect("verified scalar loop must use the fast entry")
            .unwrap();
        assert!(matches!(out, Value::Int(500_500)), "got {out:?}");
        assert_eq!(steps, 1002);

        let mut interp = Interpreter::with_compiled(&sum, Arc::clone(&compiled));
        let want = interp.call_index(idx, &[]).unwrap();
        assert!(value_same(&out, &want));
        assert_eq!(steps, interp.steps);

        let mut owned = Interpreter::with_compiled(&sum, Arc::clone(&compiled));
        let got_owned = owned.run_entry_owned(vec![]).unwrap();
        assert!(value_same(&out, &got_owned));
        assert_eq!(owned.steps, steps);

        // Argument-count and malformed-entry-phi errors are reported up front
        // with the same error text and step accounting as the general path.
        let mut bad_steps = 0u64;
        let bad_args = try_run_fast_typed(&sum, &compiled, idx, &[Value::Int(1)], &mut bad_steps)
            .expect("argument count is checked on the fast entry")
            .unwrap_err();
        assert_eq!(bad_steps, 0);
        let mut general = Interpreter::with_compiled(&sum, Arc::clone(&compiled));
        let bad_args_ref = general.call_index(idx, &[Value::Int(1)]).unwrap_err();
        assert_eq!(format!("{bad_args:?}"), format!("{bad_args_ref:?}"));
        assert!(format!("{bad_args:?}").contains("expects 0 argument(s), got 1"));
        assert_eq!(general.steps, 0);

        let mut bad_plan = (*compiled).clone();
        bad_plan.functions[idx].blocks[0].entry_has_phis = true;
        let bad_plan = Arc::new(bad_plan);
        let mut phi_steps = 0u64;
        let phi_err = try_run_fast_typed(&sum, &bad_plan, idx, &[], &mut phi_steps)
            .expect("entry-phi malformed plans are rejected up front")
            .unwrap_err();
        assert_eq!(phi_steps, 0);
        let mut phi_interp = Interpreter::with_compiled(&sum, Arc::clone(&bad_plan));
        let phi_ref = phi_interp.call_index(idx, &[]).unwrap_err();
        assert_eq!(format!("{phi_err:?}"), format!("{phi_ref:?}"));
        assert!(format!("{phi_err:?}").contains("missing phi incoming value"));
        assert_eq!(phi_interp.steps, 0);
    }

    #[test]
    fn fast_typed_declines_non_scalar_and_kind_mismatch_plans() {
        let m = int_ops_module();
        let compiled = Arc::new(CompiledModule::compile(&m));
        let idx = m.func_index("int_ops").unwrap();
        // Matching scalar kinds take the fast entry and accumulate steps.
        let mut ok_steps = 0u64;
        let ok = try_run_fast_typed(
            &m,
            &compiled,
            idx,
            &[Value::Int(3), Value::Int(4)],
            &mut ok_steps,
        )
        .expect("matching scalar kinds must take the fast entry")
        .unwrap();
        assert!(ok_steps > 0);
        assert!(matches!(ok, Value::Int(_)));

        // A kind mismatch declines before any state changes so the general
        // interpreter executes its dynamic reference path.
        let mut steps = 0u64;
        let mismatch = try_run_fast_typed(
            &m,
            &compiled,
            idx,
            &[Value::Float64(1.5), Value::Int(4)],
            &mut steps,
        );
        assert!(mismatch.is_none());
        assert_eq!(steps, 0);

        // A plan without a fast_typed body declines as well.
        let mut slow_plan = (*compiled).clone();
        slow_plan.functions[idx].fast_typed = None;
        let mut steps = 0u64;
        let no_fast = try_run_fast_typed(
            &m,
            &Arc::new(slow_plan),
            idx,
            &[Value::Int(3), Value::Int(4)],
            &mut steps,
        );
        assert!(no_fast.is_none());
        assert_eq!(steps, 0);

        // Side-effecting scalar functions are not typed plans and fall back
        // with captured print output.
        let mut pm = Module::new("print_fallback");
        let mut f = Function::new("main", &[], Ty::None);
        let s = f.emit(0, Inst::Const(Const::Str("hi".into())), Ty::Str);
        let _ = f.emit(
            0,
            Inst::Builtin {
                op: Builtin::Print,
                args: vec![s],
            },
            Ty::None,
        );
        f.set_term(0, Term::Return(None));
        pm.add_function(f);
        pm.entry = Some("main".into());
        finish(&mut pm);
        let pcomp = Arc::new(CompiledModule::compile(&pm));
        let pidx = pm.func_index("main").unwrap();
        let mut psteps = 0u64;
        assert!(try_run_fast_typed(&pm, &pcomp, pidx, &[], &mut psteps).is_none());
        assert_eq!(psteps, 0);
        let mut pi = Interpreter::with_compiled(&pm, Arc::clone(&pcomp));
        pi.run_entry(&[]).unwrap();
        assert_eq!(pi.output, "hi");
        assert!(pi.steps > 0);
    }
}

#[cfg(test)]
mod tensor_entry_tests {
    use super::*;
    use nyx_tensor::{DType, Tensor};
    use std::sync::Arc;

    fn tty(shape: &[usize]) -> Ty {
        Ty::Tensor(TensorTy::owned(DType::F32, shape.to_vec(), UDevice::Cpu))
    }

    fn value_bits(v: &Value) -> Vec<u32> {
        match v {
            Value::Tensor(t) => t.to_vec_f32().iter().map(|x| x.to_bits()).collect(),
            Value::Tuple(items) => items
                .iter()
                .flat_map(|item| match item {
                    Value::Tensor(t) => t
                        .to_vec_f32()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    other => panic!("tuple output is {other:?}"),
                })
                .collect(),
            Value::None => Vec::new(),
            other => panic!("unexpected output {other:?}"),
        }
    }

    fn run_both(m: &Module, tensors: &[Tensor]) -> (Value, Value, u64, u64, u64, u64) {
        let plan = Arc::new(CompiledModule::compile(m));
        let mut fast = Interpreter::with_compiled(m, Arc::clone(&plan));
        let got = fast.run_entry_tensors(tensors).unwrap();
        let mut general = Interpreter::with_compiled(m, plan);
        let args: Vec<Value> = tensors.iter().cloned().map(Value::Tensor).collect();
        let want = general.run_entry_owned(args).unwrap();
        (
            got,
            want,
            fast.steps,
            general.steps,
            fast.tensors_allocated,
            general.tensors_allocated,
        )
    }

    #[test]
    fn tensor_plan_borrows_inputs_and_matches_generic_execution() {
        let mut m = Module::new("tensor_plan_add_relu");
        let mut f = Function::new(
            "main",
            &[("a", tty(&[2, 2])), ("b", tty(&[2, 2]))],
            tty(&[2, 2]),
        );
        let a = f.params[0];
        let b = f.params[1];
        let sum = f.emit(
            0,
            Inst::TensorBin {
                op: TensorBinOp::Add,
                lhs: a,
                rhs: b,
            },
            tty(&[2, 2]),
        );
        let out = f.emit(
            0,
            Inst::TensorUnary {
                op: TensorUnaryOp::Relu,
                value: sum,
            },
            tty(&[2, 2]),
        );
        f.set_term(0, Term::Return(Some(out)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        let tp = plan.functions[0]
            .tensor_entry
            .as_ref()
            .expect("single-block tensor graph must use the tensor plan");
        assert_eq!(tp.ops.len(), 2);
        assert!(matches!(tp.output, TensorOutputPlan::Single(v) if v == out));

        let a = Tensor::from_slice_f32(&[2, 2], &[1.0, -2.0, 3.0, -4.0]).unwrap();
        let b = Tensor::from_slice_f32(&[2, 2], &[0.5, 1.0, -1.5, 2.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[a.clone(), b.clone()]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!(fs, gs);
        assert_eq!(fa, ga);
        assert_eq!(fs, 1);
        assert_eq!(fa, 2);

        // Repeated calls reuse the thread-local slot vector and accumulate
        // counters exactly like the general interpreter.
        let plan = Arc::new(CompiledModule::compile(&m));
        let mut fast = Interpreter::with_compiled(&m, Arc::clone(&plan));
        let mut general = Interpreter::with_compiled(&m, plan);
        for _ in 0..3 {
            let one = fast.run_entry_tensors(&[a.clone(), b.clone()]).unwrap();
            let two = general
                .run_entry_owned(vec![Value::Tensor(a.clone()), Value::Tensor(b.clone())])
                .unwrap();
            assert_eq!(value_bits(&one), value_bits(&two));
            assert_eq!(fast.steps, general.steps);
            assert_eq!(fast.tensors_allocated, general.tensors_allocated);
        }
        assert_eq!(fast.steps, 3);
        assert_eq!(fast.tensors_allocated, 6);
        let err = fast.run_entry_tensors(&[a.clone()]).unwrap_err();
        assert!(
            err.message.contains("expects 2 argument(s), got 1"),
            "{}",
            err.message
        );
        assert_eq!(fast.steps, 3, "argument mismatch must not count a block");
    }

    #[test]
    fn tensor_plan_tuple_outputs_handle_duplicates_and_constants() {
        let mut m = Module::new("tensor_plan_tuple");
        let mut f = Function::new(
            "main",
            &[("a", tty(&[2])), ("b", tty(&[2]))],
            Ty::Tuple(vec![tty(&[2]), tty(&[2]), tty(&[2])]),
        );
        let a = f.params[0];
        let b = f.params[1];
        let c = f.emit(
            0,
            Inst::TensorConst(Tensor::from_slice_f32(&[2], &[10.0, -20.0]).unwrap()),
            tty(&[2]),
        );
        let sum = f.emit(
            0,
            Inst::TensorBin {
                op: TensorBinOp::Add,
                lhs: a,
                rhs: c,
            },
            tty(&[2]),
        );
        let _ = b;
        let tuple = f.emit(
            0,
            Inst::MakeTuple(vec![a, sum, a]),
            Ty::Tuple(vec![tty(&[2]), tty(&[2]), tty(&[2])]),
        );
        f.set_term(0, Term::Return(Some(tuple)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        let tp = plan.functions[0].tensor_entry.as_ref().unwrap();
        assert!(matches!(&tp.output, TensorOutputPlan::Tuple(elems) if elems.len() == 3));

        let a = Tensor::from_slice_f32(&[2], &[1.5, 2.5]).unwrap();
        let b = Tensor::from_slice_f32(&[2], &[-1.0, 4.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[a, b]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!(fs, gs);
        assert_eq!(fa, ga);
        assert_eq!(fa, 2, "TensorConst plus Add each allocate one tensor");
        let Value::Tuple(items) = got else {
            panic!("expected tuple output");
        };
        assert_eq!(items.len(), 3);
        assert_eq!(value_bits(&items[0]), value_bits(&items[2]));
    }

    #[test]
    fn tensor_plan_passes_through_borrowed_input_and_rejects_other_functions() {
        let mut m = Module::new("tensor_plan_passthrough");
        let mut f = Function::new("main", &[("x", tty(&[3]))], tty(&[3]));
        let x = f.params[0];
        f.set_term(0, Term::Return(Some(x)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        assert!(plan.functions[0].tensor_entry.is_some());
        let x = Tensor::from_slice_f32(&[3], &[4.0, 5.0, 6.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[x]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!((fs, gs, fa, ga), (1, 1, 0, 0));

        // A tensor function containing a non-tensor-kernel instruction (Copy)
        // falls back cleanly; its statistics still match the generic path.
        let mut m = Module::new("tensor_plan_fallback_copy");
        let mut f = Function::new("main", &[("x", tty(&[2]))], tty(&[2]));
        let x = f.params[0];
        let c = f.emit(0, Inst::Copy(x), tty(&[2]));
        f.set_term(0, Term::Return(Some(c)));
        m.add_function(f);
        m.entry = Some("main".into());
        m.refresh_metadata();
        let plan = CompiledModule::compile(&m);
        assert!(plan.functions[0].tensor_entry.is_none());
        let x = Tensor::from_slice_f32(&[2], &[7.0, 8.0]).unwrap();
        let (got, want, fs, gs, fa, ga) = run_both(&m, &[x]);
        assert_eq!(value_bits(&got), value_bits(&want));
        assert_eq!((fs, gs, fa, ga), (1, 1, 0, 0));
    }
}
