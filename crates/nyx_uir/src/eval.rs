//! Reference semantics for UIR instructions.
//!
//! Scalar `Int` arithmetic is 64-bit two's-complement wrapping; division and
//! modulo by zero, negative exponents, out-of-range shifts and invalid casts
//! trap at runtime.  Tensor kernels delegate to `nyx_tensor` so the unified
//! IR has exactly the same numerical behaviour as hand-written tensor code.

use std::cell::RefCell;

use nyx_tensor::vecmath::{self, MathBinary, MathScalar, MathUnary};
use nyx_tensor::{
    clamp, concat, embedding, gelu, layer_norm, log_softmax, matmul, rms_norm, scalar_op, sigmoid,
    silu, softmax, tanh, DType, Tensor,
};

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::ir::*;
use crate::{terr, Result, UirError};

/// Parse a decimal (optionally signed) BigInt literal.
pub fn parse_bigint(s: &str) -> Result<BigInt> {
    s.trim()
        .parse::<BigInt>()
        .map_err(|_| UirError::runtime(format!("invalid bigint literal '{}'", s)))
}

pub fn bigint_to_i64_wrapping(b: &BigInt) -> i64 {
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

pub fn eval_bin(op: BinOp, ty: &Ty, a: &Const, b: &Const) -> Result<Const> {
    match (ty, a, b) {
        (Ty::Int, Const::Int(x), Const::Int(y)) => {
            let (x, y) = (*x, *y);
            let r = match op {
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
            };
            Ok(Const::Int(r))
        }
        (Ty::Float64, Const::Float64(x), Const::Float64(y)) => {
            Ok(Const::Float64(eval_float_bin(op, *x, *y)?))
        }
        (Ty::Float32, Const::Float32(x), Const::Float32(y)) => Ok(Const::Float32(eval_float_bin(
            op, *x as f64, *y as f64,
        )?
            as f32)),
        (Ty::BigInt, Const::BigInt(x), Const::BigInt(y)) => {
            let a = parse_bigint(x)?;
            let b = parse_bigint(y)?;
            let r = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => {
                    if b.is_zero() {
                        return Err(UirError::runtime("bigint division by zero"));
                    }
                    a / b
                }
                BinOp::FloorDiv => {
                    if b.is_zero() {
                        return Err(UirError::runtime("bigint floor division by zero"));
                    }
                    let q = &a / &b;
                    let r = &a % &b;
                    if !r.is_zero() && (r.is_negative() != b.is_negative()) {
                        q - 1
                    } else {
                        q
                    }
                }
                BinOp::Mod => {
                    if b.is_zero() {
                        return Err(UirError::runtime("bigint modulo by zero"));
                    }
                    let r = &a % &b;
                    if !r.is_zero() && (r.is_negative() != b.is_negative()) {
                        r + &b
                    } else {
                        r
                    }
                }
                BinOp::Pow => {
                    if b.is_negative() {
                        return Err(UirError::runtime("negative exponent for bigint power"));
                    }
                    let e = b
                        .to_u32()
                        .ok_or_else(|| UirError::runtime("bigint exponent too large"))?;
                    a.pow(e)
                }
                BinOp::Shl => {
                    let e = b
                        .to_usize()
                        .ok_or_else(|| UirError::runtime("bigint shift count out of range"))?;
                    a << e
                }
                BinOp::Shr => {
                    let e = b
                        .to_usize()
                        .ok_or_else(|| UirError::runtime("bigint shift count out of range"))?;
                    a >> e
                }
                BinOp::BitAnd => a & b,
                BinOp::BitOr => a | b,
                BinOp::BitXor => a ^ b,
            };
            Ok(Const::BigInt(r.to_string()))
        }
        (Ty::Str, Const::Str(x), Const::Str(y)) if op == BinOp::Add => {
            let mut s = x.clone();
            s.push_str(y);
            Ok(Const::Str(s))
        }
        _ => Err(UirError::unsupported(format!(
            "constant evaluation of {:?} on {} is not implemented",
            op, ty
        ))),
    }
}

pub fn eval_float_bin(op: BinOp, x: f64, y: f64) -> Result<f64> {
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

pub fn floor_div_i64(x: i64, y: i64) -> i64 {
    if x == i64::MIN && y == -1 {
        return i64::MIN;
    }
    let q = x / y;
    let r = x % y;
    if r != 0 && ((r < 0) != (y < 0)) {
        q - 1
    } else {
        q
    }
}

pub fn floor_mod_i64(x: i64, y: i64) -> i64 {
    if x == i64::MIN && y == -1 {
        return 0;
    }
    let r = x % y;
    if r != 0 && ((r < 0) != (y < 0)) {
        r + y
    } else {
        r
    }
}

pub fn eval_un(op: UnOp, ty: &Ty, a: &Const) -> Result<Const> {
    match (op, ty, a) {
        (UnOp::Neg, Ty::Int, Const::Int(x)) => Ok(Const::Int(x.wrapping_neg())),
        (UnOp::Pos, Ty::Int, Const::Int(x)) => Ok(Const::Int(*x)),
        (UnOp::Neg, Ty::Float64, Const::Float64(x)) => Ok(Const::Float64(-*x)),
        (UnOp::Pos, Ty::Float64, Const::Float64(x)) => Ok(Const::Float64(*x)),
        (UnOp::Neg, Ty::Float32, Const::Float32(x)) => Ok(Const::Float32(-*x)),
        (UnOp::Pos, Ty::Float32, Const::Float32(x)) => Ok(Const::Float32(*x)),
        (UnOp::Not, Ty::Bool, Const::Bool(b)) => Ok(Const::Bool(!*b)),
        (UnOp::Invert, Ty::Int, Const::Int(x)) => Ok(Const::Int(!*x)),
        (UnOp::Neg, Ty::BigInt, Const::BigInt(s)) => {
            let b: BigInt = parse_bigint(s)?;
            Ok(Const::BigInt((-b).to_string()))
        }
        (UnOp::Pos, Ty::BigInt, Const::BigInt(s)) => Ok(Const::BigInt(s.clone())),
        (UnOp::Invert, Ty::BigInt, Const::BigInt(s)) => {
            let b: BigInt = parse_bigint(s)?;
            Ok(Const::BigInt((-b - BigInt::from(1)).to_string()))
        }
        _ => Err(UirError::unsupported(format!(
            "constant evaluation of unary {:?} on {} is not implemented",
            op, ty
        ))),
    }
}

pub fn eval_cmp(op: CmpOp, ty: &Ty, a: &Const, b: &Const) -> Result<Const> {
    let ord = match (ty, a, b) {
        (Ty::Int, Const::Int(x), Const::Int(y)) => x.partial_cmp(y),
        (Ty::Float64, Const::Float64(x), Const::Float64(y)) => x.partial_cmp(y),
        (Ty::Float32, Const::Float32(x), Const::Float32(y)) => x.partial_cmp(y),
        (Ty::Str, Const::Str(x), Const::Str(y)) => x.partial_cmp(y),
        (Ty::Bytes, Const::Bytes(x), Const::Bytes(y)) => x.partial_cmp(y),
        (Ty::Bool, Const::Bool(x), Const::Bool(y)) => x.partial_cmp(y),
        (Ty::None, Const::None, Const::None) => Some(std::cmp::Ordering::Equal),
        (Ty::BigInt, Const::BigInt(x), Const::BigInt(y)) => {
            parse_bigint(x)?.partial_cmp(&parse_bigint(y)?)
        }
        _ => {
            return Err(UirError::unsupported(format!(
                "constant comparison on {} is not implemented",
                ty
            )))
        }
    };
    let res = match op {
        CmpOp::Eq => matches!(ord, Some(std::cmp::Ordering::Equal)),
        CmpOp::NotEq => !matches!(ord, Some(std::cmp::Ordering::Equal)),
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
    };
    Ok(Const::Bool(res))
}

pub fn eval_cast(from: &Ty, to: &Ty, c: &Const) -> Result<Const> {
    if from == to {
        return Ok(c.clone());
    }
    if matches!(from, Ty::BigInt) || matches!(to, Ty::BigInt) {
        let as_big = |c: &Const| -> Result<BigInt> {
            Ok(match c {
                Const::BigInt(s) => parse_bigint(s)?,
                Const::Bool(b) => BigInt::from(*b as i64),
                Const::Int(i) => BigInt::from(*i),
                Const::Float32(x) => BigInt::from(*x as i64),
                Const::Float64(x) => BigInt::from(*x as i64),
                _ => return Err(UirError::runtime("invalid bigint cast operand")),
            })
        };
        return match to {
            Ty::BigInt => Ok(Const::BigInt(as_big(c)?.to_string())),
            Ty::Int => Ok(Const::Int(bigint_to_i64_wrapping(&as_big(c)?))),
            Ty::Float64 => Ok(Const::Float64(as_big(c)?.to_f64().unwrap_or(f64::NAN))),
            Ty::Float32 => Ok(Const::Float32(
                as_big(c)?.to_f64().unwrap_or(f64::NAN) as f32
            )),
            Ty::Bool => Ok(Const::Bool(!as_big(c)?.is_zero())),
            _ => Err(UirError::unsupported(format!(
                "cast {} -> {} is not implemented",
                from, to
            ))),
        };
    }
    let as_f = |c: &Const| -> Result<f64> {
        match c {
            Const::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            Const::Int(i) => Ok(*i as f64),
            Const::Float32(x) => Ok(*x as f64),
            Const::Float64(x) => Ok(*x),
            _ => Err(UirError::runtime("invalid numeric cast operand")),
        }
    };
    let as_i = |c: &Const| -> Result<i64> {
        match c {
            Const::Bool(b) => Ok(*b as i64),
            Const::Int(i) => Ok(*i),
            Const::Float32(x) => Ok(*x as i64),
            Const::Float64(x) => Ok(*x as i64),
            _ => Err(UirError::runtime("invalid integer cast operand")),
        }
    };
    match to {
        Ty::Bool => Ok(Const::Bool(match c {
            Const::Bool(b) => *b,
            Const::Int(i) => *i != 0,
            Const::Float32(x) => *x != 0.0,
            Const::Float64(x) => *x != 0.0,
            _ => return Err(UirError::runtime("invalid bool cast operand")),
        })),
        Ty::Int => Ok(Const::Int(as_i(c)?)),
        Ty::Float64 => Ok(Const::Float64(as_f(c)?)),
        Ty::Float32 => Ok(Const::Float32(as_f(c)? as f32)),
        _ => Err(UirError::unsupported(format!(
            "cast {} -> {} is not implemented",
            from, to
        ))),
    }
}

// ---------------------------------------------------------------------------
// Tensor kernels
// ---------------------------------------------------------------------------

fn check_out(out: Tensor, out_shape: &[usize], out_dtype: DType) -> Result<Tensor> {
    if out.shape() != out_shape || out.dtype() != out_dtype {
        return Err(UirError::runtime(format!(
            "kernel produced shape {:?} dtype {}, expected {:?} {}",
            out.shape(),
            out.dtype(),
            out_shape,
            out_dtype
        )));
    }
    Ok(out)
}

pub fn eval_tensor_unary(op: TensorUnaryOp, a: &Tensor) -> Result<Tensor> {
    let t = match op {
        TensorUnaryOp::Neg => nyx_tensor::neg(a),
        TensorUnaryOp::Abs => nyx_tensor::abs(a),
        TensorUnaryOp::Sqrt => nyx_tensor::sqrt(a),
        TensorUnaryOp::Exp => nyx_tensor::exp(a),
        TensorUnaryOp::Log => nyx_tensor::log(a),
        TensorUnaryOp::Tanh => tanh(a),
        TensorUnaryOp::Sigmoid => sigmoid(a),
        TensorUnaryOp::Relu => nyx_tensor::relu(a),
        TensorUnaryOp::Gelu => gelu(a, false),
        TensorUnaryOp::Silu => silu(a),
    }
    .map_err(terr)?;
    Ok(t)
}

pub fn eval_tensor_bin(op: TensorBinOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    nyx_tensor::ops::binary_op(a, b, op.to_tensor()).map_err(terr)
}

pub fn eval_tensor_scalar(op: TensorScalarOp, a: &Tensor, s: f64) -> Result<Tensor> {
    scalar_op(a, s, op.to_tensor()).map_err(terr)
}

pub fn eval_clamp(a: &Tensor, min: f64, max: f64) -> Result<Tensor> {
    clamp(a, min, max).map_err(terr)
}

pub fn eval_matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    matmul(a, b).map_err(terr)
}

pub fn eval_softmax(a: &Tensor, axis: usize) -> Result<Tensor> {
    softmax(a, axis as isize).map_err(terr)
}

pub fn eval_log_softmax(a: &Tensor, axis: usize) -> Result<Tensor> {
    log_softmax(a, axis as isize).map_err(terr)
}

pub fn eval_layer_norm(
    a: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    layer_norm(a, normalized_shape, weight, bias, eps).map_err(terr)
}

pub fn eval_rms_norm(
    a: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    rms_norm(a, normalized_shape, weight, eps).map_err(terr)
}

pub fn eval_embedding(weight: &Tensor, indices: &Tensor) -> Result<Tensor> {
    embedding(weight, indices).map_err(terr)
}

pub fn eval_concat(inputs: &[Tensor], axis: usize) -> Result<Tensor> {
    concat(inputs, axis as isize).map_err(terr)
}

pub fn eval_reduce(
    op: ReduceOp,
    a: &Tensor,
    axis: Option<usize>,
    keepdim: bool,
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let t = match axis {
        Some(ax) => match op {
            ReduceOp::Sum => nyx_tensor::sum_axis(a, ax, keepdim),
            ReduceOp::Mean => nyx_tensor::mean_axis(a, ax, keepdim),
            ReduceOp::Max => nyx_tensor::max_axis(a, ax, keepdim),
            ReduceOp::Min => nyx_tensor::min_axis(a, ax, keepdim),
        }
        .map_err(terr)?,
        None => match op {
            ReduceOp::Sum => nyx_tensor::sum_all(a).map_err(terr)?,
            ReduceOp::Mean => nyx_tensor::mean_all(a).map_err(terr)?,
            ReduceOp::Max => Tensor::scalar(nyx_tensor::max_all(a).map_err(terr)?, out_dtype),
            ReduceOp::Min => Tensor::scalar(nyx_tensor::min_all(a).map_err(terr)?, out_dtype),
        },
    };
    if t.dtype() != out_dtype {
        // Integer all-reduce kernels can return I64/F64 as inferred; cast when
        // the reference kernel picked a different accumulator dtype.
        let casted = t.cast(out_dtype);
        return check_out(casted, out_shape, out_dtype);
    }
    check_out(t, out_shape, out_dtype)
}

/// One postfix instruction of a compiled elementwise expression.  Compiling
/// the expression tree once removes per-element recursion and dynamic box
/// chasing from the fused inner loop.
#[derive(Clone, Copy, Debug)]
enum FusedTapeOp {
    Input(u32),
    Const(f64),
    Bin(TensorBinOp),
    Unary(TensorUnaryOp),
    Scalar(TensorScalarOp, f64),
    Clamp(f64, f64),
}

const FUSED_STACK_MAX: usize = 64;

fn compile_fused_tape(
    expr: &ElemExpr,
    tape: &mut Vec<FusedTapeOp>,
    depth: &mut usize,
    max_depth: &mut usize,
) -> bool {
    match expr {
        ElemExpr::Input(i) => {
            tape.push(FusedTapeOp::Input(*i));
            *depth += 1;
        }
        ElemExpr::Const(v) => {
            tape.push(FusedTapeOp::Const(*v));
            *depth += 1;
        }
        ElemExpr::Unary(op, a) => {
            if !compile_fused_tape(a, tape, depth, max_depth) {
                return false;
            }
            tape.push(FusedTapeOp::Unary(*op));
        }
        ElemExpr::Scalar(op, s, a) => {
            if !compile_fused_tape(a, tape, depth, max_depth) {
                return false;
            }
            tape.push(FusedTapeOp::Scalar(*op, *s));
        }
        ElemExpr::Clamp(a, lo, hi) => {
            if !compile_fused_tape(a, tape, depth, max_depth) {
                return false;
            }
            tape.push(FusedTapeOp::Clamp(*lo, *hi));
        }
        ElemExpr::Bin(op, a, b) => {
            if !compile_fused_tape(a, tape, depth, max_depth) {
                return false;
            }
            if !compile_fused_tape(b, tape, depth, max_depth) {
                return false;
            }
            *depth -= 1;
            tape.push(FusedTapeOp::Bin(*op));
        }
    }
    *max_depth = (*max_depth).max(*depth);
    *depth <= FUSED_STACK_MAX
}

/// Execute the postfix tape for one output element.  `input(i)` resolves leaf
/// input `i` for the current element.  The tape is tiny (typically < 16 ops).
#[inline(always)]
fn eval_fused_tape<F: Fn(u32) -> f64>(
    tape: &[FusedTapeOp],
    input: F,
    stack: &mut [f64; FUSED_STACK_MAX],
) -> f64 {
    let mut sp = 0usize;
    for op in tape {
        match *op {
            FusedTapeOp::Input(i) => {
                stack[sp] = input(i);
                sp += 1;
            }
            FusedTapeOp::Const(v) => {
                stack[sp] = v;
                sp += 1;
            }
            FusedTapeOp::Bin(op) => {
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                sp -= 1;
                stack[sp - 1] = apply_elem_bin(op, a, b);
            }
            FusedTapeOp::Unary(op) => {
                let a = stack[sp - 1];
                stack[sp - 1] = apply_elem_unary(op, a);
            }
            FusedTapeOp::Scalar(op, s) => {
                let a = stack[sp - 1];
                stack[sp - 1] = apply_elem_scalar(&op, a, s);
            }
            FusedTapeOp::Clamp(lo, hi) => {
                let a = stack[sp - 1];
                stack[sp - 1] = a.max(lo).min(hi);
            }
        }
    }
    stack[0]
}

/// Tile width for the vectorised slot evaluator.  A tile's intermediates fit
/// in L1/L2 cache, so fusion still eliminates whole-tensor intermediates while
/// every tape instruction runs branch-free over a tight slice loop.  1024
/// elements keep two 8 KiB f64 slots hot in the 32 KiB L1 data cache on the
/// reference machine while amortising per-kernel call overhead over 16 AVX
/// vectors instead of 4 (256 was dispatch-overhead bound for small graphs).
const FUSED_TILE: usize = 1024;
const FUSED_SLOTS_MAX: usize = 64;

/// Vector-slot instruction: each op reads/writes tile-sized slices in a small
/// scratch buffer.  `Bin` writes back to slot `a` (which is always distinct
/// from `b` because the postfix stack allocates one slot per stack depth).
#[derive(Clone, Copy, Debug)]
enum VecOp {
    Input {
        input: u32,
        dst: usize,
    },
    Const {
        value: f64,
        dst: usize,
    },
    Bin {
        op: TensorBinOp,
        a: usize,
        b: usize,
    },
    Unary {
        op: TensorUnaryOp,
        slot: usize,
    },
    Scalar {
        op: TensorScalarOp,
        s: f64,
        slot: usize,
    },
    Clamp {
        lo: f64,
        hi: f64,
        slot: usize,
    },
}

fn compile_vec_ops(
    expr: &ElemExpr,
    ops: &mut Vec<VecOp>,
    stack: &mut Vec<usize>,
    next_slot: &mut usize,
) -> bool {
    match expr {
        ElemExpr::Input(i) => {
            if *next_slot >= FUSED_SLOTS_MAX {
                return false;
            }
            let slot = *next_slot;
            *next_slot += 1;
            ops.push(VecOp::Input {
                input: *i,
                dst: slot,
            });
            stack.push(slot);
        }
        ElemExpr::Const(v) => {
            if *next_slot >= FUSED_SLOTS_MAX {
                return false;
            }
            let slot = *next_slot;
            *next_slot += 1;
            ops.push(VecOp::Const {
                value: *v,
                dst: slot,
            });
            stack.push(slot);
        }
        ElemExpr::Unary(op, a) => {
            if !compile_vec_ops(a, ops, stack, next_slot) {
                return false;
            }
            let slot = *stack.last().unwrap();
            ops.push(VecOp::Unary { op: *op, slot });
        }
        ElemExpr::Scalar(op, s, a) => {
            if !compile_vec_ops(a, ops, stack, next_slot) {
                return false;
            }
            let slot = *stack.last().unwrap();
            ops.push(VecOp::Scalar {
                op: *op,
                s: *s,
                slot,
            });
        }
        ElemExpr::Clamp(a, lo, hi) => {
            if !compile_vec_ops(a, ops, stack, next_slot) {
                return false;
            }
            let slot = *stack.last().unwrap();
            ops.push(VecOp::Clamp {
                lo: *lo,
                hi: *hi,
                slot,
            });
        }
        ElemExpr::Bin(op, a, b) => {
            if !compile_vec_ops(a, ops, stack, next_slot) {
                return false;
            }
            if !compile_vec_ops(b, ops, stack, next_slot) {
                return false;
            }
            let b_slot = stack.pop().unwrap();
            let a_slot = stack.pop().unwrap();
            ops.push(VecOp::Bin {
                op: *op,
                a: a_slot,
                b: b_slot,
            });
            stack.push(a_slot);
        }
    }
    true
}

/// One un-materialised leaf operand of a compiled elementwise expression.
#[derive(Clone, Copy, Debug)]
enum LeafOperand {
    Input(u32),
    Const(f64),
}

/// One pass of the AVX fused-pass program.  Every leaf is loaded and widened
/// directly at its single use site (no leaf scratch slot), non-root results
/// are written to reusable f64 slots, and the final pass writes directly to
/// the output tensor (including the single f64 -> f32 rounding step).  The
/// arithmetic is identical to the slot evaluator: every operation is evaluated
/// in f64 and stored as f64 between passes.
#[derive(Clone, Copy, Debug)]
enum FusedPass {
    UnaryLeafToSlot {
        op: TensorUnaryOp,
        input: LeafOperand,
        dst: usize,
    },
    ScalarLeafToSlot {
        op: TensorScalarOp,
        s: f64,
        input: LeafOperand,
        dst: usize,
    },
    ClampLeafToSlot {
        lo: f64,
        hi: f64,
        input: LeafOperand,
        dst: usize,
    },
    BinLeafLeafToSlot {
        op: TensorBinOp,
        lhs: LeafOperand,
        rhs: LeafOperand,
        dst: usize,
    },
    BinSlotLeaf {
        op: TensorBinOp,
        slot: usize,
        rhs: LeafOperand,
    },
    BinLeafSlot {
        op: TensorBinOp,
        lhs: LeafOperand,
        slot: usize,
    },
    BinSlotSlot {
        op: TensorBinOp,
        dst: usize,
        lhs: usize,
        rhs: usize,
    },
    UnarySlot {
        op: TensorUnaryOp,
        slot: usize,
    },
    ScalarSlot {
        op: TensorScalarOp,
        s: f64,
        slot: usize,
    },
    ClampSlot {
        lo: f64,
        hi: f64,
        slot: usize,
    },
    CopyLeafToOut {
        input: LeafOperand,
    },
    UnaryLeafToOut {
        op: TensorUnaryOp,
        input: LeafOperand,
    },
    ScalarLeafToOut {
        op: TensorScalarOp,
        s: f64,
        input: LeafOperand,
    },
    ClampLeafToOut {
        lo: f64,
        hi: f64,
        input: LeafOperand,
    },
    BinLeafLeafToOut {
        op: TensorBinOp,
        lhs: LeafOperand,
        rhs: LeafOperand,
    },
    BinSlotLeafToOut {
        op: TensorBinOp,
        lhs: usize,
        rhs: LeafOperand,
    },
    BinLeafSlotToOut {
        op: TensorBinOp,
        lhs: LeafOperand,
        rhs: usize,
    },
    BinSlotSlotToOut {
        op: TensorBinOp,
        lhs: usize,
        rhs: usize,
    },
    UnarySlotToOut {
        op: TensorUnaryOp,
        slot: usize,
    },
    ScalarSlotToOut {
        op: TensorScalarOp,
        s: f64,
        slot: usize,
    },
    ClampSlotToOut {
        lo: f64,
        hi: f64,
        slot: usize,
    },
}

#[derive(Clone, Debug)]
struct FusedPassProgram {
    passes: Vec<FusedPass>,
    max_slots: usize,
}

impl FusedPassProgram {
    /// Lower `expr` into fused passes, reusing dead slots.  Returns `None` when
    /// the expression would need more than `FUSED_SLOTS_MAX` live slots.
    fn compile(expr: &ElemExpr) -> Option<FusedPassProgram> {
        let mut c = PassCompiler::new();
        if !c.compile_root(expr) {
            return None;
        }
        Some(FusedPassProgram {
            passes: c.passes,
            max_slots: c.next_slot,
        })
    }
}

enum ResolvedOperand {
    Leaf(LeafOperand),
    Slot(usize),
}

struct PassCompiler {
    passes: Vec<FusedPass>,
    free: Vec<usize>,
    next_slot: usize,
}

impl PassCompiler {
    fn new() -> PassCompiler {
        PassCompiler {
            passes: Vec::new(),
            free: Vec::new(),
            next_slot: 0,
        }
    }

    fn alloc(&mut self) -> Option<usize> {
        if let Some(slot) = self.free.pop() {
            return Some(slot);
        }
        if self.next_slot >= FUSED_SLOTS_MAX {
            return None;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        Some(slot)
    }

    fn free(&mut self, slot: usize) {
        self.free.push(slot);
    }

    /// Lower a non-root expression; leaves stay unmaterialised, any other node
    /// returns a slot holding its f64 result.
    fn compile_operand(&mut self, expr: &ElemExpr) -> Option<ResolvedOperand> {
        match expr {
            ElemExpr::Input(i) => Some(ResolvedOperand::Leaf(LeafOperand::Input(*i))),
            ElemExpr::Const(v) => Some(ResolvedOperand::Leaf(LeafOperand::Const(*v))),
            ElemExpr::Unary(op, a) => match self.compile_operand(a)? {
                ResolvedOperand::Leaf(input) => {
                    let dst = self.alloc()?;
                    self.passes.push(FusedPass::UnaryLeafToSlot {
                        op: *op,
                        input,
                        dst,
                    });
                    Some(ResolvedOperand::Slot(dst))
                }
                ResolvedOperand::Slot(slot) => {
                    self.passes.push(FusedPass::UnarySlot { op: *op, slot });
                    Some(ResolvedOperand::Slot(slot))
                }
            },
            ElemExpr::Scalar(op, s, a) => match self.compile_operand(a)? {
                ResolvedOperand::Leaf(input) => {
                    let dst = self.alloc()?;
                    self.passes.push(FusedPass::ScalarLeafToSlot {
                        op: *op,
                        s: *s,
                        input,
                        dst,
                    });
                    Some(ResolvedOperand::Slot(dst))
                }
                ResolvedOperand::Slot(slot) => {
                    self.passes.push(FusedPass::ScalarSlot {
                        op: *op,
                        s: *s,
                        slot,
                    });
                    Some(ResolvedOperand::Slot(slot))
                }
            },
            ElemExpr::Clamp(a, lo, hi) => match self.compile_operand(a)? {
                ResolvedOperand::Leaf(input) => {
                    let dst = self.alloc()?;
                    self.passes.push(FusedPass::ClampLeafToSlot {
                        lo: *lo,
                        hi: *hi,
                        input,
                        dst,
                    });
                    Some(ResolvedOperand::Slot(dst))
                }
                ResolvedOperand::Slot(slot) => {
                    self.passes.push(FusedPass::ClampSlot {
                        lo: *lo,
                        hi: *hi,
                        slot,
                    });
                    Some(ResolvedOperand::Slot(slot))
                }
            },
            ElemExpr::Bin(op, a, b) => {
                let lhs = self.compile_operand(a)?;
                let rhs = self.compile_operand(b)?;
                match (lhs, rhs) {
                    (ResolvedOperand::Leaf(lhs), ResolvedOperand::Leaf(rhs)) => {
                        let dst = self.alloc()?;
                        self.passes.push(FusedPass::BinLeafLeafToSlot {
                            op: *op,
                            lhs,
                            rhs,
                            dst,
                        });
                        Some(ResolvedOperand::Slot(dst))
                    }
                    (ResolvedOperand::Slot(slot), ResolvedOperand::Leaf(rhs)) => {
                        self.passes
                            .push(FusedPass::BinSlotLeaf { op: *op, slot, rhs });
                        Some(ResolvedOperand::Slot(slot))
                    }
                    (ResolvedOperand::Leaf(lhs), ResolvedOperand::Slot(slot)) => {
                        self.passes
                            .push(FusedPass::BinLeafSlot { op: *op, lhs, slot });
                        Some(ResolvedOperand::Slot(slot))
                    }
                    (ResolvedOperand::Slot(lhs), ResolvedOperand::Slot(rhs)) => {
                        debug_assert_ne!(lhs, rhs);
                        self.passes.push(FusedPass::BinSlotSlot {
                            op: *op,
                            dst: lhs,
                            lhs,
                            rhs,
                        });
                        self.free(rhs);
                        Some(ResolvedOperand::Slot(lhs))
                    }
                }
            }
        }
    }

    fn compile_root(&mut self, expr: &ElemExpr) -> bool {
        match expr {
            ElemExpr::Input(i) => {
                self.passes.push(FusedPass::CopyLeafToOut {
                    input: LeafOperand::Input(*i),
                });
                true
            }
            ElemExpr::Const(v) => {
                self.passes.push(FusedPass::CopyLeafToOut {
                    input: LeafOperand::Const(*v),
                });
                true
            }
            ElemExpr::Unary(op, a) => {
                let Some(child) = self.compile_operand(a) else {
                    return false;
                };
                match child {
                    ResolvedOperand::Leaf(input) => {
                        self.passes
                            .push(FusedPass::UnaryLeafToOut { op: *op, input });
                    }
                    ResolvedOperand::Slot(slot) => {
                        self.passes
                            .push(FusedPass::UnarySlotToOut { op: *op, slot });
                        self.free(slot);
                    }
                }
                true
            }
            ElemExpr::Scalar(op, s, a) => {
                let Some(child) = self.compile_operand(a) else {
                    return false;
                };
                match child {
                    ResolvedOperand::Leaf(input) => {
                        self.passes.push(FusedPass::ScalarLeafToOut {
                            op: *op,
                            s: *s,
                            input,
                        });
                    }
                    ResolvedOperand::Slot(slot) => {
                        self.passes.push(FusedPass::ScalarSlotToOut {
                            op: *op,
                            s: *s,
                            slot,
                        });
                        self.free(slot);
                    }
                }
                true
            }
            ElemExpr::Clamp(a, lo, hi) => {
                let Some(child) = self.compile_operand(a) else {
                    return false;
                };
                match child {
                    ResolvedOperand::Leaf(input) => {
                        self.passes.push(FusedPass::ClampLeafToOut {
                            lo: *lo,
                            hi: *hi,
                            input,
                        });
                    }
                    ResolvedOperand::Slot(slot) => {
                        self.passes.push(FusedPass::ClampSlotToOut {
                            lo: *lo,
                            hi: *hi,
                            slot,
                        });
                        self.free(slot);
                    }
                }
                true
            }
            ElemExpr::Bin(op, a, b) => {
                let Some(lhs) = self.compile_operand(a) else {
                    return false;
                };
                let Some(rhs) = self.compile_operand(b) else {
                    return false;
                };
                match (lhs, rhs) {
                    (ResolvedOperand::Leaf(lhs), ResolvedOperand::Leaf(rhs)) => {
                        self.passes
                            .push(FusedPass::BinLeafLeafToOut { op: *op, lhs, rhs });
                    }
                    (ResolvedOperand::Slot(lhs), ResolvedOperand::Leaf(rhs)) => {
                        self.passes
                            .push(FusedPass::BinSlotLeafToOut { op: *op, lhs, rhs });
                        self.free(lhs);
                    }
                    (ResolvedOperand::Leaf(lhs), ResolvedOperand::Slot(rhs)) => {
                        self.passes
                            .push(FusedPass::BinLeafSlotToOut { op: *op, lhs, rhs });
                        self.free(rhs);
                    }
                    (ResolvedOperand::Slot(lhs), ResolvedOperand::Slot(rhs)) => {
                        debug_assert_ne!(lhs, rhs);
                        self.passes
                            .push(FusedPass::BinSlotSlotToOut { op: *op, lhs, rhs });
                        self.free(lhs);
                        self.free(rhs);
                    }
                }
                true
            }
        }
    }
}

/// Precompiled vector-slot program for the tiled fused evaluator.
#[derive(Clone, Debug)]
struct TiledFusedProgram {
    ops: Vec<VecOp>,
    result_slot: usize,
    nslots: usize,
    passes: Option<FusedPassProgram>,
}

/// A reusable, compiled form of an [`ElemExpr`].
///
/// Compiling an expression once removes the per-call tape/slot construction and
/// scratch-stack allocation from repeated evaluations of the same fused node
/// (for example across repeated runs of an AIG graph or UIR function).  The
/// tiled program is used whenever every operand maps directly, as a scalar or
/// as a periodic trailing broadcast; the f64 postfix tape and, for expressions
/// deeper than the tape stack limit, the recursive tree remain as general
/// fallbacks for strided broadcasts and very deep expressions.
#[derive(Clone, Debug)]
pub struct CompiledFusedExpr {
    tiled: Option<TiledFusedProgram>,
    tape: Option<Vec<FusedTapeOp>>,
    tree: Option<ElemExpr>,
    op_count: usize,
}

impl CompiledFusedExpr {
    /// Compile `expr` into a reusable fused-evaluation plan.
    pub fn compile(expr: &ElemExpr) -> CompiledFusedExpr {
        let op_count = expr.op_count();
        let mut tiled = None;
        let mut vops: Vec<VecOp> = Vec::with_capacity(op_count + 2);
        let mut vstack: Vec<usize> = Vec::with_capacity(8);
        let mut next_slot = 0usize;
        if compile_vec_ops(expr, &mut vops, &mut vstack, &mut next_slot) && vstack.len() == 1 {
            let passes = FusedPassProgram::compile(expr);
            tiled = Some(TiledFusedProgram {
                ops: vops,
                result_slot: vstack[0],
                nslots: next_slot,
                passes,
            });
        }
        let mut tape = Vec::with_capacity(op_count * 2 + 1);
        let mut depth = 0usize;
        let mut max_depth = 0usize;
        let tape = if compile_fused_tape(expr, &mut tape, &mut depth, &mut max_depth) {
            Some(tape)
        } else {
            None
        };
        let tree = if tape.is_none() {
            Some(expr.clone())
        } else {
            None
        };
        CompiledFusedExpr {
            tiled,
            tape,
            tree,
            op_count,
        }
    }

    /// Number of expression nodes compiled into this plan.
    pub fn op_count(&self) -> usize {
        self.op_count
    }

    /// True when the expression fits the tiled vector-slot program.
    pub fn has_tiled_program(&self) -> bool {
        self.tiled.is_some()
    }
}

#[inline]
fn math_unary(op: TensorUnaryOp) -> MathUnary {
    match op {
        TensorUnaryOp::Neg => MathUnary::Neg,
        TensorUnaryOp::Abs => MathUnary::Abs,
        TensorUnaryOp::Sqrt => MathUnary::Sqrt,
        TensorUnaryOp::Exp => MathUnary::Exp,
        TensorUnaryOp::Log => MathUnary::Log,
        TensorUnaryOp::Tanh => MathUnary::Tanh,
        TensorUnaryOp::Sigmoid => MathUnary::Sigmoid,
        TensorUnaryOp::Relu => MathUnary::Relu,
        TensorUnaryOp::Gelu => MathUnary::Gelu,
        TensorUnaryOp::Silu => MathUnary::Silu,
    }
}

#[inline]
fn math_binary(op: TensorBinOp) -> MathBinary {
    match op {
        TensorBinOp::Add => MathBinary::Add,
        TensorBinOp::Sub => MathBinary::Sub,
        TensorBinOp::Mul => MathBinary::Mul,
        TensorBinOp::Div => MathBinary::Div,
        TensorBinOp::Pow => MathBinary::Pow,
        TensorBinOp::Max => MathBinary::Max,
        TensorBinOp::Min => MathBinary::Min,
    }
}

#[inline]
fn math_scalar(op: TensorScalarOp) -> MathScalar {
    match op {
        TensorScalarOp::Add => MathScalar::Add,
        TensorScalarOp::Sub => MathScalar::Sub,
        TensorScalarOp::Mul => MathScalar::Mul,
        TensorScalarOp::Div => MathScalar::Div,
        TensorScalarOp::Pow => MathScalar::Pow,
    }
}

/// One fused-expression input prepared for evaluation: contiguous F64/F32
/// storage is borrowed directly (F32 is widened exactly on load), scalar
/// broadcasts carry a single value, and every other layout/dtype is converted
/// once into a logical-order F64 buffer.
enum FusedLeaf<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
    Owned(Vec<f64>),
    Scalar(f64),
}

/// How a leaf maps one flat output index to a storage index.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LeafAccess {
    /// Same shape as the output: element `flat` reads index `flat`.
    Direct,
    /// Single-element operand: every output reads index 0.
    Scalar,
    /// Contiguous trailing operand repeated every `period` elements (e.g. a
    /// `[cols]` bias broadcast across rows): element `flat` reads
    /// `flat % period`.
    Periodic(usize),
    /// General broadcast with per-dimension strides.
    Strided(Vec<usize>),
}

/// Build a contiguous logical leaf for `t`, borrowing F64/F32 storage when the
/// tensor is contiguous and converting other layouts/dtypes once into F64.
fn make_fused_leaf(t: &Tensor) -> FusedLeaf<'_> {
    if let Some(s) = t.as_f64_slice() {
        FusedLeaf::F64(s)
    } else if let Some(s) = t.as_f32_slice() {
        FusedLeaf::F32(s)
    } else {
        FusedLeaf::Owned(t.to_vec_f64())
    }
}

impl FusedLeaf<'_> {
    #[inline]
    fn scalar_at(&self, idx: usize) -> f64 {
        match self {
            FusedLeaf::F64(s) => s[idx],
            FusedLeaf::F32(s) => s[idx] as f64,
            FusedLeaf::Owned(v) => v[idx],
            FusedLeaf::Scalar(v) => *v,
        }
    }

    /// Materialise `dst.len()` contiguous source elements starting at
    /// `offset` as f64 (exact widening for F32, fill for scalar leaves).
    #[inline]
    fn load_range(&self, offset: usize, dst: &mut [f64]) {
        let len = dst.len();
        match self {
            FusedLeaf::F64(s) => dst.copy_from_slice(&s[offset..offset + len]),
            FusedLeaf::F32(s) => vecmath::f32_to_f64(&s[offset..offset + len], dst),
            FusedLeaf::Owned(v) => dst.copy_from_slice(&v[offset..offset + len]),
            FusedLeaf::Scalar(v) => dst.fill(*v),
        }
    }

    /// Materialise `len` logical elements starting at `flat` as f64 into
    /// `dst` (exact widening for F32, broadcast fill for scalar leaves).
    #[inline]
    fn load_tile(&self, flat: usize, dst: &mut [f64]) {
        self.load_range(flat, dst);
    }

    /// Materialise a tile from a contiguous operand of length `period` that
    /// repeats across the output, wrapping as needed.
    #[inline]
    fn load_periodic(&self, period: usize, flat: usize, dst: &mut [f64]) {
        let len = dst.len();
        let mut off = flat % period;
        let mut done = 0usize;
        while done < len {
            let chunk = (period - off).min(len - done);
            self.load_range(off, &mut dst[done..done + chunk]);
            done += chunk;
            off = 0;
        }
    }
}

/// If `shape` broadcasts into `out_shape` purely as a contiguous trailing
/// block repeated across leading output dimensions, return that block's
/// element count (the repeat period).  Dimensions of size 1 in the operand are
/// accepted anywhere in the prefix, and leading dimensions missing from the
/// operand are broadcast.
fn periodic_broadcast_period(shape: &[usize], out_shape: &[usize]) -> Option<usize> {
    let nd = out_shape.len();
    let td = shape.len();
    if td == 0 || td > nd {
        return None;
    }
    let lead = nd - td;
    let padded = |d: usize| -> usize {
        if d < lead {
            1
        } else {
            shape[d - lead]
        }
    };
    // Find the longest suffix where the operand dimensions equal the output
    // dimensions exactly.
    let mut s = nd;
    while s > 0 && padded(s - 1) == out_shape[s - 1] {
        s -= 1;
    }
    // Every remaining output dimension must correspond to a broadcast unit
    // dimension (or a missing leading dimension).
    for d in 0..s {
        if padded(d) != 1 {
            return None;
        }
    }
    let period: usize = out_shape[s..].iter().product();
    if period == 0 || period != shape.iter().product::<usize>() {
        // A shape with trailing unit dims can still have equal numel; when
        // the products differ the simple modulo mapping is not valid.
        return None;
    }
    Some(period)
}

thread_local! {
    /// Reusable tile scratch for the fused evaluator.  At most
    /// `FUSED_SLOTS_MAX * FUSED_TILE` f64 values (512 KiB) are retained per
    /// thread; buffers are taken by value so re-entrant evaluation is safe.
    static FUSED_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

fn take_fused_scratch(need: usize) -> Vec<f64> {
    let mut buf = FUSED_SCRATCH.with(|cell| cell.replace(Vec::new()));
    if buf.len() < need {
        buf.resize(need, 0.0);
    }
    buf
}

fn release_fused_scratch(buf: Vec<f64>) {
    FUSED_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.capacity() < buf.capacity() {
            *slot = buf;
        }
    });
}

#[inline]
fn slot_mut(scratch: &mut [f64], slot: usize, len: usize) -> &mut [f64] {
    &mut scratch[slot * FUSED_TILE..slot * FUSED_TILE + len]
}

/// Split the scratch buffer into the mutable destination slot `a` and the
/// immutable right-hand slot `b` (always distinct slots).
#[inline]
fn split_two_slots(buf: &mut [f64], a: usize, b: usize, len: usize) -> (&mut [f64], &[f64]) {
    debug_assert_ne!(a, b);
    if a < b {
        let (lo, hi) = buf.split_at_mut(b * FUSED_TILE);
        (&mut lo[a * FUSED_TILE..a * FUSED_TILE + len], &hi[..len])
    } else {
        let (lo, hi) = buf.split_at_mut(a * FUSED_TILE);
        (&mut hi[..len], &lo[b * FUSED_TILE..b * FUSED_TILE + len])
    }
}

/// Run one tile of the compiled vector-slot program.  Every instruction maps
/// to a runtime-dispatched AVX1/SSE2 kernel or a scalar fallback in
/// `nyx_tensor::vecmath`.
fn run_fused_vec_tile(
    ops: &[VecOp],
    leaves: &[FusedLeaf<'_>],
    access: &[LeafAccess],
    flat: usize,
    len: usize,
    scratch: &mut [f64],
) {
    for op in ops {
        match *op {
            VecOp::Input { input, dst } => {
                let leaf = &leaves[input as usize];
                let dst_slot = slot_mut(scratch, dst, len);
                match &access[input as usize] {
                    LeafAccess::Direct => leaf.load_tile(flat, dst_slot),
                    LeafAccess::Scalar => dst_slot.fill(leaf.scalar_at(0)),
                    LeafAccess::Periodic(period) => leaf.load_periodic(*period, flat, dst_slot),
                    LeafAccess::Strided(_) => {
                        unreachable!("strided leaves are not admitted to the tiled evaluator")
                    }
                }
            }
            VecOp::Const { value, dst } => slot_mut(scratch, dst, len).fill(value),
            VecOp::Unary { op, slot } => {
                vecmath::unary_f64(math_unary(op), slot_mut(scratch, slot, len));
            }
            VecOp::Scalar { op, s, slot } => {
                vecmath::scalar_f64(math_scalar(op), s, slot_mut(scratch, slot, len));
            }
            VecOp::Clamp { lo, hi, slot } => {
                vecmath::clamp_f64(slot_mut(scratch, slot, len), lo, hi);
            }
            VecOp::Bin { op, a, b } => {
                let (dst, rhs) = split_two_slots(scratch, a, b, len);
                vecmath::binary_f64(math_binary(op), dst, rhs);
            }
        }
    }
}

/// Tile-pass AVX evaluator for compiled fused expressions.
///
/// `FusedPassProgram` lowers the expression into passes over slot-sized
/// scratch tiles.  For each tile, leaves are resolved to a contiguous F64
/// slice, a contiguous F32 slice (widened exactly while loading) or a splat
/// constant; periodic leaves whose tile wraps are materialised once into a
/// scratch slot.  Every pass then runs one tight four-lane AVX loop with the
/// operation selected by a compile-time tag, so dispatch happens once per
/// pass/tile instead of once per vector.  All arithmetic is still evaluated in
/// f64 and rounded once to the output dtype; tails of fewer than four lanes
/// use the scalar reference helpers from `vecmath`, so results are identical
/// to the tiled slice fallback.
#[cfg(target_arch = "x86_64")]
mod fused_avx {
    use super::*;
    use nyx_tensor::vecmath::avx4_tags::*;
    use std::arch::x86_64::__m256d;

    // Leaf view kinds.
    const K_F64: u8 = 0;
    const K_F32: u8 = 1;
    const K_SPLAT: u8 = 2;

    // Destination kinds.
    const OUT_SLOT: u8 = 0;
    const OUT_F32: u8 = 1;
    const OUT_F64: u8 = 2;

    #[derive(Clone, Copy)]
    struct LeafRaw {
        kind: u8,
        p64: *const f64,
        p32: *const f32,
        splat: f64,
    }

    impl LeafRaw {
        #[inline]
        fn splat(v: f64) -> LeafRaw {
            LeafRaw {
                kind: K_SPLAT,
                p64: std::ptr::null(),
                p32: std::ptr::null(),
                splat: v,
            }
        }
    }

    #[derive(Clone, Copy)]
    struct OutRaw {
        kind: u8,
        p64: *mut f64,
        p32: *mut f32,
    }

    #[inline]
    fn unary_tag(op: TensorUnaryOp) -> u8 {
        match op {
            TensorUnaryOp::Neg => U_NEG,
            TensorUnaryOp::Abs => U_ABS,
            TensorUnaryOp::Sqrt => U_SQRT,
            TensorUnaryOp::Exp => U_EXP,
            TensorUnaryOp::Log => U_LOG,
            TensorUnaryOp::Tanh => U_TANH,
            TensorUnaryOp::Sigmoid => U_SIGMOID,
            TensorUnaryOp::Relu => U_RELU,
            TensorUnaryOp::Gelu => U_GELU,
            TensorUnaryOp::Silu => U_SILU,
        }
    }

    #[inline]
    fn binary_tag(op: TensorBinOp) -> u8 {
        match op {
            TensorBinOp::Add => B_ADD,
            TensorBinOp::Sub => B_SUB,
            TensorBinOp::Mul => B_MUL,
            TensorBinOp::Div => B_DIV,
            TensorBinOp::Pow => B_POW,
            TensorBinOp::Max => B_MAX,
            TensorBinOp::Min => B_MIN,
        }
    }

    #[inline]
    fn scalar_tag(op: TensorScalarOp) -> u8 {
        match op {
            TensorScalarOp::Add => S_ADD,
            TensorScalarOp::Sub => S_SUB,
            TensorScalarOp::Mul => S_MUL,
            TensorScalarOp::Div => S_DIV,
            TensorScalarOp::Pow => S_POW,
        }
    }

    #[inline(always)]
    fn unary_math<const OP: u8>() -> MathUnary {
        match OP {
            U_NEG => MathUnary::Neg,
            U_ABS => MathUnary::Abs,
            U_SQRT => MathUnary::Sqrt,
            U_EXP => MathUnary::Exp,
            U_LOG => MathUnary::Log,
            U_TANH => MathUnary::Tanh,
            U_SIGMOID => MathUnary::Sigmoid,
            U_RELU => MathUnary::Relu,
            U_GELU => MathUnary::Gelu,
            U_SILU => MathUnary::Silu,
            _ => unreachable!("invalid unary op tag"),
        }
    }

    #[inline(always)]
    fn binary_math<const OP: u8>() -> MathBinary {
        match OP {
            B_ADD => MathBinary::Add,
            B_SUB => MathBinary::Sub,
            B_MUL => MathBinary::Mul,
            B_DIV => MathBinary::Div,
            B_POW => MathBinary::Pow,
            B_MAX => MathBinary::Max,
            B_MIN => MathBinary::Min,
            _ => unreachable!("invalid binary op tag"),
        }
    }

    #[inline(always)]
    fn scalar_math<const OP: u8>() -> MathScalar {
        match OP {
            S_ADD => MathScalar::Add,
            S_SUB => MathScalar::Sub,
            S_MUL => MathScalar::Mul,
            S_DIV => MathScalar::Div,
            S_POW => MathScalar::Pow,
            _ => unreachable!("invalid scalar op tag"),
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx")]
    unsafe fn load4<const LK: u8>(leaf: LeafRaw, i: usize) -> __m256d {
        if LK == K_F64 {
            vecmath::avx4_load_f64(leaf.p64.add(i))
        } else if LK == K_F32 {
            vecmath::avx4_load_f32(leaf.p32.add(i))
        } else {
            vecmath::avx4_splat(leaf.splat)
        }
    }

    #[inline(always)]
    unsafe fn load1<const LK: u8>(leaf: LeafRaw, i: usize) -> f64 {
        if LK == K_F64 {
            *leaf.p64.add(i)
        } else if LK == K_F32 {
            *leaf.p32.add(i) as f64
        } else {
            leaf.splat
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx")]
    unsafe fn store4<const OUT: u8>(dst: OutRaw, i: usize, v: __m256d) {
        if OUT == OUT_F32 {
            vecmath::avx4_store_f32(v, dst.p32.add(i));
        } else {
            vecmath::avx4_store_f64(v, dst.p64.add(i));
        }
    }

    #[inline(always)]
    unsafe fn store1<const OUT: u8>(dst: OutRaw, i: usize, v: f64) {
        if OUT == OUT_F32 {
            *dst.p32.add(i) = v as f32;
        } else {
            *dst.p64.add(i) = v;
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx")]
    unsafe fn load_slot4(p: *const f64, i: usize) -> __m256d {
        vecmath::avx4_load_f64(p.add(i))
    }

    // ------------------------------------------------------------------
    // Kernels.  The operation tag is the first const parameter so the
    // dispatch macros below can supply it uniformly.
    // ------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_unary_leaf<const OP: u8, const LK: u8, const OUT: u8>(
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load4::<LK>(leaf, i);
            store4::<OUT>(dst, i, vecmath::avx4_unary_tag::<OP>(v));
            i += 4;
        }
        while i < len {
            let v = load1::<LK>(leaf, i);
            store1::<OUT>(dst, i, vecmath::unary_scalar_f64(unary_math::<OP>(), v));
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_scalar_leaf<const OP: u8, const LK: u8, const OUT: u8>(
        s: f64,
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load4::<LK>(leaf, i);
            store4::<OUT>(dst, i, vecmath::avx4_scalar_tag::<OP>(s, v));
            i += 4;
        }
        while i < len {
            let v = load1::<LK>(leaf, i);
            store1::<OUT>(
                dst,
                i,
                vecmath::scalar_scalar_f64(scalar_math::<OP>(), v, s),
            );
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_clamp_leaf<const LK: u8, const OUT: u8>(
        leaf: LeafRaw,
        lo: f64,
        hi: f64,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load4::<LK>(leaf, i);
            store4::<OUT>(dst, i, vecmath::avx4_clamp(v, lo, hi));
            i += 4;
        }
        while i < len {
            let v = load1::<LK>(leaf, i);
            store1::<OUT>(dst, i, vecmath::clamp_scalar_f64(v, lo, hi));
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_leaf_leaf<const OP: u8, const LA: u8, const LB: u8, const OUT: u8>(
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let a = load4::<LA>(lhs, i);
            let b = load4::<LB>(rhs, i);
            store4::<OUT>(dst, i, vecmath::avx4_binary_tag::<OP>(a, b));
            i += 4;
        }
        while i < len {
            let a = load1::<LA>(lhs, i);
            let b = load1::<LB>(rhs, i);
            store1::<OUT>(
                dst,
                i,
                vecmath::binary_scalar_f64(binary_math::<OP>(), a, b),
            );
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_slot_leaf<const OP: u8, const LB: u8, const OUT: u8>(
        slot: *const f64,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let a = load_slot4(slot, i);
            let b = load4::<LB>(rhs, i);
            store4::<OUT>(dst, i, vecmath::avx4_binary_tag::<OP>(a, b));
            i += 4;
        }
        while i < len {
            let a = *slot.add(i);
            let b = load1::<LB>(rhs, i);
            store1::<OUT>(
                dst,
                i,
                vecmath::binary_scalar_f64(binary_math::<OP>(), a, b),
            );
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_leaf_slot<const OP: u8, const LA: u8, const OUT: u8>(
        lhs: LeafRaw,
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let a = load4::<LA>(lhs, i);
            let b = load_slot4(slot, i);
            store4::<OUT>(dst, i, vecmath::avx4_binary_tag::<OP>(a, b));
            i += 4;
        }
        while i < len {
            let a = load1::<LA>(lhs, i);
            let b = *slot.add(i);
            store1::<OUT>(
                dst,
                i,
                vecmath::binary_scalar_f64(binary_math::<OP>(), a, b),
            );
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_slot_slot<const OP: u8, const OUT: u8>(
        lhs: *const f64,
        rhs: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let a = load_slot4(lhs, i);
            let b = load_slot4(rhs, i);
            store4::<OUT>(dst, i, vecmath::avx4_binary_tag::<OP>(a, b));
            i += 4;
        }
        while i < len {
            let a = *lhs.add(i);
            let b = *rhs.add(i);
            store1::<OUT>(
                dst,
                i,
                vecmath::binary_scalar_f64(binary_math::<OP>(), a, b),
            );
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_unary_slot<const OP: u8, const OUT: u8>(
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load_slot4(slot, i);
            store4::<OUT>(dst, i, vecmath::avx4_unary_tag::<OP>(v));
            i += 4;
        }
        while i < len {
            store1::<OUT>(
                dst,
                i,
                vecmath::unary_scalar_f64(unary_math::<OP>(), *slot.add(i)),
            );
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_scalar_slot<const OP: u8, const OUT: u8>(
        s: f64,
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load_slot4(slot, i);
            store4::<OUT>(dst, i, vecmath::avx4_scalar_tag::<OP>(s, v));
            i += 4;
        }
        while i < len {
            store1::<OUT>(
                dst,
                i,
                vecmath::scalar_scalar_f64(scalar_math::<OP>(), *slot.add(i), s),
            );
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_clamp_slot<const OUT: u8>(
        lo: f64,
        hi: f64,
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load_slot4(slot, i);
            store4::<OUT>(dst, i, vecmath::avx4_clamp(v, lo, hi));
            i += 4;
        }
        while i < len {
            store1::<OUT>(dst, i, vecmath::clamp_scalar_f64(*slot.add(i), lo, hi));
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_copy_leaf<const LK: u8, const OUT: u8>(
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load4::<LK>(leaf, i);
            store4::<OUT>(dst, i, v);
            i += 4;
        }
        while i < len {
            store1::<OUT>(dst, i, load1::<LK>(leaf, i));
            i += 1;
        }
    }

    // ------------------------------------------------------------------
    // Dispatch macros: runtime tag -> compile-time const generic.
    // ------------------------------------------------------------------

    macro_rules! match_u_op {
        ($op:expr, $f:ident, $($cg:ident),* ; $($arg:expr),*) => {
            match $op {
                U_NEG => $f::<U_NEG, $($cg),*>($($arg),*),
                U_ABS => $f::<U_ABS, $($cg),*>($($arg),*),
                U_SQRT => $f::<U_SQRT, $($cg),*>($($arg),*),
                U_EXP => $f::<U_EXP, $($cg),*>($($arg),*),
                U_LOG => $f::<U_LOG, $($cg),*>($($arg),*),
                U_TANH => $f::<U_TANH, $($cg),*>($($arg),*),
                U_SIGMOID => $f::<U_SIGMOID, $($cg),*>($($arg),*),
                U_RELU => $f::<U_RELU, $($cg),*>($($arg),*),
                U_GELU => $f::<U_GELU, $($cg),*>($($arg),*),
                U_SILU => $f::<U_SILU, $($cg),*>($($arg),*),
                _ => unreachable!("invalid unary op tag"),
            }
        };
    }

    macro_rules! match_b_op {
        ($op:expr, $f:ident, $($cg:ident),* ; $($arg:expr),*) => {
            match $op {
                B_ADD => $f::<B_ADD, $($cg),*>($($arg),*),
                B_SUB => $f::<B_SUB, $($cg),*>($($arg),*),
                B_MUL => $f::<B_MUL, $($cg),*>($($arg),*),
                B_DIV => $f::<B_DIV, $($cg),*>($($arg),*),
                B_POW => $f::<B_POW, $($cg),*>($($arg),*),
                B_MAX => $f::<B_MAX, $($cg),*>($($arg),*),
                B_MIN => $f::<B_MIN, $($cg),*>($($arg),*),
                _ => unreachable!("invalid binary op tag"),
            }
        };
    }

    macro_rules! match_s_op {
        ($op:expr, $f:ident, $($cg:ident),* ; $($arg:expr),*) => {
            match $op {
                S_ADD => $f::<S_ADD, $($cg),*>($($arg),*),
                S_SUB => $f::<S_SUB, $($cg),*>($($arg),*),
                S_MUL => $f::<S_MUL, $($cg),*>($($arg),*),
                S_DIV => $f::<S_DIV, $($cg),*>($($arg),*),
                S_POW => $f::<S_POW, $($cg),*>($($arg),*),
                _ => unreachable!("invalid scalar op tag"),
            }
        };
    }

    macro_rules! with_out2 {
        ($la:ident, $lb:ident, $ok:expr, $f:ident ; $($arg:expr),*) => {
            match $ok {
                OUT_SLOT => $f::<$la, $lb, OUT_SLOT>($($arg),*),
                OUT_F32 => $f::<$la, $lb, OUT_F32>($($arg),*),
                OUT_F64 => $f::<$la, $lb, OUT_F64>($($arg),*),
                _ => unreachable!("invalid destination kind"),
            }
        };
    }

    macro_rules! with_lb {
        ($la:ident, $lb:expr, $ok:expr, $f:ident ; $($arg:expr),*) => {
            match $lb {
                K_F64 => with_out2!($la, K_F64, $ok, $f ; $($arg),*),
                K_F32 => with_out2!($la, K_F32, $ok, $f ; $($arg),*),
                K_SPLAT => with_out2!($la, K_SPLAT, $ok, $f ; $($arg),*),
                _ => unreachable!("invalid leaf kind"),
            }
        };
    }

    macro_rules! leaf_leaf_out {
        ($la:expr, $lb:expr, $ok:expr, $f:ident ; $($arg:expr),*) => {
            match $la {
                K_F64 => with_lb!(K_F64, $lb, $ok, $f ; $($arg),*),
                K_F32 => with_lb!(K_F32, $lb, $ok, $f ; $($arg),*),
                K_SPLAT => with_lb!(K_SPLAT, $lb, $ok, $f ; $($arg),*),
                _ => unreachable!("invalid leaf kind"),
            }
        };
    }

    macro_rules! with_out1 {
        ($lk:ident, $ok:expr, $f:ident ; $($arg:expr),*) => {
            match $ok {
                OUT_SLOT => $f::<$lk, OUT_SLOT>($($arg),*),
                OUT_F32 => $f::<$lk, OUT_F32>($($arg),*),
                OUT_F64 => $f::<$lk, OUT_F64>($($arg),*),
                _ => unreachable!("invalid destination kind"),
            }
        };
    }

    macro_rules! leaf_out {
        ($lk:expr, $ok:expr, $f:ident ; $($arg:expr),*) => {
            match $lk {
                K_F64 => with_out1!(K_F64, $ok, $f ; $($arg),*),
                K_F32 => with_out1!(K_F32, $ok, $f ; $($arg),*),
                K_SPLAT => with_out1!(K_SPLAT, $ok, $f ; $($arg),*),
                _ => unreachable!("invalid leaf kind"),
            }
        };
    }

    macro_rules! with_out0 {
        ($ok:expr, $f:ident ; $($arg:expr),*) => {
            match $ok {
                OUT_SLOT => $f::<OUT_SLOT>($($arg),*),
                OUT_F32 => $f::<OUT_F32>($($arg),*),
                OUT_F64 => $f::<OUT_F64>($($arg),*),
                _ => unreachable!("invalid destination kind"),
            }
        };
    }

    // ------------------------------------------------------------------
    // Two-level dispatchers: leaf/out kinds and op tag -> kernel.
    // ------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_unary_leaf_ko<const LK: u8, const OUT: u8>(
        op: u8,
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        match_u_op!(op, kernel_unary_leaf, LK, OUT ; leaf, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_unary_leaf(op: u8, leaf: LeafRaw, dst: OutRaw, len: usize) {
        leaf_out!(leaf.kind, dst.kind, run_unary_leaf_ko ; op, leaf, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_scalar_leaf_ko<const LK: u8, const OUT: u8>(
        op: u8,
        s: f64,
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        match_s_op!(op, kernel_scalar_leaf, LK, OUT ; s, leaf, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_scalar_leaf(op: u8, s: f64, leaf: LeafRaw, dst: OutRaw, len: usize) {
        leaf_out!(leaf.kind, dst.kind, run_scalar_leaf_ko ; op, s, leaf, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_leaf_ab<const LA: u8, const LB: u8, const OUT: u8>(
        op: u8,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        match_b_op!(op, kernel_bin_leaf_leaf, LA, LB, OUT ; lhs, rhs, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_leaf(op: u8, lhs: LeafRaw, rhs: LeafRaw, dst: OutRaw, len: usize) {
        leaf_leaf_out!(lhs.kind, rhs.kind, dst.kind, run_bin_leaf_leaf_ab ; op, lhs, rhs, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_slot_leaf_ko<const LB: u8, const OUT: u8>(
        op: u8,
        slot: *const f64,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        match_b_op!(op, kernel_bin_slot_leaf, LB, OUT ; slot, rhs, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_slot_leaf_ok<const LB: u8>(
        out_kind: u8,
        op: u8,
        slot: *const f64,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        with_out1!(LB, out_kind, run_bin_slot_leaf_ko ; op, slot, rhs, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_slot_leaf(op: u8, slot: *const f64, rhs: LeafRaw, dst: OutRaw, len: usize) {
        match rhs.kind {
            K_F64 => run_bin_slot_leaf_ok::<K_F64>(dst.kind, op, slot, rhs, dst, len),
            K_F32 => run_bin_slot_leaf_ok::<K_F32>(dst.kind, op, slot, rhs, dst, len),
            K_SPLAT => run_bin_slot_leaf_ok::<K_SPLAT>(dst.kind, op, slot, rhs, dst, len),
            _ => unreachable!("invalid leaf kind"),
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_slot_ko<const LA: u8, const OUT: u8>(
        op: u8,
        lhs: LeafRaw,
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        match_b_op!(op, kernel_bin_leaf_slot, LA, OUT ; lhs, slot, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_slot_ok<const LA: u8>(
        out_kind: u8,
        op: u8,
        lhs: LeafRaw,
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        with_out1!(LA, out_kind, run_bin_leaf_slot_ko ; op, lhs, slot, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_slot(op: u8, lhs: LeafRaw, slot: *const f64, dst: OutRaw, len: usize) {
        match lhs.kind {
            K_F64 => run_bin_leaf_slot_ok::<K_F64>(dst.kind, op, lhs, slot, dst, len),
            K_F32 => run_bin_leaf_slot_ok::<K_F32>(dst.kind, op, lhs, slot, dst, len),
            K_SPLAT => run_bin_leaf_slot_ok::<K_SPLAT>(dst.kind, op, lhs, slot, dst, len),
            _ => unreachable!("invalid leaf kind"),
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_slot_slot_ko<const OUT: u8>(
        op: u8,
        lhs: *const f64,
        rhs: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        match_b_op!(op, kernel_bin_slot_slot, OUT ; lhs, rhs, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_slot_slot(op: u8, lhs: *const f64, rhs: *const f64, dst: OutRaw, len: usize) {
        with_out0!(dst.kind, run_bin_slot_slot_ko ; op, lhs, rhs, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_unary_slot_ko<const OUT: u8>(op: u8, slot: *const f64, dst: OutRaw, len: usize) {
        match_u_op!(op, kernel_unary_slot, OUT ; slot, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_unary_slot(op: u8, slot: *const f64, dst: OutRaw, len: usize) {
        with_out0!(dst.kind, run_unary_slot_ko ; op, slot, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_scalar_slot_ko<const OUT: u8>(
        op: u8,
        s: f64,
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        match_s_op!(op, kernel_scalar_slot, OUT ; s, slot, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_scalar_slot(op: u8, s: f64, slot: *const f64, dst: OutRaw, len: usize) {
        with_out0!(dst.kind, run_scalar_slot_ko ; op, s, slot, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_clamp_leaf_ko<const LK: u8, const OUT: u8>(
        leaf: LeafRaw,
        lo: f64,
        hi: f64,
        dst: OutRaw,
        len: usize,
    ) {
        kernel_clamp_leaf::<LK, OUT>(leaf, lo, hi, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_clamp_leaf(leaf: LeafRaw, lo: f64, hi: f64, dst: OutRaw, len: usize) {
        leaf_out!(leaf.kind, dst.kind, run_clamp_leaf_ko ; leaf, lo, hi, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_clamp_slot_ko<const OUT: u8>(
        lo: f64,
        hi: f64,
        slot: *const f64,
        dst: OutRaw,
        len: usize,
    ) {
        kernel_clamp_slot::<OUT>(lo, hi, slot, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_clamp_slot(lo: f64, hi: f64, slot: *const f64, dst: OutRaw, len: usize) {
        with_out0!(dst.kind, run_clamp_slot_ko ; lo, hi, slot, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_copy_leaf_ko<const LK: u8, const OUT: u8>(
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        kernel_copy_leaf::<LK, OUT>(leaf, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_copy_leaf(leaf: LeafRaw, dst: OutRaw, len: usize) {
        leaf_out!(leaf.kind, dst.kind, run_copy_leaf_ko ; leaf, dst, len);
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_pass_avx(
        pass: &FusedPass,
        base: *mut f64,
        leaves: &[LeafRaw],
        len: usize,
        out: OutRaw,
    ) {
        let slot = |s: usize| -> *mut f64 { base.add(s * FUSED_TILE) };
        let slot_out = |s: usize| -> OutRaw {
            OutRaw {
                kind: OUT_SLOT,
                p64: slot(s),
                p32: std::ptr::null_mut(),
            }
        };
        let leaf_raw = |o: LeafOperand| -> LeafRaw {
            match o {
                LeafOperand::Input(i) => leaves[i as usize],
                LeafOperand::Const(v) => LeafRaw::splat(v),
            }
        };
        match *pass {
            FusedPass::UnaryLeafToSlot { op, input, dst } => {
                run_unary_leaf(unary_tag(op), leaf_raw(input), slot_out(dst), len)
            }
            FusedPass::ScalarLeafToSlot { op, s, input, dst } => {
                run_scalar_leaf(scalar_tag(op), s, leaf_raw(input), slot_out(dst), len)
            }
            FusedPass::ClampLeafToSlot { lo, hi, input, dst } => {
                run_clamp_leaf(leaf_raw(input), lo, hi, slot_out(dst), len)
            }
            FusedPass::BinLeafLeafToSlot { op, lhs, rhs, dst } => run_bin_leaf_leaf(
                binary_tag(op),
                leaf_raw(lhs),
                leaf_raw(rhs),
                slot_out(dst),
                len,
            ),
            FusedPass::BinSlotLeaf { op, slot: s, rhs } => {
                run_bin_slot_leaf(binary_tag(op), slot(s), leaf_raw(rhs), slot_out(s), len)
            }
            FusedPass::BinLeafSlot { op, lhs, slot: s } => {
                run_bin_leaf_slot(binary_tag(op), leaf_raw(lhs), slot(s), slot_out(s), len)
            }
            FusedPass::BinSlotSlot { op, dst, lhs, rhs } => {
                run_bin_slot_slot(binary_tag(op), slot(lhs), slot(rhs), slot_out(dst), len)
            }
            FusedPass::UnarySlot { op, slot: s } => {
                run_unary_slot(unary_tag(op), slot(s), slot_out(s), len)
            }
            FusedPass::ScalarSlot { op, s: k, slot: sl } => {
                run_scalar_slot(scalar_tag(op), k, slot(sl), slot_out(sl), len)
            }
            FusedPass::ClampSlot { lo, hi, slot: sl } => {
                run_clamp_slot(lo, hi, slot(sl), slot_out(sl), len)
            }
            FusedPass::CopyLeafToOut { input } => run_copy_leaf(leaf_raw(input), out, len),
            FusedPass::UnaryLeafToOut { op, input } => {
                run_unary_leaf(unary_tag(op), leaf_raw(input), out, len)
            }
            FusedPass::ScalarLeafToOut { op, s, input } => {
                run_scalar_leaf(scalar_tag(op), s, leaf_raw(input), out, len)
            }
            FusedPass::ClampLeafToOut { lo, hi, input } => {
                run_clamp_leaf(leaf_raw(input), lo, hi, out, len)
            }
            FusedPass::BinLeafLeafToOut { op, lhs, rhs } => {
                run_bin_leaf_leaf(binary_tag(op), leaf_raw(lhs), leaf_raw(rhs), out, len)
            }
            FusedPass::BinSlotLeafToOut { op, lhs, rhs } => {
                run_bin_slot_leaf(binary_tag(op), slot(lhs), leaf_raw(rhs), out, len)
            }
            FusedPass::BinLeafSlotToOut { op, lhs, rhs } => {
                run_bin_leaf_slot(binary_tag(op), leaf_raw(lhs), slot(rhs), out, len)
            }
            FusedPass::BinSlotSlotToOut { op, lhs, rhs } => {
                run_bin_slot_slot(binary_tag(op), slot(lhs), slot(rhs), out, len)
            }
            FusedPass::UnarySlotToOut { op, slot: s } => {
                run_unary_slot(unary_tag(op), slot(s), out, len)
            }
            FusedPass::ScalarSlotToOut { op, s: k, slot: sl } => {
                run_scalar_slot(scalar_tag(op), k, slot(sl), out, len)
            }
            FusedPass::ClampSlotToOut { lo, hi, slot: sl } => {
                run_clamp_slot(lo, hi, slot(sl), out, len)
            }
        }
    }

    // ------------------------------------------------------------------
    // Leaf resolution and tile loop.
    // ------------------------------------------------------------------

    fn gcd_usize(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    /// Tile length such that every periodic leaf with period <= `FUSED_TILE`
    /// has its tiles start at a multiple of its period and fit inside one
    /// period; those leaves are then borrowed contiguously with no copy.
    fn choose_tile_len(access: &[LeafAccess]) -> usize {
        let mut g = 0usize;
        for a in access {
            if let LeafAccess::Periodic(p) = *a {
                if p == 0 {
                    return FUSED_TILE;
                }
                if p <= FUSED_TILE {
                    g = gcd_usize(g, p);
                }
            }
        }
        if g >= 64 {
            g
        } else {
            FUSED_TILE
        }
    }

    /// Resolve one leaf for the tile at `flat` of length `len`.  `buf` is a
    /// dedicated scratch slot (length `len`) owned by this input for the
    /// current tile and is only written when a periodic leaf wraps.
    unsafe fn resolve_leaf(
        leaf: &FusedLeaf<'_>,
        access: &LeafAccess,
        flat: usize,
        len: usize,
        buf: *mut f64,
    ) -> LeafRaw {
        let f64_raw = |p: *const f64| LeafRaw {
            kind: K_F64,
            p64: p,
            p32: std::ptr::null(),
            splat: 0.0,
        };
        let f32_raw = |p: *const f32| LeafRaw {
            kind: K_F32,
            p64: std::ptr::null(),
            p32: p,
            splat: 0.0,
        };
        match access {
            LeafAccess::Direct => match leaf {
                FusedLeaf::F64(s) => f64_raw(s.as_ptr().add(flat)),
                FusedLeaf::F32(s) => f32_raw(s.as_ptr().add(flat)),
                FusedLeaf::Owned(v) => f64_raw(v.as_ptr().add(flat)),
                FusedLeaf::Scalar(v) => LeafRaw::splat(*v),
            },
            LeafAccess::Scalar => LeafRaw::splat(leaf.scalar_at(0)),
            LeafAccess::Periodic(period) => {
                let off = flat % *period;
                if off + len <= *period {
                    match leaf {
                        FusedLeaf::F64(s) => f64_raw(s.as_ptr().add(off)),
                        FusedLeaf::F32(s) => f32_raw(s.as_ptr().add(off)),
                        FusedLeaf::Owned(v) => f64_raw(v.as_ptr().add(off)),
                        FusedLeaf::Scalar(v) => LeafRaw::splat(*v),
                    }
                } else {
                    let dst = std::slice::from_raw_parts_mut(buf, len);
                    leaf.load_periodic(*period, flat, dst);
                    f64_raw(buf)
                }
            }
            LeafAccess::Strided(_) => {
                unreachable!("strided leaves are not admitted to the tiled evaluator")
            }
        }
    }

    /// Returns `None` when the host lacks AVX, the expression has no pass
    /// program, the output dtype is not F32/F64, the tensor has fewer than
    /// four elements or the scratch footprint would exceed the safety cap
    /// (caller keeps the tiled slice-kernel fallback).
    pub(super) fn try_eval_tiled(
        program: &TiledFusedProgram,
        leaves: &[FusedLeaf<'_>],
        access: &[LeafAccess],
        out_shape: &[usize],
        out_dtype: DType,
    ) -> Option<Result<Tensor>> {
        let passes = program.passes.as_ref()?;
        if !matches!(out_dtype, DType::F32 | DType::F64) || !std::is_x86_feature_detected!("avx") {
            return None;
        }
        let n: usize = out_shape.iter().product();
        if n < 4 {
            return None;
        }
        let slot_count = passes.max_slots.max(program.nslots);
        let need_slots = slot_count + leaves.len();
        if need_slots > 256 {
            return None;
        }
        // SAFETY: AVX support was detected above; `eval_tiled_avx` bounds
        // every pointer access by the tile length and the output length.
        Some(unsafe {
            eval_tiled_avx(
                passes, leaves, access, out_shape, out_dtype, n, slot_count, need_slots,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx")]
    unsafe fn eval_tiled_avx(
        passes: &FusedPassProgram,
        leaves: &[FusedLeaf<'_>],
        access: &[LeafAccess],
        out_shape: &[usize],
        out_dtype: DType,
        n: usize,
        slot_count: usize,
        need_slots: usize,
    ) -> Result<Tensor> {
        let tile = choose_tile_len(access);
        let mut scratch = take_fused_scratch(need_slots * FUSED_TILE);
        let base = scratch.as_mut_ptr();
        let mut raw_leaves: Vec<LeafRaw> = vec![LeafRaw::splat(0.0); leaves.len()];

        // Resolve all leaves for one tile and run every pass over it.
        macro_rules! run_tiles {
            ($out_ptr:expr, $out_ty:ty, $out_kind:expr) => {{
                let out_base: *mut $out_ty = $out_ptr;
                let mut flat = 0usize;
                while flat < n {
                    let len = (n - flat).min(tile);
                    debug_assert!(len <= FUSED_TILE);
                    for (i, leaf) in leaves.iter().enumerate() {
                        let buf = base.add((slot_count + i) * FUSED_TILE);
                        raw_leaves[i] = resolve_leaf(leaf, &access[i], flat, len, buf);
                    }
                    let out_raw = OutRaw {
                        kind: $out_kind,
                        p64: if $out_kind == OUT_F64 {
                            out_base.add(flat) as *mut f64
                        } else {
                            std::ptr::null_mut()
                        },
                        p32: if $out_kind == OUT_F32 {
                            out_base.add(flat) as *mut f32
                        } else {
                            std::ptr::null_mut()
                        },
                    };
                    for pass in &passes.passes {
                        run_pass_avx(pass, base, &raw_leaves, len, out_raw);
                    }
                    flat += len;
                }
            }};
        }

        let result = match out_dtype {
            DType::F32 => {
                // SAFETY: the tile loop writes every element of the
                // contiguous output before the tensor is returned.
                let mut out = Tensor::uninit_f32(out_shape);
                {
                    let dst = out.as_f32_slice_mut().expect("contiguous F32 output");
                    run_tiles!(dst.as_mut_ptr(), f32, OUT_F32);
                }
                Ok(out)
            }
            DType::F64 => {
                // SAFETY: the tile loop writes every element of the
                // contiguous output before the tensor is returned.
                let mut out = Tensor::uninit_f64(out_shape);
                {
                    let dst = out.as_f64_slice_mut().expect("contiguous F64 output");
                    run_tiles!(dst.as_mut_ptr(), f64, OUT_F64);
                }
                Ok(out)
            }
            _ => unreachable!("try_eval_tiled only admits F32/F64 outputs"),
        };
        release_fused_scratch(scratch);
        result
    }
}

fn eval_fused_tiled_slots(
    program: &TiledFusedProgram,
    leaves: &[FusedLeaf<'_>],
    access: &[LeafAccess],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    #[cfg(target_arch = "x86_64")]
    if let Some(result) = fused_avx::try_eval_tiled(program, leaves, access, out_shape, out_dtype) {
        return result;
    }
    let n: usize = out_shape.iter().product();
    let need = program.nslots * FUSED_TILE;
    let mut scratch = take_fused_scratch(need);
    let ops = &program.ops;
    let result_slot = program.result_slot;
    let mut flat = 0usize;

    let result = match out_dtype {
        DType::F64 => {
            // SAFETY: the loop below writes every element of the contiguous
            // output before the tensor is returned.
            let mut out = unsafe { Tensor::uninit_f64(out_shape) };
            {
                let dst = out.as_f64_slice_mut().expect("contiguous F64 output");
                while flat < n {
                    let len = (n - flat).min(FUSED_TILE);
                    run_fused_vec_tile(ops, leaves, access, flat, len, &mut scratch[..need]);
                    let res = &scratch[result_slot * FUSED_TILE..result_slot * FUSED_TILE + len];
                    dst[flat..flat + len].copy_from_slice(res);
                    flat += len;
                }
            }
            Ok(out)
        }
        DType::F32 => {
            // SAFETY: the loop below writes every element of the contiguous
            // output before the tensor is returned.
            let mut out = unsafe { Tensor::uninit_f32(out_shape) };
            {
                let dst = out.as_f32_slice_mut().expect("contiguous F32 output");
                while flat < n {
                    let len = (n - flat).min(FUSED_TILE);
                    run_fused_vec_tile(ops, leaves, access, flat, len, &mut scratch[..need]);
                    let res = &scratch[result_slot * FUSED_TILE..result_slot * FUSED_TILE + len];
                    vecmath::f64_to_f32(res, &mut dst[flat..flat + len]);
                    flat += len;
                }
            }
            Ok(out)
        }
        _ => {
            let mut wide = vec![0.0f64; n];
            while flat < n {
                let len = (n - flat).min(FUSED_TILE);
                run_fused_vec_tile(ops, leaves, access, flat, len, &mut scratch[..need]);
                let res = &scratch[result_slot * FUSED_TILE..result_slot * FUSED_TILE + len];
                wide[flat..flat + len].copy_from_slice(res);
                flat += len;
            }
            Tensor::from_slice_with_dtype(out_shape, &wide, out_dtype).map_err(terr)
        }
    };
    release_fused_scratch(scratch);
    result
}

/// Prepare one leaf descriptor per argument: contiguous F64/F32 storage is
/// borrowed, scalar broadcasts carry one value, trailing-block broadcasts keep
/// a periodic access pattern, and any other layout/dtype is converted once
/// into a logical-order F64 buffer.
fn prepare_fused_leaves<'a>(
    args: &[&'a Tensor],
    out_shape: &[usize],
) -> Result<(Vec<FusedLeaf<'a>>, Vec<LeafAccess>)> {
    let ndim = out_shape.len();
    let mut leaves: Vec<FusedLeaf<'a>> = Vec::with_capacity(args.len());
    let mut access: Vec<LeafAccess> = Vec::with_capacity(args.len());
    for t in args {
        if t.shape() == out_shape {
            access.push(LeafAccess::Direct);
            leaves.push(make_fused_leaf(t));
        } else if t.numel() == 1 {
            let v = if let Some(s) = t.as_f64_slice() {
                s[0]
            } else if let Some(s) = t.as_f32_slice() {
                s[0] as f64
            } else {
                t.to_vec_f64()[0]
            };
            access.push(LeafAccess::Scalar);
            leaves.push(FusedLeaf::Scalar(v));
        } else if let Some(period) = periodic_broadcast_period(t.shape(), out_shape) {
            access.push(LeafAccess::Periodic(period));
            leaves.push(make_fused_leaf(t));
        } else {
            if t.ndim() > ndim {
                return Err(UirError::runtime(format!(
                    "cannot broadcast input shape {:?} to output shape {:?}",
                    t.shape(),
                    out_shape
                )));
            }
            let lead = ndim - t.ndim();
            let in_strides = nyx_tensor::contiguous_strides(t.shape());
            let mut st = vec![0usize; ndim];
            for d in 0..t.ndim() {
                let od = lead + d;
                if t.shape()[d] == out_shape[od] {
                    st[od] = in_strides[d];
                } else if t.shape()[d] == 1 {
                    st[od] = 0;
                } else {
                    return Err(UirError::runtime(format!(
                        "cannot broadcast input shape {:?} to output shape {:?}",
                        t.shape(),
                        out_shape
                    )));
                }
            }
            access.push(LeafAccess::Strided(st));
            leaves.push(FusedLeaf::Owned(t.to_vec_f64()));
        }
    }
    Ok((leaves, access))
}

/// Execute a precompiled postfix tape over prepared leaves.  Used for strided
/// broadcasts or expressions with too many live slots for the tiled program.
fn eval_fused_tape_prepared(
    tape: &[FusedTapeOp],
    leaves: &[FusedLeaf<'_>],
    access: &[LeafAccess],
    out_shape: &[usize],
    out_dtype: DType,
    n: usize,
) -> Result<Tensor> {
    let ndim = out_shape.len();
    let all_direct = access.iter().all(|a| matches!(a, LeafAccess::Direct));
    let mut stack = [0.0f64; FUSED_STACK_MAX];
    if all_direct {
        if out_dtype == DType::F64 {
            // SAFETY: the loop below writes every element before returning.
            let mut out = unsafe { Tensor::uninit_f64(out_shape) };
            {
                let out_slice = out.as_f64_slice_mut().expect("contiguous F64 output");
                for (flat, slot) in out_slice.iter_mut().enumerate() {
                    *slot =
                        eval_fused_tape(tape, |i| leaves[i as usize].scalar_at(flat), &mut stack);
                }
            }
            return Ok(out);
        }
        let mut out = vec![0.0f64; n];
        for (flat, slot) in out.iter_mut().enumerate() {
            *slot = eval_fused_tape(tape, |i| leaves[i as usize].scalar_at(flat), &mut stack);
        }
        return Tensor::from_slice_with_dtype(out_shape, &out, out_dtype).map_err(terr);
    }

    let mut out = vec![0.0f64; n];
    let mut offsets = vec![0usize; leaves.len()];
    let mut idx = vec![0usize; ndim];
    for (flat, slot) in out.iter_mut().enumerate() {
        for (i, kind) in access.iter().enumerate() {
            offsets[i] = match kind {
                LeafAccess::Direct => flat,
                LeafAccess::Scalar => 0,
                LeafAccess::Periodic(period) => flat % period,
                LeafAccess::Strided(st) => {
                    let mut off = 0usize;
                    for d in 0..ndim {
                        off += idx[d] * st[d];
                    }
                    off
                }
            };
        }
        *slot = eval_fused_tape(
            tape,
            |i| leaves[i as usize].scalar_at(offsets[i as usize]),
            &mut stack,
        );
        for d in (0..ndim).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Tensor::from_slice_with_dtype(out_shape, &out, out_dtype).map_err(terr)
}

/// Evaluate a fused elementwise expression in one pass over the broadcast
/// output shape without materialising intermediates.
///
/// Every operation is evaluated in f64 and the result is rounded once to the
/// output dtype.  Contiguous F64 and F32 leaves are borrowed directly from
/// tensor storage (F32 is widened exactly while loading a tile, avoiding a
/// whole-tensor copy); scalar broadcasts carry a single value; other dtypes
/// or non-contiguous layouts are materialised once in logical order.  For
/// direct and scalar-broadcast inputs (the shapes admitted by the cost-aware
/// fusion pass) the expression runs through a tiled vector-slot evaluator
/// whose kernels are runtime-dispatched AVX1/SSE2 with scalar fallbacks and
/// share thread-local scratch between calls.  General strided broadcasts use
/// the postfix tape fallback.
pub fn eval_fused(
    expr: &ElemExpr,
    args: &[Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let refs: Vec<&Tensor> = args.iter().collect();
    eval_fused_refs(expr, &refs, out_shape, out_dtype)
}

/// Borrowed-input variant of [`eval_fused`] used by the interpreter and AIG
/// execution paths so tensor operands are not cloned just to call the kernel.
pub fn eval_fused_refs(
    expr: &ElemExpr,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let compiled = CompiledFusedExpr::compile(expr);
    eval_fused_compiled_refs(&compiled, args, out_shape, out_dtype)
}

/// Evaluate a precompiled fused expression, avoiding per-call expression
/// lowering on repeated graph/function executions.  Semantics and leaf
/// handling are identical to [`eval_fused_refs`].
pub fn eval_fused_compiled_refs(
    compiled: &CompiledFusedExpr,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let n: usize = out_shape.iter().product();
    if n == 0 {
        return Ok(Tensor::zeros(out_shape, out_dtype));
    }
    let (leaves, access) = prepare_fused_leaves(args, out_shape)?;
    let tiled_access = access.iter().all(|k| {
        matches!(
            k,
            LeafAccess::Direct | LeafAccess::Scalar | LeafAccess::Periodic(_)
        )
    });
    if tiled_access {
        if let Some(program) = &compiled.tiled {
            return eval_fused_tiled_slots(program, &leaves, &access, out_shape, out_dtype);
        }
    }
    if let Some(tape) = &compiled.tape {
        return eval_fused_tape_prepared(tape, &leaves, &access, out_shape, out_dtype, n);
    }
    match &compiled.tree {
        Some(expr) => eval_fused_tree(expr, args, out_shape, out_dtype),
        None => Err(UirError::runtime(
            "fused expression plan has no executable fallback",
        )),
    }
}

/// Recursive fallback for expressions whose postfix stack would exceed
/// `FUSED_STACK_MAX` (never produced by the optimizer's current cost model,
/// but kept so hand-built valid modules still execute).
fn eval_fused_tree(
    expr: &ElemExpr,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let n: usize = out_shape.iter().product();
    if n == 0 {
        return Ok(Tensor::zeros(out_shape, out_dtype));
    }
    let ndim = out_shape.len();
    // Validate broadcast compatibility before materialising any leaf buffers.
    for t in args {
        if t.shape() == out_shape || t.numel() == 1 {
            continue;
        }
        if t.ndim() > ndim {
            return Err(UirError::runtime(format!(
                "cannot broadcast input shape {:?} to output shape {:?}",
                t.shape(),
                out_shape
            )));
        }
        let lead = ndim - t.ndim();
        for d in 0..t.ndim() {
            let od = lead + d;
            if t.shape()[d] != out_shape[od] && t.shape()[d] != 1 {
                return Err(UirError::runtime(format!(
                    "cannot broadcast input shape {:?} to output shape {:?}",
                    t.shape(),
                    out_shape
                )));
            }
        }
    }
    let bufs: Vec<Vec<f64>> = args.iter().map(|t| t.to_vec_f64()).collect();
    enum Access {
        Direct,
        Scalar,
        Strided(Vec<usize>),
    }
    let mut access = Vec::with_capacity(args.len());
    for t in args {
        if t.shape() == out_shape {
            access.push(Access::Direct);
        } else if t.numel() == 1 {
            access.push(Access::Scalar);
        } else {
            let lead = ndim - t.ndim();
            let in_strides = nyx_tensor::contiguous_strides(t.shape());
            let mut st = vec![0usize; ndim];
            for d in 0..t.ndim() {
                let od = lead + d;
                st[od] = if t.shape()[d] == out_shape[od] {
                    in_strides[d]
                } else {
                    0
                };
            }
            access.push(Access::Strided(st));
        }
    }
    let all_direct = access.iter().all(|a| matches!(a, Access::Direct));
    let mut out = vec![0.0f64; n];
    let mut offsets = vec![0usize; args.len()];
    let mut idx = vec![0usize; ndim];
    for (flat, slot) in out.iter_mut().enumerate() {
        if all_direct {
            for o in offsets.iter_mut() {
                *o = flat;
            }
        } else {
            for (i, a) in access.iter().enumerate() {
                offsets[i] = match a {
                    Access::Direct => flat,
                    Access::Scalar => 0,
                    Access::Strided(st) => {
                        let mut off = 0usize;
                        for d in 0..ndim {
                            off += idx[d] * st[d];
                        }
                        off
                    }
                };
            }
        }
        *slot = expr.eval(&bufs, &offsets);
        if !all_direct {
            for d in (0..ndim).rev() {
                idx[d] += 1;
                if idx[d] < out_shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    }
    Tensor::from_slice_with_dtype(out_shape, &out, out_dtype).map_err(terr)
}

/// Apply a single non-constant tensor instruction to already materialised
/// inputs, checking the declared result shape/dtype.  Operands are borrowed so
/// callers holding tensors in an interpreter environment do not need to clone
/// `Tensor` structs (shape/strides `Vec`s) on every instruction.
pub fn execute_tensor_inst(
    inst: &Inst,
    args: &[&Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let out = match inst {
        Inst::Splat { .. } => return Err(UirError::runtime("Splat is not a materialised kernel")),
        Inst::MakeTensor { .. } => {
            return Err(UirError::runtime("MakeTensor is not a materialised kernel"))
        }
        Inst::TensorConst(_) => return Ok(args[0].clone()),
        Inst::TensorToScalar { .. } => {
            return Err(UirError::runtime("TensorToScalar is not a tensor kernel"))
        }
        Inst::TensorBin { op, .. } => eval_tensor_bin(*op, args[0], args[1])?,
        Inst::TensorUnary { op, .. } => eval_tensor_unary(*op, args[0])?,
        Inst::TensorScalar { op, scalar, .. } => eval_tensor_scalar(*op, args[0], *scalar)?,
        Inst::Clamp { min, max, .. } => eval_clamp(args[0], *min, *max)?,
        Inst::FusedElementwise { expr, .. } => eval_fused_refs(expr, args, out_shape, out_dtype)?,
        Inst::MatMul { .. } => eval_matmul(args[0], args[1])?,
        Inst::Reshape { shape, .. } => args[0].reshape(shape).map_err(terr)?,
        Inst::Transpose { dim0, dim1, .. } => args[0].transpose(*dim0, *dim1).map_err(terr)?,
        Inst::Permute { axes, .. } => args[0].permute(axes).map_err(terr)?,
        Inst::Flatten { .. } => {
            let n: usize = args[0].shape().iter().product();
            args[0].reshape(&[n]).map_err(terr)?
        }
        Inst::Broadcast { shape, .. } => args[0].broadcast_to(shape).map_err(terr)?,
        Inst::Concat { axis, .. } => {
            let owned: Vec<Tensor> = args.iter().map(|t| (*t).clone()).collect();
            eval_concat(&owned, *axis)?
        }
        Inst::Reduce {
            op, axis, keepdim, ..
        } => eval_reduce(*op, args[0], *axis, *keepdim, out_shape, out_dtype)?,
        Inst::Softmax { axis, .. } => eval_softmax(args[0], *axis)?,
        Inst::LogSoftmax { axis, .. } => eval_log_softmax(args[0], *axis)?,
        Inst::LayerNorm {
            normalized_shape,
            eps,
            weight,
            bias,
            ..
        } => {
            let w = if weight.is_some() {
                Some(args[1])
            } else {
                None
            };
            let b = if bias.is_some() {
                Some(args[if weight.is_some() { 2 } else { 1 }])
            } else {
                None
            };
            eval_layer_norm(args[0], normalized_shape, w, b, *eps)?
        }
        Inst::RmsNorm {
            normalized_shape,
            eps,
            weight,
            ..
        } => {
            let w = if weight.is_some() {
                Some(args[1])
            } else {
                None
            };
            eval_rms_norm(args[0], normalized_shape, w, *eps)?
        }
        Inst::Embedding { .. } => eval_embedding(args[0], args[1])?,
        Inst::TensorCast { dtype, .. } => args[0].cast(*dtype),
        Inst::Quantize { dtype, quant, .. } => quantize_tensor(args[0], *dtype, quant)?,
        Inst::Dequantize { dtype, .. } => dequantize_tensor(args[0], *dtype)?,
        Inst::DeviceTransfer { to, .. } => {
            if *to != UDevice::Cpu {
                return Err(UirError::unsupported(format!(
                    "UIR interpreter can only materialise CPU tensors; transfer to {} requires a device backend",
                    to
                )));
            }
            args[0].to_device(nyx_tensor::Device::Cpu).map_err(terr)?
        }
        _ => return Err(UirError::runtime("not a tensor instruction")),
    };
    check_out(out, out_shape, out_dtype)
}

fn quant_params(dtype: DType, quant: &QuantSpec) -> Result<(f64, i64, i64)> {
    let (qmin, qmax) = match dtype {
        DType::I8 => (-128i64, 127i64),
        DType::U8 => (0, 255),
        DType::I16 => (-32768, 32767),
        DType::I32 => (-2147483648, 2147483647),
        other => {
            return Err(UirError::unsupported(format!(
                "quantisation to {} is not implemented",
                other
            )))
        }
    };
    Ok((quant.scale, qmin, qmax))
}

pub fn quantize_tensor(source: &Tensor, dtype: DType, quant: &QuantSpec) -> Result<Tensor> {
    let (scale, qmin, qmax) = quant_params(dtype, quant)?;
    let floats = source.to_vec_f64();
    let values: Vec<f64> = floats
        .iter()
        .map(|x| {
            let q = (x / scale).round() as i64 + quant.zero_point as i64;
            q.clamp(qmin, qmax) as f64
        })
        .collect();
    Tensor::from_slice_with_dtype(source.shape(), &values, dtype).map_err(terr)
}

pub fn dequantize_tensor(source: &Tensor, dtype: DType) -> Result<Tensor> {
    let floats = source.to_vec_f64();
    Tensor::from_slice_with_dtype(source.shape(), &floats, dtype).map_err(terr)
}

/// Dequantize using the static quantisation spec attached to the operand type.
pub fn dequantize_with_spec(source: &Tensor, spec: &QuantSpec, dtype: DType) -> Result<Tensor> {
    let floats: Vec<f64> = source
        .to_vec_f64()
        .iter()
        .map(|q| (q - spec.zero_point as f64) * spec.scale)
        .collect();
    Tensor::from_slice_with_dtype(source.shape(), &floats, dtype).map_err(terr)
}
