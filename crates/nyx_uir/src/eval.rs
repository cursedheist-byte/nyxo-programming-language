//! Reference semantics for UIR instructions.
//!
//! Scalar `Int` arithmetic is 64-bit two's-complement wrapping; division and
//! modulo by zero, negative exponents, out-of-range shifts and invalid casts
//! trap at runtime.  Tensor kernels delegate to `nyx_tensor` so the unified
//! IR has exactly the same numerical behaviour as hand-written tensor code.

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
#[derive(Clone, Copy)]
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
/// every tape instruction runs branch-free over a tight slice loop.
const FUSED_TILE: usize = 256;
const FUSED_SLOTS_MAX: usize = 64;

/// Vector-slot instruction: each op reads/writes tile-sized slices in a small
/// scratch buffer.  `Bin` writes back to slot `a` (which is always distinct
/// from `b` because the postfix stack allocates one slot per stack depth).
#[derive(Clone, Copy)]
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

#[inline]
fn unary_in_place(op: TensorUnaryOp, s: &mut [f64]) {
    match op {
        TensorUnaryOp::Neg => s.iter_mut().for_each(|x| *x = -*x),
        TensorUnaryOp::Abs => s.iter_mut().for_each(|x| *x = x.abs()),
        TensorUnaryOp::Sqrt => s.iter_mut().for_each(|x| *x = x.sqrt()),
        TensorUnaryOp::Exp => s.iter_mut().for_each(|x| *x = x.exp()),
        TensorUnaryOp::Log => s.iter_mut().for_each(|x| *x = x.ln()),
        TensorUnaryOp::Tanh => s.iter_mut().for_each(|x| *x = x.tanh()),
        TensorUnaryOp::Sigmoid => s.iter_mut().for_each(|x| *x = stable_sigmoid(*x)),
        TensorUnaryOp::Relu => s.iter_mut().for_each(|x| {
            if *x <= 0.0 {
                *x = 0.0;
            }
        }),
        TensorUnaryOp::Gelu => s.iter_mut().for_each(|x| {
            *x = 0.5 * *x * (1.0 + nyx_tensor::erf_approx(*x / std::f64::consts::SQRT_2))
        }),
        TensorUnaryOp::Silu => s.iter_mut().for_each(|x| *x = *x * stable_sigmoid(*x)),
    }
}

#[inline]
fn scalar_in_place(op: TensorScalarOp, scalar: f64, s: &mut [f64]) {
    match op {
        TensorScalarOp::Add => s.iter_mut().for_each(|x| *x += scalar),
        TensorScalarOp::Sub => s.iter_mut().for_each(|x| *x -= scalar),
        TensorScalarOp::Mul => s.iter_mut().for_each(|x| *x *= scalar),
        TensorScalarOp::Div => s.iter_mut().for_each(|x| *x /= scalar),
        TensorScalarOp::Pow => s.iter_mut().for_each(|x| *x = x.powf(scalar)),
    }
}

#[inline]
fn bin_into(op: TensorBinOp, dst: &mut [f64], rhs: &[f64]) {
    match op {
        TensorBinOp::Add => dst.iter_mut().zip(rhs.iter()).for_each(|(a, b)| *a += *b),
        TensorBinOp::Sub => dst.iter_mut().zip(rhs.iter()).for_each(|(a, b)| *a -= *b),
        TensorBinOp::Mul => dst.iter_mut().zip(rhs.iter()).for_each(|(a, b)| *a *= *b),
        TensorBinOp::Div => dst.iter_mut().zip(rhs.iter()).for_each(|(a, b)| *a /= *b),
        TensorBinOp::Pow => dst
            .iter_mut()
            .zip(rhs.iter())
            .for_each(|(a, b)| *a = a.powf(*b)),
        TensorBinOp::Max => dst
            .iter_mut()
            .zip(rhs.iter())
            .for_each(|(a, b)| *a = a.max(*b)),
        TensorBinOp::Min => dst
            .iter_mut()
            .zip(rhs.iter())
            .for_each(|(a, b)| *a = a.min(*b)),
    }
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

#[allow(clippy::too_many_arguments)]
fn eval_fused_tiled_slots(
    ops: &[VecOp],
    result_slot: usize,
    nslots: usize,
    slices: &[&[f64]],
    access: &[u8],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let n: usize = out_shape.iter().product();
    let mut scratch = vec![0.0f64; nslots * FUSED_TILE];
    if out_dtype == DType::F64 {
        let mut out = Tensor::zeros(out_shape, DType::F64);
        let out_slice = out.as_f64_slice_mut().expect("contiguous F64 output");
        let mut flat = 0usize;
        while flat < n {
            let len = (n - flat).min(FUSED_TILE);
            for op in ops {
                match *op {
                    VecOp::Input { input, dst } => {
                        let d = &mut scratch[dst * FUSED_TILE..dst * FUSED_TILE + len];
                        let src = slices[input as usize];
                        if access[input as usize] == 0 {
                            d.copy_from_slice(&src[flat..flat + len]);
                        } else {
                            d.fill(src[0]);
                        }
                    }
                    VecOp::Const { value, dst } => {
                        scratch[dst * FUSED_TILE..dst * FUSED_TILE + len].fill(value);
                    }
                    VecOp::Unary { op, slot } => {
                        unary_in_place(
                            op,
                            &mut scratch[slot * FUSED_TILE..slot * FUSED_TILE + len],
                        );
                    }
                    VecOp::Scalar { op, s, slot } => {
                        scalar_in_place(
                            op,
                            s,
                            &mut scratch[slot * FUSED_TILE..slot * FUSED_TILE + len],
                        );
                    }
                    VecOp::Clamp { lo, hi, slot } => {
                        for x in &mut scratch[slot * FUSED_TILE..slot * FUSED_TILE + len] {
                            *x = x.max(lo).min(hi);
                        }
                    }
                    VecOp::Bin { op, a, b } => {
                        let (dst, rhs) = split_two_slots(&mut scratch, a, b, len);
                        bin_into(op, dst, rhs);
                    }
                }
            }
            out_slice[flat..flat + len].copy_from_slice(
                &scratch[result_slot * FUSED_TILE..result_slot * FUSED_TILE + len],
            );
            flat += len;
        }
        return Ok(out);
    }

    let mut out = vec![0.0f64; n];
    let mut flat = 0usize;
    while flat < n {
        let len = (n - flat).min(FUSED_TILE);
        for op in ops {
            match *op {
                VecOp::Input { input, dst } => {
                    let d = &mut scratch[dst * FUSED_TILE..dst * FUSED_TILE + len];
                    let src = slices[input as usize];
                    if access[input as usize] == 0 {
                        d.copy_from_slice(&src[flat..flat + len]);
                    } else {
                        d.fill(src[0]);
                    }
                }
                VecOp::Const { value, dst } => {
                    scratch[dst * FUSED_TILE..dst * FUSED_TILE + len].fill(value);
                }
                VecOp::Unary { op, slot } => {
                    unary_in_place(op, &mut scratch[slot * FUSED_TILE..slot * FUSED_TILE + len]);
                }
                VecOp::Scalar { op, s, slot } => {
                    scalar_in_place(
                        op,
                        s,
                        &mut scratch[slot * FUSED_TILE..slot * FUSED_TILE + len],
                    );
                }
                VecOp::Clamp { lo, hi, slot } => {
                    for x in &mut scratch[slot * FUSED_TILE..slot * FUSED_TILE + len] {
                        *x = x.max(lo).min(hi);
                    }
                }
                VecOp::Bin { op, a, b } => {
                    let (dst, rhs) = split_two_slots(&mut scratch, a, b, len);
                    bin_into(op, dst, rhs);
                }
            }
        }
        out[flat..flat + len]
            .copy_from_slice(&scratch[result_slot * FUSED_TILE..result_slot * FUSED_TILE + len]);
        flat += len;
    }
    Tensor::from_slice_with_dtype(out_shape, &out, out_dtype).map_err(terr)
}

/// Evaluate a fused elementwise expression in one pass over the broadcast
/// output shape without materialising intermediates.
///
/// F64 inputs are borrowed directly from tensor storage (no per-call f64
/// copy); non-F64 or non-contiguous leaves are materialised once.  For direct
/// and scalar-broadcast inputs (the shapes admitted by the cost-aware fusion
/// pass) the expression runs through a tiled vector-slot evaluator so each
/// instruction executes a branch-free slice loop over a cache-resident tile.
/// General strided broadcasts use the postfix tape fallback.
pub fn eval_fused(
    expr: &ElemExpr,
    args: &[Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let n: usize = out_shape.iter().product();
    if n == 0 {
        return Ok(Tensor::zeros(out_shape, out_dtype));
    }
    let ndim = out_shape.len();

    // Inputs already backed by contiguous F64 are borrowed in place.  Others
    // are materialised once into an owned F64 tensor.
    let mut owned: Vec<Option<Tensor>> = Vec::with_capacity(args.len());
    for t in args {
        if t.as_f64_slice().is_some() {
            owned.push(None);
        } else {
            let v = t.to_vec_f64();
            let c = Tensor::from_slice_with_dtype(t.shape(), &v, DType::F64).map_err(terr)?;
            owned.push(Some(c));
        }
    }
    let slices: Vec<&[f64]> = args
        .iter()
        .zip(owned.iter())
        .map(|(orig, own)| match own {
            Some(c) => c.as_f64_slice().expect("materialised F64 tensor"),
            None => orig.as_f64_slice().expect("borrowed F64 tensor"),
        })
        .collect();

    let mut access = Vec::with_capacity(args.len());
    let mut strided: Vec<Option<Vec<usize>>> = Vec::with_capacity(args.len());
    for t in args {
        if t.shape() == out_shape {
            access.push(0u8); // direct
            strided.push(None);
        } else if t.numel() == 1 {
            access.push(1u8); // scalar
            strided.push(None);
        } else {
            let lead = ndim.saturating_sub(t.ndim());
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
            access.push(2u8); // broadcast/strided
            strided.push(Some(st));
        }
    }

    // Fast path: direct or scalar-broadcast leaves run through the tiled
    // vector-slot evaluator (one branch-free loop per instruction).
    if access.iter().all(|&k| k <= 1) {
        let mut vops: Vec<VecOp> = Vec::with_capacity(expr.op_count() + 2);
        let mut vstack: Vec<usize> = Vec::with_capacity(8);
        let mut next_slot = 0usize;
        if compile_vec_ops(expr, &mut vops, &mut vstack, &mut next_slot) && vstack.len() == 1 {
            return eval_fused_tiled_slots(
                &vops, vstack[0], next_slot, &slices, &access, out_shape, out_dtype,
            );
        }
    }

    let mut tape = Vec::with_capacity(expr.op_count() * 2 + 1);
    let mut depth = 0usize;
    let mut max_depth = 0usize;
    if !compile_fused_tape(expr, &mut tape, &mut depth, &mut max_depth) {
        return eval_fused_tree(expr, args, out_shape, out_dtype);
    }

    let all_direct = access.iter().all(|&a| a == 0);
    let mut stack = [0.0f64; FUSED_STACK_MAX];
    if all_direct {
        if out_dtype == DType::F64 {
            let mut out = Tensor::zeros(out_shape, DType::F64);
            let out_slice = out.as_f64_slice_mut().expect("contiguous F64 output");
            for (flat, slot) in out_slice.iter_mut().enumerate() {
                *slot = eval_fused_tape(&tape, |i| slices[i as usize][flat], &mut stack);
            }
            return Ok(out);
        }
        let mut out = vec![0.0f64; n];
        for (flat, slot) in out.iter_mut().enumerate() {
            *slot = eval_fused_tape(&tape, |i| slices[i as usize][flat], &mut stack);
        }
        return Tensor::from_slice_with_dtype(out_shape, &out, out_dtype).map_err(terr);
    }

    let mut out = vec![0.0f64; n];
    let mut offsets = vec![0usize; args.len()];
    let mut idx = vec![0usize; ndim];
    for (flat, slot) in out.iter_mut().enumerate() {
        for (i, &kind) in access.iter().enumerate() {
            offsets[i] = match kind {
                0 => flat,
                1 => 0,
                _ => {
                    let st = strided[i].as_ref().expect("strided access shape");
                    let mut off = 0usize;
                    for d in 0..ndim {
                        off += idx[d] * st[d];
                    }
                    off
                }
            };
        }
        *slot = eval_fused_tape(
            &tape,
            |i| slices[i as usize][offsets[i as usize]],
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

/// Recursive fallback for expressions whose postfix stack would exceed
/// `FUSED_STACK_MAX` (never produced by the optimizer's current cost model,
/// but kept so hand-built valid modules still execute).
fn eval_fused_tree(
    expr: &ElemExpr,
    args: &[Tensor],
    out_shape: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    let n: usize = out_shape.iter().product();
    if n == 0 {
        return Ok(Tensor::zeros(out_shape, out_dtype));
    }
    let ndim = out_shape.len();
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
            let lead = ndim.saturating_sub(t.ndim());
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
/// inputs, checking the declared result shape/dtype.
pub fn execute_tensor_inst(
    inst: &Inst,
    args: &[Tensor],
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
        Inst::TensorBin { op, .. } => eval_tensor_bin(*op, &args[0], &args[1])?,
        Inst::TensorUnary { op, .. } => eval_tensor_unary(*op, &args[0])?,
        Inst::TensorScalar { op, scalar, .. } => eval_tensor_scalar(*op, &args[0], *scalar)?,
        Inst::Clamp { min, max, .. } => eval_clamp(&args[0], *min, *max)?,
        Inst::FusedElementwise { expr, .. } => eval_fused(expr, args, out_shape, out_dtype)?,
        Inst::MatMul { .. } => eval_matmul(&args[0], &args[1])?,
        Inst::Reshape { shape, .. } => args[0].reshape(shape).map_err(terr)?,
        Inst::Transpose { dim0, dim1, .. } => args[0].transpose(*dim0, *dim1).map_err(terr)?,
        Inst::Permute { axes, .. } => args[0].permute(axes).map_err(terr)?,
        Inst::Flatten { .. } => {
            let n: usize = args[0].shape().iter().product();
            args[0].reshape(&[n]).map_err(terr)?
        }
        Inst::Broadcast { shape, .. } => args[0].broadcast_to(shape).map_err(terr)?,
        Inst::Concat { axis, .. } => eval_concat(args, *axis)?,
        Inst::Reduce {
            op, axis, keepdim, ..
        } => eval_reduce(*op, &args[0], *axis, *keepdim, out_shape, out_dtype)?,
        Inst::Softmax { axis, .. } => eval_softmax(&args[0], *axis)?,
        Inst::LogSoftmax { axis, .. } => eval_log_softmax(&args[0], *axis)?,
        Inst::LayerNorm {
            normalized_shape,
            eps,
            weight,
            bias,
            ..
        } => {
            let w = if weight.is_some() {
                Some(&args[1])
            } else {
                None
            };
            let b = if bias.is_some() {
                Some(&args[if weight.is_some() { 2 } else { 1 }])
            } else {
                None
            };
            eval_layer_norm(&args[0], normalized_shape, w, b, *eps)?
        }
        Inst::RmsNorm {
            normalized_shape,
            eps,
            weight,
            ..
        } => {
            let w = if weight.is_some() {
                Some(&args[1])
            } else {
                None
            };
            eval_rms_norm(&args[0], normalized_shape, w, *eps)?
        }
        Inst::Embedding { .. } => eval_embedding(&args[0], &args[1])?,
        Inst::TensorCast { dtype, .. } => args[0].cast(*dtype),
        Inst::Quantize { dtype, quant, .. } => quantize_tensor(&args[0], *dtype, quant)?,
        Inst::Dequantize { dtype, .. } => dequantize_tensor(&args[0], *dtype)?,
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
