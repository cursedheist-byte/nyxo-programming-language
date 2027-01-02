//! Reference semantics for UIR instructions.
//!
//! Scalar `Int` arithmetic is 64-bit two's-complement wrapping; division and
//! modulo by zero, negative exponents, out-of-range shifts and invalid casts
//! trap at runtime.  Tensor kernels delegate to `nyx_tensor` so the unified
//! IR has exactly the same numerical behaviour as hand-written tensor code.

use std::cell::RefCell;

use nyx_tensor::vecmath::{self, MathBinary, MathScalar, MathUnary};
use nyx_tensor::{
    clamp, concat, embedding, gelu, layer_norm, log_softmax, matmul, matmul_bias, matmul_bias_act,
    rms_norm, scalar_op, sigmoid, silu, softmax, softmax_scaled, tanh, DType, Tensor,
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

pub fn eval_matmul_bias(a: &Tensor, b: &Tensor, bias: &Tensor) -> Result<Tensor> {
    matmul_bias(a, b, bias).map_err(terr)
}

pub fn eval_matmul_bias_act(
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    act: TensorUnaryOp,
) -> Result<Tensor> {
    matmul_bias_act(a, b, bias, f32_cpu_unary(act)).map_err(terr)
}

pub fn eval_softmax(a: &Tensor, axis: usize) -> Result<Tensor> {
    softmax(a, axis as isize).map_err(terr)
}

pub fn eval_softmax_scaled(a: &Tensor, scale: f64, axis: usize) -> Result<Tensor> {
    softmax_scaled(a, scale, axis as isize).map_err(terr)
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
    /// Fused `Unary(Bin(lhs, rhs))` written directly to the output tensor in a
    /// single register pass (e.g. `Relu(Add(x, bias))`).
    BinLeafLeafUnaryToOut {
        bin: TensorBinOp,
        unary: TensorUnaryOp,
        lhs: LeafOperand,
        rhs: LeafOperand,
    },
    /// Fused `Scalar(Bin(lhs, rhs), s)` written directly to the output.
    BinLeafLeafScalarToOut {
        bin: TensorBinOp,
        scalar: TensorScalarOp,
        s: f64,
        lhs: LeafOperand,
        rhs: LeafOperand,
    },
    /// Fused `Clamp(Bin(lhs, rhs), lo, hi)` written directly to the output.
    BinLeafLeafClampToOut {
        bin: TensorBinOp,
        lhs: LeafOperand,
        rhs: LeafOperand,
        lo: f64,
        hi: f64,
    },
    /// Fused `second(first(input))` written directly to the output.
    UnaryLeafUnaryToOut {
        first: TensorUnaryOp,
        second: TensorUnaryOp,
        input: LeafOperand,
    },
    /// Fused `bin(slot, scalar(leaf, s))` written directly to the output.
    BinSlotScalarLeafToOut {
        bin: TensorBinOp,
        scalar: TensorScalarOp,
        s: f64,
        slot: usize,
        leaf: LeafOperand,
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
        let mut passes = c.passes;
        fuse_final_passes(&mut passes);
        Some(FusedPassProgram {
            passes,
            max_slots: c.next_slot,
        })
    }
}

/// Merge the last slot-producing pass with the root pass when the root
/// consumes exactly that slot.  The two fused variants evaluate the same f64
/// operations in the same lane order, only without materialising and
/// reloading the intermediate slot.
fn fuse_final_passes(passes: &mut Vec<FusedPass>) {
    let n = passes.len();
    if n < 2 {
        return;
    }
    let last = passes[n - 1];
    let prev = passes[n - 2];
    let fused = match (prev, last) {
        (
            FusedPass::BinLeafLeafToSlot { op, lhs, rhs, dst },
            FusedPass::UnarySlotToOut { op: uop, slot },
        ) if dst == slot => Some(FusedPass::BinLeafLeafUnaryToOut {
            bin: op,
            unary: uop,
            lhs,
            rhs,
        }),
        (
            FusedPass::BinLeafLeafToSlot { op, lhs, rhs, dst },
            FusedPass::ScalarSlotToOut { op: sop, s, slot },
        ) if dst == slot => Some(FusedPass::BinLeafLeafScalarToOut {
            bin: op,
            scalar: sop,
            s,
            lhs,
            rhs,
        }),
        (
            FusedPass::BinLeafLeafToSlot { op, lhs, rhs, dst },
            FusedPass::ClampSlotToOut { lo, hi, slot },
        ) if dst == slot => Some(FusedPass::BinLeafLeafClampToOut {
            bin: op,
            lhs,
            rhs,
            lo,
            hi,
        }),
        (
            FusedPass::UnaryLeafToSlot {
                op: first,
                input,
                dst,
            },
            FusedPass::UnarySlotToOut { op: second, slot },
        ) if dst == slot => Some(FusedPass::UnaryLeafUnaryToOut {
            first,
            second,
            input,
        }),
        (
            FusedPass::ScalarLeafToSlot {
                op: scalar,
                s,
                input,
                dst,
            },
            FusedPass::BinSlotSlotToOut { op: bin, lhs, rhs },
        ) if dst == rhs && dst != lhs => Some(FusedPass::BinSlotScalarLeafToOut {
            bin,
            scalar,
            s,
            slot: lhs,
            leaf: input,
        }),
        _ => None,
    };
    if let Some(p) = fused {
        passes.truncate(n - 2);
        passes.push(p);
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

/// One pass of the F32 fused-pass program.  The all-F32 path increments
/// operation-by-operation in f32 with the same per-op kernels as the unfused
/// `nyx_tensor` F32 operators, so fusion is bit-identical to the unfused F32
/// chain.  Every pass writes a fresh destination slot (or the output tensor)
/// and never overwrites an operand slot, so all kernels run out-of-place on
/// non-aliasing slices.
#[derive(Clone, Copy, Debug)]
enum F32Pass {
    UnaryLeafToSlot {
        op: TensorUnaryOp,
        input: u32,
        dst: usize,
    },
    ScalarLeafToSlot {
        op: TensorScalarOp,
        s: f32,
        input: u32,
        dst: usize,
    },
    ClampLeafToSlot {
        lo: f64,
        hi: f64,
        input: u32,
        dst: usize,
    },
    BinLeafLeafToSlot {
        op: TensorBinOp,
        lhs: u32,
        rhs: u32,
        dst: usize,
    },
    /// Fused `Unary(Bin(lhs, rhs))` written directly to the output tensor in a
    /// single pass (e.g. `Relu(Add(x, bias))`), with the intermediate kept in
    /// registers.
    BinLeafLeafUnaryToOut {
        bin: TensorBinOp,
        unary: TensorUnaryOp,
        lhs: u32,
        rhs: u32,
    },
    /// Fused `Scalar(Bin(lhs, rhs), s)` written directly to the output.
    BinLeafLeafScalarToOut {
        bin: TensorBinOp,
        scalar: TensorScalarOp,
        s: f32,
        lhs: u32,
        rhs: u32,
    },
    /// Fused `Clamp(Bin(lhs, rhs), lo, hi)` written directly to the output.
    BinLeafLeafClampToOut {
        bin: TensorBinOp,
        lhs: u32,
        rhs: u32,
        lo: f64,
        hi: f64,
    },
    /// Fused `second(first(input))` written directly to the output.
    UnaryLeafUnaryToOut {
        first: TensorUnaryOp,
        second: TensorUnaryOp,
        input: u32,
    },
    /// Fused `bin(slot, scalar(leaf, s))` written directly to the output.
    BinSlotScalarLeafToOut {
        bin: TensorBinOp,
        scalar: TensorScalarOp,
        s: f32,
        slot: usize,
        leaf: u32,
    },
    UnarySlotToSlot {
        op: TensorUnaryOp,
        src: usize,
        dst: usize,
    },
    ScalarSlotToSlot {
        op: TensorScalarOp,
        s: f32,
        src: usize,
        dst: usize,
    },
    ClampSlotToSlot {
        lo: f64,
        hi: f64,
        src: usize,
        dst: usize,
    },
    BinSlotLeafToSlot {
        op: TensorBinOp,
        lhs: usize,
        rhs: u32,
        dst: usize,
    },
    BinLeafSlotToSlot {
        op: TensorBinOp,
        lhs: u32,
        rhs: usize,
        dst: usize,
    },
    BinSlotSlotToSlot {
        op: TensorBinOp,
        lhs: usize,
        rhs: usize,
        dst: usize,
    },
    CopyLeafToOut {
        input: u32,
    },
    UnaryLeafToOut {
        op: TensorUnaryOp,
        input: u32,
    },
    ScalarLeafToOut {
        op: TensorScalarOp,
        s: f32,
        input: u32,
    },
    ClampLeafToOut {
        lo: f64,
        hi: f64,
        input: u32,
    },
    BinLeafLeafToOut {
        op: TensorBinOp,
        lhs: u32,
        rhs: u32,
    },
    UnarySlotToOut {
        op: TensorUnaryOp,
        src: usize,
    },
    ScalarSlotToOut {
        op: TensorScalarOp,
        s: f32,
        src: usize,
    },
    ClampSlotToOut {
        lo: f64,
        hi: f64,
        src: usize,
    },
    BinSlotLeafToOut {
        op: TensorBinOp,
        lhs: usize,
        rhs: u32,
    },
    BinLeafSlotToOut {
        op: TensorBinOp,
        lhs: u32,
        rhs: usize,
    },
    BinSlotSlotToOut {
        op: TensorBinOp,
        lhs: usize,
        rhs: usize,
    },
}

/// Maximum live slots in the compiled all-F32 pass program.  Expressions
/// whose shape needs more live slots (for example a long comb of
/// `(a*b) + ((a*b) + ...)` whose compiler allocates one extra slot per level)
/// use the tiled F32 tree fallback, which applies the same per-op kernels and
/// keeps the all-F32 bit-identical semantics.  The cap bounds tile scratch to
/// `(F32_SLOTS_MAX + leaves) * FUSED_TILE * 4` bytes.
const F32_SLOTS_MAX: usize = 256;

#[derive(Clone, Debug)]
struct F32PassProgram {
    passes: Vec<F32Pass>,
    max_slots: usize,
}

/// Result of compiling an expression for the all-F32 evaluator.
#[derive(Clone, Debug)]
enum F32Plan {
    /// Tiled SSA-style pass program.
    Program(F32PassProgram),
    /// The expression contains `ElemExpr::Const`, so it must use the f64
    /// single-rounding path.
    F64Only,
    /// The expression needs more than `F32_SLOTS_MAX` live slots; evaluate it
    /// tile by tile with the F32 tree fallback (same per-op F32 kernels).
    Tree(ElemExpr),
}

fn expr_contains_const(expr: &ElemExpr) -> bool {
    match expr {
        ElemExpr::Input(_) => false,
        ElemExpr::Const(_) => true,
        ElemExpr::Unary(_, a) | ElemExpr::Scalar(_, _, a) | ElemExpr::Clamp(a, _, _) => {
            expr_contains_const(a)
        }
        ElemExpr::Bin(_, a, b) => expr_contains_const(a) || expr_contains_const(b),
    }
}

impl F32PassProgram {
    /// Compile an expression containing no embedded F64 constants into
    /// SSA-style f32 passes.  A constant-bearing expression yields
    /// [`F32Plan::F64Only`] (it must use the f64 single-round semantics); an
    /// expression exceeding the slot cap yields [`F32Plan::Tree`].
    fn compile(expr: &ElemExpr) -> F32Plan {
        let mut c = F32PassCompiler {
            passes: Vec::new(),
            free: Vec::new(),
            next_slot: 0,
        };
        if !c.compile_root(expr) {
            return if expr_contains_const(expr) {
                F32Plan::F64Only
            } else {
                F32Plan::Tree(expr.clone())
            };
        }
        let mut passes = c.passes;
        fuse_final_f32_passes(&mut passes);
        F32Plan::Program(F32PassProgram {
            passes,
            max_slots: c.next_slot,
        })
    }
}

/// Merge a final slot-producing binary pass with a root unary pass consuming
/// exactly that slot (for example `Relu(Add(x, bias))`).  Both operations run
/// in one register pass with the same f32 rounding after the binary op and the
/// same per-op kernels as the unfused chain.  Binary ops outside the four
/// AVX1 arithmetic ops keep their general two-pass lowering.
fn fuse_final_f32_passes(passes: &mut Vec<F32Pass>) {
    let n = passes.len();
    if n < 2 {
        return;
    }
    let last = passes[n - 1];
    let prev = passes[n - 2];
    let fused = match (prev, last) {
        (
            F32Pass::BinLeafLeafToSlot { op, lhs, rhs, dst },
            F32Pass::UnarySlotToOut { op: uop, src },
        ) if dst == src
            && matches!(
                op,
                TensorBinOp::Add | TensorBinOp::Sub | TensorBinOp::Mul | TensorBinOp::Div
            ) =>
        {
            Some(F32Pass::BinLeafLeafUnaryToOut {
                bin: op,
                unary: uop,
                lhs,
                rhs,
            })
        }
        (
            F32Pass::BinLeafLeafToSlot { op, lhs, rhs, dst },
            F32Pass::ScalarSlotToOut { op: sop, s, src },
        ) if dst == src => Some(F32Pass::BinLeafLeafScalarToOut {
            bin: op,
            scalar: sop,
            s,
            lhs,
            rhs,
        }),
        (
            F32Pass::BinLeafLeafToSlot { op, lhs, rhs, dst },
            F32Pass::ClampSlotToOut { lo, hi, src },
        ) if dst == src => Some(F32Pass::BinLeafLeafClampToOut {
            bin: op,
            lhs,
            rhs,
            lo,
            hi,
        }),
        (
            F32Pass::UnaryLeafToSlot {
                op: first,
                input,
                dst,
            },
            F32Pass::UnarySlotToOut { op: second, src },
        ) if dst == src => Some(F32Pass::UnaryLeafUnaryToOut {
            first,
            second,
            input,
        }),
        (
            F32Pass::ScalarLeafToSlot {
                op: scalar,
                s,
                input,
                dst,
            },
            F32Pass::BinSlotSlotToOut { op: bin, lhs, rhs },
        ) if dst == rhs && dst != lhs => Some(F32Pass::BinSlotScalarLeafToOut {
            bin,
            scalar,
            s,
            slot: lhs,
            leaf: input,
        }),
        _ => None,
    };
    if let Some(p) = fused {
        passes.truncate(n - 2);
        passes.push(p);
    }
}

enum F32Operand {
    Leaf(u32),
    Slot(usize),
}

struct F32PassCompiler {
    passes: Vec<F32Pass>,
    free: Vec<usize>,
    next_slot: usize,
}

impl F32PassCompiler {
    fn alloc(&mut self) -> Option<usize> {
        if let Some(slot) = self.free.pop() {
            return Some(slot);
        }
        if self.next_slot >= F32_SLOTS_MAX {
            return None;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        Some(slot)
    }

    fn free(&mut self, slot: usize) {
        self.free.push(slot);
    }

    fn compile_operand(&mut self, expr: &ElemExpr) -> Option<F32Operand> {
        match expr {
            ElemExpr::Input(i) => Some(F32Operand::Leaf(*i)),
            ElemExpr::Const(_) => None,
            ElemExpr::Unary(op, a) => {
                let child = self.compile_operand(a)?;
                let dst = self.alloc()?;
                match child {
                    F32Operand::Leaf(input) => {
                        self.passes.push(F32Pass::UnaryLeafToSlot {
                            op: *op,
                            input,
                            dst,
                        });
                    }
                    F32Operand::Slot(src) => {
                        debug_assert_ne!(src, dst);
                        self.passes
                            .push(F32Pass::UnarySlotToSlot { op: *op, src, dst });
                        self.free(src);
                    }
                }
                Some(F32Operand::Slot(dst))
            }
            ElemExpr::Scalar(op, s, a) => {
                let child = self.compile_operand(a)?;
                let dst = self.alloc()?;
                let s = *s as f32;
                match child {
                    F32Operand::Leaf(input) => {
                        self.passes.push(F32Pass::ScalarLeafToSlot {
                            op: *op,
                            s,
                            input,
                            dst,
                        });
                    }
                    F32Operand::Slot(src) => {
                        debug_assert_ne!(src, dst);
                        self.passes.push(F32Pass::ScalarSlotToSlot {
                            op: *op,
                            s,
                            src,
                            dst,
                        });
                        self.free(src);
                    }
                }
                Some(F32Operand::Slot(dst))
            }
            ElemExpr::Clamp(a, lo, hi) => {
                let child = self.compile_operand(a)?;
                let dst = self.alloc()?;
                match child {
                    F32Operand::Leaf(input) => {
                        self.passes.push(F32Pass::ClampLeafToSlot {
                            lo: *lo,
                            hi: *hi,
                            input,
                            dst,
                        });
                    }
                    F32Operand::Slot(src) => {
                        debug_assert_ne!(src, dst);
                        self.passes.push(F32Pass::ClampSlotToSlot {
                            lo: *lo,
                            hi: *hi,
                            src,
                            dst,
                        });
                        self.free(src);
                    }
                }
                Some(F32Operand::Slot(dst))
            }
            ElemExpr::Bin(op, a, b) => {
                let lhs = self.compile_operand(a)?;
                let rhs = self.compile_operand(b)?;
                let dst = self.alloc()?;
                match (lhs, rhs) {
                    (F32Operand::Leaf(lhs), F32Operand::Leaf(rhs)) => {
                        self.passes.push(F32Pass::BinLeafLeafToSlot {
                            op: *op,
                            lhs,
                            rhs,
                            dst,
                        });
                    }
                    (F32Operand::Slot(lhs), F32Operand::Leaf(rhs)) => {
                        debug_assert_ne!(lhs, dst);
                        self.passes.push(F32Pass::BinSlotLeafToSlot {
                            op: *op,
                            lhs,
                            rhs,
                            dst,
                        });
                        self.free(lhs);
                    }
                    (F32Operand::Leaf(lhs), F32Operand::Slot(rhs)) => {
                        debug_assert_ne!(rhs, dst);
                        self.passes.push(F32Pass::BinLeafSlotToSlot {
                            op: *op,
                            lhs,
                            rhs,
                            dst,
                        });
                        self.free(rhs);
                    }
                    (F32Operand::Slot(lhs), F32Operand::Slot(rhs)) => {
                        debug_assert_ne!(lhs, rhs);
                        debug_assert_ne!(lhs, dst);
                        debug_assert_ne!(rhs, dst);
                        self.passes.push(F32Pass::BinSlotSlotToSlot {
                            op: *op,
                            lhs,
                            rhs,
                            dst,
                        });
                        self.free(lhs);
                        self.free(rhs);
                    }
                }
                Some(F32Operand::Slot(dst))
            }
        }
    }

    fn compile_root(&mut self, expr: &ElemExpr) -> bool {
        match expr {
            ElemExpr::Input(i) => {
                self.passes.push(F32Pass::CopyLeafToOut { input: *i });
                true
            }
            ElemExpr::Const(_) => false,
            ElemExpr::Unary(op, a) => {
                let Some(child) = self.compile_operand(a) else {
                    return false;
                };
                match child {
                    F32Operand::Leaf(input) => {
                        self.passes.push(F32Pass::UnaryLeafToOut { op: *op, input });
                    }
                    F32Operand::Slot(src) => {
                        self.passes.push(F32Pass::UnarySlotToOut { op: *op, src });
                        self.free(src);
                    }
                }
                true
            }
            ElemExpr::Scalar(op, s, a) => {
                let Some(child) = self.compile_operand(a) else {
                    return false;
                };
                let s = *s as f32;
                match child {
                    F32Operand::Leaf(input) => {
                        self.passes
                            .push(F32Pass::ScalarLeafToOut { op: *op, s, input });
                    }
                    F32Operand::Slot(src) => {
                        self.passes
                            .push(F32Pass::ScalarSlotToOut { op: *op, s, src });
                        self.free(src);
                    }
                }
                true
            }
            ElemExpr::Clamp(a, lo, hi) => {
                let Some(child) = self.compile_operand(a) else {
                    return false;
                };
                match child {
                    F32Operand::Leaf(input) => {
                        self.passes.push(F32Pass::ClampLeafToOut {
                            lo: *lo,
                            hi: *hi,
                            input,
                        });
                    }
                    F32Operand::Slot(src) => {
                        self.passes.push(F32Pass::ClampSlotToOut {
                            lo: *lo,
                            hi: *hi,
                            src,
                        });
                        self.free(src);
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
                    (F32Operand::Leaf(lhs), F32Operand::Leaf(rhs)) => {
                        self.passes
                            .push(F32Pass::BinLeafLeafToOut { op: *op, lhs, rhs });
                    }
                    (F32Operand::Slot(lhs), F32Operand::Leaf(rhs)) => {
                        self.passes
                            .push(F32Pass::BinSlotLeafToOut { op: *op, lhs, rhs });
                        self.free(lhs);
                    }
                    (F32Operand::Leaf(lhs), F32Operand::Slot(rhs)) => {
                        self.passes
                            .push(F32Pass::BinLeafSlotToOut { op: *op, lhs, rhs });
                        self.free(rhs);
                    }
                    (F32Operand::Slot(lhs), F32Operand::Slot(rhs)) => {
                        debug_assert_ne!(lhs, rhs);
                        self.passes
                            .push(F32Pass::BinSlotSlotToOut { op: *op, lhs, rhs });
                        self.free(lhs);
                        self.free(rhs);
                    }
                }
                true
            }
        }
    }
}

/// One elementwise step in a unary/scalar/clamp chain rooted at a single leaf.
#[derive(Clone, Copy, Debug)]
enum ChainStep {
    Unary(TensorUnaryOp),
    Scalar(TensorScalarOp, f64),
    Clamp(f64, f64),
}

/// Compiled single-leaf chain such as `a * tanh(b * x + c) + d`.
///
/// Linear chains can keep the intermediate value in registers and execute in
/// one vector loop instead of one pass per operation, while still evaluating
/// every step in f64 in the same order as the unfused chain.  Branching
/// expressions and binary operations keep the general pass program.
#[derive(Clone, Debug)]
struct ChainProgram {
    input: LeafOperand,
    steps: Vec<ChainStep>,
}

impl ChainProgram {
    fn compile(expr: &ElemExpr) -> Option<ChainProgram> {
        let mut steps = Vec::new();
        let mut cur = expr;
        loop {
            match cur {
                ElemExpr::Unary(op, a) => {
                    steps.push(ChainStep::Unary(*op));
                    cur = a;
                }
                ElemExpr::Scalar(op, s, a) => {
                    steps.push(ChainStep::Scalar(*op, *s));
                    cur = a;
                }
                ElemExpr::Clamp(a, lo, hi) => {
                    steps.push(ChainStep::Clamp(*lo, *hi));
                    cur = a;
                }
                ElemExpr::Input(i) => {
                    if steps.is_empty() {
                        return None;
                    }
                    steps.reverse();
                    return Some(ChainProgram {
                        input: LeafOperand::Input(*i),
                        steps,
                    });
                }
                ElemExpr::Const(v) => {
                    if steps.is_empty() {
                        return None;
                    }
                    steps.reverse();
                    return Some(ChainProgram {
                        input: LeafOperand::Const(*v),
                        steps,
                    });
                }
                ElemExpr::Bin(..) => return None,
            }
        }
    }
}

/// Minimum estimated serial work (`elements * per-element cost units`) before
/// the fused evaluators split their tile loop across the tensor pool.  The
/// weights below are relative serial costs (a cheap arithmetic pass is 1; the
/// transcendental/`powf`/scalar-libm kernels are ~12-16x more expensive).
/// Calibrated so a 16384-element tanh chain parallelizes while a 16384-element
/// add/mul chain stays on the calling thread and pays no dispatch latency.
const FUSED_PARALLEL_MIN_WORK: usize = 96_000;

#[inline]
fn unary_work(op: TensorUnaryOp) -> usize {
    match op {
        TensorUnaryOp::Neg | TensorUnaryOp::Abs | TensorUnaryOp::Relu => 1,
        TensorUnaryOp::Sqrt => 2,
        TensorUnaryOp::Exp
        | TensorUnaryOp::Log
        | TensorUnaryOp::Tanh
        | TensorUnaryOp::Sigmoid
        | TensorUnaryOp::Gelu
        | TensorUnaryOp::Silu => 12,
    }
}

#[inline]
fn binary_work(op: TensorBinOp) -> usize {
    match op {
        TensorBinOp::Pow => 16,
        TensorBinOp::Add
        | TensorBinOp::Sub
        | TensorBinOp::Mul
        | TensorBinOp::Div
        | TensorBinOp::Max
        | TensorBinOp::Min => 1,
    }
}

#[inline]
fn scalar_work(op: TensorScalarOp) -> usize {
    match op {
        TensorScalarOp::Pow => 16,
        TensorScalarOp::Add | TensorScalarOp::Sub | TensorScalarOp::Mul | TensorScalarOp::Div => 1,
    }
}

#[inline]
fn clamp_work() -> usize {
    2
}

fn f32_pass_work(pass: F32Pass) -> usize {
    match pass {
        F32Pass::UnaryLeafToSlot { op, .. }
        | F32Pass::UnarySlotToSlot { op, .. }
        | F32Pass::UnaryLeafToOut { op, .. }
        | F32Pass::UnarySlotToOut { op, .. } => unary_work(op),
        F32Pass::ScalarLeafToSlot { op, .. }
        | F32Pass::ScalarSlotToSlot { op, .. }
        | F32Pass::ScalarLeafToOut { op, .. }
        | F32Pass::ScalarSlotToOut { op, .. } => scalar_work(op),
        F32Pass::ClampLeafToSlot { .. }
        | F32Pass::ClampSlotToSlot { .. }
        | F32Pass::ClampLeafToOut { .. }
        | F32Pass::ClampSlotToOut { .. } => clamp_work(),
        F32Pass::BinLeafLeafToSlot { op, .. }
        | F32Pass::BinSlotLeafToSlot { op, .. }
        | F32Pass::BinLeafSlotToSlot { op, .. }
        | F32Pass::BinSlotSlotToSlot { op, .. }
        | F32Pass::BinLeafLeafToOut { op, .. }
        | F32Pass::BinSlotLeafToOut { op, .. }
        | F32Pass::BinLeafSlotToOut { op, .. }
        | F32Pass::BinSlotSlotToOut { op, .. } => binary_work(op),
        F32Pass::BinLeafLeafUnaryToOut { bin, unary, .. } => binary_work(bin) + unary_work(unary),
        F32Pass::BinLeafLeafScalarToOut { bin, scalar, .. }
        | F32Pass::BinSlotScalarLeafToOut { bin, scalar, .. } => {
            binary_work(bin) + scalar_work(scalar)
        }
        F32Pass::BinLeafLeafClampToOut { bin, .. } => binary_work(bin) + clamp_work(),
        F32Pass::UnaryLeafUnaryToOut { first, second, .. } => {
            unary_work(first) + unary_work(second)
        }
        F32Pass::CopyLeafToOut { .. } => 1,
    }
}

fn f64_pass_work(pass: FusedPass) -> usize {
    match pass {
        FusedPass::UnaryLeafToSlot { op, .. }
        | FusedPass::UnarySlot { op, .. }
        | FusedPass::UnaryLeafToOut { op, .. }
        | FusedPass::UnarySlotToOut { op, .. } => unary_work(op),
        FusedPass::ScalarLeafToSlot { op, .. }
        | FusedPass::ScalarSlot { op, .. }
        | FusedPass::ScalarLeafToOut { op, .. }
        | FusedPass::ScalarSlotToOut { op, .. } => scalar_work(op),
        FusedPass::ClampLeafToSlot { .. }
        | FusedPass::ClampSlot { .. }
        | FusedPass::ClampLeafToOut { .. }
        | FusedPass::ClampSlotToOut { .. } => clamp_work(),
        FusedPass::BinLeafLeafToSlot { op, .. }
        | FusedPass::BinLeafLeafToOut { op, .. }
        | FusedPass::BinSlotLeaf { op, .. }
        | FusedPass::BinLeafSlot { op, .. }
        | FusedPass::BinSlotSlot { op, .. }
        | FusedPass::BinSlotLeafToOut { op, .. }
        | FusedPass::BinLeafSlotToOut { op, .. }
        | FusedPass::BinSlotSlotToOut { op, .. } => binary_work(op),
        FusedPass::BinLeafLeafUnaryToOut { bin, unary, .. } => binary_work(bin) + unary_work(unary),
        FusedPass::BinLeafLeafScalarToOut { bin, scalar, .. } => {
            binary_work(bin) + scalar_work(scalar)
        }
        FusedPass::BinLeafLeafClampToOut { bin, .. } => binary_work(bin) + clamp_work(),
        FusedPass::UnaryLeafUnaryToOut { first, second, .. } => {
            unary_work(first) + unary_work(second)
        }
        FusedPass::BinSlotScalarLeafToOut { bin, scalar, .. } => {
            binary_work(bin) + scalar_work(scalar)
        }
        FusedPass::CopyLeafToOut { .. } => 1,
    }
}

fn chain_step_work(step: ChainStep) -> usize {
    match step {
        ChainStep::Unary(op) => unary_work(op),
        ChainStep::Scalar(op, _) => scalar_work(op),
        ChainStep::Clamp(_, _) => clamp_work(),
    }
}

/// Team size for a compiled fused expression.  Returns 1 (serial) below the
/// work threshold or when there is only one tile; otherwise up to
/// [`nyx_tensor::cpu::physical_cores`] participants bounded by tile count.
fn fused_tile_team(n: usize, tile: usize, work: usize) -> usize {
    if n == 0 || tile == 0 || work < FUSED_PARALLEL_MIN_WORK {
        return 1;
    }
    let tiles = (n + tile - 1) / tile;
    if tiles < 2 {
        return 1;
    }
    nyx_tensor::cpu::physical_cores().min(tiles).max(1)
}

/// Precompiled vector-slot program for the tiled fused evaluator.
#[derive(Clone, Debug)]
struct TiledFusedProgram {
    ops: Vec<VecOp>,
    result_slot: usize,
    nslots: usize,
    passes: Option<FusedPassProgram>,
    chain: Option<ChainProgram>,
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
    f32_plan: F32Plan,
    /// Input indices actually referenced by the expression, in first-use
    /// order.  The all-F32 dispatch checks the dtypes of these operands only,
    /// so an unused extra argument cannot change the selected numeric path.
    used_inputs: Vec<u32>,
    tape: Option<Vec<FusedTapeOp>>,
    tree: Option<ElemExpr>,
    op_count: usize,
}

impl CompiledFusedExpr {
    /// Compile `expr` into a reusable fused-evaluation plan.
    pub fn compile(expr: &ElemExpr) -> CompiledFusedExpr {
        let op_count = expr.op_count();
        let mut used_inputs = Vec::new();
        expr.used_inputs(&mut used_inputs);
        let mut tiled = None;
        let mut vops: Vec<VecOp> = Vec::with_capacity(op_count + 2);
        let mut vstack: Vec<usize> = Vec::with_capacity(8);
        let mut next_slot = 0usize;
        if compile_vec_ops(expr, &mut vops, &mut vstack, &mut next_slot) && vstack.len() == 1 {
            let passes = FusedPassProgram::compile(expr);
            let chain = ChainProgram::compile(expr);
            tiled = Some(TiledFusedProgram {
                ops: vops,
                result_slot: vstack[0],
                nslots: next_slot,
                passes,
                chain,
            });
        }
        let f32_plan = F32PassProgram::compile(expr);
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
            f32_plan,
            used_inputs,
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

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Tile length such that every periodic leaf with period `<= FUSED_TILE` and a
/// common divisor `>= 64` has its tiles start at a multiple of its period and
/// fit inside one period; those leaves are then borrowed contiguously with no
/// copy.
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
/// to the tiled slice fallback.  This is the f64 path; all-F32 expressions
/// take the separate F32 evaluator below.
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
    #[target_feature(enable = "avx")]
    unsafe fn apply_chain_unary4(op: TensorUnaryOp, v: __m256d) -> __m256d {
        match unary_tag(op) {
            U_NEG => vecmath::avx4_unary_tag::<U_NEG>(v),
            U_ABS => vecmath::avx4_unary_tag::<U_ABS>(v),
            U_SQRT => vecmath::avx4_unary_tag::<U_SQRT>(v),
            U_EXP => vecmath::avx4_unary_tag::<U_EXP>(v),
            U_LOG => vecmath::avx4_unary_tag::<U_LOG>(v),
            U_TANH => vecmath::avx4_unary_tag::<U_TANH>(v),
            U_SIGMOID => vecmath::avx4_unary_tag::<U_SIGMOID>(v),
            U_RELU => vecmath::avx4_unary_tag::<U_RELU>(v),
            U_GELU => vecmath::avx4_unary_tag::<U_GELU>(v),
            U_SILU => vecmath::avx4_unary_tag::<U_SILU>(v),
            _ => unreachable!("invalid unary op tag"),
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx")]
    unsafe fn apply_chain_scalar4(op: TensorScalarOp, s: f64, v: __m256d) -> __m256d {
        match scalar_tag(op) {
            S_ADD => vecmath::avx4_scalar_tag::<S_ADD>(s, v),
            S_SUB => vecmath::avx4_scalar_tag::<S_SUB>(s, v),
            S_MUL => vecmath::avx4_scalar_tag::<S_MUL>(s, v),
            S_DIV => vecmath::avx4_scalar_tag::<S_DIV>(s, v),
            S_POW => vecmath::avx4_scalar_tag::<S_POW>(s, v),
            _ => unreachable!("invalid scalar op tag"),
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx")]
    unsafe fn apply_chain_step4(step: ChainStep, v: __m256d) -> __m256d {
        match step {
            ChainStep::Unary(op) => apply_chain_unary4(op, v),
            ChainStep::Scalar(op, s) => apply_chain_scalar4(op, s, v),
            ChainStep::Clamp(lo, hi) => vecmath::avx4_clamp(v, lo, hi),
        }
    }

    #[inline(always)]
    fn apply_chain_step_scalar(step: ChainStep, x: f64) -> f64 {
        match step {
            ChainStep::Unary(op) => vecmath::unary_scalar_f64(unary_math_for(op), x),
            ChainStep::Scalar(op, s) => vecmath::scalar_scalar_f64(scalar_math_for(op), x, s),
            ChainStep::Clamp(lo, hi) => vecmath::clamp_scalar_f64(x, lo, hi),
        }
    }

    #[inline(always)]
    fn unary_math_for(op: TensorUnaryOp) -> MathUnary {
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

    #[inline(always)]
    fn scalar_math_for(op: TensorScalarOp) -> MathScalar {
        match op {
            TensorScalarOp::Add => MathScalar::Add,
            TensorScalarOp::Sub => MathScalar::Sub,
            TensorScalarOp::Mul => MathScalar::Mul,
            TensorScalarOp::Div => MathScalar::Div,
            TensorScalarOp::Pow => MathScalar::Pow,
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
        // Four independent vectors per iteration expose enough instruction-level
        // parallelism to hide the latency of the long transcendental chains
        // (exp/tanh/sigmoid) and the vdivpd in sigmoid.
        while i + 16 <= len {
            let v0 = load4::<LK>(leaf, i);
            let v1 = load4::<LK>(leaf, i + 4);
            let v2 = load4::<LK>(leaf, i + 8);
            let v3 = load4::<LK>(leaf, i + 12);
            let r0 = vecmath::avx4_unary_tag::<OP>(v0);
            let r1 = vecmath::avx4_unary_tag::<OP>(v1);
            let r2 = vecmath::avx4_unary_tag::<OP>(v2);
            let r3 = vecmath::avx4_unary_tag::<OP>(v3);
            store4::<OUT>(dst, i, r0);
            store4::<OUT>(dst, i + 4, r1);
            store4::<OUT>(dst, i + 8, r2);
            store4::<OUT>(dst, i + 12, r3);
            i += 16;
        }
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

    /// Fused `unary(binary(lhs, rhs))` in one register pass.  Every lane sees
    /// the same f64 binary result the two-pass program would have stored in
    /// its slot, then the same unary kernel (vector lanes in groups of four
    /// from the tile start, scalar tail).
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_leaf_leaf_unary<
        const BOP: u8,
        const UOP: u8,
        const LA: u8,
        const LB: u8,
        const OUT: u8,
    >(
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 8 <= len {
            let a0 = load4::<LA>(lhs, i);
            let b0 = load4::<LB>(rhs, i);
            let v0 = vecmath::avx4_binary_tag::<BOP>(a0, b0);
            let r0 = vecmath::avx4_unary_tag::<UOP>(v0);
            store4::<OUT>(dst, i, r0);
            let a1 = load4::<LA>(lhs, i + 4);
            let b1 = load4::<LB>(rhs, i + 4);
            let v1 = vecmath::avx4_binary_tag::<BOP>(a1, b1);
            let r1 = vecmath::avx4_unary_tag::<UOP>(v1);
            store4::<OUT>(dst, i + 4, r1);
            i += 8;
        }
        while i + 4 <= len {
            let a = load4::<LA>(lhs, i);
            let b = load4::<LB>(rhs, i);
            let v = vecmath::avx4_binary_tag::<BOP>(a, b);
            store4::<OUT>(dst, i, vecmath::avx4_unary_tag::<UOP>(v));
            i += 4;
        }
        while i < len {
            let a = load1::<LA>(lhs, i);
            let b = load1::<LB>(rhs, i);
            let v = vecmath::binary_scalar_f64(binary_math::<BOP>(), a, b);
            let r = vecmath::unary_scalar_f64(unary_math::<UOP>(), v);
            store1::<OUT>(dst, i, r);
            i += 1;
        }
    }

    /// Fused `scalar(binary(lhs, rhs), s)` in one register pass.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_leaf_leaf_scalar<
        const BOP: u8,
        const SOP: u8,
        const LA: u8,
        const LB: u8,
        const OUT: u8,
    >(
        s: f64,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let a = load4::<LA>(lhs, i);
            let b = load4::<LB>(rhs, i);
            let v = vecmath::avx4_binary_tag::<BOP>(a, b);
            store4::<OUT>(dst, i, vecmath::avx4_scalar_tag::<SOP>(s, v));
            i += 4;
        }
        while i < len {
            let a = load1::<LA>(lhs, i);
            let b = load1::<LB>(rhs, i);
            let v = vecmath::binary_scalar_f64(binary_math::<BOP>(), a, b);
            let r = vecmath::scalar_scalar_f64(scalar_math::<SOP>(), v, s);
            store1::<OUT>(dst, i, r);
            i += 1;
        }
    }

    /// Fused `clamp(binary(lhs, rhs), lo, hi)` in one register pass.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_leaf_leaf_clamp<
        const BOP: u8,
        const LA: u8,
        const LB: u8,
        const OUT: u8,
    >(
        lo: f64,
        hi: f64,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let a = load4::<LA>(lhs, i);
            let b = load4::<LB>(rhs, i);
            let v = vecmath::avx4_binary_tag::<BOP>(a, b);
            store4::<OUT>(dst, i, vecmath::avx4_clamp(v, lo, hi));
            i += 4;
        }
        while i < len {
            let a = load1::<LA>(lhs, i);
            let b = load1::<LB>(rhs, i);
            let v = vecmath::binary_scalar_f64(binary_math::<BOP>(), a, b);
            store1::<OUT>(dst, i, vecmath::clamp_scalar_f64(v, lo, hi));
            i += 1;
        }
    }

    /// Fused `bin(slot, scalar(leaf, s))` in one register pass.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_bin_slot_scalar_leaf<
        const BOP: u8,
        const SOP: u8,
        const LB: u8,
        const OUT: u8,
    >(
        s: f64,
        slot: *const f64,
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let a = load_slot4(slot, i);
            let b = load4::<LB>(leaf, i);
            let b = vecmath::avx4_scalar_tag::<SOP>(s, b);
            store4::<OUT>(dst, i, vecmath::avx4_binary_tag::<BOP>(a, b));
            i += 4;
        }
        while i < len {
            let a = *slot.add(i);
            let b = load1::<LB>(leaf, i);
            let b = vecmath::scalar_scalar_f64(scalar_math::<SOP>(), b, s);
            let r = vecmath::binary_scalar_f64(binary_math::<BOP>(), a, b);
            store1::<OUT>(dst, i, r);
            i += 1;
        }
    }

    /// Fused `second(first(leaf))` in one register pass.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_unary_leaf_unary<const U1: u8, const U2: u8, const LK: u8, const OUT: u8>(
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 4 <= len {
            let v = load4::<LK>(leaf, i);
            let v = vecmath::avx4_unary_tag::<U1>(v);
            store4::<OUT>(dst, i, vecmath::avx4_unary_tag::<U2>(v));
            i += 4;
        }
        while i < len {
            let v = load1::<LK>(leaf, i);
            let v = vecmath::unary_scalar_f64(unary_math::<U1>(), v);
            store1::<OUT>(dst, i, vecmath::unary_scalar_f64(unary_math::<U2>(), v));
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
        while i + 16 <= len {
            let v0 = load_slot4(slot, i);
            let v1 = load_slot4(slot, i + 4);
            let v2 = load_slot4(slot, i + 8);
            let v3 = load_slot4(slot, i + 12);
            let r0 = vecmath::avx4_unary_tag::<OP>(v0);
            let r1 = vecmath::avx4_unary_tag::<OP>(v1);
            let r2 = vecmath::avx4_unary_tag::<OP>(v2);
            let r3 = vecmath::avx4_unary_tag::<OP>(v3);
            store4::<OUT>(dst, i, r0);
            store4::<OUT>(dst, i + 4, r1);
            store4::<OUT>(dst, i + 8, r2);
            store4::<OUT>(dst, i + 12, r3);
            i += 16;
        }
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

    // Fused output passes only ever write to the output tensor, so their
    // output-kind dispatch omits the slot destination and halves the
    // instantiation count of the fused kernels.
    macro_rules! with_out_ff {
        ($ok:expr, $f:ident, $($cg:ident),+ ; $($arg:expr),*) => {
            match $ok {
                OUT_F32 => $f::<$($cg,)* OUT_F32>($($arg),*),
                OUT_F64 => $f::<$($cg,)* OUT_F64>($($arg),*),
                _ => unreachable!("fused output pass must write to the output tensor"),
            }
        };
    }

    macro_rules! leaf_ff {
        ($lk:expr, $ok:expr, $f:ident ; $($arg:expr),*) => {
            match $lk {
                K_F64 => with_out_ff!($ok, $f, K_F64 ; $($arg),*),
                K_F32 => with_out_ff!($ok, $f, K_F32 ; $($arg),*),
                K_SPLAT => with_out_ff!($ok, $f, K_SPLAT ; $($arg),*),
                _ => unreachable!("invalid leaf kind"),
            }
        };
    }

    macro_rules! leaf_pair_ff {
        ($la:expr, $lb:expr, $ok:expr, $f:ident ; $($arg:expr),*) => {
            match $la {
                K_F64 => match $lb {
                    K_F64 => with_out_ff!($ok, $f, K_F64, K_F64 ; $($arg),*),
                    K_F32 => with_out_ff!($ok, $f, K_F64, K_F32 ; $($arg),*),
                    K_SPLAT => with_out_ff!($ok, $f, K_F64, K_SPLAT ; $($arg),*),
                    _ => unreachable!("invalid leaf kind"),
                },
                K_F32 => match $lb {
                    K_F64 => with_out_ff!($ok, $f, K_F32, K_F64 ; $($arg),*),
                    K_F32 => with_out_ff!($ok, $f, K_F32, K_F32 ; $($arg),*),
                    K_SPLAT => with_out_ff!($ok, $f, K_F32, K_SPLAT ; $($arg),*),
                    _ => unreachable!("invalid leaf kind"),
                },
                K_SPLAT => match $lb {
                    K_F64 => with_out_ff!($ok, $f, K_SPLAT, K_F64 ; $($arg),*),
                    K_F32 => with_out_ff!($ok, $f, K_SPLAT, K_F32 ; $($arg),*),
                    K_SPLAT => with_out_ff!($ok, $f, K_SPLAT, K_SPLAT ; $($arg),*),
                    _ => unreachable!("invalid leaf kind"),
                },
                _ => unreachable!("invalid leaf kind"),
            }
        };
    }

    macro_rules! dispatch_bin_scalar {
        ($bop:expr, $sop:expr, $la:ident, $lb:ident, $out:ident, $f:ident ; $($arg:expr),*) => {
            match $bop {
                B_ADD => match $sop {
                    S_ADD => $f::<B_ADD, S_ADD, $la, $lb, $out>($($arg),*),
                    S_SUB => $f::<B_ADD, S_SUB, $la, $lb, $out>($($arg),*),
                    S_MUL => $f::<B_ADD, S_MUL, $la, $lb, $out>($($arg),*),
                    S_DIV => $f::<B_ADD, S_DIV, $la, $lb, $out>($($arg),*),
                    S_POW => $f::<B_ADD, S_POW, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_SUB => match $sop {
                    S_ADD => $f::<B_SUB, S_ADD, $la, $lb, $out>($($arg),*),
                    S_SUB => $f::<B_SUB, S_SUB, $la, $lb, $out>($($arg),*),
                    S_MUL => $f::<B_SUB, S_MUL, $la, $lb, $out>($($arg),*),
                    S_DIV => $f::<B_SUB, S_DIV, $la, $lb, $out>($($arg),*),
                    S_POW => $f::<B_SUB, S_POW, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_MUL => match $sop {
                    S_ADD => $f::<B_MUL, S_ADD, $la, $lb, $out>($($arg),*),
                    S_SUB => $f::<B_MUL, S_SUB, $la, $lb, $out>($($arg),*),
                    S_MUL => $f::<B_MUL, S_MUL, $la, $lb, $out>($($arg),*),
                    S_DIV => $f::<B_MUL, S_DIV, $la, $lb, $out>($($arg),*),
                    S_POW => $f::<B_MUL, S_POW, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_DIV => match $sop {
                    S_ADD => $f::<B_DIV, S_ADD, $la, $lb, $out>($($arg),*),
                    S_SUB => $f::<B_DIV, S_SUB, $la, $lb, $out>($($arg),*),
                    S_MUL => $f::<B_DIV, S_MUL, $la, $lb, $out>($($arg),*),
                    S_DIV => $f::<B_DIV, S_DIV, $la, $lb, $out>($($arg),*),
                    S_POW => $f::<B_DIV, S_POW, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_POW => match $sop {
                    S_ADD => $f::<B_POW, S_ADD, $la, $lb, $out>($($arg),*),
                    S_SUB => $f::<B_POW, S_SUB, $la, $lb, $out>($($arg),*),
                    S_MUL => $f::<B_POW, S_MUL, $la, $lb, $out>($($arg),*),
                    S_DIV => $f::<B_POW, S_DIV, $la, $lb, $out>($($arg),*),
                    S_POW => $f::<B_POW, S_POW, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_MAX => match $sop {
                    S_ADD => $f::<B_MAX, S_ADD, $la, $lb, $out>($($arg),*),
                    S_SUB => $f::<B_MAX, S_SUB, $la, $lb, $out>($($arg),*),
                    S_MUL => $f::<B_MAX, S_MUL, $la, $lb, $out>($($arg),*),
                    S_DIV => $f::<B_MAX, S_DIV, $la, $lb, $out>($($arg),*),
                    S_POW => $f::<B_MAX, S_POW, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_MIN => match $sop {
                    S_ADD => $f::<B_MIN, S_ADD, $la, $lb, $out>($($arg),*),
                    S_SUB => $f::<B_MIN, S_SUB, $la, $lb, $out>($($arg),*),
                    S_MUL => $f::<B_MIN, S_MUL, $la, $lb, $out>($($arg),*),
                    S_DIV => $f::<B_MIN, S_DIV, $la, $lb, $out>($($arg),*),
                    S_POW => $f::<B_MIN, S_POW, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                _ => unreachable!("invalid binary op tag"),
            }
        };
    }

    macro_rules! dispatch_bin_scalar_l {
        ($bop:expr, $sop:expr, $lk:ident, $out:ident, $f:ident ; $($arg:expr),*) => {
            match $bop {
                B_ADD => match $sop {
                    S_ADD => $f::<B_ADD, S_ADD, $lk, $out>($($arg),*),
                    S_SUB => $f::<B_ADD, S_SUB, $lk, $out>($($arg),*),
                    S_MUL => $f::<B_ADD, S_MUL, $lk, $out>($($arg),*),
                    S_DIV => $f::<B_ADD, S_DIV, $lk, $out>($($arg),*),
                    S_POW => $f::<B_ADD, S_POW, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_SUB => match $sop {
                    S_ADD => $f::<B_SUB, S_ADD, $lk, $out>($($arg),*),
                    S_SUB => $f::<B_SUB, S_SUB, $lk, $out>($($arg),*),
                    S_MUL => $f::<B_SUB, S_MUL, $lk, $out>($($arg),*),
                    S_DIV => $f::<B_SUB, S_DIV, $lk, $out>($($arg),*),
                    S_POW => $f::<B_SUB, S_POW, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_MUL => match $sop {
                    S_ADD => $f::<B_MUL, S_ADD, $lk, $out>($($arg),*),
                    S_SUB => $f::<B_MUL, S_SUB, $lk, $out>($($arg),*),
                    S_MUL => $f::<B_MUL, S_MUL, $lk, $out>($($arg),*),
                    S_DIV => $f::<B_MUL, S_DIV, $lk, $out>($($arg),*),
                    S_POW => $f::<B_MUL, S_POW, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_DIV => match $sop {
                    S_ADD => $f::<B_DIV, S_ADD, $lk, $out>($($arg),*),
                    S_SUB => $f::<B_DIV, S_SUB, $lk, $out>($($arg),*),
                    S_MUL => $f::<B_DIV, S_MUL, $lk, $out>($($arg),*),
                    S_DIV => $f::<B_DIV, S_DIV, $lk, $out>($($arg),*),
                    S_POW => $f::<B_DIV, S_POW, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_POW => match $sop {
                    S_ADD => $f::<B_POW, S_ADD, $lk, $out>($($arg),*),
                    S_SUB => $f::<B_POW, S_SUB, $lk, $out>($($arg),*),
                    S_MUL => $f::<B_POW, S_MUL, $lk, $out>($($arg),*),
                    S_DIV => $f::<B_POW, S_DIV, $lk, $out>($($arg),*),
                    S_POW => $f::<B_POW, S_POW, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_MAX => match $sop {
                    S_ADD => $f::<B_MAX, S_ADD, $lk, $out>($($arg),*),
                    S_SUB => $f::<B_MAX, S_SUB, $lk, $out>($($arg),*),
                    S_MUL => $f::<B_MAX, S_MUL, $lk, $out>($($arg),*),
                    S_DIV => $f::<B_MAX, S_DIV, $lk, $out>($($arg),*),
                    S_POW => $f::<B_MAX, S_POW, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                B_MIN => match $sop {
                    S_ADD => $f::<B_MIN, S_ADD, $lk, $out>($($arg),*),
                    S_SUB => $f::<B_MIN, S_SUB, $lk, $out>($($arg),*),
                    S_MUL => $f::<B_MIN, S_MUL, $lk, $out>($($arg),*),
                    S_DIV => $f::<B_MIN, S_DIV, $lk, $out>($($arg),*),
                    S_POW => $f::<B_MIN, S_POW, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid scalar op tag"),
                },
                _ => unreachable!("invalid binary op tag"),
            }
        };
    }

    macro_rules! dispatch_bin_unary {
        ($bop:expr, $uop:expr, $la:ident, $lb:ident, $out:ident, $f:ident ; $($arg:expr),*) => {
            match $bop {
                B_ADD => match $uop {
                    U_NEG => $f::<B_ADD, U_NEG, $la, $lb, $out>($($arg),*),
                    U_ABS => $f::<B_ADD, U_ABS, $la, $lb, $out>($($arg),*),
                    U_SQRT => $f::<B_ADD, U_SQRT, $la, $lb, $out>($($arg),*),
                    U_EXP => $f::<B_ADD, U_EXP, $la, $lb, $out>($($arg),*),
                    U_LOG => $f::<B_ADD, U_LOG, $la, $lb, $out>($($arg),*),
                    U_TANH => $f::<B_ADD, U_TANH, $la, $lb, $out>($($arg),*),
                    U_SIGMOID => $f::<B_ADD, U_SIGMOID, $la, $lb, $out>($($arg),*),
                    U_RELU => $f::<B_ADD, U_RELU, $la, $lb, $out>($($arg),*),
                    U_GELU => $f::<B_ADD, U_GELU, $la, $lb, $out>($($arg),*),
                    U_SILU => $f::<B_ADD, U_SILU, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                B_SUB => match $uop {
                    U_NEG => $f::<B_SUB, U_NEG, $la, $lb, $out>($($arg),*),
                    U_ABS => $f::<B_SUB, U_ABS, $la, $lb, $out>($($arg),*),
                    U_SQRT => $f::<B_SUB, U_SQRT, $la, $lb, $out>($($arg),*),
                    U_EXP => $f::<B_SUB, U_EXP, $la, $lb, $out>($($arg),*),
                    U_LOG => $f::<B_SUB, U_LOG, $la, $lb, $out>($($arg),*),
                    U_TANH => $f::<B_SUB, U_TANH, $la, $lb, $out>($($arg),*),
                    U_SIGMOID => $f::<B_SUB, U_SIGMOID, $la, $lb, $out>($($arg),*),
                    U_RELU => $f::<B_SUB, U_RELU, $la, $lb, $out>($($arg),*),
                    U_GELU => $f::<B_SUB, U_GELU, $la, $lb, $out>($($arg),*),
                    U_SILU => $f::<B_SUB, U_SILU, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                B_MUL => match $uop {
                    U_NEG => $f::<B_MUL, U_NEG, $la, $lb, $out>($($arg),*),
                    U_ABS => $f::<B_MUL, U_ABS, $la, $lb, $out>($($arg),*),
                    U_SQRT => $f::<B_MUL, U_SQRT, $la, $lb, $out>($($arg),*),
                    U_EXP => $f::<B_MUL, U_EXP, $la, $lb, $out>($($arg),*),
                    U_LOG => $f::<B_MUL, U_LOG, $la, $lb, $out>($($arg),*),
                    U_TANH => $f::<B_MUL, U_TANH, $la, $lb, $out>($($arg),*),
                    U_SIGMOID => $f::<B_MUL, U_SIGMOID, $la, $lb, $out>($($arg),*),
                    U_RELU => $f::<B_MUL, U_RELU, $la, $lb, $out>($($arg),*),
                    U_GELU => $f::<B_MUL, U_GELU, $la, $lb, $out>($($arg),*),
                    U_SILU => $f::<B_MUL, U_SILU, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                B_DIV => match $uop {
                    U_NEG => $f::<B_DIV, U_NEG, $la, $lb, $out>($($arg),*),
                    U_ABS => $f::<B_DIV, U_ABS, $la, $lb, $out>($($arg),*),
                    U_SQRT => $f::<B_DIV, U_SQRT, $la, $lb, $out>($($arg),*),
                    U_EXP => $f::<B_DIV, U_EXP, $la, $lb, $out>($($arg),*),
                    U_LOG => $f::<B_DIV, U_LOG, $la, $lb, $out>($($arg),*),
                    U_TANH => $f::<B_DIV, U_TANH, $la, $lb, $out>($($arg),*),
                    U_SIGMOID => $f::<B_DIV, U_SIGMOID, $la, $lb, $out>($($arg),*),
                    U_RELU => $f::<B_DIV, U_RELU, $la, $lb, $out>($($arg),*),
                    U_GELU => $f::<B_DIV, U_GELU, $la, $lb, $out>($($arg),*),
                    U_SILU => $f::<B_DIV, U_SILU, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                B_POW => match $uop {
                    U_NEG => $f::<B_POW, U_NEG, $la, $lb, $out>($($arg),*),
                    U_ABS => $f::<B_POW, U_ABS, $la, $lb, $out>($($arg),*),
                    U_SQRT => $f::<B_POW, U_SQRT, $la, $lb, $out>($($arg),*),
                    U_EXP => $f::<B_POW, U_EXP, $la, $lb, $out>($($arg),*),
                    U_LOG => $f::<B_POW, U_LOG, $la, $lb, $out>($($arg),*),
                    U_TANH => $f::<B_POW, U_TANH, $la, $lb, $out>($($arg),*),
                    U_SIGMOID => $f::<B_POW, U_SIGMOID, $la, $lb, $out>($($arg),*),
                    U_RELU => $f::<B_POW, U_RELU, $la, $lb, $out>($($arg),*),
                    U_GELU => $f::<B_POW, U_GELU, $la, $lb, $out>($($arg),*),
                    U_SILU => $f::<B_POW, U_SILU, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                B_MAX => match $uop {
                    U_NEG => $f::<B_MAX, U_NEG, $la, $lb, $out>($($arg),*),
                    U_ABS => $f::<B_MAX, U_ABS, $la, $lb, $out>($($arg),*),
                    U_SQRT => $f::<B_MAX, U_SQRT, $la, $lb, $out>($($arg),*),
                    U_EXP => $f::<B_MAX, U_EXP, $la, $lb, $out>($($arg),*),
                    U_LOG => $f::<B_MAX, U_LOG, $la, $lb, $out>($($arg),*),
                    U_TANH => $f::<B_MAX, U_TANH, $la, $lb, $out>($($arg),*),
                    U_SIGMOID => $f::<B_MAX, U_SIGMOID, $la, $lb, $out>($($arg),*),
                    U_RELU => $f::<B_MAX, U_RELU, $la, $lb, $out>($($arg),*),
                    U_GELU => $f::<B_MAX, U_GELU, $la, $lb, $out>($($arg),*),
                    U_SILU => $f::<B_MAX, U_SILU, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                B_MIN => match $uop {
                    U_NEG => $f::<B_MIN, U_NEG, $la, $lb, $out>($($arg),*),
                    U_ABS => $f::<B_MIN, U_ABS, $la, $lb, $out>($($arg),*),
                    U_SQRT => $f::<B_MIN, U_SQRT, $la, $lb, $out>($($arg),*),
                    U_EXP => $f::<B_MIN, U_EXP, $la, $lb, $out>($($arg),*),
                    U_LOG => $f::<B_MIN, U_LOG, $la, $lb, $out>($($arg),*),
                    U_TANH => $f::<B_MIN, U_TANH, $la, $lb, $out>($($arg),*),
                    U_SIGMOID => $f::<B_MIN, U_SIGMOID, $la, $lb, $out>($($arg),*),
                    U_RELU => $f::<B_MIN, U_RELU, $la, $lb, $out>($($arg),*),
                    U_GELU => $f::<B_MIN, U_GELU, $la, $lb, $out>($($arg),*),
                    U_SILU => $f::<B_MIN, U_SILU, $la, $lb, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                _ => unreachable!("invalid binary op tag"),
            }
        };
    }

    macro_rules! dispatch_unary_pair {
        ($u1:expr, $u2:expr, $lk:ident, $out:ident, $f:ident ; $($arg:expr),*) => {
            match $u1 {
                U_NEG => match $u2 {
                    U_NEG => $f::<U_NEG, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_NEG, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_NEG, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_NEG, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_NEG, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_NEG, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_NEG, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_NEG, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_NEG, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_NEG, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_ABS => match $u2 {
                    U_NEG => $f::<U_ABS, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_ABS, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_ABS, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_ABS, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_ABS, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_ABS, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_ABS, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_ABS, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_ABS, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_ABS, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_SQRT => match $u2 {
                    U_NEG => $f::<U_SQRT, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_SQRT, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_SQRT, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_SQRT, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_SQRT, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_SQRT, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_SQRT, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_SQRT, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_SQRT, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_SQRT, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_EXP => match $u2 {
                    U_NEG => $f::<U_EXP, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_EXP, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_EXP, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_EXP, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_EXP, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_EXP, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_EXP, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_EXP, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_EXP, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_EXP, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_LOG => match $u2 {
                    U_NEG => $f::<U_LOG, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_LOG, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_LOG, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_LOG, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_LOG, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_LOG, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_LOG, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_LOG, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_LOG, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_LOG, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_TANH => match $u2 {
                    U_NEG => $f::<U_TANH, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_TANH, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_TANH, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_TANH, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_TANH, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_TANH, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_TANH, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_TANH, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_TANH, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_TANH, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_SIGMOID => match $u2 {
                    U_NEG => $f::<U_SIGMOID, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_SIGMOID, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_SIGMOID, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_SIGMOID, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_SIGMOID, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_SIGMOID, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_SIGMOID, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_SIGMOID, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_SIGMOID, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_SIGMOID, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_RELU => match $u2 {
                    U_NEG => $f::<U_RELU, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_RELU, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_RELU, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_RELU, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_RELU, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_RELU, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_RELU, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_RELU, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_RELU, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_RELU, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_GELU => match $u2 {
                    U_NEG => $f::<U_GELU, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_GELU, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_GELU, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_GELU, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_GELU, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_GELU, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_GELU, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_GELU, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_GELU, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_GELU, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                U_SILU => match $u2 {
                    U_NEG => $f::<U_SILU, U_NEG, $lk, $out>($($arg),*),
                    U_ABS => $f::<U_SILU, U_ABS, $lk, $out>($($arg),*),
                    U_SQRT => $f::<U_SILU, U_SQRT, $lk, $out>($($arg),*),
                    U_EXP => $f::<U_SILU, U_EXP, $lk, $out>($($arg),*),
                    U_LOG => $f::<U_SILU, U_LOG, $lk, $out>($($arg),*),
                    U_TANH => $f::<U_SILU, U_TANH, $lk, $out>($($arg),*),
                    U_SIGMOID => $f::<U_SILU, U_SIGMOID, $lk, $out>($($arg),*),
                    U_RELU => $f::<U_SILU, U_RELU, $lk, $out>($($arg),*),
                    U_GELU => $f::<U_SILU, U_GELU, $lk, $out>($($arg),*),
                    U_SILU => $f::<U_SILU, U_SILU, $lk, $out>($($arg),*),
                    _ => unreachable!("invalid unary op tag"),
                },
                _ => unreachable!("invalid unary op tag"),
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
    unsafe fn run_bin_unary_lbo<const LA: u8, const LB: u8, const OUT: u8>(
        bop: u8,
        uop: u8,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        dispatch_bin_unary!(
            bop,
            uop,
            LA,
            LB,
            OUT,
            kernel_bin_leaf_leaf_unary ;
            lhs, rhs, dst, len
        );
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_leaf_unary(
        bop: u8,
        uop: u8,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        leaf_pair_ff!(
            lhs.kind,
            rhs.kind,
            dst.kind,
            run_bin_unary_lbo ;
            bop, uop, lhs, rhs, dst, len
        );
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_scalar_lbo<const LA: u8, const LB: u8, const OUT: u8>(
        bop: u8,
        sop: u8,
        s: f64,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        dispatch_bin_scalar!(
            bop,
            sop,
            LA,
            LB,
            OUT,
            kernel_bin_leaf_leaf_scalar ;
            s, lhs, rhs, dst, len
        );
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_leaf_scalar(
        bop: u8,
        sop: u8,
        s: f64,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        leaf_pair_ff!(
            lhs.kind,
            rhs.kind,
            dst.kind,
            run_bin_scalar_lbo ;
            bop, sop, s, lhs, rhs, dst, len
        );
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_clamp_lbo<const LA: u8, const LB: u8, const OUT: u8>(
        bop: u8,
        lo: f64,
        hi: f64,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        match_b_op!(
            bop,
            kernel_bin_leaf_leaf_clamp,
            LA,
            LB,
            OUT ;
            lo, hi, lhs, rhs, dst, len
        );
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_leaf_leaf_clamp(
        bop: u8,
        lo: f64,
        hi: f64,
        lhs: LeafRaw,
        rhs: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        leaf_pair_ff!(
            lhs.kind,
            rhs.kind,
            dst.kind,
            run_bin_clamp_lbo ;
            bop, lo, hi, lhs, rhs, dst, len
        );
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_unary_pair_ko<const LK: u8, const OUT: u8>(
        u1: u8,
        u2: u8,
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        dispatch_unary_pair!(
            u1,
            u2,
            LK,
            OUT,
            kernel_unary_leaf_unary ;
            leaf, dst, len
        );
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_unary_leaf_unary(u1: u8, u2: u8, leaf: LeafRaw, dst: OutRaw, len: usize) {
        leaf_ff!(leaf.kind, dst.kind, run_unary_pair_ko ; u1, u2, leaf, dst, len);
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn run_bin_slot_scalar_leaf_lo<const LB: u8, const OUT: u8>(
        bop: u8,
        sop: u8,
        s: f64,
        slot: *const f64,
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        dispatch_bin_scalar_l!(
            bop,
            sop,
            LB,
            OUT,
            kernel_bin_slot_scalar_leaf ;
            s, slot, leaf, dst, len
        );
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_bin_slot_scalar_leaf(
        bop: u8,
        sop: u8,
        s: f64,
        slot: *const f64,
        leaf: LeafRaw,
        dst: OutRaw,
        len: usize,
    ) {
        leaf_ff!(
            leaf.kind,
            dst.kind,
            run_bin_slot_scalar_leaf_lo ;
            bop, sop, s, slot, leaf, dst, len
        );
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
            FusedPass::BinLeafLeafUnaryToOut {
                bin,
                unary,
                lhs,
                rhs,
            } => run_bin_leaf_leaf_unary(
                binary_tag(bin),
                unary_tag(unary),
                leaf_raw(lhs),
                leaf_raw(rhs),
                out,
                len,
            ),
            FusedPass::BinLeafLeafScalarToOut {
                bin,
                scalar,
                s,
                lhs,
                rhs,
            } => run_bin_leaf_leaf_scalar(
                binary_tag(bin),
                scalar_tag(scalar),
                s,
                leaf_raw(lhs),
                leaf_raw(rhs),
                out,
                len,
            ),
            FusedPass::BinLeafLeafClampToOut {
                bin,
                lhs,
                rhs,
                lo,
                hi,
            } => run_bin_leaf_leaf_clamp(
                binary_tag(bin),
                lo,
                hi,
                leaf_raw(lhs),
                leaf_raw(rhs),
                out,
                len,
            ),
            FusedPass::UnaryLeafUnaryToOut {
                first,
                second,
                input,
            } => run_unary_leaf_unary(
                unary_tag(first),
                unary_tag(second),
                leaf_raw(input),
                out,
                len,
            ),
            FusedPass::BinSlotScalarLeafToOut {
                bin,
                scalar,
                s,
                slot: sl,
                leaf,
            } => run_bin_slot_scalar_leaf(
                binary_tag(bin),
                scalar_tag(scalar),
                s,
                slot(sl),
                leaf_raw(leaf),
                out,
                len,
            ),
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

    /// Execute a single-leaf unary/scalar/clamp chain in one register pass.
    /// Four independent vectors are advanced together through each step so
    /// transcendental latency does not serialize the loop; every step uses
    /// the same per-operation AVX helper and scalar tail as the pass program.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn kernel_chain<const LK: u8, const OUT: u8>(
        input: LeafRaw,
        steps: &[ChainStep],
        dst: OutRaw,
        len: usize,
    ) {
        let mut i = 0usize;
        while i + 16 <= len {
            let mut v0 = load4::<LK>(input, i);
            let mut v1 = load4::<LK>(input, i + 4);
            let mut v2 = load4::<LK>(input, i + 8);
            let mut v3 = load4::<LK>(input, i + 12);
            for &step in steps {
                v0 = apply_chain_step4(step, v0);
                v1 = apply_chain_step4(step, v1);
                v2 = apply_chain_step4(step, v2);
                v3 = apply_chain_step4(step, v3);
            }
            store4::<OUT>(dst, i, v0);
            store4::<OUT>(dst, i + 4, v1);
            store4::<OUT>(dst, i + 8, v2);
            store4::<OUT>(dst, i + 12, v3);
            i += 16;
        }
        while i + 4 <= len {
            let mut v = load4::<LK>(input, i);
            for &step in steps {
                v = apply_chain_step4(step, v);
            }
            store4::<OUT>(dst, i, v);
            i += 4;
        }
        while i < len {
            let mut x = load1::<LK>(input, i);
            for &step in steps {
                x = apply_chain_step_scalar(step, x);
            }
            store1::<OUT>(dst, i, x);
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn run_chain(input: LeafRaw, steps: &[ChainStep], dst: OutRaw, len: usize) {
        match (input.kind, dst.kind) {
            (K_F64, OUT_F32) => kernel_chain::<K_F64, OUT_F32>(input, steps, dst, len),
            (K_F64, OUT_F64) => kernel_chain::<K_F64, OUT_F64>(input, steps, dst, len),
            (K_F32, OUT_F32) => kernel_chain::<K_F32, OUT_F32>(input, steps, dst, len),
            (K_F32, OUT_F64) => kernel_chain::<K_F32, OUT_F64>(input, steps, dst, len),
            (K_SPLAT, OUT_F32) => kernel_chain::<K_SPLAT, OUT_F32>(input, steps, dst, len),
            (K_SPLAT, OUT_F64) => kernel_chain::<K_SPLAT, OUT_F64>(input, steps, dst, len),
            _ => unreachable!("chain output must be F32 or F64"),
        }
    }

    // ------------------------------------------------------------------
    // Leaf resolution and tile loop.
    // ------------------------------------------------------------------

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
                passes,
                program.chain.as_ref(),
                leaves,
                access,
                out_shape,
                out_dtype,
                n,
                slot_count,
                need_slots,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx")]
    unsafe fn eval_tiled_avx(
        passes: &FusedPassProgram,
        chain: Option<&ChainProgram>,
        leaves: &[FusedLeaf<'_>],
        access: &[LeafAccess],
        out_shape: &[usize],
        out_dtype: DType,
        n: usize,
        slot_count: usize,
        need_slots: usize,
    ) -> Result<Tensor> {
        let tile = choose_tile_len(access);
        let work_per_elem: usize = match chain {
            Some(chain) => chain.steps.iter().map(|s| chain_step_work(*s)).sum(),
            None => passes.passes.iter().map(|p| f64_pass_work(*p)).sum(),
        };
        let team = fused_tile_team(n, tile, n.saturating_mul(work_per_elem));
        let tile_count = if n == 0 { 0 } else { (n + tile - 1) / tile };

        // Resolve all leaves for one tile, then either run the compiled
        // single-leaf chain in one pass or run every general pass over it.
        // The closure captures only Sync references plus the output pointer as
        // a usize so each tile can run on any pool participant.
        macro_rules! run_tiles {
            ($out_ptr:expr, $out_ty:ty, $out_kind:expr) => {{
                let out_addr = $out_ptr as usize;
                let run_one = |ti: usize, base: *mut f64, raw_leaves: &mut [LeafRaw]| {
                    let flat = ti * tile;
                    let len = (n - flat).min(tile);
                    debug_assert!(len <= FUSED_TILE);
                    for (i, leaf) in leaves.iter().enumerate() {
                        let buf = base.add((slot_count + i) * FUSED_TILE);
                        raw_leaves[i] = resolve_leaf(leaf, &access[i], flat, len, buf);
                    }
                    let out_base = out_addr as *mut $out_ty;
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
                    if let Some(chain) = chain {
                        let input_raw = match chain.input {
                            LeafOperand::Input(i) => raw_leaves[i as usize],
                            LeafOperand::Const(v) => LeafRaw::splat(v),
                        };
                        run_chain(input_raw, &chain.steps, out_raw, len);
                    } else {
                        for pass in &passes.passes {
                            run_pass_avx(pass, base, &raw_leaves[..], len, out_raw);
                        }
                    }
                };
                if team <= 1 {
                    let mut scratch = take_fused_scratch(need_slots * FUSED_TILE);
                    let base = scratch.as_mut_ptr();
                    // Common fused expressions have <= 16 operands; keep their
                    // resolved leaf descriptors on the stack and only allocate
                    // for wider inputs.
                    let mut raw_stack = [LeafRaw::splat(0.0); 16];
                    let mut raw_heap: Vec<LeafRaw> = Vec::new();
                    let raw_leaves: &mut [LeafRaw] = if leaves.len() <= raw_stack.len() {
                        &mut raw_stack[..leaves.len()]
                    } else {
                        raw_heap.resize(leaves.len(), LeafRaw::splat(0.0));
                        &mut raw_heap[..]
                    };
                    for ti in 0..tile_count {
                        run_one(ti, base, raw_leaves);
                    }
                    release_fused_scratch(scratch);
                } else {
                    nyx_tensor::cpu::parallel_for(tile_count, team, |ti| {
                        let mut scratch = take_fused_scratch(need_slots * FUSED_TILE);
                        let base = scratch.as_mut_ptr();
                        let mut raw_stack = [LeafRaw::splat(0.0); 16];
                        let mut raw_heap: Vec<LeafRaw> = Vec::new();
                        let raw_leaves: &mut [LeafRaw] = if leaves.len() <= raw_stack.len() {
                            &mut raw_stack[..leaves.len()]
                        } else {
                            raw_heap.resize(leaves.len(), LeafRaw::splat(0.0));
                            &mut raw_heap[..]
                        };
                        run_one(ti, base, raw_leaves);
                        release_fused_scratch(scratch);
                    });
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

// ---------------------------------------------------------------------------
// All-F32 fused evaluator
// ---------------------------------------------------------------------------

/// One F32 operand of the all-F32 fused evaluator.  Contiguous F32 tensor
/// storage is borrowed directly; non-contiguous views are materialised once
/// in logical order; scalar broadcasts carry one f32 value.
enum F32Leaf<'a> {
    F32(&'a [f32]),
    Owned(Vec<f32>),
    Scalar(f32),
}

impl F32Leaf<'_> {
    #[inline]
    fn load_range(&self, offset: usize, dst: &mut [f32]) {
        let len = dst.len();
        match self {
            F32Leaf::F32(s) => dst.copy_from_slice(&s[offset..offset + len]),
            F32Leaf::Owned(v) => dst.copy_from_slice(&v[offset..offset + len]),
            F32Leaf::Scalar(v) => dst.fill(*v),
        }
    }

    #[inline]
    fn load_periodic(&self, period: usize, flat: usize, dst: &mut [f32]) {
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

/// Prepare one F32 leaf descriptor per argument using the same direct /
/// scalar / periodic / strided broadcast classification as the general fused
/// evaluator, but keeping every value in F32.  Non-contiguous views are
/// materialised once in logical order.
fn prepare_f32_leaves<'a>(
    args: &[&'a Tensor],
    out_shape: &[usize],
) -> Result<(Vec<F32Leaf<'a>>, Vec<LeafAccess>)> {
    let ndim = out_shape.len();
    let mut leaves: Vec<F32Leaf<'a>> = Vec::with_capacity(args.len());
    let mut access: Vec<LeafAccess> = Vec::with_capacity(args.len());
    for t in args {
        if t.shape() == out_shape {
            access.push(LeafAccess::Direct);
            match t.as_f32_slice() {
                Some(s) => leaves.push(F32Leaf::F32(s)),
                None => leaves.push(F32Leaf::Owned(t.to_vec_f32())),
            }
        } else if t.numel() == 1 {
            let v = if let Some(s) = t.as_f32_slice() {
                s[0]
            } else {
                t.to_vec_f32()[0]
            };
            access.push(LeafAccess::Scalar);
            leaves.push(F32Leaf::Scalar(v));
        } else if let Some(period) = periodic_broadcast_period(t.shape(), out_shape) {
            access.push(LeafAccess::Periodic(period));
            match t.as_f32_slice() {
                Some(s) => leaves.push(F32Leaf::F32(s)),
                None => leaves.push(F32Leaf::Owned(t.to_vec_f32())),
            }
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
            match t.as_f32_slice() {
                Some(s) => leaves.push(F32Leaf::F32(s)),
                None => leaves.push(F32Leaf::Owned(t.to_vec_f32())),
            }
        }
    }
    Ok((leaves, access))
}

thread_local! {
    /// Reusable tile scratch for the all-F32 fused evaluator.  Buffers are
    /// taken by value so re-entrant evaluation is safe.
    static FUSED_F32_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

fn take_fused_f32_scratch(need: usize) -> Vec<f32> {
    let mut buf = FUSED_F32_SCRATCH.with(|cell| cell.replace(Vec::new()));
    if buf.len() < need {
        buf.resize(need, 0.0);
    }
    buf
}

fn release_fused_f32_scratch(buf: Vec<f32>) {
    FUSED_F32_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.capacity() < buf.capacity() {
            *slot = buf;
        }
    });
}

/// Apply one F32 unary op with exactly the semantics of the unfused
/// `nyx_tensor` F32 operator (same kernels for activations; the same f64
/// round-trip for neg/abs/sqrt and the same f32 `ln`).
fn apply_f32_unary(op: TensorUnaryOp, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    match op {
        TensorUnaryOp::Neg => {
            for i in 0..x.len() {
                // `nyx_tensor::neg` uses `unary_map(a, |x| -x)` on the F32
                // tensor, which widens to f64 and narrows back.
                out[i] = (-(x[i] as f64)) as f32;
            }
        }
        TensorUnaryOp::Abs => {
            for i in 0..x.len() {
                out[i] = ((x[i] as f64).abs()) as f32;
            }
        }
        TensorUnaryOp::Sqrt => {
            for i in 0..x.len() {
                out[i] = ((x[i] as f64).sqrt()) as f32;
            }
        }
        TensorUnaryOp::Exp => nyx_tensor::cpu::exp_f32(x, out),
        TensorUnaryOp::Log => {
            for i in 0..x.len() {
                out[i] = x[i].ln();
            }
        }
        TensorUnaryOp::Tanh => nyx_tensor::cpu::tanh_f32(x, out),
        TensorUnaryOp::Sigmoid => nyx_tensor::cpu::sigmoid_f32(x, out),
        TensorUnaryOp::Relu => nyx_tensor::cpu::relu_f32(x, out),
        TensorUnaryOp::Gelu => nyx_tensor::cpu::gelu_f32(x, out),
        TensorUnaryOp::Silu => nyx_tensor::cpu::silu_f32(x, out),
    }
}

/// Apply one F32 binary op with the exact unfused F32 operator semantics.
fn apply_f32_binary(op: TensorBinOp, a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), out.len());
    debug_assert_eq!(b.len(), out.len());
    match op {
        TensorBinOp::Add => nyx_tensor::cpu::binary_f32(nyx_tensor::cpu::F32BinOp::Add, a, b, out),
        TensorBinOp::Sub => nyx_tensor::cpu::binary_f32(nyx_tensor::cpu::F32BinOp::Sub, a, b, out),
        TensorBinOp::Mul => nyx_tensor::cpu::binary_f32(nyx_tensor::cpu::F32BinOp::Mul, a, b, out),
        TensorBinOp::Div => nyx_tensor::cpu::binary_f32(nyx_tensor::cpu::F32BinOp::Div, a, b, out),
        TensorBinOp::Pow => {
            for i in 0..out.len() {
                out[i] = a[i].powf(b[i]);
            }
        }
        TensorBinOp::Max => {
            for i in 0..out.len() {
                out[i] = a[i].max(b[i]);
            }
        }
        TensorBinOp::Min => {
            for i in 0..out.len() {
                out[i] = a[i].min(b[i]);
            }
        }
    }
}

/// Apply one F32 tensor-scalar op.  `nyx_tensor::scalar_op` casts the scalar
/// to f32 before dispatching, so the fused program stores `s as f32` at
/// compile time.
fn apply_f32_scalar(op: TensorScalarOp, s: f32, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    match op {
        TensorScalarOp::Add => {
            nyx_tensor::cpu::scalar_f32(nyx_tensor::cpu::F32BinOp::Add, x, s, out)
        }
        TensorScalarOp::Sub => {
            nyx_tensor::cpu::scalar_f32(nyx_tensor::cpu::F32BinOp::Sub, x, s, out)
        }
        TensorScalarOp::Mul => {
            nyx_tensor::cpu::scalar_f32(nyx_tensor::cpu::F32BinOp::Mul, x, s, out)
        }
        TensorScalarOp::Div => {
            nyx_tensor::cpu::scalar_f32(nyx_tensor::cpu::F32BinOp::Div, x, s, out)
        }
        TensorScalarOp::Pow => {
            for i in 0..out.len() {
                out[i] = x[i].powf(s);
            }
        }
    }
}

/// Apply F32 clamp with `nyx_tensor::clamp` semantics: `unary_map` widens to
/// f64, computes `x.max(min).min(max)` there, and narrows once to f32.
fn apply_f32_clamp(x: &[f32], lo: f64, hi: f64, out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    nyx_tensor::cpu::clamp_f32(x, lo, hi, out);
}

#[inline]
fn f32_cpu_bin(op: TensorBinOp) -> Option<nyx_tensor::cpu::F32BinOp> {
    match op {
        TensorBinOp::Add => Some(nyx_tensor::cpu::F32BinOp::Add),
        TensorBinOp::Sub => Some(nyx_tensor::cpu::F32BinOp::Sub),
        TensorBinOp::Mul => Some(nyx_tensor::cpu::F32BinOp::Mul),
        TensorBinOp::Div => Some(nyx_tensor::cpu::F32BinOp::Div),
        _ => None,
    }
}

#[inline]
fn f32_cpu_unary(op: TensorUnaryOp) -> nyx_tensor::cpu::F32UnaryOp {
    use nyx_tensor::cpu::F32UnaryOp as C;
    match op {
        TensorUnaryOp::Neg => C::Neg,
        TensorUnaryOp::Abs => C::Abs,
        TensorUnaryOp::Sqrt => C::Sqrt,
        TensorUnaryOp::Exp => C::Exp,
        TensorUnaryOp::Log => C::Log,
        TensorUnaryOp::Tanh => C::Tanh,
        TensorUnaryOp::Sigmoid => C::Sigmoid,
        TensorUnaryOp::Relu => C::Relu,
        TensorUnaryOp::Gelu => C::Gelu,
        TensorUnaryOp::Silu => C::Silu,
    }
}

/// Apply fused `unary(a[i] op b[i])` with the exact per-op semantics of the
/// unfused F32 binary and unary kernels.
fn apply_f32_bin_unary(
    bin: TensorBinOp,
    unary: TensorUnaryOp,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(a.len(), out.len());
    debug_assert_eq!(b.len(), out.len());
    let cb = f32_cpu_bin(bin).expect("fused F32 binary op is limited to arithmetic ops");
    nyx_tensor::cpu::fused_bin_unary_f32(cb, f32_cpu_unary(unary), a, b, out);
}

#[inline]
fn f32_bin_elem(op: TensorBinOp, a: f32, b: f32) -> f32 {
    match op {
        TensorBinOp::Add => a + b,
        TensorBinOp::Sub => a - b,
        TensorBinOp::Mul => a * b,
        TensorBinOp::Div => a / b,
        TensorBinOp::Pow => a.powf(b),
        TensorBinOp::Max => a.max(b),
        TensorBinOp::Min => a.min(b),
    }
}

#[inline]
fn f32_scalar_elem(op: TensorScalarOp, x: f32, s: f32) -> f32 {
    match op {
        TensorScalarOp::Add => x + s,
        TensorScalarOp::Sub => x - s,
        TensorScalarOp::Mul => x * s,
        TensorScalarOp::Div => x / s,
        TensorScalarOp::Pow => x.powf(s),
    }
}

#[inline]
fn f32_cpu_scalar(op: TensorScalarOp) -> nyx_tensor::cpu::F32ScalarOp {
    use nyx_tensor::cpu::F32ScalarOp as C;
    match op {
        TensorScalarOp::Add => C::Add,
        TensorScalarOp::Sub => C::Sub,
        TensorScalarOp::Mul => C::Mul,
        TensorScalarOp::Div => C::Div,
        TensorScalarOp::Pow => C::Pow,
    }
}

/// Apply fused `scalar(a[i] op b[i], s)` with the exact per-op semantics of
/// the unfused F32 kernels.
fn apply_f32_bin_scalar(
    bin: TensorBinOp,
    scalar: TensorScalarOp,
    s: f32,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(a.len(), out.len());
    debug_assert_eq!(b.len(), out.len());
    if let Some(cb) = f32_cpu_bin(bin) {
        nyx_tensor::cpu::fused_bin_scalar_f32(cb, f32_cpu_scalar(scalar), s, a, b, out);
        return;
    }
    for i in 0..out.len() {
        let t = f32_bin_elem(bin, a[i], b[i]);
        out[i] = f32_scalar_elem(scalar, t, s);
    }
}

/// Apply fused `a[i] op scalar(b[i], s)` with the exact per-op semantics of
/// the unfused F32 kernels.
fn apply_f32_scalar_bin(
    bin: TensorBinOp,
    scalar: TensorScalarOp,
    s: f32,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(a.len(), out.len());
    debug_assert_eq!(b.len(), out.len());
    if let Some(cb) = f32_cpu_bin(bin) {
        nyx_tensor::cpu::fused_scalar_bin_f32(cb, f32_cpu_scalar(scalar), s, a, b, out);
        return;
    }
    for i in 0..out.len() {
        let t = f32_scalar_elem(scalar, b[i], s);
        out[i] = f32_bin_elem(bin, a[i], t);
    }
}

/// Apply fused `clamp(a[i] op b[i], lo, hi)` with the exact f64 clamp
/// round-trip semantics of [`apply_f32_clamp`].
fn apply_f32_bin_clamp(bin: TensorBinOp, a: &[f32], b: &[f32], lo: f64, hi: f64, out: &mut [f32]) {
    debug_assert_eq!(a.len(), out.len());
    debug_assert_eq!(b.len(), out.len());
    if let Some(cb) = f32_cpu_bin(bin) {
        nyx_tensor::cpu::bin_clamp_f32(cb, a, b, lo, hi, out);
        return;
    }
    // Pow/Max/Min are scalar-only in the fused F32 binary path.
    for i in 0..out.len() {
        let t = f32_bin_elem(bin, a[i], b[i]);
        out[i] = ((t as f64).max(lo).min(hi)) as f32;
    }
}

/// Apply fused `second(first(x))` with the exact per-op semantics of the two
/// unfused F32 unary kernels.
fn apply_f32_unary_unary(first: TensorUnaryOp, second: TensorUnaryOp, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    nyx_tensor::cpu::fused_unary_unary_f32(f32_cpu_unary(first), f32_cpu_unary(second), x, out);
}

/// Resolve one F32 leaf for the tile at `flat` of length `len`.  `buf` is a
/// dedicated scratch slot owned by this input for the current tile and is
/// only written when the leaf needs materialising (scalar splat, wrapped
/// periodic tile or strided broadcast).
unsafe fn resolve_f32_leaf(
    leaf: &F32Leaf<'_>,
    access: &LeafAccess,
    out_shape: &[usize],
    flat: usize,
    len: usize,
    buf: *mut f32,
) -> *const f32 {
    match access {
        LeafAccess::Direct => match leaf {
            F32Leaf::F32(s) => s.as_ptr().add(flat),
            F32Leaf::Owned(v) => v.as_ptr().add(flat),
            F32Leaf::Scalar(value) => {
                let dst = unsafe { std::slice::from_raw_parts_mut(buf, len) };
                dst.fill(*value);
                buf
            }
        },
        LeafAccess::Scalar => {
            let value = match leaf {
                F32Leaf::Scalar(v) => *v,
                F32Leaf::F32(s) => s[0],
                F32Leaf::Owned(v) => v[0],
            };
            let dst = unsafe { std::slice::from_raw_parts_mut(buf, len) };
            dst.fill(value);
            buf
        }
        LeafAccess::Periodic(period) => {
            let period = *period;
            let off = flat % period;
            if off + len <= period {
                match leaf {
                    F32Leaf::F32(s) => return s.as_ptr().add(off),
                    F32Leaf::Owned(v) => return v.as_ptr().add(off),
                    F32Leaf::Scalar(_) => {}
                }
            }
            let dst = unsafe { std::slice::from_raw_parts_mut(buf, len) };
            leaf.load_periodic(period, flat, dst);
            buf
        }
        LeafAccess::Strided(st) => {
            let dst = unsafe { std::slice::from_raw_parts_mut(buf, len) };
            let src: &[f32] = match leaf {
                F32Leaf::F32(s) => s,
                F32Leaf::Owned(v) => v,
                F32Leaf::Scalar(v) => {
                    dst.fill(*v);
                    return buf;
                }
            };
            let ndim = out_shape.len();
            let mut idx_stack = [0usize; 8];
            let mut idx_heap: Vec<usize> = Vec::new();
            let idx: &mut [usize] = if ndim <= idx_stack.len() {
                &mut idx_stack[..ndim]
            } else {
                idx_heap.resize(ndim, 0);
                &mut idx_heap[..]
            };
            let mut rem = flat;
            for d in (0..ndim).rev() {
                let dim = out_shape[d];
                idx[d] = rem % dim;
                rem /= dim;
            }
            for j in 0..len {
                let mut off = 0usize;
                for d in 0..ndim {
                    off += idx[d] * st[d];
                }
                dst[j] = src[off];
                for d in (0..ndim).rev() {
                    idx[d] += 1;
                    if idx[d] < out_shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            buf
        }
    }
}

#[inline]
unsafe fn f32_imm<'a>(p: *const f32, len: usize) -> &'a [f32] {
    std::slice::from_raw_parts(p, len)
}

#[inline]
unsafe fn f32_mut<'a>(p: *mut f32, len: usize) -> &'a mut [f32] {
    std::slice::from_raw_parts_mut(p, len)
}

/// Execute one tile of an F32 pass program.  `slot_base` points to
/// `max_slots * FUSED_TILE` scratch values, `leaves[i]` to a length-`len`
/// contiguous f32 tile, and `out` to the writable output tile.  The compiler
/// guarantees every destination slot differs from all operand slots and leaf
/// scratch lives after the slot region; `out` is a fresh tensor allocation.
unsafe fn run_f32_passes(
    passes: &[F32Pass],
    slot_base: *mut f32,
    leaves: &[*const f32],
    out: *mut f32,
    len: usize,
) {
    let slot = |s: usize| -> *mut f32 { slot_base.add(s * FUSED_TILE) };
    for pass in passes {
        match *pass {
            F32Pass::UnaryLeafToSlot { op, input, dst } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_unary(op, x, o);
            }
            F32Pass::ScalarLeafToSlot { op, s, input, dst } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_scalar(op, s, x, o);
            }
            F32Pass::ClampLeafToSlot { lo, hi, input, dst } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_clamp(x, lo, hi, o);
            }
            F32Pass::BinLeafLeafToSlot { op, lhs, rhs, dst } => {
                let a = unsafe { f32_imm(leaves[lhs as usize], len) };
                let b = unsafe { f32_imm(leaves[rhs as usize], len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_binary(op, a, b, o);
            }
            F32Pass::BinLeafLeafUnaryToOut {
                bin,
                unary,
                lhs,
                rhs,
            } => {
                let a = unsafe { f32_imm(leaves[lhs as usize], len) };
                let b = unsafe { f32_imm(leaves[rhs as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_bin_unary(bin, unary, a, b, o);
            }
            F32Pass::BinLeafLeafScalarToOut {
                bin,
                scalar,
                s,
                lhs,
                rhs,
            } => {
                let a = unsafe { f32_imm(leaves[lhs as usize], len) };
                let b = unsafe { f32_imm(leaves[rhs as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_bin_scalar(bin, scalar, s, a, b, o);
            }
            F32Pass::BinLeafLeafClampToOut {
                bin,
                lhs,
                rhs,
                lo,
                hi,
            } => {
                let a = unsafe { f32_imm(leaves[lhs as usize], len) };
                let b = unsafe { f32_imm(leaves[rhs as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_bin_clamp(bin, a, b, lo, hi, o);
            }
            F32Pass::UnaryLeafUnaryToOut {
                first,
                second,
                input,
            } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_unary_unary(first, second, x, o);
            }
            F32Pass::BinSlotScalarLeafToOut {
                bin,
                scalar,
                s,
                slot: sl,
                leaf,
            } => {
                let a = unsafe { f32_imm(slot(sl) as *const f32, len) };
                let b = unsafe { f32_imm(leaves[leaf as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_scalar_bin(bin, scalar, s, a, b, o);
            }
            F32Pass::UnarySlotToSlot { op, src, dst } => {
                let x = unsafe { f32_imm(slot(src) as *const f32, len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_unary(op, x, o);
            }
            F32Pass::ScalarSlotToSlot { op, s, src, dst } => {
                let x = unsafe { f32_imm(slot(src) as *const f32, len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_scalar(op, s, x, o);
            }
            F32Pass::ClampSlotToSlot { lo, hi, src, dst } => {
                let x = unsafe { f32_imm(slot(src) as *const f32, len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_clamp(x, lo, hi, o);
            }
            F32Pass::BinSlotLeafToSlot { op, lhs, rhs, dst } => {
                let a = unsafe { f32_imm(slot(lhs) as *const f32, len) };
                let b = unsafe { f32_imm(leaves[rhs as usize], len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_binary(op, a, b, o);
            }
            F32Pass::BinLeafSlotToSlot { op, lhs, rhs, dst } => {
                let a = unsafe { f32_imm(leaves[lhs as usize], len) };
                let b = unsafe { f32_imm(slot(rhs) as *const f32, len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_binary(op, a, b, o);
            }
            F32Pass::BinSlotSlotToSlot { op, lhs, rhs, dst } => {
                let a = unsafe { f32_imm(slot(lhs) as *const f32, len) };
                let b = unsafe { f32_imm(slot(rhs) as *const f32, len) };
                let o = unsafe { f32_mut(slot(dst), len) };
                apply_f32_binary(op, a, b, o);
            }
            F32Pass::CopyLeafToOut { input } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                o.copy_from_slice(x);
            }
            F32Pass::UnaryLeafToOut { op, input } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_unary(op, x, o);
            }
            F32Pass::ScalarLeafToOut { op, s, input } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_scalar(op, s, x, o);
            }
            F32Pass::ClampLeafToOut { lo, hi, input } => {
                let x = unsafe { f32_imm(leaves[input as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_clamp(x, lo, hi, o);
            }
            F32Pass::BinLeafLeafToOut { op, lhs, rhs } => {
                let a = unsafe { f32_imm(leaves[lhs as usize], len) };
                let b = unsafe { f32_imm(leaves[rhs as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_binary(op, a, b, o);
            }
            F32Pass::UnarySlotToOut { op, src } => {
                let x = unsafe { f32_imm(slot(src) as *const f32, len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_unary(op, x, o);
            }
            F32Pass::ScalarSlotToOut { op, s, src } => {
                let x = unsafe { f32_imm(slot(src) as *const f32, len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_scalar(op, s, x, o);
            }
            F32Pass::ClampSlotToOut { lo, hi, src } => {
                let x = unsafe { f32_imm(slot(src) as *const f32, len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_clamp(x, lo, hi, o);
            }
            F32Pass::BinSlotLeafToOut { op, lhs, rhs } => {
                let a = unsafe { f32_imm(slot(lhs) as *const f32, len) };
                let b = unsafe { f32_imm(leaves[rhs as usize], len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_binary(op, a, b, o);
            }
            F32Pass::BinLeafSlotToOut { op, lhs, rhs } => {
                let a = unsafe { f32_imm(leaves[lhs as usize], len) };
                let b = unsafe { f32_imm(slot(rhs) as *const f32, len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_binary(op, a, b, o);
            }
            F32Pass::BinSlotSlotToOut { op, lhs, rhs } => {
                let a = unsafe { f32_imm(slot(lhs) as *const f32, len) };
                let b = unsafe { f32_imm(slot(rhs) as *const f32, len) };
                let o = unsafe { f32_mut(out, len) };
                apply_f32_binary(op, a, b, o);
            }
        }
    }
}

/// Evaluate a compiled all-F32 expression tile by tile.  Semantics match the
/// unfused `nyx_tensor` F32 operator chain exactly (per-op f32 wrapping of
/// intermediates, identical kernels and scalar tail twins), independent of
/// output length or hardware vector width.
fn eval_fused_f32_tiled(
    program: &F32PassProgram,
    leaves: &[F32Leaf<'_>],
    access: &[LeafAccess],
    out_shape: &[usize],
    n: usize,
) -> Result<Tensor> {
    let tile = choose_tile_len(access);
    let slot_count = program.max_slots;
    let need_slots = slot_count + leaves.len();
    let work_per_elem: usize = program.passes.iter().map(|p| f32_pass_work(*p)).sum();
    let team = fused_tile_team(n, tile, n.saturating_mul(work_per_elem));
    let tile_count = if n == 0 { 0 } else { (n + tile - 1) / tile };
    // SAFETY: every tile writes its disjoint range of the contiguous output
    // before the tensor is returned; `team > 1` joins all participants.
    let mut out = unsafe { Tensor::uninit_f32(out_shape) };
    {
        let dst = out.as_f32_slice_mut().expect("contiguous F32 output");
        let out_addr = dst.as_mut_ptr() as usize;
        // Per-tile body: uses only Sync references and the output address as
        // usize, so it can be invoked on any pool participant.  Each tile
        // receives its own scratch buffer and leaf pointer table.
        let run_one = |ti: usize, base: *mut f32, leaf_ptrs: &mut [*const f32]| {
            let flat = ti * tile;
            let len = (n - flat).min(tile);
            debug_assert!(len <= FUSED_TILE);
            for (i, leaf) in leaves.iter().enumerate() {
                let buf = unsafe { base.add((slot_count + i) * FUSED_TILE) };
                leaf_ptrs[i] =
                    unsafe { resolve_f32_leaf(leaf, &access[i], out_shape, flat, len, buf) };
            }
            // SAFETY: each slot destination is fresh/distinct from operand
            // slots, leaf scratch starts at `slot_count`, and `out` is a fresh
            // allocation disjoint from all inputs and scratch.
            unsafe {
                run_f32_passes(
                    &program.passes,
                    base,
                    &leaf_ptrs[..],
                    (out_addr as *mut f32).add(flat),
                    len,
                );
            }
        };
        if team <= 1 {
            let mut scratch = take_fused_f32_scratch(need_slots * FUSED_TILE);
            let base = scratch.as_mut_ptr();
            let mut leaf_stack = [std::ptr::null::<f32>(); 16];
            let mut leaf_heap: Vec<*const f32> = Vec::new();
            let leaf_ptrs: &mut [*const f32] = if leaves.len() <= leaf_stack.len() {
                &mut leaf_stack[..leaves.len()]
            } else {
                leaf_heap.resize(leaves.len(), std::ptr::null());
                &mut leaf_heap[..]
            };
            for ti in 0..tile_count {
                run_one(ti, base, leaf_ptrs);
            }
            release_fused_f32_scratch(scratch);
        } else {
            nyx_tensor::cpu::parallel_for(tile_count, team, |ti| {
                let mut scratch = take_fused_f32_scratch(need_slots * FUSED_TILE);
                let base = scratch.as_mut_ptr();
                let mut leaf_stack = [std::ptr::null::<f32>(); 16];
                let mut leaf_heap: Vec<*const f32> = Vec::new();
                let leaf_ptrs: &mut [*const f32] = if leaves.len() <= leaf_stack.len() {
                    &mut leaf_stack[..leaves.len()]
                } else {
                    leaf_heap.resize(leaves.len(), std::ptr::null());
                    &mut leaf_heap[..]
                };
                run_one(ti, base, leaf_ptrs);
                release_fused_f32_scratch(scratch);
            });
        }
    }
    Ok(out)
}

/// Evaluate one tile of an all-F32 expression tree using the same per-op F32
/// kernels as the pass program.  Used only when the compiled plan exceeds
/// `F32_SLOTS_MAX` live slots.
fn eval_f32_tree_tile(expr: &ElemExpr, leaves: &[*const f32], len: usize) -> Vec<f32> {
    match expr {
        ElemExpr::Input(i) => {
            // SAFETY: the caller resolved every referenced leaf to a readable
            // tile of at least `len` f32 values; the expression was validated
            // against the argument list before evaluation.
            unsafe { std::slice::from_raw_parts(leaves[*i as usize], len) }.to_vec()
        }
        ElemExpr::Const(_) => unreachable!("constant-bearing expressions use the f64 path"),
        ElemExpr::Unary(op, a) => {
            let x = eval_f32_tree_tile(a, leaves, len);
            let mut o = vec![0.0f32; len];
            apply_f32_unary(*op, &x, &mut o);
            o
        }
        ElemExpr::Scalar(op, s, a) => {
            let x = eval_f32_tree_tile(a, leaves, len);
            let mut o = vec![0.0f32; len];
            apply_f32_scalar(*op, *s as f32, &x, &mut o);
            o
        }
        ElemExpr::Clamp(a, lo, hi) => {
            let x = eval_f32_tree_tile(a, leaves, len);
            let mut o = vec![0.0f32; len];
            apply_f32_clamp(&x, *lo, *hi, &mut o);
            o
        }
        ElemExpr::Bin(op, a, b) => {
            let x = eval_f32_tree_tile(a, leaves, len);
            let y = eval_f32_tree_tile(b, leaves, len);
            let mut o = vec![0.0f32; len];
            apply_f32_binary(*op, &x, &y, &mut o);
            o
        }
    }
}

/// Tile-by-tile all-F32 tree evaluator used when an expression exceeds
/// `F32_SLOTS_MAX` live slots.  Every node applies the same per-op F32 kernel
/// as the pass program and the unfused tensor operator, so results stay
/// bit-identical to the unfused F32 chain.
fn eval_fused_f32_tree(
    expr: &ElemExpr,
    leaves: &[F32Leaf<'_>],
    access: &[LeafAccess],
    out_shape: &[usize],
    n: usize,
) -> Result<Tensor> {
    let tile = choose_tile_len(access);
    let leaf_count = leaves.len();
    let mut scratch = take_fused_f32_scratch(leaf_count * FUSED_TILE);
    // SAFETY: the tile loop below writes every element of the contiguous
    // output before the tensor is returned.
    let mut out = unsafe { Tensor::uninit_f32(out_shape) };
    {
        let dst = out.as_f32_slice_mut().expect("contiguous F32 output");
        let out_ptr = dst.as_mut_ptr();
        let base = scratch.as_mut_ptr();
        let mut leaf_stack = [std::ptr::null::<f32>(); 16];
        let mut leaf_heap: Vec<*const f32> = Vec::new();
        let leaf_ptrs: &mut [*const f32] = if leaf_count <= leaf_stack.len() {
            &mut leaf_stack[..leaf_count]
        } else {
            leaf_heap.resize(leaf_count, std::ptr::null());
            &mut leaf_heap[..]
        };
        let mut flat = 0usize;
        while flat < n {
            let len = (n - flat).min(tile);
            debug_assert!(len <= FUSED_TILE);
            for (i, leaf) in leaves.iter().enumerate() {
                let buf = unsafe { base.add(i * FUSED_TILE) };
                leaf_ptrs[i] =
                    unsafe { resolve_f32_leaf(leaf, &access[i], out_shape, flat, len, buf) };
            }
            let tile_out = eval_f32_tree_tile(expr, &leaf_ptrs[..], len);
            // SAFETY: `tile_out` has length `len`, the output has length `n`,
            // and `flat + len <= n`.
            unsafe {
                std::ptr::copy_nonoverlapping(tile_out.as_ptr(), out_ptr.add(flat), len);
            }
            flat += len;
        }
    }
    release_fused_f32_scratch(scratch);
    Ok(out)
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
/// When every operand tensor is F32, the output dtype is F32, and the
/// expression contains no `ElemExpr::Const`, each operation runs in F32 with
/// the same per-op kernels and scalar tail twins as the corresponding
/// unfused `nyx_tensor` F32 operator, so the fused result is bit-identical
/// to the unfused F32 chain.  All other expressions (F64 operands/results,
/// mixed dtypes, or expressions containing F64 constants) evaluate every
/// operation in f64 and round once to the output dtype.
///
/// Contiguous leaves are borrowed directly from tensor storage (F32 is
/// widened exactly while loading a tile on the f64 path); scalar broadcasts
/// carry a single value; periodic trailing broadcasts are borrowed or
/// materialised per tile; other broadcasting layouts and non-contiguous views
/// are materialised once in logical order.  The tiled vector evaluators share
/// thread-local scratch between calls; strided broadcasts on the f64 path use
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
    if out_dtype == DType::F32
        && compiled.used_inputs.iter().all(|&i| {
            args.get(i as usize)
                .is_some_and(|t| t.dtype() == DType::F32)
        })
    {
        match &compiled.f32_plan {
            F32Plan::Program(program) => {
                let (leaves, access) = prepare_f32_leaves(args, out_shape)?;
                return eval_fused_f32_tiled(program, &leaves, &access, out_shape, n);
            }
            F32Plan::Tree(expr) => {
                let (leaves, access) = prepare_f32_leaves(args, out_shape)?;
                return eval_fused_f32_tree(expr, &leaves, &access, out_shape, n);
            }
            F32Plan::F64Only => {}
        }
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
        Inst::MatMulBias { .. } => eval_matmul_bias(args[0], args[1], args[2])?,
        Inst::MatMulBiasAct { act, .. } => eval_matmul_bias_act(args[0], args[1], args[2], *act)?,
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
        Inst::SoftmaxScaled { axis, scale, .. } => eval_softmax_scaled(args[0], *scale, *axis)?,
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

/// Parity tests for the peephole fusion in `fuse_final_passes`: every fused
/// pass must produce bit-identical output to the same pass program with the
/// fusion disabled, across output/leaf dtypes, direct and periodic leaves,
/// partial vectors and scalar tails.
#[cfg(all(test, target_arch = "x86_64"))]
mod fusion_parity_tests {
    use super::*;

    fn unfused_program(expr: &ElemExpr) -> FusedPassProgram {
        let mut c = PassCompiler::new();
        assert!(
            c.compile_root(expr),
            "expression must fit the pass compiler"
        );
        FusedPassProgram {
            passes: c.passes,
            max_slots: c.next_slot,
        }
    }

    fn run_tiled(
        program: &FusedPassProgram,
        args: &[&Tensor],
        out_shape: &[usize],
        out_dtype: DType,
    ) -> Result<Tensor> {
        let (leaves, access) = prepare_fused_leaves(args, out_shape)?;
        let tiled = TiledFusedProgram {
            ops: Vec::new(),
            result_slot: 0,
            nslots: program.max_slots,
            passes: Some(program.clone()),
            chain: None,
        };
        fused_avx::try_eval_tiled(&tiled, &leaves, &access, out_shape, out_dtype)
            .expect("AVX tiled evaluator must be available in this test")
    }

    fn raw_bits(t: &Tensor) -> Vec<u64> {
        match t.dtype() {
            DType::F32 => t.to_vec_f32().iter().map(|v| v.to_bits() as u64).collect(),
            DType::F64 => t.to_vec_f64().iter().map(|v| v.to_bits()).collect(),
            other => panic!("unexpected output dtype {other:?}"),
        }
    }

    fn make_tensor(shape: &[usize], dtype: DType, seed: u64, specials: bool) -> Tensor {
        let n: usize = shape.iter().product();
        let special = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            0.0,
            1.0e-30,
            -1.0e-30,
            -25.0,
            -5.5,
            -1.0,
            0.5,
            5.5,
            25.0,
        ];
        let mut state = seed.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1);
        let vals: Vec<f64> = (0..n)
            .map(|i| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if specials && i < special.len() {
                    special[i]
                } else {
                    let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                    (u * 2.0 - 1.0) * 4.0
                }
            })
            .collect();
        if dtype == DType::F32 {
            let v: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
            Tensor::from_slice_f32(shape, &v).unwrap()
        } else {
            Tensor::from_slice_f64(shape, &vals).unwrap()
        }
    }

    fn input(i: u32) -> Box<ElemExpr> {
        Box::new(ElemExpr::Input(i))
    }

    fn bin(op: TensorBinOp, a: Box<ElemExpr>, b: Box<ElemExpr>) -> ElemExpr {
        ElemExpr::Bin(op, a, b)
    }

    #[test]
    fn fused_passes_match_unfused_passes_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let tanh_x = || Box::new(ElemExpr::Unary(TensorUnaryOp::Tanh, input(0)));
        let cases: Vec<(&str, ElemExpr)> = vec![
            (
                "relu(x + y)",
                ElemExpr::Unary(
                    TensorUnaryOp::Relu,
                    Box::new(bin(TensorBinOp::Add, input(0), input(1))),
                ),
            ),
            (
                "0.25 * (x * y)",
                ElemExpr::Scalar(
                    TensorScalarOp::Mul,
                    0.25,
                    Box::new(bin(TensorBinOp::Mul, input(0), input(1))),
                ),
            ),
            (
                "clamp(x - y, -1.25, 1.75)",
                ElemExpr::Clamp(
                    Box::new(bin(TensorBinOp::Sub, input(0), input(1))),
                    -1.25,
                    1.75,
                ),
            ),
            (
                "sigmoid(tanh(x))",
                ElemExpr::Unary(
                    TensorUnaryOp::Sigmoid,
                    Box::new(ElemExpr::Unary(TensorUnaryOp::Tanh, input(0))),
                ),
            ),
            (
                "max(tanh(x), 0.5 * y)",
                bin(
                    TensorBinOp::Max,
                    tanh_x(),
                    Box::new(ElemExpr::Scalar(TensorScalarOp::Mul, 0.5, input(1))),
                ),
            ),
            (
                "elem_chain (bin root)",
                bin(
                    TensorBinOp::Add,
                    Box::new(ElemExpr::Scalar(
                        TensorScalarOp::Mul,
                        1.25,
                        Box::new(ElemExpr::Unary(
                            TensorUnaryOp::Sigmoid,
                            Box::new(ElemExpr::Scalar(
                                TensorScalarOp::Add,
                                0.75,
                                Box::new(ElemExpr::Scalar(
                                    TensorScalarOp::Mul,
                                    0.5,
                                    Box::new(ElemExpr::Unary(TensorUnaryOp::Tanh, input(0))),
                                )),
                            )),
                        )),
                    )),
                    Box::new(ElemExpr::Const(0.1)),
                ),
            ),
            (
                "elem_chain (scalar root)",
                ElemExpr::Scalar(
                    TensorScalarOp::Add,
                    0.1,
                    Box::new(ElemExpr::Scalar(
                        TensorScalarOp::Mul,
                        1.25,
                        Box::new(ElemExpr::Unary(
                            TensorUnaryOp::Sigmoid,
                            Box::new(ElemExpr::Scalar(
                                TensorScalarOp::Add,
                                0.75,
                                Box::new(ElemExpr::Scalar(
                                    TensorScalarOp::Mul,
                                    0.5,
                                    Box::new(ElemExpr::Unary(TensorUnaryOp::Tanh, input(0))),
                                )),
                            )),
                        )),
                    )),
                ),
            ),
        ];

        // (fused passes, unfused passes): confirms the expected peephole
        // fired rather than silently comparing two identical programs.
        let expected_pass_counts = [(1, 2), (1, 2), (1, 2), (1, 2), (2, 3), (6, 6), (6, 6)];
        assert_eq!(cases.len(), expected_pass_counts.len());

        for (shape, bias_shape) in [
            (&[32usize, 512][..], &[512usize][..]),
            (&[7, 253][..], &[253][..]),
            (&[2, 5][..], &[5][..]),
            (&[3, 4, 5][..], &[5][..]),
        ] {
            for (ci, (name, expr)) in cases.iter().enumerate() {
                let fused = FusedPassProgram::compile(expr).expect("fused program");
                let unfused = unfused_program(expr);
                assert_eq!(
                    (fused.passes.len(), unfused.passes.len()),
                    expected_pass_counts[ci],
                    "{name}: unexpected pass counts fused={:?} unfused={:?}",
                    fused.passes,
                    unfused.passes
                );
                for out_dtype in [DType::F32, DType::F64] {
                    for x_dtype in [DType::F32, DType::F64] {
                        for y_dtype in [DType::F32, DType::F64] {
                            let x = make_tensor(shape, x_dtype, ci as u64 + 1, true);
                            let y_shape: &[usize] = if (ci + x_dtype as usize) % 2 == 0 {
                                shape
                            } else {
                                bias_shape
                            };
                            let y = make_tensor(y_shape, y_dtype, ci as u64 + 101, false);
                            let args = [&x, &y];
                            let f = run_tiled(&fused, &args, shape, out_dtype).unwrap();
                            let u = run_tiled(&unfused, &args, shape, out_dtype).unwrap();
                            let fb = raw_bits(&f);
                            let ub = raw_bits(&u);
                            assert_eq!(fb.len(), ub.len());
                            for (i, (a, b)) in fb.iter().zip(ub.iter()).enumerate() {
                                assert_eq!(
                                    a, b,
                                    "{name} shape={shape:?} bias={y_shape:?} out={out_dtype:?} x={x_dtype:?} y={y_dtype:?} element {i}: fused={:#x} unfused={:#x}",
                                    a, b
                                );
                            }
                        }
                    }
                }
            }
        }

        // Scalar (0-D) leaf through the fused binary+unary kernel.
        let expr = ElemExpr::Unary(
            TensorUnaryOp::Relu,
            Box::new(bin(TensorBinOp::Add, input(0), input(1))),
        );
        let fused = FusedPassProgram::compile(&expr).unwrap();
        let unfused = unfused_program(&expr);
        let x = make_tensor(&[3, 4, 5], DType::F64, 7, true);
        let s = Tensor::scalar(-0.75, DType::F64);
        for out_dtype in [DType::F32, DType::F64] {
            let f = run_tiled(&fused, &[&x, &s], &[3, 4, 5], out_dtype).unwrap();
            let u = run_tiled(&unfused, &[&x, &s], &[3, 4, 5], out_dtype).unwrap();
            assert_eq!(raw_bits(&f), raw_bits(&u));
        }
    }

    #[test]
    fn fused_chain_kernel_matches_general_pass_program_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let sigmoid_chain = || {
            ElemExpr::Scalar(
                TensorScalarOp::Add,
                0.1,
                Box::new(ElemExpr::Scalar(
                    TensorScalarOp::Mul,
                    1.25,
                    Box::new(ElemExpr::Unary(
                        TensorUnaryOp::Sigmoid,
                        Box::new(ElemExpr::Scalar(
                            TensorScalarOp::Add,
                            0.75,
                            Box::new(ElemExpr::Scalar(
                                TensorScalarOp::Mul,
                                0.5,
                                Box::new(ElemExpr::Unary(TensorUnaryOp::Tanh, input(0))),
                            )),
                        )),
                    )),
                )),
            )
        };
        let all_unary = ElemExpr::Unary(
            TensorUnaryOp::Silu,
            Box::new(ElemExpr::Unary(
                TensorUnaryOp::Gelu,
                Box::new(ElemExpr::Unary(
                    TensorUnaryOp::Relu,
                    Box::new(ElemExpr::Unary(
                        TensorUnaryOp::Sigmoid,
                        Box::new(ElemExpr::Unary(
                            TensorUnaryOp::Tanh,
                            Box::new(ElemExpr::Unary(
                                TensorUnaryOp::Exp,
                                Box::new(ElemExpr::Unary(
                                    TensorUnaryOp::Log,
                                    Box::new(ElemExpr::Unary(
                                        TensorUnaryOp::Sqrt,
                                        Box::new(ElemExpr::Unary(
                                            TensorUnaryOp::Abs,
                                            Box::new(ElemExpr::Unary(TensorUnaryOp::Neg, input(0))),
                                        )),
                                    )),
                                )),
                            )),
                        )),
                    )),
                )),
            )),
        );
        let all_scalar = ElemExpr::Clamp(
            Box::new(ElemExpr::Scalar(
                TensorScalarOp::Pow,
                1.5,
                Box::new(ElemExpr::Scalar(
                    TensorScalarOp::Div,
                    2.0,
                    Box::new(ElemExpr::Scalar(
                        TensorScalarOp::Sub,
                        -0.25,
                        Box::new(ElemExpr::Scalar(
                            TensorScalarOp::Add,
                            0.5,
                            Box::new(ElemExpr::Scalar(TensorScalarOp::Mul, 1.75, input(0))),
                        )),
                    )),
                )),
            )),
            f64::NAN,
            1.0,
        );
        let const_root = ElemExpr::Scalar(
            TensorScalarOp::Add,
            1.0,
            Box::new(ElemExpr::Clamp(Box::new(ElemExpr::Const(2.5)), -1.0, 2.0)),
        );
        let cases: Vec<(&str, ElemExpr)> = vec![
            ("sigmoid chain", sigmoid_chain()),
            ("all unary ops", all_unary),
            ("all scalar ops + NaN clamp bound", all_scalar),
            ("constant root", const_root),
        ];

        let check = |name: &str, expr: &ElemExpr, args: &[&Tensor], shape: &[usize], out: DType| {
            let plan = CompiledFusedExpr::compile(expr);
            assert!(
                plan.tiled.as_ref().and_then(|t| t.chain.as_ref()).is_some(),
                "{name}: expected the chain program to be selected"
            );
            let mut plain = plan.clone();
            if let Some(tiled) = plain.tiled.as_mut() {
                tiled.chain = None;
            }
            let got = eval_fused_compiled_refs(&plan, args, shape, out).unwrap();
            let want = eval_fused_compiled_refs(&plain, args, shape, out).unwrap();
            assert_eq!(
                raw_bits(&got),
                raw_bits(&want),
                "{name}: chain differs from pass program at shape={shape:?} out={out:?}"
            );
        };

        for (name, expr) in &cases {
            for shape in [&[32usize, 512][..], &[7, 253][..], &[2, 5][..], &[3][..]] {
                for x_dtype in [DType::F32, DType::F64] {
                    for out_dtype in [DType::F32, DType::F64] {
                        let x = make_tensor(shape, x_dtype, 17, true);
                        check(name, expr, &[&x], shape, out_dtype);
                    }
                }
            }
        }

        // Scalar and periodic leaf access patterns feed the same chain kernel.
        // The large periodic shape spans many 1024-element tiles, so each tile
        // re-materialises the periodic leaf before the chain runs.
        let bias_shape = [5usize];
        let small_shape = [7usize, 5];
        let large_shape = [2003usize, 5];
        for x_dtype in [DType::F32, DType::F64] {
            for out_dtype in [DType::F32, DType::F64] {
                let bias = make_tensor(&bias_shape, x_dtype, 23, true);
                for out_shape in [&small_shape[..], &large_shape[..]] {
                    check(
                        "periodic input",
                        &sigmoid_chain(),
                        &[&bias],
                        out_shape,
                        out_dtype,
                    );
                }
                let scalar = Tensor::scalar(0.375, x_dtype);
                check(
                    "scalar input",
                    &sigmoid_chain(),
                    &[&scalar],
                    &small_shape,
                    out_dtype,
                );
            }
        }

        // A chain rooted at a non-zero input index must read the matching
        // leaf, and an unused earlier leaf must not be materialised as input.
        let second_input = ElemExpr::Unary(TensorUnaryOp::Sigmoid, Box::new(ElemExpr::Input(1)));
        let shape = [13usize, 17];
        for x_dtype in [DType::F32, DType::F64] {
            let unused = make_tensor(&shape, x_dtype, 31, true);
            let used = make_tensor(&shape, x_dtype, 47, true);
            for out_dtype in [DType::F32, DType::F64] {
                check(
                    "input index 1",
                    &second_input,
                    &[&unused, &used],
                    &shape,
                    out_dtype,
                );
            }
        }
    }

    #[test]
    fn f32_slot_cap_falls_back_to_tiled_tree_with_identical_bits() {
        // t = Bin(Add, Bin(Mul, x, y), t) keeps one left-product slot live per
        // level, so 300 levels need ~301 live slots and exceed F32_SLOTS_MAX.
        let mut expr = bin(TensorBinOp::Mul, input(0), input(1));
        for _ in 0..300 {
            expr = bin(
                TensorBinOp::Add,
                Box::new(bin(TensorBinOp::Mul, input(0), input(1))),
                Box::new(expr),
            );
        }
        let expr = ElemExpr::Unary(TensorUnaryOp::Tanh, Box::new(expr));
        let plan = CompiledFusedExpr::compile(&expr);
        assert!(
            matches!(&plan.f32_plan, F32Plan::Tree(_)),
            "expected the slot cap to select the tiled F32 tree fallback"
        );
        let x = make_tensor(&[5, 7], DType::F32, 3, true);
        let y = make_tensor(&[5, 7], DType::F32, 11, true);
        let shape = [5usize, 7];
        let got = eval_fused_compiled_refs(&plan, &[&x, &y], &shape, DType::F32).unwrap();
        fn eval_tree(expr: &ElemExpr, args: &[&Tensor]) -> Tensor {
            match expr {
                ElemExpr::Input(i) => args[*i as usize].clone(),
                ElemExpr::Unary(op, a) => eval_tensor_unary(*op, &eval_tree(a, args)).unwrap(),
                ElemExpr::Bin(op, a, b) => {
                    eval_tensor_bin(*op, &eval_tree(a, args), &eval_tree(b, args)).unwrap()
                }
                _ => unreachable!("test expression only uses inputs, bin and unary"),
            }
        }
        let want = eval_tree(&expr, &[&x, &y]);
        assert_eq!(raw_bits(&got), raw_bits(&want));
    }
}
