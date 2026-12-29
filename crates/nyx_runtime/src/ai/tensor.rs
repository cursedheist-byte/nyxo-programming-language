//! Tensors, variables and differentiable operations for `nyx_ai`.

#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;

use nyx_autograd::ops as A;
use nyx_autograd::{is_grad_enabled, no_grad, NoGradGuard, Var};
use nyx_tensor::ops::{self as T, CompareKind};
use nyx_tensor::{DType, Device, Tensor};

use super::{
    aerr, as_bool, as_dtype, as_f64, as_i64, as_isize, as_shape, as_string, as_usize, default_seed,
    dict_of, kwarg, method_value, native_rc, new_native, next_seed, opt_arg, opt_dtype, req_arg,
    set_default_seed, shape_from_args, terr, value_to_usize_list,
};
use crate::interp::Interp;
use crate::value::{NyxError, Value};

// ---------------------------------------------------------------------------
// Wrapping and unwrapping
// ---------------------------------------------------------------------------

pub fn wrap_tensor(t: Tensor) -> Value {
    new_native("Tensor", "Tensor", "nyx_ai", Rc::new(t))
}

pub fn wrap_var(v: Var) -> Value {
    new_native("Var", "Var", "nyx_ai", Rc::new(v))
}

/// The tensor payload if `value` is a native `Tensor` (not a `Var`).
pub fn as_plain_tensor(v: &Value) -> Option<Tensor> {
    native_rc::<Tensor>(v).map(|rc| (*rc).clone())
}

/// The tensor payload of a native `Tensor` or `Var` (detached data for `Var`).
pub fn as_tensor(v: &Value) -> Option<Tensor> {
    if let Some(t) = as_plain_tensor(v) {
        return Some(t);
    }
    native_rc::<Var>(v).map(|rc| rc.data())
}

pub fn as_var(v: &Value) -> Option<Var> {
    if let Some(vr) = native_rc::<Var>(v) {
        return Some((*vr).clone());
    }
    as_plain_tensor(v).map(Var::leaf)
}

pub fn is_var(v: &Value) -> bool {
    native_rc::<Var>(v).is_some()
}

pub fn is_tensor_like(v: &Value) -> bool {
    native_rc::<Tensor>(v).is_some() || native_rc::<Var>(v).is_some()
}

fn seq_items(v: &Value) -> Option<Vec<Value>> {
    match v {
        Value::List(items) => Some(items.borrow().clone()),
        Value::Tuple(items) => Some(items.as_ref().clone()),
        _ => None,
    }
}

fn is_scalar_value(v: &Value) -> bool {
    matches!(
        v,
        Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Big(_)
    )
}

fn scalar_f64(v: &Value, what: &str) -> Result<f64, NyxError> {
    as_f64(v, what)
}

/// Shape and flat float data of a nested list/scalar value.
fn nested_f64(
    v: &Value,
    dims: &mut Vec<usize>,
    out: &mut Vec<f64>,
    depth: usize,
) -> Result<(), NyxError> {
    if let Some(items) = seq_items(v) {
        if dims.len() == depth {
            dims.push(items.len());
        } else if dims[depth] != items.len() {
            return Err(NyxError::value_error(format!(
                "ragged nested sequence: expected {} elements at depth {}, got {}",
                dims[depth],
                depth,
                items.len()
            )));
        }
        for item in &items {
            nested_f64(item, dims, out, depth + 1)?;
        }
        Ok(())
    } else if is_scalar_value(v) {
        if dims.len() > depth {
            return Err(NyxError::value_error(
                "ragged nested sequence: scalar mixed with sequence".to_string(),
            ));
        }
        out.push(scalar_f64(v, "tensor element")?);
        Ok(())
    } else {
        Err(NyxError::type_error(format!(
            "cannot convert '{}' to a tensor",
            v.type_name()
        )))
    }
}

/// Shape and exact integer data when the value is built only from ints/bools.
fn nested_i64(v: &Value, dims: &mut Vec<usize>, out: &mut Vec<i64>, depth: usize) -> Option<()> {
    if let Some(items) = seq_items(v) {
        if dims.len() == depth {
            dims.push(items.len());
        } else if dims[depth] != items.len() {
            return None;
        }
        for item in &items {
            nested_i64(item, dims, out, depth + 1)?;
        }
        Some(())
    } else {
        match v {
            Value::Int(n) => {
                out.push(*n);
                Some(())
            }
            Value::Bool(b) => {
                out.push(*b as i64);
                Some(())
            }
            _ => None,
        }
    }
}

/// Build a tensor from flat float data, keeping integer/bool buffers exact.
pub fn tensor_from_f64(shape: &[usize], vals: &[f64], dtype: DType) -> Result<Tensor, NyxError> {
    match dtype {
        DType::Bool => {
            let b: Vec<bool> = vals.iter().map(|&x| x != 0.0).collect();
            Tensor::from_slice_bool(shape, &b).map_err(terr)
        }
        DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::U8 | DType::U32 => {
            let iv: Vec<i64> = vals.iter().map(|&x| x as i64).collect();
            Ok(Tensor::from_slice_i64(shape, &iv)
                .map_err(terr)?
                .cast(dtype))
        }
        _ => Tensor::from_slice_with_dtype(shape, vals, dtype).map_err(terr),
    }
}

/// Convert a NYXO value (tensor, var, scalar or nested list) into a tensor.
/// When `dtype` is `None`: floats default to `float32`, pure int/bool data to
/// `int64`.
pub fn value_to_tensor(v: &Value, dtype: Option<DType>) -> Result<Tensor, NyxError> {
    if let Some(t) = as_tensor(v) {
        return Ok(match dtype {
            Some(dt) if dt != t.dtype() => t.cast(dt),
            _ => t,
        });
    }
    if is_scalar_value(v) || seq_items(v).is_some() {
        let mut dims = Vec::new();
        let mut ints = Vec::new();
        let pure_int = nested_i64(v, &mut dims, &mut ints, 0).is_some();
        if pure_int {
            let dt = dtype.unwrap_or(DType::I64);
            let mut t = Tensor::from_slice_i64(&dims, &ints).map_err(terr)?;
            if dt != DType::I64 {
                if dt == DType::Bool {
                    let b: Vec<bool> = ints.iter().map(|&x| x != 0).collect();
                    t = Tensor::from_slice_bool(&dims, &b).map_err(terr)?;
                } else if dt.is_float() {
                    let f: Vec<f64> = ints.iter().map(|&x| x as f64).collect();
                    t = Tensor::from_slice_with_dtype(&dims, &f, dt).map_err(terr)?;
                } else {
                    t = t.cast(dt);
                }
            }
            return Ok(t);
        }
        let mut dims = Vec::new();
        let mut vals = Vec::new();
        nested_f64(v, &mut dims, &mut vals, 0)?;
        let dt = dtype.unwrap_or(DType::F32);
        return tensor_from_f64(&dims, &vals, dt);
    }
    Err(NyxError::type_error(format!(
        "expected a tensor, variable, number or nested list, got '{}'",
        v.type_name()
    )))
}

/// Convert a value to an `int64` tensor of token indices.
pub fn value_to_ids(v: &Value) -> Result<Tensor, NyxError> {
    let t = value_to_tensor(v, None)?;
    let t = if t.dtype() == DType::I64 {
        t.contiguous()
    } else {
        t.cast(DType::I64).contiguous()
    };
    Ok(t)
}

/// Convert a tensor to nested NYXO lists (or a scalar for 0-D tensors).
pub fn tensor_to_value(t: &Tensor) -> Value {
    let shape = t.shape().to_vec();
    let c = t.contiguous();
    if shape.is_empty() {
        return match c.dtype() {
            DType::Bool => Value::Bool(c.to_vec_bool().first().copied().unwrap_or(false)),
            dt if dt.is_int() => Value::Int(c.to_vec_i64().first().copied().unwrap_or(0)),
            _ => Value::Float(c.to_vec_f64().first().copied().unwrap_or(0.0)),
        };
    }
    match c.dtype() {
        DType::Bool => build_nested(
            &shape,
            0,
            &c.to_vec_bool()
                .iter()
                .map(|&b| Value::Bool(b))
                .collect::<Vec<_>>(),
            &mut 0,
        ),
        dt if dt.is_int() => build_nested(
            &shape,
            0,
            &c.to_vec_i64()
                .iter()
                .map(|&n| Value::Int(n))
                .collect::<Vec<_>>(),
            &mut 0,
        ),
        dt => {
            let f = if dt == DType::F64 {
                c.to_vec_f64()
            } else {
                c.to_vec_f64()
            };
            build_nested(
                &shape,
                0,
                &f.iter().map(|&x| Value::Float(x)).collect::<Vec<_>>(),
                &mut 0,
            )
        }
    }
}

fn build_nested(shape: &[usize], depth: usize, flat: &[Value], cursor: &mut usize) -> Value {
    if depth == shape.len() {
        let v = flat.get(*cursor).cloned().unwrap_or(Value::None);
        *cursor += 1;
        return v;
    }
    let mut items = Vec::with_capacity(shape[depth]);
    for _ in 0..shape[depth] {
        items.push(build_nested(shape, depth + 1, flat, cursor));
    }
    Value::list(items)
}

fn fmt_f64(x: f64) -> String {
    if x == x.trunc() && x.abs() < 1e15 {
        format!("{:.1}", x)
    } else {
        format!("{}", x)
    }
}

fn fmt_tensor_data(t: &Tensor) -> String {
    let shape = t.shape();
    let n = t.numel();
    if n == 0 {
        return match shape {
            &[0] => "[]".to_string(),
            _ => format!("<empty shape={:?}>", shape),
        };
    }
    let c = t.contiguous();
    let cells: Vec<String> = match c.dtype() {
        DType::Bool => c
            .to_vec_bool()
            .iter()
            .map(|&b| if b { "True".into() } else { "False".into() })
            .collect(),
        dt if dt.is_int() => c.to_vec_i64().iter().map(|&v| v.to_string()).collect(),
        _ => c.to_vec_f64().iter().map(|&x| fmt_f64(x)).collect(),
    };
    if n > 256 {
        let head: Vec<String> = cells.iter().take(24).cloned().collect();
        return format!(
            "shape={:?} [{} ... {} more]",
            shape,
            head.join(", "),
            n - 24
        );
    }
    fn rec(shape: &[usize], cells: &[String], depth: usize, pos: &mut usize) -> String {
        if depth == shape.len() {
            let s = cells.get(*pos).cloned().unwrap_or_default();
            *pos += 1;
            return s;
        }
        let mut parts = Vec::with_capacity(shape[depth]);
        for _ in 0..shape[depth] {
            parts.push(rec(shape, cells, depth + 1, pos));
        }
        format!("[{}]", parts.join(", "))
    }
    let mut pos = 0;
    if shape.is_empty() {
        cells[0].clone()
    } else {
        rec(shape, &cells, 0, &mut pos)
    }
}

fn repr_tensor(t: &Tensor) -> String {
    format!("tensor({}, dtype={})", fmt_tensor_data(t), t.dtype().name())
}

fn repr_var(v: &Var) -> String {
    format!(
        "var({}, dtype={}, requires_grad={})",
        fmt_tensor_data(&v.data()),
        v.dtype().name(),
        if v.requires_grad() { "True" } else { "False" }
    )
}

/// A scalar `Var` with a shape broadcastable against `like`.
fn scalar_var_like(like: &Var, s: f64) -> Var {
    let dtype = if like.dtype().is_float() {
        like.dtype()
    } else {
        DType::F64
    };
    Var::leaf(Tensor::scalar(s, dtype))
}

fn scalar_f64_opt(v: &Value) -> Option<f64> {
    match v {
        Value::Int(n) => Some(*n as f64),
        Value::Float(f) => Some(*f),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Big(_) => as_f64(v, "number").ok(),
        _ => None,
    }
}

fn unary_result(
    a: &Value,
    t_op: impl FnOnce(&Tensor) -> Result<Tensor, nyx_tensor::TensorError>,
    a_op: impl FnOnce(&Var) -> Result<Var, nyx_autograd::AutogradError>,
) -> Result<Value, NyxError> {
    if let Some(v) = as_var_opt(a) {
        a_op(&v).map(wrap_var).map_err(aerr)
    } else {
        let t = as_plain_tensor(a).ok_or_else(|| {
            NyxError::type_error(format!(
                "expected a tensor or variable, got '{}'",
                a.type_name()
            ))
        })?;
        t_op(&t).map(wrap_tensor).map_err(terr)
    }
}

fn as_var_opt(v: &Value) -> Option<Var> {
    if is_var(v) {
        as_var(v)
    } else {
        None
    }
}

fn unary_tensor(a: &Value) -> Result<Tensor, NyxError> {
    as_plain_tensor(a)
        .ok_or_else(|| NyxError::type_error(format!("expected a Tensor, got '{}'", a.type_name())))
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

/// Elementwise binary op on a Var and a scalar (or a reflected scalar).
fn var_scalar(op: &str, v: &Var, s: f64, reflected: bool) -> Result<Var, NyxError> {
    let r = match (op, reflected) {
        ("add", _) => A::add_scalar(v, s),
        ("sub", false) => A::sub_scalar(v, s),
        ("sub", true) => A::add_scalar(&A::neg(v).map_err(aerr)?, s),
        ("mul", _) => A::mul_scalar(v, s),
        ("div", false) => A::div_scalar(v, s),
        ("div", true) => A::div(&scalar_var_like(v, s), v),
        ("pow", false) => A::pow_scalar(v, s),
        ("pow", true) => {
            if s <= 0.0 {
                return Err(NyxError::value_error(format!(
                    "base must be positive for a variable exponent, got {}",
                    s
                )));
            }
            let e = A::mul_scalar(&A::log(v).map_err(aerr)?, s.ln()).map_err(aerr)?;
            A::exp(&e)
        }
        ("maximum", _) => A::maximum(&Var::leaf(Tensor::full(&v.shape(), s, v.dtype())), v),
        ("minimum", _) => A::maximum(
            &A::neg(&Var::leaf(Tensor::full(&v.shape(), -s, v.dtype()))).map_err(aerr)?,
            &A::neg(v).map_err(aerr)?,
        ),
        _ => {
            return Err(NyxError::type_error(format!(
                "unsupported operator '{}'",
                op
            )))
        }
    };
    r.map_err(aerr)
}

fn tensor_scalar(op: &str, t: &Tensor, s: f64, reflected: bool) -> Result<Tensor, NyxError> {
    let r = match (op, reflected) {
        ("add", _) => T::add_scalar(t, s),
        ("sub", false) => T::sub_scalar(t, s),
        ("sub", true) => T::add_scalar(&T::neg(t).map_err(terr)?, s),
        ("mul", _) => T::mul_scalar(t, s),
        ("div", false) => T::div_scalar(t, s),
        ("div", true) => {
            let dt = if t.dtype().is_float() {
                t.dtype()
            } else {
                DType::F64
            };
            let vals: Vec<f64> = t.to_vec_f64().iter().map(|&x| s / x).collect();
            return tensor_from_f64(t.shape(), &vals, dt);
        }
        ("pow", false) => T::pow_scalar(t, s),
        ("pow", true) => {
            let dt = if t.dtype().is_float() {
                t.dtype()
            } else {
                DType::F64
            };
            let c = t.contiguous();
            let vals: Vec<f64> = c.to_vec_f64().iter().map(|&x| s.powf(x)).collect();
            return tensor_from_f64(c.shape(), &vals, dt);
        }
        ("maximum", _) => {
            let c = t.contiguous();
            let vals: Vec<f64> = c.to_vec_f64().iter().map(|&x| x.max(s)).collect();
            return tensor_from_f64(c.shape(), &vals, t.dtype());
        }
        ("minimum", _) => {
            let c = t.contiguous();
            let vals: Vec<f64> = c.to_vec_f64().iter().map(|&x| x.min(s)).collect();
            return tensor_from_f64(c.shape(), &vals, t.dtype());
        }
        _ => {
            return Err(NyxError::type_error(format!(
                "unsupported operator '{}'",
                op
            )))
        }
    };
    r.map_err(terr)
}

fn binary_values(op: &str, a: &Value, b: &Value) -> Result<Value, NyxError> {
    // Python scalar on either side.
    let sa = scalar_f64_opt(a);
    let sb = scalar_f64_opt(b);
    match (sa, sb) {
        (Some(x), Some(y)) => {
            let r = match op {
                "add" => x + y,
                "sub" => x - y,
                "mul" => x * y,
                "div" => {
                    if y == 0.0 {
                        return Err(NyxError::zero_division());
                    }
                    x / y
                }
                "pow" => x.powf(y),
                "maximum" => x.max(y),
                "minimum" => x.min(y),
                _ => {
                    return Err(NyxError::type_error(format!(
                        "unsupported operator '{}'",
                        op
                    )))
                }
            };
            return Ok(Value::Float(r));
        }
        (Some(s), None) => {
            if let Some(v) = as_var_opt(b) {
                return var_scalar(op, &v, s, true).map(wrap_var);
            }
            let t = value_to_tensor(b, None)?;
            return tensor_scalar(op, &t, s, true).map(wrap_tensor);
        }
        (None, Some(s)) => {
            if let Some(v) = as_var_opt(a) {
                return var_scalar(op, &v, s, false).map(wrap_var);
            }
            let t = value_to_tensor(a, None)?;
            return tensor_scalar(op, &t, s, false).map(wrap_tensor);
        }
        (None, None) => {}
    }
    let any_var = is_var(a) || is_var(b);
    let va = as_var(a).ok_or_else(|| {
        NyxError::type_error(format!(
            "expected a tensor or number, got '{}'",
            a.type_name()
        ))
    })?;
    let vb = as_var(b).ok_or_else(|| {
        NyxError::type_error(format!(
            "expected a tensor or number, got '{}'",
            b.type_name()
        ))
    })?;
    if any_var {
        let r = match op {
            "add" => A::add(&va, &vb),
            "sub" => A::sub(&va, &vb),
            "mul" => A::mul(&va, &vb),
            "div" => A::div(&va, &vb),
            "pow" => A::pow(&va, &vb),
            "maximum" => A::maximum(&va, &vb),
            "minimum" => A::maximum(&A::neg(&va).map_err(aerr)?, &A::neg(&vb).map_err(aerr)?),
            _ => {
                return Err(NyxError::type_error(format!(
                    "unsupported operator '{}'",
                    op
                )))
            }
        };
        return r.map(wrap_var).map_err(aerr);
    }
    let ta = value_to_tensor(a, None)?;
    let tb = value_to_tensor(b, None)?;
    let r = match op {
        "add" => T::add(&ta, &tb),
        "sub" => T::sub(&ta, &tb),
        "mul" => T::mul(&ta, &tb),
        "div" => T::div(&ta, &tb),
        "pow" => T::pow(&ta, &tb),
        "maximum" => T::maximum(&ta, &tb),
        "minimum" => T::minimum(&ta, &tb),
        _ => {
            return Err(NyxError::type_error(format!(
                "unsupported operator '{}'",
                op
            )))
        }
    };
    r.map(wrap_tensor).map_err(terr)
}

fn matmul_values(a: &Value, b: &Value) -> Result<Value, NyxError> {
    let any_var = is_var(a) || is_var(b);
    let va = as_var(a).ok_or_else(|| {
        NyxError::type_error(format!("matmul expects tensors, got '{}'", a.type_name()))
    })?;
    let vb = as_var(b).ok_or_else(|| {
        NyxError::type_error(format!("matmul expects tensors, got '{}'", b.type_name()))
    })?;
    if any_var {
        A::matmul(&va, &vb).map(wrap_var).map_err(aerr)
    } else {
        T::matmul(&va.data(), &vb.data())
            .map(wrap_tensor)
            .map_err(terr)
    }
}

/// Compare two scalar tensors as floats.  Used by ordering dunders.
fn scalar_cmp(a: &Value, b: &Value) -> Result<(f64, f64), NyxError> {
    let ta = as_tensor(a).ok_or_else(|| NyxError::type_error("comparison requires tensors"))?;
    let tb = as_tensor(b).ok_or_else(|| NyxError::type_error("comparison requires tensors"))?;
    if ta.numel() != 1 || tb.numel() != 1 {
        return Err(NyxError::value_error(
            "ordering tensors with '<' requires scalar (one-element) tensors; use lt/le/gt/ge for elementwise comparison".to_string(),
        ));
    }
    Ok((ta.item_f64().map_err(terr)?, tb.item_f64().map_err(terr)?))
}

// ---------------------------------------------------------------------------
// Indexing
// ---------------------------------------------------------------------------

fn normalize_index(i: i64, len: usize, what: &str) -> Result<usize, NyxError> {
    let n = len as i64;
    let j = if i < 0 { i + n } else { i };
    if j < 0 || j >= n {
        return Err(NyxError::new(
            "IndexError",
            format!("{} index {} out of range for size {}", what, i, len),
        ));
    }
    Ok(j as usize)
}

fn slice_bounds(lo: Option<i64>, hi: Option<i64>, len: usize) -> (usize, usize) {
    let n = len as i64;
    let norm = |v: i64| -> i64 {
        let x = if v < 0 { v + n } else { v };
        x.clamp(0, n)
    };
    let start = norm(lo.unwrap_or(0));
    let end = norm(hi.unwrap_or(n));
    if end < start {
        (start as usize, start as usize)
    } else {
        (start as usize, end as usize)
    }
}

fn index_select_tensor(t: &Tensor, dim: usize, indices: &[usize]) -> Result<Tensor, NyxError> {
    if dim >= t.ndim() {
        return Err(NyxError::new(
            "IndexError",
            format!("dimension {} out of range for {}-D tensor", dim, t.ndim()),
        ));
    }
    let shape = t.shape().to_vec();
    let outer: usize = shape[..dim].iter().product();
    let axis = shape[dim];
    let inner: usize = shape[dim + 1..].iter().product();
    let c = t.contiguous();
    let mut new_shape = shape.clone();
    new_shape[dim] = indices.len();
    if c.dtype().is_int() || c.dtype() == DType::Bool {
        let src_i = c.to_vec_i64();
        let mut out_i = Vec::with_capacity(indices.len() * outer * inner);
        for o in 0..outer {
            for &ix in indices {
                let base = (o * axis + ix) * inner;
                out_i.extend_from_slice(&src_i[base..base + inner]);
            }
        }
        if c.dtype() == DType::Bool {
            let b: Vec<bool> = out_i.iter().map(|&x| x != 0).collect();
            return Tensor::from_slice_bool(&new_shape, &b).map_err(terr);
        }
        return Ok(Tensor::from_slice_i64(&new_shape, &out_i)
            .map_err(terr)?
            .cast(c.dtype()));
    }
    let src = c.to_vec_f64();
    let mut out = Vec::with_capacity(indices.len() * outer * inner);
    for o in 0..outer {
        for &ix in indices {
            let base = (o * axis + ix) * inner;
            out.extend_from_slice(&src[base..base + inner]);
        }
    }
    tensor_from_f64(&new_shape, &out, c.dtype())
}

fn gather_var(v: &Var, dim: usize, indices: &[usize]) -> Result<Var, NyxError> {
    if dim == 0 && indices.len() == 1 {
        return A::select(v, 0, indices[0]).map_err(aerr);
    }
    let shape = v.shape();
    if dim >= shape.len() {
        return Err(NyxError::new(
            "IndexError",
            format!("dimension {} out of range", dim),
        ));
    }
    let mut parts: Vec<Var> = Vec::with_capacity(indices.len());
    for &ix in indices {
        parts.push(A::select(v, dim, ix).map_err(aerr)?);
    }
    if parts.is_empty() {
        return Err(NyxError::value_error(
            "cannot index with an empty selection on a variable".to_string(),
        ));
    }
    A::stack(&parts, dim as isize).map_err(aerr)
}

fn index_tensor_value(t: &Tensor, index: &Value) -> Result<Tensor, NyxError> {
    match index {
        Value::Int(i) => {
            if t.ndim() == 0 {
                return Err(NyxError::new("IndexError", "cannot index a 0-D tensor"));
            }
            let ix = normalize_index(*i, t.shape()[0], "tensor")?;
            t.select(0, ix).map_err(terr)
        }
        Value::Bool(b) => {
            let ix = *b as usize;
            if t.ndim() == 0 || ix >= t.shape()[0] {
                return Err(NyxError::new("IndexError", "boolean index out of range"));
            }
            t.select(0, ix).map_err(terr)
        }
        Value::Slice(lo, hi, st) => {
            if t.ndim() == 0 {
                return Err(NyxError::new("IndexError", "cannot slice a 0-D tensor"));
            }
            let len = t.shape()[0];
            let step = st.unwrap_or(1);
            if step == 0 {
                return Err(NyxError::value_error("slice step cannot be zero"));
            }
            if step == 1 {
                let (start, end) = slice_bounds(*lo, *hi, len);
                if end == start {
                    let mut shape = t.shape().to_vec();
                    shape[0] = 0;
                    return tensor_from_f64(&shape, &[], t.dtype());
                }
                return t.narrow(0, start, end - start).map_err(terr);
            }
            let mut idx = Vec::new();
            let n = len as i64;
            if step > 0 {
                let s = lo.unwrap_or(0);
                let s = if s < 0 { s + n } else { s };
                let e = hi.unwrap_or(n);
                let e = if e < 0 { e + n } else { e };
                let s = s.clamp(0, n);
                let e = e.clamp(0, n);
                let mut i = s;
                while i < e {
                    idx.push(i as usize);
                    i += step;
                }
            } else {
                let s = lo.unwrap_or(n - 1);
                let s = if s < 0 { s + n } else { s };
                let e = hi.unwrap_or(-n - 1);
                let e = if e < 0 { e + n } else { e };
                let s = s.clamp(-1, n - 1);
                let e = e.clamp(-1, n - 1);
                let mut i = s;
                while i > e {
                    idx.push(i as usize);
                    i += step;
                }
            }
            index_select_tensor(t, 0, &idx)
        }
        Value::Tuple(items) => {
            let mut cur = t.clone();
            let mut dim = 0usize;
            for item in items.iter() {
                match item {
                    Value::Int(i) => {
                        if dim >= cur.ndim() {
                            return Err(NyxError::new("IndexError", "too many indices for tensor"));
                        }
                        let ix = normalize_index(*i, cur.shape()[dim], "tensor")?;
                        cur = cur.select(dim, ix).map_err(terr)?;
                    }
                    Value::Slice(lo, hi, st) => {
                        if dim >= cur.ndim() {
                            return Err(NyxError::new("IndexError", "too many indices for tensor"));
                        }
                        if st.unwrap_or(1) != 1 {
                            return Err(NyxError::value_error(
                                "stepped slices inside multi-dimensional indexing are not supported; slice one dimension at a time".to_string(),
                            ));
                        }
                        let (start, end) = slice_bounds(*lo, *hi, cur.shape()[dim]);
                        if end > start {
                            cur = cur.narrow(dim, start, end - start).map_err(terr)?;
                        }
                        dim += 1;
                    }
                    Value::None => dim += 1,
                    other => {
                        return Err(NyxError::type_error(format!(
                            "unsupported tensor index type '{}'",
                            other.type_name()
                        )))
                    }
                }
            }
            Ok(cur)
        }
        other => Err(NyxError::type_error(format!(
            "unsupported tensor index type '{}'",
            other.type_name()
        ))),
    }
}

fn index_var_value(v: &Var, index: &Value) -> Result<Var, NyxError> {
    match index {
        Value::Int(i) => {
            if v.ndim() == 0 {
                return Err(NyxError::new("IndexError", "cannot index a 0-D variable"));
            }
            let ix = normalize_index(*i, v.shape()[0], "tensor")?;
            A::select(v, 0, ix).map_err(aerr)
        }
        Value::Slice(lo, hi, st) => {
            if v.ndim() == 0 {
                return Err(NyxError::new("IndexError", "cannot slice a 0-D variable"));
            }
            let len = v.shape()[0];
            let step = st.unwrap_or(1);
            if step == 0 {
                return Err(NyxError::value_error("slice step cannot be zero"));
            }
            if step == 1 {
                let (start, end) = slice_bounds(*lo, *hi, len);
                if end > start {
                    return A::narrow(v, 0, start, end - start).map_err(aerr);
                }
                return Err(NyxError::value_error(
                    "empty slice of a variable is not supported",
                ));
            }
            let mut idx = Vec::new();
            let n = len as i64;
            if step > 0 {
                let s = lo.unwrap_or(0);
                let s = if s < 0 { s + n } else { s };
                let e = hi.unwrap_or(n);
                let e = if e < 0 { e + n } else { e };
                let s = s.clamp(0, n);
                let e = e.clamp(0, n);
                let mut i = s;
                while i < e {
                    idx.push(i as usize);
                    i += step;
                }
            } else {
                let s = lo.unwrap_or(n - 1);
                let s = if s < 0 { s + n } else { s };
                let e = hi.unwrap_or(-n - 1);
                let e = if e < 0 { e + n } else { e };
                let s = s.clamp(-1, n - 1);
                let e = e.clamp(-1, n - 1);
                let mut i = s;
                while i > e {
                    idx.push(i as usize);
                    i += step;
                }
            }
            gather_var(v, 0, &idx)
        }
        Value::Tuple(items) => {
            let mut cur = v.clone();
            let mut dim = 0usize;
            for item in items.iter() {
                match item {
                    Value::Int(i) => {
                        if dim >= cur.ndim() {
                            return Err(NyxError::new(
                                "IndexError",
                                "too many indices for variable",
                            ));
                        }
                        let ix = normalize_index(*i, cur.shape()[dim], "tensor")?;
                        cur = A::select(&cur, dim, ix).map_err(aerr)?;
                    }
                    Value::Slice(lo, hi, st) => {
                        if dim >= cur.ndim() {
                            return Err(NyxError::new(
                                "IndexError",
                                "too many indices for variable",
                            ));
                        }
                        if st.unwrap_or(1) != 1 {
                            return Err(NyxError::value_error(
                                "stepped slices inside multi-dimensional indexing are not supported".to_string(),
                            ));
                        }
                        let (start, end) = slice_bounds(*lo, *hi, cur.shape()[dim]);
                        if end > start {
                            cur = A::narrow(&cur, dim, start, end - start).map_err(aerr)?;
                        }
                        dim += 1;
                    }
                    Value::None => dim += 1,
                    other => {
                        return Err(NyxError::type_error(format!(
                            "unsupported variable index type '{}'",
                            other.type_name()
                        )))
                    }
                }
            }
            Ok(cur)
        }
        other => Err(NyxError::type_error(format!(
            "unsupported variable index type '{}'",
            other.type_name()
        ))),
    }
}

// ---------------------------------------------------------------------------
// Attribute lookup
// ---------------------------------------------------------------------------

const SHARED_METHODS: &[&str] = &[
    "reshape",
    "view",
    "transpose",
    "t",
    "permute",
    "flatten",
    "slice",
    "narrow",
    "select",
    "unsqueeze",
    "squeeze",
    "broadcast_to",
    "contiguous",
    "clone",
    "copy",
    "cast",
    "to",
    "float",
    "double",
    "half",
    "bfloat16",
    "long",
    "int",
    "bool",
    "cpu",
    "cuda",
    "item",
    "tolist",
    "sum",
    "mean",
    "max",
    "min",
    "argmax",
    "argmin",
    "softmax",
    "log_softmax",
    "relu",
    "leaky_relu",
    "gelu",
    "gelu_tanh",
    "sigmoid",
    "tanh",
    "silu",
    "exp",
    "log",
    "sqrt",
    "abs",
    "neg",
    "clamp",
    "pow",
    "matmul",
    "dot",
    "add",
    "sub",
    "mul",
    "div",
    "maximum",
    "minimum",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "equal",
    "allclose",
    "max_abs_diff",
    "norm",
    "split",
    "detach",
    "fill",
    "fill_",
    "size",
    "numel",
    "dim",
    "ndim",
    "is_contiguous",
];

const VAR_METHODS: &[&str] = &[
    "backward",
    "backward_from",
    "zero_grad",
    "retain_grad",
    "set_requires_grad",
    "requires_grad_",
    "set_data",
    "accumulate_grad",
    "set_grad",
    "is_leaf",
    "op",
];

const DUNDERS: &[&str] = &[
    "__add__",
    "__radd__",
    "__sub__",
    "__rsub__",
    "__mul__",
    "__rmul__",
    "__truediv__",
    "__rtruediv__",
    "__matmul__",
    "__rmatmul__",
    "__pow__",
    "__rpow__",
    "__neg__",
    "__pos__",
    "__abs__",
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__getitem__",
    "__len__",
    "__iter__",
    "__repr__",
    "__str__",
    "__bool__",
];

fn is_attr_method(name: &str, var_ok: bool) -> bool {
    DUNDERS.contains(&name)
        || SHARED_METHODS.contains(&name)
        || (var_ok && VAR_METHODS.contains(&name))
}

/// Payload of the object returned by `no_grad()`.  `__enter__` installs the
/// guard and `__exit__` drops it, so `with no_grad():` works as in Python.
pub struct NoGradState {
    guard: RefCell<Option<NoGradGuard>>,
}

impl NoGradState {
    fn new() -> NoGradState {
        NoGradState {
            guard: RefCell::new(None),
        }
    }
    fn enter(&self) {
        let mut slot = self.guard.borrow_mut();
        if slot.is_none() {
            *slot = Some(no_grad());
        }
    }
    fn exit(&self) {
        self.guard.borrow_mut().take();
    }
}

impl Drop for NoGradState {
    fn drop(&mut self) {
        self.exit();
    }
}

fn make_no_grad_guard() -> Value {
    new_native("NoGrad", "NoGrad", "nyx_ai", Rc::new(NoGradState::new()))
}

pub fn get_attr(value: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    if native_rc::<NoGradState>(value).is_some() {
        return match name {
            "__enter__" | "__exit__" | "__repr__" | "__str__" => {
                Some(Ok(method_value(value, name)))
            }
            _ => None,
        };
    }
    if let Some(rc) = native_rc::<Tensor>(value) {
        let t = &*rc;
        let r = match name {
            "shape" => Ok(Value::tuple(
                t.shape().iter().map(|&d| Value::Int(d as i64)).collect(),
            )),
            "dtype" => Ok(Value::str(t.dtype().name())),
            "device" => Ok(Value::str(&t.device().name())),
            "ndim" => Ok(Value::Int(t.ndim() as i64)),
            "numel" | "size_total" => Ok(Value::Int(t.numel() as i64)),
            "strides" => Ok(Value::tuple(
                t.strides().iter().map(|&d| Value::Int(d as i64)).collect(),
            )),
            "is_contiguous" => Ok(Value::Bool(t.is_contiguous())),
            "requires_grad" => Ok(Value::Bool(false)),
            "grad" => Ok(Value::None),
            "is_leaf" => Ok(Value::Bool(true)),
            "T" => t.t().map(wrap_tensor).map_err(terr),
            n if is_attr_method(n, false) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    if let Some(rc) = native_rc::<Var>(value) {
        let v = &*rc;
        let r = match name {
            "shape" => Ok(Value::tuple(
                v.shape().iter().map(|&d| Value::Int(d as i64)).collect(),
            )),
            "dtype" => Ok(Value::str(v.dtype().name())),
            "device" => Ok(Value::str(&v.device().name())),
            "ndim" => Ok(Value::Int(v.ndim() as i64)),
            "numel" | "size_total" => Ok(Value::Int(v.numel() as i64)),
            "requires_grad" => Ok(Value::Bool(v.requires_grad())),
            "grad" => Ok(match v.grad() {
                Some(g) => wrap_tensor(g),
                None => Value::None,
            }),
            "is_leaf" => Ok(Value::Bool(v.is_leaf())),
            "op" | "op_name" => Ok(match v.op_name() {
                Some(s) => Value::str(s),
                None => Value::None,
            }),
            "data" => Ok(wrap_tensor(v.data())),
            "T" => A::t(v).map(wrap_var).map_err(aerr),
            n if is_attr_method(n, true) => Ok(method_value(value, n)),
            _ => return None,
        };
        return Some(r);
    }
    None
}

// ---------------------------------------------------------------------------
// Module functions
// ---------------------------------------------------------------------------

pub fn api_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Tensor", "@Tensor"),
        ("Var", "@Var"),
        ("tensor", "tensor"),
        ("zeros", "zeros"),
        ("ones", "ones"),
        ("full", "full"),
        ("randn", "randn"),
        ("rand", "rand"),
        ("arange", "arange"),
        ("eye", "eye"),
        ("zeros_like", "zeros_like"),
        ("ones_like", "ones_like"),
        ("full_like", "full_like"),
        ("add", "add"),
        ("sub", "sub"),
        ("mul", "mul"),
        ("div", "div"),
        ("pow", "pow"),
        ("maximum", "maximum"),
        ("minimum", "minimum"),
        ("matmul", "matmul"),
        ("bmm", "matmul"),
        ("dot", "dot"),
        ("neg", "neg"),
        ("abs", "abs"),
        ("sqrt", "sqrt"),
        ("exp", "exp"),
        ("log", "log"),
        ("relu", "relu"),
        ("leaky_relu", "leaky_relu"),
        ("gelu", "gelu"),
        ("sigmoid", "sigmoid"),
        ("tanh", "tanh"),
        ("silu", "silu"),
        ("softmax", "softmax"),
        ("log_softmax", "log_softmax"),
        ("clamp", "clamp"),
        ("sum", "sum"),
        ("mean", "mean"),
        ("max", "max"),
        ("min", "min"),
        ("argmax", "argmax"),
        ("argmin", "argmin"),
        ("reshape", "reshape"),
        ("transpose", "transpose"),
        ("t", "t"),
        ("permute", "permute"),
        ("flatten", "flatten"),
        ("unsqueeze", "unsqueeze"),
        ("squeeze", "squeeze"),
        ("broadcast_to", "broadcast_to"),
        ("slice", "slice"),
        ("narrow", "narrow"),
        ("select", "select"),
        ("split", "split"),
        ("concat", "concat"),
        ("cat", "concat"),
        ("stack", "stack"),
        ("embedding", "embedding"),
        ("layer_norm", "layer_norm"),
        ("rms_norm", "rms_norm"),
        ("batch_norm", "batch_norm"),
        ("conv2d", "conv2d"),
        ("pool2d", "pool2d"),
        ("dropout", "dropout"),
        ("cast", "cast"),
        ("contiguous", "contiguous"),
        ("clone", "clone"),
        ("to_device", "to_device"),
        ("equal", "equal"),
        ("lt", "lt"),
        ("le", "le"),
        ("gt", "gt"),
        ("ge", "ge"),
        ("ne", "ne"),
        ("allclose", "allclose"),
        ("max_abs_diff", "max_abs_diff"),
        ("dot_flat", "dot_flat"),
        ("device_info", "device_info"),
        ("cuda_available", "cuda_available"),
        ("cuda_info", "cuda_info"),
        ("gpu_available", "gpu_available"),
        ("gpu_info", "gpu_info"),
        ("gpu_self_test", "gpu_self_test"),
        ("cpu_info", "cpu_info"),
        ("memory_stats", "memory_stats"),
        ("reset_memory_stats", "reset_memory_stats"),
        ("dtypes", "dtypes"),
        ("devices", "devices"),
    ]
}

pub fn autograd_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("var", "var"),
        ("no_grad", "no_grad"),
        ("is_grad_enabled", "is_grad_enabled"),
        ("manual_seed", "manual_seed"),
        ("default_seed", "default_seed"),
        ("set_default_seed", "set_default_seed"),
        ("nll_loss", "autograd_nll_loss"),
        ("cross_entropy", "autograd_cross_entropy"),
    ]
}

pub fn static_methods(key: &str) -> Vec<(&'static str, &'static str)> {
    match key {
        "Tensor" => vec![
            ("zeros", "zeros"),
            ("ones", "ones"),
            ("full", "full"),
            ("randn", "randn"),
            ("rand", "rand"),
            ("arange", "arange"),
            ("eye", "eye"),
        ],
        _ => Vec::new(),
    }
}

/// Class-level static method call (`Tensor.zeros(...)`, `Var.randn(...)`).
pub fn static_call(
    key: &str,
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    for (public, dispatch) in static_methods(key) {
        if public == name {
            return Some(super::call_fn(dispatch, args, kwargs, interp));
        }
    }
    if key == "Var"
        && matches!(
            name,
            "zeros" | "ones" | "full" | "randn" | "rand" | "arange" | "eye" | "tensor" | "var"
        )
    {
        let r = super::call_fn(name, args, kwargs, interp).map(|v| match as_tensor(&v) {
            Some(t) => wrap_var(Var::new(t, true)),
            None => v,
        });
        return Some(r);
    }
    None
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

fn construct_tensor(
    is_var: bool,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let data = req_arg(
        args,
        kwargs,
        0,
        "data",
        if is_var { "Var" } else { "Tensor" },
    )?;
    let dtype = match opt_arg(args, kwargs, 1, "dtype") {
        None | Some(Value::None) => None,
        Some(v) => Some(as_dtype(v)?),
    };
    let t = value_to_tensor(data, dtype)?;
    if let Some(dev) = kwarg(kwargs, "device") {
        if !matches!(dev, Value::None) {
            let device = super::as_device(dev)?;
            let t = t.to_device(device).map_err(terr)?;
            return finish_tensor(t, is_var, kwargs);
        }
    }
    finish_tensor(t, is_var, kwargs)
}

fn finish_tensor(t: Tensor, is_var: bool, kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let req = match kwarg(kwargs, "requires_grad") {
        Some(v) => as_bool(v, "requires_grad")?,
        None => is_var,
    };
    if req {
        Ok(wrap_var(Var::new(t, true)))
    } else {
        Ok(wrap_tensor(t))
    }
}

pub fn construct(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    match key {
        "Tensor" => Some(construct_tensor(false, args, kwargs)),
        "Var" => Some(construct_tensor(true, args, kwargs)),
        "NoGrad" => Some(Ok(make_no_grad_guard())),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Recv {
    T(Tensor),
    V(Var),
}

impl Recv {
    fn shape(&self) -> Vec<usize> {
        match self {
            Recv::T(t) => t.shape().to_vec(),
            Recv::V(v) => v.shape(),
        }
    }
    fn dtype(&self) -> DType {
        match self {
            Recv::T(t) => t.dtype(),
            Recv::V(v) => v.dtype(),
        }
    }
    fn ndim(&self) -> usize {
        self.shape().len()
    }
    fn numel(&self) -> usize {
        self.shape().iter().product()
    }
    fn data(&self) -> Tensor {
        match self {
            Recv::T(t) => t.clone(),
            Recv::V(v) => v.data(),
        }
    }
    fn device(&self) -> Device {
        match self {
            Recv::T(t) => t.device(),
            Recv::V(v) => v.device(),
        }
    }
}

fn map_both(
    r: &Recv,
    ft: impl FnOnce(&Tensor) -> Result<Tensor, nyx_tensor::TensorError>,
    fv: impl FnOnce(&Var) -> Result<Var, nyx_autograd::AutogradError>,
) -> Result<Value, NyxError> {
    match r {
        Recv::T(t) => ft(t).map(wrap_tensor).map_err(terr),
        Recv::V(v) => fv(v).map(wrap_var).map_err(aerr),
    }
}

fn map_both_list(
    r: &Recv,
    ft: impl FnOnce(&Tensor) -> Result<Vec<Tensor>, nyx_tensor::TensorError>,
    fv: impl FnOnce(&Var) -> Result<Vec<Var>, nyx_autograd::AutogradError>,
) -> Result<Value, NyxError> {
    match r {
        Recv::T(t) => Ok(Value::list(
            ft(t).map_err(terr)?.into_iter().map(wrap_tensor).collect(),
        )),
        Recv::V(v) => Ok(Value::list(
            fv(v).map_err(aerr)?.into_iter().map(wrap_var).collect(),
        )),
    }
}

fn norm_dim(dim: isize, ndim: usize) -> Result<usize, NyxError> {
    let n = ndim as isize;
    let d = if dim < 0 { dim + n } else { dim };
    if d < 0 || d >= n {
        return Err(NyxError::value_error(format!(
            "dimension {} out of range for a {}-D tensor",
            dim, ndim
        )));
    }
    Ok(d as usize)
}

fn parse_dim(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    default: Option<isize>,
) -> Result<Option<isize>, NyxError> {
    let v = args
        .get(idx)
        .or_else(|| kwarg(kwargs, "dim"))
        .or_else(|| kwarg(kwargs, "axis"));
    match v {
        None | Some(Value::None) => Ok(default),
        Some(val) => Ok(Some(as_isize(val, "dim")?)),
    }
}

fn parse_keepdim(
    kwargs: &[(String, Value)],
    idx: Option<usize>,
    args: &[Value],
) -> Result<bool, NyxError> {
    if let Some(v) = kwarg(kwargs, "keepdim").or_else(|| kwarg(kwargs, "keepdims")) {
        return as_bool(v, "keepdim");
    }
    if let Some(i) = idx {
        if let Some(v) = args.get(i) {
            if !matches!(v, Value::None) {
                return as_bool(v, "keepdim");
            }
        }
    }
    Ok(false)
}

fn as_pair(v: &Value, what: &str) -> Result<(usize, usize), NyxError> {
    match v {
        Value::Int(n) if *n >= 0 => Ok((*n as usize, *n as usize)),
        Value::List(_) | Value::Tuple(_) => {
            let items = seq_items(v).unwrap_or_default();
            if items.len() == 1 {
                let n = as_usize(&items[0], what)?;
                Ok((n, n))
            } else if items.len() == 2 {
                Ok((as_usize(&items[0], what)?, as_usize(&items[1], what)?))
            } else {
                Err(NyxError::value_error(format!(
                    "{} must be an int or a pair",
                    what
                )))
            }
        }
        other => Err(NyxError::type_error(format!(
            "{} must be an int or a pair, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

fn parse_reshape_dims(
    args: &[Value],
    kwargs: &[(String, Value)],
    numel: usize,
) -> Result<Vec<usize>, NyxError> {
    // Accept reshape(shape_list) and reshape(d0, d1, ...); -1 infers one dim.
    let mut raw: Vec<Value> = Vec::new();
    if let Some(v) = args.get(1) {
        match v {
            Value::List(items) => raw.extend(items.borrow().iter().cloned()),
            Value::Tuple(items) => raw.extend(items.iter().cloned()),
            other => raw.push(other.clone()),
        }
        raw.extend(args.iter().skip(2).cloned());
    } else if let Some(v) = kwarg(kwargs, "shape") {
        match v {
            Value::List(items) => raw.extend(items.borrow().iter().cloned()),
            Value::Tuple(items) => raw.extend(items.iter().cloned()),
            other => raw.push(other.clone()),
        }
    }
    let mut dims: Vec<isize> = Vec::with_capacity(raw.len());
    for v in &raw {
        dims.push(as_i64(v, "shape")? as isize);
    }
    resolve_shape(&dims, numel)
}

fn resolve_shape(dims: &[isize], numel: usize) -> Result<Vec<usize>, NyxError> {
    let mut infer = None;
    let mut known: usize = 1;
    for (i, &d) in dims.iter().enumerate() {
        if d == -1 {
            if infer.is_some() {
                return Err(NyxError::value_error(
                    "only one dimension can be -1".to_string(),
                ));
            }
            infer = Some(i);
        } else if d < 0 {
            return Err(NyxError::value_error(format!("invalid dimension {}", d)));
        } else {
            known = known
                .checked_mul(d as usize)
                .ok_or_else(|| NyxError::value_error("shape overflow"))?;
        }
    }
    let mut out: Vec<usize> = dims
        .iter()
        .map(|&d| if d < 0 { 0 } else { d as usize })
        .collect();
    if let Some(i) = infer {
        if known == 0 || numel % known != 0 {
            return Err(NyxError::value_error(format!(
                "shape error: cannot infer -1 in shape {:?} for {} elements",
                dims, numel
            )));
        }
        out[i] = numel / known;
    } else if known != numel {
        return Err(NyxError::value_error(format!(
            "shape error: cannot reshape {} elements into shape {:?}",
            numel, dims
        )));
    }
    Ok(out)
}

fn parse_ranges(v: &Value) -> Result<Vec<(usize, usize)>, NyxError> {
    let items = seq_items(v)
        .ok_or_else(|| NyxError::type_error("ranges must be a list of [start, end] pairs"))?;
    let mut out = Vec::with_capacity(items.len());
    for item in &items {
        let pair = seq_items(item)
            .ok_or_else(|| NyxError::type_error("each range must be a [start, end] pair"))?;
        if pair.len() != 2 {
            return Err(NyxError::value_error(
                "each range must have exactly two elements",
            ));
        }
        out.push((
            as_usize(&pair[0], "range start")?,
            as_usize(&pair[1], "range end")?,
        ));
    }
    Ok(out)
}

fn compat_rank(ndim: usize, rank: usize) -> Result<(), NyxError> {
    if ndim != rank {
        return Err(NyxError::type_error(format!(
            "operation expects a {}-D tensor, got {}-D",
            rank, ndim
        )));
    }
    Ok(())
}

pub fn call_method(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let recv = args.first()?;
    if let Some(rc) = native_rc::<NoGradState>(recv) {
        return match name {
            "__enter__" => {
                rc.enter();
                Some(Ok(Value::Bool(true)))
            }
            "__exit__" => {
                rc.exit();
                Some(Ok(Value::Bool(false)))
            }
            "__repr__" | "__str__" => Some(Ok(Value::str("no_grad()"))),
            _ => None,
        };
    }
    let r = if let Some(rc) = native_rc::<Tensor>(recv) {
        Recv::T((*rc).clone())
    } else if let Some(rc) = native_rc::<Var>(recv) {
        Recv::V((*rc).clone())
    } else {
        return None;
    };
    Some(dispatch_method(name, &r, args, kwargs))
}

fn dispatch_method(
    name: &str,
    r: &Recv,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let arg = |i: usize, what: &str| -> Result<&Value, NyxError> {
        args.get(i)
            .ok_or_else(|| NyxError::type_error(format!("{}() missing argument '{}'", what, what)))
    };
    match name {
        // ---- repr / protocol ----
        "__repr__" | "__str__" => Ok(Value::str(&match r {
            Recv::T(t) => repr_tensor(t),
            Recv::V(v) => repr_var(v),
        })),
        "__len__" => {
            let shape = r.shape();
            if shape.is_empty() {
                return Err(NyxError::type_error("len() of a 0-D tensor"));
            }
            Ok(Value::Int(shape[0] as i64))
        }
        "__bool__" => {
            if r.numel() != 1 {
                return Err(NyxError::value_error(
                    "Boolean value of a tensor with more than one element is ambiguous".to_string(),
                ));
            }
            let v = r.data().item_f64().map_err(terr)?;
            Ok(Value::Bool(v != 0.0))
        }
        "__iter__" => {
            let shape = r.shape();
            if shape.is_empty() {
                return Err(NyxError::type_error("cannot iterate over a 0-D tensor"));
            }
            let mut out = Vec::with_capacity(shape[0]);
            for i in 0..shape[0] {
                match r {
                    Recv::T(t) => {
                        let row = t.select(0, i).map_err(terr)?;
                        if shape.len() == 1 {
                            out.push(tensor_to_value(&row));
                        } else {
                            out.push(wrap_tensor(row));
                        }
                    }
                    Recv::V(v) => {
                        let row = A::select(v, 0, i).map_err(aerr)?;
                        out.push(wrap_var(row));
                    }
                }
            }
            Ok(Value::list(out))
        }
        "__getitem__" => {
            let index = arg(1, "__getitem__")?;
            match r {
                Recv::T(t) => index_tensor_value(t, index).map(wrap_tensor),
                Recv::V(v) => index_var_value(v, index).map(wrap_var),
            }
        }
        "__eq__" => {
            let other = arg(1, "__eq__")?;
            let a = r.data();
            match as_tensor(other) {
                Some(b) if b.ndim() == a.ndim() && b.shape() == a.shape() => {
                    let eq = T::equal(&a, &b).map_err(terr)?;
                    let all = eq.to_vec_bool().iter().all(|&x| x);
                    Ok(Value::Bool(all))
                }
                _ => Ok(Value::Bool(false)),
            }
        }
        "__ne__" => {
            let other = arg(1, "__ne__")?;
            let eq = dispatch_method("__eq__", r, args, kwargs)?;
            let _ = other;
            Ok(Value::Bool(!matches!(eq, Value::Bool(true))))
        }
        "__lt__" | "__le__" | "__gt__" | "__ge__" => {
            let a = r.data();
            let b = as_tensor(arg(1, name)?).ok_or_else(|| NyxError::type_error("comparison requires a tensor"))?;
            match name {
                "__lt__" => {
                    let (x, y) = scalar_cmp(&wrap_tensor(a), &wrap_tensor(b))?;
                    Ok(Value::Bool(x < y))
                }
                "__le__" => {
                    let (x, y) = scalar_cmp(&wrap_tensor(a), &wrap_tensor(b))?;
                    Ok(Value::Bool(x <= y))
                }
                "__gt__" => {
                    let (x, y) = scalar_cmp(&wrap_tensor(a), &wrap_tensor(b))?;
                    Ok(Value::Bool(x > y))
                }
                _ => {
                    let (x, y) = scalar_cmp(&wrap_tensor(a), &wrap_tensor(b))?;
                    Ok(Value::Bool(x >= y))
                }
            }
        }
        "__neg__" => map_both(r, |t| T::neg(t), |v| A::neg(v)),
        "__pos__" => Ok(match r {
            Recv::T(t) => wrap_tensor(t.clone()),
            Recv::V(v) => wrap_var(v.clone()),
        }),
        "__abs__" => map_both(r, |t| T::abs(t), |v| A::abs(v)),
        "__add__" => binary_values("add", &wrap_recv(r), arg(1, "add")?),
        "__radd__" => binary_values("add", arg(1, "add")?, &wrap_recv(r)),
        "__sub__" => binary_values("sub", &wrap_recv(r), arg(1, "sub")?),
        "__rsub__" => binary_values("sub", arg(1, "sub")?, &wrap_recv(r)),
        "__mul__" => binary_values("mul", &wrap_recv(r), arg(1, "mul")?),
        "__rmul__" => binary_values("mul", arg(1, "mul")?, &wrap_recv(r)),
        "__truediv__" => binary_values("div", &wrap_recv(r), arg(1, "div")?),
        "__rtruediv__" => binary_values("div", arg(1, "div")?, &wrap_recv(r)),
        "__pow__" => binary_values("pow", &wrap_recv(r), arg(1, "pow")?),
        "__rpow__" => binary_values("pow", arg(1, "pow")?, &wrap_recv(r)),
        "__matmul__" => matmul_values(&wrap_recv(r), arg(1, "matmul")?),
        "__rmatmul__" => matmul_values(arg(1, "matmul")?, &wrap_recv(r)),

        // ---- shape / layout ----
        "reshape" | "view" => {
            let shape = parse_reshape_dims(args, kwargs, r.numel())?;
            map_both(r, |t| t.reshape(&shape), |v| A::reshape(v, &shape))
        }
        "transpose" => {
            let d0 = norm_dim(as_isize(arg(1, "transpose")?, "dim0")?, r.ndim())?;
            let d1 = norm_dim(as_isize(arg(2, "transpose")?, "dim1")?, r.ndim())?;
            map_both(r, |t| t.transpose(d0, d1), |v| A::transpose(v, d0, d1))
        }
        "t" => map_both(r, |t| t.t(), |v| A::t(v)),
        "permute" => {
            let axes = super::value_to_usize_list(arg(1, "permute")?, "axes")?;
            map_both(r, |t| t.permute(&axes), |v| A::permute(v, &axes))
        }
        "flatten" => {
            let ndim = r.ndim();
            if ndim == 0 {
                return map_both(r, |t| t.reshape(&[1]), |v| A::reshape(v, &[1]));
            }
            let start = match kwarg(kwargs, "start_dim") {
                Some(v) if !matches!(v, Value::None) => norm_dim(as_isize(v, "start_dim")?, ndim)?,
                _ => match parse_dim(args, kwargs, 1, Some(0))? {
                    Some(d) => norm_dim(d, ndim)?,
                    None => 0,
                },
            };
            let end = match kwarg(kwargs, "end_dim") {
                Some(v) if !matches!(v, Value::None) => norm_dim(as_isize(v, "end_dim")?, ndim)?,
                _ => match parse_dim(args, kwargs, 2, Some(-1))? {
                    Some(d) => norm_dim(d, ndim)?,
                    None => ndim - 1,
                },
            };
            if start > end {
                return Err(NyxError::value_error("flatten start dimension must not exceed end dimension"));
            }
            let shape = r.shape();
            let mut ns: Vec<usize> = shape[..start].to_vec();
            ns.push(shape[start..=end].iter().product());
            ns.extend_from_slice(&shape[end + 1..]);
            map_both(r, |t| t.reshape(&ns), |v| A::reshape(v, &ns))
        }
        "slice" => {
            let ranges = parse_ranges(arg(1, "slice")?)?;
            map_both(r, |t| t.slice(&ranges), |v| A::slice(v, &ranges))
        }
        "narrow" => {
            let dim = norm_dim(as_isize(arg(1, "narrow")?, "dim")?, r.ndim())?;
            let start = as_usize(arg(2, "narrow")?, "start")?;
            let len = as_usize(arg(3, "narrow")?, "length")?;
            map_both(r, |t| t.narrow(dim, start, len), |v| A::narrow(v, dim, start, len))
        }
        "select" => {
            let dim = norm_dim(as_isize(arg(1, "select")?, "dim")?, r.ndim())?;
            let raw = as_i64(arg(2, "select")?, "index")?;
            let size = r.shape()[dim];
            let ix = normalize_index(raw, size, "select")?;
            map_both(r, |t| t.select(dim, ix), |v| A::select(v, dim, ix))
        }
        "unsqueeze" => {
            let ndim = r.ndim() + 1;
            let dim = norm_dim(as_isize(arg(1, "unsqueeze")?, "dim")?, ndim)?;
            map_both(r, |t| t.unsqueeze(dim), |v| A::unsqueeze(v, dim))
        }
        "squeeze" => {
            let dim_arg = parse_dim(args, kwargs, 1, None)?;
            match dim_arg {
                None => map_both(r, |t| Ok(t.squeeze()), |v| A::squeeze(v)),
                Some(d) => {
                    let dim = norm_dim(d, r.ndim())?;
                    let mut shape = r.shape();
                    if shape[dim] == 1 {
                        shape.remove(dim);
                        map_both(r, |t| t.reshape(&shape), |v| A::reshape(v, &shape))
                    } else {
                        Ok(wrap_recv(r))
                    }
                }
            }
        }
        "broadcast_to" => {
            let shape = as_shape(arg(1, "broadcast_to")?, "shape")?;
            map_both(r, |t| t.broadcast_to(&shape), |v| A::broadcast_to(v, &shape))
        }
        "contiguous" => Ok(match r {
            Recv::T(t) => wrap_tensor(if t.is_contiguous() { t.clone() } else { t.contiguous() }),
            Recv::V(v) => wrap_var(v.clone()),
        }),
        "clone" | "copy" => Ok(match r {
            Recv::T(t) => wrap_tensor(t.clone_data()),
            Recv::V(v) => wrap_var(v.clone()),
        }),
        "detach" => Ok(wrap_tensor(r.data().clone_data())),

        // ---- dtype / device / conversion ----
        "cast" => {
            let dt = as_dtype(arg(1, "cast")?)?;
            cast_recv(r, dt)
        }
        "to" => {
            let target = arg(1, "to")?;
            match target {
                Value::Str(s) => {
                    if let Some(dt) = DType::from_name(s) {
                        if let Some(dev) = args.get(2) {
                            let d = super::as_device(dev)?;
                            let _ = r.data().to_device(d).map_err(terr)?;
                        }
                        return cast_recv(r, dt);
                    }
                    let device = Device::parse(s).map_err(terr)?;
                    if device != Device::Cpu {
                        if matches!(r, Recv::V(_)) {
                            return Err(NyxError::runtime_error("cuda device unavailable: no CUDA backend is compiled in"));
                        }
                        let moved = r.data().to_device(device).map_err(terr)?;
                        return Ok(wrap_tensor(moved));
                    }
                    Ok(wrap_recv(r))
                }
                other => Err(NyxError::type_error(format!(
                    "to() expects a dtype or device string, got '{}'",
                    other.type_name()
                ))),
            }
        }
        "float" => cast_recv(r, DType::F32),
        "double" => cast_recv(r, DType::F64),
        "half" => cast_recv(r, DType::F16),
        "bfloat16" => cast_recv(r, DType::BF16),
        "long" => cast_recv(r, DType::I64),
        "int" => cast_recv(r, DType::I32),
        "bool" => cast_recv(r, DType::Bool),
        "cpu" => {
            let t = r.data().to_device(Device::Cpu).map_err(terr)?;
            Ok(match r {
                Recv::T(_) => wrap_tensor(t),
                Recv::V(v) => {
                    if v.device() == Device::Cpu {
                        wrap_var(v.clone())
                    } else {
                        wrap_var(Var::new(t, false))
                    }
                }
            })
        }
        "cuda" => {
            let idx = match args.get(1) {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "device index")?,
                _ => 0,
            };
            Err(terr(nyx_tensor::TensorError::UnsupportedDevice(format!(
                "cuda:{} requested, but this build has no CUDA backend; nothing was moved silently to the CPU",
                idx
            ))))
        }
        "to_device" => {
            let dev = super::as_device(arg(1, "to_device")?)?;
            match r {
                Recv::T(t) => t.to_device(dev).map(wrap_tensor).map_err(terr),
                Recv::V(v) => {
                    if dev == v.device() {
                        Ok(wrap_var(v.clone()))
                    } else {
                        Err(terr(nyx_tensor::TensorError::UnsupportedDevice(
                            "variables can only live on their current device".to_string(),
                        )))
                    }
                }
            }
        }
        "item" => {
            if r.numel() != 1 {
                return Err(NyxError::value_error(format!(
                    "item() requires a single-element tensor, got {} elements",
                    r.numel()
                )));
            }
            let t = r.data();
            Ok(match t.dtype() {
                DType::Bool => Value::Bool(t.to_vec_bool().first().copied().unwrap_or(false)),
                dt if dt.is_int() => Value::Int(t.to_vec_i64().first().copied().unwrap_or(0)),
                _ => Value::Float(t.item_f64().map_err(terr)?),
            })
        }
        "tolist" => {
            if r.numel() == 0 {
                return Ok(Value::list(Vec::new()));
            }
            Ok(tensor_to_value(&r.data()))
        }
        "fill" | "fill_" => {
            let v = as_f64(arg(1, name)?, "value")?;
            Ok(wrap_tensor(Tensor::full(&r.shape(), v, r.dtype())))
        }

        // ---- introspection methods ----
        "numel" => Ok(Value::Int(r.numel() as i64)),
        "dim" | "ndim" => Ok(Value::Int(r.ndim() as i64)),
        "is_contiguous" => Ok(Value::Bool(r.data().is_contiguous())),
        "size" => match args.get(1) {
            None | Some(Value::None) => Ok(Value::tuple(r.shape().iter().map(|&d| Value::Int(d as i64)).collect())),
            Some(v) => {
                let dim = norm_dim(as_isize(v, "dim")?, r.ndim())?;
                Ok(Value::Int(r.shape()[dim] as i64))
            }
        },

        // ---- autograd ----
        "backward" => match r {
            Recv::V(v) => {
                match args.get(1) {
                    Some(g) if !matches!(g, Value::None) => {
                        let gt = value_to_tensor(g, Some(v.dtype()))?;
                        v.backward_from(&gt).map_err(aerr)?;
                    }
                    _ => v.backward().map_err(aerr)?,
                }
                Ok(Value::None)
            }
            Recv::T(_) => Err(NyxError::type_error(
                "Tensor is a plain data tensor and does not track gradients; wrap it in a Var (nyx_ai.var(...) or nyx_ai.tensor(..., requires_grad=True))",
            )),
        },
        "backward_from" => match r {
            Recv::V(v) => {
                let gt = value_to_tensor(arg(1, "backward_from")?, Some(v.dtype()))?;
                v.backward_from(&gt).map_err(aerr)?;
                Ok(Value::None)
            }
            Recv::T(_) => Err(NyxError::type_error("backward_from requires a Var")),
        },
        "zero_grad" => match r {
            Recv::V(v) => {
                v.zero_grad();
                Ok(Value::None)
            }
            Recv::T(_) => Ok(Value::None),
        },
        "retain_grad" => match r {
            Recv::V(v) => {
                v.retain_grad();
                Ok(Value::None)
            }
            Recv::T(_) => Ok(Value::None),
        },
        "set_requires_grad" => match r {
            Recv::V(v) => {
                let flag = as_bool(arg(1, "set_requires_grad")?, "requires_grad")?;
                v.set_requires_grad(flag).map_err(aerr)?;
                Ok(Value::None)
            }
            Recv::T(_) => Err(NyxError::type_error("set_requires_grad requires a Var")),
        },
        "requires_grad_" => match r {
            Recv::V(v) => {
                v.requires_grad_().map_err(aerr)?;
                Ok(wrap_var(v.clone()))
            }
            Recv::T(t) => Ok(wrap_var(Var::new(t.clone(), true))),
        },
        "set_data" => match r {
            Recv::V(v) => {
                let t = value_to_tensor(arg(1, "set_data")?, Some(v.dtype()))?;
                v.set_data(t).map_err(aerr)?;
                Ok(Value::None)
            }
            Recv::T(_) => Err(NyxError::type_error("set_data requires a Var")),
        },
        "accumulate_grad" => match r {
            Recv::V(v) => {
                let t = value_to_tensor(arg(1, "accumulate_grad")?, None)?;
                v.accumulate_grad(&t).map_err(aerr)?;
                Ok(Value::None)
            }
            Recv::T(_) => Err(NyxError::type_error("accumulate_grad requires a Var")),
        },
        "set_grad" => match r {
            Recv::V(v) => {
                match arg(1, "set_grad")? {
                    Value::None => v.set_grad(None).map_err(aerr)?,
                    other => {
                        let t = value_to_tensor(other, None)?;
                        v.set_grad(Some(t)).map_err(aerr)?;
                    }
                }
                Ok(Value::None)
            }
            Recv::T(_) => Err(NyxError::type_error("set_grad requires a Var")),
        },
        "is_leaf" => Ok(Value::Bool(match r {
            Recv::T(_) => true,
            Recv::V(v) => v.is_leaf(),
        })),
        "op" => Ok(match r {
            Recv::V(v) => match v.op_name() {
                Some(s) => Value::str(s),
                None => Value::None,
            },
            Recv::T(_) => Value::None,
        }),

        // ---- arithmetic methods ----
        "add" => binary_values("add", &wrap_recv(r), arg(1, "add")?),
        "sub" => binary_values("sub", &wrap_recv(r), arg(1, "sub")?),
        "mul" => binary_values("mul", &wrap_recv(r), arg(1, "mul")?),
        "div" => binary_values("div", &wrap_recv(r), arg(1, "div")?),
        "pow" => binary_values("pow", &wrap_recv(r), arg(1, "pow")?),
        "maximum" => binary_values("maximum", &wrap_recv(r), arg(1, "maximum")?),
        "minimum" => binary_values("minimum", &wrap_recv(r), arg(1, "minimum")?),
        "matmul" => matmul_values(&wrap_recv(r), arg(1, "matmul")?),
        "dot" => {
            let other = arg(1, "dot")?;
            if let Recv::V(v) = r {
                let b = as_var(other).ok_or_else(|| NyxError::type_error("dot expects a tensor"))?;
                A::dot(v, &b).map(wrap_var).map_err(aerr)
            } else {
                let b = value_to_tensor(other, None)?;
                T::dot(&r.data(), &b).map(wrap_tensor).map_err(terr)
            }
        }
        "eq" | "equal" | "ne" | "lt" | "le" | "gt" | "ge" => {
            let other = value_to_tensor(arg(1, name)?, None)?;
            let a = r.data();
            let out = match name {
                "eq" | "equal" => T::equal(&a, &other).map_err(terr)?,
                "ne" => {
                    let e = T::equal(&a, &other).map_err(terr)?;
                    T::compare_scalar(&e, 0.0, CompareKind::Eq).map_err(terr)?
                }
                "lt" => T::compare_scalar(&T::sub(&a, &other).map_err(terr)?, 0.0, CompareKind::Lt).map_err(terr)?,
                "le" => T::compare_scalar(&T::sub(&a, &other).map_err(terr)?, 0.0, CompareKind::Le).map_err(terr)?,
                "gt" => T::compare_scalar(&T::sub(&a, &other).map_err(terr)?, 0.0, CompareKind::Gt).map_err(terr)?,
                _ => T::compare_scalar(&T::sub(&a, &other).map_err(terr)?, 0.0, CompareKind::Ge).map_err(terr)?,
            };
            Ok(wrap_tensor(out))
        }
        "allclose" => {
            let other = value_to_tensor(arg(1, "allclose")?, None)?;
            let rtol = match opt_arg(args, kwargs, 2, "rtol") {
                Some(v) => as_f64(v, "rtol")?,
                None => 1e-5,
            };
            let atol = match opt_arg(args, kwargs, 3, "atol") {
                Some(v) => as_f64(v, "atol")?,
                None => 1e-8,
            };
            let (ok, _) = nyx_tensor::allclose(&r.data(), &other, rtol, atol).map_err(terr)?;
            Ok(Value::Bool(ok))
        }
        "max_abs_diff" => {
            let other = value_to_tensor(arg(1, "max_abs_diff")?, None)?;
            Ok(Value::Float(nyx_tensor::max_abs_diff(&r.data(), &other).map_err(terr)?))
        }
        "norm" => map_both(
            r,
            |t| {
                let sq = T::pow_scalar(t, 2.0)?;
                let s = T::sum_all(&sq)?;
                T::sqrt(&s)
            },
            |v| {
                let sq = A::pow_scalar(v, 2.0)?;
                let s = A::sum_all(&sq)?;
                A::sqrt(&s)
            },
        ),
        "argmax" | "argmin" => {
            let t = r.data();
            let dim = match parse_dim(args, kwargs, 1, None)? {
                Some(d) => Some(norm_dim(d, t.ndim())?),
                None => None,
            };
            let base = if name == "argmax" { t } else { T::neg(&t).map_err(terr)? };
            Ok(wrap_tensor(T::argmax(&base, dim).map_err(terr)?))
        }

        // ---- reductions ----
        "sum" | "mean" | "max" | "min" => {
            let dim = parse_dim(args, kwargs, 1, None)?;
            let keepdim = parse_keepdim(kwargs, Some(2), args)?;
            reduce_values(name, r, dim, keepdim)
        }

        // ---- activations / elementwise math ----
        "neg" | "abs" | "sqrt" | "exp" | "log" | "relu" | "sigmoid" | "tanh" | "silu" => {
            elementwise_unary(name, r)
        }
        "leaky_relu" => {
            let slope = match opt_arg(args, kwargs, 1, "negative_slope") {
                Some(v) => as_f64(v, "negative_slope")?,
                None => 0.01,
            };
            map_both(r, |t| nyx_tensor::leaky_relu(t, slope), |v| A::leaky_relu(v, slope))
        }
        "gelu" | "gelu_tanh" => {
            let tanh = if name == "gelu_tanh" {
                true
            } else {
                match opt_arg(args, kwargs, 1, "approximate") {
                    Some(Value::Bool(b)) => *b,
                    Some(Value::Str(s)) => s.as_ref() == "tanh",
                    _ => false,
                }
            };
            map_both(r, |t| nyx_tensor::gelu(t, tanh), |v| A::gelu(v, tanh))
        }
        "clamp" => {
            let vmin = match opt_arg(args, kwargs, 1, "min") {
                Some(Value::None) | None => f64::NEG_INFINITY,
                Some(v) => as_f64(v, "min")?,
            };
            let vmax = match opt_arg(args, kwargs, 2, "max") {
                Some(Value::None) | None => f64::INFINITY,
                Some(v) => as_f64(v, "max")?,
            };
            map_both(r, |t| T::clamp(t, vmin, vmax), |v| A::clamp(v, vmin, vmax))
        }
        "softmax" | "log_softmax" => {
            let ndim = r.ndim() as isize;
            let dim = parse_dim(args, kwargs, 1, Some(-1))?.unwrap_or(-1);
            let dim = if dim < 0 { dim + ndim } else { dim };
            if dim < 0 || dim >= ndim {
                return Err(NyxError::value_error(format!("dim {} out of range", dim)));
            }
            if name == "softmax" {
                map_both(r, |t| nyx_tensor::softmax(t, dim), |v| A::softmax(v, dim))
            } else {
                map_both(r, |t| nyx_tensor::log_softmax(t, dim), |v| A::log_softmax(v, dim))
            }
        }
        "split" => {
            let spec = arg(1, "split")?;
            let dim = match parse_dim(args, kwargs, 2, Some(0))? {
                Some(d) => norm_dim(d, r.ndim())?,
                None => 0,
            };
            let sizes = split_sizes(spec, r.shape()[dim])?;
            map_both_list(r, |t| nyx_tensor::split(t, &sizes, dim as isize), |v| A::split(v, &sizes, dim))
        }
        other => Err(NyxError::attribute_error(format!(
            "native tensor has no method '{}'",
            other
        ))),
    }
}

fn wrap_recv(r: &Recv) -> Value {
    match r {
        Recv::T(t) => wrap_tensor(t.clone()),
        Recv::V(v) => wrap_var(v.clone()),
    }
}

fn cast_recv(r: &Recv, dt: DType) -> Result<Value, NyxError> {
    Ok(match r {
        Recv::T(t) => wrap_tensor(t.cast(dt)),
        Recv::V(v) => {
            if v.dtype() == dt {
                wrap_var(v.clone())
            } else {
                wrap_var(Var::leaf(v.data().cast(dt)))
            }
        }
    })
}

fn split_sizes(spec: &Value, dim_len: usize) -> Result<Vec<usize>, NyxError> {
    match spec {
        Value::Int(n) => {
            let n = *n;
            if n <= 0 {
                return Err(NyxError::value_error("split size must be positive"));
            }
            let n = n as usize;
            if dim_len % n != 0 {
                return Err(NyxError::value_error(format!(
                    "dimension of size {} cannot be split into {} equal chunks",
                    dim_len, n
                )));
            }
            Ok(vec![dim_len / n; n])
        }
        Value::List(_) | Value::Tuple(_) => {
            let sizes = super::value_to_usize_list(spec, "split sizes")?;
            let total: usize = sizes.iter().sum();
            if total != dim_len {
                return Err(NyxError::value_error(format!(
                    "split sizes sum to {} but dimension has size {}",
                    total, dim_len
                )));
            }
            Ok(sizes)
        }
        other => Err(NyxError::type_error(format!(
            "split expects an int or list of sizes, got '{}'",
            other.type_name()
        ))),
    }
}

fn elementwise_unary(name: &str, r: &Recv) -> Result<Value, NyxError> {
    match name {
        "neg" => map_both(r, |t| T::neg(t), |v| A::neg(v)),
        "abs" => map_both(r, |t| T::abs(t), |v| A::abs(v)),
        "sqrt" => map_both(r, |t| T::sqrt(t), |v| A::sqrt(v)),
        "exp" => map_both(r, |t| nyx_tensor::exp(t), |v| A::exp(v)),
        "log" => map_both(r, |t| nyx_tensor::log(t), |v| A::log(v)),
        "relu" => map_both(r, |t| nyx_tensor::relu(t), |v| A::relu(v)),
        "sigmoid" => map_both(r, |t| nyx_tensor::sigmoid(t), |v| A::sigmoid(v)),
        "tanh" => map_both(r, |t| nyx_tensor::tanh(t), |v| A::tanh(v)),
        "silu" => map_both(r, |t| nyx_tensor::silu(t), |v| A::silu(v)),
        _ => unreachable!(),
    }
}

fn reduce_values(
    name: &str,
    r: &Recv,
    dim: Option<isize>,
    keepdim: bool,
) -> Result<Value, NyxError> {
    let ndim = r.ndim();
    match dim {
        None => match name {
            "sum" => map_both(r, |t| T::sum_all(t), |v| A::sum_all(v)),
            "mean" => map_both(r, |t| T::mean_all(t), |v| A::mean_all(v)),
            "max" => {
                let v = T::max_all(&r.data()).map_err(terr)?;
                Ok(wrap_tensor(Tensor::scalar(v, r.dtype())))
            }
            "min" => {
                let v = T::min_all(&r.data()).map_err(terr)?;
                Ok(wrap_tensor(Tensor::scalar(v, r.dtype())))
            }
            _ => unreachable!(),
        },
        Some(d) => {
            let axis = norm_dim(d, ndim)?;
            match name {
                "sum" => map_both(
                    r,
                    |t| T::sum_axis(t, axis, keepdim),
                    |v| A::sum_axis(v, axis, keepdim),
                ),
                "mean" => map_both(
                    r,
                    |t| T::mean_axis(t, axis, keepdim),
                    |v| A::mean_axis(v, axis, keepdim),
                ),
                "max" => map_both(
                    r,
                    |t| T::max_axis(t, axis, keepdim),
                    |v| A::max_axis(v, axis, keepdim),
                ),
                "min" => map_both(
                    r,
                    |t| T::min_axis(t, axis, keepdim),
                    |v| {
                        // min(x) = -max(-x)
                        let neg = A::neg(v)?;
                        let m = A::max_axis(&neg, axis, keepdim)?;
                        A::neg(&m)
                    },
                ),
                _ => unreachable!(),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Module functions
// ---------------------------------------------------------------------------

fn arg0<'a>(
    args: &'a [Value],
    kwargs: &'a [(String, Value)],
    fname: &str,
) -> Result<&'a Value, NyxError> {
    args.first()
        .or_else(|| kwarg(kwargs, "x"))
        .or_else(|| kwarg(kwargs, "input"))
        .or_else(|| kwarg(kwargs, "a"))
        .or_else(|| kwarg(kwargs, "data"))
        .ok_or_else(|| NyxError::type_error(format!("{}() missing required argument", fname)))
}

fn recv_of(v: &Value) -> Result<Recv, NyxError> {
    if let Some(rc) = native_rc::<Tensor>(v) {
        Ok(Recv::T((*rc).clone()))
    } else if let Some(rc) = native_rc::<Var>(v) {
        Ok(Recv::V((*rc).clone()))
    } else {
        Err(NyxError::type_error(format!(
            "expected a Tensor or Var, got '{}'",
            v.type_name()
        )))
    }
}

fn call_recv_method(
    name: &str,
    recv: &Value,
    rest: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let r = recv_of(recv)?;
    let mut full = Vec::with_capacity(rest.len() + 1);
    full.push(recv.clone());
    full.extend_from_slice(rest);
    dispatch_method(name, &r, &full, kwargs)
}

/// Convert a value into a Tensor without requiring it to already be native.
fn require_tensor_like(v: &Value, what: &str) -> Result<Tensor, NyxError> {
    match as_tensor(v) {
        Some(t) => Ok(t),
        None => value_to_tensor(v, None).map_err(|_| {
            NyxError::type_error(format!(
                "{} must be a Tensor, Var, number or nested list, got '{}'",
                what,
                v.type_name()
            ))
        }),
    }
}

/// Tensor or Var view of any tensor-like value (lists become plain Tensors).
fn as_recv_arg(v: &Value) -> Result<Value, NyxError> {
    if native_rc::<Tensor>(v).is_some() || native_rc::<Var>(v).is_some() {
        Ok(v.clone())
    } else {
        Ok(wrap_tensor(value_to_tensor(v, None)?))
    }
}

fn to_var_any(v: &Value, what: &str) -> Result<Var, NyxError> {
    match as_var(v) {
        Some(x) => Ok(x),
        None => Ok(Var::leaf(require_tensor_like(v, what)?)),
    }
}

fn move_opt_device(t: Tensor, kwargs: &[(String, Value)]) -> Result<Tensor, NyxError> {
    match kwarg(kwargs, "device") {
        Some(v) if !matches!(v, Value::None) => {
            let d = super::as_device(v)?;
            t.to_device(d).map_err(terr)
        }
        _ => Ok(t),
    }
}

fn opt_seed(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
) -> Result<u64, NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        Some(v) if !matches!(v, Value::None) => Ok(as_usize(v, name)? as u64),
        _ => Ok(next_seed()),
    }
}

fn shape_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    fname: &str,
) -> Result<Vec<usize>, NyxError> {
    if args.is_empty() {
        if let Some(v) = kwarg(kwargs, "shape") {
            return as_shape(v, "shape");
        }
        return Err(NyxError::type_error(format!(
            "{}() missing required argument: 'shape'",
            fname
        )));
    }
    shape_from_args(args, "shape")
}

fn shape_value(shape: &[usize]) -> Value {
    Value::list(shape.iter().map(|&d| Value::Int(d as i64)).collect())
}

fn unary_value(name: &str, v: &Value) -> Result<Value, NyxError> {
    if let Some(var) = as_var_opt(v) {
        let r = match name {
            "neg" => A::neg(&var),
            "abs" => A::abs(&var),
            "sqrt" => A::sqrt(&var),
            "exp" => A::exp(&var),
            "log" => A::log(&var),
            "relu" => A::relu(&var),
            "sigmoid" => A::sigmoid(&var),
            "tanh" => A::tanh(&var),
            "silu" => A::silu(&var),
            _ => unreachable!(),
        };
        return r.map(wrap_var).map_err(aerr);
    }
    let t = require_tensor_like(v, name)?;
    let r = match name {
        "neg" => T::neg(&t),
        "abs" => T::abs(&t),
        "sqrt" => T::sqrt(&t),
        "exp" => nyx_tensor::exp(&t),
        "log" => nyx_tensor::log(&t),
        "relu" => nyx_tensor::relu(&t),
        "sigmoid" => nyx_tensor::sigmoid(&t),
        "tanh" => nyx_tensor::tanh(&t),
        "silu" => nyx_tensor::silu(&t),
        _ => unreachable!(),
    };
    r.map(wrap_tensor).map_err(terr)
}

fn pair_arg(v: &Value, what: &str) -> Result<(usize, usize), NyxError> {
    as_pair(v, what)
}

fn opt_pair(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
    default: (usize, usize),
) -> Result<(usize, usize), NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        Some(v) if !matches!(v, Value::None) => pair_arg(v, name),
        _ => Ok(default),
    }
}

fn require_var_arg(v: &Value, what: &str) -> Result<Var, NyxError> {
    as_var(v).ok_or_else(|| NyxError::type_error(format!("{} must be a Var or Tensor", what)))
}

fn ignore_index_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
) -> Result<Option<i64>, NyxError> {
    match opt_arg(args, kwargs, idx, "ignore_index") {
        None | Some(Value::None) => Ok(None),
        Some(v) => Ok(Some(as_i64(v, "ignore_index")?)),
    }
}

fn reduction_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
) -> Result<String, NyxError> {
    match opt_arg(args, kwargs, idx, "reduction") {
        None | Some(Value::None) => Ok("mean".to_string()),
        Some(v) => as_string(v, "reduction"),
    }
}

fn concat_stack(name: &str, args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let items: Vec<Value>;
    let mut dim_v: Option<&Value> = kwarg(kwargs, "dim").or_else(|| kwarg(kwargs, "axis"));
    let Some(first) = args.first() else {
        return Err(NyxError::type_error(format!(
            "{}() requires at least one tensor",
            name
        )));
    };
    if let Some(seq) = seq_items(first) {
        if !seq.is_empty() && seq.iter().all(is_tensor_like) {
            items = seq;
            if dim_v.is_none() {
                dim_v = args.get(1);
            }
        } else {
            items = args.to_vec();
        }
    } else {
        let mut all = args.to_vec();
        let mut keep = all.len();
        if dim_v.is_none()
            && keep >= 2
            && is_scalar_value(&all[keep - 1])
            && all[..keep - 1].iter().all(is_tensor_like)
        {
            dim_v = Some(&args[keep - 1]);
            keep -= 1;
        }
        all.truncate(keep);
        items = all;
    }
    if items.is_empty() {
        return Err(NyxError::value_error(format!(
            "{}() requires at least one tensor",
            name
        )));
    }
    let axis = match dim_v {
        Some(v) if !matches!(v, Value::None) => as_isize(v, "dim")?,
        _ => 0,
    };
    if items.iter().any(is_var) {
        let mut vars = Vec::with_capacity(items.len());
        for item in &items {
            vars.push(as_var(item).ok_or_else(|| {
                NyxError::type_error(format!("{}() expects all inputs to be tensors", name))
            })?);
        }
        let r = if name == "concat" {
            A::concat(&vars, axis)
        } else {
            A::stack(&vars, axis)
        };
        r.map(wrap_var).map_err(aerr)
    } else {
        let mut ts = Vec::with_capacity(items.len());
        for item in &items {
            ts.push(value_to_tensor(item, None)?);
        }
        let r = if name == "concat" {
            nyx_tensor::concat(&ts, axis)
        } else {
            nyx_tensor::stack(&ts, axis)
        };
        r.map(wrap_tensor).map_err(terr)
    }
}

fn compare_values(op: &str, a: &Value, b: &Value) -> Result<Value, NyxError> {
    let ta = require_tensor_like(a, "a")?.cast(DType::F64);
    let tb = require_tensor_like(b, "b")?.cast(DType::F64);
    let out = match op {
        "equal" => T::equal(&ta, &tb),
        "ne" => T::compare_scalar(&T::equal(&ta, &tb).map_err(terr)?, 0.0, CompareKind::Eq),
        "lt" => T::compare_scalar(&T::sub(&ta, &tb).map_err(terr)?, 0.0, CompareKind::Lt),
        "le" => T::compare_scalar(&T::sub(&ta, &tb).map_err(terr)?, 0.0, CompareKind::Le),
        "gt" => T::compare_scalar(&T::sub(&ta, &tb).map_err(terr)?, 0.0, CompareKind::Gt),
        "ge" => T::compare_scalar(&T::sub(&ta, &tb).map_err(terr)?, 0.0, CompareKind::Ge),
        _ => unreachable!(),
    };
    out.map(wrap_tensor).map_err(terr)
}

fn cpu_info_dict() -> Value {
    let info = nyx_tensor::cpu::detect_cpu();
    dict_of(vec![
        ("logical_cpus", Value::Int(info.logical_cpus as i64)),
        ("architecture", Value::str(info.architecture)),
        ("simd_backend", Value::str(info.simd_backend)),
        ("avx", Value::Bool(info.features.avx)),
        ("fma", Value::Bool(info.features.fma)),
        ("neon", Value::Bool(info.features.neon)),
    ])
}

fn cuda_info_dict() -> Value {
    let p = nyx_tensor::cpu::probe_cuda();
    let devices: Vec<Value> = p
        .devices
        .iter()
        .map(|d| {
            dict_of(vec![
                ("index", Value::Int(d.index as i64)),
                ("name", Value::str(&d.name)),
                (
                    "total_memory_bytes",
                    Value::Int(d.total_memory_bytes as i64),
                ),
                (
                    "compute_capability",
                    match d.compute_capability {
                        Some((major, minor)) => Value::str(&format!("{}.{}", major, minor)),
                        None => Value::None,
                    },
                ),
            ])
        })
        .collect();
    dict_of(vec![
        ("available", Value::Bool(p.available)),
        ("reason", Value::str(&p.reason)),
        ("driver_loaded", Value::Bool(p.driver_loaded)),
        (
            "driver_version",
            match p.driver_version {
                Some(v) => Value::Int(v as i64),
                None => Value::None,
            },
        ),
        ("devices", Value::list(devices)),
    ])
}

/// Hardware probe for the OpenCL GPU backend.  `available` only means a
/// usable GPU device was discovered; actual kernel execution is reported by
/// `gpu_self_test`.
fn opencl_info_dict() -> Value {
    let p = nyx_tensor::gpu::probe_opencl();
    let platforms: Vec<Value> = p
        .platforms
        .iter()
        .map(|pl| {
            dict_of(vec![
                ("index", Value::Int(pl.index as i64)),
                ("name", Value::str(&pl.name)),
                ("vendor", Value::str(&pl.vendor)),
                ("version", Value::str(&pl.version)),
                ("gpu_devices", Value::Int(pl.devices_gpu as i64)),
                ("cpu_devices", Value::Int(pl.devices_cpu as i64)),
            ])
        })
        .collect();
    let devices: Vec<Value> = p
        .devices
        .iter()
        .map(|d| {
            dict_of(vec![
                ("index", Value::Int(d.index as i64)),
                ("name", Value::str(&d.name)),
                ("platform", Value::str(&d.platform_name)),
                ("vendor", Value::str(&d.vendor)),
                ("driver_version", Value::str(&d.driver_version)),
                ("device_version", Value::str(&d.device_version)),
                ("opencl_c_version", Value::str(&d.opencl_c_version)),
                ("compute_units", Value::Int(d.compute_units as i64)),
                ("max_clock_mhz", Value::Int(d.max_clock_mhz as i64)),
                (
                    "global_memory_bytes",
                    Value::Int(d.global_memory_bytes as i64),
                ),
                (
                    "local_memory_bytes",
                    Value::Int(d.local_memory_bytes as i64),
                ),
                (
                    "max_work_group_size",
                    Value::Int(d.max_work_group_size as i64),
                ),
            ])
        })
        .collect();
    dict_of(vec![
        ("available", Value::Bool(p.available)),
        ("reason", Value::str(&p.reason)),
        ("platforms", Value::list(platforms)),
        ("devices", Value::list(devices)),
        (
            "excluded_cpu_devices",
            Value::list(
                p.excluded_cpu_devices
                    .iter()
                    .map(|s| Value::str(s))
                    .collect(),
            ),
        ),
    ])
}

/// Open a real GPU context, compile the OpenCL program, run the execution
/// self-test and report exactly where it ran.  Never claims GPU execution when
/// no device executed a kernel.
fn gpu_self_test_dict() -> Value {
    let ctx = match nyx_tensor::gpu::GpuContext::open_default() {
        Ok(c) => c,
        Err(e) => {
            return dict_of(vec![
                ("executed_on_gpu", Value::Bool(false)),
                ("passed", Value::Bool(false)),
                ("fallback", Value::str("cpu")),
                ("error", Value::str(&e.to_string())),
            ])
        }
    };
    match ctx.verify_execution() {
        Ok(st) => dict_of(vec![
            ("executed_on_gpu", Value::Bool(true)),
            ("passed", Value::Bool(st.passed)),
            ("device", Value::str(&st.device_name)),
            ("backend", Value::str("opencl")),
            ("n", Value::Int(st.n as i64)),
            ("max_abs_error", Value::Float(st.max_abs_error as f64)),
            ("sum_abs_error", Value::Float(st.sum_abs_error as f64)),
            ("program_build_ms", Value::Float(ctx.program_build_ms())),
            ("kernel_ms", Value::Float(st.kernel_ms)),
            ("e2e_ms", Value::Float(st.e2e_ms)),
        ]),
        Err(e) => dict_of(vec![
            ("executed_on_gpu", Value::Bool(true)),
            ("passed", Value::Bool(false)),
            ("error", Value::str(&e.to_string())),
        ]),
    }
}

pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let res = match name {
        // ---- constructors ----
        "tensor" | "var" => construct_tensor(name == "var", args, kwargs),
        "zeros" | "ones" | "randn" | "rand" => (|| {
            let shape = shape_arg(args, kwargs, name)?;
            let dt = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let t = match name {
                "zeros" => Ok(Tensor::zeros(&shape, dt)),
                "ones" => Ok(Tensor::ones(&shape, dt)),
                "randn" => {
                    let seed = opt_seed(&[], kwargs, 0, "seed")?;
                    T::randn(&shape, dt, seed)
                }
                _ => {
                    let seed = opt_seed(&[], kwargs, 0, "seed")?;
                    T::rand(&shape, dt, seed)
                }
            }
            .map_err(terr)?;
            let t = move_opt_device(t, kwargs)?;
            Ok(wrap_tensor(t))
        })(),
        "full" => (|| {
            let seq_first = matches!(args.first(), Some(Value::List(_)) | Some(Value::Tuple(_)));
            let (shape, fill) = if seq_first && args.len() >= 2 {
                (
                    as_shape(&args[0], "shape")?,
                    as_f64(&args[1], "fill_value")?,
                )
            } else if let Some(v) = kwarg(kwargs, "fill_value").or_else(|| kwarg(kwargs, "value")) {
                (shape_arg(args, kwargs, "full")?, as_f64(v, "fill_value")?)
            } else if args.len() >= 2 {
                let fill = as_f64(args.last().unwrap(), "fill_value")?;
                (shape_from_args(&args[..args.len() - 1], "shape")?, fill)
            } else {
                return Err(NyxError::type_error(
                    "full() expects a shape and a fill value",
                ));
            };
            let dt = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            let t = Tensor::full(&shape, fill, dt);
            let t = move_opt_device(t, kwargs)?;
            Ok(wrap_tensor(t))
        })(),
        "zeros_like" | "ones_like" | "full_like" => (|| {
            let x = arg0(args, kwargs, name)?;
            let t = require_tensor_like(x, "input")?;
            let dt = opt_dtype(kwarg(kwargs, "dtype"), t.dtype())?;
            let out = match name {
                "zeros_like" => Tensor::zeros(t.shape(), dt),
                "ones_like" => Tensor::ones(t.shape(), dt),
                _ => {
                    let fill = match opt_arg(args, kwargs, 1, "fill_value") {
                        Some(v) if !matches!(v, Value::None) => as_f64(v, "fill_value")?,
                        _ => 1.0,
                    };
                    Tensor::full(t.shape(), fill, dt)
                }
            };
            Ok(wrap_tensor(move_opt_device(out, kwargs)?))
        })(),
        "arange" => (|| {
            let has_start = !args.is_empty() || kwarg(kwargs, "start").is_some();
            let (start_v, end_v): (&Value, &Value) = if has_start {
                let s = opt_arg(args, kwargs, 0, "start").unwrap();
                let e = opt_arg(args, kwargs, 1, "end").ok_or_else(|| {
                    NyxError::type_error("arange() missing required argument: 'end'")
                })?;
                (s, e)
            } else {
                let e = kwarg(kwargs, "end")
                    .or_else(|| args.first())
                    .ok_or_else(|| {
                        NyxError::type_error("arange() missing required argument: 'end'")
                    })?;
                let zero = Value::Int(0);
                return arange_impl(&zero, e, opt_arg(args, kwargs, 1, "step"), kwargs);
            };
            arange_impl(start_v, end_v, opt_arg(args, kwargs, 2, "step"), kwargs)
        })(),
        "eye" => (|| {
            let n = as_usize(req_arg(args, kwargs, 0, "n", "eye")?, "n")?;
            let m = match opt_arg(args, kwargs, 1, "m") {
                Some(v) if !matches!(v, Value::None) => Some(as_usize(v, "m")?),
                _ => None,
            };
            let dt = opt_dtype(kwarg(kwargs, "dtype"), DType::F32)?;
            Ok(wrap_tensor(T::eye(n, m, dt)))
        })(),
        "manual_seed" => (|| {
            let seed = as_usize(req_arg(args, kwargs, 0, "seed", "manual_seed")?, "seed")?;
            set_default_seed(seed as u64);
            Ok(Value::None)
        })(),
        "default_seed" => Ok(Value::Int(default_seed() as i64)),
        "set_default_seed" => (|| {
            let seed = as_usize(
                req_arg(args, kwargs, 0, "seed", "set_default_seed")?,
                "seed",
            )?;
            set_default_seed(seed as u64);
            Ok(Value::None)
        })(),

        // ---- elementwise binary ----
        "add" | "sub" | "mul" | "div" | "pow" | "maximum" | "minimum" => (|| {
            let a = req_arg(args, kwargs, 0, "a", name)?;
            let b = req_arg(args, kwargs, 1, "b", name)?;
            binary_values(name, a, b)
        })(),
        "matmul" => (|| {
            let a = req_arg(args, kwargs, 0, "a", "matmul")?;
            let b = req_arg(args, kwargs, 1, "b", "matmul")?;
            matmul_values(a, b)
        })(),
        "dot" => (|| {
            let a = req_arg(args, kwargs, 0, "a", "dot")?;
            let b = req_arg(args, kwargs, 1, "b", "dot")?;
            if is_var(a) || is_var(b) {
                let va = to_var_any(a, "a")?;
                let vb = to_var_any(b, "b")?;
                A::dot(&va, &vb).map(wrap_var).map_err(aerr)
            } else {
                let ta = require_tensor_like(a, "a")?;
                let tb = require_tensor_like(b, "b")?;
                T::dot(&ta, &tb).map(wrap_tensor).map_err(terr)
            }
        })(),

        // ---- elementwise unary / activations ----
        "neg" | "abs" | "sqrt" | "exp" | "log" | "relu" | "sigmoid" | "tanh" | "silu" => (|| {
            let x = arg0(args, kwargs, name)?;
            unary_value(name, x)
        })(
        ),
        "leaky_relu" => (|| {
            let x = arg0(args, kwargs, "leaky_relu")?;
            let slope = match opt_arg(args, kwargs, 1, "negative_slope") {
                Some(v) => as_f64(v, "negative_slope")?,
                None => 0.01,
            };
            if let Some(var) = as_var_opt(x) {
                A::leaky_relu(&var, slope).map(wrap_var).map_err(aerr)
            } else {
                let t = require_tensor_like(x, "leaky_relu")?;
                nyx_tensor::leaky_relu(&t, slope)
                    .map(wrap_tensor)
                    .map_err(terr)
            }
        })(),
        "gelu" => (|| {
            let x = arg0(args, kwargs, "gelu")?;
            let tanh = match opt_arg(args, kwargs, 1, "approximate") {
                Some(Value::Bool(b)) => *b,
                Some(Value::Str(s)) => &**s == "tanh",
                Some(v) => as_bool(v, "approximate")?,
                None => false,
            };
            if let Some(var) = as_var_opt(x) {
                A::gelu(&var, tanh).map(wrap_var).map_err(aerr)
            } else {
                let t = require_tensor_like(x, "gelu")?;
                nyx_tensor::gelu(&t, tanh).map(wrap_tensor).map_err(terr)
            }
        })(),
        "softmax" | "log_softmax" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, name)?)?;
            call_recv_method(name, &x, &args[1..], kwargs)
        })(),
        "clamp" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "clamp")?)?;
            call_recv_method("clamp", &x, &args[1..], kwargs)
        })(),

        // ---- reductions ----
        "sum" | "mean" | "max" | "min" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, name)?)?;
            let r = recv_of(&x)?;
            let mut full = Vec::with_capacity(args.len());
            full.push(x.clone());
            full.extend_from_slice(&args[1..]);
            let dim = parse_dim(&full, kwargs, 1, None)?;
            let keepdim = parse_keepdim(kwargs, Some(2), &full)?;
            reduce_values(name, &r, dim, keepdim)
        })(),
        "argmax" | "argmin" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, name)?)?;
            call_recv_method(name, &x, &args[1..], kwargs)
        })(),

        // ---- shape / layout ----
        "reshape" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "reshape")?)?;
            call_recv_method("reshape", &x, &args[1..], kwargs)
        })(),
        "transpose" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "transpose")?)?;
            let d0 = opt_arg(args, kwargs, 1, "dim0")
                .or_else(|| kwarg(kwargs, "d0"))
                .ok_or_else(|| {
                    NyxError::type_error("transpose() missing required argument: 'dim0'")
                })?
                .clone();
            let d1 = opt_arg(args, kwargs, 2, "dim1")
                .or_else(|| kwarg(kwargs, "d1"))
                .ok_or_else(|| {
                    NyxError::type_error("transpose() missing required argument: 'dim1'")
                })?
                .clone();
            call_recv_method("transpose", &x, &[d0, d1], &[])
        })(),
        "t" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "t")?)?;
            call_recv_method("t", &x, &[], &[])
        })(),
        "permute" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "permute")?)?;
            let axes: Vec<usize> = if args.len() == 2 {
                value_to_usize_list(&args[1], "axes")?
            } else if let Some(v) = kwarg(kwargs, "axes").or_else(|| kwarg(kwargs, "dims")) {
                value_to_usize_list(v, "axes")?
            } else {
                args[1..]
                    .iter()
                    .map(|v| as_usize(v, "axes"))
                    .collect::<Result<Vec<_>, _>>()?
            };
            let axes_v = Value::list(axes.iter().map(|&a| Value::Int(a as i64)).collect());
            call_recv_method("permute", &x, &[axes_v], &[])
        })(),
        "flatten" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "flatten")?)?;
            call_recv_method("flatten", &x, &args[1..], kwargs)
        })(),
        "unsqueeze" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "unsqueeze")?)?;
            let d = req_arg(args, kwargs, 1, "dim", "unsqueeze")?.clone();
            call_recv_method("unsqueeze", &x, &[d], &[])
        })(),
        "squeeze" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "squeeze")?)?;
            call_recv_method("squeeze", &x, &args[1..], kwargs)
        })(),
        "broadcast_to" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "broadcast_to")?)?;
            call_recv_method("broadcast_to", &x, &args[1..], kwargs)
        })(),
        "slice" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "slice")?)?;
            call_recv_method("slice", &x, &args[1..], kwargs)
        })(),
        "narrow" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "narrow")?)?;
            call_recv_method("narrow", &x, &args[1..], kwargs)
        })(),
        "select" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "select")?)?;
            call_recv_method("select", &x, &args[1..], kwargs)
        })(),
        "split" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "split")?)?;
            call_recv_method("split", &x, &args[1..], kwargs)
        })(),
        "concat" | "cat" | "stack" => concat_stack(
            if name == "stack" { "stack" } else { "concat" },
            args,
            kwargs,
        ),

        // ---- autograd controls ----
        "no_grad" => match args.first() {
            None | Some(Value::None) => Ok(make_no_grad_guard()),
            Some(f) => {
                let f = f.clone();
                let guard = no_grad();
                let out = interp.call_value(&f, Vec::new(), Vec::new());
                drop(guard);
                out
            }
        },
        "is_grad_enabled" => Ok(Value::Bool(is_grad_enabled())),
        "autograd_nll_loss" | "autograd_cross_entropy" => (|| {
            let logits = req_arg(args, kwargs, 0, "input", name)?;
            let v = require_var_arg(logits, "input")?;
            let targets =
                require_tensor_like(req_arg(args, kwargs, 1, "targets", name)?, "targets")?;
            let ignore = ignore_index_arg(args, kwargs, 2)?;
            let red = reduction_arg(args, kwargs, 3)?;
            let r = if name == "autograd_nll_loss" {
                A::nll_loss(&v, &targets, ignore, &red)
            } else {
                A::cross_entropy(&v, &targets, ignore, &red)
            };
            r.map(wrap_var).map_err(aerr)
        })(),

        // ---- embeddings / norms / convolution ----
        "embedding" => (|| {
            let w_v = req_arg(args, kwargs, 0, "weight", "embedding")?;
            let idx_v = req_arg(args, kwargs, 1, "indices", "embedding")?;
            let ids = value_to_ids(idx_v)?;
            if is_var(w_v) {
                let w = as_var(w_v).unwrap();
                let idx = Var::leaf(ids);
                A::embedding(&w, &idx).map(wrap_var).map_err(aerr)
            } else {
                let w = require_tensor_like(w_v, "weight")?;
                nyx_tensor::embedding(&w, &ids)
                    .map(wrap_tensor)
                    .map_err(terr)
            }
        })(),
        "layer_norm" => (|| {
            let x_v = req_arg(args, kwargs, 0, "input", "layer_norm")?;
            let ns = as_shape(
                req_arg(args, kwargs, 1, "normalized_shape", "layer_norm")?,
                "normalized_shape",
            )?;
            let eps = match opt_arg(args, kwargs, 4, "eps") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "eps")?,
                _ => 1e-5,
            };
            let w_v = opt_arg(args, kwargs, 2, "weight").filter(|v| !matches!(v, Value::None));
            let b_v = opt_arg(args, kwargs, 3, "bias").filter(|v| !matches!(v, Value::None));
            let any_var =
                is_var(x_v) || w_v.map_or(false, |v| is_var(v)) || b_v.map_or(false, |v| is_var(v));
            if any_var {
                let x = to_var_any(x_v, "input")?;
                let w = match w_v {
                    Some(v) => Some(to_var_any(v, "weight")?),
                    None => None,
                };
                let b = match b_v {
                    Some(v) => Some(to_var_any(v, "bias")?),
                    None => None,
                };
                A::layer_norm(&x, &ns, w.as_ref(), b.as_ref(), eps)
                    .map(wrap_var)
                    .map_err(aerr)
            } else {
                let x = require_tensor_like(x_v, "input")?;
                let wt = match w_v {
                    Some(v) => Some(require_tensor_like(v, "weight")?),
                    None => None,
                };
                let bt = match b_v {
                    Some(v) => Some(require_tensor_like(v, "bias")?),
                    None => None,
                };
                nyx_tensor::layer_norm(&x, &ns, wt.as_ref(), bt.as_ref(), eps)
                    .map(wrap_tensor)
                    .map_err(terr)
            }
        })(),
        "rms_norm" => (|| {
            let x_v = req_arg(args, kwargs, 0, "input", "rms_norm")?;
            let ns = as_shape(
                req_arg(args, kwargs, 1, "normalized_shape", "rms_norm")?,
                "normalized_shape",
            )?;
            let eps = match opt_arg(args, kwargs, 3, "eps") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "eps")?,
                _ => 1e-5,
            };
            let w_v = opt_arg(args, kwargs, 2, "weight").filter(|v| !matches!(v, Value::None));
            let any_var = is_var(x_v) || w_v.map_or(false, |v| is_var(v));
            if any_var {
                let x = to_var_any(x_v, "input")?;
                let w = match w_v {
                    Some(v) => Some(to_var_any(v, "weight")?),
                    None => None,
                };
                A::rms_norm(&x, &ns, w.as_ref(), eps)
                    .map(wrap_var)
                    .map_err(aerr)
            } else {
                let x = require_tensor_like(x_v, "input")?;
                let wt = match w_v {
                    Some(v) => Some(require_tensor_like(v, "weight")?),
                    None => None,
                };
                nyx_tensor::rms_norm(&x, &ns, wt.as_ref(), eps)
                    .map(wrap_tensor)
                    .map_err(terr)
            }
        })(),
        "batch_norm" => (|| {
            let x_v = req_arg(args, kwargs, 0, "input", "batch_norm")?;
            let opt = |i: usize, k: &str| -> Option<&Value> {
                opt_arg(args, kwargs, i, k).filter(|v| !matches!(v, Value::None))
            };
            let w_v = opt(1, "weight");
            let b_v = opt(2, "bias");
            let rm_v = opt(3, "running_mean");
            let rv_v = opt(4, "running_var");
            let training = match opt(5, "training") {
                Some(v) => as_bool(v, "training")?,
                None => false,
            };
            let momentum = match opt(6, "momentum") {
                Some(v) => as_f64(v, "momentum")?,
                None => 0.1,
            };
            let eps = match opt(7, "eps") {
                Some(v) => as_f64(v, "eps")?,
                None => 1e-5,
            };
            let rm = match rm_v {
                Some(v) => Some(require_tensor_like(v, "running_mean")?),
                None => None,
            };
            let rv = match rv_v {
                Some(v) => Some(require_tensor_like(v, "running_var")?),
                None => None,
            };
            let any_var =
                is_var(x_v) || w_v.map_or(false, |v| is_var(v)) || b_v.map_or(false, |v| is_var(v));
            if any_var {
                let x = to_var_any(x_v, "input")?;
                let w = match w_v {
                    Some(v) => Some(to_var_any(v, "weight")?),
                    None => None,
                };
                let b = match b_v {
                    Some(v) => Some(to_var_any(v, "bias")?),
                    None => None,
                };
                A::batch_norm(
                    &x,
                    w.as_ref(),
                    b.as_ref(),
                    rm.as_ref(),
                    rv.as_ref(),
                    training,
                    momentum,
                    eps,
                )
                .map(wrap_var)
                .map_err(aerr)
            } else {
                let x = require_tensor_like(x_v, "input")?;
                let wt = match w_v {
                    Some(v) => Some(require_tensor_like(v, "weight")?),
                    None => None,
                };
                let bt = match b_v {
                    Some(v) => Some(require_tensor_like(v, "bias")?),
                    None => None,
                };
                nyx_tensor::batch_norm(
                    &x,
                    wt.as_ref(),
                    bt.as_ref(),
                    rm.as_ref(),
                    rv.as_ref(),
                    training,
                    momentum,
                    eps,
                )
                .map(|(y, _, _)| wrap_tensor(y))
                .map_err(terr)
            }
        })(),
        "conv2d" => (|| {
            let x_v = req_arg(args, kwargs, 0, "input", "conv2d")?;
            let w_v = req_arg(args, kwargs, 1, "weight", "conv2d")?;
            let b_v = opt_arg(args, kwargs, 2, "bias").filter(|v| !matches!(v, Value::None));
            let stride = opt_pair(args, kwargs, 3, "stride", (1, 1))?;
            let padding = opt_pair(args, kwargs, 4, "padding", (0, 0))?;
            let dilation = opt_pair(args, kwargs, 5, "dilation", (1, 1))?;
            let groups = match opt_arg(args, kwargs, 6, "groups") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "groups")?,
                _ => 1,
            };
            if is_var(x_v) || is_var(w_v) || b_v.map_or(false, |v| is_var(v)) {
                let x = to_var_any(x_v, "input")?;
                let w = to_var_any(w_v, "weight")?;
                let b = match b_v {
                    Some(v) => Some(to_var_any(v, "bias")?),
                    None => None,
                };
                A::conv2d(&x, &w, b.as_ref(), stride, padding, dilation, groups)
                    .map(wrap_var)
                    .map_err(aerr)
            } else {
                let x = require_tensor_like(x_v, "input")?;
                let w = require_tensor_like(w_v, "weight")?;
                let b = match b_v {
                    Some(v) => Some(require_tensor_like(v, "bias")?),
                    None => None,
                };
                nyx_tensor::conv2d(&x, &w, b.as_ref(), stride, padding, dilation, groups)
                    .map(wrap_tensor)
                    .map_err(terr)
            }
        })(),
        "pool2d" => (|| {
            let x_v = req_arg(args, kwargs, 0, "input", "pool2d")?;
            let kernel = pair_arg(
                req_arg(args, kwargs, 1, "kernel_size", "pool2d")?,
                "kernel_size",
            )?;
            let stride = opt_pair(args, kwargs, 2, "stride", kernel)?;
            let padding = opt_pair(args, kwargs, 3, "padding", (0, 0))?;
            let is_max = match kwarg(kwargs, "mode").or_else(|| kwarg(kwargs, "type")) {
                Some(Value::Str(s)) => {
                    let s = s.to_ascii_lowercase();
                    if s == "avg" || s == "average" {
                        false
                    } else if s == "max" {
                        true
                    } else {
                        return Err(NyxError::value_error(format!(
                            "pool2d mode must be 'max' or 'avg', got '{}'",
                            s
                        )));
                    }
                }
                Some(v) => as_bool(v, "is_max")?,
                None => match kwarg(kwargs, "is_max") {
                    Some(v) => as_bool(v, "is_max")?,
                    None => true,
                },
            };
            if is_var(x_v) {
                let x = as_var(x_v).unwrap();
                A::pool2d(&x, kernel, stride, padding, is_max)
                    .map(wrap_var)
                    .map_err(aerr)
            } else {
                let x = require_tensor_like(x_v, "input")?;
                nyx_tensor::pool2d(&x, kernel, stride, padding, is_max)
                    .map(wrap_tensor)
                    .map_err(terr)
            }
        })(),
        "dropout" => (|| {
            let x = arg0(args, kwargs, "dropout")?;
            let p = match opt_arg(args, kwargs, 1, "p") {
                Some(v) if !matches!(v, Value::None) => as_f64(v, "p")?,
                _ => 0.5,
            };
            let training = match opt_arg(args, kwargs, 2, "training") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "training")?,
                _ => true,
            };
            let seed = opt_seed(args, kwargs, 3, "seed")?;
            if let Some(var) = as_var_opt(x) {
                A::dropout(&var, p, training, seed)
                    .map(wrap_var)
                    .map_err(aerr)
            } else {
                let t = require_tensor_like(x, "dropout")?;
                if !t.dtype().is_float() {
                    return Err(NyxError::type_error(
                        "dropout requires a floating-point tensor",
                    ));
                }
                if !(0.0..1.0).contains(&p) {
                    return Err(NyxError::value_error(format!(
                        "dropout probability must be in [0, 1), got {}",
                        p
                    )));
                }
                if !training || p == 0.0 {
                    return Ok(wrap_tensor(t));
                }
                let mask = A::dropout_mask(t.shape(), p, true, seed, t.dtype()).map_err(aerr)?;
                T::mul(&t, &mask).map(wrap_tensor).map_err(terr)
            }
        })(),

        // ---- dtype / device / layout ----
        "cast" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "cast")?)?;
            let dt_v = opt_arg(args, kwargs, 1, "dtype")
                .ok_or_else(|| NyxError::type_error("cast() missing required argument: 'dtype'"))?
                .clone();
            let dt = as_dtype(&dt_v)?;
            cast_recv(&recv_of(&x)?, dt)
        })(),
        "contiguous" | "clone" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, name)?)?;
            call_recv_method(name, &x, &[], &[])
        })(),
        "to_device" => (|| {
            let x = as_recv_arg(arg0(args, kwargs, "to_device")?)?;
            let d = req_arg(args, kwargs, 1, "device", "to_device")?.clone();
            call_recv_method("to_device", &x, &[d], &[])
        })(),

        // ---- comparisons ----
        "equal" | "ne" | "lt" | "le" | "gt" | "ge" => (|| {
            let a = req_arg(args, kwargs, 0, "a", name)?;
            let b = req_arg(args, kwargs, 1, "b", name)?;
            compare_values(name, a, b)
        })(),
        "allclose" => (|| {
            let a = require_tensor_like(req_arg(args, kwargs, 0, "a", "allclose")?, "a")?;
            let b = require_tensor_like(req_arg(args, kwargs, 1, "b", "allclose")?, "b")?;
            let rtol = match opt_arg(args, kwargs, 2, "rtol") {
                Some(v) => as_f64(v, "rtol")?,
                None => 1e-5,
            };
            let atol = match opt_arg(args, kwargs, 3, "atol") {
                Some(v) => as_f64(v, "atol")?,
                None => 1e-8,
            };
            let (ok, _) = nyx_tensor::allclose(&a, &b, rtol, atol).map_err(terr)?;
            Ok(Value::Bool(ok))
        })(),
        "max_abs_diff" => (|| {
            let a = require_tensor_like(req_arg(args, kwargs, 0, "a", "max_abs_diff")?, "a")?;
            let b = require_tensor_like(req_arg(args, kwargs, 1, "b", "max_abs_diff")?, "b")?;
            Ok(Value::Float(
                nyx_tensor::max_abs_diff(&a, &b).map_err(terr)?,
            ))
        })(),
        "dot_flat" => (|| {
            let a = require_tensor_like(req_arg(args, kwargs, 0, "a", "dot_flat")?, "a")?;
            let b = require_tensor_like(req_arg(args, kwargs, 1, "b", "dot_flat")?, "b")?;
            Ok(Value::Float(nyx_tensor::dot_flat(&a, &b).map_err(terr)?))
        })(),

        // ---- hardware / diagnostics ----
        "cuda_available" => Ok(Value::Bool(nyx_tensor::cpu::probe_cuda().available)),
        "cuda_info" => Ok(cuda_info_dict()),
        "gpu_available" => Ok(Value::Bool(nyx_tensor::gpu::probe_opencl().available)),
        "gpu_info" => Ok(opencl_info_dict()),
        "gpu_self_test" => Ok(gpu_self_test_dict()),
        "cpu_info" => Ok(cpu_info_dict()),
        "device_info" => {
            let probe = nyx_tensor::cpu::probe_cuda();
            let devices: Vec<Value> = probe
                .devices
                .iter()
                .map(|d| {
                    dict_of(vec![
                        ("index", Value::Int(d.index as i64)),
                        ("name", Value::str(&d.name)),
                        (
                            "total_memory_bytes",
                            Value::Int(d.total_memory_bytes as i64),
                        ),
                    ])
                })
                .collect();
            let gpu = nyx_tensor::gpu::probe_opencl();
            let gpu_names: Vec<Value> = gpu.devices.iter().map(|d| Value::str(&d.name)).collect();
            Ok(dict_of(vec![
                ("cpu", cpu_info_dict()),
                ("cuda_available", Value::Bool(probe.available)),
                ("cuda_reason", Value::str(&probe.reason)),
                ("cuda_devices", Value::list(devices)),
                ("gpu_backend", Value::str("opencl")),
                ("opencl_gpu_available", Value::Bool(gpu.available)),
                ("opencl_gpu_reason", Value::str(&gpu.reason)),
                ("opencl_gpu_devices", Value::list(gpu_names)),
                (
                    "tensor_placement",
                    Value::str(
                        "cpu-only; GPU execution uses nyx_tensor::gpu (GpuContext/GpuTensor)",
                    ),
                ),
            ]))
        }
        "memory_stats" => {
            let s = nyx_tensor::cpu::pool_stats();
            Ok(dict_of(vec![
                ("hits", Value::Int(s.hits as i64)),
                ("misses", Value::Int(s.misses as i64)),
            ]))
        }
        "reset_memory_stats" => {
            nyx_tensor::cpu::reset_pool_stats();
            Ok(Value::None)
        }
        "dtypes" => Ok(Value::list(
            DType::ALL.iter().map(|d| Value::str(d.name())).collect(),
        )),
        "devices" => {
            let mut out = vec![Value::str("cpu")];
            let probe = nyx_tensor::cpu::probe_cuda();
            if probe.available {
                for d in &probe.devices {
                    out.push(Value::str(&format!("cuda:{}", d.index)));
                }
            }
            Ok(Value::list(out))
        }

        _ => return None,
    };
    Some(res)
}

fn arange_impl(
    start_v: &Value,
    end_v: &Value,
    step_v: Option<&Value>,
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let start = as_f64(start_v, "start")?;
    let end = as_f64(end_v, "end")?;
    let step_v = match step_v {
        Some(v) if !matches!(v, Value::None) => Some(v),
        _ => kwarg(kwargs, "step"),
    };
    let step = match step_v {
        Some(v) => as_f64(v, "step")?,
        None => 1.0,
    };
    let any_float = matches!(start_v, Value::Float(_))
        || matches!(end_v, Value::Float(_))
        || matches!(step_v, Some(Value::Float(_)));
    let dt = opt_dtype(
        kwarg(kwargs, "dtype"),
        if any_float { DType::F32 } else { DType::I64 },
    )?;
    T::arange(start, end, step, dt)
        .map(wrap_tensor)
        .map_err(terr)
}
