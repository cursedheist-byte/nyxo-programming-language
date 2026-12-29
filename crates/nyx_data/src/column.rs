//! Typed, nullable columns with a contiguous string arena for `Str` data.

use std::cmp::Ordering;

use crate::value::{float_key_bits, float_order, hash_bytes, hash_mix, CmpOp, DataType, Value};
use crate::{DataError, Result};

/// Maximum byte length of a string column arena (offsets are `u32`).
const MAX_ARENA: usize = u32::MAX as usize;

#[inline]
fn all_valid_flags(valid: &[bool]) -> bool {
    valid.iter().all(|&v| v)
}

#[inline]
fn mask_and_by<F: Fn(usize) -> bool>(mask: &mut [bool], keep: F) {
    for r in 0..mask.len() {
        if mask[r] {
            mask[r] = keep(r);
        }
    }
}

/// Build a fresh predicate mask for a typed slice.  The comparison operator
/// is matched once outside the row loop so each arm is a tight, vectorisable
/// scan using IEEE semantics (NaN compares false except `!=`).
macro_rules! predicate_cmp_mask {
    ($values:expr, $valid:expr, $l:expr, $op:expr) => {{
        let values = $values;
        let valid = $valid;
        let l = $l;
        let op = $op;
        if all_valid_flags(valid) {
            match op {
                CmpOp::Eq => values.iter().map(|&v| v == l).collect(),
                CmpOp::Ne => values.iter().map(|&v| v != l).collect(),
                CmpOp::Lt => values.iter().map(|&v| v < l).collect(),
                CmpOp::Le => values.iter().map(|&v| v <= l).collect(),
                CmpOp::Gt => values.iter().map(|&v| v > l).collect(),
                CmpOp::Ge => values.iter().map(|&v| v >= l).collect(),
                CmpOp::IsNull | CmpOp::IsNotNull => unreachable!(),
            }
        } else {
            match op {
                CmpOp::Eq => values
                    .iter()
                    .zip(valid.iter())
                    .map(|(&v, &ok)| ok && v == l)
                    .collect(),
                CmpOp::Ne => values
                    .iter()
                    .zip(valid.iter())
                    .map(|(&v, &ok)| ok && v != l)
                    .collect(),
                CmpOp::Lt => values
                    .iter()
                    .zip(valid.iter())
                    .map(|(&v, &ok)| ok && v < l)
                    .collect(),
                CmpOp::Le => values
                    .iter()
                    .zip(valid.iter())
                    .map(|(&v, &ok)| ok && v <= l)
                    .collect(),
                CmpOp::Gt => values
                    .iter()
                    .zip(valid.iter())
                    .map(|(&v, &ok)| ok && v > l)
                    .collect(),
                CmpOp::Ge => values
                    .iter()
                    .zip(valid.iter())
                    .map(|(&v, &ok)| ok && v >= l)
                    .collect(),
                CmpOp::IsNull | CmpOp::IsNotNull => unreachable!(),
            }
        }
    }};
}

/// Conjunction update of an existing mask with one typed comparison.
macro_rules! predicate_cmp_mask_inplace {
    ($values:expr, $valid:expr, $l:expr, $op:expr, $mask:expr) => {{
        let values = $values;
        let valid = $valid;
        let l = $l;
        let op = $op;
        let mask = $mask;
        if all_valid_flags(valid) {
            match op {
                CmpOp::Eq => mask_and_by(mask, |r| values[r] == l),
                CmpOp::Ne => mask_and_by(mask, |r| values[r] != l),
                CmpOp::Lt => mask_and_by(mask, |r| values[r] < l),
                CmpOp::Le => mask_and_by(mask, |r| values[r] <= l),
                CmpOp::Gt => mask_and_by(mask, |r| values[r] > l),
                CmpOp::Ge => mask_and_by(mask, |r| values[r] >= l),
                CmpOp::IsNull | CmpOp::IsNotNull => unreachable!(),
            }
        } else {
            match op {
                CmpOp::Eq => mask_and_by(mask, |r| valid[r] && values[r] == l),
                CmpOp::Ne => mask_and_by(mask, |r| valid[r] && values[r] != l),
                CmpOp::Lt => mask_and_by(mask, |r| valid[r] && values[r] < l),
                CmpOp::Le => mask_and_by(mask, |r| valid[r] && values[r] <= l),
                CmpOp::Gt => mask_and_by(mask, |r| valid[r] && values[r] > l),
                CmpOp::Ge => mask_and_by(mask, |r| valid[r] && values[r] >= l),
                CmpOp::IsNull | CmpOp::IsNotNull => unreachable!(),
            }
        }
    }};
}

/// A typed column.  Every variant stores a validity slot per row; invalid
/// slots are nulls.  `Str` stores all bytes in one [`String`] arena with
/// `offsets.len() == rows + 1` (monotonic, `offsets[0] == 0`,
/// `offsets[rows] == data.len()`); invalid rows have an empty slice.
#[derive(Clone, Debug)]
pub enum Column {
    Int {
        values: Vec<i64>,
        valid: Vec<bool>,
    },
    Float {
        values: Vec<f64>,
        valid: Vec<bool>,
    },
    Bool {
        values: Vec<bool>,
        valid: Vec<bool>,
    },
    Str {
        data: String,
        offsets: Vec<u32>,
        valid: Vec<bool>,
    },
}

impl Column {
    // -----------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------

    /// Non-null integer column.
    pub fn from_ints<I: IntoIterator<Item = i64>>(values: I) -> Column {
        let values: Vec<i64> = values.into_iter().collect();
        let valid = vec![true; values.len()];
        Column::Int { values, valid }
    }

    /// Nullable integer column.
    pub fn from_opt_ints<I: IntoIterator<Item = Option<i64>>>(values: I) -> Column {
        let iter = values.into_iter();
        let (lo, _) = iter.size_hint();
        let mut out = Vec::with_capacity(lo);
        let mut valid = Vec::with_capacity(lo);
        for v in iter {
            match v {
                Some(x) => {
                    out.push(x);
                    valid.push(true);
                }
                None => {
                    out.push(0);
                    valid.push(false);
                }
            }
        }
        Column::Int { values: out, valid }
    }

    /// Non-null float column.
    pub fn from_floats<I: IntoIterator<Item = f64>>(values: I) -> Column {
        let values: Vec<f64> = values.into_iter().collect();
        let valid = vec![true; values.len()];
        Column::Float { values, valid }
    }

    /// Nullable float column.
    pub fn from_opt_floats<I: IntoIterator<Item = Option<f64>>>(values: I) -> Column {
        let iter = values.into_iter();
        let (lo, _) = iter.size_hint();
        let mut out = Vec::with_capacity(lo);
        let mut valid = Vec::with_capacity(lo);
        for v in iter {
            match v {
                Some(x) => {
                    out.push(x);
                    valid.push(true);
                }
                None => {
                    out.push(0.0);
                    valid.push(false);
                }
            }
        }
        Column::Float { values: out, valid }
    }

    /// Non-null boolean column.
    pub fn from_bools<I: IntoIterator<Item = bool>>(values: I) -> Column {
        let values: Vec<bool> = values.into_iter().collect();
        let valid = vec![true; values.len()];
        Column::Bool { values, valid }
    }

    /// Nullable boolean column.
    pub fn from_opt_bools<I: IntoIterator<Item = Option<bool>>>(values: I) -> Column {
        let iter = values.into_iter();
        let (lo, _) = iter.size_hint();
        let mut out = Vec::with_capacity(lo);
        let mut valid = Vec::with_capacity(lo);
        for v in iter {
            match v {
                Some(x) => {
                    out.push(x);
                    valid.push(true);
                }
                None => {
                    out.push(false);
                    valid.push(false);
                }
            }
        }
        Column::Bool { values: out, valid }
    }

    /// Non-null string column (arena-backed).
    pub fn from_strs<I, S>(items: I) -> Column
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let iter = items.into_iter();
        let (lo, _) = iter.size_hint();
        let mut data = String::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(lo + 1);
        let mut valid: Vec<bool> = Vec::with_capacity(lo);
        offsets.push(0);
        for s in iter {
            data.push_str(s.as_ref());
            offsets.push(u32::try_from(data.len()).expect("string column arena exceeds 4 GiB"));
            valid.push(true);
        }
        Column::Str {
            data,
            offsets,
            valid,
        }
    }

    /// Nullable string column (arena-backed).
    pub fn from_opt_strs<I, S>(items: I) -> Column
    where
        I: IntoIterator<Item = Option<S>>,
        S: AsRef<str>,
    {
        let iter = items.into_iter();
        let (lo, _) = iter.size_hint();
        let mut data = String::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(lo + 1);
        let mut valid: Vec<bool> = Vec::with_capacity(lo);
        offsets.push(0);
        for item in iter {
            match item {
                Some(s) => {
                    data.push_str(s.as_ref());
                    valid.push(true);
                }
                None => valid.push(false),
            }
            offsets.push(u32::try_from(data.len()).expect("string column arena exceeds 4 GiB"));
        }
        Column::Str {
            data,
            offsets,
            valid,
        }
    }

    /// Empty column of the given type, optionally reserving capacity.
    pub fn with_capacity(data_type: DataType, rows: usize) -> Column {
        match data_type {
            DataType::Int => Column::Int {
                values: Vec::with_capacity(rows),
                valid: Vec::with_capacity(rows),
            },
            DataType::Float => Column::Float {
                values: Vec::with_capacity(rows),
                valid: Vec::with_capacity(rows),
            },
            DataType::Bool => Column::Bool {
                values: Vec::with_capacity(rows),
                valid: Vec::with_capacity(rows),
            },
            DataType::Str => {
                let mut offsets = Vec::with_capacity(rows + 1);
                offsets.push(0);
                Column::Str {
                    data: String::with_capacity(rows.saturating_mul(8)),
                    offsets,
                    valid: Vec::with_capacity(rows),
                }
            }
        }
    }

    /// Build a column from heterogeneous [`Value`]s.  `Float` columns accept
    /// `Int` values (widened); every other non-null value must match the
    /// requested type.
    pub fn from_values(data_type: DataType, values: &[Value]) -> Result<Column> {
        let mut col = Column::with_capacity(data_type, values.len());
        for v in values {
            col.push_value(v.clone())?;
        }
        Ok(col)
    }

    // -----------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------

    /// Number of rows.
    pub fn len(&self) -> usize {
        match self {
            Column::Int { valid, .. }
            | Column::Float { valid, .. }
            | Column::Bool { valid, .. } => valid.len(),
            Column::Str { valid, .. } => valid.len(),
        }
    }

    /// True when the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Column logical type.
    pub fn data_type(&self) -> DataType {
        match self {
            Column::Int { .. } => DataType::Int,
            Column::Float { .. } => DataType::Float,
            Column::Bool { .. } => DataType::Bool,
            Column::Str { .. } => DataType::Str,
        }
    }

    /// Validity slice (`true` = non-null).
    pub fn validity(&self) -> &[bool] {
        match self {
            Column::Int { valid, .. }
            | Column::Float { valid, .. }
            | Column::Bool { valid, .. } => valid,
            Column::Str { valid, .. } => valid,
        }
    }

    /// Number of null cells.
    pub fn null_count(&self) -> usize {
        self.validity().iter().filter(|v| !**v).count()
    }

    /// True when row `row` is non-null (panics if out of bounds).
    pub fn is_valid(&self, row: usize) -> bool {
        self.validity()[row]
    }

    /// Integer values slice (`None` for non-`Int` columns).
    pub fn int_values(&self) -> Option<&[i64]> {
        match self {
            Column::Int { values, .. } => Some(values.as_slice()),
            _ => None,
        }
    }

    /// Float values slice (`None` for non-`Float` columns).
    pub fn float_values(&self) -> Option<&[f64]> {
        match self {
            Column::Float { values, .. } => Some(values.as_slice()),
            _ => None,
        }
    }

    /// Boolean values slice (`None` for non-`Bool` columns).
    pub fn bool_values(&self) -> Option<&[bool]> {
        match self {
            Column::Bool { values, .. } => Some(values.as_slice()),
            _ => None,
        }
    }

    /// Borrowed string slice at `row` for a valid `Str` cell.
    pub fn opt_str_at(&self, row: usize) -> Option<&str> {
        match self {
            Column::Str {
                data,
                offsets,
                valid,
            } => {
                if valid[row] {
                    Some(&data[offsets[row] as usize..offsets[row + 1] as usize])
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Borrowed string at `row`: panics on a non-`Str` column and returns
    /// `""` for a null cell.
    pub fn str_at(&self, row: usize) -> &str {
        match self {
            Column::Str { .. } => self.opt_str_at(row).unwrap_or(""),
            _ => panic!("str_at called on a {} column", self.data_type()),
        }
    }

    /// Materialize row `row` as a [`Value`] (`Value::Null` for invalid slots).
    pub fn get(&self, row: usize) -> Value {
        match self {
            Column::Int { values, valid } => {
                if valid[row] {
                    Value::Int(values[row])
                } else {
                    Value::Null
                }
            }
            Column::Float { values, valid } => {
                if valid[row] {
                    Value::Float(values[row])
                } else {
                    Value::Null
                }
            }
            Column::Bool { values, valid } => {
                if valid[row] {
                    Value::Bool(values[row])
                } else {
                    Value::Null
                }
            }
            Column::Str { .. } => match self.opt_str_at(row) {
                Some(s) => Value::Str(s.to_string()),
                None => Value::Null,
            },
        }
    }

    /// Canonical non-negative numeric contribution of a cell for
    /// order-insensitive table fingerprints: null -> 0, int/float -> numeric
    /// value, bool -> 1/0, string -> sum of its UTF-8 bytes.  Used by tests
    /// and the benchmark harness to compare tables across languages.
    pub fn fingerprint_value(&self, row: usize) -> f64 {
        match self {
            Column::Int { values, valid } => {
                if valid[row] {
                    values[row] as f64
                } else {
                    0.0
                }
            }
            Column::Float { values, valid } => {
                if valid[row] {
                    values[row]
                } else {
                    0.0
                }
            }
            Column::Bool { values, valid } => {
                if valid[row] && values[row] {
                    1.0
                } else {
                    0.0
                }
            }
            Column::Str { .. } => match self.opt_str_at(row) {
                Some(s) => s.bytes().map(|b| b as f64).sum(),
                None => 0.0,
            },
        }
    }

    // -----------------------------------------------------------------
    // Push API
    // -----------------------------------------------------------------

    /// Append a null value.
    pub fn push_null(&mut self) {
        match self {
            Column::Int { values, valid } => {
                values.push(0);
                valid.push(false);
            }
            Column::Float { values, valid } => {
                values.push(0.0);
                valid.push(false);
            }
            Column::Bool { values, valid } => {
                values.push(false);
                valid.push(false);
            }
            Column::Str { offsets, valid, .. } => {
                let last = *offsets.last().expect("string column offsets initialized");
                offsets.push(last);
                valid.push(false);
            }
        }
    }

    /// Append an integer (only valid on `Int` columns).
    pub fn push_int(&mut self, v: i64) -> Result<()> {
        match self {
            Column::Int { values, valid } => {
                values.push(v);
                valid.push(true);
                Ok(())
            }
            _ => Err(DataError::Type(format!(
                "cannot push int into {} column",
                self.data_type()
            ))),
        }
    }

    /// Append a float (only valid on `Float` columns).
    pub fn push_float(&mut self, v: f64) -> Result<()> {
        match self {
            Column::Float { values, valid } => {
                values.push(v);
                valid.push(true);
                Ok(())
            }
            _ => Err(DataError::Type(format!(
                "cannot push float into {} column",
                self.data_type()
            ))),
        }
    }

    /// Append a boolean (only valid on `Bool` columns).
    pub fn push_bool(&mut self, v: bool) -> Result<()> {
        match self {
            Column::Bool { values, valid } => {
                values.push(v);
                valid.push(true);
                Ok(())
            }
            _ => Err(DataError::Type(format!(
                "cannot push bool into {} column",
                self.data_type()
            ))),
        }
    }

    /// Append a string slice (only valid on `Str` columns).
    pub fn push_str(&mut self, s: &str) -> Result<()> {
        match self {
            Column::Str {
                data,
                offsets,
                valid,
            } => {
                let new_len = data
                    .len()
                    .checked_add(s.len())
                    .filter(|n| *n <= MAX_ARENA)
                    .ok_or_else(|| {
                        DataError::Schema("string column arena exceeds 4 GiB".to_string())
                    })?;
                data.push_str(s);
                offsets.push(new_len as u32);
                valid.push(true);
                Ok(())
            }
            _ => Err(DataError::Type(format!(
                "cannot push string into {} column",
                self.data_type()
            ))),
        }
    }

    /// Append any [`Value`]; `Null` appends a null, `Int` widens into a
    /// `Float` column, everything else must match the column type.
    pub fn push_value(&mut self, v: Value) -> Result<()> {
        match v {
            Value::Null => {
                self.push_null();
                Ok(())
            }
            Value::Int(i) => match self {
                Column::Int { .. } => self.push_int(i),
                Column::Float { .. } => self.push_float(i as f64),
                _ => Err(DataError::Type(format!(
                    "cannot push int into {} column",
                    self.data_type()
                ))),
            },
            Value::Float(x) => self.push_float(x),
            Value::Bool(b) => self.push_bool(b),
            Value::Str(s) => self.push_str(&s),
        }
    }

    // -----------------------------------------------------------------
    // Structural operations
    // -----------------------------------------------------------------

    fn validate_indices(&self, indices: &[usize]) -> Result<()> {
        let n = self.len();
        for &i in indices {
            if i >= n {
                return Err(DataError::Index(format!(
                    "row index {} out of bounds for {} rows",
                    i, n
                )));
            }
        }
        Ok(())
    }

    /// Gather rows by index (out-of-bounds indices are an error).
    pub fn take(&self, indices: &[usize]) -> Result<Column> {
        self.validate_indices(indices)?;
        let cap = indices.len();
        match self {
            Column::Int { values, valid } => {
                if all_valid_flags(valid) {
                    Ok(Column::Int {
                        values: indices.iter().map(|&i| values[i]).collect(),
                        valid: vec![true; cap],
                    })
                } else {
                    Ok(Column::Int {
                        values: indices.iter().map(|&i| values[i]).collect(),
                        valid: indices.iter().map(|&i| valid[i]).collect(),
                    })
                }
            }
            Column::Float { values, valid } => {
                if all_valid_flags(valid) {
                    Ok(Column::Float {
                        values: indices.iter().map(|&i| values[i]).collect(),
                        valid: vec![true; cap],
                    })
                } else {
                    Ok(Column::Float {
                        values: indices.iter().map(|&i| values[i]).collect(),
                        valid: indices.iter().map(|&i| valid[i]).collect(),
                    })
                }
            }
            Column::Bool { values, valid } => {
                if all_valid_flags(valid) {
                    Ok(Column::Bool {
                        values: indices.iter().map(|&i| values[i]).collect(),
                        valid: vec![true; cap],
                    })
                } else {
                    Ok(Column::Bool {
                        values: indices.iter().map(|&i| values[i]).collect(),
                        valid: indices.iter().map(|&i| valid[i]).collect(),
                    })
                }
            }
            Column::Str {
                data,
                offsets,
                valid,
            } => {
                let allv = all_valid_flags(valid);
                let mut total = 0usize;
                for &i in indices {
                    if allv || valid[i] {
                        total += (offsets[i + 1] - offsets[i]) as usize;
                    }
                }
                if total > u32::MAX as usize {
                    return Err(DataError::Schema("string arena exceeds 4 GiB".into()));
                }
                let mut out = String::with_capacity(total);
                let mut oout = Vec::with_capacity(cap + 1);
                oout.push(0u32);
                if allv {
                    for &i in indices {
                        let s = offsets[i] as usize;
                        let e = offsets[i + 1] as usize;
                        out.push_str(&data[s..e]);
                        oout.push(out.len() as u32);
                    }
                    Ok(Column::Str {
                        data: out,
                        offsets: oout,
                        valid: vec![true; cap],
                    })
                } else {
                    let mut vout = Vec::with_capacity(cap);
                    for &i in indices {
                        let s = offsets[i] as usize;
                        let e = offsets[i + 1] as usize;
                        let ok = valid[i];
                        if ok {
                            out.push_str(&data[s..e]);
                        }
                        vout.push(ok);
                        oout.push(out.len() as u32);
                    }
                    Ok(Column::Str {
                        data: out,
                        offsets: oout,
                        valid: vout,
                    })
                }
            }
        }
    }

    /// Gather rows by trusted `u32` indices; `u32::MAX` produces a null.
    /// Indices are produced by join/filter planning and are not re-validated.
    /// Validity is probed only at selected rows instead of scanning the whole
    /// source column, and an all-valid selection skips validity bookkeeping.
    pub(crate) fn take_u32(&self, indices: &[u32]) -> Column {
        let cap = indices.len();
        let has_null = indices.iter().any(|&i| i == u32::MAX);
        const NULL: u32 = u32::MAX;
        match self {
            Column::Int { values, valid } => {
                if !has_null && indices.iter().all(|&i| valid[i as usize]) {
                    let out: Vec<i64> = indices.iter().map(|&i| values[i as usize]).collect();
                    Column::Int {
                        values: out,
                        valid: vec![true; cap],
                    }
                } else {
                    let mut out = Vec::with_capacity(cap);
                    let mut vout = Vec::with_capacity(cap);
                    for &i in indices {
                        if i == NULL {
                            out.push(0);
                            vout.push(false);
                        } else {
                            let idx = i as usize;
                            out.push(values[idx]);
                            vout.push(valid[idx]);
                        }
                    }
                    Column::Int {
                        values: out,
                        valid: vout,
                    }
                }
            }
            Column::Float { values, valid } => {
                if !has_null && indices.iter().all(|&i| valid[i as usize]) {
                    let out: Vec<f64> = indices.iter().map(|&i| values[i as usize]).collect();
                    Column::Float {
                        values: out,
                        valid: vec![true; cap],
                    }
                } else {
                    let mut out = Vec::with_capacity(cap);
                    let mut vout = Vec::with_capacity(cap);
                    for &i in indices {
                        if i == NULL {
                            out.push(0.0);
                            vout.push(false);
                        } else {
                            let idx = i as usize;
                            out.push(values[idx]);
                            vout.push(valid[idx]);
                        }
                    }
                    Column::Float {
                        values: out,
                        valid: vout,
                    }
                }
            }
            Column::Bool { values, valid } => {
                if !has_null && indices.iter().all(|&i| valid[i as usize]) {
                    let out: Vec<bool> = indices.iter().map(|&i| values[i as usize]).collect();
                    Column::Bool {
                        values: out,
                        valid: vec![true; cap],
                    }
                } else {
                    let mut out = Vec::with_capacity(cap);
                    let mut vout = Vec::with_capacity(cap);
                    for &i in indices {
                        if i == NULL {
                            out.push(false);
                            vout.push(false);
                        } else {
                            let idx = i as usize;
                            out.push(values[idx]);
                            vout.push(valid[idx]);
                        }
                    }
                    Column::Bool {
                        values: out,
                        valid: vout,
                    }
                }
            }
            Column::Str {
                data,
                offsets,
                valid,
            } => {
                let all_sel_valid = !has_null && indices.iter().all(|&i| valid[i as usize]);
                let mut total = 0usize;
                if all_sel_valid {
                    for &i in indices {
                        let idx = i as usize;
                        total += (offsets[idx + 1] - offsets[idx]) as usize;
                    }
                    let mut out = String::with_capacity(total);
                    let mut oout = Vec::with_capacity(cap + 1);
                    oout.push(0u32);
                    for &i in indices {
                        let idx = i as usize;
                        let s = offsets[idx] as usize;
                        let e = offsets[idx + 1] as usize;
                        out.push_str(&data[s..e]);
                        oout.push(out.len() as u32);
                    }
                    Column::Str {
                        data: out,
                        offsets: oout,
                        valid: vec![true; cap],
                    }
                } else {
                    for &i in indices {
                        if i != NULL {
                            let idx = i as usize;
                            if valid[idx] {
                                total += (offsets[idx + 1] - offsets[idx]) as usize;
                            }
                        }
                    }
                    let mut out = String::with_capacity(total);
                    let mut oout = Vec::with_capacity(cap + 1);
                    let mut vout = Vec::with_capacity(cap);
                    oout.push(0u32);
                    for &i in indices {
                        if i == NULL {
                            vout.push(false);
                        } else {
                            let idx = i as usize;
                            let ok = valid[idx];
                            if ok {
                                let s = offsets[idx] as usize;
                                let e = offsets[idx + 1] as usize;
                                out.push_str(&data[s..e]);
                            }
                            vout.push(ok);
                        }
                        oout.push(out.len() as u32);
                    }
                    Column::Str {
                        data: out,
                        offsets: oout,
                        valid: vout,
                    }
                }
            }
        }
    }

    /// Gather rows where `None` produces a null (used by outer joins).
    pub fn take_nullable(&self, indices: &[Option<usize>]) -> Result<Column> {
        let n = self.len();
        for idx in indices.iter().flatten() {
            if *idx >= n {
                return Err(DataError::Index(format!(
                    "row index {} out of bounds for {} rows",
                    *idx, n
                )));
            }
        }
        let cap = indices.len();
        match self {
            Column::Int { values, valid } => {
                let mut out = Vec::with_capacity(cap);
                let mut vout = Vec::with_capacity(cap);
                for idx in indices {
                    match idx {
                        Some(i) => {
                            out.push(values[*i]);
                            vout.push(valid[*i]);
                        }
                        None => {
                            out.push(0);
                            vout.push(false);
                        }
                    }
                }
                Ok(Column::Int {
                    values: out,
                    valid: vout,
                })
            }
            Column::Float { values, valid } => {
                let mut out = Vec::with_capacity(cap);
                let mut vout = Vec::with_capacity(cap);
                for idx in indices {
                    match idx {
                        Some(i) => {
                            out.push(values[*i]);
                            vout.push(valid[*i]);
                        }
                        None => {
                            out.push(0.0);
                            vout.push(false);
                        }
                    }
                }
                Ok(Column::Float {
                    values: out,
                    valid: vout,
                })
            }
            Column::Bool { values, valid } => {
                let mut out = Vec::with_capacity(cap);
                let mut vout = Vec::with_capacity(cap);
                for idx in indices {
                    match idx {
                        Some(i) => {
                            out.push(values[*i]);
                            vout.push(valid[*i]);
                        }
                        None => {
                            out.push(false);
                            vout.push(false);
                        }
                    }
                }
                Ok(Column::Bool {
                    values: out,
                    valid: vout,
                })
            }
            Column::Str {
                data,
                offsets,
                valid,
            } => {
                let mut out = String::new();
                let mut oout = Vec::with_capacity(cap + 1);
                let mut vout = Vec::with_capacity(cap);
                oout.push(0);
                for idx in indices {
                    match idx {
                        Some(i) if valid[*i] => {
                            let s = &data[offsets[*i] as usize..offsets[*i + 1] as usize];
                            out.push_str(s);
                            vout.push(true);
                        }
                        _ => vout.push(false),
                    }
                    oout.push(
                        u32::try_from(out.len())
                            .map_err(|_| DataError::Schema("string arena exceeds 4 GiB".into()))?,
                    );
                }
                Ok(Column::Str {
                    data: out,
                    offsets: oout,
                    valid: vout,
                })
            }
        }
    }

    /// Keep rows where `mask[row]` is true (`mask.len()` must equal `len()`).
    pub fn filter_mask(&self, mask: &[bool]) -> Result<Column> {
        if mask.len() != self.len() {
            return Err(DataError::Index(format!(
                "mask length {} does not match column length {}",
                mask.len(),
                self.len()
            )));
        }
        let kept = mask.iter().filter(|m| **m).count();
        match self {
            Column::Int { values, valid } => {
                let mut out = Vec::with_capacity(kept);
                if all_valid_flags(valid) {
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            out.push(values[i]);
                        }
                    }
                    Ok(Column::Int {
                        values: out,
                        valid: vec![true; kept],
                    })
                } else {
                    let mut vout = Vec::with_capacity(kept);
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            out.push(values[i]);
                            vout.push(valid[i]);
                        }
                    }
                    Ok(Column::Int {
                        values: out,
                        valid: vout,
                    })
                }
            }
            Column::Float { values, valid } => {
                let mut out = Vec::with_capacity(kept);
                if all_valid_flags(valid) {
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            out.push(values[i]);
                        }
                    }
                    Ok(Column::Float {
                        values: out,
                        valid: vec![true; kept],
                    })
                } else {
                    let mut vout = Vec::with_capacity(kept);
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            out.push(values[i]);
                            vout.push(valid[i]);
                        }
                    }
                    Ok(Column::Float {
                        values: out,
                        valid: vout,
                    })
                }
            }
            Column::Bool { values, valid } => {
                let mut out = Vec::with_capacity(kept);
                if all_valid_flags(valid) {
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            out.push(values[i]);
                        }
                    }
                    Ok(Column::Bool {
                        values: out,
                        valid: vec![true; kept],
                    })
                } else {
                    let mut vout = Vec::with_capacity(kept);
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            out.push(values[i]);
                            vout.push(valid[i]);
                        }
                    }
                    Ok(Column::Bool {
                        values: out,
                        valid: vout,
                    })
                }
            }
            Column::Str {
                data,
                offsets,
                valid,
            } => {
                let allv = all_valid_flags(valid);
                let mut total = 0usize;
                if allv {
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            total += (offsets[i + 1] - offsets[i]) as usize;
                        }
                    }
                } else {
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep && valid[i] {
                            total += (offsets[i + 1] - offsets[i]) as usize;
                        }
                    }
                }
                if total > u32::MAX as usize {
                    return Err(DataError::Schema("string arena exceeds 4 GiB".into()));
                }
                let mut out = String::with_capacity(total);
                let mut oout = Vec::with_capacity(kept + 1);
                oout.push(0u32);
                if allv {
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            let s = offsets[i] as usize;
                            let e = offsets[i + 1] as usize;
                            out.push_str(&data[s..e]);
                            oout.push(out.len() as u32);
                        }
                    }
                    Ok(Column::Str {
                        data: out,
                        offsets: oout,
                        valid: vec![true; kept],
                    })
                } else {
                    let mut vout = Vec::with_capacity(kept);
                    for (i, &keep) in mask.iter().enumerate() {
                        if keep {
                            let ok = valid[i];
                            if ok {
                                let s = offsets[i] as usize;
                                let e = offsets[i + 1] as usize;
                                out.push_str(&data[s..e]);
                            }
                            vout.push(ok);
                            oout.push(out.len() as u32);
                        }
                    }
                    Ok(Column::Str {
                        data: out,
                        offsets: oout,
                        valid: vout,
                    })
                }
            }
        }
    }

    /// Append another column of the same type in place (vertical stacking).
    pub fn append(&mut self, other: &Column) -> Result<()> {
        if self.data_type() != other.data_type() {
            return Err(DataError::Type(format!(
                "cannot append {} column to {} column",
                other.data_type(),
                self.data_type()
            )));
        }
        match (self, other) {
            (
                Column::Int { values, valid },
                Column::Int {
                    values: ov,
                    valid: ovl,
                },
            ) => {
                values.extend_from_slice(ov);
                valid.extend_from_slice(ovl);
                Ok(())
            }
            (
                Column::Float { values, valid },
                Column::Float {
                    values: ov,
                    valid: ovl,
                },
            ) => {
                values.extend_from_slice(ov);
                valid.extend_from_slice(ovl);
                Ok(())
            }
            (
                Column::Bool { values, valid },
                Column::Bool {
                    values: ov,
                    valid: ovl,
                },
            ) => {
                values.extend_from_slice(ov);
                valid.extend_from_slice(ovl);
                Ok(())
            }
            (
                Column::Str {
                    data,
                    offsets,
                    valid,
                },
                Column::Str {
                    data: odata,
                    offsets: ooffsets,
                    valid: ovalid,
                },
            ) => {
                let base = data.len();
                let total = base
                    .checked_add(odata.len())
                    .filter(|n| *n <= MAX_ARENA)
                    .ok_or_else(|| {
                        DataError::Schema("string column arena exceeds 4 GiB".to_string())
                    })?;
                let base32 = base as u32;
                data.push_str(odata);
                offsets.extend(ooffsets.iter().skip(1).map(|o| *o + base32));
                valid.extend_from_slice(ovalid);
                debug_assert_eq!(data.len(), total);
                Ok(())
            }
            _ => unreachable!("data types checked above"),
        }
    }

    /// Cast a column to another type.  Only `Int -> Float` and identity
    /// casts are supported; anything lossy or ambiguous is a type error.
    pub fn cast(&self, to: DataType) -> Result<Column> {
        if self.data_type() == to {
            return Ok(self.clone());
        }
        match (self, to) {
            (Column::Int { values, valid }, DataType::Float) => {
                let out: Vec<f64> = values
                    .iter()
                    .zip(valid.iter())
                    .map(|(v, ok)| if *ok { *v as f64 } else { 0.0 })
                    .collect();
                Ok(Column::Float {
                    values: out,
                    valid: valid.clone(),
                })
            }
            _ => Err(DataError::Type(format!(
                "unsupported cast {} -> {}",
                self.data_type(),
                to
            ))),
        }
    }

    /// Fill null slots of a column with `value` (which must be assignable to
    /// this column's type: same type, or `Int` into a `Float` column).
    /// Returns a new column.
    pub fn fill_null(&self, value: &Value) -> Result<Column> {
        if value.is_null() {
            return Err(DataError::Type(
                "fill_null requires a non-null replacement value".to_string(),
            ));
        }
        let ok = match (self.data_type(), value) {
            (DataType::Float, Value::Int(_)) => true,
            (t, v) => v.data_type() == Some(t),
        };
        if !ok {
            return Err(DataError::Type(format!(
                "cannot fill {} column with {} value",
                self.data_type(),
                value.type_name()
            )));
        }
        let mut out = Column::with_capacity(self.data_type(), self.len());
        for row in 0..self.len() {
            if self.is_valid(row) {
                match self {
                    Column::Int { values, .. } => out.push_int(values[row])?,
                    Column::Float { values, .. } => out.push_float(values[row])?,
                    Column::Bool { values, .. } => out.push_bool(values[row])?,
                    Column::Str { .. } => out.push_str(self.str_at(row))?,
                }
            } else {
                out.push_value(value.clone())?;
            }
        }
        Ok(out)
    }

    // -----------------------------------------------------------------
    // Comparison, predicate matching, hashing
    // -----------------------------------------------------------------

    /// Validate that `literal` can be compared against this column type
    /// under `op`.
    pub(crate) fn validate_predicate(&self, op: CmpOp, literal: &Value) -> Result<()> {
        if matches!(op, CmpOp::IsNull | CmpOp::IsNotNull) || literal.is_null() {
            return Ok(());
        }
        let ok = match (self.data_type(), literal) {
            (DataType::Int, Value::Int(_) | Value::Float(_)) => true,
            (DataType::Float, Value::Int(_) | Value::Float(_)) => true,
            (DataType::Bool, Value::Bool(_)) => true,
            (DataType::Str, Value::Str(_)) => true,
            _ => false,
        };
        if ok {
            Ok(())
        } else {
            Err(DataError::Type(format!(
                "cannot compare {} column with {} literal",
                self.data_type(),
                literal.type_name()
            )))
        }
    }

    /// Build a fresh selection mask for one predicate with type/operator
    /// dispatch hoisted out of the row loop and validity checks elided when
    /// the column has no nulls.
    pub(crate) fn predicate_mask(&self, op: CmpOp, literal: &Value) -> Vec<bool> {
        let len = self.len();
        if matches!(op, CmpOp::IsNull | CmpOp::IsNotNull) {
            let want_null = op == CmpOp::IsNull;
            return self.validity().iter().map(|&v| v != want_null).collect();
        }
        if literal.is_null() {
            return vec![false; len];
        }
        match self {
            Column::Int { values, valid } => match literal {
                Value::Int(l) => predicate_cmp_mask!(values, valid, *l, op),
                Value::Float(l) => {
                    let l = *l;
                    let allv = all_valid_flags(valid);
                    let cmp = |v: i64| {
                        let x = v as f64;
                        match op {
                            CmpOp::Eq => x == l,
                            CmpOp::Ne => x != l,
                            CmpOp::Lt => x < l,
                            CmpOp::Le => x <= l,
                            CmpOp::Gt => x > l,
                            CmpOp::Ge => x >= l,
                            _ => unreachable!(),
                        }
                    };
                    if allv {
                        values.iter().map(|&v| cmp(v)).collect()
                    } else {
                        values
                            .iter()
                            .zip(valid.iter())
                            .map(|(&v, &ok)| ok && cmp(v))
                            .collect()
                    }
                }
                _ => vec![false; len],
            },
            Column::Float { values, valid } => {
                let l = match literal {
                    Value::Float(l) => Some(*l),
                    Value::Int(l) => Some(*l as f64),
                    _ => None,
                };
                match l {
                    Some(l) => predicate_cmp_mask!(values, valid, l, op),
                    None => vec![false; len],
                }
            }
            Column::Bool { values, valid } => match literal {
                Value::Bool(l) => predicate_cmp_mask!(values, valid, *l, op),
                _ => vec![false; len],
            },
            Column::Str {
                data,
                offsets,
                valid,
            } => match literal {
                Value::Str(l) => {
                    let lb = l.as_bytes();
                    let mut mask = Vec::with_capacity(len);
                    for r in 0..len {
                        if !valid[r] {
                            mask.push(false);
                        } else {
                            let cell =
                                &data.as_bytes()[offsets[r] as usize..offsets[r + 1] as usize];
                            let ord = cell.cmp(lb);
                            mask.push(match op {
                                CmpOp::Eq => ord.is_eq(),
                                CmpOp::Ne => ord.is_ne(),
                                CmpOp::Lt => ord.is_lt(),
                                CmpOp::Le => ord.is_le(),
                                CmpOp::Gt => ord.is_gt(),
                                CmpOp::Ge => ord.is_ge(),
                                _ => unreachable!(),
                            });
                        }
                    }
                    mask
                }
                _ => vec![false; len],
            },
        }
    }

    /// Update a selection mask in place for one predicate, hoisting the
    /// column-type, operator and literal dispatch out of the row loop.
    /// Only rows whose mask entry is still true are examined (conjunction).
    pub(crate) fn mask_matches(&self, op: CmpOp, literal: &Value, mask: &mut [bool]) {
        let len = self.len();
        debug_assert_eq!(mask.len(), len);
        if matches!(op, CmpOp::IsNull | CmpOp::IsNotNull) {
            let want_null = op == CmpOp::IsNull;
            let valid = self.validity();
            for r in 0..len {
                if mask[r] && valid[r] != want_null {
                    mask[r] = false;
                }
            }
            return;
        }
        if literal.is_null() {
            for m in mask.iter_mut() {
                *m = false;
            }
            return;
        }
        match self {
            Column::Int { values, valid } => match literal {
                Value::Int(l) => predicate_cmp_mask_inplace!(values, valid, *l, op, mask),
                Value::Float(l) => {
                    let l = *l;
                    let allv = all_valid_flags(valid);
                    mask_and_by(mask, |r| {
                        (allv || valid[r]) && {
                            let x = values[r] as f64;
                            match op {
                                CmpOp::Eq => x == l,
                                CmpOp::Ne => x != l,
                                CmpOp::Lt => x < l,
                                CmpOp::Le => x <= l,
                                CmpOp::Gt => x > l,
                                CmpOp::Ge => x >= l,
                                _ => unreachable!(),
                            }
                        }
                    });
                }
                _ => {
                    for m in mask.iter_mut() {
                        *m = false;
                    }
                }
            },
            Column::Float { values, valid } => {
                let l = match literal {
                    Value::Float(l) => Some(*l),
                    Value::Int(l) => Some(*l as f64),
                    _ => None,
                };
                match l {
                    Some(l) => predicate_cmp_mask_inplace!(values, valid, l, op, mask),
                    None => {
                        for m in mask.iter_mut() {
                            *m = false;
                        }
                    }
                }
            }
            Column::Bool { values, valid } => match literal {
                Value::Bool(l) => predicate_cmp_mask_inplace!(values, valid, *l, op, mask),
                _ => {
                    for m in mask.iter_mut() {
                        *m = false;
                    }
                }
            },
            Column::Str {
                data,
                offsets,
                valid,
            } => match literal {
                Value::Str(l) => {
                    let lb = l.as_bytes();
                    let allv = all_valid_flags(valid);
                    for r in 0..len {
                        if mask[r] {
                            if !(allv || valid[r]) {
                                mask[r] = false;
                                continue;
                            }
                            let s = offsets[r] as usize;
                            let e = offsets[r + 1] as usize;
                            let ord = data.as_bytes()[s..e].cmp(lb);
                            mask[r] = match op {
                                CmpOp::Eq => ord.is_eq(),
                                CmpOp::Ne => ord.is_ne(),
                                CmpOp::Lt => ord.is_lt(),
                                CmpOp::Le => ord.is_le(),
                                CmpOp::Gt => ord.is_gt(),
                                CmpOp::Ge => ord.is_ge(),
                                _ => unreachable!(),
                            };
                        }
                    }
                }
                _ => {
                    for m in mask.iter_mut() {
                        *m = false;
                    }
                }
            },
        }
    }

    /// Evaluate `row <op> literal` without materializing cells.
    pub fn matches(&self, row: usize, op: CmpOp, literal: &Value) -> bool {
        let valid = self.is_valid(row);
        match op {
            CmpOp::IsNull => return !valid,
            CmpOp::IsNotNull => return valid,
            _ => {}
        }
        if !valid || literal.is_null() {
            return false;
        }
        match self {
            Column::Int { values, .. } => match literal {
                Value::Int(l) => ord_matches(values[row].cmp(l), op),
                Value::Float(l) => float_op_matches(values[row] as f64, *l, op),
                _ => false,
            },
            Column::Float { values, .. } => match literal {
                Value::Float(l) => float_op_matches(values[row], *l, op),
                Value::Int(l) => float_op_matches(values[row], *l as f64, op),
                _ => false,
            },
            Column::Bool { values, .. } => match literal {
                Value::Bool(l) => ord_matches(values[row].cmp(l), op),
                _ => false,
            },
            Column::Str { .. } => match literal {
                Value::Str(l) => {
                    let cell = self.opt_str_at(row).unwrap_or("");
                    ord_matches(cell.as_bytes().cmp(l.as_bytes()), op)
                }
                _ => false,
            },
        }
    }

    /// Compare two non-null cells of the same column (`NaN` orders last).
    pub(crate) fn cmp_non_null(&self, a: usize, b: usize) -> Ordering {
        match self {
            Column::Int { values, .. } => values[a].cmp(&values[b]),
            Column::Float { values, .. } => {
                float_order(values[a], values[b]).unwrap_or(Ordering::Equal)
            }
            Column::Bool { values, .. } => values[a].cmp(&values[b]),
            Column::Str { .. } => {
                let sa = self.opt_str_at(a).unwrap_or("");
                let sb = self.opt_str_at(b).unwrap_or("");
                sa.as_bytes().cmp(sb.as_bytes())
            }
        }
    }

    /// Grouping key equality within this column: null equals null; floats
    /// compare by canonical key bits (`-0.0 == 0.0`, all NaNs equal).
    pub(crate) fn key_eq_at(&self, a: usize, b: usize) -> bool {
        let va = self.is_valid(a);
        let vb = self.is_valid(b);
        if !va || !vb {
            return va == vb;
        }
        match self {
            Column::Int { values, .. } => values[a] == values[b],
            Column::Float { values, .. } => float_key_bits(values[a]) == float_key_bits(values[b]),
            Column::Bool { values, .. } => values[a] == values[b],
            Column::Str { .. } => {
                self.opt_str_at(a).unwrap_or("") == self.opt_str_at(b).unwrap_or("")
            }
        }
    }

    /// Cross-column key equality for joins (both columns must have the same
    /// [`DataType`]; null equals null).
    pub(crate) fn cross_eq_at(&self, row: usize, other: &Column, other_row: usize) -> bool {
        let va = self.is_valid(row);
        let vb = other.is_valid(other_row);
        if !va || !vb {
            return va == vb;
        }
        match (self, other) {
            (Column::Int { values: a, .. }, Column::Int { values: b, .. }) => {
                a[row] == b[other_row]
            }
            (Column::Float { values: a, .. }, Column::Float { values: b, .. }) => {
                float_key_bits(a[row]) == float_key_bits(b[other_row])
            }
            (Column::Bool { values: a, .. }, Column::Bool { values: b, .. }) => {
                a[row] == b[other_row]
            }
            (Column::Str { .. }, Column::Str { .. }) => {
                self.opt_str_at(row).unwrap_or("") == other.opt_str_at(other_row).unwrap_or("")
            }
            _ => false,
        }
    }

    /// Mix row `row`'s key value into the running hash `h`.
    pub(crate) fn hash_at(&self, row: usize, h: &mut u64) {
        if !self.is_valid(row) {
            hash_mix(h, 0);
            return;
        }
        match self {
            Column::Int { values, .. } => {
                hash_mix(h, 1);
                hash_mix(h, values[row] as u64);
            }
            Column::Float { values, .. } => {
                hash_mix(h, 2);
                hash_mix(h, float_key_bits(values[row]));
            }
            Column::Bool { values, .. } => {
                hash_mix(h, 3);
                hash_mix(h, values[row] as u64);
            }
            Column::Str { .. } => {
                hash_mix(h, 4);
                hash_bytes(h, self.opt_str_at(row).unwrap_or("").as_bytes());
            }
        }
    }
}

fn ord_matches(ord: Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => ord == Ordering::Equal,
        CmpOp::Ne => ord != Ordering::Equal,
        CmpOp::Lt => ord == Ordering::Less,
        CmpOp::Le => ord != Ordering::Greater,
        CmpOp::Gt => ord == Ordering::Greater,
        CmpOp::Ge => ord != Ordering::Less,
        CmpOp::IsNull | CmpOp::IsNotNull => unreachable!(),
    }
}

fn float_op_matches(a: f64, b: f64, op: CmpOp) -> bool {
    match a.partial_cmp(&b) {
        Some(ord) => ord_matches(ord, op),
        None => matches!(op, CmpOp::Ne),
    }
}
