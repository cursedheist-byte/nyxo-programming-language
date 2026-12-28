//! Scalar values, column types and comparison predicates.

use std::cmp::Ordering;

/// A single scalar cell value.  `Null` represents a missing value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}

/// Logical column type (columns are never all-null; an all-null CSV column
/// is inferred as `Str`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    Int,
    Float,
    Bool,
    Str,
}

impl DataType {
    /// Lower-case type name used in diagnostics and fingerprints.
    pub fn name(self) -> &'static str {
        match self {
            DataType::Int => "int",
            DataType::Float => "float",
            DataType::Bool => "bool",
            DataType::Str => "str",
        }
    }
}

impl std::fmt::Display for DataType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Value {
    /// True for [`Value::Null`].
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// Column type of a non-null value.
    pub fn data_type(&self) -> Option<DataType> {
        match self {
            Value::Null => None,
            Value::Int(_) => Some(DataType::Int),
            Value::Float(_) => Some(DataType::Float),
            Value::Bool(_) => Some(DataType::Bool),
            Value::Str(_) => Some(DataType::Str),
        }
    }

    /// Type name (`"null"` for null).
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Bool(_) => "bool",
            Value::Str(_) => "str",
        }
    }

    /// Numeric view (`Int` widens to `f64`; other types return `None`).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(x) => Some(*x),
            _ => None,
        }
    }

    /// Integer view (only `Value::Int`).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// String view (only `Value::Str`).
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Comparison operators accepted by [`crate::Table::filter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    IsNull,
    IsNotNull,
}

impl CmpOp {
    /// Evaluate `cell <op> literal`.  Null cells compare false for every
    /// operator except `IsNull`/`IsNotNull`; comparisons with a `Null`
    /// literal are false as well (use `IsNull`/`IsNotNull`).
    pub fn matches(&self, cell: &Value, literal: &Value) -> bool {
        match self {
            CmpOp::IsNull => cell.is_null(),
            CmpOp::IsNotNull => !cell.is_null(),
            _ => {
                if cell.is_null() || literal.is_null() {
                    return false;
                }
                match self {
                    CmpOp::Eq => value_eq(cell, literal),
                    CmpOp::Ne => !value_eq(cell, literal),
                    CmpOp::Lt => value_cmp(cell, literal) == Some(Ordering::Less),
                    CmpOp::Le => matches!(
                        value_cmp(cell, literal),
                        Some(Ordering::Less) | Some(Ordering::Equal)
                    ),
                    CmpOp::Gt => value_cmp(cell, literal) == Some(Ordering::Greater),
                    CmpOp::Ge => matches!(
                        value_cmp(cell, literal),
                        Some(Ordering::Greater) | Some(Ordering::Equal)
                    ),
                    CmpOp::IsNull | CmpOp::IsNotNull => unreachable!(),
                }
            }
        }
    }
}

/// Numeric-aware equality for non-null values.  `Int` and `Float` compare
/// numerically; `NaN` is not equal to anything (including itself).
pub fn value_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Int(x), Value::Float(y)) => (*x as f64) == *y,
        (Value::Float(x), Value::Int(y)) => *x == (*y as f64),
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        _ => false,
    }
}

/// Ordering for non-null, comparable values (`Int`/`Float` numerically,
/// `Str` lexicographically by bytes, `Bool` false < true).  Incomparable
/// pairs and nulls return `None`.  `NaN` orders after all finite values.
pub fn value_cmp(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some(x.cmp(y)),
        (Value::Float(x), Value::Float(y)) => float_order(*x, *y),
        (Value::Int(x), Value::Float(y)) => float_order(*x as f64, *y),
        (Value::Float(x), Value::Int(y)) => float_order(*x, *y as f64),
        (Value::Bool(x), Value::Bool(y)) => Some(x.cmp(y)),
        (Value::Str(x), Value::Str(y)) => Some(x.as_bytes().cmp(y.as_bytes())),
        _ => None,
    }
}

/// Total-ish float ordering: finite values naturally, NaN after everything
/// (and NaNs equal to each other for sorting stability).
pub fn float_order(a: f64, b: f64) -> Option<Ordering> {
    match a.partial_cmp(&b) {
        Some(o) => Some(o),
        None => match (a.is_nan(), b.is_nan()) {
            (true, true) => Some(Ordering::Equal),
            (true, false) => Some(Ordering::Greater),
            (false, true) => Some(Ordering::Less),
            (false, false) => Some(a.total_cmp(&b)),
        },
    }
}

/// Canonical bit pattern used for hashing/equality of float group/join keys:
/// `-0.0` is normalized to `0.0` and every NaN is normalized to a single
/// quiet NaN so null-like/NaN keys group together deterministically.
#[inline]
pub fn float_key_bits(x: f64) -> u64 {
    if x == 0.0 {
        0
    } else if x.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        x.to_bits()
    }
}

// ---------------------------------------------------------------------------
// Fast non-cryptographic hashing (FxHash-style) for group-by/join keys
// ---------------------------------------------------------------------------

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
pub(crate) fn hash_mix(h: &mut u64, v: u64) {
    *h = (h.rotate_left(5) ^ v).wrapping_mul(FX_K);
}

#[inline]
pub(crate) fn hash_bytes(h: &mut u64, bytes: &[u8]) {
    hash_mix(h, bytes.len() as u64);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(c);
        hash_mix(h, u64::from_le_bytes(buf));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        hash_mix(h, u64::from_le_bytes(buf));
    }
}

#[inline]
pub(crate) fn hash_finish(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

/// Deterministic 64-bit SplitMix64 step (used for seeded splits).
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
