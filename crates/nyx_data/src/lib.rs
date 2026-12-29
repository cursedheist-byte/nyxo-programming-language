//! `nyx_data`: a dependency-light columnar data engine for NYXO.
//!
//! The crate provides a typed, null-aware columnar [`Table`] and a focused
//! set of relational/data-preparation operations without any external
//! dependencies beyond the workspace's own `nyx_json`:
//!
//! * [`read_csv`] / [`Table::to_csv`] - RFC 4180 CSV with quoted fields,
//!   embedded commas/newlines/escaped quotes, CRLF/LF/CR record separators,
//!   UTF-8 BOM stripping and per-column type inference (`Int`, `Float`,
//!   `Bool`, `Str`, unquoted empty fields are null);
//! * [`read_jsonl`] / [`Table::to_jsonl`] - newline-delimited JSON objects
//!   with flat scalar values (missing keys become null);
//! * selection/filtering ([`Table::select`], [`Table::filter`]),
//!   sorting ([`Table::sort_by`], nulls last, stable), slicing/taking,
//!   vertical stacking, null handling and distinct rows;
//! * hash group-by aggregation ([`Table::group_by`] with [`AggOp`] sum, mean,
//!   min, max, count, count-all; groups sorted ascending by key, nulls last);
//! * hash join ([`Table::join`], inner and left; null keys match null keys);
//! * deterministic seeded train/test split ([`Table::split`]).
//!
//! Strings are stored in a single contiguous arena per column (offsets +
//! validity bitmap), so parsing, filtering and taking rows copy bytes rather
//! than allocating a `String` per cell.  Results are deterministic; large
//! filter/join column gathers use a bounded persistent worker pool (honouring
//! `NYXO_NUM_THREADS`, defaulting to the logical CPU count).
//!
//! ```
//! use nyx_data::{read_csv, Agg, AggOp, CmpOp, Table, Value};
//!
//! let csv = "region,amount,qty\nnorth,10.5,2\nsouth,4.0,5\nnorth,1.5,3\n";
//! let table = read_csv(csv).unwrap();
//! let filtered = table.filter("amount", CmpOp::Gt, &Value::Float(2.0)).unwrap();
//! assert_eq!(filtered.num_rows(), 2);
//! let grouped = table
//!     .group_by(&["region"], &[Agg::new("amount", AggOp::Sum)])
//!     .unwrap();
//! assert_eq!(grouped.num_rows(), 2);
//! assert_eq!(grouped.get(0, "sum_amount").unwrap(), Value::Float(12.0));
//! ```

pub mod column;
pub mod csv;
pub mod jsonl;
mod pool;
pub mod table;
pub mod value;

pub use column::Column;
pub use csv::{read_csv, read_csv_file};
pub use jsonl::{read_jsonl, read_jsonl_file};
pub use table::{Agg, AggOp, JoinType, SortOrder, Table};
pub use value::{CmpOp, DataType, Value};

use std::fmt;

/// Errors returned by `nyx_data` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataError {
    /// Filesystem error with path context.
    Io(String),
    /// CSV syntax or schema error with 1-based line number.
    Csv { line: usize, message: String },
    /// JSON/JSONL parsing or shape error.
    Json(String),
    /// Missing/duplicate/mismatched column or schema error.
    Schema(String),
    /// Out-of-bounds row index or invalid fraction/argument.
    Index(String),
    /// Type mismatch (for example summing a string column).
    Type(String),
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataError::Io(m) => write!(f, "I/O error: {}", m),
            DataError::Csv { line, message } => {
                write!(f, "CSV error at line {}: {}", line, message)
            }
            DataError::Json(m) => write!(f, "JSON error: {}", m),
            DataError::Schema(m) => write!(f, "schema error: {}", m),
            DataError::Index(m) => write!(f, "index error: {}", m),
            DataError::Type(m) => write!(f, "type error: {}", m),
        }
    }
}

impl std::error::Error for DataError {}

impl From<nyx_json::JsonError> for DataError {
    fn from(e: nyx_json::JsonError) -> DataError {
        DataError::Json(e.to_string())
    }
}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, DataError>;
