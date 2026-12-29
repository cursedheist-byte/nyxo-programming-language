//! The typed columnar [`Table`] and its relational operations.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

use crate::pool;

use crate::column::Column;
use crate::value::{float_order, hash_finish, splitmix64, value_cmp, CmpOp, DataType, Value};
use crate::{DataError, Result};

/// A set of equal-length named columns.  Column names are unique and
/// non-empty; all columns have the same number of rows.
#[derive(Clone, Debug)]
pub struct Table {
    names: Vec<String>,
    columns: Vec<Column>,
}

/// Sort direction for one key column.  Nulls are always placed last
/// regardless of direction (matching `pandas`' default `na_position="last"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortOrder {
    Ascending,
    Descending,
}

/// Pass-through hasher for keys that are already splitmix64-mixed by
/// `hash_keys`; avoids a second SipHash round over the 64-bit digest.
#[derive(Default)]
struct IdentityHasher(u64);
impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.rotate_left(8) ^ b as u64;
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}
type FastMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityHasher>>;

/// Typed, pre-resolved view of one sort key.  Hoists column dispatch and
/// validity lookup out of the comparator for the O(n log n) sort loop.
enum SortView<'a> {
    Int {
        values: &'a [i64],
        valid: &'a [bool],
        desc: bool,
    },
    Float {
        values: &'a [f64],
        valid: &'a [bool],
        desc: bool,
    },
    Bool {
        values: &'a [bool],
        valid: &'a [bool],
        desc: bool,
    },
    Str {
        data: &'a [u8],
        offsets: &'a [u32],
        valid: &'a [bool],
        desc: bool,
    },
}

impl<'a> SortView<'a> {
    fn from_column(col: &'a Column, order: SortOrder) -> SortView<'a> {
        let desc = order == SortOrder::Descending;
        match col {
            Column::Int { values, valid } => SortView::Int {
                values,
                valid,
                desc,
            },
            Column::Float { values, valid } => SortView::Float {
                values,
                valid,
                desc,
            },
            Column::Bool { values, valid } => SortView::Bool {
                values,
                valid,
                desc,
            },
            Column::Str {
                data,
                offsets,
                valid,
            } => SortView::Str {
                data: data.as_bytes(),
                offsets,
                valid,
                desc,
            },
        }
    }

    #[inline]
    fn cmp(&self, a: usize, b: usize) -> Ordering {
        #[inline(always)]
        fn finish(ord: Ordering, desc: bool) -> Ordering {
            if desc {
                ord.reverse()
            } else {
                ord
            }
        }
        match self {
            SortView::Int {
                values,
                valid,
                desc,
            } => match (valid[a], valid[b]) {
                (false, false) => Ordering::Equal,
                (false, true) => Ordering::Greater,
                (true, false) => Ordering::Less,
                (true, true) => finish(values[a].cmp(&values[b]), *desc),
            },
            SortView::Float {
                values,
                valid,
                desc,
            } => match (valid[a], valid[b]) {
                (false, false) => Ordering::Equal,
                (false, true) => Ordering::Greater,
                (true, false) => Ordering::Less,
                (true, true) => finish(
                    float_order(values[a], values[b]).unwrap_or(Ordering::Equal),
                    *desc,
                ),
            },
            SortView::Bool {
                values,
                valid,
                desc,
            } => match (valid[a], valid[b]) {
                (false, false) => Ordering::Equal,
                (false, true) => Ordering::Greater,
                (true, false) => Ordering::Less,
                (true, true) => finish(values[a].cmp(&values[b]), *desc),
            },
            SortView::Str {
                data,
                offsets,
                valid,
                desc,
            } => match (valid[a], valid[b]) {
                (false, false) => Ordering::Equal,
                (false, true) => Ordering::Greater,
                (true, false) => Ordering::Less,
                (true, true) => {
                    let sa = &data[offsets[a] as usize..offsets[a + 1] as usize];
                    let sb = &data[offsets[b] as usize..offsets[b + 1] as usize];
                    finish(sa.cmp(sb), *desc)
                }
            },
        }
    }
}

/// Join flavour.  Null keys match null keys (matching `pandas.merge`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinType {
    Inner,
    Left,
}

/// Aggregation applied to one input column inside [`Table::group_by`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggOp {
    /// Sum of non-null values (Int or Float input; 0 for an all-null group).
    Sum,
    /// Arithmetic mean of non-null values as Float (null for an all-null group).
    Mean,
    /// Minimum non-null value (null for an all-null group).
    Min,
    /// Maximum non-null value (null for an all-null group).
    Max,
    /// Count of non-null values.
    Count,
    /// Count of all rows in the group (including nulls).
    CountAll,
}

/// One grouped aggregation: `op` applied to `column`, emitted under `name`
/// or the default `"<op>_<column>"` (`"count_all"` for [`AggOp::CountAll`]).
#[derive(Clone, Debug)]
pub struct Agg {
    pub column: String,
    pub op: AggOp,
    pub name: Option<String>,
}

impl Agg {
    /// Aggregation with the default output name.
    pub fn new(column: impl Into<String>, op: AggOp) -> Agg {
        Agg {
            column: column.into(),
            op,
            name: None,
        }
    }

    /// Aggregation with an explicit output column name.
    pub fn named(column: impl Into<String>, op: AggOp, name: impl Into<String>) -> Agg {
        Agg {
            column: column.into(),
            op,
            name: Some(name.into()),
        }
    }

    /// Output column name (`name` override or `"<op>_<column>"`).
    pub fn output_name(&self) -> String {
        if let Some(n) = &self.name {
            return n.clone();
        }
        match self.op {
            AggOp::Sum => format!("sum_{}", self.column),
            AggOp::Mean => format!("mean_{}", self.column),
            AggOp::Min => format!("min_{}", self.column),
            AggOp::Max => format!("max_{}", self.column),
            AggOp::Count => format!("count_{}", self.column),
            AggOp::CountAll => "count_all".to_string(),
        }
    }
}

fn scalar_to_string(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Int(i) => i.to_string(),
        Value::Float(x) => format!("{:?}", x),
        Value::Bool(b) => b.to_string(),
        Value::Str(s) => s.clone(),
    }
}

fn push_coerced(col: &mut Column, v: &Value) -> Result<()> {
    match (col.data_type(), v) {
        (_, Value::Null) => {
            col.push_null();
            Ok(())
        }
        (DataType::Str, Value::Str(s)) => col.push_str(s),
        (DataType::Str, other) => col.push_str(&scalar_to_string(other)),
        (DataType::Float, Value::Int(i)) => col.push_float(*i as f64),
        _ => col.push_value(v.clone()),
    }
}

impl Table {
    // -----------------------------------------------------------------
    // Construction and access
    // -----------------------------------------------------------------

    /// Build a table from names and columns.  Names must be non-empty and
    /// unique; all columns must have the same length.
    pub fn new(names: Vec<String>, columns: Vec<Column>) -> Result<Table> {
        if names.len() != columns.len() {
            return Err(DataError::Schema(format!(
                "{} column names but {} columns",
                names.len(),
                columns.len()
            )));
        }
        let rows = columns.first().map(|c| c.len()).unwrap_or(0);
        for (i, col) in columns.iter().enumerate() {
            if col.len() != rows {
                return Err(DataError::Schema(format!(
                    "column '{}' has {} rows, expected {}",
                    names[i],
                    col.len(),
                    rows
                )));
            }
            if names[i].is_empty() {
                return Err(DataError::Schema(
                    "column name must not be empty".to_string(),
                ));
            }
            for j in 0..i {
                if names[j] == names[i] {
                    return Err(DataError::Schema(format!(
                        "duplicate column name '{}'",
                        names[i]
                    )));
                }
            }
        }
        Ok(Table { names, columns })
    }

    /// Convenience constructor from `(&str, Column)` pairs.
    pub fn from_columns(cols: Vec<(&str, Column)>) -> Result<Table> {
        let mut names = Vec::with_capacity(cols.len());
        let mut columns = Vec::with_capacity(cols.len());
        for (n, c) in cols {
            names.push(n.to_string());
            columns.push(c);
        }
        Table::new(names, columns)
    }

    /// Build a table from row-oriented [`Value`]s.  Column types are inferred
    /// from the values: `Null` is ignored, `Int`/`Float` mix widens to
    /// `Float`, any other mix becomes `Str` (non-strings scalar-stringified),
    /// and an all-null or empty column becomes `Str`.
    pub fn from_rows(names: &[&str], rows: &[Vec<Value>]) -> Result<Table> {
        let ncols = names.len();
        for (i, r) in rows.iter().enumerate() {
            if r.len() != ncols {
                return Err(DataError::Schema(format!(
                    "row {} has {} values, expected {}",
                    i,
                    r.len(),
                    ncols
                )));
            }
        }
        let mut types: Vec<Option<DataType>> = vec![None; ncols];
        for r in rows {
            for (c, v) in r.iter().enumerate() {
                if let Some(t) = v.data_type() {
                    types[c] = Some(match (types[c], t) {
                        (None, t) => t,
                        (Some(DataType::Int), DataType::Float)
                        | (Some(DataType::Float), DataType::Int) => DataType::Float,
                        (Some(a), b) if a == b => a,
                        _ => DataType::Str,
                    });
                }
            }
        }
        let types: Vec<DataType> = types
            .into_iter()
            .map(|t| t.unwrap_or(DataType::Str))
            .collect();
        let mut cols: Vec<Column> = types
            .iter()
            .map(|t| Column::with_capacity(*t, rows.len()))
            .collect();
        for r in rows {
            for (c, v) in r.iter().enumerate() {
                push_coerced(&mut cols[c], v)?;
            }
        }
        let name_vec: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        Table::new(name_vec, cols)
    }

    /// Number of rows (0 for a table with no columns).
    pub fn num_rows(&self) -> usize {
        self.columns.first().map(|c| c.len()).unwrap_or(0)
    }

    /// Number of columns.
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Column names in order.
    pub fn column_names(&self) -> &[String] {
        &self.names
    }

    /// Position of a column by name.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    fn col_idx(&self, name: &str) -> Result<usize> {
        self.column_index(name)
            .ok_or_else(|| DataError::Schema(format!("unknown column '{}'", name)))
    }

    /// Column by name.
    pub fn column(&self, name: &str) -> Result<&Column> {
        let i = self.col_idx(name)?;
        Ok(&self.columns[i])
    }

    /// Column by position.
    pub fn column_at(&self, index: usize) -> &Column {
        &self.columns[index]
    }

    /// Cell value at `(row, column)`.
    pub fn get(&self, row: usize, column: &str) -> Result<Value> {
        let col = self.column(column)?;
        if row >= self.num_rows() {
            return Err(DataError::Index(format!(
                "row index {} out of bounds for {} rows",
                row,
                self.num_rows()
            )));
        }
        Ok(col.get(row))
    }

    /// Materialize one row as values in column order.
    pub fn row(&self, row: usize) -> Result<Vec<Value>> {
        if row >= self.num_rows() {
            return Err(DataError::Index(format!(
                "row index {} out of bounds for {} rows",
                row,
                self.num_rows()
            )));
        }
        Ok(self
            .columns
            .iter()
            .map(|c| c.get(row))
            .collect::<Vec<Value>>())
    }

    /// Column type list, e.g. `"int,str,str,float"`.
    pub fn schema_string(&self) -> String {
        self.columns
            .iter()
            .map(|c| c.data_type().name())
            .collect::<Vec<_>>()
            .join(",")
    }

    // -----------------------------------------------------------------
    // Projection, filtering, slicing
    // -----------------------------------------------------------------

    /// Project the named columns (in the requested order).
    pub fn select(&self, names: &[&str]) -> Result<Table> {
        let mut out_names = Vec::with_capacity(names.len());
        let mut out_cols = Vec::with_capacity(names.len());
        for name in names {
            let i = self.col_idx(name)?;
            out_names.push(self.names[i].clone());
            out_cols.push(self.columns[i].clone());
        }
        Table::new(out_names, out_cols)
    }

    /// Gather rows by index.
    pub fn take(&self, indices: &[usize]) -> Result<Table> {
        let mut cols = Vec::with_capacity(self.columns.len());
        for col in &self.columns {
            cols.push(col.take(indices)?);
        }
        if cols.is_empty() && !indices.is_empty() {
            return Err(DataError::Index(
                "cannot take rows from a table with no columns".to_string(),
            ));
        }
        Ok(Table {
            names: self.names.clone(),
            columns: cols,
        })
    }

    /// Keep rows where `mask[row]` is true.
    pub fn filter_mask(&self, mask: &[bool]) -> Result<Table> {
        if mask.len() != self.num_rows() {
            return Err(DataError::Index(format!(
                "mask length {} does not match table rows {}",
                mask.len(),
                self.num_rows()
            )));
        }
        // Materialise the kept row indices once, then gather each column with
        // trusted u32 indices (no per-column mask rescan or index validation).
        let indices: Vec<u32> = mask
            .iter()
            .enumerate()
            .filter_map(|(r, &keep)| if keep { Some(r as u32) } else { None })
            .collect();
        let ncols = self.columns.len();
        let threads = pool::configured_threads();
        let cols: Vec<Column> = if ncols >= 2 && indices.len() >= 1024 && threads > 1 {
            let slots: Vec<OnceLock<Column>> = (0..ncols).map(|_| OnceLock::new()).collect();
            pool::parallel_for(ncols, threads.min(ncols), |ci| {
                let _ = slots[ci].set(self.columns[ci].take_u32(&indices));
            });
            slots
                .into_iter()
                .map(|s| s.into_inner().expect("filter column slot"))
                .collect()
        } else {
            self.columns
                .iter()
                .map(|col| col.take_u32(&indices))
                .collect()
        };
        Ok(Table {
            names: self.names.clone(),
            columns: cols,
        })
    }

    /// Filter by one predicate `column <op> literal` (null cells compare
    /// false for everything except `IsNull`/`IsNotNull`).
    pub fn filter(&self, column: &str, op: CmpOp, literal: &Value) -> Result<Table> {
        let i = self.col_idx(column)?;
        let col = &self.columns[i];
        col.validate_predicate(op, literal)?;
        let mask = col.predicate_mask(op, literal);
        self.filter_mask(&mask)
    }

    /// Filter by the conjunction of several predicates in a single pass.
    pub fn filter_all(&self, predicates: &[(&str, CmpOp, Value)]) -> Result<Table> {
        if predicates.is_empty() {
            return Err(DataError::Schema(
                "filter_all requires at least one predicate".to_string(),
            ));
        }
        let mut resolved: Vec<(usize, CmpOp, Value)> = Vec::with_capacity(predicates.len());
        for (name, op, lit) in predicates {
            let i = self.col_idx(name)?;
            self.columns[i].validate_predicate(*op, lit)?;
            resolved.push((i, *op, lit.clone()));
        }
        let (ci0, op0, lit0) = &resolved[0];
        let mut mask = self.columns[*ci0].predicate_mask(*op0, lit0);
        for (ci, op, lit) in resolved.iter().skip(1) {
            self.columns[*ci].mask_matches(*op, lit, &mut mask);
        }
        self.filter_mask(&mask)
    }

    /// Contiguous row slice `[offset, offset + len)` (clamped at the end;
    /// `offset > num_rows` is an error).
    pub fn slice(&self, offset: usize, len: usize) -> Result<Table> {
        let rows = self.num_rows();
        if offset > rows {
            return Err(DataError::Index(format!(
                "slice offset {} out of bounds for {} rows",
                offset, rows
            )));
        }
        let end = offset.saturating_add(len).min(rows);
        let idx: Vec<usize> = (offset..end).collect();
        self.take(&idx)
    }

    /// First `n` rows (clamped).
    pub fn head(&self, n: usize) -> Result<Table> {
        self.slice(0, n)
    }

    /// Last `n` rows (clamped).
    pub fn tail(&self, n: usize) -> Result<Table> {
        let rows = self.num_rows();
        self.slice(rows.saturating_sub(n), n)
    }

    // -----------------------------------------------------------------
    // Sorting
    // -----------------------------------------------------------------

    /// Stable sort by one or more keys (nulls last, ties keep input order).
    pub fn sort_by(&self, keys: &[(&str, SortOrder)]) -> Result<Table> {
        if keys.is_empty() {
            return Err(DataError::Schema(
                "sort_by requires at least one key column".to_string(),
            ));
        }
        let mut key_cols = Vec::with_capacity(keys.len());
        for (name, order) in keys {
            let ci = self.col_idx(name)?;
            key_cols.push(SortView::from_column(&self.columns[ci], *order));
        }
        let mut indices: Vec<usize> = (0..self.num_rows()).collect();
        // Stable insertion sort for short inputs, stable merge sort otherwise,
        // matching the previous stability guarantees.
        match key_cols.as_slice() {
            [k] => indices.sort_by(|&a, &b| k.cmp(a, b)),
            [k0, k1] => indices.sort_by(|&a, &b| k0.cmp(a, b).then_with(|| k1.cmp(a, b))),
            many => indices.sort_by(|&a, &b| {
                for k in many {
                    let o = k.cmp(a, b);
                    if o != Ordering::Equal {
                        return o;
                    }
                }
                Ordering::Equal
            }),
        }
        self.take(&indices)
    }

    // -----------------------------------------------------------------
    // Stacking, nulls, distinct
    // -----------------------------------------------------------------

    /// Stack another table below this one.  Column names must match in the
    /// same order with identical types.
    pub fn vstack(&self, other: &Table) -> Result<Table> {
        if self.names != other.names {
            return Err(DataError::Schema(format!(
                "vstack column mismatch: [{}] vs [{}]",
                self.names.join(", "),
                other.names.join(", ")
            )));
        }
        let mut cols = self.columns.clone();
        for (i, oc) in other.columns.iter().enumerate() {
            cols[i].append(oc)?;
        }
        Ok(Table {
            names: self.names.clone(),
            columns: cols,
        })
    }

    /// Drop rows where any of `columns` is null.
    pub fn drop_nulls(&self, columns: &[&str]) -> Result<Table> {
        if columns.is_empty() {
            return Err(DataError::Schema(
                "drop_nulls requires at least one column".to_string(),
            ));
        }
        let idx: Vec<usize> = columns
            .iter()
            .map(|c| self.col_idx(c))
            .collect::<Result<_>>()?;
        let mut mask = Vec::with_capacity(self.num_rows());
        for r in 0..self.num_rows() {
            mask.push(idx.iter().all(|&ci| self.columns[ci].is_valid(r)));
        }
        self.filter_mask(&mask)
    }

    /// Replace null cells of one column with `value` (same type, or an `Int`
    /// value for a `Float` column).
    pub fn fill_null(&self, column: &str, value: &Value) -> Result<Table> {
        let i = self.col_idx(column)?;
        let mut cols = self.columns.clone();
        cols[i] = cols[i].fill_null(value)?;
        Ok(Table {
            names: self.names.clone(),
            columns: cols,
        })
    }

    /// Remove duplicate rows, keeping the first occurrence of each.
    pub fn distinct(&self) -> Result<Table> {
        let mut buckets: FastMap<Vec<usize>> = FastMap::default();
        let mut kept: Vec<usize> = Vec::new();
        for row in 0..self.num_rows() {
            let h = self.hash_keys_all(row);
            let dup = match buckets.get(&h) {
                Some(cands) => cands.iter().any(|&r| self.rows_equal(r, row)),
                None => false,
            };
            if !dup {
                buckets.entry(h).or_default().push(row);
                kept.push(row);
            }
        }
        self.take(&kept)
    }

    // -----------------------------------------------------------------
    // Hashing helpers
    // -----------------------------------------------------------------

    fn hash_keys(&self, col_idx: &[usize], row: usize) -> u64 {
        let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ (col_idx.len() as u64);
        for &ci in col_idx {
            self.columns[ci].hash_at(row, &mut h);
        }
        hash_finish(h)
    }

    fn hash_keys_all(&self, row: usize) -> u64 {
        let mut h: u64 = 0x1234_5678_9abc_def0 ^ (self.columns.len() as u64);
        for col in &self.columns {
            col.hash_at(row, &mut h);
        }
        hash_finish(h)
    }

    fn keys_equal_rows(&self, col_idx: &[usize], a: usize, b: usize) -> bool {
        col_idx.iter().all(|&ci| self.columns[ci].key_eq_at(a, b))
    }

    fn rows_equal(&self, a: usize, b: usize) -> bool {
        self.columns.iter().all(|c| c.key_eq_at(a, b))
    }

    // -----------------------------------------------------------------
    // Group-by aggregation
    // -----------------------------------------------------------------

    /// Hash group-by with aggregations.  Groups are emitted sorted ascending
    /// by the key columns (nulls last); key columns keep their names, each
    /// aggregation is emitted under [`Agg::output_name`].
    pub fn group_by(&self, keys: &[&str], aggs: &[Agg]) -> Result<Table> {
        if keys.is_empty() {
            return Err(DataError::Schema(
                "group_by requires at least one key column".to_string(),
            ));
        }
        let key_idx: Vec<usize> = keys
            .iter()
            .map(|k| self.col_idx(k))
            .collect::<Result<_>>()?;

        let mut out_names: Vec<String> = keys.iter().map(|k| k.to_string()).collect();
        for agg in aggs {
            let name = agg.output_name();
            if out_names.iter().any(|n| *n == name) {
                return Err(DataError::Schema(format!(
                    "duplicate output column name '{}' in group_by",
                    name
                )));
            }
            out_names.push(name);
        }

        struct AggPlan {
            col_idx: usize,
            op: AggOp,
            out_ty: DataType,
        }
        let mut plans = Vec::with_capacity(aggs.len());
        for agg in aggs {
            let ci = self.col_idx(&agg.column)?;
            let in_ty = self.columns[ci].data_type();
            let out_ty = match agg.op {
                AggOp::Sum => match in_ty {
                    DataType::Int | DataType::Float => in_ty,
                    _ => {
                        return Err(DataError::Type(format!(
                            "sum requires an int or float column, '{}' is {}",
                            agg.column, in_ty
                        )))
                    }
                },
                AggOp::Mean => match in_ty {
                    DataType::Int | DataType::Float => DataType::Float,
                    _ => {
                        return Err(DataError::Type(format!(
                            "mean requires an int or float column, '{}' is {}",
                            agg.column, in_ty
                        )))
                    }
                },
                AggOp::Min | AggOp::Max => in_ty,
                AggOp::Count | AggOp::CountAll => DataType::Int,
            };
            plans.push(AggPlan {
                col_idx: ci,
                op: agg.op,
                out_ty,
            });
        }

        let mut buckets: FastMap<Vec<usize>> = FastMap::default();
        let mut group_first: Vec<usize> = Vec::new();
        let mut group_accs: Vec<Vec<Acc>> = Vec::new();

        for row in 0..self.num_rows() {
            let h = self.hash_keys(&key_idx, row);
            let mut found: Option<usize> = None;
            if let Some(cands) = buckets.get(&h) {
                for &g in cands {
                    if self.keys_equal_rows(&key_idx, group_first[g], row) {
                        found = Some(g);
                        break;
                    }
                }
            }
            let g = match found {
                Some(g) => g,
                None => {
                    let g = group_first.len();
                    group_first.push(row);
                    let accs: Vec<Acc> = plans
                        .iter()
                        .map(|p| new_acc(p.op, &self.columns[p.col_idx]))
                        .collect();
                    group_accs.push(accs);
                    buckets.entry(h).or_default().push(g);
                    g
                }
            };
            let accs = &mut group_accs[g];
            for (j, p) in plans.iter().enumerate() {
                update_acc(&mut accs[j], &self.columns[p.col_idx], row);
            }
        }

        // Sort groups ascending by key columns, nulls last.
        let mut order: Vec<usize> = (0..group_first.len()).collect();
        {
            let firsts = &group_first;
            order.sort_by(|&ga, &gb| {
                for &ci in &key_idx {
                    let col = &self.columns[ci];
                    let a = firsts[ga];
                    let b = firsts[gb];
                    let va = col.is_valid(a);
                    let vb = col.is_valid(b);
                    let ord = match (va, vb) {
                        (false, false) => Ordering::Equal,
                        (false, true) => Ordering::Greater,
                        (true, false) => Ordering::Less,
                        (true, true) => col.cmp_non_null(a, b),
                    };
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                Ordering::Equal
            });
        }
        let sorted_first: Vec<usize> = order.iter().map(|&g| group_first[g]).collect();

        let mut out_cols: Vec<Column> = Vec::with_capacity(out_names.len());
        for &ci in &key_idx {
            out_cols.push(self.columns[ci].take(&sorted_first)?);
        }
        for (j, p) in plans.iter().enumerate() {
            let mut col = Column::with_capacity(p.out_ty, sorted_first.len());
            for &g in &order {
                match acc_value(&group_accs[g][j]) {
                    Value::Null => col.push_null(),
                    other => push_coerced(&mut col, &other)?,
                }
            }
            out_cols.push(col);
        }
        Table::new(out_names, out_cols)
    }

    // -----------------------------------------------------------------
    // Join
    // -----------------------------------------------------------------

    /// Hash join on one or more identically named and identically typed key
    /// columns.  Output columns are all left columns followed by the right
    /// table's non-key columns (in order).  Inner joins emit matches in left
    /// row order and, within a left row, right row order; left joins append
    /// one all-null right row for unmatched left rows.  Null keys match null
    /// keys.
    pub fn join(&self, right: &Table, on: &[&str], how: JoinType) -> Result<Table> {
        if on.is_empty() {
            return Err(DataError::Schema(
                "join requires at least one key column".to_string(),
            ));
        }
        let mut left_keys = Vec::with_capacity(on.len());
        let mut right_keys = Vec::with_capacity(on.len());
        for k in on {
            let li = self.col_idx(k)?;
            let ri = right.col_idx(k)?;
            if self.columns[li].data_type() != right.columns[ri].data_type() {
                return Err(DataError::Type(format!(
                    "join key '{}' type mismatch: {} vs {}",
                    k,
                    self.columns[li].data_type(),
                    right.columns[ri].data_type()
                )));
            }
            left_keys.push(li);
            right_keys.push(ri);
        }
        let mut out_names = self.names.clone();
        let mut right_payload: Vec<usize> = Vec::new();
        for (i, name) in right.names.iter().enumerate() {
            if on.contains(&name.as_str()) {
                continue;
            }
            if out_names.iter().any(|n| n == name) {
                return Err(DataError::Schema(format!(
                    "duplicate column name '{}' in join output",
                    name
                )));
            }
            out_names.push(name.clone());
            right_payload.push(i);
        }

        let lrows = self.num_rows();
        let rrows = right.num_rows();
        if lrows >= u32::MAX as usize || rrows >= u32::MAX as usize {
            return Err(DataError::Index(
                "join input exceeds supported row count".to_string(),
            ));
        }
        let threads = pool::configured_threads();
        let mut left_idx: Vec<u32> = Vec::new();
        let mut right_idx: Vec<u32> = Vec::new();
        const NULL_IDX: u32 = u32::MAX;
        // Fast path: a single Int key uses a flat open-addressed bucket table
        // with per-row link chains instead of a hash map of heap-allocated
        // row vectors.  Chains are built in reverse row order so traversal
        // emits right rows ascending; large probes are split into contiguous
        // left-row chunks merged in order to preserve left-row ordering.
        if left_keys.len() == 1 {
            if let (
                Column::Int {
                    values: lvals,
                    valid: lvalid,
                },
                Column::Int {
                    values: rvals,
                    valid: rvalid,
                },
            ) = (&self.columns[left_keys[0]], &right.columns[right_keys[0]])
            {
                let cap = if rrows == 0 {
                    16
                } else {
                    (rrows * 2).next_power_of_two().max(16)
                };
                let mask = cap - 1;
                #[inline]
                fn join_hash(k: i64) -> usize {
                    let mut z = (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    z ^= z >> 32;
                    z as usize
                }
                let mut head = vec![NULL_IDX; cap];
                let mut next = vec![NULL_IDX; rrows];
                let rall = rvalid.iter().all(|&v| v);
                let lall = lvalid.iter().all(|&v| v);
                let mut null_head = NULL_IDX;
                if rall {
                    for rr in (0..rrows).rev() {
                        let slot = join_hash(rvals[rr]) & mask;
                        next[rr] = head[slot];
                        head[slot] = rr as u32;
                    }
                } else {
                    for rr in (0..rrows).rev() {
                        if !rvalid[rr] {
                            next[rr] = null_head;
                            null_head = rr as u32;
                        } else {
                            let slot = join_hash(rvals[rr]) & mask;
                            next[rr] = head[slot];
                            head[slot] = rr as u32;
                        }
                    }
                }
                let left_join = how == JoinType::Left;
                let par_probe = lrows >= 16_384 && threads > 1;
                let merge_chunks = |slots: Vec<OnceLock<(Vec<u32>, Vec<u32>)>>| {
                    let total: usize = slots
                        .iter()
                        .filter_map(|s| s.get())
                        .map(|p| p.0.len())
                        .sum();
                    let mut li = Vec::with_capacity(total);
                    let mut ri = Vec::with_capacity(total);
                    for s in slots {
                        let (a, b) = s.into_inner().expect("join chunk slot");
                        li.extend_from_slice(&a);
                        ri.extend_from_slice(&b);
                    }
                    (li, ri)
                };
                if rall && lall {
                    let probe = |lo: usize, hi: usize| -> (Vec<u32>, Vec<u32>) {
                        let est = ((hi - lo).saturating_mul(rrows) / lrows.max(1)).max(16);
                        let mut li = Vec::with_capacity(est);
                        let mut ri = Vec::with_capacity(est);
                        for lr in lo..hi {
                            let lv = lvals[lr];
                            let mut cur = head[join_hash(lv) & mask];
                            let mut matched = false;
                            while cur != NULL_IDX {
                                let rr = cur as usize;
                                if rvals[rr] == lv {
                                    li.push(lr as u32);
                                    ri.push(cur);
                                    matched = true;
                                }
                                cur = next[rr];
                            }
                            if !matched && left_join {
                                li.push(lr as u32);
                                ri.push(NULL_IDX);
                            }
                        }
                        (li, ri)
                    };
                    if par_probe {
                        let nchunks = threads.min((lrows + 4095) / 4096).max(1);
                        let chunk = (lrows + nchunks - 1) / nchunks;
                        let slots: Vec<OnceLock<(Vec<u32>, Vec<u32>)>> =
                            (0..nchunks).map(|_| OnceLock::new()).collect();
                        pool::parallel_for(nchunks, threads.min(nchunks), |ci| {
                            let lo = ci * chunk;
                            let hi = (lo + chunk).min(lrows);
                            let part = if lo < hi {
                                probe(lo, hi)
                            } else {
                                (Vec::new(), Vec::new())
                            };
                            let _ = slots[ci].set(part);
                        });
                        let (li, ri) = merge_chunks(slots);
                        left_idx = li;
                        right_idx = ri;
                    } else {
                        let (li, ri) = probe(0, lrows);
                        left_idx = li;
                        right_idx = ri;
                    }
                } else {
                    let probe = |lo: usize, hi: usize| -> (Vec<u32>, Vec<u32>) {
                        let est = ((hi - lo).saturating_mul(rrows) / lrows.max(1)).max(16);
                        let mut li = Vec::with_capacity(est);
                        let mut ri = Vec::with_capacity(est);
                        for lr in lo..hi {
                            let lv_ok = lall || lvalid[lr];
                            let lv = lvals[lr];
                            let mut cur = if lv_ok {
                                let mut c = head[join_hash(lv) & mask];
                                if !rall {
                                    while c != NULL_IDX
                                        && rvalid[c as usize]
                                        && rvals[c as usize] != lv
                                    {
                                        c = next[c as usize];
                                    }
                                }
                                c
                            } else {
                                null_head
                            };
                            let mut matched = false;
                            while cur != NULL_IDX {
                                let rr = cur as usize;
                                if !rall && rvalid[rr] {
                                    if rvals[rr] != lv {
                                        cur = next[rr];
                                        continue;
                                    }
                                }
                                li.push(lr as u32);
                                ri.push(cur);
                                matched = true;
                                cur = next[rr];
                            }
                            if !matched && left_join {
                                li.push(lr as u32);
                                ri.push(NULL_IDX);
                            }
                        }
                        (li, ri)
                    };
                    if par_probe {
                        let nchunks = threads.min((lrows + 4095) / 4096).max(1);
                        let chunk = (lrows + nchunks - 1) / nchunks;
                        let slots: Vec<OnceLock<(Vec<u32>, Vec<u32>)>> =
                            (0..nchunks).map(|_| OnceLock::new()).collect();
                        pool::parallel_for(nchunks, threads.min(nchunks), |ci| {
                            let lo = ci * chunk;
                            let hi = (lo + chunk).min(lrows);
                            let part = if lo < hi {
                                probe(lo, hi)
                            } else {
                                (Vec::new(), Vec::new())
                            };
                            let _ = slots[ci].set(part);
                        });
                        let (li, ri) = merge_chunks(slots);
                        left_idx = li;
                        right_idx = ri;
                    } else {
                        let (li, ri) = probe(0, lrows);
                        left_idx = li;
                        right_idx = ri;
                    }
                }
            } else {
                return Err(DataError::Schema("join key type mismatch".to_string()));
            }
        } else {
            let mut table: FastMap<Vec<usize>> = FastMap::default();
            for rr in 0..rrows {
                let h = right.hash_keys(&right_keys, rr);
                table.entry(h).or_default().push(rr);
            }
            let left_join = how == JoinType::Left;
            for lr in 0..lrows {
                let h = self.hash_keys(&left_keys, lr);
                let mut matched = false;
                if let Some(cands) = table.get(&h) {
                    for &rr in cands {
                        let mut eq = true;
                        for (lk, rk) in left_keys.iter().zip(right_keys.iter()) {
                            if !self.columns[*lk].cross_eq_at(lr, &right.columns[*rk], rr) {
                                eq = false;
                                break;
                            }
                        }
                        if eq {
                            left_idx.push(lr as u32);
                            right_idx.push(rr as u32);
                            matched = true;
                        }
                    }
                }
                if !matched && left_join {
                    left_idx.push(lr as u32);
                    right_idx.push(NULL_IDX);
                }
            }
        }

        let nleft = self.columns.len();
        let nout = nleft + right_payload.len();
        let gather = |slot: usize| -> Column {
            if slot < nleft {
                self.columns[slot].take_u32(&left_idx)
            } else {
                let ci = right_payload[slot - nleft];
                right.columns[ci].take_u32(&right_idx)
            }
        };
        let out_cols: Vec<Column> = if nout >= 2 && left_idx.len() >= 512 && threads > 1 {
            let slots: Vec<OnceLock<Column>> = (0..nout).map(|_| OnceLock::new()).collect();
            pool::parallel_for(nout, threads.min(nout), |i| {
                let _ = slots[i].set(gather(i));
            });
            slots
                .into_iter()
                .map(|s| s.into_inner().expect("join column slot"))
                .collect()
        } else {
            (0..nout).map(gather).collect()
        };
        Table::new(out_names, out_cols)
    }

    // -----------------------------------------------------------------
    // Deterministic seeded split
    // -----------------------------------------------------------------

    /// Deterministically shuffle rows (SplitMix64 with `seed`) and split them
    /// into `(train, test)` with `train` holding `round(rows * fraction)`
    /// rows.  `fraction` must be finite and strictly between 0 and 1.
    pub fn split(&self, fraction: f64, seed: u64) -> Result<(Table, Table)> {
        if !fraction.is_finite() || fraction <= 0.0 || fraction >= 1.0 {
            return Err(DataError::Index(format!(
                "split fraction must be finite and in (0, 1), got {}",
                fraction
            )));
        }
        let n = self.num_rows();
        let n_train = (((n as f64) * fraction).round() as usize).min(n);
        let mut idx: Vec<usize> = (0..n).collect();
        let mut state = seed ^ 0x5dee_ce66_u64;
        for i in (1..n).rev() {
            let j = (splitmix64(&mut state) % (i as u64 + 1)) as usize;
            idx.swap(i, j);
        }
        let train = self.take(&idx[..n_train])?;
        let test = self.take(&idx[n_train..])?;
        Ok((train, test))
    }
}

// ---------------------------------------------------------------------------
// Aggregation accumulators
// ---------------------------------------------------------------------------

enum Acc {
    SumInt(i64),
    SumFloat(f64),
    Mean { sum: f64, count: u64 },
    Min(Option<Value>),
    Max(Option<Value>),
    Count(u64),
    CountAll(u64),
}

fn new_acc(op: AggOp, col: &Column) -> Acc {
    match op {
        AggOp::Sum => match col.data_type() {
            DataType::Int => Acc::SumInt(0),
            _ => Acc::SumFloat(0.0),
        },
        AggOp::Mean => Acc::Mean { sum: 0.0, count: 0 },
        AggOp::Min => Acc::Min(None),
        AggOp::Max => Acc::Max(None),
        AggOp::Count => Acc::Count(0),
        AggOp::CountAll => Acc::CountAll(0),
    }
}

fn update_acc(acc: &mut Acc, col: &Column, row: usize) {
    let valid = col.is_valid(row);
    match acc {
        Acc::CountAll(n) => *n += 1,
        Acc::Count(n) => {
            if valid {
                *n += 1;
            }
        }
        Acc::SumInt(total) => {
            if valid {
                if let Column::Int { values, .. } = col {
                    *total = total.wrapping_add(values[row]);
                }
            }
        }
        Acc::SumFloat(total) => {
            if valid {
                if let Column::Float { values, .. } = col {
                    *total += values[row];
                }
            }
        }
        Acc::Mean { sum, count } => {
            if valid {
                let x = match col {
                    Column::Int { values, .. } => values[row] as f64,
                    Column::Float { values, .. } => values[row],
                    _ => 0.0,
                };
                *sum += x;
                *count += 1;
            }
        }
        Acc::Min(cur) => {
            if valid {
                let v = col.get(row);
                match cur {
                    None => *cur = Some(v),
                    Some(c) => {
                        if matches!(value_cmp(&v, c), Some(Ordering::Less)) {
                            *c = v;
                        }
                    }
                }
            }
        }
        Acc::Max(cur) => {
            if valid {
                let v = col.get(row);
                match cur {
                    None => *cur = Some(v),
                    Some(c) => {
                        if matches!(value_cmp(&v, c), Some(Ordering::Greater)) {
                            *c = v;
                        }
                    }
                }
            }
        }
    }
}

fn acc_value(acc: &Acc) -> Value {
    match acc {
        Acc::SumInt(i) => Value::Int(*i),
        Acc::SumFloat(f) => Value::Float(*f),
        Acc::Mean { sum, count } => {
            if *count > 0 {
                Value::Float(*sum / *count as f64)
            } else {
                Value::Null
            }
        }
        Acc::Min(v) | Acc::Max(v) => v.clone().unwrap_or(Value::Null),
        Acc::Count(n) | Acc::CountAll(n) => Value::Int(*n as i64),
    }
}
