//! `nyxo.ai.Dataset`: tabular / tensor datasets for high-level training.
//!
//! Data is held as row-major tensors: `x` with shape `[n, ...]` and an optional
//! target `y` (int64 `[n]` class indices or float32 `[n, k]` regression
//! targets).  CSV and JSON/JSONL files are parsed by the native `nyx_data`
//! columnar engine; array/tensor inputs are converted directly.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::rc::Rc;

use nyx_json::Json;
use nyx_tensor::{DType, Storage, Tensor};

use super::super::tensor::{self, wrap_tensor};
use super::super::{
    as_f64, as_string, as_usize, dict_of, kwarg, method_value, native_rc, new_native, opt_arg,
    terr, value_to_string_list,
};
use crate::value::{NyxError, Value};

#[derive(Clone)]
pub struct Dataset {
    pub x: Tensor,
    pub y: Option<Tensor>,
    /// True when `y` holds float regression targets; false for class indices
    /// or for unsupervised datasets.
    pub regression: bool,
    pub feature_names: Vec<String>,
    pub target_name: Option<String>,
    /// Class names when the label column was categorical text.
    pub classes: Option<Vec<String>>,
    /// Statistics recorded by `normalize()`.
    pub mean: Option<Vec<f64>>,
    pub std: Option<Vec<f64>>,
    pub source: String,
}

pub struct DatasetObj {
    pub ds: RefCell<Dataset>,
}

fn derr(e: nyx_data::DataError) -> NyxError {
    NyxError::value_error(format!("data error: {}", e))
}

fn opt_finite(v: &Value, what: &str) -> Result<f64, NyxError> {
    let x = as_f64(v, what)?;
    if !x.is_finite() {
        return Err(NyxError::value_error(format!(
            "{} must be a finite number",
            what
        )));
    }
    Ok(x)
}

fn reject_unknown(
    kwargs: &[(String, Value)],
    allowed: &[&str],
    fname: &str,
) -> Result<(), NyxError> {
    for (k, _) in kwargs {
        if !allowed.contains(&k.as_str()) {
            return Err(NyxError::type_error(format!(
                "{}() got an unexpected keyword argument '{}'",
                fname, k
            )));
        }
    }
    Ok(())
}

impl Dataset {
    pub fn n(&self) -> usize {
        self.x.shape().first().copied().unwrap_or(0)
    }

    pub fn task_name(&self) -> &'static str {
        if self.y.is_none() {
            "unsupervised"
        } else if self.regression {
            "regression"
        } else {
            "classification"
        }
    }

    pub fn validate(&self) -> Result<(), NyxError> {
        if self.x.ndim() == 0 {
            return Err(NyxError::value_error(
                "dataset features must have at least one dimension [n, ...]",
            ));
        }
        let n = self.x.shape()[0];
        if n == 0 {
            return Err(NyxError::value_error("dataset is empty (0 samples)"));
        }
        if let Some(y) = &self.y {
            if y.ndim() == 0 || y.shape()[0] != n {
                return Err(NyxError::value_error(format!(
                    "dataset feature and target row counts differ: x {:?} vs y {:?}",
                    self.x.shape(),
                    y.shape()
                )));
            }
        }
        Ok(())
    }

    pub fn x_batch(&self, idx: &[usize]) -> Result<Tensor, NyxError> {
        gather_rows(&self.x, idx)
    }

    pub fn y_batch(&self, idx: &[usize]) -> Result<Option<Tensor>, NyxError> {
        match &self.y {
            Some(y) => Ok(Some(gather_rows(y, idx)?)),
            None => Ok(None),
        }
    }

    pub fn gather(&self, idx: &[usize]) -> Result<Dataset, NyxError> {
        let n = self.n();
        for &i in idx {
            if i >= n {
                return Err(NyxError::new(
                    "IndexError",
                    format!("dataset index {} out of range for {} rows", i, n),
                ));
            }
        }
        let x = gather_rows(&self.x, idx)?;
        let y = match &self.y {
            Some(t) => Some(gather_rows(t, idx)?),
            None => None,
        };
        let mut ds = self.clone();
        ds.x = x;
        ds.y = y;
        ds.mean = None;
        ds.std = None;
        Ok(ds)
    }

    pub fn shuffle_with(&self, seed: u64) -> Result<Dataset, NyxError> {
        let n = self.n();
        let mut idx: Vec<usize> = (0..n).collect();
        let mut state = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xD1B5_4A32_D192_ED03);
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for i in (1..n).rev() {
            let j = (next() % (i as u64 + 1)) as usize;
            idx.swap(i, j);
        }
        self.gather(&idx)
    }

    /// Deterministic train/validation split: `validation_split` of the rows
    /// become validation data.  With `shuffle=True` the rows are permuted with
    /// `seed` first; the validation rows are the first `n_val` of the permuted
    /// order.
    pub fn split_with(
        &self,
        validation_split: f64,
        shuffle: bool,
        seed: u64,
    ) -> Result<(Dataset, Dataset), NyxError> {
        if !(validation_split.is_finite() && validation_split > 0.0 && validation_split < 1.0) {
            return Err(NyxError::value_error(format!(
                "validation_split must be in (0, 1), got {}",
                validation_split
            )));
        }
        let n = self.n();
        if n < 2 {
            return Err(NyxError::value_error(
                "cannot split a dataset with fewer than 2 samples",
            ));
        }
        let n_val = ((n as f64) * validation_split).round() as usize;
        let n_val = n_val.clamp(1, n - 1);
        let mut idx: Vec<usize> = (0..n).collect();
        if shuffle {
            let mut state = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x2545_F491_4F6C_DD1D);
            let mut next = || {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            for i in (1..n).rev() {
                let j = (next() % (i as u64 + 1)) as usize;
                idx.swap(i, j);
            }
        }
        let val_idx: Vec<usize> = idx[..n_val].to_vec();
        let train_idx: Vec<usize> = idx[n_val..].to_vec();
        Ok((self.gather(&train_idx)?, self.gather(&val_idx)?))
    }

    /// Standardize a 2-D feature matrix column-wise: `(x - mean) / std`.
    pub fn normalized(&self) -> Result<Dataset, NyxError> {
        if self.x.ndim() != 2 {
            return Err(NyxError::value_error(format!(
                "normalize() supports 2-D feature matrices [n, features], got shape {:?}",
                self.x.shape()
            )));
        }
        let (n, d) = (self.x.shape()[0], self.x.shape()[1]);
        let mut vals = self.x.to_vec_f64();
        let mut mean = vec![0.0; d];
        let mut std = vec![1.0; d];
        for j in 0..d {
            let mut m = 0.0;
            for i in 0..n {
                m += vals[i * d + j];
            }
            m /= n as f64;
            let mut var = 0.0;
            for i in 0..n {
                let diff = vals[i * d + j] - m;
                var += diff * diff;
            }
            var /= n as f64;
            let s = var.sqrt();
            mean[j] = m;
            std[j] = if s < 1e-8 { 1.0 } else { s };
            for i in 0..n {
                vals[i * d + j] = (vals[i * d + j] - m) / std[j];
            }
        }
        let x = Tensor::from_slice_with_dtype(&[n, d], &vals, DType::F32).map_err(terr)?;
        let mut out = self.clone();
        out.x = x;
        out.mean = Some(mean);
        out.std = Some(std);
        Ok(out)
    }

    pub fn to_dict(&self) -> Value {
        dict_of(vec![
            ("n", Value::Int(self.n() as i64)),
            ("task", Value::str(self.task_name())),
            (
                "x_shape",
                Value::list(
                    self.x
                        .shape()
                        .iter()
                        .map(|&d| Value::Int(d as i64))
                        .collect(),
                ),
            ),
            (
                "y_shape",
                match &self.y {
                    Some(y) => {
                        Value::list(y.shape().iter().map(|&d| Value::Int(d as i64)).collect())
                    }
                    None => Value::None,
                },
            ),
            (
                "features",
                Value::list(self.feature_names.iter().map(|s| Value::str(s)).collect()),
            ),
            (
                "target",
                match &self.target_name {
                    Some(t) => Value::str(t),
                    None => Value::None,
                },
            ),
            ("source", Value::str(&self.source)),
        ])
    }
}

/// Gather rows (`dim 0`) of a tensor by index, preserving dtype and trailing
/// dimensions.  Works on non-contiguous tensors via `to_raw_bytes`.
pub fn gather_rows(t: &Tensor, idx: &[usize]) -> Result<Tensor, NyxError> {
    let shape = t.shape();
    if shape.is_empty() {
        return Err(NyxError::value_error("cannot index rows of a 0-d tensor"));
    }
    let n = shape[0];
    let row_numel = t.numel() / n.max(1);
    let item = t.dtype().itemsize();
    let row_bytes = row_numel * item;
    let raw = t.to_raw_bytes();
    let mut out = Vec::with_capacity(idx.len() * row_bytes);
    for &i in idx {
        if i >= n {
            return Err(NyxError::new(
                "IndexError",
                format!("row index {} out of range for {} rows", i, n),
            ));
        }
        let start = i * row_bytes;
        out.extend_from_slice(&raw[start..start + row_bytes]);
    }
    let mut new_shape = shape.to_vec();
    new_shape[0] = idx.len();
    let storage = Storage::from_raw_bytes(t.dtype(), &out).map_err(terr)?;
    Tensor::from_storage_checked(storage, &new_shape).map_err(terr)
}

pub fn wrap_dataset(ds: Dataset) -> Value {
    new_native(
        "nyxo.Dataset",
        "Dataset",
        "nyxo.ai",
        Rc::new(DatasetObj {
            ds: RefCell::new(ds),
        }),
    )
}

pub fn dataset_rc(v: &Value) -> Option<Rc<DatasetObj>> {
    native_rc::<DatasetObj>(v)
}

pub fn dataset_from_value(v: &Value) -> Result<Dataset, NyxError> {
    if let Some(rc) = dataset_rc(v) {
        let ds = rc.ds.borrow().clone();
        return Ok(ds);
    }
    // A `(X, Y)` pair is accepted wherever a Dataset is expected.
    if let Value::Tuple(items) = v {
        if items.len() == 2 {
            return dataset_from_pair(&items[0], &items[1]);
        }
    }
    Err(NyxError::type_error(format!(
        "expected a Dataset, got '{}'",
        v.type_name()
    )))
}

fn dataset_from_pair(x: &Value, y: &Value) -> Result<Dataset, NyxError> {
    let xt = tensor::as_tensor(x).ok_or_else(|| {
        NyxError::type_error(format!(
            "expected feature tensor as first element of the pair, got '{}'",
            x.type_name()
        ))
    })?;
    let yt = tensor::as_tensor(y).ok_or_else(|| {
        NyxError::type_error(format!(
            "expected target tensor as second element of the pair, got '{}'",
            y.type_name()
        ))
    })?;
    build_supervised(xt, yt, None, Vec::new(), None)
}

fn prepare_x(x: Tensor) -> Result<Tensor, NyxError> {
    if x.ndim() == 0 {
        return Err(NyxError::value_error(
            "features must have at least one dimension [n, ...]",
        ));
    }
    let mut x = x;
    if x.dtype() != DType::F32 && x.dtype() != DType::I64 && x.dtype() != DType::I32 {
        x = x.cast(DType::F32);
    }
    if x.dtype() == DType::I32 {
        x = x.cast(DType::I64);
    }
    if x.ndim() == 1 {
        // Treat a flat vector as n scalar features.
        let n = x.shape()[0];
        x = x.reshape(&[n, 1]).map_err(terr)?;
    }
    if !x.is_contiguous() {
        x = x.contiguous();
    }
    Ok(x)
}

fn parse_task(task: Option<&Value>) -> Result<Option<bool>, NyxError> {
    match task {
        None | Some(Value::None) => Ok(None),
        Some(Value::Str(s)) => match &**s {
            "classification" | "classify" => Ok(Some(false)),
            "regression" | "regress" => Ok(Some(true)),
            "auto" => Ok(None),
            other => Err(NyxError::value_error(format!(
                "task must be 'classification' or 'regression', got '{}'",
                other
            ))),
        },
        Some(other) => Err(NyxError::type_error(format!(
            "task must be a string, got '{}'",
            other.type_name()
        ))),
    }
}

fn build_supervised(
    x: Tensor,
    mut y: Tensor,
    task: Option<&Value>,
    feature_names: Vec<String>,
    target_name: Option<String>,
) -> Result<Dataset, NyxError> {
    let x = prepare_x(x)?;
    let n = x.shape()[0];
    if n == 0 {
        return Err(NyxError::value_error("dataset is empty (0 samples)"));
    }
    if y.ndim() == 0 {
        return Err(NyxError::value_error(
            "targets must have shape [n] or [n, k]",
        ));
    }
    if y.shape()[0] != n {
        return Err(NyxError::value_error(format!(
            "feature rows ({}) and target rows ({}) differ",
            n,
            y.shape()[0]
        )));
    }
    if !y.is_contiguous() {
        y = y.contiguous();
    }
    let forced = parse_task(task)?;
    let y_is_float = y.dtype().is_float();
    let regression = match forced {
        Some(r) => r,
        None => y_is_float,
    };
    let (y, classes) = if regression {
        if y.ndim() > 2 {
            return Err(NyxError::value_error(format!(
                "regression targets must have shape [n] or [n, k], got {:?}",
                y.shape()
            )));
        }
        let mut t = y.cast(DType::F32);
        if t.ndim() == 1 {
            t = t.reshape(&[n, 1]).map_err(terr)?;
        }
        if !t.is_contiguous() {
            t = t.contiguous();
        }
        for v in t.to_vec_f64() {
            if !v.is_finite() {
                return Err(NyxError::value_error(
                    "regression targets contain a non-finite value",
                ));
            }
        }
        (t, None)
    } else {
        // Class-index targets: `[n]` for ordinary classification, or `[n, t, ...]`
        // for sequence/token targets (e.g. next-token labels `[n, t]`).
        if y_is_float {
            let vals = y.to_vec_f64();
            let mut ints = Vec::with_capacity(vals.len());
            for v in vals {
                if !v.is_finite() || v.fract() != 0.0 {
                    return Err(NyxError::value_error(
                        "classification targets must be integer class indices; use \
                         task='regression' for continuous targets",
                    ));
                }
                if v < 0.0 {
                    return Err(NyxError::value_error(
                        "classification targets must be non-negative class indices",
                    ));
                }
                ints.push(v as i64);
            }
            let shape = y.shape().to_vec();
            (Tensor::from_slice_i64(&shape, &ints).map_err(terr)?, None)
        } else {
            let t = y.cast(DType::I64).contiguous();
            for v in t.to_vec_i64() {
                if v < 0 {
                    return Err(NyxError::value_error(
                        "classification targets must be non-negative class indices",
                    ));
                }
            }
            (t, None)
        }
    };
    let ds = Dataset {
        x,
        y: Some(y),
        regression,
        feature_names,
        target_name,
        classes,
        mean: None,
        std: None,
        source: String::new(),
    };
    ds.validate()?;
    Ok(ds)
}

fn names_from(v: Option<&Value>, what: &str) -> Result<Vec<String>, NyxError> {
    match v {
        None | Some(Value::None) => Ok(Vec::new()),
        Some(Value::Str(s)) => Ok(vec![s.to_string()]),
        Some(Value::List(_)) | Some(Value::Tuple(_)) => value_to_string_list(v.unwrap(), what),
        Some(other) => Err(NyxError::type_error(format!(
            "{} must be a column name or a list of column names, got '{}'",
            what,
            other.type_name()
        ))),
    }
}

fn column_floats(table: &nyx_data::Table, name: &str, n: usize) -> Result<Vec<f64>, NyxError> {
    let col = table.column(name).map_err(derr)?;
    let mut out = Vec::with_capacity(n);
    match col.data_type() {
        nyx_data::DataType::Int => {
            let vals = col.int_values().unwrap_or(&[]);
            for i in 0..n {
                if !col.is_valid(i) {
                    return Err(NyxError::value_error(format!(
                        "column '{}' has a missing value at row {}",
                        name, i
                    )));
                }
                out.push(vals[i] as f64);
            }
        }
        nyx_data::DataType::Float => {
            let vals = col.float_values().unwrap_or(&[]);
            for i in 0..n {
                if !col.is_valid(i) {
                    return Err(NyxError::value_error(format!(
                        "column '{}' has a missing value at row {}",
                        name, i
                    )));
                }
                out.push(vals[i]);
            }
        }
        nyx_data::DataType::Bool => {
            let vals = col.bool_values().unwrap_or(&[]);
            for i in 0..n {
                if !col.is_valid(i) {
                    return Err(NyxError::value_error(format!(
                        "column '{}' has a missing value at row {}",
                        name, i
                    )));
                }
                out.push(if vals[i] { 1.0 } else { 0.0 });
            }
        }
        nyx_data::DataType::Str => {
            return Err(NyxError::value_error(format!(
                "feature column '{}' contains strings; encode categorical features as numbers \
                 before creating a Dataset",
                name
            )));
        }
    }
    Ok(out)
}

/// Build a dataset from a `nyx_data::Table`.
pub fn dataset_from_table(
    table: &nyx_data::Table,
    target_v: Option<&Value>,
    features_v: Option<&Value>,
    task_v: Option<&Value>,
    normalize: bool,
    source: &str,
) -> Result<Dataset, NyxError> {
    let n = table.num_rows();
    if n == 0 {
        return Err(NyxError::value_error("dataset table has no data rows"));
    }
    let targets = names_from(target_v, "target")?;
    let mut target_set: Vec<&str> = targets.iter().map(|s| s.as_str()).collect();
    let see = |name: &str| -> Result<(), NyxError> {
        if table.column_index(name).is_none() {
            return Err(NyxError::new(
                "KeyError",
                format!(
                    "column '{}' not found; available columns: {}",
                    name,
                    table.column_names().join(", ")
                ),
            ));
        }
        Ok(())
    };
    for t in &target_set {
        see(t)?;
    }
    let mut feature_names: Vec<String> = match features_v {
        None | Some(Value::None) => table
            .column_names()
            .iter()
            .filter(|c| !target_set.contains(&c.as_str()))
            .cloned()
            .collect(),
        Some(_) => names_from(features_v, "features")?,
    };
    if feature_names.is_empty() {
        return Err(NyxError::value_error(
            "dataset has no feature columns (the table only contains the target?)",
        ));
    }
    for f in &feature_names {
        see(f)?;
    }
    // Preserve first-seen order without duplicates.
    let mut seen = Vec::new();
    feature_names.retain(|f| {
        if seen.contains(f) {
            false
        } else {
            seen.push(f.clone());
            true
        }
    });
    target_set.dedup();

    let d = feature_names.len();
    let mut xvals = vec![0.0f64; n * d];
    for (j, name) in feature_names.iter().enumerate() {
        let col = column_floats(table, name, n)?;
        for i in 0..n {
            if !col[i].is_finite() {
                return Err(NyxError::value_error(format!(
                    "feature column '{}' has a non-finite value at row {}",
                    name, i
                )));
            }
            xvals[i * d + j] = col[i];
        }
    }
    let x = Tensor::from_slice_with_dtype(&[n, d], &xvals, DType::F32).map_err(terr)?;
    if targets.is_empty() {
        let ds = Dataset {
            x,
            y: None,
            regression: false,
            feature_names,
            target_name: None,
            classes: None,
            mean: None,
            std: None,
            source: source.to_string(),
        };
        ds.validate()?;
        return Ok(ds);
    }
    let forced = parse_task(task_v)?;
    let mut ds = if targets.len() == 1 {
        let tname = &targets[0];
        let col = table.column(tname).map_err(derr)?;
        let dtype = col.data_type();
        let classify = match forced {
            Some(r) => !r,
            None => dtype != nyx_data::DataType::Float,
        };
        let mut classes = None;
        let y = if classify {
            let mut ints = Vec::with_capacity(n);
            match dtype {
                nyx_data::DataType::Str => {
                    let mut uniq: Vec<String> = Vec::new();
                    for i in 0..n {
                        if !col.is_valid(i) {
                            return Err(NyxError::value_error(format!(
                                "target column '{}' has a missing value at row {}",
                                tname, i
                            )));
                        }
                        let s = col.str_at(i).to_string();
                        if !uniq.contains(&s) {
                            uniq.push(s);
                        }
                    }
                    uniq.sort();
                    for i in 0..n {
                        let s = col.str_at(i);
                        let idx = uniq.iter().position(|u| u == s).unwrap();
                        ints.push(idx as i64);
                    }
                    classes = Some(uniq);
                }
                nyx_data::DataType::Int => {
                    let vals = col.int_values().unwrap_or(&[]);
                    for i in 0..n {
                        if !col.is_valid(i) {
                            return Err(NyxError::value_error(format!(
                                "target column '{}' has a missing value at row {}",
                                tname, i
                            )));
                        }
                        if vals[i] < 0 {
                            return Err(NyxError::value_error(format!(
                                "classification target '{}' has a negative value {} at row {}; \
                                 use task='regression' for continuous targets",
                                tname, vals[i], i
                            )));
                        }
                        ints.push(vals[i]);
                    }
                }
                nyx_data::DataType::Bool => {
                    let vals = col.bool_values().unwrap_or(&[]);
                    for i in 0..n {
                        if !col.is_valid(i) {
                            return Err(NyxError::value_error(format!(
                                "target column '{}' has a missing value at row {}",
                                tname, i
                            )));
                        }
                        ints.push(if vals[i] { 1 } else { 0 });
                    }
                }
                nyx_data::DataType::Float => {
                    let vals = column_floats(table, tname, n)?;
                    for (i, v) in vals.iter().enumerate() {
                        if v.fract() != 0.0 {
                            return Err(NyxError::value_error(format!(
                                "classification target '{}' has non-integral value {} at row {}; \
                                 use task='regression' for continuous targets",
                                tname, v, i
                            )));
                        }
                        if *v < 0.0 {
                            return Err(NyxError::value_error(format!(
                                "classification target '{}' has negative value {} at row {}",
                                tname, v, i
                            )));
                        }
                        ints.push(*v as i64);
                    }
                }
            }
            Tensor::from_slice_i64(&[n], &ints).map_err(terr)?
        } else {
            let vals = column_floats(table, tname, n)?;
            let mut out = Vec::with_capacity(n);
            for (i, v) in vals.iter().enumerate() {
                if !v.is_finite() {
                    return Err(NyxError::value_error(format!(
                        "target column '{}' has a non-finite value at row {}",
                        tname, i
                    )));
                }
                out.push(*v);
            }
            Tensor::from_slice_with_dtype(&[n, 1], &out, DType::F32).map_err(terr)?
        };
        Dataset {
            x,
            y: Some(y),
            regression: !classify,
            feature_names,
            target_name: Some(tname.clone()),
            classes,
            mean: None,
            std: None,
            source: source.to_string(),
        }
    } else {
        if forced == Some(false) {
            return Err(NyxError::value_error(
                "multi-target classification is not supported; use task='regression'",
            ));
        }
        let k = targets.len();
        let mut yvals = vec![0.0f64; n * k];
        for (j, tname) in targets.iter().enumerate() {
            let col = column_floats(table, tname, n)?;
            for i in 0..n {
                if !col[i].is_finite() {
                    return Err(NyxError::value_error(format!(
                        "target column '{}' has a non-finite value at row {}",
                        tname, i
                    )));
                }
                yvals[i * k + j] = col[i];
            }
        }
        let y = Tensor::from_slice_with_dtype(&[n, k], &yvals, DType::F32).map_err(terr)?;
        Dataset {
            x,
            y: Some(y),
            regression: true,
            feature_names,
            target_name: Some(targets.join(",")),
            classes: None,
            mean: None,
            std: None,
            source: source.to_string(),
        }
    };
    ds.validate()?;
    if normalize {
        ds = ds.normalized()?;
        ds.source = source.to_string();
    }
    Ok(ds)
}

fn json_to_dvalue(j: &Json) -> Result<nyx_data::Value, NyxError> {
    Ok(match j {
        Json::Null => nyx_data::Value::Null,
        Json::Bool(b) => nyx_data::Value::Bool(*b),
        Json::Int(i) => nyx_data::Value::Int(*i),
        Json::Float(f) => nyx_data::Value::Float(*f),
        Json::Str(s) => nyx_data::Value::Str(s.clone()),
        _ => {
            return Err(NyxError::value_error(
                "nested JSON arrays/objects are not supported in tabular datasets",
            ))
        }
    })
}

fn table_from_json_array(text: &str) -> Result<nyx_data::Table, NyxError> {
    let j = Json::parse(text).map_err(super::super::jerr)?;
    let items = j
        .as_array()
        .ok_or_else(|| NyxError::value_error("JSON dataset must be an array of objects"))?;
    if items.is_empty() {
        return Err(NyxError::value_error("JSON dataset array is empty"));
    }
    let mut names: Vec<String> = Vec::new();
    for item in items {
        let obj = item
            .as_object()
            .ok_or_else(|| NyxError::value_error("JSON dataset array must contain objects"))?;
        for (k, _) in obj {
            if !names.contains(k) {
                names.push(k.clone());
            }
        }
    }
    let nrows = items.len();
    let mut cols: Vec<nyx_data::Column> = Vec::with_capacity(names.len());
    for name in &names {
        let mut vals: Vec<nyx_data::Value> = Vec::with_capacity(nrows);
        for item in items {
            let obj = item.as_object().unwrap();
            match obj.iter().find(|(k, _)| k == name) {
                Some((_, v)) => vals.push(json_to_dvalue(v)?),
                None => vals.push(nyx_data::Value::Null),
            }
        }
        // Infer the column type from non-null values.
        let mut kind: Option<nyx_data::DataType> = None;
        for v in &vals {
            let k = match v {
                nyx_data::Value::Null => continue,
                nyx_data::Value::Int(_) => nyx_data::DataType::Int,
                nyx_data::Value::Float(_) => nyx_data::DataType::Float,
                nyx_data::Value::Bool(_) => nyx_data::DataType::Bool,
                nyx_data::Value::Str(_) => nyx_data::DataType::Str,
            };
            kind = Some(match (kind, k) {
                (None, k) => k,
                (Some(nyx_data::DataType::Int), nyx_data::DataType::Float)
                | (Some(nyx_data::DataType::Float), nyx_data::DataType::Int) => {
                    nyx_data::DataType::Float
                }
                (Some(a), b) if a == b => a,
                (Some(a), b) => {
                    return Err(NyxError::value_error(format!(
                        "column '{}' mixes {} and {} values",
                        name, a, b
                    )))
                }
            });
        }
        let dt = kind.unwrap_or(nyx_data::DataType::Str);
        cols.push(nyx_data::Column::from_values(dt, &vals).map_err(derr)?);
    }
    let refs: Vec<(&str, nyx_data::Column)> = names
        .iter()
        .map(|s| s.as_str())
        .zip(cols.into_iter())
        .collect();
    nyx_data::Table::from_columns(refs).map_err(derr)
}

fn table_from_jsonl_text(text: &str) -> Result<nyx_data::Table, NyxError> {
    nyx_data::read_jsonl(text).map_err(derr)
}

fn is_table_json(text: &str) -> bool {
    text.trim_start().starts_with('[')
}

pub fn read_table_file(path: &str) -> Result<nyx_data::Table, NyxError> {
    let lower = path.to_ascii_lowercase();
    let text = std::fs::read_to_string(path)
        .map_err(|e| NyxError::new("OSError", format!("cannot read '{}': {}", path, e)))?;
    if lower.ends_with(".json") {
        if is_table_json(&text) {
            table_from_json_array(&text)
        } else {
            table_from_jsonl_text(&text)
        }
    } else if lower.ends_with(".jsonl") || lower.ends_with(".ndjson") {
        table_from_jsonl_text(&text)
    } else {
        nyx_data::read_csv(&text).map_err(derr)
    }
}

// ---------------------------------------------------------------------------
// Value-level API (static constructors and instance methods)
// ---------------------------------------------------------------------------

pub fn wrapping_dataset(ds: Dataset) -> Value {
    wrap_dataset(ds)
}

fn arrays_from_values(
    x: &Value,
    y: Option<&Value>,
    task: Option<&Value>,
    kwargs: &[(String, Value)],
) -> Result<Dataset, NyxError> {
    let feature_names = names_from(kwarg(kwargs, "feature_names"), "feature_names")?;
    let target_name = match kwarg(kwargs, "target_name") {
        None | Some(Value::None) => None,
        Some(Value::Str(s)) => Some(s.to_string()),
        Some(other) => {
            return Err(NyxError::type_error(format!(
                "target_name must be a string, got '{}'",
                other.type_name()
            )))
        }
    };
    let xt = match tensor::as_tensor(x) {
        Some(t) => t,
        None => tensor::value_to_tensor(x, Some(DType::F32))?,
    };
    let xt = if xt.dtype() == DType::F32 || xt.dtype() == DType::I64 {
        xt
    } else if xt.dtype().is_float() {
        xt.cast(DType::F32)
    } else if xt.dtype().is_int() {
        xt.cast(DType::I64)
    } else {
        return Err(NyxError::type_error(format!(
            "feature dtype {} is not supported (use float32 or int64)",
            xt.dtype().name()
        )));
    };
    match y {
        None | Some(Value::None) => {
            let x = prepare_x(xt)?;
            let ds = Dataset {
                x,
                y: None,
                regression: false,
                feature_names,
                target_name: None,
                classes: None,
                mean: None,
                std: None,
                source: "arrays".to_string(),
            };
            ds.validate()?;
            Ok(ds)
        }
        Some(yv) => {
            let yt = match tensor::as_tensor(yv) {
                Some(t) => t,
                None => tensor::value_to_tensor(yv, None)?,
            };
            let mut ds = build_supervised(xt, yt, task, feature_names, target_name)?;
            ds.source = "arrays".to_string();
            Ok(ds)
        }
    }
}

/// `Dataset.from_text(path, seq_len=32, stride=seq_len, lowercase=False, vocab=None)`:
/// character-level next-token windows.  `x` is `[n, seq_len]` int64 token ids
/// and `y` is the same window shifted left by one (`[n, seq_len]`), suitable
/// for `embedding -> TransformerBlock -> Linear -> CrossEntropy()` training.
fn dataset_from_text(args: &[Value], kwargs: &[(String, Value)]) -> Result<Dataset, NyxError> {
    let fname = "Dataset.from_text";
    reject_unknown(kwargs, &["seq_len", "stride", "lowercase", "vocab"], fname)?;
    let path = as_string(
        opt_arg(args, kwargs, 0, "path").ok_or_else(|| {
            NyxError::type_error(format!("{}() missing required argument: 'path'", fname))
        })?,
        "path",
    )?;
    let seq_len = match kwarg(kwargs, "seq_len") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "seq_len")?,
        _ => 32,
    };
    if seq_len == 0 {
        return Err(NyxError::value_error("from_text(): seq_len must be > 0"));
    }
    let stride = match kwarg(kwargs, "stride") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "stride")?,
        _ => seq_len,
    };
    if stride == 0 {
        return Err(NyxError::value_error("from_text(): stride must be > 0"));
    }
    let lowercase = match kwarg(kwargs, "lowercase") {
        Some(v) if !matches!(v, Value::None) => super::super::as_bool(v, "lowercase")?,
        _ => false,
    };
    let raw = std::fs::read_to_string(&path).map_err(|e| {
        NyxError::new(
            "OSError",
            format!("{}() cannot read '{}': {}", fname, path, e),
        )
    })?;
    let text = if lowercase { raw.to_lowercase() } else { raw };
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= seq_len {
        return Err(NyxError::value_error(format!(
            "from_text(): '{}' has {} characters; need more than seq_len={} to build one \
             next-token window",
            path,
            chars.len(),
            seq_len
        )));
    }
    let vocab: Vec<char> = match kwarg(kwargs, "vocab") {
        None | Some(Value::None) => {
            let mut set = BTreeSet::new();
            for &c in &chars {
                set.insert(c);
            }
            set.into_iter().collect()
        }
        Some(Value::Str(s)) => {
            let mut out = Vec::new();
            for c in s.chars() {
                if !out.contains(&c) {
                    out.push(c);
                }
            }
            out
        }
        Some(v @ (Value::List(_) | Value::Tuple(_))) => {
            let items = value_to_string_list(v, "vocab")?;
            let mut out = Vec::new();
            for item in items {
                let mut it = item.chars();
                let c = match (it.next(), it.next()) {
                    (Some(c), None) => c,
                    _ => {
                        return Err(NyxError::value_error(format!(
                            "from_text(): vocab entries must be single characters, got '{}'",
                            item
                        )))
                    }
                };
                if !out.contains(&c) {
                    out.push(c);
                }
            }
            out
        }
        Some(other) => {
            return Err(NyxError::type_error(format!(
                "from_text(): vocab must be a string or a list of single-character strings, \
                 got '{}'",
                other.type_name()
            )))
        }
    };
    if vocab.is_empty() {
        return Err(NyxError::value_error("from_text(): vocabulary is empty"));
    }
    let mut index: HashMap<char, i64> = HashMap::new();
    for (i, &c) in vocab.iter().enumerate() {
        index.insert(c, i as i64);
    }
    let mut ids: Vec<i64> = Vec::with_capacity(chars.len());
    for &c in &chars {
        match index.get(&c) {
            Some(&id) => ids.push(id),
            None => {
                return Err(NyxError::value_error(format!(
                    "from_text(): character {:?} is not in the supplied vocabulary",
                    c
                )))
            }
        }
    }
    let mut xs: Vec<i64> = Vec::new();
    let mut ys: Vec<i64> = Vec::new();
    let mut s = 0usize;
    while s + seq_len < ids.len() {
        xs.extend_from_slice(&ids[s..s + seq_len]);
        ys.extend_from_slice(&ids[s + 1..s + seq_len + 1]);
        s += stride;
    }
    let n = xs.len() / seq_len;
    let x = Tensor::from_slice_i64(&[n, seq_len], &xs).map_err(terr)?;
    let y = Tensor::from_slice_i64(&[n, seq_len], &ys).map_err(terr)?;
    let ds = Dataset {
        x,
        y: Some(y),
        regression: false,
        feature_names: Vec::new(),
        target_name: None,
        classes: Some(vocab.iter().map(|c| c.to_string()).collect()),
        mean: None,
        std: None,
        source: format!("text:{}", path),
    };
    ds.validate()?;
    Ok(ds)
}

/// `Dataset.from_images(root, width=8, height=8, grayscale=True, normalize=False,
/// max_per_class=None)`: image-folder classification dataset.  Each immediate
/// subdirectory of `root` is one class containing PNG/BMP/PPM images.  `x` is
/// float32 `[n, C, height, width]` in `[0, 1]` (or `[-1, 1]` when
/// `normalize=True`) and `y` is int64 `[n]` class indices.
fn dataset_from_images(args: &[Value], kwargs: &[(String, Value)]) -> Result<Dataset, NyxError> {
    let fname = "Dataset.from_images";
    reject_unknown(
        kwargs,
        &["width", "height", "grayscale", "normalize", "max_per_class"],
        fname,
    )?;
    let root_v = opt_arg(args, kwargs, 0, "root")
        .or_else(|| kwarg(kwargs, "path"))
        .ok_or_else(|| {
            NyxError::type_error(format!("{}() missing required argument: 'root'", fname))
        })?;
    let root_s = as_string(root_v, "root")?;
    let width = match kwarg(kwargs, "width") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "width")?,
        _ => 8,
    };
    let height = match kwarg(kwargs, "height") {
        Some(v) if !matches!(v, Value::None) => as_usize(v, "height")?,
        _ => 8,
    };
    if width == 0 || height == 0 {
        return Err(NyxError::value_error(
            "from_images(): width and height must be > 0",
        ));
    }
    if width > 1024 || height > 1024 {
        return Err(NyxError::value_error(
            "from_images(): width/height are capped at 1024",
        ));
    }
    let grayscale = match kwarg(kwargs, "grayscale") {
        Some(v) if !matches!(v, Value::None) => super::super::as_bool(v, "grayscale")?,
        _ => true,
    };
    let normalize = match kwarg(kwargs, "normalize") {
        Some(v) if !matches!(v, Value::None) => super::super::as_bool(v, "normalize")?,
        _ => false,
    };
    let max_per_class = match kwarg(kwargs, "max_per_class") {
        Some(v) if !matches!(v, Value::None) => {
            let m = as_usize(v, "max_per_class")?;
            if m == 0 {
                return Err(NyxError::value_error(
                    "from_images(): max_per_class must be > 0",
                ));
            }
            Some(m)
        }
        _ => None,
    };
    let root = Path::new(&root_s);
    if !root.is_dir() {
        return Err(NyxError::new(
            "OSError",
            format!("{}() directory not found: '{}'", fname, root_s),
        ));
    }
    let mut class_dirs: Vec<(String, std::path::PathBuf)> = Vec::new();
    let rd = std::fs::read_dir(root).map_err(|e| {
        NyxError::new(
            "OSError",
            format!("{}() cannot read '{}': {}", fname, root_s, e),
        )
    })?;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = entry.file_name().to_string_lossy().to_string();
            class_dirs.push((name, p));
        }
    }
    class_dirs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut class_names: Vec<String> = Vec::new();
    let mut images: Vec<Tensor> = Vec::new();
    let mut labels: Vec<i64> = Vec::new();
    for (name, dir) in class_dirs {
        let mut files: Vec<std::path::PathBuf> = Vec::new();
        let entries = std::fs::read_dir(&dir).map_err(|e| {
            NyxError::new(
                "OSError",
                format!("from_images(): cannot read '{}': {}", dir.display(), e),
            )
        })?;
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "png" | "bmp" | "ppm") {
                files.push(p);
            }
        }
        files.sort();
        if let Some(m) = max_per_class {
            files.truncate(m);
        }
        if files.is_empty() {
            continue;
        }
        let label = class_names.len() as i64;
        for file in files {
            let img = nyx_media::Image::decode_file(&file).map_err(|e| {
                NyxError::value_error(format!(
                    "from_images(): cannot decode '{}': {}",
                    file.display(),
                    e
                ))
            })?;
            let mut img = if grayscale {
                img.to_grayscale()
            } else {
                img.to_rgb()
            };
            if img.width() != width || img.height() != height {
                img = img.resize_bilinear(width, height).map_err(|e| {
                    NyxError::value_error(format!(
                        "from_images(): cannot resize '{}': {}",
                        file.display(),
                        e
                    ))
                })?;
            }
            let t = if normalize {
                let c = img.channels() as usize;
                let half = vec![0.5f32; c];
                img.to_tensor_normalized(&half, &half)
            } else {
                img.to_tensor()
            }
            .map_err(|e| NyxError::value_error(format!("from_images(): {}", e)))?;
            images.push(t);
            labels.push(label);
        }
        class_names.push(name);
    }
    if images.is_empty() {
        return Err(NyxError::value_error(format!(
            "from_images(): no PNG/BMP/PPM images found under class subdirectories of '{}'; \
             expected layout root/<class>/*.png",
            root_s
        )));
    }
    let n = images.len();
    let x = nyx_tensor::stack(&images, 0).map_err(terr)?;
    let y = Tensor::from_slice_i64(&[n], &labels).map_err(terr)?;
    let ds = Dataset {
        x,
        y: Some(y),
        regression: false,
        feature_names: Vec::new(),
        target_name: None,
        classes: Some(class_names),
        mean: None,
        std: None,
        source: format!("images:{}", root_s),
    };
    ds.validate()?;
    Ok(ds)
}

pub fn static_dataset(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Option<Value>, NyxError> {
    let fname = format!("Dataset.{}", name);
    if name == "from_text" {
        return Ok(Some(wrap_dataset(dataset_from_text(args, kwargs)?)));
    }
    if name == "from_images" {
        return Ok(Some(wrap_dataset(dataset_from_images(args, kwargs)?)));
    }
    let res = match name {
        "from_csv" | "from_json" | "from_jsonl" => {
            reject_unknown(kwargs, &["target", "features", "task", "normalize"], &fname)?;
            let path = as_string(
                opt_arg(args, kwargs, 0, "path").ok_or_else(|| {
                    NyxError::type_error(format!("{}() missing required argument: 'path'", fname))
                })?,
                "path",
            )?;
            let target = opt_arg(args, kwargs, 1, "target").cloned();
            let features = kwarg(kwargs, "features").cloned();
            let task = kwarg(kwargs, "task").cloned();
            let normalize = match kwarg(kwargs, "normalize") {
                Some(v) if !matches!(v, Value::None) => super::super::as_bool(v, "normalize")?,
                _ => false,
            };
            let p = Path::new(&path);
            if !p.exists() {
                return Err(NyxError::new(
                    "OSError",
                    format!("{}() file not found: '{}'", fname, path),
                ));
            }
            let text = std::fs::read_to_string(p)
                .map_err(|e| NyxError::new("OSError", format!("cannot read '{}': {}", path, e)))?;
            let table = match name {
                "from_csv" => {
                    let lower = path.to_ascii_lowercase();
                    if lower.ends_with(".json")
                        || lower.ends_with(".jsonl")
                        || lower.ends_with(".ndjson")
                    {
                        return Err(NyxError::value_error(format!(
                            "from_csv() expects a CSV file, got '{}'; use from_json()/from_jsonl()",
                            path
                        )));
                    }
                    nyx_data::read_csv(&text).map_err(derr)?
                }
                "from_json" => {
                    if is_table_json(&text) {
                        table_from_json_array(&text)?
                    } else {
                        table_from_jsonl_text(&text)?
                    }
                }
                _ => table_from_jsonl_text(&text)?,
            };
            let ds = dataset_from_table(
                &table,
                target.as_ref(),
                features.as_ref(),
                task.as_ref(),
                normalize,
                &format!("{}:{}", name.trim_start_matches("from_"), path),
            )?;
            Ok(Some(wrap_dataset(ds)))
        }
        "from_arrays" | "from_tensor" => {
            reject_unknown(kwargs, &["task", "feature_names", "target_name"], &fname)?;
            let x = opt_arg(args, kwargs, 0, "x").ok_or_else(|| {
                NyxError::type_error(format!("{}() missing required argument: 'x'", fname))
            })?;
            let y = opt_arg(args, kwargs, 1, "y");
            let task = kwarg(kwargs, "task");
            let ds = arrays_from_values(x, y, task, kwargs)?;
            Ok(Some(wrap_dataset(ds)))
        }
        _ => Ok(None),
    }?;
    Ok(res)
}

pub fn construct_dataset(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    // `Dataset()` is rejected with guidance; `Dataset(x)` / `Dataset(x, y)` acts
    // like `from_arrays`.
    if args.is_empty() && kwargs.is_empty() {
        return Err(NyxError::type_error(
            "Dataset() needs data; use Dataset.from_csv(), Dataset.from_json(), \
             Dataset.from_arrays() or Dataset.from_tensor()",
        ));
    }
    let allowed = ["x", "y", "task", "feature_names", "target_name"];
    reject_unknown(kwargs, &allowed, "Dataset")?;
    let x = opt_arg(args, kwargs, 0, "x")
        .ok_or_else(|| NyxError::type_error("Dataset() missing required argument: 'x'"))?;
    let y = opt_arg(args, kwargs, 1, "y");
    let ds = arrays_from_values(x, y, kwarg(kwargs, "task"), kwargs)?;
    Ok(wrap_dataset(ds))
}

pub fn dataset_attr(ds: &Dataset, name: &str) -> Option<Value> {
    Some(match name {
        "n" | "num_samples" | "__len__value" => Value::Int(ds.n() as i64),
        "num_features" => Value::Int(match ds.x.ndim() {
            0 => 0,
            1 => 1,
            2 => ds.x.shape()[1] as i64,
            _ => ds.x.shape()[1] as i64,
        }),
        "task" => Value::str(ds.task_name()),
        "features" | "feature_names" => {
            if ds.feature_names.is_empty() {
                Value::None
            } else {
                Value::list(ds.feature_names.iter().map(|s| Value::str(s)).collect())
            }
        }
        "target" | "target_name" => match &ds.target_name {
            Some(t) => Value::str(t),
            None => Value::None,
        },
        "classes" | "class_names" | "vocab" => match &ds.classes {
            Some(c) => Value::list(c.iter().map(|s| Value::str(s)).collect()),
            None => Value::None,
        },
        "x" => wrap_tensor(ds.x.clone()),
        "y" => match &ds.y {
            Some(y) => wrap_tensor(y.clone()),
            None => Value::None,
        },
        "x_shape" | "shape" => {
            Value::tuple(ds.x.shape().iter().map(|&d| Value::Int(d as i64)).collect())
        }
        "y_shape" => match &ds.y {
            Some(y) => Value::tuple(y.shape().iter().map(|&d| Value::Int(d as i64)).collect()),
            None => Value::None,
        },
        "normalized" => Value::Bool(ds.mean.is_some()),
        "mean" => match &ds.mean {
            Some(m) => Value::list(m.iter().map(|&v| Value::Float(v)).collect()),
            None => Value::None,
        },
        "std" => match &ds.std {
            Some(s) => Value::list(s.iter().map(|&v| Value::Float(v)).collect()),
            None => Value::None,
        },
        "source" => Value::str(&ds.source),
        _ => return None,
    })
}

pub fn dataset_get_attr(value: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    let rc = dataset_rc(value)?;
    let ds = rc.ds.borrow();
    if let Some(v) = dataset_attr(&ds, name) {
        return Some(Ok(v));
    }
    if matches!(
        name,
        "__repr__"
            | "__str__"
            | "__len__"
            | "split"
            | "train_test_split"
            | "shuffle"
            | "normalize"
            | "batch"
            | "batches"
            | "take"
            | "head"
            | "tail"
            | "to_dict"
    ) {
        return Some(Ok(method_value(value, name)));
    }
    None
}

pub fn dataset_method(
    name: &str,
    ds: &Dataset,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "Dataset(n={}, task={}, x_shape={:?}, features={}{})",
            ds.n(),
            ds.task_name(),
            ds.x.shape(),
            ds.feature_names.len(),
            ds.target_name
                .as_ref()
                .map(|t| format!(", target={}", t))
                .unwrap_or_default()
        ))),
        "__len__" => Ok(Value::Int(ds.n() as i64)),
        "split" | "train_test_split" => {
            let frac_v = opt_arg(args, kwargs, 0, "validation_split");
            let frac = match frac_v {
                Some(v) if !matches!(v, Value::None) => opt_finite(v, "validation_split")?,
                _ => 0.2,
            };
            let shuffle = match kwarg(kwargs, "shuffle") {
                Some(v) if !matches!(v, Value::None) => super::super::as_bool(v, "shuffle")?,
                _ => true,
            };
            let seed = match kwarg(kwargs, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => 42,
            };
            let (train, val) = ds.split_with(frac, shuffle, seed)?;
            Ok(Value::tuple(vec![wrap_dataset(train), wrap_dataset(val)]))
        }
        "shuffle" => {
            let seed = match opt_arg(args, kwargs, 0, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => 0,
            };
            Ok(wrap_dataset(ds.shuffle_with(seed)?))
        }
        "normalize" => Ok(wrap_dataset(ds.normalized()?)),
        "take" => {
            let idx_v = opt_arg(args, kwargs, 0, "indices").ok_or_else(|| {
                NyxError::type_error("take() missing required argument: 'indices'")
            })?;
            let idx = super::super::value_to_usize_list(idx_v, "indices")?;
            Ok(wrap_dataset(ds.gather(&idx)?))
        }
        "head" => {
            let n = match opt_arg(args, kwargs, 0, "n") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "n")?,
                _ => 5,
            };
            let n = n.min(ds.n());
            let idx: Vec<usize> = (0..n).collect();
            Ok(wrap_dataset(ds.gather(&idx)?))
        }
        "tail" => {
            let n = match opt_arg(args, kwargs, 0, "n") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "n")?,
                _ => 5,
            };
            let n = n.min(ds.n());
            let idx: Vec<usize> = (ds.n() - n..ds.n()).collect();
            Ok(wrap_dataset(ds.gather(&idx)?))
        }
        "batch" | "batches" => {
            let bs = match opt_arg(args, kwargs, 0, "batch_size") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "batch_size")?,
                _ => 32,
            };
            if bs == 0 {
                return Err(NyxError::value_error("batch_size must be > 0"));
            }
            let shuffle = match kwarg(kwargs, "shuffle") {
                Some(v) if !matches!(v, Value::None) => super::super::as_bool(v, "shuffle")?,
                _ => false,
            };
            let seed = match kwarg(kwargs, "seed") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "seed")? as u64,
                _ => 0,
            };
            let drop_last = match kwarg(kwargs, "drop_last") {
                Some(v) if !matches!(v, Value::None) => super::super::as_bool(v, "drop_last")?,
                _ => false,
            };
            let n = ds.n();
            let mut order: Vec<usize> = (0..n).collect();
            if shuffle {
                let mut state = seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0xA076_1D64_78BD_642F);
                let mut next = || {
                    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^ (z >> 31)
                };
                for i in (1..n).rev() {
                    let j = (next() % (i as u64 + 1)) as usize;
                    order.swap(i, j);
                }
            }
            let mut out = Vec::new();
            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                if drop_last && end - start < bs {
                    break;
                }
                let idx = &order[start..end];
                let xb = ds.x_batch(idx)?;
                let yb = ds.y_batch(idx)?;
                let xv = wrap_tensor(xb);
                let pair = match yb {
                    Some(t) => Value::tuple(vec![xv, wrap_tensor(t)]),
                    None => Value::tuple(vec![xv, Value::None]),
                };
                out.push(pair);
                start = end;
            }
            Ok(Value::list(out))
        }
        "to_dict" => Ok(ds.to_dict()),
        other => Err(NyxError::attribute_error(format!(
            "Dataset has no method '{}'",
            other
        ))),
    }
}

/// Unsupervised dataset from a tensor / Var / nested list (used by `predict`).
pub fn unsupervised_from_value(v: &Value) -> Result<Dataset, NyxError> {
    let xt = match tensor::as_tensor(v) {
        Some(t) => t,
        None => tensor::value_to_tensor(v, Some(DType::F32))?,
    };
    let xt = if xt.dtype() == DType::F32 || xt.dtype() == DType::I64 {
        xt
    } else if xt.dtype().is_float() {
        xt.cast(DType::F32)
    } else if xt.dtype().is_int() {
        xt.cast(DType::I64)
    } else {
        return Err(NyxError::type_error(format!(
            "feature dtype {} is not supported (use float32 or int64)",
            xt.dtype().name()
        )));
    };
    let x = prepare_x(xt)?;
    let ds = Dataset {
        x,
        y: None,
        regression: false,
        feature_names: Vec::new(),
        target_name: None,
        classes: None,
        mean: None,
        std: None,
        source: "tensor".to_string(),
    };
    ds.validate()?;
    Ok(ds)
}
