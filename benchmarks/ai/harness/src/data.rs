//! Columnar data-processing benchmarks (`nyx_data`): CSV parse, filter,
//! group-by aggregation, multi-key sort and inner hash join on the same
//! deterministic 200,000-row / 7-column CSV table used by the Python/pandas
//! reference.

use std::time::Instant;

use nyx_data::{
    read_csv, Agg, AggOp, CmpOp, Column, JoinType, SortOrder, Table, Value,
};
use nyx_json::Json;

use crate::common::*;

const CSV_ROWS: usize = 200_000;
const CSV_HEADER: &str = "id,cat,region,amount,qty,active,note";
const CSV_SCHEMA: &str = "int,str,str,float,int,bool,str";
const JOIN_ROWS: usize = 20_000;
const JOIN_SCHEMA: &str = "int,str,str,float,int,bool,str,str,float";
const GROUP_SCHEMA: &str = "str,float,int,int";

/// Deterministic 200,000-row CSV text shared byte-for-byte with
/// `benchmarks/ai/python_baseline.py`.  The generator is committed as code
/// only (no large fixture): 7 columns, `amount` with two decimal digits.
fn build_csv() -> String {
    let mut csv = String::with_capacity(CSV_ROWS * 42 + 64);
    csv.push_str(CSV_HEADER);
    csv.push('\n');
    for i in 0..CSV_ROWS {
        let k = (i * 7919) % 100_000;
        let region = ["north", "south", "east", "west"][(i * 7) % 4];
        csv.push_str(&format!(
            "{},cat_{},{},{}.{:02},{},{},item-{}\n",
            i,
            i % 8,
            region,
            k / 100,
            k % 100,
            (i * 13) % 50 + 1,
            if i % 3 != 0 { "true" } else { "false" },
            i % 97
        ));
    }
    csv
}

/// Description of the side lookup table used by the inner join.
fn lookup_table() -> Result<Table, String> {
    Table::from_columns(vec![
        ("id", Column::from_ints(0..JOIN_ROWS as i64)),
        (
            "bucket",
            Column::from_strs((0..JOIN_ROWS).map(|k| format!("b_{}", k % 10))),
        ),
        (
            "weight",
            Column::from_floats((0..JOIN_ROWS).map(|k| ((k * 37) % 1000) as f64 / 10.0)),
        ),
    ])
    .map_err(|e| e.to_string())
}

/// FNV-1a 64-bit hash as 16 lowercase hex digits.
fn fnv1a_hex(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{:016x}", h)
}

/// Order-insensitive table fingerprint shared with the Python baseline:
/// row-major sum of per-cell contributions (null=0, int/float=numeric value,
/// bool=1/0, string=sum of UTF-8 bytes).  `numel = rows * cols`.
fn table_fingerprint(t: &Table) -> Fingerprint {
    let rows = t.num_rows();
    let cols = t.num_columns();
    let mut first = 0.0f64;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut seen = false;
    for r in 0..rows {
        for c in 0..cols {
            let v = t.column_at(c).fingerprint_value(r);
            if !seen {
                first = v;
                seen = true;
            }
            sum += v;
            abs_sum += v.abs();
        }
    }
    Fingerprint {
        numel: rows * cols,
        first,
        sum,
        abs_sum,
    }
}

fn id_values(t: &Table, start: usize, count: usize) -> Result<Vec<Json>, String> {
    let mut out = Vec::with_capacity(count);
    let end = (start + count).min(t.num_rows());
    for r in start..end {
        match t.get(r, "id").map_err(|e| e.to_string())? {
            Value::Int(i) => out.push(Json::int(i)),
            other => return Err(format!("expected int id, got {:?}", other)),
        }
    }
    Ok(out)
}

fn ids_extra(prefix: &str, ids: &[Json]) -> (String, Json) {
    (prefix.to_string(), Json::Array(ids.to_vec()))
}

fn shape_extra(t: &Table) -> Vec<(String, Json)> {
    vec![
        ("rows".to_string(), Json::int(CSV_ROWS as i64)),
        ("cols".to_string(), Json::int(7)),
        ("out_rows".to_string(), Json::int(t.num_rows() as i64)),
        ("out_cols".to_string(), Json::int(t.num_columns() as i64)),
        ("column_types".to_string(), Json::str(t.schema_string())),
    ]
}

fn push_row(
    rows: &mut Vec<BenchRow>,
    name: &str,
    shape: &str,
    dtype: &str,
    warmup: usize,
    timing: Timing,
    fingerprint: Fingerprint,
    mut extra: Vec<(String, Json)>,
    notes: &str,
) {
    extra.push(timing.as_extra());
    let per_iter_ms = timing.median_ms;
    let rate = CSV_ROWS as f64 * 1000.0 / per_iter_ms;
    let row = BenchRow {
        name: name.to_string(),
        category: "data_processing".to_string(),
        shape: shape.to_string(),
        dtype: dtype.to_string(),
        warmup,
        iters: timing.raw_ms.len(),
        total_ms: timing.total_ms,
        per_iter_ms,
        rate,
        rate_unit: "rows/s".to_string(),
        flops_per_iter: None,
        fingerprint: Some(fingerprint),
        extra,
        notes: notes.to_string(),
    };
    println!(
        "{:<40} {:>9.3} ms  {:>12.1} rows/s",
        row.name, row.per_iter_ms, row.rate
    );
    rows.push(row);
}

pub fn run_data() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();
    let csv = build_csv();
    let csv_bytes = csv.len();
    let csv_fnv1a = fnv1a_hex(csv.as_bytes());

    // Parse once up-front: validates shape/schema and feeds every operation.
    let prepared = Instant::now();
    let base = read_csv(&csv).map_err(|e| e.to_string())?;
    let prepare_ms = prepared.elapsed().as_secs_f64() * 1000.0;
    if base.num_rows() != CSV_ROWS || base.num_columns() != 7 {
        return Err(format!(
            "data.csv fixture shape changed: {}x{}",
            base.num_rows(),
            base.num_columns()
        ));
    }
    if base.schema_string() != CSV_SCHEMA {
        return Err(format!(
            "CSV schema inference changed: {}",
            base.schema_string()
        ));
    }
    if base.column("amount").map_err(|e| e.to_string())?.null_count() != 0 {
        return Err("amount column unexpectedly contains nulls".to_string());
    }
    println!(
        "data fixture: {} rows x 7 cols, {} CSV bytes, fnv1a={}, parse={:.2} ms",
        base.num_rows(),
        csv_bytes,
        csv_fnv1a,
        prepare_ms
    );

    // 1. CSV parse: 200,000 rows -> typed columnar table.
    {
        let parsed = read_csv(&csv).map_err(|e| e.to_string())?;
        let fp = table_fingerprint(&parsed);
        let (warmup, iters) = (1usize, 30usize);
        let timing = time_reps(warmup, iters, || {
            let t = read_csv(std::hint::black_box(&csv)).expect("read_csv");
            std::hint::black_box(t);
        });
        let mut extra = shape_extra(&parsed);
        extra.push(("csv_bytes".to_string(), Json::int(csv_bytes as i64)));
        extra.push(("csv_fnv1a".to_string(), Json::str(&csv_fnv1a)));
        extra.push(ids_extra(
            "head_ids",
            &id_values(&parsed, 0, 8)?,
        ));
        extra.push(ids_extra(
            "tail_ids",
            &id_values(&parsed, CSV_ROWS - 8, 8)?,
        ));
        push_row(
            &mut rows,
            "data.csv.read_200k_rows",
            "200,000 rows x 7 cols CSV -> typed columnar table",
            "int,str,str,float,int,bool,str",
            warmup,
            timing,
            fp,
            extra,
            "nyx_data::read_csv: RFC 4180 two-pass parser (type inference + typed build), arena-backed strings, single-threaded; fingerprint over all 1,400,000 cells",
        );
    }

    // 2. Filter: amount > 500.0 AND active == true (output preserves row order).
    {
        let preds = [
            ("amount", CmpOp::Gt, Value::Float(500.0)),
            ("active", CmpOp::Eq, Value::Bool(true)),
        ];
        let filtered = base
            .filter_all(&preds)
            .map_err(|e| e.to_string())?;
        // Independent reference count and first/last matching ids.
        let mut expected_count = 0usize;
        let mut expected_first = None;
        let mut expected_last = None;
        for i in 0..CSV_ROWS {
            let k = (i * 7919) % 100_000;
            if (k as f64) / 100.0 > 500.0 && i % 3 != 0 {
                expected_count += 1;
                if expected_first.is_none() {
                    expected_first = Some(i as i64);
                }
                expected_last = Some(i as i64);
            }
        }
        if filtered.num_rows() != expected_count {
            return Err(format!(
                "filter row count mismatch: got {}, expected {}",
                filtered.num_rows(),
                expected_count
            ));
        }
        if filtered.schema_string() != CSV_SCHEMA {
            return Err("filter changed schema".to_string());
        }
        if filtered.num_rows() > 0 {
            match filtered.get(0, "id").map_err(|e| e.to_string())? {
                Value::Int(v) if Some(v) == expected_first => {}
                other => return Err(format!("filter first id mismatch: {:?}", other)),
            }
            match filtered
                .get(filtered.num_rows() - 1, "id")
                .map_err(|e| e.to_string())?
            {
                Value::Int(v) if Some(v) == expected_last => {}
                other => return Err(format!("filter last id mismatch: {:?}", other)),
            }
        }
        let fp = table_fingerprint(&filtered);
        let (warmup, iters) = (2usize, 30usize);
        let timing = time_reps(warmup, iters, || {
            let f = base
                .filter_all(std::hint::black_box(&preds))
                .expect("filter_all");
            std::hint::black_box(f);
        });
        let mut extra = shape_extra(&filtered);
        extra.push(ids_extra("head_ids", &id_values(&filtered, 0, 8)?));
        extra.push(ids_extra(
            "tail_ids",
            &id_values(&filtered, filtered.num_rows().saturating_sub(8), 8)?,
        ));
        push_row(
            &mut rows,
            "data.filter_200k_rows",
            "200,000 rows -> amount > 500.0 AND active == true (preserves row order)",
            "int,str,str,float,int,bool,str",
            warmup,
            timing,
            fp,
            extra,
            "nyx_data::Table::filter_all with two predicates: SIMD-friendly typed column masks, nulls never match, output rows copied in input order",
        );
    }

    // 3. Group-by cat: sum(amount), sum(qty), count(note).
    {
        let aggs = [
            Agg::new("amount", AggOp::Sum),
            Agg::new("qty", AggOp::Sum),
            Agg::new("note", AggOp::Count),
        ];
        let grouped = base
            .group_by(&["cat"], &aggs)
            .map_err(|e| e.to_string())?;
        if grouped.num_rows() != 8 || grouped.schema_string() != GROUP_SCHEMA {
            return Err(format!(
                "group_by shape/schema changed: {}x{} {}",
                grouped.num_rows(),
                grouped.num_columns(),
                grouped.schema_string()
            ));
        }
        let mut total_amount = 0.0f64;
        let mut total_qty = 0i64;
        for r in 0..8 {
            if grouped.get(r, "cat").map_err(|e| e.to_string())? != Value::Str(format!("cat_{}", r)) {
                return Err("group keys are not sorted cat_0..cat_7".to_string());
            }
            match grouped.get(r, "sum_amount").map_err(|e| e.to_string())? {
                Value::Float(x) => total_amount += x,
                other => return Err(format!("sum_amount not float: {:?}", other)),
            }
            match grouped.get(r, "sum_qty").map_err(|e| e.to_string())? {
                Value::Int(x) => total_qty += x,
                other => return Err(format!("sum_qty not int: {:?}", other)),
            }
            if grouped.get(r, "count_note").map_err(|e| e.to_string())? != Value::Int((CSV_ROWS / 8) as i64) {
                return Err("count_note per group mismatch".to_string());
            }
        }
        let direct_amount: f64 = (0..CSV_ROWS)
            .map(|i| ((i * 7919) % 100_000) as f64 / 100.0)
            .sum();
        let direct_qty: i64 = (0..CSV_ROWS)
            .map(|i| (((i * 13) % 50) + 1) as i64)
            .sum();
        if (total_amount - direct_amount).abs() > 1e-6 * direct_amount.abs() {
            return Err(format!(
                "group amount total mismatch: {} vs {}",
                total_amount, direct_amount
            ));
        }
        if total_qty != direct_qty {
            return Err(format!(
                "group qty total mismatch: {} vs {}",
                total_qty, direct_qty
            ));
        }
        let fp = table_fingerprint(&grouped);
        let (warmup, iters) = (2usize, 30usize);
        let timing = time_reps(warmup, iters, || {
            let g = base
                .group_by(&["cat"], std::hint::black_box(&aggs))
                .expect("group_by");
            std::hint::black_box(g);
        });
        let extra = shape_extra(&grouped);
        push_row(
            &mut rows,
            "data.group_sum_200k_rows",
            "200,000 rows, 8 groups by cat -> sum(amount), sum(qty), count(note)",
            "str,float,int,int",
            warmup,
            timing,
            fp,
            extra,
            "nyx_data::Table::group_by: hash aggregation with splitmix64 mixing over the string arena, outputs sorted ascending by group key (cat_0..cat_7), single-threaded",
        );
    }

    // 4. Sort: amount descending, id ascending (stable, nulls last).
    {
        let keys = [
            ("amount", SortOrder::Descending),
            ("id", SortOrder::Ascending),
        ];
        let sorted = base.sort_by(&keys).map_err(|e| e.to_string())?;
        if sorted.num_rows() != CSV_ROWS || sorted.schema_string() != CSV_SCHEMA {
            return Err("sort shape/schema changed".to_string());
        }
        // Reference order: (amount desc, id asc).  amount is k/100 with k
        // unique per i in the first 100,000 rows, so ties are exact.
        let mut ref_ids: Vec<u32> = (0..CSV_ROWS as u32).collect();
        ref_ids.sort_unstable_by(|&a, &b| {
            let ka = ((a as usize) * 7919) % 100_000;
            let kb = ((b as usize) * 7919) % 100_000;
            kb.cmp(&ka).then(a.cmp(&b))
        });
        for r in 0..CSV_ROWS {
            match sorted.get(r, "id").map_err(|e| e.to_string())? {
                Value::Int(v) if v == ref_ids[r] as i64 => {}
                other => {
                    return Err(format!(
                        "sort order mismatch at row {}: got {:?}, expected {}",
                        r, other, ref_ids[r]
                    ))
                }
            }
        }
        let fp = table_fingerprint(&sorted);
        let (warmup, iters) = (2usize, 30usize);
        let timing = time_reps(warmup, iters, || {
            let s = base
                .sort_by(std::hint::black_box(&keys))
                .expect("sort_by");
            std::hint::black_box(s);
        });
        let mut extra = shape_extra(&sorted);
        extra.push(ids_extra("head_ids", &id_values(&sorted, 0, 8)?));
        extra.push(ids_extra(
            "tail_ids",
            &id_values(&sorted, CSV_ROWS - 8, 8)?,
        ));
        push_row(
            &mut rows,
            "data.sort_200k_rows",
            "200,000 rows sorted by amount DESC, id ASC (ties broken by id)",
            "int,str,str,float,int,bool,str",
            warmup,
            timing,
            fp,
            extra,
            "nyx_data::Table::sort_by: multi-key row-index sort with precomputed key order (nulls last, stable), then one gather into columnar output; single-threaded",
        );
    }

    // 5. Inner hash join: 200,000-row table joined with 20,000-row lookup on id.
    {
        let right = lookup_table()?;
        let joined = base
            .join(&right, &["id"], JoinType::Inner)
            .map_err(|e| e.to_string())?;
        if joined.num_rows() != JOIN_ROWS
            || joined.num_columns() != 9
            || joined.schema_string() != JOIN_SCHEMA
        {
            return Err(format!(
                "join shape/schema changed: {}x{} {}",
                joined.num_rows(),
                joined.num_columns(),
                joined.schema_string()
            ));
        }
        let expected_names = [
            "id", "cat", "region", "amount", "qty", "active", "note", "bucket", "weight",
        ];
        if joined.column_names() != expected_names {
            return Err(format!(
                "join column order changed: {:?}",
                joined.column_names()
            ));
        }
        for r in 0..JOIN_ROWS {
            if joined.get(r, "id").map_err(|e| e.to_string())? != Value::Int(r as i64) {
                return Err(format!("join output order mismatch at row {}", r));
            }
            match joined.get(r, "bucket").map_err(|e| e.to_string())? {
                Value::Str(s) if s == format!("b_{}", r % 10) => {}
                other => return Err(format!("join bucket mismatch at row {}: {:?}", r, other)),
            }
            match joined.get(r, "weight").map_err(|e| e.to_string())? {
                Value::Float(w) if w == ((r * 37) % 1000) as f64 / 10.0 => {}
                other => return Err(format!("join weight mismatch at row {}: {:?}", r, other)),
            }
        }
        let fp = table_fingerprint(&joined);
        let (warmup, iters) = (2usize, 30usize);
        let timing = time_reps(warmup, iters, || {
            let j = base
                .join(std::hint::black_box(&right), &["id"], JoinType::Inner)
                .expect("join");
            std::hint::black_box(j);
        });
        let mut extra = shape_extra(&joined);
        extra.push(ids_extra("head_ids", &id_values(&joined, 0, 8)?));
        extra.push(ids_extra(
            "tail_ids",
            &id_values(&joined, JOIN_ROWS - 8, 8)?,
        ));
        push_row(
            &mut rows,
            "data.join_inner_200k_20k",
            "200,000-row left table INNER JOIN 20,000-row lookup on id -> 20,000 rows x 9 cols",
            "int,str,str,float,int,bool,str,str,float",
            warmup,
            timing,
            fp,
            extra,
            "nyx_data::Table::join(Inner) on id: build hash table over the small right side, probe the 200,000 left rows in order, gather left + right non-key columns into a columnar output; single-threaded",
        );
    }

    Ok(rows)
}
