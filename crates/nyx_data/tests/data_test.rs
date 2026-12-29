use std::collections::BTreeMap;

use nyx_data::{
    read_csv, read_csv_file, read_jsonl, read_jsonl_file, Agg, AggOp, CmpOp, Column, DataError,
    DataType, JoinType, SortOrder, Table, Value,
};

fn rows_of(t: &Table) -> Vec<Vec<Value>> {
    (0..t.num_rows()).map(|r| t.row(r).unwrap()).collect()
}

fn cell_str(t: &Table, r: usize, c: &str) -> String {
    match t.get(r, c).unwrap() {
        Value::Str(s) => s,
        other => panic!("expected str, got {:?}", other),
    }
}

// ---------------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------------

#[test]
fn csv_type_inference_and_nulls() {
    let csv = "id,amount,flag,name,ratio,mixed,empty\n\
               1,10.5,true,alice,1.0,2,\n\
               2,3.25,false,bob,,3.5,\n\
               3,,true,carol,0,4,\n";
    let t = read_csv(csv).unwrap();
    assert_eq!(t.num_rows(), 3);
    assert_eq!(t.num_columns(), 7);
    assert_eq!(t.schema_string(), "int,float,bool,str,float,float,str");
    assert_eq!(t.get(0, "id").unwrap(), Value::Int(1));
    assert_eq!(t.get(0, "amount").unwrap(), Value::Float(10.5));
    assert_eq!(t.get(0, "flag").unwrap(), Value::Bool(true));
    assert_eq!(t.get(0, "name").unwrap(), Value::Str("alice".to_string()));
    assert_eq!(t.get(0, "ratio").unwrap(), Value::Float(1.0));
    assert_eq!(t.get(1, "ratio").unwrap(), Value::Null);
    assert_eq!(t.get(2, "amount").unwrap(), Value::Null);
    // Mixed int/float column widens to float.
    assert_eq!(t.get(1, "mixed").unwrap(), Value::Float(3.5));
    assert_eq!(t.get(2, "mixed").unwrap(), Value::Float(4.0));
    // All-null column is inferred as Str with null cells.
    assert_eq!(t.column("empty").unwrap().data_type(), DataType::Str);
    assert_eq!(t.column("empty").unwrap().null_count(), 3);
    assert_eq!(t.column("amount").unwrap().null_count(), 1);

    // Quoted numeric/bool text is parsed by value; quoted empty is an empty
    // string, unquoted empty is null.
    let csv2 = "a,b,c,d\n\"12\",\"true\",\"\",x\n\"3.5\",\"false\",plain,\"y\"\n";
    let t2 = read_csv(csv2).unwrap();
    assert_eq!(t2.schema_string(), "float,bool,str,str");
    assert_eq!(t2.get(0, "a").unwrap(), Value::Float(12.0));
    assert_eq!(t2.get(0, "b").unwrap(), Value::Bool(true));
    assert_eq!(t2.get(0, "c").unwrap(), Value::Str(String::new()));
    assert_eq!(t2.get(1, "c").unwrap(), Value::Str("plain".to_string()));

    // Negative and extreme integers, scientific notation, special floats.
    let csv3 = "i,f,g\n-5,1e3,NaN\n9223372036854775807,-2.5E-2,-inf\n-9223372036854775808,0,inf\n";
    let t3 = read_csv(csv3).unwrap();
    assert_eq!(t3.schema_string(), "int,float,float");
    assert_eq!(t3.get(0, "i").unwrap(), Value::Int(-5));
    assert_eq!(t3.get(1, "i").unwrap(), Value::Int(i64::MAX));
    assert_eq!(t3.get(2, "i").unwrap(), Value::Int(i64::MIN));
    assert_eq!(t3.get(0, "f").unwrap(), Value::Float(1000.0));
    assert_eq!(t3.get(1, "f").unwrap(), Value::Float(-0.025));
    match t3.get(0, "g").unwrap() {
        Value::Float(x) => assert!(x.is_nan()),
        other => panic!("expected NaN float, got {:?}", other),
    }
    match t3.get(1, "g").unwrap() {
        Value::Float(x) => assert_eq!(x, f64::NEG_INFINITY),
        other => panic!("expected -inf, got {:?}", other),
    }
    match t3.get(2, "g").unwrap() {
        Value::Float(x) => assert_eq!(x, f64::INFINITY),
        other => panic!("expected inf, got {:?}", other),
    }

    // Integer overflow falls back to Float for the column.
    let t4 = read_csv("x\n1\n99999999999999999999999999\n").unwrap();
    assert_eq!(t4.column("x").unwrap().data_type(), DataType::Float);
    match t4.get(1, "x").unwrap() {
        Value::Float(x) => assert!((x - 1e26).abs() < 1e11),
        other => panic!("expected float, got {:?}", other),
    }

    // Bool mixed with integers becomes Str.
    let t5 = read_csv("x\ntrue\n1\n").unwrap();
    assert_eq!(t5.schema_string(), "str");
    assert_eq!(t5.get(0, "x").unwrap(), Value::Str("true".to_string()));
    assert_eq!(t5.get(1, "x").unwrap(), Value::Str("1".to_string()));
}

#[test]
fn csv_quoting_crlf_bom_edge_cases() {
    // BOM + CRLF + quoted commas/quotes/newlines + blank lines + bare CR.
    let csv = "\u{feff}name,note\r\n\
               \"Smith, John\",\"said \"\"hi\"\"\"\r\n\
               \r\n\
               \"line1\nline2\",plain\r\n\
               plain2,\r\n";
    let t = read_csv(csv).unwrap();
    assert_eq!(t.num_rows(), 3);
    assert_eq!(cell_str(&t, 0, "name"), "Smith, John");
    assert_eq!(cell_str(&t, 0, "note"), "said \"hi\"");
    assert_eq!(cell_str(&t, 1, "name"), "line1\nline2");
    assert_eq!(cell_str(&t, 1, "note"), "plain");
    // last row's second field is unquoted empty -> null, not empty string
    assert_eq!(t.get(2, "note").unwrap(), Value::Null);

    let t_bare_cr = read_csv("a,b\r1,x\r2,y\r").unwrap();
    assert_eq!(t_bare_cr.num_rows(), 2);
    assert_eq!(t_bare_cr.get(1, "b").unwrap(), Value::Str("y".to_string()));

    // Header-only table, no trailing newline, trailing comma at EOF.
    let t_head = read_csv("a,b\n").unwrap();
    assert_eq!(t_head.num_columns(), 2);
    assert_eq!(t_head.num_rows(), 0);
    assert_eq!(t_head.schema_string(), "str,str");
    let t_eof = read_csv("a,b\n1,\n2,3").unwrap();
    assert_eq!(t_eof.num_rows(), 2);
    assert_eq!(t_eof.get(0, "b").unwrap(), Value::Null);
    assert_eq!(t_eof.get(1, "b").unwrap(), Value::Int(3));
    let t_trail = read_csv("a,b\n1,2\n3,").unwrap();
    assert_eq!(t_trail.get(1, "b").unwrap(), Value::Null);
    // An empty header column name is rejected.
    assert!(matches!(read_csv("a,b,"), Err(DataError::Csv { .. })));
}

#[test]
fn csv_roundtrip_all_types() {
    let t = Table::from_columns(vec![
        ("id", Column::from_opt_ints(vec![Some(1), None, Some(-7)])),
        (
            "x",
            Column::from_opt_floats(vec![Some(1.0), Some(0.1), None]),
        ),
        (
            "ok",
            Column::from_opt_bools(vec![Some(true), Some(false), None]),
        ),
        (
            "s",
            Column::from_opt_strs(vec![Some("plain"), Some("with,comma \"q\"\nnewline"), None]),
        ),
    ])
    .unwrap();
    let csv = t.to_csv();
    let back = read_csv(&csv).unwrap();
    assert_eq!(back.schema_string(), t.schema_string());
    assert_eq!(rows_of(&back), rows_of(&t));
    // Floats keep their float type even when integral.
    let t2 = Table::from_columns(vec![("f", Column::from_floats(vec![1.0, 2.0, -0.0]))]).unwrap();
    let csv2 = t2.to_csv();
    let back2 = read_csv(&csv2).unwrap();
    assert_eq!(back2.schema_string(), "float");
    assert_eq!(back2.get(0, "f").unwrap(), Value::Float(1.0));
    assert_eq!(back2.get(1, "f").unwrap(), Value::Float(2.0));
    // Special floats round-trip as float.
    let t3 = Table::from_columns(vec![(
        "f",
        Column::from_floats(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
    )])
    .unwrap();
    let back3 = read_csv(&t3.to_csv()).unwrap();
    assert_eq!(back3.schema_string(), "float");
    match back3.get(0, "f").unwrap() {
        Value::Float(x) => assert!(x.is_nan()),
        other => panic!("{:?}", other),
    }
    assert_eq!(back3.get(1, "f").unwrap(), Value::Float(f64::INFINITY));
    assert_eq!(back3.get(2, "f").unwrap(), Value::Float(f64::NEG_INFINITY));
}

#[test]
fn csv_errors() {
    assert!(matches!(read_csv(""), Err(DataError::Csv { .. })));
    assert!(matches!(read_csv("\u{feff}"), Err(DataError::Csv { .. })));
    assert!(matches!(read_csv("a,a\n1,2\n"), Err(DataError::Csv { .. })));
    assert!(matches!(
        read_csv("a,,b\n1,2,3\n"),
        Err(DataError::Csv { .. })
    ));
    match read_csv("a,b\n1,2\n3\n") {
        Err(DataError::Csv { line, message }) => {
            assert_eq!(line, 3);
            assert!(message.contains("expected 2 fields"), "{}", message);
        }
        other => panic!("expected csv error, got {:?}", other),
    }
    assert!(matches!(
        read_csv("a\n\"unclosed\n"),
        Err(DataError::Csv { .. })
    ));
    assert!(matches!(
        read_csv("a\n\"x\"y\n"),
        Err(DataError::Csv { .. })
    ));
    // Syntactically valid float that overflows f64 is rejected in pass 2.
    assert!(matches!(read_csv("a\n1e999\n"), Err(DataError::Csv { .. })));
}

// ---------------------------------------------------------------------------
// Columns and tables
// ---------------------------------------------------------------------------

#[test]
fn column_ops() {
    let c = Column::from_opt_ints(vec![Some(1), None, Some(3)]);
    assert_eq!(c.len(), 3);
    assert_eq!(c.data_type(), DataType::Int);
    assert_eq!(c.null_count(), 1);
    assert!(!c.is_valid(1));
    assert_eq!(c.get(1), Value::Null);
    assert_eq!(c.fingerprint_value(0), 1.0);
    assert_eq!(c.fingerprint_value(1), 0.0);

    let taken = c.take(&[2, 1, 0]).unwrap();
    assert_eq!(
        (0..3).map(|r| taken.get(r)).collect::<Vec<_>>(),
        vec![Value::Int(3), Value::Null, Value::Int(1)]
    );
    assert!(matches!(c.take(&[3]), Err(DataError::Index(_))));
    let tn = c.take_nullable(&[Some(0), None, Some(2)]).unwrap();
    assert_eq!(tn.get(1), Value::Null);
    assert!(matches!(
        c.take_nullable(&[Some(5)]),
        Err(DataError::Index(_))
    ));

    let fm = c.filter_mask(&[true, false, true]).unwrap();
    assert_eq!(fm.len(), 2);
    assert!(matches!(c.filter_mask(&[true]), Err(DataError::Index(_))));

    let cf = c.cast(DataType::Float).unwrap();
    assert_eq!(cf.data_type(), DataType::Float);
    assert_eq!(cf.get(0), Value::Float(1.0));
    assert_eq!(cf.get(1), Value::Null);
    assert!(matches!(c.cast(DataType::Bool), Err(DataError::Type(_))));
    assert!(matches!(c.cast(DataType::Str), Err(DataError::Type(_))));

    let filled = c.fill_null(&Value::Int(9)).unwrap();
    assert_eq!(filled.get(1), Value::Int(9));
    assert_eq!(filled.null_count(), 0);
    assert!(matches!(
        c.fill_null(&Value::Str("x".into())),
        Err(DataError::Type(_))
    ));
    assert!(matches!(c.fill_null(&Value::Null), Err(DataError::Type(_))));

    // Push API and type errors.
    let mut s = Column::with_capacity(DataType::Str, 2);
    s.push_str("a").unwrap();
    s.push_value(Value::Null).unwrap();
    s.push_str("bc").unwrap();
    assert_eq!(s.len(), 3);
    assert_eq!(s.opt_str_at(1), None);
    assert_eq!(s.str_at(2), "bc");
    assert!(matches!(s.push_int(1), Err(DataError::Type(_))));
    let mut f = Column::with_capacity(DataType::Float, 1);
    f.push_value(Value::Int(2)).unwrap(); // widens
    assert_eq!(f.get(0), Value::Float(2.0));

    // Append / stacking.
    let mut a = Column::from_opt_strs(vec![Some("x"), None]);
    let b = Column::from_opt_strs(vec![Some("yz"), Some("w")]);
    a.append(&b).unwrap();
    assert_eq!(
        (0..4).map(|r| a.get(r)).collect::<Vec<_>>(),
        vec![
            Value::Str("x".into()),
            Value::Null,
            Value::Str("yz".into()),
            Value::Str("w".into())
        ]
    );
    assert!(matches!(a.append(&c), Err(DataError::Type(_))));
}

#[test]
fn table_construction_and_accessors() {
    assert!(matches!(
        Table::from_columns(vec![
            ("a", Column::from_ints(vec![1, 2])),
            ("a", Column::from_ints(vec![3, 4]))
        ]),
        Err(DataError::Schema(_))
    ));
    assert!(matches!(
        Table::from_columns(vec![
            ("a", Column::from_ints(vec![1, 2])),
            ("b", Column::from_ints(vec![3]))
        ]),
        Err(DataError::Schema(_))
    ));
    assert!(matches!(
        Table::from_columns(vec![("", Column::from_ints(vec![1]))]),
        Err(DataError::Schema(_))
    ));

    let t = Table::from_rows(
        &["a", "b", "c"],
        &[
            vec![Value::Int(1), Value::Int(2), Value::Str("x".into())],
            vec![Value::Null, Value::Float(2.5), Value::Int(5)],
            vec![Value::Int(3), Value::Null, Value::Null],
        ],
    )
    .unwrap();
    assert_eq!(t.schema_string(), "int,float,str");
    assert_eq!(t.num_rows(), 3);
    assert_eq!(t.get(1, "a").unwrap(), Value::Null);
    assert_eq!(t.get(0, "b").unwrap(), Value::Float(2.0));
    assert_eq!(t.get(1, "b").unwrap(), Value::Float(2.5));
    assert_eq!(t.get(1, "c").unwrap(), Value::Str("5".into()));
    assert_eq!(t.row(2).unwrap().len(), 3);
    assert!(matches!(t.column("missing"), Err(DataError::Schema(_))));
    assert!(matches!(t.get(9, "a"), Err(DataError::Index(_))));
    assert!(matches!(t.row(9), Err(DataError::Index(_))));
    assert!(matches!(
        Table::from_rows(&["a", "b"], &[vec![Value::Int(1)]]),
        Err(DataError::Schema(_))
    ));

    // All-null / empty tables default to Str columns.
    let e = Table::from_rows(&["a"], &[vec![Value::Null]]).unwrap();
    assert_eq!(e.schema_string(), "str");
    assert_eq!(e.column("a").unwrap().null_count(), 1);
    let z = Table::new(vec![], vec![]).unwrap();
    assert_eq!(z.num_rows(), 0);
    assert_eq!(z.num_columns(), 0);
}

#[test]
fn filter_predicates() {
    let t = Table::from_columns(vec![
        ("id", Column::from_ints(vec![1, 2, 3, 4, 5])),
        (
            "score",
            Column::from_opt_floats(vec![Some(1.5), Some(4.0), None, Some(2.5), Some(3.0)]),
        ),
        (
            "name",
            Column::from_opt_strs(vec![
                Some("ann"),
                Some("bob"),
                Some("cat"),
                None,
                Some("dan"),
            ]),
        ),
        (
            "ok",
            Column::from_bools(vec![true, false, true, true, false]),
        ),
    ])
    .unwrap();

    let ids = |t: &Table| -> Vec<i64> {
        (0..t.num_rows())
            .map(|r| match t.get(r, "id").unwrap() {
                Value::Int(i) => i,
                other => panic!("{:?}", other),
            })
            .collect()
    };

    assert_eq!(
        ids(&t.filter("score", CmpOp::Gt, &Value::Float(2.5)).unwrap()),
        vec![2, 5]
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::Ge, &Value::Float(2.5)).unwrap()),
        vec![2, 4, 5]
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::Lt, &Value::Int(3)).unwrap()),
        vec![1, 4]
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::Le, &Value::Float(2.5)).unwrap()),
        vec![1, 4]
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::Eq, &Value::Float(4.0)).unwrap()),
        vec![2]
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::Ne, &Value::Float(4.0)).unwrap()),
        vec![1, 4, 5]
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::IsNull, &Value::Null).unwrap()),
        vec![3]
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::IsNotNull, &Value::Null).unwrap()),
        vec![1, 2, 4, 5]
    );
    // Comparing with a null literal is always false.
    assert_eq!(
        ids(&t.filter("score", CmpOp::Eq, &Value::Null).unwrap()),
        Vec::<i64>::new()
    );
    assert_eq!(
        ids(&t.filter("score", CmpOp::Ne, &Value::Null).unwrap()),
        Vec::<i64>::new()
    );

    // Strings, bools; null cells never match.
    assert_eq!(
        ids(&t
            .filter("name", CmpOp::Gt, &Value::Str("bob".into()))
            .unwrap()),
        vec![3, 5]
    );
    assert_eq!(
        ids(&t
            .filter("name", CmpOp::Eq, &Value::Str("ann".into()))
            .unwrap()),
        vec![1]
    );
    assert_eq!(
        ids(&t.filter("name", CmpOp::IsNull, &Value::Null).unwrap()),
        vec![4]
    );
    assert_eq!(
        ids(&t.filter("ok", CmpOp::Eq, &Value::Bool(false)).unwrap()),
        vec![2, 5]
    );

    // Int column vs float literal and vice versa.
    assert_eq!(
        ids(&t.filter("id", CmpOp::Eq, &Value::Float(3.0)).unwrap()),
        vec![3]
    );
    assert_eq!(
        ids(&t.filter("id", CmpOp::Ge, &Value::Float(4.5)).unwrap()),
        vec![5]
    );

    // Type mismatch is an error.
    assert!(matches!(
        t.filter("name", CmpOp::Gt, &Value::Int(1)),
        Err(DataError::Type(_))
    ));
    assert!(matches!(
        t.filter("ok", CmpOp::Eq, &Value::Str("true".into())),
        Err(DataError::Type(_))
    ));
    assert!(matches!(
        t.filter("nope", CmpOp::Eq, &Value::Int(1)),
        Err(DataError::Schema(_))
    ));

    // filter_all = conjunction in one pass.
    let f = t
        .filter_all(&[
            ("score", CmpOp::Ge, Value::Float(2.5)),
            ("ok", CmpOp::Eq, Value::Bool(true)),
        ])
        .unwrap();
    assert_eq!(ids(&f), vec![4]);
    assert!(matches!(t.filter_all(&[]), Err(DataError::Schema(_))));

    let masked = t.filter_mask(&[true, false, true, false, true]).unwrap();
    assert_eq!(ids(&masked), vec![1, 3, 5]);
    assert!(matches!(t.filter_mask(&[true]), Err(DataError::Index(_))));
}

#[test]
fn select_sort_slice() {
    let t = Table::from_columns(vec![
        ("id", Column::from_ints(vec![1, 2, 3, 4, 5])),
        (
            "group",
            Column::from_opt_strs(vec![Some("b"), Some("a"), Some("b"), None, Some("a")]),
        ),
        (
            "score",
            Column::from_opt_floats(vec![Some(2.0), Some(1.0), Some(1.0), Some(9.0), None]),
        ),
    ])
    .unwrap();

    // Ascending: nulls last, ties keep input order (id 2 before id 3).
    let asc = t.sort_by(&[("score", SortOrder::Ascending)]).unwrap();
    let ids = |t: &Table| -> Vec<i64> {
        (0..t.num_rows())
            .map(|r| match t.get(r, "id").unwrap() {
                Value::Int(i) => i,
                _ => unreachable!(),
            })
            .collect()
    };
    assert_eq!(ids(&asc), vec![2, 3, 1, 4, 5]);

    // Descending score: nulls still last, ties preserve input order.
    let desc = t.sort_by(&[("score", SortOrder::Descending)]).unwrap();
    assert_eq!(ids(&desc), vec![4, 1, 2, 3, 5]);

    // Multi-key: group ascending (nulls last), then score descending.
    let multi = t
        .sort_by(&[
            ("group", SortOrder::Ascending),
            ("score", SortOrder::Descending),
        ])
        .unwrap();
    assert_eq!(ids(&multi), vec![2, 5, 1, 3, 4]);

    assert!(matches!(t.sort_by(&[]), Err(DataError::Schema(_))));
    assert!(matches!(
        t.sort_by(&[("missing", SortOrder::Ascending)]),
        Err(DataError::Schema(_))
    ));

    let sel = t.select(&["score", "id"]).unwrap();
    assert_eq!(sel.column_names(), &["score".to_string(), "id".to_string()]);
    assert_eq!(sel.get(0, "id").unwrap(), Value::Int(1));
    assert!(matches!(t.select(&["nope"]), Err(DataError::Schema(_))));

    assert_eq!(ids(&t.head(2).unwrap()), vec![1, 2]);
    assert_eq!(ids(&t.head(99).unwrap()), vec![1, 2, 3, 4, 5]);
    assert_eq!(ids(&t.tail(2).unwrap()), vec![4, 5]);
    assert_eq!(ids(&t.tail(0).unwrap()), Vec::<i64>::new());
    assert_eq!(ids(&t.slice(1, 3).unwrap()), vec![2, 3, 4]);
    assert_eq!(ids(&t.slice(4, 10).unwrap()), vec![5]);
    assert!(matches!(t.slice(6, 1), Err(DataError::Index(_))));
}

#[test]
fn vstack_drop_fill_distinct() {
    let a = Table::from_columns(vec![
        ("id", Column::from_opt_ints(vec![Some(1), Some(2)])),
        ("v", Column::from_opt_strs(vec![Some("x"), None])),
    ])
    .unwrap();
    let b = Table::from_columns(vec![
        ("id", Column::from_opt_ints(vec![Some(3)])),
        ("v", Column::from_opt_strs(vec![Some("y")])),
    ])
    .unwrap();
    let stacked = a.vstack(&b).unwrap();
    assert_eq!(stacked.num_rows(), 3);
    assert_eq!(stacked.get(2, "v").unwrap(), Value::Str("y".into()));

    let wrong_names = Table::from_columns(vec![
        ("id", Column::from_ints(vec![1])),
        ("w", Column::from_ints(vec![2])),
    ])
    .unwrap();
    assert!(matches!(a.vstack(&wrong_names), Err(DataError::Schema(_))));
    let wrong_type = Table::from_columns(vec![
        ("id", Column::from_floats(vec![1.0])),
        ("v", Column::from_opt_strs(vec![Some("z")])),
    ])
    .unwrap();
    assert!(matches!(a.vstack(&wrong_type), Err(DataError::Type(_))));

    let dn = a.drop_nulls(&["v"]).unwrap();
    assert_eq!(dn.num_rows(), 1);
    assert!(matches!(a.drop_nulls(&[]), Err(DataError::Schema(_))));

    let filled = a.fill_null("v", &Value::Str("none".into())).unwrap();
    assert_eq!(filled.get(1, "v").unwrap(), Value::Str("none".into()));
    assert_eq!(a.get(1, "v").unwrap(), Value::Null); // original unchanged

    // distinct keeps first occurrence order.
    let dup = Table::from_columns(vec![(
        "x",
        Column::from_opt_ints(vec![Some(1), Some(2), Some(1), None, None, Some(2)]),
    )])
    .unwrap();
    let d = dup.distinct().unwrap();
    assert_eq!(
        (0..d.num_rows())
            .map(|r| d.get(r, "x").unwrap())
            .collect::<Vec<_>>(),
        vec![Value::Int(1), Value::Int(2), Value::Null]
    );

    // distinct across two columns, null handling equal to null.
    let dup2 = Table::from_columns(vec![
        ("a", Column::from_opt_ints(vec![Some(1), Some(1), Some(1)])),
        ("b", Column::from_opt_strs(vec![None, Some("x"), None])),
    ])
    .unwrap();
    let d2 = dup2.distinct().unwrap();
    assert_eq!(d2.num_rows(), 2);
}

// ---------------------------------------------------------------------------
// Group-by
// ---------------------------------------------------------------------------

#[test]
fn group_by_aggregations() {
    let t = read_csv(
        "region,kind,amount,qty,note\n\
         north,a,10.5,2,hi\n\
         south,b,4.0,5,\n\
         north,a,1.5,3,yo\n\
         north,b,,4,\n\
         south,b,2.5,1,ok\n\
         north,a,2.0,,\n\
         ,a,7.0,7,\n",
    )
    .unwrap();
    let g = t
        .group_by(
            &["region", "kind"],
            &[
                Agg::new("amount", AggOp::Sum),
                Agg::new("amount", AggOp::Mean),
                Agg::new("amount", AggOp::Min),
                Agg::new("amount", AggOp::Max),
                Agg::new("qty", AggOp::Sum),
                Agg::named("note", AggOp::Count, "n_notes"),
                Agg::new("note", AggOp::CountAll),
            ],
        )
        .unwrap();
    assert_eq!(
        g.column_names(),
        &[
            "region",
            "kind",
            "sum_amount",
            "mean_amount",
            "min_amount",
            "max_amount",
            "sum_qty",
            "n_notes",
            "count_all"
        ]
    );
    // Groups sorted ascending by keys, nulls last.
    assert_eq!(g.num_rows(), 4);
    assert_eq!(g.get(0, "region").unwrap(), Value::Str("north".into()));
    assert_eq!(g.get(0, "kind").unwrap(), Value::Str("a".into()));
    assert_eq!(g.get(1, "region").unwrap(), Value::Str("north".into()));
    assert_eq!(g.get(1, "kind").unwrap(), Value::Str("b".into()));
    assert_eq!(g.get(2, "region").unwrap(), Value::Str("south".into()));
    assert_eq!(g.get(3, "region").unwrap(), Value::Null);

    match g.get(0, "sum_amount").unwrap() {
        Value::Float(x) => assert!((x - 14.0).abs() < 1e-12),
        other => panic!("{:?}", other),
    }
    match g.get(0, "mean_amount").unwrap() {
        Value::Float(x) => assert!((x - 14.0 / 3.0).abs() < 1e-12),
        other => panic!("{:?}", other),
    }
    assert_eq!(g.get(0, "min_amount").unwrap(), Value::Float(1.5));
    assert_eq!(g.get(0, "max_amount").unwrap(), Value::Float(10.5));
    assert_eq!(g.get(0, "sum_qty").unwrap(), Value::Int(5));
    assert_eq!(g.get(0, "n_notes").unwrap(), Value::Int(2));
    assert_eq!(g.get(0, "count_all").unwrap(), Value::Int(3));

    // north/b: single null amount -> sum 0.0, mean/min/max null, sum_qty 4.
    assert_eq!(g.get(1, "sum_amount").unwrap(), Value::Float(0.0));
    assert_eq!(g.get(1, "mean_amount").unwrap(), Value::Null);
    assert_eq!(g.get(1, "min_amount").unwrap(), Value::Null);
    assert_eq!(g.get(1, "max_amount").unwrap(), Value::Null);
    assert_eq!(g.get(1, "sum_qty").unwrap(), Value::Int(4));
    assert_eq!(g.get(1, "n_notes").unwrap(), Value::Int(0));
    assert_eq!(g.get(1, "count_all").unwrap(), Value::Int(1));

    // Int sums are Int, means are Float.
    let gi = t
        .group_by(
            &["region"],
            &[Agg::new("qty", AggOp::Sum), Agg::new("qty", AggOp::Mean)],
        )
        .unwrap();
    // north qty: 2, 3, 4, null (north/b) -> sum 9, mean 3.0 (null skipped).
    assert_eq!(gi.get(0, "sum_qty").unwrap(), Value::Int(9));
    match gi.get(0, "mean_qty").unwrap() {
        Value::Float(x) => assert!((x - 3.0).abs() < 1e-12),
        other => panic!("{:?}", other),
    }

    // Errors.
    assert!(matches!(t.group_by(&[], &[]), Err(DataError::Schema(_))));
    assert!(matches!(
        t.group_by(&["region"], &[Agg::new("note", AggOp::Sum)]),
        Err(DataError::Type(_))
    ));
    assert!(matches!(
        t.group_by(&["region"], &[Agg::new("note", AggOp::Mean)]),
        Err(DataError::Type(_))
    ));
    assert!(matches!(
        t.group_by(&["region"], &[Agg::new("nope", AggOp::Count)]),
        Err(DataError::Schema(_))
    ));
    assert!(matches!(
        t.group_by(&["region"], &[Agg::named("qty", AggOp::Sum, "region")]),
        Err(DataError::Schema(_))
    ));

    // No aggregations: distinct keys sorted.
    let gk = t.group_by(&["region"], &[]).unwrap();
    assert_eq!(gk.num_rows(), 3);
    assert_eq!(gk.column_names(), &["region".to_string()]);

    // Empty input table yields an empty grouped table with the right schema.
    let empty = Table::from_columns(vec![
        ("k", Column::from_ints(vec![])),
        ("v", Column::from_floats(vec![])),
    ])
    .unwrap();
    let ge = empty
        .group_by(&["k"], &[Agg::new("v", AggOp::Sum)])
        .unwrap();
    assert_eq!(ge.num_rows(), 0);
    assert_eq!(ge.schema_string(), "int,float");
}

#[test]
fn group_by_matches_bruteforce_reference() {
    let n = 3000usize;
    let table_builder = Table::from_columns(vec![
        (
            "k1",
            Column::from_opt_strs((0..n).map(|i| {
                if i % 17 == 0 {
                    None
                } else {
                    Some(format!("a{}", i % 5))
                }
            })),
        ),
        (
            "k2",
            Column::from_opt_ints((0..n).map(|i| {
                if i % 23 == 0 {
                    None
                } else {
                    Some((i % 4) as i64)
                }
            })),
        ),
        (
            "vi",
            Column::from_opt_ints((0..n).map(|i| {
                if i % 11 == 0 {
                    None
                } else {
                    Some((i as i64 * 13) % 100 - 20)
                }
            })),
        ),
        (
            "vf",
            Column::from_opt_floats((0..n).map(|i| {
                if i % 13 == 0 {
                    None
                } else {
                    Some(((i * 37) % 1000) as f64 / 8.0)
                }
            })),
        ),
        (
            "vs",
            Column::from_opt_strs((0..n).map(|i| {
                if i % 19 == 0 {
                    None
                } else {
                    Some(format!("s{}", i % 3))
                }
            })),
        ),
    ])
    .unwrap();

    let grouped = table_builder
        .group_by(
            &["k1", "k2"],
            &[
                Agg::new("vi", AggOp::Sum),
                Agg::new("vi", AggOp::Mean),
                Agg::new("vi", AggOp::Min),
                Agg::new("vi", AggOp::Max),
                Agg::new("vf", AggOp::Sum),
                Agg::new("vf", AggOp::Mean),
                Agg::new("vf", AggOp::Min),
                Agg::new("vf", AggOp::Max),
                Agg::new("vi", AggOp::Count),
                Agg::new("vf", AggOp::CountAll),
                Agg::new("vs", AggOp::Min),
                Agg::new("vs", AggOp::Max),
            ],
        )
        .unwrap();

    // Brute-force reference keyed by (Option<String>, Option<i64>) ordered
    // with nulls last.
    #[derive(Default)]
    struct Ref {
        vi_sum: i64,
        vi_vals: Vec<i64>,
        vf_sum: f64,
        vf_vals: Vec<f64>,
        count_vi: i64,
        count_all: i64,
        vs_min: Option<String>,
        vs_max: Option<String>,
    }
    let mut groups: BTreeMap<(Option<String>, Option<i64>), Ref> = BTreeMap::new();
    for r in 0..n {
        let key = (
            table_builder
                .column("k1")
                .unwrap()
                .opt_str_at(r)
                .map(|s| s.to_string()),
            match table_builder.get(r, "k2").unwrap() {
                Value::Int(i) => Some(i),
                _ => None,
            },
        );
        let g = groups.entry(key).or_default();
        if let Value::Int(i) = table_builder.get(r, "vi").unwrap() {
            g.vi_sum = g.vi_sum.wrapping_add(i);
            g.vi_vals.push(i);
            g.count_vi += 1;
        }
        if let Value::Float(x) = table_builder.get(r, "vf").unwrap() {
            g.vf_sum += x;
            g.vf_vals.push(x);
        }
        g.count_all += 1;
        if let Some(s) = table_builder.column("vs").unwrap().opt_str_at(r) {
            let s = s.to_string();
            g.vs_min = Some(match g.vs_min.take() {
                Some(cur) if cur < s => cur,
                _ => s.clone(),
            });
            g.vs_max = Some(match g.vs_max.take() {
                Some(cur) if cur > s => cur,
                _ => s,
            });
        }
    }
    // BTreeMap order: None < Some, so reference order is nulls first; sort
    // the expected keys with nulls last to compare.
    let mut expected_keys: Vec<(Option<String>, Option<i64>)> = groups.keys().cloned().collect();
    expected_keys.sort_by(|a, b| {
        let ord_opt = |x: &Option<String>, y: &Option<String>| match (x, y) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some(_), None) => std::cmp::Ordering::Less,
            (Some(x), Some(y)) => x.cmp(y),
        };
        ord_opt(&a.0, &b.0).then_with(|| match (a.1, b.1) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some(_), None) => std::cmp::Ordering::Less,
            (Some(x), Some(y)) => x.cmp(&y),
        })
    });
    assert_eq!(grouped.num_rows(), expected_keys.len());
    for (row, key) in expected_keys.iter().enumerate() {
        match &key.0 {
            Some(s) => assert_eq!(grouped.get(row, "k1").unwrap(), Value::Str(s.clone())),
            None => assert_eq!(grouped.get(row, "k1").unwrap(), Value::Null),
        }
        match key.1 {
            Some(i) => assert_eq!(grouped.get(row, "k2").unwrap(), Value::Int(i)),
            None => assert_eq!(grouped.get(row, "k2").unwrap(), Value::Null),
        }
        let g = &groups[key];
        assert_eq!(grouped.get(row, "sum_vi").unwrap(), Value::Int(g.vi_sum));
        match grouped.get(row, "mean_vi").unwrap() {
            Value::Null => assert!(g.vi_vals.is_empty()),
            Value::Float(x) => {
                let mean = g.vi_vals.iter().sum::<i64>() as f64 / g.vi_vals.len() as f64;
                assert!((x - mean).abs() < 1e-9, "{} vs {}", x, mean);
            }
            other => panic!("{:?}", other),
        }
        match grouped.get(row, "min_vi").unwrap() {
            Value::Null => assert!(g.vi_vals.is_empty()),
            Value::Int(x) => assert_eq!(x, *g.vi_vals.iter().min().unwrap()),
            other => panic!("{:?}", other),
        }
        match grouped.get(row, "max_vi").unwrap() {
            Value::Null => assert!(g.vi_vals.is_empty()),
            Value::Int(x) => assert_eq!(x, *g.vi_vals.iter().max().unwrap()),
            other => panic!("{:?}", other),
        }
        match grouped.get(row, "sum_vf").unwrap() {
            Value::Float(x) => assert!((x - g.vf_sum).abs() <= 1e-9 * (1.0 + g.vf_sum.abs())),
            other => panic!("{:?}", other),
        }
        match grouped.get(row, "mean_vf").unwrap() {
            Value::Null => assert!(g.vf_vals.is_empty()),
            Value::Float(x) => {
                let mean = g.vf_sum / g.vf_vals.len() as f64;
                assert!((x - mean).abs() < 1e-9);
            }
            other => panic!("{:?}", other),
        }
        match grouped.get(row, "min_vf").unwrap() {
            Value::Null => assert!(g.vf_vals.is_empty()),
            Value::Float(x) => {
                assert_eq!(x, g.vf_vals.iter().cloned().fold(f64::INFINITY, f64::min))
            }
            other => panic!("{:?}", other),
        }
        match grouped.get(row, "max_vf").unwrap() {
            Value::Null => assert!(g.vf_vals.is_empty()),
            Value::Float(x) => assert_eq!(
                x,
                g.vf_vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            ),
            other => panic!("{:?}", other),
        }
        assert_eq!(
            grouped.get(row, "count_vi").unwrap(),
            Value::Int(g.count_vi)
        );
        assert_eq!(
            grouped.get(row, "count_all").unwrap(),
            Value::Int(g.count_all)
        );
        match grouped.get(row, "min_vs").unwrap() {
            Value::Null => assert!(g.vs_min.is_none()),
            Value::Str(s) => assert_eq!(Some(&s), g.vs_min.as_ref()),
            other => panic!("{:?}", other),
        }
        match grouped.get(row, "max_vs").unwrap() {
            Value::Null => assert!(g.vs_max.is_none()),
            Value::Str(s) => assert_eq!(Some(&s), g.vs_max.as_ref()),
            other => panic!("{:?}", other),
        }
    }
}

// ---------------------------------------------------------------------------
// Join
// ---------------------------------------------------------------------------

fn sample_left() -> Table {
    Table::from_columns(vec![
        (
            "id",
            Column::from_opt_ints(vec![Some(1), Some(2), Some(2), Some(3), None, Some(5)]),
        ),
        (
            "lval",
            Column::from_opt_strs(vec![
                Some("a"),
                Some("b"),
                Some("c"),
                Some("d"),
                Some("n"),
                Some("e"),
            ]),
        ),
    ])
    .unwrap()
}

fn sample_right() -> Table {
    Table::from_columns(vec![
        (
            "id",
            Column::from_opt_ints(vec![Some(2), Some(1), Some(4), None, Some(2)]),
        ),
        ("rval", Column::from_ints(vec![20, 10, 40, 0, 21])),
        ("tag", Column::from_strs(["x", "y", "z", "w", "v"])),
    ])
    .unwrap()
}

#[test]
fn join_inner_and_left() {
    let left = sample_left();
    let right = sample_right();
    let inner = left.join(&right, &["id"], JoinType::Inner).unwrap();
    assert_eq!(inner.column_names(), &["id", "lval", "rval", "tag"]);
    // left order: id=1 -> right row 1; id=2 -> right rows 0 then 4; id=5 none;
    // null left id matches null right row 3.
    let got: Vec<(Value, Value, Value, Value)> = (0..inner.num_rows())
        .map(|r| {
            (
                inner.get(r, "id").unwrap(),
                inner.get(r, "lval").unwrap(),
                inner.get(r, "rval").unwrap(),
                inner.get(r, "tag").unwrap(),
            )
        })
        .collect();
    assert_eq!(
        got,
        vec![
            (
                Value::Int(1),
                Value::Str("a".into()),
                Value::Int(10),
                Value::Str("y".into())
            ),
            (
                Value::Int(2),
                Value::Str("b".into()),
                Value::Int(20),
                Value::Str("x".into())
            ),
            (
                Value::Int(2),
                Value::Str("b".into()),
                Value::Int(21),
                Value::Str("v".into())
            ),
            (
                Value::Int(2),
                Value::Str("c".into()),
                Value::Int(20),
                Value::Str("x".into())
            ),
            (
                Value::Int(2),
                Value::Str("c".into()),
                Value::Int(21),
                Value::Str("v".into())
            ),
            (
                Value::Null,
                Value::Str("n".into()),
                Value::Int(0),
                Value::Str("w".into())
            ),
        ]
    );

    let lj = left.join(&right, &["id"], JoinType::Left).unwrap();
    assert_eq!(lj.num_rows(), 8);
    // Unmatched rows: id=3 (row index 5) and id=5 (row index 7).
    let unmatched: Vec<usize> = (0..lj.num_rows())
        .filter(|&r| lj.get(r, "rval").unwrap().is_null())
        .collect();
    assert_eq!(unmatched, vec![5, 7]);
    assert_eq!(lj.get(5, "lval").unwrap(), Value::Str("d".into()));
    assert_eq!(lj.get(5, "tag").unwrap(), Value::Null);
    assert_eq!(lj.get(7, "lval").unwrap(), Value::Str("e".into()));
    assert_eq!(lj.get(7, "tag").unwrap(), Value::Null);

    // Multi-key join.
    let l2 = Table::from_columns(vec![
        ("a", Column::from_ints(vec![1, 1, 2])),
        ("b", Column::from_strs(["x", "y", "x"])),
        ("lv", Column::from_ints(vec![10, 20, 30])),
    ])
    .unwrap();
    let r2 = Table::from_columns(vec![
        ("a", Column::from_ints(vec![1, 2])),
        ("b", Column::from_strs(["y", "x"])),
        ("rv", Column::from_ints(vec![200, 300])),
    ])
    .unwrap();
    let m = l2.join(&r2, &["a", "b"], JoinType::Inner).unwrap();
    assert_eq!(m.num_rows(), 2);
    assert_eq!(m.get(0, "lv").unwrap(), Value::Int(20));
    assert_eq!(m.get(0, "rv").unwrap(), Value::Int(200));
    assert_eq!(m.get(1, "lv").unwrap(), Value::Int(30));
    assert_eq!(m.get(1, "rv").unwrap(), Value::Int(300));
    assert_eq!(m.column_names(), &["a", "b", "lv", "rv"]);

    // Errors.
    assert!(matches!(
        left.join(&right, &[], JoinType::Inner),
        Err(DataError::Schema(_))
    ));
    assert!(matches!(
        left.join(&right, &["missing"], JoinType::Inner),
        Err(DataError::Schema(_))
    ));
    let bad_type = Table::from_columns(vec![
        ("id", Column::from_floats(vec![1.0])),
        ("z", Column::from_ints(vec![1])),
    ])
    .unwrap();
    assert!(matches!(
        left.join(&bad_type, &["id"], JoinType::Inner),
        Err(DataError::Type(_))
    ));
    let dup_payload = Table::from_columns(vec![
        ("id", Column::from_ints(vec![1])),
        ("lval", Column::from_ints(vec![1])),
    ])
    .unwrap();
    assert!(matches!(
        left.join(&dup_payload, &["id"], JoinType::Inner),
        Err(DataError::Schema(_))
    ));

    // Left join with an empty right table produces all-null payloads.
    let empty_right = Table::from_columns(vec![
        ("id", Column::from_ints(vec![])),
        ("rval", Column::from_floats(vec![])),
    ])
    .unwrap();
    let lj_empty = left.join(&empty_right, &["id"], JoinType::Left).unwrap();
    assert_eq!(lj_empty.num_rows(), left.num_rows());
    assert_eq!(
        lj_empty.column("rval").unwrap().null_count(),
        left.num_rows()
    );
}

#[test]
fn join_matches_nested_loop_reference() {
    let ln = 400usize;
    let rn = 60usize;
    let left = Table::from_columns(vec![
        (
            "k",
            Column::from_opt_ints((0..ln).map(|i| {
                if i % 29 == 0 {
                    None
                } else {
                    Some((i % 37) as i64)
                }
            })),
        ),
        ("lv", Column::from_ints((0..ln).map(|i| i as i64))),
    ])
    .unwrap();
    let right = Table::from_columns(vec![
        (
            "k",
            Column::from_opt_ints((0..rn).map(|i| {
                if i % 31 == 0 {
                    None
                } else {
                    Some((i % 41) as i64)
                }
            })),
        ),
        ("rv", Column::from_strs((0..rn).map(|i| format!("r{}", i)))),
    ])
    .unwrap();

    for how in [JoinType::Inner, JoinType::Left] {
        let got = left.join(&right, &["k"], how).unwrap();
        let mut expected: Vec<(Option<i64>, i64, Option<String>)> = Vec::new();
        for l in 0..ln {
            let lk = match left.get(l, "k").unwrap() {
                Value::Int(i) => Some(i),
                _ => None,
            };
            let mut matched = false;
            for r in 0..rn {
                let rk = match right.get(r, "k").unwrap() {
                    Value::Int(i) => Some(i),
                    _ => None,
                };
                if lk == rk {
                    expected.push((
                        lk,
                        l as i64,
                        Some(
                            right
                                .column("rv")
                                .unwrap()
                                .opt_str_at(r)
                                .unwrap()
                                .to_string(),
                        ),
                    ));
                    matched = true;
                }
            }
            if !matched && how == JoinType::Left {
                expected.push((lk, l as i64, None));
            }
        }
        assert_eq!(got.num_rows(), expected.len());
        for (row, (k, lv, rv)) in expected.iter().enumerate() {
            match k {
                Some(x) => assert_eq!(got.get(row, "k").unwrap(), Value::Int(*x)),
                None => assert_eq!(got.get(row, "k").unwrap(), Value::Null),
            }
            assert_eq!(got.get(row, "lv").unwrap(), Value::Int(*lv));
            match rv {
                Some(s) => assert_eq!(got.get(row, "rv").unwrap(), Value::Str(s.clone())),
                None => assert_eq!(got.get(row, "rv").unwrap(), Value::Null),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// JSONL
// ---------------------------------------------------------------------------

#[test]
fn jsonl_read_write() {
    let text = "{\"id\":1,\"score\":1.5,\"ok\":true,\"name\":\"a\"}\n\
                \n\
                {\"id\":2,\"name\":\"b\",\"extra\":null}\n\
                {\"id\":3,\"score\":2,\"ok\":false,\"name\":\"c\",\"extra\":\"z\"}\n";
    let t = read_jsonl(text).unwrap();
    assert_eq!(t.column_names(), &["id", "score", "ok", "name", "extra"]);
    assert_eq!(t.schema_string(), "int,float,bool,str,str");
    assert_eq!(t.num_rows(), 3);
    assert_eq!(t.get(0, "score").unwrap(), Value::Float(1.5));
    assert_eq!(t.get(1, "score").unwrap(), Value::Null);
    assert_eq!(t.get(1, "ok").unwrap(), Value::Null);
    assert_eq!(t.get(1, "extra").unwrap(), Value::Null);
    assert_eq!(t.get(2, "extra").unwrap(), Value::Str("z".into()));
    assert_eq!(t.get(2, "score").unwrap(), Value::Float(2.0));

    let jsonl = t.to_jsonl().unwrap();
    let back = read_jsonl(&jsonl).unwrap();
    assert_eq!(rows_of(&back), rows_of(&t));
    assert_eq!(back.schema_string(), t.schema_string());

    let arr = t.to_json().unwrap();
    match arr {
        nyx_json::Json::Array(items) => assert_eq!(items.len(), 3),
        other => panic!("expected array, got {:?}", other),
    }
    assert_eq!(
        t.row_to_json(0).unwrap().get("name").unwrap().as_str(),
        Some("a")
    );
    assert!(matches!(t.row_to_json(9), Err(DataError::Index(_))));

    // Mixed Bool + Int in one column becomes a Str column.
    let mixed = read_jsonl("{\"x\":true}\n{\"x\":5}\n").unwrap();
    assert_eq!(mixed.schema_string(), "str");
    assert_eq!(mixed.get(0, "x").unwrap(), Value::Str("true".into()));
    assert_eq!(mixed.get(1, "x").unwrap(), Value::Str("5".into()));

    // Errors.
    match read_jsonl("{\"a\":1}\n{\"a\":[1,2]}\n") {
        Err(DataError::Json(msg)) => assert!(msg.contains("line 2"), "{}", msg),
        other => panic!("expected json error, got {:?}", other),
    }
    assert!(matches!(read_jsonl("[1,2]\n"), Err(DataError::Json(_))));
    assert!(matches!(
        read_jsonl("{\"a\":1}\n{oops}\n"),
        Err(DataError::Json(_))
    ));
    let empty = read_jsonl("\n\n").unwrap();
    assert_eq!(empty.num_columns(), 0);
    assert_eq!(empty.num_rows(), 0);
}

// ---------------------------------------------------------------------------
// Split + file I/O + benchmark-shaped data
// ---------------------------------------------------------------------------

#[test]
fn split_deterministic() {
    let t = Table::from_columns(vec![("id", Column::from_ints(0..1000i64))]).unwrap();
    let (tr1, te1) = t.split(0.7, 42).unwrap();
    let (tr2, te2) = t.split(0.7, 42).unwrap();
    assert_eq!(tr1.num_rows(), 700);
    assert_eq!(te1.num_rows(), 300);
    assert_eq!(rows_of(&tr1), rows_of(&tr2));
    assert_eq!(rows_of(&te1), rows_of(&te2));
    let mut all: Vec<i64> = (0..700)
        .map(|r| match tr1.get(r, "id").unwrap() {
            Value::Int(i) => i,
            _ => unreachable!(),
        })
        .chain((0..300).map(|r| match te1.get(r, "id").unwrap() {
            Value::Int(i) => i,
            _ => unreachable!(),
        }))
        .collect();
    all.sort_unstable();
    assert_eq!(all, (0..1000).collect::<Vec<i64>>());
    let (tr3, _) = t.split(0.7, 43).unwrap();
    assert_ne!(rows_of(&tr1), rows_of(&tr3));

    assert!(matches!(t.split(0.0, 1), Err(DataError::Index(_))));
    assert!(matches!(t.split(1.0, 1), Err(DataError::Index(_))));
    assert!(matches!(t.split(f64::NAN, 1), Err(DataError::Index(_))));
    assert!(matches!(t.split(-0.5, 1), Err(DataError::Index(_))));

    // Tiny tables: round can produce 0 train rows; that is allowed.
    let tiny = Table::from_columns(vec![("id", Column::from_ints(vec![1, 2]))]).unwrap();
    let (a, b) = tiny.split(0.2, 7).unwrap();
    assert_eq!(a.num_rows(), 0);
    assert_eq!(b.num_rows(), 2);
}

#[test]
fn nan_and_negative_zero_grouping_and_sorting() {
    let t = Table::from_columns(vec![
        (
            "k",
            Column::from_floats(vec![f64::NAN, 1.0, -0.0, f64::NAN, 0.0]),
        ),
        ("v", Column::from_ints(vec![1, 2, 3, 4, 5])),
    ])
    .unwrap();
    // NaN keys form one group equal to itself; -0.0 and 0.0 share a group.
    let g = t.group_by(&["k"], &[Agg::new("v", AggOp::Sum)]).unwrap();
    assert_eq!(g.num_rows(), 3);
    // Sorted: 0.0 group (-0.0 + 0.0) first, 1.0 second, NaN last.
    assert_eq!(g.get(0, "sum_v").unwrap(), Value::Int(8));
    assert_eq!(g.get(1, "sum_v").unwrap(), Value::Int(2));
    assert_eq!(g.get(2, "sum_v").unwrap(), Value::Int(5));

    // Sorting puts NaN after finite values and nulls last.
    let t2 = Table::from_columns(vec![
        ("id", Column::from_ints(vec![1, 2, 3, 4])),
        (
            "x",
            Column::from_opt_floats(vec![Some(f64::NAN), Some(1.0), None, Some(-2.0)]),
        ),
    ])
    .unwrap();
    let sorted = t2.sort_by(&[("x", SortOrder::Ascending)]).unwrap();
    let ids: Vec<i64> = (0..4)
        .map(|r| match sorted.get(r, "id").unwrap() {
            Value::Int(i) => i,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(ids, vec![4, 2, 1, 3]);

    // NaN filter comparisons follow IEEE: only Ne matches.
    assert_eq!(
        t2.filter("x", CmpOp::Eq, &Value::Float(f64::NAN))
            .unwrap()
            .num_rows(),
        0
    );
    assert_eq!(
        t2.filter("x", CmpOp::Ne, &Value::Float(f64::NAN))
            .unwrap()
            .num_rows(),
        3
    );
}

#[test]
fn large_benchmark_shaped_roundtrip_and_ops() {
    // Mirror of the benchmark data generator (scaled down): 4000 rows.
    let n = 4000usize;
    let mut csv = String::from("id,cat,region,amount,qty,active,note\n");
    for i in 0..n {
        let k = (i * 7919) % 100000;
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
    let t = read_csv(&csv).unwrap();
    assert_eq!(t.num_rows(), n);
    assert_eq!(t.schema_string(), "int,str,str,float,int,bool,str");
    assert_eq!(t.column("amount").unwrap().null_count(), 0);

    // CSV roundtrip is semantically identical (floats are re-emitted in
    // shortest round-trip form, so "0.00" becomes "0.0", same f64 value).
    let csv2 = t.to_csv();
    assert!(csv2.starts_with("id,cat,region,amount,qty,active,note\n"));
    let t2 = read_csv(&csv2).unwrap();
    assert_eq!(t2.num_rows(), n);
    assert_eq!(t2.schema_string(), t.schema_string());
    for r in 0..n {
        assert_eq!(t2.get(r, "id").unwrap(), t.get(r, "id").unwrap());
        assert_eq!(t2.get(r, "amount").unwrap(), t.get(r, "amount").unwrap());
        assert_eq!(t2.get(r, "active").unwrap(), t.get(r, "active").unwrap());
        assert_eq!(t2.get(r, "note").unwrap(), t.get(r, "note").unwrap());
    }

    // Filter: amount > 500 and active.
    let filtered = t
        .filter_all(&[
            ("amount", CmpOp::Gt, Value::Float(500.0)),
            ("active", CmpOp::Eq, Value::Bool(true)),
        ])
        .unwrap();
    let expected_filtered = (0..n)
        .filter(|&i| {
            let k = (i * 7919) % 100000;
            (k as f64) / 100.0 > 500.0 && i % 3 != 0
        })
        .count();
    assert_eq!(filtered.num_rows(), expected_filtered);

    // Group-by cat: sums add up.
    let g = t
        .group_by(
            &["cat"],
            &[
                Agg::new("amount", AggOp::Sum),
                Agg::new("qty", AggOp::Sum),
                Agg::new("note", AggOp::Count),
            ],
        )
        .unwrap();
    assert_eq!(g.num_rows(), 8);
    let mut total_amount = 0.0f64;
    let mut total_qty = 0i64;
    for r in 0..8 {
        assert_eq!(g.get(r, "cat").unwrap(), Value::Str(format!("cat_{}", r)));
        if let Value::Float(x) = g.get(r, "sum_amount").unwrap() {
            total_amount += x;
        } else {
            panic!("expected float sum");
        }
        if let Value::Int(x) = g.get(r, "sum_qty").unwrap() {
            total_qty += x;
        } else {
            panic!("expected int sum");
        }
        assert_eq!(g.get(r, "count_note").unwrap(), Value::Int((n / 8) as i64));
    }
    let direct_amount: f64 = (0..n).map(|i| ((i * 7919) % 100000) as f64 / 100.0).sum();
    assert!((total_amount - direct_amount).abs() <= 1e-6 * direct_amount.abs());
    let direct_qty: i64 = (0..n).map(|i| ((i * 13) % 50 + 1) as i64).sum();
    assert_eq!(total_qty, direct_qty);

    // Sort multi-key desc/asc matches a simple reference sort.
    let sorted = t
        .sort_by(&[
            ("amount", SortOrder::Descending),
            ("id", SortOrder::Ascending),
        ])
        .unwrap();
    let mut ref_ids: Vec<usize> = (0..n).collect();
    ref_ids.sort_by(|&a, &b| {
        let ka = (a * 7919) % 100000;
        let kb = (b * 7919) % 100000;
        kb.cmp(&ka).then(a.cmp(&b))
    });
    let got_ids: Vec<i64> = (0..n)
        .map(|r| match sorted.get(r, "id").unwrap() {
            Value::Int(i) => i,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(
        got_ids,
        ref_ids.iter().map(|&i| i as i64).collect::<Vec<_>>()
    );

    // Inner join against a small lookup table.
    let right = Table::from_columns(vec![
        ("id", Column::from_ints(0..500i64)),
        (
            "bucket",
            Column::from_strs((0..500).map(|k| format!("b_{}", k % 10))),
        ),
    ])
    .unwrap();
    let joined = t.join(&right, &["id"], JoinType::Inner).unwrap();
    assert_eq!(joined.num_rows(), 500);
    assert_eq!(
        joined.column_names(),
        &["id", "cat", "region", "amount", "qty", "active", "note", "bucket"]
    );
    assert_eq!(joined.get(499, "bucket").unwrap(), Value::Str("b_9".into()));
}

#[test]
fn file_io_roundtrip() {
    let dir = std::env::temp_dir().join(format!(
        "nyx_data_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let t = Table::from_columns(vec![
        ("id", Column::from_opt_ints(vec![Some(1), None, Some(3)])),
        (
            "s",
            Column::from_opt_strs(vec![Some("a,b"), Some("c"), None]),
        ),
    ])
    .unwrap();
    let csv_path = dir.join("t.csv");
    t.write_csv_file(&csv_path).unwrap();
    let back = read_csv_file(&csv_path).unwrap();
    assert_eq!(rows_of(&back), rows_of(&t));

    let jsonl_path = dir.join("t.jsonl");
    t.write_jsonl_file(&jsonl_path).unwrap();
    let back2 = read_jsonl_file(&jsonl_path).unwrap();
    assert_eq!(back2.num_rows(), 3);
    assert_eq!(back2.column("s").unwrap().opt_str_at(0), Some("a,b"));
    assert_eq!(back2.get(1, "s").unwrap(), Value::Str("c".into()));
    assert_eq!(back2.get(2, "s").unwrap(), Value::Null);

    assert!(matches!(
        read_csv_file(dir.join("missing.csv")),
        Err(DataError::Io(_))
    ));
    assert!(matches!(
        read_jsonl_file(dir.join("missing.jsonl")),
        Err(DataError::Io(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
