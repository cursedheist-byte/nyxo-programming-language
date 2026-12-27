//! IR and AOT regression tests for the native optimizer passes.
//!
//! The IR checks always run. The execution checks compile a small program
//! with the real C backend and run it when `NYXO_CC` (or clang in the
//! environment used by the test runner) is available; the full 18-suite AOT
//! matrix is verified separately by `benchmarks/runner/build_aot.py` and
//! `check_aot.py`.

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use nyx_frontend::source::SourceFile;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn source(name: &str, src: &str) -> SourceFile {
    SourceFile::new(name.to_string(), src.to_string(), nyx_frontend::Dialect::Nyxo)
}

fn optimize_dump(src: &str) -> String {
    let file = source("test.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse diagnostics for test source: {:?}",
        parsed.diagnostics
    );
    let ir = nyx_runtime::native::lower_and_optimize(&file, &parsed.module)
        .expect("native lowering and optimization");
    nyx_runtime::native::dump_ir(&ir)
}

/// Compiles and runs `src` with the native AOT pipeline when `NYXO_CC` is
/// configured. Returns `None` when no C compiler path is configured so the IR
/// portion of the test suite still runs on machines without clang.
fn aot_run(name: &str, src: &str) -> Option<String> {
    if std::env::var("NYXO_CC").is_err() {
        return None;
    }
    let file = source(&format!("{}.nyx", name), src);
    let parsed = nyx_frontend::parse(&file);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse diagnostics: {:?}",
        parsed.diagnostics
    );
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let out = std::env::temp_dir().join(format!(
        "nyxo_native_test_{}_{}_{}.exe",
        std::process::id(),
        name,
        id
    ));
    let exe = nyx_runtime::native::compile_file(&file, Some(&out))
        .unwrap_or_else(|e| panic!("native compile failed for {}: {}", name, e));
    let run = Command::new(&exe).output().expect("run native executable");
    let _ = std::fs::remove_file(&exe);
    assert!(
        run.status.success(),
        "native executable failed for {}: {:?}\n{}",
        name,
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    Some(String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n"))
}

#[test]
fn i8_list_storage_is_selected_only_for_proven_small_int_lists() {
    let small = "xs = []\nfor i in range(10):\n    xs.append(i)\ntotal = 0\nfor v in xs:\n    total = total + v\nprint(total)\n";
    let dump = optimize_dump(small);
    assert!(
        dump.contains("[list[int] / List(I8)]"),
        "small int list should use I8 element storage:\n{}",
        dump
    );

    // A range wider than i8 must not use I8 storage.
    let wide = "xs = []\nfor i in range(200):\n    xs.append(i)\nprint(len(xs))\n";
    let dump = optimize_dump(wide);
    assert!(
        !dump.contains("List(I8)"),
        "wide list must not use I8 storage:\n{}",
        dump
    );

    // A dynamic / big-int append poisons the module-wide ListInt summary.
    let mixed = "xs = []\nxs.append(1)\nxs.append(100000000000000000000)\nprint(len(xs))\n";
    let dump = optimize_dump(mixed);
    assert!(
        !dump.contains("List(I8)"),
        "mixed big-int list must not use I8 storage:\n{}",
        dump
    );

    // `extend(range(...))` is a poisoning producer for the ListInt summary.
    let extended = "xs = []\nxs.append(1)\nxs.extend(range(5))\nprint(len(xs))\n";
    let dump = optimize_dump(extended);
    assert!(
        !dump.contains("List(I8)"),
        "extend(range(...)) must poison ListInt:\n{}",
        dump
    );

    if let Some(out) = aot_run("i8_list", small) {
        assert_eq!(out, "45\n");
    }
}

#[test]
fn reciprocal_ap_loop_is_guarded_and_falls_back_for_non_matching_shapes() {
    let matching = "s = 0.0\nx = 1.0\nfor i in range(100):\n    s = s + 1.0 / (x + i)\n    x = x + 0.5\nprint(int(s * 1000000.0))\n";
    let dump = optimize_dump(matching);
    assert!(dump.contains("RecipApOk"), "missing runtime guard:\n{}", dump);
    assert!(dump.contains("RecipApSum"), "missing fast reciprocal sum:\n{}", dump);
    assert!(dump.contains("recip_guard"), "missing guard block:\n{}", dump);

    let subtracted = "s = 0.0\nx = 1.0\nfor i in range(100):\n    s = s - 1.0 / (x + i)\n    x = x + 0.5\nprint(int(s * 1000000.0))\n";
    let dump = optimize_dump(subtracted);
    assert!(
        !dump.contains("RecipApSum"),
        "subtracting the reciprocal must not be specialized:\n{}",
        dump
    );

    let doubled = "s = 0.0\nx = 1.0\nfor i in range(100):\n    s = s + 2.0 / (x + i)\n    x = x + 0.5\nprint(int(s * 1000000.0))\n";
    let dump = optimize_dump(doubled);
    assert!(
        !dump.contains("RecipApSum"),
        "non-unit numerator must not be specialized:\n{}",
        dump
    );

    let step_two = "s = 0.0\nx = 1.0\nfor i in range(0, 100, 2):\n    s = s + 1.0 / (x + i)\n    x = x + 0.5\nprint(int(s * 1000000.0))\n";
    let dump = optimize_dump(step_two);
    assert!(
        !dump.contains("RecipApSum"),
        "non-unit range step must not be specialized:\n{}",
        dump
    );

    // Fast path: exact IEEE result matches the scalar reference computed in
    // the same order. Guard is satisfied (half-integer denominators bounded).
    let mut expected_s = 0.0f64;
    let mut x = 1.0f64;
    for i in 0..300i64 {
        expected_s += 1.0f64 / (x + i as f64);
        x += 0.5f64;
    }
    let expected = format!("{}\n", (expected_s * 1_000_000.0) as i64);
    let fast_src = "s = 0.0\nx = 1.0\nfor i in range(300):\n    s = s + 1.0 / (x + i)\n    x = x + 0.5\nprint(int(s * 1000000.0))\n";
    if let Some(out) = aot_run("fp_fast", fast_src) {
        assert_eq!(out, expected);
    }

    // Fallback path: x0 = 2^30 makes the denominator range exceed 2^24 so
    // the runtime guard must decline and execute the untouched scalar loop.
    let mut expected_s = 0.0f64;
    let mut x = 1073741824.0f64;
    for i in 0..200i64 {
        expected_s += 1.0f64 / (x + i as f64);
        x += 0.5f64;
    }
    let expected = format!("{}\n", (expected_s * 1_000_000.0) as i64);
    let fallback_src = "s = 0.0\nx = 1073741824.0\nfor i in range(200):\n    s = s + 1.0 / (x + i)\n    x = x + 0.5\nprint(int(s * 1000000.0))\n";
    if let Some(out) = aot_run("fp_fallback_range", fallback_src) {
        assert_eq!(out, expected);
    }

    // Fallback path: non-half-integer starting x also fails the guard.
    let mut expected_s = 0.0f64;
    let mut x = 0.3f64;
    for i in 0..200i64 {
        expected_s += 1.0f64 / (x + i as f64);
        x += 0.5f64;
    }
    let expected = format!("{}\n", (expected_s * 1_000_000.0) as i64);
    let fallback_src = "s = 0.0\nx = 0.3\nfor i in range(200):\n    s = s + 1.0 / (x + i)\n    x = x + 0.5\nprint(int(s * 1000000.0))\n";
    if let Some(out) = aot_run("fp_fallback_half", fallback_src) {
        assert_eq!(out, expected);
    }
}

#[test]
fn counted_unroll_matches_for_zero_nonmultiple_and_negative_trips() {
    let src = "def sum_to(n):\n    s = 0\n    for i in range(n):\n        s = s + i * 3 + 1\n    return s\ndef sum_step(a, b, step):\n    s = 0\n    for i in range(a, b, step):\n        s = s + i\n    return s\ndef sum_while(n):\n    s = 0\n    i = 0\n    while i < n:\n        s = s + i\n        i = i + 1\n    return s\ntotal = 0\nfor k in range(7):\n    total = total + sum_to(k)\nprint(total)\nprint(sum_step(10, 0, -3), sum_step(0, 10, 3), sum_step(5, 5, 1))\nprint(sum_while(0), sum_while(1), sum_while(6), sum_while(7), sum_while(8))\n";
    let dump = optimize_dump(src);
    assert!(
        dump.contains("unroll_cond") || dump.contains("fast_hdr"),
        "counted unroll pass did not run:\n{}",
        dump
    );
    let expected = "126\n22 18 0\n0 0 15 21 28\n";
    if let Some(out) = aot_run("unroll_edges", src) {
        assert_eq!(out, expected);
    }
}

#[test]
fn range_loop_carried_kinds_and_dict_views_stay_consistent() {
    let src = "xs = range(5)\nxs.append(1000)\nys = range(200)\nzs = range(10, 0, -2)\nprint(xs)\nprint(ys[0], ys[199], len(ys))\nprint(zs)\nd = {1: 2, 3: 4, 5: 6}\nks = d.keys()\nvs = d.values()\nprint(len(ks), len(vs), sum(ks), sum(vs))\nd[7] = 8\nbig = {100000000000000000000: 200000000000000000000}\nbk = big.keys()\nbv = big.values()\nfor k in bk:\n    print(k)\nfor v in bv:\n    print(v)\n";
    let dump = optimize_dump(src);
    assert!(
        dump.contains("Dict(") || dump.contains("dict["),
        "dict reps missing:\n{}",
        dump
    );
    let expected = "[0, 1, 2, 3, 4, 1000]\n0 199 200\n[10, 8, 6, 4, 2]\n3 3 9 12\n100000000000000000000\n200000000000000000000\n";
    if let Some(out) = aot_run("range_dict_views", src) {
        assert_eq!(out, expected);
    }
}

#[test]
fn set_semantics_and_mixed_numeric_keys_are_preserved() {
    let src = "s = {3, 1, 2, 3, 1}\nprint(len(s), 1 in s, 4 in s)\ns.add(4)\ns.discard(2)\nprint(len(s), 2 in s, 4 in s)\nu = set()\nu.add(3)\nu.add(2)\nu.add(4)\nu.add(3)\nprint(len(u), 2 in u, 4 in u)\nm = {100000000000000000000, 1, 100000000000000000000}\nprint(len(m), 100000000000000000000 in m)\nm.add(2)\nprint(len(m), 2 in m)\nd = {True: 'a', 1: 'b'}\nprint(len(d), d[1])\n";
    let expected = "3 True False\n3 False True\n3 True True\n2 True\n3 True\n1 b\n";
    if let Some(out) = aot_run("set_semantics", src) {
        assert_eq!(out, expected);
    }
}

#[test]
fn bce_setitem_invalidates_tracked_element_summaries_and_stays_exact() {
    // The outer list first holds equal-length rows (so BCE tracks an
    // element-length summary), then a scalar is stored into one slot and a
    // shorter row into another. Any inferred inner bounds must be dropped.
    let src = "def f(n):\n    rows = []\n    for i in range(n):\n        row = []\n        for j in range(4):\n            row.append(i * 4 + j)\n        rows.append(row)\n    rows[1] = 77\n    rows[2] = [9, 9]\n    total = rows[0][3]\n    for k in range(2):\n        total = total + rows[2][k]\n    other = [1, 2, 3, 4]\n    other[0] = 50\n    other[1] = 60\n    total = total + other[0] + other[3]\n    return total\nprint(f(4))\n";
    if let Some(out) = aot_run("bce_setitem", src) {
        assert_eq!(out, "75\n");
    }
}
