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
    SourceFile::new(
        name.to_string(),
        src.to_string(),
        nyx_frontend::Dialect::Nyxo,
    )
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
    assert!(
        dump.contains("RecipApOk"),
        "missing runtime guard:\n{}",
        dump
    );
    assert!(
        dump.contains("RecipApSum"),
        "missing fast reciprocal sum:\n{}",
        dump
    );
    assert!(
        dump.contains("recip_guard"),
        "missing guard block:\n{}",
        dump
    );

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

#[test]
fn ai_scalar_cse_merges_duplicate_scalars_but_never_containers() {
    // Two identical scalar expressions in one block: `a * b` and `a * b + 3`
    // are each computed once after the AI-aware SSA pass, and the result is
    // unchanged.
    let src =
        "def f(a, b):\n    x = a * b + 3\n    y = a * b + 3\n    return x + y\nprint(f(3, 4))\n";
    let file = source("ai_cse.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty());
    let mut ir = nyx_runtime::native::lower::lower_module(&file, &parsed.module)
        .expect("lowering for CSE test");
    nyx_runtime::native::types::infer_types(&mut ir);
    nyx_runtime::native::opt::fold_pass(&mut ir);
    let reused = nyx_runtime::native::ai_opt::local_cse_pass(&mut ir);
    assert!(
        reused >= 2,
        "expected duplicate mul/add pairs to be merged, reused={}",
        reused
    );
    // f(3, 4) = 2 * (3 * 4 + 3) = 30.
    let expected = "30\n";
    let dump = optimize_dump(src);
    let fsec = dump
        .split("func ")
        .find(|s| s.starts_with("__fn_f "))
        .expect("f section in IR dump");
    let muls = fsec.matches("op: Mul").count();
    let adds = fsec.matches("op: Add").count();
    assert!(
        muls == 1 && adds == 2 && fsec.contains("op: Add, a: 4, b: 4"),
        "full pipeline should compute `a * b + 3` once and reuse it for `x + y` (mul={}, add={}):\n{}",
        muls,
        adds,
        fsec
    );
    if let Some(out) = aot_run("ai_cse", src) {
        assert_eq!(out, expected, "AI CSE changed program output");
    }

    // `list + list` allocates a fresh list in Python; two occurrences must
    // never be merged even though their SSA operands are identical.
    let alias_src = "a = [1]\nb = [2]\nx = a + b\ny = a + b\nx.append(3)\nprint(x, y)\n";
    let file = source("ai_cse_alias.nyx", alias_src);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty());
    let mut ir = nyx_runtime::native::lower::lower_module(&file, &parsed.module)
        .expect("lowering for alias test");
    nyx_runtime::native::types::infer_types(&mut ir);
    nyx_runtime::native::opt::fold_pass(&mut ir);
    let reused = nyx_runtime::native::ai_opt::local_cse_pass(&mut ir);
    assert_eq!(
        reused, 0,
        "container-producing expressions must not be common-subexpression eliminated"
    );
    // Native AOT does not lower `list + list` variables today (it is rejected
    // as an integer operation before optimization), so the AOT aliasing check
    // uses `.copy()`, which the native subset supports. The interpreter run of
    // the full `a + b` program above is covered by the AI runtime test cases.
    let copy_src = "xs = [1]\nx = xs.copy()\ny = xs.copy()\nx.append(3)\nprint(xs, x, y)\n";
    if let Some(out) = aot_run("ai_cse_copy", copy_src) {
        assert_eq!(out, "[1] [1, 3] [1]\n", "container aliasing was broken");
    }
}

#[test]
fn ai_float_region_lowers_to_nyx_aig_and_matches_native_values() {
    use nyx_aig::exec::Executor;
    use nyx_aig::opt as aig_opt;
    use nyx_tensor::{DType, Tensor};

    let src = "def poly(x, y):\n    return (x * x + y * y) * 0.5 + x * y - (x + y) / (x - y + 3.0)\nprint(int(poly(1.5, 2.5) * 1000000.0))\n";
    let file = source("ai_region.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(parsed.diagnostics.is_empty());
    let ir = nyx_runtime::native::lower_and_optimize(&file, &parsed.module)
        .expect("lowering for float region test");
    let f = ir
        .funcs
        .iter()
        .find(|f| f.name.contains("poly"))
        .unwrap_or_else(|| {
            panic!(
                "poly function missing: {:?}",
                ir.funcs.iter().map(|f| &f.name).collect::<Vec<_>>()
            )
        });
    let root = match &f.blocks[f.entry].term {
        nyx_runtime::native::ir::Term::Return(Some(rv)) => *rv,
        other => panic!("unexpected entry terminator {:?}", other),
    };
    let region = nyx_runtime::native::ai_opt::extract_float_region(f, root)
        .expect("float polynomial should lower into nyx_aig");
    assert_eq!(region.inputs.len(), 2, "two float parameters expected");
    assert_eq!(region.graph.input_ids().len(), 2);

    // Reference values computed in plain Rust f64.
    let samples = [(1.5f64, 2.5f64), (-0.3, 4.25), (10.0, 10.0), (2.0, -7.5)];
    let expected = |x: f64, y: f64| (x * x + y * y) * 0.5 + x * y - (x + y) / (x - y + 3.0);
    let (xv, yv) = (region.inputs[0].1, region.inputs[1].1);
    let mut exec = Executor::new();
    for (x, y) in samples {
        let x_t = Tensor::scalar(x, DType::F64);
        let y_t = Tensor::scalar(y, DType::F64);
        let args = [x_t.clone(), y_t.clone()];
        let _ = (xv, yv);
        // Inputs are passed in graph input order: both are the two parameters.
        let before = exec
            .run(&region.graph, &args)
            .expect("reference region executes");
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].item_f64().unwrap(), expected(x, y));
    }

    // The AI graph optimizer folds/fuses the region without changing values.
    let mut optimized = region.graph.clone();
    let report = aig_opt::optimize(&mut optimized);
    assert!(
        report.nodes_after < report.nodes_before,
        "expected elementwise fusion/CSE to shrink the region: {} -> {}",
        report.nodes_before,
        report.nodes_after
    );
    assert!(report.fused_groups >= 1);
    for (x, y) in samples {
        let args = [Tensor::scalar(x, DType::F64), Tensor::scalar(y, DType::F64)];
        let after = exec
            .run(&optimized, &args)
            .expect("optimized region executes");
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].item_f64().unwrap(), expected(x, y));
    }

    // The planner aggregates the same region with memory and kernel plans.
    let (agg, plans) = nyx_runtime::native::ai_opt::plan_module_regions(&ir);
    assert!(
        agg.regions >= 1,
        "expected at least one planned float region"
    );
    assert!(agg.nodes_after < agg.nodes_before);
    let plan = plans
        .iter()
        .find(|p| p.func.contains("poly"))
        .expect("poly region plan present");
    assert_eq!(plan.inputs, 2);
    assert!(plan.fused_groups >= 1);
    assert!(
        !plan.kernels.is_empty(),
        "kernel selector returned no kernels"
    );
    assert!(plan.peak_bytes > 0 && plan.naive_bytes >= plan.peak_bytes);

    // End-to-end native binary output matches the interpreter arithmetic.
    let expected_out = format!("{}\n", (expected(1.5, 2.5) * 1_000_000.0) as i64);
    if let Some(out) = aot_run("ai_region", src) {
        assert_eq!(out, expected_out);
    }
}

#[test]
fn ai_passes_preserve_ordinary_program_outputs() {
    // Programs exercising floats, integer division/modulo, BigInt promotion,
    // strings and aliasing containers. The AI-aware pass runs on all of them.
    let float_src = "def area(r):\n    return 3.14159 * r * r + r / 2.0 - 1.0\ntotal = 0.0\nfor i in range(1, 6):\n    total = total + area(float(i))\nprint(int(total * 1000000.0))\n";
    let mut expected_total = 0.0f64;
    for i in 1..=5 {
        let r = i as f64;
        expected_total += 3.14159 * r * r + r / 2.0 - 1.0;
    }
    let float_expected = format!("{}\n", (expected_total * 1_000_000.0) as i64);
    if let Some(out) = aot_run("ai_preserve_float", float_src) {
        assert_eq!(out, float_expected);
    }

    let int_src = "def mix(a, b):\n    q = a // b\n    r = a % b\n    p = a ** 2 + b ** 2\n    return q * 1000 + r + (p // 3)\ntotal = 0\nfor i in range(1, 20):\n    total = total + mix(i * 7 + 1, i + 3)\nprint(total)\n";
    let mut expected_int = 0i64;
    for i in 1..20i64 {
        let a = i * 7 + 1;
        let b = i + 3;
        let q = a.div_euclid(b);
        let r = a.rem_euclid(b);
        let p = a * a + b * b;
        expected_int += q * 1000 + r + p / 3;
    }
    let int_expected = format!("{}\n", expected_int);
    if let Some(out) = aot_run("ai_preserve_int", int_src) {
        assert_eq!(out, int_expected);
    }

    let str_src = "def join(a, b):\n    x = a + b + '!'\n    y = a + b + '!'\n    return x + '|' + y\nprint(join('ny', 'xo'))\n";
    if let Some(out) = aot_run("ai_preserve_str", str_src) {
        assert_eq!(out, "nyxo!|nyxo!\n");
    }
}

fn optimize_result(src: &str) -> Result<String, String> {
    let file = source("test.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse diagnostics: {:?}",
        parsed.diagnostics
    );
    let ir = nyx_runtime::native::lower_and_optimize(&file, &parsed.module)?;
    Ok(nyx_runtime::native::dump_ir(&ir))
}

fn interp_stdout(src: &str) -> String {
    let file = source("interp.nyx", src);
    let parsed = nyx_frontend::parse(&file);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse diagnostics: {:?}",
        parsed.diagnostics
    );
    let mut interp = nyx_runtime::Interp::new(file.clone());
    interp
        .run_body(&parsed.module.body)
        .unwrap_or_else(|e| panic!("interpreter failed: {:?}", e));
    String::from_utf8_lossy(&interp.stdout).replace("\r\n", "\n")
}

#[test]
fn p3_aot_tensor_static_validation_rejects_known_errors() {
    let cases: &[(&str, &str)] = &[
        (
            "from nyx_ai import Tensor\nx = Tensor([[1.0, 2.0], [3.0, 4.0]])\ny = x.reshape([3, 2])\nprint(y.shape)\n",
            "cannot reshape",
        ),
        (
            "from nyx_ai import Tensor\nx = Tensor([[1.0, 2.0], [3.0, 4.0]])\ny = Tensor([[1.0, 2.0, 3.0]])\nprint((x @ y).shape)\n",
            "matmul dimension mismatch",
        ),
        (
            "from nyx_ai import Tensor\nx = Tensor([1.0, 2.0, 3.0])\nprint(x[5].item())\n",
            "index 5 out of range",
        ),
        (
            "from nyx_ai import Tensor\nx = Tensor([1.0, 2.0, 3.0])\nx[0] = 4.0\nprint(x.tolist())\n",
            "tensors do not support item assignment",
        ),
        (
            "from nyx_ai import Tensor\nx = Tensor([1.0, 2.0, 3.0])\nprint((x + Tensor([1.0, 2.0])).tolist())\n",
            "broadcast",
        ),
        (
            "from nyx_ai import arange\nprint(arange(5).tolist())\n",
            "missing required argument: 'end'",
        ),
        (
            "from nyx_ai import zeros\nprint(zeros([-1, 2]).shape)\n",
            "non-negative",
        ),
        (
            "from nyx_ai import Tensor\nx = Tensor([[1.0, 2.0], [3.0, 4.0]])\nprint(x.permute([0, 0]).shape)\n",
            "invalid permutation",
        ),
        (
            "from nyx_ai import Tensor\nx = Tensor([1.0, 2.0])\nprint(x.t().shape)\n",
            "T requires a 2-D tensor",
        ),
        (
            "from nyx_ai import Tensor\nx = Tensor([1.0, 2.0])\nprint(x.cuda().tolist())\n",
            "unsupported device",
        ),
        (
            "from nyx_ai import Tensor, to_device\nx = Tensor([1.0, 2.0])\nprint(to_device(x, 'cuda:0').tolist())\n",
            "unsupported device",
        ),
        (
            "from nyx_ai import Tensor, exp\nx = Tensor([1.0])\nprint(exp(x, 1.0).tolist())\n",
            "",
        ),
    ];
    for (i, (src, needle)) in cases.iter().enumerate() {
        let got = optimize_result(src);
        if needle.is_empty() {
            // The eager runtime ignores extra positional arguments on unary
            // elementwise calls, so the compiler must accept them too.
            assert!(
                got.is_ok(),
                "case {} should be accepted: {:?}",
                i,
                got.err()
            );
        } else {
            let err = match got {
                Ok(_) => panic!("case {} should be rejected (expected '{}')", i, needle),
                Err(e) => e,
            };
            assert!(
                err.contains(needle),
                "case {} error {:?} did not contain {:?}",
                i,
                err,
                needle
            );
        }
    }
}

#[test]
fn p3_aot_tensor_device_and_introspection_fold() {
    let src = r#"from nyx_ai import Tensor, cuda_available, gpu_available, to_device
x = Tensor([[1.0, 2.0], [3.0, 4.0]])
if cuda_available():
    y = x.to("cuda:0")
else:
    y = x.cpu() * 2.0 + 1.0
if gpu_available():
    z = to_device(x, "cuda:0")
else:
    z = to_device(x, "cpu").relu()
print(y.shape, y.ndim, y.numel, y.dtype, y.device, y.tolist())
print(z.tolist(), z.size(1))
"#;
    let dump = optimize_dump(src);
    assert!(
        !dump.contains("cuda_available") && !dump.contains("gpu_available"),
        "device queries should be folded away:\n{}",
        dump
    );
    assert!(
        !dump.contains("method: \"cpu\"") && !dump.contains("term: Branch"),
        "cpu copies and constant branches should be folded:\n{}",
        dump
    );
    assert!(
        dump.contains("ops: [Input(0), Relu]"),
        "cpu to_device should fold to its input before relu fusion:\n{}",
        dump
    );
    assert!(dump.contains("ConstInt(4)"), "numel should fold:\n{}", dump);
    assert!(
        dump.contains("ConstStr(\"float32\")"),
        "dtype should fold:\n{}",
        dump
    );
    assert!(
        dump.contains("ConstStr(\"cpu\")"),
        "device should fold:\n{}",
        dump
    );
    assert!(
        dump.contains("AiFused"),
        "elementwise chain should fuse:\n{}",
        dump
    );
    if let Some(out) = aot_run("p3_device", src) {
        assert_eq!(
            out,
            "(2, 2) 2 4 float32 cpu [[3.0, 5.0], [7.0, 9.0]]\n[[1.0, 2.0], [3.0, 4.0]] 2\n"
        );
    }

    // A constant-false device branch is eliminated before validation; a live
    // CUDA request is still rejected at compile time.
    let dead = "from nyx_ai import Tensor, cuda_available\nx = Tensor([1.0, 2.0])\nif cuda_available():\n    x.cuda()\nprint((x * 2.0).tolist())\n";
    assert!(optimize_result(dead).is_ok());
    if let Some(out) = aot_run("p3_dead_cuda", dead) {
        assert_eq!(out, "[2.0, 4.0]\n");
    }
    let live = "from nyx_ai import Tensor, default_seed\nx = Tensor([1.0, 2.0])\nif default_seed() > 0:\n    x.cuda()\nprint(x.tolist())\n";
    let err = optimize_result(live).expect_err("live cuda branch must be rejected");
    assert!(err.contains("unsupported device"), "{}", err);
}

#[test]
fn p3_aot_tensor_fusion_ir_and_exact_parity() {
    let src = r#"from nyx_ai import Tensor, relu, sigmoid, gelu, leaky_relu, clamp, maximum, minimum, add, neg, abs as aiabs
x = Tensor([[1.0, -2.0], [3.0, -4.0]])
col = Tensor([[1.0], [2.0]])
row = Tensor([10.0, 20.0])
y = (x * 2.0 + 1.0).relu()
z = (col + row) * 0.5 - col
w = (2.0 - x) * 0.5 + (-x)
u = x ** 2.0 - 2.0 * x + 1.0
v = clamp(leaky_relu(gelu(x), 0.1), -1.0, 2.0)
r = maximum(x, row) + minimum(x, row)
m = add(x, x) * 2.0 + aiabs(neg(x))
p = x + (1.0 + 2.0 * 3.0) / 4.0
q = x.clamp(min=-1.0).clamp(max=2.0)
print(y.shape, y.tolist())
print(z.shape, z.tolist())
print(w.tolist())
print(u.tolist())
print(v.tolist())
print(r.tolist())
print(m.tolist())
print(p.tolist())
print(q.tolist())
"#;
    let dump = optimize_dump(src);
    assert!(
        dump.contains("AiFused"),
        "expected fused regions:\n{}",
        dump
    );
    assert!(
        dump.contains("ops: [Input(0), Const(2.0), Mul, Const(1.0), Add, Relu]"),
        "expected fused mul/add/relu program:\n{}",
        dump
    );
    assert!(
        dump.contains("Clamp(-1.0, 2.0)"),
        "expected clamp in fused program:\n{}",
        dump
    );
    if let Some(out) = aot_run("p3_fusion_exact", src) {
        assert_eq!(out, interp_stdout(src));
    }

    // Reflected scalar div/pow and scalar maximum/minimum are excluded from
    // fusion because the eager runtime evaluates them in double precision.
    let excluded = r#"from nyx_ai import Tensor, maximum, minimum
x = Tensor([0.0, -0.0, 1.0, -2.0, 3.0])
a = (2.0 - x).tolist()
b = (2.0 / x).tolist()
c = maximum(2.0, x).tolist()
print(a, b, c)
"#;
    let dump = optimize_dump(excluded);
    assert!(
        dump.contains("AiCall { name: \"maximum\""),
        "scalar maximum must stay eager:\n{}",
        dump
    );
    if let Some(out) = aot_run("p3_reflected", excluded) {
        assert_eq!(out, interp_stdout(excluded));
    }
}

#[test]
fn p3_aot_tensor_fusion_edges_and_transcendentals() {
    // Non-finite values, signed zeros, zero-sized shapes, dynamic scalars and
    // transcendental chains must all compile and preserve eager results
    // (transcendentals are compared against the interpreter by value later;
    // here only deterministic structure/values are asserted).
    let edges = r#"from nyx_ai import Tensor, zeros, relu, clamp, default_seed
x = Tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0])
print((x * 2.0 + 1.0).tolist())
print(relu(x).tolist(), clamp(x, -1.0, 1.0).tolist())
print((-x).tolist())
print((x / Tensor([0.0, 2.0, 3.0, 0.0, 0.0])).tolist())
z = zeros([0, 3]) * 2.0 + 1.0
print(z.shape, z.ndim, z.numel, z.tolist())
s = default_seed() + 1
d = Tensor([1.0, 2.0]) * s + 1.0
print(d.shape, d.tolist())
"#;
    if let Some(out) = aot_run("p3_edges", edges) {
        assert_eq!(out, interp_stdout(edges));
    }

    let trans = r#"from nyx_ai import Tensor, exp, log, sigmoid, tanh, gelu, leaky_relu
x = Tensor([[0.5, -0.25], [8.0, -0.0]])
a = exp(x * 0.1).log().abs()
b = x.relu().mul(3.0).sigmoid() + tanh(x) - gelu(x, approximate="tanh")
c = leaky_relu(x.clamp(-1.0, 2.0), 0.2)
print(a.shape, a.dtype)
print(b.shape, b.dtype)
print(c.shape, c.dtype)
"#;
    let dump = optimize_dump(trans);
    assert!(
        dump.contains("AiFused"),
        "transcendental chain should fuse:\n{}",
        dump
    );
    if let Some(out) = aot_run("p3_trans", trans) {
        assert_eq!(out, "(2, 2) float32\n(2, 2) float32\n(2, 2) float32\n");
    }
}
