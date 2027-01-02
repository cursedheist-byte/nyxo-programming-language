//! Strict bit-exact parity tests for the fused `matmul_bias_act` tensor op and
//! the bias+activation GEMM epilogues in `nyx_tensor::cpu`.
//!
//! Every test compares the fused result (`to_bits`) with the unfused
//! `matmul_bias` followed by the corresponding standalone activation op, over
//! every F32 GEMM path (packed panels, dense with column tails, transposed A/B,
//! arbitrary strided copies, packed-X linear), the scalar `k == 0` epilogue,
//! fallback dtypes/layouts, and special IEEE-754 values (NaN payloads, signed
//! zeros, infinities, subnormals).

use nyx_tensor::cpu;
use nyx_tensor::ops::*;
use nyx_tensor::*;

const ALL_ACTS: [F32UnaryOp; 10] = [
    F32UnaryOp::Neg,
    F32UnaryOp::Abs,
    F32UnaryOp::Sqrt,
    F32UnaryOp::Exp,
    F32UnaryOp::Log,
    F32UnaryOp::Tanh,
    F32UnaryOp::Sigmoid,
    F32UnaryOp::Relu,
    F32UnaryOp::Gelu,
    F32UnaryOp::Silu,
];

fn apply_unfused(y: &Tensor, act: F32UnaryOp) -> Tensor {
    match act {
        F32UnaryOp::Neg => neg(y).unwrap(),
        F32UnaryOp::Abs => abs(y).unwrap(),
        F32UnaryOp::Sqrt => sqrt(y).unwrap(),
        F32UnaryOp::Exp => exp(y).unwrap(),
        F32UnaryOp::Log => log(y).unwrap(),
        F32UnaryOp::Tanh => tanh(y).unwrap(),
        F32UnaryOp::Sigmoid => sigmoid(y).unwrap(),
        F32UnaryOp::Relu => relu(y).unwrap(),
        F32UnaryOp::Gelu => gelu(y, false).unwrap(),
        F32UnaryOp::Silu => silu(y).unwrap(),
    }
}

fn assert_bitwise(got: &Tensor, want: &Tensor, ctx: &str) {
    assert_eq!(got.shape(), want.shape(), "{ctx}: shape");
    assert_eq!(got.dtype(), want.dtype(), "{ctx}: dtype");
    match got.dtype() {
        DType::F32 => {
            let g = got.to_vec_f32();
            let w = want.to_vec_f32();
            assert_eq!(g.len(), w.len(), "{ctx}: len");
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{ctx}: element {i}: got {a:?} ({:08x}) want {b:?} ({:08x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
        DType::F64 => {
            let g = got.to_vec_f64();
            let w = want.to_vec_f64();
            assert_eq!(g.len(), w.len(), "{ctx}: len");
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{ctx}: element {i}: got {a:?} want {b:?}"
                );
            }
        }
        other => {
            let g = got.to_vec_f64();
            let w = want.to_vec_f64();
            assert_eq!(g, w, "{ctx}: {other} values");
        }
    }
}

fn lcg_f32(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
        v.push(u * 2.0 - 1.0);
    }
    Tensor::from_slice_f32(shape, &v).unwrap()
}

fn lcg_f64(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0FED_CBA9_8765_4321;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
        v.push(u * 2.0 - 1.0);
    }
    Tensor::from_slice_f64(shape, &v).unwrap()
}

fn assert_matches_unfused(a: &Tensor, b: &Tensor, bias: &Tensor, act: F32UnaryOp, ctx: &str) {
    let got = matmul_bias_act(a, b, bias, act);
    let want = matmul_bias(a, b, bias).map(|y| apply_unfused(&y, act));
    match (got, want) {
        (Ok(g), Ok(w)) => assert_bitwise(&g, &w, ctx),
        (Err(ge), Err(we)) => assert_eq!(ge.to_string(), we.to_string(), "{ctx}: error"),
        (g, w) => panic!(
            "{ctx}: diverged: got {:?} want {:?}",
            g.map(|t| (t.shape().to_vec(), t.dtype())),
            w.map(|t| (t.shape().to_vec(), t.dtype()))
        ),
    }
}

#[test]
fn matmul_bias_act_matches_unfused_on_all_f32_gemm_paths() {
    // Packed-panel path (n % 16 == 0, weight >= 8 KiB) with 6/4/2/1-row
    // microkernel remainders and parallel row bands.
    for &(m, k, n) in &[
        (1usize, 32usize, 64usize),
        (2, 32, 64),
        (3, 32, 64),
        (4, 32, 64),
        (5, 32, 48),
        (7, 32, 64),
        (10, 32, 64),
        (11, 32, 48),
        (17, 48, 48),
        (70, 32, 64),
        (130, 32, 64),
        (32, 256, 512),
        (32, 512, 256),
    ] {
        let a = lcg_f32(&[m, k], 100 + m as u64 * 7 + k as u64);
        let b = lcg_f32(&[k, n], 101 + n as u64 * 3 + k as u64);
        let bias = lcg_f32(&[n], 102 + m as u64 + n as u64);
        let bias2 = bias.reshape(&[1, n]).unwrap();
        let acts: &[F32UnaryOp] = if m >= 32 { &ALL_ACTS } else { &ALL_ACTS };
        for &act in acts {
            assert_matches_unfused(
                &a,
                &b,
                &bias,
                act,
                &format!("packed {m}x{k}x{n} bias[n] {act:?}"),
            );
            assert_matches_unfused(
                &a,
                &b,
                &bias2,
                act,
                &format!("packed {m}x{k}x{n} bias[1,n] {act:?}"),
            );
        }
    }

    // Unpacked dense path with column tails: 8-column AVX tiles plus scalar
    // column tails and scalar rows.
    for &(m, k, n) in &[
        (1usize, 7usize, 13usize),
        (2, 5, 1),
        (3, 9, 7),
        (4, 11, 8),
        (5, 13, 9),
        (6, 17, 15),
        (7, 19, 16),
        (8, 21, 24),
        (9, 23, 27),
        (13, 31, 33),
        (64, 9, 17),
        (67, 33, 100),
    ] {
        let a = lcg_f32(&[m, k], 200 + m as u64 * 5 + n as u64);
        let b = lcg_f32(&[k, n], 201 + k as u64 * 11 + n as u64);
        let bias = lcg_f32(&[n], 202 + m as u64 * 3);
        let bias2 = bias.reshape(&[1, n]).unwrap();
        for &act in &ALL_ACTS {
            assert_matches_unfused(
                &a,
                &b,
                &bias,
                act,
                &format!("dense {m}x{k}x{n} bias[n] {act:?}"),
            );
            assert_matches_unfused(
                &a,
                &b,
                &bias2,
                act,
                &format!("dense {m}x{k}x{n} bias[1,n] {act:?}"),
            );
        }
    }

    // Transposed A view (`strides == [1, m]`) through the packed path.
    let (m, k, n) = (9usize, 32usize, 64usize);
    let a_t = lcg_f32(&[k, m], 300).transpose(0, 1).unwrap();
    assert!(!a_t.is_contiguous());
    let b = lcg_f32(&[k, n], 301);
    let bias = lcg_f32(&[n], 302);
    for &act in &ALL_ACTS {
        assert_matches_unfused(&a_t, &b, &bias, act, &format!("A-transposed {act:?}"));
    }

    // Transposed B view (`strides == [1, k]`, n % 16 == 0) through the
    // transposed packed-panel cache path.
    let b_t = lcg_f32(&[n, k], 303).transpose(0, 1).unwrap();
    assert!(!b_t.is_contiguous());
    let a = lcg_f32(&[m, k], 304);
    for &act in &ALL_ACTS {
        assert_matches_unfused(&a, &b_t, &bias, act, &format!("B-transposed {act:?}"));
    }

    // Arbitrary non-contiguous layouts copy inside the F32 path.
    let a_wide_t = lcg_f32(&[k, m + 3], 305).transpose(0, 1).unwrap();
    let a_bad = a_wide_t.slice(&[(0, m), (0, k)]).unwrap();
    assert!(!a_bad.is_contiguous());
    let b_wide_t = lcg_f32(&[n + 2, k], 306).transpose(0, 1).unwrap();
    let b_bad = b_wide_t.slice(&[(0, k), (0, n)]).unwrap();
    assert!(!b_bad.is_contiguous());
    for &act in &ALL_ACTS {
        assert_matches_unfused(&a_bad, &b, &bias, act, &format!("A-copy {act:?}"));
        assert_matches_unfused(&a, &b_bad, &bias, act, &format!("B-copy {act:?}"));
    }

    // Offset contiguous slices exercise storage offsets for A, B and bias.
    let a_big = lcg_f32(&[m + 4, k], 307);
    let a_slice = a_big.slice(&[(2, 2 + m), (0, k)]).unwrap();
    let b_big = lcg_f32(&[k + 5, n], 308);
    let b_slice = b_big.slice(&[(3, 3 + k), (0, n)]).unwrap();
    let bias_big = lcg_f32(&[n + 7], 309);
    let bias_slice = bias_big.slice(&[(4, 4 + n)]).unwrap();
    assert!(a_slice.is_contiguous() && b_slice.is_contiguous() && bias_slice.is_contiguous());
    let bias_row_big = lcg_f32(&[3, n], 310);
    let bias_row = bias_row_big.slice(&[(1, 2), (0, n)]).unwrap();
    for &act in &ALL_ACTS {
        assert_matches_unfused(
            &a_slice,
            &b_slice,
            &bias_slice,
            act,
            &format!("offset slices bias[n] {act:?}"),
        );
        assert_matches_unfused(
            &a_slice,
            &b_slice,
            &bias_row,
            act,
            &format!("offset slices bias[1,n] {act:?}"),
        );
    }

    // Non-contiguous [1, n] bias view falls back to unfused add+activation.
    let bias_nc_base = lcg_f32(&[n, 3], 311).transpose(0, 1).unwrap();
    let bias_nc = bias_nc_base.slice(&[(0, 1), (0, n)]).unwrap();
    assert_eq!(bias_nc.shape(), &[1, n]);
    assert!(!bias_nc.is_contiguous());
    for &act in &ALL_ACTS {
        assert_matches_unfused(&a, &b, &bias_nc, act, &format!("non-contig bias {act:?}"));
    }
}

#[test]
fn matmul_bias_act_k_zero_and_special_output_values_are_bit_exact() {
    // k == 0: output before activation is `0.0f32 + bias[j]`; the epilogue
    // must then apply the exact activation to that value.
    let a0 = Tensor::zeros(&[3, 0], DType::F32);
    let b0 = Tensor::zeros(&[0, 16], DType::F32);
    let special_bias = Tensor::from_slice_f32(
        &[16],
        &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            88.0,
            -88.0,
            -100.0,
            -87.5,
            1e-40,
            -1e-40,
            3.4e38,
            -3.4e38,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    )
    .unwrap();
    for &act in &ALL_ACTS {
        assert_matches_unfused(&a0, &b0, &special_bias, act, &format!("k=0 {act:?}"));
        assert_matches_unfused(
            &a0,
            &b0,
            &special_bias.reshape(&[1, 16]).unwrap(),
            act,
            &format!("k=0 row bias {act:?}"),
        );
    }

    // NaN payloads, signed zeros, infinities and subnormals in the bias/output
    // so the activation epilogue sees the same special inputs as the standalone
    // activation kernels (vector lanes and scalar tails).
    let nan1 = f32::from_bits(0x7FC0_1234);
    let nan2 = f32::from_bits(0xFFC5_6789);
    let bias = Tensor::from_slice_f32(
        &[16],
        &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.35,
            -0.35,
            87.0,
            -87.0,
            -88.0,
            -100.0,
            1e-40,
            -1e-40,
            nan1,
            nan2,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    )
    .unwrap();
    // Identity-like A/B over k=4 so the pre-bias sums include -0.0 and exact
    // integers, with m small and non-multiple-of-16 n tail columns too.
    let a = Tensor::from_slice_f32(
        &[3, 4],
        &[
            0.0, 0.0, 0.0, 0.0, // row 0 -> 0 + bias
            1.0, 0.0, 0.0, 0.0, // row 1 -> B[0, j] + bias
            -1.0, 0.5, 0.0, 0.0, // row 2
        ],
    )
    .unwrap();
    let b = Tensor::from_slice_f32(
        &[4, 16],
        &[
            0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1e-40, -1e-40, nan1, 3.4e38, -3.4e38, -0.0,
            0.25, -0.25, // row 0
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, // row 1
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, // row 2
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, // row 3
        ],
    )
    .unwrap();
    for &act in &ALL_ACTS {
        // n = 16 hits the packed path; slicing to n = 13 hits the dense column
        // tail path.
        assert_matches_unfused(&a, &b, &bias, act, &format!("special packed {act:?}"));
        let b13 = b.slice(&[(0, 4), (0, 13)]).unwrap();
        let bias13 = bias.slice(&[(0, 13)]).unwrap();
        assert_matches_unfused(&a, &b13, &bias13, act, &format!("special tail {act:?}"));
    }

    // m == 0 and n == 0 preserve shapes/dtypes; empty outputs never call the
    // activation kernel on uninitialised memory.
    let a_empty_m = Tensor::zeros(&[0, 8], DType::F32);
    let b8 = lcg_f32(&[8, 16], 401);
    let bias16 = lcg_f32(&[16], 402);
    let a2 = lcg_f32(&[2, 8], 403);
    let b_empty_n = Tensor::zeros(&[8, 0], DType::F32);
    let bias_empty = Tensor::zeros(&[0], DType::F32);
    for &act in &ALL_ACTS {
        assert_matches_unfused(&a_empty_m, &b8, &bias16, act, "m=0");
        assert_matches_unfused(&a2, &b_empty_n, &bias_empty, act, "n=0");
    }
}

#[test]
fn matmul_bias_act_fallbacks_match_unfused_errors_and_promotion() {
    let a = lcg_f32(&[11, 16], 404);
    let b = lcg_f32(&[16, 32], 405);
    let y = matmul(&a, &b).unwrap();
    let (m, n) = (y.shape()[0], y.shape()[1]);
    let scalar = Tensor::scalar(0.25, DType::F32);

    for &act in &ALL_ACTS {
        // Non-per-column bias shapes fall back to matmul_bias + activation.
        for (i, shape) in [
            vec![1],
            vec![1, 1],
            vec![m, 1],
            vec![m, n],
            vec![2, n],
            vec![n],
        ]
        .into_iter()
        .enumerate()
        {
            let bias = lcg_f32(&shape, 406 + i as u64 + shape[0] as u64);
            assert_matches_unfused(
                &a,
                &b,
                &bias,
                act,
                &format!("fallback bias {shape:?} {act:?}"),
            );
        }
        assert_matches_unfused(&a, &b, &scalar, act, &format!("scalar bias {act:?}"));
        // Incompatible bias length and inner dimension errors match exactly.
        assert_matches_unfused(
            &a,
            &b,
            &lcg_f32(&[n - 1], 407),
            act,
            &format!("bad bias len {act:?}"),
        );
        assert_matches_unfused(
            &a,
            &lcg_f32(&[15, n], 409),
            &lcg_f32(&[n], 402),
            act,
            &format!("bad inner dim {act:?}"),
        );
        assert_matches_unfused(
            &scalar,
            &b,
            &lcg_f32(&[n], 402),
            act,
            &format!("0-D lhs {act:?}"),
        );

        // Higher-rank, 1-D and mixed-dtype fallbacks match bit-for-bit.
        let a3 = lcg_f32(&[2, 4, 8], 410);
        let b3 = lcg_f32(&[1, 8, 16], 411);
        let bias16 = lcg_f32(&[16], 402);
        assert_matches_unfused(&a3, &b3, &bias16, act, &format!("rank-3 {act:?}"));
        assert_matches_unfused(
            &bias16,
            &b3,
            &bias16.reshape(&[1, 16]).unwrap(),
            act,
            &format!("1-D lhs {act:?}"),
        );
        let v1 = lcg_f32(&[8], 412);
        assert_matches_unfused(&v1, &b, &bias16, act, &format!("1-D rhs {act:?}"));

        // F64 operands, mixed bias and mixed-precision GEMM all use the
        // unfused matmul_bias + standalone activation fallback.
        let a64 = lcg_f64(&[5, 8], 413);
        let b64 = lcg_f64(&[8, 16], 414);
        let bias64 = lcg_f64(&[16], 415);
        assert_matches_unfused(&a64, &b64, &bias64, act, &format!("f64 {act:?}"));
        let bias_mixed = lcg_f32(&[16], 416).cast(DType::F64);
        assert_matches_unfused(&a, &b, &bias_mixed, act, &format!("mixed bias {act:?}"));
        let bias_f32_of_f64 = lcg_f32(&[16], 417);
        assert_matches_unfused(
            &a64,
            &b64,
            &bias_f32_of_f64,
            act,
            &format!("f64 gemm f32 bias {act:?}"),
        );
    }
}

#[test]
fn direct_cpu_bias_act_kernels_match_bias_then_activation_bit_for_bit() {
    fn reference_bits(
        a: &[f32],
        b: &[f32],
        bias: &[f32],
        m: usize,
        k: usize,
        n: usize,
        act: F32UnaryOp,
    ) -> Vec<u32> {
        let a_t = Tensor::from_slice_f32(&[m, k], a).unwrap();
        let b_t = Tensor::from_slice_f32(&[k, n], b).unwrap();
        let bias_t = Tensor::from_slice_f32(&[n], bias).unwrap();
        let y = matmul_bias(&a_t, &b_t, &bias_t).unwrap();
        apply_unfused(&y, act)
            .to_vec_f32()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    // Packed-panel bias+activation GEMM (parallel m >= 64 included).
    for &(m, k, n) in &[(5usize, 32usize, 64usize), (70, 32, 64), (32, 256, 512)] {
        let a_t = lcg_f32(&[m, k], 501 + m as u64);
        let b_t = lcg_f32(&[k, n], 502 + n as u64);
        let bias_t = lcg_f32(&[n], 503);
        let a = a_t.to_vec_f32();
        let b = b_t.to_vec_f32();
        let bias = bias_t.to_vec_f32();
        let packed = cpu::pack_b_panels_f32(&b, k, n);
        for &act in &ALL_ACTS {
            let mut out = vec![0.0f32; m * n];
            cpu::gemm_f32_packed_panels_bias_act(&a, &packed, &mut out, m, k, n, n, &bias, act);
            assert_eq!(
                bits(&out),
                reference_bits(&a, &b, &bias, m, k, n, act),
                "packed panels {m}x{k}x{n} {act:?}"
            );
        }
    }

    // Dense GEMM bias+activation (column tails + AVX 8/16 tiles and k == 0).
    for &(m, k, n) in &[(3usize, 9usize, 13usize), (9, 31, 33), (1, 0, 7)] {
        let a_t = lcg_f32(&[m, k], 511 + m as u64);
        let b_t = lcg_f32(&[k, n], 512 + n as u64);
        let bias_t = lcg_f32(&[n], 513);
        let a = a_t.to_vec_f32();
        let b = b_t.to_vec_f32();
        let bias = bias_t.to_vec_f32();
        for &act in &ALL_ACTS {
            let mut out = vec![0.0f32; m * n];
            cpu::gemm_f32_bias_act(&a, &b, &mut out, m, k, n, &bias, act);
            assert_eq!(
                bits(&out),
                reference_bits(&a, &b, &bias, m, k, n, act),
                "dense gemm {m}x{k}x{n} {act:?}"
            );
        }
    }

    // Transposed-A packed GEMM bias+activation.
    for &(m, k, n) in &[(9usize, 32usize, 64usize), (32, 48, 48)] {
        let a_src = lcg_f32(&[k, m], 521);
        let b_t = lcg_f32(&[k, n], 522);
        let bias_t = lcg_f32(&[n], 523);
        let b = b_t.to_vec_f32();
        let bias = bias_t.to_vec_f32();
        let packed = cpu::pack_b_panels_f32(&b, k, n);
        let a_rows = a_src.to_vec_f32(); // dense `[k, m]`
        let a_logical: Vec<f32> = (0..m * k).map(|i| a_rows[(i % k) * m + i / k]).collect();
        for &act in &ALL_ACTS {
            let mut out = vec![0.0f32; m * n];
            cpu::gemm_f32_a_transposed_packed_bias_act(
                &a_rows, 0, &packed, &mut out, m, k, n, &bias, act,
            );
            assert_eq!(
                bits(&out),
                reference_bits(&a_logical, &b, &bias, m, k, n, act),
                "transposed-A {m}x{k}x{n} {act:?}"
            );
        }
    }

    // Packed-X linear GEMM bias+activation (`y = x @ weight^T`), AVX (k >= 4)
    // and scalar (k < 4, k == 0) branches.
    for &(m, k, n) in &[
        (16usize, 8usize, 8usize),
        (32, 5, 16),
        (16, 1, 4),
        (16, 0, 8),
    ] {
        let x_t = lcg_f32(&[m, k], 531 + k as u64);
        let w_t = lcg_f32(&[n, k], 532 + n as u64);
        let bias_t = lcg_f32(&[n], 533);
        let x = x_t.to_vec_f32();
        let w = w_t.to_vec_f32();
        let bias = bias_t.to_vec_f32();
        // Packed-X layout for x[m,k] is the transposed panel packing of the
        // dense `[m, k]` buffer (same layout as `pack_b_panels_transposed_f32`
        // on `x` viewed as the underlying `m x k` source).
        let packed_xt = cpu::pack_b_panels_transposed_f32(&x, k, m);
        // Logical B = weight^T (`[k, n]`).
        let b_logical: Vec<f32> = (0..k * n).map(|i| w[(i % n) * k + i / n]).collect();
        for &act in &ALL_ACTS {
            let mut out = vec![0.0f32; m * n];
            cpu::linear_f32_packed_xt_bias_act(&packed_xt, &w, &mut out, m, k, n, &bias, act);
            assert_eq!(
                bits(&out),
                reference_bits(&x, &b_logical, &bias, m, k, n, act),
                "packed-X linear {m}x{k}x{n} {act:?}"
            );
        }
    }
}
