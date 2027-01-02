use nyx_tensor::nn_ops::*;
use nyx_tensor::ops::*;
use nyx_tensor::*;

fn f32t(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_slice_f32(shape, data).unwrap()
}

#[test]
fn shape_dtype_and_alignment() {
    let t = Tensor::zeros(&[2, 3, 4], DType::F32);
    assert_eq!(t.shape(), &[2, 3, 4]);
    assert_eq!(t.strides(), &[12, 4, 1]);
    assert_eq!(t.numel(), 24);
    assert_eq!(t.dtype(), DType::F32);
    assert_eq!(t.device(), Device::Cpu);
    assert_eq!(
        t.alignment_remainder(),
        0,
        "owned buffers must be 64-byte aligned"
    );
    assert!(t.is_contiguous());
    assert_eq!(DType::ALL.len(), 11);
    for d in DType::ALL {
        let x = Tensor::full(&[7], 3.0, d);
        assert_eq!(x.dtype(), d);
        assert_eq!(x.alignment_remainder(), 0);
    }
}

#[test]
fn f16_bf16_roundtrip_and_edges() {
    // Representable binary16 values round-trip exactly.
    for &v in &[0.0f32, 1.0, -2.5, 0.5, 0.25, 65504.0, 0.00006103515625] {
        let h = f32_to_f16(v);
        assert_eq!(f16_to_f32(h), v, "f16 roundtrip {}", v);
    }
    // Round-to-nearest-even for half precision.
    assert_eq!(f16_to_f32(f32_to_f16(1.0 + 2f32.powi(-11))), 1.0);
    assert_eq!(
        f16_to_f32(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11))),
        1.0 + 2f32.powi(-9)
    );
    assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    // Subnormals decode to the exact binary32 value (no off-by-one exponent).
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x0200), 2f32.powi(-15));
    assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x8098), -152.0 * 2f32.powi(-24));
    for &v in &[
        -152.0 * 2f32.powi(-24),
        -153.0 * 2f32.powi(-24),
        252.0 * 2f32.powi(-24),
        -2f32.powi(-24),
    ] {
        let h = f32_to_f16(v);
        assert_eq!(f16_to_f32(h), v, "subnormal roundtrip {} -> {:#06x}", v, h);
    }
    // F16 tensor storage round-trips subnormal values (used by HF F16 import).
    let sub = Tensor::from_slice_with_dtype(
        &[3],
        &[-152.0 * 2f64.powi(-24), 252.0 * 2f64.powi(-24), 0.0],
        DType::F16,
    )
    .unwrap();
    assert_eq!(
        sub.to_vec_f32(),
        vec![-152.0 * 2f32.powi(-24), 252.0 * 2f32.powi(-24), 0.0]
    );
    // Overflow to infinity above 65504 with rounding.
    assert!(f16_to_f32(f32_to_f16(70000.0)).is_infinite());
    for &v in &[0.0f32, 1.0, -3.5, 0.125, 256.0, -0.0625] {
        assert_eq!(bf16_to_f32(f32_to_bf16(v)), v, "bf16 roundtrip {}", v);
    }
    for &v in &[1234.5f32, 1e-30, 1e30, 0.1] {
        let r = bf16_to_f32(f32_to_bf16(v));
        assert!(
            (r - v).abs() <= v.abs() * 0.004,
            "bf16 relative error for {}",
            v
        );
    }
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    assert!(bf16_to_f32(f32_to_bf16(f32::INFINITY)).is_infinite());
    let t = Tensor::from_slice_f32(&[4], &[1.0, -2.5, 0.1, 123.0]).unwrap();
    let h = t.cast(DType::F16);
    assert_eq!(h.dtype(), DType::F16);
    assert!((h.to_vec_f32()[0] - 1.0).abs() < 1e-6);
    assert_eq!(h.to_vec_f32()[1], -2.5);
    let b = t.cast(DType::BF16);
    assert_eq!(b.dtype(), DType::BF16);
    assert!((b.to_vec_f32()[3] - 123.0).abs() < 0.5);
}

#[test]
fn integer_dtypes_do_not_go_through_float() {
    // 2^53 + 1 is not representable in f64; int64 ops must stay exact.
    let big = 9_007_199_254_740_993i64;
    let a = Tensor::from_slice_i64(&[2], &[big, 7]).unwrap();
    let b = Tensor::from_slice_i64(&[2], &[1, 3]).unwrap();
    let s = add(&a, &b).unwrap();
    assert_eq!(s.to_vec_i64(), vec![big + 1, 10]);
    let p = sub(&a, &b).unwrap();
    assert_eq!(p.to_vec_i64(), vec![big - 1, 4]);
    // int64 matmul accumulates exactly in i128.
    let m = Tensor::from_slice_i64(&[1, 2], &[big, 1]).unwrap();
    let n = Tensor::from_slice_i64(&[2, 1], &[1, 1]).unwrap();
    let r = matmul(&m, &n).unwrap();
    assert_eq!(r.to_vec_i64(), vec![big + 1]);
    // True division of integers promotes to float64.
    let d = div(&a, &b).unwrap();
    assert_eq!(d.dtype(), DType::F64);
    assert!((d.to_vec_f64()[1] - 7.0 / 3.0).abs() < 1e-15);
}

#[test]
fn broadcasting_and_promotion() {
    let a = f32t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = f32t(&[3], &[10., 20., 30.]);
    let c = add(&a, &b).unwrap();
    assert_eq!(c.to_vec_f32(), vec![11., 22., 33., 14., 25., 36.]);
    let col = f32t(&[2, 1], &[100., 200.]);
    let d = mul(&a, &col).unwrap();
    assert_eq!(d.to_vec_f32(), vec![100., 200., 300., 800., 1000., 1200.]);
    let e = sub(&col, &b).unwrap();
    assert_eq!(e.shape(), &[2, 3]);
    assert!(add(&a, &f32t(&[2], &[1., 2.])).is_err());
    // float32 + int32 -> float32
    let i = Tensor::from_slice_i64(&[3], &[1, 2, 3])
        .unwrap()
        .cast(DType::I32);
    let f = add(&b, &i).unwrap();
    assert_eq!(f.dtype(), DType::F32);
    assert_eq!(f.to_vec_f32(), vec![11., 22., 33.]);
    // f16 + f32 must promote to f32 (no silent precision loss).
    let h = a.cast(DType::F16);
    assert_eq!(add(&h, &a).unwrap().dtype(), DType::F32);
}

#[test]
fn views_sharing_and_copy_on_write() {
    let base = f32t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let tr = base.transpose(0, 1).unwrap();
    assert_eq!(tr.shape(), &[3, 2]);
    assert!(!tr.is_contiguous());
    assert_eq!(tr.to_vec_f32(), vec![1., 4., 2., 5., 3., 6.]);
    let mut edited = tr.clone();
    edited.set_f64(&[0, 0], 99.0).unwrap();
    // Copy-on-write: the original and the view created before mutation are unchanged.
    assert_eq!(base.get_f64(&[0, 0]).unwrap(), 1.0);
    assert_eq!(edited.get_f64(&[0, 0]).unwrap(), 99.0);
    // Reshape of a transposed view materialises a contiguous copy with the
    // correct logical order.
    let flat = tr.reshape(&[6]).unwrap();
    assert_eq!(flat.to_vec_f32(), vec![1., 4., 2., 5., 3., 6.]);
    // Slicing is a zero-copy view.
    let s = base.slice(&[(0, 2), (1, 3)]).unwrap();
    assert_eq!(s.to_vec_f32(), vec![2., 3., 5., 6.]);
    let n = base.narrow(1, 1, 2).unwrap();
    assert_eq!(n.to_vec_f32(), vec![2., 3., 5., 6.]);
    let sel = base.select(0, 1).unwrap();
    assert_eq!(sel.to_vec_f32(), vec![4., 5., 6.]);
    let un = Tensor::scalar(3.5, DType::F32)
        .unsqueeze(0)
        .unwrap()
        .unsqueeze(1)
        .unwrap();
    assert_eq!(un.shape(), &[1, 1]);
    assert_eq!(un.squeeze().shape(), &[0usize; 0]);
    let br = f32t(&[1, 3], &[1., 2., 3.]).broadcast_to(&[2, 3]).unwrap();
    assert_eq!(br.to_vec_f32(), vec![1., 2., 3., 1., 2., 3.]);
    // Permute round-trips.
    let x =
        Tensor::from_slice_f32(&[2, 3, 4], &(0..24).map(|v| v as f32).collect::<Vec<_>>()).unwrap();
    let p = x.permute(&[2, 0, 1]).unwrap();
    assert_eq!(p.shape(), &[4, 2, 3]);
    let back = p.permute(&[1, 2, 0]).unwrap().contiguous();
    assert_eq!(back.to_vec_f32(), x.to_vec_f32());
}

#[test]
fn matmul_2d_batched_and_vector() {
    let a = f32t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = f32t(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let c = matmul(&a, &b).unwrap();
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.to_vec_f32(), vec![58., 64., 139., 154.]);
    // 2-D x transposed view.
    let at = a.t().unwrap();
    let d = matmul(&a, &at).unwrap();
    assert_eq!(d.shape(), &[2, 2]);
    assert_eq!(d.to_vec_f32(), vec![14., 32., 32., 77.]);
    assert_eq!(matmul(&at, &a).unwrap().shape(), &[3, 3]);
    // vector cases
    let v = f32t(&[3], &[1., 2., 3.]);
    assert_eq!(matmul(&v, &v).unwrap().shape(), &[0usize; 0]);
    assert_eq!(matmul(&v, &v).unwrap().item_f64().unwrap(), 14.0);
    let vm = matmul(&v, &b).unwrap();
    assert_eq!(vm.shape(), &[2]);
    assert_eq!(vm.to_vec_f32(), vec![58., 64.]);
    let mv = matmul(&a, &v).unwrap();
    assert_eq!(mv.shape(), &[2]);
    assert_eq!(mv.to_vec_f32(), vec![14., 32.]);
    // batched with broadcast batch dimension
    let batch = Tensor::from_slice_f32(&[2, 2, 2], &[1., 0., 0., 1., 2., 0., 0., 2.]).unwrap();
    let id = eye(2, None, DType::F32);
    let bm = matmul(&batch, &id).unwrap();
    assert_eq!(bm.shape(), &[2, 2, 2]);
    assert_eq!(bm.to_vec_f32(), batch.to_vec_f32());
    let prod = matmul(&batch, &batch).unwrap();
    assert_eq!(prod.to_vec_f32(), vec![1., 0., 0., 1., 4., 0., 0., 4.]);
    let row = Tensor::from_slice_f32(&[1, 2, 2], &[3., 1., 2., 4.]).unwrap();
    let bcast = matmul(&batch, &row).unwrap();
    assert_eq!(bcast.shape(), &[2, 2, 2]);
    assert_eq!(bcast.to_vec_f32(), vec![3., 1., 2., 4., 6., 2., 4., 8.]);
    let _ = &mut Tensor::zeros(&[1], DType::F32);
}

#[test]
fn matmul_large_parallel_matches_reference() {
    // Shape crosses the threading threshold (m*n*k >= 200k) and exercises the
    // AVX1 dot kernel (k >= 32).
    let m = 64;
    let k = 48;
    let n = 70;
    let av: Vec<f32> = (0..m * k)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
        .collect();
    let bv: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let a = f32t(&[m, k], &av);
    let b = f32t(&[k, n], &bv);
    let c = matmul(&a, &b).unwrap();
    assert_eq!(c.shape(), &[m, n]);
    let cv = c.to_vec_f32();
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += av[i * k + p] * bv[p * n + j];
            }
            assert!((cv[i * n + j] - s).abs() < 1e-4, "mismatch at {},{}", i, j);
        }
    }
}

#[test]
fn reductions_and_axis() {
    let a = f32t(&[2, 3], &[1., -2., 3., 4., 5., -6.]);
    assert_eq!(sum_all(&a).unwrap().item_f64().unwrap(), 5.0);
    assert!((mean_all(&a).unwrap().item_f64().unwrap() - 5.0 / 6.0).abs() < 1e-7);
    assert_eq!(sum_axis(&a, 1, false).unwrap().to_vec_f32(), vec![2., 3.]);
    assert_eq!(
        mean_axis(&a, 0, false).unwrap().to_vec_f32(),
        vec![2.5, 1.5, -1.5]
    );
    assert_eq!(max_axis(&a, 1, true).unwrap().shape(), &[2, 1]);
    assert_eq!(max_axis(&a, 1, false).unwrap().to_vec_f32(), vec![3., 5.]);
    assert_eq!(min_axis(&a, 1, false).unwrap().to_vec_f32(), vec![-2., -6.]);
    assert_eq!(max_all(&a).unwrap(), 5.0);
    assert_eq!(min_all(&a).unwrap(), -6.0);
    assert_eq!(argmax(&a, None).unwrap().item_i64().unwrap(), 4);
    assert_eq!(argmax(&a, Some(1)).unwrap().to_vec_i64(), vec![2, 1]);
    // empty and zero-size behaviour
    let e = Tensor::zeros(&[0, 3], DType::F32);
    assert_eq!(sum_all(&e).unwrap().item_f64().unwrap(), 0.0);
    assert!(max_all(&e).is_err());
    // NaN propagates
    let nan = f32t(&[3], &[1., f32::NAN, 5.]);
    assert!(max_all(&nan).unwrap().is_nan());
}

#[test]
fn sum_axis_f32_matches_exact_f64_accumulation_bitwise() {
    // Shapes exercise the AVX lane path (inner >= 4), scalar tails, outer > 1
    // batches, and the inner == 1 path.  Alternating huge/small terms would
    // lose low bits in an f32 accumulator, so bit equality against a scalar
    // f64 reference checks both order and precision.
    let cases: &[(usize, usize, usize)] = &[
        (1, 1, 4),
        (1, 5, 4),
        (1, 7, 6),
        (1, 9, 8),
        (1, 3, 16),
        (1, 4, 129),
        (2, 5, 4),
        (3, 4, 7),
        (2, 6, 64),
        (3, 5, 1),
    ];
    for &(outer, axis_len, inner) in cases {
        let n = outer * axis_len * inner;
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let big = if (i / inner) % 3 == 0 {
                    1.0e8f32
                } else if (i / inner) % 3 == 1 {
                    1.0f32
                } else {
                    -1.0e8f32
                };
                big + ((i * 37 % 101) as f32 - 50.0) * 0.015625
            })
            .collect();
        let x = f32t(&[outer, axis_len, inner], &data);
        let got = sum_axis(&x, 1, false).unwrap();
        assert_eq!(got.shape(), &[outer, inner]);
        let gv = got.to_vec_f32();
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f64;
                for k in 0..axis_len {
                    acc += data[(o * axis_len + k) * inner + i] as f64;
                }
                let want = acc as f32;
                assert_eq!(
                    gv[o * inner + i].to_bits(),
                    want.to_bits(),
                    "sum_axis mismatch outer={outer} axis={axis_len} inner={inner} at ({o},{i}): got {} want {}",
                    gv[o * inner + i],
                    want
                );
            }
        }
    }
    // Special values propagate through the vector path exactly like the
    // scalar accumulator would.
    let special = f32t(
        &[1, 4, 8],
        &[
            1.0e30,
            0.0,
            -1.0e30,
            f32::INFINITY,
            0.5,
            -0.0,
            2.0,
            1.0e-38,
            -0.25,
            3.0,
            4.0,
            5.0,
            f32::INFINITY,
            -1.0,
            0.0,
            1.0,
            f32::NEG_INFINITY,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            f32::INFINITY,
            -1.0e30,
            1.0e30,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
        ],
    );
    let got = sum_axis(&special, 1, false).unwrap();
    let gv = got.to_vec_f32();
    let sv = special.to_vec_f32();
    for i in 0..8 {
        let mut acc = 0.0f64;
        for k in 0..4 {
            acc += sv[k * 8 + i] as f64;
        }
        let want = acc as f32;
        if want.is_nan() {
            assert!(gv[i].is_nan(), "column {i} expected NaN");
        } else {
            assert_eq!(gv[i].to_bits(), want.to_bits(), "special column {i}");
        }
    }
}

#[test]
fn embedding_parallel_gather_matches_reference_and_validates_bounds() {
    let vocab = 320usize;
    let dim = 96usize;
    let n = 192usize; // 18,432 output elements exercises the parallel gather.
    let mut vals = Vec::with_capacity(vocab * dim);
    for i in 0..vocab * dim {
        let v = if i % 29 == 0 {
            f32::from_bits(0x7fc0_0000 | (i as u32 & 0x3f))
        } else if i % 31 == 0 {
            -0.0f32
        } else {
            ((i * 131 % 4099) as f32 - 2049.0) * 0.03125
        };
        vals.push(v);
    }
    let w = f32t(&[vocab, dim], &vals);
    let ids: Vec<i64> = (0..n)
        .map(|i| match i {
            0 => 0,
            1 => (vocab - 1) as i64,
            2 => 0,
            3 => (vocab - 1) as i64,
            _ => ((i * 37 + 11) % vocab) as i64,
        })
        .collect();
    let idx_i64 = Tensor::from_slice_i64(&[8, 24], &ids).unwrap();
    let idx_i32 = Tensor::from_slice_with_dtype(
        &[8, 24],
        &ids.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        DType::I32,
    )
    .unwrap();
    assert_eq!(idx_i32.dtype(), DType::I32);
    let mut want = Vec::with_capacity(n * dim);
    for &id in &ids {
        let base = id as usize * dim;
        want.extend_from_slice(&vals[base..base + dim]);
    }
    for idx in [&idx_i64, &idx_i32] {
        let got = embedding(&w, idx).unwrap();
        assert_eq!(got.shape(), &[8, 24, 96]);
        let gv = got.to_vec_f32();
        for (i, (&a, &b)) in gv.iter().zip(want.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "parallel gather element {i}");
        }
    }
    // Non-contiguous indices also take the parallel gather; validation must
    // reject out-of-range values (including the last element) before writing.
    let idx_view = idx_i64.transpose(0, 1).unwrap();
    let got_view = embedding(&w, &idx_view).unwrap();
    let mut want_view_ids = Vec::with_capacity(n);
    for col in 0..24 {
        for row in 0..8 {
            want_view_ids.push(ids[row * 24 + col]);
        }
    }
    let mut want_view = Vec::with_capacity(n * dim);
    for &id in &want_view_ids {
        let base = id as usize * dim;
        want_view.extend_from_slice(&vals[base..base + dim]);
    }
    let gvv = got_view.to_vec_f32();
    for (i, (&a, &b)) in gvv.iter().zip(want_view.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "parallel gather view element {i}");
    }
    let mut bad = ids.clone();
    bad[n - 1] = vocab as i64;
    let bad_idx = Tensor::from_slice_i64(&[8, 24], &bad).unwrap();
    let err = embedding(&w, &bad_idx).unwrap_err().to_string();
    assert!(
        err.contains(&format!(
            "embedding index {} out of range for vocab size {}",
            vocab, vocab
        )),
        "unexpected error: {err}"
    );
    let mut bad_neg = ids.clone();
    bad_neg[n - 1] = -1;
    let bad_neg_idx = Tensor::from_slice_i64(&[8, 24], &bad_neg).unwrap();
    assert!(embedding(&w, &bad_neg_idx).is_err());
}

#[test]
fn softmax_and_log_softmax_are_stable() {
    let a = f32t(&[2, 3], &[1., 2., 3., 1000., 1000., 1000.]);
    let s = softmax(&a, -1).unwrap();
    assert_eq!(s.shape(), &[2, 3]);
    let sv = s.to_vec_f32();
    for r in 0..2 {
        let total: f32 = sv[r * 3..r * 3 + 3].iter().sum();
        assert!((total - 1.0).abs() < 1e-6, "row {} sums to {}", r, total);
        assert!(sv[r * 3..r * 3 + 3].iter().all(|v| v.is_finite()));
    }
    assert!((sv[3] - 1.0 / 3.0).abs() < 1e-6);
    let logits = f32t(&[1, 4], &[-1000., -1001., -1002., -1003.]);
    let ls = log_softmax(&logits, 1).unwrap().to_vec_f32();
    let lse = -1000.0 + (1.0 + (-1.0f64).exp() + (-2.0f64).exp() + (-3.0f64).exp()).ln();
    let expected = [-1000.0 - lse, -1001.0 - lse, -1002.0 - lse, -1003.0 - lse];
    for i in 0..4 {
        assert!(ls[i].is_finite(), "log_softmax overflowed: {:?}", ls);
        assert!(
            (ls[i] - expected[i] as f32).abs() < 1e-4,
            "{} vs {}",
            ls[i],
            expected[i]
        );
    }
    // softmax equals exp(log_softmax)
    let s2 = softmax(&logits, 1).unwrap().to_vec_f32();
    for i in 0..4 {
        assert!((s2[i] - ls[i].exp()).abs() < 1e-6);
    }
    // float64 keeps precision
    let d = Tensor::from_slice_f64(&[2], &[1.0, 2.0]).unwrap();
    let sd = softmax(&d, 0).unwrap();
    assert_eq!(sd.dtype(), DType::F64);
    assert!((sd.to_vec_f64()[1] - 0.7310585786300049).abs() < 1e-15);
    assert!(softmax(&Tensor::scalar(1.0, DType::F32), 0).is_err());
}

#[test]
fn activations_and_gelu() {
    let x = f32t(&[5], &[-2., -1., 0., 1., 2.]);
    let r = relu(&x).unwrap().to_vec_f32();
    assert_eq!(r, vec![0., 0., 0., 1., 2.]);
    let s = sigmoid(&x).unwrap().to_vec_f32();
    assert!((s[0] - 0.11920292).abs() < 1e-6);
    assert_eq!((s[2] - 0.5).abs() < 1e-7, true);
    // stable sigmoid for extreme values
    let ext = f32t(&[4], &[-1000., -100., 100., 1000.]).to_vec_f32();
    let se = sigmoid(&f32t(&[4], &ext)).unwrap().to_vec_f32();
    assert_eq!(se[0], 0.0);
    assert_eq!(se[3], 1.0);
    assert!(se.iter().all(|v| v.is_finite()));
    let g = gelu(&x, false).unwrap().to_vec_f32();
    // erf-based GELU reference values
    assert!((g[2] - 0.0).abs() < 1e-7);
    assert!((g[3] - 0.8413447).abs() < 1e-5);
    assert!((g[0] - (-0.04550026)).abs() < 1e-5);
    let gt = gelu(&x, true).unwrap().to_vec_f32();
    assert!((gt[3] - 0.8411920).abs() < 1e-5);
    let t = tanh(&x).unwrap().to_vec_f32();
    assert!((t[4] - 0.9640276).abs() < 1e-6);
    let lr = leaky_relu(&x, 0.1).unwrap().to_vec_f32();
    assert!((lr[0] - (-0.2)).abs() < 1e-6);
    let si = silu(&x).unwrap().to_vec_f32();
    assert!((si[3] - 0.7310586).abs() < 1e-6);
}

#[test]
fn layer_norm_and_rms_norm() {
    let x = f32t(&[2, 4], &[1., 2., 3., 4., 2., 4., 6., 8.]);
    let w = f32t(&[4], &[1., 1., 1., 1.]);
    let b = f32t(&[4], &[0., 0., 0., 0.]);
    let y = layer_norm(&x, &[4], Some(&w), Some(&b), 1e-5).unwrap();
    let yv = y.to_vec_f32();
    // mean zero, variance ~1 per row
    for r in 0..2 {
        let row = &yv[r * 4..r * 4 + 4];
        let m: f32 = row.iter().sum::<f32>() / 4.0;
        let v: f32 = row.iter().map(|z| (z - m) * (z - m)).sum::<f32>() / 4.0;
        assert!(m.abs() < 1e-5, "row mean {}", m);
        assert!((v - 0.99999).abs() < 1e-3, "row var {}", v);
    }
    assert!((yv[0] - (-1.3416355)).abs() < 1e-4);
    // affine parameters
    let w2 = f32t(&[4], &[2., 2., 2., 2.]);
    let b2 = f32t(&[4], &[1., 1., 1., 1.]);
    let y2 = layer_norm(&x, &[4], Some(&w2), Some(&b2), 1e-5)
        .unwrap()
        .to_vec_f32();
    assert!((y2[0] - (-1.683271)).abs() < 1e-4);
    assert!((y2[1] - 0.105573).abs() < 1e-4);
    assert!((y2[3] - 3.683281).abs() < 1e-4);
    // multi-dim normalised shape [2, 2] on a [3, 2, 2] tensor
    let z = f32t(
        &[3, 2, 2],
        &[1., 2., 3., 4., 1., 1., 1., 1., 0., 0., 0., 0.],
    );
    let yn = layer_norm(&z, &[2, 2], None, None, 1e-5).unwrap();
    assert_eq!(yn.shape(), &[3, 2, 2]);
    assert!(layer_norm(&x, &[3], None, None, 1e-5).is_err());
    // rms norm
    let r = rms_norm(&x, &[4], None, 1e-6).unwrap().to_vec_f32();
    let row0_rms = ((1.0f32 + 4.0 + 9.0 + 16.0) / 4.0).sqrt();
    assert!((r[3] - 4.0 / (row0_rms + 0.0)).abs() < 2e-3);
    let rw = rms_norm(&x, &[4], Some(&w2), 1e-6).unwrap().to_vec_f32();
    assert!((rw[3] - 2.0 * r[3]).abs() < 1e-4);
}

#[test]
fn batch_norm_train_and_eval() {
    let x = f32t(&[2, 2, 1, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    // channels: c0 = [1,2,5,6], c1 = [3,4,7,8]
    let (y, mean, var) = batch_norm(&x, None, None, None, None, true, 0.1, 1e-5).unwrap();
    let m = mean.unwrap().to_vec_f32();
    let v = var.unwrap().to_vec_f32();
    assert!((m[0] - 3.5).abs() < 1e-6);
    assert!((m[1] - 5.5).abs() < 1e-6);
    let atol = 1e-4;
    assert!((v[0] - 4.25).abs() < atol);
    assert!((v[1] - 4.25).abs() < atol);
    let yv = y.to_vec_f32();
    // normalised channel 0 values: (x-3.5)/sqrt(4.25+eps)
    let inv = 1.0 / (4.25f32 + 1e-5).sqrt();
    assert!((yv[0] - (-2.5 * inv)).abs() < 1e-5);
    // eval uses running stats
    let rm = f32t(&[2], &[0., 0.]);
    let rv = f32t(&[2], &[1., 1.]);
    let (ye, _, _) = batch_norm(
        &x,
        Some(&f32t(&[1, 2], &[2., 3.])),
        None,
        Some(&rm),
        Some(&rv),
        false,
        0.1,
        1e-5,
    )
    .unwrap();
    let yev = ye.to_vec_f32();
    assert!((yev[0] - 2.0 * 1.0 / (1.0f32 + 1e-5).sqrt()).abs() < 1e-5);
    assert!((yev[1] - 2.0 * 2.0 / (1.0f32 + 1e-5).sqrt()).abs() < 1e-5);
    assert!((yev[2] - 3.0 * 3.0 / (1.0f32 + 1e-5).sqrt()).abs() < 1e-5);
    assert!((yev[4] - 2.0 * 5.0 / (1.0f32 + 1e-5).sqrt()).abs() < 1e-5);
}

#[test]
fn embedding_and_join_ops() {
    let w = f32t(&[4, 2], &[0., 0., 1., 1., 2., 2., 3., 3.]);
    let idx = Tensor::from_slice_i64(&[2, 2], &[0, 2, 3, 1]).unwrap();
    let e = embedding(&w, &idx).unwrap();
    assert_eq!(e.shape(), &[2, 2, 2]);
    assert_eq!(e.to_vec_f32(), vec![0., 0., 2., 2., 3., 3., 1., 1.]);
    assert!(embedding(&w, &Tensor::from_slice_i64(&[1], &[-1]).unwrap()).is_err());
    assert!(embedding(&w, &Tensor::from_slice_i64(&[1], &[4]).unwrap()).is_err());
    assert!(embedding(&w, &f32t(&[1], &[1.5])).is_err());
    let a = f32t(&[2, 2], &[1., 2., 3., 4.]);
    let b = f32t(&[2, 2], &[5., 6., 7., 8.]);
    let c = concat(&[a.clone(), b.clone()], 0).unwrap();
    assert_eq!(c.shape(), &[4, 2]);
    assert_eq!(c.to_vec_f32(), vec![1., 2., 3., 4., 5., 6., 7., 8.]);
    let c1 = concat(&[a.clone(), b.clone()], 1).unwrap();
    assert_eq!(c1.to_vec_f32(), vec![1., 2., 5., 6., 3., 4., 7., 8.]);
    let s = stack(&[a.clone(), b.clone()], 1).unwrap();
    assert_eq!(s.shape(), &[2, 2, 2]);
    assert_eq!(s.to_vec_f32(), vec![1., 2., 5., 6., 3., 4., 7., 8.]);
    let parts = split(&c, &[1, 3], 0).unwrap();
    assert_eq!(parts[0].shape(), &[1, 2]);
    assert_eq!(parts[1].to_vec_f32(), vec![3., 4., 5., 6., 7., 8.]);
    assert!(concat(&[a.clone(), f32t(&[3, 2], &[0.; 6])], 1).is_err());
    assert!(concat(&[a.clone(), f32t(&[1, 3], &[0.; 3])], 0).is_err());
}

#[test]
fn conv2d_and_pool2d_reference() {
    // 1x1x3x3 input, 1x1x2x2 kernel with stride 1 => 2x2 output.
    let x = Tensor::from_slice_f32(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
    let w = Tensor::from_slice_f32(&[1, 1, 2, 2], &[1., 0., 0., 1.]).unwrap();
    let y = conv2d(&x, &w, None, (1, 1), (0, 0), (1, 1), 1).unwrap();
    assert_eq!(y.shape(), &[1, 1, 2, 2]);
    assert_eq!(y.to_vec_f32(), vec![6., 8., 12., 14.]);
    // padding=1 with a 2x2 kernel gives a 4x4 output (cross-checked by hand)
    let yp = conv2d(&x, &w, Some(&f32t(&[1], &[10.])), (1, 1), (1, 1), (1, 1), 1).unwrap();
    assert_eq!(yp.shape(), &[1, 1, 4, 4]);
    assert_eq!(
        yp.to_vec_f32(),
        vec![11., 12., 13., 10., 14., 16., 18., 13., 17., 22., 24., 16., 10., 17., 18., 19.]
    );
    // dilation=2 with identity 2x2 kernel on 3x3 => 1x1 output picking (0,0) and (2,2): 1+9=10
    let yd = conv2d(&x, &w, None, (1, 1), (0, 0), (2, 2), 1).unwrap();
    assert_eq!(yd.shape(), &[1, 1, 1, 1]);
    assert_eq!(yd.to_vec_f32(), vec![10.]);
    // grouped convolution: 2 input channels, 2 output channels, groups=2.
    let xg = Tensor::from_slice_f32(&[1, 2, 2, 2], &[1., 2., 3., 4., 10., 20., 30., 40.]).unwrap();
    let wg = Tensor::from_slice_f32(&[2, 1, 1, 1], &[2., 3.]).unwrap();
    let yg = conv2d(&xg, &wg, None, (1, 1), (0, 0), (1, 1), 2).unwrap();
    assert_eq!(yg.to_vec_f32(), vec![2., 4., 6., 8., 30., 60., 90., 120.]);
    assert!(conv2d(&xg, &wg, None, (1, 1), (0, 0), (1, 1), 3).is_err());
    // pooling
    let mp = pool2d(&x, (2, 2), (1, 1), (0, 0), true).unwrap();
    assert_eq!(mp.shape(), &[1, 1, 2, 2]);
    assert_eq!(mp.to_vec_f32(), vec![5., 6., 8., 9.]);
    let ap = pool2d(&x, (2, 2), (1, 1), (0, 0), false).unwrap();
    assert_eq!(ap.to_vec_f32(), vec![3., 4., 6., 7.]);
    // padded 2x2 pool with stride 2 on 3x3 => 2x2; corners use available elements
    let mp2 = pool2d(&x, (2, 2), (2, 2), (1, 1), true).unwrap();
    assert_eq!(mp2.shape(), &[1, 1, 2, 2]);
    assert_eq!(mp2.to_vec_f32(), vec![1., 3., 7., 9.]);
}

#[test]
fn random_determinism_and_misc_ops() {
    let a = randn(&[16], DType::F32, 42).unwrap();
    let b = randn(&[16], DType::F32, 42).unwrap();
    assert_eq!(a.to_vec_f32(), b.to_vec_f32());
    let c = randn(&[16], DType::F32, 43).unwrap();
    assert_ne!(a.to_vec_f32(), c.to_vec_f32());
    let r = rand(&[1000], DType::F32, 7).unwrap().to_vec_f32();
    assert!(r.iter().all(|&v| (0.0..1.0).contains(&v)));
    let ar = arange(0.0, 5.0, 2.0, DType::F32).unwrap();
    assert_eq!(ar.to_vec_f32(), vec![0., 2., 4.]);
    let e = eye(3, None, DType::F32);
    assert_eq!(e.to_vec_f32(), vec![1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    assert_eq!(
        clamp(&f32t(&[3], &[-2., 0.5, 3.]), 0.0, 1.0)
            .unwrap()
            .to_vec_f32(),
        vec![0., 0.5, 1.]
    );
    assert_eq!(
        sqrt(&f32t(&[2], &[9., 16.])).unwrap().to_vec_f32(),
        vec![3., 4.]
    );
    assert_eq!(
        pow(&f32t(&[2], &[2., 3.]), &f32t(&[2], &[3., 2.]))
            .unwrap()
            .to_vec_f32(),
        vec![8., 9.]
    );
    let eq = equal(&f32t(&[2], &[1., 2.]), &f32t(&[2], &[1., 3.])).unwrap();
    assert_eq!(eq.to_vec_bool(), vec![true, false]);
    let (ok, err) = allclose(
        &f32t(&[2], &[1., 2.]),
        &f32t(&[2], &[1.0001, 1.999]),
        1e-3,
        1e-5,
    )
    .unwrap();
    assert!(ok);
    assert!(err > 0.0009);
    // NaN is never close.
    let (ok_nan, _) = allclose(
        &f32t(&[1], &[f32::NAN]),
        &f32t(&[1], &[f32::NAN]),
        1e-3,
        1e-5,
    )
    .unwrap();
    assert!(!ok_nan);
    // CPU probe reports real features (AVX1 on the reference host or scalar elsewhere).
    let info = detect_cpu();
    assert!(info.logical_cpus >= 1);
    assert!(matches!(
        info.simd_backend,
        "avx1-runtime" | "sse2-runtime" | "neon-runtime" | "scalar"
    ));
    // CUDA is unavailable in the CPU-only build and must fail loudly, not silently run on CPU.
    assert!(Device::parse("cuda").is_err());
    assert_eq!(Device::parse("cpu").unwrap(), Device::Cpu);
    let t = Tensor::ones(&[2], DType::F32);
    assert!(t.to_device(Device::Cuda(0)).is_err());
    let _ = pool_stats();

    // Borrowed F64 slices respect view offsets and reject non-contiguous views;
    // the mutable accessor materialises non-compact views into private storage.
    let base = Tensor::from_slice_f64(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    assert_eq!(
        base.as_f64_slice().unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    let row = base.slice(&[(1, 2), (0, 3)]).unwrap();
    assert_eq!(row.shape(), &[1, 3]);
    assert_eq!(row.as_f64_slice().unwrap(), &[4.0, 5.0, 6.0]);
    let transposed = base.transpose(0, 1).unwrap();
    assert!(transposed.as_f64_slice().is_none());
    let mut owned = base.clone();
    let dst = owned.as_f64_slice_mut().unwrap();
    dst[0] = 42.0;
    assert_eq!(owned.to_vec_f64()[0], 42.0);
    assert_eq!(
        base.to_vec_f64()[0],
        1.0,
        "copy-on-write must not mutate base"
    );
    let mut noncontig = transposed.clone();
    let dst2 = noncontig.as_f64_slice_mut().unwrap();
    assert_eq!(dst2.len(), 6);
    dst2[0] = -1.0;
    assert_eq!(
        noncontig.as_f64_slice().unwrap(),
        &[-1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    assert_eq!(transposed.as_f64_slice(), None);
}

/// Deterministic pseudo-random f32 values in `[-1, 1]` with full mantissa
/// variety so rounding differences between implementations are exercised.
fn lcg_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (s >> 40) as u32 & 0x00ff_ffff;
        out.push(bits as f32 / 8_388_608.0 - 1.0);
    }
    out
}

fn lcg_f64(n: usize, seed: u64) -> Vec<f64> {
    lcg_f32(n, seed)
        .into_iter()
        .map(|v| v as f64 * 1.0000001)
        .collect()
}

fn f32t_lcg(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_slice_f32(shape, &lcg_f32(n, seed)).unwrap()
}

fn f64t_lcg(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_slice_f64(shape, &lcg_f64(n, seed)).unwrap()
}

fn linear_reference(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Tensor {
    let wt = w.transpose(0, 1).unwrap();
    let y = matmul(x, &wt).unwrap();
    match bias {
        Some(b) => add(&y, b).unwrap(),
        None => y,
    }
}

fn assert_tensors_bitwise_equal(got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape());
    assert_eq!(got.dtype(), want.dtype());
    match got.dtype() {
        DType::F32 => {
            let g = got.to_vec_f32();
            let w = want.to_vec_f32();
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "element {i}: got {a:?} ({:08x}) want {b:?} ({:08x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
        DType::F64 => {
            let g = got.to_vec_f64();
            let w = want.to_vec_f64();
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "element {i}: got {a:?} want {b:?}"
                );
            }
        }
        other => panic!("unexpected dtype {other}"),
    }
}

#[test]
fn linear_matches_matmul_plus_bias_across_shapes_layouts_and_dtypes() {
    // Fast fused path: out_features is a multiple of 16 and the transposed
    // weight meets the packed-panel caching threshold (out*in*4 >= 8192).
    let w32 = f32t_lcg(&[32, 64], 1);
    let b32 = f32t_lcg(&[32], 2);
    for x in [
        f32t_lcg(&[64], 3),
        f32t_lcg(&[1, 64], 4),
        f32t_lcg(&[4, 64], 5),
        f32t_lcg(&[17, 64], 6),
        f32t_lcg(&[3, 5, 64], 7),
    ] {
        for bias in [None, Some(&b32)] {
            let got = linear(&x, &w32, bias).unwrap();
            let want = linear_reference(&x, &w32, bias);
            assert_tensors_bitwise_equal(&got, &want);
        }
    }
    // Different out_features (still multiple of 16), including m tails and
    // k*n below the packed-cache byte threshold (falls back to generic GEMM).
    let w48 = f32t_lcg(&[48, 24], 8);
    let b48 = f32t_lcg(&[48], 9);
    for m in [1usize, 4, 13, 32] {
        let x = f32t_lcg(&[m, 24], 10 + m as u64);
        let got = linear(&x, &w48, Some(&b48)).unwrap();
        let want = linear_reference(&x, &w48, Some(&b48));
        assert_tensors_bitwise_equal(&got, &want);
    }
    // Large packed layer with an odd batch and 3-D input shape metadata.
    let w64 = f32t_lcg(&[32, 96], 20);
    let b64 = f32t_lcg(&[32], 21);
    let x3 = f32t_lcg(&[2, 7, 96], 22);
    assert_tensors_bitwise_equal(
        &linear(&x3, &w64, Some(&b64)).unwrap(),
        &linear_reference(&x3, &w64, Some(&b64)),
    );

    // out_features not a multiple of 16: generic fallback path.
    let w_odd = f32t_lcg(&[7, 20], 30);
    let b_odd = f32t_lcg(&[7], 31);
    let x_odd = f32t_lcg(&[5, 20], 32);
    assert_tensors_bitwise_equal(
        &linear(&x_odd, &w_odd, Some(&b_odd)).unwrap(),
        &linear_reference(&x_odd, &w_odd, Some(&b_odd)),
    );

    // Non-contiguous input (transposed view).
    let x_base = f32t_lcg(&[64, 5], 40);
    let x_t = x_base.transpose(0, 1).unwrap();
    assert!(!x_t.is_contiguous());
    assert_tensors_bitwise_equal(
        &linear(&x_t, &w32, Some(&b32)).unwrap(),
        &linear_reference(&x_t, &w32, Some(&b32)),
    );
    // Non-contiguous weight (transposed view of [64, 32] -> [32, 64]).
    let w_base = f32t_lcg(&[64, 32], 41);
    let w_t = w_base.transpose(0, 1).unwrap();
    assert!(!w_t.is_contiguous());
    let x4 = f32t_lcg(&[4, 64], 42);
    assert_tensors_bitwise_equal(
        &linear(&x4, &w_t, Some(&b32)).unwrap(),
        &linear_reference(&x4, &w_t, Some(&b32)),
    );
    // Offset sliced input and bias views.
    let x_big = f32t_lcg(&[10, 64], 43);
    let x_slice = x_big.slice(&[(3, 8), (0, 64)]).unwrap();
    let b_big = f32t_lcg(&[64], 44);
    let b_slice = b_big.slice(&[(16, 48)]).unwrap();
    assert_tensors_bitwise_equal(
        &linear(&x_slice, &w32, Some(&b_slice)).unwrap(),
        &linear_reference(&x_slice, &w32, Some(&b_slice)),
    );

    // F64 always takes the generic fallback and must match bit-for-bit.
    let w64f = f64t_lcg(&[32, 64], 50);
    let b64f = f64t_lcg(&[32], 51);
    let x64f = f64t_lcg(&[6, 64], 52);
    assert_tensors_bitwise_equal(
        &linear(&x64f, &w64f, Some(&b64f)).unwrap(),
        &linear_reference(&x64f, &w64f, Some(&b64f)),
    );
    // Mixed dtype promotion (F32 input, F64 weight) uses the fallback.
    let x32 = f32t_lcg(&[3, 64], 53);
    let got_mixed = linear(&x32, &w64f, None).unwrap();
    let want_mixed = linear_reference(&x32, &w64f, None);
    assert_eq!(got_mixed.dtype(), DType::F64);
    assert_tensors_bitwise_equal(&got_mixed, &want_mixed);

    // Empty batch/features keep shapes and dtype without panicking.
    let x_empty = Tensor::zeros(&[0, 64], DType::F32);
    let y_empty = linear(&x_empty, &w32, Some(&b32)).unwrap();
    assert_eq!(y_empty.shape(), &[0, 32]);
    assert_eq!(y_empty.dtype(), DType::F32);
    let w_empty_out = Tensor::zeros(&[16, 64], DType::F32);
    let x_nonempty = f32t_lcg(&[2, 64], 54);
    let b_empty_out = Tensor::zeros(&[16], DType::F32);
    let y0 = linear(&x_nonempty, &w_empty_out, Some(&b_empty_out)).unwrap();
    assert_eq!(y0.shape(), &[2, 16]);
    let want0 = linear_reference(&x_nonempty, &w_empty_out, Some(&b_empty_out));
    assert_tensors_bitwise_equal(&y0, &want0);
}

fn assert_matmul_bias_matches_unfused(a: &Tensor, b: &Tensor, bias: &Tensor) {
    let got = matmul_bias(a, b, bias);
    let want = matmul(a, b).and_then(|y| add(&y, bias));
    match (got, want) {
        (Ok(g), Ok(w)) => assert_tensors_bitwise_equal(&g, &w),
        (Err(ge), Err(we)) => assert_eq!(ge.to_string(), we.to_string()),
        (g, w) => panic!(
            "matmul_bias diverged from matmul+add: got {:?} want {:?}",
            g.map(|t| (t.shape().to_vec(), t.dtype())),
            w.map(|t| (t.shape().to_vec(), t.dtype()))
        ),
    }
}

#[test]
fn matmul_bias_matches_unfused_for_all_f32_gemm_paths() {
    // Packed-panel path (n multiple of 16, weight >= 8 KiB) across row-tile
    // remainders: 6-row, 4-row and 1-row microkernels, plus parallel m >= 64.
    for &(m, k, n) in &[
        (1usize, 32usize, 64usize),
        (3, 32, 64),
        (4, 32, 64),
        (5, 32, 48),
        (7, 32, 64),
        (10, 32, 64),
        (11, 32, 48),
        (17, 48, 48),
        (70, 32, 64),
        (130, 32, 64),
        (2, 256, 512),
        (32, 256, 512),
        (32, 512, 256),
    ] {
        let a = f32t_lcg(&[m, k], 100 + m as u64 * 7 + k as u64);
        let b = f32t_lcg(&[k, n], 101 + n as u64 * 3 + k as u64);
        let bias = f32t_lcg(&[n], 102 + m as u64 + n as u64);
        let bias2 = bias.reshape(&[1, n]).unwrap();
        assert_matmul_bias_matches_unfused(&a, &b, &bias);
        assert_matmul_bias_matches_unfused(&a, &b, &bias2);
    }

    // Unpacked GEMM path with column tails (n not a multiple of 16) and
    // 8-column AVX tiles plus scalar column tails; also small-k / small-work
    // shapes that stay serial.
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
        let a = f32t_lcg(&[m, k], 200 + m as u64 * 5 + n as u64);
        let b = f32t_lcg(&[k, n], 201 + k as u64 * 11 + n as u64);
        let bias = f32t_lcg(&[n], 202 + m as u64 * 3);
        assert_matmul_bias_matches_unfused(&a, &b, &bias);
        let bias2 = bias.reshape(&[1, n]).unwrap();
        assert_matmul_bias_matches_unfused(&a, &b, &bias2);
    }

    // Transposed A views (`strides == [1, m]`) hit the transposed-packed path.
    let m = 9usize;
    let k = 32usize;
    let n = 64usize;
    let a_t = f32t_lcg(&[k, m], 300).transpose(0, 1).unwrap();
    assert!(!a_t.is_contiguous());
    let b = f32t_lcg(&[k, n], 301);
    let bias = f32t_lcg(&[n], 302);
    assert_matmul_bias_matches_unfused(&a_t, &b, &bias);

    // Transposed B views (`strides == [1, k]`, n % 16 == 0) hit the
    // transposed-packed panel cache path.
    let b_t = f32t_lcg(&[n, k], 303).transpose(0, 1).unwrap();
    assert!(!b_t.is_contiguous());
    let a = f32t_lcg(&[m, k], 304);
    assert_matmul_bias_matches_unfused(&a, &b_t, &bias);

    // Arbitrary non-contiguous layouts fall back to materialising copies
    // inside the F32 path (or to the unfused composition for bias views).
    let a_wide_t = f32t_lcg(&[k, m + 3], 305).transpose(0, 1).unwrap();
    let a_bad = a_wide_t.slice(&[(0, m), (0, k)]).unwrap();
    assert!(!a_bad.is_contiguous());
    assert_matmul_bias_matches_unfused(&a_bad, &b, &bias);

    let b_wide_t = f32t_lcg(&[n + 2, k], 306).transpose(0, 1).unwrap();
    let b_bad = b_wide_t.slice(&[(0, k), (0, n)]).unwrap();
    assert!(!b_bad.is_contiguous());
    assert_matmul_bias_matches_unfused(&a, &b_bad, &bias);

    // Offset contiguous slices exercise storage offsets for A, B and the
    // packed-B cache slice.
    let a_big = f32t_lcg(&[m + 4, k], 307);
    let a_slice = a_big.slice(&[(2, 2 + m), (0, k)]).unwrap();
    let b_big = f32t_lcg(&[k + 5, n], 308);
    let b_slice = b_big.slice(&[(3, 3 + k), (0, n)]).unwrap();
    let bias_big = f32t_lcg(&[n + 7], 309);
    let bias_slice = bias_big.slice(&[(4, 4 + n)]).unwrap();
    assert!(a_slice.is_contiguous() && b_slice.is_contiguous() && bias_slice.is_contiguous());
    assert_matmul_bias_matches_unfused(&a_slice, &b_slice, &bias_slice);
    let bias_row_big = f32t_lcg(&[3, n], 310);
    let bias_row = bias_row_big.slice(&[(1, 2), (0, n)]).unwrap();
    assert_eq!(bias_row.shape(), &[1, n]);
    assert_matmul_bias_matches_unfused(&a_slice, &b_slice, &bias_row);

    // Non-contiguous [1, n] bias view falls back to unfused add.
    let bias_nc_base = f32t_lcg(&[n, 3], 311).transpose(0, 1).unwrap();
    let bias_nc = bias_nc_base.slice(&[(0, 1), (0, n)]).unwrap();
    assert_eq!(bias_nc.shape(), &[1, n]);
    assert!(!bias_nc.is_contiguous());
    assert_matmul_bias_matches_unfused(&a, &b, &bias_nc);
}

#[test]
fn matmul_bias_matches_unfused_for_edge_shapes_dtypes_and_fallbacks() {
    // k == 0: matmul produces zeros, then the bias is added in f32.
    let a0 = Tensor::zeros(&[3, 0], DType::F32);
    let b0 = Tensor::zeros(&[0, 16], DType::F32);
    let z = f32t_lcg(&[16], 400);
    assert_matmul_bias_matches_unfused(&a0, &b0, &z);

    // Empty m / n dimensions preserve shape and dtype.
    let a_empty_m = Tensor::zeros(&[0, 8], DType::F32);
    let b8 = f32t_lcg(&[8, 16], 401);
    let bias16 = f32t_lcg(&[16], 402);
    assert_matmul_bias_matches_unfused(&a_empty_m, &b8, &bias16);
    let a2 = f32t_lcg(&[2, 8], 403);
    let b_empty_n = Tensor::zeros(&[8, 0], DType::F32);
    let bias_empty = Tensor::zeros(&[0], DType::F32);
    assert_matmul_bias_matches_unfused(&a2, &b_empty_n, &bias_empty);

    // Bias broadcast shapes that are not per-column take the unfused path.
    let a = f32t_lcg(&[11, 16], 404);
    let b = f32t_lcg(&[16, 32], 405);
    let y = matmul(&a, &b).unwrap();
    let m = y.shape()[0];
    let n = y.shape()[1];
    let scalar = Tensor::scalar(0.25, DType::F32);
    assert_matmul_bias_matches_unfused(&a, &b, &scalar);
    for shape in [
        vec![1],
        vec![1, 1],
        vec![m, 1],
        vec![m, n],
        vec![2, n],
        vec![n],
    ] {
        let bias = f32t_lcg(&shape, 406 + shape.len() as u64 + shape[0] as u64);
        assert_matmul_bias_matches_unfused(&a, &b, &bias);
    }
    // Incompatible bias length errors identically.
    assert_matmul_bias_matches_unfused(&a, &b, &f32t_lcg(&[n - 1], 407));
    assert_matmul_bias_matches_unfused(&a, &b, &f32t_lcg(&[n + 1], 408));
    // Incompatible inner dimension errors identically.
    assert_matmul_bias_matches_unfused(&a, &f32t_lcg(&[15, n], 409), &bias16);
    // 0-D operands error identically.
    let scalar_op = Tensor::scalar(2.0, DType::F32);
    assert_matmul_bias_matches_unfused(&scalar_op, &b, &bias16);
    assert_matmul_bias_matches_unfused(&a, &scalar_op, &bias16);

    // Higher-rank / 1-D matmul shapes and mixed dtypes fall back to the
    // unfused composition bit-for-bit.
    let a3 = f32t_lcg(&[2, 4, 8], 410);
    let b3 = f32t_lcg(&[1, 8, 16], 411);
    assert_matmul_bias_matches_unfused(&a3, &b3, &bias16);
    assert_matmul_bias_matches_unfused(&bias16, &b3, &bias16.reshape(&[1, 16]).unwrap());
    let v1 = f32t_lcg(&[8], 412);
    assert_matmul_bias_matches_unfused(&v1, &b, &bias16);

    // F64 operands and mixed-precision bias promote and match bit-for-bit.
    let a64 = f64t_lcg(&[5, 8], 413);
    let b64 = f64t_lcg(&[8, 16], 414);
    let bias64 = f64t_lcg(&[16], 415);
    assert_matmul_bias_matches_unfused(&a64, &b64, &bias64);
    let bias_mixed = f32t_lcg(&[16], 416).cast(DType::F64);
    assert_matmul_bias_matches_unfused(&a, &b, &bias_mixed);
    let bias_f32_of_f64_gemm = f32t_lcg(&[16], 417);
    assert_matmul_bias_matches_unfused(&a64, &b64, &bias_f32_of_f64_gemm);
}

#[test]
fn linear_packed_cache_is_invalidated_when_weight_changes() {
    // Large enough to hit the packed-B cache (>= 8 KiB, Amd64 out dim).
    let w = f32t_lcg(&[32, 64], 60);
    let b = f32t_lcg(&[32], 61);
    let x = f32t_lcg(&[8, 64], 62);
    let first = linear(&x, &w, Some(&b)).unwrap();
    // Mutating a clone must detach storage (copy-on-write), so the cache entry
    // pinned to the old allocation cannot poison the new weight.
    let mut w2 = w.clone();
    {
        let s = w2.as_f32_slice_mut().unwrap();
        for v in s.iter_mut() {
            *v = -*v;
        }
    }
    assert!(
        !w2.shares_storage_with(&w),
        "mutable accessor must detach shared storage"
    );
    let second = linear(&x, &w2, Some(&b)).unwrap();
    let want_second = linear_reference(&x, &w2, Some(&b));
    assert_tensors_bitwise_equal(&second, &want_second);
    assert_ne!(first.to_vec_f32(), second.to_vec_f32());
    // The original weight still uses its cached panels and keeps its result.
    let first_again = linear(&x, &w, Some(&b)).unwrap();
    assert_tensors_bitwise_equal(&first_again, &first);
}

#[test]
fn linear_packed_cache_invalidated_by_in_place_mutation_of_owner() {
    // Large enough to hit the packed-B cache (>= 8 KiB, out_features % 16 == 0).
    let mut w = f32t_lcg(&[32, 64], 80);
    let b = f32t_lcg(&[32], 81);
    let x = f32t_lcg(&[8, 64], 82);
    let first = linear(&x, &w, Some(&b)).unwrap();
    // The cache entry pins the weight storage, so this in-place mutable access
    // must drop the entry before mutating so the next forward re-packs the new
    // contents (and the in-place update still avoids a storage copy).
    {
        let s = w.as_f32_slice_mut().unwrap();
        for v in s.iter_mut() {
            *v = *v * 0.5 + 0.25;
        }
    }
    let second = linear(&x, &w, Some(&b)).unwrap();
    let want_second = linear_reference(&x, &w, Some(&b));
    assert_tensors_bitwise_equal(&second, &want_second);
    assert_ne!(first.to_vec_f32(), second.to_vec_f32());
    // Repeated calls keep returning the updated result.
    let third = linear(&x, &w, Some(&b)).unwrap();
    assert_tensors_bitwise_equal(&third, &want_second);
}

#[test]
fn linear_packed_x_reuse_matches_reference_and_handles_in_place_weight_updates() {
    // Fixed batch m=32 (multiple of 16) with a cacheable weight.  The first
    // call is cold; later calls exercise the cached activation transpose while
    // the weight is replaced in place, then the cached-weight inference path.
    let x = f32t_lcg(&[32, 64], 90);
    let mut w = f32t_lcg(&[64, 64], 91);
    let b = f32t_lcg(&[64], 92);
    assert_tensors_bitwise_equal(
        &linear(&x, &w, Some(&b)).unwrap(),
        &linear_reference(&x, &w, Some(&b)),
    );
    for step in 0..4 {
        {
            let s = w.as_f32_slice_mut().unwrap();
            for (i, v) in s.iter_mut().enumerate() {
                *v = *v * 0.75 + (i as f32) * 1.0e-4 + step as f32 * 1.0e-3;
            }
        }
        assert_tensors_bitwise_equal(
            &linear(&x, &w, Some(&b)).unwrap(),
            &linear_reference(&x, &w, Some(&b)),
        );
        assert_tensors_bitwise_equal(
            &linear(&x, &w, None).unwrap(),
            &linear_reference(&x, &w, None),
        );
    }
    // Fresh activation batches with the same weight use the cached weight.
    for seed in 0..3 {
        let xf = f32t_lcg(&[16, 64], 100 + seed);
        assert_tensors_bitwise_equal(
            &linear(&xf, &w, Some(&b)).unwrap(),
            &linear_reference(&xf, &w, Some(&b)),
        );
    }
    // Multi-dimensional batch shape on the packed-X path: [2, 16, 64] -> m=32.
    let x3 = f32t_lcg(&[2, 16, 64], 110);
    let got3 = linear(&x3, &w, Some(&b)).unwrap();
    assert_eq!(got3.shape(), &[2, 16, 64]);
    assert_tensors_bitwise_equal(&got3, &linear_reference(&x3, &w, Some(&b)));
    // Offset contiguous slice with m=16 takes the same packed-X path.
    let xbig = f32t_lcg(&[20, 64], 111);
    let xs = xbig.slice(&[(4, 20), (0, 64)]).unwrap();
    assert_tensors_bitwise_equal(
        &linear(&xs, &w, Some(&b)).unwrap(),
        &linear_reference(&xs, &w, Some(&b)),
    );
}

#[test]
fn linear_validates_shapes_and_reports_errors() {
    let w = f32t_lcg(&[16, 8], 70);
    let x = f32t_lcg(&[3, 8], 71);
    let b = f32t_lcg(&[16], 72);
    // Weight must be 2-D.
    assert!(linear(&x, &f32t_lcg(&[16, 8, 1], 73), Some(&b)).is_err());
    assert!(linear(&x, &f32t_lcg(&[16], 74), None).is_err());
    // Input must be at least 1-D and its last dimension must match.
    assert!(linear(&Tensor::scalar(1.0, DType::F32), &w, None).is_err());
    assert!(linear(&f32t_lcg(&[3, 7], 75), &w, None).is_err());
    assert!(linear(&f32t_lcg(&[3, 8, 2], 76), &w, None).is_err());
    // Bias must be [out_features].
    assert!(linear(&x, &w, Some(&f32t_lcg(&[8], 77))).is_err());
    assert!(linear(&x, &w, Some(&f32t_lcg(&[16, 1], 78))).is_err());
    let ok = linear(&x, &w, Some(&b)).unwrap();
    assert_eq!(ok.shape(), &[3, 16]);
}

#[test]
fn embedding_fast_paths_match_reference_for_layouts_and_errors() {
    // Reference gather computed directly from logical weight rows via the
    // public element accessors.
    fn reference(weight: &Tensor, indices: &Tensor) -> Tensor {
        let wshape = weight.shape().to_vec();
        let vocab = wshape[0];
        let row: usize = wshape[1..].iter().product();
        let n = indices.numel();
        let mut out_shape = indices.shape().to_vec();
        out_shape.extend_from_slice(&wshape[1..]);
        let ids = indices.to_vec_i64();
        for &id in &ids {
            assert!(id >= 0 && (id as usize) < vocab);
        }
        match weight.dtype() {
            DType::F32 => {
                let wv = weight.to_vec_f32();
                let mut vals = Vec::with_capacity(n * row);
                for &id in &ids {
                    let base = id as usize * row;
                    vals.extend_from_slice(&wv[base..base + row]);
                }
                Tensor::from_slice_f32(&out_shape, &vals).unwrap()
            }
            DType::F64 => {
                let wv = weight.to_vec_f64();
                let mut vals = Vec::with_capacity(n * row);
                for &id in &ids {
                    let base = id as usize * row;
                    vals.extend_from_slice(&wv[base..base + row]);
                }
                Tensor::from_slice_f64(&out_shape, &vals).unwrap()
            }
            DType::I64 => {
                let wv = weight.to_vec_i64();
                let mut vals = Vec::with_capacity(n * row);
                for &id in &ids {
                    let base = id as usize * row;
                    vals.extend_from_slice(&wv[base..base + row]);
                }
                Tensor::from_slice_i64(&out_shape, &vals).unwrap()
            }
            other => panic!("unexpected weight dtype {other}"),
        }
    }
    let w = f32t_lcg(&[64, 16], 80);
    let cases: Vec<(Vec<usize>, Vec<i64>, DType)> = vec![
        (
            vec![8],
            (0..8).map(|i| (i * 7 % 64) as i64).collect(),
            DType::I64,
        ),
        (
            vec![4, 5],
            (0..20).map(|i| (i * 13 % 64) as i64).collect(),
            DType::I64,
        ),
        (
            vec![9],
            (0..9).map(|i| (i * 11 % 64) as i64).collect(),
            DType::I64,
        ),
        (
            vec![6],
            (0..6).map(|i| (i * 5 % 64) as i64).collect(),
            DType::I32,
        ),
    ];
    for (ishape, ids, dtype) in cases {
        let idx_tensor = if dtype == DType::I32 {
            Tensor::from_slice_with_dtype(
                &ishape,
                &ids.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                DType::I32,
            )
            .unwrap()
        } else {
            Tensor::from_slice_i64(&ishape, &ids).unwrap()
        };
        assert_eq!(idx_tensor.dtype(), dtype);
        let got = embedding(&w, &idx_tensor).unwrap();
        let want = reference(&w, &idx_tensor);
        assert_eq!(got.shape(), want.shape());
        assert_eq!(got.dtype(), DType::F32);
        assert_eq!(got.to_vec_f32(), want.to_vec_f32());
    }
    // Repeated indices and rows with >1 trailing dims.
    let w3 = f32t_lcg(&[10, 3, 4], 81);
    let ids3 =
        Tensor::from_slice_i64(&[2, 7], &[0, 9, 9, 3, 0, 1, 2, 2, 2, 8, 5, 4, 6, 7]).unwrap();
    let got3 = embedding(&w3, &ids3).unwrap();
    assert_eq!(got3.shape(), &[2, 7, 3, 4]);
    assert_eq!(got3.to_vec_f32(), reference(&w3, &ids3).to_vec_f32());

    // Non-contiguous view weight and indices.
    let wbig = f32t_lcg(&[32, 64], 82);
    let w_t = wbig.transpose(0, 1).unwrap(); // [64, 32], non-contiguous
    assert!(!w_t.is_contiguous());
    let ibig = Tensor::from_slice_i64(
        &[5, 4],
        &(0..20).map(|i| (i * 3 % 64) as i64).collect::<Vec<_>>(),
    )
    .unwrap();
    let i_t = ibig.transpose(0, 1).unwrap();
    assert!(!i_t.is_contiguous());
    assert_eq!(
        embedding(&w_t, &i_t).unwrap().to_vec_f32(),
        reference(&w_t, &i_t).to_vec_f32()
    );
    // Offset sliced views.
    let w_slice = wbig.slice(&[(4, 36), (8, 40)]).unwrap();
    let i_slice = Tensor::from_slice_i64(&[10], &[0, 1, 2, 3, 23, 22, 15, 16, 7, 9]).unwrap();
    assert_eq!(
        embedding(&w_slice, &i_slice).unwrap().to_vec_f32(),
        reference(&w_slice, &i_slice).to_vec_f32()
    );

    // Empty index tensors: zero rows, correct shape.
    let empty_ids = Tensor::zeros(&[0, 3], DType::I64);
    let empty = embedding(&w, &empty_ids).unwrap();
    assert_eq!(empty.shape(), &[0, 3, 16]);
    assert_eq!(empty.numel(), 0);
    let w_empty_vocab = Tensor::zeros(&[0, 4], DType::F32);
    let none_ids = Tensor::zeros(&[0], DType::I64);
    assert_eq!(
        embedding(&w_empty_vocab, &none_ids).unwrap().shape(),
        &[0, 4]
    );

    // Non-F32 dtypes keep the generic gather path.
    let wf64 = f64t_lcg(&[12, 5], 83);
    let ids64 = Tensor::from_slice_i64(&[4, 2], &[0, 11, 5, 5, 3, 9, 1, 7]).unwrap();
    assert_eq!(
        embedding(&wf64, &ids64).unwrap().to_vec_f64(),
        reference(&wf64, &ids64).to_vec_f64()
    );
    let wi64 = Tensor::from_slice_i64(&[6, 3], &(0..18).collect::<Vec<_>>()).unwrap();
    let ids_small = Tensor::from_slice_i64(&[4], &[5, 0, 2, 2]).unwrap();
    assert_eq!(
        embedding(&wi64, &ids_small).unwrap().to_vec_i64(),
        vec![15, 16, 17, 0, 1, 2, 6, 7, 8, 6, 7, 8]
    );

    // Error cases: invalid weight rank, index types and bounds.
    assert!(embedding(&f32t(&[4], &[1., 2., 3., 4.]), &ids_small).is_err());
    assert!(embedding(&w, &Tensor::from_slice_i64(&[2], &[-1, 0]).unwrap()).is_err());
    assert!(embedding(&w, &Tensor::from_slice_i64(&[2], &[0, 64]).unwrap()).is_err());
    assert!(embedding(&w, &Tensor::from_slice_f32(&[2], &[1.5, 0.0]).unwrap()).is_err());
    // Integer-valued float indices are accepted and match.
    let float_ids = Tensor::from_slice_f32(&[4], &[3.0, 0.0, 63.0, 7.0]).unwrap();
    assert_eq!(
        embedding(&w, &float_ids).unwrap().to_vec_f32(),
        reference(&w, &Tensor::from_slice_i64(&[4], &[3, 0, 63, 7]).unwrap()).to_vec_f32()
    );
}

#[test]
fn embedding_copy_paths_match_reference_for_row_lengths_and_parallel_sizes() {
    fn expected_f32(w: &Tensor, row: usize, ids: &[i64]) -> Vec<f32> {
        let wv = w.to_vec_f32();
        let mut out = Vec::with_capacity(ids.len() * row);
        for &id in ids {
            let base = id as usize * row;
            out.extend_from_slice(&wv[base..base + row]);
        }
        out
    }

    // Exercise scalar (< 8 float) rows, AVX unrolled 32-float blocks, 8-float
    // tail blocks and scalar tails across odd row lengths.
    let vocab = 37usize;
    let ids: Vec<i64> = (0..23).map(|i| ((i * 11 + 5) % vocab) as i64).collect();
    let idx_i64 = Tensor::from_slice_i64(&[ids.len()], &ids).unwrap();
    let idx_i32 = Tensor::from_slice_with_dtype(
        &[ids.len()],
        &ids.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        DType::I32,
    )
    .unwrap();
    for row in [
        1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
    ] {
        let w = f32t_lcg(&[vocab, row], 900 + row as u64);
        let want = expected_f32(&w, row, &ids);
        assert_eq!(embedding(&w, &idx_i64).unwrap().to_vec_f32(), want);
        assert_eq!(embedding(&w, &idx_i32).unwrap().to_vec_f32(), want);
    }

    // Parallel gather path (>= 16384 output elements), including an odd row
    // length and I32 indices.
    for &(vocab, row, n, use_i32) in &[
        (128usize, 65usize, 260usize, false),
        (1024, 64, 256, false),
        (512, 33, 500, true),
    ] {
        assert!(n * row >= 16_384);
        let w = f32t_lcg(&[vocab, row], 1000 + row as u64);
        let ids: Vec<i64> = (0..n).map(|i| ((i * 97 + 13) % vocab) as i64).collect();
        let want = expected_f32(&w, row, &ids);
        let got = if use_i32 {
            let idx = Tensor::from_slice_with_dtype(
                &[n],
                &ids.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                DType::I32,
            )
            .unwrap();
            embedding(&w, &idx).unwrap()
        } else {
            let idx = Tensor::from_slice_i64(&[n], &ids).unwrap();
            embedding(&w, &idx).unwrap()
        };
        assert_eq!(got.to_vec_f32(), want);
    }
}
