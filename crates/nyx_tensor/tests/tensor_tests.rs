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
