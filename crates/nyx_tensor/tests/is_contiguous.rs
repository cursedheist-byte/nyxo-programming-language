//! Layout-density tests for `Tensor::is_contiguous`.
//!
//! `is_contiguous` was rewritten to avoid allocating a temporary stride vector
//! on every call (it runs on every op dispatch through `as_f32_slice`).  These
//! tests pin down both the semantics of the allocation-free check (including
//! size-1 dimensions and empty tensors, where any stride is dense) and the
//! guarantee that checking contiguity or taking a contiguous f32 slice performs
//! no heap allocation.

use nyx_tensor::{DType, Tensor};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Tests in this binary serialize on this lock so the allocation counter is
/// not perturbed by another test's setup running concurrently.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn f32t(shape: &[usize], seed: u32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        data.push((state >> 8) as f32 * 0.5 - 1_000.0);
    }
    Tensor::from_slice_f32(shape, &data).unwrap()
}

/// Independent reference for "logical row-major order maps to consecutive
/// storage addresses starting at the view's offset".  Any size-1 dimension is
/// irrelevant to this property because incrementing its index never happens;
/// an empty tensor has no elements and is vacuously dense.
fn dense_reference(t: &Tensor) -> bool {
    let shape = t.shape();
    let n = t.numel();
    if n <= 1 || shape.is_empty() {
        return true;
    }
    let base = t.storage_offset();
    let mut idx = vec![0usize; shape.len()];
    for flat in 0..n {
        if t.offset_of(&idx) != base + flat {
            return false;
        }
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    true
}

fn check_layout(name: &str, t: &Tensor, expected_dense: bool) {
    let dense = dense_reference(t);
    assert_eq!(dense, expected_dense, "{name}: reference classification");
    assert_eq!(
        t.is_contiguous(),
        dense,
        "{name}: is_contiguous must match dense logical layout"
    );
    if t.dtype() == DType::F32 {
        match t.as_f32_slice() {
            Some(slice) => {
                assert!(dense, "{name}: non-dense view exposed a dense slice");
                assert_eq!(slice.len(), t.numel(), "{name}: slice length");
                // Values observed through the borrowed dense slice must be the
                // logical order of the view.
                let logical = t.to_vec_f32();
                for (flat, &got) in slice.iter().enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        logical[flat].to_bits(),
                        "{name}: element {flat} differs from logical order"
                    );
                }
            }
            None => assert!(!dense, "{name}: dense view lost its dense slice"),
        }
    }
}

#[test]
fn is_contiguous_matches_dense_logical_layout_for_views() {
    let _g = serial();
    let base = f32t(&[2, 3, 4], 11);
    check_layout("fresh [2,3,4]", &base, true);

    let tr = base.transpose(0, 1).unwrap();
    check_layout("transpose(0,1) of [2,3,4]", &tr, false);
    check_layout("transpose back", &tr.transpose(0, 1).unwrap(), true);

    let p = base.permute(&[2, 0, 1]).unwrap();
    check_layout("permute [2,0,1] of [2,3,4]", &p, false);
    check_layout("inverse permute", &p.permute(&[1, 2, 0]).unwrap(), true);

    // Size-1 dimensions never affect the address sequence: their stride is
    // irrelevant.  Transposing a [1,4] tensor yields [4,1] whose elements are
    // still stored consecutively.
    let a14 = f32t(&[1, 4], 12);
    check_layout("[1,4]", &a14, true);
    check_layout(
        "transpose [1,4] -> [4,1]",
        &a14.transpose(0, 1).unwrap(),
        true,
    );
    let a41 = f32t(&[4, 1], 13);
    check_layout(
        "transpose [4,1] -> [1,4]",
        &a41.transpose(0, 1).unwrap(),
        true,
    );

    // Moving a size-1 dimension through a larger tensor may or may not keep
    // the layout dense depending on the remaining strides.
    let b = f32t(&[2, 1, 3], 14);
    check_layout(
        "permute size-1 leading dim to middle",
        &b.permute(&[1, 0, 2]).unwrap(),
        true,
    );
    check_layout(
        "permute size-1 trailing dim to front",
        &b.permute(&[2, 0, 1]).unwrap(),
        false,
    );

    // Squeeze / unsqueeze keep dense storage.
    let un = base.unsqueeze(1).unwrap();
    assert_eq!(un.shape(), &[2, 1, 3, 4]);
    check_layout("unsqueeze dense dim", &un, true);
    check_layout("unsqueeze at front", &base.unsqueeze(0).unwrap(), true);
    let scalar = Tensor::scalar(3.5, DType::F32);
    check_layout("scalar", &scalar, true);
    check_layout(
        "scalar unsqueezed twice",
        &scalar.unsqueeze(0).unwrap().unsqueeze(1).unwrap(),
        true,
    );

    // Slices and selects.
    let m = f32t(&[6, 4], 15);
    check_layout(
        "row block slice",
        &m.slice(&[(2, 5), (0, 4)]).unwrap(),
        true,
    );
    check_layout(
        "single-row slice",
        &m.slice(&[(3, 4), (0, 4)]).unwrap(),
        true,
    );
    check_layout(
        "column block slice",
        &m.slice(&[(0, 6), (1, 3)]).unwrap(),
        false,
    );
    check_layout(
        "full offset slice",
        &m.slice(&[(1, 5), (0, 4)]).unwrap(),
        true,
    );
    check_layout("select row (dim 0)", &m.select(0, 4).unwrap(), true);
    check_layout("select column (dim 1)", &m.select(1, 2).unwrap(), false);
    let row14 = f32t(&[1, 4], 16);
    check_layout("select row from [1,4]", &row14.select(0, 0).unwrap(), true);
    check_layout("narrow dense rows", &m.narrow(0, 1, 3).unwrap(), true);
    check_layout("narrow mid columns", &m.narrow(1, 1, 2).unwrap(), false);

    // Non-dense transposed slice: strides [1, 3] with a size-1 leading dim.
    let tbase = f32t(&[3, 5], 17).transpose(0, 1).unwrap(); // [5,3] strides [1,5]
    let ts = tbase.slice(&[(0, 1), (0, 3)]).unwrap(); // [1,3] strides [1,5]
    assert_eq!(ts.shape(), &[1, 3]);
    check_layout("row slice of transposed matrix", &ts, false);

    // Broadcast views repeat storage and are never dense unless numel <= 1.
    let b13 = f32t(&[1, 3], 18);
    check_layout(
        "broadcast [1,3] -> [3,3]",
        &b13.broadcast_to(&[3, 3]).unwrap(),
        false,
    );
    let b3 = f32t(&[3], 19);
    check_layout(
        "broadcast leading dim [3] -> [2,3]",
        &b3.broadcast_to(&[2, 3]).unwrap(),
        false,
    );
    let b11 = f32t(&[1, 1], 20);
    check_layout(
        "broadcast [1,1] -> [1,4]",
        &b11.broadcast_to(&[1, 4]).unwrap(),
        false,
    );
    check_layout(
        "broadcast scalar -> [2,3]",
        &scalar.broadcast_to(&[2, 3]).unwrap(),
        false,
    );
    let b23 = f32t(&[2, 3], 21);
    check_layout(
        "broadcast same shape",
        &b23.broadcast_to(&[2, 3]).unwrap(),
        true,
    );

    // Empty tensors and their views: vacuous density.
    let z = Tensor::zeros(&[0, 3], DType::F32);
    check_layout("empty [0,3]", &z, true);
    check_layout(
        "transpose empty [0,3] -> [3,0]",
        &z.transpose(0, 1).unwrap(),
        true,
    );
    check_layout("permute empty", &z.permute(&[1, 0]).unwrap(), true);
    check_layout("slice empty", &z.slice(&[(0, 0), (0, 2)]).unwrap(), true);

    // Other dtypes share the same layout rules.
    let f64base = Tensor::from_slice_f64(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    check_layout("f64 transposed", &f64base.transpose(0, 1).unwrap(), false);
    check_layout(
        "f64 row slice",
        &f64base.slice(&[(1, 2), (0, 3)]).unwrap(),
        true,
    );
    let i64base = Tensor::from_slice_i64(&[1, 4], &[1, 2, 3, 4]).unwrap();
    check_layout(
        "i64 transposed [1,4]",
        &i64base.transpose(0, 1).unwrap(),
        true,
    );
}

#[test]
fn is_contiguous_and_dense_f32_slice_do_not_allocate() {
    let _g = serial();
    let base = f32t(&[4, 4], 30);
    let tr = base.transpose(0, 1).unwrap();
    let contig = base.slice(&[(1, 3), (0, 4)]).unwrap();
    let empty = Tensor::zeros(&[0, 3], DType::F32);
    let size1 = f32t(&[1, 4], 31).transpose(0, 1).unwrap();

    // Warm lazy state (e.g. captured stack traces) before measuring.
    assert!(base.is_contiguous());
    assert!(!tr.is_contiguous());
    assert!(contig.is_contiguous());
    assert!(empty.is_contiguous());
    assert!(size1.is_contiguous());

    let before = ALLOCS.load(Ordering::Relaxed);
    let mut acc = 0usize;
    for _ in 0..1_000 {
        acc += base.is_contiguous() as usize;
        acc += tr.is_contiguous() as usize;
        acc += contig.is_contiguous() as usize;
        acc += empty.is_contiguous() as usize;
        acc += size1.is_contiguous() as usize;
        acc += base.as_f32_slice().map_or(0, |s| s.len());
        acc += tr.as_f32_slice().map_or(0, |s| s.len());
        acc += contig.as_f32_slice().map_or(0, |s| s.len());
        acc += empty.as_f32_slice().map_or(0, |s| s.len());
        acc += size1.as_f32_slice().map_or(0, |s| s.len());
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        before, after,
        "is_contiguous / as_f32_slice allocated on a dense or non-dense view"
    );
    // Per iteration: (1 + 0 + 1 + 1 + 1) contiguity results plus
    // (16 + 0 + 8 + 0 + 4) slice lengths = 32; over 1_000 iterations.
    assert_eq!(acc, 32_000);
    std::hint::black_box(acc);
}
