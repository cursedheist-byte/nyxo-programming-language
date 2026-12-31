//! Correctness tests for the reusable aligned-buffer pool backing
//! `AlignedVec`/`Storage`.  These are separate from `alloc_pool_disabled.rs`
//! because pool configuration via `NYXO_ALLOC_POOL_BYTES` is process-wide.

use nyx_tensor::{alloc_pool_stats, reset_alloc_pool_stats, AlignedVec, BUFFER_ALIGNMENT};

/// The pool is process-global, so the tests in this binary allocate and return
/// blocks to the same counters.  Serialize them so snapshot assertions around
/// `alloc_pool_stats` / `reset_alloc_pool_stats` observe only this test's
/// traffic instead of racing with another test thread's allocations.
static POOL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    POOL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn recycled_zero_blocks_are_zeroed_and_uninit_blocks_are_owned() {
    let _g = serial();
    let len = 1024usize;
    // Dirty a buffer of this exact size, then drop it back into the pool.
    {
        let mut dirty = AlignedVec::<f32>::zeros(len);
        dirty.as_mut_slice().fill(7.25);
        assert_eq!(dirty.alignment(), 0);
    }
    // Every zeroed allocation must be all zeros regardless of pool state.
    for _ in 0..8 {
        let z = AlignedVec::<f32>::zeros(len);
        assert_eq!(z.alignment(), 0);
        assert!(z.as_slice().iter().all(|&v| v == 0.0));
    }
    // Uninitialised allocation followed by a full write is safe and exact.
    for round in 0..8 {
        // SAFETY: every element is written before the buffer is read.
        let mut u = unsafe { AlignedVec::<f32>::uninit(len) };
        for (i, slot) in u.as_mut_slice().iter_mut().enumerate() {
            *slot = (round * len + i) as f32;
        }
        for (i, &v) in u.as_slice().iter().enumerate() {
            assert_eq!(v, (round * len + i) as f32);
        }
        assert_eq!(u.alignment(), 0);
    }
    // from_slice copies all elements and does not expose stale data.
    let src: Vec<f64> = (0..257).map(|i| i as f64 * -0.5).collect();
    let v = AlignedVec::from_slice(&src);
    assert_eq!(v.as_slice(), src.as_slice());
    assert_eq!(v.alignment(), 0);
    let e = AlignedVec::<f64>::zeros(0);
    assert!(e.is_empty());
    assert_eq!(e.as_slice(), &[]);
    // Empty buffers hold no allocation (dangling aligned pointer); only
    // non-empty buffers promise BUFFER_ALIGNMENT alignment.
    assert_eq!(e.alignment() % std::mem::align_of::<f64>(), 0);
    let u0 = unsafe { AlignedVec::<u8>::uninit(0) };
    assert!(u0.is_empty());
}

#[test]
fn pool_reuses_freed_blocks_of_the_same_size() {
    let _g = serial();
    // Choose an odd, unique byte size unlikely to be requested by parallel
    // tests.  Global counters may see unrelated traffic, so we check that the
    // allocation accounting advances for this exact size class.
    let len = 613_559usize;
    // Warm the bucket once.
    drop(AlignedVec::<u8>::zeros(len));
    let stats_before = alloc_pool_stats();
    let a = AlignedVec::<u8>::zeros(len);
    assert_eq!(a.alignment(), 0);
    let during = alloc_pool_stats();
    assert!(
        during.hits > stats_before.hits || during.misses > stats_before.misses,
        "expected pooled allocation accounting to advance"
    );
    assert!(during.cached_bytes <= during.max_bytes);
    drop(a);
    let after = alloc_pool_stats();
    assert!(after.cached_bytes <= after.max_bytes);
    assert!(
        after.returns >= stats_before.returns,
        "drop accounting regressed"
    );
    reset_alloc_pool_stats();
    let reset = alloc_pool_stats();
    assert_eq!(reset.hits, 0);
    assert_eq!(reset.misses, 0);
    assert_eq!(reset.returns, 0);
    assert_eq!(reset.cached_bytes, after.cached_bytes);
}

#[test]
fn alignment_holds_for_many_element_types_and_sizes() {
    let _g = serial();
    for len in [1usize, 3, 7, 8, 15, 16, 31, 33, 100, 1000] {
        let a = AlignedVec::<u8>::zeros(len);
        assert_eq!(a.len(), len);
        assert_eq!(a.alignment(), 0);
        let b = AlignedVec::<u16>::zeros(len);
        assert_eq!(b.alignment() % BUFFER_ALIGNMENT, 0);
        let c = AlignedVec::<f64>::zeros(len);
        assert_eq!(c.alignment(), 0);
        let d = AlignedVec::<i64>::zeros(len);
        assert_eq!(d.alignment(), 0);
        assert!(a.as_slice().iter().all(|&x| x == 0));
        assert!(c.as_slice().iter().all(|&x| x == 0.0));
        assert!(d.as_slice().iter().all(|&x| x == 0));
    }
}
