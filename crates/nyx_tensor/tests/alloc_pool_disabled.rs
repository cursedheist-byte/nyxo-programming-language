//! With `NYXO_ALLOC_POOL_BYTES=0` the aligned-buffer pool must never retain
//! blocks, yet allocation, zero-fill and alignment must behave identically.

use nyx_tensor::{alloc_pool_stats, reset_alloc_pool_stats, AlignedVec};

#[test]
fn disabled_pool_retains_nothing() {
    std::env::set_var("NYXO_ALLOC_POOL_BYTES", "0");
    reset_alloc_pool_stats();
    for _ in 0..16 {
        let mut v = AlignedVec::<f32>::zeros(4099);
        assert_eq!(v.alignment(), 0);
        assert!(v.as_slice().iter().all(|&x| x == 0.0));
        v.as_mut_slice().fill(3.0);
        let b = AlignedVec::<f32>::from_slice(&vec![2.0f32; 4099]);
        assert!(b.as_slice().iter().all(|&x| x == 2.0));
    }
    let s = alloc_pool_stats();
    assert_eq!(s.max_bytes, 0);
    assert_eq!(s.cached_bytes, 0);
    assert_eq!(s.hits, 0);
    assert_eq!(s.returns, 0);
    assert!(s.misses >= 16);
}
