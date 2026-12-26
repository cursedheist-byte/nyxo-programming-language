use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

#[inline(never)]
fn mix(a: i64, b: i64, c: i64) -> i64 {
    a + b * 3 - c
}
fn main() {
    let n: i64 = 150000;
    let mut total: i64 = 0;
    let t0 = Instant::now();
    for i in 0..n {
        total = std::hint::black_box(mix(total % 1000, i % 97, 5));
    }
    report(total, t0);
}
