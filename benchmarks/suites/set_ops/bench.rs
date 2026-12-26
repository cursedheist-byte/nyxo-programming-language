use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

use std::collections::HashSet;
fn main() {
    let n: i64 = 2500;
    let mut s: HashSet<i64> = HashSet::with_capacity(n as usize * 2);
    for i in 0..n {
        s.insert((i * 37) % 50021);
    }
    let t0 = Instant::now();
    let mut hits: i64 = 0;
    for i in 0..3000i64 {
        if s.contains(&((i * 53) % 50021)) {
            hits = hits + 1;
        }
    }
    let checksum = hits * 100000 + s.len() as i64;
    report(checksum, t0);
}
