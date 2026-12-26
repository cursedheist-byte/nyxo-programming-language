use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

use std::collections::HashMap;
fn main() {
    let n: i64 = 2500;
    let mut d: HashMap<i64, i64> = HashMap::with_capacity(n as usize * 2);
    for i in 0..n {
        d.insert((i * 3) % 100003, i);
    }
    let t0 = Instant::now();
    let mut s: i64 = 0;
    for i in 0..n {
        s = s + d[&((i * 3) % 100003)];
    }
    let mut i = 0;
    while i < n {
        d.remove(&((i * 3) % 100003));
        i += 2;
    }
    let checksum = s * 1000 + d.len() as i64;
    report(checksum, t0);
}
