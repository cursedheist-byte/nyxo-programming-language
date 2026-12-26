use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: i64 = 6000;
    let mut xs: Vec<i64> = Vec::with_capacity(n as usize);
    let mut x: i64 = 123456789;
    for _ in 0..n {
        x = (x * 1103515245 + 12345) % 2147483648;
        xs.push(x);
    }
    let t0 = Instant::now();
    xs.sort();
    let mut s: i64 = 0;
    for i in 0..n {
        s = (s + xs[i as usize] * (i % 17 + 1)) % 1000000007;
    }
    report(s, t0);
}
