use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: i64 = 100000;
    let mut xs: Vec<i64> = Vec::with_capacity(n as usize);
    for i in 0..n {
        xs.push(i % 97);
    }
    let t0 = Instant::now();
    let mut s: i64 = 0;
    for i in 0..n {
        s = s + xs[i as usize];
        xs[i as usize] = (xs[i as usize] + 1) % 97;
    }
    for i in 0..n {
        s = s + xs[(n - 1 - i) as usize];
    }
    report(s, t0);
}
