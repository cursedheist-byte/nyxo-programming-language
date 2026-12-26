use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: i64 = 300000;
    let mut s: f64 = 0.0;
    let mut x: f64 = 1.0;
    let t0 = Instant::now();
    for i in 0..n {
        s = s + 1.0 / (x + (i as f64));
        x = x + 0.5;
    }
    let checksum = (s * 1000000.0) as i64;
    report(checksum, t0);
}
