use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: i64 = 8000;
    let mut xs: Vec<i64> = Vec::with_capacity(n as usize);
    for i in 0..n {
        xs.push(i % 1000);
    }
    let t0 = Instant::now();
    let s: i64 = xs.iter().sum();
    let mn = *xs.iter().min().unwrap();
    let mx = *xs.iter().max().unwrap();
    let l = xs.len() as i64;
    let mut ys = xs.clone();
    ys.sort();
    let checksum = s * 1000 + mn * 100 + mx * 10 + l + ys[0] + ys[(n - 1) as usize];
    report(checksum, t0);
}
