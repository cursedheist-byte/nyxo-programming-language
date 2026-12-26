use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let mut total: i64 = 0;
    let t0 = Instant::now();
    for i in 0..600i64 {
        for j in 0..600i64 {
            total = total + (i + j) % 13;
        }
    }
    report(total, t0);
}
