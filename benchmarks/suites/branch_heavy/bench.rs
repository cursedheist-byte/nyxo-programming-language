use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: i64 = 200000;
    let mut total: i64 = 0;
    let t0 = Instant::now();
    for i in 0..n {
        let r = i % 5;
        if r == 0 { total = total + 1; }
        else if r == 1 { total = total + 2; }
        else if r == 2 { total = total - 1; }
        else if r == 3 { total = total + 3; }
        else { total = total - 2; }
    }
    report(total, t0);
}
