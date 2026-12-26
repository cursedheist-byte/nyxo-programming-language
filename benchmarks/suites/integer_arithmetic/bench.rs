use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: i64 = 150000;
    let mut a: i64 = 12345;
    let mut b: i64 = 6789;
    let mut acc: i64 = 0;
    let t0 = Instant::now();
    for _i in 0..n {
        acc = acc + (a * 3 + b) / 7 - (a % 13);
        a = (a + 17) % 100000;
        b = (b * 31 + 7) % 100000;
    }
    report(acc, t0);
}
