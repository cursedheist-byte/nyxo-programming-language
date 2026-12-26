use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

struct Counter { value: i64 }
impl Counter {
    #[inline(never)]
    fn bump(&mut self, delta: i64) { self.value = self.value + delta; }
}
fn main() {
    let n: i64 = 50000;
    let t0 = Instant::now();
    let mut c = Counter { value: 0 };
    for _ in 0..n {
        c.bump(std::hint::black_box(1));
    }
    report(c.value, t0);
}
