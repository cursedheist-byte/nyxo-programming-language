use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

struct Point { x: i64, y: i64 }
impl Point {
    fn new(x: i64, y: i64) -> Point { Point { x, y } }
    fn norm(&self) -> i64 { self.x * 3 + self.y * 2 }
}
fn main() {
    let n: i64 = 15000;
    let mut total: i64 = 0;
    let t0 = Instant::now();
    for i in 0..n {
        let mut p = Box::new(Point::new(i % 100, i % 57));
        p.x = p.x + 1;
        total = total + p.norm();
    }
    report(total, t0);
}
