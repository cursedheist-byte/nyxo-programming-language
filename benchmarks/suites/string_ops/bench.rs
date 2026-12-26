use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: i64 = 8000;
    let mut parts: Vec<String> = Vec::with_capacity(n as usize);
    for i in 0..n {
        parts.push(format!("item-{}", i));
    }
    let t0 = Instant::now();
    let text = parts.join(",");
    let sevens = text.bytes().filter(|&b| b == b'7').count() as i64;
    let rebuilt: Vec<&str> = text.split(',').collect();
    let lensum: i64 = rebuilt.iter().map(|p| p.len() as i64).sum();
    let checksum = (text.len() as i64) * 1000000 + sevens * 1000 + lensum % 1000;
    report(checksum, t0);
}
