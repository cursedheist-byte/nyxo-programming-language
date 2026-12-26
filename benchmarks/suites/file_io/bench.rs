use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let path = "bench_file_io_tmp.dat";
    let lines: i64 = 20000;
    let mut data = String::with_capacity(lines as usize * 24);
    for i in 0..lines {
        if i > 0 { data.push('\n'); }
        data.push_str(&format!("line {} value {}", i, i * 7));
    }
    let t0 = Instant::now();
    std::fs::write(path, &data).unwrap();
    let content = std::fs::read_to_string(path).unwrap();
    let after = content.split('\n').count() as i64;
    let _ = std::fs::remove_file(path);
    let checksum = (content.len() as i64) * 100 + after;
    report(checksum, t0);
}
