use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let n: usize = 24;
    let mut a = vec![vec![0i64; n]; n];
    let mut b = vec![vec![0i64; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = ((i as i64) * 7 + (j as i64) * 3) % 11;
            b[i][j] = ((i as i64) * 5 + (j as i64) * 2) % 13;
        }
    }
    let t0 = Instant::now();
    let mut total: i64 = 0;
    for i in 0..n {
        for j in 0..n {
            let mut s: i64 = 0;
            for k in 0..n {
                s = s + a[i][k] * b[k][j];
            }
            total = (total + s) % 1000003;
        }
    }
    report(total, t0);
}
