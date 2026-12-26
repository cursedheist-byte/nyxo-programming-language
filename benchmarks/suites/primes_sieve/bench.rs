use std::time::Instant;
fn report(checksum: i64, t0: Instant) {
    let c = std::hint::black_box(checksum);
    println!("CHECKSUM {}", c);
    println!("ELAPSED_NS {}", t0.elapsed().as_nanos());
}

fn main() {
    let limit: i64 = 30000;
    let mut sieve: Vec<i64> = vec![1; (limit + 1) as usize];
    sieve[0] = 0;
    sieve[1] = 0;
    let t0 = Instant::now();
    let mut p: i64 = 2;
    while p * p <= limit {
        if sieve[p as usize] == 1 {
            let mut j = p * p;
            while j <= limit {
                sieve[j as usize] = 0;
                j = j + p;
            }
        }
        p = p + 1;
    }
    let mut count: i64 = 0;
    let mut last: i64 = 0;
    for i in 2..=limit {
        if sieve[i as usize] == 1 {
            count = count + 1;
            last = i;
        }
    }
    report(count * 100000 + last, t0);
}
