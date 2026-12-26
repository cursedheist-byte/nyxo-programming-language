use std::time::Instant;

// Fixed 256-bit unsigned integer, arithmetic performed modulo 2^200.
#[derive(Clone, Copy)]
struct U256 { w: [u64; 4] }
fn mask200(mut a: U256) -> U256 { a.w[3] &= 0xFF; a }
fn mul256(a: U256, b: U256) -> U256 {
    let mut r = U256 { w: [0; 4] };
    for i in 0..4usize {
        let mut carry: u128 = 0;
        for j in 0..(4 - i) {
            let cur = (a.w[i] as u128) * (b.w[j] as u128) + (r.w[i + j] as u128) + carry;
            r.w[i + j] = cur as u64;
            carry = cur >> 64;
        }
    }
    r
}
fn mul3add(a: U256, add: u64) -> U256 {
    let mut r = U256 { w: [0; 4] };
    let mut carry: u128 = add as u128;
    for i in 0..4usize {
        let cur = (a.w[i] as u128) * 3 + carry;
        r.w[i] = cur as u64;
        carry = cur >> 64;
    }
    r
}
fn addsmall(a: U256, add: u64) -> U256 {
    let mut r = a;
    let mut carry: u128 = add as u128;
    for i in 0..4usize {
        let cur = (r.w[i] as u128) + carry;
        r.w[i] = cur as u64;
        carry = cur >> 64;
    }
    r
}
fn dec_u256(mut a: U256) -> String {
    let mut chunks: Vec<u32> = Vec::new();
    loop {
        let mut rem: u128 = 0;
        for i in (0..4usize).rev() {
            let cur = (rem << 64) | (a.w[i] as u128);
            a.w[i] = (cur / 1000000000u128) as u64;
            rem = cur % 1000000000u128;
        }
        chunks.push(rem as u32);
        if a.w[0] | a.w[1] | a.w[2] | a.w[3] == 0 { break; }
    }
    let mut s = String::new();
    s.push_str(&chunks[chunks.len() - 1].to_string());
    for i in (0..chunks.len() - 1).rev() {
        s.push_str(&format!("{:09}", chunks[i]));
    }
    s
}

fn main() {
    let n: i64 = 40000;
    let mut x = U256 { w: [12345678901234567890, 0, 0, 0x80] };
    let t0 = Instant::now();
    for i in 0..n {
        x = mask200(mul3add(x, 7));
        x = mask200(addsmall(mul256(x, x), i as u64));
    }
    let ns = t0.elapsed().as_nanos();
    println!("CHECKSUM {}", dec_u256(x));
    println!("ELAPSED_NS {}", ns);
}
