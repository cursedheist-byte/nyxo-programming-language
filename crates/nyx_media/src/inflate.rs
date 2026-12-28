//! Minimal DEFLATE (RFC 1951) / zlib (RFC 1950) decoder plus a stored-block
//! encoder, used by the PNG codec.  No external crates.
//!
//! The decoder implements all three block types (stored, fixed Huffman,
//! dynamic Huffman) with bounds checks on every output write so a malformed
//! stream cannot force unbounded allocation.  The encoder emits valid zlib
//! streams made of uncompressed (stored) DEFLATE blocks.

const fn make_crc_tables() -> [[u32; 256]; 16] {
    let mut tables = [[0u32; 256]; 16];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1;
    while t < 16 {
        let mut i = 0;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xff) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
}

static CRC_TABLES: [[u32; 256]; 16] = make_crc_tables();

/// CRC-32 (IEEE, reflected, polynomial 0xEDB88320), slicing-by-16.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    let mut chunks = data.chunks_exact(16);
    for chunk in &mut chunks {
        let w0 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ c;
        let w1 = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let w2 = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let w3 = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        c = CRC_TABLES[15][(w0 & 0xff) as usize]
            ^ CRC_TABLES[14][((w0 >> 8) & 0xff) as usize]
            ^ CRC_TABLES[13][((w0 >> 16) & 0xff) as usize]
            ^ CRC_TABLES[12][((w0 >> 24) & 0xff) as usize]
            ^ CRC_TABLES[11][(w1 & 0xff) as usize]
            ^ CRC_TABLES[10][((w1 >> 8) & 0xff) as usize]
            ^ CRC_TABLES[9][((w1 >> 16) & 0xff) as usize]
            ^ CRC_TABLES[8][((w1 >> 24) & 0xff) as usize]
            ^ CRC_TABLES[7][(w2 & 0xff) as usize]
            ^ CRC_TABLES[6][((w2 >> 8) & 0xff) as usize]
            ^ CRC_TABLES[5][((w2 >> 16) & 0xff) as usize]
            ^ CRC_TABLES[4][((w2 >> 24) & 0xff) as usize]
            ^ CRC_TABLES[3][(w3 & 0xff) as usize]
            ^ CRC_TABLES[2][((w3 >> 8) & 0xff) as usize]
            ^ CRC_TABLES[1][((w3 >> 16) & 0xff) as usize]
            ^ CRC_TABLES[0][((w3 >> 24) & 0xff) as usize];
    }
    for &b in chunks.remainder() {
        c = CRC_TABLES[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// Incremental Adler-32 checksum as used by zlib.
pub struct Adler32 {
    a: u32,
    b: u32,
}

impl Adler32 {
    pub fn new() -> Self {
        Adler32 { a: 1, b: 0 }
    }

    /// Feed more bytes.  Uses the largest chunk that cannot overflow `u32`
    /// (`NMAX = 5552` in zlib), with an SSSE3 64-byte-per-iteration fast path
    /// when available and 8-byte unrolling with independent accumulators
    /// otherwise.
    pub fn update(&mut self, data: &[u8]) {
        let mut a = self.a;
        let mut b = self.b;
        let mut rest = data;
        while !rest.is_empty() {
            let take = rest.len().min(5552);
            let chunk = &rest[..take];
            rest = &rest[take..];
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if chunk.len() >= 64 && std::is_x86_feature_detected!("ssse3") {
                    // SAFETY: SSSE3 support verified immediately above; the
                    // chunk is at most 5552 bytes so `a`/`b` cannot overflow
                    // `u32` before the reduction below.
                    let (na, nb) = unsafe { adler32_update_ssse3(chunk, a, b) };
                    a = na % 65521;
                    b = nb % 65521;
                    continue;
                }
            }
            let mut i = 0usize;
            while i + 8 <= chunk.len() {
                // For 8 bytes x0..x7 the contribution to `a` is sum(x) and
                // to `b` is 8*a_old + 8*x0 + 7*x1 + ... + 1*x7.
                let x0 = chunk[i] as u32;
                let x1 = chunk[i + 1] as u32;
                let x2 = chunk[i + 2] as u32;
                let x3 = chunk[i + 3] as u32;
                let x4 = chunk[i + 4] as u32;
                let x5 = chunk[i + 5] as u32;
                let x6 = chunk[i + 6] as u32;
                let x7 = chunk[i + 7] as u32;
                let s = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                let weighted =
                    8 * x0 + 7 * x1 + 6 * x2 + 5 * x3 + 4 * x4 + 3 * x5 + 2 * x6 + x7;
                b = b.wrapping_add(8 * a + weighted);
                a = a.wrapping_add(s);
                i += 8;
            }
            while i + 4 <= chunk.len() {
                let x0 = chunk[i] as u32;
                let x1 = chunk[i + 1] as u32;
                let x2 = chunk[i + 2] as u32;
                let x3 = chunk[i + 3] as u32;
                b = b.wrapping_add(4 * a + 4 * x0 + 3 * x1 + 2 * x2 + x3);
                a = a.wrapping_add(x0 + x1 + x2 + x3);
                i += 4;
            }
            while i < chunk.len() {
                a += chunk[i] as u32;
                b += a;
                i += 1;
            }
            a %= 65521;
            b %= 65521;
        }
        self.a = a;
        self.b = b;
    }

    pub fn finish(&self) -> u32 {
        (self.b << 16) | self.a
    }
}

/// SSSE3 Adler-32 update for one zlib `NMAX` chunk (at most 5552 bytes).
///
/// Processes four 16-byte blocks per iteration.  For a block of bytes
/// `x0..x15` following accumulator state `(a, b)`, the sequential recurrence
/// adds `16*a + sum((16-t)*x_t)` to `b` and `sum(x_t)` to `a`; across four
/// blocks the weights become `64..49`, `48..33`, `32..17`, `16..1`, which fit
/// in signed 8-bit multiply-add operands.  Byte sums use `psadbw`; weighted
/// sums use `pmaddubsw` + `pmaddwd`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
unsafe fn adler32_update_ssse3(chunk: &[u8], a_in: u32, b_in: u32) -> (u32, u32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let w0 = _mm_setr_epi8(64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49);
    let w1 = _mm_setr_epi8(48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33);
    let w2 = _mm_setr_epi8(32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17);
    let w3 = _mm_setr_epi8(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    let zero = _mm_setzero_si128();
    let ones16 = _mm_set1_epi16(1);
    let mut a = a_in;
    let mut b = b_in;
    let ptr = chunk.as_ptr();
    let n = chunk.len();
    let mut i = 0usize;
    while i + 64 <= n {
        // SAFETY: `i + 64 <= n`, so all four 16-byte loads are in bounds.
        let p = ptr.add(i);
        let v0 = _mm_loadu_si128(p as *const __m128i);
        let v1 = _mm_loadu_si128(p.add(16) as *const __m128i);
        let v2 = _mm_loadu_si128(p.add(32) as *const __m128i);
        let v3 = _mm_loadu_si128(p.add(48) as *const __m128i);
        let sad0 = _mm_sad_epu8(v0, zero);
        let sad1 = _mm_sad_epu8(v1, zero);
        let sad2 = _mm_sad_epu8(v2, zero);
        let sad3 = _mm_sad_epu8(v3, zero);
        let sad = _mm_add_epi64(_mm_add_epi64(sad0, sad1), _mm_add_epi64(sad2, sad3));
        let s = (_mm_cvtsi128_si64(sad) as u64
            + _mm_cvtsi128_si64(_mm_srli_si128(sad, 8)) as u64) as u32;
        let q0 = _mm_madd_epi16(_mm_maddubs_epi16(v0, w0), ones16);
        let q1 = _mm_madd_epi16(_mm_maddubs_epi16(v1, w1), ones16);
        let q2 = _mm_madd_epi16(_mm_maddubs_epi16(v2, w2), ones16);
        let q3 = _mm_madd_epi16(_mm_maddubs_epi16(v3, w3), ones16);
        let q = _mm_add_epi32(_mm_add_epi32(q0, q1), _mm_add_epi32(q2, q3));
        let q = _mm_add_epi32(q, _mm_srli_si128(q, 8));
        let q = _mm_add_epi32(q, _mm_srli_si128(q, 4));
        let wsum = _mm_cvtsi128_si32(q) as u32;
        b = b.wrapping_add(64u32.wrapping_mul(a)).wrapping_add(wsum);
        a = a.wrapping_add(s);
        i += 64;
    }
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
        let sad = _mm_sad_epu8(v, zero);
        let s = (_mm_cvtsi128_si64(sad) as u64
            + _mm_cvtsi128_si64(_mm_srli_si128(sad, 8)) as u64) as u32;
        let q = _mm_madd_epi16(_mm_maddubs_epi16(v, w3), ones16);
        let q = _mm_add_epi32(q, _mm_srli_si128(q, 8));
        let q = _mm_add_epi32(q, _mm_srli_si128(q, 4));
        let wsum = _mm_cvtsi128_si32(q) as u32;
        b = b.wrapping_add(16u32.wrapping_mul(a)).wrapping_add(wsum);
        a = a.wrapping_add(s);
        i += 16;
    }
    while i < n {
        a = a.wrapping_add(chunk[i] as u32);
        b = b.wrapping_add(a);
        i += 1;
    }
    (a, b)
}

/// Adler-32 checksum as used by zlib.  Large buffers are split into
/// contiguous chunks over the shared CPU worker pool and combined with the
/// standard Adler composition identity.
pub fn adler32(data: &[u8]) -> u32 {
    const PARALLEL_MIN: usize = 262_144;
    let threads = nyx_tensor::cpu::configured_threads();
    if data.len() >= PARALLEL_MIN && threads > 1 {
        use std::sync::atomic::{AtomicU64, Ordering};
        let tasks = (threads * 4).min(64).min(data.len() / 32_768).max(2);
        let slots: Vec<AtomicU64> = (0..tasks).map(|_| AtomicU64::new(0)).collect();
        let len = data.len();
        nyx_tensor::cpu::parallel_for(tasks, threads.min(tasks), |t| {
            let c0 = t * len / tasks;
            let c1 = (t + 1) * len / tasks;
            let mut s = Adler32 { a: 0, b: 0 };
            s.update(&data[c0..c1]);
            slots[t].store(((s.a as u64) << 32) | s.b as u64, Ordering::Relaxed);
        });
        const MOD: u64 = 65_521;
        let mut a = 1u64;
        let mut b = 0u64;
        for (t, slot) in slots.iter().enumerate() {
            let c0 = t * len / tasks;
            let c1 = (t + 1) * len / tasks;
            let n = (c1 - c0) as u64;
            let v = slot.load(Ordering::Relaxed);
            let aj = v >> 32;
            let bj = v & 0xffff_ffff;
            b = (b + (n % MOD) * a + bj) % MOD;
            a = (a + aj) % MOD;
        }
        return ((b << 16) | a) as u32;
    }
    let mut s = Adler32::new();
    s.update(data);
    s.finish()
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.bitcnt < n {
            if self.pos >= self.data.len() {
                return Err("unexpected end of DEFLATE stream".to_string());
            }
            self.bitbuf |= (self.data[self.pos] as u64) << self.bitcnt;
            self.pos += 1;
            self.bitcnt += 8;
        }
        Ok(())
    }

    fn bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(v)
    }

    fn read_byte(&mut self) -> Result<u8, String> {
        Ok(self.bits(8)? as u8)
    }

    /// Top the bit buffer up from the input while there is room.  Used by the
    /// table-driven Huffman fast path; hitting the end of the stream is not an
    /// error here (the slow path still performs the exact bounds check).
    /// Bulk-loads 8 bytes at a time whenever possible.
    #[inline]
    fn refill(&mut self) {
        if self.bitcnt <= 56 && self.pos + 8 <= self.data.len() {
            let src = &self.data[self.pos..self.pos + 8];
            let v = u64::from_le_bytes([src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]]);
            let take_bytes = (64 - self.bitcnt) >> 3; // 1..=8 whole bytes fit
            let take_bits = take_bytes * 8;
            let masked = if take_bits == 64 {
                v
            } else {
                v & ((1u64 << take_bits) - 1)
            };
            self.bitbuf |= masked << self.bitcnt;
            self.pos += take_bytes as usize;
            self.bitcnt += take_bits;
        }
        while self.bitcnt <= 56 && self.pos < self.data.len() {
            self.bitbuf |= (self.data[self.pos] as u64) << self.bitcnt;
            self.pos += 1;
            self.bitcnt += 8;
        }
    }

    /// Append `len` bytes of a stored (uncompressed) block after alignment,
    /// copying straight from the input slice in bulk.
    fn copy_stored(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        let start = self.stream_byte_pos();
        if start + len > self.data.len() {
            return Err("unexpected end of DEFLATE stream".to_string());
        }
        out.extend_from_slice(&self.data[start..start + len]);
        self.pos = start + len;
        self.bitbuf = 0;
        self.bitcnt = 0;
        Ok(())
    }

    /// Discard bits up to the next byte boundary (partial byte only).
    fn align_byte(&mut self) {
        let drop = self.bitcnt % 8;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }

    /// Byte index of the next unread stream byte after aligning.
    fn stream_byte_pos(&self) -> usize {
        self.pos - (self.bitcnt / 8) as usize
    }
}

const HUFF_FAST_BITS: u32 = 10;
const HUFF_FAST_SIZE: usize = 1 << HUFF_FAST_BITS;
const HUFF_FAST_MASK: u64 = (HUFF_FAST_SIZE - 1) as u64;

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
    /// Packed `(code_length << 16) | symbol` for canonical codes of at most
    /// `HUFF_FAST_BITS` bits, indexed by the bit-reversed code (matching the
    /// LSB-first bit reader).  Zero means "not a short code / invalid"; those
    /// inputs fall back to the exact canonical decoder.
    fast: Vec<u32>,
}

impl Huffman {
    fn build(lengths: &[u8]) -> Result<Huffman, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize > 15 {
                return Err("Huffman code length exceeds 15".to_string());
            }
            counts[l as usize] += 1;
        }
        // A single code of length 1 (or all-zero table, handled lazily) is
        // permitted; over-subscribed tables are always rejected.
        let mut left: i32 = 1;
        for len in 1..=15 {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 {
                return Err("over-subscribed Huffman table".to_string());
            }
        }
        let mut offs = [0usize; 16];
        let mut total = 0usize;
        for len in 1..=15 {
            offs[len] = total;
            total += counts[len] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            let l = l as usize;
            if l != 0 {
                symbols[offs[l]] = sym as u16;
                offs[l] += 1;
            }
        }
        // Build the (bit-reversed) fast lookup table for canonical short
        // codes.  Canonical codes are assigned per RFC 1951: symbols sorted
        // by (length, symbol), with the numerical code increasing.
        let mut fast = vec![0u32; HUFF_FAST_SIZE];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15usize {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }
        for (sym, &l) in lengths.iter().enumerate() {
            let len = l as u32;
            if len == 0 {
                continue;
            }
            let c = next_code[len as usize];
            next_code[len as usize] = c + 1;
            if len <= HUFF_FAST_BITS {
                // Reverse the `len` code bits so the table index matches the
                // LSB-first bit stream (first transmitted code bit = index LSB).
                let mut rev = 0usize;
                let mut v = c;
                for _ in 0..len {
                    rev = (rev << 1) | (v & 1) as usize;
                    v >>= 1;
                }
                let entry = (len << 16) | (sym as u32);
                let step = 1usize << len;
                let mut idx = rev;
                while idx < HUFF_FAST_SIZE {
                    fast[idx] = entry;
                    idx += step;
                }
            }
        }
        Ok(Huffman {
            counts,
            symbols,
            fast,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        if br.bitcnt < (1 << 6) - 8 {
            br.refill();
        }
        if br.bitcnt > 0 {
            let entry = self.fast[(br.bitbuf & HUFF_FAST_MASK) as usize];
            if entry != 0 {
                let len = entry >> 16;
                if len <= br.bitcnt {
                    br.bitbuf >>= len;
                    br.bitcnt -= len;
                    return Ok((entry & 0xffff) as u16);
                }
            }
        }
        self.decode_slow(br)
    }

    #[inline]
    fn decode_slow(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=15 {
            code |= br.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let idx = (index + (code - first)) as usize;
                return self
                    .symbols
                    .get(idx)
                    .copied()
                    .ok_or_else(|| "invalid Huffman symbol".to_string());
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid Huffman code".to_string())
    }
}

fn fixed_tables() -> Result<&'static (Huffman, Huffman), String> {
    static FIXED: std::sync::OnceLock<Result<(Huffman, Huffman), String>> =
        std::sync::OnceLock::new();
    FIXED
        .get_or_init(|| {
            let mut lit = [0u8; 288];
            for (i, l) in lit.iter_mut().enumerate() {
                *l = match i {
                    0..=143 => 8,
                    144..=255 => 9,
                    256..=279 => 7,
                    _ => 8,
                };
            }
            let dist = [5u8; 32];
            Ok((Huffman::build(&lit)?, Huffman::build(&dist)?))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Top up the local bit buffer with whole bytes from `data`.  The fast path
/// loads 8 bytes at once and admits as many whole bytes as fit in the 64-bit
/// buffer; near the end of the stream it falls back to byte-at-a-time loads so
/// it never reads out of bounds.  This is best-effort: callers check the
/// available bit count before consuming forced bits.
#[inline(always)]
fn top_up(data: &[u8], pos: &mut usize, bitbuf: &mut u64, bitcnt: &mut u32) {
    if *bitcnt < 15 {
        if *pos + 8 <= data.len() {
            let p = *pos;
            let v = u64::from_le_bytes([
                data[p],
                data[p + 1],
                data[p + 2],
                data[p + 3],
                data[p + 4],
                data[p + 5],
                data[p + 6],
                data[p + 7],
            ]);
            let b = *bitcnt;
            *bitbuf |= v << b;
            let take = ((64 - b) >> 3) as usize; // 1..=8 whole bytes fit
            *pos = p + take;
            *bitcnt = b + (take as u32) * 8;
        } else {
            while *bitcnt <= 56 && *pos < data.len() {
                *bitbuf |= (data[*pos] as u64) << *bitcnt;
                *pos += 1;
                *bitcnt += 8;
            }
        }
    }
}

/// Read `n` bits (0..=16) LSB-first, refilling as required and failing on
/// unexpected end of stream.
#[inline(always)]
fn read_bits_fast(
    data: &[u8],
    pos: &mut usize,
    bitbuf: &mut u64,
    bitcnt: &mut u32,
    n: u32,
) -> Result<u32, String> {
    if n == 0 {
        return Ok(0);
    }
    if *bitcnt < n {
        top_up(data, pos, bitbuf, bitcnt);
        while *bitcnt < n && *pos < data.len() {
            *bitbuf |= (data[*pos] as u64) << *bitcnt;
            *pos += 1;
            *bitcnt += 8;
        }
        if *bitcnt < n {
            return Err("unexpected end of DEFLATE stream".to_string());
        }
    }
    let v = (*bitbuf & ((1u64 << n) - 1)) as u32;
    *bitbuf >>= n;
    *bitcnt -= n;
    Ok(v)
}

#[cold]
#[inline(never)]
fn decode_long(
    h: &Huffman,
    data: &[u8],
    pos: &mut usize,
    bitbuf: &mut u64,
    bitcnt: &mut u32,
) -> Result<u16, String> {
    let mut code: i32 = 0;
    let mut first: i32 = 0;
    let mut index: i32 = 0;
    for len in 1..=15 {
        if *bitcnt == 0 {
            if *pos >= data.len() {
                return Err("unexpected end of DEFLATE stream".to_string());
            }
            *bitbuf |= (data[*pos] as u64) << *bitcnt;
            *pos += 1;
            *bitcnt += 8;
        }
        code |= (*bitbuf & 1) as i32;
        *bitbuf >>= 1;
        *bitcnt -= 1;
        let count = h.counts[len] as i32;
        if code - count < first {
            let idx = (index + (code - first)) as usize;
            return h
                .symbols
                .get(idx)
                .copied()
                .ok_or_else(|| "invalid Huffman symbol".to_string());
        }
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    Err("invalid Huffman code".to_string())
}

/// Decode one symbol using the 10-bit lookup table, spilling to the canonical
/// bit-by-bit decoder only for longer codes (rare on typical PNG streams).
#[inline(always)]
fn decode_symbol(
    h: &Huffman,
    data: &[u8],
    pos: &mut usize,
    bitbuf: &mut u64,
    bitcnt: &mut u32,
) -> Result<u16, String> {
    top_up(data, pos, bitbuf, bitcnt);
    let entry = h.fast[(*bitbuf & HUFF_FAST_MASK) as usize];
    if entry != 0 {
        let len = entry >> 16;
        if len <= *bitcnt {
            *bitbuf >>= len;
            *bitcnt -= len;
            return Ok((entry & 0xffff) as u16);
        }
    }
    decode_long(h, data, pos, bitbuf, bitcnt)
}

fn inflate_codes(
    br: &mut BitReader,
    lit: &Huffman,
    dist: &Huffman,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), String> {
    if out.len() > max_out {
        return Err("DEFLATE output exceeds declared size".to_string());
    }
    if out.capacity() < max_out {
        out.reserve(max_out - out.len());
    }
    let base = out.as_mut_ptr();
    let mut written = out.len();
    let data = br.data;
    let mut pos = br.pos;
    let mut bitbuf = br.bitbuf;
    let mut bitcnt = br.bitcnt;
    let result = (|| -> Result<(), String> {
        loop {
            let sym = decode_symbol(lit, data, &mut pos, &mut bitbuf, &mut bitcnt)?;
            if sym < 256 {
                if written >= max_out {
                    return Err("DEFLATE output exceeds declared size".to_string());
                }
                // SAFETY: capacity was reserved for `max_out` bytes and
                // `written < max_out`.
                unsafe {
                    *base.add(written) = sym as u8;
                }
                written += 1;
            } else if sym == 256 {
                return Ok(());
            } else {
                let li = (sym - 257) as usize;
                if li >= 29 {
                    return Err("invalid length symbol".to_string());
                }
                let length = LEN_BASE[li] as usize
                    + read_bits_fast(data, &mut pos, &mut bitbuf, &mut bitcnt, LEN_EXTRA[li])?
                        as usize;
                let dsym = decode_symbol(dist, data, &mut pos, &mut bitbuf, &mut bitcnt)?;
                let di = dsym as usize;
                if di >= 30 {
                    return Err("invalid distance symbol".to_string());
                }
                let distance = DIST_BASE[di] as usize
                    + read_bits_fast(data, &mut pos, &mut bitbuf, &mut bitcnt, DIST_EXTRA[di])?
                        as usize;
                if distance == 0 || distance > written {
                    return Err("distance points before start of output".to_string());
                }
                if written + length > max_out {
                    return Err("DEFLATE output exceeds declared size".to_string());
                }
                let start = written - distance;
                if distance >= length {
                    // SAFETY: source and destination ranges are disjoint and
                    // both inside the reserved `max_out` buffer.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            base.add(start),
                            base.add(written),
                            length,
                        );
                    }
                    written += length;
                } else if distance == 1 {
                    // SAFETY: run-length fill inside the reserved buffer.
                    unsafe {
                        std::ptr::write_bytes(base.add(written), *base.add(start), length);
                    }
                    written += length;
                } else {
                    // Overlapping copy: repeat the `distance`-byte period.  Each
                    // chunk is at most `distance` bytes, so source and
                    // destination do not overlap.
                    let mut remaining = length;
                    let mut dst = written;
                    while remaining > 0 {
                        let n = remaining.min(distance);
                        // SAFETY: [dst-distance..dst) is initialised and
                        // disjoint from [dst..dst+n).
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                base.add(dst - distance),
                                base.add(dst),
                                n,
                            );
                        }
                        dst += n;
                        remaining -= n;
                    }
                    written += length;
                }
            }
        }
    })();
    br.pos = pos;
    br.bitbuf = bitbuf;
    br.bitcnt = bitcnt;
    // SAFETY: exactly `written - old_len` bytes were initialised above.
    unsafe {
        out.set_len(written);
    }
    result
}

/// Inflate a raw DEFLATE stream, writing at most `max_out` bytes.
/// Returns the decoded bytes.
pub fn inflate(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut br = BitReader::new(data);
    let mut out: Vec<u8> = Vec::with_capacity(max_out.min(1 << 26));
    loop {
        let bfinal = br.bits(1)?;
        let btype = br.bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_byte()? as usize | ((br.read_byte()? as usize) << 8);
                let nlen = br.read_byte()? as usize | ((br.read_byte()? as usize) << 8);
                if len != (!nlen & 0xffff) {
                    return Err("stored block LEN/NLEN mismatch".to_string());
                }
                if out.len() + len > max_out {
                    return Err("DEFLATE output exceeds declared size".to_string());
                }
                br.copy_stored(len, &mut out)?;
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_codes(&mut br, lit, dist, &mut out, max_out)?;
            }
            2 => {
                let hlit = br.bits(5)? as usize + 257;
                let hdist = br.bits(5)? as usize + 1;
                let hclen = br.bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err("invalid dynamic Huffman header".to_string());
                }
                let mut cl = [0u8; 19];
                for i in 0..hclen {
                    cl[CODE_LEN_ORDER[i]] = br.bits(3)? as u8;
                }
                let cl_tree = Huffman::build(&cl)?;
                let mut lengths = vec![0u8; hlit + hdist];
                let mut i = 0usize;
                while i < lengths.len() {
                    let sym = cl_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => {
                            lengths[i] = sym as u8;
                            i += 1;
                        }
                        16 => {
                            if i == 0 {
                                return Err("repeat symbol with no previous length".to_string());
                            }
                            let prev = lengths[i - 1];
                            let rep = 3 + br.bits(2)? as usize;
                            if i + rep > lengths.len() {
                                return Err("code length repeat overflows table".to_string());
                            }
                            for _ in 0..rep {
                                lengths[i] = prev;
                                i += 1;
                            }
                        }
                        17 => {
                            let rep = 3 + br.bits(3)? as usize;
                            if i + rep > lengths.len() {
                                return Err("zero repeat overflows table".to_string());
                            }
                            i += rep;
                        }
                        18 => {
                            let rep = 11 + br.bits(7)? as usize;
                            if i + rep > lengths.len() {
                                return Err("zero repeat overflows table".to_string());
                            }
                            i += rep;
                        }
                        _ => return Err("invalid code length symbol".to_string()),
                    }
                }
                if lengths[256] == 0 {
                    return Err("dynamic block has no end-of-block code".to_string());
                }
                let lit = Huffman::build(&lengths[..hlit])?;
                let dist = Huffman::build(&lengths[hlit..])?;
                inflate_codes(&mut br, &lit, &dist, &mut out, max_out)?;
            }
            _ => return Err("reserved DEFLATE block type 3".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

/// Decompress a zlib stream whose uncompressed payload is exactly
/// `expected_len` bytes (checked, along with the Adler-32 trailer).
pub fn zlib_decompress(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0f != 8 {
        return Err("zlib compression method is not DEFLATE".to_string());
    }
    if (((cmf as u16) << 8) | flg as u16) % 31 != 0 {
        return Err("zlib header check bits mismatch".to_string());
    }
    if flg & 0x20 != 0 {
        return Err("zlib preset dictionary is not supported".to_string());
    }
    let mut br = BitReader::new(&data[2..]);
    let mut out = Vec::with_capacity(expected_len.min(1 << 26));
    loop {
        let bfinal = br.bits(1)?;
        let btype = br.bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_byte()? as usize | ((br.read_byte()? as usize) << 8);
                let nlen = br.read_byte()? as usize | ((br.read_byte()? as usize) << 8);
                if len != (!nlen & 0xffff) {
                    return Err("stored block LEN/NLEN mismatch".to_string());
                }
                if out.len() + len > expected_len {
                    return Err("zlib payload exceeds declared size".to_string());
                }
                br.copy_stored(len, &mut out)?;
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_codes(&mut br, lit, dist, &mut out, expected_len)?;
            }
            2 => {
                let hlit = br.bits(5)? as usize + 257;
                let hdist = br.bits(5)? as usize + 1;
                let hclen = br.bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err("invalid dynamic Huffman header".to_string());
                }
                let mut cl = [0u8; 19];
                for i in 0..hclen {
                    cl[CODE_LEN_ORDER[i]] = br.bits(3)? as u8;
                }
                let cl_tree = Huffman::build(&cl)?;
                let mut lengths = vec![0u8; hlit + hdist];
                let mut i = 0usize;
                while i < lengths.len() {
                    let sym = cl_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => {
                            lengths[i] = sym as u8;
                            i += 1;
                        }
                        16 => {
                            if i == 0 {
                                return Err("repeat symbol with no previous length".to_string());
                            }
                            let prev = lengths[i - 1];
                            let rep = 3 + br.bits(2)? as usize;
                            if i + rep > lengths.len() {
                                return Err("code length repeat overflows table".to_string());
                            }
                            for _ in 0..rep {
                                lengths[i] = prev;
                                i += 1;
                            }
                        }
                        17 => {
                            let rep = 3 + br.bits(3)? as usize;
                            if i + rep > lengths.len() {
                                return Err("zero repeat overflows table".to_string());
                            }
                            i += rep;
                        }
                        18 => {
                            let rep = 11 + br.bits(7)? as usize;
                            if i + rep > lengths.len() {
                                return Err("zero repeat overflows table".to_string());
                            }
                            i += rep;
                        }
                        _ => return Err("invalid code length symbol".to_string()),
                    }
                }
                if lengths[256] == 0 {
                    return Err("dynamic block has no end-of-block code".to_string());
                }
                let lit = Huffman::build(&lengths[..hlit])?;
                let dist = Huffman::build(&lengths[hlit..])?;
                inflate_codes(&mut br, &lit, &dist, &mut out, expected_len)?;
            }
            _ => return Err("reserved DEFLATE block type 3".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    br.align_byte();
    let end = 2 + br.stream_byte_pos();
    if end + 4 > data.len() {
        return Err("zlib stream is missing its Adler-32 trailer".to_string());
    }
    let stored = u32::from_be_bytes([data[end], data[end + 1], data[end + 2], data[end + 3]]);
    if out.len() != expected_len {
        return Err(format!(
            "zlib payload length {} does not match expected {}",
            out.len(),
            expected_len
        ));
    }
    let actual = adler32(&out);
    if actual != stored {
        return Err(format!(
            "zlib Adler-32 mismatch (stored {:08x}, computed {:08x})",
            stored, actual
        ));
    }
    Ok(out)
}

/// Compress into a valid zlib stream using uncompressed (stored) blocks.
/// Blocks hold at most 65531 bytes, matching zlib's `deflate_stored` chunking
/// so the output is byte-identical to `zlib.compress(data, 0)`.
pub fn zlib_compress_stored(data: &[u8]) -> Vec<u8> {
    const STORED_CHUNK: usize = 65531;
    let mut out = Vec::with_capacity(data.len() + data.len() / STORED_CHUNK * 5 + 16);
    out.push(0x78);
    out.push(0x01);
    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
    } else {
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(STORED_CHUNK);
            let last = off + chunk == data.len();
            out.push(if last { 0x01 } else { 0x00 });
            let len = chunk as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(&data[off..off + chunk]);
            off += chunk;
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}
