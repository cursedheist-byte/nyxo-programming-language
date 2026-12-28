//! Minimal DEFLATE (RFC 1951) / zlib (RFC 1950) decoder plus a stored-block
//! encoder, used by the PNG codec.  No external crates.
//!
//! The decoder implements all three block types (stored, fixed Huffman,
//! dynamic Huffman) with bounds checks on every output write so a malformed
//! stream cannot force unbounded allocation.  The encoder emits valid zlib
//! streams made of uncompressed (stored) DEFLATE blocks.

const fn make_crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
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
        t[i] = c;
        i += 1;
    }
    t
}

static CRC_TABLE: [u32; 256] = make_crc_table();

/// CRC-32 (IEEE, reflected, polynomial 0xEDB88320).
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// Adler-32 checksum as used by zlib.
pub fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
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

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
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
        Ok(Huffman { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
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

fn fixed_tables() -> Result<(Huffman, Huffman), String> {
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

fn inflate_codes(
    br: &mut BitReader,
    lit: &Huffman,
    dist: &Huffman,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), String> {
    loop {
        let sym = lit.decode(br)?;
        if sym < 256 {
            if out.len() >= max_out {
                return Err("DEFLATE output exceeds declared size".to_string());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = (sym - 257) as usize;
            if li >= 29 {
                return Err("invalid length symbol".to_string());
            }
            let length = LEN_BASE[li] as usize + br.bits(LEN_EXTRA[li])? as usize;
            let di = dist.decode(br)? as usize;
            if di >= 30 {
                return Err("invalid distance symbol".to_string());
            }
            let distance = DIST_BASE[di] as usize + br.bits(DIST_EXTRA[di])? as usize;
            if distance == 0 || distance > out.len() {
                return Err("distance points before start of output".to_string());
            }
            if out.len() + length > max_out {
                return Err("DEFLATE output exceeds declared size".to_string());
            }
            let start = out.len() - distance;
            for i in 0..length {
                let b = out[start + i];
                out.push(b);
            }
        }
    }
}

/// Inflate a raw DEFLATE stream, writing at most `max_out` bytes.
/// Returns the decoded bytes.
pub fn inflate(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut br = BitReader::new(data);
    let mut out: Vec<u8> = Vec::with_capacity(max_out.min(1 << 24));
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
                for _ in 0..len {
                    out.push(br.read_byte()?);
                }
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_codes(&mut br, &lit, &dist, &mut out, max_out)?;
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
    let mut out = Vec::with_capacity(expected_len.min(1 << 24));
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
                for _ in 0..len {
                    out.push(br.read_byte()?);
                }
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_codes(&mut br, &lit, &dist, &mut out, expected_len)?;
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
