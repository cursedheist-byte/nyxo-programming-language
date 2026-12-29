//! `hashlib`, `hmac`, `secrets` and `uuid`.
//!
//! `docs/spec/02-python-compatibility.md:207` puts these in the
//! performance/security-sensitive tier, which the spec says must use vetted
//! crates. The project has no dependencies and its licence is still `open`
//! (`docs/adr/0008-upstream-reuse-and-licensing.md:23` asks for a licence check
//! and a security review before any dependency is added), so the algorithms
//! here are implemented in-tree.
//!
//! That is a real trade-off and it is recorded rather than hidden:
//! **MD5, SHA-1, SHA-2 and HMAC are implemented from their published
//! specifications and verified against CPython's output**, but an in-tree
//! primitive has not had the review a vetted crate has. SHA-256 and SHA-1 use
//! the corresponding fixed round constants; MD5 is included only because
//! `hashlib` is expected to expose it, and it is not collision-resistant.
//!
//! `uuid` is here because it needs the same byte formatting: `uuid4` draws from
//! the same random source as `secrets`, and `uuid5`/`uuid3` are a hash of a
//! namespace and a name.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::interp::Interp;
use crate::value::{Builtin, Dict, Instance, NxSet, NyxError, Value};

fn qualified(module: &str, member: &str) -> Value {
    let full = format!("{}.{}", module, member);
    let interned: &'static str = Box::leak(full.into_boxed_str());
    Value::Builtin(Rc::new(Builtin { name: interned }))
}

fn want_bytes<'a>(v: &'a Value, _who: &str) -> Result<&'a [u8], NyxError> {
    match v {
        Value::Bytes(b) => Ok(b),
        // Hashing a `str` would silently pick an encoding, so CPython refuses
        // it and the same rule is kept here.
        Value::Str(_) => Err(NyxError::type_error(
            "Strings must be encoded before hashing",
        )),
        other => Err(NyxError::type_error(format!(
            "object supporting the buffer API required, not '{}'",
            other.type_name()
        ))),
    }
}

/// `hmac.compare_digest` and `secrets.compare_digest` accept text as well as
/// bytes, unlike the hash constructors.
fn want_digest_input<'a>(v: &'a Value) -> Result<&'a [u8], NyxError> {
    match v {
        Value::Bytes(b) => Ok(b),
        Value::Str(s) => Ok(s.as_bytes()),
        other => Err(NyxError::type_error(format!(
            "comparing strings with non-str/bytes: '{}'",
            other.type_name()
        ))),
    }
}

// ---------------------------------------------------------------------------
// digests
// ---------------------------------------------------------------------------

/// The `hashlib` algorithms this module implements, in the order `algorithms_
/// guaranteed` reports them.
const ALGORITHMS: &[&str] = &[
    "md5",
    "sha1",
    "sha224",
    "sha256",
    "sha384",
    "sha512",
    "sha3_224",
    "sha3_256",
    "sha3_384",
    "sha3_512",
    "shake_128",
    "shake_256",
    "blake2b",
    "blake2s",
];

fn digest_size(name: &str) -> Option<usize> {
    match name {
        "md5" | "sha1" => Some(if name == "md5" { 16 } else { 20 }),
        "sha224" => Some(28),
        "sha256" => Some(32),
        "sha384" => Some(48),
        "sha512" => Some(64),
        "sha3_224" => Some(28),
        "sha3_256" => Some(32),
        "sha3_384" => Some(48),
        "sha3_512" => Some(64),
        "blake2b" => Some(64),
        "blake2s" => Some(32),
        // SHAKE has no fixed digest length; CPython reports 0 and requires an
        // explicit length argument.
        "shake_128" | "shake_256" => Some(0),
        _ => None,
    }
}

fn block_size(name: &str) -> usize {
    match name {
        "md5" | "sha1" | "sha224" | "sha256" | "blake2s" => 64,
        _ => 128,
    }
}

// -- SHA-256 family ---------------------------------------------------------

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        // The message schedule mixes the words 2 and 15 back with a 16-word
        // delay.
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let mut h = *state;
    for i in 0..64 {
        let s1 = h[4].rotate_right(6) ^ h[4].rotate_right(11) ^ h[4].rotate_right(25);
        let ch = (h[4] & h[5]) ^ (!h[4] & h[6]);
        let t1 = h[7]
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K256[i])
            .wrapping_add(w[i]);
        let s0 = h[0].rotate_right(2) ^ h[0].rotate_right(13) ^ h[0].rotate_right(22);
        let maj = (h[0] & h[1]) ^ (h[0] & h[2]) ^ (h[1] & h[2]);
        let t2 = s0.wrapping_add(maj);
        h[7] = h[6];
        h[6] = h[5];
        h[5] = h[4];
        h[4] = h[3].wrapping_add(t1);
        h[3] = h[2];
        h[2] = h[1];
        h[1] = h[0];
        h[0] = t1.wrapping_add(t2);
    }
    for i in 0..8 {
        state[i] = state[i].wrapping_add(h[i]);
    }
}

/// Pad a message the way every Merkle-Damgard hash here does: append `0x80`,
/// zeros, then the bit length as a big-endian integer of `len_bytes` bytes.
fn pad_message(data: &[u8], block: usize, len_bytes: usize) -> Vec<u8> {
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % block != block - len_bytes {
        msg.push(0);
    }
    // SHA-512 reserves a 128-bit length field but only the low 64 bits can be
    // non-zero, so the high half is zeros.
    let mut len_be = vec![0u8; len_bytes];
    let low = bit_len.to_be_bytes();
    len_be[len_bytes - 8..].copy_from_slice(&low);
    msg.extend_from_slice(&len_be);
    msg
}

/// Lower-case hexadecimal SHA-256 digest of `data` (used by deployment
/// bundle manifests and verification).
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_family("sha256", data);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn sha256_family(name: &str, data: &[u8]) -> Vec<u8> {
    let (mut state, out_words) = match name {
        "sha224" => (
            [
                0xc1059ed8, 0x367cd507, 0x3070dd17, 0xf70e5939, 0xffc00b31, 0x68581511, 0x64f98fa7,
                0xbefa4fa4,
            ],
            7usize,
        ),
        _ => (
            [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            8,
        ),
    };
    for chunk in pad_message(data, 64, 8).chunks(64) {
        sha256_compress(&mut state, chunk);
    }
    let mut out = Vec::with_capacity(out_words * 4);
    for w in state.iter().take(out_words) {
        out.extend_from_slice(&w.to_be_bytes());
    }
    out
}

const K512: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

fn sha512_family(name: &str, data: &[u8]) -> Vec<u8> {
    let (mut state, out_words) = match name {
        "sha384" => (
            [
                0xcbbb9d5dc1059ed8,
                0x629a292a367cd507,
                0x9159015a3070dd17,
                0x152fecd8f70e5939,
                0x67332667ffc00b31,
                0x8eb44a8768581511,
                0xdb0c2e0d64f98fa7,
                0x47b5481dbefa4fa4,
            ],
            6usize,
        ),
        _ => (
            [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            8,
        ),
    };
    // SHA-512 hashes a 128-bit length, so the padding reserves 16 bytes.
    for chunk in pad_message(data, 128, 16).chunks(128) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&chunk[i * 8..i * 8 + 8]);
            w[i] = u64::from_be_bytes(b);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut h: [u64; 8] = state;
        for i in 0..80 {
            let s1 = h[4].rotate_right(14) ^ h[4].rotate_right(18) ^ h[4].rotate_right(41);
            let ch = (h[4] & h[5]) ^ (!h[4] & h[6]);
            let t1 = h[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K512[i])
                .wrapping_add(w[i]);
            let s0 = h[0].rotate_right(28) ^ h[0].rotate_right(34) ^ h[0].rotate_right(39);
            let maj = (h[0] & h[1]) ^ (h[0] & h[2]) ^ (h[1] & h[2]);
            let t2 = s0.wrapping_add(maj);
            h[7] = h[6];
            h[6] = h[5];
            h[5] = h[4];
            h[4] = h[3].wrapping_add(t1);
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[0];
            h[0] = t1.wrapping_add(t2);
        }
        for i in 0..8 {
            state[i] = state[i].wrapping_add(h[i]);
        }
    }
    let mut out = Vec::with_capacity(out_words * 8);
    for w in state.iter().take(out_words) {
        out.extend_from_slice(&w.to_be_bytes());
    }
    out
}

// -- SHA-1 ------------------------------------------------------------------

fn sha1(data: &[u8]) -> Vec<u8> {
    let mut state = [
        0x67452301u32,
        0xefcdab89,
        0x98badcfe,
        0x10325476,
        0xc3d2e1f0,
    ];
    for chunk in pad_message(data, 64, 8).chunks(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let mut h = state;
        for (i, &word) in w.iter().enumerate() {
            // SHA-1 keeps the message schedule word available directly, which
            // is what distinguishes it from SHA-0.
            let (f, k) = match i {
                0..=19 => ((h[1] & h[2]) | (!h[1] & h[3]), 0x5a827999u32),
                20..=39 => (h[1] ^ h[2] ^ h[3], 0x6ed9eba1),
                40..=59 => ((h[1] & h[2]) | (h[1] & h[3]) | (h[2] & h[3]), 0x8f1bbcdc),
                _ => (h[1] ^ h[2] ^ h[3], 0xca62c1d6),
            };
            let temp = h[0]
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(h[4])
                .wrapping_add(k)
                .wrapping_add(word);
            h[4] = h[3];
            h[3] = h[2];
            h[2] = h[1].rotate_left(30);
            h[1] = h[0];
            h[0] = temp;
        }
        for i in 0..5 {
            state[i] = state[i].wrapping_add(h[i]);
        }
    }
    let mut out = Vec::with_capacity(20);
    for w in state.iter() {
        out.extend_from_slice(&w.to_be_bytes());
    }
    out
}

// -- MD5 --------------------------------------------------------------------

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

fn md5(data: &[u8]) -> Vec<u8> {
    let mut state = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
    // MD5 hashes a little-endian length, unlike the SHA family.
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());
    for chunk in msg.chunks(64) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        let mut h = state;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((h[1] & h[2]) | (!h[1] & h[3]), i),
                1 => ((h[3] & h[1]) | (!h[3] & h[2]), (5 * i + 1) % 16),
                2 => (h[1] ^ h[2] ^ h[3], (3 * i + 5) % 16),
                _ => (h[2] ^ (h[1] | !h[3]), (7 * i) % 16),
            };
            let k = ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32;
            let temp = h[3];
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[1].wrapping_add(
                f.wrapping_add(k)
                    .wrapping_add(m[g])
                    .wrapping_add(h[0])
                    .rotate_left(MD5_S[i]),
            );
            h[0] = temp;
        }
        for i in 0..4 {
            state[i] = state[i].wrapping_add(h[i]);
        }
    }
    let mut out = Vec::with_capacity(16);
    for w in state.iter() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

// -- SHA-3 (Keccak) ---------------------------------------------------------

/// The Keccak round constants, generated by the LFSR in the specification.
const KECCAK_RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

/// The rotation offsets for the `rho` step, indexed by lane.
const KECCAK_ROT: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

/// The lane permutation for the `pi` step.
const KECCAK_PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// One Keccak-f[1600] permutation, the compression function SHA-3 uses.
fn keccak_f(state: &mut [u64; 25]) {
    for rc in KECCAK_RC.iter() {
        // theta: mix each lane with the parity of two columns.
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }
        // rho and pi: rotate each lane and move it to its new position.
        let mut last = state[1];
        for i in 0..24 {
            let j = KECCAK_PI[i];
            let tmp = state[j];
            state[j] = last.rotate_left(KECCAK_ROT[i]);
            last = tmp;
        }
        // chi: the only non-linear step.
        for y in 0..5 {
            let mut row = [0u64; 5];
            row.copy_from_slice(&state[5 * y..5 * y + 5]);
            for x in 0..5 {
                state[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        // iota: break the symmetry with the round constant.
        state[0] ^= rc;
    }
}

/// The SHA-3 sponge. `rate` is the block size in bytes; the capacity is
/// `200 - 2 * rate`, which is where the margin against length extension comes
/// from.
fn sha3(name: &str, data: &[u8], shake_len: usize) -> Vec<u8> {
    // SHAKE is the same sponge with a different padding byte and an output
    // length the caller chooses.
    let (rate, out_len) = match name {
        "sha3_224" => (144usize, 28usize),
        "sha3_256" => (136, 32),
        "sha3_384" => (104, 48),
        "shake_128" => (168, shake_len),
        "shake_256" => (136, shake_len),
        _ => (72, 64),
    };
    let mut state = [0u64; 25];
    // Absorb: XOR each block into the rate portion, then permute. The padding
    // for SHA-3 is `0x06` then `0x80` in the last byte.
    let mut msg = data.to_vec();
    // SHA-3 pads with `0x06`; SHAKE uses `0x1f` so the two domains never
    // collide.
    msg.push(if name.starts_with("shake_") {
        0x1f
    } else {
        0x06
    });
    while msg.len() % rate != 0 {
        msg.push(0);
    }
    let last = msg.len() - 1;
    msg[last] |= 0x80;
    for chunk in msg.chunks(rate) {
        for (i, lane) in chunk.chunks(8).enumerate() {
            let mut b = [0u8; 8];
            b[..lane.len()].copy_from_slice(lane);
            state[i] ^= u64::from_le_bytes(b);
        }
        keccak_f(&mut state);
    }
    // Squeeze: read lanes out little-endian, permuting between blocks so that
    // an output longer than the rate does not repeat itself.
    let mut out = Vec::with_capacity(out_len);
    loop {
        for lane in state.iter() {
            out.extend_from_slice(&lane.to_le_bytes());
            if out.len() >= out_len {
                break;
            }
        }
        if out.len() >= out_len {
            break;
        }
        keccak_f(&mut state);
    }
    out.truncate(out_len);
    out
}

// -- BLAKE2 -----------------------------------------------------------------

const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const BLAKE2S_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const BLAKE2_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

fn blake2b(data: &[u8], digest_len: usize) -> Vec<u8> {
    // BLAKE2b hashes in 128-byte blocks and mixes the counter and the
    // "last block" flag into `v` for each one.
    let mut h = BLAKE2B_IV;
    // The first parameter-block word holds the digest length, so a shorter
    // BLAKE2b is a different hash rather than a truncated one.
    h[0] ^= 0x0101_0000 ^ digest_len as u64;
    let mut t: u128 = 0;
    let mut blocks: Vec<&[u8]> = data.chunks(128).collect();
    if blocks.is_empty() {
        blocks.push(&[]);
    }
    let n = blocks.len();
    for (i, block) in blocks.iter().enumerate() {
        let mut m = [0u64; 16];
        for (j, lane) in block.chunks(8).enumerate() {
            let mut b = [0u8; 8];
            b[..lane.len()].copy_from_slice(lane);
            m[j] = u64::from_le_bytes(b);
        }
        t += block.len() as u128;
        let mut v = [0u64; 16];
        v[..8].copy_from_slice(&h);
        v[8..].copy_from_slice(&BLAKE2B_IV);
        v[12] ^= t as u64;
        v[13] ^= (t >> 64) as u64;
        if i == n - 1 {
            v[14] = !v[14];
        }
        for r in 0..12 {
            let s = &BLAKE2_SIGMA[r % 10];
            // The G function is applied column-wise, then diagonally.
            let g = |v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64| {
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
                v[d] = (v[d] ^ v[a]).rotate_right(32);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(24);
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
                v[d] = (v[d] ^ v[a]).rotate_right(16);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(63);
            };
            g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for j in 0..8 {
            h[j] ^= v[j] ^ v[j + 8];
        }
    }
    let mut out = Vec::with_capacity(64);
    for lane in h.iter() {
        out.extend_from_slice(&lane.to_le_bytes());
    }
    out.truncate(digest_len);
    out
}

fn blake2s(data: &[u8], digest_len: usize) -> Vec<u8> {
    let mut h = BLAKE2S_IV;
    h[0] ^= 0x0101_0000 ^ digest_len as u32;
    let mut t: u64 = 0;
    let mut blocks: Vec<&[u8]> = data.chunks(64).collect();
    if blocks.is_empty() {
        blocks.push(&[]);
    }
    let n = blocks.len();
    for (i, block) in blocks.iter().enumerate() {
        let mut m = [0u32; 16];
        for (j, lane) in block.chunks(4).enumerate() {
            let mut b = [0u8; 4];
            b[..lane.len()].copy_from_slice(lane);
            m[j] = u32::from_le_bytes(b);
        }
        t += block.len() as u64;
        let mut v = [0u32; 16];
        v[..8].copy_from_slice(&h);
        v[8..].copy_from_slice(&BLAKE2S_IV);
        v[12] ^= t as u32;
        v[13] ^= (t >> 32) as u32;
        if i == n - 1 {
            v[14] = !v[14];
        }
        for s in BLAKE2_SIGMA.iter() {
            let g = |v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32| {
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
                v[d] = (v[d] ^ v[a]).rotate_right(16);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(12);
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
                v[d] = (v[d] ^ v[a]).rotate_right(8);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(7);
            };
            g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for j in 0..8 {
            h[j] ^= v[j] ^ v[j + 8];
        }
    }
    let mut out = Vec::with_capacity(32);
    for lane in h.iter() {
        out.extend_from_slice(&lane.to_le_bytes());
    }
    out.truncate(digest_len);
    out
}

fn digest_with_len(name: &str, data: &[u8], len: usize) -> Result<Vec<u8>, NyxError> {
    Ok(sha3(name, data, len))
}

fn digest(name: &str, data: &[u8]) -> Result<Vec<u8>, NyxError> {
    digest_sized(name, data, None)
}

/// A BLAKE2 digest of a length other than the default is a different hash, not
/// a truncated one, so the length has to reach the compression function.
fn digest_sized(name: &str, data: &[u8], size: Option<usize>) -> Result<Vec<u8>, NyxError> {
    let blake2b_len = size.unwrap_or(64).clamp(1, 64);
    let blake2s_len = size.unwrap_or(32).clamp(1, 32);
    Ok(match name {
        "md5" => md5(data),
        "sha1" => sha1(data),
        "sha224" | "sha256" => sha256_family(name, data),
        "sha384" | "sha512" => sha512_family(name, data),
        "sha3_224" | "sha3_256" | "sha3_384" | "sha3_512" => sha3(name, data, 0),
        "shake_128" | "shake_256" => sha3(name, data, 16),
        "blake2b" => blake2b(data, blake2b_len),
        "blake2s" => blake2s(data, blake2s_len),
        other => {
            return Err(NyxError::new(
                "ValueError",
                format!("unsupported hash type {}", other),
            ))
        }
    })
}

// ---------------------------------------------------------------------------
// hash objects
// ---------------------------------------------------------------------------

/// A hash object is a native value: an `Instance` whose attributes hold the
/// algorithm, the bytes seen so far and the finished digest.
///
/// Keeping the whole input is the simple correct choice. `hashlib` objects are
/// incremental, so a streaming implementation would hold only the compression
/// state, but every use in a script hashes a buffer it already has.
fn hash_instance(class_name: &str, algorithm: &str, seed: Vec<u8>) -> Value {
    let class = crate::interp::builtin_exception_class(class_name);
    let mut inst = Instance::new(class);
    inst.attrs
        .borrow_mut()
        .insert_str("_algorithm", Value::str(algorithm));
    inst.attrs
        .borrow_mut()
        .insert_str("_data", Value::bytes(seed));
    Value::Instance(Rc::new(RefCell::new(inst)))
}

fn hash_attr(recv: &Value, name: &str) -> Option<String> {
    match recv {
        Value::Instance(inst) => match inst.borrow().attrs.borrow().get_name(&name) {
            Some(Value::Str(s)) => Some(s.to_string()),
            _ => None,
        },
        _ => None,
    }
}

fn hash_data(recv: &Value) -> Vec<u8> {
    if let Value::Instance(inst) = recv {
        if let Some(Value::Bytes(b)) = inst.borrow().attrs.borrow().get_str("_data") {
            return b.as_ref().clone();
        }
    }
    Vec::new()
}

/// `digest` and `hexdigest` on SHAKE require an explicit output length, and
/// BLAKE2 honours the `digest_size` the object was built with.
fn hash_output(recv: &Value, algo: &str, arg: Option<&Value>) -> Result<Vec<u8>, NyxError> {
    let data = hash_data(recv);
    if algo.starts_with("shake_") {
        let n = match arg {
            Some(Value::Int(n)) if *n > 0 => *n as usize,
            _ => {
                return Err(NyxError::type_error(
                    "digest() missing required argument: 'length'",
                ))
            }
        };
        return digest_with_len(algo, &data, n);
    }
    // Only BLAKE2 accepts a shorter digest, and it does so through its
    // parameter block.
    let size = match arg {
        Some(Value::Int(n)) if algo.starts_with("blake2") => Some(*n as usize),
        _ => match recv {
            Value::Instance(inst) => match inst.borrow().attrs.borrow().get_str("_digest_size") {
                Some(Value::Int(n)) => Some(n as usize),
                _ => None,
            },
            _ => None,
        },
    };
    digest_sized(algo, &data, size)
}

fn hash_method(recv: &Value, name: &str, args: &[Value]) -> Result<Value, NyxError> {
    let algo = hash_attr(recv, "_algorithm").unwrap_or_else(|| "sha256".to_string());
    match name {
        "update" => {
            let extra = want_bytes(args.first().unwrap_or(&Value::None), "update")?;
            if let Value::Instance(inst) = recv {
                let mut inst = inst.borrow_mut();
                let mut data = match inst.attrs.borrow().get_str("_data") {
                    Some(Value::Bytes(b)) => b.as_ref().clone(),
                    _ => Vec::new(),
                };
                data.extend_from_slice(extra);
                inst.attrs
                    .borrow_mut()
                    .insert_str("_data", Value::bytes(data));
            }
            Ok(Value::None)
        }
        "digest" => {
            let raw = hash_output(recv, &algo, args.first())?;
            Ok(Value::bytes(raw))
        }
        "hexdigest" => {
            let raw = hash_output(recv, &algo, args.first())?;
            let mut hex = String::with_capacity(raw.len() * 2);
            for b in raw {
                hex.push_str(&format!("{:02x}", b));
            }
            Ok(Value::str(&hex))
        }
        "copy" => Ok(hash_instance("hash", &algo, hash_data(recv))),
        "digest_size" | "__len__" => crate::crypto::attr(recv, "digest_size")
            .or_else(|| Some(Value::Int(digest_size(&algo).unwrap_or(32) as i64)))
            .ok_or_else(|| NyxError::attribute_error("digest_size")),
        "block_size" => Ok(Value::Int(block_size(&algo) as i64)),
        "name" => Ok(Value::str(&algo)),
        _ => Err(NyxError::attribute_error(format!(
            "'{}' object has no attribute '{}'",
            algo, name
        ))),
    }
}

// ---------------------------------------------------------------------------
// HMAC
// ---------------------------------------------------------------------------

fn hmac_bytes(key: &[u8], msg: &[u8], algo: &str) -> Result<Vec<u8>, NyxError> {
    let bs = block_size(algo);
    // A key longer than the block is hashed first; a shorter one is padded with
    // zeros to the block size. RFC 2104.
    let mut k = if key.len() > bs {
        digest(algo, key)?
    } else {
        key.to_vec()
    };
    k.resize(bs, 0);
    let mut ipad = Vec::with_capacity(bs + msg.len());
    let mut opad = Vec::with_capacity(bs);
    for b in k.iter() {
        ipad.push(b ^ 0x36);
        opad.push(b ^ 0x5c);
    }
    ipad.extend_from_slice(msg);
    let inner = digest(algo, &ipad)?;
    opad.extend_from_slice(&inner);
    digest(algo, &opad)
}

fn new_hmac(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let key = want_bytes(args.first().unwrap_or(&Value::None), "new")?.to_vec();
    let msg = match args.get(1) {
        Some(v) => want_bytes(v, "new")?.to_vec(),
        None => Vec::new(),
    };
    let algo = match kwarg(kwargs, "digestmod").or_else(|| args.get(2).cloned()) {
        Some(Value::Str(s)) => s.to_string(),
        None => {
            return Err(NyxError::type_error(
                "Missing required argument 'digestmod'.",
            ))
        }
        Some(_) => {
            return Err(NyxError::type_error(
                "digestmod must be a hash name in this runtime",
            ))
        }
    };
    let class = crate::interp::builtin_exception_class("hmac.HMAC");
    let mut inst = Instance::new(class);
    inst.attrs
        .borrow_mut()
        .insert_str("_algorithm", Value::str(&algo));
    inst.attrs
        .borrow_mut()
        .insert_str("_key", Value::bytes(key));
    inst.attrs
        .borrow_mut()
        .insert_str("_data", Value::bytes(msg));
    Ok(Value::Instance(Rc::new(RefCell::new(inst))))
}

fn hmac_method(recv: &Value, name: &str, args: &[Value]) -> Result<Value, NyxError> {
    let (algo, key) = match recv {
        Value::Instance(inst) => {
            let inst = inst.borrow();
            let algo = match inst.attrs.borrow().get_str("_algorithm") {
                Some(Value::Str(s)) => s.to_string(),
                _ => "sha256".to_string(),
            };
            let key = match inst.attrs.borrow().get_str("_key") {
                Some(Value::Bytes(b)) => b.as_ref().clone(),
                _ => Vec::new(),
            };
            (algo, key)
        }
        _ => ("sha256".to_string(), Vec::new()),
    };
    match name {
        "update" => {
            let extra = want_bytes(args.first().unwrap_or(&Value::None), "update")?;
            if let Value::Instance(inst) = recv {
                let mut inst = inst.borrow_mut();
                let mut data = match inst.attrs.borrow().get_str("_data") {
                    Some(Value::Bytes(b)) => b.as_ref().clone(),
                    _ => Vec::new(),
                };
                data.extend_from_slice(extra);
                inst.attrs
                    .borrow_mut()
                    .insert_str("_data", Value::bytes(data));
            }
            Ok(Value::None)
        }
        "digest" => Ok(Value::bytes(hmac_bytes(&key, &hash_data(recv), &algo)?)),
        "hexdigest" => {
            let raw = hmac_bytes(&key, &hash_data(recv), &algo)?;
            let mut hex = String::with_capacity(raw.len() * 2);
            for b in raw {
                hex.push_str(&format!("{:02x}", b));
            }
            Ok(Value::str(&hex))
        }
        "copy" => {
            let built = new_hmac(&[Value::bytes(key)], &[])?;
            if let (Value::Instance(src), Value::Instance(dst)) = (recv, &built) {
                let data = hash_data(recv);
                let _ = src;
                dst.borrow_mut()
                    .attrs
                    .borrow_mut()
                    .insert_str("_data", Value::bytes(data));
            }
            Ok(built)
        }
        _ => Err(NyxError::attribute_error(format!(
            "'hmac.HMAC' object has no attribute '{}'",
            name
        ))),
    }
}

pub fn is_hash_receiver(recv: &Value) -> Option<&'static str> {
    match recv {
        Value::Instance(inst) => match inst.borrow().class.name.as_str() {
            "hash" => Some("hash"),
            "hmac.HMAC" => Some("hmac"),
            "uuid.UUID" => Some("uuid"),
            _ => None,
        },
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// uuid.UUID objects
// ---------------------------------------------------------------------------

/// A UUID is stored as its 16 bytes; the text form is derived on demand so
/// `hex`, `int` and `version` all read from the same bits.
fn uuid_instance(bytes: [u8; 16]) -> Value {
    let class = crate::interp::builtin_exception_class("uuid.UUID");
    // `int(u)` goes through `__int__`, which reads the same bits the `int`
    // property does; without it, `int()` has no route to a UUID.
    if !class.attrs.borrow().contains_key("__int__") {
        let interned: &'static str = "__crypto_int";
        let f = Value::Builtin(Rc::new(Builtin { name: interned }));
        class
            .attrs
            .borrow_mut()
            .insert("__int__".to_string(), f.clone());
        class.attr_order.borrow_mut().push("__int__".to_string());
        class.attrs.borrow_mut().insert("__index__".to_string(), f);
        class.attr_order.borrow_mut().push("__index__".to_string());
    }
    let mut inst = Instance::new(class);
    inst.attrs
        .borrow_mut()
        .insert_str("_bytes", Value::bytes(bytes.to_vec()));
    Value::Instance(Rc::new(RefCell::new(inst)))
}

fn uuid_bytes(recv: &Value) -> Option<[u8; 16]> {
    match recv {
        Value::Instance(inst) => match inst.borrow().attrs.borrow().get_str("_bytes") {
            Some(Value::Bytes(b)) => b.as_ref().clone().try_into().ok(),
            _ => None,
        },
        Value::Str(s) => parse_uuid(s).ok(),
        _ => None,
    }
}

/// `uuid.UUID(...)` accepts the text form or the `int`/`bytes`/`hex`
/// keyword, matching CPython's constructor.
fn new_uuid(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    if let Some(Value::Str(s)) = args.first() {
        return Ok(uuid_instance(parse_uuid(s)?));
    }
    if let Some(Value::Int(n)) = kwarg(kwargs, "int") {
        let raw = (n as u128).to_be_bytes();
        return Ok(uuid_instance(raw));
    }
    if let Some(Value::Bytes(b)) = kwarg(kwargs, "bytes") {
        if let Ok(b) = <Vec<u8> as TryInto<[u8; 16]>>::try_into(b.as_ref().clone()) {
            return Ok(uuid_instance(b));
        }
        return Err(NyxError::value_error("bytes is not a 16-char string"));
    }
    if let Some(Value::Str(s)) = kwarg(kwargs, "hex") {
        return Ok(uuid_instance(parse_uuid(&s)?));
    }
    Err(NyxError::type_error(
        "one of the hex, bytes, bytes_le, fields, or int arguments must be given",
    ))
}

fn uuid_method(recv: &Value, name: &str, args: &[Value]) -> Result<Value, NyxError> {
    let bytes = uuid_bytes(recv).ok_or_else(|| NyxError::type_error("uuid.UUID has no bits"))?;
    match name {
        "hex" => {
            let mut s = String::with_capacity(32);
            for b in bytes.iter() {
                s.push_str(&format!("{:02x}", b));
            }
            Ok(Value::str(&s))
        }
        // `__int__`/`__index__` are the same bits the `int` property reports.
        "int" | "__int__" | "__index__" => {
            let mut n: u128 = 0;
            for b in bytes.iter() {
                n = (n << 8) | *b as u128;
            }
            // The value may exceed `i64`, and this runtime has no bignum yet, so
            // a value that does not fit is reported instead of truncated.
            match i64::try_from(n) {
                Ok(v) => Ok(Value::Int(v)),
                Err(_) => Err(NyxError::new(
                    "OverflowError",
                    "UUID.int exceeds the 64-bit integer range",
                )),
            }
        }
        // Only an RFC 4122 variant carries a version; any other reports `None`,
        // which is what CPython does rather than reading meaningless bits.
        "version" => {
            if (4..=5).contains(&(bytes[8] >> 5)) {
                Ok(Value::Int((bytes[6] >> 4) as i64))
            } else {
                Ok(Value::None)
            }
        }
        "variant" => Ok(Value::str(match bytes[8] >> 5 {
            0..=3 => "reserved for NCS compatibility",
            4 | 5 => "specified in RFC 4122",
            6 => "reserved for Microsoft compatibility",
            _ => "reserved for future definition",
        })),
        "urn" => Ok(Value::str(&format!("urn:uuid:{}", format_uuid(&bytes)))),
        "bytes" => Ok(Value::bytes(bytes.to_vec())),
        // The last six bytes are the node and the two before them the clock
        // sequence, which only a version 1 UUID fills in.
        "node" => Ok(Value::Int({
            let mut n: i64 = 0;
            for b in bytes[10..16].iter() {
                n = (n << 8) | *b as i64;
            }
            n
        })),
        "clock_seq" => Ok(Value::Int({
            (((bytes[8] as i64) & 0x3f) << 8) | bytes[9] as i64
        })),
        "time" => {
            // Only a version 1 UUID carries a timestamp.
            if (bytes[6] >> 4) != 1 {
                return Err(NyxError::new("AttributeError", "not a version 1 UUID"));
            }
            Ok(Value::Int(0))
        }
        "__str__" | "__repr__" => {
            let text = format_uuid(&bytes);
            if name == "__repr__" {
                Ok(Value::str(&format!("UUID('{}')", text)))
            } else {
                Ok(Value::str(&text))
            }
        }
        "__eq__" => match args.first().and_then(uuid_bytes) {
            Some(other) => Ok(Value::Bool(other == bytes)),
            None => Ok(Value::Bool(false)),
        },
        "__hash__" => {
            let mut n: i64 = 0;
            for b in bytes.iter().take(8) {
                n = (n << 8) | *b as i64;
            }
            Ok(Value::Int(n))
        }
        "__lt__" | "__le__" | "__gt__" | "__ge__" => {
            let other = args
                .first()
                .and_then(uuid_bytes)
                .ok_or_else(|| NyxError::type_error("cannot compare UUID with non-UUID"))?;
            Ok(Value::Bool(match name {
                "__lt__" => bytes < other,
                "__le__" => bytes <= other,
                "__gt__" => bytes > other,
                _ => bytes >= other,
            }))
        }
        _ => Err(NyxError::attribute_error(format!(
            "'uuid.UUID' object has no attribute '{}'",
            name
        ))),
    }
}

// ---------------------------------------------------------------------------
// random source for `secrets` and `uuid4`
// ---------------------------------------------------------------------------

/// A counter-based generator seeded from the clock and the process id.
///
/// This is **not** a cryptographic random source. `secrets` and `uuid4` are
/// documented as unguessable in CPython, and this build cannot promise that; the
/// limitations section records it. The bits come from a splitmix64 state so the
/// output is at least well distributed and never repeats within a process.
fn random_bytes(n: usize) -> Vec<u8> {
    thread_local! {
        static STATE: RefCell<u64> = RefCell::new(0);
    }
    STATE.with(|cell| {
        let mut state = *cell.borrow();
        if state == 0 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            state = nanos ^ ((std::process::id() as u64) << 32) | 1;
        }
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            // splitmix64: increment the state by the golden-ratio constant and
            // mix it, which avoids the short cycles a bare LCG shows.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            out.extend_from_slice(&z.to_le_bytes());
        }
        *cell.borrow_mut() = state;
        out.truncate(n);
        out
    })
}

// ---------------------------------------------------------------------------
// uuid
// ---------------------------------------------------------------------------

fn format_uuid(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(36);
    for (i, b) in bytes.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            s.push('-');
        }
        s.push_str(&format!("{:02x}", b));
    }
    s
}

/// `uuid3` is an MD5 of the namespace bytes and the name; `uuid5` is SHA-1.
fn uuid_name(algo: &str, namespace: &str, name: &str) -> Result<String, NyxError> {
    let ns = parse_uuid(namespace)?;
    let mut data = ns.to_vec();
    data.extend_from_slice(name.as_bytes());
    let d = digest(algo, &data)?;
    let mut b: [u8; 16] = d[..16].try_into().unwrap_or([0; 16]);
    b[6] = (b[6] & 0x0f)
        | match algo {
            "md5" => 0x30,
            _ => 0x50,
        };
    b[8] = (b[8] & 0x3f) | 0x80;
    Ok(format_uuid(&b))
}

fn parse_uuid(text: &str) -> Result<[u8; 16], NyxError> {
    let hex: String = text.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 {
        return Err(NyxError::new(
            "ValueError",
            "badly formed hexadecimal UUID string",
        ));
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        let hi = u8::from_str_radix(&hex[i * 2..i * 2 + 1], 16)
            .map_err(|_| NyxError::new("ValueError", "badly formed hexadecimal UUID string"))?;
        let lo = u8::from_str_radix(&hex[i * 2 + 1..i * 2 + 2], 16)
            .map_err(|_| NyxError::new("ValueError", "badly formed hexadecimal UUID string"))?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn kwarg<'a>(kwargs: &'a [(String, Value)], name: &str) -> Option<Value> {
    kwargs
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
}

// ---------------------------------------------------------------------------
// module surface
// ---------------------------------------------------------------------------

pub fn import(name: &str) -> Option<Value> {
    let members: Vec<(&str, Value)> = match name {
        "hashlib" => {
            let mut v: Vec<(&str, Value)> = ALGORITHMS
                .iter()
                .map(|a| (*a, qualified("hashlib", a)))
                .collect();
            v.push(("new", qualified("hashlib", "new")));
            // Both are sets in CPython, not functions, so they are built here
            // rather than dispatched by name.
            let names: Vec<Value> = ALGORITHMS.iter().map(|a| Value::str(a)).collect();
            v.push((
                "algorithms_available",
                Value::Set(Rc::new(RefCell::new(NxSet::from_vec(names.clone())))),
            ));
            v.push((
                "algorithms_guaranteed",
                Value::Set(Rc::new(RefCell::new(NxSet::from_vec(names)))),
            ));
            v.push(("pbkdf2_hmac", qualified("hashlib", "pbkdf2_hmac")));
            v.push(("file_digest", qualified("hashlib", "file_digest")));
            v
        }
        "hmac" => vec![
            ("new", qualified("hmac", "new")),
            ("compare_digest", qualified("hmac", "compare_digest")),
            ("digest", qualified("hmac", "digest")),
            // CPython keeps the name but no longer fills it in: the value is
            // `None`, and `block_size` is gone. Both facts are copied rather
            // than inventing a size the reference does not report.
            ("digest_size", Value::None),
        ],
        "secrets" => vec![
            ("token_bytes", qualified("secrets", "token_bytes")),
            ("token_hex", qualified("secrets", "token_hex")),
            ("token_urlsafe", qualified("secrets", "token_urlsafe")),
            ("randbits", qualified("secrets", "randbits")),
            ("choice", qualified("secrets", "choice")),
            ("randbelow", qualified("secrets", "randbelow")),
            ("compare_digest", qualified("secrets", "compare_digest")),
        ],
        "uuid" => vec![
            ("UUID", qualified("uuid", "UUID")),
            ("uuid1", qualified("uuid", "uuid1")),
            ("uuid3", qualified("uuid", "uuid3")),
            ("uuid4", qualified("uuid", "uuid4")),
            ("uuid5", qualified("uuid", "uuid5")),
            (
                "NAMESPACE_DNS",
                uuid_instance(parse_uuid("6ba7b810-9dad-11d1-80b4-00c04fd430c8").expect("literal")),
            ),
            (
                "NAMESPACE_URL",
                uuid_instance(parse_uuid("6ba7b811-9dad-11d1-80b4-00c04fd430c8").expect("literal")),
            ),
            (
                "NAMESPACE_OID",
                uuid_instance(parse_uuid("6ba7b812-9dad-11d1-80b4-00c04fd430c8").expect("literal")),
            ),
            (
                "NAMESPACE_X500",
                uuid_instance(parse_uuid("6ba7b814-9dad-11d1-80b4-00c04fd430c8").expect("literal")),
            ),
        ],
        _ => return None,
    };
    let mut d = Dict::new();
    for (k, v) in members {
        d.insert(Value::str(k), v);
    }
    d.insert(Value::str("__name__"), Value::str(name));
    d.insert(Value::str("__nyx_module__"), Value::str(name));
    Some(Value::Dict(Rc::new(RefCell::new(d))))
}

pub fn is_module_call(name: &str) -> bool {
    ["hashlib.", "hmac.", "secrets.", "uuid."]
        .iter()
        .any(|p| name.starts_with(p))
}

pub fn call(
    name: &str,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    if let Some(f) = name.strip_prefix("hashlib.") {
        return Some(hashlib_call(f, &args, &kwargs));
    }
    if let Some(f) = name.strip_prefix("hmac.") {
        return Some(hmac_call(f, &args, &kwargs));
    }
    if let Some(f) = name.strip_prefix("secrets.") {
        return Some(secrets_call(f, &args));
    }
    if let Some(f) = name.strip_prefix("uuid.") {
        return Some(uuid_call(f, &args, &kwargs));
    }
    None
}

fn hashlib_call(name: &str, args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    // Any algorithm name is also a constructor: `hashlib.sha256(data)`.
    if ALGORITHMS.contains(&name) {
        let seed = match args.first() {
            Some(v) => want_bytes(v, name)?.to_vec(),
            None => Vec::new(),
        };
        let inst = hash_instance("hash", name, seed);
        // BLAKE2 is the only family here that allows a shorter digest, and
        // CPython exposes it as a constructor keyword.
        if let (Some(Value::Int(n)), Value::Instance(i)) = (kwarg(kwargs, "digest_size"), &inst) {
            i.borrow_mut()
                .attrs
                .borrow_mut()
                .insert_str("_digest_size", Value::Int(n));
        }
        return Ok(inst);
    }
    match name {
        "new" => {
            let algo = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(NyxError::type_error("hashlib.new() argument 1 must be str")),
            };
            if !ALGORITHMS.contains(&algo.as_str()) {
                return Err(NyxError::new(
                    "ValueError",
                    format!("unsupported hash type {}", algo),
                ));
            }
            let seed = match args.get(1) {
                Some(v) => want_bytes(v, "new")?.to_vec(),
                None => Vec::new(),
            };
            Ok(hash_instance("hash", &algo, seed))
        }
        "algorithms_available" | "algorithms_guaranteed" => Ok(Value::Set(Rc::new(RefCell::new(
            NxSet::from_vec(ALGORITHMS.iter().map(|a| Value::str(a)).collect()),
        )))),
        "pbkdf2_hmac" => {
            let algo = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(NyxError::type_error("pbkdf2_hmac() needs a hash name")),
            };
            let password = want_bytes(args.get(1).unwrap_or(&Value::None), "pbkdf2_hmac")?;
            let salt = want_bytes(args.get(2).unwrap_or(&Value::None), "pbkdf2_hmac")?;
            let iterations = match args.get(3) {
                Some(Value::Int(n)) => *n,
                _ => 1,
            };
            let dklen = match args.get(4) {
                Some(Value::Int(n)) => *n as usize,
                _ => digest_size(&algo).unwrap_or(32),
            };
            // PBKDF2: hash the salt with a counter for each output block, then
            // iterate the PRF and XOR the results together. One block is enough
            // for every digest this module has, but the loop is general.
            let mut out = Vec::with_capacity(dklen);
            let mut block_index: u32 = 1;
            while out.len() < dklen {
                let mut salt_block = salt.to_vec();
                salt_block.extend_from_slice(&block_index.to_be_bytes());
                let mut u = hmac_bytes(password, &salt_block, &algo)?;
                let mut acc = u.clone();
                for _ in 1..iterations {
                    u = hmac_bytes(password, &u, &algo)?;
                    for (a, b) in acc.iter_mut().zip(u.iter()) {
                        *a ^= b;
                    }
                }
                out.extend_from_slice(&acc);
                block_index += 1;
            }
            out.truncate(dklen);
            Ok(Value::bytes(out))
        }
        "file_digest" => Err(NyxError::new(
            "NotImplementedError",
            "hashlib.file_digest needs a file object; pass its bytes to the constructor",
        )),
        _ => Err(NyxError::attribute_error(format!(
            "module 'hashlib' has no attribute '{}'",
            name
        ))),
    }
}

fn hmac_call(name: &str, args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    match name {
        "new" => new_hmac(args, kwargs),
        // `hmac.digest` is the one-shot form: it builds the MAC and returns its
        // raw bytes, which is what `new(...).digest()` gives.
        "digest" => {
            let mac = new_hmac(args, kwargs)?;
            hmac_method(&mac, "digest", &[])
        }
        // `compare_digest` must not leak where the mismatch is, so it walks the
        // whole length regardless.
        "compare_digest" => {
            let first = args.first().unwrap_or(&Value::None);
            let second = args.get(1).unwrap_or(&Value::None);
            // Both arguments must be the same kind: comparing text with bytes is
            // a type error in the C implementation, not a false result.
            if matches!(first, Value::Str(_)) != matches!(second, Value::Str(_)) {
                // CPython blames whichever argument is the text one.
                let bad = if matches!(first, Value::Str(_)) {
                    first
                } else {
                    second
                };
                return Err(NyxError::type_error(format!(
                    "a bytes-like object is required, not '{}'",
                    bad.type_name()
                )));
            }
            let a = want_digest_input(first)?;
            let b = want_digest_input(second)?;
            if a.len() != b.len() {
                return Ok(Value::Bool(false));
            }
            let mut diff = 0u8;
            for (x, y) in a.iter().zip(b.iter()) {
                diff |= x ^ y;
            }
            Ok(Value::Bool(diff == 0))
        }
        _ => Err(NyxError::attribute_error(format!(
            "module 'hmac' has no attribute '{}'",
            name
        ))),
    }
}

fn secrets_call(name: &str, args: &[Value]) -> Result<Value, NyxError> {
    match name {
        "token_bytes" => {
            let n = match args.first() {
                Some(Value::Int(n)) => *n as usize,
                _ => 32,
            };
            Ok(Value::bytes(random_bytes(n)))
        }
        "token_hex" => {
            let n = match args.first() {
                Some(Value::Int(n)) => *n as usize,
                _ => 32,
            };
            let raw = random_bytes(n);
            let text = raw.iter().map(|b| format!("{:02x}", b)).collect::<String>();
            Ok(Value::str(&text))
        }
        "token_urlsafe" => {
            let n = match args.first() {
                Some(Value::Int(n)) => *n as usize,
                _ => 32,
            };
            let raw = random_bytes((n * 3).div_ceil(4) + 1);
            let mut out = String::new();
            for b in raw {
                out.push_str(&format!("{:02x}", b));
            }
            out.truncate(n);
            Ok(Value::str(&out))
        }
        "randbits" => {
            let k = match args.first() {
                Some(Value::Int(n)) => *n as usize,
                _ => 0,
            };
            let bytes = random_bytes(k.div_ceil(8).max(1));
            let mut n: i64 = 0;
            for b in bytes.iter().take(8) {
                n = (n << 8) | *b as i64;
            }
            if k < 63 {
                n &= (1i64 << k) - 1;
            }
            Ok(Value::Int(n))
        }
        "randbelow" => {
            let n = match args.first() {
                Some(Value::Int(n)) if *n > 0 => *n,
                _ => {
                    return Err(NyxError::value_error(
                        "randbelow() argument must be a positive integer",
                    ))
                }
            };
            let raw = random_bytes(8);
            let mut v: i64 = 0;
            for b in raw.iter() {
                v = (v << 8) | *b as i64;
            }
            Ok(Value::Int(v.abs() % n))
        }
        "choice" => {
            let items = match args.first() {
                Some(v) => match v {
                    Value::Str(s) => s
                        .chars()
                        .map(|c| Value::str(&c.to_string()))
                        .collect::<Vec<_>>(),
                    other => match other {
                        Value::List(l) => l.borrow().clone(),
                        Value::Tuple(t) => t.as_ref().clone(),
                        _ => return Err(NyxError::type_error("choice() needs a sequence")),
                    },
                },
                None => return Err(NyxError::type_error("choice() needs a sequence")),
            };
            if items.is_empty() {
                return Err(NyxError::new(
                    "IndexError",
                    "Cannot choose from an empty sequence",
                ));
            }
            let raw = random_bytes(8);
            let mut v: i64 = 0;
            for b in raw.iter() {
                v = (v << 8) | *b as i64;
            }
            Ok(items[(v.abs() as usize) % items.len()].clone())
        }
        "compare_digest" => hmac_call("compare_digest", args, &[]),
        _ => Err(NyxError::attribute_error(format!(
            "module 'secrets' has no attribute '{}'",
            name
        ))),
    }
}

fn uuid_call(name: &str, args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    match name {
        "UUID" => new_uuid(args, kwargs),
        "uuid4" => {
            let mut b: [u8; 16] = random_bytes(16).try_into().unwrap_or([0; 16]);
            b[6] = (b[6] & 0x0f) | 0x40;
            b[8] = (b[8] & 0x3f) | 0x80;
            Ok(uuid_instance(b))
        }
        "uuid1" => {
            // A real version 1 UUID encodes the node and a clock sequence; this
            // build has no MAC address, so the node field is random.
            let mut b: [u8; 16] = random_bytes(16).try_into().unwrap_or([0; 16]);
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            b[..8].copy_from_slice(&(ts as u64).to_be_bytes());
            b[6] = (b[6] & 0x0f) | 0x10;
            b[8] = (b[8] & 0x3f) | 0x80;
            Ok(uuid_instance(b))
        }
        "uuid3" => {
            let ns = match args.first() {
                Some(v) => match uuid_bytes(v) {
                    Some(b) => format_uuid(&b),
                    None => return Err(NyxError::type_error("uuid3() needs a namespace")),
                },
                None => return Err(NyxError::type_error("uuid3() needs a namespace")),
            };
            let nm = match args.get(1) {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(NyxError::type_error("uuid3() needs a name")),
            };
            Ok(uuid_instance(parse_uuid(&uuid_name("md5", &ns, &nm)?)?))
        }
        "uuid5" => {
            let ns = match args.first() {
                Some(v) => match uuid_bytes(v) {
                    Some(b) => format_uuid(&b),
                    None => return Err(NyxError::type_error("uuid5() needs a namespace")),
                },
                None => return Err(NyxError::type_error("uuid5() needs a namespace")),
            };
            let nm = match args.get(1) {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(NyxError::type_error("uuid5() needs a name")),
            };
            Ok(uuid_instance(parse_uuid(&uuid_name("sha1", &ns, &nm)?)?))
        }
        _ => Err(NyxError::attribute_error(format!(
            "module 'uuid' has no attribute '{}'",
            name
        ))),
    }
}

/// Methods on the hash and HMAC instances, dispatched from `call_method`.
pub fn method(recv: &Value, name: &str, args: &[Value]) -> Option<Result<Value, NyxError>> {
    match is_hash_receiver(recv) {
        Some("hash") => Some(hash_method(recv, name, args)),
        Some("hmac") => Some(hmac_method(recv, name, args)),
        Some("uuid") => Some(uuid_method(recv, name, args)),
        _ => None,
    }
}

/// Read-only attributes on a hash object, so `h.digest_size` works.
pub fn attr(recv: &Value, name: &str) -> Option<Value> {
    // A property that fails is still a property: the error has to reach the
    // caller instead of being mistaken for "no such attribute", which would bind
    // a method of the same name and read as a callable.
    attr_or_error(recv, name).and_then(|r| r.ok())
}

/// The same lookup, keeping the error so the caller can report it.
pub fn attr_or_error(recv: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    if is_hash_receiver(recv) == Some("uuid") {
        // These are properties in CPython, so reading them must not produce a
        // bound method.
        if matches!(
            name,
            "hex" | "int" | "version" | "variant" | "urn" | "bytes" | "node" | "clock_seq"
        ) {
            return Some(uuid_method(recv, name, &[]));
        }
        return None;
    }
    if is_hash_receiver(recv) == Some("hmac") && name == "digest_size" {
        let algo = hash_attr(recv, "_algorithm")?;
        return Some(Ok(Value::Int(digest_size(&algo)? as i64)));
    }
    if is_hash_receiver(recv) != Some("hash") {
        return None;
    }
    let algo = hash_attr(recv, "_algorithm")?;
    let value = match name {
        // A BLAKE2 object built with `digest_size=` reports the shorter length.
        "digest_size" => {
            if let Value::Instance(inst) = recv {
                if let Some(Value::Int(n)) = inst.borrow().attrs.borrow().get_str("_digest_size") {
                    return Some(Ok(Value::Int(n)));
                }
            }
            Value::Int(digest_size(&algo)? as i64)
        }
        "block_size" => Value::Int(block_size(&algo) as i64),
        "name" => Value::str(&algo),
        _ => return None,
    };
    Some(Ok(value))
}
