//! `base64`, `binascii` and `struct`.
//!
//! All three are byte encoders, so they live in Rust behind the `bytes` value
//! rather than in NYXO source: the work is bit shuffling, and expressing it in
//! the language would mean adding byte-level arithmetic that nothing else needs.
//!
//! `struct` is the one with real scope. `docs/spec/02-python-compatibility.md`
//! puts it in the Must-ship tier, and its format language is a small, complete
//! grammar: byte order, repeat counts, padding and alignment, and a fixed set of
//! scalar codes. The parser here handles all of that, and any code it does not
//! know is an error naming the character rather than a silent zero.

use std::cell::RefCell;
use std::rc::Rc;

use crate::interp::Interp;
use crate::value::{Builtin, Dict, NyxError, Value};

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive};

/// A builtin keyed by its qualified `module.member` name, which is how the
/// call table finds it. The name has to be static, so it is interned once.
fn qualified(module: &str, member: &str) -> Value {
    let full = format!("{}.{}", module, member);
    let interned: &'static str = Box::leak(full.into_boxed_str());
    Value::Builtin(Rc::new(Builtin { name: interned }))
}

fn want_bytes<'a>(v: &'a Value, who: &str) -> Result<&'a [u8], NyxError> {
    match v {
        Value::Bytes(b) => Ok(b),
        Value::Str(s) => Ok(s.as_bytes()),
        other => Err(NyxError::type_error(format!(
            "{}() argument must be bytes, not '{}'",
            who,
            other.type_name()
        ))),
    }
}

/// The bytes of an *encoding* argument, which CPython's `binascii` only takes
/// as a buffer: a `str` is refused the way `PyArg_ParseTuple(..., "y#")` does.
fn want_buffer<'a>(v: &'a Value, _who: &str) -> Result<&'a [u8], NyxError> {
    match v {
        Value::Bytes(b) => Ok(b),
        other => Err(NyxError::type_error(format!(
            "a bytes-like object is required, not '{}'",
            other.type_name()
        ))),
    }
}

fn as_int(v: &Value) -> Result<i64, NyxError> {
    match v {
        Value::Int(n) => Ok(*n),
        Value::Bool(b) => Ok(*b as i64),
        Value::Big(b) => i64::try_from(b).map_err(|_| {
            NyxError::new(
                "OverflowError",
                "Python int too large to convert to C ssize_t",
            )
        }),
        other => Err(NyxError::type_error(format!(
            "an integer is required, not '{}'",
            other.type_name()
        ))),
    }
}

// ---------------------------------------------------------------------------
// base64
// ---------------------------------------------------------------------------

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const B64URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn b64_encode(data: &[u8], alphabet: &[u8; 64], pad: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        // Each 3-byte group becomes one 24-bit number, emitted as four 6-bit
        // digits. A short final group is padded with zero bits and, unless
        // padding is off, with `=` to a multiple of four.
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(alphabet[(n >> 18) as usize & 63]);
        out.push(alphabet[(n >> 12) as usize & 63]);
        if chunk.len() > 1 {
            out.push(alphabet[(n >> 6) as usize & 63]);
        } else if pad {
            out.push(b'=');
        }
        if chunk.len() > 2 {
            out.push(alphabet[n as usize & 63]);
        } else if pad {
            out.push(b'=');
        }
    }
    out
}

fn b64_decode(data: &[u8], alphabet: &[u8; 64], validate: bool) -> Result<Vec<u8>, NyxError> {
    let mut bits: u32 = 0;
    let mut nbits = 0;
    let mut out = Vec::with_capacity(data.len() / 4 * 3);
    let mut seen_pad = false;
    for (i, &c) in data.iter().enumerate() {
        if c == b'=' {
            // Padding is only meaningful at the very end, and a decoder that
            // validates rejects anything after it.
            seen_pad = true;
            continue;
        }
        // Whitespace is skipped by `b64decode` unless validation is on.
        if !validate && (c == b'\n' || c == b'\r' || c == b' ' || c == b'\t') {
            continue;
        }
        if seen_pad && validate {
            return Err(binascii_error("Invalid base64-encoded string"));
        }
        let Some(idx) = alphabet.iter().position(|&a| a == c) else {
            if !validate && c == b'\n' {
                continue;
            }
            if !validate {
                // Without validation the decoder stops at the first character
                // it cannot read and re-encodes what it has, which is what
                // CPython does.
                break;
            }
            return Err(binascii_error("Invalid base64-encoded string"));
        };
        let _ = i;
        bits = (bits << 6) | idx as u32;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((bits >> nbits) as u8);
        }
    }
    Ok(out)
}

// Standard Base64 alphabet, as used by binascii.a2b_base64.
const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_index(c: u8) -> Option<u8> {
    B64_ALPHABET.iter().position(|&a| a == c).map(|i| i as u8)
}

// Faithful port of CPython's binascii_a2b_base64_impl: in non-strict mode
// characters outside the standard alphabet are ignored, while strict_mode
// rejects them and enforces padding placement.
fn a2b_base64_impl(data: &[u8], strict_mode: bool) -> Result<Vec<u8>, NyxError> {
    let mut out: Vec<u8> = Vec::new();
    let mut quad_pos: u8 = 0;
    let mut leftchar: u8 = 0;
    let mut pads: u8 = 0;
    for (i, &ch) in data.iter().enumerate() {
        if ch == b'=' {
            pads += 1;
            if quad_pos >= 2 && quad_pos + pads <= 4 {
                continue;
            }
            if !strict_mode {
                continue;
            }
            if quad_pos == 1 {
                // Deferred: the loop below reports the bad length.
                break;
            }
            return Err(binascii_error(if quad_pos == 0 && i == 0 {
                "Leading padding not allowed"
            } else {
                "Excess padding not allowed"
            }));
        }
        let Some(idx) = b64_index(ch) else {
            if strict_mode {
                return Err(binascii_error("Only base64 data is allowed"));
            }
            continue;
        };
        if pads > 0 && strict_mode {
            return Err(binascii_error(if quad_pos + pads == 4 {
                "Excess data after padding"
            } else {
                "Discontinuous padding not allowed"
            }));
        }
        pads = 0;
        match quad_pos {
            0 => {
                quad_pos = 1;
                leftchar = idx;
            }
            1 => {
                quad_pos = 2;
                out.push(((leftchar << 2) | (idx >> 4)) as u8);
                leftchar = idx & 0x0f;
            }
            2 => {
                quad_pos = 3;
                out.push(((leftchar << 4) | (idx >> 2)) as u8);
                leftchar = idx & 0x03;
            }
            _ => {
                quad_pos = 0;
                out.push(((leftchar << 6) | idx) as u8);
                leftchar = 0;
            }
        }
    }
    if quad_pos == 1 {
        let n = out.len() * 4 + 1;
        return Err(binascii_error(&format!(
            "Invalid base64-encoded string: number of data characters ({}) cannot be 1 more than a multiple of 4",
            n
        )));
    }
    if quad_pos != 0 && quad_pos + pads < 4 {
        return Err(binascii_error("Incorrect padding"));
    }
    Ok(out)
}

fn binascii_error(msg: &str) -> NyxError {
    NyxError::new("binascii.Error", msg.to_string())
}

/// The `altchars` translation `b64decode` accepts: two characters that stand in
/// for `+` and `/`.
fn alt_alphabet(alt: Option<&Value>) -> Result<Option<[u8; 64]>, NyxError> {
    let Some(alt) = alt else { return Ok(None) };
    let bytes = want_bytes(alt, "altchars")?;
    if bytes.len() != 2 {
        return Err(NyxError::value_error(
            "altchars must be a bytes-like object of length 2",
        ));
    }
    let mut table = *B64;
    // The alternate characters replace `+` and `/` in the standard alphabet, so
    // building a table and decoding with it is enough.
    table[62] = bytes[0];
    table[63] = bytes[1];
    Ok(Some(table))
}

fn strip_ws(data: &[u8]) -> Vec<u8> {
    data.iter()
        .copied()
        .filter(|c| !matches!(c, b'\n' | b'\r' | b' ' | b'\t'))
        .collect()
}

// ---------------------------------------------------------------------------
// struct format parsing
// ---------------------------------------------------------------------------

/// One element of a compiled format: how many times a code repeats and the code
/// itself. Repeats are kept separate so a count of zero still consumes nothing.
#[derive(Clone, Copy, PartialEq)]
enum ByteOrder {
    /// `@`, the default: native sizes and alignment, native byte order.
    Native,
    /// `=` or a byte-order prefix: standard sizes with no alignment. `=`
    /// itself is native byte order, the prefixes are explicit.
    Standard,
    Little,
    Big,
}

#[derive(Clone, Copy)]
struct Field {
    code: u8,
    count: usize,
}

fn parse_format(spec: &str) -> Result<(ByteOrder, Vec<Field>), NyxError> {
    // Native mode is CPython's `@` and is the default; `=` is the standard
    // size with no alignment, so the two are distinct modes, not one.
    let mut order = ByteOrder::Native;
    let mut fields: Vec<Field> = Vec::new();
    // A count only applies to the code that immediately follows it, so it is
    // parsed as its own token and carried forward.
    let mut pending: Option<usize> = None;
    let mut seen_order = false;
    let mut chars = spec.chars().peekable();
    // Whitespace is a separator only between tokens: it may not precede the
    // first token or split a count from the code it belongs to.
    let mut at_start = true;
    while let Some(c) = chars.next() {
        if c.is_ascii_whitespace() {
            if at_start || pending.is_some() {
                return Err(unknown_code(c as u8));
            }
            continue;
        }
        at_start = false;
        match c {
            // Exactly one order character may appear, and only as the first
            // token: a second one anywhere is a bad char, which is what
            // CPython reports for `'<@b'` and `'b='` alike.
            '@' | '=' | '<' | '>' | '!'
                if !seen_order && fields.is_empty() && pending.is_none() =>
            {
                seen_order = true;
                order = match c {
                    '@' => ByteOrder::Native,
                    '=' => ByteOrder::Standard,
                    '<' => ByteOrder::Little,
                    _ => ByteOrder::Big,
                }
            }
            '@' | '=' | '<' | '>' | '!' => return Err(unknown_code(c as u8)),
            d if d.is_ascii_digit() => {
                let mut count = String::from(d);
                while let Some(d2) = chars.peek() {
                    if d2.is_ascii_digit() {
                        count.push(*d2);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let n = count
                    .parse::<usize>()
                    .map_err(|_| struct_error("bad count in struct format"))?;
                // The count is held until the code behind it is known, so that
                // "2 b" can be rejected as a bad char.
                pending = Some(n);
                if chars.peek().is_none() {
                    return Err(struct_error("repeat count given without format specifier"));
                }
            }
            _ => {
                let count = pending.take().unwrap_or(1);
                fields.push(Field {
                    code: c as u8,
                    count,
                });
            }
        }
    }
    if let Some(_) = pending {
        return Err(struct_error("repeat count given without format specifier"));
    }
    // Reject unknown or wrong-mode codes now, so a bad format fails before any
    // argument is inspected.
    for f in fields.iter() {
        if !matches!(f.code, b's' | b'p') {
            code_size_for(f.code, order)?;
        }
    }
    Ok((order, fields))
}

/// Expand a parsed format into one field per argument. A repeat count means
/// "this many arguments" for every code except `s` and `p`, where it is the
/// width of a single bytes value; `x` is padding and takes none either way.
fn flatten(fields: &[Field]) -> Vec<Field> {
    let mut out = Vec::new();
    for f in fields.iter() {
        if f.code == b'x' {
            // Padding consumes no argument, but it still has to be emitted.
            out.push(*f);
            continue;
        }
        if matches!(f.code, b's' | b'p') {
            out.push(*f);
            continue;
        }
        for _ in 0..f.count {
            out.push(Field {
                code: f.code,
                count: 1,
            });
        }
    }
    out
}

/// The fixed size of a code, or `None` for the variable-length ones (`p`, `s`).
fn code_size(code: u8) -> Option<usize> {
    match code {
        b'x' | b'c' | b'b' | b'B' | b'?' => Some(1),
        b'h' | b'H' | b'e' => Some(2),
        b'i' | b'I' | b'l' | b'L' | b'f' => Some(4),
        b'q' | b'Q' | b'd' => Some(8),
        // `n`, `N` and `P` are the pointer-sized codes. They have no standard
        // size, so they exist only in native mode; `code_size_for` rejects
        // them in every other mode.
        b'n' | b'N' | b'P' => Some(std::mem::size_of::<usize>()),
        _ => None,
    }
}

/// `code_size`, but also rejects the native-only codes outside native mode.
fn code_size_for(code: u8, order: ByteOrder) -> Result<usize, NyxError> {
    if !matches!(order, ByteOrder::Native) && matches!(code, b'n' | b'N' | b'P') {
        return Err(unknown_code(code));
    }
    code_size(code).ok_or_else(|| unknown_code(code))
}

/// The alignment CPython gives a code in native mode: the smaller of its size
/// and the platform's `max_align_t`, except that byte-sized codes and the
/// `s`/`p` groups never introduce padding.
fn code_align(code: u8, order: ByteOrder) -> usize {
    if !matches!(order, ByteOrder::Native) {
        return 1;
    }
    match code {
        b's' | b'p' | b'x' => 1,
        _ => code_size(code).unwrap_or(1).min(8),
    }
}

fn struct_error(msg: &str) -> NyxError {
    NyxError::new("struct.error", msg.to_string())
}

fn unknown_code(_code: u8) -> NyxError {
    struct_error("bad char in struct format")
}

/// Convert an exact integer argument to the packed bit pattern of its field.
///
/// The range check stays: `struct.pack('B', -1)` is a `struct.error` and must
/// remain one however wide the runtime's integers are. The check is now made
/// against the arbitrary-precision value, so `struct.pack('>Q', 2**64)` is still
/// rejected while `2**63` packs and unpacks as the positive value it denotes.
fn check_int_range(code: u8, n: &BigInt) -> Result<u64, NyxError> {
    let out_of_range_signed = |lo: &BigInt, hi: &BigInt| -> NyxError {
        struct_error(&format!(
            "'{}' format requires {} <= number <= {}",
            code as char, lo, hi
        ))
    };
    let out_of_range_unsigned = |hi: &BigInt| -> NyxError {
        struct_error(&format!(
            "'{}' format requires 0 <= number <= {}",
            code as char, hi
        ))
    };
    let check = |lo: Option<i64>, hi: BigInt, signed: bool| -> Result<u64, NyxError> {
        if signed {
            let lo = BigInt::from(lo.unwrap_or(0));
            if n < &lo || n > &hi {
                return Err(out_of_range_signed(&lo, &hi));
            }
            // A negative value packs as its two's-complement bit pattern over
            // the field's own width, so widening it to u64 is what `put_int`
            // expects.
            n.to_i64()
                .map(|v| v as u64)
                .ok_or_else(|| struct_error("integer does not fit in the field"))
        } else {
            if n.is_negative() || n > &hi {
                return Err(out_of_range_unsigned(&hi));
            }
            n.to_u64()
                .ok_or_else(|| struct_error("integer does not fit in the field"))
        }
    };
    match code {
        b'b' => check(Some(i8::MIN as i64), BigInt::from(i8::MAX), true),
        b'B' => check(None, BigInt::from(u8::MAX), false),
        b'h' => check(Some(i16::MIN as i64), BigInt::from(i16::MAX), true),
        b'H' => check(None, BigInt::from(u16::MAX), false),
        b'i' | b'l' => check(Some(i32::MIN as i64), BigInt::from(i32::MAX), true),
        b'I' | b'L' => check(None, BigInt::from(u32::MAX), false),
        // `n` is a signed size_t and `q` a signed 64-bit integer, so both take
        // the whole i64 range and pack as two's complement.
        b'q' | b'n' => check(Some(i64::MIN), BigInt::from(i64::MAX), true),
        b'Q' | b'N' | b'P' => check(None, BigInt::from(u64::MAX), false),
        // A shorter code than any of these, used for an internal field.
        _ => n
            .to_u64()
            .ok_or_else(|| struct_error("integer does not fit in the field")),
    }
}
/// The byte offset of each field, plus the total size of the struct.
///
/// `x` fields occupy space but produce no argument, so the caller walks this
/// list alongside the format's fields. Offsets are computed from the *start* of
/// the struct, which is what makes `@bhd` 16 bytes rather than 11: `d` must
/// start at an 8-byte boundary.
fn layout(order: ByteOrder, fields: &[Field]) -> Result<(Vec<usize>, usize), NyxError> {
    let mut offsets = Vec::with_capacity(fields.len());
    let mut pos = 0usize;
    for f in fields {
        let (size, align) = match f.code {
            // `s` and `p` are byte groups: they never align their own start
            // beyond one byte.
            b'p' | b's' => (f.count, 1),
            _ => {
                let size = code_size_for(f.code, order)?;
                (size * f.count, code_align(f.code, order))
            }
        };
        // Native mode pads *before* a field to its alignment; the total is
        // never rounded up afterwards, so `@qqb` is 17 and not 24.
        let pad = (align - pos % align) % align;
        pos += pad;
        offsets.push(pos);
        pos += size;
    }
    Ok((offsets, pos))
}

fn calcsize(order: ByteOrder, fields: &[Field]) -> Result<usize, NyxError> {
    Ok(layout(order, fields)?.1)
}

fn put_int(out: &mut Vec<u8>, value: u64, size: usize, order: ByteOrder) {
    let bytes = value.to_le_bytes();
    match order {
        ByteOrder::Little | ByteOrder::Native | ByteOrder::Standard => {
            out.extend_from_slice(&bytes[..size])
        }
        ByteOrder::Big => out.extend(bytes[..size].iter().rev()),
    }
}

fn get_int(data: &[u8], size: usize, order: ByteOrder) -> u64 {
    let mut buf = [0u8; 8];
    match order {
        ByteOrder::Little | ByteOrder::Native | ByteOrder::Standard => {
            buf[..size].copy_from_slice(&data[..size])
        }
        ByteOrder::Big => {
            for (i, &b) in data[..size].iter().rev().enumerate() {
                buf[i] = b;
            }
        }
    }
    u64::from_le_bytes(buf)
}

fn pack(
    order: ByteOrder,
    fields: &[Field],
    args: &[Value],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    // A padding field takes no argument, so it is not part of the count.
    let expected = fields.iter().filter(|f| f.code != b'x').count();
    if expected != args.len() {
        return Err(struct_error(&format!(
            "pack expected {} items for packing (got {})",
            expected,
            args.len()
        )));
    }
    // Native mode pads between fields, so each field is written at the offset
    // the layout gives it rather than simply appended.
    let (offsets, total) = layout(order, fields)?;
    let mut out: Vec<u8> = Vec::with_capacity(total);
    let mut args = args.iter();
    for (index, f) in fields.iter().enumerate() {
        if f.code == b'x' {
            out.resize(offsets[index] + f.count, 0);
            continue;
        }
        out.resize(offsets[index], 0);
        let Some(arg) = args.next() else {
            return Err(struct_error("pack ran out of arguments"));
        };
        match f.code {
            b'x' => out.resize(out.len() + f.count, 0),
            b'c' => {
                let b = want_bytes(arg, "pack")?;
                if b.len() != 1 {
                    return Err(struct_error(
                        "char format requires a bytes object of length 1",
                    ));
                }
                out.push(b[0]);
            }
            b's' => {
                let b = want_bytes(arg, "pack")?;
                // A short value is zero-filled to the declared width and a long
                // one is truncated, matching CPython.
                let n = f.count;
                let take = b.len().min(n);
                out.extend_from_slice(&b[..take]);
                out.resize(out.len() + (n - take), 0);
            }
            b'p' => {
                let b = want_bytes(arg, "pack")?;
                let n = f.count;
                let take = b.len().min(n.saturating_sub(1));
                out.push(take as u8);
                out.extend_from_slice(&b[..take]);
                out.resize(out.len() + (n - take - 1), 0);
            }
            b'b' | b'h' | b'i' | b'l' | b'q' | b'n' | b'B' | b'H' | b'I' | b'L' | b'Q' | b'N'
            | b'P' | b'?' | b'e' | b'f' | b'd' => {
                let size = code_size(f.code).ok_or_else(|| unknown_code(f.code))?;
                for _ in 0..f.count {
                    match f.code {
                        b'?' => {
                            let v = if arg.is_truthy() { 1 } else { 0 };
                            out.push(v);
                        }
                        b'e' | b'f' | b'd' => {
                            let v = match arg {
                                Value::Float(x) => *x,
                                Value::Int(i) => *i as f64,
                                Value::Bool(b) => *b as i64 as f64,
                                other => {
                                    return Err(struct_error(&format!(
                                        "required argument is not a number: {}",
                                        other.repr()
                                    )))
                                }
                            };
                            match f.code {
                                b'e' => {
                                    let half = f64_to_f16_bits(v).ok_or_else(|| {
                                        struct_error(
                                            "float too large to pack with e format",
                                        )
                                    })?;
                                    put_int(&mut out, half as u64, 2, order);
                                }
                                // `f` and `d` round the same way CPython does and
                                // report overflow only for a value beyond the type.
                                b'f' => {
                                    let narrowed = v as f32;
                                    if narrowed.is_infinite() && v.is_finite() {
                                        return Err(struct_error(
                                            "float too large to pack with f format",
                                        ));
                                    }
                                    put_int(&mut out, narrowed.to_bits() as u64, 4, order)
                                }
                                _ => put_int(&mut out, v.to_bits(), 8, order),
                            }
                        }
                        _ => {
                            let n = match arg {
                                Value::Int(i) => BigInt::from(*i),
                                Value::Big(b) => b.clone(),
                                Value::Bool(b) => BigInt::from(*b as i64),
                                _ => {
                                    return Err(struct_error(
                                        "required argument is not an integer",
                                    ));
                                }
                            };
                            let n = check_int_range(f.code, &n)?;
                            put_int(&mut out, n, size, order);
                        }
                    }
                }
            }
            _ => return Err(unknown_code(f.code)),
        }
    }
    // Every field was written in place, so the buffer is the struct and the
    // padding between fields is already zeroed.
    out.resize(total, 0);
    let _ = interp;
    Ok(Value::bytes(out))
}

/// IEEE 754 binary16 bits for a `f64`, rounding to nearest even.
///
/// Returns `None` when the value rounds to infinity: CPython's
/// `_PyFloat_Pack2` raises `OverflowError` there rather than packing an
/// infinity, and the halfway point is 65520 (between the largest finite half,
/// 65504, and 65536).
fn f64_to_f16_bits(v: f64) -> Option<u16> {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    // All 52 mantissa bits: an earlier 20-bit mask truncated the significand.
    let mantissa = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0x7ff {
        if mantissa == 0 {
            // Infinity stays infinity.
            return Some(sign | 0x7c00);
        }
        // NaN: keep the leading payload bits and force the quiet bit.
        let payload = (mantissa >> 42) as u16;
        return Some(sign | 0x7c00 | payload | 0x0200);
    }
    let magnitude = f64::from_bits(bits & 0x7fff_ffff_ffff_ffff);
    if magnitude >= 65520.0 {
        return None;
    }
    let unbiased = exp - 1023;
    if unbiased >= -14 {
        // Normal: the half keeps ten significand bits, so everything below bit
        // 42 is the rounding remainder.
        let shift = 42;
        let mut m = mantissa >> shift;
        let rem = mantissa & ((1u64 << shift) - 1);
        let halfway = 1u64 << (shift - 1);
        if rem > halfway || (rem == halfway && m & 1 == 1) {
            m += 1;
        }
        let mut e = unbiased + 15;
        if m == 0x400 {
            // The rounding carried into the exponent field.
            m = 0;
            e += 1;
        }
        if e >= 0x1f {
            return None;
        }
        return Some(sign | ((e as u16) << 10) | (m as u16));
    }
    // Subnormal: the value is `m * 2^-24`, so `m` is the significand shifted
    // down to that scale, rounded to nearest even as well.
    let full = mantissa | (1u64 << 52);
    let shift = (28 - unbiased) as u32;
    if shift > 63 {
        return Some(sign);
    }
    let mut m = full >> shift;
    let rem = full & ((1u64 << shift) - 1);
    let halfway = 1u64 << (shift - 1);
    if rem > halfway || (rem == halfway && m & 1 == 1) {
        m += 1;
    }
    // Rounding a subnormal up to 1024 is the smallest normal, 2^-14.
    Some(sign | m as u16)
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = (bits >> 15) as u64;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mantissa = (bits & 0x3ff) as u64;
    let f = if exp == 0 {
        if mantissa == 0 {
            0.0
        } else {
            // Subnormal: 2^-14 * mantissa/1024.
            (mantissa as f64) * 2f64.powi(-24)
        }
    } else if exp == 0x1f {
        if mantissa == 0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        (1.0 + mantissa as f64 / 1024.0) * 2f64.powi(exp - 15)
    };
    if sign == 1 {
        -f
    } else {
        f
    }
}

fn unpack(
    order: ByteOrder,
    fields: &[Field],
    data: &[u8],
    offset: i64,
    from: bool,
) -> Result<Vec<Value>, NyxError> {
    let size = calcsize(order, fields)?;
    let start = if offset < 0 {
        (data.len() as i64 + offset).max(0) as usize
    } else {
        offset as usize
    };
    if start + size > data.len() {
        // `unpack` needs the whole buffer and says so; `unpack_from` reports
        // the offset and the actual size.
        if !from {
            return Err(struct_error(&format!(
                "unpack requires a buffer of {} bytes",
                size
            )));
        }
        // A negative offset is measured from the end, and CPython reports the
        // two failures differently: a far-out offset is out of range, a
        // near-out one simply lacks the data.
        let msg = if offset < 0 {
            if start == 0 && size > data.len() {
                format!(
                    "offset {} out of range for {}-byte buffer",
                    offset,
                    data.len()
                )
            } else {
                format!(
                    "not enough data to unpack {} bytes at offset {}",
                    size, offset
                )
            }
        } else {
            format!(
                "unpack_from requires a buffer of at least {} bytes for unpacking {} bytes \
                 at offset {} (actual buffer size is {})",
                start + size,
                size,
                start,
                data.len()
            )
        };
        return Err(struct_error(&msg));
    }
    let data = &data[start..start + size];
    // Fields sit at the offsets the layout assigns, so native padding is
    // skipped rather than read as data.
    let (offsets, _) = layout(order, fields)?;
    let mut out = Vec::new();
    for (index, f) in fields.iter().enumerate() {
        let pos = offsets[index];
        match f.code {
            b'x' => {}
            b'c' => {
                for i in 0..f.count {
                    out.push(Value::bytes(vec![data[pos + i]]));
                }
            }
            b's' => {
                out.push(Value::bytes(data[pos..pos + f.count].to_vec()));
            }
            b'p' => {
                // A Pascal string carries its own length in the first byte.
                let n = data[pos] as usize;
                let n = n.min(f.count.saturating_sub(1));
                out.push(Value::bytes(data[pos + 1..pos + 1 + n].to_vec()));
            }
            _ => {
                let sz = code_size_for(f.code, order)?;
                for i in 0..f.count {
                    let raw = get_int(&data[pos + i * sz..], sz, order);
                    out.push(match f.code {
                        b'?' => Value::Bool(raw != 0),
                        b'e' => Value::Float(f16_bits_to_f64(raw as u16)),
                        b'f' => Value::Float(f32::from_bits(raw as u32) as f64),
                        b'd' => Value::Float(f64::from_bits(raw)),
                        // Signed codes are sign-extended from their width.
                        b'b' => Value::Int((raw as u8 as i8) as i64),
                        b'h' => Value::Int((raw as u16 as i16) as i64),
                        b'i' | b'l' => Value::Int((raw as u32 as i32) as i64),
                        // `n` is a signed size_t, so its width is the pointer
                        // size: eight bytes here, sign-extended.
                        b'n' => Value::Int(raw as i64),
                        b'q' => Value::Int(raw as i64),
                        // `Q`, `N` and `P` are unsigned, so a value with the
                        // high bit set is the positive integer it denotes
                        // rather than a negative one or an overflow.
                        _ => crate::value::int_value(BigInt::from(raw)),
                    });
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// module surface
// ---------------------------------------------------------------------------

/// `base64.<name>(...)`.
fn base64_call(name: &str, args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let first = args.first().cloned().unwrap_or(Value::None);
    let alt = args.get(1).cloned();
    let kw = |k: &str| kwargs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    match name {
        "encodebytes" | "b64encode" => {
            let data = want_buffer(&first, name)?;
            let table = alt_alphabet(alt.as_ref())?.unwrap_or(*B64);
            let encoded = b64_encode(data, &table, true);
            if name == "encodebytes" {
                // `encodebytes` wraps at 76 columns and always ends with a
                // newline; `b64encode` does neither.
                let mut out = Vec::with_capacity(encoded.len() + 2);
                for chunk in encoded.chunks(76) {
                    out.extend_from_slice(chunk);
                    out.push(b'\n');
                }
                if encoded.is_empty() {
                    out.push(b'\n');
                }
                return Ok(Value::bytes(out));
            }
            return Ok(Value::bytes(encoded));
        }
        "decodebytes" | "b64decode" => {
            let raw = strip_ws(want_bytes(&first, name)?);
            let validate = kw("validate").map(|v| v.is_truthy()).unwrap_or(false);
            let table = alt_alphabet(alt.as_ref())?.unwrap_or(*B64);
            return Ok(Value::bytes(b64_decode(&raw, &table, validate)?));
        }
        "urlsafe_b64encode" => {
            let data = want_bytes(&first, "urlsafe_b64encode")?;
            return Ok(Value::bytes(b64_encode(data, B64URL, true)));
        }
        "urlsafe_b64decode" => {
            let raw = strip_ws(want_bytes(&first, "urlsafe_b64decode")?);
            return Ok(Value::bytes(b64_decode(&raw, B64URL, false)?));
        }
        "b32encode" => {
            let data = want_bytes(&first, "b32encode")?;
            return Ok(Value::bytes(b32_encode(data)));
        }
        "b32decode" => {
            let raw = strip_ws(want_bytes(&first, "b32decode")?);
            return Ok(Value::bytes(b32_decode(&raw)?));
        }
        "b16encode" => {
            let data = want_bytes(&first, "b16encode")?;
            return Ok(Value::bytes(
                data.iter()
                    .map(|b| format!("{:02X}", b).into_bytes())
                    .flatten()
                    .collect(),
            ));
        }
        "b16decode" => {
            let raw = want_bytes(&first, "b16decode")?;
            let mut out = Vec::with_capacity(raw.len() / 2);
            if raw.len() % 2 != 0 {
                return Err(binascii_error("Odd-length string"));
            }
            for pair in raw.chunks(2) {
                let hi = hex_digit(pair[0])?;
                let lo = hex_digit(pair[1])?;
                out.push((hi << 4) | lo);
            }
            return Ok(Value::bytes(out));
        }
        "a85encode" => {
            let data = want_bytes(&first, "a85encode")?;
            return Ok(Value::bytes(a85_encode(data)));
        }
        "a85decode" => {
            let raw = want_bytes(&first, "a85decode")?;
            return Ok(Value::bytes(a85_decode(raw)?));
        }
        _ => {}
    }
    Err(NyxError::attribute_error(format!(
        "module 'base64' has no attribute '{}'",
        name
    )))
}

fn hex_digit(c: u8) -> Result<u8, NyxError> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(binascii_error("Non-hexadecimal digit found")),
    }
}

const B32: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

fn b32_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(5) {
        let mut n: u64 = 0;
        for (i, &b) in chunk.iter().enumerate() {
            n |= (b as u64) << (32 - 8 * i);
        }
        // Five bytes become eight 5-bit digits; the unused trailing digits are
        // padding, which base32 spells with `=`.
        let digits = chunk.len() * 8 / 5 + 1;
        for i in 0..8 {
            if i < digits {
                out.push(B32[((n >> (35 - 5 * i)) & 31) as usize]);
            } else {
                out.push(b'=');
            }
        }
    }
    out
}

fn b32_decode(data: &[u8]) -> Result<Vec<u8>, NyxError> {
    let mut out = Vec::new();
    let mut bits: u64 = 0;
    let mut nbits = 0;
    for &c in data {
        if c == b'=' {
            continue;
        }
        let Some(idx) = B32.iter().position(|&a| a == c) else {
            return Err(binascii_error("Invalid base32-encoded string"));
        };
        bits = (bits << 5) | idx as u64;
        nbits += 5;
        if nbits >= 8 {
            nbits -= 8;
            out.push((bits >> nbits) as u8);
        }
    }
    Ok(out)
}

fn a85_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(4) {
        let mut n: u32 = 0;
        for (i, &b) in chunk.iter().enumerate() {
            n |= (b as u32) << (24 - 8 * i);
        }
        if chunk.len() == 4 && n == 0 {
            // Four zero bytes encode as `z`, the one shorthand in the format.
            out.push(b'z');
            continue;
        }
        let mut digits = [0u8; 5];
        for d in digits.iter_mut() {
            *d = (n % 85) as u8;
            n /= 85;
        }
        let take = chunk.len() + 1;
        for d in digits.iter().rev().take(take) {
            out.push(d + 33);
        }
    }
    out
}

fn a85_decode(data: &[u8]) -> Result<Vec<u8>, NyxError> {
    let mut out = Vec::new();
    let mut group: Vec<u8> = Vec::new();
    for &c in data {
        if c.is_ascii_whitespace() {
            continue;
        }
        if c == b'z' {
            if !group.is_empty() {
                return Err(binascii_error("Invalid 'z' in ascii85 data"));
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if !(33..=117).contains(&c) {
            return Err(binascii_error("Invalid ascii85 character"));
        }
        group.push(c - 33);
        if group.len() == 5 {
            let mut n: u32 = 0;
            for d in &group {
                n = n.wrapping_mul(85).wrapping_add(*d as u32);
            }
            out.extend_from_slice(&n.to_be_bytes());
            group.clear();
        }
    }
    if group.len() > 1 {
        // A short final group is left-padded with the maximum digit and the
        // result truncated, which is how the format encodes a partial block.
        let take = group.len() - 1;
        while group.len() < 5 {
            group.push(84);
        }
        let mut n: u32 = 0;
        for d in &group {
            n = n.wrapping_mul(85).wrapping_add(*d as u32);
        }
        out.extend_from_slice(&n.to_be_bytes()[..take]);
    }
    Ok(out)
}

/// `binascii.<name>(...)`.
// CRC-16/XMODEM (CCITT) table, as used by binascii.crc_hqx.
const CRC_HQX_TABLE: [u16; 256] = [
    0x0000, 0x1021, 0x2042, 0x3063, 0x4084, 0x50a5, 0x60c6, 0x70e7, 0x8108, 0x9129, 0xa14a, 0xb16b,
    0xc18c, 0xd1ad, 0xe1ce, 0xf1ef, 0x1231, 0x0210, 0x3273, 0x2252, 0x52b5, 0x4294, 0x72f7, 0x62d6,
    0x9339, 0x8318, 0xb37b, 0xa35a, 0xd3bd, 0xc39c, 0xf3ff, 0xe3de, 0x2462, 0x3443, 0x0420, 0x1401,
    0x64e6, 0x74c7, 0x44a4, 0x5485, 0xa56a, 0xb54b, 0x8528, 0x9509, 0xe5ee, 0xf5cf, 0xc5ac, 0xd58d,
    0x3653, 0x2672, 0x1611, 0x0630, 0x76d7, 0x66f6, 0x5695, 0x46b4, 0xb75b, 0xa77a, 0x9719, 0x8738,
    0xf7df, 0xe7fe, 0xd79d, 0xc7bc, 0x48c4, 0x58e5, 0x6886, 0x78a7, 0x0840, 0x1861, 0x2802, 0x3823,
    0xc9cc, 0xd9ed, 0xe98e, 0xf9af, 0x8948, 0x9969, 0xa90a, 0xb92b, 0x5af5, 0x4ad4, 0x7ab7, 0x6a96,
    0x1a71, 0x0a50, 0x3a33, 0x2a12, 0xdbfd, 0xcbdc, 0xfbbf, 0xeb9e, 0x9b79, 0x8b58, 0xbb3b, 0xab1a,
    0x6ca6, 0x7c87, 0x4ce4, 0x5cc5, 0x2c22, 0x3c03, 0x0c60, 0x1c41, 0xedae, 0xfd8f, 0xcdec, 0xddcd,
    0xad2a, 0xbd0b, 0x8d68, 0x9d49, 0x7e97, 0x6eb6, 0x5ed5, 0x4ef4, 0x3e13, 0x2e32, 0x1e51, 0x0e70,
    0xff9f, 0xefbe, 0xdfdd, 0xcffc, 0xbf1b, 0xaf3a, 0x9f59, 0x8f78, 0x9188, 0x81a9, 0xb1ca, 0xa1eb,
    0xd10c, 0xc12d, 0xf14e, 0xe16f, 0x1080, 0x00a1, 0x30c2, 0x20e3, 0x5004, 0x4025, 0x7046, 0x6067,
    0x83b9, 0x9398, 0xa3fb, 0xb3da, 0xc33d, 0xd31c, 0xe37f, 0xf35e, 0x02b1, 0x1290, 0x22f3, 0x32d2,
    0x4235, 0x5214, 0x6277, 0x7256, 0xb5ea, 0xa5cb, 0x95a8, 0x8589, 0xf56e, 0xe54f, 0xd52c, 0xc50d,
    0x34e2, 0x24c3, 0x14a0, 0x0481, 0x7466, 0x6447, 0x5424, 0x4405, 0xa7db, 0xb7fa, 0x8799, 0x97b8,
    0xe75f, 0xf77e, 0xc71d, 0xd73c, 0x26d3, 0x36f2, 0x0691, 0x16b0, 0x6657, 0x7676, 0x4615, 0x5634,
    0xd94c, 0xc96d, 0xf90e, 0xe92f, 0x99c8, 0x89e9, 0xb98a, 0xa9ab, 0x5844, 0x4865, 0x7806, 0x6827,
    0x18c0, 0x08e1, 0x3882, 0x28a3, 0xcb7d, 0xdb5c, 0xeb3f, 0xfb1e, 0x8bf9, 0x9bd8, 0xabbb, 0xbb9a,
    0x4a75, 0x5a54, 0x6a37, 0x7a16, 0x0af1, 0x1ad0, 0x2ab3, 0x3a92, 0xfd2e, 0xed0f, 0xdd6c, 0xcd4d,
    0xbdaa, 0xad8b, 0x9de8, 0x8dc9, 0x7c26, 0x6c07, 0x5c64, 0x4c45, 0x3ca2, 0x2c83, 0x1ce0, 0x0cc1,
    0xef1f, 0xff3e, 0xcf5d, 0xdf7c, 0xaf9b, 0xbfba, 0x8fd9, 0x9ff8, 0x6e17, 0x7e36, 0x4e55, 0x5e74,
    0x2e93, 0x3eb2, 0x0ed1, 0x1ef0,
];

fn crc_hqx_table() -> &'static [u16; 256] {
    &CRC_HQX_TABLE
}

// ---------------------------------------------------------------------------
// uuencode
// ---------------------------------------------------------------------------

/// `binascii.a2b_uu`: decode uuencoded bytes.
///
/// The first byte is the binary length mod 8; each following character
/// contributes six bits, and the decoded bytes come out in order.
fn binascii_a2b_uu(data: &[u8]) -> Result<Vec<u8>, NyxError> {
    if data.is_empty() {
        return Err(binascii_error("Missing length byte"));
    }
    let mut bin_len = ((data[0].wrapping_sub(b' ')) & 0o77) as usize;
    let mut out = vec![0u8; bin_len];
    let mut bin_pos = 0usize;
    let mut leftchar: u32 = 0;
    let mut leftbits: i32 = 0;
    let mut i = 1usize;
    let mut r = data.len() - 1;
    while bin_len > 0 {
        // A character past the end of input, or a newline, contributes no
        // bits; anything else must be a uu character or it is illegal.
        let this_ch: u8 = if r > 0 { data[i] } else { 0 };
        let mut ch = this_ch;
        if ch == b'\n' || ch == b'\r' || r <= 0 {
            ch = 0;
        } else {
            if ch < b' ' || ch > b' ' + 64 {
                return Err(binascii_error("Illegal char"));
            }
            ch = ch.wrapping_sub(b' ') & 0o77;
        }
        leftchar = (leftchar << 6) | ch as u32;
        leftbits += 6;
        if leftbits >= 8 {
            leftbits -= 8;
            out[bin_pos] = ((leftchar >> leftbits) & 0xff) as u8;
            leftchar &= (1 << leftbits) - 1;
            bin_pos += 1;
            bin_len -= 1;
        }
        if r > 0 {
            i += 1;
            r -= 1;
        }
    }
    // Whatever is left must be whitespace.
    while r > 0 {
        let ch = data[i];
        if ch != b' ' && ch != b'`' && ch != b'\n' && ch != b'\r' {
            return Err(binascii_error("Trailing garbage"));
        }
        i += 1;
        r -= 1;
    }
    Ok(out)
}

/// `binascii.b2a_uu`: uuencode bytes, at most 45 of them at once.
fn binascii_b2a_uu(data: &[u8], backtick: bool) -> Result<Vec<u8>, NyxError> {
    let bin_len = data.len();
    if bin_len > 45 {
        return Err(binascii_error("At most 45 bytes at once"));
    }
    let mut out = Vec::with_capacity(2 + (bin_len + 2) / 3 * 4);
    if backtick && bin_len == 0 {
        out.push(b'`');
    } else {
        out.push(b' ' + bin_len as u8);
    }
    let mut leftchar: u32 = 0;
    let mut leftbits: i32 = 0;
    let mut remaining = bin_len;
    let mut idx = 0usize;
    while remaining > 0 || leftbits != 0 {
        if remaining > 0 {
            leftchar = ((leftchar << 8) | data[idx] as u32) & 0xffff_ffff;
            idx += 1;
            remaining -= 1;
        } else {
            leftchar = (leftchar << 8) & 0xffff_ffff;
        }
        leftbits += 8;
        while leftbits >= 6 {
            let this_ch = ((leftchar >> (leftbits - 6)) & 0x3f) as u8;
            leftbits -= 6;
            if backtick && this_ch == 0 {
                out.push(b'`');
            } else {
                out.push(b' ' + this_ch);
            }
        }
    }
    out.push(b'\n');
    Ok(out)
}

fn binascii_call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let first = args.first().cloned().unwrap_or(Value::None);
    match name {
        "hexlify" | "b2a_hex" => {
            let data = want_buffer(&first, name)?;
            // `hexlify(data, sep, bytes_per_sep)`: `sep` is an optional
            // single-byte separator and `bytes_per_sep` says how many *input*
            // bytes go between separators. A negative count groups from the
            // right, a zero count disables grouping, and a count whose
            // magnitude reaches the data length inserts nothing.
            let sep: Option<Vec<u8>> = match args.get(1) {
                Some(v) if !matches!(v, Value::None) => Some(want_bytes(v, "sep")?.to_vec()),
                _ => kwarg_bytes(kwargs, "sep")?,
            };
            let mut per = match kwarg_int(kwargs, "bytes_per_sep") {
                Some(n) => n,
                None => match args.get(2) {
                    Some(v) => as_int(v)?,
                    None => 1,
                },
            };
            if sep.is_none() {
                per = 1;
            }
            let mut sep_at: Option<usize> = None;
            if let Some(sep) = &sep {
                if sep.len() != 1 {
                    return Err(NyxError::value_error("sep must be length 1."));
                }
                let step = per.unsigned_abs() as usize;
                if step != 0 && step < data.len() {
                    // A positive count measures the first group from the left,
                    // a negative one from the right.
                    let first = if per > 0 {
                        step
                    } else {
                        match data.len() % step {
                            0 => step,
                            r => r,
                        }
                    };
                    sep_at = Some(first);
                }
            }
            let mut out = Vec::with_capacity(data.len() * 2 + data.len() / 2);
            let step = per.unsigned_abs() as usize;
            for (i, b) in data.iter().enumerate() {
                if let (Some(first), Some(sep)) = (sep_at, &sep) {
                    if i > 0 && i % step == first % step {
                        out.push(sep[0]);
                    }
                }
                out.push(HEX_LOWER[(b >> 4) as usize]);
                out.push(HEX_LOWER[(b & 0xf) as usize]);
            }
            Ok(Value::bytes(out))
        }
        "unhexlify" | "a2b_hex" => {
            let raw = want_bytes(&first, name)?;
            if raw.len() % 2 != 0 {
                return Err(binascii_error("Odd-length string"));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for pair in raw.chunks(2) {
                out.push((hex_digit(pair[0])? << 4) | hex_digit(pair[1])?);
            }
            Ok(Value::bytes(out))
        }
        "b2a_base64" => {
            let data = want_buffer(&first, "b2a_base64")?;
            let newline = flag_of(args, kwargs, 1, "newline").unwrap_or(true);
            // `b2a_base64` returns a single line: the encoding plus, when
            // `newline` is true (the default), one trailing newline. It does
            // not wrap at 76 columns; `base64.encodebytes` wraps itself.
            let mut encoded = b64_encode(data, B64, true);
            if newline {
                encoded.push(b'\n');
            }
            Ok(Value::bytes(encoded))
        }
        "a2b_base64" => {
            let raw = want_bytes(&first, "a2b_base64")?;
            let strict_mode = flag_of(args, kwargs, 1, "strict_mode").unwrap_or(false);
            Ok(Value::bytes(a2b_base64_impl(raw, strict_mode)?))
        }
        "b2a_qp" => {
            let data = want_buffer(&first, "b2a_qp")?;
            // The C signature is `(data, quotetabs, istext, header)`, so the
            // fourth argument is header even though it reads like the third.
            let quotetabs = flag_of(args, kwargs, 1, "quotetabs");
            let istext = flag_of(args, kwargs, 2, "istext").unwrap_or(true);
            let header = flag_of(args, kwargs, 3, "header").unwrap_or(false);
            Ok(Value::bytes(b2a_qp(
                &data,
                quotetabs.unwrap_or(false),
                header,
                istext,
            )))
        }
        "a2b_qp" => {
            let data = want_bytes(&first, "a2b_qp")?;
            let header = flag_of(args, kwargs, 1, "header").unwrap_or(false);
            Ok(Value::bytes(a2b_qp(&data, header)))
        }
        "crc32" => {
            let data = want_buffer(&first, "crc32")?;
            // `crc32(data, value)` continues a running checksum. The seed is
            // masked to 32 bits, so a negative argument counts as its two's
            // complement, as CPython's unsigned parameter does.
            let seed = match args.get(1) {
                Some(v) => as_int(v)? as u32,
                None => kwarg_int(kwargs, "value").unwrap_or(0) as u32,
            };
            let mut crc: u32 = seed ^ 0xffff_ffff;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    // The reflected CRC-32 polynomial, shifted right.
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xedb8_8320 & mask);
                }
            }
            let crc = crc ^ 0xffff_ffff;
            Ok(Value::Int(crc as i64))
        }
        "crc_hqx" => {
            let data = want_buffer(&first, "crc_hqx")?;
            let crc_arg: u32 = match args.get(1) {
                Some(v) => as_int(v)? as u32,
                None => 0,
            };
            let mut crc = crc_arg & 0xffff;
            for &b in data {
                let idx = ((crc >> 8) ^ b as u32) & 0xff;
                crc = ((crc << 8) & 0xff00) ^ crc_hqx_table()[idx as usize] as u32;
            }
            Ok(Value::Int(crc as i64))
        }
        "a2b_uu" => {
            let data = want_bytes(&first, "a2b_uu")?;
            Ok(Value::bytes(binascii_a2b_uu(&data)?))
        }
        "b2a_uu" => {
            let data = want_buffer(&first, "b2a_uu")?;
            let backtick = kwargs
                .iter()
                .find(|(k, _)| k == "backtick")
                .map(|(_, v)| v.is_truthy())
                .unwrap_or(false);
            Ok(Value::bytes(binascii_b2a_uu(&data, backtick)?))
        }
        _ => Err(NyxError::attribute_error(format!(
            "module 'binascii' has no attribute '{}'",
            name
        ))),
    }
}

/// An optional boolean argument, read from the positional slot or the keyword
/// of the same name, so `b2a_qp(data, header=True)` works like CPython's.
fn flag_of(
    args: &[Value],
    kwargs: &[(String, Value)],
    position: usize,
    name: &str,
) -> Option<bool> {
    if let Some((_, v)) = kwargs.iter().find(|(k, _)| k == name) {
        return Some(v.is_truthy());
    }
    args.get(position).map(|v| v.is_truthy())
}

/// The quoted-printable form of `data`, as `binascii.b2a_qp` produces it.
///
/// This follows CPython's `binascii_b2a_qp_impl` step for step, including its
/// choice of line ending: the whole value uses CRLF when the first newline it
/// contains is a CRLF pair, and LF otherwise.
fn b2a_qp(data: &[u8], quotetabs: bool, header: bool, istext: bool) -> Vec<u8> {
    const MAXLINESIZE: usize = 76;
    let datalen = data.len();
    // The line ending style is decided once, from the first newline.
    let crlf = match data.iter().position(|&b| b == b'\n') {
        Some(p) if p > 0 && data[p - 1] == b'\r' => true,
        _ => false,
    };
    let needs_quoting = |i: usize, linelen: usize| -> bool {
        let b = data[i];
        b > 126
            || b == b'='
            || (header && b == b'_')
            || (b == b'.'
                && linelen == 0
                && (i + 1 == datalen
                    || data[i + 1] == b'\n'
                    || data[i + 1] == b'\r'
                    || data[i + 1] == 0))
            || (!istext && (b == b'\r' || b == b'\n'))
            || ((b == b'\t' || b == b' ') && i + 1 == datalen)
            || (b < 33 && b != b'\r' && b != b'\n' && (quotetabs || (b != b'\t' && b != b' ')))
    };
    let mut out: Vec<u8> = Vec::with_capacity(datalen + datalen / 8 + 8);
    let mut in_pos = 0usize;
    let mut linelen = 0usize;
    while in_pos < datalen {
        if needs_quoting(in_pos, linelen) {
            // A quoted octet is three columns wide, so it has to start a new
            // line when only two columns remain.
            if linelen + 3 >= MAXLINESIZE {
                out.push(b'=');
                if crlf {
                    out.push(b'\r');
                }
                out.push(b'\n');
                linelen = 0;
            }
            out.push(b'=');
            let hi = HEX_UPPER[(data[in_pos] >> 4) as usize];
            let lo = HEX_UPPER[(data[in_pos] & 0xf) as usize];
            out.push(hi);
            out.push(lo);
            in_pos += 1;
            linelen += 3;
        } else if istext
            && (data[in_pos] == b'\n'
                || (in_pos + 1 < datalen && data[in_pos] == b'\r' && data[in_pos + 1] == b'\n'))
        {
            linelen = 0;
            // A space or tab cannot end a line, so it is escaped after the
            // fact rather than allowed to sit before the newline.
            if let Some(&last) = out.last() {
                if last == b' ' || last == b'\t' {
                    let escaped = out.pop().unwrap();
                    out.push(b'=');
                    out.push(HEX_UPPER[(escaped >> 4) as usize]);
                    out.push(HEX_UPPER[(escaped & 0xf) as usize]);
                }
            }
            if crlf {
                out.push(b'\r');
            }
            out.push(b'\n');
            in_pos += if data[in_pos] == b'\r' { 2 } else { 1 };
        } else {
            // An unquoted character may still be pushed onto a fresh line when
            // the next one is a newline that has to be handled as a break.
            if in_pos + 1 != datalen && data[in_pos + 1] != b'\n' && linelen + 1 >= MAXLINESIZE {
                out.push(b'=');
                if crlf {
                    out.push(b'\r');
                }
                out.push(b'\n');
                linelen = 0;
            }
            linelen += 1;
            if header && data[in_pos] == b' ' {
                out.push(b'_');
            } else {
                out.push(data[in_pos]);
            }
            in_pos += 1;
        }
    }
    out
}

const HEX_UPPER: [u8; 16] = *b"0123456789ABCDEF";

const HEX_LOWER: [u8; 16] = *b"0123456789abcdef";

/// A keyword argument read as bytes, or `None` when it is absent or `None`.
fn kwarg_bytes(kwargs: &[(String, Value)], name: &str) -> Result<Option<Vec<u8>>, NyxError> {
    match kwargs.iter().find(|(k, _)| k == name) {
        None => Ok(None),
        Some((_, Value::None)) => Ok(None),
        Some((_, v)) => Ok(Some(want_bytes(v, name)?.to_vec())),
    }
}

/// A keyword argument read as an integer.
fn kwarg_int(kwargs: &[(String, Value)], name: &str) -> Option<i64> {
    match kwargs.iter().find(|(k, _)| k == name) {
        Some((_, v)) => as_int(v).ok(),
        None => None,
    }
}

/// The bytes a quoted-printable string spells, as `binascii.a2b_qp` reads it.
///
/// A `=` followed by two hex digits is the octet they name; a `=` followed by
/// a line break is a soft break and vanishes. A malformed escape stays as
/// written rather than failing, so a nearly-correct message still decodes.
fn a2b_qp(data: &[u8], header: bool) -> Vec<u8> {
    let datalen = data.len();
    let mut out = Vec::with_capacity(datalen);
    let mut i = 0usize;
    while i < datalen {
        if data[i] == b'=' {
            i += 1;
            if i >= datalen {
                break;
            }
            // A soft line break swallows the whole line ending, including a
            // bare carriage return before the newline.
            if data[i] == b'\n' || data[i] == b'\r' {
                if data[i] != b'\n' {
                    while i < datalen && data[i] != b'\n' {
                        i += 1;
                    }
                }
                if i < datalen {
                    i += 1;
                }
            } else if data[i] == b'=' {
                // A doubled `=` is what the old `quopri` module emitted for a
                // literal one, so it decodes back to a literal.
                out.push(b'=');
                i += 1;
            } else if i + 1 < datalen
                && hex_value(data[i]).is_some()
                && hex_value(data[i + 1]).is_some()
            {
                let hi = hex_value(data[i]).unwrap();
                let lo = hex_value(data[i + 1]).unwrap();
                out.push((hi << 4) | lo);
                i += 2;
            } else {
                // Not an escape this decoder recognises, so it stands.
                out.push(b'=');
            }
        } else if header && data[i] == b'_' {
            out.push(b' ');
            i += 1;
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    out
}

fn hex_value(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

/// `struct.<name>(...)`.
fn struct_call(name: &str, args: &[Value], interp: &mut Interp) -> Result<Value, NyxError> {
    match name {
        "calcsize" => {
            let spec = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(struct_error("calcsize() argument must be str")),
            };
            let (order, fields) = parse_format(&spec)?;
            Ok(Value::Int(calcsize(order, &fields)? as i64))
        }
        "pack" | "pack_into" => {
            let spec = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(struct_error("pack() argument 1 must be str")),
            };
            let (order, fields) = parse_format(&spec)?;
            // Every code needs exactly one argument, so a count of three is
            // three arguments, which is why the field list is expanded first.
            let flat = flatten(&fields);
            let rest: Vec<Value> = if name == "pack_into" {
                args.get(3..).unwrap_or(&[]).to_vec()
            } else {
                args[1..].to_vec()
            };
            let packed = pack(order, &flat, &rest, interp)?;
            if name == "pack_into" {
                // `pack_into(fmt, buffer, offset, ...)` writes the packed bytes
                // over the caller's buffer, which only a bytearray can accept.
                let buffer = match args.get(1) {
                    Some(v) => v,
                    None => return Err(struct_error("pack_into() requires a buffer")),
                };
                let offset = match args.get(2) {
                    Some(v) => as_int(v)?,
                    None => return Err(struct_error("pack_into() requires an offset")),
                };
                let Value::ByteArray(buf) = buffer else {
                    return Err(NyxError::type_error(format!(
                        "argument must be read-write bytes-like object, not {}",
                        buffer.type_name()
                    )));
                };
                let bytes = match &packed {
                    Value::Bytes(b) => b.as_ref().clone(),
                    other => return Ok(other.clone()),
                };
                let mut target = buf.borrow_mut();
                let start = if offset < 0 {
                    (target.len() as i64 + offset).max(0) as usize
                } else {
                    offset as usize
                };
                // CPython refuses a buffer that is too short rather than
                // growing it, and reports all three sizes.
                if start + bytes.len() > target.len() {
                    return Err(struct_error(&format!(
                        "pack_into requires a buffer of at least {} bytes \
                         for packing {} bytes at offset {} (actual buffer size is {})",
                        start + bytes.len(),
                        bytes.len(),
                        start,
                        target.len()
                    )));
                }
                target[start..start + bytes.len()].copy_from_slice(&bytes);
                return Ok(Value::None);
            }
            Ok(packed)
        }
        "unpack" => {
            let spec = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(struct_error("unpack() argument 1 must be str")),
            };
            let owned;
            let data = match args.get(1) {
                Some(Value::ByteArray(b)) => {
                    owned = b.borrow().clone();
                    &owned[..]
                }
                Some(v) => want_bytes(v, "unpack")?,
                None => return Err(struct_error("unpack() requires a buffer")),
            };
            let (order, fields) = parse_format(&spec)?;
            let flat = flatten(&fields);
            let offset = match args.get(2) {
                Some(v) => as_int(v)?,
                None => 0,
            };
            Ok(Value::tuple(unpack(order, &flat, data, offset, false)?))
        }
        "unpack_from" => {
            let spec = match args.first() {
                Some(Value::Str(s)) => s.to_string(),
                _ => return Err(struct_error("unpack_from() argument 1 must be str")),
            };
            let owned;
            let data = match args.get(1) {
                Some(Value::ByteArray(b)) => {
                    owned = b.borrow().clone();
                    &owned[..]
                }
                Some(v) => want_bytes(v, "unpack_from")?,
                None => return Err(struct_error("unpack_from() requires a buffer")),
            };
            let (order, fields) = parse_format(&spec)?;
            let flat = flatten(&fields);
            let offset = match args.get(2) {
                Some(v) => as_int(v)?,
                None => 0,
            };
            Ok(Value::tuple(unpack(order, &flat, data, offset, true)?))
        }
        _ => Err(NyxError::attribute_error(format!(
            "module 'struct' has no attribute '{}'",
            name
        ))),
    }
}

/// Merge a module's pure-logic half into the runtime dict it already has.
///
/// `struct` and `base64` have a Rust engine plus classes and encoders that are
/// ordinary logic, so the two are combined rather than one replacing the other.
pub fn merge_extra(name: &str, base: Value, interp: &mut Interp) -> Result<Value, NyxError> {
    // A module with no pure-logic half, such as `binascii`, is the runtime dict
    // on its own.
    let Value::Dict(target) = &base else {
        return Ok(base);
    };
    if crate::pysource::source(name).is_none() {
        return Ok(base);
    }
    let extra = crate::pysource::load(name, interp)?;
    if let Value::Dict(extra) = extra {
        let pairs = extra.borrow().entries.clone();
        let mut out = target.borrow_mut();
        for (k, v) in pairs {
            out.insert(k, v);
        }
    }
    Ok(base)
}

/// Build a module dict from `(name, value)` pairs.
fn module(name: &str, members: Vec<(&str, Value)>) -> Value {
    let mut d = Dict::new();
    for (k, v) in members {
        d.insert(Value::str(k), v);
    }
    d.insert(Value::str("__name__"), Value::str(name));
    d.insert(Value::str("__nyx_module__"), Value::str(name));
    Value::Dict(Rc::new(RefCell::new(d)))
}

pub fn import(name: &str) -> Option<Value> {
    let builtin_names: &[&str] = &[
        "b64encode",
        "b64decode",
        "encodebytes",
        "decodebytes",
        "urlsafe_b64encode",
        "urlsafe_b64decode",
        "b32encode",
        "b32decode",
        "b16encode",
        "b16decode",
        "a85encode",
        "a85decode",
        "standard_b64encode",
        "standard_b64decode",
    ];
    match name {
        "base64" => Some(module(
            "base64",
            builtin_names
                .iter()
                .map(|n| {
                    // `standard_b64encode` and `standard_b64decode` are aliases
                    // of the plain pair, so they share the implementation.
                    let target = match *n {
                        "standard_b64encode" => "b64encode",
                        "standard_b64decode" => "b64decode",
                        other => other,
                    };
                    // The call table is keyed by the qualified name, so the
                    // module member has to carry its prefix.
                    (*n, qualified("base64", target))
                })
                .collect(),
        )),
        "binascii" => Some(module(
            "binascii",
            [
                "hexlify",
                "b2a_hex",
                "unhexlify",
                "a2b_hex",
                "b2a_base64",
                "a2b_base64",
                "b2a_qp",
                "a2b_qp",
                "crc32",
                "crc_hqx",
                "a2b_uu",
                "b2a_uu",
            ]
            .iter()
            .map(|n| (*n, qualified("binascii", n)))
            .chain(std::iter::once((
                "Error",
                Value::Class(crate::interp::builtin_exception_class("binascii.Error")),
            )))
            .chain(std::iter::once((
                "Incomplete",
                Value::Class(crate::interp::builtin_exception_class(
                    "binascii.Incomplete",
                )),
            )))
            .collect(),
        )),
        "struct" => Some(module(
            "struct",
            [
                "calcsize",
                "pack",
                "pack_into",
                "unpack",
                "unpack_from",
            ]
                .iter()
                .map(|n| (*n, qualified("struct", n)))
                .chain(std::iter::once((
                    "error",
                    Value::Class(crate::interp::builtin_exception_class("struct.error")),
                )))
                .collect(),
        )),
        _ => None,
    }
}

/// Whether `call` owns this name, so the caller can dispatch without probing.
pub fn is_module_call(name: &str) -> bool {
    ["base64.", "binascii.", "struct."]
        .iter()
        .any(|p| name.starts_with(p))
}

pub fn call(
    name: &str,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    if let Some(f) = name.strip_prefix("base64.") {
        return Some(base64_call(f, &args, &kwargs));
    }
    if let Some(f) = name.strip_prefix("binascii.") {
        return Some(binascii_call(f, &args, &kwargs));
    }
    if let Some(f) = name.strip_prefix("struct.") {
        return Some(struct_call(f, &args, interp));
    }
    None
}
