//! Runtime values for the NYXO bootstrap interpreter.
//!
//! This is the Tier 0 reference implementation: a tree-walking evaluator over
//! the shared front-end AST. It defines observable language behaviour for the
//! bootstrap stage; the 16-byte `Value` layout of ADR-0011 is a later tier and
//! is deliberately not used here.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use num_bigint::BigInt;
use num_traits::{FromPrimitive, Signed, ToPrimitive, Zero};
use nyx_frontend::ast::{Expr, NodeId, Param, Stmt, TypeParam, TypeParamKind};
use nyx_frontend::source::Span;

pub type RcStr = Rc<str>;

pub fn rcstr(s: &str) -> RcStr {
    Rc::from(s)
}

/// Modular inverse of `base` modulo `m` (extended Euclid), or `None` when the
/// two are not coprime. Negative moduli are handled like CPython's `pow`.
pub fn modular_inverse(base: i64, m: i64) -> Option<i64> {
    let modulus = (m as i128).abs();
    if modulus <= 1 {
        return Some(0);
    }
    let (mut old_r, mut r) = ((base as i128).rem_euclid(modulus), modulus);
    let (mut old_s, mut s) = (1i128, 0i128);
    while r != 0 {
        let q = old_r / r;
        let (nr, ns) = (old_r - q * r, old_s - q * s);
        old_r = r;
        r = nr;
        old_s = s;
        s = ns;
    }
    if old_r != 1 {
        return None;
    }
    Some(old_s.rem_euclid(modulus) as i64)
}

/// Number of items `range(start, stop, step)` produces, exactly.
///
/// A range can be longer than a machine word (`range(2**70)` is an ordinary
/// range in CPython), so the count is computed at arbitrary precision.
pub fn range_length(start: &BigInt, stop: &BigInt, step: &BigInt) -> BigInt {
    if step > &BigInt::zero() {
        if stop > start {
            (stop - start + step - BigInt::from(1)) / step
        } else {
            BigInt::zero()
        }
    } else if step < &BigInt::zero() {
        if start > stop {
            (start - stop + (-step) - BigInt::from(1)) / (-step)
        } else {
            BigInt::zero()
        }
    } else {
        BigInt::zero()
    }
}

/// Number of items, saturated into `i64` for the paths that can only build that
/// many (`len()` of a range is itself arbitrary precision, but materialising
/// one is bounded to what the machine can hold).
pub fn range_length_i64(start: &BigInt, stop: &BigInt, step: &BigInt) -> i64 {
    range_length(start, stop, step).to_i64().unwrap_or(i64::MAX)
}

/// Last item of a range of `len` items, used by range equality.
fn range_last(start: &BigInt, len: &BigInt, step: &BigInt) -> BigInt {
    start + (len - BigInt::from(1)) * step
}

/// The exact bounds of a `range`.
///
/// A range is three integers and nothing else, so it can be longer than the
/// machine word without holding a single item: `range(2**70)` is an ordinary
/// range in CPython whose `len` is an `OverflowError` but whose bounds, indexing
/// and containment are all exact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WideRange {
    pub start: BigInt,
    pub stop: BigInt,
    pub step: BigInt,
}

impl WideRange {
    pub fn length(&self) -> BigInt {
        range_length(&self.start, &self.stop, &self.step)
    }

    /// The bounds as a `Value` each, for the `start`/`stop`/`step` attributes.
    pub fn parts(&self) -> [Value; 3] {
        [
            int_value(self.start.clone()),
            int_value(self.stop.clone()),
            int_value(self.step.clone()),
        ]
    }
}

/// Build a `range` value, using the machine-word form when every bound fits.
///
/// Keeping the narrow form for the overwhelmingly common case means an ordinary
/// loop pays nothing for the arbitrary-precision one.
pub fn range_value(start: BigInt, stop: BigInt, step: BigInt) -> Value {
    match (start.to_i64(), stop.to_i64(), step.to_i64()) {
        (Some(a), Some(b), Some(c)) => Value::Range(a, b, c),
        _ => Value::WideRange(Rc::new(WideRange { start, stop, step })),
    }
}

/// The exact bounds of a range value.
pub fn range_parts(v: &Value) -> Option<WideRange> {
    match v {
        Value::Range(a, b, c) => Some(WideRange {
            start: BigInt::from(*a),
            stop: BigInt::from(*b),
            step: BigInt::from(*c),
        }),
        Value::WideRange(r) => Some((**r).clone()),
        _ => None,
    }
}

/// Where an unhashable value was used, because CPython words the two cases
/// differently.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HashUse {
    DictKey,
    SetElement,
    /// A bare `hash(x)` call, which has no container to name.
    Plain,
}

impl HashUse {
    /// The message CPython raises for an unhashable value in this position.
    pub fn message(self, type_name: &str) -> String {
        self.message_with(type_name, &format!("unhashable type: '{}'", type_name))
    }

    /// The same message with a specific reason in the parenthesised slot, so a
    /// non-integer `__hash__` reads `cannot use 'Bad' as a dict key (__hash__
    /// method should return an integer)`.
    pub fn message_with(self, type_name: &str, detail: &str) -> String {
        match self {
            HashUse::DictKey => {
                format!("cannot use '{}' as a dict key ({})", type_name, detail)
            }
            HashUse::SetElement => {
                format!("cannot use '{}' as a set element ({})", type_name, detail)
            }
            HashUse::Plain => detail.to_string(),
        }
    }
}

/// Rejects the built-in types CPython calls unhashable.
///
/// Lists, dicts and sets cannot be dictionary keys or set members; a
/// `frozenset` can, but only when all of its own members can. A user
/// instance is handled by `Interp::hash_value`, which knows whether the class
/// defines `__hash__`; this function only answers for the built-in types.
pub fn check_hashable(v: &Value, usage: HashUse) -> Result<(), NyxError> {
    match v {
        Value::List(_) | Value::Dict(_) | Value::Set(_) => {
            Err(NyxError::type_error(usage.message(&v.type_name())))
        }
        // A frozen set is hashable only when each member is.
        Value::FrozenSet(items) => {
            for item in items.iter() {
                check_hashable(item, usage)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Compares dictionary keys and set members.
///
/// A plain `Dict` in the runtime (a module's globals, a class attribute map)
/// is keyed by strings the interpreter created, so structural comparison is
/// correct and needs no interpreter. A `dict` or `set` the program can reach is
/// compared through `Interp::keys_equal`, which runs a user `__eq__` the way
/// CPython's collision resolution does.
pub trait KeyEq {
    fn keys_equal(&self, a: &Value, b: &Value) -> bool;
}

/// The structural comparison used by every container the program cannot see.
pub struct StructuralKeys;

impl KeyEq for StructuralKeys {
    fn keys_equal(&self, a: &Value, b: &Value) -> bool {
        a.eq_value(b)
    }
}

/// The hash CPython would compute for `v`, for the built-in types.
///
/// A user instance is not handled here: its hash may be a `__hash__` the
/// interpreter has to call, so `Interp::hash_value` dispatches that case first.
/// `Ok(None)` means "the interpreter must decide", and an error means the value
/// is unhashable.
/// The linearisation of a built-in type, as `str.__mro__` reports it. Only the
/// chain a handler lookup needs is modelled: the type itself, the abstract
/// base classes CPython gives it, and `object`.
pub fn builtin_type_mro(name: &str) -> Vec<Value> {
    let chain: &[&str] = match name {
        "bool" => &["bool", "int", "object"],
        "int" => &["int", "object"],
        "float" => &["float", "object"],
        "complex" => &["complex", "object"],
        "str" => &["str", "object"],
        "bytes" => &["bytes", "object"],
        "bytearray" => &["bytearray", "object"],
        "list" => &["list", "object"],
        "tuple" => &["tuple", "object"],
        "dict" => &["dict", "object"],
        "set" => &["set", "object"],
        "frozenset" => &["frozenset", "object"],
        "type" => &["type", "object"],
        _ => &["object"],
    };
    chain
        .iter()
        .map(|n| Value::BuiltinType(Rc::from(*n)))
        .collect()
}

/// CPython's modulus for integer hashing: `2**61 - 1`, a Mersenne prime.
///
/// CPython reduces an integer modulo this value and maps `-1` to `-2`, so
/// `hash(n) == n` holds for `|n| < 2**61 - 1` and a huge integer still hashes to
/// a machine word. Dictionary and set behaviour depends on that exact rule
/// rather than on any hash a bignum library would choose, so this is computed
/// here and `BigInt`'s own `Hash` is deliberately not used.
const INT_HASH_MODULUS: u64 = (1 << 61) - 1;

pub(crate) fn int_hash(n: &BigInt) -> i64 {
    hash_from_magnitude(n.magnitude(), n.is_negative())
}

/// CPython's integer rule applied to a magnitude and a sign.
///
/// The magnitude is reduced first and the sign applied afterwards, then `-1`
/// becomes `-2` so that minus one never collides with the table's error value.
/// Reducing the signed value instead would disagree with CPython for every
/// large negative integer.
fn hash_from_magnitude(magnitude: &num_bigint::BigUint, negative: bool) -> i64 {
    let modulus = BigInt::from(INT_HASH_MODULUS);
    let mut r = BigInt::from(magnitude.clone()) % modulus;
    if r.is_negative() {
        r += BigInt::from(INT_HASH_MODULUS);
    }
    let mut value = r.to_i64().unwrap_or(0);
    if negative {
        value = -value;
    }
    if value == -1 {
        -2
    } else {
        value
    }
}

/// `base ** exp % modulus`, with `u128` intermediates so no step overflows.
fn mod_pow(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let m = modulus as u128;
    let mut acc: u128 = 1;
    base %= modulus;
    let mut b = base as u128;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc * b % m;
        }
        b = b * b % m;
        exp >>= 1;
    }
    acc as u64
}

/// `hash(float)`, made consistent with `hash(int)` for an integral value.
///
/// A non-integral float hashes by the exact rational value it denotes reduced
/// into the integer modulus, so two equal floats hash alike and an integral
/// float agrees with the integer it equals. That is what makes
/// `hash(1.0) == hash(1)` and lets `{1: "a"}[1.0]` find the entry.
fn float_hash(f: f64) -> i64 {
    if f.is_nan() {
        // CPython hashes every NaN to a single object-derived value and keeps
        // them distinct from every other NaN, but this runtime has no per-object
        // identity for a bare float; a stable constant keeps the set contract.
        return 0;
    }
    if f.is_infinite() {
        return if f > 0.0 { 314159 } else { -314159 };
    }
    if f.fract() == 0.0 {
        if let Some(n) = BigInt::from_f64(f) {
            return int_hash(&n);
        }
    }
    // Every finite double is `mantissa * 2**exponent`, an exact dyadic
    // rational. Its residue modulo the prime `2**61 - 1` is computed without
    // ever building the enormous integer a tiny exponent can denote.
    let bits = f.to_bits();
    let negative = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & 0x7FF) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent) = if raw_exp == 0 {
        (frac, -1074i64)
    } else {
        (frac | (1u64 << 52), raw_exp - 1075)
    };
    let m = INT_HASH_MODULUS;
    let mantissa = mantissa % m;
    let magnitude = if exponent >= 0 {
        mantissa as u128 * mod_pow(2, exponent as u64, m) as u128 % m as u128
    } else {
        // Dividing by `2**shift` is multiplying by the modular inverse of
        // `2**shift`. Since the modulus is prime, `2**-1` is `(m + 1) / 2`.
        let inv2 = (m + 1) / 2;
        let inverse = mod_pow(inv2, (-exponent) as u64, m);
        mantissa as u128 * inverse as u128 % m as u128
    } as u64;
    // The sign is applied to the reduced magnitude, exactly as for an integer.
    let mut value = magnitude as i64;
    if negative {
        value = -value;
    }
    if value == -1 {
        -2
    } else {
        value
    }
}

pub fn builtin_hash(v: &Value, usage: HashUse) -> Result<Option<i64>, NyxError> {
    // CPython's integers hash to themselves and its floats to a value chosen so
    // `hash(1) == hash(1.0)`. Strings use a stable FNV-1a here rather than
    // CPython's per-run randomised hash, which is a recorded deviation.
    fn fnv1a(bytes: impl Iterator<Item = u8>) -> i64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h as i64
    }
    let h = match v {
        Value::None => 0,
        Value::Bool(b) => int_hash(&BigInt::from(*b as i64)),
        Value::Int(i) => int_hash(&BigInt::from(*i)),
        // A large integer hashes by the same rule as a small one, so
        // `hash(2**61 - 1) == hash(2**61 - 1)` and, more importantly, equal
        // numbers of either representation land on the same bucket.
        Value::Big(n) => int_hash(n),
        Value::Float(f) => float_hash(*f),
        // CPython hashes a complex as `hash(real) + 1000003 * hash(imag)`, so
        // `hash(3+0j) == hash(3)` and equal complexes hash alike.
        Value::Complex(re, im) => {
            float_hash(*re).wrapping_add(1_000_003i64.wrapping_mul(float_hash(*im)))
        }
        Value::Str(s) => fnv1a(s.bytes()),
        Value::Bytes(b) => fnv1a(b.iter().copied()),
        // These singletons and the keyword-only `slice` are immutable and
        // hashable in CPython, which a program observes when it puts them in a
        // set or reaches them through `copy`'s atomic-type table.
        Value::Ellipsis => fnv1a("Ellipsis".bytes()),
        Value::NotImplemented => fnv1a("NotImplemented".bytes()),
        Value::Slice(start, stop, step) => {
            let mut h: i64 = 0x345678;
            for part in [start, stop, step] {
                let piece = part.unwrap_or(-1);
                h = h.wrapping_mul(1000003) ^ piece.wrapping_add(2);
            }
            h
        }
        // A `range` hashes by the sequence it stands for, so two ranges that
        // compare equal - `range(0)` and `range(1, 1)` - hash alike. The exact
        // number differs from CPython's, as it does for `str` here.
        Value::Range(_, _, _) | Value::WideRange(_) => {
            let r = range_parts(v).expect("matched a range");
            let n = r.length();
            if n.is_zero() {
                // Every empty range compares equal, so they share one hash;
                // the start they were written with is not observable.
                0x345678
            } else {
                let last = range_last(&r.start, &n, &r.step);
                let mut h: i64 = 0x345678;
                for part in [n, r.start, last, r.step] {
                    h = h.wrapping_mul(1000003) ^ (int_hash(&part) as i64);
                }
                h
            }
        }
        // A function, method, generator, super object or property hashes by
        // identity, exactly as CPython does. Only the mutable containers are
        // unhashable.
        Value::Function(_)
        | Value::Builtin(_)
        | Value::BoundMethod(_, _)
        | Value::BoundMethodOf(_, _, _)
        | Value::BoundBuiltin(_, _)
        | Value::Generator(_)
        | Value::Super(_)
        | Value::Property(_) => {
            let key: i64 = match v {
                Value::Function(f) => Rc::as_ptr(f) as *const u8 as i64,
                // A bound method is a fresh wrapper on each access, so it
                // hashes by the address of the object it holds.
                Value::BoundMethod(target, _)
                | Value::BoundMethodOf(target, _, _)
                | Value::BoundBuiltin(target, _) => &**target as *const Value as i64,
                Value::Generator(g) => Rc::as_ptr(g) as *const u8 as i64,
                Value::Super(s) => Rc::as_ptr(s) as *const u8 as i64,
                Value::Property(p) => Rc::as_ptr(p) as *const u8 as i64,
                // A built-in function is one object per name, which its
                // equality already reflects.
                Value::Builtin(b) => return Ok(Some(fnv1a(b.name.bytes()))),
                _ => return Ok(None),
            };
            key
        }
        Value::Tuple(items) => {
            let mut h: i64 = 0x345678;
            for item in items.iter() {
                let part = match builtin_hash(item, usage)? {
                    Some(h) => h,
                    // A tuple holding an instance needs the interpreter.
                    None => return Ok(None),
                };
                h = h.wrapping_mul(1000003) ^ part;
            }
            h
        }
        // A frozen set hashes like a tuple of its members, but with the members
        // summed so the order they were inserted in cannot change the hash.
        Value::FrozenSet(items) => {
            let mut h: i64 = 0x345678;
            for item in items.iter() {
                let part = match builtin_hash(item, usage)? {
                    Some(h) => h,
                    None => return Ok(None),
                };
                h = h.wrapping_add(part);
            }
            h
        }
        // Every built-in object is hashable in CPython, functions and classes
        // alike, and this runtime already compares two of them by name. Hashing
        // by name keeps that pair consistent, so a set such as
        // `{type(None), type, slice, types.BuiltinFunctionType}` holds what the
        // program listed and `copy` can test `type(x) in atomic_types`.
        Value::Builtin(b) => fnv1a(b.name.bytes()),
        // A bare built-in type name is the same key as the type object it
        // stands for, so `str in {"...": h}` must find a handler registered
        // under `str`.
        Value::BuiltinType(b) => fnv1a(b.bytes()),
        Value::Class(c) => Rc::as_ptr(c) as *const u8 as i64,
        Value::Instance(i) => {
            // A subclass of a hashable built-in hashes as the value it holds,
            // which is what makes a `str`-derived token usable as a dict key.
            // Any other instance's own class decides, so defer to the
            // interpreter.
            match &i.borrow().builtin {
                Some(inner) => match inner {
                    Value::Instance(_) => return Ok(None),
                    other => return builtin_hash(other, usage),
                },
                None => return Ok(None),
            }
        }
        other => {
            return match check_hashable(other, usage) {
                Err(err) => Err(err),
                Ok(_) => Err(NyxError::type_error(format!(
                    "unhashable type: '{}'",
                    other.type_name()
                ))),
            }
        }
    };
    Ok(Some(h))
}

/// FNV-1a hasher for internal name tables. Names are language identifiers,
/// not attacker-chosen data in a hash-flooding threat model for a process that
/// already runs arbitrary code, and short-name hashing is on the hot path of
/// every variable and attribute access.
#[derive(Default)]
pub struct FnvHasher(u64);

impl std::hash::Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf29ce484222325
        } else {
            self.0
        };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        self.0 = h;
    }
}

/// A string-keyed map with the internal fast hasher.
pub type StrMap<V> = HashMap<String, V, std::hash::BuildHasherDefault<FnvHasher>>;

pub(crate) fn fnv1a_bytes(bytes: impl Iterator<Item = u8>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// CPython's integer hash for a machine word: the magnitude mod 2^61-1,
/// negated for a negative value, with -1 mapped to -2.
pub(crate) fn int_hash_i64(i: i64) -> i64 {
    let negative = i < 0;
    let mag = i.unsigned_abs() as u128;
    let m = INT_HASH_MODULUS as u128;
    let mut r = (mag % m) as i64;
    if negative {
        r = -r;
    }
    if r == -1 {
        -2
    } else {
        r
    }
}

/// The hash of a key the built-in index covers, or `None` for keys whose
/// equality can cross into user code (instances, tuples, floats, big ints).
pub(crate) fn scalar_key_hash(v: &Value) -> Option<u64> {
    match v {
        Value::Int(i) => Some(int_hash_i64(*i) as u64),
        Value::Bool(b) => Some(int_hash_i64(*b as i64) as u64),
        Value::Str(s) => Some(fnv1a_bytes(s.bytes())),
        Value::Bytes(b) => Some(fnv1a_bytes(b.iter().copied())),
        Value::None => Some(0),
        _ => None,
    }
}

/// Outcome of an index probe: the entry position, a definite miss, or a key
/// the built-in index cannot answer (the caller falls back to the exact,
/// interpreter-aware linear scan).
pub enum IndexLookup {
    Found(usize),
    Absent,
    Fallback,
}

const INDEX_THRESHOLD: usize = 8;

#[derive(Clone, Default)]
pub struct Dict {
    pub entries: Vec<(Value, Value)>,
    /// Hash index over built-in scalar keys, (re)built once the dictionary
    /// grows past `INDEX_THRESHOLD`. It is an optimisation only: entries stay
    /// in insertion order in `entries`, which remains the source of truth.
    index: Option<HashMap<u64, Vec<usize>>>,
    unindexed: bool,
    /// Sorted positions (in current-entry coordinates) of removals since the
    /// index was built. Index buckets store positions in "stored" coordinates
    /// (the coordinates at build time); an entry stored at `s` currently lives
    /// at `s - count(deleted < s)`. This keeps removal O(log n + bucket) instead
    /// of renumbering every bucket, and the list is folded into a rebuild once
    /// it grows large relative to the dictionary.
    deleted: Vec<usize>,
}

impl Dict {
    pub fn new() -> Dict {
        Dict {
            entries: Vec::new(),
            index: None,
            unindexed: false,
            deleted: Vec::new(),
        }
    }
    #[inline]
    fn stored_to_current(&self, stored: usize) -> usize {
        stored - self.deleted.partition_point(|&d| d < stored)
    }
    #[inline]
    fn current_to_stored(&self, current: usize) -> usize {
        current + self.deleted.partition_point(|&d| d <= current)
    }
    fn rebuild_index(&mut self) {
        self.index = None;
        self.unindexed = false;
        self.deleted.clear();
        if self.entries.len() < INDEX_THRESHOLD {
            return;
        }
        let mut map: HashMap<u64, Vec<usize>> = HashMap::with_capacity(self.entries.len());
        for (pos, (k, _)) in self.entries.iter().enumerate() {
            match scalar_key_hash(k) {
                Some(h) => map.entry(h).or_default().push(pos),
                None => {
                    self.unindexed = true;
                    return;
                }
            }
        }
        self.index = Some(map);
    }
    /// Drops the index so it is rebuilt from `entries` on the next probe.
    /// Every mutation that can move entries calls this (or updates in place).
    pub fn invalidate_index(&mut self) {
        self.index = None;
        self.unindexed = false;
        self.deleted.clear();
    }
    /// Probes the built-in hash index, building it when the dictionary is
    /// large enough. `Fallback` means the caller must scan `entries` itself.
    pub fn lookup_builtin(&mut self, key: &Value) -> IndexLookup {
        if self.unindexed {
            return IndexLookup::Fallback;
        }
        if self.index.is_none() {
            if self.entries.len() < INDEX_THRESHOLD {
                return IndexLookup::Fallback;
            }
            self.rebuild_index();
            if self.index.is_none() {
                return IndexLookup::Fallback;
            }
        }
        let Some(h) = scalar_key_hash(key) else {
            return IndexLookup::Fallback;
        };
        let Some(bucket) = self.index.as_ref().and_then(|m| m.get(&h)) else {
            return IndexLookup::Absent;
        };
        for &stored in bucket {
            let pos = self.stored_to_current(stored);
            if self.entries[pos].0.eq_value(key) {
                return IndexLookup::Found(pos);
            }
        }
        IndexLookup::Absent
    }
    fn bench_bucket_find(&self, key: &Value) -> Option<usize> {
        if self.unindexed {
            return None;
        }
        let map = self.index.as_ref()?;
        let h = scalar_key_hash(key)?;
        let bucket = map.get(&h)?;
        bucket
            .iter()
            .copied()
            .map(|stored| self.stored_to_current(stored))
            .find(|&pos| self.entries[pos].0.eq_value(key))
    }
    /// Appends a pair, keeping the index in step when it is present.
    pub fn push_entry(&mut self, key: Value, value: Value) {
        let pos = self.entries.len();
        self.entries.push((key, value));
        if self.index.is_some() {
            if let Some(h) = scalar_key_hash(&self.entries[pos].0) {
                let stored = pos + self.deleted.len();
                if let Some(map) = self.index.as_mut() {
                    map.entry(h).or_default().push(stored);
                }
                return;
            }
            self.index = None;
            self.unindexed = true;
            return;
        }
        if !self.unindexed && self.entries.len() == INDEX_THRESHOLD {
            self.rebuild_index();
        }
    }
    /// Removes the pair at `pos` (preserving order). The index is not
    /// renumbered: the removal is recorded in `deleted` and bucket positions
    /// are translated on lookup, so removal costs O(log n + bucket) instead of
    /// touching every bucket.
    pub fn remove_at(&mut self, pos: usize) -> (Value, Value) {
        let pair = self.entries.remove(pos);
        if let Some(map) = self.index.as_mut() {
            if let Some(h) = scalar_key_hash(&pair.0) {
                let stored = pos + self.deleted.partition_point(|&d| d <= pos);
                if let Some(bucket) = map.get_mut(&h) {
                    if let Some(i) = bucket.iter().position(|&p| p == stored) {
                        bucket.remove(i);
                    }
                }
            }
            let at = self.deleted.partition_point(|&d| d < pos);
            for d in self.deleted[at..].iter_mut() {
                if *d > pos {
                    *d -= 1;
                }
            }
            self.deleted.insert(at, pos);
            if self.deleted.len() > 32 && self.deleted.len() * 4 > self.entries.len() {
                self.rebuild_index();
            }
        }
        pair
    }
    /// Removes every pair.
    pub fn clear_entries(&mut self) {
        self.entries.clear();
        self.invalidate_index();
    }
    /// Removes and returns the most recently inserted pair.
    pub fn pop_entry(&mut self) -> Option<(Value, Value)> {
        let pair = self.entries.pop()?;
        let pos = self.entries.len();
        if let Some(map) = self.index.as_mut() {
            if let Some(h) = scalar_key_hash(&pair.0) {
                let stored = pos + self.deleted.len();
                if let Some(bucket) = map.get_mut(&h) {
                    if let Some(i) = bucket.iter().position(|&p| p == stored) {
                        bucket.remove(i);
                    }
                }
            }
        }
        Some(pair)
    }
    pub fn get(&self, key: &Value) -> Option<Value> {
        self.get_with(key, &StructuralKeys)
    }
    pub fn contains(&self, key: &Value) -> bool {
        self.contains_with(key, &StructuralKeys)
    }
    /// The key names of a dictionary, in insertion order.
    pub fn order_names(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter_map(|(k, _)| match k {
                Value::Str(s) => Some(s.to_string()),
                _ => None,
            })
            .collect()
    }

    pub fn insert(&mut self, key: Value, value: Value) {
        self.insert_with(key, value, &StructuralKeys);
    }
    /// Returns an error for keys CPython refuses as unhashable, so
    /// `d[[1]] = 2` raises `TypeError` instead of storing the list.
    pub fn insert_checked(&mut self, key: Value, value: Value) -> Result<(), NyxError> {
        check_hashable(&key, HashUse::DictKey)?;
        self.insert(key, value);
        Ok(())
    }
    pub fn remove(&mut self, key: &Value) -> Option<Value> {
        self.remove_with(key, &StructuralKeys)
    }

    /// The interpreter-aware forms. The program cannot reach the structural
    /// helpers above, so only a `dict` value needs these.
    pub fn get_with(&self, key: &Value, cmp: &dyn KeyEq) -> Option<Value> {
        if let Some(pos) = self.bench_bucket_find(key) {
            return Some(self.entries[pos].1.clone());
        }
        if self.index.is_some() {
            if let Some(h) = scalar_key_hash(key) {
                let bucket = self.index.as_ref().and_then(|m| m.get(&h));
                match bucket {
                    None => return None,
                    Some(bucket) => {
                        for &stored in bucket {
                            let pos = self.stored_to_current(stored);
                            if cmp.keys_equal(&self.entries[pos].0, key) {
                                return Some(self.entries[pos].1.clone());
                            }
                        }
                        return None;
                    }
                }
            }
        }
        self.entries
            .iter()
            .find(|(k, _)| cmp.keys_equal(k, key))
            .map(|(_, v)| v.clone())
    }
    pub fn contains_with(&self, key: &Value, cmp: &dyn KeyEq) -> bool {
        if self.bench_bucket_find(key).is_some() {
            return true;
        }
        if self.index.is_some() {
            if let Some(h) = scalar_key_hash(key) {
                let Some(bucket) = self.index.as_ref().and_then(|m| m.get(&h)) else {
                    return false;
                };
                return bucket.iter().any(|&stored| {
                    let pos = self.stored_to_current(stored);
                    cmp.keys_equal(&self.entries[pos].0, key)
                });
            }
        }
        self.entries.iter().any(|(k, _)| cmp.keys_equal(k, key))
    }
    /// Replaces the value of an equal key in place, keeping that key object (as
    /// CPython does) and its insertion position, or appends a new pair.
    pub fn insert_with(&mut self, key: Value, value: Value, cmp: &dyn KeyEq) {
        match self.lookup_builtin(&key) {
            IndexLookup::Found(pos) => {
                self.entries[pos].1 = value;
                return;
            }
            IndexLookup::Absent => {
                self.push_entry(key, value);
                return;
            }
            IndexLookup::Fallback => {}
        }
        for entry in self.entries.iter_mut() {
            if cmp.keys_equal(&entry.0, &key) {
                entry.1 = value;
                return;
            }
        }
        self.push_entry(key, value);
    }
    pub fn insert_checked_with(
        &mut self,
        key: Value,
        value: Value,
        cmp: &dyn KeyEq,
    ) -> Result<(), NyxError> {
        check_hashable(&key, HashUse::DictKey)?;
        self.insert_with(key, value, cmp);
        Ok(())
    }
    pub fn remove_with(&mut self, key: &Value, cmp: &dyn KeyEq) -> Option<Value> {
        match self.lookup_builtin(key) {
            IndexLookup::Found(pos) => return Some(self.remove_at(pos).1),
            IndexLookup::Absent => return None,
            IndexLookup::Fallback => {}
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|(k, _)| cmp.keys_equal(k, key))
        {
            Some(self.remove_at(pos).1)
        } else {
            None
        }
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    fn lookup_name_indexed(&mut self, name: &str) -> IndexLookup {
        if self.unindexed {
            return IndexLookup::Fallback;
        }
        if self.index.is_none() {
            if self.entries.len() < INDEX_THRESHOLD {
                return IndexLookup::Fallback;
            }
            self.rebuild_index();
            if self.index.is_none() {
                return IndexLookup::Fallback;
            }
        }
        let h = fnv1a_bytes(name.bytes());
        let Some(bucket) = self.index.as_ref().and_then(|m| m.get(&h)) else {
            return IndexLookup::Absent;
        };
        for &stored in bucket {
            let pos = self.stored_to_current(stored);
            if matches!(&self.entries[pos].0, Value::Str(s) if &**s == name) {
                return IndexLookup::Found(pos);
            }
        }
        IndexLookup::Absent
    }
    fn bucket_name_find(&self, name: &str) -> Option<usize> {
        if self.unindexed {
            return None;
        }
        let map = self.index.as_ref()?;
        let h = fnv1a_bytes(name.bytes());
        let bucket = map.get(&h)?;
        bucket
            .iter()
            .copied()
            .map(|stored| self.stored_to_current(stored))
            .find(|&pos| matches!(&self.entries[pos].0, Value::Str(s) if &**s == name))
    }
    /// Attribute-table access by plain name, for an instance's `attrs`.
    ///
    /// Instance attributes are stored in a real `Dict` so `self.__dict__` is a
    /// live mapping: it is the very table the interpreter reads, which is what
    /// CPython guarantees and what `copy`/`pickle`/`vars()` rely on.
    pub fn get_name(&self, name: &str) -> Option<Value> {
        if let Some(pos) = self.bucket_name_find(name) {
            return Some(self.entries[pos].1.clone());
        }
        if self.index.is_some() {
            let map = self.index.as_ref()?;
            let bucket = map.get(&fnv1a_bytes(name.bytes()))?;
            for &stored in bucket {
                let pos = self.stored_to_current(stored);
                if matches!(&self.entries[pos].0, Value::Str(s) if &**s == name) {
                    return Some(self.entries[pos].1.clone());
                }
            }
            return None;
        }
        self.entries
            .iter()
            .find(|(k, _)| matches!(k, Value::Str(s) if &**s == name))
            .map(|(_, v)| v.clone())
    }
    pub fn contains_name(&self, name: &str) -> bool {
        if self.bucket_name_find(name).is_some() {
            return true;
        }
        if self.index.is_some() {
            let Some(bucket) = self
                .index
                .as_ref()
                .and_then(|m| m.get(&fnv1a_bytes(name.bytes())))
            else {
                return false;
            };
            return bucket.iter().any(|&stored| {
                let pos = self.stored_to_current(stored);
                matches!(&self.entries[pos].0, Value::Str(s) if &**s == name)
            });
        }
        self.entries
            .iter()
            .any(|(k, _)| matches!(k, Value::Str(s) if &**s == name))
    }
    pub fn insert_name(&mut self, name: &str, value: Value) {
        match self.lookup_name_indexed(name) {
            IndexLookup::Found(pos) => {
                self.entries[pos].1 = value;
                return;
            }
            IndexLookup::Absent => {
                self.push_entry(Value::str(name), value);
                return;
            }
            IndexLookup::Fallback => {}
        }
        for entry in self.entries.iter_mut() {
            if matches!(&entry.0, Value::Str(s) if &**s == name) {
                entry.1 = value;
                return;
            }
        }
        self.push_entry(Value::str(name), value);
    }
    pub fn remove_name(&mut self, name: &str) -> Option<Value> {
        match self.lookup_name_indexed(name) {
            IndexLookup::Found(pos) => return Some(self.remove_at(pos).1),
            IndexLookup::Absent => return None,
            IndexLookup::Fallback => {}
        }
        let pos = self
            .entries
            .iter()
            .position(|(k, _)| matches!(k, Value::Str(s) if &**s == name))?;
        Some(self.remove_at(pos).1)
    }
    /// Attribute-style shorthand for the three common name-keyed operations.
    /// Instance tables are keyed by `Value::Str`, so these spare every caller
    /// from building a `Value` just to read one field.
    pub fn get_str(&self, name: &str) -> Option<Value> {
        self.get_name(name)
    }
    pub fn insert_str(&mut self, name: &str, value: Value) {
        self.insert_name(name, value);
    }
    pub fn contains_str(&self, name: &str) -> bool {
        self.contains_name(name)
    }
    pub fn remove_str(&mut self, name: &str) -> Option<Value> {
        self.remove_name(name)
    }
    /// A plain `HashMap` snapshot, for callers that flatten an attribute table
    /// into another map.
    pub fn to_hash_map(&self) -> std::collections::HashMap<String, Value> {
        self.entries
            .iter()
            .filter_map(|(k, v)| match k {
                Value::Str(s) => Some((s.to_string(), v.clone())),
                _ => None,
            })
            .collect()
    }
    pub fn from_hash_map(map: std::collections::HashMap<String, Value>) -> Dict {
        let mut out = Dict::new();
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for k in keys {
            out.insert_str(k, map[k].clone());
        }
        out
    }
    /// The attribute names, in insertion order.
    pub fn names(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter_map(|(k, _)| match k {
                Value::Str(s) => Some(s.to_string()),
                _ => None,
            })
            .collect()
    }
}

/// A mutable `set`: insertion-ordered items plus the same scalar hash index a
/// `Dict` keeps. All mutations go through the methods here so the index can
/// never go stale.
#[derive(Clone, Default)]
pub struct NxSet {
    items: Vec<Value>,
    index: Option<HashMap<u64, Vec<usize>>>,
    unindexed: bool,
}

impl NxSet {
    pub fn new() -> NxSet {
        NxSet {
            items: Vec::new(),
            index: None,
            unindexed: false,
        }
    }
    pub fn from_vec(items: Vec<Value>) -> NxSet {
        let mut out = NxSet {
            items,
            index: None,
            unindexed: false,
        };
        if out.items.len() >= INDEX_THRESHOLD {
            out.rebuild_index();
        }
        out
    }
    fn rebuild_index(&mut self) {
        self.index = None;
        self.unindexed = false;
        if self.items.len() < INDEX_THRESHOLD {
            return;
        }
        let mut map: HashMap<u64, Vec<usize>> = HashMap::with_capacity(self.items.len());
        for (pos, v) in self.items.iter().enumerate() {
            match scalar_key_hash(v) {
                Some(h) => map.entry(h).or_default().push(pos),
                None => {
                    self.unindexed = true;
                    return;
                }
            }
        }
        self.index = Some(map);
    }
    pub fn invalidate_index(&mut self) {
        self.index = None;
        self.unindexed = false;
    }
    /// Probes the built-in scalar index. `Fallback` means the caller must run
    /// the interpreter-aware linear scan (user hashes, floats, tuples, ...).
    pub fn lookup_builtin(&mut self, key: &Value) -> IndexLookup {
        if self.unindexed {
            return IndexLookup::Fallback;
        }
        if self.index.is_none() {
            if self.items.len() < INDEX_THRESHOLD {
                return IndexLookup::Fallback;
            }
            self.rebuild_index();
            if self.index.is_none() {
                return IndexLookup::Fallback;
            }
        }
        let Some(h) = scalar_key_hash(key) else {
            return IndexLookup::Fallback;
        };
        let Some(bucket) = self.index.as_ref().and_then(|m| m.get(&h)) else {
            return IndexLookup::Absent;
        };
        for &pos in bucket {
            if self.items[pos].eq_value(key) {
                return IndexLookup::Found(pos);
            }
        }
        IndexLookup::Absent
    }
    pub fn get_builtin(&mut self, key: &Value) -> Option<usize> {
        match self.lookup_builtin(key) {
            IndexLookup::Found(pos) => Some(pos),
            _ => None,
        }
    }
    pub fn is_indexed(&self) -> bool {
        self.index.is_some()
    }
    pub fn items(&self) -> &[Value] {
        &self.items
    }
    pub fn items_mut(&mut self) -> &mut Vec<Value> {
        self.invalidate_index();
        // Callers that mutate through this must call `note_mutation` after.
        &mut self.items
    }
    pub fn note_mutation(&mut self) {
        if self.index.is_some() || self.unindexed {
            self.rebuild_index();
        }
    }
    pub fn set_items(&mut self, items: Vec<Value>) {
        self.items = items;
        self.invalidate_index();
        if self.items.len() >= INDEX_THRESHOLD {
            self.rebuild_index();
        }
    }
    pub fn push_item(&mut self, v: Value) {
        let pos = self.items.len();
        self.items.push(v);
        let Some(h) = scalar_key_hash(&self.items[pos]) else {
            self.index = None;
            self.unindexed = true;
            return;
        };
        if let Some(map) = self.index.as_mut() {
            map.entry(h).or_default().push(pos);
            return;
        }
        if !self.unindexed && self.items.len() == INDEX_THRESHOLD {
            self.rebuild_index();
        }
    }
    pub fn is_unindexed(&self) -> bool {
        self.unindexed
    }
    pub fn remove_at(&mut self, pos: usize) -> Value {
        let v = self.items.remove(pos);
        if let Some(map) = self.index.as_mut() {
            if let Some(h) = scalar_key_hash(&v) {
                if let Some(bucket) = map.get_mut(&h) {
                    if let Some(i) = bucket.iter().position(|&p| p == pos) {
                        bucket.remove(i);
                    }
                }
            }
            for bucket in map.values_mut() {
                for p in bucket.iter_mut() {
                    if *p > pos {
                        *p -= 1;
                    }
                }
            }
        }
        v
    }
    pub fn clear_items(&mut self) {
        self.items.clear();
        self.invalidate_index();
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn to_vec(&self) -> Vec<Value> {
        self.items.clone()
    }
}

impl std::ops::Deref for NxSet {
    type Target = [Value];
    fn deref(&self) -> &[Value] {
        &self.items
    }
}

pub struct Function {
    pub name: String,
    /// The qualified name CPython uses in messages, e.g. `f.<locals>.<lambda>`.
    pub qualname: String,
    /// PEP 695 type parameters on a `def` header, already evaluated.
    pub type_params: Vec<Value>,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub closure: Env,
    pub defaults: Vec<Option<Value>>,
    pub is_async: bool,
    pub doc: Option<String>,
    /// Attributes set on the function object itself. `abc.abstractmethod`
    /// marks a function with `__isabstractmethod__`, and a decorator generally
    /// needs somewhere to record what it saw.
    pub attrs: RefCell<std::collections::HashMap<String, Value>>,
    /// Cached result of scanning `body` for `yield`/`yield from`. The scan is
    /// a full AST walk, so doing it on every call made function calls pay for
    /// the size of the callee. `None` until the first call asks.
    pub has_yield: std::cell::Cell<Option<bool>>,
    /// Tier 1 bytecode compiled from `body`, when the function is eligible.
    /// Filled lazily on first promotion; `None` means "use the AST walker".
    pub vm_chunk: RefCell<Option<Rc<crate::vm::Chunk>>>,
    /// Tier 3 native code compiled from `vm_chunk`, when the function is
    /// eligible for the numeric JIT.
    pub jit_code: RefCell<Option<Rc<crate::jit::JitFunction>>>,
    /// Set once the JIT has declined or permanently bailed out of this
    /// function, so hot calls do not keep borrowing `jit_code`.
    pub jit_dead: std::cell::Cell<bool>,
    /// How many times the function has been called, used by the tiering
    /// policy to decide when to promote from Tier 0 to Tier 1.
    pub call_count: std::cell::Cell<u64>,
}

impl Function {
    /// Whether the body contains a `yield` (making this a generator function).
    /// The answer is computed once and cached on the function object.
    pub fn has_yield(&self) -> bool {
        if let Some(v) = self.has_yield.get() {
            return v;
        }
        let v = crate::interp::Interp::stmts_have_yield(&self.body);
        self.has_yield.set(Some(v));
        v
    }
}

/// One field of a generated dataclass, as the runtime helpers need it.
#[derive(Clone)]
pub struct DcField {
    pub name: String,
    pub default: Option<Value>,
    pub factory: Option<Value>,
    pub init: bool,
    pub repr: bool,
    pub compare: bool,
    pub kw_only: bool,
}

/// One step in a class's linearisation: a Python class or a built-in type.
#[derive(Clone)]
pub enum MroItem {
    Class(Rc<Class>),
    BuiltinType(Value),
}

impl MroItem {
    /// Identity for classes, type name for built-in steps, so the C3 merge can
    /// tell whether a head appears in another sequence's tail.
    pub fn same(&self, other: &MroItem) -> bool {
        match (self, other) {
            (MroItem::Class(a), MroItem::Class(b)) => Rc::ptr_eq(a, b),
            (
                MroItem::BuiltinType(Value::BuiltinType(a)),
                MroItem::BuiltinType(Value::BuiltinType(b)),
            ) => a == b,
            _ => false,
        }
    }
}

pub struct Class {
    pub name: String,
    /// The qualified name CPython reports for a nested class or method.
    pub qualname: String,
    /// The module the class was defined in, which `__module__` reports and
    /// which `repr` of an instance prefixes the class name with.
    pub module: RefCell<String>,
    /// PEP 695 type parameters on a `class` header, already evaluated.
    pub type_params: Vec<Value>,
    pub bases: Vec<Value>,
    pub attrs: RefCell<StrMap<Value>>,
    /// Body-definition order of `attrs`, which is the order CPython uses for
    /// `__set_name__` and for `__dict__` iteration.
    pub attr_order: RefCell<Vec<String>>,
    /// The declared `__slots__` names, flattened. A class with any slots hides
    /// `__dict__` unless a base already provides one, and an unknown attribute
    /// cannot be added.
    pub slots: RefCell<Vec<String>>,
    /// Whether instances of this class get a `.__dict__`. True unless the
    /// class declares `__slots__` and no base does. CPython rules: a class
    /// with slots hides `__dict__` unless a base class already has one.
    pub has_dict: RefCell<bool>,
    /// The metaclass this class was created with, when it is not `type`.
    /// `type(C)` reports it, and a metaclass `__call__` would intercept
    /// instantiation.
    pub metaclass: RefCell<Option<Value>>,
    /// Cached linearisation (`mro_named`), computed on first use. Class bases
    /// are fixed at creation, so the cache never goes stale.
    pub mro_cache: RefCell<Option<Rc<Vec<MroItem>>>>,
    /// Lazily computed plain-class flag: 0 = unknown, 1 = plain, 2 = general.
    /// A plain class has no bases, slots, attribute hooks, descriptors or
    /// runtime-provided members, so attribute access can skip the general
    /// lookup machinery.
    pub plain_cache: Cell<u8>,
}

/// A suspended generator: a generator function that has not been started
/// yet, or a body frozen at a `yield`.
///
/// A generator cannot keep a Rust stack (`Value` holds `Rc`s, so it cannot run
/// on its own thread) and it cannot re-run its body (that would repeat side
/// effects). Instead the one frame it is suspended in is stored as data: see
/// `Frame` and the generator section of the interpreter.
pub struct Generator {
    /// The generator function. Its parameters are already bound in `env`.
    pub func: Rc<Function>,
    /// The frame's locals, created at the call (CPython binds arguments then).
    pub env: Env,
    pub state: GenState,
    /// The frozen frame while `state` is `Suspended`.
    pub frame: Option<Box<GenFrame>>,
    /// A value thrown in at the `yield` (`throw`, or `GeneratorExit` from
    /// `close`), raised when the frame runs again.
    pub thrown: Option<NyxError>,
    /// The value the body returned, exposed as `StopIteration.value` and as
    /// the value of a `yield from` that delegated to this generator.
    pub returned: Option<Value>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GenState {
    /// Created, body not started.
    NotStarted,
    /// Suspended at a `yield`.
    Suspended,
    /// Executing right now (guards against `g.send(...)` from inside `g`).
    Running,
    /// Finished, exhausted, closed or raised.
    Closed,
}

impl Generator {
    /// `repr(g)`: CPython shows the function name and the address. This tier
    /// has no stable addresses to show, so the address is omitted.
    pub fn describe(&self) -> String {
        format!("<generator object {}>", self.func.name)
    }
}

/// One suspended generator frame: enough to run the body again from the point
/// where it yielded, without repeating any side effect.
///
/// Only a `yield` suspends a frame, and it always happens while a statement is
/// executing. The frame records the statement list, the index of the
/// statement, and the environment; resuming re-runs that statement.
///
/// Re-running it repeats nothing, because evaluating a `yield` aborts the
/// evaluation of its expression immediately: operands before the `yield` were
/// never evaluated, so evaluating them on resume is their first evaluation.
/// The state the statement *did* produce (loop positions, entered `with`
/// managers, defined locals) is kept here and restored, so a loop continues
/// instead of restarting. This is CPython's model: a resumed frame continues
/// after `YIELD_VALUE` with its value stack intact.
pub struct GenFrame {
    /// The statement list the suspended statement belongs to.
    pub body: Rc<Vec<Stmt>>,
    /// Index inside `body` of the statement that yielded.
    pub index: usize,
    pub env: Env,
    /// The loops that were running, innermost last, with their position, so
    /// the re-entered statement continues them instead of restarting them.
    pub loops: Vec<crate::interp::LoopPos>,
    /// The compound statement blocks (`if`/`try`/`with`/loop bodies) that were
    /// running, with the index of the statement being executed in each. A
    /// resumed frame re-enters those blocks at the saved statement instead of
    /// re-running their prefixes.
    pub blocks: Vec<(crate::interp::BlockKey, usize)>,
    /// `finally` blocks that are entered and still owed, innermost last:
    /// `(statement id, environment, body)`. A `finally` that is entered when
    /// the frame suspends runs on `close()`, on `throw()`, or when the frame
    /// finishes.
    pub finally: Vec<(NodeId, Env, Rc<Vec<Stmt>>, Option<NyxError>)>,
    /// `with` managers whose `__exit__` is still owed, innermost last:
    /// `(owning statement id, manager)`.
    pub managers: Vec<(NodeId, Value)>,
    /// The `active_method` entries the frame had pushed (`super()` needs
    /// them), restored when it runs again.
    pub methods: Vec<(Rc<Class>, Value)>,
    /// The handled exceptions the frame was inside, restored on resume so
    /// exception chaining keeps working across a suspension.
    pub handling: Vec<Value>,
    /// The sub-iterator of a `yield from` that is being driven, so a resume
    /// continues the delegation instead of restarting it.
    pub yield_from_iter: Option<Value>,
    /// The `except*` merge state of every clause body that is suspended at a
    /// `yield`, innermost last.
    pub star: Vec<crate::interp::StarRun>,
    /// How many `except*` clauses were active when the frame froze, so a bare
    /// `raise` after resuming is still recognised as a re-raise.
    pub star_handling: u32,
}

pub struct Instance {
    pub class: Rc<Class>,
    /// The instance attribute table, shared so `instance.__dict__` hands back
    /// this very mapping rather than a snapshot: writing through the returned
    /// dict sets the attribute, and `a.__dict__ is a.__dict__` holds.
    pub attrs: Rc<RefCell<Dict>>,
    /// Insertion order of `attrs`, kept in step with the mapping's own order so
    /// code that needs the names alone does not have to build them.
    pub attr_order: Vec<String>,
    /// The built-in value this instance *is*, when the class inherits from one.
    ///
    /// A subclass of `list`, `dict`, `str`, `bytes`, `set`, `tuple` or `int`
    /// carries the underlying value here, and every operation on the instance
    /// that CPython delegates to the base (subscripting, iteration, `len`,
    /// comparison, the base's methods) is forwarded to it. `None` for an
    /// ordinary object.
    pub builtin: Option<Value>,
    /// Runtime-native payload for objects implemented in Rust (tensors, model
    /// layers, agents).  `None` for every ordinary Python instance; a value
    /// carrying one has its attributes and methods answered by the AI runtime
    /// (`crate::ai`) instead of by a class body.
    pub native: Option<Rc<dyn std::any::Any>>,
}

impl Instance {
    pub fn new(class: Rc<Class>) -> Instance {
        Instance {
            class,
            attrs: Rc::new(RefCell::new(Dict::new())),
            attr_order: Vec::new(),
            builtin: None,
            native: None,
        }
    }

    /// The attribute table, for a call that already holds the instance.
    pub fn attrs(&self) -> &Rc<RefCell<Dict>> {
        &self.attrs
    }

    /// Store an attribute, recording first-time insertion order.
    pub fn set_attr(&mut self, name: &str, value: Value) {
        let mut table = self.attrs.borrow_mut();
        if !table.contains_name(name) {
            self.attr_order.push(name.to_string());
        }
        table.insert_name(name, value);
    }

    /// Remove an attribute, dropping it from the recorded order too.
    pub fn remove_attr(&mut self, name: &str) -> Option<Value> {
        let removed = self.attrs.borrow_mut().remove_name(name);
        if removed.is_some() {
            self.attr_order.retain(|n| n != name);
        }
        removed
    }
}

/// The built-in exception names this tier ships. Kept here as well as in the
/// interpreter so `Value::repr` can format exceptions without a `Class` table.
pub const BUILTIN_EXCEPTIONS: &[&str] = &[
    "Exception",
    "BaseException",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "EOFError",
    "FloatingPointError",
    "FrozenInstanceError",
    "ImportError",
    // A plain `import x` for an unknown module raises the subclass CPython
    // defines for it, so `except ModuleNotFoundError` catches it.
    "ModuleNotFoundError",
    "IndexError",
    "KeyError",
    "LookupError",
    "NameError",
    "NotImplementedError",
    "OSError",
    "OverflowError",
    "RecursionError",
    "RuntimeError",
    "StopIteration",
    "SystemExit",
    "TypeError",
    "UnicodeError",
    "UnicodeEncodeError",
    "UnicodeDecodeError",
    "UnicodeTranslateError",
    "ValueError",
    // The parser reports a syntax error with this class, so `ast.parse` can
    // raise it by the name CPython uses.
    "SyntaxError",
    "IndentationError",
    "TabError",
    "re.error",
    "binascii.Error",
    "struct.error",
    "ZeroDivisionError",
    "ExceptionGroup",
    "BaseExceptionGroup",
    // The warning categories are builtins in CPython, not attributes of the
    // `warnings` module, so `except DeprecationWarning` works without an import.
    "Warning",
    "UserWarning",
    "DeprecationWarning",
    "PendingDeprecationWarning",
    "SyntaxWarning",
    "RuntimeWarning",
    "FutureWarning",
    "ImportWarning",
    "UnicodeWarning",
    "BytesWarning",
    "ResourceWarning",
    "EncodingWarning",
];

impl Instance {
    /// True when the class descends from a built-in exception class.
    pub fn inherits_exception(&self) -> bool {
        fn walk(class: &Rc<Class>) -> bool {
            if BUILTIN_EXCEPTIONS.iter().any(|e| *e == class.name) {
                return true;
            }
            class.bases.iter().any(|base| match base {
                Value::Builtin(b) => BUILTIN_EXCEPTIONS.iter().any(|e| *e == b.name),
                Value::Class(c) => walk(c),
                _ => false,
            })
        }
        walk(&self.class)
    }

    /// True for `BaseExceptionGroup` and `ExceptionGroup` instances (and
    /// user subclasses), which carry `message` and `exceptions` instead of a
    /// plain argument tuple.
    pub fn is_exception_group(&self) -> bool {
        fn walk(class: &Rc<Class>) -> bool {
            if class.name == "BaseExceptionGroup" || class.name == "ExceptionGroup" {
                return true;
            }
            class.bases.iter().any(|base| match base {
                Value::Builtin(b) => b.name == "BaseExceptionGroup" || b.name == "ExceptionGroup",
                Value::Class(c) => walk(c),
                _ => false,
            })
        }
        walk(&self.class)
    }

    /// `str(exception)`: the single argument, or the argument tuple.
    pub fn exception_message(&self) -> String {
        // An exception group formats its message and member count, not the
        // raw argument tuple: `str(ExceptionGroup('m', [a, b]))` is
        // `m (2 sub-exceptions)`.
        if self.is_exception_group() {
            let message = match self.attrs.borrow().get_name("message") {
                Some(Value::Str(s)) => s.to_string(),
                Some(other) => other.to_display(),
                None => String::new(),
            };
            let count = match self.attrs.borrow().get_name("exceptions") {
                Some(Value::Tuple(items)) => items.len(),
                Some(Value::List(items)) => items.borrow().len(),
                _ => 0,
            };
            let plural = if count > 1 { "s" } else { "" };
            return format!("{} ({} sub-exception{})", message, count, plural);
        }
        let args: Vec<Value> = match self.attrs.borrow().get_name("args") {
            Some(Value::Tuple(items)) => items.as_ref().clone(),
            Some(other) => vec![other.clone()],
            None => Vec::new(),
        };
        match args.len() {
            0 => String::new(),
            // `str(KeyError('k'))` is the *repr* of the key, unlike every other
            // single-argument exception.
            1 if self.class.name == "KeyError" => args[0].repr(),
            1 => args[0].to_display(),
            _ => {
                let parts: Vec<String> = args.iter().map(|v| v.repr()).collect();
                format!("({})", parts.join(", "))
            }
        }
    }
}

pub struct Builtin {
    pub name: &'static str,
}

impl Builtin {
    /// The shared `<class 'object'>` value. Every user class roots its C3
    /// linearisation there, as in CPython, so `__mro__` ends with it.
    pub fn object() -> Value {
        Value::Builtin(Rc::new(Builtin { name: "object" }))
    }

    /// The shared `<class 'type'>` value, the default metaclass.
    pub fn type_class() -> Value {
        Value::Builtin(Rc::new(Builtin { name: "type" }))
    }
}

/// A `property` descriptor: the accessor pair attached by `@property`.
pub struct Property {
    pub fget: Option<Value>,
    pub fset: Option<Value>,
    pub fdel: Option<Value>,
}

/// A `super()` proxy: start attribute lookup after `class` in the MRO of
/// `instance`. `instance` is an `Instance` for methods and a `Class` for
/// class methods.
pub struct SuperObj {
    pub class: Rc<Class>,
    pub instance: Value,
}

/// A PEP 695 type alias, the runtime value of `type Alias = ...`.
///
/// CPython exposes it as an instance of `typing.TypeAliasType`; here it is its
/// own `Value` variant so that `repr`, subscription and the read-only
/// `__name__` / `__value__` / `__type_params__` attributes behave the same.
pub struct TypeAliasType {
    pub name: String,
    /// The `type NAME = <value>` right-hand side, evaluated on first read.
    pub value: Expr,
    /// The scope the value is evaluated in, so a local alias keeps its locals.
    pub env: Env,
    /// Module the statement ran in; `__module__` reports it.
    pub module: String,
    pub type_params: Vec<TypeParam>,
    /// The runtime parameter objects, created once when the statement ran, so
    /// `__type_params__` and `__parameters__` return the same values every time
    /// and a body that reads `T` sees the very object introspection reports.
    pub type_param_values: Vec<Value>,
    /// The remembered `__value__`, once evaluated. A `None` value is a real
    /// value, so a separate flag records that evaluation happened.
    pub evaluated: bool,
    pub cached: Option<Value>,
}

/// A PEP 695 type variable (`T`), the runtime value of a type parameter.
///
/// CPython distinguishes `TypeVar`, `TypeVarTuple` and `ParamSpec`; only the
/// differences this tier can observe are kept.
pub struct TypeVarObj {
    pub name: String,
    pub kind: TypeParamKind,
    /// `T: int` — the bound, evaluated where the parameter was declared.
    pub bound: Option<Value>,
    /// `T = int` — the PEP 696 default.
    pub default: Option<Value>,
    /// The module the parameter was declared in, as `__module__` reports it.
    pub module: String,
}

impl fmt::Debug for Builtin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<built-in function {}>", self.name)
    }
}

/// Build an integer value from a literal the front end parsed.
///
/// A literal that fits a machine word is already an `i64`. A larger one travels
/// as decimal text, because the front end has no bignum type of its own, and is
/// parsed exactly here.
pub fn int_lit_value(lit: &nyx_frontend::ast::IntLit) -> Value {
    use std::str::FromStr;
    match lit {
        nyx_frontend::ast::IntLit::Small(v) => Value::Int(*v),
        nyx_frontend::ast::IntLit::Large(text) => match BigInt::from_str(text) {
            Ok(n) => int_value(n),
            Err(_) => Value::Int(0),
        },
    }
}

/// Build an integer value from an arbitrary-precision one.
///
/// This is the only way a large integer enters the runtime: a value that fits a
/// signed 64-bit integer becomes `Int`, and anything else becomes `Big`. Keeping
/// one constructor means the "never two spellings of the same number" invariant
/// cannot be broken by an individual call site.
pub fn int_value(n: BigInt) -> Value {
    match i64::try_from(&n) {
        Ok(small) => Value::Int(small),
        Err(_) => Value::Big(n),
    }
}

/// The value as an arbitrary-precision integer.
///
/// Small integers widen without allocating a heap buffer beyond the `BigInt`
/// wrapper itself, which is what lets one code path handle both variants.
pub fn as_bigint(v: &Value) -> Option<BigInt> {
    match v {
        Value::Int(i) => Some(BigInt::from(*i)),
        Value::Big(b) => Some(b.clone()),
        Value::Bool(b) => Some(BigInt::from(*b as i64)),
        _ => None,
    }
}

/// Whether this value is an integer (a `bool` counts, being an `int` subclass).
pub fn is_int_value(v: &Value) -> bool {
    matches!(v, Value::Int(_) | Value::Big(_) | Value::Bool(_))
}

/// The integer value as decimal text, used by `repr`, `str` and formatting.
pub fn int_to_decimal(v: &Value) -> Option<String> {
    match v {
        Value::Int(i) => Some(i.to_string()),
        Value::Big(b) => Some(b.to_string()),
        Value::Bool(b) => Some((*b as i64).to_string()),
        _ => None,
    }
}

/// The integer value as an `f64`, or `None` when it is not an integer.
///
/// A value too large for `f64` becomes an infinity, which is what CPython's
/// `float(10**400)` produces; it is not an error.
pub fn int_to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Int(i) => Some(*i as f64),
        Value::Big(b) => Some(b.to_f64().unwrap_or_else(|| {
            if b.is_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        })),
        Value::Bool(b) => Some(*b as i64 as f64),
        _ => None,
    }
}

/// Whether an arbitrary-precision integer equals a float, exactly.
///
/// `10**20 == 1e20` is `True` in CPython even though `1e20` is not the same
/// mathematical value as `10**20` in binary, because the float is the number
/// CPython compares against. A float with a fractional part never equals an
/// integer, and an infinity or NaN matches nothing.
pub fn big_eq_f64(n: &BigInt, f: f64) -> bool {
    match cmp_big_f64(n, f) {
        Some(std::cmp::Ordering::Equal) => true,
        _ => false,
    }
}

/// Compare an arbitrary-precision integer with a float exactly.
///
/// `None` means unordered, which happens only for NaN. The float is never
/// widened to compare: its integer part is built as a `BigInt` exactly and the
/// fractional part decides the remaining ordering, so a value beyond 2**53 does
/// not lose the low bits it was written with.
pub fn cmp_big_f64(n: &BigInt, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let whole = f.trunc();
    // `from_f64` on a finite, integral float is exact: it reads the mantissa
    // and exponent directly instead of going through decimal text.
    let as_int = BigInt::from_f64(whole)?;
    let ord = n.cmp(&as_int);
    if ord != Ordering::Equal || whole == f {
        return Some(ord);
    }
    // Equal integer parts and a non-zero fraction: the sign of the fraction
    // decides which side the float lies on.
    Some(if f > whole {
        Ordering::Less
    } else {
        Ordering::Greater
    })
}

/// The sign of an integer value: -1, 0 or 1.
pub fn int_sign(v: &Value) -> Option<i32> {
    match v {
        Value::Int(i) => Some(i.signum() as i32),
        Value::Big(b) => Some(match b.sign() {
            num_bigint::Sign::Minus => -1,
            num_bigint::Sign::NoSign => 0,
            num_bigint::Sign::Plus => 1,
        }),
        Value::Bool(b) => Some(if *b { 1 } else { 0 }),
        _ => None,
    }
}

#[derive(Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    /// An integer outside the signed 64-bit range.
    ///
    /// Python integers are arbitrary precision, but almost every integer a
    /// program touches is small. Keeping the small case in `Int(i64)` leaves it
    /// inline and allocation-free, and a `Big` is only built when an operation
    /// actually leaves the machine range.
    ///
    /// Invariant: a `Big` always holds a value outside `[i64::MIN, i64::MAX]`,
    /// so the two variants never describe the same number and equality,
    /// ordering and hashing can test the variant first. `bigint::normalize`
    /// is the only thing that may construct one, and it demotes a value that
    /// fits back to `Int`.
    Big(BigInt),
    Float(f64),
    /// A `complex` number: two binary64 components, real then imaginary.
    Complex(f64, f64),
    Str(RcStr),
    /// An immutable byte string (`b"..."`).
    Bytes(Rc<Vec<u8>>),
    /// A mutable byte string (`bytearray`). Mutability is the only semantic
    /// difference from `Bytes`, so the two share the whole bytes method table
    /// and differ in which methods they expose and what mutations return.
    ByteArray(Rc<RefCell<Vec<u8>>>),
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Rc<Vec<Value>>),
    Dict(Rc<RefCell<Dict>>),
    Set(Rc<RefCell<NxSet>>),
    /// An immutable set (`frozenset`). It shares `set`'s members and lookups
    /// but has no in-place methods, and its own type name.
    FrozenSet(Rc<Vec<Value>>),
    /// A `range` whose bounds all fit a machine word: the ordinary case.
    Range(i64, i64, i64),
    /// A `range` with at least one bound outside the machine word.
    WideRange(Rc<WideRange>),
    Function(Rc<Function>),
    Builtin(Rc<Builtin>),
    BoundMethod(Box<Value>, String),
    /// A method bound through `super()`, so lookup restarts at a specific
    /// class instead of the receiver's own class.
    BoundMethodOf(Box<Value>, String, Rc<Class>),
    /// A built-in method bound to a receiver (e.g. the `__init__` inherited
    /// from a built-in exception class).
    BoundBuiltin(Box<Value>, String),
    Class(Rc<Class>),
    Instance(Rc<RefCell<Instance>>),
    StaticMethod(Rc<Function>),
    ClassMethod(Rc<Function>),
    Property(Rc<Property>),
    Super(Rc<SuperObj>),
    /// A generator object (see `Generator` and the `gen` module).
    Generator(Rc<RefCell<Generator>>),
    /// A PEP 695 `TypeAliasType` (`type Alias = int`).
    TypeAlias(Rc<RefCell<TypeAliasType>>),
    /// `Alias[int]`: a type alias subscripted with concrete arguments.
    TypeAliasInstance(Rc<crate::interp::TypeAliasInstance>),
    /// A PEP 695 type parameter (`TypeVar`, `TypeVarTuple`, `ParamSpec`).
    TypeVar(Rc<TypeVarObj>),
    /// A built-in type name used as a generic origin: `list[int]`.
    ///
    /// Built-in type names bound in the global scope are `Builtin` functions in
    /// this tier (a recorded deviation), so the subscript operator gives them
    /// the `types.GenericAlias` behaviour CPython has.
    BuiltinType(Rc<str>),
    /// A PEP 604 union type: `int | None`.
    ///
    /// Members are kept in insertion order with duplicates removed, so
    /// `int | str | None` and `str | int` print as written. `isinstance` and
    /// `issubclass` accept it as a second argument.
    Union(Rc<Vec<Value>>),
    /// The `NotImplemented` singleton. A dunder returns it to tell CPython to
    /// try the reflected operation; it is not a value the program can use.
    NotImplemented,
    /// A `dict` view: `dict.keys()`, `dict.values()`, `dict.items()`.
    ///
    /// CPython returns a live view object rather than a list, so `repr` shows
    /// `dict_keys([...])` and the key/item views behave like sets. The dict is
    /// shared, so a later mutation is visible through the view.
    DictView(Rc<RefCell<Dict>>, DictViewKind),
    Ellipsis,
    /// A `slice` object (`slice(1, 3)`), or the slice half of a subscript.
    ///
    /// Slicing a built-in container is handled directly at the subscript, so
    /// this only carries a slice a program built itself or one handed to a
    /// user-defined `__getitem__`.
    Slice(Option<i64>, Option<i64>, Option<i64>),
}

/// Which of the three `dict` views this is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DictViewKind {
    Keys,
    Values,
    Items,
}

impl DictViewKind {
    pub fn name(self) -> &'static str {
        match self {
            DictViewKind::Keys => "dict_keys",
            DictViewKind::Values => "dict_values",
            DictViewKind::Items => "dict_items",
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.repr())
    }
}

#[derive(Clone, Debug)]
pub struct NyxError(Box<NyxErrorInner>);

/// The payload of a Python exception. Boxing it keeps `Result<Value, NyxError>`
/// small (one pointer instead of several hundred bytes), so every `?` and
/// every `Err(NyxError::...)` on the hot path moves a single word.
#[derive(Clone, Debug)]
pub struct NyxErrorInner {
    pub class: String,
    pub message: String,
    /// Base classes of the raised exception, innermost first, so `except`
    /// clauses can match an ancestor the way `isinstance` does.
    pub chain: Vec<String>,
    /// The raised instance, when the error came from `raise SomeError(...)`.
    pub instance: Option<Value>,
    /// The original constructor arguments, when the runtime raised the error
    /// itself. `args` must keep the value CPython stores, so
    /// `repr(e)` and `str(e)` can render it the way CPython does.
    pub args: Option<Value>,
    pub trace: Vec<Frame>,
    /// True when this is not an error at all: it unwinds the Rust stack of the
    /// recursive evaluator because a generator body reached a `yield`. Every
    /// layer that unwinds generators (`exec_try`'s handler search,
    /// `call_value`'s error paths, the top-level report) must check this flag
    /// first and propagate instead of treating it as a Python exception.
    pub suspend: bool,
    /// Set when a bare `raise` re-raised the exception an `except*` clause was
    /// handling. It is not a new failure: the merge that closes the `try`
    /// statement puts it back into its original group position instead of
    /// treating it as freshly raised.
    pub star_reraise: bool,
    /// The stable NYXO diagnostic code when this error *is* a compile-time
    /// diagnostic the specification names (for example `NYX1004`). `None` for
    /// ordinary runtime exceptions, which have no code.
    pub code: Option<String>,
    /// The module an import could not find. `ModuleNotFoundError` publishes it
    /// as `e.name`, so it is kept on the error rather than parsed back out of
    /// the message.
    pub missing_module: Option<String>,
}

impl std::ops::Deref for NyxError {
    type Target = NyxErrorInner;
    fn deref(&self) -> &NyxErrorInner {
        &self.0
    }
}
impl std::ops::DerefMut for NyxError {
    fn deref_mut(&mut self) -> &mut NyxErrorInner {
        &mut self.0
    }
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub function: String,
    pub span: Span,
    pub line: u32,
    pub column: u32,
    /// The file the frame ran in. A module body's frames name the module, not
    /// the script that imported it, so a report across an import is honest
    /// about where a failure happened.
    pub path: String,
    /// The source line the frame points at, captured when the frame was
    /// recorded so a report does not need the file to still be loaded.
    pub text: String,
    /// The last column of the failing expression, so a report can underline the
    /// whole span rather than a single character.
    pub end_column: u32,
    /// Whether this frame is a call that failed, as opposed to a `raise`
    /// statement. CPython underlines the failing expression in a call frame but
    /// prints no caret for a `raise`, because the statement is the whole anchor.
    pub is_call: bool,
}

impl NyxError {
    pub fn new(class: &str, message: impl Into<String>) -> NyxError {
        NyxError(Box::new(NyxErrorInner {
            class: class.to_string(),
            message: message.into(),
            chain: Vec::new(),
            instance: None,
            args: None,
            trace: Vec::new(),
            suspend: false,
            star_reraise: false,
            code: None,
            missing_module: None,
        }))
    }
    /// The `ModuleNotFoundError` CPython raises for an unknown module. The
    /// message and `e.name` both name the module, and `e.msg` repeats the
    /// message, which is what separates it from a plain `ImportError`.
    pub fn module_not_found(name: &str) -> NyxError {
        let mut err = NyxError::new("ModuleNotFoundError", format!("No module named '{}'", name));
        err.missing_module = Some(name.to_string());
        err
    }
    /// The unwind signal for a `yield`: not an exception, and never matched by
    /// an `except` clause (see `NyxError::suspend`).
    pub fn suspension() -> NyxError {
        let mut e = NyxError::new("__suspend__", "");
        e.suspend = true;
        e
    }
    pub fn is_suspension(&self) -> bool {
        self.suspend
    }
    /// A bare `raise` inside an `except*` clause: it is a re-raise, not a new
    /// exception, and the closing merge must put it back where it came from.
    pub fn star_reraise(e: NyxError) -> NyxError {
        let mut e = e;
        e.star_reraise = true;
        e
    }
    pub fn type_error(message: impl Into<String>) -> NyxError {
        NyxError::new("TypeError", message)
    }
    pub fn value_error(message: impl Into<String>) -> NyxError {
        NyxError::new("ValueError", message)
    }
    pub fn name_error(message: impl Into<String>) -> NyxError {
        NyxError::new("NameError", message)
    }
    pub fn index_error(message: impl Into<String>) -> NyxError {
        NyxError::new("IndexError", message)
    }
    pub fn key_error(message: impl Into<String>) -> NyxError {
        NyxError::new("KeyError", message)
    }
    /// A missing-key error that also keeps the original key, so `repr(e)` is
    /// `KeyError('k')` while `str(e)` still shows the key's repr, as CPython
    /// does.
    pub fn key_error_with(key: Value, message: impl Into<String>) -> NyxError {
        let mut err = NyxError::new("KeyError", message);
        err.args = Some(Value::tuple(vec![key]));
        err
    }
    pub fn zero_division() -> NyxError {
        NyxError::new("ZeroDivisionError", "division by zero")
    }
    pub fn attribute_error(message: impl Into<String>) -> NyxError {
        NyxError::new("AttributeError", message)
    }
    pub fn runtime_error(message: impl Into<String>) -> NyxError {
        NyxError::new("RuntimeError", message)
    }
}

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(rcstr(s))
    }
    pub fn bytes(bytes: Vec<u8>) -> Value {
        Value::Bytes(Rc::new(bytes))
    }
    pub fn bytearray(bytes: Vec<u8>) -> Value {
        Value::ByteArray(Rc::new(RefCell::new(bytes)))
    }
    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }
    pub fn dict() -> Value {
        Value::Dict(Rc::new(RefCell::new(Dict::new())))
    }
    pub fn tuple(items: Vec<Value>) -> Value {
        Value::Tuple(Rc::new(items))
    }
    pub fn set(items: Vec<Value>) -> Value {
        Value::Set(Rc::new(RefCell::new(NxSet::from_vec(items))))
    }

    /// The empty value of a built-in type, used as the storage of a subclass
    /// of that type. The name is one of `BUILTIN_SUBCLASSABLE`.
    pub fn builtin_base(name: &str) -> Value {
        match name {
            "list" => Value::list(Vec::new()),
            "dict" => Value::dict(),
            "str" => Value::str(""),
            "bytes" => Value::bytes(Vec::new()),
            // A bytearray base allocates an empty buffer, so `__new__` seeds it
            // through the bytearray constructor rather than iterating the
            // argument into a list of ints.
            "bytearray" => Value::bytearray(Vec::new()),
            "tuple" => Value::tuple(Vec::new()),
            "set" => Value::set(Vec::new()),
            "frozenset" => Value::frozen_set(Vec::new()),
            "int" => Value::Int(0),
            "float" => Value::Float(0.0),
            "complex" => Value::Complex(0.0, 0.0),
            _ => Value::None,
        }
    }

    /// A `frozenset`, which is immutable and reports its own type name.
    pub fn frozen_set(items: Vec<Value>) -> Value {
        Value::FrozenSet(Rc::new(items))
    }

    /// The members of a `set` or a `frozenset`, whichever this is.
    ///
    /// It returns `None` for anything else, so a caller that has already matched
    /// a set-like value can read it without repeating the two arms.
    pub fn set_members(&self) -> Option<Vec<Value>> {
        match self {
            Value::Set(s) => Some(s.borrow().to_vec()),
            Value::FrozenSet(s) => Some((**s).clone()),
            _ => None,
        }
    }
    /// The name CPython uses for this value's type in a message.
    ///
    /// A user instance reports its own class name, so
    /// `unsupported operand type(s) for +=: 'Point' and 'int'` names `Point`
    /// rather than `object`. The instance case is owned because the class is
    /// reached through a `RefCell` borrow; every other case is static.
    /// The qualified name, used in error messages: CPython names a class by
    /// its `__qualname__` there, so `re.Pattern` reads as `'re.Pattern'`.
    pub fn qualname_or_type_name(&self) -> Cow<'_, str> {
        if let Value::Instance(inst) = self {
            return Cow::Owned(inst.borrow().class.qualname.clone());
        }
        self.type_name()
    }

    pub fn type_name(&self) -> Cow<'_, str> {
        if let Value::Instance(inst) = self {
            return Cow::Owned(inst.borrow().class.name.clone());
        }
        Cow::Borrowed(self.static_type_name())
    }

    /// The built-in type name, which is `&'static str` for every variant that
    /// is not a user instance.
    fn static_type_name(&self) -> &'static str {
        match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) | Value::Big(_) => "int",
            Value::Float(_) => "float",
            Value::Complex(_, _) => "complex",
            Value::Str(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::ByteArray(_) => "bytearray",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Dict(_) => "dict",
            Value::Set(_) => "set",
            Value::FrozenSet(_) => "frozenset",
            Value::Range(_, _, _) | Value::WideRange(_) => "range",
            Value::Function(_) => "function",
            Value::Builtin(_) => "builtin_function_or_method",
            Value::BoundMethod(_, _)
            | Value::BoundMethodOf(_, _, _)
            | Value::BoundBuiltin(_, _) => "method",
            Value::Class(_) => "type",
            Value::Instance(_) => "object",
            Value::StaticMethod(_) => "staticmethod",
            Value::ClassMethod(_) => "classmethod",
            Value::Property(_) => "property",
            Value::Super(_) => "super",
            Value::Generator(_) => "generator",
            Value::TypeAlias(_) => "TypeAliasType",
            Value::TypeAliasInstance(_) => "GenericAlias",
            Value::TypeVar(_) => "TypeVar",
            Value::BuiltinType(_) => "type",
            Value::Union(_) => "Union",
            Value::DictView(_, kind) => kind.name(),
            Value::Ellipsis => "ellipsis",
            Value::NotImplemented => "NotImplementedType",
            Value::Slice(_, _, _) => "slice",
        }
    }
    /// True for the immutable scalar values whose operators, comparisons and
    /// truthiness are implemented entirely by the runtime and can never call
    /// back into user code. The module-loop promoter guards on this set: while
    /// every variable it keeps in a slot is a scalar, no `__add__`, `__bool__`
    /// or iterator hook can observe the module dictionary mid-loop.
    pub fn is_scalar_primitive(&self) -> bool {
        matches!(
            self,
            Value::None
                | Value::Bool(_)
                | Value::Int(_)
                | Value::Big(_)
                | Value::Float(_)
                | Value::Complex(..)
                | Value::Str(_)
                | Value::Bytes(_)
        )
    }
    pub fn is_truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Big(b) => !b.is_zero(),
            Value::Float(f) => *f != 0.0,
            Value::Complex(re, im) => *re != 0.0 || *im != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Bytes(b) => !b.is_empty(),
            Value::ByteArray(b) => !b.borrow().is_empty(),
            Value::List(l) => !l.borrow().is_empty(),
            Value::Tuple(t) => !t.is_empty(),
            Value::Dict(d) => d.borrow().len() > 0,
            Value::Set(s) => !s.borrow().is_empty(),
            Value::FrozenSet(s) => !s.is_empty(),
            Value::Range(a, b, step) => {
                if *step > 0 {
                    a < b
                } else if *step < 0 {
                    a > b
                } else {
                    false
                }
            }
            // A range is truthy exactly when it has an item, which the exact
            // length answers without any overflow.
            Value::WideRange(r) => !r.length().is_zero(),
            // A subclass of a built-in is as truthy as the value it holds, so
            // `bool(I(0))` is false for the same reason `bool(0)` is.
            Value::Instance(inst) => match inst.borrow().builtin.clone() {
                Some(base) => base.is_truthy(),
                None => true,
            },
            _ => true,
        }
    }
    pub fn eq_value(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::None, Value::None) => true,
            // `bool` is an `int` subclass, so `True == 1 == 1.0` in CPython and
            // the three numeric representations compare by value.
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            // Integer equality has to hold across the representation boundary,
            // so a large value compares by number rather than by variant.
            (Value::Big(a), Value::Big(b)) => a == b,
            (Value::Int(a), Value::Big(b)) | (Value::Big(b), Value::Int(a)) => {
                BigInt::from(*a) == *b
            }
            (Value::Float(a), Value::Float(b)) => a == b,
            // A complex compares equal only to a complex with the same
            // components; `(1+0j) == 1` is `True` in CPython because the int
            // is widened, so the numeric arms below cover it too.
            (Value::Complex(a, b), Value::Complex(c, d)) => a == c && b == d,
            (Value::Complex(a, b), Value::Float(f)) => b == &0.0 && a == f,
            (Value::Float(f), Value::Complex(a, b)) => b == &0.0 && f == a,
            (Value::Complex(a, b), Value::Int(i)) => b == &0.0 && a == &(*i as f64),
            (Value::Int(i), Value::Complex(a, b)) => b == &0.0 && &(*i as f64) == a,
            (Value::Complex(a, b), Value::Big(n)) | (Value::Big(n), Value::Complex(a, b)) => {
                *b == 0.0 && big_eq_f64(n, *a)
            }
            (Value::Complex(a, b), Value::Bool(v)) => b == &0.0 && a == &(*v as i64 as f64),
            (Value::Bool(v), Value::Complex(a, b)) => b == &0.0 && &(*v as i64 as f64) == a,
            (Value::Bool(a), Value::Int(b)) => (*a as i64) == *b,
            (Value::Int(a), Value::Bool(b)) => *a == (*b as i64),
            (Value::Bool(a), Value::Float(b)) => (*a as i64 as f64) == *b,
            (Value::Float(a), Value::Bool(b)) => *a == (*b as i64 as f64),
            (Value::Int(a), Value::Float(b)) => (*a as f64) == *b,
            (Value::Float(a), Value::Int(b)) => *a == (*b as f64),
            // Comparing a large integer with a float has to be exact: a value
            // beyond 2**53 cannot be widened to `f64` without rounding, so the
            // integer is never converted through a float here.
            (Value::Big(n), Value::Float(f)) | (Value::Float(f), Value::Big(n)) => {
                big_eq_f64(n, *f)
            }
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Bytes(a), Value::Bytes(b)) => a == b,
            // A bytearray compares equal to a `bytes` with the same contents,
            // which is the buffer comparison CPython uses for the two.
            (Value::ByteArray(a), Value::ByteArray(b)) => *a.borrow() == *b.borrow(),
            (Value::Bytes(a), Value::ByteArray(b)) => a.as_slice() == b.borrow().as_slice(),
            (Value::ByteArray(a), Value::Bytes(b)) => a.borrow().as_slice() == b.as_slice(),
            (Value::List(a), Value::List(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.eq_value(y))
            }
            (Value::Tuple(a), Value::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.eq_value(y))
            }
            // A key or item view compares like the set it represents, and a
            // values view compares like the list, which is what CPython does.
            (Value::DictView(a, ka), Value::DictView(b, kb)) if ka == kb => {
                let a = a.borrow();
                let b = b.borrow();
                match ka {
                    DictViewKind::Values => {
                        a.len() == b.len()
                            && a.entries
                                .iter()
                                .zip(b.entries.iter())
                                .all(|(x, y)| x.1.eq_value(&y.1))
                    }
                    _ => {
                        // Set semantics: order and duplicates do not matter.
                        let left: Vec<Value> = a
                            .entries
                            .iter()
                            .map(|(k, v)| match ka {
                                DictViewKind::Items => Value::tuple(vec![k.clone(), v.clone()]),
                                _ => k.clone(),
                            })
                            .collect();
                        let right: Vec<Value> = b
                            .entries
                            .iter()
                            .map(|(k, v)| match ka {
                                DictViewKind::Items => Value::tuple(vec![k.clone(), v.clone()]),
                                _ => k.clone(),
                            })
                            .collect();
                        left.len() == right.len()
                            && left.iter().all(|x| right.iter().any(|y| x.eq_value(y)))
                    }
                }
            }
            (Value::DictView(a, DictViewKind::Keys), Value::Set(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len()
                    && a.entries
                        .iter()
                        .all(|(k, _)| b.iter().any(|x| x.eq_value(k)))
            }
            (Value::Set(a), Value::DictView(b, DictViewKind::Keys)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len()
                    && a.iter()
                        .all(|k| b.entries.iter().any(|(x, _)| x.eq_value(k)))
            }
            (Value::Dict(a), Value::Dict(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len()
                    && a.entries.iter().all(|(k, v)| match b.get(k) {
                        Some(other) => other.eq_value(v),
                        None => false,
                    })
            }
            (Value::Set(a), Value::Set(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len() && a.iter().all(|x| b.iter().any(|y| x.eq_value(y)))
            }
            (Value::Class(a), Value::Class(b)) => Rc::ptr_eq(a, b),
            (Value::Instance(a), Value::Instance(b)) => Rc::ptr_eq(a, b),
            (Value::BoundMethodOf(a, an, ac), Value::BoundMethodOf(b, bn, bc)) => {
                an == bn && Rc::ptr_eq(ac, bc) && a.eq_value(b)
            }
            (Value::Function(a), Value::Function(b)) => Rc::ptr_eq(a, b),
            (Value::Builtin(a), Value::Builtin(b)) => a.name == b.name,
            // CPython compares the sequences two non-empty ranges generate, so
            // `range(0) == range(2, 2)`. Empty ranges are all equal.
            (
                ra @ (Value::Range(..) | Value::WideRange(_)),
                rb @ (Value::Range(..) | Value::WideRange(_)),
            ) => {
                let r1 = range_parts(ra).expect("matched a range");
                let r2 = range_parts(rb).expect("matched a range");
                let n1 = r1.length();
                let n2 = r2.length();
                if n1.is_zero() || n2.is_zero() {
                    return n1 == n2;
                }
                if n1 != n2 {
                    return false;
                }
                if n1 == BigInt::from(1) {
                    return r1.start == r2.start;
                }
                // Same length, same first and last element, and equally sized
                // steps in the same direction.
                r1.step.magnitude() == r2.step.magnitude()
                    && r1.step.signum() == r2.step.signum()
                    && range_last(&r1.start, &n1, &r1.step) == range_last(&r2.start, &n2, &r2.step)
            }
            (Value::Ellipsis, Value::Ellipsis) => true,
            (Value::NotImplemented, Value::NotImplemented) => true,
            (Value::BuiltinType(a), Value::BuiltinType(b)) => a == b,
            // The runtime spells the same type object two ways: the bare name
            // a program writes (`type`, `int`) is a `Builtin`, and what
            // `type(x)` returns is a `BuiltinType`. CPython has one object.
            (Value::BuiltinType(a), Value::Builtin(b))
            | (Value::Builtin(b), Value::BuiltinType(a)) => &**a == b.name,
            // A type parameter compares by identity, so `f.__type_params__[0]`
            // and the `T` its body returns are the same object.
            (Value::TypeVar(a), Value::TypeVar(b)) => Rc::ptr_eq(a, b),
            // Unions compare by membership, so `int | str` equals `str | int`.
            (Value::Union(a), Value::Union(b)) => {
                a.len() == b.len() && a.iter().all(|x| b.iter().any(|y| x.eq_value(y)))
            }
            (Value::StaticMethod(a), Value::StaticMethod(b)) => Rc::ptr_eq(a, b),
            (Value::ClassMethod(a), Value::ClassMethod(b)) => Rc::ptr_eq(a, b),
            (Value::Property(a), Value::Property(b)) => Rc::ptr_eq(a, b),
            (Value::Super(a), Value::Super(b)) => Rc::ptr_eq(a, b),
            // Generators compare by identity, like every other object.
            (Value::Generator(a), Value::Generator(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// `str()` conversion (no quotes around strings).
    pub fn to_display(&self) -> String {
        match self {
            Value::Str(s) => s.to_string(),
            // `str(exception)` is its message, not its repr.
            Value::Instance(i) if i.borrow().inherits_exception() => i.borrow().exception_message(),
            _ => self.repr(),
        }
    }

    /// `repr()` conversion (strings quoted).
    pub fn repr(&self) -> String {
        match self {
            Value::None => "None".to_string(),
            Value::Bool(true) => "True".to_string(),
            Value::Bool(false) => "False".to_string(),
            Value::Int(i) => i.to_string(),
            Value::Big(b) => b.to_string(),
            Value::Float(f) => format_float(*f),
            Value::Complex(re, im) => format_complex(*re, *im),
            Value::Str(s) => quote_str(s),
            Value::Bytes(b) => quote_bytes(b),
            // A bytearray prints with its own constructor around the same
            // escaped body bytes uses.
            Value::ByteArray(b) => {
                format!("bytearray({})", quote_bytes(&b.borrow()))
            }
            Value::List(items) => {
                let items = items.borrow();
                let parts: Vec<String> = items.iter().map(|v| v.repr()).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Tuple(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.repr()).collect();
                if parts.len() == 1 {
                    format!("({},)", parts[0])
                } else {
                    format!("({})", parts.join(", "))
                }
            }
            Value::Dict(d) => {
                let d = d.borrow();
                let parts: Vec<String> = d
                    .entries
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.repr(), v.repr()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Set(s) => {
                let s = s.borrow();
                if s.is_empty() {
                    return "set()".to_string();
                }
                let parts: Vec<String> = s.iter().map(|v| v.repr()).collect();
                format!("{{{}}}", parts.join(", "))
            }
            // An empty `frozenset` needs the call form, as an empty `set` does.
            Value::FrozenSet(s) => {
                if s.is_empty() {
                    return "frozenset()".to_string();
                }
                let parts: Vec<String> = s.iter().map(|v| v.repr()).collect();
                format!("frozenset({})", format!("{{{}}}", parts.join(", ")))
            }
            Value::Range(a, b, step) => {
                if *step == 1 {
                    format!("range({}, {})", a, b)
                } else {
                    format!("range({}, {}, {})", a, b, step)
                }
            }
            Value::WideRange(r) => {
                if r.step == BigInt::from(1) {
                    format!("range({}, {})", r.start, r.stop)
                } else {
                    format!("range({}, {}, {})", r.start, r.stop, r.step)
                }
            }
            Value::Function(f) => format!("<function {}>", f.name),
            // A built-in type name is a class object in CPython, so it prints
            // the way one does; other built-ins really are functions.
            Value::Builtin(b) if crate::interp::is_builtin_type_name(b.name) => {
                format!("<class '{}'>", b.name)
            }
            // The dataclasses sentinel prints like the marker object CPython
            // exposes rather than like a callable.
            Value::Builtin(b) if b.name == "dataclasses.MISSING" => {
                "<dataclasses._MISSING_TYPE object>".to_string()
            }
            Value::Builtin(b) => format!("<built-in function {}>", b.name),
            Value::BoundMethod(_, name) | Value::BoundMethodOf(_, name, _) => {
                format!("<bound method {}>", name)
            }
            Value::BoundBuiltin(_, name) => format!("<built-in method {}>", name),
            // CPython qualifies a class by its defining module. A built-in
            // exception's stand-in class reports the bare name, as CPython
            // does (`<class 'ValueError'>`), while a class defined in code is
            // qualified by the module it was defined in.
            // A nested class keeps its dotted `__qualname__`.
            Value::Class(c) => {
                let module = c.module.borrow();
                if module.is_empty() || &*module == "builtins" {
                    format!(
                        "<class '{}'>",
                        dot_qualname(&c.qualname).trim_start_matches('.')
                    )
                } else {
                    format!("<class '{}{}'>", module, dot_qualname(&c.qualname))
                }
            }
            Value::Instance(i_rc) => {
                let i = i_rc.borrow();
                // A `__repr__` defined by the class is run by the interpreter
                // (or by `repr()` / `print`), which can call into Nyxo code.
                // Here the best a pure formatter can do is report the class.
                debug_assert!(i.attrs.borrow().get_name("__repr__").is_none());
                if i.inherits_exception() {
                    let args: Vec<String> = match i.attrs.borrow().get_name("args") {
                        Some(Value::Tuple(items)) => items.iter().map(|v| v.repr()).collect(),
                        Some(other) => vec![other.repr()],
                        None => Vec::new(),
                    };
                    return format!("{}({})", i.class.name, args.join(", "));
                }
                // CPython shows the object's address. The address of this
                // instance's own allocation is the honest equivalent: it is just
                // as stable for the lifetime of the object and just as
                // unreproducible across runs, so a test that prints one cannot
                // compare it byte-for-byte either interpreter.
                // CPython builds this from `type(obj).__module__` and
                // `__qualname__`, so a class defined in a script prints as
                // `<__main__.P object at ...>` and a nested one keeps its dots.
                let module = i.class.module.borrow();
                let qualname = dot_qualname(&i.class.qualname)
                    .trim_start_matches('.')
                    .to_string();
                let qualified = if module.is_empty() || *module == *"builtins" {
                    qualname
                } else {
                    format!("{}.{}", *module, qualname)
                };
                format!(
                    "<{} object at 0x{:012X}>",
                    qualified,
                    Rc::as_ptr(i_rc) as usize
                )
            }
            Value::StaticMethod(f) => format!("<staticmethod({})>", f.name),
            Value::ClassMethod(f) => format!("<classmethod({})>", f.name),
            Value::Property(_) => "<property object>".to_string(),
            Value::Super(s) => format!(
                "<super: <class '{}'>, <{} object>>",
                s.class.name, s.class.name
            ),
            Value::Generator(g) => g.borrow().describe(),
            // `repr(A)` and `str(A)` are both the alias name.
            Value::TypeAlias(a) => a.borrow().name.clone(),
            Value::TypeAliasInstance(g) => g.text(),
            Value::TypeVar(t) => t.name.clone(),
            // A built-in type object prints as the class it names, exactly as
            // CPython's `repr(int)` does. `alias_part` and `union_part` render
            // the bare name where CPython does (`list[int]`, `int | None`).
            Value::BuiltinType(name) => format!("<class '{}'>", name),
            Value::Union(members) => {
                let parts: Vec<String> = members.iter().map(union_part).collect();
                parts.join(" | ")
            }
            // A view prints as `dict_keys([...])`, wrapping the same list
            // `list(view)` produces.
            Value::DictView(d, kind) => {
                let d = d.borrow();
                let inner: Vec<String> = match kind {
                    DictViewKind::Keys => d.entries.iter().map(|(k, _)| k.repr()).collect(),
                    DictViewKind::Values => d.entries.iter().map(|(_, v)| v.repr()).collect(),
                    DictViewKind::Items => d
                        .entries
                        .iter()
                        .map(|(k, v)| format!("({}, {})", k.repr(), v.repr()))
                        .collect(),
                };
                format!("{}([{}])", kind.name(), inner.join(", "))
            }
            Value::Ellipsis => "Ellipsis".to_string(),
            Value::Slice(a, b, c) => format!(
                "slice({}, {}, {})",
                slice_part(*a),
                slice_part(*b),
                slice_part(*c)
            ),
            // CPython prints `NotImplemented` and warns when it reaches `bool`.
            Value::NotImplemented => "NotImplemented".to_string(),
        }
    }
}

/// One printed component of a `slice` repr.
fn slice_part(v: Option<i64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "None".to_string(),
    }
}

/// Prepends the `.` that separates a module from the name in a qualified name.
///
/// A class's `__qualname__` is already dotted for a nested class (`Outer.Inner`)
/// but bare for a top-level one, and both spellings join to the module with a
/// single `.` between them.
fn dot_qualname(qualname: &str) -> String {
    format!(".{}", qualname)
}

/// One member of a PEP 604 union, rendered the way CPython renders it in
/// `repr`: a built-in type name prints bare (`int`), an instance's class prints
/// as `module.Name`, and every other subject uses its own `repr`. `NoneType`
/// renders as `None`, which is how CPython spells the singleton in a union.
pub fn union_part(v: &Value) -> String {
    match v {
        Value::BuiltinType(name) if &**name == "NoneType" => "None".to_string(),
        Value::BuiltinType(name) => name.to_string(),
        Value::Builtin(b) if crate::interp::is_builtin_type_name(b.name) => b.name.to_string(),
        Value::Class(c) => format!("__main__.{}", c.name),
        Value::None => "None".to_string(),
        other => other.repr(),
    }
}

/// Whether CPython's `str.isprintable` accepts `c`.
///
/// A space is printable; every other `Zs`, and every `Cc`, `Cf`, `Cs`, `Co`,
/// `Cn`, `Zl` and `Zp`, is not. The table is generated from CPython's own
/// answers, so `isprintable` and the escaping in `quote_str` cannot disagree.
pub fn is_printable(c: char) -> bool {
    let cp = c as u32;
    let ranges = crate::unicode_ranges::NON_PRINTABLE;
    let idx = ranges.partition_point(|&(lo, _)| lo <= cp);
    if idx == 0 {
        return true;
    }
    let (_, hi) = ranges[idx - 1];
    cp > hi
}

pub fn quote_str(s: &str) -> String {
    // CPython picks the quote the string does not contain, preferring a single
    // quote and switching to a double one only when a single quote is present
    // and a double quote is not.
    let has_single = s.contains('\'');
    let has_double = s.contains('"');
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            // The four characters CPython gives a short escape to. Every other
            // non-printable one takes a hex escape.
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            // Non-printable characters are escaped by position, not by kind:
            // two hex digits up to U+00FF, four up to U+FFFF, eight above, which
            // is what keeps `repr` ASCII for a non-printable character while
            // leaving a printable one alone whatever its plane.
            c if !is_printable(c) => {
                let cp = c as u32;
                if cp <= 0xFF {
                    out.push_str(&format!("\\x{:02x}", cp));
                } else if cp <= 0xFFFF {
                    out.push_str(&format!("\\u{:04x}", cp));
                } else {
                    out.push_str(&format!("\\U{:08x}", cp));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

pub fn quote_bytes(bytes: &[u8]) -> String {
    // CPython uses single quotes unless the payload contains a single quote
    // and no double quote.
    let has_single = bytes.contains(&b'\'');
    let has_double = bytes.contains(&b'"');
    let quote = if has_single && !has_double {
        b'"'
    } else {
        b'\''
    };
    let mut out = String::with_capacity(bytes.len() + 3);
    out.push('b');
    out.push(quote as char);
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\t' => out.push_str("\\t"),
            b'\r' => out.push_str("\\r"),
            b if b == quote => {
                out.push('\\');
                out.push(b as char);
            }
            0x20..=0x7e => out.push(b as char),
            b => out.push_str(&format!("\\x{:02x}", b)),
        }
    }
    out.push(quote as char);
    out
}

/// CPython's `complex` repr: a bare `<imag>j` when the real part is positive
/// zero, otherwise `(<real><sign><imag>j)` with the imaginary sign folded in.
pub fn format_complex(re: f64, im: f64) -> String {
    // A `-0.0` real part is significant: `(-0-1j)` keeps the parentheses.
    if re == 0.0 && !re.is_sign_negative() {
        return format!("{}j", complex_part(im));
    }
    let sign = if im.is_sign_negative() { '-' } else { '+' };
    format!("({}{}{}j)", complex_part(re), sign, complex_part(im.abs()))
}

/// One component of a complex repr. CPython writes `3` rather than `3.0` for a
/// whole component, so the trailing `.0` of the float repr is dropped while a
/// scientific accumulation keeps its exponent untouched.
fn complex_part(x: f64) -> String {
    let text = format_float(x);
    match text.strip_suffix(".0") {
        Some(head) => head.to_string(),
        None => text,
    }
}

pub fn format_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    // CPython's reachable repr: plain decimal for 1e-4 <= |x| < 1e16,
    // scientific notation outside that window, always two exponent digits.
    let a = f.abs();
    if a != 0.0 && (a < 1e-4 || a >= 1e16) {
        let sci = format!("{:e}", f);
        let (mantissa, exponent) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
        let value: i32 = exponent.parse().unwrap_or(0);
        return format!(
            "{}e{}{:02}",
            mantissa,
            if value < 0 { '-' } else { '+' },
            value.abs()
        );
    }
    let mut s = format!("{}", f);
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

pub struct Env(pub Rc<RefCell<Scope>>);

pub struct Scope {
    pub vars: StrMap<Value>,
    /// Names in the order they were first bound. A class body needs this:
    /// `__set_name__` runs in definition order, not `HashMap` order.
    pub order: Vec<String>,
    pub parent: Option<Env>,
    /// Names declared global in this scope.
    pub global_names: Vec<String>,
    /// Names declared nonlocal in this scope.
    pub nonlocal_names: Vec<String>,
    /// Whether this scope is a class body.
    ///
    /// A class body is not a closure: a function defined in one does not see the
    /// class's own names, so `class A: x = 1; def f(self): return x` reads the
    /// module's `x`, not `A.x`. Tracking the distinction here is what lets a
    /// `def` skip the class scope when it captures its closure.
    pub is_class_scope: bool,
}

impl Clone for Env {
    fn clone(&self) -> Env {
        Env(Rc::clone(&self.0))
    }
}

impl Env {
    pub fn root() -> Env {
        Env(Rc::new(RefCell::new(Scope {
            vars: StrMap::default(),
            order: Vec::new(),
            parent: None,
            global_names: Vec::new(),
            nonlocal_names: Vec::new(),
            is_class_scope: false,
        })))
    }
    pub fn child(parent: &Env) -> Env {
        Env(Rc::new(RefCell::new(Scope {
            vars: StrMap::default(),
            order: Vec::new(),
            parent: Some(parent.clone()),
            global_names: Vec::new(),
            nonlocal_names: Vec::new(),
            is_class_scope: false,
        })))
    }
    /// A child scope that is a class body.
    pub fn class_child(parent: &Env) -> Env {
        let env = Env::child(parent);
        env.0.borrow_mut().is_class_scope = true;
        env
    }
    /// The scope a function defined here should close over.
    ///
    /// A `def` inside a class body closes over the scope enclosing the class, so
    /// the class's own names stay out of the method's reach.
    pub fn closure_parent(&self) -> Env {
        let parent = self.0.borrow().parent.clone();
        match parent {
            Some(outer) => {
                if self.0.borrow().is_class_scope {
                    outer
                } else {
                    self.clone()
                }
            }
            None => self.clone(),
        }
    }
    pub fn global_env(&self) -> Env {
        let mut cur = self.clone();
        loop {
            let next = {
                let scope = cur.0.borrow();
                scope.parent.clone()
            };
            match next {
                Some(p) => cur = p,
                None => return cur,
            }
        }
    }
    pub fn define(&self, name: &str, value: Value) {
        self.define_ordered(name, value);
    }
    /// Bind a name and remember its position when it is new.
    pub fn define_ordered(&self, name: &str, value: Value) {
        let mut scope = self.0.borrow_mut();
        if scope.vars.insert(name.to_string(), value).is_none() {
            scope.order.push(name.to_string());
        }
    }
    pub fn get(&self, name: &str) -> Option<Value> {
        // One borrow per scope instead of two: the hot path is a local read,
        // and the parent is only cloned when the name is not found here.
        let parent = {
            let scope = self.0.borrow();
            if let Some(v) = scope.vars.get(name) {
                return Some(v.clone());
            }
            scope.parent.clone()
        };
        parent.and_then(|p| p.get(name))
    }
    /// Declare that assignments to this name write the module globals.
    pub fn declare_global(&self, name: &str) {
        self.0.borrow_mut().global_names.push(name.to_string());
    }

    /// Declare that assignments to this name write an enclosing scope.
    pub fn declare_nonlocal(&self, name: &str) {
        self.0.borrow_mut().nonlocal_names.push(name.to_string());
    }

    /// Bind a name, honouring global and nonlocal declarations.
    ///
    /// Plain assignment always targets the current scope, which is what makes
    /// class bodies and function locals behave like Python's.
    pub fn set(&self, name: &str, value: Value) -> bool {
        // Most scopes declare neither `global` nor `nonlocal`; skip the two
        // vector scans and go straight to the local table.
        let (is_global, is_nonlocal) = {
            let s = self.0.borrow();
            if s.global_names.is_empty() && s.nonlocal_names.is_empty() {
                drop(s);
                self.set_local(name, value);
                return true;
            }
            (
                s.global_names.iter().any(|n| n == name),
                s.nonlocal_names.iter().any(|n| n == name),
            )
        };
        if is_global {
            self.global_env().set_local(name, value);
            return true;
        }
        if is_nonlocal {
            let mut cursor = self.0.borrow().parent.clone();
            while let Some(parent) = cursor {
                if parent.0.borrow().vars.contains_key(name) {
                    parent.set_local(name, value);
                    return true;
                }
                cursor = parent.0.borrow().parent.clone();
            }
        }
        self.set_local(name, value);
        true
    }
    /// Flatten the visible scope chain into a fresh root scope.
    ///
    /// Comprehension bodies are evaluated after the loops finish, so each
    /// iteration's bindings must be captured eagerly by value.
    pub fn snapshot(&self) -> Env {
        let mut chain = Vec::new();
        let mut cursor = Some(self.clone());
        while let Some(env) = cursor {
            chain.push(env.clone());
            cursor = env.0.borrow().parent.clone();
        }
        let flat = Env::root();
        for env in chain.iter().rev() {
            for (name, value) in env.0.borrow().vars.iter() {
                flat.0.borrow_mut().vars.insert(name.clone(), value.clone());
            }
        }
        flat
    }
    /// The visible bindings as a dictionary, which is what `globals()` and
    /// `vars()` report. Insertion order is first-bound order.
    pub fn to_dict(&self) -> Dict {
        let mut out = Dict::new();
        let mut chain = Vec::new();
        let mut cursor = Some(self.clone());
        while let Some(env) = cursor {
            chain.push(env.clone());
            cursor = env.0.borrow().parent.clone();
        }
        for env in chain.iter().rev() {
            let scope = env.0.borrow();
            for name in scope.order.iter() {
                if let Some(v) = scope.vars.get(name) {
                    out.insert(Value::str(name), v.clone());
                }
            }
        }
        out
    }
    pub fn set_local(&self, name: &str, value: Value) {
        let mut scope = self.0.borrow_mut();
        // Updating an existing binding is the common case in a loop; it must
        // not allocate a fresh key String just to replace the value.
        if let Some(slot) = scope.vars.get_mut(name) {
            *slot = value;
            return;
        }
        scope.vars.insert(name.to_string(), value);
        scope.order.push(name.to_string());
    }
}

#[derive(Clone, Debug)]
pub struct RangeIter {
    pub next: i64,
    pub stop: i64,
    pub step: i64,
}

impl RangeIter {
    pub fn new(start: i64, stop: i64, step: i64) -> RangeIter {
        RangeIter {
            next: start,
            stop,
            step,
        }
    }
}

impl Iterator for RangeIter {
    type Item = Value;
    fn next(&mut self) -> Option<Value> {
        if self.step > 0 {
            if self.next >= self.stop {
                return None;
            }
        } else if self.step < 0 {
            if self.next <= self.stop {
                return None;
            }
        } else {
            return None;
        }
        let v = self.next;
        self.next += self.step;
        Some(Value::Int(v))
    }
}

/// Read the dataclass field list recorded on `class`, inherited fields
/// included and in `__init__` order.
pub fn value_dataclass_fields(class: &Rc<Class>) -> Option<Vec<DcField>> {
    match class.attrs.borrow().get("__nyx_dataclass_fields__") {
        Some(Value::List(items)) => {
            let mut out = Vec::new();
            for item in items.borrow().iter() {
                let Value::Instance(f) = item else { continue };
                let f = f.borrow();
                let attrs = f.attrs.borrow();
                let name = match attrs.get_name("name") {
                    Some(Value::Str(n)) => n.to_string(),
                    _ => continue,
                };
                let default = match attrs.get_name("default") {
                    Some(Value::Builtin(b)) if b.name == "dataclasses.MISSING" => None,
                    Some(v) => Some(v.clone()),
                    None => None,
                };
                let factory = match attrs.get_name("default_factory") {
                    Some(Value::Builtin(b)) if b.name == "dataclasses.MISSING" => None,
                    Some(v) => Some(v.clone()),
                    None => None,
                };
                out.push(DcField {
                    name,
                    default,
                    factory,
                    init: !matches!(attrs.get_name("init"), Some(Value::Bool(false))),
                    repr: !matches!(attrs.get_name("repr"), Some(Value::Bool(false))),
                    compare: !matches!(attrs.get_name("compare"), Some(Value::Bool(false))),
                    kw_only: matches!(attrs.get_name("kw_only"), Some(Value::Bool(true))),
                });
            }
            Some(out)
        }
        _ => None,
    }
}
