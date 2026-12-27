/*
 * NYXO native runtime (embedded into every AOT translation unit).
 *
 * Compiled as part of the generated C program; every symbol is `static` so
 * the final executable is standalone.  Provides the representations used by
 * the typed SSA code generator:
 *   NxInt  - hybrid small/big arbitrary-precision integer (Python semantics)
 *   NxStr  - immutable UTF-8 byte string with explicit length
 *   NxList - typed growable array (runtime element kind)
 *   NxDict / NxSet - open-addressed hash containers keyed by NxV
 *   NxFile - buffered stdio wrapper
 *   NxV    - tagged generic value (dynamic fallbacks and hash keys)
 */

#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NX_NORETURN __attribute__((noreturn))
#define NX_UNUSED __attribute__((unused))
#define NX_INLINE inline
#define NX_NOINLINE __attribute__((noinline))
#define NX_LIKELY(x) __builtin_expect(!!(x), 1)
#define NX_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define NX_POPCNT64(x) ((int)__builtin_popcountll((unsigned long long)(x)))
#define NX_CLZ64(x) __builtin_clzll((unsigned long long)(x))
#define NX_CTZ64(x) __builtin_ctzll((unsigned long long)(x))
#else
#define NX_NORETURN
#define NX_UNUSED
#define NX_INLINE inline
#define NX_NOINLINE
#define NX_LIKELY(x) (x)
#define NX_UNLIKELY(x) (x)
#define NX_POPCNT64(x) nx_popcnt64_fallback((unsigned long long)(x))
#define NX_CLZ64(x) nx_clz64_fallback((unsigned long long)(x))
static int nx_popcnt64_fallback(unsigned long long x) { int n = 0; while (x) { x &= x - 1; n++; } return n; }
static int nx_clz64_fallback(unsigned long long x) { int n = 0; while (!(x & (1ULL << 63))) { x <<= 1; n++; } return n; }
static int nx_ctz64_fallback(unsigned long long x) { int n = 0; while (!(x & 1ULL)) { x >>= 1; n++; } return n; }
#define NX_CTZ64(x) nx_ctz64_fallback((unsigned long long)(x))
#endif

#if defined(__SIZEOF_INT128__)
typedef __int128 nx_i128;
typedef unsigned __int128 nx_u128;
#define NX_HAVE_I128 1
#else
#define NX_HAVE_I128 0
#endif

static NX_NORETURN void nx_panic(const char* msg);
static NX_NORETURN void nx_panic(const char* msg) {
  fprintf(stderr, "NYXO runtime error: %s\n", msg);
  exit(1);
}

/* ------------------------------------------------------------------ */
/* Bump allocator (short-lived native process; values are immutable)   */
/* ------------------------------------------------------------------ */

typedef struct NxArena {
  struct NxArena* next;
  size_t used;
  size_t cap;
  unsigned char* base;
} NxArena;

static NxArena* nx_arena_cur = NULL;

static void* nx_alloc(size_t n) {
  n = (n + 15u) & ~(size_t)15u;
  if (n == 0) n = 16;
  if (!nx_arena_cur || nx_arena_cur->used + n > nx_arena_cur->cap) {
    size_t cap = n > (1u << 20) ? n : (1u << 20);
    NxArena* a = (NxArena*)malloc(sizeof(NxArena) + cap);
    if (!a) nx_panic("out of memory");
    a->next = nx_arena_cur;
    a->base = (unsigned char*)(a + 1);
    a->used = 0;
    a->cap = cap;
    nx_arena_cur = a;
  }
  void* p = nx_arena_cur->base + nx_arena_cur->used;
  nx_arena_cur->used += n;
  return p;
}

static void* nx_alloc0(size_t n) {
  void* p = nx_alloc(n);
  memset(p, 0, n);
  return p;
}

/* ------------------------------------------------------------------ */
/* Forward declarations of heap object types                           */
/* ------------------------------------------------------------------ */

typedef struct NxBig { int32_t sign; uint32_t len; uint32_t* d; } NxBig;
typedef struct NxInt { int64_t v; NxBig* big; } NxInt;
typedef struct NxStr { char* data; int64_t len; } NxStr;
typedef struct NxList NxList;
typedef struct NxDict NxDict;
typedef struct NxSet NxSet;
typedef struct NxFile NxFile;

typedef enum {
  VK_NONE = 0, VK_BOOL, VK_INT, VK_FLOAT, VK_STR,
  VK_LIST, VK_DICT, VK_SET, VK_OBJ, VK_FILE
} NxVKind;

typedef struct NxV {
  int32_t kind;
  union {
    int64_t b;
    NxInt i;
    double f;
    NxStr* s;
    NxList* l;
    NxDict* d;
    NxSet* st;
    void* p;
    NxFile* fp;
  } u;
} NxV;

enum { LX_I64 = 1, LX_BIG = 2, LX_F64 = 3, LX_BOOL = 4, LX_PTR = 5, LX_V = 6, LX_I8 = 7 };

struct NxList {
  int32_t kind;
  int64_t len;
  int64_t cap;
  void* data;
};

typedef struct NxDictEntry {
  uint64_t hash;
  uint8_t state; /* 0 empty, 1 used, 2 tombstone */
  NxV key;
  NxV val;
} NxDictEntry;

struct NxDict {
  NxDictEntry* e;
  int64_t cap;
  int64_t len;
  int64_t used;
};

typedef struct NxSetEntry { uint64_t hash; NxV key; } NxSetEntry;
struct NxSet { NxSetEntry* e; int64_t cap; int64_t len; int64_t used; };

struct NxFile { FILE* fp; };

/* ------------------------------------------------------------------ */
/* Arbitrary-precision integers                                        */
/* ------------------------------------------------------------------ */

static NxBig* big_alloc(uint32_t len) {
  NxBig* b = (NxBig*)nx_alloc(sizeof(NxBig));
  b->sign = 0;
  b->len = len;
  b->d = len ? (uint32_t*)nx_alloc0((size_t)len * sizeof(uint32_t)) : NULL;
  return b;
}

static NxBig* big_norm(NxBig* b) {
  while (b->len > 0 && b->d[b->len - 1] == 0) b->len--;
  if (b->len == 0) b->sign = 0;
  return b;
}

static int big_cmp_mag(const uint32_t* a, uint32_t al, const uint32_t* b, uint32_t bl) {
  if (al != bl) return al < bl ? -1 : 1;
  for (uint32_t i = al; i-- > 0;) {
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return 0;
}

static NxBig* big_from_u64(int32_t sign, uint64_t u) {
  NxBig* b = big_alloc(2);
  if (u == 0) { b->len = 0; b->sign = 0; return b; }
  b->d[0] = (uint32_t)u;
  b->d[1] = (uint32_t)(u >> 32);
  b->len = b->d[1] ? 2 : 1;
  b->sign = sign;
  return b;
}

static NxBig* big_from_i64(int64_t x) {
  if (x == 0) return big_alloc(0);
  if (x > 0) return big_from_u64(1, (uint64_t)x);
  uint64_t mag = (uint64_t)(-(x + 1)) + 1u;
  return big_from_u64(-1, mag);
}

static NxInt nx_int_from_i64(int64_t x) {
  NxInt r; r.v = x; r.big = NULL; return r;
}

static NxInt nx_int_from_big(NxBig* b) {
  big_norm(b);
  if (b->len == 0) { NxInt z = {0, NULL}; return z; }
  if (b->len <= 2) {
    uint64_t m = (uint64_t)b->d[0] | (b->len > 1 ? ((uint64_t)b->d[1] << 32) : 0);
    if (b->sign > 0 && m <= (uint64_t)INT64_MAX) {
      NxInt r; r.v = (int64_t)m; r.big = NULL; return r;
    }
    if (b->sign < 0 && m <= (uint64_t)INT64_MAX + 1u) {
      NxInt r;
      r.v = (m == (uint64_t)INT64_MAX + 1u) ? INT64_MIN : -(int64_t)m;
      r.big = NULL;
      return r;
    }
  }
  NxInt r; r.v = 0; r.big = b; return r;
}

static NxBig* nx_int_as_big(NxInt a) {
  return a.big ? a.big : big_from_i64(a.v);
}

/* Magnitude addition: result sign passed in (0 only for zero). */
static NxBig* big_add_mag(NxBig* a, NxBig* b, int32_t sign) {
  uint32_t n = a->len > b->len ? a->len : b->len;
  NxBig* r = big_alloc(n + 1);
  uint64_t carry = 0;
  for (uint32_t i = 0; i < n; i++) {
    uint64_t s = carry + (i < a->len ? a->d[i] : 0u) + (i < b->len ? b->d[i] : 0u);
    r->d[i] = (uint32_t)s;
    carry = s >> 32;
  }
  r->d[n] = (uint32_t)carry;
  r->len = n + (carry ? 1u : 0u);
  r->sign = r->len ? sign : 0;
  return big_norm(r);
}

/* Magnitude subtraction |a| - |b|, requires |a| >= |b|. */
static NxBig* big_sub_mag(NxBig* a, NxBig* b, int32_t sign) {
  NxBig* r = big_alloc(a->len);
  uint64_t borrow = 0;
  for (uint32_t i = 0; i < a->len; i++) {
    uint64_t sub = (i < b->len ? (uint64_t)b->d[i] : 0u) + borrow;
    uint64_t cur = (uint64_t)a->d[i];
    if (cur < sub) { r->d[i] = (uint32_t)(((1ULL << 32) + cur) - sub); borrow = 1; }
    else { r->d[i] = (uint32_t)(cur - sub); borrow = 0; }
  }
  r->len = a->len;
  r->sign = sign;
  return big_norm(r);
}

static NxBig* big_add_signed(NxBig* a, NxBig* b) {
  if (a->sign == 0) return b;
  if (b->sign == 0) return a;
  if (a->sign == b->sign) return big_add_mag(a, b, a->sign);
  int c = big_cmp_mag(a->d, a->len, b->d, b->len);
  if (c == 0) return big_alloc(0);
  if (c > 0) return big_sub_mag(a, b, a->sign);
  return big_sub_mag(b, a, b->sign);
}

static NxBig* big_neg_b(NxBig* a) {
  NxBig* r = big_alloc(a->len);
  if (a->len) memcpy(r->d, a->d, (size_t)a->len * sizeof(uint32_t));
  r->len = a->len;
  r->sign = -a->sign;
  return r;
}

static NxBig* big_mul_mag(NxBig* a, NxBig* b) {
  if (a->len == 0 || b->len == 0) return big_alloc(0);
  NxBig* r = big_alloc(a->len + b->len);
  for (uint32_t i = 0; i < a->len; i++) {
    uint64_t ai = a->d[i];
    uint64_t carry = 0;
    for (uint32_t j = 0; j < b->len; j++) {
      uint64_t cur = (uint64_t)r->d[i + j] + ai * (uint64_t)b->d[j] + carry;
      r->d[i + j] = (uint32_t)cur;
      carry = cur >> 32;
    }
    uint32_t k = i + b->len;
    while (carry) {
      uint64_t cur = (uint64_t)r->d[k] + carry;
      r->d[k] = (uint32_t)cur;
      carry = cur >> 32;
      k++;
    }
  }
  r->len = a->len + b->len;
  return big_norm(r);
}

static NxBig* big_mul_signed(NxBig* a, NxBig* b) {
  NxBig* r = big_mul_mag(a, b);
  if (r->len) r->sign = a->sign * b->sign;
  return r;
}

static NxBig* big_mul_add_small_abs(NxBig* a, uint32_t mul, uint32_t add) {
  NxBig* r = big_alloc(a->len + 2);
  uint64_t carry = add;
  for (uint32_t i = 0; i < a->len; i++) {
    uint64_t cur = (uint64_t)a->d[i] * (uint64_t)mul + carry;
    r->d[i] = (uint32_t)cur;
    carry = cur >> 32;
  }
  uint32_t k = a->len;
  while (carry) { r->d[k++] = (uint32_t)carry; carry >>= 32; }
  r->len = k;
  r->sign = k ? 1 : 0;
  return big_norm(r);
}

/* Binary long division on magnitudes. */
static void big_divmod_mag(NxBig* a, NxBig* b, NxBig** qo, NxBig** ro) {
  if (b->len == 0) nx_panic("integer division by zero");
  if (big_cmp_mag(a->d, a->len, b->d, b->len) < 0) {
    NxBig* q = big_alloc(0);
    NxBig* r = big_alloc(a->len);
    if (a->len) memcpy(r->d, a->d, (size_t)a->len * sizeof(uint32_t));
    r->len = a->len;
    big_norm(r);
    if (r->len) r->sign = 1;
    *qo = q; *ro = r;
    return;
  }
  NxBig* q = big_alloc(a->len);
  NxBig* r = big_alloc(a->len + 1);
  uint32_t rl = 0;
  for (int64_t bit = (int64_t)a->len * 32 - 1; bit >= 0; bit--) {
    uint32_t carry = 0;
    for (uint32_t i = 0; i < rl; i++) {
      uint32_t nc = r->d[i] >> 31;
      r->d[i] = (r->d[i] << 1) | carry;
      carry = nc;
    }
    if (carry) r->d[rl++] = carry;
    uint32_t bbit = (a->d[(uint32_t)bit / 32] >> ((uint32_t)bit % 32)) & 1u;
    if (rl == 0) { if (bbit) { r->d[0] = bbit; rl = 1; } }
    else r->d[0] |= bbit;
    if (rl > b->len || (rl == b->len && big_cmp_mag(r->d, rl, b->d, b->len) >= 0)) {
      uint64_t borrow = 0;
      for (uint32_t i = 0; i < rl; i++) {
        uint64_t sub = (i < b->len ? (uint64_t)b->d[i] : 0u) + borrow;
        uint64_t cur = (uint64_t)r->d[i];
        if (cur < sub) { r->d[i] = (uint32_t)(((1ULL << 32) + cur) - sub); borrow = 1; }
        else { r->d[i] = (uint32_t)(cur - sub); borrow = 0; }
      }
      while (rl > 0 && r->d[rl - 1] == 0) rl--;
      q->d[(uint32_t)bit / 32] |= 1u << ((uint32_t)bit % 32);
    }
  }
  r->len = rl;
  r->sign = rl ? 1 : 0;
  big_norm(r);
  big_norm(q);
  if (q->len) q->sign = 1;
  *qo = q; *ro = r;
}

static NxBig* big_shl_abs(NxBig* a, uint64_t sh) {
  if (a->len == 0 || sh == 0) {
    NxBig* r = big_alloc(a->len);
    if (a->len) memcpy(r->d, a->d, (size_t)a->len * sizeof(uint32_t));
    r->len = a->len;
    return r;
  }
  if (sh > (1u << 26)) nx_panic("shift count too large");
  uint64_t limb_sh = sh / 32;
  uint32_t bit_sh = (uint32_t)(sh % 32);
  uint32_t n = a->len + (uint32_t)limb_sh + 1;
  NxBig* r = big_alloc(n);
  uint64_t carry = 0;
  for (uint32_t i = 0; i < a->len; i++) {
    uint64_t cur = ((uint64_t)a->d[i] << bit_sh) | carry;
    r->d[i + (uint32_t)limb_sh] = (uint32_t)cur;
    carry = cur >> 32;
  }
  r->d[a->len + (uint32_t)limb_sh] = (uint32_t)carry;
  r->len = n;
  return big_norm(r);
}

/* Magnitude right shift; round_up implements ceil for negative floor shifts. */
static NxBig* big_shr_abs(NxBig* a, uint64_t sh, int round_up) {
  if (a->len == 0) return big_alloc(0);
  uint64_t total_bits = (uint64_t)a->len * 32;
  if (sh >= total_bits) {
    if (round_up) return big_from_u64(1, 1);
    return big_alloc(0);
  }
  uint64_t limb_sh = sh / 32;
  uint32_t bit_sh = (uint32_t)(sh % 32);
  if (limb_sh >= a->len) {
    if (round_up) return big_from_u64(1, 1);
    return big_alloc(0);
  }
  uint32_t n = a->len - (uint32_t)limb_sh;
  NxBig* r = big_alloc(n);
  for (uint32_t i = 0; i < n; i++) {
    uint64_t lo = (uint64_t)a->d[i + (uint32_t)limb_sh] >> bit_sh;
    uint64_t hi = (bit_sh && (i + (uint32_t)limb_sh + 1) < a->len)
        ? ((uint64_t)a->d[i + (uint32_t)limb_sh + 1] << (32 - bit_sh)) : 0;
    r->d[i] = (uint32_t)(lo | hi);
  }
  r->len = n;
  big_norm(r);
  if (round_up) {
    int dropped = 0;
    for (uint32_t i = 0; i < (uint32_t)limb_sh && !dropped; i++) if (a->d[i]) dropped = 1;
    if (bit_sh && (a->d[(uint32_t)limb_sh] & ((1u << bit_sh) - 1u))) dropped = 1;
    if (dropped) {
      NxBig* one = big_from_u64(1, 1);
      r = big_add_mag(r, one, 1);
    }
  }
  if (r->len) r->sign = 1;
  return r;
}

/* Scratch buffer size for decimal conversion; larger values allocate. */
static char* nx_int_to_cstr(NxInt a) {
  if (a.big == NULL) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)a.v);
    char* out = (char*)nx_alloc((size_t)n + 1);
    memcpy(out, tmp, (size_t)n + 1);
    return out;
  }
  NxBig* b = a.big;
  uint32_t cap = b->len * 2 + 8;
  uint32_t* tmp = (uint32_t*)nx_alloc((size_t)cap * sizeof(uint32_t));
  uint32_t n = b->len;
  memcpy(tmp, b->d, (size_t)n * sizeof(uint32_t));
  uint32_t nchunks = 0;
  uint32_t chunk_cap = b->len * 2 + 8;
  uint32_t* chunks = (uint32_t*)nx_alloc((size_t)chunk_cap * sizeof(uint32_t));
  while (n > 0) {
    uint64_t rem = 0;
    for (uint32_t i = n; i-- > 0;) {
      uint64_t cur = (rem << 32) | tmp[i];
      tmp[i] = (uint32_t)(cur / 1000000000ULL);
      rem = cur % 1000000000ULL;
    }
    while (n > 0 && tmp[n - 1] == 0) n--;
    if (nchunks >= chunk_cap) {
      uint32_t ncap = chunk_cap * 2;
      uint32_t* nc = (uint32_t*)nx_alloc((size_t)ncap * sizeof(uint32_t));
      memcpy(nc, chunks, (size_t)nchunks * sizeof(uint32_t));
      chunks = nc; chunk_cap = ncap;
    }
    chunks[nchunks++] = (uint32_t)rem;
  }
  char* out = (char*)nx_alloc((size_t)nchunks * 9 + 4);
  char* p = out;
  if (b->sign < 0) *p++ = '-';
  if (nchunks == 0) { *p++ = '0'; }
  else {
    p += snprintf(p, 16, "%u", chunks[nchunks - 1]);
    for (uint32_t i = nchunks - 1; i-- > 0;) {
      p += snprintf(p, 16, "%09u", chunks[i]);
    }
  }
  *p = 0;
  return out;
}

static NxInt nx_int_from_dec(const char* s) {
  int32_t sign = 1;
  while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
  if (*s == '-') { sign = -1; s++; }
  else if (*s == '+') s++;
  NxBig* acc = big_alloc(0);
  acc->sign = 0;
  while (*s >= '0' && *s <= '9') {
    uint32_t chunk = 0, mul = 1;
    int digits = 0;
    while (digits < 9 && *s >= '0' && *s <= '9') {
      chunk = chunk * 10 + (uint32_t)(*s - '0');
      mul *= 10;
      s++; digits++;
    }
    acc = big_mul_add_small_abs(acc, mul, chunk);
  }
  if (acc->len) acc->sign = sign;
  return nx_int_from_big(acc);
}

static int64_t nx_int_to_i64(NxInt a) {
  if (a.big == NULL) return a.v;
  NxBig* b = a.big;
  uint64_t mag = 0;
  if (b->len > 0) mag = b->d[0];
  if (b->len > 1) mag |= (uint64_t)b->d[1] << 32;
  if (b->sign < 0) return (int64_t)(0ULL - mag);
  return (int64_t)mag;
}

static double nx_int_to_f64(NxInt a) {
  if (a.big == NULL) return (double)a.v;
  NxBig* b = a.big;
  double r = 0.0;
  for (uint32_t i = b->len; i-- > 0;) r = r * 4294967296.0 + (double)b->d[i];
  return b->sign < 0 ? -r : r;
}

static NxInt nx_int_from_f64(double x) {
  if (isnan(x) || isinf(x)) nx_panic("cannot convert non-finite float to int");
  double t = trunc(x);
  if (t >= -9223372036854775808.0 && t < 9223372036854775808.0) {
    return nx_int_from_i64((int64_t)t);
  }
  uint64_t bits;
  memcpy(&bits, &t, sizeof(bits));
  int32_t sign = (bits >> 63) ? -1 : 1;
  int32_t exp = (int32_t)((bits >> 52) & 0x7ffu) - 1023;
  uint64_t mant = (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52);
  int32_t shift = exp - 52;
  NxBig* b = big_from_u64(sign, mant);
  if (shift > 0) {
    NxBig* r = big_shl_abs(b, (uint64_t)shift);
    if (r->len) r->sign = sign;
    return nx_int_from_big(r);
  } else if (shift < 0) {
    NxBig* r = big_shr_abs(b, (uint64_t)(-shift), 0);
    if (r->len) r->sign = sign;
    return nx_int_from_big(r);
  }
  return nx_int_from_big(b);
}

static NxInt nx_int_from_i128(nx_i128 x) {
#if NX_HAVE_I128
  if (x >= (nx_i128)INT64_MIN && x <= (nx_i128)INT64_MAX) {
    return nx_int_from_i64((int64_t)x);
  }
  int32_t sign = x < 0 ? -1 : 1;
  nx_u128 mag = x < 0 ? (nx_u128)(-(x + 1)) + 1u : (nx_u128)x;
  NxBig* b = big_alloc(4);
  for (int i = 0; i < 4; i++) { b->d[i] = (uint32_t)mag; mag >>= 32; }
  b->len = 4;
  b->sign = sign;
  return nx_int_from_big(b);
#else
  (void)x;
  nx_panic("128-bit integers unavailable");
  NxInt z = {0, NULL}; return z;
#endif
}

static NxInt nx_int_add_slow(NxInt a, NxInt b) {
  NxBig* r = big_add_signed(nx_int_as_big(a), nx_int_as_big(b));
  return nx_int_from_big(r);
}

static NxInt nx_int_sub_slow(NxInt a, NxInt b) {
  NxBig* bb = nx_int_as_big(b);
  NxBig* r = big_add_signed(nx_int_as_big(a), big_neg_b(bb));
  return nx_int_from_big(r);
}

static NxInt nx_int_mul_slow(NxInt a, NxInt b) {
  NxBig* r = big_mul_signed(nx_int_as_big(a), nx_int_as_big(b));
  return nx_int_from_big(r);
}

static int nx_int_cmp_slow(NxInt a, NxInt b) {
  NxBig* ba = nx_int_as_big(a);
  NxBig* bb = nx_int_as_big(b);
  if (ba->sign != bb->sign) return ba->sign < bb->sign ? -1 : 1;
  if (ba->sign == 0) return 0;
  int c = big_cmp_mag(ba->d, ba->len, bb->d, bb->len);
  return ba->sign > 0 ? c : -c;
}

/* Keep the overwhelmingly common i64 fast path at the call site.  The
 * BigInt implementations stay out of line, so generated code only grows by a
 * few instructions per arithmetic op instead of duplicating limb loops. */
#if defined(__clang__) || defined(__GNUC__)
#define NX_FORCEINLINE __attribute__((always_inline)) inline
#else
#define NX_FORCEINLINE inline
#endif

static NX_FORCEINLINE NxInt nx_int_add(NxInt a, NxInt b) {
  if (NX_LIKELY(a.big == NULL && b.big == NULL)) {
    int64_t r;
    if (NX_LIKELY(!__builtin_add_overflow(a.v, b.v, &r))) return nx_int_from_i64(r);
  }
  return nx_int_add_slow(a, b);
}

static NX_FORCEINLINE NxInt nx_int_sub(NxInt a, NxInt b) {
  if (NX_LIKELY(a.big == NULL && b.big == NULL)) {
    int64_t r;
    if (NX_LIKELY(!__builtin_sub_overflow(a.v, b.v, &r))) return nx_int_from_i64(r);
  }
  return nx_int_sub_slow(a, b);
}

static NX_FORCEINLINE NxInt nx_int_mul(NxInt a, NxInt b) {
  if (NX_LIKELY(a.big == NULL && b.big == NULL)) {
    int64_t r;
    if (NX_LIKELY(!__builtin_mul_overflow(a.v, b.v, &r))) return nx_int_from_i64(r);
  }
  return nx_int_mul_slow(a, b);
}

static NX_FORCEINLINE int nx_int_cmp(NxInt a, NxInt b) {
  if (NX_LIKELY(a.big == NULL && b.big == NULL))
    return a.v < b.v ? -1 : (a.v > b.v ? 1 : 0);
  return nx_int_cmp_slow(a, b);
}

static int nx_int_truthy(NxInt a) {
  if (a.big == NULL) return a.v != 0;
  return a.big->len != 0;
}

static int nx_int_is_zero(NxInt a) { return !nx_int_truthy(a); }

static NxInt nx_int_neg(NxInt a) {
  if (a.big == NULL && a.v != INT64_MIN) return nx_int_from_i64(-a.v);
  NxBig* b = nx_int_as_big(a);
  return nx_int_from_big(big_neg_b(b));
}

static NxInt nx_int_abs(NxInt a) {
  if (nx_int_cmp(a, nx_int_from_i64(0)) < 0) return nx_int_neg(a);
  return a;
}

static void nx_int_divmod(NxInt a, NxInt b, NxInt* qo, NxInt* ro) {
  if (b.big == NULL && b.v == 0) nx_panic("integer division by zero");
  if (a.big == NULL && b.big == NULL) {
    if (a.v == INT64_MIN && b.v == -1) {
      NxBig* q = big_from_u64(1, (uint64_t)INT64_MAX + 1u);
      *qo = nx_int_from_big(q);
      *ro = nx_int_from_i64(0);
      return;
    }
    int64_t q = a.v / b.v;
    int64_t r = a.v % b.v;
    if (r != 0 && ((r < 0) != (b.v < 0))) { q -= 1; r += b.v; }
    *qo = nx_int_from_i64(q);
    *ro = nx_int_from_i64(r);
    return;
  }
  NxBig* ba = nx_int_as_big(a);
  NxBig* bb = nx_int_as_big(b);
  if (bb->len == 0) nx_panic("integer division by zero");
  NxBig *qm, *rm;
  big_divmod_mag(ba, bb, &qm, &rm);
  int32_t sa = ba->sign;
  int32_t sb = bb->sign;
  NxBig* qres;
  NxBig* rres;
  if (rm->len == 0) {
    if (qm->len) qm->sign = sa * sb;
    qres = qm;
    rres = big_alloc(0);
  } else if (sa == sb) {
    if (qm->len) qm->sign = 1;
    qres = qm;
    rm->sign = sa;
    rres = rm;
  } else {
    NxBig* one = big_from_u64(1, 1);
    NxBig* q1 = big_add_mag(qm, one, 1);
    if (q1->len) q1->sign = -1;
    qres = q1;
    NxBig* babs = big_alloc(bb->len);
    if (bb->len) memcpy(babs->d, bb->d, (size_t)bb->len * sizeof(uint32_t));
    babs->len = bb->len;
    big_norm(babs);
    if (babs->len) babs->sign = 1;
    rres = big_sub_mag(babs, rm, sb);
  }
  *qo = nx_int_from_big(qres);
  *ro = nx_int_from_big(rres);
}

static NxInt nx_int_floordiv(NxInt a, NxInt b) {
  NxInt q, r;
  nx_int_divmod(a, b, &q, &r);
  return q;
}

static NxInt nx_int_mod(NxInt a, NxInt b) {
  NxInt q, r;
  nx_int_divmod(a, b, &q, &r);
  return r;
}

static NxInt nx_int_pow(NxInt a, NxInt b) {
  if (b.big != NULL || b.v < 0) nx_panic("negative or huge exponent not supported");
  uint64_t e = (uint64_t)b.v;
  if (e > 1000000ULL) nx_panic("exponent too large");
  NxInt result = nx_int_from_i64(1);
  NxInt base = a;
  while (e) {
    if (e & 1ULL) result = nx_int_mul(result, base);
    e >>= 1;
    if (e) base = nx_int_mul(base, base);
  }
  return result;
}

static void big_to_twos(NxBig* mag, uint32_t w, uint32_t* out) {
  for (uint32_t i = 0; i < w; i++) out[i] = 0;
  if (mag) {
    for (uint32_t i = 0; i < mag->len && i < w; i++) out[i] = mag->d[i];
    if (mag->sign < 0) {
      uint64_t carry = 1;
      for (uint32_t i = 0; i < w; i++) {
        uint64_t v = (uint64_t)(~out[i]) + carry;
        out[i] = (uint32_t)v;
        carry = v >> 32;
      }
    }
  }
}

static NxBig* big_from_twos(uint32_t* limbs, uint32_t w) {
  int neg = (int)((limbs[w - 1] >> 31) & 1u);
  NxBig* r = big_alloc(w);
  if (!neg) {
    memcpy(r->d, limbs, (size_t)w * sizeof(uint32_t));
    r->len = w;
    big_norm(r);
    if (r->len) r->sign = 1;
    return r;
  }
  uint64_t carry = 1;
  for (uint32_t i = 0; i < w; i++) {
    uint64_t v = (uint64_t)(~limbs[i]) + carry;
    r->d[i] = (uint32_t)v;
    carry = v >> 32;
  }
  r->len = w;
  big_norm(r);
  if (r->len) r->sign = -1;
  return r;
}

static NxInt nx_int_bitop(NxInt a, NxInt b, int op) {
  if (a.big == NULL && b.big == NULL) {
    uint64_t ua = (uint64_t)a.v, ub = (uint64_t)b.v, ur;
    if (op == 0) ur = ua & ub;
    else if (op == 1) ur = ua | ub;
    else ur = ua ^ ub;
    return nx_int_from_i64((int64_t)ur);
  }
  NxBig* ba = nx_int_as_big(a);
  NxBig* bb = nx_int_as_big(b);
  uint32_t w = (ba->len > bb->len ? ba->len : bb->len) + 1;
  uint32_t* la = (uint32_t*)nx_alloc((size_t)w * sizeof(uint32_t));
  uint32_t* lb = (uint32_t*)nx_alloc((size_t)w * sizeof(uint32_t));
  uint32_t* lr = (uint32_t*)nx_alloc((size_t)w * sizeof(uint32_t));
  big_to_twos(ba, w, la);
  big_to_twos(bb, w, lb);
  for (uint32_t i = 0; i < w; i++) {
    lr[i] = op == 0 ? (la[i] & lb[i]) : (op == 1 ? (la[i] | lb[i]) : (la[i] ^ lb[i]));
  }
  return nx_int_from_big(big_from_twos(lr, w));
}

static NxInt nx_int_and(NxInt a, NxInt b) { return nx_int_bitop(a, b, 0); }
static NxInt nx_int_or(NxInt a, NxInt b) { return nx_int_bitop(a, b, 1); }
static NxInt nx_int_xor(NxInt a, NxInt b) { return nx_int_bitop(a, b, 2); }

static NxInt nx_int_invert(NxInt a) {
  if (a.big == NULL) return nx_int_from_i64((int64_t)(~((uint64_t)a.v)));
  return nx_int_sub(nx_int_neg(a), nx_int_from_i64(1));
}

static NxInt nx_int_shl(NxInt a, NxInt b) {
  if (b.big != NULL || b.v < 0) nx_panic("negative shift count");
  uint64_t sh = (uint64_t)b.v;
  if (a.big == NULL) {
    if (a.v == 0 || sh == 0) return a;
    if (sh < 63 && a.v > 0 && (((uint64_t)a.v) >> (63 - sh)) == 0) {
      return nx_int_from_i64((int64_t)((uint64_t)a.v << sh));
    }
  }
  NxBig* ba = nx_int_as_big(a);
  if (ba->len == 0) return nx_int_from_i64(0);
  NxBig* r = big_shl_abs(ba, sh);
  if (r->len) r->sign = ba->sign;
  return nx_int_from_big(r);
}

static NxInt nx_int_shr(NxInt a, NxInt b) {
  if (b.big != NULL || b.v < 0) nx_panic("negative shift count");
  uint64_t sh = (uint64_t)b.v;
  if (a.big == NULL) {
    if (sh == 0) return a;
    if (sh >= 64) return nx_int_from_i64(a.v < 0 ? -1 : 0);
    if (a.v >= 0) return nx_int_from_i64((int64_t)(((uint64_t)a.v) >> sh));
    uint64_t mag = ((uint64_t)(-(a.v + 1))) + 1u;
    uint64_t q = mag >> sh;
    if ((mag & ((1ULL << sh) - 1ULL)) != 0) q += 1;
    if (q == (uint64_t)INT64_MAX + 1u) return nx_int_from_i64(INT64_MIN);
    return nx_int_from_i64(-(int64_t)q);
  }
  NxBig* r;
  if (a.big->sign > 0) {
    r = big_shr_abs(a.big, sh, 0);
    if (r->len) r->sign = 1;
  } else {
    r = big_shr_abs(a.big, sh, 1);
    if (r->len) r->sign = -1;
  }
  return nx_int_from_big(r);
}

static NxInt nx_big_mask(uint32_t bits) {
  uint32_t full = bits / 32;
  uint32_t rem = bits % 32;
  uint32_t len = full + (rem ? 1u : 0u);
  NxBig* b = big_alloc(len);
  for (uint32_t i = 0; i < full; i++) b->d[i] = 0xFFFFFFFFu;
  if (rem) b->d[full] = (1u << rem) - 1u;
  b->len = len;
  b->sign = len ? 1 : 0;
  return nx_int_from_big(b);
}

/* Low-bit fixed-limb helpers for modular arithmetic modulo 2^bits.  Operands
 * are converted to two's-complement 64-bit limbs, truncated to the needed
 * limb count, and the result is masked and converted back into NxBig. */
#if NX_HAVE_I128
static NX_INLINE void nx_low_u64(NxInt a, uint64_t* w, uint32_t n) {
  uint32_t i;
  if (a.big == NULL) {
    uint64_t m = a.v < 0 ? (uint64_t)(-(a.v + 1)) + 1u : (uint64_t)a.v;
    w[0] = a.v < 0 ? (0ULL - m) : m;
    uint64_t pad = a.v < 0 ? ~0ULL : 0ULL;
    for (i = 1; i < n; i++) w[i] = pad;
    return;
  }
  NxBig* b = a.big;
  uint32_t bl = b->len;
  for (i = 0; i < n; i++) {
    uint32_t lo = (2u * i < bl) ? b->d[2u * i] : 0u;
    uint32_t hi = (2u * i + 1u < bl) ? b->d[2u * i + 1u] : 0u;
    w[i] = (uint64_t)lo | ((uint64_t)hi << 32);
  }
  if (b->sign < 0) {
    uint64_t carry = 1;
    for (i = 0; i < n; i++) {
      uint64_t t = ~w[i] + carry;
      w[i] = t;
      carry = (t < carry) ? 1u : 0u;
    }
  }
}

static NxBig* nx_big_from_low64(const uint64_t* w, uint32_t n, uint32_t bits) {
  uint32_t topbits = bits - (n - 1u) * 64u;
  uint64_t topmask = (topbits >= 64u) ? ~0ULL : ((1ULL << topbits) - 1ULL);
  uint64_t lastw = w[n - 1u] & topmask;
  uint32_t words = n;
  while (words > 1u && lastw == 0) {
    words--;
    lastw = w[words - 1u];
  }
  if (words == 1u && lastw == 0) return big_alloc(0);
  uint32_t hi_top = (uint32_t)(lastw >> 32);
  uint32_t nl = words * 2u - (hi_top == 0 ? 1u : 0u);
  NxBig* r = big_alloc(nl);
  for (uint32_t i = 0; i + 1u < words; i++) {
    r->d[2u * i] = (uint32_t)w[i];
    r->d[2u * i + 1u] = (uint32_t)(w[i] >> 32);
  }
  r->d[2u * (words - 1u)] = (uint32_t)lastw;
  if (hi_top != 0) r->d[2u * (words - 1u) + 1u] = hi_top;
  r->len = nl;
  r->sign = 1;
  return r;
}

static NX_INLINE void nx_mul_low64(const uint64_t* x, const uint64_t* y, uint32_t n, uint64_t* z) {
  for (uint32_t i = 0; i < n; i++) z[i] = 0;
  for (uint32_t i = 0; i < n; i++) {
    nx_u128 carry = 0;
    uint64_t xi = x[i];
    for (uint32_t j = 0; i + j < n; j++) {
      nx_u128 cur = (nx_u128)xi * y[j] + z[i + j] + carry;
      z[i + j] = (uint64_t)cur;
      carry = cur >> 64;
    }
  }
}

static NX_INLINE void nx_add_low64(const uint64_t* x, const uint64_t* y, uint32_t n, uint64_t* z) {
  uint64_t carry = 0;
  for (uint32_t i = 0; i < n; i++) {
    nx_u128 cur = (nx_u128)x[i] + y[i] + carry;
    z[i] = (uint64_t)cur;
    carry = (uint64_t)(cur >> 64);
  }
}
#endif

static NX_INLINE NxInt nx_big_mullo(NxInt a, NxInt b, uint32_t bits) {
#if NX_HAVE_I128
  if (bits <= 256u) {
    uint32_t n = (bits + 63u) / 64u;
    uint64_t x[4], y[4], z[4];
    nx_low_u64(a, x, n);
    nx_low_u64(b, y, n);
    nx_mul_low64(x, y, n, z);
    return nx_int_from_big(nx_big_from_low64(z, n, bits));
  }
#endif
  return nx_int_and(nx_int_mul(a, b), nx_big_mask(bits));
}

static NX_INLINE NxInt nx_big_addl(NxInt a, NxInt b, uint32_t bits) {
#if NX_HAVE_I128
  if (bits <= 256u) {
    uint32_t n = (bits + 63u) / 64u;
    uint64_t x[4], y[4], z[4];
    nx_low_u64(a, x, n);
    nx_low_u64(b, y, n);
    nx_add_low64(x, y, n, z);
    return nx_int_from_big(nx_big_from_low64(z, n, bits));
  }
#endif
  return nx_int_and(nx_int_add(a, b), nx_big_mask(bits));
}

static NX_INLINE NxInt nx_big_mul_small_add_low(NxInt a, int64_t small, NxInt add, uint32_t bits) {
#if NX_HAVE_I128
  if (bits <= 256u) {
    uint32_t n = (bits + 63u) / 64u;
    uint64_t x[4], y[4], s[4], z[4];
    nx_low_u64(a, x, n);
    nx_low_u64(add, y, n);
    s[0] = (uint64_t)small;
    uint64_t pad = small < 0 ? ~0ULL : 0ULL;
    for (uint32_t i = 1; i < n; i++) s[i] = pad;
    nx_mul_low64(x, s, n, z);
    nx_add_low64(z, y, n, z);
    return nx_int_from_big(nx_big_from_low64(z, n, bits));
  }
#endif
  return nx_int_and(nx_int_add(nx_int_mul(a, nx_int_from_i64(small)), add), nx_big_mask(bits));
}

static NX_INLINE NxInt nx_big_mul_add_low(NxInt a, NxInt b, NxInt add, uint32_t bits) {
#if NX_HAVE_I128
  if (bits <= 256u) {
    uint32_t n = (bits + 63u) / 64u;
    uint64_t x[4], y[4], w[4], z[4];
    nx_low_u64(a, x, n);
    nx_low_u64(b, y, n);
    nx_low_u64(add, w, n);
    nx_mul_low64(x, y, n, z);
    nx_add_low64(z, w, n, z);
    return nx_int_from_big(nx_big_from_low64(z, n, bits));
  }
#endif
  return nx_int_and(nx_int_add(nx_int_mul(a, b), add), nx_big_mask(bits));
}

/* ------------------------------------------------------------------ */
/* Fixed-width 256-bit values for masked BigInt arithmetic             */
/* ------------------------------------------------------------------ */

typedef struct NxU256 { uint64_t w[4]; } NxU256;

static NX_INLINE NxU256 nx_u256_zero(void) {
  NxU256 r;
  r.w[0] = 0; r.w[1] = 0; r.w[2] = 0; r.w[3] = 0;
  return r;
}

static NX_INLINE NxU256 nx_u256_from_i64(int64_t x) {
  NxU256 r;
  uint64_t pad = x < 0 ? ~0ULL : 0ULL;
  r.w[0] = (uint64_t)x;
  r.w[1] = pad; r.w[2] = pad; r.w[3] = pad;
  return r;
}

static NxU256 nx_u256_from_int(NxInt x) {
  if (NX_LIKELY(x.big == NULL)) return nx_u256_from_i64(x.v);
  NxBig* b = x.big;
  NxU256 r = nx_u256_zero();
  uint32_t len = b->len;
  for (uint32_t i = 0; i < 4u; i++) {
    uint32_t lo = (2u * i < len) ? b->d[2u * i] : 0u;
    uint32_t hi = (2u * i + 1u < len) ? b->d[2u * i + 1u] : 0u;
    r.w[i] = (uint64_t)lo | ((uint64_t)hi << 32);
  }
  if (NX_UNLIKELY(b->sign < 0)) {
    uint64_t carry = 1;
    for (int i = 0; i < 4; i++) {
      uint64_t t = ~r.w[i] + carry;
      r.w[i] = t;
      carry = (uint64_t)(t < carry);
    }
  }
  return r;
}

static NxInt nx_u256_to_int(NxU256 a) {
  uint32_t n = 4u;
  while (n > 1u && a.w[n - 1u] == 0) n--;
  if (n == 1u && a.w[0] <= (uint64_t)INT64_MAX) return nx_int_from_i64((int64_t)a.w[0]);
  uint32_t limbs = n * 2u;
  if ((a.w[n - 1u] >> 32) == 0) limbs--;
  NxBig* b = (NxBig*)nx_alloc(sizeof(NxBig) + (size_t)limbs * sizeof(uint32_t));
  b->sign = 1;
  b->len = limbs;
  b->d = (uint32_t*)(b + 1);
  for (uint32_t i = 0; i < n; i++) {
    b->d[2u * i] = (uint32_t)a.w[i];
    if (2u * i + 1u < limbs) b->d[2u * i + 1u] = (uint32_t)(a.w[i] >> 32);
  }
  NxInt r; r.v = 0; r.big = b;
  return r;
}

static NX_INLINE NxU256 nx_u256_mask(NxU256 a, uint32_t bits) {
  if (bits >= 256u) return a;
  uint32_t topw = (bits - 1u) >> 6;
  uint32_t topb = bits & 63u;
  uint64_t tm = topb ? ((1ULL << topb) - 1ULL) : ~0ULL;
  if (topw == 0u) {
    a.w[0] &= tm;
    a.w[1] = 0; a.w[2] = 0; a.w[3] = 0;
  } else if (topw == 1u) {
    a.w[1] &= tm;
    a.w[2] = 0; a.w[3] = 0;
  } else if (topw == 2u) {
    a.w[2] &= tm;
    a.w[3] = 0;
  } else {
    a.w[3] &= tm;
  }
  return a;
}

static NX_INLINE void nx_u256_mul_full(const uint64_t* x, const uint64_t* y, uint64_t* z) {
  z[0] = 0; z[1] = 0; z[2] = 0; z[3] = 0;
  for (int i = 0; i < 4; i++) {
    uint64_t carry = 0;
    uint64_t xi = x[i];
    for (int j = 0; i + j < 4; j++) {
      nx_u128 cur = (nx_u128)xi * y[j] + z[i + j] + carry;
      z[i + j] = (uint64_t)cur;
      carry = (uint64_t)(cur >> 64);
    }
  }
}

static NX_INLINE NxU256 nx_u256_mul_low(NxU256 a, NxU256 b, uint32_t bits) {
  uint64_t z[4];
  nx_u256_mul_full(a.w, b.w, z);
  NxU256 r;
  r.w[0] = z[0]; r.w[1] = z[1]; r.w[2] = z[2]; r.w[3] = z[3];
  return nx_u256_mask(r, bits);
}

static NX_INLINE NxU256 nx_u256_add_low(NxU256 a, NxU256 b, uint32_t bits) {
  NxU256 r;
  nx_u128 t = (nx_u128)a.w[0] + b.w[0];
  r.w[0] = (uint64_t)t;
  uint64_t c = (uint64_t)(t >> 64);
  t = (nx_u128)a.w[1] + b.w[1] + c;
  r.w[1] = (uint64_t)t;
  c = (uint64_t)(t >> 64);
  t = (nx_u128)a.w[2] + b.w[2] + c;
  r.w[2] = (uint64_t)t;
  c = (uint64_t)(t >> 64);
  t = (nx_u128)a.w[3] + b.w[3] + c;
  r.w[3] = (uint64_t)t;
  return nx_u256_mask(r, bits);
}

static NX_INLINE NxU256 nx_u256_mul_add_low(NxU256 a, NxU256 b, NxU256 add, uint32_t bits) {
  uint64_t z[4];
  nx_u256_mul_full(a.w, b.w, z);
  nx_u128 t = (nx_u128)z[0] + add.w[0];
  uint64_t r0 = (uint64_t)t;
  uint64_t c = (uint64_t)(t >> 64);
  t = (nx_u128)z[1] + add.w[1] + c;
  uint64_t r1 = (uint64_t)t;
  c = (uint64_t)(t >> 64);
  t = (nx_u128)z[2] + add.w[2] + c;
  uint64_t r2 = (uint64_t)t;
  c = (uint64_t)(t >> 64);
  t = (nx_u128)z[3] + add.w[3] + c;
  NxU256 r;
  r.w[0] = r0; r.w[1] = r1; r.w[2] = r2; r.w[3] = (uint64_t)t;
  return nx_u256_mask(r, bits);
}

static NX_INLINE NxU256 nx_u256_square_add_low(NxU256 a, NxU256 add, uint32_t bits) {
  uint64_t a0 = a.w[0], a1 = a.w[1], a2 = a.w[2], a3 = a.w[3];
  nx_u128 p = (nx_u128)a0 * a0 + add.w[0];
  uint64_t r0 = (uint64_t)p;
  nx_u128 carry = p >> 64;
  nx_u128 p01 = (nx_u128)a0 * a1;
  nx_u128 t = ((nx_u128)(uint64_t)p01 << 1) + add.w[1] + carry;
  uint64_t r1 = (uint64_t)t;
  carry = ((nx_u128)(uint64_t)(p01 >> 64) << 1) + (t >> 64);
  nx_u128 p02 = (nx_u128)a0 * a2;
  nx_u128 p11 = (nx_u128)a1 * a1;
  t = ((nx_u128)(uint64_t)p02 << 1) + (nx_u128)(uint64_t)p11 + add.w[2] + carry;
  uint64_t r2 = (uint64_t)t;
  carry = ((nx_u128)(uint64_t)(p02 >> 64) << 1) + (uint64_t)(p11 >> 64) + (t >> 64);
  nx_u128 p03 = (nx_u128)a0 * a3;
  nx_u128 p12 = (nx_u128)a1 * a2;
  t = ((nx_u128)(uint64_t)p03 << 1) + ((nx_u128)(uint64_t)p12 << 1) + add.w[3] + carry;
  NxU256 r;
  r.w[0] = r0; r.w[1] = r1; r.w[2] = r2; r.w[3] = (uint64_t)t;
  return nx_u256_mask(r, bits);
}

static NX_INLINE NxU256 nx_u256_square_add_low64(NxU256 a, uint64_t add, uint32_t bits) {
  uint64_t a0 = a.w[0], a1 = a.w[1], a2 = a.w[2], a3 = a.w[3];
  nx_u128 p = (nx_u128)a0 * a0 + add;
  uint64_t r0 = (uint64_t)p;
  nx_u128 carry = p >> 64;
  nx_u128 p01 = (nx_u128)a0 * a1;
  uint64_t lo = (uint64_t)p01, hi = (uint64_t)(p01 >> 64);
  nx_u128 t = ((nx_u128)lo << 1) + carry;
  uint64_t r1 = (uint64_t)t;
  carry = ((nx_u128)hi << 1) + (t >> 64);
  nx_u128 p02 = (nx_u128)a0 * a2;
  nx_u128 p11 = (nx_u128)a1 * a1;
  t = (((nx_u128)(uint64_t)p02) << 1) + (uint64_t)p11 + carry;
  uint64_t r2 = (uint64_t)t;
  carry = (((nx_u128)(uint64_t)(p02 >> 64)) << 1) + (uint64_t)(p11 >> 64) + (t >> 64);
  uint64_t r3;
  if (bits <= 192u) {
    r3 = 0;
  } else if (bits <= 224u) {
    uint32_t k = bits - 192u;
    uint32_t tm = k >= 32u ? ~0u : ((1u << k) - 1u);
    uint32_t l0 = (uint32_t)a0 & tm, l1 = (uint32_t)a1 & tm;
    uint32_t l2 = (uint32_t)a2 & tm, l3 = (uint32_t)a3 & tm;
    r3 = (uint64_t)(((uint32_t)(2u * (uint32_t)((uint64_t)l0 * l3 + (uint64_t)l1 * l2)) + (uint32_t)carry) & tm);
  } else {
    nx_u128 p03 = (nx_u128)a0 * a3;
    nx_u128 p12 = (nx_u128)a1 * a2;
    t = ((nx_u128)(uint64_t)p03 << 1) + ((nx_u128)(uint64_t)p12 << 1) + carry;
    r3 = (uint64_t)t;
  }
  NxU256 r;
  r.w[0] = r0; r.w[1] = r1; r.w[2] = r2; r.w[3] = r3;
  return nx_u256_mask(r, bits);
}

static NX_INLINE NxU256 nx_u256_mul_small_add_low64(NxU256 a, int64_t small, uint64_t add, uint32_t bits) {
  if (small == 3) {
#if defined(__clang__)
    uint64_t a0 = a.w[0], a1 = a.w[1], a2 = a.w[2], a3 = a.w[3];
    unsigned long long c;
    uint64_t r0 = __builtin_addcll(a0, a0 << 1, add, &c);
    uint64_t r1 = __builtin_addcll(a1, (a1 << 1) | (a0 >> 63), c, &c);
    uint64_t r2 = __builtin_addcll(a2, (a2 << 1) | (a1 >> 63), c, &c);
    uint64_t r3 = __builtin_addcll(a3, (a3 << 1) | (a2 >> 63), c, &c);
    NxU256 r;
    r.w[0] = r0; r.w[1] = r1; r.w[2] = r2; r.w[3] = r3;
    return nx_u256_mask(r, bits);
#else
    NxU256 r;
    nx_u128 t = (nx_u128)a.w[0] * 3u + add;
    r.w[0] = (uint64_t)t;
    nx_u128 c = t >> 64;
    t = (nx_u128)a.w[1] * 3u + c;
    r.w[1] = (uint64_t)t;
    t = (nx_u128)a.w[2] * 3u + (t >> 64);
    r.w[2] = (uint64_t)t;
    t = (nx_u128)a.w[3] * 3u + (t >> 64);
    r.w[3] = (uint64_t)t;
    return nx_u256_mask(r, bits);
#endif
  }
  if (small >= 0) {
    uint64_t s = (uint64_t)small;
    NxU256 r;
    nx_u128 p = (nx_u128)a.w[0] * s + add;
    r.w[0] = (uint64_t)p;
    p = (nx_u128)a.w[1] * s + (p >> 64);
    r.w[1] = (uint64_t)p;
    p = (nx_u128)a.w[2] * s + (p >> 64);
    r.w[2] = (uint64_t)p;
    p = (nx_u128)a.w[3] * s + (p >> 64);
    r.w[3] = (uint64_t)p;
    return nx_u256_mask(r, bits);
  }
  uint64_t sw[4];
  sw[0] = (uint64_t)small;
  sw[1] = ~0ULL; sw[2] = ~0ULL; sw[3] = ~0ULL;
  uint64_t z[4];
  nx_u256_mul_full(a.w, sw, z);
  nx_u128 t = (nx_u128)z[0] + add;
  NxU256 r;
  r.w[0] = (uint64_t)t;
  r.w[1] = (uint64_t)((nx_u128)z[1] + (t >> 64));
  r.w[2] = z[2];
  r.w[3] = z[3];
  return nx_u256_mask(r, bits);
}

static NX_INLINE NxU256 nx_u256_mul_small_add_low(NxU256 a, int64_t small, NxU256 add, uint32_t bits) {
  NxU256 r;
  if (small >= 0) {
    uint64_t s = (uint64_t)small;
    nx_u128 p = (nx_u128)a.w[0] * s + add.w[0];
    r.w[0] = (uint64_t)p;
    nx_u128 carry = p >> 64;
    p = (nx_u128)a.w[1] * s + add.w[1] + carry;
    r.w[1] = (uint64_t)p;
    carry = p >> 64;
    p = (nx_u128)a.w[2] * s + add.w[2] + carry;
    r.w[2] = (uint64_t)p;
    carry = p >> 64;
    p = (nx_u128)a.w[3] * s + add.w[3] + carry;
    r.w[3] = (uint64_t)p;
  } else {
    uint64_t sw[4];
    sw[0] = (uint64_t)small;
    sw[1] = ~0ULL; sw[2] = ~0ULL; sw[3] = ~0ULL;
    uint64_t z[4];
    nx_u256_mul_full(a.w, sw, z);
    nx_u128 t = (nx_u128)z[0] + add.w[0];
    r.w[0] = (uint64_t)t;
    uint64_t c = (uint64_t)(t >> 64);
    t = (nx_u128)z[1] + add.w[1] + c;
    r.w[1] = (uint64_t)t;
    c = (uint64_t)(t >> 64);
    t = (nx_u128)z[2] + add.w[2] + c;
    r.w[2] = (uint64_t)t;
    c = (uint64_t)(t >> 64);
    t = (nx_u128)z[3] + add.w[3] + c;
    r.w[3] = (uint64_t)t;
  }
  return nx_u256_mask(r, bits);
}

/* Checked-width helpers for values range-proven to fit in int64_t. */
static NX_INLINE int64_t nx_fdiv_i64(int64_t a, int64_t b) {
  if (b == 0) nx_panic("division by zero");
  if (b == 1) return a;
  if (b == -1) return (int64_t)(0ULL - (uint64_t)a);
  int64_t q = a / b;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) q -= 1;
  return q;
}

static NX_INLINE int64_t nx_fmod_i64(int64_t a, int64_t b) {
  if (b == 0) nx_panic("modulo by zero");
  if (b == 1 || b == -1) return 0;
  if (b > 0 && a >= 0) return a % b;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

static NX_INLINE double nx_fmod_py(double a, double b) {
  double r = fmod(a, b);
  if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
  return r;
}

static NX_INLINE int64_t nx_lshift_i64(int64_t a, int64_t b) {
  if (b < 0 || b >= 64) return 0;
  return (int64_t)((uint64_t)a << (uint32_t)b);
}

static NX_INLINE int64_t nx_rshift_i64(int64_t a, int64_t b) {
  if (b < 0) return 0;
  if (b >= 64) return a < 0 ? -1 : 0;
  if (a >= 0) return (int64_t)(((uint64_t)a) >> (uint32_t)b);
  return (int64_t)(~((~(uint64_t)a) >> (uint32_t)b));
}

static NX_INLINE int64_t nx_ipow_i64(int64_t a, int64_t b) {
  if (b < 0) return 0;
  uint64_t e = (uint64_t)b;
  uint64_t base = (uint64_t)a;
  uint64_t r = 1;
  while (e) {
    if (e & 1ULL) r *= base;
    e >>= 1;
    if (e) base *= base;
  }
  return (int64_t)r;
}

static NX_INLINE int64_t nx_abs_i64(int64_t a) {
  return a < 0 ? (int64_t)(0ULL - (uint64_t)a) : a;
}

/* ------------------------------------------------------------------ */
/* Strings (immutable UTF-8 byte buffers with explicit length)         */
/* ------------------------------------------------------------------ */

static NxStr* nx_str_view(char* data, int64_t len) {
  NxStr* s = (NxStr*)nx_alloc(sizeof(NxStr));
  s->data = data;
  s->len = len;
  return s;
}

static NxStr* nx_str_new(const char* data, int64_t len) {
  if (len < 0) len = 0;
  char* p = (char*)nx_alloc((size_t)len + 1);
  if (len) memcpy(p, data, (size_t)len);
  p[len] = 0;
  return nx_str_view(p, len);
}

static NxStr* nx_str_from_cstr(const char* c) {
  return nx_str_new(c, (int64_t)strlen(c));
}

static NX_INLINE int64_t nx_utf8_seq_len(const char* p, int64_t rem) {
  if (rem <= 0) return 0;
  unsigned char c = (unsigned char)p[0];
  int64_t n;
  if (c < 0x80) n = 1;
  else if ((c & 0xE0) == 0xC0) n = 2;
  else if ((c & 0xF0) == 0xE0) n = 3;
  else if ((c & 0xF8) == 0xF0) n = 4;
  else n = 1;
  return n > rem ? rem : n;
}

static int64_t nx_str_len_bytes(NxStr* s) { return s->len; }

/* Exact byte-wise zero detection for the SWAR helpers below: a byte of `v`
 * is zero iff the corresponding high bit of `z` is set.  Values are masked
 * per byte so no carry ever crosses a byte boundary. */
static NX_INLINE uint64_t nx_swar_zero(uint64_t v) {
  uint64_t t = (v & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL;
  return ~(t | v) & 0x8080808080808080ULL;
}

/* Count UTF-8 code points: every byte that is not a continuation byte
 * (10xxxxxx) starts a code point. */
static int64_t nx_str_len_cp(NxStr* s) {
  const unsigned char* p = (const unsigned char*)s->data;
  int64_t len = s->len;
  int64_t i = 0;
  int64_t cont = 0;
  while (i + 8 <= len) {
    uint64_t w;
    memcpy(&w, p + i, 8);
    uint64_t y = (w & 0xC0C0C0C0C0C0C0C0ULL) ^ 0x8080808080808080ULL;
    cont += NX_POPCNT64(nx_swar_zero(y));
    i += 8;
  }
  for (; i < len; i++) if ((p[i] & 0xC0u) == 0x80u) cont++;
  return len - cont;
}

/* Interned one-byte ASCII strings: character-at-a-time iteration reuses a
 * static single-byte string instead of allocating a fresh view per byte. */
static char nx_ascii_bytes[128][2];
static NxStr nx_ascii_strs[128];
static unsigned char nx_ascii_ready[128];

static NX_INLINE NxStr* nx_ascii_char_str(unsigned char c) {
  if (NX_UNLIKELY(!nx_ascii_ready[c])) {
    nx_ascii_bytes[c][0] = (char)c;
    nx_ascii_bytes[c][1] = 0;
    nx_ascii_strs[c].data = nx_ascii_bytes[c];
    nx_ascii_strs[c].len = 1;
    nx_ascii_ready[c] = 1;
  }
  return &nx_ascii_strs[c];
}

static NX_NORETURN void nx_str_index_err(void) { nx_panic("string index out of range"); }

static NX_INLINE NxStr* nx_str_char_at(NxStr* s, int64_t off) {
  if (NX_UNLIKELY((uint64_t)off >= (uint64_t)s->len)) nx_str_index_err();
  unsigned char c = (unsigned char)s->data[off];
  if (NX_LIKELY(c < 0x80u)) return nx_ascii_char_str(c);
  int64_t n = nx_utf8_seq_len(s->data + off, s->len - off);
  return nx_str_view(s->data + off, n);
}

/* Exact comparison of the codepoint starting at byte offset `off` with a
 * single-byte ASCII literal.  A multi-byte UTF-8 sequence begins with a byte
 * >= 0x80, so it can never equal an ASCII byte; checking the leading byte is
 * therefore exactly equivalent to constructing the character view. */
static NX_INLINE int nx_str_char_eq_ascii(NxStr* s, int64_t off, unsigned char c) {
  if (NX_UNLIKELY((uint64_t)off >= (uint64_t)s->len)) nx_str_index_err();
  return (unsigned char)s->data[off] == c;
}

static NX_INLINE int64_t nx_str_next(NxStr* s, int64_t off) {
  if (NX_UNLIKELY((uint64_t)off >= (uint64_t)s->len)) return off + 1;
  unsigned char c = (unsigned char)s->data[off];
  if (NX_LIKELY(c < 0x80u)) return off + 1;
  return off + nx_utf8_seq_len(s->data + off, s->len - off);
}

static NxStr* nx_str_concat(NxStr* a, NxStr* b) {
  int64_t n = a->len + b->len;
  char* p = (char*)nx_alloc((size_t)n + 1);
  if (a->len) memcpy(p, a->data, (size_t)a->len);
  if (b->len) memcpy(p + a->len, b->data, (size_t)b->len);
  p[n] = 0;
  return nx_str_view(p, n);
}

static NxStr* nx_str_repeat(NxStr* s, int64_t n) {
  if (n <= 0 || s->len == 0) return nx_str_new("", 0);
  int64_t total = s->len * n;
  char* p = (char*)nx_alloc((size_t)total + 1);
  char* q = p;
  for (int64_t i = 0; i < n; i++) { memcpy(q, s->data, (size_t)s->len); q += s->len; }
  p[total] = 0;
  return nx_str_view(p, total);
}

static NX_INLINE int nx_str_eq(NxStr* a, NxStr* b) {
  if (a == b) return 1;
  int64_t n = a->len;
  if (n != b->len) return 0;
  if (n == 1) return a->data[0] == b->data[0];
  if (n == 0) return 1;
  return memcmp(a->data, b->data, (size_t)n) == 0;
}

static int nx_str_cmp(NxStr* a, NxStr* b) {
  int64_t n = a->len < b->len ? a->len : b->len;
  int c = n ? memcmp(a->data, b->data, (size_t)n) : 0;
  if (c != 0) return c < 0 ? -1 : 1;
  if (a->len == b->len) return 0;
  return a->len < b->len ? -1 : 1;
}

static NxStr* nx_str_from_i64(int64_t x) {
  char tmp[32];
  int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)x);
  return nx_str_new(tmp, n);
}

static NxStr* nx_str_from_big(NxInt x) {
  if (x.big == NULL) return nx_str_from_i64(x.v);
  char* c = nx_int_to_cstr(x);
  return nx_str_from_cstr(c);
}

static NxStr* nx_str_from_f64(double x) {
  char tmp[64];
  if (isnan(x)) return nx_str_new("nan", 3);
  if (isinf(x)) return x < 0 ? nx_str_new("-inf", 4) : nx_str_new("inf", 3);
  int n = snprintf(tmp, sizeof(tmp), "%.17g", x);
  int plain = 1;
  for (int i = 0; i < n; i++) {
    if (tmp[i] == '.' || tmp[i] == 'e' || tmp[i] == 'E') { plain = 0; break; }
  }
  if (plain && n + 2 < (int)sizeof(tmp)) { tmp[n++] = '.'; tmp[n++] = '0'; tmp[n] = 0; }
  return nx_str_new(tmp, n);
}

static NxStr* nx_str_from_cp(int64_t cp) {
  if (cp < 0 || cp > 0x10FFFF) nx_panic("chr() arg not in range");
  char buf[4];
  int n = 0;
  if (cp < 0x80) { buf[0] = (char)cp; n = 1; }
  else if (cp < 0x800) {
    buf[0] = (char)(0xC0 | (cp >> 6));
    buf[1] = (char)(0x80 | (cp & 0x3F));
    n = 2;
  } else if (cp < 0x10000) {
    buf[0] = (char)(0xE0 | (cp >> 12));
    buf[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    buf[2] = (char)(0x80 | (cp & 0x3F));
    n = 3;
  } else {
    buf[0] = (char)(0xF0 | (cp >> 18));
    buf[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    buf[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    buf[3] = (char)(0x80 | (cp & 0x3F));
    n = 4;
  }
  return nx_str_new(buf, n);
}

static int64_t nx_str_ord(NxStr* s) {
  if (s->len <= 0) nx_panic("ord() expected a character");
  const unsigned char* p = (const unsigned char*)s->data;
  if (p[0] < 0x80) return p[0];
  if ((p[0] & 0xE0) == 0xC0 && s->len >= 2) return ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
  if ((p[0] & 0xF0) == 0xE0 && s->len >= 3) return ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
  if ((p[0] & 0xF8) == 0xF0 && s->len >= 4) return ((p[0] & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
  return p[0];
}

static NxStr* nx_str_from_bool(int64_t b) {
  return b ? nx_str_new("True", 4) : nx_str_new("False", 5);
}

static int64_t nx_str_find(NxStr* s, NxStr* sub, int64_t start) {
  if (start < 0) start = 0;
  if (sub->len == 0) return start <= s->len ? start : -1;
  if (start + sub->len > s->len) return -1;
  if (sub->len == 1) {
    char* p = (char*)memchr(s->data + start, sub->data[0], (size_t)(s->len - start));
    return p ? (int64_t)(p - s->data) : -1;
  }
  for (int64_t i = start; i + sub->len <= s->len; i++) {
    if (memcmp(s->data + i, sub->data, (size_t)sub->len) == 0) return i;
  }
  return -1;
}

static int nx_str_startswith(NxStr* s, NxStr* pre) {
  return s->len >= pre->len && (pre->len == 0 || memcmp(s->data, pre->data, (size_t)pre->len) == 0);
}

static int nx_str_endswith(NxStr* s, NxStr* suf) {
  return s->len >= suf->len && (suf->len == 0 || memcmp(s->data + s->len - suf->len, suf->data, (size_t)suf->len) == 0);
}

static NxStr* nx_str_strip(NxStr* s, int left, int right) {
  int64_t a = 0, b = s->len;
  if (left) while (a < b && (unsigned char)s->data[a] <= ' ') a++;
  if (right) while (b > a && (unsigned char)s->data[b - 1] <= ' ') b--;
  return nx_str_view(s->data + a, b - a);
}

static NxStr* nx_str_replace(NxStr* s, NxStr* old, NxStr* rep) {
  if (old->len == 0) return s;
  int64_t count = 0;
  int64_t pos = 0;
  while (1) {
    int64_t f = nx_str_find(s, old, pos);
    if (f < 0) break;
    count++;
    pos = f + old->len;
  }
  if (count == 0) return s;
  int64_t total = s->len + count * (rep->len - old->len);
  char* out = (char*)nx_alloc((size_t)total + 1);
  char* q = out;
  pos = 0;
  int64_t copied = 0;
  while (1) {
    int64_t f = nx_str_find(s, old, pos);
    if (f < 0) break;
    memcpy(q, s->data + copied, (size_t)(f - copied));
    q += f - copied;
    if (rep->len) memcpy(q, rep->data, (size_t)rep->len);
    q += rep->len;
    copied = f + old->len;
    pos = copied;
  }
  memcpy(q, s->data + copied, (size_t)(s->len - copied));
  q += s->len - copied;
  *q = 0;
  return nx_str_view(out, total);
}

static NxStr* nx_str_case(NxStr* s, int upper) {
  char* out = (char*)nx_alloc((size_t)s->len + 1);
  for (int64_t i = 0; i < s->len; i++) {
    char c = s->data[i];
    if (upper && c >= 'a' && c <= 'z') c = (char)(c - 32);
    else if (!upper && c >= 'A' && c <= 'Z') c = (char)(c + 32);
    out[i] = c;
  }
  out[s->len] = 0;
  return nx_str_view(out, s->len);
}

static int64_t nx_str_count(NxStr* s, NxStr* sub) {
  if (sub->len == 0) return nx_str_len_cp(s) + 1;
  int64_t n = 0, pos = 0;
  while (1) {
    int64_t f = nx_str_find(s, sub, pos);
    if (f < 0) break;
    n++;
    pos = f + sub->len;
  }
  return n;
}

/* Growing byte buffer for formatting / repr. */
typedef struct NxBuf { char* data; int64_t len; int64_t cap; } NxBuf;

static void nx_buf_init(NxBuf* b) { b->cap = 64; b->len = 0; b->data = (char*)nx_alloc(64); b->data[0] = 0; }

static void nx_buf_reserve(NxBuf* b, int64_t extra) {
  if (b->len + extra + 1 <= b->cap) return;
  int64_t nc = b->cap * 2;
  while (nc < b->len + extra + 1) nc *= 2;
  char* nd = (char*)nx_alloc((size_t)nc);
  if (b->len) memcpy(nd, b->data, (size_t)b->len);
  b->data = nd;
  b->cap = nc;
}

static void nx_buf_append(NxBuf* b, const char* s, int64_t n) {
  nx_buf_reserve(b, n);
  if (n) memcpy(b->data + b->len, s, (size_t)n);
  b->len += n;
  b->data[b->len] = 0;
}

static void nx_buf_append_cstr(NxBuf* b, const char* s) { nx_buf_append(b, s, (int64_t)strlen(s)); }
static void nx_buf_append_char(NxBuf* b, char c) { nx_buf_append(b, &c, 1); }

/* ------------------------------------------------------------------ */
/* Tagged generic values (dynamic fallbacks, hash keys, iteration)     */
/* ------------------------------------------------------------------ */

static NxStr* nxv_repr(NxV v);
static NxV nxv_getitem(NxV cont, NxV key);

static NX_INLINE NxV nxv_none(void) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_NONE; return v; }
static NX_INLINE NxV nxv_from_bool(int64_t b) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_BOOL; v.u.b = b ? 1 : 0; return v; }
static NX_INLINE NxV nxv_from_i64(int64_t x) { NxV v; v.kind = VK_INT; v.u.i = nx_int_from_i64(x); return v; }
static NX_INLINE NxV nxv_from_int(NxInt x) { NxV v; v.kind = VK_INT; v.u.i = x; return v; }
static NX_INLINE NxV nxv_from_f64(double f) { NxV v; v.kind = VK_FLOAT; v.u.f = f; return v; }
static NX_INLINE NxV nxv_from_str(NxStr* s) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_STR; v.u.s = s; return v; }
static NX_INLINE NxV nxv_from_list(NxList* l) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_LIST; v.u.l = l; return v; }
static NX_INLINE NxV nxv_from_dict(NxDict* d) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_DICT; v.u.d = d; return v; }
static NX_INLINE NxV nxv_from_set(NxSet* s) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_SET; v.u.st = s; return v; }
static NX_INLINE NxV nxv_from_obj(void* p) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_OBJ; v.u.p = p; return v; }
static NX_INLINE NxV nxv_from_file(NxFile* f) { NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_FILE; v.u.fp = f; return v; }

static NX_INLINE int64_t nxv_truthy(NxV v) {
  switch (v.kind) {
    case VK_NONE: return 0;
    case VK_BOOL: return v.u.b != 0;
    case VK_INT: return nx_int_truthy(v.u.i);
    case VK_FLOAT: return v.u.f != 0.0;
    case VK_STR: return v.u.s->len != 0;
    case VK_LIST: return v.u.l->len != 0;
    case VK_DICT: return v.u.d->len != 0;
    case VK_SET: return v.u.st->len != 0;
    default: return 1;
  }
}

static NxInt nxv_to_int(NxV v) {
  switch (v.kind) {
    case VK_INT: return v.u.i;
    case VK_BOOL: return nx_int_from_i64(v.u.b);
    case VK_FLOAT: return nx_int_from_f64(v.u.f);
    case VK_STR: return nx_int_from_dec(v.u.s->data);
    default: nx_panic("cannot convert value to int");
  }
  NxInt z = {0, NULL}; return z;
}

static int64_t nxv_to_i64(NxV v) {
  if (v.kind == VK_INT) return nx_int_to_i64(v.u.i);
  if (v.kind == VK_BOOL) return v.u.b;
  return nx_int_to_i64(nxv_to_int(v));
}

static double nxv_to_f64(NxV v) {
  switch (v.kind) {
    case VK_FLOAT: return v.u.f;
    case VK_INT: return nx_int_to_f64(v.u.i);
    case VK_BOOL: return (double)v.u.b;
    case VK_STR: return strtod(v.u.s->data, NULL);
    default: nx_panic("cannot convert value to float");
  }
  return 0.0;
}

static NxStr* nxv_to_str(NxV v) {
  switch (v.kind) {
    case VK_STR: return v.u.s;
    case VK_INT: return nx_str_from_big(v.u.i);
    case VK_BOOL: return nx_str_from_bool(v.u.b);
    case VK_FLOAT: return nx_str_from_f64(v.u.f);
    case VK_NONE: return nx_str_new("None", 4);
    default: return nxv_repr(v);
  }
}

static void* nxv_to_ptr(NxV v) {
  switch (v.kind) {
    case VK_STR: return (void*)v.u.s;
    case VK_LIST: return (void*)v.u.l;
    case VK_DICT: return (void*)v.u.d;
    case VK_SET: return (void*)v.u.st;
    case VK_OBJ: return v.u.p;
    case VK_FILE: return (void*)v.u.fp;
    default: nx_panic("cannot convert value to pointer");
  }
  return NULL;
}

static NX_INLINE uint64_t nx_mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

static int nxv_is_num(NxV v) { return v.kind == VK_INT || v.kind == VK_BOOL || v.kind == VK_FLOAT; }

static NX_INLINE uint64_t nx_int_hash(int64_t xx) {
  uint64_t h = (uint64_t)xx * 0x9e3779b97f4a7c15ULL;
  return h ^ (h >> 32);
}

static uint64_t nxv_hash(NxV v) {
  switch (v.kind) {
    case VK_NONE: return 0x42ULL;
    case VK_BOOL: return nx_int_hash((int64_t)v.u.b);
    case VK_FLOAT: {
      double f = v.u.f;
      if (f == 0.0) f = 0.0;
      if (f == trunc(f) && f >= -9223372036854775808.0 && f < 9223372036854775808.0) {
        return nx_int_hash((int64_t)f);
      }
      uint64_t bits;
      memcpy(&bits, &f, sizeof(bits));
      return nx_mix64(bits ^ 0x5bd1e995ULL);
    }
    case VK_INT: {
      if (v.u.i.big == NULL) return nx_int_hash(v.u.i.v);
      NxBig* b = v.u.i.big;
      uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(uint32_t)b->sign;
      for (uint32_t i = 0; i < b->len; i++) h = nx_mix64(h ^ (uint64_t)b->d[i]) + 0x9e3779b97f4a7c15ULL;
      return h;
    }
    case VK_STR: {
      uint64_t h = 1469598103934665603ULL;
      for (int64_t i = 0; i < v.u.s->len; i++) {
        h ^= (unsigned char)v.u.s->data[i];
        h *= 1099511628211ULL;
      }
      return h;
    }
    default: return nx_mix64((uint64_t)(uintptr_t)v.u.p);
  }
}

static int nxv_eq(NxV a, NxV b) {
  if (a.kind == b.kind) {
    switch (a.kind) {
      case VK_NONE: return 1;
      case VK_BOOL: return (a.u.b != 0) == (b.u.b != 0);
      case VK_INT: return nx_int_cmp(a.u.i, b.u.i) == 0;
      case VK_FLOAT: return a.u.f == b.u.f;
      case VK_STR: return nx_str_eq(a.u.s, b.u.s);
      case VK_LIST: return a.u.l == b.u.l;
      case VK_DICT: return a.u.d == b.u.d;
      case VK_SET: return a.u.st == b.u.st;
      case VK_OBJ: return a.u.p == b.u.p;
      case VK_FILE: return a.u.fp == b.u.fp;
    }
  }
  if (nxv_is_num(a) && nxv_is_num(b)) {
    if (a.kind != VK_FLOAT && b.kind != VK_FLOAT) {
      NxInt ia = a.kind == VK_BOOL ? nx_int_from_i64(a.u.b) : a.u.i;
      NxInt ib = b.kind == VK_BOOL ? nx_int_from_i64(b.u.b) : b.u.i;
      return nx_int_cmp(ia, ib) == 0;
    }
    return nxv_to_f64(a) == nxv_to_f64(b);
  }
  return 0;
}

static int nxv_cmp(NxV a, NxV b) {
  if (a.kind == VK_STR && b.kind == VK_STR) return nx_str_cmp(a.u.s, b.u.s);
  if (nxv_is_num(a) && nxv_is_num(b)) {
    if (a.kind != VK_FLOAT && b.kind != VK_FLOAT) {
      NxInt ia = a.kind == VK_BOOL ? nx_int_from_i64(a.u.b) : a.u.i;
      NxInt ib = b.kind == VK_BOOL ? nx_int_from_i64(b.u.b) : b.u.i;
      return nx_int_cmp(ia, ib);
    }
    double fa = nxv_to_f64(a), fb = nxv_to_f64(b);
    return fa < fb ? -1 : (fa > fb ? 1 : 0);
  }
  if (a.kind == VK_NONE && b.kind == VK_NONE) return 0;
  nx_panic("unsupported comparison between values");
  return 0;
}

static int64_t nxv_len(NxV v) {
  switch (v.kind) {
    case VK_STR: return nx_str_len_cp(v.u.s);
    case VK_LIST: return v.u.l->len;
    case VK_DICT: return v.u.d->len;
    case VK_SET: return v.u.st->len;
    default: nx_panic("object has no len()");
  }
  return 0;
}

/* ------------------------------------------------------------------ */
/* Typed growable lists                                                */
/* ------------------------------------------------------------------ */

static NX_INLINE size_t nx_elem_size(int32_t kind) {
  switch (kind) {
    case LX_I8: return 1;
    case LX_I64: case LX_BOOL: case LX_F64: return 8;
    case LX_BIG: return sizeof(NxInt);
    case LX_PTR: return sizeof(void*);
    default: return sizeof(NxV);
  }
}

static NxList* nx_list_new_cap(int32_t kind, int64_t cap) {
  NxList* l = (NxList*)nx_alloc(sizeof(NxList));
  l->kind = kind;
  l->len = 0;
  if (cap < 0) cap = 0;
  l->cap = cap;
  l->data = cap ? nx_alloc((size_t)cap * nx_elem_size(kind)) : NULL;
  return l;
}

static NxList* nx_list_new(int32_t kind) { return nx_list_new_cap(kind, 0); }

static void nx_list_reserve(NxList* l, int64_t need) {
  if (need <= l->cap) return;
  int64_t nc = l->cap ? l->cap : 8;
  while (nc < need) nc *= 2;
  size_t esz = nx_elem_size(l->kind);
  void* nd = nx_alloc((size_t)nc * esz);
  if (l->len) memcpy(nd, l->data, (size_t)l->len * esz);
  l->data = nd;
  l->cap = nc;
}

static NX_INLINE void nx_list_append_i64(NxList* l, int64_t x) {
  if (l->len == l->cap) nx_list_reserve(l, l->len + 1);
  ((int64_t*)l->data)[l->len++] = x;
}

static NX_INLINE void nx_list_append_i8(NxList* l, int8_t x) {
  if (l->len == l->cap) nx_list_reserve(l, l->len + 1);
  ((int8_t*)l->data)[l->len++] = x;
}

static NX_INLINE void nx_list_append_bool(NxList* l, int64_t x) { nx_list_append_i64(l, x ? 1 : 0); }

static NX_INLINE void nx_list_append_f64(NxList* l, double x) {
  if (l->len == l->cap) nx_list_reserve(l, l->len + 1);
  ((double*)l->data)[l->len++] = x;
}

static NX_INLINE void nx_list_append_big(NxList* l, NxInt x) {
  if (l->len == l->cap) nx_list_reserve(l, l->len + 1);
  ((NxInt*)l->data)[l->len++] = x;
}

static NX_INLINE void nx_list_append_ptr(NxList* l, void* p) {
  if (l->len == l->cap) nx_list_reserve(l, l->len + 1);
  ((void**)l->data)[l->len++] = p;
}

static NX_INLINE void nx_list_append_v(NxList* l, NxV v) {
  switch (l->kind) {
    case LX_I8: nx_list_append_i8(l, (int8_t)nxv_to_i64(v)); break;
    case LX_I64: nx_list_append_i64(l, nxv_to_i64(v)); break;
    case LX_BIG: nx_list_append_big(l, nxv_to_int(v)); break;
    case LX_F64: nx_list_append_f64(l, nxv_to_f64(v)); break;
    case LX_BOOL: nx_list_append_bool(l, nxv_truthy(v)); break;
    case LX_PTR: nx_list_append_ptr(l, nxv_to_ptr(v)); break;
    default:
      if (l->len == l->cap) nx_list_reserve(l, l->len + 1);
      ((NxV*)l->data)[l->len++] = v;
      break;
  }
}

static NX_NOINLINE int64_t nx_list_norm_slow(NxList* l, int64_t i) {
  if (i < 0) i += l->len;
  if (i < 0 || i >= l->len) nx_panic("list index out of range");
  return i;
}

static NX_INLINE int64_t nx_list_norm(NxList* l, int64_t i) {
  if (i < 0) i += l->len;
  if (i < 0 || i >= l->len) nx_panic("list index out of range");
  return i;
}

static NX_INLINE int8_t nx_list_get_i8(NxList* l, int64_t i) { return ((int8_t*)l->data)[nx_list_norm(l, i)]; }
static NX_INLINE int64_t nx_list_get_i64(NxList* l, int64_t i) { return ((int64_t*)l->data)[nx_list_norm(l, i)]; }
static NX_INLINE int64_t nx_list_get_bool(NxList* l, int64_t i) { return ((int64_t*)l->data)[nx_list_norm(l, i)]; }
static NX_INLINE double nx_list_get_f64(NxList* l, int64_t i) { return ((double*)l->data)[nx_list_norm(l, i)]; }
static NX_INLINE NxInt nx_list_get_big(NxList* l, int64_t i) { return ((NxInt*)l->data)[nx_list_norm(l, i)]; }
static NX_INLINE void* nx_list_get_ptr(NxList* l, int64_t i) { return ((void**)l->data)[nx_list_norm(l, i)]; }
static NX_INLINE NxV nx_list_get_v(NxList* l, int64_t i) { return ((NxV*)l->data)[nx_list_norm(l, i)]; }

static NX_INLINE void nx_list_set_i8(NxList* l, int64_t i, int8_t x) { ((int8_t*)l->data)[nx_list_norm(l, i)] = x; }
static NX_INLINE void nx_list_set_i64(NxList* l, int64_t i, int64_t x) { ((int64_t*)l->data)[nx_list_norm(l, i)] = x; }
static NX_INLINE void nx_list_set_bool(NxList* l, int64_t i, int64_t x) { ((int64_t*)l->data)[nx_list_norm(l, i)] = x ? 1 : 0; }
static NX_INLINE void nx_list_set_f64(NxList* l, int64_t i, double x) { ((double*)l->data)[nx_list_norm(l, i)] = x; }
static NX_INLINE void nx_list_set_big(NxList* l, int64_t i, NxInt x) { ((NxInt*)l->data)[nx_list_norm(l, i)] = x; }
static NX_INLINE void nx_list_set_ptr(NxList* l, int64_t i, void* p) { ((void**)l->data)[nx_list_norm(l, i)] = p; }
static NX_INLINE void nx_list_set_v(NxList* l, int64_t i, NxV v) { ((NxV*)l->data)[nx_list_norm(l, i)] = v; }

/* Unchecked accessors used only after static bounds proofs (BCE). */
static NX_INLINE int8_t nx_list_get_i8_u(NxList* l, int64_t i) { return ((int8_t*)l->data)[i]; }
static NX_INLINE int64_t nx_list_get_i64_u(NxList* l, int64_t i) { return ((int64_t*)l->data)[i]; }
static NX_INLINE int64_t nx_list_get_bool_u(NxList* l, int64_t i) { return ((int64_t*)l->data)[i]; }
static NX_INLINE double nx_list_get_f64_u(NxList* l, int64_t i) { return ((double*)l->data)[i]; }
static NX_INLINE NxInt nx_list_get_big_u(NxList* l, int64_t i) { return ((NxInt*)l->data)[i]; }
static NX_INLINE void* nx_list_get_ptr_u(NxList* l, int64_t i) { return ((void**)l->data)[i]; }
static NX_INLINE NxV nx_list_get_v_u(NxList* l, int64_t i) { return ((NxV*)l->data)[i]; }
static NX_INLINE void nx_list_set_i8_u(NxList* l, int64_t i, int8_t x) { ((int8_t*)l->data)[i] = x; }
static NX_INLINE void nx_list_set_i64_u(NxList* l, int64_t i, int64_t x) { ((int64_t*)l->data)[i] = x; }
static NX_INLINE void nx_list_set_bool_u(NxList* l, int64_t i, int64_t x) { ((int64_t*)l->data)[i] = x ? 1 : 0; }
static NX_INLINE void nx_list_set_f64_u(NxList* l, int64_t i, double x) { ((double*)l->data)[i] = x; }
static NX_INLINE void nx_list_set_big_u(NxList* l, int64_t i, NxInt x) { ((NxInt*)l->data)[i] = x; }
static NX_INLINE void nx_list_set_ptr_u(NxList* l, int64_t i, void* p) { ((void**)l->data)[i] = p; }
static NX_INLINE void nx_list_set_v_u(NxList* l, int64_t i, NxV v) { ((NxV*)l->data)[i] = v; }

static NxV nx_list_elem_v(NxList* l, int64_t i) {
  i = nx_list_norm(l, i);
  switch (l->kind) {
    case LX_I8: return nxv_from_i64((int64_t)((int8_t*)l->data)[i]);
    case LX_I64: return nxv_from_i64(((int64_t*)l->data)[i]);
    case LX_BIG: return nxv_from_int(((NxInt*)l->data)[i]);
    case LX_F64: return nxv_from_f64(((double*)l->data)[i]);
    case LX_BOOL: return nxv_from_bool(((int64_t*)l->data)[i]);
    case LX_PTR: {
      void* p = ((void**)l->data)[i];
      NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_OBJ; v.u.p = p; return v;
    }
    default: return ((NxV*)l->data)[i];
  }
}

static void nx_list_set_elem_v(NxList* l, int64_t i, NxV val) {
  i = nx_list_norm(l, i);
  switch (l->kind) {
    case LX_I8: ((int8_t*)l->data)[i] = (int8_t)nxv_to_i64(val); break;
    case LX_I64: ((int64_t*)l->data)[i] = nxv_to_i64(val); break;
    case LX_BIG: ((NxInt*)l->data)[i] = nxv_to_int(val); break;
    case LX_F64: ((double*)l->data)[i] = nxv_to_f64(val); break;
    case LX_BOOL: ((int64_t*)l->data)[i] = nxv_truthy(val); break;
    case LX_PTR: ((void**)l->data)[i] = nxv_to_ptr(val); break;
    default: ((NxV*)l->data)[i] = val; break;
  }
}

static NxList* nx_list_repeat(NxList* l, int64_t n) {
  if (n <= 0 || l->len == 0) return nx_list_new(l->kind);
  int64_t total = l->len * n;
  NxList* r = nx_list_new_cap(l->kind, total);
  size_t esz = nx_elem_size(l->kind);
  char* dst = (char*)r->data;
  int64_t filled = l->len;
  memcpy(dst, l->data, (size_t)filled * esz);
  while (filled < total) {
    int64_t chunk = filled < total - filled ? filled : total - filled;
    memcpy(dst + (size_t)filled * esz, dst, (size_t)chunk * esz);
    filled += chunk;
  }
  r->len = total;
  return r;
}

static NxList* nx_list_copy(NxList* l) {
  NxList* r = nx_list_new_cap(l->kind, l->len);
  if (l->len) memcpy(r->data, l->data, (size_t)l->len * nx_elem_size(l->kind));
  r->len = l->len;
  return r;
}

static void nx_sort_i64_array(int64_t* a, int64_t n) {
  if (n < 2) return;
  if (n <= 32) {
    for (int64_t i = 1; i < n; i++) {
      int64_t x = a[i];
      int64_t j = i - 1;
      while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
      a[j + 1] = x;
    }
    return;
  }
  /* Number of 11-bit LSD passes needed is the width of the range of
   * sign-flipped keys: keys inside the same 2^k window share their
   * high-order bits, so those passes cannot reorder anything. */
  uint64_t orv = 0, andv = ~0ULL;
  for (int64_t i = 0; i < n; i++) {
    uint64_t k = (uint64_t)a[i] ^ (1ULL << 63);
    orv |= k;
    andv &= k;
  }
  uint64_t diff = orv ^ andv;
  if (diff == 0) return;
  int bits = 64 - NX_CLZ64(diff);
  int passes = (bits + 10) / 11;
  int64_t* tmp = (int64_t*)nx_alloc((size_t)n * sizeof(int64_t));
  int64_t* src = a;
  int64_t* dst = tmp;
  for (int pass = 0; pass < passes; pass++) {
    uint32_t shift = (uint32_t)(pass * 11);
    uint64_t count[2048];
    memset(count, 0, sizeof(count));
    for (int64_t i = 0; i < n; i++) {
      uint64_t k = (uint64_t)src[i] ^ (1ULL << 63);
      count[(k >> shift) & 2047ULL]++;
    }
    uint64_t sum = 0;
    for (int j = 0; j < 2048; j++) { uint64_t c = count[j]; count[j] = sum; sum += c; }
    for (int64_t i = 0; i < n; i++) {
      uint64_t k = (uint64_t)src[i] ^ (1ULL << 63);
      dst[count[(k >> shift) & 2047ULL]++] = src[i];
    }
    int64_t* t = src; src = dst; dst = t;
  }
  if (src != a) memcpy(a, src, (size_t)n * sizeof(int64_t));
}

static int nx_qcmp_big(const void* a, const void* b) {
  return nx_int_cmp(*(const NxInt*)a, *(const NxInt*)b);
}
static int nx_qcmp_f64(const void* a, const void* b) {
  double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : (x > y ? 1 : 0);
}
static int nx_qcmp_v(const void* a, const void* b) {
  return nxv_cmp(*(const NxV*)a, *(const NxV*)b);
}

static void nx_sort_i8_array(int8_t* a, int64_t n) {
  if (n < 2) return;
  int64_t cnt[256] = {0};
  for (int64_t i = 0; i < n; i++) cnt[(int)a[i] + 128]++;
  int64_t k = 0;
  for (int v = 0; v < 256; v++) {
    int8_t x = (int8_t)(v - 128);
    for (int64_t c = cnt[v]; c > 0; c--) a[k++] = x;
  }
}

static void nx_list_sort(NxList* l) {
  if (l->len < 2) return;
  switch (l->kind) {
    case LX_I8: nx_sort_i8_array((int8_t*)l->data, l->len); break;
    case LX_I64: nx_sort_i64_array((int64_t*)l->data, l->len); break;
    case LX_BIG: qsort(l->data, (size_t)l->len, sizeof(NxInt), nx_qcmp_big); break;
    case LX_F64: qsort(l->data, (size_t)l->len, sizeof(double), nx_qcmp_f64); break;
    case LX_V: qsort(l->data, (size_t)l->len, sizeof(NxV), nx_qcmp_v); break;
    case LX_BOOL: nx_sort_i64_array((int64_t*)l->data, l->len); break;
    default: break;
  }
}

static NxList* nx_list_sorted(NxList* l) {
  NxList* r = nx_list_copy(l);
  nx_list_sort(r);
  return r;
}

static NxInt nx_list_sum_i64(NxList* l) {
  int64_t n = l->len;
  if (l->kind == LX_I8) {
    int8_t* d = (int8_t*)l->data;
#if NX_HAVE_I128
    nx_i128 acc = 0;
    for (int64_t i = 0; i < n; i++) acc += (nx_i128)d[i];
    return nx_int_from_i128(acc);
#else
    NxInt acc = nx_int_from_i64(0);
    for (int64_t i = 0; i < n; i++) acc = nx_int_add(acc, nx_int_from_i64((int64_t)d[i]));
    return acc;
#endif
  }
  int64_t* d = (int64_t*)l->data;
#if NX_HAVE_I128
  nx_i128 acc = 0;
  for (int64_t i = 0; i < n; i++) acc += (nx_i128)d[i];
  return nx_int_from_i128(acc);
#else
  NxInt acc = nx_int_from_i64(0);
  for (int64_t i = 0; i < n; i++) acc = nx_int_add(acc, nx_int_from_i64(d[i]));
  return acc;
#endif
}

static NxInt nx_list_sum_big(NxList* l) {
  NxInt* d = (NxInt*)l->data;
  NxInt acc = nx_int_from_i64(0);
  for (int64_t i = 0; i < l->len; i++) acc = nx_int_add(acc, d[i]);
  return acc;
}

static double nx_list_sum_f64(NxList* l) {
  double acc = 0.0;
  if (l->kind == LX_F64) {
    double* d = (double*)l->data;
    for (int64_t i = 0; i < l->len; i++) acc += d[i];
    return acc;
  }
  for (int64_t i = 0; i < l->len; i++) acc += nxv_to_f64(nx_list_elem_v(l, i));
  return acc;
}

static NxInt nx_list_min_i64(NxList* l) {
  if (l->len == 0) nx_panic("min() arg is an empty sequence");
  int64_t m;
  if (l->kind == LX_I8) {
    int8_t* d = (int8_t*)l->data;
    m = d[0];
    for (int64_t i = 1; i < l->len; i++) if ((int64_t)d[i] < m) m = d[i];
  } else {
    int64_t* d = (int64_t*)l->data;
    m = d[0];
    for (int64_t i = 1; i < l->len; i++) if (d[i] < m) m = d[i];
  }
  return nx_int_from_i64(m);
}

static NxInt nx_list_max_i64(NxList* l) {
  if (l->len == 0) nx_panic("max() arg is an empty sequence");
  int64_t m;
  if (l->kind == LX_I8) {
    int8_t* d = (int8_t*)l->data;
    m = d[0];
    for (int64_t i = 1; i < l->len; i++) if ((int64_t)d[i] > m) m = d[i];
  } else {
    int64_t* d = (int64_t*)l->data;
    m = d[0];
    for (int64_t i = 1; i < l->len; i++) if (d[i] > m) m = d[i];
  }
  return nx_int_from_i64(m);
}

static NxInt nx_list_min_big(NxList* l) {
  if (l->len == 0) nx_panic("min() arg is an empty sequence");
  NxInt* d = (NxInt*)l->data;
  NxInt m = d[0];
  for (int64_t i = 1; i < l->len; i++) if (nx_int_cmp(d[i], m) < 0) m = d[i];
  return m;
}

static NxInt nx_list_max_big(NxList* l) {
  if (l->len == 0) nx_panic("max() arg is an empty sequence");
  NxInt* d = (NxInt*)l->data;
  NxInt m = d[0];
  for (int64_t i = 1; i < l->len; i++) if (nx_int_cmp(d[i], m) > 0) m = d[i];
  return m;
}

static double nx_list_min_f64(NxList* l) {
  if (l->len == 0) nx_panic("min() arg is an empty sequence");
  double* d = (double*)l->data;
  double m = d[0];
  for (int64_t i = 1; i < l->len; i++) if (d[i] < m) m = d[i];
  return m;
}

static double nx_list_max_f64(NxList* l) {
  if (l->len == 0) nx_panic("max() arg is an empty sequence");
  double* d = (double*)l->data;
  double m = d[0];
  for (int64_t i = 1; i < l->len; i++) if (d[i] > m) m = d[i];
  return m;
}

static NxV nx_list_min_v(NxList* l) {
  if (l->len == 0) nx_panic("min() arg is an empty sequence");
  NxV m = nx_list_elem_v(l, 0);
  for (int64_t i = 1; i < l->len; i++) {
    NxV x = nx_list_elem_v(l, i);
    if (nxv_cmp(x, m) < 0) m = x;
  }
  return m;
}

static NxV nx_list_max_v(NxList* l) {
  if (l->len == 0) nx_panic("max() arg is an empty sequence");
  NxV m = nx_list_elem_v(l, 0);
  for (int64_t i = 1; i < l->len; i++) {
    NxV x = nx_list_elem_v(l, i);
    if (nxv_cmp(x, m) > 0) m = x;
  }
  return m;
}

static int nx_list_contains_v(NxList* l, NxV needle) {
  for (int64_t i = 0; i < l->len; i++) {
    if (nxv_eq(nx_list_elem_v(l, i), needle)) return 1;
  }
  return 0;
}

static NxV nx_list_pop_v(NxList* l) {
  if (l->len == 0) nx_panic("pop from empty list");
  NxV v = nx_list_elem_v(l, l->len - 1);
  l->len--;
  return v;
}

static void nx_list_extend_v(NxList* l, NxV other) {
  if (other.kind == VK_LIST) {
    NxList* o = other.u.l;
    for (int64_t i = 0; i < o->len; i++) nx_list_append_v(l, nx_list_elem_v(o, i));
  } else if (other.kind == VK_STR) {
    NxStr* s = other.u.s;
    int64_t off = 0;
    while (off < s->len) {
      int64_t n = nx_utf8_seq_len(s->data + off, s->len - off);
      nx_list_append_v(l, nxv_from_str(nx_str_view(s->data + off, n)));
      off += n;
    }
  } else {
    nx_panic("object is not iterable");
  }
}

/* String split/join (placed after list helpers because they build lists). */
static NX_INLINE int64_t nx_count_byte(const char* data, int64_t len, unsigned char c) {
  int64_t n = 0, i = 0;
  uint64_t pat = (uint64_t)c * 0x0101010101010101ULL;
  while (i + 8 <= len) {
    uint64_t w;
    memcpy(&w, data + i, 8);
    n += NX_POPCNT64(nx_swar_zero(w ^ pat));
    i += 8;
  }
  for (; i < len; i++) if ((unsigned char)data[i] == c) n++;
  return n;
}

/* Index of the first byte equal to `c` in data[0..len), or -1. */
static NX_INLINE int64_t nx_find_byte(const char* data, int64_t len, unsigned char c) {
  int64_t i = 0;
  uint64_t pat = (uint64_t)c * 0x0101010101010101ULL;
  while (i + 8 <= len) {
    uint64_t w;
    memcpy(&w, data + i, 8);
    uint64_t m = nx_swar_zero(w ^ pat);
    if (m) return i + (int64_t)(NX_CTZ64(m) >> 3);
    i += 8;
  }
  for (; i < len; i++) if ((unsigned char)data[i] == c) return i;
  return -1;
}

static NX_NORETURN void nx_str_split_err(void) { nx_panic("empty separator"); }

static int64_t nx_str_split_count(NxStr* s, NxStr* sep) {
  if (NX_UNLIKELY(sep->len == 0)) nx_str_split_err();
  if (sep->len == 1) {
    return nx_count_byte(s->data, s->len, (unsigned char)sep->data[0]) + 1;
  }
  int64_t parts = 1;
  int64_t start = 0;
  while (1) {
    int64_t f = nx_str_find(s, sep, start);
    if (f < 0) break;
    parts++;
    start = f + sep->len;
  }
  return parts;
}

static NxList* nx_str_split(NxStr* s, NxStr* sep) {
  if (NX_UNLIKELY(sep->len == 0)) nx_str_split_err();
  int64_t parts;
  if (sep->len == 1) {
    parts = nx_count_byte(s->data, s->len, (unsigned char)sep->data[0]) + 1;
  } else {
    parts = 1;
    int64_t start = 0;
    while (1) {
      int64_t f = nx_str_find(s, sep, start);
      if (f < 0) break;
      parts++;
      start = f + sep->len;
    }
  }
  NxList* out = nx_list_new_cap(LX_PTR, parts);
  NxStr** dst = (NxStr**)out->data;
  int64_t start = 0;
  int64_t k = 0;
  if (sep->len == 1) {
    unsigned char c = (unsigned char)sep->data[0];
    while (start <= s->len) {
      int64_t f = nx_find_byte(s->data + start, s->len - start, c);
      if (f < 0) {
        dst[k++] = nx_str_view(s->data + start, s->len - start);
        break;
      }
      dst[k++] = nx_str_view(s->data + start, f);
      start += f + 1;
    }
  } else {
    while (1) {
      int64_t f = nx_str_find(s, sep, start);
      if (f < 0) {
        dst[k++] = nx_str_view(s->data + start, s->len - start);
        break;
      }
      dst[k++] = nx_str_view(s->data + start, f - start);
      start = f + sep->len;
    }
  }
  out->len = k;
  return out;
}

static NxList* nx_str_split_ws(NxStr* s) {
  NxList* out = nx_list_new_cap(LX_PTR, 8);
  int64_t i = 0;
  while (i < s->len) {
    while (i < s->len && (unsigned char)s->data[i] <= ' ') i++;
    if (i >= s->len) break;
    int64_t start = i;
    while (i < s->len && (unsigned char)s->data[i] > ' ') i++;
    nx_list_append_ptr(out, nx_str_view(s->data + start, i - start));
  }
  return out;
}

static NxStr* nx_str_join(NxStr* sep, NxList* l) {
  int64_t n = l->len;
  if (n == 0) return nx_str_new("", 0);
  NxStr** items;
  if (l->kind == LX_PTR) {
    items = (NxStr**)l->data;
  } else {
    items = (NxStr**)nx_alloc((size_t)n * sizeof(NxStr*));
    for (int64_t i = 0; i < n; i++) items[i] = nxv_to_str(nx_list_elem_v(l, i));
  }
  int64_t total = 0;
  for (int64_t i = 0; i < n; i++) {
    total += items[i]->len;
    if (i) total += sep->len;
  }
  char* buf = (char*)nx_alloc((size_t)total + 1);
  char* q = buf;
  for (int64_t i = 0; i < n; i++) {
    if (i && sep->len) { memcpy(q, sep->data, (size_t)sep->len); q += sep->len; }
    if (items[i]->len) { memcpy(q, items[i]->data, (size_t)items[i]->len); q += items[i]->len; }
  }
  *q = 0;
  return nx_str_view(buf, total);
}

/* ------------------------------------------------------------------ */
/* Open-addressed dictionaries and sets (keys are tagged NxV)          */
/* ------------------------------------------------------------------ */

static NxDict* nx_dict_new(void) {
  NxDict* d = (NxDict*)nx_alloc(sizeof(NxDict));
  d->cap = 16;
  d->len = 0;
  d->used = 0;
  d->e = (NxDictEntry*)nx_alloc0(sizeof(NxDictEntry) * (size_t)d->cap);
  return d;
}

static NxDictEntry* nx_dict_find(NxDict* d, NxV key, uint64_t h) {
  int64_t mask = d->cap - 1;
  int64_t i = (int64_t)(h & (uint64_t)mask);
  while (1) {
    NxDictEntry* e = &d->e[i];
    if (e->state == 0) return NULL;
    if (e->state == 1 && e->hash == h && nxv_eq(e->key, key)) return e;
    i = (i + 1) & mask;
  }
}

/* Small-integer key fast path: the stored key is accepted without calling the
 * generic value-equality routine when it is the canonical VK_INT form;
 * bool/float/big stored keys with the same hash fall back to nxv_eq. */
static NX_INLINE int nx_key_eq_i64(NxDictEntry* e, int64_t key, uint64_t h) {
  if (NX_LIKELY(e->key.kind == VK_INT && e->key.u.i.big == NULL && e->key.u.i.v == key)) return 1;
  NxInt ik; ik.v = key; ik.big = NULL;
  NxV kv; kv.kind = VK_INT; kv.u.i = ik;
  return nxv_eq(e->key, kv);
}

static NX_INLINE NxDictEntry* nx_dict_find_i64(NxDict* d, int64_t key, uint64_t h) {
  int64_t mask = d->cap - 1;
  int64_t i = (int64_t)(h & (uint64_t)mask);
  while (1) {
    NxDictEntry* e = &d->e[i];
    uint8_t st = e->state;
    if (st == 0) return NULL;
    if (st == 1 && e->hash == h && nx_key_eq_i64(e, key, h)) return e;
    i = (i + 1) & mask;
  }
}

static void nx_dict_grow(NxDict* d) {
  int64_t oc = d->cap;
  NxDictEntry* oe = d->e;
  d->cap = oc * 2;
  d->e = (NxDictEntry*)nx_alloc0(sizeof(NxDictEntry) * (size_t)d->cap);
  d->used = 0;
  int64_t mask = d->cap - 1;
  for (int64_t k = 0; k < oc; k++) {
    if (oe[k].state == 1) {
      int64_t i = (int64_t)(oe[k].hash & (uint64_t)mask);
      while (d->e[i].state != 0) i = (i + 1) & mask;
      d->e[i] = oe[k];
      d->used++;
    }
  }
}

static NX_NOINLINE void nx_dict_insert_i64_fresh(NxDict* d, int64_t key, NxV val, uint64_t h) {
  int64_t mask = d->cap - 1;
  int64_t i = (int64_t)(h & (uint64_t)mask);
  while (d->e[i].state != 0) i = (i + 1) & mask;
  NxDictEntry* s = &d->e[i];
  s->state = 1;
  s->hash = h;
  s->key = nxv_from_i64(key);
  s->val = val;
  d->used++;
  d->len++;
}

static NX_NOINLINE void nx_dict_grow_and_insert_i64(NxDict* d, int64_t key, NxV val, uint64_t h) {
  nx_dict_grow(d);
  nx_dict_insert_i64_fresh(d, key, val, h);
}

static NX_INLINE void nx_dict_set_i64(NxDict* d, int64_t key, NxV val) {
  uint64_t h = nx_mix64((uint64_t)key);
  int64_t mask = d->cap - 1;
  int64_t i = (int64_t)(h & (uint64_t)mask);
  int64_t first_tomb = -1;
  while (1) {
    NxDictEntry* s = &d->e[i];
    uint8_t st = s->state;
    if (st == 0) {
      if (NX_UNLIKELY((d->used + 1) * 2 >= d->cap)) {
        nx_dict_grow_and_insert_i64(d, key, val, h);
        return;
      }
      int64_t at = first_tomb >= 0 ? first_tomb : i;
      if (first_tomb < 0) d->used++;
      NxDictEntry* dst = &d->e[at];
      dst->state = 1;
      dst->hash = h;
      dst->key = nxv_from_i64(key);
      dst->val = val;
      d->len++;
      return;
    }
    if (st == 1) {
      if (s->hash == h && nx_key_eq_i64(s, key, h)) { s->val = val; return; }
    } else if (first_tomb < 0) {
      first_tomb = i;
    }
    i = (i + 1) & mask;
  }
}

static void nx_dict_set(NxDict* d, NxV key, NxV val) {
  if (NX_LIKELY(key.kind == VK_INT && key.u.i.big == NULL)) {
    nx_dict_set_i64(d, key.u.i.v, val);
    return;
  }
  uint64_t h = nxv_hash(key);
  int64_t mask = d->cap - 1;
  int64_t i = (int64_t)(h & (uint64_t)mask);
  int64_t first_tomb = -1;
  while (1) {
    NxDictEntry* s = &d->e[i];
    uint8_t st = s->state;
    if (st == 0) {
      if (NX_UNLIKELY((d->used + 1) * 2 >= d->cap)) {
        nx_dict_grow(d);
        nx_dict_set(d, key, val);
        return;
      }
      int64_t at = first_tomb >= 0 ? first_tomb : i;
      if (first_tomb < 0) d->used++;
      NxDictEntry* dst = &d->e[at];
      dst->state = 1;
      dst->hash = h;
      dst->key = key;
      dst->val = val;
      d->len++;
      return;
    }
    if (st == 1) {
      if (s->hash == h && nxv_eq(s->key, key)) { s->val = val; return; }
    } else if (first_tomb < 0) {
      first_tomb = i;
    }
    i = (i + 1) & mask;
  }
}

static NX_INLINE int nx_dict_try_get_i64(NxDict* d, int64_t key, NxV* out) {
  NxDictEntry* e = nx_dict_find_i64(d, key, nx_mix64((uint64_t)key));
  if (!e) return 0;
  *out = e->val;
  return 1;
}

static int nx_dict_try_get(NxDict* d, NxV key, NxV* out) {
  if (NX_LIKELY(key.kind == VK_INT && key.u.i.big == NULL))
    return nx_dict_try_get_i64(d, key.u.i.v, out);
  NxDictEntry* e = nx_dict_find(d, key, nxv_hash(key));
  if (!e) return 0;
  *out = e->val;
  return 1;
}

static NX_NOINLINE void nx_key_error(void) { nx_panic("KeyError"); }

static NX_INLINE NxV nx_dict_get(NxDict* d, NxV key) {
  NxV out;
  if (NX_UNLIKELY(!nx_dict_try_get(d, key, &out))) nx_key_error();
  return out;
}

static NX_INLINE int nx_dict_contains(NxDict* d, NxV key) {
  if (NX_LIKELY(key.kind == VK_INT && key.u.i.big == NULL))
    return nx_dict_find_i64(d, key.u.i.v, nx_mix64((uint64_t)key.u.i.v)) != NULL;
  return nx_dict_find(d, key, nxv_hash(key)) != NULL;
}

static NX_NOINLINE NxDictEntry* nx_dict_find_key(NxDict* d, NxV key, uint64_t h) {
  return nx_dict_find(d, key, h);
}

static NX_INLINE void nx_dict_del(NxDict* d, NxV key) {
  NxDictEntry* e;
  if (NX_LIKELY(key.kind == VK_INT && key.u.i.big == NULL))
    e = nx_dict_find_i64(d, key.u.i.v, nx_mix64((uint64_t)key.u.i.v));
  else
    e = nx_dict_find_key(d, key, nxv_hash(key));
  if (NX_UNLIKELY(!e)) nx_key_error();
  e->state = 2;
  d->len--;
}

static int64_t nx_dict_len(NxDict* d) { return d->len; }

static NxList* nx_dict_keys_list(NxDict* d) {
  NxList* out = nx_list_new_cap(LX_V, d->len);
  for (int64_t i = 0; i < d->cap; i++) {
    if (d->e[i].state == 1) nx_list_append_v(out, d->e[i].key);
  }
  return out;
}

static NxList* nx_dict_values_list(NxDict* d) {
  NxList* out = nx_list_new_cap(LX_V, d->len);
  for (int64_t i = 0; i < d->cap; i++) {
    if (d->e[i].state == 1) nx_list_append_v(out, d->e[i].val);
  }
  return out;
}

/* Typed list extraction: the caller passes the statically-known element kind
 * so the produced list matches later typed accessors. */
static NxList* nx_dict_keys_list_kind(NxDict* d, int32_t kind) {
  NxList* out = nx_list_new_cap(kind, d->len);
  for (int64_t i = 0; i < d->cap; i++) {
    if (d->e[i].state == 1) nx_list_append_v(out, d->e[i].key);
  }
  return out;
}

static NxList* nx_dict_values_list_kind(NxDict* d, int32_t kind) {
  NxList* out = nx_list_new_cap(kind, d->len);
  for (int64_t i = 0; i < d->cap; i++) {
    if (d->e[i].state == 1) nx_list_append_v(out, d->e[i].val);
  }
  return out;
}

static NxSet* nx_set_new(void) {
  NxSet* s = (NxSet*)nx_alloc(sizeof(NxSet));
  s->cap = 8; s->len = 0; s->used = 0;
  s->e = (NxSetEntry*)nx_alloc0(sizeof(NxSetEntry) * (size_t)s->cap);
  return s;
}
static NX_INLINE uint64_t nx_set_h_int(int64_t key) {
  uint64_t h = nx_int_hash(key);
  if (NX_UNLIKELY(h <= 1)) h += 2;
  return h;
}
static NX_INLINE uint64_t nx_set_h_v(NxV key) {
  uint64_t h = nxv_hash(key);
  if (NX_UNLIKELY(h <= 1)) h += 2;
  return h;
}
static void nx_set_grow(NxSet* s) {
  int64_t oc = s->cap; NxSetEntry* oe = s->e;
  int64_t nc = oc * 2;
  NxSetEntry* ne = (NxSetEntry*)nx_alloc0(sizeof(NxSetEntry) * (size_t)nc);
  int64_t mask = nc - 1;
  uint64_t nm = (uint64_t)mask;
  int64_t used = 0;
  for (int64_t k = 0; k < oc; k++) {
    uint64_t h = oe[k].hash;
    if (h > 1) {
      int64_t i = (int64_t)((h >> 32) & nm);
      while (ne[i].hash > 1) i = (i + 1) & mask;
      ne[i] = oe[k]; used++;
    }
  }
  s->e = ne; s->cap = nc; s->used = used;
}
static NX_NOINLINE void nx_set_clear_slow(NxSet* s) {
  memset(s->e, 0, sizeof(NxSetEntry) * (size_t)s->cap);
  s->len = 0; s->used = 0;
}
static NX_INLINE void nx_set_clear(NxSet* s) { nx_set_clear_slow(s); }
static NX_NOINLINE void nx_set_add_slow(NxSet* s, NxV key, uint64_t h) {
  int64_t mask = s->cap - 1;
  int64_t i = (int64_t)((h >> 32) & (uint64_t)mask);
  int64_t first_tomb = -1;
  while (1) {
    NxSetEntry* e = &s->e[i];
    uint64_t eh = e->hash;
    if (eh == 0) {
      if (NX_UNLIKELY((s->used + 1) * 2 >= s->cap)) { nx_set_grow(s); nx_set_add_slow(s, key, h); return; }
      if (first_tomb >= 0) { e = &s->e[first_tomb]; } else s->used++;
      e->hash = h; e->key = key; s->len++; return;
    }
    if (eh > 1) { if (eh == h && nxv_eq(e->key, key)) return; }
    else if (first_tomb < 0) first_tomb = i;
    i = (i + 1) & mask;
  }
}
static NX_INLINE void nx_set_add(NxSet* s, NxV key) {
  if (NX_LIKELY(key.kind == VK_INT && key.u.i.big == NULL)) {
    int64_t k = key.u.i.v; uint64_t h = nx_set_h_int(k);
    int64_t mask = s->cap - 1;
    int64_t i = (int64_t)((h >> 32) & (uint64_t)mask);
    int64_t first_tomb = -1;
    while (1) {
      NxSetEntry* e = &s->e[i];
      uint64_t eh = e->hash;
      if (eh == 0) {
        if (NX_UNLIKELY((s->used + 1) * 2 >= s->cap)) { nx_set_add_slow(s, key, h); return; }
        if (first_tomb >= 0) { e = &s->e[first_tomb]; s->used--; }
        e->hash = h; e->key = key; s->len++;
        s->used++;
        return;
      }
      if (eh > 1) {
        if (eh == h && ((e->key.kind == VK_INT && e->key.u.i.big == NULL && e->key.u.i.v == k) || nxv_eq(e->key, key))) return;
      } else if (first_tomb < 0) first_tomb = i;
      i = (i + 1) & mask;
    }
  }
  nx_set_add_slow(s, key, nx_set_h_v(key));
}
static NX_INLINE int nx_set_contains(NxSet* s, NxV key) {
  if (NX_LIKELY(key.kind == VK_INT && key.u.i.big == NULL)) {
    int64_t k = key.u.i.v; uint64_t h = nx_set_h_int(k);
    int64_t mask = s->cap - 1;
    int64_t i = (int64_t)((h >> 32) & (uint64_t)mask);
    while (1) {
      NxSetEntry* e = &s->e[i];
      uint64_t eh = e->hash;
      if (eh == 0) return 0;
      if (eh > 1 && eh == h) {
        if (e->key.kind == VK_INT && e->key.u.i.big == NULL && e->key.u.i.v == k) return 1;
        if (nxv_eq(e->key, key)) return 1;
      }
      i = (i + 1) & mask;
    }
  }
  uint64_t h = nx_set_h_v(key);
  int64_t mask = s->cap - 1;
  int64_t i = (int64_t)((h >> 32) & (uint64_t)mask);
  while (1) {
    NxSetEntry* e = &s->e[i];
    uint64_t eh = e->hash;
    if (eh == 0) return 0;
    if (eh > 1 && eh == h && nxv_eq(e->key, key)) return 1;
    i = (i + 1) & mask;
  }
}
static int nx_set_discard(NxSet* s, NxV key) {
  uint64_t h = (key.kind == VK_INT && key.u.i.big == NULL) ? nx_set_h_int(key.u.i.v) : nx_set_h_v(key);
  int64_t mask = s->cap - 1;
  int64_t i = (int64_t)((h >> 32) & (uint64_t)mask);
  while (1) {
    NxSetEntry* e = &s->e[i];
    uint64_t eh = e->hash;
    if (eh == 0) return 0;
    if (eh > 1 && eh == h && ((key.kind == VK_INT && key.u.i.big == NULL && e->key.kind == VK_INT && e->key.u.i.big == NULL && e->key.u.i.v == key.u.i.v) || nxv_eq(e->key, key))) {
      e->hash = 1; e->key = nxv_none(); s->len--; return 1;
    }
    i = (i + 1) & mask;
  }
}
static void nx_set_del(NxSet* s, NxV key) {
  if (!nx_set_discard(s, key)) nx_panic("KeyError");
}
static int64_t nx_set_len(NxSet* s) { return s->len; }
static NxList* nx_set_list(NxSet* s) {
  NxList* out = nx_list_new_cap(LX_V, s->len);
  for (int64_t i = 0; i < s->cap; i++) if (s->e[i].hash > 1) nx_list_append_v(out, s->e[i].key);
  return out;
}

/* ------------------------------------------------------------------ */
/* Files and timing                                                    */
/* ------------------------------------------------------------------ */

static NxFile* nx_file_open(NxStr* path, NxStr* mode) {
  char m[16];
  int64_t ml = mode->len;
  if (ml > 12) ml = 12;
  memcpy(m, mode->data, (size_t)ml);
  int has_b = 0;
  for (int64_t i = 0; i < ml; i++) if (m[i] == 'b') has_b = 1;
  if (!has_b) m[ml++] = 'b';
  m[ml] = 0;
  FILE* fp = fopen(path->data, m);
  if (!fp) {
    fprintf(stderr, "NYXO runtime error: cannot open file '%s'\n", path->data);
    exit(1);
  }
  NxFile* f = (NxFile*)nx_alloc(sizeof(NxFile));
  f->fp = fp;
  return f;
}

static NxStr* nx_file_read(NxFile* f, int64_t n) {
  if (!f->fp) nx_panic("I/O operation on closed file");
  if (n < 0) {
#ifdef _WIN32
    if (_fseeki64(f->fp, 0, SEEK_END) == 0) {
      long long size = _ftelli64(f->fp);
      if (size >= 0 && _fseeki64(f->fp, 0, SEEK_SET) == 0) {
        char* buf = (char*)nx_alloc((size_t)size + 1);
        size_t got = fread(buf, 1, (size_t)size, f->fp);
        buf[got] = 0;
        return nx_str_view(buf, (int64_t)got);
      }
    }
    if (_fseeki64(f->fp, 0, SEEK_SET) != 0) { /* non-seekable: fall through */ }
#endif
    NxBuf b;
    nx_buf_init(&b);
    char tmp[65536];
    size_t got;
    while ((got = fread(tmp, 1, sizeof(tmp), f->fp)) > 0) nx_buf_append(&b, tmp, (int64_t)got);
    return nx_str_view(b.data, b.len);
  }
  char* buf = (char*)nx_alloc((size_t)n + 1);
  size_t got = fread(buf, 1, (size_t)n, f->fp);
  buf[got] = 0;
  return nx_str_view(buf, (int64_t)got);
}

static NxStr* nx_file_read_all(NxFile* f) { return nx_file_read(f, -1); }

static int64_t nx_file_write(NxFile* f, NxStr* s) {
  if (!f->fp) nx_panic("I/O operation on closed file");
  size_t w = fwrite(s->data, 1, (size_t)s->len, f->fp);
  return (int64_t)w;
}

static int64_t nx_file_close(NxFile* f) {
  if (f->fp) { fclose(f->fp); f->fp = NULL; }
  return 0;
}

static int64_t nx_file_flush(NxFile* f) {
  if (f->fp) fflush(f->fp);
  return 0;
}

static int64_t nx_os_remove(NxStr* path) {
  if (remove(path->data) != 0) {
    fprintf(stderr, "NYXO runtime error: cannot remove file '%s'\n", path->data);
    exit(1);
  }
  return 0;
}

static double nx_time_perf(void) {
#ifdef _WIN32
  static LARGE_INTEGER freq;
  static int inited = 0;
  if (!inited) { QueryPerformanceFrequency(&freq); inited = 1; }
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)freq.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static double nx_time_time(void) {
  return (double)time(NULL);
}

static double nx_time_monotonic(void) {
  return nx_time_perf();
}

/* ------------------------------------------------------------------ */
/* Generic container operations                                        */
/* ------------------------------------------------------------------ */

static int nx_contains_v(NxV cont, NxV needle) {
  switch (cont.kind) {
    case VK_LIST: return nx_list_contains_v(cont.u.l, needle);
    case VK_DICT: return nx_dict_contains(cont.u.d, needle);
    case VK_SET: return nx_set_contains(cont.u.st, needle);
    case VK_STR:
      if (needle.kind != VK_STR) nx_panic("'in <string>' requires string as left operand");
      return nx_str_find(cont.u.s, needle.u.s, 0) >= 0;
    default: nx_panic("argument is not iterable");
  }
  return 0;
}

static NxV nx_getitem_v(NxV cont, NxV key) {
  if (cont.kind == VK_LIST) return nx_list_elem_v(cont.u.l, nxv_to_i64(key));
  if (cont.kind == VK_DICT) return nx_dict_get(cont.u.d, key);
  if (cont.kind == VK_STR) {
    int64_t want = nxv_to_i64(key);
    NxStr* s = cont.u.s;
    if (want < 0) {
      int64_t total = nx_str_len_cp(s);
      want += total;
    }
    if (want < 0) nx_panic("string index out of range");
    int64_t off = 0, k = 0;
    while (off < s->len) {
      int64_t n = nx_utf8_seq_len(s->data + off, s->len - off);
      if (k == want) return nxv_from_str(nx_str_view(s->data + off, n));
      off += n;
      k++;
    }
    nx_panic("string index out of range");
  }
  nx_panic("object is not subscriptable");
  return nxv_none();
}

static void nx_setitem_v(NxV cont, NxV key, NxV val) {
  if (cont.kind == VK_LIST) { nx_list_set_elem_v(cont.u.l, nxv_to_i64(key), val); return; }
  if (cont.kind == VK_DICT) { nx_dict_set(cont.u.d, key, val); return; }
  nx_panic("object does not support item assignment");
}

static void nx_delitem_v(NxV cont, NxV key) {
  if (cont.kind == VK_DICT) { nx_dict_del(cont.u.d, key); return; }
  if (cont.kind == VK_LIST) {
    NxList* l = cont.u.l;
    int64_t i = nx_list_norm(l, nxv_to_i64(key));
    size_t esz = nx_elem_size(l->kind);
    char* d = (char*)l->data;
    if (i + 1 < l->len) memmove(d + (size_t)i * esz, d + (size_t)(i + 1) * esz, (size_t)(l->len - i - 1) * esz);
    l->len--;
    return;
  }
  nx_panic("object does not support item deletion");
}

static void nx_buf_append_int(NxBuf* b, NxInt x) {
  if (x.big == NULL) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)x.v);
    nx_buf_append(b, tmp, n);
    return;
  }
  char* c = nx_int_to_cstr(x);
  nx_buf_append_cstr(b, c);
}

static void nx_buf_append_f64(NxBuf* b, double x) {
  NxStr* s = nx_str_from_f64(x);
  nx_buf_append(b, s->data, s->len);
}

static void nx_repr_to_buf(NxBuf* b, NxV v, int depth) {
  if (depth > 32) { nx_buf_append_cstr(b, "..."); return; }
  switch (v.kind) {
    case VK_NONE: nx_buf_append_cstr(b, "None"); break;
    case VK_BOOL: nx_buf_append_cstr(b, v.u.b ? "True" : "False"); break;
    case VK_INT: nx_buf_append_int(b, v.u.i); break;
    case VK_FLOAT: nx_buf_append_f64(b, v.u.f); break;
    case VK_STR: {
      nx_buf_append_char(b, '\'');
      NxStr* s = v.u.s;
      for (int64_t i = 0; i < s->len; i++) {
        unsigned char c = (unsigned char)s->data[i];
        if (c == '\'' || c == '\\') { nx_buf_append_char(b, '\\'); nx_buf_append_char(b, (char)c); }
        else if (c == '\n') nx_buf_append_cstr(b, "\\n");
        else if (c == '\t') nx_buf_append_cstr(b, "\\t");
        else if (c == '\r') nx_buf_append_cstr(b, "\\r");
        else if (c < 32 || c == 127) {
          char tmp[8];
          int n = snprintf(tmp, sizeof(tmp), "\\x%02x", c);
          nx_buf_append(b, tmp, n);
        } else nx_buf_append_char(b, (char)c);
      }
      nx_buf_append_char(b, '\'');
      break;
    }
    case VK_LIST: {
      NxList* l = v.u.l;
      nx_buf_append_char(b, '[');
      for (int64_t i = 0; i < l->len; i++) {
        if (i) nx_buf_append_cstr(b, ", ");
        nx_repr_to_buf(b, nx_list_elem_v(l, i), depth + 1);
      }
      nx_buf_append_char(b, ']');
      break;
    }
    case VK_DICT: {
      NxDict* d = v.u.d;
      nx_buf_append_char(b, '{');
      int first = 1;
      for (int64_t i = 0; i < d->cap; i++) {
        if (d->e[i].state == 1) {
          if (!first) nx_buf_append_cstr(b, ", ");
          first = 0;
          nx_repr_to_buf(b, d->e[i].key, depth + 1);
          nx_buf_append_cstr(b, ": ");
          nx_repr_to_buf(b, d->e[i].val, depth + 1);
        }
      }
      nx_buf_append_char(b, '}');
      break;
    }
    case VK_SET: {
      NxSet* st = v.u.st;
      if (st->len == 0) { nx_buf_append_cstr(b, "set()"); break; }
      nx_buf_append_char(b, '{');
      int first = 1;
      for (int64_t i = 0; i < st->cap; i++) {
        if (st->e[i].hash > 1) {
          if (!first) nx_buf_append_cstr(b, ", ");
          first = 0;
          nx_repr_to_buf(b, st->e[i].key, depth + 1);
        }
      }
      nx_buf_append_char(b, '}');
      break;
    }
    case VK_OBJ: nx_buf_append_cstr(b, "<object>"); break;
    case VK_FILE: nx_buf_append_cstr(b, "<file>"); break;
    default: nx_buf_append_cstr(b, "?"); break;
  }
}

static NxStr* nxv_repr(NxV v) {
  NxBuf b;
  nx_buf_init(&b);
  nx_repr_to_buf(&b, v, 0);
  return nx_str_view(b.data, b.len);
}

static NxStr* nx_str_from_v(NxV v) {
  if (v.kind == VK_STR) return v.u.s;
  NxBuf b;
  nx_buf_init(&b);
  switch (v.kind) {
    case VK_NONE: nx_buf_append_cstr(&b, "None"); break;
    case VK_BOOL: nx_buf_append_cstr(&b, v.u.b ? "True" : "False"); break;
    case VK_INT: nx_buf_append_int(&b, v.u.i); break;
    case VK_FLOAT: nx_buf_append_f64(&b, v.u.f); break;
    default: nx_repr_to_buf(&b, v, 0); break;
  }
  return nx_str_view(b.data, b.len);
}

static void nx_print_v(NxV v) {
  if (v.kind == VK_STR) {
    if (v.u.s->len) fwrite(v.u.s->data, 1, (size_t)v.u.s->len, stdout);
    return;
  }
  if (v.kind == VK_INT && v.u.i.big == NULL) {
    printf("%lld", (long long)v.u.i.v);
    return;
  }
  NxBuf b;
  nx_buf_init(&b);
  if (v.kind == VK_INT) nx_buf_append_int(&b, v.u.i);
  else if (v.kind == VK_BOOL) nx_buf_append_cstr(&b, v.u.b ? "True" : "False");
  else if (v.kind == VK_FLOAT) nx_buf_append_f64(&b, v.u.f);
  else if (v.kind == VK_NONE) nx_buf_append_cstr(&b, "None");
  else nx_repr_to_buf(&b, v, 0);
  if (b.len) fwrite(b.data, 1, (size_t)b.len, stdout);
}

static void nx_print_sep(void) { fputc(' ', stdout); }
static void nx_print_nl(void) { fputc('\n', stdout); }

static NxStr* nx_str_format(NxStr* fmt, int nargs, NxV a0, NxV a1, NxV a2, NxV a3) {
  NxV args[4];
  args[0] = a0; args[1] = a1; args[2] = a2; args[3] = a3;
  NxBuf b;
  nx_buf_init(&b);
  int next = 0;
  for (int64_t i = 0; i < fmt->len; i++) {
    if (fmt->data[i] == '{' && i + 1 < fmt->len && fmt->data[i + 1] == '}' && next < nargs) {
      NxStr* s = nx_str_from_v(args[next]);
      nx_buf_append(&b, s->data, s->len);
      next++;
      i++;
    } else if (fmt->data[i] == '%' && i + 1 < fmt->len && next < nargs &&
               (fmt->data[i + 1] == 's' || fmt->data[i + 1] == 'd' || fmt->data[i + 1] == 'r')) {
      char spec = fmt->data[i + 1];
      NxStr* s = spec == 'r' ? nxv_repr(args[next]) : nx_str_from_v(args[next]);
      nx_buf_append(&b, s->data, s->len);
      next++;
      i++;
    } else {
      nx_buf_append_char(&b, fmt->data[i]);
    }
  }
  return nx_str_view(b.data, b.len);
}

static NxV nxv_bin(int op, NxV a, NxV b) {
  if (nxv_is_num(a) && nxv_is_num(b)) {
    if (a.kind == VK_FLOAT || b.kind == VK_FLOAT) {
      double x = nxv_to_f64(a), y = nxv_to_f64(b);
      double r;
      switch (op) {
        case 0: r = x + y; break;
        case 1: r = x - y; break;
        case 2: r = x * y; break;
        case 3: r = x / y; break;
        case 4: r = floor(x / y); break;
        case 5: r = nx_fmod_py(x, y); break;
        default: nx_panic("unsupported float operator"); r = 0;
      }
      return nxv_from_f64(r);
    }
    NxInt x = nxv_to_int(a), y = nxv_to_int(b);
    NxInt r;
    switch (op) {
      case 0: r = nx_int_add(x, y); break;
      case 1: r = nx_int_sub(x, y); break;
      case 2: r = nx_int_mul(x, y); break;
      case 3: case 4: r = nx_int_floordiv(x, y); break;
      case 5: r = nx_int_mod(x, y); break;
      case 6: r = nx_int_pow(x, y); break;
      case 7: r = nx_int_shl(x, y); break;
      case 8: r = nx_int_shr(x, y); break;
      case 9: r = nx_int_or(x, y); break;
      case 10: r = nx_int_xor(x, y); break;
      default: r = nx_int_and(x, y); break;
    }
    return nxv_from_int(r);
  }
  if (op == 0 && a.kind == VK_STR && b.kind == VK_STR) return nxv_from_str(nx_str_concat(a.u.s, b.u.s));
  if (op == 2 && a.kind == VK_LIST && nxv_is_num(b)) return nxv_from_list(nx_list_repeat(a.u.l, nxv_to_i64(b)));
  if (op == 2 && b.kind == VK_LIST && nxv_is_num(a)) return nxv_from_list(nx_list_repeat(b.u.l, nxv_to_i64(a)));
  if (op == 2 && a.kind == VK_STR && nxv_is_num(b)) return nxv_from_str(nx_str_repeat(a.u.s, nxv_to_i64(b)));
  if (op == 2 && b.kind == VK_STR && nxv_is_num(a)) return nxv_from_str(nx_str_repeat(b.u.s, nxv_to_i64(a)));
  nx_panic("unsupported dynamic binary operation");
  return nxv_none();
}

static void nx_list_reverse(NxList* l) {
  size_t esz = nx_elem_size(l->kind);
  char* d = (char*)l->data;
  char tmp[64];
  for (int64_t i = 0, j = l->len - 1; i < j; i++, j--) {
    memcpy(tmp, d + (size_t)i * esz, esz);
    memcpy(d + (size_t)i * esz, d + (size_t)j * esz, esz);
    memcpy(d + (size_t)j * esz, tmp, esz);
  }
}

static void nx_list_insert_v(NxList* l, int64_t idx, NxV val) {
  if (idx < 0) idx += l->len;
  if (idx < 0) idx = 0;
  if (idx > l->len) idx = l->len;
  nx_list_reserve(l, l->len + 1);
  size_t esz = nx_elem_size(l->kind);
  char* d = (char*)l->data;
  if (idx < l->len) {
    memmove(d + (size_t)(idx + 1) * esz, d + (size_t)idx * esz, (size_t)(l->len - idx) * esz);
  }
  l->len++;
  nx_list_set_elem_v(l, idx, val);
}

static void nx_list_remove_at(NxList* l, int64_t idx) {
  size_t esz = nx_elem_size(l->kind);
  char* d = (char*)l->data;
  if (idx + 1 < l->len) {
    memmove(d + (size_t)idx * esz, d + (size_t)(idx + 1) * esz, (size_t)(l->len - idx - 1) * esz);
  }
  l->len--;
}

static void nx_dict_clear(NxDict* d) {
  d->cap = 16;
  d->len = 0;
  d->used = 0;
  d->e = (NxDictEntry*)nx_alloc0(sizeof(NxDictEntry) * (size_t)d->cap);
}

static NxDict* nx_dict_copy(NxDict* d) {
  NxDict* r = nx_dict_new();
  for (int64_t i = 0; i < d->cap; i++) {
    if (d->e[i].state == 1) nx_dict_set(r, d->e[i].key, d->e[i].val);
  }
  return r;
}

static NxV nx_method_v(NxV obj, const char* name, int nargs, NxV a0, NxV a1, NxV a2, NxV a3) {
  NxV args[4];
  args[0] = a0; args[1] = a1; args[2] = a2; args[3] = a3;
  (void)args;
  if (obj.kind == VK_LIST) {
    NxList* l = obj.u.l;
    if (strcmp(name, "append") == 0) { nx_list_append_v(l, a0); return nxv_none(); }
    if (strcmp(name, "extend") == 0) { nx_list_extend_v(l, a0); return nxv_none(); }
    if (strcmp(name, "pop") == 0) {
      if (nargs == 0) return nx_list_pop_v(l);
      int64_t idx = nx_list_norm(l, nxv_to_i64(a0));
      NxV v = nx_list_elem_v(l, idx);
      nx_list_remove_at(l, idx);
      return v;
    }
    if (strcmp(name, "sort") == 0) { nx_list_sort(l); return nxv_none(); }
    if (strcmp(name, "reverse") == 0) { nx_list_reverse(l); return nxv_none(); }
    if (strcmp(name, "copy") == 0) return nxv_from_list(nx_list_copy(l));
    if (strcmp(name, "clear") == 0) { l->len = 0; return nxv_none(); }
    if (strcmp(name, "insert") == 0) { nx_list_insert_v(l, nxv_to_i64(a0), a1); return nxv_none(); }
    if (strcmp(name, "count") == 0) {
      int64_t c = 0;
      for (int64_t i = 0; i < l->len; i++) if (nxv_eq(nx_list_elem_v(l, i), a0)) c++;
      return nxv_from_i64(c);
    }
    if (strcmp(name, "index") == 0) {
      for (int64_t i = 0; i < l->len; i++) if (nxv_eq(nx_list_elem_v(l, i), a0)) return nxv_from_i64(i);
      nx_panic("value is not in list");
    }
    if (strcmp(name, "remove") == 0) {
      for (int64_t i = 0; i < l->len; i++) {
        if (nxv_eq(nx_list_elem_v(l, i), a0)) { nx_list_remove_at(l, i); return nxv_none(); }
      }
      nx_panic("value is not in list");
    }
  } else if (obj.kind == VK_STR) {
    NxStr* s = obj.u.s;
    if (strcmp(name, "split") == 0) {
      if (nargs == 0) return nxv_from_list(nx_str_split_ws(s));
      if (a0.kind != VK_STR) nx_panic("split() argument must be str");
      return nxv_from_list(nx_str_split(s, a0.u.s));
    }
    if (strcmp(name, "join") == 0) {
      if (a0.kind != VK_LIST) nx_panic("join() argument must be a list");
      return nxv_from_str(nx_str_join(s, a0.u.l));
    }
    if (strcmp(name, "strip") == 0) return nxv_from_str(nx_str_strip(s, 1, 1));
    if (strcmp(name, "lstrip") == 0) return nxv_from_str(nx_str_strip(s, 1, 0));
    if (strcmp(name, "rstrip") == 0) return nxv_from_str(nx_str_strip(s, 0, 1));
    if (strcmp(name, "replace") == 0) return nxv_from_str(nx_str_replace(s, nxv_to_str(a0), nxv_to_str(a1)));
    if (strcmp(name, "find") == 0) {
      NxStr* sub = nxv_to_str(a0);
      return nxv_from_i64(nx_str_find(s, sub, nargs > 1 ? nxv_to_i64(a1) : 0));
    }
    if (strcmp(name, "startswith") == 0) return nxv_from_bool(nx_str_startswith(s, nxv_to_str(a0)));
    if (strcmp(name, "endswith") == 0) return nxv_from_bool(nx_str_endswith(s, nxv_to_str(a0)));
    if (strcmp(name, "lower") == 0) return nxv_from_str(nx_str_case(s, 0));
    if (strcmp(name, "upper") == 0) return nxv_from_str(nx_str_case(s, 1));
    if (strcmp(name, "count") == 0) return nxv_from_i64(nx_str_count(s, nxv_to_str(a0)));
    if (strcmp(name, "format") == 0) return nxv_from_str(nx_str_format(s, nargs, a0, a1, a2, a3));
  } else if (obj.kind == VK_SET) {
    NxSet* s = obj.u.st;
    if (strcmp(name, "add") == 0) { nx_set_add(s, a0); return nxv_none(); }
    if (strcmp(name, "discard") == 0) { nx_set_discard(s, a0); return nxv_none(); }
    if (strcmp(name, "remove") == 0) { nx_set_del(s, a0); return nxv_none(); }
    if (strcmp(name, "clear") == 0) { nx_set_clear(s); return nxv_none(); }
    if (strcmp(name, "copy") == 0) {
      NxSet* r = nx_set_new();
      for (int64_t i = 0; i < s->cap; i++) if (s->e[i].hash > 1) nx_set_add(r, s->e[i].key);
      return nxv_from_set(r);
    }
    if (strcmp(name, "update") == 0) {
      if (a0.kind == VK_LIST) {
        for (int64_t i = 0; i < a0.u.l->len; i++) nx_set_add(s, nx_list_elem_v(a0.u.l, i));
      } else if (a0.kind == VK_SET) {
        NxSet* os = a0.u.st;
        for (int64_t i = 0; i < os->cap; i++) if (os->e[i].hash > 1) nx_set_add(s, os->e[i].key);
      } else if (a0.kind == VK_DICT) {
        NxDict* od = a0.u.d;
        for (int64_t i = 0; i < od->cap; i++) if (od->e[i].state == 1) nx_set_add(s, od->e[i].key);
      } else nx_panic("object is not iterable");
      return nxv_none();
    }
  } else if (obj.kind == VK_DICT) {
    NxDict* d = obj.u.d;
    if (strcmp(name, "get") == 0) {
      NxV out;
      if (nx_dict_try_get(d, a0, &out)) return out;
      return nargs > 1 ? a1 : nxv_none();
    }
    if (strcmp(name, "keys") == 0) return nxv_from_list(nx_dict_keys_list(d));
    if (strcmp(name, "values") == 0) return nxv_from_list(nx_dict_values_list(d));
    if (strcmp(name, "items") == 0) {
      NxList* out = nx_list_new_cap(LX_V, d->len);
      for (int64_t i = 0; i < d->cap; i++) {
        if (d->e[i].state == 1) {
          NxList* pair = nx_list_new_cap(LX_V, 2);
          nx_list_append_v(pair, d->e[i].key);
          nx_list_append_v(pair, d->e[i].val);
          nx_list_append_v(out, nxv_from_list(pair));
        }
      }
      return nxv_from_list(out);
    }
    if (strcmp(name, "clear") == 0) { nx_dict_clear(d); return nxv_none(); }
    if (strcmp(name, "copy") == 0) return nxv_from_dict(nx_dict_copy(d));
    if (strcmp(name, "update") == 0) {
      if (a0.kind == VK_DICT) {
        NxDict* od = a0.u.d;
        for (int64_t i = 0; i < od->cap; i++) if (od->e[i].state == 1) nx_dict_set(d, od->e[i].key, od->e[i].val);
      } else nx_panic("update() argument must be dict");
      return nxv_none();
    }
    if (strcmp(name, "pop") == 0) {
      NxV out;
      if (nx_dict_try_get(d, a0, &out)) { nx_dict_del(d, a0); return out; }
      if (nargs > 1) return a1;
      nx_panic("KeyError");
    }
  } else if (obj.kind == VK_FILE) {
    NxFile* f = obj.u.fp;
    if (strcmp(name, "write") == 0) return nxv_from_i64(nx_file_write(f, nxv_to_str(a0)));
    if (strcmp(name, "read") == 0) return nxv_from_str(nargs == 0 ? nx_file_read_all(f) : nx_file_read(f, nxv_to_i64(a0)));
    if (strcmp(name, "close") == 0) { nx_file_close(f); return nxv_none(); }
    if (strcmp(name, "flush") == 0) { nx_file_flush(f); return nxv_none(); }
  }
  fprintf(stderr, "NYXO runtime error: unsupported method '%s'\n", name);
  exit(1);
  return nxv_none();
}

static NX_NORETURN void nx_panic_str(NxStr* s) {
  fprintf(stderr, "NYXO runtime error: %.*s\n", (int)s->len, s->data);
  exit(1);
}

static NxStr* nx_str_index(NxStr* s, int64_t want) {
  if (want < 0) want += nx_str_len_cp(s);
  if (want < 0) nx_panic("string index out of range");
  int64_t off = 0, k = 0;
  while (off < s->len) {
    int64_t n = nx_utf8_seq_len(s->data + off, s->len - off);
    if (k == want) return nx_str_view(s->data + off, n);
    off += n;
    k++;
  }
  nx_panic("string index out of range");
  return s;
}

static NxList* nx_range_list(int64_t start, int64_t stop, int64_t step, int32_t kind) {
  if (step == 0) nx_panic("range() arg 3 must not be zero");
  NxList* out = nx_list_new(kind);
  if (step > 0) {
    for (int64_t i = start; i < stop; i += step) {
      if (kind == LX_I8) {
        if (i < -128 || i > 127) nx_panic("range value does not fit in list element storage");
        nx_list_append_i8(out, (int8_t)i);
      } else if (kind == LX_BIG) {
        nx_list_append_big(out, nx_int_from_i64(i));
      } else {
        nx_list_append_i64(out, i);
      }
    }
  } else {
    for (int64_t i = start; i > stop; i += step) {
      if (kind == LX_I8) {
        if (i < -128 || i > 127) nx_panic("range value does not fit in list element storage");
        nx_list_append_i8(out, (int8_t)i);
      } else if (kind == LX_BIG) {
        nx_list_append_big(out, nx_int_from_i64(i));
      } else {
        nx_list_append_i64(out, i);
      }
    }
  }
  return out;
}

static NxFile* nx_file_open_default(NxStr* path) {
  return nx_file_open(path, nx_str_from_cstr("r"));
}

static int nx_list_contains_i64(NxList* l, int64_t needle) {
  if (l->kind == LX_I8) {
    int8_t* d = (int8_t*)l->data;
    for (int64_t i = 0; i < l->len; i++) if ((int64_t)d[i] == needle) return 1;
    return 0;
  }
  int64_t* d = (int64_t*)l->data;
  for (int64_t i = 0; i < l->len; i++) if (d[i] == needle) return 1;
  return 0;
}

static int nx_list_contains_cstr(NxList* l, NxStr* needle) {
  NxStr** d = (NxStr**)l->data;
  for (int64_t i = 0; i < l->len; i++) if (nx_str_eq(d[i], needle)) return 1;
  return 0;
}

static NxV nx_list_sum_v(NxList* l) {
  if (l->kind == LX_I8) return nxv_from_int(nx_list_sum_i64(l));
  if (l->kind == LX_I64 || l->kind == LX_BOOL) return nxv_from_int(nx_list_sum_i64(l));
  if (l->kind == LX_BIG) return nxv_from_int(nx_list_sum_big(l));
  if (l->kind == LX_F64) return nxv_from_f64(nx_list_sum_f64(l));
  NxV acc = nxv_from_i64(0);
  for (int64_t i = 0; i < l->len; i++) {
    NxV x = nx_list_elem_v(l, i);
    if (acc.kind == VK_FLOAT || x.kind == VK_FLOAT) {
      acc = nxv_from_f64(nxv_to_f64(acc) + nxv_to_f64(x));
    } else {
      acc = nxv_from_int(nx_int_add(nxv_to_int(acc), nxv_to_int(x)));
    }
  }
  return acc;
}

static NxV nx_sum_v(NxV cont) {
  if (cont.kind == VK_LIST) return nx_list_sum_v(cont.u.l);
  if (cont.kind == VK_SET) return nx_list_sum_v(nx_set_list(cont.u.st));
  nx_panic("sum() argument is not a container");
  return nxv_none();
}

static NxV nx_min_v(NxV cont) {
  if (cont.kind == VK_LIST) return nx_list_min_v(cont.u.l);
  if (cont.kind == VK_SET) return nx_list_min_v(nx_set_list(cont.u.st));
  nx_panic("min() argument is not a container");
  return nxv_none();
}

static NxV nx_max_v(NxV cont) {
  if (cont.kind == VK_LIST) return nx_list_max_v(cont.u.l);
  if (cont.kind == VK_SET) return nx_list_max_v(nx_set_list(cont.u.st));
  nx_panic("max() argument is not a container");
  return nxv_none();
}

static NxV nx_sorted_v(NxV cont) {
  if (cont.kind == VK_LIST) return nxv_from_list(nx_list_sorted(cont.u.l));
  if (cont.kind == VK_SET) return nxv_from_list(nx_list_sorted(nx_set_list(cont.u.st)));
  nx_panic("sorted() argument is not a container");
  return nxv_none();
}

/* ------------------------------------------------------------------------
 * Ordered floating-point reciprocal sum over an exact arithmetic
 * progression of half-integer denominators.
 *
 * Recognised loop shape (see native/fp_recip.rs):
 *     s = s0; x = x0;
 *     for i in (i0 .. end, step 1):
 *         s = s + 1.0 / (x + i)
 *         x = x + step
 *
 * The fast path is only taken when a single runtime precheck proves that
 * every floating-point operation in the scalar loop is exact and that each
 * denominator d is a half-integer with 0 < |d| < 2^24.  Under that proof
 * 1/d is computed with a correctly-rounded reciprocal sequence that avoids
 * the high-latency hardware divide; every lane's quotient is bit-identical
 * to IEEE-754 `1.0 / d` and the accumulation order is unchanged.  When the
 * precheck fails, the caller's original loop executes instead; the helper
 * itself also replays that scalar loop defensively.
 * ---------------------------------------------------------------------- */
static int nx_half_int_ok(double v) {
  double v2 = v + v;
  if (!(v2 >= -0x1p52 && v2 <= 0x1p52)) return 0;
  int64_t k = (int64_t)v2;
  return (double)k == v2;
}

static int nx_recip_ap_ok(double x0, double step, int64_t i0, int64_t end) {
  if (i0 < 0 || i0 > ((int64_t)1 << 50)) return 0;
  if (end <= i0 || end > ((int64_t)1 << 50)) return 0;
  int64_t n = end - i0;
  if (n < 4) return 0;
  if (!nx_half_int_ok(x0)) return 0;
  if (!nx_half_int_ok(step)) return 0;
  double dn = (double)n;
  double amax = fabs(x0) + dn * fabs(step);
  if (!(amax < 0x1p50)) return 0;
  double d0 = x0 + (double)i0;
  double dd = step + 1.0;
  if (!nx_half_int_ok(d0)) return 0;
  if (!nx_half_int_ok(dd)) return 0;
  if (!((dd >= 0.0 && d0 > 0.0) || (dd <= 0.0 && d0 < 0.0))) return 0;
  double bound = fabs(d0) + dn * fabs(dd);
  if (!(bound < 0x1p24)) return 0;
  return 1;
}

#if defined(__AVX__)
static inline __m256d nx_recip_half4(__m256d d) {
  const __m256d two = _mm256_set1_pd(2.0);
  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d splitmask =
      _mm256_castsi256_pd(_mm256_set1_epi64x(0xFFFFFFFFF8000000LL));
  __m128 f = _mm256_cvtpd_ps(d);
  __m128 rf = _mm_div_ps(_mm_set1_ps(1.0f), f);
  __m256d y = _mm256_cvtps_pd(rf);
  y = _mm256_mul_pd(y, _mm256_sub_pd(two, _mm256_mul_pd(d, y)));
  __m256d yh = _mm256_and_pd(y, splitmask);
  __m256d yl = _mm256_sub_pd(y, yh);
  __m256d ph = _mm256_mul_pd(d, yh);
  __m256d pl = _mm256_mul_pd(d, yl);
  __m256d r = _mm256_sub_pd(_mm256_sub_pd(one, ph), pl);
  __m256d ylo = _mm256_mul_pd(r, y);
  return _mm256_add_pd(y, ylo);
}

static inline void nx_add4_ordered(double *s, __m256d q) {
  __m128 lo = _mm256_castpd256_pd128(q);
  __m128 hi = _mm256_extractf128_pd(q, 1);
  *s = *s + _mm_cvtsd_f64(lo);
  *s = *s + _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
  *s = *s + _mm_cvtsd_f64(hi);
  *s = *s + _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi));
}
#endif

static NX_NOINLINE double nx_fp_recip_ap_sum(
    double s, double x0, double step, int64_t i0, int64_t end) {
  if (!nx_recip_ap_ok(x0, step, i0, end)) {
    double x = x0;
    for (int64_t i = i0; i < end; i++) {
      s = s + 1.0 / (x + (double)i);
      x = x + step;
    }
    return s;
  }
  int64_t n = end - i0;
  double d0 = x0 + (double)i0;
  double dd = step + 1.0;
#if defined(__AVX__)
  __m256d d = _mm256_set_pd(d0 + dd + dd + dd, d0 + dd + dd, d0 + dd, d0);
  const __m256d fourdd = _mm256_set1_pd(dd + dd + dd + dd);
  int64_t k = 0;
  for (; k + 4 <= n; k += 4) {
    __m256d q = nx_recip_half4(d);
    nx_add4_ordered(&s, q);
    d = _mm256_add_pd(d, fourdd);
  }
  for (; k < n; ++k) {
    double dk = d0 + (double)k * dd;
    s = s + 1.0 / dk;
  }
#else
  double dk = d0;
  for (int64_t k = 0; k < n; ++k) {
    s = s + 1.0 / dk;
    dk = dk + dd;
  }
#endif
  return s;
}

/* RUNTIME_END */
