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
typedef struct NxTensor NxTensor;

typedef enum {
  VK_NONE = 0, VK_BOOL, VK_INT, VK_FLOAT, VK_STR,
  VK_LIST, VK_DICT, VK_SET, VK_OBJ, VK_FILE, VK_TENSOR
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
    NxTensor* t;
  } u;
} NxV;

enum { LX_I64 = 1, LX_BIG = 2, LX_F64 = 3, LX_BOOL = 4, LX_PTR = 5, LX_V = 6, LX_I8 = 7, LX_TUPLE = 8 };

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

/* ------------------------------------------------------------------ */
/* Exact shortest round-trip float formatting (CPython / Rust styles)  */
/* ------------------------------------------------------------------ */

/* Shortest significant-digit string D (no decimal point) and exponent E
   with |a| = D[0].D[1..] * 10^E for a finite, positive, non-zero double.
   printf("%.*e") is correctly rounded, so the first precision that parses
   back to the same double gives the shortest round-trip representation. */
static void nxt_f64_digits(double a, char* digits, int* exp10) {
  char buf[64];
  int q;
  for (q = 0; q <= 16; q++) {
    char* ep;
    char* p;
    int len = 0;
    snprintf(buf, sizeof(buf), "%.*e", q, a);
    if (strtod(buf, NULL) == a) {
      ep = strchr(buf, 'e');
      if (!ep) ep = buf + strlen(buf);
      for (p = buf; p < ep; p++) {
        if (*p >= '0' && *p <= '9') digits[len++] = *p;
      }
      while (len > 1 && digits[len - 1] == '0') len--;
      digits[len] = 0;
      *exp10 = *ep ? atoi(ep + 1) : 0;
      return;
    }
  }
  snprintf(buf, sizeof(buf), "%.17e", a);
  {
    char* ep = strchr(buf, 'e');
    char* p;
    int len = 0;
    if (!ep) ep = buf + strlen(buf);
    for (p = buf; p < ep; p++) {
      if (*p >= '0' && *p <= '9') digits[len++] = *p;
    }
    digits[len] = 0;
    *exp10 = *ep ? atoi(ep + 1) : 0;
  }
}

/* Render digits in positional notation: D[0].D[1..] * 10^E. */
static int nxt_f64_positional(char* out, const char* digits, int exp10) {
  int len = (int)strlen(digits);
  int n = 0;
  int i;
  if (exp10 >= 0) {
    int int_digits = exp10 + 1;
    if (len > int_digits) {
      for (i = 0; i < int_digits; i++) out[n++] = digits[i];
      out[n++] = '.';
      for (i = int_digits; i < len; i++) out[n++] = digits[i];
    } else {
      for (i = 0; i < len; i++) out[n++] = digits[i];
      for (i = len; i < int_digits; i++) out[n++] = '0';
    }
  } else {
    out[n++] = '0';
    out[n++] = '.';
    for (i = 0; i < -exp10 - 1; i++) out[n++] = '0';
    for (i = 0; i < len; i++) out[n++] = digits[i];
  }
  out[n] = 0;
  return n;
}

/* Rust `{}` Display for f64: shortest round-trip, never scientific. */
static int nxt_fmt_rust_display_buf(char* out, double x) {
  int n = 0;
  if (isnan(x)) { memcpy(out, "NaN", 4); return 3; }
  if (isinf(x)) { if (x < 0) { memcpy(out, "-inf", 5); return 4; } memcpy(out, "inf", 4); return 3; }
  if (signbit(x)) out[n++] = '-';
  if (x == 0.0) { out[n++] = '0'; out[n] = 0; return n; }
  {
    char digits[32];
    int e = 0;
    nxt_f64_digits(fabs(x), digits, &e);
    n += nxt_f64_positional(out + n, digits, e);
  }
  out[n] = 0;
  return n;
}

/* Interpreter `format_float`: CPython-style repr (scientific outside
   [1e-4, 1e16), at least two exponent digits, trailing .0 kept). */
static int nxt_fmt_cpython_buf(char* out, double x) {
  double a = fabs(x);
  if (isnan(x)) { memcpy(out, "nan", 4); return 3; }
  if (isinf(x)) { if (x < 0) { memcpy(out, "-inf", 5); return 4; } memcpy(out, "inf", 4); return 3; }
  if (a != 0.0 && (a < 1e-4 || a >= 1e16)) {
    char digits[32];
    char tail[24];
    int e = 0, n = 0, i;
    nxt_f64_digits(a, digits, &e);
    if (signbit(x)) out[n++] = '-';
    out[n++] = digits[0];
    if (digits[1]) {
      out[n++] = '.';
      for (i = 1; digits[i]; i++) out[n++] = digits[i];
    }
    out[n++] = 'e';
    out[n++] = e < 0 ? '-' : '+';
    snprintf(tail, sizeof(tail), "%02d", e < 0 ? -e : e);
    for (i = 0; tail[i]; i++) out[n++] = tail[i];
    out[n] = 0;
    return n;
  }
  {
    int n = 0;
    int k, has_dot = 0;
    if (signbit(x)) out[n++] = '-';
    k = n;
    if (x == 0.0) {
      out[n++] = '0';
    } else {
      char digits[32];
      int e = 0;
      nxt_f64_digits(a, digits, &e);
      n += nxt_f64_positional(out + n, digits, e);
    }
    for (int j = k; j < n; j++) if (out[j] == '.') { has_dot = 1; break; }
    if (!has_dot) {
      out[n++] = '.';
      out[n++] = '0';
    }
    out[n] = 0;
    return n;
  }
}

/* tensor.rs `fmt_f64`: integral values below 1e15 print with one decimal
   place; everything else uses Rust Display. */
static int nxt_fmt_tensor_f64_buf(char* out, double x) {
  if (x == trunc(x) && fabs(x) < 1e15) {
    if (x == 0.0) { if (signbit(x)) { memcpy(out, "-0.0", 5); return 4; } memcpy(out, "0.0", 4); return 3; }
    return snprintf(out, 64, "%lld.0", (long long)x);
  }
  return nxt_fmt_rust_display_buf(out, x);
}

static NxStr* nx_str_from_f64(double x) {
  char tmp[512];
  int n = nxt_fmt_cpython_buf(tmp, x);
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
/* Forward declarations for the native tensor runtime (nyx_ai AOT)     */
/* ------------------------------------------------------------------ */

typedef struct NxFusedOp { int32_t op; double a; double b; } NxFusedOp;

static NX_INLINE NxV nxv_from_tensor(NxTensor* t) {
  NxV v; memset(&v, 0, sizeof(v)); v.kind = VK_TENSOR; v.u.t = t; return v;
}
static int64_t nxt_truthy(NxV v);
static void nxt_repr_to_buf(NxBuf* b, NxTensor* t);
static int nxt_vs_eq(NxTensor* a, NxTensor* b);
static int nxt_vs_cmp(NxV a, NxV b);
static int64_t nxt_len(NxTensor* t);
static NxV nxt_index_v(NxTensor* t, NxV key);
static NxV nxt_bin_v(int op, NxV a, NxV b);
static NxV nxt_abs_v(NxV v);
static int nxt_contains_tensor(NxTensor* t, NxV needle);
static NxV nx_ai_call_fn(const char* name, int nargs, const NxV* args, int nkwargs, const char* const* kwn, const NxV* kwv);
static NxV nx_ai_method_t(NxV obj, const char* name, int nargs, const NxV* args, int nkwargs, const char* const* kwn, const NxV* kwv);
static NxV nx_ai_fused_f32(const NxV* inputs, int ninputs, const NxFusedOp* ops, int nops, const int64_t* shape, int ndim);
static NxV nx_getattr_v(NxV obj, const char* name);
static NxV nx_round_v(NxV x, int has_ndigits, NxV ndigits);
static NxV nxv_abs(NxV v);
static NxV nxv_neg(NxV v);
static int nx_all_v(NxV v);
static int nx_any_v(NxV v);
static NxV nx_list_elem_v(NxList* l, int64_t i);
static int nxv_eq_d(NxV a, NxV b, int depth);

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
    case VK_TENSOR: return nxt_truthy(v) != 0;
    default: return 1;
  }
}

static NxInt nxv_to_int(NxV v) {
  switch (v.kind) {
    case VK_INT: return v.u.i;
    case VK_BOOL: return nx_int_from_i64(v.u.b);
    case VK_FLOAT: return nx_int_from_f64(v.u.f);
    case VK_STR: return nx_int_from_dec(v.u.s->data);
    case VK_TENSOR: nx_panic("cannot convert a tensor to int; use .item()"); break;
    default: nx_panic("cannot convert value to int");
  }
  NxInt z = {0, NULL}; return z;
}

static int64_t nxv_to_i64(NxV v) {
  if (v.kind == VK_INT) return nx_int_to_i64(v.u.i);
  if (v.kind == VK_BOOL) return v.u.b;
  if (v.kind == VK_TENSOR) nx_panic("cannot convert a tensor to int; use .item()");
  return nx_int_to_i64(nxv_to_int(v));
}

static double nxv_to_f64(NxV v) {
  switch (v.kind) {
    case VK_FLOAT: return v.u.f;
    case VK_INT: return nx_int_to_f64(v.u.i);
    case VK_BOOL: return (double)v.u.b;
    case VK_STR: return strtod(v.u.s->data, NULL);
    case VK_TENSOR: nx_panic("cannot convert a tensor to float; use .item()"); break;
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

static int nxv_seq_eq(NxList* a, NxList* b, int depth) {
  if (a == b) return 1;
  if (!a || !b || a->len != b->len) return 0;
  if (depth > 32) return 0;
  for (int64_t i = 0; i < a->len; i++) {
    if (!nxv_eq_d(nx_list_elem_v(a, i), nx_list_elem_v(b, i), depth + 1)) return 0;
  }
  return 1;
}

static int nxv_eq_d(NxV a, NxV b, int depth) {
  if (a.kind == b.kind) {
    switch (a.kind) {
      case VK_NONE: return 1;
      case VK_BOOL: return (a.u.b != 0) == (b.u.b != 0);
      case VK_INT: return nx_int_cmp(a.u.i, b.u.i) == 0;
      case VK_FLOAT: return a.u.f == b.u.f;
      case VK_STR: return nx_str_eq(a.u.s, b.u.s);
      case VK_LIST: return nxv_seq_eq(a.u.l, b.u.l, depth);
      case VK_DICT: return a.u.d == b.u.d;
      case VK_SET: return a.u.st == b.u.st;
      case VK_OBJ: return a.u.p == b.u.p;
      case VK_FILE: return a.u.fp == b.u.fp;
      case VK_TENSOR: return a.u.t == b.u.t || nxt_vs_eq(a.u.t, b.u.t);
    }
  }
  if ((a.kind == VK_LIST || a.kind == VK_TENSOR) && (b.kind == VK_LIST || b.kind == VK_TENSOR)) {
    /* AOT tuple literals are materialised as lists; `.shape` returns an
       LX_TUPLE.  Containers compare structurally regardless of that tag. */
    if (a.kind == VK_LIST && b.kind == VK_LIST) return nxv_seq_eq(a.u.l, b.u.l, depth);
    return 0;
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

static int nxv_eq(NxV a, NxV b) { return nxv_eq_d(a, b, 0); }

static int nxv_cmp(NxV a, NxV b) {
  if (a.kind == VK_TENSOR || b.kind == VK_TENSOR) return nxt_vs_cmp(a, b);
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
    case VK_TENSOR: return nxt_len(v.u.t);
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
    case VK_TENSOR: return nxt_contains_tensor(cont.u.t, needle);
    case VK_STR:
      if (needle.kind != VK_STR) nx_panic("'in <string>' requires string as left operand");
      return nx_str_find(cont.u.s, needle.u.s, 0) >= 0;
    default: nx_panic("argument is not iterable");
  }
  return 0;
}

static NxV nx_getitem_v(NxV cont, NxV key) {
  if (cont.kind == VK_TENSOR) return nxt_index_v(cont.u.t, key);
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
  if (cont.kind == VK_TENSOR) nx_panic("tensors do not support item assignment");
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
      if (l->kind == LX_TUPLE) {
        nx_buf_append_char(b, '(');
        for (int64_t i = 0; i < l->len; i++) {
          if (i) nx_buf_append_cstr(b, ", ");
          nx_repr_to_buf(b, nx_list_elem_v(l, i), depth + 1);
        }
        if (l->len == 1) nx_buf_append_char(b, ',');
        nx_buf_append_char(b, ')');
        break;
      }
      nx_buf_append_char(b, '[');
      for (int64_t i = 0; i < l->len; i++) {
        if (i) nx_buf_append_cstr(b, ", ");
        nx_repr_to_buf(b, nx_list_elem_v(l, i), depth + 1);
      }
      nx_buf_append_char(b, ']');
      break;
    }
    case VK_TENSOR: nxt_repr_to_buf(b, v.u.t); break;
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
  if (a.kind == VK_TENSOR || b.kind == VK_TENSOR) return nxt_bin_v(op, a, b);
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
        case 6: r = pow(x, y); break;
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
  if (obj.kind == VK_TENSOR) {
    return nx_ai_method_t(obj, name, nargs, args, 0, NULL, NULL);
  }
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

/* ================================================================== */
/* Native tensor runtime for `import nyx_ai` in AOT-compiled programs   */
/* ================================================================== */

#define NXT_MAX_DIMS 16
enum {
  NXT_BOOL = 0, NXT_U8 = 1, NXT_I8 = 2, NXT_I16 = 3, NXT_U32 = 4,
  NXT_I32 = 5, NXT_I64 = 6, NXT_BF16 = 7, NXT_F16 = 8, NXT_F32 = 9,
  NXT_F64 = 10, NXT_NDTYPE = 11
};

struct NxTensor {
  int32_t dtype;
  int32_t ndim;
  int64_t shape[NXT_MAX_DIMS];
  int64_t strides[NXT_MAX_DIMS];
  int64_t offset;
  int64_t numel;
  unsigned char* data;
  int64_t storage_numel;
  int32_t contig;
};

typedef struct NxtCall {
  NxV self;
  int nargs;
  const NxV* args;
  int nkwargs;
  const char* const* kwn;
  const NxV* kwv;
} NxtCall;

typedef struct { int64_t* d; int64_t len; int64_t cap; } NxtI64Buf;
typedef struct { double* d; int64_t len; int64_t cap; } NxtF64Buf;

static NX_NORETURN void nxt_fail(const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  nx_panic(buf);
}

static char* nxt_shape_str(const int64_t* shape, int ndim);
static double nxt_as_f64(NxV v, const char* what);
static int64_t nxt_as_i64(NxV v, const char* what);
static int64_t nxt_as_usize(NxV v, const char* what);
static int64_t nxt_as_isize(NxV v, const char* what);
static int nxt_as_bool(NxV v, const char* what);
static const char* nxt_as_str(NxV v, const char* what, int64_t* len);
static int nxt_as_dtype(NxV v);
static void nxt_as_shape(NxV v, const char* what, int64_t* out, int* ndim);

static int nxt_ci_eq(const char* a, const char* b) {
  while (*a && *b) {
    char ca = *a, cb = *b;
    if (ca >= 'A' && ca <= 'Z') ca = (char)(ca + 32);
    if (cb >= 'A' && cb <= 'Z') cb = (char)(cb + 32);
    if (ca != cb) return 0;
    a++; b++;
  }
  return *a == 0 && *b == 0;
}

static const char* nxt_dtype_name(int dt) {
  switch (dt) {
    case NXT_BOOL: return "bool";
    case NXT_U8: return "uint8";
    case NXT_I8: return "int8";
    case NXT_I16: return "int16";
    case NXT_U32: return "uint32";
    case NXT_I32: return "int32";
    case NXT_I64: return "int64";
    case NXT_BF16: return "bfloat16";
    case NXT_F16: return "float16";
    case NXT_F32: return "float32";
    case NXT_F64: return "float64";
  }
  return "float32";
}

static int nxt_dtype_size(int dt) {
  switch (dt) {
    case NXT_BOOL: case NXT_U8: case NXT_I8: return 1;
    case NXT_I16: case NXT_BF16: case NXT_F16: return 2;
    case NXT_U32: case NXT_I32: case NXT_F32: return 4;
    case NXT_I64: case NXT_F64: return 8;
  }
  return 4;
}

static int nxt_dtype_is_float(int dt) { return dt == NXT_F16 || dt == NXT_BF16 || dt == NXT_F32 || dt == NXT_F64; }
static int nxt_dtype_is_int(int dt) {
  return dt == NXT_I8 || dt == NXT_I16 || dt == NXT_I32 || dt == NXT_I64 || dt == NXT_U8 || dt == NXT_U32;
}

static int nxt_dtype_from_name(const char* name) {
  if (nxt_ci_eq(name, "f16") || nxt_ci_eq(name, "float16") || nxt_ci_eq(name, "half")) return NXT_F16;
  if (nxt_ci_eq(name, "bf16") || nxt_ci_eq(name, "bfloat16")) return NXT_BF16;
  if (nxt_ci_eq(name, "f32") || nxt_ci_eq(name, "float") || nxt_ci_eq(name, "float32") || nxt_ci_eq(name, "single")) return NXT_F32;
  if (nxt_ci_eq(name, "f64") || nxt_ci_eq(name, "double") || nxt_ci_eq(name, "float64")) return NXT_F64;
  if (nxt_ci_eq(name, "i8") || nxt_ci_eq(name, "int8")) return NXT_I8;
  if (nxt_ci_eq(name, "i16") || nxt_ci_eq(name, "int16")) return NXT_I16;
  if (nxt_ci_eq(name, "i32") || nxt_ci_eq(name, "int") || nxt_ci_eq(name, "int32")) return NXT_I32;
  if (nxt_ci_eq(name, "i64") || nxt_ci_eq(name, "int64") || nxt_ci_eq(name, "long")) return NXT_I64;
  if (nxt_ci_eq(name, "u8") || nxt_ci_eq(name, "uint8") || nxt_ci_eq(name, "byte")) return NXT_U8;
  if (nxt_ci_eq(name, "u32") || nxt_ci_eq(name, "uint32")) return NXT_U32;
  if (nxt_ci_eq(name, "bool") || nxt_ci_eq(name, "boolean")) return NXT_BOOL;
  return -1;
}

static int nxt_promote_dtype(int a, int b) {
  int af = nxt_dtype_is_float(a), bf = nxt_dtype_is_float(b);
  if (a == b) return a;
  if ((a == NXT_F16 || a == NXT_BF16) && !bf) return NXT_F32;
  if ((b == NXT_F16 || b == NXT_BF16) && !af) return NXT_F32;
  if (af && bf) {
    if (a == NXT_F64 || b == NXT_F64) return NXT_F64;
    if (a == NXT_F32 || b == NXT_F32) return NXT_F32;
    if (a == NXT_F16 || b == NXT_F16) return NXT_F16;
    return NXT_BF16;
  }
  if (!af && !bf) {
    if (a == NXT_BOOL) return b;
    if (b == NXT_BOOL) return a;
    return (int)a > (int)b ? a : b;
  }
  return af ? a : b;
}

static int64_t nxt_float_to_int(double x) {
  if (isnan(x)) return 0;
  if (x >= 9223372036854775807.0) return INT64_MAX;
  if (x <= -9223372036854775808.0) return INT64_MIN;
  return (int64_t)trunc(x);
}

static uint16_t nxt_f32_to_f16(float x) {
  uint32_t bits; memcpy(&bits, &x, 4);
  uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
  int32_t exp = (int32_t)((bits >> 23) & 0xffu);
  uint32_t frac = bits & 0x007fffffu;
  if (exp == 0xff) {
    uint16_t payload = frac != 0 ? (uint16_t)(0x0200u | ((frac >> 13) & 0x03ffu)) : (uint16_t)0;
    return (uint16_t)(sign | 0x7c00u | payload);
  }
  int32_t e = exp - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return sign;
    uint32_t mant = frac | 0x00800000u;
    uint32_t shift = (uint32_t)(14 - e);
    uint32_t half = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (half & 1u) == 1u)) half += 1;
    return (uint16_t)(sign | (uint16_t)half);
  }
  uint32_t mant = frac >> 13;
  uint32_t rem = frac & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) == 1u)) {
    mant += 1;
    if (mant == 0x0400u) { mant = 0; e += 1; if (e >= 31) return (uint16_t)(sign | 0x7c00u); }
  }
  return (uint16_t)(sign | (uint16_t)((uint32_t)e << 10) | (uint16_t)mant);
}

static float nxt_f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
  uint32_t frac = (uint32_t)(h & 0x03ffu);
  uint32_t bits;
  if (exp == 0) {
    if (frac == 0) bits = sign;
    else {
      int32_t e = -1;
      uint32_t m = frac;
      while ((m & 0x0400u) == 0) { m <<= 1; e -= 1; }
      m &= 0x03ffu;
      bits = sign | (((uint32_t)(127 - 15 + e + 1)) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (frac << 13);
  } else {
    bits = sign | (((uint32_t)((int32_t)exp - 15 + 127)) << 23) | (frac << 13);
  }
  float f; memcpy(&f, &bits, 4);
  return f;
}

static uint16_t nxt_f32_to_bf16(float x) {
  uint32_t bits; memcpy(&bits, &x, 4);
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0) {
    return (uint16_t)(((bits >> 16) & 0xffffu) | 0x0040u);
  }
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounded = bits + 0x7fffu + lsb;
  return (uint16_t)(rounded >> 16);
}

static float nxt_bf16_to_f32(uint16_t h) {
  uint32_t bits = ((uint32_t)h) << 16;
  float f; memcpy(&f, &bits, 4);
  return f;
}

static double nxt_raw_get_f64(NxTensor* t, int64_t p) {
  switch (t->dtype) {
    case NXT_F32: { float v; memcpy(&v, t->data + p * 4, 4); return (double)v; }
    case NXT_F64: { double v; memcpy(&v, t->data + p * 8, 8); return v; }
    case NXT_F16: { uint16_t h; memcpy(&h, t->data + p * 2, 2); return (double)nxt_f16_to_f32(h); }
    case NXT_BF16: { uint16_t h; memcpy(&h, t->data + p * 2, 2); return (double)nxt_bf16_to_f32(h); }
    case NXT_I8: return (double)(int8_t)t->data[p];
    case NXT_I16: { int16_t v; memcpy(&v, t->data + p * 2, 2); return (double)v; }
    case NXT_I32: { int32_t v; memcpy(&v, t->data + p * 4, 4); return (double)v; }
    case NXT_I64: { int64_t v; memcpy(&v, t->data + p * 8, 8); return (double)v; }
    case NXT_U8: return (double)t->data[p];
    case NXT_U32: { uint32_t v; memcpy(&v, t->data + p * 4, 4); return (double)v; }
    case NXT_BOOL: return t->data[p] ? 1.0 : 0.0;
  }
  return 0.0;
}

static int64_t nxt_raw_get_i64(NxTensor* t, int64_t p) {
  switch (t->dtype) {
    case NXT_F32: { float v; memcpy(&v, t->data + p * 4, 4); return (int64_t)v; }
    case NXT_F64: { double v; memcpy(&v, t->data + p * 8, 8); return (int64_t)v; }
    case NXT_F16: { uint16_t h; memcpy(&h, t->data + p * 2, 2); return (int64_t)nxt_f16_to_f32(h); }
    case NXT_BF16: { uint16_t h; memcpy(&h, t->data + p * 2, 2); return (int64_t)nxt_bf16_to_f32(h); }
    case NXT_I8: return (int64_t)(int8_t)t->data[p];
    case NXT_I16: { int16_t v; memcpy(&v, t->data + p * 2, 2); return (int64_t)v; }
    case NXT_I32: { int32_t v; memcpy(&v, t->data + p * 4, 4); return (int64_t)v; }
    case NXT_I64: { int64_t v; memcpy(&v, t->data + p * 8, 8); return v; }
    case NXT_U8: return (int64_t)t->data[p];
    case NXT_U32: { uint32_t v; memcpy(&v, t->data + p * 4, 4); return (int64_t)v; }
    case NXT_BOOL: return t->data[p] ? 1 : 0;
  }
  return 0;
}

static void nxt_raw_set_f64(NxTensor* t, int64_t p, double x) {
  switch (t->dtype) {
    case NXT_F32: { float v = (float)x; memcpy(t->data + p * 4, &v, 4); break; }
    case NXT_F64: { memcpy(t->data + p * 8, &x, 8); break; }
    case NXT_F16: { uint16_t h = nxt_f32_to_f16((float)x); memcpy(t->data + p * 2, &h, 2); break; }
    case NXT_BF16: { uint16_t h = nxt_f32_to_bf16((float)x); memcpy(t->data + p * 2, &h, 2); break; }
    case NXT_I8: { int8_t v = (int8_t)nxt_float_to_int(x); memcpy(t->data + p, &v, 1); break; }
    case NXT_I16: { int16_t v = (int16_t)nxt_float_to_int(x); memcpy(t->data + p * 2, &v, 2); break; }
    case NXT_I32: { int32_t v = (int32_t)nxt_float_to_int(x); memcpy(t->data + p * 4, &v, 4); break; }
    case NXT_I64: { int64_t v = nxt_float_to_int(x); memcpy(t->data + p * 8, &v, 8); break; }
    case NXT_U8: { uint8_t v = (uint8_t)(uint64_t)nxt_float_to_int(x); memcpy(t->data + p, &v, 1); break; }
    case NXT_U32: { uint32_t v = (uint32_t)(uint64_t)nxt_float_to_int(x); memcpy(t->data + p * 4, &v, 4); break; }
    case NXT_BOOL: t->data[p] = (x != 0.0 && !isnan(x)) ? 1 : 0; break;
  }
}

static void nxt_raw_set_i64(NxTensor* t, int64_t p, int64_t x) {
  switch (t->dtype) {
    case NXT_I8: { int8_t v = (int8_t)x; memcpy(t->data + p, &v, 1); break; }
    case NXT_I16: { int16_t v = (int16_t)x; memcpy(t->data + p * 2, &v, 2); break; }
    case NXT_I32: { int32_t v = (int32_t)x; memcpy(t->data + p * 4, &v, 4); break; }
    case NXT_I64: { memcpy(t->data + p * 8, &x, 8); break; }
    case NXT_U8: { uint8_t v = (uint8_t)x; memcpy(t->data + p, &v, 1); break; }
    case NXT_U32: { uint32_t v = (uint32_t)x; memcpy(t->data + p * 4, &v, 4); break; }
    case NXT_BOOL: t->data[p] = x != 0 ? 1 : 0; break;
    case NXT_F16: { uint16_t h = nxt_f32_to_f16((float)x); memcpy(t->data + p * 2, &h, 2); break; }
    case NXT_BF16: { uint16_t h = nxt_f32_to_bf16((float)x); memcpy(t->data + p * 2, &h, 2); break; }
    case NXT_F32: { float v = (float)x; memcpy(t->data + p * 4, &v, 4); break; }
    case NXT_F64: { double v = (double)x; memcpy(t->data + p * 8, &v, 8); break; }
  }
}

static void nxt_calc_strides(const int64_t* shape, int ndim, int64_t* strides) {
  int64_t s = 1;
  for (int d = ndim - 1; d >= 0; d--) {
    strides[d] = s;
    s *= shape[d] == 0 ? 1 : shape[d];
  }
}

static void nxt_update_contig(NxTensor* t) {
  if (t->numel <= 1) { t->contig = 1; return; }
  int64_t expected = 1;
  for (int d = t->ndim - 1; d >= 0; d--) {
    if (t->shape[d] == 1) continue;
    if (t->strides[d] != expected) { t->contig = 0; return; }
    expected *= t->shape[d];
  }
  t->contig = 1;
}

static int64_t nxt_phys_slow(NxTensor* t, int64_t lin) {
  int64_t off = t->offset;
  for (int d = t->ndim - 1; d >= 0; d--) {
    int64_t sz = t->shape[d];
    if (sz == 0) continue;
    int64_t i = lin % sz;
    lin /= sz;
    off += i * t->strides[d];
  }
  return off;
}

static NX_INLINE int64_t nxt_pos(NxTensor* t, int64_t lin) {
  return t->contig ? t->offset + lin : nxt_phys_slow(t, lin);
}

static NX_INLINE double nxt_get_f64(NxTensor* t, int64_t lin) {
  return nxt_raw_get_f64(t, nxt_pos(t, lin));
}

static NX_INLINE int64_t nxt_get_i64(NxTensor* t, int64_t lin) {
  return nxt_raw_get_i64(t, nxt_pos(t, lin));
}

static void nxt_set_f64(NxTensor* t, int64_t lin, double x) {
  nxt_raw_set_f64(t, nxt_pos(t, lin), x);
}

static void nxt_set_i64(NxTensor* t, int64_t lin, int64_t x) {
  nxt_raw_set_i64(t, nxt_pos(t, lin), x);
}

static int64_t nxt_shape_numel(const int64_t* shape, int ndim) {
  int64_t n = 1;
  for (int d = 0; d < ndim; d++) {
    if (shape[d] < 0) nxt_fail("negative dimension in shape");
    n *= shape[d];
  }
  return n;
}

/* Allocate a contiguous, zero-filled tensor. */
static NxTensor* nxt_new(int dt, int ndim, const int64_t* shape) {
  if (ndim > NXT_MAX_DIMS) nxt_fail("tensor rank %d exceeds the maximum of %d", ndim, NXT_MAX_DIMS);
  NxTensor* t = (NxTensor*)nx_alloc0(sizeof(NxTensor));
  t->dtype = dt;
  t->ndim = ndim;
  for (int d = 0; d < ndim; d++) t->shape[d] = shape[d];
  nxt_calc_strides(t->shape, ndim, t->strides);
  t->numel = nxt_shape_numel(t->shape, ndim);
  t->storage_numel = t->numel;
  t->offset = 0;
  size_t bytes = (size_t)t->numel * (size_t)nxt_dtype_size(dt);
  t->data = bytes ? (unsigned char*)nx_alloc0(bytes) : NULL;
  t->contig = 1;
  return t;
}

/* Borrow the storage of `parent` with a new shape/stride layout. */
static NxTensor* nxt_view(NxTensor* parent, int ndim, const int64_t* shape, const int64_t* strides, int64_t offset) {
  if (ndim > NXT_MAX_DIMS) nxt_fail("tensor rank %d exceeds the maximum of %d", ndim, NXT_MAX_DIMS);
  NxTensor* t = (NxTensor*)nx_alloc0(sizeof(NxTensor));
  t->dtype = parent->dtype;
  t->ndim = ndim;
  for (int d = 0; d < ndim; d++) { t->shape[d] = shape[d]; t->strides[d] = strides[d]; }
  t->numel = nxt_shape_numel(t->shape, ndim);
  t->offset = offset;
  t->data = parent->data;
  t->storage_numel = parent->storage_numel;
  nxt_update_contig(t);
  return t;
}

static NxTensor* nxt_full(int dt, int ndim, const int64_t* shape, double value) {
  NxTensor* t = nxt_new(dt, ndim, shape);
  for (int64_t i = 0; i < t->numel; i++) nxt_raw_set_f64(t, i, value);
  return t;
}

static NxTensor* nxt_scalar_t(double value, int dt) {
  NxTensor* t = nxt_new(dt, 0, NULL);
  nxt_raw_set_f64(t, 0, value);
  return t;
}

static NxTensor* nxt_copy_contig(NxTensor* src) {
  NxTensor* out = nxt_new(src->dtype, src->ndim, src->shape);
  int esz = nxt_dtype_size(src->dtype);
  for (int64_t i = 0; i < src->numel; i++) {
    int64_t p = nxt_pos(src, i);
    if (esz == 1) out->data[i] = src->data[p];
    else memcpy(out->data + i * esz, src->data + p * esz, (size_t)esz);
  }
  return out;
}

static NxTensor* nxt_contig(NxTensor* t) {
  if (t->contig) return t;
  return nxt_copy_contig(t);
}

static NxTensor* nxt_clone(NxTensor* t) { return nxt_copy_contig(t); }

static NxTensor* nxt_cast(NxTensor* t, int dt) {
  if (dt == t->dtype) return nxt_clone(t);
  NxTensor* out = nxt_new(dt, t->ndim, t->shape);
  int src_float = nxt_dtype_is_float(t->dtype);
  int dst_float = nxt_dtype_is_float(dt);
  NxTensor* src = nxt_contig(t);
  for (int64_t i = 0; i < out->numel; i++) {
    if (src_float || dst_float) nxt_raw_set_f64(out, i, nxt_raw_get_f64(src, src->offset + i));
    else nxt_raw_set_i64(out, i, nxt_raw_get_i64(src, src->offset + i));
  }
  return out;
}

static NxTensor* nxt_reshape(NxTensor* t, const int64_t* shape, int ndim) {
  int64_t n = nxt_shape_numel(shape, ndim);
  if (n != t->numel) {
    nxt_fail("cannot reshape tensor of shape %s (%lld elements) to %s",
             nxt_shape_str(t->shape, t->ndim), (long long)t->numel, nxt_shape_str(shape, ndim));
  }
  NxTensor* base;
  if (t->contig && t->offset == 0 && t->storage_numel == t->numel) base = t;
  else base = nxt_copy_contig(t);
  int64_t strides[NXT_MAX_DIMS];
  nxt_calc_strides(shape, ndim, strides);
  return nxt_view(base, ndim, shape, strides, base->offset);
}

static NxTensor* nxt_transpose(NxTensor* t, int d0, int d1) {
  if (d0 >= t->ndim || d1 >= t->ndim) {
    nxt_fail("transpose dimensions %d,%d out of range for rank %d", d0, d1, t->ndim);
  }
  int64_t shape[NXT_MAX_DIMS], strides[NXT_MAX_DIMS];
  for (int d = 0; d < t->ndim; d++) { shape[d] = t->shape[d]; strides[d] = t->strides[d]; }
  int64_t ts = shape[d0]; shape[d0] = shape[d1]; shape[d1] = ts;
  ts = strides[d0]; strides[d0] = strides[d1]; strides[d1] = ts;
  return nxt_view(t, t->ndim, shape, strides, t->offset);
}

static NxTensor* nxt_t(NxTensor* t) {
  if (t->ndim != 2) nxt_fail("T requires a 2-D tensor, got shape %s", nxt_shape_str(t->shape, t->ndim));
  return nxt_transpose(t, 0, 1);
}

static NxTensor* nxt_permute(NxTensor* t, const int64_t* axes, int n) {
  if (n != t->ndim) nxt_fail("permute needs %d axes, got %d", t->ndim, n);
  int seen[NXT_MAX_DIMS];
  memset(seen, 0, sizeof(seen));
  int64_t shape[NXT_MAX_DIMS], strides[NXT_MAX_DIMS];
  for (int d = 0; d < n; d++) {
    int64_t a = axes[d];
    if (a < 0 || a >= t->ndim || seen[a]) nxt_fail("invalid permutation %s for rank %d", nxt_shape_str(axes, n), t->ndim);
    seen[a] = 1;
    shape[d] = t->shape[a];
    strides[d] = t->strides[a];
  }
  return nxt_view(t, n, shape, strides, t->offset);
}

static NxTensor* nxt_slice(NxTensor* t, const int64_t* starts, const int64_t* ends) {
  int64_t shape[NXT_MAX_DIMS], strides[NXT_MAX_DIMS];
  int64_t offset = t->offset;
  for (int d = 0; d < t->ndim; d++) {
    int64_t dim = t->shape[d];
    int64_t s = starts[d] > dim ? dim : starts[d];
    int64_t e = ends[d] > dim ? dim : ends[d];
    if (e < s) e = s;
    shape[d] = e - s;
    strides[d] = t->strides[d];
    offset += s * t->strides[d];
  }
  return nxt_view(t, t->ndim, shape, strides, offset);
}

static NxTensor* nxt_narrow(NxTensor* t, int dim, int64_t start, int64_t len) {
  if (dim < 0 || dim >= t->ndim || start < 0 || len < 0 || start + len > t->shape[dim]) {
    nxt_fail("narrow(dim=%d, start=%lld, len=%lld) out of range for shape %s", dim, (long long)start, (long long)len, nxt_shape_str(t->shape, t->ndim));
  }
  int64_t shape[NXT_MAX_DIMS], strides[NXT_MAX_DIMS];
  for (int d = 0; d < t->ndim; d++) { shape[d] = t->shape[d]; strides[d] = t->strides[d]; }
  shape[dim] = len;
  return nxt_view(t, t->ndim, shape, strides, t->offset + start * t->strides[dim]);
}

static NxTensor* nxt_select(NxTensor* t, int dim, int64_t index) {
  if (dim < 0 || dim >= t->ndim || index < 0 || index >= t->shape[dim]) {
    nxt_fail("select(dim=%d, index=%lld) out of range for shape %s", dim, (long long)index, nxt_shape_str(t->shape, t->ndim));
  }
  int64_t shape[NXT_MAX_DIMS], strides[NXT_MAX_DIMS];
  int k = 0;
  for (int d = 0; d < t->ndim; d++) {
    if (d == dim) continue;
    shape[k] = t->shape[d]; strides[k] = t->strides[d]; k++;
  }
  return nxt_view(t, k, shape, strides, t->offset + index * t->strides[dim]);
}

static NxTensor* nxt_unsqueeze(NxTensor* t, int dim) {
  if (dim < 0 || dim > t->ndim) nxt_fail("unsqueeze dim %d out of range for rank %d", dim, t->ndim);
  int64_t shape[NXT_MAX_DIMS], strides[NXT_MAX_DIMS];
  for (int d = 0; d < dim; d++) { shape[d] = t->shape[d]; strides[d] = t->strides[d]; }
  shape[dim] = 1;
  strides[dim] = dim < t->ndim ? t->strides[dim] * t->shape[dim] : 1;
  for (int d = dim; d < t->ndim; d++) { shape[d + 1] = t->shape[d]; strides[d + 1] = t->strides[d]; }
  return nxt_view(t, t->ndim + 1, shape, strides, t->offset);
}

static NxTensor* nxt_squeeze_keep(NxTensor* t, int skip) {
  int64_t shape[NXT_MAX_DIMS], strides[NXT_MAX_DIMS];
  int k = 0;
  for (int d = 0; d < t->ndim; d++) {
    if (d == skip || t->shape[d] != 1) { shape[k] = t->shape[d]; strides[k] = t->strides[d]; k++; }
  }
  return nxt_view(t, k, shape, strides, t->offset);
}

static NxTensor* nxt_squeeze_all(NxTensor* t) { return nxt_squeeze_keep(t, -1); }

/* Standard right-aligned broadcasting of two shapes. */
static int nxt_bcast_shape2(const int64_t* a, int na, const int64_t* b, int nb, int64_t* out) {
  int n = na > nb ? na : nb;
  for (int d = 0; d < n; d++) {
    int64_t da = d < n - na ? 1 : a[d - (n - na)];
    int64_t db = d < n - nb ? 1 : b[d - (n - nb)];
    if (da == db) out[d] = da;
    else if (da == 1) out[d] = db;
    else if (db == 1) out[d] = da;
    else nx_panic("shape error: operands could not be broadcast together");
  }
  return n;
}

static int nxt_bcast_shape2_err(const int64_t* a, int na, const int64_t* b, int nb, int64_t* out) {
  int n = na > nb ? na : nb;
  for (int d = 0; d < n; d++) {
    int64_t da = d < n - na ? 1 : a[d - (n - na)];
    int64_t db = d < n - nb ? 1 : b[d - (n - nb)];
    if (da == db) out[d] = da;
    else if (da == 1) out[d] = db;
    else if (db == 1) out[d] = da;
    else nxt_fail("shape error: operands could not be broadcast together with shapes %s and %s", nxt_shape_str(a, na), nxt_shape_str(b, nb));
  }
  return n;
}

static NxTensor* nxt_broadcast_to(NxTensor* t, const int64_t* target, int tn) {
  int64_t out[NXT_MAX_DIMS];
  int n = nxt_bcast_shape2_err(t->shape, t->ndim, target, tn, out);
  if (n != tn) nxt_fail("shape error: cannot broadcast shape %s to %s", nxt_shape_str(t->shape, t->ndim), nxt_shape_str(target, tn));
  for (int d = 0; d < tn; d++) if (out[d] != target[d]) nxt_fail("shape error: cannot broadcast shape %s to %s", nxt_shape_str(t->shape, t->ndim), nxt_shape_str(target, tn));
  if (tn < t->ndim) nxt_fail("shape error: cannot broadcast shape %s to lower-rank %s", nxt_shape_str(t->shape, t->ndim), nxt_shape_str(target, tn));
  int64_t strides[NXT_MAX_DIMS];
  for (int d = 0; d < tn; d++) strides[d] = 0;
  int lead = tn - t->ndim;
  for (int d = 0; d < t->ndim; d++) {
    int td = lead + d;
    if (t->shape[d] == target[td]) strides[td] = t->strides[d];
    else if (t->shape[d] == 1) strides[td] = 0;
    else nxt_fail("shape error: cannot broadcast shape %s to %s", nxt_shape_str(t->shape, t->ndim), nxt_shape_str(target, tn));
  }
  return nxt_view(t, tn, target, strides, t->offset);
}

static char* nxt_shape_str(const int64_t* shape, int ndim) {
  char* buf = (char*)nx_alloc((size_t)ndim * 24 + 8);
  int64_t p = 0;
  buf[p++] = '[';
  for (int d = 0; d < ndim; d++) {
    if (d) { buf[p++] = ','; buf[p++] = ' '; }
    p += snprintf(buf + p, 24, "%lld", (long long)shape[d]);
  }
  buf[p++] = ']';
  buf[p] = 0;
  return buf;
}

/* ---- Value <-> tensor conversion ------------------------------------ */

static const char* nxt_vtype_name(NxV v) {
  switch (v.kind) {
    case VK_NONE: return "NoneType";
    case VK_BOOL: return "bool";
    case VK_INT: return "int";
    case VK_FLOAT: return "float";
    case VK_STR: return "str";
    case VK_LIST: return v.u.l->kind == LX_TUPLE ? "tuple" : "list";
    case VK_DICT: return "dict";
    case VK_SET: return "set";
    case VK_OBJ: return "object";
    case VK_FILE: return "file";
    case VK_TENSOR: return "Tensor";
  }
  return "object";
}

static void nxt_i64_push(NxtI64Buf* b, int64_t x) {
  if (b->len == b->cap) {
    int64_t nc = b->cap ? b->cap * 2 : 16;
    int64_t* nd = (int64_t*)nx_alloc((size_t)nc * sizeof(int64_t));
    if (b->len) memcpy(nd, b->d, (size_t)b->len * sizeof(int64_t));
    b->d = nd; b->cap = nc;
  }
  b->d[b->len++] = x;
}

static void nxt_f64_push(NxtF64Buf* b, double x) {
  if (b->len == b->cap) {
    int64_t nc = b->cap ? b->cap * 2 : 16;
    double* nd = (double*)nx_alloc((size_t)nc * sizeof(double));
    if (b->len) memcpy(nd, b->d, (size_t)b->len * sizeof(double));
    b->d = nd; b->cap = nc;
  }
  b->d[b->len++] = x;
}

static int nxt_nested_i64(NxV v, int64_t* dims, int* ndims, int depth, NxtI64Buf* out) {
  if (v.kind == VK_LIST) {
    int64_t n = v.u.l->len;
    if (*ndims == depth) dims[(*ndims)++] = n;
    else if (dims[depth] != n) return 0;
    for (int64_t i = 0; i < n; i++) {
      if (!nxt_nested_i64(nx_list_elem_v(v.u.l, i), dims, ndims, depth + 1, out)) return 0;
    }
    return 1;
  }
  if (v.kind == VK_INT && v.u.i.big == NULL) { nxt_i64_push(out, v.u.i.v); return 1; }
  if (v.kind == VK_BOOL) { nxt_i64_push(out, v.u.b ? 1 : 0); return 1; }
  return 0;
}

static void nxt_nested_f64(NxV v, int64_t* dims, int* ndims, int depth, NxtF64Buf* out) {
  if (v.kind == VK_LIST) {
    int64_t n = v.u.l->len;
    if (*ndims == depth) dims[(*ndims)++] = n;
    else if (dims[depth] != n) {
      nxt_fail("ragged nested sequence: expected %lld elements at depth %d, got %lld", (long long)dims[depth], depth, (long long)n);
    }
    for (int64_t i = 0; i < n; i++) nxt_nested_f64(nx_list_elem_v(v.u.l, i), dims, ndims, depth + 1, out);
    return;
  }
  if (v.kind == VK_INT || v.kind == VK_BOOL || v.kind == VK_FLOAT) {
    if (*ndims > depth) nxt_fail("ragged nested sequence: scalar mixed with sequence");
    nxt_f64_push(out, nxv_to_f64(v));
    return;
  }
  nxt_fail("cannot convert '%s' to a tensor", nxt_vtype_name(v));
}

static NxTensor* nxt_tensor_from_f64(const int64_t* shape, int ndim, const double* vals, int64_t n, int dt) {
  NxTensor* t = nxt_new(dt, ndim, shape);
  for (int64_t i = 0; i < n; i++) {
    double x = vals[i];
    if (dt == NXT_BOOL) nxt_raw_set_i64(t, i, (x != 0.0) ? 1 : 0);
    else if (nxt_dtype_is_int(dt)) nxt_raw_set_i64(t, i, nxt_float_to_int(x));
    else nxt_raw_set_f64(t, i, x);
  }
  return t;
}

static NxTensor* nxt_value_to_tensor_dt(NxV v, int has_dt, int dt) {
  if (v.kind == VK_TENSOR) {
    if (has_dt && dt != v.u.t->dtype) return nxt_cast(v.u.t, dt);
    return v.u.t;
  }
  int is_scalar = v.kind == VK_FLOAT || v.kind == VK_BOOL || (v.kind == VK_INT && v.u.i.big == NULL);
  int is_big = (v.kind == VK_INT && v.u.i.big != NULL);
  if (is_scalar || is_big || v.kind == VK_LIST) {
    int64_t dims[NXT_MAX_DIMS]; int nd = 0;
    NxtI64Buf ints; memset(&ints, 0, sizeof(ints));
    int pure = nxt_nested_i64(v, dims, &nd, 0, &ints);
    if (pure) {
      int outdt = has_dt ? dt : NXT_I64;
      NxTensor* t = nxt_new(outdt, nd, dims);
      for (int64_t i = 0; i < ints.len; i++) {
        if (outdt == NXT_I64) nxt_raw_set_i64(t, i, ints.d[i]);
        else if (outdt == NXT_BOOL) nxt_raw_set_i64(t, i, ints.d[i] != 0);
        else if (nxt_dtype_is_float(outdt)) nxt_raw_set_f64(t, i, (double)ints.d[i]);
        else nxt_raw_set_i64(t, i, ints.d[i]);
      }
      return t;
    }
    int64_t fdims[NXT_MAX_DIMS]; int fnd = 0;
    NxtF64Buf vals; memset(&vals, 0, sizeof(vals));
    nxt_nested_f64(v, fdims, &fnd, 0, &vals);
    int outdt = has_dt ? dt : NXT_F32;
    return nxt_tensor_from_f64(fdims, fnd, vals.d, vals.len, outdt);
  }
  nxt_fail("expected a tensor, variable, number or nested list, got '%s'", nxt_vtype_name(v));
  return NULL;
}

static NxTensor* nxt_value_to_tensor(NxV v) { return nxt_value_to_tensor_dt(v, 0, 0); }

static NxTensor* nxt_value_to_ids(NxV v) {
  NxTensor* t = nxt_value_to_tensor(v);
  if (t->dtype == NXT_I64) return nxt_contig(t);
  return nxt_contig(nxt_cast(t, NXT_I64));
}

static NxV nxt_build_nested(const int64_t* shape, int ndim, int depth, NxTensor* c, int64_t* cursor) {
  if (depth == ndim) {
    int64_t idx = (*cursor)++;
    if (idx >= c->numel) return nxv_none();
    int64_t p = c->offset + idx;
    if (c->dtype == NXT_BOOL) return nxv_from_bool(nxt_raw_get_i64(c, p));
    if (nxt_dtype_is_int(c->dtype)) return nxv_from_i64(nxt_raw_get_i64(c, p));
    return nxv_from_f64(nxt_raw_get_f64(c, p));
  }
  NxList* l = nx_list_new_cap(LX_V, shape[depth]);
  for (int64_t i = 0; i < shape[depth]; i++) {
    nx_list_append_v(l, nxt_build_nested(shape, ndim, depth + 1, c, cursor));
  }
  return nxv_from_list(l);
}

static NxV nxt_tensor_to_value(NxTensor* t) {
  NxTensor* c = nxt_contig(t);
  if (t->ndim == 0) {
    int64_t p = c->offset;
    if (c->dtype == NXT_BOOL) return nxv_from_bool(nxt_raw_get_i64(c, p));
    if (nxt_dtype_is_int(c->dtype)) return nxv_from_i64(nxt_raw_get_i64(c, p));
    return nxv_from_f64(nxt_raw_get_f64(c, p));
  }
  int64_t cursor = 0;
  return nxt_build_nested(t->shape, t->ndim, 0, c, &cursor);
}

/* ---- Tensor formatting (`repr` / `str`) ----------------------------- */

static void nxt_fmt_cell_buf(NxBuf* b, NxTensor* c, int64_t idx, char* tmp) {
  int64_t p = c->offset + idx;
  if (c->dtype == NXT_BOOL) { nx_buf_append_cstr(b, nxt_raw_get_i64(c, p) ? "True" : "False"); return; }
  if (nxt_dtype_is_int(c->dtype)) {
    int len = snprintf(tmp, 64, "%lld", (long long)nxt_raw_get_i64(c, p));
    nx_buf_append(b, tmp, len);
    return;
  }
  {
    double x = nxt_raw_get_f64(c, p);
    int len = nxt_fmt_tensor_f64_buf(tmp, x);
    nx_buf_append(b, tmp, len);
  }
}

static void nxt_fmt_rec(NxBuf* b, const int64_t* shape, int ndim, int depth, NxTensor* c, int64_t* cursor, char* tmp) {
  if (depth == ndim) { nxt_fmt_cell_buf(b, c, (*cursor)++, tmp); return; }
  nx_buf_append_char(b, '[');
  for (int64_t i = 0; i < shape[depth]; i++) {
    if (i) nx_buf_append_cstr(b, ", ");
    nxt_fmt_rec(b, shape, ndim, depth + 1, c, cursor, tmp);
  }
  nx_buf_append_char(b, ']');
}

static void nxt_fmt_tensor_data_buf(NxBuf* b, NxTensor* t) {
  char tmp[512];
  int64_t n = t->numel;
  if (n == 0) {
    if (t->ndim == 1 && t->shape[0] == 0) { nx_buf_append_cstr(b, "[]"); return; }
    nx_buf_append_cstr(b, "<empty shape=");
    nx_buf_append_cstr(b, nxt_shape_str(t->shape, t->ndim));
    nx_buf_append_char(b, '>');
    return;
  }
  NxTensor* c = nxt_contig(t);
  if (n > 256) {
    nx_buf_append_cstr(b, "shape=");
    nx_buf_append_cstr(b, nxt_shape_str(t->shape, t->ndim));
    nx_buf_append_cstr(b, " [");
    for (int64_t i = 0; i < 24; i++) {
      if (i) nx_buf_append_cstr(b, ", ");
      nxt_fmt_cell_buf(b, c, i, tmp);
    }
    snprintf(tmp, sizeof(tmp), " ... %lld more]", (long long)(n - 24));
    nx_buf_append_cstr(b, tmp);
    return;
  }
  if (t->ndim == 0) { nxt_fmt_cell_buf(b, c, 0, tmp); return; }
  {
    int64_t cursor = 0;
    nxt_fmt_rec(b, t->shape, t->ndim, 0, c, &cursor, tmp);
  }
}

static void nxt_repr_to_buf(NxBuf* b, NxTensor* t) {
  nx_buf_append_cstr(b, "tensor(");
  nxt_fmt_tensor_data_buf(b, t);
  nx_buf_append_cstr(b, ", dtype=");
  nx_buf_append_cstr(b, nxt_dtype_name(t->dtype));
  nx_buf_append_char(b, ')');
}

/* ---- Truthiness / len / comparison ---------------------------------- */

static int64_t nxt_truthy(NxV v) {
  if (v.kind != VK_TENSOR) return nxv_truthy(v);
  NxTensor* t = v.u.t;
  if (t->numel != 1) nx_panic("Boolean value of a tensor with more than one element is ambiguous");
  return nxt_get_f64(t, 0) != 0.0 ? 1 : 0;
}

static int64_t nxt_len(NxTensor* t) {
  if (t->ndim == 0) nx_panic("len() of a 0-D tensor");
  return t->shape[0];
}

static int nxt_vs_eq(NxTensor* a, NxTensor* b) {
  if (a == b) return 1;
  if (a->ndim != b->ndim) return 0;
  for (int d = 0; d < a->ndim; d++) if (a->shape[d] != b->shape[d]) return 0;
  int ints = !nxt_dtype_is_float(a->dtype) && !nxt_dtype_is_float(b->dtype);
  for (int64_t i = 0; i < a->numel; i++) {
    if (ints) { if (nxt_get_i64(a, i) != nxt_get_i64(b, i)) return 0; }
    else if (nxt_get_f64(a, i) != nxt_get_f64(b, i)) return 0;
  }
  return 1;
}

static int nxt_vs_cmp(NxV a, NxV b) {
  NxTensor* ta;
  NxTensor* tb;
  if (a.kind == VK_TENSOR) ta = a.u.t;
  else if (nxv_is_num(a)) ta = nxt_value_to_tensor(a);
  else nxt_fail("comparison requires tensor");
  if (b.kind == VK_TENSOR) tb = b.u.t;
  else if (nxv_is_num(b)) tb = nxt_value_to_tensor(b);
  else nxt_fail("comparison requires tensors");
  if (ta->numel != 1 || tb->numel != 1) {
    nx_panic("ordering tensors with '<' requires scalar (one-element) tensors; use lt/le/gt/ge for elementwise comparison");
  }
  double x = nxt_get_f64(ta, 0), y = nxt_get_f64(tb, 0);
  if (isnan(x) || isnan(y)) return 2; /* unordered */
  return x < y ? -1 : (x > y ? 1 : 0);
}

/* ---- Indexing ------------------------------------------------------- */

static int64_t nxt_norm_index(int64_t i, int64_t len, const char* what) {
  int64_t orig = i;
  if (i < 0) i += len;
  if (i < 0 || i >= len) nxt_fail("%s index %lld out of range for size %lld", what, (long long)orig, (long long)len);
  return i;
}

static void nxt_slice_bounds(int64_t lo, int64_t hi, int64_t len, int64_t* start, int64_t* end) {
  int64_t s = lo < 0 ? 0 : (lo > len ? len : lo);
  int64_t e = hi < s ? s : (hi > len ? len : hi);
  *start = s;
  *end = e;
}

static NxV nxt_index_v(NxTensor* t, NxV key) {
  if (key.kind == VK_INT) {
    if (t->ndim == 0) nx_panic("cannot index a 0-D tensor");
    int64_t i = nx_int_to_i64(key.u.i);
    int64_t ix = nxt_norm_index(i, t->shape[0], "tensor");
    return nxv_from_tensor(nxt_select(t, 0, ix));
  }
  if (key.kind == VK_BOOL) {
    int64_t ix = key.u.b ? 1 : 0;
    if (t->ndim == 0 || ix >= t->shape[0]) nx_panic("boolean index out of range");
    return nxv_from_tensor(nxt_select(t, 0, ix));
  }
  if (key.kind == VK_LIST) {
    NxList* l = key.u.l;
    NxTensor* cur = t;
    int dim = 0;
    for (int64_t k = 0; k < l->len; k++) {
      NxV item = nx_list_elem_v(l, k);
      if (item.kind == VK_NONE) { dim += 1; continue; }
      if (item.kind == VK_INT) {
        if (dim >= cur->ndim) nx_panic("too many indices for tensor");
        int64_t i = nx_int_to_i64(item.u.i);
        int64_t ix = nxt_norm_index(i, cur->shape[dim], "tensor");
        cur = nxt_select(cur, dim, ix);
      } else if (item.kind == VK_BOOL) {
        if (dim >= cur->ndim) nx_panic("too many indices for tensor");
        int64_t ix = item.u.b ? 1 : 0;
        if (ix >= cur->shape[dim]) nx_panic("boolean index out of range");
        cur = nxt_select(cur, dim, ix);
      } else if (item.kind == VK_LIST) {
        if (dim >= cur->ndim) nx_panic("too many indices for tensor");
        {
          NxList* pair = item.u.l;
          if (pair->len != 2) nx_panic("slice indices must be a [start, end] pair");
          int64_t lo = nxt_as_i64(nx_list_elem_v(pair, 0), "slice start");
          int64_t hi = nxt_as_i64(nx_list_elem_v(pair, 1), "slice end");
          int64_t sz = cur->shape[dim];
          if (lo < 0) lo += sz;
          if (hi < 0) hi += sz;
          int64_t s = 0, e = 0;
          nxt_slice_bounds(lo, hi, sz, &s, &e);
          if (e > s) cur = nxt_narrow(cur, dim, s, e - s);
          dim += 1;
        }
      } else {
        nxt_fail("unsupported tensor index type '%s'", nxt_vtype_name(item));
      }
    }
    return nxv_from_tensor(cur);
  }
  nxt_fail("unsupported tensor index type '%s'", nxt_vtype_name(key));
  return nxv_none();
}

/* ---- Argument helpers ----------------------------------------------- */

static int nxt_kwarg(const NxtCall* c, const char* name, NxV* out) {
  for (int i = 0; i < c->nkwargs; i++) {
    if (strcmp(c->kwn[i], name) == 0) { *out = c->kwv[i]; return 1; }
  }
  return 0;
}

static int nxt_opt_at(const NxtCall* c, int pos, const char* name, NxV* out) {
  if (pos >= 0 && pos < c->nargs) { *out = c->args[pos]; return 1; }
  return nxt_kwarg(c, name, out);
}

/* Method-style access: position 0 is the receiver. */
static int nxt_opt(const NxtCall* c, int pos, const char* name, NxV* out) {
  if (pos == 0) { *out = c->self; return 1; }
  return nxt_opt_at(c, pos - 1, name, out);
}

/* Function-style access: position 0 is the first positional argument. */
static int nxt_fopt(const NxtCall* c, int pos, const char* name, NxV* out) {
  return nxt_opt_at(c, pos, name, out);
}

static NxV nxt_need(const NxtCall* c, int pos, const char* name, const char* fname) {
  NxV v;
  if (nxt_opt(c, pos, name, &v)) return v;
  nxt_fail("%s() missing argument '%s'", fname, name);
  return nxv_none();
}

static NxV nxt_fneed(const NxtCall* c, int pos, const char* name, const char* fname) {
  NxV v;
  if (nxt_fopt(c, pos, name, &v)) return v;
  nxt_fail("%s() missing required argument: '%s'", fname, name);
  return nxv_none();
}

static double nxt_as_f64(NxV v, const char* what) {
  if (v.kind == VK_FLOAT) return v.u.f;
  if (v.kind == VK_BOOL) return v.u.b ? 1.0 : 0.0;
  if (v.kind == VK_INT) return nxv_to_f64(v);
  nxt_fail("%s must be a number, got '%s'", what, nxt_vtype_name(v));
  return 0.0;
}

static int64_t nxt_as_i64(NxV v, const char* what) {
  if (v.kind == VK_INT) return nx_int_to_i64(v.u.i);
  if (v.kind == VK_BOOL) return v.u.b ? 1 : 0;
  if (v.kind == VK_FLOAT) {
    double f = v.u.f;
    if (f == trunc(f) && isfinite(f)) return (int64_t)f;
  }
  nxt_fail("%s must be an integer, got '%s'", what, nxt_vtype_name(v));
  return 0;
}

static int64_t nxt_as_usize(NxV v, const char* what) {
  int64_t n = nxt_as_i64(v, what);
  if (n < 0) nxt_fail("%s must be non-negative, got %lld", what, (long long)n);
  return n;
}

static int64_t nxt_as_isize(NxV v, const char* what) { return nxt_as_i64(v, what); }

static int nxt_as_bool(NxV v, const char* what) {
  if (v.kind == VK_BOOL) return v.u.b != 0;
  nxt_fail("%s must be a bool, got '%s'", what, nxt_vtype_name(v));
  return 0;
}

static const char* nxt_as_str(NxV v, const char* what, int64_t* len) {
  if (v.kind != VK_STR) nxt_fail("%s must be a string, got '%s'", what, nxt_vtype_name(v));
  if (len) *len = v.u.s->len;
  return v.u.s->data;
}

static const char* nxt_as_cstr(NxV v, const char* what) {
  int64_t len = 0;
  const char* d = nxt_as_str(v, what, &len);
  char* p = (char*)nx_alloc((size_t)len + 1);
  if (len) memcpy(p, d, (size_t)len);
  p[len] = 0;
  return p;
}

static int nxt_as_dtype(NxV v) {
  if (v.kind == VK_STR) {
    char* s = (char*)nxt_as_cstr(v, "dtype");
    int dt = nxt_dtype_from_name(s);
    if (dt < 0) nxt_fail("unknown dtype '%s'", s);
    return dt;
  }
  nxt_fail("dtype must be a string, got '%s'", nxt_vtype_name(v));
  return NXT_F32;
}

static void nxt_as_shape(NxV v, const char* what, int64_t* out, int* ndim) {
  if (v.kind == VK_LIST) {
    int64_t n = v.u.l->len;
    if (n > NXT_MAX_DIMS) nxt_fail("tensor rank %lld exceeds the maximum of %d", (long long)n, NXT_MAX_DIMS);
    for (int64_t i = 0; i < n; i++) out[i] = nxt_as_usize(nx_list_elem_v(v.u.l, i), what);
    *ndim = (int)n;
    return;
  }
  if (v.kind == VK_INT && v.u.i.big == NULL && v.u.i.v >= 0) {
    out[0] = v.u.i.v; *ndim = 1; return;
  }
  nxt_fail("%s must be a list or tuple of integers, got '%s'", what, nxt_vtype_name(v));
}

static int nxt_opt_dtype(const NxtCall* c, int pos, const char* name, int deflt) {
  NxV v;
  if (nxt_opt(c, pos, name, &v) && v.kind != VK_NONE) return nxt_as_dtype(v);
  return deflt;
}

/* Shape from `start_pos` onwards (function-call argument positions). */
static int nxt_shape_from_args(const NxtCall* c, int start_pos, const char* what, int64_t* out) {
  int count = c->nargs - start_pos;
  if (count == 1 && c->args[start_pos].kind == VK_LIST) {
    int nd = 0;
    nxt_as_shape(c->args[start_pos], what, out, &nd);
    return nd;
  }
  if (count > NXT_MAX_DIMS) nxt_fail("tensor rank %d exceeds the maximum of %d", count, NXT_MAX_DIMS);
  for (int i = 0; i < count; i++) out[i] = nxt_as_usize(c->args[start_pos + i], what);
  return count;
}

static void nxt_u64_push(NxtI64Buf* b, int64_t x) { nxt_i64_push(b, x); }

/* ---- Elementwise tensor arithmetic ---------------------------------- */

enum { NXT_OP_ADD = 0, NXT_OP_SUB = 1, NXT_OP_MUL = 2, NXT_OP_DIV = 3, NXT_OP_POW = 4, NXT_OP_MAX = 5, NXT_OP_MIN = 6 };

static double nxt_fmax(double a, double b) { if (isnan(a)) return b; if (isnan(b)) return a; return a > b ? a : b; }
static double nxt_fmin(double a, double b) { if (isnan(a)) return b; if (isnan(b)) return a; return a < b ? a : b; }

static double nxt_apply_f64(int op, double a, double b) {
  switch (op) {
    case NXT_OP_ADD: return a + b;
    case NXT_OP_SUB: return a - b;
    case NXT_OP_MUL: return a * b;
    case NXT_OP_DIV: return a / b;
    case NXT_OP_POW: return pow(a, b);
    case NXT_OP_MAX: return nxt_fmax(a, b);
    case NXT_OP_MIN: return nxt_fmin(a, b);
  }
  return 0.0;
}

static int64_t nxt_apply_i64(int op, int64_t a, int64_t b) {
  uint64_t ua = (uint64_t)a, ub = (uint64_t)b;
  switch (op) {
    case NXT_OP_ADD: return (int64_t)(ua + ub);
    case NXT_OP_SUB: return (int64_t)(ua - ub);
    case NXT_OP_MUL: return (int64_t)(ua * ub);
    case NXT_OP_DIV:
      if (b == 0) return 0;
      if (a == INT64_MIN && b == -1) return INT64_MIN;
      return a / b;
    case NXT_OP_POW: {
      if (b < 0) return 0;
      if ((uint64_t)b > 4294967295ULL) { if (a == 0) return 0; if (a == 1) return 1; return 0; }
      {
        int64_t r = 1, base = a;
        uint64_t e = (uint64_t)b;
        while (e) {
          if (e & 1) r = (int64_t)((uint64_t)r * (uint64_t)base);
          base = (int64_t)((uint64_t)base * (uint64_t)base);
          e >>= 1;
        }
        return r;
      }
    }
    case NXT_OP_MAX: return a > b ? a : b;
    case NXT_OP_MIN: return a < b ? a : b;
  }
  return 0;
}

static void nxt_bcast_strides(NxTensor* t, const int64_t* out_shape, int ndim, int64_t* bs) {
  for (int d = 0; d < ndim; d++) bs[d] = 0;
  int lead = ndim - t->ndim;
  for (int d = 0; d < t->ndim; d++) {
    int od = lead + d;
    if (t->shape[d] == out_shape[od]) bs[od] = t->strides[d];
    else if (t->shape[d] == 1) bs[od] = 0;
    else nxt_fail("shape error: operand shape %s is not broadcastable to %s", nxt_shape_str(t->shape, t->ndim), nxt_shape_str(out_shape, ndim));
  }
}

static int64_t nxt_bcast_off(const int64_t* bs, const int64_t* out_shape, int ndim, int64_t flat) {
  int64_t off = 0;
  for (int d = ndim - 1; d >= 0; d--) {
    int64_t sz = out_shape[d];
    if (sz == 0) continue;
    int64_t i = flat % sz;
    flat /= sz;
    off += i * bs[d];
  }
  return off;
}

static NxTensor* nxt_binary_op(NxTensor* a, NxTensor* b, int op) {
  int64_t out_shape[NXT_MAX_DIMS];
  int ndim = nxt_bcast_shape2_err(a->shape, a->ndim, b->shape, b->ndim, out_shape);
  int outdt;
  if (op == NXT_OP_DIV && !nxt_dtype_is_float(a->dtype) && !nxt_dtype_is_float(b->dtype)) outdt = NXT_F64;
  else if (op == NXT_OP_POW) outdt = (nxt_dtype_is_float(a->dtype) || nxt_dtype_is_float(b->dtype)) ? nxt_promote_dtype(a->dtype, b->dtype) : NXT_F64;
  else outdt = nxt_promote_dtype(a->dtype, b->dtype);
  NxTensor* out = nxt_new(outdt, ndim, out_shape);
  int64_t n = out->numel;
  if (n == 0) return out;
  int64_t bsa[NXT_MAX_DIMS], bsb[NXT_MAX_DIMS];
  nxt_bcast_strides(a, out_shape, ndim, bsa);
  nxt_bcast_strides(b, out_shape, ndim, bsb);
  int int_out = !nxt_dtype_is_float(outdt) && outdt != NXT_BOOL;
  int a_int = !nxt_dtype_is_float(a->dtype) && a->dtype != NXT_BOOL;
  int b_int = !nxt_dtype_is_float(b->dtype) && b->dtype != NXT_BOOL;
  int integer_math = int_out && a_int && b_int && op != NXT_OP_DIV && op != NXT_OP_POW;
  int bool_minmax = (op == NXT_OP_MAX || op == NXT_OP_MIN) && a->dtype == NXT_BOOL && b->dtype == NXT_BOOL;
  int f32_math = outdt == NXT_F32 && a->dtype == NXT_F32 && b->dtype == NXT_F32;
  for (int64_t flat = 0; flat < n; flat++) {
    int64_t pa = a->offset + nxt_bcast_off(bsa, out_shape, ndim, flat);
    int64_t pb = b->offset + nxt_bcast_off(bsb, out_shape, ndim, flat);
    if (integer_math) {
      nxt_raw_set_i64(out, flat, nxt_apply_i64(op, nxt_raw_get_i64(a, pa), nxt_raw_get_i64(b, pb)));
    } else if (bool_minmax) {
      int64_t x = nxt_raw_get_i64(a, pa), y = nxt_raw_get_i64(b, pb);
      nxt_raw_set_i64(out, flat, op == NXT_OP_MAX ? (x > y ? x : y) : (x < y ? x : y));
    } else if (f32_math) {
      float x = (float)nxt_raw_get_f64(a, pa), y = (float)nxt_raw_get_f64(b, pb), r = 0.0f;
      switch (op) {
        case NXT_OP_ADD: r = x + y; break;
        case NXT_OP_SUB: r = x - y; break;
        case NXT_OP_MUL: r = x * y; break;
        case NXT_OP_DIV: r = x / y; break;
        case NXT_OP_POW: r = powf(x, y); break;
        case NXT_OP_MAX: r = fmaxf(x, y); break;
        case NXT_OP_MIN: r = fminf(x, y); break;
      }
      nxt_raw_set_f64(out, flat, (double)r);
    } else {
      nxt_raw_set_f64(out, flat, nxt_apply_f64(op, nxt_raw_get_f64(a, pa), nxt_raw_get_f64(b, pb)));
    }
  }
  return out;
}

static NxTensor* nxt_scalar_op(NxTensor* a, double s, int op) {
  int outdt = nxt_dtype_is_float(a->dtype) ? a->dtype : (op == NXT_OP_DIV ? NXT_F64 : a->dtype);
  NxTensor* out = nxt_new(outdt, a->ndim, a->shape);
  int integer_math = !nxt_dtype_is_float(outdt) && outdt != NXT_BOOL && !nxt_dtype_is_float(a->dtype) && op != NXT_OP_DIV && op != NXT_OP_POW;
  int f32_math = outdt == NXT_F32 && a->dtype == NXT_F32;
  float s32 = (float)s;
  for (int64_t i = 0; i < out->numel; i++) {
    if (integer_math) {
      nxt_set_i64(out, i, nxt_apply_i64(op, nxt_get_i64(a, i), nxt_float_to_int(s)));
    } else if (outdt == NXT_BOOL) {
      double x = nxt_apply_f64(op, nxt_get_f64(a, i), s);
      nxt_set_i64(out, i, (x != 0.0 && !isnan(x)) ? 1 : 0);
    } else if (f32_math) {
      float x = (float)nxt_get_f64(a, i), r = 0.0f;
      switch (op) {
        case NXT_OP_ADD: r = x + s32; break;
        case NXT_OP_SUB: r = x - s32; break;
        case NXT_OP_MUL: r = x * s32; break;
        case NXT_OP_DIV: r = x / s32; break;
        case NXT_OP_POW: r = powf(x, s32); break;
        case NXT_OP_MAX: r = fmaxf(x, s32); break;
        case NXT_OP_MIN: r = fminf(x, s32); break;
      }
      nxt_set_f64(out, i, (double)r);
    } else {
      nxt_set_f64(out, i, nxt_apply_f64(op, nxt_get_f64(a, i), s));
    }
  }
  return out;
}

static NxTensor* nxt_neg(NxTensor* a);

/* Tensor-scalar arithmetic: `reflected` swaps the operand order (`s op t`). */
static NxTensor* nxt_tensor_scalar(NxTensor* t, double s, int op, int reflected) {
  if (!reflected) {
    if (op == NXT_OP_MAX || op == NXT_OP_MIN) {
      NxTensor* out = nxt_new(t->dtype, t->ndim, t->shape);
      for (int64_t i = 0; i < out->numel; i++) {
        double x = nxt_get_f64(t, i);
        nxt_set_f64(out, i, op == NXT_OP_MAX ? nxt_fmax(x, s) : nxt_fmin(x, s));
      }
      return out;
    }
    return nxt_scalar_op(t, s, op);
  }
  if (op == NXT_OP_SUB) {
    NxTensor* neg = nxt_neg(t);
    return nxt_scalar_op(neg, s, NXT_OP_ADD);
  }
  if (op == NXT_OP_DIV || op == NXT_OP_POW) {
    int dt = nxt_dtype_is_float(t->dtype) ? t->dtype : NXT_F64;
    NxTensor* out = nxt_new(dt, t->ndim, t->shape);
    for (int64_t i = 0; i < out->numel; i++) {
      double x = nxt_get_f64(t, i);
      nxt_set_f64(out, i, op == NXT_OP_DIV ? (s / x) : pow(s, x));
    }
    return out;
  }
  if (op == NXT_OP_MAX || op == NXT_OP_MIN) {
    NxTensor* out = nxt_new(t->dtype, t->ndim, t->shape);
    for (int64_t i = 0; i < out->numel; i++) {
      double x = nxt_get_f64(t, i);
      nxt_set_f64(out, i, op == NXT_OP_MAX ? nxt_fmax(x, s) : nxt_fmin(x, s));
    }
    return out;
  }
  return nxt_scalar_op(t, s, op);
}

static int nxt_is_scalar_v(NxV v) { return v.kind == VK_INT || v.kind == VK_FLOAT || v.kind == VK_BOOL; }

static NxV nxt_bin_v(int op, NxV a, NxV b) {
  int mop;
  switch (op) {
    case 0: mop = NXT_OP_ADD; break;
    case 1: mop = NXT_OP_SUB; break;
    case 2: mop = NXT_OP_MUL; break;
    case 3: mop = NXT_OP_DIV; break;
    case 6: mop = NXT_OP_POW; break;
    default: nx_panic("unsupported tensor operator");
  }
  if (nxt_is_scalar_v(a) && nxt_is_scalar_v(b)) {
    double x = nxv_to_f64(a), y = nxv_to_f64(b);
    switch (mop) {
      case NXT_OP_ADD: return nxv_from_f64(x + y);
      case NXT_OP_SUB: return nxv_from_f64(x - y);
      case NXT_OP_MUL: return nxv_from_f64(x * y);
      case NXT_OP_DIV:
        if (y == 0.0) nx_panic("division by zero");
        return nxv_from_f64(x / y);
      case NXT_OP_POW: return nxv_from_f64(pow(x, y));
    }
  }
  if (nxt_is_scalar_v(a) && b.kind == VK_TENSOR) {
    return nxv_from_tensor(nxt_tensor_scalar(b.u.t, nxv_to_f64(a), mop, 1));
  }
  if (a.kind == VK_TENSOR && nxt_is_scalar_v(b)) {
    return nxv_from_tensor(nxt_tensor_scalar(a.u.t, nxv_to_f64(b), mop, 0));
  }
  if (a.kind == VK_TENSOR || nxt_is_scalar_v(a)) {
    if (b.kind == VK_TENSOR || nxt_is_scalar_v(b)) {
      /* One side is scalar and the other is scalar (handled above) or tensor. */
    }
  }
  if ((a.kind == VK_TENSOR || nxt_is_scalar_v(a)) && (b.kind == VK_TENSOR || nxt_is_scalar_v(b))) {
    NxTensor* ta = nxt_value_to_tensor(a);
    NxTensor* tb = nxt_value_to_tensor(b);
    return nxv_from_tensor(nxt_binary_op(ta, tb, mop));
  }
  nxt_fail("expected a tensor or number, got '%s'", a.kind != VK_TENSOR && !nxt_is_scalar_v(a) ? nxt_vtype_name(a) : nxt_vtype_name(b));
  return nxv_none();
}

/* ---- Comparisons ---------------------------------------------------- */

/* kind: 0 Eq, 1 Ne, 2 Lt, 3 Le, 4 Gt, 5 Ge */
static NxTensor* nxt_equal(NxTensor* a, NxTensor* b) {
  int64_t out_shape[NXT_MAX_DIMS];
  int ndim = nxt_bcast_shape2_err(a->shape, a->ndim, b->shape, b->ndim, out_shape);
  NxTensor* out = nxt_new(NXT_BOOL, ndim, out_shape);
  int64_t n = out->numel;
  if (n == 0) return out;
  int64_t bsa[NXT_MAX_DIMS], bsb[NXT_MAX_DIMS];
  nxt_bcast_strides(a, out_shape, ndim, bsa);
  nxt_bcast_strides(b, out_shape, ndim, bsb);
  int use_int = !nxt_dtype_is_float(a->dtype) && !nxt_dtype_is_float(b->dtype);
  for (int64_t flat = 0; flat < n; flat++) {
    int64_t pa = a->offset + nxt_bcast_off(bsa, out_shape, ndim, flat);
    int64_t pb = b->offset + nxt_bcast_off(bsb, out_shape, ndim, flat);
    int eq;
    if (use_int) eq = nxt_raw_get_i64(a, pa) == nxt_raw_get_i64(b, pb);
    else eq = nxt_raw_get_f64(a, pa) == nxt_raw_get_f64(b, pb);
    nxt_raw_set_i64(out, flat, eq ? 1 : 0);
  }
  return out;
}

static NxTensor* nxt_compare_scalar(NxTensor* a, double s, int kind) {
  NxTensor* out = nxt_new(NXT_BOOL, a->ndim, a->shape);
  for (int64_t i = 0; i < out->numel; i++) {
    double x = nxt_get_f64(a, i);
    int r = 0;
    switch (kind) {
      case 0: r = x == s; break;
      case 1: r = x != s; break;
      case 2: r = x < s; break;
      case 3: r = x <= s; break;
      case 4: r = x > s; break;
      case 5: r = x >= s; break;
    }
    nxt_set_i64(out, i, r ? 1 : 0);
  }
  return out;
}

/* ---- Unary elementwise functions ------------------------------------ */

static NxTensor* nxt_neg(NxTensor* a) {
  NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
  if (nxt_dtype_is_float(a->dtype)) {
    for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, -nxt_get_f64(a, i));
  } else {
    for (int64_t i = 0; i < out->numel; i++) nxt_set_i64(out, i, (int64_t)(0ULL - (uint64_t)nxt_get_i64(a, i)));
  }
  return out;
}

static NxTensor* nxt_abs_t(NxTensor* a) {
  NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
  if (nxt_dtype_is_float(a->dtype)) {
    for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, fabs(nxt_get_f64(a, i)));
  } else {
    for (int64_t i = 0; i < out->numel; i++) {
      int64_t x = nxt_get_i64(a, i);
      if (x < 0) x = (x == INT64_MIN) ? INT64_MAX : -x;
      nxt_set_i64(out, i, x);
    }
  }
  return out;
}

static NxTensor* nxt_unary_map(NxTensor* a, double (*fn)(double)) {
  NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
  for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, fn(nxt_get_f64(a, i)));
  return out;
}

static int nxt_float_out(int dt) { return nxt_dtype_is_float(dt) ? dt : NXT_F32; }

static double nxt_sigmoid(double x) {
  if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
  { double e = exp(x); return e / (1.0 + e); }
}

static double nxt_erf_approx(double x) {
  double sign = x < 0.0 ? -1.0 : 1.0;
  double ax = fabs(x);
  double t = 1.0 / (1.0 + 0.3275911 * ax);
  double y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return sign * y;
}

static float nxt_sigmoid_f32(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
  { float e = expf(x); return e / (1.0f + e); }
}

static float nxt_erf_approx_f32(float x) {
  float sign = x < 0.0f ? -1.0f : 1.0f;
  float ax = fabsf(x);
  float t = 1.0f / (1.0f + 0.3275911f * ax);
  float y = 1.0f - ((((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t) + 0.254829592f) * t * expf(-ax * ax);
  return sign * y;
}

static NxTensor* nxt_float_unary(NxTensor* a, int kind, double param) {
  /* kind: 0 sigmoid, 1 tanh, 2 leaky_relu, 3 silu, 4 gelu exact, 5 gelu tanh */
  int outdt = nxt_float_out(a->dtype);
  NxTensor* out = nxt_new(outdt, a->ndim, a->shape);
  if (a->dtype == NXT_F32) {
    float c32 = sqrtf(2.0f / 3.14159265358979323846f);
    float p32 = (float)param;
    float inv_sqrt2 = 0.70710678118654752440f;
    for (int64_t i = 0; i < out->numel; i++) {
      float x = (float)nxt_get_f64(a, i), y = 0.0f;
      switch (kind) {
        case 0: y = nxt_sigmoid_f32(x); break;
        case 1: y = tanhf(x); break;
        case 2: y = x > 0.0f ? x : x * p32; break;
        case 3: y = x * nxt_sigmoid_f32(x); break;
        case 4: y = 0.5f * x * (1.0f + nxt_erf_approx_f32(x * inv_sqrt2)); break;
        case 5: y = 0.5f * x * (1.0f + tanhf(c32 * (x + 0.044715f * x * x * x))); break;
      }
      nxt_set_f64(out, i, (double)y);
    }
    return out;
  }
  double c = sqrt(2.0 / 3.14159265358979323846);
  for (int64_t i = 0; i < out->numel; i++) {
    double x = nxt_get_f64(a, i), y = 0.0;
    switch (kind) {
      case 0: y = nxt_sigmoid(x); break;
      case 1: y = tanh(x); break;
      case 2: y = x > 0.0 ? x : x * param; break;
      case 3: y = x * nxt_sigmoid(x); break;
      case 4: y = 0.5 * x * (1.0 + nxt_erf_approx(x / 1.41421356237309504880)); break;
      case 5: y = 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x))); break;
    }
    nxt_set_f64(out, i, y);
  }
  return out;
}

static NxTensor* nxt_relu(NxTensor* a) {
  if (a->dtype == NXT_F32) {
    NxTensor* out = nxt_new(NXT_F32, a->ndim, a->shape);
    for (int64_t i = 0; i < out->numel; i++) { float x = (float)nxt_get_f64(a, i); nxt_set_f64(out, i, (double)(x > 0.0f ? x : 0.0f)); }
    return out;
  }
  if (nxt_dtype_is_float(a->dtype)) {
    NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
    for (int64_t i = 0; i < out->numel; i++) { double x = nxt_get_f64(a, i); nxt_set_f64(out, i, x > 0.0 ? x : 0.0); }
    return out;
  }
  {
    NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
    for (int64_t i = 0; i < out->numel; i++) { int64_t x = nxt_get_i64(a, i); nxt_set_i64(out, i, x > 0 ? x : 0); }
    return out;
  }
}

static NxTensor* nxt_clamp(NxTensor* a, double lo, double hi) {
  NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
  for (int64_t i = 0; i < out->numel; i++) {
    double x = nxt_fmax(nxt_get_f64(a, i), lo);
    x = nxt_fmin(x, hi);
    nxt_set_f64(out, i, x);
  }
  return out;
}

/* ---- Matrix multiplication and dot products ------------------------- */

static NxTensor* nxt_matmul(NxTensor* a, NxTensor* b) {
  if (a->ndim == 0 || b->ndim == 0) nx_panic("matmul requires at least 1-D operands; use '*' for scalars");
  int outdt = nxt_promote_dtype(a->dtype, b->dtype);
  if (outdt == NXT_BOOL) outdt = NXT_I64;
  int a1d = a->ndim == 1, b1d = b->ndim == 1;
  NxTensor* a2 = a;
  NxTensor* b2 = b;
  if (a1d) {
    int64_t sh[2] = {1, a->shape[0]};
    int64_t st[2] = {a->shape[0], 1};
    a2 = nxt_view(a, 2, sh, st, a->offset);
  }
  if (b1d) {
    int64_t sh[2] = {b->shape[0], 1};
    int64_t st[2] = {1, 1};
    b2 = nxt_view(b, 2, sh, st, b->offset);
  }
  int and_ = a2->ndim, bnd = b2->ndim;
  int64_t m = a2->shape[and_ - 2], k = a2->shape[and_ - 1];
  int64_t kb = b2->shape[bnd - 2], n = b2->shape[bnd - 1];
  if (k != kb) {
    nxt_fail("matmul dimension mismatch: %s and %s (inner dimensions %lld and %lld)",
             nxt_shape_str(a->shape, a->ndim), nxt_shape_str(b->shape, b->ndim), (long long)k, (long long)kb);
  }
  int abd = and_ - 2, bbd = bnd - 2;
  int64_t out_batch[NXT_MAX_DIMS];
  int batch_dims = nxt_bcast_shape2_err(a2->shape, abd, b2->shape, bbd, out_batch);
  NxTensor* ac = nxt_copy_contig(a2);
  NxTensor* bc = nxt_copy_contig(b2);
  int64_t final_shape[NXT_MAX_DIMS];
  int fnd = 0;
  for (int d = 0; d < batch_dims; d++) final_shape[fnd++] = out_batch[d];
  if (!a1d) final_shape[fnd++] = m;
  if (!b1d) final_shape[fnd++] = n;
  NxTensor* out = nxt_new(outdt, fnd, final_shape);
  int64_t abs_[NXT_MAX_DIMS], bbs[NXT_MAX_DIMS];
  for (int d = 0; d < batch_dims; d++) { abs_[d] = 0; bbs[d] = 0; }
  for (int d = 0; d < abd; d++) {
    int od = batch_dims - abd + d;
    if (a2->shape[d] == out_batch[od]) abs_[od] = ac->strides[d];
    else if (a2->shape[d] == 1) abs_[od] = 0;
    else nxt_fail("batch dimensions %s and %s are not broadcastable", nxt_shape_str(a2->shape, abd), nxt_shape_str(out_batch, batch_dims));
  }
  for (int d = 0; d < bbd; d++) {
    int od = batch_dims - bbd + d;
    if (b2->shape[d] == out_batch[od]) bbs[od] = bc->strides[d];
    else if (b2->shape[d] == 1) bbs[od] = 0;
    else nxt_fail("batch dimensions %s and %s are not broadcastable", nxt_shape_str(b2->shape, bbd), nxt_shape_str(out_batch, batch_dims));
  }
  int64_t batch_n = 1;
  for (int d = 0; d < batch_dims; d++) batch_n *= out_batch[d];
  int use_int = !nxt_dtype_is_float(outdt);
  for (int64_t fb = 0; fb < batch_n; fb++) {
    int64_t a_off = ac->offset, b_off = bc->offset;
    {
      int64_t tmp = fb;
      for (int d = batch_dims - 1; d >= 0; d--) {
        int64_t idx = tmp % out_batch[d];
        tmp /= out_batch[d];
        a_off += idx * abs_[d];
        b_off += idx * bbs[d];
      }
    }
    for (int64_t i = 0; i < m; i++) {
      for (int64_t j = 0; j < n; j++) {
        int64_t oi = (fb * m + i) * n + j;
        if (use_int) {
          uint64_t isum = 0;
          for (int64_t p = 0; p < k; p++) {
            isum += (uint64_t)nxt_raw_get_i64(ac, a_off + i * k + p) * (uint64_t)nxt_raw_get_i64(bc, b_off + p * n + j);
          }
          nxt_raw_set_i64(out, oi, (int64_t)isum);
        } else {
          double sum = 0.0;
          for (int64_t p = 0; p < k; p++) {
            sum += nxt_raw_get_f64(ac, a_off + i * k + p) * nxt_raw_get_f64(bc, b_off + p * n + j);
          }
          nxt_raw_set_f64(out, oi, sum);
        }
      }
    }
  }
  return out;
}

static NxTensor* nxt_dot(NxTensor* a, NxTensor* b) {
  if (a->ndim != 1 || b->ndim != 1) {
    nxt_fail("dot expects two 1-D tensors, got %s and %s", nxt_shape_str(a->shape, a->ndim), nxt_shape_str(b->shape, b->ndim));
  }
  if (a->shape[0] != b->shape[0]) nxt_fail("dot length mismatch: %lld vs %lld", (long long)a->shape[0], (long long)b->shape[0]);
  int outdt = nxt_promote_dtype(a->dtype, b->dtype);
  if (outdt == NXT_BOOL) outdt = NXT_I64;
  NxTensor* out = nxt_new(outdt, 0, NULL);
  if (nxt_dtype_is_float(outdt)) {
    double acc = 0.0;
    for (int64_t i = 0; i < a->shape[0]; i++) acc += nxt_get_f64(a, i) * nxt_get_f64(b, i);
    nxt_raw_set_f64(out, 0, acc);
  } else {
    uint64_t acc = 0;
    for (int64_t i = 0; i < a->shape[0]; i++) acc += (uint64_t)nxt_get_i64(a, i) * (uint64_t)nxt_get_i64(b, i);
    nxt_raw_set_i64(out, 0, (int64_t)acc);
  }
  return out;
}

/* ---- Reductions ----------------------------------------------------- */

static NxTensor* nxt_sum_all(NxTensor* a) {
  int outdt = nxt_dtype_is_float(a->dtype) ? a->dtype : NXT_I64;
  NxTensor* out = nxt_new(outdt, 0, NULL);
  if (nxt_dtype_is_float(outdt)) {
    double acc = 0.0;
    for (int64_t i = 0; i < a->numel; i++) acc += nxt_get_f64(a, i);
    nxt_raw_set_f64(out, 0, acc);
  } else {
    uint64_t acc = 0;
    for (int64_t i = 0; i < a->numel; i++) acc += (uint64_t)nxt_get_i64(a, i);
    nxt_raw_set_i64(out, 0, (int64_t)acc);
  }
  return out;
}

static NxTensor* nxt_mean_all(NxTensor* a) {
  int64_t n = a->numel;
  if (n == 0) return nxt_scalar_t((double)NAN, NXT_F64);
  NxTensor* sum = nxt_sum_all(a);
  int outdt = nxt_dtype_is_float(a->dtype) ? a->dtype : NXT_F64;
  return nxt_scalar_t(nxt_get_f64(sum, 0) / (double)n, outdt);
}

static int nxt_reduction_shape(NxTensor* t, int axis, int keepdim, int64_t* out) {
  int k = 0;
  for (int d = 0; d < t->ndim; d++) {
    if (d == axis) { if (keepdim) out[k++] = 1; }
    else out[k++] = t->shape[d];
  }
  return k;
}

static NxTensor* nxt_sum_axis(NxTensor* t, int axis, int keepdim) {
  int64_t out_shape[NXT_MAX_DIMS];
  int ond = nxt_reduction_shape(t, axis, keepdim, out_shape);
  int outdt = nxt_dtype_is_float(t->dtype) ? t->dtype : NXT_I64;
  NxTensor* out = nxt_new(outdt, ond, out_shape);
  int64_t axis_len = t->shape[axis];
  int64_t outer = 1, inner = 1;
  for (int d = 0; d < axis; d++) outer *= t->shape[d];
  for (int d = axis + 1; d < t->ndim; d++) inner *= t->shape[d];
  for (int64_t o = 0; o < outer; o++) {
    for (int64_t i = 0; i < inner; i++) {
      if (nxt_dtype_is_float(outdt)) {
        double acc = 0.0;
        for (int64_t p = 0; p < axis_len; p++) acc += nxt_get_f64(t, (o * axis_len + p) * inner + i);
        nxt_raw_set_f64(out, o * inner + i, acc);
      } else {
        uint64_t acc = 0;
        for (int64_t p = 0; p < axis_len; p++) acc += (uint64_t)nxt_get_i64(t, (o * axis_len + p) * inner + i);
        nxt_raw_set_i64(out, o * inner + i, (int64_t)acc);
      }
    }
  }
  return out;
}

static NxTensor* nxt_mean_axis(NxTensor* t, int axis, int keepdim) {
  int64_t out_shape[NXT_MAX_DIMS];
  int ond = nxt_reduction_shape(t, axis, keepdim, out_shape);
  int outdt = nxt_dtype_is_float(t->dtype) ? t->dtype : NXT_F64;
  NxTensor* out = nxt_new(outdt, ond, out_shape);
  int64_t axis_len = t->shape[axis];
  int64_t outer = 1, inner = 1;
  for (int d = 0; d < axis; d++) outer *= t->shape[d];
  for (int d = axis + 1; d < t->ndim; d++) inner *= t->shape[d];
  for (int64_t o = 0; o < outer; o++) {
    for (int64_t i = 0; i < inner; i++) {
      double acc = 0.0;
      for (int64_t p = 0; p < axis_len; p++) acc += nxt_get_f64(t, (o * axis_len + p) * inner + i);
      nxt_raw_set_f64(out, o * inner + i, axis_len == 0 ? (double)NAN : acc / (double)axis_len);
    }
  }
  return out;
}

static NxTensor* nxt_reduce_axis_extreme(NxTensor* t, int axis, int keepdim, int is_max) {
  int64_t out_shape[NXT_MAX_DIMS];
  int ond = nxt_reduction_shape(t, axis, keepdim, out_shape);
  int64_t axis_len = t->shape[axis];
  if (axis_len == 0) nx_panic("zero-size array has no identity for maximum/minimum");
  NxTensor* out = nxt_new(t->dtype, ond, out_shape);
  int64_t outer = 1, inner = 1;
  for (int d = 0; d < axis; d++) outer *= t->shape[d];
  for (int d = axis + 1; d < t->ndim; d++) inner *= t->shape[d];
  int integer = !nxt_dtype_is_float(t->dtype);
  for (int64_t o = 0; o < outer; o++) {
    for (int64_t i = 0; i < inner; i++) {
      int64_t first = (o * axis_len) * inner + i;
      if (integer) {
        int64_t best = nxt_get_i64(t, first);
        for (int64_t p = 1; p < axis_len; p++) {
          int64_t v = nxt_get_i64(t, (o * axis_len + p) * inner + i);
          if (is_max ? v > best : v < best) best = v;
        }
        nxt_raw_set_i64(out, o * inner + i, best);
      } else {
        double best = nxt_get_f64(t, first);
        for (int64_t p = 1; p < axis_len; p++) {
          double v = nxt_get_f64(t, (o * axis_len + p) * inner + i);
          if (isnan(v)) best = v;
          else if (isnan(best)) { /* keep NaN */ }
          else if (is_max ? v > best : v < best) best = v;
        }
        nxt_raw_set_f64(out, o * inner + i, best);
      }
    }
  }
  return out;
}

static double nxt_max_all(NxTensor* a) {
  if (a->numel == 0) nx_panic("max of empty tensor");
  double best = nxt_get_f64(a, 0);
  for (int64_t i = 1; i < a->numel; i++) {
    double v = nxt_get_f64(a, i);
    if (isnan(v)) best = v;
    else if (!isnan(best) && v > best) best = v;
  }
  return best;
}

static double nxt_min_all(NxTensor* a) {
  if (a->numel == 0) nx_panic("min of empty tensor");
  double best = nxt_get_f64(a, 0);
  for (int64_t i = 1; i < a->numel; i++) {
    double v = nxt_get_f64(a, i);
    if (isnan(v)) best = v;
    else if (!isnan(best) && v < best) best = v;
  }
  return best;
}

static NxTensor* nxt_argmax(NxTensor* a, int has_axis, int axis) {
  if (!has_axis) {
    if (a->numel == 0) nx_panic("argmax of empty tensor");
    int64_t best_i = 0;
    double best = nxt_get_f64(a, 0);
    for (int64_t i = 1; i < a->numel; i++) {
      double v = nxt_get_f64(a, i);
      if (v > best) { best = v; best_i = i; }
    }
    return nxt_scalar_t((double)best_i, NXT_I64);
  }
  {
    int64_t axis_len = a->shape[axis];
    if (axis_len == 0) nx_panic("argmax over empty axis");
    int64_t out_shape[NXT_MAX_DIMS];
    int ond = nxt_reduction_shape(a, axis, 0, out_shape);
    NxTensor* out = nxt_new(NXT_I64, ond, out_shape);
    int64_t outer = 1, inner = 1;
    for (int d = 0; d < axis; d++) outer *= a->shape[d];
    for (int d = axis + 1; d < a->ndim; d++) inner *= a->shape[d];
    for (int64_t o = 0; o < outer; o++) {
      for (int64_t i = 0; i < inner; i++) {
        int64_t best_p = 0;
        double best = nxt_get_f64(a, (o * axis_len) * inner + i);
        for (int64_t p = 1; p < axis_len; p++) {
          double v = nxt_get_f64(a, (o * axis_len + p) * inner + i);
          if (v > best) { best = v; best_p = p; }
        }
        nxt_raw_set_i64(out, o * inner + i, best_p);
      }
    }
    return out;
  }
}

static NxTensor* nxt_norm(NxTensor* t) {
  NxTensor* sq = nxt_scalar_op(t, 2.0, NXT_OP_POW);
  NxTensor* s = nxt_sum_all(sq);
  return nxt_unary_map(s, sqrt);
}

/* ---- Random number generation (SplitMix64 + Box-Muller) ------------- */

static uint64_t nxt_rng_next(uint64_t* state) {
  uint64_t z;
  *state += 0x9e3779b97f4a7c15ULL;
  z = *state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static double nxt_rng_f64(uint64_t* state) {
  return (double)(nxt_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double nxt_rng_normal(uint64_t* state) {
  double u1 = nxt_rng_f64(state);
  double u2;
  if (u1 < 1e-300) u1 = 1e-300;
  u2 = nxt_rng_f64(state);
  return sqrt(-2.0 * log(u1)) * cos(6.283185307179586476925286766559 * u2);
}

static NxTensor* nxt_randn(const int64_t* shape, int ndim, int dt, uint64_t seed) {
  if (!nxt_dtype_is_float(dt)) nx_panic("randn requires a floating-point dtype");
  NxTensor* t = nxt_new(dt, ndim, shape);
  uint64_t state = seed + 0x9e3779b97f4a7c15ULL;
  for (int64_t i = 0; i < t->numel; i++) nxt_raw_set_f64(t, i, nxt_rng_normal(&state));
  return t;
}

static NxTensor* nxt_rand(const int64_t* shape, int ndim, int dt, uint64_t seed) {
  if (!nxt_dtype_is_float(dt)) nx_panic("rand requires a floating-point dtype");
  NxTensor* t = nxt_new(dt, ndim, shape);
  uint64_t state = seed + 0x9e3779b97f4a7c15ULL;
  for (int64_t i = 0; i < t->numel; i++) nxt_raw_set_f64(t, i, nxt_rng_f64(&state));
  return t;
}

/* ---- Constructors --------------------------------------------------- */

static NxTensor* nxt_arange(double start, double end, double step, int dt) {
  if (step == 0.0 || isnan(step)) nx_panic("arange step must be non-zero");
  NxtF64Buf vals; memset(&vals, 0, sizeof(vals));
  double x = start;
  double nf = ceil((end - start) / step);
  int64_t n = nf > 0.0 ? (int64_t)nf : 0;
  for (int64_t i = 0; i < n; i++) {
    if ((step > 0.0 && x >= end) || (step < 0.0 && x <= end)) break;
    nxt_f64_push(&vals, x);
    x += step;
  }
  NxTensor* out = nxt_new(dt, 1, &vals.len);
  for (int64_t i = 0; i < vals.len; i++) nxt_raw_set_f64(out, i, vals.d[i]);
  return out;
}

static NxTensor* nxt_eye(int64_t n, int64_t m, int has_m, int dt) {
  int64_t cols = has_m ? m : n;
  int64_t sh[2] = {n, cols};
  NxTensor* t = nxt_new(dt, 2, sh);
  int64_t lim = n < cols ? n : cols;
  for (int64_t i = 0; i < lim; i++) nxt_raw_set_f64(t, i * cols + i, 1.0);
  return t;
}

static double nxt_dot_flat(NxTensor* a, NxTensor* b) {
  NxTensor* p = nxt_binary_op(a, b, NXT_OP_MUL);
  double s = 0.0;
  for (int64_t i = 0; i < p->numel; i++) s += nxt_get_f64(p, i);
  return s;
}

static double nxt_max_abs_diff(NxTensor* a, NxTensor* b) {
  NxTensor* d = nxt_binary_op(a, b, NXT_OP_SUB);
  NxTensor* ad = nxt_abs_t(d);
  return nxt_max_all(ad);
}

static void nxt_allclose(NxTensor* a, NxTensor* b, double rtol, double atol, int* ok, double* max_err) {
  int64_t out_shape[NXT_MAX_DIMS];
  int ndim = nxt_bcast_shape2_err(a->shape, a->ndim, b->shape, b->ndim, out_shape);
  int64_t n = nxt_shape_numel(out_shape, ndim);
  int64_t bsa[NXT_MAX_DIMS], bsb[NXT_MAX_DIMS];
  nxt_bcast_strides(a, out_shape, ndim, bsa);
  nxt_bcast_strides(b, out_shape, ndim, bsb);
  int all_ok = 1;
  double me = 0.0;
  for (int64_t i = 0; i < n; i++) {
    int64_t pa = a->offset + nxt_bcast_off(bsa, out_shape, ndim, i);
    int64_t pb = b->offset + nxt_bcast_off(bsb, out_shape, ndim, i);
    double x = nxt_raw_get_f64(a, pa), y = nxt_raw_get_f64(b, pb);
    double err = fabs(x - y);
    if (!(err <= atol + rtol * fabs(y))) all_ok = 0;
    if (!(err <= me)) me = err;
  }
  *ok = all_ok;
  *max_err = me;
}

/* ---- Softmax family -------------------------------------------------- */

static NxTensor* nxt_softmax_impl(NxTensor* a, int axis, int log_mode) {
  if (a->ndim == 0) nx_panic("softmax requires at least a 1-D tensor");
  int outdt = nxt_float_out(a->dtype);
  NxTensor* src = nxt_contig(a);
  int64_t axis_len = src->shape[axis];
  int64_t outer = 1, inner = 1;
  for (int d = 0; d < axis; d++) outer *= src->shape[d];
  for (int d = axis + 1; d < src->ndim; d++) inner *= src->shape[d];
  NxTensor* out = nxt_new(outdt, src->ndim, src->shape);
  if (src->dtype == NXT_F32 && inner == 1) {
    const float* xs = (const float*)src->data + src->offset;
    float* os = (float*)out->data;
    for (int64_t r = 0; r < outer; r++) {
      const float* x = xs + r * axis_len;
      float* dst = os + r * axis_len;
      float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
      int64_t body = axis_len - axis_len % 4;
      int64_t j = 0;
      while (j < body) {
        m0 = fmaxf(m0, x[j]);
        m1 = fmaxf(m1, x[j + 1]);
        m2 = fmaxf(m2, x[j + 2]);
        m3 = fmaxf(m3, x[j + 3]);
        j += 4;
      }
      float m = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
      while (j < axis_len) { m = fmaxf(m, x[j]); j += 1; }
      float sum = 0.0f;
      if (m == -INFINITY) {
        for (int64_t q = 0; q < axis_len; q++) dst[q] = 0.0f;
      } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        j = 0;
        while (j < body) {
          float e0 = expf(x[j] - m), e1 = expf(x[j + 1] - m), e2 = expf(x[j + 2] - m), e3 = expf(x[j + 3] - m);
          dst[j] = e0; dst[j + 1] = e1; dst[j + 2] = e2; dst[j + 3] = e3;
          s0 += e0; s1 += e1; s2 += e2; s3 += e3;
          j += 4;
        }
        sum = (s0 + s1) + (s2 + s3);
        while (j < axis_len) { float e = expf(x[j] - m); dst[j] = e; sum += e; j += 1; }
      }
      if (log_mode) {
        if (m == -INFINITY) {
          for (int64_t q = 0; q < axis_len; q++) dst[q] = (float)NAN;
        } else {
          float log_sum = logf(sum);
          for (int64_t q = 0; q < axis_len; q++) dst[q] = (x[q] - m) - log_sum;
        }
      } else {
        for (int64_t q = 0; q < axis_len; q++) dst[q] = dst[q] / sum;
      }
    }
    return out;
  }
  {
    double* slice = (double*)nx_alloc((size_t)(axis_len > 0 ? axis_len : 1) * sizeof(double));
    for (int64_t o = 0; o < outer; o++) {
      for (int64_t i = 0; i < inner; i++) {
        double m = -INFINITY;
        for (int64_t p = 0; p < axis_len; p++) {
          double v = nxt_get_f64(src, (o * axis_len + p) * inner + i);
          slice[p] = v;
          if (v > m) m = v;
        }
        double sum = 0.0;
        for (int64_t p = 0; p < axis_len; p++) {
          double e = (slice[p] == -INFINITY || m == -INFINITY) ? 0.0 : exp(slice[p] - m);
          slice[p] = e;
          sum += e;
        }
        for (int64_t p = 0; p < axis_len; p++) {
          nxt_set_f64(out, (o * axis_len + p) * inner + i, slice[p] / sum);
        }
      }
    }
  }
  (void)log_mode;
  return out;
}

/* Takes the already-normalised dimension for the log path; log_softmax reads
   the original values, so run a second helper here. */
static NxTensor* nxt_log_softmax_impl(NxTensor* a, int axis) {
  if (a->ndim == 0) nx_panic("softmax requires at least a 1-D tensor");
  int outdt = nxt_float_out(a->dtype);
  NxTensor* src = nxt_contig(a);
  int64_t axis_len = src->shape[axis];
  int64_t outer = 1, inner = 1;
  for (int d = 0; d < axis; d++) outer *= src->shape[d];
  for (int d = axis + 1; d < src->ndim; d++) inner *= src->shape[d];
  NxTensor* out = nxt_new(outdt, src->ndim, src->shape);
  if (src->dtype == NXT_F32 && inner == 1) {
    const float* xs = (const float*)src->data + src->offset;
    float* os = (float*)out->data;
    for (int64_t r = 0; r < outer; r++) {
      const float* x = xs + r * axis_len;
      float* dst = os + r * axis_len;
      float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
      int64_t body = axis_len - axis_len % 4;
      int64_t j = 0;
      while (j < body) {
        m0 = fmaxf(m0, x[j]); m1 = fmaxf(m1, x[j + 1]);
        m2 = fmaxf(m2, x[j + 2]); m3 = fmaxf(m3, x[j + 3]);
        j += 4;
      }
      float m = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
      while (j < axis_len) { m = fmaxf(m, x[j]); j += 1; }
      float sum = 0.0f;
      if (m == -INFINITY) {
        for (int64_t q = 0; q < axis_len; q++) dst[q] = 0.0f;
      } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        j = 0;
        while (j < body) {
          float e0 = expf(x[j] - m), e1 = expf(x[j + 1] - m), e2 = expf(x[j + 2] - m), e3 = expf(x[j + 3] - m);
          dst[j] = e0; dst[j + 1] = e1; dst[j + 2] = e2; dst[j + 3] = e3;
          s0 += e0; s1 += e1; s2 += e2; s3 += e3;
          j += 4;
        }
        sum = (s0 + s1) + (s2 + s3);
        while (j < axis_len) { float e = expf(x[j] - m); dst[j] = e; sum += e; j += 1; }
      }
      if (m == -INFINITY) {
        for (int64_t q = 0; q < axis_len; q++) dst[q] = (float)NAN;
      } else {
        float log_sum = logf(sum);
        for (int64_t q = 0; q < axis_len; q++) dst[q] = (x[q] - m) - log_sum;
      }
    }
    return out;
  }
  {
    double* slice = (double*)nx_alloc((size_t)(axis_len > 0 ? axis_len : 1) * sizeof(double));
    for (int64_t o = 0; o < outer; o++) {
      for (int64_t i = 0; i < inner; i++) {
        double m = -INFINITY;
        for (int64_t p = 0; p < axis_len; p++) {
          double v = nxt_get_f64(src, (o * axis_len + p) * inner + i);
          slice[p] = v;
          if (v > m) m = v;
        }
        double sum = 0.0;
        for (int64_t p = 0; p < axis_len; p++) {
          double e = (slice[p] == -INFINITY || m == -INFINITY) ? 0.0 : exp(slice[p] - m);
          sum += e;
        }
        double lse = m + log(sum);
        for (int64_t p = 0; p < axis_len; p++) {
          nxt_set_f64(out, (o * axis_len + p) * inner + i, slice[p] - lse);
        }
      }
    }
  }
  return out;
}

/* ---- Normalisation --------------------------------------------------- */

static NxTensor* nxt_layer_norm(NxTensor* a, const int64_t* ns, int ns_len, NxTensor* w, NxTensor* b, double eps) {
  if (ns_len == 0 || ns_len > a->ndim) {
    nxt_fail("layer_norm normalized_shape %s incompatible with input %s", nxt_shape_str(ns, ns_len), nxt_shape_str(a->shape, a->ndim));
  }
  int lead = a->ndim - ns_len;
  for (int d = 0; d < ns_len; d++) {
    if (a->shape[lead + d] != ns[d]) {
      nxt_fail("layer_norm input tail %s does not match normalized_shape %s",
               nxt_shape_str(a->shape + lead, ns_len), nxt_shape_str(ns, ns_len));
    }
  }
  int64_t group = 1;
  for (int d = 0; d < ns_len; d++) group *= ns[d];
  if (group == 0) nx_panic("layer_norm over zero-sized dimension");
  int64_t batch = 1;
  for (int d = 0; d < lead; d++) batch *= a->shape[d];
  int outdt = nxt_float_out(a->dtype);
  NxTensor* src = nxt_contig(a);
  if (src->dtype == NXT_F32) {
    int64_t n = src->numel;
    NxTensor* out = nxt_new(NXT_F32, src->ndim, src->shape);
    if (n > 0) {
      float* wv = NULL;
      float* bv = NULL;
      if (w) {
        if (w->numel != group) nxt_fail("layer_norm weight has %lld elements, expected %lld", (long long)w->numel, (long long)group);
        wv = (float*)nx_alloc((size_t)group * sizeof(float));
        for (int64_t i = 0; i < group; i++) wv[i] = (float)nxt_get_f64(w, i);
      }
      if (b) {
        if (b->numel != group) nxt_fail("layer_norm bias has %lld elements, expected %lld", (long long)b->numel, (long long)group);
        bv = (float*)nx_alloc((size_t)group * sizeof(float));
        for (int64_t i = 0; i < group; i++) bv[i] = (float)nxt_get_f64(b, i);
      }
      const float* xs = (const float*)src->data + src->offset;
      float* os = (float*)out->data;
      float eps32 = (float)eps;
      float inv_group = 1.0f / (float)group;
      for (int64_t r = 0; r < batch; r++) {
        const float* x = xs + r * group;
        float* dst = os + r * group;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int64_t i = 0;
        while (i + 4 <= group) { a0 += x[i]; a1 += x[i + 1]; a2 += x[i + 2]; a3 += x[i + 3]; i += 4; }
        float mean = (a0 + a1) + (a2 + a3);
        while (i < group) { mean += x[i]; i += 1; }
        mean *= inv_group;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        i = 0;
        while (i + 4 <= group) {
          float d0 = x[i] - mean, d1 = x[i + 1] - mean, d2 = x[i + 2] - mean, d3 = x[i + 3] - mean;
          v0 += d0 * d0; v1 += d1 * d1; v2 += d2 * d2; v3 += d3 * d3;
          i += 4;
        }
        float var = (v0 + v1) + (v2 + v3);
        while (i < group) { float d = x[i] - mean; var += d * d; i += 1; }
        var *= inv_group;
        float inv = 1.0f / sqrtf(var + eps32);
        if (wv && bv) {
          for (int64_t q = 0; q < group; q++) dst[q] = (x[q] - mean) * inv * wv[q] + bv[q];
        } else if (wv) {
          for (int64_t q = 0; q < group; q++) dst[q] = (x[q] - mean) * inv * wv[q];
        } else if (bv) {
          for (int64_t q = 0; q < group; q++) dst[q] = (x[q] - mean) * inv + bv[q];
        } else {
          for (int64_t q = 0; q < group; q++) dst[q] = (x[q] - mean) * inv;
        }
      }
    }
    return out;
  }
  {
    NxTensor* out = nxt_new(outdt, src->ndim, src->shape);
    if (w && w->numel != group) nxt_fail("layer_norm weight has %lld elements, expected %lld", (long long)w->numel, (long long)group);
    if (b && b->numel != group) nxt_fail("layer_norm bias has %lld elements, expected %lld", (long long)b->numel, (long long)group);
    if (src->numel == 0) return out;
    int64_t rows = batch > 1 ? batch : 1;
    for (int64_t r = 0; r < rows; r++) {
      int64_t base = r * group;
      double mean = 0.0;
      for (int64_t i = 0; i < group; i++) mean += nxt_get_f64(src, base + i);
      mean /= (double)group;
      double var = 0.0;
      for (int64_t i = 0; i < group; i++) {
        double d = nxt_get_f64(src, base + i) - mean;
        var += d * d;
      }
      var /= (double)group;
      double inv = 1.0 / sqrt(var + eps);
      for (int64_t i = 0; i < group; i++) {
        double y = (nxt_get_f64(src, base + i) - mean) * inv;
        if (w) y *= nxt_get_f64(w, i);
        if (b) y += nxt_get_f64(b, i);
        nxt_set_f64(out, base + i, y);
      }
    }
    return out;
  }
}

static NxTensor* nxt_rms_norm(NxTensor* a, const int64_t* ns, int ns_len, NxTensor* w, double eps) {
  if (ns_len == 0 || ns_len > a->ndim) {
    nxt_fail("rms_norm normalized_shape %s incompatible with input %s", nxt_shape_str(ns, ns_len), nxt_shape_str(a->shape, a->ndim));
  }
  int lead = a->ndim - ns_len;
  for (int d = 0; d < ns_len; d++) {
    if (a->shape[lead + d] != ns[d]) {
      nxt_fail("rms_norm input tail %s does not match %s",
               nxt_shape_str(a->shape + lead, ns_len), nxt_shape_str(ns, ns_len));
    }
  }
  int64_t group = 1;
  for (int d = 0; d < ns_len; d++) group *= ns[d];
  if (group == 0) nx_panic("rms_norm over zero-sized dimension");
  int64_t batch = 1;
  for (int d = 0; d < lead; d++) batch *= a->shape[d];
  int outdt = nxt_float_out(a->dtype);
  NxTensor* src = nxt_contig(a);
  if (src->dtype == NXT_F32) {
    int64_t n = src->numel;
    NxTensor* out = nxt_new(NXT_F32, src->ndim, src->shape);
    if (n > 0) {
      float* wv = NULL;
      if (w) {
        if (w->numel != group) nxt_fail("rms_norm weight has %lld elements, expected %lld", (long long)w->numel, (long long)group);
        wv = (float*)nx_alloc((size_t)group * sizeof(float));
        for (int64_t i = 0; i < group; i++) wv[i] = (float)nxt_get_f64(w, i);
      }
      const float* xs = (const float*)src->data + src->offset;
      float* os = (float*)out->data;
      float eps32 = (float)eps;
      float inv_group = 1.0f / (float)group;
      for (int64_t r = 0; r < batch; r++) {
        const float* x = xs + r * group;
        float* dst = os + r * group;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int64_t i = 0;
        while (i + 4 <= group) {
          float d0 = x[i], d1 = x[i + 1], d2 = x[i + 2], d3 = x[i + 3];
          a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
          i += 4;
        }
        float ss = (a0 + a1) + (a2 + a3);
        while (i < group) { ss += x[i] * x[i]; i += 1; }
        float inv = 1.0f / sqrtf(ss * inv_group + eps32);
        if (wv) {
          for (int64_t q = 0; q < group; q++) dst[q] = x[q] * inv * wv[q];
        } else {
          for (int64_t q = 0; q < group; q++) dst[q] = x[q] * inv;
        }
      }
    }
    return out;
  }
  {
    if (w && w->numel != group) nxt_fail("rms_norm weight has %lld elements, expected %lld", (long long)w->numel, (long long)group);
    NxTensor* out = nxt_new(outdt, src->ndim, src->shape);
    if (src->numel == 0) return out;
    int64_t rows = batch > 1 ? batch : 1;
    for (int64_t r = 0; r < rows; r++) {
      int64_t base = r * group;
      double ss = 0.0;
      for (int64_t i = 0; i < group; i++) { double x = nxt_get_f64(src, base + i); ss += x * x; }
      double inv = 1.0 / sqrt(ss / (double)group + eps);
      for (int64_t i = 0; i < group; i++) {
        double y = nxt_get_f64(src, base + i) * inv;
        if (w) y *= nxt_get_f64(w, i);
        nxt_set_f64(out, base + i, y);
      }
    }
    return out;
  }
}

static NxTensor* nxt_batch_norm(NxTensor* a, NxTensor* w, NxTensor* b, NxTensor* rm, NxTensor* rv, int training, double eps) {
  if (a->ndim < 2) nx_panic("batch_norm expects at least 2-D input [N, C, ...]");
  int64_t n = a->shape[0], c = a->shape[1], spatial = 1;
  for (int d = 2; d < a->ndim; d++) spatial *= a->shape[d];
  int outdt = nxt_float_out(a->dtype);
  NxTensor* src = nxt_contig(a);
  NxTensor* out = nxt_new(outdt, src->ndim, src->shape);
  double* mean = (double*)nx_alloc((size_t)(c > 0 ? c : 1) * sizeof(double));
  double* var = (double*)nx_alloc((size_t)(c > 0 ? c : 1) * sizeof(double));
  double count = (double)(n * spatial);
  if (count == 0.0) nx_panic("batch_norm over empty batch");
  if (training) {
    for (int64_t ch = 0; ch < c; ch++) {
      double m = 0.0;
      for (int64_t ni = 0; ni < n; ni++) {
        for (int64_t s = 0; s < spatial; s++) m += nxt_get_f64(src, (ni * c + ch) * spatial + s);
      }
      m /= count;
      double v = 0.0;
      for (int64_t ni = 0; ni < n; ni++) {
        for (int64_t s = 0; s < spatial; s++) {
          double d = nxt_get_f64(src, (ni * c + ch) * spatial + s) - m;
          v += d * d;
        }
      }
      v /= count;
      mean[ch] = m; var[ch] = v;
    }
  } else {
    if (!rm) nx_panic("batch_norm eval mode needs running_mean");
    if (!rv) nx_panic("batch_norm eval mode needs running_var");
    if (rm->numel != c || rv->numel != c) {
      nxt_fail("batch_norm running stats length %lld / %lld != channels %lld", (long long)rm->numel, (long long)rv->numel, (long long)c);
    }
    for (int64_t ch = 0; ch < c; ch++) { mean[ch] = nxt_get_f64(rm, ch); var[ch] = nxt_get_f64(rv, ch); }
  }
  if (w && w->numel != c) nxt_fail("batch_norm weight length %lld != channels %lld", (long long)w->numel, (long long)c);
  if (b && b->numel != c) nxt_fail("batch_norm bias length %lld != channels %lld", (long long)b->numel, (long long)c);
  for (int64_t ni = 0; ni < n; ni++) {
    for (int64_t ch = 0; ch < c; ch++) {
      double inv = 1.0 / sqrt(var[ch] + eps);
      double wv = w ? nxt_get_f64(w, ch) : 1.0;
      double bv = b ? nxt_get_f64(b, ch) : 0.0;
      for (int64_t s = 0; s < spatial; s++) {
        int64_t idx = (ni * c + ch) * spatial + s;
        double y = (nxt_get_f64(src, idx) - mean[ch]) * inv * wv + bv;
        nxt_set_f64(out, idx, y);
      }
    }
  }
  return out;
}

/* ---- Embedding ------------------------------------------------------- */

static NxTensor* nxt_embedding(NxTensor* weight, NxTensor* indices) {
  if (weight->ndim < 2) nxt_fail("embedding weight must be at least 2-D, got %s", nxt_shape_str(weight->shape, weight->ndim));
  int64_t vocab = weight->shape[0], row = 1;
  for (int d = 1; d < weight->ndim; d++) row *= weight->shape[d];
  NxTensor* wc = nxt_contig(weight);
  int64_t n = indices->numel;
  int64_t out_shape[NXT_MAX_DIMS];
  int outnd = indices->ndim + (weight->ndim - 1);
  if (outnd > NXT_MAX_DIMS) nxt_fail("tensor rank %d exceeds the maximum of %d", outnd, NXT_MAX_DIMS);
  for (int d = 0; d < indices->ndim; d++) out_shape[d] = indices->shape[d];
  for (int d = 1; d < weight->ndim; d++) out_shape[indices->ndim + d - 1] = weight->shape[d];
  NxTensor* out = nxt_new(wc->dtype, outnd, out_shape);
  NxTensor* idxc = nxt_contig(indices);
  for (int64_t k = 0; k < n; k++) {
    int64_t id;
    if (nxt_dtype_is_float(idxc->dtype)) {
      double f = nxt_get_f64(idxc, k);
      if (f != trunc(f)) {
        char tmp[512];
        nxt_fmt_rust_display_buf(tmp, f);
        nxt_fail("embedding indices must be integers, got %s", tmp);
      }
      id = nxt_float_to_int(f);
    } else {
      id = nxt_get_i64(idxc, k);
    }
    if (id < 0 || id >= vocab) nxt_fail("embedding index %lld out of range for vocab size %lld", (long long)id, (long long)vocab);
    int64_t src_base = id * row, dst_base = k * row;
    if (nxt_dtype_is_float(wc->dtype)) {
      for (int64_t j = 0; j < row; j++) nxt_set_f64(out, dst_base + j, nxt_get_f64(wc, src_base + j));
    } else {
      for (int64_t j = 0; j < row; j++) nxt_set_i64(out, dst_base + j, nxt_get_i64(wc, src_base + j));
    }
  }
  return out;
}

/* ---- Joining tensors ------------------------------------------------- */

static NxTensor* nxt_concat(NxTensor** ts, int count, int64_t axis) {
  if (count == 0) nx_panic("concat requires at least one tensor");
  int ndim = ts[0]->ndim;
  if (ndim == 0) nx_panic("concat cannot join scalars; use stack");
  int64_t ax = axis < 0 ? axis + ndim : axis;
  if (ax < 0 || ax >= ndim) nxt_fail("concat axis %lld out of range for rank %d", (long long)axis, ndim);
  int dt = ts[0]->dtype;
  for (int k = 1; k < count; k++) {
    NxTensor* t = ts[k];
    if (t->ndim != ndim) nxt_fail("concat rank mismatch: %s vs %s", nxt_shape_str(ts[0]->shape, ndim), nxt_shape_str(t->shape, t->ndim));
    for (int d = 0; d < ndim; d++) {
      if (d != ax && t->shape[d] != ts[0]->shape[d]) {
        nxt_fail("concat shapes %s and %s differ outside axis %lld", nxt_shape_str(ts[0]->shape, ndim), nxt_shape_str(t->shape, t->ndim), (long long)ax);
      }
    }
    dt = nxt_promote_dtype(dt, t->dtype);
  }
  int64_t shape[NXT_MAX_DIMS];
  for (int d = 0; d < ndim; d++) shape[d] = ts[0]->shape[d];
  int64_t total_axis = 0;
  for (int k = 0; k < count; k++) total_axis += ts[k]->shape[ax];
  shape[ax] = total_axis;
  int64_t outer = 1, inner = 1;
  for (int d = 0; d < ax; d++) outer *= shape[d];
  for (int d = ax + 1; d < ndim; d++) inner *= shape[d];
  NxTensor* out = nxt_new(dt, ndim, shape);
  int use_int = !nxt_dtype_is_float(dt);
  int64_t axis_off = 0;
  for (int k = 0; k < count; k++) {
    NxTensor* tc = ts[k];
    int64_t len = tc->shape[ax];
    for (int64_t o = 0; o < outer; o++) {
      for (int64_t p = 0; p < len; p++) {
        for (int64_t i = 0; i < inner; i++) {
          int64_t src = (o * len + p) * inner + i;
          int64_t dst = (o * total_axis + axis_off + p) * inner + i;
          if (use_int) nxt_set_i64(out, dst, nxt_get_i64(tc, src));
          else nxt_set_f64(out, dst, nxt_get_f64(tc, src));
        }
      }
    }
    axis_off += len;
  }
  return out;
}

static NxTensor* nxt_stack(NxTensor** ts, int count, int64_t axis) {
  if (count == 0) nx_panic("stack requires at least one tensor");
  int out_ndim = ts[0]->ndim + 1;
  int64_t ax = axis < 0 ? axis + out_ndim : axis;
  if (ax < 0 || ax >= out_ndim) nxt_fail("stack axis %lld out of range for output rank %d", (long long)axis, out_ndim);
  NxTensor** expanded = (NxTensor**)nx_alloc((size_t)count * sizeof(NxTensor*));
  for (int k = 0; k < count; k++) expanded[k] = nxt_unsqueeze(ts[k], (int)ax);
  return nxt_concat(expanded, count, ax);
}

static NxTensor** nxt_split(NxTensor* t, const int64_t* sizes, int count, int64_t axis, int* out_count) {
  int ndim = t->ndim;
  int64_t ax = axis < 0 ? axis + ndim : axis;
  if (ax < 0 || ax >= ndim) nxt_fail("split axis %lld out of range for rank %d", (long long)axis, ndim);
  int64_t total = 0;
  for (int k = 0; k < count; k++) total += sizes[k];
  if (total != t->shape[ax]) {
    nxt_fail("split sizes %s sum to %lld, axis %lld has %lld", nxt_shape_str(sizes, count), (long long)total, (long long)ax, (long long)t->shape[ax]);
  }
  NxTensor** out = (NxTensor**)nx_alloc((size_t)(count > 0 ? count : 1) * sizeof(NxTensor*));
  int64_t start = 0;
  for (int k = 0; k < count; k++) {
    int64_t shape[NXT_MAX_DIMS];
    for (int d = 0; d < ndim; d++) shape[d] = t->shape[d];
    shape[ax] = sizes[k];
    int64_t offset = t->offset + start * t->strides[ax];
    out[k] = nxt_view(t, ndim, shape, t->strides, offset);
    start += sizes[k];
  }
  *out_count = count;
  return out;
}

/* ---- Convolution and pooling ---------------------------------------- */

static int nxt_conv_out_dim(int64_t size, int64_t k, int64_t stride, int64_t pad, int64_t dilation, int64_t* out) {
  if (stride == 0) nx_panic("division by zero");
  int64_t eff = dilation * (k > 0 ? k - 1 : 0) + 1;
  int64_t padded = size + 2 * pad;
  if (padded < eff) return 0;
  *out = (padded - eff) / stride + 1;
  return 1;
}

static NxTensor* nxt_conv2d(NxTensor* input, NxTensor* weight, NxTensor* bias, int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw, int64_t groups) {
  if (input->ndim != 4 || weight->ndim != 4) {
    nxt_fail("conv2d expects 4-D input and weight, got %s and %s", nxt_shape_str(input->shape, input->ndim), nxt_shape_str(weight->shape, weight->ndim));
  }
  int64_t n = input->shape[0], cin = input->shape[1], h = input->shape[2], w = input->shape[3];
  int64_t cout = weight->shape[0], cin_g = weight->shape[1], kh = weight->shape[2], kw = weight->shape[3];
  if (groups == 0 || cin % groups != 0 || cout % groups != 0 || cin_g != cin / groups) {
    nxt_fail("conv2d channels: input C=%lld, weight C=%lld, groups=%lld are incompatible", (long long)cin, (long long)cin_g, (long long)groups);
  }
  int64_t out_h = 0, out_w = 0;
  if (!nxt_conv_out_dim(h, kh, sh, ph, dh, &out_h) || !nxt_conv_out_dim(w, kw, sw, pw, dw, &out_w)) {
    nxt_fail("conv2d kernel %lldx%lld does not fit input %lldx%lld with padding (%lld, %lld)",
             (long long)kh, (long long)kw, (long long)h, (long long)w, (long long)ph, (long long)pw);
  }
  if (bias && bias->numel != cout) nxt_fail("conv2d bias length %lld != output channels %lld", (long long)bias->numel, (long long)cout);
  int outdt = nxt_promote_dtype(input->dtype, weight->dtype);
  NxTensor* ic = nxt_contig(input);
  NxTensor* wc = nxt_contig(weight);
  int64_t out_shape[4] = {n, cout, out_h, out_w};
  NxTensor* out = nxt_new(outdt, 4, out_shape);
  int64_t cout_g = cout / groups;
  for (int64_t ni = 0; ni < n; ni++) {
    for (int64_t g = 0; g < groups; g++) {
      for (int64_t co_l = 0; co_l < cout_g; co_l++) {
        int64_t co = g * cout_g + co_l;
        for (int64_t oh = 0; oh < out_h; oh++) {
          for (int64_t ow = 0; ow < out_w; ow++) {
            double acc = 0.0;
            for (int64_t ci_l = 0; ci_l < cin_g; ci_l++) {
              int64_t ci = g * cin_g + ci_l;
              for (int64_t ky = 0; ky < kh; ky++) {
                int64_t ih = oh * sh + ky * dh;
                if (ih < ph) continue;
                ih -= ph;
                if (ih >= h) continue;
                for (int64_t kx = 0; kx < kw; kx++) {
                  int64_t iw = ow * sw + kx * dw;
                  if (iw < pw) continue;
                  iw -= pw;
                  if (iw >= w) continue;
                  double iv = nxt_get_f64(ic, ((ni * cin + ci) * h + ih) * w + iw);
                  double wv = nxt_get_f64(wc, ((co * cin_g + ci_l) * kh + ky) * kw + kx);
                  acc += iv * wv;
                }
              }
            }
            if (bias) acc += nxt_get_f64(bias, co);
            nxt_set_f64(out, ((ni * cout + co) * out_h + oh) * out_w + ow, acc);
          }
        }
      }
    }
  }
  return out;
}

static NxTensor* nxt_pool2d(NxTensor* input, int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t ph, int64_t pw, int is_max) {
  if (input->ndim != 4) nxt_fail("pool2d expects 4-D NCHW input, got %s", nxt_shape_str(input->shape, input->ndim));
  if (kh == 0 || kw == 0 || sh == 0 || sw == 0) nx_panic("pool2d kernel and stride must be positive");
  int64_t n = input->shape[0], c = input->shape[1], h = input->shape[2], w = input->shape[3];
  int64_t out_h = 0, out_w = 0;
  if (!nxt_conv_out_dim(h, kh, sh, ph, 1, &out_h) || !nxt_conv_out_dim(w, kw, sw, pw, 1, &out_w)) {
    nx_panic("pool2d kernel larger than padded input");
  }
  NxTensor* ic = nxt_contig(input);
  int outdt = nxt_dtype_is_float(input->dtype) ? input->dtype : NXT_F32;
  int64_t out_shape[4] = {n, c, out_h, out_w};
  NxTensor* out = nxt_new(outdt, 4, out_shape);
  for (int64_t ni = 0; ni < n; ni++) {
    for (int64_t ci = 0; ci < c; ci++) {
      for (int64_t oh = 0; oh < out_h; oh++) {
        for (int64_t ow = 0; ow < out_w; ow++) {
          double best = -INFINITY, sum = 0.0;
          int64_t cnt = 0;
          for (int64_t ky = 0; ky < kh; ky++) {
            int64_t ih = oh * sh + ky - ph;
            if (ih < 0 || ih >= h) continue;
            for (int64_t kx = 0; kx < kw; kx++) {
              int64_t iw = ow * sw + kx - pw;
              if (iw < 0 || iw >= w) continue;
              double v = nxt_get_f64(ic, ((ni * c + ci) * h + ih) * w + iw);
              sum += v;
              cnt += 1;
              if (v > best) best = v;
            }
          }
          double v;
          if (is_max) v = cnt == 0 ? (double)NAN : best;
          else v = cnt == 0 ? (double)NAN : sum / (double)cnt;
          nxt_set_f64(out, ((ni * c + ci) * out_h + oh) * out_w + ow, v);
        }
      }
    }
  }
  return out;
}

/* ---- Dropout --------------------------------------------------------- */

static NxTensor* nxt_dropout(NxTensor* t, double p, int training, uint64_t seed) {
  if (!nxt_dtype_is_float(t->dtype)) nx_panic("dropout requires a floating-point tensor");
  if (!(p >= 0.0 && p < 1.0)) {
    char tmp[512];
    nxt_fmt_rust_display_buf(tmp, p);
    nxt_fail("dropout probability must be in [0, 1), got %s", tmp);
  }
  if (!training || p == 0.0) return t;
  NxTensor* mask = nxt_new(t->dtype, t->ndim, t->shape);
  uint64_t state = seed + 0x9e3779b97f4a7c15ULL;
  double scale = 1.0 / (1.0 - p);
  for (int64_t i = 0; i < mask->numel; i++) {
    double r = nxt_rng_f64(&state);
    nxt_raw_set_f64(mask, i, r >= p ? scale : 0.0);
  }
  return nxt_binary_op(t, mask, NXT_OP_MUL);
}

static void nxt_as_pair(NxV v, const char* what, int64_t* a, int64_t* b) {
  if (v.kind == VK_INT && v.u.i.big == NULL && v.u.i.v >= 0) { *a = v.u.i.v; *b = v.u.i.v; return; }
  if (v.kind == VK_LIST) {
    int64_t n = v.u.l->len;
    if (n == 1) { int64_t x = nxt_as_usize(nx_list_elem_v(v.u.l, 0), what); *a = x; *b = x; return; }
    if (n == 2) {
      *a = nxt_as_usize(nx_list_elem_v(v.u.l, 0), what);
      *b = nxt_as_usize(nx_list_elem_v(v.u.l, 1), what);
      return;
    }
    nxt_fail("%s must be an int or a pair", what);
  }
  nxt_fail("%s must be an int or a pair, got '%s'", what, nxt_vtype_name(v));
}

static void nxt_opt_pair(const NxtCall* c, int pos, const char* name, int64_t da, int64_t db, int64_t* a, int64_t* b) {
  NxV v;
  if (nxt_fopt(c, pos, name, &v) && v.kind != VK_NONE) nxt_as_pair(v, name, a, b);
  else { *a = da; *b = db; }
}

/* ---- Chunk 4a: argument parsing helpers ----------------------------- */

static uint64_t nxt_default_seed = 0;

static uint64_t nxt_next_seed(void) {
  uint64_t s = nxt_default_seed;
  nxt_default_seed += 0x9E3779B97F4A7C15ULL;
  return s;
}

static uint64_t nxt_opt_seed(const NxtCall* c, int pos, const char* name) {
  NxV v;
  if (nxt_fopt(c, pos, name, &v) && v.kind != VK_NONE) return (uint64_t)nxt_as_usize(v, name);
  return nxt_next_seed();
}

static NxV nxt_arg0(const NxtCall* c, const char* fname) {
  if (c->nargs > 0) return c->args[0];
  NxV v;
  if (nxt_kwarg(c, "x", &v)) return v;
  if (nxt_kwarg(c, "input", &v)) return v;
  if (nxt_kwarg(c, "a", &v)) return v;
  if (nxt_kwarg(c, "data", &v)) return v;
  nxt_fail("%s() missing required argument", fname);
  return nxv_none();
}

static int nxt_kw_dtype(const NxtCall* c, int deflt) {
  NxV v;
  if (nxt_kwarg(c, "dtype", &v) && v.kind != VK_NONE) return nxt_as_dtype(v);
  return deflt;
}

/* Mirrors Device::parse + terr(): returns 0 for CPU; panics for CUDA (no
   CUDA backend in the AOT runtime) and unknown device strings. */
static int nxt_device_parse(NxV v) {
  if (v.kind != VK_STR) nxt_fail("device must be a string, got '%s'", nxt_vtype_name(v));
  char* s = (char*)nxt_as_cstr(v, "device");
  for (char* p = s; *p; p++) if (*p >= 'A' && *p <= 'Z') *p = (char)(*p - 'A' + 'a');
  if (strcmp(s, "cpu") == 0) return 0;
  if (strcmp(s, "cuda") == 0 || strncmp(s, "cuda:", 5) == 0) {
    nxt_fail("unsupported device: CUDA backend is not compiled into this build (AOT native runtime runs on CPU; no CUDA kernels)");
  }
  nxt_fail("invalid argument: unknown device '%s' (expected cpu, cuda or cuda:N)", s);
  return 0;
}

static NxTensor* nxt_move_device(NxTensor* t, NxV dev) {
  (void)nxt_device_parse(dev);
  return t;
}

static NxTensor* nxt_move_opt_device(NxTensor* t, const NxtCall* c) {
  NxV v;
  if (nxt_kwarg(c, "device", &v) && v.kind != VK_NONE) return nxt_move_device(t, v);
  return t;
}

static int nxt_norm_dim(int64_t dim, int ndim) {
  int64_t n = ndim;
  int64_t d = dim < 0 ? dim + n : dim;
  if (d < 0 || d >= n) nxt_fail("dimension %lld out of range for a %d-D tensor", (long long)dim, ndim);
  return (int)d;
}

/* parse_dim(args, kwargs, idx, default) in method-call space. */
static int nxt_parse_dim(const NxtCall* c, int pos, int has_default, int64_t deflt, int64_t* out) {
  NxV v;
  int found = nxt_opt(c, pos, "dim", &v);
  if (!found) found = nxt_kwarg(c, "axis", &v);
  if (found && v.kind != VK_NONE) { *out = nxt_as_isize(v, "dim"); return 1; }
  if (has_default) { *out = deflt; return 1; }
  return 0;
}

/* parse_keepdim(kwargs, Some(full_idx), full_args) where full_idx counts from
   the receiver (index 0 = receiver). */
static int nxt_parse_keepdim(const NxtCall* c, int full_idx) {
  NxV v;
  if (nxt_kwarg(c, "keepdim", &v)) return nxt_as_bool(v, "keepdim");
  if (nxt_kwarg(c, "keepdims", &v)) return nxt_as_bool(v, "keepdim");
  if (full_idx > 0 && full_idx - 1 < c->nargs) {
    v = c->args[full_idx - 1];
    if (v.kind != VK_NONE) return nxt_as_bool(v, "keepdim");
  }
  return 0;
}

static void nxt_resolve_shape(const int64_t* dims, int ndim, int64_t numel, int64_t* out, int* out_ndim) {
  int infer = -1;
  uint64_t known = 1;
  for (int i = 0; i < ndim; i++) {
    int64_t d = dims[i];
    if (d == -1) {
      if (infer >= 0) nxt_fail("only one dimension can be -1");
      infer = i;
    } else if (d < 0) {
      nxt_fail("invalid dimension %lld", (long long)d);
    } else {
      if ((uint64_t)d != 0 && known > UINT64_MAX / (uint64_t)d) nxt_fail("shape overflow");
      known *= (uint64_t)d;
    }
  }
  for (int i = 0; i < ndim; i++) out[i] = dims[i] < 0 ? 0 : dims[i];
  if (infer >= 0) {
    if (known == 0 || (uint64_t)numel % known != 0) {
      nxt_fail("shape error: cannot infer -1 in shape %s for %lld elements", nxt_shape_str(dims, ndim), (long long)numel);
    }
    out[infer] = (int64_t)((uint64_t)numel / known);
  } else if (known != (uint64_t)numel) {
    nxt_fail("shape error: cannot reshape %lld elements into shape %s", (long long)numel, nxt_shape_str(dims, ndim));
  }
  *out_ndim = ndim;
}

static void nxt_parse_reshape_dims(const NxtCall* c, int64_t numel, int64_t* out, int* out_ndim) {
  NxtI64Buf raw; memset(&raw, 0, sizeof(raw));
  if (c->nargs >= 1) {
    NxV v = c->args[0];
    if (v.kind == VK_LIST) {
      for (int64_t i = 0; i < v.u.l->len; i++) nxt_i64_push(&raw, nxt_as_i64(nx_list_elem_v(v.u.l, i), "shape"));
    } else {
      nxt_i64_push(&raw, nxt_as_i64(v, "shape"));
    }
    for (int i = 1; i < c->nargs; i++) nxt_i64_push(&raw, nxt_as_i64(c->args[i], "shape"));
  } else {
    NxV v;
    if (nxt_kwarg(c, "shape", &v)) {
      if (v.kind == VK_LIST) {
        for (int64_t i = 0; i < v.u.l->len; i++) nxt_i64_push(&raw, nxt_as_i64(nx_list_elem_v(v.u.l, i), "shape"));
      } else {
        nxt_i64_push(&raw, nxt_as_i64(v, "shape"));
      }
    }
  }
  if (raw.len > NXT_MAX_DIMS) nxt_fail("tensor rank %lld exceeds the maximum of %d", (long long)raw.len, NXT_MAX_DIMS);
  nxt_resolve_shape(raw.d, (int)raw.len, numel, out, out_ndim);
}

static void nxt_parse_ranges(NxV v, int64_t* starts, int64_t* ends, int* ndim) {
  if (v.kind != VK_LIST) nxt_fail("ranges must be a list of [start, end] pairs");
  NxList* l = v.u.l;
  if (l->len > NXT_MAX_DIMS) nxt_fail("tensor rank %lld exceeds the maximum of %d", (long long)l->len, NXT_MAX_DIMS);
  for (int64_t i = 0; i < l->len; i++) {
    NxV item = nx_list_elem_v(l, i);
    if (item.kind != VK_LIST) nxt_fail("each range must be a [start, end] pair");
    NxList* p = item.u.l;
    if (p->len != 2) nxt_fail("each range must have exactly two elements");
    starts[i] = nxt_as_usize(nx_list_elem_v(p, 0), "range start");
    ends[i] = nxt_as_usize(nx_list_elem_v(p, 1), "range end");
  }
  *ndim = (int)l->len;
}

static void nxt_value_to_usize_list(NxV v, const char* what, NxtI64Buf* out) {
  if (v.kind != VK_LIST) nxt_fail("%s must be a list of integers, got '%s'", what, nxt_vtype_name(v));
  for (int64_t i = 0; i < v.u.l->len; i++) nxt_i64_push(out, nxt_as_usize(nx_list_elem_v(v.u.l, i), what));
}

static void nxt_split_sizes(NxV spec, int64_t dim_len, NxtI64Buf* out) {
  if (spec.kind == VK_INT) {
    int64_t n = nx_int_to_i64(spec.u.i);
    if (n <= 0) nxt_fail("split size must be positive");
    if (dim_len % n != 0) nxt_fail("dimension of size %lld cannot be split into %lld equal chunks", (long long)dim_len, (long long)n);
    int64_t each = dim_len / n;
    for (int64_t i = 0; i < n; i++) nxt_i64_push(out, each);
    return;
  }
  if (spec.kind == VK_LIST) {
    nxt_value_to_usize_list(spec, "split sizes", out);
    int64_t total = 0;
    for (int64_t i = 0; i < out->len; i++) total += out->d[i];
    if (total != dim_len) nxt_fail("split sizes sum to %lld but dimension has size %lld", (long long)total, (long long)dim_len);
    return;
  }
  nxt_fail("split expects an int or list of sizes, got '%s'", nxt_vtype_name(spec));
}

static NxTensor* nxt_require_tensor_like(NxV v, const char* what) {
  if (v.kind == VK_TENSOR) return v.u.t;
  if (v.kind == VK_BOOL || v.kind == VK_INT || v.kind == VK_FLOAT || v.kind == VK_LIST) return nxt_value_to_tensor(v);
  nxt_fail("%s must be a Tensor, Var, number or nested list, got '%s'", what, nxt_vtype_name(v));
  return NULL;
}

static NxTensor* nxt_matmul_values(NxV a, NxV b) {
  if (a.kind != VK_TENSOR) nxt_fail("matmul expects tensors, got '%s'", nxt_vtype_name(a));
  if (b.kind != VK_TENSOR) nxt_fail("matmul expects tensors, got '%s'", nxt_vtype_name(b));
  return nxt_matmul(a.u.t, b.u.t);
}

static NxTensor* nxt_sqrt_t(NxTensor* a) {
  int outdt = nxt_dtype_is_float(a->dtype) ? a->dtype : NXT_F64;
  NxTensor* out = nxt_new(outdt, a->ndim, a->shape);
  for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, sqrt(nxt_get_f64(a, i)));
  return out;
}

static NxTensor* nxt_exp_t(NxTensor* a) {
  NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
  if (a->dtype == NXT_F32) {
    for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, (double)expf((float)nxt_get_f64(a, i)));
  } else {
    for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, exp(nxt_get_f64(a, i)));
  }
  return out;
}

static NxTensor* nxt_log_t(NxTensor* a) {
  NxTensor* out = nxt_new(a->dtype, a->ndim, a->shape);
  if (a->dtype == NXT_F32) {
    for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, (double)logf((float)nxt_get_f64(a, i)));
  } else {
    for (int64_t i = 0; i < out->numel; i++) nxt_set_f64(out, i, log(nxt_get_f64(a, i)));
  }
  return out;
}

/* binary_values: op 0 add, 1 sub, 2 mul, 3 div, 4 pow, 5 maximum, 6 minimum. */
static NxV nxt_binary_values(int op, NxV a, NxV b) {
  int sa = nxt_is_scalar_v(a), sb = nxt_is_scalar_v(b);
  if (sa && sb) {
    double x = nxv_to_f64(a), y = nxv_to_f64(b), r = 0.0;
    switch (op) {
      case 0: r = x + y; break;
      case 1: r = x - y; break;
      case 2: r = x * y; break;
      case 3: if (y == 0.0) nx_panic("division by zero"); r = x / y; break;
      case 4: r = pow(x, y); break;
      case 5: r = nxt_fmax(x, y); break;
      case 6: r = nxt_fmin(x, y); break;
    }
    return nxv_from_f64(r);
  }
  if (sa) {
    NxTensor* t = nxt_value_to_tensor(b);
    return nxv_from_tensor(nxt_tensor_scalar(t, nxv_to_f64(a), op, 1));
  }
  if (sb) {
    NxTensor* t = nxt_value_to_tensor(a);
    return nxv_from_tensor(nxt_tensor_scalar(t, nxv_to_f64(b), op, 0));
  }
  if (a.kind != VK_TENSOR) nxt_fail("expected a tensor or number, got '%s'", nxt_vtype_name(a));
  if (b.kind != VK_TENSOR) nxt_fail("expected a tensor or number, got '%s'", nxt_vtype_name(b));
  return nxv_from_tensor(nxt_binary_op(a.u.t, b.u.t, op));
}

/* compare_values: kind 0 equal, 1 ne, 2 lt, 3 le, 4 gt, 5 ge */
static NxTensor* nxt_compare_values(int kind, NxV a, NxV b) {
  NxTensor* ta = nxt_cast(nxt_require_tensor_like(a, "a"), NXT_F64);
  NxTensor* tb = nxt_cast(nxt_require_tensor_like(b, "b"), NXT_F64);
  if (kind == 0) return nxt_equal(ta, tb);
  if (kind == 1) return nxt_compare_scalar(nxt_equal(ta, tb), 0.0, 0);
  {
    NxTensor* d = nxt_binary_op(ta, tb, NXT_OP_SUB);
    return nxt_compare_scalar(d, 0.0, kind == 2 ? 2 : kind == 3 ? 3 : kind == 4 ? 4 : 5);
  }
}

/* ---- Chunk 4b: method dispatch -------------------------------------- */

static NxV nxt_arg(const NxtCall* c, int pos, const char* what) {
  if (pos >= 1 && pos - 1 < c->nargs) return c->args[pos - 1];
  nxt_fail("%s() missing argument '%s'", what, what);
  return nxv_none();
}

static NxV nxt_reduce_values(const char* name, NxTensor* t, int has_dim, int64_t dim, int keepdim) {
  if (!has_dim) {
    if (strcmp(name, "sum") == 0) return nxv_from_tensor(nxt_sum_all(t));
    if (strcmp(name, "mean") == 0) return nxv_from_tensor(nxt_mean_all(t));
    if (strcmp(name, "max") == 0) { double v = nxt_max_all(t); return nxv_from_tensor(nxt_scalar_t(v, t->dtype)); }
    { double v = nxt_min_all(t); return nxv_from_tensor(nxt_scalar_t(v, t->dtype)); }
  }
  {
    int axis = nxt_norm_dim(dim, t->ndim);
    if (strcmp(name, "sum") == 0) return nxv_from_tensor(nxt_sum_axis(t, axis, keepdim));
    if (strcmp(name, "mean") == 0) return nxv_from_tensor(nxt_mean_axis(t, axis, keepdim));
    if (strcmp(name, "max") == 0) return nxv_from_tensor(nxt_reduce_axis_extreme(t, axis, keepdim, 1));
    return nxv_from_tensor(nxt_reduce_axis_extreme(t, axis, keepdim, 0));
  }
}

static NxV nxt_dispatch(const NxtCall* c, const char* name) {
  NxTensor* t = c->self.u.t;
  NxV v;

  /* ---- repr / protocol ---- */
  if (strcmp(name, "__repr__") == 0 || strcmp(name, "__str__") == 0) {
    NxBuf b; nx_buf_init(&b);
    nxt_repr_to_buf(&b, t);
    return nxv_from_str(nx_str_new(b.data, b.len));
  }
  if (strcmp(name, "__len__") == 0) return nxv_from_i64(nxt_len(t));
  if (strcmp(name, "__bool__") == 0) return nxv_from_bool(nxt_truthy(c->self) != 0);
  if (strcmp(name, "__iter__") == 0) {
    if (t->ndim == 0) nx_panic("cannot iterate over a 0-D tensor");
    NxList* out = nx_list_new_cap(LX_V, t->shape[0]);
    for (int64_t i = 0; i < t->shape[0]; i++) {
      NxTensor* row = nxt_select(t, 0, i);
      if (t->ndim == 1) nx_list_append_v(out, nxt_tensor_to_value(row));
      else nx_list_append_v(out, nxv_from_tensor(row));
    }
    return nxv_from_list(out);
  }
  if (strcmp(name, "__getitem__") == 0) return nxt_index_v(t, nxt_arg(c, 1, "__getitem__"));
  if (strcmp(name, "__eq__") == 0) {
    NxV other = nxt_arg(c, 1, "__eq__");
    if (other.kind == VK_TENSOR && other.u.t->ndim == t->ndim) {
      int same = 1;
      for (int d = 0; d < t->ndim; d++) if (other.u.t->shape[d] != t->shape[d]) { same = 0; break; }
      if (same) return nxv_from_bool(nxt_vs_eq(t, other.u.t));
    }
    return nxv_from_bool(0);
  }
  if (strcmp(name, "__ne__") == 0) {
    NxV other = nxt_arg(c, 1, "__ne__");
    int eq = 0;
    if (other.kind == VK_TENSOR && other.u.t->ndim == t->ndim) {
      int same = 1;
      for (int d = 0; d < t->ndim; d++) if (other.u.t->shape[d] != t->shape[d]) { same = 0; break; }
      if (same) eq = nxt_vs_eq(t, other.u.t);
    }
    return nxv_from_bool(!eq);
  }
  if (strcmp(name, "__lt__") == 0 || strcmp(name, "__le__") == 0 || strcmp(name, "__gt__") == 0 || strcmp(name, "__ge__") == 0) {
    NxV other = nxt_arg(c, 1, name);
    if (other.kind != VK_TENSOR) nx_panic("comparison requires a tensor");
    NxTensor* b = other.u.t;
    if (t->numel != 1 || b->numel != 1) {
      nx_panic("ordering tensors with '<' requires scalar (one-element) tensors; use lt/le/gt/ge for elementwise comparison");
    }
    double x = nxt_get_f64(t, 0), y = nxt_get_f64(b, 0);
    int r = 0;
    if (name[2] == 'l' && name[3] == 't') r = x < y;
    else if (name[2] == 'l' && name[3] == 'e') r = x <= y;
    else if (name[2] == 'g' && name[3] == 't') r = x > y;
    else r = x >= y;
    return nxv_from_bool(r);
  }
  if (strcmp(name, "__neg__") == 0) return nxv_from_tensor(nxt_neg(t));
  if (strcmp(name, "__pos__") == 0) return c->self;
  if (strcmp(name, "__abs__") == 0) return nxv_from_tensor(nxt_abs_t(t));
  if (strcmp(name, "__add__") == 0) return nxt_binary_values(0, c->self, nxt_arg(c, 1, "add"));
  if (strcmp(name, "__radd__") == 0) return nxt_binary_values(0, nxt_arg(c, 1, "add"), c->self);
  if (strcmp(name, "__sub__") == 0) return nxt_binary_values(1, c->self, nxt_arg(c, 1, "sub"));
  if (strcmp(name, "__rsub__") == 0) return nxt_binary_values(1, nxt_arg(c, 1, "sub"), c->self);
  if (strcmp(name, "__mul__") == 0) return nxt_binary_values(2, c->self, nxt_arg(c, 1, "mul"));
  if (strcmp(name, "__rmul__") == 0) return nxt_binary_values(2, nxt_arg(c, 1, "mul"), c->self);
  if (strcmp(name, "__truediv__") == 0) return nxt_binary_values(3, c->self, nxt_arg(c, 1, "div"));
  if (strcmp(name, "__rtruediv__") == 0) return nxt_binary_values(3, nxt_arg(c, 1, "div"), c->self);
  if (strcmp(name, "__pow__") == 0) return nxt_binary_values(4, c->self, nxt_arg(c, 1, "pow"));
  if (strcmp(name, "__rpow__") == 0) return nxt_binary_values(4, nxt_arg(c, 1, "pow"), c->self);
  if (strcmp(name, "__matmul__") == 0) return nxv_from_tensor(nxt_matmul_values(c->self, nxt_arg(c, 1, "matmul")));
  if (strcmp(name, "__rmatmul__") == 0) return nxv_from_tensor(nxt_matmul_values(nxt_arg(c, 1, "matmul"), c->self));

  /* ---- shape / layout ---- */
  if (strcmp(name, "reshape") == 0 || strcmp(name, "view") == 0) {
    int64_t sh[NXT_MAX_DIMS]; int nd = 0;
    nxt_parse_reshape_dims(c, t->numel, sh, &nd);
    return nxv_from_tensor(nxt_reshape(t, sh, nd));
  }
  if (strcmp(name, "transpose") == 0) {
    int d0 = nxt_norm_dim(nxt_as_isize(nxt_arg(c, 1, "transpose"), "dim0"), t->ndim);
    int d1 = nxt_norm_dim(nxt_as_isize(nxt_arg(c, 2, "transpose"), "dim1"), t->ndim);
    return nxv_from_tensor(nxt_transpose(t, d0, d1));
  }
  if (strcmp(name, "t") == 0) return nxv_from_tensor(nxt_t(t));
  if (strcmp(name, "permute") == 0) {
    NxtI64Buf axes; memset(&axes, 0, sizeof(axes));
    nxt_value_to_usize_list(nxt_arg(c, 1, "permute"), "axes", &axes);
    return nxv_from_tensor(nxt_permute(t, axes.d, (int)axes.len));
  }
  if (strcmp(name, "flatten") == 0) {
    if (t->ndim == 0) { int64_t sh[1] = {1}; return nxv_from_tensor(nxt_reshape(t, sh, 1)); }
    int64_t start, end, d;
    if (nxt_kwarg(c, "start_dim", &v) && v.kind != VK_NONE) start = nxt_norm_dim(nxt_as_isize(v, "start_dim"), t->ndim);
    else { nxt_parse_dim(c, 1, 1, 0, &d); start = nxt_norm_dim(d, t->ndim); }
    if (nxt_kwarg(c, "end_dim", &v) && v.kind != VK_NONE) end = nxt_norm_dim(nxt_as_isize(v, "end_dim"), t->ndim);
    else { nxt_parse_dim(c, 2, 1, -1, &d); end = nxt_norm_dim(d, t->ndim); }
    if (start > end) nxt_fail("flatten start dimension must not exceed end dimension");
    int64_t ns[NXT_MAX_DIMS]; int nn = 0;
    for (int i = 0; i < (int)start; i++) ns[nn++] = t->shape[i];
    int64_t prod = 1;
    for (int i = (int)start; i <= (int)end; i++) prod *= t->shape[i];
    ns[nn++] = prod;
    for (int i = (int)end + 1; i < t->ndim; i++) ns[nn++] = t->shape[i];
    return nxv_from_tensor(nxt_reshape(t, ns, nn));
  }
  if (strcmp(name, "slice") == 0) {
    int64_t starts[NXT_MAX_DIMS], ends[NXT_MAX_DIMS]; int nr = 0;
    nxt_parse_ranges(nxt_arg(c, 1, "slice"), starts, ends, &nr);
    if (nr != t->ndim) nxt_fail("invalid argument: slice needs %d ranges, got %d", t->ndim, nr);
    return nxv_from_tensor(nxt_slice(t, starts, ends));
  }
  if (strcmp(name, "narrow") == 0) {
    int dim = nxt_norm_dim(nxt_as_isize(nxt_arg(c, 1, "narrow"), "dim"), t->ndim);
    int64_t start = nxt_as_usize(nxt_arg(c, 2, "narrow"), "start");
    int64_t len = nxt_as_usize(nxt_arg(c, 3, "narrow"), "length");
    return nxv_from_tensor(nxt_narrow(t, dim, start, len));
  }
  if (strcmp(name, "select") == 0) {
    int dim = nxt_norm_dim(nxt_as_isize(nxt_arg(c, 1, "select"), "dim"), t->ndim);
    int64_t raw = nxt_as_i64(nxt_arg(c, 2, "select"), "index");
    int64_t ix = nxt_norm_index(raw, t->shape[dim], "select");
    return nxv_from_tensor(nxt_select(t, dim, ix));
  }
  if (strcmp(name, "unsqueeze") == 0) {
    int dim = nxt_norm_dim(nxt_as_isize(nxt_arg(c, 1, "unsqueeze"), "dim"), t->ndim + 1);
    return nxv_from_tensor(nxt_unsqueeze(t, dim));
  }
  if (strcmp(name, "squeeze") == 0) {
    int64_t d = 0;
    if (!nxt_parse_dim(c, 1, 0, 0, &d)) return nxv_from_tensor(nxt_squeeze_all(t));
    int dim = nxt_norm_dim(d, t->ndim);
    if (t->shape[dim] == 1) {
      int64_t ns[NXT_MAX_DIMS]; int nn = 0;
      for (int i = 0; i < t->ndim; i++) if (i != dim) ns[nn++] = t->shape[i];
      return nxv_from_tensor(nxt_reshape(t, ns, nn));
    }
    return c->self;
  }
  if (strcmp(name, "broadcast_to") == 0) {
    int64_t sh[NXT_MAX_DIMS]; int nd = 0;
    nxt_as_shape(nxt_arg(c, 1, "broadcast_to"), "shape", sh, &nd);
    return nxv_from_tensor(nxt_broadcast_to(t, sh, nd));
  }
  if (strcmp(name, "contiguous") == 0) {
    if (t->contig) return c->self;
    return nxv_from_tensor(nxt_contig(t));
  }
  if (strcmp(name, "clone") == 0 || strcmp(name, "copy") == 0 || strcmp(name, "detach") == 0) {
    return nxv_from_tensor(nxt_clone(t));
  }

  /* ---- dtype / device / conversion ---- */
  if (strcmp(name, "cast") == 0) {
    int dt = nxt_as_dtype(nxt_arg(c, 1, "cast"));
    return nxv_from_tensor(nxt_cast(t, dt));
  }
  if (strcmp(name, "to") == 0) {
    NxV target = nxt_arg(c, 1, "to");
    if (target.kind != VK_STR) nxt_fail("to() expects a dtype or device string, got '%s'", nxt_vtype_name(target));
    {
      int64_t slen = 0;
      const char* sd = nxt_as_str(target, "to", &slen);
      char* s = (char*)nx_alloc((size_t)slen + 1);
      if (slen) memcpy(s, sd, (size_t)slen);
      s[slen] = 0;
      int dt = nxt_dtype_from_name(s);
      if (dt >= 0) {
        if (c->nargs >= 2) (void)nxt_device_parse(c->args[1]);
        return nxv_from_tensor(nxt_cast(t, dt));
      }
      (void)nxt_device_parse(target);
      return c->self;
    }
  }
  if (strcmp(name, "float") == 0) return nxv_from_tensor(nxt_cast(t, NXT_F32));
  if (strcmp(name, "double") == 0) return nxv_from_tensor(nxt_cast(t, NXT_F64));
  if (strcmp(name, "half") == 0) return nxv_from_tensor(nxt_cast(t, NXT_F16));
  if (strcmp(name, "bfloat16") == 0) return nxv_from_tensor(nxt_cast(t, NXT_BF16));
  if (strcmp(name, "long") == 0) return nxv_from_tensor(nxt_cast(t, NXT_I64));
  if (strcmp(name, "int") == 0) return nxv_from_tensor(nxt_cast(t, NXT_I32));
  if (strcmp(name, "bool") == 0) return nxv_from_tensor(nxt_cast(t, NXT_BOOL));
  if (strcmp(name, "cpu") == 0) return c->self;
  if (strcmp(name, "cuda") == 0) {
    int64_t idx = 0;
    if (c->nargs >= 1 && c->args[0].kind != VK_NONE) idx = nxt_as_usize(c->args[0], "device index");
    nxt_fail("unsupported device: cuda:%lld requested, but this build has no CUDA backend; nothing was moved silently to the CPU", (long long)idx);
  }
  if (strcmp(name, "to_device") == 0) {
    (void)nxt_device_parse(nxt_arg(c, 1, "to_device"));
    return c->self;
  }
  if (strcmp(name, "item") == 0) {
    if (t->numel != 1) nxt_fail("item() requires a single-element tensor, got %lld elements", (long long)t->numel);
    if (t->dtype == NXT_BOOL) return nxv_from_bool(nxt_get_i64(t, 0) != 0);
    if (nxt_dtype_is_int(t->dtype)) return nxv_from_i64(nxt_get_i64(t, 0));
    return nxv_from_f64(nxt_get_f64(t, 0));
  }
  if (strcmp(name, "tolist") == 0) {
    if (t->numel == 0) return nxv_from_list(nx_list_new(LX_V));
    return nxt_tensor_to_value(t);
  }
  if (strcmp(name, "fill") == 0 || strcmp(name, "fill_") == 0) {
    double fv = nxt_as_f64(nxt_arg(c, 1, name), "value");
    return nxv_from_tensor(nxt_full(t->dtype, t->ndim, t->shape, fv));
  }

  /* ---- introspection ---- */
  if (strcmp(name, "numel") == 0) return nxv_from_i64(t->numel);
  if (strcmp(name, "dim") == 0 || strcmp(name, "ndim") == 0) return nxv_from_i64(t->ndim);
  if (strcmp(name, "is_contiguous") == 0) return nxv_from_bool(t->contig != 0);
  if (strcmp(name, "size") == 0) {
    if (c->nargs < 1 || c->args[0].kind == VK_NONE) {
      NxList* tup = nx_list_new_cap(LX_TUPLE, t->ndim);
      for (int d = 0; d < t->ndim; d++) nx_list_append_v(tup, nxv_from_i64(t->shape[d]));
      return nxv_from_list(tup);
    }
    int dim = nxt_norm_dim(nxt_as_isize(c->args[0], "dim"), t->ndim);
    return nxv_from_i64(t->shape[dim]);
  }

  /* ---- autograd (plain Tensor receivers) ---- */
  if (strcmp(name, "backward") == 0) {
    nx_panic("Tensor is a plain data tensor and does not track gradients; wrap it in a Var (nyx_ai.var(...) or nyx_ai.tensor(..., requires_grad=True))");
  }
  if (strcmp(name, "backward_from") == 0) nx_panic("backward_from requires a Var");
  if (strcmp(name, "zero_grad") == 0 || strcmp(name, "retain_grad") == 0) return nxv_none();
  if (strcmp(name, "set_requires_grad") == 0) nx_panic("set_requires_grad requires a Var");
  if (strcmp(name, "requires_grad_") == 0) nx_panic("requires_grad_ requires autograd (Var), which is not available in the AOT runtime");
  if (strcmp(name, "set_data") == 0) nx_panic("set_data requires a Var");
  if (strcmp(name, "accumulate_grad") == 0) nx_panic("accumulate_grad requires a Var");
  if (strcmp(name, "set_grad") == 0) nx_panic("set_grad requires a Var");
  if (strcmp(name, "is_leaf") == 0) return nxv_from_bool(1);
  if (strcmp(name, "op") == 0) return nxv_none();

  /* ---- arithmetic methods ---- */
  if (strcmp(name, "add") == 0) return nxt_binary_values(0, c->self, nxt_arg(c, 1, "add"));
  if (strcmp(name, "sub") == 0) return nxt_binary_values(1, c->self, nxt_arg(c, 1, "sub"));
  if (strcmp(name, "mul") == 0) return nxt_binary_values(2, c->self, nxt_arg(c, 1, "mul"));
  if (strcmp(name, "div") == 0) return nxt_binary_values(3, c->self, nxt_arg(c, 1, "div"));
  if (strcmp(name, "pow") == 0) return nxt_binary_values(4, c->self, nxt_arg(c, 1, "pow"));
  if (strcmp(name, "maximum") == 0) return nxt_binary_values(5, c->self, nxt_arg(c, 1, "maximum"));
  if (strcmp(name, "minimum") == 0) return nxt_binary_values(6, c->self, nxt_arg(c, 1, "minimum"));
  if (strcmp(name, "matmul") == 0) return nxv_from_tensor(nxt_matmul_values(c->self, nxt_arg(c, 1, "matmul")));
  if (strcmp(name, "dot") == 0) {
    NxTensor* b = nxt_value_to_tensor(nxt_arg(c, 1, "dot"));
    return nxv_from_tensor(nxt_dot(t, b));
  }
  if (strcmp(name, "eq") == 0 || strcmp(name, "equal") == 0 || strcmp(name, "ne") == 0 || strcmp(name, "lt") == 0 ||
      strcmp(name, "le") == 0 || strcmp(name, "gt") == 0 || strcmp(name, "ge") == 0) {
    NxTensor* other = nxt_value_to_tensor(nxt_arg(c, 1, name));
    if (strcmp(name, "eq") == 0 || strcmp(name, "equal") == 0) return nxv_from_tensor(nxt_equal(t, other));
    if (strcmp(name, "ne") == 0) return nxv_from_tensor(nxt_compare_scalar(nxt_equal(t, other), 0.0, 0));
    {
      NxTensor* d = nxt_binary_op(t, other, NXT_OP_SUB);
      int kind = strcmp(name, "lt") == 0 ? 2 : strcmp(name, "le") == 0 ? 3 : strcmp(name, "gt") == 0 ? 4 : 5;
      return nxv_from_tensor(nxt_compare_scalar(d, 0.0, kind));
    }
  }
  if (strcmp(name, "allclose") == 0) {
    NxTensor* other = nxt_value_to_tensor(nxt_arg(c, 1, "allclose"));
    double rtol = 1e-5, atol = 1e-8;
    if (nxt_opt(c, 2, "rtol", &v)) rtol = nxt_as_f64(v, "rtol");
    if (nxt_opt(c, 3, "atol", &v)) atol = nxt_as_f64(v, "atol");
    int ok = 0; double me = 0.0;
    nxt_allclose(t, other, rtol, atol, &ok, &me);
    return nxv_from_bool(ok);
  }
  if (strcmp(name, "max_abs_diff") == 0) {
    NxTensor* other = nxt_value_to_tensor(nxt_arg(c, 1, "max_abs_diff"));
    return nxv_from_f64(nxt_max_abs_diff(t, other));
  }
  if (strcmp(name, "norm") == 0) return nxv_from_tensor(nxt_norm(t));
  if (strcmp(name, "argmax") == 0 || strcmp(name, "argmin") == 0) {
    int64_t d = 0;
    int has = nxt_parse_dim(c, 1, 0, 0, &d);
    int axis = has ? nxt_norm_dim(d, t->ndim) : 0;
    NxTensor* base = strcmp(name, "argmax") == 0 ? t : nxt_neg(t);
    return nxv_from_tensor(nxt_argmax(base, has, axis));
  }

  /* ---- reductions ---- */
  if (strcmp(name, "sum") == 0 || strcmp(name, "mean") == 0 || strcmp(name, "max") == 0 || strcmp(name, "min") == 0) {
    int64_t d = 0;
    int has = nxt_parse_dim(c, 1, 0, 0, &d);
    int keepdim = nxt_parse_keepdim(c, 2);
    return nxt_reduce_values(name, t, has, d, keepdim);
  }

  /* ---- activations / elementwise math ---- */
  if (strcmp(name, "neg") == 0) return nxv_from_tensor(nxt_neg(t));
  if (strcmp(name, "abs") == 0) return nxv_from_tensor(nxt_abs_t(t));
  if (strcmp(name, "sqrt") == 0) return nxv_from_tensor(nxt_sqrt_t(t));
  if (strcmp(name, "exp") == 0) return nxv_from_tensor(nxt_exp_t(t));
  if (strcmp(name, "log") == 0) return nxv_from_tensor(nxt_log_t(t));
  if (strcmp(name, "relu") == 0) return nxv_from_tensor(nxt_relu(t));
  if (strcmp(name, "sigmoid") == 0) return nxv_from_tensor(nxt_float_unary(t, 0, 0.0));
  if (strcmp(name, "tanh") == 0) return nxv_from_tensor(nxt_float_unary(t, 1, 0.0));
  if (strcmp(name, "silu") == 0) return nxv_from_tensor(nxt_float_unary(t, 3, 0.0));
  if (strcmp(name, "leaky_relu") == 0) {
    double slope = 0.01;
    if (nxt_opt(c, 1, "negative_slope", &v)) slope = nxt_as_f64(v, "negative_slope");
    return nxv_from_tensor(nxt_float_unary(t, 2, slope));
  }
  if (strcmp(name, "gelu") == 0 || strcmp(name, "gelu_tanh") == 0) {
    int use_tanh = strcmp(name, "gelu_tanh") == 0;
    if (!use_tanh && nxt_opt(c, 1, "approximate", &v)) {
      if (v.kind == VK_BOOL) use_tanh = v.u.b != 0;
      else if (v.kind == VK_STR) {
        int64_t slen = 0; const char* sd = nxt_as_str(v, "approximate", &slen);
        use_tanh = (slen == 4 && memcmp(sd, "tanh", 4) == 0);
      } else use_tanh = 0;
    }
    return nxv_from_tensor(nxt_float_unary(t, use_tanh ? 5 : 4, 0.0));
  }
  if (strcmp(name, "clamp") == 0) {
    double lo = -1.0 / 0.0, hi = 1.0 / 0.0;
    if (nxt_opt(c, 1, "min", &v) && v.kind != VK_NONE) lo = nxt_as_f64(v, "min");
    if (nxt_opt(c, 2, "max", &v) && v.kind != VK_NONE) hi = nxt_as_f64(v, "max");
    return nxv_from_tensor(nxt_clamp(t, lo, hi));
  }
  if (strcmp(name, "softmax") == 0 || strcmp(name, "log_softmax") == 0) {
    int64_t nd = t->ndim;
    int64_t dim = -1;
    nxt_parse_dim(c, 1, 1, -1, &dim);
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) nxt_fail("dim %lld out of range", (long long)dim);
    if (strcmp(name, "softmax") == 0) return nxv_from_tensor(nxt_softmax_impl(t, (int)dim, 0));
    return nxv_from_tensor(nxt_log_softmax_impl(t, (int)dim));
  }
  if (strcmp(name, "split") == 0) {
    NxV spec = nxt_arg(c, 1, "split");
    int64_t d = 0;
    nxt_parse_dim(c, 2, 1, 0, &d);
    int dim = nxt_norm_dim(d, t->ndim);
    NxtI64Buf sizes; memset(&sizes, 0, sizeof(sizes));
    nxt_split_sizes(spec, t->shape[dim], &sizes);
    int out_count = 0;
    NxTensor** parts = nxt_split(t, sizes.d, (int)sizes.len, dim, &out_count);
    NxList* out = nx_list_new_cap(LX_V, out_count);
    for (int i = 0; i < out_count; i++) nx_list_append_v(out, nxv_from_tensor(parts[i]));
    return nxv_from_list(out);
  }

  nxt_fail("native tensor has no method '%s'", name);
  return nxv_none();
}

/* ---- Chunk 4c: generic value hooks and the nyx_ai function table ----- */

static int nxt_contains_tensor(NxTensor* t, NxV needle) {
  if (t->ndim == 0) nx_panic("cannot iterate over a 0-D tensor");
  for (int64_t i = 0; i < t->shape[0]; i++) {
    NxTensor* row = nxt_select(t, 0, i);
    NxV rv = t->ndim == 1 ? nxt_tensor_to_value(row) : nxv_from_tensor(row);
    if (nxv_eq(rv, needle)) return 1;
  }
  return 0;
}

static NxV nxt_shape_tuple(const int64_t* shape, int ndim) {
  NxList* tup = nx_list_new_cap(LX_TUPLE, ndim);
  for (int d = 0; d < ndim; d++) nx_list_append_v(tup, nxv_from_i64(shape[d]));
  return nxv_from_list(tup);
}

static NxV nx_getattr_v(NxV obj, const char* name) {
  if (obj.kind == VK_TENSOR) {
    NxTensor* t = obj.u.t;
    if (strcmp(name, "shape") == 0) return nxt_shape_tuple(t->shape, t->ndim);
    if (strcmp(name, "dtype") == 0) {
      const char* dn = nxt_dtype_name(t->dtype);
      return nxv_from_str(nx_str_new(dn, (int64_t)strlen(dn)));
    }
    if (strcmp(name, "device") == 0) return nxv_from_str(nx_str_new("cpu", 3));
    if (strcmp(name, "ndim") == 0) return nxv_from_i64(t->ndim);
    if (strcmp(name, "numel") == 0 || strcmp(name, "size_total") == 0) return nxv_from_i64(t->numel);
    if (strcmp(name, "strides") == 0) return nxt_shape_tuple(t->strides, t->ndim);
    if (strcmp(name, "is_contiguous") == 0) return nxv_from_bool(t->contig != 0);
    if (strcmp(name, "requires_grad") == 0) return nxv_from_bool(0);
    if (strcmp(name, "grad") == 0) return nxv_none();
    if (strcmp(name, "is_leaf") == 0) return nxv_from_bool(1);
    if (strcmp(name, "T") == 0) return nxv_from_tensor(nxt_t(t));
    nxt_fail("'Tensor' object has no attribute '%s'", name);
  }
  nxt_fail("'%s' object has no attribute '%s'", nxt_vtype_name(obj), name);
  return nxv_none();
}

static NxV nxv_neg(NxV v) {
  if (v.kind == VK_TENSOR) return nxv_from_tensor(nxt_neg(v.u.t));
  if (v.kind == VK_INT) return nxv_from_int(nx_int_neg(v.u.i));
  if (v.kind == VK_BOOL) return nxv_from_i64(v.u.b ? -1 : 0);
  if (v.kind == VK_FLOAT) return nxv_from_f64(-v.u.f);
  nxt_fail("bad operand type for unary -: '%s'", nxt_vtype_name(v));
  return nxv_none();
}

static NxV nxv_abs(NxV v) {
  if (v.kind == VK_TENSOR) return nxv_from_tensor(nxt_abs_t(v.u.t));
  if (v.kind == VK_INT) return nxv_from_int(nx_int_abs(v.u.i));
  if (v.kind == VK_BOOL) return nxv_from_i64(v.u.b ? 1 : 0);
  if (v.kind == VK_FLOAT) return nxv_from_f64(fabs(v.u.f));
  nxt_fail("bad operand type for abs(): '%s'", nxt_vtype_name(v));
  return nxv_none();
}

/* ---- round() --------------------------------------------------------- */

static int nxt_int_fits_i64(NxInt x) {
  if (x.big == NULL) return 1;
  return nx_int_cmp(x, nx_int_from_i64(INT64_MAX)) <= 0 && nx_int_cmp(x, nx_int_from_i64(INT64_MIN)) >= 0;
}

/* Round the non-negative decimal magnitude `digits[0..len)` to a multiple
   of 10^drop (half-even ties).  `out` must hold len + drop + 2 bytes. */
static void nxt_round_dec_mag(const char* digits, int64_t len, int64_t drop, char* out) {
  int64_t qlen = len - drop;
  if (qlen < 0) qlen = 0;
  char rem_first = '0';
  int rem_rest_nonzero = 0;
  if (qlen > 0) {
    rem_first = qlen < len ? digits[qlen] : '0';
    for (int64_t i = qlen + 1; i < len; i++) if (digits[i] != '0') { rem_rest_nonzero = 1; break; }
  } else if (len == drop) {
    rem_first = len > 0 ? digits[0] : '0';
    for (int64_t i = 1; i < len; i++) if (digits[i] != '0') { rem_rest_nonzero = 1; break; }
  }
  int bump = 0;
  if (rem_first > '5') bump = 1;
  else if (rem_first == '5') {
    if (rem_rest_nonzero) bump = 1;
    else {
      char last = qlen > 0 ? digits[qlen - 1] : '0';
      bump = ((last - '0') & 1) ? 1 : 0;
    }
  }
  char* q = (char*)nx_alloc((size_t)qlen + 2);
  int64_t qn = 0;
  if (qlen > 0) { memcpy(q, digits, (size_t)qlen); qn = qlen; }
  if (bump) {
    int64_t i = qn;
    for (;;) {
      if (i == 0) {
        memmove(q + 1, q, (size_t)qn);
        q[0] = '1';
        qn += 1;
        break;
      }
      i--;
      if (q[i] == '9') q[i] = '0';
      else { q[i] = (char)(q[i] + 1); break; }
    }
  }
  int64_t start = 0;
  while (start < qn && q[start] == '0') start++;
  if (start == qn) { out[0] = '0'; out[1] = 0; return; }
  int64_t outn = 0;
  for (int64_t i = start; i < qn; i++) out[outn++] = q[i];
  for (int64_t i = 0; i < drop; i++) out[outn++] = '0';
  out[outn] = 0;
}

static int64_t nxt_round_half_even(double v) {
  if (!isfinite(v)) return 0;
  double fl = floor(v);
  double diff = v - fl;
  double r;
  if (diff < 0.5) r = fl;
  else if (diff > 0.5) r = fl + 1.0;
  else if (fmod(fl, 2.0) == 0.0) r = fl;
  else r = fl + 1.0;
  if (r >= 9223372036854775808.0) return INT64_MAX;
  if (r < -9223372036854775808.0) return INT64_MIN;
  return (int64_t)r;
}

static NxV nxt_round_bigint(NxInt n, NxV places_v) {
  if (places_v.kind != VK_INT && places_v.kind != VK_BOOL) {
    nxt_fail("'%s' object cannot be interpreted as an integer", nxt_vtype_name(places_v));
  }
  NxInt places = places_v.kind == VK_BOOL ? nx_int_from_i64(places_v.u.b ? 1 : 0) : places_v.u.i;
  if (nx_int_cmp(places, nx_int_from_i64(0)) >= 0) return nxv_from_int(n);
  if (nx_int_is_zero(n)) return nxv_from_int(nx_int_from_i64(0));
  char* s = nx_int_to_cstr(n);
  int neg = s[0] == '-';
  const char* digits = neg ? s + 1 : s;
  int64_t len = (int64_t)strlen(digits);
  if (nx_int_cmp(places, nx_int_from_i64(-len)) < 0) return nxv_from_int(nx_int_from_i64(0));
  int64_t drop = -(int64_t)nx_int_to_i64(places);
  char* res = (char*)nx_alloc((size_t)len + (size_t)drop + 4);
  nxt_round_dec_mag(digits, len, drop, res);
  if (neg && !(res[0] == '0' && res[1] == 0)) {
    size_t rl = strlen(res);
    char* signed_res = (char*)nx_alloc(rl + 2);
    signed_res[0] = '-';
    memcpy(signed_res + 1, res, rl + 1);
    res = signed_res;
  }
  return nxv_from_int(nx_int_from_dec(res));
}

static double nxt_round_digits(double v, int64_t ndigits) {
  if (!isfinite(v) || ndigits < -320 || ndigits > 320) return v;
  int negative = signbit(v) && v != 0.0;
  char text[1024];
  snprintf(text, sizeof(text), "%.400f", fabs(v));
  int64_t text_len = (int64_t)strlen(text);
  int64_t int_len = text_len;
  for (int64_t i = 0; i < text_len; i++) if (text[i] == '.') { int_len = i; break; }
  char digits[1024];
  int64_t ndig = 0;
  for (int64_t i = 0; i < text_len; i++) {
    if (text[i] >= '0' && text[i] <= '9') digits[ndig++] = text[i];
  }
  int64_t places = int_len + ndigits;
  char kept[1024];
  int64_t kept_len = 0;
  if (places > 0) {
    int64_t upto = places < ndig ? places : ndig;
    for (int64_t i = 0; i < upto; i++) kept[kept_len++] = digits[i];
    while (kept_len < places && kept_len < 1000) kept[kept_len++] = '0';
  }
  int64_t cut = places <= 0 ? 0 : (places < ndig ? places : ndig);
  int have_first = cut < ndig;
  char first = have_first ? digits[cut] : 0;
  int rest_nonzero = 0;
  for (int64_t i = cut + 1; i < ndig; i++) if (digits[i] != '0') { rest_nonzero = 1; break; }
  int rem_greater = 0;
  if (have_first) {
    if (first > '5') rem_greater = 1;
    else if (first == '5' && rest_nonzero) rem_greater = 1;
  }
  int tie_even = (first == '5') && !rest_nonzero && (kept_len == 0 || ((kept[kept_len - 1] - '0') % 2 == 0));
  int round_up = rem_greater || (first == '5' && !tie_even);
  if (round_up) {
    int64_t i = kept_len;
    for (;;) {
      if (i == 0) {
        memmove(kept + 1, kept, (size_t)kept_len);
        kept[0] = '1';
        kept_len += 1;
        break;
      }
      i--;
      if (kept[i] == '9') kept[i] = '0';
      else { kept[i] = (char)(kept[i] + 1); break; }
    }
  }
  int64_t point = int_len + (kept_len - places);
  char out[2048];
  int64_t on = 0;
  if (negative) {
    int any_nz = 0;
    for (int64_t i = 0; i < kept_len; i++) if (kept[i] != '0') { any_nz = 1; break; }
    if (any_nz) out[on++] = '-';
  }
  if (point > 0) {
    int64_t split = point < kept_len ? point : kept_len;
    for (int64_t i = 0; i < split; i++) out[on++] = kept[i];
    for (int64_t i = 0; i < point - kept_len; i++) out[on++] = '0';
    if (kept_len > split) {
      out[on++] = '.';
      for (int64_t i = split; i < kept_len; i++) out[on++] = kept[i];
    }
  } else {
    out[on++] = '0';
    out[on++] = '.';
    for (int64_t i = 0; i < -point; i++) out[on++] = '0';
    for (int64_t i = 0; i < kept_len; i++) out[on++] = kept[i];
  }
  out[on] = 0;
  char* endp = NULL;
  double r = strtod(out, &endp);
  if (endp == out || *endp != 0) nxt_fail("round() produced an unrepresentable value");
  return r;
}

static NxV nx_round_v(NxV x, int has_ndigits, NxV ndigits) {
  int has_places = has_ndigits && ndigits.kind != VK_NONE;
  if (x.kind == VK_INT || x.kind == VK_BOOL) {
    NxInt n = x.kind == VK_BOOL ? nx_int_from_i64(x.u.b ? 1 : 0) : x.u.i;
    if (!has_places) return nxv_from_int(n);
    return nxt_round_bigint(n, ndigits);
  }
  if (x.kind == VK_FLOAT) {
    double v = x.u.f;
    if (!has_places) return nxv_from_int(nx_int_from_i64(nxt_round_half_even(v)));
    if (ndigits.kind != VK_INT && ndigits.kind != VK_BOOL) {
      nxt_fail("'%s' object cannot be interpreted as an integer", nxt_vtype_name(ndigits));
    }
    NxInt pn = ndigits.kind == VK_BOOL ? nx_int_from_i64(ndigits.u.b ? 1 : 0) : ndigits.u.i;
    if (!nxt_int_fits_i64(pn)) nxt_fail("Python int too large to convert to C ssize_t");
    return nxv_from_f64(nxt_round_digits(v, nx_int_to_i64(pn)));
  }
  nxt_fail("must be real number, not %s", nxt_vtype_name(x));
  return nxv_none();
}

/* ---- all() / any() --------------------------------------------------- */

static int nxt_all_any_v(NxV v, int is_any) {
  if (v.kind == VK_LIST) {
    NxList* l = v.u.l;
    for (int64_t i = 0; i < l->len; i++) {
      int t = nxt_truthy(nx_list_elem_v(l, i)) != 0;
      if (is_any && t) return 1;
      if (!is_any && !t) return 0;
    }
    return is_any ? 0 : 1;
  }
  if (v.kind == VK_TENSOR) {
    NxTensor* t = v.u.t;
    if (t->ndim == 0) nx_panic("cannot iterate over a 0-D tensor");
    for (int64_t i = 0; i < t->shape[0]; i++) {
      int truth;
      if (t->ndim == 1) {
        NxTensor* row = nxt_select(t, 0, i);
        truth = nxt_truthy(nxt_tensor_to_value(row)) != 0;
      } else {
        /* Wrapped row tensors are plain Instance values to the interpreter's
           truthiness test, so they always count as true (as `any(tensor)`). */
        truth = 1;
      }
      if (is_any && truth) return 1;
      if (!is_any && !truth) return 0;
    }
    return is_any ? 0 : 1;
  }
  if (v.kind == VK_STR) {
    if (is_any) return v.u.s->len > 0 ? 1 : 0;
    return 1;
  }
  if (v.kind == VK_DICT) {
    NxDict* d = v.u.d;
    for (int64_t i = 0; i < d->cap; i++) {
      if (d->e[i].state != 1) continue;
      int t = nxt_truthy(d->e[i].key) != 0;
      if (is_any && t) return 1;
      if (!is_any && !t) return 0;
    }
    return is_any ? 0 : 1;
  }
  if (v.kind == VK_SET) {
    NxSet* s = v.u.st;
    for (int64_t i = 0; i < s->cap; i++) {
      if (s->e[i].hash <= 1) continue;
      int t = nxt_truthy(s->e[i].key) != 0;
      if (is_any && t) return 1;
      if (!is_any && !t) return 0;
    }
    return is_any ? 0 : 1;
  }
  nxt_fail("'%s' object is not iterable", nxt_vtype_name(v));
  return 0;
}

static int nx_all_v(NxV v) { return nxt_all_any_v(v, 0); }
static int nx_any_v(NxV v) { return nxt_all_any_v(v, 1); }

/* ---- Fused f32 elementwise kernels ----------------------------------- */

static NxV nx_ai_fused_f32(const NxV* inputs, int ninputs, const NxFusedOp* ops, int nops, const int64_t* shape, int ndim) {
  if (ndim < 0 || ndim > NXT_MAX_DIMS) nx_panic("invalid fused kernel rank");
  int64_t total = 1;
  for (int d = 0; d < ndim; d++) {
    if (shape[d] < 0) nx_panic("invalid fused kernel shape");
    if (shape[d] != 0 && total > INT64_MAX / shape[d]) nx_panic("fused kernel shape overflow");
    total *= shape[d];
  }
  enum { NXT_MAX_FUSED_INPUTS = 64, NXT_FUSED_STACK = 64 };
  if (ninputs < 0 || ninputs > NXT_MAX_FUSED_INPUTS || nops < 0) nx_panic("invalid fused kernel input count");
  NxTensor* src[NXT_MAX_FUSED_INPUTS];
  int64_t bs[NXT_MAX_FUSED_INPUTS][NXT_MAX_DIMS];
  for (int i = 0; i < ninputs; i++) {
    if (inputs[i].kind != VK_TENSOR) nxt_fail("fused kernel input %d must be a tensor", i);
    NxTensor* in = inputs[i].u.t;
    in = (in->dtype == NXT_F32) ? nxt_contig(in) : nxt_cast(in, NXT_F32);
    src[i] = in;
    nxt_bcast_strides(in, shape, ndim, bs[i]);
  }
  NxTensor* out = nxt_new(NXT_F32, ndim, shape);
  int64_t n = out->numel;
  float c32 = sqrtf(2.0f / 3.14159265358979323846f);
  for (int64_t flat = 0; flat < n; flat++) {
    int64_t offs[NXT_MAX_FUSED_INPUTS];
    for (int i = 0; i < ninputs; i++) offs[i] = src[i]->offset + nxt_bcast_off(bs[i], shape, ndim, flat);
    float st[NXT_FUSED_STACK];
    int sp = 0;
    for (int pc = 0; pc < nops; pc++) {
      const NxFusedOp* op = &ops[pc];
      int code = op->op;
      if (code == 0) { /* Input */
        int idx = (int)op->a;
        if (idx < 0 || idx >= ninputs || sp >= NXT_FUSED_STACK) nxt_fail("invalid fused op program");
        st[sp++] = (float)nxt_raw_get_f64(src[idx], offs[idx]);
      } else if (code == 1) { /* Const */
        if (sp >= NXT_FUSED_STACK) nxt_fail("invalid fused op program");
        st[sp++] = (float)op->a;
      } else if (code >= 2 && code <= 8) { /* binary */
        if (sp < 2) nxt_fail("invalid fused op program");
        float y = st[--sp];
        float x = st[sp - 1];
        float r = 0.0f;
        switch (code) {
          case 2: r = x + y; break;
          case 3: r = x - y; break;
          case 4: r = x * y; break;
          case 5: r = x / y; break;
          case 6: r = powf(x, y); break;
          case 7: r = fmaxf(x, y); break;
          default: r = fminf(x, y); break;
        }
        st[sp - 1] = r;
      } else if (code >= 9 && code <= 21) { /* unary */
        if (sp < 1) nxt_fail("invalid fused op program");
        float x = st[sp - 1];
        float r = 0.0f;
        switch (code) {
          case 9: r = -x; break;
          case 10: r = fabsf(x); break;
          case 11: r = sqrtf(x); break;
          case 12: r = expf(x); break;
          case 13: r = logf(x); break;
          case 14: r = x > 0.0f ? x : 0.0f; break;
          case 15: r = nxt_sigmoid_f32(x); break;
          case 16: r = tanhf(x); break;
          case 17: r = x * nxt_sigmoid_f32(x); break;
          case 18: r = 0.5f * x * (1.0f + nxt_erf_approx_f32(x * 0.70710678118654752440f)); break;
          case 19: r = 0.5f * x * (1.0f + tanhf(c32 * (x + 0.044715f * x * x * x))); break;
          case 20: r = x > 0.0f ? x : x * (float)op->a; break;
          default: {
            /* Match nxt_clamp exactly: bounds are compared in double
               precision before the result is rounded back to f32. */
            double xd = (double)x;
            double t = nxt_fmax(xd, op->a);
            t = nxt_fmin(t, op->b);
            r = (float)t;
            break;
          }
        }
        st[sp - 1] = r;
      } else {
        nxt_fail("invalid fused op program");
      }
    }
    if (sp != 1) nxt_fail("invalid fused op program");
    nxt_raw_set_f64(out, flat, (double)st[0]);
  }
  return nxv_from_tensor(out);
}

/* ---- Method dispatch entry point for nyx_ai methods ------------------ */

static NxV nx_ai_method_t(NxV obj, const char* name, int nargs, const NxV* args, int nkwargs, const char* const* kwn, const NxV* kwv) {
  if (obj.kind == VK_TENSOR) {
    NxtCall c;
    c.self = obj;
    c.nargs = nargs;
    c.args = args;
    c.nkwargs = nkwargs;
    c.kwn = kwn;
    c.kwv = kwv;
    return nxt_dispatch(&c, name);
  }
  if (nkwargs == 0) {
    NxV a0 = nargs > 0 ? args[0] : nxv_none();
    NxV a1 = nargs > 1 ? args[1] : nxv_none();
    NxV a2 = nargs > 2 ? args[2] : nxv_none();
    NxV a3 = nargs > 3 ? args[3] : nxv_none();
    return nx_method_v(obj, name, nargs, a0, a1, a2, a3);
  }
  nxt_fail("method '%s' got unexpected keyword arguments on a '%s' receiver", name, nxt_vtype_name(obj));
  return nxv_none();
}

/* ---- AOT diagnostics dictionaries ------------------------------------ */

static void nxt_dset(NxDict* d, const char* k, NxV v) {
  nx_dict_set(d, nxv_from_str(nx_str_new(k, (int64_t)strlen(k))), v);
}

static void nxt_dset_str(NxDict* d, const char* k, const char* s) {
  nxt_dset(d, k, nxv_from_str(nx_str_new(s, (int64_t)strlen(s))));
}

static NxV nxt_empty_list(void) { return nxv_from_list(nx_list_new_cap(LX_V, 0)); }

static NxV nxt_str_list(const char* const* items, int count) {
  NxList* l = nx_list_new_cap(LX_V, count);
  for (int i = 0; i < count; i++) {
    nx_list_append_v(l, nxv_from_str(nx_str_new(items[i], (int64_t)strlen(items[i]))));
  }
  return nxv_from_list(l);
}

#define NXT_AOT_CUDA_REASON "AOT native runtime has no CUDA backend (CPU-only build)"
#define NXT_AOT_OPENCL_REASON "AOT native runtime has no OpenCL backend (CPU-only build; no OpenCL kernels)"

static NxV nxt_cpu_info_dict(void) {
  long cpus = 1;
#ifdef _WIN32
  {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    cpus = (long)si.dwNumberOfProcessors;
    if (cpus < 1) cpus = 1;
  }
#endif
  const char* arch =
#if defined(__x86_64__) || defined(_M_X64)
      "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
      "aarch64";
#elif defined(__i386__) || defined(_M_IX86)
      "x86";
#else
      "unknown";
#endif
  int has_avx = 0, has_fma = 0, has_neon = 0;
#if defined(__AVX__)
  has_avx = 1;
#endif
#if defined(__FMA__)
  has_fma = 1;
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
  has_neon = 1;
#endif
  NxDict* d = nx_dict_new();
  nxt_dset(d, "logical_cpus", nxv_from_i64((int64_t)cpus));
  nxt_dset_str(d, "architecture", arch);
  nxt_dset_str(d, "simd_backend", "aot-c (compiler auto-vectorised)");
  nxt_dset(d, "avx", nxv_from_bool(has_avx));
  nxt_dset(d, "fma", nxv_from_bool(has_fma));
  nxt_dset(d, "neon", nxv_from_bool(has_neon));
  return nxv_from_dict(d);
}

static NxV nxt_cuda_info_dict(void) {
  NxDict* d = nx_dict_new();
  nxt_dset(d, "available", nxv_from_bool(0));
  nxt_dset_str(d, "reason", NXT_AOT_CUDA_REASON);
  nxt_dset(d, "driver_loaded", nxv_from_bool(0));
  nxt_dset(d, "driver_version", nxv_none());
  nxt_dset(d, "devices", nxt_empty_list());
  return nxv_from_dict(d);
}

static NxV nxt_gpu_info_dict(void) {
  NxDict* d = nx_dict_new();
  nxt_dset(d, "available", nxv_from_bool(0));
  nxt_dset_str(d, "reason", NXT_AOT_OPENCL_REASON);
  nxt_dset(d, "platforms", nxt_empty_list());
  nxt_dset(d, "devices", nxt_empty_list());
  nxt_dset(d, "excluded_cpu_devices", nxt_empty_list());
  return nxv_from_dict(d);
}

static NxV nxt_gpu_self_test_dict(void) {
  NxDict* d = nx_dict_new();
  nxt_dset(d, "executed_on_gpu", nxv_from_bool(0));
  nxt_dset(d, "passed", nxv_from_bool(0));
  nxt_dset_str(d, "fallback", "cpu");
  nxt_dset_str(d, "error", "AOT native runtime has no GPU backend (CPU-only build)");
  return nxv_from_dict(d);
}

static NxV nxt_memory_stats_dict(void) {
  NxDict* d = nx_dict_new();
  nxt_dset(d, "hits", nxv_from_i64(0));
  nxt_dset(d, "misses", nxv_from_i64(0));
  return nxv_from_dict(d);
}

static NxV nxt_device_info_dict(void) {
  NxDict* d = nx_dict_new();
  nxt_dset(d, "cpu", nxt_cpu_info_dict());
  nxt_dset(d, "cuda_available", nxv_from_bool(0));
  nxt_dset_str(d, "cuda_reason", NXT_AOT_CUDA_REASON);
  nxt_dset(d, "cuda_devices", nxt_empty_list());
  nxt_dset_str(d, "gpu_backend", "opencl");
  nxt_dset(d, "opencl_gpu_available", nxv_from_bool(0));
  nxt_dset_str(d, "opencl_gpu_reason", NXT_AOT_OPENCL_REASON);
  nxt_dset(d, "opencl_gpu_devices", nxt_empty_list());
  nxt_dset_str(d, "tensor_placement", "cpu-only; AOT native runtime has no GPU backend");
  return nxv_from_dict(d);
}

static NxV nxt_dtypes_list(void) {
  static const char* const names[11] = {
      "float32", "float64", "float16", "bfloat16", "int8", "int16",
      "int32", "int64", "uint8", "uint32", "bool"};
  return nxt_str_list(names, 11);
}

/* ---- nyx_ai call helpers --------------------------------------------- */

static uint64_t nxt_kw_only_seed(const NxtCall* c) {
  NxV v;
  if (nxt_kwarg(c, "seed", &v) && v.kind != VK_NONE) return (uint64_t)nxt_as_usize(v, "seed");
  return nxt_next_seed();
}

static int nxt_shape_arg(const NxtCall* c, const char* fname, int64_t* out) {
  if (c->nargs > 0) return nxt_shape_from_args(c, 0, "shape", out);
  NxV v;
  if (nxt_kwarg(c, "shape", &v)) {
    int nd = 0;
    nxt_as_shape(v, "shape", out, &nd);
    return nd;
  }
  nxt_fail("%s() missing required argument: 'shape'", fname);
  return 0;
}

static NxTensor* nxt_recv_arg(NxV v) {
  if (v.kind == VK_TENSOR) return v.u.t;
  return nxt_value_to_tensor(v);
}

/* Functions whose semantics are exactly a tensor method called with the
   first argument (or `x=` keyword) as the receiver. */
static NxV nxt_fn_via_method(const char* name, const NxtCall* c) {
  NxV xv = nxt_arg0(c, name);
  NxTensor* x = nxt_recv_arg(xv);
  NxtCall mc;
  mc.self = nxv_from_tensor(x);
  mc.nargs = c->nargs > 0 ? c->nargs - 1 : 0;
  mc.args = c->nargs > 0 ? c->args + 1 : NULL;
  mc.nkwargs = c->nkwargs;
  mc.kwn = c->kwn;
  mc.kwv = c->kwv;
  return nxt_dispatch(&mc, name);
}

static NxV nxt_fn_cast(const NxtCall* c) {
  NxV xv = nxt_arg0(c, "cast");
  NxTensor* x = nxt_recv_arg(xv);
  NxV dtv;
  if (!nxt_fopt(c, 1, "dtype", &dtv)) nxt_fail("cast() missing required argument: 'dtype'");
  int dt = nxt_as_dtype(dtv);
  return nxv_from_tensor(nxt_cast(x, dt));
}

static NxV nxt_fn_transpose(const NxtCall* c) {
  NxV xv = nxt_arg0(c, "transpose");
  NxTensor* x = nxt_recv_arg(xv);
  NxV d0, d1;
  if (!nxt_fopt(c, 1, "dim0", &d0)) {
    if (!nxt_kwarg(c, "d0", &d0)) nxt_fail("transpose() missing required argument: 'dim0'");
  }
  if (!nxt_fopt(c, 2, "dim1", &d1)) {
    if (!nxt_kwarg(c, "d1", &d1)) nxt_fail("transpose() missing required argument: 'dim1'");
  }
  NxV ta[2];
  ta[0] = d0;
  ta[1] = d1;
  NxtCall mc;
  mc.self = nxv_from_tensor(x);
  mc.args = ta;
  mc.nargs = 2;
  mc.nkwargs = 0;
  mc.kwn = NULL;
  mc.kwv = NULL;
  return nxt_dispatch(&mc, "transpose");
}

static NxV nxt_fn_permute(const NxtCall* c) {
  NxV xv = nxt_arg0(c, "permute");
  NxTensor* x = nxt_recv_arg(xv);
  NxtI64Buf axes;
  memset(&axes, 0, sizeof(axes));
  NxV kv;
  if (c->nargs == 2) {
    nxt_value_to_usize_list(c->args[1], "axes", &axes);
  } else if (nxt_kwarg(c, "axes", &kv) || nxt_kwarg(c, "dims", &kv)) {
    nxt_value_to_usize_list(kv, "axes", &axes);
  } else {
    for (int i = 1; i < c->nargs; i++) nxt_i64_push(&axes, nxt_as_usize(c->args[i], "axes"));
  }
  NxList* l = nx_list_new_cap(LX_I64, axes.len);
  for (int64_t i = 0; i < axes.len; i++) nx_list_append_v(l, nxv_from_i64(axes.d[i]));
  NxV axes_v = nxv_from_list(l);
  NxtCall mc;
  mc.self = nxv_from_tensor(x);
  mc.args = &axes_v;
  mc.nargs = 1;
  mc.nkwargs = 0;
  mc.kwn = NULL;
  mc.kwv = NULL;
  return nxt_dispatch(&mc, "permute");
}

static NxV nxt_fn_unsqueeze(const NxtCall* c) {
  NxV xv = nxt_arg0(c, "unsqueeze");
  NxTensor* x = nxt_recv_arg(xv);
  NxV d = nxt_fneed(c, 1, "dim", "unsqueeze");
  NxtCall mc;
  mc.self = nxv_from_tensor(x);
  mc.args = &d;
  mc.nargs = 1;
  mc.nkwargs = 0;
  mc.kwn = NULL;
  mc.kwv = NULL;
  return nxt_dispatch(&mc, "unsqueeze");
}

static NxV nxt_fn_t(const NxtCall* c) {
  NxV xv = nxt_arg0(c, "t");
  NxTensor* x = nxt_recv_arg(xv);
  NxtCall mc;
  mc.self = nxv_from_tensor(x);
  mc.args = NULL;
  mc.nargs = 0;
  mc.nkwargs = 0;
  mc.kwn = NULL;
  mc.kwv = NULL;
  return nxt_dispatch(&mc, "t");
}

static NxV nxt_concat_stack_impl(const char* name, const NxtCall* c) {
  int is_stack = strcmp(name, "stack") == 0;
  const char* disp = is_stack ? "stack" : "concat";
  NxV dim_v;
  int has_dim = nxt_kwarg(c, "dim", &dim_v);
  if (!has_dim) has_dim = nxt_kwarg(c, "axis", &dim_v);
  if (c->nargs < 1) nxt_fail("%s() requires at least one tensor", disp);
  int nitems = 0;
  NxV* items = NULL;
  NxV first = c->args[0];
  if (first.kind == VK_LIST) {
    NxList* l = first.u.l;
    int all_tensor = l->len > 0;
    for (int64_t i = 0; i < l->len; i++) {
      if (nx_list_elem_v(l, i).kind != VK_TENSOR) { all_tensor = 0; break; }
    }
    if (all_tensor) {
      nitems = (int)l->len;
      items = (NxV*)nx_alloc(sizeof(NxV) * (size_t)nitems);
      for (int i = 0; i < nitems; i++) items[i] = nx_list_elem_v(l, i);
      if (!has_dim && c->nargs >= 2) { dim_v = c->args[1]; has_dim = 1; }
    } else {
      nitems = c->nargs;
      items = (NxV*)nx_alloc(sizeof(NxV) * (size_t)nitems);
      for (int i = 0; i < nitems; i++) items[i] = c->args[i];
    }
  } else {
    nitems = c->nargs;
    items = (NxV*)nx_alloc(sizeof(NxV) * (size_t)nitems);
    for (int i = 0; i < nitems; i++) items[i] = c->args[i];
    if (!has_dim && nitems >= 2 && nxt_is_scalar_v(items[nitems - 1])) {
      int all_tensor = 1;
      for (int i = 0; i < nitems - 1; i++) if (items[i].kind != VK_TENSOR) { all_tensor = 0; break; }
      if (all_tensor) { dim_v = items[nitems - 1]; has_dim = 1; nitems--; }
    }
  }
  if (nitems == 0) nxt_fail("%s() requires at least one tensor", disp);
  int64_t axis = 0;
  if (has_dim && dim_v.kind != VK_NONE) axis = nxt_as_isize(dim_v, "dim");
  NxTensor** ts = (NxTensor**)nx_alloc(sizeof(NxTensor*) * (size_t)nitems);
  for (int i = 0; i < nitems; i++) ts[i] = nxt_value_to_tensor(items[i]);
  return nxv_from_tensor(is_stack ? nxt_stack(ts, nitems, axis) : nxt_concat(ts, nitems, axis));
}

static NxV nx_ai_call_fn(const char* name, int nargs, const NxV* args, int nkwargs, const char* const* kwn, const NxV* kwv) {
  NxtCall c;
  c.self = nxv_none();
  c.nargs = nargs;
  c.args = args;
  c.nkwargs = nkwargs;
  c.kwn = kwn;
  c.kwv = kwv;
  int64_t shape[NXT_MAX_DIMS];

  /* ---- constructors ---- */
  if (strcmp(name, "tensor") == 0 || strcmp(name, "Tensor") == 0) {
    NxV data = nxt_fneed(&c, 0, "data", "Tensor");
    NxV dv;
    int has_dt = 0;
    int dt = 0;
    if (nxt_fopt(&c, 1, "dtype", &dv) && dv.kind != VK_NONE) { dt = nxt_as_dtype(dv); has_dt = 1; }
    NxTensor* t = nxt_value_to_tensor_dt(data, has_dt, dt);
    t = nxt_move_opt_device(t, &c);
    NxV rg;
    if (nxt_kwarg(&c, "requires_grad", &rg)) {
      int req = nxt_as_bool(rg, "requires_grad");
      if (req) nxt_fail("requires_grad=True is not supported in AOT-compiled nyx_ai code (autograd is interpreter-only)");
    }
    return nxv_from_tensor(t);
  }
  if (strcmp(name, "var") == 0 || strcmp(name, "Var") == 0) {
    nxt_fail("%s() is not supported in AOT-compiled nyx_ai code (autograd is interpreter-only)", name);
  }
  if (strcmp(name, "zeros") == 0 || strcmp(name, "ones") == 0 || strcmp(name, "randn") == 0 || strcmp(name, "rand") == 0) {
    int nd = nxt_shape_arg(&c, name, shape);
    int dt = nxt_kw_dtype(&c, NXT_F32);
    NxTensor* t;
    if (strcmp(name, "zeros") == 0) t = nxt_full(dt, nd, shape, 0.0);
    else if (strcmp(name, "ones") == 0) t = nxt_full(dt, nd, shape, 1.0);
    else if (strcmp(name, "randn") == 0) {
      uint64_t seed = nxt_kw_only_seed(&c);
      t = nxt_randn(shape, nd, dt, seed);
    } else {
      uint64_t seed = nxt_kw_only_seed(&c);
      t = nxt_rand(shape, nd, dt, seed);
    }
    t = nxt_move_opt_device(t, &c);
    return nxv_from_tensor(t);
  }
  if (strcmp(name, "full") == 0) {
    int nd = 0;
    double fill = 0.0;
    NxV fv;
    if (c.nargs >= 1 && c.args[0].kind == VK_LIST && c.nargs >= 2) {
      nxt_as_shape(c.args[0], "shape", shape, &nd);
      fill = nxt_as_f64(c.args[1], "fill_value");
    } else if (nxt_kwarg(&c, "fill_value", &fv) || nxt_kwarg(&c, "value", &fv)) {
      nd = nxt_shape_arg(&c, "full", shape);
      fill = nxt_as_f64(fv, "fill_value");
    } else if (c.nargs >= 2) {
      fill = nxt_as_f64(c.args[c.nargs - 1], "fill_value");
      int cnt = c.nargs - 1;
      if (cnt == 1 && c.args[0].kind == VK_LIST) {
        nxt_as_shape(c.args[0], "shape", shape, &nd);
      } else {
        if (cnt > NXT_MAX_DIMS) nxt_fail("tensor rank %d exceeds the maximum of %d", cnt, NXT_MAX_DIMS);
        for (int i = 0; i < cnt; i++) shape[i] = nxt_as_usize(c.args[i], "shape");
        nd = cnt;
      }
    } else {
      nxt_fail("full() expects a shape and a fill value");
    }
    int dt = nxt_kw_dtype(&c, NXT_F32);
    NxTensor* t = nxt_full(dt, nd, shape, fill);
    t = nxt_move_opt_device(t, &c);
    return nxv_from_tensor(t);
  }
  if (strcmp(name, "zeros_like") == 0 || strcmp(name, "ones_like") == 0 || strcmp(name, "full_like") == 0) {
    NxV xv = nxt_arg0(&c, name);
    NxTensor* t = nxt_require_tensor_like(xv, "input");
    int dt = nxt_kw_dtype(&c, t->dtype);
    double fill = strcmp(name, "zeros_like") == 0 ? 0.0 : 1.0;
    if (strcmp(name, "full_like") == 0) {
      NxV fv;
      if (nxt_fopt(&c, 1, "fill_value", &fv) && fv.kind != VK_NONE) fill = nxt_as_f64(fv, "fill_value");
    }
    NxTensor* out = nxt_full(dt, t->ndim, t->shape, fill);
    out = nxt_move_opt_device(out, &c);
    return nxv_from_tensor(out);
  }
  if (strcmp(name, "arange") == 0) {
    NxV start_v, end_v, step_v;
    start_v = nxv_none();
    end_v = nxv_none();
    step_v = nxv_none();
    int has_start = c.nargs > 0 || nxt_kwarg(&c, "start", &start_v);
    if (has_start) {
      if (c.nargs > 0) (void)nxt_opt_at(&c, 0, "start", &start_v);
      if (!nxt_opt_at(&c, 1, "end", &end_v)) nxt_fail("arange() missing required argument: 'end'");
      if (!nxt_opt_at(&c, 2, "step", &step_v)) step_v = nxv_none();
    } else {
      if (!nxt_kwarg(&c, "end", &end_v)) nxt_fail("arange() missing required argument: 'end'");
      start_v = nxv_from_i64(0);
      if (!nxt_opt_at(&c, 1, "step", &step_v)) step_v = nxv_none();
    }
    double start = nxt_as_f64(start_v, "start");
    double end = nxt_as_f64(end_v, "end");
    NxV stepv = nxv_none();
    int has_step = 0;
    if (step_v.kind != VK_NONE) { stepv = step_v; has_step = 1; }
    else if (nxt_kwarg(&c, "step", &stepv)) has_step = 1;
    double step = 1.0;
    if (has_step) step = nxt_as_f64(stepv, "step");
    int any_float = start_v.kind == VK_FLOAT || end_v.kind == VK_FLOAT || (has_step && stepv.kind == VK_FLOAT);
    int dt = nxt_kw_dtype(&c, any_float ? NXT_F32 : NXT_I64);
    return nxv_from_tensor(nxt_arange(start, end, step, dt));
  }
  if (strcmp(name, "eye") == 0) {
    NxV nv = nxt_fneed(&c, 0, "n", "eye");
    int64_t n = nxt_as_usize(nv, "n");
    int64_t m = 0;
    int has_m = 0;
    NxV mv;
    if (nxt_fopt(&c, 1, "m", &mv) && mv.kind != VK_NONE) { m = nxt_as_usize(mv, "m"); has_m = 1; }
    int dt = nxt_kw_dtype(&c, NXT_F32);
    return nxv_from_tensor(nxt_eye(n, m, has_m, dt));
  }
  if (strcmp(name, "manual_seed") == 0 || strcmp(name, "set_default_seed") == 0) {
    NxV sv = nxt_fneed(&c, 0, "seed", name);
    nxt_default_seed = (uint64_t)nxt_as_usize(sv, "seed");
    return nxv_none();
  }
  if (strcmp(name, "default_seed") == 0) return nxv_from_i64((int64_t)nxt_default_seed);

  /* ---- elementwise binary ---- */
  if (strcmp(name, "add") == 0 || strcmp(name, "sub") == 0 || strcmp(name, "mul") == 0 ||
      strcmp(name, "div") == 0 || strcmp(name, "pow") == 0 || strcmp(name, "maximum") == 0 || strcmp(name, "minimum") == 0) {
    NxV a = nxt_fneed(&c, 0, "a", name);
    NxV b = nxt_fneed(&c, 1, "b", name);
    int op = strcmp(name, "add") == 0 ? 0 : strcmp(name, "sub") == 0 ? 1 : strcmp(name, "mul") == 0 ? 2 :
             strcmp(name, "div") == 0 ? 3 : strcmp(name, "pow") == 0 ? 4 : strcmp(name, "maximum") == 0 ? 5 : 6;
    return nxt_binary_values(op, a, b);
  }
  if (strcmp(name, "matmul") == 0) {
    NxV a = nxt_fneed(&c, 0, "a", "matmul");
    NxV b = nxt_fneed(&c, 1, "b", "matmul");
    return nxv_from_tensor(nxt_matmul_values(a, b));
  }
  if (strcmp(name, "dot") == 0) {
    NxV a = nxt_fneed(&c, 0, "a", "dot");
    NxV b = nxt_fneed(&c, 1, "b", "dot");
    NxTensor* ta = nxt_require_tensor_like(a, "a");
    NxTensor* tb = nxt_require_tensor_like(b, "b");
    return nxv_from_tensor(nxt_dot(ta, tb));
  }

  /* ---- elementwise unary / activations ---- */
  if (strcmp(name, "neg") == 0 || strcmp(name, "abs") == 0 || strcmp(name, "sqrt") == 0 ||
      strcmp(name, "exp") == 0 || strcmp(name, "log") == 0 || strcmp(name, "relu") == 0 ||
      strcmp(name, "sigmoid") == 0 || strcmp(name, "tanh") == 0 || strcmp(name, "silu") == 0) {
    NxV xv = nxt_arg0(&c, name);
    NxTensor* t = nxt_require_tensor_like(xv, name);
    if (strcmp(name, "neg") == 0) return nxv_from_tensor(nxt_neg(t));
    if (strcmp(name, "abs") == 0) return nxv_from_tensor(nxt_abs_t(t));
    if (strcmp(name, "sqrt") == 0) return nxv_from_tensor(nxt_sqrt_t(t));
    if (strcmp(name, "exp") == 0) return nxv_from_tensor(nxt_exp_t(t));
    if (strcmp(name, "log") == 0) return nxv_from_tensor(nxt_log_t(t));
    if (strcmp(name, "relu") == 0) return nxv_from_tensor(nxt_relu(t));
    if (strcmp(name, "sigmoid") == 0) return nxv_from_tensor(nxt_float_unary(t, 0, 0.0));
    if (strcmp(name, "tanh") == 0) return nxv_from_tensor(nxt_float_unary(t, 1, 0.0));
    return nxv_from_tensor(nxt_float_unary(t, 3, 0.0));
  }
  if (strcmp(name, "leaky_relu") == 0) {
    NxV xv = nxt_arg0(&c, "leaky_relu");
    double slope = 0.01;
    NxV sv;
    if (nxt_fopt(&c, 1, "negative_slope", &sv)) slope = nxt_as_f64(sv, "negative_slope");
    NxTensor* t = nxt_require_tensor_like(xv, "leaky_relu");
    return nxv_from_tensor(nxt_float_unary(t, 2, slope));
  }
  if (strcmp(name, "gelu") == 0) {
    NxV xv = nxt_arg0(&c, "gelu");
    int tanh_mode = 0;
    NxV av;
    if (nxt_fopt(&c, 1, "approximate", &av)) {
      if (av.kind == VK_NONE) tanh_mode = 0;
      else if (av.kind == VK_BOOL) tanh_mode = av.u.b != 0;
      else if (av.kind == VK_STR) {
        int64_t sl = 0;
        const char* sd = nxt_as_str(av, "approximate", &sl);
        tanh_mode = (sl == 4 && memcmp(sd, "tanh", 4) == 0);
      } else {
        tanh_mode = nxt_as_bool(av, "approximate");
      }
    }
    NxTensor* t = nxt_require_tensor_like(xv, "gelu");
    return nxv_from_tensor(nxt_float_unary(t, tanh_mode ? 5 : 4, 0.0));
  }

  /* ---- method-backed functions ---- */
  if (strcmp(name, "softmax") == 0 || strcmp(name, "log_softmax") == 0 || strcmp(name, "clamp") == 0 ||
      strcmp(name, "argmax") == 0 || strcmp(name, "argmin") == 0 || strcmp(name, "reshape") == 0 ||
      strcmp(name, "flatten") == 0 || strcmp(name, "squeeze") == 0 || strcmp(name, "broadcast_to") == 0 ||
      strcmp(name, "slice") == 0 || strcmp(name, "narrow") == 0 || strcmp(name, "select") == 0 ||
      strcmp(name, "split") == 0 || strcmp(name, "contiguous") == 0 || strcmp(name, "clone") == 0 ||
      strcmp(name, "sum") == 0 || strcmp(name, "mean") == 0 || strcmp(name, "max") == 0 || strcmp(name, "min") == 0) {
    return nxt_fn_via_method(name, &c);
  }
  if (strcmp(name, "cast") == 0) return nxt_fn_cast(&c);
  if (strcmp(name, "transpose") == 0) return nxt_fn_transpose(&c);
  if (strcmp(name, "permute") == 0) return nxt_fn_permute(&c);
  if (strcmp(name, "unsqueeze") == 0) return nxt_fn_unsqueeze(&c);
  if (strcmp(name, "t") == 0) return nxt_fn_t(&c);
  if (strcmp(name, "to_device") == 0) {
    NxV xv = nxt_arg0(&c, "to_device");
    NxTensor* x = nxt_recv_arg(xv);
    NxV d = nxt_fneed(&c, 1, "device", "to_device");
    (void)nxt_device_parse(d);
    return nxv_from_tensor(x);
  }
  if (strcmp(name, "concat") == 0 || strcmp(name, "cat") == 0 || strcmp(name, "stack") == 0) {
    return nxt_concat_stack_impl(name, &c);
  }

  /* ---- neural-network functions ---- */
  if (strcmp(name, "embedding") == 0) {
    NxV wv = nxt_fneed(&c, 0, "weight", "embedding");
    NxV iv = nxt_fneed(&c, 1, "indices", "embedding");
    NxTensor* ids = nxt_value_to_ids(iv);
    NxTensor* w = nxt_require_tensor_like(wv, "weight");
    return nxv_from_tensor(nxt_embedding(w, ids));
  }
  if (strcmp(name, "layer_norm") == 0) {
    NxV xv = nxt_fneed(&c, 0, "input", "layer_norm");
    NxV nsv = nxt_fneed(&c, 1, "normalized_shape", "layer_norm");
    int64_t ns[NXT_MAX_DIMS];
    int ns_len = 0;
    nxt_as_shape(nsv, "normalized_shape", ns, &ns_len);
    double eps = 1e-5;
    NxV ev;
    if (nxt_fopt(&c, 4, "eps", &ev) && ev.kind != VK_NONE) eps = nxt_as_f64(ev, "eps");
    NxV wv, bv;
    int has_w = nxt_fopt(&c, 2, "weight", &wv) && wv.kind != VK_NONE;
    int has_b = nxt_fopt(&c, 3, "bias", &bv) && bv.kind != VK_NONE;
    NxTensor* x = nxt_require_tensor_like(xv, "input");
    NxTensor* w = has_w ? nxt_require_tensor_like(wv, "weight") : NULL;
    NxTensor* b = has_b ? nxt_require_tensor_like(bv, "bias") : NULL;
    return nxv_from_tensor(nxt_layer_norm(x, ns, ns_len, w, b, eps));
  }
  if (strcmp(name, "rms_norm") == 0) {
    NxV xv = nxt_fneed(&c, 0, "input", "rms_norm");
    NxV nsv = nxt_fneed(&c, 1, "normalized_shape", "rms_norm");
    int64_t ns[NXT_MAX_DIMS];
    int ns_len = 0;
    nxt_as_shape(nsv, "normalized_shape", ns, &ns_len);
    double eps = 1e-5;
    NxV ev;
    if (nxt_fopt(&c, 3, "eps", &ev) && ev.kind != VK_NONE) eps = nxt_as_f64(ev, "eps");
    NxV wv;
    int has_w = nxt_fopt(&c, 2, "weight", &wv) && wv.kind != VK_NONE;
    NxTensor* x = nxt_require_tensor_like(xv, "input");
    NxTensor* w = has_w ? nxt_require_tensor_like(wv, "weight") : NULL;
    return nxv_from_tensor(nxt_rms_norm(x, ns, ns_len, w, eps));
  }
  if (strcmp(name, "batch_norm") == 0) {
    NxV xv = nxt_fneed(&c, 0, "input", "batch_norm");
    NxV wv, bv, rmv, rvv, tv, mv, ev;
    int has_w = nxt_fopt(&c, 1, "weight", &wv) && wv.kind != VK_NONE;
    int has_b = nxt_fopt(&c, 2, "bias", &bv) && bv.kind != VK_NONE;
    int has_rm = nxt_fopt(&c, 3, "running_mean", &rmv) && rmv.kind != VK_NONE;
    int has_rv = nxt_fopt(&c, 4, "running_var", &rvv) && rvv.kind != VK_NONE;
    int training = 0;
    if (nxt_fopt(&c, 5, "training", &tv) && tv.kind != VK_NONE) training = nxt_as_bool(tv, "training");
    double momentum = 0.1;
    if (nxt_fopt(&c, 6, "momentum", &mv) && mv.kind != VK_NONE) momentum = nxt_as_f64(mv, "momentum");
    double eps = 1e-5;
    if (nxt_fopt(&c, 7, "eps", &ev) && ev.kind != VK_NONE) eps = nxt_as_f64(ev, "eps");
    NxTensor* rm = has_rm ? nxt_require_tensor_like(rmv, "running_mean") : NULL;
    NxTensor* rv = has_rv ? nxt_require_tensor_like(rvv, "running_var") : NULL;
    NxTensor* x = nxt_require_tensor_like(xv, "input");
    NxTensor* w = has_w ? nxt_require_tensor_like(wv, "weight") : NULL;
    NxTensor* b = has_b ? nxt_require_tensor_like(bv, "bias") : NULL;
    (void)momentum;
    return nxv_from_tensor(nxt_batch_norm(x, w, b, rm, rv, training, eps));
  }
  if (strcmp(name, "conv2d") == 0) {
    NxV xv = nxt_fneed(&c, 0, "input", "conv2d");
    NxV wv = nxt_fneed(&c, 1, "weight", "conv2d");
    NxV bv;
    int has_b = nxt_fopt(&c, 2, "bias", &bv) && bv.kind != VK_NONE;
    int64_t sh, sw, ph, pw, dh, dw;
    nxt_opt_pair(&c, 3, "stride", 1, 1, &sh, &sw);
    nxt_opt_pair(&c, 4, "padding", 0, 0, &ph, &pw);
    nxt_opt_pair(&c, 5, "dilation", 1, 1, &dh, &dw);
    int64_t groups = 1;
    NxV gv;
    if (nxt_fopt(&c, 6, "groups", &gv) && gv.kind != VK_NONE) groups = nxt_as_usize(gv, "groups");
    NxTensor* x = nxt_require_tensor_like(xv, "input");
    NxTensor* w = nxt_require_tensor_like(wv, "weight");
    NxTensor* b = has_b ? nxt_require_tensor_like(bv, "bias") : NULL;
    return nxv_from_tensor(nxt_conv2d(x, w, b, sh, sw, ph, pw, dh, dw, groups));
  }
  if (strcmp(name, "pool2d") == 0) {
    NxV xv = nxt_fneed(&c, 0, "input", "pool2d");
    NxV kv = nxt_fneed(&c, 1, "kernel_size", "pool2d");
    int64_t kh, kw, sh, sw, ph, pw;
    nxt_as_pair(kv, "kernel_size", &kh, &kw);
    nxt_opt_pair(&c, 2, "stride", kh, kw, &sh, &sw);
    nxt_opt_pair(&c, 3, "padding", 0, 0, &ph, &pw);
    int is_max = 1;
    NxV mv;
    if (nxt_kwarg(&c, "mode", &mv) || nxt_kwarg(&c, "type", &mv)) {
      if (mv.kind == VK_STR) {
        char* s = (char*)nxt_as_cstr(mv, "mode");
        for (char* p = s; *p; p++) if (*p >= 'A' && *p <= 'Z') *p = (char)(*p - 'A' + 'a');
        if (strcmp(s, "avg") == 0 || strcmp(s, "average") == 0) is_max = 0;
        else if (strcmp(s, "max") == 0) is_max = 1;
        else nxt_fail("pool2d mode must be 'max' or 'avg', got '%s'", s);
      } else {
        is_max = nxt_as_bool(mv, "is_max");
      }
    } else if (nxt_kwarg(&c, "is_max", &mv)) {
      is_max = nxt_as_bool(mv, "is_max");
    }
    NxTensor* x = nxt_require_tensor_like(xv, "input");
    return nxv_from_tensor(nxt_pool2d(x, kh, kw, sh, sw, ph, pw, is_max));
  }
  if (strcmp(name, "dropout") == 0) {
    NxV xv = nxt_arg0(&c, "dropout");
    double p = 0.5;
    NxV pv;
    if (nxt_fopt(&c, 1, "p", &pv) && pv.kind != VK_NONE) p = nxt_as_f64(pv, "p");
    int training = 1;
    NxV tv;
    if (nxt_fopt(&c, 2, "training", &tv) && tv.kind != VK_NONE) training = nxt_as_bool(tv, "training");
    uint64_t seed = nxt_opt_seed(&c, 3, "seed");
    NxTensor* t = nxt_require_tensor_like(xv, "dropout");
    if (!nxt_dtype_is_float(t->dtype)) nxt_fail("dropout requires a floating-point tensor");
    if (!(p >= 0.0 && p < 1.0)) {
      char tmp[512];
      nxt_fmt_rust_display_buf(tmp, p);
      nxt_fail("dropout probability must be in [0, 1), got %s", tmp);
    }
    if (!training || p == 0.0) return nxv_from_tensor(t);
    return nxv_from_tensor(nxt_dropout(t, p, training, seed));
  }

  /* ---- comparisons ---- */
  if (strcmp(name, "equal") == 0 || strcmp(name, "ne") == 0 || strcmp(name, "lt") == 0 ||
      strcmp(name, "le") == 0 || strcmp(name, "gt") == 0 || strcmp(name, "ge") == 0) {
    NxV a = nxt_fneed(&c, 0, "a", name);
    NxV b = nxt_fneed(&c, 1, "b", name);
    int kind = strcmp(name, "equal") == 0 ? 0 : strcmp(name, "ne") == 0 ? 1 : strcmp(name, "lt") == 0 ? 2 :
               strcmp(name, "le") == 0 ? 3 : strcmp(name, "gt") == 0 ? 4 : 5;
    return nxv_from_tensor(nxt_compare_values(kind, a, b));
  }
  if (strcmp(name, "allclose") == 0) {
    NxTensor* a = nxt_require_tensor_like(nxt_fneed(&c, 0, "a", "allclose"), "a");
    NxTensor* b = nxt_require_tensor_like(nxt_fneed(&c, 1, "b", "allclose"), "b");
    double rtol = 1e-5, atol = 1e-8;
    NxV rv;
    if (nxt_fopt(&c, 2, "rtol", &rv)) rtol = nxt_as_f64(rv, "rtol");
    if (nxt_fopt(&c, 3, "atol", &rv)) atol = nxt_as_f64(rv, "atol");
    int ok = 0;
    double me = 0.0;
    nxt_allclose(a, b, rtol, atol, &ok, &me);
    return nxv_from_bool(ok);
  }
  if (strcmp(name, "max_abs_diff") == 0) {
    NxTensor* a = nxt_require_tensor_like(nxt_fneed(&c, 0, "a", "max_abs_diff"), "a");
    NxTensor* b = nxt_require_tensor_like(nxt_fneed(&c, 1, "b", "max_abs_diff"), "b");
    return nxv_from_f64(nxt_max_abs_diff(a, b));
  }
  if (strcmp(name, "dot_flat") == 0) {
    NxTensor* a = nxt_require_tensor_like(nxt_fneed(&c, 0, "a", "dot_flat"), "a");
    NxTensor* b = nxt_require_tensor_like(nxt_fneed(&c, 1, "b", "dot_flat"), "b");
    return nxv_from_f64(nxt_dot_flat(a, b));
  }

  /* ---- hardware / diagnostics (AOT native runtime is CPU-only) ---- */
  if (strcmp(name, "cuda_available") == 0 || strcmp(name, "gpu_available") == 0) return nxv_from_bool(0);
  if (strcmp(name, "cuda_info") == 0) return nxt_cuda_info_dict();
  if (strcmp(name, "gpu_info") == 0) return nxt_gpu_info_dict();
  if (strcmp(name, "gpu_self_test") == 0) return nxt_gpu_self_test_dict();
  if (strcmp(name, "cpu_info") == 0) return nxt_cpu_info_dict();
  if (strcmp(name, "device_info") == 0) return nxt_device_info_dict();
  if (strcmp(name, "memory_stats") == 0) return nxt_memory_stats_dict();
  if (strcmp(name, "reset_memory_stats") == 0) return nxv_none();
  if (strcmp(name, "dtypes") == 0) return nxt_dtypes_list();
  if (strcmp(name, "devices") == 0) {
    static const char* const only[1] = {"cpu"};
    return nxt_str_list(only, 1);
  }

  /* ---- autograd controls: not available in AOT-compiled code ---- */
  if (strcmp(name, "no_grad") == 0 || strcmp(name, "is_grad_enabled") == 0 ||
      strcmp(name, "autograd_nll_loss") == 0 || strcmp(name, "autograd_cross_entropy") == 0 ||
      strcmp(name, "nll_loss") == 0 || strcmp(name, "cross_entropy") == 0) {
    nxt_fail("%s() is not supported in AOT-compiled nyx_ai code (autograd is interpreter-only)", name);
  }

  nxt_fail("nyx_ai has no function '%s'", name);
  return nxv_none();
}


/* RUNTIME_END */
