#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

// Fixed 256-bit unsigned integer, arithmetic performed modulo 2^200.
struct U256 { unsigned long long w[4]; };
static inline U256 mask200(U256 a) { a.w[3] &= 0xFFULL; return a; }
static U256 mul256(U256 a, U256 b) {
    U256 r{{0, 0, 0, 0}};
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; i + j < 4; ++j) {
            unsigned __int128 cur = (unsigned __int128)a.w[i] * b.w[j] + r.w[i + j] + carry;
            r.w[i + j] = (unsigned long long)cur;
            carry = cur >> 64;
        }
    }
    return r;
}
static U256 mul3add(U256 a, unsigned long long add) {
    U256 r;
    unsigned __int128 carry = add;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 cur = (unsigned __int128)a.w[i] * 3 + carry;
        r.w[i] = (unsigned long long)cur;
        carry = cur >> 64;
    }
    return r;
}
static U256 addsmall(U256 a, unsigned long long add) {
    U256 r = a;
    unsigned __int128 carry = add;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 cur = (unsigned __int128)r.w[i] + carry;
        r.w[i] = (unsigned long long)cur;
        carry = cur >> 64;
    }
    return r;
}
static void print_u256(U256 a) {
    unsigned int chunks[8];
    int count = 0;
    do {
        unsigned __int128 rem = 0;
        for (int i = 3; i >= 0; --i) {
            unsigned __int128 cur = (rem << 64) | a.w[i];
            a.w[i] = (unsigned long long)(cur / 1000000000ULL);
            rem = cur % 1000000000ULL;
        }
        chunks[count++] = (unsigned int)rem;
    } while (a.w[0] | a.w[1] | a.w[2] | a.w[3]);
    std::printf("%u", chunks[count - 1]);
    for (int i = count - 2; i >= 0; --i) std::printf("%09u", chunks[i]);
}

int main() {
    const long long n = 40000;
    U256 x{{12345678901234567890ULL, 0, 0, 0x80ULL}};
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        x = mask200(mul3add(x, 7));
        x = mask200(addsmall(mul256(x, x), (unsigned long long)i));
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM ");
    print_u256(x);
    std::printf("\nELAPSED_NS %lld\n", ns);
    return 0;
}
