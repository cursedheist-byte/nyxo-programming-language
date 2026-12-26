#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

__attribute__((noinline)) long long mix(long long a, long long b, long long c) {
    return a + b * 3 - c;
}
int main() {
    const long long n = 150000;
    long long total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        total = mix(total % 1000, i % 97, 5);
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", total);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
