#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

struct Counter {
    long long value = 0;
    __attribute__((noinline)) void bump(long long delta) { value = value + delta; }
};
int main() {
    const long long n = 50000;
    auto t0 = std::chrono::steady_clock::now();
    Counter c;
    for (long long i = 0; i < n; ++i) c.bump(1);
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", c.value);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
