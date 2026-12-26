#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    const long long n = 150000;
    long long a = 12345, b = 6789, acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        acc = acc + (a * 3 + b) / 7 - (a % 13);
        a = (a + 17) % 100000;
        b = (b * 31 + 7) % 100000;
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", acc);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
