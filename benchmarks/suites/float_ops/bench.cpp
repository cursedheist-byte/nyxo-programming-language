#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    const long long n = 300000;
    double s = 0.0, x = 1.0;
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        s = s + 1.0 / (x + (double)i);
        x = x + 0.5;
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", (long long)(s * 1000000.0));
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
