#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    long long total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < 600; ++i) {
        for (long long j = 0; j < 600; ++j) {
            total = total + (i + j) % 13;
        }
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", total);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
