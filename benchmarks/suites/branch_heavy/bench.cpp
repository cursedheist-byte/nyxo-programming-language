#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    const long long n = 200000;
    long long total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        long long r = i % 5;
        if (r == 0) total = total + 1;
        else if (r == 1) total = total + 2;
        else if (r == 2) total = total - 1;
        else if (r == 3) total = total + 3;
        else total = total - 2;
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", total);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
