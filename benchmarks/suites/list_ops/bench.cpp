#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

#include <vector>
int main() {
    const long long n = 100000;
    std::vector<long long> xs;
    xs.reserve(n);
    for (long long i = 0; i < n; ++i) xs.push_back(i % 97);
    auto t0 = std::chrono::steady_clock::now();
    long long s = 0;
    for (long long i = 0; i < n; ++i) {
        s = s + xs[i];
        xs[i] = (xs[i] + 1) % 97;
    }
    for (long long i = 0; i < n; ++i) {
        s = s + xs[n - 1 - i];
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", s);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
