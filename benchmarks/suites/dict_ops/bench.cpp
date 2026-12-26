#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

#include <unordered_map>
int main() {
    const long long n = 2500;
    std::unordered_map<long long, long long> d;
    d.reserve(n * 2);
    for (long long i = 0; i < n; ++i) d[(i * 3) % 100003] = i;
    auto t0 = std::chrono::steady_clock::now();
    long long s = 0;
    for (long long i = 0; i < n; ++i) s = s + d[(i * 3) % 100003];
    for (long long i = 0; i < n; i += 2) d.erase((i * 3) % 100003);
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", s * 1000 + (long long)d.size());
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
