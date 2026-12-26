#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

#include <unordered_set>
int main() {
    const long long n = 2500;
    std::unordered_set<long long> s;
    s.reserve(n * 2);
    for (long long i = 0; i < n; ++i) s.insert((i * 37) % 50021);
    auto t0 = std::chrono::steady_clock::now();
    long long hits = 0;
    for (long long i = 0; i < 3000; ++i) {
        if (s.find((i * 53) % 50021) != s.end()) hits = hits + 1;
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", hits * 100000 + (long long)s.size());
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
