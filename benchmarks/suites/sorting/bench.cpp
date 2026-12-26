#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

#include <vector>
#include <algorithm>
int main() {
    const long long n = 6000;
    std::vector<long long> xs;
    xs.reserve(n);
    long long x = 123456789;
    for (long long i = 0; i < n; ++i) {
        x = (x * 1103515245LL + 12345) % 2147483648LL;
        xs.push_back(x);
    }
    auto t0 = std::chrono::steady_clock::now();
    std::sort(xs.begin(), xs.end());
    long long s = 0;
    for (long long i = 0; i < n; ++i) {
        s = (s + xs[i] * (i % 17 + 1)) % 1000000007LL;
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", s);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
