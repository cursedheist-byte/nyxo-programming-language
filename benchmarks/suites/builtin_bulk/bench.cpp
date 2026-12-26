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
#include <numeric>
int main() {
    const long long n = 8000;
    std::vector<long long> xs;
    xs.reserve(n);
    for (long long i = 0; i < n; ++i) xs.push_back(i % 1000);
    auto t0 = std::chrono::steady_clock::now();
    long long s = 0;
    long long mn = xs[0], mx = xs[0];
    for (long long v : xs) { s += v; if (v < mn) mn = v; if (v > mx) mx = v; }
    long long l = (long long)xs.size();
    std::vector<long long> ys = xs;
    std::sort(ys.begin(), ys.end());
    long long ns = ns_since(t0);
    long long checksum = s * 1000 + mn * 100 + mx * 10 + l + ys[0] + ys[n - 1];
    std::printf("CHECKSUM %lld\n", checksum);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
