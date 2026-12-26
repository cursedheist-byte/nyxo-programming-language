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
    const long long n = 24;
    std::vector<std::vector<long long>> a(n, std::vector<long long>(n));
    std::vector<std::vector<long long>> b(n, std::vector<long long>(n));
    for (long long i = 0; i < n; ++i)
        for (long long j = 0; j < n; ++j) {
            a[i][j] = (i * 7 + j * 3) % 11;
            b[i][j] = (i * 5 + j * 2) % 13;
        }
    auto t0 = std::chrono::steady_clock::now();
    long long total = 0;
    for (long long i = 0; i < n; ++i) {
        for (long long j = 0; j < n; ++j) {
            long long s = 0;
            for (long long k = 0; k < n; ++k) {
                s = s + a[i][k] * b[k][j];
            }
            total = (total + s) % 1000003;
        }
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", total);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
