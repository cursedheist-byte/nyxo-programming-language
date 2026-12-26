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
    const long long limit = 30000;
    std::vector<long long> sieve(limit + 1, 1);
    sieve[0] = 0;
    sieve[1] = 0;
    auto t0 = std::chrono::steady_clock::now();
    long long p = 2;
    while (p * p <= limit) {
        if (sieve[p] == 1) {
            long long j = p * p;
            while (j <= limit) {
                sieve[j] = 0;
                j = j + p;
            }
        }
        p = p + 1;
    }
    long long count = 0, last = 0;
    for (long long i = 2; i <= limit; ++i) {
        if (sieve[i] == 1) {
            count = count + 1;
            last = i;
        }
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", count * 100000 + last);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
