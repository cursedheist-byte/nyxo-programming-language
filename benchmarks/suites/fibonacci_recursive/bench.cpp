#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

long long fib(long long n) {
    if (n < 2) return n;
    return fib(n - 1) + fib(n - 2);
}
int main() {
    auto t0 = std::chrono::steady_clock::now();
    long long r = fib(24);
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", r);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
