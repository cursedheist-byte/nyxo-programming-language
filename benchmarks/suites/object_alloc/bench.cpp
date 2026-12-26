#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

struct Point {
    long long x, y;
    Point(long long x_, long long y_) : x(x_), y(y_) {}
    long long norm() const { return x * 3 + y * 2; }
};
int main() {
    const long long n = 15000;
    long long total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < n; ++i) {
        Point* p = new Point(i % 100, i % 57);
        p->x = p->x + 1;
        total = total + p->norm();
        delete p;
    }
    long long ns = ns_since(t0);
    std::printf("CHECKSUM %lld\n", total);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
