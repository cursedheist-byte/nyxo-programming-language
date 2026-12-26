#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cmath>
static inline long long ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

#include <string>
#include <vector>
int main() {
    const long long n = 8000;
    std::vector<std::string> parts;
    parts.reserve(n);
    for (long long i = 0; i < n; ++i) parts.push_back("item-" + std::to_string(i));
    auto t0 = std::chrono::steady_clock::now();
    std::string text;
    for (long long i = 0; i < n; ++i) {
        if (i) text += ',';
        text += parts[i];
    }
    long long sevens = 0;
    for (char c : text) if (c == '7') ++sevens;
    std::vector<std::string> rebuilt;
    std::size_t start = 0;
    while (true) {
        std::size_t pos = text.find(',', start);
        if (pos == std::string::npos) { rebuilt.push_back(text.substr(start)); break; }
        rebuilt.push_back(text.substr(start, pos - start));
        start = pos + 1;
    }
    long long lensum = 0;
    for (const auto& p : rebuilt) lensum += (long long)p.size();
    long long ns = ns_since(t0);
    long long checksum = (long long)text.size() * 1000000 + sevens * 1000 + lensum % 1000;
    std::printf("CHECKSUM %lld\n", checksum);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
