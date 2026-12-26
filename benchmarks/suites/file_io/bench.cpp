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
#include <cstdio>
int main() {
    const char* path = "bench_file_io_tmp.dat";
    const long long lines = 20000;
    std::string data;
    data.reserve(lines * 24);
    for (long long i = 0; i < lines; ++i) {
        if (i) data += '\n';
        data += "line " + std::to_string(i) + " value " + std::to_string(i * 7);
    }
    auto t0 = std::chrono::steady_clock::now();
    {
        FILE* f = std::fopen(path, "wb");
        std::fwrite(data.data(), 1, data.size(), f);
        std::fclose(f);
    }
    std::string content;
    {
        FILE* f = std::fopen(path, "rb");
        std::fseek(f, 0, SEEK_END);
        long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        content.resize((std::size_t)size);
        if (size > 0) {
            size_t got = std::fread(&content[0], 1, (std::size_t)size, f);
            (void)got;
        }
        std::fclose(f);
    }
    long long after = 1;
    for (char ch : content) if (ch == '\n') ++after;
    std::remove(path);
    long long ns = ns_since(t0);
    long long checksum = (long long)content.size() * 100 + after;
    std::printf("CHECKSUM %lld\n", checksum);
    std::printf("ELAPSED_NS %lld\n", ns);
    return 0;
}
