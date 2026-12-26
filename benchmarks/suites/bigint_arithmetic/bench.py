import time
n = 40000
MASK = (1 << 200) - 1
x = (1 << 199) + 12345678901234567890
t0 = time.perf_counter_ns()
for i in range(n):
    x = (x * 3 + 7) & MASK
    x = (x * x + i) & MASK
t1 = time.perf_counter_ns()
print("CHECKSUM", x)
print("ELAPSED_NS", t1 - t0)
