import time
def mix(a, b, c):
    return a + b * 3 - c

n = 150000
total = 0
t0 = time.perf_counter_ns()
for i in range(n):
    total = mix(total % 1000, i % 97, 5)
t1 = time.perf_counter_ns()
print("CHECKSUM", total)
print("ELAPSED_NS", t1 - t0)
