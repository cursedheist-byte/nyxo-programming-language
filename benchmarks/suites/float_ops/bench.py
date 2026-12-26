import time
n = 300000
s = 0.0
x = 1.0
t0 = time.perf_counter_ns()
for i in range(n):
    s = s + 1.0 / (x + i)
    x = x + 0.5
t1 = time.perf_counter_ns()
print("CHECKSUM", int(s * 1000000.0))
print("ELAPSED_NS", t1 - t0)
