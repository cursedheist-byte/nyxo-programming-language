import time
n = 100000
xs = []
for i in range(n):
    xs.append(i % 97)
t0 = time.perf_counter_ns()
s = 0
for i in range(n):
    s = s + xs[i]
    xs[i] = (xs[i] + 1) % 97
for i in range(n):
    s = s + xs[n - 1 - i]
t1 = time.perf_counter_ns()
print("CHECKSUM", s)
print("ELAPSED_NS", t1 - t0)
