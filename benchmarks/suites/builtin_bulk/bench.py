import time
n = 8000
xs = [i % 1000 for i in range(n)]
t0 = time.perf_counter_ns()
s = sum(xs)
mn = min(xs)
mx = max(xs)
l = len(xs)
ys = sorted(xs)
t1 = time.perf_counter_ns()
print("CHECKSUM", s * 1000 + mn * 100 + mx * 10 + l + ys[0] + ys[n - 1])
print("ELAPSED_NS", t1 - t0)
