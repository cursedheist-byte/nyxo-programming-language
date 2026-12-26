import time
n = 2500
d = {}
for i in range(n):
    d[(i * 3) % 100003] = i
t0 = time.perf_counter_ns()
s = 0
for i in range(n):
    s = s + d[(i * 3) % 100003]
for i in range(0, n, 2):
    del d[(i * 3) % 100003]
t1 = time.perf_counter_ns()
print("CHECKSUM", s * 1000 + len(d))
print("ELAPSED_NS", t1 - t0)
