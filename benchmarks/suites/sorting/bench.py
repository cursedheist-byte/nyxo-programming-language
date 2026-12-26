import time
n = 6000
xs = []
x = 123456789
for i in range(n):
    x = (x * 1103515245 + 12345) % 2147483648
    xs.append(x)
t0 = time.perf_counter_ns()
xs.sort()
s = 0
for i in range(n):
    s = (s + xs[i] * (i % 17 + 1)) % 1000000007
t1 = time.perf_counter_ns()
print("CHECKSUM", s)
print("ELAPSED_NS", t1 - t0)
