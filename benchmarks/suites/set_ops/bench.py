import time
n = 2500
s = set()
for i in range(n):
    s.add((i * 37) % 50021)
t0 = time.perf_counter_ns()
hits = 0
for i in range(3000):
    if ((i * 53) % 50021) in s:
        hits = hits + 1
t1 = time.perf_counter_ns()
print("CHECKSUM", hits * 100000 + len(s))
print("ELAPSED_NS", t1 - t0)
