import time
n = 200000
total = 0
t0 = time.perf_counter_ns()
for i in range(n):
    r = i % 5
    if r == 0:
        total = total + 1
    elif r == 1:
        total = total + 2
    elif r == 2:
        total = total - 1
    elif r == 3:
        total = total + 3
    else:
        total = total - 2
t1 = time.perf_counter_ns()
print("CHECKSUM", total)
print("ELAPSED_NS", t1 - t0)
