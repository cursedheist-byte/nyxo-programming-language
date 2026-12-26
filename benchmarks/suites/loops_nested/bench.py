import time
total = 0
t0 = time.perf_counter_ns()
for i in range(600):
    for j in range(600):
        total = total + (i + j) % 13
t1 = time.perf_counter_ns()
print("CHECKSUM", total)
print("ELAPSED_NS", t1 - t0)
