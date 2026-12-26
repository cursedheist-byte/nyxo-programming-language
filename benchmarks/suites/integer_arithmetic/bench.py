import time
n = 150000
a = 12345
b = 6789
acc = 0
t0 = time.perf_counter_ns()
for i in range(n):
    acc = acc + (a * 3 + b) // 7 - (a % 13)
    a = (a + 17) % 100000
    b = (b * 31 + 7) % 100000
t1 = time.perf_counter_ns()
print("CHECKSUM", acc)
print("ELAPSED_NS", t1 - t0)
