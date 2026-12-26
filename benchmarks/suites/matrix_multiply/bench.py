import time
n = 24
a = []
for i in range(n):
    row = []
    for j in range(n):
        row.append((i * 7 + j * 3) % 11)
    a.append(row)
b = []
for i in range(n):
    row = []
    for j in range(n):
        row.append((i * 5 + j * 2) % 13)
    b.append(row)
t0 = time.perf_counter_ns()
total = 0
for i in range(n):
    for j in range(n):
        s = 0
        for k in range(n):
            s = s + a[i][k] * b[k][j]
        total = (total + s) % 1000003
t1 = time.perf_counter_ns()
print("CHECKSUM", total)
print("ELAPSED_NS", t1 - t0)
