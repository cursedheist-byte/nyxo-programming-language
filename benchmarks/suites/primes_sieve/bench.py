import time
limit = 30000
sieve = [1] * (limit + 1)
sieve[0] = 0
sieve[1] = 0
t0 = time.perf_counter_ns()
p = 2
while p * p <= limit:
    if sieve[p] == 1:
        j = p * p
        while j <= limit:
            sieve[j] = 0
            j = j + p
    p = p + 1
count = 0
last = 0
for i in range(2, limit + 1):
    if sieve[i] == 1:
        count = count + 1
        last = i
t1 = time.perf_counter_ns()
print("CHECKSUM", count * 100000 + last)
print("ELAPSED_NS", t1 - t0)
