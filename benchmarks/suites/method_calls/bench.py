import time
class Counter:
    def __init__(self):
        self.value = 0
    def bump(self, delta):
        self.value = self.value + delta

n = 50000
t0 = time.perf_counter_ns()
c = Counter()
for i in range(n):
    c.bump(1)
t1 = time.perf_counter_ns()
print("CHECKSUM", c.value)
print("ELAPSED_NS", t1 - t0)
