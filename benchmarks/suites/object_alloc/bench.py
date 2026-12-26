import time
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def norm(self):
        return self.x * 3 + self.y * 2

n = 15000
total = 0
t0 = time.perf_counter_ns()
for i in range(n):
    p = Point(i % 100, i % 57)
    p.x = p.x + 1
    total = total + p.norm()
t1 = time.perf_counter_ns()
print("CHECKSUM", total)
print("ELAPSED_NS", t1 - t0)
