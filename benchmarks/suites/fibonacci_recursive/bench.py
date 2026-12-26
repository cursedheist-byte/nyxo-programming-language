import time
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

t0 = time.perf_counter_ns()
r = fib(24)
t1 = time.perf_counter_ns()
print("CHECKSUM", r)
print("ELAPSED_NS", t1 - t0)
