import os
import time
path = "bench_file_io_tmp.dat"
lines = 20000
parts = []
for i in range(lines):
    parts.append("line " + str(i) + " value " + str(i * 7))
data = "\n".join(parts)
t0 = time.perf_counter_ns()
with open(path, "w", newline="\n") as f:
    f.write(data)
with open(path, "r", newline="\n") as f:
    content = f.read()
after = content.split("\n")
os.remove(path)
t1 = time.perf_counter_ns()
print("CHECKSUM", len(content) * 100 + len(after))
print("ELAPSED_NS", t1 - t0)
