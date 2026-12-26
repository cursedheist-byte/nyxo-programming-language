import time
n = 8000
parts = []
for i in range(n):
    parts.append("item-" + str(i))
t0 = time.perf_counter_ns()
text = ",".join(parts)
sevens = 0
for ch in text:
    if ch == "7":
        sevens = sevens + 1
rebuilt = text.split(",")
lensum = 0
for p in rebuilt:
    lensum = lensum + len(p)
t1 = time.perf_counter_ns()
print("CHECKSUM", len(text) * 1000000 + sevens * 1000 + lensum % 1000)
print("ELAPSED_NS", t1 - t0)
