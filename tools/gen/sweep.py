"""Sweep `unicodedata` over many code points and compare CPython with NYXO."""

import os
import subprocess
import sys

NYXO = r"E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe"

os.makedirs(".tmp", exist_ok=True)

CASES = """
import sys
points = []
for cp in range(0, 0x110000, 37):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    points.append(cp)
# The blocks where characters differ most from their neighbours.
for cp in list(range(0x0300, 0x0370)) + list(range(0x1E00, 0x1F00)) + list(range(0xAC00, 0xAC40)):
    points.append(cp)
out = []
for cp in points:
    ch = chr(cp)
    def val(f):
        try:
            return repr(f(ch))
        except ValueError:
            return '!'
    out.append(' '.join([str(cp), unicodedata.category(ch),
                         unicodedata.bidirectional(ch) or '-',
                         str(unicodedata.combining(ch)),
                         str(unicodedata.mirrored(ch)),
                         unicodedata.east_asian_width(ch),
                         val(unicodedata.decimal), val(unicodedata.digit),
                         val(unicodedata.numeric), val(unicodedata.name),
                         repr(unicodedata.decomposition(ch))]))
print(len(out))
for line in out:
    print(line)
"""


def run(cmd):
    return subprocess.run(cmd, capture_output=True)


open(".tmp/sweep.py", "w", encoding="utf-8", newline="\n").write(
    "import unicodedata\n" + CASES
)
open(".tmp/sweep.nyx", "w", encoding="utf-8", newline="\n").write(
    "import unicodedata\n" + CASES
)

py = run([sys.executable, ".tmp/sweep.py"])
nx = run([NYXO, "run", ".tmp/sweep.nyx"])
a = py.stdout.decode("utf-8", "replace").splitlines()
b = nx.stdout.decode("utf-8", "replace").splitlines()
print("lines", len(a), len(b), "rc", py.returncode, nx.returncode)
bad = 0
for i in range(max(len(a), len(b))):
    left = a[i] if i < len(a) else "<missing>"
    right = b[i] if i < len(b) else "<missing>"
    if left != right:
        bad += 1
        if bad <= 20:
            print("DIFF", i, "\n  py:", left, "\n  nx:", right)
if py.stderr:
    print("py stderr:", py.stderr.decode("utf-8", "replace")[-1200:])
if nx.stderr:
    print("nx stderr:", nx.stderr.decode("utf-8", "replace")[-1200:])
print("differences:", bad)
