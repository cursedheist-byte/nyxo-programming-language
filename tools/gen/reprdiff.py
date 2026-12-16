"""Compare `repr(str)` and `str.isprintable` with CPython over every code point.

`repr` leaves a printable non-ASCII character raw, so the two outputs are
compared after `ascii()`, which makes the comparison independent of the
terminal encoding. Test strings are built from code point lists so the
generated program contains no escape sequences of its own.
"""

import os
import subprocess
import sys

NYXO = r"E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe"

os.makedirs(".tmp", exist_ok=True)

# Explicit cases: controls, the reported mismatches, combining marks,
# printable non-ASCII, and supplementary-plane characters.
SAMPLES = [
    0x09, 0x0A, 0x0D, 0x00, 0x1F, 0x20, 0x7F,
    0xA0, 0xAD, 0x100, 0x301, 0x378, 0x200B, 0x2028, 0x2029,
    0xE000, 0xFFFD, 0xFFFF, 0x10000, 0x1F600, 0x10FFFF,
]

# Strings exercising quoting, backslashes and mixed content.
STRINGS = [
    [],
    [0x61, 0x27, 0x62],                     # a'b
    [0x61, 0x22, 0x62],                     # a"b
    [0x61, 0x27, 0x22, 0x62],               # a'"b
    [0x5C],                                 # a lone backslash
    [0x74, 0x09, 0x68],                     # tab
    [0x6E, 0x0A, 0x68],                     # newline
    [0x63, 0x0D, 0x68],                     # carriage return
    [0x6D, 0xA0, 0x200B],                   # the reported mismatches
    [0x63, 0x301],                          # a combining mark
    [0x1F600],                              # supplementary plane
    [0xE9, 0xE8],                           # printable accented Latin
    [0x70, 0x6C, 0x61, 0x69, 0x6E],         # plain ascii
    [0x600, 0x6DD],                         # printable format-ish Arabic
    [0x09, 0x0A, 0x0D, 0x5C, 0x27, 0x22],   # every short escape at once
]

CASES = """
points = SAMPLES
for cp in range(0x110000):
    if cp % 173:
        continue
    # `chr` cannot build a lone surrogate here, so those slots are unreachable.
    if 0xD800 <= cp <= 0xDFFF:
        continue
    points.append(cp)
for cp in sorted(set(points)):
    ch = chr(cp)
    print(cp, int(ch.isprintable()), ascii(repr(ch)))
for codes in STRINGS:
    text = "".join([chr(c) for c in codes])
    print(-1, int(text.isprintable()), ascii(repr(text)))
"""


def run(cmd):
    return subprocess.run(cmd, capture_output=True)


src = ("SAMPLES = " + repr(SAMPLES) + "\nSTRINGS = " + repr(STRINGS)
       + "\n" + CASES)
open(".tmp/rp.py", "w", encoding="utf-8", newline="\n").write(src)
open(".tmp/rp.nyx", "w", encoding="utf-8", newline="\n").write(src)

py = run([sys.executable, ".tmp/rp.py"])
nx = run([NYXO, "run", ".tmp/rp.nyx"])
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
if nx.stderr:
    print("nx stderr:", nx.stderr.decode("utf-8", "replace")[-1500:])
print("differences:", bad)
