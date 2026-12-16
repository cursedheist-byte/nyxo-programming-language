"""Compare `unicodedata.lookup` over every name, alias and sequence.

Every name CPython can produce, every formal alias and named sequence, and a
sample of names that must not resolve, run in both implementations and compared
as code points. Chunked because a single miss used to rescan the whole name
table, which made an exhaustive comparison take minutes per name.
"""

import os
import subprocess
import sys
import unicodedata

NYXO = r"E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe"

os.makedirs(".tmp", exist_ok=True)

names = set()
for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    try:
        names.add(unicodedata.name(chr(cp)))
    except ValueError:
        pass

with open("tools/gen/ucd/NameAliases-16.0.0.txt", encoding="utf-8") as f:
    for line in f:
        line = line.rstrip("\n")
        if line and not line.startswith("#"):
            names.add(line.split(";")[1])
with open("tools/gen/ucd/NamedSequences-16.0.0.txt", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            names.add(line.split(";")[0].strip())

NAME_LIST = sorted(names)
MISSES = [
    "NO SUCH NAME",
    "",
    "LATIN CAPITAL LETTER",
    "CJK UNIFIED IDEOGRAPH-A000",
    "EGYPTIAN HIEROGLYPH-13000",
    "VS257",
    "CJK UNIFIED IDEOGRAPH 4E00",
    "   LATIN CAPITAL LETTER A   ",
    "LATIN  CAPITAL   LETTER A",
    "LATIN-CAPITAL-LETTER-A",
]


def source(lo, hi):
    """A program that looks up this chunk's names, printing code points."""
    lines = ["import unicodedata", "NAMES = " + repr(NAME_LIST[lo:hi])]
    lines += ["MISSES = " + repr(MISSES)]
    lines += ["for i in range(len(NAMES)):", "    try:"]
    lines += ["        out = unicodedata.lookup(NAMES[i])"]
    lines += ["        print(%d + i, ' '.join(['%%X' %% ord(c) for c in out]))" % lo]
    lines += ["    except KeyError:", "        print(%d + i, 'KeyError')" % lo]
    lines += ["for n in MISSES:", "    try:"]
    lines += ["        out = unicodedata.lookup(n)"]
    lines += ["        print(' '.join(['%%X' %% ord(c) for c in out]))"]
    lines += ["    except KeyError:", "        print('KeyError')"]
    return "\n".join(lines) + "\n"


def run(cmd):
    return subprocess.run(cmd, capture_output=True)


CHUNK = 4000
bad = 0
for lo in range(0, len(NAME_LIST), CHUNK):
    hi = min(lo + CHUNK, len(NAME_LIST))
    src = source(lo, hi)
    open(".tmp/lk.py", "w", encoding="utf-8", newline="\n").write(src)
    open(".tmp/lk.nyx", "w", encoding="utf-8", newline="\n").write(src)
    py = run([sys.executable, ".tmp/lk.py"])
    nx = run([NYXO, "run", ".tmp/lk.nyx"])
    a = py.stdout.decode("utf-8", "replace").splitlines()
    b = nx.stdout.decode("utf-8", "replace").splitlines()
    if len(a) != len(b):
        print("chunk", lo, "line counts", len(a), len(b))
        print("nx stderr:", nx.stderr.decode("utf-8", "replace")[-800:])
    for i in range(max(len(a), len(b))):
        left = a[i] if i < len(a) else "<missing>"
        right = b[i] if i < len(b) else "<missing>"
        if left != right:
            bad += 1
            if bad <= 10:
                print("DIFF", lo + i, "\n  py:", left, "\n  nx:", right)
print("names checked:", len(NAME_LIST), "differences:", bad)
