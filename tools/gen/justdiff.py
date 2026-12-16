"""Compare NYXO's str/bytes justification against CPython 3.14.7.

`center` does not simply halve the padding; CPython adds one to the left margin
when both the margin and the width are odd. That parity rule is easy to get
wrong and hard to see, so every margin from 0 to 20 is checked at every width.

Run with:  python tools/gen/justdiff.py
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NYXO = "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"
TMP = os.path.join(ROOT, ".tmp")

BODY = []
for text in ["", "a", "ab", "abc", "abcd", "abcde", "Monday", "\u00e9\u00e8"]:
    for width in range(0, 21):
        BODY.append(
            "print(%r, %r, %r, %r)"
            % (
                text.center(width),
                text.ljust(width),
                text.rjust(width),
                text.center(width, "*"),
            )
        )
        BODY.append(
            "print(%r, %r)"
            % (text.ljust(width, "."), text.rjust(width, "."))
        )
# Zero-width fill, and widths below the text length.
for text in ["abc", "\u4f60\u597d"]:
    for width in (0, 1, 2, 3):
        BODY.append("print(%r, %r, %r)" % (text.center(width, "-"),
                                           text.ljust(width, "-"),
                                           text.rjust(width, "-")))
# Bytes behave the same way, in bytes rather than characters.
for text in [b"", b"a", b"abc", b"\xff\xfe"]:
    for width in range(0, 12):
        BODY.append("print(%r, %r, %r)" % (text.center(width), text.ljust(width),
                                           text.rjust(width, b"*")))
# A multi-character fill is rejected.
BODY.append("""try:
    "a".center(5, "xy")
except TypeError as exc:
    print("TypeError")
""")

PROGRAM = "\n".join(BODY) + "\n"


def main():
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, "justdiff.nyx")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(PROGRAM)

    py = subprocess.run([sys.executable, path], capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    nx = subprocess.run([NYXO, "run", path], capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    if py.returncode != 0:
        print("CPYTHON FAILED:\n" + py.stderr[:3000])
        sys.exit(1)
    if nx.returncode != 0:
        print("NYXO FAILED:\n" + nx.stderr[:3000])
        sys.exit(1)

    a = py.stdout.replace("\r\n", "\n").splitlines()
    b = nx.stdout.replace("\r\n", "\n").splitlines()
    diffs = 0
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "<missing>"
        y = b[i] if i < len(b) else "<missing>"
        if x != y:
            diffs += 1
            if diffs <= 10:
                print("DIFF line %d:\n  cpython: %s\n  nyxo   : %s" % (i, x, y))
    print("lines: %d differences: %d" % (len(a), diffs))
    sys.exit(1 if diffs else 0)


main()
