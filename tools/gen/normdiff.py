"""Compare normalisation as code points, so repr escaping cannot mask it."""

import os
import subprocess
import sys

NYXO = r"E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe"

os.makedirs(".tmp", exist_ok=True)

CASES = """
texts = ['A\u030a', '\u212b', '\ufb01', '\u2460', 'q\u0307\u0323',
         '\uac01', '\u1100\u1161\u11a8', '\u1e9b\u0323', '\u0f73',
         '\u0344', '\u00c5\u0323', '\u1e69', '\u2126', '\u0958',
         '\u0b47\u0b3e', '\u0dd9\u0dcf', '\u17d2\u1780', '\u2adc',
         'e\u0301', '\U0001D160', '\uFDFA', '\u0f77', '\u0f79',
         '\u1d160', '\u0F81', '\U0001D15E', '\u1E9B', '\u0B4B',
         '\u0BCA', '\u0CC0', '\u0D4A', '\u1B06',
         '\U00011099\U000110BA', '\u0DD9\u0DCA\u0DCF']
for cp in range(0x110000):
    if cp % 191:
        continue
    if 0xD800 <= cp <= 0xDFFF:
        continue
    texts.append(chr(cp))
for form in ['NFC', 'NFD', 'NFKC', 'NFKD']:
    for text in texts:
        out = unicodedata.normalize(form, text)
        print(form, ' '.join('%X' % ord(c) for c in text), '|',
              ' '.join('%X' % ord(c) for c in out), unicodedata.is_normalized(form, text))
"""

def run(cmd):
    return subprocess.run(cmd, capture_output=True)

open(".tmp/normp.py", "w", encoding="utf-8", newline="\n").write("import unicodedata\n" + CASES)
open(".tmp/normp.nyx", "w", encoding="utf-8", newline="\n").write("import unicodedata\n" + CASES)

py = run([sys.executable, ".tmp/normp.py"])
nx = run([NYXO, "run", ".tmp/normp.nyx"])
a = py.stdout.decode("utf-8", "replace").splitlines()
b = nx.stdout.decode("utf-8", "replace").splitlines()
print("lines", len(a), len(b), "rc", py.returncode, nx.returncode)
bad = 0
for i in range(max(len(a), len(b))):
    left = a[i] if i < len(a) else "<missing>"
    right = b[i] if i < len(b) else "<missing>"
    if left != right:
        bad += 1
        if bad <= 10:
            print("DIFF", i, "\n  py:", left, "\n  nx:", right)
if nx.stderr:
    print("nx stderr:", nx.stderr.decode("utf-8", "replace")[-800:])
print("differences:", bad)
