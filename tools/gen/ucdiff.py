"""Compare `unicodedata` between CPython and NYXO over a wide sample."""

import os
import subprocess
import sys

NYXO = r"E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe"

os.makedirs(".tmp", exist_ok=True)

CASES = """
print(unicodedata.unidata_version)
chars = ['A', 'a', '0', '\\u00e9', '\\u00c9', '\\u4e2d', '\\u05d0', '(', ')',
         '\\u0308', '\\u0301', '\\u00bd', '\\u00b2', '\\u0663', '\\u216b',
         '\\u00a0', '\\u3000', '\\u200b', '\\u0e33', '\\ufb01', '\\U0001F600',
         '\\uac00', '\\u1100', '\\u1161', '\\U0001D400', '\\u00c5', '\\u212b']
for ch in chars:
    def val(f):
        try:
            return repr(f(ch))
        except ValueError as e:
            return 'ValueError:' + str(e)
    print(ord(ch), unicodedata.category(ch), unicodedata.bidirectional(ch),
          unicodedata.combining(ch), unicodedata.mirrored(ch),
          unicodedata.east_asian_width(ch), val(unicodedata.decimal),
          val(unicodedata.digit), val(unicodedata.numeric),
          repr(unicodedata.decomposition(ch)), val(unicodedata.name))
for ch in ['A', 'a', '\\u00e9', '\\u4e2d', '\\U0001F600', '\\uac00', '\\u00bd']:
    print(repr(unicodedata.name(ch)))
print(repr(unicodedata.name('\\u0378', 'MISSING')))
print(repr(unicodedata.name('\\u0378', None)))
print(repr(unicodedata.decimal('A', 'D')), repr(unicodedata.digit('A', 9)),
      repr(unicodedata.numeric('A', 0.5)))
for given in ['LATIN CAPITAL LETTER A', 'latin small letter a', 'DIGIT FIVE',
              'SNOWMAN', 'GREEK SMALL LETTER ALPHA', 'BOX DRAWINGS LIGHT ARC DOWN AND RIGHT']:
    print(repr(unicodedata.lookup(given)))
for form in ['NFC', 'NFD', 'NFKC', 'NFKD']:
    for text in ['A\\u030a', '\\u00c5', '\\u212b', '\\ufb01', '\\u2460',
                 'q\\u0307\\u0323', '\\uac01', '\\u1100\\u1161\\u11a8', '\\u1e9b\\u0323']:
        print(form, repr(unicodedata.normalize(form, text)))
    print(form, unicodedata.is_normalized(form, 'abc'),
          unicodedata.is_normalized(form, 'A\\u030a'),
          unicodedata.is_normalized(form, unicodedata.normalize(form, 'A\\u030a')))


def err(label, f, *a):
    try:
        print(label, '->', repr(f(*a)))
    except Exception as e:
        print(label, '->', type(e).__name__, str(e))


for bad in ['x', '', 65, None]:
    err('category', unicodedata.category, bad)
    err('name', unicodedata.name, bad)
    err('decomposition', unicodedata.decomposition, bad)
    err('decimal', unicodedata.decimal, bad)
err('name-missing', unicodedata.name, '\\u0378')
err('decimal-missing', unicodedata.decimal, 'A')
err('digit-missing', unicodedata.digit, 'A')
err('numeric-missing', unicodedata.numeric, 'A')
err('normalize-form', unicodedata.normalize, 'NFX', 'a')
err('normalize-case', unicodedata.normalize, 'nfc', 'a')
err('normalize-arg1', unicodedata.normalize, 5, 'a')
err('normalize-arg2', unicodedata.normalize, 'NFC', 5)
err('is_normalized-form', unicodedata.is_normalized, 'NFX', 'a')
err('lookup-missing', unicodedata.lookup, 'NO SUCH NAME')
err('lookup-empty', unicodedata.lookup, '')
err('lookup-int', unicodedata.lookup, 5)
"""


def run(cmd):
    return subprocess.run(cmd, capture_output=True)


open(".tmp/ucdiff.py", "w", encoding="utf-8", newline="\n").write(
    "import unicodedata\n" + CASES
)
open(".tmp/ucdiff.nyx", "w", encoding="utf-8", newline="\n").write(
    "import unicodedata\n" + CASES
)

py = run([sys.executable, ".tmp/ucdiff.py"])
nx = run([NYXO, "run", ".tmp/ucdiff.nyx"])
a = py.stdout.decode("utf-8", "replace").splitlines()
b = nx.stdout.decode("utf-8", "replace").splitlines()
print("lines", len(a), len(b), "rc", py.returncode, nx.returncode)
bad = 0
for i in range(max(len(a), len(b))):
    left = a[i] if i < len(a) else "<missing>"
    right = b[i] if i < len(b) else "<missing>"
    if left != right:
        bad += 1
        print("DIFF", i, "\n  py:", left, "\n  nx:", right)
if py.stderr:
    print("py stderr:", py.stderr.decode("utf-8", "replace")[-1500:])
if nx.stderr:
    print("nx stderr:", nx.stderr.decode("utf-8", "replace")[-2500:])
print("differences:", bad)
