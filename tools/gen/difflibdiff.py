"""Compare NYXO's difflib against CPython 3.14.7.

Every case is a small program that prints its result; both interpreters run the
same generated file and the stdout is compared line by line. Random sequences
come from fixed seeds, so a failure reproduces exactly.

Run with:  python tools/gen/difflibdiff.py
"""

import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NYXO = "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe"
TMP = os.path.join(ROOT, ".tmp")

PROLOGUE = """import difflib
from difflib import SequenceMatcher, Differ, get_close_matches
"""


def case(label, body):
    return (label, body)


def fixed_cases():
    cases = []

    # --- SequenceMatcher on the documented examples -----------------------
    cases.append(case("doc-example", """
s = SequenceMatcher(None, " abcd", "abcd abcd")
print(s.find_longest_match(0, 5, 0, 9))
print(s.ratio(), s.quick_ratio(), s.real_quick_ratio())
print(s.get_opcodes())
print(s.get_matching_blocks())
"""))
    cases.append(case("junk-example", """
s = SequenceMatcher(lambda x: x == " ", " abcd", "abcd abcd")
print(s.find_longest_match(0, 5, 0, 9))
print(s.get_opcodes())
print(s.ratio())
"""))
    cases.append(case("no-match", """
s = SequenceMatcher(None, "ab", "c")
print(s.find_longest_match(0, 2, 0, 1))
print(s.get_opcodes())
print(s.ratio(), s.quick_ratio(), s.real_quick_ratio())
"""))

    # --- Empty and degenerate inputs --------------------------------------
    cases.append(case("both-empty", """
s = SequenceMatcher(None, "", "")
print(s.get_opcodes(), s.get_matching_blocks())
print(s.ratio(), s.quick_ratio(), s.real_quick_ratio())
"""))
    cases.append(case("a-empty", """
s = SequenceMatcher(None, "", "abcdef")
print(s.get_opcodes(), s.ratio())
"""))
    cases.append(case("b-empty", """
s = SequenceMatcher(None, "abcdef", "")
print(s.get_opcodes(), s.ratio())
"""))
    cases.append(case("empty-lists", """
s = SequenceMatcher(None, [], [])
print(s.get_opcodes(), s.ratio())
print(list(difflib.unified_diff([], [], "a", "b")))
print(list(difflib.ndiff([], [])))
"""))

    # --- Identity, prefix, suffix, repetition ----------------------------
    cases.append(case("identical", """
s = SequenceMatcher(None, "abcdef", "abcdef")
print(s.get_opcodes(), s.ratio())
"""))
    cases.append(case("repeated", """
for a, b in [("aaa", "aaa"), ("aaaa", "aa"), ("abab", "baba"),
             ("aaaaa", "aaa"), ("abcabc", "abc"), ("xxxx", "yyyy")]:
    s = SequenceMatcher(None, a, b)
    print(a, b, s.get_opcodes(), round(s.ratio(), 12))
"""))
    cases.append(case("single-char", """
for p in [("a", "a"), ("a", "b"), ("a", ""), ("", "a")]:
    s = SequenceMatcher(None, p[0], p[1])
    print(p, s.get_opcodes(), s.ratio())
"""))

    # --- Unicode, including astral and combining characters --------------
    cases.append(case("unicode", """
pairs = [("cafe\\u0301", "caf\\u00e9"), ("\\u4f60\\u597d", "\\u4f60\\u597d\\u5417"),
         ("\\U0001f600abc", "abc\\U0001f600"), ("\\u00e9\\u00e8", "\\u00e8\\u00e9")]
for a, b in pairs:
    s = SequenceMatcher(None, a, b)
    print(s.get_opcodes(), round(s.ratio(), 12))
"""))

    # --- Grouped opcodes and the renderers -------------------------------
    cases.append(case("grouped", """
a = ["1\\n", "2\\n", "3\\n", "4\\n", "5\\n", "6\\n", "7\\n", "8\\n"]
b = ["1\\n", "2\\n", "X\\n", "4\\n", "5\\n", "6\\n", "7\\n", "Y\\n"]
s = SequenceMatcher(None, a, b)
for n in (0, 1, 2, 3, 5, 10):
    print(n, list(s.get_grouped_opcodes(n)))
"""))
    cases.append(case("unified", """
a = ["one\\n", "two\\n", "three\\n", "four\\n"]
b = ["zero\\n", "one\\n", "tree\\n", "four\\n", "five\\n"]
for n in (0, 1, 3, 100):
    print("n=" + str(n))
    sys_out = "".join(difflib.unified_diff(a, b, "from.txt", "to.txt", n=n))
    print(repr(sys_out))
"""))
    cases.append(case("unified-dates", """
a = ["x\\n"]
b = ["y\\n"]
print(repr("".join(difflib.unified_diff(a, b, "a", "b", "2020-01-01", "2021-02-02"))))
print(repr("".join(difflib.unified_diff(a, b, lineterm=""))))
"""))
    cases.append(case("context", """
a = ["one\\n", "two\\n", "three\\n", "four\\n"]
b = ["zero\\n", "one\\n", "tree\\n", "four\\n"]
for n in (0, 1, 3, 100):
    print("n=" + str(n))
    print(repr("".join(difflib.context_diff(a, b, "a", "b", n=n))))
"""))
    cases.append(case("ndiff", """
a = "one\\ntwo\\nthree\\n".splitlines(True)
b = "ore\\ntree\\nemu\\n".splitlines(True)
for line in difflib.ndiff(a, b):
    print(repr(line))
print(list(difflib.restore(difflib.ndiff(a, b), 1)))
print(list(difflib.restore(difflib.ndiff(a, b), 2)))
"""))
    cases.append(case("ndiff-intraline", """
d = Differ()
result = d._fancy_replace(["abcDefghiJkl\\n"], 0, 1, ["abcdefGhijkl\\n"], 0, 1)
print(repr("".join(result)))
a = ["\\tabcDefghiJkl\\n"]
b = ["\\tabcdefGhijkl\\n"]
print(repr("".join(difflib.ndiff(a, b))))
"""))
    cases.append(case("differ-tabs", """
d = Differ()
print(repr("".join(d._qformat("\\tabcDefghiJkl\\n", "\\tabcdefGhijkl\\n",
                               "  ^ ^  ^      ", "  ^ ^  ^      "))))
"""))

    # --- restore() argument validation ----------------------------------
    cases.append(case("restore-bad", """
try:
    list(difflib.restore(["  a\\n"], 3))
except ValueError as e:
    print("ValueError", e)
"""))

    # --- get_close_matches ----------------------------------------------
    cases.append(case("close-matches", """
words = ["ape", "apple", "peach", "puppy", "appel", "Apply", "maple"]
for w in ["apple", "appel", "puppy", "zzz", ""]:
    print(w, get_close_matches(w, words))
print(get_close_matches("apple", words, n=1))
print(get_close_matches("apple", words, n=0 if False else 5))
print(get_close_matches("apple", words, cutoff=0.0))
print(get_close_matches("apple", words, cutoff=1.0))
print(get_close_matches("apple", []))
"""))
    cases.append(case("close-matches-errors", """
for n, cutoff in [(-1, 0.6), (3, -0.1), (3, 1.5)]:
    try:
        get_close_matches("a", ["b"], n=n, cutoff=cutoff)
    except ValueError as e:
        print("ValueError", e)
"""))
    cases.append(case("close-matches-order", """
# Ties must keep input order.
poss = ["abcd", "abce", "abcf", "abcg"]
print(get_close_matches("abcc", poss, n=4, cutoff=0.0))
"""))

    # --- junk predicates -------------------------------------------------
    cases.append(case("junk-preds", """
for line in ["", "\\n", "#", "  #   \\n", "hello\\n", " # x\\n"]:
    print(repr(line), difflib.IS_LINE_JUNK(line))
for ch in [" ", "\\t", "\\n", "x", ""]:
    print(repr(ch), difflib.IS_CHARACTER_JUNK(ch))
"""))
    cases.append(case("autojunk", """
# The popular-element cut-off only engages at 200+ elements.
b = list(range(200)) + [0] * 30
s = SequenceMatcher(None, list(range(200)), b, autojunk=False)
print(s.ratio())
s2 = SequenceMatcher(None, list(range(200)), b, autojunk=True)
print(s2.ratio())
print(len(s.get_opcodes()), len(s2.get_opcodes()))
"""))

    # --- seq1/seq2 identity shortcuts ------------------------------------
    cases.append(case("set-seqs", """
s = SequenceMatcher(None, "abc", "abd")
print(s.get_opcodes())
s.set_seq1("abc")
print(s.get_opcodes())
s.set_seq2("abd")
print(s.get_opcodes())
s.set_seqs("xyz", "xyz")
print(s.get_opcodes(), s.ratio())
"""))

    # --- diff_bytes ------------------------------------------------------
    cases.append(case("diff-bytes", """
a = [b"one\\n", b"two\\n"]
b = [b"one\\n", b"TWO\\n"]
print(list(difflib.diff_bytes(difflib.unified_diff, a, b, b"a", b"b")))
a2 = [b"caf\\xe9\\n"]
b2 = [b"caf\\xe8\\n"]
print(list(difflib.diff_bytes(difflib.unified_diff, a2, b2)))
try:
    list(difflib.diff_bytes(difflib.unified_diff, ["str"], [b"b"]))
except TypeError as e:
    print("TypeError")
"""))

    # --- HtmlDiff --------------------------------------------------------
    cases.append(case("html-table", """
h = difflib.HtmlDiff()
a = ["one\\n", "two\\n", "three\\n"]
b = ["one\\n", "TWO\\n", "three\\n"]
print(h.make_table(a, b))
"""))
    cases.append(case("html-table-desc", """
h = difflib.HtmlDiff()
a = ["a\\n", "b\\n"]
b = ["a\\n", "c\\n"]
print(h.make_table(a, b, "left", "right"))
"""))
    cases.append(case("html-context", """
h = difflib.HtmlDiff()
a = ["l%d\\n" % i for i in range(30)]
b = list(a)
b[15] = "changed\\n"
print(h.make_table(a, b, context=True, numlines=2))
"""))
    cases.append(case("html-empty", """
h = difflib.HtmlDiff()
print(h.make_table([], []))
print(h.make_table([], [], context=True))
"""))
    cases.append(case("html-file", """
h = difflib.HtmlDiff()
out = h.make_file(["x\\n"], ["y\\n"], "f", "t")
print(len(out), out[:60].replace("\\n", "|"))
"""))
    cases.append(case("html-escape", """
h = difflib.HtmlDiff()
print(h.make_table(["<a & b>\\n"], ["<a & c>\\n"]))
"""))
    cases.append(case("html-tabs", """
h = difflib.HtmlDiff()
print(h.make_table(["a\\tb\\n"], ["a\\tB\\n"]))
h2 = difflib.HtmlDiff(tabsize=4, wrapcolumn=10)
print(h2.make_table(["long line here\\n"], ["long lines here\\n"]))
"""))

    # --- Line-number edge cases ------------------------------------------
    cases.append(case("no-trailing-newline", """
a = ["one", "two"]
b = ["one", "TWO"]
print(repr("".join(difflib.unified_diff(a, b, lineterm=""))))
print(repr("".join(difflib.ndiff(a, b))))
"""))
    return cases


def random_cases(count, seed):
    """Comparisons of random sequences, reproducible from the seed."""
    rng = random.Random(seed)
    cases = []
    alphabets = ["ab", "abc", "abcdef", "aab", "abcdefgh"]
    for i in range(count):
        alpha = rng.choice(alphabets)
        la = rng.randrange(0, 12)
        lb = rng.randrange(0, 12)
        a = "".join(rng.choice(alpha) for _ in range(la))
        b = "".join(rng.choice(alpha) for _ in range(lb))
        cases.append(case("rand%d" % i, 'for a, b in [(%r, %r)]:\n'
                          '    s = SequenceMatcher(None, a, b)\n'
                          '    print(s.get_opcodes(), round(s.ratio(), 12),\n'
                          '          round(s.quick_ratio(), 12), round(s.real_quick_ratio(), 12))\n'
                          '    print(s.get_matching_blocks())\n' % (a, b)))
    return cases


def list_cases(count, seed):
    """Line-list comparisons through the renderers."""
    rng = random.Random(seed)
    cases = []
    for i in range(count):
        la = rng.randrange(0, 8)
        lb = rng.randrange(0, 8)
        a = ["l%d\\n" % rng.randrange(0, 5) for _ in range(la)]
        b = ["l%d\\n" % rng.randrange(0, 5) for _ in range(lb)]
        n = rng.choice([0, 1, 2, 3])
        cases.append(case("list%d" % i, 'a = %r\nb = %r\n'
                          'print(repr("".join(difflib.unified_diff(a, b, n=%d))))\n'
                          'print(repr("".join(difflib.context_diff(a, b, n=%d))))\n'
                          'print(repr("".join(difflib.ndiff(a, b))))\n'
                          % (a, b, n, n)))
    return cases


def html_cases(count, seed):
    """Random side-by-side tables, with and without context and wrapping."""
    rng = random.Random(seed)
    cases = []
    words = ["alpha", "beta", "gamma", "delta", "<x>", "a&b", "  sp", "tab\there"]
    for i in range(count):
        la = rng.randrange(0, 6)
        lb = rng.randrange(0, 6)
        a = [rng.choice(words) + "\n" for _ in range(la)]
        b = [rng.choice(words) + "\n" for _ in range(lb)]
        ctx = rng.choice([True, False])
        n = rng.choice([0, 1, 2, 5])
        wrap = rng.choice([None, None, 12])
        desc = rng.choice(("", "from-side"))
        cases.append(case("html%d" % i, 'h = difflib.HtmlDiff(wrapcolumn=%r)\n'
                          'print(h.make_table(%r, %r, %r, "to-side", context=%r, numlines=%d))\n'
                          % (wrap, a, b, desc, ctx, n)))
    return cases


def close_cases(count, seed):
    """Random `get_close_matches` calls, which stress tie ordering."""
    rng = random.Random(seed)
    cases = []
    for i in range(count):
        poss = []
        for _ in range(rng.randrange(0, 8)):
            poss.append("".join(rng.choice("abcd") for _ in range(rng.randrange(1, 5))))
        word = "".join(rng.choice("abcd") for _ in range(rng.randrange(1, 5)))
        n = rng.choice([1, 2, 3, 10])
        cutoff = rng.choice([0.0, 0.3, 0.6, 0.75, 1.0])
        cases.append(case("close%d" % i,
                          'print(get_close_matches(%r, %r, n=%d, cutoff=%r))\n'
                          % (word, poss, n, cutoff)))
    return cases


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    cases = fixed_cases()
    random_count = int(os.environ.get("DIFFLIB_RANDOM", "150"))
    seed = int(os.environ.get("DIFFLIB_SEED", "20260909"))
    if which in ("all", "random"):
        cases += random_cases(random_count, seed)
        cases += list_cases(random_count // 2, seed + 7)
        cases += html_cases(random_count // 4, seed + 11)
        cases += close_cases(random_count // 4, seed + 13)

    lines = [PROLOGUE]
    for i, (label, body) in enumerate(cases):
        lines.append("print('#%d %s')" % (i, label))
        lines.append(body.rstrip("\n"))
    program = "\n".join(lines) + "\n"

    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, "difflibdiff.nyx")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(program)

    py = subprocess.run([sys.executable, path], capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    nx = subprocess.run([NYXO, "run", path], capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    if py.returncode != 0:
        print("CPYTHON FAILED:\n" + py.stderr[:4000])
        sys.exit(1)
    if nx.returncode != 0:
        print("NYXO FAILED:\n" + nx.stderr[:4000])
        sys.exit(1)

    a = py.stdout.replace("\r\n", "\n").splitlines()
    b = nx.stdout.replace("\r\n", "\n").splitlines()
    diffs = 0
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "<missing>"
        y = b[i] if i < len(b) else "<missing>"
        if x != y:
            diffs += 1
            if diffs <= 12:
                print("DIFF line %d:\n  cpython: %s\n  nyxo   : %s" % (i, x, y))
    print("cases: %d lines: %d differences: %d" % (len(cases), len(a), diffs))
    sys.exit(1 if diffs else 0)


main()
