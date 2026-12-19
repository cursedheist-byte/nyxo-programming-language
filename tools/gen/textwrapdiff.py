#!/usr/bin/env python3
"""Differential test for the NYXO `textwrap` module against CPython.

Runs one batch of expressions through CPython and one through NYXO and
compares the two outputs line by line.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NYXO = os.environ.get("NYXO", "E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe")
TMP = os.environ.get("NYXO_TMP", "E:/nyxo-scratch")

CASES = [
    # shorten: the reported divergence and its neighbours.
    'textwrap.shorten("hello world this is a test", width=15)',
    'textwrap.shorten("hello world this is a test", width=10)',
    'textwrap.shorten("hello world", width=20)',
    'textwrap.shorten("hello world", width=11)',
    'textwrap.shorten("hello world", width=12)',
    'textwrap.shorten("  a   b  ", width=5)',
    'textwrap.shorten("a\\tb\\nc", width=5)',
    'textwrap.shorten("", width=5)',
    'textwrap.shorten("   ", width=5)',
    'textwrap.shorten("hello world this", width=15, placeholder="...")',
    'textwrap.shorten("hello world this", width=15, placeholder="")',
    'textwrap.shorten("hello world this", width=15, placeholder=" [more]")',
    'textwrap.shorten("abcdefghij", width=11)',
    'textwrap.shorten("abcdefghij", width=10)',
    'textwrap.shorten("one two three four", width=8)',
    'textwrap.shorten("one two three four", width=8, break_long_words=False)',
    'textwrap.shorten("\\u00a0a\\u00a0b\\u00a0c", width=5)',
    'textwrap.shorten("supercalifragilistic", width=10, placeholder="~")',
    # wrap / fill with the full option set.
    'textwrap.wrap("hello world this is a test", 10)',
    'textwrap.wrap("hello world this is a test", 10, initial_indent="> ")',
    'textwrap.wrap("hello world this is a test", 10, subsequent_indent="..")',
    'textwrap.wrap("hello world this is a test", 15, max_lines=2)',
    'textwrap.wrap("hello world this is a test", 15, max_lines=2, placeholder="...")',
    'textwrap.wrap("goof-ball -- use -b", 10)',
    'textwrap.wrap("goof-ball -- use -b", 10, break_on_hyphens=False)',
    'textwrap.wrap("abc def", 3, break_long_words=False)',
    'textwrap.wrap("abcdefgh", 3)',
    'textwrap.wrap("a\\tb\\nc", 4)',
    'textwrap.wrap("a\\tb\\nc", 4, expand_tabs=False)',
    'textwrap.wrap("a\\tb\\nc", 4, replace_whitespace=False)',
    'textwrap.wrap("  a  b  ", 3, drop_whitespace=False)',
    'textwrap.fill("hello world this is a test", 12)',
    'textwrap.fill("One. Two. Three.", 12, fix_sentence_endings=True)',
    'textwrap.wrap("", 10)',
    'textwrap.wrap("word", 10, initial_indent="XXX")',
    # dedent / indent.
    'textwrap.dedent("    a\\n    b\\n")',
    'textwrap.dedent("    a\\n  b\\n")',
    'textwrap.dedent("\\ta\\n\\tb\\n")',
    'textwrap.dedent("")',
    'textwrap.dedent("a\\n\\n  b\\n")',
    'textwrap.indent("a\\nb\\n", "> ")',
    'textwrap.indent("a\\n\\nb\\n", "> ", predicate=lambda l: l.strip())',
    # TextWrapper as an object.
    'textwrap.TextWrapper(width=8).wrap("aa bb cc dd")',
    'textwrap.TextWrapper(width=8, initial_indent="- ").fill("aa bb cc dd")',
    'textwrap.TextWrapper(width=10, max_lines=1).fill("aa bb cc dd ee")',
]


def run_cpython(code):
    path = os.path.join(TMP, "tw_cpy.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write("import textwrap\n")
        f.write(code)
    out = subprocess.run([sys.executable, path], capture_output=True, text=True)
    return out.stdout


def run_nyxo(code):
    path = os.path.join(TMP, "tw_nyx.nyx")
    with open(path, "w", encoding="utf-8") as f:
        f.write("import textwrap\n")
        f.write(code)
    out = subprocess.run([NYXO, "run", path], capture_output=True, text=True)
    return out.stdout


def main():
    body = []
    for i, case in enumerate(CASES):
        body.append("print(%d, repr(%s))\n" % (i, case))
    code = "".join(body)
    a = run_cpython(code).replace("\r\n", "\n").splitlines()
    b = run_nyxo(code).replace("\r\n", "\n").splitlines()
    diffs = 0
    for i, case in enumerate(CASES):
        ea = a[i] if i < len(a) else "<missing>"
        eb = b[i] if i < len(b) else "<missing>"
        if ea != eb:
            diffs += 1
            print("DIFF case %d: %s" % (i, case))
            print("  cpython: %s" % ea)
            print("  nyxo:    %s" % eb)
    print("cases: %d differences: %d" % (len(CASES), diffs))
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
