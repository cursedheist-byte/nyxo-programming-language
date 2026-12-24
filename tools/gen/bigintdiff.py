#!/usr/bin/env python3
"""Differential test for the NYXO `int` against CPython 3.14.7.

    python tools/gen/bigintdiff.py [-v]

Covers huge positive/negative integers, values beyond 64/128/256-bit
ranges, arithmetic (including floor division and modulo on negatives),
exponentiation, bitwise/shift operators, comparisons, hashing, integer
methods (`bit_length`, `bit_count`, `to_bytes`, `as_integer_ratio`),
integer conversion, formatting, dictionary/set key behaviour and index
conversion. Exception *messages* are not compared (the runtime records the
wording of a `TypeError` differently from CPython); the exception type is.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diffkit

IMPORTS = ""

CASES = [
    # --- construction and parsing ---
    "2**70",
    "-(2**70)",
    "2**255 + 2**70 - 1",
    "int('123456789012345678901234567890')",
    "int('0x10', 16)",
    "1 << 200",
    "(2**64 - 1)",
    "-(2**64 - 1)",
    "int('9' * 300)",
    "-int('9' * 300)",
    # --- arithmetic ---
    "(2**70) + (2**70 - 1)",
    "(2**70) - (2**70 - 1)",
    "(2**70) * (2**70 - 1)",
    "(2**70) // (2**70 - 1)",
    "(2**70 - 1) // (2**70 - 1)",
    "(2**70 - 1) % (2**70 - 1)",
    "(-7) // 2",
    "(-7) % 2",
    "7 // -2",
    "7 % -2",
    "2 ** 100",
    "2 ** -2",
    "2 ** 0",
    "0 ** 0",
    "0 ** -1",
    "5 | 3",
    "5 & 3",
    "5 ^ 3",
    "1 << 100",
    "256 >> 4",
    "-1 << 70",
    "~5",
    "~(-(2**70))",
    "abs(-(2**70))",
    "int(2**70) + 1",
    # --- division / modulo corner cases ---
    "divmod(2**70, 2**32 - 1)",
    "(2**70) // -3",
    "(2**70) % -3",
    "(-2**70) // 3",
    "(-2**70) % 3",
    "(2**70) // 0",
    "(2**70) % 0",
    # --- comparisons ---
    "2**70 > 2**69",
    "2**70 < 2**70",
    "2**70 == 2**70",
    "2**70 != 2**70",
    "0 == False",
    "1 == True",
    "2**70 > 1e308",
    # --- int methods ---
    "(2**70).bit_length()",
    "(2**70 - 1).bit_length()",
    "(2**70).bit_count()",
    "(255).to_bytes(2, 'big')",
    "(255).to_bytes(1, 'little')",
    "(2**70).to_bytes(9, 'big')",
    "(2**70).as_integer_ratio()",
    "float(2**70)",
    # --- formatting ---
    "repr(2**70)",
    "str(2**70)",
    "format(2**70, 'b')",
    "format(2**70, 'x')",
    "format(2**70, '#x')",
    "format(2**70, 'd')",
    "%d" % (2**70),
    # --- hashing / dict and set keys ---
    "hash(2**70) == hash(2**70)",
    "len({2**70: 1})",
    "{2**70: 1}[2**70]",
    "2**70 in {2**70}",
    "{2**70} == {2**70}",
    "len({2**70, -(2**70)})",
    "[1, 2, 3][2**70]",
]


def main():
    verbose = "-v" in sys.argv
    sys.exit(1 if diffkit.run("bigint", IMPORTS, CASES, "", verbose) else 0)


if __name__ == "__main__":
    main()
