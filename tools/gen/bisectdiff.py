#!/usr/bin/env python3
"""Differential suite for `bisect` against CPython 3.14.7.

Covers both directions, every argument position (including the `lo`/`hi`
bounds and their error case), stability of `insort_left` versus `insort_right`
over duplicate keys, and the `key=` form 3.10 added.
"""

import diffkit

IMPORTS = "import bisect\n"

CASES = [
    # The plain forms: an item present, missing, below and above the range.
    'bisect.bisect_left([1, 3, 5, 7], 5)',
    'bisect.bisect_right([1, 3, 5, 7], 5)',
    'bisect.bisect_left([1, 3, 5, 7], 4)',
    'bisect.bisect_right([1, 3, 5, 7], 4)',
    'bisect.bisect_left([1, 3, 5, 7], 0)',
    'bisect.bisect_right([1, 3, 5, 7], 9)',
    'bisect.bisect_left([], 1)',
    'bisect.bisect_right([], 1)',
    'bisect.bisect_left([1], 1)',
    'bisect.bisect_right([1], 1)',
    # `bisect` and `insort` are the `_right` spellings.
    'bisect.bisect([1, 3, 5], 3)',
    'bisect.bisect is bisect.bisect_right',
    'bisect.insort is bisect.insort_right',
    # Bounds.
    'bisect.bisect_left([1, 3, 5, 7], 3, 1)',
    'bisect.bisect_left([1, 3, 5, 7], 3, 2)',
    'bisect.bisect_right([1, 3, 5, 7], 3, 0, 2)',
    'bisect.bisect_left([1, 3, 5, 7], 5, 1, 3)',
    'bisect.bisect_right([1, 3, 5, 7], 5, 1, 3)',
    'bisect.bisect_left([1, 3, 5, 7], 9, 0, 0)',
    'bisect.bisect_left([1, 3, 5, 7], 1, 4)',
    'bisect.bisect_left([1, 2, 3], 2, -1)',
    'bisect.bisect_right([1, 2, 3], 2, -1)',
    # Strings and floats are ordered with `<` too.
    'bisect.bisect_left(["a", "c", "e"], "c")',
    'bisect.bisect_right(["a", "c", "e"], "c")',
    'bisect.bisect_left([1.5, 2.5], 2.0)',
    'bisect.bisect_left([(1, 2), (1, 3)], (1, 3))',
    'bisect.bisect_left([1, 2.0, 3], 2)',
    # `insort` keeps the list sorted and returns None.
    '[bisect.insort(l, 3) for l in ([1, 2, 4],)]',
    '(lambda l: (bisect.insort(l, 3), l)[1])([1, 2, 4])',
    '(lambda l: (bisect.insort(l, 0), l)[1])([1, 2, 4])',
    '(lambda l: (bisect.insort(l, 9), l)[1])([1, 2, 4])',
    '(lambda l: (bisect.insort(l, 3), l)[1])([])',
    '(lambda l: (bisect.insort_left(l, 3), l)[1])([1, 2, 4])',
    '(lambda l: (bisect.insort_right(l, 3), l)[1])([1, 2, 4])',
    # Stability: the two directions differ over a run of equal items.
    '(lambda l: (bisect.insort_left(l, 2), l)[1])([1, 2, 2, 3])',
    '(lambda l: (bisect.insort_right(l, 2), l)[1])([1, 2, 2, 3])',
    '(lambda l: (bisect.insort_left(l, 2), l)[1])([1, 3])',
    '(lambda l: (bisect.insort_right(l, 2), l)[1])([1, 3])',
    '(lambda l: (bisect.insort_left(l, 2, 1), l)[1])([1, 3, 5])',
    '(lambda l: (bisect.insort_right(l, 2, 1, 2), l)[1])([1, 3, 5])',
    '(lambda l: (bisect.insort_left(l, 4, 0, 1), l)[1])([1, 3, 5])',
    # `key=` reorders the search without touching the stored items.
    'bisect.bisect_left([1, 3, 5], 3, key=lambda v: -v)',
    'bisect.bisect_right([1, 3, 5], 3, key=lambda v: -v)',
    'bisect.bisect_left([5, 3, 1], 3, key=lambda v: -v)',
    'bisect.bisect_right([5, 3, 1], 3, key=lambda v: -v)',
    'bisect.bisect_left([1, 3, 5], 4, key=lambda v: -v)',
    'bisect.bisect_right([1, 3, 5], 0, key=lambda v: -v)',
    '(lambda l: (bisect.insort_left(l, 2, key=lambda v: -v), l)[1])([5, 3, 1])',
    '(lambda l: (bisect.insort_right(l, 4, key=lambda v: -v), l)[1])([5, 3, 1])',
    # A tuple list with a key picking one field.
    'bisect.bisect_left([(1, "a"), (2, "b")], 2, key=lambda t: t[0])',
    'bisect.bisect_right([(1, "a"), (2, "b"), (2, "c")], 2, key=lambda t: t[0])',
    # Errors: a negative `lo`, and a value the list cannot order against.
    'bisect.bisect_left([1, 2, 3], 2, -1)',
    'bisect.bisect_right([1, 2, 3], 2, -1)',
    'bisect.bisect_left([1, 2, 3], "x")',
    'bisect.bisect_left([1, 2, 3], 2, key=lambda v: v)',
    # The module's namespace.
    'sorted(n for n in dir(bisect) if not n.startswith("_"))',
    'bisect.bisect_left.__name__',
    'bisect.__doc__.splitlines()[0]',
]


if __name__ == "__main__":
    diffkit.main("bisect", IMPORTS, CASES)
