#!/usr/bin/env python3
"""Differential test for the NYXO `heapq` module against CPython 3.14.7.

Every probe is an expression; `diffkit.run` wraps each in a `try` and compares
the `repr` of the value, or the exception type when it raises. A heap's internal
order is not part of CPython's contract, so the probes compare the sequence a
pop loop produces rather than the raw list where the arrangement is ambiguous.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diffkit

IMPORTS = "import heapq"

PRELUDE = """\
def drain(h):
    out = []
    while h:
        out.append(heapq.heappop(h))
    return out

def heaped(items):
    h = list(items)
    heapq.heapify(h)
    return drain(h)

def pushed(items, *extra):
    h = list(items)
    heapq.heapify(h)
    for x in extra:
        heapq.heappush(h, x)
    return (h[0], drain(h))

def pushpop(items, x):
    h = list(items)
    heapq.heapify(h)
    return (heapq.heappushpop(h, x), drain(h))

def replaced(items, x):
    h = list(items)
    heapq.heapify(h)
    return (heapq.heapreplace(h, x), drain(h))
"""

CASES = [
    # --- heapify / heappush / heappop ------------------------------------
    'heaped([5, 1, 3])',
    'heaped([])',
    'heaped([1])',
    'heaped([3, 3, 1, 1, 2])',
    'heaped([0, -1, -2, 5, 4])',
    'heaped([10, 20, 30, 40, 50])',
    'heaped([50, 40, 30, 20, 10])',
    'heaped(list(range(20)))',
    'heaped(list(range(20))[::-1])',
    'heaped([2, 7, 26, 25, 19, 17, 1, 90, 3, 36])',
    'heaped([1.5, -2.25, 0.0, 3.0])',
    'heaped(["pear", "apple", "fig"])',
    'heaped([(2, "b"), (1, "a"), (2, "a")])',
    'heaped([True, False, 1, 0])',
    'heaped([None]) if False else heaped([1, None]) if False else len(heaped([1, 2]))',
    'heaped((5, 1, 3))',
    'heaped(iter([5, 1, 3]))',
    # heappush returns None and keeps the heap invariant.
    'pushed([], 5, 1, 3)',
    'pushed(range(5), 0)',
    'pushed([3, 1], 2, 0)',
    # heappop on a single element and on an empty heap.
    'heaped([7])',
    'heapq.heappop([])',
    'heapq.heappop([1, 2])',
    # --- heappushpop / heapreplace ---------------------------------------
    'heapq.heappushpop([1, 3, 5], 4)',
    'heapq.heappushpop([1, 3, 5], 0)',
    'heapq.heappushpop([1, 3, 5], 9)',
    'heapq.heappushpop([], 1)',
    'heapq.heapreplace([1, 3, 5], 4)',
    'heapq.heapreplace([1, 3, 5], 0)',
    'heapq.heapreplace([], 1)',
    'pushpop([1, 3, 5], 2)',
    'replaced([1, 3, 5], 2)',
    # --- nsmallest / nlargest --------------------------------------------
    'heapq.nsmallest(2, [9, 4, 7])',
    'heapq.nsmallest(0, [9, 4, 7])',
    'heapq.nsmallest(5, [9, 4, 7])',
    'heapq.nsmallest(3, [])',
    'heapq.nsmallest(-1, [9, 4, 7])',
    'heapq.nlargest(2, [9, 4, 7])',
    'heapq.nlargest(0, [9, 4, 7])',
    'heapq.nlargest(5, [9, 4, 7])',
    'heapq.nlargest(3, [])',
    'heapq.nlargest(-1, [9, 4, 7])',
    'heapq.nsmallest(3, ["pear", "apple", "fig", "kiwi"])',
    'heapq.nlargest(3, ["pear", "apple", "fig", "kiwi"])',
    'heapq.nsmallest(2, [(2, "b"), (1, "a"), (2, "a")])',
    'heapq.nlargest(2, [(2, "b"), (1, "a"), (2, "a")])',
    'heapq.nsmallest(3, iter(range(10, 0, -1)))',
    'heapq.nlargest(3, iter(range(10)))',
    'heapq.nsmallest(2, [5, 5, 1])',
    'heapq.nlargest(2, [5, 5, 1])',
    'heapq.nsmallest(3, [1, 2, 3], key=lambda x: -x)',
    'heapq.nlargest(3, [1, 2, 3], key=lambda x: -x)',
    'heapq.nsmallest(1, [3, 1, 2])',
    'heapq.nlargest(1, [3, 1, 2])',
    # --- merge ------------------------------------------------------------
    'list(heapq.merge([1, 3], [2, 4]))',
    'list(heapq.merge())',
    'list(heapq.merge([1, 2]))',
    'list(heapq.merge([], []))',
    'list(heapq.merge([1, 3, 5], [], [2, 4]))',
    'list(heapq.merge([1], [2], [3], [0]))',
    'list(heapq.merge([1, 2], [1, 2]))',
    'list(heapq.merge(["a", "c"], ["b"]))',
    'list(heapq.merge([1, 2], [3, 4], reverse=True))',
    'list(heapq.merge([4, 2], [3, 1], reverse=True))',
    'list(heapq.merge([1, 5], [2, 6], key=lambda x: -x))',
    'list(heapq.merge([1, 3], [2, 4], key=lambda x: x))',
    'list(heapq.merge(iter([1, 3]), iter([2, 4])))',
    'list(heapq.merge([1, 3], [2, 4], reverse=False))',
    # --- maxheap functions (3.14) ----------------------------------------
    'heapq.heapify_max.__name__ if hasattr(heapq, "heapify_max") else "absent"',
    'sorted(n for n in dir(heapq) if not n.startswith("_"))',
]


def main():
    return diffkit.run(
        "heapq",
        IMPORTS,
        CASES,
        PRELUDE,
        verbose="-v" in sys.argv,
    )


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
