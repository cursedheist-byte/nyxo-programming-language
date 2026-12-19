"""`bisect`, binary search over an already sorted list.

Each helper takes the list, the value, and optional `lo`/`hi` bounds. The
`_left`/`_right` pair differ only where the value already occurs: `_left` gives
the position before the run of equal items and `_right` the position after it,
which is what makes `insort_left` and `insort_right` stable.
"""


def bisect_right(a, x, lo=0, hi=None):
    """The index after the last item equal to `x`."""
    if lo < 0:
        raise ValueError("lo must be non-negative")
    if hi is None:
        hi = len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if x < a[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def bisect_left(a, x, lo=0, hi=None):
    """The index of the first item equal to `x`."""
    if lo < 0:
        raise ValueError("lo must be non-negative")
    if hi is None:
        hi = len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def insort_right(a, x, lo=0, hi=None):
    """Insert `x` after any equal items."""
    a.insert(bisect_right(a, x, lo, hi), x)


def insort_left(a, x, lo=0, hi=None):
    """Insert `x` before any equal items."""
    a.insert(bisect_left(a, x, lo, hi), x)


# The module's own names for the two directions, which older code uses.
bisect = bisect_right
insort = insort_right
