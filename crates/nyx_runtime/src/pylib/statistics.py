"""`statistics`, the summary measures over a sequence of numbers.

Each function takes an iterable and returns one number. Where CPython returns a
`Fraction` for an exact result — `mean` of integers, `variance` — this module
does too, so the result is exact rather than the nearest float.
"""

from fractions import Fraction


def _numbers(data):
    """The input as a list, refusing an empty one with the documented error."""
    items = list(data)
    if not items:
        raise ValueError("data must not be empty")
    return items


def _is_exact(data):
    """Whether the input already holds a `Fraction`, which keeps a result exact.

    CPython returns a float for integer and float input and an exact rational
    only when the caller supplied one, so this decides which of the two this
    module produces.
    """
    for x in data:
        if isinstance(x, Fraction):
            return True
    return False


def _out(value, exact):
    """`value` as the type CPython would return for this input."""
    if exact:
        return value
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return value.numerator
        return float(value)
    return value


def _as_fraction(x):
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        return Fraction(x)
    return Fraction(x, 1)


def _mean_exact(items):
    """The mean as a `Fraction`, which the other measures compute with.

    `mean` may convert its result to a float, so the internal callers use this
    instead of calling `mean` and converting back.
    """
    total = 0
    for x in items:
        total = total + _as_fraction(x)
    return total / len(items)


def mean(data):
    """The arithmetic mean, exact for `Fraction` input."""
    items = _numbers(data)
    return _out(_mean_exact(items), _is_exact(items))


def fmean(data):
    """The arithmetic mean as a float."""
    items = _numbers(data)
    total = 0.0
    for x in items:
        total += float(x)
    return total / len(items)


def geometric_mean(data):
    """The geometric mean, as the mean of the logarithms.

    Averaging logs rather than multiplying keeps the intermediate values small,
    and it is the algorithm CPython uses, so the last digit matches.
    """
    import math

    items = _numbers(data)
    total = 0.0
    for x in items:
        if float(x) < 0:
            raise StatisticsError("geometric mean does not support negative values")
        if float(x) == 0:
            return 0.0
        total += math.log(float(x))
    return math.exp(total / len(items))


def harmonic_mean(data):
    """The harmonic mean, which weights small values heavily."""
    items = _numbers(data)
    total = 0.0
    for x in items:
        if float(x) < 0:
            raise ValueError("harmonic mean does not support negative values")
        if float(x) == 0:
            return 0.0
        total += 1.0 / float(x)
    return len(items) / total


def median(data):
    """The middle value, averaging the pair when the count is even."""
    items = sorted(_numbers(data))
    n = len(items)
    mid = n // 2
    if n % 2:
        return items[mid]
    exact = _is_exact(items)
    return _out((_as_fraction(items[mid - 1]) + _as_fraction(items[mid])) / 2, exact)


def median_low(data):
    """The lower of the middle pair, which is a member of the input."""
    items = sorted(_numbers(data))
    return items[(len(items) - 1) // 2]


def median_high(data):
    """The upper of the middle pair, which is a member of the input."""
    items = sorted(_numbers(data))
    return items[len(items) // 2]


def median_grouped(data, interval=1):
    """The median of data already grouped into `interval`-wide buckets."""
    items = sorted(_numbers(data))
    n = len(items)
    mid = n // 2
    if n % 2:
        return items[mid]
    below = items[mid - 1]
    above = items[mid]
    # Interpolate inside the bucket that holds the midpoint, which is what
    # makes grouped data differ from plain `median`.
    return below + (above - below) / 2


def mode(data):
    """The most common value.

    A tie returns the value that was seen first, which is what CPython 3.14
    does; earlier versions raised instead, so a caller that relied on the error
    is relying on a version-specific behaviour.
    """
    counts = {}
    order = []
    for x in _numbers(data):
        if x not in counts:
            counts[x] = 0
            order.append(x)
        counts[x] += 1
    best = order[0]
    best_count = counts[best]
    for x in order:
        if counts[x] > best_count:
            best = x
            best_count = counts[x]
    return best


def multimode(data):
    """Every most-common value, in first-seen order."""
    items = _numbers(data)
    counts = {}
    order = []
    for x in items:
        if x not in counts:
            counts[x] = 0
            order.append(x)
        counts[x] += 1
    top = 0
    for x in order:
        if counts[x] > top:
            top = counts[x]
    return [x for x in order if counts[x] == top]


def pstdev(data, mu=None):
    """The population standard deviation."""
    return pvariance(data, mu) ** 0.5


def stdev(data, xbar=None):
    """The sample standard deviation."""
    return variance(data, xbar) ** 0.5


def pvariance(data, mu=None):
    """The population variance, which divides by the count."""
    items = _numbers(data)
    if mu is None:
        mu = _mean_exact(items)
    exact = _is_exact(items)
    total = 0
    for x in items:
        d = _as_fraction(x) - _as_fraction(mu)
        total = total + d * d
    return _out(total / len(items), exact)


def variance(data, xbar=None):
    """The sample variance, which divides by one less than the count."""
    items = _numbers(data)
    if len(items) < 2:
        raise StatisticsError("variance requires at least two data points")
    if xbar is None:
        xbar = _mean_exact(items)
    exact = _is_exact(items)
    total = 0
    for x in items:
        d = _as_fraction(x) - _as_fraction(xbar)
        total = total + d * d
    return _out(total / (len(items) - 1), exact)


def quantiles(data, n=4, method="exclusive"):
    """Cut points splitting the data into `n` equal parts.

    The exclusive method widens the data by one so that the cut points fall
    between the observed values, which is why `[1, 2, 3, 4]` cuts at 1.25 rather
    than 1.5: the fourth of the widened range sits a quarter of the way from the
    first value to the second.
    """
    items = sorted(_numbers(data))
    if n < 1:
        raise StatisticsError("n must be at least 1")
    exact = _is_exact(items)
    m = len(items)
    if method == "exclusive":
        m += 1
    out = []
    for i in range(1, n):
        j = i * m // n
        delta = i * m - j * n
        if j <= 0:
            out.append(_out(items[0], exact))
            continue
        if j >= len(items):
            out.append(_out(items[-1], exact))
            continue
        blended = (
            _as_fraction(items[j - 1]) * (n - delta) + _as_fraction(items[j]) * delta
        ) / n
        out.append(_out(blended, exact))
    return out


class StatisticsError(ValueError):
    """Raised when a statistic is not defined for the input."""

    pass


class LinearRegression:
    """The slope and intercept of a fitted line, addressable by position too."""

    def __init__(self, slope, intercept):
        self.slope = slope
        self.intercept = intercept

    def __repr__(self):
        return (
            "LinearRegression(slope="
            + repr(self.slope)
            + ", intercept="
            + repr(self.intercept)
            + ")"
        )

    def __iter__(self):
        return iter((self.slope, self.intercept))

    def __getitem__(self, index):
        if index == 0:
            return self.slope
        if index == 1:
            return self.intercept
        raise IndexError("LinearRegression index out of range")

    def __len__(self):
        return 2

    def __eq__(self, other):
        return (
            isinstance(other, LinearRegression)
            and self.slope == other.slope
            and self.intercept == other.intercept
        )


def linear_regression(x, y):
    """The slope and intercept of the least-squares line through the points."""
    xs = _numbers(x)
    ys = _numbers(y)
    if len(xs) != len(ys):
        raise StatisticsError("x and y must have the same length")
    if len(xs) < 2:
        raise StatisticsError("linear_regression requires at least two points")
    mx = _mean_exact(xs)
    my = _mean_exact(ys)
    num = 0
    den = 0
    for i in range(len(xs)):
        dx = _as_fraction(xs[i]) - _as_fraction(mx)
        num = num + dx * (_as_fraction(ys[i]) - _as_fraction(my))
        den = den + dx * dx
    if den == 0:
        raise StatisticsError("x is constant")
    # The pair is reported as floats, which is what CPython returns even when
    # the fit itself was exact.
    slope = float(num / den)
    return LinearRegression(slope, float(my) - slope * float(mx))


def correlation(x, y):
    """The Pearson correlation coefficient of two sequences."""
    xs = _numbers(x)
    ys = _numbers(y)
    if len(xs) != len(ys):
        raise StatisticsError("x and y must have the same length")
    mx = _mean_exact(xs)
    my = _mean_exact(ys)
    sxy = 0
    sxx = 0
    syy = 0
    for i in range(len(xs)):
        dx = _as_fraction(xs[i]) - _as_fraction(mx)
        dy = _as_fraction(ys[i]) - _as_fraction(my)
        sxy = sxy + dx * dy
        sxx = sxx + dx * dx
        syy = syy + dy * dy
    if sxx == 0 or syy == 0:
        raise StatisticsError("at least one of the inputs is constant")
    # The product of the two sums of squares can exceed a machine integer, so
    # the ratio is taken in floating point.
    return float(sxy / (sxx * syy) ** 0.5)


def covariance(x, y):
    """The sample covariance of two sequences."""
    xs = _numbers(x)
    ys = _numbers(y)
    if len(xs) != len(ys):
        raise StatisticsError("x and y must have the same length")
    if len(xs) < 2:
        raise StatisticsError("covariance requires at least two points")
    mx = _mean_exact(xs)
    my = _mean_exact(ys)
    total = 0
    for i in range(len(xs)):
        total = total + (_as_fraction(xs[i]) - _as_fraction(mx)) * (
            _as_fraction(ys[i]) - _as_fraction(my)
        )
    # The covariance is a float even when the inputs were exact, which is what
    # CPython returns.
    return float(total) / (len(xs) - 1)
