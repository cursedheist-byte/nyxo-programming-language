"""`fractions`, exact rational numbers.

A `Fraction` keeps a numerator and a denominator with no common factor and a
positive denominator, so two fractions are equal exactly when their stored pairs
are equal. That normalisation is what makes arithmetic exact: `1/3 + 1/6` is
`1/2`, not the nearest float.
"""


def _gcd(a, b):
    """The greatest common divisor, which is always returned non-negative."""
    a = abs(a)
    b = abs(b)
    while b:
        a, b = b, a % b
    return a


class Fraction:
    """An exact rational number, held in lowest terms."""

    def __init__(self, numerator=0, denominator=None):
        # The source can be a float, a decimal string, another fraction, or a
        # pair of integers, which is what CPython accepts.
        if denominator is None:
            if isinstance(numerator, Fraction):
                self._n = numerator._n
                self._d = numerator._d
                return
            if isinstance(numerator, str):
                text = numerator.strip()
                if "/" in text:
                    left, right = text.split("/")
                    self._set(int(left), int(right))
                else:
                    # A decimal string scales by its own power of ten, so
                    # `Fraction("0.25")` is exact rather than a float round-trip.
                    neg = text.startswith("-")
                    if neg:
                        text = text[1:]
                    if "." in text:
                        whole, frac = text.split(".")
                        scale = 10 ** len(frac)
                        value = int(whole) * scale + int(frac)
                    else:
                        scale = 1
                        value = int(text)
                    self._set(-value if neg else value, scale)
                return
            if isinstance(numerator, float):
                n, d = numerator.as_integer_ratio()
                self._set(n, d)
                return
            self._set(int(numerator), 1)
            return
        self._set(int(numerator), int(denominator))

    def _set(self, n, d):
        """Store `n/d` in lowest terms, with a positive denominator."""
        if d == 0:
            raise ZeroDivisionError("Fraction(1, 0)")
        if d < 0:
            n, d = -n, -d
        g = _gcd(n, d)
        if g:
            n //= g
            d //= g
        self._n = n
        self._d = d

    @property
    def numerator(self):
        return self._n

    @property
    def denominator(self):
        return self._d

    def __repr__(self):
        if self._d == 1:
            return "Fraction(" + str(self._n) + ", 1)"
        return "Fraction(" + str(self._n) + ", " + str(self._d) + ")"

    def __str__(self):
        if self._d == 1:
            return str(self._n)
        return str(self._n) + "/" + str(self._d)

    def __hash__(self):
        return hash((self._n, self._d))

    def _coerce(self, other):
        """`other` as a fraction, so one operator handles every operand type."""
        if isinstance(other, Fraction):
            return other
        if isinstance(other, int):
            return Fraction(other, 1)
        if isinstance(other, float):
            return Fraction(other)
        return None

    def __add__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Fraction(self._n * o._d + o._n * self._d, self._d * o._d)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Fraction(self._n * o._d - o._n * self._d, self._d * o._d)

    def __rsub__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o.__sub__(self)

    def __mul__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Fraction(self._n * o._n, self._d * o._d)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        if o._n == 0:
            raise ZeroDivisionError("Fraction division by zero")
        return Fraction(self._n * o._d, self._d * o._n)

    def __rtruediv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o.__truediv__(self)

    def __floordiv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        q = self.__truediv__(o)
        return q._n // q._d

    def __rfloordiv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o.__floordiv__(self)

    def __mod__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        q = self.__floordiv__(o)
        return self - o * q

    def __rmod__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o.__mod__(self)

    def __divmod__(self, other):
        return (self.__floordiv__(other), self.__mod__(other))

    def __pow__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        if o._d == 1:
            e = o._n
            if e >= 0:
                return Fraction(self._n ** e, self._d ** e)
            if self._n == 0:
                raise ZeroDivisionError("0 cannot be raised to a negative power")
            return Fraction(self._d ** -e, self._n ** -e)
        return float(self) ** float(o)

    def __neg__(self):
        return Fraction(-self._n, self._d)

    def __pos__(self):
        return self

    def __abs__(self):
        return Fraction(abs(self._n), self._d)

    def __eq__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._n == o._n and self._d == o._d

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __lt__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._n * o._d < o._n * self._d

    def __le__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._n * o._d <= o._n * self._d

    def __gt__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._n * o._d > o._n * self._d

    def __ge__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._n * o._d >= o._n * self._d

    def __float__(self):
        return self._n / self._d

    def __int__(self):
        # Truncation toward zero, which is what `int()` does to a float too.
        if self._n < 0:
            return -((-self._n) // self._d)
        return self._n // self._d

    def __trunc__(self):
        return self.__int__()

    def __floor__(self):
        return self._n // self._d

    def __ceil__(self):
        return -((-self._n) // self._d)

    def __round__(self, ndigits=None):
        if ndigits is None:
            # A half-integer rounds to the even neighbour, as `round` does.
            fl = self.__floor__()
            diff = self - fl
            if diff == Fraction(1, 2):
                return fl if fl % 2 == 0 else fl + 1
            return fl if diff < Fraction(1, 2) else fl + 1
        scale = 10 ** ndigits
        return Fraction(round(self * scale), scale)

    def __bool__(self):
        return self._n != 0

    def is_integer(self):
        """Whether the value is a whole number."""
        return self._d == 1

    def as_integer_ratio(self):
        """The numerator and denominator, which are already in lowest terms."""
        return (self._n, self._d)

    def limit_denominator(self, max_denominator=1000000):
        """The closest fraction whose denominator is at most the bound."""
        if max_denominator < 1:
            raise ValueError("max_denominator should be at least 1")
        if self._d <= max_denominator:
            return self
        # The continued-fraction expansion gives the closest approximation at
        # each level, so the last one within the bound is the answer.
        p0, q0, p1, q1 = 0, 1, 1, 0
        n, d = self._n, self._d
        while True:
            a = n // d
            q2 = q0 + a * q1
            if q2 > max_denominator:
                break
            p0, q0, p1, q1 = p1, q1, p0 + a * p1, q2
            n, d = d, n - a * d
        k = (max_denominator - q0) // q1
        bound1 = Fraction(p0 + k * p1, q0 + k * q1)
        bound2 = Fraction(p1, q1)
        if abs(bound2 - self) <= abs(bound1 - self):
            return bound2
        return bound1
