"""The numeric tower.

The classes describe the relationships between the numeric types rather than
implementing arithmetic: a caller uses them to ask `isinstance(x, Integral)`
before deciding how to treat a value. The concrete built-in types are registered
against the abstractions they satisfy, so the tower is descriptive and can be
extended without touching this module.

`Fraction` and `Decimal` register themselves when they are imported, which is
why the registrations below are guarded: a program that never imports
`fractions` should not have a `Fraction` name invented for it.
"""


class Number:
    """The root of the numeric tower.

    Deliberately not a subclass of any other numeric type: a complex number is a
    `Number` but not a `Real`, and registering it as one would make
    `isinstance(1j, Real)` lie.
    """

    def __complex__(self):
        return complex(self)

    def __bool__(self):
        return self != 0

    def __neg__(self):
        return -self.__complex__()


class Complex(Number):
    """A number with a real and an imaginary part."""

    def __complex__(self):
        return complex(self)

    def __bool__(self):
        return self != 0

    def __neg__(self):
        return -self.__complex__()


class Real(Complex):
    """A number with no imaginary part."""

    def __float__(self):
        return float(self)

    def __trunc__(self):
        raise NotImplementedError

    def __floor__(self):
        raise NotImplementedError

    def __ceil__(self):
        raise NotImplementedError

    def __round__(self, ndigits=None):
        raise NotImplementedError

    def __neg__(self):
        return -self.__float__()


class Rational(Real):
    """A number expressible as a ratio of integers."""

    @property
    def numerator(self):
        raise NotImplementedError

    @property
    def denominator(self):
        raise NotImplementedError

    def __float__(self):
        return self.numerator / self.denominator

    def __neg__(self):
        return -self.__float__()


class Integral(Rational):
    """A whole number."""

    def __int__(self):
        return int(self)

    def __index__(self):
        return int(self)

    def __float__(self):
        return float(self.numerator) / float(self.denominator)

    def __neg__(self):
        return -self.__int__()


# The built-in numeric types satisfy the abstraction they belong to. `bool` is an
# `int` in Python, so it is registered against `Integral` too rather than relying
# on a subclass relation this runtime does not model.
for _cls in (int, bool):
    Integral.register(_cls)
Real.register(float)
Complex.register(complex)
del _cls


def _register_decimal():
    """Register `decimal.Decimal` when that module is available.

    `Decimal` is not a `Real` — it deliberately does not interoperate with
    `float` — but it is a `Number`, which is what callers test for.
    """
    try:
        from decimal import Decimal
    except ImportError:
        return
    Number.register(Decimal)


def _register_fraction():
    """Register `fractions.Fraction`, which is a `Rational` by construction."""
    try:
        from fractions import Fraction
    except ImportError:
        return
    Rational.register(Fraction)


_register_fraction()
_register_decimal()
