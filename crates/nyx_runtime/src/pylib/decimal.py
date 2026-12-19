"""`decimal`, exact decimal arithmetic.

A `Decimal` is a sign, a string of digit characters and an exponent, which is
the same three-part form CPython keeps: the value is
`(-1)**sign * int(digits) * 10**exponent`. Holding the digits apart is what
makes the arithmetic exact and keeps precision a decision separate from value,
so `1.10` and `1.1` are different Decimals that compare equal.

Digits are stored as a string rather than an int because this tier's `int` is
64-bit and a decimal coefficient is not. The helpers below do schoolbook
addition, subtraction, multiplication and long division over digit strings, so
a result is exact for any precision rather than silently wrapping. That is
slower than a bignum and it is the reason the transcendental operations
(`exp`, `ln`, `log10`, `sqrt`, `power`) are not implemented: they need
arbitrary-precision intermediate products to be correctly rounded, which this
representation makes impractical. Every operation that is implemented is exact
before rounding.

Unsupported and documented as such: `exp`, `ln`, `log10`, `sqrt`, `power`
except through `**` with an integral exponent, `fma`, the logical operations
(`logical_and`, `logical_or`, `logical_xor`, `logical_invert`), `next_plus`,
`next_minus`, `next_toward`, `rotate`, `shift`, `scaleb`, `logb`, and the
`format` mini-language beyond the `f`, `e`, `g` and `%` presentations. Each of
those raises `NotImplementedError` naming itself rather than returning a wrong
answer.
"""


# ---------------------------------------------------------------------------
# Digit-string helpers
#
# A coefficient is a string of digits, most significant first, with no leading
# zeros except for the single "0".
# ---------------------------------------------------------------------------


def _is_int_text(text):
    """Whether `text` is an optionally signed run of digits."""
    if not text:
        return False
    if text[0] in "+-":
        text = text[1:]
    return len(text) > 0 and text.isdigit()


def _syntax_error(text, context):
    """Signal that a malformed number string was read.

    The failure is reported as `ConversionSyntax`, which `Context.signal` maps
    to `InvalidOperation`, so a context that traps `InvalidOperation` raises it
    and one that does not simply gets a NaN.
    """
    if context is None:
        context = getcontext()
    context.signal(ConversionSyntax, "Invalid literal for Decimal: %r" % text)
    return _nan()


def _strip(digits):
    """`digits` without leading zeros, keeping at least one digit."""
    out = digits.lstrip("0")
    return out if out else "0"


def _cmp_digits(a, b):
    """-1, 0 or 1 as two non-negative coefficients compare."""
    a = _strip(a)
    b = _strip(b)
    if len(a) != len(b):
        return -1 if len(a) < len(b) else 1
    if a == b:
        return 0
    return -1 if a < b else 1


def _add_digits(a, b):
    """The sum of two non-negative coefficients."""
    out = []
    carry = 0
    i = len(a) - 1
    j = len(b) - 1
    while i >= 0 or j >= 0 or carry:
        total = carry
        if i >= 0:
            total += ord(a[i]) - 48
            i -= 1
        if j >= 0:
            total += ord(b[j]) - 48
            j -= 1
        out.append(chr(48 + total % 10))
        carry = total // 10
    out.reverse()
    return _strip("".join(out))


def _sub_digits(a, b):
    """`a - b` for `a >= b`, both non-negative coefficients."""
    out = []
    borrow = 0
    i = len(a) - 1
    j = len(b) - 1
    while i >= 0:
        total = ord(a[i]) - 48 - borrow
        if j >= 0:
            total -= ord(b[j]) - 48
            j -= 1
        if total < 0:
            total += 10
            borrow = 1
        else:
            borrow = 0
        out.append(chr(48 + total))
        i -= 1
    out.reverse()
    return _strip("".join(out))


def _mul_digits(a, b):
    """The product of two non-negative coefficients."""
    a = _strip(a)
    b = _strip(b)
    if a == "0" or b == "0":
        return "0"
    out = [0] * (len(a) + len(b))
    for i in range(len(a) - 1, -1, -1):
        carry = 0
        ai = ord(a[i]) - 48
        for j in range(len(b) - 1, -1, -1):
            total = out[i + j + 1] + ai * (ord(b[j]) - 48) + carry
            out[i + j + 1] = total % 10
            carry = total // 10
        out[i] += carry
    text = "".join([chr(48 + d) for d in out])
    return _strip(text)


def _divmod_digits(a, b):
    """`(quotient, remainder)` for two non-negative coefficients."""
    a = _strip(a)
    b = _strip(b)
    if b == "0":
        raise ZeroDivisionError("division by zero")
    if _cmp_digits(a, b) < 0:
        return ("0", a)
    quotient = []
    remainder = "0"
    for ch in a:
        remainder = _strip(remainder + ch)
        q = 0
        while _cmp_digits(remainder, b) >= 0:
            remainder = _sub_digits(remainder, b)
            q += 1
        quotient.append(chr(48 + q))
    return (_strip("".join(quotient)), remainder)


def _div_exact(a, b):
    """`a / b` where `b` divides `a`, as a coefficient."""
    quotient, remainder = _divmod_digits(a, b)
    return _strip(quotient)


def _gcd_digits(a, b):
    """The greatest common divisor of two non-negative coefficients."""
    a = _strip(a)
    b = _strip(b)
    while b != "0":
        _, remainder = _divmod_digits(a, b)
        a = b
        b = remainder
    return a


def _mul10(digits, n):
    """`digits * 10**n` for `n >= 0`."""
    if n <= 0 or _strip(digits) == "0":
        return _strip(digits) if n >= 0 else digits
    return _strip(digits) + "0" * n


def _inc(digits):
    """A coefficient plus one."""
    return _add_digits(_strip(digits), "1")


def _all_zeros(digits, at):
    """Whether `digits[at:]` is all zeros."""
    for i in range(at, len(digits)):
        if digits[i] != "0":
            return False
    return True


def _exact_half(digits, at):
    """Whether the part of `digits` from `at` is exactly half a unit."""
    return digits[at] == "5" and _all_zeros(digits, at + 1)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DecimalException(ArithmeticError):
    """The base of every condition `decimal` can signal."""


class Clamped(DecimalException):
    """An exponent outside the context's range was pulled into it."""


class InvalidOperation(DecimalException):
    """The operation has no defined result; the result is a NaN."""


class ConversionSyntax(InvalidOperation):
    """A string could not be read as a number; the result is a NaN."""


class DivisionByZero(DecimalException, ZeroDivisionError):
    """A division by zero, where the dividend is not also zero."""


class DivisionImpossible(InvalidOperation):
    """Integer division would need more than `prec` digits."""


class DivisionUndefined(InvalidOperation, ZeroDivisionError):
    """Zero divided by zero."""


class Inexact(DecimalException):
    """The result was rounded, losing information."""


class InvalidContext(InvalidOperation):
    """The context itself is inconsistent."""


class Rounded(DecimalException):
    """Digits were removed from the result."""


class Subnormal(DecimalException):
    """The result is smaller than the smallest normal number."""


class Overflow(Inexact, Rounded):
    """The exponent is too large for the context."""


class Underflow(Inexact, Rounded, Subnormal):
    """The result is too small, and inexact."""


class FloatOperation(DecimalException, TypeError):
    """A float was mixed with a Decimal where that is disallowed."""


# The nine signals a context tracks. The subclasses above (ConversionSyntax,
# DivisionImpossible, DivisionUndefined, InvalidContext) are reported through
# their parent, which is what CPython does.
# Conditions that report as a broader signal, as CPython's `_condition_map`
# does: integer division that needs too many digits is an invalid operation,
# and so are a bad string, zero over zero, and an inconsistent context.
_CONDITION_MAP = {
    ConversionSyntax: InvalidOperation,
    DivisionImpossible: InvalidOperation,
    DivisionUndefined: InvalidOperation,
    InvalidContext: InvalidOperation,
}

# The order CPython prints signals in. It is libmpdec's signal numbering, not
# the order of its own `_signals` list nor alphabetical order, and matching it
# keeps `repr` byte-identical.
_REPR_ORDER = (
    Clamped,
    InvalidOperation,
    DivisionByZero,
    Inexact,
    FloatOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
)

_SIGNALS = (
    InvalidOperation,
    FloatOperation,
    DivisionByZero,
    Overflow,
    Underflow,
    Subnormal,
    Inexact,
    Rounded,
    Clamped,
)

# What a fresh context traps. CPython traps exactly these three.
_DEFAULT_TRAPS = (InvalidOperation, DivisionByZero, Overflow)


# ---------------------------------------------------------------------------
# Rounding modes
# ---------------------------------------------------------------------------

ROUND_CEILING = "ROUND_CEILING"
ROUND_DOWN = "ROUND_DOWN"
ROUND_FLOOR = "ROUND_FLOOR"
ROUND_HALF_DOWN = "ROUND_HALF_DOWN"
ROUND_HALF_EVEN = "ROUND_HALF_EVEN"
ROUND_HALF_UP = "ROUND_HALF_UP"
ROUND_UP = "ROUND_UP"
ROUND_05UP = "ROUND_05UP"

_ROUNDING_MODES = (
    ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_DOWN,
    ROUND_HALF_EVEN, ROUND_HALF_UP, ROUND_UP, ROUND_05UP,
)

# The limits CPython's C implementation accepts. A value outside them is
# rejected rather than clamped.
MAX_PREC = 999999999999999999
MAX_EMAX = 999999999999999999
MIN_EMIN = -999999999999999999
MIN_ETINY = MIN_EMIN - (MAX_PREC - 1)


def _round_down(digits, sign, keep):
    """Toward zero: -1, 0 or 1 as the removed part is negative, zero, positive."""
    if _all_zeros(digits, keep):
        return 0
    return -1


def _round_up(digits, sign, keep):
    """Away from zero."""
    return -_round_down(digits, sign, keep)


def _round_half_up(digits, sign, keep):
    """Nearest, with an exact half going away from zero."""
    if ord(digits[keep]) - 48 >= 5:
        return 1
    if _all_zeros(digits, keep):
        return 0
    return -1


def _round_half_down(digits, sign, keep):
    """Nearest, with an exact half going toward zero."""
    if _exact_half(digits, keep):
        return -1
    return _round_half_up(digits, sign, keep)


def _round_half_even(digits, sign, keep):
    """Nearest, with an exact half going to the even last digit."""
    if _exact_half(digits, keep) and (keep == 0 or
                                      (ord(digits[keep - 1]) - 48) % 2 == 0):
        return -1
    return _round_half_up(digits, sign, keep)


def _round_ceiling(digits, sign, keep):
    """Toward positive infinity."""
    if sign:
        return _round_down(digits, sign, keep)
    return -_round_down(digits, sign, keep)


def _round_floor(digits, sign, keep):
    """Toward negative infinity."""
    if sign:
        return -_round_down(digits, sign, keep)
    return _round_down(digits, sign, keep)


def _round_05up(digits, sign, keep):
    """Away from zero only when the last kept digit is 0 or 5."""
    if keep and digits[keep - 1] not in ("0", "5"):
        return _round_down(digits, sign, keep)
    return -_round_down(digits, sign, keep)


_ROUNDERS = {
    ROUND_CEILING: _round_ceiling,
    ROUND_DOWN: _round_down,
    ROUND_FLOOR: _round_floor,
    ROUND_HALF_DOWN: _round_half_down,
    ROUND_HALF_EVEN: _round_half_even,
    ROUND_HALF_UP: _round_half_up,
    ROUND_UP: _round_up,
    ROUND_05UP: _round_05up,
}


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


class _Signals:
    """The `flags` and `traps` mapping, keyed by signal class.

    CPython exposes these as a dict-like object with nine keys. A plain dict
    will not do: reading a signal that was never set has to give False, and
    looking up a subclass such as `ConversionSyntax` has to answer for its
    parent. This class supplies both.
    """

    def __init__(self, initial=None):
        self._data = {}
        for signal in _SIGNALS:
            self._data[signal] = False
        if initial is not None:
            for signal in _SIGNALS:
                self._data[signal] = bool(initial.get(signal, False))

    def __getitem__(self, key):
        if key in self._data:
            return self._data[key]
        for signal in _SIGNALS:
            if issubclass(key, signal) or issubclass(signal, key):
                return False
        raise KeyError("valid values for signals are the signal "
                       "classes")

    def __setitem__(self, key, value):
        self._data[key] = bool(value)

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def items(self):
        return self._data.items()

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def get(self, key, default=None):
        if key in self._data:
            return self._data[key]
        return default

    def copy(self):
        """A plain dict of the current state, as CPython returns."""
        return dict(self._data)

    def update(self, other):
        for key in self._data:
            self._data[key] = bool(other.get(key, False))

    def __eq__(self, other):
        if isinstance(other, _Signals):
            return self._data == other._data
        if isinstance(other, dict):
            for key in self._data:
                if self._data[key] != bool(other.get(key, False)):
                    return False
            return True
        return NotImplemented

    def __repr__(self):
        pairs = ["%r:%r" % (s, self._data[s]) for s in _SIGNALS]
        return "{%s}" % ", ".join(pairs)


class Context:
    """The precision, rounding mode, exponent range and signal state."""

    __slots__ = ("_prec", "_rounding", "_Emin", "_Emax", "_capitals",
                 "_clamp", "_flags", "_traps")

    def __init__(self, prec=28, rounding=ROUND_HALF_EVEN, Emin=-999999,
                 Emax=999999, capitals=1, clamp=0, flags=None, traps=None):
        self._flags = _Signals()
        self._traps = _Signals()
        for signal in _DEFAULT_TRAPS:
            self._traps[signal] = True
        self.prec = prec
        self.rounding = rounding
        self.Emin = Emin
        self.Emax = Emax
        self.capitals = capitals
        self.clamp = clamp
        if flags is not None:
            self.flags = flags
        if traps is not None:
            self.traps = traps

    # --- validated attributes --------------------------------------------

    @property
    def prec(self):
        return self._prec

    @prec.setter
    def prec(self, value):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("prec must be an integer")
        if value < 1:
            raise ValueError("valid range for prec is [1, MAX_PREC]")
        if value > MAX_PREC:
            raise OverflowError("Python int too large to convert to C ssize_t")
        self._prec = value

    @property
    def rounding(self):
        return self._rounding

    @rounding.setter
    def rounding(self, value):
        if value not in _ROUNDING_MODES:
            raise TypeError("valid values for rounding are: ROUND_CEILING, "
                            "ROUND_FLOOR, ROUND_UP, ROUND_DOWN, "
                            "ROUND_HALF_UP, ROUND_HALF_DOWN, ROUND_HALF_EVEN, "
                            "ROUND_05UP")
        self._rounding = value

    @property
    def Emin(self):
        return self._Emin

    @Emin.setter
    def Emin(self, value):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Emin must be an integer")
        if value > 0:
            raise ValueError("valid range for Emin is [MIN_EMIN, 0]")
        if value < MIN_EMIN:
            raise OverflowError("Python int too large to convert to C ssize_t")
        self._Emin = value

    @property
    def Emax(self):
        return self._Emax

    @Emax.setter
    def Emax(self, value):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Emax must be an integer")
        if value < 0:
            raise ValueError("valid range for Emax is [0, MAX_EMAX]")
        if value > MAX_EMAX:
            raise OverflowError("Python int too large to convert to C ssize_t")
        self._Emax = value

    @property
    def capitals(self):
        return self._capitals

    @capitals.setter
    def capitals(self, value):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("capitals must be an integer")
        if value not in (0, 1):
            raise ValueError("valid values for capitals are 0 or 1")
        self._capitals = value

    @property
    def clamp(self):
        return self._clamp

    @clamp.setter
    def clamp(self, value):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("clamp must be an integer")
        if value not in (0, 1):
            raise ValueError("valid values for clamp are 0 or 1")
        self._clamp = value

    @property
    def flags(self):
        return self._flags

    @flags.setter
    def flags(self, value):
        if not isinstance(value, (dict, _Signals)):
            raise KeyError("invalid signal dict")
        for signal in _SIGNALS:
            self._flags[signal] = bool(value.get(signal, False))

    @property
    def traps(self):
        return self._traps

    @traps.setter
    def traps(self, value):
        if not isinstance(value, (dict, _Signals)):
            raise KeyError("invalid signal dict")
        for signal in _SIGNALS:
            self._traps[signal] = bool(value.get(signal, False))

    # --- exponent bounds -------------------------------------------------

    def Etiny(self):
        """The smallest exponent a subnormal result can have."""
        return self.Emin - (self.prec - 1)

    def Etop(self):
        """The largest exponent a clamped result can have."""
        return self.Emax - (self.prec - 1)

    # --- signals ---------------------------------------------------------

    def clear_flags(self):
        """Clear every flag back to false."""
        for signal in _SIGNALS:
            self._flags[signal] = False

    def clear_traps(self):
        """Stop trapping every condition."""
        for signal in _SIGNALS:
            self._traps[signal] = False

    def signal(self, signal, explanation=None):
        """Record `signal`, and raise it if this context traps it.

        Some conditions are refinements of a simpler signal: an unreadable
        string, an impossible integer division, dividing zero by zero and an
        inconsistent context all report as `InvalidOperation`, carrying the
        finer class as their argument. `_CONDITION_MAP` holds that mapping.
        """
        condition = _CONDITION_MAP.get(signal)
        self._flags[signal] = True
        if condition is not None:
            self._flags[condition] = True
            if self._traps.get(condition, False):
                raise condition(signal)
            return _nan()
        if self._traps.get(signal, False):
            raise signal(explanation)
        return _nan()

    # --- copies ----------------------------------------------------------

    def copy(self):
        """An independent copy of this context."""
        new = Context(self.prec, self.rounding, self.Emin, self.Emax,
                      self.capitals, self.clamp)
        new.flags = self._flags
        new.traps = self._traps
        return new

    def __copy__(self):
        return self.copy()

    def __reduce__(self):
        return (Context, (self.prec, self.rounding, self.Emin, self.Emax,
                          self.capitals, self.clamp,
                          self._flags.copy(), self._traps.copy()))

    def __repr__(self):
        # CPython prints the raised signals in the order of its own `_signals`
        # list, which is neither declaration nor alphabetical order.
        flags = [s.__name__ for s in _REPR_ORDER if self._flags[s]]
        traps = [s.__name__ for s in _REPR_ORDER if self._traps[s]]
        return ("Context(prec=%d, rounding=%s, Emin=%d, Emax=%d, capitals=%d, "
                "clamp=%d, flags=[%s], traps=[%s])"
                % (self.prec, self.rounding, self.Emin, self.Emax,
                   self.capitals, self.clamp, ", ".join(flags),
                   ", ".join(traps)))

    # CPython's Context defines neither `__eq__` nor `__hash__`, so two
    # contexts holding the same settings are still different objects and
    # compare unequal. Leaving both undefined here keeps that behaviour.


class _ContextHolder:
    """Holds the module-level context.

    The module has to expose the current context as a live object - reading
    `decimal.getcontext().prec` after `getcontext().prec = 5` must give 5 - but
    a class body in this tier cannot carry a mutable module global through
    `setcontext`. A one-element list behind an attribute keeps the identity
    stable while allowing replacement.
    """

    def __init__(self, context):
        self.current = context


_HOLDER = _ContextHolder(Context())


def getcontext():
    """The context operations use when none is passed."""
    return _HOLDER.current


def setcontext(context):
    """Replace the context operations use."""
    if not isinstance(context, Context):
        raise TypeError("context must be a Context")
    _HOLDER.current = context


class localcontext:
    """Run a block with a temporary context, restoring the old one on exit."""

    def __init__(self, ctx=None):
        if ctx is None:
            ctx = getcontext().copy()
        elif not isinstance(ctx, Context):
            raise TypeError("localcontext argument must be a Context")
        self._new = ctx
        self._saved = None

    def __enter__(self):
        self._saved = _HOLDER.current
        _HOLDER.current = self._new
        return self._new

    def __exit__(self, exc_type, exc_value, traceback):
        _HOLDER.current = self._saved
        return False

# ---------------------------------------------------------------------------
# The Decimal class
# ---------------------------------------------------------------------------

_F = "F"   # exponent marker for an infinity
_N = "N"   # exponent marker for a signalling NaN
_n = "n"   # exponent marker for a quiet NaN

_SPECIAL_EXPONENTS = (_F, _n, _N)

# The twelve total-order classes, from least to greatest.
_TOTAL_ORDER = {
    "-NaN": 0, "-sNaN": 1, "-Infinity": 2, "-Normal": 3, "-Subnormal": 4,
    "-Zero": 5, "+Zero": 6, "+Subnormal": 7, "+Normal": 8, "+Infinity": 9,
    "+sNaN": 10, "+NaN": 11,
}


def _make(sign, digits, exponent):
    """Build a Decimal from its three parts, without validating them.

    The coefficient of a NaN is its diagnostic payload, an ordinary digit
    string that may be empty, so it must not be normalised here: stripping
    `""` would turn `NaN` into `NaN0`.
    """
    self = object.__new__(Decimal)
    self._sign = sign
    self._digits = digits if exponent in (_n, _N) else _strip(digits)
    self._exp = exponent
    return self


def _nan():
    """The quiet NaN an invalid operation produces."""
    return _make(0, "", _n)


def _infinity(sign):
    return _make(sign, "", _F)


def _zero(sign, exponent):
    return _make(sign, "0", exponent)


def _dec(value):
    """`value` as a Decimal, converting as the constructor would."""
    if isinstance(value, Decimal):
        return value
    return Decimal(value)


def _is_special(d):
    return d._exp in _SPECIAL_EXPONENTS


def _is_nan(d):
    return d._exp == _n or d._exp == _N


def _is_snan(d):
    return d._exp == _N


def _is_infinite(d):
    return d._exp == _F


def _is_zero(d):
    return d._exp not in _SPECIAL_EXPONENTS and _strip(d._digits) == "0"


def _adjusted(d):
    """The exponent of the most significant digit."""
    if d._exp in _SPECIAL_EXPONENTS:
        return 0
    coefficient = _strip(d._digits)
    if coefficient == "0":
        return d._exp
    return d._exp + len(coefficient) - 1


def _kind(d):
    """Which of the twelve total-order classes `d` falls in."""
    if d._exp == _n:
        return "-NaN" if d._sign else "+NaN"
    if d._exp == _N:
        return "-sNaN" if d._sign else "+sNaN"
    if d._exp == _F:
        return "-Infinity" if d._sign else "+Infinity"
    if _is_zero(d):
        return "-Zero" if d._sign else "+Zero"
    if _adjusted(d) < getcontext().Emin:
        return "-Subnormal" if d._sign else "+Subnormal"
    return "-Normal" if d._sign else "+Normal"


def _magnitude_compare(a, b):
    """Compare the magnitudes of two finite Decimals."""
    a_zero = _is_zero(a)
    b_zero = _is_zero(b)
    if a_zero and b_zero:
        return 0
    if a_zero:
        return -1
    if b_zero:
        return 1
    a_adj = _adjusted(a)
    b_adj = _adjusted(b)
    if a_adj != b_adj:
        return 1 if a_adj > b_adj else -1
    # Equal adjusted exponents: widen both coefficients to one scale, which
    # keeps the comparison exact without any conversion to a number.
    a_digits = _strip(a._digits)
    b_digits = _strip(b._digits)
    width = len(a_digits)
    if len(b_digits) > width:
        width = len(b_digits)
    return _cmp_digits(_mul10(a_digits, width - len(a_digits)),
                       _mul10(b_digits, width - len(b_digits)))


def _finite_compare(a, b):
    """-1, 0 or 1 as two finite Decimals compare by value.

    Zeros compare equal whatever their sign, which is why the sign check is
    skipped when both are zero: `Decimal("0") == Decimal("-0")` is True.
    """
    if _is_zero(a) and _is_zero(b):
        return 0
    if a._sign != b._sign:
        return -1 if a._sign else 1
    magnitude = _magnitude_compare(a, b)
    return -magnitude if a._sign else magnitude


def _dec_compare(a, b):
    """A three-way comparison, or None when a NaN makes it unordered."""
    if _is_special(a) or _is_special(b):
        if _is_nan(a) or _is_nan(b):
            return None
        a_inf = _is_infinite(a)
        b_inf = _is_infinite(b)
        if a_inf and b_inf:
            return 0 if a._sign == b._sign else (-1 if a._sign else 1)
        if a_inf:
            return -1 if a._sign else 1
        return 1 if b._sign else -1
    return _finite_compare(a, b)


def _total_compare(a, b):
    """The total ordering `compare_total` uses, which distinguishes -0 and 0.

    The order is CPython's: sign first, then NaNs by payload, then the numeric
    value, and only then the stored exponent as a tie-break - reversed for
    negative numbers, so that the longer representation sorts earlier.
    """
    if a._sign and not b._sign:
        return -1
    if not a._sign and b._sign:
        return 1
    a_nan = 2 if _is_snan(a) else (1 if _is_nan(a) else 0)
    b_nan = 2 if _is_snan(b) else (1 if _is_nan(b) else 0)
    if a_nan or b_nan:
        if a_nan == b_nan:
            # Compare the payloads as though they were integers, which for a
            # digit string means comparing length first.
            a_key = (len(a._digits), a._digits)
            b_key = (len(b._digits), b._digits)
            if a_key < b_key:
                return 1 if a._sign else -1
            if a_key > b_key:
                return -1 if a._sign else 1
            return 0
        if a._sign:
            if a_nan == 1:
                return -1
            if b_nan == 1:
                return 1
            if a_nan == 2:
                return -1
            if b_nan == 2:
                return 1
        else:
            if a_nan == 1:
                return 1
            if b_nan == 1:
                return -1
            if a_nan == 2:
                return 1
            if b_nan == 2:
                return -1
    numeric = _dec_compare(a, b)
    if numeric is not None and numeric != 0:
        return numeric
    if a._exp < b._exp:
        return 1 if a._sign else -1
    if a._exp > b._exp:
        return -1 if a._sign else 1
    return 0


def _comparison_decimal(result):
    """The Decimal `compare` returns for a -1, 0 or 1 result."""
    if result == 0:
        return _zero(0, 0)
    return _make(1, "1", 0) if result < 0 else _make(0, "1", 0)


def _to_int_saturated(digits):
    """A coefficient as an int, saturating at the largest representable value.

    This tier's `int` is 64-bit, so a long coefficient cannot be held. The
    operations that genuinely need one (`int`, `float`, `as_integer_ratio`)
    check the length first and raise instead, so saturation here is only a
    last resort that no checked path reaches.
    """
    limit = "9223372036854775807"
    text = _strip(digits)
    if _cmp_digits(text, limit) > 0:
        return 9223372036854775807
    return int(text)


def _to_int_checked(digits):
    """A coefficient as an int, refusing rather than saturating.

    A value this tier cannot hold must say so: reporting a truncated number
    would be a silent wrong answer. CPython raises `OverflowError` when an int
    will not fit a C `ssize_t`, and this reports the same failure.
    """
    text = _strip(digits)
    if _cmp_digits(text, "9223372036854775807") > 0:
        raise OverflowError(
            "Python int too large to convert to C ssize_t")
    return int(text)


class _DecimalTuple(tuple):
    """The triple `as_tuple` returns, with CPython's named fields."""

    def __new__(cls, sign, digits, exponent):
        return tuple.__new__(cls, (sign, digits, exponent))

    @property
    def sign(self):
        return self[0]

    @property
    def digits(self):
        return self[1]

    @property
    def exponent(self):
        return self[2]

    def __repr__(self):
        return "DecimalTuple(sign=%r, digits=%r, exponent=%r)" % (
            self[0], self[1], self[2])


class Decimal:
    """An exact decimal number: a sign, a coefficient and an exponent.

    The value is `(-1)**sign * int(digits) * 10**exponent`. Keeping the
    coefficient as digits rather than as a number is what lets `1.10` and `1.1`
    be distinct values that still compare equal, and it is what makes the
    arithmetic exact for any precision.
    """

    __slots__ = ("_sign", "_digits", "_exp")

    def __init__(self, value=0, context=None):
        if isinstance(value, Decimal):
            self._sign = value._sign
            self._digits = value._digits
            self._exp = value._exp
            return
        if isinstance(value, bool):
            # CPython accepts a bool and treats it as the integer 0 or 1.
            self._sign = 0
            self._digits = "1" if value else "0"
            self._exp = 0
            return
        if isinstance(value, int):
            self._sign = 1 if value < 0 else 0
            self._digits = str(value if value >= 0 else -value)
            self._exp = 0
            return
        if isinstance(value, float):
            self._from_float(value)
            return
        if isinstance(value, str):
            self._from_string(value, context)
            return
        if isinstance(value, (tuple, list)):
            self._from_tuple(value)
            return
        raise TypeError("conversion from %s to Decimal is not supported"
                        % type(value).__name__)

    # --- construction helpers -------------------------------------------

    def _from_float(self, value):
        # A float expands at its exact binary value, so `Decimal(0.1)` is the
        # long expansion rather than "0.1" - which is what CPython does and why
        # `Decimal(0.1) == Decimal("0.1")` is false.
        if value != value:
            self._sign = 0
            self._digits = ""
            self._exp = _n
            return
        if value == float("inf") or value == float("-inf"):
            self._sign = 1 if value < 0 else 0
            self._digits = ""
            self._exp = _F
            return
        sign = 1 if value < 0 else 0
        num, den = value.as_integer_ratio()
        if num < 0:
            num = -num
        # The value is num/den with den a power of two, so multiplying by 5**k
        # over 10**k writes the same number in base ten, exactly. The product
        # is built digit by digit because it exceeds this tier's 64-bit int.
        k = 0
        d = den
        while d > 1:
            d //= 2
            k += 1
        digits = str(num)
        for _ in range(k):
            digits = _mul_digits(digits, "5")
        self._sign = sign
        self._digits = digits
        self._exp = -k

    def _syntax_error(self, text, context):
        """Report an unreadable string on `context` and take on its value.

        When the context traps `InvalidOperation` this raises, exactly as
        CPython does. When it does not, the result of a failed conversion is a
        NaN, so the instance itself becomes one rather than raising a NaN.
        """
        if context is None:
            context = getcontext()
        nan = _syntax_error(text, context)
        self._sign = nan._sign
        self._digits = nan._digits
        self._exp = nan._exp

    def _from_string(self, text, context):
        body = text.strip().replace("_", "")
        sign = 0
        if body[:1] in ("+", "-"):
            sign = 1 if body[0] == "-" else 0
            body = body[1:]
        lowered = body.lower()
        if lowered in ("inf", "infinity"):
            self._sign = sign
            self._digits = ""
            self._exp = _F
            return
        if lowered in ("nan", "snan"):
            self._sign = sign
            self._digits = ""
            self._exp = _N if lowered == "snan" else _n
            return
        if lowered.startswith("snan") or lowered.startswith("nan"):
            payload = lowered[4:] if lowered.startswith("snan") else lowered[3:]
            if payload.isdigit():
                self._sign = sign
                self._digits = _strip(payload)
                self._exp = _N if lowered.startswith("snan") else _n
                return
            self._syntax_error(text, context)
            return
        if not body:
            self._syntax_error(text, context)
            return
        exponent = 0
        if "e" in lowered:
            mantissa, _, exp_text = lowered.partition("e")
            if not _is_int_text(exp_text):
                self._syntax_error(text, context)
                return
            exponent = int(exp_text)
            body = mantissa
        if "." in body:
            whole, _, frac = body.partition(".")
        else:
            whole, frac = body, ""
        if whole == "" and frac == "":
            self._syntax_error(text, context)
            return
        if (whole and not whole.isdigit()) or (frac and not frac.isdigit()):
            self._syntax_error(text, context)
            return
        self._sign = sign
        self._digits = _strip(whole + frac)
        self._exp = exponent - len(frac)

    def _from_tuple(self, value):
        if len(value) != 3:
            raise ValueError("Invalid tuple size in creation of Decimal from "
                             "list or tuple.  The list or tuple should have "
                             "exactly three elements.")
        sign, digits, exponent = value
        if not isinstance(sign, int) or isinstance(sign, bool) \
                or sign not in (0, 1):
            raise ValueError("Invalid sign.  The first value in the tuple "
                             "should be an integer; either 0 for a positive "
                             "number or 1 for a negative number.")
        self._sign = sign
        kept = []
        for digit in digits:
            if not isinstance(digit, int) or isinstance(digit, bool) \
                    or digit < 0 or digit > 9:
                raise ValueError("The second value in the tuple must be "
                                 "composed of integers in the range 0 through "
                                 "9.")
            # Leading zeros are dropped, as CPython does.
            if kept or digit != 0:
                kept.append(str(digit))
        if exponent == _F:
            self._digits = ""
            self._exp = _F
            return
        if exponent in (_n, _N):
            self._digits = "".join(kept)
            self._exp = exponent
            return
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            raise ValueError("string argument in the third position must be "
                             "'F', 'n' or 'N'")
        self._digits = "".join(kept) if kept else "0"
        self._exp = exponent

    # --- the public predicates ------------------------------------------

    def is_nan(self):
        return _is_nan(self)

    def is_snan(self):
        return _is_snan(self)

    def is_qnan(self):
        return self._exp == _n

    def is_infinite(self):
        return _is_infinite(self)

    def is_finite(self):
        return not _is_special(self)

    def is_zero(self):
        return _is_zero(self)

    def is_signed(self):
        return self._sign == 1

    def is_canonical(self):
        return True

    def number_class(self):
        """A short name for the kind of number, as CPython reports it.

        A NaN is reported without a sign, which is why this does not reuse
        `_kind`: the total order needs the signed names, this does not.
        """
        if _is_snan(self):
            return "sNaN"
        if _is_nan(self):
            return "NaN"
        if _is_infinite(self):
            return "-Infinity" if self._sign else "+Infinity"
        if _is_zero(self):
            return "-Zero" if self._sign else "+Zero"
        if self.is_subnormal():
            return "-Subnormal" if self._sign else "+Subnormal"
        return "-Normal" if self._sign else "+Normal"

    def is_normal(self, context=None):
        if context is None:
            context = getcontext()
        if _is_special(self) or _is_zero(self):
            return False
        return context.Emin <= _adjusted(self) <= context.Emax

    def is_subnormal(self, context=None):
        if context is None:
            context = getcontext()
        if _is_special(self) or _is_zero(self):
            return False
        return _adjusted(self) < context.Emin

    # --- exponent and digits --------------------------------------------

    def adjusted(self):
        """The exponent of the most significant digit."""
        return _adjusted(self)

    def as_tuple(self):
        """`(sign, digits, exponent)`, the form `Decimal` accepts back."""
        if _is_infinite(self):
            return _DecimalTuple(self._sign, (0,), _F)
        if _is_nan(self):
            return _DecimalTuple(self._sign, (), self._exp)
        coefficient = _strip(self._digits)
        return _DecimalTuple(self._sign,
                             tuple([int(c) for c in coefficient]), self._exp)

    def as_integer_ratio(self):
        """The value as an exact fraction, numerator over denominator."""
        if _is_nan(self):
            raise ValueError("cannot convert NaN to integer ratio")
        if _is_infinite(self):
            raise OverflowError("cannot convert Infinity to integer ratio")
        coefficient = _strip(self._digits)
        # Build the numerator and denominator as digit strings, so a value
        # longer than this tier's int is not silently truncated, then reduce
        # by their greatest common divisor.
        if self._exp >= 0:
            num = _mul10(coefficient, self._exp)
            den = "1"
        else:
            num = coefficient
            den = _mul10("1", -self._exp)
        if _strip(num) == "0":
            return (0, 1)
        divisor = _gcd_digits(num, den)
        num = _div_exact(num, divisor)
        den = _div_exact(den, divisor)
        # The ratio is returned as a pair of ints, so a value wider than this
        # tier's int cannot be represented honestly; say so instead of
        # returning a truncated one.
        value = _to_int_checked(num)
        return (-value if self._sign else value, _to_int_checked(den))

    # --- copies ----------------------------------------------------------

    def copy_abs(self):
        return _make(0, self._digits, self._exp)

    def copy_negate(self):
        return _make(1 - self._sign, self._digits, self._exp)

    def copy_sign(self, other):
        other = _dec(other)
        return _make(other._sign, self._digits, self._exp)

    def conjugate(self):
        return _make(self._sign, self._digits, self._exp)

    def canonical(self):
        return _make(self._sign, self._digits, self._exp)

    # --- comparison ------------------------------------------------------

    def compare(self, other):
        """-1, 0 or 1, or NaN when either operand is one."""
        other = _dec(other)
        if _is_snan(self) or _is_snan(other):
            getcontext().signal(InvalidOperation, "sNaN")
            return _nan()
        result = _dec_compare(self, other)
        if result is None:
            return _nan()
        return _comparison_decimal(result)

    def compare_signal(self, other):
        """As `compare`, but a quiet NaN signals too."""
        other = _dec(other)
        if _is_nan(self) or _is_nan(other):
            getcontext().signal(InvalidOperation, "NaN")
            return _nan()
        return self.compare(other)

    def compare_total(self, other):
        other = _dec(other)
        return _comparison_decimal(_total_compare(self, other))

    def compare_total_mag(self, other):
        other = _dec(other)
        return _comparison_decimal(
            _total_compare(self.copy_abs(), other.copy_abs()))

    def same_quantum(self, other):
        other = _dec(other)
        return self._exp == other._exp

    def __eq__(self, other):
        if isinstance(other, Decimal):
            pass
        elif isinstance(other, (int, float)) and not isinstance(other, bool):
            other = _dec(other)
        else:
            return NotImplemented
        result = _dec_compare(self, other)
        return result == 0 if result is not None else False

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __lt__(self, other):
        return _ordering(self, other, -1)

    def __le__(self, other):
        return _ordering(self, other, 0)

    def __gt__(self, other):
        return _ordering(self, other, 1)

    def __ge__(self, other):
        return _ordering(self, other, 2)

    # --- formatting ------------------------------------------------------

    def __str__(self):
        return _str_repr(self)

    def __repr__(self):
        return "Decimal('%s')" % _str_repr(self)

    def __format__(self, specifier):
        return _format_decimal(self, specifier)

    def to_eng_string(self, context=None):
        """Engineering notation: the exponent is always a multiple of three."""
        return _str_repr(self, eng=True, context=context)

    # --- conversion ------------------------------------------------------

    def __bool__(self):
        return not _is_zero(self)

    def __int__(self):
        if _is_nan(self):
            raise ValueError("Cannot convert NaN to integer")
        if _is_infinite(self):
            raise OverflowError("Cannot convert infinity to integer")
        coefficient = _strip(self._digits)
        if self._exp >= 0:
            value = _to_int_checked(_mul10(coefficient, self._exp))
        else:
            keep = len(coefficient) + self._exp
            value = _to_int_checked(coefficient[:keep]) if keep > 0 else 0
        return -value if self._sign else value

    __trunc__ = __int__

    def __float__(self):
        if _is_snan(self):
            raise ValueError("Cannot convert signaling NaN to float")
        if _is_nan(self):
            return float("-nan") if self._sign else float("nan")
        return float(_str_repr(self))

    def __pos__(self):
        """A rounded copy, with the sign of a zero dropped as CPython does."""
        context = getcontext()
        if _is_snan(self):
            context.signal(InvalidOperation, "sNaN")
            return _nan()
        if _is_nan(self):
            return _make(self._sign, self._digits, self._exp)
        if _is_zero(self) and context.rounding != ROUND_FLOOR:
            return _round_to(_make(0, self._digits, self._exp), context)
        return _round_to(_make(self._sign, self._digits, self._exp), context)

    def __neg__(self):
        """A rounded copy with the sign flipped, and -0 becoming +0.

        `-Decimal("0")` is `Decimal("0")` because the sign of a zero is not
        part of its value, except under ROUND_FLOOR where it is.
        """
        context = getcontext()
        if _is_snan(self):
            context.signal(InvalidOperation, "sNaN")
            return _nan()
        if _is_nan(self):
            # CPython hands back the NaN unchanged, sign included.
            return _make(self._sign, self._digits, self._exp)
        if _is_zero(self) and context.rounding != ROUND_FLOOR:
            return _round_to(_make(0, self._digits, self._exp), context)
        return _round_to(_make(1 - self._sign, self._digits, self._exp),
                         context)

    def __abs__(self):
        """The absolute value, rounded like the unary operators."""
        context = getcontext()
        if _is_snan(self):
            context.signal(InvalidOperation, "sNaN")
            return _nan()
        if _is_nan(self):
            return _make(self._sign, self._digits, self._exp)
        if self._sign:
            return self.__neg__()
        return self.__pos__()

    # --- arithmetic ------------------------------------------------------

    def _binary(self, other, operation, context, reverse=False):
        """Apply `operation` to two Decimals under `context`, handling NaN."""
        context = getcontext() if context is None else context
        other = _dec(other)
        left, right = (other, self) if reverse else (self, other)
        if _is_snan(left) or _is_snan(right):
            context.signal(InvalidOperation, "sNaN")
            return _nan()
        if _is_nan(left) or _is_nan(right):
            return _nan()
        if _is_infinite(left) or _is_infinite(right):
            return operation(left, right, context)
        return operation(left, right, context)

    def __add__(self, other, context=None):
        return self._binary(other, _add_values, context)

    def __radd__(self, other, context=None):
        return self._binary(other, _add_values, context, reverse=True)

    def __sub__(self, other, context=None):
        return self._binary(other, _sub_values, context)

    def __rsub__(self, other, context=None):
        return self._binary(other, _sub_values, context, reverse=True)

    def __mul__(self, other, context=None):
        return self._binary(other, _mul_values, context)

    def __rmul__(self, other, context=None):
        return self._binary(other, _mul_values, context, reverse=True)

    def __truediv__(self, other, context=None):
        return self._binary(other, _div_values, context)

    def __rtruediv__(self, other, context=None):
        return self._binary(other, _div_values, context, reverse=True)

    def __floordiv__(self, other, context=None):
        return self._binary(other, _floordiv_values, context)

    def __rfloordiv__(self, other, context=None):
        return self._binary(other, _floordiv_values, context, reverse=True)

    def __mod__(self, other, context=None):
        return self._binary(other, _mod_values, context)

    def __rmod__(self, other, context=None):
        return self._binary(other, _mod_values, context, reverse=True)

    def __divmod__(self, other, context=None):
        other = _dec(other)
        return (self.__floordiv__(other, context), self.__mod__(other, context))

    def __rdivmod__(self, other, context=None):
        other = _dec(other)
        return (other.__floordiv__(self, context), other.__mod__(self, context))

    def __pow__(self, other, modulo=None, context=None):
        if modulo is not None:
            raise TypeError("pow() with a modulus is not supported for "
                            "Decimal")
        other = _dec(other)
        return _power(self, other, context)

    def __rpow__(self, other, modulo=None, context=None):
        if modulo is not None:
            raise TypeError("pow() with a modulus is not supported for "
                            "Decimal")
        return _power(_dec(other), self, context)

    # --- rounding and rescaling ------------------------------------------

    def quantize(self, exp, rounding=None, context=None):
        """Round to the exponent of `exp`, using `rounding` or the context's."""
        context = getcontext() if context is None else context
        exp = _dec(exp)
        if rounding is not None:
            context = context.copy()
            context.rounding = rounding
        if _is_nan(self) or _is_nan(exp):
            if _is_snan(self) or _is_snan(exp):
                context.signal(InvalidOperation, "sNaN")
            return _nan()
        if _is_infinite(self) or _is_infinite(exp):
            if _is_infinite(self) and _is_infinite(exp):
                return _make(self._sign, "", _F)
            context.signal(InvalidOperation, "quantize with an infinity")
            return _nan()
        return _quantize_to(self, exp._exp, context)

    def normalize(self, context=None):
        """`self` with trailing zeros removed from the coefficient."""
        context = getcontext() if context is None else context
        if _is_special(self):
            if _is_snan(self):
                context.signal(InvalidOperation, "sNaN")
                return _nan()
            # An infinity or a quiet NaN has no coefficient to shorten.
            return _make(self._sign, self._digits, self._exp)
        if _is_zero(self):
            # Every zero normalises to `0`, whatever its exponent was.
            return _zero(self._sign, 0)
        coefficient = _strip(self._digits)
        exponent = self._exp
        while len(coefficient) > 1 and coefficient[-1] == "0":
            coefficient = coefficient[:-1]
            exponent += 1
        result = _make(self._sign, coefficient, exponent)
        if _is_zero(result) and exponent < context.Etiny():
            return _zero(self._sign, context.Etiny())
        return _round_to(result, context)

    def to_integral_value(self, rounding=None, context=None):
        """Round to the nearest integer, without signalling.

        This uses `_rescale`, not `quantize`: the result is not limited by the
        context precision, so a value wider than `prec` still converts.
        """
        context = getcontext() if context is None else context
        if rounding is None:
            rounding = context.rounding
        if _is_special(self):
            if _is_snan(self):
                context.signal(InvalidOperation, "sNaN")
                return _nan()
            return _make(self._sign, self._digits, self._exp)
        if self._exp >= 0:
            return _make(self._sign, self._digits, self._exp)
        scratch = context.copy()
        scratch.rounding = rounding
        return _rescale(self, 0, scratch)

    def to_integral_exact(self, rounding=None, context=None):
        """As `to_integral_value`, but signals when digits are lost."""
        context = getcontext() if context is None else context
        if _is_special(self):
            if _is_snan(self):
                context.signal(InvalidOperation, "sNaN")
                return _nan()
            return _make(self._sign, self._digits, self._exp)
        if self._exp >= 0:
            return _make(self._sign, self._digits, self._exp)
        if _is_zero(self):
            return _zero(self._sign, 0)
        if rounding is None:
            rounding = context.rounding
        scratch = context.copy()
        scratch.rounding = rounding
        result = _rescale(self, 0, scratch)
        # The digits were lost if the value changed, and every rounding drops
        # the fractional part, so `Rounded` always fires here.
        if _finite_compare(result, self) != 0:
            context.signal(Inexact, "inexact")
        context.signal(Rounded, "rounded")
        return result

    def to_integral(self, rounding=None, context=None):
        return self.to_integral_value(rounding, context)

    # --- remaining API ---------------------------------------------------

    def sqrt(self, context=None):
        raise NotImplementedError(
            "Decimal.sqrt needs correctly rounded arbitrary-precision roots, "
            "which this implementation does not provide")

    def exp(self, context=None):
        raise NotImplementedError(
            "Decimal.exp needs correctly rounded arbitrary-precision series, "
            "which this implementation does not provide")

    def ln(self, context=None):
        raise NotImplementedError(
            "Decimal.ln needs correctly rounded arbitrary-precision series, "
            "which this implementation does not provide")

    def log10(self, context=None):
        raise NotImplementedError(
            "Decimal.log10 needs correctly rounded arbitrary-precision "
            "series, which this implementation does not provide")

    def logb(self, context=None):
        raise NotImplementedError(
            "Decimal.logb is not implemented in this tier")

    def next_plus(self, context=None):
        raise NotImplementedError(
            "Decimal.next_plus is not implemented in this tier")

    def next_minus(self, context=None):
        raise NotImplementedError(
            "Decimal.next_minus is not implemented in this tier")

    def next_toward(self, other, context=None):
        raise NotImplementedError(
            "Decimal.next_toward is not implemented in this tier")

    def rotate(self, other, context=None):
        raise NotImplementedError(
            "Decimal.rotate is not implemented in this tier")

    def shift(self, other, context=None):
        raise NotImplementedError(
            "Decimal.shift is not implemented in this tier")

    def scaleb(self, other, context=None):
        raise NotImplementedError(
            "Decimal.scaleb is not implemented in this tier")

    def logical_and(self, other, context=None):
        raise NotImplementedError(
            "Decimal.logical_and is not implemented in this tier")

    def logical_or(self, other, context=None):
        raise NotImplementedError(
            "Decimal.logical_or is not implemented in this tier")

    def logical_xor(self, other, context=None):
        raise NotImplementedError(
            "Decimal.logical_xor is not implemented in this tier")

    def logical_invert(self, context=None):
        raise NotImplementedError(
            "Decimal.logical_invert is not implemented in this tier")

    def fma(self, other, third, context=None):
        raise NotImplementedError(
            "Decimal.fma is not implemented in this tier")

    def power(self, other, modulo=None, context=None):
        raise NotImplementedError(
            "Decimal.power with a non-integer exponent is not implemented in "
            "this tier")

    def __hash__(self):
        if _is_nan(self):
            return 0
        if _is_infinite(self):
            return hash(float("-inf")) if self._sign else hash(float("inf"))
        if _is_zero(self):
            return hash(0)
        # Strip trailing zeros so equal values with different exponents hash
        # equally, which `1.0 == 1` requires.
        coefficient = _strip(self._digits)
        exponent = self._exp
        while len(coefficient) > 1 and coefficient[-1] == "0":
            coefficient = coefficient[:-1]
            exponent += 1
        if exponent >= 0 and len(coefficient) + exponent <= 18:
            value = int(_mul10(coefficient, exponent))
            return hash(-value if self._sign else value)
        # Too large for this tier's int: fall back to the float's hash, which
        # agrees with int for the values a float can hold exactly.
        return hash(float(self))

# ---------------------------------------------------------------------------
# Rounding a result to the context
# ---------------------------------------------------------------------------


def _ordering(a, b, wanted):
    """One of the ordering comparisons, with a NaN never comparing.

    `wanted` is -1 for `<`, 0 for `<=`, 1 for `>` and 2 for `>=`.
    """
    if isinstance(b, Decimal):
        other = b
    elif isinstance(b, (int, float)) and not isinstance(b, bool):
        other = _dec(b)
    else:
        return NotImplemented
    result = _dec_compare(a, other)
    if result is None:
        return False
    if wanted == -1:
        return result < 0
    if wanted == 0:
        return result <= 0
    if wanted == 1:
        return result > 0
    return result >= 0


def _round_to(dec, context):
    """Round `dec` to `context.prec` digits, the core of every operation."""
    if _is_special(dec):
        return dec
    coefficient = _strip(dec._digits)
    # A zero keeps its exponent unless that exponent is outside the range.
    if coefficient == "0":
        etiny = context.Etiny()
        etop = context.Emax if not context.clamp else context.Etop()
        new_exp = dec._exp
        if new_exp < etiny:
            new_exp = etiny
        if new_exp > etop:
            new_exp = etop
        if new_exp != dec._exp:
            context.signal(Clamped, "clamped")
            return _zero(dec._sign, new_exp)
        return dec
    exp_min = len(coefficient) + dec._exp - context.prec
    etop = context.Emax if not context.clamp else context.Etop()
    if exp_min > etop:
        # The value is beyond Emax: it overflows to an infinity.
        context.signal(Overflow, "above Emax")
        context.signal(Inexact, "inexact")
        context.signal(Rounded, "rounded")
        return _infinity(dec._sign)
    etiny = context.Etiny()
    subnormal = exp_min < etiny
    if subnormal:
        exp_min = etiny
    if dec._exp >= exp_min:
        # No digits are lost, so the value stands as it is.
        return _make(dec._sign, coefficient, dec._exp)
    keep = len(coefficient) + dec._exp - exp_min
    if keep < 0:
        # The value is below one unit at Etiny: it rounds to zero or to the
        # smallest subnormal, and the rounder decides which.
        padded = coefficient
        if len(padded) < 1:
            padded = "0"
        direction = _ROUNDERS[context.rounding](padded, dec._sign, 0)
        kept = "0"
        if direction > 0:
            kept = "1"
        result = _make(dec._sign, kept, exp_min)
        context.signal(Inexact, "inexact")
        context.signal(Rounded, "rounded")
        context.signal(Subnormal, "subnormal")
        context.signal(Underflow, "underflow")
        return result
    kept = coefficient[:keep]
    # The rounder looks at `digits[keep]`, so the tail has to be present.
    direction = _ROUNDERS[context.rounding](coefficient, dec._sign, keep)
    if not _all_zeros(coefficient, keep):
        context.signal(Inexact, "inexact")
    context.signal(Rounded, "rounded")
    if direction > 0:
        kept = _inc(kept)
        if len(kept) > context.prec:
            # A carry out of the top digit shortens the coefficient again.
            kept = kept[:context.prec]
            exp_min += 1
    result = _make(dec._sign, kept, exp_min)
    if subnormal:
        context.signal(Subnormal, "subnormal")
    if _is_zero(result) or _adjusted(result) < context.Emin:
        context.signal(Underflow, "underflow")
    return result


def _add_finite(a, b, context):
    """Exact addition of two finite Decimals, then rounded once."""
    exponent = a._exp
    if b._exp < exponent:
        exponent = b._exp
    left = _mul10(_strip(a._digits), a._exp - exponent)
    right = _mul10(_strip(b._digits), b._exp - exponent)
    if a._sign == b._sign:
        return _round_to(_make(a._sign, _add_digits(left, right), exponent),
                         context)
    direction = _cmp_digits(left, right)
    if direction == 0:
        # An exact cancellation is a positive zero at the smaller exponent.
        return _zero(0, exponent)
    if direction > 0:
        return _round_to(_make(a._sign, _sub_digits(left, right), exponent),
                         context)
    return _round_to(_make(b._sign, _sub_digits(right, left), exponent),
                     context)


def _mul_finite(a, b, context):
    """Exact multiplication of two finite Decimals, then rounded once."""
    if _is_zero(a) or _is_zero(b):
        return _zero(a._sign ^ b._sign, a._exp + b._exp)
    digits = _mul_digits(_strip(a._digits), _strip(b._digits))
    return _round_to(_make(a._sign ^ b._sign, digits, a._exp + b._exp), context)


def _div_finite(a, b, context):
    """Division, following CPython's algorithm exactly.

    The quotient is taken to `prec + 1` digits. When the division leaves a
    remainder the last digit is nudged off an exact five, so that the rounder
    below cannot mistake an inexact quotient for an exact half. When the
    division is exact the coefficient is shortened toward the exponent the
    operands themselves suggest, which is why `10/4` is `2.5` and not a long
    trail of zeros.
    """
    a_digits = _strip(a._digits)
    b_digits = _strip(b._digits)
    shift = len(b_digits) - len(a_digits) + context.prec + 1
    exponent = a._exp - b._exp - shift
    if shift >= 0:
        quotient, remainder = _divmod_digits(_mul10(a_digits, shift), b_digits)
    else:
        quotient, remainder = _divmod_digits(a_digits, _mul10(b_digits, -shift))
    if _strip(remainder) != "0":
        # Inexact: move the last digit off a five so the rounder sees the
        # quotient as strictly between the two neighbours it must choose from.
        if (ord(quotient[-1]) - 48) == 5 or (ord(quotient[-1]) - 48) == 0:
            quotient = _inc(quotient)
    else:
        # Exact: walk the exponent back up toward the operands' own scale.
        ideal = a._exp - b._exp
        while exponent < ideal and len(quotient) > 1 and quotient[-1] == "0":
            quotient = quotient[:-1]
            exponent += 1
    return _round_to(_make(a._sign ^ b._sign, quotient, exponent), context)


def _divide(a, b, context):
    """`(a // b, a % b)` as CPython computes them, to `prec` digits."""
    sign = a._sign ^ b._sign
    if _is_infinite(b):
        ideal_exp = a._exp
    elif a._exp < b._exp:
        ideal_exp = a._exp
    else:
        ideal_exp = b._exp
    expdiff = _adjusted(a) - _adjusted(b)
    if _is_zero(a) or _is_infinite(b) or expdiff <= -2:
        return (_make(sign, "0", 0),
                _quantize_to(a, ideal_exp, context))
    if expdiff <= context.prec:
        # The quotient fits in `prec` digits, so integer division is exact.
        left = _strip(a._digits)
        right = _strip(b._digits)
        if a._exp >= b._exp:
            left = _mul10(left, a._exp - b._exp)
        else:
            right = _mul10(right, b._exp - a._exp)
        quotient, remainder = _divmod_digits(left, right)
        limit = _mul10("1", context.prec)
        if _cmp_digits(quotient, limit) < 0:
            return (_make(sign, quotient, 0),
                    _make(a._sign, remainder, ideal_exp))
    context.signal(DivisionImpossible, "quotient too large in //, % or divmod")
    return (_nan(), _nan())


def _rescale(dec, exponent, context):
    """`dec` moved to exactly `exponent`, without checking `prec`.

    `_rescale` is what CPython's `__format__` uses: it pads with zeros when the
    exponent rises and rounds when it falls, and it raises no flags, so a value
    far longer than the context precision still formats in full.
    """
    if _is_special(dec):
        return dec
    if _is_zero(dec):
        return _make(dec._sign, "0", exponent)
    coefficient = _strip(dec._digits)
    if dec._exp >= exponent:
        return _make(dec._sign, _mul10(coefficient, dec._exp - exponent),
                     exponent)
    drop = exponent - dec._exp
    keep = len(coefficient) - drop
    if keep <= 0:
        padded = ("0" * (-keep)) + coefficient
        direction = _ROUNDERS[context.rounding](padded, dec._sign, 0)
        kept = "1" if direction > 0 else "0"
    else:
        direction = _ROUNDERS[context.rounding](coefficient, dec._sign, keep)
        kept = coefficient[:keep]
        if direction > 0:
            kept = _inc(kept)
    return _make(dec._sign, kept, exponent)


def _quantize_to(dec, exponent, context):
    """`dec` rescaled to exactly `exponent`, rounding with the context's mode."""
    coefficient = _strip(dec._digits)
    if exponent > dec._exp:
        # Shortening the coefficient: the dropped digits decide the rounding.
        drop = exponent - dec._exp
        keep = len(coefficient) - drop
        if keep <= 0:
            # Everything is dropped, so the rounder sees only the tail. Pad on
            # the left so the digit it inspects is the leading one.
            padded = ("0" * (-keep)) + coefficient
            direction = _ROUNDERS[context.rounding](padded, dec._sign, 0)
            kept = "1" if direction > 0 else "0"
        else:
            direction = _ROUNDERS[context.rounding](coefficient, dec._sign,
                                                    keep)
            kept = coefficient[:keep]
            if direction > 0:
                kept = _inc(kept)
        result = _make(dec._sign, kept, exponent)
    else:
        # Lengthening the coefficient is exact.
        result = _make(dec._sign, _mul10(coefficient, dec._exp - exponent),
                       exponent)
    if len(_strip(result._digits)) > context.prec:
        context.signal(InvalidOperation, "quantize result has too many digits")
        return _nan()
    if exponent > context.Emax:
        context.signal(InvalidOperation, "quantize exponent too large")
        return _nan()
    if exponent < context.Etiny():
        context.signal(InvalidOperation, "quantize exponent too small")
        return _nan()
    return result


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _format_sign(sign, spec):
    """The leading sign for a format specifier, or the empty string."""
    if sign:
        return "-"
    if spec in ("+", " "):
        return spec
    return ""


def _str_repr(dec, eng=False, context=None):
    """The digits CPython's `__str__` produces, with its exponent rules."""
    sign = "-" if dec._sign else ""
    if _is_infinite(dec):
        return sign + "Infinity"
    if dec._exp == _n:
        return sign + "NaN" + dec._digits
    if dec._exp == _N:
        return sign + "sNaN" + dec._digits
    coefficient = _strip(dec._digits)
    if context is None:
        context = getcontext()
    # `leftdigits` counts the coefficient's digits that sit left of the point.
    leftdigits = dec._exp + len(coefficient)
    if dec._exp <= 0 and leftdigits > -6:
        dotplace = leftdigits
    elif not eng:
        dotplace = 1
    elif coefficient == "0":
        dotplace = (leftdigits + 1) % 3 - 1
    else:
        dotplace = (leftdigits - 1) % 3 + 1
    if dotplace <= 0:
        intpart = "0"
        fracpart = "." + ("0" * (-dotplace)) + coefficient
    elif dotplace >= len(coefficient):
        intpart = coefficient + ("0" * (dotplace - len(coefficient)))
        fracpart = ""
    else:
        intpart = coefficient[:dotplace]
        fracpart = "." + coefficient[dotplace:]
    if leftdigits == dotplace:
        exponent = ""
    else:
        marker = "E" if context.capitals else "e"
        shift = leftdigits - dotplace
        exponent = marker + ("+" if shift >= 0 else "-") + str(abs(shift))
    return sign + intpart + fracpart + exponent

# ---------------------------------------------------------------------------
# The operations themselves
# ---------------------------------------------------------------------------


def _add_values(a, b, context):
    """Addition, including the infinities and the indeterminate cases."""
    if _is_infinite(a) or _is_infinite(b):
        if _is_infinite(a) and _is_infinite(b) and a._sign != b._sign:
            context.signal(InvalidOperation, "infinity minus infinity")
            return _nan()
        if _is_infinite(a):
            return _make(a._sign, "", _F)
        return _make(b._sign, "", _F)
    return _add_finite(a, b, context)


def _sub_values(a, b, context):
    """Subtraction, which is addition of the negated right operand."""
    return _add_values(a, _make(1 - b._sign, b._digits, b._exp), context)


def _mul_values(a, b, context):
    """Multiplication, including the infinity and zero cases."""
    if _is_infinite(a) or _is_infinite(b):
        if _is_zero(a) or _is_zero(b):
            context.signal(InvalidOperation, "zero times infinity")
            return _nan()
        return _make(a._sign ^ b._sign, "", _F)
    return _mul_finite(a, b, context)


def _div_values(a, b, context):
    """Division, including the infinity and zero cases."""
    if _is_infinite(a):
        if _is_infinite(b):
            context.signal(InvalidOperation, "infinity over infinity")
            return _nan()
        return _make(a._sign ^ b._sign, "", _F)
    if _is_infinite(b):
        # Dividing by an infinity gives a zero at the smallest exponent, which
        # is what CPython reports as `0E-1000026` by default.
        context.signal(Clamped, "Division by infinity")
        return _zero(a._sign ^ b._sign, context.Etiny())
    if _is_zero(b):
        if _is_zero(a):
            context.signal(InvalidOperation, "zero over zero")
            return _nan()
        context.signal(DivisionByZero, "division by zero")
        return _infinity(a._sign ^ b._sign)
    if _is_zero(a):
        return _zero(a._sign ^ b._sign, a._exp - b._exp)
    return _div_finite(a, b, context)


def _floordiv_values(a, b, context):
    """Integer division, truncating toward zero as CPython defines it."""
    if _is_nan(a) or _is_nan(b):
        return _nan()
    if _is_infinite(a):
        if _is_infinite(b):
            context.signal(InvalidOperation, "divmod(INF, INF)")
            return _nan()
        return _make(a._sign ^ b._sign, "", _F)
    if _is_zero(b):
        if _is_zero(a):
            context.signal(InvalidOperation, "divmod(0, 0)")
            return _nan()
        context.signal(DivisionByZero, "x // 0")
        return _infinity(a._sign ^ b._sign)
    quotient, remainder = _divide(a, b, context)
    return _round_to(quotient, context)


def _mod_values(a, b, context):
    """The remainder `a - b * trunc(a / b)`, as CPython defines it."""
    if _is_nan(a) or _is_nan(b):
        return _nan()
    if _is_infinite(a):
        context.signal(InvalidOperation, "INF % x")
        return _nan()
    if _is_infinite(b):
        return _round_to(_make(a._sign, a._digits, a._exp), context)
    if _is_zero(b):
        if _is_zero(a):
            context.signal(InvalidOperation, "x % 0")
            return _nan()
        context.signal(InvalidOperation, "x % 0")
        return _nan()
    quotient, remainder = _divide(a, b, context)
    return _round_to(remainder, context)


def _power(a, b, context):
    """`a ** b` for the cases an integer exponent makes exact."""
    context = getcontext() if context is None else context
    if _is_snan(a) or _is_snan(b):
        context.signal(InvalidOperation, "sNaN")
        return _nan()
    if _is_nan(a) or _is_nan(b):
        return _nan()
    if not _is_special(b) and _adjusted(b) >= 0 and b._exp <= 0:
        # An integral exponent.
        exponent = _to_int_saturated(_strip(b._digits))
        if b._sign:
            if _is_zero(a):
                # CPython returns an infinity here without signalling: the
                # result of zero to a negative power is well defined for it.
                return _infinity(a._sign if exponent % 2 else 0)
            # A negative power is one division by an exact positive power.
            # Taking the reciprocal first and then raising it would round
            # twice and lose the last digit.
            return _power_reciprocal(a, exponent, context)
        return _power_integer(a, exponent, context)
    if _is_zero(b) and not b._sign:
        return _make(0, "1", 0)
    if _is_zero(a) and b._sign == 0 and not _is_special(b):
        return _zero(0, 0)
    raise NotImplementedError(
        "Decimal ** with a non-integer exponent is not implemented in this "
        "tier")


# The largest coefficient an exact power may build before this falls back to
# reporting the operation as unsupported. A result wider than this would need
# the logarithm-based estimate CPython uses, which this tier does not have.
_MAX_POWER_DIGITS = 20000


def _power_reciprocal(base, exponent, context):
    """`base ** -exponent`, as one division by the exact positive power.

    Raising the already-rounded power would round twice; the divisor here is
    the exact power, so the division below is the only rounding step.
    """
    if _is_infinite(base):
        return _zero(0, 0)
    exact = _power_exact_value(base, exponent)
    return _div_values(_make(0, "1", 0), exact, context)


def _power_exact_value(base, exponent):
    """`base ** exponent` with no rounding at all, as a Decimal."""
    width = (_adjusted(base) + 1) * exponent
    if width > _MAX_POWER_DIGITS:
        raise NotImplementedError(
            "Decimal power with a result wider than %d digits is not "
            "implemented" % _MAX_POWER_DIGITS)
    coefficient = "1"
    exponent_sum = 0
    factor = _strip(base._digits)
    factor_exp = base._exp
    remaining = exponent
    while remaining > 0:
        if remaining % 2 == 1:
            coefficient = _mul_digits(coefficient, factor)
            exponent_sum += factor_exp
        remaining //= 2
        if remaining:
            factor = _mul_digits(factor, factor)
            factor_exp *= 2
    return _make(base._sign if exponent % 2 else 0, coefficient, exponent_sum)


def _power_integer(base, exponent, context):
    """`base ** exponent` computed exactly, then rounded once.

    Squaring and rounding at every step would round a rounded value, and the
    error shows in the last digit. Multiplying full-length coefficients and
    rounding only the final result gives exactly the digits CPython reports,
    because CPython computes its result to extra digits and rounds once too.
    """
    if exponent == 0:
        return _make(0, "1", 0)
    if _is_infinite(base):
        if exponent < 0:
            return _zero(0, 0)
        return _infinity(base._sign if exponent % 2 else 0)
    if _is_zero(base):
        if exponent < 0:
            return _infinity(base._sign if exponent % 2 else 0)
        return _zero(base._sign if exponent % 2 else 0, 0)
    # Refuse a result that would need an unreasonable coefficient, rather than
    # spending unbounded time and memory on it.
    width = (_adjusted(base) + 1) * exponent
    if width > _MAX_POWER_DIGITS:
        raise NotImplementedError(
            "Decimal power with a result wider than %d digits is not "
            "implemented" % _MAX_POWER_DIGITS)
    coefficient = "1"
    exponent_sum = 0
    factor = _strip(base._digits)
    factor_exp = base._exp
    remaining = exponent
    while remaining > 0:
        if remaining % 2 == 1:
            coefficient = _mul_digits(coefficient, factor)
            exponent_sum += factor_exp
        remaining //= 2
        if remaining:
            factor = _mul_digits(factor, factor)
            factor_exp *= 2
    return _round_to(
        _make(base._sign if exponent % 2 else 0, coefficient, exponent_sum),
        context)


# ---------------------------------------------------------------------------
# Formatting with a specifier
# ---------------------------------------------------------------------------


def _parse_format_spec(spec):
    """Split a format specifier into its sign, width, precision and type."""
    result = {"sign": "", "width": None, "precision": None, "type": None,
              "align": "", "fill": " ", "comma": False, "zero": False}
    if not spec:
        return result
    text = spec
    if len(text) >= 2 and text[1] in "<>=^":
        result["fill"] = text[0]
        result["align"] = text[1]
        text = text[2:]
    elif text and text[0] in "<>=^":
        result["align"] = text[0]
        text = text[1:]
    if text and text[0] in "+- ":
        result["sign"] = text[0]
        text = text[1:]
    if text and text[0] == "z":
        text = text[1:]
    if text and text[0] == "#":
        text = text[1:]
    if text and text[0] == "0":
        result["zero"] = True
        result["fill"] = "0"
        if not result["align"]:
            result["align"] = "="
        text = text[1:]
    if text and text[0] == ",":
        result["comma"] = True
        text = text[1:]
    digits = ""
    while text and text[0].isdigit():
        digits += text[0]
        text = text[1:]
    if digits:
        result["width"] = int(digits)
    if text and text[0] == ".":
        text = text[1:]
        digits = ""
        while text and text[0].isdigit():
            digits += text[0]
            text = text[1:]
        result["precision"] = int(digits) if digits else 0
    if text:
        result["type"] = text[0]
        text = text[1:]
    if text:
        raise ValueError("Invalid format specifier %r" % spec)
    return result


def _format_decimal(dec, specifier):
    """Format `dec` with a specifier, supporting f, e, g and % presentations."""
    spec = _parse_format_spec(specifier)
    context = getcontext()
    kind = spec["type"]
    if kind is None:
        kind = "G" if context.capitals else "g"
    if kind not in "eEfFgG%":
        raise ValueError("Unknown format code %r for object of type 'Decimal'"
                         % kind)
    sign = _format_sign(dec._sign, spec["sign"])
    if _is_special(dec):
        body = _str_repr(_make(0, dec._digits, dec._exp))
        if kind == "%":
            body += "%"
        return _pad(sign + body, spec)
    # A percent presentation is the value scaled by a hundred.
    if kind == "%":
        dec = _make(dec._sign, dec._digits, dec._exp + 2)
    precision = spec["precision"]
    if precision is not None:
        if kind in "eE":
            dec = _round_to_digits(dec, precision + 1, context)
        elif kind in "fF%":
            dec = _rescale(dec, -precision, context)
        elif kind in "gG" and len(_strip(dec._digits)) > precision:
            dec = _round_to_digits(dec, precision, context)
    if _is_zero(dec) and dec._exp > 0 and kind in "fF%":
        dec = _rescale(dec, 0, context)
    coefficient = _strip(dec._digits)
    leftdigits = dec._exp + len(coefficient)
    if kind in "eE":
        if _is_zero(dec) and precision is not None:
            dotplace = 1 - precision
        else:
            dotplace = 1
    elif kind in "fF%":
        dotplace = leftdigits
    else:
        if dec._exp <= 0 and leftdigits > -6:
            dotplace = leftdigits
        else:
            dotplace = 1
    if dotplace < 0:
        intpart = "0"
        fracpart = ("0" * (-dotplace)) + coefficient
    elif dotplace > len(coefficient):
        intpart = coefficient + ("0" * (dotplace - len(coefficient)))
        fracpart = ""
    else:
        intpart = coefficient[:dotplace] or "0"
        fracpart = coefficient[dotplace:]
    return _render(sign, intpart, fracpart, leftdigits - dotplace, kind, spec)


def _round_to_digits(dec, digits, context):
    """Round to exactly `digits` significant digits, padding with zeros.

    A format like `.3e` asks for a fixed number of digits after the point, so
    the coefficient has to be lengthened when the value is shorter than that;
    `_round_to` only ever shortens, because a context's precision is a maximum.
    """
    if digits < 1:
        digits = 1
    rounded = _round_to(dec, _context_with_prec(context, digits))
    coefficient = _strip(rounded._digits)
    # A zero cannot be lengthened: appending zeros to "0" strips straight back
    # to "0" and would shift the exponent instead. Its presentation width comes
    # from the specifier's precision in `_format_decimal`, not from here.
    if _is_special(rounded) or _is_zero(rounded):
        return rounded
    if len(coefficient) >= digits:
        return rounded
    return _make(rounded._sign, _mul10(coefficient, digits - len(coefficient)),
                 rounded._exp - (digits - len(coefficient)))


def _context_with_prec(context, prec):
    """A copy of `context` with a different precision."""
    scratch = context.copy()
    scratch.prec = prec
    return scratch


def _render(sign, intpart, fracpart, exponent, kind, spec):
    """Assemble the final string from the parts and the specifier."""
    precision = spec["precision"]
    if spec["comma"]:
        intpart = _group(intpart)
    if kind in "eE":
        body = intpart
        if fracpart:
            body += "." + fracpart
        elif precision:
            body += "." + ("0" * precision)
        marker = kind
        body += marker + ("+" if exponent >= 0 else "-") + str(abs(exponent))
    elif kind in "fF":
        body = intpart
        if fracpart:
            body += "." + fracpart
        elif precision:
            body += "." + ("0" * precision)
    elif kind in "gG":
        if fracpart:
            body = intpart + "." + fracpart
        else:
            body = intpart
        if exponent:
            marker = "E" if kind == "G" else "e"
            body += marker + ("+" if exponent >= 0 else "-") + str(abs(exponent))
    else:
        body = intpart
        if fracpart:
            body += "." + fracpart
        elif precision:
            body += "." + ("0" * precision)
        body += "%"
    return _pad(sign + body, spec)


def _group(digits):
    """Insert thousands separators into an integer part."""
    out = []
    count = 0
    for i in range(len(digits) - 1, -1, -1):
        out.append(digits[i])
        count += 1
        if count % 3 == 0 and i:
            out.append(",")
    out.reverse()
    return "".join(out)


def _pad(text, spec):
    """Apply the width, alignment and fill from a specifier."""
    width = spec["width"]
    if width is None or len(text) >= width:
        return text
    fill = spec["fill"]
    align = spec["align"] or ">"
    missing = width - len(text)
    if align == "<":
        return text + (fill * missing)
    if align == "^":
        left = missing // 2
        return (fill * left) + text + (fill * (missing - left))
    if align == "=":
        # The fill goes between the sign and the digits.
        if text[:1] in ("+", "-", " "):
            return text[0] + (fill * missing) + text[1:]
        return (fill * missing) + text
    return (fill * missing) + text

# ---------------------------------------------------------------------------
# The module's contexts
# ---------------------------------------------------------------------------


def _make_context(prec, rounding, traps):
    """Build one of the three standard contexts."""
    context = Context(prec=prec, rounding=rounding)
    for signal in _SIGNALS:
        context.traps[signal] = signal in traps
    return context


DefaultContext = _make_context(28, ROUND_HALF_EVEN, _DEFAULT_TRAPS)

BasicContext = _make_context(
    9, ROUND_HALF_UP,
    (InvalidOperation, DivisionByZero, Overflow, Underflow, Clamped))

ExtendedContext = _make_context(9, ROUND_HALF_EVEN, ())


def _context_create_decimal(self, num):
    """Read `num` as a Decimal, then round it to this context."""
    value = Decimal(num, self)
    return _round_to(value, self)


Context.create_decimal = _context_create_decimal


def _context_create_decimal_from_float(self, value):
    return _round_to(Decimal(value), self)


Context.create_decimal_from_float = _context_create_decimal_from_float


# The names a `from decimal import *` should bring in.
__all__ = [
    "Decimal", "Context", "DecimalException", "Clamped", "InvalidOperation",
    "DivisionByZero", "DivisionImpossible", "DivisionUndefined", "Inexact",
    "InvalidContext", "Rounded", "Subnormal", "Overflow", "Underflow",
    "FloatOperation", "ConversionSyntax", "getcontext", "setcontext",
    "localcontext", "DefaultContext", "BasicContext", "ExtendedContext",
    "MAX_PREC", "MAX_EMAX", "MIN_EMIN", "MIN_ETINY",
    "ROUND_CEILING", "ROUND_DOWN", "ROUND_FLOOR", "ROUND_HALF_DOWN",
    "ROUND_HALF_EVEN", "ROUND_HALF_UP", "ROUND_UP", "ROUND_05UP",
]
