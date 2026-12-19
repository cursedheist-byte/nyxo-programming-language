
class _AutoNull:
    """The value `auto()` carries until the metaclass assigns a number."""

    def __repr__(self):
        return "_auto_null"


_auto_null = _AutoNull()


class _AutoValue:
    """The marker `auto()` returns; the metaclass resolves it to a number."""

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return "auto(%r)" % (self.value,)


def auto(value=_auto_null):
    """A member value the metaclass assigns, one past the previous member."""
    return _AutoValue(value)


class _EnumMeta(type):
    def __new__(mcls, name, bases, ns, **kw):
        members = []
        # `auto()` is resolved to one past the previous member, so a member can
        # be given a value without writing the number.
        next_auto = 1
        for key in list(ns.keys()):
            if key.startswith("_"):
                continue
            value = ns[key]
            if isinstance(value, _AutoValue):
                if value.value is not _auto_null:
                    next_auto = value.value
                value = next_auto
                ns[key] = value
            if not isinstance(value, (int, str)):
                continue
            if isinstance(value, int):
                next_auto = value + 1
            members.append((key, value))
        cls = type.__new__(mcls, name, bases, ns)
        by_value = {}
        for key, value in members:
            member = object.__new__(cls)
            member._name = key
            member._value = value
            setattr(cls, key, member)
            by_value[value] = member
        cls._members = members
        cls._by_name = dict([(k, getattr(cls, k)) for k, v in members])
        cls._by_value = by_value
        return cls

    def __iter__(cls):
        for key, value in cls._members:
            yield getattr(cls, key)

    def __len__(cls):
        return len(cls._members)

    def __getitem__(cls, name):
        try:
            return cls._by_name[name]
        except KeyError:
            raise KeyError(name) from None

    def __call__(cls, value):
        # `Color(1)` looks a member up by its value, which is how a stored
        # number becomes a member again.
        try:
            return cls._by_value[value]
        except KeyError:
            raise ValueError("%r is not a valid %s" % (value, cls.__name__)) from None


class Enum(metaclass=_EnumMeta):
    def __repr__(self):
        return "<%s.%s: %r>" % (type(self).__name__, self._name, self._value)

    def __str__(self):
        # An `IntEnum` member prints as its number, because CPython's
        # `IntEnum.__str__` is `int.__str__`.
        if getattr(type(self), "_int_enum", False):
            return str(self._value)
        return "%s.%s" % (type(self).__name__, self._name)

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return hash(self._value)

    @property
    def name(self):
        return self._name

    @property
    def value(self):
        return self._value


class IntEnum(int, Enum):
    """An enum member that behaves as the integer it holds.

    Arithmetic delegates to the value and yields a plain integer, because
    CPython's `IntEnum` inherits `int`'s operators rather than returning
    members.
    """

    _int_enum = True

    def __int__(self):
        return self._value

    def __index__(self):
        return self._value

    def __add__(self, other):
        return self._value + other

    def __radd__(self, other):
        return other + self._value

    def __sub__(self, other):
        return self._value - other

    def __rsub__(self, other):
        return other - self._value

    def __mul__(self, other):
        return self._value * other

    def __rmul__(self, other):
        return other * self._value

    def __truediv__(self, other):
        return self._value / other

    def __floordiv__(self, other):
        return self._value // other

    def __mod__(self, other):
        return self._value % other

    def __neg__(self):
        return -self._value

    def __pos__(self):
        return +self._value

    def __abs__(self):
        return abs(self._value)

    def __eq__(self, other):
        """An `IntEnum` member equals the number it holds."""
        operand = _int_operand(other)
        if isinstance(operand, int) and not isinstance(operand, bool):
            return self._value == int(operand)
        return self is other

    def __ne__(self, other):
        return not self.__eq__(other)

    def __lt__(self, other):
        return self._value < _int_operand(other)

    def __le__(self, other):
        return self._value <= _int_operand(other)

    def __gt__(self, other):
        return self._value > _int_operand(other)

    def __ge__(self, other):
        return self._value >= _int_operand(other)


def _int_operand(other):
    """The integer a comparison operand stands for."""
    if isinstance(other, IntEnum):
        return other._value
    return other


def _flag_value(other):
    """The integer a flag operand stands for, or `None` when it is not a flag."""
    if isinstance(other, Flag):
        return other._value
    if isinstance(other, int) and not isinstance(other, bool):
        return int(other)
    return None


class Flag(Enum):
    """An enum whose members combine with bitwise operators.

    A combination that matches a declared member is that member, so
    `Flag.A | Flag.B` prints as the member when one exists and as an anonymous
    flag otherwise.
    """

    def _combine(self, other, op):
        left = self._value
        right = _flag_value(other)
        if right is None:
            return NotImplemented
        value = op(left, right)
        known = type(self)._by_value.get(value)
        if known is not None:
            return known
        if value == 0:
            zero = type(self)._by_value.get(0)
            if zero is not None:
                return zero
        out = object.__new__(type(self))
        out._value = value
        out._name = None
        return out

    def __or__(self, other):
        return self._combine(other, lambda a, b: a | b)

    def __and__(self, other):
        return self._combine(other, lambda a, b: a & b)

    def __xor__(self, other):
        return self._combine(other, lambda a, b: a ^ b)

    def __ror__(self, other):
        return self.__or__(other)

    def __rand__(self, other):
        return self.__and__(other)

    def __rxor__(self, other):
        return self.__xor__(other)

    def __invert__(self):
        return self._combine(self, lambda a, b: a & ~b)

    def __repr__(self):
        if self._name is None:
            return "<%s: %d>" % (type(self).__name__, self._value)
        return "<%s.%s: %d>" % (type(self).__name__, self._name, self._value)

    def __str__(self):
        if self._name is None:
            return "%s(%d)" % (type(self).__name__, self._value)
        return "%s.%s" % (type(self).__name__, self._name)


class IntFlag(int, Flag):
    _int_enum = True

    def __int__(self):
        return self._value

    def __index__(self):
        return self._value

    def __str__(self):
        return str(self._value)


class StrEnum(str, Enum):
    """An enum whose members are also the strings they are named for.

    A member's value is its own name lowercased when no value is given, which
    is what makes a `StrEnum` usable anywhere a string is.
    """

    _str_enum = True

    def __str__(self):
        """A `StrEnum` prints as the string it holds, not as `Color.RED`."""
        return self.value


def unique(cls):
    """Reject an enum whose members share a value."""
    seen = {}
    for name, value in cls._members:
        if value in seen:
            raise ValueError("duplicate values found in <enum '%s'>: %s -> %s"
                             % (cls.__name__, name, seen[value]))
        seen[value] = name
    return cls


class _MemberMarker:
    pass


class _NonMemberMarker:
    pass


# `member()` and `nonmember()` mark a class-body value that the metaclass would
# not otherwise treat as a member.
def member(value):
    return value


def nonmember(value):
    return value
