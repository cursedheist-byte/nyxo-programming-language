"""IPv4 and IPv6 addresses and networks.

An address is a number with a family and a text form; a network is an address
plus a prefix length. Both compare numerically, so sorting a list of addresses
gives them in host order rather than lexicographic order.

Integers are 64-bit here, so a 128-bit IPv6 address is kept as eight 16-bit
groups and the arithmetic that needs carries is done group by group. That keeps
every common operation exact; only `int()` of an address wider than 64 bits
raises `OverflowError`, which is the same limit every other module hits.
"""


class AddressValueError(ValueError):
    """Raised when a string is not a valid address."""


class NetmaskValueError(ValueError):
    """Raised when a prefix length is not valid."""


_MAX_I64 = 9223372036854775807


def _zero(count):
    """A fresh list of `count` zero groups."""
    return [0] * count


def _from_int(value, count):
    """The `count`-group form of a non-negative integer."""
    if value < 0:
        raise AddressValueError("address out of range")
    groups = _zero(count)
    index = count - 1
    while value > 0 and index >= 0:
        groups[index] = value & 0xFFFF
        value = value >> 16
        index = index - 1
    if value > 0:
        raise AddressValueError("address out of range")
    return groups


def _to_int(groups):
    """The integer `groups` denotes, raising when it exceeds 64 bits."""
    value = 0
    for group in groups:
        if value > (_MAX_I64 >> 16):
            raise OverflowError("int too large to convert")
        value = (value << 16) | group
    if value > _MAX_I64:
        raise OverflowError("int too large to convert")
    return value


def _cmp(left, right):
    """-1, 0 or 1 as `left` sorts before, equal to, or after `right`."""
    index = 0
    while index < len(left):
        if left[index] != right[index]:
            if left[index] < right[index]:
                return -1
            return 1
        index = index + 1
    return 0


def _and(left, right):
    """Group-wise conjunction."""
    out = []
    index = 0
    while index < len(left):
        out.append(left[index] & right[index])
        index = index + 1
    return out


def _or(left, right):
    """Group-wise disjunction."""
    out = []
    index = 0
    while index < len(left):
        out.append(left[index] | right[index])
        index = index + 1
    return out


def _not(groups):
    """Group-wise complement within the address width."""
    out = []
    for group in groups:
        out.append(0xFFFF ^ group)
    return out


def _hostmask_groups(groups):
    """The complement of `groups`, taken within the address width."""
    out = []
    for group in groups:
        out.append(0xFFFF ^ (group & 0xFFFF))
    return out


def _mask_groups(prefixlen, count):
    """The mask keeping the top `prefixlen` bits of a `count`-group address."""
    groups = _zero(count)
    remaining = prefixlen
    index = 0
    while index < count:
        if remaining >= 16:
            groups[index] = 0xFFFF
            remaining = remaining - 16
        elif remaining > 0:
            groups[index] = (0xFFFF << (16 - remaining)) & 0xFFFF
            remaining = 0
        index = index + 1
    return groups


def _inc(groups):
    """`groups` plus one, carrying upwards."""
    out = list(groups)
    index = len(out) - 1
    while index >= 0:
        if out[index] < 0xFFFF:
            out[index] = out[index] + 1
            return out
        out[index] = 0
        index = index - 1
    return out


def _dec(groups):
    """`groups` minus one, borrowing downwards."""
    out = list(groups)
    index = len(out) - 1
    while index >= 0:
        if out[index] > 0:
            out[index] = out[index] - 1
            return out
        out[index] = 0xFFFF
        index = index - 1
    return out


def _add_small(groups, amount):
    """`groups` plus a small non-negative integer."""
    out = list(groups)
    index = len(out) - 1
    carry = amount
    while index >= 0 and carry > 0:
        total = out[index] + carry
        out[index] = total & 0xFFFF
        carry = total >> 16
        index = index - 1
    if carry > 0:
        raise AddressValueError("address out of range")
    return out


def _sub_small(groups, amount):
    """`groups` minus a small non-negative integer."""
    out = list(groups)
    index = len(out) - 1
    borrow = amount
    while index >= 0 and borrow > 0:
        total = out[index] - borrow
        if total < 0:
            out[index] = total + 0x10000
            borrow = 1
        else:
            out[index] = total
            borrow = 0
        index = index - 1
    if borrow > 0:
        raise AddressValueError("address out of range")
    return out


def _difference(left, right):
    """`left` minus `right`, both the same width."""
    out = list(left)
    index = len(out) - 1
    borrow = 0
    while index >= 0:
        total = out[index] - right[index] - borrow
        if total < 0:
            out[index] = total + 0x10000
            borrow = 1
        else:
            out[index] = total
            borrow = 0
        index = index - 1
    return out


_V4_PRIVATE = [
    ("0.0.0.0", 8),
    ("10.0.0.0", 8),
    ("127.0.0.0", 8),
    ("169.254.0.0", 16),
    ("172.16.0.0", 12),
    ("192.0.0.0", 24),
    ("192.0.0.170", 31),
    ("192.0.2.0", 24),
    ("192.168.0.0", 16),
    ("198.18.0.0", 15),
    ("198.51.100.0", 24),
    ("203.0.113.0", 24),
    ("240.0.0.0", 4),
    ("255.255.255.255", 32),
]

_V4_PRIVATE_EXCEPTIONS = [
    ("192.0.0.9", 32),
    ("192.0.0.10", 32),
]

_V6_PRIVATE = [
    ("::1", 128),
    ("::", 128),
    ("::ffff:0:0", 96),
    ("64:ff9b:1::", 48),
    ("100::", 64),
    ("2001::", 23),
    ("2001:db8::", 32),
    ("2002::", 16),
    ("3fff::", 20),
    ("fc00::", 7),
    ("fe80::", 10),
]

_V6_PRIVATE_EXCEPTIONS = [
    ("2001:1::1", 128),
    ("2001:1::2", 128),
    ("2001:3::", 32),
    ("2001:4:112::", 48),
    ("2001:20::", 28),
    ("2001:30::", 28),
]

_V6_RESERVED = [
    ("::", 8),
    ("100::", 8),
    ("200::", 7),
    ("400::", 6),
    ("800::", 5),
    ("1000::", 4),
    ("4000::", 3),
    ("6000::", 3),
    ("8000::", 3),
    ("a000::", 3),
    ("c000::", 3),
    ("e000::", 4),
    ("f000::", 5),
    ("f800::", 6),
    ("fe00::", 9),
]


def _in_any(address, table):
    """Whether `address` lies in any `(text, prefixlen)` entry of `table`."""
    for entry in table:
        if address._in(entry[0], entry[1]):
            return True
    return False


class _BaseAddress:
    """Shared behaviour for a single address."""

    _count = 2
    _max_prefixlen = 32

    def __init__(self, groups):
        self._value = groups

    @property
    def version(self):
        raise NotImplementedError

    @property
    def max_prefixlen(self):
        return self._max_prefixlen

    def __int__(self):
        return _to_int(self._value)

    def __index__(self):
        return _to_int(self._value)

    def __hash__(self):
        value = 0
        for group in self._value:
            value = (value * 65599 + group) & _MAX_I64
        return value

    def __eq__(self, other):
        if isinstance(other, _BaseAddress):
            return self._max_prefixlen == other._max_prefixlen and (
                _cmp(self._value, other._value) == 0
            )
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def _compare(self, other):
        if not isinstance(other, _BaseAddress):
            return None
        if self._max_prefixlen != other._max_prefixlen:
            return None
        return _cmp(self._value, other._value)

    def __lt__(self, other):
        order = self._compare(other)
        if order is None:
            return NotImplemented
        return order < 0

    def __le__(self, other):
        order = self._compare(other)
        if order is None:
            return NotImplemented
        return order <= 0

    def __gt__(self, other):
        order = self._compare(other)
        if order is None:
            return NotImplemented
        return order > 0

    def __ge__(self, other):
        order = self._compare(other)
        if order is None:
            return NotImplemented
        return order >= 0

    def __add__(self, other):
        if not isinstance(other, int):
            return NotImplemented
        if other < 0:
            return self.__sub__(-other)
        return _from_groups(self.__class__, _add_small(self._value, other))

    def __sub__(self, other):
        if isinstance(other, int):
            if other < 0:
                return self.__add__(-other)
            return _from_groups(self.__class__, _sub_small(self._value, other))
        if isinstance(other, _BaseAddress):
            return _to_int(_difference(self._value, other._value))
        return NotImplemented

    def _in(self, network_text, prefixlen):
        """Whether this address lies in `network_text/prefixlen`."""
        base = _parse(self.__class__, network_text)
        mask = _mask_groups(prefixlen, self._count)
        return _cmp(_and(self._value, mask), _and(base, mask)) == 0


class IPv4Address(_BaseAddress):
    """A 32-bit address, written as four dotted octets."""

    _count = 2
    _max_prefixlen = 32

    def __init__(self, address):
        if isinstance(address, int):
            _BaseAddress.__init__(self, _from_int(address, 2))
            return
        if isinstance(address, bytes):
            if len(address) != 4:
                raise AddressValueError("a bytes address must be 4 bytes long")
            groups = _zero(2)
            index = 0
            while index < 4:
                shift = 1 - (index // 2)
                groups[shift] = (groups[shift] << 8) | address[index]
                index = index + 1
            _BaseAddress.__init__(self, groups)
            return
        _BaseAddress.__init__(self, _parse_ipv4(str(address)))

    @property
    def version(self):
        return 4

    @property
    def packed(self):
        """The address as four bytes, most significant first."""
        octets = self._octets()
        return bytes(octets)

    def _octets(self):
        high = self._value[0]
        low = self._value[1]
        return [
            (high >> 8) & 0xFF,
            high & 0xFF,
            (low >> 8) & 0xFF,
            low & 0xFF,
        ]

    @property
    def is_private(self):
        """Whether the address is in a range the IANA registry marks private.

        The list is the IPv4 special-purpose registry, and the two exceptions
        are anycast addresses inside `192.0.0.0/24` that are in fact globally
        reachable.
        """
        if not _in_any(self, _V4_PRIVATE):
            return False
        return not _in_any(self, _V4_PRIVATE_EXCEPTIONS)

    @property
    def is_global(self):
        """Whether the address is publicly routable.

        Shared address space is neither private nor global, so this cannot be
        `not is_private`; that range is subtracted explicitly.
        """
        return not self.is_private and not self._in("100.64.0.0", 10)

    @property
    def is_loopback(self):
        """Whether the address is in the loopback block."""
        return self._in("127.0.0.0", 8)

    @property
    def is_multicast(self):
        """Whether the address is in the multicast block."""
        return self._in("224.0.0.0", 4)

    @property
    def is_link_local(self):
        """Whether the address is link-local."""
        return self._in("169.254.0.0", 16)

    @property
    def is_reserved(self):
        """Whether the address is in the reserved block."""
        return self._in("240.0.0.0", 4)

    @property
    def is_unspecified(self):
        """Whether the address is the unspecified address."""
        return _cmp(self._value, _zero(2)) == 0

    @property
    def is_site_local(self):
        """IPv6-only; an IPv4 address has no site-local block."""
        return False

    def __str__(self):
        parts = []
        for octet in self._octets():
            parts.append(str(octet))
        return ".".join(parts)

    def __repr__(self):
        return "IPv4Address('%s')" % str(self)

    def __format__(self, spec):
        return format(str(self), spec)

    @property
    def reverse_pointer(self):
        """The name in the `in-addr.arpa` domain for this address."""
        octets = self._octets()
        octets.reverse()
        parts = []
        for octet in octets:
            parts.append(str(octet))
        return ".".join(parts) + ".in-addr.arpa"

    @property
    def exploded(self):
        """The address with every octet written out."""
        return str(self)

    @property
    def compressed(self):
        """The shortest text form, which for IPv4 is the only one."""
        return str(self)


class IPv6Address(_BaseAddress):
    """A 128-bit address, written as eight hexadecimal groups."""

    _count = 8
    _max_prefixlen = 128

    def __init__(self, address):
        if isinstance(address, int):
            _BaseAddress.__init__(self, _from_int(address, 8))
            return
        if isinstance(address, bytes):
            if len(address) != 16:
                raise AddressValueError("a bytes address must be 16 bytes long")
            groups = _zero(8)
            index = 0
            while index < 16:
                slot = index // 2
                groups[slot] = (groups[slot] << 8) | address[index]
                index = index + 1
            _BaseAddress.__init__(self, groups)
            return
        _BaseAddress.__init__(self, _parse_ipv6(str(address)))

    @property
    def version(self):
        return 6

    @property
    def packed(self):
        """The address as sixteen bytes, most significant first."""
        out = []
        for group in self._value:
            out.append((group >> 8) & 0xFF)
            out.append(group & 0xFF)
        return bytes(out)

    @property
    def is_private(self):
        """Whether the address is in a range the IANA registry marks private.

        `2001::/23` is a large special-purpose block, but a few allocations
        inside it are globally reachable, so they are subtracted again.
        """
        if self.ipv4_mapped is not None:
            return self.ipv4_mapped.is_private
        if not _in_any(self, _V6_PRIVATE):
            return False
        return not _in_any(self, _V6_PRIVATE_EXCEPTIONS)

    @property
    def is_global(self):
        """Whether the address is publicly routable."""
        return not self.is_private and not self.is_link_local

    @property
    def is_loopback(self):
        """Whether the address is `::1`."""
        return _cmp(self._value, _from_int(1, 8)) == 0

    @property
    def ipv4_mapped(self):
        """The IPv4 address this is an IPv4-mapped form of, when it is one."""
        prefix = _parse_ipv6("::ffff:0:0")
        if _cmp(self._value[:6], prefix[:6]) != 0:
            return None
        return _from_groups(IPv4Address, list(self._value[6:]))

    @property
    def is_multicast(self):
        """Whether the address is in `ff00::/8`."""
        return self._in("ff00::", 8)

    @property
    def is_link_local(self):
        """Whether the address is in `fe80::/10`."""
        return self._in("fe80::", 10)

    @property
    def is_reserved(self):
        """Whether the address is in one of the reserved blocks."""
        return _in_any(self, _V6_RESERVED)

    @property
    def is_unspecified(self):
        """Whether the address is `::`."""
        return _cmp(self._value, _zero(8)) == 0

    @property
    def is_site_local(self):
        """Whether the address is in the deprecated site-local block."""
        return self._in("fec0::", 10)

    def __str__(self):
        return _compress_v6(self._value)

    def __repr__(self):
        return "IPv6Address('%s')" % str(self)

    def __format__(self, spec):
        return format(str(self), spec)

    @property
    def exploded(self):
        """The address with every group written out."""
        parts = []
        for group in self._value:
            parts.append(_hex4(group))
        return ":".join(parts)

    @property
    def compressed(self):
        """The shortest text form, collapsing one run of zero groups."""
        return str(self)

    @property
    def reverse_pointer(self):
        """The name in the `ip6.arpa` domain for this address."""
        parts = []
        for group in self._value:
            parts.append(_hex4(group))
        text = "".join(parts)
        digits = []
        index = len(text) - 1
        while index >= 0:
            digits.append(text[index])
            index = index - 1
        return ".".join(digits) + ".ip6.arpa"


def _hex4(value):
    """`value` as four lowercase hexadecimal digits."""
    digits = "0123456789abcdef"
    return (
        digits[(value >> 12) & 0xF]
        + digits[(value >> 8) & 0xF]
        + digits[(value >> 4) & 0xF]
        + digits[value & 0xF]
    )


def _hex_short(value):
    """`value` as lowercase hexadecimal with no leading zeros."""
    digits = "0123456789abcdef"
    if value == 0:
        return "0"
    out = ""
    while value > 0:
        out = digits[value & 0xF] + out
        value = value >> 4
    return out


def _compress_v6(groups):
    """Write eight 16-bit groups, collapsing the longest run of zeros."""
    best_start = -1
    best_len = 0
    index = 0
    while index < 8:
        if groups[index] != 0:
            index = index + 1
            continue
        run = 0
        while index + run < 8 and groups[index + run] == 0:
            run = run + 1
        if run > best_len and run > 1:
            best_start = index
            best_len = run
        index = index + run
    parts = []
    index = 0
    while index < 8:
        if index == best_start:
            parts.append("")
            if index == 0:
                parts.append("")
            index = index + best_len
            if index == 8:
                parts.append("")
            continue
        parts.append(_hex_short(groups[index]))
        index = index + 1
    return ":".join(parts)


def _parse_ipv4(text):
    """The two-group form an IPv4 literal denotes."""
    parts = text.split(".")
    if len(parts) != 4:
        raise AddressValueError("expected 4 octets in " + repr(text))
    octets = []
    for part in parts:
        if not part:
            raise AddressValueError("empty octet in " + repr(text))
        for ch in part:
            if ch < "0" or ch > "9":
                raise AddressValueError("only decimal octets are supported")
        octet = int(part)
        if octet > 255:
            raise AddressValueError("octet out of range in " + repr(text))
        octets.append(octet)
    return [(octets[0] << 8) | octets[1], (octets[2] << 8) | octets[3]]


def _hex_digit(ch):
    """The value of one hexadecimal digit, or -1."""
    if ch >= "0" and ch <= "9":
        return ord(ch) - 48
    if ch >= "a" and ch <= "f":
        return ord(ch) - 87
    if ch >= "A" and ch <= "F":
        return ord(ch) - 55
    return -1


def _parse_ipv6(text):
    """The eight-group form an IPv6 literal denotes.

    The double colon may stand for any number of zero groups, at most one per
    address, so it is expanded before the groups are read.
    """
    if text.count("::") > 1:
        raise AddressValueError("at most one '::' is allowed")
    if "." in text:
        # A trailing IPv4 literal stands for the last two groups.
        head, _, dotted = text.rpartition(":")
        low = _parse_ipv4(dotted)
        text = head + ":" + _hex_short(low[0]) + ":" + _hex_short(low[1])
    if "::" in text:
        left, _, right = text.partition("::")
        left_groups = [g for g in left.split(":") if g]
        right_groups = [g for g in right.split(":") if g]
        missing = 8 - len(left_groups) - len(right_groups)
        if missing < 1:
            raise AddressValueError("too many groups in " + repr(text))
        groups = left_groups + (["0"] * missing) + right_groups
    else:
        groups = [g for g in text.split(":") if g]
        if len(groups) != 8:
            raise AddressValueError("expected 8 groups in " + repr(text))
    out = []
    for group in groups:
        if len(group) > 4:
            raise AddressValueError("group too long in " + repr(text))
        value = 0
        for ch in group:
            digit = _hex_digit(ch)
            if digit < 0:
                raise AddressValueError("invalid hex digit in " + repr(text))
            value = value * 16 + digit
        out.append(value)
    return out


def _from_groups(cls, groups):
    """An instance of `cls` holding `groups`, without re-parsing text."""
    obj = cls("0.0.0.0" if cls is IPv4Address or cls is IPv4Interface else "::")
    obj._value = list(groups)
    return obj


def _parse(cls, text):
    """The group form `text` denotes for the address class `cls`."""
    if cls is IPv6Address or cls is IPv6Interface:
        return _parse_ipv6(text)
    return _parse_ipv4(text)


class _BaseNetwork:
    """Shared behaviour for a network."""

    _address_class = IPv4Address
    _count = 2
    _max_prefixlen = 32

    def __init__(self, address, strict=True):
        text = str(address)
        if "/" in text:
            base, _, prefix = text.partition("/")
            prefixlen = _parse_prefix(prefix, self._max_prefixlen)
        else:
            base = text
            prefixlen = self._max_prefixlen
        host = self._address_class(base)
        self._prefixlen = prefixlen
        self._mask = _mask_groups(prefixlen, self._count)
        self._net = _and(host._value, self._mask)
        if strict and _cmp(self._net, host._value) != 0:
            raise ValueError(str(address) + " has host bits set")

    @property
    def version(self):
        raise NotImplementedError

    @property
    def max_prefixlen(self):
        return self._max_prefixlen

    @property
    def prefixlen(self):
        return self._prefixlen

    @property
    def network_address(self):
        """The first address in the network."""
        return self._make(self._net)

    def _make(self, groups):
        """An address object from `groups`, bypassing the text parser."""
        return _from_groups(self._address_class, groups)

    @property
    def _last(self):
        """The group form of the last address in the network."""
        return _or(self._net, _not(self._mask))

    @property
    def broadcast_address(self):
        """The last address in the network."""
        return self._make(self._last)

    @property
    def netmask(self):
        """The network mask as an address."""
        return self._make(self._mask)

    @property
    def hostmask(self):
        """The inverse of the netmask, as an address."""
        return self._make(_hostmask_groups(self._mask))

    @property
    def num_addresses(self):
        """How many addresses the network spans."""
        return 1 << (self._max_prefixlen - self._prefixlen)

    def hosts(self):
        """Every usable host address in the network.

        The network and broadcast addresses are excluded for IPv4, which is what
        a caller iterating a subnet expects.
        """
        current = self._net
        last = self._last
        if self._max_prefixlen == 32:
            current = _inc(current)
            last = _dec(last)
        while _cmp(current, last) <= 0:
            yield self._make(current)
            current = _inc(current)

    def __iter__(self):
        current = self._net
        last = self._last
        while _cmp(current, last) <= 0:
            yield self._make(current)
            current = _inc(current)

    def __contains__(self, other):
        if isinstance(other, _BaseNetwork):
            if other._max_prefixlen != self._max_prefixlen:
                return False
            return _cmp(self._net, other._net) <= 0 and (
                _cmp(other._last, self._last) <= 0
            )
        if isinstance(other, _BaseAddress):
            if other.max_prefixlen != self._max_prefixlen:
                return False
            return _cmp(_and(other._value, self._mask), self._net) == 0
        return False

    def __eq__(self, other):
        if isinstance(other, _BaseNetwork):
            return (
                self._max_prefixlen == other._max_prefixlen
                and self._prefixlen == other._prefixlen
                and _cmp(self._net, other._net) == 0
            )
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        value = self._prefixlen
        for group in self._net:
            value = (value * 65599 + group) & _MAX_I64
        return value

    def __str__(self):
        return str(self.network_address) + "/" + str(self._prefixlen)

    def __repr__(self):
        return "%s('%s')" % (_type_name(self), str(self))

    def __format__(self, spec):
        return format(str(self), spec)

    def subnet_of(self, other):
        """Whether this network is contained in `other`."""
        return self in other

    def supernet_of(self, other):
        """Whether this network contains `other`."""
        return other in self

    def subnets(self, prefixlen_diff=1, new_prefix=None):
        """The subnets this network splits into."""
        if new_prefix is None:
            new_prefix = self._prefixlen + prefixlen_diff
        if new_prefix <= self._prefixlen or new_prefix > self._max_prefixlen:
            raise ValueError("new prefix must be longer than the current one")
        count = 1 << (new_prefix - self._prefixlen)
        step = 1 << (self._max_prefixlen - new_prefix)
        current = self._net
        index = 0
        while index < count:
            yield self.__class__(str(self._make(current)) + "/" + str(new_prefix), False)
            current = _add_small(current, step)
            index = index + 1

    def supernet(self, prefixlen_diff=1, new_prefix=None):
        """The network `prefixlen_diff` bits wider than this one."""
        if new_prefix is None:
            new_prefix = self._prefixlen - prefixlen_diff
        if new_prefix < 0 or new_prefix >= self._prefixlen:
            raise ValueError("new prefix must be shorter than the current one")
        return self.__class__(
            str(self._make(self._net)) + "/" + str(new_prefix), False
        )

    def address_exclude(self, other):
        """The networks that remain when `other` is removed from this one."""
        if other not in self:
            raise ValueError(str(other) + " is not a subnet of " + str(self))
        if other._prefixlen == self._prefixlen:
            return
        result = []
        current = self
        while current._prefixlen < other._prefixlen:
            for half in current.subnets(1):
                if other in half:
                    current = half
                else:
                    result.append(half)
        for item in result:
            yield item

    @property
    def is_private(self):
        """Whether the network is in a private range."""
        return self.network_address.is_private

    @property
    def is_global(self):
        """Whether the network is publicly routable."""
        return self.network_address.is_global

    @property
    def is_loopback(self):
        """Whether the network is the loopback block."""
        return self.network_address.is_loopback

    @property
    def is_multicast(self):
        """Whether the network is the multicast block."""
        return self.network_address.is_multicast

    @property
    def is_link_local(self):
        """Whether the network is link-local."""
        return self.network_address.is_link_local

    @property
    def is_reserved(self):
        """Whether the network is in a reserved block."""
        return self.network_address.is_reserved

    @property
    def is_unspecified(self):
        """Whether the network is the unspecified network."""
        return self.network_address.is_unspecified


def _type_name(obj):
    """The class name of `obj`."""
    return type(obj).__name__


class IPv4Network(_BaseNetwork):
    """An IPv4 network: an address and a prefix length."""

    _address_class = IPv4Address
    _count = 2
    _max_prefixlen = 32

    @property
    def version(self):
        return 4

    @property
    def is_site_local(self):
        return False


class IPv6Network(_BaseNetwork):
    """An IPv6 network: an address and a prefix length."""

    _address_class = IPv6Address
    _count = 8
    _max_prefixlen = 128

    @property
    def version(self):
        return 6

    @property
    def is_site_local(self):
        return self.network_address.is_site_local

    def hosts(self):
        """Every address except the subnet-router anycast address."""
        current = _inc(self._net)
        last = self._last
        while _cmp(current, last) <= 0:
            yield self._make(current)
            current = _inc(current)


class IPv4Interface(IPv4Address):
    """An address with a prefix length attached."""

    def __init__(self, address):
        text = str(address)
        if "/" in text:
            base, _, prefix = text.partition("/")
            self._prefixlen = _parse_prefix(prefix, 32)
        else:
            base = text
            self._prefixlen = 32
        IPv4Address.__init__(self, base)

    @property
    def network(self):
        """The network this interface belongs to."""
        return IPv4Network(str(self.ip) + "/" + str(self._prefixlen), False)

    @property
    def ip(self):
        """The address, without the prefix length."""
        return _from_groups(IPv4Address, self._value)

    @property
    def with_prefixlen(self):
        """The interface as address and prefix length."""
        return str(self.ip) + "/" + str(self._prefixlen)

    @property
    def with_netmask(self):
        """The interface with a dotted netmask."""
        return str(self.ip) + "/" + str(self.network.netmask)

    @property
    def with_hostmask(self):
        """The interface with an inverted netmask."""
        return str(self.ip) + "/" + str(self.network.hostmask)

    def __str__(self):
        return self.with_prefixlen

    def __repr__(self):
        return "IPv4Interface('%s')" % str(self)


class IPv6Interface(IPv6Address):
    """An IPv6 address with a prefix length attached."""

    def __init__(self, address):
        text = str(address)
        if "/" in text:
            base, _, prefix = text.partition("/")
            self._prefixlen = _parse_prefix(prefix, 128)
        else:
            base = text
            self._prefixlen = 128
        IPv6Address.__init__(self, base)

    @property
    def network(self):
        """The network this interface belongs to."""
        return IPv6Network(str(self.ip) + "/" + str(self._prefixlen), False)

    @property
    def ip(self):
        """The address, without the prefix length."""
        return _from_groups(IPv6Address, self._value)

    @property
    def with_prefixlen(self):
        """The interface as address and prefix length."""
        return str(self.ip) + "/" + str(self._prefixlen)

    @property
    def with_netmask(self):
        """The interface with a netmask address."""
        return str(self.ip) + "/" + str(self.network.netmask)

    @property
    def with_hostmask(self):
        """The interface with an inverted netmask."""
        return str(self.ip) + "/" + str(self.network.hostmask)

    def __str__(self):
        return self.with_prefixlen

    def __repr__(self):
        return "IPv6Interface('%s')" % str(self)


def _parse_prefix(text, max_prefixlen):
    """The prefix length `text` denotes."""
    for ch in text:
        if ch < "0" or ch > "9":
            raise NetmaskValueError("invalid prefix length " + repr(text))
    value = int(text)
    if value < 0 or value > max_prefixlen:
        raise NetmaskValueError("prefix length out of range: " + repr(text))
    return value


def ip_address(address):
    """An `IPv4Address` or `IPv6Address`, depending on the text."""
    text = str(address)
    if ":" in text:
        return IPv6Address(text)
    return IPv4Address(text)


def ip_network(address, strict=True):
    """An `IPv4Network` or `IPv6Network`, depending on the text."""
    text = str(address)
    if ":" in text:
        return IPv6Network(text, strict)
    return IPv4Network(text, strict)


def ip_interface(address):
    """An `IPv4Interface` or `IPv6Interface`, depending on the text."""
    text = str(address)
    if ":" in text:
        return IPv6Interface(text)
    return IPv4Interface(text)


def v4_int_to_packed(address):
    """A 32-bit integer as four bytes."""
    return IPv4Address(address).packed


def v6_int_to_packed(address):
    """A 128-bit integer as sixteen bytes."""
    return IPv6Address(address).packed


def summarize_address_range(first, last):
    """The minimal list of networks covering the range `first` to `last`."""
    if first.version != last.version:
        raise TypeError("first and last must be the same version")
    if _cmp(first._value, last._value) > 0:
        raise ValueError("first address must be lower than last")
    current = list(first._value)
    count = len(current)
    end = last._value
    while _cmp(current, end) <= 0:
        span = 1
        while True:
            candidate = span * 2
            bits = candidate.bit_length() - 1
            # A block is aligned when its base has no bits set below its size,
            # and it fits only when its last address is still within the range.
            aligned = _cmp(
                _and(current, _mask_groups(first.max_prefixlen - bits, count)), current
            ) == 0
            fits = _cmp(_add_small(current, candidate - 1), end) <= 0
            if not aligned or not fits:
                break
            span = candidate
        prefix = first.max_prefixlen - (span.bit_length() - 1)
        yield ip_network(
            str(_from_groups(first.__class__, current)) + "/" + str(prefix), False
        )
        current = _add_small(current, span)


def _net_key(network):
    """A sort key placing networks in host order with shorter prefixes first."""
    return (network.version, str(network.network_address), network.prefixlen)


def collapse_addresses(addresses):
    """The networks in `addresses` with overlaps and siblings merged.

    Sorting into host order first means a container always precedes what it
    contains, so one pass can drop the contained networks. Merging then repeats
    until nothing changes, because combining two halves can make the result
    adjacent to its own neighbour.
    """
    items = sorted(addresses, key=_net_key)
    result = []
    for item in items:
        if result and result[-1].version == item.version and item in result[-1]:
            continue
        result.append(item)
    merged = True
    while merged:
        merged = False
        index = 0
        while index + 1 < len(result):
            first = result[index]
            second = result[index + 1]
            parent = _sibling_parent(first, second)
            if parent is None:
                index = index + 1
                continue
            result[index:index + 2] = [parent]
            merged = True
            index = 0 if index > 0 else 0
    return result


def _sibling_parent(first, second):
    """The network covering `first` and `second` when they are two halves."""
    if first.version != second.version:
        return None
    if first.prefixlen != second.prefixlen:
        return None
    if first.prefixlen == 0:
        return None
    count = 2 if first.version == 4 else 8
    size = 1 << (first.max_prefixlen - first.prefixlen)
    # The second block must start exactly where the first ends, and the pair has
    # to sit on a boundary twice its size, or it is not a pair of siblings.
    if _cmp(_add_small(first._net, size), second._net) != 0:
        return None
    shorter = first.max_prefixlen - (size * 2).bit_length() + 1
    if _cmp(_and(first._net, _mask_groups(shorter, count)), first._net) != 0:
        return None
    return first.__class__(str(_from_groups(first._address_class, first._net)) + "/" + str(shorter), False)


def _packed_bytes(packed):
    """The byte values of `packed`."""
    out = []
    for byte in packed:
        out.append(byte)
    return out


def ip_address_from_packed(packed):
    """An address from its packed bytes."""
    if len(packed) == 4:
        return IPv4Address(packed)
    if len(packed) == 16:
        return IPv6Address(packed)
    raise ValueError("packed address must be 4 or 16 bytes")
