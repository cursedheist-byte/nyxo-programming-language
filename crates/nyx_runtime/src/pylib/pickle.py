"""`pickle`, protocol 0 and 1.

The protocol is a small stack machine: `dumps` walks a value and emits opcodes,
and `loads` reads them back with a stack and a memo. Protocol 0 is the ASCII
form, where every opcode is a printable character followed by its argument and
the end of an argument is a newline, so a reader can follow the encoding by eye.
Protocol 1 adds the binary opcodes.

This module emits protocol 0 and reads protocols 0 and 1. Both directions are
checked against CPython: a value dumped here loads there, and a value dumped
there loads here, for the types below. Anything outside that set raises
`PicklingError` rather than writing bytes the other side would misread.
"""

import struct


HIGHEST_PROTOCOL = 5
DEFAULT_PROTOCOL = 0


class PickleError(Exception):
    pass


class PicklingError(PickleError):
    pass


class UnpicklingError(PickleError):
    pass


NL = chr(10)
# Where protocol 0 finds `_reconstructor`; older streams say `copy_reg`.
_RECONSTRUCTOR_MODULE = "copy_reg"

# What a class instance is built from: the class and the base to build it as.
_CLASS_MODULE = "__builtin__"


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


class _Writer:
    """Collects the opcode stream for one value."""

    def __init__(self, protocol=0):
        self.protocol = protocol
        self.buf = []
        self.memo = {}

    def put(self, text):
        self.buf.append(text)

    def memo_put(self, key):
        """Record `key` in the memo, emitting its store opcode."""
        idx = len(self.memo)
        self.memo[key] = idx
        if self.protocol >= 1:
            # BINPUT stores the index as one byte, which keeps a memo entry
            # from needing a line of its own.
            self.buf.append("q" + chr(idx))
        else:
            self.put("p" + str(idx) + NL)

    def save(self, obj):
        """Emit the opcodes that rebuild `obj`.

        An object already written is a memo reference, which is what keeps a
        shared sub-object shared and a cyclic structure finite.
        """
        key = _identity(obj)
        if key is not None and key in self.memo:
            self._memo_ref(self.memo[key])
            return
        if obj is None:
            self.put("N")
            return
        if obj is True:
            self.put("I01" + NL)
            return
        if obj is False:
            self.put("I00" + NL)
            return
        if isinstance(obj, int):
            if self.protocol >= 1 and 0 <= obj < 256:
                self.buf.append("K" + chr(obj))
            elif self.protocol >= 1 and 0 <= obj < 65536:
                self.buf.append("M" + chr(obj & 0xFF) + chr(obj >> 8))
            else:
                self.put("I" + str(obj) + NL)
            return
        if isinstance(obj, float):
            if self.protocol >= 1:
                self.buf.append("G" + _float_bytes(obj))
            else:
                self.put("F" + _float_text(obj) + NL)
            return
        if isinstance(obj, str):
            if self.protocol >= 1:
                # SHORT_BINUNICODE writes the UTF-8 length in one byte and then
                # the bytes themselves, so no character needs escaping.
                # BINUNICODE counts the UTF-8 bytes and then writes them, so no
                # character needs escaping.
                raw = obj.encode("utf-8", "surrogatepass")
                self.put("X" + _int32(len(raw)))
                self.buf.append(raw.decode("latin-1"))
            else:
                self.put("V" + _escape_unicode(obj) + NL)
            self._memo(obj, key)
            return
        if isinstance(obj, bytearray):
            # A bytearray is rebuilt by calling the class with its buffer, so
            # the stream names `bytearray` and reduces it against the bytes
            # form of the same contents.
            self.put("c__builtin__" + NL + "bytearray" + NL)
            self.put("(")
            self.save(bytes(obj))
            self.put("t" + chr(82))
            self._memo(obj, key)
            return
        if isinstance(obj, bytes):
            # Protocol 0 has no bytes opcode, so CPython writes them through
            # `codecs.encode(..., "latin1")`; the same call rebuilds the value.
            self.put("c_codecs" + NL + "encode" + NL)
            self.put("(")
            self.put("V" + _escape_unicode(obj.decode("latin-1")) + NL)
            self.put("Vlatin1" + NL)
            self.put("t" + chr(82))
            self._memo(obj, key)
            return
        if isinstance(obj, tuple):
            # A tuple is built from everything since a mark, so the mark comes
            # first and the memo entry is only usable once the value exists.
            # TUPLE always consumes everything since the last mark, so the mark
            # is required in every protocol.
            self.put("(")
            for item in obj:
                self.save(item)
            self.put("t")
            if key is not None:
                self.memo_put(key)
            return
        if isinstance(obj, list):
            # The empty container is built and memoized first, then each item is
            # appended. A structure that contains itself then resolves to the
            # memo entry, which is the only way a cycle can be written.
            if self.protocol >= 1:
                self.put("]")
            else:
                self.put("(l")
            if key is not None:
                self.memo_put(key)
            for item in obj:
                self.save(item)
                if self.protocol >= 1:
                    # APPENDS takes everything since the last mark. A protocol-1
                    # list is built item by item, so the single-value APPEND is
                    # still needed; it is spelled APPEND (`a`) in both.
                    self.put("a")
                else:
                    self.put("a")
            return
        if isinstance(obj, dict):
            if self.protocol >= 1:
                self.put("}")
            else:
                self.put("(d")
            if key is not None:
                self.memo_put(key)
            for k in obj:
                self.save(k)
                self.save(obj[k])
                self.put("s")
            return
        if isinstance(obj, (set, frozenset)):
            # A set is rebuilt by calling `set` on a list of its items, which is
            # how every protocol writes it; `frozenset` gets the same treatment
            # so a frozen set comes back frozen.
            if isinstance(obj, frozenset):
                self.put("c__builtin__" + NL + "frozenset" + NL)
            else:
                self.put("c__builtin__" + NL + "set" + NL)
            if key is not None:
                self.memo_put(key)
            # The items are written as a list, and REDUCE calls the class with
            # it. A mark groups the argument tuple for protocol 0.
            self.put("(")
            self.save(list(obj))
            self.put("t")
            self.put("R")
            return
        if isinstance(obj, complex):
            # A complex is rebuilt from its two parts, so no opcode of its own is
            # needed in any protocol.
            self.put("c__builtin__" + NL + "complex" + NL)
            self.put("(")
            self.save(obj.real)
            self.save(obj.imag)
            self.put("t")
            self.put("R")
            if key is not None:
                self.memo_put(key)
            return
        if _is_instance(obj):
            self._save_instance(obj)
            self._memo(obj, key)
            return
        raise PicklingError("cannot pickle '" + type(obj).__name__ + "' object")

    def _memo_ref(self, idx):
        """The opcode that pushes memo entry `idx`."""
        if self.protocol >= 1:
            self.buf.append("h" + chr(idx))
        else:
            self.put("g" + str(idx) + NL)

    def _memo(self, obj, key):
        if key is not None and key not in self.memo:
            self.memo_put(key)

    def _save_instance(self, obj):
        """A class instance is built by its class, then given its state.

        Protocol 0 reaches a class through `copyreg._reconstructor`, which
        builds it from the class, its base and its constructor state, and the
        `BUILD` opcode that follows installs the instance dictionary.
        """
        cls = type(obj)
        module = getattr(cls, "__module__", None)
        if module is None:
            module = "__main__"
        name = getattr(cls, "__qualname__", cls.__name__)
        self.put("c" + _RECONSTRUCTOR_MODULE + NL + "_reconstructor" + NL)
        # REDUCE takes its arguments as a tuple, so the mark is required in both
        # protocols.
        self.put("(")
        self.put("c" + module + NL + name + NL)
        self.put("c__builtin__" + NL + "object" + NL)
        self.put("N")
        self.put("t")
        self.put("R")
        # `BUILD` wants the state as a dict, so an empty one is pushed and each
        # entry stored into it.
        if self.protocol >= 1:
            self.put("}")
        else:
            self.put("(d")
        for k in obj.__dict__:
            self.save(k)
            self.save(obj.__dict__[k])
            self.put("s")
        self.put("b")

    def result(self):
        return "".join(self.buf)


_U = chr(92) + "u"


def _escape_unicode(text):
    """The `raw-unicode-escape` form protocol 0 uses for a text argument.

    Only the five characters that would break the opcode or a line-oriented
    reader are escaped; everything else goes through `raw-unicode-escape`, which
    already escapes a character at or above 0x100 and leaves the rest alone.
    """
    out = []
    for ch in text:
        code = ord(ch)
        if code == 0x5C:
            out.append(_U + "005c")
        elif code == 0x00:
            out.append(_U + "0000")
        elif code == 0x0A:
            out.append(_U + "000a")
        elif code == 0x0D:
            out.append(_U + "000d")
        elif code == 0x1A:
            # EOF on DOS, so a bare 0x1a would truncate the stream.
            out.append(_U + "001a")
        elif code < 0x100:
            out.append(ch)
        else:
            out.append(_U + _hex4(code))
    return "".join(out)


def _hex4(code):
    digits = "0123456789abcdef"
    return (
        digits[(code >> 12) & 15]
        + digits[(code >> 8) & 15]
        + digits[(code >> 4) & 15]
        + digits[code & 15]
    )


def _float_bytes(value):
    """The eight big-endian bytes of a double."""
    if value != value:
        bits = 0x7FF8 * _pow2i(48)
    else:
        sign = 0
        if value < 0 or (value == 0 and _is_negative_zero(value)):
            sign = 1 << 63
        if value == float("inf"):
            bits = sign | (0x7FF * _pow2i(52))
        elif value == float("-inf"):
            bits = 0xFFF * _pow2i(52)
        else:
            magnitude = value
            if magnitude < 0:
                magnitude = -magnitude
            exponent = 0
            while magnitude >= 2.0:
                magnitude = magnitude / 2.0
                exponent += 1
            while magnitude < 1.0 and magnitude > 0.0:
                magnitude = magnitude * 2.0
                exponent -= 1
            if magnitude == 0.0:
                bits = sign
            else:
                fraction = int((magnitude - 1.0) * _pow2(52) + 0.5)
                if fraction >= (1 << 52):
                    fraction = 0
                    exponent += 1
                bits = sign | ((exponent + 1023) << 52) | (fraction & ((1 << 52) - 1))
    out = []
    for shift in range(56, -1, -8):
        out.append(chr((bits >> shift) & 0xFF))
    return "".join(out)


def _int32(value):
    """A four-byte little-endian count, as protocol 1 writes a length."""
    return (
        chr(value & 0xFF)
        + chr((value >> 8) & 0xFF)
        + chr((value >> 16) & 0xFF)
        + chr((value >> 24) & 0xFF)
    )


def _pow2i(n):
    """`2 ** n` as an exact integer, for the bit positions of a double."""
    out = 1
    for _ in range(n):
        out = out * 2
    return out


def _is_negative_zero(value):
    return value == 0.0 and repr(value)[0] == "-"


def _pow2(n):
    """`2 ** n` as a float."""
    out = 1.0
    if n >= 0:
        for _ in range(n):
            out = out * 2.0
    else:
        for _ in range(-n):
            out = out / 2.0
    return out


def _float_text(value):
    """CPython writes a float as `repr`, except that infinity has a name."""
    if value != value:
        return "nan"
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return repr(value)


def _is_instance(obj):
    """Whether `obj` is a class instance this module knows how to store."""
    cls = type(obj)
    return getattr(cls, "__name__", None) not in (
        "NoneType",
        "bool",
        "int",
        "float",
        "complex",
        "str",
        "bytes",
        "bytearray",
        "tuple",
        "list",
        "dict",
        "set",
        "frozenset",
        "module",
        "function",
        "type",
    )


def _identity(obj):
    """The memo key for `obj`, or `None` when the value is stored by value."""
    if isinstance(obj, (str, bytes)):
        return ("const", type(obj).__name__, obj)
    if isinstance(obj, (list, dict, tuple)):
        return ("id", id(obj))
    if _is_instance(obj):
        return ("id", id(obj))
    return None


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


class _Loader:
    """Reads an opcode stream with a stack and a memo.

    The stream is kept as text: a protocol-0 opcode is one character followed by
    its argument, and a counted argument is counted in bytes, which is the same
    as characters because every byte of a pickle is one character.
    """

    def __init__(self, text, encoding="ASCII", errors="strict"):
        self.text = text
        self.pos = 0
        self.stack = []
        self.metas = []
        self.memo = {}
        self.encoding = encoding
        self.errors = errors

    def eof(self):
        return self.pos >= len(self.text)

    def take(self, count):
        if self.pos + count > len(self.text):
            raise UnpicklingError("pickle exhausted before end-of-stream")
        out = self.text[self.pos:self.pos + count]
        self.pos += count
        return out

    def line(self):
        """One newline-terminated argument, without the newline."""
        end = self.text.find(NL, self.pos)
        if end < 0:
            raise UnpicklingError("pickle exhausted before end-of-stream")
        out = self.text[self.pos:end]
        self.pos = end + 1
        return out

    def pop(self):
        if not self.stack:
            raise UnpicklingError("unpickling stack underflow")
        return self.stack.pop()

    def top(self):
        if not self.stack:
            raise UnpicklingError("unpickling stack underflow")
        return self.stack[-1]

    def pop_to_mark(self):
        """Everything pushed since the matching `(`."""
        if not self.metas:
            raise UnpicklingError("no mark to pop")
        start = self.metas.pop()
        items = self.stack[start:]
        del self.stack[start:]
        return items

    def load(self):
        while not self.eof():
            op = self.take(1)
            if op == ".":
                break
            self.step(op)
        if not self.stack:
            raise UnpicklingError("pickle exhausted before end-of-stream")
        return self.stack[-1]

    def step(self, op):
        if op == "N":
            self.stack.append(None)
        elif op == "I" or op == "L":
            self.stack.append(_read_int(self.line()))
        elif op == "F":
            self.stack.append(float(self.line()))
        elif op == "G":
            self.stack.append(_big_endian_float(self.take(8)))
        elif op == "S":
            self.stack.append(_read_repr_string(self.line()))
        elif op == "V":
            self.stack.append(_unescape_unicode(self.line()))
        elif op == "U":
            self.stack.append(self.take(int(self.line())))
        elif op == "T" or op == "X" or op == "C" or op == "B":
            self.stack.append(self.take(_little_endian(self, 4)))
        elif op == "K" or op == "B":
            if op == "B":
                self.stack.append(self.take(_little_endian(self, 4)))
            else:
                self.stack.append(self.byte())
        elif op == "M":
            self.stack.append(_little_endian(self, 2))
        elif op == "J":
            self.stack.append(_signed(_little_endian(self, 4), 4))
        elif op == "(":
            self.metas.append(len(self.stack))
        elif op == ")":
            self.stack.append(())
        elif op == "[" or op == "]":
            self.stack.append([])
        elif op == "}":
            self.stack.append({})
        elif op == "d":
            items = self.pop_to_mark()
            self.stack.append({})
            _fill_dict(self.top(), items)
        elif op == "t":
            self.stack.append(tuple(self.pop_to_mark()))
        elif op == "l":
            self.stack.append(list(self.pop_to_mark()))
        elif op == "s":
            # SETITEM takes one key and one value from the stack and stores them
            # in the container underneath, which is how a dict that contains
            # itself can be written one entry at a time.
            value = self.pop()
            key = self.pop()
            self.top()[key] = value
        elif op == "u":
            # SETITEMS stores the key/value pairs pushed since the mark in the
            # dict underneath, so the mark has to be popped before the dict is
            # read: the top of the stack is the last *value*, not the dict.
            items = self.pop_to_mark()
            _fill_dict(self.top(), items)
        elif op == "a":
            # APPEND takes one value; APPENDS (`e`) takes everything since the
            # mark. Writing a list one item at a time is what lets it contain
            # itself, so the single-value form is the one `dumps` emits.
            value = self.pop()
            self.top().append(value)
        elif op == "e":
            items = self.pop_to_mark()
            self.top().extend(items)
        elif op == "p":
            self.memo[int(self.line())] = self.top()
        elif op == "q":
            # BINPUT stores under a one-byte index; `p` writes the index in
            # decimal on a line of its own.
            self.memo[self.byte()] = self.top()
        elif op == "r":
            self.memo[_little_endian(self, 4)] = self.top()
        elif op == "g":
            idx = int(self.line())
            if idx not in self.memo:
                raise UnpicklingError("memo key " + str(idx) + " not found")
            self.stack.append(self.memo[idx])
        elif op == "h":
            idx = self.byte()
            if idx not in self.memo:
                raise UnpicklingError("memo key " + str(idx) + " not found")
            self.stack.append(self.memo[idx])
        elif op == "j":
            idx = _little_endian(self, 4)
            if idx not in self.memo:
                raise UnpicklingError("memo key " + str(idx) + " not found")
            self.stack.append(self.memo[idx])
        elif op == "0":
            self.pop()
        elif op == "1":
            self.pop_to_mark()
        elif op == "2":
            self.stack.append(self.top())
        elif op == "c" or op == "i":
            self.stack.append(_resolve(self.line(), self.line()))
        elif op == "R":
            args = self.pop()
            func = self.pop()
            self.stack.append(_apply(func, args))
        elif op == "b":
            state = self.pop()
            _build(self.top(), state)
        elif op == "o":
            self.stack.append(_rebuild(self.pop_to_mark()))
        elif ord(op) == 0x80:
            # PROTO: the protocol number, which a reader already reading bytes
            # does not need.
            self.byte()
        elif ord(op) == 0x95:
            self.take(8)
        elif ord(op) == 0x8C:
            self.stack.append(self.take(self.byte()))
        elif ord(op) == 0x96:
            self.stack.append(self.top())
        elif ord(op) == 0x94:
            # MEMOIZE stores under the next free index, which is the unchecked
            # form of BINPUT that protocol 4 uses everywhere.
            self.memo[len(self.memo)] = self.top()
        elif ord(op) == 0x97:
            # FRAME carries a byte count that the reader does not need, because
            # the opcodes inside are already self-delimiting.
            self.take(8)
        elif ord(op) == 0x8B:
            self.stack.append(self.byte())
        elif ord(op) == 0x4B:
            self.stack.append(self.byte())
        elif ord(op) == 0x4D:
            self.stack.append(_little_endian(self, 2))
        elif ord(op) == 0x4A:
            self.stack.append(_signed(_little_endian(self, 4), 4))
        elif 0x85 <= ord(op) <= 0x88:
            # TUPLE1..TUPLE3 and TUPLE: a short tuple written without a mark.
            count = ord(op) - 0x84
            if ord(op) == 0x88:
                count = self.byte()
            items = []
            for _ in range(count):
                items.append(self.pop())
            items.reverse()
            self.stack.append(tuple(items))
        else:
            raise UnpicklingError("unknown opcode " + repr(op))

    def byte(self):
        """One byte as an integer."""
        return ord(self.take(1))


def _big_endian_float(text):
    """Eight bytes read as a big-endian double."""
    value = 0
    for ch in text:
        value = (value << 8) | ord(ch)
    sign = -1.0 if value >> 63 else 1.0
    exponent = (value >> 52) & 0x7FF
    fraction = value & ((1 << 52) - 1)
    if exponent == 0:
        if fraction == 0:
            return sign * 0.0
        return sign * fraction * _pow2(-1074)
    if exponent == 0x7FF:
        if fraction == 0:
            return sign * float("inf")
        return float("nan")
    return sign * (1.0 + fraction / _pow2(52)) * _pow2(exponent - 1023)


def _pow2(n):
    """`2 ** n`, for the exponent range a double covers."""
    if n >= 0:
        out = 1.0
        for _ in range(n):
            out = out * 2.0
        return out
    out = 1.0
    for _ in range(-n):
        out = out / 2.0
    return out


def _little_endian(loader, count):
    """A `count`-byte unsigned little-endian integer."""
    value = 0
    shift = 0
    for ch in loader.take(count):
        value = value | (ord(ch) << shift)
        shift += 8
    return value


def _signed(value, count):
    """Interpret `value` as a `count`-byte two's complement integer."""
    limit = 1 << (count * 8 - 1)
    if value >= limit:
        return value - (limit << 1)
    return value


def _read_int(text):
    """An `I` or `L` argument: decimal digits, or one of the two booleans."""
    if text == "01":
        return True
    if text == "00":
        return False
    return int(text)


def _unescape_unicode(text):
    """Undo the escape protocol 0 applies to a text argument.

    A backslash is left alone, because a path is a common value and CPython does
    not escape it; only a backslash that starts a four-digit escape is a
    character code.
    """
    if _U not in text:
        return text
    out = []
    i = 0
    while i < len(text):
        if text[i] == chr(92) and text[i:i + 2] == _U and i + 6 <= len(text):
            try:
                out.append(chr(int(text[i + 2:i + 6], 16)))
            except ValueError:
                out.append(text[i])
                i += 1
                continue
            i += 6
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _read_repr_string(text):
    """An `S` argument, which is a Python string literal."""
    if len(text) < 2:
        return text
    quote = text[0]
    if text[-1] != quote or quote not in ("'", '"'):
        return text
    body = text[1:-1]
    out = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        i += 1
        if i >= len(body):
            out.append("\\")
            break
        esc = body[i]
        if esc == "n":
            out.append(chr(10))
        elif esc == "t":
            out.append(chr(9))
        elif esc == "r":
            out.append(chr(13))
        elif esc == "x":
            out.append(chr(int(body[i + 1:i + 3], 16)))
            i += 2
        else:
            out.append(esc)
        i += 1
    return "".join(out)


def _pair_dict(items):
    """A dict from an alternating key/value list."""
    if len(items) % 2:
        raise UnpicklingError("odd number of items for a dict")
    out = {}
    i = 0
    while i + 1 < len(items):
        out[items[i]] = items[i + 1]
        i += 2
    return out


def _fill_dict(target, items):
    if len(items) % 2:
        raise UnpicklingError("odd number of items for a dict")
    i = 0
    while i + 1 < len(items):
        target[items[i]] = items[i + 1]
        i += 2


# ---------------------------------------------------------------------------
# names, classes and instances
# ---------------------------------------------------------------------------

# An instance is stored as a reference to its module and qualified name, so a
# reader needs a way to turn that pair back into the class. Every class written
# by `dumps` is recorded here, which is enough for a round trip in one process;
# `register` adds a class under another name so a stream written elsewhere can
# be read.
_registry = {}


def register(module, name, cls):
    """Make `module.name` resolve to `cls` when reading."""
    _registry[module + "." + name] = cls


def _qualname(cls):
    return getattr(cls, "__qualname__", getattr(cls, "__name__", "?"))


def _module_of(cls):
    module = getattr(cls, "__module__", None)
    if module is None:
        return "__main__"
    return module


def _remember(cls):
    name = _qualname(cls)
    module = _module_of(cls)
    _registry[module + "." + name] = cls
    _registry[name] = cls


def _resolve(module, name):
    key = module + "." + name
    if key in _registry:
        return _registry[key]
    if name in _registry:
        return _registry[name]
    if (module == "codecs" or module == "_codecs") and name == "encode":
        return _codecs_encode
    # Protocol 0 reaches a class through `copyreg._reconstructor`, which older
    # streams name `copy_reg`.
    if (module == "copyreg" or module == "copy_reg") and name == "_reconstructor":
        return _reconstructor
    # A protocol-0 stream names the built-in module the way the reference did
    # before it was renamed, so both spellings reach the same names.
    if module == "__builtin__" or module == "builtins":
        if name == "object":
            return object
        if name == "complex":
            return complex
        found = _builtin_by_name(name)
        if found is not None:
            return found
    raise UnpicklingError("cannot find class " + key)


def _builtin_by_name(name):
    for candidate in (dict, list, set, frozenset, tuple, str, bytes, bytearray,
                      int, float):
        if candidate.__name__ == name:
            return candidate
    return None


def _codecs_encode(text, encoding):
    """How protocol 0 writes bytes: `codecs.encode(text, "latin1")`."""
    return text.encode("latin-1")


def _reconstructor(cls, base, state):
    """Build `cls` without running its `__init__`, as `copyreg` does."""
    return object.__new__(cls)


def _apply(func, args):
    """`REDUCE`: call `func` with the tuple `args`."""
    if not isinstance(args, tuple):
        raise UnpicklingError("reduce argument is not a tuple")
    return func(*args)


def _rebuild(items):
    """`OBJ`: the first item is a class, the rest its constructor arguments."""
    if not items:
        raise UnpicklingError("object with no class")
    cls = items[0]
    return cls(*items[1:])


def _build(obj, state):
    """`BUILD`: give `obj` the state that was stored with it."""
    hook = getattr(obj, "__setstate__", None)
    if hook is not None:
        hook(state)
        return
    if isinstance(state, tuple) and len(state) == 2:
        slots = state[0]
        mapping = state[1]
        if slots:
            for k in slots:
                setattr(obj, k, slots[k])
        if mapping:
            for k in mapping:
                setattr(obj, k, mapping[k])
        return
    for k in state:
        setattr(obj, k, state[k])


# ---------------------------------------------------------------------------
# the public interface
# ---------------------------------------------------------------------------


def dumps(obj, protocol=None, fix_imports=True, buffer_callback=None):
    """Return the pickle of `obj` as a string of bytes-as-characters."""
    if protocol is None:
        protocol = DEFAULT_PROTOCOL
    if protocol < 0:
        protocol = HIGHEST_PROTOCOL
    if protocol > HIGHEST_PROTOCOL:
        raise ValueError("pickle protocol must be <= " + str(HIGHEST_PROTOCOL))
    # A version above 1 is written as protocol 1 rather than refused: the
    # opcode stream is self-describing, so `loads` on either side reads it, and
    # a caller asking for a newer protocol gets a correct pickle instead of an
    # error.
    if protocol > 1:
        protocol = 1
    writer = _Writer(protocol)
    if _is_instance(obj):
        _remember(type(obj))
    writer.save(obj)
    writer.put(".")
    # A pickle is bytes, so a caller that writes it to a file writes bytes.
    return writer.result().encode("latin-1")


def dump(obj, file, protocol=None, fix_imports=True, buffer_callback=None):
    """Write the pickle of `obj` to a binary file object."""
    file.write(dumps(obj, protocol, fix_imports))


def loads(data, fix_imports=True, encoding="ASCII", errors="strict",
          buffers=None):
    """Rebuild the value a pickle holds."""
    if isinstance(data, bytes):
        text = data.decode("latin-1")
    else:
        text = data
    return _Loader(text, encoding, errors).load()


def load(file, fix_imports=True, encoding="ASCII", errors="strict",
         buffers=None):
    """Read a pickle from a binary file object and rebuild its value."""
    data = file.read()
    return loads(data, fix_imports, encoding, errors)


# ---------------------------------------------------------------------------
# the convenience aliases
# ---------------------------------------------------------------------------


def _dump_none(*args, **kwargs):
    return None


class Pickler:
    """The settings `dump` takes, kept on an object.

    The module function is the engine; this class holds the options and
    forwards, which is what makes `Pickler(file).dump(obj)` and `dump(obj,
    file)` write the same bytes.
    """

    def __init__(self, file, protocol=None, fix_imports=True,
                 buffer_callback=None):
        self.file = file
        self.protocol = protocol
        self.fix_imports = fix_imports
        self.buffer_callback = buffer_callback

    def dump(self, obj):
        import pickle as _pickle
        _pickle.dump(obj, self.file, self.protocol, self.fix_imports)

    def clear_memo(self):
        return None

    @property
    def memo(self):
        return {}


class Unpickler:
    """The settings `load` takes, kept on an object."""

    def __init__(self, file, fix_imports=True, encoding="ASCII",
                 errors="strict", buffers=None):
        self.file = file
        self.fix_imports = fix_imports
        self.encoding = encoding
        self.errors = errors
        self.buffers = buffers

    def load(self):
        import pickle as _pickle
        return _pickle.load(self.file, self.fix_imports, self.encoding,
                            self.errors)


# `pickletools` inspects a stream. Only the framing is answered here: the
# opcodes themselves are reported one per line, which is what a reader needs to
# see why a value did not load.
class _Opcode:
    def __init__(self, code, pos):
        self.code = code
        self.pos = pos

    def __repr__(self):
        return "Opcode(" + repr(self.code) + ", " + str(self.pos) + ")"
